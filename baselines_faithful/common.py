"""Shared fairness, partitioning, timing, and OGB loading utilities for TMLR baselines."""

from __future__ import annotations

import hashlib
import json
import os
import random
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch
import torch.distributed as dist

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
_OGB_DIR = _REPO_ROOT / "experiments" / "OGB"
_DEFAULT_OGB_ROOT = _OGB_DIR / "data"
_DEFAULT_PARTITION_DIR = _THIS_DIR / "partitions"


def disable_dgraph_timing_report() -> None:
    """Disable inner TimingReport barriers/synchronizations in-process.

    Allows head-to-head wall-clock comparisons against external frameworks using
    identical outer CUDA-event timing without modifying DGraph core source files.
    """
    from DGraph.utils.TimingReport import TimingReport

    TimingReport.init = staticmethod(lambda *args, **kwargs: None)
    TimingReport.start = staticmethod(lambda *args, **kwargs: None)
    TimingReport.stop = staticmethod(lambda *args, **kwargs: 0.0)
    TimingReport.add_time = staticmethod(lambda *args, **kwargs: None)
    TimingReport.__enter__ = lambda self: self
    TimingReport.__exit__ = lambda self, exc_type, exc_val, exc_tb: False


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_distributed(backend: str = "nccl") -> Tuple[int, int, int]:
    """Initialize torch.distributed from torchrun/srun environment variables."""
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend=backend, init_method="env://")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank % max(1, torch.cuda.device_count())))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank


# ---------------------------------------------------------------------------
# Sparse CSR SpMM + Symmetric GCN Normalization
# ---------------------------------------------------------------------------


class PrecomputedTransposeSpMM(torch.autograd.Function):
    """SpMM with precomputed CSR transpose so backward avoids per-layer
    CSR->CSC transpose allocations and radix-sorts."""

    @staticmethod
    def forward(ctx, adj_csr: torch.Tensor, adj_t_csr: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        ctx.adj_t_csr = adj_t_csr
        return torch.sparse.mm(adj_csr, x)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        grad_x = torch.sparse.mm(ctx.adj_t_csr, grad_out.contiguous())
        return None, None, grad_x


def create_sparse_adj(
    edge_index: torch.Tensor,
    num_local_nodes: int,
    num_halo_nodes: int,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    edge_weight: Optional[torch.Tensor] = None,
    num_src_nodes: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build ``(adj_csr, adj_t_csr)`` for ``edge_index`` of shape ``[E, 2]`` (col0=src, col1=dst)."""
    if num_src_nodes is None:
        num_src_nodes = num_local_nodes
    num_aug = num_src_nodes + num_halo_nodes

    def _build_csr_pair(build_dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        rows = edge_index[:, 1].to(build_dev)
        cols = edge_index[:, 0].to(build_dev)
        if edge_weight is None:
            vals = torch.ones(edge_index.size(0), dtype=dtype, device=build_dev)
        else:
            vals = edge_weight.to(device=build_dev, dtype=dtype)

        coo = torch.sparse_coo_tensor(
            torch.stack([rows, cols]),
            vals,
            size=(num_local_nodes, num_aug),
            device=build_dev,
        ).coalesce()
        adj_csr = coo.to_sparse_csr()
        del coo

        coo_t = torch.sparse_coo_tensor(
            torch.stack([cols, rows]),
            vals,
            size=(num_aug, num_local_nodes),
            device=build_dev,
        ).coalesce()
        adj_t_csr = coo_t.to_sparse_csr()
        del coo_t, rows, cols, vals
        return adj_csr, adj_t_csr

    target_device = torch.device(device)
    try:
        adj_csr, adj_t_csr = _build_csr_pair(target_device)
    except torch.OutOfMemoryError:
        if target_device.type != "cuda":
            raise
        torch.cuda.empty_cache()
        adj_csr, adj_t_csr = _build_csr_pair(torch.device("cpu"))
        adj_csr = adj_csr.to(target_device)
        adj_t_csr = adj_t_csr.to(target_device)
    if target_device.type == "cuda":
        torch.cuda.empty_cache()

    return adj_csr, adj_t_csr


def compute_gcn_norm_e2(
    edge_index_e2: torch.Tensor,
    num_nodes: int,
    add_self_loops: bool = True,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute symmetric GCN normalization ``D^{-1/2} A_hat D^{-1/2}`` matching PyG ``gcn_norm``.

    Args:
        edge_index_e2: ``[E, 2]`` int64 tensor with ``col0=src``, ``col1=dst``.
        num_nodes: total number of vertices.
        add_self_loops: add remaining self-loops ``(i, i)`` for vertices without one.
        dtype: output edge weight dtype.

    Returns:
        ``(edge_index_out [E', 2], edge_weight [E'])``
    """
    src = edge_index_e2[:, 0].long()
    dst = edge_index_e2[:, 1].long()

    if add_self_loops:
        has_loop = torch.zeros(num_nodes, dtype=torch.bool, device=src.device)
        loop_mask = src == dst
        has_loop[src[loop_mask]] = True
        missing = torch.nonzero(~has_loop, as_tuple=False).view(-1)
        if missing.numel() > 0:
            src = torch.cat([src, missing], dim=0)
            dst = torch.cat([dst, missing], dim=0)
            edge_index_out = torch.stack([src, dst], dim=1)
        else:
            edge_index_out = edge_index_e2
    else:
        edge_index_out = edge_index_e2

    deg = torch.zeros(num_nodes, dtype=torch.float32, device=src.device)
    ones = torch.ones(dst.numel(), dtype=torch.float32, device=src.device)
    deg.scatter_add_(0, dst, ones)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt.masked_fill_(torch.isinf(deg_inv_sqrt), 0.0)

    edge_weight = (deg_inv_sqrt[src] * deg_inv_sqrt[dst]).to(dtype)
    return edge_index_out, edge_weight


# ---------------------------------------------------------------------------
# Partitioning (with SHA-256 verification and cached METIS)
# ---------------------------------------------------------------------------


def partition_sha256(node_rank_placement: torch.Tensor) -> str:
    arr = node_rank_placement.detach().cpu().to(torch.int64).contiguous().numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def get_partition(
    edge_index_e2: Optional[torch.Tensor],
    num_nodes: int,
    world_size: int,
    mode: str = "metis",
    cache_dir: str | Path = _DEFAULT_PARTITION_DIR,
    dataset_name: str = "graph",
) -> Tuple[torch.Tensor, str]:
    """Return ``(node_rank_placement [num_nodes] int64, sha256_prefix)``."""
    from DGraph.data.graph import (
        get_block_node_rank_map,
        get_round_robin_node_rank_map,
    )

    assert mode in ("round_robin", "block", "metis"), f"Unsupported partition mode: {mode}"

    if world_size == 1:
        part = torch.zeros(num_nodes, dtype=torch.long)
        return part, partition_sha256(part)

    if mode == "round_robin":
        part = get_round_robin_node_rank_map(num_nodes, world_size)
        return part, partition_sha256(part)

    if mode == "block":
        part = get_block_node_rank_map(num_nodes, world_size)
        return part, partition_sha256(part)

    # METIS mode
    cache_dir_p = Path(cache_dir)
    cache_dir_p.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir_p / f"{dataset_name}_metis_W{world_size}.pt"

    is_dist = dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0

    if not cache_path.exists() and rank == 0:
        assert edge_index_e2 is not None, "edge_index_e2 required to build METIS partition"
        import pymetis

        t0 = time.time()
        src = edge_index_e2[:, 0].cpu().numpy().astype(np.int64, copy=False)
        dst = edge_index_e2[:, 1].cpu().numpy().astype(np.int64, copy=False)
        mask = src != dst
        src_ns = src[mask]
        dst_ns = dst[mask]
        u = np.concatenate([src_ns, dst_ns])
        v = np.concatenate([dst_ns, src_ns])
        ones = np.ones(len(u), dtype=np.int8)
        adj = sp.coo_matrix((ones, (u, v)), shape=(num_nodes, num_nodes)).tocsr()
        adj.sum_duplicates()
        adj.sort_indices()

        n_cuts, membership = pymetis.part_graph(
            world_size,
            xadj=adj.indptr.astype(np.int64, copy=False),
            adjncy=adj.indices.astype(np.int64, copy=False),
        )
        part = torch.tensor(membership, dtype=torch.long)
        tmp_path = cache_path.with_suffix(f".tmp.{os.getpid()}.pt")
        torch.save(part, tmp_path)
        os.replace(tmp_path, cache_path)
        print(
            f"[get_partition] Built & cached METIS partition {cache_path} "
            f"(cuts={n_cuts}, elapsed={time.time() - t0:.2f}s)",
            flush=True,
        )

    if is_dist:
        if rank == 0:
            part = torch.load(cache_path, map_location="cpu", weights_only=True).to(torch.long)
        else:
            part = torch.empty(num_nodes, dtype=torch.long)
        if dist.get_backend() == "nccl":
            local_rank = int(os.environ.get("LOCAL_RANK", rank % max(1, torch.cuda.device_count())))
            part_dev = part.to(f"cuda:{local_rank}")
            dist.broadcast(part_dev, src=0)
            part = part_dev.cpu()
            del part_dev
        else:
            dist.broadcast(part, src=0)
    else:
        part = torch.load(cache_path, map_location="cpu", weights_only=True).to(torch.long)

    assert part.numel() == num_nodes, (
        f"Cached partition {cache_path} has {part.numel()} nodes, expected {num_nodes}"
    )
    return part, partition_sha256(part)


# ---------------------------------------------------------------------------
# OGB Data Loading (reuses existing cached datasets under experiments/OGB/data)
# ---------------------------------------------------------------------------


def load_ogb_raw(
    dataset_name: str,
    root_dir: str | Path = _DEFAULT_OGB_ROOT,
) -> Tuple[int, np.ndarray | torch.Tensor, torch.Tensor, np.ndarray | torch.Tensor, dict]:
    """Load OGB node property prediction dataset without re-downloading.

    Returns:
        ``(num_nodes, node_feat, edge_index_e2, labels, split_idx)``
        where ``edge_index_e2`` has shape ``[E, 2]`` (``col0=src, col1=dst``).
    """
    assert dataset_name in ("arxiv", "products", "papers100M"), (
        f"Unsupported dataset '{dataset_name}'"
    )
    root_str = str(root_dir)
    dname = f"ogbn-{dataset_name}"

    if str(_OGB_DIR) not in sys.path:
        sys.path.insert(0, str(_OGB_DIR))

    # Compatibility patch for ogb 1.3.6 cached .pt files on PyTorch >= 2.6
    _orig_torch_load = torch.load

    def _compat_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _orig_torch_load(*args, **kwargs)

    torch.load = _compat_load
    try:
        local_p100m_dir = os.path.join(root_str, "papers100M_dgl")
        extract_dir = os.path.join(local_p100m_dir, "ogbn-papers100M-seeds")
        converted_dir = os.path.join(local_p100m_dir, "converted")
        if dataset_name == "papers100M" and os.path.exists(
            os.path.join(converted_dir, "edge_index.pt")
        ):
            from local_papers100m_dataset import LocalPapers100MDataset

            ds = LocalPapers100MDataset(extract_dir, converted_dir)
        else:
            from ogb.nodeproppred import NodePropPredDataset

            is_dist = dist.is_initialized()
            rank = dist.get_rank() if is_dist else 0
            if rank == 0:
                ds = NodePropPredDataset(name=dname, root=root_str)
            if is_dist:
                dist.barrier()
            if rank != 0:
                ds = NodePropPredDataset(name=dname, root=root_str)
            if is_dist:
                dist.barrier()

        graph_data, labels = ds[0]
        split_idx = ds.get_idx_split()
    finally:
        torch.load = _orig_torch_load

    num_nodes = int(graph_data["num_nodes"])
    node_feat = graph_data["node_feat"]
    edge_index_raw = graph_data["edge_index"]
    if isinstance(edge_index_raw, np.ndarray):
        edge_index_e2 = torch.from_numpy(edge_index_raw).long().T.contiguous()
    else:
        edge_index_e2 = edge_index_raw.long().T.contiguous()

    return num_nodes, node_feat, edge_index_e2, labels, split_idx


def load_papers100m_meta_only(
    root_dir: str | Path = _DEFAULT_OGB_ROOT,
) -> Tuple[int, np.ndarray, np.ndarray, dict]:
    """Load papers100M num_nodes, mmap node_feat/labels, and split_idx without loading edge_index.pt."""
    local_p100m_dir = Path(root_dir) / "papers100M_dgl"
    prep_dir = local_p100m_dir / "ogbn-papers100M-seeds" / "preprocessed"
    stats_path = local_p100m_dir / "converted" / "graph_stats.txt"

    num_nodes = None
    with open(stats_path, "r") as fh:
        for line in fh:
            if line.startswith("num_nodes="):
                num_nodes = int(line.split("=", 1)[1].strip())
                break
    assert num_nodes is not None, f"Could not find num_nodes in {stats_path}"

    node_feat = np.load(prep_dir / "data" / "node-feat.npy", mmap_mode="r")
    labels = np.load(prep_dir / "data" / "node-label.npy", mmap_mode="r")
    split_idx = {
        "train": torch.from_numpy(np.load(prep_dir / "set" / "train_node.npy")).long(),
        "valid": torch.from_numpy(np.load(prep_dir / "set" / "valid_node.npy")).long(),
        "test": torch.from_numpy(np.load(prep_dir / "set" / "test_node.npy")).long(),
    }
    return num_nodes, node_feat, labels, split_idx


def load_papers100m_edges_for_rank(
    root_dir: str | Path,
    node_rank_placement: torch.Tensor,
    rank: int,
    world_size: int,
    method: str,
    c: int = 2,
) -> torch.Tensor:
    """Rank-local edge loading for papers100M reading 49GB edge_index.pt once per node."""
    import gc
    import shutil

    edge_path = Path(root_dir) / "papers100M_dgl" / "converted" / "edge_index.pt"
    local_rank = int(os.environ.get("LOCAL_RANK", rank % max(1, torch.cuda.device_count())))
    local_world = int(
        os.environ.get("LOCAL_WORLD_SIZE", min(world_size, max(1, torch.cuda.device_count())))
    )
    if dist.is_initialized():
        local_world = max(local_world, 1)

    base_rank = rank - local_rank
    tmp_dir = Path("/tmp") / f"p100m_slices_{method}_{world_size}_{os.environ.get('SLURM_JOB_ID', 'local')}"
    use_node_cache = (
        method in ("cagnet1d", "cagnet15d")
        and shutil.disk_usage("/tmp").free > 60 * (1024 ** 3)
    )

    if use_node_cache:
        if local_rank == 0:
            tmp_dir.mkdir(parents=True, exist_ok=True)
            raw = torch.load(edge_path, map_location="cpu", weights_only=False)
            assert raw.dim() == 2 and raw.shape[0] == 2, f"Unexpected shape {tuple(raw.shape)}"
            dst_ranks = node_rank_placement[raw[1]]
            if method == "cagnet1d":
                for lr in range(local_world):
                    r = base_rank + lr
                    mask = dst_ranks == r
                    sl = torch.stack([raw[0][mask].long(), raw[1][mask].long()], dim=1)
                    torch.save(sl, tmp_dir / f"rank_{r}.pt")
                    del mask, sl
            else:  # cagnet15d
                rows_needed = sorted({(base_rank + lr) // c for lr in range(local_world)})
                row_ranks = dst_ranks // c
                for row_id in rows_needed:
                    mask = row_ranks == row_id
                    sl = torch.stack([raw[0][mask].long(), raw[1][mask].long()], dim=1)
                    torch.save(sl, tmp_dir / f"row_{row_id}.pt")
                    del mask, sl
                del row_ranks
            del dst_ranks, raw
            gc.collect()
        if dist.is_initialized():
            dist.barrier()
        slice_file = tmp_dir / (f"rank_{rank}.pt" if method == "cagnet1d" else f"row_{rank // c}.pt")
        edges_out = torch.load(slice_file, map_location="cpu", weights_only=True)
        if dist.is_initialized():
            dist.barrier()
        if local_rank == 0:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        return edges_out

    edges_out: Optional[torch.Tensor] = None
    for turn in range(local_world):
        if local_rank == turn:
            raw = torch.load(edge_path, map_location="cpu", weights_only=False)
            assert raw.dim() == 2 and raw.shape[0] == 2, f"Unexpected shape {tuple(raw.shape)}"
            if method == "cagnet1d":
                mask = node_rank_placement[raw[1]] == rank
                edges_out = torch.stack([raw[0][mask].long(), raw[1][mask].long()], dim=1)
                del mask
            elif method == "cagnet15d":
                row = rank // c
                mask = (node_rank_placement[raw[1]] // c) == row
                edges_out = torch.stack([raw[0][mask].long(), raw[1][mask].long()], dim=1)
                del mask
            else:
                edges_out = raw.long().T.contiguous()
            del raw
            gc.collect()
        if dist.is_initialized():
            dist.barrier()

    assert edges_out is not None
    return edges_out


def build_local_split_masks(
    node_rank_placement: torch.Tensor,
    split_idx: dict,
    rank: int,
) -> dict[str, torch.Tensor]:
    V = node_rank_placement.shape[0]
    local_ids = torch.where(node_rank_placement == rank)[0]
    masks = {}
    for split_name, global_ids in split_idx.items():
        gmask = torch.zeros(V, dtype=torch.bool)
        gmask[torch.as_tensor(global_ids, dtype=torch.long)] = True
        masks[split_name] = gmask[local_ids]
    return masks


# ---------------------------------------------------------------------------
# Outer CUDA-Event Timing Loop & Metadata / JSON Output
# ---------------------------------------------------------------------------


def summarize_ms(trials_ms: list[float]) -> dict:
    if not trials_ms:
        return {"mean_ms": None, "std_ms": None, "p50_ms": None, "p95_ms": None, "trials_ms": []}
    arr = np.asarray(trials_ms, dtype=np.float64)
    return {
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "trials_ms": [float(x) for x in trials_ms],
    }


def benchmark_step_loop(
    step_fn: Callable[[int], None],
    warmup: int,
    trials: int,
    device: torch.device,
    barrier_fn: Optional[Callable[[], None]] = None,
    fast_oom_exit: bool = False,
) -> dict:
    """Run warmup + trials with outer barrier + CUDA-event timing and OOM safety."""
    trials_ms: list[float] = []
    oom = False
    is_dist = dist.is_initialized()
    world_size = dist.get_world_size() if is_dist else 1

    def _barrier():
        if barrier_fn is not None:
            barrier_fn()
        elif is_dist:
            dist.barrier()

    try:
        for i in range(warmup + trials):
            if i == warmup:
                torch.cuda.reset_peak_memory_stats(device)

            _barrier()
            start_evt = torch.cuda.Event(enable_timing=True)
            end_evt = torch.cuda.Event(enable_timing=True)
            start_evt.record()
            step_fn(i)
            end_evt.record()
            torch.cuda.synchronize(device)
            _barrier()

            if i >= warmup:
                trials_ms.append(float(start_evt.elapsed_time(end_evt)))
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        if fast_oom_exit:
            raise
        oom = True
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            torch.cuda.empty_cache()
            if fast_oom_exit:
                raise
            oom = True
        else:
            raise

    if is_dist:
        oom_flags = [None] * world_size
        dist.all_gather_object(oom_flags, oom)
        any_oom = any(oom_flags)
    else:
        oom_flags = [oom]
        any_oom = oom

    if any_oom:
        return {
            "oom": True,
            "oom_per_rank": oom_flags,
            "timing": summarize_ms([]),
            "peak_memory_bytes_per_rank": None,
            "max_peak_memory_bytes": None,
            "max_peak_memory_gb": None,
        }

    local_peak = int(torch.cuda.max_memory_allocated(device))
    if is_dist:
        peak_list = [None] * world_size
        dist.all_gather_object(peak_list, local_peak)
    else:
        peak_list = [local_peak]

    max_peak = max(int(x) for x in peak_list)
    return {
        "oom": False,
        "oom_per_rank": oom_flags,
        "timing": summarize_ms(trials_ms),
        "peak_memory_bytes_per_rank": peak_list,
        "max_peak_memory_bytes": max_peak,
        "max_peak_memory_gb": max_peak / (1024.0 ** 3),
    }


def collect_metadata() -> dict:
    meta: dict = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "hostname": socket.gethostname(),
    }
    if torch.cuda.is_available():
        gpus = []
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            gpus.append(
                {
                    "index": i,
                    "name": props.name,
                    "compute_capability": f"{props.major}.{props.minor}",
                    "total_memory_bytes": props.total_memory,
                }
            )
        meta["gpus"] = gpus
        meta["cuda_version"] = torch.version.cuda
    else:
        meta["gpus"] = []
        meta["cuda_version"] = None

    meta["pytorch_version"] = torch.__version__
    try:
        meta["nccl_version"] = ".".join(str(x) for x in torch.cuda.nccl.version())
    except Exception:
        meta["nccl_version"] = "unknown"

    try:
        import torch_geometric

        meta["pyg_version"] = torch_geometric.__version__
    except Exception:
        meta["pyg_version"] = None

    try:
        import physicsnemo

        meta["physicsnemo_version"] = getattr(physicsnemo, "__version__", "unknown")
    except Exception:
        meta["physicsnemo_version"] = None

    slurm_keys = [
        "SLURM_JOB_ID",
        "SLURM_NODELIST",
        "SLURM_NNODES",
        "SLURM_NTASKS",
    ]
    meta["slurm"] = {k: os.environ.get(k) for k in slurm_keys}
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        meta["git_commit"] = res.stdout.strip()
    except Exception:
        meta["git_commit"] = "unknown"
    return meta


def write_result(path: str | Path, payload: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"[write_result] Saved {p} ({p.stat().st_size} bytes)", flush=True)
