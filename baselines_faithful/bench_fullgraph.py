"""Unified CLI benchmark for faithful full-graph GNN baselines.

Supports:
- dgraph
- pipegcn, pipegcn_f, pipegcn_g, pipegcn_gf
- cagnet1d, cagnet15d, cagnet2d (ported from PASSIONLab/CAGNET)
"""

from __future__ import annotations

import gc
import math
import sys
from pathlib import Path
from typing import Optional

import fire
import numpy as np
import torch
import torch.distributed as dist
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from DGraph.Communicator import Communicator
from DGraph.distributed import HaloExchange
from DGraph.utils.TimingReport import TimingReport

from baselines_faithful import common
from baselines_faithful._loss import compute_distributed_loss, prepare_graph_edges
from baselines_faithful.cagnet import (
    CAGNETModel,
    build_cagnet1d_state,
    build_cagnet15d_state,
    build_cagnet2d_state,
    compute_cagnet_comm_bytes,
)
from baselines_faithful.dgraph_gcn import (
    DGraphGCNModel,
    build_dgraph_adj,
    compute_dgraph_comm_bytes,
    prepare_dgraph_state,
)
from baselines_faithful.pipegcn import (
    VALID_PIPE_MODES,
    PipeGCNModel,
    build_pipegcn_adj,
    compute_pipegcn_comm_bytes,
)

_DEFAULT_OUTPUT_DIR = _THIS_DIR / "results" / "fullgraph"

_DTYPE_MAP = {
    "fp32": torch.float32,
    "fp16": torch.float16,
}

_NUM_CLASSES = {
    "arxiv": 40,
    "products": 47,
    "papers100M": 172,
}

_VALID_METHODS = (
    "dgraph",
    *VALID_PIPE_MODES,
    "cagnet1d",
    "cagnet15d",
    "cagnet2d",
)


def _slice_local_features(
    node_feat: np.ndarray | torch.Tensor,
    local_ids: torch.Tensor,
    feature_dim: Optional[int],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    if isinstance(node_feat, torch.Tensor):
        sl = node_feat[local_ids]
        if feature_dim is not None:
            sl = sl[:, :feature_dim]
        return sl.to(device=device, dtype=dtype)
    sl_np = np.asarray(node_feat[local_ids.numpy()])
    if feature_dim is not None:
        sl_np = sl_np[:, :feature_dim]
    return torch.from_numpy(sl_np).to(device=device, dtype=dtype)


def _slice_local_labels(
    labels: np.ndarray | torch.Tensor,
    local_ids: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    if isinstance(labels, torch.Tensor):
        raw = labels[local_ids].reshape(-1)
    else:
        raw = torch.from_numpy(np.asarray(labels)[local_ids.numpy()]).reshape(-1)
    if raw.is_floating_point():
        raw = torch.nan_to_num(raw, nan=-1.0)
    return raw.to(device=device, dtype=torch.long)


def main(
    method: str = "dgraph",
    dataset: str = "arxiv",
    partition: str = "metis",
    dtype: str = "fp32",
    hidden_dims: int = 128,
    num_layers: int = 3,
    warmup: int = 10,
    trials: int = 50,
    normalize_adj: bool = True,
    inner_timers: bool = False,
    loss_mode: str = "ce",
    lr: float = 0.01,
    seed: int = 42,
    feature_dim: Optional[int] = None,
    smooth_factor: float = 0.95,
    cache_input_features: bool = True,
    layer0_grad_comm: bool = False,
    c: int = 2,
    overlap: bool = True,
    mult_order: str = "aggr_first",
    fast_oom_exit: bool = False,
    output_dir: str = str(_DEFAULT_OUTPUT_DIR),
    output_path: Optional[str] = None,
    root_dir: Optional[str] = None,
    partition_dir: Optional[str] = None,
):
    """Run distributed full-graph baseline benchmark and save structured JSON results."""
    method = method.lower()
    assert method in _VALID_METHODS, (
        f"Unsupported method '{method}'. Choose from: {_VALID_METHODS}."
    )
    assert dataset in _NUM_CLASSES, (
        f"Unsupported dataset '{dataset}'. Choose from: {list(_NUM_CLASSES)}."
    )
    assert partition in ("metis", "round_robin", "block"), (
        f"Unsupported partition '{partition}'. Choose from: metis, round_robin, block."
    )
    assert dtype in _DTYPE_MAP, f"Unsupported dtype '{dtype}'. Choose from: {list(_DTYPE_MAP)}."
    assert loss_mode in ("ce", "sum"), f"Unsupported loss_mode '{loss_mode}'."
    assert mult_order in ("aggr_first", "auto"), (
        f"Unsupported mult_order '{mult_order}'. Choose 'aggr_first' or 'auto'."
    )

    torch_dtype = _DTYPE_MAP[dtype]
    num_classes = _NUM_CLASSES[dataset]
    is_pipe = method in VALID_PIPE_MODES

    rank, world_size, local_rank = common.setup_distributed("nccl")
    device = torch.device(f"cuda:{local_rank}")
    common.seed_everything(seed)

    if method == "cagnet15d":
        assert c >= 2 and world_size >= c * c and world_size % c == 0, (
            f"cagnet15d (c={c}) requires world_size >= {c * c} and divisible by {c}, got {world_size}"
        )
    if method == "cagnet2d":
        p_grid = math.isqrt(world_size)
        assert world_size >= 4 and p_grid * p_grid == world_size, (
            f"cagnet2d requires square world_size >= 4, got {world_size}"
        )

    comm: Optional[Communicator] = None
    if method == "dgraph":
        comm = Communicator.init_process_group("nccl")

    if not inner_timers:
        common.disable_dgraph_timing_report()
    elif method == "dgraph":
        assert comm is not None
        TimingReport.init(comm)

    ogb_root = Path(root_dir) if root_dir is not None else common._DEFAULT_OGB_ROOT
    part_dir = partition_dir or str(common._DEFAULT_PARTITION_DIR)

    cached_comm_pattern = None
    edge_index_e2 = None
    edge_weight = None
    cache_path = (
        Path(ogb_root)
        / "comm_pattern_cache"
        / f"ogbn-{dataset}_{partition}_rank{rank}_of_{world_size}_comm_pattern.pt"
    )
    use_p100m_fast_meta = (
        dataset == "papers100M" and not normalize_adj and partition != "metis"
    )

    if use_p100m_fast_meta:
        num_nodes, node_feat, labels, split_idx = common.load_papers100m_meta_only(ogb_root)
        node_rank_placement, part_sha = common.get_partition(
            edge_index_e2=None,
            num_nodes=num_nodes,
            world_size=world_size,
            mode=partition,
            cache_dir=part_dir,
            dataset_name=dataset,
        )
        if (method == "dgraph" or is_pipe) and cache_path.exists():
            cached_comm_pattern = torch.load(cache_path, map_location="cpu", weights_only=False)
            if rank == 0:
                print(
                    f"[bench_fullgraph] Loaded cached comm_pattern from {cache_path}",
                    flush=True,
                )
        else:
            edge_index_e2 = common.load_papers100m_edges_for_rank(
                root_dir=ogb_root,
                node_rank_placement=node_rank_placement,
                rank=rank,
                world_size=world_size,
                method=method,
                c=c,
            )
    else:
        num_nodes, node_feat, edge_index_e2, labels, split_idx = common.load_ogb_raw(
            dataset, root_dir=ogb_root
        )
        node_rank_placement, part_sha = common.get_partition(
            edge_index_e2=edge_index_e2,
            num_nodes=num_nodes,
            world_size=world_size,
            mode=partition,
            cache_dir=part_dir,
            dataset_name=dataset,
        )

    local_ids = torch.where(node_rank_placement == rank)[0]
    local_node_features = _slice_local_features(
        node_feat, local_ids, feature_dim, torch_dtype, device
    )
    local_labels = _slice_local_labels(labels, local_ids, device)
    local_masks = common.build_local_split_masks(node_rank_placement, split_idx, rank)
    train_mask = local_masks["train"].to(device)

    local_train_t = torch.tensor([int(train_mask.sum().item())], dtype=torch.long, device=device)
    if world_size > 1:
        dist.all_reduce(local_train_t, op=dist.ReduceOp.SUM)
    global_train_count = int(local_train_t.item())

    in_dim = int(local_node_features.shape[1])

    if edge_index_e2 is not None:
        edge_index_e2, edge_weight = prepare_graph_edges(
            edge_index_e2, num_nodes=num_nodes, normalize_adj=normalize_adj, dtype=torch_dtype
        )

    def _resolve_out_file() -> Path:
        if output_path is not None:
            return Path(output_path)
        norm_tag = "" if normalize_adj else "_unnorm"
        timer_tag = "_timers" if inner_timers else ""
        return (
            Path(output_dir)
            / f"{method}_{dataset}_{partition}_W{world_size}_{dtype}{norm_tag}{timer_tag}.json"
        )

    comm_pattern = None
    adj_sparse = None
    model = None
    local_comm_bytes = 0
    setup_oom = False
    setup_err = ""
    try:
        if method == "dgraph":
            assert comm is not None
            if cached_comm_pattern is not None:
                comm_pattern = cached_comm_pattern
                adj_sparse = build_dgraph_adj(
                    comm_pattern=comm_pattern,
                    edge_index_e2=None,
                    node_rank_placement=None,
                    rank=rank,
                    device=device,
                    dtype=torch_dtype,
                    edge_weight=None,
                )
            else:
                assert edge_index_e2 is not None
                comm_pattern, adj_sparse = prepare_dgraph_state(
                    edge_index_e2=edge_index_e2,
                    node_rank_placement=node_rank_placement,
                    rank=rank,
                    world_size=world_size,
                    device=device,
                    dtype=torch_dtype,
                    edge_weight=edge_weight,
                )
            local_comm_bytes = compute_dgraph_comm_bytes(
                comm_pattern,
                in_channels=in_dim,
                hidden_channels=hidden_dims,
                num_layers=num_layers,
                dtype=torch_dtype,
            )
            model = DGraphGCNModel(
                in_channels=in_dim,
                hidden_channels=hidden_dims,
                out_channels=num_classes,
                halo_exchanger=HaloExchange(comm),
                num_layers=num_layers,
            ).to(device=device, dtype=torch_dtype)
        elif method == "cagnet1d":
            assert edge_index_e2 is not None
            state = build_cagnet1d_state(
                edge_index_e2=edge_index_e2,
                node_rank_placement=node_rank_placement,
                rank=rank,
                world_size=world_size,
                device=device,
                dtype=torch_dtype,
                edge_weight=edge_weight,
                overlap=overlap,
            )
            local_comm_bytes = compute_cagnet_comm_bytes(
                state,
                in_channels=in_dim,
                hidden_channels=hidden_dims,
                out_channels=num_classes,
                num_layers=num_layers,
                dtype=torch_dtype,
                mult_order=mult_order,
            )
            model = CAGNETModel(
                in_channels=in_dim,
                hidden_channels=hidden_dims,
                out_channels=num_classes,
                state=state,
                num_layers=num_layers,
                mult_order=mult_order,
            ).to(device=device, dtype=torch_dtype)
        elif method == "cagnet15d":
            assert edge_index_e2 is not None
            state = build_cagnet15d_state(
                edge_index_e2=edge_index_e2,
                node_rank_placement=node_rank_placement,
                rank=rank,
                world_size=world_size,
                device=device,
                dtype=torch_dtype,
                edge_weight=edge_weight,
                c=c,
                overlap=overlap,
            )
            local_comm_bytes = compute_cagnet_comm_bytes(
                state,
                in_channels=in_dim,
                hidden_channels=hidden_dims,
                out_channels=num_classes,
                num_layers=num_layers,
                dtype=torch_dtype,
                mult_order=mult_order,
            )
            model = CAGNETModel(
                in_channels=in_dim,
                hidden_channels=hidden_dims,
                out_channels=num_classes,
                state=state,
                num_layers=num_layers,
                mult_order=mult_order,
            ).to(device=device, dtype=torch_dtype)
        elif method == "cagnet2d":
            assert edge_index_e2 is not None
            state = build_cagnet2d_state(
                edge_index_e2=edge_index_e2,
                node_rank_placement=node_rank_placement,
                rank=rank,
                world_size=world_size,
                device=device,
                dtype=torch_dtype,
                edge_weight=edge_weight,
            )
            local_comm_bytes = compute_cagnet_comm_bytes(
                state,
                in_channels=in_dim,
                hidden_channels=hidden_dims,
                out_channels=num_classes,
                num_layers=num_layers,
                dtype=torch_dtype,
                mult_order=mult_order,
            )
            model = CAGNETModel(
                in_channels=in_dim,
                hidden_channels=hidden_dims,
                out_channels=num_classes,
                state=state,
                num_layers=num_layers,
                mult_order=mult_order,
            ).to(device=device, dtype=torch_dtype)
        else:  # pipegcn, pipegcn_f, pipegcn_g, pipegcn_gf
            if cached_comm_pattern is not None:
                comm_pattern = cached_comm_pattern
                adj_pair = build_pipegcn_adj(
                    comm_pattern=comm_pattern,
                    edge_index_e2=None,
                    node_rank_placement=None,
                    rank=rank,
                    device=device,
                    dtype=torch_dtype,
                    edge_weight=None,
                )
            else:
                from DGraph.distributed import build_communication_pattern

                assert edge_index_e2 is not None
                comm_pattern = build_communication_pattern(
                    edge_index_e2, node_rank_placement, rank, world_size
                )
                adj_pair = build_pipegcn_adj(
                    comm_pattern=comm_pattern,
                    edge_index_e2=edge_index_e2,
                    node_rank_placement=node_rank_placement,
                    rank=rank,
                    device=device,
                    dtype=torch_dtype,
                    edge_weight=edge_weight,
                )
            local_comm_bytes = compute_pipegcn_comm_bytes(
                comm_pattern,
                in_channels=in_dim,
                hidden_channels=hidden_dims,
                num_layers=num_layers,
                dtype=torch_dtype,
                cache_input_features=cache_input_features,
                layer0_grad_comm=layer0_grad_comm,
            )
            model = PipeGCNModel(
                in_channels=in_dim,
                hidden_channels=hidden_dims,
                out_channels=num_classes,
                comm_pattern=comm_pattern,
                adj_pair=adj_pair,
                num_layers=num_layers,
                device=device,
                dtype=torch_dtype,
                pipe_mode=method,
                smooth_factor=smooth_factor,
                cache_input_features=cache_input_features,
                layer0_grad_comm=layer0_grad_comm,
            ).to(device=device, dtype=torch_dtype)
            if cache_input_features:
                model.prefetch_input_halo(local_node_features)
    except (torch.OutOfMemoryError, MemoryError) as exc:
        setup_oom = True
        setup_err = str(exc)
        del model, adj_sparse
        torch.cuda.empty_cache()
        if fast_oom_exit:
            if rank == 0:
                common.write_result(
                    _resolve_out_file(),
                    {
                        "method": method,
                        "dataset": dataset,
                        "partition": partition,
                        "world_size": world_size,
                        "dtype": dtype,
                        "oom": True,
                        "oom_stage": "setup",
                        "oom_error": setup_err,
                    },
                )
            sys.exit(1)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            setup_oom = True
            setup_err = str(exc)
            del model, adj_sparse
            torch.cuda.empty_cache()
            if fast_oom_exit:
                if rank == 0:
                    common.write_result(
                        _resolve_out_file(),
                        {
                            "method": method,
                            "dataset": dataset,
                            "partition": partition,
                            "world_size": world_size,
                            "dtype": dtype,
                            "oom": True,
                            "oom_stage": "setup",
                            "oom_error": setup_err,
                        },
                    )
                sys.exit(1)
        else:
            raise

    del edge_index_e2, edge_weight, node_feat, labels, split_idx, local_ids, local_masks, cached_comm_pattern
    gc.collect()

    if world_size > 1:
        setup_oom_flags = [None] * world_size
        dist.all_gather_object(setup_oom_flags, setup_oom)
        any_setup_oom = any(setup_oom_flags)
    else:
        setup_oom_flags = [setup_oom]
        any_setup_oom = setup_oom

    comm_bytes_per_rank = [None] * world_size
    if world_size > 1:
        dist.all_gather_object(comm_bytes_per_rank, int(local_comm_bytes))
    else:
        comm_bytes_per_rank = [int(local_comm_bytes)]
    comm_bytes_per_step = float(sum(comm_bytes_per_rank)) / float(world_size)
    comm_mb_per_step = comm_bytes_per_step / (1024.0 ** 2)

    if any_setup_oom:
        if rank == 0:
            print(
                f"[bench_fullgraph] SETUP OOM method={method} dataset={dataset} W={world_size}: {setup_err}",
                flush=True,
            )
        bench_res = {
            "oom": True,
            "oom_stage": "setup",
            "oom_error": setup_err,
            "oom_per_rank": setup_oom_flags,
            "timing": common.summarize_ms([]),
            "peak_memory_bytes_per_rank": None,
            "max_peak_memory_bytes": None,
            "max_peak_memory_gb": None,
        }
    else:
        if world_size > 1:
            ddp_model = DDP(model, device_ids=[local_rank], output_device=local_rank)
        else:
            ddp_model = model

        optimizer = optim.Adam(ddp_model.parameters(), lr=lr)
        ddp_model.train()

        def _step(_idx: int) -> None:
            optimizer.zero_grad()
            if method == "dgraph":
                logits = ddp_model(local_node_features, comm_pattern, adj_sparse)
            else:
                logits = ddp_model(local_node_features)
            loss = compute_distributed_loss(
                logits,
                local_labels,
                train_mask,
                global_train_count=global_train_count,
                world_size=world_size,
                loss_mode=loss_mode,
            )
            loss.backward()
            optimizer.step()

        if rank == 0:
            print(
                f"[bench_fullgraph] method={method} dataset={dataset} partition={partition} "
                f"(sha={part_sha}) W={world_size} dtype={dtype} H={hidden_dims} "
                f"normalize_adj={normalize_adj} inner_timers={inner_timers} "
                f"comm_mb_per_step={comm_mb_per_step:.3f}",
                flush=True,
            )

        try:
            bench_res = common.benchmark_step_loop(
                _step,
                warmup=warmup,
                trials=trials,
                device=device,
                fast_oom_exit=fast_oom_exit,
            )
        except (torch.OutOfMemoryError, RuntimeError) as exc:
            is_oom = isinstance(exc, torch.OutOfMemoryError) or (
                "out of memory" in str(exc).lower()
            )
            if fast_oom_exit and is_oom:
                del ddp_model, model, optimizer
                torch.cuda.empty_cache()
                if rank == 0:
                    common.write_result(
                        _resolve_out_file(),
                        {
                            "method": method,
                            "dataset": dataset,
                            "partition": partition,
                            "world_size": world_size,
                            "dtype": dtype,
                            "oom": True,
                            "oom_stage": "step",
                            "oom_error": str(exc),
                        },
                    )
                sys.exit(1)
            raise

        if is_pipe and model is not None:
            model.flush_comm()

    inner_timers_ms = None
    if inner_timers and method == "dgraph" and not bench_res["oom"]:
        inner_timers_ms = {}
        for name, vals in TimingReport._timers.items():
            post_warmup = [float(v) for v in vals[warmup:]]
            inner_timers_ms[name] = common.summarize_ms(post_warmup)

    if rank == 0:
        payload = {
            "method": method,
            "dataset": dataset,
            "partition": partition,
            "partition_sha256": part_sha,
            "world_size": world_size,
            "dtype": dtype,
            "hidden_dims": hidden_dims,
            "num_layers": num_layers,
            "in_dim": in_dim,
            "num_classes": num_classes,
            "num_nodes": num_nodes,
            "normalize_adj": normalize_adj,
            "loss_mode": loss_mode,
            "warmup": warmup,
            "trials": trials,
            "inner_timers": inner_timers,
            "smooth_factor": smooth_factor if is_pipe else None,
            "cache_input_features": cache_input_features if is_pipe else None,
            "layer0_grad_comm": layer0_grad_comm if is_pipe else None,
            "c": c if method == "cagnet15d" else None,
            "overlap": overlap if method in ("cagnet1d", "cagnet15d") else None,
            "mult_order": mult_order if method.startswith("cagnet") else None,
            "comm_bytes_per_step": comm_bytes_per_step,
            "comm_mb_per_step": comm_mb_per_step,
            "comm_bytes_per_rank": comm_bytes_per_rank,
            "max_comm_bytes_per_rank": max(comm_bytes_per_rank),
            "inner_timers_ms": inner_timers_ms,
            "metadata": common.collect_metadata(),
            **bench_res,
        }
        common.write_result(_resolve_out_file(), payload)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    fire.Fire(main)
