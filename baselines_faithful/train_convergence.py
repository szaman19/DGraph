"""Multi-epoch full-graph GCN convergence & time-to-accuracy benchmark.

Compares exact DGraph against PipeGCN / PipeGCN-GF, Partition-and-Drop, and
ported PASSIONLab/CAGNET under identical SHA-256-verified partitions,
hyperparameters, and initial weights.
"""

from __future__ import annotations

import gc
import math
import sys
import time
from pathlib import Path
from typing import Optional

import fire
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from DGraph.Communicator import Communicator
from DGraph.distributed import HaloExchange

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
    DGraphGCNLayer,
    DGraphGCNModel,
    compute_dgraph_comm_bytes,
    prepare_dgraph_state,
)
from baselines_faithful.pipegcn import (
    VALID_PIPE_MODES,
    PipeGCNModel,
    build_pipegcn_adj,
    compute_pipegcn_comm_bytes,
)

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
    "partdrop",
    *VALID_PIPE_MODES,
    "cagnet1d",
    "cagnet15d",
    "cagnet2d",
)


class PartitionDropGCNModel(nn.Module):
    """3-layer GCN dropping all cross-partition edges (local CSR SpMM only)."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        adj_pair: tuple[torch.Tensor, torch.Tensor],
        num_layers: int = 3,
    ):
        super().__init__()
        assert num_layers >= 2, f"Expected num_layers >= 2, got {num_layers}"
        self.convs = nn.ModuleList()
        self.convs.append(DGraphGCNLayer(in_channels, hidden_channels, apply_relu=True))
        for _ in range(num_layers - 2):
            self.convs.append(DGraphGCNLayer(hidden_channels, hidden_channels, apply_relu=True))
        self.convs.append(DGraphGCNLayer(hidden_channels, out_channels, apply_relu=False))
        self.adj_pair = adj_pair
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers

    def forward(self, x_local: torch.Tensor) -> torch.Tensor:
        x = x_local
        for conv in self.convs:
            x = conv(x, self.adj_pair)
        return x


def _build_local_only_adj(
    edge_index_e2: torch.Tensor,
    node_rank_placement: torch.Tensor,
    local_ids: torch.Tensor,
    num_nodes: int,
    rank: int,
    device: torch.device,
    dtype: torch.dtype,
    edge_weight: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Build local-only CSR adjacency pair after dropping all cross-rank edges."""
    intra_mask = (node_rank_placement[edge_index_e2[:, 0]] == rank) & (
        node_rank_placement[edge_index_e2[:, 1]] == rank
    )
    intra_global = edge_index_e2[intra_mask]
    intra_w = edge_weight[intra_mask] if edge_weight is not None else None

    g2l = torch.full((num_nodes,), -1, dtype=torch.long)
    g2l[local_ids] = torch.arange(local_ids.numel(), dtype=torch.long)
    intra_local = torch.stack([g2l[intra_global[:, 0]], g2l[intra_global[:, 1]]], dim=1)
    assert (intra_local >= 0).all().item(), "Invalid local edge index mapping in partdrop"

    adj_csr, adj_t_csr = common.create_sparse_adj(
        intra_local,
        num_local_nodes=int(local_ids.numel()),
        num_halo_nodes=0,
        device=device,
        dtype=dtype,
        edge_weight=intra_w,
    )
    return adj_csr, adj_t_csr, int(intra_local.size(0))


def _slice_local_features(
    node_feat: np.ndarray | torch.Tensor,
    local_ids: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    if isinstance(node_feat, torch.Tensor):
        return node_feat[local_ids].to(device=device, dtype=dtype)
    sl_np = np.asarray(node_feat[local_ids.numpy()])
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


@torch.no_grad()
def _evaluate_accuracy(
    logits: torch.Tensor,
    local_labels: torch.Tensor,
    val_mask: torch.Tensor,
    test_mask: torch.Tensor,
    world_size: int,
    device: torch.device,
) -> tuple[float, float]:
    preds = logits.argmax(dim=-1)
    val_correct = int((preds[val_mask] == local_labels[val_mask]).sum().item())
    val_total = int(val_mask.sum().item())
    test_correct = int((preds[test_mask] == local_labels[test_mask]).sum().item())
    test_total = int(test_mask.sum().item())

    counts = torch.tensor(
        [val_correct, val_total, test_correct, test_total],
        dtype=torch.long,
        device=device,
    )
    if world_size > 1:
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
    vc, vt, tc, tt = [int(x) for x in counts.tolist()]
    val_acc = float(vc) / float(vt) if vt > 0 else 0.0
    test_acc = float(tc) / float(tt) if tt > 0 else 0.0
    return val_acc, test_acc


@torch.no_grad()
def _sync_eval_weights(src_model: nn.Module, eval_model: nn.Module) -> None:
    """Copy linear weights from trained model to exact eval model without touching PipeGCN caches."""
    for src_conv, dst_conv in zip(src_model.convs, eval_model.convs):
        dst_conv.linear.weight.copy_(src_conv.linear.weight)
        dst_conv.linear.bias.copy_(src_conv.linear.bias)


def main(
    method: str = "dgraph",
    dataset: str = "products",
    partition: str = "metis",
    dtype: str = "fp32",
    hidden_dims: int = 128,
    num_layers: int = 3,
    epochs: int = 300,
    eval_every: int = 5,
    lr: float = 0.01,
    seed: int = 42,
    normalize_adj: bool = True,
    smooth_factor: float = 0.95,
    cache_input_features: bool = True,
    layer0_grad_comm: bool = False,
    c: int = 2,
    overlap: bool = True,
    mult_order: str = "aggr_first",
    output_dir: str = str(_THIS_DIR / "results" / "fullgraph"),
    output_path: Optional[str] = None,
    root_dir: Optional[str] = None,
    partition_dir: Optional[str] = None,
):
    """Train a multi-layer full-graph GCN for N epochs and save per-epoch convergence JSON."""
    method = method.lower()
    assert method in _VALID_METHODS, (
        f"Unsupported method '{method}'. Choose from: {_VALID_METHODS}."
    )
    assert dataset in _NUM_CLASSES, (
        f"Unsupported dataset '{dataset}'. Choose from: {list(_NUM_CLASSES)}."
    )
    assert partition in ("metis", "round_robin", "block"), (
        f"Unsupported partition '{partition}'."
    )
    assert dtype in _DTYPE_MAP, f"Unsupported dtype '{dtype}'."
    assert mult_order in ("aggr_first", "auto"), (
        f"Unsupported mult_order '{mult_order}'. Choose 'aggr_first' or 'auto'."
    )

    torch_dtype = _DTYPE_MAP[dtype]
    num_classes = _NUM_CLASSES[dataset]
    is_pipe = method in VALID_PIPE_MODES

    common.disable_dgraph_timing_report()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    rank, world_size, local_rank = common.setup_distributed("nccl")
    device = torch.device(f"cuda:{local_rank}")

    if method == "cagnet15d":
        assert c >= 2 and world_size >= c * c and world_size % c == 0, (
            f"cagnet15d (c={c}) requires world_size >= {c * c} and divisible by {c}, got {world_size}"
        )
    if method == "cagnet2d":
        p_grid = math.isqrt(world_size)
        assert world_size >= 4 and p_grid * p_grid == world_size, (
            f"cagnet2d requires square world_size >= 4, got {world_size}"
        )

    # DGraph Communicator needed for exact DGraph and non-mutating eval of PipeGCN
    comm: Optional[Communicator] = None
    if method == "dgraph" or is_pipe:
        comm = Communicator.init_process_group("nccl")

    ogb_root = Path(root_dir) if root_dir is not None else common._DEFAULT_OGB_ROOT
    part_dir = Path(partition_dir) if partition_dir is not None else common._DEFAULT_PARTITION_DIR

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
    local_node_features = _slice_local_features(node_feat, local_ids, torch_dtype, device)
    local_labels = _slice_local_labels(labels, local_ids, device)
    local_masks = common.build_local_split_masks(node_rank_placement, split_idx, rank)
    train_mask = local_masks["train"].to(device)
    val_mask = local_masks["valid"].to(device)
    test_mask = local_masks["test"].to(device)

    local_train_t = torch.tensor([int(train_mask.sum().item())], dtype=torch.long, device=device)
    if world_size > 1:
        dist.all_reduce(local_train_t, op=dist.ReduceOp.SUM)
    global_train_count = int(local_train_t.item())
    in_dim = int(local_node_features.shape[1])

    edge_index_norm, edge_weight = prepare_graph_edges(
        edge_index_e2, num_nodes=num_nodes, normalize_adj=normalize_adj, dtype=torch_dtype
    )
    total_edges = int(edge_index_norm.size(0))
    cross_edges = int(
        (node_rank_placement[edge_index_norm[:, 0]] != node_rank_placement[edge_index_norm[:, 1]])
        .sum()
        .item()
    )

    comm_pattern = None
    adj_sparse = None
    eval_model = None
    local_comm_bytes = 0

    if method == "dgraph":
        assert comm is not None
        comm_pattern, adj_sparse = prepare_dgraph_state(
            edge_index_e2=edge_index_norm,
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
        common.seed_everything(seed)
        model = DGraphGCNModel(
            in_channels=in_dim,
            hidden_channels=hidden_dims,
            out_channels=num_classes,
            halo_exchanger=HaloExchange(comm),
            num_layers=num_layers,
        ).to(device=device, dtype=torch_dtype)
    elif is_pipe:
        assert comm is not None
        comm_pattern, adj_sparse = prepare_dgraph_state(
            edge_index_e2=edge_index_norm,
            node_rank_placement=node_rank_placement,
            rank=rank,
            world_size=world_size,
            device=device,
            dtype=torch_dtype,
            edge_weight=edge_weight,
        )
        adj_pair = build_pipegcn_adj(
            comm_pattern=comm_pattern,
            edge_index_e2=edge_index_norm,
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
        common.seed_everything(seed)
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
        eval_model = DGraphGCNModel(
            in_channels=in_dim,
            hidden_channels=hidden_dims,
            out_channels=num_classes,
            halo_exchanger=HaloExchange(comm),
            num_layers=num_layers,
        ).to(device=device, dtype=torch_dtype)
        eval_model.eval()
    elif method == "cagnet1d":
        state = build_cagnet1d_state(
            edge_index_e2=edge_index_norm,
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
        common.seed_everything(seed)
        model = CAGNETModel(
            in_channels=in_dim,
            hidden_channels=hidden_dims,
            out_channels=num_classes,
            state=state,
            num_layers=num_layers,
            mult_order=mult_order,
        ).to(device=device, dtype=torch_dtype)
    elif method == "cagnet15d":
        state = build_cagnet15d_state(
            edge_index_e2=edge_index_norm,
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
        common.seed_everything(seed)
        model = CAGNETModel(
            in_channels=in_dim,
            hidden_channels=hidden_dims,
            out_channels=num_classes,
            state=state,
            num_layers=num_layers,
            mult_order=mult_order,
        ).to(device=device, dtype=torch_dtype)
    elif method == "cagnet2d":
        state = build_cagnet2d_state(
            edge_index_e2=edge_index_norm,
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
        common.seed_everything(seed)
        model = CAGNETModel(
            in_channels=in_dim,
            hidden_channels=hidden_dims,
            out_channels=num_classes,
            state=state,
            num_layers=num_layers,
            mult_order=mult_order,
        ).to(device=device, dtype=torch_dtype)
    else:  # partdrop
        adj_local_csr, adj_local_t_csr, _ = _build_local_only_adj(
            edge_index_e2=edge_index_norm,
            node_rank_placement=node_rank_placement,
            local_ids=local_ids,
            num_nodes=num_nodes,
            rank=rank,
            device=device,
            dtype=torch_dtype,
            edge_weight=edge_weight,
        )
        local_comm_bytes = 0
        common.seed_everything(seed)
        model = PartitionDropGCNModel(
            in_channels=in_dim,
            hidden_channels=hidden_dims,
            out_channels=num_classes,
            adj_pair=(adj_local_csr, adj_local_t_csr),
            num_layers=num_layers,
        ).to(device=device, dtype=torch_dtype)

    del edge_index_e2, edge_index_norm, edge_weight, node_feat, labels, split_idx, local_ids, local_masks
    gc.collect()

    comm_bytes_per_rank = [None] * world_size
    if world_size > 1:
        dist.all_gather_object(comm_bytes_per_rank, int(local_comm_bytes))
    else:
        comm_bytes_per_rank = [int(local_comm_bytes)]
    comm_mb_per_step = (float(sum(comm_bytes_per_rank)) / float(world_size)) / (1024.0 ** 2)

    ddp_model = (
        DDP(model, device_ids=[local_rank], output_device=local_rank)
        if world_size > 1
        else model
    )
    optimizer = optim.Adam(ddp_model.parameters(), lr=lr)

    if rank == 0:
        print(
            f"[train_convergence] method={method} dataset={dataset} partition={partition} "
            f"(sha={part_sha}) W={world_size} H={hidden_dims} epochs={epochs} lr={lr} "
            f"seed={seed} comm_mb_per_step={comm_mb_per_step:.2f} "
            f"cross_edges={cross_edges}/{total_edges}",
            flush=True,
        )

    torch.cuda.reset_peak_memory_stats(device)
    if world_size > 1:
        dist.barrier()
    torch.cuda.synchronize(device)

    history: list[dict] = []
    cum_wall_time_s = 0.0

    for epoch in range(1, epochs + 1):
        ddp_model.train()
        if world_size > 1:
            dist.barrier()
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()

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
            loss_mode="ce",
        )
        loss.backward()
        optimizer.step()

        torch.cuda.synchronize(device)
        if world_size > 1:
            dist.barrier()
        step_time_s = time.perf_counter() - t0
        cum_wall_time_s += step_time_s

        loss_t = loss.detach().clone()
        if world_size > 1:
            dist.all_reduce(loss_t, op=dist.ReduceOp.SUM)
        train_loss = float(loss_t.item() / float(world_size))

        val_acc: Optional[float] = None
        test_acc: Optional[float] = None
        if epoch == 1 or (epoch % eval_every == 0) or epoch == epochs:
            ddp_model.eval()
            with torch.no_grad():
                if method == "dgraph":
                    eval_logits = model(local_node_features, comm_pattern, adj_sparse)
                elif is_pipe:
                    assert eval_model is not None
                    _sync_eval_weights(model, eval_model)
                    eval_logits = eval_model(local_node_features, comm_pattern, adj_sparse)
                else:
                    eval_logits = model(local_node_features)
                val_acc, test_acc = _evaluate_accuracy(
                    eval_logits, local_labels, val_mask, test_mask, world_size, device
                )
            if rank == 0:
                print(
                    f"[epoch {epoch:3d}/{epochs}] wall={cum_wall_time_s:6.2f}s "
                    f"step={step_time_s * 1e3:6.2f}ms loss={train_loss:.5f} "
                    f"val_acc={val_acc:.4f} test_acc={test_acc:.4f}",
                    flush=True,
                )

        history.append(
            {
                "epoch": epoch,
                "wall_time_s": float(cum_wall_time_s),
                "step_time_s": float(step_time_s),
                "train_loss": train_loss,
                "val_acc": val_acc,
                "test_acc": test_acc,
            }
        )

    if is_pipe:
        model.flush_comm()

    local_peak = int(torch.cuda.max_memory_allocated(device))
    if world_size > 1:
        peak_list = [None] * world_size
        dist.all_gather_object(peak_list, local_peak)
    else:
        peak_list = [local_peak]
    max_peak_bytes = max(int(x) for x in peak_list)

    if rank == 0:
        final_rec = history[-1]
        best_val_rec = max(
            (h for h in history if h["val_acc"] is not None),
            key=lambda h: h["val_acc"],
        )
        payload = {
            "method": method,
            "dataset": dataset,
            "partition": partition,
            "partition_sha256": part_sha,
            "world_size": world_size,
            "dtype": dtype,
            "hidden_dims": hidden_dims,
            "num_layers": num_layers,
            "epochs": epochs,
            "eval_every": eval_every,
            "lr": lr,
            "dropout": 0.0,
            "seed": seed,
            "normalize_adj": normalize_adj,
            "smooth_factor": smooth_factor if is_pipe else None,
            "cache_input_features": cache_input_features if is_pipe else None,
            "layer0_grad_comm": layer0_grad_comm if is_pipe else None,
            "c": c if method == "cagnet15d" else None,
            "overlap": overlap if method in ("cagnet1d", "cagnet15d") else None,
            "mult_order": mult_order if method.startswith("cagnet") else None,
            "in_dim": in_dim,
            "num_classes": num_classes,
            "num_nodes": num_nodes,
            "total_edges_with_self_loops": total_edges,
            "cross_partition_edges": cross_edges,
            "comm_mb_per_step": comm_mb_per_step,
            "max_peak_memory_gb": max_peak_bytes / (1024.0 ** 3),
            "total_train_wall_time_s": float(cum_wall_time_s),
            "mean_step_ms": float(np.mean([h["step_time_s"] for h in history]) * 1e3),
            "median_step_ms": float(np.median([h["step_time_s"] for h in history]) * 1e3),
            "final_train_loss": final_rec["train_loss"],
            "final_val_acc": final_rec["val_acc"],
            "final_test_acc": final_rec["test_acc"],
            "best_val_acc": best_val_rec["val_acc"],
            "best_val_epoch": best_val_rec["epoch"],
            "test_acc_at_best_val": best_val_rec["test_acc"],
            "history": history,
            "metadata": common.collect_metadata(),
        }
        out_file = (
            Path(output_path)
            if output_path is not None
            else Path(output_dir) / f"convergence_{dataset}_{method}_{partition}_W{world_size}_{dtype}.json"
        )
        common.write_result(out_file, payload)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    fire.Fire(main)
