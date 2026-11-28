"""Shared loss, edge-normalization, and dtype helpers for fullgraph baselines."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from DGraph.distributed.commInfo import compute_halo_vertices

from baselines_faithful import common


def compute_halo_recv_inv_perm(
    edge_index_e2: torch.Tensor,
    node_rank_placement: torch.Tensor,
    rank: int,
) -> Optional[torch.Tensor]:
    """Map global-ID-sorted halo indices (commInfo) to (src_rank, src_global) recv_buffer slots."""
    halo_verts = compute_halo_vertices(edge_index_e2, node_rank_placement, rank)
    if halo_verts.numel() == 0:
        return None
    halo_ranks = node_rank_placement[halo_verts]
    perm = torch.argsort(halo_ranks, stable=True)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(perm.numel(), dtype=torch.long, device=perm.device)
    return inv_perm


def elem_size_bytes(dtype: torch.dtype) -> int:
    return int(torch.empty((), dtype=dtype).element_size())


def prepare_graph_edges(
    edge_index_e2: torch.Tensor,
    num_nodes: int,
    normalize_adj: bool = True,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Optionally compute symmetric GCN normalization weights matching PyG GCNConv."""
    if normalize_adj:
        return common.compute_gcn_norm_e2(
            edge_index_e2, num_nodes=num_nodes, add_self_loops=True, dtype=dtype
        )
    return edge_index_e2, None


def compute_distributed_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    train_mask: torch.Tensor,
    global_train_count: int,
    world_size: int,
    loss_mode: str = "ce",
) -> torch.Tensor:
    """Compute loss whose DDP-averaged gradient matches single-GPU full-batch training.

    In ``ce`` mode, scales local ``CrossEntropyLoss(reduction='sum')`` by
    ``world_size / global_train_count`` so DDP's ``1 / world_size`` gradient
    averaging yields the exact global mean cross-entropy gradient even when
    ranks hold unequal numbers of training nodes (including 0).
    """
    if loss_mode == "sum":
        return logits.sum() * float(world_size)
    if loss_mode != "ce":
        raise ValueError(f"Unsupported loss_mode '{loss_mode}'. Expected 'ce' or 'sum'.")
    if global_train_count == 0:
        return logits.sum() * 0.0
    local_count = int(train_mask.sum().item())
    if local_count == 0:
        return logits.sum() * 0.0
    scale = float(world_size) / float(global_train_count)
    return (
        F.cross_entropy(
            logits[train_mask].float(),
            labels[train_mask].reshape(-1).long(),
            reduction="sum",
        )
        * scale
    )
