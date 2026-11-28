"""DGraph 3-layer aggregate-then-transform GCN baseline."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from DGraph.distributed import CommunicationPattern, HaloExchange, build_communication_pattern
from DGraph.utils.TimingReport import TimingReport

from baselines_faithful import common
from baselines_faithful._loss import compute_halo_recv_inv_perm, elem_size_bytes


class DGraphGCNLayer(nn.Module):
    """Aggregate-then-transform GCN layer using PrecomputedTransposeSpMM."""

    def __init__(self, in_channels: int, out_channels: int, apply_relu: bool = True):
        super().__init__()
        self.linear = nn.Linear(in_channels, out_channels)
        self.act = nn.ReLU() if apply_relu else None

    def forward(
        self,
        x_aug: torch.Tensor,
        adj_sparse: Tuple[torch.Tensor, torch.Tensor] | torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(adj_sparse, tuple):
            agg = common.PrecomputedTransposeSpMM.apply(adj_sparse[0], adj_sparse[1], x_aug)
        else:
            agg = torch.sparse.mm(adj_sparse, x_aug)
        out = self.linear(agg)
        if self.act is not None:
            out = self.act(out)
        return out


class DGraphGCNModel(nn.Module):
    """3-layer DGraph GCN (in_dim -> H -> H -> num_classes; ReLU on layers 1-2, linear output)."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        halo_exchanger: HaloExchange,
        num_layers: int = 3,
    ):
        super().__init__()
        assert num_layers >= 2, f"Expected num_layers >= 2, got {num_layers}"
        self.convs = nn.ModuleList()
        self.convs.append(DGraphGCNLayer(in_channels, hidden_channels, apply_relu=True))
        for _ in range(num_layers - 2):
            self.convs.append(DGraphGCNLayer(hidden_channels, hidden_channels, apply_relu=True))
        self.convs.append(DGraphGCNLayer(hidden_channels, out_channels, apply_relu=False))
        self.halo_exchanger = halo_exchanger
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers

    def forward(
        self,
        x: torch.Tensor,
        comm_pattern: CommunicationPattern,
        adj_sparse: Optional[Tuple[torch.Tensor, torch.Tensor] | torch.Tensor] = None,
    ) -> torch.Tensor:
        adj = adj_sparse if adj_sparse is not None else comm_pattern.local_edge_list
        for counter, conv in enumerate(self.convs, start=1):
            with TimingReport(f"feature-exchange-{counter}"):
                boundary_features = self.halo_exchanger(x, comm_pattern)

            with TimingReport(f"process-{counter}"):
                x_aug = torch.cat([x, boundary_features], dim=0)
                x = conv(x_aug, adj)
        return x


def build_dgraph_adj(
    comm_pattern: CommunicationPattern,
    edge_index_e2: Optional[torch.Tensor] = None,
    node_rank_placement: Optional[torch.Tensor] = None,
    rank: int = 0,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.float32,
    edge_weight: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build ``(adj_csr, adj_t_csr)`` matching ``comm_pattern.local_edge_list`` and recv_buffer order."""
    local_weight = None
    if edge_weight is not None:
        assert edge_index_e2 is not None and node_rank_placement is not None
        local_mask = node_rank_placement[edge_index_e2[:, 1]] == rank
        local_weight = edge_weight[local_mask]

    edges = comm_pattern.local_edge_list
    if edge_index_e2 is not None and node_rank_placement is not None:
        inv_perm = compute_halo_recv_inv_perm(edge_index_e2, node_rank_placement, rank)
        if inv_perm is not None:
            num_local = comm_pattern.num_local_vertices
            edges = edges.clone()
            halo_mask = edges[:, 0] >= num_local
            edges[halo_mask, 0] = num_local + inv_perm[edges[halo_mask, 0] - num_local]

    return common.create_sparse_adj(
        edges,
        num_local_nodes=comm_pattern.num_local_vertices,
        num_halo_nodes=comm_pattern.num_halo_vertices,
        device=device,
        dtype=dtype,
        edge_weight=local_weight,
    )


def prepare_dgraph_state(
    edge_index_e2: torch.Tensor,
    node_rank_placement: torch.Tensor,
    rank: int,
    world_size: int,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.float32,
    edge_weight: Optional[torch.Tensor] = None,
) -> Tuple[CommunicationPattern, Tuple[torch.Tensor, torch.Tensor]]:
    """Build DGraph CommunicationPattern and precomputed CSR adjacency pair."""
    comm_pattern = build_communication_pattern(
        edge_index_e2, node_rank_placement, rank, world_size
    )
    adj_pair = build_dgraph_adj(
        comm_pattern=comm_pattern,
        edge_index_e2=edge_index_e2,
        node_rank_placement=node_rank_placement,
        rank=rank,
        device=device,
        dtype=dtype,
        edge_weight=edge_weight,
    )
    return comm_pattern, adj_pair


def compute_dgraph_comm_bytes(
    comm_pattern: CommunicationPattern,
    in_channels: int,
    hidden_channels: int,
    num_layers: int = 3,
    dtype: torch.dtype = torch.float32,
) -> int:
    """Exact communication bytes per rank per step (fwd + symmetric bwd across all layers)."""
    layer_dims = [in_channels] + [hidden_channels] * (num_layers - 1)
    elem_bytes = elem_size_bytes(dtype)
    num_send = int(comm_pattern.send_offset[-1].item())
    return sum(num_send * f_dim * elem_bytes * 2 for f_dim in layer_dims)
