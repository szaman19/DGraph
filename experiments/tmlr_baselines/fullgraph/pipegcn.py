"""PipeGCN (Wan et al., ICLR 2022) built on DGraph's CommunicationPattern."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.distributed as dist
import torch.nn as nn

from DGraph.distributed import CommunicationPattern

import common
from fullgraph._loss import compute_halo_recv_inv_perm, elem_size_bytes


@dataclass
class PipeGCNLayerState:
    adj_local_csr: torch.Tensor
    adj_local_t_csr: torch.Tensor
    adj_halo_csr: Optional[torch.Tensor]
    adj_halo_t_csr: Optional[torch.Tensor]
    send_local_idx: torch.Tensor
    send_splits_scaled: List[int]
    recv_splits_scaled: List[int]
    num_local: int
    num_halo: int
    total_send: int
    world_size: int
    feature_dim: int
    cached_halo: torch.Tensor
    cached_grad_send: torch.Tensor

    def reset_cache(self) -> None:
        self.cached_halo.zero_()
        self.cached_grad_send.zero_()


def build_pipegcn_shared_adjs(
    comm_pattern: CommunicationPattern,
    edge_index_e2: Optional[torch.Tensor] = None,
    node_rank_placement: Optional[torch.Tensor] = None,
    rank: int = 0,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.float32,
    edge_weight: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Split ``comm_pattern.local_edge_list`` into intra-rank and halo CSR pairs."""
    num_local = comm_pattern.num_local_vertices
    num_halo = comm_pattern.num_halo_vertices
    local_edge_list = comm_pattern.local_edge_list

    local_weight = None
    if edge_weight is not None:
        assert edge_index_e2 is not None and node_rank_placement is not None
        mask = node_rank_placement[edge_index_e2[:, 1]] == rank
        local_weight = edge_weight[mask]

    intra_mask = local_edge_list[:, 0] < num_local
    halo_mask = ~intra_mask

    intra_edges = local_edge_list[intra_mask]
    intra_w = local_weight[intra_mask] if local_weight is not None else None
    adj_local_csr, adj_local_t_csr = common.create_sparse_adj(
        intra_edges,
        num_local_nodes=num_local,
        num_halo_nodes=0,
        device=device,
        dtype=dtype,
        edge_weight=intra_w,
    )

    if num_halo > 0:
        halo_edges = local_edge_list[halo_mask].clone()
        halo_edges[:, 0] -= num_local
        if edge_index_e2 is not None and node_rank_placement is not None:
            inv_perm = compute_halo_recv_inv_perm(
                edge_index_e2, node_rank_placement, rank
            )
            if inv_perm is not None:
                halo_edges[:, 0] = inv_perm[halo_edges[:, 0]]
        halo_w = local_weight[halo_mask] if local_weight is not None else None
        adj_halo_csr, adj_halo_t_csr = common.create_sparse_adj(
            halo_edges,
            num_local_nodes=num_local,
            num_halo_nodes=0,
            device=device,
            dtype=dtype,
            edge_weight=halo_w,
            num_src_nodes=num_halo,
        )
    else:
        adj_halo_csr, adj_halo_t_csr = None, None

    return adj_local_csr, adj_local_t_csr, adj_halo_csr, adj_halo_t_csr


def build_pipegcn_layer_state(
    comm_pattern: CommunicationPattern,
    shared_adjs: tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]],
    feature_dim: int,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.float32,
) -> PipeGCNLayerState:
    adj_local_csr, adj_local_t_csr, adj_halo_csr, adj_halo_t_csr = shared_adjs
    num_local = comm_pattern.num_local_vertices
    num_halo = comm_pattern.num_halo_vertices
    total_send = int(comm_pattern.send_offset[-1].item())

    send_splits = (comm_pattern.send_offset[1:] - comm_pattern.send_offset[:-1]).tolist()
    recv_splits = (comm_pattern.recv_offset[1:] - comm_pattern.recv_offset[:-1]).tolist()
    send_splits_scaled = [int(s) * feature_dim for s in send_splits]
    recv_splits_scaled = [int(r) * feature_dim for r in recv_splits]

    dev = torch.device(device)
    send_local_idx = comm_pattern.send_local_idx.to(device=dev, dtype=torch.long)
    cached_halo = torch.zeros((num_halo, feature_dim), dtype=dtype, device=dev)
    cached_grad_send = torch.zeros((total_send, feature_dim), dtype=dtype, device=dev)

    return PipeGCNLayerState(
        adj_local_csr=adj_local_csr,
        adj_local_t_csr=adj_local_t_csr,
        adj_halo_csr=adj_halo_csr,
        adj_halo_t_csr=adj_halo_t_csr,
        send_local_idx=send_local_idx,
        send_splits_scaled=send_splits_scaled,
        recv_splits_scaled=recv_splits_scaled,
        num_local=num_local,
        num_halo=num_halo,
        total_send=total_send,
        world_size=comm_pattern.world_size,
        feature_dim=feature_dim,
        cached_halo=cached_halo,
        cached_grad_send=cached_grad_send,
    )


class PipeGCNSpMM(torch.autograd.Function):
    """Pipelined asynchronous halo exchange overlapped with intra-rank + stale-halo SpMM."""

    @staticmethod
    def forward(ctx, x_local: torch.Tensor, state: PipeGCNLayerState) -> torch.Tensor:
        ctx.state = state
        feat_dim = x_local.size(1)

        work = None
        fresh_halo: Optional[torch.Tensor] = None
        if state.world_size > 1:
            send_buf = (
                x_local[state.send_local_idx].contiguous()
                if state.total_send > 0
                else torch.empty((0, feat_dim), dtype=x_local.dtype, device=x_local.device)
            )
            fresh_halo = torch.empty(
                (state.num_halo, feat_dim), dtype=x_local.dtype, device=x_local.device
            )
            work = dist.all_to_all_single(
                fresh_halo.view(-1),
                send_buf.view(-1),
                output_split_sizes=state.recv_splits_scaled,
                input_split_sizes=state.send_splits_scaled,
                async_op=True,
            )

        agg = torch.sparse.mm(state.adj_local_csr, x_local.contiguous())
        if state.num_halo > 0 and state.adj_halo_csr is not None:
            agg = agg + torch.sparse.mm(state.adj_halo_csr, state.cached_halo)

        if work is not None and fresh_halo is not None:
            work.wait()
            state.cached_halo = fresh_halo.detach()

        return agg

    @staticmethod
    def backward(ctx, grad_agg: torch.Tensor):
        state: PipeGCNLayerState = ctx.state
        grad_agg_c = grad_agg.contiguous()
        feat_dim = grad_agg_c.size(1)

        work = None
        fresh_grad_send: Optional[torch.Tensor] = None
        if state.world_size > 1:
            if state.num_halo > 0 and state.adj_halo_t_csr is not None:
                grad_halo_cur = torch.sparse.mm(state.adj_halo_t_csr, grad_agg_c).contiguous()
            else:
                grad_halo_cur = torch.empty(
                    (0, feat_dim), dtype=grad_agg_c.dtype, device=grad_agg_c.device
                )
            fresh_grad_send = torch.empty(
                (state.total_send, feat_dim),
                dtype=grad_agg_c.dtype,
                device=grad_agg_c.device,
            )
            work = dist.all_to_all_single(
                fresh_grad_send.view(-1),
                grad_halo_cur.view(-1),
                output_split_sizes=state.send_splits_scaled,
                input_split_sizes=state.recv_splits_scaled,
                async_op=True,
            )

        grad_x = torch.sparse.mm(state.adj_local_t_csr, grad_agg_c)
        if state.total_send > 0:
            grad_x.index_add_(0, state.send_local_idx, state.cached_grad_send)

        if work is not None and fresh_grad_send is not None:
            work.wait()
            state.cached_grad_send = fresh_grad_send.detach()

        return grad_x, None


class PipeGCNHaloLayer(nn.Module):
    """PipeGCN layer: async pipelined aggregate-then-transform."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        state: PipeGCNLayerState,
        apply_relu: bool = True,
    ):
        super().__init__()
        self.linear = nn.Linear(in_channels, out_channels)
        self.act = nn.ReLU() if apply_relu else None
        self.state = state

    def forward(self, x_local: torch.Tensor) -> torch.Tensor:
        agg = PipeGCNSpMM.apply(x_local, self.state)
        out = self.linear(agg)
        if self.act is not None:
            out = self.act(out)
        return out


class PipeGCNModel(nn.Module):
    """3-layer PipeGCN (in_dim -> H -> H -> num_classes; ReLU on layers 1-2, linear output)."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        comm_pattern: CommunicationPattern,
        shared_adjs: tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]],
        num_layers: int = 3,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        assert num_layers >= 2, f"Expected num_layers >= 2, got {num_layers}"
        layer_in_dims = [in_channels] + [hidden_channels] * (num_layers - 1)
        layer_out_dims = [hidden_channels] * (num_layers - 1) + [out_channels]

        self.convs = nn.ModuleList()
        for idx, (f_in, f_out) in enumerate(zip(layer_in_dims, layer_out_dims)):
            st = build_pipegcn_layer_state(
                comm_pattern=comm_pattern,
                shared_adjs=shared_adjs,
                feature_dim=f_in,
                device=device,
                dtype=dtype,
            )
            self.convs.append(
                PipeGCNHaloLayer(
                    f_in,
                    f_out,
                    state=st,
                    apply_relu=(idx < num_layers - 1),
                )
            )
        self.comm_pattern = comm_pattern
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers

    def reset_cache(self) -> None:
        for conv in self.convs:
            conv.state.reset_cache()

    def forward(self, x_local: torch.Tensor) -> torch.Tensor:
        x = x_local
        for conv in self.convs:
            x = conv(x)
        return x


def compute_pipegcn_comm_bytes(
    comm_pattern: CommunicationPattern,
    in_channels: int,
    hidden_channels: int,
    num_layers: int = 3,
    dtype: torch.dtype = torch.float32,
) -> int:
    """Exact communication bytes per rank per step (identical boundary volume to DGraph)."""
    layer_dims = [in_channels] + [hidden_channels] * (num_layers - 1)
    elem_bytes = elem_size_bytes(dtype)
    num_send = int(comm_pattern.send_offset[-1].item())
    return sum(num_send * f_dim * elem_bytes * 2 for f_dim in layer_dims)
