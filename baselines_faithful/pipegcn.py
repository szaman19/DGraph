"""Faithful PipeGCN / PipeGCN-GF (Wan et al., ICLR 2022) on DGraph's CommunicationPattern.

Implements:
1. Single unified CSR SpMM over ``[x_local, cached_halo]`` matching DGraph's
   ``PrecomputedTransposeSpMM`` geometry (eliminating unnecessary 4-CSR splits).
2. True inter-iteration asynchronous pipelining via dedicated ``fwd_group`` /
   ``bwd_group`` communicators and pre-allocated ping-pong buffers: layer ``l``'s
   async ``all_to_all_single`` launched in iteration ``t`` is awaited at layer
   ``l`` of iteration ``t + 1`` rather than blocking at the end of layer ``l``.
3. Historical feature and gradient EMA smoothing (``PipeGCN-F``, ``PipeGCN-G``,
   ``PipeGCN-GF``; Wan et al. Eqs. 5-6) with decay ``smooth_factor`` (default 0.95).
4. Optional static layer-0 input feature caching (``cache_input_features=True``)
   and omission of unused layer-0 input gradient buffers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn

from DGraph.distributed import CommunicationPattern

from baselines_faithful import common
from baselines_faithful._loss import compute_halo_recv_inv_perm, elem_size_bytes

VALID_PIPE_MODES = ("pipegcn", "pipegcn_f", "pipegcn_g", "pipegcn_gf")


def _resolve_smoothing_flags(pipe_mode: str) -> Tuple[bool, bool]:
    mode = pipe_mode.lower()
    if mode == "pipegcn":
        return False, False
    if mode == "pipegcn_f":
        return True, False
    if mode == "pipegcn_g":
        return False, True
    if mode == "pipegcn_gf":
        return True, True
    raise ValueError(
        f"Unsupported pipe_mode '{pipe_mode}'. Choose from {VALID_PIPE_MODES}."
    )


@dataclass
class PipeGCNLayerState:
    adj_csr: torch.Tensor
    adj_t_csr: torch.Tensor
    send_local_idx: torch.Tensor
    send_splits_scaled: List[int]
    recv_splits_scaled: List[int]
    num_local: int
    num_halo: int
    total_send: int
    world_size: int
    feature_dim: int
    comm_enabled: bool
    needs_grad_comm: bool
    smooth_feat: bool
    smooth_grad: bool
    smooth_factor: float
    fwd_group: object
    bwd_group: object
    cached_halo: torch.Tensor
    recv_halo_buf: Optional[torch.Tensor]
    send_halo_buf: Optional[torch.Tensor]
    cached_grad_send: Optional[torch.Tensor]
    recv_grad_buf: Optional[torch.Tensor]
    send_grad_buf: Optional[torch.Tensor]
    fwd_work: object = None
    bwd_work: object = None
    fwd_initialized: bool = False
    bwd_initialized: bool = False

    def _apply_fwd_recv(self) -> None:
        if self.num_halo == 0 or self.recv_halo_buf is None:
            self.fwd_initialized = True
            return
        if not self.fwd_initialized or not self.smooth_feat:
            self.cached_halo.copy_(self.recv_halo_buf)
            self.fwd_initialized = True
        else:
            self.cached_halo.mul_(self.smooth_factor).add_(
                self.recv_halo_buf, alpha=1.0 - self.smooth_factor
            )

    def _apply_bwd_recv(self) -> None:
        if (
            self.total_send == 0
            or self.cached_grad_send is None
            or self.recv_grad_buf is None
        ):
            self.bwd_initialized = True
            return
        if not self.bwd_initialized or not self.smooth_grad:
            self.cached_grad_send.copy_(self.recv_grad_buf)
            self.bwd_initialized = True
        else:
            self.cached_grad_send.mul_(self.smooth_factor).add_(
                self.recv_grad_buf, alpha=1.0 - self.smooth_factor
            )

    def flush_comm(self) -> None:
        """Wait on any in-flight forward/backward async transfers and apply updates."""
        if self.fwd_work is not None:
            self.fwd_work.wait()
            self.fwd_work = None
            self._apply_fwd_recv()
        if self.bwd_work is not None:
            self.bwd_work.wait()
            self.bwd_work = None
            self._apply_bwd_recv()

    def reset_cache(self) -> None:
        self.flush_comm()
        self.cached_halo.zero_()
        self.fwd_initialized = False
        if self.cached_grad_send is not None:
            self.cached_grad_send.zero_()
        self.bwd_initialized = False


def build_pipegcn_adj(
    comm_pattern: CommunicationPattern,
    edge_index_e2: Optional[torch.Tensor] = None,
    node_rank_placement: Optional[torch.Tensor] = None,
    rank: int = 0,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.float32,
    edge_weight: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build single unified ``(adj_csr, adj_t_csr)`` matching DGraph's halo layout."""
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


def build_pipegcn_layer_state(
    comm_pattern: CommunicationPattern,
    adj_pair: Tuple[torch.Tensor, torch.Tensor],
    feature_dim: int,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.float32,
    comm_enabled: bool = True,
    needs_grad_comm: bool = True,
    smooth_feat: bool = True,
    smooth_grad: bool = True,
    smooth_factor: float = 0.95,
    fwd_group: object = None,
    bwd_group: object = None,
) -> PipeGCNLayerState:
    adj_csr, adj_t_csr = adj_pair
    num_local = comm_pattern.num_local_vertices
    num_halo = comm_pattern.num_halo_vertices
    total_send = int(comm_pattern.send_offset[-1].item())
    world_size = comm_pattern.world_size

    send_splits = (comm_pattern.send_offset[1:] - comm_pattern.send_offset[:-1]).tolist()
    recv_splits = (comm_pattern.recv_offset[1:] - comm_pattern.recv_offset[:-1]).tolist()
    send_splits_scaled = [int(s) * feature_dim for s in send_splits]
    recv_splits_scaled = [int(r) * feature_dim for r in recv_splits]

    dev = torch.device(device)
    send_local_idx = comm_pattern.send_local_idx.to(device=dev, dtype=torch.long)

    cached_halo = torch.zeros((num_halo, feature_dim), dtype=dtype, device=dev)
    recv_halo_buf = None
    send_halo_buf = None
    if world_size > 1 and comm_enabled:
        recv_halo_buf = torch.empty((num_halo, feature_dim), dtype=dtype, device=dev)
        send_halo_buf = torch.empty((total_send, feature_dim), dtype=dtype, device=dev)

    cached_grad_send = None
    recv_grad_buf = None
    send_grad_buf = None
    if world_size > 1 and needs_grad_comm:
        cached_grad_send = torch.zeros((total_send, feature_dim), dtype=dtype, device=dev)
        recv_grad_buf = torch.empty((total_send, feature_dim), dtype=dtype, device=dev)
        send_grad_buf = torch.empty((num_halo, feature_dim), dtype=dtype, device=dev)

    return PipeGCNLayerState(
        adj_csr=adj_csr,
        adj_t_csr=adj_t_csr,
        send_local_idx=send_local_idx,
        send_splits_scaled=send_splits_scaled,
        recv_splits_scaled=recv_splits_scaled,
        num_local=num_local,
        num_halo=num_halo,
        total_send=total_send,
        world_size=world_size,
        feature_dim=feature_dim,
        comm_enabled=comm_enabled,
        needs_grad_comm=needs_grad_comm,
        smooth_feat=smooth_feat,
        smooth_grad=smooth_grad,
        smooth_factor=float(smooth_factor),
        fwd_group=fwd_group,
        bwd_group=bwd_group,
        cached_halo=cached_halo,
        recv_halo_buf=recv_halo_buf,
        send_halo_buf=send_halo_buf,
        cached_grad_send=cached_grad_send,
        recv_grad_buf=recv_grad_buf,
        send_grad_buf=send_grad_buf,
    )


class PipeGCNSpMM(torch.autograd.Function):
    """Inter-iteration pipelined SpMM with optional EMA smoothing."""

    @staticmethod
    def forward(ctx, x_local: torch.Tensor, state: PipeGCNLayerState) -> torch.Tensor:
        ctx.state = state

        # 1. Finalize previous iteration's async feature transfer for this layer
        if state.fwd_work is not None:
            state.fwd_work.wait()
            state.fwd_work = None
            state._apply_fwd_recv()

        # 2. Launch async feature exchange for next iteration (overlapped across layers/bwd)
        x_det = x_local.detach()
        if state.world_size > 1 and state.comm_enabled:
            assert state.send_halo_buf is not None and state.recv_halo_buf is not None
            if state.total_send > 0:
                torch.index_select(x_det, 0, state.send_local_idx, out=state.send_halo_buf)
            state.fwd_work = dist.all_to_all_single(
                state.recv_halo_buf.view(-1),
                state.send_halo_buf.view(-1),
                output_split_sizes=state.recv_splits_scaled,
                input_split_sizes=state.send_splits_scaled,
                group=state.fwd_group,
                async_op=True,
            )

        # 3. Single unified CSR SpMM over [x_local, cached_halo]
        if state.num_halo > 0:
            x_aug = torch.cat([x_det, state.cached_halo], dim=0)
        else:
            x_aug = x_det.contiguous()
        return torch.sparse.mm(state.adj_csr, x_aug)

    @staticmethod
    def backward(ctx, grad_agg: torch.Tensor):
        state: PipeGCNLayerState = ctx.state
        grad_aug = torch.sparse.mm(state.adj_t_csr, grad_agg.contiguous())
        grad_local = grad_aug[: state.num_local].clone()

        if state.world_size > 1 and state.needs_grad_comm:
            assert (
                state.send_grad_buf is not None
                and state.recv_grad_buf is not None
                and state.cached_grad_send is not None
            )
            # 1. Finalize previous iteration's async gradient transfer for this layer
            if state.bwd_work is not None:
                state.bwd_work.wait()
                state.bwd_work = None
                state._apply_bwd_recv()

            # 2. Launch async gradient transfer for next iteration
            if state.num_halo > 0:
                state.send_grad_buf.copy_(grad_aug[state.num_local :])
            state.bwd_work = dist.all_to_all_single(
                state.recv_grad_buf.view(-1),
                state.send_grad_buf.view(-1),
                output_split_sizes=state.send_splits_scaled,
                input_split_sizes=state.recv_splits_scaled,
                group=state.bwd_group,
                async_op=True,
            )

            # 3. Accumulate smoothed stale boundary gradients into local grad
            if state.total_send > 0:
                grad_local.index_add_(0, state.send_local_idx, state.cached_grad_send)

        return grad_local, None


class PipeGCNHaloLayer(nn.Module):
    """PipeGCN layer: inter-iteration pipelined aggregate-then-transform."""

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
    """Multi-layer PipeGCN / PipeGCN-GF (in_dim -> H -> ... -> num_classes)."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        comm_pattern: CommunicationPattern,
        adj_pair: Tuple[torch.Tensor, torch.Tensor],
        num_layers: int = 3,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float32,
        pipe_mode: str = "pipegcn_gf",
        smooth_factor: float = 0.95,
        cache_input_features: bool = True,
        layer0_grad_comm: bool = False,
    ):
        super().__init__()
        assert num_layers >= 2, f"Expected num_layers >= 2, got {num_layers}"
        assert 0.0 <= smooth_factor < 1.0, (
            f"smooth_factor must be in [0, 1), got {smooth_factor}"
        )
        smooth_feat, smooth_grad = _resolve_smoothing_flags(pipe_mode)

        layer_in_dims = [in_channels] + [hidden_channels] * (num_layers - 1)
        layer_out_dims = [hidden_channels] * (num_layers - 1) + [out_channels]

        world_size = comm_pattern.world_size
        all_ranks = list(range(world_size))

        self.convs = nn.ModuleList()
        for idx, (f_in, f_out) in enumerate(zip(layer_in_dims, layer_out_dims)):
            is_layer0 = idx == 0
            comm_enabled = not (is_layer0 and cache_input_features)
            needs_grad_comm = layer0_grad_comm if is_layer0 else True

            # Dedicated per-layer groups avoid ordering collisions with DDP on WORLD
            # and eliminate NCCL/Gloo stream contention across layers.
            fwd_group = (
                dist.new_group(ranks=all_ranks)
                if (world_size > 1 and (comm_enabled or is_layer0))
                else None
            )
            bwd_group = (
                dist.new_group(ranks=all_ranks)
                if (world_size > 1 and needs_grad_comm)
                else None
            )

            st = build_pipegcn_layer_state(
                comm_pattern=comm_pattern,
                adj_pair=adj_pair,
                feature_dim=f_in,
                device=device,
                dtype=dtype,
                comm_enabled=comm_enabled,
                needs_grad_comm=needs_grad_comm,
                smooth_feat=smooth_feat,
                smooth_grad=smooth_grad,
                smooth_factor=smooth_factor,
                fwd_group=fwd_group,
                bwd_group=bwd_group,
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
        self.pipe_mode = pipe_mode.lower()
        self.smooth_factor = float(smooth_factor)
        self.cache_input_features = cache_input_features
        self.layer0_grad_comm = layer0_grad_comm

    @torch.no_grad()
    def prefetch_input_halo(self, x_local: torch.Tensor) -> None:
        """Exchange static layer-0 input halo once before training when caching inputs."""
        st0 = self.convs[0].state
        if st0.world_size <= 1:
            st0.fwd_initialized = True
            return
        send_buf = (
            torch.index_select(x_local.detach(), 0, st0.send_local_idx).contiguous()
            if st0.total_send > 0
            else torch.empty((0, st0.feature_dim), dtype=x_local.dtype, device=x_local.device)
        )
        dist.all_to_all_single(
            st0.cached_halo.view(-1),
            send_buf.view(-1),
            output_split_sizes=st0.recv_splits_scaled,
            input_split_sizes=st0.send_splits_scaled,
            group=st0.fwd_group,
        )
        st0.fwd_initialized = True

    def flush_comm(self) -> None:
        """Complete any pending async transfers across all layers."""
        for conv in self.convs:
            conv.state.flush_comm()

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
    cache_input_features: bool = True,
    layer0_grad_comm: bool = False,
) -> int:
    """Exact per-step communication bytes per rank for PipeGCN / PipeGCN-GF.

    Note:
        When ``cache_input_features=True`` (default in Wan et al.), static layer-0
        input features are exchanged once before training rather than per step.
        Layer-0 input feature gradients are likewise omitted when ``layer0_grad_comm=False``.
    """
    layer_dims = [in_channels] + [hidden_channels] * (num_layers - 1)
    elem_bytes = elem_size_bytes(dtype)
    num_send = int(comm_pattern.send_offset[-1].item())
    total = 0
    for idx, f_dim in enumerate(layer_dims):
        fwd_mult = 0 if (idx == 0 and cache_input_features) else 1
        bwd_mult = 0 if (idx == 0 and not layer0_grad_comm) else 1
        total += num_send * f_dim * elem_bytes * (fwd_mult + bwd_mult)
    return total
