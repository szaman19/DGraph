"""CAGNET-1D and CAGNET-1.5D (c=2) distributed full-graph GCN baselines (Tripathy et al., SC20)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn

import common
from fullgraph._loss import elem_size_bytes


@dataclass
class RankContiguousPerm:
    perm: torch.Tensor
    inv_perm: torch.Tensor
    counts: List[int]
    offsets: List[int]
    max_count: int
    uniform_counts: bool
    num_nodes: int


def build_rank_contiguous_perm(
    node_rank_placement: torch.Tensor, world_size: int
) -> RankContiguousPerm:
    """Permute global vertex IDs so rank q owns contiguous range [offsets[q], offsets[q+1]).

    Preserves the ascending intra-rank vertex order ``torch.where(node_rank_placement == q)[0]``
    so local node indices match DGraph and PipeGCN identically.
    """
    num_nodes = int(node_rank_placement.numel())
    rank_blocks = [torch.where(node_rank_placement == q)[0] for q in range(world_size)]
    counts = [int(b.numel()) for b in rank_blocks]
    offsets = [0]
    for c in counts:
        offsets.append(offsets[-1] + c)
    perm = torch.cat(rank_blocks, dim=0)
    inv_perm = torch.empty(num_nodes, dtype=torch.long)
    inv_perm[perm] = torch.arange(num_nodes, dtype=torch.long)
    max_count = max(counts) if counts else 0
    uniform_counts = all(c == max_count for c in counts)
    return RankContiguousPerm(
        perm=perm,
        inv_perm=inv_perm,
        counts=counts,
        offsets=offsets,
        max_count=max_count,
        uniform_counts=uniform_counts,
        num_nodes=num_nodes,
    )


def _pad_rows(x: torch.Tensor, target_rows: int) -> torch.Tensor:
    if x.size(0) == target_rows:
        return x.contiguous()
    pad = torch.zeros(
        (target_rows - x.size(0), x.size(1)), dtype=x.dtype, device=x.device
    )
    return torch.cat([x.contiguous(), pad], dim=0)


# ---------------------------------------------------------------------------
# CAGNET-1D
# ---------------------------------------------------------------------------


@dataclass
class CAGNET1DState:
    adj_csr: torch.Tensor
    adj_t_csr: torch.Tensor
    rank: int
    world_size: int
    counts: List[int]
    offsets: List[int]
    max_count: int
    uniform_counts: bool
    num_nodes: int


def build_cagnet1d_state(
    edge_index_e2: torch.Tensor,
    node_rank_placement: torch.Tensor,
    rank: int,
    world_size: int,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.float32,
    edge_weight: Optional[torch.Tensor] = None,
) -> CAGNET1DState:
    """Build CAGNET-1D row-partitioned CSR adjacency for ``rank``."""
    rc = build_rank_contiguous_perm(node_rank_placement, world_size)
    local_mask = node_rank_placement[edge_index_e2[:, 1]] == rank
    local_edges = edge_index_e2[local_mask]
    local_weight = edge_weight[local_mask] if edge_weight is not None else None

    src_p = rc.inv_perm[local_edges[:, 0]]
    dst_p = rc.inv_perm[local_edges[:, 1]] - rc.offsets[rank]
    edges_p = torch.stack([src_p, dst_p], dim=1)

    adj_csr, adj_t_csr = common.create_sparse_adj(
        edges_p,
        num_local_nodes=rc.counts[rank],
        num_halo_nodes=0,
        device=device,
        dtype=dtype,
        edge_weight=local_weight,
        num_src_nodes=rc.num_nodes,
    )
    return CAGNET1DState(
        adj_csr=adj_csr,
        adj_t_csr=adj_t_csr,
        rank=rank,
        world_size=world_size,
        counts=rc.counts,
        offsets=rc.offsets,
        max_count=rc.max_count,
        uniform_counts=rc.uniform_counts,
        num_nodes=rc.num_nodes,
    )


class CAGNET1DSpMM(torch.autograd.Function):
    """CAGNET-1D collective SpMM: AllGather features in fwd, ReduceScatter grads in bwd."""

    @staticmethod
    def forward(ctx, x_local: torch.Tensor, state: CAGNET1DState) -> torch.Tensor:
        ctx.state = state
        if state.world_size == 1:
            return torch.sparse.mm(state.adj_csr, x_local.contiguous())

        feat_dim = x_local.size(1)
        x_pad = _pad_rows(x_local, state.max_count)
        gather_flat = torch.empty(
            (state.world_size * state.max_count, feat_dim),
            dtype=x_local.dtype,
            device=x_local.device,
        )
        dist.all_gather_into_tensor(gather_flat, x_pad)
        gather_buf = gather_flat.view(state.world_size, state.max_count, feat_dim)

        if state.uniform_counts:
            h_all = gather_flat[: state.num_nodes]
        else:
            h_all = torch.cat(
                [gather_buf[q, : state.counts[q]] for q in range(state.world_size)],
                dim=0,
            )
        return torch.sparse.mm(state.adj_csr, h_all)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        state: CAGNET1DState = ctx.state
        grad_h_all = torch.sparse.mm(state.adj_t_csr, grad_out.contiguous())
        if state.world_size == 1:
            return grad_h_all, None

        feat_dim = grad_out.size(1)
        if state.uniform_counts:
            send_flat = grad_h_all.contiguous()
        else:
            send_buf = torch.zeros(
                (state.world_size, state.max_count, feat_dim),
                dtype=grad_out.dtype,
                device=grad_out.device,
            )
            for q in range(state.world_size):
                nq = state.counts[q]
                if nq > 0:
                    send_buf[q, :nq] = grad_h_all[state.offsets[q] : state.offsets[q + 1]]
            send_flat = send_buf.view(state.world_size * state.max_count, feat_dim)

        recv_buf = torch.empty(
            (state.max_count, feat_dim),
            dtype=grad_out.dtype,
            device=grad_out.device,
        )
        dist.reduce_scatter_tensor(recv_buf, send_flat, op=dist.ReduceOp.SUM)
        grad_x = recv_buf[: state.counts[state.rank]].contiguous()
        return grad_x, None


# ---------------------------------------------------------------------------
# CAGNET-1.5D (c = 2)
# ---------------------------------------------------------------------------


@dataclass
class CAGNET15DStage:
    j: int
    owner_rank: int
    col_block_rows: int
    adj_csr: torch.Tensor
    adj_t_csr: torch.Tensor


@dataclass
class CAGNET15DState:
    rank: int
    world_size: int
    c: int
    p_r: int
    row: int
    col: int
    q: int
    row_group: object
    col_group: object
    counts: List[int]
    row_counts: List[int]
    row_max_counts: List[int]
    row_uniform: List[bool]
    stages: List[CAGNET15DStage]


def build_cagnet15d_state(
    edge_index_e2: torch.Tensor,
    node_rank_placement: torch.Tensor,
    rank: int,
    world_size: int,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.float32,
    edge_weight: Optional[torch.Tensor] = None,
    c: int = 2,
) -> CAGNET15DState:
    """Build CAGNET-1.5D (p_r x c grid, default c=2) process groups and stage CSR blocks."""
    assert world_size >= 4 and world_size % c == 0, (
        f"CAGNET-1.5D (c={c}) requires world_size >= 4 and divisible by {c}, got {world_size}"
    )

    p_r = world_size // c
    row = rank // c
    col = rank % c
    q = (p_r + c - 1) // c

    rc = build_rank_contiguous_perm(node_rank_placement, world_size)

    row_group = None
    for i in range(p_r):
        ranks = [i * c + k for k in range(c)]
        g = dist.new_group(ranks=ranks)
        if i == row:
            row_group = g

    col_group = None
    for k in range(c):
        ranks = [i * c + k for i in range(p_r)]
        g = dist.new_group(ranks=ranks)
        if k == col:
            col_group = g

    row_offsets = [rc.offsets[i * c] for i in range(p_r + 1)]
    row_counts = [row_offsets[i + 1] - row_offsets[i] for i in range(p_r)]
    row_max_counts = [
        max(rc.counts[i * c + k] for k in range(c)) for i in range(p_r)
    ]
    row_uniform = [
        all(rc.counts[i * c + k] == row_max_counts[i] for k in range(c))
        for i in range(p_r)
    ]

    src_p = rc.inv_perm[edge_index_e2[:, 0]]
    dst_p = rc.inv_perm[edge_index_e2[:, 1]]
    dst_in_row = (dst_p >= row_offsets[row]) & (dst_p < row_offsets[row + 1])
    row_src = src_p[dst_in_row]
    row_dst = dst_p[dst_in_row] - row_offsets[row]
    row_w = edge_weight[dst_in_row] if edge_weight is not None else None

    stages: List[CAGNET15DStage] = []
    for s in range(q):
        j = s * c + col
        if j >= p_r:
            continue
        j_start = row_offsets[j]
        j_end = row_offsets[j + 1]
        stage_mask = (row_src >= j_start) & (row_src < j_end)
        s_src = row_src[stage_mask] - j_start
        s_dst = row_dst[stage_mask]
        s_w = row_w[stage_mask] if row_w is not None else None
        adj_csr, adj_t_csr = common.create_sparse_adj(
            torch.stack([s_src, s_dst], dim=1),
            num_local_nodes=row_counts[row],
            num_halo_nodes=0,
            device=device,
            dtype=dtype,
            edge_weight=s_w,
            num_src_nodes=row_counts[j],
        )
        stages.append(
            CAGNET15DStage(
                j=j,
                owner_rank=j * c + col,
                col_block_rows=row_counts[j],
                adj_csr=adj_csr,
                adj_t_csr=adj_t_csr,
            )
        )

    return CAGNET15DState(
        rank=rank,
        world_size=world_size,
        c=c,
        p_r=p_r,
        row=row,
        col=col,
        q=q,
        row_group=row_group,
        col_group=col_group,
        counts=rc.counts,
        row_counts=row_counts,
        row_max_counts=row_max_counts,
        row_uniform=row_uniform,
        stages=stages,
    )


def _gather_along_row_group(x_local: torch.Tensor, state: CAGNET15DState) -> torch.Tensor:
    row = state.row
    c = state.c
    n_row_max = state.row_max_counts[row]
    feat_dim = x_local.size(1)

    x_pad = _pad_rows(x_local, n_row_max)
    gather_flat = torch.empty(
        (c * n_row_max, feat_dim), dtype=x_local.dtype, device=x_local.device
    )
    dist.all_gather_into_tensor(gather_flat, x_pad, group=state.row_group)

    if state.row_uniform[row]:
        return gather_flat
    gather_buf = gather_flat.view(c, n_row_max, feat_dim)
    return torch.cat(
        [gather_buf[k, : state.counts[row * c + k]] for k in range(c)], dim=0
    )


def _reduce_scatter_along_row_group(
    block_tensor: Optional[torch.Tensor], state: CAGNET15DState, feat_dim: int, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    row = state.row
    c = state.c
    n_row_max = state.row_max_counts[row]

    if block_tensor is None:
        send_flat = torch.zeros((c * n_row_max, feat_dim), dtype=dtype, device=device)
    elif state.row_uniform[row]:
        send_flat = block_tensor.contiguous()
    else:
        send_buf = torch.zeros((c, n_row_max, feat_dim), dtype=dtype, device=device)
        off = 0
        for k in range(c):
            nk = state.counts[row * c + k]
            if nk > 0:
                send_buf[k, :nk] = block_tensor[off : off + nk]
            off += nk
        send_flat = send_buf.view(c * n_row_max, feat_dim)

    recv_buf = torch.empty((n_row_max, feat_dim), dtype=dtype, device=device)
    dist.reduce_scatter_tensor(
        recv_buf, send_flat, op=dist.ReduceOp.SUM, group=state.row_group
    )
    return recv_buf[: state.counts[state.rank]].contiguous()


class CAGNET15DSpMM(torch.autograd.Function):
    """CAGNET-1.5D (c=2) collective SpMM with exact symmetric backward pass."""

    @staticmethod
    def forward(ctx, x_local: torch.Tensor, state: CAGNET15DState) -> torch.Tensor:
        ctx.state = state
        feat_dim = x_local.size(1)
        m_row = state.row_counts[state.row]

        # 1. Replicate H blocks along row_group
        h_row = _gather_along_row_group(x_local, state)

        # 2. Stage-wise broadcast along col_group and local sparse SpMM
        y_partial = torch.zeros(
            (m_row, feat_dim), dtype=x_local.dtype, device=x_local.device
        )
        for st in state.stages:
            if st.j == state.row:
                h_j = h_row.contiguous()
            else:
                h_j = torch.empty(
                    (st.col_block_rows, feat_dim),
                    dtype=x_local.dtype,
                    device=x_local.device,
                )
            dist.broadcast(h_j, src=st.owner_rank, group=state.col_group)
            if st.col_block_rows > 0 and m_row > 0:
                y_partial = y_partial + torch.sparse.mm(st.adj_csr, h_j)

        # 3. Reduce-scatter partial outputs along row_group
        return _reduce_scatter_along_row_group(
            y_partial, state, feat_dim, x_local.dtype, x_local.device
        )

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        state: CAGNET15DState = ctx.state
        feat_dim = grad_out.size(1)
        m_row = state.row_counts[state.row]

        # 1. Replicate grad_out along row_group
        grad_y_row = _gather_along_row_group(grad_out, state).contiguous()

        # 2. Stage-wise transpose SpMM + reduce onto column owner in col_group
        grad_h_self: Optional[torch.Tensor] = None
        for st in state.stages:
            if st.col_block_rows > 0 and m_row > 0:
                g_ij = torch.sparse.mm(st.adj_t_csr, grad_y_row)
            else:
                g_ij = torch.zeros(
                    (st.col_block_rows, feat_dim),
                    dtype=grad_out.dtype,
                    device=grad_out.device,
                )
            dist.reduce(
                g_ij, dst=st.owner_rank, op=dist.ReduceOp.SUM, group=state.col_group
            )
            if st.j == state.row:
                grad_h_self = g_ij

        # 3. Distribute grad_h_self from row_group's owner (col == row % c) to all ranks in row_group
        grad_x = _reduce_scatter_along_row_group(
            grad_h_self, state, feat_dim, grad_out.dtype, grad_out.device
        )
        return grad_x, None


# ---------------------------------------------------------------------------
# Model & Communication Volume
# ---------------------------------------------------------------------------


class CAGNETGCNLayer(nn.Module):
    """Aggregate-then-transform CAGNET GCN layer."""

    def __init__(self, in_channels: int, out_channels: int, apply_relu: bool = True):
        super().__init__()
        self.linear = nn.Linear(in_channels, out_channels)
        self.act = nn.ReLU() if apply_relu else None

    def forward(
        self, x_local: torch.Tensor, state: CAGNET1DState | CAGNET15DState
    ) -> torch.Tensor:
        if isinstance(state, CAGNET1DState):
            agg = CAGNET1DSpMM.apply(x_local, state)
        else:
            agg = CAGNET15DSpMM.apply(x_local, state)
        out = self.linear(agg)
        if self.act is not None:
            out = self.act(out)
        return out


class CAGNETModel(nn.Module):
    """3-layer CAGNET GCN (in_dim -> H -> H -> num_classes; ReLU on layers 1-2, linear output)."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        state: CAGNET1DState | CAGNET15DState,
        num_layers: int = 3,
    ):
        super().__init__()
        assert num_layers >= 2, f"Expected num_layers >= 2, got {num_layers}"
        self.convs = nn.ModuleList()
        self.convs.append(CAGNETGCNLayer(in_channels, hidden_channels, apply_relu=True))
        for _ in range(num_layers - 2):
            self.convs.append(
                CAGNETGCNLayer(hidden_channels, hidden_channels, apply_relu=True)
            )
        self.convs.append(
            CAGNETGCNLayer(hidden_channels, out_channels, apply_relu=False)
        )
        self.state = state
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers

    def forward(self, x_local: torch.Tensor) -> torch.Tensor:
        x = x_local
        for conv in self.convs:
            x = conv(x, self.state)
        return x


def compute_cagnet_comm_bytes(
    state: CAGNET1DState | CAGNET15DState,
    in_channels: int,
    hidden_channels: int,
    num_layers: int = 3,
    dtype: torch.dtype = torch.float32,
) -> int:
    """Exact communication bytes per rank per step (fwd + bwd across all layers)."""
    layer_dims = [in_channels] + [hidden_channels] * (num_layers - 1)
    elem_bytes = elem_size_bytes(dtype)

    if isinstance(state, CAGNET1DState):
        # Ring AllGather in fwd + ReduceScatter in bwd: 2 * (W - 1) * N_max * F * elem_bytes
        per_elem = 2 * (state.world_size - 1) * state.max_count
        return sum(per_elem * f_dim * elem_bytes for f_dim in layer_dims)

    # CAGNET-1.5D:
    # Fwd: (c - 1) * N_row_max (row all_gather) + sum(M_j) (col broadcasts) + (c - 1) * N_row_max (row reduce_scatter)
    # Bwd: symmetric
    n_row_max = state.row_max_counts[state.row]
    col_bcast_rows = sum(st.col_block_rows for st in state.stages)
    fwd_rows = 2 * (state.c - 1) * n_row_max + col_bcast_rows
    return sum(2 * fwd_rows * f_dim * elem_bytes for f_dim in layer_dims)
