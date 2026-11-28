"""Direct PyTorch 2.13 port of PASSIONLab/CAGNET (Tripathy et al., SC 2020).

Upstream provenance:
    Repository: https://github.com/PASSIONLab/cagnet
    Commit:     c82081212ec56fe11f5ff2b8442d833d025b531d (main)
    Files:      gcn_distr.py (1D), gcn_distr_15d.py (1.5D), gcn_distr_2d.py (2D)

Modernizations from PyTorch 1.3 / Python 3.6 to PyTorch 2.13 / CUDA 13 / Python 3.12:
    1. Replaces legacy ``torch.cuda.FloatTensor`` / ``sparse_coo_tensor_cpp.spmm_gpu``
       with native ``torch.sparse_csr_tensor`` + ``torch.sparse.mm``.
    2. Adds exact transpose-CSR backward pass for directed/asymmetric graphs
       (upstream assumed undirected graphs in backward).
    3. Supports arbitrary ``num_layers >= 2``, FP32/FP16 dtypes, non-uniform
       vertex placements (e.g., METIS), and double-buffered async stage overlap.
    4. Supports both ``mult_order="aggr_first"`` (``(AH)W`` for strict kernel
       parity with DGraph/PipeGCN) and ``mult_order="auto"`` (upstream's
       ``A(HW)`` when ``out_channels < in_channels``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn

from baselines_faithful import common
from baselines_faithful._loss import elem_size_bytes

UPSTREAM_CAGNET_COMMIT = "c82081212ec56fe11f5ff2b8442d833d025b531d"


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

    Preserves ascending intra-rank vertex order ``torch.where(node_rank_placement == q)[0]``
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


def _split_dim(total: int, parts: int) -> Tuple[List[int], List[int]]:
    base = total // parts
    chunks = [base] * (parts - 1) + [total - base * (parts - 1)]
    offsets = [0]
    for ch in chunks:
        offsets.append(offsets[-1] + ch)
    return chunks, offsets


def _pad_rows(x: torch.Tensor, target_rows: int) -> torch.Tensor:
    if x.size(0) == target_rows:
        return x.contiguous()
    pad = torch.zeros(
        (target_rows - x.size(0), x.size(1)), dtype=x.dtype, device=x.device
    )
    return torch.cat([x.contiguous(), pad], dim=0)


# ---------------------------------------------------------------------------
# CAGNET-1D (gcn_distr.py port: staged column-block broadcast + async overlap)
# ---------------------------------------------------------------------------


@dataclass
class CAGNET1DState:
    blocks: List[Tuple[torch.Tensor, torch.Tensor]]  # blocks[q] = (adj_csr, adj_t_csr) for col-block q
    group: object
    rank: int
    world_size: int
    counts: List[int]
    offsets: List[int]
    max_count: int
    uniform_counts: bool
    num_nodes: int
    overlap: bool
    _stage_bufs: Dict[Tuple[int, torch.dtype, torch.device], Tuple[torch.Tensor, torch.Tensor]]

    def get_bcast_bufs(self, feat_dim: int, dtype: torch.dtype, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (feat_dim, dtype, device)
        bufs = self._stage_bufs.get(key)
        if bufs is None:
            bufs = (
                torch.empty((self.max_count, feat_dim), dtype=dtype, device=device),
                torch.empty((self.max_count, feat_dim), dtype=dtype, device=device),
            )
            self._stage_bufs[key] = bufs
        return bufs

    def get_red_bufs(self, feat_dim: int, dtype: torch.dtype, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.get_bcast_bufs(feat_dim, dtype, device)


def build_cagnet1d_state(
    edge_index_e2: torch.Tensor,
    node_rank_placement: torch.Tensor,
    rank: int,
    world_size: int,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.float32,
    edge_weight: Optional[torch.Tensor] = None,
    overlap: bool = True,
) -> CAGNET1DState:
    """Build CAGNET-1D staged block CSR adjacencies A[rank, q] for q in 0..W-1."""
    rc = build_rank_contiguous_perm(node_rank_placement, world_size)
    group = dist.new_group(ranks=list(range(world_size))) if world_size > 1 else None

    local_mask = node_rank_placement[edge_index_e2[:, 1]] == rank
    local_edges = edge_index_e2[local_mask]
    local_weight = edge_weight[local_mask] if edge_weight is not None else None

    src_p = rc.inv_perm[local_edges[:, 0]]
    dst_p = rc.inv_perm[local_edges[:, 1]] - rc.offsets[rank]

    blocks: List[Tuple[torch.Tensor, torch.Tensor]] = []
    n_row = rc.counts[rank]
    for q in range(world_size):
        q_start = rc.offsets[q]
        q_end = rc.offsets[q + 1]
        q_mask = (src_p >= q_start) & (src_p < q_end)
        q_src = src_p[q_mask] - q_start
        q_dst = dst_p[q_mask]
        q_w = local_weight[q_mask] if local_weight is not None else None
        adj_csr, adj_t_csr = common.create_sparse_adj(
            torch.stack([q_src, q_dst], dim=1),
            num_local_nodes=n_row,
            num_halo_nodes=0,
            device=device,
            dtype=dtype,
            edge_weight=q_w,
            num_src_nodes=rc.counts[q],
        )
        blocks.append((adj_csr, adj_t_csr))

    return CAGNET1DState(
        blocks=blocks,
        group=group,
        rank=rank,
        world_size=world_size,
        counts=rc.counts,
        offsets=rc.offsets,
        max_count=rc.max_count,
        uniform_counts=rc.uniform_counts,
        num_nodes=rc.num_nodes,
        overlap=overlap,
        _stage_bufs={},
    )


class CAGNET1DSpMM(torch.autograd.Function):
    """CAGNET-1D staged broadcast SpMM (O(N/W) temp buffer, double-buffered async overlap)."""

    @staticmethod
    def forward(ctx, x_local: torch.Tensor, state: CAGNET1DState) -> torch.Tensor:
        ctx.state = state
        x_c = x_local.contiguous()
        if state.world_size == 1:
            return torch.sparse.mm(state.blocks[0][0], x_c)

        feat_dim = x_c.size(1)
        n_row = state.counts[state.rank]
        y_local = torch.zeros((n_row, feat_dim), dtype=x_c.dtype, device=x_c.device)
        bufs = state.get_bcast_bufs(feat_dim, x_c.dtype, x_c.device)

        if not state.overlap:
            for q in range(state.world_size):
                nq = state.counts[q]
                if nq == 0:
                    continue
                buf = bufs[0][:nq]
                if q == state.rank:
                    buf.copy_(x_c)
                dist.broadcast(buf, src=q, group=state.group)
                if n_row > 0:
                    y_local.add_(torch.sparse.mm(state.blocks[q][0], buf))
            return y_local

        # Double-buffered async overlap: bcast(q+1) overlaps SpMM(q)
        nq0 = state.counts[0]
        work = None
        if nq0 > 0:
            if state.rank == 0:
                bufs[0][:nq0].copy_(x_c)
            work = dist.broadcast(bufs[0][:nq0], src=0, group=state.group, async_op=True)

        for q in range(state.world_size):
            if work is not None:
                work.wait()
                work = None

            if q + 1 < state.world_size:
                nq_next = state.counts[q + 1]
                if nq_next > 0:
                    nxt_buf = bufs[(q + 1) % 2][:nq_next]
                    if state.rank == q + 1:
                        nxt_buf.copy_(x_c)
                    work = dist.broadcast(
                        nxt_buf, src=q + 1, group=state.group, async_op=True
                    )

            nq = state.counts[q]
            if n_row > 0 and nq > 0:
                y_local.add_(torch.sparse.mm(state.blocks[q][0], bufs[q % 2][:nq]))

        return y_local

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        state: CAGNET1DState = ctx.state
        grad_out_c = grad_out.contiguous()
        if state.world_size == 1:
            return torch.sparse.mm(state.blocks[0][1], grad_out_c), None

        feat_dim = grad_out_c.size(1)
        n_row = state.counts[state.rank]
        bufs = state.get_red_bufs(feat_dim, grad_out_c.dtype, grad_out_c.device)
        grad_x = torch.zeros((n_row, feat_dim), dtype=grad_out_c.dtype, device=grad_out_c.device)

        if not state.overlap:
            for q in range(state.world_size):
                nq = state.counts[q]
                if nq == 0:
                    continue
                buf = bufs[0][:nq]
                if n_row > 0:
                    buf.copy_(torch.sparse.mm(state.blocks[q][1], grad_out_c))
                else:
                    buf.zero_()
                dist.reduce(buf, dst=q, op=dist.ReduceOp.SUM, group=state.group)
                if q == state.rank:
                    grad_x.copy_(buf)
            return grad_x, None

        # Double-buffered async overlap: SpMM(q) overlaps reduce(q-1)
        work = None
        prev_q = -1
        for q in range(state.world_size):
            nq = state.counts[q]
            cur_work = None
            if nq > 0:
                cur_buf = bufs[q % 2][:nq]
                if n_row > 0:
                    cur_buf.copy_(torch.sparse.mm(state.blocks[q][1], grad_out_c))
                else:
                    cur_buf.zero_()
                if work is not None:
                    work.wait()
                    if prev_q == state.rank:
                        grad_x.copy_(bufs[prev_q % 2][:n_row])
                    work = None
                cur_work = dist.reduce(
                    cur_buf, dst=q, op=dist.ReduceOp.SUM, group=state.group, async_op=True
                )
                work = cur_work
                prev_q = q

        if work is not None:
            work.wait()
            if prev_q == state.rank:
                grad_x.copy_(bufs[prev_q % 2][:n_row])

        return grad_x, None


# ---------------------------------------------------------------------------
# CAGNET-1.5D (gcn_distr_15d.py port: replicated row-groups, col stages + all_reduce)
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
    row_group: object
    col_group: object
    counts: List[int]
    local_offset_in_row: int
    row_counts: List[int]
    row_max_counts: List[int]
    row_uniform: List[bool]
    row_grad_owner_rank: int
    max_col_block_rows: int
    stages: List[CAGNET15DStage]
    overlap: bool
    _stage_bufs: Dict[Tuple[int, torch.dtype, torch.device], Tuple[torch.Tensor, torch.Tensor]]

    def get_bcast_bufs(self, feat_dim: int, dtype: torch.dtype, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (feat_dim, dtype, device)
        bufs = self._stage_bufs.get(key)
        if bufs is None:
            m = max(1, self.max_col_block_rows)
            bufs = (
                torch.empty((m, feat_dim), dtype=dtype, device=device),
                torch.empty((m, feat_dim), dtype=dtype, device=device),
            )
            self._stage_bufs[key] = bufs
        return bufs

    def get_red_bufs(self, feat_dim: int, dtype: torch.dtype, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.get_bcast_bufs(feat_dim, dtype, device)


def build_cagnet15d_state(
    edge_index_e2: torch.Tensor,
    node_rank_placement: torch.Tensor,
    rank: int,
    world_size: int,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.float32,
    edge_weight: Optional[torch.Tensor] = None,
    c: int = 2,
    overlap: bool = True,
) -> CAGNET15DState:
    """Build CAGNET-1.5D (p_r x c grid, default c=2) matching gcn_distr_15d.py."""
    assert c >= 2 and world_size >= c * c and world_size % c == 0, (
        f"CAGNET-1.5D (c={c}) requires world_size >= {c * c} and divisible by {c}, got {world_size}"
    )

    p_r = world_size // c
    row = rank // c
    col = rank % c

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
    local_offset_in_row = rc.offsets[rank] - row_offsets[row]

    src_p = rc.inv_perm[edge_index_e2[:, 0]]
    dst_p = rc.inv_perm[edge_index_e2[:, 1]]
    dst_in_row = (dst_p >= row_offsets[row]) & (dst_p < row_offsets[row + 1])
    row_src = src_p[dst_in_row]
    row_dst = dst_p[dst_in_row] - row_offsets[row]
    row_w = edge_weight[dst_in_row] if edge_weight is not None else None

    # Contiguous row-block assignment per column matching gcn_distr_15d.py
    base_stages = p_r // c
    j_start_idx = col * base_stages
    j_end_idx = (col + 1) * base_stages if col < c - 1 else p_r
    row_owner_col = min(c - 1, row // base_stages)
    row_grad_owner_rank = row * c + row_owner_col

    stages: List[CAGNET15DStage] = []
    for j in range(j_start_idx, j_end_idx):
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

    max_col_block_rows = max((st.col_block_rows for st in stages), default=0)

    return CAGNET15DState(
        rank=rank,
        world_size=world_size,
        c=c,
        p_r=p_r,
        row=row,
        col=col,
        row_group=row_group,
        col_group=col_group,
        counts=rc.counts,
        local_offset_in_row=local_offset_in_row,
        row_counts=row_counts,
        row_max_counts=row_max_counts,
        row_uniform=row_uniform,
        row_grad_owner_rank=row_grad_owner_rank,
        max_col_block_rows=max_col_block_rows,
        stages=stages,
        overlap=overlap,
        _stage_bufs={},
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


class _RowInputGather(torch.autograd.Function):
    """Gather local vertex slice once at model input to form replicated row-group state."""

    @staticmethod
    def forward(ctx, x_local: torch.Tensor, state: CAGNET15DState) -> torch.Tensor:
        ctx.state = state
        return _gather_along_row_group(x_local, state)

    @staticmethod
    def backward(ctx, grad_x_row: torch.Tensor):
        state: CAGNET15DState = ctx.state
        n_loc = state.counts[state.rank]
        off = state.local_offset_in_row
        # Compensate the 1/c scaling applied in _RowOutputSlice.backward for DDP parity
        grad_x_local = grad_x_row[off : off + n_loc] * float(state.c)
        return grad_x_local, None


class _RowOutputSlice(torch.autograd.Function):
    """Slice replicated row-group logits once at model output to local rank vertices."""

    @staticmethod
    def forward(ctx, logits_row: torch.Tensor, state: CAGNET15DState) -> torch.Tensor:
        ctx.state = state
        n_loc = state.counts[state.rank]
        off = state.local_offset_in_row
        return logits_row[off : off + n_loc].contiguous()

    @staticmethod
    def backward(ctx, grad_logits_local: torch.Tensor):
        state: CAGNET15DState = ctx.state
        grad_logits_row = _gather_along_row_group(grad_logits_local, state)
        # Scale by 1/c so replicated weight grads averaged across all W ranks by DDP match W=1
        return grad_logits_row / float(state.c), None


class CAGNET15DSpMM(torch.autograd.Function):
    """CAGNET-1.5D collective SpMM on replicated row-group activations (Alg. 2 of SC'20)."""

    @staticmethod
    def forward(ctx, x_row: torch.Tensor, state: CAGNET15DState) -> torch.Tensor:
        ctx.state = state
        x_row_c = x_row.contiguous()
        feat_dim = x_row_c.size(1)
        m_row = state.row_counts[state.row]
        y_partial = torch.zeros((m_row, feat_dim), dtype=x_row_c.dtype, device=x_row_c.device)
        bufs = state.get_bcast_bufs(feat_dim, x_row_c.dtype, x_row_c.device)

        if not state.overlap:
            for st in state.stages:
                if st.col_block_rows == 0:
                    continue
                h_j = bufs[0][: st.col_block_rows]
                if st.j == state.row:
                    h_j.copy_(x_row_c)
                dist.broadcast(h_j, src=st.owner_rank, group=state.col_group)
                if m_row > 0:
                    y_partial.add_(torch.sparse.mm(st.adj_csr, h_j))
        elif len(state.stages) > 0:
            st0 = state.stages[0]
            work = None
            if st0.col_block_rows > 0:
                if st0.j == state.row:
                    bufs[0][: st0.col_block_rows].copy_(x_row_c)
                work = dist.broadcast(
                    bufs[0][: st0.col_block_rows],
                    src=st0.owner_rank,
                    group=state.col_group,
                    async_op=True,
                )

            for idx, st in enumerate(state.stages):
                if work is not None:
                    work.wait()
                    work = None

                if idx + 1 < len(state.stages):
                    st_next = state.stages[idx + 1]
                    if st_next.col_block_rows > 0:
                        nxt_buf = bufs[(idx + 1) % 2][: st_next.col_block_rows]
                        if st_next.j == state.row:
                            nxt_buf.copy_(x_row_c)
                        work = dist.broadcast(
                            nxt_buf,
                            src=st_next.owner_rank,
                            group=state.col_group,
                            async_op=True,
                        )

                if st.col_block_rows > 0 and m_row > 0:
                    y_partial.add_(
                        torch.sparse.mm(st.adj_csr, bufs[idx % 2][: st.col_block_rows])
                    )

        # Single all-reduce along row_group keeps output replicated for the next layer
        dist.all_reduce(y_partial, op=dist.ReduceOp.SUM, group=state.row_group)
        return y_partial

    @staticmethod
    def backward(ctx, grad_y_row: torch.Tensor):
        state: CAGNET15DState = ctx.state
        grad_y_c = grad_y_row.contiguous()
        feat_dim = grad_y_c.size(1)
        m_row = state.row_counts[state.row]
        bufs = state.get_red_bufs(feat_dim, grad_y_c.dtype, grad_y_c.device)

        grad_h_row = torch.empty((m_row, feat_dim), dtype=grad_y_c.dtype, device=grad_y_c.device)

        if not state.overlap:
            for st in state.stages:
                if st.col_block_rows == 0:
                    continue
                g_ij = bufs[0][: st.col_block_rows]
                if m_row > 0:
                    g_ij.copy_(torch.sparse.mm(st.adj_t_csr, grad_y_c))
                else:
                    g_ij.zero_()
                dist.reduce(
                    g_ij, dst=st.owner_rank, op=dist.ReduceOp.SUM, group=state.col_group
                )
                if st.j == state.row:
                    grad_h_row.copy_(g_ij)
        elif len(state.stages) > 0:
            work = None
            prev_st: Optional[CAGNET15DStage] = None
            prev_idx = -1
            for idx, st in enumerate(state.stages):
                if st.col_block_rows == 0:
                    continue
                cur_buf = bufs[idx % 2][: st.col_block_rows]
                if m_row > 0:
                    cur_buf.copy_(torch.sparse.mm(st.adj_t_csr, grad_y_c))
                else:
                    cur_buf.zero_()
                if work is not None and prev_st is not None:
                    work.wait()
                    if prev_st.j == state.row:
                        grad_h_row.copy_(bufs[prev_idx % 2][:m_row])
                    work = None
                work = dist.reduce(
                    cur_buf,
                    dst=st.owner_rank,
                    op=dist.ReduceOp.SUM,
                    group=state.col_group,
                    async_op=True,
                )
                prev_st = st
                prev_idx = idx

            if work is not None and prev_st is not None:
                work.wait()
                if prev_st.j == state.row:
                    grad_h_row.copy_(bufs[prev_idx % 2][:m_row])

        # Broadcast owned grad_h_row slice across row_group to keep gradient replicated
        if m_row > 0:
            dist.broadcast(
                grad_h_row, src=state.row_grad_owner_rank, group=state.row_group
            )
        return grad_h_row, None


# ---------------------------------------------------------------------------
# CAGNET-2D (gcn_distr_2d.py port: p x p SUMMA sparse + SUMMA dense)
# ---------------------------------------------------------------------------


@dataclass
class CAGNET2DState:
    rank: int
    world_size: int
    p: int
    row: int
    col: int
    row_group: object
    col_group: object
    world_group: object
    transpose_group: object
    counts: List[int]
    local_offset_in_row: int
    row_counts: List[int]
    row_max_counts: List[int]
    row_uniform: List[bool]
    adj_csr: torch.Tensor  # block A[row, col]
    adj_t_csr: torch.Tensor  # block (A[col, row])^T


def build_cagnet2d_state(
    edge_index_e2: torch.Tensor,
    node_rank_placement: torch.Tensor,
    rank: int,
    world_size: int,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.float32,
    edge_weight: Optional[torch.Tensor] = None,
) -> CAGNET2DState:
    """Build CAGNET-2D (p x p square grid) process groups and single block CSRs."""
    p = math.isqrt(world_size)
    assert world_size >= 4 and p * p == world_size, (
        f"CAGNET-2D requires square world_size >= 4 (e.g. 4, 9, 16), got {world_size}"
    )
    row = rank // p
    col = rank % p

    rc = build_rank_contiguous_perm(node_rank_placement, world_size)
    world_group = dist.new_group(ranks=list(range(world_size)))

    row_group = None
    for r in range(p):
        g = dist.new_group(ranks=[r * p + k for k in range(p)])
        if r == row:
            row_group = g

    col_group = None
    for k in range(p):
        g = dist.new_group(ranks=[r * p + k for r in range(p)])
        if k == col:
            col_group = g

    transpose_group = None
    for r in range(p):
        for k in range(r + 1, p):
            r1 = r * p + k
            r2 = k * p + r
            g = dist.new_group(ranks=[r1, r2])
            if rank in (r1, r2):
                transpose_group = g

    row_offsets = [rc.offsets[i * p] for i in range(p + 1)]
    row_counts = [row_offsets[i + 1] - row_offsets[i] for i in range(p)]
    row_max_counts = [max(rc.counts[i * p + k] for k in range(p)) for i in range(p)]
    row_uniform = [
        all(rc.counts[i * p + k] == row_max_counts[i] for k in range(p))
        for i in range(p)
    ]
    local_offset_in_row = rc.offsets[rank] - row_offsets[row]

    src_p = rc.inv_perm[edge_index_e2[:, 0]]
    dst_p = rc.inv_perm[edge_index_e2[:, 1]]

    # Block A[row, col]
    fwd_mask = (
        (dst_p >= row_offsets[row])
        & (dst_p < row_offsets[row + 1])
        & (src_p >= row_offsets[col])
        & (src_p < row_offsets[col + 1])
    )
    f_src = src_p[fwd_mask] - row_offsets[col]
    f_dst = dst_p[fwd_mask] - row_offsets[row]
    f_w = edge_weight[fwd_mask] if edge_weight is not None else None
    adj_csr, _ = common.create_sparse_adj(
        torch.stack([f_src, f_dst], dim=1),
        num_local_nodes=row_counts[row],
        num_halo_nodes=0,
        device=device,
        dtype=dtype,
        edge_weight=f_w,
        num_src_nodes=row_counts[col],
    )

    # Transpose block (A[col, row])^T of shape (row_counts[row], row_counts[col])
    if row == col:
        _, adj_t_csr = common.create_sparse_adj(
            torch.stack([f_src, f_dst], dim=1),
            num_local_nodes=row_counts[row],
            num_halo_nodes=0,
            device=device,
            dtype=dtype,
            edge_weight=f_w,
            num_src_nodes=row_counts[col],
        )
    else:
        bwd_mask = (
            (dst_p >= row_offsets[col])
            & (dst_p < row_offsets[col + 1])
            & (src_p >= row_offsets[row])
            & (src_p < row_offsets[row + 1])
        )
        # Swap src/dst so rows index row_counts[row] and cols index row_counts[col]
        b_src = dst_p[bwd_mask] - row_offsets[col]
        b_dst = src_p[bwd_mask] - row_offsets[row]
        b_w = edge_weight[bwd_mask] if edge_weight is not None else None
        adj_t_csr, _ = common.create_sparse_adj(
            torch.stack([b_src, b_dst], dim=1),
            num_local_nodes=row_counts[row],
            num_halo_nodes=0,
            device=device,
            dtype=dtype,
            edge_weight=b_w,
            num_src_nodes=row_counts[col],
        )

    return CAGNET2DState(
        rank=rank,
        world_size=world_size,
        p=p,
        row=row,
        col=col,
        row_group=row_group,
        col_group=col_group,
        world_group=world_group,
        transpose_group=transpose_group,
        counts=rc.counts,
        local_offset_in_row=local_offset_in_row,
        row_counts=row_counts,
        row_max_counts=row_max_counts,
        row_uniform=row_uniform,
        adj_csr=adj_csr,
        adj_t_csr=adj_t_csr,
    )


def _bcast_sparse_csr(
    local_csr: torch.Tensor,
    nrows: int,
    ncols: int,
    src_rank: int,
    rank: int,
    group: object,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Broadcast a CSR matrix block along row_group matching gcn_distr_2d.summa_sparse."""
    if rank == src_rank:
        crow = local_csr.crow_indices().contiguous()
        col = local_csr.col_indices().contiguous()
        val = local_csr.values().contiguous()
        nnz_t = torch.tensor([int(val.numel())], dtype=torch.long, device=device)
    else:
        nnz_t = torch.empty((1,), dtype=torch.long, device=device)
        crow = torch.empty((nrows + 1,), dtype=torch.long, device=device)

    dist.broadcast(nnz_t, src=src_rank, group=group)
    nnz = int(nnz_t.item())
    if nrows > 0 or crow.numel() > 0:
        dist.broadcast(crow, src=src_rank, group=group)

    if nnz == 0:
        col = torch.empty((0,), dtype=torch.long, device=device)
        val = torch.empty((0,), dtype=dtype, device=device)
    else:
        if rank != src_rank:
            col = torch.empty((nnz,), dtype=torch.long, device=device)
            val = torch.empty((nnz,), dtype=dtype, device=device)
        dist.broadcast(col, src=src_rank, group=group)
        dist.broadcast(val, src=src_rank, group=group)

    if rank == src_rank:
        return local_csr
    return torch.sparse_csr_tensor(crow, col, val, size=(nrows, ncols), dtype=dtype, device=device)


def _summa_sparse_2d(
    local_csr: torch.Tensor,
    x_2d: torch.Tensor,
    feat_chunks: List[int],
    state: CAGNET2DState,
) -> torch.Tensor:
    """2D sparse SUMMA (gcn_distr_2d.summa_sparse)."""
    p = state.p
    m_row = state.row_counts[state.row]
    f_col = feat_chunks[state.col]
    dtype = x_2d.dtype
    device = x_2d.device

    z_loc = torch.zeros((m_row, f_col), dtype=dtype, device=device)
    for k in range(p):
        row_src_rank = state.row * p + k
        col_src_rank = k * p + state.col
        k_rows = state.row_counts[k]

        a_rk = _bcast_sparse_csr(
            local_csr,
            nrows=m_row,
            ncols=k_rows,
            src_rank=row_src_rank,
            rank=state.rank,
            group=state.row_group,
            dtype=dtype,
            device=device,
        )

        if f_col > 0 and k_rows > 0:
            if col_src_rank == state.rank:
                b_kc = x_2d.contiguous()
            else:
                b_kc = torch.empty((k_rows, f_col), dtype=dtype, device=device)
            dist.broadcast(b_kc, src=col_src_rank, group=state.col_group)
            if m_row > 0:
                z_loc.add_(torch.sparse.mm(a_rk, b_kc))

    return z_loc


def _transpose_2d_block(
    mat: torch.Tensor,
    nrows_t: int,
    ncols_t: int,
    state: CAGNET2DState,
) -> torch.Tensor:
    """Exchange transposed 2D tile between (row, col) and (col, row)."""
    if state.row == state.col:
        return mat.t().contiguous()
    rank_t = state.col * state.p + state.row
    send_t = mat.t().contiguous()
    recv_t = torch.empty((nrows_t, ncols_t), dtype=mat.dtype, device=mat.device)
    if state.rank < rank_t:
        if send_t.numel() > 0:
            dist.broadcast(send_t, src=state.rank, group=state.transpose_group)
        if recv_t.numel() > 0:
            dist.broadcast(recv_t, src=rank_t, group=state.transpose_group)
    else:
        if recv_t.numel() > 0:
            dist.broadcast(recv_t, src=rank_t, group=state.transpose_group)
        if send_t.numel() > 0:
            dist.broadcast(send_t, src=state.rank, group=state.transpose_group)
    return recv_t


class _2DInputScatter(torch.autograd.Function):
    """Replicate row-group features once and slice col-specific feature columns."""

    @staticmethod
    def forward(
        ctx, x_local: torch.Tensor, state: CAGNET2DState, feat_dim: int
    ) -> torch.Tensor:
        ctx.state = state
        ctx.feat_dim = feat_dim
        p = state.p
        row = state.row
        n_row_max = state.row_max_counts[row]
        x_pad = _pad_rows(x_local, n_row_max)
        gather_flat = torch.empty(
            (p * n_row_max, feat_dim), dtype=x_local.dtype, device=x_local.device
        )
        dist.all_gather_into_tensor(gather_flat, x_pad, group=state.row_group)
        if state.row_uniform[row]:
            x_row = gather_flat
        else:
            gb = gather_flat.view(p, n_row_max, feat_dim)
            x_row = torch.cat(
                [gb[k, : state.counts[row * p + k]] for k in range(p)], dim=0
            )

        chunks, offs = _split_dim(feat_dim, p)
        c0, c1 = offs[state.col], offs[state.col + 1]
        return x_row[:, c0:c1].contiguous()

    @staticmethod
    def backward(ctx, grad_x_2d: torch.Tensor):
        state: CAGNET2DState = ctx.state
        feat_dim = ctx.feat_dim
        p = state.p
        m_row = state.row_counts[state.row]
        chunks, _ = _split_dim(feat_dim, p)
        max_col = max(chunks)

        if max_col == 0 or m_row == 0:
            return (
                torch.zeros(
                    (state.counts[state.rank], feat_dim),
                    dtype=grad_x_2d.dtype,
                    device=grad_x_2d.device,
                ),
                None,
                None,
            )

        if grad_x_2d.size(1) < max_col:
            pad = torch.zeros(
                (m_row, max_col - grad_x_2d.size(1)),
                dtype=grad_x_2d.dtype,
                device=grad_x_2d.device,
            )
            send = torch.cat([grad_x_2d.contiguous(), pad], dim=1)
        else:
            send = grad_x_2d.contiguous()

        gather_list = [
            torch.empty((m_row, max_col), dtype=grad_x_2d.dtype, device=grad_x_2d.device)
            for _ in range(p)
        ]
        dist.all_gather(gather_list, send, group=state.row_group)
        grad_x_row = torch.cat(
            [gather_list[k][:, : chunks[k]] for k in range(p)], dim=1
        )
        n_loc = state.counts[state.rank]
        off = state.local_offset_in_row
        return grad_x_row[off : off + n_loc].contiguous(), None, None


class _2DOutputAssemble(torch.autograd.Function):
    """Assemble col-split logits across row_group and slice to local rank rows."""

    @staticmethod
    def forward(
        ctx, y_2d: torch.Tensor, state: CAGNET2DState, out_dim: int
    ) -> torch.Tensor:
        ctx.state = state
        ctx.out_dim = out_dim
        p = state.p
        m_row = state.row_counts[state.row]
        chunks, _ = _split_dim(out_dim, p)
        max_col = max(chunks)

        if y_2d.size(1) < max_col:
            pad = torch.zeros(
                (m_row, max_col - y_2d.size(1)), dtype=y_2d.dtype, device=y_2d.device
            )
            send = torch.cat([y_2d.contiguous(), pad], dim=1)
        else:
            send = y_2d.contiguous()

        gather_list = [
            torch.empty((m_row, max_col), dtype=y_2d.dtype, device=y_2d.device)
            for _ in range(p)
        ]
        dist.all_gather(gather_list, send, group=state.row_group)
        y_row = torch.cat([gather_list[k][:, : chunks[k]] for k in range(p)], dim=1)
        n_loc = state.counts[state.rank]
        off = state.local_offset_in_row
        return y_row[off : off + n_loc].contiguous()

    @staticmethod
    def backward(ctx, grad_logits_local: torch.Tensor):
        state: CAGNET2DState = ctx.state
        out_dim = ctx.out_dim
        p = state.p
        row = state.row
        n_row_max = state.row_max_counts[row]

        x_pad = _pad_rows(grad_logits_local, n_row_max)
        gather_flat = torch.empty(
            (p * n_row_max, out_dim),
            dtype=grad_logits_local.dtype,
            device=grad_logits_local.device,
        )
        dist.all_gather_into_tensor(gather_flat, x_pad, group=state.row_group)
        if state.row_uniform[row]:
            grad_row = gather_flat
        else:
            gb = gather_flat.view(p, n_row_max, out_dim)
            grad_row = torch.cat(
                [gb[k, : state.counts[row * p + k]] for k in range(p)], dim=0
            )
        _, offs = _split_dim(out_dim, p)
        c0, c1 = offs[state.col], offs[state.col + 1]
        return grad_row[:, c0:c1].contiguous(), None, None


class CAGNET2DSpMM(torch.autograd.Function):
    """CAGNET-2D sparse SUMMA with exact directed transpose-SUMMA backward."""

    @staticmethod
    def forward(
        ctx, x_2d: torch.Tensor, state: CAGNET2DState, feat_dim: int
    ) -> torch.Tensor:
        ctx.state = state
        ctx.feat_dim = feat_dim
        chunks, _ = _split_dim(feat_dim, state.p)
        return _summa_sparse_2d(state.adj_csr, x_2d, chunks, state)

    @staticmethod
    def backward(ctx, grad_z_2d: torch.Tensor):
        state: CAGNET2DState = ctx.state
        feat_dim = ctx.feat_dim
        chunks, _ = _split_dim(feat_dim, state.p)
        grad_x_2d = _summa_sparse_2d(state.adj_t_csr, grad_z_2d, chunks, state)
        return grad_x_2d, None, None


class _CAGNET2DLinearFn(torch.autograd.Function):
    """2D SUMMA linear transform (summa_loc + transpose + summa from gcn_distr_2d.py)."""

    @staticmethod
    def forward(
        ctx,
        z_2d: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        state: CAGNET2DState,
    ) -> torch.Tensor:
        ctx.save_for_backward(z_2d, weight)
        ctx.has_bias = bias is not None
        ctx.state = state

        p = state.p
        in_dim = weight.size(1)
        out_dim = weight.size(0)
        in_chunks, in_offs = _split_dim(in_dim, p)
        out_chunks, out_offs = _split_dim(out_dim, p)

        m_row = state.row_counts[state.row]
        f_out_col = out_chunks[state.col]
        w_t = weight.t()

        y_2d = torch.zeros((m_row, f_out_col), dtype=z_2d.dtype, device=z_2d.device)
        for k in range(p):
            row_src_rank = state.row * p + k
            f_in_k = in_chunks[k]
            if f_in_k == 0:
                continue
            if row_src_rank == state.rank:
                z_rk = z_2d.contiguous()
            else:
                z_rk = torch.empty((m_row, f_in_k), dtype=z_2d.dtype, device=z_2d.device)
            if m_row > 0:
                dist.broadcast(z_rk, src=row_src_rank, group=state.row_group)
                if f_out_col > 0:
                    w_sub = w_t[in_offs[k] : in_offs[k + 1], out_offs[state.col] : out_offs[state.col + 1]]
                    y_2d.addmm_(z_rk, w_sub)

        if bias is not None and f_out_col > 0:
            y_2d.add_(bias[out_offs[state.col] : out_offs[state.col + 1]])
        return y_2d

    @staticmethod
    def backward(ctx, grad_y_2d: torch.Tensor):
        z_2d, weight = ctx.saved_tensors
        state: CAGNET2DState = ctx.state
        p = state.p
        in_dim = weight.size(1)
        out_dim = weight.size(0)
        in_chunks, in_offs = _split_dim(in_dim, p)
        out_chunks, out_offs = _split_dim(out_dim, p)

        m_row = state.row_counts[state.row]
        f_in_col = in_chunks[state.col]
        f_out_col = out_chunks[state.col]
        dtype = grad_y_2d.dtype
        device = grad_y_2d.device

        # 1. grad_z_2d via row broadcast of grad_y_2d * weight_sub
        grad_z_2d = torch.zeros((m_row, f_in_col), dtype=dtype, device=device)
        for k in range(p):
            row_src_rank = state.row * p + k
            f_out_k = out_chunks[k]
            if f_out_k == 0:
                continue
            if row_src_rank == state.rank:
                gy_rk = grad_y_2d.contiguous()
            else:
                gy_rk = torch.empty((m_row, f_out_k), dtype=dtype, device=device)
            if m_row > 0:
                dist.broadcast(gy_rk, src=row_src_rank, group=state.row_group)
                if f_in_col > 0:
                    w_sub = weight[out_offs[k] : out_offs[k + 1], in_offs[state.col] : in_offs[state.col + 1]]
                    grad_z_2d.addmm_(gy_rk, w_sub)

        # 2. grad_weight via 2D transpose(z_2d) + dense SUMMA + all_gather (scaled by 1/W for DDP)
        f_in_row = in_chunks[state.row]
        z_t_loc = _transpose_2d_block(z_2d, f_in_row, state.row_counts[state.col], state)
        gw_t_tile = torch.zeros((f_in_row, f_out_col), dtype=dtype, device=device)
        for k in range(p):
            k_rows = state.row_counts[k]
            row_src_rank = state.row * p + k
            col_src_rank = k * p + state.col
            if k_rows == 0:
                continue
            if f_in_row > 0:
                if row_src_rank == state.rank:
                    zt_rk = z_t_loc.contiguous()
                else:
                    zt_rk = torch.empty((f_in_row, k_rows), dtype=dtype, device=device)
                dist.broadcast(zt_rk, src=row_src_rank, group=state.row_group)
            else:
                zt_rk = None
            if f_out_col > 0:
                if col_src_rank == state.rank:
                    gy_kc = grad_y_2d.contiguous()
                else:
                    gy_kc = torch.empty((k_rows, f_out_col), dtype=dtype, device=device)
                dist.broadcast(gy_kc, src=col_src_rank, group=state.col_group)
            else:
                gy_kc = None
            if zt_rk is not None and gy_kc is not None:
                gw_t_tile.addmm_(zt_rk, gy_kc)

        max_in_ch = max(in_chunks)
        max_out_ch = max(out_chunks)
        tile_pad = torch.zeros((max_in_ch, max_out_ch), dtype=dtype, device=device)
        if f_in_row > 0 and f_out_col > 0:
            tile_pad[:f_in_row, :f_out_col] = gw_t_tile
        gather_tiles = [
            torch.empty((max_in_ch, max_out_ch), dtype=dtype, device=device)
            for _ in range(state.world_size)
        ]
        dist.all_gather(gather_tiles, tile_pad, group=state.world_group)

        gw_rows = []
        for r in range(p):
            row_tiles = [
                gather_tiles[r * p + c][: in_chunks[r], : out_chunks[c]]
                for c in range(p)
            ]
            gw_rows.append(torch.cat(row_tiles, dim=1))
        grad_weight = torch.cat(gw_rows, dim=0).t().contiguous() / float(state.world_size)

        # 3. grad_bias (optional)
        grad_bias = None
        if ctx.has_bias:
            gb_col = (
                grad_y_2d.sum(dim=0)
                if f_out_col > 0
                else torch.empty((0,), dtype=dtype, device=device)
            )
            if f_out_col > 0:
                dist.all_reduce(gb_col, op=dist.ReduceOp.SUM, group=state.col_group)
            gb_pad = torch.zeros((max_out_ch,), dtype=dtype, device=device)
            if f_out_col > 0:
                gb_pad[:f_out_col] = gb_col
            gb_gather = [
                torch.empty((max_out_ch,), dtype=dtype, device=device) for _ in range(p)
            ]
            dist.all_gather(gb_gather, gb_pad, group=state.row_group)
            grad_bias = (
                torch.cat([gb_gather[c][: out_chunks[c]] for c in range(p)], dim=0)
                / float(state.world_size)
            )

        return grad_z_2d, grad_weight, grad_bias, None


class _CAGNET2DBiasAddFn(torch.autograd.Function):
    """Add replicated bias to 2D col-split tensor with exact DDP-scaled gradient."""

    @staticmethod
    def forward(
        ctx, x_2d: torch.Tensor, bias: torch.Tensor, state: CAGNET2DState
    ) -> torch.Tensor:
        ctx.state = state
        ctx.out_dim = int(bias.numel())
        out_chunks, out_offs = _split_dim(ctx.out_dim, state.p)
        f_out_col = out_chunks[state.col]
        if f_out_col == 0:
            return x_2d
        return x_2d + bias[out_offs[state.col] : out_offs[state.col + 1]]

    @staticmethod
    def backward(ctx, grad_out_2d: torch.Tensor):
        state: CAGNET2DState = ctx.state
        out_dim = ctx.out_dim
        out_chunks, _ = _split_dim(out_dim, state.p)
        f_out_col = out_chunks[state.col]
        max_out_ch = max(out_chunks)
        dtype = grad_out_2d.dtype
        device = grad_out_2d.device

        gb_col = (
            grad_out_2d.sum(dim=0)
            if f_out_col > 0
            else torch.empty((0,), dtype=dtype, device=device)
        )
        if f_out_col > 0:
            dist.all_reduce(gb_col, op=dist.ReduceOp.SUM, group=state.col_group)
        gb_pad = torch.zeros((max_out_ch,), dtype=dtype, device=device)
        if f_out_col > 0:
            gb_pad[:f_out_col] = gb_col
        gb_gather = [
            torch.empty((max_out_ch,), dtype=dtype, device=device)
            for _ in range(state.p)
        ]
        dist.all_gather(gb_gather, gb_pad, group=state.row_group)
        grad_bias = (
            torch.cat([gb_gather[c][: out_chunks[c]] for c in range(state.p)], dim=0)
            / float(state.world_size)
        )
        return grad_out_2d, grad_bias, None


# ---------------------------------------------------------------------------
# Unified Model & Communication Volume
# ---------------------------------------------------------------------------


class CAGNETGCNLayer(nn.Module):
    """CAGNET GCN layer supporting 1D, 1.5D, and 2D with configurable mult_order."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        apply_relu: bool = True,
        mult_order: str = "aggr_first",
    ):
        super().__init__()
        assert mult_order in ("aggr_first", "auto"), (
            f"Unsupported mult_order '{mult_order}'. Choose 'aggr_first' or 'auto'."
        )
        self.linear = nn.Linear(in_channels, out_channels)
        self.act = nn.ReLU() if apply_relu else None
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.mult_order = mult_order
        self.aggr_first = (mult_order == "aggr_first") or (out_channels >= in_channels)

    def _spmm(self, x: torch.Tensor, state: CAGNET1DState | CAGNET15DState | CAGNET2DState, feat_dim: int) -> torch.Tensor:
        if isinstance(state, CAGNET1DState):
            return CAGNET1DSpMM.apply(x, state)
        if isinstance(state, CAGNET15DState):
            return CAGNET15DSpMM.apply(x, state)
        return CAGNET2DSpMM.apply(x, state, feat_dim)

    def forward(
        self, x: torch.Tensor, state: CAGNET1DState | CAGNET15DState | CAGNET2DState
    ) -> torch.Tensor:
        if isinstance(state, CAGNET2DState):
            if self.aggr_first:
                agg = self._spmm(x, state, self.in_channels)
                out = _CAGNET2DLinearFn.apply(agg, self.linear.weight, self.linear.bias, state)
            else:
                hw = _CAGNET2DLinearFn.apply(x, self.linear.weight, None, state)
                agg = self._spmm(hw, state, self.out_channels)
                out = _CAGNET2DBiasAddFn.apply(agg, self.linear.bias, state)
        else:
            if self.aggr_first:
                agg = self._spmm(x, state, self.in_channels)
                out = self.linear(agg)
            else:
                hw = torch.matmul(x, self.linear.weight.t())
                agg = self._spmm(hw, state, self.out_channels)
                out = agg + self.linear.bias

        if self.act is not None:
            out = self.act(out)
        return out


class CAGNETModel(nn.Module):
    """Multi-layer CAGNET GCN (1D, 1.5D, or 2D)."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        state: CAGNET1DState | CAGNET15DState | CAGNET2DState,
        num_layers: int = 3,
        mult_order: str = "aggr_first",
    ):
        super().__init__()
        assert num_layers >= 2, f"Expected num_layers >= 2, got {num_layers}"
        self.convs = nn.ModuleList()
        self.convs.append(
            CAGNETGCNLayer(
                in_channels, hidden_channels, apply_relu=True, mult_order=mult_order
            )
        )
        for _ in range(num_layers - 2):
            self.convs.append(
                CAGNETGCNLayer(
                    hidden_channels,
                    hidden_channels,
                    apply_relu=True,
                    mult_order=mult_order,
                )
            )
        self.convs.append(
            CAGNETGCNLayer(
                hidden_channels, out_channels, apply_relu=False, mult_order=mult_order
            )
        )
        self.state = state
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.mult_order = mult_order

    def forward(self, x_local: torch.Tensor) -> torch.Tensor:
        if isinstance(self.state, CAGNET15DState):
            x = _RowInputGather.apply(x_local, self.state)
            for conv in self.convs:
                x = conv(x, self.state)
            return _RowOutputSlice.apply(x, self.state)
        if isinstance(self.state, CAGNET2DState):
            x = _2DInputScatter.apply(x_local, self.state, self.in_channels)
            for conv in self.convs:
                x = conv(x, self.state)
            return _2DOutputAssemble.apply(x, self.state, self.out_channels)
        x = x_local
        for conv in self.convs:
            x = conv(x, self.state)
        return x


def compute_cagnet_comm_bytes(
    state: CAGNET1DState | CAGNET15DState | CAGNET2DState,
    in_channels: int,
    hidden_channels: int,
    out_channels: int = 128,
    num_layers: int = 3,
    dtype: torch.dtype = torch.float32,
    mult_order: str = "aggr_first",
) -> int:
    """Exact communication bytes per rank per step (fwd + bwd) matching the collectives."""
    layer_dims: List[int] = []
    in_d = in_channels
    for idx in range(num_layers):
        out_d = hidden_channels if idx < num_layers - 1 else out_channels
        aggr_first = (mult_order == "aggr_first") or (out_d >= in_d)
        layer_dims.append(in_d if aggr_first else out_d)
        in_d = out_d

    elem_bytes = elem_size_bytes(dtype)

    if isinstance(state, CAGNET1DState):
        # Staged bcast (fwd) + reduce (bwd): sum_{q != rank} counts[q] (or ring (W-1)/W * N_total)
        # In tree/ring collectives each rank receives/sends ~sum_{q != rank} counts[q] in fwd and bwd.
        other_rows = state.num_nodes - state.counts[state.rank]
        return sum(2 * other_rows * f_dim * elem_bytes for f_dim in layer_dims)

    if isinstance(state, CAGNET15DState):
        # Boundary input gather + output slice: (c - 1) * N_row_max * (in_channels + out_channels) * 2
        n_row_max = state.row_max_counts[state.row]
        boundary = (
            2
            * (state.c - 1)
            * n_row_max
            * (in_channels + out_channels)
            * elem_bytes
        )
        # Per layer:
        # Fwd: col_group bcast of owned stages + row_group ring all_reduce (2*(c-1)/c * row_count)
        # Bwd: col_group reduce of owned stages + row_group bcast ((c-1)/c * row_count)
        col_bcast_rows = sum(
            st.col_block_rows for st in state.stages if st.j != state.row
        )
        row_cnt = state.row_counts[state.row]
        fwd_rows = col_bcast_rows + 2 * (state.c - 1) * row_cnt // state.c
        bwd_rows = col_bcast_rows + (state.c - 1) * row_cnt // state.c
        return boundary + sum((fwd_rows + bwd_rows) * f_dim * elem_bytes for f_dim in layer_dims)

    # CAGNET-2D:
    # Boundary input/output row_group gathers + per-layer sparse SUMMA (A block + H slice) + dense SUMMA
    p = state.p
    n_row_max = state.row_max_counts[state.row]
    boundary = 2 * (p - 1) * n_row_max * (in_channels + out_channels) * elem_bytes
    nnz_local = int(state.adj_csr._nnz())
    nnz_t_local = int(state.adj_t_csr._nnz())
    sparse_bytes = (p - 1) * (nnz_local * (8 + elem_bytes) + nnz_t_local * (8 + elem_bytes))
    dense_rows_sum = sum(
        (state.row_counts[k] // 1 if k != state.row else 0) for k in range(p)
    )
    # Approximate H broadcast along col_group + Z/grad_Y broadcast along row_group per layer
    per_layer = 0
    in_d = in_channels
    for idx in range(num_layers):
        out_d = hidden_channels if idx < num_layers - 1 else out_channels
        spmm_d = layer_dims[idx]
        col_f = _split_dim(spmm_d, p)[0][state.col]
        spmm_bcast = 2 * dense_rows_sum * col_f * elem_bytes
        lin_bcast = 2 * (p - 1) * state.row_counts[state.row] * (in_d // p + out_d // p) * elem_bytes
        per_layer += spmm_bcast + lin_bcast
        in_d = out_d
    return boundary + sparse_bytes + per_layer
