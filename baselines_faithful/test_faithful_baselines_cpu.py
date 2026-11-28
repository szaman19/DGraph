"""CPU multi-rank (gloo) verification suite for baselines_faithful."""

from __future__ import annotations

import os
import socket
import sys
from pathlib import Path
from typing import Tuple

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from DGraph.distributed import HaloExchange
from DGraph.distributed.commInfo import (
    CommunicationPattern,
    compute_boundary_vertices,
    compute_halo_vertices,
    compute_local_edge_list,
    compute_local_vertices,
    compute_recv_offsets,
)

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
)
from baselines_faithful.pipegcn import (
    PipeGCNHaloLayer,
    PipeGCNModel,
    build_pipegcn_adj,
    build_pipegcn_layer_state,
    compute_pipegcn_comm_bytes,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _GlooComm:
    """CPU gloo duck-typed Communicator supporting HaloExchange."""

    def __init__(self, rank: int, world_size: int):
        self._rank = rank
        self._world_size = world_size

    def get_rank(self) -> int:
        return self._rank

    def get_world_size(self) -> int:
        return self._world_size

    def alloc_buffer(self, size, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        return torch.empty(size, dtype=dtype, device=device)

    def put(
        self,
        send_buffer: torch.Tensor,
        recv_buffer: torch.Tensor,
        send_offsets: torch.Tensor,
        recv_offsets: torch.Tensor,
        remote_offsets=None,
    ) -> None:
        _ = remote_offsets
        send_splits = (send_offsets[1:] - send_offsets[:-1]).tolist()
        recv_splits = (recv_offsets[1:] - recv_offsets[:-1]).tolist()
        feat_dim = send_buffer.shape[1] if send_buffer.ndim == 2 else 1
        dist.all_to_all_single(
            output=recv_buffer.contiguous().view(-1),
            input=send_buffer.contiguous().view(-1),
            output_split_sizes=[int(x) * feat_dim for x in recv_splits],
            input_split_sizes=[int(x) * feat_dim for x in send_splits],
        )

    def barrier(self) -> None:
        dist.barrier()


def _build_cpu_comm_pattern(
    global_edge_list: torch.Tensor,
    partitioning: torch.Tensor,
    rank: int,
    world_size: int,
) -> CommunicationPattern:
    local_verts = compute_local_vertices(partitioning, rank)
    halo_verts = compute_halo_vertices(global_edge_list, partitioning, rank)
    local_edges = compute_local_edge_list(
        global_edge_list, partitioning, local_verts, halo_verts, rank
    )
    send_idx, send_off = compute_boundary_vertices(
        global_edge_list, partitioning, local_verts, rank, world_size
    )
    send_counts = send_off[1:] - send_off[:-1]
    comm_map_list = [torch.zeros(world_size, dtype=torch.long) for _ in range(world_size)]
    dist.all_gather(comm_map_list, send_counts.long())
    comm = torch.stack(comm_map_list)
    recv_off, _ = compute_recv_offsets(comm, rank)
    return CommunicationPattern(
        rank=rank,
        world_size=world_size,
        num_local_vertices=local_verts.size(0),
        num_halo_vertices=halo_verts.size(0),
        local_edge_list=local_edges,
        send_local_idx=send_idx,
        send_offset=send_off,
        recv_offset=recv_off,
        comm_map=comm,
        put_forward_remote_offset=comm[:rank, :].sum(0),
        put_backward_remote_offset=comm[:, :rank].sum(1),
    )


class _ReferenceGCN(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.linears = nn.ModuleList(
            [
                nn.Linear(in_dim, hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Linear(hidden_dim, num_classes),
            ]
        )
        self.act = nn.ReLU()

    def forward(
        self, x: torch.Tensor, adj_csr: torch.Tensor, adj_t_csr: torch.Tensor
    ) -> torch.Tensor:
        for i, lin in enumerate(self.linears):
            agg = common.PrecomputedTransposeSpMM.apply(adj_csr, adj_t_csr, x)
            x = lin(agg)
            if i < len(self.linears) - 1:
                x = self.act(x)
        return x


def _make_synthetic_graph(
    num_nodes: int = 37,
    num_edges: int = 160,
    in_dim: int = 8,
    num_classes: int = 5,
    seed: int = 123,
):
    g = torch.Generator().manual_seed(seed)
    src = torch.randint(0, num_nodes, (num_edges,), generator=g)
    dst = torch.randint(0, num_nodes, (num_edges,), generator=g)
    edge_index_e2 = torch.stack([src, dst], dim=1)
    x = torch.randn((num_nodes, in_dim), generator=g)
    labels = torch.randint(0, num_classes, (num_nodes,), generator=g)
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[: num_nodes // 2] = True
    return edge_index_e2, x, labels, train_mask


def _copy_ref_weights(ref_model: _ReferenceGCN, dist_model: nn.Module) -> None:
    with torch.no_grad():
        for ref_lin, conv in zip(ref_model.linears, dist_model.convs):
            conv.linear.weight.copy_(ref_lin.weight)
            conv.linear.bias.copy_(ref_lin.bias)


def _init_gloo(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)


# ---------------------------------------------------------------------------
# 1. Exact Parity Workers (DGraph, CAGNET-1D, CAGNET-1.5D, CAGNET-2D)
# ---------------------------------------------------------------------------


def _parity_worker(
    rank: int,
    world_size: int,
    port: int,
    normalize_adj: bool,
    unbalanced: bool,
    methods: Tuple[str, ...],
    mult_order: str,
    overlap: bool,
):
    _init_gloo(rank, world_size, port)
    common.disable_dgraph_timing_report()
    try:
        num_nodes = 37
        # Choose in_dim > hidden_dim > num_classes so mult_order='auto' exercises A(HW) too
        in_dim = 10
        hidden_dim = 6
        num_classes = 4
        edge_index_e2, x_global, labels_global, train_mask_global = _make_synthetic_graph(
            num_nodes=num_nodes, num_edges=160, in_dim=in_dim, num_classes=num_classes, seed=123
        )

        if unbalanced:
            g = torch.Generator().manual_seed(77)
            placement = torch.randint(0, world_size, (num_nodes,), generator=g)
            train_mask_global = placement != (world_size - 1)
        else:
            placement = torch.arange(num_nodes, dtype=torch.long) % world_size

        edge_norm, edge_weight = prepare_graph_edges(
            edge_index_e2, num_nodes=num_nodes, normalize_adj=normalize_adj, dtype=torch.float32
        )

        common.seed_everything(999)
        ref_adj_csr, ref_adj_t_csr = common.create_sparse_adj(
            edge_norm,
            num_local_nodes=num_nodes,
            num_halo_nodes=0,
            device="cpu",
            dtype=torch.float32,
            edge_weight=edge_weight,
        )
        ref_model = _ReferenceGCN(in_dim, hidden_dim, num_classes)
        x_ref = x_global.clone().detach().requires_grad_(True)
        ref_logits = ref_model(x_ref, ref_adj_csr, ref_adj_t_csr)
        ref_loss = torch.nn.functional.cross_entropy(
            ref_logits[train_mask_global], labels_global[train_mask_global], reduction="mean"
        )
        ref_loss.backward()

        local_ids = torch.where(placement == rank)[0]
        local_labels = labels_global[local_ids]
        local_train_mask = train_mask_global[local_ids]
        global_train_count = int(train_mask_global.sum().item())

        for method in methods:
            x_local = x_global[local_ids].clone().detach().requires_grad_(True)

            if method == "dgraph":
                comm = _GlooComm(rank, world_size)
                comm_pattern = _build_cpu_comm_pattern(edge_norm, placement, rank, world_size)
                adj_pair = build_dgraph_adj(
                    comm_pattern,
                    edge_norm,
                    placement,
                    rank,
                    device="cpu",
                    dtype=torch.float32,
                    edge_weight=edge_weight,
                )
                model = DGraphGCNModel(
                    in_dim, hidden_dim, num_classes, HaloExchange(comm), num_layers=3
                )
                _copy_ref_weights(ref_model, model)
                ddp_model = DDP(model)
                logits = ddp_model(x_local, comm_pattern, adj_pair)
            elif method == "cagnet1d":
                state = build_cagnet1d_state(
                    edge_norm,
                    placement,
                    rank,
                    world_size,
                    device="cpu",
                    dtype=torch.float32,
                    edge_weight=edge_weight,
                    overlap=overlap,
                )
                # Verify O(N/W) temp buffer sizing (NOT O(N))
                b0, _ = state.get_bcast_bufs(hidden_dim, torch.float32, torch.device("cpu"))
                assert b0.size(0) == state.max_count < num_nodes
                model = CAGNETModel(
                    in_dim, hidden_dim, num_classes, state=state, num_layers=3, mult_order=mult_order
                )
                _copy_ref_weights(ref_model, model)
                ddp_model = DDP(model)
                logits = ddp_model(x_local)
            elif method == "cagnet15d":
                state = build_cagnet15d_state(
                    edge_norm,
                    placement,
                    rank,
                    world_size,
                    device="cpu",
                    dtype=torch.float32,
                    edge_weight=edge_weight,
                    c=2,
                    overlap=overlap,
                )
                model = CAGNETModel(
                    in_dim, hidden_dim, num_classes, state=state, num_layers=3, mult_order=mult_order
                )
                _copy_ref_weights(ref_model, model)
                ddp_model = DDP(model)
                logits = ddp_model(x_local)
            elif method == "cagnet2d":
                state = build_cagnet2d_state(
                    edge_norm,
                    placement,
                    rank,
                    world_size,
                    device="cpu",
                    dtype=torch.float32,
                    edge_weight=edge_weight,
                )
                model = CAGNETModel(
                    in_dim, hidden_dim, num_classes, state=state, num_layers=3, mult_order=mult_order
                )
                _copy_ref_weights(ref_model, model)
                ddp_model = DDP(model)
                logits = ddp_model(x_local)
            else:
                raise ValueError(method)

            loss = compute_distributed_loss(
                logits, local_labels, local_train_mask, global_train_count, world_size, "ce"
            )
            loss.backward()

            torch.testing.assert_close(logits, ref_logits[local_ids], atol=1e-5, rtol=1e-5)

            loss_val = loss.detach().clone()
            dist.all_reduce(loss_val, op=dist.ReduceOp.SUM)
            torch.testing.assert_close(
                loss_val / world_size, ref_loss.detach(), atol=1e-5, rtol=1e-5
            )

            for ref_lin, conv in zip(ref_model.linears, model.convs):
                torch.testing.assert_close(
                    conv.linear.weight.grad, ref_lin.weight.grad, atol=1e-5, rtol=1e-5
                )
                torch.testing.assert_close(
                    conv.linear.bias.grad, ref_lin.bias.grad, atol=1e-5, rtol=1e-5
                )

            torch.testing.assert_close(
                x_local.grad / float(world_size),
                x_ref.grad[local_ids],
                atol=1e-5,
                rtol=1e-5,
            )
    finally:
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# 2. PipeGCN Inter-Iteration Pipelining, Staleness & EMA Smoothing Workers
# ---------------------------------------------------------------------------


def _pipegcn_pipeline_and_ema_worker(
    rank: int, world_size: int, port: int, smooth_factor: float
):
    _init_gloo(rank, world_size, port)
    common.disable_dgraph_timing_report()
    try:
        num_nodes = 28
        in_dim = 6
        edge_index_e2, x_global, _, _ = _make_synthetic_graph(
            num_nodes=num_nodes, num_edges=120, in_dim=in_dim, num_classes=4, seed=456
        )
        placement = torch.arange(num_nodes, dtype=torch.long) % world_size
        edge_norm, edge_weight = prepare_graph_edges(
            edge_index_e2, num_nodes=num_nodes, normalize_adj=True, dtype=torch.float32
        )

        comm = _GlooComm(rank, world_size)
        exchanger = HaloExchange(comm)
        comm_pattern = _build_cpu_comm_pattern(edge_norm, placement, rank, world_size)
        adj_pair = build_pipegcn_adj(
            comm_pattern, edge_norm, placement, rank, device="cpu", dtype=torch.float32, edge_weight=edge_weight
        )

        # (A) Verify inter-iteration pipelining + unsmoothed 1-step staleness
        fwd_g = dist.new_group(list(range(world_size)))
        bwd_g = dist.new_group(list(range(world_size)))
        st_un = build_pipegcn_layer_state(
            comm_pattern,
            adj_pair,
            feature_dim=in_dim,
            device="cpu",
            dtype=torch.float32,
            comm_enabled=True,
            needs_grad_comm=True,
            smooth_feat=False,
            smooth_grad=False,
            fwd_group=fwd_g,
            bwd_group=bwd_g,
        )
        layer_un = PipeGCNHaloLayer(in_dim, in_dim, st_un, apply_relu=False)
        with torch.no_grad():
            layer_un.linear.bias.zero_()

        local_ids = torch.where(placement == rank)[0]
        x0 = torch.randn((local_ids.numel(), in_dim), requires_grad=True)
        out0 = layer_un(x0)
        # Inter-iteration pipelining check: fwd_work MUST still be stored (not waited intra-layer!)
        assert st_un.fwd_work is not None

        # Step 0 uses zero halo
        x0_aug_exp = torch.cat([x0.detach(), torch.zeros((comm_pattern.num_halo_vertices, in_dim))], dim=0)
        exp_out0 = torch.sparse.mm(adj_pair[0], x0_aug_exp) @ layer_un.linear.weight.t()
        torch.testing.assert_close(out0, exp_out0, atol=1e-5, rtol=1e-5)

        g0 = torch.randn_like(out0)
        out0.backward(g0)
        assert st_un.bwd_work is not None
        g0_aug_exp = torch.sparse.mm(adj_pair[1], g0 @ layer_un.linear.weight)
        torch.testing.assert_close(x0.grad, g0_aug_exp[: local_ids.numel()], atol=1e-5, rtol=1e-5)

        # Step 1 awaits step 0's transfers and launches step 1's transfers
        x1 = torch.randn_like(x0, requires_grad=True)
        out1 = layer_un(x1)
        halo_from_x0 = exchanger(x0.detach(), comm_pattern)
        torch.testing.assert_close(st_un.cached_halo, halo_from_x0, atol=1e-5, rtol=1e-5)
        x1_aug_exp = torch.cat([x1.detach(), halo_from_x0], dim=0)
        exp_out1 = torch.sparse.mm(adj_pair[0], x1_aug_exp) @ layer_un.linear.weight.t()
        torch.testing.assert_close(out1, exp_out1, atol=1e-5, rtol=1e-5)

        g1 = torch.randn_like(out1)
        out1.backward(g1)
        # Exact grad_send from step 0 via HaloExchange backward
        probe = x0.detach().clone().requires_grad_(True)
        hp = exchanger(probe, comm_pattern)
        if comm_pattern.num_halo_vertices > 0:
            hp.backward(g0_aug_exp[local_ids.numel() :])
            exp_grad_send0 = probe.grad
        else:
            exp_grad_send0 = torch.zeros_like(x1)
        g1_aug_exp = torch.sparse.mm(adj_pair[1], g1 @ layer_un.linear.weight)
        exp_gx1 = g1_aug_exp[: local_ids.numel()] + exp_grad_send0
        torch.testing.assert_close(x1.grad, exp_gx1, atol=1e-5, rtol=1e-5)
        st_un.flush_comm()

        # (B) Verify PipeGCN-GF EMA smoothing recursion exactness over 4 steps
        fwd_g2 = dist.new_group(list(range(world_size)))
        bwd_g2 = dist.new_group(list(range(world_size)))
        st_gf = build_pipegcn_layer_state(
            comm_pattern,
            adj_pair,
            feature_dim=in_dim,
            device="cpu",
            dtype=torch.float32,
            comm_enabled=True,
            needs_grad_comm=True,
            smooth_feat=True,
            smooth_grad=True,
            smooth_factor=smooth_factor,
            fwd_group=fwd_g2,
            bwd_group=bwd_g2,
        )
        layer_gf = PipeGCNHaloLayer(in_dim, in_dim, st_gf, apply_relu=False)

        ema_halo = torch.zeros((comm_pattern.num_halo_vertices, in_dim))
        ema_grad = torch.zeros_like(x0)

        for step in range(4):
            xs = torch.randn_like(x0, requires_grad=True)
            out_s = layer_gf(xs)

            if step == 1:
                ema_halo = prev_fresh_halo.clone()
            elif step >= 2:
                ema_halo = smooth_factor * ema_halo + (1.0 - smooth_factor) * prev_fresh_halo
            if step >= 1:
                torch.testing.assert_close(st_gf.cached_halo, ema_halo, atol=1e-6, rtol=1e-6)

            gs = torch.randn_like(out_s)
            out_s.backward(gs)

            if step == 1:
                ema_grad = prev_fresh_grad.clone()
            elif step >= 2:
                ema_grad = smooth_factor * ema_grad + (1.0 - smooth_factor) * prev_fresh_grad
            if step >= 1 and comm_pattern.num_halo_vertices > 0:
                g_aug_s = torch.sparse.mm(adj_pair[1], gs @ layer_gf.linear.weight)
                exp_grad_s = g_aug_s[: local_ids.numel()] + ema_grad
                torch.testing.assert_close(xs.grad, exp_grad_s, atol=1e-5, rtol=1e-5)

            prev_fresh_halo = exchanger(xs.detach(), comm_pattern)
            probe_s = xs.detach().clone().requires_grad_(True)
            hp_s = exchanger(probe_s, comm_pattern)
            g_aug_cur = torch.sparse.mm(adj_pair[1], gs @ layer_gf.linear.weight)
            if comm_pattern.num_halo_vertices > 0:
                hp_s.backward(g_aug_cur[local_ids.numel() :])
                prev_fresh_grad = probe_s.grad
            else:
                prev_fresh_grad = torch.zeros_like(xs)

        st_gf.flush_comm()
    finally:
        dist.destroy_process_group()


def _multistep_training_worker(rank: int, world_size: int, port: int, method: str):
    _init_gloo(rank, world_size, port)
    common.disable_dgraph_timing_report()
    try:
        num_nodes = 36
        in_dim = 8
        hidden_dim = 6
        num_classes = 4
        edge_index_e2, x_global, labels_global, train_mask_global = _make_synthetic_graph(
            num_nodes=num_nodes, num_edges=150, in_dim=in_dim, num_classes=num_classes, seed=321
        )
        placement = torch.arange(num_nodes, dtype=torch.long) % world_size
        edge_norm, edge_weight = prepare_graph_edges(
            edge_index_e2, num_nodes=num_nodes, normalize_adj=True, dtype=torch.float32
        )
        local_ids = torch.where(placement == rank)[0]
        local_x = x_global[local_ids]
        local_labels = labels_global[local_ids]
        local_train_mask = train_mask_global[local_ids]
        global_train_count = int(train_mask_global.sum().item())

        common.seed_everything(555)
        is_pipe = method.startswith("pipegcn")
        if is_pipe:
            comm_pattern = _build_cpu_comm_pattern(edge_norm, placement, rank, world_size)
            adj_pair = build_pipegcn_adj(
                comm_pattern, edge_norm, placement, rank, device="cpu", dtype=torch.float32, edge_weight=edge_weight
            )
            model = PipeGCNModel(
                in_channels=in_dim,
                hidden_channels=hidden_dim,
                out_channels=num_classes,
                comm_pattern=comm_pattern,
                adj_pair=adj_pair,
                num_layers=3,
                device="cpu",
                dtype=torch.float32,
                pipe_mode=method,
                smooth_factor=0.95,
                cache_input_features=True,
                layer0_grad_comm=False,
            )
            # Layer 0 omits unused input grad buffers and disables per-step fwd comm
            assert model.convs[0].state.comm_enabled is False
            assert model.convs[0].state.needs_grad_comm is False
            assert model.convs[0].state.cached_grad_send is None
            assert model.convs[0].state.recv_grad_buf is None
            assert model.convs[1].state.cached_grad_send is not None
            model.prefetch_input_halo(local_x)
        elif method == "cagnet1d":
            st = build_cagnet1d_state(
                edge_norm, placement, rank, world_size, device="cpu", dtype=torch.float32, edge_weight=edge_weight
            )
            model = CAGNETModel(in_dim, hidden_dim, num_classes, state=st, num_layers=3)
        elif method == "cagnet15d":
            st = build_cagnet15d_state(
                edge_norm, placement, rank, world_size, device="cpu", dtype=torch.float32, edge_weight=edge_weight, c=2
            )
            model = CAGNETModel(in_dim, hidden_dim, num_classes, state=st, num_layers=3)
        elif method == "cagnet2d":
            st = build_cagnet2d_state(
                edge_norm, placement, rank, world_size, device="cpu", dtype=torch.float32, edge_weight=edge_weight
            )
            model = CAGNETModel(in_dim, hidden_dim, num_classes, state=st, num_layers=3)
        else:
            raise ValueError(method)

        ddp_model = DDP(model)
        opt = torch.optim.Adam(ddp_model.parameters(), lr=0.02)
        losses = []
        for _ in range(8):
            opt.zero_grad()
            logits = ddp_model(local_x)
            loss = compute_distributed_loss(
                logits, local_labels, local_train_mask, global_train_count, world_size, "ce"
            )
            loss.backward()
            opt.step()
            l_val = loss.detach().clone()
            dist.all_reduce(l_val, op=dist.ReduceOp.SUM)
            losses.append(float((l_val / world_size).item()))
            assert torch.isfinite(loss).all()

        assert losses[-1] < losses[0], f"Expected loss to decrease for {method}: {losses}"
        if is_pipe:
            model.flush_comm()
    finally:
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Pytest Entrypoints
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("normalize_adj", [True, False])
@pytest.mark.parametrize("unbalanced", [False, True])
def test_parity_w4(normalize_adj: bool, unbalanced: bool):
    port = _find_free_port()
    mp.spawn(
        _parity_worker,
        args=(4, port, normalize_adj, unbalanced, ("dgraph", "cagnet1d", "cagnet15d", "cagnet2d"), "aggr_first", True),
        nprocs=4,
        join=True,
    )


def test_cagnet_sync_and_mult_order_auto_w4():
    port = _find_free_port()
    mp.spawn(
        _parity_worker,
        args=(4, port, True, True, ("cagnet1d", "cagnet15d", "cagnet2d"), "auto", False),
        nprocs=4,
        join=True,
    )


def test_cagnet_w8_parity():
    port = _find_free_port()
    mp.spawn(
        _parity_worker,
        args=(8, port, True, True, ("cagnet1d", "cagnet15d"), "aggr_first", True),
        nprocs=8,
        join=True,
    )


@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("smooth_factor", [0.95, 0.5])
def test_pipegcn_pipelining_and_ema(world_size: int, smooth_factor: float):
    port = _find_free_port()
    mp.spawn(
        _pipegcn_pipeline_and_ema_worker,
        args=(world_size, port, smooth_factor),
        nprocs=world_size,
        join=True,
    )


@pytest.mark.parametrize("method", ["pipegcn", "pipegcn_gf", "cagnet1d", "cagnet15d", "cagnet2d"])
def test_multistep_training_w4(method: str):
    port = _find_free_port()
    mp.spawn(
        _multistep_training_worker,
        args=(4, port, method),
        nprocs=4,
        join=True,
    )


def test_comm_bytes_formulas():
    cp = CommunicationPattern(
        rank=0,
        world_size=4,
        num_local_vertices=10,
        num_halo_vertices=5,
        local_edge_list=torch.zeros((0, 2), dtype=torch.long),
        send_local_idx=torch.zeros(7, dtype=torch.long),
        send_offset=torch.tensor([0, 0, 2, 5, 7], dtype=torch.long),
        recv_offset=torch.tensor([0, 0, 1, 3, 5], dtype=torch.long),
        comm_map=torch.zeros((4, 4), dtype=torch.long),
        put_forward_remote_offset=torch.zeros(4, dtype=torch.long),
        put_backward_remote_offset=torch.zeros(4, dtype=torch.long),
    )
    # DGraph: all 3 layers fwd+bwd -> 7 * (100 + 128 + 128) * 4 * 2
    assert compute_dgraph_comm_bytes(cp, 100, 128, 3, torch.float32) == 7 * 356 * 4 * 2
    # PipeGCN cached input + no layer-0 grad: 0 for layer 0, 2*(128+128) for layers 1-2
    assert (
        compute_pipegcn_comm_bytes(
            cp, 100, 128, 3, torch.float32, cache_input_features=True, layer0_grad_comm=False
        )
        == 7 * (128 + 128) * 4 * 2
    )
    # PipeGCN uncached input + no layer-0 grad: 1*100 for layer 0 + 2*(128+128) for layers 1-2
    assert (
        compute_pipegcn_comm_bytes(
            cp, 100, 128, 3, torch.float32, cache_input_features=False, layer0_grad_comm=False
        )
        == 7 * (100 + 2 * (128 + 128)) * 4
    )
