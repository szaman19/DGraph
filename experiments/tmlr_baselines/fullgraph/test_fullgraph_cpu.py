"""CPU (gloo) unit tests verifying forward/backward parity and PipeGCN staleness."""

from __future__ import annotations

import os
import socket
import sys
from pathlib import Path
from typing import Dict, Tuple

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

# Ensure experiments/tmlr_baselines is on sys.path even if invoked directly via pytest
_THIS_DIR = Path(__file__).resolve().parent
_BL_DIR = _THIS_DIR.parent
_REPO_ROOT = _BL_DIR.parent.parent
for _p in (str(_REPO_ROOT), str(_BL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from DGraph.distributed import HaloExchange
from DGraph.distributed.commInfo import (
    CommunicationPattern,
    compute_boundary_vertices,
    compute_halo_vertices,
    compute_local_edge_list,
    compute_local_vertices,
    compute_recv_offsets,
)

import common
from fullgraph._loss import compute_distributed_loss, prepare_graph_edges
from fullgraph.cagnet import (
    CAGNETModel,
    build_cagnet1d_state,
    build_cagnet15d_state,
    compute_cagnet_comm_bytes,
)
from fullgraph.dgraph_gcn import (
    DGraphGCNModel,
    build_dgraph_adj,
    compute_dgraph_comm_bytes,
)
from fullgraph.pipegcn import (
    PipeGCNModel,
    build_pipegcn_shared_adjs,
    compute_pipegcn_comm_bytes,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _GlooComm:
    """CPU gloo duck-typed Communicator supporting HaloExchangeImpl."""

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
    """CPU equivalent of DGraph.distributed.commInfo.build_communication_pattern."""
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
    """Single-process 3-layer aggregate-then-transform GCN reference."""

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

    def forward(self, x: torch.Tensor, adj_csr: torch.Tensor, adj_t_csr: torch.Tensor) -> torch.Tensor:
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
    # Intentionally leave some vertices (and potentially an entire rank) with no train nodes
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
# Worker 1: Parity across DGraph, CAGNET-1D, CAGNET-1.5D (W=4 and W=8)
# ---------------------------------------------------------------------------


def _parity_worker(
    rank: int,
    world_size: int,
    port: int,
    normalize_adj: bool,
    unbalanced: bool,
    methods: Tuple[str, ...],
):
    _init_gloo(rank, world_size, port)
    common.disable_dgraph_timing_report()
    try:
        num_nodes = 37
        in_dim = 8
        hidden_dim = 6
        num_classes = 5
        edge_index_e2, x_global, labels_global, train_mask_global = _make_synthetic_graph(
            num_nodes=num_nodes, num_edges=160, in_dim=in_dim, num_classes=num_classes, seed=123
        )

        if unbalanced:
            # Irregular placement where ranks have different node counts and rank world_size-1 has no train nodes
            g = torch.Generator().manual_seed(77)
            placement = torch.randint(0, world_size, (num_nodes,), generator=g)
            # Force all train nodes onto ranks 0..(world_size-2) so last rank has 0 train nodes
            train_mask_global = placement != (world_size - 1)
        else:
            placement = torch.arange(num_nodes, dtype=torch.long) % world_size

        edge_norm, edge_weight = prepare_graph_edges(
            edge_index_e2, num_nodes=num_nodes, normalize_adj=normalize_adj, dtype=torch.float32
        )

        # Single-process reference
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
                )
                model = CAGNETModel(in_dim, hidden_dim, num_classes, state=state, num_layers=3)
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
                )
                model = CAGNETModel(in_dim, hidden_dim, num_classes, state=state, num_layers=3)
                _copy_ref_weights(ref_model, model)
                ddp_model = DDP(model)
                logits = ddp_model(x_local)
            else:
                raise ValueError(method)

            loss = compute_distributed_loss(
                logits, local_labels, local_train_mask, global_train_count, world_size, "ce"
            )
            loss.backward()

            # Check forward logits parity
            torch.testing.assert_close(logits, ref_logits[local_ids], atol=1e-5, rtol=1e-5)

            # Check globally averaged loss parity
            loss_val = loss.detach().clone()
            dist.all_reduce(loss_val, op=dist.ReduceOp.SUM)
            avg_loss = loss_val / world_size
            torch.testing.assert_close(avg_loss, ref_loss.detach(), atol=1e-5, rtol=1e-5)

            # Check parameter gradient parity (after DDP averaging)
            for ref_lin, conv in zip(ref_model.linears, model.convs):
                torch.testing.assert_close(
                    conv.linear.weight.grad, ref_lin.weight.grad, atol=1e-5, rtol=1e-5
                )
                torch.testing.assert_close(
                    conv.linear.bias.grad, ref_lin.bias.grad, atol=1e-5, rtol=1e-5
                )

            # Check input feature gradient parity (note: DDP only averages model params, not x_local;
            # compute_distributed_loss scales by world_size, so x_local.grad is scaled by world_size)
            torch.testing.assert_close(
                x_local.grad / float(world_size),
                x_ref.grad[local_ids],
                atol=1e-5,
                rtol=1e-5,
            )
    finally:
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Worker 2: PipeGCN multi-step + exact 1-step stale semantics
# ---------------------------------------------------------------------------


def _pipegcn_worker(rank: int, world_size: int, port: int):
    _init_gloo(rank, world_size, port)
    try:
        num_nodes = 32
        in_dim = 6
        hidden_dim = 5
        num_classes = 4
        edge_index_e2, x_global, labels_global, train_mask_global = _make_synthetic_graph(
            num_nodes=num_nodes, num_edges=120, in_dim=in_dim, num_classes=num_classes, seed=321
        )
        placement = torch.arange(num_nodes, dtype=torch.long) % world_size
        edge_norm, edge_weight = prepare_graph_edges(
            edge_index_e2, num_nodes=num_nodes, normalize_adj=True, dtype=torch.float32
        )

        comm_pattern = _build_cpu_comm_pattern(edge_norm, placement, rank, world_size)
        shared_adjs = build_pipegcn_shared_adjs(
            comm_pattern,
            edge_index_e2=edge_norm,
            node_rank_placement=placement,
            rank=rank,
            device="cpu",
            dtype=torch.float32,
            edge_weight=edge_weight,
        )

        local_ids = torch.where(placement == rank)[0]
        local_x = x_global[local_ids]
        local_labels = labels_global[local_ids]
        local_train_mask = train_mask_global[local_ids]
        global_train_count = int(train_mask_global.sum().item())

        # 1. Verify exact comm_bytes parity with DGraph
        assert compute_pipegcn_comm_bytes(
            comm_pattern, in_dim, hidden_dim, num_layers=3, dtype=torch.float32
        ) == compute_dgraph_comm_bytes(
            comm_pattern, in_dim, hidden_dim, num_layers=3, dtype=torch.float32
        )

        # 2. Verify exact 1-step stale forward & backward semantics on single PipeGCNHaloLayer
        adj_full_csr, adj_full_t_csr = build_dgraph_adj(
            comm_pattern, edge_norm, placement, rank, device="cpu", dtype=torch.float32, edge_weight=edge_weight
        )
        comm = _GlooComm(rank, world_size)
        exchanger = HaloExchange(comm)

        # Build a 1-layer PipeGCN model to isolate PipeGCNSpMM forward & backward
        from fullgraph.pipegcn import PipeGCNHaloLayer, build_pipegcn_layer_state

        st = build_pipegcn_layer_state(comm_pattern, shared_adjs, in_dim, device="cpu", dtype=torch.float32)
        layer = PipeGCNHaloLayer(in_dim, hidden_dim, state=st, apply_relu=False)
        with torch.no_grad():
            layer.linear.weight.copy_(torch.eye(hidden_dim, in_dim))
            layer.linear.bias.zero_()

        # Step 0: cached_halo == 0, cached_grad_send == 0
        x0 = torch.randn_like(local_x, requires_grad=True)
        out0 = layer(x0)
        expected_out0 = torch.sparse.mm(shared_adjs[0], x0.detach()) @ layer.linear.weight.t()
        torch.testing.assert_close(out0, expected_out0, atol=1e-5, rtol=1e-5)

        g_out0 = torch.randn_like(out0)
        out0.backward(g_out0)
        g_agg0 = g_out0 @ layer.linear.weight
        expected_gx0 = torch.sparse.mm(shared_adjs[1], g_agg0)
        torch.testing.assert_close(x0.grad, expected_gx0, atol=1e-5, rtol=1e-5)

        # Step 1: should use halo from x0 and grad_send from g_agg0!
        x1 = torch.randn_like(local_x, requires_grad=True)
        out1 = layer(x1)
        halo_from_x0 = exchanger(x0.detach(), comm_pattern)
        expected_agg1 = torch.sparse.mm(shared_adjs[0], x1.detach()) + (
            torch.sparse.mm(shared_adjs[2], halo_from_x0) if comm_pattern.num_halo_vertices > 0 else 0.0
        )
        expected_out1 = expected_agg1 @ layer.linear.weight.t()
        torch.testing.assert_close(out1, expected_out1, atol=1e-5, rtol=1e-5)

        g_out1 = torch.randn_like(out1)
        out1.backward(g_out1)
        g_agg1 = g_out1 @ layer.linear.weight
        # Exact grad_send from step 0 via HaloExchange backward
        x0_probe = x0.detach().clone().requires_grad_(True)
        halo_probe = exchanger(x0_probe, comm_pattern)
        if comm_pattern.num_halo_vertices > 0:
            grad_halo0 = torch.sparse.mm(shared_adjs[3], g_agg0)
            halo_probe.backward(grad_halo0)
            expected_grad_send0 = x0_probe.grad
        else:
            expected_grad_send0 = torch.zeros_like(x1)
        expected_gx1 = torch.sparse.mm(shared_adjs[1], g_agg1) + expected_grad_send0
        torch.testing.assert_close(x1.grad, expected_gx1, atol=1e-5, rtol=1e-5)

        # 3. Verify multi-step 3-layer PipeGCN + DDP + Adam training runs cleanly without deadlocks or NaNs
        common.seed_everything(555)
        model = PipeGCNModel(
            in_channels=in_dim,
            hidden_channels=hidden_dim,
            out_channels=num_classes,
            comm_pattern=comm_pattern,
            shared_adjs=shared_adjs,
            num_layers=3,
            device="cpu",
            dtype=torch.float32,
        )
        ddp_model = DDP(model)
        opt = torch.optim.Adam(ddp_model.parameters(), lr=0.01)
        for _ in range(6):
            opt.zero_grad()
            logits = ddp_model(local_x)
            loss = compute_distributed_loss(
                logits, local_labels, local_train_mask, global_train_count, world_size, "ce"
            )
            loss.backward()
            opt.step()
            assert torch.isfinite(loss).all()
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
        args=(4, port, normalize_adj, unbalanced, ("dgraph", "cagnet1d", "cagnet15d")),
        nprocs=4,
        join=True,
    )


def test_cagnet15d_parity_w8():
    port = _find_free_port()
    mp.spawn(
        _parity_worker,
        args=(8, port, True, True, ("cagnet1d", "cagnet15d")),
        nprocs=8,
        join=True,
    )


@pytest.mark.parametrize("world_size", [2, 4])
def test_pipegcn_multistep_and_staleness(world_size: int):
    port = _find_free_port()
    mp.spawn(
        _pipegcn_worker,
        args=(world_size, port),
        nprocs=world_size,
        join=True,
    )


def test_comm_bytes_formulas():
    # Synthetic CommunicationPattern for unit check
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
    # send_offset[-1] = 7, F_layer = [100, 128, 128], sum = 356
    # fp32: 7 * 356 * 4 * 2 = 19936 bytes
    assert compute_dgraph_comm_bytes(cp, 100, 128, 3, torch.float32) == 7 * 356 * 4 * 2
    assert compute_dgraph_comm_bytes(cp, 100, 128, 3, torch.float16) == 7 * 356 * 2 * 2
    assert compute_pipegcn_comm_bytes(cp, 100, 128, 3, torch.float32) == 7 * 356 * 4 * 2
