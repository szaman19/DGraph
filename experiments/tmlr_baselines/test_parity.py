"""GPU parity & correctness suite across all TMLR baseline tracks.

Run under 4 GPUs via (from repo root):
  source experiments/tmlr_baselines/env_baselines.sh
  torchrun --standalone --nnodes=1 --nproc-per-node=4 -m pytest \
      experiments/tmlr_baselines/test_parity.py -v
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import common
from DGraph.Communicator import Communicator
from DGraph.distributed import HaloExchange, build_communication_pattern
from fullgraph._loss import compute_distributed_loss, prepare_graph_edges
from fullgraph.cagnet import (
    CAGNETModel,
    build_cagnet1d_state,
    build_cagnet15d_state,
)
from fullgraph.dgraph_gcn import DGraphGCNModel, prepare_dgraph_state
from fullgraph.pipegcn import PipeGCNModel, build_pipegcn_shared_adjs

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="GPU parity suite requires CUDA"
)


@pytest.fixture(scope="module")
def dist_env():
    common.disable_dgraph_timing_report()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rank, world_size, local_rank = common.setup_distributed("nccl")
    device = torch.device(f"cuda:{local_rank}")
    comm = Communicator.init_process_group("nccl")
    yield rank, world_size, device, comm
    dist.barrier()


def _collective_assert_allclose(
    a: torch.Tensor, b: torch.Tensor, device: torch.device, atol: float, rtol: float, msg: str
) -> None:
    """Ensure all ranks fail or pass together so pytest never deadlocks on subsequent collectives."""
    ok_local = bool(torch.allclose(a, b, atol=atol, rtol=rtol))
    diff_local = float((a - b).abs().max().item()) if a.numel() > 0 else 0.0
    ok_t = torch.tensor([1 if ok_local else 0], dtype=torch.int32, device=device)
    diff_t = torch.tensor([diff_local], dtype=torch.float32, device=device)
    dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
    dist.all_reduce(diff_t, op=dist.ReduceOp.MAX)
    assert ok_t.item() == 1, f"{msg} (global max_abs_diff={diff_t.item():.3e}, atol={atol}, rtol={rtol})"


def _build_synthetic_graph(num_nodes: int = 2000, num_edges: int = 20000, feat_dim: int = 32, seed: int = 123):
    g = torch.Generator(device="cpu").manual_seed(seed)
    src = torch.randint(0, num_nodes, (num_edges,), dtype=torch.long, generator=g)
    dst = torch.randint(0, num_nodes, (num_edges,), dtype=torch.long, generator=g)
    ei = torch.stack([src, dst], dim=1)
    ei = ei[ei[:, 0] != ei[:, 1]]
    ei = torch.unique(ei, dim=0)
    x = torch.randn(num_nodes, feat_dim, dtype=torch.float32, generator=g) * 0.5
    labels = torch.randint(0, 7, (num_nodes,), dtype=torch.long, generator=g)
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[: num_nodes // 2] = True
    return ei, x, labels, train_mask


@pytest.mark.parametrize("partition_mode", ["metis", "round_robin"])
def test_gpu_fullgraph_exact_parity_w4(dist_env, tmp_path_factory, partition_mode: str) -> None:
    """Verify DGraph == PyG GCNConv (ref) == CAGNET-1D == CAGNET-1.5D (c=2) on 4 GPUs."""
    rank, world_size, device, comm = dist_env
    assert world_size == 4, f"Expected 4 GPUs, got {world_size}"

    from torch_geometric.nn import GCNConv

    common.seed_everything(42)
    num_nodes, hidden_dim, num_classes = 2000, 32, 7
    ei_raw, x_global, labels_global, train_mask_global = _build_synthetic_graph(
        num_nodes=num_nodes, num_edges=20000, feat_dim=32, seed=42
    )
    part_dir = tmp_path_factory.mktemp(f"part_{partition_mode}") if rank == 0 else None
    part_dir_list = [str(part_dir) if rank == 0 else None]
    dist.broadcast_object_list(part_dir_list, src=0)

    node_rank_placement, sha = common.get_partition(
        ei_raw, num_nodes, world_size, mode=partition_mode, cache_dir=part_dir_list[0], dataset_name="synth"
    )
    assert node_rank_placement.numel() == num_nodes
    local_ids = torch.where(node_rank_placement == rank)[0]

    # Single-GPU PyG reference
    ei_pyg = ei_raw.t().contiguous().to(device)
    x_dev = x_global.to(device)
    y_dev = labels_global.to(device)
    tmask_dev = train_mask_global.to(device)

    common.seed_everything(99)
    pyg_convs = nn.ModuleList(
        [
            GCNConv(32, hidden_dim, cached=True, normalize=True, add_self_loops=True),
            GCNConv(hidden_dim, hidden_dim, cached=True, normalize=True, add_self_loops=True),
            GCNConv(hidden_dim, num_classes, cached=True, normalize=True, add_self_loops=True),
        ]
    ).to(device)
    h_ref = F.relu(pyg_convs[0](x_dev, ei_pyg))
    h_ref = F.relu(pyg_convs[1](h_ref, ei_pyg))
    logits_ref = pyg_convs[2](h_ref, ei_pyg)
    loss_ref = F.cross_entropy(logits_ref[tmask_dev], y_dev[tmask_dev])
    loss_ref.backward()
    ref_grads = [
        p.grad.detach().clone()
        for conv in pyg_convs
        for p in (conv.lin.weight, conv.bias)
    ]

    # Shared normalized edges for distributed methods
    ei_norm, ew = prepare_graph_edges(ei_raw, num_nodes=num_nodes, normalize_adj=True, dtype=torch.float32)
    x_local = x_global[local_ids].to(device)
    y_local = labels_global[local_ids].to(device)
    tmask_local = train_mask_global[local_ids].to(device)
    global_train_count = int(train_mask_global.sum().item())

    # 1. DGraph
    cp_dg, adj_dg = prepare_dgraph_state(
        ei_norm, node_rank_placement, rank, world_size, device, torch.float32, edge_weight=ew
    )
    dg_model = DGraphGCNModel(32, hidden_dim, num_classes, HaloExchange(comm), num_layers=3).to(device)
    with torch.no_grad():
        for i, conv in enumerate(pyg_convs):
            dg_model.convs[i].linear.weight.copy_(conv.lin.weight)
            dg_model.convs[i].linear.bias.copy_(conv.bias)
    dg_ddp = DDP(dg_model, device_ids=[device.index], output_device=device.index)
    logits_dg = dg_ddp(x_local, cp_dg, adj_dg)
    loss_dg = compute_distributed_loss(logits_dg, y_local, tmask_local, global_train_count, world_size, "ce")
    loss_dg.backward()
    _collective_assert_allclose(logits_dg, logits_ref[local_ids.to(device)], device, atol=5e-4, rtol=1e-3, msg="dgraph logits mismatch")
    for idx, layer in enumerate(dg_model.convs):
        _collective_assert_allclose(layer.linear.weight.grad, ref_grads[2 * idx], device, atol=5e-4, rtol=1e-3, msg="dgraph w.grad mismatch")
        _collective_assert_allclose(layer.linear.bias.grad, ref_grads[2 * idx + 1], device, atol=5e-4, rtol=1e-3, msg="dgraph b.grad mismatch")

    # 2. CAGNET-1D & CAGNET-1.5D (c=2)
    for name, builder in [
        ("cagnet1d", lambda: build_cagnet1d_state(ei_norm, node_rank_placement, rank, world_size, device, torch.float32, ew)),
        ("cagnet15d", lambda: build_cagnet15d_state(ei_norm, node_rank_placement, rank, world_size, device, torch.float32, ew, c=2)),
    ]:
        state = builder()
        c_model = CAGNETModel(32, hidden_dim, num_classes, state, num_layers=3).to(device)
        with torch.no_grad():
            for i, conv in enumerate(pyg_convs):
                c_model.convs[i].linear.weight.copy_(conv.lin.weight)
                c_model.convs[i].linear.bias.copy_(conv.bias)
        c_ddp = DDP(c_model, device_ids=[device.index], output_device=device.index)
        logits_c = c_ddp(x_local)
        loss_c = compute_distributed_loss(logits_c, y_local, tmask_local, global_train_count, world_size, "ce")
        loss_c.backward()
        _collective_assert_allclose(logits_c, logits_ref[local_ids.to(device)], device, atol=5e-4, rtol=1e-3, msg=f"{name} logits mismatch")
        for idx, layer in enumerate(c_model.convs):
            _collective_assert_allclose(layer.linear.weight.grad, ref_grads[2 * idx], device, atol=5e-4, rtol=1e-3, msg=f"{name} w.grad mismatch")
            _collective_assert_allclose(layer.linear.bias.grad, ref_grads[2 * idx + 1], device, atol=5e-4, rtol=1e-3, msg=f"{name} b.grad mismatch")


def test_gpu_pipegcn_runs_cleanly_w4(dist_env) -> None:
    """Verify PipeGCN async forward+backward runs 10 training steps cleanly on 4 GPUs."""
    rank, world_size, device, _comm = dist_env
    ei_raw, x_global, labels_global, train_mask_global = _build_synthetic_graph(seed=7)
    node_rank_placement, _ = common.get_partition(ei_raw, 2000, world_size, mode="round_robin")
    local_ids = torch.where(node_rank_placement == rank)[0]
    ei_norm, ew = prepare_graph_edges(ei_raw, num_nodes=2000, normalize_adj=True, dtype=torch.float32)

    cp = build_communication_pattern(ei_norm, node_rank_placement, rank, world_size)
    shared_adjs = build_pipegcn_shared_adjs(cp, ei_norm, node_rank_placement, rank, device, torch.float32, ew)
    model = PipeGCNModel(32, 32, 7, cp, shared_adjs, num_layers=3, device=device, dtype=torch.float32).to(device)
    ddp = DDP(model, device_ids=[device.index], output_device=device.index)
    opt = torch.optim.Adam(ddp.parameters(), lr=1e-3)
    x_local = x_global[local_ids].to(device)
    y_local = labels_global[local_ids].to(device)
    tmask_local = train_mask_global[local_ids].to(device)
    g_count = int(train_mask_global.sum().item())

    for _ in range(10):
        opt.zero_grad()
        out = ddp(x_local)
        loss = compute_distributed_loss(out, y_local, tmask_local, g_count, world_size, "ce")
        loss.backward()
        opt.step()
    assert torch.isfinite(loss).item()


def test_gpu_nnp_exactness_w4(dist_env) -> None:
    """Verify distributed DGraph NNP energy & autograd forces match single-GPU reference on 4 GPUs."""
    rank, world_size, device, comm = dist_env
    from DGraph.distributed.commInfo import compute_local_vertices
    from pyg_and_nnp.bench_nnp_exactness import (
        RBFEdgeNNP,
        build_comm_pattern_for_device,
        build_perturbed_fcc,
        build_radius_graph,
        compute_nnp_metrics,
        eval_distributed_nnp,
        eval_single_device_nnp,
        pretrain_nnp_on_lj,
        spatial_2x2_partition,
    )

    pos_cpu = build_perturbed_fcc(nx=6, ny=6, nz=6, seed=42)
    edges_cpu = build_radius_graph(pos_cpu, cutoff=4.42)
    part_cpu = spatial_2x2_partition(pos_cpu)
    cross = part_cpu[edges_cpu[:, 0]] != part_cpu[edges_cpu[:, 1]]
    seam = torch.zeros(pos_cpu.size(0), dtype=torch.bool)
    seam[edges_cpu[cross, 1]] = True

    model = RBFEdgeNNP(hidden_dim=32, num_rbf=16, num_layers=3, cutoff=4.42).to(device)
    if rank == 0:
        pretrain_nnp_on_lj(model, cutoff=4.42, device=device, steps=15, seed=43)
    for p in model.parameters():
        dist.broadcast(p.data, src=0)
    model.eval()

    e_ref_t = torch.zeros(1, dtype=torch.float64, device=device)
    f_ref_t = torch.zeros(pos_cpu.size(0), 3, dtype=torch.float32, device=device)
    if rank == 0:
        e_ref, f_ref = eval_single_device_nnp(model, pos_cpu.to(device), edges_cpu.to(device))
        e_ref_t.fill_(e_ref)
        f_ref_t.copy_(f_ref)
    dist.broadcast(e_ref_t, src=0)
    dist.broadcast(f_ref_t, src=0)

    cp = build_comm_pattern_for_device(edges_cpu, part_cpu, rank, world_size, device)
    local_verts = compute_local_vertices(part_cpu, rank)
    e_dg, f_dg, _ = eval_distributed_nnp(
        model, pos_cpu[local_verts].to(device), local_verts, pos_cpu.size(0), cp, HaloExchange(comm)
    )
    metrics = compute_nnp_metrics(e_dg, f_dg.cpu(), float(e_ref_t.item()), f_ref_t.cpu(), seam)
    assert metrics["energy_err_mev_per_atom"] < 1e-3
    assert metrics["force_rmse_mev_per_A"] < 1e-2
    assert metrics["net_force_norm_eV_per_A"] < 1e-2
