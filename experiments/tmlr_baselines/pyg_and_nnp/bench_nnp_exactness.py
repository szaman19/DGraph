#!/usr/bin/env python3
"""Track 2 — 3D Neural Network Potential (Energy & Autograd Forces) Exactness Benchmark.

Demonstrates distributed HaloExchange autograd exactness vs. communication-reducing
approximations on a 3D perturbed FCC atomic supercell (default 16x16x16x4 = 16,384 atoms)
spatially partitioned across W=4 ranks (2x2 split on (x, y) median coordinates):

  1. exact_w1           : Single-device exact reference (E_ref, F_ref)
  2. dgraph_w4          : Distributed DGraph via HaloExchange on r and every h^(l)
  3. partition_drop_w4  : Drops cross-partition edges (Cluster-GCN style)
  4. neighbor_sample_k* : Uniformly samples <= k incoming neighbors per atom (k=16,12,8; 5 seeds)
  5. stale_halo_w4      : Evaluates at r(t+1) with step-t stale halo embeddings (PipeGCN style)

Launch on 4 GPUs:
  torchrun --standalone --nproc_per_node=4 bench_nnp_exactness.py --device cuda

Launch on 4 CPU ranks (gloo):
  torchrun --standalone --nproc_per_node=4 bench_nnp_exactness.py --device cpu --nx 6 --ny 6 --nz 6

Outputs (under experiments/tmlr_baselines/results/nnp/):
  - nnp_exactness.json
  - nnp_spatial_slice.npz
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree

from DGraph.distributed.commInfo import (
    CommunicationPattern,
    build_communication_pattern,
    compute_boundary_vertices,
    compute_halo_vertices,
    compute_local_edge_list,
    compute_local_vertices,
    compute_recv_offsets,
)
from DGraph.distributed.haloExchange import HaloExchange

import common

_THIS_DIR = Path(__file__).resolve().parent
_DEFAULT_RESULTS_DIR = _THIS_DIR.parent / "results" / "nnp"


# ---------------------------------------------------------------------------
# CPU Gloo Shim (mirrors DGraph.Communicator("nccl") using gloo on CPU)
# ---------------------------------------------------------------------------


class _GlooCPUCommunicator:
    """Minimal Communicator-compatible wrapper for CPU gloo testing of HaloExchange."""

    def __init__(self) -> None:
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()

    def get_rank(self) -> int:
        return self.rank

    def get_world_size(self) -> int:
        return self.world_size

    def alloc_buffer(
        self, size: tuple[int, ...], dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        return torch.empty(size, dtype=dtype, device=device)

    def put(
        self,
        send_buffer: torch.Tensor,
        recv_buffer: torch.Tensor,
        send_offsets: torch.Tensor,
        recv_offsets: torch.Tensor,
        remote_offsets: Optional[torch.Tensor] = None,
    ) -> None:
        _ = remote_offsets
        feature_dim = send_buffer.shape[1] if send_buffer.ndim == 2 else 1
        send_splits = (
            (send_offsets[1:] - send_offsets[:-1]).to(torch.long) * feature_dim
        ).tolist()
        recv_splits = (
            (recv_offsets[1:] - recv_offsets[:-1]).to(torch.long) * feature_dim
        ).tolist()
        dist.all_to_all_single(
            output=recv_buffer.contiguous().view(-1),
            input=send_buffer.contiguous().view(-1),
            output_split_sizes=recv_splits,
            input_split_sizes=send_splits,
        )

    def barrier(self) -> None:
        dist.barrier()


def _build_comm_pattern_cpu(
    global_edge_list: torch.Tensor,
    partitioning: torch.Tensor,
    rank: int,
    world_size: int,
) -> CommunicationPattern:
    """CPU-compatible counterpart to DGraph.distributed.build_communication_pattern."""
    local_verts = compute_local_vertices(partitioning, rank)
    halo_verts = compute_halo_vertices(global_edge_list, partitioning, rank)
    local_edges = compute_local_edge_list(
        global_edge_list, partitioning, local_verts, halo_verts, rank
    )
    send_idx, send_off = compute_boundary_vertices(
        global_edge_list, partitioning, local_verts, rank, world_size
    )
    send_counts = (send_off[1:] - send_off[:-1]).long().cpu()
    comm_map_list = [torch.zeros(world_size, dtype=torch.long) for _ in range(world_size)]
    dist.all_gather(comm_map_list, send_counts)
    comm_map = torch.stack(comm_map_list)
    recv_off, _ = compute_recv_offsets(comm_map, rank)
    return CommunicationPattern(
        rank=rank,
        world_size=world_size,
        num_local_vertices=local_verts.size(0),
        num_halo_vertices=halo_verts.size(0),
        local_edge_list=local_edges,
        send_local_idx=send_idx,
        send_offset=send_off,
        recv_offset=recv_off,
        comm_map=comm_map,
        put_forward_remote_offset=comm_map[:rank, :].sum(0),
        put_backward_remote_offset=comm_map[:, :rank].sum(1),
    )


def build_comm_pattern_for_device(
    global_edge_list: torch.Tensor,
    partitioning: torch.Tensor,
    rank: int,
    world_size: int,
    device: torch.device,
) -> CommunicationPattern:
    """Build CommunicationPattern on CPU or GPU, remap halo indices to recv order, and move to device.

    ``commInfo.compute_local_edge_list`` indexes halo vertices sorted by ascending
    global vertex ID, whereas ``HaloExchange`` delivers ``recv_buffer`` grouped by
    ``(src_rank, src_global_id)``. Applying the inverse permutation on halo source
    columns guarantees exact parity for arbitrary non-block partitions.
    """
    edges_cpu = global_edge_list.cpu()
    part_cpu = partitioning.cpu()
    if device.type == "cuda":
        cp = build_communication_pattern(edges_cpu, part_cpu, rank, world_size)
    else:
        cp = _build_comm_pattern_cpu(edges_cpu, part_cpu, rank, world_size)

    local_edge_list = cp.local_edge_list
    if cp.num_halo_vertices > 0 and local_edge_list.numel() > 0:
        halo_verts = compute_halo_vertices(edges_cpu, part_cpu, rank)
        halo_ranks = part_cpu[halo_verts]
        perm = torch.argsort(halo_ranks, stable=True)
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(perm.numel(), dtype=torch.long)

        halo_mask = local_edge_list[:, 0] >= cp.num_local_vertices
        if halo_mask.any():
            local_edge_list = local_edge_list.clone()
            local_edge_list[halo_mask, 0] = (
                cp.num_local_vertices
                + inv_perm[local_edge_list[halo_mask, 0] - cp.num_local_vertices]
            )

    return CommunicationPattern(
        rank=cp.rank,
        world_size=cp.world_size,
        num_local_vertices=cp.num_local_vertices,
        num_halo_vertices=cp.num_halo_vertices,
        local_edge_list=local_edge_list.to(device),
        send_local_idx=cp.send_local_idx.to(device),
        send_offset=cp.send_offset.cpu(),
        recv_offset=cp.recv_offset.cpu(),
        comm_map=cp.comm_map.cpu(),
        put_forward_remote_offset=cp.put_forward_remote_offset.cpu(),
        put_backward_remote_offset=cp.put_backward_remote_offset.cpu(),
    )


# ---------------------------------------------------------------------------
# 3D Perturbed FCC Atomic Supercell & Shifted-Force Lennard-Jones Physics
# ---------------------------------------------------------------------------


def build_perturbed_fcc(
    nx: int = 16,
    ny: int = 16,
    nz: int = 16,
    lattice_a: float = 3.61,
    perturb_sigma: float = 0.08,
    seed: int = 42,
) -> torch.Tensor:
    """Generate 3D perturbed FCC atomic coordinates [N, 3] in Angstroms."""
    basis = np.array(
        [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]],
        dtype=np.float64,
    ) * lattice_a
    gx, gy, gz = np.meshgrid(
        np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"
    )
    grid = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3).astype(np.float64) * lattice_a
    pos = (grid[:, None, :] + basis[None, :, :]).reshape(-1, 3)
    rng = np.random.default_rng(seed)
    pos = pos + rng.normal(0.0, perturb_sigma, size=pos.shape)
    return torch.tensor(pos, dtype=torch.float32)


def build_radius_graph(pos: torch.Tensor, cutoff: float) -> torch.Tensor:
    """Build directed edge_index [E, 2] (col0=src, col1=dst) for ||r_src - r_dst|| < cutoff."""
    pos_np = pos.detach().cpu().numpy()
    tree = cKDTree(pos_np)
    pairs = tree.query_pairs(r=cutoff, output_type="ndarray")
    if len(pairs) == 0:
        return torch.empty((0, 2), dtype=torch.long)
    u = torch.from_numpy(pairs[:, 0].astype(np.int64))
    v = torch.from_numpy(pairs[:, 1].astype(np.int64))
    src = torch.cat([u, v], dim=0)
    dst = torch.cat([v, u], dim=0)
    return torch.stack([src, dst], dim=1).contiguous()


def spatial_2x2_partition(pos: torch.Tensor) -> torch.Tensor:
    """Partition 3D atoms into 4 balanced subdomains via median (x, y) splits."""
    x = pos[:, 0]
    y = pos[:, 1]
    x_med = torch.median(x)
    x_right = x > x_med
    part = torch.empty(pos.size(0), dtype=torch.long)
    for x_side in (False, True):
        mask_x = x_right == x_side
        y_med = torch.median(y[mask_x])
        y_top = y[mask_x] > y_med
        rank_base = 2 if x_side else 0
        part[mask_x] = rank_base + y_top.long()
    return part


def shifted_force_lj_energy_forces(
    pos: torch.Tensor,
    edge_index_e2: torch.Tensor,
    cutoff: float,
    eps: float = 0.40,
    sigma: float = 2.27,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute smooth shifted-force Lennard-Jones total energy (eV) and forces (eV/A)."""
    pos_req = pos.detach().clone().requires_grad_(True)
    src = edge_index_e2[:, 0]
    dst = edge_index_e2[:, 1]
    vec = pos_req[src] - pos_req[dst]
    r = torch.sqrt((vec * vec).sum(dim=-1) + 1e-12)

    def _u(d: torch.Tensor) -> torch.Tensor:
        sr = sigma / d
        sr6 = sr.pow(6)
        return 4.0 * eps * (sr6 * sr6 - sr6)

    rc = torch.tensor(cutoff, dtype=pos.dtype, device=pos.device)
    sr_c = sigma / rc
    sr6_c = sr_c.pow(6)
    u_rc = 4.0 * eps * (sr6_c * sr6_c - sr6_c)
    du_rc = 4.0 * eps * (-12.0 * sr6_c * sr6_c + 6.0 * sr6_c) / rc

    mask = (r < cutoff).to(pos.dtype)
    pair_u = 0.5 * (_u(r) - u_rc - (r - rc) * du_rc) * mask
    total_energy = pair_u.sum()
    (grad_pos,) = torch.autograd.grad(total_energy, pos_req)
    return total_energy.detach(), (-grad_pos).detach()


# ---------------------------------------------------------------------------
# 3-Layer RBF Edge-Conditioned NNP Model (Single-Device & Distributed)
# ---------------------------------------------------------------------------


class RBFEdgeNNP(nn.Module):
    """3-layer smooth RBF edge-conditioned Neural Network Potential."""

    def __init__(
        self,
        hidden_dim: int = 64,
        num_rbf: int = 16,
        num_layers: int = 3,
        cutoff: float = 4.42,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_rbf = num_rbf
        self.num_layers = num_layers
        self.cutoff = cutoff

        self.node_init = nn.Parameter(torch.randn(1, hidden_dim) * 0.1)
        centers = torch.linspace(0.5, cutoff, num_rbf)
        self.register_buffer("rbf_centers", centers)
        spacing = float(centers[1] - centers[0]) if num_rbf > 1 else 1.0
        self.rbf_gamma = 1.0 / (spacing * spacing)

        self.edge_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(2 * hidden_dim + num_rbf, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(num_layers)
            ]
        )
        self.node_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(2 * hidden_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(num_layers)
            ]
        )
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def compute_edge_rbf(
        self, pos_aug: torch.Tensor, edge_list_e2: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute smooth cosine-enveloped Gaussian RBF edge features."""
        src = edge_list_e2[:, 0]
        dst = edge_list_e2[:, 1]
        vec = pos_aug[src] - pos_aug[dst]
        dist_r = torch.sqrt((vec * vec).sum(dim=-1) + 1e-12)
        env = 0.5 * (1.0 + torch.cos(math.pi * torch.clamp(dist_r / self.cutoff, max=1.0)))
        env = env * (dist_r < self.cutoff).to(pos_aug.dtype)
        diff = dist_r.unsqueeze(-1) - self.rbf_centers.unsqueeze(0)
        rbf = torch.exp(-self.rbf_gamma * diff * diff) * env.unsqueeze(-1)
        return rbf, env

    def message_pass_layer(
        self,
        layer_idx: int,
        h_local: torch.Tensor,
        h_aug: torch.Tensor,
        edge_list_e2: torch.Tensor,
        rbf: torch.Tensor,
        env: torch.Tensor,
    ) -> torch.Tensor:
        """One edge-conditioned Gather-Message-Scatter-Update layer."""
        num_local = h_local.size(0)
        if edge_list_e2.numel() == 0:
            agg = torch.zeros_like(h_local)
        else:
            src = edge_list_e2[:, 0]
            dst = edge_list_e2[:, 1]
            msg_in = torch.cat([h_aug[src], h_aug[dst], rbf], dim=-1)
            msg = self.edge_mlps[layer_idx](msg_in) * env.unsqueeze(-1)
            agg = torch.zeros(
                num_local, self.hidden_dim, dtype=msg.dtype, device=msg.device
            )
            agg.scatter_add_(0, dst.unsqueeze(-1).expand(-1, self.hidden_dim), msg)
        return h_local + self.node_mlps[layer_idx](torch.cat([h_local, agg], dim=-1))

    def forward_single(
        self, pos: torch.Tensor, edge_list_e2: torch.Tensor
    ) -> torch.Tensor:
        """Single-device full-graph forward pass returning per-atom energies [N]."""
        rbf, env = self.compute_edge_rbf(pos, edge_list_e2)
        h = self.node_init.expand(pos.size(0), -1).contiguous()
        for layer_idx in range(self.num_layers):
            h = self.message_pass_layer(layer_idx, h, h, edge_list_e2, rbf, env)
        return self.readout(h).squeeze(-1)

    def forward_distributed(
        self,
        pos_local: torch.Tensor,
        cp: CommunicationPattern,
        halo_exchanger: HaloExchange,
        stale_h_halos: Optional[list[torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Distributed forward pass with HaloExchange on positions and layer features.

        If ``stale_h_halos`` is provided (PipeGCN mode), feeds detached step-t halo
        embeddings at each layer instead of exchanging fresh layer features.
        Returns ``(E_local [num_local], captured_h_locals)``.
        """
        pos_halo = halo_exchanger(pos_local, cp)
        pos_aug = torch.cat([pos_local, pos_halo], dim=0)
        rbf, env = self.compute_edge_rbf(pos_aug, cp.local_edge_list)

        h_local = self.node_init.expand(pos_local.size(0), -1).contiguous()
        captured_locals: list[torch.Tensor] = []
        for layer_idx in range(self.num_layers):
            captured_locals.append(h_local.detach())
            if stale_h_halos is not None:
                h_halo = stale_h_halos[layer_idx]
            else:
                h_halo = halo_exchanger(h_local, cp)
            h_aug = torch.cat([h_local, h_halo], dim=0)
            h_local = self.message_pass_layer(
                layer_idx, h_local, h_aug, cp.local_edge_list, rbf, env
            )
        e_local = self.readout(h_local).squeeze(-1)
        return e_local, captured_locals


def pretrain_nnp_on_lj(
    model: RBFEdgeNNP,
    cutoff: float,
    device: torch.device,
    steps: int = 150,
    seed: int = 123,
) -> dict:
    """Pre-train NNP on a 256-atom (4x4x4) perturbed FCC sample against shifted-force LJ."""
    pos_train = build_perturbed_fcc(
        nx=4, ny=4, nz=4, lattice_a=3.61, perturb_sigma=0.08, seed=seed
    ).to(device)
    edges_train = build_radius_graph(pos_train, cutoff).to(device)
    e_target, f_target = shifted_force_lj_energy_forces(pos_train, edges_train, cutoff)

    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses: list[float] = []
    n_atoms = float(pos_train.size(0))
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        pos_in = pos_train.detach().clone().requires_grad_(True)
        e_pred = model.forward_single(pos_in, edges_train).sum()
        (grad_pos,) = torch.autograd.grad(e_pred, pos_in, create_graph=True)
        f_pred = -grad_pos
        loss_e = ((e_pred - e_target) / n_atoms) ** 2
        loss_f = F.mse_loss(f_pred, f_target)
        loss = loss_e + loss_f
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    with torch.no_grad():
        f_rms_mev = float(torch.sqrt((f_target ** 2).mean()).item() * 1000.0)
    return {
        "steps": steps,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "lj_target_force_rms_mev_per_A": f_rms_mev,
    }


# ---------------------------------------------------------------------------
# Evaluation & Metrics
# ---------------------------------------------------------------------------


def eval_single_device_nnp(
    model: RBFEdgeNNP, pos: torch.Tensor, edges_e2: torch.Tensor
) -> tuple[float, torch.Tensor]:
    """Return (total_energy_eV, forces [N, 3] in eV/A) on a single device."""
    pos_req = pos.detach().clone().requires_grad_(True)
    e_total = model.forward_single(pos_req, edges_e2).sum()
    (grad_pos,) = torch.autograd.grad(e_total, pos_req)
    return float(e_total.detach().item()), (-grad_pos).detach()


def eval_distributed_nnp(
    model: RBFEdgeNNP,
    pos_local: torch.Tensor,
    local_verts: torch.Tensor,
    num_total_atoms: int,
    cp: CommunicationPattern,
    halo_exchanger: HaloExchange,
    stale_h_halos: Optional[list[torch.Tensor]] = None,
) -> tuple[float, torch.Tensor, list[torch.Tensor]]:
    """Run distributed NNP energy & autograd forces across ranks.

    Every rank calls ``e_local.sum().backward()`` so ``HaloExchangeImpl.backward``
    automatically routes ``dE/dr_halo`` and ``dE/dh_halo`` back to owner ranks.
    Returns ``(total_energy_eV, global_forces [N, 3], captured_h_locals)``.
    """
    pos_req = pos_local.detach().clone().requires_grad_(True)
    e_local, captured_locals = model.forward_distributed(
        pos_req, cp, halo_exchanger, stale_h_halos=stale_h_halos
    )
    e_local_sum = e_local.sum()
    e_local_sum.backward()
    f_local = (-pos_req.grad).detach()

    # Reduce scalar total energy across ranks
    e_tensor = e_local_sum.detach().clone()
    dist.all_reduce(e_tensor, op=dist.ReduceOp.SUM)

    # Assemble global forces on all ranks via all_reduce on sparse slot buffer
    f_global = torch.zeros(
        num_total_atoms, 3, dtype=f_local.dtype, device=f_local.device
    )
    f_global[local_verts.to(f_local.device)] = f_local
    dist.all_reduce(f_global, op=dist.ReduceOp.SUM)
    return float(e_tensor.item()), f_global, captured_locals


def sample_k_incoming_edges(
    edge_index_e2: torch.Tensor, num_nodes: int, k: int, seed: int
) -> torch.Tensor:
    """Uniformly sample at most k incoming neighbors per destination atom."""
    rng = np.random.default_rng(seed)
    dst_np = edge_index_e2[:, 1].cpu().numpy()
    order = np.argsort(dst_np, kind="mergesort")
    sorted_edges = edge_index_e2.cpu().numpy()[order]
    sorted_dst = dst_np[order]
    counts = np.bincount(sorted_dst, minlength=num_nodes)
    offsets = np.zeros(num_nodes + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(counts)

    keep_chunks = []
    for i in range(num_nodes):
        s, e = offsets[i], offsets[i + 1]
        deg = e - s
        if deg == 0:
            continue
        if deg <= k:
            keep_chunks.append(sorted_edges[s:e])
        else:
            idx = rng.choice(deg, size=k, replace=False)
            keep_chunks.append(sorted_edges[s + idx])

    if not keep_chunks:
        return torch.empty((0, 2), dtype=torch.long)
    sampled = np.concatenate(keep_chunks, axis=0)
    return torch.from_numpy(sampled).long()


def compute_nnp_metrics(
    e_pred: float,
    f_pred: torch.Tensor,
    e_ref: float,
    f_ref: torch.Tensor,
    seam_mask: torch.Tensor,
) -> dict:
    """Compute energy, force, seam/interior, and net-force conservation metrics."""
    n_atoms = f_ref.size(0)
    f_diff = (f_pred - f_ref).cpu()
    f_err_norm = torch.linalg.norm(f_diff, dim=-1) * 1000.0  # meV / A

    e_pred_mev_atom = e_pred * 1000.0 / n_atoms
    e_ref_mev_atom = e_ref * 1000.0 / n_atoms
    e_err_mev_atom = abs(e_pred - e_ref) * 1000.0 / n_atoms

    force_rmse = float(torch.sqrt((f_diff ** 2).mean()).item() * 1000.0)
    force_mae = float(f_diff.abs().mean().item() * 1000.0)
    force_max_vec = float(f_err_norm.max().item())

    net_force_ev = float(torch.linalg.norm(f_pred.cpu().sum(dim=0)).item())
    net_force_mev = net_force_ev * 1000.0

    seam_cpu = seam_mask.cpu()
    seam_rmse = (
        float(torch.sqrt((f_diff[seam_cpu] ** 2).mean()).item() * 1000.0)
        if seam_cpu.any()
        else 0.0
    )
    int_rmse = (
        float(torch.sqrt((f_diff[~seam_cpu] ** 2).mean()).item() * 1000.0)
        if (~seam_cpu).any()
        else 0.0
    )

    return {
        "energy_mev_per_atom": float(e_pred_mev_atom),
        "energy_ref_mev_per_atom": float(e_ref_mev_atom),
        "energy_err_mev_per_atom": float(e_err_mev_atom),
        "force_rmse_mev_per_A": force_rmse,
        "force_mae_mev_per_A": force_mae,
        "force_max_err_mev_per_A": force_max_vec,
        "seam_force_rmse_mev_per_A": seam_rmse,
        "interior_force_rmse_mev_per_A": int_rmse,
        "net_force_norm_eV_per_A": net_force_ev,
        "net_force_norm_mev_per_A": net_force_mev,
        "net_force_per_atom_mev_per_A": net_force_mev / n_atoms,
    }


def _aggregate_seed_metrics(seed_metrics: list[dict]) -> dict:
    keys = [
        "energy_mev_per_atom",
        "energy_err_mev_per_atom",
        "force_rmse_mev_per_A",
        "force_mae_mev_per_A",
        "force_max_err_mev_per_A",
        "seam_force_rmse_mev_per_A",
        "interior_force_rmse_mev_per_A",
        "net_force_norm_eV_per_A",
        "net_force_norm_mev_per_A",
        "net_force_per_atom_mev_per_A",
    ]
    out: dict = {"num_seeds": len(seed_metrics), "per_seed": seed_metrics}
    for k in keys:
        vals = np.asarray([m[k] for m in seed_metrics], dtype=np.float64)
        out[k] = float(vals.mean())
        out[f"{k}_std"] = float(vals.std())
    return out


# ---------------------------------------------------------------------------
# Main Experiment Driver
# ---------------------------------------------------------------------------


def run_nnp_experiment(
    nx: int = 16,
    ny: int = 16,
    nz: int = 16,
    lattice_a: float = 3.61,
    perturb_sigma: float = 0.08,
    cutoff: float = 4.42,
    hidden_dim: int = 64,
    num_rbf: int = 16,
    num_layers: int = 3,
    pretrain_steps: int = 150,
    md_step_sigma: float = 0.03,
    sample_ks: tuple[int, ...] = (16, 12, 8),
    sample_seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    device_str: str = "cuda",
    results_dir: Path = _DEFAULT_RESULTS_DIR,
    seed: int = 42,
) -> dict:
    """Run full 4-rank NNP exactness vs. approximation benchmark."""
    backend = "nccl" if device_str == "cuda" else "gloo"
    if backend == "gloo":
        import os

        gloo_if = os.environ.get("GLOO_SOCKET_IFNAME")
        if gloo_if and not Path(f"/sys/class/net/{gloo_if}").exists():
            os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    rank, world_size, local_rank = common.setup_distributed(backend=backend)
    assert world_size == 4, f"Expected world_size=4 for 2x2 spatial split, got {world_size}"

    if device_str == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        device = torch.device(f"cuda:{local_rank}")
        from DGraph.Communicator import Communicator

        comm = Communicator("nccl")
    else:
        device = torch.device("cpu")
        comm = _GlooCPUCommunicator()

    common.disable_dgraph_timing_report()
    common.seed_everything(seed)

    # 1. Build deterministic 3D FCC supercell & radius graph on CPU
    pos_cpu = build_perturbed_fcc(
        nx=nx, ny=ny, nz=nz, lattice_a=lattice_a, perturb_sigma=perturb_sigma, seed=seed
    )
    edges_cpu = build_radius_graph(pos_cpu, cutoff=cutoff)
    part_cpu = spatial_2x2_partition(pos_cpu)
    num_atoms = int(pos_cpu.size(0))
    num_edges = int(edges_cpu.size(0))
    avg_deg = float(num_edges / max(1, num_atoms))

    cross_edges = part_cpu[edges_cpu[:, 0]] != part_cpu[edges_cpu[:, 1]]
    seam_mask = torch.zeros(num_atoms, dtype=torch.bool)
    seam_mask[edges_cpu[cross_edges, 1]] = True

    # 2. Pre-train NNP on rank 0 and broadcast exact weights to all ranks
    model = RBFEdgeNNP(
        hidden_dim=hidden_dim,
        num_rbf=num_rbf,
        num_layers=num_layers,
        cutoff=cutoff,
    ).to(device)
    pretrain_stats = None
    if rank == 0:
        pretrain_stats = pretrain_nnp_on_lj(
            model, cutoff=cutoff, device=device, steps=pretrain_steps, seed=seed + 1
        )
    for p in model.parameters():
        dist.broadcast(p.data, src=0)
    for b in model.buffers():
        dist.broadcast(b.data, src=0)
    model.eval()

    # 3. Single-device exact reference (rank 0)
    if rank == 0:
        e_ref, f_ref = eval_single_device_nnp(
            model, pos_cpu.to(device), edges_cpu.to(device)
        )
        e_ref_t = torch.tensor([e_ref], dtype=torch.float64, device=device)
        f_ref_bcast = f_ref.to(device)
    else:
        e_ref_t = torch.zeros(1, dtype=torch.float64, device=device)
        f_ref_bcast = torch.zeros(num_atoms, 3, dtype=torch.float32, device=device)
    dist.broadcast(e_ref_t, src=0)
    dist.broadcast(f_ref_bcast, src=0)
    e_ref = float(e_ref_t.item())
    f_ref = f_ref_bcast.cpu()

    # 4. Distributed DGraph (W=4) with HaloExchange
    halo_exchanger = HaloExchange(comm)
    cp = build_comm_pattern_for_device(edges_cpu, part_cpu, rank, world_size, device)
    local_verts = compute_local_vertices(part_cpu, rank)
    pos_local = pos_cpu[local_verts].to(device)

    e_dgraph, f_dgraph_dev, captured_h_t = eval_distributed_nnp(
        model, pos_local, local_verts, num_atoms, cp, halo_exchanger
    )
    f_dgraph = f_dgraph_dev.cpu()
    metrics_exact = compute_nnp_metrics(e_ref, f_ref, e_ref, f_ref, seam_mask)
    metrics_dgraph = compute_nnp_metrics(e_dgraph, f_dgraph, e_ref, f_ref, seam_mask)

    assert metrics_dgraph["energy_err_mev_per_atom"] < 1e-4, (
        f"DGraph energy error too high: {metrics_dgraph['energy_err_mev_per_atom']}"
    )
    assert metrics_dgraph["force_rmse_mev_per_A"] < 1e-3, (
        f"DGraph force RMSE too high: {metrics_dgraph['force_rmse_mev_per_A']}"
    )
    assert metrics_dgraph["net_force_norm_eV_per_A"] < 1e-3, (
        f"DGraph net force too high: {metrics_dgraph['net_force_norm_eV_per_A']}"
    )

    # 5. Partition-drop baseline (zero cross-partition edges)
    intra_edges_cpu = edges_cpu[~cross_edges]
    cp_drop = build_comm_pattern_for_device(
        intra_edges_cpu, part_cpu, rank, world_size, device
    )
    assert cp_drop.num_halo_vertices == 0
    e_drop, f_drop_dev, _ = eval_distributed_nnp(
        model, pos_local, local_verts, num_atoms, cp_drop, halo_exchanger
    )
    f_drop = f_drop_dev.cpu()
    metrics_drop = compute_nnp_metrics(e_drop, f_drop, e_ref, f_ref, seam_mask)

    # 6. Neighbor-sampling baselines (rank 0 evaluates full sampled graphs)
    sample_results: dict = {}
    f_sample12_seed0: Optional[torch.Tensor] = None
    if rank == 0:
        pos_dev = pos_cpu.to(device)
        for k in sample_ks:
            per_seed = []
            for s in sample_seeds:
                sampled_edges = sample_k_incoming_edges(
                    edges_cpu, num_atoms, k=k, seed=1000 * k + s
                ).to(device)
                e_s, f_s = eval_single_device_nnp(model, pos_dev, sampled_edges)
                f_s_cpu = f_s.cpu()
                if k == 12 and s == sample_seeds[0]:
                    f_sample12_seed0 = f_s_cpu
                per_seed.append(
                    compute_nnp_metrics(e_s, f_s_cpu, e_ref, f_ref, seam_mask)
                )
            sample_results[f"neighbor_sample_k{k}"] = _aggregate_seed_metrics(per_seed)
            del sampled_edges

    # 7. Stale-halo baseline (PipeGCN style: 1-fs MD step dr ~ N(0, 0.03 A))
    rng_md = np.random.default_rng(seed + 999)
    delta_r = torch.tensor(
        rng_md.normal(0.0, md_step_sigma, size=pos_cpu.shape), dtype=torch.float32
    )
    pos_t1_cpu = pos_cpu + delta_r
    edges_t1_cpu = build_radius_graph(pos_t1_cpu, cutoff=cutoff)
    cross_t1 = part_cpu[edges_t1_cpu[:, 0]] != part_cpu[edges_t1_cpu[:, 1]]
    seam_mask_t1 = torch.zeros(num_atoms, dtype=torch.bool)
    seam_mask_t1[edges_t1_cpu[cross_t1, 1]] = True

    if rank == 0:
        e_ref_t1, f_ref_t1_dev = eval_single_device_nnp(
            model, pos_t1_cpu.to(device), edges_t1_cpu.to(device)
        )
        e_ref_t1_t = torch.tensor([e_ref_t1], dtype=torch.float64, device=device)
        f_ref_t1_bcast = f_ref_t1_dev
    else:
        e_ref_t1_t = torch.zeros(1, dtype=torch.float64, device=device)
        f_ref_t1_bcast = torch.zeros(num_atoms, 3, dtype=torch.float32, device=device)
    dist.broadcast(e_ref_t1_t, src=0)
    dist.broadcast(f_ref_t1_bcast, src=0)
    e_ref_t1 = float(e_ref_t1_t.item())
    f_ref_t1 = f_ref_t1_bcast.cpu()

    cp_t1 = build_comm_pattern_for_device(
        edges_t1_cpu, part_cpu, rank, world_size, device
    )
    # Deliver step-t detached boundary embeddings into t+1 halo slots (PipeGCN stale halo)
    stale_h_halos = [halo_exchanger(h_t, cp_t1).detach() for h_t in captured_h_t]
    pos_local_t1 = pos_t1_cpu[local_verts].to(device)
    e_stale, f_stale_dev, _ = eval_distributed_nnp(
        model,
        pos_local_t1,
        local_verts,
        num_atoms,
        cp_t1,
        halo_exchanger,
        stale_h_halos=stale_h_halos,
    )
    metrics_stale = compute_nnp_metrics(
        e_stale, f_stale_dev.cpu(), e_ref_t1, f_ref_t1, seam_mask_t1
    )

    payload: dict = {}
    if rank == 0:
        results_dir.mkdir(parents=True, exist_ok=True)
        # Save 2D central z-slab snapshot for Figure 3b
        z_mid = float(pos_cpu[:, 2].mean().item())
        slab_mask = (pos_cpu[:, 2] - z_mid).abs() <= lattice_a
        err_dgraph_vec = torch.linalg.norm(f_dgraph - f_ref, dim=-1) * 1000.0
        err_drop_vec = torch.linalg.norm(f_drop - f_ref, dim=-1) * 1000.0
        if f_sample12_seed0 is None:
            f_sample12_seed0 = f_ref
        err_s12_vec = torch.linalg.norm(f_sample12_seed0 - f_ref, dim=-1) * 1000.0

        npz_path = results_dir / "nnp_spatial_slice.npz"
        np.savez(
            npz_path,
            x=pos_cpu[slab_mask, 0].numpy(),
            y=pos_cpu[slab_mask, 1].numpy(),
            z=pos_cpu[slab_mask, 2].numpy(),
            rank_id=part_cpu[slab_mask].numpy(),
            is_seam=seam_mask[slab_mask].numpy(),
            err_dgraph=err_dgraph_vec[slab_mask].numpy(),
            err_drop=err_drop_vec[slab_mask].numpy(),
            err_sample12=err_s12_vec[slab_mask].numpy(),
        )
        print(
            f"[NNP] Saved spatial slice {npz_path} ({int(slab_mask.sum())} slab atoms)",
            flush=True,
        )

        payload = {
            "benchmark": "nnp_exactness",
            "device": device_str,
            "world_size": world_size,
            "config": {
                "nx": nx,
                "ny": ny,
                "nz": nz,
                "num_atoms": num_atoms,
                "num_directed_edges": num_edges,
                "avg_degree": avg_deg,
                "cross_partition_edges": int(cross_edges.sum().item()),
                "seam_atoms": int(seam_mask.sum().item()),
                "lattice_a": lattice_a,
                "perturb_sigma": perturb_sigma,
                "cutoff": cutoff,
                "hidden_dim": hidden_dim,
                "num_rbf": num_rbf,
                "num_layers": num_layers,
                "md_step_sigma": md_step_sigma,
                "seed": seed,
            },
            "pretrain": pretrain_stats,
            "metadata": common.collect_metadata(),
            "methods": {
                "exact_w1": metrics_exact,
                "dgraph_w4": metrics_dgraph,
                "partition_drop_w4": metrics_drop,
                **sample_results,
                "stale_halo_w4": metrics_stale,
            },
        }
        json_path = results_dir / "nnp_exactness.json"
        common.write_result(json_path, payload)

    dist.barrier()
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="3D NNP Energy & Autograd Forces Exactness Benchmark"
    )
    parser.add_argument("--nx", type=int, default=16)
    parser.add_argument("--ny", type=int, default=16)
    parser.add_argument("--nz", type=int, default=16)
    parser.add_argument("--lattice_a", type=float, default=3.61)
    parser.add_argument("--perturb_sigma", type=float, default=0.08)
    parser.add_argument("--cutoff", type=float, default=4.42)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--num_rbf", type=int, default=16)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--pretrain_steps", type=int, default=150)
    parser.add_argument("--md_step_sigma", type=float, default=0.03)
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
        choices=["cuda", "cpu"],
    )
    parser.add_argument("--results_dir", type=Path, default=_DEFAULT_RESULTS_DIR)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_nnp_experiment(
        nx=args.nx,
        ny=args.ny,
        nz=args.nz,
        lattice_a=args.lattice_a,
        perturb_sigma=args.perturb_sigma,
        cutoff=args.cutoff,
        hidden_dim=args.hidden_dim,
        num_rbf=args.num_rbf,
        num_layers=args.num_layers,
        pretrain_steps=args.pretrain_steps,
        md_step_sigma=args.md_step_sigma,
        device_str=args.device,
        results_dir=args.results_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
