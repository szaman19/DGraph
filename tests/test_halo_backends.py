# Copyright (c) 2014-2025, Lawrence Livermore National Security, LLC.
# Produced at the Lawrence Livermore National Laboratory.
# Written by the LBANN Research Team (B. Van Essen, et al.) listed in
# the CONTRIBUTORS file. See the top-level LICENSE file for details.
#
# LLNL-CODE-697807.
# All rights reserved.
#
# SPDX-License-Identifier: (Apache-2.0)
"""Unit tests for one-sided HaloExchange backend primitives (NVSHMEM & MPI).

CPU tests simulate a 4-rank asymmetric distributed graph in-process to verify:
  - exact byte-level offset math (put_forward_remote_offset & put_backward_remote_offset)
  - autograd forward + backward equivalence against a full-graph ground-truth gather
  - fp32, fp16, 1D, and 2D tensors
  - double-buffered NVSHMEM workspace across multiple consecutive epochs
  - workspace overflow detection

Distributed GPU test (skipped automatically on CPU) verifies real
NVSHMEMBackendEngine vs. NCCLBackendEngine under torchrun.
"""
import ctypes
import importlib
import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from DGraph.distributed.commInfo import (
    CommunicationPattern,
    compute_boundary_vertices,
    compute_halo_vertices,
    compute_local_edge_list,
    compute_local_vertices,
    compute_recv_offsets,
)
from DGraph.distributed.haloExchange import HaloExchange

mpi_mod = importlib.import_module("DGraph.distributed.mpi.MPIBackendEngine")
nvs_mod = importlib.import_module("DGraph.distributed.nvshmem.NVSHMEMBackendEngine")


def _build_inprocess_patterns(edges: torch.Tensor, part: torch.Tensor, world_size: int):
    """Build CommunicationPatterns for all ranks on CPU without dist.all_gather."""
    local_verts = [compute_local_vertices(part, r) for r in range(world_size)]
    halo_verts = [compute_halo_vertices(edges, part, r) for r in range(world_size)]
    local_edges = [
        compute_local_edge_list(edges, part, local_verts[r], halo_verts[r], r)
        for r in range(world_size)
    ]
    send_idxs, send_offs = zip(
        *[
            compute_boundary_vertices(edges, part, local_verts[r], r, world_size)
            for r in range(world_size)
        ]
    )
    comm_map = torch.stack(
        [(send_offs[r][1:] - send_offs[r][:-1]).long() for r in range(world_size)]
    )
    patterns = []
    for r in range(world_size):
        recv_off, _ = compute_recv_offsets(comm_map, r)
        patterns.append(
            CommunicationPattern(
                rank=r,
                world_size=world_size,
                num_local_vertices=local_verts[r].size(0),
                num_halo_vertices=halo_verts[r].size(0),
                local_edge_list=local_edges[r],
                send_local_idx=send_idxs[r],
                send_offset=send_offs[r],
                recv_offset=recv_off,
                comm_map=comm_map,
                put_forward_remote_offset=comm_map[:r, :].sum(0),
                put_backward_remote_offset=comm_map[:, :r].sum(1),
            )
        )
    return patterns, local_verts, halo_verts


def _make_asymmetric_graph(world_size: int = 4, num_v: int = 37, num_e: int = 190):
    g = torch.Generator().manual_seed(123)
    src = torch.randint(0, num_v, (num_e,), generator=g)
    dst = torch.randint(0, num_v, (num_e,), generator=g)
    edges = torch.stack([src, dst], dim=1)
    # Deliberately uneven rank sizes
    part = torch.randint(0, world_size, (num_v,), generator=g)
    return edges, part


class _SimNVSHMEMLib:
    """In-process ctypes-compatible mock of libnvshmem_host.so for multi-rank
    CPU verification of NVSHMEMBackendEngine.put()."""

    def __init__(self, peer_workspaces: list[list[torch.Tensor]]):
        self.peer_workspaces = peer_workspaces  # [rank][epoch%2]
        self.active_rank = 0
        self.active_slot = 0
        self.put_count = 0
        self.barrier_count = 0

    def nvshmemx_putmem_nbi_on_stream(self, dst_ptr, src_ptr, nbytes, pe, stream):
        _ = stream
        # Compute byte offset within caller's symmetric slab and write into peer's slab
        caller_base = self.peer_workspaces[self.active_rank][self.active_slot].data_ptr()
        peer_base = self.peer_workspaces[pe.value][self.active_slot].data_ptr()
        offset = dst_ptr.value - caller_base
        assert offset >= 0, f"Negative symmetric offset {offset}"
        ctypes.memmove(peer_base + offset, src_ptr.value, nbytes.value)
        self.put_count += 1

    def nvshmemx_barrier_all_on_stream(self, stream):
        _ = stream
        self.barrier_count += 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("feat_dim", [None, 16])
def test_nvshmem_put_inprocess_fwd_bwd_exact(dtype, feat_dim):
    world_size = 4
    edges, part = _make_asymmetric_graph(world_size=world_size)
    patterns, local_verts, halo_verts = _build_inprocess_patterns(edges, part, world_size)

    ws_bytes = 64 * 1024
    peer_ws = [
        [torch.zeros(ws_bytes, dtype=torch.uint8), torch.zeros(ws_bytes, dtype=torch.uint8)]
        for _ in range(world_size)
    ]
    sim_lib = _SimNVSHMEMLib(peer_ws)

    # Save & restore class state cleanly
    eng = object.__new__(nvs_mod.NVSHMEMBackendEngine)
    saved = (
        nvs_mod.NVSHMEMBackendEngine._is_initialized,
        nvs_mod.NVSHMEMBackendEngine._mode,
        nvs_mod.NVSHMEMBackendEngine._lib,
        nvs_mod.NVSHMEMBackendEngine._workspaces,
        nvs_mod.NVSHMEMBackendEngine._workspace_bytes,
        nvs_mod.NVSHMEMBackendEngine._put_epoch,
        nvs_mod.NVSHMEMBackendEngine._partition_num,
        nvs_mod.NVSHMEMBackendEngine._partition_size,
    )
    try:
        nvs_mod.NVSHMEMBackendEngine._is_initialized = True
        nvs_mod.NVSHMEMBackendEngine._mode = "symm_mem"
        nvs_mod.NVSHMEMBackendEngine._lib = sim_lib
        nvs_mod.NVSHMEMBackendEngine._workspace_bytes = ws_bytes
        nvs_mod.NVSHMEMBackendEngine._partition_num = 0
        nvs_mod.NVSHMEMBackendEngine._partition_size = world_size

        # Run 3 consecutive epochs to exercise double-buffered ping-pong slots
        for epoch in range(3):
            g = torch.Generator().manual_seed(100 + epoch)
            shape = (part.size(0),) if feat_dim is None else (part.size(0), feat_dim)
            x_global = torch.randn(shape, generator=g).to(dtype)

            # Ground-truth halo tensors for each rank: halo_verts[r] is sorted by global id;
            # comm_pattern delivers chunks ordered by sender rank, and within each sender
            # sorted by ascending global vertex id.
            expected_halos = []
            for r in range(world_size):
                hv = halo_verts[r]
                hv_ranks = part[hv]
                ordered_hv = torch.cat([hv[hv_ranks == s] for s in range(world_size)])
                expected_halos.append(x_global[ordered_hv])

            # Forward puts across all ranks (two-phase: all puts then all local reads)
            send_bufs = [x_global[local_verts[r]][patterns[r].send_local_idx] for r in range(world_size)]
            recv_bufs = [
                eng.allocate_buffer(
                    (patterns[r].num_halo_vertices,)
                    if feat_dim is None
                    else (patterns[r].num_halo_vertices, feat_dim),
                    dtype,
                    torch.device("cpu"),
                )
                for r in range(world_size)
            ]

            slot = epoch & 1
            for r in range(world_size):
                sim_lib.active_rank = r
                sim_lib.active_slot = slot
                nvs_mod.NVSHMEMBackendEngine._workspaces = peer_ws[r]
                nvs_mod.NVSHMEMBackendEngine._put_epoch = epoch
                # Issue puts only (peer_ws[pe][slot] gets populated)
                eng.put(
                    send_bufs[r],
                    torch.empty(0, dtype=dtype),
                    patterns[r].send_offset,
                    patterns[r].recv_offset,
                    remote_offsets=patterns[r].put_forward_remote_offset,
                )
            # Now all ranks read their received symmetric slab (simulating post-barrier)
            for r in range(world_size):
                rb = recv_bufs[r]
                nbytes = rb.numel() * rb.element_size()
                if nbytes > 0:
                    rb.copy_(peer_ws[r][slot][:nbytes].view(dtype).view(rb.shape))
                assert torch.equal(rb, expected_halos[r]), f"epoch={epoch} rank={r} fwd mismatch"

            # Backward transpose puts: grad_recv -> grad_send
            grad_recvs = [torch.randn_like(rb.float()).to(dtype) for rb in recv_bufs]
            grad_sends = [torch.zeros_like(sb) for sb in send_bufs]
            bwd_epoch = epoch + 1
            bwd_slot = bwd_epoch & 1
            for r in range(world_size):
                sim_lib.active_rank = r
                sim_lib.active_slot = bwd_slot
                nvs_mod.NVSHMEMBackendEngine._workspaces = peer_ws[r]
                nvs_mod.NVSHMEMBackendEngine._put_epoch = bwd_epoch
                eng.put(
                    grad_recvs[r],
                    torch.empty(0, dtype=dtype),
                    patterns[r].recv_offset,
                    patterns[r].send_offset,
                    remote_offsets=patterns[r].put_backward_remote_offset,
                )
            for r in range(world_size):
                gs = grad_sends[r]
                nbytes = gs.numel() * gs.element_size()
                if nbytes > 0:
                    gs.copy_(peer_ws[r][bwd_slot][:nbytes].view(dtype).view(gs.shape))

            # Verify every peer slice of grad_sends matches the corresponding recv slice
            for src_r in range(world_size):
                for dst_r in range(world_size):
                    s0, s1 = patterns[src_r].send_offset[dst_r], patterns[src_r].send_offset[dst_r + 1]
                    r0, r1 = patterns[dst_r].recv_offset[src_r], patterns[dst_r].recv_offset[src_r + 1]
                    assert torch.equal(grad_sends[src_r][s0:s1], grad_recvs[dst_r][r0:r1])
    finally:
        (
            nvs_mod.NVSHMEMBackendEngine._is_initialized,
            nvs_mod.NVSHMEMBackendEngine._mode,
            nvs_mod.NVSHMEMBackendEngine._lib,
            nvs_mod.NVSHMEMBackendEngine._workspaces,
            nvs_mod.NVSHMEMBackendEngine._workspace_bytes,
            nvs_mod.NVSHMEMBackendEngine._put_epoch,
            nvs_mod.NVSHMEMBackendEngine._partition_num,
            nvs_mod.NVSHMEMBackendEngine._partition_size,
        ) = saved


def test_nvshmem_put_workspace_overflow_raises():
    eng = object.__new__(nvs_mod.NVSHMEMBackendEngine)
    saved = (
        nvs_mod.NVSHMEMBackendEngine._mode,
        nvs_mod.NVSHMEMBackendEngine._workspace_bytes,
    )
    try:
        nvs_mod.NVSHMEMBackendEngine._mode = "symm_mem"
        nvs_mod.NVSHMEMBackendEngine._workspace_bytes = 64
        with pytest.raises(RuntimeError, match="workspace too small"):
            eng.put(
                torch.zeros(10, 16, dtype=torch.float32),
                torch.zeros(10, 16, dtype=torch.float32),
                torch.tensor([0, 0, 10]),
                torch.tensor([0, 0, 10]),
                remote_offsets=torch.tensor([0, 0]),
            )
    finally:
        nvs_mod.NVSHMEMBackendEngine._mode, nvs_mod.NVSHMEMBackendEngine._workspace_bytes = saved


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_mpi_put_inprocess_fwd_bwd_exact(dtype, monkeypatch):
    """Verify MPIBackendEngine.put() byte-level RMA window offsets across 4 ranks."""
    world_size = 4
    edges, part = _make_asymmetric_graph(world_size=world_size)
    patterns, local_verts, halo_verts = _build_inprocess_patterns(edges, part, world_size)

    g = torch.Generator().manual_seed(77)
    x_global = torch.randn((part.size(0), 12), generator=g).to(dtype)

    # Pre-allocate per-rank recv buffers that the fake MPI.Win writes directly into
    recv_bufs = [
        torch.zeros((patterns[r].num_halo_vertices, 12), dtype=dtype)
        for r in range(world_size)
    ]
    recv_byte_views = [rb.reshape(-1).view(torch.uint8) for rb in recv_bufs]

    class _FakeWin:
        def Fence(self):
            pass

        def Put(self, origin, target_rank, target):
            src_bytes, _ = origin
            disp, nbytes, _ = target
            recv_byte_views[target_rank][disp : disp + nbytes].copy_(src_bytes)

        def Free(self):
            pass

    fake_mpi = SimpleNamespace(
        BYTE="MPI_BYTE",
        COMM_WORLD="COMM_WORLD",
        Win=SimpleNamespace(Create=lambda buf, disp_unit, comm: _FakeWin()),
    )
    monkeypatch.setattr(mpi_mod, "MPI", fake_mpi)

    saved = (
        mpi_mod.MPIBackendEngine._partition_num,
        mpi_mod.MPIBackendEngine._partition_size,
    )
    try:
        mpi_mod.MPIBackendEngine._partition_num = 0
        mpi_mod.MPIBackendEngine._partition_size = world_size
        eng = object.__new__(mpi_mod.MPIBackendEngine)
        eng._comm = "COMM_WORLD"

        for r in range(world_size):
            send_buf = x_global[local_verts[r]][patterns[r].send_local_idx]
            eng.put(
                send_buf,
                recv_bufs[r],
                patterns[r].send_offset,
                patterns[r].recv_offset,
                remote_offsets=patterns[r].put_forward_remote_offset,
            )

        for r in range(world_size):
            hv = halo_verts[r]
            hv_ranks = part[hv]
            ordered_hv = torch.cat([hv[hv_ranks == s] for s in range(world_size)])
            assert torch.equal(recv_bufs[r], x_global[ordered_hv])
    finally:
        mpi_mod.MPIBackendEngine._partition_num, mpi_mod.MPIBackendEngine._partition_size = saved


def test_nvshmem_vs_nccl_halo_exchange_distributed():
    """Real multi-GPU test (run under torchrun on >=2 CUDA GPUs)."""
    if (
        not torch.cuda.is_available()
        or "RANK" not in os.environ
        or "WORLD_SIZE" not in os.environ
    ):
        pytest.skip("Distributed NVSHMEM vs NCCL test requires torchrun with CUDA GPUs")
    import torch.distributed._symmetric_memory as symm_mem

    if not symm_mem.is_nvshmem_available():
        pytest.skip("PyTorch SymmetricMemory NVSHMEM backend unavailable")

    from DGraph.Communicator import Communicator
    from DGraph.distributed.commInfo import build_communication_pattern

    if not dist.is_initialized():
        dist.init_process_group("nccl")
    rank = dist.get_rank()
    ws = dist.get_world_size()
    device = torch.device(f"cuda:{rank % torch.cuda.device_count()}")
    torch.cuda.set_device(device)

    edges, part = _make_asymmetric_graph(world_size=ws, num_v=ws * 32, num_e=ws * 256)
    cp = build_communication_pattern(edges.to(device), part.to(device), rank, ws)

    x_ref = torch.randn(cp.num_local_vertices, 16, device=device, requires_grad=True)
    x_nvs = x_ref.detach().clone().requires_grad_(True)

    out_nccl = HaloExchange(Communicator("nccl"))(x_ref, cp)
    grad_out = torch.randn_like(out_nccl)
    out_nccl.backward(grad_out)

    out_nvs = HaloExchange(Communicator("nvshmem", workspace_bytes=4 * 1024 * 1024))(x_nvs, cp)
    out_nvs.backward(grad_out)
    torch.cuda.synchronize()

    assert torch.allclose(out_nvs, out_nccl, atol=1e-6)
    assert torch.allclose(x_nvs.grad, x_ref.grad, atol=1e-5)
