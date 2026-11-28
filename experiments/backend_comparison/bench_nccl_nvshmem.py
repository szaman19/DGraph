#!/usr/bin/env python3
"""NCCL vs NVSHMEM backend comparison benchmarks for DGraph.

Supports two benchmark modes:
  1. ``--bench pingpong``: 2-rank intra-node or inter-node ping-pong across
     21 exact powers of 2 from 64 B to 64 MiB.
  2. ``--bench halo``: HaloExchange (fwd, bwd, fwd+bwd) and end-to-end
     SpMM-GCN layer wrapped in ``DGraphMessagePassing`` on an Erdős–Rényi
     graph (N=1,000,000, E=20,000,000, seed=42) across F in [32, 128, 512].
"""

import argparse
import ctypes
import json
import os
import re
import socket
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

from DGraph.Communicator import Communicator
from DGraph.distributed.commInfo import build_communication_pattern
from DGraph.distributed.haloExchange import DGraphMessagePassing, HaloExchange
from DGraph.distributed.nvshmem.NVSHMEMBackendEngine import _load_nvshmem_host_lib


# ---------------------------------------------------------------------------
# SpMM-GCN layer matching experiments/OGB/GCN.py
# ---------------------------------------------------------------------------


class PrecomputedTransposeSpMM(torch.autograd.Function):
    """SpMM with precomputed CSR transpose (identical to experiments/OGB/GCN.py)."""

    @staticmethod
    def forward(ctx, adj_csr, adj_t_csr, x):
        ctx.adj_t_csr = adj_t_csr
        return torch.sparse.mm(adj_csr, x)

    @staticmethod
    def backward(ctx, grad_out):
        grad_x = torch.sparse.mm(ctx.adj_t_csr, grad_out.contiguous())
        return None, None, grad_x


def create_sparse_adj(
    edge_index: torch.Tensor,
    num_local_nodes: int,
    num_halo_nodes: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
):
    """Build ``(adj_csr, adj_t_csr)`` matching experiments/OGB/GCN.py."""
    num_aug = num_local_nodes + num_halo_nodes

    def _build_csr_pair(build_dev: torch.device):
        rows = edge_index[:, 1].to(build_dev)
        cols = edge_index[:, 0].to(build_dev)
        vals = torch.ones(edge_index.size(0), dtype=dtype, device=build_dev)

        coo = torch.sparse_coo_tensor(
            torch.stack([rows, cols]),
            vals,
            size=(num_local_nodes, num_aug),
            device=build_dev,
        ).coalesce()
        adj_csr = coo.to_sparse_csr()
        del coo

        coo_t = torch.sparse_coo_tensor(
            torch.stack([cols, rows]),
            vals,
            size=(num_aug, num_local_nodes),
            device=build_dev,
        ).coalesce()
        adj_t_csr = coo_t.to_sparse_csr()
        del coo_t, rows, cols, vals
        return adj_csr, adj_t_csr

    try:
        adj_csr, adj_t_csr = _build_csr_pair(device)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        adj_csr, adj_t_csr = _build_csr_pair(torch.device("cpu"))
        adj_csr = adj_csr.to(device)
        adj_t_csr = adj_t_csr.to(device)
    torch.cuda.empty_cache()
    return adj_csr, adj_t_csr


class SpMMGCNLayer(nn.Module):
    """SpMM-GCN layer matching experiments/OGB/GCN.py for DGraphMessagePassing."""

    def __init__(self, in_channels: int, out_channels: int, num_local: int):
        super().__init__()
        self.num_local = num_local
        self.linear = nn.Linear(in_channels, out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x_aug, adj_sparse, edge_features=None):
        _ = edge_features
        adj_csr, adj_t_csr = adj_sparse
        h = PrecomputedTransposeSpMM.apply(adj_csr, adj_t_csr, x_aug)
        return self.act(self.linear(h[: self.num_local]))


# ---------------------------------------------------------------------------
# Distributed & transport helpers
# ---------------------------------------------------------------------------


def setup_distributed() -> tuple[int, int, int, torch.device]:
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", device_id=device)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    return rank, world_size, local_rank, device


def gather_hostnames(world_size: int) -> list[str]:
    hosts: list[str | None] = [None] * world_size
    dist.all_gather_object(hosts, socket.gethostname())
    return [str(h) for h in hosts]


def _query_gpu_fabric_info(local_rank: int) -> dict[str, str]:
    info = {
        "cluster_uuid": "",
        "clique_id": "",
        "imex_present": str(os.path.exists("/dev/nvidia-caps-imex-channels")),
    }
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-q", "-i", str(local_rank)],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
        m_uuid = re.search(r"ClusterUUID\s*:\s*(\S+)", out)
        m_clique = re.search(r"CliqueId\s*:\s*(\S+)", out)
        if m_uuid:
            info["cluster_uuid"] = m_uuid.group(1)
        if m_clique:
            info["clique_id"] = m_clique.group(1)
    except Exception:
        pass
    return info


def detect_transport(mode: str, backend: str, local_rank: int, world_size: int) -> str:
    if mode == "intra":
        return "NVLink"
    local_info = _query_gpu_fabric_info(local_rank)
    all_info: list[dict[str, str] | None] = [None] * world_size
    dist.all_gather_object(all_info, local_info)
    c0 = all_info[0] or {}
    c1 = all_info[1] or {}
    uuid0 = c0.get("cluster_uuid", "")
    uuid1 = c1.get("cluster_uuid", "")
    clique0 = c0.get("clique_id", "")
    clique1 = c1.get("clique_id", "")
    imex_ok = c0.get("imex_present") == "True" and c1.get("imex_present") == "True"
    valid_uuid = bool(uuid0) and uuid0 != "00000000-0000-0000-0000-000000000000"
    same_clique = valid_uuid and uuid0 == uuid1 and bool(clique0) and clique0 == clique1
    if backend == "nccl":
        mnnvl_enabled = os.environ.get("NCCL_MNNVL_ENABLE", "2") != "0"
    else:
        mnnvl_enabled = os.environ.get("NVSHMEM_DISABLE_MNNVL", "0") != "1"
    if imex_ok and same_clique and mnnvl_enabled:
        return "NVL72 MNNVL"
    return "400G IB"


def write_json(path: str, payload: dict) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"[saved] {out_path} ({out_path.stat().st_size} bytes)", flush=True)


# ---------------------------------------------------------------------------
# Benchmark 1: Ping-pong (NCCL and NVSHMEM)
# ---------------------------------------------------------------------------


def run_pingpong_nccl(
    rank: int,
    device: torch.device,
    sizes: list[int],
    warmup: int,
    trials: int,
) -> list[dict]:
    # Correctness check on 4096 B
    chk = torch.full((4096,), 0x5A if rank == 0 else 0, dtype=torch.uint8, device=device)
    chk_out = torch.zeros_like(chk)
    if rank == 0:
        dist.send(chk, dst=1)
        dist.recv(chk_out, src=1)
        torch.cuda.synchronize(device)
        assert torch.equal(chk_out, chk), "NCCL ping-pong correctness check failed"
    else:
        dist.recv(chk_out, src=0)
        dist.send(chk_out, dst=0)
        torch.cuda.synchronize(device)
    dist.barrier()

    measurements = []
    for nbytes in sizes:
        tensor = torch.zeros((nbytes,), dtype=torch.uint8, device=device)

        for _ in range(warmup):
            if rank == 0:
                dist.send(tensor, dst=1)
                dist.recv(tensor, src=1)
            else:
                dist.recv(tensor, src=0)
                dist.send(tensor, dst=0)
        torch.cuda.synchronize(device)
        dist.barrier()

        times_us: list[float] = []
        for _ in range(trials):
            dist.barrier()
            start_evt = torch.cuda.Event(enable_timing=True)
            end_evt = torch.cuda.Event(enable_timing=True)
            if rank == 0:
                start_evt.record()
                dist.send(tensor, dst=1)
                dist.recv(tensor, src=1)
                end_evt.record()
                torch.cuda.synchronize(device)
                times_us.append(start_evt.elapsed_time(end_evt) * 1000.0 / 2.0)
            else:
                dist.recv(tensor, src=0)
                dist.send(tensor, dst=0)
                torch.cuda.synchronize(device)

        if rank == 0:
            arr = np.asarray(times_us, dtype=np.float64)
            med = float(np.median(arr))
            bw = float((nbytes / 1e9) / (med * 1e-6))
            measurements.append(
                {
                    "message_bytes": int(nbytes),
                    "one_way_median_us": med,
                    "one_way_p25_us": float(np.percentile(arr, 25)),
                    "one_way_p75_us": float(np.percentile(arr, 75)),
                    "one_way_mean_us": float(np.mean(arr)),
                    "bw_gbps": bw,
                }
            )
            print(
                f"[pingpong/nccl] {nbytes:>10d} B | med={med:9.3f} us | bw={bw:7.2f} GB/s",
                flush=True,
            )
        dist.barrier()

    return measurements


def run_pingpong_nvshmem(
    rank: int,
    device: torch.device,
    sizes: list[int],
    warmup: int,
    trials: int,
) -> list[dict]:
    import torch.distributed._symmetric_memory as symm_mem

    max_bytes = max(sizes)
    os.environ.setdefault("NVSHMEM_SYMMETRIC_SIZE", "2G")
    symm_mem.set_backend("NVSHMEM")

    send_sym = symm_mem.empty((max_bytes,), dtype=torch.uint8, device=device)
    recv_sym = symm_mem.empty((max_bytes,), dtype=torch.uint8, device=device)
    _hdl_send = symm_mem.rendezvous(send_sym, group=dist.group.WORLD)
    _hdl_recv = symm_mem.rendezvous(recv_sym, group=dist.group.WORLD)
    lib = _load_nvshmem_host_lib()

    send_ptr = send_sym.data_ptr()
    recv_ptr = recv_sym.data_ptr()
    stream = torch.cuda.current_stream(device).cuda_stream

    # Verify correctness of one-sided NVSHMEM ping-pong transfer before timing
    for test_bytes in (4096, 1024 * 1024):
        send_sym[:test_bytes].fill_(0x5A if rank == 0 else 0)
        recv_sym[:test_bytes].zero_()
        torch.cuda.synchronize(device)
        lib.nvshmem_barrier_all()

        if rank == 0:
            lib.nvshmemx_putmem_nbi_on_stream(
                ctypes.c_void_p(recv_ptr),
                ctypes.c_void_p(send_ptr),
                ctypes.c_size_t(test_bytes),
                ctypes.c_int(1),
                ctypes.c_void_p(stream),
            )
            lib.nvshmemx_barrier_all_on_stream(ctypes.c_void_p(stream))
            lib.nvshmemx_barrier_all_on_stream(ctypes.c_void_p(stream))
            torch.cuda.synchronize(device)
            assert torch.equal(
                recv_sym[:test_bytes], send_sym[:test_bytes]
            ), f"NVSHMEM ping-pong correctness check failed for {test_bytes} B"
        else:
            lib.nvshmemx_barrier_all_on_stream(ctypes.c_void_p(stream))
            lib.nvshmemx_putmem_nbi_on_stream(
                ctypes.c_void_p(recv_ptr),
                ctypes.c_void_p(recv_ptr),
                ctypes.c_size_t(test_bytes),
                ctypes.c_int(0),
                ctypes.c_void_p(stream),
            )
            lib.nvshmemx_barrier_all_on_stream(ctypes.c_void_p(stream))
            torch.cuda.synchronize(device)
    if rank == 0:
        print("[pingpong/nvshmem] Correctness check PASS (4 KiB & 1 MiB)", flush=True)

    measurements = []
    for nbytes in sizes:
        for _ in range(warmup):
            if rank == 0:
                lib.nvshmemx_putmem_nbi_on_stream(
                    ctypes.c_void_p(recv_ptr),
                    ctypes.c_void_p(send_ptr),
                    ctypes.c_size_t(nbytes),
                    ctypes.c_int(1),
                    ctypes.c_void_p(stream),
                )
                lib.nvshmemx_barrier_all_on_stream(ctypes.c_void_p(stream))
                lib.nvshmemx_barrier_all_on_stream(ctypes.c_void_p(stream))
            else:
                lib.nvshmemx_barrier_all_on_stream(ctypes.c_void_p(stream))
                lib.nvshmemx_putmem_nbi_on_stream(
                    ctypes.c_void_p(recv_ptr),
                    ctypes.c_void_p(recv_ptr),
                    ctypes.c_size_t(nbytes),
                    ctypes.c_int(0),
                    ctypes.c_void_p(stream),
                )
                lib.nvshmemx_barrier_all_on_stream(ctypes.c_void_p(stream))
        torch.cuda.synchronize(device)
        lib.nvshmem_barrier_all()

        times_us: list[float] = []
        for _ in range(trials):
            torch.cuda.synchronize(device)
            lib.nvshmem_barrier_all()
            start_evt = torch.cuda.Event(enable_timing=True)
            end_evt = torch.cuda.Event(enable_timing=True)
            if rank == 0:
                start_evt.record()
                lib.nvshmemx_putmem_nbi_on_stream(
                    ctypes.c_void_p(recv_ptr),
                    ctypes.c_void_p(send_ptr),
                    ctypes.c_size_t(nbytes),
                    ctypes.c_int(1),
                    ctypes.c_void_p(stream),
                )
                lib.nvshmemx_barrier_all_on_stream(ctypes.c_void_p(stream))
                lib.nvshmemx_barrier_all_on_stream(ctypes.c_void_p(stream))
                end_evt.record()
                torch.cuda.synchronize(device)
                times_us.append(start_evt.elapsed_time(end_evt) * 1000.0 / 2.0)
            else:
                lib.nvshmemx_barrier_all_on_stream(ctypes.c_void_p(stream))
                lib.nvshmemx_putmem_nbi_on_stream(
                    ctypes.c_void_p(recv_ptr),
                    ctypes.c_void_p(recv_ptr),
                    ctypes.c_size_t(nbytes),
                    ctypes.c_int(0),
                    ctypes.c_void_p(stream),
                )
                lib.nvshmemx_barrier_all_on_stream(ctypes.c_void_p(stream))
                torch.cuda.synchronize(device)

        if rank == 0:
            arr = np.asarray(times_us, dtype=np.float64)
            med = float(np.median(arr))
            bw = float((nbytes / 1e9) / (med * 1e-6))
            measurements.append(
                {
                    "message_bytes": int(nbytes),
                    "one_way_median_us": med,
                    "one_way_p25_us": float(np.percentile(arr, 25)),
                    "one_way_p75_us": float(np.percentile(arr, 75)),
                    "one_way_mean_us": float(np.mean(arr)),
                    "bw_gbps": bw,
                }
            )
            print(
                f"[pingpong/nvshmem] {nbytes:>10d} B | med={med:9.3f} us | bw={bw:7.2f} GB/s",
                flush=True,
            )
        lib.nvshmem_barrier_all()

    return measurements


def run_pingpong(args, rank: int, world_size: int, local_rank: int, device: torch.device):
    if world_size != 2:
        raise ValueError(f"pingpong requires world_size=2, got {world_size}")

    hosts = gather_hostnames(world_size)
    if args.mode == "intra" and hosts[0] != hosts[1]:
        raise RuntimeError(f"--mode intra requires same node, got hosts={hosts}")
    if args.mode == "inter" and hosts[0] == hosts[1]:
        raise RuntimeError(f"--mode inter requires distinct nodes, got hosts={hosts}")

    transport = detect_transport(args.mode, args.backend, local_rank, world_size)
    sizes = [2**k for k in range(6, 27)]  # 64 B to 64 MiB (21 powers of 2)

    if rank == 0:
        print(
            f"[pingpong] backend={args.backend} mode={args.mode} "
            f"transport={transport} nodes={sorted(set(hosts))}",
            flush=True,
        )

    if args.backend == "nccl":
        measurements = run_pingpong_nccl(rank, device, sizes, args.warmup, args.trials)
    else:
        measurements = run_pingpong_nvshmem(rank, device, sizes, args.warmup, args.trials)

    if rank == 0:
        payload = {
            "backend": args.backend,
            "mode": args.mode,
            "transport": transport,
            "nodes": sorted(set(hosts)),
            "measurements": measurements,
        }
        write_json(args.output, payload)


# ---------------------------------------------------------------------------
# Benchmark 2: HaloExchange & End-to-End SpMM-GCN Layer Scaling
# ---------------------------------------------------------------------------


def _reduce_max_ms(val_ms: float, device: torch.device) -> float:
    t = torch.tensor([val_ms], dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def run_halo(args, rank: int, world_size: int, local_rank: int, device: torch.device):
    _ = local_rank
    hosts = gather_hostnames(world_size)
    num_nodes = len(set(hosts))
    N = args.num_vertices
    E = args.num_edges
    feature_dims = [int(x) for x in args.feature_dims.split(",")]

    if rank == 0:
        print(
            f"[halo] backend={args.backend} W={world_size} nodes={num_nodes} "
            f"N={N} E={E} F={feature_dims} warmup={args.warmup} trials={args.trials}",
            flush=True,
        )

    # Deterministic Erdős–Rényi graph matching spec
    g = torch.Generator().manual_seed(args.seed)
    src = torch.randint(0, N, (E,), generator=g)
    dst = torch.randint(0, N, (E,), generator=g)
    edges = torch.stack([src, dst], dim=1)
    part = torch.arange(N) % world_size
    del src, dst

    cp = build_communication_pattern(edges, part, rank, world_size)
    del edges, part

    # Build precomputed CSR adjacency pair on GPU and keep offset metadata on CPU
    # so neither NCCL nor NVSHMEM triggers GPU->CPU syncs inside put().
    adj_csr, adj_t_csr = create_sparse_adj(
        cp.local_edge_list,
        cp.num_local_vertices,
        cp.num_halo_vertices,
        device=device,
        dtype=torch.float32,
    )
    cp.local_edge_list = (adj_csr, adj_t_csr)
    cp.send_local_idx = cp.send_local_idx.to(device)
    cp.send_offset = cp.send_offset.cpu()
    cp.recv_offset = cp.recv_offset.cpu()
    cp.put_forward_remote_offset = cp.put_forward_remote_offset.cpu()
    cp.put_backward_remote_offset = cp.put_backward_remote_offset.cpu()

    # Compute exact workspace requirement for max feature dim
    max_F = max(feature_dims)
    local_send_rows = int(cp.send_offset[-1].item())
    local_recv_rows = int(cp.recv_offset[-1].item())
    stats_t = torch.tensor(
        [local_send_rows, local_recv_rows], dtype=torch.float64, device=device
    )
    dist.all_reduce(stats_t, op=dist.ReduceOp.SUM)
    avg_send_rows = float(stats_t[0].item()) / world_size
    avg_recv_rows = float(stats_t[1].item()) / world_size

    max_rows_t = torch.tensor(
        [max(local_send_rows, local_recv_rows)], dtype=torch.int64, device=device
    )
    dist.all_reduce(max_rows_t, op=dist.ReduceOp.MAX)
    req_bytes = int(max_rows_t.item()) * max_F * 4

    if args.backend == "nvshmem":
        ws_bytes = max(args.workspace_mb * 1024 * 1024, req_bytes + 16 * 1024 * 1024)
        comm = Communicator("nvshmem", workspace_bytes=ws_bytes)
        if rank == 0:
            print(
                f"[halo/nvshmem] workspace={ws_bytes / (1024**2):.1f} MiB "
                f"(max single-transfer={req_bytes / (1024**2):.1f} MiB)",
                flush=True,
            )
    else:
        comm = Communicator("nccl")

    exchanger = HaloExchange(comm)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed(args.seed + rank)

    results = []
    for F in feature_dims:
        send_mb = avg_send_rows * F * 4.0 / (1024.0**2)
        recv_mb = avg_recv_rows * F * 4.0 / (1024.0**2)

        # (a) HaloExchange forward + backward
        x = torch.randn(
            cp.num_local_vertices,
            F,
            dtype=torch.float32,
            device=device,
            requires_grad=True,
        )
        grad_halo = torch.randn(
            cp.num_halo_vertices, F, dtype=torch.float32, device=device
        )

        for _ in range(args.warmup):
            x.grad = None
            h = exchanger(x, cp)
            h.backward(grad_halo)
        torch.cuda.synchronize(device)
        dist.barrier()

        fwd_list: list[float] = []
        bwd_list: list[float] = []
        fb_list: list[float] = []
        for _ in range(args.trials):
            x.grad = None
            torch.cuda.synchronize(device)
            dist.barrier()
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev2 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            h = exchanger(x, cp)
            ev1.record()
            h.backward(grad_halo)
            ev2.record()
            torch.cuda.synchronize(device)
            dist.barrier()
            fwd_list.append(_reduce_max_ms(ev0.elapsed_time(ev1), device))
            bwd_list.append(_reduce_max_ms(ev1.elapsed_time(ev2), device))
            fb_list.append(_reduce_max_ms(ev0.elapsed_time(ev2), device))

        del x, grad_halo, h
        torch.cuda.empty_cache()

        # (b) End-to-end SpMM-GCN layer wrapped in DGraphMessagePassing
        gcn = SpMMGCNLayer(F, F, cp.num_local_vertices).to(device)
        mp_layer = DGraphMessagePassing(exchanger, gcn)
        x_layer = torch.randn(
            cp.num_local_vertices,
            F,
            dtype=torch.float32,
            device=device,
            requires_grad=True,
        )
        grad_out = torch.randn(
            cp.num_local_vertices, F, dtype=torch.float32, device=device
        )

        for _ in range(args.warmup):
            x_layer.grad = None
            gcn.zero_grad(set_to_none=True)
            out = mp_layer(x_layer, cp)
            out.backward(grad_out)
        torch.cuda.synchronize(device)
        dist.barrier()

        layer_list: list[float] = []
        for _ in range(args.trials):
            x_layer.grad = None
            gcn.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            dist.barrier()
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            out = mp_layer(x_layer, cp)
            out.backward(grad_out)
            ev1.record()
            torch.cuda.synchronize(device)
            dist.barrier()
            layer_list.append(_reduce_max_ms(ev0.elapsed_time(ev1), device))

        del gcn, mp_layer, x_layer, grad_out, out
        torch.cuda.empty_cache()

        fwd_arr = np.asarray(fwd_list, dtype=np.float64)
        bwd_arr = np.asarray(bwd_list, dtype=np.float64)
        fb_arr = np.asarray(fb_list, dtype=np.float64)
        layer_arr = np.asarray(layer_list, dtype=np.float64)

        entry = {
            "F": int(F),
            "halo_fwd_ms": float(np.median(fwd_arr)),
            "halo_bwd_ms": float(np.median(bwd_arr)),
            "halo_fwd_bwd_ms": float(np.median(fb_arr)),
            "halo_fwd_bwd_p25_ms": float(np.percentile(fb_arr, 25)),
            "halo_fwd_bwd_p75_ms": float(np.percentile(fb_arr, 75)),
            "layer_fwd_bwd_ms": float(np.median(layer_arr)),
            "layer_fwd_bwd_p25_ms": float(np.percentile(layer_arr, 25)),
            "layer_fwd_bwd_p75_ms": float(np.percentile(layer_arr, 75)),
            "total_send_mb_per_rank": float(send_mb),
            "total_recv_mb_per_rank": float(recv_mb),
        }
        results.append(entry)

        if rank == 0:
            print(
                f"[halo/{args.backend}] W={world_size} F={F:>3d} | "
                f"halo fwd={entry['halo_fwd_ms']:.3f} bwd={entry['halo_bwd_ms']:.3f} "
                f"fb={entry['halo_fwd_bwd_ms']:.3f} ms | "
                f"layer fb={entry['layer_fwd_bwd_ms']:.3f} ms | "
                f"send={send_mb:.1f} MiB recv={recv_mb:.1f} MiB",
                flush=True,
            )

    if rank == 0:
        payload = {
            "backend": args.backend,
            "world_size": int(world_size),
            "num_nodes": int(num_nodes),
            "N": int(N),
            "E": int(E),
            "seed": int(args.seed),
            "results": results,
        }
        write_json(args.output, payload)

    comm.destroy()


def parse_args():
    p = argparse.ArgumentParser(description="NCCL vs NVSHMEM backend benchmarks")
    p.add_argument("--bench", choices=["pingpong", "halo"], required=True)
    p.add_argument("--backend", choices=["nccl", "nvshmem"], required=True)
    p.add_argument("--mode", choices=["intra", "inter"], default="intra")
    p.add_argument("--output", type=str, required=True)
    p.add_argument("--warmup", type=int, default=None)
    p.add_argument("--trials", type=int, default=None)
    p.add_argument("--num-vertices", type=int, default=1_000_000)
    p.add_argument("--num-edges", type=int, default=20_000_000)
    p.add_argument("--feature-dims", type=str, default="32,128,512")
    p.add_argument("--workspace-mb", type=int, default=2048)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.warmup is None:
        args.warmup = 20 if args.bench == "pingpong" else 10
    if args.trials is None:
        args.trials = 100 if args.bench == "pingpong" else 30
    return args


def main():
    args = parse_args()
    rank, world_size, local_rank, device = setup_distributed()
    try:
        if args.bench == "pingpong":
            run_pingpong(args, rank, world_size, local_rank, device)
        else:
            run_halo(args, rank, world_size, local_rank, device)
    finally:
        if dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
