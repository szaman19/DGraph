#!/usr/bin/env python3
"""GPU-aware MPI (MPI-GDR) backend comparison benchmarks for DGraph.

Implements:
  1. Ping-pong latency & bandwidth sweep (64 B .. 64 MiB, 21 exact powers of 2):
     - Primary: one-sided MPI RMA on CUDA tensors (MPI.Win.Create once per size,
       win.Fence + win.Put 0->1 + win.Fence + win.Put 1->0 + win.Fence).
     - Diagnostic: two-sided MPI P2P (comm.Send / comm.Recv on CUDA tensors).
  2. HaloExchange & end-to-end SpMM-GCN layer scaling (W=2, 4, 8; F=32, 128, 512)
     on a deterministic Erdős–Rényi directed graph (N=1,000,000, E=20,000,000).

Launch via `srun --mpi=pmix` after sourcing `scripts/env_mpi.sh`.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import time
from pathlib import Path
from typing import Union

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

import mpi4py

mpi4py.rc.initialize = False
mpi4py.rc.finalize = False
from mpi4py import MPI  # noqa: E402


# ---------------------------------------------------------------------------
# SpMM-GCN helpers (matching experiments/OGB/GCN.py)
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
    device: Union[str, torch.device] = "cuda",
    dtype: torch.dtype = torch.float32,
):
    """Build (adj_csr, adj_t_csr) matching experiments/OGB/GCN.py."""
    num_aug = num_local_nodes + num_halo_nodes

    def _build_csr_pair(build_dev):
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

    target_device = torch.device(device)
    try:
        adj_csr, adj_t_csr = _build_csr_pair(target_device)
    except torch.OutOfMemoryError:
        if target_device.type != "cuda":
            raise
        torch.cuda.empty_cache()
        adj_csr, adj_t_csr = _build_csr_pair(torch.device("cpu"))
        adj_csr = adj_csr.to(target_device)
        adj_t_csr = adj_t_csr.to(target_device)
    if target_device.type == "cuda":
        torch.cuda.empty_cache()
    return adj_csr, adj_t_csr


class SpMMGCNConv(nn.Module):
    """GCN conv layer compatible with DGraphMessagePassing."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        adj_csr: torch.Tensor,
        adj_t_csr: torch.Tensor,
        num_local: int,
    ):
        super().__init__()
        self.linear = nn.Linear(in_channels, out_channels)
        self.act = nn.ReLU(inplace=True)
        self.adj_csr = adj_csr
        self.adj_t_csr = adj_t_csr
        self.num_local = num_local

    def forward(self, x_aug, edge_index=None, edge_features=None):
        h = PrecomputedTransposeSpMM.apply(self.adj_csr, self.adj_t_csr, x_aug)
        return self.act(self.linear(h[: self.num_local]))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_slurm_ranks():
    rank = int(os.environ.get("SLURM_PROCID", os.environ.get("RANK", "0")))
    world_size = int(
        os.environ.get(
            "SLURM_STEP_NUM_TASKS",
            os.environ.get("SLURM_NTASKS", os.environ.get("WORLD_SIZE", "1")),
        )
    )
    local_rank = int(os.environ.get("SLURM_LOCALID", os.environ.get("LOCAL_RANK", "0")))
    return rank, world_size, local_rank


def _write_json(path: str, payload: dict) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[bench_mpi] Wrote {out_path}", flush=True)


# ---------------------------------------------------------------------------
# Benchmark 1: Ping-pong (MPI RMA primary + MPI P2P diagnostic)
# ---------------------------------------------------------------------------


def run_pingpong(args) -> None:
    _, _, local_rank = _get_slurm_ranks()
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    # Establish CUDA context on local_rank before MPI/UCX initialization
    _ = torch.empty(1, dtype=torch.uint8, device=device)
    torch.cuda.synchronize()

    provided = MPI.Init_thread(MPI.THREAD_MULTIPLE)
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    world_size = comm.Get_size()

    try:
        if world_size != 2:
            raise ValueError(f"pingpong requires world_size=2, got {world_size}")

        hostnames = comm.allgather(socket.gethostname())
        unique_nodes = list(dict.fromkeys(hostnames))
        if args.mode == "intra" and len(unique_nodes) != 1:
            raise RuntimeError(
                f"--mode intra requires 1 node, got nodes={unique_nodes}"
            )
        if args.mode == "inter" and len(unique_nodes) != 2:
            raise RuntimeError(
                f"--mode inter requires 2 nodes, got nodes={unique_nodes}"
            )

        if rank == 0:
            print(
                f"[pingpong-mpi] mode={args.mode} nodes={unique_nodes} "
                f"MPI_thread_provided={provided} (THREAD_MULTIPLE={MPI.THREAD_MULTIPLE}) "
                f"UCX_TLS={os.environ.get('UCX_TLS', '')} "
                f"UCX_MEMTYPE_CACHE={os.environ.get('UCX_MEMTYPE_CACHE', '')}",
                flush=True,
            )

        if args.diag_sizes:
            sizes = [int(s) for s in args.diag_sizes.split(",")]
        else:
            sizes = [2**k for k in range(6, 27)]  # 64 B .. 64 MiB (21 sizes)

        measurements = []
        expected_val = 2 if rank == 0 else 1

        for nbytes in sizes:
            send_buf = torch.full((nbytes,), rank + 1, dtype=torch.uint8, device=device)
            recv_buf = torch.zeros(nbytes, dtype=torch.uint8, device=device)
            torch.cuda.synchronize()
            comm.Barrier()

            # --- Primary: One-sided MPI RMA (Win.Create once per size) ---
            win = MPI.Win.Create(recv_buf, disp_unit=1, comm=comm)
            try:
                for _ in range(args.warmup):
                    win.Fence()
                    if rank == 0:
                        win.Put(
                            [send_buf, MPI.BYTE],
                            target_rank=1,
                            target=(0, nbytes, MPI.BYTE),
                        )
                    win.Fence()
                    if rank == 1:
                        win.Put(
                            [send_buf, MPI.BYTE],
                            target_rank=0,
                            target=(0, nbytes, MPI.BYTE),
                        )
                    win.Fence()
                torch.cuda.synchronize()

                if (
                    int(recv_buf[0].item()) != expected_val
                    or int(recv_buf[-1].item()) != expected_val
                ):
                    raise RuntimeError(
                        f"RMA verification failed at {nbytes} B on rank {rank}: "
                        f"got ({recv_buf[0].item()}, {recv_buf[-1].item()}), expected {expected_val}"
                    )

                rma_one_way_us = []
                for _ in range(args.trials):
                    comm.Barrier()
                    t0 = time.perf_counter()
                    win.Fence()
                    if rank == 0:
                        win.Put(
                            [send_buf, MPI.BYTE],
                            target_rank=1,
                            target=(0, nbytes, MPI.BYTE),
                        )
                    win.Fence()
                    if rank == 1:
                        win.Put(
                            [send_buf, MPI.BYTE],
                            target_rank=0,
                            target=(0, nbytes, MPI.BYTE),
                        )
                    win.Fence()
                    torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    rma_one_way_us.append((t1 - t0) * 1e6 / 2.0)
            finally:
                win.Free()

            # --- Diagnostic: Two-sided MPI P2P (comm.Send / comm.Recv) ---
            recv_buf.zero_()
            torch.cuda.synchronize()
            comm.Barrier()

            for _ in range(args.warmup):
                if rank == 0:
                    comm.Send([send_buf, MPI.BYTE], dest=1, tag=10)
                    comm.Recv([recv_buf, MPI.BYTE], source=1, tag=11)
                else:
                    comm.Recv([recv_buf, MPI.BYTE], source=0, tag=10)
                    comm.Send([send_buf, MPI.BYTE], dest=0, tag=11)
            torch.cuda.synchronize()

            if (
                int(recv_buf[0].item()) != expected_val
                or int(recv_buf[-1].item()) != expected_val
            ):
                raise RuntimeError(
                    f"P2P verification failed at {nbytes} B on rank {rank}: "
                    f"got ({recv_buf[0].item()}, {recv_buf[-1].item()}), expected {expected_val}"
                )

            p2p_one_way_us = []
            for _ in range(args.trials):
                comm.Barrier()
                t0 = time.perf_counter()
                if rank == 0:
                    comm.Send([send_buf, MPI.BYTE], dest=1, tag=10)
                    comm.Recv([recv_buf, MPI.BYTE], source=1, tag=11)
                else:
                    comm.Recv([recv_buf, MPI.BYTE], source=0, tag=10)
                    comm.Send([send_buf, MPI.BYTE], dest=0, tag=11)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                p2p_one_way_us.append((t1 - t0) * 1e6 / 2.0)

            if rank == 0:
                rma_arr = np.asarray(rma_one_way_us, dtype=np.float64)
                p2p_arr = np.asarray(p2p_one_way_us, dtype=np.float64)
                med_us = float(np.median(rma_arr))
                p25_us = float(np.percentile(rma_arr, 25))
                p75_us = float(np.percentile(rma_arr, 75))
                mean_us = float(np.mean(rma_arr))
                bw_gbps = float((nbytes / 1e9) / (med_us * 1e-6))
                p2p_med_us = float(np.median(p2p_arr))
                p2p_bw_gbps = float((nbytes / 1e9) / (p2p_med_us * 1e-6))

                measurements.append(
                    {
                        "message_bytes": int(nbytes),
                        "one_way_median_us": med_us,
                        "one_way_p25_us": p25_us,
                        "one_way_p75_us": p75_us,
                        "one_way_mean_us": mean_us,
                        "bw_gbps": bw_gbps,
                        "p2p_one_way_median_us": p2p_med_us,
                        "p2p_bw_gbps": p2p_bw_gbps,
                    }
                )
                print(
                    f"[pingpong-{args.mode}] {nbytes:>10d} B | "
                    f"RMA med={med_us:9.2f} us ({bw_gbps:7.2f} GB/s) | "
                    f"P2P med={p2p_med_us:9.2f} us ({p2p_bw_gbps:7.2f} GB/s)",
                    flush=True,
                )

            del send_buf, recv_buf
            comm.Barrier()

        if rank == 0 and args.output:
            transport = (
                "NVLink (UCX cuda_ipc)"
                if args.mode == "intra"
                else "400G IB (UCX rc_x)"
            )
            payload = {
                "backend": "mpi",
                "mode": args.mode,
                "transport": transport,
                "nodes": unique_nodes,
                "measurements": measurements,
            }
            _write_json(args.output, payload)
    finally:
        comm.Barrier()
        if MPI.Is_initialized() and not MPI.Is_finalized():
            MPI.Finalize()


# ---------------------------------------------------------------------------
# Benchmark 2: HaloExchange & End-to-End SpMM-GCN Layer Scaling
# ---------------------------------------------------------------------------


def run_halo(args) -> None:
    rank_env, world_size_env, local_rank = _get_slurm_ranks()
    os.environ["RANK"] = str(rank_env)
    os.environ["WORLD_SIZE"] = str(world_size_env)
    os.environ["LOCAL_RANK"] = str(local_rank)

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    _ = torch.empty(1, dtype=torch.uint8, device=device)
    torch.cuda.synchronize()

    from DGraph.Communicator import Communicator
    from DGraph.distributed.commInfo import build_communication_pattern
    from DGraph.distributed.haloExchange import DGraphMessagePassing, HaloExchange

    comm = Communicator("mpi")
    rank = comm.get_rank()
    world_size = comm.get_world_size()

    try:
        assert rank == rank_env and world_size == world_size_env, (
            f"Rank/WS mismatch: comm=({rank},{world_size}) vs env=({rank_env},{world_size_env})"
        )

        hostnames = MPI.COMM_WORLD.allgather(socket.gethostname())
        num_nodes = len(set(hostnames))
        if rank == 0:
            print(
                f"[halo-mpi] W={world_size} num_nodes={num_nodes} "
                f"nodes={list(dict.fromkeys(hostnames))} N={args.num_vertices} "
                f"E={args.num_edges} seed={args.seed} "
                f"UCX_TLS={os.environ.get('UCX_TLS', '')} "
                f"UCX_MEMTYPE_CACHE={os.environ.get('UCX_MEMTYPE_CACHE', '')}",
                flush=True,
            )

        # Deterministic CPU Erdős–Rényi graph construction (exact spec)
        t_build = time.perf_counter()
        g = torch.Generator().manual_seed(args.seed)
        src = torch.randint(0, args.num_vertices, (args.num_edges,), generator=g)
        dst = torch.randint(0, args.num_vertices, (args.num_edges,), generator=g)
        edges = torch.stack([src, dst], dim=1).to(device)
        part = (torch.arange(args.num_vertices) % world_size).to(device)
        del src, dst

        comm_pattern = build_communication_pattern(edges, part, rank, world_size)
        del edges, part

        comm_pattern.local_edge_list = comm_pattern.local_edge_list.to(device)
        comm_pattern.send_local_idx = comm_pattern.send_local_idx.to(device)
        comm_pattern.send_offset = comm_pattern.send_offset.to(device)
        comm_pattern.recv_offset = comm_pattern.recv_offset.to(device)
        comm_pattern.comm_map = comm_pattern.comm_map.to(device)
        comm_pattern.put_forward_remote_offset = (
            comm_pattern.put_forward_remote_offset.to(device)
        )
        comm_pattern.put_backward_remote_offset = (
            comm_pattern.put_backward_remote_offset.to(device)
        )

        num_local = comm_pattern.num_local_vertices
        num_halo = comm_pattern.num_halo_vertices
        send_rows_local = int(comm_pattern.send_offset[-1].item())
        recv_rows_local = int(comm_pattern.recv_offset[-1].item())
        avg_send_rows = MPI.COMM_WORLD.allreduce(send_rows_local, op=MPI.SUM) / world_size
        avg_recv_rows = MPI.COMM_WORLD.allreduce(recv_rows_local, op=MPI.SUM) / world_size

        adj_csr, adj_t_csr = create_sparse_adj(
            comm_pattern.local_edge_list,
            num_local,
            num_halo,
            device=device,
            dtype=torch.float32,
        )
        torch.cuda.synchronize()
        comm.barrier()

        if rank == 0:
            print(
                f"[halo-mpi] Graph & CSR built in {time.perf_counter() - t_build:.2f}s | "
                f"local={num_local} halo={num_halo} "
                f"local_edges={comm_pattern.local_edge_list.size(0)} "
                f"avg_send_rows={avg_send_rows:.1f} avg_recv_rows={avg_recv_rows:.1f}",
                flush=True,
            )

        exchanger = HaloExchange(comm)
        feature_dims = [int(x) for x in args.feature_dims.split(",")]
        results = []

        for F in feature_dims:
            torch.manual_seed(args.seed + rank + F)
            x_local = torch.randn(
                num_local, F, dtype=torch.float32, device=device, requires_grad=True
            )
            grad_halo = torch.randn(num_halo, F, dtype=torch.float32, device=device)

            # --- (a) HaloExchange forward & backward ---
            for _ in range(args.warmup):
                x_local.grad = None
                halo_out = exchanger(x_local, comm_pattern)
                halo_out.backward(grad_halo)
            torch.cuda.synchronize()
            assert torch.isfinite(halo_out).all(), f"Non-finite halo_out for F={F}"
            assert x_local.grad is not None and torch.isfinite(x_local.grad).all(), (
                f"Non-finite x_local.grad for F={F}"
            )
            comm.barrier()

            halo_fwd_ms = []
            halo_bwd_ms = []
            halo_fb_ms = []
            for _ in range(args.trials):
                x_local.grad = None
                torch.cuda.synchronize()
                comm.barrier()
                t0 = time.perf_counter()
                halo_out = exchanger(x_local, comm_pattern)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                halo_out.backward(grad_halo)
                torch.cuda.synchronize()
                comm.barrier()
                t2 = time.perf_counter()
                halo_fwd_ms.append((t1 - t0) * 1e3)
                halo_bwd_ms.append((t2 - t1) * 1e3)
                halo_fb_ms.append((t2 - t0) * 1e3)

            del halo_out, grad_halo

            # --- (b) End-to-end SpMM-GCN layer wrapped in DGraphMessagePassing ---
            conv = SpMMGCNConv(F, F, adj_csr, adj_t_csr, num_local).to(device)
            layer = DGraphMessagePassing(exchanger=exchanger, message_passing_layer=conv)
            grad_out = torch.randn(num_local, F, dtype=torch.float32, device=device)

            for _ in range(args.warmup):
                x_local.grad = None
                layer.zero_grad(set_to_none=True)
                out = layer(x_local, comm_pattern)
                out.backward(grad_out)
            torch.cuda.synchronize()
            assert out.shape == (num_local, F), f"Unexpected out shape {out.shape}"
            assert torch.isfinite(out).all(), f"Non-finite layer out for F={F}"
            assert x_local.grad is not None and torch.isfinite(x_local.grad).all(), (
                f"Non-finite layer x_local.grad for F={F}"
            )
            comm.barrier()

            layer_fb_ms = []
            for _ in range(args.trials):
                x_local.grad = None
                layer.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                comm.barrier()
                t0 = time.perf_counter()
                out = layer(x_local, comm_pattern)
                out.backward(grad_out)
                torch.cuda.synchronize()
                comm.barrier()
                t1 = time.perf_counter()
                layer_fb_ms.append((t1 - t0) * 1e3)

            if rank == 0:
                fwd_arr = np.asarray(halo_fwd_ms, dtype=np.float64)
                bwd_arr = np.asarray(halo_bwd_ms, dtype=np.float64)
                fb_arr = np.asarray(halo_fb_ms, dtype=np.float64)
                lyr_arr = np.asarray(layer_fb_ms, dtype=np.float64)

                send_mb = float(avg_send_rows * F * 4 / (1024**2))
                recv_mb = float(avg_recv_rows * F * 4 / (1024**2))

                rec = {
                    "F": int(F),
                    "halo_fwd_ms": float(np.median(fwd_arr)),
                    "halo_bwd_ms": float(np.median(bwd_arr)),
                    "halo_fwd_bwd_ms": float(np.median(fb_arr)),
                    "halo_fwd_bwd_p25_ms": float(np.percentile(fb_arr, 25)),
                    "halo_fwd_bwd_p75_ms": float(np.percentile(fb_arr, 75)),
                    "layer_fwd_bwd_ms": float(np.median(lyr_arr)),
                    "layer_fwd_bwd_p25_ms": float(np.percentile(lyr_arr, 25)),
                    "layer_fwd_bwd_p75_ms": float(np.percentile(lyr_arr, 75)),
                    "total_send_mb_per_rank": send_mb,
                    "total_recv_mb_per_rank": recv_mb,
                }
                results.append(rec)
                print(
                    f"[halo-mpi W={world_size} F={F:>3d}] "
                    f"halo fwd={rec['halo_fwd_ms']:7.2f} ms, "
                    f"bwd={rec['halo_bwd_ms']:7.2f} ms, "
                    f"fwd+bwd={rec['halo_fwd_bwd_ms']:7.2f} ms "
                    f"[{rec['halo_fwd_bwd_p25_ms']:.2f}, {rec['halo_fwd_bwd_p75_ms']:.2f}] | "
                    f"layer fwd+bwd={rec['layer_fwd_bwd_ms']:7.2f} ms "
                    f"[{rec['layer_fwd_bwd_p25_ms']:.2f}, {rec['layer_fwd_bwd_p75_ms']:.2f}] | "
                    f"send={send_mb:.1f} MiB recv={recv_mb:.1f} MiB",
                    flush=True,
                )

            del x_local, conv, layer, grad_out, out
            torch.cuda.empty_cache()
            comm.barrier()

        if rank == 0:
            payload = {
                "backend": "mpi",
                "world_size": int(world_size),
                "num_nodes": int(num_nodes),
                "N": int(args.num_vertices),
                "E": int(args.num_edges),
                "seed": int(args.seed),
                "results": results,
            }
            _write_json(args.output, payload)
    finally:
        comm.barrier()
        if dist.is_initialized():
            dist.destroy_process_group()
        comm.finalize()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(description="MPI-GDR backend comparison benchmarks")
    p.add_argument("--bench", choices=["pingpong", "halo"], required=True)
    p.add_argument("--mode", choices=["intra", "inter"], default="intra")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--trials", type=int, default=100)
    p.add_argument("--num-vertices", type=int, default=1_000_000)
    p.add_argument("--num-edges", type=int, default=20_000_000)
    p.add_argument("--feature-dims", type=str, default="32,128,512")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--diag-sizes", type=str, default="")
    p.add_argument("--output", type=str, default="")
    return p.parse_args()


def main():
    args = parse_args()
    if args.bench == "pingpong":
        run_pingpong(args)
    else:
        if not args.output:
            raise ValueError("--output is required for --bench halo")
        run_halo(args)


if __name__ == "__main__":
    main()
