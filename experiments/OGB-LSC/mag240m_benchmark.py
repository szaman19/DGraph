# Copyright (c) 2014-2025, Lawrence Livermore National Security, LLC.
# Produced at the Lawrence Livermore National Laboratory.
# Written by the LBANN Research Team (B. Van Essen, et al.) listed in
# the CONTRIBUTORS file. See the top-level LICENSE file for details.
#
# LLNL-CODE-697807.
# All rights reserved.
#
# This file is part of LBANN: Livermore Big Artificial Neural Network
# Toolkit. For details, see http://software.llnl.gov/LBANN or
# https://github.com/LBANN and https://github.com/LLNL/LBANN.
#
# SPDX-License-Identifier: (Apache-2.0)
"""Timing benchmark for RGAT/RGCN training on the (connectivity-only) MAG240M
graph: real edges/labels/splits, synthetic paper/author/institution features
at a configurable width (see download_mag240m_connectivity.py and
lsc_datasets/MAG240M_dataset.py for why -- the real 768-dim features are
~187GB and were never downloaded). Pass --model=rgat (default, attention,
RGAT.py) or --model=rgcn (spMM-style aggregation, no attention, RGCN.py).

Produces the same kind of JSON result files as
experiments/GraphCast/inference_benchmark.py: end-to-end latency, peak
memory, and a fine-grained compute-vs-communication phase breakdown (read
from DGraph.utils.TimingReport, populated by the `with TimingReport(...)`
blocks already added to RGAT.py's/RGCN.py's forward pass). OOM is treated as
a feasibility data point, not a crash: every rank must agree on OOM via a
collective before any rank proceeds to the next collective, or ranks that
didn't OOM would hang waiting on ranks that did.
"""
import gc
import os
import os.path as osp
import sys
from typing import Optional, Union

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from fire import Fire

_THIS_DIR = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, _THIS_DIR)
_COST_MODEL_DIR = osp.join(osp.dirname(_THIS_DIR), "cost_model_benchmarks")
sys.path.insert(0, _COST_MODEL_DIR)

from benchmarks.common import collect_metadata, write_result  # noqa: E402

from DGraph import Communicator  # noqa: E402
from DGraph.utils.TimingReport import TimingReport  # noqa: E402
from RGAT import CommAwareRGAT  # noqa: E402
from RGCN import (  # noqa: E402
    CommAwareRGCN,
    build_or_load_csr_indices,
    csr_pair_from_indices,
)
from config import ModelConfig  # noqa: E402
from distributed_layers import GetGlobalVal  # noqa: E402
from lsc_datasets.MAG240M_dataset import DGraph_MAG240M_Dataset  # noqa: E402


_DTYPE_MAP = {
    "fp32": (torch.float32, "fp32"),
    "float32": (torch.float32, "fp32"),
    "fp16": (torch.float16, "fp16"),
    "float16": (torch.float16, "fp16"),
    "bf16": (torch.bfloat16, "bf16"),
    "bfloat16": (torch.bfloat16, "bf16"),
}


def summarize(trials_ms) -> dict:
    if not trials_ms:
        return {"mean": None, "std": None, "p50": None, "p95": None, "trials_ms": []}
    arr = np.asarray(trials_ms, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "trials_ms": [float(x) for x in trials_ms],
    }


def phase_names(model: str, num_layers: int, num_relations: int) -> list:
    assert model in ("rgat", "rgcn")
    names = []
    for i in range(num_layers):
        names.append(f"{model}/layer{i}/compute/skip")
        # Only relation 0 is ever exercised -- CommAwareRGAT/CommAwareRGCN's
        # forward breaks out of the relation loop after j==0 (see RGAT.py /
        # RGCN.py).
        for r in range(min(1, num_relations)):
            base = f"{model}/layer{i}/rel{r}"
            if model == "rgat":
                names += [
                    f"{base}/compute/conv1",
                    f"{base}/comm/gather_dest",
                    f"{base}/comm/gather_src",
                    f"{base}/compute/attention_score",
                    f"{base}/comm/scatter_denom",
                    f"{base}/comm/gather_denom",
                    f"{base}/compute/attention_apply",
                    f"{base}/comm/scatter_out",
                    f"{base}/compute/res_bias",
                ]
            else:
                names += [
                    f"{base}/comm/halo_exchange",
                    f"{base}/compute/spmm",
                    f"{base}/compute/res_bias",
                ]
        names.append(f"{model}/layer{i}/compute/bn_act")
    return names


def collect_phase_breakdown(
    model: str, measure_iters: int, num_layers: int, num_relations: int
) -> dict:
    breakdown = {}
    for name in phase_names(model, num_layers, num_relations):
        values = TimingReport._timers.get(name, [])
        values = values[-measure_iters:] if measure_iters > 0 else values
        breakdown[name] = summarize(values)
    return breakdown


def run_train_loop(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    xs,
    edge_type,
    comm_plans,
    train_mask,
    target,
    comm,
    warmup_iters: int,
    measure_iters: int,
    device: torch.device,
) -> dict:
    model.train()
    e2e_trials_ms = []
    fwd_trials_ms = []
    bwd_trials_ms = []
    opt_trials_ms = []
    oom = False

    try:
        for i in range(warmup_iters + measure_iters):
            if i == warmup_iters:
                torch.cuda.reset_peak_memory_stats(device)

            comm.barrier()
            e2e_start = torch.cuda.Event(enable_timing=True)
            fwd_end = torch.cuda.Event(enable_timing=True)
            bwd_end = torch.cuda.Event(enable_timing=True)
            opt_end = torch.cuda.Event(enable_timing=True)

            optimizer.zero_grad(set_to_none=True)

            e2e_start.record()
            out = model(xs, edge_type, comm_plans)
            fwd_end.record()

            local_train_vertices = out[:, train_mask, :].squeeze(0)
            loss = torch.nn.functional.cross_entropy(
                local_train_vertices.float(), target, reduction="sum"
            )
            local_num_targets = target.size(0)
            global_num_targets = GetGlobalVal(local_num_targets)
            loss = loss / global_num_targets

            loss.backward()
            bwd_end.record()

            optimizer.step()
            opt_end.record()

            torch.cuda.synchronize()
            comm.barrier()
            if os.getenv("MAG240M_MEM_TRACE", "0") == "1" and comm.get_rank() == 0:
                print(
                    f"[mem_trace] iter={i} post-step alloc={torch.cuda.memory_allocated()/1e9:.2f}GB "
                    f"reserved={torch.cuda.memory_reserved()/1e9:.2f}GB max={torch.cuda.max_memory_allocated()/1e9:.2f}GB",
                    flush=True,
                )

            if i >= warmup_iters:
                e2e_trials_ms.append(e2e_start.elapsed_time(opt_end))
                fwd_trials_ms.append(e2e_start.elapsed_time(fwd_end))
                bwd_trials_ms.append(fwd_end.elapsed_time(bwd_end))
                opt_trials_ms.append(bwd_end.elapsed_time(opt_end))
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            oom = True
        else:
            raise

    peak_memory_bytes = None if oom else torch.cuda.max_memory_allocated(device)
    return {
        "e2e_trials_ms": e2e_trials_ms,
        "fwd_trials_ms": fwd_trials_ms,
        "bwd_trials_ms": bwd_trials_ms,
        "opt_trials_ms": opt_trials_ms,
        "peak_memory_bytes": peak_memory_bytes,
        "oom": oom,
    }


def _parse_configs(
    configs: Union[str, tuple, list, None],
    embedding_dim: int,
    hidden_channels: int,
    dtype: str,
) -> list:
    if configs is None:
        raw_items = [f"{embedding_dim}:{hidden_channels}:{dtype}"]
    elif isinstance(configs, str):
        raw_items = [s.strip() for s in configs.split(",") if s.strip()]
    else:
        raw_items = [str(s).strip() for s in configs if str(s).strip()]

    parsed = []
    for item in raw_items:
        parts = item.split(":")
        if len(parts) != 3:
            raise ValueError(
                f"Invalid config '{item}'. Expected 'D:H:dtype' (e.g. '128:128:fp16')."
            )
        d, h, dt = int(parts[0]), int(parts[1]), parts[2]
        if dt not in _DTYPE_MAP:
            raise ValueError(
                f"Unsupported dtype '{dt}' in '{item}'. Choose one of: fp32, fp16, bf16."
            )
        parsed.append((d, h, dt))
    return parsed


def _result_path(
    output_dir: str,
    model: str,
    world_size: int,
    embedding_dim: int,
    hidden_channels: int,
    dtype_tag: str,
) -> str:
    dtype_suffix = "" if dtype_tag == "fp32" else f"_{dtype_tag}"
    return osp.join(
        output_dir,
        f"mag240m_{model}_train_W{world_size}_D{embedding_dim}_H{hidden_channels}{dtype_suffix}.json",
    )


def main(
    model: str = "rgat",
    embedding_dim: int = 128,
    hidden_channels: int = 256,
    num_layers: int = 2,
    heads: int = 4,
    dropout: float = 0.5,
    dtype: str = "fp32",
    configs: Union[str, tuple, list, None] = None,
    skip_existing: bool = False,
    inner_timers: bool = True,
    backend: str = "nccl",
    data_dir: str = f"{osp.dirname(osp.abspath(__file__))}/lsc_datasets/data/MAG240M",
    warmup_iters: int = 5,
    measure_iters: int = 20,
    output_dir: str = "benchmark_results",
    seed: int = 42,
) -> None:
    assert model in ("rgat", "rgcn"), f"Unsupported model '{model}'. Choose rgat or rgcn."
    sweep = _parse_configs(configs, embedding_dim, hidden_channels, dtype)
    torch.manual_seed(seed)

    comm = Communicator.init_process_group(backend)
    rank = comm.get_rank()
    world_size = comm.get_world_size()
    device_id = rank % torch.cuda.device_count()
    torch.cuda.set_device(device_id)
    device = torch.device("cuda", device_id)

    comm.barrier()
    TimingReport.init(comm)

    if skip_existing:
        filtered = []
        if rank == 0:
            for d, h, dt in sweep:
                _, dt_tag = _DTYPE_MAP[dt]
                p = _result_path(output_dir, model, world_size, d, h, dt_tag)
                if osp.exists(p):
                    print(f"[mag240m_benchmark] Skipping existing {p}")
                else:
                    filtered.append((d, h, dt))
        obj = [filtered]
        dist.broadcast_object_list(obj, src=0)
        sweep = obj[0]
        if not sweep:
            if rank == 0:
                print("[mag240m_benchmark] All requested configs already exist; exiting.")
            dist.barrier()
            return

    first_d, first_h, first_dt = sweep[0]
    first_torch_dtype, first_dtype_tag = _DTYPE_MAP[first_dt]
    if rank == 0:
        print(
            f"[mag240m_benchmark] model={model} world_size={world_size} "
            f"num_configs={len(sweep)} configs={sweep} num_layers={num_layers}"
        )

    dataset_oom = False
    dataset = None
    try:
        dataset = DGraph_MAG240M_Dataset(
            comm=comm,
            data_dir=data_dir,
            comm_plan_only=True,
            embedding_dim=first_d,
            build_nccl_comm_plans=(model == "rgat"),
            dtype=first_torch_dtype,
        )
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            dataset_oom = True
        else:
            raise

    oom_flags = [None] * world_size
    dist.all_gather_object(oom_flags, dataset_oom)
    any_dataset_oom = any(oom_flags)

    if any_dataset_oom:
        if rank == 0:
            print(
                f"[mag240m_benchmark] OOM while building the dataset/comm-plans at "
                f"world_size={world_size} embedding_dim={first_d} dtype={first_dtype_tag} "
                f"(per-rank oom={oom_flags}) -- infeasible at this scale, not a "
                f"benchmark failure."
            )
            payload = {
                "benchmark": f"mag240m_{model}_train",
                "metadata": collect_metadata(),
                "config": {
                    "model": model,
                    "world_size": world_size,
                    "embedding_dim": first_d,
                    "hidden_channels": first_h,
                    "num_layers": num_layers,
                    "heads": heads,
                    "dtype": first_dtype_tag,
                    "inner_timers": inner_timers,
                    "warmup_iters": warmup_iters,
                    "measure_iters": measure_iters,
                    "seed": seed,
                },
                "measurements": [
                    {
                        "params": {"world_size": world_size, "embedding_dim": first_d},
                        "oom": True,
                        "oom_stage": "dataset",
                        "oom_per_rank": oom_flags,
                    }
                ],
            }
            write_result(
                _result_path(
                    output_dir, model, world_size, first_d, first_h, first_dtype_tag
                ),
                payload,
            )
        return

    dataset = dataset.add_batch_dimension()
    _, _, edge_type, _ = dataset[0]
    if model == "rgat":
        comm_plans = dataset.get_NCCL_comm_plans()
    else:
        comm_plans = dataset.get_halo_comm_patterns(cache_dir=data_dir)

    train_mask = dataset.get_mask("train").to(device)
    target = dataset.get_target("train").flatten().to(device)
    num_local_papers = dataset.num_local_papers
    num_local_authors = dataset.num_local_authors
    num_local_institutions = dataset.num_local_institutions
    num_classes = dataset.num_classes
    num_relations = dataset.num_relations

    # Free initial CPU synthetic feature buffers after capturing counts; each config
    # creates its own xs directly on GPU at the requested (D, dtype).
    dataset.paper_features = None
    dataset.author_features = None
    dataset.institution_features = None
    gc.collect()

    csr_indices = None
    gpu_csr_by_dtype = {}
    if model == "rgcn":
        csr_cache_path = osp.join(
            data_dir, f"MAG240M_csr_rel0_rank_{rank}_of_{world_size}.pt"
        )
        csr_indices = build_or_load_csr_indices(
            comm_plans[0].local_edge_list,
            num_local_dst=comm_plans[0].num_local_vertices,
            num_local_src=num_local_papers,
            num_halo_src=comm_plans[0].num_halo_vertices,
            cache_path=csr_cache_path,
        )
        if rank == 0:
            print(f"[mag240m_benchmark] CSR rel0 ready ({csr_cache_path})")

    for cfg_idx, (cfg_d, cfg_h, cfg_dt) in enumerate(sweep):
        torch_dtype, dtype_tag = _DTYPE_MAP[cfg_dt]
        out_path = _result_path(
            output_dir, model, world_size, cfg_d, cfg_h, dtype_tag
        )
        torch.manual_seed(seed)
        TimingReport._timers.clear()

        if rank == 0:
            print(
                f"[mag240m_benchmark] [{cfg_idx + 1}/{len(sweep)}] model={model} "
                f"W={world_size} D={cfg_d} H={cfg_h} dtype={dtype_tag}"
            )

        model_config = ModelConfig(
            hidden_channels=cfg_h,
            num_layers=num_layers,
            heads=heads,
            dropout=dropout,
        )

        shared_adj_cache = None
        if model == "rgcn":
            if torch_dtype not in gpu_csr_by_dtype:
                gpu_csr_by_dtype.clear()
                gc.collect()
                torch.cuda.empty_cache()
                gpu_csr_by_dtype[torch_dtype] = csr_pair_from_indices(
                    csr_indices, device=device, dtype=torch_dtype
                )
            shared_adj_cache = {
                (id(comm_plans[0]), num_local_papers, device, torch_dtype): gpu_csr_by_dtype[torch_dtype]
            }

        try:
            xs = [
                torch.randn((1, num_local_papers, cfg_d), dtype=torch_dtype, device=device),
                torch.randn((1, num_local_authors, cfg_d), dtype=torch_dtype, device=device),
                torch.randn((1, num_local_institutions, cfg_d), dtype=torch_dtype, device=device),
            ]
            if model == "rgat":
                net = CommAwareRGAT(
                    in_channels=cfg_d,
                    out_channels=num_classes,
                    num_relations=num_relations,
                    hidden_channels=model_config.hidden_channels,
                    num_layers=model_config.num_layers,
                    heads=model_config.heads,
                    comm=comm,
                    dropout=model_config.dropout,
                ).to(device=device, dtype=torch_dtype)
            else:
                net = CommAwareRGCN(
                    in_channels=cfg_d,
                    out_channels=num_classes,
                    num_relations=num_relations,
                    hidden_channels=model_config.hidden_channels,
                    num_layers=model_config.num_layers,
                    comm=comm,
                    dropout=model_config.dropout,
                    shared_adj_cache=shared_adj_cache,
                ).to(device=device, dtype=torch_dtype)
            net = DDP(net, device_ids=[device_id], find_unused_parameters=True)
            optimizer = torch.optim.Adam(net.parameters(), lr=1e-4, weight_decay=5e-4)

            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            comm.barrier()

            result = run_train_loop(
                net,
                optimizer,
                xs,
                edge_type,
                comm_plans,
                train_mask,
                target,
                comm,
                warmup_iters,
                measure_iters,
                device,
            )
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                result = {"oom": True}
            else:
                raise

        train_oom_flags = [None] * world_size
        dist.all_gather_object(train_oom_flags, result["oom"])
        any_train_oom = any(train_oom_flags)

        config = {
            "model": model,
            "world_size": world_size,
            "embedding_dim": cfg_d,
            "hidden_channels": cfg_h,
            "num_layers": num_layers,
            "heads": heads,
            "dropout": dropout,
            "dtype": dtype_tag,
            "inner_timers": inner_timers,
            "backend": backend,
            "warmup_iters": warmup_iters,
            "measure_iters": measure_iters,
            "seed": seed,
        }

        if any_train_oom:
            if rank == 0:
                print(
                    f"[mag240m_benchmark] OOM during training loop at world_size={world_size} "
                    f"D={cfg_d} H={cfg_h} dtype={dtype_tag} (per-rank oom={train_oom_flags})"
                )
                payload = {
                    "benchmark": f"mag240m_{model}_train",
                    "metadata": collect_metadata(),
                    "config": config,
                    "measurements": [
                        {
                            "params": {"world_size": world_size, "embedding_dim": cfg_d},
                            "oom": True,
                            "oom_stage": "train_loop",
                            "oom_per_rank": train_oom_flags,
                        }
                    ],
                }
                write_result(out_path, payload)
        else:
            phase_breakdown = (
                collect_phase_breakdown(
                    model, measure_iters, num_layers, num_relations
                )
                if inner_timers
                else {}
            )

            peak_memory_list = [None] * world_size
            dist.all_gather_object(peak_memory_list, result["peak_memory_bytes"])

            if rank == 0:
                payload = {
                    "benchmark": f"mag240m_{model}_train",
                    "metadata": collect_metadata(),
                    "config": config,
                    "measurements": [
                        {
                            "params": {"world_size": world_size, "embedding_dim": cfg_d},
                            "end_to_end_latency_ms": summarize(result["e2e_trials_ms"]),
                            "forward_latency_ms": summarize(result["fwd_trials_ms"]),
                            "backward_latency_ms": summarize(result["bwd_trials_ms"]),
                            "optimizer_step_latency_ms": summarize(result["opt_trials_ms"]),
                            "peak_memory_bytes": {
                                "per_rank": peak_memory_list,
                                "max": max(m for m in peak_memory_list if m is not None),
                            },
                            "phase_breakdown_ms": phase_breakdown,
                        }
                    ],
                }
                write_result(out_path, payload)
                e2e = summarize(result["e2e_trials_ms"])
                print(
                    f"[mag240m_benchmark] model={model} world_size={world_size} embedding_dim={cfg_d} "
                    f"hidden_channels={cfg_h} dtype={dtype_tag} "
                    f"p50={e2e['p50']:.2f}ms peak_mem_max={payload['measurements'][0]['peak_memory_bytes']['max'] / 1e9:.2f}GB"
                )

        # Clean up per-config GPU tensors before next config in sweep
        net = optimizer = xs = None
        gc.collect()
        torch.cuda.empty_cache()
        comm.barrier()

    dist.barrier()


if __name__ == "__main__":
    Fire(main)
