"""Analysis — Real-World Distributed Runtime Prediction from 1-GPU Kernel Profiles.

Combines:
  1. **Cluster-level hardware primitives** (``fitted_primitives.json`` + 64 MiB
     sustained NCCL collective bandwidth from ``pingpong_{intra,inter}.json``),
     calibrated once per cluster; and
  2. **1-GPU workload compute profiles** (``real_compute_1gpu.json``), fitted
     solely on single-GPU subgraphs with **zero multi-GPU runs** and **zero
     METIS partitions**,

to predict multi-GPU full-graph 3-layer GCN step times across all 14 measured
configurations on ``ogbn-arxiv`` (FP32, W in {1,2,4}), ``ogbn-products`` (FP32,
W in {1,2,4,8}), and ``ogbn-papers100M`` (FP16, W in {4,8}).

Autograd communication accounting for an L-layer GNN when input node features
have ``requires_grad=False``:
  - Forward ``HaloExchange`` (gather + all_to_all_single) executes on all L=3 layers.
  - Backward ``HaloExchange`` (all_to_all_single + scatter_add) executes only on
    layers l=2..L (L-1=2 layers), because Layer 1's input ``x^{(0)}`` does not
    require gradients.
  - PyTorch ``DDP`` executes 1 parameter-gradient ``all_reduce`` per step when W > 1.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analysis.fit_overhead import extract_roofline_net_params, roofline_dir_time
from benchmarks.bench_real_compute_1gpu import design_matrix

_THIS_DIR = Path(__file__).resolve().parent
_BENCH_DIR = _THIS_DIR.parent
_DATA_DIR = _BENCH_DIR / "data_gb200"


def _extract_sustained_nccl_bw(pingpong_path: Path, fallback_bw: float) -> tuple[float, float]:
    """Extract small-message launch floor and 64 MiB sustained NCCL collective BW.

    On GB200 NVL72 (``NCCL_MNNVL_ENABLE=2``), NCCL uses LL128 (~94–112 us flat
    latency floor) up to ~16 MiB and transitions to ``Simple`` protocol above
    32 MiB (~397–399 GB/s sustained per-GPU rate across both intra-node NVLink
    and inter-node MNNVL, which share the same physical GPU NVLink5 ports).
    """
    if not pingpong_path.exists():
        return 1.0e-4, fallback_bw
    with open(pingpong_path) as f:
        d = json.load(f)
    ms = sorted(d["measurements"], key=lambda m: m["params"]["message_bytes"])
    small_t = [float(np.median(m["trials_seconds"])) for m in ms if m["params"]["message_bytes"] <= 4 * 1024**2]
    t_floor = float(np.median(small_t)) if small_t else float(np.median(ms[0]["trials_seconds"]))
    largest = ms[-1]
    max_bytes = float(largest["params"]["message_bytes"])
    max_t = float(np.median(largest["trials_seconds"]))
    eff_bw_64m = max_bytes / max(max_t, 1e-9)
    return t_floor, eff_bw_64m


def _gather_op_time(nbytes: float, params: dict) -> float:
    if nbytes <= 0 or not params:
        return 0.0
    t_l = float(params.get("launch_overhead_seconds", 0.0))
    bw = float(params.get("bandwidth_bytes_per_sec", 1e12))
    return t_l + nbytes / bw


def _eval_1gpu_compute_seconds(fit: dict, n_local: int, n_halo: int, n_edges_local: int) -> float:
    A = design_matrix(np.array([n_local]), np.array([n_halo]), np.array([n_edges_local]))
    coeffs = np.array([fit[k] for k in fit["feature_names"]], dtype=float)
    return float(max(0.0, (A @ coeffs)[0]))


def predict_real_entry(
    entry: dict,
    comp_fit: dict,
    net_cfg: dict,
    gather_cfg: dict,
    wrapper_overhead_s: float = 0.0,
    nics_per_node: int = 4,
    kappa: float = 1.0,
) -> dict:
    W = int(entry["world_size"])
    ranks_per_node = int(entry["ranks_per_node"])
    elem_bytes = int(entry["elem_bytes"])
    layer_in_dims = entry["layer_in_dims"]
    layer_out_dims = entry["layer_out_dims"]
    is_multinode = W > ranks_per_node

    # Parameter bytes for DDP gradient all_reduce (1 bucket for <25MB GNN weights)
    num_params = sum(f_in * f_out + f_out for f_in, f_out in zip(layer_in_dims, layer_out_dims))
    ddp_grad_bytes = num_params * elem_bytes

    ranks_per_nic = max(1, -(-ranks_per_node // max(1, nics_per_node)))
    gath_p = gather_cfg.get("clustered", {}).get("gather", {})
    scat_p = gather_cfg.get("clustered", {}).get("scatter_add", {})

    t_l_intra, bw_intra = net_cfg["intra_t_l"], net_cfg["intra_bw"]
    t_l_inter, bw_inter = net_cfg["inter_t_l"], net_cfg["inter_bw"]

    def _collective_time(intra_b: float, inter_b: float) -> float:
        if W <= 1:
            return 0.0
        return roofline_dir_time(
            intra_b, inter_b, net_cfg, is_multinode,
            nics_per_node=nics_per_node, ranks_per_node=ranks_per_node, kappa=kappa,
        )

    rank_preds = []
    for st in entry["per_rank"]:
        t_comp_s = _eval_1gpu_compute_seconds(
            comp_fit, st["n_local"], st["n_halo"], st["n_edges_local"]
        )

        t_comm_fwd_s = 0.0
        t_comm_bwd_s = 0.0
        t_gath_fwd_s = 0.0
        t_scat_bwd_s = 0.0
        t_ddp_s = 0.0

        if W > 1:
            for layer_idx, f_in in enumerate(layer_in_dims, start=1):
                # Forward HaloExchange on all layers l = 1..L
                send_b = st["send_total"] * f_in * elem_bytes
                intra_recv_b = st["intra_halo_size"] * f_in * elem_bytes
                inter_recv_b = st["inter_halo_size"] * f_in * elem_bytes
                # Bidirectional all_to_all_single bottleneck is max(send, recv) per tier
                intra_fwd_b = max(intra_recv_b, st["intra_send_size"] * f_in * elem_bytes)
                inter_fwd_b = max(inter_recv_b, st["inter_send_size"] * f_in * elem_bytes)

                t_gath_fwd_s += _gather_op_time(send_b, gath_p)
                t_comm_fwd_s += _collective_time(intra_fwd_b, inter_fwd_b)

                # Backward HaloExchange ONLY on layers l = 2..L (x^{(0)}.requires_grad == False)
                if layer_idx >= 2:
                    t_comm_bwd_s += _collective_time(intra_fwd_b, inter_fwd_b)
                    t_scat_bwd_s += _gather_op_time(send_b, scat_p)

            # DDP parameter-gradient Ring-AllReduce using the identical roofline form
            t_ddp_launch = t_l_inter if W > ranks_per_node else t_l_intra
            bw_ddp = (bw_inter / ranks_per_nic) if (W > ranks_per_node and kappa == 0.0) else (bw_inter if W > ranks_per_node else bw_intra)
            t_ddp_s = max(t_ddp_launch, (2.0 * (W - 1) / W) * ddp_grad_bytes / bw_ddp)

        t_comm_tot_s = t_comm_fwd_s + t_comm_bwd_s + t_ddp_s
        t_buf_tot_s = t_gath_fwd_s + t_scat_bwd_s
        t_step_s = t_comp_s + t_comm_tot_s + t_buf_tot_s + wrapper_overhead_s

        rank_preds.append({
            "rank": st["rank"],
            "n_local": st["n_local"],
            "n_halo": st["n_halo"],
            "n_edges_local": st["n_edges_local"],
            "T_comp_ms": t_comp_s * 1e3,
            "T_comm_fwd_ms": t_comm_fwd_s * 1e3,
            "T_comm_bwd_ms": t_comm_bwd_s * 1e3,
            "T_ddp_ms": t_ddp_s * 1e3,
            "T_comm_ms": t_comm_tot_s * 1e3,
            "T_gather_fwd_ms": t_gath_fwd_s * 1e3,
            "T_scatter_bwd_ms": t_scat_bwd_s * 1e3,
            "T_buffer_copy_ms": t_buf_tot_s * 1e3,
            "T_overhead_ms": wrapper_overhead_s * 1e3,
            "T_step_ms": t_step_s * 1e3,
        })

    # Synchronous all_to_all_single barriers each layer, so bottleneck compute + comm
    # is bounded by max-rank step time.
    bottleneck = max(rank_preds, key=lambda x: x["T_step_ms"])
    pred_ms = bottleneck["T_step_ms"]
    meas_ms = float(entry["measured_p50_ms"])
    abs_err = abs(pred_ms - meas_ms)
    rel_err = abs_err / meas_ms

    return {
        "dataset": entry["dataset"],
        "dtype": entry["dtype"],
        "world_size": W,
        "ranks_per_node": ranks_per_node,
        "partition": entry["partition"],
        "partition_sha256": entry["partition_sha256"],
        "measured_p50_ms": meas_ms,
        "measured_mean_ms": float(entry["measured_mean_ms"]),
        "predicted_step_ms": pred_ms,
        "predicted_mean_rank_ms": float(np.mean([r["T_step_ms"] for r in rank_preds])),
        "absolute_error_ms": abs_err,
        "relative_error": rel_err,
        "signed_relative_error": (pred_ms - meas_ms) / meas_ms,
        "comm_mb_per_step": float(entry["comm_mb_per_step"]),
        "bottleneck_rank": bottleneck["rank"],
        "bottleneck_breakdown_ms": {
            "T_comp_ms": bottleneck["T_comp_ms"],
            "T_comm_fwd_ms": bottleneck["T_comm_fwd_ms"],
            "T_comm_bwd_ms": bottleneck["T_comm_bwd_ms"],
            "T_ddp_ms": bottleneck["T_ddp_ms"],
            "T_comm_ms": bottleneck["T_comm_ms"],
            "T_gather_fwd_ms": bottleneck["T_gather_fwd_ms"],
            "T_scatter_bwd_ms": bottleneck["T_scatter_bwd_ms"],
            "T_buffer_copy_ms": bottleneck["T_buffer_copy_ms"],
            "T_overhead_ms": bottleneck["T_overhead_ms"],
        },
        "per_rank": rank_preds,
    }


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate 1-GPU calibrated cost model on real OGB graphs")
    p.add_argument("--primitives", type=str, default=str(_DATA_DIR / "fitted_primitives.json"))
    p.add_argument("--overhead", type=str, default=str(_DATA_DIR / "fitted_overhead.json"))
    p.add_argument("--real-compute", type=str, default=str(_DATA_DIR / "real_compute_1gpu.json"))
    p.add_argument("--partition-stats", type=str, default=str(_DATA_DIR / "cached_real_partition_stats.json"))
    p.add_argument("--pingpong-intra", type=str, default=str(_DATA_DIR / "pingpong_intra.json"))
    p.add_argument("--pingpong-inter", type=str, default=str(_DATA_DIR / "pingpong_inter.json"))
    p.add_argument("--nics-per-node", type=int, default=4)
    p.add_argument("--kappa", type=float, default=1.0)
    p.add_argument("--output", type=str, default=str(_DATA_DIR / "real_graph_validation.json"))
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.primitives) as f:
        primitives = json.load(f)
    with open(args.overhead) as f:
        overhead_data = json.load(f)
    with open(args.real_compute) as f:
        real_comp = json.load(f)
    with open(args.partition_stats) as f:
        part_stats = json.load(f)

    wrapper_overhead_s = float(overhead_data.get("overhead_seconds", 0.0))
    net_cfg = extract_roofline_net_params(primitives, args.pingpong_intra, args.pingpong_inter)
    intra_tl, intra_bw = net_cfg["intra_t_l"], net_cfg["intra_bw"]
    inter_tl, inter_bw = net_cfg["inter_t_l"], net_cfg["inter_bw"]

    results = []
    by_key = {}
    for entry in part_stats["entries"]:
        ds = entry["dataset"]
        comp_fit = real_comp["workloads"][ds]["fit"]
        res = predict_real_entry(
            entry=entry,
            comp_fit=comp_fit,
            net_cfg=net_cfg,
            gather_cfg=primitives["gather"],
            wrapper_overhead_s=wrapper_overhead_s,
            nics_per_node=args.nics_per_node,
            kappa=args.kappa,
        )
        results.append(res)
        by_key[(ds, res["world_size"], res["partition"])] = res

    # Compute held-out (W >= 2) and overall MAPEs
    all_errs = [r["relative_error"] for r in results]
    held_out_errs = [r["relative_error"] for r in results if r["world_size"] > 1]
    per_ds_summary = {}
    for ds in ("arxiv", "products", "papers100M"):
        ds_all = [r["relative_error"] for r in results if r["dataset"] == ds]
        ds_dist = [r["relative_error"] for r in results if r["dataset"] == ds and r["world_size"] > 1]
        per_ds_summary[ds] = {
            "mape_all": float(np.mean(ds_all)) if ds_all else None,
            "mape_held_out_distributed": float(np.mean(ds_dist)) if ds_dist else None,
            "calibration_wall_seconds": real_comp["workloads"][ds].get("calibration_wall_seconds"),
            "fit_r_squared": real_comp["workloads"][ds]["fit"]["r_squared"],
            "fit_in_sample_mape": real_comp["workloads"][ds]["fit"]["in_sample_mape"],
        }

    # Locality ratios (Round-Robin / METIS)
    locality_ratios = []
    for ds, ws in [("arxiv", (2, 4)), ("products", (2, 4, 8))]:
        for W in ws:
            m_r = by_key[(ds, W, "metis")]
            r_r = by_key[(ds, W, "round_robin")]
            meas_ratio = r_r["measured_p50_ms"] / m_r["measured_p50_ms"]
            pred_ratio = r_r["predicted_step_ms"] / m_r["predicted_step_ms"]
            locality_ratios.append({
                "dataset": ds,
                "world_size": W,
                "measured_rr_over_metis": meas_ratio,
                "predicted_rr_over_metis": pred_ratio,
                "ratio_relative_error": abs(pred_ratio - meas_ratio) / meas_ratio,
            })

    # Speedup / slowdown decision accuracy vs W=1
    scaling_decisions = []
    for ds, ws in [("arxiv", (2, 4)), ("products", (2, 4, 8))]:
        w1 = by_key[(ds, 1, "round_robin")]
        for W in ws:
            for part in ("metis", "round_robin"):
                cur = by_key[(ds, W, part)]
                meas_sp = w1["measured_p50_ms"] / cur["measured_p50_ms"]
                pred_sp = w1["predicted_step_ms"] / cur["predicted_step_ms"]
                scaling_decisions.append({
                    "dataset": ds,
                    "world_size": W,
                    "partition": part,
                    "measured_speedup_vs_W1": meas_sp,
                    "predicted_speedup_vs_W1": pred_sp,
                    "speedup_Beneficial_match": bool((meas_sp > 1.0) == (pred_sp > 1.0)),
                })

    summary = {
        "network_sustained_config": {
            "intra_launch_us": intra_tl * 1e6,
            "intra_sustained_64m_gbps": intra_bw / 1e9,
            "inter_launch_us": inter_tl * 1e6,
            "inter_sustained_64m_gbps": inter_bw / 1e9,
        },
        "mape_all_14_configs": float(np.mean(all_errs)),
        "mape_held_out_12_distributed_configs": float(np.mean(held_out_errs)),
        "total_1gpu_calibration_wall_seconds": real_comp.get("total_calibration_wall_seconds"),
        "per_dataset": per_ds_summary,
        "entries": results,
        "locality_ratios": locality_ratios,
        "scaling_decisions": scaling_decisions,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== 1-GPU Calibrated Real-Graph Distributed Runtime Validation (W >= 2 Held-Out) ===")
    print(
        f"{'Dataset':<10} {'W':>2} {'Partition':<11} {'Meas(ms)':>9} {'Pred(ms)':>9} "
        f"{'RelErr':>8} {'T_comp':>8} {'T_comm':>8} {'T_buf':>8}"
    )
    print("-" * 82)
    for r in results:
        bd = r["bottleneck_breakdown_ms"]
        print(
            f"{r['dataset']:<10} {r['world_size']:>2} {r['partition']:<11} "
            f"{r['measured_p50_ms']:9.2f} {r['predicted_step_ms']:9.2f} "
            f"{r['relative_error']*100:7.2f}% "
            f"{bd['T_comp_ms']:8.2f} {bd['T_comm_ms']:8.2f} {bd['T_buffer_copy_ms']:8.2f}"
        )
    print("-" * 82)
    print(
        f"Overall MAPE (14 configs): {summary['mape_all_14_configs']*100:.2f}% | "
        f"Held-out Distributed MAPE (12 configs, W >= 2): "
        f"{summary['mape_held_out_12_distributed_configs']*100:.2f}%"
    )
    for ds, s in per_ds_summary.items():
        print(
            f"  {ds:<10}: held-out W>=2 MAPE = {s['mape_held_out_distributed']*100:.2f}% "
            f"(1-GPU fit R²={s['fit_r_squared']:.4f}, calib time={s['calibration_wall_seconds']:.1f}s)"
        )
    print(f"[eval_real_graphs] Saved -> {out_path}")


if __name__ == "__main__":
    main()
