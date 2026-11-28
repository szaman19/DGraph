#!/usr/bin/env python3
"""Harvest completed GB200 experiment outputs and print ready-to-paste LaTeX
table rows matching every table in manuscript/.../Experiments.tex and main.tex.

Usage:
    python scripts/harvest_results.py
"""
import glob
import json
import os
from pathlib import Path
from typing import Optional

import numpy as np

REPO = Path(__file__).resolve().parent.parent


def _load(path: Path) -> Optional[dict]:
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


def _fmt(val: Optional[float], spec: str = ".2f", suffix: str = "") -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return r"\texttt{TBD}"
    return f"{val:{spec}}{suffix}"


def harvest_cost_model() -> None:
    print("=" * 72)
    print("1. COST MODEL (tab:gb200-cost-params, tab:cost-model-mape, Appendix)")
    print("=" * 72)
    cm_dir = REPO / "experiments" / "cost_model_benchmarks" / "data_gb200"
    prim = _load(cm_dir / "fitted_primitives.json")
    oh = _load(cm_dir / "fitted_overhead.json")
    pred = _load(cm_dir / "predictions.json")
    conc = _load(cm_dir / "concurrency.json")

    if not prim:
        print("  [pending] data_gb200/fitted_primitives.json not generated yet.\n")
        return

    net = prim.get("network", {})
    comp = prim.get("compute", {})
    gath = prim.get("gather", {})

    print("\n--- tab:gb200-cost-params ---")
    for key, label in [("gcn", "GCN"), ("gcn_spmm", "SpMM-GCN"), ("edge", "Edge")]:
        c = comp.get(key, {}).get("backward")
        if c:
            coeff_keys = [k for k in c if not k.startswith("_") and k not in ("form", "r_squared")]
            vals = ", ".join(f"{k}={c[k]:.2e}" for k in coeff_keys)
            print(f"  {label} (bwd, form={c.get('form')}, R^2={c.get('r_squared', float('nan')):.4f}): {vals}")
        else:
            print(f"  {label}: TBD")

    for mode, name in [("intra", "NVLink"), ("inter", "400G IB")]:
        n = net.get(mode)
        if n:
            lat_us = n["latency_seconds"] * 1e6
            bw_gbs = n["bandwidth_bytes_per_sec"] / 1e9
            print(f"  {name}: lat={lat_us:.2f} us / BW={bw_gbs:.1f} GB/s (R^2={n['r_squared']:.4f})")
        else:
            print(f"  {name}: TBD")

    clust = gath.get("clustered", {})
    for op, label in [("gather", "Gather (fwd)"), ("scatter_add", "Scatter-add (bwd)")]:
        g = clust.get(op)
        if g:
            print(
                f"  {label}: launch={g['launch_overhead_seconds']*1e6:.2f} us / "
                f"BW={g['bandwidth_bytes_per_sec']/1e9:.1f} GB/s (R^2={g['r_squared']:.4f})"
            )
        else:
            print(f"  {label}: TBD")

    if conc:
        meds = {}
        for m in conc.get("measurements", []):
            pr = m.get("per_rank_trials_seconds") or []
            if pr:
                meds[m["params"]["condition"]] = float(np.median(pr[0]))
        if {"intra_only", "inter_only", "concurrent"}.issubset(meds):
            ratio = meds["concurrent"] / max(meds["intra_only"], meds["inter_only"])
            print(f"  Overlap ratio T_conc/max(T_intra,T_inter) = {ratio:.3f}")
    if oh:
        print(f"  tau_oh = {oh['overhead_seconds']*1e3:.3f} ms (in-sample MAPE={oh['in_sample_mape']*100:.2f}%)")

    if pred:
        print("\n--- tab:cost-model-mape ---")
        entries = pred.get("predictions", [])
        for model_key, label in [
            ("gcn", "GCN (Gather--Scatter)"),
            ("gcn_spmm", "GCN (SpMM)"),
            ("edge", "Edge-Conditioned"),
            (None, "All Models Combined"),
        ]:
            sub = [e for e in entries if model_key is None or e["config"].get("model") == model_key]
            fit_e = [e["relative_error"] * 100 for e in sub if e["in_fit_set"]]
            held_e = [e["relative_error"] * 100 for e in sub if not e["in_fit_set"]]
            all_e = [e["relative_error"] * 100 for e in sub]
            print(
                f"{label} & {_fmt(np.mean(fit_e) if fit_e else None, '.1f', '\\%')} & "
                f"{_fmt(np.mean(held_e) if held_e else None, '.1f', '\\%')} & "
                f"{_fmt(np.mean(all_e) if all_e else None, '.1f', '\\%')} \\\\"
            )

        print("\n--- tab:appendix-e2e-validation ---")
        for e in sorted(entries, key=lambda x: (x["config"].get("model", ""), x["config"].get("world_size", 0), x["config"].get("num_vertices", 0))):
            cfg = e["config"]
            split = "Fit" if e["in_fit_set"] else "Held-out"
            print(
                f"{cfg.get('model')} & {cfg.get('world_size')} & {cfg.get('num_vertices'):,} & {split} & "
                f"{e['measured_median_seconds']*1e3:.2f} & {e['predicted_seconds']*1e3:.2f} & "
                f"{e['relative_error']*100:.1f}\\% \\\\"
            )
    print()


def harvest_ogb() -> None:
    print("=" * 72)
    print("2. OGB SCALING (tab:ogb-scaling)")
    print("=" * 72)
    res_dir = REPO / "experiments" / "OGB" / "benchmark_results"

    def parse_rep(path: Path):
        d = _load(path)
        if not d:
            return None
        tot = d["total-training-time"]
        comp = sum(v for k, v in d.items() if k.startswith("process-"))
        comm = sum(v for k, v in d.items() if k.startswith("feature-exchange-"))
        pct = 100.0 * comm / (comp + comm) if (comp + comm) > 0 else float("nan")
        return tot, pct

    for ds, prec, widths, base_ws, ws_list in [
        ("arxiv", "FP32", "$F{=}128, H{=}128$", 1, [1, 2, 4]),
        ("products", "FP32", "$F{=}100, H{=}128$", 1, [1, 2, 4, 8]),
    ]:
        base = parse_rep(res_dir / f"ogbn_{ds}-{base_ws}_timing_report.json")
        base_t = base[0] if base else None
        for ws in ws_list:
            r = parse_rep(res_dir / f"ogbn_{ds}-{ws}_timing_report.json")
            if r:
                tot, pct = r
                sp = f"{base_t / tot:.2f}$\\times$" if base_t else r"\texttt{TBD}"
                print(f"\\texttt{{ogbn-{ds}}} & Round-Robin & {ws} & {prec} / {widths} & {tot:,.1f} & {sp} & {pct:.1f}\\% \\\\")
            else:
                print(f"\\texttt{{ogbn-{ds}}} & Round-Robin & {ws} & {prec} / {widths} & \\texttt{{TBD}} & \\texttt{{TBD}} & \\texttt{{TBD}} \\\\")

    # papers100M
    legacy = parse_rep(res_dir / "ogbn_papers100M-4_fp16_hd16_fd32_timing_report.json")
    if legacy:
        print(f"\\texttt{{ogbn-papers100M}} & Round-Robin & 4 & FP16 / $F{{=}}32, H{{=}}16$ & {legacy[0]:,.1f} & 1.00$\\times$ & {legacy[1]:.1f}\\% \\\\")

    p100_base = None
    for ws in (4, 8, 16):
        for part, pname in (("round_robin", "Round-Robin"), ("block", "Block")):
            found = None
            hd_used = 128
            for hd in (128, 64):
                cand = res_dir / f"ogbn_papers100M-{ws}_{part}_fp16_hd{hd}_fd128_timing_report.json"
                r = parse_rep(cand)
                if r:
                    found = r
                    hd_used = hd
                    break
            if found:
                tot, pct = found
                if p100_base is None:
                    p100_base = tot
                sp = f"{p100_base / tot:.2f}$\\times$"
                print(f"\\texttt{{ogbn-papers100M}} & {pname} & {ws} & FP16 / $F{{=}}128, H{{=}}{hd_used}$ & {tot:,.1f} & {sp} & {pct:.1f}\\% \\\\")
            else:
                print(f"\\texttt{{ogbn-papers100M}} & {pname} & {ws} & FP16 / $F{{=}}128, H{{=}}128$ & \\texttt{{TBD}} & \\texttt{{TBD}} & \\texttt{{TBD}} \\\\")
    print()


def harvest_mag240m() -> None:
    print("=" * 72)
    print("3. MAG240M RGAT vs RGCN (tab:mag240m-rgat-vs-rgcn)")
    print("=" * 72)
    res_dir = REPO / "experiments" / "OGB-LSC" / "benchmark_results"
    rows = [
        ("rgat", "RGAT (Edge Gather/Scatter)", 128, 256, 1),
        ("rgat", "RGAT (Edge Gather/Scatter)", 128, 256, 2),
        ("rgat", "RGAT (Edge Gather/Scatter)", 16, 32, 1),
        ("rgat", "RGAT (Edge Gather/Scatter)", 16, 32, 2),
        ("rgat", "RGAT (Edge Gather/Scatter)", 16, 2, 1),
        ("rgat", "RGAT (Edge Gather/Scatter)", 16, 2, 2),
        ("rgat", "RGAT (Edge Gather/Scatter)", 16, 2, 4),
        ("rgat", "RGAT (Edge Gather/Scatter)", 16, 2, 8),
        ("rgcn", "RGCN (HaloExchange + SpMM)", 16, 2, 1),
        ("rgcn", "RGCN (HaloExchange + SpMM)", 16, 2, 2),
        ("rgcn", "RGCN (HaloExchange + SpMM)", 16, 2, 4),
        ("rgcn", "RGCN (HaloExchange + SpMM)", 16, 2, 8),
        ("rgcn", "RGCN (HaloExchange + SpMM)", 128, 256, 2),
        ("rgcn", "RGCN (HaloExchange + SpMM)", 128, 256, 4),
        ("rgcn", "RGCN (HaloExchange + SpMM)", 128, 256, 8),
    ]
    for model, label, d, h, ws in rows:
        data = _load(res_dir / f"mag240m_{model}_train_W{ws}_D{d}_H{h}.json")
        if data is None and model == "rgat":
            data = _load(res_dir / f"mag240m_train_W{ws}_D{d}_H{h}.json")
        if data is None:
            print(f"{label} & {d} / {h} & {ws} & \\texttt{{TBD}} & \\texttt{{TBD}} & \\texttt{{TBD}} & \\texttt{{TBD}} \\\\")
            continue
        m = data["measurements"][0]
        if m.get("oom"):
            print(f"{label} & {d} / {h} & {ws} & OOM & $>$198 & --- & --- \\\\")
            continue
        mem_gb = m["peak_memory_bytes"]["max"] / 1e9
        lat_ms = m["end_to_end_latency_ms"]["mean"]
        bd = m.get("phase_breakdown_ms", {})
        comm = sum((v.get("mean") or 0.0) for k, v in bd.items() if "/comm/" in k)
        comp = sum((v.get("mean") or 0.0) for k, v in bd.items() if "/compute/" in k)
        pct = 100.0 * comm / (comm + comp) if (comm + comp) > 0 else float("nan")
        print(f"{label} & {d} / {h} & {ws} & OK & {mem_gb:.1f} & {lat_ms:,.1f} & {pct:.1f}\\% \\\\")
    print()


def harvest_graphcast() -> None:
    print("=" * 72)
    print("4. GRAPHCAST L6 (tab:graphcast-scaling)")
    print("=" * 72)
    res_dir = REPO / "experiments" / "GraphCast" / "benchmark_results"
    base_p50 = None
    for ws, mode, label in [
        (1, "single", "1 (Baseline)"),
        (2, "distributed", "2"),
        (4, "distributed", "4"),
        (8, "distributed", "8 (2 nodes)"),
    ]:
        data = _load(res_dir / f"graphcast_infer_{mode}_W{ws}_L6.json")
        if not data:
            print(f"{label} & \\texttt{{TBD}} & \\texttt{{TBD}} & \\texttt{{TBD}} & \\texttt{{TBD}} & \\texttt{{TBD}} \\\\")
            continue
        m = data["measurements"][0]
        if m.get("oom"):
            print(f"{label} & OOM & OOM & --- & --- & $>$198 \\\\")
            continue
        p50 = m["end_to_end_latency_ms"]["p50"]
        p95 = m["end_to_end_latency_ms"]["p95"]
        tp = m["throughput_grid_points_per_sec"]
        mem_gb = m["peak_memory_bytes"]["max"] / 1e9
        if ws == 1:
            base_p50 = p50
        sp = f"{base_p50 / p50:.2f}$\\times$" if base_p50 else r"\texttt{TBD}"
        print(f"{label} & {p50:.1f} & {p95:.1f} & {tp:,.0f} & {sp} & {mem_gb:.2f} \\\\")
    print()


def harvest_backend_smoke() -> None:
    print("=" * 72)
    print("5. BACKEND SMOKE TEST (slurm_logs/dg-be-smoke_*.out)")
    print("=" * 72)
    logs = sorted(glob.glob(str(REPO / "slurm_logs" / "dg-be-smoke_*.out")))
    if not logs:
        print("  [pending] No dg-be-smoke_*.out logs yet.\n")
        return
    latest = Path(logs[-1])
    print(f"  Latest log: {latest.name}")
    for line in latest.read_text().splitlines():
        if any(tag in line for tag in ("[NCCL", "[NVSHMEM", "[Torch SymmMem", "Found MPI", "Found UCX", "cuda", "ucx")):
            print("  ", line)
    print()


def main() -> None:
    harvest_cost_model()
    harvest_ogb()
    harvest_mag240m()
    harvest_graphcast()
    harvest_backend_smoke()


if __name__ == "__main__":
    main()
