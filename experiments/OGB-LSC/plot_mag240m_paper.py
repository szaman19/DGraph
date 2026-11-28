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
"""Paper-quality figures for MAG240M RGAT experiments matching the serif /
Okabe-Ito publication style used in experiments/OGB/plot_scaling_breakdown.py.

Produces:
  - figures/mag240m_memory_wall.{png,pdf}
  - figures/mag240m_w4_breakdown.{png,pdf}
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 12,
        "axes.titlesize": 13.5,
        "axes.labelsize": 13.5,
        "xtick.labelsize": 11.5,
        "ytick.labelsize": 11.5,
        "legend.fontsize": 11,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": "#333333",
        "text.color": "#1a1a1a",
        "axes.labelcolor": "#1a1a1a",
        "xtick.color": "#1a1a1a",
        "ytick.color": "#1a1a1a",
    }
)

# Okabe-Ito colorblind-safe palette
COMPUTE_COLOR = "#0072B2"  # blue
COMM_COLOR = "#E69F00"  # orange
OK_COLOR = "#009E73"  # bluish green
OOM_COLOR = "#D55E00"  # vermillion
BWD_COLOR = "#56B4E9"  # sky blue
OTHER_COLOR = "#999999"  # neutral gray

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "benchmark_results")
FIG_DIR = os.path.join(HERE, "figures")

GPU_CAPACITY_GB = 197568495616 / 1e9  # NVIDIA GB200 (197.6 GB)

# Single-allocation OOM attempts from legacy CUDACachingAllocator logs (None = capacity OOM under expandable_segments)
RGAT_OOM_ROWS = [
    ("W=1\nD128/\nH256", 124675686400 / 1e9, "oom"),
    ("W=2\nD128/\nH256", 62337843200 / 1e9, "oom"),
]


def _plot_memory_wall_panel(ax, rows, title: str) -> None:
    labels = [r[0] for r in rows]
    raw_vals = [r[1] for r in rows]
    statuses = [r[2] for r in rows]
    plot_vals = [GPU_CAPACITY_GB if s == "oom" else v for v, s in zip(raw_vals, statuses)]
    x = np.arange(len(labels))

    for xi, pv, rv, st in zip(x, plot_vals, raw_vals, statuses):
        if st == "oom":
            ax.bar(
                xi,
                pv,
                width=0.62,
                facecolor="#FCE8DE",
                edgecolor=OOM_COLOR,
                hatch="///",
                linewidth=1.2,
                zorder=3,
            )
            oom_lbl = f"OOM\n+{rv:.1f} GB\nalloc" if rv is not None else "OOM\n(>197.6\nGB)"
            ax.text(
                xi,
                pv + 4.0,
                oom_lbl,
                ha="center",
                va="bottom",
                fontsize=7.8,
                color="#9E3B00",
                fontweight="bold",
            )
        else:
            ax.bar(
                xi,
                pv,
                width=0.62,
                facecolor=OK_COLOR,
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
            )
            ax.text(
                xi,
                pv + 1.8,
                f"{rv:.1f}\nGB",
                ha="center",
                va="bottom",
                fontsize=7.6,
                linespacing=0.95,
                color="#1a1a1a",
                fontweight="bold",
                bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none", alpha=0.85),
                zorder=5,
            )

    ax.axhline(
        y=GPU_CAPACITY_GB,
        color="#333333",
        linestyle="--",
        linewidth=1.4,
        zorder=4,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_ylim(0, GPU_CAPACITY_GB * 1.38)
    ax.set_title(title, fontsize=12.5, pad=8)
    ax.grid(axis="y", color="#dddddd", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _peak_gb(payload) -> float:
    pmb = payload["measurements"][0]["peak_memory_bytes"]
    val = pmb["max"] if isinstance(pmb, dict) else max(pmb)
    return val / 1e9


def plot_memory_wall(results_dir: str = RESULTS_DIR, fig_dir: str = FIG_DIR) -> None:
    os.makedirs(fig_dir, exist_ok=True)
    rgat_w4_h2 = _peak_gb(_load_mag_run(results_dir, "rgat", 4, 16, 2))
    rgat_w8_h2 = _peak_gb(_load_mag_run(results_dir, "rgat", 8, 16, 2))
    rgat_w8_h16 = _peak_gb(_load_mag_run(results_dir, "rgat", 8, 16, 16))

    rgcn_w4_h2 = _peak_gb(_load_mag_run(results_dir, "rgcn", 4, 16, 2))
    rgcn_w4_h16 = _peak_gb(_load_mag_run(results_dir, "rgcn", 4, 16, 16, "fp16"))
    rgcn_w4_h64 = _peak_gb(_load_mag_run(results_dir, "rgcn", 4, 64, 64, "fp16"))
    rgcn_w4_h128 = _peak_gb(_load_mag_run(results_dir, "rgcn", 4, 128, 128, "fp16"))

    rgcn_w8_h16 = _peak_gb(_load_mag_run(results_dir, "rgcn", 8, 16, 16, "fp16"))
    rgcn_w8_h64 = _peak_gb(_load_mag_run(results_dir, "rgcn", 8, 64, 64, "fp16"))
    rgcn_w8_h128 = _peak_gb(_load_mag_run(results_dir, "rgcn", 8, 128, 128, "fp16"))
    rgcn_w8_h256 = _peak_gb(_load_mag_run(results_dir, "rgcn", 8, 128, 256, "fp16"))

    rgat_rows = RGAT_OOM_ROWS + [
        ("W=4\nD16/\nH2", rgat_w4_h2, "ok"),
        ("W=4\nD16/\nH16", None, "oom"),
        ("W=8\nD16/\nH2", rgat_w8_h2, "ok"),
        ("W=8\nD16/\nH16", rgat_w8_h16, "ok"),
        ("W=8\nD32/\nH32", None, "oom"),
        ("W=8\nD128/\nH128", None, "oom"),
    ]
    rgcn_rows = [
        ("W=1\nD128/\nH128*", None, "oom"),
        ("W=2\nD128/\nH128*", None, "oom"),
        ("W=4\nD16/\nH2*", rgcn_w4_h2, "ok"),
        ("W=4\nD16/\nH16", rgcn_w4_h16, "ok"),
        ("W=4\nD64/\nH64", rgcn_w4_h64, "ok"),
        ("W=4\nD128/\nH128", rgcn_w4_h128, "ok"),
        ("W=4\nD128/\nH256", None, "oom"),
        ("W=8\nD16/\nH16", rgcn_w8_h16, "ok"),
        ("W=8\nD64/\nH64", rgcn_w8_h64, "ok"),
        ("W=8\nD128/\nH128", rgcn_w8_h128, "ok"),
        ("W=8\nD128/\nH256", rgcn_w8_h256, "ok"),
    ]

    fig, (ax_rgat, ax_rgcn) = plt.subplots(
        1, 2, figsize=(15.4, 5.2), gridspec_kw={"width_ratios": [len(rgat_rows), len(rgcn_rows)]}
    )

    _plot_memory_wall_panel(ax_rgat, rgat_rows, "(a) RGAT (Edge-Level Gather/Scatter, FP32)")
    _plot_memory_wall_panel(ax_rgcn, rgcn_rows, "(b) RGCN (Aggregate-then-Transform + Cached CSR, FP16)")
    ax_rgat.set_ylabel("GPU Memory (GB)")

    legend_elems = [
        Patch(
            facecolor="#FCE8DE",
            edgecolor=OOM_COLOR,
            hatch="///",
            linewidth=1.2,
            label="OOM (exceeds 197.6 GB ceiling)",
        ),
        Patch(facecolor=OK_COLOR, edgecolor="white", label="Completed run (measured peak GPU memory)"),
        Line2D([0], [0], color="#333333", linestyle="--", linewidth=1.4, label=f"GB200 HBM3e Capacity ({GPU_CAPACITY_GB:.1f} GB)"),
    ]
    fig.suptitle(
        "MAG240M Full-Graph Memory Wall Across World Sizes and Hidden Widths",
        fontsize=14,
        y=0.99,
    )
    fig.legend(
        handles=legend_elems,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#dddddd",
        fontsize=9.8,
        handlelength=1.8,
        columnspacing=1.2,
    )
    fig.text(
        0.5,
        0.01,
        "*RGCN W=4 D16/H2 is FP32 (pre-FP16 baseline); all other RGCN FP16 bars use Aggregate-then-Transform + PrecomputedTransposeSpMM + cached CSR.",
        ha="center",
        va="bottom",
        fontsize=9.0,
        style="italic",
        color="#444444",
    )

    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.85])
    for ext in ("png", "pdf"):
        out = os.path.join(fig_dir, f"mag240m_memory_wall.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"Saved {out}")
    plt.close(fig)


def plot_w4_breakdown() -> None:
    json_path = os.path.join(RESULTS_DIR, "mag240m_train_W4_D16_H2.json")
    with open(json_path) as f:
        payload = json.load(f)
    m = payload["measurements"][0]
    bd = m["phase_breakdown_ms"]

    total_ms = m["end_to_end_latency_ms"]["mean"]
    fwd_ms = m["forward_latency_ms"]["mean"]
    bwd_ms = m["backward_latency_ms"]["mean"]
    opt_ms = m["optimizer_step_latency_ms"]["mean"]

    fwd_comm_ms = sum(v["mean"] for k, v in bd.items() if "/comm/" in k)
    fwd_comp_ms = sum(v["mean"] for k, v in bd.items() if "/compute/" in k)
    fwd_other_ms = max(0.0, fwd_ms - fwd_comm_ms - fwd_comp_ms)

    # Aggregate forward operations across the 2 layers
    op_totals = {
        "Gather Dest (comm)": 0.0,
        "Scatter Out (comm)": 0.0,
        "Scatter Denom (comm)": 0.0,
        "Gather Src (comm)": 0.0,
        "Gather Denom (comm)": 0.0,
        "All Local Compute": 0.0,
    }
    for k, v in bd.items():
        val = v["mean"]
        if k.endswith("/comm/gather_dest"):
            op_totals["Gather Dest (comm)"] += val
        elif k.endswith("/comm/scatter_out"):
            op_totals["Scatter Out (comm)"] += val
        elif k.endswith("/comm/scatter_denom"):
            op_totals["Scatter Denom (comm)"] += val
        elif k.endswith("/comm/gather_src"):
            op_totals["Gather Src (comm)"] += val
        elif k.endswith("/comm/gather_denom"):
            op_totals["Gather Denom (comm)"] += val
        elif "/compute/" in k:
            op_totals["All Local Compute"] += val

    fig, (ax_step, ax_ops) = plt.subplots(
        1, 2, figsize=(11.4, 4.2), gridspec_kw={"width_ratios": [1.05, 1.35]}
    )

    # Panel (a): Full train-step breakdown (horizontal stacked + labeled bars)
    stages = [
        ("Forward Comm.", fwd_comm_ms, COMM_COLOR),
        ("Backward Pass", bwd_ms, BWD_COLOR),
        ("Fwd. Overhead/MLP", fwd_other_ms, OTHER_COLOR),
        ("Forward Compute", fwd_comp_ms, COMPUTE_COLOR),
        ("Optimizer Step", opt_ms, OK_COLOR),
    ]
    y_pos = np.arange(len(stages))
    vals = [s[1] for s in stages]
    cols = [s[2] for s in stages]
    ax_step.barh(y_pos, vals, height=0.58, color=cols, edgecolor="white", zorder=3)
    ax_step.set_yticks(y_pos)
    ax_step.set_yticklabels([s[0] for s in stages])
    ax_step.invert_yaxis()
    ax_step.set_xlabel("Mean Time per Train Step (ms)")
    ax_step.set_title(f"(a) Train-Step Breakdown ({total_ms/1e3:.2f} s total)")
    ax_step.set_xlim(0, max(vals) * 1.52)
    ax_step.grid(axis="x", color="#dddddd", linewidth=0.8, zorder=0)
    ax_step.set_axisbelow(True)
    ax_step.spines["top"].set_visible(False)
    ax_step.spines["right"].set_visible(False)
    for yi, v in zip(y_pos, vals):
        pct = 100.0 * v / total_ms
        ax_step.text(
            v + max(vals) * 0.02,
            yi,
            f"{v:,.0f} ms ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=10,
        )

    # Panel (b): Forward-pass primitive breakdown (2 layers summed)
    op_names = list(op_totals.keys())
    op_vals = list(op_totals.values())
    op_colors = [
        COMM_COLOR if "(comm)" in name else COMPUTE_COLOR for name in op_names
    ]
    tracked_fwd = sum(op_vals)
    y2 = np.arange(len(op_names))
    ax_ops.barh(y2, op_vals, height=0.58, color=op_colors, edgecolor="white", zorder=3)
    ax_ops.set_yticks(y2)
    ax_ops.set_yticklabels(op_names)
    ax_ops.invert_yaxis()
    ax_ops.set_xlabel("Mean Forward Time Across 2 Layers (ms)")
    ax_ops.set_title("(b) Forward Primitives (97.2% Comm. vs. 2.8% Compute)")
    ax_ops.set_xlim(0, max(op_vals) * 1.35)
    ax_ops.grid(axis="x", color="#dddddd", linewidth=0.8, zorder=0)
    ax_ops.set_axisbelow(True)
    ax_ops.spines["top"].set_visible(False)
    ax_ops.spines["right"].set_visible(False)
    for yi, v in zip(y2, op_vals):
        pct = 100.0 * v / tracked_fwd
        ax_ops.text(
            v + max(op_vals) * 0.02,
            yi,
            f"{v:,.0f} ms ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=10,
        )

    fig.suptitle(
        "MAG240M RGAT on 4 GB200 GPUs (D=16, H=2, 126.5 GB Peak Memory)",
        fontsize=14,
        y=1.02,
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        out = os.path.join(FIG_DIR, f"mag240m_w4_breakdown.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"Saved {out}")
    plt.close(fig)


def _load_mag_run(results_dir: str, model: str, ws: int, d: int, h: int, dtype: str = "fp32"):
    """Load a MAG240M benchmark JSON, handling legacy and dtype-suffixed naming."""
    suffix = f"_{dtype}" if dtype and dtype != "fp32" else ""
    candidates = [
        f"mag240m_{model}_train_W{ws}_D{d}_H{h}{suffix}.json",
    ]
    if model == "rgat" and not suffix:
        candidates.append(f"mag240m_train_W{ws}_D{d}_H{h}.json")
    for name in candidates:
        path = os.path.join(results_dir, name)
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
    return None


def _extract_phase_parts(m: dict):
    e2e = m["end_to_end_latency_ms"]["mean"]
    bd = m.get("phase_breakdown_ms", {})
    c_ms = sum((v.get("mean") or 0.0) for k, v in bd.items() if "/comm/" in k)
    k_ms = sum((v.get("mean") or 0.0) for k, v in bd.items() if "/compute/" in k)
    b_ms = max(0.0, e2e - c_ms - k_ms)
    return k_ms, c_ms, b_ms, e2e


def plot_rgcn_vs_rgat(results_dir: str = RESULTS_DIR, fig_dir: str = FIG_DIR) -> None:
    """Two-panel realistic-width RGCN (FP16) scaling & RGAT comparison:
    (a) Train-step latency & phase breakdown across widths D/H for W=4 and W=8;
    (b) Per-GPU peak memory comparing RGAT (W=8 FP32) vs RGCN (W=4, W=8 FP16).
    """
    widths = [(16, 16), (32, 32), (64, 64), (128, 128), (128, 256)]
    width_labels = [f"D{d}/H{h}" for d, h in widths]

    # Collect W=4 and W=8 RGCN FP16 runs
    w8_rows = []
    w4_map = {}
    for d, h in widths:
        p8 = _load_mag_run(results_dir, "rgcn", 8, d, h, "fp16")
        if p8 and not p8["measurements"][0].get("oom"):
            w8_rows.append((d, h, p8["measurements"][0]))
        p4 = _load_mag_run(results_dir, "rgcn", 4, d, h, "fp16")
        if p4 and not p4["measurements"][0].get("oom"):
            w4_map[(d, h)] = p4["measurements"][0]

    rgat_w8_16 = _load_mag_run(results_dir, "rgat", 8, 16, 16, "fp32")

    if not w8_rows:
        print(
            f"[plot_mag240m_paper] No feasible RGCN FP16 result JSONs found in {results_dir}; "
            "skipping mag240m_rgcn_scaling."
        )
        return

    # Panel (a): show W=4 vs W=8 for 16/16, 32/32, 64/64 and W=8 for 128/128, 128/256
    # (W=4 D=128/H=128 runs near capacity at 193.3 GB -> 20,040 ms defrag thrashing; shown in Panel (b))
    lat_entries = []
    for d, h, m8 in w8_rows:
        if (d, h) in w4_map and (d, h) != (128, 128):
            lat_entries.append((f"W4\nD{d}/H{h}", w4_map[(d, h)], 4))
        lat_entries.append((f"W8\nD{d}/H{h}", m8, 8))

    x_a = np.arange(len(lat_entries))
    bar_w = 0.56
    fwd_comp, fwd_comm, bwd_opt, totals, fwd_totals = [], [], [], [], []
    for _, m, _ in lat_entries:
        k_ms, c_ms, b_ms, e2e = _extract_phase_parts(m)
        fwd_comp.append(k_ms)
        fwd_comm.append(c_ms)
        bwd_opt.append(b_ms)
        totals.append(e2e)
        fwd_totals.append(m["forward_latency_ms"]["mean"])

    fwd_comp = np.array(fwd_comp)
    fwd_comm = np.array(fwd_comm)
    bwd_opt = np.array(bwd_opt)
    totals = np.array(totals)
    fwd_totals = np.array(fwd_totals)

    fig, (ax_lat, ax_mem) = plt.subplots(1, 2, figsize=(13.8, 5.1))

    # ---- Panel (a): Stacked Step Latency Breakdown -------------------------
    ax_lat.bar(x_a, fwd_comp, width=bar_w, color=COMPUTE_COLOR, edgecolor="white", label="Fwd. Compute", zorder=3)
    ax_lat.bar(x_a, fwd_comm, width=bar_w, bottom=fwd_comp, color=COMM_COLOR, edgecolor="white", label="Fwd. HaloExchange", zorder=3)
    ax_lat.bar(x_a, bwd_opt, width=bar_w, bottom=fwd_comp + fwd_comm, color=BWD_COLOR, edgecolor="white", label="Backward + Opt.", zorder=3)

    ymax_lat = float(totals.max())
    for xi, tot, c_ms, f_ms in zip(x_a, totals, fwd_comm, fwd_totals):
        cp = 100.0 * c_ms / f_ms if f_ms > 0 else 0.0
        tag = f"{tot:,.0f} ms\n({cp:.1f}% fwd)"
        ax_lat.text(xi, tot + ymax_lat * 0.025, tag, ha="center", va="bottom", fontsize=7.6)

    # Callout comparing RGAT W=8 D16/H16 vs RGCN W=8 D16/H16
    if rgat_w8_16 and not rgat_w8_16["measurements"][0].get("oom"):
        m_rgat = rgat_w8_16["measurements"][0]
        rgat_e2e = m_rgat["end_to_end_latency_ms"]["mean"]
        rgcn_e2e = w8_rows[0][2]["end_to_end_latency_ms"]["mean"]
        speedup = rgat_e2e / rgcn_e2e
        rgat_c = sum((v.get("mean") or 0.0) for k, v in m_rgat.get("phase_breakdown_ms", {}).items() if "/comm/" in k)
        rgat_f = m_rgat["forward_latency_ms"]["mean"]
        ax_lat.text(
            0.03,
            0.96,
            f"Baseline RGAT W=8 D16/H16 (FP32):\n"
            f"{rgat_e2e:,.0f} ms/step ({100*rgat_c/rgat_f:.1f}% fwd comm)\n"
            f"→ RGCN FP16 is {speedup:.1f}$\\times$ faster; RGAT OOMs at H=32,128",
            transform=ax_lat.transAxes,
            va="top",
            ha="left",
            fontsize=8.4,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF8EE", edgecolor=COMM_COLOR, linewidth=1.0),
        )

    ax_lat.set_xticks(x_a)
    ax_lat.set_xticklabels([e[0] for e in lat_entries], fontsize=8.4)
    ax_lat.set_ylabel("Mean Train-Step Time (ms)")
    ax_lat.set_title("(a) RGCN (FP16) Step Latency Across Realistic Widths")
    ax_lat.set_xlim(-0.6, len(lat_entries) - 0.4)
    ax_lat.set_ylim(0, ymax_lat * 1.40)
    ax_lat.grid(axis="y", color="#dddddd", linewidth=0.8, zorder=0)
    ax_lat.set_axisbelow(True)
    ax_lat.spines["top"].set_visible(False)
    ax_lat.spines["right"].set_visible(False)
    ax_lat.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.92, loc="upper right", fontsize=8.6)

    # ---- Panel (b): Per-GPU Peak Memory across Widths (RGAT vs RGCN) ------
    x_b = np.arange(len(widths))
    gw = 0.26

    def _series_vals(model, ws, dtype):
        vals, ooms = [], []
        for d, h in widths:
            p = _load_mag_run(results_dir, model, ws, d, h, dtype)
            if p is None:
                vals.append(None)
                ooms.append(None)
            elif p["measurements"][0].get("oom"):
                vals.append(GPU_CAPACITY_GB)
                ooms.append(True)
            else:
                vals.append(_peak_gb(p))
                ooms.append(False)
        return vals, ooms

    rgat8_v, rgat8_o = _series_vals("rgat", 8, "fp32")
    rgcn4_v, rgcn4_o = _series_vals("rgcn", 4, "fp16")
    rgcn8_v, rgcn8_o = _series_vals("rgcn", 8, "fp16")

    ax_mem.axhline(
        y=GPU_CAPACITY_GB,
        color="#333333",
        linestyle="--",
        linewidth=1.3,
        zorder=2,
        label=f"GB200 Capacity ({GPU_CAPACITY_GB:.1f} GB)",
    )

    series = [
        (-gw, rgat8_v, rgat8_o, "#D55E00", "RGAT W=8 (FP32)"),
        (0.0, rgcn4_v, rgcn4_o, "#56B4E9", "RGCN W=4 (FP16)"),
        (gw, rgcn8_v, rgcn8_o, OK_COLOR, "RGCN W=8 (FP16)"),
    ]
    for offset, vals, ooms, col, lbl in series:
        for xi, v, is_oom in zip(x_b, vals, ooms):
            if v is None:
                continue
            if is_oom:
                ax_mem.bar(
                    xi + offset,
                    v,
                    width=gw * 0.92,
                    facecolor="#FCE8DE",
                    edgecolor=col,
                    hatch="///",
                    linewidth=1.1,
                    zorder=3,
                )
                ax_mem.text(xi + offset, v + 3.0, "OOM", ha="center", va="bottom", fontsize=7.2, color="#9E3B00", fontweight="bold", rotation=90)
            else:
                ax_mem.bar(
                    xi + offset,
                    v,
                    width=gw * 0.92,
                    color=col,
                    edgecolor="white",
                    linewidth=0.6,
                    zorder=3,
                    label=lbl if xi == 0 else None,
                )
                ax_mem.text(xi + offset, v + 3.0, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax_mem.set_xticks(x_b)
    ax_mem.set_xticklabels(width_labels, fontsize=9.2)
    ax_mem.set_ylabel("Peak GPU Memory per Rank (GB)")
    ax_mem.set_title("(b) Per-GPU Peak Memory vs. Width (OOM = Exceeds 197.6 GB)")
    ax_mem.set_xlim(-0.55, len(widths) - 0.45)
    ax_mem.set_ylim(0, GPU_CAPACITY_GB * 1.44)
    ax_mem.grid(axis="y", color="#dddddd", linewidth=0.8, zorder=0)
    ax_mem.set_axisbelow(True)
    ax_mem.spines["top"].set_visible(False)
    ax_mem.spines["right"].set_visible(False)
    ax_mem.legend(frameon=True, facecolor="white", edgecolor="#dddddd", loc="upper left", ncol=2, fontsize=8.2)

    fig.suptitle(
        "MAG240M Full-Graph Scaling at Realistic Widths: Aggregate-then-Transform RGCN (FP16) vs. RGAT",
        fontsize=13.5,
        y=1.01,
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        out = os.path.join(fig_dir, f"mag240m_rgcn_scaling.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"Saved {out}")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Plot MAG240M paper figures")
    p.add_argument("--fig_dir", type=str, default=FIG_DIR)
    p.add_argument(
        "--only",
        choices=["all", "memory_wall", "w4_breakdown", "rgcn_scaling"],
        default="all",
    )
    args = p.parse_args()
    os.makedirs(args.fig_dir, exist_ok=True)
    if args.only in ("all", "memory_wall"):
        plot_memory_wall(fig_dir=args.fig_dir)
    if args.only in ("all", "w4_breakdown"):
        plot_w4_breakdown()
    if args.only in ("all", "rgcn_scaling"):
        plot_rgcn_vs_rgat(fig_dir=args.fig_dir)
