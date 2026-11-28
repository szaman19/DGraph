# Copyright (c) 2014-2024, Lawrence Livermore National Security, LLC.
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
"""
Paper-quality figure: DGraph GCN scaling and compute/communication breakdown
on an OGB dataset, from experiments/OGB/benchmark_results/*_timing_report.json.

Usage:
    python plot_scaling_breakdown.py --dataset=products \
        --node_count=2449029 --edge_count=61859140
    python plot_scaling_breakdown.py --dataset=papers100M \
        --node_count=111059956 --edge_count=1615685872 \
        --world_sizes="[2,4]"
"""

import json
import os
from typing import Optional, Sequence

import fire
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Style: serif fonts, colorblind-safe palette (Okabe & Ito, 2008), editable
# text in vector output (fonttype 42 embeds real glyphs, not paths).
# ---------------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 13,
        "axes.titlesize": 15,
        "axes.labelsize": 15,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.fontsize": 12,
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

COMPUTE_COLOR = "#0072B2"  # blue
COMM_COLOR = "#E69F00"  # orange
IDEAL_COLOR = "#999999"  # neutral gray
ACTUAL_COLOR = "#009E73"  # bluish green
OOM_COLOR = "#D55E00"  # vermillion

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "benchmark_results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")

DATASET_DISPLAY_NAME = {
    "arxiv": "OGB-Arxiv",
    "products": "OGB-Products",
    "papers100M": "OGB-Papers100M",
}


def compute_comm_totals(report):
    compute = sum(v for k, v in report.items() if k.startswith("process-"))
    comm = sum(v for k, v in report.items() if k.startswith("feature-exchange-"))
    return compute, comm


def human_count(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def _load_report(
    dataset: str,
    ws: int,
    results_dir: str,
    timers_dir: Optional[str] = None,
    partition: str = "round_robin",
    dtype: str = "fp32",
    stat: str = "p50",
) -> Optional[dict]:
    if timers_dir is not None:
        tpath = os.path.join(
            timers_dir, f"dgraph_{dataset}_{partition}_W{ws}_{dtype}_timers.json"
        )
        if not os.path.exists(tpath):
            return None
        with open(tpath) as f:
            payload = json.load(f)
        if payload.get("oom"):
            return None
        key = f"{stat}_ms"
        total = payload["timing"].get(key)
        inner = payload.get("inner_timers_ms") or {}
        if total is None or not inner:
            return None
        report = {"total-training-time": float(total)}
        for k, v in inner.items():
            if v.get(key) is not None:
                report[k] = float(v[key])
        return report

    path = os.path.join(results_dir, f"ogbn_{dataset}-{ws}_timing_report.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def main(
    dataset: str = "products",
    node_count: Optional[int] = None,
    edge_count: Optional[int] = None,
    world_sizes: Sequence[int] = (1, 2, 4),
    out_name: Optional[str] = None,
    fig_dir: Optional[str] = None,
    refactored_from_ws: Optional[int] = None,
    timers_dir: Optional[str] = None,
    partition: str = "round_robin",
    dtype: str = "fp32",
    stat: str = "p50",
):
    out_dir = fig_dir or FIG_DIR
    os.makedirs(out_dir, exist_ok=True)
    world_sizes = list(world_sizes)

    reports = {}
    missing = []
    for ws in world_sizes:
        rep = _load_report(
            dataset=dataset,
            ws=ws,
            results_dir=RESULTS_DIR,
            timers_dir=timers_dir,
            partition=partition,
            dtype=dtype,
            stat=stat,
        )
        if rep is not None:
            reports[ws] = rep
        else:
            missing.append(ws)

    if not reports:
        raise FileNotFoundError(
            f"No timing reports found for dataset={dataset!r} in {RESULTS_DIR}"
        )

    present_ws = [ws for ws in world_sizes if ws in reports]
    baseline_ws = present_ws[0]

    total_time = np.array([reports[ws]["total-training-time"] for ws in present_ws])
    compute_time = np.array(
        [compute_comm_totals(reports[ws])[0] for ws in present_ws]
    )
    comm_time = np.array([compute_comm_totals(reports[ws])[1] for ws in present_ws])

    speedup = total_time[baseline_ws == np.array(present_ws)][0] / total_time
    ideal_speedup = np.array(present_ws, dtype=float) / baseline_ws

    fig, (ax_scale, ax_break) = plt.subplots(1, 2, figsize=(9.5, 4.0))

    # ---- Panel (a): scaling ------------------------------------------------
    # x-axis spans every requested world size (including missing/OOM ones) so
    # gaps in the sweep are visible rather than silently compressed away.
    all_x = np.arange(len(world_sizes))
    present_x = [world_sizes.index(ws) for ws in present_ws]
    pre_idx = [
        i for i, ws in enumerate(present_ws)
        if refactored_from_ws is None or ws < refactored_from_ws
    ]
    post_idx = [
        i for i, ws in enumerate(present_ws)
        if refactored_from_ws is not None and ws >= refactored_from_ws
    ]

    ax_scale.plot(
        all_x,
        np.array(world_sizes, dtype=float) / baseline_ws,
        linestyle="--",
        color=IDEAL_COLOR,
        linewidth=1.6,
        label="Ideal Speedup",
        zorder=2,
    )
    if pre_idx:
        ax_scale.plot(
            [present_x[i] for i in pre_idx],
            speedup[pre_idx],
            linestyle="-",
            color=ACTUAL_COLOR,
            marker="o",
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=1.0,
            linewidth=2.0,
            label="DGraph GCN",
            zorder=3,
        )
    y_top = max((world_sizes[-1] / baseline_ws), speedup.max() if len(speedup) else 1.0)
    for i in pre_idx:
        xi = present_x[i]
        s = speedup[i]
        t = total_time[i]
        t_str = f"{t:.1f} ms" if t < 100 else f"{t:,.0f} ms"
        if xi == 0 and y_top > 5:
            ax_scale.annotate(
                f"{s:.2f}$\\times$\n({t_str})",
                (xi, s),
                textcoords="offset points",
                xytext=(2, 22),
                ha="center",
                va="bottom",
                fontsize=9.5,
                arrowprops=dict(arrowstyle="-", color="#666666", lw=0.8),
            )
        elif s < 1.8 and y_top > 5:
            ax_scale.annotate(
                f"{s:.2f}$\\times$\n({t_str})",
                (xi, s),
                textcoords="offset points",
                xytext=(4, -4),
                ha="center",
                va="top",
                fontsize=9.5,
            )
        else:
            ax_scale.annotate(
                f"{s:.2f}$\\times$\n({t_str})",
                (xi, s),
                textcoords="offset points",
                xytext=(0, -8),
                ha="center",
                va="top",
                fontsize=9.5,
            )
    if post_idx:
        split_x = present_x[post_idx[0]] - 0.5
        ax_scale.axvline(x=split_x, linestyle=":", color="#666666", linewidth=1.3, zorder=2)
        for i in post_idx:
            xi = present_x[i]
            ws = present_ws[i]
            t = total_time[i]
            ax_scale.text(
                xi + 0.15,
                3.2,
                f"W={ws}: {t:.1f} ms/step\n"
                "(Precomputed-\n"
                "TransposeSpMM;\n"
                "refactored codebase,\n"
                f"not comparable\nto W=1\u2013{present_ws[pre_idx[-1]]})",
                ha="center",
                va="center",
                fontsize=7.8,
                color="#1a1a1a",
                bbox=dict(
                    boxstyle="round,pad=0.3",
                    facecolor="#f7f7f7",
                    edgecolor="#666666",
                    linewidth=0.9,
                ),
                zorder=4,
            )
    for ws in missing:
        xi = world_sizes.index(ws)
        ideal_y = ws / baseline_ws
        ax_scale.plot(
            xi, ideal_y, marker="x", color=OOM_COLOR, markersize=10, markeredgewidth=2.5, zorder=4
        )
        ax_scale.annotate(
            "OOM",
            (xi, ideal_y),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=11,
            color=OOM_COLOR,
        )

    ax_scale.set_xticks(all_x)
    ax_scale.set_xticklabels([str(ws) for ws in world_sizes])
    ax_scale.set_xlim(-0.55, len(world_sizes) - (0.08 if post_idx else 0.45))
    ax_scale.set_xlabel("Number of GPUs")
    ax_scale.set_ylabel("Speedup")
    # ax_scale.set_title("(a) Training Time Scaling")
    ax_scale.set_ylim(0, y_top * 1.25)
    ax_scale.grid(axis="y", color="#dddddd", linewidth=0.8, zorder=0)
    ax_scale.set_axisbelow(True)
    ax_scale.spines["top"].set_visible(False)
    ax_scale.spines["right"].set_visible(False)
    ax_scale.legend(frameon=False, loc="upper left")

    # ---- Panel (b): compute / communication breakdown ---------------------
    bar_width = 0.55
    if pre_idx:
        ax_break.bar(
            [present_x[i] for i in pre_idx],
            compute_time[pre_idx],
            bar_width,
            label="Compute",
            color=COMPUTE_COLOR,
            zorder=3,
        )
        ax_break.bar(
            [present_x[i] for i in pre_idx],
            comm_time[pre_idx],
            bar_width,
            bottom=compute_time[pre_idx],
            label="Data Movement",
            color=COMM_COLOR,
            zorder=3,
        )
    if post_idx:
        ax_break.bar(
            [present_x[i] for i in post_idx],
            compute_time[post_idx],
            bar_width,
            color=COMPUTE_COLOR,
            hatch="//",
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        ax_break.bar(
            [present_x[i] for i in post_idx],
            comm_time[post_idx],
            bar_width,
            bottom=compute_time[post_idx],
            color=COMM_COLOR,
            hatch="//",
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        split_x = present_x[post_idx[0]] - 0.5
        ax_break.axvline(x=split_x, linestyle=":", color="#666666", linewidth=1.3, zorder=2)

    fwd_total = compute_time + comm_time
    for xi, m, ft in zip(present_x, comm_time, fwd_total):
        comm_pct = 100.0 * m / ft
        ax_break.annotate(
            f"{comm_pct:.1f}%",
            (xi, ft),
            textcoords="offset points",
            xytext=(0, 4),
            ha="center",
            fontsize=10.5,
        )
    if post_idx and pre_idx:
        y_reg = fwd_total.max() * 1.03
        ax_break.text(
            1.4,
            y_reg,
            "Pre-refactor",
            ha="center",
            va="bottom",
            fontsize=9.2,
            style="italic",
            color="#444444",
        )
        ax_break.text(
            float(np.mean([present_x[i] for i in post_idx])),
            y_reg,
            "Refactored\nSpMM",
            ha="center",
            va="bottom",
            fontsize=9.2,
            style="italic",
            color="#444444",
        )
    for ws in missing:
        xi = world_sizes.index(ws)
        ax_break.annotate(
            "OOM",
            (xi, 0),
            textcoords="offset points",
            xytext=(0, 6),
            ha="center",
            fontsize=11,
            color=OOM_COLOR,
        )

    ax_break.set_xticks(all_x)
    ax_break.set_xticklabels([str(ws) for ws in world_sizes])
    ax_break.set_xlabel("Number of GPUs")
    ax_break.set_ylabel("Forward Pass Time (ms)")
    # ax_break.set_title("(b) Compute / Communication Breakdown")
    ax_break.set_ylim(0, fwd_total.max() * 1.42 if len(fwd_total) else 1.0)
    ax_break.grid(axis="y", color="#dddddd", linewidth=0.8, zorder=0)
    ax_break.set_axisbelow(True)
    ax_break.spines["top"].set_visible(False)
    ax_break.spines["right"].set_visible(False)
    ax_break.legend(
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.9,
        loc="upper center",
        ncol=2,
        fontsize=11,
        handlelength=1.4,
        borderpad=0.35,
    )

    display_name = DATASET_DISPLAY_NAME.get(dataset, f"OGB-{dataset.capitalize()}")
    size_bits = []
    if node_count is not None:
        size_bits.append(f"{human_count(node_count)} Nodes")
    if edge_count is not None:
        size_bits.append(f"{human_count(edge_count)} Edges")
    size_str = f" ({', '.join(size_bits)})" if size_bits else ""
    fig.suptitle(
        f"DGraph GCN on {display_name}{size_str}",
        fontsize=15,
        y=1.02,
    )
    fig.tight_layout()

    stem = out_name or f"{dataset}_scaling_breakdown"
    png_path = os.path.join(out_dir, f"{stem}.png")
    pdf_path = os.path.join(out_dir, f"{stem}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"Saved {png_path}")
    print(f"Saved {pdf_path}")


if __name__ == "__main__":
    fire.Fire(main)
