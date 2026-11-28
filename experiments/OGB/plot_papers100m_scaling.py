# Copyright (c) 2014-2025, Lawrence Livermore National Security, LLC.
# Produced at the Lawrence Livermore National Laboratory.
# Written by the LBANN Research Team (B. Van Essen, et al.) listed in
# the CONTRIBUTORS file. See the top-level LICENSE file for details.
#
# LLNL-CODE-697807.
# All rights reserved.
#
# SPDX-License-Identifier: (Apache-2.0)
"""Paper-quality figure for ogbn-papers100M strong scaling & forward-pass
compute vs. data-movement breakdown (Round-Robin, FP16, F=128, H=128),
matching the serif / Okabe-Ito publication style of plot_scaling_breakdown.py.

Produces:
  - benchmark_results/figures/papers100m_scaling_breakdown.{png,pdf}
"""
import json
import os
from typing import Optional, Sequence

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 12.5,
        "axes.titlesize": 14,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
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

# Okabe-Ito palette (matched to plot_scaling_breakdown.py)
TOTAL_COLOR = "#009E73"    # bluish green
COMPUTE_COLOR = "#0072B2"  # blue
COMM_COLOR = "#E69F00"     # orange

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RESULTS_DIR = os.path.join(HERE, "benchmark_results")


def compute_comm_totals(report: dict) -> tuple[float, float]:
    compute = sum(v for k, v in report.items() if k.startswith("process-"))
    comm = sum(v for k, v in report.items() if k.startswith("feature-exchange-"))
    return compute, comm


def main(
    results_dir: str = DEFAULT_RESULTS_DIR,
    fig_dir: Optional[str] = None,
    world_sizes: Sequence[int] = (4, 8, 16),
    partition: str = "round_robin",
    hidden_dims: int = 128,
    out_name: str = "papers100m_scaling_breakdown",
) -> None:
    fig_dir = fig_dir or os.path.join(results_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    world_sizes = list(world_sizes)

    rows = []
    for ws in world_sizes:
        path = os.path.join(
            results_dir,
            f"ogbn_papers100M-{ws}_{partition}_fp16_hd{hidden_dims}_fd128_timing_report.json",
        )
        if os.path.exists(path):
            with open(path) as f:
                rows.append((ws, json.load(f)))

    if not rows:
        print(
            f"[plot_papers100m_scaling] No matched papers100M ({partition}, H={hidden_dims}) reports found; skipping."
        )
        return

    ws_list = [r[0] for r in rows]
    totals = np.array([r[1]["total-training-time"] for r in rows], dtype=float)
    comp_arr = np.array([compute_comm_totals(r[1])[0] for r in rows], dtype=float)
    comm_arr = np.array([compute_comm_totals(r[1])[1] for r in rows], dtype=float)
    fwd_arr = comp_arr + comm_arr

    x = np.arange(len(ws_list))
    bar_w = 0.48

    fig, (ax_lat, ax_break) = plt.subplots(1, 2, figsize=(10.0, 4.1))

    # ---- Panel (a): End-to-End Step Latency & Speedup ---------------------
    ax_lat.bar(x, totals, width=bar_w, color=TOTAL_COLOR, edgecolor="white", zorder=3)
    base = totals[0]
    ymax_lat = float(totals.max())
    for xi, tot in zip(x, totals):
        sp = base / tot
        ax_lat.text(
            xi,
            tot + ymax_lat * 0.03,
            f"{tot:,.0f} ms\n({sp:.2f}$\\times$)",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax_lat.set_xticks(x)
    ax_lat.set_xticklabels([f"{w} GPUs" for w in ws_list])
    ax_lat.set_ylabel("Training Step Time (ms)")
    ax_lat.set_title("(a) End-to-End Strong Scaling")
    ax_lat.set_xlim(-0.55, len(ws_list) - 0.45)
    ax_lat.set_ylim(0, ymax_lat * 1.32)
    ax_lat.grid(axis="y", color="#dddddd", linewidth=0.8, zorder=0)
    ax_lat.set_axisbelow(True)
    ax_lat.spines["top"].set_visible(False)
    ax_lat.spines["right"].set_visible(False)

    # ---- Panel (b): Forward Compute vs Data Movement ----------------------
    ax_break.bar(x, comp_arr, width=bar_w, label="Compute", color=COMPUTE_COLOR, edgecolor="white", zorder=3)
    ax_break.bar(x, comm_arr, width=bar_w, bottom=comp_arr, label="Data Movement", color=COMM_COLOR, edgecolor="white", zorder=3)

    ymax_b = float(fwd_arr.max())
    for xi, cm, ft in zip(x, comm_arr, fwd_arr):
        pct = 100.0 * cm / ft if ft > 0 else 0.0
        ax_break.text(
            xi,
            ft + ymax_b * 0.03,
            f"{ft:,.0f} ms\n({pct:.1f}% comm)",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax_break.set_xticks(x)
    ax_break.set_xticklabels([f"{w} GPUs" for w in ws_list])
    ax_break.set_ylabel("Forward Pass Time (ms)")
    ax_break.set_title("(b) Forward Compute vs. Data Movement")
    ax_break.set_xlim(-0.55, len(ws_list) - 0.45)
    ax_break.set_ylim(0, ymax_b * 1.48)
    ax_break.grid(axis="y", color="#dddddd", linewidth=0.8, zorder=0)
    ax_break.set_axisbelow(True)
    ax_break.spines["top"].set_visible(False)
    ax_break.spines["right"].set_visible(False)
    ax_break.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, loc="upper right")

    fig.suptitle(
        f"DGraph GCN on OGB-Papers100M (111.1M Nodes, 1.62B Edges, FP16, F=128, H={hidden_dims})",
        fontsize=13.5,
        y=1.02,
    )
    fig.tight_layout()

    for ext in ("png", "pdf"):
        out = os.path.join(fig_dir, f"{out_name}.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"Saved {out}")
    plt.close(fig)


if __name__ == "__main__":
    fire.Fire(main)
