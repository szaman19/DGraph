# Copyright (c) 2014-2025, Lawrence Livermore National Security, LLC.
# Produced at the Lawrence Livermore National Laboratory.
# Written by the LBANN Research Team (B. Van Essen, et al.) listed in
# the CONTRIBUTORS file. See the top-level LICENSE file for details.
#
# LLNL-CODE-697807.
# All rights reserved.
#
# SPDX-License-Identifier: (Apache-2.0)
"""Paper-quality GraphCast L6 distributed inference figures matching the serif /
Okabe-Ito publication style of the OGB and MAG240M plots.

Produces:
  - figures/graphcast-scaling.{png,pdf}
  - figures/graphcast-breakdown.{png,pdf}

Usage:
    python plot_graphcast_paper.py --results_dir=benchmark_results --output_dir=figures
"""
import glob
import json
import os
from typing import Optional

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

# Okabe-Ito palette
ACTUAL_COLOR = "#009E73"   # bluish green
IDEAL_COLOR = "#999999"    # gray
PHASE_SPECS = [
    ("Embed", ["model/embed"], "#56B4E9"),
    ("Encoder", ["encoder/halo_exchange", "encoder/edge_block", "encoder/node_block", "encoder/grid_mlp"], "#E69F00"),
    ("Processor", None, "#0072B2"),  # all processor/layer_*/*
    ("Decoder", ["decoder/halo_exchange", "decoder/edge_block", "decoder/node_block"], "#CC79A7"),
    ("Final Pred.", ["model/final_prediction"], "#999999"),
]

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_mesh_level(results_dir: str, mesh_level: int) -> list[dict]:
    records = []
    for path in sorted(glob.glob(os.path.join(results_dir, f"graphcast_infer_*_L{mesh_level}.json"))):
        with open(path) as f:
            payload = json.load(f)
        cfg = payload["config"]
        for m in payload["measurements"]:
            if not m.get("oom"):
                records.append({"config": cfg, "measurement": m})
    # Deduplicate by world_size (prefer 'single' for W=1, 'distributed' for W>1)
    by_ws = {}
    for r in records:
        ws = r["config"]["world_size"]
        mode = r["config"]["mode"]
        if ws not in by_ws or (ws == 1 and mode == "single") or (ws > 1 and mode == "distributed"):
            by_ws[ws] = r
    return [by_ws[w] for w in sorted(by_ws.keys())]


def plot_scaling(rows: list[dict], output_dir: str, mesh_level: int) -> None:
    ws = [r["config"]["world_size"] for r in rows]
    lat_mean = np.array([r["measurement"]["end_to_end_latency_ms"]["mean"] for r in rows], dtype=float)
    lat_std = np.array([r["measurement"]["end_to_end_latency_ms"].get("std") or 0.0 for r in rows], dtype=float)
    x = np.arange(len(ws))

    base_lat = lat_mean[0]
    speedups = base_lat / lat_mean
    ideal_lat = base_lat / (np.array(ws, dtype=float) / ws[0])

    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.plot(
        x,
        ideal_lat,
        linestyle="--",
        color=IDEAL_COLOR,
        linewidth=1.6,
        label="Ideal Linear Scaling ($T_1 / W$)",
        zorder=2,
    )
    ax.errorbar(
        x,
        lat_mean,
        yerr=lat_std,
        fmt="-o",
        color=ACTUAL_COLOR,
        markersize=7.5,
        markeredgecolor="white",
        markeredgewidth=1.0,
        linewidth=2.2,
        capsize=3,
        label="DGraph GraphCast",
        zorder=3,
    )

    ymax = float(max(lat_mean.max(), ideal_lat.max()))
    for i, (xi, yi, sp) in enumerate(zip(x, lat_mean, speedups)):
        x_off = 14 if i == 1 else 0
        y_off = 12 if i == 1 else 10
        ax.annotate(
            f"{yi:.1f} ms\n({sp:.2f}$\\times$)",
            (xi, yi),
            textcoords="offset points",
            xytext=(x_off, y_off),
            ha="center",
            fontsize=10,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([str(w) for w in ws])
    ax.set_xlabel("Number of GPUs ($W$)")
    ax.set_ylabel("Mean Inference Time (ms)")
    ax.set_title(f"GraphCast Inference Scaling (Mesh L{mesh_level})")
    ax.set_xlim(-0.35, len(ws) - 0.65)
    ax.set_ylim(0, ymax * 1.30)
    ax.grid(axis="y", color="#dddddd", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, loc="upper right")
    fig.tight_layout()

    for ext in ("png", "pdf"):
        out = os.path.join(output_dir, f"graphcast-scaling.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"Saved {out}")
    plt.close(fig)


def plot_breakdown(rows: list[dict], output_dir: str, mesh_level: int) -> None:
    ws = [r["config"]["world_size"] for r in rows]
    x = np.arange(len(ws))

    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    bottom = np.zeros(len(rows))
    halo_totals = np.zeros(len(rows))

    for i, r in enumerate(rows):
        bd = r["measurement"]["phase_breakdown_ms"]
        halo_totals[i] = sum(
            (v.get("mean") or 0.0) for k, v in bd.items() if "halo_exchange" in k
        )

    for label, fixed_keys, color in PHASE_SPECS:
        heights = []
        for r in rows:
            bd = r["measurement"]["phase_breakdown_ms"]
            if fixed_keys is not None:
                keys = fixed_keys
            else:
                keys = [k for k in bd if k.startswith("processor/layer_")]
            heights.append(sum((bd.get(k) or {}).get("mean") or 0.0 for k in keys))
        h_arr = np.array(heights)
        ax.bar(x, h_arr, width=0.55, bottom=bottom, color=color, label=label, edgecolor="white", linewidth=0.6, zorder=3)
        bottom += h_arr

    ymax = float(bottom.max()) if len(bottom) else 1.0
    for xi, tot, hl in zip(x, bottom, halo_totals):
        pct = 100.0 * hl / tot if tot > 0 else 0.0
        ax.text(
            xi,
            tot + ymax * 0.02,
            f"{tot:.1f} ms\n({pct:.1f}% halo)",
            ha="center",
            va="bottom",
            fontsize=9.5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([str(w) for w in ws])
    ax.set_xlabel("Number of GPUs ($W$)")
    ax.set_ylabel("Mean Inference Time (ms)")
    ax.set_title(f"GraphCast Phase Breakdown (Mesh L{mesh_level})")
    ax.set_ylim(0, ymax * 1.40)
    ax.grid(axis="y", color="#dddddd", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.9,
        loc="upper right",
        ncol=2,
        fontsize=9.5,
    )
    fig.tight_layout()

    for ext in ("png", "pdf"):
        out = os.path.join(output_dir, f"graphcast-breakdown.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"Saved {out}")
    plt.close(fig)


def main(
    results_dir: Optional[str] = None,
    output_dir: Optional[str] = None,
    mesh_level: int = 6,
) -> None:
    results_dir = results_dir or os.path.join(HERE, "benchmark_results")
    output_dir = output_dir or os.path.join(HERE, "figures")
    os.makedirs(output_dir, exist_ok=True)

    rows = _load_mesh_level(results_dir, mesh_level)
    if not rows:
        print(f"[plot_graphcast_paper] No L{mesh_level} result JSONs found in {results_dir}; skipping.")
        return

    plot_scaling(rows, output_dir, mesh_level)
    plot_breakdown(rows, output_dir, mesh_level)


if __name__ == "__main__":
    fire.Fire(main)
