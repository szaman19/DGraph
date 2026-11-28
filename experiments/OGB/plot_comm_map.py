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
Paper-quality figure: rank x rank communication-volume matrix for the
round-robin vertex partitioning on ogbn-papers100M, showing the lack of
locality (near-uniform all-to-all traffic) that overloads every rank's halo.
"""
import os
import fire
import matplotlib.pyplot as plt
import numpy as np
import torch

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

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "benchmark_results", "figures")


def main(
    dataset: str = "papers100M",
    world_size: int = 4,
    num_local_vertices: int = 27_764_989,
    num_halo_vertices: int = 65_711_133,
):
    os.makedirs(FIG_DIR, exist_ok=True)
    comm_map_path = os.path.join(
        HERE, "benchmark_results", "comm_maps", f"{dataset}_comm_map_ws{world_size}.pt"
    )
    comm_map = torch.load(comm_map_path, weights_only=True).numpy().astype(np.float64)
    comm_map_M = comm_map / 1e6

    fig, (ax_mat, ax_bar) = plt.subplots(
        1, 2, figsize=(9.5, 4.2), gridspec_kw={"width_ratios": [1.05, 1]}
    )

    # ---- Panel (a): rank x rank communication-volume heatmap ---------------
    # viridis: perceptually uniform + colorblind-safe sequential colormap.
    im = ax_mat.imshow(comm_map_M, cmap="viridis", vmin=0)
    for i in range(world_size):
        for j in range(world_size):
            val = comm_map_M[i, j]
            if i == j:
                continue
            # Text color flips for contrast against the viridis fill.
            txt_color = "white" if val < comm_map_M.max() * 0.6 else "black"
            ax_mat.text(
                j, i, f"{val:.1f}M", ha="center", va="center",
                color=txt_color, fontsize=11.5,
            )
        ax_mat.text(i, i, "—", ha="center", va="center", color="#888888", fontsize=13)

    ax_mat.set_xticks(range(world_size))
    ax_mat.set_yticks(range(world_size))
    ax_mat.set_xticklabels([f"GPU {i}" for i in range(world_size)])
    ax_mat.set_yticklabels([f"GPU {i}" for i in range(world_size)])
    ax_mat.set_xlabel("Destination Rank")
    ax_mat.set_ylabel("Source Rank")
    ax_mat.set_title("(a) Cross-Rank Edges (Round-Robin)")
    cbar = fig.colorbar(im, ax=ax_mat, fraction=0.046, pad=0.04)
    cbar.set_label("Edges (Millions)")

    # ---- Panel (b): local vs. halo vertex count per rank --------------------
    LOCAL_COLOR = "#0072B2"
    HALO_COLOR = "#D55E00"
    x = np.arange(world_size)
    # comm_map row sums give (near-identical) per-rank halo counts here; show
    # the actual measured rank-0 values alongside for concreteness.
    halo_per_rank_M = comm_map.sum(axis=1) / 1e6
    local_M = num_local_vertices / 1e6

    bar_w = 0.55
    ax_bar.bar(x, [local_M] * world_size, bar_w, label="Local Vertices", color=LOCAL_COLOR, zorder=3)
    ax_bar.bar(
        x, halo_per_rank_M, bar_w, bottom=[local_M] * world_size,
        label="Halo (Remote) Vertices", color=HALO_COLOR, zorder=3,
    )
    # Every rank lands within noise of the same total, so one annotation
    # (rather than four overlapping copies) states the shared value.
    total_M = local_M + halo_per_rank_M.mean()
    halo_pct = halo_per_rank_M.mean() / total_M * 100
    ax_bar.annotate(
        f"every rank: {total_M:.1f}M total ({halo_pct:.0f}% halo)",
        (1.5, total_M), textcoords="offset points", xytext=(0, 8),
        ha="center", fontsize=11.5,
    )

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([f"GPU {i}" for i in range(world_size)])
    ax_bar.set_ylabel("Vertices (Millions)")
    ax_bar.set_title("(b) Local vs. Halo Vertices per Rank")
    ax_bar.set_ylim(0, (local_M + halo_per_rank_M.max()) * 1.32)
    ax_bar.grid(axis="y", color="#dddddd", linewidth=0.8, zorder=0)
    ax_bar.set_axisbelow(True)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.legend(
        frameon=True, facecolor="white", edgecolor="none", framealpha=0.9,
        loc="lower right", fontsize=10.5, handlelength=1.4, borderpad=0.4,
    )

    fig.tight_layout()

    stem = f"{dataset}_comm_map_ws{world_size}"
    png_path = os.path.join(FIG_DIR, f"{stem}.png")
    pdf_path = os.path.join(FIG_DIR, f"{stem}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"Saved {png_path}")
    print(f"Saved {pdf_path}")


if __name__ == "__main__":
    fire.Fire(main)
