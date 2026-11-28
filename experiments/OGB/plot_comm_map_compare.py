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
Paper-quality figure comparing round-robin vs. block (contiguous-ID) vertex
partitioning on ogbn-papers100M: does preserving the dataset's chronological
node-ID locality (block partitioning) cut cross-rank halo traffic relative to
round-robin's interleaved (locality-destroying) assignment?
"""
import json
import os
from typing import Optional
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
        "axes.titlesize": 14,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 11.5,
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
MAP_DIR = os.path.join(HERE, "benchmark_results", "comm_maps")

LOCAL_COLOR = "#0072B2"
HALO_COLOR = "#D55E00"

_TITLES = {
    "round_robin": "Round-Robin",
    "block": "Block (Chronological)",
}


def _load(dataset: str, partition: str, world_size: int):
    comm_map = torch.load(
        os.path.join(MAP_DIR, f"{dataset}_comm_map_{partition}_ws{world_size}.pt"),
        weights_only=True,
    ).cpu().numpy().astype(np.float64)
    with open(
        os.path.join(MAP_DIR, f"{dataset}_comm_map_{partition}_ws{world_size}_stats.json")
    ) as f:
        stats = json.load(f)
    return comm_map, stats


def main(
    dataset: str = "papers100M",
    world_size: int = 4,
    partitions: str = "round_robin,block",
    out_name: str = "papers100M_comm_map_compare",
    fig_dir: Optional[str] = None,
):
    out_dir = fig_dir or FIG_DIR
    os.makedirs(out_dir, exist_ok=True)
    partition_list = partitions.split(",")
    n = len(partition_list)

    loaded = [(_load(dataset, p, world_size)) for p in partition_list]
    vmax = max(cm.max() for cm, _ in loaded) / 1e6
    max_bar_M = max(
        (stats["num_local_vertices"] + cm.sum(axis=0).max()) / 1e6
        for cm, stats in loaded
    )
    ymax_bar = max_bar_M * 1.25

    fig, axes = plt.subplots(2, n, figsize=(4.6 * n, 8.0))
    if n == 1:
        axes = axes.reshape(2, 1)

    im = None
    for col, (partition, (comm_map, stats)) in enumerate(zip(partition_list, loaded)):
        comm_map_M = comm_map / 1e6
        local_M = stats["num_local_vertices"] / 1e6
        halo_per_rank_M = comm_map.sum(axis=0) / 1e6
        total_M = local_M + halo_per_rank_M.mean()
        halo_pct = halo_per_rank_M.mean() / total_M * 100
        title = _TITLES.get(partition, partition)

        # ---- Row 0: rank x rank heatmap, shared color scale across columns ---
        ax_mat = axes[0, col]
        im = ax_mat.imshow(comm_map_M, cmap="viridis", vmin=0, vmax=vmax)
        for i in range(world_size):
            for j in range(world_size):
                if i == j:
                    ax_mat.text(i, i, "—", ha="center", va="center", color="#888888", fontsize=12)
                    continue
                val = comm_map_M[i, j]
                txt_color = "white" if val < vmax * 0.6 else "black"
                ax_mat.text(j, i, f"{val:.1f}M", ha="center", va="center", color=txt_color, fontsize=10.5)
        ax_mat.set_xticks(range(world_size))
        ax_mat.set_yticks(range(world_size))
        ax_mat.set_xticklabels([f"GPU {i}" for i in range(world_size)])
        ax_mat.set_yticklabels([f"GPU {i}" for i in range(world_size)])
        ax_mat.set_xlabel("Destination Rank")
        if col == 0:
            ax_mat.set_ylabel("Source Rank")
        ax_mat.set_title(f"{title}\nUnique Halo Vertices")

        # ---- Row 1: local vs. halo bar ----------------------------------
        ax_bar = axes[1, col]
        x = np.arange(world_size)
        bar_w = 0.55
        ax_bar.bar(x, [local_M] * world_size, bar_w, label="Local Vertices", color=LOCAL_COLOR, zorder=3)
        ax_bar.bar(
            x, halo_per_rank_M, bar_w, bottom=[local_M] * world_size,
            label="Halo (Remote) Vertices", color=HALO_COLOR, zorder=3,
        )
        bar_top_M = float((local_M + halo_per_rank_M).max())
        ax_bar.annotate(
            f"{total_M:.1f}M total\n({halo_pct:.0f}% halo)",
            (1.5, bar_top_M), textcoords="offset points", xytext=(0, 6),
            ha="center", va="bottom", fontsize=11,
        )
        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels([f"GPU {i}" for i in range(world_size)])
        if col == 0:
            ax_bar.set_ylabel("Vertices (Millions)")
        ax_bar.set_ylim(0, ymax_bar)
        ax_bar.grid(axis="y", color="#dddddd", linewidth=0.8, zorder=0)
        ax_bar.set_axisbelow(True)
        ax_bar.spines["top"].set_visible(False)
        ax_bar.spines["right"].set_visible(False)

    cbar = fig.colorbar(im, ax=axes[0, :], fraction=0.025, pad=0.02, aspect=30)
    cbar.set_label("Unique Halo Vertices (Millions)")

    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.46, 0.03),
        ncol=2, frameon=True, facecolor="white", edgecolor="#dddddd",
        fontsize=11, handlelength=1.4, borderpad=0.4,
    )

    png_path = os.path.join(out_dir, f"{out_name}.png")
    pdf_path = os.path.join(out_dir, f"{out_name}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"Saved {png_path}")
    print(f"Saved {pdf_path}")


if __name__ == "__main__":
    fire.Fire(main)
