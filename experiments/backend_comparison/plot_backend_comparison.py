# Copyright (c) 2014-2025, Lawrence Livermore National Security, LLC.
# Produced at the Lawrence Livermore National Laboratory.
# Written by the LBANN Research Team (B. Van Essen, et al.) listed in
# the CONTRIBUTORS file. See the top-level LICENSE file for details.
#
# SPDX-License-Identifier: (Apache-2.0)
"""Publication-quality plots comparing DGraph's three communication backends
(NCCL, NVSHMEM, and MPI One-Sided GDR) on NVIDIA GB200 NVL72.

Produces:
  - figures/backend_pingpong.{png,pdf}
  - figures/backend_halo_scaling.{png,pdf}
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 11.5,
        "axes.titlesize": 12.5,
        "axes.labelsize": 12.0,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 11.0,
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
DATA_DIR = os.path.join(HERE, "data")
FIG_DIR = os.path.join(HERE, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Okabe-Ito palette
BACKENDS = [
    ("nccl", "NCCL", "#0072B2", "o"),
    ("nvshmem", "NVSHMEM", "#009E73", "s"),
    ("mpi", "MPI-GDR (RMA)", "#D55E00", "^"),
]


def load_json(name: str) -> dict:
    with open(os.path.join(DATA_DIR, name)) as f:
        return json.load(f)


def _fmt_bytes(b: float, _pos=None) -> str:
    b = int(round(b))
    if b < 1024:
        return f"{b}B"
    if b < 1024**2:
        return f"{b // 1024}K"
    return f"{b // (1024**2)}M"


def _fmt_plain(v: float, _pos=None) -> str:
    if v == 0:
        return "0"
    if v >= 1:
        return f"{int(round(v))}"
    return f"{v:g}"


def plot_pingpong() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.9), sharex=True)

    modes = [
        ("intra", "Intra-Node (NVLink)"),
        ("inter", "Inter-Node (2 Nodes, NVL72 Rack)"),
    ]

    xticks = [64, 1024, 16 * 1024, 256 * 1024, 4 * 1024**2, 64 * 1024**2]
    lat_ticks = [0, 20, 50, 100, 250, 500, 1000, 2000]

    for col, (mode, col_title) in enumerate(modes):
        ax_lat = axes[0, col]
        ax_bw = axes[1, col]

        for key, label, color, marker in BACKENDS:
            d = load_json(f"pingpong_{mode}_{key}.json")
            ms = d["measurements"]
            xs = np.array([m["message_bytes"] for m in ms], dtype=float)
            med = np.array([m["one_way_median_us"] for m in ms], dtype=float)
            p25 = np.array([m["one_way_p25_us"] for m in ms], dtype=float)
            p75 = np.array([m["one_way_p75_us"] for m in ms], dtype=float)
            bw = np.array([m["bw_gbps"] for m in ms], dtype=float)

            ax_lat.plot(
                xs,
                med,
                label=label,
                color=color,
                marker=marker,
                markersize=4.5,
                linewidth=1.8,
                zorder=3,
            )
            ax_lat.fill_between(xs, p25, p75, color=color, alpha=0.14, zorder=2)

            ax_bw.plot(
                xs,
                bw,
                label=label,
                color=color,
                marker=marker,
                markersize=4.5,
                linewidth=1.8,
                zorder=3,
            )

            # Direct right-hand endpoint peak BW label (zero curve overlap)
            peak_bw = float(bw[-1])
            ax_bw.annotate(
                f"{peak_bw:.0f} GB/s",
                xy=(xs[-1], peak_bw),
                xytext=(7, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=9.5,
                fontweight="bold",
                color=color,
            )

        # Latency axis formatting (symlog anchored at 0)
        ax_lat.set_xscale("log", base=2)
        ax_lat.set_xlim(32, 64 * 1024**2 * 24)
        ax_lat.set_yscale("symlog", linthresh=20.0, linscale=0.6)
        ax_lat.set_ylim(0, 2600)
        ax_lat.yaxis.set_major_locator(mticker.FixedLocator(lat_ticks))
        ax_lat.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_plain))
        ax_lat.set_title(f"({'a' if col == 0 else 'b'}) {col_title} — Latency")
        if col == 0:
            ax_lat.set_ylabel("One-Way Latency ($\\mu$s)")
        ax_lat.grid(True, which="major", color="#dddddd", linewidth=0.75, zorder=0)
        ax_lat.spines["top"].set_visible(False)
        ax_lat.spines["right"].set_visible(False)

        if mode == "inter":
            ax_lat.text(
                0.03,
                0.93,
                "NCCL & NVSHMEM: NVL72 MNNVL\nMPI-GDR RMA: 400G IB (UCX rc_x)",
                transform=ax_lat.transAxes,
                ha="left",
                va="top",
                fontsize=9.2,
                bbox=dict(
                    boxstyle="round,pad=0.3",
                    facecolor="white",
                    edgecolor="#cccccc",
                    alpha=0.92,
                ),
            )

        # Bandwidth axis formatting (linear anchored at 0)
        ax_bw.set_xscale("log", base=2)
        ax_bw.set_xlim(32, 64 * 1024**2 * 24)
        ax_bw.set_xticks(xticks)
        ax_bw.xaxis.set_major_formatter(mticker.FuncFormatter(_fmt_bytes))
        ax_bw.set_ylim(0, 700)
        ax_bw.set_title(f"({'c' if col == 0 else 'd'}) {col_title} — Bandwidth")
        ax_bw.set_xlabel("Message Size")
        if col == 0:
            ax_bw.set_ylabel("Effective Bandwidth (GB/s)")
        ax_bw.grid(True, which="major", color="#dddddd", linewidth=0.75, zorder=0)
        ax_bw.spines["top"].set_visible(False)
        ax_bw.spines["right"].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])

    for ext in ("png", "pdf"):
        out = os.path.join(FIG_DIR, f"backend_pingpong.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"Saved {out}")
    plt.close(fig)


def plot_halo_scaling() -> None:
    world_sizes = [2, 4, 8]
    feat_dims = [32, 128, 512]
    row_specs = [
        ("halo_fwd_bwd_ms", "halo_fwd_bwd_p25_ms", "halo_fwd_bwd_p75_ms", "HaloExchange Fwd+Bwd (ms)"),
        ("layer_fwd_bwd_ms", "layer_fwd_bwd_p25_ms", "layer_fwd_bwd_p75_ms", "GCN Layer Fwd+Bwd (ms)"),
    ]

    # Preload data[backend][W][F]
    data: dict = {}
    for key, _, _, _ in BACKENDS:
        data[key] = {}
        for w in world_sizes:
            d = load_json(f"halo_w{w}_{key}.json")
            data[key][w] = {r["F"]: r for r in d["results"]}

    fig, axes = plt.subplots(2, 3, figsize=(11.6, 6.4), sharex=True, sharey=True)

    x = np.arange(len(world_sizes))
    bar_w = 0.255
    offsets = [-bar_w, 0.0, bar_w]
    yticks = [0, 1, 2, 5, 10, 25, 50, 100]

    panel_letters = ["a", "b", "c", "d", "e", "f"]

    for row_idx, (m_key, p25_key, p75_key, ylabel) in enumerate(row_specs):
        for col_idx, F in enumerate(feat_dims):
            ax = axes[row_idx, col_idx]
            for bi, (key, label, color, _) in enumerate(BACKENDS):
                vals = np.array([data[key][w][F][m_key] for w in world_sizes], dtype=float)
                p25s = np.array([data[key][w][F][p25_key] for w in world_sizes], dtype=float)
                p75s = np.array([data[key][w][F][p75_key] for w in world_sizes], dtype=float)
                yerr_lo = np.maximum(0.0, vals - p25s)
                yerr_hi = np.maximum(0.0, p75s - vals)

                bx = x + offsets[bi]
                ax.bar(
                    bx,
                    vals,
                    width=bar_w,
                    label=label,
                    color=color,
                    edgecolor="white",
                    linewidth=0.6,
                    zorder=3,
                )
                ax.errorbar(
                    bx,
                    vals,
                    yerr=[yerr_lo, yerr_hi],
                    fmt="none",
                    ecolor="#222222",
                    elinewidth=0.9,
                    capsize=2.0,
                    zorder=4,
                )

                for xi, v in zip(bx, vals):
                    txt = f"{v:.1f}" if v >= 10 else f"{v:.2f}"
                    y_txt = v * 1.15 if v >= 2.0 else v + 0.14
                    ax.text(
                        xi,
                        y_txt,
                        txt,
                        ha="center",
                        va="bottom",
                        fontsize=8.0,
                        rotation=90,
                        color="#1a1a1a",
                        zorder=5,
                    )

            ax.set_yscale("symlog", linthresh=2.0, linscale=0.65)
            ax.set_ylim(0, 230)
            ax.yaxis.set_major_locator(mticker.FixedLocator(yticks))
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_plain))
            ax.set_xticks(x)
            ax.set_xticklabels(["2 GPUs\n(1n)", "4 GPUs\n(1n)", "8 GPUs\n(2n)"])
            ax.grid(axis="y", color="#dddddd", linewidth=0.75, zorder=0)
            ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            letter = panel_letters[row_idx * 3 + col_idx]
            if row_idx == 0:
                ax.set_title(f"({letter}) HaloExchange, $F = {F}$")
            else:
                ax.set_title(f"({letter}) SpMM-GCN Layer, $F = {F}$")
            if col_idx == 0:
                ax.set_ylabel(ylabel)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    for ext in ("png", "pdf"):
        out = os.path.join(FIG_DIR, f"backend_halo_scaling.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"Saved {out}")
    plt.close(fig)


def main() -> None:
    plot_pingpong()
    plot_halo_scaling()


if __name__ == "__main__":
    main()
