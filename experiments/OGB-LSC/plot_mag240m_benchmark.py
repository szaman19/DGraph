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
"""Figures for the MAG240M RGAT training benchmark (mag240m_benchmark.py):
latency/memory vs world size, and compute-vs-communication breakdowns, in
the same style as experiments/GraphCast/plot_scaling.py."""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from fire import Fire  # noqa: E402

WORLD_SIZE_STYLE = {
    1: {"color": "#1f77b4", "marker": "o", "label": "1 GPU (baseline)"},
    2: {"color": "#ff7f0e", "marker": "s", "label": "2 GPUs"},
    4: {"color": "#2ca02c", "marker": "^", "label": "4 GPUs"},
    8: {"color": "#9467bd", "marker": "D", "label": "8 GPUs"},
}
OOM_COLOR = "#d62728"

STAGE_COLORS = {
    "forward_compute": "#1f77b4",
    "forward_comm": "#ff7f0e",
    "backward": "#2ca02c",
    "optimizer_step": "#9467bd",
}
LAYER_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#17becf"]


def load_results(paths) -> list:
    records = []
    for path in paths:
        with open(path) as f:
            payload = json.load(f)
        config = payload["config"]
        for m in payload["measurements"]:
            records.append({"config": config, "measurement": m})
    return records


def _style(world_size: int) -> dict:
    return WORLD_SIZE_STYLE.get(
        world_size, {"color": "#7f7f7f", "marker": "x", "label": f"{world_size} GPUs"}
    )


def _filter(records, embedding_dim: int, hidden_channels: int) -> list:
    return sorted(
        [
            r
            for r in records
            if r["config"]["embedding_dim"] == embedding_dim
            and r["config"]["hidden_channels"] == hidden_channels
        ],
        key=lambda r: r["config"]["world_size"],
    )


def plot_latency_vs_world_size(records, embedding_dim: int, hidden_channels: int, output_path: str) -> None:
    rows = _filter(records, embedding_dim, hidden_channels)
    if not rows:
        return

    plt.figure(figsize=(8, 6), dpi=150)
    plt.grid(True, which="both", ls="-", alpha=0.2)

    world_sizes, medians, p95s, oom_ws = [], [], [], []
    for r in rows:
        m = r["measurement"]
        ws = r["config"]["world_size"]
        if m.get("oom"):
            oom_ws.append(ws)
            continue
        world_sizes.append(ws)
        medians.append(m["end_to_end_latency_ms"]["p50"])
        p95s.append(m["end_to_end_latency_ms"]["p95"])

    if world_sizes:
        plt.errorbar(
            world_sizes, medians,
            yerr=[np.array(p95s) - np.array(medians), np.zeros(len(medians))],
            fmt="none", ecolor="#7f7f7f", alpha=0.5, capsize=4,
        )
        for ws, med in zip(world_sizes, medians):
            style = _style(ws)
            plt.scatter([ws], [med], color=style["color"], marker=style["marker"],
                        s=100, zorder=3, label=style["label"])
        plt.plot(world_sizes, medians, color="#7f7f7f", linestyle="-", linewidth=1,
                  alpha=0.6, zorder=2)

    for ws in oom_ws:
        plt.axvline(x=ws, color=OOM_COLOR, linestyle="--", alpha=0.6)
        plt.text(ws, plt.ylim()[1] * 0.9 if plt.ylim()[1] else 1, "OOM",
                  color=OOM_COLOR, rotation=90, va="top", ha="right")

    plt.title(f"MAG240M RGAT Train-Step Latency vs World Size (embedding_dim={embedding_dim}, hidden_channels={hidden_channels})")
    plt.xlabel("World size (# GPUs)")
    plt.ylabel("End-to-end train-step latency, p50 (ms)")
    all_ws = sorted(set(world_sizes) | set(oom_ws))
    plt.xticks(all_ws, [str(w) for w in all_ws])
    plt.legend(loc="best", framealpha=0.9)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"[plot_mag240m] saved {output_path}")


def plot_memory_vs_world_size(records, embedding_dim: int, hidden_channels: int, output_path: str) -> None:
    rows = _filter(records, embedding_dim, hidden_channels)
    if not rows:
        return

    plt.figure(figsize=(8, 6), dpi=150)
    plt.grid(True, which="both", ls="-", alpha=0.2)

    world_sizes, peak_gb, oom_ws = [], [], []
    for r in rows:
        m = r["measurement"]
        ws = r["config"]["world_size"]
        if m.get("oom"):
            oom_ws.append(ws)
            continue
        world_sizes.append(ws)
        peak_gb.append(m["peak_memory_bytes"]["max"] / (1024 ** 3))

    for ws, mem in zip(world_sizes, peak_gb):
        style = _style(ws)
        plt.scatter([ws], [mem], color=style["color"], marker=style["marker"],
                    s=100, zorder=3, label=style["label"])
    if world_sizes:
        plt.plot(world_sizes, peak_gb, color="#7f7f7f", linestyle="-", linewidth=1,
                  alpha=0.6, zorder=2)

    # B200 HBM3e capacity reference line.
    plt.axhline(y=180, color="#555555", linestyle=":", linewidth=1.5, alpha=0.8)
    plt.text(plt.xlim()[1] if world_sizes else 1, 180, "  B200 HBM (180GB)",
              va="bottom", ha="right", fontsize=8, color="#555555")

    for ws in oom_ws:
        plt.axvline(x=ws, color=OOM_COLOR, linestyle="--", alpha=0.6)
        plt.text(ws, plt.ylim()[1] * 0.9 if plt.ylim()[1] else 1, "OOM",
                  color=OOM_COLOR, rotation=90, va="top", ha="right")

    plt.title(f"MAG240M RGAT Peak GPU Memory vs World Size (embedding_dim={embedding_dim}, hidden_channels={hidden_channels})")
    plt.xlabel("World size (# GPUs)")
    plt.ylabel("Peak memory across ranks (GB)")
    all_ws = sorted(set(world_sizes) | set(oom_ws))
    plt.xticks(all_ws, [str(w) for w in all_ws])
    plt.legend(loc="best", framealpha=0.9)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"[plot_mag240m] saved {output_path}")


def plot_stage_breakdown_stacked(records, embedding_dim: int, hidden_channels: int, output_path: str) -> None:
    """forward-compute vs forward-communication (from the fine-grained
    TimingReport phase breakdown) vs backward vs optimizer step."""
    rows = _filter(records, embedding_dim, hidden_channels)
    rows = [r for r in rows if not r["measurement"].get("oom")]
    if not rows:
        return

    plt.figure(figsize=(9, 6), dpi=150)
    world_sizes = [r["config"]["world_size"] for r in rows]
    x = np.arange(len(world_sizes))

    stage_heights = {"forward_compute": [], "forward_comm": [], "backward": [], "optimizer_step": []}
    for r in rows:
        m = r["measurement"]
        breakdown = m["phase_breakdown_ms"]
        compute_ms = sum(
            (v or {}).get("mean") or 0.0
            for k, v in breakdown.items() if "/compute/" in k
        )
        comm_ms = sum(
            (v or {}).get("mean") or 0.0
            for k, v in breakdown.items() if "/comm/" in k
        )
        stage_heights["forward_compute"].append(compute_ms)
        stage_heights["forward_comm"].append(comm_ms)
        stage_heights["backward"].append((m.get("backward_latency_ms") or {}).get("mean") or 0.0)
        stage_heights["optimizer_step"].append((m.get("optimizer_step_latency_ms") or {}).get("mean") or 0.0)

    bottom = np.zeros(len(rows))
    for stage, color in STAGE_COLORS.items():
        heights = np.array(stage_heights[stage])
        plt.bar(x, heights, bottom=bottom, color=color, label=stage.replace("_", " "),
                width=0.6, edgecolor="white", linewidth=0.5)
        bottom += heights

    plt.title(f"MAG240M RGAT Train-Step Breakdown (embedding_dim={embedding_dim}, hidden_channels={hidden_channels})")
    plt.xlabel("World size (# GPUs)")
    plt.ylabel("Mean time per train step (ms)")
    plt.xticks(x, [str(w) for w in world_sizes])
    plt.legend(loc="best", framealpha=0.9)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"[plot_mag240m] saved {output_path}")


def plot_forward_compute_comm_by_layer(records, embedding_dim: int, hidden_channels: int, output_path: str) -> None:
    """Within the forward pass only: compute vs communication time, split out
    per RGAT layer, one grouped set of bars per world size."""
    rows = _filter(records, embedding_dim, hidden_channels)
    rows = [r for r in rows if not r["measurement"].get("oom")]
    if not rows:
        return

    num_layers = max(r["config"]["num_layers"] for r in rows)
    plt.figure(figsize=(9 + num_layers, 6), dpi=150)

    world_sizes = [r["config"]["world_size"] for r in rows]
    n_ws = len(world_sizes)
    group_width = 0.8
    bar_width = group_width / max(num_layers, 1)
    x_base = np.arange(n_ws)

    for layer_i in range(num_layers):
        compute_vals, comm_vals = [], []
        for r in rows:
            breakdown = r["measurement"]["phase_breakdown_ms"]
            prefix = f"rgat/layer{layer_i}/"
            compute_vals.append(sum(
                (v or {}).get("mean") or 0.0
                for k, v in breakdown.items() if k.startswith(prefix) and "/compute/" in k
            ))
            comm_vals.append(sum(
                (v or {}).get("mean") or 0.0
                for k, v in breakdown.items() if k.startswith(prefix) and "/comm/" in k
            ))
        offset = (layer_i - (num_layers - 1) / 2) * bar_width
        xs = x_base + offset
        color = LAYER_COLORS[layer_i % len(LAYER_COLORS)]
        plt.bar(xs, compute_vals, width=bar_width * 0.9, color=color, alpha=0.9,
                label=f"layer {layer_i} compute", edgecolor="white", linewidth=0.5)
        plt.bar(xs, comm_vals, width=bar_width * 0.9, bottom=compute_vals, color=color,
                alpha=0.4, hatch="//", label=f"layer {layer_i} comm",
                edgecolor="white", linewidth=0.5)

    plt.title(f"MAG240M RGAT Forward-Pass Compute vs Comm by Layer (embedding_dim={embedding_dim}, hidden_channels={hidden_channels})")
    plt.xlabel("World size (# GPUs)")
    plt.ylabel("Mean time (ms)")
    plt.xticks(x_base, [str(w) for w in world_sizes])
    plt.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"[plot_mag240m] saved {output_path}")


def main(inputs: str, output_dir: str = "figures") -> None:
    """inputs: comma-separated list and/or glob patterns of result JSON paths."""
    os.makedirs(output_dir, exist_ok=True)

    paths = []
    for part in inputs.split(","):
        part = part.strip()
        matched = glob.glob(part)
        paths.extend(matched if matched else [part])
    paths = sorted(set(paths))
    if not paths:
        print(f"[plot_mag240m] no files matched inputs={inputs!r}")
        return

    records = load_results(paths)
    configs = sorted(
        {(r["config"]["embedding_dim"], r["config"]["hidden_channels"]) for r in records}
    )

    for embedding_dim, hidden_channels in configs:
        plot_latency_vs_world_size(
            records, embedding_dim, hidden_channels, os.path.join(output_dir, f"latency_vs_world_size_D{embedding_dim}_H{hidden_channels}.png")
        )
        plot_memory_vs_world_size(
            records, embedding_dim, hidden_channels, os.path.join(output_dir, f"memory_vs_world_size_D{embedding_dim}_H{hidden_channels}.png")
        )
        plot_stage_breakdown_stacked(
            records, embedding_dim, hidden_channels, os.path.join(output_dir, f"stage_breakdown_D{embedding_dim}_H{hidden_channels}.png")
        )
        plot_forward_compute_comm_by_layer(
            records, embedding_dim, hidden_channels, os.path.join(output_dir, f"forward_compute_comm_by_layer_D{embedding_dim}_H{hidden_channels}.png")
        )


if __name__ == "__main__":
    # Usage:
    # python plot_mag240m_benchmark.py --inputs "benchmark_results/*.json" --output_dir figures/
    Fire(main)
