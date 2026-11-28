"""Summary figure: peak GPU memory and OOM ceiling across MAG240M RGAT vs RGCN configs.

Reads completed benchmark JSONs dynamically from benchmark_results/ and combines
them with observed OOM boundaries from CUDACachingAllocator logs. Saves both
figures/memory_wall_summary.png and figures/memory_wall_summary.pdf.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "benchmark_results")
FIG_DIR = os.path.join(HERE, "figures")

GPU_CAPACITY_GB = 197568495616 / 1e9  # NVIDIA GB200 (197.6 GB decimal / 184.0 GiB)


def _peak_gb(filename: str) -> float:
    path = os.path.join(RESULTS_DIR, filename)
    with open(path) as f:
        d = json.load(f)
    pmb = d["measurements"][0]["peak_memory_bytes"]
    val = pmb["max"] if isinstance(pmb, dict) else max(pmb)
    return val / 1e9


# (label, value_gb_or_cap, status, tag)
ROWS = [
    ("RGAT W=4\nD16/H2\n(fp32)", _peak_gb("mag240m_train_W4_D16_H2.json"), "ok", "126.5 GB"),
    ("RGAT W=4\nD16/H16\n(fp32)", GPU_CAPACITY_GB, "oom", "OOM"),
    ("RGAT W=8\nD16/H16\n(fp32)", _peak_gb("mag240m_rgat_train_W8_D16_H16.json"), "ok", "122.1 GB"),
    ("RGAT W=8\nD32/H32\n(fp32)", GPU_CAPACITY_GB, "oom", "OOM"),
    ("RGCN W=4\nD16/H16\n(fp16)", _peak_gb("mag240m_rgcn_train_W4_D16_H16_fp16.json"), "ok", "48.9 GB"),
    ("RGCN W=4\nD64/H64\n(fp16)", _peak_gb("mag240m_rgcn_train_W4_D64_H64_fp16.json"), "ok", "109.4 GB"),
    ("RGCN W=4\nD128/H128\n(fp16)", _peak_gb("mag240m_rgcn_train_W4_D128_H128_fp16.json"), "ok", "193.3 GB"),
    ("RGCN W=4\nD128/H256\n(fp16)", GPU_CAPACITY_GB, "oom", "OOM"),
    ("RGCN W=8\nD16/H16\n(fp16)", _peak_gb("mag240m_rgcn_train_W8_D16_H16_fp16.json"), "ok", "24.6 GB"),
    ("RGCN W=8\nD128/H128\n(fp16)", _peak_gb("mag240m_rgcn_train_W8_D128_H128_fp16.json"), "ok", "96.8 GB"),
    ("RGCN W=8\nD128/H256\n(fp16)", _peak_gb("mag240m_rgcn_train_W8_D128_H256_fp16.json"), "ok", "169.1 GB"),
]

COLOR = {"oom": "#D55E00", "ok": "#009E73"}


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13.5, 6.0), dpi=150)
    labels = [r[0] for r in ROWS]
    values = [r[1] for r in ROWS]
    statuses = [r[2] for r in ROWS]

    for i, (val, st, tag) in enumerate(zip(values, statuses, [r[3] for r in ROWS])):
        if st == "oom":
            ax.bar(i, val, width=0.65, facecolor="#FCE8DE", edgecolor=COLOR["oom"], hatch="///", linewidth=1.2, zorder=3)
            ax.text(i, val + 4, f"OOM\n(>{GPU_CAPACITY_GB:.0f}GB)", ha="center", va="bottom", fontsize=8.5, color="#9E3B00", fontweight="bold")
        else:
            ax.bar(i, val, width=0.65, color=COLOR["ok"], edgecolor="white", linewidth=0.8, zorder=3)
            ax.text(i, val + 4, f"{val:.1f} GB", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.axhline(y=GPU_CAPACITY_GB, color="#333333", linestyle="--", linewidth=1.4, zorder=4)
    ax.axvline(x=3.5, color="#888888", linestyle=":", linewidth=1.2, zorder=2)

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylabel("Peak GPU Memory per Rank (GB)", fontsize=11)
    ax.set_title("MAG240M Full-Graph Memory Wall: RGAT (Edge-Materializing) vs. RGCN (Aggregate-then-Transform)", fontsize=12.5)
    ax.set_ylim(0, GPU_CAPACITY_GB * 1.22)
    ax.grid(axis="y", color="#dddddd", linewidth=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_elems = [
        Patch(facecolor="#FCE8DE", edgecolor=COLOR["oom"], hatch="///", linewidth=1.2, label="OOM (exceeds 197.6 GB GB200 capacity)"),
        Patch(facecolor=COLOR["ok"], edgecolor="white", label="Completed run (measured peak GPU memory)"),
        Line2D([0], [0], color="#333333", linestyle="--", linewidth=1.4, label=f"GB200 Capacity ({GPU_CAPACITY_GB:.1f} GB)"),
    ]
    ax.legend(handles=legend_elems, loc="upper left", framealpha=0.95, fontsize=9.2)

    plt.tight_layout()
    for ext in ("png", "pdf"):
        out = os.path.join(FIG_DIR, f"memory_wall_summary.{ext}")
        plt.savefig(out, dpi=300, bbox_inches="tight")
        print(f"saved {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
