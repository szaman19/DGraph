"""Regenerate publication-quality PDF figures for faithful full-graph baselines.

Outputs (saved to baselines_faithful/figures/ and optionally manuscript figures dir):
  1. fullgraph_comparison_products.pdf
  2. fullgraph_comparison_papers100m.pdf
  3. products_convergence.pdf
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Optional

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
_DEFAULT_RESULTS_DIR = _THIS_DIR / "results" / "fullgraph"
_DEFAULT_FIG_DIR = _THIS_DIR / "figures"
_DEFAULT_MANUSCRIPT_FIG_DIR = (
    _REPO_ROOT / "manuscript" / "62eae6265a816ed77ee573d0" / "figures" / "baselines"
)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 11.5,
        "axes.titlesize": 12.5,
        "axes.labelsize": 12.5,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 9.2,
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

C_DGRAPH = "#0072B2"
C_DGRAPH_RR = "#56B4E9"
C_PIPEGCN = "#009E73"
C_CAGNET1D = "#D55E00"
C_CAGNET15D = "#E69F00"
C_CAGNET2D = "#8C564B"
C_PYG = "#CC79A7"


def _load_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def _load_git_json(spec: str) -> Optional[dict]:
    try:
        raw = subprocess.check_output(
            ["git", "-C", str(_REPO_ROOT), "show", spec],
            stderr=subprocess.DEVNULL,
        )
        return json.loads(raw)
    except Exception:
        return None


def _save_fig(fig: plt.Figure, name: str, out_dirs: list[Path]) -> None:
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        out_path = d / name
        fig.savefig(out_path, bbox_inches="tight", dpi=300)
        print(f"[plot_faithful_baselines] Saved {out_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: ogbn-products Full-Graph Comparison (METIS)
# ---------------------------------------------------------------------------


def plot_products_fullgraph(results_dir: Path, out_dirs: list[Path]) -> None:
    pyg_w1 = _load_git_json("9c54ff3:experiments/tmlr_baselines/results/pyg_w1/pyg_w1_results.json")
    w1_dg = _load_git_json(
        "9c54ff3:experiments/tmlr_baselines/results/fullgraph/dgraph_products_round_robin_W1_fp32.json"
    )

    def _get(fname: str) -> Optional[dict]:
        return _load_json(results_dir / fname)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    series = [
        ("DGraph (METIS, Exact)", "dgraph_products_metis_W{w}_fp32.json", [2, 4, 8], C_DGRAPH, "-o", True),
        ("PipeGCN-GF ($\\gamma{=}0.95$, cached $X^{(0)}$)", "pipegcn_gf_products_metis_W{w}_fp32_cached.json", [2, 4, 8], C_PIPEGCN, "-^", True),
        ("CAGNET-1D (Ported, overlap)", "cagnet1d_products_metis_W{w}_fp32.json", [2, 4, 8], C_CAGNET1D, ":D", True),
        ("CAGNET-1.5D ($c{=}2$, overlap)", "cagnet15d_products_metis_W{w}_fp32.json", [4, 8], C_CAGNET15D, "-.v", True),
    ]
    for label, tmpl, ws, color, fmt, prepend_w1 in series:
        xs, ys = [], []
        if prepend_w1 and w1_dg and not w1_dg.get("oom"):
            xs.append(1)
            ys.append(w1_dg["timing"]["p50_ms"])
        for w in ws:
            d = _get(tmpl.format(w=w))
            if d and not d.get("oom") and d["timing"]["p50_ms"] is not None:
                xs.append(w)
                ys.append(d["timing"]["p50_ms"])
        if xs:
            ax1.plot(xs, ys, fmt, color=color, linewidth=2.0, markersize=6, label=label)

    c2d_4 = _get("cagnet2d_products_metis_W4_fp32.json")
    if c2d_4 and not c2d_4.get("oom"):
        ax1.scatter(
            [4],
            [c2d_4["timing"]["p50_ms"]],
            marker="s",
            s=75,
            color=C_CAGNET2D,
            zorder=6,
            label=f"CAGNET-2D $W{{=}}4$ ({c2d_4['timing']['p50_ms']:.1f} ms)",
        )

    if pyg_w1 and "ogbn-products" in pyg_w1.get("ogb_gcn", {}):
        pyg_coo = pyg_w1["ogb_gcn"]["ogbn-products"]["methods"].get("pyg_coo")
        if pyg_coo and not pyg_coo.get("oom"):
            ax1.scatter(
                [1],
                [pyg_coo["timing"]["p50_ms"]],
                marker="*",
                s=140,
                color=C_PYG,
                zorder=6,
                label=f"PyG GCNConv COO $W{{=}}1$ ({pyg_coo['timing']['p50_ms']:.1f} ms)",
            )
        pyg_csr = pyg_w1["ogb_gcn"]["ogbn-products"]["methods"].get("pyg_csr")
        if pyg_csr and pyg_csr.get("supported") and not pyg_csr.get("oom"):
            ax1.scatter(
                [1],
                [pyg_csr["timing"]["p50_ms"]],
                marker="P",
                s=95,
                color="#9467BD",
                zorder=6,
                label=f"PyG GCNConv CSR $W{{=}}1$ ({pyg_csr['timing']['p50_ms']:.1f} ms)",
            )

    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks([1, 2, 4, 8])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_yticks([10, 20, 50, 100, 200, 500, 1000])
    ax1.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_ylim(9.0, 2500.0)
    ax1.set_xlabel("GPUs ($W$)")
    ax1.set_ylabel("Step Latency p50 (ms, log scale)")
    ax1.set_title("(a) ogbn-products Strong Scaling (FP32, $H{=}128$)")
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper right", fontsize=8.0)

    # --- Panel (b): Communication volume at W=4 and W=8 (METIS) ---
    groups = [
        ("DGraph\n(METIS)", "dgraph_products_metis_W{w}_fp32.json"),
        ("PipeGCN-GF\n(cached $X^{(0)}$)", "pipegcn_gf_products_metis_W{w}_fp32_cached.json"),
        ("CAGNET-1D\n(Ported)", "cagnet1d_products_metis_W{w}_fp32.json"),
        ("CAGNET-1.5D\n($c{=}2$)", "cagnet15d_products_metis_W{w}_fp32.json"),
    ]
    x = np.arange(len(groups))
    width = 0.36
    vals_w4, vals_w8 = [], []
    for _, tmpl in groups:
        d4 = _get(tmpl.format(w=4))
        d8 = _get(tmpl.format(w=8))
        vals_w4.append(d4["comm_mb_per_step"] if (d4 and not d4.get("oom")) else 0.0)
        vals_w8.append(d8["comm_mb_per_step"] if (d8 and not d8.get("oom")) else 0.0)

    b4 = ax2.bar(
        x - width / 2,
        vals_w4,
        width,
        label="$W{=}4$ (1 node)",
        color="#4C72B0",
        edgecolor="#222222",
        linewidth=0.6,
    )
    b8 = ax2.bar(
        x + width / 2,
        vals_w8,
        width,
        label="$W{=}8$ (2 nodes)",
        color="#DD8452",
        edgecolor="#222222",
        linewidth=0.6,
    )
    ax2.set_yscale("log")
    for bars in (b4, b8):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax2.annotate(
                    f"{h:.0f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                )

    ax2.set_xticks(x)
    ax2.set_xticklabels([g[0] for g in groups])
    ax2.set_ylabel("Comm. Volume / Step (MB / rank)")
    ax2.set_title("(b) Boundary Volume per Step (METIS)")
    ax2.set_ylim(top=max(vals_w4 + vals_w8 + [100.0]) * 2.5)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper left")

    fig.tight_layout()
    _save_fig(fig, "fullgraph_comparison_products.pdf", out_dirs)


# ---------------------------------------------------------------------------
# Figure 2: ogbn-papers100M Full-Graph Comparison (W=4, W=8)
# ---------------------------------------------------------------------------


def plot_papers100m_fullgraph(results_dir: Path, out_dirs: list[Path]) -> None:
    methods = [
        ("DGraph", "dgraph_papers100M_round_robin_W{w}_fp16_unnorm.json"),
        ("PipeGCN-GF\n(cached $X^{(0)}$)", "pipegcn_gf_papers100M_round_robin_W{w}_fp16_unnorm_cached.json"),
        ("CAGNET-1D\n(Ported)", "cagnet1d_papers100M_round_robin_W{w}_fp16_unnorm.json"),
        ("CAGNET-1.5D\n($c{=}2$)", "cagnet15d_papers100M_round_robin_W{w}_fp16_unnorm.json"),
    ]
    ws = [4, 8]
    loaded = {
        (idx, w): _load_json(results_dir / tmpl.format(w=w))
        for idx, (_, tmpl) in enumerate(methods)
        for w in ws
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    x = np.arange(len(methods))
    width = 0.36

    non_oom_lats = [
        d["timing"]["p50_ms"]
        for d in loaded.values()
        if d is not None and not d.get("oom") and d["timing"]["p50_ms"] is not None
    ]
    max_lat = max(non_oom_lats) if non_oom_lats else 900.0

    for w_idx, w in enumerate(ws):
        offset = -width / 2 if w_idx == 0 else width / 2
        color = "#4C72B0" if w == 4 else "#55A868"
        labeled_w = False
        for i in range(len(methods)):
            d = loaded[(i, w)]
            if d is None:
                continue
            if d.get("oom"):
                bar_top = max_lat * 0.92
                ax1.bar(
                    x[i] + offset,
                    bar_top,
                    width,
                    color="#FADBD8",
                    edgecolor="#C44E52",
                    hatch="///",
                    linewidth=1.0,
                )
                ax1.text(
                    x[i] + offset,
                    bar_top * 0.5,
                    "OOM",
                    ha="center",
                    va="center",
                    rotation=90,
                    color="#A93226",
                    fontweight="bold",
                    fontsize=9.5,
                )
            else:
                val = d["timing"]["p50_ms"]
                ax1.bar(
                    x[i] + offset,
                    val,
                    width,
                    color=color,
                    edgecolor="#222222",
                    linewidth=0.6,
                    label=f"$W{{=}}{w}$" if not labeled_w else None,
                )
                labeled_w = True
                ax1.annotate(
                    f"{val:.0f}",
                    xy=(x[i] + offset, val),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                )

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in methods])
    ax1.set_ylabel("Step Latency p50 (ms)")
    ax1.set_title("(a) ogbn-papers100M Latency (FP16, Round-Robin)")
    ax1.set_ylim(0.0, max_lat * 1.18)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper right")

    ceiling = 197.6
    for w_idx, w in enumerate(ws):
        offset = -width / 2 if w_idx == 0 else width / 2
        color = "#4C72B0" if w == 4 else "#55A868"
        labeled_w = False
        for i in range(len(methods)):
            d = loaded[(i, w)]
            if d is None:
                continue
            if d.get("oom"):
                ax2.bar(
                    x[i] + offset,
                    ceiling,
                    width,
                    color="#FADBD8",
                    edgecolor="#C44E52",
                    hatch="///",
                    linewidth=1.0,
                )
                ax2.text(
                    x[i] + offset,
                    ceiling * 0.5,
                    "OOM\n(>197.6)",
                    ha="center",
                    va="center",
                    color="#A93226",
                    fontweight="bold",
                    fontsize=8.2,
                )
            else:
                mem = d["max_peak_memory_gb"]
                ax2.bar(
                    x[i] + offset,
                    mem,
                    width,
                    color=color,
                    edgecolor="#222222",
                    linewidth=0.6,
                    label=f"$W{{=}}{w}$" if not labeled_w else None,
                )
                labeled_w = True
                ax2.annotate(
                    f"{mem:.1f}",
                    xy=(x[i] + offset, mem),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                )

    ax2.axhline(
        ceiling,
        color="#C44E52",
        linestyle="--",
        linewidth=1.4,
        label="GB200 HBM Limit (197.6 GB)",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels([m[0] for m in methods])
    ax2.set_ylabel("Peak HBM / GPU (GB)")
    ax2.set_title("(b) ogbn-papers100M Peak GPU Memory")
    ax2.set_ylim(0, ceiling * 1.16)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper right", fontsize=8.5)

    fig.tight_layout()
    _save_fig(fig, "fullgraph_comparison_papers100m.pdf", out_dirs)


# ---------------------------------------------------------------------------
# Figure 3: ogbn-products Multi-Epoch Convergence & Time-to-Accuracy
# ---------------------------------------------------------------------------


def _extract_steady_curve(d: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    e1 = float(d["history"][0]["step_time_s"])
    med = float(d["median_step_ms"]) / 1e3
    pts = [h for h in d["history"] if h.get("val_acc") is not None]
    eps = np.array([h["epoch"] for h in pts], dtype=float)
    ts = np.array([float(h["wall_time_s"]) - e1 + med for h in pts], dtype=float)
    vals = np.array([float(h["val_acc"]) * 100.0 for h in pts], dtype=float)
    return eps, ts, vals


def plot_products_convergence(results_dir: Path, out_dirs: list[Path]) -> None:
    specs = [
        ("DGraph ($W{=}1$, Exact)", "git:9c54ff3:experiments/tmlr_baselines/results/fullgraph/convergence_products_dgraph_metis_W1_fp32.json", C_DGRAPH, "-", None, 2.3, 5),
        ("DGraph ($W{=}4$, Exact)", "convergence_products_dgraph_metis_W4_fp32.json", C_DGRAPH_RR, "--", "o", 1.9, 6),
        ("DGraph ($W{=}8$, Exact)", "convergence_products_dgraph_metis_W8_fp32.json", "#1B3B6F", ":", "x", 2.0, 7),
        ("PipeGCN-GF ($W{=}4, \\gamma{=}0.50$)", "convergence_products_pipegcn_gf_g0.50_metis_W4_fp32.json", C_PIPEGCN, "-.", None, 1.8, 4),
        ("PipeGCN-GF ($W{=}8, \\gamma{=}0.50$)", "convergence_products_pipegcn_gf_g0.50_metis_W8_fp32.json", "#66C2A5", "--", "^", 1.7, 4),
        ("PipeGCN-GF ($W{=}8, \\gamma{=}0.95$)", "convergence_products_pipegcn_gf_g0.95_metis_W8_fp32.json", "#999999", "-.", "d", 1.5, 3),
        ("Part.-and-Drop ($W{=}4$)", "git:9c54ff3:experiments/tmlr_baselines/results/fullgraph/convergence_products_partdrop_metis_W4_fp32.json", C_CAGNET1D, "-", None, 1.7, 3),
        ("Part.-and-Drop ($W{=}8$)", "git:9c54ff3:experiments/tmlr_baselines/results/fullgraph/convergence_products_partdrop_metis_W8_fp32.json", C_CAGNET15D, "--", "s", 1.7, 3),
    ]

    loaded = []
    for label, src, color, ls, marker, lw, zorder in specs:
        if src.startswith("git:"):
            d = _load_git_json(src[4:])
        else:
            d = _load_json(results_dir / src)
        if d is None:
            continue
        eps, ts, vals = _extract_steady_curve(d)
        loaded.append((label, color, ls, marker, lw, zorder, eps, ts, vals))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7))

    for label, color, ls, marker, lw, zorder, eps, ts, vals in loaded:
        kw = dict(color=color, linestyle=ls, linewidth=lw, zorder=zorder, label=label)
        if marker is not None:
            kw.update(marker=marker, markersize=4.2, markevery=6)
        ax1.plot(eps, vals, **kw)
        ax2.plot(ts, vals, **kw)

    axins = ax1.inset_axes([0.38, 0.14, 0.58, 0.46])
    late_vals = []
    for _, color, ls, marker, lw, zorder, eps, _, vals in loaded:
        mask = eps >= 150
        kw = dict(color=color, linestyle=ls, linewidth=lw * 0.9, zorder=zorder)
        if marker is not None:
            kw.update(marker=marker, markersize=3.5, markevery=5)
        axins.plot(eps[mask], vals[mask], **kw)
        late_vals.extend(vals[mask].tolist())
    if late_vals:
        y_lo = max(80.0, min(late_vals) - 0.15)
        y_hi = min(100.0, max(late_vals) + 0.12)
        axins.set_xlim(150, 302)
        axins.set_ylim(y_lo, y_hi)
    axins.grid(True, linestyle="--", alpha=0.3)
    axins.tick_params(labelsize=8.0)
    axins.set_title("Epochs 150–300", fontsize=8.5, pad=2)
    ax1.indicate_inset_zoom(axins, edgecolor="#555555", alpha=0.6)

    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Validation Accuracy (%)")
    ax1.set_title("(a) ogbn-products Convergence vs. Epoch (METIS)")
    ax1.set_xlim(0, 305)
    ax1.set_ylim(bottom=max(0.0, min(v[0] for *_, v in loaded) - 2.0), top=94.0)
    ax1.grid(True, linestyle="--", alpha=0.35)

    ax2.set_xlabel("Steady-State Training Time (s, excl. ep.-1 init)")
    ax2.set_ylabel("Validation Accuracy (%)")
    ax2.set_title("(b) Time-to-Accuracy on ogbn-products (METIS)")
    ax2.set_ylim(ax1.get_ylim())
    ax2.grid(True, linestyle="--", alpha=0.35)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=4,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=8.3,
        columnspacing=1.1,
        handlelength=2.1,
    )
    fig.tight_layout(rect=(0.0, 0.12, 1.0, 1.0))
    _save_fig(fig, "products_convergence.pdf", out_dirs)


def main(
    results_dir: str = str(_DEFAULT_RESULTS_DIR),
    fig_dir: str = str(_DEFAULT_FIG_DIR),
    manuscript_fig_dir: str = str(_DEFAULT_MANUSCRIPT_FIG_DIR),
) -> None:
    rdir = Path(results_dir)
    out_dirs = [Path(fig_dir)]
    if manuscript_fig_dir:
        out_dirs.append(Path(manuscript_fig_dir))
    plot_products_fullgraph(rdir, out_dirs)
    plot_papers100m_fullgraph(rdir, out_dirs)
    plot_products_convergence(rdir, out_dirs)


if __name__ == "__main__":
    fire.Fire(main)
