"""Generate publication-quality PDF figures for the TMLR baseline comparison.

Outputs (saved to both experiments/tmlr_baselines/figures/ and
manuscript/62eae6265a816ed77ee573d0/figures/baselines/):
  1. fullgraph_comparison_products.pdf
  2. fullgraph_comparison_papers100m.pdf
  3. nnp_exactness_vs_sampling.pdf
  4. graphcast_vs_physicsnemo.pdf
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Optional

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
import numpy as np  # noqa: E402

_THIS_DIR = Path(__file__).resolve().parent
_RESULTS_DIR = _THIS_DIR / "results"
_FIG_DIR = _THIS_DIR / "figures"
_MANUSCRIPT_FIG_DIR = (
    _THIS_DIR.parent.parent / "manuscript" / "62eae6265a816ed77ee573d0" / "figures" / "baselines"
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
        "legend.fontsize": 9.5,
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
C_DGRAPH = "#0072B2"
C_DGRAPH_RR = "#56B4E9"
C_PIPEGCN = "#009E73"
C_CAGNET1D = "#D55E00"
C_CAGNET15D = "#E69F00"
C_PYG = "#CC79A7"
C_PHYSICSNEMO = "#E69F00"
C_ALLGATHER = "#D55E00"
C_NVSHMEM = "#009E73"
C_GRAY = "#7F7F7F"


def _load_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def _save_fig(fig: plt.Figure, name: str, out_dirs: list[Path]) -> None:
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        out_path = d / name
        fig.savefig(out_path, bbox_inches="tight", dpi=300)
        print(f"[plot_results] Saved {out_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: ogbn-products Full-Graph Comparison
# ---------------------------------------------------------------------------


def plot_products_fullgraph(results_dir: Path, out_dirs: list[Path]) -> None:
    fg_dir = results_dir / "fullgraph"
    pyg_w1 = _load_json(results_dir / "pyg_w1" / "pyg_w1_results.json")

    def _get(method: str, part: str, w: int) -> Optional[dict]:
        return _load_json(fg_dir / f"{method}_products_{part}_W{w}_fp32.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # --- Panel (a): Step latency p50 vs W (METIS locality-aware regime) ---
    w1_dg = _get("dgraph", "round_robin", 1)
    series = [
        ("DGraph (METIS)", "dgraph", "metis", [2, 4, 8], C_DGRAPH, "-o", True),
        ("PipeGCN (METIS, stale)", "pipegcn", "metis", [2, 4, 8], C_PIPEGCN, "-^", True),
        ("CAGNET-1D (METIS)", "cagnet1d", "metis", [2, 4, 8], C_CAGNET1D, ":D", True),
        ("CAGNET-1.5D c=2 (METIS)", "cagnet15d", "metis", [4, 8], C_CAGNET15D, "-.v", True),
    ]
    for label, m, part, ws, color, fmt, prepend_w1 in series:
        xs, ys = [], []
        if prepend_w1 and w1_dg and not w1_dg.get("oom"):
            xs.append(1)
            ys.append(w1_dg["timing"]["p50_ms"])
        for w in ws:
            d = _get(m, part, w)
            if d and not d.get("oom") and d["timing"]["p50_ms"] is not None:
                xs.append(w)
                ys.append(d["timing"]["p50_ms"])
        if xs:
            ax1.plot(xs, ys, fmt, color=color, linewidth=2.0, markersize=6, label=label)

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
                label=f"PyG GCNConv COO W=1 ({pyg_coo['timing']['p50_ms']:.1f} ms)",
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
                label=f"PyG GCNConv CSR W=1 ({pyg_csr['timing']['p50_ms']:.1f} ms)",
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
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper right", fontsize=8.5)

    # --- Panel (b): Communication volume at W=4 and W=8 (METIS) ---
    groups = [
        ("DGraph\n(METIS)", "dgraph", "metis", C_DGRAPH),
        ("PipeGCN\n(METIS)", "pipegcn", "metis", C_PIPEGCN),
        ("CAGNET-1D\n(METIS)", "cagnet1d", "metis", C_CAGNET1D),
        ("CAGNET-1.5D\n(METIS)", "cagnet15d", "metis", C_CAGNET15D),
    ]
    x = np.arange(len(groups))
    width = 0.36
    vals_w4, vals_w8 = [], []
    for _, m, part, _ in groups:
        d4 = _get(m, part, 4)
        d8 = _get(m, part, 8)
        vals_w4.append(d4["comm_mb_per_step"] if (d4 and not d4.get("oom")) else 0.0)
        vals_w8.append(d8["comm_mb_per_step"] if (d8 and not d8.get("oom")) else 0.0)

    b4 = ax2.bar(x - width / 2, vals_w4, width, label="$W=4$ (1 node)", color="#4C72B0", edgecolor="#222222", linewidth=0.6)
    b8 = ax2.bar(x + width / 2, vals_w8, width, label="$W=8$ (2 nodes)", color="#DD8452", edgecolor="#222222", linewidth=0.6)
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
    fg_dir = results_dir / "fullgraph"
    methods = [
        ("DGraph", "dgraph", C_DGRAPH),
        ("PipeGCN\n(stale)", "pipegcn", C_PIPEGCN),
        ("CAGNET-1D", "cagnet1d", C_CAGNET1D),
        ("CAGNET-1.5D\n($c{=}2$)", "cagnet15d", C_CAGNET15D),
    ]
    ws = [4, 8]
    loaded = {
        (m, w): _load_json(fg_dir / f"{m}_papers100M_round_robin_W{w}_fp16_unnorm.json")
        for _, m, _ in methods
        for w in ws
    }
    if not any(v is not None for v in loaded.values()):
        print("[plot_results] Skipping papers100M plot (no JSONs found yet)")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    x = np.arange(len(methods))
    width = 0.36

    # --- Panel (a): Step latency (log scale due to PipeGCN W=8 allocator thrashing) ---
    non_oom_lats = [
        d["timing"]["p50_ms"]
        for d in loaded.values()
        if d is not None and not d.get("oom") and d["timing"]["p50_ms"] is not None
    ]
    max_lat = max(non_oom_lats) if non_oom_lats else 100.0
    y_bottom = 200.0
    for w_idx, w in enumerate(ws):
        offset = -width / 2 if w_idx == 0 else width / 2
        color = "#4C72B0" if w == 4 else "#55A868"
        labeled_w = False
        for i, (_, m, _) in enumerate(methods):
            d = loaded[(m, w)]
            if d is None:
                continue
            if d.get("oom"):
                bar_top = max_lat * 0.9
                ax1.bar(
                    x[i] + offset,
                    bar_top - y_bottom,
                    width,
                    bottom=y_bottom,
                    color="none",
                    edgecolor="#C44E52",
                    hatch="///",
                    linewidth=1.0,
                )
                ax1.text(
                    x[i] + offset,
                    np.sqrt(y_bottom * bar_top),
                    "OOM",
                    ha="center",
                    va="center",
                    rotation=90,
                    color="#C44E52",
                    fontweight="bold",
                    fontsize=9.5,
                )
            else:
                val = d["timing"]["p50_ms"]
                bar = ax1.bar(
                    x[i] + offset,
                    val - y_bottom,
                    width,
                    bottom=y_bottom,
                    color=color,
                    edgecolor="#222222",
                    linewidth=0.6,
                    label=f"$W={w}$" if not labeled_w else None,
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

    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in methods])
    ax1.set_ylabel("Step Latency p50 (ms, log scale)")
    ax1.set_title("(a) ogbn-papers100M Latency (FP16, Round-Robin)")
    ax1.set_ylim(y_bottom, max_lat * 2.5)
    ax1.grid(True, which="both", axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper left")

    # --- Panel (b): Peak HBM per GPU vs 197.6 GB ceiling ---
    ceiling = 197.6
    for w_idx, w in enumerate(ws):
        offset = -width / 2 if w_idx == 0 else width / 2
        color = "#4C72B0" if w == 4 else "#55A868"
        labeled_w = False
        for i, (_, m, _) in enumerate(methods):
            d = loaded[(m, w)]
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
                    fontsize=8.5,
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
                    label=f"$W={w}$" if not labeled_w else None,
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

    ax2.axhline(ceiling, color="#C44E52", linestyle="--", linewidth=1.5, label="B200 HBM3e Limit (197.6 GB)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([m[0] for m in methods])
    ax2.set_ylabel("Peak HBM per GPU (GB)")
    ax2.set_title("(b) ogbn-papers100M Peak GPU Memory")
    ax2.set_ylim(0, ceiling * 1.24)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper right", fontsize=9.0)

    fig.tight_layout()
    _save_fig(fig, "fullgraph_comparison_papers100m.pdf", out_dirs)


# ---------------------------------------------------------------------------
# Figure 3: NNP Energy & Forces Exactness vs. Approximations
# ---------------------------------------------------------------------------


def plot_nnp_exactness(results_dir: Path, out_dirs: list[Path]) -> None:
    nnp_json = _load_json(results_dir / "nnp" / "nnp_exactness.json")
    npz_path = results_dir / "nnp" / "nnp_spatial_slice.npz"
    if nnp_json is None or not npz_path.exists():
        print("[plot_results] Skipping NNP plot (missing JSON or NPZ)")
        return

    m = nnp_json["methods"]
    methods = [
        ("DGraph\n(Exact)", "dgraph_w4"),
        ("Stale\nHalo", "stale_halo_w4"),
        ("Part.-\nDrop", "partition_drop_w4"),
        ("Sample\n($k{=}16$)", "neighbor_sample_k16"),
        ("Sample\n($k{=}12$)", "neighbor_sample_k12"),
        ("Sample\n($k{=}8$)", "neighbor_sample_k8"),
    ]
    floor = 2e-5
    e_err = [max(m[k]["energy_err_mev_per_atom"], floor) for _, k in methods]
    frmse = [max(m[k]["force_rmse_mev_per_A"], floor) for _, k in methods]
    seam_frmse = [max(m[k]["seam_force_rmse_mev_per_A"], floor) for _, k in methods]

    fig = plt.figure(figsize=(14.4, 4.4))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.75, 1.0, 1.0, 1.05], wspace=0.28)

    ax0 = fig.add_subplot(gs[0, 0])
    x = np.arange(len(methods))
    w = 0.26
    ax0.bar(x - w, e_err, w, label="Energy Error (meV/atom)", color=C_PHYSICSNEMO, edgecolor="#222", linewidth=0.6)
    ax0.bar(x, frmse, w, label=r"Force RMSE ($\mathrm{meV}/\mathrm{\AA}$)", color=C_DGRAPH, edgecolor="#222", linewidth=0.6)
    ax0.bar(x + w, seam_frmse, w, label=r"Seam Force RMSE ($\mathrm{meV}/\mathrm{\AA}$)", color=C_CAGNET1D, edgecolor="#222", linewidth=0.6)
    ax0.set_yscale("log")
    ax0.set_xticks(x)
    ax0.set_xticklabels([lbl for lbl, _ in methods], fontsize=8.5)
    ax0.set_ylabel("Error vs. Exact $W{=}1$ (log scale)")
    ax0.set_title("(a) Energy & Force Exactness")
    ax0.set_ylim(1e-5, max(e_err + frmse + seam_frmse) * 35.0)
    ax0.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax0.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper left", fontsize=8.2)

    npz = np.load(npz_path)
    px, py = npz["x"], npz["y"]
    x_med = float(np.median(px))
    y_med = float(np.median(py))
    vmin = 1e-3
    vmax = max(float(np.percentile(npz["err_sample12"], 99)), float(np.percentile(npz["err_drop"], 99)), 10.0)
    norm = LogNorm(vmin=vmin, vmax=vmax)

    slices = [
        ("(b) DGraph ($W{=}4$, Exact)", np.maximum(npz["err_dgraph"], vmin)),
        ("(c) Partition-Drop ($W{=}4$)", np.maximum(npz["err_drop"], vmin)),
        ("(d) Neighbor Sample ($k{=}12$)", np.maximum(npz["err_sample12"], vmin)),
    ]
    sc = None
    for idx, (title, vals) in enumerate(slices):
        ax = fig.add_subplot(gs[0, idx + 1])
        sc = ax.scatter(px, py, c=vals, cmap="inferno", norm=norm, s=9, edgecolors="none")
        ax.axvline(x_med, color="cyan", linestyle="--", linewidth=1.0, alpha=0.85)
        ax.axhline(y_med, color="cyan", linestyle="--", linewidth=1.0, alpha=0.85)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel(r"$x$ ($\mathrm{\AA}$)", fontsize=10)
        if idx == 0:
            ax.set_ylabel(r"$y$ ($\mathrm{\AA}$)", fontsize=10)
        else:
            ax.set_yticklabels([])
        ax.set_aspect("equal", adjustable="box")

    if sc is not None:
        cbar = fig.colorbar(sc, ax=fig.axes[1:], fraction=0.025, pad=0.02)
        cbar.set_label(r"Per-Atom Force Error ($\mathrm{meV}/\mathrm{\AA}$)", fontsize=10)

    _save_fig(fig, "nnp_exactness_vs_sampling.pdf", out_dirs)


# ---------------------------------------------------------------------------
# Figure 4: GraphCast L6 Inference Comparison
# ---------------------------------------------------------------------------


def plot_graphcast(results_dir: Path, out_dirs: list[Path]) -> None:
    gc_dir = results_dir / "graphcast"
    ws = [1, 2, 4, 8]

    def _get(method: str, backend: str, w: int) -> Optional[dict]:
        return _load_json(gc_dir / f"graphcast_{method}_{backend}_W{w}_L6_H512_P16.json")

    d_nccl = {w: _get("dgraph", "nccl", w) for w in ws}
    d_nvs = _get("dgraph", "nvshmem", 2)
    pn = {w: _get("physicsnemo", "nccl", w) for w in ws}
    ag = {w: _get("allgather", "nccl", w) for w in [2, 4, 8]}

    if not any(v is not None for v in d_nccl.values()):
        print("[plot_results] Skipping GraphCast plot (no JSONs found yet)")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # --- Panel (a): Inference p50 latency vs W ---
    dg_ws = [w for w in ws if d_nccl[w] and not d_nccl[w].get("oom")]
    dg_p50 = [d_nccl[w]["p50_ms"] for w in dg_ws]
    if dg_ws:
        ax1.plot(dg_ws, dg_p50, "-o", color=C_DGRAPH, linewidth=2.2, markersize=7, label="DGraphCast (NCCL)")
        t1 = dg_p50[0] if dg_ws[0] == 1 else None
        if t1:
            ax1.plot(ws, [t1 / w for w in ws], "--", color=C_GRAY, linewidth=1.3, label="Ideal Linear ($T_1/W$)")

    if d_nvs and not d_nvs.get("oom"):
        ax1.scatter(
            [2],
            [d_nvs["p50_ms"]],
            marker="D",
            s=80,
            color=C_NVSHMEM,
            zorder=6,
            label=f"DGraphCast (NVSHMEM W=2: {d_nvs['p50_ms']:.1f} ms)",
        )

    pn_ws = [w for w in ws if pn[w] and not pn[w].get("oom")]
    if pn_ws:
        ax1.plot(
            pn_ws,
            [pn[w]["p50_ms"] for w in pn_ws],
            "-s",
            color=C_PHYSICSNEMO,
            linewidth=2.0,
            markersize=6.5,
            label="NVIDIA PhysicsNeMo (PyG)",
        )

    ag_ws = [w for w in [2, 4, 8] if ag[w] and not ag[w].get("oom")]
    if ag_ws:
        ax1.plot(
            ag_ws,
            [ag[w]["p50_ms"] for w in ag_ws],
            ":^",
            color=C_ALLGATHER,
            linewidth=2.0,
            markersize=6.5,
            label="Naive All-Gather",
        )

    ax1.set_xscale("log", base=2)
    ax1.set_xticks(ws)
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel("GPUs ($W$)")
    ax1.set_ylabel("Inference Latency p50 (ms)")
    ax1.set_title("(a) GraphCast L6 Latency ($H{=}512$, 16 Proc. Layers)")
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper right")

    # --- Panel (b): Peak HBM per GPU ---
    if dg_ws:
        ax2.plot(
            dg_ws,
            [d_nccl[w]["max_peak_memory_gb"] for w in dg_ws],
            "-o",
            color=C_DGRAPH,
            linewidth=2.2,
            markersize=7,
            label="DGraphCast (NCCL)",
        )
    if pn_ws:
        ax2.plot(
            pn_ws,
            [pn[w]["max_peak_memory_gb"] for w in pn_ws],
            "-s",
            color=C_PHYSICSNEMO,
            linewidth=2.0,
            markersize=6.5,
            label="NVIDIA PhysicsNeMo (PyG)",
        )
    if ag_ws:
        ax2.plot(
            ag_ws,
            [ag[w]["max_peak_memory_gb"] for w in ag_ws],
            ":^",
            color=C_ALLGATHER,
            linewidth=2.0,
            markersize=6.5,
            label="Naive All-Gather",
        )

    ax2.set_xscale("log", base=2)
    ax2.set_xticks(ws)
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xlabel("GPUs ($W$)")
    ax2.set_ylabel("Peak HBM per GPU (GB)")
    ax2.set_title("(b) GraphCast L6 Peak GPU Memory")
    ax2.grid(True, which="both", linestyle="--", alpha=0.35)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper right")

    fig.tight_layout()
    _save_fig(fig, "graphcast_vs_physicsnemo.pdf", out_dirs)


# ---------------------------------------------------------------------------
# Figure 5: ogbn-products Multi-Epoch Convergence & Time-to-Accuracy
# ---------------------------------------------------------------------------


def plot_products_convergence(results_dir: Path, out_dirs: list[Path]) -> None:
    fg_dir = results_dir / "fullgraph"
    specs = [
        ("DGraph ($W{=}1$, Exact)", "dgraph", 1, C_DGRAPH, "-", None, 2.3, 5),
        ("DGraph ($W{=}4$, Exact)", "dgraph", 4, C_DGRAPH_RR, "--", "o", 1.9, 6),
        ("DGraph ($W{=}8$, Exact)", "dgraph", 8, "#1B3B6F", ":", "x", 2.0, 7),
        ("PipeGCN ($W{=}4$, stale)", "pipegcn", 4, C_PIPEGCN, "-.", None, 1.8, 4),
        ("PipeGCN ($W{=}8$, stale)", "pipegcn", 8, "#66C2A5", "--", "^", 1.7, 4),
        ("Part.-and-Drop ($W{=}4$)", "partdrop", 4, C_CAGNET1D, "-", None, 1.7, 3),
        ("Part.-and-Drop ($W{=}8$)", "partdrop", 8, C_CAGNET15D, "--", "s", 1.7, 3),
    ]

    loaded = []
    for label, method, w, color, ls, marker, lw, zorder in specs:
        d = _load_json(fg_dir / f"convergence_products_{method}_metis_W{w}_fp32.json")
        if d is None:
            continue
        pts = [h for h in d["history"] if h.get("val_acc") is not None]
        if not pts:
            continue
        eps = np.array([h["epoch"] for h in pts], dtype=float)
        ts = np.array([h["wall_time_s"] for h in pts], dtype=float)
        vals = np.array([h["val_acc"] * 100.0 for h in pts], dtype=float)
        loaded.append((label, method, w, color, ls, marker, lw, zorder, eps, ts, vals))

    if len(loaded) < 2:
        print("[plot_results] Skipping products convergence plot (insufficient JSONs)")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7))

    for label, _, _, color, ls, marker, lw, zorder, eps, ts, vals in loaded:
        kw = dict(color=color, linestyle=ls, linewidth=lw, zorder=zorder, label=label)
        if marker is not None:
            kw.update(marker=marker, markersize=4.2, markevery=6)
        ax1.plot(eps, vals, **kw)
        ax2.plot(ts, vals, **kw)

    # Inset zoom in Panel (a) showing exact overlap of DGraph W=1,4,8 vs approximations
    axins = ax1.inset_axes([0.38, 0.14, 0.58, 0.46])
    late_vals = []
    for _, _, _, color, ls, marker, lw, zorder, eps, _, vals in loaded:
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

    ax2.set_xlabel("Cumulative Training Time (s)")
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
        fontsize=8.8,
        columnspacing=1.2,
        handlelength=2.2,
    )
    fig.tight_layout(rect=(0.0, 0.11, 1.0, 1.0))
    _save_fig(fig, "products_convergence.pdf", out_dirs)


def main(
    results_dir: str = str(_RESULTS_DIR),
    fig_dir: str = str(_FIG_DIR),
    manuscript_fig_dir: Optional[str] = None,
) -> None:
    rdir = Path(results_dir)
    out_dirs = [Path(fig_dir)]
    if manuscript_fig_dir:
        out_dirs.append(Path(manuscript_fig_dir))
    plot_products_fullgraph(rdir, out_dirs)
    plot_papers100m_fullgraph(rdir, out_dirs)
    plot_nnp_exactness(rdir, out_dirs)
    plot_graphcast(rdir, out_dirs)
    plot_products_convergence(rdir, out_dirs)


if __name__ == "__main__":
    fire.Fire(main)
