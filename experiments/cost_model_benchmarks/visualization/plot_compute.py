"""Visualization — GNN Compute Primitive Runtime.

Two-panel figure: GCN-like (left) vs. edge-conditioned (right).
Each panel shows forward runtime vs. the swept variable (vertices or edges)
with the fitted linear model overlaid.

Usage::

    python -m visualization.plot_compute \\
        --gcn-vertex  data/compute_gcn_vswp.json \\
        --gcn-edge    data/compute_gcn_eswp.json \\
        --edge-vertex data/compute_edge_vswp.json \\
        --edge-edge   data/compute_edge_eswp.json \\
        --primitives  data/fitted_primitives.json \\
        --output      figures/compute
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from analysis import compute_forms

COLORS = {"gcn": "#009E73", "edge": "#D55E00", "gcn_spmm": "#0072B2"}
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 12.0,
        "axes.titlesize": 13.0,
        "axes.labelsize": 12.5,
        "legend.fontsize": 10.5,
        "xtick.labelsize": 11.0,
        "ytick.labelsize": 11.0,
        "axes.linewidth": 0.85,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 300,
        "text.usetex": False,
    }
)


def load_compute_file(path: str, timing_key: str = "forward_trials_seconds"):
    """Returns (sweep, rows, feature_dim).

    feature_dim must come from the data: T_comp's fitted form is a function of
    F now, so evaluating the fit for the overlay needs the F this file was
    measured at. One file is always a single (model, F) cell.
    """
    with open(path) as f:
        data = json.load(f)
    sweep = data["config"]["sweep"]
    feature_dim = data["config"]["feature_dim"]
    rows = []
    for meas in data["measurements"]:
        trials = np.array(meas[timing_key])
        rows.append(
            (
                meas["params"]["sweep_value"],
                meas["params"]["num_vertices"],
                meas["params"]["num_edges"],
                float(np.median(trials)),
                float(np.percentile(trials, 25)),
                float(np.percentile(trials, 75)),
            )
        )
    rows.sort(key=lambda r: r[0])
    return sweep, rows, feature_dim


def fitted_compute(sweep_vals, fixed_val, sweep, model_type, primitives, feature_dim):
    """Evaluate the fitted T_comp curve for the overlay.

    Delegates to analysis.compute_forms rather than unpacking coefficients by
    name: fit_compute chooses its design matrix per layer type and per whether
    F was swept, so the coefficient *names* vary ("coeff_V"/"coeff_E" only
    exist in the fixed-F legacy form; the F-dependent forms use
    "coeff_EF2"/"coeff_EF"/"coeff_VF"). Reading them directly here is what
    raised KeyError: 'coeff_V' once the F sweep made the form edge_centric.
    """
    params = primitives.get("compute", {}).get(model_type, {}).get("forward", None)
    if params is None:
        return None
    if sweep == "vertices":
        V_arr = np.array(sweep_vals, dtype=float)
        E_arr = np.full_like(V_arr, fixed_val)
    else:
        E_arr = np.array(sweep_vals, dtype=float)
        V_arr = np.full_like(E_arr, fixed_val)
    # evaluate() returns a scalar, so map it over the sweep.
    return np.array([
        compute_forms.evaluate(params, v, e, feature_dim)
        for v, e in zip(V_arr, E_arr)
    ])


def _fmt_sci(val: int) -> str:
    if val <= 0:
        return "0"
    exp = int(np.floor(np.log10(val)))
    mant = val / (10 ** exp)
    if abs(mant - 1.0) < 1e-6:
        return rf"$10^{{{exp}}}$"
    return rf"${mant:g}\times 10^{{{exp}}}$"


def plot_one_panel(ax, rows, sweep, fixed_val, model_type, primitives, color, col_title,
                   feature_dim, show_ylabel=True, show_title=False):
    xvals = [r[0] for r in rows]
    meds = np.array([r[3] for r in rows]) * 1e3
    lo = np.array([r[3] - r[4] for r in rows]) * 1e3
    hi = np.array([r[5] - r[3] for r in rows]) * 1e3

    ax.errorbar(
        xvals,
        meds,
        yerr=[lo, hi],
        fmt="o",
        markersize=5.5,
        color=color,
        capsize=2.8,
        linewidth=1.2,
        elinewidth=1.1,
        label="Measured (IQR)",
    )

    fit = fitted_compute(xvals, fixed_val, sweep, model_type, primitives, feature_dim)
    if fit is not None:
        ax.plot(xvals, fit * 1e3, "--", color=color, linewidth=1.8, label="Model fit")

    xlabel = r"Vertices $|\mathcal{V}\,|$" if sweep == "vertices" else r"Edges $|\mathcal{E}\,|$"
    ax.set_xlabel(xlabel, fontsize=13.5)
    if show_ylabel:
        ax.set_ylabel("Forward Time (ms)", fontsize=13.5)
    if show_title:
        ax.set_title(col_title, pad=8, fontsize=14.0)
    ax.set_xscale("log")

    all_y = np.concatenate([meds, fit * 1e3]) if fit is not None else meds
    ymax = float(np.max(all_y))
    ymin = float(np.min(all_y))
    if ymax / max(ymin, 1e-9) >= 8.0:
        ax.set_yscale("log")
        ax.set_ylim(bottom=max(ymin * 0.65, 1e-2), top=ymax * 2.8)
        ticks = [0.2, 0.5, 1, 2] if ymax <= 3.0 else [0.3, 1, 3, 6]
        ax.yaxis.set_major_locator(mticker.FixedLocator(ticks))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_locator(mticker.NullLocator())
    else:
        top_mult = 1.75 if float(meds[0]) > 0.65 * ymax else 1.48
        ax.set_ylim(bottom=0.0, top=ymax * top_mult)

    fixed_sym = r"$|\mathcal{E}|$" if sweep == "vertices" else r"$|\mathcal{V}|$"
    fixed_str = f"Fixed {fixed_sym} = {_fmt_sci(int(fixed_val))}, $F={feature_dim}$"
    ax.legend(
        loc="upper left",
        title=fixed_str,
        title_fontsize=10.5,
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        fontsize=10.5,
    )
    ax.tick_params(labelsize=11.5)
    ax.grid(True, which="major", linestyle="--", linewidth=0.5, alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def parse_args():
    p = argparse.ArgumentParser(description="Plot GNN compute primitive results")
    p.add_argument("--gcn-vertex", type=str, default=None)
    p.add_argument("--gcn-edge", type=str, default=None)
    p.add_argument("--edge-vertex", type=str, default=None)
    p.add_argument("--edge-edge", type=str, default=None)
    p.add_argument("--spmm-vertex", type=str, default=None,
                   help="Vertex sweep for the SpMM GCN layer (--model gcn_spmm)")
    p.add_argument("--spmm-edge", type=str, default=None,
                   help="Edge sweep for the SpMM GCN layer (--model gcn_spmm)")
    p.add_argument("--primitives", type=str, default=None)
    p.add_argument("--output", type=str, default="figures/compute")
    return p.parse_args()


def main():
    args = parse_args()
    primitives = {}
    if args.primitives:
        with open(args.primitives) as f:
            primitives = json.load(f)

    # Columns = layer variant, rows = sweep direction. The previous version
    # built a 1x2 grid from the *edge* sweeps only, leaving --gcn-vertex and
    # --edge-vertex parsed but never plotted, while the caption described a
    # two-row layout that did not exist. Only columns with at least one file
    # are drawn, so passing a subset still produces a sensible figure.
    columns = [
        ("gcn", "GCN (Gather–Scatter)", args.gcn_vertex, args.gcn_edge),
        ("edge", "Edge-Conditioned MPNN", args.edge_vertex, args.edge_edge),
        ("gcn_spmm", "GCN (SpMM)", args.spmm_vertex, args.spmm_edge),
    ]
    columns = [c for c in columns if c[2] or c[3]]
    if not columns:
        raise SystemExit(
            "[plot_compute] No input files given. Pass at least one of "
            "--gcn-vertex/--gcn-edge/--edge-vertex/--edge-edge/"
            "--spmm-vertex/--spmm-edge."
        )

    ncols = len(columns)
    fig, axes = plt.subplots(2, ncols, figsize=(4.5 * ncols, 6.4), squeeze=False)

    panel_map = []
    for col, (model_type, title, vpath, epath) in enumerate(columns):
        panel_map.append((model_type, vpath, axes[0][col], title, col == 0, True))
        panel_map.append((model_type, epath, axes[1][col], title, col == 0, False))

    for model_type, path, ax, title, show_yl, show_tl in panel_map:
        if path is None:
            ax.set_visible(False)
            continue
        sweep, rows, feature_dim = load_compute_file(path)
        fixed_val = rows[0][2] if sweep == "vertices" else rows[0][1]  # E or V fixed
        plot_one_panel(
            ax,
            rows,
            sweep,
            fixed_val,
            model_type,
            primitives,
            COLORS[model_type],
            title,
            feature_dim,
            show_ylabel=show_yl,
            show_title=show_tl,
        )

    # fig.suptitle("GNN Compute Primitive: Forward Runtime vs. Graph Size", fontsize=10)
    fig.tight_layout()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out) + ".pdf", bbox_inches="tight")
    fig.savefig(str(out) + ".png", bbox_inches="tight", dpi=300)
    print(f"[plot_compute] Saved {out}.pdf and {out}.png")
    forms = sorted({
        primitives.get("compute", {}).get(m, {}).get("forward", {}).get("form")
        for m, _, _, _ in columns
    } - {None})
    form_expr = {
        "legacy_VE": "$a|V| + b|E| + c$",
        "edge_centric": "$a|E|F^2 + b|E|F + c|V|F + d$",
        "vertex_centric": "$a|V|F^2 + b|E|F + c|V|F + d$",
    }
    # Older fitted_primitives.json files predate the "form" key; evaluate()
    # treats those as legacy_VE, so say so rather than emitting a bare phrase.
    fitted_desc = (
        " / ".join(form_expr.get(f, f) for f in forms)
        if forms
        else form_expr["legacy_VE"]
    )
    print(
        "Caption: Forward runtime of a single GNN layer vs. subgraph size "
        "(vertex sweep top row, edge sweep bottom row) for "
        + ", ".join(t for _, t, _, _ in columns)
        + " message functions. Dashed lines: fitted model "
        + fitted_desc
        + ". Error bars span IQR over 50+ trials."
    )


if __name__ == "__main__":
    main()
