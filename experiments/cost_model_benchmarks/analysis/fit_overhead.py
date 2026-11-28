"""Analysis — Fit Library Overhead Bias (T_overhead).

Reads ``fitted_primitives.json`` and the small-K subset of end-to-end runs.
For each run it computes the model-predicted T_layer (without overhead), then
fits a single scalar T_overhead that minimises MAPE:

    MAPE = mean( |T_measured - (T_model + T_overhead)| / T_measured )

The subset used for fitting is controlled by ``--fit-filter``, which is
evaluated as a Python expression where each run's config fields are available
as local variables (e.g. ``"world_size <= 8"``).

Outputs ``data/fitted_overhead.json``.

Usage::

    python -m analysis.fit_overhead \\
        --primitives data/fitted_primitives.json \\
        --e2e-runs   data/e2e_*.json \\
        --fit-filter "world_size <= 8" \\
        --output     data/fitted_overhead.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from analysis import compute_forms


# ---------------------------------------------------------------------------
# Unified Hardware-Port Roofline Cost Model
# ---------------------------------------------------------------------------

def extract_roofline_net_params(
    primitives: dict,
    pingpong_intra_path: str | Path | None = None,
    pingpong_inter_path: str | Path | None = None,
) -> dict:
    """Extract launch floors (<=4 MiB median) and sustained 64 MiB effective BWs.

    Falls back to ``primitives["network"]`` if ping-pong JSONs are not supplied.
    """
    net = primitives.get("network", {})

    def _from_pingpong(path_arg, mode: str):
        if path_arg is not None:
            p = Path(path_arg)
            if p.exists():
                with open(p) as f:
                    d = json.load(f)
                ms = sorted(d["measurements"], key=lambda m: m["params"]["message_bytes"])
                small_t = [
                    float(np.median(m["trials_seconds"]))
                    for m in ms
                    if m["params"]["message_bytes"] <= 4 * 1024**2
                ]
                t_floor = float(np.median(small_t)) if small_t else float(np.median(ms[0]["trials_seconds"]))
                largest = ms[-1]
                eff_bw = float(largest["params"]["message_bytes"]) / max(
                    float(np.median(largest["trials_seconds"])), 1e-9
                )
                return t_floor, eff_bw
        p_cfg = net.get(mode, {})
        return float(p_cfg.get("latency_seconds", 0.0)), float(p_cfg.get("bandwidth_bytes_per_sec", 1e12))

    intra_tl, intra_bw = _from_pingpong(pingpong_intra_path, "intra")
    inter_tl, inter_bw = _from_pingpong(pingpong_inter_path, "inter")
    return {
        "intra_t_l": intra_tl,
        "intra_bw": intra_bw,
        "inter_t_l": inter_tl,
        "inter_bw": inter_bw,
    }


def roofline_dir_time(
    intra_bytes: float,
    inter_bytes: float,
    net_cfg: dict,
    is_multinode: bool,
    nics_per_node: int = 4,
    ranks_per_node: int = 4,
    kappa: float = 1.0,
) -> float:
    """Unified 3-term hardware-port roofline for one halo-exchange direction.

        T_dir = max(lambda_coll,
                    (C_intra + kappa * C_inter) / beta_intra,
                    C_inter / (beta_inter / ceil(r / n_nic)))

    kappa = 0.0 models disjoint fabrics (e.g. NVLink + InfiniBand/Slingshot).
    kappa = 1.0 models shared NVLink Switch ports (e.g. GB200 NVL72 MNNVL).
    """
    if intra_bytes <= 0 and inter_bytes <= 0:
        return 0.0
    t_launch = net_cfg["inter_t_l"] if (is_multinode and inter_bytes > 0) else net_cfg["intra_t_l"]
    ranks_per_nic = max(1, -(-ranks_per_node // max(1, nics_per_node)))
    t_nvlink = (intra_bytes + kappa * inter_bytes) / net_cfg["intra_bw"]
    t_inter = (inter_bytes / (net_cfg["inter_bw"] / ranks_per_nic)) if inter_bytes > 0 else 0.0
    return float(max(t_launch, t_nvlink, t_inter))


def _gather_time(nbytes: float, params: dict) -> float:
    """Evaluate the fitted Hockney gather model for a single byte count:

        T(bytes) = launch_overhead + bytes / B_gather
    """
    overhead = params.get("launch_overhead_seconds", 0.0)
    bw = params.get("bandwidth_bytes_per_sec")
    if not bw or not np.isfinite(bw):
        return overhead
    return overhead + max(nbytes, 0.0) / bw


def predict_layer_time(run_config: dict, per_rank_stats: dict | list,
                       primitives: dict, nics_per_node: int = 4,
                       include_backward: bool = True,
                       kappa: float = 1.0,
                       net_cfg: dict | None = None) -> dict:
    """Predict T_layer using max-of-rank-totals and the unified 3-term roofline."""
    F = run_config["feature_dim"]
    model_type = run_config.get("model", "gcn")
    world_size = run_config.get("world_size", 1)
    ranks_per_node = run_config.get("ranks_per_node", 1)
    elem_bytes = run_config.get("elem_bytes", 4)
    is_multinode = world_size > ranks_per_node

    if net_cfg is None:
        net_cfg = extract_roofline_net_params(primitives)

    comp_key = "backward" if include_backward else "forward"
    comp_params = primitives.get("compute", {}).get(model_type, {}).get(comp_key, None)
    if comp_params is None:
        available = sorted(primitives.get("compute", {}))
        raise ValueError(
            f"No compute fit ({comp_key}) for model {model_type!r} in fitted_primitives.json "
            f"(have: {available or 'none'}), but an end-to-end run uses it."
        )

    gath_cluster = primitives.get("gather", {}).get("clustered", {})
    gath_params = gath_cluster.get("gather", None)
    scatter_params = gath_cluster.get("scatter_add", None)

    stats_list = per_rank_stats if isinstance(per_rank_stats, list) else [per_rank_stats]
    rank_preds = []
    for st in stats_list:
        n_local = st.get("n_local", 0)
        n_halo = st.get("n_halo", 0)
        n_total = n_local + n_halo
        n_edges_local = st.get("n_edges_local")
        if n_edges_local is None:
            avg_degree = run_config.get("avg_degree", 20.0)
            n_edges_local = int(n_local * avg_degree)

        T_comp = max(compute_forms.evaluate(comp_params, n_total, n_edges_local, F), 0.0)

        intra_bytes = st.get("c_intra_bytes", 0)
        inter_bytes = st.get("c_inter_bytes", 0)
        T_comm_fwd = roofline_dir_time(
            intra_bytes, inter_bytes, net_cfg, is_multinode,
            nics_per_node=nics_per_node, ranks_per_node=ranks_per_node, kappa=kappa,
        )

        if include_backward:
            intra_bwd_bytes = st.get("c_intra_bwd_bytes", intra_bytes)
            inter_bwd_bytes = st.get("c_inter_bwd_bytes", inter_bytes)
            T_comm_bwd = roofline_dir_time(
                intra_bwd_bytes, inter_bwd_bytes, net_cfg, is_multinode,
                nics_per_node=nics_per_node, ranks_per_node=ranks_per_node, kappa=kappa,
            )
        else:
            T_comm_bwd = 0.0

        T_comm = T_comm_fwd + T_comm_bwd

        send_bytes = st.get("send_total", 0) * F * elem_bytes
        T_gather_fwd = max(_gather_time(send_bytes, gath_params), 0.0) if (gath_params and send_bytes > 0) else 0.0
        T_scatter_bwd = max(_gather_time(send_bytes, scatter_params), 0.0) if (include_backward and scatter_params and send_bytes > 0) else 0.0
        T_buffer_copy = T_gather_fwd + T_scatter_bwd

        rank_preds.append({
            "T_comp": T_comp,
            "T_intra": (intra_bytes * (2 if include_backward else 1)) / net_cfg["intra_bw"],
            "T_inter": (inter_bytes * (2 if include_backward else 1)) / net_cfg["inter_bw"],
            "T_comm_fwd": T_comm_fwd,
            "T_comm_bwd": T_comm_bwd,
            "T_comm": T_comm,
            "T_gather_fwd": T_gather_fwd,
            "T_scatter_bwd": T_scatter_bwd,
            "T_buffer_copy": T_buffer_copy,
            "T_total": T_comp + T_comm + T_buffer_copy,
        })

    return max(rank_preds, key=lambda r: r["T_total"])


# ---------------------------------------------------------------------------
# Load helpers
# ---------------------------------------------------------------------------

def load_e2e_runs(paths: list) -> list:
    runs = []
    for p in paths:
        with open(p) as f:
            data = json.load(f)
        config = data.get("config", {})
        for meas in data.get("measurements", []):
            per_rank_stats = meas.get("per_rank_stats", [{}])
            rank_meds = [
                float(np.median(st["trials_seconds"]))
                for st in per_rank_stats
                if st.get("trials_seconds")
            ]
            if rank_meds:
                meas_med = max(rank_meds)
            else:
                trials = meas.get("rank0_trials_seconds", [])
                if not trials:
                    continue
                meas_med = float(np.median(trials))
            runs.append({
                "config": config,
                "per_rank_stats": per_rank_stats[0] if per_rank_stats else {},
                "per_rank_stats_all": per_rank_stats,
                "measured_median": meas_med,
                "source_file": str(p),
            })
    return runs


def apply_filter(runs: list, filter_expr: str) -> tuple:
    """Split runs into fit and held-out sets using filter_expr."""
    if not filter_expr:
        return runs, []
    fit_runs, held_runs = [], []
    for r in runs:
        env = dict(r["config"])
        env.update(r["per_rank_stats"])
        try:
            if eval(filter_expr, {"__builtins__": {}}, env):
                fit_runs.append(r)
            else:
                held_runs.append(r)
        except Exception as e:
            print(f"[fit_overhead] Warning: filter eval failed for run ({e}), including in fit set")
            fit_runs.append(r)
    return fit_runs, held_runs


# ---------------------------------------------------------------------------
# Scalar overhead fitting
# ---------------------------------------------------------------------------

def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Return m minimising sum(weights * |values - m|)."""
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cum = np.cumsum(w)
    cutoff = cum[-1] / 2.0
    idx = int(np.searchsorted(cum, cutoff))
    idx = min(idx, len(v) - 1)
    return float(v[idx])


def fit_overhead_scalar(fit_runs: list, primitives: dict,
                        nics_per_node: int = 4,
                        kappa: float = 1.0,
                        net_cfg: dict | None = None) -> tuple:
    """Fit T_overhead to minimise MAPE on fit_runs. Returns (overhead, mape_in_sample)."""
    if not fit_runs:
        return 0.0, float("nan")

    residuals = np.array([
        r["measured_median"] - predict_layer_time(
            r["config"], r.get("per_rank_stats_all", r["per_rank_stats"]),
            primitives, nics_per_node, kappa=kappa, net_cfg=net_cfg,
        )["T_total"]
        for r in fit_runs
    ])
    T_meas = np.array([r["measured_median"] for r in fit_runs])

    overhead = weighted_median(residuals, 1.0 / T_meas)

    mape = float(np.mean([
        abs(r["measured_median"] - (predict_layer_time(
            r["config"], r.get("per_rank_stats_all", r["per_rank_stats"]),
            primitives, nics_per_node, kappa=kappa, net_cfg=net_cfg,
        )["T_total"] + overhead))
        / r["measured_median"]
        for r in fit_runs
    ]))
    return overhead, mape


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Fit T_overhead from end-to-end runs")
    p.add_argument("--primitives", type=str, required=True,
                   help="Path to fitted_primitives.json")
    p.add_argument("--e2e-runs", nargs="+", required=True, metavar="FILE")
    p.add_argument("--fit-filter", type=str, default="world_size <= 8",
                   help="Python expression evaluated per run; True → fit set")
    p.add_argument("--nics-per-node", type=int, default=4,
                   help="Network interfaces per node (topology constant).")
    p.add_argument("--kappa", type=float, default=1.0,
                   help="Shared-port coupling: 1.0 for MNNVL shared NVLink5 ports, 0.0 for disjoint NICs.")
    p.add_argument("--pingpong-intra", type=str, default=None)
    p.add_argument("--pingpong-inter", type=str, default=None)
    p.add_argument("--output", type=str, default="data/fitted_overhead.json")
    return p.parse_args()


def main():
    args = parse_args()

    with open(args.primitives) as f:
        primitives = json.load(f)

    net_cfg = extract_roofline_net_params(primitives, args.pingpong_intra, args.pingpong_inter)

    all_runs = load_e2e_runs(args.e2e_runs)
    print(f"[fit_overhead] Loaded {len(all_runs)} run(s)")

    fit_runs, held_runs = apply_filter(all_runs, args.fit_filter)
    print(f"[fit_overhead] Fit set: {len(fit_runs)}  Held-out: {len(held_runs)}")

    overhead, mape_in = fit_overhead_scalar(
        fit_runs, primitives, args.nics_per_node, kappa=args.kappa, net_cfg=net_cfg
    )
    print(f"[fit_overhead] T_overhead = {overhead*1e3:.3f} ms  in-sample MAPE = {mape_in*100:.2f}%")

    result = {
        "overhead_seconds": overhead,
        "fit_filter": args.fit_filter,
        "nics_per_node": args.nics_per_node,
        "kappa": args.kappa,
        "network_roofline_config": net_cfg,
        "num_fit_points": len(fit_runs),
        "num_held_out": len(held_runs),
        "in_sample_mape": mape_in,
        "fit_subset_runs": [
            {
                "source_file": r["source_file"],
                "world_size": r["config"].get("world_size"),
                "feature_dim": r["config"].get("feature_dim"),
                "measured_median_seconds": r["measured_median"],
            }
            for r in fit_runs
        ],
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[fit_overhead] Written to {out_path}")


if __name__ == "__main__":
    main()
