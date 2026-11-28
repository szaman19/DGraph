"""Analysis — Offline CPU Validation on Real Graphs (ogbn-products).

Evaluates DGraph's assembled GB200 cost model (``fitted_primitives.json`` +
``fitted_overhead.json``) on the 3-layer SpMM-GCN ``ogbn-products`` full-graph
benchmark (``100 -> 128 -> 128 -> 47``, ``normalize_adj=True``, FP32) for
``W in {1, 2, 4, 8}`` under cached METIS and Round-Robin partitions.

Runs completely on CPU without initializing CUDA or ``torch.distributed`` by
invoking the pure-CPU tensor primitives in ``DGraph.distributed.commInfo`` and
verifying both ``partition_sha256`` and ``comm_bytes_per_rank`` against the
measured TMLR baseline JSONs.

Usage::

    python -m analysis.eval_real_graphs \\
        --primitives data_gb200/fitted_primitives.json \\
        --overhead   data_gb200/fitted_overhead.json \\
        --output     data_gb200/real_graph_validation.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from analysis.fit_overhead import predict_layer_time

_THIS_DIR = Path(__file__).resolve().parent
_BENCH_DIR = _THIS_DIR.parent
_REPO_ROOT = _BENCH_DIR.parent.parent
_BASELINE_DIR = _REPO_ROOT / "experiments" / "tmlr_baselines"
_OGB_ROOT = _REPO_ROOT / "experiments" / "OGB" / "data"
_PARTITION_DIR = _BASELINE_DIR / "partitions"
_RESULTS_DIR = _BASELINE_DIR / "results" / "fullgraph"

# Match DGraphGCNModel on ogbn-products (100 -> 128 -> 128 -> 47, FP32)
LAYER_IN_DIMS = [100, 128, 128]
LAYER_OUT_DIMS = [128, 128, 47]
ELEM_BYTES = 4


def _partition_sha256(node_rank_placement: torch.Tensor) -> str:
    arr = node_rank_placement.detach().cpu().to(torch.int64).contiguous().numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def _load_products_edges_cpu(ogb_root: Path) -> tuple[int, torch.Tensor, torch.Tensor]:
    """Load ogbn-products edge_index [E, 2] on CPU and add self-loops (normalize_adj=True)."""
    if str(_BASELINE_DIR) not in sys.path:
        sys.path.insert(0, str(_BASELINE_DIR))
    import common as bl_common
    from fullgraph._loss import prepare_graph_edges

    num_nodes, _, edge_index_e2, _, _ = bl_common.load_ogb_raw("products", root_dir=ogb_root)
    edge_index_norm, _ = prepare_graph_edges(
        edge_index_e2, num_nodes=num_nodes, normalize_adj=True, dtype=torch.float32
    )
    return num_nodes, edge_index_e2, edge_index_norm


def _load_partition_cpu(num_nodes: int, world_size: int, mode: str, partition_dir: Path) -> torch.Tensor:
    from DGraph.data.graph import get_round_robin_node_rank_map

    if world_size == 1:
        return torch.zeros(num_nodes, dtype=torch.long)
    if mode == "round_robin":
        return get_round_robin_node_rank_map(num_nodes, world_size)
    if mode == "metis":
        cache_path = partition_dir / f"products_metis_W{world_size}.pt"
        if not cache_path.exists():
            raise FileNotFoundError(f"Cached METIS partition not found: {cache_path}")
        part = torch.load(cache_path, map_location="cpu", weights_only=True).to(torch.long)
        assert part.numel() == num_nodes, (
            f"Partition {cache_path} has {part.numel()} nodes, expected {num_nodes}"
        )
        return part
    raise ValueError(f"Unsupported partition mode: {mode}")


def _build_per_rank_stats_cpu(
    edge_index_norm: torch.Tensor,
    part: torch.Tensor,
    world_size: int,
    ranks_per_node: int,
) -> list[dict]:
    """Compute exact CommunicationPattern-derived per-rank stats on CPU."""
    from DGraph.distributed.commInfo import (
        compute_boundary_vertices,
        compute_halo_vertices,
        compute_local_edge_list,
        compute_local_vertices,
        compute_recv_offsets,
    )

    send_counts_rows = []
    base_stats = []
    for r in range(world_size):
        local_verts = compute_local_vertices(part, r)
        halo_verts = compute_halo_vertices(edge_index_norm, part, r)
        local_edges = compute_local_edge_list(edge_index_norm, part, local_verts, halo_verts, r)
        _, send_off = compute_boundary_vertices(edge_index_norm, part, local_verts, r, world_size)
        send_counts = send_off[1:] - send_off[:-1]
        send_counts_rows.append(send_counts)
        base_stats.append({
            "rank": r,
            "n_local": int(local_verts.numel()),
            "n_halo": int(halo_verts.numel()),
            "n_edges_local": int(local_edges.shape[0]),
            "send_total": int(send_off[-1].item()),
            "send_counts": send_counts.tolist(),
        })

    comm_map = torch.stack(send_counts_rows, dim=0)
    per_rank_stats = []
    for r in range(world_size):
        recv_off, _ = compute_recv_offsets(comm_map, r)
        recv_counts = (recv_off[1:] - recv_off[:-1]).tolist()
        send_counts = base_stats[r]["send_counts"]
        my_node = r // ranks_per_node

        intra_halo = sum(
            int(c) for src_r, c in enumerate(recv_counts)
            if src_r != r and (src_r // ranks_per_node) == my_node
        )
        inter_halo = sum(
            int(c) for src_r, c in enumerate(recv_counts)
            if src_r != r and (src_r // ranks_per_node) != my_node
        )
        intra_send = sum(
            int(c) for dst_r, c in enumerate(send_counts)
            if dst_r != r and (dst_r // ranks_per_node) == my_node
        )
        inter_send = sum(
            int(c) for dst_r, c in enumerate(send_counts)
            if dst_r != r and (dst_r // ranks_per_node) != my_node
        )

        per_rank_stats.append({
            "rank": r,
            "n_local": base_stats[r]["n_local"],
            "n_halo": base_stats[r]["n_halo"],
            "n_edges_local": base_stats[r]["n_edges_local"],
            "intra_halo_size": intra_halo,
            "inter_halo_size": inter_halo,
            "intra_send_size": intra_send,
            "inter_send_size": inter_send,
            "send_total": base_stats[r]["send_total"],
            "recv_total": int(recv_off[-1].item()),
        })
    return per_rank_stats


def _predict_3layer_step(
    per_rank_stats: list[dict],
    ranks_per_node: int,
    nics_per_node: int,
    primitives: dict,
    overhead_per_layer_s: float,
) -> dict:
    """Sum 3-layer SpMM-GCN cost-model predictions per rank and take max-rank step time."""
    num_layers = len(LAYER_IN_DIMS)
    rank_totals = []

    for st in per_rank_stats:
        t_comp = 0.0
        t_comm_fwd = 0.0
        t_comm_bwd = 0.0
        t_comm = 0.0
        t_gather_fwd = 0.0
        t_scatter_bwd = 0.0
        t_buf = 0.0
        layer_details = []

        for layer_idx, (f_in, f_out) in enumerate(zip(LAYER_IN_DIMS, LAYER_OUT_DIMS), start=1):
            cfg = {
                "feature_dim": f_in,
                "model": "gcn_spmm",
                "ranks_per_node": ranks_per_node,
                "elem_bytes": ELEM_BYTES,
            }
            stats_l = {
                "n_local": st["n_local"],
                "n_halo": st["n_halo"],
                "n_edges_local": st["n_edges_local"],
                "c_intra_bytes": st["intra_halo_size"] * f_in * ELEM_BYTES,
                "c_inter_bytes": st["inter_halo_size"] * f_in * ELEM_BYTES,
                "c_intra_bwd_bytes": st["intra_send_size"] * f_in * ELEM_BYTES,
                "c_inter_bwd_bytes": st["inter_send_size"] * f_in * ELEM_BYTES,
                "send_total": st["send_total"],
            }
            bd = predict_layer_time(
                cfg, stats_l, primitives, nics_per_node=nics_per_node, include_backward=True
            )
            t_comp += bd["T_comp"]
            t_comm_fwd += bd["T_comm_fwd"]
            t_comm_bwd += bd["T_comm_bwd"]
            t_comm += bd["T_comm"]
            t_gather_fwd += bd["T_gather_fwd"]
            t_scatter_bwd += bd["T_scatter_bwd"]
            t_buf += bd["T_buffer_copy"]
            layer_details.append({
                "layer": layer_idx,
                "in_dim": f_in,
                "out_dim": f_out,
                "T_comp_ms": bd["T_comp"] * 1e3,
                "T_comm_ms": bd["T_comm"] * 1e3,
                "T_buffer_copy_ms": bd["T_buffer_copy"] * 1e3,
                "T_total_no_oh_ms": bd["T_total"] * 1e3,
            })

        t_oh_total = num_layers * overhead_per_layer_s
        t_step = t_comp + t_comm + t_buf + t_oh_total
        rank_totals.append({
            "rank": st["rank"],
            "n_local": st["n_local"],
            "n_halo": st["n_halo"],
            "n_edges_local": st["n_edges_local"],
            "intra_halo_size": st["intra_halo_size"],
            "inter_halo_size": st["inter_halo_size"],
            "send_total": st["send_total"],
            "recv_total": st["recv_total"],
            "T_comp_ms": t_comp * 1e3,
            "T_comm_fwd_ms": t_comm_fwd * 1e3,
            "T_comm_bwd_ms": t_comm_bwd * 1e3,
            "T_comm_ms": t_comm * 1e3,
            "T_gather_fwd_ms": t_gather_fwd * 1e3,
            "T_scatter_bwd_ms": t_scatter_bwd * 1e3,
            "T_buffer_copy_ms": t_buf * 1e3,
            "T_overhead_ms": t_oh_total * 1e3,
            "T_step_ms": t_step * 1e3,
            "layers": layer_details,
        })

    bottleneck = max(rank_totals, key=lambda x: x["T_step_ms"])
    return {
        "predicted_step_ms_max_rank": bottleneck["T_step_ms"],
        "predicted_step_ms_mean_rank": float(np.mean([x["T_step_ms"] for x in rank_totals])),
        "predicted_step_ms_rank0": rank_totals[0]["T_step_ms"],
        "bottleneck_rank": bottleneck["rank"],
        "bottleneck_breakdown_ms": {
            "T_comp_ms": bottleneck["T_comp_ms"],
            "T_comm_fwd_ms": bottleneck["T_comm_fwd_ms"],
            "T_comm_bwd_ms": bottleneck["T_comm_bwd_ms"],
            "T_comm_ms": bottleneck["T_comm_ms"],
            "T_gather_fwd_ms": bottleneck["T_gather_fwd_ms"],
            "T_scatter_bwd_ms": bottleneck["T_scatter_bwd_ms"],
            "T_buffer_copy_ms": bottleneck["T_buffer_copy_ms"],
            "T_overhead_ms": bottleneck["T_overhead_ms"],
        },
        "per_rank": rank_totals,
    }


def parse_args():
    p = argparse.ArgumentParser(description="Offline CPU cost-model validation on ogbn-products")
    p.add_argument("--primitives", type=str, default=str(_BENCH_DIR / "data_gb200" / "fitted_primitives.json"))
    p.add_argument("--overhead", type=str, default=str(_BENCH_DIR / "data_gb200" / "fitted_overhead.json"))
    p.add_argument("--ogb-root", type=str, default=str(_OGB_ROOT))
    p.add_argument("--partition-dir", type=str, default=str(_PARTITION_DIR))
    p.add_argument("--results-dir", type=str, default=str(_RESULTS_DIR))
    p.add_argument("--gpus-per-node", type=int, default=4)
    p.add_argument("--output", type=str, default=str(_BENCH_DIR / "data_gb200" / "real_graph_validation.json"))
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.primitives) as f:
        primitives = json.load(f)
    with open(args.overhead) as f:
        overhead_data = json.load(f)

    overhead_s = overhead_data.get("overhead_seconds", 0.0)
    nics_per_node = overhead_data.get("nics_per_node", 4)

    t0 = time.time()
    num_nodes, _, edge_index_norm = _load_products_edges_cpu(Path(args.ogb_root))
    print(
        f"[eval_real_graphs] Loaded ogbn-products on CPU in {time.time() - t0:.1f}s: "
        f"|V|={num_nodes:,}, |E_norm|={edge_index_norm.shape[0]:,}"
    )

    configs = [
        (1, "round_robin"),
        (2, "metis"),
        (2, "round_robin"),
        (4, "metis"),
        (4, "round_robin"),
        (8, "metis"),
        (8, "round_robin"),
    ]

    entries = []
    lookup = {}
    for W, part_mode in configs:
        ranks_per_node = min(W, args.gpus_per_node)
        part = _load_partition_cpu(num_nodes, W, part_mode, Path(args.partition_dir))
        sha = _partition_sha256(part)

        res_path = Path(args.results_dir) / f"dgraph_products_{part_mode}_W{W}_fp32.json"
        with open(res_path) as f:
            meas_json = json.load(f)

        if sha != meas_json["partition_sha256"]:
            raise RuntimeError(
                f"Partition SHA mismatch for W={W} {part_mode}: "
                f"computed {sha} != measured {meas_json['partition_sha256']}"
            )

        per_rank_stats = _build_per_rank_stats_cpu(edge_index_norm, part, W, ranks_per_node)
        computed_comm_bytes = [
            sum(st["send_total"] * f_in * ELEM_BYTES * 2 for f_in in LAYER_IN_DIMS)
            for st in per_rank_stats
        ]
        if computed_comm_bytes != meas_json["comm_bytes_per_rank"]:
            raise RuntimeError(
                f"comm_bytes_per_rank mismatch for W={W} {part_mode}: "
                f"{computed_comm_bytes} != {meas_json['comm_bytes_per_rank']}"
            )

        pred = _predict_3layer_step(
            per_rank_stats,
            ranks_per_node=ranks_per_node,
            nics_per_node=nics_per_node,
            primitives=primitives,
            overhead_per_layer_s=overhead_s,
        )

        meas_p50_ms = float(meas_json["timing"]["p50_ms"])
        meas_mean_ms = float(meas_json["timing"]["mean_ms"])
        pred_ms = pred["predicted_step_ms_max_rank"]
        abs_err_ms = abs(pred_ms - meas_p50_ms)
        rel_err = abs_err_ms / meas_p50_ms
        signed_err = (pred_ms - meas_p50_ms) / meas_p50_ms

        entry = {
            "dataset": "ogbn-products",
            "world_size": W,
            "ranks_per_node": ranks_per_node,
            "partition": part_mode,
            "partition_sha256": sha,
            "measured_p50_ms": meas_p50_ms,
            "measured_mean_ms": meas_mean_ms,
            "comm_mb_per_step": float(meas_json["comm_mb_per_step"]),
            "predicted_step_ms": pred_ms,
            "predicted_step_ms_mean_rank": pred["predicted_step_ms_mean_rank"],
            "predicted_step_ms_rank0": pred["predicted_step_ms_rank0"],
            "absolute_error_ms": abs_err_ms,
            "relative_error": rel_err,
            "signed_relative_error": signed_err,
            "bottleneck_rank": pred["bottleneck_rank"],
            "bottleneck_breakdown_ms": pred["bottleneck_breakdown_ms"],
            "per_rank": pred["per_rank"],
        }
        entries.append(entry)
        lookup[(W, part_mode)] = entry

    ratios = []
    for W in (2, 4, 8):
        m_ent = lookup[(W, "metis")]
        r_ent = lookup[(W, "round_robin")]
        meas_ratio = r_ent["measured_p50_ms"] / m_ent["measured_p50_ms"]
        pred_ratio = r_ent["predicted_step_ms"] / m_ent["predicted_step_ms"]
        ratios.append({
            "world_size": W,
            "measured_rr_over_metis_ratio": meas_ratio,
            "predicted_rr_over_metis_ratio": pred_ratio,
            "measured_metis_vs_rr_ratio": m_ent["measured_p50_ms"] / r_ent["measured_p50_ms"],
            "predicted_metis_vs_rr_ratio": m_ent["predicted_step_ms"] / r_ent["predicted_step_ms"],
            "ratio_relative_error": abs(pred_ratio - meas_ratio) / meas_ratio,
        })

    all_rel = [e["relative_error"] for e in entries]
    dist_rel = [e["relative_error"] for e in entries if e["world_size"] > 1]

    summary = {
        "dataset": "ogbn-products",
        "architecture": {
            "in_dim": 100,
            "hidden_dim": 128,
            "out_dim": 47,
            "num_layers": 3,
            "layer_in_dims": LAYER_IN_DIMS,
            "layer_out_dims": LAYER_OUT_DIMS,
            "normalize_adj": True,
            "dtype": "fp32",
        },
        "num_nodes": num_nodes,
        "num_edges_normalized": int(edge_index_norm.shape[0]),
        "overhead_per_layer_ms": overhead_s * 1e3,
        "nics_per_node": nics_per_node,
        "mape_all": float(np.mean(all_rel)),
        "mape_distributed_W2_4_8": float(np.mean(dist_rel)),
        "entries": entries,
        "metis_vs_round_robin_ratios": ratios,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== ogbn-products 3-Layer SpMM-GCN Offline Cost-Model Validation ===")
    print(
        f"{'W':>2} {'Partition':<11} {'Meas(ms)':>9} {'Pred(ms)':>9} {'RelErr':>8} "
        f"{'T_comp':>8} {'T_comm':>8} {'T_buf':>7} {'T_oh':>6} {'CommMB':>8}"
    )
    print("-" * 88)
    for e in entries:
        bd = e["bottleneck_breakdown_ms"]
        print(
            f"{e['world_size']:>2} {e['partition']:<11} "
            f"{e['measured_p50_ms']:9.2f} {e['predicted_step_ms']:9.2f} "
            f"{e['relative_error']*100:7.2f}% "
            f"{bd['T_comp_ms']:8.2f} {bd['T_comm_ms']:8.2f} "
            f"{bd['T_buffer_copy_ms']:7.2f} {bd['T_overhead_ms']:6.2f} "
            f"{e['comm_mb_per_step']:8.1f}"
        )

    print("\n=== Round-Robin / METIS Step-Latency Ratios (W in {2, 4, 8}) ===")
    for r in ratios:
        print(
            f"W={r['world_size']}: Meas RR/METIS={r['measured_rr_over_metis_ratio']:.3f}x  "
            f"Pred RR/METIS={r['predicted_rr_over_metis_ratio']:.3f}x  "
            f"(METIS/RR meas={r['measured_metis_vs_rr_ratio']:.3f}, "
            f"pred={r['predicted_metis_vs_rr_ratio']:.3f}, "
            f"err={r['ratio_relative_error']*100:.2f}%)"
        )

    print(
        f"\nAggregate MAPE: all (W=1..8) = {summary['mape_all']*100:.2f}% | "
        f"distributed (W=2,4,8) = {summary['mape_distributed_W2_4_8']*100:.2f}%"
    )
    print(f"[eval_real_graphs] Written to {out_path}")


if __name__ == "__main__":
    main()
