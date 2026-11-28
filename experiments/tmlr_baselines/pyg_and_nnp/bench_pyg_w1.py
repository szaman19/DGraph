#!/usr/bin/env python3
"""Track 2 — Single-GPU (W=1) PyG vs. DGraph strength & parity benchmark.

Compares:
  (a) 3-layer GCN on ogbn-arxiv and ogbn-products (FP32, hidden_dims=128):
      - pyg_coo: PyG GCNConv with COO edge_index [2, E]
      - pyg_csr: PyG GCNConv with torch.sparse_csr_tensor
      - dgraph_w1: DGraph PrecomputedTransposeSpMM + Linear
  (b) 1-layer Edge-Conditioned MPNN on synthetic Erdos-Renyi graph (fwd+bwd):
      - pyg_mp: PyG MessagePassing(aggr='add')
      - dgraph_w1_edge: DGraph Gather-Message-Scatter (scatter_add_)

Saves standardized JSON results to:
  experiments/tmlr_baselines/results/pyg_w1/pyg_w1_results.json
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, MessagePassing

import common

_THIS_DIR = Path(__file__).resolve().parent
_DEFAULT_OUTPUT = (
    _THIS_DIR.parent / "results" / "pyg_w1" / "pyg_w1_results.json"
)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class PyGGCN(nn.Module):
    """3-layer stock PyG GCNConv model (ReLU after layers 1 & 2)."""

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int):
        super().__init__()
        self.convs = nn.ModuleList(
            [
                GCNConv(
                    in_channels,
                    hidden_channels,
                    cached=True,
                    normalize=True,
                    add_self_loops=True,
                ),
                GCNConv(
                    hidden_channels,
                    hidden_channels,
                    cached=True,
                    normalize=True,
                    add_self_loops=True,
                ),
                GCNConv(
                    hidden_channels,
                    out_channels,
                    cached=True,
                    normalize=True,
                    add_self_loops=True,
                ),
            ]
        )

    def forward(self, x: torch.Tensor, adj) -> torch.Tensor:
        h = F.relu(self.convs[0](x, adj))
        h = F.relu(self.convs[1](h, adj))
        return self.convs[2](h, adj)


class DGraphW1GCN(nn.Module):
    """3-layer DGraph W=1 GCN using PrecomputedTransposeSpMM."""

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int):
        super().__init__()
        self.lins = nn.ModuleList(
            [
                nn.Linear(in_channels, hidden_channels),
                nn.Linear(hidden_channels, hidden_channels),
                nn.Linear(hidden_channels, out_channels),
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        adj_csr: torch.Tensor,
        adj_t_csr: torch.Tensor,
    ) -> torch.Tensor:
        h = common.PrecomputedTransposeSpMM.apply(adj_csr, adj_t_csr, x)
        h = F.relu(self.lins[0](h))
        h = common.PrecomputedTransposeSpMM.apply(adj_csr, adj_t_csr, h)
        h = F.relu(self.lins[1](h))
        h = common.PrecomputedTransposeSpMM.apply(adj_csr, adj_t_csr, h)
        return self.lins[2](h)


class PyGEdgeMPNN(MessagePassing):
    """1-layer edge-conditioned MPNN using stock PyG MessagePassing."""

    def __init__(self, feat_dim: int, edge_dim: int, hidden_dim: int):
        super().__init__(aggr="add")
        self.mlp = nn.Sequential(
            nn.Linear(2 * feat_dim + edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, feat_dim),
        )

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor
    ) -> torch.Tensor:
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(
        self, x_j: torch.Tensor, x_i: torch.Tensor, edge_attr: torch.Tensor
    ) -> torch.Tensor:
        return self.mlp(torch.cat([x_j, x_i, edge_attr], dim=-1))


class DGraphW1EdgeMPNN(nn.Module):
    """1-layer DGraph Gather-Message-Scatter edge-conditioned MPNN."""

    def __init__(self, feat_dim: int, edge_dim: int, hidden_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * feat_dim + edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, feat_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        h_src = x[src]
        h_dst = x[dst]
        msg = self.mlp(torch.cat([h_src, h_dst, edge_attr], dim=-1))
        out = torch.zeros(x.size(0), msg.size(1), dtype=msg.dtype, device=msg.device)
        out.scatter_add_(0, dst.unsqueeze(-1).expand(-1, msg.size(-1)), msg)
        return out


# ---------------------------------------------------------------------------
# Weight copy & parity helpers
# ---------------------------------------------------------------------------


def copy_gcn_weights(src_pyg: PyGGCN, dst_dgraph: DGraphW1GCN) -> None:
    """Copy exact Linear weights & biases from PyGGCN to DGraphW1GCN."""
    with torch.no_grad():
        for conv, lin in zip(src_pyg.convs, dst_dgraph.lins):
            lin.weight.copy_(conv.lin.weight)
            lin.bias.copy_(conv.bias)


def copy_edge_mpnn_weights(
    src_pyg: PyGEdgeMPNN, dst_dgraph: DGraphW1EdgeMPNN
) -> None:
    """Copy exact MLP parameters from PyGEdgeMPNN to DGraphW1EdgeMPNN."""
    dst_dgraph.mlp.load_state_dict(src_pyg.mlp.state_dict())


def _compare_tensors(ref: torch.Tensor, cmp: torch.Tensor) -> dict:
    diff = (ref - cmp).abs()
    rel = diff / (ref.abs() + 1e-8)
    return {
        "max_abs_diff": float(diff.max().item()),
        "mean_abs_diff": float(diff.mean().item()),
        "max_rel_diff": float(rel.max().item()),
        "allclose_1e5": bool(torch.allclose(ref, cmp, rtol=1e-5, atol=1e-5)),
        "allclose_1e4_1e5": bool(torch.allclose(ref, cmp, rtol=1e-4, atol=1e-5)),
    }


def check_gcn_parity(
    model_a: nn.Module,
    fn_a: Callable[[], torch.Tensor],
    params_a: list[tuple[str, torch.Tensor]],
    model_b: nn.Module,
    fn_b: Callable[[], torch.Tensor],
    params_b: list[tuple[str, torch.Tensor]],
    train_idx: torch.Tensor,
    labels: torch.Tensor,
    strict_atol: Optional[float] = None,
) -> dict:
    """Compare forward logits and parameter gradients between two GCN models."""
    criterion = nn.CrossEntropyLoss()
    model_a.zero_grad(set_to_none=True)
    model_b.zero_grad(set_to_none=True)

    out_a = fn_a()
    loss_a = criterion(out_a[train_idx], labels[train_idx])
    loss_a.backward()

    out_b = fn_b()
    loss_b = criterion(out_b[train_idx], labels[train_idx])
    loss_b.backward()

    fwd_stats = _compare_tensors(out_a.detach(), out_b.detach())

    grad_diffs = {}
    max_grad_abs = 0.0
    max_grad_mean = 0.0
    all_grad_close_1e4 = True
    for (name_a, p_a), (name_b, p_b) in zip(params_a, params_b):
        assert p_a.grad is not None and p_b.grad is not None, (
            f"Missing grad for {name_a} / {name_b}"
        )
        g_stats = _compare_tensors(p_a.grad.detach(), p_b.grad.detach())
        grad_diffs[f"{name_a}_vs_{name_b}"] = g_stats
        max_grad_abs = max(max_grad_abs, g_stats["max_abs_diff"])
        max_grad_mean = max(max_grad_mean, g_stats["mean_abs_diff"])
        all_grad_close_1e4 = all_grad_close_1e4 and g_stats["allclose_1e4_1e5"]
        if strict_atol is not None:
            assert g_stats["max_abs_diff"] < strict_atol, (
                f"Gradient mismatch {name_a} vs {name_b}: "
                f"max_abs_diff={g_stats['max_abs_diff']} >= {strict_atol}"
            )
        else:
            assert g_stats["allclose_1e4_1e5"] or g_stats["mean_abs_diff"] < 1e-4, (
                f"Gradient mismatch {name_a} vs {name_b}: {g_stats}"
            )

    if strict_atol is not None:
        assert fwd_stats["max_abs_diff"] < strict_atol, (
            f"Forward mismatch: max_abs_diff={fwd_stats['max_abs_diff']} >= {strict_atol}"
        )
    else:
        assert fwd_stats["allclose_1e4_1e5"] or (
            fwd_stats["mean_abs_diff"] < 1e-4 and abs(loss_a.item() - loss_b.item()) < 1e-3
        ), f"Forward mismatch: {fwd_stats}, loss_diff={abs(loss_a.item() - loss_b.item())}"

    return {
        "loss_a": float(loss_a.item()),
        "loss_b": float(loss_b.item()),
        "fwd": fwd_stats,
        "grad_max_abs_diff": float(max_grad_abs),
        "grad_mean_abs_diff": float(max_grad_mean),
        "grad_allclose_1e4_1e5": bool(all_grad_close_1e4),
        "per_param_grads": grad_diffs,
    }


def check_edge_mpnn_parity(
    pyg_model: PyGEdgeMPNN,
    dgraph_model: DGraphW1EdgeMPNN,
    x: torch.Tensor,
    edge_index_pyg: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    edge_attr: torch.Tensor,
    strict_atol: Optional[float] = None,
) -> dict:
    """Compare forward output and gradients between PyGEdgeMPNN and DGraphW1EdgeMPNN."""
    x_a = x.detach().clone().requires_grad_(True)
    x_b = x.detach().clone().requires_grad_(True)
    pyg_model.zero_grad(set_to_none=True)
    dgraph_model.zero_grad(set_to_none=True)

    out_a = pyg_model(x_a, edge_index_pyg, edge_attr)
    out_a.sum().backward()

    out_b = dgraph_model(x_b, src, dst, edge_attr)
    out_b.sum().backward()

    fwd_stats = _compare_tensors(out_a.detach(), out_b.detach())

    grad_diffs = {}
    max_grad_abs = 0.0
    all_grad_close_1e4 = True
    for (na, pa), (nb, pb) in zip(
        pyg_model.named_parameters(), dgraph_model.named_parameters()
    ):
        assert pa.grad is not None and pb.grad is not None
        g_stats = _compare_tensors(pa.grad.detach(), pb.grad.detach())
        grad_diffs[f"{na}_vs_{nb}"] = g_stats
        max_grad_abs = max(max_grad_abs, g_stats["max_abs_diff"])
        all_grad_close_1e4 = all_grad_close_1e4 and g_stats["allclose_1e4_1e5"]

    x_grad_stats = _compare_tensors(x_a.grad.detach(), x_b.grad.detach())
    grad_diffs["x_grad"] = x_grad_stats
    max_grad_abs = max(max_grad_abs, x_grad_stats["max_abs_diff"])
    all_grad_close_1e4 = all_grad_close_1e4 and x_grad_stats["allclose_1e4_1e5"]

    if strict_atol is not None:
        assert fwd_stats["max_abs_diff"] < strict_atol, f"Fwd diff: {fwd_stats}"
        assert max_grad_abs < strict_atol, f"Grad diff: {max_grad_abs}"
    else:
        assert fwd_stats["allclose_1e4_1e5"], f"Fwd diff: {fwd_stats}"
        assert all_grad_close_1e4, f"Grad diff: {grad_diffs}"

    return {
        "fwd": fwd_stats,
        "grad_max_abs_diff": float(max_grad_abs),
        "grad_allclose_1e4_1e5": bool(all_grad_close_1e4),
        "per_param_grads": grad_diffs,
    }


# ---------------------------------------------------------------------------
# Timing helpers (CUDA via common.benchmark_step_loop, CPU fallback for tests)
# ---------------------------------------------------------------------------


def _run_timed_loop(
    step_fn: Callable[[int], None],
    warmup: int,
    trials: int,
    device: torch.device,
) -> dict:
    if device.type == "cuda":
        return common.benchmark_step_loop(
            step_fn=step_fn, warmup=warmup, trials=trials, device=device
        )

    trials_ms: list[float] = []
    for i in range(warmup + trials):
        t0 = time.perf_counter()
        step_fn(i)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if i >= warmup:
            trials_ms.append(dt_ms)
    return {
        "oom": False,
        "oom_per_rank": [False],
        "timing": common.summarize_ms(trials_ms),
        "peak_memory_bytes_per_rank": None,
        "max_peak_memory_bytes": None,
        "max_peak_memory_gb": None,
    }


def _cleanup_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _build_pyg_raw_csr(
    edge_index_pyg: torch.Tensor, num_nodes: int, device: torch.device
) -> torch.Tensor:
    """Build unnormalized CSR adjacency [dst, src] for PyG GCNConv(normalize=True)."""

    def _make(dev: torch.device) -> torch.Tensor:
        rows = edge_index_pyg[1].to(dev)
        cols = edge_index_pyg[0].to(dev)
        vals = torch.ones(edge_index_pyg.size(1), dtype=torch.float32, device=dev)
        coo = torch.sparse_coo_tensor(
            torch.stack([rows, cols]), vals, size=(num_nodes, num_nodes), device=dev
        ).coalesce()
        csr = coo.to_sparse_csr()
        del coo, rows, cols, vals
        return csr

    try:
        return _make(device)
    except torch.OutOfMemoryError:
        if device.type != "cuda":
            raise
        torch.cuda.empty_cache()
        csr = _make(torch.device("cpu")).to(device)
        torch.cuda.empty_cache()
        return csr


# ---------------------------------------------------------------------------
# Benchmark runners
# ---------------------------------------------------------------------------


def benchmark_ogb_gcn(
    dataset_name: str,
    hidden_dims: int,
    warmup: int,
    trials: int,
    lr: float,
    device: torch.device,
    seed: int,
) -> dict:
    """Run (a) 3-layer GCN comparison on ogbn-arxiv / ogbn-products."""
    print(f"\n[OGB GCN] Loading ogbn-{dataset_name}...", flush=True)
    num_nodes, node_feat, ei_e2, labels_raw, split_idx = common.load_ogb_raw(
        dataset_name
    )

    x = torch.as_tensor(
        np.array(node_feat, copy=True, order="C"), dtype=torch.float32, device=device
    ).contiguous()
    y = torch.as_tensor(
        np.array(labels_raw, copy=True), dtype=torch.long, device=device
    ).view(-1)
    train_idx = torch.as_tensor(
        np.array(split_idx["train"], copy=True), dtype=torch.long, device=device
    )
    in_dim = int(x.size(1))
    num_classes = int(y.max().item()) + 1
    num_edges = int(ei_e2.size(0))
    print(
        f"[OGB GCN] ogbn-{dataset_name}: N={num_nodes:,}, E={num_edges:,}, "
        f"F={in_dim}, C={num_classes}, train={train_idx.numel():,}",
        flush=True,
    )

    ei_pyg = ei_e2.t().contiguous().to(device)
    criterion = nn.CrossEntropyLoss()

    # Build reference pyg_coo weights deterministically
    common.seed_everything(seed)
    ref_pyg_coo = PyGGCN(in_dim, hidden_dims, num_classes).to(device)
    ref_state = {k: v.detach().clone() for k, v in ref_pyg_coo.state_dict().items()}

    # Parity check 1: pyg_coo vs dgraph_w1
    ei_norm, ew = common.compute_gcn_norm_e2(
        ei_e2, num_nodes, add_self_loops=True, dtype=torch.float32
    )
    adj_csr, adj_t_csr = common.create_sparse_adj(
        ei_norm, num_nodes, 0, device=device, dtype=torch.float32, edge_weight=ew
    )
    dg_parity = DGraphW1GCN(in_dim, hidden_dims, num_classes).to(device)
    copy_gcn_weights(ref_pyg_coo, dg_parity)
    pyg_params = [
        (f"L{i}.{n}", p)
        for i, c in enumerate(ref_pyg_coo.convs)
        for n, p in [("weight", c.lin.weight), ("bias", c.bias)]
    ]
    dg_params = [
        (f"L{i}.{n}", p)
        for i, l in enumerate(dg_parity.lins)
        for n, p in [("weight", l.weight), ("bias", l.bias)]
    ]
    parity_coo_vs_dg = check_gcn_parity(
        ref_pyg_coo,
        lambda: ref_pyg_coo(x, ei_pyg),
        pyg_params,
        dg_parity,
        lambda: dg_parity(x, adj_csr, adj_t_csr),
        dg_params,
        train_idx,
        y,
        strict_atol=None,
    )
    print(
        f"[OGB GCN] Parity pyg_coo vs dgraph_w1 (ogbn-{dataset_name}): "
        f"fwd_max_abs_diff={parity_coo_vs_dg['fwd']['max_abs_diff']:.3e}, "
        f"grad_max_abs_diff={parity_coo_vs_dg['grad_max_abs_diff']:.3e}, "
        f"allclose_1e4_1e5={parity_coo_vs_dg['fwd']['allclose_1e4_1e5']}",
        flush=True,
    )
    del dg_parity, adj_csr, adj_t_csr
    _cleanup_cuda(device)

    results: dict = {
        "dataset": f"ogbn-{dataset_name}",
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "in_channels": in_dim,
        "hidden_channels": hidden_dims,
        "out_channels": num_classes,
        "num_train": int(train_idx.numel()),
        "parity_pyg_coo_vs_dgraph_w1": parity_coo_vs_dg,
        "methods": {},
    }

    # Parity check 2: pyg_coo vs pyg_csr (before timing runs)
    adj_raw_csr = None
    parity_coo_vs_csr = None
    pyg_csr_err = None
    try:
        adj_raw_csr = _build_pyg_raw_csr(ei_pyg, num_nodes, device)
        model_csr_p = PyGGCN(in_dim, hidden_dims, num_classes).to(device)
        model_csr_p.load_state_dict(ref_state)
        csr_params = [
            (f"L{i}.{n}", p)
            for i, c in enumerate(model_csr_p.convs)
            for n, p in [("weight", c.lin.weight), ("bias", c.bias)]
        ]
        parity_coo_vs_csr = check_gcn_parity(
            ref_pyg_coo,
            lambda: ref_pyg_coo(x, ei_pyg),
            pyg_params,
            model_csr_p,
            lambda: model_csr_p(x, adj_raw_csr),
            csr_params,
            train_idx,
            y,
            strict_atol=None,
        )
        del model_csr_p, adj_raw_csr
        adj_raw_csr = None
    except Exception as exc:
        pyg_csr_err = exc
        adj_raw_csr = None
    del ref_pyg_coo
    _cleanup_cuda(device)

    # --- 1. pyg_coo timing (isolated GPU residency) ---
    model_coo = PyGGCN(in_dim, hidden_dims, num_classes).to(device)
    model_coo.load_state_dict(ref_state)
    opt_coo = torch.optim.Adam(model_coo.parameters(), lr=lr)

    def _step_coo(_i: int) -> None:
        opt_coo.zero_grad(set_to_none=True)
        out = model_coo(x, ei_pyg)
        loss = criterion(out[train_idx], y[train_idx])
        loss.backward()
        opt_coo.step()

    res_coo = _run_timed_loop(_step_coo, warmup=warmup, trials=trials, device=device)
    results["methods"]["pyg_coo"] = res_coo
    print(
        f"[OGB GCN] pyg_coo: mean={res_coo['timing']['mean_ms']} ms, "
        f"peak_gb={res_coo['max_peak_memory_gb']}",
        flush=True,
    )
    del model_coo, opt_coo, ei_pyg
    _cleanup_cuda(device)

    # --- 2. pyg_csr timing (isolated GPU residency) ---
    if pyg_csr_err is not None:
        results["methods"]["pyg_csr"] = {
            "supported": False,
            "oom": "out of memory" in str(pyg_csr_err).lower(),
            "error": f"{type(pyg_csr_err).__name__}: {pyg_csr_err}",
            "timing": common.summarize_ms([]),
            "max_peak_memory_gb": None,
        }
        print(f"[OGB GCN] pyg_csr failed: {type(pyg_csr_err).__name__}: {pyg_csr_err}", flush=True)
    else:
        try:
            adj_raw_csr = _build_pyg_raw_csr(ei_e2.t().contiguous(), num_nodes, device)
            model_csr = PyGGCN(in_dim, hidden_dims, num_classes).to(device)
            model_csr.load_state_dict(ref_state)
            opt_csr = torch.optim.Adam(model_csr.parameters(), lr=lr)

            def _step_csr(_i: int) -> None:
                opt_csr.zero_grad(set_to_none=True)
                out = model_csr(x, adj_raw_csr)
                loss = criterion(out[train_idx], y[train_idx])
                loss.backward()
                opt_csr.step()

            res_csr = _run_timed_loop(_step_csr, warmup=warmup, trials=trials, device=device)
            res_csr["supported"] = True
            results["parity_pyg_coo_vs_pyg_csr"] = parity_coo_vs_csr
            results["methods"]["pyg_csr"] = res_csr
            print(
                f"[OGB GCN] pyg_csr: mean={res_csr['timing']['mean_ms']} ms, "
                f"peak_gb={res_csr['max_peak_memory_gb']}",
                flush=True,
            )
            del model_csr, opt_csr, adj_raw_csr
        except Exception as exc:
            results["methods"]["pyg_csr"] = {
                "supported": False,
                "oom": "out of memory" in str(exc).lower(),
                "error": f"{type(exc).__name__}: {exc}",
                "timing": common.summarize_ms([]),
                "max_peak_memory_gb": None,
            }
            print(f"[OGB GCN] pyg_csr failed: {type(exc).__name__}: {exc}", flush=True)
    _cleanup_cuda(device)

    # --- 3. dgraph_w1 timing (isolated GPU residency) ---
    adj_csr, adj_t_csr = common.create_sparse_adj(
        ei_norm, num_nodes, 0, device=device, dtype=torch.float32, edge_weight=ew
    )
    del ei_norm, ew
    model_dg = DGraphW1GCN(in_dim, hidden_dims, num_classes).to(device)
    with torch.no_grad():
        for i, lin in enumerate(model_dg.lins):
            lin.weight.copy_(ref_state[f"convs.{i}.lin.weight"])
            lin.bias.copy_(ref_state[f"convs.{i}.bias"])
    opt_dg = torch.optim.Adam(model_dg.parameters(), lr=lr)

    def _step_dg(_i: int) -> None:
        opt_dg.zero_grad(set_to_none=True)
        out = model_dg(x, adj_csr, adj_t_csr)
        loss = criterion(out[train_idx], y[train_idx])
        loss.backward()
        opt_dg.step()

    res_dg = _run_timed_loop(_step_dg, warmup=warmup, trials=trials, device=device)
    results["methods"]["dgraph_w1"] = res_dg
    print(
        f"[OGB GCN] dgraph_w1: mean={res_dg['timing']['mean_ms']} ms, "
        f"peak_gb={res_dg['max_peak_memory_gb']}",
        flush=True,
    )
    del model_dg, opt_dg, adj_csr, adj_t_csr, x, y, train_idx
    _cleanup_cuda(device)

    return results


def benchmark_er_edge_mpnn(
    er_nodes: int,
    er_avg_deg: int,
    feat_dim: int,
    warmup: int,
    trials: int,
    device: torch.device,
    seed: int,
) -> dict:
    """Run (b) 1-layer Edge-Conditioned MPNN on synthetic Erdos-Renyi graph."""
    num_edges = er_nodes * er_avg_deg
    print(
        f"\n[ER Edge-MPNN] N={er_nodes:,}, E={num_edges:,} (avg_deg={er_avg_deg}), "
        f"F={feat_dim}...",
        flush=True,
    )

    g = torch.Generator(device="cpu").manual_seed(seed)
    src = torch.randint(0, er_nodes, (num_edges,), dtype=torch.long, generator=g).to(
        device
    )
    dst = torch.randint(0, er_nodes, (num_edges,), dtype=torch.long, generator=g).to(
        device
    )
    edge_index_pyg = torch.stack([src, dst], dim=0).contiguous()

    x = torch.randn(er_nodes, feat_dim, dtype=torch.float32, generator=g).to(device)
    edge_attr = torch.randn(num_edges, feat_dim, dtype=torch.float32, generator=g).to(
        device
    )

    common.seed_everything(seed)
    pyg_model = PyGEdgeMPNN(feat_dim, feat_dim, feat_dim).to(device)
    dg_model = DGraphW1EdgeMPNN(feat_dim, feat_dim, feat_dim).to(device)
    copy_edge_mpnn_weights(pyg_model, dg_model)

    parity = check_edge_mpnn_parity(
        pyg_model,
        dg_model,
        x,
        edge_index_pyg,
        src,
        dst,
        edge_attr,
        strict_atol=None,
    )
    print(
        f"[ER Edge-MPNN] Parity pyg_mp vs dgraph_w1_edge: "
        f"fwd_max_abs_diff={parity['fwd']['max_abs_diff']:.3e}, "
        f"grad_max_abs_diff={parity['grad_max_abs_diff']:.3e}",
        flush=True,
    )
    _cleanup_cuda(device)

    results: dict = {
        "graph": "erdos_renyi",
        "num_nodes": er_nodes,
        "num_edges": num_edges,
        "avg_degree": er_avg_deg,
        "feat_dim": feat_dim,
        "parity_pyg_mp_vs_dgraph_w1_edge": parity,
        "methods": {},
    }

    # --- 1. pyg_mp (fwd+bwd) ---
    x_mp = x.detach().clone().requires_grad_(True)

    def _step_pyg_mp(_i: int) -> None:
        pyg_model.zero_grad(set_to_none=True)
        x_mp.grad = None
        out = pyg_model(x_mp, edge_index_pyg, edge_attr)
        out.sum().backward()

    res_pyg_mp = _run_timed_loop(
        _step_pyg_mp, warmup=warmup, trials=trials, device=device
    )
    results["methods"]["pyg_mp"] = res_pyg_mp
    print(
        f"[ER Edge-MPNN] pyg_mp: mean={res_pyg_mp['timing']['mean_ms']} ms, "
        f"peak_gb={res_pyg_mp['max_peak_memory_gb']}",
        flush=True,
    )
    del x_mp, pyg_model, edge_index_pyg
    _cleanup_cuda(device)

    # --- 2. dgraph_w1_edge (fwd+bwd) ---
    x_dg = x.detach().clone().requires_grad_(True)

    def _step_dg_edge(_i: int) -> None:
        dg_model.zero_grad(set_to_none=True)
        x_dg.grad = None
        out = dg_model(x_dg, src, dst, edge_attr)
        out.sum().backward()

    res_dg_edge = _run_timed_loop(
        _step_dg_edge, warmup=warmup, trials=trials, device=device
    )
    results["methods"]["dgraph_w1_edge"] = res_dg_edge
    print(
        f"[ER Edge-MPNN] dgraph_w1_edge: mean={res_dg_edge['timing']['mean_ms']} ms, "
        f"peak_gb={res_dg_edge['max_peak_memory_gb']}",
        flush=True,
    )
    del x_dg, dg_model, src, dst, edge_attr, x
    _cleanup_cuda(device)

    return results


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Single-GPU (W=1) PyG vs. DGraph strength & parity benchmark"
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["arxiv", "products"],
        choices=["arxiv", "products"],
        help="OGB datasets for 3-layer GCN comparison.",
    )
    parser.add_argument("--hidden_dims", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--er_nodes", type=int, default=1_000_000)
    parser.add_argument("--er_avg_deg", type=int, default=20)
    parser.add_argument("--er_feat_dim", type=int, default=128)
    parser.add_argument("--skip_ogb", action="store_true")
    parser.add_argument("--skip_er", action="store_true")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=_DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    common.disable_dgraph_timing_report()
    common.seed_everything(args.seed)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "torch.cuda.is_available() is False. Run on a GPU node (or pass --device cpu for CPU smoke test)."
        )
    device = torch.device(args.device)

    payload: dict = {
        "benchmark": "pyg_w1_strength_check",
        "device": str(device),
        "config": {
            "datasets": args.datasets,
            "hidden_dims": args.hidden_dims,
            "warmup": args.warmup,
            "trials": args.trials,
            "lr": args.lr,
            "er_nodes": args.er_nodes,
            "er_avg_deg": args.er_avg_deg,
            "er_feat_dim": args.er_feat_dim,
            "seed": args.seed,
        },
        "metadata": common.collect_metadata(),
        "ogb_gcn": {},
        "er_edge_mpnn": None,
    }

    if not args.skip_ogb:
        for ds in args.datasets:
            payload["ogb_gcn"][f"ogbn-{ds}"] = benchmark_ogb_gcn(
                dataset_name=ds,
                hidden_dims=args.hidden_dims,
                warmup=args.warmup,
                trials=args.trials,
                lr=args.lr,
                device=device,
                seed=args.seed,
            )

    if not args.skip_er:
        payload["er_edge_mpnn"] = benchmark_er_edge_mpnn(
            er_nodes=args.er_nodes,
            er_avg_deg=args.er_avg_deg,
            feat_dim=args.er_feat_dim,
            warmup=args.warmup,
            trials=args.trials,
            device=device,
            seed=args.seed,
        )

    common.write_result(args.output, payload)


if __name__ == "__main__":
    main()
