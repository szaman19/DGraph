#!/usr/bin/env python3
"""CPU verification tests for Track 2 (PyG W=1 parity + 4-rank NNP exactness).

Run via (from repo root):
  source experiments/tmlr_baselines/env_baselines.sh
  pytest -s experiments/tmlr_baselines/pyg_and_nnp/test_pyg_nnp_cpu.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import common
from bench_pyg_w1 import (
    DGraphW1EdgeMPNN,
    DGraphW1GCN,
    PyGEdgeMPNN,
    PyGGCN,
    _build_pyg_raw_csr,
    check_edge_mpnn_parity,
    check_gcn_parity,
    copy_edge_mpnn_weights,
    copy_gcn_weights,
)

_THIS_DIR = Path(__file__).resolve().parent


def test_gcn_w1_parity_cpu() -> None:
    """Verify exact forward + gradient parity among pyg_coo, pyg_csr, and dgraph_w1."""
    common.disable_dgraph_timing_report()
    common.seed_everything(7)

    num_nodes, num_edges, in_c, hid_c, out_c = 120, 1200, 32, 64, 10
    src = torch.randint(0, num_nodes, (num_edges,), dtype=torch.long)
    dst = torch.randint(0, num_nodes, (num_edges,), dtype=torch.long)
    ei_e2 = torch.stack([src, dst], dim=1)
    # Remove pre-existing self-loops & duplicates so PyG gcn_norm and common.compute_gcn_norm_e2 match 1:1
    ei_e2 = ei_e2[ei_e2[:, 0] != ei_e2[:, 1]]
    ei_e2 = torch.unique(ei_e2, dim=0)
    ei_pyg = ei_e2.t().contiguous()
    x = torch.randn(num_nodes, in_c, dtype=torch.float32) * 0.5
    y = torch.randint(0, out_c, (num_nodes,), dtype=torch.long)
    train_idx = torch.arange(0, 80, dtype=torch.long)

    pyg_coo = PyGGCN(in_c, hid_c, out_c)
    pyg_csr = PyGGCN(in_c, hid_c, out_c)
    pyg_csr.load_state_dict(pyg_coo.state_dict())

    dg = DGraphW1GCN(in_c, hid_c, out_c)
    copy_gcn_weights(pyg_coo, dg)

    ei_norm, ew = common.compute_gcn_norm_e2(ei_e2, num_nodes, add_self_loops=True)
    adj_csr, adj_t_csr = common.create_sparse_adj(
        ei_norm, num_nodes, 0, device="cpu", dtype=torch.float32, edge_weight=ew
    )
    adj_raw_csr = _build_pyg_raw_csr(ei_pyg, num_nodes, torch.device("cpu"))

    pyg_params = [
        (f"L{i}.{n}", p)
        for i, c in enumerate(pyg_coo.convs)
        for n, p in [("weight", c.lin.weight), ("bias", c.bias)]
    ]
    csr_params = [
        (f"L{i}.{n}", p)
        for i, c in enumerate(pyg_csr.convs)
        for n, p in [("weight", c.lin.weight), ("bias", c.bias)]
    ]
    dg_params = [
        (f"L{i}.{n}", p)
        for i, l in enumerate(dg.lins)
        for n, p in [("weight", l.weight), ("bias", l.bias)]
    ]

    res_dg = check_gcn_parity(
        pyg_coo,
        lambda: pyg_coo(x, ei_pyg),
        pyg_params,
        dg,
        lambda: dg(x, adj_csr, adj_t_csr),
        dg_params,
        train_idx,
        y,
        strict_atol=1e-5,
    )
    res_csr = check_gcn_parity(
        pyg_coo,
        lambda: pyg_coo(x, ei_pyg),
        pyg_params,
        pyg_csr,
        lambda: pyg_csr(x, adj_raw_csr),
        csr_params,
        train_idx,
        y,
        strict_atol=1e-5,
    )
    print(
        f"\n[CPU GCN Parity] coo vs dgraph: fwd={res_dg['fwd']['max_abs_diff']:.2e}, "
        f"grad={res_dg['grad_max_abs_diff']:.2e} | "
        f"coo vs csr: fwd={res_csr['fwd']['max_abs_diff']:.2e}, "
        f"grad={res_csr['grad_max_abs_diff']:.2e}"
    )


def test_edge_mpnn_w1_parity_cpu() -> None:
    """Verify forward + parameter/input gradient parity for Edge-Conditioned MPNN."""
    common.seed_everything(11)
    num_nodes, num_edges, feat_dim = 100, 1500, 32
    src = torch.randint(0, num_nodes, (num_edges,), dtype=torch.long)
    dst = torch.randint(0, num_nodes, (num_edges,), dtype=torch.long)
    ei_pyg = torch.stack([src, dst], dim=0).contiguous()
    x = torch.randn(num_nodes, feat_dim, dtype=torch.float32) * 0.5
    edge_attr = torch.randn(num_edges, feat_dim, dtype=torch.float32) * 0.5

    pyg_mp = PyGEdgeMPNN(feat_dim, feat_dim, feat_dim)
    dg_mp = DGraphW1EdgeMPNN(feat_dim, feat_dim, feat_dim)
    copy_edge_mpnn_weights(pyg_mp, dg_mp)

    res = check_edge_mpnn_parity(
        pyg_mp, dg_mp, x, ei_pyg, src, dst, edge_attr, strict_atol=1e-5
    )
    print(
        f"\n[CPU Edge-MPNN Parity] fwd={res['fwd']['max_abs_diff']:.2e}, "
        f"grad={res['grad_max_abs_diff']:.2e}"
    )


def test_nnp_4rank_gloo_exactness_cpu(tmp_path: Path) -> None:
    """Launch real 4-rank gloo torchrun on a 4x4x4 FCC cell (256 atoms) and verify exactness."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        free_port = s.getsockname()[1]

    script = _THIS_DIR / "bench_nnp_exactness.py"
    env = os.environ.copy()
    env["MASTER_ADDR"] = "127.0.0.1"
    env["GLOO_SOCKET_IFNAME"] = "lo"
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nnodes=1",
        "--nproc_per_node=4",
        "--master_addr=127.0.0.1",
        f"--master_port={free_port}",
        str(script),
        "--device",
        "cpu",
        "--nx",
        "4",
        "--ny",
        "4",
        "--nz",
        "4",
        "--pretrain_steps",
        "20",
        "--results_dir",
        str(tmp_path),
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, (
        f"torchrun failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )

    json_path = tmp_path / "nnp_exactness.json"
    npz_path = tmp_path / "nnp_spatial_slice.npz"
    assert json_path.exists(), "nnp_exactness.json not produced"
    assert npz_path.exists(), "nnp_spatial_slice.npz not produced"

    data = json.loads(json_path.read_text())
    m = data["methods"]
    dg = m["dgraph_w4"]
    drop = m["partition_drop_w4"]
    s12 = m["neighbor_sample_k12"]
    stale = m["stale_halo_w4"]

    assert dg["energy_err_mev_per_atom"] < 1e-4
    assert dg["force_rmse_mev_per_A"] < 1e-3
    assert dg["net_force_norm_eV_per_A"] < 1e-3
    assert drop["seam_force_rmse_mev_per_A"] > dg["seam_force_rmse_mev_per_A"]
    assert s12["force_rmse_mev_per_A"] > dg["force_rmse_mev_per_A"]
    assert stale["force_rmse_mev_per_A"] > dg["force_rmse_mev_per_A"]

    npz = np.load(npz_path)
    for key in ("x", "y", "rank_id", "err_dgraph", "err_drop", "err_sample12"):
        assert key in npz, f"Missing {key} in spatial slice npz"

    print(
        f"\n[CPU 4-Rank NNP] dgraph_w4 E_err={dg['energy_err_mev_per_atom']:.3e} meV/atom, "
        f"F_rmse={dg['force_rmse_mev_per_A']:.3e} meV/A, "
        f"netF={dg['net_force_norm_eV_per_A']:.3e} eV/A | "
        f"drop_seam_F_rmse={drop['seam_force_rmse_mev_per_A']:.2f} meV/A | "
        f"sample12_F_rmse={s12['force_rmse_mev_per_A']:.2f} meV/A | "
        f"stale_F_rmse={stale['force_rmse_mev_per_A']:.2f} meV/A"
    )
