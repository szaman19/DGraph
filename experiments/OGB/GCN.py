# Copyright (c) 2014-2024, Lawrence Livermore National Security, LLC.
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
from typing import Union

import torch
import torch.nn as nn

from DGraph.utils.TimingReport import TimingReport


class PrecomputedTransposeSpMM(torch.autograd.Function):
    """SpMM with precomputed CSR transpose so backward avoids per-layer
    CSR->CSC transpose allocations and radix-sorts on billion-edge graphs."""

    @staticmethod
    def forward(ctx, adj_csr, adj_t_csr, x):
        ctx.adj_t_csr = adj_t_csr
        return torch.sparse.mm(adj_csr, x)

    @staticmethod
    def backward(ctx, grad_out):
        grad_x = torch.sparse.mm(ctx.adj_t_csr, grad_out.contiguous())
        return None, None, grad_x


def create_sparse_adj(
    edge_index,
    num_local_nodes,
    num_halo_nodes,
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float32,
):
    """
    Converts an edge_index of shape [num_edges, 2] into a pair of PyTorch CSR
    sparse tensors ``(adj_csr, adj_t_csr)``.

    Follows ``DGraph.distributed.commInfo``'s edge-list convention: column 1 is
    the destination, which is always a locally-owned vertex, and column 0 is the
    source/neighbour, which may be a halo vertex. Hence ``adj_csr`` has shape
    ``[num_local_nodes, num_local_nodes + num_halo_nodes]`` and ``adj_t_csr``
    is its transpose ``[num_local_nodes + num_halo_nodes, num_local_nodes]``.
    """
    num_aug = num_local_nodes + num_halo_nodes

    def _build_csr_pair(build_dev):
        rows = edge_index[:, 1].to(build_dev)
        cols = edge_index[:, 0].to(build_dev)
        vals = torch.ones(edge_index.size(0), dtype=dtype, device=build_dev)

        coo = torch.sparse_coo_tensor(
            torch.stack([rows, cols]),
            vals,
            size=(num_local_nodes, num_aug),
            device=build_dev,
        ).coalesce()
        adj_csr = coo.to_sparse_csr()
        del coo

        coo_t = torch.sparse_coo_tensor(
            torch.stack([cols, rows]),
            vals,
            size=(num_aug, num_local_nodes),
            device=build_dev,
        ).coalesce()
        adj_t_csr = coo_t.to_sparse_csr()
        del coo_t, rows, cols, vals
        return adj_csr, adj_t_csr

    target_device = torch.device(device)
    try:
        adj_csr, adj_t_csr = _build_csr_pair(target_device)
    except torch.OutOfMemoryError:
        if target_device.type != "cuda":
            raise
        torch.cuda.empty_cache()
        adj_csr, adj_t_csr = _build_csr_pair(torch.device("cpu"))
        adj_csr = adj_csr.to(target_device)
        adj_t_csr = adj_t_csr.to(target_device)
    if target_device.type == "cuda":
        torch.cuda.empty_cache()

    return adj_csr, adj_t_csr


class GCNLayer(nn.Module):
    """Standard GCN layer: aggregate via SpMM, then transform local vertices.

    Aggregating before the linear projection keeps halo exchange and SpMM at
    ``in_channels`` (avoiding inflated width when ``out_channels > in_channels``,
    e.g., the final classification layer), applies the dense linear only to the
    ``num_local`` owned vertices, and avoids saving ``[num_local + num_halo, F]``
    for ``linear.backward()``.
    """

    def __init__(self, in_channels, out_channels):
        super(GCNLayer, self).__init__()
        self.linear = nn.Linear(in_channels, out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x_aug, adj_sparse):
        """
        Args:
            x_aug: Node features tensor of shape [num_local + num_halo, in_channels]
            adj_sparse: Sparse CSR adjacency (or ``(adj_csr, adj_t_csr)`` tuple)
                of shape [num_local, num_local + num_halo]
        """
        if isinstance(adj_sparse, tuple):
            agg = PrecomputedTransposeSpMM.apply(adj_sparse[0], adj_sparse[1], x_aug)
        else:
            agg = torch.sparse.mm(adj_sparse, x_aug)
        out = self.linear(agg)
        return self.act(out)


class GCNModel(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        num_layers,
        halo_exchanger,
    ):
        super(GCNModel, self).__init__()
        self.convs = nn.ModuleList()
        self.convs.append(GCNLayer(in_channels, hidden_channels))
        for _ in range(num_layers - 2):
            self.convs.append(GCNLayer(hidden_channels, hidden_channels))
        self.convs.append(GCNLayer(hidden_channels, out_channels))
        self.halo_exchanger = halo_exchanger

    def forward(self, x, comm_pattern):
        # comm_pattern.local_edge_list must already have been converted via
        # create_sparse_adj() into (adj_csr, adj_t_csr).
        adj_sparse = comm_pattern.local_edge_list
        for counter, conv in enumerate(self.convs, start=1):
            with TimingReport(f"feature-exchange-{counter}"):
                boundary_features = self.halo_exchanger(x, comm_pattern)

            with TimingReport(f"process-{counter}"):
                x_aug = torch.cat([x, boundary_features], dim=0)
                x = conv(x_aug, adj_sparse)
        return x
