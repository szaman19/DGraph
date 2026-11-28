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

import os
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from distributed_layers import DistributedBatchNorm1D
from DGraph import Communicator
from DGraph.distributed import HaloExchange
from DGraph.distributed.commInfo import CommunicationPattern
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
    local_edge_list: torch.Tensor,
    num_local_dst: int,
    num_local_src: int,
    num_halo_src: int,
    device: Union[str, torch.device],
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Converts a CommunicationPattern.local_edge_list into a pair of sparse CSR
    adjacencies ``(adj_csr, adj_t_csr)`` for SpMM aggregation with CPU fallback on
    CUDA OOM.

    Same convention as experiments/OGB/GCN.py's create_sparse_adj: column 1 is
    the local destination, column 0 is the source (into the augmented
    [local_src ; halo_src] buffer HaloExchange produces). Rectangular because
    the source side carries halo rows the destination side never needs:
    ``adj_csr`` has shape ``[num_local_dst, num_local_src + num_halo_src]`` and
    ``adj_t_csr`` is its transpose ``[num_local_src + num_halo_src, num_local_dst]``.

    Homogeneous relations (num_local_src == num_local_dst) reduce to exactly
    GCN.py's case; bipartite relations (e.g. author -> paper) differ only in
    that num_local_src is the *source* type's local vertex count, which
    CommunicationPattern doesn't itself store (it only tracks the destination
    side + halo count), so callers pass it in explicitly.
    """
    num_aug = num_local_src + num_halo_src

    def _build_csr_pair(build_dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        rows = local_edge_list[:, 1].to(build_dev)
        cols = local_edge_list[:, 0].to(build_dev)
        vals = torch.ones(local_edge_list.size(0), dtype=dtype, device=build_dev)

        coo = torch.sparse_coo_tensor(
            torch.stack([rows, cols]),
            vals,
            size=(num_local_dst, num_aug),
            device=build_dev,
        ).coalesce()
        adj_csr = coo.to_sparse_csr()
        del coo

        coo_t = torch.sparse_coo_tensor(
            torch.stack([cols, rows]),
            vals,
            size=(num_aug, num_local_dst),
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


def build_or_load_csr_indices(
    local_edge_list: torch.Tensor,
    num_local_dst: int,
    num_local_src: int,
    num_halo_src: int,
    cache_path: Optional[str] = None,
) -> dict:
    """Builds (or loads from disk) pre-coalesced CSR structure tensors
    on CPU so multiple runs/dtypes can construct GPU CSR matrices directly via
    ``csr_pair_from_indices`` without repeating ``coo.coalesce()``."""
    if cache_path is not None and os.path.exists(cache_path):
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    adj_csr, adj_t_csr = create_sparse_adj(
        local_edge_list=local_edge_list,
        num_local_dst=num_local_dst,
        num_local_src=num_local_src,
        num_halo_src=num_halo_src,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    num_aug = num_local_src + num_halo_src
    adj_crow = adj_csr.crow_indices().contiguous()
    adj_col = adj_csr.col_indices().contiguous()
    adj_t_crow = adj_t_csr.crow_indices().contiguous()
    adj_t_col = adj_t_csr.col_indices().contiguous()
    nnz = int(adj_col.numel())

    adj_vals = adj_csr.values().contiguous()
    adj_t_vals = adj_t_csr.values().contiguous()
    all_ones = bool((adj_vals == 1).all().item())
    if all_ones:
        payload = {
            "adj_crow": adj_crow,
            "adj_col": adj_col,
            "adj_t_crow": adj_t_crow,
            "adj_t_col": adj_t_col,
            "adj_vals": None,
            "adj_t_vals": None,
            "num_local_dst": num_local_dst,
            "num_aug": num_aug,
            "nnz": nnz,
        }
    else:
        max_w = int(adj_vals.max().item())
        val_dtype = torch.uint8 if max_w <= 255 else torch.int32
        payload = {
            "adj_crow": adj_crow,
            "adj_col": adj_col,
            "adj_t_crow": adj_t_crow,
            "adj_t_col": adj_t_col,
            "adj_vals": adj_vals.to(val_dtype),
            "adj_t_vals": adj_t_vals.to(val_dtype),
            "num_local_dst": num_local_dst,
            "num_aug": num_aug,
            "nnz": nnz,
        }
    del adj_csr, adj_t_csr, adj_vals, adj_t_vals

    if cache_path is not None:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        torch.save(payload, cache_path)

    return payload


def csr_pair_from_indices(
    csr_indices: dict,
    device: Union[str, torch.device],
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Instantiates ``(adj_csr, adj_t_csr)`` on ``device`` with ``dtype`` from
    pre-coalesced CSR structure indices without any COO->CSR coalesce overhead."""
    target_device = torch.device(device)
    num_local_dst = int(csr_indices["num_local_dst"])
    num_aug = int(csr_indices["num_aug"])
    nnz = int(csr_indices["nnz"])

    if csr_indices.get("adj_vals") is None:
        vals = torch.ones(nnz, dtype=dtype, device=target_device)
        vals_t = vals
    else:
        vals = csr_indices["adj_vals"].to(device=target_device, dtype=dtype)
        vals_t = csr_indices["adj_t_vals"].to(device=target_device, dtype=dtype)

    adj_csr = torch.sparse_csr_tensor(
        csr_indices["adj_crow"].to(target_device),
        csr_indices["adj_col"].to(target_device),
        vals,
        size=(num_local_dst, num_aug),
        device=target_device,
        dtype=dtype,
    )
    adj_t_csr = torch.sparse_csr_tensor(
        csr_indices["adj_t_crow"].to(target_device),
        csr_indices["adj_t_col"].to(target_device),
        vals_t,
        size=(num_aug, num_local_dst),
        device=target_device,
        dtype=dtype,
    )
    return adj_csr, adj_t_csr


class CommAwareGCN(nn.Module):
    """GCN-style relational conv layer built on DGraph's HaloExchange + a
    local sparse SpMM, mirroring experiments/OGB/GCN.py's GCNLayer, in place
    of RGAT/GAT's attention mechanism (CommAwareGAT in RGAT.py).

    CommAwareGAT needs both endpoints of every edge materialized at once
    (h_i and h_j, each [num_local_edges, F]) to score attention, plus an
    extra scatter/gather round-trip to normalize that score into a softmax
    denominator. HaloExchange instead ships only one row per *unique* remote
    neighbour vertex across the network (not one row per edge), and the
    aggregation itself is a single fused sparse matmul over the augmented
    [num_local_src + num_halo_src, F] feature matrix -- so this layer never
    materializes a dense per-edge tensor at all, unlike an earlier version of
    this file (and RGAT) which used the NCCLEdgeConditionedGraphCommPlan
    comm.gather/comm.scatter primitives directly.

    The sparse adjacency is built once (from the static local_edge_list) and
    cached on the module, since the graph doesn't change across training
    iterations -- same as GCN.py's benchmark harness building it once before
    the training loop.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        comm: Communicator,
        bias: bool = True,
        residual: bool = False,
        name: str = "gcn",
        shared_adj_cache: Optional[Dict[tuple, Tuple[torch.Tensor, torch.Tensor]]] = None,
    ):
        super(CommAwareGCN, self).__init__()
        self.linear = nn.Linear(in_channels, out_channels, bias=False)
        self.halo_exchanger = HaloExchange(comm)
        self.residual = residual
        self.name = name
        self._adj_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._shared_adj_cache = shared_adj_cache
        if self.residual:
            self.res_net = nn.Linear(in_channels, out_channels, bias=False)
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
            nn.init.zeros_(self.bias)
        else:
            self.register_parameter("bias", None)

    def _get_adj(
        self,
        comm_pattern: CommunicationPattern,
        num_local_src: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._shared_adj_cache is not None:
            key = (id(comm_pattern), num_local_src, device, dtype)
            cached = self._shared_adj_cache.get(key)
            if cached is None:
                cached = create_sparse_adj(
                    comm_pattern.local_edge_list,
                    num_local_dst=comm_pattern.num_local_vertices,
                    num_local_src=num_local_src,
                    num_halo_src=comm_pattern.num_halo_vertices,
                    device=device,
                    dtype=dtype,
                )
                self._shared_adj_cache[key] = cached
            return cached

        if (
            self._adj_cache is None
            or self._adj_cache[0].device != device
            or self._adj_cache[0].dtype != dtype
        ):
            self._adj_cache = create_sparse_adj(
                comm_pattern.local_edge_list,
                num_local_dst=comm_pattern.num_local_vertices,
                num_local_src=num_local_src,
                num_halo_src=comm_pattern.num_halo_vertices,
                device=device,
                dtype=dtype,
            )
        return self._adj_cache

    def forward(
        self,
        x_dst: torch.Tensor,
        x_src: torch.Tensor,
        comm_pattern: CommunicationPattern,
    ):
        """
        Args:
            x_dst: Destination-side local node features, used for the
                residual connection and bias. Shape [num_local_dst, in_channels]
                (optionally with a leading batch dim of size 1).
            x_src: Source-side local node features to aggregate over. Shape
                [num_local_src, in_channels] (same batch-dim convention).
            comm_pattern: Precomputed CommunicationPattern for this relation
                (see distributed_graph_dataset.get_halo_comm_patterns).

        Returns:
            out: Aggregated + transformed features, shape matching x_dst but
                with out_channels features.
        """
        n = self.name
        has_batch_dim = x_src.dim() == 3
        if has_batch_dim:
            assert x_src.size(0) == 1 and x_dst.size(0) == 1, "only batch size 1 is supported"
            x_src = x_src.squeeze(0)
            x_dst = x_dst.squeeze(0)

        with TimingReport(f"{n}/comm/halo_exchange"):
            boundary = self.halo_exchanger(x_src, comm_pattern)

        with TimingReport(f"{n}/compute/spmm"):
            x_aug = torch.cat([x_src, boundary], dim=0)
            adj_csr, adj_t_csr = self._get_adj(
                comm_pattern, x_src.size(0), x_aug.device, x_aug.dtype
            )
            agg = PrecomputedTransposeSpMM.apply(adj_csr, adj_t_csr, x_aug)
            out = self.linear(agg)

        with TimingReport(f"{n}/compute/res_bias"):
            if self.residual:
                out = out + self.res_net(x_dst)
            if self.bias is not None:
                out = out + self.bias

        if has_batch_dim:
            out = out.unsqueeze(0)

        return out


class CommAwareRGCN(nn.Module):
    """Relational GCN: one CommAwareGCN per relation per layer, combined with
    a per-vertex-type skip connection -- mirrors CommAwareRGAT's structure
    (RGAT.py) but drops attention entirely, so it never needs to shrink
    embedding_dim/hidden_channels to keep per-edge tensors in memory.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        hidden_channels,
        num_relations,
        num_layers,
        comm,
        dropout=0.5,
        shared_adj_cache: Optional[Dict[tuple, Tuple[torch.Tensor, torch.Tensor]]] = None,
    ):
        super(CommAwareRGCN, self).__init__()
        self.layers = nn.ModuleList()
        self.bn_layers = nn.ModuleList()
        self.skip_layers = nn.ModuleList()
        self.num_layers = num_layers
        self.dropout = dropout
        self.comm = comm
        self._shared_adj_cache: Dict[tuple, Tuple[torch.Tensor, torch.Tensor]] = (
            shared_adj_cache if shared_adj_cache is not None else {}
        )
        relation_specific_convs = []

        for r in range(num_relations):
            relation_specific_convs.append(
                CommAwareGCN(
                    in_channels,
                    hidden_channels,
                    bias=True,
                    residual=True,
                    comm=comm,
                    name=f"rgcn/layer0/rel{r}",
                    shared_adj_cache=self._shared_adj_cache,
                )
            )
        self.layers.append(nn.ModuleList(relation_specific_convs))

        for i in range(1, num_layers):
            relation_specific_convs = []
            for r in range(num_relations):
                relation_specific_convs.append(
                    CommAwareGCN(
                        hidden_channels,
                        hidden_channels,
                        bias=True,
                        residual=True,
                        comm=comm,
                        name=f"rgcn/layer{i}/rel{r}",
                        shared_adj_cache=self._shared_adj_cache,
                    )
                )
            self.layers.append(nn.ModuleList(relation_specific_convs))

        for _ in range(num_layers):
            self.bn_layers.append(
                DistributedBatchNorm1D(hidden_channels, recompute=True)
            )

        self.skip_layers.append(nn.Linear(in_channels, hidden_channels))
        for _ in range(num_layers - 1):
            self.skip_layers.append(nn.Linear(hidden_channels, hidden_channels))

        self.in_place_relus = nn.ModuleList()
        for _ in range(num_layers * 3):
            self.in_place_relus.append(nn.ReLU(inplace=True))

        self.in_place_dropouts = nn.ModuleList()
        for _ in range(num_layers * 3):
            self.in_place_dropouts.append(nn.Dropout(dropout))

        self.mlp = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            DistributedBatchNorm1D(hidden_channels, recompute=True),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout, inplace=False),
            nn.Linear(hidden_channels, out_channels),
        )
        self.num_relations = num_relations

    def forward(self, xs, edge_types, comm_patterns: List[CommunicationPattern]):

        assert len(edge_types) == len(comm_patterns)
        outs = xs
        _mem_trace = os.getenv("MAG240M_MEM_TRACE", "0") == "1" and self.comm.get_rank() == 0

        for i in range(self.num_layers):
            with TimingReport(f"rgcn/layer{i}/compute/skip"):
                temp_outs = [
                    self.skip_layers[i](outs[feat]) for feat in range(len(outs))
                ]
            if _mem_trace:
                print(f"[mem_trace] layer{i} post-skip alloc={torch.cuda.memory_allocated()/1e9:.2f}GB max={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)

            for j, (edge_type, comm_pattern) in enumerate(zip(edge_types, comm_patterns)):
                if j > 0:
                    break

                src_edge_type, dst_edge_type = edge_type

                temp_outs[dst_edge_type] += self.layers[i][j](  # type: ignore
                    outs[dst_edge_type], outs[src_edge_type], comm_pattern
                )
            if _mem_trace:
                print(f"[mem_trace] layer{i} post-conv alloc={torch.cuda.memory_allocated()/1e9:.2f}GB max={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
            with TimingReport(f"rgcn/layer{i}/compute/bn_act"):
                outs = [
                    self.bn_layers[i](temp_outs[feat]) for feat in range(len(temp_outs))
                ]
                for feat in range(len(outs)):
                    outs[feat] = self.in_place_relus[i * 3 + feat](outs[feat])
                    outs[feat] = self.in_place_dropouts[i * 3 + feat](outs[feat])
            if _mem_trace:
                print(f"[mem_trace] layer{i} post-bn_act alloc={torch.cuda.memory_allocated()/1e9:.2f}GB max={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)

        dummy_prameters_use = bool(int(os.getenv("RGCN_DUMMY_ALL_PARAMS_USE", "0")))
        if dummy_prameters_use:
            # Dummy operation to touch all outs to avoid DDP's 'unused parameters'
            dummy = torch.zeros(1, device=outs[0].device, dtype=outs[0].dtype)
            for t in outs:
                dummy = dummy + (
                    t[0].sum() * 0.0
                )  # zero-valued scalar that depends on t
            outs[0][0] = outs[0][0] + dummy

        out = self.mlp(outs[0])
        if _mem_trace:
            print(f"[mem_trace] post-mlp alloc={torch.cuda.memory_allocated()/1e9:.2f}GB max={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
        return out
