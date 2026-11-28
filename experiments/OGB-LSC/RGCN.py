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

from distributed_layers import DistributedBatchNorm1D, maybe_timer
from DGraph import Communicator
from DGraph.distributed import HaloExchange
from DGraph.distributed.commInfo import CommunicationPattern

DEFAULT_MAG240M_EDGE_TYPES: List[Tuple[int, int]] = [
    (0, 0),
    (0, 1),
    (1, 0),
    (1, 2),
    (2, 1),
]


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
    """
    num_aug = num_local_src + num_halo_src

    def _build_csr_pair(build_dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        if local_edge_list.size(0) == 0:
            empty_idx = torch.empty((2, 0), dtype=torch.long, device=build_dev)
            empty_vals = torch.empty(0, dtype=dtype, device=build_dev)
            adj_csr = torch.sparse_coo_tensor(
                empty_idx, empty_vals, size=(num_local_dst, num_aug), device=build_dev
            ).to_sparse_csr()
            adj_t_csr = torch.sparse_coo_tensor(
                empty_idx, empty_vals, size=(num_aug, num_local_dst), device=build_dev
            ).to_sparse_csr()
            return adj_csr, adj_t_csr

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
    all_ones = nnz == 0 or bool((adj_vals == 1).all().item())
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
    """GCN-style relational conv layer built on DGraph's HaloExchange + local SpMM.

    Supports both aggregate-then-transform (``aggr_first=True``, default) and
    transform-then-aggregate (``aggr_first=False``), which are mathematically
    equivalent for linear ``nn.Linear(..., bias=False)`` projections.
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
        aggr_first: bool = True,
        use_timers: bool = True,
    ):
        super(CommAwareGCN, self).__init__()
        self.linear = nn.Linear(in_channels, out_channels, bias=False)
        self.halo_exchanger = HaloExchange(comm)
        self.residual = residual
        self.name = name
        self.aggr_first = aggr_first
        self.use_timers = use_timers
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
        n = self.name
        has_batch_dim = x_src.dim() == 3
        if has_batch_dim:
            assert (
                x_src.size(0) == 1 and x_dst.size(0) == 1
            ), "only batch size 1 is supported"
            x_src = x_src.squeeze(0)
            x_dst = x_dst.squeeze(0)

        if self.aggr_first:
            with maybe_timer(f"{n}/comm/halo_exchange", self.use_timers):
                boundary = self.halo_exchanger(x_src, comm_pattern)

            with maybe_timer(f"{n}/compute/spmm", self.use_timers):
                x_aug = torch.cat([x_src, boundary], dim=0)
                adj_csr, adj_t_csr = self._get_adj(
                    comm_pattern, x_src.size(0), x_aug.device, x_aug.dtype
                )
                agg = PrecomputedTransposeSpMM.apply(adj_csr, adj_t_csr, x_aug)
                out = self.linear(agg)
        else:
            with maybe_timer(f"{n}/compute/linear", self.use_timers):
                h_src = self.linear(x_src)

            with maybe_timer(f"{n}/comm/halo_exchange", self.use_timers):
                boundary = self.halo_exchanger(h_src, comm_pattern)

            with maybe_timer(f"{n}/compute/spmm", self.use_timers):
                h_aug = torch.cat([h_src, boundary], dim=0)
                adj_csr, adj_t_csr = self._get_adj(
                    comm_pattern, h_src.size(0), h_aug.device, h_aug.dtype
                )
                out = PrecomputedTransposeSpMM.apply(adj_csr, adj_t_csr, h_aug)

        with maybe_timer(f"{n}/compute/res_bias", self.use_timers):
            if self.residual:
                out = out + self.res_net(x_dst)
            if self.bias is not None:
                out = out + self.bias

        if has_batch_dim:
            out = out.unsqueeze(0)

        return out


class CommAwareRGCN(nn.Module):
    """Relational GCN over heterogeneous node types and active relations."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int,
        num_relations: int,
        num_layers: int,
        comm: Communicator,
        dropout: float = 0.5,
        shared_adj_cache: Optional[Dict[tuple, Tuple[torch.Tensor, torch.Tensor]]] = None,
        active_relations: int = 5,
        aggr_first: bool = True,
        use_timers: bool = True,
        num_node_types: int = 3,
        edge_types: Optional[List[Tuple[int, int]]] = None,
    ):
        super(CommAwareRGCN, self).__init__()
        assert num_layers >= 1, "num_layers must be >= 1"
        assert active_relations >= 1, "active_relations must be >= 1"

        self.edge_types = (
            list(edge_types)
            if edge_types is not None
            else list(DEFAULT_MAG240M_EDGE_TYPES)
        )
        self.num_relations = num_relations
        self.active_relations = min(active_relations, num_relations, len(self.edge_types))
        self.num_layers = num_layers
        self.num_node_types = num_node_types
        self.dropout = dropout
        self.comm = comm
        self.aggr_first = aggr_first
        self.use_timers = use_timers
        self._shared_adj_cache: Dict[tuple, Tuple[torch.Tensor, torch.Tensor]] = (
            shared_adj_cache if shared_adj_cache is not None else {}
        )

        self.layers = nn.ModuleList()
        self.bn_layers = nn.ModuleList()
        self.skip_layers = nn.ModuleList()
        self._layer_rel_indices: List[List[int]] = []
        self._layer_dst_types: List[List[int]] = []

        for i in range(num_layers):
            in_dim = in_channels if i == 0 else hidden_channels
            is_last_layer = i == num_layers - 1

            rel_indices = [
                j
                for j in range(self.active_relations)
                if (not is_last_layer or self.edge_types[j][1] == 0)
            ]
            if self.active_relations == 1 or is_last_layer:
                dst_types = [0]
            else:
                dst_types = sorted(
                    {self.edge_types[j][1] for j in rel_indices} | {0}
                )

            self._layer_rel_indices.append(rel_indices)
            self._layer_dst_types.append(dst_types)

            layer_convs = nn.ModuleDict()
            for r in rel_indices:
                layer_convs[str(r)] = CommAwareGCN(
                    in_dim,
                    hidden_channels,
                    bias=True,
                    residual=True,
                    comm=comm,
                    name=f"rgcn/layer{i}/rel{r}",
                    shared_adj_cache=self._shared_adj_cache,
                    aggr_first=aggr_first,
                    use_timers=use_timers,
                )
            self.layers.append(layer_convs)

            layer_bns = nn.ModuleDict()
            for nt in dst_types:
                layer_bns[str(nt)] = DistributedBatchNorm1D(
                    hidden_channels, recompute=True
                )
            self.bn_layers.append(layer_bns)
            self.skip_layers.append(nn.Linear(in_dim, hidden_channels))

        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)

        self.mlp = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            DistributedBatchNorm1D(hidden_channels, recompute=True),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout, inplace=False),
            nn.Linear(hidden_channels, out_channels),
        )

    def forward(self, xs, edge_types, comm_patterns: List[CommunicationPattern]):
        assert len(edge_types) == len(comm_patterns)
        outs: List[Optional[torch.Tensor]] = list(xs)
        _mem_trace = (
            os.getenv("MAG240M_MEM_TRACE", "0") == "1" and self.comm.get_rank() == 0
        )

        for i in range(self.num_layers):
            rel_indices = self._layer_rel_indices[i]
            dst_types = self._layer_dst_types[i]

            with maybe_timer(f"rgcn/layer{i}/compute/skip", self.use_timers):
                temp_outs: Dict[int, torch.Tensor] = {
                    nt: self.skip_layers[i](outs[nt]) for nt in dst_types
                }
            if _mem_trace:
                print(
                    f"[mem_trace] layer{i} post-skip alloc={torch.cuda.memory_allocated()/1e9:.2f}GB max={torch.cuda.max_memory_allocated()/1e9:.2f}GB",
                    flush=True,
                )

            for j in rel_indices:
                src_edge_type, dst_edge_type = edge_types[j]
                conv = self.layers[i][str(j)]
                temp_outs[dst_edge_type] = temp_outs[dst_edge_type] + conv(
                    outs[dst_edge_type], outs[src_edge_type], comm_patterns[j]
                )

            if _mem_trace:
                print(
                    f"[mem_trace] layer{i} post-conv alloc={torch.cuda.memory_allocated()/1e9:.2f}GB max={torch.cuda.max_memory_allocated()/1e9:.2f}GB",
                    flush=True,
                )

            with maybe_timer(f"rgcn/layer{i}/compute/bn_act", self.use_timers):
                next_outs: List[Optional[torch.Tensor]] = [None] * len(outs)
                for nt in dst_types:
                    h = self.bn_layers[i][str(nt)](temp_outs[nt])
                    h = self.relu(h)
                    h = self.drop(h)
                    next_outs[nt] = h
                outs = next_outs

            if _mem_trace:
                print(
                    f"[mem_trace] layer{i} post-bn_act alloc={torch.cuda.memory_allocated()/1e9:.2f}GB max={torch.cuda.max_memory_allocated()/1e9:.2f}GB",
                    flush=True,
                )

        out = self.mlp(outs[0])
        if _mem_trace:
            print(
                f"[mem_trace] post-mlp alloc={torch.cuda.memory_allocated()/1e9:.2f}GB max={torch.cuda.max_memory_allocated()/1e9:.2f}GB",
                flush=True,
            )
        return out
