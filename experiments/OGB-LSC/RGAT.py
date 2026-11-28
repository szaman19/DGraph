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

import math
import os
from typing import Any, Dict, List, Optional, Tuple, overload

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from distributed_layers import DistributedBatchNorm1D, maybe_timer
from DGraph import Communicator
from DGraph.distributed import HaloExchange
from DGraph.distributed.commInfo import CommunicationPattern
from DGraph.distributed.nccl import (
    NCCLBackendEngine,
    NCCLEdgeConditionedGraphCommPlan,
)

DEFAULT_MAG240M_EDGE_TYPES: List[Tuple[int, int]] = [
    (0, 0),
    (0, 1),
    (1, 0),
    (1, 2),
    (2, 1),
]


def print_on_rank_zero(*args, **kwargs):
    dist.barrier()
    if dist.get_rank() == 0:
        print(*args, **kwargs)
    dist.barrier()


def print_on_all_ranks(*args, **kwargs):
    dist.barrier()
    for rank in range(dist.get_world_size()):
        if dist.get_rank() == rank:
            print(*args, **kwargs)
        dist.barrier()


class ConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ConvLayer, self).__init__()
        self.conv = nn.Linear(in_channels, out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.act(x)
        return x


class LegacyEdgeCommGAT(nn.Module):
    """Legacy 5-collective edge-conditioned GAT layer (FP32 only)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        comm: Communicator,
        heads: int = 1,
        bias: bool = True,
        residual: bool = False,
        hetero: bool = False,
        name: str = "gat",
        use_timers: bool = True,
    ):
        super(LegacyEdgeCommGAT, self).__init__()
        self.conv1 = nn.Linear(in_channels, out_channels, bias=False)
        self.comm = comm
        self.project_message = nn.Linear(2 * out_channels, 1)
        self.leaky_relu = nn.LeakyReLU(0.2, inplace=True)
        self.residual = residual
        self.heads = heads
        self.hetero = hetero
        self.name = name
        self.use_timers = use_timers
        if self.residual:
            self.res_net = nn.Linear(in_channels, out_channels, bias=False)
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
            nn.init.zeros_(self.bias)
        else:
            self.register_parameter("bias", None)

    @overload
    def forward(
        self,
        x: torch.Tensor,
        comm_plan: NCCLEdgeConditionedGraphCommPlan,
        *,
        x_j: Optional[torch.Tensor] = None,
    ): ...

    @overload
    def forward(
        self,
        x: torch.Tensor,
        *,
        edge_index: Any,
        rank_mapping: Any,
        x_j: Optional[torch.Tensor] = None,
        src_gather_cache: Optional[Any] = None,
        dest_gather_cache: Optional[Any] = None,
        dest_scatter_cache: Optional[Any] = None,
    ): ...

    def forward(
        self,
        x,
        comm_plan=None,
        *,
        edge_index=None,
        rank_mapping=None,
        x_j=None,
        src_gather_cache=None,
        dest_gather_cache=None,
        dest_scatter_cache=None,
    ):
        if comm_plan is not None:
            return self._forward_comm_plan(x, comm_plan, x_j=x_j)

        return self._forward_coo(
            x,
            edge_index=edge_index,
            rank_mapping=rank_mapping,
            x_j=x_j,
            src_gather_cache=src_gather_cache,
            dest_gather_cache=dest_gather_cache,
            dest_scatter_cache=dest_scatter_cache,
        )

    def _process_messages(self, h, h_j):
        messages = torch.cat([h, h_j], dim=-1)
        edge_scores = self.leaky_relu(self.project_message(messages))
        numerator = torch.exp(edge_scores)
        return numerator

    def _calc_attention_messages(self, neighbor_features, numerator, denominator):
        alpha_ij = numerator / (denominator + 1e-16)
        attention_messages = neighbor_features * alpha_ij
        return attention_messages

    def _apply_res_and_bias(self, out, x):
        if self.residual:
            out = out + self.res_net(x)
        if self.bias is not None:
            out = out + self.bias
        return out

    def _forward_comm_plan(
        self, x, comm_plan: NCCLEdgeConditionedGraphCommPlan, x_j=None
    ):
        n = self.name
        has_batch_dim = x.dim() == 3

        with maybe_timer(f"{n}/compute/conv1", self.use_timers):
            h = self.conv1(x)

            source_graph_plan = comm_plan.source_graph_plan
            if self.hetero:
                assert x_j is not None
                h_j = self.conv1(x_j)
                assert comm_plan.dest_graph_plan is not None
                dest_graph_plan = comm_plan.dest_graph_plan
            else:
                h_j = h
                dest_graph_plan = source_graph_plan

        assert isinstance(self.comm._Communicator__backend_engine, NCCLBackendEngine)

        with maybe_timer(f"{n}/comm/gather_dest", self.use_timers):
            h_i = self.comm.gather(h, comm_plan=dest_graph_plan)

        with maybe_timer(f"{n}/comm/gather_src", self.use_timers):
            h_j = self.comm.gather(h_j, comm_plan=source_graph_plan)

        with maybe_timer(f"{n}/compute/attention_score", self.use_timers):
            numerator = self._process_messages(h_i, h_j)

        with maybe_timer(f"{n}/comm/scatter_denom", self.use_timers):
            denominator = self.comm.scatter(numerator, comm_plan=dest_graph_plan)

        with maybe_timer(f"{n}/comm/gather_denom", self.use_timers):
            denominator = self.comm.gather(denominator, comm_plan=dest_graph_plan)

        with maybe_timer(f"{n}/compute/attention_apply", self.use_timers):
            attention_messages = self._calc_attention_messages(
                h_j, numerator, denominator
            )

        with maybe_timer(f"{n}/comm/scatter_out", self.use_timers):
            out = self.comm.scatter(attention_messages, comm_plan=dest_graph_plan)

        with maybe_timer(f"{n}/compute/res_bias", self.use_timers):
            out = self._apply_res_and_bias(out, x)

        if not has_batch_dim and out.dim() == 3:
            out = out.squeeze(0)
        return out

    def _forward_coo(
        self,
        x,
        edge_index,
        rank_mapping,
        x_j=None,
        src_gather_cache=None,
        dest_gather_cache=None,
        dest_scatter_cache=None,
    ):
        h = self.conv1(x)
        if self.hetero:
            assert x_j is not None
            h_j = self.conv1(x_j)
        else:
            h_j = h

        _src_indices = edge_index[:, 0, :]
        _dst_indices = edge_index[:, 1, :]
        _src_rank_mappings = torch.cat(
            [rank_mapping[0].unsqueeze(0), rank_mapping[0].unsqueeze(0)], dim=0
        )
        _dst_rank_mappings = torch.cat(
            [rank_mapping[0].unsqueeze(0), rank_mapping[1].unsqueeze(0)], dim=0
        )

        h_i = self.comm.gather(
            h, _dst_indices, _dst_rank_mappings, cache=dest_gather_cache
        )
        h_j = self.comm.gather(
            h_j, _src_indices, _src_rank_mappings, cache=src_gather_cache
        )
        numerator = self._process_messages(h_i, h_j)
        denominator = self.comm.scatter(
            numerator,
            _dst_indices,
            _dst_rank_mappings,
            h.size(1),
            cache=dest_scatter_cache,
        )
        denominator = self.comm.gather(
            denominator, _src_indices, _src_rank_mappings, cache=dest_gather_cache
        )
        attention_messages = self._calc_attention_messages(h_j, numerator, denominator)
        out = self.comm.scatter(
            attention_messages,
            _dst_indices,
            _dst_rank_mappings,
            h.size(1),
            cache=dest_scatter_cache,
        )
        out = self._apply_res_and_bias(out, x)
        return out


# Backward-compatible alias
CommAwareGAT = LegacyEdgeCommGAT


class ChunkedEdgeGATAggr(torch.autograd.Function):
    """Exact multi-head GAT aggregation evaluated in edge chunks so zero [E_local, ...]
    edge-activation tensors are saved for backward."""

    @staticmethod
    def forward(
        ctx,
        h_src_aug: torch.Tensor,
        e_dst: torch.Tensor,
        e_src_aug: torch.Tensor,
        src_idx: torch.Tensor,
        dst_idx: torch.Tensor,
        negative_slope: float,
        chunk_size: int,
    ) -> torch.Tensor:
        n_dst, heads, head_dim = e_dst.size(0), e_dst.size(1), h_src_aug.size(2)
        e_local = src_idx.numel()
        device = h_src_aug.device

        if e_local == 0:
            ctx.empty_edges = True
            ctx.h_src_shape = h_src_aug.shape
            ctx.h_src_dtype = h_src_aug.dtype
            ctx.e_dst_shape = e_dst.shape
            ctx.e_dst_dtype = e_dst.dtype
            ctx.e_src_shape = e_src_aug.shape
            ctx.e_src_dtype = e_src_aug.dtype
            return torch.zeros(
                (n_dst, heads, head_dim), dtype=h_src_aug.dtype, device=device
            )

        ctx.empty_edges = False
        ctx.negative_slope = float(negative_slope)
        ctx.chunk_size = int(chunk_size)

        with torch.no_grad():
            max_per_dst = torch.full(
                (n_dst, heads), -float("inf"), dtype=torch.float32, device=device
            )
            for s in range(0, e_local, chunk_size):
                e = min(s + chunk_size, e_local)
                sc = src_idx[s:e]
                dc = dst_idx[s:e]
                logits = F.leaky_relu(
                    e_dst[dc].float() + e_src_aug[sc].float(),
                    negative_slope=negative_slope,
                )
                max_per_dst.scatter_reduce_(
                    0,
                    dc.unsqueeze(-1).expand(-1, heads),
                    logits,
                    reduce="amax",
                    include_self=True,
                )
            max_per_dst = torch.where(
                torch.isinf(max_per_dst), torch.zeros_like(max_per_dst), max_per_dst
            )

            denom = torch.zeros((n_dst, heads), dtype=torch.float32, device=device)
            for s in range(0, e_local, chunk_size):
                e = min(s + chunk_size, e_local)
                sc = src_idx[s:e]
                dc = dst_idx[s:e]
                logits = F.leaky_relu(
                    e_dst[dc].float() + e_src_aug[sc].float(),
                    negative_slope=negative_slope,
                )
                alpha_num = torch.exp(logits - max_per_dst[dc])
                denom.index_add_(0, dc, alpha_num)

            out = torch.zeros(
                (n_dst, heads, head_dim), dtype=h_src_aug.dtype, device=device
            )
            for s in range(0, e_local, chunk_size):
                e = min(s + chunk_size, e_local)
                sc = src_idx[s:e]
                dc = dst_idx[s:e]
                logits = F.leaky_relu(
                    e_dst[dc].float() + e_src_aug[sc].float(),
                    negative_slope=negative_slope,
                )
                alpha_num = torch.exp(logits - max_per_dst[dc])
                alpha = (alpha_num / (denom[dc] + 1e-12)).to(h_src_aug.dtype)
                msg = h_src_aug[sc] * alpha.unsqueeze(-1)
                out.index_add_(0, dc, msg)

        ctx.save_for_backward(
            h_src_aug, e_dst, e_src_aug, max_per_dst, denom, out, src_idx, dst_idx
        )
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.empty_edges:
            dev = grad_out.device
            return (
                torch.zeros(ctx.h_src_shape, dtype=ctx.h_src_dtype, device=dev),
                torch.zeros(ctx.e_dst_shape, dtype=ctx.e_dst_dtype, device=dev),
                torch.zeros(ctx.e_src_shape, dtype=ctx.e_src_dtype, device=dev),
                None,
                None,
                None,
                None,
            )

        (
            h_src_aug,
            e_dst,
            e_src_aug,
            max_per_dst,
            denom,
            out,
            src_idx,
            dst_idx,
        ) = ctx.saved_tensors
        negative_slope = ctx.negative_slope
        chunk_size = ctx.chunk_size
        e_local = src_idx.numel()
        device = grad_out.device

        grad_h_src = torch.zeros_like(h_src_aug)
        grad_e_dst = torch.zeros(e_dst.shape, dtype=torch.float32, device=device)
        grad_e_src = torch.zeros(e_src_aug.shape, dtype=torch.float32, device=device)

        dot_v = (grad_out.float() * out.float()).sum(dim=-1)

        for s in range(0, e_local, chunk_size):
            e = min(s + chunk_size, e_local)
            sc = src_idx[s:e]
            dc = dst_idx[s:e]
            pre = e_dst[dc].float() + e_src_aug[sc].float()
            logits = F.leaky_relu(pre, negative_slope=negative_slope)
            alpha = torch.exp(logits - max_per_dst[dc]) / (denom[dc] + 1e-12)

            go_d = grad_out[dc]
            grad_h_src.index_add_(
                0, sc, go_d * alpha.to(grad_h_src.dtype).unsqueeze(-1)
            )

            d_alpha = (go_d.float() * h_src_aug[sc].float()).sum(dim=-1)
            d_logits = alpha * (d_alpha - dot_v[dc])
            d_pre = torch.where(pre > 0, d_logits, d_logits * negative_slope)

            grad_e_dst.index_add_(0, dc, d_pre)
            grad_e_src.index_add_(0, sc, d_pre)

        return (
            grad_h_src,
            grad_e_dst.to(e_dst.dtype),
            grad_e_src.to(e_src_aug.dtype),
            None,
            None,
            None,
            None,
        )


class HaloCommGAT(nn.Module):
    """Multi-head GAT layer built on DGraph's unified CommunicationPattern + HaloExchange."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        comm: Communicator,
        heads: int = 4,
        bias: bool = True,
        residual: bool = False,
        negative_slope: float = 0.2,
        edge_chunk_size: Optional[int] = None,
        name: str = "gat",
        shared_edge_cache: Optional[Dict[tuple, Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_timers: bool = True,
    ):
        super(HaloCommGAT, self).__init__()
        effective_heads = (
            heads if out_channels % heads == 0 else math.gcd(out_channels, heads)
        )
        self.heads = effective_heads
        self.head_dim = out_channels // effective_heads
        self.out_channels = out_channels
        self.negative_slope = negative_slope
        self.edge_chunk_size = edge_chunk_size
        self.residual = residual
        self.name = name
        self.use_timers = use_timers
        self.halo_exchanger = HaloExchange(comm)
        self._edge_cache: Dict[tuple, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._shared_edge_cache = shared_edge_cache

        self.lin_src = nn.Linear(in_channels, out_channels, bias=False)
        self.lin_dst = nn.Linear(in_channels, out_channels, bias=False)
        self.att_src = nn.Parameter(torch.empty(1, self.heads, self.head_dim))
        self.att_dst = nn.Parameter(torch.empty(1, self.heads, self.head_dim))
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)

        if self.residual:
            self.res_net = nn.Linear(in_channels, out_channels, bias=False)
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
            nn.init.zeros_(self.bias)
        else:
            self.register_parameter("bias", None)

    def _get_edge_indices(
        self, comm_pattern: CommunicationPattern, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cache = (
            self._shared_edge_cache
            if self._shared_edge_cache is not None
            else self._edge_cache
        )
        key = (id(comm_pattern), device)
        cached = cache.get(key)
        if cached is None:
            src_idx = comm_pattern.local_edge_list[:, 0].to(
                device=device, dtype=torch.long
            ).contiguous()
            dst_idx = comm_pattern.local_edge_list[:, 1].to(
                device=device, dtype=torch.long
            ).contiguous()
            cached = (src_idx, dst_idx)
            cache[key] = cached
        return cached

    def forward(
        self,
        x_dst: torch.Tensor,
        x_src: torch.Tensor,
        comm_pattern: CommunicationPattern,
    ) -> torch.Tensor:
        n = self.name
        has_batch_dim = x_src.dim() == 3
        if has_batch_dim:
            assert (
                x_src.size(0) == 1 and x_dst.size(0) == 1
            ), "only batch size 1 is supported"
            x_src = x_src.squeeze(0)
            x_dst = x_dst.squeeze(0)

        n_dst = x_dst.size(0)
        k = self.heads
        c = self.head_dim

        with maybe_timer(f"{n}/compute/proj", self.use_timers):
            h_src_local = self.lin_src(x_src).view(-1, k, c)
            h_dst = self.lin_dst(x_dst).view(-1, k, c)
            e_src_local = (h_src_local * self.att_src).sum(dim=-1)
            e_dst = (h_dst * self.att_dst).sum(dim=-1)
            packed_local = torch.cat(
                [h_src_local.reshape(-1, k * c), e_src_local], dim=-1
            )

        with maybe_timer(f"{n}/comm/halo_exchange", self.use_timers):
            packed_halo = self.halo_exchanger(packed_local, comm_pattern)

        with maybe_timer(f"{n}/compute/attention_aggr", self.use_timers):
            packed_aug = torch.cat([packed_local, packed_halo], dim=0)
            h_src_aug = packed_aug[:, : k * c].view(-1, k, c)
            e_src_aug = packed_aug[:, k * c :]
            src_idx, dst_idx = self._get_edge_indices(comm_pattern, x_dst.device)

            if self.edge_chunk_size is not None:
                out = ChunkedEdgeGATAggr.apply(
                    h_src_aug,
                    e_dst,
                    e_src_aug,
                    src_idx,
                    dst_idx,
                    self.negative_slope,
                    self.edge_chunk_size,
                )
            elif src_idx.numel() == 0:
                out = torch.zeros(
                    (n_dst, k, c), dtype=x_dst.dtype, device=x_dst.device
                )
            else:
                logits = F.leaky_relu(
                    e_dst[dst_idx] + e_src_aug[src_idx],
                    negative_slope=self.negative_slope,
                )
                with torch.no_grad():
                    max_per_dst = torch.full(
                        (n_dst, k),
                        -float("inf"),
                        dtype=torch.float32,
                        device=x_dst.device,
                    )
                    max_per_dst.scatter_reduce_(
                        0,
                        dst_idx.unsqueeze(-1).expand(-1, k),
                        logits.float(),
                        reduce="amax",
                        include_self=True,
                    )
                    max_per_dst = torch.where(
                        torch.isinf(max_per_dst),
                        torch.zeros_like(max_per_dst),
                        max_per_dst,
                    )
                alpha_num = torch.exp(logits.float() - max_per_dst[dst_idx])
                denom = torch.zeros(
                    (n_dst, k), dtype=torch.float32, device=x_dst.device
                )
                denom.index_add_(0, dst_idx, alpha_num)
                alpha = (alpha_num / (denom[dst_idx] + 1e-12)).to(x_dst.dtype)
                msg = h_src_aug[src_idx] * alpha.unsqueeze(-1)
                out = torch.zeros(
                    (n_dst, k, c), dtype=x_dst.dtype, device=x_dst.device
                )
                out.index_add_(0, dst_idx, msg)

            out = out.reshape(n_dst, k * c)

        with maybe_timer(f"{n}/compute/res_bias", self.use_timers):
            if self.residual:
                out = out + self.res_net(x_dst)
            if self.bias is not None:
                out = out + self.bias

        if has_batch_dim:
            out = out.unsqueeze(0)
        return out


class CommAwareRGAT(nn.Module):
    """Relational GAT supporting both unified HaloExchange and legacy 5-collective edge comm."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int,
        num_relations: int,
        num_layers: int,
        heads: int,
        comm: Communicator,
        dropout: float = 0.5,
        comm_mode: str = "halo",
        active_relations: int = 5,
        edge_chunk_size: Optional[int] = None,
        shared_edge_cache: Optional[Dict[tuple, Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_timers: bool = True,
        num_node_types: int = 3,
        edge_types: Optional[List[Tuple[int, int]]] = None,
    ):
        super(CommAwareRGAT, self).__init__()
        assert comm_mode in (
            "halo",
            "legacy_edge_5coll",
        ), f"Unsupported comm_mode '{comm_mode}'"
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
        self.comm_mode = comm_mode
        self.edge_chunk_size = edge_chunk_size
        self.use_timers = use_timers
        self._shared_edge_cache: Dict[tuple, Tuple[torch.Tensor, torch.Tensor]] = (
            shared_edge_cache if shared_edge_cache is not None else {}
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
                if comm_mode == "halo":
                    layer_convs[str(r)] = HaloCommGAT(
                        in_dim,
                        hidden_channels,
                        heads=heads,
                        bias=True,
                        residual=True,
                        comm=comm,
                        edge_chunk_size=edge_chunk_size,
                        name=f"rgat/layer{i}/rel{r}",
                        shared_edge_cache=self._shared_edge_cache,
                        use_timers=use_timers,
                    )
                else:
                    layer_convs[str(r)] = LegacyEdgeCommGAT(
                        in_dim,
                        hidden_channels,
                        heads=heads,
                        bias=True,
                        residual=True,
                        comm=comm,
                        hetero=True,
                        name=f"rgat/layer{i}/rel{r}",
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

    def forward(self, xs, edge_types, comm_plans: List[Any]):
        assert len(edge_types) == len(comm_plans)
        outs: List[Optional[torch.Tensor]] = list(xs)

        for i in range(self.num_layers):
            rel_indices = self._layer_rel_indices[i]
            dst_types = self._layer_dst_types[i]

            with maybe_timer(f"rgat/layer{i}/compute/skip", self.use_timers):
                temp_outs: Dict[int, torch.Tensor] = {
                    nt: self.skip_layers[i](outs[nt]) for nt in dst_types
                }

            for j in rel_indices:
                src_edge_type, dst_edge_type = edge_types[j]
                conv = self.layers[i][str(j)]
                if self.comm_mode == "halo":
                    temp_outs[dst_edge_type] = temp_outs[dst_edge_type] + conv(
                        outs[dst_edge_type], outs[src_edge_type], comm_plans[j]
                    )
                else:
                    temp_outs[dst_edge_type] = temp_outs[dst_edge_type] + conv(
                        outs[dst_edge_type],
                        x_j=outs[src_edge_type],
                        comm_plan=comm_plans[j],
                    )

            with maybe_timer(f"rgat/layer{i}/compute/bn_act", self.use_timers):
                next_outs: List[Optional[torch.Tensor]] = [None] * len(outs)
                for nt in dst_types:
                    h = self.bn_layers[i][str(nt)](temp_outs[nt])
                    h = self.relu(h)
                    h = self.drop(h)
                    next_outs[nt] = h
                outs = next_outs

        return self.mlp(outs[0])
