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

from contextlib import contextmanager
from typing import Callable, Optional

import torch
import torch.distributed as dist
from torch import nn
from torch.autograd import Function

from DGraph.utils.TimingReport import TimingReport

_BN_CHUNK_ROWS = 524288


@contextmanager
def maybe_timer(name: str, enabled: bool = True):
    """Enter TimingReport(name) only when enabled and TimingReport is initialized."""
    if enabled and TimingReport._is_initialized:
        with TimingReport(name):
            yield
    else:
        yield


def _is_dist_ready() -> bool:
    return dist.is_available() and dist.is_initialized()


def _compute_bn_forward(
    input: torch.Tensor,
    learned_gamma: Optional[torch.Tensor] = None,
    learned_beta: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
    return_x_hat: bool = True,
):
    """Synchronized 1D batch-norm forward with FP32 stat accumulation and chunked low-precision math."""
    num_features = input.size(1)
    is_dist = _is_dist_ready()

    local_sum = torch.sum(input, dim=0, dtype=torch.float32)
    local_count = torch.tensor(
        [float(input.size(0))], dtype=torch.float32, device=input.device
    )
    stats = torch.cat([local_sum, local_count], dim=0)
    if is_dist:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    global_num_rows = stats[num_features : num_features + 1]
    global_mean = stats[:num_features] / torch.clamp(global_num_rows, min=1.0)

    use_chunks = input.dtype != torch.float32 and input.size(0) > _BN_CHUNK_ROWS
    if use_chunks:
        local_var = torch.zeros(
            num_features, dtype=torch.float32, device=input.device
        )
        for s in range(0, input.size(0), _BN_CHUNK_ROWS):
            e = min(s + _BN_CHUNK_ROWS, input.size(0))
            diff = input[s:e].float() - global_mean
            local_var.add_((diff * diff).sum(dim=0))
    else:
        diff = input.float() - global_mean
        local_var = torch.sum(diff * diff, dim=0, dtype=torch.float32)

    if is_dist:
        dist.all_reduce(local_var, op=dist.ReduceOp.SUM)
    global_var = local_var / torch.clamp(global_num_rows, min=1.0)
    inv_std = torch.rsqrt(global_var + eps)

    has_affine = learned_gamma is not None and learned_beta is not None
    gamma_f = learned_gamma.view(-1).float() if has_affine else None
    beta_f = learned_beta.view(-1).float() if has_affine else None

    if use_chunks:
        output = torch.empty_like(input)
        x_hat = torch.empty_like(input) if return_x_hat else None
        for s in range(0, input.size(0), _BN_CHUNK_ROWS):
            e = min(s + _BN_CHUNK_ROWS, input.size(0))
            x_hat_chunk = (input[s:e].float() - global_mean) * inv_std
            if return_x_hat:
                x_hat[s:e] = x_hat_chunk.to(input.dtype)
            if has_affine:
                out_chunk = x_hat_chunk * gamma_f + beta_f
            else:
                out_chunk = x_hat_chunk
            output[s:e] = out_chunk.to(input.dtype)
    else:
        x_hat_f = (input.float() - global_mean) * inv_std
        x_hat = x_hat_f.to(input.dtype) if return_x_hat else None
        if has_affine:
            output = (x_hat_f * gamma_f + beta_f).to(input.dtype)
        else:
            output = x_hat_f.to(input.dtype)

    return output, x_hat, global_mean, global_var, global_num_rows


def _compute_bn_backward(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    x_hat: Optional[torch.Tensor],
    mean: torch.Tensor,
    var: torch.Tensor,
    num_rows: torch.Tensor,
    learned_gamma: Optional[torch.Tensor] = None,
    learned_beta: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
):
    """Exact synchronized BatchNorm backward using a single fused all-reduce."""
    num_features = x.size(1)
    is_dist = _is_dist_ready()
    inv_std = torch.rsqrt(var + eps)
    n_global = torch.clamp(num_rows, min=1.0)
    use_chunks = (
        x_hat is None
        or (x.dtype != torch.float32 and x.size(0) > _BN_CHUNK_ROWS)
    )

    if use_chunks:
        local_sum_dy = torch.zeros(
            num_features, dtype=torch.float32, device=x.device
        )
        local_sum_dy_xhat = torch.zeros(
            num_features, dtype=torch.float32, device=x.device
        )
        for s in range(0, x.size(0), _BN_CHUNK_ROWS):
            e = min(s + _BN_CHUNK_ROWS, x.size(0))
            go_chunk = grad_output[s:e].float()
            if x_hat is None:
                x_hat_chunk = (x[s:e].float() - mean) * inv_std
            else:
                x_hat_chunk = x_hat[s:e].float()
            local_sum_dy.add_(go_chunk.sum(dim=0))
            local_sum_dy_xhat.add_((go_chunk * x_hat_chunk).sum(dim=0))
    else:
        go_f = grad_output.float()
        x_hat_f = x_hat.float()
        local_sum_dy = go_f.sum(dim=0)
        local_sum_dy_xhat = (go_f * x_hat_f).sum(dim=0)

    packed = torch.stack([local_sum_dy, local_sum_dy_xhat], dim=0)
    if is_dist:
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
    global_sum_dy = packed[0]
    global_sum_dy_xhat = packed[1]

    has_affine = learned_gamma is not None and learned_beta is not None
    if has_affine:
        global_dbeta = global_sum_dy.unsqueeze(0).to(learned_beta.dtype)
        global_dgamma = global_sum_dy_xhat.unsqueeze(0).to(learned_gamma.dtype)
        scale = (inv_std * learned_gamma.view(-1).float()) / n_global
    else:
        global_dgamma = None
        global_dbeta = None
        scale = inv_std / n_global

    if use_chunks:
        dx = torch.empty_like(x)
        for s in range(0, x.size(0), _BN_CHUNK_ROWS):
            e = min(s + _BN_CHUNK_ROWS, x.size(0))
            go_chunk = grad_output[s:e].float()
            if x_hat is None:
                x_hat_chunk = (x[s:e].float() - mean) * inv_std
            else:
                x_hat_chunk = x_hat[s:e].float()
            dx_chunk = scale * (
                n_global * go_chunk
                - global_sum_dy
                - x_hat_chunk * global_sum_dy_xhat
            )
            dx[s:e] = dx_chunk.to(x.dtype)
    else:
        dx = (
            scale
            * (n_global * go_f - global_sum_dy - x_hat_f * global_sum_dy_xhat)
        ).to(x.dtype)

    return dx, global_dgamma, global_dbeta


class DistributedBN_with_Recompute(Function):
    @staticmethod
    def forward(ctx, input, learned_gamma=None, learned_beta=None, eps=1e-5):
        ctx.learned_gamma = learned_gamma
        ctx.learned_beta = learned_beta
        ctx.eps = eps
        output, _, global_mean, global_var, global_num_rows = _compute_bn_forward(
            input, learned_gamma, learned_beta, eps=eps, return_x_hat=False
        )
        ctx.save_for_backward(input, global_mean, global_var, global_num_rows)
        ctx.mark_non_differentiable(global_mean, global_var, global_num_rows)
        return output, global_mean, global_var, global_num_rows

    @staticmethod
    def backward(ctx, grad_output, grad_mean, grad_var, grad_num_rows):
        x, mean, var, num_rows = ctx.saved_tensors
        dx, global_dgamma, global_dbeta = _compute_bn_backward(
            grad_output,
            x,
            None,
            mean,
            var,
            num_rows,
            ctx.learned_gamma,
            ctx.learned_beta,
            eps=ctx.eps,
        )
        return dx, global_dgamma, global_dbeta, None


class DistributedBN_Impl(Function):
    @staticmethod
    def forward(ctx, input, learned_gamma=None, learned_beta=None, eps=1e-5):
        output, x_hat, global_mean, global_var, global_num_rows = _compute_bn_forward(
            input, learned_gamma, learned_beta, eps=eps, return_x_hat=True
        )
        ctx.save_for_backward(input, x_hat, global_mean, global_var, global_num_rows)
        ctx.mark_non_differentiable(global_mean, global_var, global_num_rows)
        ctx.learned_gamma = learned_gamma
        ctx.learned_beta = learned_beta
        ctx.eps = eps
        return output, global_mean, global_var, global_num_rows

    @staticmethod
    def backward(ctx, grad_output, grad_mean, grad_var, grad_num_rows):
        x, x_hat, mean, var, num_rows = ctx.saved_tensors
        dx, global_dgamma, global_dbeta = _compute_bn_backward(
            grad_output,
            x,
            x_hat,
            mean,
            var,
            num_rows,
            ctx.learned_gamma,
            ctx.learned_beta,
            eps=ctx.eps,
        )
        return dx, global_dgamma, global_dbeta, None


class DistributedBatchNorm1D(nn.Module):
    def __init__(
        self,
        num_features,
        eps=1e-5,
        momentum=0.1,
        affine=True,
        track_running_stats=True,
        recompute=False,
    ):
        super(DistributedBatchNorm1D, self).__init__()
        if affine:
            self.gamma = nn.Parameter(torch.ones(1, num_features))
            self.beta = nn.Parameter(torch.zeros(1, num_features))
        else:
            self.register_parameter("gamma", None)
            self.register_parameter("beta", None)
        self.eps = eps
        self.momentum = momentum
        self.track_running_stats = track_running_stats
        if self.track_running_stats:
            self.register_buffer("running_mean", torch.zeros(1, num_features))
            self.register_buffer("running_var", torch.ones(1, num_features))
            self.register_buffer(
                "num_batches_tracked", torch.tensor(0, dtype=torch.long)
            )
        else:
            self.register_parameter("running_mean", None)
            self.register_parameter("running_var", None)
            self.register_parameter("num_batches_tracked", None)
        self.recompute = recompute
        if recompute:
            self.bn: Callable = DistributedBN_with_Recompute.apply
        else:
            self.bn: Callable = DistributedBN_Impl.apply

    def forward(self, x):
        was_3d = x.dim() == 3
        if was_3d:
            assert x.size(0) == 1, "only mini-batch size 1 is supported"
            x = x.squeeze(0)
        elif x.dim() != 2:
            raise ValueError("Expected 2D or 3D input (got {}D input)".format(x.dim()))

        if self.training:
            if self.track_running_stats:
                self.num_batches_tracked += 1
            y, mean, var, global_num_rows = self.bn(
                x, self.gamma, self.beta, self.eps
            )

            if self.track_running_stats:
                with torch.no_grad():
                    n_val = float(global_num_rows.item())
                    unbiased_scale = n_val / max(n_val - 1.0, 1.0)
                    mean_2d = mean.view(1, -1).to(self.running_mean.dtype)
                    var_2d = (var.view(1, -1) * unbiased_scale).to(
                        self.running_var.dtype
                    )
                    self.running_mean.copy_(
                        (1 - self.momentum) * self.running_mean
                        + self.momentum * mean_2d
                    )
                    self.running_var.copy_(
                        (1 - self.momentum) * self.running_var
                        + self.momentum * var_2d
                    )
        else:
            mean_2d = self.running_mean.float()
            inv_std = torch.rsqrt(self.running_var.float() + self.eps)
            if x.dtype != torch.float32 and x.size(0) > _BN_CHUNK_ROWS:
                y = torch.empty_like(x)
                gamma_f = (
                    self.gamma.float()
                    if self.gamma is not None and self.beta is not None
                    else None
                )
                beta_f = (
                    self.beta.float()
                    if self.gamma is not None and self.beta is not None
                    else None
                )
                for s in range(0, x.size(0), _BN_CHUNK_ROWS):
                    e = min(s + _BN_CHUNK_ROWS, x.size(0))
                    y_chunk = (x[s:e].float() - mean_2d) * inv_std
                    if gamma_f is not None:
                        y_chunk = y_chunk * gamma_f + beta_f
                    y[s:e] = y_chunk.to(x.dtype)
            else:
                y_f = (x.float() - mean_2d) * inv_std
                if self.gamma is not None and self.beta is not None:
                    y_f = y_f * self.gamma.float() + self.beta.float()
                y = y_f.to(x.dtype)

        if was_3d:
            y = y.unsqueeze(0)
        return y


def GetGlobalVal(local_val, device: Optional[torch.device] = None):
    """Get the global sum of a local scalar value across all ranks."""
    if device is None:
        use_cuda = (
            torch.cuda.is_available()
            and _is_dist_ready()
            and dist.get_backend() == "nccl"
        )
        device = torch.device("cuda") if use_cuda else torch.device("cpu")
    global_val = torch.tensor([float(local_val)], dtype=torch.float64, device=device)
    if _is_dist_ready():
        dist.all_reduce(global_val, op=dist.ReduceOp.SUM)
    return global_val.item()
