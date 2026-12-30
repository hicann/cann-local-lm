# !/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#
# The code snippet comes from mit-han-lab/llm-awq
# (https://github.com/mit-han-lab/llm-awq).
#
# Copyright (c) 2023 MIT HAN Lab
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# AWQ (Activation-aware Weight Quantization) core:
#   - per-input-channel scale grid search driven by activation magnitude
#   - per-group weight clip search (activation-weighted error metric)
#   - scale folding into the preceding norm module (tensor-identity adjacency)
# The final group quantization reuses dopt GPTQ's Quantizer so the produced
# artifacts (fake-quant weight + group_scale/group_zero) stay identical.

import torch
import torch.nn as nn

from dopt_lm.common_tools.log import Logger
from dopt_lm.opt_funcs.weight_quant_ptq.ptq_algo_hessian.quant import Quantizer


def _per_group_minmax(w, group_size):
    """Per-group symmetric max of |w|: [out, in] -> [out, in]."""
    groups = w.reshape(w.shape[0], -1, group_size).abs().amax(dim=2)
    return groups.repeat_interleave(group_size, dim=1)


def _clip_quantize(w, bit, group_size, sym, shrink):
    """Quantize w with per-group symmetric range shrunken by factor ``shrink``.

    Returns (fake-quant weight, per-group scale, per-group zero).
    Mirrors GPTQ's per-group find_params/quantize loop (sym=True path).
    """
    quantizer = Quantizer()
    quantizer.configure(bit, perchannel=True, sym=sym, mse=False)
    scales, zeros = [], []
    q = torch.zeros_like(w)
    for start in range(0, w.shape[1], group_size):
        block = w[:, start : start + group_size]
        rng = shrink * block.abs().amax(dim=1, keepdim=True)
        block = block.clamp(-rng, rng)
        quantizer.find_params(block, weight=True)
        q[:, start : start + group_size] = quantizer.quantize(block)
        scales.append(quantizer.scale)
        zeros.append(quantizer.zero)
    return q, torch.cat(scales, dim=1), torch.cat(zeros, dim=1)


def _quant_error(w, q, x_mean, metric):
    """Activation-aware reconstruction error, lower is better.

    mix: sum_ij (w_ij - q_ij)^2 * x_mean_j^2 (diagonal-Hessian approximation);
    min: per-row |w - q|.norm -> sum; max: same -> max over rows.
    """
    diff = w - q
    if metric == "min":
        return diff.abs().pow(2.4).sum(dim=1).sum()
    if metric == "max":
        return diff.abs().pow(2.4).sum(dim=1).max()
    if metric != "mix":
        raise ValueError(f"unsupported awq metric: {metric}")
    return (diff.pow(2) * x_mean.pow(2).view(1, -1)).sum()


@torch.no_grad()
def search_module_scale(
    weights,
    x_mean,
    bit,
    group_size,
    sym=True,
    n_grid=20,
    maxshrink=0.8,
    metric="mix",
):
    """Grid-search the per-input-channel AWQ scale for one consumer group.

    weights: list of [out, in] tensors sharing the same in_features (the
    linears fed by one norm); x_mean: [in] combined (elementwise max)
    activation magnitude of the group. ratio=0 yields the all-ones scale,
    so "no scaling" is always part of the search space.
    """
    scales, errs = [], []
    for i in range(n_grid):
        ratio = i / n_grid
        scale = x_mean.pow(ratio).clamp(min=1e-4).view(-1)
        scale = scale / (scale.max() * scale.min()).sqrt()
        err = 0
        for w in weights:
            ws = w * scale.view(1, -1)
            q, _, _ = _clip_quantize(ws, bit, group_size, sym, 1.0)
            err += _quant_error(w, q / scale.view(1, -1), x_mean, metric)
        scales.append(scale)
        errs.append(err)
    if not errs:
        raise ValueError("awq scale search requires n_grid >= 1")
    # 单次 argmin 下发主机, 避免网格循环里逐档 .item() 造成 NPU/CUDA 同步
    best_scale = scales[torch.stack(errs).argmin().item()]
    if torch.isnan(best_scale).any():
        raise RuntimeError("awq scale search produced NaN")
    return best_scale


@torch.no_grad()
def search_weight_clip(
    w,
    x_mean,
    bit,
    group_size,
    sym=True,
    n_grid=20,
    maxshrink=0.8,
    metric="mix",
):
    """Search the per-group weight clipping factor; returns the clipped weight.

    Applied to every quantized linear (including non-foldable ones such as
    o_proj / down_proj): tightens min/max ranges to the actual weight
    distribution before the final group quantization.
    """
    shrinks, errs = [], []
    for i in range(n_grid):
        shrink = 1 - (i / n_grid) * maxshrink
        q, _, _ = _clip_quantize(w, bit, group_size, sym, shrink)
        err = _quant_error(w, q, x_mean, metric)
        shrinks.append(shrink)
        errs.append(err)
    if not errs:
        raise ValueError("awq clip search requires n_grid >= 1")
    # 单次 argmin 下发主机; 并列时 argmin 取最小下标, 即保守地偏好不裁剪 (shrink=1)
    best_shrink = shrinks[torch.stack(errs).argmin().item()]
    group_max = _per_group_minmax(w, group_size)
    rng = best_shrink * group_max
    return w.clamp(-rng, rng)


@torch.no_grad()
def fold_scale_into_norm(norm_module, consumers, scale):
    """Fold s into the preceding norm: norm /= s (weight and bias),
    consumer weights *= diag(s). Mathematically neutral pre-quantization:
    (W*diag(s)) @ (norm(x)/s) == W @ norm(x)."""
    with torch.no_grad():
        norm_module.weight.div_(scale.to(norm_module.weight.dtype))
        if getattr(norm_module, "bias", None) is not None:
            norm_module.bias.div_(scale.to(norm_module.bias.dtype))
        for linear in consumers:
            linear.weight.mul_(scale.view(1, -1).to(linear.weight.dtype))


@torch.no_grad()
def group_quantize_layer(layer, bit, group_size, sym=True):
    """Final per-group quantization of one linear; writes the fake-quant
    weight in-place and returns a Quantizer holding the packed
    group_scale/group_zero in the GPTQ artifact layout ([out*groups, 1])."""
    w = layer.weight.data.clone().float()
    quantizer = Quantizer()
    quantizer.configure(bit, perchannel=True, sym=sym, mse=False)
    scales, zeros = [], []
    q = torch.zeros_like(w)
    for start in range(0, w.shape[1], group_size):
        block = w[:, start : start + group_size]
        quantizer.find_params(block, weight=True)
        q[:, start : start + group_size] = quantizer.quantize(block)
        scales.append(quantizer.scale)
        zeros.append(quantizer.zero)
    quantizer.group_scale = torch.cat(scales, dim=1).flatten().unsqueeze(1).cpu()
    quantizer.group_zero = torch.cat(zeros, dim=1).flatten().unsqueeze(1).cpu()
    layer.weight.data = q.reshape(layer.weight.shape).to(layer.weight.data.dtype)
    Logger.info(
        "awq quant done: %s" % type(layer).__name__,
    )
    return quantizer


def is_norm_module(module):
    """Duck-typed norm detection: gemma4/qwen3.5 ship custom RMSNorm classes
    that do not subclass nn.RMSNorm, so match by class name instead."""
    weight = getattr(module, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.dim() != 1:
        return False
    return "norm" in type(module).__name__.lower() or isinstance(module, nn.LayerNorm)


class AdjacencyCollector:
    """Hook-driven foldable-group discovery for one decoder layer.

    Keeps strong references to every norm output tensor during the forward,
    then matches Linear inputs by tensor identity: a norm output feeding
    (a subset of) the quantized linears is foldable. Identity matching is
    structural, so llama/qwen (input_layernorm -> q/k/v,
    post_attention_layernorm -> gate/up) and gemma4 (pre_ffn_layernorm ->
    gate/up) are all handled without per-model name tables; o_proj / down_proj
    (preceded by attention / activation) never match and stay clip-only.
    """

    def __init__(self):
        self.abs_sum = {}
        self.count = {}
        self.norm_outputs = []  # (tensor) strong refs, index == norm id
        self.norm_index = {}
        self.linear_inputs = {}  # name -> norm output tensor (or None)

    def norm_hook(self, name):
        def hook(module, args, output):
            idx = self.norm_index.setdefault(name, len(self.norm_outputs))
            if idx == len(self.norm_outputs):
                self.norm_outputs.append(output)
            else:
                # 每个 sample 前向产生新的输出张量, 槽位保持"最新"以供身份匹配
                self.norm_outputs[idx] = output

        return hook

    def linear_hook(self, name):
        def hook(module, args):
            raw = args[0]
            if len(raw.shape) == 3:
                inp = raw.reshape((-1, raw.shape[-1]))
            else:
                inp = raw
            self.abs_sum[name] = (
                self.abs_sum.get(name, 0) + inp.detach().abs().sum(dim=0).float()
            )
            self.count[name] = self.count.get(name, 0) + inp.shape[0]
            # 身份匹配用原始输入张量(reshape 会产生新张量)
            self.linear_inputs[name] = None
            for norm_out in self.norm_outputs:
                if raw is norm_out:
                    self.linear_inputs[name] = norm_out
                    break

        return hook

    def x_mean(self, name):
        if self.count.get(name, 0) == 0:
            return None
        return self.abs_sum[name] / self.count[name]

    def foldable_groups(self, quantized_names, norm_modules, linear_modules):
        """{norm_name: [consumer linear names]} where every tensor-identity
        consumer of the norm output is inside quantized_names and the norm
        width matches the consumers' in_features."""
        groups = {}
        for norm_name, idx in self.norm_index.items():
            consumers = [
                name
                for name, tensor in self.linear_inputs.items()
                if tensor is self.norm_outputs[idx]
            ]
            if not consumers or not set(consumers) <= set(quantized_names):
                continue
            norm_weight = getattr(norm_modules[norm_name], "weight", None)
            if not isinstance(norm_weight, torch.Tensor) or norm_weight.dim() != 1:
                continue
            if any(
                norm_weight.numel() != linear_modules[name].in_features
                for name in consumers
            ):
                continue
            groups[norm_name] = consumers
        return groups
