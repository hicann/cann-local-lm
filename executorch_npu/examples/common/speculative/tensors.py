# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Committed target state and tentative snapshots for linear block verification."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn


@dataclass(frozen=True)
class StateSpec:
    name: str
    shape: tuple[int, ...]
    axis: int
    append: bool
    dtype: str = "bfloat16"

    def scratch_shape(self, budget: int) -> tuple[int, ...]:
        shape = list(self.shape)
        shape[self.axis] = budget
        return tuple(shape)


class Scratch(nn.Module):
    """Registered outputs hold one tentative state slice per verified token."""

    def __init__(self, specs, width, parameter):
        super().__init__()
        for spec in specs:
            self.register_buffer(
                spec.name, parameter.new_zeros(spec.scratch_shape(width))
            )

    def store(self, spec, value):
        destination = getattr(self, spec.name)
        # verify_single shares the same named scratch buffers as the W-row graph.
        padding = destination.shape[spec.axis] - value.shape[spec.axis]
        if padding:
            shape = list(value.shape)
            shape[spec.axis] = padding
            value = torch.cat((value, value.new_zeros(shape)), dim=spec.axis)
        destination.copy_(value)


class VerificationCache:
    """Build a read-only KV view of the committed prefix and current block."""

    def __init__(self, specs, states, slots, positions, valid_rows):
        target = (s.name for s in specs if not s.name.startswith("dflash_"))
        self.states = dict(zip(target, states, strict=True))
        self.updates = {}
        self.positions = positions
        self.start = slots[:1]
        self.occupied = self.start + valid_rows
        self.layers = {
            int(spec.name.split("_")[1]): SimpleNamespace(
                cumulative_length=self.occupied
            )
            for spec in specs
            if spec.name.startswith("kv_")
        }

    def get_seq_length(self, layer_idx=0):
        return self.start

    def update(self, keys, values, layer_idx, *args, **kwargs):
        result = []
        for suffix, new in (("k", keys), ("v", values)):
            name = f"kv_{layer_idx}_{suffix}"
            self.updates[name] = new
            old = self.states[name]
            capacity = old.shape[2]
            columns = torch.arange(capacity, device=new.device)
            indices = torch.where(
                (columns >= self.start) & (columns < self.occupied),
                capacity + columns - self.start,
                columns,
            )
            result.append(torch.cat((old, new), dim=2).index_select(2, indices))
        return tuple(result)

    def verify_attention(self, module, tensors, mask, kernel):
        # Each row uses a single-query FIAS call layout, preserving the ordinary
        # decoder's KV order and per-position sequence length during verification.
        query, keys, values = tensors
        width = self.positions.shape[0]
        output, _ = kernel(
            module,
            query.transpose(0, 2).contiguous(),
            keys.expand(width, -1, -1, -1).contiguous(),
            values.expand(width, -1, -1, -1).contiguous(),
            mask.transpose(0, 2).contiguous(),
            self.positions + 1,
            dflash=True,
        )
        return output.transpose(0, 1).contiguous(), None


def kv_specs(model, capacity):
    specs = []
    for index, layer in enumerate(model.layers):
        attention = getattr(layer, "self_attn", None)
        if attention is None or getattr(attention, "is_kv_shared_layer", False):
            continue
        heads = attention.config.num_attention_heads // attention.num_key_value_groups
        shape = (1, heads, capacity, attention.head_dim)
        specs.extend(
            StateSpec(f"kv_{index}_{kind}", shape, 2, True) for kind in ("k", "v")
        )
    return specs


def target_specs(model, capacity):
    specs = kv_specs(model, capacity)
    for index, layer in enumerate(model.layers):
        attention = getattr(layer, "linear_attn", None)
        if attention is None:
            continue
        specs.append(
            StateSpec(
                f"conv_{index}",
                (1, attention.conv_dim, attention.conv_kernel_size),
                0,
                False,
            )
        )
        specs.append(
            StateSpec(
                f"recurrent_{index}",
                (1, attention.num_v_heads, attention.head_v_dim, attention.head_k_dim),
                0,
                False,
            )
        )
    return specs
