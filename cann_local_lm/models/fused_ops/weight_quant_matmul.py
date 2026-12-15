# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# Copyright 2026 The xLLM Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""W4A16 matmul with signed int4 weights packed along the output dimension."""

import torch

from ._library import NPU_LIB, safe_define, _HAS_TORCH_NPU, register_cpu_impl

if NPU_LIB is not None:
    safe_define(
        "weight_quant_matmul("
        "Tensor x, Tensor weight, Tensor antiquant_scale, *, "
        "Tensor? antiquant_offset=None, Tensor? bias=None, "
        "int? output_dtype=None, int? antiquant_group_size=0, "
        "bool transpose_weight=False, int? weight_dtype=None) -> (Tensor y)"
    )

_SCALAR_TYPE_TO_TORCH_DTYPE = {
    0: torch.uint8,
    1: torch.int8,
    3: torch.int32,
    4: torch.int64,
    5: torch.float16,
    6: torch.float32,
    7: torch.float64,
    15: torch.bfloat16,
}


def _unpack_int32_last(w: torch.Tensor) -> torch.Tensor:
    """int32 [..., z//8] -> int8 [..., z] (8 signed int4 per int32, low nibble first)."""
    lanes = [(w >> (4 * i)) & 0xF for i in range(8)]
    out = torch.stack(lanes, dim=-1)  # [..., z//8, 8]
    out = out.where(out < 8, out - 16)  # two's-complement sign extension
    return out.reshape(*w.shape[:-1], w.shape[-1] * 8).to(torch.int8)


if not _HAS_TORCH_NPU:

    @torch.library.register_fake("cann_local_lm::weight_quant_matmul")
    def _weight_quant_matmul_meta(
        x: torch.Tensor,
        weight: torch.Tensor,
        antiquant_scale: torch.Tensor,
        *,
        antiquant_offset: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        output_dtype: int | None = None,
        antiquant_group_size: int = 0,
        transpose_weight: bool = False,
        weight_dtype: int | None = None,
    ) -> torch.Tensor:
        del antiquant_scale, antiquant_offset, bias, antiquant_group_size, weight_dtype
        out_dtype = _SCALAR_TYPE_TO_TORCH_DTYPE.get(output_dtype, x.dtype)
        m = x.size(-2)
        # weight [k, n//8] int32 (packed along N) when transpose_weight is False;
        # weight [n, k//8] int32 when True.
        if weight.dtype in (torch.int32, torch.float32):
            n = weight.size(-1) * 8 if not transpose_weight else weight.size(-2)
        else:
            n = weight.size(-1) if not transpose_weight else weight.size(-2)
        batch = list(torch.broadcast_shapes(x.shape[:-2], weight.shape[:-2]))
        return x.new_empty(batch + [m, n], dtype=out_dtype)

    @register_cpu_impl("cann_local_lm::weight_quant_matmul")
    def _weight_quant_matmul_cpu(
        x: torch.Tensor,
        weight: torch.Tensor,
        antiquant_scale: torch.Tensor,
        *,
        antiquant_offset: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        output_dtype: int | None = None,
        antiquant_group_size: int = 0,
        transpose_weight: bool = False,
        weight_dtype: int | None = None,
    ) -> torch.Tensor:
        """Apply (weight + offset) * scale before the reference matmul."""
        del weight_dtype
        out_dt = _SCALAR_TYPE_TO_TORCH_DTYPE.get(output_dtype, x.dtype)
        w = (
            _unpack_int32_last(weight)
            if weight.dtype == torch.int32
            else weight.to(torch.float32)
        )
        if transpose_weight:
            w = w.transpose(-1, -2)  # [n, k] -> [k, n]
        w = w.to(torch.float32)
        sc = antiquant_scale.to(torch.float32)
        off = antiquant_offset.float() if antiquant_offset is not None else None
        if sc.dim() >= 2:
            try:
                explicit_group = int(antiquant_group_size)
            except (TypeError, ValueError):
                explicit_group = 0
            group = (
                explicit_group
                if explicit_group > 0
                else max(w.size(-2) // sc.size(-2), 1)
            )
            sc = sc.repeat_interleave(group, dim=-2)  # [k//g, n] -> [k, n]
            if off is not None:
                off = off.repeat_interleave(group, dim=-2)
        if off is not None:
            w = w + off
        w = w * sc
        out = x.to(torch.float32) @ w
        if bias is not None:
            out = out + bias.to(torch.float32)
        return out.to(out_dt)
