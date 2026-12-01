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

"""Quantized linear layers for torch.export."""

import torch
from torch import nn

from cann_local_lm.models.fused_ops import ops as _fused_ops  # noqa: F401  (registers npu_quant_matmul + npu_dynamic_quant)

_OUT_DTYPE_CODE = {torch.float16: 5, torch.bfloat16: 15, torch.float32: 6}

# Split wide vocabulary projections at an int4 packing boundary (8 channels).
_MAX_OUTPUT_CHANNELS = 65535
_OUTPUT_CHUNK_SIZE = 32768


class QuantLinear(nn.Module):
    """Export W4A8, W4A16 or W8A8 linear layers.

    W4A8 uses packed int8 [N, K/2]. A3 W4A16 uses packed int32 [K, N/8]
    and grouped scales. W8A8 uses int8 [K, N] and one fp32 scale per channel.
    """

    def __init__(
        self,
        weight_q: torch.Tensor,
        weight_scale: torch.Tensor,
        group_size: int,
        bias: torch.Tensor | None = None,
        act_quant: bool = True,
        scheme: str = "w4a8",
    ):
        super().__init__()
        if scheme not in ("w4a8", "w4a16", "w8a8"):
            raise ValueError(
                f"unknown scheme {scheme!r}; expected 'w4a8', 'w4a16' or 'w8a8'"
            )
        if not act_quant and scheme == "w4a8":
            raise NotImplementedError(
                "W4A8 requires activation quantization; pass scheme='w4a16' for a "
                "weight-only layer."
            )
        self.group_size = group_size
        self.act_quant = act_quant
        self.scheme = scheme
        n_total = weight_q.shape[-1]
        chunk_n = n_total
        self.n_chunks = 1
        if scheme in ("w4a16", "w8a8"):
            packed = scheme == "w4a16"
            if packed:
                if weight_q.shape[-1] * 8 != weight_scale.shape[-1]:
                    raise ValueError(
                        "W4A16 weight_q must be [k, n//8] and weight_scale [k//g, n]: "
                        f"got {tuple(weight_q.shape)} and {tuple(weight_scale.shape)}"
                    )
                n_total = weight_q.shape[-1] * 8
            self.n_chunks = (
                1
                if n_total <= _MAX_OUTPUT_CHANNELS
                else -(-n_total // _OUTPUT_CHUNK_SIZE)
            )
            align = 8 if packed else 1
            chunk_n = -(-n_total // (align * self.n_chunks)) * align
            q_prefix, s_prefix = (
                ("weight_q4", "weight_antiquant_scale")
                if packed
                else ("weight_q8", "weight_channel_scale")
            )
            for index in range(self.n_chunks):
                lo, hi = index * chunk_n, min((index + 1) * chunk_n, n_total)
                self.register_buffer(
                    f"{q_prefix}_{index}",
                    weight_q[:, lo // align : hi // align].contiguous(),
                )
                self.register_buffer(
                    f"{s_prefix}_{index}", weight_scale[..., lo:hi].contiguous()
                )
            if self.n_chunks > 1:
                print(
                    f"  [QuantLinear] n={n_total} exceeds {_MAX_OUTPUT_CHANNELS}; split into "
                    f"{self.n_chunks} chunks of {chunk_n}"
                )
        else:
            self.register_buffer(
                "weight_q", weight_q
            )  # int8 nibble [n,k//2] for Ascend910 and KirinX90 W4A8
            self.register_buffer(
                "weight_scale", weight_scale.to(torch.float32)
            )  # [k//g, n] serialized as int64 bit-pattern, see quant_design.md
        if bias is not None:
            self.register_buffer("bias", bias.to(weight_scale.dtype))
        else:
            self.bias = None
        self._chunk_edges = [
            (index * chunk_n, min((index + 1) * chunk_n, n_total))
            for index in range(self.n_chunks)
        ]

    def _chunk_bias(self, index: int) -> torch.Tensor | None:
        """Slice the bias for a column chunk; a full-width bias would fail shape inference."""
        if self.bias is None:
            return None
        lo, hi = self._chunk_edges[index]
        return self.bias[lo:hi]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scheme in ("w4a16", "w8a8"):
            lead = x.shape[:-1]
            x2d = x.reshape(-1, x.shape[-1])
            w8a8 = self.scheme == "w8a8"
            if w8a8:
                x2d, x_scale = torch.ops.cann_local_lm.dynamic_quant(x2d)
            chunks = []
            for index in range(self.n_chunks):
                if w8a8:
                    chunks.append(
                        torch.ops.cann_local_lm.quant_matmul(
                            x2d,
                            getattr(self, f"weight_q8_{index}"),
                            getattr(self, f"weight_channel_scale_{index}"),
                            pertoken_scale=x_scale,
                            bias=self._chunk_bias(index),
                            output_dtype=_OUT_DTYPE_CODE.get(x.dtype, 5),
                            transpose_x1=False,
                            transpose_x2=False,
                        )
                    )
                else:
                    chunks.append(
                        torch.ops.cann_local_lm.weight_quant_matmul(
                            x2d,
                            getattr(self, f"weight_q4_{index}"),
                            getattr(self, f"weight_antiquant_scale_{index}"),
                            bias=self._chunk_bias(index),
                            antiquant_group_size=self.group_size,
                            output_dtype=_OUT_DTYPE_CODE.get(x.dtype, 15),
                            transpose_weight=False,
                        )
                    )
            out = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=-1)
            return out.reshape(*lead, out.shape[-1])
        x_q, x_scale = torch.ops.cann_local_lm.dynamic_quant(
            x
        )  # int8 [..., m, k] + per-token fp32 [..., m]
        out = torch.ops.cann_local_lm.quant_matmul(
            x_q,
            self.weight_q,
            self.weight_scale,
            pertoken_scale=x_scale,  # per-token act scale from npu_dynamic_quant
            bias=self.bias,  # None when source Linear has no bias; GE converter injects dummy zeros[N]
            group_sizes=[
                1,
                1,
                self.group_size,
            ],  # V4 3-element [m,n,k]; K-group at index [2]
            output_dtype=_OUT_DTYPE_CODE.get(x.dtype, 5),
            transpose_x1=False,
            transpose_x2=False,  # x2 is [n, k//2]; meta takes N=x2.size(-2)
        )
        return out
