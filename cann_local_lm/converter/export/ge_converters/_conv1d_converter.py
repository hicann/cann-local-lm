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

"""aten.conv1d GE converter.

For depthwise conv1d (groups == out_channels == in_channels), decomposes into
pure elementwise ops (BroadcastTo+ConcatV2 pad, StridedSliceV2, Mul, Add) with
fp32 accumulation for bf16/fp16. This avoids a GE compile-time constant-folding
bug in FormatTransferFractalZ::TransFormat (NCHW -> FRACTAL_Z:G ignores groups)
on Ascend A3 while also avoiding NCHW<->NC1HWC0 TransData and 16x weight bloat.

For non-depthwise conv1d, falls back to Unsqueeze + Conv2D + Squeeze with
manually populated outputDesc shape/dtype.
"""

from typing import Any


def _convert_depthwise_conv1d_elem(
    x: Any,
    weight: Any,
    bias: Any,
    s: int,
    p: int,
    d: int,
    B: int,
    C: int,
    K: int,
    L_out: int,
) -> Any:
    """Depthwise conv1d [B, C, L_in] * [C, 1, K] -> [B, C, L_out] via elementwise ops."""
    from torchair._ge_concrete_graph import ge_apis as ge
    from torchair._ge_concrete_graph.ge_converter.converter_utils import DataType

    dt = x.desc.dtype
    upcast = dt in (DataType.DT_BF16, DataType.DT_FLOAT16)
    x_cur = ge.Cast(x, dst_type=int(DataType.DT_FLOAT)) if upcast else x
    w_cur = ge.Cast(weight, dst_type=int(DataType.DT_FLOAT)) if upcast else weight

    if p > 0:
        zero_val = (
            ge.Const(0.0, dtype=DataType.DT_FLOAT)
            if upcast
            else ge.Cast(ge.Const(0.0, dtype=DataType.DT_FLOAT), dst_type=int(dt))
        )
        pad_t = ge.BroadcastTo(zero_val, ge.Const([B, C, p], dtype=DataType.DT_INT64))
        x_pad = ge.ConcatV2(
            [pad_t, x_cur, pad_t],
            concat_dim=ge.Const(2, dtype=DataType.DT_INT64),
            N=3,
        )
    else:
        x_pad = x_cur

    w_3d = ge.Reshape(w_cur, ge.Const([1, C, K], dtype=DataType.DT_INT64))
    acc = None
    for k in range(K):
        w_k = ge.StridedSliceV2(
            w_3d,
            begin=ge.Const([k], dtype=DataType.DT_INT64),
            end=ge.Const([k + 1], dtype=DataType.DT_INT64),
            axes=ge.Const([2], dtype=DataType.DT_INT64),
            strides=ge.Const([1], dtype=DataType.DT_INT64),
        )
        start = k * d
        end = start + (L_out - 1) * s + 1
        x_k = ge.StridedSliceV2(
            x_pad,
            begin=ge.Const([start], dtype=DataType.DT_INT64),
            end=ge.Const([end], dtype=DataType.DT_INT64),
            axes=ge.Const([2], dtype=DataType.DT_INT64),
            strides=ge.Const([s], dtype=DataType.DT_INT64),
        )
        term = ge.Mul(x_k, w_k)
        acc = term if acc is None else ge.Add(acc, term)

    if bias is not None:
        b_cur = ge.Cast(bias, dst_type=int(DataType.DT_FLOAT)) if upcast else bias
        b_3d = ge.Reshape(b_cur, ge.Const([1, C, 1], dtype=DataType.DT_INT64))
        acc = ge.Add(acc, b_3d)

    return ge.Cast(acc, dst_type=int(dt)) if upcast else acc


def convert_conv1d(
    x: Any,
    weight: Any,
    bias: Any = None,
    stride: Any = (1,),
    padding: Any = (0,),
    dilation: Any = (1,),
    groups: int = 1,
    *,
    meta_outputs: Any = None,
) -> Any:
    """aten.conv1d GE converter (elementwise for depthwise, Unsqueeze+Conv2D+Squeeze otherwise)."""
    from torchair._ge_concrete_graph import ge_apis as ge
    from torchair._ge_concrete_graph.ge_converter.aten.convolution import (
        _npu_convolution,
    )

    s = stride[0] if isinstance(stride, (list, tuple)) and stride else 1
    p = padding[0] if isinstance(padding, (list, tuple)) and padding else 0
    d = dilation[0] if isinstance(dilation, (list, tuple)) and dilation else 1
    w_dims = list(weight.desc.shape.dim)  # [O, C_g, K]
    mo = meta_outputs[0] if isinstance(meta_outputs, (list, tuple)) else meta_outputs
    mo_size = list(getattr(mo, "size", []) or [])

    if (
        len(mo_size) == 3
        and len(w_dims) == 3
        and groups > 1
        and w_dims[1] == 1
        and groups == w_dims[0]
        and mo_size[1] == w_dims[0]
    ):
        return _convert_depthwise_conv1d_elem(
            x,
            weight,
            bias,
            s,
            p,
            d,
            int(mo_size[0]),
            int(mo_size[1]),
            int(w_dims[2]),
            int(mo_size[2]),
        )

    x4 = ge.Unsqueeze(x, axes=[2])  # [B,C,L] -> [B,C,1,L]
    w4 = ge.Unsqueeze(weight, axes=[2])  # [O,C,K] -> [O,C,1,K]
    x_dims = []
    if len(mo_size) == 3 and len(w_dims) == 3:
        B, C, L_out = mo_size[0], mo_size[1], mo_size[2]
        K = w_dims[2]
        L_in = (L_out - 1) * s + K - 2 * p
        x_dims = [B, C, L_in]
    if len(x_dims) == 3:
        del x4.desc.shape.dim[:]
        x4.desc.shape.dim.extend([x_dims[0], x_dims[1], 1, x_dims[2]])
        x4.desc.dtype = x.desc.dtype
        x4.desc.layout = "NCHW"
    if len(w_dims) == 3:
        del w4.desc.shape.dim[:]
        w4.desc.shape.dim.extend([w_dims[0], w_dims[1], 1, w_dims[2]])
        w4.desc.dtype = weight.desc.dtype
        w4.desc.layout = "NCHW"
    out4 = _npu_convolution(x4, w4, bias, [1, s], [0, p], [1, d], groups, meta_outputs)
    if len(mo_size) == 3 and len(w_dims) == 3:
        del out4.desc.shape.dim[:]
        out4.desc.shape.dim.extend([mo_size[0], w_dims[0], 1, mo_size[2]])
        out4.desc.dtype = x.desc.dtype
        out4.desc.layout = "NCHW"
    return ge.Squeeze(out4, axis=[2])
