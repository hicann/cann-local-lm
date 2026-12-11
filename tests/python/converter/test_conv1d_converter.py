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

"""_conv1d_converter 单测 — depthwise 纯 elementwise 拆解与非 depthwise Conv2D 回退."""

import sys
import types

import pytest

from cann_local_lm.converter.export.ge_converters._conv1d_converter import (
    convert_conv1d,
)


class _Shape:
    def __init__(self, dims):
        self.dim = list(dims)


class _Desc:
    def __init__(self, dims=(), dtype=0, layout="ND"):
        self.shape = _Shape(dims)
        self.dtype = dtype
        self.layout = layout


class _FakeTensor:
    def __init__(self, name, dims=(), dtype=0, layout="ND"):
        self.name = name
        self.desc = _Desc(dims, dtype, layout)


class _MetaOut:
    def __init__(self, size):
        self.size = list(size)


class _FakeDataType:
    DT_FLOAT = 0
    DT_FLOAT16 = 1
    DT_INT64 = 9
    DT_BF16 = 27


@pytest.fixture()
def fake_torchair(monkeypatch):
    calls = []

    def _rec(op, **kwargs):
        calls.append((op, kwargs))
        return _FakeTensor(f"{op}_{len(calls)}")

    ge = types.ModuleType("torchair._ge_concrete_graph.ge_apis")
    ge.Const = lambda val, dtype=None: _rec("Const", val=val, dtype=dtype)
    ge.Cast = lambda x, dst_type=None: _rec("Cast", x=x, dst_type=dst_type)
    ge.BroadcastTo = lambda x, shape: _rec("BroadcastTo", x=x, shape=shape)
    ge.ConcatV2 = lambda xs, concat_dim=None, N=None: _rec("ConcatV2", n=len(xs), N=N)
    ge.Reshape = lambda x, shape: _rec("Reshape", x=x, shape=shape)
    ge.StridedSliceV2 = lambda x, begin=None, end=None, axes=None, strides=None: _rec(
        "StridedSliceV2", x=x, begin=begin, end=end, axes=axes, strides=strides
    )
    ge.Mul = lambda a, b: _rec("Mul", a=a, b=b)
    ge.Add = lambda a, b: _rec("Add", a=a, b=b)
    ge.Unsqueeze = lambda x, axes=None: _rec("Unsqueeze", x=x, axes=axes)
    ge.Squeeze = lambda x, axis=None: _rec("Squeeze", x=x, axis=axis)

    conv_mod = types.ModuleType(
        "torchair._ge_concrete_graph.ge_converter.aten.convolution"
    )
    conv_mod._npu_convolution = (
        lambda x, w, bias, stride, padding, dilation, groups, mo: _rec(
            "_npu_convolution",
            x=x,
            w=w,
            bias=bias,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
        )
    )

    cu = types.ModuleType("torchair._ge_concrete_graph.ge_converter.converter_utils")
    cu.DataType = _FakeDataType

    ta = types.ModuleType("torchair")
    gcg = types.ModuleType("torchair._ge_concrete_graph")
    gc = types.ModuleType("torchair._ge_concrete_graph.ge_converter")
    aten = types.ModuleType("torchair._ge_concrete_graph.ge_converter.aten")
    gcg.ge_apis = ge
    gcg.ge_converter = gc
    gc.aten = aten
    gc.converter_utils = cu
    aten.convolution = conv_mod
    ta._ge_concrete_graph = gcg

    for name, mod in {
        "torchair": ta,
        "torchair._ge_concrete_graph": gcg,
        "torchair._ge_concrete_graph.ge_apis": ge,
        "torchair._ge_concrete_graph.ge_converter": gc,
        "torchair._ge_concrete_graph.ge_converter.aten": aten,
        "torchair._ge_concrete_graph.ge_converter.aten.convolution": conv_mod,
        "torchair._ge_concrete_graph.ge_converter.converter_utils": cu,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    return calls


def test_depthwise_bf16_prefill_uses_elementwise_fp32_accum(fake_torchair):
    x = _FakeTensor("x", dims=(1, 6144, 68), dtype=_FakeDataType.DT_BF16)
    w = _FakeTensor("w", dims=(6144, 1, 4), dtype=_FakeDataType.DT_BF16)
    out = convert_conv1d(
        x,
        w,
        bias=None,
        stride=(1,),
        padding=(3,),
        dilation=(1,),
        groups=6144,
        meta_outputs=_MetaOut([1, 6144, 71]),
    )
    ops = [name for name, _ in fake_torchair]
    assert "_npu_convolution" not in ops
    assert "BroadcastTo" in ops
    assert "ConcatV2" in ops
    assert ops.count("Mul") == 4
    assert ops.count("Add") == 3
    # x/w cast to fp32 + output cast back to bf16
    casts = [kw["dst_type"] for name, kw in fake_torchair if name == "Cast"]
    assert casts == [
        _FakeDataType.DT_FLOAT,
        _FakeDataType.DT_FLOAT,
        _FakeDataType.DT_BF16,
    ]
    assert out.name.startswith("Cast_")


def test_depthwise_bf16_decode_skips_padding(fake_torchair):
    x = _FakeTensor("x", dims=(1, 6144, 4), dtype=_FakeDataType.DT_BF16)
    w = _FakeTensor("w", dims=(6144, 1, 4), dtype=_FakeDataType.DT_BF16)
    convert_conv1d(
        x,
        w,
        bias=None,
        stride=(1,),
        padding=(0,),
        dilation=(1,),
        groups=6144,
        meta_outputs=_MetaOut([1, 6144, 1]),
    )
    ops = [name for name, _ in fake_torchair]
    assert "_npu_convolution" not in ops
    assert "BroadcastTo" not in ops
    assert "ConcatV2" not in ops
    assert ops.count("Mul") == 4
    assert ops.count("Add") == 3


def test_depthwise_fp32_with_bias_no_cast(fake_torchair):
    x = _FakeTensor("x", dims=(1, 8, 10), dtype=_FakeDataType.DT_FLOAT)
    w = _FakeTensor("w", dims=(8, 1, 3), dtype=_FakeDataType.DT_FLOAT)
    b = _FakeTensor("b", dims=(8,), dtype=_FakeDataType.DT_FLOAT)
    out = convert_conv1d(
        x,
        w,
        bias=b,
        stride=(2,),
        padding=(0,),
        dilation=(2,),
        groups=8,
        meta_outputs=_MetaOut([1, 8, 3]),
    )
    ops = [name for name, _ in fake_torchair]
    assert "Cast" not in ops
    assert "_npu_convolution" not in ops
    assert ops.count("Mul") == 3
    # 2 conv-tap adds + 1 bias add
    assert ops.count("Add") == 3
    assert out.name.startswith("Add_")


def test_non_depthwise_falls_back_to_conv2d(fake_torchair):
    x = _FakeTensor("x", dims=(1, 16, 10), dtype=_FakeDataType.DT_BF16)
    w = _FakeTensor("w", dims=(32, 16, 3), dtype=_FakeDataType.DT_BF16)
    out = convert_conv1d(
        x,
        w,
        bias=None,
        stride=(1,),
        padding=(1,),
        dilation=(1,),
        groups=1,
        meta_outputs=_MetaOut([1, 32, 10]),
    )
    ops = [name for name, _ in fake_torchair]
    assert "_npu_convolution" in ops
    assert ops.count("Unsqueeze") == 2
    assert ops[-1] == "Squeeze"
    assert out.name.startswith("Squeeze_")
