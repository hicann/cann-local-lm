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

"""l2norm 默认转换 (convert_l2norm) 单测: bf16 输入用 Cast(fp32) 包裹, fp16 / fp32 原样透传.

各 Ascend SoC 的 L2Normalize 均无 bf16 kernel, 较新的 CANN 构建会在算子校验阶段拒绝 bf16 输入,
因此该行为与目标 SoC 无关 (A2 / A3 / A5 / Ascend350 一致). CPU UT 环境无 torchair: 向 sys.modules
注入 fake 模块, 记录生成的 GE 节点.
"""

import enum
import sys
import types

import pytest

from cann_local_lm.converter.export.ge_converters import ge_converter


class _DataType(enum.IntEnum):
    DT_FLOAT16 = 1
    DT_FLOAT = 0
    DT_BF16 = 27


class _Tensor:
    def __init__(self, dtype):
        self.dtype = dtype


class _Node:
    def __init__(self, op, *args, **attrs):
        self.op = op
        self.args = args
        self.attrs = attrs


@pytest.fixture()
def fake_torchair(monkeypatch):
    ge = types.ModuleType("torchair._ge_concrete_graph.ge_apis")
    ge.Cast = lambda x, dst_type: _Node("Cast", x, dst_type=dst_type)
    ge.L2Normalize = lambda x, axis, eps: _Node("L2Normalize", x, axis=axis, eps=eps)
    cu = types.ModuleType("torchair._ge_concrete_graph.ge_converter.converter_utils")
    cu.DataType = _DataType
    # "from <包> import <子模块>" 要求父模块上带有同名属性
    gcg = types.ModuleType("torchair._ge_concrete_graph")
    gcg.ge_apis = ge
    gconv = types.ModuleType("torchair._ge_concrete_graph.ge_converter")
    gconv.converter_utils = cu
    for name, mod in [
        ("torchair._ge_concrete_graph", gcg),
        ("torchair._ge_concrete_graph.ge_apis", ge),
        ("torchair._ge_concrete_graph.ge_converter", gconv),
        ("torchair._ge_concrete_graph.ge_converter.converter_utils", cu),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)


def test_bf16_input_is_wrapped_with_fp32_casts(fake_torchair):
    out = ge_converter.convert_l2norm(_Tensor(_DataType.DT_BF16), dim=-1, eps=1e-6)

    # Cast(BF16 -> FP32) -> L2Normalize(FP32) -> Cast(FP32 -> BF16)
    assert out.op == "Cast"
    assert out.attrs["dst_type"] == int(_DataType.DT_BF16)
    l2 = out.args[0]
    assert l2.op == "L2Normalize"
    assert l2.attrs == {"axis": [-1], "eps": 1e-6}
    assert l2.args[0].op == "Cast"
    assert l2.args[0].attrs["dst_type"] == int(_DataType.DT_FLOAT)


@pytest.mark.parametrize("dtype", [_DataType.DT_FLOAT, _DataType.DT_FLOAT16])
def test_non_bf16_input_passes_through(fake_torchair, dtype):
    x = _Tensor(dtype)

    out = ge_converter.convert_l2norm(x, dim=1, eps=1e-5)

    assert out.op == "L2Normalize"
    assert out.args[0] is x
    assert out.attrs == {"axis": [1], "eps": 1e-5}


def test_a5_patch_entry_registers_default_conversion(fake_torchair, monkeypatch):
    """A5 / Ascend350 的兼容入口仍可用, 且注册的就是默认转换 (行为与 SoC 无关)。"""
    import torch

    from cann_local_lm.converter.export.ge_converters import _a5_converter_patches

    registered = {}
    monkeypatch.setitem(sys.modules, "torchair", types.ModuleType("torchair"))
    monkeypatch.setattr(
        sys.modules["torchair"],
        "register_fx_node_ge_converter",
        lambda op: lambda fn: registered.setdefault(op, fn),
        raising=False,
    )

    _a5_converter_patches.register_l2norm_bf16_cast_patch()

    convert = registered[torch.ops.cann_local_lm.l2norm.default]
    out = convert(_Tensor(_DataType.DT_BF16), dim=-1, eps=1e-6, meta_outputs=None)

    assert out.op == "Cast"
    assert out.args[0].op == "L2Normalize"
