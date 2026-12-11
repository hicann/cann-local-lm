# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""_rotary_mul_converter._target_is_arch35 单测 — 按导出目标 SoC 判定 RPE 分支.

CPU UT 环境无 torch_delegate/torchair: 向 sys.modules 注入 fake 模块, 覆盖
lite export (LiteConfig.target_soc 判定) 与 full 模式 (回退运行时探测) 两条分支。
"""

import sys
import types

import pytest

from cann_local_lm.converter.export.ge_converters import (
    _rotary_mul_converter as rmc,
)


class _Cfg:
    def __init__(self, soc):
        self.target_soc = soc


@pytest.fixture()
def fake_contexts(monkeypatch):
    state = {"cfg": None, "runtime": False}

    td = types.ModuleType("torch_delegate")
    lc = types.ModuleType("torch_delegate.lite_context")
    lc.active_config = lambda: state["cfg"]
    td.lite_context = lc
    monkeypatch.setitem(sys.modules, "torch_delegate", td)
    monkeypatch.setitem(sys.modules, "torch_delegate.lite_context", lc)

    ta = types.ModuleType("torchair")
    tu = types.ModuleType("torchair._utils")
    tcp = types.ModuleType("torchair._utils.check_platform")
    tcp.is_arch35 = lambda: state["runtime"]
    ta._utils = tu
    tu.check_platform = tcp
    monkeypatch.setitem(sys.modules, "torchair", ta)
    monkeypatch.setitem(sys.modules, "torchair._utils", tu)
    monkeypatch.setitem(sys.modules, "torchair._utils.check_platform", tcp)
    return state


@pytest.mark.parametrize(
    "soc, expect",
    [
        ("Ascend950DT_9575", True),  # A5
        ("ascend950pr_9589", True),  # 大小写不敏感
        ("Ascend910_9562", True),  # torchair is_arch35 设备名口径
        ("Ascend350_354f", True),  # 边缘: 无 plain RotaryMul kernel
        ("Ascend910_9362", False),  # A3: 有 plain RotaryMul
        ("Ascend910B", False),  # A2
        ("KirinX90", False),  # Kirin 由 kirin patches 覆盖 rotary_mul
        ("kirinx90", False),
    ],
)
def test_target_is_arch35_by_target_soc(fake_contexts, soc, expect):
    fake_contexts["cfg"] = _Cfg(soc)
    assert rmc._target_is_arch35() is expect


def test_target_is_arch35_falls_back_to_runtime_probe(fake_contexts):
    fake_contexts["cfg"] = None  # full 模式: 无 LiteConfig
    fake_contexts["runtime"] = True
    assert rmc._target_is_arch35() is True
    fake_contexts["runtime"] = False
    assert rmc._target_is_arch35() is False


def test_target_is_arch35_empty_soc_falls_back(fake_contexts):
    fake_contexts["cfg"] = _Cfg("")  # LiteConfig 在但 target_soc 为空
    fake_contexts["runtime"] = True
    assert rmc._target_is_arch35() is True
