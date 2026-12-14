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

"""A5 (Ascend950*) GE converter patches.

``target_soc`` 命中 ``is_ascend_a5`` 时由 ``ge_converter.py`` 加载
（``A5_CONVERTER_PATCHES=1`` 可 force-on），last-write-wins 覆盖。

其中 ``register_l2norm_bf16_cast_patch`` 注册的实现与默认转换 ``ge_converter.convert_l2norm`` 相同
（l2norm 的 bf16 输入用 Cast(fp32) 包裹）：该行为已内置于默认转换并对全部 Ascend SoC 生效，
此入口为兼容既有调用方（A5 / Ascend350 补丁）保留。
"""

import torch


def register_l2norm_bf16_cast_patch() -> None:
    """l2norm bf16 -> Cast(fp32) + L2Normalize + Cast(bf16)（委托默认转换 ``convert_l2norm``）。"""
    from torchair import register_fx_node_ge_converter

    from cann_local_lm.converter.export.ge_converters import ge_converter

    @register_fx_node_ge_converter(torch.ops.cann_local_lm.l2norm.default)
    def _l2norm_bf16_cast(x, dim=-1, eps=1e-6, *, meta_outputs=None):
        del meta_outputs
        return ge_converter.convert_l2norm(x, dim, eps)


def register_a5_patches() -> None:
    register_l2norm_bf16_cast_patch()
