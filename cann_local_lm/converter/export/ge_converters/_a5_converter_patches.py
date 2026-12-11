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
（``A5_CONVERTER_PATCHES=1`` 可 force-on），last-write-wins 覆盖：
950 的 L2Normalize 无 bf16 kernel，用 Cast(fp32) 包裹计算后转回。
"""

from typing import Any

import torch


def register_l2norm_bf16_cast_patch() -> None:
    """l2norm bf16 -> Cast(fp32) + L2Normalize + Cast(bf16)。

    950/350 的 L2Normalize 均只声明 fp16/fp32 kernel；A5 与 A350 补丁共用。
    """
    from torchair import register_fx_node_ge_converter
    from torchair._ge_concrete_graph import ge_apis as ge
    from torchair._ge_concrete_graph.ge_converter.converter_utils import DataType

    @register_fx_node_ge_converter(torch.ops.cann_local_lm.l2norm.default)
    def _l2norm_bf16_cast(
        x: Any, dim: int = -1, eps: float = 1e-6, *, meta_outputs: Any = None
    ) -> Any:
        del meta_outputs
        if x.dtype != DataType.DT_BF16:
            return ge.L2Normalize(x, axis=[dim], eps=float(eps))
        x_fp32 = ge.Cast(x, dst_type=int(DataType.DT_FLOAT))
        out = ge.L2Normalize(x_fp32, axis=[dim], eps=float(eps))
        return ge.Cast(out, dst_type=int(DataType.DT_BF16))


def register_a5_patches() -> None:
    register_l2norm_bf16_cast_patch()
