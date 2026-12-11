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

"""cann_local_lm::rotary_mul GE converter -> ge.RotaryMul / ge.RotaryPositionEmbedding.

Mirrors torchair custom/npu_rotary_mul.py: arch35 (davinci 3.5) -> ge.RotaryPositionEmbedding
(mode), else -> ge.RotaryMul. cann_local_lm::rotary_mul migrated from cann_local_lm::rotary_mul (avoid
torch_npu duplicate-registration); CPU impl only supports rotary_mode='half'.

arch35 is decided by LiteConfig.target_soc: the runtime-device probe (torchair
is_arch35) is unavailable in the CPU export venv, and Ascend950* has no plain
RotaryMul kernel.
"""

from typing import Any


def _target_is_arch35() -> bool:
    """目标 SoC 是否走 RotaryPositionEmbedding（A5 族与 ascend350 均无 plain
    RotaryMul kernel，复用 is_ascend_a5/is_ascend_edge 谓词保持全链路口径一致）；
    full 模式（无 LiteConfig）回退 torchair 运行时探测。"""
    from torch_delegate.lite_context import active_config

    cfg = active_config()
    soc = (cfg.target_soc if cfg is not None else "") or ""
    if soc:
        from cann_local_lm.converter import is_ascend_a5, is_ascend_edge

        return is_ascend_a5(soc) or is_ascend_edge(soc)
    from torchair._utils.check_platform import is_arch35

    return is_arch35()


def convert_rotary_mul(
    self: Any,
    r1: Any,
    r2: Any,
    rotary_mode: str = "half",
    *,
    meta_outputs: Any = None,
) -> Any:
    """cann_local_lm::rotary_mul(Tensor self, Tensor r1, Tensor r2, str rotary_mode) -> Tensor out."""
    del meta_outputs
    from torchair._ge_concrete_graph import ge_apis as ge

    if _target_is_arch35():
        modes = {"half": 0, "interleave": 1, "quarter": 2, "interleave-half": 3}
        if rotary_mode not in modes:
            raise NotImplementedError(
                "rotary_mode only support half/interleave/quarter/interleave-half now!"
            )
        return ge.RotaryPositionEmbedding(self, r1, r2, mode=modes[rotary_mode])
    return ge.RotaryMul(self, r1, r2)
