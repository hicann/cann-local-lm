# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""converter package."""


def is_ascend_a3(target_soc: str | None) -> bool:
    """Ascend A3 数据中心系列（Ascend910_93xx，如 Ascend910_9362/9381/9391）。"""
    return (target_soc or "").lower().startswith("ascend910_93")


def is_ascend_a5(target_soc: str | None) -> bool:
    """Ascend A5 数据中心系列（Ascend950* / Ascend910_95* 前缀，如 Ascend950DT_9575）。

    前缀大小写不敏感；纳入 ``ascend910_95`` 与 torchair is_arch35() 的设备名口径
    对齐，保证 rotary_mul 与 saver/swap/compile_main 走同一分支。
    """
    s = (target_soc or "").lower()
    return s.startswith("ascend950") or s.startswith("ascend910_95")


def is_ascend_edge(target_soc: str | None) -> bool:
    """Ascend350* 边缘系列（如 Ascend350_354f），前缀大小写不敏感。

    attention/epair 走边缘契约（静态 attention、非 preserve_optional_slots），
    dtype 与 KV cache 走 bf16，算子集比 kirinx90 全；4bit 量化同 A3/A5 走 W4A16
    （DAV_3510 无 int8×int4 QBMV4 kernel，不支持 W4A8），8bit 走 W8A8。
    gemma4 系已真机全链路验证（bf16 内置/外置、W8A8、W4A16）；当前 CANN 9.3.0
    350-ops 包未包含 ChunkGatedDeltaRule，qwen3.5 暂不可编译（已提 ops-transformer#9400）。
    """
    return (target_soc or "").lower().startswith("ascend350")


def is_ascend_datacenter(target_soc: str | None) -> bool:
    """Ascend 数据中心 SoC（A3/A5），共享同一套导出契约：

    - FIA 允许动态 kvlen（static_attention 关闭，Kirin 才走静态契约）；
    - epair 保留可选输入占位（preserve_optional_slots）；
    - KV cache 用 bf16；
    - 4bit 权重导出走 W4A16（weight-only 反量化），而非 Kirin 的 W4A8。

    A5 真机回归（Ascend950PR_9589，CANN 9.3.0）已确认全链路可用。权重外置与 A3 同走
    GE 自动机制（ge.externalWeight 触发，保存期搬到 <om>/weight）；A3/A5 不得显式设
    ge.externalWeightDir——会触发 GE 加载侧路径重复拼接（aclmdlLoadFromFile 500002）。
    """
    return is_ascend_a3(target_soc) or is_ascend_a5(target_soc)
