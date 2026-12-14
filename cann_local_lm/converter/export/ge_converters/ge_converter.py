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

"""Register cann_local_lm GE converters (torch.export -> epair IR)."""

import os
from typing import Any

import torch

from cann_local_lm.models.fused_ops import (
    ops as _backend_ops,
)  # Registers cann_local_lm ops.


def convert_l2norm(x: Any, dim: int = -1, eps: float = 1e-6) -> Any:
    """l2norm -> L2Normalize; bf16 输入用 Cast(fp32) 包裹后再转回。

    Ascend 各 SoC (A2 / A3 / A5 / Ascend350) 的 L2Normalize 均只有 fp16 / fp32 kernel。旧版 CANN 的 GE
    会在编译期自动插入 BF16<->FP32 的 Cast; 较新的 CANN 构建改为在算子校验阶段直接拒绝 bf16 输入
    (VerifyL2Normalize: x must be FLOAT16 or FLOAT32), 导致 OM 编译失败。因此在导出期统一包裹;
    fp16 (Kirin) / fp32 输入原样透传。
    """
    from torchair._ge_concrete_graph import ge_apis as ge
    from torchair._ge_concrete_graph.ge_converter.converter_utils import DataType

    if x.dtype != DataType.DT_BF16:
        return ge.L2Normalize(x, axis=[dim], eps=float(eps))
    x_fp32 = ge.Cast(x, dst_type=int(DataType.DT_FLOAT))
    out = ge.L2Normalize(x_fp32, axis=[dim], eps=float(eps))
    return ge.Cast(out, dst_type=int(DataType.DT_BF16))


def register_ge_converters() -> None:
    # lite export 模式: 确保 torchair 从 vendored path 加载 (fake C extension 已安装后).
    # full 模式: active_config() 为 None, prepare_lite_torchair 直接 return, 无副作用.
    from torch_delegate.lite_context import prepare_lite_torchair

    prepare_lite_torchair()

    # Monkey-patch is_cann_compat: the stub GE rejects ops not in its registered set (DynamicQuant,
    # Bitcast). Bypassing lets torchair's own converters emit full IR on the CPU/stubs env (else
    # "OperatorFactory find optype DynamicQuant failed" -> export fails).
    import torchair._ge_concrete_graph.compat_ir as _compat_ir
    from torchair import register_fx_node_ge_converter
    from torchair._ge_concrete_graph import ge_apis as ge

    # Import torchair custom/ first (registers torchair's npu converters); cann_local_lm converters below override them.
    from torchair._ge_concrete_graph.ge_converter import custom
    from torchair.ge import custom_op

    _compat_ir.is_cann_compat = lambda *a, **k: ""

    from ._quant_matmul_converter import convert_quant_matmul

    register_fx_node_ge_converter(torch.ops.cann_local_lm.quant_matmul.default)(
        convert_quant_matmul
    )

    from ._dynamic_quant_converter import convert_dynamic_quant

    register_fx_node_ge_converter(torch.ops.cann_local_lm.dynamic_quant.default)(
        convert_dynamic_quant
    )

    from ._weight_quant_matmul_converter import convert_weight_quant_matmul

    register_fx_node_ge_converter(torch.ops.cann_local_lm.weight_quant_matmul.default)(
        convert_weight_quant_matmul
    )

    # softplus: torchair placeholder -> ge.SoftplusV2. reg_register.h must register SoftplusV2
    # (else GetGEGraph heap corruption). beta/threshold float() (aten Scalar is int, ge .f is float).
    @register_fx_node_ge_converter(torch.ops.aten.softplus.default)
    def _convert_softplus(
        self: Any, beta: Any = 1, threshold: Any = 20, *, meta_outputs: Any = None
    ) -> Any:
        del meta_outputs
        return ge.SoftplusV2(self, beta=float(beta), threshold=float(threshold))

    # l2norm -> L2Normalize (bf16 输入由 convert_l2norm 统一用 Cast(fp32) 包裹).
    # reg_register.h must register L2Normalize.
    @register_fx_node_ge_converter(torch.ops.cann_local_lm.l2norm.default)
    def _convert_l2norm(
        x: Any, dim: int = -1, eps: float = 1e-6, *, meta_outputs: Any = None
    ) -> Any:
        del meta_outputs
        return convert_l2norm(x, dim, eps)

    from ._chunk_gated_delta_rule_converter import convert_chunk_gated_delta_rule

    register_fx_node_ge_converter(
        torch.ops.cann_local_lm.chunk_gated_delta_rule.default
    )(convert_chunk_gated_delta_rule)

    from ._conv1d_converter import convert_conv1d

    register_fx_node_ge_converter(torch.ops.aten.conv1d.default)(convert_conv1d)

    from ._index_copy_converter import convert_index_copy

    register_fx_node_ge_converter(torch.ops.aten.index_copy.default)(convert_index_copy)

    from ._scatter_nd_update_converter import (
        convert_scatter_nd_update,
        convert_scatter_nd_update_,
    )

    register_fx_node_ge_converter(torch.ops.cann_local_lm.scatter_nd_update.default)(
        convert_scatter_nd_update
    )
    register_fx_node_ge_converter(torch.ops.cann_local_lm.scatter_nd_update_.default)(
        convert_scatter_nd_update_
    )

    from ._rms_norm_converter import convert_rms_norm

    register_fx_node_ge_converter(torch.ops.cann_local_lm.rms_norm.default)(
        convert_rms_norm
    )

    from ._rotary_mul_converter import convert_rotary_mul

    register_fx_node_ge_converter(torch.ops.cann_local_lm.rotary_mul.default)(
        convert_rotary_mul
    )

    from ._index_put_converter import convert_index_put

    register_fx_node_ge_converter(torch.ops.aten.index_put.default)(convert_index_put)

    from ._fused_infer_attention_score_v2_converter import (
        convert_fused_infer_attention_score_v2,
    )

    register_fx_node_ge_converter(
        torch.ops.cann_local_lm.fused_infer_attention_score_v2.default
    )(convert_fused_infer_attention_score_v2)

    # Kirin GE converter patches (last-write-wins, override after all above).
    # 当 target_soc 是 Kirin 系列 (Kirin 等) 时加载，用等价算子替换 Kirin aicore 不支持的 op。
    # target_soc 取自 active_config() (LiteConfig, 由 saver 在 lite_export_context 内注入);
    # KIRIN_CONVERTER_PATCHES=1 作为 force-on 覆盖 (向后兼容: target_soc 拿不到或需强制时用)。
    from torch_delegate.lite_context import active_config

    _cfg = active_config()
    _soc = (_cfg.target_soc if _cfg is not None else "") or ""
    if "kirin" in _soc.lower() or os.environ.get("KIRIN_CONVERTER_PATCHES", "") == "1":
        from ._kirin_converter_patches import register_kirin_patches

        register_kirin_patches()

    # A5 (Ascend950*) patches (last-write-wins, 判断同 kirin): 950 L2Normalize 无 bf16 kernel。
    # A5_CONVERTER_PATCHES=1 可 force-on; rotary_mul 的 arch35 已在 _rotary_mul_converter 按 target_soc 处理。
    from cann_local_lm.converter import is_ascend_a5

    if is_ascend_a5(_soc) or os.environ.get("A5_CONVERTER_PATCHES", "") == "1":
        from ._a5_converter_patches import register_a5_patches

        register_a5_patches()

    # Ascend350 (Ascend350*) patches (last-write-wins, 判断同上): 350 无 plain
    # MatMul kernel (走 MatMulV3)、L2Normalize 无 bf16 kernel (Cast 包裹)。
    # A350_CONVERTER_PATCHES=1 可 force-on。
    from cann_local_lm.converter import is_ascend_edge

    if is_ascend_edge(_soc) or os.environ.get("A350_CONVERTER_PATCHES", "") == "1":
        from ._a350_converter_patches import register_a350_patches

        register_a350_patches()
