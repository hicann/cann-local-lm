# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# Copyright (c) 2023-2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# Adapted from torchair (Copyright (c) 2023, Huawei Technologies Co., Ltd, BSD License):
#   - torchair/python/torchair/_ge_concrete_graph/ge_converter/custom/fused_infer_attention_score_v2.py
#   - torchair/python/torchair/ops/_npu_fused_infer_attention_score_v2.py
#   - torchair/python/torchair/_ge_concrete_graph/auto_generated_ge_raw_ops.py
# and torch_npu (Copyright (c) Huawei Technologies Co., Ltd, BSD License).
#
# Upstream torchair/torch_npu code is licensed under the BSD 3-Clause License
# (full text at LICENSES/BSD-3-Clause.txt). Huawei's adaptations to this file
# are additionally licensed under the CANN Open Software License Agreement
# Version 2.0 (see header above and root LICENSE).

"""cann_local_lm::fused_infer_attention_score_v2 GE converter -> ge.FusedInferAttentionScore.

cann_local_lm self-registers in the npu namespace (torchair's is in the air namespace, not
applicable). Simplified: only the params gemma4 uses are passed; quant/antiquant/rope/
shared_prefix etc. are None. Registered by ge_converter.register_ge_converters.
"""

from typing import Any


def convert_fused_infer_attention_score_v2(
    query: Any,
    key: Any,
    value: Any,
    *,
    atten_mask: Any = None,
    actual_seq_qlen: Any = None,
    actual_seq_kvlen: Any = None,
    block_table: Any = None,
    num_query_heads: int = 1,
    num_key_value_heads: int = 0,
    softmax_scale: float = 1.0,
    pre_tokens: int = 2147483647,
    next_tokens: int = 2147483647,
    input_layout: str = "BSH",
    sparse_mode: int = 0,
    block_size: int = 0,
    inner_precise: int = 0,
    return_softmax_lse: bool = False,
    meta_outputs: Any = None,
) -> Any:
    """npu_fused_infer_attention_score_v2 -> ge.FusedInferAttentionScore (only pass the params gemma4 uses)."""
    from torchair._ge_concrete_graph import ge_apis as ge

    # If actual_seq_qlen/kvlen are constant tensors, convert to ge.Const nodes
    # (GE IsNeedMarkDynamicTilingDepend: const inputs are not marked tilingDepend -> avoids PartitionedCall)
    def _to_const_if_possible(x):
        if x is None:
            return None
        try:
            import torch

            if isinstance(x, torch.Tensor) and x.numel() <= 8:
                return ge.Const(x.tolist())
        except Exception:
            pass
        return x

    actual_seq_qlen = _to_const_if_possible(actual_seq_qlen)
    actual_seq_kvlen = _to_const_if_possible(actual_seq_kvlen)
    out, lse = ge.FusedInferAttentionScore(
        query,
        [key],
        [value],
        pse_shift=None,
        atten_mask=atten_mask,
        actual_seq_lengths=actual_seq_qlen,
        actual_seq_lengths_kv=actual_seq_kvlen,
        dequant_scale1=None,
        quant_scale1=None,
        dequant_scale2=None,
        quant_scale2=None,
        quant_offset2=None,
        antiquant_scale=None,
        antiquant_offset=None,
        block_table=block_table,
        query_padding_size=None,
        kv_padding_size=None,
        key_antiquant_scale=None,
        key_antiquant_offset=None,
        value_antiquant_scale=None,
        value_antiquant_offset=None,
        key_shared_prefix=None,
        value_shared_prefix=None,
        actual_shared_prefix_len=None,
        query_rope=None,
        key_rope=None,
        key_rope_antiquant_scale=None,
        dequant_scale_query=None,
        learnable_sink=None,
        q_start_idx=None,
        kv_start_idx=None,
        num_heads=num_query_heads,
        scale=softmax_scale,
        pre_tokens=pre_tokens,
        next_tokens=next_tokens,
        input_layout=input_layout,
        num_key_value_heads=num_key_value_heads,
        sparse_mode=sparse_mode,
        inner_precise=inner_precise,
        block_size=block_size,
        antiquant_mode=0,
        softmax_lse_flag=return_softmax_lse,
        key_antiquant_mode=0,
        value_antiquant_mode=0,
        query_quant_mode=0,
        pse_type=0,
        out_dtype=0,
    )
    return out, lse
