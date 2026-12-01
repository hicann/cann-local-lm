# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""quant_swap/quant_linear.py 单元测试 — QuantLinear __init__ (buffer 注册 + act_quant 校验).

forward 不在 UT 范围: QuantLinear 存 nibble-packed weight_q [n,k//2] (GE export 路径,
GE 内部解 nibble), 而 CPU impl _npu_quant_matmul_cpu 期望 unpacked [K,N]
("int4 stored unpacked", eager 回归用) — 格式不匹配, forward 走 torch.export→GE
(e2e, run_e2e_pipeline.sh 验证), 不可 CPU 单测. 仅测 __init__ 可测面.
"""

import pytest
import torch

from cann_local_lm.converter.export.quant_swap.quant_linear import (
    QuantLinear,
    _OUT_DTYPE_CODE,
)


def test_out_dtype_code_mapping():
    assert _OUT_DTYPE_CODE[torch.float16] == 5
    assert _OUT_DTYPE_CODE[torch.bfloat16] == 15
    assert _OUT_DTYPE_CODE[torch.float32] == 6


def test_init_registers_buffers_no_bias():
    k, n, g = 8, 4, 4
    wq = torch.randint(-8, 7, (k // 2, n), dtype=torch.int8)  # nibble-packed [k//2, n]
    ws = torch.randn(k // g, n, dtype=torch.float32) + 0.1
    ql = QuantLinear(wq, ws, group_size=g)
    assert ql.weight_q.dtype == torch.int8 and ql.weight_q.shape == (k // 2, n)
    assert ql.weight_scale.dtype == torch.float32 and ql.weight_scale.shape == (
        k // g,
        n,
    )
    assert ql.bias is None
    assert ql.group_size == g and ql.act_quant is True


def test_init_with_bias_registers_buffer():
    k, n, g = 8, 4, 4
    wq = torch.randint(-8, 7, (k // 2, n), dtype=torch.int8)
    ws = torch.randn(k // g, n, dtype=torch.float32) + 0.1
    bias = torch.randn(n, dtype=torch.float32)
    ql = QuantLinear(wq, ws, group_size=g, bias=bias)
    assert (
        ql.bias is not None and ql.bias.shape == (n,) and ql.bias.dtype == torch.float32
    )


def test_init_act_quant_false_raises():
    # W4A16 走 scheme="w4a16"; 缺省 (W4A8) 下 act_quant=False 仍是非法组合。
    k, n, g = 8, 4, 4
    wq = torch.zeros(k // 2, n, dtype=torch.int8)
    ws = torch.ones(k // g, n, dtype=torch.float32)
    with pytest.raises(NotImplementedError, match="requires activation quantization"):
        QuantLinear(wq, ws, group_size=g, act_quant=False)


def test_init_dtype_preserved_for_bf16_bias():
    # bias 按 weight_scale.dtype 注册 (bf16 场景)
    k, n, g = 8, 4, 4
    wq = torch.randint(-8, 7, (k // 2, n), dtype=torch.int8)
    ws = torch.randn(k // g, n, dtype=torch.float32) + 0.1
    bias = torch.randn(n, dtype=torch.bfloat16)
    ql = QuantLinear(wq, ws, group_size=g, bias=bias)
    assert ql.bias.dtype == torch.float32  # bias.to(weight_scale.dtype=fp32)


def test_init_w8a8_registers_plain_int8_and_channel_scale():
    k, n = 16, 8
    wq = torch.randint(-128, 127, (k, n), dtype=torch.int8)  # [k, n], no packing
    ws = torch.rand(n, dtype=torch.float32) + 0.1
    ql = QuantLinear(wq, ws, group_size=0, act_quant=True, scheme="w8a8")

    assert ql.scheme == "w8a8"
    assert ql.n_chunks == 1
    assert ql.weight_q8_0.dtype == torch.int8 and ql.weight_q8_0.shape == (k, n)
    assert ql.weight_channel_scale_0.dtype == torch.float32
    assert ql.weight_channel_scale_0.shape == (n,)
    # The name-driven format rules key off *.weight_q / weight_scale; W8A8 must
    # not register either, or epair_utils would pack it as FractZ / uint64.
    assert not hasattr(ql, "weight_q")
    assert not hasattr(ql, "weight_scale")


def test_init_w8a8_splits_wide_n_and_slices_bias():
    k = 16
    n = 200_000  # above the 65535 vendor limit
    wq = torch.zeros(k, n, dtype=torch.int8)
    ws = torch.ones(n, dtype=torch.float32)
    bias = torch.arange(n, dtype=torch.float32)

    ql = QuantLinear(wq, ws, group_size=0, bias=bias, act_quant=True, scheme="w8a8")

    assert ql.n_chunks > 1
    total = sum(ql._chunk_bias(i).numel() for i in range(ql.n_chunks))
    assert total == n
    # Each chunk's bias must match that chunk's width, not the full N.
    for i in range(ql.n_chunks):
        lo, hi = ql._chunk_edges[i]
        assert torch.equal(ql._chunk_bias(i), bias[lo:hi])


def test_init_w4a16_chunk_edges_stay_8_aligned():
    # 70000 = 3 * 23334 (not divisible by 8). The payload slice uses lo//8,
    # so every edge must be a multiple of 8 or weight and scale widths differ.
    k, n = 16, 70000
    wq = torch.zeros(k, n // 8, dtype=torch.int32)
    ws = torch.ones(k // 4, n, dtype=torch.bfloat16)

    ql = QuantLinear(wq, ws, group_size=4, scheme="w4a16")

    assert ql.n_chunks > 1
    for index, (lo, hi) in enumerate(ql._chunk_edges):
        assert lo % 8 == 0 and hi % 8 == 0
        assert ql._chunk_bias(index) is None
        assert getattr(ql, f"weight_q4_{index}").shape[1] == (hi - lo) // 8
        assert getattr(ql, f"weight_antiquant_scale_{index}").shape[-1] == hi - lo
    assert ql._chunk_edges[0][0] == 0
    assert ql._chunk_edges[-1][1] == n


def test_init_w4a16_rejects_unpadded_packed_width():
    with pytest.raises(ValueError, match="weight_q must be"):
        QuantLinear(
            torch.zeros(16, 9, dtype=torch.int32),
            torch.ones(4, 70, dtype=torch.bfloat16),
            group_size=4,
            scheme="w4a16",
        )
