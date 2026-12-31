# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Optional W4A8 screens for the target verifier and compact three-step draft."""

import numpy as np

from compiler.x90_graph import SCALE_MASK

VOCAB = 248320
WIDTH = 2048
GROUP = 128
ROWS = 4
DRAFT_RANGE = (16384, 94208, 126976, 247808)
DRAFT_VOCAB = 49664


def validate_draft_screen(vocab, bounds, compact_idx, shortlist_ids=None):
    if vocab != VOCAB or bounds != DRAFT_RANGE or not compact_idx:
        raise ValueError(
            "Draft screen requires compact indices for the default 49664-token range"
        )
    if shortlist_ids is not None:
        from output_head_graph import vocab_range_token_ids

        prefix, start, end, tail = DRAFT_RANGE
        expected = vocab_range_token_ids(
            vocab, prefix, tail, mid_start=start, mid_end=end
        )
        if shortlist_ids != expected:
            raise ValueError(
                "Draft screen requires the exact ascending compact token map"
            )


def pack_screen_weights(fp16, n, k, *, draft=False):
    """Pack FP16 [N,K] rows into K-major 16x64 INT4 tiles and [K/128,N] scales."""
    if n <= 0 or n % 16 or k != WIDTH or len(fp16) != n * k * 2:
        raise ValueError("Invalid FP16 screen weight dimensions")
    source = np.frombuffer(fp16, dtype="<f2").reshape(n, k)
    if draft:
        if n != VOCAB:
            raise ValueError("Draft screen packing requires the full FP16 head")
        prefix, mid_start, mid_end, tail = DRAFT_RANGE
        n = DRAFT_VOCAB
    codes = bytearray(n * k // 2)
    scales = bytearray(n * (k // GROUP) * 8)
    tiles = np.frombuffer(codes, dtype=np.uint8).reshape(k // 64, n // 16, 16, 32)
    bits = np.frombuffer(scales, dtype="<u8").reshape(k // GROUP, n)
    # Fill the final buffers directly. Avoid a vocabulary-sized FP32 or INT8 copy.
    for start in range(0, n, 512):
        end = min(start + 512, n)
        # The three compact ranges start and end on 512-row boundaries.
        row = start
        if draft:
            if start >= prefix + mid_end - mid_start:
                row += tail - (prefix + mid_end - mid_start)
            elif start >= prefix:
                row += mid_start - prefix
        x = (
            source[row : row + end - start]
            .astype("<f4")
            .reshape(end - start, k // GROUP, GROUP)
        )
        if not np.isfinite(x).all():
            raise ValueError(f"Non-finite LM head rows in [{start}, {end})")
        # Signed two's complement has one extra negative level. Round scales
        # through FP16 before coding so the GEMV dequantizer uses the same value.
        scale = (
            np.maximum(x.max(axis=2) / 7, -x.min(axis=2) / 8)
            .astype("<f2")
            .astype("<f4")
        )
        scale[scale == 0] = 1
        bits[:, start:end] = (scale.view("<u4") & SCALE_MASK).T
        x /= scale[:, :, None]
        np.rint(x, out=x)
        np.clip(x, -8, 7, out=x)
        pairs = x.astype(np.int8).view(np.uint8).reshape(end - start, k)
        packed = (pairs[:, ::2] & 15) | (pairs[:, 1::2] << 4)
        tiles[:, start // 16 : end // 16] = packed.reshape(
            -1, 16, k // 64, 32
        ).transpose(2, 0, 1, 3)
    return codes, scales


def append_head_screen(graph, hidden, w_name, head, *, draft=False):
    """Refine nominated rows using the original full FP16 NZ head."""
    rows, columns = (1, DRAFT_VOCAB) if draft else (ROWS, VOCAB)
    if (graph.rows, head.n, head.k) != (rows, VOCAB, WIDTH) or not head.is_fp16:
        raise ValueError(
            "Head screen requires FP16 Verify S4 or Draft S1 and a full [248320,2048] head"
        )
    (x1, token_scale) = graph.add_typed(
        "screen_quant",
        "DynamicQuantLocalLM",
        {"x": hidden},
        {"y": ("DT_INT8", (rows, WIDTH)), "scale": ("DT_FLOAT", (rows,))},
    )
    prefix = "draft_s3_screen" if draft else graph.scope + "_screen"
    packed = prefix + "_weight"
    bias = prefix + "_bias"
    group_scale = prefix + "_group_scales"
    if draft and packed in graph.graph.producers:
        expected = {
            packed: ("DT_INT8", (columns, WIDTH // 2)),
            bias: ("DT_FLOAT16", (columns,)),
            group_scale: ("DT_UINT64", (WIDTH // GROUP, columns)),
        }
        if any(graph.specs.get(name) != spec for name, spec in expected.items()):
            raise ValueError("Inconsistent shared draft screen weights")
    else:
        codes, scales = pack_screen_weights(head.packed, head.n, head.k, draft=draft)
        graph.input(packed, (columns, WIDTH // 2), codes, "DT_INT8")
        graph.input(bias, (columns,), bytes(columns * 2), "DT_FLOAT16")
        graph.input(group_scale, (WIDTH // GROUP, columns), scales, "DT_UINT64")
    (coarse,) = graph.add_typed(
        "screen_logits",
        "GemvW4a8LocalLM",
        {
            "x1": x1,
            "packed_x2": packed,
            "bias": bias,
            "x1_scale": token_scale,
            "x2_scale": group_scale,
        },
        {"y": ("DT_FLOAT16", (rows, columns))},
    )
    (token,) = graph.add_typed(
        "head",
        "LmHeadRefineLocalLM",
        {"x": hidden, "weight": w_name, "coarse": coarse},
        {"y": ("DT_INT32", (rows,))},
    )
    return token
