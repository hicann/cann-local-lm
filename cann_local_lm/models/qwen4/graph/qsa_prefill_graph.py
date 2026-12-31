# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Evaluate Qwen4's exact sparse mask with the Fold64 K8/V8 row-bits pipeline."""

from qsa_native_graph import (
    COMPRESS,
    GROUP_BUDGET,
    HEAD_WIDTH,
    INDEX_WIDTH,
    KV_HEADS,
    QUERY_HEADS,
    join_matrices,
)

CAPACITY, KEY_TILE, SEGMENT = 262144, 128, 32
MIN_CAPACITY, MAX_CAPACITY, CAPACITY_ALIGN = 2048, CAPACITY, 2048

ROW_BITS_FOLD_OP = "QsaSparseAttnPrefillLocalLM"


def validate_capacity(capacity):
    if (
        capacity < MIN_CAPACITY
        or capacity > MAX_CAPACITY
        or capacity % CAPACITY_ALIGN != 0
    ):
        raise ValueError(
            f"Unsupported QSA KV capacity={capacity}: expected multiple of {CAPACITY_ALIGN} "
            f"in [{MIN_CAPACITY}, {MAX_CAPACITY}]"
        )
    return capacity


def kv_cache_shapes(capacity=CAPACITY):
    cap = validate_capacity(capacity)
    code_shape = (KV_HEADS, cap, HEAD_WIDTH)
    scale_shape = (KV_HEADS, cap)
    value_shape = (1, *code_shape)
    index_shape = (cap // COMPRESS, INDEX_WIDTH)
    return code_shape, scale_shape, value_shape, index_shape


def append_fold(
    graph,
    query,
    packed,
    scale,
    value,
    group_bits,
    length,
    anchor,
    *,
    fresh_key,
    fresh_value,
):
    return append_masked_fold(
        graph,
        query,
        packed,
        scale,
        value,
        group_bits,
        length,
        anchor,
        ROW_BITS_FOLD_OP,
        {"fresh_key": fresh_key, "fresh_value": fresh_value},
    )


def append_masked_fold(
    graph,
    query,
    packed,
    scale,
    value,
    masked,
    length,
    anchor,
    kind,
    extras,
    *,
    products=2,
):
    heads = QUERY_HEADS // KV_HEADS
    panels = []
    for offset in range(0, graph.rows, 512):
        count = min(graph.rows - offset, 512)
        parts = []
        for head in range(KV_HEADS):
            (result,) = graph.add_typed(
                f"fold{offset}_{head}",
                kind,
                {
                    "query": query,
                    "packed_key": packed,
                    "key_scale": scale,
                    "anchor": anchor,
                    "value": value,
                    "mask": masked,
                    "valid_kv_length": length,
                    **extras,
                },
                {"attention": ("DT_FLOAT16", (1, heads, count, HEAD_WIDTH))},
                {
                    "head_group": {"i": str(head)},
                    "query_offset": {"i": str(offset)},
                    "query_count": {"i": str(count)},
                    "products": {"i": str(products)},
                    "implicit_causal": {"i": "0"},
                },
            )
            parts.append(result)
        (panel,) = graph.add_typed(
            f"merge_heads{offset}",
            "ConcatD",
            {f"x{i}": name for i, name in enumerate(parts)},
            {"y": ("DT_FLOAT16", (1, QUERY_HEADS, count, HEAD_WIDTH))},
            {"N": {"i": str(len(parts))}, "concat_dim": {"i": "1"}},
        )
        panels.append(panel)
    if len(panels) == 1:
        return panels[0]
    (result,) = graph.add_typed(
        "merge_panels",
        "ConcatD",
        {f"x{i}": name for i, name in enumerate(panels)},
        {"y": ("DT_FLOAT16", (1, QUERY_HEADS, graph.rows, HEAD_WIDTH))},
        {"N": {"i": str(len(panels))}, "concat_dim": {"i": "2"}},
    )
    return result


def append_single_launch_fold(
    graph,
    query,
    packed,
    scale,
    value,
    mask,
    length,
    anchor,
    *,
    fresh_key,
    fresh_value,
    products=2,
):
    """Build token-major sparse attention, bounding each compact 8K query launch."""
    inputs = {
        "query": query,
        "packed_key": packed,
        "key_scale": scale,
        "anchor": anchor,
        "value": value,
        "mask": mask,
        "valid_kv_length": length,
        "fresh_key": fresh_key,
        "fresh_value": fresh_value,
    }
    # ConcatLocalLM accepts four equal panels. Each reads the same KV bank and full mask.
    panel_rows = GROUP_BUDGET * COMPRESS
    split = (
        products == 2
        and graph.rows == 4 * panel_rows
        and graph.specs[mask] == ("DT_UINT16", (graph.rows, GROUP_BUDGET))
    )
    rows = panel_rows if split else graph.rows
    offsets = range(0, graph.rows, rows) if split else (0,)
    parts = []
    for offset in offsets:
        (part,) = graph.add_typed(
            f"fold_all_q{offset}" if split else "fold_all",
            ROW_BITS_FOLD_OP,
            inputs,
            {"attention": ("DT_FLOAT16", (rows, QUERY_HEADS, HEAD_WIDTH))},
            {
                "head_group": {"i": "0"},
                "query_offset": {"i": str(offset)},
                "query_count": {"i": str(panel_rows) if split else "0"},
                "products": {"i": str(products)},
                "implicit_causal": {"i": "0"},
            },
        )
        parts.append(part)
    if not split:
        return parts[0]
    return join_matrices(
        graph, "fold_all", parts, (graph.rows, QUERY_HEADS, HEAD_WIDTH)
    )
