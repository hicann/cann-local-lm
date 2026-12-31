# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Build the native QSA index selection and sparse-attention graph."""

import struct

INDEX_HEADS, INDEX_WIDTH, COMPRESS = 4, 128, 4

QUERY_HEADS, KV_HEADS, HEAD_WIDTH = 16, 2, 256

SLOTS = 1032

CUBE_SLOTS = 1152


def slice_tensor(graph, role, operand, begin, end, shape, *, shrink_axis_mask=0):
    ports = {"x": operand}
    rank = len(begin)
    for name, vector in (("begin", begin), ("end", end), ("strides", (1,) * rank)):
        spec = graph.scope + "_" + role + "_" + name
        graph.input(spec, (rank,), struct.pack(f"<{rank}i", *vector), "DT_INT32")
        ports[name] = spec
    attributes = {
        name: {"i": "0"}
        for name in ("begin_mask", "end_mask", "ellipsis_mask", "new_axis_mask")
    }
    attributes["shrink_axis_mask"] = {"i": str(shrink_axis_mask)}
    (matrix,) = graph.add_typed(
        role, "StridedSlice", ports, {"y": (graph.specs[operand][0], shape)}, attributes
    )
    return matrix


def join_matrices(graph, role, matrices, shape):
    (joined,) = graph.add_typed(
        role,
        "ConcatD",
        {f"x{i}": entry for i, entry in enumerate(matrices)},
        {"y": ("DT_FLOAT16", shape)},
        {"N": {"i": str(len(matrices))}, "concat_dim": {"i": "0"}},
    )
    return joined


def append_cube_attention(graph, query, key, value, indices, *, scales):
    batches = graph.rows * KV_HEADS
    heads = QUERY_HEADS // KV_HEADS
    q_shape = (batches, heads, HEAD_WIDTH)
    bank_shape = (batches, CUBE_SLOTS, HEAD_WIDTH)
    counts_shape = ("DT_INT32", (batches, 8))
    q, k, v, counts = graph.add_typed(
        "gather_kv",
        "QsaGatherDequantKvLocalLM",
        {
            "query": query,
            "codes": key,
            "scales": scales,
            "value": value,
            "indices": indices,
        },
        {
            "packed_query": ("DT_FLOAT16", q_shape),
            "packed_key": ("DT_FLOAT16", bank_shape),
            "packed_value": ("DT_FLOAT16", bank_shape),
            "counts": counts_shape,
        },
    )
    (context,) = graph.add_typed(
        "attention_flash",
        "QsaFlashDecodeLocalLM",
        {"q": q, "k": k, "v": v, "lengths": counts},
        {"y": ("DT_FLOAT16", (batches * heads, HEAD_WIDTH))},
    )
    return context


GROUP_BUDGET = 512


def append_select(
    graph,
    index_query,
    compressed_key,
    valid,
    *,
    group_bits=False,
    last_live=None,
    compact_ids=False,
):
    if group_bits:
        ports = {
            "index_query": index_query,
            "groups": compressed_key,
            "valid_tokens": valid,
        }
        if last_live is not None:
            ports["last_live_row"] = last_live
        if compact_ids:
            (ids,) = graph.add_typed(
                "select_index_topk",
                "QsaIndexTopKPrefillLocalLM",
                ports,
                {"mask_bits": ("DT_UINT16", (graph.rows, GROUP_BUDGET))},
                {"compact_ids": {"i": "1"}},
            )
            return ids
        _, (groups, _) = graph.specs[compressed_key]
        words = groups // 32
        (bits,) = graph.add_typed(
            "select_index_topk",
            "QsaIndexTopKPrefillLocalLM",
            ports,
            {"mask_bits": ("DT_INT32", (graph.rows, words))},
        )
        return bits
    if graph.rows <= 4:
        (selected,) = graph.add_typed(
            "select_tokens",
            "QsaIndexTopKDecodeLocalLM",
            {
                "index_query": index_query,
                "groups": compressed_key,
                "valid_tokens": valid,
            },
            {"indices": ("DT_INT32", (graph.rows, SLOTS))},
        )
        return selected
    raise ValueError(f"Narrow QSA index selection requires rows <= 4, got {graph.rows}")
