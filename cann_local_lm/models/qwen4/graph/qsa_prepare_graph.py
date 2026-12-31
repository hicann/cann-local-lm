# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Build the native QSA projection layout, head normalization and RoPE graph."""

from qsa_native_graph import (
    COMPRESS,
    INDEX_HEADS,
    INDEX_WIDTH,
    QUERY_HEADS,
    KV_HEADS,
    HEAD_WIDTH,
)


def append_prepare(
    graph, q_and_gate, key, value, index, rotary, gains, epsilon, *, compression=None
):
    rows = graph.rows
    ports = {
        "q_and_gate": q_and_gate,
        "k_projection": key,
        "v_projection": value,
        "index_projection": index,
        "rotary": rotary,
        "query_gain": gains[0],
        "key_gain": gains[1],
        "index_query_gain": gains[2],
    }
    outputs = {
        "query": ("DT_FLOAT16", (rows, QUERY_HEADS, HEAD_WIDTH)),
        "key": ("DT_FLOAT16", (KV_HEADS, rows, HEAD_WIDTH)),
        "value": ("DT_FLOAT16", (KV_HEADS, rows, HEAD_WIDTH)),
        "gate": ("DT_FLOAT16", (rows, QUERY_HEADS * HEAD_WIDTH)),
        "index_query": ("DT_FLOAT16", (rows * INDEX_HEADS, INDEX_WIDTH)),
    }
    attrs = {"epsilon": {"f": epsilon}}
    if compression is not None:
        tail, factors, extent, live = compression
        if live is None or getattr(graph, "wide_upmix_last_live", None) != live:
            raise ValueError(
                "Fused prepare and compression require the same last_live_row"
            )
        ports.update(
            tail=tail,
            group_rotary=factors,
            gain=gains[3],
            extent=extent,
            last_live_row=live,
        )
        outputs.update(
            groups=("DT_FLOAT16", (rows // COMPRESS, INDEX_WIDTH)),
            tail_checkpoints=("DT_FLOAT16", (5, COMPRESS, INDEX_WIDTH)),
            append_info=("DT_INT32", (8,)),
        )
        return graph.add_typed(
            "prepare", "QsaPrepareCompressPrefillLocalLM", ports, outputs, attrs
        )
    if getattr(graph, "wide_upmix_last_live", None) is not None:
        ports["last_live_row"] = graph.wide_upmix_last_live
    outputs["index_key_raw"] = ("DT_FLOAT16", (rows, INDEX_WIDTH))
    return graph.add_typed("prepare", "QsaQkvRmsNormRopeLocalLM", ports, outputs, attrs)
