# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Build the append-only QSA key compression and verification tail probe."""

from qsa_native_graph import COMPRESS, INDEX_WIDTH


def append_compression(
    graph, raw, tail, factors, gain, extent, epsilon, last_live=None
):
    rows = graph.rows
    groups = (rows + COMPRESS - 1) // COMPRESS
    ports = {
        "raw": raw,
        "tail": tail,
        "group_rotary": factors,
        "gain": gain,
        "extent": extent,
    }
    live_row = (
        last_live
        if last_live is not None
        else getattr(graph, "wide_upmix_last_live", None)
    )
    if live_row is not None:
        ports["last_live_row"] = live_row
    return graph.add_typed(
        "compress",
        "QsaIndexKeyCompressLocalLM",
        ports,
        {
            "groups": ("DT_FLOAT16", (groups, INDEX_WIDTH)),
            "tail_checkpoints": ("DT_FLOAT16", (5, COMPRESS, INDEX_WIDTH)),
            "append_info": ("DT_INT32", (8,)),
        },
        {"epsilon": {"f": epsilon}},
    )
