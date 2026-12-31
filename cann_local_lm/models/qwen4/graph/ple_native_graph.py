# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Build the Qwen4 PLE gate, normalization, dilated convolution and commit-state graph."""

import os

from gated_residual_graph import HIDDEN, RESIDUAL
from w4a8_graph import append_dense

HISTORY, TAPS = 9, 4


def normalize(graph, role, source, gain, eps):
    weight = "ple_gain_" + role
    graph.input(weight, gain.shape, gain)
    (normalized,) = graph.add(
        role,
        "MhcRmsNormLocalLM",
        {"residual": source, "gain": weight},
        {"normalized": RESIDUAL},
        {"epsilon": {"f": eps}},
    )
    return normalized


def _append_ple_projection(
    graph, role, embedding, weight, last_live, *, key_tail=False
):
    if (
        getattr(weight, "is_fp16", False)
        and last_live is not None
        and graph.rows >= 64
        and graph.rows % 64 == 0
        and weight.k == HIDDEN
        and weight.n in (HIDDEN, RESIDUAL)
    ):
        weight_name = graph.scope + "_" + role + "_fp16_weight"
        graph.input(weight_name, (weight.n, weight.k), weight.packed, "DT_FLOAT16")
        (result,) = graph.add(
            role,
            "Fp16MatmulNzPrefillLocalLM",
            {"x1": embedding, "x2": weight_name, "last_live_row": last_live},
            {"y": weight.n},
            {"weight_layout": {"i": "4" if key_tail else "3"}},
        )
        return result
    return append_dense(graph, role, embedding, weight, None, last_live=last_live)


def append_ple_after_projection(
    graph,
    key,
    residual,
    value,
    history,
    extent,
    gains,
    taps,
    epsilon,
    *,
    last_live=None,
    fuse_residual=False,
):
    if last_live is not None:
        key_gain = "ple_gain_key_norm"
        query_gain = "ple_gain_query_norm"
        conv_gain = "ple_gain_conv_norm"
        graph.input(key_gain, gains[0].shape, gains[0])
        graph.input(query_gain, gains[1].shape, gains[1])
        graph.input(conv_gain, gains[2].shape, gains[2])
        graph.input("ple_taps", taps.shape, taps)
        (stats,) = graph.add_typed(
            "ple_state_gate",
            "PleStateNormGateLocalLM",
            {
                "key": key,
                "value": value,
                "residual": residual,
                "key_gain": key_gain,
                "query_gain": query_gain,
                "extent": extent,
                "last_live_row": last_live,
            },
            {"stats": ("DT_FLOAT", (graph.rows, 8))},
            {"epsilon": {"f": epsilon}},
        )
        return graph.add_typed(
            "dilated_conv",
            "PleStatefulDilatedConv1dLocalLM",
            {
                "value": value,
                "residual": residual,
                "stats": stats,
                "conv_gain": conv_gain,
                "taps": "ple_taps",
                "history": history,
                "extent": extent,
                "last_live_row": last_live,
            },
            {
                "output": ("DT_FLOAT16", (graph.rows, RESIDUAL)),
                "history_checkpoints": ("DT_FLOAT16", (5, HISTORY, RESIDUAL)),
            },
            {"fuse_residual": {"i": "1" if fuse_residual else "0"}},
        )
    if 1 <= graph.rows <= 4:
        key_gain = "ple_gain_key_norm"
        query_gain = "ple_gain_query_norm"
        conv_gain = "ple_gain_conv_norm"
        graph.input(key_gain, gains[0].shape, gains[0])
        graph.input(query_gain, gains[1].shape, gains[1])
        graph.input(conv_gain, gains[2].shape, gains[2])
        graph.input("ple_taps", taps.shape, taps)
        return graph.add_typed(
            "ple_decode_fused",
            "PleDecodeFusedLocalLM",
            {
                "key": key,
                "value": value,
                "residual": residual,
                "key_gain": key_gain,
                "query_gain": query_gain,
                "conv_gain": conv_gain,
                "taps": "ple_taps",
                "history": history,
                "extent": extent,
            },
            {
                "output": ("DT_FLOAT16", (graph.rows, RESIDUAL)),
                "history_checkpoints": ("DT_FLOAT16", (5, HISTORY, RESIDUAL)),
            },
            {
                "epsilon": {"f": epsilon},
                "fuse_residual": {"i": "1" if fuse_residual else "0"},
            },
        )
    key = normalize(graph, "key_norm", key, gains[0], epsilon)
    query = normalize(graph, "query_norm", residual, gains[1], epsilon)
    gate_inputs = {"key": key, "query": query, "value": value, "extent": extent}
    (gated,) = graph.add(
        "stream_gate", "PleStreamGateLocalLM", gate_inputs, {"gated": RESIDUAL}
    )
    normed = normalize(graph, "conv_norm", gated, gains[2], epsilon)
    graph.input("ple_taps", taps.shape, taps)
    conv_inputs = {
        "normalized": normed,
        "gated": gated,
        "history": history,
        "taps": "ple_taps",
        "extent": extent,
    }
    return graph.add_typed(
        "dilated_conv",
        "PleDilatedConv1dLocalLM",
        conv_inputs,
        {
            "injection": ("DT_FLOAT16", (graph.rows, RESIDUAL)),
            "history_checkpoints": ("DT_FLOAT16", (5, HISTORY, RESIDUAL)),
        },
    )


def append_ple(
    graph,
    embedding,
    residual,
    history,
    extent,
    projections,
    gains,
    taps,
    epsilon,
    *,
    last_live=None,
    fuse_residual=False,
):
    mode = os.getenv("QWEN4_PLE_PREFILL_FUSED", "0")
    if mode not in ("0", "4"):
        raise ValueError("QWEN4_PLE_PREFILL_FUSED must be 0 or 4")
    # v4 specializes wide prefill graphs (>= 256, 64-aligned). Keep the 128-row tail and decode unchanged.
    fused = (
        mode == "4"
        and last_live is not None
        and 256 <= graph.rows <= 8192
        and graph.rows % 64 == 0
    )
    if fused and not (
        getattr(projections[0], "is_fp16", False)
        and projections[0].k == HIDDEN
        and projections[0].n == RESIDUAL
    ):
        raise ValueError("PLE v4 requires an FP16 [8192,2048] key and 64-row alignment")
    key = _append_ple_projection(
        graph, "ple_key", embedding, projections[0], last_live, key_tail=fused
    )
    if fused:
        weight = projections[1]
        if not (getattr(weight, "is_fp16", False) and weight.k == weight.n == HIDDEN):
            raise ValueError(
                "PleValuePrefillLocalLM requires FP16 [2048,2048] NK weight and 64-row alignment"
            )
        weight_name = graph.scope + "_ple_value_fp16_weight"
        graph.input(weight_name, (weight.n, weight.k), weight.packed, "DT_FLOAT16")
        for name, tensor in zip(
            (
                "ple_gain_key_norm",
                "ple_gain_query_norm",
                "ple_gain_conv_norm",
                "ple_taps",
            ),
            (*gains, taps),
        ):
            graph.input(name, tensor.shape, tensor)
        return graph.add_typed(
            "dilated_conv",
            "PleValuePrefillLocalLM",
            {
                "key": key,
                "embedding": embedding,
                "residual": residual,
                "key_gain": "ple_gain_key_norm",
                "query_gain": "ple_gain_query_norm",
                "conv_gain": "ple_gain_conv_norm",
                "taps": "ple_taps",
                "history": history,
                "extent": extent,
                "last_live_row": last_live,
                "value_weight": weight_name,
            },
            {
                "output": ("DT_FLOAT16", (graph.rows, RESIDUAL)),
                "history_checkpoints": ("DT_FLOAT16", (5, HISTORY, RESIDUAL)),
            },
            {
                "epsilon": {"f": epsilon},
                "fuse_residual": {"i": str(int(fuse_residual))},
            },
        )
    value = _append_ple_projection(
        graph, "ple_value", embedding, projections[1], last_live
    )
    return append_ple_after_projection(
        graph,
        key,
        residual,
        value,
        history,
        extent,
        gains,
        taps,
        epsilon,
        last_live=last_live,
        fuse_residual=fuse_residual,
    )
