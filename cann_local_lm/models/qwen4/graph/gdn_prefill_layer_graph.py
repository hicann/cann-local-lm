# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Build Qwen4's wide prefill GDN sublayer with fused QKV+Z+Conv, fused Gate, Resident GDN, and fused Out."""

from math import sqrt
import os
import struct
import torch

from gated_residual_graph import pack_fp16_prefill_nz64
from gdn_layer_graph import (
    CHANNELS,
    CONV_STATE,
    HEADS,
    PACKED,
    WIDTH,
    append_delta_gate,
)
from w4a8_graph import GROUP, append_dense, operands

CONV = (1, PACKED, 4)

QK_HEADS = HEADS // 2

WIDTHS = (128, 256, 512, 1024, 2048, 4096, 8192)


def qkv_attributes(graph, qkv_w8, fuse_z, state, last_live):
    attrs = {
        "cache_input": {"i": "1"},
        "norm_qk": {"i": "1"},
        "q_rms_eps": {"f": 1e-6 / WIDTH},
    }
    mode = os.getenv("QWEN4_FUSE_QKV_CONV_PIPELINE", "0")
    if mode not in ("0", "1"):
        raise ValueError("QWEN4_FUSE_QKV_CONV_PIPELINE must be 0 or 1")
    if mode == "1" and 256 <= graph.rows <= 8192 and graph.rows % 256 == 0:
        if (
            not qkv_w8
            or not fuse_z
            or graph.specs.get(state) != ("DT_FLOAT16", CONV_STATE)
        ):
            raise ValueError(
                "QKV pipeline requires W8 QKV and Z with four FP16 convolution state slots"
            )
        if graph.specs.get(last_live) != ("DT_INT32", (1,)):
            raise ValueError("QKV pipeline requires a single INT32 last live row index")
        attrs["pipeline_4096"] = {"i": "1"}
    return attrs


def reshape(graph, role, source, shape):
    vector = graph.scope + "_" + role + "_shape"
    graph.input(
        vector, (len(shape),), struct.pack(f"<{len(shape)}q", *shape), "DT_INT64"
    )
    (out,) = graph.add_typed(
        role, "Reshape", {"x": source, "shape": vector}, {"y": ("DT_FLOAT16", shape)}
    )
    return out


def append_output_a8(graph, recurrent, z, gain, epsilon, last_live=None):
    ports = {"recurrent": recurrent, "z": z, "gain": gain}
    if last_live is not None:
        ports["last_live_row"] = last_live
    return graph.add_typed(
        "output_a8",
        "GdnRmsNormSiluMulQuantLocalLM",
        ports,
        {
            "y": ("DT_INT8", (graph.rows, CHANNELS)),
            "scale": ("DT_FLOAT", (graph.rows,)),
        },
        {"epsilon": {"f": epsilon}},
    )


def append_fused_delta_gate(graph, mixed, other, last_live):
    weight = torch.cat((other["a"], other["b"]), dim=0)
    matrix = graph.scope + "_decay_and_gain_weight"
    packed = pack_fp16_prefill_nz64(weight.T)
    graph.input(matrix, (weight.shape[1], weight.shape[0]), packed)
    bias, negative = (graph.scope + "_" + key for key in ("dt_bias", "negative_a"))
    graph.input(bias, (HEADS,), other["bias"], "DT_FLOAT")
    graph.input(negative, (HEADS,), other["negative_a"], "DT_FLOAT")
    return graph.add_typed(
        "decay_and_gain",
        "MatmulFp16GdnGateLocalLM",
        {
            "x": mixed,
            "w": matrix,
            "last_live_row": last_live,
            "dt_bias": bias,
            "negative_a": negative,
        },
        {
            "beta": ("DT_FLOAT16", (graph.rows, HEADS)),
            "g": ("DT_FLOAT", (graph.rows, HEADS)),
        },
    )


def append_fused_output_projection(
    graph, recurrent, z, gain, epsilon, weight, last_live
):
    prefix = graph.scope + "_attention_out"
    packed, bias, group_scales = (
        prefix + "_weight",
        prefix + "_bias",
        prefix + "_group_scales",
    )
    w8 = getattr(weight, "is_w8a8", False)
    shape = (weight.n, weight.k if w8 else weight.k // 2)
    graph.input(packed, shape, weight.packed, "DT_INT8")
    graph.input(bias, (weight.n,), bytes(weight.n * 2))
    graph.input(
        group_scales,
        (weight.n,) if w8 else (weight.k // GROUP, weight.n),
        weight.scales,
        "DT_UINT64",
    )
    (delta,) = graph.add_typed(
        "attention_out",
        "GdnOutFusedW8a8LocalLM" if w8 else "GdnOutFusedW4a8LocalLM",
        {
            "recurrent": recurrent,
            "z": z,
            "gain": gain,
            "packed_x2": packed,
            "bias": bias,
            "x2_scale": group_scales,
            "last_live_row": last_live,
        },
        {"y": ("DT_FLOAT16", (graph.rows, weight.n))},
        {"epsilon": {"f": epsilon}},
    )
    return delta


def append_prefill_attention(
    graph,
    residual,
    conv_state,
    gdn_state,
    last_live,
    parameters,
    dense,
    other,
    *,
    live_projection=False,
    fused_gate=True,
):
    rows = graph.rows
    if rows not in WIDTHS:
        raise ValueError("Unsupported Qwen4 GDN Prefill width")
    if getattr(graph, "wide_upmix_last_live", None) is None:
        raise ValueError("Wide GDN prefill requires wide_upmix_last_live")
    _, mixed, inject, codes, scale = graph.mix(residual, parameters, output_a8=True)
    live = last_live if live_projection else None
    if fused_gate and live is not None:
        beta, decay = append_fused_delta_gate(graph, mixed, other, live)
    else:
        beta, decay = append_delta_gate(
            graph, mixed, other, fused=fused_gate, last_live=live
        )
    quantized = (codes, scale)
    conv_ports = operands(graph, "project_conv", mixed, dense["qkv"], quantized)
    conv_ports = {"x": conv_ports.pop("x1"), **conv_ports}
    filter_name = graph.scope + "_conv_filter"
    graph.input(filter_name, other["conv"].shape, other["conv"])
    conv_ports.update(state=conv_state, filter=filter_name, last_live_row=last_live)

    qkv_w8 = getattr(dense["qkv"], "is_w8a8", False)
    z_fp16 = getattr(dense["z"], "is_fp16", False)
    fuse_z = not z_fp16 and getattr(dense["z"], "is_w8a8", False) == qkv_w8
    if fuse_z:
        z_ports = operands(graph, "output_z", mixed, dense["z"], quantized)
        conv_ports.update(
            z_packed_x2=z_ports["packed_x2"],
            z_bias=z_ports["bias"],
            z_x2_scale=z_ports["x2_scale"],
        )
        z_shape = (rows, CHANNELS)
    else:
        z_shape = (1, 1)

    chunks = rows // 64
    q, next_conv, k, v, z_fused = graph.add_typed(
        "project_conv",
        "W8a8QkvConv1dSiluSplitLocalLM" if qkv_w8 else "W4a8QkvConv1dSiluSplitLocalLM",
        conv_ports,
        {
            "q": ("DT_FLOAT16", (chunks, QK_HEADS, 64, WIDTH)),
            "next_state": graph.specs[conv_state],
            "k": ("DT_FLOAT16", (chunks, QK_HEADS, 64, WIDTH)),
            "v": ("DT_FLOAT16", (chunks, HEADS, 64, WIDTH)),
            "z": ("DT_FLOAT16", z_shape),
        },
        qkv_attributes(graph, qkv_w8, fuse_z, conv_state, last_live),
    )
    recurrent, next_gdn = graph.add_typed(
        "recur_resident",
        "GdnResidentPrefillLocalLM",
        {
            "query": q,
            "key": k,
            "value": v,
            "beta": beta,
            "g": decay,
            "rstate_in": gdn_state,
            "last_live_row": last_live,
        },
        {
            "out": ("DT_FLOAT16", (rows, HEADS, WIDTH)),
            "rstate_out": graph.specs[gdn_state],
        },
        {
            "scale_value": {"f": 1.0 / sqrt(WIDTH)},
            "qk_rms_normalized": {"i": "1"},
        },
    )
    z = (
        z_fused
        if fuse_z
        else append_dense(
            graph,
            "output_z",
            mixed,
            dense["z"],
            quantized,
            last_live=live if z_fp16 else last_live,
        )
    )
    gain = graph.scope + "_output_norm_gain"
    graph.input(gain, (WIDTH,), other["gain"])
    out_w8 = getattr(dense["out"], "is_w8a8", False)
    mode = os.getenv("QWEN4_FUSE_GDN_W8_OUT", "0")
    if mode not in ("0", "1"):
        raise ValueError("QWEN4_FUSE_GDN_W8_OUT must be 0 or 1")
    if mode == "1" and (
        not out_w8
        or live is None
        or (dense["out"].k, dense["out"].n) != (CHANNELS, 2048)
    ):
        raise ValueError(
            "Fused GDN W8 output requires an active row index and W8 [2048, 4096] weights"
        )
    if mode == "1" or (
        not out_w8 and not getattr(dense["out"], "is_fp16", False) and live is not None
    ):
        delta = append_fused_output_projection(
            graph, recurrent, z, gain, parameters.epsilon, dense["out"], live
        )
    else:
        out_live = last_live if out_w8 else live
        out_quantized = append_output_a8(
            graph, recurrent, z, gain, parameters.epsilon, last_live=out_live
        )
        delta = append_dense(
            graph,
            "attention_out",
            None,
            dense["out"],
            out_quantized,
            last_live=out_live,
        )
    updated = graph.update(residual, delta, inject)
    return updated, next_conv, next_gdn, recurrent


def append_wide_gdn(
    graph,
    residual,
    conv,
    gdn,
    last_live,
    parameters,
    dense,
    other,
    *,
    fused_gate=True,
):
    if getattr(graph, "wide_upmix_last_live", None) is None:
        raise ValueError("append_wide_gdn requires wide_upmix_last_live")
    current, conv_bank, gdn_bank, _ = append_prefill_attention(
        graph,
        residual,
        conv,
        gdn,
        last_live,
        parameters,
        dense,
        other,
        live_projection=True,
        fused_gate=fused_gate,
    )
    return current, conv_bank, gdn_bank
