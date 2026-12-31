# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Build a Qwen4 GDN attention sublayer with quantized projections and committed state."""

from math import sqrt
import os
import struct
import torch
from export_gated_residual import GatedResidual, checkpoint_tensor
from gated_residual_graph import HIDDEN, pack_fp16_prefill_nz64
from w4a8_graph import append_dense, make_w4_weight, operands, quantize_rows

HEADS, WIDTH, SLOTS = 32, 128, 4

CHANNELS = HEADS * WIDTH

PACKED = 2 * CHANNELS

GDN_STATE = (SLOTS, HEADS, WIDTH, WIDTH)

CONV_STATE = (SLOTS, PACKED, 4)

LAYER = "model.language_model.layers.0."


def append_delta_gate(graph, mixed, other, *, fused=False, last_live=None):
    if fused:
        a = b = graph.projection(
            "decay_and_gain", mixed, torch.cat((other["a"], other["b"]), dim=0)
        )
    else:
        a = graph.projection("decay_a", mixed, other["a"])
        b = graph.projection("gain_b", mixed, other["b"])
    bias, negative = (graph.scope + "_" + key for key in ("dt_bias", "negative_a"))
    graph.input(bias, (HEADS,), other["bias"], "DT_FLOAT")
    graph.input(negative, (HEADS,), other["negative_a"], "DT_FLOAT")
    ports = {"a": a, "b": b, "dt_bias": bias, "negative_a": negative}
    if last_live is not None:
        ports["last_live_row"] = last_live
    return graph.add_typed(
        "delta_gate",
        "GdnGateBetaDecayLocalLM",
        ports,
        {
            "beta": ("DT_FLOAT16", (graph.rows, HEADS)),
            "g": ("DT_FLOAT", (graph.rows, HEADS)),
        },
    )


def append_output_projection(graph, recurrent, z, gain, epsilon, weight):
    attrs = {"epsilon": {"f": epsilon}}
    inputs = {"recurrent": recurrent, "z": z, "gain": gain}
    if not getattr(weight, "is_fp16", False) and (
        1 <= graph.rows <= 4 or (graph.rows >= 128 and graph.rows % 128 == 0)
    ):
        quantized = graph.add_typed(
            "output_a8",
            "GdnRmsNormSiluMulQuantLocalLM",
            inputs,
            {
                "y": ("DT_INT8", (graph.rows, CHANNELS)),
                "scale": ("DT_FLOAT", (graph.rows,)),
            },
            attrs,
        )
    else:
        (activated,) = graph.add(
            "output_gate",
            "GdnRmsNormSiluMulLocalLM",
            inputs,
            {"activation": CHANNELS},
            attrs,
        )
        quantized = quantize_rows(graph, "attention_out", activated, CHANNELS)
    delta = append_dense(graph, "attention_out", None, weight, quantized)
    return delta, *quantized


def append_attention(
    graph,
    parameters,
    dense,
    other,
    *,
    residual="residual",
    conv_history="conv_history",
    gdn_history="gdn_history",
    slot="committed_slot",
    length=None,
    fused_gate=False,
    share_input_a8=False,
):
    rows = graph.rows
    mode = os.getenv("QWEN4_FUSE_GDN_Z", "0")
    if mode not in ("0", "1"):
        raise ValueError("QWEN4_FUSE_GDN_Z must be 0 or 1")
    fuse_z = mode == "1"
    if fuse_z:
        if not (fused_gate and share_input_a8 and 1 <= rows <= SLOTS) or getattr(
            dense["out"], "is_fp16", False
        ):
            raise ValueError(
                "Fused GDN Z requires narrow combined gates, shared A8 input and quantized output"
            )
        weight = dense["z"]
        if not getattr(weight, "is_w8a8", False) or (weight.n, weight.k) != (
            CHANNELS,
            HIDDEN,
        ):
            raise ValueError("Fused GDN Z requires W8 [4096, 2048] weights")
        for key in ("a", "b"):
            if other[key].shape != (HEADS, HIDDEN) or other[key].dtype != torch.float16:
                raise ValueError("Fused GDN Z requires FP16 [32, 2048] gate matrices")
    _, mixed, gates = graph.mix(residual, parameters)
    mixed_a8 = (
        quantize_rows(graph, "attention_input", mixed, HIDDEN)
        if share_input_a8
        else None
    )
    conv_filter = graph.scope + "_conv_filter"
    graph.input(conv_filter, other["conv"].shape, other["conv"])
    qkv_ports = operands(graph, "qkv_conv", mixed, dense["qkv"], mixed_a8)
    qkv_ports.update(state=conv_history, filter=conv_filter, committed_slot=slot)
    qkv, next_conv = graph.add_typed(
        "qkv_conv",
        "W8a8QkvConv1dDecodeLocalLM"
        if getattr(dense["qkv"], "is_w8a8", False)
        else "W4a8QkvConv1dDecodeLocalLM",
        qkv_ports,
        {
            "y": ("DT_FLOAT16", (1, rows, PACKED)),
            "next_state": ("DT_FLOAT16", CONV_STATE),
        },
    )
    if length is None:
        length = graph.scope + "_actual_seq_lengths"
        graph.input(length, (1,), struct.pack("<i", rows), "DT_INT32")
    if fuse_z:
        if graph.specs[mixed] != ("DT_FLOAT16", (rows, HIDDEN)):
            raise ValueError("Fused GDN Z requires FP16 mixed input with 2048 columns")
        z_ports = operands(graph, "output_z", mixed, dense["z"], mixed_a8)
    else:
        z = append_dense(graph, "output_z", mixed, dense["z"], mixed_a8)
    out_gain = graph.scope + "_out_norm_gain"
    graph.input(out_gain, (WIDTH,), other["gain"])
    if 1 <= rows <= 4 and not getattr(dense["out"], "is_fp16", False):
        if fuse_z:
            a = mixed
            b = graph.scope + "_decay_and_gain_weight"
            gate = torch.cat((other["a"], other["b"]), dim=0)
            graph.input(b, (HIDDEN, 2 * HEADS), pack_fp16_prefill_nz64(gate.T))
        elif fused_gate:
            a = b = graph.projection(
                "decay_and_gain", mixed, torch.cat((other["a"], other["b"]), dim=0)
            )
        else:
            a = graph.projection("decay_a", mixed, other["a"])
            b = graph.projection("gain_b", mixed, other["b"])
        bias, negative = (graph.scope + "_" + key for key in ("dt_bias", "negative_a"))
        graph.input(bias, (HEADS,), other["bias"], "DT_FLOAT")
        graph.input(negative, (HEADS,), other["negative_a"], "DT_FLOAT")
        if fuse_z:
            tail = {
                "z_x": z_ports["x1"],
                "out_gain": out_gain,
                "z_packed_x2": z_ports["packed_x2"],
                "z_bias": z_ports["bias"],
                "z_x1_scale": z_ports["x1_scale"],
                "z_x2_scale": z_ports["x2_scale"],
            }
        else:
            tail = {"z": z, "out_gain": out_gain}
        y_a8, y_scale, next_gdn = graph.add_typed(
            "gdn_core_fused",
            "GdnRecurrentZW8a8LocalLM" if fuse_z else "GdnRecurrentFusedLocalLM",
            {
                "packed_qkv": qkv,
                "a": a,
                "b": b,
                "dt_bias": bias,
                "negative_a": negative,
                "initial_state": gdn_history,
                "actual_seq_lengths": length,
                "committed_slot": slot,
                **tail,
            },
            {
                "y_a8": ("DT_INT8", (rows, CHANNELS)),
                "y_scale": ("DT_FLOAT", (rows,)),
                "final_state": ("DT_FLOAT", GDN_STATE),
            },
            {
                "scale_value": {"f": 1.0 / sqrt(WIDTH)},
                "epsilon": {"f": parameters.epsilon},
            },
        )
        delta = append_dense(
            graph, "attention_out", None, dense["out"], (y_a8, y_scale)
        )
        updated = graph.update(residual, delta, gates)
        return updated, next_conv, next_gdn, y_a8, mixed

    l2_gain = graph.scope + "_l2_gain"
    graph.input(l2_gain, (WIDTH,), torch.ones((WIDTH,), dtype=torch.float16))
    shape = ("DT_FLOAT16", (rows, HEADS, WIDTH))
    query, key, value = graph.add_typed(
        "qkv_prep",
        "GdnQkvSplitL2NormLocalLM",
        {"packed": qkv, "gain": l2_gain},
        {"q": shape, "k": shape, "v": shape},
    )
    beta, decay = append_delta_gate(graph, mixed, other, fused=fused_gate)
    recurrence_inputs = {
        "query": query,
        "key": key,
        "value": value,
        "beta": beta,
        "initial_state": gdn_history,
        "actual_seq_lengths": length,
        "g": decay,
        "committed_slot": slot,
    }
    scale = {"scale_value": {"f": 1.0 / sqrt(WIDTH)}}
    recur, next_gdn = graph.add_typed(
        "recur",
        "GdnRecurrentFp32LocalLM",
        recurrence_inputs,
        {"out": shape, "final_state": ("DT_FLOAT", GDN_STATE)},
        scale,
    )
    delta, _, _ = append_output_projection(
        graph, recur, z, out_gain, parameters.epsilon, dense["out"]
    )
    updated = graph.update(residual, delta, gates)
    return updated, next_conv, next_gdn, recur, mixed


def load_layer(checkpoint, quantize, pack, prefix=LAYER):
    def weight(name, shape):
        return checkpoint_tensor(
            checkpoint, prefix + "linear_attn." + name, shape, torch.float16
        )

    parameters = GatedResidual(
        checkpoint, prefix + "attn_hyper_connection.", torch.float16
    ).eval()
    dense = {}
    for role, name, shape in (
        ("qkv", "in_proj_qkv.weight", (PACKED, HIDDEN)),
        ("z", "in_proj_z.weight", (CHANNELS, HIDDEN)),
        ("out", "out_proj.weight", (HIDDEN, CHANNELS)),
    ):
        full_name = prefix + "linear_attn." + name
        dense[role] = make_w4_weight(
            checkpoint, full_name, lambda n=name, s=shape: weight(n, s), quantize, pack
        )
    other = {
        "conv": weight("conv1d.weight", (PACKED, 1, 4)),
        "a": weight("in_proj_a.weight", (HEADS, HIDDEN)),
        "b": weight("in_proj_b.weight", (HEADS, HIDDEN)),
        "bias": weight("dt_bias", (HEADS,)).float(),
        "negative_a": -weight("A_log", (HEADS,)).float().exp(),
        "gain": weight("norm.weight", (WIDTH,)),
    }
    return parameters, dense, other
