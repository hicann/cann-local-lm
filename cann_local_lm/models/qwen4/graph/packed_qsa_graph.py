# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Share a tiled K8/V8 QSA cache between wide Prefill and narrow Decode."""

import os
import struct
from gated_residual_graph import HIDDEN
from gdn_prefill_layer_graph import reshape
from qsa_cache_graph import append_compression
from qsa_native_graph import (
    GROUP_BUDGET,
    HEAD_WIDTH,
    INDEX_HEADS,
    INDEX_WIDTH,
    KV_HEADS,
    QUERY_HEADS,
    SLOTS,
    append_cube_attention,
    append_select,
)
from qsa_prefill_graph import CAPACITY, append_fold, append_single_launch_fold
from w4a8_graph import (
    GROUP,
    _pack_fp16_prefill_nz64_from_nk,
    append_dense,
    operands,
    projection_constants,
    quantize_rows,
)

CODE_SHAPE = (KV_HEADS, CAPACITY, HEAD_WIDTH)

SCALE_SHAPE = (KV_HEADS, CAPACITY)

VALUE_SHAPE = (1, *CODE_SHAPE)


def append_gate_a8(graph, context, gate, last_live=None):
    ports = {"attention": context, "gate": gate}
    if last_live is not None:
        ports["last_live_row"] = last_live
    return graph.add_typed(
        "context_gate_a8",
        "QsaSigmoidGateQuantLocalLM",
        ports,
        {
            "y": ("DT_INT8", (graph.rows, QUERY_HEADS * HEAD_WIDTH)),
            "scale": ("DT_FLOAT", (graph.rows,)),
        },
    )


def use_gate_projection(graph, weight, last_live):
    switch = os.environ.get("QWEN4_FUSE_QSA_GATE", "0")
    if switch not in ("0", "1"):
        raise ValueError("QWEN4_FUSE_QSA_GATE must be 0 or 1")
    if switch == "0" or not (128 <= graph.rows <= 8192 and graph.rows % 128 == 0):
        return False
    if not getattr(weight, "is_w8a8", False) or (weight.n, weight.k) != (2048, 4096):
        raise ValueError(
            "QsaGateW8a8LiveLocalLM requires the W8A8 [2048,4096] output projection"
        )
    if graph.specs.get(last_live) != ("DT_INT32", (1,)):
        raise ValueError("QsaGateW8a8LiveLocalLM requires last_live_row INT32[1]")
    return True


def append_gate_projection(graph, context, gate, weight, last_live):
    if graph.specs[context] != ("DT_FLOAT16", (graph.rows, 16, 256)) or graph.specs[
        gate
    ] != ("DT_FLOAT16", (graph.rows, 4096)):
        raise ValueError(
            "Invalid QSA attention or gate tensor for fused W8A8 projection"
        )
    packed, bias, scale = projection_constants(graph, "project_out", weight)
    ports = {
        "attention": context,
        "gate": gate,
        "packed_x2": packed,
        "bias": bias,
        "x2_scale": scale,
        "last_live_row": last_live,
    }
    (delta,) = graph.add("project_out", "QsaGateW8a8LiveLocalLM", ports, {"y": HIDDEN})
    return delta


def transpose(graph, role, source, axes):
    name = graph.scope + "_" + role + "_axes"
    dtype, dims = graph.specs[source]
    graph.input(name, (len(axes),), struct.pack(f"<{len(axes)}i", *axes), "DT_INT32")
    (out,) = graph.add_typed(
        role,
        "Transpose",
        {"x": source, "perm": name},
        {"y": (dtype, tuple(dims[axis] for axis in axes))},
    )
    return out


def append_packed_cache(
    graph,
    key,
    value,
    patches,
    codes,
    scales,
    values,
    groups,
    extent,
    last_live=None,
    *,
    index_query=None,
):
    index_ports = {"update": patches, "history": groups, "extent": extent}
    if last_live is not None:
        index_ports["last_live_row"] = last_live
    op = "QsaIndexCacheAppendLocalLM"
    selection = {"valid_tokens": ("DT_INT32", (graph.rows,))}
    if index_query is not None:
        if last_live is None or not 32 <= graph.rows <= 8192 or graph.rows % 32:
            raise ValueError(
                "Index append and selection require live prefill rows aligned to 32"
            )
        op = "QsaIndexAppendTopKPrefillLocalLM"
        index_ports["index_query"] = index_query
        selection = {"mask_bits": ("DT_UINT16", (graph.rows, GROUP_BUDGET))}
    next_groups, valid, kv_range, length = graph.add_typed(
        "write_index",
        op,
        index_ports,
        {
            "groups": graph.specs[groups],
            **selection,
            "kv_range": ("DT_INT32", (3,)),
            "length": ("DT_INT64", (1,)),
        },
        {"rows": {"i": str(graph.rows)}},
    )
    matrix = (KV_HEADS * graph.rows, HEAD_WIDTH)
    key = reshape(graph, "key_update", key, matrix)
    value = reshape(graph, "value_update", value, matrix)
    kv_ports = {
        "key_update": key,
        "value_update": value,
        "draft_value": values,
        "draft_key_codes": codes,
        "draft_key_scales": scales,
        "draft_append": kv_range,
    }
    if last_live is not None:
        kv_ports["last_live_row"] = last_live
    next_values, next_codes, next_scales = graph.add_typed(
        "write_kv",
        "QsaKvCacheAppendLocalLM",
        kv_ports,
        {
            "next_value": graph.specs[values],
            "next_codes": graph.specs[codes],
            "next_scales": graph.specs[scales],
        },
        {"rows": {"i": str(graph.rows)}},
    )
    return (next_codes, next_scales, next_values, next_groups), valid, length


def append_cache_only(
    graph, qsa, residual, cache, tail, rotary, group_rotary, extent, last_live=None
):
    key, value, raw, gain = qsa.project_cache(graph, residual, rotary, last_live)
    patches, checkpoints, _ = append_compression(
        graph, raw, tail, group_rotary, gain, extent, qsa.epsilon, last_live=last_live
    )
    banks, _, _ = append_packed_cache(
        graph, key, value, patches, *cache, extent, last_live=last_live
    )
    return banks, checkpoints


def _append_fused_wide_prefill_attention(
    graph, qsa, residual, cache, tail, rotary, group_rotary, extent, last_live
):
    """Wide prefill W4A8 QSA fusion: 10 launches -> 4 launches with 0 B weight repack."""
    if getattr(graph, "wide_upmix_last_live", None) is not None:
        _, mixed, inject, codes, scale = graph.mix(residual, qsa.hc, output_a8=True)
        quantized = (codes, scale)
    else:
        _, mixed, inject = graph.mix(residual, qsa.hc)
        quantized = quantize_rows(graph, "attention_input", mixed, HIDDEN)

    q_gain, k_gain, iq_gain, ik_gain = tuple(
        graph.scope + "_" + role for role in ("q_gain", "k_gain", "iq_gain", "ik_gain")
    )
    for name, gain in zip((q_gain, k_gain, iq_gain, ik_gain), qsa.gains, strict=True):
        graph.input(name, gain.shape, gain)

    # Op 1: project_query + Q RMSNorm + 64-dim RoPE + Split(query, gate)
    q_ops = operands(graph, "project_query", mixed, qsa.weights["query"], quantized)
    query, gate = graph.add_typed(
        "project_query_norm_rope",
        "W4a8QsaQGateNormRopeLocalLM",
        {
            "x": q_ops["x1"],
            "packed_x2": q_ops["packed_x2"],
            "bias": q_ops["bias"],
            "x1_scale": q_ops["x1_scale"],
            "x2_scale": q_ops["x2_scale"],
            "rotary": rotary,
            "query_gain": q_gain,
            "last_live_row": last_live,
        },
        {
            "query": ("DT_FLOAT16", (graph.rows, QUERY_HEADS, HEAD_WIDTH)),
            "gate": ("DT_FLOAT16", (graph.rows, QUERY_HEADS * HEAD_WIDTH)),
        },
        {"epsilon": {"f": qsa.epsilon}},
    )

    codes_c, scales_c, values_c, groups_c = cache

    # Op 2: project_key + project_value + K RMSNorm + RoPE + K8/V8 quant + KV cache append
    k_ops = operands(graph, "project_key", mixed, qsa.weights["key"], quantized)
    v_ops = operands(graph, "project_value", mixed, qsa.weights["value"], quantized)
    fresh_key, fresh_value, next_values, next_codes, next_scales = graph.add_typed(
        "write_kv",
        "W4a8QsaKvNormRopeAppendLocalLM",
        {
            "x": k_ops["x1"],
            "weight_k": k_ops["packed_x2"],
            "bias_k": k_ops["bias"],
            "x1_scale": k_ops["x1_scale"],
            "x2_scale_k": k_ops["x2_scale"],
            "weight_v": v_ops["packed_x2"],
            "bias_v": v_ops["bias"],
            "x2_scale_v": v_ops["x2_scale"],
            "rotary": rotary,
            "key_gain": k_gain,
            "draft_value": values_c,
            "draft_key_codes": codes_c,
            "draft_key_scales": scales_c,
            "extent": extent,
            "last_live_row": last_live,
        },
        {
            "fresh_key": ("DT_FLOAT16", (KV_HEADS, graph.rows, HEAD_WIDTH)),
            "fresh_value": ("DT_FLOAT16", (KV_HEADS, graph.rows, HEAD_WIDTH)),
            "next_value": graph.specs[values_c],
            "next_codes": graph.specs[codes_c],
            "next_scales": graph.specs[scales_c],
        },
        {"epsilon": {"f": qsa.epsilon}},
    )

    # Op 3: project_index (N=768 skipping padded 640..767 at runtime, 0 B repack) + IdxQ/IdxK prep + history append
    idx_w = qsa.weights["index"]
    idx_w_name = graph.scope + "_project_index_fp16_nz64"
    graph.input(
        idx_w_name,
        (idx_w.k, idx_w.n),
        _pack_fp16_prefill_nz64_from_nk(idx_w.packed, idx_w.n, idx_w.k),
        "DT_FLOAT16",
    )
    next_groups, index_query, checkpoints, valid, _kv_range, length = graph.add_typed(
        "write_index",
        "Fp16QsaIdxPrepAppendLocalLM",
        {
            "x": mixed,
            "weight": idx_w_name,
            "rotary": rotary,
            "index_query_gain": iq_gain,
            "tail": tail,
            "group_rotary": group_rotary,
            "index_key_gain": ik_gain,
            "history": groups_c,
            "extent": extent,
            "last_live_row": last_live,
        },
        {
            "groups": graph.specs[groups_c],
            "index_query": ("DT_FLOAT16", (graph.rows * INDEX_HEADS, INDEX_WIDTH)),
            "tail_checkpoints": ("DT_FLOAT16", (5, 4, INDEX_WIDTH)),
            "valid_tokens": ("DT_INT32", (graph.rows,)),
            "kv_range": ("DT_INT32", (3,)),
            "length": ("DT_INT64", (1,)),
        },
        {"epsilon": {"f": qsa.epsilon}},
    )

    banks = (next_codes, next_scales, next_values, next_groups)
    indices = append_select(
        graph,
        index_query,
        next_groups,
        valid,
        group_bits=True,
        last_live=last_live,
        compact_ids=True,
    )
    context = append_single_launch_fold(
        graph,
        query,
        next_codes,
        next_scales,
        next_values,
        indices,
        length,
        extent,
        fresh_key=fresh_key,
        fresh_value=fresh_value,
    )

    # Op 4: QsaSigmoidGateQuant + project_out W4A8 fused (0 B repack)
    out_w = qsa.weights["out"]
    out_prefix = graph.scope + "_project_out"
    out_packed, out_bias, out_scales = (
        out_prefix + "_weight",
        out_prefix + "_bias",
        out_prefix + "_group_scales",
    )
    graph.input(out_packed, (out_w.n, out_w.k // 2), out_w.packed, "DT_INT8")
    graph.input(out_bias, (out_w.n,), bytes(out_w.n * 2))
    graph.input(out_scales, (out_w.k // GROUP, out_w.n), out_w.scales, "DT_UINT64")
    (delta,) = graph.add_typed(
        "project_out",
        "QsaOutFusedW4a8LocalLM",
        {
            "attention": context,
            "gate": gate,
            "packed_x2": out_packed,
            "bias": out_bias,
            "x2_scale": out_scales,
            "last_live_row": last_live,
        },
        {"y": ("DT_FLOAT16", (graph.rows, HIDDEN))},
    )
    return graph.update(residual, delta, inject), banks, checkpoints


def _append_fused_decode_attention(
    graph, qsa, residual, cache, tail, rotary, group_rotary, extent
):
    """Narrow decode QSA fusion (rows = 1..4): 7 launches -> 3 launches (IndexFused + KvAppend + SparseAttnGate)."""
    (query, key, value, gate, index_query, raw), group_gain, inject = qsa.project_graph(
        graph, residual, rotary, last_live=None
    )
    codes, scales, values, groups = cache
    next_groups, indices, checkpoints, kv_range = graph.add_typed(
        "write_index",
        "QsaIndexTopkDecodeFusedLocalLM",
        {
            "index_query": index_query,
            "raw": raw,
            "tail": tail,
            "group_rotary": group_rotary,
            "gain": group_gain,
            "history": groups,
            "extent": extent,
        },
        {
            "groups": graph.specs[groups],
            "indices": ("DT_INT32", (graph.rows, SLOTS)),
            "tail_checkpoints": ("DT_FLOAT16", (5, 4, INDEX_WIDTH)),
            "kv_range": ("DT_INT32", (3,)),
        },
        {"epsilon": {"f": qsa.epsilon}},
    )
    matrix = (KV_HEADS * graph.rows, HEAD_WIDTH)
    key_m = reshape(graph, "key_update", key, matrix)
    value_m = reshape(graph, "value_update", value, matrix)
    next_values, next_codes, next_scales = graph.add_typed(
        "write_kv",
        "QsaKvCacheAppendLocalLM",
        {
            "key_update": key_m,
            "value_update": value_m,
            "draft_value": values,
            "draft_key_codes": codes,
            "draft_key_scales": scales,
            "draft_append": kv_range,
        },
        {
            "next_value": graph.specs[values],
            "next_codes": graph.specs[codes],
            "next_scales": graph.specs[scales],
        },
        {"rows": {"i": str(graph.rows)}},
    )
    banks = (next_codes, next_scales, next_values, next_groups)
    emit_a8 = not getattr(qsa.weights["out"], "is_fp16", False)
    y_dtype = "DT_INT8" if emit_a8 else "DT_FLOAT16"
    y_out, y_scale = graph.add_typed(
        "sparse_attn",
        "QsaSparseAttnDecodeLocalLM",
        {
            "query": query,
            "codes": next_codes,
            "scales": next_scales,
            "value": next_values,
            "gate": gate,
            "indices": indices,
        },
        {
            "y": (y_dtype, (graph.rows, QUERY_HEADS * HEAD_WIDTH)),
            "scale": ("DT_FLOAT", (graph.rows,)),
        },
        {"emit_a8": {"i": "1" if emit_a8 else "0"}},
    )
    if emit_a8:
        delta = append_dense(
            graph, "project_out", None, qsa.weights["out"], (y_out, y_scale)
        )
    else:
        delta = append_dense(graph, "project_out", y_out, qsa.weights["out"])
    return graph.update(residual, delta, inject), banks, checkpoints


def _prefill_enabled(name, graph, qsa):
    flag = os.environ.get(name, "0")
    if flag not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1")
    if flag == "0":
        return False
    if not getattr(qsa.weights["query"], "is_w8a8", False) or not getattr(
        qsa.weights["index"], "is_fp16", False
    ):
        raise ValueError(f"{name} requires W8A8 QSA and FP16 index projection")
    if not 32 <= graph.rows <= 8192 or graph.rows % 32:
        raise ValueError(f"{name} requires prefill rows aligned to 32 in [32, 8192]")
    return True


def append_attention(
    graph, qsa, residual, cache, tail, rotary, group_rotary, extent, last_live=None
):
    wide_prefill = last_live is not None
    fuse_gate = use_gate_projection(graph, qsa.weights["out"], last_live)
    fuse_index = wide_prefill and _prefill_enabled(
        "CANN_LM_QSA_PREFILL_APPEND_TOPK", graph, qsa
    )
    fuse_prepare = wide_prefill and _prefill_enabled(
        "CANN_LM_QSA_PREFILL_PREPARE_COMPRESS", graph, qsa
    )
    fused_wide_qsa = (
        wide_prefill
        and 64 <= graph.rows <= 8192
        and graph.rows % 64 == 0
        and all(
            not getattr(qsa.weights[role], "is_fp16", False)
            and not getattr(qsa.weights[role], "is_w8a8", False)
            for role in ("query", "key", "value", "out")
        )
        and getattr(qsa.weights["index"], "is_fp16", False)
    )
    if fused_wide_qsa:
        return _append_fused_wide_prefill_attention(
            graph, qsa, residual, cache, tail, rotary, group_rotary, extent, last_live
        )
    if not wide_prefill and 1 <= graph.rows <= 4:
        return _append_fused_decode_attention(
            graph, qsa, residual, cache, tail, rotary, group_rotary, extent
        )

    if fuse_prepare:
        prepared, _, inject = qsa.project_graph(
            graph,
            residual,
            rotary,
            last_live,
            compression=(tail, group_rotary, extent, last_live),
        )
        query, key, value, gate, index_query, patches, checkpoints, _ = prepared
    else:
        (query, key, value, gate, index_query, raw), group_gain, inject = (
            qsa.project_graph(graph, residual, rotary, last_live)
        )
        patches, checkpoints, _ = append_compression(
            graph,
            raw,
            tail,
            group_rotary,
            group_gain,
            extent,
            qsa.epsilon,
            last_live=last_live,
        )
    banks, selection, length = append_packed_cache(
        graph,
        key,
        value,
        patches,
        *cache,
        extent,
        last_live=last_live,
        index_query=index_query if fuse_index else None,
    )
    codes, scales, values, groups = banks
    indices = (
        selection
        if fuse_index
        else append_select(
            graph,
            index_query,
            groups,
            selection,
            group_bits=wide_prefill,
            last_live=last_live,
            compact_ids=wide_prefill,
        )
    )
    if not wide_prefill:
        context = append_cube_attention(
            graph, query, codes, values, indices, scales=scales
        )
    else:
        context = append_single_launch_fold(
            graph,
            query,
            codes,
            scales,
            values,
            indices,
            length,
            extent,
            fresh_key=key,
            fresh_value=value,
        )
    if fuse_gate:
        delta = append_gate_projection(
            graph, context, gate, qsa.weights["out"], last_live
        )
    elif not getattr(qsa.weights["out"], "is_fp16", False):
        quantized = append_gate_a8(graph, context, gate, last_live=last_live)
        delta = append_dense(
            graph,
            "project_out",
            None,
            qsa.weights["out"],
            quantized,
            last_live=last_live,
        )
    else:
        (activated,) = graph.add(
            "context_gate",
            "QsaSigmoidGateLocalLM",
            {"attention": context, "gate": gate},
            {"y": QUERY_HEADS * HEAD_WIDTH},
        )
        delta = append_dense(
            graph, "project_out", activated, qsa.weights["out"], last_live=last_live
        )
    return graph.update(residual, delta, inject), banks, checkpoints
