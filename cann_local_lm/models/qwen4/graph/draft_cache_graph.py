# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Prime or refresh authoritative MTP keys from target residual/token pairs."""

from gated_residual_graph import (
    ALIGNED_GATES,
    HIDDEN,
    RANK,
    RESIDUAL,
    STREAMS,
    pack_w_down_nz,
    pack_w_up_ninner_fp16,
)
from packed_qsa_graph import append_cache_only, append_packed_cache
from qsa_cache_graph import append_compression
from qsa_native_graph import (
    COMPRESS,
    HEAD_WIDTH,
    INDEX_HEADS,
    INDEX_WIDTH,
    KV_HEADS,
    join_matrices,
)
from qsa_prefill_graph import CAPACITY, kv_cache_shapes
from w4a8_graph import append_dense, quantize_rows

_DRAFT_PANEL_ROWS = 2048
_MIN_INDEX_PROJ_N = (
    INDEX_HEADS + 1
) * INDEX_WIDTH  # 640 (512 index_q + 128 index_k; padded to 768)


def _can_fuse_draft_kv_proj(graph, qsa):
    if not (
        graph.scope.startswith("draft_prefill")
        and 64 <= graph.rows <= 8192
        and graph.rows % 64 == 0
    ):
        return False
    w_k, w_v, w_i = qsa.weights["key"], qsa.weights["value"], qsa.weights["index"]
    if not (
        getattr(w_k, "is_fp16", False)
        and getattr(w_v, "is_fp16", False)
        and getattr(w_i, "is_fp16", False)
    ):
        return False
    return (
        w_k.k == HIDDEN
        and w_v.k == HIDDEN
        and w_i.k == HIDDEN
        and w_k.n == KV_HEADS * HEAD_WIDTH
        and w_v.n == KV_HEADS * HEAD_WIDTH
        and _MIN_INDEX_PROJ_N <= w_i.n <= 1024
        and w_i.n % 16 == 0
    )


def _project_from_mixed_live(graph, qsa, mixed, quantized, rotary, last_live):
    kgain, igain = graph.scope + "_k_gain", graph.scope + "_ik_gain"
    for name, gain in ((kgain, qsa.gains[1]), (igain, qsa.gains[3])):
        graph.input(name, gain.shape, gain)
    shape = ("DT_FLOAT16", (KV_HEADS, graph.rows, HEAD_WIDTH))

    if _can_fuse_draft_kv_proj(graph, qsa):
        # Zero-repack shared ND [N, K] weights (identical bytes/names to verify_s4 & mtp_draft).
        # Fuses K/V/Index[512:640] projections + QsaKvRmsNormRope into 1 launch, skipping unused
        # index_q (0..511) and zero-pad (640..767) columns and eliminating 3 intermediate buffers.
        w_names = {}
        for role in ("key", "value", "index"):
            weight = qsa.weights[role]
            w_name = graph.scope + "_project_" + role + "_fp16_weight"
            graph.input(w_name, (weight.n, weight.k), weight.packed, "DT_FLOAT16")
            w_names[role] = w_name
        ports = {
            "mixed": mixed,
            "k_weight": w_names["key"],
            "v_weight": w_names["value"],
            "index_weight": w_names["index"],
            "rotary": rotary,
            "key_gain": kgain,
        }
        if last_live is not None:
            ports["last_live_row"] = last_live
        key, value, raw = graph.add_typed(
            "prepare_kv",
            "MtpQsaKvProjRopeLocalLM",
            ports,
            {
                "key": shape,
                "value": shape,
                "index_key_raw": ("DT_FLOAT16", (graph.rows, INDEX_WIDTH)),
            },
            {"epsilon": {"f": qsa.epsilon}},
        )
        return key, value, raw, igain

    key, value, index = (
        append_dense(
            graph,
            "project_" + role,
            mixed,
            qsa.weights[role],
            quantized,
            last_live=last_live,
        )
        for role in ("key", "value", "index")
    )
    key, value, raw = graph.add_typed(
        "prepare_kv",
        "QsaKvRmsNormRopeLocalLM",
        {
            "k_projection": key,
            "v_projection": value,
            "index_projection": index,
            "rotary": rotary,
            "key_gain": kgain,
            "last_live_row": last_live,
        },
        {
            "key": shape,
            "value": shape,
            "index_key_raw": ("DT_FLOAT16", (graph.rows, INDEX_WIDTH)),
        },
        {"epsilon": {"f": qsa.epsilon}},
    )
    return key, value, raw, igain


def _project_cache_live(graph, qsa, residual, rotary, last_live):
    use_wide_hc = (
        getattr(graph, "wide_upmix_last_live", None) is not None
        and getattr(qsa.hc, "inject", None) is not None
        and graph.rows >= 64
        and graph.rows % 64 == 0
    )
    needs_a8 = any(
        not getattr(qsa.weights[role], "is_fp16", False)
        for role in ("key", "value", "index")
    )
    if use_wide_hc:
        if needs_a8:
            _, mixed, _, codes, scale = graph.mix(residual, qsa.hc, output_a8=True)
            quantized = (codes, scale)
        else:
            _, mixed, _ = graph.mix(residual, qsa.hc)
            quantized = None
    else:
        _, mixed, _ = graph.mix(residual, qsa.hc, include_injection=False)
        quantized = (
            quantize_rows(graph, "cache_input", mixed, HIDDEN) if needs_a8 else None
        )
    return _project_from_mixed_live(graph, qsa, mixed, quantized, rotary, last_live)


def _join_typed_axis0(graph, role, tensors, shape, dtype):
    if len(tensors) == 1:
        return tensors[0]
    (joined,) = graph.add_typed(
        role,
        "ConcatD",
        {f"x{i}": entry for i, entry in enumerate(tensors)},
        {"y": (dtype, shape)},
        {"N": {"i": str(len(tensors))}, "concat_dim": {"i": "0"}},
    )
    return joined


def _append_panel_streamed_draft_mix(
    graph,
    projection,
    qsa,
    residual,
    tokens,
    last_live,
    *,
    previous_residual=None,
    shift_mode=None,
    last_target_row=None,
):
    """Stream wide draft_prefill (e.g. rows=8192) in 2048-row panels through fused
    MtpDualRmsNormMatmulLocalLM (Dual RMSNorm + draft_hidden + draft_token + ResidualAdd)
    followed by HC down_inject/mix.

    Benefits:
      - Eliminates ~640 MiB/ch of intermediate norm_hidden/norm_embed/proj_hidden/proj_embed
        DDR traffic and cuts 16 unfused projection/norm/add launches to 4 (s8192) or 1 (<=2048),
      - Reduces GE-planned peak internal FM RAM vs baseline (196.07 MiB vs 224.01 MiB, -27.94 MiB; 2x4096=260.13 MiB, 1x8192=388.25 MiB),
      - Shares every projection/HC weight tensor once (0 B weight repack vs verify_s4/mtp_draft),
      - Emits exact per-panel panel_last_live (panelLive - 1) so HC down_inject/mix never
        over-compute padded rows on small chunks (e.g. s128/s256) and skip dead panels cleanly,
      - Emits zero StridedSlice ops on (32768, 2048) for full AIR compatibility,
      - Optionally shifts residual/embedding on NPU and exports the 16 KiB last_residual.
    """
    prefix = graph.scope
    h_gain = prefix + "_hidden_gain"
    e_gain = prefix + "_embedding_gain"
    graph.input(h_gain, projection.hidden_gain.shape, projection.hidden_gain)
    graph.input(e_gain, projection.embedding_gain.shape, projection.embedding_gain)

    hidden_w = prefix + "_draft_hidden_fp16_weight"
    token_w = prefix + "_draft_token_fp16_weight"
    graph.input(
        hidden_w,
        (projection.hidden_proj.n, projection.hidden_proj.k),
        projection.hidden_proj.packed,
        "DT_FLOAT16",
    )
    graph.input(
        token_w,
        (projection.embedding_proj.n, projection.embedding_proj.k),
        projection.embedding_proj.packed,
        "DT_FLOAT16",
    )

    hc_gain = prefix + "_norm_gain"
    hc_down_name = prefix + "_down_nz_weight"
    hc_up_name = prefix + "_up_nz_weight"
    graph.input(hc_gain, qsa.hc.norm.shape, qsa.hc.norm)
    w_down = pack_w_down_nz(qsa.hc.down, qsa.hc.inject)
    graph.input(hc_down_name, w_down.shape, w_down.tobytes())
    w_up = pack_w_up_ninner_fp16(qsa.hc.up)
    graph.input(hc_up_name, w_up.shape, w_up.tobytes())

    needs_a8 = any(
        not getattr(qsa.weights[role], "is_fp16", False)
        for role in ("key", "value", "index")
    )
    panel_rows = _DRAFT_PANEL_ROWS if graph.rows > _DRAFT_PANEL_ROWS else graph.rows

    mixed_panels = []
    codes_panels = []
    scale_panels = []
    last_residual_out = None

    for panel_idx, offset in enumerate(range(0, graph.rows, panel_rows)):
        p_rows = min(panel_rows, graph.rows - offset)
        tag = f"_p{panel_idx}" if graph.rows > panel_rows else ""

        fused_inputs = {
            "residual": residual,
            "embedding": tokens,
            "hidden_gain": h_gain,
            "embedding_gain": e_gain,
            "hidden_weight": hidden_w,
            "token_weight": token_w,
            "last_live_row": last_live,
        }
        if previous_residual is not None:
            fused_inputs["previous_residual"] = previous_residual
        if shift_mode is not None:
            fused_inputs["shift_mode"] = shift_mode

        embedded_p, panel_live_p = graph.add_typed(
            "draft_input" + tag,
            "MtpDualRmsNormMatmulLocalLM",
            fused_inputs,
            {
                "embedded": ("DT_FLOAT16", (p_rows, RESIDUAL)),
                "panel_last_live": ("DT_INT32", (1,)),
            },
            {
                "epsilon": {"f": projection.epsilon},
                "row_offset": {"i": str(offset)},
                "panel_rows": {"i": str(p_rows)},
            },
        )
        _, normalized_p, activation_p, _ = graph.add_typed(
            "down_inject" + tag,
            "MhcAddRmsNormDownInjectLocalLM",
            {
                "residual": embedded_p,
                "gain": hc_gain,
                "w_down": hc_down_name,
                "last_live_row": panel_live_p,
            },
            {
                "updated": ("DT_FLOAT16", (1, 1)),
                "normalized": ("DT_FLOAT16", (p_rows, RESIDUAL)),
                "hc_act": ("DT_FLOAT16", (p_rows, RANK)),
                "post_gates": ("DT_FLOAT16", (p_rows, ALIGNED_GATES)),
            },
            {"epsilon": {"f": qsa.hc.epsilon}, "has_residual": {"i": "0"}},
        )
        mixed_p, codes_p, scale_p = graph.add_typed(
            "mix" + tag,
            "MhcUpMixNzQuantLocalLM",
            {
                "normalized": normalized_p,
                "hc_act": activation_p,
                "w_up": hc_up_name,
                "last_live_row": panel_live_p,
            },
            {
                "mixed": ("DT_FLOAT16", (p_rows, HIDDEN)),
                "codes": ("DT_INT8", (p_rows, HIDDEN)),
                "scale": ("DT_FLOAT", (p_rows,)),
            },
            {"emit_a8": {"i": "1" if needs_a8 else "0"}},
        )
        mixed_panels.append(mixed_p)
        if needs_a8:
            codes_panels.append(codes_p)
            scale_panels.append(scale_p)

    mixed = (
        mixed_panels[0]
        if len(mixed_panels) == 1
        else join_matrices(
            graph, "join_draft_mixed", mixed_panels, (graph.rows, HIDDEN)
        )
    )
    quantized = None
    if needs_a8:
        codes = _join_typed_axis0(
            graph, "join_draft_codes", codes_panels, (graph.rows, HIDDEN), "DT_INT8"
        )
        scales = _join_typed_axis0(
            graph, "join_draft_scales", scale_panels, (graph.rows,), "DT_FLOAT"
        )
        quantized = (codes, scales)
    if last_target_row is not None:
        (last_residual_out,) = graph.add_typed(
            "pick_last_target_residual",
            "GatherLocalLM",
            {"x": residual, "indices": last_target_row},
            {"y": ("DT_FLOAT16", (1, RESIDUAL))},
        )
    return mixed, quantized, last_residual_out


def append_draft_cache(
    graph,
    projection,
    qsa,
    residual,
    tokens,
    banks,
    tail,
    rotary,
    group_rotary,
    extent,
    last_live=None,
    *,
    previous_residual=None,
    shift_mode=None,
    last_target_row=None,
):
    use_panel_stream = (
        last_live is not None
        and getattr(graph, "wide_upmix_last_live", None) is not None
        and getattr(qsa.hc, "inject", None) is not None
        and graph.rows >= 64
        and graph.rows % 64 == 0
        and (
            graph.rows > _DRAFT_PANEL_ROWS
            or previous_residual is not None
            or shift_mode is not None
            or last_target_row is not None
        )
    )
    if use_panel_stream:
        mixed, quantized, last_residual_out = _append_panel_streamed_draft_mix(
            graph,
            projection,
            qsa,
            residual,
            tokens,
            last_live,
            previous_residual=previous_residual,
            shift_mode=shift_mode,
            last_target_row=last_target_row,
        )
        key, value, raw, gain = _project_from_mixed_live(
            graph, qsa, mixed, quantized, rotary, last_live
        )
        patches, checkpoints, _ = append_compression(
            graph,
            raw,
            tail,
            group_rotary,
            gain,
            extent,
            qsa.epsilon,
            last_live=last_live,
        )
        next_banks, _, _ = append_packed_cache(
            graph, key, value, patches, *banks, extent, last_live=last_live
        )
        if last_target_row is not None:
            return next_banks, checkpoints, last_residual_out
        return next_banks, checkpoints

    embedded, _, _ = projection.append(graph, residual, tokens, last_live=last_live)
    if last_live is None:
        return append_cache_only(
            graph, qsa, embedded, banks, tail, rotary, group_rotary, extent, last_live
        )
    key, value, raw, gain = _project_cache_live(graph, qsa, embedded, rotary, last_live)
    patches, checkpoints, _ = append_compression(
        graph, raw, tail, group_rotary, gain, extent, qsa.epsilon, last_live=last_live
    )
    next_banks, _, _ = append_packed_cache(
        graph, key, value, patches, *banks, extent, last_live=last_live
    )
    return next_banks, checkpoints


def add_cache_inputs(graph, context=CAPACITY):
    graph.input("draft_rope", (graph.rows, 128))
    graph.input("draft_group_rope", ((graph.rows + COMPRESS - 1) // COMPRESS, 128))
    graph.input("draft_extent", (2,), dtype="DT_INT32")
    graph.input("draft_tail", (COMPRESS, INDEX_WIDTH))
    names = ("draft_key", "draft_scale", "draft_value", "draft_index")
    types = ("DT_INT8", "DT_FLOAT", "DT_FLOAT16", "DT_FLOAT16")
    shapes = kv_cache_shapes(context)
    for name, dtype, shape in zip(names, types, shapes, strict=True):
        graph.input(name, shape, dtype=dtype)
    return names
