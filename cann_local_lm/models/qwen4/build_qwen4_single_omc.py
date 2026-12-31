#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Build cann-local-lm Qwen4 MTP3 speculative package (prefill.omc + verify_s4.omc + mtp_draft.omc + draft_prefill.omc + shared weight)
using Qwen4 Kirin X90 fused operators (GDN + Packed QSA + W4A8 MoE + HC + Readout).

Supports:
  --layers 0,3   (2-layer smoke: L0 GDN + L3 QSA + Readout -> logical layers 0=linear, 1=full)
  --layers all   (40-layer full Qwen4-35B-A3B: 30 linear + 10 full + Readout)
"""

from __future__ import annotations

from typing import Any

from argparse import ArgumentParser
from functools import partial
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

import numpy as np


def add_const(graph, name, array, dtype):
    graph.input(name, array.shape, np.ascontiguousarray(array).tobytes(), dtype)
    return name


def add_reshape(graph, role, x, shape, dtype):
    s_name = graph.scope + "_" + role + "_shape"
    add_const(graph, s_name, np.asarray(shape, dtype="<i8"), "DT_INT64")
    (y,) = graph.add_typed(
        role, "Reshape", {"x": x, "shape": s_name}, {"y": (dtype, tuple(shape))}
    )
    return y


def add_slice(graph, role, x, begin, size, dtype):
    rank = len(begin)
    end = tuple(b + s for b, s in zip(begin, size))
    ports = {"x": x}
    for name, vec in (("begin", begin), ("end", end), ("strides", (1,) * rank)):
        spec = graph.scope + "_" + role + "_" + name
        add_const(graph, spec, np.asarray(vec, dtype="<i4"), "DT_INT32")
        ports[name] = spec
    attrs = {
        k: {"i": "0"}
        for k in (
            "begin_mask",
            "end_mask",
            "ellipsis_mask",
            "new_axis_mask",
            "shrink_axis_mask",
        )
    }
    (y,) = graph.add_typed(
        role, "StridedSlice", ports, {"y": (dtype, tuple(size))}, attrs
    )
    return y


def add_gather(graph, role, x, indices, axis_val, out_shape, dtype):
    a_name = graph.scope + "_" + role + "_axis"
    graph.input(a_name, (), struct.pack("<i", axis_val), "DT_INT32")
    (y,) = graph.add_typed(
        role,
        "GatherV2",
        {"x": x, "indices": indices, "axis": a_name},
        {"y": (dtype, tuple(out_shape))},
        {"batch_dims": {"i": "0"}},
    )
    return y


def add_group_rotary(
    root, pos_1d: str, start_pos: str, rows: int, context: int, compress: int
) -> str:
    """Gather group-anchor RoPE rows aligned to multiples of `compress`.

    When `past_len % compress != 0`, wide prefill `pos_1d[0, 4, 8, ...]` holds
    `past_len + 4*g`, whereas compressed group `g` in `Fp16QsaIdxPrepAppendLocalLM`
    must be rotated at anchor `((past_len // compress) + g) * compress`. Flooring
    each sampled position through `group_pos_table` aligns both wide and narrow gears.
    """
    wide = rows > compress
    group_rows = (rows + compress - 1) // compress
    group_pos_table = (np.arange(context, dtype="<i4") // compress) * compress
    add_const(root, "group_pos_table", group_pos_table, "DT_INT32")
    if wide:
        g_idx = np.arange(0, rows, compress, dtype="<i4")
        add_const(root, "group_pos_idx", g_idx, "DT_INT32")
        raw_group_pos = add_gather(
            root,
            "gather_raw_gpos",
            pos_1d,
            "group_pos_idx",
            0,
            (group_rows,),
            "DT_INT32",
        )
        group_pos = add_gather(
            root,
            "gather_gpos",
            "group_pos_table",
            raw_group_pos,
            0,
            (group_rows,),
            "DT_INT32",
        )
    else:
        group_pos = add_gather(
            root,
            "gather_gpos",
            "group_pos_table",
            start_pos,
            0,
            (group_rows,),
            "DT_INT32",
        )
    return add_gather(
        root,
        "gather_grot",
        "rotary_table",
        group_pos,
        0,
        (group_rows, 128),
        "DT_FLOAT16",
    )


def build_gear(
    rows: int,
    out_dir: Path,
    checkpoint,
    src_layers: list[int],
    experts_map: dict[int, Path],
    context: int,
    writer,
    archive,
    quantize,
    pack,
    readout,
    rotary_table: np.ndarray | None,
    *,
    is_verify: bool = False,
    draft_pair=None,
    greedy_argmax: bool = False,
    verify_greedy_argmax: bool = False,
    mrope: bool = False,
    q3k_moe_dir: Path | None = None,
    w3w4_g64: bool = False,
    w3w4_g64_moe_dir: Path | None = None,
    sym_w3_g32: bool = False,
    sym_w3_g32_dir: Path | None = None,
    w3w4_l38_gu_w4: bool = True,
    w4_gu_layers: str | None = None,
    w3_dn_layers: str | None = None,
    slim_l38_w3g16: bool = False,
):
    from decoder_prefix_graph import ColdPle
    from gated_residual_graph import GatedResidualGraph, HIDDEN, RESIDUAL
    from gdn_layer_graph import (
        CONV_STATE,
        GDN_STATE,
        append_attention as append_narrow_gdn,
        load_layer,
    )
    from gdn_prefill_layer_graph import append_wide_gdn
    from hc_boundary_fusion import fuse_hc_boundaries
    from packed_qsa_graph import append_attention as append_qsa
    from ple_native_graph import HISTORY
    from qsa_layer_graph import QsaAttention
    from qsa_native_graph import COMPRESS, INDEX_WIDTH
    from qsa_prefill_graph import kv_cache_shapes
    from routed_moe_graph import PREFILL_FOLD32_DOWN, PREFILL_PAIR_FOLD_GATE, RoutedMoe

    wide = rows > 4
    if not wide and not is_verify:
        raise ValueError(
            f"Pure-AR narrow gear rows={rows} is unsupported; Qwen4 uses MTP3 verify_s4 only"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    root = GatedResidualGraph(writer(archive), rows, "model")

    # ── Unmodified cann-local-lm exact input contract ──
    root.input("input_embed", (1, rows, HIDDEN), dtype="DT_FLOAT16")
    if mrope:
        group_rows = (rows + COMPRESS - 1) // COMPRESS
        root.input("rotary_cos_sin", (rows, 128), dtype="DT_FLOAT16")
        root.input("group_rotary_cos_sin", (group_rows, 128), dtype="DT_FLOAT16")
    else:
        root.input("position_ids", (1, rows), dtype="DT_INT32")
    root.input("new_kv_cache_pos", (rows,), dtype="DT_INT32")
    root.input("output_pos", (1,), dtype="DT_INT32")
    has_ple = 1 in src_layers
    if has_ple:
        root.input("ple_embedding", (rows, HIDDEN), dtype="DT_FLOAT16")
        root.input("ple_history", (HISTORY, RESIDUAL), dtype="DT_FLOAT16")

    # Derive Qwen4 internal inputs from cann-local-lm inputs
    emb_2d = add_reshape(root, "emb_2d", "input_embed", (rows, HIDDEN), "DT_FLOAT16")
    (token_residual,) = root.add_typed(
        "tile_residual",
        "ConcatD",
        {f"x{i}": emb_2d for i in range(4)},
        {"y": ("DT_FLOAT16", (rows, RESIDUAL))},
        {"N": {"i": "4"}, "concat_dim": {"i": "1"}},
    )
    start_pos = add_slice(root, "start_pos", "new_kv_cache_pos", (0,), (1,), "DT_INT32")
    if mrope:
        rotary = "rotary_cos_sin"
        group_rotary = "group_rotary_cos_sin"
    else:
        if rotary_table is None:
            raise ValueError("rotary_table is required when mrope=False")
        if rotary_table.shape[0] < context:
            raise ValueError(
                f"rotary_table rows={rotary_table.shape[0]} < context={context}"
            )
        add_const(root, "rotary_table", rotary_table, "DT_FLOAT16")
        pos_1d = add_reshape(root, "pos_1d", "position_ids", (rows,), "DT_INT32")
        rotary = add_gather(
            root, "gather_rotary", "rotary_table", pos_1d, 0, (rows, 128), "DT_FLOAT16"
        )
        group_rotary = add_group_rotary(
            root, pos_1d, start_pos, rows, rotary_table.shape[0], COMPRESS
        )

    one_i32 = add_const(root, "const_one_i32", np.asarray([1], dtype="<i4"), "DT_INT32")
    (live,) = root.add_typed(
        "calc_live",
        "Add",
        {"x1": "output_pos", "x2": one_i32},
        {"y": ("DT_INT32", (1,))},
    )
    (extent,) = root.add_typed(
        "calc_extent",
        "ConcatD",
        {"x0": start_pos, "x1": live},
        {"y": ("DT_INT32", (2,))},
        {"N": {"i": "2"}, "concat_dim": {"i": "0"}},
    )
    if is_verify:
        root.input("committed_slot", (1,), dtype="DT_INT32")
    else:
        add_const(root, "committed_slot", np.asarray([0], dtype="<i4"), "DT_INT32")
    last_live = "output_pos" if wide else None

    current = token_residual
    kinds = checkpoint.config["text_config"]["layer_types"]
    code_shape, scale_shape, value_shape, index_shape = kv_cache_shapes(context)
    ple_outputs: list[str] = []
    kv_outputs: list[str] = []
    state_outputs: list[str] = []
    qsa_state_outputs: list[str] = []

    for local_i, global_i in enumerate(src_layers):
        kind = kinds[global_i]
        scope = f"layer_{local_i:02d}"
        prefix = f"model.language_model.layers.{global_i}."
        graph = GatedResidualGraph(
            root.graph,
            rows,
            scope,
            narrow_up_packed=not wide,
            narrow_down_inject_cube=not wide,
            wide_upmix_last_live=last_live,
        )
        graph.specs = root.specs
        moe = RoutedMoe(
            checkpoint,
            experts_map[global_i],
            quantize,
            pack,
            prefix,
            q3k_dir=q3k_moe_dir,
            w3w4_g64=w3w4_g64,
            w3w4_g64_dir=w3w4_g64_moe_dir,
            sym_w3_g32=sym_w3_g32,
            sym_w3_g32_dir=sym_w3_g32_dir,
            w3w4_l38_gu_w4=w3w4_l38_gu_w4,
            w4_gu_layers=w4_gu_layers,
            w3_dn_layers=w3_dn_layers,
            slim_l38_w3g16=slim_l38_w3g16,
        )

        if global_i == 1:
            ple = ColdPle(checkpoint, quantize, pack)
            current, ple_updates = ple.append(
                graph,
                "ple_embedding",
                current,
                "ple_history",
                live,
                last_live=last_live,
            )
            ple_outputs.append(ple_updates)

        if kind == "linear_attention":
            conv_name = f"conv_state_in_layer_{local_i}"
            r_name = f"rstate_in_layer_{local_i}"
            root.input(conv_name, CONV_STATE, dtype="DT_FLOAT16")
            root.input(r_name, GDN_STATE, dtype="DT_FLOAT")
            params = load_layer(checkpoint, quantize, pack, prefix)
            if wide:
                current, next_conv, next_gdn = append_wide_gdn(
                    graph,
                    current,
                    conv_name,
                    r_name,
                    last_live,
                    *params,
                    fused_gate=True,
                )
            else:
                result = append_narrow_gdn(
                    graph,
                    *params,
                    residual=current,
                    conv_history=conv_name,
                    gdn_history=r_name,
                    length=live,
                    fused_gate=True,
                    share_input_a8=True,
                )
                current, next_conv, next_gdn = result[:3]
            state_outputs.extend([next_conv, next_gdn])
        elif kind == "full_attention":
            k_slot = f"past_key_values_{local_i}_0"
            v_slot = f"past_key_values_{local_i}_1"
            scale_name = f"qsa_scale_in_layer_{local_i}"
            index_name = f"qsa_index_in_layer_{local_i}"
            tail_name = f"qsa_tail_in_layer_{local_i}"
            root.input(k_slot, code_shape, dtype="DT_INT8")
            root.input(v_slot, value_shape, dtype="DT_FLOAT16")
            root.input(scale_name, scale_shape, dtype="DT_FLOAT")
            root.input(index_name, index_shape, dtype="DT_FLOAT16")
            root.input(tail_name, (COMPRESS, INDEX_WIDTH), dtype="DT_FLOAT16")
            qsa = QsaAttention(checkpoint, global_i, quantize, pack)
            current, next_cache, checkpoints = append_qsa(
                graph,
                qsa,
                current,
                (k_slot, scale_name, v_slot, index_name),
                tail_name,
                rotary,
                group_rotary,
                extent,
                last_live,
            )
            next_k_code, next_scale, next_v, next_index = next_cache
            if is_verify:
                next_tail = checkpoints
            else:
                tail_3d = add_slice(
                    graph,
                    "pick_tail",
                    checkpoints,
                    (4, 0, 0),
                    (1, COMPRESS, INDEX_WIDTH),
                    "DT_FLOAT16",
                )
                next_tail = add_reshape(
                    graph,
                    "pick_tail_2d",
                    tail_3d,
                    (COMPRESS, INDEX_WIDTH),
                    "DT_FLOAT16",
                )
            kv_outputs.extend([next_k_code, next_v])
            qsa_state_outputs.extend([next_scale, next_index, next_tail])
        else:
            raise ValueError(f"Unsupported layer {global_i}: {kind}")

        current, _, _ = moe.append(
            graph,
            current,
            last_live,
            scope=scope + "_experts",
            prefill_gate=PREFILL_PAIR_FOLD_GATE,
            prefill_down=PREFILL_FOLD32_DOWN,
            narrow_hc_projections=not wide,
        )

    head_rows = rows if is_verify else 1
    head = GatedResidualGraph(
        root.graph,
        head_rows,
        "readout",
        narrow_up_packed=True,
        narrow_down_inject_cube=True,
    )
    head.specs = root.specs
    head_input = (
        add_gather(
            head, "last_residual", current, "output_pos", 0, (1, RESIDUAL), "DT_FLOAT16"
        )
        if wide
        else current
    )
    use_greedy = verify_greedy_argmax if is_verify else greedy_argmax
    vocab = checkpoint.config["text_config"]["vocab_size"]
    primary_out = append_target_readout(
        head,
        readout,
        head_input,
        head_rows=head_rows,
        vocab=vocab,
        greedy_argmax=use_greedy,
    )

    extra_outputs: list[str] = [current]
    draft_refresh_outputs: list[str] = []
    if is_verify and draft_pair is not None:
        from draft_cache_graph import add_cache_inputs, append_draft_cache
        from qsa_native_graph import join_matrices, slice_tensor

        draft_proj, draft_qsa = draft_pair
        refresh = GatedResidualGraph(
            root.graph,
            rows,
            "draft_refresh",
            narrow_up_packed=not wide,
            narrow_down_inject_cube=not wide,
        )
        refresh.specs = root.specs
        refresh.input("previous_target_residual", (1, RESIDUAL))
        d_names = add_cache_inputs(refresh, context)
        previous = slice_tensor(
            refresh,
            "previous_rows",
            current,
            (0, 0),
            (rows - 1, RESIDUAL),
            (rows - 1, RESIDUAL),
        )
        shifted = join_matrices(
            refresh,
            "shift_target_rows",
            ["previous_target_residual", previous],
            (rows, RESIDUAL),
        )
        draft_banks, draft_tail_ckpt = append_draft_cache(
            refresh,
            draft_proj,
            draft_qsa,
            shifted,
            emb_2d,
            d_names,
            "draft_tail",
            "draft_rope",
            "draft_group_rope",
            "draft_extent",
        )
        d_k, d_s, d_v, d_idx = draft_banks
        draft_refresh_outputs.extend([d_k, d_v, d_s, d_idx, draft_tail_ckpt])

    outputs = [
        primary_out,
        *extra_outputs,
        *ple_outputs,
        *kv_outputs,
        *state_outputs,
        *qsa_state_outputs,
        *draft_refresh_outputs,
    ]
    root.graph.save(out_dir / "epair", outputs)
    ep_json = out_dir / "epair" / "prefill_ep_json_with_ascend_ir.json"
    doc = json.loads(ep_json.read_text())
    fused_hc = fuse_hc_boundaries(doc["graph_module"], last_live_row=last_live)
    ep_json.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    print(
        f"FUSED {'prefill' if wide else 'verify'} HC boundaries: {fused_hc}", flush=True
    )
    print(
        f"SAVED Qwen4 EPair rows={rows} -> {out_dir / 'epair'} (outputs={len(outputs)})",
        flush=True,
    )
    return out_dir / "epair"


def append_target_readout(
    head,
    readout,
    head_input,
    *,
    head_rows: int,
    vocab: int,
    greedy_argmax: bool = False,
):
    """Attach the target text head, optionally ending with NPU INT32 LogitsArgmaxLocalLM."""
    readout_out, _ = readout.append(
        head, head_input, "target", greedy_argmax=greedy_argmax
    )
    if greedy_argmax:
        return readout_out
    return add_reshape(
        head, "logits_3d", readout_out, (1, head_rows, vocab), "DT_FLOAT16"
    )


def append_draft_readout(
    dhead,
    draft_readout,
    draft_hidden,
    *,
    greedy_argmax: bool = False,
    prefix_end: int = 0,
    tail_start: int = 0,
    mid_start: int = 0,
    mid_end: int = 0,
    vocab_range: str | None = None,
    weight_name: str | None = None,
    compact_idx: bool = False,
):
    """Attach the MTP3 draft text head (fused UB ArgMax + optional dynamic vocab range)."""
    readout_out, _ = draft_readout.append(
        dhead,
        draft_hidden,
        "draft",
        greedy_argmax=greedy_argmax,
        prefix_end=prefix_end,
        tail_start=tail_start,
        mid_start=mid_start,
        mid_end=mid_end,
        vocab_range=vocab_range,
        weight_name=weight_name,
        compact_idx=compact_idx,
    )
    if greedy_argmax:
        return readout_out
    has_range = any(x != 0 for x in (prefix_end, mid_start, mid_end, tail_start))
    out_vocab = (
        prefix_end + (mid_end - mid_start) + (draft_readout.head.n - tail_start)
        if has_range
        else draft_readout.head.n
    )
    return add_reshape(dhead, "logits_3d", readout_out, (1, 1, out_vocab), "DT_FLOAT16")


DRAFT_SCAN_PREFIXES = (12288, 16384, 24576)


def draft_scan_ranges(
    prefix: int | None, shortlist_ids: list[int], vocab: int, *, cjk: bool = False
) -> tuple[int, int, int, int]:
    """Return physical prefix end, middle bounds and tail start for draft_s3."""
    if vocab != 248320:
        raise ValueError("Draft scan requires vocabulary 248320")
    expected = (
        list(range(16384)) + list(range(94208, 126976)) + list(range(247808, vocab))
    )
    if shortlist_ids != expected:
        raise ValueError(
            "Draft scan requires the original 49664-entry bilingual token map"
        )
    if cjk:
        if prefix is not None:
            raise ValueError("A prefix cannot be combined with the CJK scan")
        return 26624, 38912, 40960, 49152
    if prefix not in DRAFT_SCAN_PREFIXES:
        raise ValueError(f"Draft scan requires a prefix in {DRAFT_SCAN_PREFIXES}")
    return prefix, 0, 0, 49152


def draft_scan_bounds(
    prefix: int, shortlist_ids: list[int], vocab: int
) -> tuple[int, int]:
    first, _, _, tail = draft_scan_ranges(prefix, shortlist_ids, vocab)
    return first, tail


def load_shortlist(path: Path, vocab_size: int) -> list[int]:
    """Read the ordered draft-to-target mapping before exporting any gear."""
    size = path.stat().st_size
    if not 0 < size < 4 * vocab_size or size % 4:
        raise ValueError(
            "--shortlist requires a nonempty proper subset of int32 vocabulary IDs"
        )
    ids = np.frombuffer(path.read_bytes(), dtype="<i4")
    if ids.nbytes != size or np.any(ids < 0) or np.any(ids >= vocab_size):
        raise ValueError(
            "--shortlist contains an invalid vocabulary ID or changed during read"
        )
    if np.unique(ids).size != ids.size:
        raise ValueError("--shortlist contains duplicate vocabulary IDs")
    return ids.tolist()


def resolve_tokenizer_path(tokenizer_arg: Path | None, checkpoint: Path) -> Path:
    if tokenizer_arg is not None:
        return tokenizer_arg
    for cand in (
        checkpoint / "tokenizer-compat" / "tokenizer.json",
        checkpoint / "tokenizer.json",
    ):
        if cand.is_file():
            return cand
    return checkpoint / "tokenizer-compat" / "tokenizer.json"


def validate_context(context: int) -> None:
    if context < 2048 or context > 262144 or context % 2048 != 0:
        raise ValueError(
            f"Unsupported context={context}: QSA kernels require 2048 <= context <= 262144 "
            f"and context % 2048 == 0 (kGroupBudget=512 * kGroupTokens=4 = 2048; e.g., 262144 or 65536)."
        )


def resolve_ascend_opp_path(
    cli_path: Path | None, env: dict[str, str] | None = None
) -> Path:
    if cli_path is not None:
        return cli_path
    env_map = os.environ if env is None else env
    raw = env_map.get("ASCEND_OPP_PATH", "").strip()
    if not raw:
        raise RuntimeError(
            "Preflight failed: pass --ascend-opp-path or set ASCEND_OPP_PATH when compiling"
        )
    return Path(raw)


def validate_compile_env(
    relocate_python: Path,
    compile_env: dict[str, str],
    skip_compile: bool,
    ascend_opp_path: Path | None = None,
) -> Path | None:
    if skip_compile:
        return None
    opp_path = resolve_ascend_opp_path(ascend_opp_path, compile_env)
    py_probe = subprocess.run(
        ["python3", "-c", "import numpy"],
        env=compile_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if py_probe.returncode != 0:
        raise RuntimeError(
            f"Preflight failed: 'python3 -c import numpy' failed under compile PATH={compile_env.get('PATH')}: "
            f"{py_probe.stderr.strip()}"
        )
    reloc_probe = subprocess.run(
        [str(relocate_python), "-c", "import numpy, google.protobuf"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if reloc_probe.returncode != 0:
        raise RuntimeError(
            f"Preflight failed: --relocate-python {relocate_python} lacks numpy/google.protobuf: "
            f"{reloc_probe.stderr.strip()}"
        )
    return opp_path


def build_model_meta(
    checkpoint_config: dict,
    src_layers: list[int],
    prefill_rows: int,
    context: int,
    capacity: int,
    emb_rel_name: str,
    *,
    mrope: bool = False,
) -> dict:
    cfg = checkpoint_config["text_config"]
    kinds = cfg["layer_types"]
    sub_types = [kinds[i] for i in src_layers]
    model_config: dict = {
        "model_type": "qwen4",
        "hidden_size": cfg["hidden_size"],
        "num_hidden_layers": len(src_layers),
        "num_attention_kv_heads": 2,
        "num_attention_head_dims": 256,
        "vocab_size": cfg["vocab_size"],
        "vocab_align_size": cfg["vocab_size"],
        "kv_cache_max_len": capacity,
        "kv_cache_type": "FLOAT16",
        "batch_num": 1,
        "prefill_len": [prefill_rows],
        "decode_len": [1],
        "max_io_tokens": context,
        "layer_types": sub_types,
    }
    vision_cfg = checkpoint_config.get("vision_config")
    if mrope or vision_cfg is not None:
        rope_params = cfg.get("rope_parameters") or {}
        vcfg = vision_cfg if isinstance(vision_cfg, dict) else {}
        model_config.update(
            {
                "mrope_section": list(rope_params.get("mrope_section", [11, 11, 10])),
                "mrope_interleaved": bool(rope_params.get("mrope_interleaved", True)),
                "image_token_id": int(checkpoint_config.get("image_token_id", 248056)),
                "video_token_id": int(checkpoint_config.get("video_token_id", 248057)),
                "vision_start_token_id": int(
                    checkpoint_config.get("vision_start_token_id", 248053)
                ),
                "vision_end_token_id": int(
                    checkpoint_config.get("vision_end_token_id", 248054)
                ),
                "spatial_merge_size": int(vcfg.get("spatial_merge_size", 2)),
            }
        )
    return {
        "model_config": model_config,
        "embedding_config": {
            "embedding_weights": emb_rel_name,
            "embedding_type": "fp16",
            "embedding_load_mode": "in_flash",
        },
        "tokenizer_config": {
            "bos_token_id": 248044,
            "eos_token_id": 248046,
            "pad_token_id": 248044,
        },
    }


def verify_package(
    pkg: Path,
    require_embeddings: bool = False,
    extra_omcs: list[str] | None = None,
    skip_draft: bool = False,
    draft_s3_only: bool = False,
) -> None:
    if (pkg / "decode.omc").exists():
        raise RuntimeError(
            f"Package verification failed: unexpected Pure-AR decode.omc in MTP3-only package {pkg}"
        )
    omc_names = ["prefill.omc", "verify_s4.omc"]
    if not skip_draft:
        if draft_s3_only:
            omc_names.extend(["draft_s3.omc", "draft_prefill.omc"])
        else:
            omc_names.extend(["mtp_draft.omc", "draft_prefill.omc"])
    if extra_omcs:
        for name in extra_omcs:
            if name not in omc_names:
                omc_names.append(name)
    for req in (*omc_names, "model.json", "testcase.json", "tokenizer.json"):
        p = pkg / req
        if not p.is_file() or p.stat().st_size == 0:
            raise RuntimeError(f"Package verification failed: missing or empty {p}")
    rot = pkg / "rotary.bin"
    rot_size = rot.stat().st_size if rot.is_file() else 0
    if rot_size <= 0 or rot_size % 256 != 0:
        raise RuntimeError(
            f"Package verification failed: invalid or missing {rot} (size={rot_size})"
        )
    shortlist_bin = pkg / "mtp_shortlist_ids.bin"
    if shortlist_bin.exists():
        sl_size = shortlist_bin.stat().st_size
        if sl_size <= 0 or sl_size % 4 != 0:
            raise RuntimeError(
                f"Package verification failed: invalid {shortlist_bin} (size={sl_size})"
            )
    for omc_name in omc_names:
        omc_bytes = (pkg / omc_name).read_bytes()
        if b"aicpu_tf_kernel" in omc_bytes:
            raise RuntimeError(
                f"Package verification failed: {omc_name} contains aicpu_tf_kernel CPU fallback "
                "(use MatMulV3 / AIcoreEngine ops)"
            )
    if require_embeddings:
        emb_candidates = (pkg / "embeddings.bin", pkg / "embeddings.lut12.bin")
        if not any(p.is_file() and p.stat().st_size > 0 for p in emb_candidates):
            raise RuntimeError(
                f"Package verification failed: missing or empty embeddings.bin / embeddings.lut12.bin in {pkg}"
            )
    wdir = pkg / "weight"
    w0 = wdir / "weight_0.weight"
    if not w0.is_file() or w0.stat().st_size == 0:
        raise RuntimeError(f"Package verification failed: missing shared {w0}")
    subgraphs = list(wdir.glob("SubGraph_*.weight"))
    min_subgraphs = 2 if skip_draft else 4
    if len(subgraphs) < min_subgraphs:
        raise RuntimeError(
            f"Package verification failed: expected >={min_subgraphs} SubGraph_*.weight in {wdir}, got {len(subgraphs)}"
        )
    meta = json.loads((pkg / "model.json").read_text())
    ec = meta.get("embedding_config", {})
    tc = meta.get("tokenizer_config", {})
    if (
        ec.get("embedding_type") != "fp16"
        or ec.get("embedding_load_mode") != "in_flash"
    ):
        raise RuntimeError(
            f"Package verification failed: embedding_config must use lowercase fp16/in_flash, got {ec}"
        )
    if not isinstance(tc.get("eos_token_id"), int):
        raise RuntimeError(
            f"Package verification failed: eos_token_id must be scalar int, got {tc.get('eos_token_id')!r}"
        )
    case = json.loads((pkg / "testcase.json").read_text())
    if case.get("model_weight_dir_prefill") != case.get("model_weight_dir_decode"):
        raise RuntimeError(
            f"Package verification failed: prefill/decode weight dirs must match for isEnableSharedWeight=1: "
            f"{case.get('model_weight_dir_prefill')} != {case.get('model_weight_dir_decode')}"
        )


def _apply_w3w4_preset_defaults(args: Any, ap: ArgumentParser) -> None:
    """Resolve U1-16G (default for --w3w4-g64-moe-dir) vs --u2-14g / --s3d / --no-u1-16g presets."""
    if args.s3d and args.u1_16g:
        ap.error("--s3d and --u1-16g are mutually exclusive")
    if args.u2_14g and (args.u1_16g or args.s3d or args.no_u1_16g):
        ap.error("--u2-14g is mutually exclusive with --u1-16g, --s3d, and --no-u1-16g")
    if args.u1_16g and args.no_u1_16g:
        ap.error("--u1-16g and --no-u1-16g are mutually exclusive")
    if args.s3d and args.no_l38_gu_w4:
        ap.error("--s3d and --no-l38-gu-w4 are mutually exclusive")
    if args.s3d and args.w3_dn_layers is not None:
        ap.error("--s3d and --w3-dn-layers are mutually exclusive")

    if args.u2_14g:
        if not args.w3w4_g64 and args.w3w4_g64_moe_dir is None:
            args.w3w4_g64 = True
        if args.w4_gu_layers is None:
            args.w4_gu_layers = "none"
        if args.w3_dn_layers is None:
            args.w3_dn_layers = "0-39"
        if not (
            args.use_head_screen or args.verify_greedy_argmax or args.greedy_argmax
        ):
            args.slim_lm_head_w4g128 = True
        args.qsa_w8a8 = True
        args.slim_mtp_w4g128 = True
        args.slim_mtp_qo_w8a8 = True
        return

    if args.s3d:
        if not args.w3w4_g64 and args.w3w4_g64_moe_dir is None:
            args.w3w4_g64 = True
        if args.w4_gu_layers is None:
            args.w4_gu_layers = "0,1,2,3,6,7,9,12,14,38"
        return

    default_u1 = (
        args.w3w4_g64_moe_dir is not None
        and not args.no_u1_16g
        and not args.no_l38_gu_w4
        and args.w4_gu_layers is None
        and args.w3_dn_layers is None
    )
    if args.u1_16g or default_u1:
        args.u1_16g = True
        if not args.w3w4_g64 and args.w3w4_g64_moe_dir is None:
            args.w3w4_g64 = True
        if args.w4_gu_layers is None:
            args.w4_gu_layers = "0,1,2,3,7,9,38"
        if args.w3_dn_layers is None:
            args.w3_dn_layers = "4-6,8,10-37,39"
        if not (
            args.use_head_screen or args.verify_greedy_argmax or args.greedy_argmax
        ):
            args.slim_lm_head_w8a8 = True
        args.slim_mtp_w4g128 = True
        args.slim_mtp_qo_w8a8 = True


def main() -> None:
    ap = ArgumentParser(description=__doc__)
    ap.add_argument(
        "--model-root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Optional graph/compiler root (defaults to self-contained cann_local_lm/models/qwen4 directory)",
    )
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="HuggingFace source/BF16 checkpoint directory (or pass --bf16-dir in zero-G128 mode)",
    )
    ap.add_argument(
        "--bf16-dir",
        type=Path,
        default=None,
        help="Official BF16 HuggingFace checkpoint directory for zero-G128 builds (no --from-g128 / --experts-root needed)",
    )
    ap.add_argument(
        "--experts-root",
        type=Path,
        default=None,
        help="Optional dir containing g128_x90_w4_fz.json (not required when --q3k-moe-dir + --bf16-dir are used)",
    )
    ap.add_argument("--providers", type=Path, required=True)
    ap.add_argument("--compiler", type=Path, required=True)
    ap.add_argument("--cann-env", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--layers", type=str, default="0,3")
    ap.add_argument("--prefill-rows", type=int, default=2048)
    ap.add_argument(
        "--extra-prefill-rows",
        type=str,
        default="",
        help="Optional comma-separated extra prefill gear widths (e.g. 8192,128) sharing weight_0.weight",
    )
    ap.add_argument(
        "--draft-prefill-rows",
        type=int,
        default=0,
        help="Row capacity for draft_prefill.omc (default 0 = max(prefill_rows, extra_prefill_rows), up to 8192)",
    )
    ap.add_argument("--context", type=int, default=262144)
    ap.add_argument("--device-dir", type=str, default="/data/local/tmp/qwen4_256k")
    ap.add_argument("--extra-opp", type=Path, action="append", default=[])
    ap.add_argument(
        "--ascend-opp-path",
        type=Path,
        default=None,
        help="Override ASCEND_OPP_PATH for compiler",
    )
    ap.add_argument("--package-dir", type=Path, default=None)
    ap.add_argument("--embeddings", type=Path, default=None)
    ap.add_argument("--tokenizer", type=Path, default=None)
    ap.add_argument("--relocate-python", type=Path, default=Path(sys.executable))
    ap.add_argument(
        "--from-g128",
        type=Path,
        default=None,
        help="prepare.py g128/ AutoRound dir (zero-RTN)",
    )
    ap.add_argument(
        "--no-k8v8-inplace",
        action="store_true",
        help="Disable 256K K8/V8 in-place EPair patch",
    )
    ap.add_argument(
        "--no-fuse-hc-narrow",
        action="store_true",
        help="Disable FP16 MhcBlockQuantDecodeLocalLM EPair boundary fusion",
    )
    ap.add_argument(
        "--interleaved-w4a8-decode",
        action="store_true",
        help="Repack verify_s4 GemvW4a8LocalLM & W4a8QkvConv1dDecodeLocalLM weights to TK=1 contiguous interleaved blocks + inline FP16 scales",
    )
    ap.add_argument(
        "--interleaved-w4a8-unified",
        action="store_true",
        help="Repack prefill, prefill_s*, and verify_s4 W4A8 GDN/LM-Head weights to unified TK=1 interleaved blocks in shared weight_0.weight",
    )
    ap.add_argument(
        "--greedy-argmax",
        action="store_true",
        help="Opt-in NPU-side INT32 greedy argmax readout for prefill and mtp_draft (keeps verify_s4 FP16 logits untouched)",
    )
    ap.add_argument(
        "--draft-greedy-argmax",
        action="store_true",
        help="Opt-in NPU-side INT32 greedy argmax (LogitsArgmaxLocalLM) for mtp_draft only (works with full or shortlist vocab)",
    )
    ap.add_argument(
        "--verify-greedy-argmax",
        action="store_true",
        help="Opt-in NPU-side INT32 greedy argmax (LogitsArgmaxLocalLM) for verify_s4 (default OFF to keep logit_eps and sampling)",
    )
    ap.add_argument(
        "--use-head-screen",
        action="store_true",
        help="Approximate Verify S4 greedy head: INT4 screen followed by FP16 candidate refinement",
    )
    ap.add_argument(
        "--use-draft-head-screen",
        action="store_true",
        help="Approximate draft_s3 greedy head using the default 49664-token range and FP16 refinement",
    )
    scan_group = ap.add_mutually_exclusive_group()
    scan_group.add_argument(
        "--draft-scan-prefix",
        type=int,
        choices=DRAFT_SCAN_PREFIXES,
        help="U2 draft_s3 only: scan this many stored head rows plus the last 512. "
        "Smaller scans reduce draft reads but can change acceptance and generated text. "
        "Weights and the token ID map stay unchanged.",
    )
    scan_group.add_argument(
        "--draft-scan-cjk",
        action="store_true",
        help="U2 draft_s3 only: scan 29184 bilingual head rows, preserving physical token indices",
    )
    ap.add_argument(
        "--shortlist",
        type=Path,
        default=None,
        help="Optional mtp_shortlist_ids.bin for 32K MTP3 draft head",
    )
    ap.add_argument(
        "--shortlist-size",
        type=int,
        default=None,
        help="Auto-generate deterministic sorted int32 mtp_shortlist_ids.bin from tokenizer.json (e.g. 32768, multiple of 512)",
    )
    ap.add_argument(
        "--draft-vocab-prefix-end",
        type=int,
        default=0,
        help="Optional zero-duplication draft vocab scan prefix end on shared FP16 lm_head (e.g. 16384, multiple of 512)",
    )
    ap.add_argument(
        "--draft-vocab-mid-start",
        type=int,
        default=0,
        help="Optional zero-duplication draft vocab middle interval start on shared FP16 lm_head (e.g. 94208, multiple of 512)",
    )
    ap.add_argument(
        "--draft-vocab-mid-end",
        type=int,
        default=0,
        help="Optional zero-duplication draft vocab middle interval end on shared FP16 lm_head (e.g. 126976, multiple of 512)",
    )
    ap.add_argument(
        "--draft-vocab-tail-start",
        type=int,
        default=0,
        help="Optional zero-duplication draft vocab scan tail start on shared FP16 lm_head (e.g. 247808, multiple of 512)",
    )
    ap.add_argument(
        "--build-draft-s3",
        action="store_true",
        help="Export 3-step unrolled single-launch draft_s3.omc (defaults to bilingual zero-duplication [0:16384) U [94208:126976) U [vocab-512:vocab) if no shortlist/range given)",
    )
    ap.add_argument("--reuse-atc-prefill", type=Path, default=None)
    ap.add_argument(
        "--air",
        action="store_true",
        help="Export static AIR and compile X90 OMCs with ATC; requires a new package directory",
    )
    ap.add_argument(
        "--air-bank",
        type=Path,
        help="Existing read-only weight_0.weight to reference by symlink",
    )
    ap.add_argument(
        "--air-layout", type=Path, help="SHA-256 to {offset,size} JSON for --air-bank"
    )
    ap.add_argument(
        "--mrope",
        action="store_true",
        help="Use direct FP16 rotary_cos_sin and group_rotary_cos_sin inputs (multimodal M-RoPE) instead of internal rotary_table",
    )
    ap.add_argument(
        "--skip-draft",
        action="store_true",
        help="Compile only target gears (prefill, extra_prefill_rows, verify_s4) and skip mtp_draft/draft_prefill",
    )
    ap.add_argument(
        "--keep-epair",
        action="store_true",
        help="Keep epair/weights.bin after compilation succeeds",
    )
    ap.add_argument("--skip-compile", action="store_true")
    ap.add_argument(
        "--q3k-moe-dir",
        type=Path,
        default=None,
        help="Optional directory with extracted ISTA-DASLab GSQ-RCO Q3_K routed MoE tensors + manifest.json",
    )
    ap.add_argument(
        "--w3w4-g64",
        action="store_true",
        help="Quantize 40L target routed MoE experts to zero-min symmetric W3W4_G64 (Gate+Up W3_G64 + Down W4_G64)",
    )
    ap.add_argument(
        "--w3w4-g64-moe-dir",
        type=Path,
        default=None,
        help="Optional directory with pre-packed W3W4_G64 routed MoE layer binaries + manifest.json (implies --w3w4-g64)",
    )
    ap.add_argument(
        "--sym-w3-g32",
        action="store_true",
        help="Quantize 40L target routed MoE experts to zero-min symmetric S1a Sym-W3-G32 FP16 scale (TK=2 inside W3w4g64 ops)",
    )
    ap.add_argument(
        "--sym-w3-g32-moe-dir",
        type=Path,
        default=None,
        help="Optional directory with pre-packed S1a Sym-W3-G32 routed MoE layer binaries + manifest.json (implies --sym-w3-g32)",
    )
    ap.add_argument(
        "--no-l38-gu-w4",
        action="store_true",
        help="In --w3w4-g64 / --sym-w3-g32 mode, disable L38 Gate+Up W4 promotion and use uniform W3 across all 40 layers (-64.0 MiB)",
    )
    ap.add_argument(
        "--w4-gu-layers",
        type=str,
        default=None,
        help="Comma/range layer indices whose Gate+Up uses W4 (TK=1, +64 MiB/layer), e.g. '0,1,3,15,38' or 'none' (default: '38')",
    )
    ap.add_argument(
        "--w3-dn-layers",
        type=str,
        default=None,
        help="Comma/range layer indices whose Down uses W3 (-32 MiB/layer vs W4), e.g. '4-6,8,10-37,39' for U1 16 GiB",
    )
    ap.add_argument(
        "--u1-16g",
        action="store_true",
        help="U1-16G preset (default when --w3w4-g64-moe-dir is passed without --s3d/--no-u1-16g; enables W3W3/W4W4 G64 + slim lm_head/MTP)",
    )
    ap.add_argument(
        "--no-u1-16g",
        action="store_true",
        help="Disable the default U1-16G preset for --w3w4-g64-moe-dir (use base W3W4_G64 / explicit flags)",
    )
    ap.add_argument(
        "--s3d",
        action="store_true",
        help="S3d 18 GiB preset (--w3w4-g64 --w4-gu-layers 0,1,2,3,6,7,9,12,14,38, FP16 lm_head, G32 MTP)",
    )
    ap.add_argument(
        "--u2-14g",
        action="store_true",
        help="U2-14G preset (40L uniform W3W3_G64 MoE + 30L GDN W4A8_G128 + 10L QSA W8A8 + W4A8_G128 lm_head + slim MTP)",
    )
    ap.add_argument(
        "--slim-lm-head-w8a8",
        action="store_true",
        help="Default-OFF slimming: quantize target lm_head [248320, 2048] to symmetric per-channel W8A8 via GemvW8a8LocalLM",
    )
    ap.add_argument(
        "--slim-lm-head-w4g128",
        action="store_true",
        help="Default-OFF slimming: quantize target lm_head [248320, 2048] to symmetric W4A8 G=128 via GemvW4a8LocalLM",
    )
    ap.add_argument(
        "--qsa-w8a8",
        action="store_true",
        help="Keep QSA self_attn.{q,k,v,o}_proj in per-channel W8A8 when --from-g128 provides AutoRound W4A8_G128 for GDN",
    )
    ap.add_argument(
        "--ista-non-moe-dir",
        type=Path,
        default=None,
        help="Optional directory with extracted ISTA-DASLab GGUF non-MoE tensors + manifest.json (uses ISTA weights across all 40L)",
    )
    ap.add_argument(
        "--emit-runtime-assets",
        action="store_true",
        help="Also emit embeddings.bin (+ ple_fp8.bin & ple_meta.json unless --skip-ple-fp8) directly from --bf16-dir/--checkpoint",
    )
    ap.add_argument(
        "--skip-ple-fp8",
        action="store_true",
        help="When --emit-runtime-assets is set, skip emitting ple_fp8.bin and ple_meta.json",
    )
    ap.add_argument(
        "--slim-l38-w3g16",
        action="store_true",
        help="Default-OFF slimming: quantize L38 MoE gate_up (Q5_K W8_G32 -> W3_G16 W3W2, -324.0 MiB)",
    )
    ap.add_argument(
        "--slim-mtp-w4g128",
        action="store_true",
        help="Default-OFF slimming: quantize mtp.layers.0 routed experts to W4A8 G=128 via fused MoeExpertSwigluDownW4a8LocalLM (-72.0 MiB)",
    )
    ap.add_argument(
        "--slim-mtp-qo-w8a8",
        action="store_true",
        help="Default-OFF slimming: quantize mtp.layers.0.self_attn.{q_proj,o_proj} in draft_s3/mtp_draft to per-channel W8A8 (-23.9 MiB)",
    )
    ap.add_argument(
        "--slim-tier1",
        action="store_true",
        help="Default-OFF Tier-1 slimming bundle (--slim-l38-w3g16 + --slim-mtp-w4g128 + --slim-mtp-qo-w8a8, -419.9 MiB total)",
    )
    args = ap.parse_args()

    _apply_w3w4_preset_defaults(args, ap)
    use_w3w4_g64 = bool(args.w3w4_g64 or args.w3w4_g64_moe_dir is not None)
    use_sym_w3_g32 = bool(args.sym_w3_g32 or args.sym_w3_g32_moe_dir is not None)
    use_sym_moe_ops = use_w3w4_g64 or use_sym_w3_g32
    if sum((args.q3k_moe_dir is not None, use_w3w4_g64, use_sym_w3_g32)) > 1:
        ap.error(
            "--q3k-moe-dir, --w3w4-g64/--w3w4-g64-moe-dir, and --sym-w3-g32/--sym-w3-g32-moe-dir are mutually exclusive"
        )
    if args.w4_gu_layers is not None and args.no_l38_gu_w4:
        ap.error(
            "--w4-gu-layers and --no-l38-gu-w4 are mutually exclusive (use --w4-gu-layers none for 0 W4 layers)"
        )
    if args.w4_gu_layers is not None and not use_sym_moe_ops:
        ap.error("--w4-gu-layers requires --w3w4-g64* or --sym-w3-g32*")
    if args.w3_dn_layers is not None and not use_sym_moe_ops:
        ap.error("--w3-dn-layers requires --w3w4-g64* or --sym-w3-g32*")
    if args.slim_lm_head_w8a8 and args.slim_lm_head_w4g128:
        ap.error("--slim-lm-head-w8a8 and --slim-lm-head-w4g128 are mutually exclusive")
    if (args.slim_lm_head_w8a8 or args.slim_lm_head_w4g128) and (
        args.use_head_screen or args.verify_greedy_argmax or args.greedy_argmax
    ):
        ap.error(
            "--slim-lm-head-w8a8/--slim-lm-head-w4g128 require non-greedy FP16 logit readout on target gears (default)"
        )
    if args.slim_tier1:
        args.slim_l38_w3g16 = True
        args.slim_mtp_w4g128 = True
        args.slim_mtp_qo_w8a8 = True
    if args.slim_l38_w3g16 and args.q3k_moe_dir is None:
        ap.error("--slim-l38-w3g16 requires --q3k-moe-dir")

    if args.checkpoint is None and args.bf16_dir is not None:
        args.checkpoint = args.bf16_dir
    if args.checkpoint is None:
        ap.error("Specify --checkpoint or --bf16-dir")
    if args.bf16_dir is not None and args.from_g128 is not None:
        ap.error("--bf16-dir (zero-G128 mode) and --from-g128 are mutually exclusive")
    if args.experts_root is None and args.q3k_moe_dir is None and not use_sym_moe_ops:
        ap.error(
            "--experts-root is required unless --q3k-moe-dir, --w3w4-g64*, or --sym-w3-g32* is specified"
        )

    validate_context(args.context)
    fuse_qsa_decode = os.getenv("QWEN4_FUSE_QSA_DECODE", "0")
    if fuse_qsa_decode not in ("0", "1"):
        ap.error("QWEN4_FUSE_QSA_DECODE must be 0 or 1")
    if fuse_qsa_decode == "1" and args.no_k8v8_inplace:
        ap.error("QWEN4_FUSE_QSA_DECODE=1 requires K8/V8 in-place")
    if args.use_head_screen and not args.verify_greedy_argmax:
        ap.error("--use-head-screen requires --verify-greedy-argmax")
    if args.use_draft_head_screen:
        if args.skip_draft or not args.build_draft_s3:
            ap.error(
                "--use-draft-head-screen requires --build-draft-s3 and enabled draft export"
            )
        if args.shortlist is not None or args.shortlist_size is not None:
            ap.error(
                "--use-draft-head-screen requires the default static draft vocabulary range"
            )
    scan_enabled = args.draft_scan_prefix is not None or args.draft_scan_cjk
    if scan_enabled and (
        not args.u2_14g
        or not args.build_draft_s3
        or args.skip_draft
        or not args.slim_lm_head_w4g128
        or args.use_draft_head_screen
    ):
        flag = "--draft-scan-cjk" if args.draft_scan_cjk else "--draft-scan-prefix"
        ap.error(
            f"{flag} requires U2 with a W4 G128 target and an enabled, unscreened draft_s3"
        )
    if args.shortlist is not None and args.shortlist_size is not None:
        ap.error("--shortlist and --shortlist-size are mutually exclusive")
    has_draft_vocab_range = any(
        x != 0
        for x in (
            args.draft_vocab_prefix_end,
            args.draft_vocab_mid_start,
            args.draft_vocab_mid_end,
            args.draft_vocab_tail_start,
        )
    )
    if has_draft_vocab_range and (
        args.shortlist is not None or args.shortlist_size is not None
    ):
        ap.error(
            "--draft-vocab-* range flags cannot be combined with --shortlist/--shortlist-size"
        )
    if args.shortlist is not None and not args.shortlist.is_file():
        ap.error("--shortlist must point to an existing ID file")
    if args.air_bank or args.air_layout:
        if not (args.air and args.air_bank and args.air_layout):
            ap.error("--air-bank and --air-layout must be supplied together with --air")
    if args.air:
        if args.package_dir is None or args.skip_compile or args.reuse_atc_prefill:
            ap.error("--air requires --package-dir and compilation of all gears")
        if args.prefill_rows not in (2048, 4096):
            ap.error("--air requires base prefill 4096 or 2048 and no attention mask")
        required = json.loads(
            (args.model_root / "fused_ops/providers.json").read_text()
        )
        available = json.loads((args.providers / "providers.json").read_text())
        # The text-only AIR graphs do not use the separate vision encoder.
        text_providers = {
            entry for entry in required if not entry.startswith("vision_")
        }
        if fuse_qsa_decode == "0":
            text_providers = {
                item
                for item in text_providers
                if not item.startswith("qsa_decode_fused_")
            }
        ple_fusion = os.getenv("QWEN4_PLE_PREFILL_FUSED", "0")
        if ple_fusion not in ("0", "4"):
            ap.error("QWEN4_PLE_PREFILL_FUSED must be 0 or 4")
        # v4 still needs the original Gate and Conv providers for the 128-row tail.
        if ple_fusion == "0":
            text_providers = {
                item
                for item in text_providers
                if not item.startswith("ple_value_prefill_")
            }
        if not (args.use_head_screen or args.use_draft_head_screen):
            text_providers = {
                item
                for item in text_providers
                if not item.startswith("lm_head_refine_")
            }
        if os.environ.get("QWEN4_FUSE_QSA_GATE", "0") != "1":
            text_providers = {
                item
                for item in text_providers
                if not item.startswith("qsa_gate_w8a8_live_")
            }
        if os.environ.get("QWEN4_FUSE_GDN_W8_OUT", "0") != "1":
            text_providers = {
                item
                for item in text_providers
                if not item.startswith("gdn_out_fused_w8a8_")
            }
        if os.getenv("QWEN4_FUSE_GDN_Z") != "1":
            text_providers = {
                item
                for item in text_providers
                if not item.startswith("gdn_recurrent_zw8a8_")
            }
        if os.getenv("CANN_LM_QSA_PREFILL_APPEND_TOPK") != "1":
            text_providers = {
                item
                for item in text_providers
                if not item.startswith("qsa_index_append_top_k_")
            }
        if os.getenv("CANN_LM_QSA_PREFILL_PREPARE_COMPRESS") != "1":
            text_providers = {
                item
                for item in text_providers
                if not item.startswith("qsa_prepare_compress_")
            }
        if args.q3k_moe_dir is None:
            text_providers = {
                item
                for item in text_providers
                if not item.startswith(
                    (
                        "moe_expert_swiglu_down_q3k_local_lm",
                        "moe_routed_swiglu_down_q3k_local_lm",
                    )
                )
            }
        if use_sym_moe_ops:
            text_providers.update(
                {
                    "moe_expert_swiglu_down_w3w4g64_local_lm/packages/vendors/moe_expert_swiglu_down_w3w4g64_local_lm",
                    "moe_routed_swiglu_down_w3w4g64_local_lm/packages/vendors/moe_routed_swiglu_down_w3w4g64_local_lm",
                }
            )
        else:
            text_providers = {
                item
                for item in text_providers
                if not item.startswith(
                    (
                        "moe_expert_swiglu_down_w3w4g64_local_lm",
                        "moe_routed_swiglu_down_w3w4g64_local_lm",
                    )
                )
            }
        extra_opp_names = {p.as_posix() for p in args.extra_opp}
        avail_set = set(available)
        missing = sorted(
            item
            for item in (text_providers - avail_set)
            if not any(
                eo.endswith(item) or eo.endswith(item.split("/")[0])
                for eo in extra_opp_names
            )
        )
        if missing:
            ap.error(
                f"Rebuild the X90 providers with fused_ops/build_ops.sh all. Missing: {missing}"
            )
        if args.package_dir.exists() or args.output.exists():
            ap.error("--air requires new --output and --package-dir paths")
    py_bin = str(Path(sys.executable).resolve().parent)
    py_lib = str(Path(sys.executable).resolve().parent.parent / "lib")
    os.environ["PATH"] = f"{py_bin}:{os.environ.get('PATH', '')}".rstrip(":")
    os.environ["LD_LIBRARY_PATH"] = (
        f"{py_lib}:/usr/local/lib64:{os.environ.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    )
    opp_path = validate_compile_env(
        args.relocate_python, os.environ, args.skip_compile, args.ascend_opp_path
    )

    import torch

    local_root = args.model_root.resolve()
    compiler_dir = local_root / "graph"
    script_dir = Path(__file__).resolve().parent
    if str(script_dir) not in sys.path:
        sys.path.append(str(script_dir))
    sys.path.insert(0, str(local_root))
    sys.path.insert(0, str(compiler_dir))

    from compiler.epair import compile_epair
    from draft_cache_graph import add_cache_inputs, append_draft_cache
    from epair_256k_passes import fuse_hc_block_fp16, patch_epair_k8v8_inplace
    from gated_residual_graph import GatedResidualGraph, HIDDEN, RESIDUAL
    from gdn_prefill_layer_graph import WIDTHS as GDN_PREFILL_WIDTHS
    from hc_boundary_fusion import fuse_hc_boundaries
    from mtp_input_graph import NativeMtpInput
    from native_graph import epair_metadata, graph_writer
    from output_head_graph import (
        TextReadout,
        validate_vocab_range,
        vocab_range_token_ids,
    )
    from packed_qsa_graph import append_attention as append_qsa
    from qsa_layer_graph import QsaAttention
    from qsa_native_graph import COMPRESS, INDEX_WIDTH
    from qsa_prefill_graph import CAPACITY
    from routed_moe_graph import RoutedMoe
    from w4a8_graph import (
        G128Checkpoint,
        QsaW8a8OverlayCheckpoint,
        load_packers,
        open_checkpoint,
    )

    extra_prefill_rows: list[int] = []
    if args.extra_prefill_rows.strip():
        seen_rows = {args.prefill_rows}
        for tok in args.extra_prefill_rows.split(","):
            tok = tok.strip()
            if not tok:
                continue
            r = int(tok)
            if r not in GDN_PREFILL_WIDTHS:
                raise ValueError(
                    f"Unsupported --extra-prefill-rows value {r}; valid: {GDN_PREFILL_WIDTHS}"
                )
            if r not in seen_rows:
                seen_rows.add(r)
                extra_prefill_rows.append(r)

    if args.air and not set(extra_prefill_rows) <= {
        128,
        256,
        512,
        1024,
        2048,
        4096,
        8192,
    }:
        ap.error("Unsupported extra AIR prefill width")
    max_prefill_rows = max([args.prefill_rows, *extra_prefill_rows])
    draft_prefill_rows = (
        args.draft_prefill_rows
        if args.draft_prefill_rows > 0
        else min(max_prefill_rows, 8192)
    )
    if draft_prefill_rows not in GDN_PREFILL_WIDTHS:
        raise ValueError(
            f"Unsupported --draft-prefill-rows value {draft_prefill_rows}; valid: {GDN_PREFILL_WIDTHS}"
        )
    ckpt_source = (
        args.from_g128
        if args.from_g128 is not None
        else (args.bf16_dir or args.checkpoint)
    )
    checkpoint = open_checkpoint(ckpt_source)
    if args.qsa_w8a8 and args.from_g128 is not None:
        if isinstance(checkpoint, G128Checkpoint):
            sibling_w8 = args.from_g128.parent / "g128_attn_w8a8"
            w8_ckpt = (
                open_checkpoint(sibling_w8)
                if (sibling_w8 / "index.json").is_file()
                else None
            )
            checkpoint = QsaW8a8OverlayCheckpoint(checkpoint, w8_ckpt=w8_ckpt)
    if args.ista_non_moe_dir is not None:
        from ista_gguf_checkpoint import IstaGgufCheckpoint

        checkpoint = IstaGgufCheckpoint(checkpoint, args.ista_non_moe_dir)
    cfg = checkpoint.config["text_config"]
    use_draft_greedy = args.draft_greedy_argmax or args.greedy_argmax
    if args.shortlist is not None:
        shortlist_ids = load_shortlist(args.shortlist, cfg["vocab_size"])
    elif args.shortlist_size is not None:
        from generate_weights import _extract_special_ids, build_mtp_shortlist

        tok_for_shortlist = resolve_tokenizer_path(args.tokenizer, args.checkpoint)
        if not tok_for_shortlist.is_file():
            ap.error(
                f"--shortlist-size requires an existing tokenizer.json (not found at {tok_for_shortlist})"
            )
        extra_ids = set(_extract_special_ids(checkpoint.config)) | {248044, 248046}
        shortlist_ids = build_mtp_shortlist(
            tok_for_shortlist,
            size=args.shortlist_size,
            vocab_size=cfg["vocab_size"],
            extra_ids=extra_ids,
        ).tolist()
    elif has_draft_vocab_range or args.build_draft_s3:
        vocab_size = int(cfg["vocab_size"])
        if not has_draft_vocab_range:
            if vocab_size >= 131072:
                args.draft_vocab_prefix_end = 16384
                args.draft_vocab_mid_start = 94208
                args.draft_vocab_mid_end = 126976
                args.draft_vocab_tail_start = vocab_size - 512
                print(
                    f"[draft_s3] defaulting to bilingual zero-duplication vocab range "
                    f"[0:{args.draft_vocab_prefix_end}) U "
                    f"[{args.draft_vocab_mid_start}:{args.draft_vocab_mid_end}) U "
                    f"[{args.draft_vocab_tail_start}:{vocab_size})",
                    flush=True,
                )
            else:
                args.draft_vocab_prefix_end = (
                    16384 if vocab_size > 16896 else max(512, (vocab_size // 2) & ~511)
                )
                args.draft_vocab_mid_start = 0
                args.draft_vocab_mid_end = 0
                args.draft_vocab_tail_start = vocab_size - 512
                print(
                    f"[draft_s3] defaulting to zero-duplication vocab range "
                    f"[0:{args.draft_vocab_prefix_end}) U [{args.draft_vocab_tail_start}:{vocab_size})",
                    flush=True,
                )
            has_draft_vocab_range = True
        p_end = int(args.draft_vocab_prefix_end)
        m_start = int(args.draft_vocab_mid_start)
        m_end = int(args.draft_vocab_mid_end)
        t_start = int(args.draft_vocab_tail_start)
        validate_vocab_range(
            vocab_size, p_end, t_start, mid_start=m_start, mid_end=m_end
        )
        if args.use_draft_head_screen:
            from head_screen import validate_draft_screen

            validate_draft_screen(vocab_size, (p_end, m_start, m_end, t_start), True)
        # draft_s3 requires mtp_shortlist_ids.bin (for engine token remap + NPU shortlist embedding gather).
        # Standalone greedy mtp_draft emits true full-vocab IDs directly when no shortlist file is needed.
        need_shortlist_map = args.build_draft_s3 or (not use_draft_greedy)
        shortlist_ids = (
            vocab_range_token_ids(
                vocab_size, p_end, t_start, mid_start=m_start, mid_end=m_end
            )
            if need_shortlist_map
            else None
        )
    else:
        shortlist_ids = None
    if (
        (use_draft_greedy or args.build_draft_s3)
        and shortlist_ids is not None
        and len(shortlist_ids) % 64 != 0
    ):
        raise ValueError(
            f"NPU draft greedy argmax requires shortlist size divisible by 64, got {len(shortlist_ids)}"
        )
    if scan_enabled:
        scan_bounds = draft_scan_ranges(
            args.draft_scan_prefix,
            shortlist_ids,
            int(cfg["vocab_size"]),
            cjk=args.draft_scan_cjk,
        )
    kinds = cfg["layer_types"]
    if args.layers.strip().lower() == "all":
        src_layers = list(range(len(kinds)))
    else:
        src_layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]

    experts_map: dict[int, Path | None] = {}
    if args.experts_root is None:
        for i in src_layers:
            experts_map[i] = None
    elif args.experts_root.is_file():
        raw_map = json.loads(args.experts_root.read_text())
        for k, v in raw_map.items():
            experts_map[int(k)] = Path(v)
    elif (args.experts_root / "g128_x90_w4_fz.json").is_file():
        for i in src_layers:
            experts_map[i] = args.experts_root
    else:
        for i in src_layers:
            experts_map[i] = args.experts_root / f"layer-{i:02d}"

    args.output.mkdir(parents=True, exist_ok=True)
    if shortlist_ids is not None:
        np.asarray(shortlist_ids, dtype="<i4").tofile(
            args.output / "mtp_shortlist_ids.bin"
        )
    ops_dir = local_root / "fused_ops"
    writer, archive = graph_writer(ops_dir), epair_metadata()
    quantize, pack = load_packers(ops_dir)

    provider_paths: list[Path] = []
    opts: tuple[str, ...] = ()
    if not args.skip_compile:
        provider_paths = [
            args.providers / item
            for item in json.loads((args.providers / "providers.json").read_text())
        ]
        provider_paths.extend(args.extra_opp)
        share_ops = (
            "GE_MOBILE_WEIGHT_SHARE_OPS="
            "GemvW4a8LocalLM,GemvFp16LocalLM,LmHeadFp16LocalLM,LmHeadRefineLocalLM,"
            "Fp16MatmulNzPrefillLocalLM,"
            "GemvW8a8LocalLM,MatmulW8a8LiveLocalLM,"
            "MhcAddRmsNormDownInjectLocalLM,MhcUpMixNzQuantLocalLM,"
            "MhcUpProjLocalLM,MhcBlockQuantDecodeLocalLM,MhcDownInjectProjLocalLM,"
            "MoeRouterDispatchSharedDecodeLocalLM,MoeRouterSharedSwigluLocalLM,MoeRoutedSwigluDownW4a8LocalLM,"
            "MoeExpertSwigluDownW4a8LocalLM,MoeExpertSwigluDownW4a8G32LocalLM,"
            "MoeExpertSwigluDownQ3kLocalLM,MoeRoutedSwigluDownQ3kLocalLM,"
            "MoeExpertSwigluDownW3w4g64LocalLM,MoeRoutedSwigluDownW3w4g64LocalLM,"
            "W4a8QkvConv1dDecodeLocalLM,W4a8QkvConv1dSiluSplitLocalLM,"
            "W8a8QkvConv1dDecodeLocalLM,W8a8QkvConv1dSiluSplitLocalLM,"
            "MatmulFp16GdnGateLocalLM,GdnOutFusedW4a8LocalLM,GdnOutFusedW8a8LocalLM,"
            "W4a8QsaQGateNormRopeLocalLM,W4a8QsaKvNormRopeAppendLocalLM,"
            "Fp16QsaIdxPrepAppendLocalLM,QsaOutFusedW4a8LocalLM,"
            "MtpDualRmsNormMatmulLocalLM,MtpQsaKvProjRopeLocalLM"
        )
        if os.getenv("QWEN4_FUSE_GDN_Z") == "1":
            share_ops += ",GdnRecurrentZW8a8LocalLM"
        if os.getenv("QWEN4_PLE_PREFILL_FUSED", "0") == "4":
            share_ops += ",PleValuePrefillLocalLM"
        opt_list = [
            "ASCEND_RT_VISIBLE_DEVICES=",
            f"ASCEND_OPP_PATH={opp_path}",
            share_ops,
        ]
        if not os.environ.get("GE_FUSION_SWITCH_FILE", "").strip():
            default_fusion = (
                Path(__file__).resolve().parents[2]
                / "converter/export/csrc/tools/fusion_autoub_off.cfg"
            )
            if default_fusion.is_file():
                opt_list.append(
                    f"GE_FUSION_SWITCH_FILE={default_fusion.resolve(strict=True)}"
                )
        opts = tuple(opt_list)

    air_package = None
    if args.air:
        from compiler.epair_air import AirPackage, CompileConfig

        config = CompileConfig(args.compiler, args.cann_env, provider_paths, opp_path)
        air_package = AirPackage(
            args.package_dir, config, args.air_bank, args.air_layout
        )
        writer = partial(
            writer, bank=air_package, defer_tk0_w4a8=args.interleaved_w4a8_unified
        )

    def maybe_compile(tag: str, ep_dir: Path) -> None:
        if args.skip_compile:
            return
        if air_package is not None:
            rows = {
                "prefill": args.prefill_rows,
                "draft_prefill": draft_prefill_rows,
                "mtp_draft": 1,
                "draft_s3": 1,
                "verify_s4": 4,
            }
            rows.update({f"prefill_s{width}": width for width in extra_prefill_rows})
            omc = air_package.compile(
                tag, rows[tag], ep_dir, args.output / f"atc_{tag}"
            )
        else:
            omc = compile_epair(
                args.compiler,
                args.cann_env,
                ep_dir / "prefill_ep_json_with_ascend_ir.json",
                ep_dir / "weight_info.json",
                args.output / f"atc_{tag}",
                opp=provider_paths,
                options=opts,
            )
        raw = omc.read_bytes()
        aicpu = raw.count(b"aicpu_tf_kernel")
        print(f"COMPILED {tag} -> {omc} ({len(raw)} bytes, aicpu={aicpu})", flush=True)
        if aicpu != 0:
            raise RuntimeError(
                f"Compiled {tag} contains {aicpu} aicpu_tf_kernel CPU fallbacks: {omc}"
            )
        if not args.keep_epair:
            weights_bin = ep_dir / "weights.bin"
            if weights_bin.is_file():
                weights_bin.unlink()

    # Write cann-local-lm model.json upfront before compilation
    emb_rel_name = (
        args.embeddings.name if args.embeddings is not None else "embeddings.bin"
    )
    meta_cfg = checkpoint.config
    if "vision_config" not in meta_cfg and (args.checkpoint / "config.json").is_file():
        src_cfg = json.loads(
            (args.checkpoint / "config.json").read_text(encoding="utf-8")
        )
        if "vision_config" in src_cfg:
            meta_cfg = src_cfg
    meta = build_model_meta(
        meta_cfg,
        src_layers,
        args.prefill_rows,
        args.context,
        args.context,
        emb_rel_name,
        mrope=args.mrope,
    )
    if args.use_draft_head_screen:
        meta["draft_head"] = "approximate_w4a8_g128_top2x64_fp16_compact49664"
    if args.use_head_screen:
        meta["verify_head"] = "approximate_w4a8_g128_top2x64_fp16_greedy"
    (args.output / "model.json").write_text(json.dumps(meta, indent=2) + "\n")

    with torch.inference_mode():
        readout = TextReadout(
            checkpoint,
            quantize,
            pack,
            use_head_screen=args.use_head_screen,
            use_draft_head_screen=args.use_draft_head_screen,
            slim_w8a8=args.slim_lm_head_w8a8,
            slim_w4g128=args.slim_lm_head_w4g128,
        )
        rope_layer = QsaAttention(
            checkpoint, kinds.index("full_attention"), quantize, pack
        )
        rotary_table_rows = CAPACITY if (args.air and not args.mrope) else args.context
        rotary_table = (
            rope_layer.rope_factors(torch.arange(rotary_table_rows, dtype=torch.int32))
            .contiguous()
            .numpy()
        )
        (args.output / "rotary.bin").write_bytes(
            np.ascontiguousarray(rotary_table[: args.context], dtype="<f2").tobytes()
        )

        if args.reuse_atc_prefill is None:
            ep_prefill = build_gear(
                args.prefill_rows,
                args.output / "prefill",
                checkpoint,
                src_layers,
                experts_map,
                args.context,
                writer,
                archive,
                quantize,
                pack,
                readout,
                rotary_table,
                greedy_argmax=args.greedy_argmax,
                mrope=args.mrope,
                q3k_moe_dir=args.q3k_moe_dir,
                w3w4_g64=use_w3w4_g64,
                w3w4_g64_moe_dir=args.w3w4_g64_moe_dir,
                sym_w3_g32=use_sym_w3_g32,
                sym_w3_g32_dir=args.sym_w3_g32_moe_dir,
                w3w4_l38_gu_w4=not args.no_l38_gu_w4,
                w4_gu_layers=args.w4_gu_layers,
                w3_dn_layers=args.w3_dn_layers,
                slim_l38_w3g16=args.slim_l38_w3g16,
            )
            if not args.no_k8v8_inplace:
                patch_epair_k8v8_inplace(ep_prefill, "prefill")
            if not args.no_fuse_hc_narrow:
                fuse_hc_block_fp16(ep_prefill, "prefill")
            if args.interleaved_w4a8_unified:
                from graph.interleaved_w4a8_patch import patch_epair_interleaved_w4a8

                _sdirs = [
                    p
                    for p in (args.package_dir, args.from_g128, args.output)
                    if p is not None
                ]
                patch_epair_interleaved_w4a8(ep_prefill, "prefill", search_dirs=_sdirs)
            maybe_compile("prefill", ep_prefill)

        for extra_rows in extra_prefill_rows:
            tag = f"prefill_s{extra_rows}"
            ep_extra = build_gear(
                extra_rows,
                args.output / tag,
                checkpoint,
                src_layers,
                experts_map,
                args.context,
                writer,
                archive,
                quantize,
                pack,
                readout,
                rotary_table,
                greedy_argmax=args.greedy_argmax,
                mrope=args.mrope,
                q3k_moe_dir=args.q3k_moe_dir,
                w3w4_g64=use_w3w4_g64,
                w3w4_g64_moe_dir=args.w3w4_g64_moe_dir,
                sym_w3_g32=use_sym_w3_g32,
                sym_w3_g32_dir=args.sym_w3_g32_moe_dir,
                w3w4_l38_gu_w4=not args.no_l38_gu_w4,
                w4_gu_layers=args.w4_gu_layers,
                w3_dn_layers=args.w3_dn_layers,
                slim_l38_w3g16=args.slim_l38_w3g16,
            )
            if not args.no_k8v8_inplace:
                patch_epair_k8v8_inplace(ep_extra, tag)
            if not args.no_fuse_hc_narrow:
                fuse_hc_block_fp16(ep_extra, tag)
            if args.interleaved_w4a8_unified:
                from graph.interleaved_w4a8_patch import patch_epair_interleaved_w4a8

                _sdirs = [
                    p
                    for p in (args.package_dir, args.from_g128, args.output)
                    if p is not None
                ]
                patch_epair_interleaved_w4a8(ep_extra, tag, search_dirs=_sdirs)
            maybe_compile(tag, ep_extra)

        draft_proj = NativeMtpInput(checkpoint, quantize, pack)
        draft_qsa = QsaAttention(
            checkpoint,
            0,
            quantize,
            pack,
            draft=True,
            slim_qo_w8a8=args.slim_mtp_qo_w8a8,
        )

        ep_verify = build_gear(
            4,
            args.output / "verify_s4",
            checkpoint,
            src_layers,
            experts_map,
            args.context,
            writer,
            archive,
            quantize,
            pack,
            readout,
            rotary_table,
            is_verify=True,
            draft_pair=(draft_proj, draft_qsa),
            verify_greedy_argmax=args.verify_greedy_argmax,
            mrope=args.mrope,
            q3k_moe_dir=args.q3k_moe_dir,
            w3w4_g64=use_w3w4_g64,
            w3w4_g64_moe_dir=args.w3w4_g64_moe_dir,
            sym_w3_g32=use_sym_w3_g32,
            sym_w3_g32_dir=args.sym_w3_g32_moe_dir,
            w3w4_l38_gu_w4=not args.no_l38_gu_w4,
            w4_gu_layers=args.w4_gu_layers,
            w3_dn_layers=args.w3_dn_layers,
            slim_l38_w3g16=args.slim_l38_w3g16,
        )
        if not args.no_k8v8_inplace:
            patch_epair_k8v8_inplace(
                ep_verify, "verify_s4", keep_draft_kv_sync_out=True
            )
        if not args.no_fuse_hc_narrow:
            fuse_hc_block_fp16(ep_verify, "verify_s4")
        if args.interleaved_w4a8_decode or args.interleaved_w4a8_unified:
            from graph.interleaved_w4a8_patch import patch_epair_interleaved_w4a8

            _sdirs = [
                p
                for p in (args.package_dir, args.from_g128, args.output)
                if p is not None
            ]
            patch_epair_interleaved_w4a8(ep_verify, "verify_s4", search_dirs=_sdirs)
        maybe_compile("verify_s4", ep_verify)

        if not args.skip_draft:
            use_subset_draft_head = (
                args.slim_lm_head_w8a8
                or args.slim_lm_head_w4g128
                or not (shortlist_ids is None or has_draft_vocab_range)
            )
            draft_readout = (
                TextReadout(
                    checkpoint,
                    quantize,
                    pack,
                    subset=shortlist_ids,
                    use_draft_head_screen=args.use_draft_head_screen,
                )
                if use_subset_draft_head
                else readout
            )
            dmoe = RoutedMoe(
                checkpoint,
                args.experts_root or args.checkpoint,
                quantize,
                pack,
                prefix="mtp.layers.0.",
                mtp_expert_group=(128 if args.slim_mtp_w4g128 else 32),
            )
            d_p_end = 0 if use_subset_draft_head else args.draft_vocab_prefix_end
            d_t_start = 0 if use_subset_draft_head else args.draft_vocab_tail_start
            d_m_start = 0 if use_subset_draft_head else args.draft_vocab_mid_start
            d_m_end = 0 if use_subset_draft_head else args.draft_vocab_mid_end
            use_compact_draft_idx = bool(
                not use_subset_draft_head
                and has_draft_vocab_range
                and shortlist_ids is not None
            )
            if args.build_draft_s3:
                from mtp_draft_graph import build_draft_s3_epair

                if scan_enabled:
                    head = draft_readout.head
                    if (
                        not use_subset_draft_head
                        or use_compact_draft_idx
                        or not head.is_fp16
                        or (head.k, head.n) != (2048, 49664)
                    ):
                        raise ValueError(
                            "Draft scan requires the packed 2048x49664 FP16 head with physical indices"
                        )
                    d_p_end, d_m_start, d_m_end, d_t_start = scan_bounds
                ep_s3 = build_draft_s3_epair(
                    args.output / "draft_s3",
                    writer=writer,
                    archive=archive,
                    checkpoint=checkpoint,
                    vocab=int(cfg["vocab_size"]),
                    shortlist_ids=shortlist_ids,
                    draft_proj=draft_proj,
                    draft_qsa=draft_qsa,
                    dmoe=dmoe,
                    draft_readout=draft_readout,
                    prefix_end=d_p_end,
                    tail_start=d_t_start,
                    mid_start=d_m_start,
                    mid_end=d_m_end,
                    compact_idx=use_compact_draft_idx,
                    k8v8_inplace=not args.no_k8v8_inplace,
                    fuse_hc_narrow=not args.no_fuse_hc_narrow,
                    capacity=args.context,
                )
                maybe_compile("draft_s3", ep_s3)
            else:
                ep_mtp_root = args.output / "mtp_draft"
                if ep_mtp_root.exists():
                    shutil.rmtree(ep_mtp_root)
                ep_mtp_root.mkdir(parents=True)
                g_mtp = GatedResidualGraph(
                    writer(archive),
                    1,
                    "draft_step",
                    narrow_up_packed=True,
                    narrow_down_inject_cube=True,
                )
                g_mtp.input("target_residual", (1, RESIDUAL))
                g_mtp.input("next_embedding", (1, HIDDEN))
                dnames = add_cache_inputs(g_mtp, args.context)
                embedded, _, _ = draft_proj.append(
                    g_mtp, "target_residual", "next_embedding"
                )
                attended, banks, tail_ckpt = append_qsa(
                    g_mtp,
                    draft_qsa,
                    embedded,
                    dnames,
                    "draft_tail",
                    "draft_rope",
                    "draft_group_rope",
                    "draft_extent",
                )
                draft_hidden, _, _ = dmoe.append(
                    g_mtp, attended, scope="draft_step_moe", narrow_hc_projections=True
                )
                dhead = GatedResidualGraph(
                    g_mtp.graph,
                    1,
                    "draft_step_head",
                    narrow_up_packed=True,
                    narrow_down_inject_cube=True,
                )
                dhead.specs = g_mtp.specs
                primary_draft_out = append_draft_readout(
                    dhead,
                    draft_readout,
                    draft_hidden,
                    greedy_argmax=use_draft_greedy,
                    prefix_end=d_p_end,
                    tail_start=d_t_start,
                    mid_start=d_m_start,
                    mid_end=d_m_end,
                    compact_idx=use_compact_draft_idx,
                )
                tail_3d = add_slice(
                    g_mtp,
                    "pick_draft_tail",
                    tail_ckpt,
                    (1, 0, 0),
                    (1, COMPRESS, INDEX_WIDTH),
                    "DT_FLOAT16",
                )
                next_tail = add_reshape(
                    g_mtp,
                    "pick_draft_tail_2d",
                    tail_3d,
                    (COMPRESS, INDEX_WIDTH),
                    "DT_FLOAT16",
                )
                d_k, d_s, d_v, d_idx = banks
                ep_mtp = ep_mtp_root / "epair"
                g_mtp.graph.save(
                    ep_mtp,
                    [primary_draft_out, draft_hidden, d_k, d_v, d_s, d_idx, next_tail],
                )
                doc_m = json.loads(
                    (ep_mtp / "prefill_ep_json_with_ascend_ir.json").read_text()
                )
                fuse_hc_boundaries(doc_m["graph_module"])
                (ep_mtp / "prefill_ep_json_with_ascend_ir.json").write_text(
                    json.dumps(doc_m, separators=(",", ":")) + "\n"
                )
                if not args.no_k8v8_inplace:
                    patch_epair_k8v8_inplace(ep_mtp, "mtp_draft")
                if not args.no_fuse_hc_narrow:
                    fuse_hc_block_fp16(ep_mtp, "mtp_draft")
                maybe_compile("mtp_draft", ep_mtp)

            ep_dpf_root = args.output / "draft_prefill"
            if ep_dpf_root.exists():
                shutil.rmtree(ep_dpf_root)
            ep_dpf_root.mkdir(parents=True)
            g_dpf = GatedResidualGraph(
                writer(archive),
                draft_prefill_rows,
                "draft_prefill",
                narrow_up_packed=False,
                wide_upmix_last_live="last_live_row",
            )
            g_dpf.input("target_residual", (draft_prefill_rows, RESIDUAL))
            # Match prefill input_embed rank/shape (1, rows, HIDDEN) for direct zero-copy ION binding.
            g_dpf.input("next_embedding", (1, draft_prefill_rows, HIDDEN))
            dnames_p = add_cache_inputs(g_dpf, args.context)
            g_dpf.input("last_live_row", (1,), dtype="DT_INT32")
            g_dpf.input("previous_target_residual", (1, RESIDUAL))
            g_dpf.input("draft_shift_mode", (1,), dtype="DT_INT32")
            g_dpf.input("draft_last_target_row", (1,), dtype="DT_INT32")
            banks_p, tail_ckpt_p, dp_last_residual = append_draft_cache(
                g_dpf,
                draft_proj,
                draft_qsa,
                "target_residual",
                "next_embedding",
                dnames_p,
                "draft_tail",
                "draft_rope",
                "draft_group_rope",
                "draft_extent",
                last_live="last_live_row",
                previous_residual="previous_target_residual",
                shift_mode="draft_shift_mode",
                last_target_row="draft_last_target_row",
            )
            dp_k, dp_s, dp_v, dp_idx = banks_p
            dp_tail_3d = add_slice(
                g_dpf,
                "pick_draft_tail",
                tail_ckpt_p,
                (4, 0, 0),
                (1, COMPRESS, INDEX_WIDTH),
                "DT_FLOAT16",
            )
            dp_next_tail = add_reshape(
                g_dpf,
                "pick_draft_tail_2d",
                dp_tail_3d,
                (COMPRESS, INDEX_WIDTH),
                "DT_FLOAT16",
            )
            ep_dpf = ep_dpf_root / "epair"
            g_dpf.graph.save(
                ep_dpf, [dp_k, dp_v, dp_s, dp_idx, dp_next_tail, dp_last_residual]
            )
            doc_p = json.loads(
                (ep_dpf / "prefill_ep_json_with_ascend_ir.json").read_text()
            )
            fuse_hc_boundaries(doc_p["graph_module"])
            (ep_dpf / "prefill_ep_json_with_ascend_ir.json").write_text(
                json.dumps(doc_p, separators=(",", ":")) + "\n"
            )
            if not args.no_k8v8_inplace:
                patch_epair_k8v8_inplace(
                    ep_dpf, "draft_prefill", keep_draft_kv_sync_out=True
                )
            maybe_compile("draft_prefill", ep_dpf)

    if args.skip_compile:
        if args.emit_runtime_assets:
            from generate_weights import (
                discover_hf_weight_map,
                emit_embeddings_from_hf,
                emit_ple_fp8_from_bf16,
            )

            hf_src = (args.bf16_dir or args.checkpoint).resolve()
            hf_wm = discover_hf_weight_map(hf_src)
            hf_cfg = json.loads((hf_src / "config.json").read_text(encoding="utf-8"))
            emit_embeddings_from_hf(hf_src, hf_wm, args.output)
            if not args.skip_ple_fp8:
                emit_ple_fp8_from_bf16(hf_src, hf_wm, hf_cfg, args.output)
        return

    if args.package_dir is not None:
        pkg = args.package_dir
        if air_package is not None:
            air_package.finish()
            extra_prefill_omcs = [f"prefill_s{r}.omc" for r in extra_prefill_rows]
            if args.build_draft_s3 and not args.skip_draft:
                extra_prefill_omcs.append("draft_s3.omc")
        else:
            if pkg.exists():
                shutil.rmtree(pkg)
            pkg.mkdir(parents=True, exist_ok=True)
            atc_prefill_dir = (
                args.reuse_atc_prefill
                if args.reuse_atc_prefill is not None
                else (args.output / "atc_prefill")
            )
            reloc_script = Path(__file__).resolve().with_name("relocate_shared_w0.py")
            reloc_cmd = [
                str(args.relocate_python),
                "-u",
                str(reloc_script),
                "--model-root",
                str(args.model_root),
                "--atc-prefill",
                str(atc_prefill_dir),
                "--output-pkg",
                str(pkg),
            ]
            extra_prefill_omcs: list[str] = []
            for extra_rows in extra_prefill_rows:
                omc_name = f"prefill_s{extra_rows}.omc"
                extra_prefill_omcs.append(omc_name)
                reloc_cmd.extend(
                    [
                        "--extra-atc",
                        f"{omc_name}={args.output / f'atc_prefill_s{extra_rows}'}",
                    ]
                )
            extra_targets = [("verify_s4.omc", "verify_s4")]
            if not args.skip_draft:
                if args.build_draft_s3:
                    extra_targets.extend(
                        [
                            ("draft_s3.omc", "draft_s3"),
                            ("draft_prefill.omc", "draft_prefill"),
                        ]
                    )
                else:
                    extra_targets.extend(
                        [
                            ("mtp_draft.omc", "mtp_draft"),
                            ("draft_prefill.omc", "draft_prefill"),
                        ]
                    )
            for extra_name, extra_tag in extra_targets:
                reloc_cmd.extend(
                    ["--extra-atc", f"{extra_name}={args.output / f'atc_{extra_tag}'}"]
                )
            subprocess.run(reloc_cmd, check=True)
        dst_rot = pkg / "rotary.bin"
        shutil.copyfile(args.output / "rotary.bin", dst_rot)
        dst_rot.chmod(0o644)
        if shortlist_ids is not None:
            np.asarray(shortlist_ids, dtype="<i4").tofile(pkg / "mtp_shortlist_ids.bin")
        shutil.copyfile(args.output / "model.json", pkg / "model.json")
        (pkg / "model.json").chmod(0o644)
        testcase = {
            "tokenizer_type": "Qwen",
            "tokenizer_path": f"{args.device_dir}/tokenizer.json",
            "model_path_prefill": f"{args.device_dir}/prefill.omc",
            "model_path_decode": "",
            "model_meta_config": f"{args.device_dir}/model.json",
            "model_weight_dir_prefill": f"{args.device_dir}/weight",
            "model_weight_dir_decode": f"{args.device_dir}/weight",
            "sentences": [
                {
                    "prompt": "Hello",
                    "seed": 42,
                    "topK": 1,
                    "topP": 1.0,
                    "temperature": 1.0,
                    "maxGenTokens": 16,
                    "repetitionPenalty": 1.0,
                    "stopSeq": [],
                }
            ],
        }
        (pkg / "testcase.json").write_text(json.dumps(testcase, indent=2) + "\n")
        if args.emit_runtime_assets:
            from generate_weights import (
                discover_hf_weight_map,
                emit_embeddings_from_hf,
                emit_ple_fp8_from_bf16,
            )

            hf_src = (args.bf16_dir or args.checkpoint).resolve()
            hf_wm = discover_hf_weight_map(hf_src)
            hf_cfg = json.loads((hf_src / "config.json").read_text(encoding="utf-8"))
            if args.embeddings is None:
                emit_embeddings_from_hf(hf_src, hf_wm, pkg)
            if not args.skip_ple_fp8:
                emit_ple_fp8_from_bf16(hf_src, hf_wm, hf_cfg, pkg)
        if args.embeddings is not None and args.embeddings.is_file():
            dst_emb = pkg / emb_rel_name
            shutil.copyfile(args.embeddings, dst_emb)
            dst_emb.chmod(0o644)
        tok = resolve_tokenizer_path(args.tokenizer, args.checkpoint)
        if tok.is_file():
            shutil.copyfile(tok, pkg / "tokenizer.json")
            (pkg / "tokenizer.json").chmod(0o644)
        verify_package(
            pkg,
            require_embeddings=(
                args.embeddings is not None or args.emit_runtime_assets
            ),
            extra_omcs=extra_prefill_omcs,
            skip_draft=args.skip_draft,
            draft_s3_only=bool(args.build_draft_s3),
        )
        print(f"STAGED and VERIFIED shared-weight package -> {pkg}", flush=True)


if __name__ == "__main__":
    main()
