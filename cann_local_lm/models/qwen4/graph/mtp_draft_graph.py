# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Build the 3-step unrolled single-launch MTP3 draft graph (draft_s3.omc)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import torch
from epair_256k_passes import fuse_hc_block_fp16, patch_epair_k8v8_inplace
from gated_residual_graph import HIDDEN, RESIDUAL, GatedResidualGraph
from hc_boundary_fusion import fuse_hc_boundaries
from packed_qsa_graph import append_attention as append_qsa
from qsa_native_graph import COMPRESS, INDEX_WIDTH
from qsa_prefill_graph import CAPACITY, kv_cache_shapes

DRAFT_S3_STEPS = 3


def encode_fp16_rows(raw: bytes) -> bytes:
    """Map distinct FP16 bit patterns to 12-bit indices without rounding."""
    import numpy as np

    rows = np.frombuffer(raw, dtype="<u2").reshape(-1, 2048)
    unique = np.flatnonzero(np.bincount(rows.ravel(), minlength=65536))
    if len(unique) > 4096:
        raise ValueError(
            f"Too many distinct FP16 patterns for this table: {len(unique)}"
        )
    header = np.zeros(4608, dtype="<u2")
    header[: len(unique)] = unique
    codes = np.zeros(65536, dtype="<u2")
    codes[unique] = np.arange(len(unique), dtype="<u2")
    result = bytearray(header.tobytes())
    for start in range(0, len(rows), 512):
        block = rows[start : start + 512]
        all_ids = codes[block].reshape(-1, 4, 128)
        words = all_ids[:, :3].copy()
        for j in range(3):
            words[:, j] |= ((all_ids[:, 3] >> (4 * j)) & 15) << 12
        restored = np.empty_like(all_ids)
        restored[:, :3] = words & 4095
        restored[:, 3] = (
            (words[:, 0] >> 12)
            | ((words[:, 1] >> 12) << 4)
            | ((words[:, 2] >> 12) << 8)
        )
        if not np.array_equal(header[restored].reshape(block.shape), block):
            raise RuntimeError("Draft FP16 embedding round trip failed")
        result.extend(words.tobytes())
    return bytes(result)


def extract_embedding_rows(checkpoint, vocab: int, subset: list[int]) -> bytes:
    """Extract contiguous FP16 embedding rows for `subset` from embed_tokens.weight."""
    if not subset:
        raise ValueError("draft_s3 requires a non-empty shortlist of token IDs")
    tensor = checkpoint.tensor("model.language_model.embed_tokens.weight")
    dtype_map = {
        "BF16": (torch.bfloat16, 2),
        "F16": (torch.float16, 2),
        "F32": (torch.float32, 4),
    }
    if (
        tensor.dtype not in dtype_map
        or tuple(tensor.shape) != (vocab, HIDDEN)
        or any(not 0 <= i < vocab for i in subset)
    ):
        raise ValueError(
            f"Unexpected Qwen4 embed_tokens.weight: dtype={tensor.dtype} shape={tensor.shape}"
        )
    src_dtype, elem_bytes = dtype_map[tensor.dtype]
    row_bytes = HIDDEN * elem_bytes

    # Coalesce consecutive token IDs into contiguous disk reads for fast staging.
    spans: list[tuple[int, int]] = []
    run_start = subset[0]
    run_len = 1
    for tok in subset[1:]:
        if tok == run_start + run_len:
            run_len += 1
        else:
            spans.append((run_start, run_len))
            run_start = tok
            run_len = 1
    spans.append((run_start, run_len))

    raw = bytearray()
    with tensor.file.open("rb") as stream:
        for start_id, count in spans:
            stream.seek(tensor.offset + start_id * row_bytes)
            chunk = stream.read(count * row_bytes)
            if len(chunk) != count * row_bytes:
                raise ValueError("Truncated Qwen4 embed_tokens.weight")
            raw.extend(chunk)
    arr = (
        torch.frombuffer(raw, dtype=src_dtype)
        .reshape(len(subset), HIDDEN)
        .half()
        .contiguous()
    )
    return np.ascontiguousarray(arr.numpy(), dtype="<f2").tobytes()


def _append_concat_local(
    graph,
    role: str,
    items: list[str],
    out_shape: tuple[int, ...],
    dtype: str,
    axis: int = 0,
) -> str:
    if not 2 <= len(items) <= 16:
        raise ValueError(f"ConcatLocalLM requires 2..16 inputs, got {len(items)}")
    padded = list(items) + [items[0]] * (16 - len(items))
    ports = {f"x{i}": name for i, name in enumerate(padded)}
    (out,) = graph.add_typed(
        role,
        "ConcatLocalLM",
        ports,
        {"y": (dtype, out_shape)},
        {"count": {"i": str(len(items))}, "axis": {"i": str(axis)}},
    )
    return out


def _add_slice_tail(graph, tail_ckpt: str) -> str:
    begin = (1, 0, 0)
    size = (1, COMPRESS, INDEX_WIDTH)
    end = tuple(b + s for b, s in zip(begin, size))
    ports = {"x": tail_ckpt}
    for name, vec in (("begin", begin), ("end", end), ("strides", (1, 1, 1))):
        spec = graph.scope + "_pick_draft_tail_" + name
        graph.input(spec, (3,), np.asarray(vec, dtype="<i4").tobytes(), "DT_INT32")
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
    (tail_3d,) = graph.add_typed(
        "pick_draft_tail", "StridedSlice", ports, {"y": ("DT_FLOAT16", size)}, attrs
    )
    shape_name = graph.scope + "_pick_draft_tail_2d_shape"
    graph.input(
        shape_name,
        (2,),
        np.asarray((COMPRESS, INDEX_WIDTH), dtype="<i8").tobytes(),
        "DT_INT64",
    )
    (tail_2d,) = graph.add_typed(
        "pick_draft_tail_2d",
        "Reshape",
        {"x": tail_3d, "shape": shape_name},
        {"y": ("DT_FLOAT16", (COMPRESS, INDEX_WIDTH))},
    )
    return tail_2d


def build_draft_s3_epair(
    out_root: Path,
    *,
    writer,
    archive,
    checkpoint,
    vocab: int,
    shortlist_ids: list[int],
    draft_proj,
    draft_qsa,
    dmoe,
    draft_readout,
    prefix_end: int = 0,
    tail_start: int = 0,
    mid_start: int = 0,
    mid_end: int = 0,
    compact_idx: bool = False,
    k8v8_inplace: bool = True,
    fuse_hc_narrow: bool = True,
    capacity: int = CAPACITY,
) -> Path:
    """Export 3-step unrolled MTP3 draft graph matching Mtp3Speculator::RunDraftRolloutS3.

    Input contract (exact names expected by mtp3_speculator.cpp):
      - target_residual:      (1, 8192) DT_FLOAT16
      - next_embedding:       (1, 2048) DT_FLOAT16
      - draft_key/scale/value/index/tail: shared draft KV/index/tail cache banks
      - draft_rope_{0,1,2}:       (1, 128) DT_FLOAT16
      - draft_group_rope_{0,1,2}: (1, 128) DT_FLOAT16
      - draft_extent_{0,1,2}:     (2,)     DT_INT32

    Output contract (after k8v8 in-place pass):
      - [0] ids_3:          (3,)     DT_INT32    (d_s3_ids_out_)
      - [1] embs_3:         (3, 2048) DT_FLOAT16 (d_s3_embs_out_)
      - [2] draft_hidden_2: (1, 8192) DT_FLOAT16
      - [3] next_tail_2:    (4, 128)  DT_FLOAT16 (d_s3_tail_out_, in-place bound to draft_tail)
    """
    if getattr(draft_readout, "use_draft_head_screen", False):
        from head_screen import validate_draft_screen

        if shortlist_ids is None:
            raise ValueError("Draft screen requires a compact token map")
        bounds = (prefix_end, mid_start, mid_end, tail_start)
        validate_draft_screen(vocab, bounds, compact_idx, shortlist_ids)
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True)

    g_s3 = GatedResidualGraph(
        writer(archive),
        1,
        "draft_s3",
        narrow_up_packed=True,
        narrow_down_inject_cube=True,
    )
    g_s3.input("target_residual", (1, RESIDUAL))
    g_s3.input("next_embedding", (1, HIDDEN))
    g_s3.input("draft_tail", (COMPRESS, INDEX_WIDTH))
    dnames = ("draft_key", "draft_scale", "draft_value", "draft_index")
    dtypes = ("DT_INT8", "DT_FLOAT", "DT_FLOAT16", "DT_FLOAT16")
    dshapes = kv_cache_shapes(capacity)
    for name, dtype, shape in zip(dnames, dtypes, dshapes, strict=True):
        g_s3.input(name, shape, dtype=dtype)
    for k in range(DRAFT_S3_STEPS):
        g_s3.input(f"draft_rope_{k}", (1, 128))
        g_s3.input(f"draft_group_rope_{k}", (1, 128))
        g_s3.input(f"draft_extent_{k}", (2,), dtype="DT_INT32")

    embed_bytes = extract_embedding_rows(checkpoint, vocab, shortlist_ids)
    emb_table_name = "draft_s3_shortlist_embed"
    import os

    if os.getenv("QWEN4_DRAFT_FP16_LUT12") == "1":
        packed = encode_fp16_rows(embed_bytes)
        g_s3.input(emb_table_name, (len(shortlist_ids) + 3, 1536), packed, "DT_FLOAT16")
    else:
        g_s3.input(
            emb_table_name, (len(shortlist_ids), HIDDEN), embed_bytes, "DT_FLOAT16"
        )

    cur_res = "target_residual"
    cur_emb = "next_embedding"
    cur_tail = "draft_tail"
    cur_banks = dnames
    step_toks: list[str] = []
    step_embs: list[str] = []
    last_banks = dnames

    for k in range(DRAFT_S3_STEPS):
        step_scope = f"draft_s3_step{k}"
        step_g = GatedResidualGraph(
            g_s3.graph,
            1,
            step_scope,
            narrow_up_packed=True,
            narrow_down_inject_cube=True,
        )
        step_g.specs = g_s3.specs
        embedded, _, _ = draft_proj.append(step_g, cur_res, cur_emb)
        # In k8v8_inplace mode, every step reads/updates the shared draft KV/index bank in-place
        # (serialized via strict data dependencies through draft_hidden_{k-1}, emb_{k-1}, tail_{k-1}).
        step_banks_in = dnames if k8v8_inplace else cur_banks
        attended, banks_k, tail_ckpt_k = append_qsa(
            step_g,
            draft_qsa,
            embedded,
            step_banks_in,
            cur_tail,
            f"draft_rope_{k}",
            f"draft_group_rope_{k}",
            f"draft_extent_{k}",
        )
        draft_hidden_k, _, _ = dmoe.append(
            step_g,
            attended,
            scope=f"{step_scope}_moe",
            narrow_hc_projections=True,
        )
        dhead_k = GatedResidualGraph(
            g_s3.graph,
            1,
            f"{step_scope}_head",
            narrow_up_packed=True,
            narrow_down_inject_cube=True,
        )
        dhead_k.specs = g_s3.specs
        tok_k, _ = draft_readout.append(
            dhead_k,
            draft_hidden_k,
            "draft",
            greedy_argmax=True,
            prefix_end=prefix_end,
            tail_start=tail_start,
            mid_start=mid_start,
            mid_end=mid_end,
            compact_idx=compact_idx,
            weight_name="draft_s3_readout_head_nz",
        )
        (emb_k,) = step_g.add_typed(
            "gather_emb",
            "GatherLocalLM",
            {"x": emb_table_name, "indices": tok_k},
            {"y": ("DT_FLOAT16", (1, HIDDEN))},
        )
        next_tail_k = _add_slice_tail(step_g, tail_ckpt_k)

        step_toks.append(tok_k)
        step_embs.append(emb_k)
        cur_res = draft_hidden_k
        cur_emb = emb_k
        cur_tail = next_tail_k
        cur_banks = banks_k
        last_banks = banks_k

    ids_3 = _append_concat_local(
        g_s3, "concat_ids", step_toks, (DRAFT_S3_STEPS,), "DT_INT32", axis=0
    )
    embs_3 = _append_concat_local(
        g_s3, "concat_embs", step_embs, (DRAFT_S3_STEPS, HIDDEN), "DT_FLOAT16", axis=0
    )
    d_k, d_s, d_v, d_idx = last_banks

    ep_s3 = out_root / "epair"
    g_s3.graph.save(ep_s3, [ids_3, embs_3, cur_res, d_k, d_v, d_s, d_idx, cur_tail])
    ep_json = ep_s3 / "prefill_ep_json_with_ascend_ir.json"
    doc = json.loads(ep_json.read_text())
    fuse_hc_boundaries(doc["graph_module"])
    ep_json.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    if k8v8_inplace:
        patch_epair_k8v8_inplace(ep_s3, "draft_s3")
    if fuse_hc_narrow:
        fuse_hc_block_fp16(ep_s3, "draft_s3")
    return ep_s3
