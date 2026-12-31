# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").

"""Unit tests for unified TK=1 W4A8 prefill+verify export and 45-port zero-copy cmd layout."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

QWEN4_DIR = Path(__file__).resolve().parents[2] / "cann_local_lm" / "models" / "qwen4"
if str(QWEN4_DIR) not in sys.path:
    sys.path.insert(0, str(QWEN4_DIR))

from graph.interleaved_w4a8_patch import (  # noqa: E402
    BYTES_PER_COL_GROUP,
    GROUP_K,
    patch_epair_interleaved_w4a8,
    repack_fz_u64_to_interleaved_f16,
)
from megakernel.cmd_layout import (  # noqa: E402
    ATTN_FMT_W4A8_TK1,
    CMD_LAYERS_BASE_WORD,
    CMD_LM_HEAD_BASE_WORD,
    CMD_TOTAL_BYTES,
    LAYER_DESC_WORDS,
    LAYER_TYPE_GDN,
    LAYER_TYPE_QSA,
    NUM_LAYERS,
    LayerOffsetDesc,
    LmHeadDesc,
    MegaCmdHeader,
    verify_cmd_gm,
)


def _make_weight_and_scale(
    rng: np.random.Generator, n: int, k: int
) -> tuple[bytes, bytes]:
    fz = rng.integers(0, 256, size=(k // 64, n // 16, 16, 32), dtype=np.uint8).tobytes()
    sc_f32 = rng.uniform(0.01, 0.25, size=(k // GROUP_K, n)).astype("<f4")
    sc_u64 = sc_f32.view("<u4").astype("<u8").tobytes()
    return fz, sc_u64


def test_patch_epair_interleaved_w4a8_prefill_and_lm_head(tmp_path: Path) -> None:
    rng = np.random.default_rng(20261229)
    bin_path = tmp_path / "weights.bin"
    blobs: dict[str, dict] = {}
    gmap: dict[str, str] = {}
    tv: dict[str, dict] = {}
    offset = 0

    def add_tensor(name: str, shape: tuple[int, ...], raw: bytes | None = None) -> None:
        nonlocal offset
        tv[name] = {"sizes": [{"as_int": d} for d in shape]}
        if raw is not None:
            sha = hashlib.sha256(raw).hexdigest()
            if sha not in blobs:
                with bin_path.open("ab") as f:
                    f.write(raw)
                blobs[sha] = {
                    "bin": "weights.bin",
                    "offset": offset,
                    "size": len(raw),
                    "sha256": sha,
                    "format": "ND",
                    "_is_weight": True,
                }
                offset += len(raw)
            gmap[name] = sha

    # Build minimal shapes divisible by 256/512
    qkv_n, qkv_k = 512, 256
    z_n, z_k = 512, 256
    o_n, o_k = 512, 512
    lm_n, lm_k = 512, 256

    qkv_w, qkv_s = _make_weight_and_scale(rng, qkv_n, qkv_k)
    z_w, z_s = _make_weight_and_scale(rng, z_n, z_k)
    o_w, o_s = _make_weight_and_scale(rng, o_n, o_k)
    lm_w, lm_s = _make_weight_and_scale(rng, lm_n, lm_k)

    # Register tensors
    for nm, sh, raw in [
        ("x", (128, qkv_k), None),
        ("qkv_w", (qkv_n, qkv_k // 2), qkv_w),
        ("qkv_b", (qkv_n,), None),
        ("x_sc", (128,), None),
        ("qkv_s", (qkv_k // GROUP_K, qkv_n), qkv_s),
        ("conv_st", (4, qkv_n), None),
        ("conv_f", (4, qkv_n), None),
        ("last_live", (1,), None),
        ("z_w", (z_n, z_k // 2), z_w),
        ("z_b", (z_n,), None),
        ("z_s", (z_k // GROUP_K, z_n), z_s),
        ("rec", (128, o_k), None),
        ("z_act", (128, o_k), None),
        ("gain", (128,), None),
        ("o_w", (o_n, o_k // 2), o_w),
        ("o_b", (o_n,), None),
        ("o_s", (o_k // GROUP_K, o_n), o_s),
        ("lm_w", (lm_n, lm_k // 2), lm_w),
        ("lm_b", (lm_n,), None),
        ("lm_s", (lm_k // GROUP_K, lm_n), lm_s),
    ]:
        add_tensor(nm, sh, raw)

    def make_node(op_type: str, inp_names: list[str]) -> dict:
        return {
            "inputs": [{"arg": {"as_tensor": {"name": nm}}} for nm in inp_names],
            "ascend_ir": {
                "ops": [
                    {
                        "type": op_type,
                        "inputDesc": [
                            {"shape": [d["as_int"] for d in tv[nm]["sizes"]]}
                            for nm in inp_names
                        ],
                    }
                ]
            },
        }

    qkv_inps = [
        "x",
        "qkv_w",
        "qkv_b",
        "x_sc",
        "qkv_s",
        "conv_st",
        "conv_f",
        "last_live",
        "z_w",
        "z_b",
        "z_s",
    ]
    o_inps = ["rec", "z_act", "gain", "o_w", "o_b", "o_s", "last_live"]
    lm_inps = ["x", "lm_w", "lm_b", "x_sc", "lm_s"]

    doc = {
        "graph_module": {
            "graph": {
                "tensor_values": tv,
                "nodes": [
                    make_node("W4a8QkvConv1dSiluSplitLocalLM", qkv_inps),
                    make_node("GdnOutFusedW4a8LocalLM", o_inps),
                    make_node("GemvW4a8LocalLM", lm_inps),
                ],
            }
        }
    }
    winfo = {"graphs": {"g0": gmap}, "blobs": blobs}
    (tmp_path / "prefill_ep_json_with_ascend_ir.json").write_text(
        json.dumps(doc), encoding="utf-8"
    )
    (tmp_path / "weight_info.json").write_text(json.dumps(winfo), encoding="utf-8")

    repacked = patch_epair_interleaved_w4a8(tmp_path, "prefill_test")
    assert repacked == 4  # qkv + z + o + lm_head

    # Second run must be idempotent (0 repacked)
    assert patch_epair_interleaved_w4a8(tmp_path, "prefill_test") == 0

    doc2 = json.loads(
        (tmp_path / "prefill_ep_json_with_ascend_ir.json").read_text(encoding="utf-8")
    )
    winfo2 = json.loads((tmp_path / "weight_info.json").read_text(encoding="utf-8"))
    tv2 = doc2["graph_module"]["graph"]["tensor_values"]
    nodes2 = doc2["graph_module"]["graph"]["nodes"]
    gmap2 = winfo2["graphs"]["g0"]
    blobs2 = winfo2["blobs"]
    interleaved_bin = (tmp_path / "interleaved_w4a8_weights.bin").read_bytes()

    for w_name, s_name, orig_w, orig_s, n, k, node_idx, p_idx, s_idx in [
        ("qkv_w", "qkv_s", qkv_w, qkv_s, qkv_n, qkv_k, 0, 1, 4),
        ("z_w", "z_s", z_w, z_s, z_n, z_k, 0, 8, 10),
        ("o_w", "o_s", o_w, o_s, o_n, o_k, 1, 3, 5),
        ("lm_w", "lm_s", lm_w, lm_s, lm_n, lm_k, 2, 1, 4),
    ]:
        expected_shape = [n, (k // GROUP_K) * BYTES_PER_COL_GROUP]
        assert [d["as_int"] for d in tv2[w_name]["sizes"]] == expected_shape
        assert [d["as_int"] for d in tv2[s_name]["sizes"]] == [1]
        op_desc = nodes2[node_idx]["ascend_ir"]["ops"][0]["inputDesc"]
        assert op_desc[p_idx]["shape"] == expected_shape
        assert op_desc[s_idx]["shape"] == [1]

        b = blobs2[gmap2[w_name]]
        actual_raw = interleaved_bin[b["offset"] : b["offset"] + b["size"]]
        expected_raw = repack_fz_u64_to_interleaved_f16(orig_w, orig_s, n, k)
        assert actual_raw == expected_raw


def test_verify_cmd_gm_tier_b_tk1_cross_segment() -> None:
    buf = bytearray(CMD_TOTAL_BYTES)
    hdr = MegaCmdHeader(lm_seg=9, lm_weight_fmt=0, ple_seg=9)
    buf[0:256] = hdr.pack()

    segments = [{"seg_id": i, "size": 1_900_000_000} for i in range(8)]
    segments.append({"seg_id": 8, "size": 300_000_000})  # w8 LM-Head TK=1
    segments.append({"seg_id": 9, "size": 434_528_256})  # w9 single delta

    for i in range(NUM_LAYERS):
        is_qsa = (i % 4) == 3
        ld = LayerOffsetDesc(
            layer_type=LAYER_TYPE_QSA if is_qsa else LAYER_TYPE_GDN,
            sub_layer_idx=(i // 4) if is_qsa else (i - i // 4),
            weight_seg=9,
            moe_seg=i // 5,
            attn_fmt=ATTN_FMT_W4A8_TK1,
            mhc1_norm_off=0,
            mhc1_down_off=0,
            mhc1_down_scale_off=0,
            mhc1_up_off=0,
            mhc1_up_scale_off=0,
            mhc1_inject_off=0,
            mhc2_norm_off=0,
            mhc2_down_off=0,
            mhc2_down_scale_off=0,
            mhc2_up_off=0,
            mhc2_up_scale_off=0,
            mhc2_inject_off=0,
            router_w_off=0,
            shared_gate_up_off=0,
            shared_gate_up_scale_off=0,
            shared_down_off=0,
            shared_down_scale_off=0,
            shared_gate_w_off=0,
            moe_gate_w_lo_off=0,
            moe_gate_w_hi_off=0,
            moe_gate_scale_off=0,
            moe_down_w_lo_off=0,
            moe_down_w_hi_off=0,
            moe_down_scale_off=0,
            attn_off=[0] * 14,
        )
        if not is_qsa:
            # Place qkv(0), z(5), o(7) at > 434 MiB inside seg 0 (would fail if checked against seg 9!)
            ld.attn_off[0] = 600_000_000
            ld.attn_off[5] = 700_000_000
            ld.attn_off[7] = 800_000_000
            enc = (0 + 1) & 0xFF
            ld.tier_b_seg_w6 = (enc << 0) | (enc << 16)
            ld.tier_b_seg_w7 = enc << 0
        s = (CMD_LAYERS_BASE_WORD + i * LAYER_DESC_WORDS) * 4
        buf[s : s + 256] = ld.pack()

    lm = LmHeadDesc(
        mhc_norm_off=0,
        mhc_down_off=0,
        mhc_down_scale_off=0,
        mhc_up_off=0,
        mhc_up_scale_off=0,
        mhc_inject_off=0,
        final_norm_off=0,
        lm_weight_off=200_000_000,
        lm_segs=(9 << 0) | (9 << 16),  # w8 (seg_id=8 -> enc=9)
    )
    buf[CMD_LM_HEAD_BASE_WORD * 4 : CMD_LM_HEAD_BASE_WORD * 4 + 256] = lm.pack()

    parsed = verify_cmd_gm(bytes(buf), segments=segments, strict=True)
    assert parsed.lm_weight_fmt == 0

    # Negative check: out-of-bounds offset in w8 must raise
    lm_bad = LmHeadDesc(**{**lm.__dict__, "lm_weight_off": 350_000_000})
    buf[CMD_LM_HEAD_BASE_WORD * 4 : CMD_LM_HEAD_BASE_WORD * 4 + 256] = lm_bad.pack()
    with pytest.raises(ValueError, match="LM.lm_weight"):
        verify_cmd_gm(bytes(buf), segments=segments, strict=True)


def test_probe_graph_defer_tk0_w4a8_skips_shared_bank() -> None:
    from graph.native_graph import epair_metadata, graph_writer

    class _FakeBank:
        def __init__(self) -> None:
            self.stored: list[tuple[str, int]] = []

        def store(self, digest: str, data: bytes) -> dict[str, int]:
            off = sum(sz for _, sz in self.stored)
            self.stored.append((digest, len(data)))
            return {"offset": off, "size": len(data)}

    ProbeGraph = graph_writer(QWEN4_DIR / "fused_ops")
    bank = _FakeBank()
    g = ProbeGraph(epair_metadata(), bank=bank, defer_tk0_w4a8=True)
    g.input("layer_00_norm_gain", "DT_FLOAT16", (16,), b"\x01" * 32)
    g.input("layer_00_project_conv_weight", "DT_INT8", (16, 16), b"\x02" * 256)
    g.input("layer_00_project_conv_group_scales", "DT_UINT64", (2, 16), b"\x03" * 256)
    g.input("readout_head_weight", "DT_INT8", (16, 16), b"\x04" * 256)
    g.input("readout_head_group_scales", "DT_UINT64", (2, 16), b"\x05" * 256)

    # Only layer_00_norm_gain goes to shared bank; all 4 TK=0 tensors stay in local payload
    assert len(bank.stored) == 1
    assert bank.stored[0][1] == 32
    assert len(g.payload) == 256 * 4
