#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic cmd_gm (16 KiB) & mega_layer_offsets.bin generator strictly aligned with
qwen4_mega_contract.h (commit a6ddb3e5):
  - MegaCmdHeader   : 256 B (64 x uint32)  @ cmd[0 .. 63]
  - LayerOffsetDesc : 256 B (64 x uint32) x 40 @ cmd[64 .. 2623]
  - LmHeadDesc      : 256 B (64 x uint32)  @ cmd[2624 .. 2687]
  - PleDesc         : 256 B (64 x uint32)  @ cmd[2688 .. 2751]
Zero weight duplication against shared weight_0.weight; delta weights (mHC W8A8 + W4A8 TK=1)
bind to a dedicated segment (default w8) while unchanged tensors bind directly into w0..w7.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Constants strictly mirroring qwen4_mega_contract.h
MEGA_MAGIC = 0x51344D47  # "Q4MG"
MEGA_VERSION = 1
MAX_WEIGHT_SEGS = 10
NUM_LAYERS = 40
NUM_GDN_LAYERS = 30
NUM_QSA_LAYERS = 10
CMD_INT32_COUNT = 4096
CMD_TOTAL_BYTES = CMD_INT32_COUNT * 4  # 16,384 B

CMD_HDR_WORDS = 64
LAYER_DESC_WORDS = 64
CMD_LAYERS_BASE_WORD = 64
CMD_LM_HEAD_BASE_WORD = CMD_LAYERS_BASE_WORD + NUM_LAYERS * LAYER_DESC_WORDS  # 2624
CMD_PLE_BASE_WORD = CMD_LM_HEAD_BASE_WORD + 64  # 2688

FLAG_RUN_LM_HEAD = 1 << 0
FLAG_DEFER_GDN_WRITE = 1 << 1
FLAG_RUN_GDN_ROLLBACK = 1 << 2
FLAG_DUMP_HIDDEN_YOUT = 1 << 3
FLAG_ENABLE_PMU = 1 << 4
FLAG_SINGLE_LAYER_MODE = 1 << 5
FLAG_RUN_PLE = 1 << 6

LAYER_TYPE_GDN = 0
LAYER_TYPE_QSA = 1

MHC_FMT_FP16 = 0
MHC_FMT_W8A8_PC = 1

ATTN_FMT_W4A8_TK1 = 0
ATTN_FMT_W8A8 = 1
ATTN_FMT_W4A8_TK0 = 2

MOE_FMT_W3W3_G64 = 0
MOE_FMT_W3W4_G64 = 1
MOE_FMT_W4W4_G64 = 2
MOE_FMT_W3_V2 = 3

KV_FMT_K8V8_G64 = 0
KV_FMT_FP16 = 1

DEFAULT_SEG_MAX_BYTES = (
    1920 * 1024 * 1024
)  # 1920 MiB base stride (allows per-layer tail extension < INT_MAX)
ST_CONV_LAYER_BYTES = 262144
INVALID_OFF = 0xFFFFFFFF


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


@dataclass
class MegaCmdHeader:
    magic: int = MEGA_MAGIC
    version: int = MEGA_VERSION
    flags: int = FLAG_RUN_LM_HEAD | FLAG_RUN_PLE
    live_tokens: int = 4
    start_layer: int = 0
    end_layer: int = NUM_LAYERS
    pos: int = 0
    kv_cap: int = 16384
    kv_fmt: int = KV_FMT_K8V8_G64
    gdn_bank: int = 0
    committed_slot: int = 0
    qsa_top_k: int = 2048
    kv_layer_stride: int = 0
    kv_scale_layer_stride: int = 0
    idx_layer_stride: int = 0
    rope_dim: int = 64
    vocab_size: int = 248320
    lm_seg: int = 8
    lm_mhc_fmt: int = MHC_FMT_W8A8_PC
    lm_weight_fmt: int = 0
    ple_seg: int = 0

    def pack(self) -> bytes:
        words = [
            self.magic,
            self.version,
            self.flags,
            self.live_tokens,
            self.start_layer,
            self.end_layer,
            self.pos,
            self.kv_cap,
            self.kv_fmt,
            self.gdn_bank,
            self.committed_slot,
            self.qsa_top_k,
            self.kv_layer_stride & 0xFFFFFFFF,
            (self.kv_layer_stride >> 32) & 0xFFFFFFFF,
            self.kv_scale_layer_stride & 0xFFFFFFFF,
            (self.kv_scale_layer_stride >> 32) & 0xFFFFFFFF,
            self.idx_layer_stride & 0xFFFFFFFF,
            (self.idx_layer_stride >> 32) & 0xFFFFFFFF,
            self.rope_dim,
            self.vocab_size,
            self.lm_seg,
            self.lm_mhc_fmt,
            self.lm_weight_fmt,
            self.ple_seg,
        ]
        words.extend([0] * (CMD_HDR_WORDS - len(words)))
        assert len(words) == CMD_HDR_WORDS
        return struct.pack(f"<{CMD_HDR_WORDS}I", *words)

    @classmethod
    def unpack(cls, raw: bytes) -> "MegaCmdHeader":
        if len(raw) != CMD_HDR_WORDS * 4:
            raise ValueError(f"Expected {CMD_HDR_WORDS * 4} B, got {len(raw)} B")
        w = struct.unpack(f"<{CMD_HDR_WORDS}I", raw)
        return cls(
            magic=w[0],
            version=w[1],
            flags=w[2],
            live_tokens=w[3],
            start_layer=w[4],
            end_layer=w[5],
            pos=w[6],
            kv_cap=w[7],
            kv_fmt=w[8],
            gdn_bank=w[9],
            committed_slot=w[10],
            qsa_top_k=w[11],
            kv_layer_stride=w[12] | (w[13] << 32),
            kv_scale_layer_stride=w[14] | (w[15] << 32),
            idx_layer_stride=w[16] | (w[17] << 32),
            rope_dim=w[18],
            vocab_size=w[19],
            lm_seg=w[20],
            lm_mhc_fmt=w[21],
            lm_weight_fmt=w[22],
            ple_seg=w[23],
        )


@dataclass
class LayerOffsetDesc:
    layer_type: int = LAYER_TYPE_GDN
    sub_layer_idx: int = 0
    weight_seg: int = 8
    moe_seg: int = 0
    mhc_fmt: int = MHC_FMT_W8A8_PC
    attn_fmt: int = ATTN_FMT_W4A8_TK1
    moe_fmt: int = MOE_FMT_W3W3_G64
    resident_experts: int = 256

    mhc1_norm_off: int = INVALID_OFF
    mhc1_down_off: int = INVALID_OFF
    mhc1_down_scale_off: int = INVALID_OFF
    mhc1_up_off: int = INVALID_OFF
    mhc1_up_scale_off: int = INVALID_OFF
    mhc1_inject_off: int = INVALID_OFF

    attn_off: list[int] = field(default_factory=lambda: [INVALID_OFF] * 14)

    mhc2_norm_off: int = INVALID_OFF
    mhc2_down_off: int = INVALID_OFF
    mhc2_down_scale_off: int = INVALID_OFF
    mhc2_up_off: int = INVALID_OFF
    mhc2_up_scale_off: int = INVALID_OFF
    mhc2_inject_off: int = INVALID_OFF

    router_w_off: int = INVALID_OFF
    shared_gate_up_off: int = INVALID_OFF
    shared_gate_up_scale_off: int = INVALID_OFF
    shared_down_off: int = INVALID_OFF
    shared_down_scale_off: int = INVALID_OFF
    shared_gate_w_off: int = INVALID_OFF

    moe_gate_w_lo_off: int = INVALID_OFF
    moe_gate_w_hi_off: int = INVALID_OFF
    moe_gate_scale_off: int = INVALID_OFF
    moe_down_w_lo_off: int = INVALID_OFF
    moe_down_w_hi_off: int = INVALID_OFF
    moe_down_scale_off: int = INVALID_OFF

    query_scale_bits: int = _f32_bits(0.0883883476)
    eps_bits: int = _f32_bits(1e-6)
    rope_scale_bits: int = _f32_bits(1.0)
    conv_ring_off: int = 0
    idx_proj_zn128: int = (
        0  # LayerOffsetDesc::reserved[0] (word 50): 1 = QSA idx_proj ZN128
    )
    qsa_w8a8_w_segs: int = 0  # LayerOffsetDesc::reserved[1] (word 51): ((qSeg+1)<<0)|((kSeg+1)<<8)|((vSeg+1)<<16)|((oSeg+1)<<24)
    qsa_w8a8_s_segs: int = 0  # LayerOffsetDesc::reserved[2] (word 52): scale seg encoding (same rule, 0 = same as weight)
    tier_a_seg_w3: int = 0  # LayerOffsetDesc::reserved[3] (word 53): router | sharedGate | sharedGateUp | sharedGateUpScale
    tier_a_seg_w4: int = 0  # LayerOffsetDesc::reserved[4] (word 54): sharedDown | mhc1Norm | mhc2Norm | GDN a1 / QSA a4
    tier_a_seg_w5: int = 0  # LayerOffsetDesc::reserved[5] (word 55): GDN a3/QSA a5 | GDN a4/QSA a10 | GDN a6/QSA a11 | GDN a2/QSA a12
    tier_b_seg_w6: int = 0  # LayerOffsetDesc::reserved[6] (word 56): qkvW=[7:0], qkvSc=[15:8], zW=[23:16], zSc=[31:24]
    tier_b_seg_w7: int = (
        0  # LayerOffsetDesc::reserved[7] (word 57): oW=[7:0], oSc=[15:8]
    )

    def pack(self) -> bytes:
        if len(self.attn_off) != 14:
            raise ValueError(f"attn_off must have 14 entries, got {len(self.attn_off)}")
        words = [
            self.layer_type,
            self.sub_layer_idx,
            self.weight_seg,
            self.moe_seg,
            self.mhc_fmt,
            self.attn_fmt,
            self.moe_fmt,
            self.resident_experts,
            self.mhc1_norm_off,
            self.mhc1_down_off,
            self.mhc1_down_scale_off,
            self.mhc1_up_off,
            self.mhc1_up_scale_off,
            self.mhc1_inject_off,
            *self.attn_off,
            self.mhc2_norm_off,
            self.mhc2_down_off,
            self.mhc2_down_scale_off,
            self.mhc2_up_off,
            self.mhc2_up_scale_off,
            self.mhc2_inject_off,
            self.router_w_off,
            self.shared_gate_up_off,
            self.shared_gate_up_scale_off,
            self.shared_down_off,
            self.shared_down_scale_off,
            self.shared_gate_w_off,
            self.moe_gate_w_lo_off,
            self.moe_gate_w_hi_off,
            self.moe_gate_scale_off,
            self.moe_down_w_lo_off,
            self.moe_down_w_hi_off,
            self.moe_down_scale_off,
            self.query_scale_bits,
            self.eps_bits,
            self.rope_scale_bits,
            self.conv_ring_off,
            self.idx_proj_zn128,
            self.qsa_w8a8_w_segs,
            self.qsa_w8a8_s_segs,
            self.tier_a_seg_w3,
            self.tier_a_seg_w4,
            self.tier_a_seg_w5,
            self.tier_b_seg_w6,
            self.tier_b_seg_w7,
        ]
        words.extend([0] * (LAYER_DESC_WORDS - len(words)))
        assert len(words) == LAYER_DESC_WORDS
        return struct.pack(f"<{LAYER_DESC_WORDS}I", *words)

    @classmethod
    def unpack(cls, raw: bytes) -> "LayerOffsetDesc":
        if len(raw) != LAYER_DESC_WORDS * 4:
            raise ValueError(f"Expected {LAYER_DESC_WORDS * 4} B, got {len(raw)} B")
        w = struct.unpack(f"<{LAYER_DESC_WORDS}I", raw)
        return cls(
            layer_type=w[0],
            sub_layer_idx=w[1],
            weight_seg=w[2],
            moe_seg=w[3],
            mhc_fmt=w[4],
            attn_fmt=w[5],
            moe_fmt=w[6],
            resident_experts=w[7],
            mhc1_norm_off=w[8],
            mhc1_down_off=w[9],
            mhc1_down_scale_off=w[10],
            mhc1_up_off=w[11],
            mhc1_up_scale_off=w[12],
            mhc1_inject_off=w[13],
            attn_off=list(w[14:28]),
            mhc2_norm_off=w[28],
            mhc2_down_off=w[29],
            mhc2_down_scale_off=w[30],
            mhc2_up_off=w[31],
            mhc2_up_scale_off=w[32],
            mhc2_inject_off=w[33],
            router_w_off=w[34],
            shared_gate_up_off=w[35],
            shared_gate_up_scale_off=w[36],
            shared_down_off=w[37],
            shared_down_scale_off=w[38],
            shared_gate_w_off=w[39],
            moe_gate_w_lo_off=w[40],
            moe_gate_w_hi_off=w[41],
            moe_gate_scale_off=w[42],
            moe_down_w_lo_off=w[43],
            moe_down_w_hi_off=w[44],
            moe_down_scale_off=w[45],
            query_scale_bits=w[46],
            eps_bits=w[47],
            rope_scale_bits=w[48],
            conv_ring_off=w[49],
            idx_proj_zn128=w[50],
            qsa_w8a8_w_segs=w[51],
            qsa_w8a8_s_segs=w[52],
            tier_a_seg_w3=w[53],
            tier_a_seg_w4=w[54],
            tier_a_seg_w5=w[55],
            tier_b_seg_w6=w[56],
            tier_b_seg_w7=w[57],
        )


@dataclass
class LmHeadDesc:
    mhc_norm_off: int = INVALID_OFF
    mhc_down_off: int = INVALID_OFF
    mhc_down_scale_off: int = INVALID_OFF
    mhc_up_off: int = INVALID_OFF
    mhc_up_scale_off: int = INVALID_OFF
    mhc_inject_off: int = INVALID_OFF
    final_norm_off: int = INVALID_OFF
    lm_weight_off: int = INVALID_OFF
    eps_bits: int = _f32_bits(1e-6)
    lm_scale_off: int = 0  # LmHeadDesc::reserved[0] (word 9): lm_head u64 scale offset
    lm_segs: int = 0  # LmHeadDesc::reserved[1] (word 10): lmWeight=[7:0], lmScale=[15:8], mhcNorm=[23:16]

    def pack(self) -> bytes:
        words = [
            self.mhc_norm_off,
            self.mhc_down_off,
            self.mhc_down_scale_off,
            self.mhc_up_off,
            self.mhc_up_scale_off,
            self.mhc_inject_off,
            self.final_norm_off,
            self.lm_weight_off,
            self.eps_bits,
            self.lm_scale_off,
            self.lm_segs,
        ]
        words.extend([0] * (64 - len(words)))
        return struct.pack("<64I", *words)


@dataclass
class PleDesc:
    ple_gate_off: int = INVALID_OFF
    ple_proj_off: int = INVALID_OFF
    ple_norm_off: int = INVALID_OFF
    ple_scale_bits: int = _f32_bits(1.0)
    ple_key_w_off: int = (
        INVALID_OFF  # PleDesc::reserved[0] -> layer_01_ple_key_fp16_weight [8192, 2048]
    )
    ple_val_w_off: int = INVALID_OFF  # PleDesc::reserved[1] -> layer_01_ple_value_fp16_weight [2048, 2048]
    ple_zn128: int = (
        0  # PleDesc::reserved[2] (cmd[2688 + 6]): 1 = ColdPle W_key/W_val ZN128
    )

    def pack(self) -> bytes:
        words = [
            self.ple_gate_off,
            self.ple_proj_off,
            self.ple_norm_off,
            self.ple_scale_bits,
            self.ple_key_w_off,
            self.ple_val_w_off,
            self.ple_zn128,
        ]
        words.extend([0] * (64 - len(words)))
        return struct.pack("<64I", *words)


def _layer_idx_from_name(name: str) -> int | None:
    m = re.search(r"layer_?(\d+)", name)
    if m:
        idx = int(m.group(1))
        if 0 <= idx < NUM_LAYERS:
            return idx
    return None


def compute_shared_segments(
    shared_size: int, max_seg_bytes: int = DEFAULT_SEG_MAX_BYTES
) -> list[dict[str, int]]:
    """Partition shared weight_0.weight into <=2 GiB logical segments for w0..w7."""
    segs: list[dict[str, int]] = []
    off = 0
    while off < shared_size:
        sz = min(max_seg_bytes, shared_size - off)
        segs.append(
            {
                "seg_id": len(segs),
                "source": "weight_0.weight",
                "file_offset": off,
                "size": sz,
            }
        )
        off += sz
    if len(segs) > MAX_WEIGHT_SEGS - 1:
        raise ValueError(
            f"Shared weight_0.weight ({shared_size} B) needs {len(segs)} segs > {MAX_WEIGHT_SEGS - 1}"
        )
    return segs


def build_mega_layer_offsets(
    ep_dir: Path,
    weight_layout_path: Path,
    delta_manifest_path: Path,
    out_dir: Path,
    *,
    shared_bank_bytes: int | None = None,
    moe_fmt: int = MOE_FMT_W3W3_G64,
    kv_cap: int = 16384,
) -> dict[str, Any]:
    """Generate deterministic cmd_gm.bin (16 KiB), mega_layer_offsets.bin, and segment_map.json."""
    doc = json.loads(
        (ep_dir / "prefill_ep_json_with_ascend_ir.json").read_text(encoding="utf-8")
    )
    winfo = json.loads((ep_dir / "weight_info.json").read_text(encoding="utf-8"))
    shared_layout: dict[str, dict[str, int]] = json.loads(
        weight_layout_path.read_text(encoding="utf-8")
    )
    delta_manifest = json.loads(delta_manifest_path.read_text(encoding="utf-8"))
    delta_entries: dict[str, dict[str, Any]] = delta_manifest["entries"]
    mhc_w8a8 = bool(delta_manifest.get("mhc_w8a8", True))
    dual_delta = bool(delta_manifest.get("split_dual_delta", False))
    split_layer = int(delta_manifest.get("split_layer", 20))
    zn128_fp16 = bool(delta_manifest.get("zn128_fp16", False))
    qsa_native_w8a8 = bool(delta_manifest.get("qsa_native_w8a8", False))
    tier_a_zero_copy = bool(delta_manifest.get("tier_a_zero_copy", False))
    tier_b_zero_copy = bool(delta_manifest.get("tier_b_zero_copy", False))
    tier_b_tk1_zero_copy = bool(delta_manifest.get("tier_b_tk1_zero_copy", False))
    if tier_b_tk1_zero_copy:
        tier_b_zero_copy = True
        tier_a_zero_copy = True

    gkey = next(iter(winfo["graphs"].keys()))
    gmap: dict[str, str] = winfo["graphs"][gkey]

    inferred_shared = max(
        (s["offset"] + s["size"] for s in shared_layout.values()), default=0
    )
    shared_size = (
        shared_bank_bytes
        if shared_bank_bytes is not None
        else ((inferred_shared + 4095) & ~4095)
    )
    segments = compute_shared_segments(shared_size)
    delta_seg_id = len(segments)
    segments.append(
        {
            "seg_id": delta_seg_id,
            "source": "mega_delta_weights.bin",
            "file_offset": 0,
            "size": int(delta_manifest.get("delta_bin_bytes", 0)),
        }
    )

    # First pass: collect per-layer MoE spans and greedily pack into <= 9 shared segments (< INT_MAX)
    moe_layer_spans: dict[int, tuple[int, int, list[dict[str, int]]]] = {}
    for node in doc["graph_module"]["graph"]["nodes"]:
        ops = node.get("ascend_ir", {}).get("ops", [])
        if len(ops) != 1:
            continue
        op = ops[0]
        if op["type"] not in (
            "MoeExpertSwigluDownW3w4g64LocalLM",
            "MoeExpertSwigluDownW4a8LocalLM",
            "MoeExpertSwigluDownQ3kLocalLM",
        ):
            continue
        l_idx = _layer_idx_from_name(op["name"])
        if l_idx is None:
            continue
        inps = [
            inp["arg"]["as_tensor"]["name"]
            for inp in node.get("inputs", [])
            if "as_tensor" in inp.get("arg", {})
        ]
        w_inps = [nm for nm in inps if nm in gmap]
        if len(w_inps) >= 6:
            spans = [shared_layout[gmap[nm]] for nm in w_inps[:6]]
            min_abs = min(int(s["offset"]) for s in spans)
            max_end = max(int(s["offset"]) + int(s["size"]) for s in spans)
            moe_layer_spans[l_idx] = (min_abs, max_end, spans)

    if qsa_native_w8a8 and moe_layer_spans:
        for node in doc["graph_module"]["graph"]["nodes"]:
            ops = node.get("ascend_ir", {}).get("ops", [])
            if len(ops) != 1 or ops[0]["type"] != "GemvW8a8LocalLM":
                continue
            l_idx = _layer_idx_from_name(ops[0]["name"])
            if l_idx is None or l_idx not in moe_layer_spans:
                continue
            inps = [
                inp["arg"]["as_tensor"]["name"]
                for inp in node.get("inputs", [])
                if "as_tensor" in inp.get("arg", {})
            ]
            if len(inps) >= 5 and inps[1] in gmap and inps[4] in gmap:
                sp_w = shared_layout[gmap[inps[1]]]
                sp_s = shared_layout[gmap[inps[4]]]
                cur_min, cur_max, cur_spans = moe_layer_spans[l_idx]
                new_min = min(cur_min, int(sp_w["offset"]), int(sp_s["offset"]))
                new_max = max(
                    cur_max,
                    int(sp_w["offset"]) + int(sp_w["size"]),
                    int(sp_s["offset"]) + int(sp_s["size"]),
                )
                moe_layer_spans[l_idx] = (new_min, new_max, cur_spans + [sp_w, sp_s])

    if tier_a_zero_copy and moe_layer_spans:

        def _expand_layer_span(target_l: int, tname: str) -> None:
            if target_l not in moe_layer_spans or tname not in gmap:
                return
            sha = gmap[tname]
            if sha not in shared_layout:
                return
            sp = shared_layout[sha]
            cmin, cmax, cspans = moe_layer_spans[target_l]
            moe_layer_spans[target_l] = (
                min(cmin, int(sp["offset"])),
                max(cmax, int(sp["offset"]) + int(sp["size"])),
                cspans + [sp],
            )

        for node in doc["graph_module"]["graph"]["nodes"]:
            ops = node.get("ascend_ir", {}).get("ops", [])
            if len(ops) != 1:
                continue
            op = ops[0]
            ot, op_name = op["type"], op["name"]
            if "draft_refresh" in op_name:
                continue
            inps = [
                inp["arg"]["as_tensor"]["name"]
                for inp in node.get("inputs", [])
                if "as_tensor" in inp.get("arg", {})
            ]
            l_idx = _layer_idx_from_name(op_name)
            if l_idx is None:
                continue
            if ot == "MhcBlockQuantDecodeLocalLM":
                norm_nm = next(
                    (n for n in inps if n in gmap and "norm_gain" in n), None
                )
                if norm_nm is not None:
                    if "experts_update_block" in op_name:
                        if l_idx + 1 < NUM_LAYERS:
                            _expand_layer_span(l_idx + 1, norm_nm)
                    else:
                        _expand_layer_span(l_idx, norm_nm)
            elif ot == "W4a8QkvConv1dDecodeLocalLM":
                conv_nm = next(
                    (n for n in inps if n in gmap and "conv_filter" in n), None
                )
                if conv_nm is not None:
                    _expand_layer_span(l_idx, conv_nm)
                if tier_b_zero_copy and not tier_b_tk1_zero_copy and len(inps) >= 5:
                    _expand_layer_span(l_idx, inps[1])
                    _expand_layer_span(l_idx, inps[4])
            elif (
                tier_b_zero_copy
                and not tier_b_tk1_zero_copy
                and ot == "GemvW4a8LocalLM"
                and len(inps) >= 5
            ):
                _expand_layer_span(l_idx, inps[1])
                _expand_layer_span(l_idx, inps[4])
            elif ot in (
                "MoeRouterDispatchSharedDecodeLocalLM",
                "GdnRecurrentFusedLocalLM",
                "QsaQkvRmsNormRopeLocalLM",
                "QsaDecodeFusedLocalLM",
            ):
                for nm in inps:
                    if nm in gmap and (
                        not nm.endswith("_bias") or nm.endswith("_dt_bias")
                    ):
                        _expand_layer_span(l_idx, nm)

    moe_layer_seg: dict[int, int] = {}
    if moe_layer_spans:
        packed_segs: list[dict[str, Any]] = []
        max_seg_span = (1 << 31) - 4096
        for l_idx, (min_abs, max_end, _) in sorted(
            moe_layer_spans.items(), key=lambda kv: kv[1][0]
        ):
            if max_end - min_abs > max_seg_span:
                raise ValueError(
                    f"Single MoE layer {l_idx} span exceeds INT_MAX: {max_end - min_abs}"
                )
            if (
                not packed_segs
                or (max_end - packed_segs[-1]["file_offset"]) > max_seg_span
            ):
                seg_base = min_abs & ~511
                seg_end = (max_end + 511) & ~511
                packed_segs.append(
                    {
                        "seg_id": len(packed_segs),
                        "source": "weight_0.weight",
                        "file_offset": seg_base,
                        "size": seg_end - seg_base,
                    }
                )
            else:
                seg = packed_segs[-1]
                new_end = max(seg["file_offset"] + seg["size"], (max_end + 511) & ~511)
                seg["size"] = new_end - seg["file_offset"]
            moe_layer_seg[l_idx] = packed_segs[-1]["seg_id"]
        max_shared_segs = (
            (MAX_WEIGHT_SEGS - 2)
            if (dual_delta or tier_b_zero_copy)
            else (MAX_WEIGHT_SEGS - 1)
        )
        if len(packed_segs) > max_shared_segs:
            raise ValueError(
                f"MoE greedy packing needed {len(packed_segs)} segs > {max_shared_segs}"
            )
        while len(packed_segs) < max_shared_segs:
            packed_segs.append(
                {
                    "seg_id": len(packed_segs),
                    "source": "weight_0.weight",
                    "file_offset": 0,
                    "size": 4096,
                }
            )
        lm_shared_seg_id: int | None = None
        if dual_delta:
            delta_hi_seg_id = len(
                packed_segs
            )  # seg 8 -> w8 (mega_delta_hi.bin: L20..L39 + LM)
            delta_seg_id = (
                len(packed_segs) + 1
            )  # seg 9 -> w9 (mega_delta_lo.bin: L00..L19 + PLE)
            segments = packed_segs + [
                {
                    "seg_id": delta_hi_seg_id,
                    "source": "mega_delta_hi.bin",
                    "file_offset": 0,
                    "size": int(delta_manifest["delta_hi_bytes"]),
                },
                {
                    "seg_id": delta_seg_id,
                    "source": "mega_delta_lo.bin",
                    "file_offset": 0,
                    "size": int(delta_manifest["delta_lo_bytes"]),
                },
            ]
        elif tier_b_zero_copy:
            # w8 (seg 8) = 9th FileConstant mapping weight_0.weight tail:
            #   - TK=0: readout_norm + readout_head W4 + scale
            #   - TK=1: readout_norm + all 91 contiguous TK=1 weights (30L GDN qkv/z/o + readout_head, ~745 MiB)
            if tier_b_tk1_zero_copy:
                tk1_names: list[str] = ["readout_norm_gain", "readout_head_weight"]
                for node in doc["graph_module"]["graph"]["nodes"]:
                    ops = node.get("ascend_ir", {}).get("ops", [])
                    if len(ops) != 1:
                        continue
                    op = ops[0]
                    ot, op_name = op["type"], op["name"]
                    if "draft_refresh" in op_name:
                        continue
                    inps = [
                        inp["arg"]["as_tensor"]["name"]
                        for inp in node.get("inputs", [])
                        if "as_tensor" in inp.get("arg", {})
                    ]
                    if (
                        ot in ("W4a8QkvConv1dDecodeLocalLM", "GemvW4a8LocalLM")
                        and len(inps) >= 2
                        and inps[1] in gmap
                    ):
                        tk1_names.append(inps[1])
                lm_names = [
                    nm
                    for nm in dict.fromkeys(tk1_names)
                    if nm in gmap and gmap[nm] in shared_layout
                ]
                if (
                    "readout_norm_gain" not in lm_names
                    or "readout_head_weight" not in lm_names
                ):
                    raise ValueError(
                        f"Missing required TK=1 LM-Head tensors for w8: found {len(lm_names)}"
                    )
            else:
                req_lm_names = (
                    "readout_norm_gain",
                    "readout_head_weight",
                    "readout_head_group_scales",
                )
                lm_names = [
                    nm
                    for nm in req_lm_names
                    if nm in gmap and gmap[nm] in shared_layout
                ]
                if len(lm_names) != len(req_lm_names):
                    raise ValueError(
                        f"Missing LM-Head tensors for w8 FileConstant: found {lm_names}, expected {req_lm_names}"
                    )
            lm_min = (
                min(int(shared_layout[gmap[nm]]["offset"]) for nm in lm_names) & ~511
            )
            lm_max = (
                max(
                    int(shared_layout[gmap[nm]]["offset"])
                    + int(shared_layout[gmap[nm]]["size"])
                    for nm in lm_names
                )
                + 511
            ) & ~511
            if lm_max - lm_min >= (1 << 31):
                raise ValueError(f"LM-Head w8 span exceeds INT_MAX: {lm_max - lm_min}")
            lm_shared_seg_id = len(
                packed_segs
            )  # seg 8 -> w8 (FileConstant weight_0.weight tail)
            delta_seg_id = (
                len(packed_segs) + 1
            )  # seg 9 -> w9 (single mega_delta_lo.bin)
            delta_hi_seg_id = delta_seg_id
            segments = packed_segs + [
                {
                    "seg_id": lm_shared_seg_id,
                    "source": "weight_0.weight",
                    "file_offset": lm_min,
                    "size": lm_max - lm_min,
                },
                {
                    "seg_id": delta_seg_id,
                    "source": "mega_delta_lo.bin",
                    "file_offset": 0,
                    "size": int(delta_manifest.get("delta_bin_bytes", 0)),
                },
            ]
        else:
            delta_hi_seg_id = len(packed_segs)
            delta_seg_id = len(packed_segs)
            segments = packed_segs + [
                {
                    "seg_id": delta_seg_id,
                    "source": "mega_delta_weights.bin",
                    "file_offset": 0,
                    "size": int(delta_manifest.get("delta_bin_bytes", 0)),
                }
            ]
    else:
        lm_shared_seg_id = None
        delta_hi_seg_id = delta_seg_id

    def resolve_moe_group(l_idx: int, tnames: list[str]) -> tuple[int, list[int]]:
        spans = [shared_layout[gmap[nm]] for nm in tnames]
        seg_id = moe_layer_seg[l_idx]
        seg_base = int(segments[seg_id]["file_offset"])
        return seg_id, [int(s["offset"]) - seg_base for s in spans]

    def resolve_shared(tname: str) -> tuple[int, int]:
        sha = gmap[tname]
        span = shared_layout[sha]
        abs_off = int(span["offset"])
        seg_id = abs_off // DEFAULT_SEG_MAX_BYTES
        rel_off = abs_off - int(segments[seg_id]["file_offset"])
        return seg_id, rel_off

    def delta_off(key: str) -> int:
        if key not in delta_entries:
            raise KeyError(f"Missing required delta weight entry: {key}")
        return int(delta_entries[key]["offset"])

    def maybe_delta_off(key: str) -> int:
        return (
            int(delta_entries[key]["offset"]) if key in delta_entries else INVALID_OFF
        )

    layers: list[LayerOffsetDesc] = []
    gdn_i = 0
    qsa_i = 0
    for l_idx in range(NUM_LAYERS):
        is_qsa = l_idx % 4 == 3
        w_seg = (
            delta_hi_seg_id if (dual_delta and l_idx >= split_layer) else delta_seg_id
        )
        desc = LayerOffsetDesc(
            layer_type=LAYER_TYPE_QSA if is_qsa else LAYER_TYPE_GDN,
            sub_layer_idx=qsa_i if is_qsa else gdn_i,
            weight_seg=w_seg,
            moe_seg=0,
            mhc_fmt=MHC_FMT_W8A8_PC if mhc_w8a8 else MHC_FMT_FP16,
            attn_fmt=ATTN_FMT_W4A8_TK1,
            moe_fmt=moe_fmt,
            resident_experts=256,
            conv_ring_off=(gdn_i * ST_CONV_LAYER_BYTES) if not is_qsa else 0,
        )
        if not is_qsa:
            for k in range(8, 14):
                desc.attn_off[k] = 0
        desc.shared_down_scale_off = 0
        if is_qsa:
            qsa_i += 1
        else:
            gdn_i += 1
        layers.append(desc)

    lm_desc = LmHeadDesc()
    ple_desc = PleDesc()
    bound_tensors = 0

    for node in doc["graph_module"]["graph"]["nodes"]:
        ops = node.get("ascend_ir", {}).get("ops", [])
        if len(ops) != 1:
            continue
        op = ops[0]
        ot = op["type"]
        op_name = op["name"]
        if "draft_refresh" in op_name:
            continue
        inps = [
            inp["arg"]["as_tensor"]["name"]
            for inp in node.get("inputs", [])
            if "as_tensor" in inp.get("arg", {})
        ]
        l_idx = _layer_idx_from_name(op_name)

        if ot == "MhcBlockQuantDecodeLocalLM":
            norm_name = next((n for n in inps if n in gmap and "norm_gain" in n), None)
            norm_off = maybe_delta_off(f"raw:{norm_name}") if norm_name else INVALID_OFF
            if not mhc_w8a8:
                di = next(n for n in inps if n in gmap and "di_fused_w" in n)
                up = next(n for n in inps if n in gmap and "up_fused_w" in n)
                dw, uw = delta_off(f"raw:{di}"), delta_off(f"raw:{up}")
                ds = us = ij = INVALID_OFF
            elif f"{op_name}.down_w8" not in delta_entries:
                continue
            else:
                dw = delta_off(f"{op_name}.down_w8")
                ds = delta_off(f"{op_name}.down_scale")
                uw = delta_off(f"{op_name}.up_w8")
                us = delta_off(f"{op_name}.up_scale")
                ij = delta_off(f"{op_name}.inject_f16")
            if l_idx is not None:
                if "experts_update_block" in op_name:
                    if l_idx == NUM_LAYERS - 1:
                        if (
                            tier_b_zero_copy
                            and lm_shared_seg_id is not None
                            and norm_name is not None
                        ):
                            lm_base = int(segments[lm_shared_seg_id]["file_offset"])
                            lm_desc.mhc_norm_off = (
                                int(shared_layout[gmap[norm_name]]["offset"]) - lm_base
                            )
                            lm_desc.lm_segs |= ((lm_shared_seg_id + 1) & 0xFF) << 16
                        else:
                            lm_desc.mhc_norm_off = norm_off
                        lm_desc.mhc_down_off, lm_desc.mhc_down_scale_off = dw, ds
                        (
                            lm_desc.mhc_up_off,
                            lm_desc.mhc_up_scale_off,
                            lm_desc.mhc_inject_off,
                        ) = uw, us, ij
                        bound_tensors += 6 if mhc_w8a8 else 3
                    elif l_idx + 1 < NUM_LAYERS:
                        ld = layers[l_idx + 1]
                        if tier_a_zero_copy and norm_name is not None:
                            nseg, (noff,) = resolve_moe_group(l_idx + 1, [norm_name])
                            ld.mhc1_norm_off = noff
                            ld.tier_a_seg_w4 |= ((nseg + 1) & 0xFF) << 8
                        else:
                            ld.mhc1_norm_off = norm_off
                        ld.mhc1_down_off, ld.mhc1_down_scale_off = dw, ds
                        ld.mhc1_up_off, ld.mhc1_up_scale_off, ld.mhc1_inject_off = (
                            uw,
                            us,
                            ij,
                        )
                        bound_tensors += 6 if mhc_w8a8 else 3
                elif "normalize_block" in op_name:
                    ld = layers[l_idx]
                    if tier_a_zero_copy and norm_name is not None:
                        nseg, (noff,) = resolve_moe_group(l_idx, [norm_name])
                        ld.mhc1_norm_off = noff
                        ld.tier_a_seg_w4 |= ((nseg + 1) & 0xFF) << 8
                    else:
                        ld.mhc1_norm_off = norm_off
                    ld.mhc1_down_off, ld.mhc1_down_scale_off = dw, ds
                    ld.mhc1_up_off, ld.mhc1_up_scale_off, ld.mhc1_inject_off = (
                        uw,
                        us,
                        ij,
                    )
                    bound_tensors += 6 if mhc_w8a8 else 3
                else:
                    ld = layers[l_idx]
                    if tier_a_zero_copy and norm_name is not None:
                        nseg, (noff,) = resolve_moe_group(l_idx, [norm_name])
                        ld.mhc2_norm_off = noff
                        ld.tier_a_seg_w4 |= ((nseg + 1) & 0xFF) << 16
                    else:
                        ld.mhc2_norm_off = norm_off
                    ld.mhc2_down_off, ld.mhc2_down_scale_off = dw, ds
                    ld.mhc2_up_off, ld.mhc2_up_scale_off, ld.mhc2_inject_off = (
                        uw,
                        us,
                        ij,
                    )
                    bound_tensors += 6 if mhc_w8a8 else 3
            elif "readout" in op_name or "final" in op_name:
                lm_desc.mhc_norm_off = norm_off
                lm_desc.mhc_down_off, lm_desc.mhc_down_scale_off = dw, ds
                lm_desc.mhc_up_off, lm_desc.mhc_up_scale_off, lm_desc.mhc_inject_off = (
                    uw,
                    us,
                    ij,
                )
                bound_tensors += 6 if mhc_w8a8 else 3

        elif ot == "W4a8QkvConv1dDecodeLocalLM" and l_idx is not None:
            ld = layers[l_idx]
            if tier_b_tk1_zero_copy and len(inps) >= 2 and inps[1] in gmap:
                assert lm_shared_seg_id is not None
                tk1_base = int(segments[lm_shared_seg_id]["file_offset"])
                w_off = int(shared_layout[gmap[inps[1]]]["offset"]) - tk1_base
                ld.attn_fmt = ATTN_FMT_W4A8_TK1
                ld.attn_off[0] = w_off
                enc = (lm_shared_seg_id + 1) & 0xFF
                ld.tier_b_seg_w6 |= enc << 0
                bound_tensors += 1
            elif (
                tier_b_zero_copy
                and len(inps) >= 5
                and inps[1] in gmap
                and inps[4] in gmap
            ):
                s_id, (w_off, s_off) = resolve_moe_group(l_idx, [inps[1], inps[4]])
                ld.attn_fmt = ATTN_FMT_W4A8_TK0
                ld.attn_off[0] = w_off
                ld.attn_off[8] = s_off
                enc = (s_id + 1) & 0xFF
                ld.tier_b_seg_w6 |= (enc << 0) | (enc << 8)
                bound_tensors += 2
            elif f"{op_name}.w4_tk1" in delta_entries:
                ld.attn_off[0] = delta_off(f"{op_name}.w4_tk1")
                bound_tensors += 1
            conv_name = next(
                (n for n in inps if n in gmap and "conv_filter" in n), None
            )
            if conv_name is not None:
                if tier_a_zero_copy:
                    cseg, (coff,) = resolve_moe_group(l_idx, [conv_name])
                    ld.attn_off[1] = coff
                    ld.tier_a_seg_w4 |= ((cseg + 1) & 0xFF) << 24
                    bound_tensors += 1
                elif f"raw:{conv_name}" in delta_entries:
                    ld.attn_off[1] = delta_off(f"raw:{conv_name}")
                    bound_tensors += 1

        elif ot == "GemvFp16LocalLM" and l_idx is not None:
            ld = layers[l_idx]
            w_name = next((n for n in inps if n in gmap), None)
            if w_name and f"raw:{w_name}" in delta_entries:
                if "decay_and_gain" in w_name:
                    ld.attn_off[2] = delta_off(f"raw:{w_name}")
                    bound_tensors += 1
                elif "project_index" in w_name:
                    ld.attn_off[12] = delta_off(f"raw:{w_name}")
                    bound_tensors += 1

        elif ot == "GdnRecurrentFusedLocalLM" and l_idx is not None:
            ld = layers[l_idx]
            for nm in inps:
                if nm not in gmap:
                    continue
                if tier_a_zero_copy:
                    if "dt_bias" in nm:
                        s_id, (off,) = resolve_moe_group(l_idx, [nm])
                        ld.attn_off[3] = off
                        ld.tier_a_seg_w5 |= ((s_id + 1) & 0xFF) << 0
                        bound_tensors += 1
                    elif "negative_a" in nm:
                        s_id, (off,) = resolve_moe_group(l_idx, [nm])
                        ld.attn_off[4] = off
                        ld.tier_a_seg_w5 |= ((s_id + 1) & 0xFF) << 8
                        bound_tensors += 1
                    elif "out_norm_gain" in nm:
                        s_id, (off,) = resolve_moe_group(l_idx, [nm])
                        ld.attn_off[6] = off
                        ld.tier_a_seg_w5 |= ((s_id + 1) & 0xFF) << 16
                        bound_tensors += 1
                elif f"raw:{nm}" in delta_entries:
                    if "dt_bias" in nm:
                        ld.attn_off[3] = delta_off(f"raw:{nm}")
                        bound_tensors += 1
                    elif "negative_a" in nm:
                        ld.attn_off[4] = delta_off(f"raw:{nm}")
                        bound_tensors += 1
                    elif "out_norm_gain" in nm:
                        ld.attn_off[6] = delta_off(f"raw:{nm}")
                        bound_tensors += 1

        elif ot == "GemvW4a8LocalLM":
            if tier_b_tk1_zero_copy and len(inps) >= 2 and inps[1] in gmap:
                wn = inps[1]
                if l_idx is None and (
                    "head" in op_name or "readout" in op_name or "lm_head" in op_name
                ):
                    assert lm_shared_seg_id is not None
                    lm_base = int(segments[lm_shared_seg_id]["file_offset"])
                    lm_desc.lm_weight_off = (
                        int(shared_layout[gmap[wn]]["offset"]) - lm_base
                    )
                    enc = (lm_shared_seg_id + 1) & 0xFF
                    lm_desc.lm_segs |= enc << 0
                    bound_tensors += 1
                elif l_idx is not None:
                    assert lm_shared_seg_id is not None
                    tk1_base = int(segments[lm_shared_seg_id]["file_offset"])
                    w_off = int(shared_layout[gmap[wn]]["offset"]) - tk1_base
                    ld = layers[l_idx]
                    ld.attn_fmt = ATTN_FMT_W4A8_TK1
                    enc = (lm_shared_seg_id + 1) & 0xFF
                    if "output_z" in op_name:
                        ld.attn_off[5] = w_off
                        ld.tier_b_seg_w6 |= enc << 16
                        bound_tensors += 1
                    elif "attention_out" in op_name:
                        ld.attn_off[7] = w_off
                        ld.tier_b_seg_w7 |= enc << 0
                        bound_tensors += 1
            elif (
                tier_b_zero_copy
                and len(inps) >= 5
                and inps[1] in gmap
                and inps[4] in gmap
            ):
                wn, sn = inps[1], inps[4]
                if l_idx is None and (
                    "head" in op_name or "readout" in op_name or "lm_head" in op_name
                ):
                    assert lm_shared_seg_id is not None
                    lm_base = int(segments[lm_shared_seg_id]["file_offset"])
                    lm_desc.lm_weight_off = (
                        int(shared_layout[gmap[wn]]["offset"]) - lm_base
                    )
                    lm_desc.lm_scale_off = (
                        int(shared_layout[gmap[sn]]["offset"]) - lm_base
                    )
                    enc = (lm_shared_seg_id + 1) & 0xFF
                    lm_desc.lm_segs |= (enc << 0) | (enc << 8)
                    bound_tensors += 2
                elif l_idx is not None:
                    ld = layers[l_idx]
                    s_id, (w_off, s_off) = resolve_moe_group(l_idx, [wn, sn])
                    ld.attn_fmt = ATTN_FMT_W4A8_TK0
                    enc = (s_id + 1) & 0xFF
                    if "output_z" in op_name:
                        ld.attn_off[5] = w_off
                        ld.attn_off[9] = s_off
                        ld.tier_b_seg_w6 |= (enc << 16) | (enc << 24)
                        bound_tensors += 2
                    elif "attention_out" in op_name:
                        ld.attn_off[7] = w_off
                        ld.attn_off[10] = s_off
                        ld.tier_b_seg_w7 |= (enc << 0) | (enc << 8)
                        bound_tensors += 2
            elif f"{op_name}.w4_tk1" in delta_entries:
                off = delta_off(f"{op_name}.w4_tk1")
                if l_idx is None and (
                    "head" in op_name or "readout" in op_name or "lm_head" in op_name
                ):
                    lm_desc.lm_weight_off = off
                    bound_tensors += 1
                elif l_idx is not None:
                    ld = layers[l_idx]
                    if "output_z" in op_name:
                        ld.attn_off[5] = off
                    elif "attention_out" in op_name:
                        ld.attn_off[7] = off
                    else:
                        for slot_i in range(14):
                            if ld.attn_off[slot_i] == INVALID_OFF:
                                ld.attn_off[slot_i] = off
                                break
                    bound_tensors += 1

        elif ot == "GemvW8a8LocalLM" and l_idx is not None:
            ld = layers[l_idx]
            if (
                qsa_native_w8a8
                and len(inps) >= 5
                and inps[1] in gmap
                and inps[4] in gmap
            ):
                wn, sn = inps[1], inps[4]
                seg_id, (w_off, s_off) = resolve_moe_group(l_idx, [wn, sn])
                ld.attn_fmt = ATTN_FMT_W8A8
                seg_enc = (seg_id + 1) & 0xFF
                if "project_query" in op_name:
                    ld.attn_off[0] = w_off
                    ld.attn_off[1] = s_off
                    ld.qsa_w8a8_w_segs |= seg_enc << 0
                    ld.qsa_w8a8_s_segs |= seg_enc << 0
                    bound_tensors += 2
                elif "project_key" in op_name:
                    ld.attn_off[2] = w_off
                    ld.attn_off[3] = s_off
                    ld.attn_off[13] = 0
                    ld.qsa_w8a8_w_segs |= seg_enc << 8
                    ld.qsa_w8a8_s_segs |= seg_enc << 8
                    bound_tensors += 2
                elif "project_value" in op_name:
                    ld.attn_off[6] = w_off
                    ld.attn_off[7] = s_off
                    ld.qsa_w8a8_w_segs |= seg_enc << 16
                    ld.qsa_w8a8_s_segs |= seg_enc << 16
                    bound_tensors += 2
                elif "project_out" in op_name:
                    ld.attn_off[8] = w_off
                    ld.attn_off[9] = s_off
                    ld.qsa_w8a8_w_segs |= seg_enc << 24
                    ld.qsa_w8a8_s_segs |= seg_enc << 24
                    bound_tensors += 2
            elif f"{op_name}.w4_tk1" in delta_entries:
                tk1_off = delta_off(f"{op_name}.w4_tk1")
                if "project_query" in op_name:
                    ld.attn_off[0] = tk1_off
                    ld.attn_off[1] = 0
                    bound_tensors += 1
                elif "project_key" in op_name:
                    ld.attn_off[2] = tk1_off
                    ld.attn_off[13] = 0
                    bound_tensors += 1
                elif "project_value" in op_name:
                    ld.attn_off[3] = tk1_off
                    ld.attn_off[6] = tk1_off
                    ld.attn_off[7] = 0
                    bound_tensors += 2
                elif "project_out" in op_name:
                    ld.attn_off[8] = tk1_off
                    ld.attn_off[9] = 0
                    bound_tensors += 1
            else:
                w_nm = next(
                    (n for n in inps if n in gmap and n.endswith("_weight")), None
                )
                s_nm = next(
                    (n for n in inps if n in gmap and "group_scales" in n), None
                )
                w_off = maybe_delta_off(f"raw:{w_nm}") if w_nm else INVALID_OFF
                s_off = maybe_delta_off(f"raw:{s_nm}") if s_nm else INVALID_OFF
                if "project_query" in op_name:
                    ld.attn_off[0] = w_off
                    ld.attn_off[1] = s_off
                    bound_tensors += 2
                elif "project_key" in op_name:
                    ld.attn_off[2] = w_off
                    ld.attn_off[13] = s_off
                    bound_tensors += 2
                elif "project_value" in op_name:
                    ld.attn_off[3] = w_off
                    ld.attn_off[6] = w_off
                    ld.attn_off[7] = s_off
                    bound_tensors += 3
                elif "project_out" in op_name:
                    ld.attn_off[8] = w_off
                    ld.attn_off[9] = s_off
                    bound_tensors += 2

        elif ot == "QsaQkvRmsNormRopeLocalLM" and l_idx is not None:
            ld = layers[l_idx]
            for nm in inps:
                if nm not in gmap:
                    continue
                if tier_a_zero_copy:
                    if nm.endswith("_q_gain"):
                        s_id, (off,) = resolve_moe_group(l_idx, [nm])
                        ld.attn_off[4] = off
                        ld.tier_a_seg_w4 |= ((s_id + 1) & 0xFF) << 24
                        bound_tensors += 1
                    elif nm.endswith("_k_gain"):
                        s_id, (off,) = resolve_moe_group(l_idx, [nm])
                        ld.attn_off[5] = off
                        ld.tier_a_seg_w5 |= ((s_id + 1) & 0xFF) << 0
                        bound_tensors += 1
                    elif nm.endswith("_iq_gain"):
                        s_id, (off,) = resolve_moe_group(l_idx, [nm])
                        ld.attn_off[10] = off
                        ld.tier_a_seg_w5 |= ((s_id + 1) & 0xFF) << 8
                        bound_tensors += 1
                elif f"raw:{nm}" in delta_entries:
                    if nm.endswith("_q_gain"):
                        ld.attn_off[4] = delta_off(f"raw:{nm}")
                        bound_tensors += 1
                    elif nm.endswith("_k_gain"):
                        ld.attn_off[5] = delta_off(f"raw:{nm}")
                        bound_tensors += 1
                    elif nm.endswith("_iq_gain"):
                        ld.attn_off[10] = delta_off(f"raw:{nm}")
                        bound_tensors += 1

        elif ot == "QsaDecodeFusedLocalLM" and l_idx is not None:
            ld = layers[l_idx]
            for nm in inps:
                if nm in gmap and nm.endswith("_ik_gain"):
                    if tier_a_zero_copy:
                        s_id, (off,) = resolve_moe_group(l_idx, [nm])
                        ld.attn_off[11] = off
                        ld.tier_a_seg_w5 |= ((s_id + 1) & 0xFF) << 16
                        bound_tensors += 1
                    elif f"raw:{nm}" in delta_entries:
                        ld.attn_off[11] = delta_off(f"raw:{nm}")
                        bound_tensors += 1

        elif ot == "MoeRouterDispatchSharedDecodeLocalLM" and l_idx is not None:
            ld = layers[l_idx]
            for nm in inps:
                if nm not in gmap:
                    continue
                if tier_a_zero_copy:
                    if "router_weight" in nm:
                        s_id, (off,) = resolve_moe_group(l_idx, [nm])
                        ld.router_w_off = off
                        ld.tier_a_seg_w3 |= ((s_id + 1) & 0xFF) << 0
                        bound_tensors += 1
                    elif "shared_gate_logit_weight" in nm:
                        s_id, (off,) = resolve_moe_group(l_idx, [nm])
                        ld.shared_gate_w_off = off
                        ld.tier_a_seg_w3 |= ((s_id + 1) & 0xFF) << 8
                        bound_tensors += 1
                    elif "shared_gate_nz" in nm:
                        s_id, (off,) = resolve_moe_group(l_idx, [nm])
                        ld.shared_gate_up_off = off
                        ld.tier_a_seg_w3 |= ((s_id + 1) & 0xFF) << 16
                        bound_tensors += 1
                    elif "shared_up_nz" in nm:
                        s_id, (off,) = resolve_moe_group(l_idx, [nm])
                        ld.shared_gate_up_scale_off = off
                        ld.tier_a_seg_w3 |= ((s_id + 1) & 0xFF) << 24
                        bound_tensors += 1
                    elif "shared_down_nz" in nm:
                        s_id, (off,) = resolve_moe_group(l_idx, [nm])
                        ld.shared_down_off = off
                        ld.tier_a_seg_w4 |= ((s_id + 1) & 0xFF) << 0
                        bound_tensors += 1
                elif f"raw:{nm}" in delta_entries:
                    if "router_weight" in nm:
                        ld.router_w_off = delta_off(f"raw:{nm}")
                        bound_tensors += 1
                    elif "shared_gate_logit_weight" in nm:
                        ld.shared_gate_w_off = delta_off(f"raw:{nm}")
                        bound_tensors += 1
                    elif "shared_gate_nz" in nm:
                        ld.shared_gate_up_off = delta_off(f"raw:{nm}")
                        bound_tensors += 1
                    elif "shared_up_nz" in nm:
                        ld.shared_gate_up_scale_off = delta_off(f"raw:{nm}")
                        bound_tensors += 1
                    elif "shared_down_nz" in nm:
                        ld.shared_down_off = delta_off(f"raw:{nm}")
                        bound_tensors += 1

        elif (
            ot
            in (
                "MoeExpertSwigluDownW3w4g64LocalLM",
                "MoeExpertSwigluDownW4a8LocalLM",
                "MoeExpertSwigluDownQ3kLocalLM",
            )
            and l_idx is not None
        ):
            w_inps = [nm for nm in inps if nm in gmap]
            if len(w_inps) >= 6:
                seg0, offs = resolve_moe_group(l_idx, w_inps[:6])
                ld = layers[l_idx]
                ld.moe_seg = seg0
                ld.moe_gate_w_lo_off = offs[0]
                ld.moe_gate_w_hi_off = offs[1]
                ld.moe_gate_scale_off = offs[2]
                ld.moe_down_w_lo_off = offs[3]
                ld.moe_down_scale_off = offs[4]
                ld.moe_down_w_hi_off = offs[5]
                bound_tensors += 6

        elif ot == "PleDecodeFusedLocalLM":
            w_inps = [nm for nm in inps if nm in gmap]
            if w_inps:
                _, off_p = resolve_shared(w_inps[0])
                ple_desc.ple_gate_off = off_p
                if len(w_inps) > 1:
                    _, ple_desc.ple_proj_off = resolve_shared(w_inps[1])
                if len(w_inps) > 2:
                    _, ple_desc.ple_norm_off = resolve_shared(w_inps[2])
                bound_tensors += min(len(w_inps), 3)

    if (
        lm_desc.final_norm_off == INVALID_OFF
        and "synth:final_norm_ones" in delta_entries
    ):
        lm_desc.final_norm_off = delta_off("synth:final_norm_ones")
        bound_tensors += 1
    if "ple:key_query_norm" in delta_entries:
        ple_desc.ple_norm_off = delta_off("ple:key_query_norm")
        bound_tensors += 1
    if "raw:ple_gain_conv_norm" in delta_entries:
        ple_desc.ple_gate_off = delta_off("raw:ple_gain_conv_norm")
        bound_tensors += 1
    if "raw:ple_taps" in delta_entries:
        ple_desc.ple_proj_off = delta_off("raw:ple_taps")
        bound_tensors += 1
    if "raw:layer_01_ple_key_fp16_weight" in delta_entries:
        ple_desc.ple_key_w_off = delta_off("raw:layer_01_ple_key_fp16_weight")
        bound_tensors += 1
    if "raw:layer_01_ple_value_fp16_weight" in delta_entries:
        ple_desc.ple_val_w_off = delta_off("raw:layer_01_ple_value_fp16_weight")
        bound_tensors += 1
    if zn128_fp16:
        ple_desc.ple_zn128 = 1
        for ld in layers:
            if ld.layer_type == LAYER_TYPE_QSA:
                ld.idx_proj_zn128 = 1

    hdr = MegaCmdHeader(
        kv_cap=kv_cap,
        lm_seg=delta_hi_seg_id if dual_delta else delta_seg_id,
        lm_mhc_fmt=MHC_FMT_W8A8_PC if mhc_w8a8 else MHC_FMT_FP16,
        lm_weight_fmt=1 if (tier_b_zero_copy and not tier_b_tk1_zero_copy) else 0,
        ple_seg=delta_seg_id,
    )

    buf = bytearray(CMD_TOTAL_BYTES)
    buf[0 : CMD_HDR_WORDS * 4] = hdr.pack()
    for i, ld in enumerate(layers):
        s = (CMD_LAYERS_BASE_WORD + i * LAYER_DESC_WORDS) * 4
        buf[s : s + LAYER_DESC_WORDS * 4] = ld.pack()
    s_lm = CMD_LM_HEAD_BASE_WORD * 4
    buf[s_lm : s_lm + 256] = lm_desc.pack()
    s_ple = CMD_PLE_BASE_WORD * 4
    buf[s_ple : s_ple + 256] = ple_desc.pack()

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd_path = out_dir / "cmd_gm.bin"
    off_path = out_dir / "mega_layer_offsets.bin"
    cmd_path.write_bytes(bytes(buf))
    off_path.write_bytes(
        bytes(buf[CMD_LAYERS_BASE_WORD * 4 : (CMD_PLE_BASE_WORD + 64) * 4])
    )

    seg_meta = {
        "schema_version": 1,
        "magic": hex(MEGA_MAGIC),
        "cmd_bytes": len(buf),
        "layer_offsets_bytes": off_path.stat().st_size,
        "num_layers": NUM_LAYERS,
        "bound_tensors": bound_tensors,
        "shared_bank_bytes": shared_size,
        "delta_seg_id": delta_seg_id,
        "delta_hi_seg_id": delta_hi_seg_id if dual_delta else None,
        "dual_delta": dual_delta,
        "segments": segments,
    }
    (out_dir / "segment_map.json").write_text(
        json.dumps(seg_meta, indent=2) + "\n", encoding="utf-8"
    )
    return seg_meta


def verify_cmd_gm(
    cmd_bytes: bytes,
    *,
    segments: list[dict[str, Any]] | None = None,
    strict: bool = False,
) -> MegaCmdHeader:
    """Validate cmd_gm binary buffer against qwen4_mega_contract.h invariants.

    When strict=True, checks all consumed offsets across all 40 layers + LM Head,
    and verifies every offset is strictly < target segment size when segments is provided.
    """
    if len(cmd_bytes) != CMD_TOTAL_BYTES:
        raise ValueError(f"cmd_gm size {len(cmd_bytes)} != {CMD_TOTAL_BYTES}")
    hdr = MegaCmdHeader.unpack(cmd_bytes[:256])
    if hdr.magic != MEGA_MAGIC:
        raise ValueError(
            f"Invalid MegaCmdHeader magic: {hex(hdr.magic)} != {hex(MEGA_MAGIC)}"
        )
    if hdr.version != MEGA_VERSION:
        raise ValueError(f"Unsupported MegaCmdHeader version: {hdr.version}")
    if not (1 <= hdr.live_tokens <= 4):
        raise ValueError(f"Invalid live_tokens: {hdr.live_tokens}")
    if not (0 <= hdr.start_layer < hdr.end_layer <= NUM_LAYERS):
        raise ValueError(f"Invalid layer range [{hdr.start_layer}, {hdr.end_layer})")

    seg_sizes = {int(s["seg_id"]): int(s["size"]) for s in segments} if segments else {}

    def _chk(label: str, seg_id: int, off: int) -> None:
        if off == INVALID_OFF:
            raise ValueError(f"Unbound 0xFFFFFFFF offset at {label}")
        if seg_id in seg_sizes and off >= seg_sizes[seg_id]:
            raise ValueError(
                f"Offset out of bounds at {label}: {off} >= seg[{seg_id}].size={seg_sizes[seg_id]}"
            )

    gdn_cnt = 0
    qsa_cnt = 0
    for i in range(NUM_LAYERS):
        s = (CMD_LAYERS_BASE_WORD + i * LAYER_DESC_WORDS) * 4
        ld = LayerOffsetDesc.unpack(cmd_bytes[s : s + 256])
        if ld.layer_type == LAYER_TYPE_GDN:
            gdn_cnt += 1
        elif ld.layer_type == LAYER_TYPE_QSA:
            qsa_cnt += 1
        else:
            raise ValueError(f"Layer {i} invalid layer_type={ld.layer_type}")
        if ld.weight_seg >= MAX_WEIGHT_SEGS or ld.moe_seg >= MAX_WEIGHT_SEGS:
            raise ValueError(f"Layer {i} segment out of bounds")
        if strict:

            def _dec_seg(word: int, shift: int) -> int:
                enc = (word >> shift) & 0xFF
                if enc == 0:
                    return ld.weight_seg
                if enc > MAX_WEIGHT_SEGS:
                    raise ValueError(f"L{i:02d} invalid tier_a seg encoding={enc}")
                return enc - 1

            for nm, off, tseg in (
                ("mhc1_norm", ld.mhc1_norm_off, _dec_seg(ld.tier_a_seg_w4, 8)),
                ("mhc1_down", ld.mhc1_down_off, ld.weight_seg),
                ("mhc1_down_scale", ld.mhc1_down_scale_off, ld.weight_seg),
                ("mhc1_up", ld.mhc1_up_off, ld.weight_seg),
                ("mhc1_up_scale", ld.mhc1_up_scale_off, ld.weight_seg),
                ("mhc1_inject", ld.mhc1_inject_off, ld.weight_seg),
                ("mhc2_norm", ld.mhc2_norm_off, _dec_seg(ld.tier_a_seg_w4, 16)),
                ("mhc2_down", ld.mhc2_down_off, ld.weight_seg),
                ("mhc2_down_scale", ld.mhc2_down_scale_off, ld.weight_seg),
                ("mhc2_up", ld.mhc2_up_off, ld.weight_seg),
                ("mhc2_up_scale", ld.mhc2_up_scale_off, ld.weight_seg),
                ("mhc2_inject", ld.mhc2_inject_off, ld.weight_seg),
                ("router_w", ld.router_w_off, _dec_seg(ld.tier_a_seg_w3, 0)),
                (
                    "shared_gate_up",
                    ld.shared_gate_up_off,
                    _dec_seg(ld.tier_a_seg_w3, 16),
                ),
                (
                    "shared_gate_up_scale",
                    ld.shared_gate_up_scale_off,
                    _dec_seg(ld.tier_a_seg_w3, 24),
                ),
                ("shared_down", ld.shared_down_off, _dec_seg(ld.tier_a_seg_w4, 0)),
                ("shared_down_scale", ld.shared_down_scale_off, ld.weight_seg),
                ("shared_gate_w", ld.shared_gate_w_off, _dec_seg(ld.tier_a_seg_w3, 8)),
            ):
                if (
                    ld.mhc_fmt == MHC_FMT_FP16
                    and nm.startswith("mhc")
                    and nm.endswith(("_scale", "_inject"))
                ):
                    if off != INVALID_OFF:
                        raise ValueError(f"L{i:02d}.{nm} must be unused for FP16")
                    continue
                _chk(f"L{i:02d}.{nm}", tseg, off)
            for k, off in enumerate(ld.attn_off):
                target_seg = ld.weight_seg
                if ld.layer_type == LAYER_TYPE_QSA and ld.attn_fmt == ATTN_FMT_W8A8:
                    slot_shift = {
                        0: 0,
                        1: 0,
                        2: 8,
                        3: 8,
                        6: 16,
                        7: 16,
                        8: 24,
                        9: 24,
                    }.get(k)
                    if slot_shift is not None:
                        enc_word = (
                            ld.qsa_w8a8_w_segs
                            if (k in (0, 2, 6, 8) or ld.qsa_w8a8_s_segs == 0)
                            else ld.qsa_w8a8_s_segs
                        )
                        enc = (enc_word >> slot_shift) & 0xFF
                        if enc == 0 or enc > MAX_WEIGHT_SEGS:
                            raise ValueError(
                                f"L{i:02d}.attn[{k}] invalid W8A8 seg encoding={enc}"
                            )
                        target_seg = enc - 1
                if ld.layer_type == LAYER_TYPE_GDN:
                    gdn_lane = {
                        1: (ld.tier_a_seg_w4, 24),
                        3: (ld.tier_a_seg_w5, 0),
                        4: (ld.tier_a_seg_w5, 8),
                        6: (ld.tier_a_seg_w5, 16),
                        2: (ld.tier_a_seg_w5, 24),
                    }.get(k)
                    if gdn_lane is not None:
                        target_seg = _dec_seg(*gdn_lane)
                    if ld.attn_fmt == ATTN_FMT_W4A8_TK0:
                        tk0_lane = {
                            0: (ld.tier_b_seg_w6, 0),
                            8: (ld.tier_b_seg_w6, 8),
                            5: (ld.tier_b_seg_w6, 16),
                            9: (ld.tier_b_seg_w6, 24),
                            7: (ld.tier_b_seg_w7, 0),
                            10: (ld.tier_b_seg_w7, 8),
                        }.get(k)
                        if tk0_lane is not None:
                            target_seg = _dec_seg(*tk0_lane)
                    elif ld.attn_fmt == ATTN_FMT_W4A8_TK1:
                        tk1_lane = {
                            0: (ld.tier_b_seg_w6, 0),
                            5: (ld.tier_b_seg_w6, 16),
                            7: (ld.tier_b_seg_w7, 0),
                        }.get(k)
                        if tk1_lane is not None:
                            target_seg = _dec_seg(*tk1_lane)
                else:
                    qsa_lane = {
                        4: (ld.tier_a_seg_w4, 24),
                        5: (ld.tier_a_seg_w5, 0),
                        10: (ld.tier_a_seg_w5, 8),
                        11: (ld.tier_a_seg_w5, 16),
                        12: (ld.tier_a_seg_w5, 24),
                    }.get(k)
                    if qsa_lane is not None:
                        target_seg = _dec_seg(*qsa_lane)
                _chk(f"L{i:02d}.attn[{k}]", target_seg, off)
            for nm, off in (
                ("moe_gate_w_lo", ld.moe_gate_w_lo_off),
                ("moe_gate_w_hi", ld.moe_gate_w_hi_off),
                ("moe_gate_scale", ld.moe_gate_scale_off),
                ("moe_down_w_lo", ld.moe_down_w_lo_off),
                ("moe_down_w_hi", ld.moe_down_w_hi_off),
                ("moe_down_scale", ld.moe_down_scale_off),
            ):
                _chk(f"L{i:02d}.{nm}", ld.moe_seg, off)
    if (gdn_cnt, qsa_cnt) != (NUM_GDN_LAYERS, NUM_QSA_LAYERS):
        raise ValueError(f"Expected 30 GDN + 10 QSA, got {gdn_cnt} + {qsa_cnt}")
    if strict:
        s_lm = CMD_LM_HEAD_BASE_WORD * 4
        lm_w = struct.unpack("<64I", cmd_bytes[s_lm : s_lm + 256])
        lm_segs_w = lm_w[10]

        def _dec_lm_seg(shift: int) -> int:
            enc = (lm_segs_w >> shift) & 0xFF
            if enc == 0:
                return hdr.lm_seg
            if enc > MAX_WEIGHT_SEGS:
                raise ValueError(f"LM invalid seg encoding={enc}")
            return enc - 1

        for idx_w, nm, tseg in (
            (0, "mhc_norm", _dec_lm_seg(16)),
            (1, "mhc_down", hdr.lm_seg),
            (2, "mhc_down_scale", hdr.lm_seg),
            (3, "mhc_up", hdr.lm_seg),
            (4, "mhc_up_scale", hdr.lm_seg),
            (5, "mhc_inject", hdr.lm_seg),
            (6, "final_norm", hdr.lm_seg),
            (7, "lm_weight", _dec_lm_seg(0)),
        ):
            if hdr.lm_mhc_fmt == MHC_FMT_FP16 and nm.endswith(("_scale", "_inject")):
                if lm_w[idx_w] != INVALID_OFF:
                    raise ValueError(f"LM.{nm} must be unused for FP16")
                continue
            _chk(f"LM.{nm}", tseg, lm_w[idx_w])
        if hdr.lm_weight_fmt == 1:
            _chk("LM.lm_scale", _dec_lm_seg(8), lm_w[9])
        s_ple = CMD_PLE_BASE_WORD * 4
        ple_w = struct.unpack("<64I", cmd_bytes[s_ple : s_ple + 256])
        for idx_w, nm in (
            (0, "ple_gate"),
            (1, "ple_proj"),
            (2, "ple_norm"),
            (4, "ple_key_w"),
            (5, "ple_val_w"),
        ):
            _chk(f"PLE.{nm}", hdr.ple_seg, ple_w[idx_w])
    return hdr


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ep-dir", type=Path, required=True)
    ap.add_argument("--weight-layout", type=Path, required=True)
    ap.add_argument("--delta-manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--shared-bank-bytes", type=int, default=None)
    ap.add_argument("--kv-cap", type=int, default=16384)
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Assert zero 0xFFFFFFFF offsets and strict bounds",
    )
    args = ap.parse_args()

    meta = build_mega_layer_offsets(
        args.ep_dir,
        args.weight_layout,
        args.delta_manifest,
        args.out_dir,
        shared_bank_bytes=args.shared_bank_bytes,
        kv_cap=args.kv_cap,
    )
    verify_cmd_gm(
        (args.out_dir / "cmd_gm.bin").read_bytes(),
        segments=meta["segments"],
        strict=args.strict,
    )
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
