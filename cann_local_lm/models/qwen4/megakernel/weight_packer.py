#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Megakernel delta weight packer:
  - 82x mHC FP16 (di_fused_w, up_fused_w) -> Per-Channel W8A8 (inject 4 rows kept FP16)
  - 91x W4A8 decode (FRACTAL_Z + uint64 scale) -> Stage B TK=1 contiguous interleaved blocks
  - 43x GemvFp16 alignment / direct-share accounting
Zero modification to shared weight_0.weight; outputs 4096-B aligned mega_delta_weights.bin.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

HIDDEN = 2048
STREAMS = 4
RANK = 256
ALIGNED_GATES = 16
RESIDUAL = HIDDEN * STREAMS  # 8192

DOWN_NZ_SHAPE = (32, 69632)
UP_NZ_SHAPE = (RESIDUAL // 16, RANK, 16)
UP_STRIPS = ((0, 28), (28, 56), (56, 84), (84, 112), (112, 128))

MHC_W8_SCALE_MASK = np.uint32(0xFFFFE000)
MHC_DOWN_W8_SHAPE = (32, 65536)
MHC_UP_W8_SHAPE = (16, 131072)

W4_MAX_CHUNK_N = 2048
W4_GROUP_K = 128
W4_BYTES_PER_COL_GROUP = 66  # 64 B W4 + 2 B inline FP16 scale
W4_TARGET_OPS = ("GemvW4a8LocalLM", "W4a8QkvConv1dDecodeLocalLM")

TENSOR_ALIGN = 512
PAGE_ALIGN = 4096


def unpack_di_fused_fp16(di_bytes: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Losslessly unpack Prefill/Decode di_fused_w [32, 69632] FP16 -> (down [256, 8192], inject [4, 8192]) FP16."""
    arr = np.frombuffer(di_bytes, dtype="<f2")
    if arr.size != DOWN_NZ_SHAPE[0] * DOWN_NZ_SHAPE[1]:
        raise ValueError(
            f"Unexpected di_fused_w size: {len(di_bytes)} B (expected {DOWN_NZ_SHAPE[0] * DOWN_NZ_SHAPE[1] * 2} B)"
        )
    out = arr.reshape(DOWN_NZ_SHAPE)
    joint = np.empty((RANK + ALIGNED_GATES, RESIDUAL), dtype="<f2")
    for kt in range(32):
        w0 = (
            out[kt, : 256 * 144]
            .reshape(16, 9, 16, 16)
            .transpose(1, 2, 0, 3)
            .reshape(144, 256)
        )
        w1 = (
            out[kt, 256 * 144 :]
            .reshape(16, 8, 16, 16)
            .transpose(1, 2, 0, 3)
            .reshape(128, 256)
        )
        joint[:144, kt * 256 : (kt + 1) * 256] = w0
        joint[144:, kt * 256 : (kt + 1) * 256] = w1
    down = np.ascontiguousarray(joint[:RANK, :], dtype="<f2")
    inject = np.ascontiguousarray(joint[RANK : RANK + STREAMS, :], dtype="<f2")
    return down, inject


def unpack_up_fused_fp16(up_bytes: bytes) -> np.ndarray:
    """Losslessly unpack Prefill/Decode up_fused_w [512, 256, 16] FP16 -> up [8192, 256] FP16."""
    arr = np.frombuffer(up_bytes, dtype="<f2")
    expected = UP_NZ_SHAPE[0] * UP_NZ_SHAPE[1] * UP_NZ_SHAPE[2]
    if arr.size != expected:
        raise ValueError(
            f"Unexpected up_fused_w size: {len(up_bytes)} B (expected {expected * 2} B)"
        )
    blk = np.empty((STREAMS, HIDDEN // 16, 16, RANK // 16, 16), dtype="<f2")
    pos = 0
    for c0, c1 in UP_STRIPS:
        width = c1 - c0
        elems = STREAMS * (RANK // 16) * width * 16 * 16
        seg = arr[pos : pos + elems].reshape(STREAMS, RANK // 16, width, 16, 16)
        blk[:, c0:c1, :, :, :] = seg.transpose(0, 2, 3, 1, 4)
        pos += elems
    return np.ascontiguousarray(blk.reshape(RESIDUAL, RANK), dtype="<f2")


def quant_per_channel_mhc_w8(weight_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel symmetric int8 quantization with VDEQF16-masked uint64 scales."""
    wf = np.ascontiguousarray(weight_2d, dtype=np.float32)
    sc = np.maximum(np.max(np.abs(wf), axis=1) / 127.0, 1e-8).astype(np.float32)
    bits = sc.view(np.uint32) & MHC_W8_SCALE_MASK
    sc_eff = bits.view(np.float32)
    q = np.clip(np.rint(wf / sc_eff[:, None]), -127, 127).astype(np.int8)
    return q, bits.astype(np.uint64)


def pack_mhc_down_w8(
    down: np.ndarray, inject: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack HC down [256, 8192] -> W8 [32, 65536] i8 + [256] u64 scale; keep inject [4, 8192] FP16."""
    d_arr = np.asarray(down)
    i_arr = np.asarray(inject)
    if d_arr.shape != (RANK, RESIDUAL):
        raise ValueError(f"Unexpected HC down shape: {d_arr.shape}")
    if i_arr.shape[0] < STREAMS or i_arr.shape[1] != RESIDUAL:
        raise ValueError(f"Unexpected HC inject shape: {i_arr.shape}")
    q_down, down_scale = quant_per_channel_mhc_w8(d_arr)
    down_w8 = np.ascontiguousarray(
        q_down.reshape(16, 16, 32, 8, 32)
        .transpose(2, 3, 0, 1, 4)
        .reshape(MHC_DOWN_W8_SHAPE)
    )
    inject_f16 = np.ascontiguousarray(i_arr[:STREAMS], dtype="<f2")
    return down_w8, inject_f16, np.ascontiguousarray(down_scale, dtype="<u8")


def pack_mhc_up_w8(up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack HC up [8192, 256] -> W8 [16, 131072] i8 + [8192] u64 scale."""
    u_arr = np.asarray(up)
    if u_arr.shape != (RESIDUAL, RANK):
        raise ValueError(f"Unexpected HC up shape: {u_arr.shape}")
    q_up, up_scale = quant_per_channel_mhc_w8(u_arr)
    up_w8 = np.ascontiguousarray(
        q_up.reshape(4, 4, 32, 16, 8, 32)
        .transpose(1, 0, 4, 2, 3, 5)
        .reshape(MHC_UP_W8_SHAPE)
    )
    return up_w8, np.ascontiguousarray(up_scale, dtype="<u8")


def repack_fz_u64_to_interleaved_f16(
    fz_bytes: bytes, sc_u64_bytes: bytes, n: int, k: int
) -> bytes:
    """Repack legacy FRACTAL_Z [K//64, N//16, 16, 32] uint8 + [K//128, N] uint64 scales
    into Stage B TK=1 contiguous interleaved blocks [N, (K//128)*66] int8 with inline FP16 scales."""
    if not (256 <= k <= 4096 and k % 256 == 0 and n >= 256 and n % 256 == 0):
        raise ValueError(f"Unsupported TK=1 W4A8 shape: n={n}, k={k}")
    total_groups = k // W4_GROUP_K
    fz = np.frombuffer(fz_bytes, dtype=np.uint8).reshape(k // 64, n // 16, 16, 32)
    sc_u64 = np.frombuffer(sc_u64_bytes, dtype="<u8").reshape(total_groups, n)
    sc_f32 = sc_u64.astype(np.uint32).view("<f4")
    parts: list[np.ndarray] = []
    for n_base in range(0, n, W4_MAX_CHUNK_N):
        chunk_n = min(W4_MAX_CHUNK_N, n - n_base)
        n_tiles = chunk_n // 256
        f_start, f_end = n_base // 16, (n_base + chunk_n) // 16
        for g in range(total_groups):
            w_g = fz[2 * g : 2 * g + 2, f_start:f_end, :, :]
            w_int = np.ascontiguousarray(
                w_g.reshape(2, n_tiles, 16, 16, 32).transpose(1, 0, 2, 3, 4),
                dtype=np.uint8,
            ).reshape(-1)
            sc_g = np.ascontiguousarray(
                sc_f32[g, n_base : n_base + chunk_n].astype("<f2")
            ).view(np.uint8)
            parts.append(w_int)
            parts.append(sc_g)
    out = np.concatenate(parts, axis=0)
    expected = total_groups * n * W4_BYTES_PER_COL_GROUP
    if out.size != expected:
        raise ValueError(f"Interleaved repack size mismatch: {out.size} != {expected}")
    return out.tobytes()


def repack_s4_nk_to_w4a8_tk1(weight_s4: np.ndarray, weight_scale: np.ndarray) -> bytes:
    """Repack AutoRound calibrated two's-complement uint8 [N, K//2] + FP16 [N, K//128] scale
    directly into Stage B TK=1 contiguous interleaved blocks [N, (K//128)*66] int8."""
    u8 = np.ascontiguousarray(weight_s4, dtype=np.uint8)
    if u8.ndim != 2:
        raise ValueError(f"Expected 2D weight_s4 [N, K//2], got {u8.shape}")
    n, kh = u8.shape
    k = kh * 2
    if not (256 <= k <= 4096 and k % 256 == 0 and n >= 256 and n % 256 == 0):
        raise ValueError(f"Unsupported TK=1 W4A8 shape: n={n}, k={k}")
    total_groups = k // W4_GROUP_K
    sc_f16 = np.ascontiguousarray(weight_scale, dtype="<f2").T
    if sc_f16.shape != (total_groups, n):
        raise ValueError(
            f"Expected transposed scale shape {(total_groups, n)}, got {sc_f16.shape}"
        )
    fz = np.ascontiguousarray(
        u8.reshape(n // 16, 16, k // 64, 32).transpose(2, 0, 1, 3), dtype=np.uint8
    )
    parts: list[np.ndarray] = []
    for n_base in range(0, n, W4_MAX_CHUNK_N):
        chunk_n = min(W4_MAX_CHUNK_N, n - n_base)
        n_tiles = chunk_n // 256
        f_start, f_end = n_base // 16, (n_base + chunk_n) // 16
        for g in range(total_groups):
            w_g = fz[2 * g : 2 * g + 2, f_start:f_end, :, :]
            w_int = np.ascontiguousarray(
                w_g.reshape(2, n_tiles, 16, 16, 32).transpose(1, 0, 2, 3, 4),
                dtype=np.uint8,
            ).reshape(-1)
            sc_g = np.ascontiguousarray(
                sc_f16[g, n_base : n_base + chunk_n], dtype="<f2"
            ).view(np.uint8)
            parts.append(w_int)
            parts.append(sc_g)
    out = np.concatenate(parts, axis=0)
    expected = total_groups * n * W4_BYTES_PER_COL_GROUP
    if out.size != expected:
        raise ValueError(f"Interleaved repack size mismatch: {out.size} != {expected}")
    return out.tobytes()


_ST_DTYPE_MAP = {"U8": np.uint8, "I8": np.int8, "F16": "<f2", "F32": "<f4"}
_QSA_PROJ_MAP = {
    "query": "q_proj",
    "key": "k_proj",
    "value": "v_proj",
    "out": "o_proj",
}
_QSA_OP_RE = re.compile(r"^layer_(\d+)_project_(query|key|value|out)$")


class _AutoroundS4Reader:
    """Minimal zero-dependency safetensors reader for AutoRound g128 weight_s4 + weight_scale."""

    def __init__(self, autoround_dir: Path) -> None:
        self.root = autoround_dir.parent
        idx_path = autoround_dir / "index.json"
        if not idx_path.is_file():
            raise FileNotFoundError(f"Missing AutoRound index.json: {idx_path}")
        obj = json.loads(idx_path.read_text(encoding="utf-8"))
        self.weight_map: dict[str, str] = obj["weight_map"]
        self._headers: dict[Path, tuple[int, dict[str, Any]]] = {}

    def _get_header(self, shard_path: Path) -> tuple[int, dict[str, Any]]:
        cached = self._headers.get(shard_path)
        if cached is not None:
            return cached
        with shard_path.open("rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
        self._headers[shard_path] = (8 + hlen, hdr)
        return 8 + hlen, hdr

    def _read_tensor(self, key: str) -> np.ndarray:
        if key not in self.weight_map:
            raise KeyError(f"Key missing from AutoRound weight_map: {key}")
        rel = self.weight_map[key]
        shard = self.root / rel
        if not shard.is_file():
            shard = self.root / Path(rel).name
        data_base, hdr = self._get_header(shard)
        meta = hdr[key]
        off0, off1 = meta["data_offsets"]
        with shard.open("rb") as f:
            f.seek(data_base + off0)
            raw = f.read(off1 - off0)
        return np.frombuffer(raw, dtype=_ST_DTYPE_MAP[meta["dtype"]]).reshape(
            meta["shape"]
        )

    def load_qsa_proj(
        self, layer_idx: int, proj_short: str
    ) -> tuple[np.ndarray, np.ndarray]:
        hf_proj = _QSA_PROJ_MAP[proj_short]
        base = f"model.language_model.layers.{layer_idx}.self_attn.{hf_proj}"
        return self._read_tensor(f"{base}.weight_s4"), self._read_tensor(
            f"{base}.weight_scale"
        )


def repack_w8a8_fz_to_w4a8_tk1(
    w8_bytes: bytes, sc_u64_bytes: bytes, n: int, k: int
) -> bytes:
    """Dequantize FRACTAL_Z INT8 [N, K] + [N] uint64 per-channel scales, quantize to symmetric
    G=128 signed INT4, and pack into Stage B TK=1 contiguous interleaved [N, (K//128)*66] int8."""
    if not (256 <= k <= 4096 and k % 128 == 0 and n >= 256 and n % 256 == 0):
        raise ValueError(f"Unsupported W8A8->W4A8 TK=1 shape: n={n}, k={k}")
    arr = np.frombuffer(w8_bytes, dtype=np.int8)
    if arr.size != n * k:
        raise ValueError(f"W8A8 weight size mismatch: {arr.size} != {n * k}")
    if n > 2048 and n % 2048 == 0:
        w_s8 = (
            arr.reshape(n // 2048, k // 32, 128, 16, 32)
            .transpose(0, 2, 3, 1, 4)
            .reshape(n, k)
        )
    else:
        w_s8 = arr.reshape(k // 32, n // 16, 16, 32).transpose(1, 2, 0, 3).reshape(n, k)
    sc_u64 = np.frombuffer(sc_u64_bytes, dtype="<u8")
    if sc_u64.size != n:
        raise ValueError(f"W8A8 scale size mismatch: {sc_u64.size} != {n}")
    sc_f32 = sc_u64.astype(np.uint32).view("<f4")
    w_f32 = w_s8.astype(np.float32) * sc_f32[:, None]

    total_groups = k // W4_GROUP_K
    w_g = w_f32.reshape(n, total_groups, W4_GROUP_K)
    g_sc_f16 = np.maximum(np.max(np.abs(w_g), axis=-1) / 7.0, 1e-8).astype("<f2")
    g_sc_f32 = g_sc_f16.astype(np.float32)
    q = (
        np.clip(np.rint(w_g / g_sc_f32[:, :, None]), -7, 7)
        .astype(np.int8)
        .reshape(n, k)
    )
    lo = q[:, 0::2].astype(np.uint8) & np.uint8(0x0F)
    hi = (q[:, 1::2].astype(np.uint8) & np.uint8(0x0F)) << np.uint8(4)
    packed_nk = (lo | hi).reshape(n // 16, 16, k // 64, 32)
    fz = np.ascontiguousarray(packed_nk.transpose(2, 0, 1, 3), dtype=np.uint8)
    sc_u64_g = (g_sc_f32.T.view(np.uint32) & MHC_W8_SCALE_MASK).astype("<u8")
    return repack_fz_u64_to_interleaved_f16(fz.tobytes(), sc_u64_g.tobytes(), n, k)


def unpack_fp16_nz64_to_nk_rowmajor(
    nz64_bytes: bytes, n_stored: int, k: int, n_out: int = 640
) -> bytes:
    """Unpack _pack_fp16_prefill_nz64_from_nk [K, N_stored] FP16 -> [N_out, K] FP16 row-major."""
    arr = np.frombuffer(nz64_bytes, dtype="<f2")
    if arr.size != n_stored * k:
        raise ValueError(f"NZ64 size mismatch: {arr.size} != {n_stored * k}")
    w_kn = np.empty((k, n_stored), dtype="<f2")
    pos = 0
    n0 = 0
    while n0 < n_stored:
        n_rem = n_stored - n0
        n_step = n_rem if 256 < n_rem <= 320 else min(256, n_rem)
        for k0 in range(0, k, 64):
            elems = 64 * n_step
            blk = (
                arr[pos : pos + elems]
                .reshape(n_step // 16, 4, 16, 16)
                .transpose(1, 2, 0, 3)
                .reshape(64, n_step)
            )
            w_kn[k0 : k0 + 64, n0 : n0 + n_step] = blk
            pos += elems
        n0 += n_step
    return np.ascontiguousarray(w_kn[:, :n_out].T, dtype="<f2").tobytes()


def pack_fp16_nk_to_zn128(w_nk_bytes: bytes, n: int, k: int) -> bytes:
    """Pack FP16 row-major [N, K] (N % 128 == 0, K % 16 == 0) into contiguous 1D ZN128
    [N/128, K/16, 8, n0=16, k0=16] FP16 (exact same byte size)."""
    if n % 128 != 0 or k % 16 != 0:
        raise ValueError(f"ZN128 requires N%128==0 and K%16==0, got ({n}, {k})")
    w_nk = np.frombuffer(w_nk_bytes, dtype="<f2")
    if w_nk.size != n * k:
        raise ValueError(f"ZN128 size mismatch: {w_nk.size} != {n * k}")
    w_zn128 = np.ascontiguousarray(
        w_nk.reshape(n // 128, 8, 16, k // 16, 16).transpose(0, 3, 1, 2, 4),
        dtype="<f2",
    )
    return w_zn128.tobytes()


def repack_ab_proj_nz64_to_fzn128(nz64_bytes: bytes, k: int = HIDDEN) -> bytes:
    """Unpack GDN decay_and_gain_weight NZ64 [2048, 64] (a[0..31], b[32..63]) and pack into
    RunFusedAbProjFp16 layout [K/16=128, N/16=8, n0=16, k0=16] FP16 (512 KiB):
      - cols[0..31]  = a[0..31, :]
      - cols[32..63] = 0
      - cols[64..95] = b[0..31, :]
      - cols[96..127]= 0
    """
    ab_nk = np.frombuffer(
        unpack_fp16_nz64_to_nk_rowmajor(nz64_bytes, 64, k, 64), dtype="<f2"
    ).reshape(64, k)
    w128 = np.zeros((128, k), dtype="<f2")
    w128[0:32, :] = ab_nk[0:32, :]
    w128[64:96, :] = ab_nk[32:64, :]
    fzn = np.ascontiguousarray(
        w128.reshape(8, 16, k // 16, 16).transpose(2, 0, 1, 3), dtype="<f2"
    )
    return fzn.tobytes()


@dataclass
class DeltaPackStats:
    mhc_blocks: int = 0
    mhc_fp16_bytes: int = 0
    mhc_w8a8_bytes: int = 0
    w4_tk1_ops: int = 0
    w4_tk0_bytes: int = 0
    w4_tk1_bytes: int = 0
    gemv_fp16_ops: int = 0
    gemv_fp16_bytes: int = 0
    delta_bin_bytes: int = 0
    dry_run: bool = False

    @property
    def mhc_saved_bytes(self) -> int:
        return self.mhc_fp16_bytes - self.mhc_w8a8_bytes if self.mhc_w8a8_bytes else 0

    @property
    def w4_saved_bytes(self) -> int:
        return self.w4_tk0_bytes - self.w4_tk1_bytes

    @property
    def total_saved_bytes(self) -> int:
        return self.mhc_saved_bytes + self.w4_saved_bytes

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["mhc_saved_bytes"] = self.mhc_saved_bytes
        d["w4_saved_bytes"] = self.w4_saved_bytes
        d["total_saved_bytes"] = self.total_saved_bytes
        d["mhc_saved_mib"] = round(self.mhc_saved_bytes / 1048576.0, 2)
        d["w4_saved_mib"] = round(self.w4_saved_bytes / 1048576.0, 2)
        d["total_saved_mib"] = round(self.total_saved_bytes / 1048576.0, 2)
        return d


def _align_up(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


def _layer_idx_for_split(op_name: str, tname: str = "") -> int | None:
    import re

    m = re.search(r"layer_?(\d+)", op_name)
    if m:
        idx = int(m.group(1))
        if "experts_update_block" in op_name:
            return (
                idx + 1
            )  # layer_19_experts_update_block -> L20 (hi); layer_39 -> LM (hi)
        return idx
    m2 = re.search(r"layer_?(\d+)", tname)
    if m2:
        return int(m2.group(1))
    return None


def pack_megakernel_delta_weights(
    ep_dir: Path,
    weight_layout_path: Path,
    out_dir: Path,
    *,
    weight_bank_path: Path | None = None,
    mhc_w8a8: bool = True,
    interleaved_w4a8: bool = True,
    copy_gemv_fp16: bool = False,
    pack_all_non_moe: bool = True,
    split_dual_delta: bool = False,
    split_layer: int = 20,
    autoround_qsa_dir: Path | None = None,
    zn128_fp16: bool = True,
    qsa_native_w8a8: bool = False,
    tier_a_zero_copy: bool = False,
    tier_b_zero_copy: bool = False,
    tier_b_tk1_zero_copy: bool = False,
) -> dict[str, Any]:
    """Pack Megakernel delta weights (mHC W8A8 + W4A8 TK=1 + all non-MoE weights).

    When split_dual_delta=True, splits into two <=0.85 GiB 4096-B aligned files:
      - mega_delta_lo.bin (seg 9 / w9): L00..L{split_layer-1} + PLE
      - mega_delta_hi.bin (seg 8 / w8): L{split_layer}..L39 + LM-Head
    """
    if tier_b_tk1_zero_copy:
        tier_b_zero_copy = True
        tier_a_zero_copy = True
    doc = json.loads(
        (ep_dir / "prefill_ep_json_with_ascend_ir.json").read_text(encoding="utf-8")
    )
    winfo = json.loads((ep_dir / "weight_info.json").read_text(encoding="utf-8"))
    shared_layout: dict[str, dict[str, int]] = json.loads(
        weight_layout_path.read_text(encoding="utf-8")
    )

    graph = doc["graph_module"]["graph"]
    tv = graph["tensor_values"]
    nodes = graph["nodes"]
    gkey = next(iter(winfo["graphs"].keys()))
    gmap: dict[str, str] = winfo["graphs"][gkey]
    blobs: dict[str, dict[str, Any]] = winfo["blobs"]

    out_dir.mkdir(parents=True, exist_ok=True)
    dry_run = weight_bank_path is None
    stats = DeltaPackStats(dry_run=dry_run)
    ar_reader = (
        _AutoroundS4Reader(autoround_qsa_dir)
        if (autoround_qsa_dir is not None and not dry_run)
        else None
    )

    delta_entries: dict[str, dict[str, Any]] = {}
    bank_f = weight_bank_path.open("rb") if weight_bank_path is not None else None

    if split_dual_delta:
        bin_paths = {
            "lo": out_dir / "mega_delta_lo.bin",
            "hi": out_dir / "mega_delta_hi.bin",
        }
    elif tier_b_zero_copy:
        bin_paths = {"lo": out_dir / "mega_delta_lo.bin"}
    else:
        bin_paths = {"lo": out_dir / "mega_delta_weights.bin"}

    out_files = {k: (None if dry_run else p.open("wb")) for k, p in bin_paths.items()}
    cur_offs = {k: 0 for k in bin_paths}
    sha_to_delta: dict[tuple[str, str], dict[str, Any]] = {}

    def read_shared(tname: str) -> bytes:
        sha = gmap[tname]
        if sha not in shared_layout:
            raise KeyError(
                f"Tensor {tname} (sha={sha[:12]}) missing from shared weight_layout.json"
            )
        span = shared_layout[sha]
        assert bank_f is not None
        bank_f.seek(span["offset"])
        data = bank_f.read(span["size"])
        if len(data) != span["size"]:
            raise ValueError(f"Short read for {tname}: {len(data)} != {span['size']}")
        return data

    def emit_tensor(
        key: str,
        data: bytes | None,
        size: int,
        shape: list[int],
        dtype: str,
        *,
        bucket: str = "lo",
    ) -> dict[str, Any]:
        bkt = bucket if split_dual_delta else "lo"
        if data is not None:
            digest = hashlib.sha256(data).hexdigest()
            if (bkt, digest) in sha_to_delta:
                rec = dict(sha_to_delta[(bkt, digest)], shape=shape, dtype=dtype)
                delta_entries[key] = rec
                return rec
        else:
            digest = f"dryrun:{key}"
        aligned = _align_up(cur_offs[bkt], TENSOR_ALIGN)
        out_f = out_files[bkt]
        if out_f is not None and aligned > cur_offs[bkt]:
            out_f.write(b"\x00" * (aligned - cur_offs[bkt]))
        cur_offs[bkt] = aligned
        if out_f is not None:
            assert data is not None
            out_f.write(data)
        rec = {
            "bank": "delta",
            "bucket": bkt,
            "offset": cur_offs[bkt],
            "size": size,
            "sha256": digest,
            "shape": shape,
            "dtype": dtype,
        }
        cur_offs[bkt] += size
        delta_entries[key] = rec
        if data is not None:
            sha_to_delta[(bkt, digest)] = rec
        return rec

    def pick_bucket(op_name: str, tname: str = "") -> str:
        if not split_dual_delta:
            return "lo"
        if "readout" in op_name or "final" in op_name or "readout" in tname:
            return "hi"
        l_idx = _layer_idx_for_split(op_name, tname)
        if l_idx is not None and l_idx >= split_layer:
            return "hi"
        return "lo"

    try:
        for node in nodes:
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
            bkt = pick_bucket(op_name)

            if ot == "MhcBlockQuantDecodeLocalLM":
                di_name = next(
                    (n for n in inps if n in gmap and "di_fused_w" in n), None
                )
                up_name = next(
                    (n for n in inps if n in gmap and "up_fused_w" in n), None
                )
                norm_name = next(
                    (n for n in inps if n in gmap and "norm_gain" in n), None
                )
                is_lm_mhc = (
                    ("layer_39_experts_update_block" in op_name)
                    or ("readout" in op_name)
                    or ("final" in op_name)
                )
                if (
                    pack_all_non_moe
                    and norm_name is not None
                    and (not tier_a_zero_copy or (is_lm_mhc and not tier_b_zero_copy))
                ):
                    n_sz = blobs[gmap[norm_name]]["size"]
                    n_sh = [d["as_int"] for d in tv[norm_name]["sizes"]]
                    emit_tensor(
                        f"raw:{norm_name}",
                        None if dry_run else read_shared(norm_name),
                        n_sz,
                        n_sh,
                        "DT_FLOAT16",
                        bucket=bkt,
                    )
                if di_name is None or up_name is None:
                    if not mhc_w8a8:
                        raise ValueError(f"{op_name}: missing FP16 mHC weights")
                    continue
                di_sz = blobs[gmap[di_name]]["size"]
                up_sz = blobs[gmap[up_name]]["size"]
                stats.mhc_blocks += 1
                stats.mhc_fp16_bytes += di_sz + up_sz
                if not mhc_w8a8:
                    # The FP16 kernel consumes the original fused down + inject layout.
                    for name, size in ((di_name, di_sz), (up_name, up_sz)):
                        shape = [d["as_int"] for d in tv[name]["sizes"]]
                        data = None if dry_run else read_shared(name)
                        if 2 * int(np.prod(shape)) != size or (
                            data is not None and len(data) != size
                        ):
                            raise ValueError(
                                f"{op_name}: invalid FP16 mHC size for {name}"
                            )
                        emit_tensor(
                            f"raw:{name}", data, size, shape, "DT_FLOAT16", bucket=bkt
                        )
                    continue

                if dry_run:
                    dw8_sz = MHC_DOWN_W8_SHAPE[0] * MHC_DOWN_W8_SHAPE[1]
                    inj_sz = STREAMS * RESIDUAL * 2
                    dsc_sz = RANK * 8
                    uw8_sz = MHC_UP_W8_SHAPE[0] * MHC_UP_W8_SHAPE[1]
                    usc_sz = RESIDUAL * 8
                    emit_tensor(
                        f"{op_name}.down_w8",
                        None,
                        dw8_sz,
                        list(MHC_DOWN_W8_SHAPE),
                        "DT_INT8",
                        bucket=bkt,
                    )
                    emit_tensor(
                        f"{op_name}.inject_f16",
                        None,
                        inj_sz,
                        [STREAMS, RESIDUAL],
                        "DT_FLOAT16",
                        bucket=bkt,
                    )
                    emit_tensor(
                        f"{op_name}.down_scale",
                        None,
                        dsc_sz,
                        [RANK],
                        "DT_UINT64",
                        bucket=bkt,
                    )
                    emit_tensor(
                        f"{op_name}.up_w8",
                        None,
                        uw8_sz,
                        list(MHC_UP_W8_SHAPE),
                        "DT_INT8",
                        bucket=bkt,
                    )
                    emit_tensor(
                        f"{op_name}.up_scale",
                        None,
                        usc_sz,
                        [RESIDUAL],
                        "DT_UINT64",
                        bucket=bkt,
                    )
                    stats.mhc_w8a8_bytes += dw8_sz + inj_sz + dsc_sz + uw8_sz + usc_sz
                else:
                    down_f16, inj_f16 = unpack_di_fused_fp16(read_shared(di_name))
                    up_f16 = unpack_up_fused_fp16(read_shared(up_name))
                    down_w8, inject_f16, down_sc = pack_mhc_down_w8(down_f16, inj_f16)
                    up_w8, up_sc = pack_mhc_up_w8(up_f16)
                    b_dw8 = down_w8.tobytes()
                    b_inj = inject_f16.tobytes()
                    b_dsc = down_sc.tobytes()
                    b_uw8 = up_w8.tobytes()
                    b_usc = up_sc.tobytes()
                    emit_tensor(
                        f"{op_name}.down_w8",
                        b_dw8,
                        len(b_dw8),
                        list(MHC_DOWN_W8_SHAPE),
                        "DT_INT8",
                        bucket=bkt,
                    )
                    emit_tensor(
                        f"{op_name}.inject_f16",
                        b_inj,
                        len(b_inj),
                        [STREAMS, RESIDUAL],
                        "DT_FLOAT16",
                        bucket=bkt,
                    )
                    emit_tensor(
                        f"{op_name}.down_scale",
                        b_dsc,
                        len(b_dsc),
                        [RANK],
                        "DT_UINT64",
                        bucket=bkt,
                    )
                    emit_tensor(
                        f"{op_name}.up_w8",
                        b_uw8,
                        len(b_uw8),
                        list(MHC_UP_W8_SHAPE),
                        "DT_INT8",
                        bucket=bkt,
                    )
                    emit_tensor(
                        f"{op_name}.up_scale",
                        b_usc,
                        len(b_usc),
                        [RESIDUAL],
                        "DT_UINT64",
                        bucket=bkt,
                    )
                    stats.mhc_w8a8_bytes += (
                        len(b_dw8) + len(b_inj) + len(b_dsc) + len(b_uw8) + len(b_usc)
                    )

            elif ot in W4_TARGET_OPS and interleaved_w4a8 and len(inps) >= 5:
                if (
                    pack_all_non_moe
                    and not tier_a_zero_copy
                    and ot == "W4a8QkvConv1dDecodeLocalLM"
                ):
                    conv_name = next(
                        (n for n in inps if n in gmap and "conv_filter" in n), None
                    )
                    if conv_name is not None:
                        c_sz = blobs[gmap[conv_name]]["size"]
                        c_sh = [d["as_int"] for d in tv[conv_name]["sizes"]]
                        emit_tensor(
                            f"raw:{conv_name}",
                            None if dry_run else read_shared(conv_name),
                            c_sz,
                            c_sh,
                            "DT_FLOAT16",
                            bucket=bkt,
                        )
                if tier_b_zero_copy:
                    continue
                pn, sn = inps[1], inps[4]
                if pn not in gmap or sn not in gmap:
                    continue
                ps = tuple(d["as_int"] for d in tv[pn]["sizes"])
                ss = tuple(d["as_int"] for d in tv[sn]["sizes"])
                if len(ps) != 2 or len(ss) != 2:
                    continue
                n, kh = ps
                k = kh * 2
                if not (
                    256 <= k <= 4096 and k % 256 == 0 and n >= 512 and n % 256 == 0
                ):
                    continue
                if ss != (k // W4_GROUP_K, n):
                    continue
                orig_sz = blobs[gmap[pn]]["size"] + blobs[gmap[sn]]["size"]
                tk1_sz = (k // W4_GROUP_K) * n * W4_BYTES_PER_COL_GROUP
                stats.w4_tk1_ops += 1
                stats.w4_tk0_bytes += orig_sz
                stats.w4_tk1_bytes += tk1_sz
                new_shape = [n, (k // W4_GROUP_K) * W4_BYTES_PER_COL_GROUP]
                if dry_run:
                    emit_tensor(
                        f"{op_name}.w4_tk1",
                        None,
                        tk1_sz,
                        new_shape,
                        "DT_INT8",
                        bucket=bkt,
                    )
                else:
                    repacked = repack_fz_u64_to_interleaved_f16(
                        read_shared(pn), read_shared(sn), n, k
                    )
                    emit_tensor(
                        f"{op_name}.w4_tk1",
                        repacked,
                        len(repacked),
                        new_shape,
                        "DT_INT8",
                        bucket=bkt,
                    )

            elif ot == "GemvW8a8LocalLM" and pack_all_non_moe and len(inps) >= 5:
                if qsa_native_w8a8:
                    continue
                wn, sn = inps[1], inps[4]
                if wn not in gmap or sn not in gmap:
                    continue
                ws = tuple(d["as_int"] for d in tv[wn]["sizes"])
                n, k = ws
                tk1_sz = (k // W4_GROUP_K) * n * W4_BYTES_PER_COL_GROUP
                new_shape = [n, (k // W4_GROUP_K) * W4_BYTES_PER_COL_GROUP]
                if dry_run:
                    emit_tensor(
                        f"{op_name}.w4_tk1",
                        None,
                        tk1_sz,
                        new_shape,
                        "DT_INT8",
                        bucket=bkt,
                    )
                else:
                    m_qsa = _QSA_OP_RE.match(op_name)
                    if ar_reader is not None and m_qsa is not None:
                        w_s4, w_sc = ar_reader.load_qsa_proj(
                            int(m_qsa.group(1)), m_qsa.group(2)
                        )
                        if w_s4.shape != (n, k // 2):
                            raise ValueError(
                                f"AutoRound shape mismatch for {op_name}: {w_s4.shape} != {(n, k // 2)}"
                            )
                        repacked = repack_s4_nk_to_w4a8_tk1(w_s4, w_sc)
                    else:
                        repacked = repack_w8a8_fz_to_w4a8_tk1(
                            read_shared(wn), read_shared(sn), n, k
                        )
                    emit_tensor(
                        f"{op_name}.w4_tk1",
                        repacked,
                        len(repacked),
                        new_shape,
                        "DT_INT8",
                        bucket=bkt,
                    )

            elif ot == "GemvFp16LocalLM":
                w_name = next((n for n in inps if n in gmap), None)
                if w_name is None:
                    continue
                w_sz = blobs[gmap[w_name]]["size"]
                stats.gemv_fp16_ops += 1
                stats.gemv_fp16_bytes += w_sz
                if pack_all_non_moe and "decay_and_gain" in w_name:
                    ab_sz = (
                        128 * HIDDEN * 2
                    )  # 512 KiB FRACTAL_ZN [K/16=128, N/16=8, n0=16, k0=16]
                    data = (
                        None
                        if dry_run
                        else repack_ab_proj_nz64_to_fzn128(read_shared(w_name), HIDDEN)
                    )
                    rec = emit_tensor(
                        f"raw:{w_name}",
                        data,
                        ab_sz,
                        [HIDDEN // 16, 8, 16, 16],
                        "DT_FLOAT16",
                        bucket=bkt,
                    )
                    delta_entries[f"{op_name}.gemv_fp16"] = dict(rec)
                elif pack_all_non_moe and "project_index" in w_name:
                    # The index kernel consumes 640 NK or ZN128 rows. The
                    # prefill bank stores padded NZ64 even when copying GEMVs.
                    w_shape = [d["as_int"] for d in tv[w_name]["sizes"]]
                    k_dim, n_stored = w_shape
                    out_sz = 640 * k_dim * 2
                    if dry_run:
                        data = None
                    else:
                        nk_raw = unpack_fp16_nz64_to_nk_rowmajor(
                            read_shared(w_name), n_stored, k_dim, 640
                        )
                        data = (
                            pack_fp16_nk_to_zn128(nk_raw, 640, k_dim)
                            if zn128_fp16
                            else nk_raw
                        )
                    rec = emit_tensor(
                        f"raw:{w_name}",
                        data,
                        out_sz,
                        [640, k_dim],
                        "DT_FLOAT16",
                        bucket=bkt,
                    )
                    delta_entries[f"{op_name}.gemv_fp16"] = dict(rec)
                elif copy_gemv_fp16:
                    w_shape = [d["as_int"] for d in tv[w_name]["sizes"]]
                    data = None if dry_run else read_shared(w_name)
                    rec = emit_tensor(
                        f"raw:{w_name}", data, w_sz, w_shape, "DT_FLOAT16", bucket=bkt
                    )
                    delta_entries[f"{op_name}.gemv_fp16"] = dict(rec)

            elif (
                pack_all_non_moe
                and not tier_a_zero_copy
                and ot
                in (
                    "GdnRecurrentFusedLocalLM",
                    "MoeRouterDispatchSharedDecodeLocalLM",
                    "QsaQkvRmsNormRopeLocalLM",
                    "QsaDecodeFusedLocalLM",
                )
            ):
                for w_name in inps:
                    if w_name not in gmap or (
                        w_name.endswith("_bias") and not w_name.endswith("_dt_bias")
                    ):
                        continue
                    key = f"raw:{w_name}"
                    if key in delta_entries:
                        continue
                    w_sz = blobs[gmap[w_name]]["size"]
                    w_shape = [d["as_int"] for d in tv[w_name]["sizes"]]
                    emit_tensor(
                        key,
                        None if dry_run else read_shared(w_name),
                        w_sz,
                        w_shape,
                        "DT_UINT8",
                        bucket=bkt,
                    )

        if pack_all_non_moe:
            ones_f16 = np.ones(HIDDEN, dtype="<f2").tobytes()
            emit_tensor(
                "synth:final_norm_ones",
                None if dry_run else ones_f16,
                len(ones_f16),
                [HIDDEN],
                "DT_FLOAT16",
                bucket="hi",
            )
            if "ple_gain_key_norm" in gmap and "ple_gain_query_norm" in gmap:
                if dry_run:
                    kq_sz = (
                        blobs[gmap["ple_gain_key_norm"]]["size"]
                        + blobs[gmap["ple_gain_query_norm"]]["size"]
                    )
                    emit_tensor(
                        "ple:key_query_norm",
                        None,
                        kq_sz,
                        [2, RESIDUAL],
                        "DT_FLOAT16",
                        bucket="lo",
                    )
                else:
                    kq_data = read_shared("ple_gain_key_norm") + read_shared(
                        "ple_gain_query_norm"
                    )
                    emit_tensor(
                        "ple:key_query_norm",
                        kq_data,
                        len(kq_data),
                        [2, RESIDUAL],
                        "DT_FLOAT16",
                        bucket="lo",
                    )
            for ple_nm in (
                "ple_gain_conv_norm",
                "ple_taps",
                "layer_01_ple_key_fp16_weight",
                "layer_01_ple_value_fp16_weight",
            ):
                if ple_nm in gmap:
                    p_sz = blobs[gmap[ple_nm]]["size"]
                    p_sh = [d["as_int"] for d in tv[ple_nm]["sizes"]]
                    if dry_run:
                        p_data = None
                    else:
                        raw_p = read_shared(ple_nm)
                        if zn128_fp16 and ple_nm in (
                            "layer_01_ple_key_fp16_weight",
                            "layer_01_ple_value_fp16_weight",
                        ):
                            p_data = pack_fp16_nk_to_zn128(raw_p, p_sh[0], p_sh[1])
                        else:
                            p_data = raw_p
                    emit_tensor(
                        f"raw:{ple_nm}", p_data, p_sz, p_sh, "DT_FLOAT16", bucket="lo"
                    )

        padded_sizes: dict[str, int] = {}
        for bkt, out_f in out_files.items():
            padded = _align_up(cur_offs[bkt], PAGE_ALIGN)
            if out_f is not None and padded > cur_offs[bkt]:
                out_f.write(b"\x00" * (padded - cur_offs[bkt]))
            padded_sizes[bkt] = padded
        stats.delta_bin_bytes = sum(padded_sizes.values())
    finally:
        if bank_f is not None:
            bank_f.close()
        for out_f in out_files.values():
            if out_f is not None:
                out_f.close()

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "mhc_w8a8": mhc_w8a8,
        "interleaved_w4a8": interleaved_w4a8,
        "copy_gemv_fp16": copy_gemv_fp16,
        "split_dual_delta": split_dual_delta,
        "split_layer": split_layer,
        "zn128_fp16": zn128_fp16,
        "qsa_native_w8a8": qsa_native_w8a8,
        "tier_a_zero_copy": tier_a_zero_copy,
        "tier_b_zero_copy": tier_b_zero_copy,
        "tier_b_tk1_zero_copy": tier_b_tk1_zero_copy,
        "delta_bin": None if dry_run else str(bin_paths["lo"]),
        "delta_bin_bytes": padded_sizes["lo"],
        "stats": stats.to_dict(),
        "entries": delta_entries,
    }
    if split_dual_delta:
        manifest["delta_lo_bin"] = None if dry_run else str(bin_paths["lo"])
        manifest["delta_hi_bin"] = None if dry_run else str(bin_paths["hi"])
        manifest["delta_lo_bytes"] = padded_sizes["lo"]
        manifest["delta_hi_bytes"] = padded_sizes["hi"]
    (out_dir / "mega_delta_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ep-dir", type=Path, required=True)
    ap.add_argument("--weight-layout", type=Path, required=True)
    ap.add_argument(
        "--weight-bank",
        type=Path,
        default=None,
        help="Optional weight_0.weight; omit for dry-run",
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--no-mhc-w8a8", action="store_true")
    ap.add_argument("--no-interleaved-w4a8", action="store_true")
    ap.add_argument("--copy-gemv-fp16", action="store_true")
    ap.add_argument(
        "--split-dual-delta",
        action="store_true",
        help="Split delta weights into w9 (L00..L19+PLE) and w8 (L20..L39+LM)",
    )
    ap.add_argument("--split-layer", type=int, default=20)
    ap.add_argument(
        "--autoround-qsa-dir",
        type=Path,
        default=None,
        help="Optional AutoRound g128 directory for calibrated QSA W4A8 Q/K/V/O",
    )
    ap.add_argument(
        "--no-zn128-fp16",
        action="store_true",
        help="Disable ZN128 layout for ColdPle W_key/W_val and QSA idx_proj",
    )
    ap.add_argument(
        "--qsa-native-w8a8",
        action="store_true",
        help="Zero-copy bind 10L QSA Q/K/V/O native W8A8 from weight_0.weight (skip QSA W4A8 in w8/w9)",
    )
    ap.add_argument(
        "--tier-a-zero-copy",
        action="store_true",
        help="Zero-copy bind Tier-A (Shared Expert + Router/SharedGate + Norms/Conv/Biases) from weight_0.weight w0..w7",
    )
    ap.add_argument(
        "--tier-b-zero-copy",
        action="store_true",
        help="Zero-copy bind Tier-B (30L GDN W4A8 TK=0 + LM-Head W4A8 TK=0 via w8 FileConstant)",
    )
    ap.add_argument(
        "--tier-b-tk1-zero-copy",
        action="store_true",
        help="Zero-copy bind Tier-B in unified TK=1 layout from shared weight_0.weight (attnFmt=0 + lmWeightFmt=0)",
    )
    args = ap.parse_args()

    manifest = pack_megakernel_delta_weights(
        args.ep_dir,
        args.weight_layout,
        args.out_dir,
        weight_bank_path=args.weight_bank,
        mhc_w8a8=not args.no_mhc_w8a8,
        interleaved_w4a8=not args.no_interleaved_w4a8,
        copy_gemv_fp16=args.copy_gemv_fp16,
        split_dual_delta=args.split_dual_delta,
        split_layer=args.split_layer,
        autoround_qsa_dir=args.autoround_qsa_dir,
        zn128_fp16=not args.no_zn128_fp16,
        qsa_native_w8a8=args.qsa_native_w8a8,
        tier_a_zero_copy=args.tier_a_zero_copy,
        tier_b_zero_copy=args.tier_b_zero_copy,
        tier_b_tk1_zero_copy=args.tier_b_tk1_zero_copy,
    )
    out_summary = dict(manifest["stats"])
    if args.split_dual_delta:
        out_summary["delta_lo_bytes"] = manifest["delta_lo_bytes"]
        out_summary["delta_hi_bytes"] = manifest["delta_hi_bytes"]
    print(json.dumps(out_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
