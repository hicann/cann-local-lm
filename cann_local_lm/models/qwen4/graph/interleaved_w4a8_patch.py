# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""EPair graph rewrite pass: repack W4A8 projections (GemvW4a8LocalLM,
W4a8QkvConv1dDecodeLocalLM, W4a8QkvConv1dSiluSplitLocalLM, GdnOutFusedW4a8LocalLM)
from legacy FRACTAL_Z + uint64 scale (TK=0) to contiguous interleaved 135,168 B blocks
+ inline FP16 scales (TK=1)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

MAX_CHUNK_N = 2048
GROUP_K = 128
BYTES_PER_COL_GROUP = 66  # 64 B W4 + 2 B inline FP16 scale
TARGET_OPS = (
    "GemvW4a8LocalLM",
    "W4a8QkvConv1dDecodeLocalLM",
    "W4a8QkvConv1dSiluSplitLocalLM",
    "GdnOutFusedW4a8LocalLM",
)


def _op_weight_scale_pairs(op_type: str, t_inps: list[str]) -> list[tuple[int, int]]:
    """Return list of (packed_x2_idx, x2_scale_idx) input index pairs for a target op."""
    if op_type in ("GemvW4a8LocalLM", "W4a8QkvConv1dDecodeLocalLM"):
        return [(1, 4)] if len(t_inps) >= 5 else []
    if op_type == "W4a8QkvConv1dSiluSplitLocalLM":
        pairs: list[tuple[int, int]] = []
        if len(t_inps) >= 5:
            pairs.append((1, 4))
        if len(t_inps) >= 11:
            pairs.append((8, 10))
        return pairs
    if op_type == "GdnOutFusedW4a8LocalLM":
        return [(3, 5)] if len(t_inps) >= 6 else []
    return []


def repack_fz_u64_to_interleaved_f16(
    fz_bytes: bytes, sc_u64_bytes: bytes, n: int, k: int
) -> bytes:
    """Repack legacy FRACTAL_Z [K//64, N//16, 16, 32] uint8 + [K//128, N] uint64 scales
    into contiguous interleaved blocks [N, (K//128)*66] int8 with inline FP16 scales."""
    total_groups = k // GROUP_K
    fz = np.frombuffer(fz_bytes, dtype=np.uint8).reshape(k // 64, n // 16, 16, 32)
    sc_u64 = np.frombuffer(sc_u64_bytes, dtype="<u8").reshape(total_groups, n)
    sc_f32 = sc_u64.astype(np.uint32).view("<f4")
    parts: list[np.ndarray] = []
    for n_base in range(0, n, MAX_CHUNK_N):
        chunk_n = min(MAX_CHUNK_N, n - n_base)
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
    expected = total_groups * n * BYTES_PER_COL_GROUP
    if out.size != expected:
        raise ValueError(f"Interleaved repack size mismatch: {out.size} != {expected}")
    return out.tobytes()


def _set_tensor_shape(tv_entry: dict, shape: tuple[int, ...]) -> None:
    tv_entry["sizes"] = [{"as_int": int(d)} for d in shape]
    if "strides" in tv_entry:
        strides: list[int] = []
        acc = 1
        for d in reversed(shape):
            strides.append(acc)
            acc *= int(d)
        tv_entry["strides"] = [{"as_int": s} for s in reversed(strides)]


def _extract_native_op(node: dict) -> dict | None:
    ops = node.get("ascend_ir", {}).get("ops", [])
    if len(ops) == 1 and ops[0].get("type") in TARGET_OPS:
        return ops[0]
    return None


def patch_epair_interleaved_w4a8(
    ep_dir: Path,
    tag: str,
    search_dirs: list[Path] | tuple[Path, ...] = (),
) -> int:
    """In-place EPair rewrite: convert eligible W4A8 ops in ep_dir to TK=1 interleaved blocks."""
    graph_p = ep_dir / "prefill_ep_json_with_ascend_ir.json"
    winfo_p = ep_dir / "weight_info.json"
    doc = json.loads(graph_p.read_text(encoding="utf-8"))
    winfo = json.loads(winfo_p.read_text(encoding="utf-8"))

    graph = doc["graph_module"]["graph"]
    tv = graph["tensor_values"]
    nodes = graph["nodes"]
    gkey = next(iter(winfo["graphs"].keys()))
    gmap = winfo["graphs"][gkey]
    blobs = winfo["blobs"]

    out_bin_name = "interleaved_w4a8_weights.bin"
    out_bin_path = ep_dir / out_bin_name
    tmp_bin_path = ep_dir / (out_bin_name + ".tmp")
    open_bins: dict[str, object] = {}

    def _resolve_bin_path(bname: str) -> Path:
        p = Path(bname)
        if p.is_absolute() and p.exists():
            return p
        cand = ep_dir / bname
        if cand.exists():
            return cand
        for d in search_dirs:
            for sub in (d / bname, d / "weight" / bname):
                if sub.exists():
                    return sub
        raise FileNotFoundError(
            f"Weight blob file '{bname}' not found in {ep_dir} or {search_dirs}"
        )

    def read_blob(tname: str) -> bytes:
        sha = gmap[tname]
        b = blobs[sha]
        bname = b["bin"]
        if bname not in open_bins:
            open_bins[bname] = _resolve_bin_path(bname).open("rb")
        f = open_bins[bname]
        f.seek(b["offset"])
        return f.read(b["size"])

    repacked = 0
    saved_bytes = 0
    out_offset = 0
    dummy_u64 = bytes(8)
    dummy_sha = hashlib.sha256(dummy_u64).hexdigest()

    try:
        with tmp_bin_path.open("wb") as out_f:

            def put_blob(data: bytes, sha: str | None = None) -> str:
                nonlocal out_offset
                digest = sha or hashlib.sha256(data).hexdigest()
                if digest not in blobs:
                    out_f.write(data)
                    blobs[digest] = {
                        "bin": out_bin_name,
                        "offset": out_offset,
                        "size": len(data),
                        "sha256": digest,
                        "format": "ND",
                        "_is_weight": True,
                    }
                    out_offset += len(data)
                return digest

            for node in nodes:
                native = _extract_native_op(node)
                if native is None:
                    continue
                op_type = native.get("type", "")
                t_inps = [
                    inp["arg"]["as_tensor"]["name"]
                    for inp in node.get("inputs", [])
                    if "as_tensor" in inp.get("arg", {})
                ]
                pairs = _op_weight_scale_pairs(op_type, t_inps)
                for p_idx, s_idx in pairs:
                    packed_name, scale_name = t_inps[p_idx], t_inps[s_idx]
                    if packed_name not in gmap or scale_name not in gmap:
                        continue
                    p_shape = tuple(d["as_int"] for d in tv[packed_name]["sizes"])
                    s_shape = tuple(d["as_int"] for d in tv[scale_name]["sizes"])
                    if len(p_shape) != 2 or len(s_shape) != 2:
                        continue
                    n, k_half = p_shape
                    k = k_half * 2
                    if not (
                        256 <= k <= 4096 and k % 256 == 0 and n >= 512 and n % 256 == 0
                    ):
                        continue
                    if s_shape != (k // GROUP_K, n):
                        continue

                    fz_raw = read_blob(packed_name)
                    sc_raw = read_blob(scale_name)
                    new_raw = repack_fz_u64_to_interleaved_f16(fz_raw, sc_raw, n, k)
                    saved_bytes += (len(fz_raw) + len(sc_raw)) - (
                        len(new_raw) + len(dummy_u64)
                    )

                    new_p_sha = put_blob(new_raw)
                    new_s_sha = put_blob(dummy_u64, dummy_sha)
                    gmap[packed_name] = new_p_sha
                    gmap[scale_name] = new_s_sha

                    new_p_shape = (n, (k // GROUP_K) * BYTES_PER_COL_GROUP)
                    new_s_shape = (1,)
                    _set_tensor_shape(tv[packed_name], new_p_shape)
                    _set_tensor_shape(tv[scale_name], new_s_shape)
                    native["inputDesc"][p_idx]["shape"] = list(new_p_shape)
                    native["inputDesc"][s_idx]["shape"] = list(new_s_shape)
                    repacked += 1
    finally:
        for f in open_bins.values():
            f.close()

    if repacked > 0:
        tmp_bin_path.replace(out_bin_path)
        graph_p.write_text(json.dumps(doc), encoding="utf-8")
        winfo_p.write_text(json.dumps(winfo, indent=2), encoding="utf-8")
        print(
            f"[INTERLEAVED_W4A8] {tag}: repacked {repacked} ops -> TK=1 "
            f"(new_bin={out_offset / 1e6:.2f} MB, net_saved={saved_bytes / 1e6:.2f} MB)"
        )
    elif tmp_bin_path.exists():
        tmp_bin_path.unlink()
    return repacked
