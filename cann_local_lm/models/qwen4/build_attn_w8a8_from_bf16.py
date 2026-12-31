#!/usr/bin/env python3
"""Quantize Qwen4-35B-A3B BF16 attention projections to W8A8 and merge with W4 g128 weights.

Supports two workflows in a single standalone script (requires only Python 3.9+ and NumPy;
uses `safetensors` if installed, with a built-in spec-compliant safetensors reader/writer
fallback so PyTorch is not required):

  Mode A — Quantize from official BF16 checkpoint + zero-copy merge with W4 g128:
    python3 build_attn_w8a8_from_bf16.py \\
      --bf16-dir /path/to/Qwen4-35B-A3B \\
      --g128-dir /path/to/qwen4_autoround/g128 \\
      --out-dir  /path/to/qwen4_autoround/g128_attn_w8a8_merged \\
      [--patch-out /path/to/qwen4_35b_a3b_attn_w8a8_patch.safetensors]

  Mode B — Fast zero-copy merge from an existing W8A8 patch + W4 g128 (~1-2 s):
    python3 build_attn_w8a8_from_bf16.py \\
      --patch    /path/to/qwen4_35b_a3b_attn_w8a8_patch.safetensors \\
      --g128-dir /path/to/qwen4_autoround/g128 \\
      --out-dir  /path/to/qwen4_autoround/g128_attn_w8a8_merged

  Standalone Patch-Only Mode (BF16 -> patch safetensors without g128 merge):
    python3 build_attn_w8a8_from_bf16.py \\
      --bf16-dir  /path/to/Qwen4-35B-A3B \\
      --patch-out /path/to/qwen4_35b_a3b_attn_w8a8_patch.safetensors

Exact Per-Channel Symmetric W8A8 Quantization Formula (130 projections = 260 tensors):
  - Scope:
      * 30 GDN linear-attention layers: `linear_attn.{in_proj_qkv, in_proj_z, out_proj}` (90 projections)
      * 10 QSA full-attention layers:   `self_attn.{q_proj, k_proj, v_proj, o_proj}`     (40 projections)
  - Given BF16 weight matrix W of shape [N, K]:
      1. Exact BF16 -> IEEE-754 FP32 upcast: `w_f32 = (u16.astype(uint32) << 16).view(float32)`
      2. Row-wise absmax in FP32:            `amax_f32 = max(abs(w_f32), axis=1)`
      3. Unrounded FP32 scale:               `scale_f32 = amax_f32 / float32(127.0)`
      4. Stored FP16 scale (`[N]`, `F16`):   `weight_scale = scale_f32.astype(float16)`
      5. Symmetric INT8 weight (`[N, K]`):   `weight_s8 = clip(rint(w_f32 / scale_f32[:, None]), -127, 127).astype(int8)`
         (round-half-to-even `np.rint` against unrounded `scale_f32`, safe-zero for all-zero rows)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import struct
import sys
import time
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


DEFAULT_PATCH_FILENAME = "qwen4_35b_a3b_attn_w8a8_patch.safetensors"

ATTN_PROJ_PATTERN = re.compile(
    r"^(model\.language_model\.layers\.(\d+)\."
    r"(?:linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj)|self_attn\.(?:q_proj|k_proj|v_proj|o_proj)))"
    r"\.weight$"
)


def read_safetensors_header(path: Path) -> Tuple[int, Dict[str, dict]]:
    """Read the JSON header and byte offset base (`8 + header_len`) of a `.safetensors` file."""
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header in {path}")
        header_len = struct.unpack("<Q", raw_len)[0]
        header_obj = json.loads(fh.read(header_len).decode("utf-8"))
    return 8 + header_len, header_obj


def load_safetensors_slice(fh, data_base: int, info: dict) -> np.ndarray:
    """Seek directly to one tensor's byte span in an open `.safetensors` file and decode to NumPy."""
    start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
    dtype_tag = str(info["dtype"])
    shape = tuple(int(d) for d in info["shape"])
    fh.seek(data_base + start)
    raw = fh.read(end - start)
    if len(raw) != end - start:
        raise ValueError(f"Unexpected EOF reading tensor slice [{start}, {end})")

    if dtype_tag == "BF16":
        u32 = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        return u32.view(np.float32).reshape(shape)
    if dtype_tag == "F16":
        return np.frombuffer(raw, dtype="<f2").reshape(shape).copy()
    if dtype_tag == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    if dtype_tag == "I8":
        return np.frombuffer(raw, dtype=np.int8).reshape(shape).copy()
    raise ValueError(f"Unsupported safetensors dtype '{dtype_tag}'")


def write_safetensors_file(tensors: Dict[str, np.ndarray], out_path: Path) -> None:
    """Write `tensors` (`F16` and `I8` NumPy arrays) to `out_path` in canonical safetensors format."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from safetensors.numpy import save_file  # type: ignore

        save_file(tensors, str(out_path))
        return
    except ImportError:
        pass

    # Fallback spec-compliant safetensors serializer (sorted by dtype byte size descending, then key)
    dtype_map = {
        np.dtype("float16"): "F16",
        np.dtype("<f2"): "F16",
        np.dtype("int8"): "I8",
        np.dtype("|i1"): "I8",
    }
    ordered_keys = sorted(tensors.keys(), key=lambda k: (-tensors[k].dtype.itemsize, k))
    header: Dict[str, dict] = {}
    offset = 0
    prepared: List[Tuple[str, np.ndarray]] = []
    for key in ordered_keys:
        arr = np.ascontiguousarray(tensors[key])
        if arr.dtype.byteorder == ">":
            arr = arr.byteswap().view(arr.dtype.newbyteorder("<"))
        dt_str = dtype_map.get(arr.dtype)
        if dt_str is None:
            raise ValueError(
                f"Unsupported output tensor dtype {arr.dtype} for key {key}"
            )
        nbytes = int(arr.nbytes)
        header[key] = {
            "dtype": dt_str,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
        prepared.append((key, arr))

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for _key, arr in prepared:
            fh.write(memoryview(arr))
    os.replace(tmp_path, out_path)


def quantize_bf16_proj_to_w8a8(w_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize `[N, K]` FP32-upcast BF16 weight matrix to `(weight_s8 [I8], weight_scale [F16])`."""
    if w_f32.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape={w_f32.shape}")
    w32 = np.asarray(w_f32, dtype=np.float32)
    amax_f32 = np.max(np.abs(w32), axis=1)
    scale_f32 = amax_f32 / np.float32(127.0)
    weight_scale = scale_f32.astype(np.float16)
    safe_denom = np.where(scale_f32 > np.float32(0.0), scale_f32, np.float32(1.0))[
        :, None
    ]
    weight_s8 = np.clip(np.rint(w32 / safe_denom), -127.0, 127.0).astype(np.int8)
    return weight_s8, weight_scale


def parse_layer_filter(raw: Optional[str]) -> Optional[Set[int]]:
    if raw is None or raw.strip() == "" or raw.strip().lower() == "all":
        return None
    out: Set[int] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            for idx in range(int(lo_s), int(hi_s) + 1):
                out.add(idx)
        else:
            out.add(int(tok))
    return out


def discover_bf16_weight_map(bf16_dir: Path) -> Dict[str, str]:
    """Load `model.safetensors.index.json` or scan single/multi-shard `.safetensors` headers."""
    idx_file = bf16_dir / "model.safetensors.index.json"
    if idx_file.is_file():
        obj = json.loads(idx_file.read_text(encoding="utf-8"))
        wm = obj.get("weight_map")
        if isinstance(wm, dict) and wm:
            return {str(k): str(v) for k, v in wm.items()}

    single = bf16_dir / "model.safetensors"
    shards = [single] if single.is_file() else sorted(bf16_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(
            f"No model.safetensors.index.json or *.safetensors found under {bf16_dir}"
        )
    wm_out: Dict[str, str] = {}
    for sp in shards:
        _, hdr = read_safetensors_header(sp)
        for key in hdr:
            if key != "__metadata__":
                wm_out[key] = sp.name
    return wm_out


def build_patch_from_bf16(
    bf16_dir: Path,
    patch_out: Path,
    *,
    layer_filter: Optional[Set[int]] = None,
) -> Dict[str, np.ndarray]:
    """Quantize attention projections from `bf16_dir` and write `patch_out`."""
    t0 = time.time()
    bf16_dir = bf16_dir.resolve()
    wm = discover_bf16_weight_map(bf16_dir)

    by_shard: Dict[str, List[Tuple[int, str, str]]] = defaultdict(list)
    selected_count = 0
    for weight_key, shard_rel in wm.items():
        m = ATTN_PROJ_PATTERN.match(weight_key)
        if not m:
            continue
        base_name = m.group(1)
        layer_idx = int(m.group(2))
        if layer_filter is not None and layer_idx not in layer_filter:
            continue
        by_shard[shard_rel].append((layer_idx, base_name, weight_key))
        selected_count += 1

    if selected_count == 0:
        raise RuntimeError(
            f"No matching Qwen4 attention projection weights found in {bf16_dir}"
        )
    if layer_filter is None and selected_count != 130:
        raise RuntimeError(
            f"Expected 130 attention projections across 40 layers (30x3 GDN + 10x4 QSA), found {selected_count}"
        )

    tensors: Dict[str, np.ndarray] = {}
    for shard_rel in sorted(by_shard.keys()):
        shard_path = (bf16_dir / shard_rel).resolve()
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing BF16 shard: {shard_path}")
        data_base, hdr = read_safetensors_header(shard_path)
        items = sorted(by_shard[shard_rel], key=lambda x: hdr[x[2]]["data_offsets"][0])
        with shard_path.open("rb") as fh:
            for _layer_idx, base_name, weight_key in items:
                w_f32 = load_safetensors_slice(fh, data_base, hdr[weight_key])
                w_s8, w_scale = quantize_bf16_proj_to_w8a8(w_f32)
                tensors[f"{base_name}.weight_s8"] = w_s8
                tensors[f"{base_name}.weight_scale"] = w_scale

    write_safetensors_file(tensors, patch_out)
    elapsed = time.time() - t0
    size_mib = patch_out.stat().st_size / (1024.0 * 1024.0)
    print(
        f"[OK] Quantized {selected_count} BF16 attention projections ({len(tensors)} tensors) "
        f"from {len(by_shard)} shard(s) -> {patch_out} ({size_mib:.2f} MiB in {elapsed:.2f}s)"
    )
    return tensors


def verify_against_reference(patch_path: Path, ref_patch_path: Path) -> None:
    """Verify 0-byte-diff bit-exact parity for every key in `patch_path` against `ref_patch_path`."""
    cand_base, cand_hdr = read_safetensors_header(patch_path)
    ref_base, ref_hdr = read_safetensors_header(ref_patch_path)
    cand_keys = sorted(k for k in cand_hdr if k != "__metadata__")
    if not cand_keys:
        raise ValueError(f"No tensors found in {patch_path}")

    s8_byte_diffs = 0
    scale_byte_diffs = 0
    total_s8_bytes = 0
    total_scale_bytes = 0

    with patch_path.open("rb") as fc, ref_patch_path.open("rb") as fr:
        for key in cand_keys:
            if key not in ref_hdr:
                raise KeyError(
                    f"Reference patch {ref_patch_path} is missing key '{key}'"
                )
            c_info = cand_hdr[key]
            r_info = ref_hdr[key]
            if c_info["dtype"] != r_info["dtype"] or c_info["shape"] != r_info["shape"]:
                raise ValueError(
                    f"Metadata mismatch on {key}: got {c_info['dtype']} {c_info['shape']}, "
                    f"expected {r_info['dtype']} {r_info['shape']}"
                )
            cs, ce = int(c_info["data_offsets"][0]), int(c_info["data_offsets"][1])
            rs, re_off = int(r_info["data_offsets"][0]), int(r_info["data_offsets"][1])
            fc.seek(cand_base + cs)
            fr.seek(ref_base + rs)
            c_raw = fc.read(ce - cs)
            r_raw = fr.read(re_off - rs)
            diff_bytes = int(
                np.sum(
                    np.frombuffer(c_raw, dtype=np.uint8)
                    != np.frombuffer(r_raw, dtype=np.uint8)
                )
            )
            if key.endswith(".weight_s8"):
                total_s8_bytes += len(c_raw)
                s8_byte_diffs += diff_bytes
            else:
                total_scale_bytes += len(c_raw)
                scale_byte_diffs += diff_bytes

    if s8_byte_diffs != 0 or scale_byte_diffs != 0:
        raise AssertionError(
            f"[FAIL] Bit-exact check failed vs {ref_patch_path}: "
            f"weight_s8_byte_diffs={s8_byte_diffs}/{total_s8_bytes}, "
            f"weight_scale_byte_diffs={scale_byte_diffs}/{total_scale_bytes}"
        )
    print(
        f"[BIT-EXACT PASS] {len(cand_keys)} tensors verified against {ref_patch_path}: "
        f"weight_s8_byte_diffs=0/{total_s8_bytes:,}, weight_scale_byte_diffs=0/{total_scale_bytes:,}"
    )


def resolve_base_shard(g128_dir: Path, rel_path: str) -> Path:
    cand1 = (g128_dir.parent / rel_path).resolve()
    if cand1.is_file():
        return cand1
    cand2 = (g128_dir / Path(rel_path).name).resolve()
    if cand2.is_file():
        return cand2
    raise FileNotFoundError(f"Cannot resolve base shard '{rel_path}' from {g128_dir}")


def merge_patch_into_g128(g128_dir: Path, patch_path: Path, out_dir: Path) -> None:
    """Zero-copy merge W8A8 attention patch onto pure-W4 `g128_dir` via symlinks and `index.json`."""
    g128_dir = g128_dir.resolve()
    patch_path = patch_path.resolve()
    out_dir = out_dir.resolve()

    idx_path = g128_dir / "index.json"
    if not idx_path.is_file():
        raise FileNotFoundError(f"Missing base g128 index.json: {idx_path}")
    if not patch_path.is_file():
        raise FileNotFoundError(f"Missing W8A8 patch safetensors: {patch_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_prefix = out_dir.name

    _, patch_hdr = read_safetensors_header(patch_path)
    patch_keys = sorted(k for k in patch_hdr if k != "__metadata__")
    s8_keys = [k for k in patch_keys if k.endswith(".weight_s8")]
    scale_keys = [k for k in patch_keys if k.endswith(".weight_scale")]
    if not s8_keys or len(s8_keys) != len(scale_keys):
        raise ValueError(
            f"Invalid patch tensor counts: weight_s8={len(s8_keys)}, weight_scale={len(scale_keys)}"
        )

    patch_bases = {k[: -len(".weight_s8")] for k in s8_keys}
    scale_bases = {k[: -len(".weight_scale")] for k in scale_keys}
    if patch_bases != scale_bases:
        raise ValueError(
            "Mismatched .weight_s8 and .weight_scale projection bases in patch"
        )

    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    old_wm: Dict[str, str] = idx["weight_map"]

    shard_link_map: Dict[str, str] = {}
    used_names: Set[str] = {patch_path.name}
    new_wm: Dict[str, str] = {}

    for key, rel in old_wm.items():
        if key.endswith(".weight_s4") and key[: -len(".weight_s4")] in patch_bases:
            continue
        if (
            key.endswith(".weight_scale")
            and key[: -len(".weight_scale")] in patch_bases
        ):
            continue
        if rel not in shard_link_map:
            src_file = resolve_base_shard(g128_dir, rel)
            link_name = src_file.name
            if link_name in used_names:
                link_name = f"base_{src_file.parent.name}_{src_file.name}"
            used_names.add(link_name)
            dst_link = out_dir / link_name
            if dst_link.is_symlink() or dst_link.exists():
                if dst_link.resolve() == src_file and not dst_link.is_symlink():
                    pass
                else:
                    dst_link.unlink()
                    os.symlink(src_file, dst_link)
            else:
                os.symlink(src_file, dst_link)
            shard_link_map[rel] = f"{out_prefix}/{link_name}"
        new_wm[key] = shard_link_map[rel]

    patch_link = out_dir / patch_path.name
    if (
        patch_link.exists()
        and not patch_link.is_symlink()
        and patch_link.resolve() == patch_path
    ):
        pass  # Mode A wrote the patch file directly into out_dir
    else:
        if patch_link.is_symlink() or patch_link.exists():
            patch_link.unlink()
        os.symlink(patch_path, patch_link)
    patch_rel = f"{out_prefix}/{patch_path.name}"
    for key in patch_keys:
        new_wm[key] = patch_rel

    idx["weight_map"] = new_wm
    idx["attn_quant"] = "per_channel_sym_w8a8"
    idx["attn_w8_projections"] = len(s8_keys)

    for cfg_cand in (
        g128_dir / "config.json",
        g128_dir.parent / "source" / "config.json",
        g128_dir.parent / "config.json",
    ):
        if cfg_cand.is_file():
            cfg_link = out_dir / "config.json"
            target_cfg = cfg_cand.resolve()
            if cfg_link.resolve() != target_cfg if cfg_link.exists() else True:
                if cfg_link.is_symlink() or cfg_link.exists():
                    cfg_link.unlink()
                os.symlink(target_cfg, cfg_link)
            break

    out_idx = out_dir / "index.json"
    out_idx.write_text(json.dumps(idx, indent=2) + "\n", encoding="utf-8")
    print(
        f"[OK] Merged {len(s8_keys)} W8A8 attention projections ({len(patch_keys)} tensors) "
        f"+ {len(shard_link_map)} symlinked base shards -> {out_dir}"
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Quantize Qwen4-35B-A3B BF16 attention projections to W8A8 and/or merge onto W4 g128.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--bf16-dir",
        type=Path,
        default=None,
        help="Mode A: Path to official BF16 Qwen4-35B-A3B checkpoint directory (contains model.safetensors.index.json).",
    )
    ap.add_argument(
        "--patch",
        type=Path,
        default=None,
        help="Mode B: Path to pre-built qwen4_35b_a3b_attn_w8a8_patch.safetensors (skips BF16 quantization).",
    )
    ap.add_argument(
        "--patch-out",
        type=Path,
        default=None,
        help="Optional output path for generated W8A8 patch safetensors in Mode A (defaults to <out-dir>/qwen4_35b_a3b_attn_w8a8_patch.safetensors).",
    )
    ap.add_argument(
        "--g128-dir",
        type=Path,
        default=None,
        help="Path to base pure-W4 AutoRound g128 directory (contains index.json).",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output merged g128 directory to create with symlinked base shards + W8A8 attention patch.",
    )
    ap.add_argument(
        "--layers",
        default="all",
        help="Layer subset to quantize in Mode A (default: 'all' for all 40 layers / 130 projections; e.g. '0,3' for quick check).",
    )
    ap.add_argument(
        "--verify-against",
        type=Path,
        default=None,
        help="Optional reference patch .safetensors to verify 0-byte-diff bit-exactness.",
    )
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.bf16_dir is not None and args.patch is not None:
        print(
            "[ERROR] Specify either --bf16-dir (Mode A) or --patch (Mode B), not both.",
            file=sys.stderr,
        )
        return 2
    if args.bf16_dir is None and args.patch is None:
        print(
            "[ERROR] Must specify --bf16-dir (Mode A) or --patch (Mode B).",
            file=sys.stderr,
        )
        return 2
    if (args.g128_dir is None) != (args.out_dir is None):
        print(
            "[ERROR] --g128-dir and --out-dir must be provided together when merging.",
            file=sys.stderr,
        )
        return 2
    if args.patch is not None and args.out_dir is None and args.verify_against is None:
        print(
            "[ERROR] Mode B (--patch) requires --g128-dir and --out-dir.",
            file=sys.stderr,
        )
        return 2

    if args.bf16_dir is not None:
        layer_filter = parse_layer_filter(args.layers)
        if args.patch_out is not None:
            patch_target = args.patch_out.resolve()
        elif args.out_dir is not None:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            patch_target = (args.out_dir / DEFAULT_PATCH_FILENAME).resolve()
        else:
            print(
                "[ERROR] Mode A without --out-dir requires --patch-out.",
                file=sys.stderr,
            )
            return 2
        build_patch_from_bf16(args.bf16_dir, patch_target, layer_filter=layer_filter)
    else:
        assert args.patch is not None
        patch_target = args.patch.resolve()

    if args.verify_against is not None:
        verify_against_reference(patch_target, args.verify_against.resolve())

    if args.g128_dir is not None and args.out_dir is not None:
        merge_patch_into_g128(args.g128_dir, patch_target, args.out_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
