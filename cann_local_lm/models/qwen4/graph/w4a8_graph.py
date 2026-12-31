# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Qwen4 grouped W4A8, per-channel W8A8 and FP16 dense weights and checkpoint adapters."""

from dataclasses import dataclass
import json
from pathlib import Path
import struct

import numpy as np
from compiler.x90_graph import SCALE_MASK, pack_fractal_z

GROUP = 128


@dataclass(frozen=True)
class TensorSpan:
    file: Path
    offset: int
    size: int
    dtype: str
    shape: tuple[int, ...]

    def read(self):
        with self.file.open("rb") as source:
            source.seek(self.offset)
            value = source.read(self.size)
        if len(value) != self.size:
            raise ValueError(f"Truncated tensor in {self.file}")
        return value


def _read_header(path: Path, label: str) -> tuple[int, int, dict]:
    with path.open("rb") as source:
        prefix = source.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Truncated safetensors header in {label}")
        (length,) = struct.unpack("<Q", prefix)
        size = path.stat().st_size
        if not 0 < length <= min(size - 8, 100_000_000):
            raise ValueError(f"Invalid safetensors header length in {label}")
        header = json.loads(source.read(length))
    return length + 8, size, header


class DenseWeight:
    is_fp16 = False
    is_prepacked = True

    @classmethod
    def from_prepacked(cls, weight_s4, weight_scale, pack, name="prepacked_w4"):
        """Build W4A8 DenseWeight directly from prepare.py calibrated weight_s4 + FP16 scale."""
        obj = cls.__new__(cls)
        obj.is_fp16 = False
        obj.is_prepacked = True
        u8 = np.ascontiguousarray(weight_s4, dtype=np.uint8)
        if u8.ndim != 2:
            raise ValueError(
                f"Expected 2D weight_s4 [N, K//2] for {name}, got {u8.shape}"
            )
        obj.n, k2 = u8.shape
        obj.k = k2 * 2
        obj.packed = pack(u8.tobytes(), obj.n, obj.k)
        sc_f32 = np.ascontiguousarray(weight_scale, dtype="<f4")
        if sc_f32.shape != (obj.n, obj.k // GROUP):
            raise ValueError(
                f"Expected scale shape {(obj.n, obj.k // GROUP)} for {name}, got {sc_f32.shape}"
            )
        # Exact IEEE-754 top-19-bit mask (lossless identity on FP16 scales) zero-extended to uint64 [K//G, N]
        bits = (sc_f32.view(np.uint32) & SCALE_MASK).astype("<u8")
        obj.scales = np.ascontiguousarray(bits.T, dtype="<u8").tobytes()
        return obj


def pack_fractal_z_int8(u8_nk_bytes_or_arr, n, k):
    """Pack signed weight bytes in K-major FRACTAL_Z blocks, chunked by 2048 columns when N > 2048."""
    if isinstance(u8_nk_bytes_or_arr, (bytes, bytearray, memoryview)):
        arr = np.frombuffer(u8_nk_bytes_or_arr, dtype=np.int8)
    else:
        arr = np.asarray(u8_nk_bytes_or_arr)
    if (
        n <= 0
        or k <= 0
        or n % 16
        or k % 32
        or arr.size != n * k
        or arr.dtype not in (np.int8, np.uint8)
    ):
        raise ValueError(f"Invalid INT8 matrix for the FRACTAL_Z layout: {n}x{k}")
    if n > 2048 and n % 2048 == 0:
        blocks = arr.reshape(n // 2048, 128, 16, k // 32, 32)
        return np.ascontiguousarray(blocks.transpose(0, 3, 1, 2, 4)).tobytes()
    blocks = arr.reshape(n // 16, 16, k // 32, 32)
    return np.ascontiguousarray(blocks.transpose(2, 0, 1, 3)).tobytes()


class W8a8DenseWeight:
    is_fp16 = False
    is_w8a8 = True
    is_prepacked = True

    @classmethod
    def from_prepacked(cls, weight_s8, weight_scale, name="prepacked_w8"):
        matrix = np.asarray(weight_s8)
        if matrix.ndim != 2 or matrix.dtype != np.int8:
            raise ValueError(
                f"Expected INT8 weight_s8 [N, K] for {name}, got {matrix.dtype} {matrix.shape}"
            )
        obj = cls()
        obj.n, obj.k = matrix.shape
        sc_f32 = np.ascontiguousarray(weight_scale, dtype="<f4")
        if sc_f32.shape != (obj.n,):
            raise ValueError(
                f"Expected scale shape {(obj.n,)} for {name}, got {sc_f32.shape}"
            )
        obj.packed = pack_fractal_z_int8(matrix, obj.n, obj.k)
        obj.scales = (sc_f32.view(np.uint32) & SCALE_MASK).astype("<u8").tobytes()
        return obj


class G128Checkpoint:
    """Self-contained loader for prepare.py's g128/index.json + source/config.json (zero RTN fallback)."""

    def __init__(self, g128_dir):
        self.g128_dir = Path(g128_dir)
        self.root_dir = self.g128_dir.parent
        idx = json.loads((self.g128_dir / "index.json").read_text(encoding="utf-8"))
        self.manifest = idx
        self.weight_map = idx["weight_map"]
        cfg_candidates = [
            self.g128_dir / "config.json",
            self.root_dir / "source" / "config.json",
            self.root_dir / "config.json",
        ]
        cfg_path = next((p for p in cfg_candidates if p.is_file()), None)
        if cfg_path is None:
            raise FileNotFoundError(f"Missing config.json beside {self.g128_dir}")
        self.config = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.weights = self.weight_map
        self._handles = {}
        self._headers = {}

    def _open(self, rel_path):
        if rel_path not in self._handles:
            from safetensors import safe_open

            self._handles[rel_path] = safe_open(
                str(self.root_dir / rel_path), framework="pt"
            )
        return self._handles[rel_path]

    def tensor(self, name):
        rel = self.weight_map[name]
        path = self.root_dir / rel
        if rel not in self._headers:
            self._headers[rel] = _read_header(path, rel)
        payload, size, header = self._headers[rel]
        entry = header[name]
        start, end = entry["data_offsets"]
        if not 0 <= start < end <= size - payload:
            raise ValueError(f"Invalid safetensors span for {name}")
        return TensorSpan(
            path, payload + start, end - start, entry["dtype"], tuple(entry["shape"])
        )

    def has_prepacked(self, weight_name):
        base = weight_name[:-7] if weight_name.endswith(".weight") else weight_name
        return (base + ".weight_s4") in self.weight_map and (
            base + ".weight_scale"
        ) in self.weight_map

    def read_prepacked(self, weight_name):
        base = weight_name[:-7] if weight_name.endswith(".weight") else weight_name
        s4_key = base + ".weight_s4"
        sc_key = base + ".weight_scale"
        s4 = self._open(self.weight_map[s4_key]).get_tensor(s4_key).numpy()
        sc = self._open(self.weight_map[sc_key]).get_tensor(sc_key).float().numpy()
        return s4, sc

    def has_prepacked_w8(self, weight_name):
        base = weight_name.removesuffix(".weight")
        return (
            base + ".weight_s8" in self.weight_map
            and base + ".weight_scale" in self.weight_map
        )

    def read_prepacked_w8(self, weight_name):
        base = weight_name.removesuffix(".weight")
        s8_key = base + ".weight_s8"
        sc_key = base + ".weight_scale"
        s8 = self._open(self.weight_map[s8_key]).get_tensor(s8_key).numpy()
        sc = self._open(self.weight_map[sc_key]).get_tensor(sc_key).numpy()
        return s8, sc


_HF_W8A8_ATTN_SUFFIXES = (
    ".linear_attn.in_proj_qkv.weight",
    ".linear_attn.in_proj_z.weight",
    ".linear_attn.out_proj.weight",
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
)


def _decode_span_f32(span):
    raw = span.read()
    if span.dtype == "BF16":
        u32 = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        return u32.view(np.float32).reshape(span.shape)
    if span.dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(span.shape)
    if span.dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(span.shape).copy()
    raise ValueError(
        f"Unsupported safetensors dtype {span.dtype!r} for W8A8 quantization"
    )


class HfCheckpoint:
    """Direct loader for official HuggingFace safetensors checkpoints (model.safetensors.index.json + config.json)."""

    def __init__(self, hf_dir):
        self.hf_dir = Path(hf_dir).resolve()
        cfg_path = self.hf_dir / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing config.json in {self.hf_dir}")
        self.config = json.loads(cfg_path.read_text(encoding="utf-8"))
        idx_path = self.hf_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            self.weight_map = {str(k): str(v) for k, v in idx["weight_map"].items()}
        else:
            single = self.hf_dir / "model.safetensors"
            shards = (
                [single]
                if single.is_file()
                else sorted(self.hf_dir.glob("*.safetensors"))
            )
            if not shards:
                raise FileNotFoundError(
                    f"Missing model.safetensors.index.json or *.safetensors in {self.hf_dir}"
                )
            self.weight_map = {}
            for sp in shards:
                _, _, hdr = _read_header(sp, sp.name)
                for key in hdr:
                    if key != "__metadata__":
                        self.weight_map[key] = sp.name
        self.weights = self.weight_map
        self._headers = {}
        self._w8_cache = {}

    def tensor(self, name):
        rel = self.weight_map[name]
        path = self.hf_dir / rel
        if rel not in self._headers:
            self._headers[rel] = _read_header(path, rel)
        payload, size, header = self._headers[rel]
        entry = header[name]
        start, end = entry["data_offsets"]
        if not 0 <= start < end <= size - payload:
            raise ValueError(f"Invalid safetensors span for {name} in {path}")
        return TensorSpan(
            path, payload + start, end - start, entry["dtype"], tuple(entry["shape"])
        )

    def has_prepacked(self, _weight_name):
        return False

    def has_prepacked_w8(self, weight_name):
        return weight_name in self.weight_map and weight_name.endswith(
            _HF_W8A8_ATTN_SUFFIXES
        )

    def read_prepacked_w8(self, weight_name):
        cached = self._w8_cache.get(weight_name)
        if cached is not None:
            return cached
        w_f32 = _decode_span_f32(self.tensor(weight_name))
        if w_f32.ndim != 2:
            raise ValueError(
                f"Expected 2D weight for W8A8 {weight_name}, got {w_f32.shape}"
            )
        amax = np.max(np.abs(w_f32), axis=1)
        scale_f32 = amax / np.float32(127.0)
        weight_scale = scale_f32.astype(np.float16)
        safe_denom = np.where(scale_f32 > np.float32(0.0), scale_f32, np.float32(1.0))[
            :, None
        ]
        weight_s8 = np.clip(np.rint(w_f32 / safe_denom), -127.0, 127.0).astype(np.int8)
        result = (np.ascontiguousarray(weight_s8), np.ascontiguousarray(weight_scale))
        self._w8_cache[weight_name] = result
        return result


_QSA_W8A8_SUFFIXES = (
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
)


class QsaW8a8OverlayCheckpoint:
    """Wrap a G128Checkpoint so QSA self_attn uses per-channel W8A8 while GDN linear_attn stays AutoRound W4A8_G128."""

    def __init__(self, base_ckpt, w8_ckpt=None):
        self._base = base_ckpt
        self._w8 = w8_ckpt
        self.config = base_ckpt.config
        self.weights = base_ckpt.weights
        self.weight_map = base_ckpt.weight_map
        self._w8_cache = {}

    def __getattr__(self, name):
        return getattr(self._base, name)

    def tensor(self, name):
        return self._base.tensor(name)

    def has_prepacked(self, weight_name):
        if weight_name.endswith(_QSA_W8A8_SUFFIXES):
            return False
        return self._base.has_prepacked(weight_name)

    def read_prepacked(self, weight_name):
        return self._base.read_prepacked(weight_name)

    def has_prepacked_w8(self, weight_name):
        if weight_name.endswith(_QSA_W8A8_SUFFIXES):
            if self._w8 is not None and self._w8.has_prepacked_w8(weight_name):
                return True
            return weight_name in self.weight_map
        return self._base.has_prepacked_w8(weight_name)

    def read_prepacked_w8(self, weight_name):
        if weight_name.endswith(_QSA_W8A8_SUFFIXES):
            if self._w8 is not None and self._w8.has_prepacked_w8(weight_name):
                return self._w8.read_prepacked_w8(weight_name)
            cached = self._w8_cache.get(weight_name)
            if cached is not None:
                return cached
            w_f32 = _decode_span_f32(self._base.tensor(weight_name))
            amax = np.max(np.abs(w_f32), axis=1)
            scale_f32 = amax / np.float32(127.0)
            weight_scale = scale_f32.astype(np.float16)
            safe_denom = np.where(
                scale_f32 > np.float32(0.0), scale_f32, np.float32(1.0)
            )[:, None]
            weight_s8 = np.clip(np.rint(w_f32 / safe_denom), -127.0, 127.0).astype(
                np.int8
            )
            result = (
                np.ascontiguousarray(weight_s8),
                np.ascontiguousarray(weight_scale),
            )
            self._w8_cache[weight_name] = result
            return result
        return self._base.read_prepacked_w8(weight_name)


def open_checkpoint(checkpoint_dir):
    """Open either a prepare.py g128 directory (index.json) or an official HuggingFace checkpoint directory."""
    path = Path(checkpoint_dir)
    if (path / "index.json").is_file():
        return G128Checkpoint(path)
    return HfCheckpoint(path)


def make_w4_weight(checkpoint, full_name, _fallback_tensor_fn, _quantize, pack):
    """Load the calibrated projection format declared by the checkpoint."""
    if hasattr(checkpoint, "has_prepacked_w8") and checkpoint.has_prepacked_w8(
        full_name
    ):
        s8, sc = checkpoint.read_prepacked_w8(full_name)
        return W8a8DenseWeight.from_prepacked(s8, sc, name=full_name)
    if not (
        hasattr(checkpoint, "has_prepacked") and checkpoint.has_prepacked(full_name)
    ):
        raise ValueError(
            f"Missing calibrated AutoRound W4A8 weight_s4/weight_scale for {full_name}"
        )
    s4, sc = checkpoint.read_prepacked(full_name)
    return DenseWeight.from_prepacked(s4, sc, pack, name=full_name)


class Fp16DenseWeight:
    """Native FP16 weight [N, K] dispatched through standard GE MatMul (transpose_x2=True)."""

    is_fp16 = True

    def __init__(self, tensor, name="fp16_dense"):
        arr = tensor.numpy() if hasattr(tensor, "numpy") else np.asarray(tensor)
        arr = np.ascontiguousarray(arr, dtype="<f2")
        self.n, self.k = arr.shape
        self.name = name
        self.packed = arr.tobytes()


def load_packers(_stock_source):
    return None, pack_fractal_z


def quantize_rows(graph, role, value, width):
    rows = graph.rows
    return graph.add_typed(
        role + "_quant",
        "DynamicQuant",
        {"x": value},
        {"y": ("DT_INT8", (rows, width)), "scale": ("DT_FLOAT", (rows,))},
    )


def projection_constants(graph, role, weight):
    prefix = graph.scope + "_" + role
    packed, bias, group_scales = (
        prefix + "_weight",
        prefix + "_bias",
        prefix + "_group_scales",
    )
    w8 = getattr(weight, "is_w8a8", False)
    packed_shape = (weight.n, weight.k if w8 else weight.k // 2)
    scale_shape = (weight.n,) if w8 else (weight.k // GROUP, weight.n)
    graph.input(packed, packed_shape, weight.packed, "DT_INT8")
    graph.input(bias, (weight.n,), bytes(weight.n * 2))
    graph.input(group_scales, scale_shape, weight.scales, "DT_UINT64")
    return packed, bias, group_scales


def operands(graph, role, value, weight, quantized=None):
    codes, token_scale = (
        quantize_rows(graph, role, value, weight.k) if quantized is None else quantized
    )
    packed, bias, group_scales = projection_constants(graph, role, weight)
    return {
        "x1": codes,
        "packed_x2": packed,
        "bias": bias,
        "x1_scale": token_scale,
        "x2_scale": group_scales,
    }


FP16_MATMUL_MAX_N = 32768
FP16_GEMV_MAX_ROWS = 16


def _pack_fp16_prefill_nz64_from_nk(packed_nk_bytes, n, k):
    w_kn = np.ascontiguousarray(
        np.frombuffer(packed_nk_bytes, dtype="<f2").reshape(n, k).T
    )
    parts = []
    n0 = 0
    while n0 < n:
        n_rem = n - n0
        n_step = n_rem if 256 < n_rem <= 320 else min(256, n_rem)
        for k0 in range(0, k, 64):
            blk = w_kn[k0 : k0 + 64, n0 : n0 + n_step]
            parts.append(
                np.ascontiguousarray(
                    blk.reshape(4, 16, n_step // 16, 16).transpose(2, 0, 1, 3)
                ).tobytes()
            )
        n0 += n_step
    return b"".join(parts)


def append_dense_fp16(graph, role, value, weight, *, last_live=None):
    draft_out = (
        graph.scope == "draft_step"
        and role == "project_out"
        and (graph.rows, weight.k, weight.n) == (1, 4096, 2048)
    )
    narrow = (
        1 <= graph.rows <= FP16_GEMV_MAX_ROWS
        and 64 <= weight.k <= 2048
        and weight.k % 64 == 0
        and weight.n >= 16
        and weight.n % 16 == 0
    )
    if (
        graph.scope.startswith("draft_prefill")
        and 64 <= graph.rows <= 8192
        and graph.rows % 64 == 0
        and weight.k == 2048
        and weight.n in (512, 768, 2048)
    ):
        # Use dynamic last_live_row when provided (caller or graph) so padded rows are skipped;
        # fall back to constant graph.rows - 1 only for legacy callers without last_live.
        prefix = graph.scope + "_" + role
        matrix = prefix + "_fp16_weight"
        graph.input(matrix, (weight.n, weight.k), weight.packed, "DT_FLOAT16")
        live_row = (
            last_live
            if last_live is not None
            else getattr(graph, "wide_upmix_last_live", None)
        )
        if live_row is None:
            live_row = prefix + "_last_row"
            graph.input(live_row, (1,), struct.pack("<i", graph.rows - 1), "DT_INT32")
        (result,) = graph.add(
            role,
            "Fp16MatmulNzPrefillLocalLM",
            {"x1": value, "x2": matrix, "last_live_row": live_row},
            {"y": weight.n},
            {"weight_layout": {"i": "3"}},
        )
        return result
    if (
        graph.scope.startswith(("draft_step", "draft_refresh", "draft_s3"))
        and graph.rows <= 16
        and weight.k in (2048, 4096)
        and weight.n >= 512
        and (weight.n % 512 == 0)
    ):
        k_tiles = weight.k // 128
        w_nd = np.ascontiguousarray(
            np.frombuffer(weight.packed, dtype=np.float16).reshape(weight.n, weight.k).T
        )
        w_nz = np.ascontiguousarray(
            w_nd.reshape(k_tiles, 128, weight.n // 512, 32, 16).transpose(2, 0, 3, 1, 4)
        ).reshape(weight.k, weight.n)
        weight_name = graph.scope + "_" + role + "_fp16_nz"
        graph.input(weight_name, (weight.k, weight.n), w_nz.tobytes(), "DT_FLOAT16")
        (result,) = graph.add_typed(
            role,
            "LmHeadFp16LocalLM",
            {"x": value, "weight": weight_name},
            {"y": ("DT_FLOAT16", (graph.rows, weight.n))},
        )
        return result
    if (
        narrow
        and not graph.scope.startswith("draft_")
        and not role.startswith("ple_")
        and weight.n <= 4096
    ):
        weight_name = graph.scope + "_" + role + "_fp16_nz64"
        packed_nz64 = _pack_fp16_prefill_nz64_from_nk(weight.packed, weight.n, weight.k)
        graph.input(weight_name, (weight.k, weight.n), packed_nz64, "DT_FLOAT16")
        (result,) = graph.add(
            role,
            "GemvFp16LocalLM",
            {"x": value, "w": weight_name},
            {"y": weight.n},
            {"weight_layout": {"i": "1"}},
        )
        return result
    if narrow or draft_out:
        weight_name = graph.scope + "_" + role + "_fp16_weight"
        graph.input(weight_name, (weight.n, weight.k), weight.packed, "DT_FLOAT16")
        (result,) = graph.add(
            role,
            "GemvFp16LocalLM",
            {"x": value, "w": weight_name},
            {"y": weight.n},
        )
        return result

    if (
        graph.rows > FP16_GEMV_MAX_ROWS
        and last_live is not None
        and 64 <= weight.k <= 8192
        and weight.k % 64 == 0
        and 16 <= weight.n <= 4096
        and weight.n % 16 == 0
    ):
        weight_name = graph.scope + "_" + role + "_fp16_nz64"
        packed_nz64 = _pack_fp16_prefill_nz64_from_nk(weight.packed, weight.n, weight.k)
        graph.input(weight_name, (weight.k, weight.n), packed_nz64, "DT_FLOAT16")
        (result,) = graph.add(
            role,
            "MatmulFp16LiveLocalLM",
            {"x": value, "w": weight_name, "last_live_row": last_live},
            {"y": weight.n},
        )
        return result

    if weight.n > FP16_MATMUL_MAX_N:
        raise ValueError(
            f"Unsupported large FP16 MatMul N={weight.n} > {FP16_MATMUL_MAX_N}"
        )
    weight_name = graph.scope + "_" + role + "_fp16_weight"
    graph.input(weight_name, (weight.n, weight.k), weight.packed, "DT_FLOAT16")
    (result,) = graph.add(
        role,
        "MatMulV3",
        {"x1": value, "x2": weight_name},
        {"y": weight.n},
        {"transpose_x1": {"b": False}, "transpose_x2": {"b": True}},
    )
    return result


def append_dense(graph, role, value, weight, quantized=None, *, last_live=None):
    if getattr(weight, "is_fp16", False):
        return append_dense_fp16(graph, role, value, weight, last_live=last_live)
    ports = operands(graph, role, value, weight, quantized)
    w8 = getattr(weight, "is_w8a8", False)
    attrs = None
    if graph.rows <= 4:
        kind = "GemvW8a8LocalLM" if w8 else "GemvW4a8LocalLM"
    else:
        if last_live is None:
            precision = "W8A8" if w8 else "W4A8"
            raise ValueError(f"Wide {precision} dense projection requires last_live")
        ports = {"x": ports.pop("x1"), **ports, "last_live_row": last_live}
        kind = "MatmulW8a8LiveLocalLM" if w8 else "MatmulW4a8LiveLocalLM"
        attrs = {"cache_input": {"i": "1" if weight.k <= 2048 else "0"}}
    (result,) = graph.add(role, kind, ports, {"y": weight.n}, attrs)
    return result
