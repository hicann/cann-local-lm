# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Checkpoint adapter loading non-MoE weights from ISTA-DASLab Qwen4 GGUF with BF16 fallback."""

from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np
import torch
from w4a8_graph import TensorSpan

_GDN_PERM = np.array(
    [
        0,
        2,
        4,
        6,
        8,
        10,
        12,
        14,
        16,
        18,
        20,
        22,
        24,
        26,
        28,
        30,
        1,
        3,
        5,
        7,
        9,
        11,
        13,
        15,
        17,
        19,
        21,
        23,
        25,
        27,
        29,
        31,
    ],
    dtype=np.int64,
)
_GDN_INV_PERM = np.argsort(_GDN_PERM)

_W8A8_SUFFIXES = (
    ".linear_attn.in_proj_qkv.weight",
    ".linear_attn.in_proj_z.weight",
    ".linear_attn.out_proj.weight",
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
)


@dataclass(frozen=True)
class MemoryTensorSpan:
    """In-memory tensor span matching TensorSpan interface (.dtype, .shape, .read())."""

    data: bytes
    dtype: str
    shape: tuple[int, ...]

    def read(self) -> bytes:
        return self.data


def dequant_gguf_q8_0(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
    d = arr[:, :2].copy().view("<f2").astype(np.float32)
    q = arr[:, 2:].view(np.int8).astype(np.float32)
    return (q * d).reshape(shape)


def dequant_gguf_q6_k(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Vectorized GGML Q6_K dequantization (256 elems / 210 bytes per block)."""
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 210)
    nb = arr.shape[0]
    ql = arr[:, :128]
    qh = arr[:, 128:192]
    sc = arr[:, 192:208].view(np.int8).astype(np.float32)
    d = arr[:, 208:210].copy().view("<f2").astype(np.float32)
    out = np.empty((nb, 256), dtype=np.float32)
    for half_i in range(2):
        ql_h = ql[:, half_i * 64 : (half_i + 1) * 64]
        qh_h = qh[:, half_i * 32 : (half_i + 1) * 32]
        sc_h = sc[:, half_i * 8 : (half_i + 1) * 8]
        q1 = ((ql_h[:, 0:32] & 0x0F) | (((qh_h >> 0) & 3) << 4)).astype(np.int32) - 32
        q2 = ((ql_h[:, 32:64] & 0x0F) | (((qh_h >> 2) & 3) << 4)).astype(np.int32) - 32
        q3 = ((ql_h[:, 0:32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.int32) - 32
        q4 = ((ql_h[:, 32:64] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.int32) - 32
        base = half_i * 128
        for l_idx, q_part in enumerate((q1, q2, q3, q4)):
            s0 = sc_h[:, l_idx * 2 : l_idx * 2 + 1]
            s1 = sc_h[:, l_idx * 2 + 1 : l_idx * 2 + 2]
            out[:, base + l_idx * 32 : base + l_idx * 32 + 16] = d * s0 * q_part[:, :16]
            out[:, base + l_idx * 32 + 16 : base + l_idx * 32 + 32] = (
                d * s1 * q_part[:, 16:]
            )
    return out.reshape(shape)


def _quantize_per_channel_s8(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    amax = np.max(np.abs(w_f32), axis=1)
    scale = np.where(amax > 0.0, amax / 127.0, 1.0).astype("<f2").astype(np.float32)
    q = np.clip(np.rint(w_f32 / scale[:, None]), -127, 127).astype(np.int8)
    return np.ascontiguousarray(q), np.ascontiguousarray(scale, dtype="<f4")


class IstaGgufCheckpoint:
    """Serve all 40L non-MoE tensors from ISTA-DASLab GGUF, delegating missing tensors (e.g. MTP3) to fallback."""

    def __init__(self, fallback, non_moe_dir: Path):
        self._fallback = fallback
        self.config = fallback.config
        self.non_moe_dir = Path(non_moe_dir).resolve()
        manifest = json.loads(
            (self.non_moe_dir / "manifest.json").read_text(encoding="utf-8")
        )
        self._meta = {t["name"]: t for t in manifest["tensors"]}
        self._cache: dict[str, np.ndarray] = {}
        self.weights = getattr(fallback, "weights", {})

    def _read_gguf_f32(self, gguf_name: str, shape: tuple[int, ...]) -> np.ndarray:
        meta = self._meta[gguf_name]
        raw = (self.non_moe_dir / f"{gguf_name}.bin").read_bytes()
        tname = meta["type_name"]
        if tname == "F32":
            return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
        if tname == "F16":
            return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
        if tname == "BF16":
            return (
                torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
                .float()
                .numpy()
                .reshape(shape)
            )
        if tname == "Q8_0":
            return dequant_gguf_q8_0(raw, shape)
        if tname == "Q6_K":
            return dequant_gguf_q6_k(raw, shape)
        raise ValueError(f"Unsupported ISTA GGUF tensor type {tname} for {gguf_name}")

    def _resolve_f32(self, hf_name: str) -> np.ndarray | None:
        if hf_name == "lm_head.weight":
            if "output.weight" in self._meta:
                vocab = int(self.config["text_config"]["vocab_size"])
                return self._read_gguf_f32("output.weight", (vocab, 2048))
            return None
        if hf_name == "model.language_model.embed_tokens.weight":
            if "token_embd.weight" in self._meta:
                vocab = int(self.config["text_config"]["vocab_size"])
                return self._read_gguf_f32("token_embd.weight", (vocab, 2048))
            return None
        if hf_name.startswith("model.language_model.hyper_connection_mixer."):
            sub = hf_name.removeprefix("model.language_model.hyper_connection_mixer.")
            gmap = {
                "hc_norm.weight": ("output_hc_norm.weight", (8192,)),
                "input_mix_weight_down.weight": ("output_hc_down.weight", (256, 8192)),
                "input_mix_weight_up.weight": ("output_hc_up.weight", (8192, 256)),
            }
            if sub in gmap and gmap[sub][0] in self._meta:
                arr = self._read_gguf_f32(*gmap[sub])
                return (arr - 1.0) if sub == "hc_norm.weight" else arr
            return None

        m = re.match(r"^model\.language_model\.layers\.(\d+)\.(.+)$", hf_name)
        if m is None:
            return None
        layer = int(m.group(1))
        rest = m.group(2)
        p = f"blk.{layer}."

        # Hyper-connections (attn & mlp)
        for hf_hc, gg_hc in (
            ("attn_hyper_connection.", "hc_attn_"),
            ("mlp_hyper_connection.", "hc_ffn_"),
        ):
            if rest.startswith(hf_hc):
                sub = rest.removeprefix(hf_hc)
                if (
                    sub == "hc_norm.weight"
                    and (p + gg_hc + "norm.weight") in self._meta
                ):
                    return self._read_gguf_f32(p + gg_hc + "norm.weight", (8192,)) - 1.0
                if (
                    sub == "input_mix_weight_up.weight"
                    and (p + gg_hc + "up.weight") in self._meta
                ):
                    return self._read_gguf_f32(p + gg_hc + "up.weight", (8192, 256))
                if sub in (
                    "input_mix_weight_down.weight",
                    "block_inject_weight.weight",
                ):
                    gname = p + gg_hc + "down_inject.weight"
                    if gname in self._meta:
                        di = self._read_gguf_f32(gname, (260, 8192))
                        return (
                            di[:256].copy()
                            if sub == "input_mix_weight_down.weight"
                            else di[256:].copy()
                        )
                return None

        # MoE router + shared expert
        if rest == "mlp.gate.weight" and (p + "ffn_gate_inp.weight") in self._meta:
            return self._read_gguf_f32(p + "ffn_gate_inp.weight", (256, 2048))
        if (
            rest == "mlp.shared_expert_gate.weight"
            and (p + "ffn_gate_inp_shexp.weight") in self._meta
        ):
            return self._read_gguf_f32(p + "ffn_gate_inp_shexp.weight", (1, 2048))
        for hf_s, gg_s, sh in (
            (
                "mlp.shared_expert.gate_proj.weight",
                "ffn_gate_shexp.weight",
                (512, 2048),
            ),
            ("mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight", (512, 2048)),
            (
                "mlp.shared_expert.down_proj.weight",
                "ffn_down_shexp.weight",
                (2048, 512),
            ),
        ):
            if rest == hf_s and (p + gg_s) in self._meta:
                return self._read_gguf_f32(p + gg_s, sh)

        # GDN linear attention (with exact llama.cpp even/odd head un-permutation)
        if rest.startswith("linear_attn."):
            sub = rest.removeprefix("linear_attn.")
            if (
                sub in ("in_proj_qkv.weight", "in_proj_z.weight")
                and (p + "attn_qkv_gate.weight") in self._meta
            ):
                qkvz = self._read_gguf_f32(p + "attn_qkv_gate.weight", (12288, 2048))
                if sub == "in_proj_qkv.weight":
                    out = qkvz[:8192].copy()
                    out[4096:] = (
                        qkvz[4096:8192]
                        .reshape(32, 128, 2048)[_GDN_INV_PERM]
                        .reshape(4096, 2048)
                    )
                    return out
                return (
                    qkvz[8192:]
                    .reshape(32, 128, 2048)[_GDN_INV_PERM]
                    .reshape(4096, 2048)
                    .copy()
                )
            if sub == "out_proj.weight" and (p + "ssm_out.weight") in self._meta:
                w = self._read_gguf_f32(p + "ssm_out.weight", (2048, 4096))
                return (
                    w.reshape(2048, 32, 128)[:, _GDN_INV_PERM, :]
                    .reshape(2048, 4096)
                    .copy()
                )
            if (
                sub in ("in_proj_b.weight", "in_proj_a.weight")
                and (p + "ssm_beta_alpha.weight") in self._meta
            ):
                ba = self._read_gguf_f32(p + "ssm_beta_alpha.weight", (64, 2048))
                part = ba[:32] if sub == "in_proj_b.weight" else ba[32:]
                return part[_GDN_INV_PERM].copy()
            if sub == "A_log" and (p + "ssm_a") in self._meta:
                neg_exp = self._read_gguf_f32(p + "ssm_a", (32,))[_GDN_INV_PERM]
                return np.log(np.maximum(-neg_exp, 1e-30)).astype(np.float32)
            if sub == "dt_bias" and (p + "ssm_dt.bias") in self._meta:
                return self._read_gguf_f32(p + "ssm_dt.bias", (32,))[
                    _GDN_INV_PERM
                ].copy()
            if sub == "norm.weight" and (p + "ssm_norm.weight") in self._meta:
                return self._read_gguf_f32(p + "ssm_norm.weight", (128,))
            if sub == "conv1d.weight" and (p + "ssm_conv1d.weight") in self._meta:
                cv = self._read_gguf_f32(p + "ssm_conv1d.weight", (8192, 4))
                cv[4096:] = (
                    cv[4096:].reshape(32, 128, 4)[_GDN_INV_PERM].reshape(4096, 4)
                )
                return cv.reshape(8192, 1, 4)
            return None

        # QSA full attention
        if rest.startswith("self_attn."):
            sub = rest.removeprefix("self_attn.")
            qmap = {
                "q_proj.weight": ("attn_q.weight", (8192, 2048)),
                "k_proj.weight": ("attn_k.weight", (512, 2048)),
                "v_proj.weight": ("attn_v.weight", (512, 2048)),
                "o_proj.weight": ("attn_output.weight", (2048, 4096)),
                "q_norm.weight": ("attn_q_norm.weight", (256,)),
                "k_norm.weight": ("attn_k_norm.weight", (256,)),
                "indexer.q_layernorm.weight": ("indexer.q_norm.weight", (128,)),
                "indexer.k_layernorm.weight": ("indexer.k_norm.weight", (128,)),
            }
            if sub in qmap and (p + qmap[sub][0]) in self._meta:
                arr = self._read_gguf_f32(p + qmap[sub][0], qmap[sub][1])
                if sub in (
                    "q_norm.weight",
                    "k_norm.weight",
                    "indexer.q_layernorm.weight",
                    "indexer.k_layernorm.weight",
                ):
                    return arr - 1.0
                return arr
            if sub == "indexer.index_qk_proj.weight":
                if (p + "indexer.q_proj.weight") in self._meta and (
                    p + "indexer.k_proj.weight"
                ) in self._meta:
                    iq = self._read_gguf_f32(p + "indexer.q_proj.weight", (512, 2048))
                    ik = self._read_gguf_f32(p + "indexer.k_proj.weight", (128, 2048))
                    return np.concatenate([iq, ik], axis=0)
            return None

        # Layer 1 PLE
        if rest.startswith("ple."):
            sub = rest.removeprefix("ple.")
            pmap = {
                "key_proj.weight": ("ple_key.weight", (8192, 2048)),
                "value_proj.weight": ("ple_value.weight", (2048, 2048)),
                "norm_key.weight": ("ple_norm_key.weight", (8192,)),
                "norm_query.weight": ("ple_norm_query.weight", (8192,)),
                "norm_conv.weight": ("ple_norm_conv.weight", (8192,)),
                "conv1d.weight": ("ple_conv1d.weight", (8192, 1, 4)),
            }
            if sub in pmap and (p + pmap[sub][0]) in self._meta:
                arr = self._read_gguf_f32(p + pmap[sub][0], pmap[sub][1])
                if sub.startswith("norm_"):
                    return arr - 1.0
                return arr
            return None

        return None

    def tensor(self, name: str):
        if (
            name == "model.language_model.embed_tokens.weight"
            and "token_embd.weight" in self._meta
        ):
            vocab = int(self.config["text_config"]["vocab_size"])
            path = self.non_moe_dir / "token_embd.weight.bin"
            return TensorSpan(path, 0, path.stat().st_size, "BF16", (vocab, 2048))
        arr = self._resolve_f32(name)
        if arr is not None:
            return MemoryTensorSpan(
                np.ascontiguousarray(arr, dtype="<f4").tobytes(),
                "F32",
                tuple(arr.shape),
            )
        return self._fallback.tensor(name)

    def has_prepacked_w8(self, weight_name: str) -> bool:
        if weight_name.startswith(
            "model.language_model.layers."
        ) and weight_name.endswith(_W8A8_SUFFIXES):
            return True
        return hasattr(
            self._fallback, "has_prepacked_w8"
        ) and self._fallback.has_prepacked_w8(weight_name)

    def read_prepacked_w8(self, weight_name: str) -> tuple[np.ndarray, np.ndarray]:
        if weight_name.startswith(
            "model.language_model.layers."
        ) and weight_name.endswith(_W8A8_SUFFIXES):
            arr = self._resolve_f32(weight_name)
            if arr is not None:
                return _quantize_per_channel_s8(arr)
        return self._fallback.read_prepacked_w8(weight_name)

    def has_prepacked(self, weight_name: str) -> bool:
        return hasattr(
            self._fallback, "has_prepacked"
        ) and self._fallback.has_prepacked(weight_name)

    def read_prepacked(self, weight_name: str):
        return self._fallback.read_prepacked(weight_name)
