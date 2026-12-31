# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Bind the Qwen4 Top-8 and shared experts to the verified X90 W4A8 layouts."""

from pathlib import Path
import json
import os
import re
import numpy as np
import torch
import torch.nn.functional as F
from export_gated_residual import GatedResidual, checkpoint_tensor
from gated_residual_graph import ALIGNED_GATES, GatedResidualGraph, HIDDEN
from w4a8_graph import Fp16DenseWeight

EXPERTS, TOPK, EXPERT_WIDTH, GROUP = 256, 8, 512, 128

PREFIX = "model.language_model.layers.0."

PREFILL_PAIR_FOLD_GATE = "MoeGroupedSwigluW4a8LocalLM"

PREFILL_FOLD32_DOWN = "MoeGroupedDownW4a8LocalLM"

_G128_BANK_CACHE: dict[str, tuple[dict[str, dict], np.memmap]] = {}


def _get_g128_bank(directory):
    key = str(directory.resolve())
    cached = _G128_BANK_CACHE.get(key)
    if cached is not None:
        return cached
    spec_path = directory / "g128_x90_w4_fz.json"
    if not spec_path.is_file():
        raise FileNotFoundError(f"Missing g128_x90_w4_fz.json in {directory}")
    spec = json.loads(spec_path.read_bytes())
    bank_path = directory / spec["bank"]
    raw_map = np.memmap(bank_path, dtype=np.uint8, mode="r")
    by_name = {entry["name"]: entry for entry in spec["tensors"]}
    cached = (by_name, raw_map)
    _G128_BANK_CACHE[key] = cached
    return cached


class Experts:
    def __init__(self, directory, prefix):
        by_name, raw_map = _get_g128_bank(directory)
        suffix = ".weight_packed" if prefix.startswith("mtp.") else ".weight_s4"
        e0_gate = by_name[f"{prefix}mlp.experts.0.gate_proj{suffix}"]
        rec_group = int(e0_gate["group"])
        self.group = rec_group
        self.spans = {}

        def slice_entry(entry, fz_shape, sc_shape):
            p = raw_map[entry["p_off"] : entry["p_off"] + entry["p_bytes"]].reshape(
                fz_shape
            )
            s = (
                raw_map[entry["s_off"] : entry["s_off"] + entry["s_bytes"]]
                .view("<f4")
                .reshape(sc_shape)
            )
            return p, s

        n_gu, k_gu = EXPERT_WIDTH * 2, HIDDEN
        gu_vals = np.empty((EXPERTS, k_gu // 64, n_gu // 16, 16, 32), dtype=np.uint8)
        gu_scales = np.empty((EXPERTS, k_gu // rec_group, n_gu), dtype="<f4")
        half_n_blocks, half_n = EXPERT_WIDTH // 16, EXPERT_WIDTH
        for e in range(EXPERTS):
            ep = f"{prefix}mlp.experts.{e}."
            gp, gs = slice_entry(
                by_name[ep + "gate_proj" + suffix],
                (k_gu // 64, half_n_blocks, 16, 32),
                (k_gu // rec_group, half_n),
            )
            up, us = slice_entry(
                by_name[ep + "up_proj" + suffix],
                (k_gu // 64, half_n_blocks, 16, 32),
                (k_gu // rec_group, half_n),
            )
            gu_vals[e, :, :half_n_blocks] = gp
            gu_vals[e, :, half_n_blocks:] = up
            gu_scales[e, :, :half_n] = gs
            gu_scales[e, :, half_n:] = us
        self.spans["gate_up_proj"] = n_gu, k_gu, rec_group, gu_vals, gu_scales

        n_dn, k_dn = HIDDEN, EXPERT_WIDTH
        dn_vals = np.empty((EXPERTS, k_dn // 64, n_dn // 16, 16, 32), dtype=np.uint8)
        dn_scales = np.empty((EXPERTS, k_dn // rec_group, n_dn), dtype="<f4")
        for e in range(EXPERTS):
            ep = f"{prefix}mlp.experts.{e}."
            dp, ds = slice_entry(
                by_name[ep + "down_proj" + suffix],
                (k_dn // 64, n_dn // 16, 16, 32),
                (k_dn // rec_group, n_dn),
            )
            dn_vals[e] = dp
            dn_scales[e] = ds
        self.spans["down_proj"] = n_dn, k_dn, rec_group, dn_vals, dn_scales

    def attach(self, graph, name):
        n, k, rec_group, values, scales = self.spans[name]
        packed = graph.scope + "_" + name
        scale = packed + "_scale"
        graph.input(packed, (EXPERTS, n, k // 2), values.tobytes(), "DT_INT8")
        graph.input(scale, (EXPERTS, k // rec_group, n), scales.tobytes(), "DT_FLOAT")
        return packed, scale


_Q3K_LAYER_CACHE: dict[tuple[str, int, bool, bool], dict] = {}
_BF16_MTP_CACHE: dict[tuple[int, str, int], dict] = {}
_W3W4_G64_LAYER_CACHE: dict[
    tuple[str, str, int, bool, bool], dict[str, np.ndarray]
] = {}


def _dequant_x90_s4_fz_to_f32(
    fz_u8: np.ndarray, scales_f32: np.ndarray, group: int
) -> np.ndarray:
    """Dequantize X90 FRACTAL_Z signed-4bit [E, K/64, N/16, 16, 32] + FP32 scale [E, K/G, N] -> [E, N, K] float32."""
    e, k64, n16, _, _ = fz_u8.shape
    n, k = n16 * 16, k64 * 64
    lo = (fz_u8 & np.uint8(0x0F)).astype(np.int8)
    lo = np.where(lo >= 8, lo - 16, lo).astype(np.float32)
    hi = ((fz_u8 >> np.uint8(4)) & np.uint8(0x0F)).astype(np.int8)
    hi = np.where(hi >= 8, hi - 16, hi).astype(np.float32)
    q_nk = (
        np.stack([lo, hi], axis=-1)
        .reshape(e, k64, n16, 16, 64)
        .transpose(0, 2, 3, 1, 4)
        .reshape(e, n, k)
    )
    sc_nkg = scales_f32.transpose(0, 2, 1)[:, :, :, None]
    return (q_nk.reshape(e, n, k // group, group) * sc_nkg).reshape(e, n, k)


class Bf16MtpExperts:
    """Zero-G128 direct BF16 -> W4A8 G=32 or G=128 (50-step MSE shrink) MTP routed experts."""

    def __init__(self, checkpoint, prefix: str, group: int = 32, *, fallback_dir=None):
        if not prefix.startswith("mtp."):
            raise ValueError(
                f"Bf16MtpExperts only supports mtp.* prefixes, got {prefix}"
            )
        self.group = group
        key = (id(checkpoint), prefix, group)
        cached = _BF16_MTP_CACHE.get(key)
        if cached is None:
            cached = self._quantize_from_checkpoint(
                checkpoint, prefix, group, fallback_dir=fallback_dir
            )
            _BF16_MTP_CACHE[key] = cached
        self.spans = cached

    @staticmethod
    def _quantize_from_checkpoint(
        checkpoint, prefix: str, group: int, *, fallback_dir=None
    ) -> dict:
        import sys

        qwen4_dir = str(Path(__file__).resolve().parents[1])
        if qwen4_dir not in sys.path:
            sys.path.insert(0, qwen4_dir)
        from generate_weights import quantize_mtp_w4_g32_matrix

        n_gu, k_gu = EXPERT_WIDTH * 2, HIDDEN
        n_dn, k_dn = HIDDEN, EXPERT_WIDTH
        weights_map = getattr(checkpoint, "weights", {})
        if f"{prefix}mlp.experts.gate_up_proj" in weights_map:
            gu = checkpoint_tensor(
                checkpoint,
                f"{prefix}mlp.experts.gate_up_proj",
                (EXPERTS, n_gu, k_gu),
                torch.bfloat16,
            )
            dn = checkpoint_tensor(
                checkpoint,
                f"{prefix}mlp.experts.down_proj",
                (EXPERTS, n_dn, k_dn),
                torch.bfloat16,
            )
        elif (
            fallback_dir is not None
            and (Path(fallback_dir) / "g128_x90_w4_fz.json").is_file()
        ):
            src_exp = Experts(Path(fallback_dir), prefix)
            _, _, src_g_gu, gu_v, gu_s = src_exp.spans["gate_up_proj"]
            _, _, src_g_dn, dn_v, dn_s = src_exp.spans["down_proj"]
            gu = torch.from_numpy(_dequant_x90_s4_fz_to_f32(gu_v, gu_s, src_g_gu)).to(
                torch.bfloat16
            )
            dn = torch.from_numpy(_dequant_x90_s4_fz_to_f32(dn_v, dn_s, src_g_dn)).to(
                torch.bfloat16
            )
        elif (
            fallback_dir is not None
            and (Path(fallback_dir) / "model.safetensors.index.json").is_file()
        ):
            from w4a8_graph import HfCheckpoint

            hf_ckpt = HfCheckpoint(Path(fallback_dir))
            gu = checkpoint_tensor(
                hf_ckpt,
                f"{prefix}mlp.experts.gate_up_proj",
                (EXPERTS, n_gu, k_gu),
                torch.bfloat16,
            )
            dn = checkpoint_tensor(
                hf_ckpt,
                f"{prefix}mlp.experts.down_proj",
                (EXPERTS, n_dn, k_dn),
                torch.bfloat16,
            )
        else:
            gu = checkpoint_tensor(
                checkpoint,
                f"{prefix}mlp.experts.gate_up_proj",
                (EXPERTS, n_gu, k_gu),
                torch.bfloat16,
            )
            dn = checkpoint_tensor(
                checkpoint,
                f"{prefix}mlp.experts.down_proj",
                (EXPERTS, n_dn, k_dn),
                torch.bfloat16,
            )
        gu_vals = np.empty((EXPERTS, k_gu // 64, n_gu // 16, 16, 32), dtype=np.uint8)
        gu_scales = np.empty((EXPERTS, k_gu // group, n_gu), dtype="<f4")
        dn_vals = np.empty((EXPERTS, k_dn // 64, n_dn // 16, 16, 32), dtype=np.uint8)
        dn_scales = np.empty((EXPERTS, k_dn // group, n_dn), dtype="<f4")
        half_n_blocks, half_n = EXPERT_WIDTH // 16, EXPERT_WIDTH

        step = min(32, EXPERTS)
        for e0 in range(0, EXPERTS, step):
            e1 = min(e0 + step, EXPERTS)
            cnt = e1 - e0
            gp, gs = quantize_mtp_w4_g32_matrix(
                gu[e0:e1, :half_n].reshape(cnt * half_n, k_gu), group=group
            )
            up, us = quantize_mtp_w4_g32_matrix(
                gu[e0:e1, half_n:].reshape(cnt * half_n, k_gu), group=group
            )
            dp, ds = quantize_mtp_w4_g32_matrix(
                dn[e0:e1].reshape(cnt * n_dn, k_dn), group=group
            )
            gu_vals[e0:e1, :, :half_n_blocks] = gp.reshape(
                k_gu // 64, cnt, half_n_blocks, 16, 32
            ).transpose(1, 0, 2, 3, 4)
            gu_vals[e0:e1, :, half_n_blocks:] = up.reshape(
                k_gu // 64, cnt, half_n_blocks, 16, 32
            ).transpose(1, 0, 2, 3, 4)
            gu_scales[e0:e1, :, :half_n] = gs.reshape(
                k_gu // group, cnt, half_n
            ).transpose(1, 0, 2)
            gu_scales[e0:e1, :, half_n:] = us.reshape(
                k_gu // group, cnt, half_n
            ).transpose(1, 0, 2)
            dn_vals[e0:e1] = dp.reshape(k_dn // 64, cnt, n_dn // 16, 16, 32).transpose(
                1, 0, 2, 3, 4
            )
            dn_scales[e0:e1] = ds.reshape(k_dn // group, cnt, n_dn).transpose(1, 0, 2)

        return {
            "gate_up_proj": (n_gu, k_gu, group, gu_vals, gu_scales),
            "down_proj": (n_dn, k_dn, group, dn_vals, dn_scales),
        }

    def attach(self, graph, name):
        n, k, rec_group, values, scales = self.spans[name]
        packed = graph.scope + "_" + name
        scale = packed + "_scale"
        graph.input(packed, (EXPERTS, n, k // 2), values.tobytes(), "DT_INT8")
        graph.input(scale, (EXPERTS, k // rec_group, n), scales.tobytes(), "DT_FLOAT")
        return packed, scale


class Q3kExperts:
    """Zero-copy shared GGUF Q2_0/Q2_K/Q3_K/Q5_K->W8_G32 (or optional L38 W3_G16) routed MoE weights."""

    def __init__(
        self, directory, prefix, *, checkpoint=None, slim_l38_w3g16: bool = False
    ):
        m = re.search(r"layers\.(\d+)\.", prefix)
        if m is None:
            raise ValueError(
                f"Q3kExperts requires a numbered layer prefix, got {prefix}"
            )
        layer_idx = int(m.group(1))
        root = Path(directory).resolve()
        slim_here = bool(slim_l38_w3g16 and layer_idx == 38)
        has_bf16 = bool(
            slim_here
            and checkpoint is not None
            and f"{prefix}mlp.experts.gate_up_proj"
            in getattr(checkpoint, "weights", {})
        )
        key = (str(root), layer_idx, slim_here, has_bf16)
        cached = _Q3K_LAYER_CACHE.get(key)
        if cached is None:
            cached = self._load_layer(
                root,
                layer_idx,
                prefix=prefix,
                checkpoint=checkpoint if slim_here else None,
                slim_q5k_to_w3=slim_here,
            )
            _Q3K_LAYER_CACHE[key] = cached
        self.layer_idx = layer_idx
        self.group = 16
        self.tensors = cached

    @staticmethod
    def _load_layer(
        root: Path,
        layer_idx: int,
        *,
        prefix: str = "",
        checkpoint=None,
        slim_q5k_to_w3: bool = False,
    ) -> dict:
        import sys

        qwen4_dir = str(Path(__file__).resolve().parents[1])
        if qwen4_dir not in sys.path:
            sys.path.insert(0, qwen4_dir)
        import pack_gsq_rco_q3k as packer

        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        by_name = {t["name"]: t for t in manifest["tensors"]}

        def read_raw(proj: str):
            name = f"blk.{layer_idx}.ffn_{proj}_exps.weight"
            meta = by_name[name]
            raw = np.fromfile(root / f"{name}.bin", dtype=np.uint8)
            return meta["type_name"], raw

        gt, g_raw = read_raw("gate")
        ut, u_raw = read_raw("up")
        dt, d_raw = read_raw("down")
        if gt != ut:
            raise ValueError(
                f"Layer {layer_idx} gate ({gt}) and up ({ut}) quant types differ"
            )
        bpe = g_raw.size // EXPERTS
        gu_raw = np.concatenate(
            [g_raw.reshape(EXPERTS, bpe), u_raw.reshape(EXPERTS, bpe)], axis=1
        ).tobytes()

        def pack_one(
            tname: str, raw_bytes: bytes, dims: list[int], *, is_gate: bool = False
        ):
            dummy_hi = np.zeros((64,), dtype=np.uint8)
            if tname in ("Q2_0", "TYPE_42"):
                w_lo, sc, sup = packer.parse_gguf_q2_0(raw_bytes, dims)
                return {"w_lo": w_lo, "w_hi": dummy_hi, "scales": sc, "super": sup}
            if tname == "Q2_K":
                w_lo, sc, sup = packer.parse_gguf_q2_k(raw_bytes, dims)
                return {"w_lo": w_lo, "w_hi": dummy_hi, "scales": sc, "super": sup}
            if tname == "Q3_K":
                w_lo, w_hi, sc, sup = packer.parse_gguf_q3_k(raw_bytes, dims)
                return {"w_lo": w_lo, "w_hi": w_hi, "scales": sc, "super": sup}
            if tname == "Q5_K":
                if slim_q5k_to_w3 and is_gate:
                    bf_name = f"{prefix}mlp.experts.gate_up_proj"
                    if checkpoint is not None and bf_name in getattr(
                        checkpoint, "weights", {}
                    ):
                        gu_src = checkpoint_tensor(
                            checkpoint,
                            bf_name,
                            (int(dims[2]), int(dims[1]), int(dims[0])),
                            torch.bfloat16,
                        )
                    else:
                        w8_fz, sc_u8, sup_dm = packer.parse_gguf_q5_k_to_w8_g32(
                            raw_bytes, dims
                        )
                        gu_src = packer.dequant_w8_g32(w8_fz, sc_u8, sup_dm)
                    w_lo, w_hi, sc, sup = packer.quantize_f32_to_w3_g16(gu_src)
                    return {"w_lo": w_lo, "w_hi": w_hi, "scales": sc, "super": sup}
                w8_fz, sc_u8, sup = packer.parse_gguf_q5_k_to_w8_g32(raw_bytes, dims)
                return {
                    "w_lo": w8_fz.view(np.uint8),
                    "w_hi": dummy_hi,
                    "scales": sc_u8,
                    "super": sup,
                }
            raise ValueError(
                f"Unsupported Q3K MoE quant type {tname} at layer {layer_idx}"
            )

        return {
            "gate": pack_one(
                gt, gu_raw, [HIDDEN, EXPERT_WIDTH * 2, EXPERTS], is_gate=True
            ),
            "down": pack_one(
                dt, d_raw.tobytes(), [EXPERT_WIDTH, HIDDEN, EXPERTS], is_gate=False
            ),
        }

    def attach(self, graph):
        ports = {}
        for role in ("gate", "down"):
            for key, dtype in (
                ("w_lo", "DT_INT8"),
                ("w_hi", "DT_INT8"),
                ("scales", "DT_INT8"),
                ("super", "DT_FLOAT16"),
            ):
                arr = self.tensors[role][key]
                name = f"{graph.scope}_{role}_{key}"
                graph.input(
                    name, tuple(arr.shape), np.ascontiguousarray(arr).tobytes(), dtype
                )
                ports[f"{role}_{key}"] = name
        return ports


class W3w4G64Experts:
    """Zero-min symmetric MoE experts for Moe{Expert,Routed}SwigluDownW3w4g64LocalLM (TK=0/1 S3a W3W4_G64 & TK=2 S1a Sym-W3-G32)."""

    SUPPORTED_SCHEMES = ("s3a_bf16_w3w4_g64", "s1a_bf16_w3_g32")

    def __init__(
        self,
        checkpoint,
        prefix: str,
        *,
        moe_dir: Path | None = None,
        l38_gu_w4: bool = True,
        w4_gu_layers=None,
        w3_dn_layers=None,
        scheme: str = "s3a_bf16_w3w4_g64",
    ):
        import sys

        qwen4_dir = str(Path(__file__).resolve().parents[1])
        if qwen4_dir not in sys.path:
            sys.path.insert(0, qwen4_dir)
        import pack_sym_w3_w4 as sym_packer

        if scheme not in self.SUPPORTED_SCHEMES:
            raise ValueError(
                f"Unsupported W3w4G64Experts scheme {scheme!r}; valid: {self.SUPPORTED_SCHEMES}"
            )
        m = re.search(r"layers\.(\d+)\.", prefix)
        if m is None:
            raise ValueError(
                f"W3w4G64Experts requires a numbered layer prefix, got {prefix}"
            )
        layer_idx = int(m.group(1))
        num_l = max(40, layer_idx + 1)
        w4_set = sym_packer.parse_w4_gu_layers(
            w4_gu_layers, l38_gu_w4=l38_gu_w4, num_layers=num_l
        )
        default_dn_bits = 3 if scheme == "s1a_bf16_w3_g32" else 4
        w3_dn_set = sym_packer.parse_w3_dn_layers(
            w3_dn_layers, default_dn_bits=default_dn_bits, num_layers=num_l
        )
        gu_is_w4 = layer_idx in w4_set
        dn_is_w3 = layer_idx in w3_dn_set
        cache_dir = Path(moe_dir).resolve() if moe_dir is not None else None
        disk_has_layer = False
        if cache_dir is not None and (cache_dir / "manifest.json").is_file():
            manifest = json.loads(
                (cache_dir / "manifest.json").read_text(encoding="utf-8")
            )
            disk_scheme = manifest.get("scheme")
            valid_disk_schemes = (
                {"s3a_bf16_w3w4_g64", "u2a_gptq_40L_w3g64"}
                if scheme == "s3a_bf16_w3w4_g64"
                else {scheme}
            )
            if disk_scheme not in valid_disk_schemes:
                raise ValueError(
                    f"Expected {scheme} in {cache_dir}/manifest.json, got {disk_scheme!r}"
                )
            disk_has_layer = str(layer_idx) in manifest.get("layers", {})
        if (
            cache_dir is not None
            and not disk_has_layer
            and f"{prefix}mlp.experts.gate_up_proj"
            not in getattr(checkpoint, "weights", {})
        ):
            raise KeyError(
                f"Layer {layer_idx} missing from {cache_dir}/manifest.json and BF16 checkpoint"
            )
        source_tag = (
            f"{cache_dir}|ckpt:{id(checkpoint)}"
            if disk_has_layer
            else f"ckpt:{id(checkpoint)}"
        )
        key = (source_tag, scheme, layer_idx, gu_is_w4, dn_is_w3)
        cached = _W3W4_G64_LAYER_CACHE.get(key)
        if cached is None:
            cached = self._load_or_quantize(
                checkpoint,
                prefix,
                layer_idx,
                cache_dir if disk_has_layer else None,
                gu_is_w4=gu_is_w4,
                dn_is_w3=dn_is_w3,
                scheme=scheme,
            )
            _W3W4_G64_LAYER_CACHE[key] = cached
        self.layer_idx = layer_idx
        self.scheme = scheme
        self.is_s1a = scheme == "s1a_bf16_w3_g32"
        self.gu_is_w4 = gu_is_w4
        self.dn_is_w3 = dn_is_w3
        self.group = 32 if self.is_s1a else 64
        self.tensors = cached

    @staticmethod
    def _load_or_quantize(
        checkpoint,
        prefix: str,
        layer_idx: int,
        disk_dir: Path | None,
        *,
        gu_is_w4: bool = False,
        dn_is_w3: bool = False,
        scheme: str = "s3a_bf16_w3w4_g64",
    ) -> dict[str, np.ndarray]:
        import sys

        qwen4_dir = str(Path(__file__).resolve().parents[1])
        if qwen4_dir not in sys.path:
            sys.path.insert(0, qwen4_dir)
        import pack_sym_w3_w4 as sym_packer

        n_gu, k_gu = EXPERT_WIDTH * 2, HIDDEN
        n_dn, k_dn = HIDDEN, EXPERT_WIDTH
        if disk_dir is not None:
            loaded, has_gu, has_dn = (
                sym_packer.load_packed_sym_moe_layer_with_overrides(
                    disk_dir, layer_idx, want_gu_w4=gu_is_w4, want_dn_w3=dn_is_w3
                )
            )
            if not has_gu:
                if f"{prefix}mlp.experts.gate_up_proj" not in getattr(
                    checkpoint, "weights", {}
                ):
                    raise KeyError(
                        f"Layer {layer_idx} requires gate_up W4={gu_is_w4} override not in {disk_dir} "
                        f"and BF16 checkpoint lacks {prefix}mlp.experts.gate_up_proj"
                    )
                gu = checkpoint_tensor(
                    checkpoint,
                    f"{prefix}mlp.experts.gate_up_proj",
                    (EXPERTS, n_gu, k_gu),
                    torch.bfloat16,
                )
                loaded.update(
                    sym_packer.quantize_and_pack_gate_up_only(
                        gu, scheme=scheme, gu_is_w4=gu_is_w4
                    )
                )
            if not has_dn:
                if f"{prefix}mlp.experts.down_proj" not in getattr(
                    checkpoint, "weights", {}
                ):
                    raise KeyError(
                        f"Layer {layer_idx} requires down W3={dn_is_w3} override not in {disk_dir} "
                        f"and BF16 checkpoint lacks {prefix}mlp.experts.down_proj"
                    )
                dn = checkpoint_tensor(
                    checkpoint,
                    f"{prefix}mlp.experts.down_proj",
                    (EXPERTS, n_dn, k_dn),
                    torch.bfloat16,
                )
                loaded.update(
                    sym_packer.quantize_and_pack_down_only(
                        dn, scheme=scheme, dn_is_w3=dn_is_w3
                    )
                )
        else:
            gu = checkpoint_tensor(
                checkpoint,
                f"{prefix}mlp.experts.gate_up_proj",
                (EXPERTS, n_gu, k_gu),
                torch.bfloat16,
            )
            dn = checkpoint_tensor(
                checkpoint,
                f"{prefix}mlp.experts.down_proj",
                (EXPERTS, n_dn, k_dn),
                torch.bfloat16,
            )
            w4_arg = (layer_idx,) if gu_is_w4 else ()
            w3_dn_arg = (layer_idx,) if dn_is_w3 else ()
            loaded = sym_packer.quantize_and_pack_scheme_layer(
                gu,
                dn,
                layer_idx=layer_idx,
                scheme=scheme,
                w4_gu_layers=w4_arg,
                w3_dn_layers=w3_dn_arg,
            )

        is_s1a = scheme == "s1a_bf16_w3_g32"
        g_sz = 32 if is_s1a else 64
        expected_shapes: dict[str, tuple[int, ...]] = {
            "gate_w_lo": (
                (EXPERTS, k_gu // 64, n_gu // 16, 16, 32)
                if gu_is_w4
                else (EXPERTS, k_gu // 64, n_gu // 16, 256)
            ),
            "gate_w_hi": (64,) if gu_is_w4 else (EXPERTS, k_gu // 64, n_gu // 16, 128),
            "gate_scales": (EXPERTS, k_gu // g_sz, n_gu),
            "down_scales": (EXPERTS, k_dn // g_sz, n_dn),
        }
        if dn_is_w3:
            expected_shapes["down_w_lo"] = (EXPERTS, k_dn // 64, n_dn // 16, 256)
            expected_shapes["down_w_hi"] = (EXPERTS, k_dn // 64, n_dn // 16, 128)
        else:
            expected_shapes["down_packed"] = (EXPERTS, k_dn // 64, n_dn // 16, 16, 32)
        for role, exp_sh in expected_shapes.items():
            got_sh = tuple(loaded[role].shape)
            if got_sh != exp_sh:
                raise ValueError(
                    f"{scheme} L{layer_idx} {role} shape mismatch: got {got_sh}, expected {exp_sh}"
                )
        return loaded

    def attach(self, graph, *, byte_dtype: str = "DT_INT8") -> dict[str, str]:
        if byte_dtype not in ("DT_INT8", "DT_UINT8"):
            raise ValueError(f"Unsupported W3w4G64Experts byte_dtype {byte_dtype!r}")
        n_gu, k_gu = EXPERT_WIDTH * 2, HIDDEN
        n_dn, k_dn = HIDDEN, EXPERT_WIDTH
        g_sz = self.group
        gate_lo_shape = (
            (EXPERTS, k_gu // 64, n_gu // 16, 16, 32)
            if self.gu_is_w4
            else (EXPERTS, k_gu // 64, n_gu // 16, 256)
        )
        gate_hi_shape = (
            (64,) if self.gu_is_w4 else (EXPERTS, k_gu // 64, n_gu // 16, 128)
        )
        if self.dn_is_w3:
            specs: tuple[tuple[str, str, tuple[int, ...], str], ...] = (
                ("gate_w_lo", "gate_w_lo", gate_lo_shape, byte_dtype),
                ("gate_w_hi", "gate_w_hi", gate_hi_shape, byte_dtype),
                (
                    "gate_scales",
                    "gate_scales",
                    (EXPERTS, k_gu // g_sz, n_gu),
                    "DT_FLOAT16",
                ),
                (
                    "down_packed",
                    "down_w_lo",
                    (EXPERTS, k_dn // 64, n_dn // 16, 256),
                    byte_dtype,
                ),
                (
                    "down_scales",
                    "down_scales",
                    (EXPERTS, k_dn // g_sz, n_dn),
                    "DT_FLOAT16",
                ),
                (
                    "down_w_hi",
                    "down_w_hi",
                    (EXPERTS, k_dn // 64, n_dn // 16, 128),
                    byte_dtype,
                ),
            )
        else:
            specs = (
                ("gate_w_lo", "gate_w_lo", gate_lo_shape, byte_dtype),
                ("gate_w_hi", "gate_w_hi", gate_hi_shape, byte_dtype),
                (
                    "gate_scales",
                    "gate_scales",
                    (EXPERTS, k_gu // g_sz, n_gu),
                    "DT_FLOAT16",
                ),
                (
                    "down_packed",
                    "down_packed",
                    (EXPERTS, k_dn // 64, n_dn // 16, 16, 32),
                    byte_dtype,
                ),
                (
                    "down_scales",
                    "down_scales",
                    (EXPERTS, k_dn // g_sz, n_dn),
                    "DT_FLOAT16",
                ),
            )
        ports: dict[str, str] = {}
        for port_key, tensor_key, logical_shape, dtype in specs:
            arr = self.tensors[tensor_key]
            name = f"{graph.scope}_{tensor_key}"
            graph.input(name, logical_shape, np.ascontiguousarray(arr).tobytes(), dtype)
            ports[port_key] = name
        return ports


class RoutedMoe:
    def __init__(
        self,
        checkpoint,
        directory,
        quantize,
        pack,
        prefix=PREFIX,
        *,
        q3k_dir=None,
        w3w4_g64: bool = False,
        w3w4_g64_dir: Path | None = None,
        sym_w3_g32: bool = False,
        sym_w3_g32_dir: Path | None = None,
        w3w4_l38_gu_w4: bool = True,
        w4_gu_layers=None,
        w3_dn_layers=None,
        slim_l38_w3g16: bool = False,
        mtp_expert_group: int = 32,
    ):
        config = checkpoint.config["text_config"]
        if (
            config["num_experts"],
            config["num_experts_per_tok"],
            config["moe_intermediate_size"],
            config["shared_expert_intermediate_size"],
            config.get("norm_topk_prob", True),
        ) != (EXPERTS, TOPK, EXPERT_WIDTH, EXPERT_WIDTH, True):
            raise ValueError(
                "X90 routed weights require the official normalized Qwen4 Top-8 geometry"
            )
        self.hc = GatedResidual(
            checkpoint, prefix + "mlp_hyper_connection.", torch.float16
        ).eval()

        def weight(name, shape):
            return checkpoint_tensor(
                checkpoint, prefix + "mlp." + name, shape, torch.float16
            )

        self.router = weight("gate.weight", (EXPERTS, HIDDEN))
        self.shared_gate = weight("shared_expert_gate.weight", (1, HIDDEN))
        self.shared = {
            role: Fp16DenseWeight(weight(name, shape), name)
            for role, name, shape in (
                ("gate", "shared_expert.gate_proj.weight", (EXPERT_WIDTH, HIDDEN)),
                ("up", "shared_expert.up_proj.weight", (EXPERT_WIDTH, HIDDEN)),
                ("down", "shared_expert.down_proj.weight", (HIDDEN, EXPERT_WIDTH)),
            )
        }
        if (sym_w3_g32 or sym_w3_g32_dir is not None) and not prefix.startswith("mtp."):
            self.experts = W3w4G64Experts(
                checkpoint,
                prefix,
                moe_dir=sym_w3_g32_dir,
                l38_gu_w4=w3w4_l38_gu_w4,
                w4_gu_layers=w4_gu_layers,
                w3_dn_layers=w3_dn_layers,
                scheme="s1a_bf16_w3_g32",
            )
        elif (w3w4_g64 or w3w4_g64_dir is not None) and not prefix.startswith("mtp."):
            self.experts = W3w4G64Experts(
                checkpoint,
                prefix,
                moe_dir=w3w4_g64_dir,
                l38_gu_w4=w3w4_l38_gu_w4,
                w4_gu_layers=w4_gu_layers,
                w3_dn_layers=w3_dn_layers,
                scheme="s3a_bf16_w3w4_g64",
            )
        elif q3k_dir is not None and not prefix.startswith("mtp."):
            self.experts = Q3kExperts(
                q3k_dir, prefix, checkpoint=checkpoint, slim_l38_w3g16=slim_l38_w3g16
            )
        elif prefix.startswith("mtp.") and (
            mtp_expert_group != 32
            or directory is None
            or not (Path(directory) / "g128_x90_w4_fz.json").is_file()
        ):
            self.experts = Bf16MtpExperts(
                checkpoint, prefix, group=mtp_expert_group, fallback_dir=directory
            )
        else:
            if directory is None:
                raise ValueError(
                    f"RoutedMoe for {prefix} requires experts directory or q3k_dir"
                )
            self.experts = Experts(directory, prefix)

    def append(
        self,
        previous,
        residual,
        last_live_row=None,
        *,
        scope="moe",
        prefill_gate=PREFILL_PAIR_FOLD_GATE,
        prefill_down=PREFILL_FOLD32_DOWN,
        narrow_hc_projections=False,
    ):
        graph = GatedResidualGraph(
            previous.graph,
            previous.rows,
            scope,
            narrow_up_cube=previous.narrow_up_cube,
            narrow_up_packed=narrow_hc_projections and previous.narrow_up_packed,
            narrow_down_inject_cube=narrow_hc_projections
            and previous.narrow_down_inject_cube,
            wide_upmix_last_live=getattr(previous, "wide_upmix_last_live", None),
        )
        graph.specs = previous.specs
        rows = graph.rows
        narrow = rows <= 4
        if not narrow and graph.wide_upmix_last_live is None:
            raise ValueError("Wide MoE prefill requires wide_upmix_last_live")
        hc_a8 = False
        hc = graph.mix(residual, self.hc, output_a8=hc_a8)
        _, mixed, gates = hc[:3]
        if narrow:
            router_w = graph.scope + "_router_weight"
            shared_gate_w = graph.scope + "_shared_gate_logit_weight"
            graph.input(router_w, (HIDDEN, EXPERTS), self.router.T.contiguous())
            graph.input(
                shared_gate_w,
                (HIDDEN, ALIGNED_GATES),
                F.pad(self.shared_gate, (0, 0, 0, ALIGNED_GATES - 1)).T.contiguous(),
            )
            g_n, u_n, d_n = self._attach_shared_nz(graph)
            routes = rows * TOPK
            probability, shared_gate, codes, inverse, counts, scale, shared = (
                graph.add_typed(
                    "router_shared",
                    "MoeRouterDispatchSharedDecodeLocalLM",
                    {
                        "x": mixed,
                        "router_weight": router_w,
                        "shared_gate_weight": shared_gate_w,
                        "gate_weight": g_n,
                        "up_weight": u_n,
                        "down_weight": d_n,
                    },
                    {
                        "probability": ("DT_FLOAT16", (rows, TOPK)),
                        "shared_gate": ("DT_FLOAT16", (rows, 1)),
                        "expanded": ("DT_INT8", (routes, HIDDEN)),
                        "row_idx": ("DT_INT32", (routes,)),
                        "counts": ("DT_INT64", (EXPERTS,)),
                        "expanded_scale": ("DT_FLOAT", (routes,)),
                        "shared": ("DT_FLOAT16", (rows, HIDDEN)),
                    },
                    {"apply_shared_sigmoid": {"i": 1}},
                )
            )
            if isinstance(self.experts, W3w4G64Experts):
                decode_byte_dtype = os.environ.get(
                    "QWEN4_W3W4G64_DECODE_BYTE_DTYPE", "DT_INT8"
                )
                w3w4_ports = self.experts.attach(graph, byte_dtype=decode_byte_dtype)
                indices = inverse
                fused_combine = os.environ.get("QWEN4_W3W4G64_FUSED_COMBINE", "1")
                if fused_combine not in ("0", "1"):
                    raise ValueError("QWEN4_W3W4G64_FUSED_COMBINE must be 0 or 1")
                base_ports = {
                    "x": codes,
                    "gate_w_lo": w3w4_ports["gate_w_lo"],
                    "gate_w_hi": w3w4_ports["gate_w_hi"],
                    "gate_scales": w3w4_ports["gate_scales"],
                    "token_scales": scale,
                    "group_count": counts,
                    "down_packed": w3w4_ports["down_packed"],
                    "down_scales": w3w4_ports["down_scales"],
                }
                decode_hi_port = os.environ.get(
                    "QWEN4_S1A_DECODE_DOWN_HI_PORT", "down_w_hi"
                )
                opt_down_hi = (
                    {decode_hi_port: w3w4_ports["down_w_hi"]}
                    if "down_w_hi" in w3w4_ports
                    else {}
                )
                if fused_combine == "1" and 1 <= rows <= 4:
                    (delta,) = graph.add_typed(
                        "routed_ffn",
                        "MoeExpertSwigluDownW3w4g64LocalLM",
                        {
                            **base_ports,
                            "expanded_row_idx": inverse,
                            "scales": probability,
                            "shared_expert": shared,
                            "shared_gate": shared_gate,
                            **opt_down_hi,
                        },
                        {"y": ("DT_FLOAT16", (rows, HIDDEN))},
                    )
                    return graph.update(residual, delta, gates), indices, probability
                (routed,) = graph.add_typed(
                    "routed_ffn",
                    "MoeExpertSwigluDownW3w4g64LocalLM",
                    {**base_ports, **opt_down_hi},
                    {"y": ("DT_FLOAT16", (routes, HIDDEN))},
                )
                ports = {
                    "expanded_x": routed,
                    "expanded_row_idx": inverse,
                    "scales": probability,
                }
                empty = graph.scope + "_empty_residual"
                graph.input(empty, (1, rows, HIDDEN), bytes(rows * HIDDEN * 2))
                (delta,) = graph.add(
                    "final_experts",
                    "MoeCombineGatedDecodeLocalLM",
                    {
                        **ports,
                        "shared_expert": shared,
                        "shared_gate": shared_gate,
                        "residual": empty,
                    },
                    {"y": HIDDEN},
                )
                return graph.update(residual, delta, gates), indices, probability
            if isinstance(self.experts, Q3kExperts):
                q3k_ports = self.experts.attach(graph)
                indices = inverse
                (routed,) = graph.add_typed(
                    "routed_ffn",
                    "MoeExpertSwigluDownQ3kLocalLM",
                    {
                        "x": codes,
                        "input_scales": scale,
                        "routes": counts,
                        **q3k_ports,
                    },
                    {"y": ("DT_FLOAT16", (routes, HIDDEN))},
                )
                ports = {
                    "expanded_x": routed,
                    "expanded_row_idx": inverse,
                    "scales": probability,
                }
                empty = graph.scope + "_empty_residual"
                graph.input(empty, (1, rows, HIDDEN), bytes(rows * HIDDEN * 2))
                (delta,) = graph.add(
                    "final_experts",
                    "MoeCombineGatedDecodeLocalLM",
                    {
                        **ports,
                        "shared_expert": shared,
                        "shared_gate": shared_gate,
                        "residual": empty,
                    },
                    {"y": HIDDEN},
                )
                return graph.update(residual, delta, gates), indices, probability
            gate_weights, gate_scales = self.experts.attach(graph, "gate_up_proj")
            down_weights, down_scales = self.experts.attach(graph, "down_proj")
            indices = inverse
            if self.experts.group != 32 and 1 <= rows <= 4:
                (delta,) = graph.add_typed(
                    "routed_ffn",
                    "MoeExpertSwigluDownW4a8LocalLM",
                    {
                        "x": codes,
                        "packed": gate_weights,
                        "weight_scales": gate_scales,
                        "token_scales": scale,
                        "group_count": counts,
                        "down_packed": down_weights,
                        "down_scales": down_scales,
                        "expanded_row_idx": inverse,
                        "scales": probability,
                        "shared_expert": shared,
                        "shared_gate": shared_gate,
                    },
                    {"y": ("DT_FLOAT16", (rows, HIDDEN))},
                )
                return graph.update(residual, delta, gates), indices, probability
            routed_op = (
                "MoeExpertSwigluDownW4a8G32LocalLM"
                if self.experts.group == 32
                else "MoeExpertSwigluDownW4a8LocalLM"
            )
            (routed,) = graph.add_typed(
                "routed_ffn",
                routed_op,
                {
                    "x": codes,
                    "packed": gate_weights,
                    "weight_scales": gate_scales,
                    "token_scales": scale,
                    "group_count": counts,
                    "down_packed": down_weights,
                    "down_scales": down_scales,
                },
                {"y": ("DT_FLOAT16", (routes, HIDDEN))},
            )
            ports = {
                "expanded_x": routed,
                "expanded_row_idx": inverse,
                "scales": probability,
            }
            empty = graph.scope + "_empty_residual"
            graph.input(empty, (1, rows, HIDDEN), bytes(rows * HIDDEN * 2))
            (delta,) = graph.add(
                "final_experts",
                "MoeCombineGatedDecodeLocalLM",
                {
                    **ports,
                    "shared_expert": shared,
                    "shared_gate": shared_gate,
                    "residual": empty,
                },
                {"y": HIDDEN},
            )
            return graph.update(residual, delta, gates), indices, probability

        if last_live_row is None:
            raise ValueError("Prefill routed experts require the last live input row")
        if rows < 128 or rows % 128 != 0:
            raise ValueError(
                f"Wide MoE prefill requires rows >= 128 and multiple of 128, got {rows}"
            )
        if (
            not isinstance(self.experts, (Q3kExperts, W3w4G64Experts))
            and self.experts.group != GROUP
        ):
            raise ValueError(
                f"Wide MoE prefill requires g{GROUP} experts, got g{self.experts.group}"
            )
        router_w = graph.scope + "_router_weight"
        graph.input(router_w, (HIDDEN, EXPERTS), self.router.T.contiguous())
        g_n, u_n, d_n = self._attach_shared_nz(graph)
        sg_w = graph.scope + "_shared_gate_logit_weight"
        graph.input(
            sg_w,
            (HIDDEN, ALIGNED_GATES),
            F.pad(self.shared_gate, (0, 0, 0, ALIGNED_GATES - 1)).T.contiguous(),
        )
        indices, probability, shared, shared_gate = graph.add_typed(
            "router_shared_swiglu",
            "MoeRouterSharedSwigluLocalLM",
            {
                "x": mixed,
                "router_w": router_w,
                "shared_gate_w": g_n,
                "shared_up_w": u_n,
                "shared_gate_logit_w": sg_w,
                "shared_down_w": d_n,
                "last_live_row": last_live_row,
            },
            {
                "selected_ids": ("DT_INT32", (rows, TOPK)),
                "selected_prob": ("DT_FLOAT16", (rows, TOPK)),
                "shared_down": ("DT_FLOAT16", (rows, HIDDEN)),
                "shared_gate": ("DT_FLOAT16", (rows, 1)),
            },
            {"mode": {"i": "1"}},
        )
        if isinstance(self.experts, W3w4G64Experts):
            prefill_byte_dtype = os.environ.get(
                "QWEN4_W3W4G64_PREFILL_BYTE_DTYPE", "DT_UINT8"
            )
            w3w4_ports = self.experts.attach(graph, byte_dtype=prefill_byte_dtype)
            pf_inputs = {
                "activation": mixed,
                "gate_up_lo2": w3w4_ports["gate_w_lo"],
                "gate_up_hi1": w3w4_ports["gate_w_hi"],
                "gate_up_scale": w3w4_ports["gate_scales"],
                "down_w4": w3w4_ports["down_packed"],
                "down_scale": w3w4_ports["down_scales"],
                "expert_ids": indices,
                "probabilities": probability,
                "last_live_row": last_live_row,
                "shared_down": shared,
                "shared_gate": shared_gate,
            }
            if "down_w_hi" in w3w4_ports:
                pf_inputs["down_hi1"] = w3w4_ports["down_w_hi"]
            (delta,) = graph.add_typed(
                "routed_ffn",
                "MoeRoutedSwigluDownW3w4g64LocalLM",
                pf_inputs,
                {"result": ("DT_FLOAT16", (rows, HIDDEN))},
            )
            return graph.update(residual, delta, gates), indices, probability
        if isinstance(self.experts, Q3kExperts):
            q3k_ports = self.experts.attach(graph)
            (delta,) = graph.add_typed(
                "routed_ffn",
                "MoeRoutedSwigluDownQ3kLocalLM",
                {
                    "activation": mixed,
                    **q3k_ports,
                    "expert_ids": indices,
                    "probabilities": probability,
                    "last_live_row": last_live_row,
                    "shared_down": shared,
                    "shared_gate": shared_gate,
                },
                {"result": ("DT_FLOAT16", (rows, HIDDEN))},
            )
            return graph.update(residual, delta, gates), indices, probability
        gate_up_w, gate_up_scale = self.experts.attach(graph, "gate_up_proj")
        down_w, down_scale = self.experts.attach(graph, "down_proj")
        (delta,) = graph.add_typed(
            "routed_ffn",
            "MoeRoutedSwigluDownW4a8LocalLM",
            {
                "activation": mixed,
                "gate_up_w": gate_up_w,
                "gate_up_scale": gate_up_scale,
                "down_w": down_w,
                "down_scale": down_scale,
                "expert_ids": indices,
                "probabilities": probability,
                "last_live_row": last_live_row,
                "shared_down": shared,
                "shared_gate": shared_gate,
            },
            {"result": ("DT_FLOAT16", (rows, HIDDEN))},
        )
        return graph.update(residual, delta, gates), indices, probability

    def append_prefill(
        self, graph, indices, quantized, last_live_row, gate_op, down_op
    ):
        rows = graph.rows * TOPK
        codes, token_scale = quantized
        expanded, inverse, counts, scale = graph.add_typed(
            "dispatch",
            "MoeTokenDispatchLocalLM",
            {
                "x": codes,
                "indices": indices,
                "token_scale": token_scale,
                "last_live_row": last_live_row,
            },
            {
                "expanded": ("DT_INT8", (rows, HIDDEN)),
                "row_idx": ("DT_INT32", (rows,)),
                "counts": ("DT_INT64", (EXPERTS,)),
                "expanded_scale": ("DT_FLOAT", (rows,)),
            },
        )
        packed, group_scales = self.experts.attach(graph, "gate_up_proj")
        activated, down_scale = graph.add_typed(
            "expert_gate",
            gate_op,
            {
                "x": expanded,
                "packed": packed,
                "weight_scales": group_scales,
                "token_scales": scale,
                "group_count": counts,
            },
            {"y": ("DT_INT8", (rows, EXPERT_WIDTH)), "scale": ("DT_FLOAT", (rows,))},
        )
        packed, group_scales = self.experts.attach(graph, "down_proj")
        (routed,) = graph.add_typed(
            "expert_down",
            down_op,
            {
                "x": activated,
                "packed": packed,
                "weight_scales": group_scales,
                "token_scales": down_scale,
                "group_count": counts,
            },
            {"y": ("DT_FLOAT16", (rows, HIDDEN))},
        )
        return routed, inverse

    def _attach_shared_nz(self, graph):
        g_nd = np.ascontiguousarray(
            np.frombuffer(self.shared["gate"].packed, dtype=np.float16)
            .reshape(512, 2048)
            .T
        )
        u_nd = np.ascontiguousarray(
            np.frombuffer(self.shared["up"].packed, dtype=np.float16)
            .reshape(512, 2048)
            .T
        )
        d_nd = np.ascontiguousarray(
            np.frombuffer(self.shared["down"].packed, dtype=np.float16)
            .reshape(2048, 512)
            .T
        )
        g_nz = np.ascontiguousarray(
            g_nd.reshape(32, 64, 32, 16).transpose(0, 2, 1, 3)
        ).reshape(2048, 512)
        u_nz = np.ascontiguousarray(
            u_nd.reshape(32, 64, 32, 16).transpose(0, 2, 1, 3)
        ).reshape(2048, 512)
        d_nz = np.ascontiguousarray(
            d_nd.reshape(32, 16, 128, 16).transpose(0, 2, 1, 3)
        ).reshape(512, 2048)
        g_n = graph.scope + "_shared_gate_nz"
        u_n = graph.scope + "_shared_up_nz"
        d_n = graph.scope + "_shared_down_nz"
        graph.input(g_n, (2048, 512), g_nz.tobytes())
        graph.input(u_n, (2048, 512), u_nz.tobytes())
        graph.input(d_n, (512, 2048), d_nz.tobytes())
        return g_n, u_n, d_n

    def append_shared(self, graph, mixed, *, last_live_row):
        if last_live_row is None or graph.rows < 64 or graph.rows % 64 != 0:
            raise ValueError(
                f"Prefill shared expert requires last_live_row and rows >= 64 multiple of 64, got {graph.rows}"
            )
        g_n, u_n, d_n = self._attach_shared_nz(graph)
        (gate,) = graph.add(
            "shared_gate_proj",
            "Fp16MatmulNzPrefillLocalLM",
            {"x1": mixed, "x2": g_n, "last_live_row": last_live_row},
            {"y": EXPERT_WIDTH},
            {"weight_layout": {"i": "2"}},
        )
        (up,) = graph.add(
            "shared_up_proj",
            "Fp16MatmulNzPrefillLocalLM",
            {"x1": mixed, "x2": u_n, "last_live_row": last_live_row},
            {"y": EXPERT_WIDTH},
            {"weight_layout": {"i": "2"}},
        )
        (act,) = graph.add(
            "shared_activation",
            "SwigluLocalLM",
            {"gate": gate, "up": up, "last_live_row": last_live_row},
            {"y": EXPERT_WIDTH},
        )
        (shared,) = graph.add(
            "shared_down_proj",
            "Fp16MatmulNzPrefillLocalLM",
            {"x1": act, "x2": d_n, "last_live_row": last_live_row},
            {"y": HIDDEN},
            {"weight_layout": {"i": "2"}},
        )
        sg_w = graph.scope + "_shared_gate_logit_weight"
        graph.input(
            sg_w,
            (HIDDEN, ALIGNED_GATES),
            F.pad(self.shared_gate, (0, 0, 0, ALIGNED_GATES - 1)).T.contiguous(),
        )
        (shared_gate_logits,) = graph.add(
            "shared_gate_logit",
            "Fp16MatmulNzPrefillLocalLM",
            {"x1": mixed, "x2": sg_w, "last_live_row": last_live_row},
            {"y": ALIGNED_GATES},
            {"weight_layout": {"i": "0"}},
        )
        (shared_gate,) = graph.add(
            "shared_gate",
            "SharedExpertSigmoidGateLocalLM",
            {"logits": shared_gate_logits, "last_live_row": last_live_row},
            {"y": 1},
        )
        return shared, shared_gate
