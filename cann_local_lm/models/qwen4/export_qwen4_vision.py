# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Export and compile Qwen4 Vision ViT V2 (`model.visual.*`) into standalone Kirin X90 OMC.

Reads `model.visual.*` from an HF checkpoint directory (without loading the LLM layers or
touching `weight_0.weight`), verifies FP16 Vision V2 forward parity against an FP32 reference
(`cos > 0.9999`), emits a pure 193-op Vision V2 EPair (`55 VisionLayerNormLocalLM` +
`111 VisionLinearLocalLM` + `27 VisionRopeAttnLocalLM`, zero Reshape/Transpose/Add/Gelu),
and invokes `compile_epair` to produce standalone `vision.omc` + `weight/` (or 2-part
`vision_0` / `vision_1`).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from cann_local_lm.models.qwen4.modeling_qwen4_vision import (  # noqa: E402
    ACT_ADD_SRC,
    ACT_GELU_EXACT,
    ACT_GELU_TANH,
    ACT_NONE,
    Qwen4VisionConfig,
    Qwen4VisionModel,
    Qwen4VisionPart0Wrapper,
    Qwen4VisionPart1Wrapper,
    Qwen4VisionWrapper,
    _KirinLayerNorm,
    _KirinLinear,
    pack_panel_nz_128,
)


def load_hf_visual_state(
    hf_dir: Path,
) -> tuple[Qwen4VisionConfig, dict[str, torch.Tensor]]:
    """Load `vision_config` and all `model.visual.*` weights from safetensors shards."""
    from safetensors import safe_open

    cfg_path = hf_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {hf_dir}")
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    vis_dict = raw_cfg.get("vision_config") or raw_cfg
    vcfg = Qwen4VisionConfig.from_dict(vis_dict)

    index_path = hf_dir / "model.safetensors.index.json"
    shard_keys: dict[str, list[str]] = {}
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8")).get(
            "weight_map", {}
        )
        for key, shard in weight_map.items():
            if key.startswith("model.visual."):
                shard_keys.setdefault(shard, []).append(key)
    else:
        for shard_path in sorted(hf_dir.glob("*.safetensors")):
            with safe_open(str(shard_path), framework="pt") as sf:
                keys = [k for k in sf.keys() if k.startswith("model.visual.")]
                if keys:
                    shard_keys[shard_path.name] = keys

    if not shard_keys:
        raise RuntimeError(f"No `model.visual.*` tensors found in {hf_dir}")

    state: dict[str, torch.Tensor] = {}
    for shard, keys in sorted(shard_keys.items()):
        with safe_open(str(hf_dir / shard), framework="pt") as sf:
            for key in keys:
                state[key] = sf.get_tensor(key)
    return vcfg, state


def verify_vision_parity(
    vcfg: Qwen4VisionConfig,
    state: dict[str, torch.Tensor],
    *,
    cos_threshold: float = 0.9999,
    seed: int = 42,
    split_idx: int | None = None,
) -> tuple[Qwen4VisionModel, float]:
    """Verify FP16 Vision V2 matches FP32 reference (and optional 2-part split parity)."""
    ref_model = Qwen4VisionModel(vcfg).eval().to(torch.float32)
    ref_model.load_from_hf_state(state, dtype=torch.float32)

    fp16_model = Qwen4VisionModel(vcfg).eval().to(torch.float16)
    fp16_model.load_from_hf_state(state, dtype=torch.float16)

    num_patches = vcfg.grid_h * vcfg.grid_w
    patch_flat = (
        vcfg.in_channels * vcfg.temporal_patch_size * vcfg.patch_size * vcfg.patch_size
    )
    gen = torch.Generator().manual_seed(seed)
    x_fp32 = (
        torch.rand((num_patches, patch_flat), generator=gen, dtype=torch.float32) * 2.0
        - 1.0
    )
    x_fp16 = x_fp32.to(torch.float16)

    with torch.inference_mode():
        y_ref = ref_model(x_fp32)
        y_fp16 = fp16_model(x_fp16)

        if split_idx is not None:
            p0 = Qwen4VisionPart0Wrapper(fp16_model, split_idx=split_idx).eval()
            p1 = Qwen4VisionPart1Wrapper(fp16_model, split_idx=split_idx).eval()
            y_split = p1(p0(x_fp16))
            split_diff = float((y_split - y_fp16).abs().max().item())
            if split_diff != 0.0:
                raise RuntimeError(
                    f"Split Part0+Part1 mismatch vs full ViT: max_abs={split_diff}"
                )

    cos = float(
        F.cosine_similarity(
            y_ref.double().reshape(-1), y_fp16.double().reshape(-1), dim=0
        ).item()
    )
    max_abs = float((y_ref - y_fp16.float()).abs().max().item())
    print(
        f"[PARITY] shape={tuple(y_fp16.shape)} cos={cos:.6f} max_abs={max_abs:.6f} "
        f"(threshold={cos_threshold:.6f})",
        flush=True,
    )
    if not torch.isfinite(y_fp16).all():
        raise RuntimeError("Non-finite values in FP16 ViT output")
    if cos < cos_threshold:
        raise RuntimeError(f"ViT parity failed: cos={cos:.6f} < {cos_threshold:.6f}")
    return fp16_model, cos


class _VisionNativeEpairBuilder:
    """Emit Vision ViT V2 EPair JSON + `weight_info.json` + `weights.bin` without torchair."""

    def __init__(self, *, w8a8: bool = False) -> None:
        from cann_local_lm.models.qwen4.graph.native_graph import (
            epair_metadata,
            graph_writer,
        )

        ops_dir = _HERE / "fused_ops"
        probe_cls = graph_writer(ops_dir)
        self.probe = probe_cls(epair_metadata())
        self.specs: dict[str, tuple[str, tuple[int, ...]]] = {}
        self.op_counts: dict[str, int] = {}
        self.w8a8 = bool(w8a8)

    @staticmethod
    def _pack_w8_panel_nz_128(
        weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        import numpy as np

        w_f = weight.detach().cpu().float()
        n, k = int(w_f.shape[0]), int(w_f.shape[1])
        if n % 128 != 0 or k % 128 != 0:
            raise ValueError(
                f"VisionLinearW8a8LocalLM requires N%128==0 and K%128==0, got ({n}, {k})"
            )
        sc_f32 = (
            (w_f.abs().amax(dim=1).clamp_min(1e-8) / 127.0).numpy().astype(np.float32)
        )
        sc_u32 = sc_f32.view(np.uint32) & np.uint32(0xFFFFE000)
        sc_quant = sc_u32.view(np.float32)
        sc_u64 = sc_u32.astype(np.uint64)
        w_q = (
            torch.round(w_f / torch.from_numpy(sc_quant)[:, None])
            .clamp(-127, 127)
            .to(torch.int8)
        )
        w_nz = (
            w_q.reshape(n // 128, 8, 16, k // 128, 4, 32)
            .permute(0, 3, 4, 1, 2, 5)
            .contiguous()
            .reshape(n // 16, k // 32, 16, 32)
        )
        return w_nz, torch.from_numpy(sc_u64.view(np.int64))

    @staticmethod
    def _port(name: str, dtype: str, shape: tuple[int, ...]) -> dict:
        return {
            "name": name,
            "dtype": dtype,
            "layout": "ND",
            "shape": {"dim": [str(d) for d in shape]},
        }

    def add_input(
        self,
        name: str,
        dtype: str,
        shape: tuple[int, ...],
        tensor: torch.Tensor | None = None,
    ) -> str:
        self.specs[name] = (dtype, tuple(shape))
        raw = (
            None
            if tensor is None
            else tensor.detach().cpu().contiguous().numpy().tobytes()
        )
        self.probe.input(name, dtype, list(shape), raw)
        return name

    def add_op(
        self,
        name: str,
        op_type: str,
        inputs: dict[str, str],
        outputs: dict[str, tuple[str, tuple[int, ...]]],
        attrs: dict | None = None,
    ) -> tuple[str, ...]:
        in_desc = [
            self._port(port, *self.specs[tname]) for port, tname in inputs.items()
        ]
        out_names = {port: f"{name}_{port}" for port in outputs}
        out_desc = [self._port(port, *spec) for port, spec in outputs.items()]
        for port, spec in outputs.items():
            self.specs[out_names[port]] = spec
            self.probe.declare(out_names[port], spec[0], list(spec[1]))
        self.probe.operator(
            {
                "name": name,
                "type": op_type,
                "inputDesc": in_desc,
                "outputDesc": out_desc,
                "attr": attrs or {},
            },
            list(inputs.values()),
            list(out_names.values()),
        )
        self.op_counts[op_type] = self.op_counts.get(op_type, 0) + 1
        return tuple(out_names.values())

    def emit_layer_norm(
        self, name: str, x: str, norm: _KirinLayerNorm, rows: int, dim: int
    ) -> str:
        gamma = self.add_input(
            f"{name}_gamma", "DT_FLOAT", (dim,), norm.weight.to(torch.float32)
        )
        beta = self.add_input(
            f"{name}_beta", "DT_FLOAT", (dim,), norm.bias.to(torch.float32)
        )
        (y,) = self.add_op(
            name,
            "VisionLayerNormLocalLM",
            {"x": x, "gamma": gamma, "beta": beta},
            {"y": ("DT_FLOAT16", (rows, dim))},
            attrs={"epsilon": {"f": float(norm.eps)}},
        )
        return y

    def emit_linear(
        self,
        name: str,
        x: str,
        linear: _KirinLinear,
        out_rows: int,
        add_src: str | None = None,
        group_k: int = 0,
    ) -> str:
        b_name = self.add_input(
            f"{name}_bias",
            "DT_FLOAT",
            (linear.out_features,),
            linear.bias.to(torch.float32),
        )
        if self.w8a8:
            w_nz_i8, w_scale_u64 = self._pack_w8_panel_nz_128(linear.weight)
            w_name = self.add_input(
                f"{name}_w_nz", "DT_INT8", tuple(w_nz_i8.shape), w_nz_i8
            )
            s_name = self.add_input(
                f"{name}_w_scale", "DT_UINT64", (linear.out_features,), w_scale_u64
            )
            in_map = {"x": x, "w_nz": w_name, "w_scale": s_name, "bias": b_name}
            if linear.act_mode == ACT_ADD_SRC:
                if add_src is None:
                    raise ValueError(
                        f"VisionLinearW8a8LocalLM {name} with act_mode=3 requires add_src"
                    )
                in_map["add_src"] = add_src
            (y,) = self.add_op(
                name,
                "VisionLinearW8a8LocalLM",
                in_map,
                {"y": ("DT_FLOAT16", (out_rows, linear.out_features))},
                attrs={
                    "act_mode": {"i": str(int(linear.act_mode))},
                    "row_div": {"i": str(int(linear.row_div))},
                    "group_k": {"i": str(int(group_k))},
                },
            )
            return y

        w_nz = (
            linear.weight_nz
            if linear.weight_nz is not None
            else pack_panel_nz_128(linear.weight)
        )
        w_name = self.add_input(
            f"{name}_w_nz", "DT_FLOAT16", tuple(w_nz.shape), w_nz.to(torch.float16)
        )
        in_map = {"x": x, "w_nz": w_name, "bias": b_name}
        if linear.act_mode == ACT_ADD_SRC:
            if add_src is None:
                raise ValueError(
                    f"VisionLinearLocalLM {name} with act_mode=3 requires add_src"
                )
            in_map["add_src"] = add_src
        (y,) = self.add_op(
            name,
            "VisionLinearLocalLM",
            in_map,
            {"y": ("DT_FLOAT16", (out_rows, linear.out_features))},
            attrs={
                "act_mode": {"i": str(int(linear.act_mode))},
                "row_div": {"i": str(int(linear.row_div))},
            },
        )
        return y

    def emit_block(
        self,
        idx: int,
        x: str,
        blk,
        cos_name: str,
        sin_name: str,
        num_patches: int,
        dim: int,
    ) -> str:
        p = f"b{idx:02d}"
        n1 = self.emit_layer_norm(f"{p}_norm1", x, blk.norm1, num_patches, dim)
        qkv = self.emit_linear(f"{p}_qkv", n1, blk.attn.qkv, num_patches)
        (attn,) = self.add_op(
            f"{p}_attn",
            "VisionRopeAttnLocalLM",
            {"qkv": qkv, "rope_cos": cos_name, "rope_sin": sin_name},
            {"out": ("DT_FLOAT16", (num_patches, dim))},
            attrs={"scale": {"f": float(blk.attn.scaling)}},
        )
        h_mid = self.emit_linear(
            f"{p}_proj", attn, blk.attn.proj, num_patches, add_src=x
        )
        n2 = self.emit_layer_norm(f"{p}_norm2", h_mid, blk.norm2, num_patches, dim)
        mlp_gk = 128 if idx < 6 else 0
        fc1 = self.emit_linear(
            f"{p}_fc1", n2, blk.mlp.linear_fc1, num_patches, group_k=mlp_gk
        )
        return self.emit_linear(
            f"{p}_fc2",
            fc1,
            blk.mlp.linear_fc2,
            num_patches,
            add_src=h_mid,
            group_k=mlp_gk,
        )

    def emit_merger(
        self, x: str, merger, num_patches: int, merged_tokens: int, dim: int
    ) -> str:
        m_norm = self.emit_layer_norm("merger_norm", x, merger.norm, num_patches, dim)
        m_fc1 = self.emit_linear("merger_fc1", m_norm, merger.linear_fc1, merged_tokens)
        return self.emit_linear("merger_fc2", m_fc1, merger.linear_fc2, merged_tokens)


def export_wrapper_epair(
    wrapper: torch.nn.Module,
    epair_dir: Path,
    *,
    target_soc: str = "KirinX90",
    w8a8: bool = False,
) -> tuple[Path, Path]:
    """Export Qwen4 Vision ViT V2 wrapper directly to Kirin X90 EPair JSON + weights."""
    del target_soc
    if isinstance(wrapper, Qwen4VisionWrapper):
        vm = wrapper.vision_model
        cfg = vm.config
        has_patch = True
        has_merger = True
        patch_proj = vm.patch_proj
        static_pos = vm.static_pos_embed
        blocks = vm.blocks
        merger = vm.merger
        rotary_cos = vm.rotary_cos
        rotary_sin = vm.rotary_sin
    elif isinstance(wrapper, Qwen4VisionPart0Wrapper):
        cfg = wrapper.config
        has_patch = True
        has_merger = False
        patch_proj = wrapper.patch_proj
        static_pos = wrapper.static_pos_embed
        blocks = wrapper.blocks
        merger = None
        rotary_cos = wrapper.rotary_cos
        rotary_sin = wrapper.rotary_sin
    elif isinstance(wrapper, Qwen4VisionPart1Wrapper):
        cfg = wrapper.config
        has_patch = False
        has_merger = True
        patch_proj = None
        static_pos = None
        blocks = wrapper.blocks
        merger = wrapper.merger
        rotary_cos = wrapper.rotary_cos
        rotary_sin = wrapper.rotary_sin
    else:
        raise TypeError(f"Unsupported vision wrapper type: {type(wrapper).__name__}")

    num_patches = cfg.grid_h * cfg.grid_w
    merge_area = cfg.spatial_merge_size**2
    if num_patches % merge_area != 0 or num_patches % 4 != 0:
        raise ValueError(
            f"Invalid patch grid ({cfg.grid_h}x{cfg.grid_w}={num_patches})"
        )
    merged_tokens = num_patches // merge_area
    patch_flat = (
        cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size
    )
    dim = cfg.hidden_size

    builder = _VisionNativeEpairBuilder(w8a8=w8a8)
    cos_name = builder.add_input(
        "rotary_cos",
        "DT_FLOAT16",
        (num_patches, cfg.head_dim),
        rotary_cos.to(torch.float16),
    )
    sin_name = builder.add_input(
        "rotary_sin",
        "DT_FLOAT16",
        (num_patches, cfg.head_dim),
        rotary_sin.to(torch.float16),
    )

    if has_patch:
        pixels = builder.add_input(
            "pixel_patches", "DT_FLOAT16", (num_patches, patch_flat), None
        )
        pos_name = builder.add_input(
            "static_pos_embed",
            "DT_FLOAT16",
            (num_patches, dim),
            static_pos.to(torch.float16),
        )
        h = builder.emit_linear(
            "patch_embed", pixels, patch_proj, num_patches, add_src=pos_name
        )
    else:
        h = builder.add_input("hidden_states", "DT_FLOAT16", (num_patches, dim), None)

    for idx, blk in enumerate(blocks):
        h = builder.emit_block(idx, h, blk, cos_name, sin_name, num_patches, dim)

    if has_merger:
        h = builder.emit_merger(h, merger, num_patches, merged_tokens, dim)

    if epair_dir.exists():
        shutil.rmtree(epair_dir)
    epair_dir.parent.mkdir(parents=True, exist_ok=True)
    builder.probe.save(epair_dir, [h])

    graph_json = epair_dir / "prefill_ep_json_with_ascend_ir.json"
    weights_json = epair_dir / "weight_info.json"
    print(
        f"[EXPORT] graph={graph_json} weights={weights_json} "
        f"ops={sum(builder.op_counts.values())} ({builder.op_counts})",
        flush=True,
    )
    return graph_json, weights_json


def _register_vision_kirin_converters() -> None:
    """Register TorchAir GE converters for the 3 Vision ViT V2 fused operators."""
    from torchair import register_fx_node_ge_converter
    from torchair._ge_concrete_graph.compat_ir import ge_op
    from torchair._ge_concrete_graph.ge_converter.converter_utils import (
        Tensor,
        TensorSpec,
    )
    from torchair.ge import attr

    @register_fx_node_ge_converter(
        torch.ops.cann_local_lm.vision_layer_norm_local_lm.default
    )
    def _vision_layer_norm(
        x: Tensor,
        gamma: Tensor,
        beta: Tensor,
        epsilon: float = 1e-6,
        meta_outputs: TensorSpec = None,
    ):
        del meta_outputs
        return ge_op(
            op_type="VisionLayerNormLocalLM",
            inputs={"x": x, "gamma": gamma, "beta": beta},
            outputs=["y"],
            attrs={"epsilon": attr.Float(epsilon)},
        )

    @register_fx_node_ge_converter(
        torch.ops.cann_local_lm.vision_linear_local_lm.default
    )
    def _vision_linear(
        x: Tensor,
        w_nz: Tensor,
        bias: Tensor,
        add_src: Tensor | None = None,
        act_mode: int = ACT_NONE,
        row_div: int = 1,
        meta_outputs: TensorSpec = None,
    ):
        del meta_outputs
        inputs = {"x": x, "w_nz": w_nz, "bias": bias}
        if add_src is not None:
            inputs["add_src"] = add_src
        return ge_op(
            op_type="VisionLinearLocalLM",
            inputs=inputs,
            outputs=["y"],
            attrs={
                "act_mode": attr.Int(act_mode),
                "row_div": attr.Int(row_div),
            },
        )

    @register_fx_node_ge_converter(
        torch.ops.cann_local_lm.vision_rope_attn_local_lm.default
    )
    def _vision_rope_attn(
        qkv: Tensor,
        rope_cos: Tensor,
        rope_sin: Tensor,
        scale: float = 72.0**-0.5,
        meta_outputs: TensorSpec = None,
    ):
        del meta_outputs
        return ge_op(
            op_type="VisionRopeAttnLocalLM",
            inputs={"qkv": qkv, "rope_cos": rope_cos, "rope_sin": rope_sin},
            outputs=["out"],
            attrs={"scale": attr.Float(scale)},
        )


def compile_part(
    compiler: Path,
    cann_env: Path,
    graph_json: Path,
    weights_json: Path,
    part_dir: Path,
    *,
    offline_mode: str,
    ascend_opp_path: Path | None,
    extra_opps: list[Path],
    fusion_switch: Path | None,
) -> Path:
    """Compile exported `.epair` into standalone `<part_dir>/model.omc` + `weight/`."""
    from compiler.epair import compile_epair

    if part_dir.exists():
        shutil.rmtree(part_dir)
    options: list[str] = ["ASCEND_RT_VISIBLE_DEVICES="]
    if offline_mode:
        options.append(f"GE_OFFLINE_MODE={offline_mode}")
    else:
        options.append("CANN_LM_DISABLE_OFFLINE_MODE=1")
    if ascend_opp_path is not None:
        options.append(f"ASCEND_OPP_PATH={ascend_opp_path}")
    if fusion_switch is not None:
        options.append(f"GE_FUSION_SWITCH_FILE={fusion_switch}")

    omc_path = compile_epair(
        compiler,
        cann_env,
        graph_json,
        weights_json,
        part_dir,
        opp=extra_opps,
        options=options,
    )
    raw = omc_path.read_bytes()
    aicpu_tf = raw.count(b"aicpu_tf_kernel")
    aicpu_ascend = raw.count(b"aicpu_ascend_kernel")
    aicpu_so = raw.count(b"libcpu_kernels.so")
    forbidden = (
        "StridedSlice",
        "GatherV2",
        "ConcatD",
        "BatchMatMul",
        "TransData",
        "Send",
        "Recv",
    )
    counts = {op: raw.count(op.encode()) for op in forbidden}
    empty_stubs, total_tasks = _count_empty_stub_tasks(raw)
    print(
        f"[COMPILED] {omc_path} ({len(raw)} B, tasks={total_tasks}, "
        f"aicpu_tf={aicpu_tf}, aicpu_ascend={aicpu_ascend}, "
        f"ops={counts}, empty_stub={empty_stubs})",
        flush=True,
    )
    if aicpu_tf != 0 or aicpu_ascend != 0 or aicpu_so != 0:
        raise RuntimeError(
            f"Compiled ViT contains AICPU fallbacks "
            f"(tf={aicpu_tf}, ascend={aicpu_ascend}, libcpu={aicpu_so}): {omc_path}"
        )
    if any(counts.values()):
        raise RuntimeError(f"Compiled ViT contains forbidden ops {counts}: {omc_path}")
    if empty_stubs != 0:
        raise RuntimeError(
            f"Compiled ViT contains {empty_stubs}/{total_tasks} kernel tasks with empty stub_func: {omc_path}"
        )
    return omc_path


def _count_empty_stub_tasks(omc_bytes: bytes) -> tuple[int, int]:
    """Parse OMC partition 2 (`ModelTaskDef`) and count kernel tasks missing `stub_func`."""
    if len(omc_bytes) < 260 or omc_bytes[:4] != b"IMOD":
        return 0, 0
    num_parts = struct.unpack_from("<I", omc_bytes, 256)[0]
    data_base = 260 + num_parts * 12
    p2 = b""
    for i in range(num_parts):
        ptype, poff, psize = struct.unpack_from("<III", omc_bytes, 260 + i * 12)
        if ptype == 2 and psize > 0:
            p2 = omc_bytes[data_base + poff : data_base + poff + psize]
            break
    if not p2:
        return 0, 0

    if p2.startswith(struct.pack("<I", 0xABCDABCD)):
        section, length = struct.unpack_from("<II", p2, 32)
        if section != 1 or length <= 8 or length > len(p2) - 32:
            raise ValueError("Invalid mobile task section")
        p2 = p2[40 : 32 + length]

    def _read_varint(buf: bytes, idx: int) -> tuple[int, int]:
        res, shift = 0, 0
        while True:
            byte = buf[idx]
            idx += 1
            res |= (byte & 0x7F) << shift
            if not (byte & 0x80):
                return res, idx
            shift += 7

    def _parse_fields(buf: bytes) -> list[tuple[int, int, int | bytes]]:
        idx, end = 0, len(buf)
        out: list[tuple[int, int, int | bytes]] = []
        while idx < end:
            tag, idx = _read_varint(buf, idx)
            fn, wt = tag >> 3, tag & 7
            if wt == 0:
                val, idx = _read_varint(buf, idx)
            elif wt == 1:
                val = buf[idx : idx + 8]
                idx += 8
            elif wt == 2:
                ln, idx = _read_varint(buf, idx)
                val = buf[idx : idx + ln]
                idx += ln
            elif wt == 5:
                val = buf[idx : idx + 4]
                idx += 4
            else:
                break
            out.append((fn, wt, val))
        return out

    tasks = [
        val
        for fn, wt, val in _parse_fields(p2)
        if fn == 10 and wt == 2 and isinstance(val, bytes)
    ]
    if not tasks:
        raise ValueError("Missing kernel task records")
    empty = 0
    for tbytes in tasks:
        kdef = next(
            (
                v
                for f, w, v in _parse_fields(tbytes)
                if f == 20 and w == 2 and isinstance(v, bytes)
            ),
            b"",
        )
        if not kdef:
            continue
        stub = next(
            (
                v
                for f, w, v in _parse_fields(kdef)
                if f == 10 and w == 2 and isinstance(v, bytes)
            ),
            b"",
        )
        if not stub:
            empty += 1
    return empty, len(tasks)


def _resolve_cann_env(arg_env: Path | None) -> Path | None:
    if arg_env is not None:
        return arg_env
    ascend = os.environ.get("ASCEND_HOME_PATH", "")
    if ascend:
        cand = Path(ascend) / "set_env.sh"
        if cand.is_file():
            return cand
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Export and compile Qwen4 ViT V2 to standalone Kirin X90 OMC."
    )
    ap.add_argument(
        "--hf-model-dir",
        type=Path,
        required=True,
        help="HF checkpoint directory containing config.json and model.visual.* safetensors",
    )
    ap.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for vision artifacts",
    )
    ap.add_argument("--grid-h", type=int, default=24)
    ap.add_argument("--grid-w", type=int, default=24)
    ap.add_argument(
        "--split",
        action="store_true",
        help="Export 2-part single-stream vision_0 + vision_1",
    )
    ap.add_argument(
        "--split-idx",
        type=int,
        default=14,
        help="Layer split index when --split is enabled",
    )
    ap.add_argument("--verify-cos-threshold", type=float, default=0.9999)
    ap.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify parity only without exporting or compiling",
    )
    ap.add_argument(
        "--skip-compile",
        action="store_true",
        help="Export EPair only without invoking GE compiler",
    )
    ap.add_argument(
        "--compiler",
        type=Path,
        default=None,
        help="Path to cann_lm_compile or kinfer_ge_compile",
    )
    ap.add_argument(
        "--cann-env", type=Path, default=None, help="Path to Ascend set_env.sh"
    )
    ap.add_argument(
        "--offline-mode",
        default="",
        help='Value for GE_OFFLINE_MODE (default "" for mobile kinfer_ge_compile; use "40" for mainline GE)',
    )
    ap.add_argument(
        "--ascend-opp-path",
        type=Path,
        default=None,
        help="Override ASCEND_OPP_PATH for Kirin X90 GE compile",
    )
    ap.add_argument("--extra-opp", type=Path, action="append", default=[])
    ap.add_argument("--fusion-switch", type=Path, default=None)
    ap.add_argument(
        "--omc-name",
        default="vision.omc",
        help="Standalone OMC filename when --split is not set",
    )
    ap.add_argument(
        "--w8a8",
        action="store_true",
        help="Quantize all 111 ViT linear layers to W8A8 (VisionLinearW8a8LocalLM)",
    )
    args = ap.parse_args(argv)

    vcfg, state = load_hf_visual_state(args.hf_model_dir)
    vcfg.grid_h = args.grid_h
    vcfg.grid_w = args.grid_w

    split_idx = args.split_idx if args.split else None
    model, cos = verify_vision_parity(
        vcfg,
        state,
        cos_threshold=args.verify_cos_threshold,
        split_idx=split_idx,
    )
    if args.verify_only:
        return 0

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    num_patches = vcfg.grid_h * vcfg.grid_w
    patch_flat = (
        vcfg.in_channels * vcfg.temporal_patch_size * vcfg.patch_size * vcfg.patch_size
    )
    merged_tokens = num_patches // (vcfg.spatial_merge_size**2)

    parts: list[tuple[str, torch.nn.Module]]
    if args.split:
        parts = [
            (
                "vision_0",
                Qwen4VisionPart0Wrapper(model, split_idx=args.split_idx).eval(),
            ),
            (
                "vision_1",
                Qwen4VisionPart1Wrapper(model, split_idx=args.split_idx).eval(),
            ),
        ]
    else:
        parts = [("vision", Qwen4VisionWrapper(model).eval())]

    exported: list[tuple[str, Path, Path]] = []
    for name, wrapper in parts:
        ep_dir = out_dir / f"epair_{name}"
        g_json, w_json = export_wrapper_epair(wrapper, ep_dir, w8a8=args.w8a8)
        exported.append((name, g_json, w_json))

    meta = {
        "model_type": "qwen4_vision",
        "vit_version": 2,
        "grid_h": vcfg.grid_h,
        "grid_w": vcfg.grid_w,
        "patch_size": vcfg.patch_size,
        "spatial_merge_size": vcfg.spatial_merge_size,
        "temporal_patch_size": vcfg.temporal_patch_size,
        "in_channels": vcfg.in_channels,
        "out_hidden_size": vcfg.out_hidden_size,
        "num_patches": num_patches,
        "num_merged_tokens": merged_tokens,
        "input_name": "pixel_patches",
        "input_shape": [num_patches, patch_flat],
        "output_shape": [merged_tokens, vcfg.out_hidden_size],
        "input_bytes": num_patches * patch_flat * 2,
        "output_bytes": merged_tokens * vcfg.out_hidden_size * 2,
        "dtype": "float16",
        "quant": "w8a8" if args.w8a8 else "fp16",
        "split": bool(args.split),
        "split_idx": split_idx,
        "parity_cosine": cos,
    }
    (out_dir / "vision_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )

    if args.skip_compile:
        return 0

    if args.compiler is None:
        raise RuntimeError("Missing --compiler (set --compiler or pass --skip-compile)")
    cann_env = _resolve_cann_env(args.cann_env)
    if cann_env is None or not cann_env.is_file():
        raise RuntimeError("Missing --cann-env (or ASCEND_HOME_PATH/set_env.sh)")

    for name, g_json, w_json in exported:
        omc = compile_part(
            args.compiler,
            cann_env,
            g_json,
            w_json,
            out_dir / name,
            offline_mode=args.offline_mode,
            ascend_opp_path=args.ascend_opp_path,
            extra_opps=args.extra_opp,
            fusion_switch=args.fusion_switch,
        )
        if not args.split:
            target_omc = out_dir / args.omc_name
            shutil.copyfile(omc, target_omc)
            src_weight = omc.parent / "weight"
            if src_weight.is_dir():
                dst_weight = out_dir / "weight"
                if dst_weight.exists():
                    shutil.rmtree(dst_weight)
                dst_weight.mkdir(parents=True, exist_ok=True)
                for wf in src_weight.iterdir():
                    if wf.is_file() and wf.suffix == ".weight":
                        dst_wf = dst_weight / wf.name
                        try:
                            os.link(wf, dst_wf)
                        except OSError:
                            shutil.copy2(wf, dst_wf)
            print(f"[READY] standalone {args.omc_name} -> {target_omc}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
