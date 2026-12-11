# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Export the three Gemma4 mm methods (vision_encode/mm_prefill/mm_decode).

Canvas modes:

- ``native`` (default, Qwen-style dynamic form): the processor's native
  aspect-preserving path (resize within the 2520-patch budget + tail
  padding); NO image stretching. The valid soft-token count K varies per
  image (K = valid_patches // 9, prefix slots [0, K)); the host precomputes
  ``slot_indices = arange(K)`` and the in-graph strip is a backed gather,
  so K is a declared dynamic dim riding the slot_indices input length.
- ``fixed`` (legacy): host stretches the image to exactly fill a zero-padding
  grid; K is constantly 280 and the vision graph is fully static.

Two-pass convention (same as the Qwen path):

- CPU pass (default): exports the PT2 programs and dumps the deterministic
  input bins. The vendored model calls npu-only eager kernels
  (npu_rms_norm/fused_rope/FIA), so eager parity gates are skipped and
  ``image_embeds`` is synthesized for tracing (input values never enter the
  graph).
- NPU pass (``--skip-export --device npu:0``): runs the parity gates
  (gate0 vision surgery, gate1 concat-vs-masked_scatter, state handoff) and
  re-dumps every bin with real numerics for on-device verification.

``--demo-image`` builds the bins from a real image through the HF processor
(native mode: raw image, aspect preserved), so the NPU validate replay is a
true end-to-end run.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from . import vision as vision_export


def _chat_text(processor, question: str) -> str:
    return processor.apply_chat_template(
        [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": question}],
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
    )


def _split_prompt(input_ids, image_token_id: int, k_img: int):
    pads = (input_ids[0] == image_token_id).nonzero().flatten()
    if pads.numel() != k_img or int(pads[-1] - pads[0]) != k_img - 1:
        raise SystemExit(f"expected {k_img} contiguous image pads, got {pads.numel()}")
    start = int(pads[0])
    prompt_before = input_ids[:, :start].contiguous()
    prompt_after = input_ids[:, start + k_img :].contiguous()
    if prompt_before.shape[1] < 1 or prompt_after.shape[1] < 1:
        raise SystemExit("demo prompt has an empty text segment")
    return prompt_before, prompt_after


def _demo_image_inputs_native(args, image_token_id: int):
    """Native-path demo inputs: raw image, aspect preserved, tail padding."""
    from PIL import Image
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(
        str(args.model_path), local_files_only=True
    )
    image = Image.open(args.demo_image).convert("RGB")
    out = processor(
        text=[_chat_text(processor, "Describe this image briefly.")],
        images=[image],
        return_tensors="pt",
    )
    pixel_values = out["pixel_values"]
    position_ids = out["image_position_ids"]
    slot_indices = vision_export.compute_slot_indices(position_ids)
    k_img = int(slot_indices.shape[0])
    prompt_before, prompt_after = _split_prompt(out["input_ids"], image_token_id, k_img)
    return pixel_values, position_ids, slot_indices, prompt_before, prompt_after, k_img


def _demo_image_inputs_fixed(args, grid, image_token_id: int):
    """Legacy fixed-canvas demo inputs: stretch to the exact zero-pad grid."""
    from PIL import Image
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(
        str(args.model_path), local_files_only=True
    )
    image = Image.open(args.demo_image).convert("RGB")
    width, height = vision_export.canvas_pixel_size(grid)
    image = image.resize((width, height), Image.Resampling.BICUBIC)
    out = processor(
        text=[_chat_text(processor, "Describe this image briefly.")],
        images=[image],
        return_tensors="pt",
    )
    pixel_values = out["pixel_values"]
    position_ids = out["image_position_ids"]
    if int((position_ids == -1).all(dim=-1).sum()) != 0:
        raise SystemExit("demo image did not fill the canvas (padding present)")
    k_img = vision_export.VISION_NUM_SOFT_TOKENS
    prompt_before, prompt_after = _split_prompt(out["input_ids"], image_token_id, k_img)
    slot_indices = torch.arange(k_img, dtype=torch.long)
    return pixel_values, position_ids, slot_indices, prompt_before, prompt_after, k_img


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path(
            os.environ.get("MODEL_PATH", "/mnt/workspace/models/gemma-4-E2B-it")
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("OUTPUT_DIR", "/tmp/gemma4_mm_pt2")),
    )
    parser.add_argument(
        "--max-seq-len", type=int, default=int(os.environ.get("MAX_SEQ_LEN", "2048"))
    )
    parser.add_argument(
        "--trace-seq-len", type=int, default=int(os.environ.get("PREFILL_SEQ_LEN", "8"))
    )
    parser.add_argument("--device", default=os.environ.get("DEVICE", "cpu"))
    parser.add_argument(
        "--dtype",
        choices=("bf16", "fp32"),
        default=os.environ.get("EXPORT_DTYPE", "bf16"),
        help="compute dtype of the exported chain (fp32 for noise-band experiments)",
    )
    parser.add_argument(
        "--canvas-mode",
        choices=("native", "fixed"),
        default=os.environ.get("VISION_CANVAS_MODE", "native"),
        help="native: processor aspect-preserving path, dynamic K (default); "
        "fixed: legacy stretched zero-padding canvas, static K=280",
    )
    parser.add_argument(
        "--trace-grid",
        default=os.environ.get("VISION_TRACE_GRID", "54x42"),
        help="native mode: COLSxROWS valid grid for synthesized trace inputs "
        "(sides multiples of 3, product <= 2520; 54x42 -> K=252)",
    )
    parser.add_argument(
        "--canvas-grid",
        default=os.environ.get("VISION_CANVAS_GRID", "60x42"),
        help="fixed mode: COLSxROWS zero-padding grid over the 2520 canvas",
    )
    parser.add_argument(
        "--demo-image",
        type=Path,
        default=None,
        help="build bins from a real image via the HF processor (both passes "
        "must use the same image; deterministic; native mode does NOT resize)",
    )
    parser.add_argument(
        "--skip-export",
        action="store_true",
        help="run parity gates and dump reference bins only (no PT2 export); "
        "use on NPU where the eager kernels live, keeping export on CPU",
    )
    parser.add_argument(
        "--scatter-n-max",
        type=int,
        default=8,
        help="max image count a scatter prefill must accept: the K dim of the "
        "scatter prefill is declared as k_max * scatter_n_max so multi-image "
        "cases (SigmaK up to N images x k_max) fit in one artifact.",
    )
    parser.add_argument(
        "--with-scatter-prefill",
        action="store_true",
        help="also export mm_prefill_scatter.pt2 (scatter dynamic-N fusion, the "
        "formal multimodal contract; device-gated bitwise vs the concat wrapper "
        "at N=1)",
    )
    parser.add_argument(
        "--with-audio",
        action="store_true",
        help="also export audio_encode.pt2 (fixed 750-frame window, dynamic "
        "K_a; device-gated bitwise vs the pristine audio tower)",
    )
    args = parser.parse_args()

    from examples.auto import AutoConfig, AutoModelForCausalLM
    from examples.common.export import (
        dump_tensors,
        op_counts_from_timings,
        random_prompt_ids,
        save_pt2,
    )

    from . import adapter
    from .mm import (
        copy_cache_states,
        Gemma4MmPrefillWrapper,
        masked_scatter_prefill_reference,
    )

    device = torch.device(args.device)
    if device.type == "npu":
        import torch_npu  # noqa: F401

        torch.npu.set_device(device)
    if not args.skip_export and device.type != "cpu":
        raise SystemExit(
            "PT2 export must run on CPU; pass --skip-export with --device npu:* for parity gates"
        )
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    args.output_dir.mkdir(parents=True, exist_ok=True)
    timings: dict = {}
    started = time.perf_counter()

    native = args.canvas_mode == "native"
    k_max = vision_export.VISION_NUM_SOFT_TOKENS

    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model_path,
            dtype=dtype,
            local_files_only=True,
            low_cpu_mem_usage=True,
            strict=True,
            attn_implementation="eager",
        )
        .to(device)
        .eval()
    )
    model.requires_grad_(False)
    full_config = AutoConfig.from_pretrained(str(args.model_path))
    image_token_id = full_config.image_token_id
    text_config = model.config.get_text_config(decoder=True)
    vocab_size = model.get_input_embeddings().weight.shape[0]
    timings["model_load_s"] = time.perf_counter() - started

    # --- vision side (surgery wrapper, real weights) ---
    tower, embedder, _ = vision_export.load_vision_parts(args.model_path, dtype=dtype)
    wrapper_cls = (
        vision_export.Gemma4DynamicVisionEncodeWrapper
        if native
        else vision_export.Gemma4VisionEncodeWrapper
    )
    vision_wrapper = wrapper_cls(tower, embedder).eval().to(device)
    generator = torch.Generator().manual_seed(0)
    if args.demo_image is not None:
        demo = (
            _demo_image_inputs_native(args, image_token_id)
            if native
            else _demo_image_inputs_fixed(
                args, vision_export.parse_canvas_grid(args.canvas_grid), image_token_id
            )
        )
        pixel_values, position_ids, slot_indices, prompt_before, prompt_after, k_img = (
            demo
        )
        trace_len = prompt_before.shape[1]
    else:
        pixel_values = torch.randn(
            (1, vision_export.VISION_NUM_PATCHES, vision_export.VISION_PATCH_DIM),
            dtype=torch.float32,
            generator=generator,
        )
        if native:
            cols, rows = (int(v) for v in args.trace_grid.lower().split("x"))
            position_ids = vision_export.make_native_position_ids((cols, rows))
            slot_indices = vision_export.compute_slot_indices(position_ids)
            k_img = int(slot_indices.shape[0])
        else:
            grid = vision_export.parse_canvas_grid(args.canvas_grid)
            position_ids = vision_export.make_full_grid_position_ids(grid)
            slot_indices = torch.arange(k_max, dtype=torch.long)
            k_img = k_max
        trace_len = args.trace_seq_len
        prompt_before = random_prompt_ids(
            (1, trace_len), vocab_size, image_token_id, generator
        )
        prompt_after = random_prompt_ids(
            (1, trace_len), vocab_size, image_token_id, generator
        )

    # The vision tower calls npu-only eager kernels (npu_rms_norm), so real
    # image_embeds exist on NPU only; CPU export traces with synthesized
    # values (placeholder inputs never enter the graph).
    text_eager = device.type != "cpu"
    gate0_bitwise = None
    if text_eager:
        with torch.no_grad():
            original = tower(
                pixel_values=pixel_values.to(device),
                pixel_position_ids=position_ids.to(device),
            ).last_hidden_state
            reference_embeds = embedder(inputs_embeds=original)
            wrapper_args = (
                (
                    pixel_values.to(device),
                    position_ids.to(device),
                    slot_indices.to(device),
                )
                if native
                else (pixel_values.to(device), position_ids.to(device))
            )
            image_embeds = vision_wrapper(*wrapper_args).cpu()
        gate0_bitwise = torch.equal(reference_embeds.cpu(), image_embeds)
        print(f"[gate0] vision surgery vs original forward: bitwise={gate0_bitwise}")
        if not gate0_bitwise:
            raise SystemExit("E3 vision surgery parity failed")
    else:
        image_embeds = torch.randn(
            (k_img, text_config.hidden_size), dtype=dtype, generator=generator
        )
        print(
            "[gate0] SKIPPED on cpu (vision tower has npu-only eager kernels); "
            "rerun with --device npu:0 for the parity gate"
        )
    assert image_embeds.shape == (k_img, text_config.hidden_size)
    # Host-constructed PLE lookup ids for the image slots (all pad_token_id).
    # Keeping this out of the graph avoids an aten.full with symbolic shape
    # under dynamic K (constant-folded away under static K); host-side data
    # construction is always legal (A2).
    image_ids = torch.full((1, k_img), text_config.pad_token_id, dtype=torch.long)

    # --- host-side multimodal layout (A2 pattern) ---
    full_ids = torch.cat(
        [
            prompt_before,
            torch.full((1, k_img), image_token_id, dtype=torch.long),
            prompt_after,
        ],
        dim=1,
    )
    seq_total = full_ids.shape[1]
    positions = torch.arange(seq_total, dtype=torch.long).unsqueeze(0)
    window = (
        getattr(text_config, "sliding_window", None)
        if "sliding_attention" in sorted(set(text_config.layer_types))
        else None
    )
    sliding_mask = adapter.build_mask(
        seq_total, args.max_seq_len, window, device=device, dtype=dtype
    )
    full_mask = adapter.build_mask(
        seq_total, args.max_seq_len, None, device=device, dtype=dtype
    )

    # --- gate 1: concat fusion == masked_scatter fusion (bitwise) ---
    prefill_wrapper = Gemma4MmPrefillWrapper(
        model,
        adapter.create_cache(
            model.config, max_seq_len=args.max_seq_len, device=device, dtype=dtype
        ),
    ).eval()
    prefill_bitwise = None
    reference_logits = None
    concat_logits = None
    if text_eager:
        reference_cache = adapter.create_cache(
            model.config, max_seq_len=args.max_seq_len, device=device, dtype=dtype
        )
        with torch.no_grad():
            reference_logits = masked_scatter_prefill_reference(
                model,
                reference_cache,
                full_ids.to(device),
                image_embeds.to(device),
                positions.to(device),
                sliding_mask,
                full_mask,
                image_token_id,
                text_config.pad_token_id,
                prefill_wrapper.layer_types,
            )
            concat_logits = prefill_wrapper(
                prompt_before.to(device),
                image_embeds.to(device),
                prompt_after.to(device),
                positions.to(device),
                sliding_mask,
                full_mask,
                image_ids.to(device),
            )
        prefill_bitwise = torch.equal(reference_logits, concat_logits)
        cosine = torch.nn.functional.cosine_similarity(
            reference_logits.float().flatten(), concat_logits.float().flatten(), dim=0
        ).item()
        print(
            f"[gate1] concat-vs-masked_scatter prefill: bitwise={prefill_bitwise} "
            f"cosine={cosine:.8f}"
        )
        if not prefill_bitwise:
            raise SystemExit("E4 fusion parity failed")
    else:
        print(
            "[gate1] SKIPPED on cpu (text model has npu-only eager kernels); "
            "rerun with --device npu:0 for the parity gate"
        )

    # --- exports (CPU stage-A pattern; skipped in parity-only mode) ---
    max_seg = (args.max_seq_len - k_max) // 2
    if not args.skip_export:
        vision_inputs = {
            "pixel_values": pixel_values,
            "image_position_ids": position_ids,
        }
        vision_dyn = None
        if native:
            vision_inputs["slot_indices"] = slot_indices
            vision_dyn = {
                "pixel_values": None,
                "image_position_ids": None,
                "slot_indices": {
                    0: torch.export.Dim("num_soft_tokens", min=1, max=k_max)
                },
            }
        save_pt2(
            vision_wrapper,
            vision_inputs,
            args.output_dir / "vision_encode.pt2",
            vision_dyn,
            timings=timings.setdefault("vision_encode", {}),
        )

    s1 = torch.export.Dim("prompt_before_len", min=1, max=max_seg)
    s2 = torch.export.Dim("prompt_after_len", min=1, max=max_seg)
    # S_total = S1+S2+K is a multi-symbol expression: declare it as an
    # independent bounded Dim; the in-graph rotary/mask broadcasts record the
    # equality as deferred runtime asserts, and the runner supplies consistent
    # dims by construction (A2/A3). Range budget: s1max+s2max+kmax ==
    # max_seq_len (max_seg derived above).
    s_total = torch.export.Dim("seq_total", min=3, max=args.max_seq_len)
    if not args.skip_export and not args.with_scatter_prefill:
        prefill_dyn = {
            "prompt_before": {1: s1},
            "image_embeds": None,
            "prompt_after": {1: s2},
            "positions": {1: s_total},
            "sliding_mask": {2: s_total},
            "full_mask": {2: s_total},
            "image_ids": None,
        }
        if native:
            # One Dim object ties the image-slot count across both inputs.
            k_dim = torch.export.Dim("image_tokens_prefill", min=1, max=k_max)
            prefill_dyn["image_embeds"] = {0: k_dim}
            prefill_dyn["image_ids"] = {1: k_dim}
        save_pt2(
            prefill_wrapper,
            {
                "prompt_before": prompt_before,
                "image_embeds": image_embeds,
                "prompt_after": prompt_after,
                "positions": positions,
                "sliding_mask": sliding_mask.cpu(),
                "full_mask": full_mask.cpu(),
                "image_ids": image_ids,
            },
            args.output_dir / "mm_prefill.pt2",
            prefill_dyn,
            timings=timings.setdefault("mm_prefill", {}),
        )

    # mm_decode reuses the text ExportWrapper unchanged: the Gemma4 decode
    # contract (input_ids, cache_position; sequential positions derived in
    # graph; no masks) is exactly the text decode contract.
    decode_wrapper = adapter.ExportWrapper(
        model,
        adapter.create_cache(
            model.config, max_seq_len=args.max_seq_len, device=device, dtype=dtype
        ),
    ).eval()
    decode_token = random_prompt_ids((1, 1), vocab_size, image_token_id, generator)
    decode_cache_position = torch.tensor([seq_total], dtype=torch.long)
    decode_logits = None
    if text_eager:
        copied = copy_cache_states(prefill_wrapper.cache, decode_wrapper.cache)
        print(f"[gate1] state handoff prefill->decode: copied {copied} buffers")
        with torch.no_grad():
            decode_logits = decode_wrapper(
                decode_token.to(device), decode_cache_position.to(device)
            )
    if not args.skip_export:
        save_pt2(
            decode_wrapper,
            {
                "input_ids": decode_token,
                "cache_position": decode_cache_position.to(device),
            },
            args.output_dir / "mm_decode.pt2",
            timings=timings.setdefault("mm_decode", {}),
        )

    # --- scatter 动态 N prefill（正式多模态融合契约，多图册 §2.4）---
    scatter_full_ids = torch.cat(
        [
            prompt_before,
            torch.full((1, k_img), text_config.pad_token_id, dtype=torch.long),
            prompt_after,
        ],
        dim=1,
    )
    scatter_pos = torch.arange(
        prompt_before.shape[1], prompt_before.shape[1] + k_img, dtype=torch.long
    )
    scatter_logits = None
    if args.with_scatter_prefill:
        from .mm import Gemma4ScatterPrefillWrapper

        scatter_wrapper = Gemma4ScatterPrefillWrapper(
            model,
            adapter.create_cache(
                model.config, max_seq_len=args.max_seq_len, device=device, dtype=dtype
            ),
        ).eval()
        if text_eager:
            with torch.no_grad():
                scatter_logits = scatter_wrapper(
                    scatter_full_ids.to(device),
                    scatter_pos.to(device),
                    image_embeds.to(device),
                    positions.to(device),
                    sliding_mask,
                    full_mask,
                )
            scatter_bitwise = torch.equal(concat_logits, scatter_logits)
            print(
                f"[gate1s] scatter-vs-concat prefill (N=1): bitwise={scatter_bitwise}"
            )
            if not scatter_bitwise:
                raise SystemExit("scatter fusion parity failed")
        else:
            print("[gate1s] SKIPPED on cpu (npu-only eager kernels)")
        if not args.skip_export:
            s_dim_sc = torch.export.Dim(
                "seq_total_scatter", min=3, max=args.max_seq_len
            )
            k_scatter_max = min(k_max * args.scatter_n_max, args.max_seq_len - 2)
            k_dim_sc = torch.export.Dim("k_tokens_scatter", min=1, max=k_scatter_max)
            save_pt2(
                scatter_wrapper,
                {
                    "full_ids": scatter_full_ids,
                    "pos": scatter_pos,
                    "image_embeds": image_embeds,
                    "positions": positions,
                    "sliding_mask": sliding_mask.cpu(),
                    "full_mask": full_mask.cpu(),
                },
                args.output_dir / "mm_prefill_scatter.pt2",
                {
                    "full_ids": {1: s_dim_sc},
                    "pos": {0: k_dim_sc},
                    "image_embeds": {0: k_dim_sc},
                    "positions": {1: s_dim_sc},
                    "sliding_mask": {2: s_dim_sc},
                    "full_mask": {2: s_dim_sc},
                },
                timings=timings.setdefault("mm_prefill_scatter", {}),
            )

    # --- audio_encode（REQ-MM-03：定长窗、动态 K_a、SUR-AU 手术）---
    audio_mel = audio_fmask = audio_slots = audio_expected = None
    if args.with_audio:
        import copy as _copy

        from .audio import (
            apply_audio_export_surgery,
            AUDIO_FRAMES,
            AUDIO_KA_MAX,
            AUDIO_MEL,
            AudioEncodeWrapper,
            build_audio_mask,
            load_audio_parts,
        )

        audio_gen = torch.Generator().manual_seed(7)
        audio_mel = torch.randn(
            (1, AUDIO_FRAMES, AUDIO_MEL), dtype=torch.float32, generator=audio_gen
        )
        audio_fmask = torch.ones((1, AUDIO_FRAMES), dtype=torch.bool)
        audio_slots = torch.arange(150, dtype=torch.long)  # 区间内部通用 trace 值

        tower, audio_embedder, _ = load_audio_parts(args.model_path, dtype)
        audio_mask_const = build_audio_mask(
            tower, audio_fmask, torch.device("cpu"), dtype
        )
        audio_ref = None
        if text_eager:
            tower_ref = _copy.deepcopy(tower).to(device)
            embedder_ref = _copy.deepcopy(audio_embedder).to(device)
            with torch.no_grad():
                orig = tower_ref(
                    input_features=audio_mel.to(device),
                    attention_mask=audio_fmask.to(device),
                )
                # 原始路径：布尔索引去留白（值→结构，仅 eager 合法）
                audio_ref = embedder_ref(
                    inputs_embeds=orig.last_hidden_state[orig.attention_mask]
                )
        apply_audio_export_surgery(tower)
        audio_wrapper = AudioEncodeWrapper(
            tower, audio_embedder, audio_mask_const
        ).eval()
        if text_eager:
            audio_wrapper = audio_wrapper.to(device)
            with torch.no_grad():
                audio_out = audio_wrapper(
                    audio_mel.to(device),
                    audio_fmask.to(device),
                    audio_slots.to(device),
                )
            # 前缀协议：wrapper gather 前 150 行，参照为全部有效行
            audio_gate = torch.equal(audio_ref[: audio_out.shape[0]], audio_out)
            audio_cos = torch.nn.functional.cosine_similarity(
                audio_ref[: audio_out.shape[0]].float().flatten(),
                audio_out.float().flatten(),
                dim=0,
            ).item()
            print(
                f"[gate-audio] surgery-vs-original: bitwise={audio_gate} "
                f"cosine={audio_cos:.8f}"
            )
            if not audio_gate and audio_cos < 0.9999:
                raise SystemExit("audio surgery gate failed")
            # G0b 官方参照：surgery wrapper vs 官方 transformers 音频塔
            # （独立参照——surgery-vs-original 是自洽对比，无法发现
            # ④接口语义错配类错误，见 audio.md §2.3 第 5 行）。
            # 官方塔走默认 sdpa 掩码分派（其原生消费语义）。
            from safetensors import safe_open
            from transformers import AutoConfig as _StockAutoConfig
            from transformers.models.gemma4.modeling_gemma4 import (
                Gemma4AudioModel as _StockAudioTower,
                Gemma4MultimodalEmbedder as _StockEmbedder,
            )

            stock_full_cfg = _StockAutoConfig.from_pretrained(
                args.model_path, local_files_only=True
            )
            stock_acfg = stock_full_cfg.audio_config
            stock_acfg._attn_implementation = "sdpa"
            stock_tower = _StockAudioTower(stock_acfg).eval()
            stock_embed = _StockEmbedder(stock_acfg, stock_full_cfg.text_config).eval()
            stock_tower_state, stock_embed_state = {}, {}
            for sfile in sorted(Path(args.model_path).glob("*.safetensors*")):
                if sfile.name.endswith(".json"):
                    continue
                with safe_open(str(sfile), framework="pt") as shandle:
                    for skey in shandle.keys():
                        if skey.startswith("model.audio_tower."):
                            stock_tower_state[
                                skey.removeprefix("model.audio_tower.")
                            ] = shandle.get_tensor(skey)
                        elif skey.startswith("model.embed_audio."):
                            stock_embed_state[
                                skey.removeprefix("model.embed_audio.")
                            ] = shandle.get_tensor(skey)
            for smod, sstate, sname in (
                (stock_tower, stock_tower_state, "stock tower"),
                (stock_embed, stock_embed_state, "stock embedder"),
            ):
                smissing, sunexpected = smod.load_state_dict(sstate, strict=False)
                sreal = [
                    k
                    for k in smissing
                    if "inv_freq" not in k
                    and "inv_timescales" not in k
                    and not k.endswith(".ones")
                    and "softcap" not in k
                ]
                if sreal or sunexpected:
                    raise SystemExit(
                        f"audio {sname} load mismatch: {sreal} {sunexpected}"
                    )
            stock_tower = stock_tower.to(dtype).to(device)
            stock_embed = stock_embed.to(dtype).to(device)
            with torch.no_grad():
                stock_out = stock_tower(
                    audio_mel.to(device),
                    audio_fmask.to(device),
                    return_dict=True,
                )
                stock_feats = stock_embed(inputs_embeds=stock_out.last_hidden_state)
                stock_ref = stock_feats[stock_out.attention_mask]
            stock_cos = torch.nn.functional.cosine_similarity(
                stock_ref[: audio_out.shape[0]].float().flatten(),
                audio_out.float().flatten(),
                dim=0,
            ).item()
            print(f"[gate-audio-stock] surgery-vs-official: cosine={stock_cos:.8f}")
            if stock_cos < 0.9998:
                raise SystemExit(
                    f"audio official-reference gate failed: cosine={stock_cos:.8f}"
                )
            audio_expected = audio_out.cpu()
        else:
            print("[gate-audio] SKIPPED on cpu (npu-only eager kernels)")
        if not args.skip_export:
            ka_dim = torch.export.Dim("num_audio_tokens", min=1, max=AUDIO_KA_MAX)
            save_pt2(
                audio_wrapper,
                {
                    "input_features": audio_mel,
                    "input_features_mask": audio_fmask,
                    "slot_indices": audio_slots,
                },
                args.output_dir / "audio_encode.pt2",
                {
                    "input_features": None,
                    "input_features_mask": None,
                    "slot_indices": {0: ka_dim},
                },
                timings=timings.setdefault("audio_encode", {}),
            )

    # --- reference bins for on-device verification ---
    bins = args.output_dir / "bins"
    bin_map = {
        "vision_pixel_values.bin": pixel_values,
        "vision_position_ids.bin": position_ids,
        "vision_slot_indices.bin": slot_indices if native else None,
        "vision_expected.bin": image_embeds if text_eager else None,
        "prefill_prompt_before.bin": prompt_before,
        "prefill_prompt_after.bin": prompt_after,
        "prefill_image_embeds.bin": image_embeds,
        "prefill_positions.bin": positions,
        "prefill_sliding_mask.bin": sliding_mask,
        "prefill_full_mask.bin": full_mask,
        "prefill_expected.bin": concat_logits,
        "decode_input_ids.bin": decode_token,
        "decode_cache_position.bin": decode_cache_position,
        "decode_expected.bin": decode_logits,
    }
    if args.with_scatter_prefill:
        bin_map.update(
            {
                "prefill_scatter_full_ids.bin": scatter_full_ids,
                "prefill_scatter_pos.bin": scatter_pos,
                "prefill_scatter_expected.bin": scatter_logits,
            }
        )
    if args.with_audio:
        bin_map.update(
            {
                "audio_mel.bin": audio_mel,
                "audio_fmask.bin": audio_fmask,
                "audio_slots.bin": audio_slots,
                "audio_expected.bin": audio_expected,
            }
        )
    dump_tensors(bins, bin_map)

    export_names = [
        "vision_encode",
        "mm_prefill_scatter" if args.with_scatter_prefill else "mm_prefill",
        "mm_decode",
    ]
    if args.with_audio:
        export_names.append("audio_encode")
    op_counts = (
        {} if args.skip_export else op_counts_from_timings(timings, export_names)
    )
    methods_manifest = {
        "vision_encode": {"pt2": "vision_encode.pt2", "role": "inference"},
        "mm_prefill": {
            "pt2": "mm_prefill_scatter.pt2"
            if args.with_scatter_prefill
            else "mm_prefill.pt2",
            "role": "prefill",
        },
        "mm_decode": {"pt2": "mm_decode.pt2", "role": "decode"},
    }
    if args.with_audio:
        methods_manifest["audio_encode"] = {
            "pt2": "audio_encode.pt2",
            "role": "inference",
        }
    summary = {
        "contract": "gemma4",
        "chain": "single",
        "methods": methods_manifest,
        "canvas_mode": args.canvas_mode,
        "model_path": str(args.model_path),
        "max_seq_len": args.max_seq_len,
        "trace_grid": args.trace_grid if native else None,
        "canvas_grid": None if native else args.canvas_grid,
        "demo_image": str(args.demo_image) if args.demo_image else None,
        "trace": {
            "s1": prompt_before.shape[1],
            "s2": prompt_after.shape[1],
            "s_total": seq_total,
        },
        "k_img": k_img,
        "k_max": k_max,
        "max_seg": max_seg,
        "gates": {
            "e3_vision_surgery_bitwise": gate0_bitwise,
            "e4_concat_vs_masked_scatter_bitwise": prefill_bitwise,
        },
        "image_token_id": image_token_id,
        "timings": timings,
        "op_counts": op_counts,
    }
    summary_path = args.output_dir / "mm_pt2_summary.json"
    if args.skip_export and summary_path.exists():
        # Pass 2 (--skip-export on NPU) preserves Pass 1's exported manifest/timings/op_counts.
        existing = json.loads(summary_path.read_text())
        existing["gates"] = summary["gates"]
        summary = existing
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[done] gemma4 mm PT2 pass complete -> {args.output_dir}")


if __name__ == "__main__":
    main()
