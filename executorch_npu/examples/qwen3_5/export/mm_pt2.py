# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Export the mm PTE methods: vision_encode + mm_prefill + mm_decode (P2/E4/E5/E6).

Gates before export:
- concat fusion (MmPrefillWrapper) must reproduce the original HF
  masked_scatter fusion bitwise on the same eager text model;
- the decode positions formula must match the model's own
  ``compute_3d_position_ids`` incremental branch.

Dynamic shapes: S1/S2 bounded Dims; S_total = S1 + S2 + K_IMG is expressed as
a Dim expression so cache_position/positions/full_mask stay tied to the concat
length. Capacity: 2*max_seg + K_IMG <= max_seq_len; the runner enforces the
per-request budget (A2).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path(
            os.environ.get("MODEL_PATH", "/mnt/workspace/models/Qwen3.5-0.8B")
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("OUTPUT_DIR", "/tmp/qwen3_5_mm_pt2")),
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
        "--image-size",
        type=int,
        default=int(os.environ.get("VISION_IMAGE_SIZE", "448")),
        help="square phase-1 canvas; multiple of 32 (448 -> 196 tokens, 960 -> 900)",
    )
    parser.add_argument(
        "--skip-export",
        action="store_true",
        help="run parity gates and dump reference bins only (no PT2 export); "
        "use on NPU where the eager kernels live, keeping export on CPU",
    )
    parser.add_argument(
        "--dynamic-vision",
        action="store_true",
        help="fully dynamic vision_encode (P=4K bounded Dim, metadata as "
        "inputs) + dynamic K in mm_prefill; one graph set covers any grid",
    )
    parser.add_argument(
        "--max-text-seg",
        type=int,
        default=110,
        help="per-segment text cap in dynamic mode; export validates that the "
        "declared ranges satisfy s1+s2+K <= max_seq_len, so the image-token "
        "cap is derived as max_seq_len - 2 - 2*max_text_seg",
    )
    args = parser.parse_args()

    from examples.auto import AutoConfig
    from examples.common.export import (
        dump_tensors,
        op_counts_from_timings,
        random_prompt_ids,
        save_pt2,
    )

    from . import vision as vision_export
    from .adapter import build_causal_mask, create_cache
    from .mm import (
        compute_decode_positions,
        compute_prefill_positions,
        copy_cache_states,
        load_qwen_text_model,
        make_position_calculator,
        masked_scatter_prefill_reference,
        MmDecodeWrapper,
        MmPrefillWrapper,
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

    model = load_qwen_text_model(args.model_path, dtype, device)
    full_config = AutoConfig.from_pretrained(str(args.model_path))
    image_token_id = full_config.image_token_id
    timings["model_load_s"] = time.perf_counter() - started

    # --- vision side (P1 surgery wrapper, real weights) ---
    grid_side, num_patches, k_img_expected = vision_export.vision_geometry(
        args.image_size
    )
    visual = vision_export.load_vision_model(args.model_path, surgery=True, dtype=dtype)
    generator = torch.Generator().manual_seed(0)
    pixel_values = torch.randn(
        num_patches,
        vision_export.VISION_PATCH_DIM,
        dtype=dtype,
        generator=generator,
    )
    trace_md = None
    if args.dynamic_vision:
        vision_wrapper = (
            vision_export.DynamicVisionEncoderWrapper(visual).eval().to(device)
        )
        trace_md = vision_export.precompute_grid_metadata(
            visual, torch.tensor([[1, grid_side, grid_side]], dtype=torch.long)
        )
        with torch.no_grad():
            image_embeds = vision_wrapper(
                pixel_values.to(device),
                trace_md["interp_indices"].to(device),
                trace_md["interp_weights"].to(device),
                trace_md["position_ids"].to(device),
                trace_md["cu_seqlens"].to(device),
            ).cpu()
    else:
        vision_wrapper = (
            vision_export.VisionEncodeWrapper(visual, image_size=args.image_size)
            .eval()
            .to(device)
        )
        with torch.no_grad():
            image_embeds = vision_wrapper(pixel_values.to(device)).cpu()
    k_img = image_embeds.shape[0]
    assert k_img == k_img_expected

    # --- host-side multimodal layout (A2 pattern) ---
    trace_len = args.trace_seq_len
    prompt_before = random_prompt_ids(
        (1, trace_len), model.config.vocab_size, image_token_id, generator
    )
    prompt_after = random_prompt_ids(
        (1, trace_len), model.config.vocab_size, image_token_id, generator
    )
    full_ids = torch.cat(
        [
            prompt_before,
            torch.full((1, k_img), image_token_id, dtype=torch.long),
            prompt_after,
        ],
        dim=1,
    )
    mm_token_type_ids = torch.cat(
        [
            torch.zeros((1, trace_len), dtype=torch.long),
            torch.ones((1, k_img), dtype=torch.long),
            torch.zeros((1, trace_len), dtype=torch.long),
        ],
        dim=1,
    )
    grid_thw = torch.tensor([[1, grid_side, grid_side]], dtype=torch.long)
    calculator = make_position_calculator(full_config)
    positions, rope_deltas = compute_prefill_positions(
        calculator, full_ids, mm_token_type_ids, grid_thw
    )
    seq_total = full_ids.shape[1]
    cache_position = torch.arange(seq_total, dtype=torch.long, device=device)
    full_mask = build_causal_mask(
        seq_total, args.max_seq_len, device=device, dtype=dtype
    )

    # --- gate 1: concat fusion == masked_scatter fusion (bitwise) ---
    # The vendored text model calls npu-only ops (npu_rms_norm/GDN/FIA) that
    # have no CPU kernels; eager execution requires an NPU device (same
    # convention as examples/common/light_eval.py eager_worker). Export itself
    # traces with fake tensors and stays on CPU (stage-A pattern).
    text_eager = device.type != "cpu"
    prefill_wrapper = MmPrefillWrapper(
        model,
        create_cache(
            model.config, max_seq_len=args.max_seq_len, device=device, dtype=dtype
        ),
    ).eval()
    prefill_bitwise = None
    prefill_cosine = None
    reference_logits = None
    concat_logits = None
    if text_eager:
        reference_cache = create_cache(
            model.config, max_seq_len=args.max_seq_len, device=device, dtype=dtype
        )
        with torch.no_grad():
            reference_logits = masked_scatter_prefill_reference(
                model,
                reference_cache,
                full_ids.to(device),
                image_embeds.to(device),
                cache_position.to(device),
                positions.to(device),
                full_mask.to(device),
                image_token_id,
            )
            concat_logits = prefill_wrapper(
                prompt_before.to(device),
                image_embeds.to(device),
                prompt_after.to(device),
                positions.to(device),
                full_mask.to(device),
            )
        prefill_bitwise = torch.equal(reference_logits, concat_logits)
        prefill_cosine = torch.nn.functional.cosine_similarity(
            reference_logits.float().flatten(), concat_logits.float().flatten(), dim=0
        ).item()
        print(
            f"[gate1] concat-vs-masked_scatter prefill: bitwise={prefill_bitwise} "
            f"cosine={prefill_cosine:.8f}"
        )
        if not prefill_bitwise:
            raise SystemExit("E4 fusion parity failed")
    else:
        print(
            "[gate1] SKIPPED on cpu (text model has npu-only eager kernels); "
            "rerun with --device npu:0 for the parity gate"
        )

    # --- gate 2: decode positions formula == compute_3d_position_ids ---
    decode_positions = compute_decode_positions(rope_deltas, seq_total)

    class _CacheStub:
        def get_seq_length(self):
            return seq_total

    calculator.rope_deltas = rope_deltas
    model_positions = calculator.compute_3d_position_ids(
        input_ids=None,
        inputs_embeds=torch.zeros((1, 1, model.config.hidden_size), dtype=dtype),
        past_key_values=_CacheStub(),
    )
    decode_bitwise = torch.equal(decode_positions, model_positions)
    print(
        f"[gate2] decode positions vs compute_3d_position_ids: bitwise={decode_bitwise}"
    )
    if not decode_bitwise:
        raise SystemExit(
            f"E5 decode positions mismatch: {decode_positions.flatten()[:3]} "
            f"vs {model_positions.flatten()[:3]}"
        )

    # --- exports (CPU stage-A pattern; skipped in parity-only mode) ---
    if args.dynamic_vision:
        # Range budget: export validates declared ranges against the in-graph
        # equality s_total == s1 + s2 + K, so the per-dim maxima must sum
        # within max_seq_len. Text segments get --max-text-seg each; the
        # image-token cap takes the remainder.
        max_seg = args.max_text_seg
        k_max = args.max_seq_len - 2 - 2 * max_seg
        if k_max < k_img:
            raise SystemExit("max_seq_len too small for the requested segments")
    else:
        max_seg = (args.max_seq_len - k_img) // 2
        k_max = k_img
    if not args.skip_export:
        if args.dynamic_vision:
            # K-based Dim: P = 4*K keeps the merger divisibility guard valid
            # across the whole range (torch suggests this exact form).
            k_min = min(16, k_img)
            k_dim = torch.export.Dim("num_image_tokens", min=k_min, max=k_max)
            p_dim = 4 * k_dim
            save_pt2(
                vision_wrapper,
                {
                    "pixel_values": pixel_values,
                    "interp_indices": trace_md["interp_indices"],
                    "interp_weights": trace_md["interp_weights"],
                    "position_ids": trace_md["position_ids"],
                    "cu_seqlens": trace_md["cu_seqlens"],
                },
                args.output_dir / "vision_encode.pt2",
                {
                    "pixel_values": {0: p_dim},
                    "interp_indices": {0: p_dim},
                    "interp_weights": {0: p_dim},
                    "position_ids": {0: p_dim},
                    "cu_seqlens": None,
                },
                timings=timings.setdefault("vision_encode", {}),
            )
        else:
            save_pt2(
                vision_wrapper,
                {"pixel_values": pixel_values},
                args.output_dir / "vision_encode.pt2",
                timings=timings.setdefault("vision_encode", {}),
            )

    s1 = torch.export.Dim("prompt_before_len", min=1, max=max_seg)
    s2 = torch.export.Dim("prompt_after_len", min=1, max=max_seg)
    # S_total = S1+S2+K is a two-symbol expression: Dim arithmetic rejects it
    # and Dim.AUTO stores it as an Add-expression range key, which torch 2.11
    # run_decompositions cannot consume (symbol_is_type asserts bare Symbols).
    # Declare it as an independent bounded Dim instead; the in-graph rotary /
    # mask broadcasts record the equality as deferred runtime asserts, and the
    # runner supplies consistent dims by construction (A2/A3).
    k_min_prefill = min(16, k_img) if args.dynamic_vision else k_img
    s_total = torch.export.Dim("seq_total", min=k_min_prefill + 2, max=args.max_seq_len)
    if not args.skip_export:
        prefill_dyn = {
            "prompt_before": {1: s1},
            "image_embeds": None,
            "prompt_after": {1: s2},
            "positions": {2: s_total},
            "full_mask": {2: s_total},
        }
        if args.dynamic_vision:
            prefill_dyn["image_embeds"] = {
                0: torch.export.Dim(
                    "image_tokens_prefill", min=k_min_prefill, max=k_max
                )
            }
        save_pt2(
            prefill_wrapper,
            {
                "prompt_before": prompt_before,
                "image_embeds": image_embeds,
                "prompt_after": prompt_after,
                "positions": positions,
                "full_mask": full_mask,
            },
            args.output_dir / "mm_prefill.pt2",
            prefill_dyn,
            timings=timings.setdefault("mm_prefill", {}),
        )

    decode_wrapper = MmDecodeWrapper(
        model,
        create_cache(
            model.config,
            max_seq_len=args.max_seq_len,
            device=device,
            dtype=dtype,
            decode=True,
        ),
    ).eval()
    decode_token = random_prompt_ids(
        (1, 1), model.config.vocab_size, image_token_id, generator
    )
    decode_cache_position = torch.tensor([seq_total], dtype=torch.long, device=device)
    decode_logits = None
    if text_eager:
        copied = copy_cache_states(prefill_wrapper.cache, decode_wrapper.cache)
        print(f"[gate1] state handoff prefill->decode: copied {copied} buffers")
        with torch.no_grad():
            decode_logits = decode_wrapper(
                decode_token.to(device),
                decode_cache_position.to(device),
                decode_positions.to(device),
            )
    if not args.skip_export:
        save_pt2(
            decode_wrapper,
            {
                "input_ids": decode_token,
                "cache_position": decode_cache_position,
                "positions": decode_positions,
            },
            args.output_dir / "mm_decode.pt2",
            timings=timings.setdefault("mm_decode", {}),
        )

    # --- reference bins for on-device verification ---
    bins = args.output_dir / "bins"
    bin_map = {
        "vision_input.bin": pixel_values,
        "vision_expected.bin": image_embeds,
        "prefill_prompt_before.bin": prompt_before,
        "prefill_prompt_after.bin": prompt_after,
        "prefill_image_embeds.bin": image_embeds,
        "prefill_positions.bin": positions,
        "prefill_full_mask.bin": full_mask,
        "prefill_expected.bin": concat_logits,
        "decode_input_ids.bin": decode_token,
        "decode_cache_position.bin": decode_cache_position,
        "decode_positions.bin": decode_positions,
        "decode_expected.bin": decode_logits,
    }
    if trace_md is not None:
        bin_map.update(
            {
                "vision_interp_indices.bin": trace_md["interp_indices"].to(torch.int64),
                "vision_interp_weights.bin": trace_md["interp_weights"].to(
                    torch.float32
                ),
                "vision_position_ids.bin": trace_md["position_ids"].to(torch.int64),
                "vision_cu_seqlens.bin": trace_md["cu_seqlens"].to(torch.int32),
            }
        )
    dump_tensors(bins, bin_map)
    op_counts = (
        {}
        if args.skip_export
        else op_counts_from_timings(
            timings, ("vision_encode", "mm_prefill", "mm_decode")
        )
    )
    summary = {
        "contract": "qwen3_5",
        "chain": "single",
        "methods": {
            "vision_encode": {"pt2": "vision_encode.pt2", "role": "inference"},
            "mm_prefill": {"pt2": "mm_prefill.pt2", "role": "prefill"},
            "mm_decode": {"pt2": "mm_decode.pt2", "role": "decode"},
        },
        "externals": {"gdn_proto": "libchunk_gdn_proto.so"},
        "model_path": str(args.model_path),
        "max_seq_len": args.max_seq_len,
        "image_size": args.image_size,
        "trace": {"s1": trace_len, "s2": trace_len, "s_total": seq_total},
        "k_img": k_img,
        "max_seg": max_seg,
        "gates": {
            "e4_concat_vs_masked_scatter_bitwise": prefill_bitwise,
            "e5_decode_positions_bitwise": decode_bitwise,
        },
        "image_token_id": image_token_id,
        "timings": timings,
        "op_counts": op_counts,
    }
    (args.output_dir / "mm_pt2_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(f"[done] mm PT2 methods exported to {args.output_dir}")


if __name__ == "__main__":
    main()
