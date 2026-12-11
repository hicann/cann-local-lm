# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""End-to-end single-image QA demo (P3 / A1+A2+A3 host side).

A1: PIL -> fixed 448x448 (phase-1 canvas) -> HF Qwen3VL processor
    (smart_resize keeps the aligned square; rescale/normalize/patchify in
    training-identical layout) -> pixel_values [784, 1536] + grid (1,28,28).
A2: chat-template prompt with 196 image pads -> split at the pad block ->
    M-RoPE positions via the model's own get_rope_index -> token budget check.
A3: backend=eager runs the surgery wrappers on device; backend=pte writes the
    runner bins and drives tools/mm_session.cpp demo mode (vision -> prefill ->
    greedy decode loop), then detokenizes. Both backends emit the same
    MM_DEMO_TOKEN lines so trajectories can be diffed directly.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

from examples.qwen3_5.export import vision as vision_export
from examples.qwen3_5.export.adapter import build_causal_mask, create_cache
from examples.qwen3_5.export.mm import (
    compute_prefill_positions,
    copy_cache_states,
    make_position_calculator,
    MmDecodeWrapper,
    MmPrefillWrapper,
)


IMAGE_SIZE = vision_export.VISION_IMAGE_SIZE
K_IMG = vision_export.VISION_K_IMG


def dump_bf16(path: Path, tensor: torch.Tensor) -> None:
    path.write_bytes(
        tensor.detach().cpu().contiguous().view(torch.uint16).numpy().tobytes()
    )


def dump_i64(path: Path, tensor: torch.Tensor) -> None:
    path.write_bytes(tensor.detach().cpu().contiguous().numpy().astype("<i8").tobytes())


def dump_raw(path: Path, tensor: torch.Tensor) -> None:
    path.write_bytes(tensor.detach().cpu().contiguous().numpy().tobytes())


def prepare_inputs(args):
    """A1 + A2: returns dict with all tensors (CPU) + layout metadata."""
    from PIL import Image
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(
        str(args.model_path), local_files_only=True
    )
    image = Image.open(args.image).convert("RGB")
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)
    messages = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": args.question}],
        }
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    processed = processor(text=[text], images=[image], return_tensors="pt")

    pixel_values = processed["pixel_values"].to(torch.bfloat16)
    grid_thw = processed["image_grid_thw"].long()
    input_ids = processed["input_ids"][0]
    mm_token_type_ids = processed["mm_token_type_ids"][0].long()

    config = json.loads((Path(args.model_path) / "config.json").read_text())
    image_token_id = int(config["image_token_id"])
    pad_positions = (input_ids == image_token_id).nonzero().flatten()
    if pad_positions.numel() != K_IMG:
        raise SystemExit(
            f"A2 budget/layout error: expected {K_IMG} image pads, got {pad_positions.numel()}"
        )
    first_pad = int(pad_positions[0])
    if not bool((pad_positions == torch.arange(first_pad, first_pad + K_IMG)).all()):
        raise SystemExit("image pads are not contiguous")
    prompt_before = input_ids[:first_pad].unsqueeze(0)
    prompt_after = input_ids[first_pad + K_IMG :].unsqueeze(0)
    if prompt_before.shape[1] < 1 or prompt_after.shape[1] < 1:
        raise SystemExit("A2 requires non-empty text segments on both sides")

    seq_total = int(input_ids.numel())
    if seq_total > args.max_seq_len:
        raise SystemExit(
            f"A2 token budget exceeded: {seq_total} > max_seq_len {args.max_seq_len}"
        )
    if pixel_values.shape != (K_IMG * 4, vision_export.VISION_PATCH_DIM):
        raise SystemExit(f"unexpected pixel_values shape {tuple(pixel_values.shape)}")
    if tuple(grid_thw[0].tolist()) != (
        1,
        vision_export.VISION_GRID_SIDE,
        vision_export.VISION_GRID_SIDE,
    ):
        raise SystemExit(f"phase-1 expects the fixed grid, got {grid_thw.tolist()}")

    from examples.auto.configuration_auto import AutoConfig

    full_config = AutoConfig.from_pretrained(str(args.model_path))
    calculator = make_position_calculator(full_config)
    positions, rope_deltas = compute_prefill_positions(
        calculator,
        input_ids.unsqueeze(0),
        mm_token_type_ids.unsqueeze(0),
        grid_thw,
    )
    delta = int(rope_deltas.flatten()[0])
    from transformers.vision_utils import (
        get_vision_cu_seqlens,
        get_vision_interpolation_indices_and_weights,
        get_vision_position_ids,
    )

    vcfg = full_config.vision_config
    num_grid_per_side = int(vcfg.num_position_embeddings**0.5)
    merge = int(vcfg.spatial_merge_size)
    interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
        grid_thw,
        num_grid_per_side=num_grid_per_side,
        mode="bilinear",
        align_corners=True,
        spatial_merge_size=merge,
    )
    vision_position_ids = get_vision_position_ids(grid_thw, merge)
    cu_seqlens = get_vision_cu_seqlens(grid_thw)

    full_mask = build_causal_mask(
        seq_total, args.max_seq_len, device=torch.device("cpu"), dtype=torch.bfloat16
    )
    return {
        "pixel_values": pixel_values,
        "interp_indices": interp_indices,
        "interp_weights": interp_weights.to(torch.float32),
        "vision_position_ids": vision_position_ids,
        "cu_seqlens": cu_seqlens.to(torch.int32),
        "prompt_before": prompt_before,
        "prompt_after": prompt_after,
        "positions": positions,
        "full_mask": full_mask,
        "seq_total": seq_total,
        "delta": delta,
        "processor": processor,
    }


def greedy_tokens_eager(args, prepared, device) -> list[int]:
    from examples.auto import AutoModelForCausalLM

    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model_path,
            dtype=torch.bfloat16,
            local_files_only=True,
            low_cpu_mem_usage=True,
            strict=True,
            attn_implementation="eager",
        )
        .to(device)
        .eval()
    )
    model.requires_grad_(False)
    visual = vision_export.load_vision_model(args.model_path, surgery=True)
    vision_wrapper = vision_export.VisionEncodeWrapper(visual).eval().to(device)

    with torch.no_grad():
        image_embeds = vision_wrapper(prepared["pixel_values"].to(device))
        prefill_wrapper = MmPrefillWrapper(
            model,
            create_cache(
                model.config,
                max_seq_len=args.max_seq_len,
                device=device,
                dtype=torch.bfloat16,
            ),
        ).eval()
        logits = prefill_wrapper(
            prepared["prompt_before"].to(device),
            image_embeds,
            prepared["prompt_after"].to(device),
            prepared["positions"].to(device),
            prepared["full_mask"].to(device),
        )
        tokens = [int(logits.float().argmax())]
        decode_wrapper = MmDecodeWrapper(
            model,
            create_cache(
                model.config,
                max_seq_len=args.max_seq_len,
                device=device,
                dtype=torch.bfloat16,
                decode=True,
            ),
        ).eval()
        copied = copy_cache_states(prefill_wrapper.cache, decode_wrapper.cache)
        print(f"[demo-eager] state handoff: {copied} buffers", flush=True)
        seq_total = prepared["seq_total"]
        delta = prepared["delta"]
        for step in range(args.max_new_tokens - 1):
            token = torch.tensor([[tokens[-1]]], dtype=torch.long, device=device)
            cache_position = torch.tensor(
                [seq_total + step], dtype=torch.long, device=device
            )
            positions = torch.full(
                (3, 1, 1), seq_total + step + delta, dtype=torch.long, device=device
            )
            logits = decode_wrapper(token, cache_position, positions)
            tokens.append(int(logits.float().argmax()))
    return tokens


def greedy_tokens_pte(args, prepared) -> list[int]:
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    dump_bf16(work / "demo_vision_input.bin", prepared["pixel_values"])
    dump_i64(work / "demo_vision_interp_indices.bin", prepared["interp_indices"])
    dump_raw(work / "demo_vision_interp_weights.bin", prepared["interp_weights"])
    dump_i64(work / "demo_vision_position_ids.bin", prepared["vision_position_ids"])
    dump_raw(work / "demo_vision_cu_seqlens.bin", prepared["cu_seqlens"])
    dump_i64(work / "demo_prompt_before.bin", prepared["prompt_before"])
    dump_i64(work / "demo_prompt_after.bin", prepared["prompt_after"])
    dump_i64(work / "demo_positions.bin", prepared["positions"])
    dump_bf16(work / "demo_full_mask.bin", prepared["full_mask"])
    command = [
        str(args.runner),
        "demo",
        str(Path(args.pte_dir) / "model.pte"),
        str(Path(args.pte_dir) / "ascend.weights.package.ge_aot.ptd"),
        str(work),
        str(args.device_id),
        args.state_namespace,
        str(args.max_new_tokens - 1),
        str(prepared["delta"]),
    ]
    print("[demo-pte] runner:", " ".join(command), flush=True)
    result = subprocess.run(command, capture_output=True, text=True)
    sys.stdout.write(result.stdout)
    if result.returncode != 0:
        sys.stderr.write(result.stderr)
        raise SystemExit(f"runner demo failed rc={result.returncode}")
    tokens = []
    for line in result.stdout.splitlines():
        if line.startswith("MM_DEMO_TOKEN"):
            fields = dict(
                part.split("=", 1) for part in line.split()[1:] if "=" in part
            )
            tokens.append(int(fields["token_id"]))
    if len(tokens) != args.max_new_tokens:
        raise SystemExit(f"expected {args.max_new_tokens} tokens, got {len(tokens)}")
    return tokens


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--question", default="Describe this image briefly.")
    parser.add_argument("--backend", choices=("eager", "pte"), required=True)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path(
            os.environ.get("MODEL_PATH", "/mnt/workspace/models/Qwen3.5-0.8B")
        ),
    )
    parser.add_argument("--pte-dir", type=Path, default=None)
    parser.add_argument("--runner", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/mm_demo"))
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--max-seq-len", type=int, default=5120)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--state-namespace", default="mm-demo")
    parser.add_argument(
        "--output", type=Path, default=None, help="write tokens json here"
    )
    args = parser.parse_args()

    if args.max_new_tokens < 1:
        raise SystemExit("--max-new-tokens must be >= 1")
    device = torch.device(args.device)
    if args.backend == "eager" and device.type == "npu":
        import torch_npu  # noqa: F401

        torch.npu.set_device(device)
    if args.backend == "pte" and (args.pte_dir is None or args.runner is None):
        raise SystemExit("pte backend requires --pte-dir and --runner")

    prepared = prepare_inputs(args)
    print(
        f"[demo] layout: s1={prepared['prompt_before'].shape[1]} "
        f"k={K_IMG} s2={prepared['prompt_after'].shape[1]} "
        f"s_total={prepared['seq_total']} delta={prepared['delta']}",
        flush=True,
    )
    if args.backend == "eager":
        tokens = greedy_tokens_eager(args, prepared, device)
    else:
        tokens = greedy_tokens_pte(args, prepared)
    for step, token in enumerate(tokens):
        print(f"MM_DEMO_TOKEN k={step} token_id={token}")
    answer = prepared["processor"].tokenizer.decode(tokens, skip_special_tokens=True)
    print(f"MM_DEMO_ANSWER: {answer}")
    if args.output is not None:
        args.output.write_text(
            json.dumps({"tokens": tokens, "answer": answer}, ensure_ascii=False) + "\n"
        )


if __name__ == "__main__":
    main()
