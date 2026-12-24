#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

r"""CANN-LM Converter — convert a HuggingFace model to epair format.

Model type is auto-detected from config.json; no --model-type needed.
load_model is hardwired to CPU (cann_local_lm/models/fused_ops/ only has CPU impls), no --device.
GPTQ runs via --quant-method gptq (subprocess isolation); cpu also works (small models).

Usage:
  cllm-converter \          # after install (console_scripts); or python -m cann_local_lm.converter.cann_lm_converter
      --hf-path /path/to/gemma-4-e2b-it \
      --output-dir /path/to/output \
      --target-soc Ascend910B
"""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
# protobuf C++ 扩展与 PyTorch 编译的 protobuf ABI 不兼容，serialize() 时会 segfault；
# 必须在 google.protobuf 首次 import 之前设纯 Python 实现（与 torch_delegate conftest.py 一致）。
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def _derive_dtype(target_soc: str) -> torch.dtype:
    """Derive weight dtype from --target-soc.

    Ascend family (910/950/350) → bfloat16: ChunkGatedDeltaRule (qwen3.5 linear_attn)
    op-info on Ascend declares input dtype=bfloat16 only (no float16 kernel);
    Ascend350 op-info (FIA/RmsNorm/RotaryPositionEmbedding/MatMulV3) also declares bf16.
    Kirin (KirinX90) → float16: kirinx90 op-info supports float16.
    """
    s = (target_soc or "").lower()
    if s.startswith("kirin"):
        return torch.float16
    return torch.bfloat16


_DEFAULT_MAX_FILE_SIZE = 50 * 1024 * 1024 * 1024  # 50GB


def convert(
    hf_path: str,
    output_dir: str,
    dtype: torch.dtype,
    max_file_size: int = _DEFAULT_MAX_FILE_SIZE,
    use_embeddings: bool = True,  # default: pure embeddings (out-of-graph lookup); False = in-graph lookup
    mode: str = "prefill-decode",
    num_layers: int | None = None,
    quant_path: str | None = None,
    quant_method: str
    | None = None,  # quant algo: "gptq" | "awq" (auto-spawns dopt); mutually exclusive with quant_path
    target_soc: str = "KirinX90",
    weight_bits: int = 4,
) -> None:
    """Programmatic entry: HF model -> epair.

    load_model is hardwired to CPU (fused_ops only has CPU impls). Quantization runs
    in an NPU/GPU/CPU subprocess (--quant-method gptq|awq); --quant-path consumes
    offline dopt output. See quant_design.md for the scene 1/2 split.
    """
    from cann_local_lm.converter.loader import load_model
    from cann_local_lm.converter.saver import save_epair, save_epair_prefill_decode

    # Scene 2 (--quant-method gptq|awq): spawn dopt subprocess first; don't pre-load cann_local_lm to avoid 2x peak
    # memory (cann_local_lm model + subprocess's transformers model). Scene 1 (--quant-path): consume offline output.
    dopt_out_path = None
    dopt_out_is_temp = False  # True = converter temp dir (scene 2), cleaned after swap; False = user path (scene 1)
    if quant_method in ("gptq", "awq"):
        from cann_local_lm.converter.quant_entry import run_auto_quant

        print(
            f"[1/2] Quant: --quant-method {quant_method}, spawn dopt subprocess "
            f"({quant_method.upper()}, {weight_bits}-bit)"
        )
        dopt_out_path = run_auto_quant(
            hf_path, weight_bits=weight_bits, quant_method=quant_method
        )
        dopt_out_is_temp = True
        print(f"      dopt GPTQ done: {dopt_out_path}")
        print(f"      Loading cann_local_lm model from {hf_path}")
    elif quant_path:
        dopt_out_path = quant_path
        print(f"[1/2] Loading model from {hf_path}")
        print(f"      Quant: port dopt GPTQ from {quant_path} (consumer-side swap)")
    else:
        print(f"[1/2] Loading model from {hf_path}")

    # load_model (scene 2: after subprocess exits; scene 1/no-quant: first). Hardwired to CPU.
    artifact = load_model(hf_path, dtype=dtype, device="cpu")
    print(f"      Model: {type(artifact.model).__name__}")
    print(f"      Parameters: {sum(p.numel() for p in artifact.model.parameters()):,}")
    print(f"      Tokenizer files: {len(artifact.tokenizer_files)}")
    print(
        f"      Wrapper: {artifact.wrapper_cls.__name__ if artifact.wrapper_cls else 'None'}"
    )
    print(
        f"      Embedding mode: {'external (no embed_tokens in graph)' if use_embeddings else 'internal (embed_tokens in graph)'}"
    )
    print(f"      Export mode: {mode}")

    if num_layers is not None:
        text_model = artifact.model.model
        total = len(text_model.layers)
        if num_layers > total:
            raise ValueError(f"--num-layers {num_layers} exceeds total {total} layers")
        if num_layers < 1:
            raise ValueError(f"--num-layers must be >= 1, got {num_layers}")
        text_model.layers = text_model.layers[:num_layers]
        print(
            f"      Truncated to first {num_layers}/{total} layers (config.num_hidden_layers unchanged)"
        )

    # swap (scene 1: quant_path; scene 2: run_auto_quant's temp dir) — after load_model.
    embed_quant = None
    if dopt_out_path:
        from cann_local_lm.converter.quant_entry import swap_from_dopt

        print(
            "      Quant: materialize from the product's bit width -> swap QuantLinear"
        )
        info, embed_quant = swap_from_dopt(
            artifact.model, dopt_out_path, target_soc=target_soc
        )
        artifact.quant_info = info
        print(
            f"      Quantized {info['n_quantized']} linears (skipped {info['n_skipped_no_dopt_key']}, group_size={info['group_size']})"
        )
        if embed_quant:
            print(
                f"      Embedding int8 (auto-detected from dopt): {list(embed_quant)}"
            )
        if dopt_out_is_temp:
            import shutil

            shutil.rmtree(dopt_out_path, ignore_errors=True)
            print(f"      Cleaned temp dopt output: {dopt_out_path}")
            dopt_out_path = None

    print(f"[2/2] Saving epair to {output_dir} (target_soc={target_soc})")
    if mode == "prefill-decode":
        print("      prefill+decode, shared weights")
        save_epair_prefill_decode(
            artifact,
            output_dir,
            max_file_size=max_file_size,
            use_embeddings=use_embeddings,
            embed_quant=embed_quant,
            target_soc=target_soc,
        )
    else:
        print("      single graph")
        save_epair(
            artifact,
            output_dir,
            max_file_size=max_file_size,
            use_embeddings=use_embeddings,
            embed_quant=embed_quant,
            target_soc=target_soc,
        )

    print(f"\nDone. Output: {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CANN-LM Converter: HF model → epair format",
    )
    parser.add_argument(
        "--hf-path", required=True, help="HuggingFace model path (local directory)"
    )
    parser.add_argument("--output-dir", required=True, help="epair output directory")
    parser.add_argument(
        "--target-soc",
        default="KirinX90",
        help="Target SoC for epair export (default: KirinX90). Determines dtype: "
        "Ascend→bfloat16, Kirin→float16. Examples: KirinX90, Ascend910_9362 (A3), "
        "Ascend950DT_9575 (A5), Ascend350_354f (edge). A3/A5 share the datacenter "
        "export contract: 4-bit weights export as W4A16, dynamic FIA kvlen, bf16 KV "
        "cache. Ascend350 uses the edge attention contract with bf16 dtype/KV cache "
        "and 4-bit→W4A16.",
    )
    parser.add_argument(
        "--max-file-size",
        type=int,
        default=_DEFAULT_MAX_FILE_SIZE,
        help="Max bytes per bin file (default: 50GB)",
    )
    parser.add_argument(
        "--use-embeddings",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use external embeddings (no embed_tokens in graph). Default True; --no-use-embeddings uses in-graph lookup",
    )
    parser.add_argument(
        "--mode",
        default="prefill-decode",
        choices=["single", "prefill-decode"],
        help="Export mode: prefill-decode (two graphs: prefill+decode, shared weights, default) "
        "or single",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=None,
        help="Only export first N layers (slice/debug). None = all layers. "
        "Truncates model.model.layers in place, config.num_hidden_layers unchanged "
        "(PLE/delta_cache/layer_types stay full)",
    )

    # Quant: --quant-path (consume lightweight-tool output) and --quant-method (auto-spawn the tool) are mutually exclusive.
    quant_group = parser.add_mutually_exclusive_group()
    quant_group.add_argument(
        "--quant-path",
        default=None,
        help="GPTQ output path of the CANN lightweight quantization tool "
        "(safetensors/.pth/dir). Scene 1: converter loads the tool output, "
        "infers group_size and selects the quantized linear by SoC and weight bit width, detects "
        "embed quant. Fine-tuning (layer strategy/group_size/algo params) "
        "is done in the tool CLI, step by step. Mutually exclusive with "
        "--quant-method.",
    )
    quant_group.add_argument(
        "--quant-method",
        default=None,
        choices=["gptq", "awq"],
        help="Quant algo (gptq or awq). Scene 2: converter auto-spawns a tool subprocess to "
        "run the chosen algo (NPU/GPU/CPU env; CPU only for small models). "
        "Mutually exclusive with --quant-path.",
    )
    parser.add_argument(
        "--weight-bits",
        type=int,
        choices=[4, 8],
        help="Quantized weight bit width for --quant-method "
        "(4 = int4 preset, 8 = W8A8). The export scheme is derived from "
        "the product's bit width and --target-soc, not from a CLI switch.",
    )
    args = parser.parse_args()
    if args.weight_bits is not None and args.quant_method is None:
        parser.error("--weight-bits requires --quant-method")
    if args.weight_bits is None:
        args.weight_bits = 4
    return args


def main() -> None:
    args = parse_args()
    dtype = _derive_dtype(args.target_soc)
    print(
        f"[dtype] target_soc={args.target_soc} -> {str(dtype)} (derived from target-soc)"
    )
    convert(
        hf_path=args.hf_path,
        output_dir=args.output_dir,
        dtype=dtype,
        max_file_size=args.max_file_size,
        use_embeddings=args.use_embeddings,
        mode=args.mode,
        num_layers=args.num_layers,
        quant_path=args.quant_path,
        quant_method=args.quant_method,
        target_soc=args.target_soc,
        weight_bits=args.weight_bits,
    )


if __name__ == "__main__":
    main()
