# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

#!/usr/bin/env python3
"""dopt subprocess wrapper: generate dopt_config + run weight quant (GPTQ / AWQ).

Invoked by auto_quant._run_dopt_subprocess via ``python <path>/dopt_wrapper.py ...``;
the subprocess uses system Python (torch_npu + transformers + NPU env), not the
cann_local_lm converter venv. Design rationale: see docs/cann_lm_converter/quant/quant_design.md.
"""

import argparse
import gc
import json
import os
import sys
from pathlib import Path

import torch

try:
    import dopt_lm  # noqa: F401  # availability check; fallback to sys.path below
except ImportError:
    # dopt_wrapper.py 位于 cann_local_lm/quant/ → parents[2] = 仓根 (旧路径 converter/quant/ 下为 parents[3])
    _PROJECT_ROOT = Path(__file__).resolve().parents[2]
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))

_LINEAR_STRATEGY_4BIT = "Quant_INT8-4_ECO"
_LINEAR_STRATEGY_8BIT = "Quant_W8A8"
_EMBED_STRATEGY = "Quant_Embed_MinMax"


def _linear_strategy(weight_bits: int) -> str:
    """Select the dopt preset for the requested weight width."""
    if weight_bits == 8:
        return _LINEAR_STRATEGY_8BIT
    if weight_bits == 4:
        return _LINEAR_STRATEGY_4BIT
    raise ValueError(f"unsupported weight bits {weight_bits}; expected 4 or 8")


def _read_model_type(model_path: str) -> str:
    with open(os.path.join(model_path, "config.json")) as f:
        return json.load(f).get("model_type", "")


def build_layer_strategy(model, model_type: str, weight_bits: int = 4) -> dict:
    layer_strategy = {}
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Linear):
            if "embed_tokens" in name:
                continue
            entry = {
                "type": str(type(m)),
                "quant_strategy": _linear_strategy(weight_bits),
            }
            if weight_bits == 8:
                # A full input row forms one group per output channel.
                entry["weight"] = {"group_size": m.in_features, "blocksize": 128}
            layer_strategy[name] = entry
        elif isinstance(m, torch.nn.Embedding):
            strategy = _EMBED_STRATEGY
            layer_strategy[name] = {"type": str(type(m)), "quant_strategy": strategy}
    return layer_strategy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--optimize-config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--hf-type-save", action="store_true", default=False)
    parser.add_argument(
        "--weight-bits",
        type=int,
        default=4,
        choices=[4, 8],
        help="Weight bit width for Linear layers (4 = W4A8/W4A16, 8 = W8A8)",
    )
    parser.add_argument(
        "--quant-method",
        default="gptq",
        choices=["gptq", "awq"],
        help="Weight quantization algorithm (GPTQ Hessian or AWQ activation-aware)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    model_type = _read_model_type(args.model_path)
    print(
        f"[wrapper] model_type={model_type} weight_bits={args.weight_bits} "
        f"quant_method={args.quant_method}",
        flush=True,
    )

    from dopt_lm.opt_funcs.eco_stage.train import model_define, weight_quant_pipline

    print("[wrapper] loading transformers model (fp16)...", flush=True)
    model = model_define(args.model_path, torch_dtype=torch.float16)

    layer_strategy = build_layer_strategy(model, model_type, args.weight_bits)
    dopt_config_path = os.path.join(args.output_dir, "dopt_config.json")
    with open(dopt_config_path, "w") as f:
        json.dump({"layer_strategy": layer_strategy}, f, indent=2)
    print(
        f"[wrapper] generated dopt_config: {dopt_config_path} ({len(layer_strategy)} layers)",
        flush=True,
    )

    # free before GPTQ: weight_quant_pipline reloads the model from model_path internally (avoids 2x peak memory)
    del model
    gc.collect()

    print(
        f"[wrapper] running weight_quant_pipline ({args.quant_method})...", flush=True
    )
    weight_quant_pipline(
        model_path=args.model_path,
        config_yaml=args.optimize_config,
        dopt_config=dopt_config_path,
        output_dir=args.output_dir,
        hf_type_save=args.hf_type_save,
        quant_method=args.quant_method,
    )
    print(f"[wrapper] done, output at {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
