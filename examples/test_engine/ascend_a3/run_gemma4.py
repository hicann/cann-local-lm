#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run a fixed-width Gemma4 prefill/decode OM pair with the C++ engine."""

import argparse
import json
from pathlib import Path

from cann_local_lm import Engine, build_model_artifact, build_sampling_params


def model_artifact(model_dir, om_dir):
    meta = json.loads((model_dir / "model.json").read_text())
    index = json.loads((model_dir / "host_weights_info.json").read_text())
    if len(index) != 1:
        raise ValueError("The engine expects one file containing both embedding tables")
    weight_file, entries = next(iter(index.items()))
    table = "model.model.embed_tokens"
    identity = "model.model.embed_tokens_per_layer"
    layout = [(entry["name"], entry["dtype"]) for entry in entries]
    if layout == [(f"{name}.weight", "bfloat16") for name in (table, identity)]:
        values, scales = "bf16", "none"
    elif layout == [
        (f"{name}.{suffix}", dtype)
        for suffix, dtype in (("weight_q", "int8"), ("weight_scale", "float32"))
        for name in (table, identity)
    ]:
        values, scales = "int8", "fp32"
    else:
        raise ValueError("Unsupported Gemma4 host embedding layout")
    meta["embedding_config"].update(
        embedding_weights=str((model_dir / weight_file).resolve()),
        embedding_type=values,
        embedding_scale_type=scales,
        token_identity_type=values,
        token_identity_scale_type=scales,
    )
    meta["tokenizer_config"]["tokenizer_file"] = str(
        (model_dir / "tokenizer.json").resolve()
    )
    return build_model_artifact(
        prefill_omc_path=str((om_dir / "prefill/prefill.om").resolve()),
        decode_omc_path=str((om_dir / "decode/decode.om").resolve()),
        meta_json_data=json.dumps(meta).encode(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--om-dir", type=Path, help="Defaults to --model-dir")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-tokens", type=int, default=32)
    args = parser.parse_args()
    if args.max_tokens <= 0:
        parser.error("--max-tokens must be positive")
    artifact = model_artifact(args.model_dir, args.om_dir or args.model_dir)
    prompt = f"<|turn>user\n{args.prompt}<turn|>\n<|turn>model\n"
    greedy = build_sampling_params(temperature=0)
    with Engine(artifact=artifact) as engine, engine.create_context() as ctx:
        ctx.activate()
        result = engine.generate(
            prompt, greedy, max_tokens=args.max_tokens, stop_strings=["<turn|>"]
        )
        print(result.text)


if __name__ == "__main__":
    main()
