#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for the specific language governing permissions and
# limitations under the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run a fixed-width Qwen3.5 prefill/decode OM pair with the C++ engine."""

import argparse
import json
from pathlib import Path

from cann_local_lm import (
    Engine,
    build_engine_options,
    build_model_artifact,
    build_sampling_params,
)
from transformers import AutoTokenizer

TABLE = "model.model.embed_tokens"


def model_artifact(epair_dir):
    meta = json.loads((epair_dir / "model.json").read_text())
    index = json.loads((epair_dir / "host_weights_info.json").read_text())
    # The engine locates the scale segment right after the table, so both must sit
    # in one file in that order.
    layout = [
        (entry["name"], entry["dtype"])
        for entries in index.values()
        for entry in entries
    ]
    expected = [
        (f"{TABLE}.{suffix}", dtype)
        for suffix, dtype in (("weight_q", "int8"), ("weight_scale", "float32"))
    ]
    if len(index) != 1 or layout != expected:
        raise ValueError(
            "The engine expects one int8 embedding table followed by its scales"
        )
    meta["embedding_config"].update(
        embedding_weights=str((epair_dir / next(iter(index))).resolve()),
        embedding_type="int8",
        embedding_scale_type="fp32",
    )
    meta["tokenizer_config"]["tokenizer_file"] = str(
        (epair_dir / "tokenizer.json").resolve()
    )
    return build_model_artifact(
        prefill_omc_path=str((epair_dir / "prefill/prefill.om").resolve()),
        decode_omc_path=str((epair_dir / "decode/decode.om").resolve()),
        meta_json_data=json.dumps(meta).encode(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epair-dir", type=Path, required=True)
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        help="Tokenizer holding the chat template; defaults to --epair-dir",
    )
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-tokens", type=int, default=32)
    args = parser.parse_args()
    if args.max_tokens <= 0:
        parser.error("--max-tokens must be positive")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir or args.epair_dir)
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    greedy = build_sampling_params(temperature=0)
    options = build_engine_options(tokenizer_type="Qwen")
    with (
        Engine(artifact=model_artifact(args.epair_dir), options=options) as engine,
        engine.create_context() as ctx,
    ):
        ctx.activate()
        result = engine.generate(text, greedy, max_tokens=args.max_tokens)
    for token in result.token_ids:
        print(f"tok={token}")
    print(result.text)


if __name__ == "__main__":
    main()
