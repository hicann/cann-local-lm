# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""DFlash options shared by the Gemma4 and Qwen3.5 example CLIs."""

import argparse
import os
from pathlib import Path


def add_provider(parser):
    parser.add_argument(
        "--provider",
        choices=("off", "dflash"),
        default="off",
        help="Use the ordinary model (default) or the DFlash draft and verifier.",
    )


def add_capture_arguments(parser):
    add_provider(parser)
    parser.add_argument("--draft-model", type=Path, help="Matching DFlash checkpoint.")
    parser.add_argument("--draft-tokens", type=int, help="Maximum proposals per block.")
    parser.add_argument(
        "--verify-width", type=int, help="Target verifier rows per call."
    )


def capture_dflash(args):
    if args.provider == "off":
        if any(
            x is not None
            for x in (args.draft_model, args.draft_tokens, args.verify_width)
        ):
            raise ValueError(
                "--draft-model, --draft-tokens and --verify-width require --provider dflash"
            )
        return False
    if args.draft_model is None or args.output_dir is None:
        raise ValueError("DFlash capture requires --draft-model and --output-dir")
    if args.mode != "split" or args.device != "cpu" or args.dynamic_prefill is False:
        raise ValueError("DFlash capture requires split mode, CPU and dynamic prefill")
    from examples.common.speculative.export import export

    export(
        argparse.Namespace(
            provider=args.provider,
            model=args.model_path,
            output=args.output_dir,
            draft_model=args.draft_model,
            draft_tokens=args.draft_tokens,
            verify_width=args.verify_width,
            max_seq_len=args.max_seq_len
            if args.max_seq_len is not None
            else int(os.getenv("MAX_SEQ_LEN", "2048")),
            trace_seq_len=args.trace_seq_len,
            soc=os.getenv("ACL_SOC_NAME", "Ascend910B3"),
        )
    )
    return True


def compile_dflash(args):
    if args.provider == "off":
        return False
    if args.mode != "split" or args.pt2_dir is None or args.output_dir is None:
        raise ValueError(
            "DFlash compilation requires split mode, --pt2-dir and --output-dir"
        )
    from examples.common.speculative.export import compile_artifacts

    compile_artifacts(args.pt2_dir, args.output_dir, {"soc": args.acl_soc_name})
    return True
