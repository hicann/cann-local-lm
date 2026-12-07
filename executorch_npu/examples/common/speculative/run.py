# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Run a DFlash package through the existing text session interface."""

import os
import struct
import subprocess
import tempfile
from pathlib import Path

from examples.common.inference import print_session_output
from examples.common.speculative.weights import checkpoint_fingerprint
from executorch_npu.speculative.package import read_package


def _session_metadata(args):
    # AscendBackend validates the weight groups when the runner loads the PTE/PTD.
    metadata = read_package(args.pte_dir, verify=False)
    if (
        checkpoint_fingerprint(args.model_path)
        != metadata["checkpoint_files"]["target"]
    ):
        raise ValueError(
            "--model-path does not match the DFlash package's target config and tokenizer"
        )
    if args.max_seq_len not in (None, metadata["max_seq_len"]):
        raise ValueError(
            f"package was captured with --max-seq-len {metadata['max_seq_len']}"
        )
    maximum = metadata["decoding"]["max_draft_tokens"]
    if args.draft_tokens is not None and not 1 <= args.draft_tokens <= maximum:
        raise ValueError(f"--draft-tokens must be in [1, {maximum}]")
    return metadata


def run_dflash_session(args):
    from transformers import AutoTokenizer

    metadata = _session_metadata(args)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    if tokenizer.chat_template:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        tokens = tokenizer.encode(prompt, add_special_tokens=False)
    else:
        tokens = tokenizer.encode(args.prompt, add_special_tokens=True)
    if not 0 < len(tokens) < metadata["max_seq_len"]:
        raise ValueError(
            "prompt length is outside the DFlash package's context capacity"
        )
    with tempfile.TemporaryDirectory(prefix="cann_dflash_") as folder:
        token_file = Path(folder) / "tokens.bin"
        token_file.write_bytes(struct.pack(f"<{len(tokens)}q", *tokens))
        result = subprocess.run(_command(args, token_file), capture_output=True)
    print_session_output(result, tokenizer)


def _command(args, token_file):
    default_build = Path(__file__).resolve().parents[3] / "build/release"
    runner = (
        args.runner
        or Path(os.environ.get("CANN_ET_BUILD_DIR", default_build))
        / "executorch_npu_dflash_runner"
    )
    command = [
        str(runner),
        str(args.pte_dir),
        str(token_file),
        str(args.max_new_tokens),
        str(args.device_id),
        args.state_namespace,
        "--provider",
        "dflash",
    ]
    if args.draft_tokens is not None:
        command.extend(("--draft-tokens", str(args.draft_tokens)))
    return command
