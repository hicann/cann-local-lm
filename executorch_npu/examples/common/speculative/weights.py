# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Strict local checkpoint loading for dedicated draft modules."""

import hashlib
import json
from pathlib import Path

from executorch_npu.shared.constants import TOKENIZER_VOCAB_FILES


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_fingerprint(path: Path):
    files = {}
    names = (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    )
    for name in (*names, *TOKENIZER_VOCAB_FILES):
        source = path / name
        if source.is_file():
            files[name] = _file_sha256(source)
    return files


def checkpoint_weight_identity(path: Path):
    """Hash checkpoint shards incrementally without loading model tensors."""
    result = {
        source.name: _file_sha256(source)
        for source in sorted(path.glob("*.safetensors"))
    }
    if not result:
        raise FileNotFoundError(f"no safetensors weights in {path}")
    return result


def validate_tokenizers(target: Path, draft: Path):
    """When the draft provides a tokenizer, check it shares the target's token IDs."""
    from tokenizers import Tokenizer

    if not all((path / "tokenizer.json").is_file() for path in (target, draft)):
        return

    def mapping(path):
        tokens = Tokenizer.from_file(str(path / "tokenizer.json")).get_vocab()
        return {index: token for token, index in tokens.items()}

    target_tokens, draft_tokens = mapping(target), mapping(draft)
    if target_tokens.keys() != draft_tokens.keys():
        raise ValueError("target and draft tokenizer ID ranges differ")
    for index, token in target_tokens.items():
        other = draft_tokens[index]
        if token != other and f"<glitch_pruned_{index}>" not in (token, other):
            raise ValueError(f"target and draft token mapping differs at ID {index}")


def load_weights(path: Path):
    from safetensors import safe_open

    index = path / "model.safetensors.index.json"
    if index.exists():
        shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        shards = sorted(p.name for p in path.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no safetensors weights in {path}")
    result = {}
    for filename in shards:
        with safe_open(path / filename, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                if name in result:
                    raise ValueError(f"duplicate draft parameter: {name}")
                result[name] = handle.get_tensor(name)
    return result
