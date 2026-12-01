# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Weight format rule resolution: name_pattern + op_type -> format config."""

import fnmatch
import json
from pathlib import Path

_DEFAULT_RULES_PATH = Path(__file__).parent.parent / "weight_format_rules.json"


def load_rules(path: Path | None = None) -> dict:
    """Load shipped weight_format_rules.json (or override path). No cache; caller loads once."""
    rules_path = path if path is not None else _DEFAULT_RULES_PATH
    with open(rules_path) as f:
        return json.load(f)


def resolve_format(name: str, is_quantized: bool, *, rules: dict | None = None) -> dict:
    """Resolve weight format rule by name_pattern + op_type.

    op_type is MatMul (fp16/bf16 Linear) when not quantized, QuantBatchMatmulV4 when
    quantized (state_dict contains weight_scale). Returns the matched rule or default.

    Per-rule ``enable`` field: ``false`` → rule skipped (as if non-existent, continue
    scanning); omitted = ``true``. Replaces the deprecated ``CANN_LM_ENABLE_WEIGHT_TRANS``
    env total switch — control is now per-rule in the config.
    """
    rules = rules if rules is not None else load_rules()
    op_type = "QuantBatchMatmulV4" if is_quantized else "MatMul"
    default = rules.get("default", {"format": "ND"})
    for rule in rules.get("rules", []):
        if rule.get("op_type") != op_type:
            continue
        if not rule.get("enable", True):
            continue
        if fnmatch.fnmatch(name, rule.get("name_pattern", "*")):
            return rule
    return default
