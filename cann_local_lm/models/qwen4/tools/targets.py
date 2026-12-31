# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host-side selection of the target descriptor embedded in the device engine."""

import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
PLATFORMS = ROOT / "platforms"


def load_target(target_id):
    if not isinstance(target_id, str) or not re.fullmatch(r"[a-z0-9_-]+", target_id):
        raise ValueError(f"Invalid Kirin target ID: {target_id!r}")
    path = PLATFORMS / target_id / "target.json"
    if not path.is_file():
        raise ValueError(f"Unknown Kirin target: {target_id}")
    spec = json.loads(path.read_bytes())
    if spec["version"] != 1 or spec["id"] != target_id or not spec["soc"]:
        raise ValueError(f"Invalid Kirin target descriptor: {path}")
    if (
        type(spec["compiler"]["external_weight"]) is not int
        or spec["compiler"]["external_weight"] < 0
    ):
        raise ValueError(f"Invalid external weight mode: {path}")
    backend = spec["compiler"].get("backend", "ge")
    if backend != "ge":
        raise ValueError(f"Unknown compiler backend: {path}")
    runtime = spec.get("runtime", {})
    loaders = runtime.get("model_type_loaders", {})
    if not isinstance(loaders, dict) or any(
        key not in {str(t) for t in runtime["model_types"]}
        or value not in ("model-file", "cache")
        for key, value in loaders.items()
    ):
        raise ValueError(f"Invalid offline loader by model type: {path}")
    return spec
