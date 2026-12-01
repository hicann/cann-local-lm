# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Load external quantized embedding tables for the ACL verification runners."""

import json
from pathlib import Path

import torch


def load_quant_embeddings(index_path, names):
    if not index_path:
        return {}
    path = Path(index_path)
    with path.open() as stream:
        index = json.load(stream)
    tensors = {}
    expected = {
        f"{name}.{suffix}": dtype
        for name in names
        for suffix, dtype in (("weight_q", torch.int8), ("weight_scale", torch.float32))
    }
    for filename, entries in index.items():
        with (path.parent / filename).open("rb") as data:
            for entry in entries:
                key = entry["name"]
                if key not in expected:
                    continue
                dtype = expected[key]
                if entry["dtype"] != str(dtype).removeprefix("torch."):
                    raise ValueError(f"{key}: unexpected dtype {entry['dtype']}")
                data.seek(entry["offset"])
                payload = bytearray(entry["size"])
                if data.readinto(payload) != len(payload):
                    raise ValueError(f"{key}: truncated host weight in {filename}")
                tensors[key] = torch.frombuffer(payload, dtype=dtype).reshape(
                    entry["shape"]
                )
    tables = {}
    for name in names:
        weight = tensors.get(f"{name}.weight_q")
        scale = tensors.get(f"{name}.weight_scale")
        if (weight is None) != (scale is None):
            raise ValueError(f"{name}: incomplete weight_q/weight_scale pair")
        if weight is not None:
            tables[name] = (weight, scale)
    return tables
