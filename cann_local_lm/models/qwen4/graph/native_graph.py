# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""EPair metadata and graph writer loader for native Qwen4 graphs."""

from importlib.util import module_from_spec, spec_from_file_location


def epair_metadata():
    """Schema fields for EPair graphs emitted by the native graph writer."""
    return {
        "opset_version": {"aten": 10},
        "range_constraints": {},
        "schema_version": {"major": 8, "minor": 14},
        "verifiers": ["ATEN"],
        "torch_version": "2.9.0+cpu",
        "guards_code": [],
    }


def graph_writer(ops_dir):
    path = ops_dir / "epair_graph.py"
    spec = spec_from_file_location("qwen4_epair_probe_graph", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ProbeGraph
