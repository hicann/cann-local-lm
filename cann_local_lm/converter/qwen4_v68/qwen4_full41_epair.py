# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the
# implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the License for more details.
"""Generate prefill/decode epair JSON for the Qwen4 EmoeQ4Full41 custom operator.

The generated graph has a single ``EmoeQ4Full41`` node and 44 graph inputs:

* ``w0`` .. ``w40``: 41 weight-bank tensors (uint8).  The 16m profile declares
  ``[16, 1048576]`` per bank; the 544m profile declares ``[544, 1048576]``.
* ``state``: persistent GDN/QSA/MTP state (float32, ``[24576, 1024]``).
* ``cmd``: per-token dispatch buffer (int32, ``[1, 4096]``).
* ``x_in``: packed embedding / RoPE / PLE input (float32, ``[1, 11264]``).

The single output ``y_out`` (float32, ``[1, 11264]``) carries the LM-head
candidates and the hardware PMU fields consumed by the Qwen4 host verifier.
The prefill and decode epair files share the same operator signature; the
engine selects the phase by the position encoded in ``cmd`` and by which
compiled OMC it dispatches to.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

_BANK_COLS = 1048576
_DTYPE = {"uint8": 1, "int32": 4, "float32": 7}
_DESC_DTYPE = {"uint8": "DT_UINT8", "int32": "DT_INT32", "float32": "DT_FLOAT"}
_INPUT_NAMES = [f"w{i}" for i in range(41)] + ["state", "cmd", "x_in"]


def _tensor_meta(dtype: str, shape: list[int]) -> dict:
    strides: list[int] = []
    running = 1
    for dim in reversed(shape):
        strides.append(running)
        running *= dim
    strides.reverse()
    return {
        "dtype": _DTYPE[dtype],
        "sizes": [{"as_int": dim} for dim in shape],
        "requires_grad": False,
        "device": {"type": "cpu", "index": None},
        "strides": [{"as_int": stride} for stride in strides],
        "storage_offset": {"as_int": 0},
        "layout": 7,
    }


def _op_desc(name: str, dtype: str, shape: list[int]) -> dict:
    return {
        "name": name,
        "dtype": _DESC_DTYPE[dtype],
        "shape": {"dim": list(shape)},
        "layout": "ND",
        "deviceType": "ASCEND",
    }


def build_model(profile: str = "16m") -> dict:
    """Return the epair model dict for ``profile`` (``16m`` or ``544m``)."""
    if profile not in ("16m", "544m"):
        raise ValueError(f"unsupported profile: {profile}")
    bank_rows = 544 if profile == "544m" else 16
    shapes = [(bank_rows, _BANK_COLS)] * 41 + [(24576, 1024), (1, 4096), (1, 11264)]
    dtypes = ["uint8"] * 41 + ["float32", "int32", "float32"]
    inputs = [
        {"name": name, "arg": {"as_tensor": {"name": name}}, "kind": 1}
        for name in _INPUT_NAMES
    ]
    tensor_values = {
        name: _tensor_meta(dtype, shape)
        for name, dtype, shape in zip(_INPUT_NAMES, dtypes, shapes)
    }
    tensor_values["y_out"] = _tensor_meta("float32", [1, 11264])
    op = {
        "name": "emoe_q4_full41_0",
        "type": "EmoeQ4Full41",
        "input": [f"{name}:0" for name in _INPUT_NAMES],
        "attr": {"mode": {"i": 0}},
        "inputDesc": [
            _op_desc(name, dtype, shape)
            for name, dtype, shape in zip(_INPUT_NAMES, dtypes, shapes)
        ],
        "outputDesc": [_op_desc("y_out", "float32", [1, 11264])],
    }
    node = {
        "target": "torch.ops.cann_local_lm.emoe_q4_full41.default",
        "inputs": inputs,
        "outputs": [{"as_tensor": {"name": "y_out"}}],
        "metadata": {"torch_fn": "emoe_q4_full41_0"},
        "ascend_ir": {
            "source": "converter",
            "ops": [op],
            "mapping": {
                "inputs": {name: f"{name}:0" for name in _INPUT_NAMES},
                "outputs": {"y_out": "emoe_q4_full41_0:0"},
            },
        },
    }
    graph = {
        "inputs": [{"as_tensor": {"name": name}} for name in _INPUT_NAMES],
        "outputs": [{"as_tensor": {"name": "y_out"}}],
        "nodes": [node],
        "tensor_values": tensor_values,
        "sym_int_values": {},
        "sym_bool_values": {},
        "sym_float_values": {},
        "custom_obj_values": {},
        "is_single_tensor_return": False,
    }
    graph_module = {
        "graph": graph,
        "signature": {
            "input_specs": [
                {"user_input": {"arg": {"as_tensor": {"name": name}}}}
                for name in _INPUT_NAMES
            ],
            "output_specs": [
                {"user_output": {"arg": {"as_tensor": {"name": "y_out"}}}}
            ],
        },
        "module_call_graph": [],
        "metadata": {},
        "treespec_namedtuple_fields": {},
    }
    return {
        "graph_module": graph_module,
        "opset_version": {"aten": 10},
        "range_constraints": {},
        "schema_version": {"major": 8, "minor": 7},
        "verifiers": ["ATEN"],
        "torch_version": "2.7.1+cpu",
    }


def write_epair(output_dir: str | Path, profile: str = "16m") -> None:
    """Write prefill/decode epair JSON and an empty v2 weight index."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = build_model(profile)
    for phase in ("prefill", "decode"):
        path = out / f"{phase}_ep_json_with_ascend_ir.json"
        path.write_text(json.dumps(model, indent=2), encoding="utf-8")
    weight_info = {"blobs": {}, "graphs": {"prefill": {}, "decode": {}, "single": {}}}
    (out / "weight_info.json").write_text(
        json.dumps(weight_info, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Qwen4 prefill/decode epair JSON for EmoeQ4Full41."
    )
    parser.add_argument("--output-dir", required=True, help="epair output directory")
    parser.add_argument(
        "--profile", choices=("16m", "544m"), default="16m", help="weight-bank profile"
    )
    args = parser.parse_args()
    write_epair(args.output_dir, args.profile)
    print(
        f"generated {args.output_dir} profile={args.profile} inputs={len(_INPUT_NAMES)}"
    )


if __name__ == "__main__":
    main()
