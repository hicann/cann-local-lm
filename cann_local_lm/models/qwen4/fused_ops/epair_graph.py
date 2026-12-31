# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Write the isolated shared-expert EPair and content-addressed weight index."""

from copy import deepcopy
from hashlib import sha256
import json
from math import prod


DTYPES = {
    "DT_UINT8": (1, 1),
    "DT_INT8": (2, 1),
    "DT_INT32": (4, 4),
    "DT_INT64": (5, 8),
    "DT_FLOAT16": (6, 2),
    "DT_FLOAT": (7, 4),
    "DT_BOOL": (12, 1),
    "DT_UINT16": (28, 2),
    "DT_UINT64": (100, 8),
}


def tensor(name):
    return {"as_tensor": {"name": name}}


_TK0_DEFER_SUFFIXES = (
    "_project_conv_weight",
    "_project_conv_group_scales",
    "_qkv_conv_weight",
    "_qkv_conv_group_scales",
    "_output_z_weight",
    "_output_z_group_scales",
    "_attention_out_weight",
    "_attention_out_group_scales",
    "readout_head_weight",
    "readout_head_group_scales",
)


class ProbeGraph:
    def __init__(self, archive, *, bank=None, defer_tk0_w4a8=False):
        self.bank = bank
        self.defer_tk0_w4a8 = bool(defer_tk0_w4a8)
        self.document = deepcopy(
            {k: v for k, v in archive.items() if k != "graph_module"}
        )
        self.graph = dict(
            inputs=[],
            outputs=[],
            nodes=[],
            tensor_values={},
            sym_int_values={},
            sym_bool_values={},
            is_single_tensor_return=False,
            custom_obj_values={},
            sym_float_values={},
        )
        self.signature = {"input_specs": [], "output_specs": []}
        self.document["graph_module"] = dict(
            graph=self.graph,
            signature=self.signature,
            module_call_graph=[],
            metadata={},
            treespec_namedtuple_fields={},
        )
        self.aliases, self.blobs, self.payload, self.producers = {}, {}, bytearray(), {}

    def declare(self, name, dtype, shape):
        strides = [prod(shape[i + 1 :]) for i in range(len(shape))]
        self.graph["tensor_values"][name] = {
            "dtype": DTYPES[dtype][0],
            "sizes": [{"as_int": dim} for dim in shape],
            "strides": [{"as_int": step} for step in strides],
            "storage_offset": {"as_int": 0},
            "layout": 7,
            "requires_grad": False,
            "device": {"type": "cpu", "index": None},
        }

    def input(self, name, dtype, shape, data):
        self.declare(name, dtype, shape)
        self.graph["inputs"].append(tensor(name))
        signature = self.signature["input_specs"]
        if data is None:
            signature.append({"user_input": {"arg": tensor(name)}})
        else:
            if len(data) != prod(shape) * DTYPES[dtype][1]:
                raise ValueError(f"Unexpected physical bytes for {name}")
            signature.append(
                {"parameter": {"arg": {"name": name}, "parameter_name": name}}
            )
            digest = sha256(data).hexdigest()
            if digest not in self.blobs:
                # The HC fusion pass (and unified TK=1 repack pass) reads these matrices from local payload before linking.
                local = (
                    dtype in ("DT_INT32", "DT_INT64")
                    or name.endswith(("_down_weight", "_inject_weight", "_up_weight"))
                    or (self.defer_tk0_w4a8 and name.endswith(_TK0_DEFER_SUFFIXES))
                )
                span = (
                    None
                    if local or self.bank is None
                    else self.bank.store(digest, data)
                )
                if span is None:
                    span = dict(
                        bin="weights.bin", offset=len(self.payload), size=len(data)
                    )
                    self.payload.extend(data)
                else:
                    span = dict(span, bin="weight_0.weight")
                self.blobs[digest] = dict(
                    span, sha256=digest, format="ND", _is_weight=True
                )
            self.aliases[name] = digest
        self.producers[name] = name + ":0"

    def operator(self, native, inputs, outputs):
        output_map = {name: f"{native['name']}:{i}" for i, name in enumerate(outputs)}
        input_map = {name: self.producers[name] for name in inputs}
        native["input"] = [input_map[name] for name in inputs]
        self.graph["nodes"].append(
            {
                "target": "torch.ops.aten.mm.default",
                "inputs": [
                    {"name": desc["name"], "arg": tensor(name), "kind": 1}
                    for name, desc in zip(inputs, native["inputDesc"], strict=True)
                ],
                "outputs": list(map(tensor, outputs)),
                "metadata": {},
                "is_hop_single_tensor_return": None,
                "ascend_ir": {
                    "source": "converter",
                    "ops": [native],
                    "mapping": {"inputs": input_map, "outputs": output_map},
                },
            }
        )
        self.producers.update(output_map)

    def save(self, directory, outputs):
        self.graph["outputs"] = list(map(tensor, outputs))
        self.signature["output_specs"] = [
            {"user_output": {"arg": tensor(name)}} for name in outputs
        ]
        directory.mkdir()
        (directory / "weights.bin").write_bytes(self.payload)
        index = {"graphs": {"prefill": self.aliases}, "blobs": self.blobs}
        for name, document in (
            ("prefill_ep_json_with_ascend_ir.json", self.document),
            ("weight_info.json", index),
        ):
            (directory / name).write_text(
                json.dumps(document, separators=(",", ":")) + "\n"
            )
