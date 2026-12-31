# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Qwen4 X90 weight-input export guardrails."""

import os
import sys
from pathlib import Path

import pytest

MODEL = Path(__file__).resolve().parents[2] / "cann_local_lm/models/qwen4"
sys.path.insert(0, str(MODEL))
from compiler.inspect_omc import schema  # noqa: E402
from weight_inputs import _read, main, port, task_args  # noqa: E402


def test_port_bounds():
    pb = schema((MODEL / "compiler/schema/ge_ir_pb2.py").resolve())
    data = pb.OpDef(type="Data")
    data.input_desc.add()
    data.output_desc.add()
    node = port(data, "q4w_b0", 117, 1024, 1952823808)
    assert node.output_i[0] == 1024 and node.attr["index"].i == 117
    assert node.input_desc[0].size == 1952823808
    assert node.output_desc[0].size == 1952823840
    for length in (0, 511, 2**31):
        with pytest.raises(ValueError):
            port(data, "q4w_b0", 117, 1024, length)


def test_invalid_layout(tmp_path, monkeypatch):
    (tmp_path / "segment_map.json").write_text("{}")
    monkeypatch.setattr(
        sys, "argv", ["weight_inputs", str(tmp_path), str(tmp_path / "out")]
    )
    with pytest.raises(ValueError, match="40 layers"):
        main()
    assert not (tmp_path / "out").exists()


@pytest.mark.skipif(
    not os.environ.get("QWEN4_X90_OMC"), reason="requires X90 OMC export"
)
def test_all_graphs(tmp_path, monkeypatch):
    source = Path(os.environ["QWEN4_X90_OMC"])
    monkeypatch.setattr(
        sys, "argv", ["weight_inputs", str(source), str(tmp_path / "out")]
    )
    main()
    for path in source.glob("*.omc"):
        _, _, _, _, sections, _, count = _read(path.read_bytes())
        total = 0
        for part in [
            tmp_path / "out" / path.name,
            tmp_path / "out" / (path.name + ".tail"),
        ]:
            if not part.exists():
                continue
            model, wrapper, control, _, new, physical, n = _read(part.read_bytes())
            total += n
            assert control == bytes(1024)
            assert dict(new)[2] == dict(sections)[2]
            assert not any(o.type == "FileConstant" for g in model.graph for o in g.op)
            assert len(wrapper.input) <= 200
            assert model.attr["memory_size"].i < 2**32
            assert any(x.startswith("q4w_") for x in wrapper.input)
            ops = [
                o
                for o in model.graph[1].op
                if "_kernelname" in o.attr and o.attr["_kernelname"].s
            ]
            rows = task_args(physical, lambda i, j, x: x)[1]
            if path.stem.startswith("prefill") and part == tmp_path / "out" / path.name:
                # The length crosses the split but the first half also consumes it.
                producer = next(
                    i for i, o in enumerate(ops) if o.name == "model_calc_live"
                )
                for i, op in enumerate(ops):
                    for j, src in enumerate(op.input):
                        if src == "model_calc_live:1":
                            assert (
                                rows[i][j]
                                == rows[producer][len(ops[producer].input_i) + 1]
                            )
        assert count == total
