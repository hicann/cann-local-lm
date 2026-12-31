# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU checks for the shared AIR package and MTP verification slices."""

import hashlib
import json
import struct
from pathlib import Path

import pytest


@pytest.fixture
def air(monkeypatch):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "cann_local_lm/models/qwen4"))
    from compiler import epair_air

    return epair_air


def test_shared_bank_round_trip(air, tmp_path):
    package = air.AirPackage(tmp_path / "source", None)
    for offset, data in ((0, b"first"), (512, b"second")):
        key = hashlib.sha256(data).hexdigest()
        span = {"size": len(data), "offset": offset}
        assert package.store(key, data) == span
        assert package.store(key, data) == span
    package.finish()
    index = package.root / "weight_layout.json"
    reuse = air.AirPackage(tmp_path / "reuse", None, package.bank, index)
    assert reuse.bank.samefile(package.bank)
    assert reuse.store(key, data) == span
    assert reuse.store(hashlib.sha256(b"new").hexdigest(), b"new") is None
    assert package.bank.stat().st_size == 1024
    with package.bank.open("r+b") as stream:
        stream.write(b"x")
    with pytest.raises(ValueError, match="checksum"):
        air.verified_layout(package.bank, index)


def test_reject_overlapping_layout(air, tmp_path):
    bank = tmp_path / "bank"
    bank.write_bytes(bytes(512))
    index = tmp_path / "index"
    index.write_text(
        json.dumps(
            {
                hashlib.sha256(bytes(n)).hexdigest(): {"offset": 0, "size": n}
                for n in (2, 4)
            }
        )
    )
    with pytest.raises(ValueError, match="range"):
        air.verified_layout(bank, index)


@pytest.mark.parametrize("slot", [0, 4, 8, 12, 13])
def test_verify_slice(air, slot):
    ge = air.ge
    graph = ge.GraphDef()
    op = graph.op.add(name="verify", type="StridedSlice")
    op.input.append("x:0")
    op.input_desc.add(dtype=ge.DT_FLOAT16, layout="ND").shape.dim.extend([16, 2048])
    op.output_desc.add(dtype=ge.DT_FLOAT16, layout="ND").shape.dim.extend([4, 2048])
    for name, values in (
        ("begin", (slot, 0)),
        ("end", (slot + 4, 2048)),
        ("step", (1, 1)),
    ):
        node = graph.op.add(name=name, type="Const")
        node.attr["value"].t.data = struct.pack("<ii", *values)
        op.input.append(name + ":0")
        op.input_desc.add(dtype=ge.DT_INT32, layout="ND").shape.dim.append(2)
    if slot == 13:
        with pytest.raises(ValueError, match="verification slice"):
            air._lower_transfers(graph, 4)
        return
    air._lower_transfers(graph, 4)
    assert op.type == "CastTransposeSliceLocalLM"
    assert op.attr["tail_slot"].i == slot
    assert list(op.input) == ["x:0"]


def test_private_weight_and_control_staging(air, tmp_path, monkeypatch):
    from graph.native_graph import epair_metadata, graph_writer

    bank = tmp_path / "shared"
    bank.write_bytes(bytes(512))
    index = tmp_path / "index"
    shared = hashlib.sha256(bytes(2)).hexdigest()
    index.write_text(json.dumps({shared: {"offset": 0, "size": 2}}))
    package = air.AirPackage(tmp_path / "pkg", None, bank, index)
    writer = graph_writer(Path(air.__file__).resolve().parents[1] / "fused_ops")
    graph = writer(epair_metadata(), bank=package)
    graph.input("known", "DT_FLOAT16", [1], bytes(2))
    graph.input("new", "DT_FLOAT16", [1], b"ab")
    graph.input("index", "DT_INT32", [1], bytes(4))
    ep = tmp_path / "epair"
    graph.save(ep, ["new"])
    private = hashlib.sha256(b"ab").hexdigest()

    def compile_stub(directory, layout, config, output, tag, rows):
        output.mkdir()
        aliases, used, _ = air._stage(directory, layout, output)
        assert aliases == {"known": shared, "new": private}
        assert used[private] == {"offset": 512, "size": 2}
        assert (output / "data.bin").read_bytes() == bytes(4)
        return output / "model.omc", used

    monkeypatch.setattr(air, "compile_gear", compile_stub)
    package.compile("verify_s4", 4, ep, tmp_path / "work")
    assert package.extra["verify_s4"].read_bytes() == b"ab" + bytes(4094)
    assert bank.read_bytes() == bytes(512)
