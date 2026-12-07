# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Regression coverage for the resident DFlash benchmark driver."""

import hashlib
import struct
from argparse import Namespace
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from examples.scripts.dflash_validation import benchmark


@pytest.fixture
def resident_args(tmp_path):
    inputs = tmp_path / "prompt inputs"
    inputs.mkdir()
    cases = {}
    for name in ("zh_short", "en_short"):
        payload = struct.pack("<q", 7)
        (inputs / f"{name}.tokens").write_bytes(payload)
        (inputs / f"{name}.pos").write_bytes(struct.pack("<q", 0))
        cases[name] = {"ids": [7], "sha256": hashlib.sha256(payload).hexdigest()}
    benchmark.dump(
        inputs / "manifest.json",
        dict(model="test", cases=cases, capacity=64, eos_ids=[99], window=None),
    )
    for path in ("ordinary", "dflash", "bin"):
        (tmp_path / path).mkdir()
    for mode in benchmark.MODES:
        for file in ("model.pte", benchmark.PTD):
            (tmp_path / mode / file).touch()
    for prefix in ("stateful", "dflash"):
        (tmp_path / "bin" / f"executorch_npu_{prefix}_runner").touch()

    return Namespace(
        inputs=inputs,
        output=tmp_path / "out",
        bin_dir=tmp_path / "bin",
        ordinary_package=tmp_path / "ordinary",
        dflash_package=tmp_path / "dflash",
        cases=None,
        mode="both",
        tokens=4,
        draft_tokens=4,
        device_id=1,
        warmups=1,
        repeats=2,
    )


def test_resident_benchmark_runs_once_per_mode(resident_args, monkeypatch):
    args = resident_args
    inputs = args.inputs
    cases = benchmark.load(inputs / "manifest.json")["cases"]
    calls = []

    def runner(command, *, stdout, stderr, env):
        calls.append(command)
        assert env["CANN_SESSION_TIMING"] == "1"
        plan = Path(command[command.index("--benchmark-manifest") + 1]).read_text()
        assert len(plan.splitlines()) == 2 and f'"{inputs}/zh_short.tokens"' in plan
        dflash = command[0].endswith("_dflash_runner")
        for case in cases:
            for trial in (-1, 0, 1):
                print(f"ASCEND_BENCHMARK_TRIAL case={case} trial={trial}", file=stdout)
                duration = 2 if dflash else 4
                print(
                    f"ASCEND_SESSION_TIMING request_ms={duration} ttft_ms=1 decode_ms={duration - 1}",
                    file=stdout,
                )
                print("ASCEND_SESSION_TOKEN token_id=99", file=stdout)
                if dflash:
                    print(
                        "ASCEND_SPECULATIVE_STATS candidates=0 accepted_drafts=0",
                        file=stdout,
                    )
        return CompletedProcess(command, 0)

    monkeypatch.setattr(benchmark.subprocess, "run", runner)
    assert benchmark.run(args) == 0
    assert len(calls) == 2
    summary = benchmark.load(args.output / "summary.json")
    assert summary["measurement"] == "resident"
    assert summary["groups"]["all"]["request_ms_geomean"] == 2
    assert summary["groups"]["all"]["all_tokens_exact"]
    assert (args.output / "ordinary.complete").is_file()
    (args.output / "dflash.complete").unlink()
    with pytest.raises(ValueError, match="both resident modes must complete"):
        benchmark.report_results(args.output)
