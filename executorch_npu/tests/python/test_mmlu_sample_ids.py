# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Check sample ID uniqueness and score coverage in MMLU reports."""

import json
import subprocess
import sys
from pathlib import Path

import pytest


REPORT = Path(__file__).resolve().parents[2] / "examples/common/mmlu/report.py"


@pytest.mark.parametrize(
    "ids, expected",
    [
        ([0, 0], "sample file contains duplicate ids: [0]"),
        ([0, "1"], "sample ID must be an integer"),
        ([7, 3], None),
        ([0, 2], "missing IDs: [2], unexpected IDs: [1]"),
        ([1, 0], None),
    ],
)
def test_sample_id_coverage(tmp_path, ids, expected):
    samples = tmp_path / "samples.jsonl"
    samples.write_text(
        "".join(
            json.dumps({"id": i, "subject": "math", "answer": "B"}) + "\n" for i in ids
        )
    )
    log = tmp_path / "scores.log"
    log.write_text(
        "".join(
            f"ASCEND_BATCH_SCORES id={i} A=-1 B=0 C=-2 D=-3\n"
            for i in (ids if expected is None else (0, 1))
        )
    )
    output = tmp_path / "report.json"
    result = subprocess.run(
        [
            sys.executable,
            str(REPORT),
            "--samples",
            str(samples),
            "--logs",
            str(log),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if expected is None:
        assert result.returncode == 0, result.stderr
        assert json.loads(output.read_text())["correct"] == 2
    else:
        assert result.returncode != 0
        assert expected in result.stderr
        assert not output.exists()
