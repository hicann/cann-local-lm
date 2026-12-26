# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Test rejection of invalid MMLU log and reference scores."""

import json
import subprocess
import sys
from pathlib import Path

import pytest


REPORT = Path(__file__).resolve().parents[2] / "examples/common/mmlu/report.py"


def run_report(tmp_path, score, reference=None):
    samples = tmp_path / "samples.jsonl"
    samples.write_text(json.dumps({"id": 0, "subject": "math", "answer": "B"}) + "\n")
    log = tmp_path / "scores.log"
    log.write_text(f"ASCEND_BATCH_SCORES id=0 A={score} B=-1 C=-2 D=-3\n")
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
            *(["--reference", str(reference)] if reference else []),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    return result, log, output


@pytest.mark.parametrize("score", ["nan", "inf", "-inf", "1e9999"])
def test_report_rejects_nonfinite_choice_scores(tmp_path, score):
    result, log, output = run_report(tmp_path, score)
    assert result.returncode != 0
    assert f"non-finite choice score for sample 0 in {log}" in result.stderr
    assert not output.exists()
    assert not output.with_suffix(".jsonl").exists()


def test_report_keeps_finite_negative_scores(tmp_path):
    result, _, output = run_report(tmp_path, "-4")
    assert result.returncode == 0, result.stderr
    assert json.loads(output.read_text())["correct"] == 1
    record = json.loads(output.with_suffix(".jsonl").read_text())
    assert record["prediction"] == "B"
    assert record["scores"]["A"] == -4.0


@pytest.mark.parametrize("score", ["NaN", "Infinity", "-Infinity", "1e9999", "-4"])
def test_reference_scores(tmp_path, score):
    reference = tmp_path / "reference.jsonl"
    reference.write_text(
        '{"id":0,"subject":"math","answer":"B","prediction":"B",'
        '"correct":true,"scores":{"A":' + score + "}}\n"
    )
    result, _, output = run_report(tmp_path, "-4", reference)
    if score == "-4":
        assert result.returncode == 0, result.stderr
        assert output.exists()
    else:
        assert result.returncode != 0
        assert "non-finite reference score for sample 0, choice A" in result.stderr
        assert not output.exists()


@pytest.mark.parametrize("scores", [None, [], {"A": None}, {"A": "bad"}, {"A": True}])
def test_invalid_reference_scores(tmp_path, scores):
    reference = tmp_path / "reference.jsonl"
    reference.write_text(json.dumps({"id": 0, "scores": scores}) + "\n")
    result, _, output = run_report(tmp_path, "-4", reference)
    assert result.returncode != 0
    expected = (
        "invalid reference score for sample 0, choice A"
        if isinstance(scores, dict)
        else "invalid reference scores for sample 0"
    )
    assert f"ValueError: {expected}: {reference}" in result.stderr
    assert not output.exists()
