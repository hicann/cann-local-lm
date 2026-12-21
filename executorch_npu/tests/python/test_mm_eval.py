# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Pure-CPU unit tests for the unified multimodal evaluation suite (mm_eval)."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest


MM_EVAL_DIR = Path(__file__).resolve().parents[2] / "examples" / "common" / "mm_eval"


def _load_mm_eval_module(name: str):
    if str(MM_EVAL_DIR) not in sys.path:
        sys.path.insert(0, str(MM_EVAL_DIR))
    spec = importlib.util.spec_from_file_location(
        f"_mm_eval_test_{name}", MM_EVAL_DIR / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_device_id_and_batch_tokens(tmp_path: Path) -> None:
    common = _load_mm_eval_module("_common")
    assert common.parse_device_id("npu:0") == 0
    assert common.parse_device_id("npu:3") == 3
    assert common.parse_device_id("npu") == 0
    assert common.parse_device_id("cpu") == 0

    tok_file = tmp_path / "tokens.txt"
    tok_file.write_text(
        "noise line\n"
        "MM_BATCH_TOKENS id=0 stopped=eos tokens=10,20,30\n"
        "MM_BATCH_TOKENS id=1 stopped=eos tokens=\n",
        encoding="utf-8",
    )
    parsed = common.parse_batch_tokens(tok_file)
    assert parsed == {0: [10, 20, 30], 1: []}


def test_extract_choice_word_boundaries_no_false_positives() -> None:
    common = _load_mm_eval_module("_common")
    opts = ["red", "blue", "green", "yellow"]
    assert common.extract_choice("The final answer is C.", opts) == "C"
    assert common.extract_choice("Option (B)", opts) == "B"
    assert common.extract_choice("D. yellow", opts) == "D"
    assert common.extract_choice("A", opts) == "A"
    # Must NOT mis-parse ordinary English words starting with A-J
    assert common.extract_choice("The answer is because it looks bright.", opts) is None
    assert common.extract_choice("The answer is correct.", opts) is None
    assert common.extract_choice("A person is walking outside.", opts) is None
    assert common.extract_choice("The answer is a dog.", opts) is None
    assert common.extract_choice("The best option is a cat.", opts) is None
    assert common.extract_choice("**B.** A dog is running.", opts) == "B"
    assert common.extract_choice("Final answer is **C**.", opts) == "C"
    # Short numeric options must use word boundaries
    num_opts = ["1", "2", "3", "4"]
    assert common.extract_choice("There are 12 apples.", num_opts) is None
    assert common.extract_choice("The count is 2.", num_opts) == "B"


def test_extract_choice_lowercase_and_explanations() -> None:
    common = _load_mm_eval_module("_common")
    opts = ["w", "x", "y", "z"]
    # A lowercase letter is the same choice as its uppercase form.
    for text in ("b", "b.", "(b)", "answer is b"):
        assert common.extract_choice(text, opts) == "B"
    # The article and the pronoun are still not choices.
    assert common.extract_choice("answer is a dog.", opts) is None
    assert common.extract_choice("I think B is right.", opts) == "B"
    # Letters quoted in an explanation are not the answer.
    for text in (
        "B because A is wrong.",
        "B (A is wrong).",
        "The answer: B because A and C are wrong.",
        "Final answer: B (A is incorrect).",
    ):
        assert common.extract_choice(text, opts) == "B"
    # Letters mentioned before the answer are not the answer.
    for text in (
        "Between A and B, I choose B.",
        "Since C is wrong, B.",
        "Not A, it is B.",
    ):
        assert common.extract_choice(text, opts) == "B"


def test_extract_choice_digit_options_are_whole_numbers() -> None:
    common = _load_mm_eval_module("_common")
    opts = ["1", "2", "3", "4", "5"]
    assert common.extract_choice("The value is 5.5", opts) is None
    assert common.extract_choice("pi is 3.14", opts) is None
    assert common.extract_choice("The answer is 5.", opts) == "E"
    with_decimal = ["1", "2", "3", "4", "5", "5.5"]
    assert common.extract_choice("The value is 5.5", with_decimal) == "F"
    assert common.extract_choice("The answer is 5.", with_decimal) == "E"


def test_covost_tokenize_13a_and_empty_audio() -> None:
    covost = _load_mm_eval_module("covost")
    toks = covost._tokenize_13a("Hello, world.")
    assert toks == ["Hello", ",", "world", "."]
    assert covost._tokenize_13a("well-known") == ["well", "-", "known"]
    bleu = covost._corpus_bleu_13a(
        ["Hello, this is a test sentence."], ["Hello, this is a test sentence."]
    )
    assert bleu == pytest.approx(100.0, abs=1e-4)

    empty = covost.to_16k_mono(np.zeros((0,), dtype=np.float32), 16000)
    assert empty.size == 0 and empty.dtype == np.float32


def test_ocrbench_score_and_compare(tmp_path: Path, monkeypatch) -> None:
    ocr = _load_mm_eval_module("ocrbench")

    class _FakeTok:
        def decode(self, ids, skip_special_tokens=True):
            return {1: "HELLO", 2: "WRONG", 3: "WORLD"}.get(ids[0], "") if ids else ""

    class _FakeAutoTok:
        @staticmethod
        def from_pretrained(model_path, local_files_only=True):
            return _FakeTok()

    monkeypatch.setitem(
        sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=_FakeAutoTok)
    )

    meta_p = tmp_path / "meta.jsonl"
    meta_p.write_text(
        "\n".join(
            json.dumps(m)
            for m in [
                {
                    "id": 0,
                    "question_type": "Regular Text Recognition",
                    "answers": ["hello"],
                },
                {
                    "id": 1,
                    "question_type": "Regular Text Recognition",
                    "answers": ["world"],
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tok_a = tmp_path / "a.txt"
    tok_b = tmp_path / "b.txt"
    tok_a.write_text(
        "MM_BATCH_TOKENS id=0 stopped=eos tokens=1\n"
        "MM_BATCH_TOKENS id=1 stopped=eos tokens=2\n",
        encoding="utf-8",
    )
    tok_b.write_text(
        "MM_BATCH_TOKENS id=0 stopped=eos tokens=1\n"
        "MM_BATCH_TOKENS id=1 stopped=eos tokens=3\n",
        encoding="utf-8",
    )
    buf = io.StringIO()
    ocr.run_score(tok_a, meta_p, "/unused", compare_path=tok_b, out_stream=buf)
    out = buf.getvalue()
    assert "=== OCRBench score: 1/2 ===" in out
    assert "delta -1" in out
    assert "agreement with b.txt: 1/2 = 50.0%" in out


def test_run_mc_score_agreement_checks_choice_not_just_correctness(
    tmp_path: Path, monkeypatch
) -> None:
    common = _load_mm_eval_module("_common")

    class _FakeTok:
        def decode(self, ids, skip_special_tokens=True):
            return {1: "B", 2: "C", 3: "A"}.get(ids[0], "") if ids else ""

    class _FakeAutoTok:
        @staticmethod
        def from_pretrained(model_path, local_files_only=True):
            return _FakeTok()

    monkeypatch.setitem(
        sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=_FakeAutoTok)
    )

    meta_p = tmp_path / "meta.jsonl"
    meta_p.write_text(
        json.dumps(
            {
                "id": 0,
                "subject": "Math",
                "split": "validation",
                "question_type": "multiple-choice",
                "options": ["x", "y", "z"],
                "answer": "A",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    tok_a = tmp_path / "a.txt"
    tok_b = tmp_path / "b.txt"
    # Both wrong (A is gold), but A predicts B and B predicts C -> agreement must be 0/1!
    tok_a.write_text("MM_BATCH_TOKENS id=0 stopped=eos tokens=1\n", encoding="utf-8")
    tok_b.write_text("MM_BATCH_TOKENS id=0 stopped=eos tokens=2\n", encoding="utf-8")
    buf = io.StringIO()
    common.run_mc_score(tok_a, meta_p, "/unused", compare_path=tok_b, out_stream=buf)
    out = buf.getvalue()
    assert "agreement 0/1 = 0.0%" in out
