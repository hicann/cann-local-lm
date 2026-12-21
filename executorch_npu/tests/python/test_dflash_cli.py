# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Exercise the old session CLI and explicit DFlash dispatch without a device."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.common import dflash_cli, inference
from examples.gemma4.inference import session as gemma_session
from examples.qwen3_5.inference import session as qwen_session


@pytest.mark.parametrize("entry", [gemma_session.main, qwen_session.main])
@pytest.mark.parametrize(
    ("env_path", "flags", "expected"),
    [
        (None, ["--model-path", "cli"], "cli"),
        (None, ["--provider", "dflash", "--model-path", "cli"], "cli"),
        ("env", [], "env"),
        ("env", ["--model-path", "cli"], "cli"),
    ],
)
def test_session_entry_resolves_model_path(
    monkeypatch, entry, env_path, flags, expected
):
    from examples.common.speculative import run

    received = []
    if env_path is None:
        monkeypatch.delenv("MODEL_PATH", raising=False)
    else:
        monkeypatch.setenv("MODEL_PATH", env_path)
    monkeypatch.setattr(sys, "argv", ["session", *flags])
    monkeypatch.setattr(
        inference, "run_session", lambda **kwargs: received.append(kwargs["model_path"])
    )
    monkeypatch.setattr(
        run, "run_dflash_session", lambda args: received.append(args.model_path)
    )

    entry()

    assert received == [Path(expected)]


@pytest.mark.parametrize("entry", [gemma_session.main, qwen_session.main])
def test_session_entry_requires_checkpoint_after_parsing(monkeypatch, capsys, entry):
    monkeypatch.delenv("MODEL_PATH", raising=False)
    monkeypatch.setattr(sys, "argv", ["session", "--help"])
    with pytest.raises(SystemExit) as help_exit:
        entry()
    assert help_exit.value.code == 0

    monkeypatch.setattr(sys, "argv", ["session"])
    with pytest.raises(SystemExit) as error_exit:
        entry()
    assert error_exit.value.code == 2
    assert "pass --model-path or set MODEL_PATH" in capsys.readouterr().err


@pytest.mark.parametrize("flags", [[], ["--provider", "off"]])
def test_ordinary_session_defaults(monkeypatch, flags):
    received = {}
    monkeypatch.setattr(sys, "argv", ["session", *flags])
    monkeypatch.setattr(
        inference, "run_session", lambda **kwargs: received.update(kwargs)
    )

    inference.main(
        Path("checkpoint"), Path("pte"), min_prefill_len=2, default_namespace="gemma"
    )

    assert received["runner"] == Path("build/release/executorch_npu_stateful_runner")
    assert received["pte_dir"] == Path("pte")
    assert received["max_seq_len"] == 2048


def test_draft_parameters_require_explicit_provider():
    parser = argparse.ArgumentParser()
    dflash_cli.add_capture_arguments(parser)
    assert not dflash_cli.capture_dflash(parser.parse_args([]))
    args = parser.parse_args(["--draft-model", "draft"])
    with pytest.raises(ValueError, match="--provider dflash"):
        dflash_cli.capture_dflash(args)


def test_session_forwards_dflash_parameters(monkeypatch):
    from examples.common.speculative import run

    received = []
    monkeypatch.setattr(run, "run_dflash_session", received.append)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "session",
            "--provider",
            "dflash",
            "--draft-tokens",
            "3",
            "--runner",
            "/bin/dflash",
        ],
    )
    inference.main(
        Path("checkpoint"), Path("pte"), min_prefill_len=4, default_namespace="qwen"
    )

    (args,) = received
    assert run._command(args, Path("tokens.bin")) == [
        "/bin/dflash",
        "pte",
        "tokens.bin",
        "32",
        "0",
        "qwen",
        "--provider",
        "dflash",
        "--draft-tokens",
        "3",
    ]


def test_session_rejects_incompatible_package(monkeypatch):
    from examples.common.speculative import run

    metadata = {
        "max_seq_len": 32,
        "checkpoint_files": {"target": {"config.json": "one"}},
        "decoding": {"max_draft_tokens": 3},
    }
    args = argparse.Namespace(
        pte_dir=Path("pte"), model_path=Path("model"), max_seq_len=None, draft_tokens=4
    )
    monkeypatch.setattr(run, "read_package", lambda directory, verify: metadata)
    monkeypatch.setattr(
        run, "checkpoint_fingerprint", lambda path: {"config.json": "two"}
    )
    with pytest.raises(ValueError, match="model-path"):
        run._session_metadata(args)
    monkeypatch.setattr(
        run, "checkpoint_fingerprint", lambda path: {"config.json": "one"}
    )
    with pytest.raises(ValueError, match="draft-tokens"):
        run._session_metadata(args)


def _fake_tokenizer(eos_token_id=None):
    return SimpleNamespace(
        eos_token_id=eos_token_id,
        apply_chat_template=lambda messages, tokenize, add_generation_prompt: messages[
            0
        ]["content"],
        encode=lambda text, add_special_tokens: [10, 11, 12, 13],
        decode=lambda ids, skip_special_tokens: "ok",
    )


def test_ordinary_session_passes_eos_tokens_from_generation_config(
    monkeypatch, tmp_path
):
    (tmp_path / "config.json").write_text(
        json.dumps({"text_config": {"eos_token_id": 1}, "eos_token_id": 99})
    )
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [1, 106, 1]})
    )
    captured = {}

    def fake_run(command, capture_output):
        captured["command"] = command
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=b"ASCEND_SESSION_TOKEN index=0 token_id=42\n",
            stderr=b"",
        )

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(
                from_pretrained=lambda path, local_files_only: _fake_tokenizer(
                    eos_token_id=7
                )
            )
        ),
    )
    monkeypatch.setattr(inference.subprocess, "run", fake_run)

    inference.run_session(
        model_path=tmp_path,
        pte_dir=tmp_path / "pte",
        prompt="hi",
        runner=Path("/bin/stateful"),
        max_new_tokens=16,
        max_seq_len=64,
        device_id=0,
        state_namespace="ns",
        min_prefill_len=2,
        mask_window=512,
    )

    assert captured["command"][-6:] == [
        "--mask-window",
        "512",
        "--eos-token",
        "1",
        "--eos-token",
        "106",
    ]


@pytest.mark.parametrize(
    ("files", "tokenizer_eos", "expected"),
    [
        ({"config.json": {"text_config": {"eos_token_id": 248044}}}, 9, [248044]),
        ({"config.json": {"eos_token_id": [1, 106]}}, 9, [1, 106]),
        ({"generation_config.json": {"eos_token_id": []}}, 9, []),
        (
            {
                "config.json": {"eos_token_id": 5},
                "generation_config.json": {"eos_token_id": None},
            },
            9,
            [5],
        ),
        ({}, 42, [42]),
        ({}, None, []),
    ],
)
def test_eos_token_ids_resolution(tmp_path, files, tokenizer_eos, expected):
    for name, payload in files.items():
        (tmp_path / name).write_text(json.dumps(payload))
    assert (
        inference._eos_token_ids(tmp_path, _fake_tokenizer(tokenizer_eos)) == expected
    )


def test_eos_token_ids_rejects_invalid_values(tmp_path):
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [1, True]})
    )
    with pytest.raises(ValueError, match="invalid eos_token_id"):
        inference._eos_token_ids(tmp_path)
