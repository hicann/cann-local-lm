# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Unit tests for Stage 3: CannLmBackend, serve_cli, and `cllm serve` dispatch."""

from __future__ import annotations

import asyncio
import json
import types

import pytest

from cann_local_lm import cli
from cann_local_lm._enums import FinishReason as EngFinishReason
from cann_local_lm._enums import Status as EngStatus
from cann_local_lm.config import load_config
from cann_local_lm.exceptions import CannLmStatusError
from cann_local_lm_serving import serve_cli
from cann_local_lm_serving.backend import EngineBackend
from cann_local_lm_serving.cann_backend import CannLmBackend
from cann_local_lm_serving.config import ServerConfig
from cann_local_lm_serving.runtime import OrchestratedInferenceService
from cann_local_lm_serving.service import (
    BadRequestError,
    ChatCompletionInput,
    ChatMessage,
    FinishReason,
    InternalServerError,
    SamplingOptions,
)


def _write_config(tmp_path, *, max_io_tokens=2048, server=None):
    d = tmp_path / "gemma4-demo"
    d.mkdir()
    (d / "model.json").write_text(
        json.dumps({"model_config": {"max_io_tokens": max_io_tokens}}), encoding="utf-8"
    )
    for name in ("tokenizer.json", "prefill.omc", "decode.omc"):
        (d / name).write_text("{}", encoding="utf-8")
    for name in ("pw", "dw"):
        (d / name).mkdir()
    raw = {
        "tokenizer_type": "hf",
        "tokenizer_path": str(d / "tokenizer.json"),
        "model_path_prefill": str(d / "prefill.omc"),
        "model_path_decode": str(d / "decode.omc"),
        "model_meta_config": str(d / "model.json"),
        "model_weight_dir_prefill": str(d / "pw"),
        "model_weight_dir_decode": str(d / "dw"),
        "sentences": [
            {
                "prompt": "hi",
                "maxGenTokens": 64,
                "topK": 40,
                "topP": 0.9,
                "temperature": 0.7,
                "seed": 7,
                "repetitionPenalty": 1.1,
                "stopSeq": ["</s>"],
            }
        ],
    }
    if server is not None:
        raw["server"] = server
    cfg_path = d / "testcase.json"
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    return cfg_path, load_config(str(cfg_path))


def _fake_mod(
    *,
    finish=EngFinishReason.STOP_TOKEN,
    wait_status=None,
    wait_msg=None,
    tokens=("你", "好"),
):
    rec = {"engines": [], "calls": []}

    class _Req:
        def __init__(self, cb):
            self._cb, self.cancelled, self.closed = cb, False, False

        def cancel(self):
            self.cancelled = True

        def wait(self):
            if wait_status is not None:
                raise CannLmStatusError(wait_status, "RequestWait", wait_msg)
            if self.cancelled:
                raise CannLmStatusError(EngStatus.CANCELED, "RequestWait")
            for idx, piece in enumerate(tokens, 1):
                if self._cb:
                    self._cb(idx, piece)
            return types.SimpleNamespace(
                token_ids=list(range(len(tokens))),
                text="".join(tokens),
                finish_reason=finish,
            )

        def close(self):
            self.closed = True

    class _Eng:
        def __init__(self, artifact=None, options=None, lib_path=None):
            self.lib_path, self.closed, self.contexts, self.reqs = (
                lib_path,
                False,
                set(),
                [],
            )
            rec["engines"].append(self)

        def create_context(self):
            cid = max(self.contexts, default=0) + 1
            self.contexts.add(cid)
            return types.SimpleNamespace(id=cid)

        def set_context(self, cid):
            if cid not in self.contexts:
                raise CannLmStatusError(EngStatus.NOT_FOUND, "ExecutorSetContext")

        def destroy_context(self, cid):
            self.contexts.discard(cid)

        def generate_async(
            self,
            prompt,
            sampling_params=None,
            max_tokens=0,
            stop_strings=None,
            callback=None,
        ):
            rec["calls"].append((prompt, sampling_params, max_tokens, stop_strings))
            req = _Req(callback)
            self.reqs.append(req)
            return req

        def close(self):
            self.closed = True

    return (
        types.SimpleNamespace(
            Engine=_Eng,
            Status=EngStatus,
            FinishReason=EngFinishReason,
            CannLmStatusError=CannLmStatusError,
            build_model_artifact=lambda **kw: kw,
            build_engine_options=lambda **kw: kw,
            build_sampling_params=lambda **kw: kw,
        ),
        rec,
    )


def test_cann_backend_lifecycle_and_sampling(tmp_path):
    _, cfg = _write_config(tmp_path, max_io_tokens="4096")
    mod, rec = _fake_mod(finish=EngFinishReason.MAX_TOKENS)
    backend = CannLmBackend(cfg, lib_path="/fake/lib.so", engine_module=mod)
    assert (
        isinstance(backend, EngineBackend)
        and backend.max_model_len == 4096
        and backend.default_max_tokens == 64
    )
    backend.load()
    backend.load()
    eng = rec["engines"][0]
    assert len(rec["engines"]) == 1 and eng.lib_path == "/fake/lib.so"

    cid = backend.create_context()
    backend.set_context(cid)
    seen = []
    handle = backend.generate_async(
        "hello",
        SamplingOptions(max_tokens=32, temperature=0.2, stop=("STOP",)),
        lambda tid, txt: seen.append((tid, txt)),
    )
    res = handle.wait()
    handle.cancel()  # safe no-op after close
    assert (res.text, res.token_ids, res.finish_reason) == (
        "你好",
        (0, 1),
        FinishReason.LENGTH,
    )
    assert seen == [(1, "你"), (2, "好")] and eng.reqs[0].closed
    _, sp, mt, stops = rec["calls"][0]
    assert (
        mt == 32
        and stops == ["STOP"]
        and sp["temperature"] == 0.2
        and sp["top_k"] == 40
    )

    backend.destroy_context(cid)
    backend.unload()
    backend.unload()
    assert not eng.contexts and eng.closed


@pytest.mark.parametrize(
    "wait_status,wait_msg,finish,exc_cls,exp_code,reason",
    [
        (
            EngStatus.CANCELED,
            None,
            EngFinishReason.STOP_TOKEN,
            None,
            None,
            FinishReason.CANCELLED,
        ),
        (None, None, EngFinishReason.CANCELED, None, None, FinishReason.CANCELLED),
        (None, None, EngFinishReason.STOP_STRING, None, None, FinishReason.STOP),
        (
            EngStatus.INVALID_ARGUMENT,
            None,
            EngFinishReason.STOP_TOKEN,
            BadRequestError,
            None,
            None,
        ),
        (
            EngStatus.INVALID_ARGUMENT,
            "input exceeds max_io_tokens",
            EngFinishReason.STOP_TOKEN,
            BadRequestError,
            "context_length_exceeded",
            None,
        ),
        (
            EngStatus.FAILURE,
            None,
            EngFinishReason.STOP_TOKEN,
            InternalServerError,
            None,
            None,
        ),
        (None, None, EngFinishReason.ERROR, InternalServerError, None, None),
    ],
)
def test_cann_backend_error_and_finish_mapping(
    tmp_path, wait_status, wait_msg, finish, exc_cls, exp_code, reason
):
    _, cfg = _write_config(tmp_path)
    mod, _ = _fake_mod(finish=finish, wait_status=wait_status, wait_msg=wait_msg)
    backend = CannLmBackend(cfg, engine_module=mod)
    backend.load()
    cid = backend.create_context()
    backend.set_context(cid)
    handle = backend.generate_async("hi", SamplingOptions(), None)
    if exc_cls is not None:
        with pytest.raises(exc_cls) as ei:
            handle.wait()
        if exc_cls is BadRequestError:
            assert ei.value.code == exp_code
    else:
        assert handle.wait().finish_reason is reason
    backend.unload()


def test_cann_backend_with_orchestrator_and_cli_dispatch(tmp_path, capsys):
    cfg_path, cfg = _write_config(tmp_path, max_io_tokens=1024, server={"port": 9001})
    mod, rec = _fake_mod(tokens=("A", "B"))
    backend = CannLmBackend(cfg, engine_module=mod)
    svc = OrchestratedInferenceService(
        backend,
        ServerConfig(model_name="gemma4", keep_alive=0),
        model_dir=backend.model_dir,
    )

    async def main():
        await svc.startup()
        assert (await svc.get_model("gemma4")).max_model_len == 1024
        out = await svc.chat_complete(
            ChatCompletionInput(
                "gemma4",
                (ChatMessage("user", "hi"),),
                SamplingOptions(max_tokens=16),
                session_id="s1",
            )
        )
        assert out.text == "AB" and out.finish_reason is FinishReason.STOP
        stream = await svc.chat_stream(
            ChatCompletionInput(
                "gemma4",
                (ChatMessage("user", "next"),),
                SamplingOptions(max_tokens=16),
                session_id="s1",
                stream=True,
            )
        )
        deltas = [d async for d in stream]
        assert (
            "".join(d.text for d in deltas) == "AB"
            and deltas[-1].finish_reason is FinishReason.STOP
        )
        await svc.shutdown(1)

    asyncio.run(main())
    assert rec["engines"][0].closed
    assert serve_cli.load_server_section(str(cfg_path)) == {"port": 9001}
    assert serve_cli.derive_default_model_name(str(cfg_path)) == "gemma4-demo"
    args = cli.build_parser().parse_args(
        ["serve", "--config", str(cfg_path), "--show-paths", "--port", "9002"]
    )
    assert args.command == "serve" and args.func is serve_cli.run and args.port == 9002
    assert args.func(args) == 0 and "All paths present" in capsys.readouterr().out
