# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Unit tests for the serving package: config, backend contract, OpenAI schemas, and SSE encoding (no FastAPI needed)."""

from __future__ import annotations

import argparse
import ast
import asyncio
import json
from pathlib import Path

import pytest

from cann_local_lm_serving.config import (
    ServerConfig,
    add_server_args,
    extract_cli_overrides,
)
from cann_local_lm_serving.server import iter_sse_events
from cann_local_lm_serving.service import (
    BadRequestError,
    CompletionOutput,
    FinishReason,
    InternalServerError,
    NotFoundError,
    RateLimitError,
    RequestCancelledError,
    RequestTimeoutError,
    ServerError,
    ServiceUnavailableError,
    StreamDelta,
)

try:
    import pydantic
except ImportError:  # the schema tests need Pydantic (shipped with FastAPI); everything else runs without it
    pydantic = None

needs_pydantic = pytest.mark.skipif(
    pydantic is None, reason="pydantic is not installed"
)
_SERVER_DIR = (
    Path(__file__).resolve().parents[3]
    / "cann_local_lm"
    / "serving"
    / "python"
    / "cann_local_lm_serving"
)
_CHAT = {"model": "gemma4", "messages": [{"role": "user", "content": "hi"}]}


# ────────────────────────── config ──────────────────────────


def test_defaults_match_design():
    cfg = ServerConfig()
    assert (cfg.host, cfg.port, cfg.model_name) == ("127.0.0.1", 8000, "local-model")
    assert (cfg.max_contexts, cfg.max_queue_size, cfg.chat_template_file) == (
        4,
        16,
        None,
    )
    assert (cfg.session_ttl, cfg.keep_alive, cfg.queue_timeout) == (300.0, 600.0, 60.0)
    assert (cfg.request_timeout, cfg.shutdown_timeout, cfg.sse_ping_interval) == (
        600.0,
        10.0,
        20.0,
    )
    assert (cfg.context_overflow_policy, cfg.context_keep_turns) == ("truncate", 6)


def test_sources_merge_cli_over_file_over_default():
    cfg = ServerConfig.from_sources(
        file_section={"host": "0.0.0.0", "port": 9000, "model_name": "file-model"},
        cli_overrides={"port": 8088, "keep_alive": 0},
        default_model_name="dir-model",
    )
    assert (cfg.host, cfg.port, cfg.keep_alive, cfg.model_name) == (
        "0.0.0.0",
        8088,
        0,
        "file-model",
    )
    cfg = ServerConfig.from_sources(default_model_name="dir-model")
    assert cfg.model_name == "dir-model"


def test_cli_argparse_roundtrip():
    parser = argparse.ArgumentParser()
    add_server_args(parser)
    ns = parser.parse_args(
        [
            "--host",
            "0.0.0.0",
            "--port",
            "8123",
            "--max-contexts",
            "2",
            "--keep-alive",
            "0",
        ]
    )
    cfg = ServerConfig.from_sources(cli_overrides=extract_cli_overrides(ns))
    assert (cfg.host, cfg.port, cfg.max_contexts, cfg.keep_alive) == (
        "0.0.0.0",
        8123,
        2,
        0.0,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"host": "  "},
        {"port": 0},
        {"port": True},
        {"model_name": ""},
        {"max_contexts": 0},
        {"session_ttl": 0},
        {"session_ttl": float("nan")},
        {"queue_timeout": float("inf")},
        {"keep_alive": -1},
        {"sse_ping_interval": float("nan")},
        {"context_overflow_policy": "summarize"},
        {"context_keep_turns": 0},
    ],
)
def test_invalid_config_raises(kwargs):
    with pytest.raises(ValueError):
        ServerConfig(**kwargs)


def test_unknown_config_key_rejected():
    with pytest.raises(ValueError, match="unknown"):
        ServerConfig.from_sources(file_section={"nonexistent_key": 1})


def _imported_modules(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module


def test_package_layout_and_zero_engine_imports():
    """Core HTTP/orchestration modules never import the engine package; only Stage 3 adapters do."""
    core_modules = {
        "__init__.py",
        "config.py",
        "service.py",
        "openai_schemas.py",
        "server.py",
        "backend.py",
        "chat_template.py",
        "pool.py",
        "runtime.py",
    }
    adapter_modules = {"cann_backend.py", "serve_cli.py"}
    assert {p.name for p in _SERVER_DIR.glob("*.py")} == (
        core_modules | adapter_modules
    )
    for name in core_modules:
        path = _SERVER_DIR / name
        engine_imports = [
            m
            for m in _imported_modules(ast.parse(path.read_text(encoding="utf-8")))
            if m == "cann_local_lm" or m.startswith("cann_local_lm.")
        ]
        assert not engine_imports, f"{path.name} imports {engine_imports}"


# ────────────────────────── backend contract ──────────────────────────


@pytest.mark.parametrize(
    "exc_cls,status",
    [
        (BadRequestError, 400),
        (NotFoundError, 404),
        (RequestCancelledError, 409),
        (RateLimitError, 429),
        (InternalServerError, 500),
        (ServiceUnavailableError, 503),
        (RequestTimeoutError, 504),
    ],
)
def test_error_types_map_to_status_and_openai_payload(exc_cls, status):
    exc = exc_cls("message", param="field", code="code")
    assert isinstance(exc, ServerError) and exc.status_code == status
    assert exc.to_payload() == {
        "error": {
            "message": "message",
            "type": exc.error_type,
            "param": "field",
            "code": "code",
        }
    }


# ────────────────────────── OpenAI schemas (Pydantic) ──────────────────────────


def _schemas():
    from cann_local_lm_serving import openai_schemas

    return openai_schemas


@needs_pydantic
def test_parse_chat_completion_request():
    request = _schemas().ChatCompletionRequest.model_validate(
        {
            **_CHAT,
            "messages": [
                {"role": "system", "content": "Be brief"},
                {"role": "user", "content": "Hi"},
            ],
            "stream": True,
            "max_tokens": 128,
            "temperature": 0.5,
            "seed": 42,
            "stop": ["\n\n"],
            "session_id": "s1",
            "n": 1,
            "response_format": {"type": "text"},
            "stream_options": {"include_usage": False},
        }
    )
    parsed = request.to_input("ignored-header")
    assert (parsed.model, len(parsed.messages), parsed.stream, parsed.session_id) == (
        "gemma4",
        2,
        True,
        "s1",
    )
    assert (
        parsed.sampling.max_tokens,
        parsed.sampling.temperature,
        parsed.sampling.seed,
    ) == (128, 0.5, 42)
    assert parsed.sampling.stop == ("\n\n",)


@needs_pydantic
@pytest.mark.parametrize(
    "bad_field,bad_value",
    [
        ("n", 2),
        ("n", True),
        ("presence_penalty", False),
        ("logprobs", 0),
        ("tools", [{"type": "function"}]),
        ("response_format", {"type": "json_object"}),
        ("stream_options", {"include_usage": True}),
        ("stream_options", {"include_usage": 0}),
    ],
)
def test_unsupported_non_default_params_are_rejected(bad_field, bad_value):
    with pytest.raises(pydantic.ValidationError) as exc_info:
        _schemas().ChatCompletionRequest.model_validate({**_CHAT, bad_field: bad_value})
    assert exc_info.value.errors()[0]["ctx"]["param"] == bad_field


@needs_pydantic
@pytest.mark.parametrize(
    "payload,field",
    [
        ({"temperature": float("nan")}, "temperature"),
        ({"temperature": True}, "temperature"),
        ({"temperature": "hot"}, "temperature"),
        ({"top_p": float("inf")}, "top_p"),
        ({"stop": ""}, "stop"),
        ({"stop": ["ok", ""]}, "stop"),
        ({"max_tokens": "10"}, "max_tokens"),
        ({"model": "   "}, "model"),
        ({"messages": []}, "messages"),
        ({"messages": [{"role": "tool", "content": "x"}]}, "messages"),
    ],
)
def test_invalid_values_are_rejected_naming_the_field(payload, field):
    with pytest.raises(pydantic.ValidationError) as exc_info:
        _schemas().ChatCompletionRequest.model_validate({**_CHAT, **payload})
    assert exc_info.value.errors()[0]["loc"][0] == field


@needs_pydantic
def test_conflicting_max_tokens_text_request_and_response_envelopes():
    schemas = _schemas()
    with pytest.raises(pydantic.ValidationError, match="conflict"):
        schemas.ChatCompletionRequest.model_validate(
            {**_CHAT, "max_tokens": 5, "max_completion_tokens": 6}
        )
    parsed = schemas.TextCompletionRequest.model_validate(
        {"model": "gemma4", "prompt": "1+1=", "stop": "\n", "session_id": " s1 "}
    ).to_input()
    assert (parsed.prompt, parsed.sampling.stop, parsed.session_id) == (
        "1+1=",
        ("\n",),
        "s1",
    )
    with pytest.raises(pydantic.ValidationError):
        schemas.TextCompletionRequest.model_validate({"model": "gemma4", "prompt": ""})

    output = CompletionOutput(
        text="hello",
        finish_reason=FinishReason.STOP,
        prompt_tokens=5,
        completion_tokens=2,
    )
    chat = schemas.build_chat_completion_response(
        "gemma4", output, request_id="chatcmpl-1", created=100
    )
    assert chat["object"] == "chat.completion" and chat["choices"][0]["message"] == {
        "role": "assistant",
        "content": "hello",
    }
    assert chat["usage"]["total_tokens"] == 7 and chat["id"] == "chatcmpl-1"
    text = schemas.build_text_completion_response(
        "gemma4", output, request_id="cmpl-1", created=100
    )
    assert text["object"] == "text_completion" and text["choices"][0]["text"] == "hello"
    from cann_local_lm_serving.service import ModelInfo

    assert "max_model_len" not in schemas.build_model_object(ModelInfo("gemma4", 100))
    assert (
        schemas.build_model_object(ModelInfo("gemma4", 100, max_model_len=4096))[
            "max_model_len"
        ]
        == 4096
    )


# ────────────────────────── SSE encoding ──────────────────────────


async def _collect(source, mode="chat", **kwargs):
    kwargs.setdefault("ping_interval", 1.0)
    return [
        frame
        async for frame in iter_sse_events(
            source, mode=mode, request_id="x", model="gemma4", **kwargs
        )
    ]


def _payloads(frames):
    return [
        json.loads(frame[len("data: ") :])
        for frame in frames
        if frame.startswith("data: {")
    ]


def test_sse_emits_ping_keeps_terminal_text_and_ends_with_done():
    async def source():
        await asyncio.sleep(0.05)
        yield StreamDelta(text="Hi")
        yield StreamDelta(text="!", finish_reason=FinishReason.STOP)

    frames = asyncio.run(_collect(source(), ping_interval=0.015))
    assert ": ping\n\n" in frames and frames[-1] == "data: [DONE]\n\n"
    chunks = _payloads(frames)
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": "Hi"}
    assert (
        chunks[1]["choices"][0]["delta"] == {"content": "!"}
        and chunks[1]["choices"][0]["finish_reason"] == "stop"
    )
    assert {c["id"] for c in chunks} == {"x"} and {c["object"] for c in chunks} == {
        "chat.completion.chunk"
    }


def test_sse_text_mode_streams_text_field():
    async def source():
        yield StreamDelta(text="a")
        yield StreamDelta(text="b", finish_reason=FinishReason.LENGTH)

    chunks = _payloads(asyncio.run(_collect(source(), mode="text")))
    assert chunks[0]["object"] == "text_completion"
    assert chunks[1]["choices"][0] == {
        "index": 0,
        "text": "b",
        "finish_reason": "length",
    }


@pytest.mark.parametrize(
    "error,expected_type",
    [
        (RequestTimeoutError("timed out"), "request_timeout"),
        (RuntimeError("backend crash"), "server_error"),
    ],
)
def test_sse_mid_stream_error_becomes_error_frame_then_done(error, expected_type):
    closed = False

    async def source():
        nonlocal closed
        try:
            yield StreamDelta(text="partial")
            raise error
        finally:
            closed = True

    frames = asyncio.run(_collect(source()))
    chunks = _payloads(frames)
    assert closed and frames[-1] == "data: [DONE]\n\n"
    assert (
        chunks[0]["choices"][0]["delta"]["content"] == "partial"
        and chunks[1]["error"]["type"] == expected_type
    )


def test_sse_supports_future_based_iterators_and_closes_them_on_disconnect():
    class _FutureIterator:
        """An AsyncIterator whose __anext__ returns Futures rather than coroutines."""

        def __init__(self):
            self.closed, self.calls = False, 0

        def __aiter__(self):
            return self

        def __anext__(self):
            self.calls += 1
            future = asyncio.get_running_loop().create_future()
            if self.calls == 1:
                future.set_result(StreamDelta(text="chunk1"))
            else:
                asyncio.get_running_loop().call_later(
                    0.05,
                    lambda: future.done()
                    or future.set_result(StreamDelta(text="chunk2")),
                )
            return future

        async def aclose(self):
            self.closed = True

    source, checks = _FutureIterator(), 0

    async def disconnected():
        nonlocal checks
        checks += 1
        return checks >= 2

    frames = asyncio.run(
        _collect(source, mode="text", ping_interval=0.02, is_disconnected=disconnected)
    )
    assert source.closed and "data: [DONE]\n\n" not in frames
