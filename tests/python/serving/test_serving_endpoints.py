# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Endpoint contract tests: the FastAPI application against StubInferenceService (needs fastapi + httpx)."""

from __future__ import annotations

import json
import logging
import signal

import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from cann_local_lm_serving.config import ServerConfig  # noqa: E402
from cann_local_lm_serving.server import build_uvicorn_server, create_app  # noqa: E402
from cann_local_lm_serving.service import (  # noqa: E402
    BadRequestError,
    HealthStatus,
    InternalServerError,
    RateLimitError,
    RequestCancelledError,
    RequestTimeoutError,
    ServiceUnavailableError,
    ServerError,
    StreamDelta,
    StubInferenceService,
)

CHAT = {"model": "gemma4", "messages": [{"role": "user", "content": "hi"}]}
_SERVICE_ERRORS = [
    (RequestCancelledError, 409),
    (RateLimitError, 429),
    (InternalServerError, 500),
    (ServiceUnavailableError, 503),
    (RequestTimeoutError, 504),
]


def _client(service, **client_options):
    return TestClient(
        create_app(service, ServerConfig(model_name="gemma4")), **client_options
    )


def _chat(client, **extra):
    return client.post("/v1/chat/completions", json={**CHAT, **extra})


def _stream(client, path, body):
    """Non-empty SSE lines of a streamed response (drops blank separators)."""
    with client.stream("POST", path, json=body) as response:
        return [line for line in response.iter_lines() if line]


def _payloads(lines):
    """JSON payloads of SSE frames; keep-alive comments and [DONE] are dropped."""
    return [
        json.loads(line[len("data: ") :])
        for line in lines
        if line.startswith("data: {")
    ]


def test_health_models_and_lifespan():
    service = StubInferenceService("gemma4")
    with _client(service) as client:
        assert service.started and client.get("/health").json() == {
            "status": "ready",
            "model": "gemma4",
        }
        service.status = HealthStatus.UNLOADED
        assert client.get("/health").json()["status"] == "unloaded"
        assert [m["id"] for m in client.get("/v1/models").json()["data"]] == ["gemma4"]
        assert client.get("/v1/models/gemma4").status_code == 200
        assert client.get("/v1/models/unknown").status_code == 404
    assert service.stopped


def test_chat_and_text_completions_non_stream_and_stream():
    service = StubInferenceService("gemma4", chunks=("Hi", " ", "there"))
    with _client(service) as client:
        chat = _chat(client).json()
        assert (
            chat["object"] == "chat.completion"
            and chat["choices"][0]["message"]["content"] == "Hi there"
        )
        chunks = _payloads(
            _stream(client, "/v1/chat/completions", {**CHAT, "stream": True})
        )
        assert (
            "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
            == "Hi there"
        )
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
        text = client.post(
            "/v1/completions", json={"model": "gemma4", "prompt": "1+1="}
        ).json()
        assert (
            text["object"] == "text_completion"
            and text["choices"][0]["text"] == "Hi there"
        )
        chunks = _payloads(
            _stream(
                client,
                "/v1/completions",
                {"model": "gemma4", "prompt": "1+1=", "stream": True},
            )
        )
        assert "".join(c["choices"][0]["text"] for c in chunks) == "Hi there"


@pytest.mark.parametrize("exc_cls,status", _SERVICE_ERRORS)
def test_service_errors_mapped_to_openai_envelope(exc_cls, status):
    class _Failing(StubInferenceService):
        async def chat_complete(self, req):
            raise exc_cls("simulated failure")

    with _client(_Failing("gemma4")) as client:
        response = _chat(client)
    assert response.status_code == status
    assert response.json()["error"]["type"] == exc_cls("x").error_type


@pytest.mark.parametrize(
    "exc_cls,status",
    [(BadRequestError, 400), (RateLimitError, 429), (ServiceUnavailableError, 503)],
)
def test_stream_admission_errors_return_http_status_before_sse(exc_cls, status):
    class _Rejecting(StubInferenceService):
        async def chat_stream(self, req):
            raise exc_cls("admission rejected")

    with _client(_Rejecting("gemma4")) as client:
        response = _chat(client, stream=True)
    assert (
        response.status_code == status
        and response.json()["error"]["type"] == exc_cls("x").error_type
    )


def test_mid_stream_error_becomes_error_frame_then_done(caplog):
    class _Crashing(StubInferenceService):
        async def chat_stream(self, req):
            async def _gen():
                yield StreamDelta(text="ok")
                raise RuntimeError("backend crash")

            return _gen()

    with caplog.at_level(logging.ERROR), _client(_Crashing("gemma4")) as client:
        lines = _stream(client, "/v1/chat/completions", {**CHAT, "stream": True})
    chunks = _payloads(lines)
    assert lines[-1] == "data: [DONE]"
    assert [
        chunks[0]["choices"][0]["delta"]["content"],
        chunks[1]["error"]["type"],
    ] == ["ok", "server_error"]
    assert any(
        "Unhandled error during SSE stream" in record.message
        for record in caplog.records
    )


def test_validation_errors_are_400_and_name_the_field():
    with _client(StubInferenceService("gemma4")) as client:
        malformed = client.post(
            "/v1/chat/completions",
            content=b"{bad",
            headers={"content-type": "application/json"},
        )
        wrong_type = _chat(client, temperature="hot")
        unsupported = _chat(
            client, tools=[{"type": "function", "function": {"name": "x"}}]
        )
    assert (
        malformed.status_code == 400
        and "Malformed JSON" in malformed.json()["error"]["message"]
    )
    assert (
        wrong_type.status_code == 400
        and wrong_type.json()["error"]["param"] == "temperature"
    )
    assert (
        unsupported.status_code == 400
        and unsupported.json()["error"]["param"] == "tools"
    )


def test_http_exceptions_keep_openai_envelope_and_headers(caplog):
    class _Boom(StubInferenceService):
        async def text_complete(self, req):
            raise ValueError("unexpected")

    with (
        caplog.at_level(logging.ERROR),
        _client(_Boom("gemma4"), raise_server_exceptions=False) as client,
    ):
        not_found = client.get("/v1/nonexistent")
        method_not_allowed = client.get("/v1/chat/completions")
        server_error = client.post(
            "/v1/completions", json={"model": "gemma4", "prompt": "hi"}
        )
    assert (
        not_found.status_code == 404
        and not_found.json()["error"]["type"] == "not_found_error"
    )
    assert (
        method_not_allowed.status_code == 405
        and "POST" in method_not_allowed.headers.get("allow", "")
    )
    assert (
        server_error.status_code == 500
        and server_error.json()["error"]["type"] == ServerError.error_type
    )
    assert any("Unhandled exception" in record.message for record in caplog.records)


def test_uvicorn_graceful_shutdown_rejects_new_requests():
    pytest.importorskip("uvicorn")
    service = StubInferenceService("gemma4")
    server = build_uvicorn_server(
        service, ServerConfig(model_name="gemma4", shutdown_timeout=7.5)
    )
    assert server.config.timeout_graceful_shutdown == 8 and not service.shutting_down
    server.handle_exit(signal.SIGTERM, None)
    assert service.shutting_down and server.should_exit
    with TestClient(
        server.config.app
    ) as client:  # entering re-runs startup(), so re-apply the shutdown flag
        service.begin_shutdown()
        assert _chat(client, stream=True).status_code == 503
