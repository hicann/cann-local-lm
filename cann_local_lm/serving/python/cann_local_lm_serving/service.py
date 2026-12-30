# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Backend contract: OpenAI-style error types, cross-boundary data classes, InferenceService protocol, and a stub."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import Enum
import time
from typing import Any, AsyncIterator, Protocol, runtime_checkable


class ServerError(Exception):
    """Base exception mapped to an OpenAI-formatted HTTP error response."""

    status_code: int = 500
    error_type: str = "server_error"

    def __init__(
        self, message: str, *, param: str | None = None, code: str | None = None
    ) -> None:
        super().__init__(message)
        self.message = message
        self.param = param
        self.code = code

    def to_payload(self) -> dict[str, Any]:
        return {
            "error": {
                "message": self.message,
                "type": self.error_type,
                "param": self.param,
                "code": self.code,
            }
        }


class BadRequestError(ServerError):
    status_code = 400
    error_type = "invalid_request_error"


class NotFoundError(ServerError):
    status_code = 404
    error_type = "not_found_error"


class RequestCancelledError(ServerError):
    status_code = 409
    error_type = "request_cancelled"


class RateLimitError(ServerError):
    status_code = 429
    error_type = "rate_limit_error"


class InternalServerError(ServerError):
    status_code = 500
    error_type = "server_error"


class ServiceUnavailableError(ServerError):
    status_code = 503
    error_type = "service_unavailable"


class RequestTimeoutError(ServerError):
    status_code = 504
    error_type = "request_timeout"


class HealthStatus(str, Enum):
    LOADING = "loading"
    READY = "ready"
    UNLOADED = "unloaded"


class FinishReason(str, Enum):
    STOP = "stop"
    LENGTH = "length"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class HealthInfo:
    status: HealthStatus
    model: str


@dataclass(frozen=True)
class ModelInfo:
    id: str
    created: int
    owned_by: str = "cann-local-lm"
    max_model_len: int | None = None


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str


@dataclass(frozen=True)
class SamplingOptions:
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    seed: int | None = None
    stop: tuple[str, ...] = ()


@dataclass(frozen=True)
class ChatCompletionInput:
    model: str
    messages: tuple[ChatMessage, ...]
    sampling: SamplingOptions
    session_id: str | None = None
    stream: bool = False


@dataclass(frozen=True)
class TextCompletionInput:
    model: str
    prompt: str
    sampling: SamplingOptions
    session_id: str | None = None
    stream: bool = False


@dataclass(frozen=True)
class StreamDelta:
    """One streaming increment; a non-None ``finish_reason`` marks the final chunk."""

    text: str = ""
    finish_reason: FinishReason | None = None


@dataclass(frozen=True)
class CompletionOutput:
    text: str
    finish_reason: FinishReason
    prompt_tokens: int = 0
    completion_tokens: int = 0


@runtime_checkable
class InferenceService(Protocol):
    """Backend contract consumed by the HTTP layer.

    ``chat_stream`` / ``text_stream`` must finish admission checks (shutdown state, model lookup, queueing)
    before returning the iterator so that 400/404/429/503 leave as HTTP status codes, and must cancel the
    underlying generation when the returned iterator is closed.
    """

    async def startup(self) -> None: ...

    def begin_shutdown(self) -> None: ...

    async def shutdown(self, timeout: float) -> None: ...

    async def health(self) -> HealthInfo: ...

    async def list_models(self) -> list[ModelInfo]: ...

    async def get_model(self, model_id: str) -> ModelInfo: ...

    async def chat_complete(self, req: ChatCompletionInput) -> CompletionOutput: ...

    async def chat_stream(
        self, req: ChatCompletionInput
    ) -> AsyncIterator[StreamDelta]: ...

    async def text_complete(self, req: TextCompletionInput) -> CompletionOutput: ...

    async def text_stream(
        self, req: TextCompletionInput
    ) -> AsyncIterator[StreamDelta]: ...


class StubInferenceService:
    """In-memory stand-in backend: echoes fixed chunks, rejects unknown models, and refuses work while shutting down."""

    def __init__(
        self,
        model_name: str = "stub-model",
        *,
        chunks: tuple[str, ...] = ("Hello", " ", "from", " ", "stub"),
        chunk_delay: float = 0.0,
    ) -> None:
        self.model_name = model_name
        self.chunks = chunks
        self.chunk_delay = chunk_delay
        self.status: HealthStatus = HealthStatus.LOADING
        self.started = False
        self.stopped = False
        self.shutting_down = False
        self.cancelled_streams = 0

    def _ensure_ready_and_model(self, model: str) -> None:
        if self.shutting_down:
            raise ServiceUnavailableError("Server is shutting down")
        if model != self.model_name:
            raise NotFoundError(f"Model '{model}' not found", param="model")

    async def startup(self) -> None:
        self.started, self.shutting_down, self.status = True, False, HealthStatus.READY

    def begin_shutdown(self) -> None:
        self.shutting_down = True

    async def shutdown(self, timeout: float) -> None:
        self.shutting_down, self.stopped, self.status = (
            True,
            True,
            HealthStatus.UNLOADED,
        )

    async def health(self) -> HealthInfo:
        return HealthInfo(status=self.status, model=self.model_name)

    async def list_models(self) -> list[ModelInfo]:
        return [ModelInfo(id=self.model_name, created=int(time.time()))]

    async def get_model(self, model_id: str) -> ModelInfo:
        if model_id != self.model_name:
            raise NotFoundError(f"Model '{model_id}' not found", param="model")
        return ModelInfo(id=self.model_name, created=int(time.time()))

    def _output(self, prompt_tokens: int) -> CompletionOutput:
        return CompletionOutput(
            text="".join(self.chunks),
            finish_reason=FinishReason.STOP,
            prompt_tokens=prompt_tokens,
            completion_tokens=len(self.chunks),
        )

    async def _stream(self) -> AsyncIterator[StreamDelta]:
        try:
            for piece in self.chunks:
                if self.chunk_delay > 0:
                    await asyncio.sleep(self.chunk_delay)
                yield StreamDelta(text=piece)
            yield StreamDelta(finish_reason=FinishReason.STOP)
        except (asyncio.CancelledError, GeneratorExit):
            self.cancelled_streams += 1
            raise

    async def chat_complete(self, req: ChatCompletionInput) -> CompletionOutput:
        self._ensure_ready_and_model(req.model)
        return self._output(sum(len(m.content) for m in req.messages))

    async def chat_stream(self, req: ChatCompletionInput) -> AsyncIterator[StreamDelta]:
        self._ensure_ready_and_model(req.model)
        return self._stream()

    async def text_complete(self, req: TextCompletionInput) -> CompletionOutput:
        self._ensure_ready_and_model(req.model)
        return self._output(len(req.prompt))

    async def text_stream(self, req: TextCompletionInput) -> AsyncIterator[StreamDelta]:
        self._ensure_ready_and_model(req.model)
        return self._stream()
