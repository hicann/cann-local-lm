# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""FastAPI application: routes, unified OpenAI error mapping, SSE streaming, and graceful uvicorn shutdown."""

from contextlib import asynccontextmanager
import asyncio
import json
import logging
import math
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, Optional
import time

from .config import ServerConfig
from .service import (
    BadRequestError,
    FinishReason,
    InferenceService,
    InternalServerError,
    NotFoundError,
    ServerError,
    StreamDelta,
)

logger = logging.getLogger(__name__)

_SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}
DisconnectCheck = Callable[[], Awaitable[bool]]


def _sse_frame(payload: Dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _sse_chunk(
    mode: str,
    request_id: str,
    created: int,
    model: str,
    delta: StreamDelta,
    first: bool,
) -> str:
    if mode == "chat":
        piece: Dict[str, Any] = {"role": "assistant"} if first else {}
        if first or delta.finish_reason is None or delta.text:
            piece["content"] = delta.text
        choice: Dict[str, Any] = {"delta": piece}
    else:
        choice = {"text": delta.text}
    choice["index"] = 0
    choice["finish_reason"] = (
        delta.finish_reason.value if delta.finish_reason is not None else None
    )
    return _sse_frame(
        {
            "id": request_id,
            "object": "chat.completion.chunk" if mode == "chat" else "text_completion",
            "created": created,
            "model": model,
            "choices": [choice],
        }
    )


async def _next_delta(source: AsyncIterator[StreamDelta]) -> StreamDelta:
    """Wrap ``__anext__`` in a native coroutine so any AsyncIterator works with ``create_task``."""
    return await source.__anext__()


async def iter_sse_events(
    source: AsyncIterator[StreamDelta],
    *,
    mode: str,
    request_id: str,
    model: str,
    ping_interval: float,
    is_disconnected: Optional[DisconnectCheck] = None,
) -> AsyncIterator[str]:
    """Encode a ``StreamDelta`` stream as OpenAI SSE frames.

    Sends ``: ping`` whenever ``ping_interval`` passes without a delta, turns mid-stream errors into an
    OpenAI error frame followed by ``[DONE]``, and on exit always cancels the pending read and closes
    ``source`` so the backend stops generating.
    """
    created = int(time.time())
    first = True
    pending: Optional[asyncio.Task] = None
    try:
        while True:
            if is_disconnected is not None and await is_disconnected():
                return
            if pending is None:
                pending = asyncio.create_task(_next_delta(source))
            done, _ = await asyncio.wait({pending}, timeout=ping_interval)
            if not done:
                if is_disconnected is not None and await is_disconnected():
                    return
                yield ": ping\n\n"
                continue
            task, pending = pending, None
            try:
                delta = task.result()
            except StopAsyncIteration:
                break
            if delta.finish_reason == FinishReason.CANCELLED:
                return
            yield _sse_chunk(mode, request_id, created, model, delta, first)
            first = False
            if delta.finish_reason is not None:
                break
        yield "data: [DONE]\n\n"
    except ServerError as exc:
        yield _sse_frame(exc.to_payload())
        yield "data: [DONE]\n\n"
    except Exception:
        logger.exception("Unhandled error during SSE stream %s", request_id)
        yield _sse_frame(InternalServerError("Internal server error").to_payload())
        yield "data: [DONE]\n\n"
    finally:
        try:
            if pending is not None:
                pending.cancel()
                try:
                    await pending
                except (asyncio.CancelledError, StopAsyncIteration, Exception):
                    pass
        finally:
            aclose = getattr(source, "aclose", None)
            if aclose is not None:
                await aclose()


def create_app(service: InferenceService, config: ServerConfig) -> Any:
    """Create a FastAPI application wired to an ``InferenceService`` backend."""
    from fastapi import FastAPI, Request
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse, StreamingResponse
    from starlette.exceptions import HTTPException as StarletteHTTPException

    from .openai_schemas import (
        ChatCompletionRequest,
        TextCompletionRequest,
        build_chat_completion_response,
        build_health_response,
        build_model_list_response,
        build_model_object,
        build_text_completion_response,
        new_request_id,
    )

    @asynccontextmanager
    async def lifespan(_app: Any):
        await service.startup()
        try:
            yield
        finally:
            await service.shutdown(config.shutdown_timeout)

    app = FastAPI(title="cann-local-lm HTTP Server", lifespan=lifespan)

    @app.exception_handler(ServerError)
    async def _handle_server_error(_request: Request, exc: ServerError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_payload())

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Pydantic/FastAPI rejections (malformed JSON, NaN/Infinity, bad types or ranges, unsupported
        # parameters) are client errors: report them as HTTP 400 in the OpenAI envelope.
        error = exc.errors()[0] if exc.errors() else {}
        param = (error.get("ctx") or {}).get("param") or next(
            (
                str(p)
                for p in error.get("loc", ())
                if isinstance(p, str) and p != "body"
            ),
            None,
        )
        if error.get("type") == "json_invalid":
            param, message = (
                None,
                f"Malformed JSON request body: {(error.get('ctx') or {}).get('error', '')}",
            )
        elif error.get("type") == "missing":
            message = f"Parameter '{param}' is required"
        elif error.get("type") == "unsupported_parameter":
            message = str(error.get("msg"))
        else:
            message = (
                f"Invalid parameter '{param}': {error.get('msg', 'invalid value')}"
                if param
                else str(error.get("msg", "Invalid request body"))
            )
        return JSONResponse(
            status_code=400, content=BadRequestError(message, param=param).to_payload()
        )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_exception(
        _request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        err: ServerError = (
            NotFoundError(str(exc.detail))
            if exc.status_code == 404
            else BadRequestError(str(exc.detail))
            if exc.status_code == 400
            else ServerError(str(exc.detail))
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=err.to_payload(),
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(
            "Unhandled exception while serving %s %s", request.method, request.url.path
        )
        return JSONResponse(
            status_code=500,
            content=InternalServerError(
                f"Internal server error: {type(exc).__name__}"
            ).to_payload(),
        )

    @app.get("/health")
    async def get_health() -> JSONResponse:
        return JSONResponse(content=build_health_response(await service.health()))

    @app.get("/v1/models")
    async def list_models() -> JSONResponse:
        return JSONResponse(
            content=build_model_list_response(await service.list_models())
        )

    @app.get("/v1/models/{model_id:path}")
    async def get_model(model_id: str) -> JSONResponse:
        return JSONResponse(
            content=build_model_object(await service.get_model(model_id))
        )

    def _stream_response(
        request: Request, source: AsyncIterator[StreamDelta], mode: str, model: str
    ) -> StreamingResponse:
        events = iter_sse_events(
            source,
            mode=mode,
            request_id=new_request_id("chatcmpl" if mode == "chat" else "cmpl"),
            model=model,
            ping_interval=config.sse_ping_interval,
            is_disconnected=request.is_disconnected,
        )
        return StreamingResponse(
            events, media_type="text/event-stream", headers=_SSE_HEADERS
        )

    async def _serve(
        request: Request, parsed: Any, mode: str, complete: Any, stream: Any, build: Any
    ) -> Any:
        if parsed.stream:
            # Admission happens inside the backend before the iterator is returned, so 4xx/5xx errors
            # still leave as HTTP status codes rather than inside an already-started SSE response.
            return _stream_response(request, await stream(parsed), mode, parsed.model)
        return JSONResponse(content=build(parsed.model, await complete(parsed)))

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request, body: ChatCompletionRequest) -> Any:
        return await _serve(
            request,
            body.to_input(request.headers.get("x-session-id")),
            "chat",
            service.chat_complete,
            service.chat_stream,
            build_chat_completion_response,
        )

    @app.post("/v1/completions")
    async def text_completions(request: Request, body: TextCompletionRequest) -> Any:
        return await _serve(
            request,
            body.to_input(request.headers.get("x-session-id")),
            "text",
            service.text_complete,
            service.text_stream,
            build_text_completion_response,
        )

    return app


def build_uvicorn_server(service: InferenceService, config: ServerConfig) -> Any:
    """Create a uvicorn Server that calls ``service.begin_shutdown()`` on exit signals."""
    import uvicorn

    uv_config = uvicorn.Config(
        create_app(service, config),
        host=config.host,
        port=config.port,
        timeout_graceful_shutdown=max(1, math.ceil(config.shutdown_timeout)),
    )

    class _GracefulServer(uvicorn.Server):
        def handle_exit(self, sig: int, frame: Any) -> None:
            try:
                service.begin_shutdown()
            finally:
                super().handle_exit(sig, frame)

    return _GracefulServer(uv_config)


def run_server(service: InferenceService, config: ServerConfig) -> None:
    """Run the HTTP server until interrupted (SIGINT/SIGTERM)."""
    build_uvicorn_server(service, config).run()
