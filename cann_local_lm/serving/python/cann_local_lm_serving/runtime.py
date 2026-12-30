# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""OrchestratedInferenceService: queues requests onto one engine slot, routes conversation memory, cancels and unloads."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import AsyncIterator, Optional, Union

from .backend import (
    BackendGenerateResult,
    BackendRequestHandle,
    EngineBackend,
    TokenCallback,
)
from .chat_template import ChatTemplate, truncate_messages
from .config import ServerConfig
from .pool import Context, ContextPool, ExecutionQueue
from .service import (
    BadRequestError,
    ChatCompletionInput,
    CompletionOutput,
    FinishReason,
    HealthInfo,
    HealthStatus,
    InternalServerError,
    ModelInfo,
    NotFoundError,
    RequestCancelledError,
    RequestTimeoutError,
    ServiceUnavailableError,
    StreamDelta,
    TextCompletionInput,
)

logger = logging.getLogger(__name__)
_END = object()  # queued after the last token; call_soon_threadsafe is FIFO, so every token lands first
Request = Union[ChatCompletionInput, TextCompletionInput]


class _Lease:
    """What one admitted request holds: the execution slot and, once attached, a conversation Context."""

    def __init__(self, session_id: Optional[str]) -> None:
        self.session_id = session_id
        self.context: Optional[Context] = None
        self.text: Optional[str] = (
            None  # set only when generation completes; otherwise the memory is left untouched
        )
        self.released = False
        self.result: Optional[BackendGenerateResult] = None


class OrchestratedInferenceService:
    """InferenceService over an EngineBackend: requests wait for one execution slot, each conversation keeps a Context."""

    def __init__(
        self,
        backend: EngineBackend,
        config: ServerConfig,
        *,
        model_dir: Optional[str] = None,
        template_file: Optional[str] = None,
        reap_interval: Optional[float] = None,
    ) -> None:
        self._backend, self._config = backend, config
        self._template = ChatTemplate(
            template_file or config.chat_template_file, model_dir
        )
        self._queue = ExecutionQueue(config.max_queue_size, config.queue_timeout)
        self._contexts = ContextPool(backend, config.max_contexts, config.session_ttl)
        self._load_lock = asyncio.Lock()
        self._status = HealthStatus.UNLOADED
        self._shutting_down = False
        self._reaper: Optional[asyncio.Task] = None
        self._active: set[BackendRequestHandle] = set()
        self._idle_since = time.monotonic()
        idle_checks = [t for t in (config.session_ttl, config.keep_alive) if t > 0]
        self._reap_interval = reap_interval or max(0.5, min(idle_checks) / 2)

    # ── lifecycle and queries ──

    async def startup(self) -> None:
        self._shutting_down = False
        await self._ensure_loaded()
        self._reaper = asyncio.create_task(self._reap_loop())

    def begin_shutdown(self) -> None:
        self._shutting_down = True

    async def shutdown(self, timeout: float) -> None:
        """Stop accepting work, let in-flight generation finish within ``timeout``, then cancel the rest and unload."""
        self._shutting_down = True
        if self._reaper is not None:
            self._reaper.cancel()
            await asyncio.gather(self._reaper, return_exceptions=True)
        self._queue.reject_waiters(ServiceUnavailableError("Server is shutting down"))
        await self._wait_for_slot(timeout)
        for handle in list(self._active):
            handle.cancel()
        await self._wait_for_slot(None)
        await asyncio.to_thread(self._contexts.clear)
        if self._status is not HealthStatus.UNLOADED:
            self._status = HealthStatus.UNLOADED
            await asyncio.to_thread(self._backend.unload)

    async def _wait_for_slot(self, timeout: Optional[float]) -> None:
        try:
            await asyncio.wait_for(self._queue.idle.wait(), timeout)
        except asyncio.TimeoutError:
            pass

    async def health(self) -> HealthInfo:
        return HealthInfo(status=self._status, model=self._config.model_name)

    async def list_models(self) -> list[ModelInfo]:
        return [await self.get_model(self._config.model_name)]

    async def get_model(self, model_id: str) -> ModelInfo:
        if model_id != self._config.model_name:
            raise NotFoundError(f"Model '{model_id}' not found", param="model")
        return ModelInfo(
            id=model_id,
            created=int(time.time()),
            max_model_len=getattr(self._backend, "max_model_len", None),
        )

    # ── inference ──

    async def chat_complete(self, req: ChatCompletionInput) -> CompletionOutput:
        self._check_admissible(req)
        return await self._complete(req, self._fit_prompt(req))

    async def text_complete(self, req: TextCompletionInput) -> CompletionOutput:
        self._check_admissible(req)
        return await self._complete(req, self._fit_prompt(req))

    async def chat_stream(self, req: ChatCompletionInput) -> AsyncIterator[StreamDelta]:
        self._check_admissible(req)
        return await self._stream(req, self._fit_prompt(req))

    async def text_stream(self, req: TextCompletionInput) -> AsyncIterator[StreamDelta]:
        self._check_admissible(req)
        return await self._stream(req, self._fit_prompt(req))

    def _check_admissible(self, req: Request) -> None:
        if self._shutting_down:
            raise ServiceUnavailableError("Server is shutting down")
        if req.model != self._config.model_name:
            raise NotFoundError(f"Model '{req.model}' not found", param="model")

    def _count_tokens(self, text: str) -> int:
        counter = getattr(self._backend, "count_tokens", None)
        return int(counter(text)) if callable(counter) else len(text)

    def _fit_prompt(self, req: Request) -> str:
        is_chat = isinstance(req, ChatCompletionInput)
        prompt = self._template.render(req.messages) if is_chat else req.prompt
        limit = getattr(self._backend, "max_model_len", None)
        if not limit or limit <= 0:
            return prompt
        if req.sampling.max_tokens is not None:
            reserve = req.sampling.max_tokens
        else:
            default_max = getattr(self._backend, "default_max_tokens", None) or 0
            reserve = default_max if default_max > 0 else 0
        # Always reserve at least 1 output token so a full-limit prompt still leaves generation budget.
        budget = limit - max(reserve, 1)
        if budget <= 0:
            raise BadRequestError(
                f"max_tokens ({reserve}) exceeds max_model_len ({limit})",
                param="max_tokens",
                code="context_length_exceeded",
            )
        if self._count_tokens(prompt) <= budget:
            return prompt
        param = "messages" if is_chat else "prompt"
        if self._config.context_overflow_policy == "error":
            raise BadRequestError(
                f"Prompt exceeds context budget ({budget} of {limit})",
                param=param,
                code="context_length_exceeded",
            )
        if is_chat:
            for turns in range(self._config.context_keep_turns, 0, -1):
                candidate = self._template.render(
                    truncate_messages(req.messages, turns)
                )
                if self._count_tokens(candidate) <= budget:
                    return candidate
        else:
            low, high = 0, len(prompt)
            while low < high:
                mid = (low + high) // 2
                if self._count_tokens(prompt[mid:]) <= budget:
                    high = mid
                else:
                    low = mid + 1
            if prompt[low:]:
                return prompt[low:]
        raise BadRequestError(
            f"Prompt still exceeds context budget ({budget} of {limit})",
            param=param,
            code="context_length_exceeded",
        )

    async def _complete(self, req: Request, prompt: str) -> CompletionOutput:
        # Non-streaming is the streaming path collected to the end, so timeouts, cancellation and error handling
        # are defined exactly once.
        lease = await self._admit(req)
        stream = _StreamIterator(
            self._iterate(lease, prompt, req.sampling), lease, self
        )
        try:
            async for _delta in stream:
                pass  # drain the stream; the engine result is attached to the lease
        except (
            BaseException
        ):  # includes cancellation of this task: make sure the lease is released
            await stream.aclose()
            raise
        result = lease.result
        if result is None:
            raise InternalServerError("Engine finished without a result")
        if result.finish_reason is FinishReason.CANCELLED:
            raise RequestCancelledError("Generation was cancelled")
        return CompletionOutput(
            result.text,
            result.finish_reason,
            self._count_tokens(prompt),
            len(result.token_ids),
        )

    async def _stream(self, req: Request, prompt: str) -> AsyncIterator[StreamDelta]:
        # Only shutdown/model checks and queueing happen here, so 503/404/429 leave as HTTP status codes; loading
        # and context selection run inside the stream, where keep-alive pings cover a slow engine reload.
        lease = await self._admit(req)
        return _StreamIterator(self._iterate(lease, prompt, req.sampling), lease, self)

    async def _admit(self, req: Request) -> _Lease:
        self._check_admissible(req)
        await self._queue.enter()
        if (
            self._shutting_down
        ):  # shutdown may have started while this request was queued
            self._queue.leave()
            raise ServiceUnavailableError("Server is shutting down")
        return _Lease(req.session_id)

    def _release(self, lease: _Lease) -> None:
        if (
            lease.released
        ):  # every path (failure, cancellation, early close) releases exactly once
            return
        lease.released = True
        if lease.context is not None:
            self._contexts.release(lease.context, lease.text)
        self._queue.leave()
        self._idle_since = time.monotonic()

    async def _ensure_loaded(self) -> None:
        if self._status is HealthStatus.READY:
            return
        async with self._load_lock:
            if self._status is HealthStatus.READY:
                return
            self._status = HealthStatus.LOADING
            try:
                await asyncio.to_thread(self._backend.load)
            except Exception as exc:
                self._status = HealthStatus.UNLOADED
                raise InternalServerError(f"Engine failed to load: {exc}") from exc
            self._status = HealthStatus.READY
            self._idle_since = time.monotonic()

    async def _iterate(
        self, lease: _Lease, prompt: str, sampling
    ) -> AsyncIterator[StreamDelta]:
        try:
            await self._ensure_loaded()
            lease.context = await asyncio.to_thread(
                self._contexts.select, lease.session_id, prompt
            )
            await asyncio.to_thread(self._backend.set_context, lease.context.ctx_id)
            if self._shutting_down:
                raise ServiceUnavailableError("Server is shutting down")
            queue: asyncio.Queue = asyncio.Queue()
            loop = asyncio.get_running_loop()
            handle = self._backend.generate_async(
                prompt,
                sampling,
                lambda _token, text: loop.call_soon_threadsafe(queue.put_nowait, text),
            )
            self._active.add(handle)
            waiter = asyncio.ensure_future(
                asyncio.to_thread(_wait_then_signal, handle, loop, queue)
            )
            deadline = loop.time() + self._config.request_timeout
            try:
                while True:
                    try:
                        piece = await asyncio.wait_for(
                            queue.get(), max(deadline - loop.time(), 0)
                        )
                    except asyncio.TimeoutError:
                        raise RequestTimeoutError(
                            "Generation exceeded request_timeout"
                        ) from None
                    if piece is _END:
                        break
                    yield StreamDelta(text=piece)
                result = await waiter  # re-raises the engine's exception, if any
                lease.result = result
                if result.finish_reason is FinishReason.CANCELLED:
                    yield StreamDelta(finish_reason=FinishReason.CANCELLED)
                    return
                lease.text = prompt + result.text
                yield StreamDelta(finish_reason=result.finish_reason)
            except asyncio.CancelledError:
                await self._stop(handle, waiter)
                raise
            finally:
                if not waiter.done():
                    await self._stop(handle, waiter)
                self._active.discard(handle)
        finally:
            self._release(
                lease
            )  # every exit path, including the early ``return`` after a cancellation

    @staticmethod
    async def _stop(handle: BackendRequestHandle, waiter: asyncio.Future) -> None:
        """Cancel the engine request and wait until it has really stopped; extra cancellations do not cut the wait short."""
        handle.cancel()
        cancelled = False
        while not waiter.done():
            try:
                await asyncio.shield(waiter)
            except asyncio.CancelledError:
                cancelled = True
            except Exception:
                return  # the engine failed while stopping; nothing left to wait for
        if cancelled:
            raise asyncio.CancelledError

    # ── idle reclamation ──

    async def _reap_loop(self) -> None:
        while True:
            await asyncio.sleep(self._reap_interval)
            try:
                await self._reap_once()
            except Exception:
                logger.exception(
                    "Idle reclamation failed; retrying at the next interval"
                )

    async def _reap_once(self) -> None:
        """Reap idle contexts and unload an idle engine while holding the slot, so the engine backend is only
        ever touched by one caller at a time."""
        if self._queue.busy:
            return
        await self._queue.enter()
        try:
            await asyncio.to_thread(self._contexts.reap_idle)
            idle_for = time.monotonic() - self._idle_since
            if (
                self._status is HealthStatus.READY
                and self._config.keep_alive > 0
                and idle_for >= self._config.keep_alive
            ):
                async with self._load_lock:
                    self._status = (
                        HealthStatus.UNLOADED
                    )  # leave READY before the engine is touched
                    await asyncio.to_thread(self._contexts.clear)
                    await asyncio.to_thread(self._backend.unload)
                    logger.info(
                        "Engine unloaded after %.0fs idle", self._config.keep_alive
                    )
        finally:
            self._queue.leave()


class _StreamIterator:
    """Wraps the stream generator so closing it before the first pull still releases the slot (a never-started
    generator would never run its ``finally``)."""

    def __init__(
        self,
        source: AsyncIterator[StreamDelta],
        lease: _Lease,
        owner: OrchestratedInferenceService,
    ) -> None:
        self._source, self._lease, self._owner, self._started = (
            source,
            lease,
            owner,
            False,
        )

    def __aiter__(self) -> _StreamIterator:
        return self

    async def __anext__(self) -> StreamDelta:
        self._started = True
        return await self._source.__anext__()

    async def aclose(self) -> None:
        if self._started:
            await self._source.aclose()
        else:
            self._started = True
            self._owner._release(self._lease)


def _wait_then_signal(
    handle: BackendRequestHandle, loop: asyncio.AbstractEventLoop, queue: asyncio.Queue
) -> BackendGenerateResult:
    try:
        return handle.wait()
    finally:
        try:
            loop.call_soon_threadsafe(
                queue.put_nowait, _END
            )  # also on failure, so the stream ends instead of timing out
        except RuntimeError:  # the loop is already closed during shutdown
            pass
