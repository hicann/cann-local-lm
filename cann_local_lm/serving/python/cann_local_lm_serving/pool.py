# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Admission and conversation memory: one execution slot with a bounded wait queue, and a fixed-size Context pool."""

from __future__ import annotations

import asyncio
from collections import deque
import os
import threading
import time
from typing import Callable, Optional

from .backend import EngineBackend
from .service import RateLimitError, ServiceUnavailableError


class ExecutionQueue:
    """One execution slot with a bounded FIFO of waiters: 429 when the queue is full, 503 on wait timeout.

    Ownership is handed over synchronously inside ``leave()`` (the woken waiter already owns the slot), so no
    newcomer can slip in between a release and the waiter resuming.
    """

    def __init__(self, max_queued: int, timeout: float) -> None:
        self._max_queued, self._timeout = max_queued, timeout
        self._active = False
        self._waiters: deque[asyncio.Future] = deque()
        self._idle = asyncio.Event()
        self._idle.set()

    @property
    def active(self) -> bool:
        return self._active

    @property
    def busy(self) -> bool:
        """True while a request holds the slot or is waiting for it."""
        return self._active or any(not w.done() for w in self._waiters)

    @property
    def idle(self) -> asyncio.Event:
        """Set whenever the slot is free; cleared the moment it is taken."""
        return self._idle

    async def enter(self) -> None:
        if self.busy:
            if len(self._waiters) >= self._max_queued:
                raise RateLimitError("Server is busy; retry later")
            waiter = asyncio.get_running_loop().create_future()
            self._waiters.append(waiter)
            try:
                await asyncio.wait_for(
                    waiter, self._timeout
                )  # resolution means the slot was handed to us
            except asyncio.TimeoutError:
                self._abandon(waiter)
                raise ServiceUnavailableError(
                    "Timed out waiting in the request queue"
                ) from None
            except BaseException:
                self._abandon(waiter)
                raise
            return
        self._active = True
        self._idle.clear()

    def leave(self) -> None:
        while self._waiters:
            waiter = self._waiters.popleft()
            if not waiter.done():
                waiter.set_result(None)  # hand the slot over; _active stays True
                return
        self._active = False
        self._idle.set()

    def reject_waiters(self, error: Exception) -> None:
        while self._waiters:
            waiter = self._waiters.popleft()
            if not waiter.done():
                waiter.set_exception(error)

    def _abandon(self, waiter: asyncio.Future) -> None:
        """A waiter that stops waiting: hand the slot on if it had already received it, otherwise just drop it."""
        if waiter.done() and not waiter.cancelled() and waiter.exception() is None:
            self.leave()  # the slot was handed over via set_result
        else:
            self._discard(waiter)

    def _discard(self, waiter: asyncio.Future) -> None:
        if waiter in self._waiters:
            self._waiters.remove(waiter)


# A shorter overlap is incidental (for example the "User: " the plain template adds to every prompt).
_MIN_SHARED_PREFIX = 32


def _shared_prefix(a: str, b: str) -> int:
    return len(os.path.commonprefix([a, b])) if a and b else 0


class Context:
    """One engine context plus what the pool needs to route to it."""

    def __init__(self, ctx_id: int, session_id: Optional[str], now: float) -> None:
        self.ctx_id, self.session_id, self.text, self.last_used, self.busy = (
            ctx_id,
            session_id,
            "",
            now,
            False,
        )


class ContextPool:
    """Routes each request by session id, then by the longest shared prefix among unbound contexts; creates or evicts.

    All methods take one lock: ``select``/``reap_idle``/``clear`` run on worker threads while ``release`` runs on
    the event loop.
    """

    def __init__(
        self,
        backend: EngineBackend,
        max_contexts: int,
        ttl: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._backend, self._max, self._ttl, self._now = (
            backend,
            max_contexts,
            ttl,
            clock,
        )
        self._contexts: dict[int, Context] = {}
        self._lock = threading.Lock()
        self.created = 0

    @property
    def busy(self) -> bool:
        with self._lock:
            return any(c.busy for c in self._contexts.values())

    def select(self, session_id: Optional[str], prompt: str) -> Context:
        with self._lock:
            idle = [c for c in self._contexts.values() if not c.busy]
            context = next(
                (c for c in idle if session_id and c.session_id == session_id), None
            )
            if context is None:
                unbound = [c for c in idle if c.session_id is None]
                context = max(
                    unbound, key=lambda c: _shared_prefix(c.text, prompt), default=None
                )
                if (
                    context is not None
                    and _shared_prefix(context.text, prompt) < _MIN_SHARED_PREFIX
                ):
                    context = None
            if context is None:
                if len(self._contexts) >= self._max:
                    victim = min(idle, key=lambda c: c.last_used, default=None)
                    if victim is None:
                        raise ServiceUnavailableError(
                            "All conversation contexts are in use"
                        )
                    self._backend.destroy_context(victim.ctx_id)
                    del self._contexts[victim.ctx_id]
                ctx_id = self._backend.create_context()
                self.created += 1
                context = Context(ctx_id, session_id, self._now())
                self._contexts[ctx_id] = context
            if session_id:
                context.session_id = session_id
            context.busy = True
            return context

    def release(self, context: Context, text: Optional[str]) -> None:
        with self._lock:
            if text is not None:
                context.text = text
            context.busy, context.last_used = False, self._now()

    def reap_idle(self) -> None:
        with self._lock:
            stale = [
                c
                for c in self._contexts.values()
                if not c.busy and self._now() - c.last_used > self._ttl
            ]
            for context in stale:
                self._backend.destroy_context(context.ctx_id)
                del self._contexts[context.ctx_id]

    def clear(self) -> None:
        with self._lock:
            for ctx_id in list(self._contexts):
                self._backend.destroy_context(ctx_id)
            self._contexts.clear()
