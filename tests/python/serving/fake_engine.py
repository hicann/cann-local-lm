# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""FakeEngineBackend: a programmable stand-in for the engine used by the orchestration tests."""

from __future__ import annotations

import threading
import time

from cann_local_lm_serving.backend import (
    BackendGenerateResult,
    BackendRequestHandle,
    TokenCallback,
)
from cann_local_lm_serving.service import FinishReason, SamplingOptions


class FakeEngineBackend:
    """In-memory engine: fixed token stream with configurable delays, load failure, and call recording."""

    def __init__(
        self,
        *,
        tokens: tuple[str, ...] = ("你", "好", "！"),
        token_delay: float = 0.0,
        prefill_delay: float = 0.0,
        fail_load: bool = False,
        fail_set_context: bool = False,
        max_model_len: int | None = None,
        default_max_tokens: int | None = None,
    ) -> None:
        self.tokens, self.token_delay, self.prefill_delay = (
            tokens,
            token_delay,
            prefill_delay,
        )
        self.fail_load, self.fail_set_context = fail_load, fail_set_context
        self.max_model_len = max_model_len
        self.default_max_tokens = default_max_tokens
        self.loaded = False
        self.contexts: set[int] = set()
        self.prompts: list[str] = []
        self.created = self.cancelled = self.active = self.max_active = 0

    def load(self) -> None:
        if self.fail_load:
            raise RuntimeError("engine failed to load")
        self.loaded = True

    def unload(self) -> None:
        self.loaded = False
        self.contexts.clear()

    def create_context(self) -> int:
        ctx_id = max(self.contexts, default=0) + 1
        self.contexts.add(ctx_id)
        self.created += 1
        return ctx_id

    def set_context(self, ctx_id: int) -> None:
        if self.fail_set_context or ctx_id not in self.contexts:
            raise RuntimeError(f"unknown context {ctx_id}")

    def destroy_context(self, ctx_id: int) -> None:
        self.contexts.discard(ctx_id)

    def generate_async(
        self, prompt: str, sampling: SamplingOptions, on_token: TokenCallback | None
    ) -> BackendRequestHandle:
        if not self.loaded or self.active:
            raise RuntimeError("engine is unloaded or already generating")
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.prompts.append(prompt)
        return _FakeRequest(self, prompt, on_token)


class _FakeRequest:
    """Emits tokens from a worker thread the way the real engine callback does; ``cancel`` stops early."""

    def __init__(
        self, backend: FakeEngineBackend, prompt: str, on_token: TokenCallback | None
    ) -> None:
        self.backend, self.prompt, self.on_token = backend, prompt, on_token
        self.cancelled = False
        self.result: BackendGenerateResult | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        pieces: list[str] = []
        if self.backend.prefill_delay:
            time.sleep(self.backend.prefill_delay)
        for token in self.backend.tokens:
            if self.cancelled:
                break
            if self.backend.token_delay:
                time.sleep(self.backend.token_delay)
            pieces.append(token)
            if self.on_token:
                self.on_token(len(pieces), token)
        reason = FinishReason.CANCELLED if self.cancelled else FinishReason.STOP
        self.result = BackendGenerateResult(
            tuple(range(len(pieces))), "".join(pieces), reason
        )
        self.backend.active -= 1

    def cancel(self) -> None:
        self.cancelled = True
        self.backend.cancelled += 1

    def wait(self) -> BackendGenerateResult:
        self._thread.join()
        assert self.result is not None
        return self.result
