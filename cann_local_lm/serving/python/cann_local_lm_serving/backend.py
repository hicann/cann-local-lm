# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Boundary B: the orchestration layer's contract with an inference engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, runtime_checkable

from .service import FinishReason, SamplingOptions

TokenCallback = Callable[[int, str], None]


@dataclass(frozen=True)
class BackendGenerateResult:
    """Outcome of one generation as reported by the engine."""

    token_ids: tuple[int, ...]
    text: str
    finish_reason: FinishReason


@runtime_checkable
class BackendRequestHandle(Protocol):
    """Handle of one in-flight generation; ``wait`` blocks and must run off the event loop."""

    def cancel(self) -> None: ...

    def wait(self) -> BackendGenerateResult: ...


@runtime_checkable
class EngineBackend(Protocol):
    """Minimal engine contract: one active generation at a time on the active context."""

    max_model_len: int | None

    def load(self) -> None: ...

    def unload(self) -> None: ...

    def create_context(self) -> int: ...

    def set_context(self, ctx_id: int) -> None: ...

    def destroy_context(self, ctx_id: int) -> None: ...

    def generate_async(
        self, prompt: str, sampling: SamplingOptions, on_token: TokenCallback | None
    ) -> BackendRequestHandle: ...
