# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""cann-local-lm HTTP Server component (OpenAI-compatible HTTP serving layer).

Core HTTP and orchestration modules do not import ``cann_local_lm``; engine
integration lives exclusively in ``cann_backend.py`` and ``serve_cli.py``.
"""

__version__ = "0.1.0"

from .config import ServerConfig
from .service import (
    BadRequestError,
    ChatCompletionInput,
    ChatMessage,
    CompletionOutput,
    FinishReason,
    HealthInfo,
    HealthStatus,
    InferenceService,
    InternalServerError,
    ModelInfo,
    NotFoundError,
    RateLimitError,
    RequestCancelledError,
    RequestTimeoutError,
    SamplingOptions,
    ServerError,
    ServiceUnavailableError,
    StreamDelta,
    StubInferenceService,
    TextCompletionInput,
)
from .server import build_uvicorn_server, create_app, run_server

__all__ = [
    "BadRequestError",
    "ChatCompletionInput",
    "ChatMessage",
    "CompletionOutput",
    "FinishReason",
    "HealthInfo",
    "HealthStatus",
    "InferenceService",
    "InternalServerError",
    "ModelInfo",
    "NotFoundError",
    "RateLimitError",
    "RequestCancelledError",
    "RequestTimeoutError",
    "SamplingOptions",
    "ServerConfig",
    "ServerError",
    "ServiceUnavailableError",
    "StreamDelta",
    "StubInferenceService",
    "TextCompletionInput",
    "build_uvicorn_server",
    "create_app",
    "run_server",
]
