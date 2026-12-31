# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""cann-local-lm Python bindings — ctypes passthrough over the C engine ABI.

Public surface (mirrors cann_local_lm/engine/api/c/c_api.h 1:1):
  Engine / Context / Request / Result   — handle wrappers (context-managed)
  build_model_artifact / build_engine_options / build_sampling_params /
  build_request_options / build_buffer  — marshaling helpers
  Status / FinishReason / RequestStatus — IntEnums (1:1 with c_api.h values)
  CannLmError / CannLmStatusError      — status -> exception
  get_library / is_library_available   — .so resolution

No runtime dependencies beyond the Python stdlib (ctypes). The engine .so is
loaded lazily on first Engine construction (or via get_library); point it at a
libcann_lm_engine.so whose architecture matches the running Python, e.g.:

    import cann_local_lm
    with cann_local_lm.Engine() as eng:        # no-model form (c_api.h:155)
        ctx = eng.create_context()
        eng.set_context(ctx)             # ADR-0002: activate the context
        r = eng.generate("hello")        # Result on SUCCESS; CannLmStatusError
                                        # (with .result) on FAILURE
"""

# cann_local_lm 为跨 distribution 共享命名空间: cann-local-lm-engine(本 wheel)装 cann_local_lm
# 顶层绑定, cann-local-lm(converter)装 cann_local_lm.converter/cann_local_lm.models。本 __init__ 含
# 真实重导出(使 cann_local_lm 成常规包)会隐影 PEP420 namespace → 故先 extend_path 把
# sys.path 上其它 cann_local_lm/ 目录并入 __path__, 两 wheel 同 env 不互隐。
__path__ = __import__("pkgutil").extend_path(__path__, __name__)  # noqa: E501

from ._enums import FinishReason, RequestStatus, Status
from .chat_template import (
    DEFAULT_REASONING_EFFORT,
    SUPPORTED_REASONING_EFFORTS,
    normalize_thinking_controls,
    extract_tool_param_types,
    parse_qwen4_assistant_text,
    parse_qwen4_tool_calls,
    render_qwen4_chat_prompt,
)
from ._ffi import get_library, is_library_available
from .engine import (
    Context,
    Engine,
    Request,
    Result,
    build_buffer,
    build_engine_options,
    build_model_artifact,
    build_request_options,
    build_sampling_params,
)
from .exceptions import CannLmError, CannLmStatusError, raise_for_status

__all__ = [
    # wrappers
    "Engine",
    "Context",
    "Request",
    "Result",
    # marshaling helpers
    "build_model_artifact",
    "build_engine_options",
    "build_sampling_params",
    "build_request_options",
    "build_buffer",
    # enums
    "Status",
    "FinishReason",
    "RequestStatus",
    # errors
    "CannLmError",
    "CannLmStatusError",
    "raise_for_status",
    # library
    "get_library",
    "is_library_available",
    # chat template / thinking controls
    "DEFAULT_REASONING_EFFORT",
    "SUPPORTED_REASONING_EFFORTS",
    "normalize_thinking_controls",
    "extract_tool_param_types",
    "parse_qwen4_assistant_text",
    "parse_qwen4_tool_calls",
    "render_qwen4_chat_prompt",
]
import os

__version__ = os.environ.get("CANN_LM_ENGINE_VERSION", "0.1.0")
