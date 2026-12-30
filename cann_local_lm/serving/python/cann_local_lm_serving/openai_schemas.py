# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Pydantic models for the OpenAI-compatible wire format: request validation and response envelopes."""

from __future__ import annotations

import math
from typing import Annotated, Any, Dict, List, Literal, Optional, Tuple, Union
import time
import uuid

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    StringConstraints,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from .service import (
    ChatCompletionInput,
    ChatMessage,
    CompletionOutput,
    HealthInfo,
    ModelInfo,
    SamplingOptions,
    TextCompletionInput,
)

NonBlank = Annotated[StrictStr, StringConstraints(strip_whitespace=True, min_length=1)]
_MAX_STOP_SEQUENCES = 4

# OpenAI fields this server does not implement. Values equal to a documented default are accepted (many SDKs
# always send them); any other value is rejected with HTTP 400 instead of being silently ignored.
_UNSUPPORTED_DEFAULTS: Dict[str, Tuple[Any, ...]] = {
    "n": (None, 1),
    "presence_penalty": (None, 0, 0.0),
    "frequency_penalty": (None, 0, 0.0),
    "logit_bias": (None, {}),
    "logprobs": (None, False),
    "top_logprobs": (None,),
    "tools": (None, []),
    "tool_choice": (None, "none"),
    "functions": (None, []),
    "function_call": (None, "none"),
    "response_format": (None, {"type": "text"}),
    "stream_options": (None, {}, {"include_usage": False}),
    "best_of": (None, 1),
    "echo": (None, False),
    "suffix": (None, ""),
}


def _matches_default(value: Any, defaults: Tuple[Any, ...]) -> bool:
    """Compare without bool/int conflation (True != 1, 0 != False) and without NaN."""
    for default in defaults:
        if default is None:
            if value is None:
                return True
        elif isinstance(default, bool):
            if value is default:
                return True
        elif isinstance(default, (int, float)):
            if (
                not isinstance(value, bool)
                and isinstance(value, (int, float))
                and math.isfinite(value)
                and value == default
            ):
                return True
        elif isinstance(default, dict):
            if (
                isinstance(value, dict)
                and value == default
                and all(type(value[k]) is type(default[k]) for k in default)
            ):
                return True
        elif type(value) is type(default) and value == default:
            return True
    return False


class _BaseRequest(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    model: NonBlank
    stream: StrictBool = False
    session_id: Optional[NonBlank] = None
    max_tokens: Optional[StrictInt] = Field(default=None, ge=1)
    max_completion_tokens: Optional[StrictInt] = Field(default=None, ge=1)
    temperature: Optional[Union[StrictFloat, StrictInt]] = Field(
        default=None, ge=0.0, le=2.0
    )
    top_p: Optional[Union[StrictFloat, StrictInt]] = Field(default=None, gt=0.0, le=1.0)
    seed: Optional[StrictInt] = Field(default=None, ge=0)
    stop: Optional[Union[StrictStr, List[StrictStr]]] = None

    @model_validator(mode="before")
    @classmethod
    def _reject_unsupported(cls, data: Any) -> Any:
        if isinstance(data, dict):
            for field, defaults in _UNSUPPORTED_DEFAULTS.items():
                if field in data and not _matches_default(data[field], defaults):
                    raise PydanticCustomError(
                        "unsupported_parameter",
                        f"Parameter '{field}' is not supported with non-default value",
                        {"param": field},
                    )
        return data

    @field_validator("stop")
    @classmethod
    def _check_stop(
        cls, value: Optional[Union[StrictStr, List[StrictStr]]]
    ) -> Optional[Union[StrictStr, List[StrictStr]]]:
        items = [value] if isinstance(value, str) else (value or [])
        if len(items) > _MAX_STOP_SEQUENCES or any(not item for item in items):
            raise ValueError(
                f"Parameter 'stop' supports at most {_MAX_STOP_SEQUENCES} non-empty strings"
            )
        return value

    @model_validator(mode="after")
    def _check_max_tokens(self) -> _BaseRequest:
        if (
            self.max_tokens is not None
            and self.max_completion_tokens is not None
            and self.max_tokens != self.max_completion_tokens
        ):
            raise ValueError(
                "Parameters 'max_tokens' and 'max_completion_tokens' conflict"
            )
        return self

    def to_sampling(self) -> SamplingOptions:
        stop = (
            ()
            if self.stop is None
            else ((self.stop,) if isinstance(self.stop, str) else tuple(self.stop))
        )
        return SamplingOptions(
            max_tokens=self.max_tokens
            if self.max_tokens is not None
            else self.max_completion_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            seed=self.seed,
            stop=stop,
        )

    def _session_id(self, header_session_id: Optional[str]) -> Optional[str]:
        header = (
            header_session_id.strip()
            if header_session_id and header_session_id.strip()
            else None
        )
        return self.session_id or header


class ChatMessageSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")
    role: Literal["system", "user", "assistant"]
    content: StrictStr


class ChatCompletionRequest(_BaseRequest):
    messages: List[ChatMessageSchema] = Field(min_length=1)

    def to_input(self, header_session_id: Optional[str] = None) -> ChatCompletionInput:
        return ChatCompletionInput(
            model=self.model,
            messages=tuple(
                ChatMessage(role=m.role, content=m.content) for m in self.messages
            ),
            sampling=self.to_sampling(),
            session_id=self._session_id(header_session_id),
            stream=self.stream,
        )


class TextCompletionRequest(_BaseRequest):
    prompt: StrictStr = Field(min_length=1)

    def to_input(self, header_session_id: Optional[str] = None) -> TextCompletionInput:
        return TextCompletionInput(
            model=self.model,
            prompt=self.prompt,
            sampling=self.to_sampling(),
            session_id=self._session_id(header_session_id),
            stream=self.stream,
        )


def new_request_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:24]}"


def build_health_response(info: HealthInfo) -> Dict[str, Any]:
    return {"status": info.status.value, "model": info.model}


def build_model_object(info: ModelInfo) -> Dict[str, Any]:
    obj: Dict[str, Any] = {
        "id": info.id,
        "object": "model",
        "created": info.created,
        "owned_by": info.owned_by,
    }
    if info.max_model_len is not None:
        obj["max_model_len"] = info.max_model_len
    return obj


def build_model_list_response(models: List[ModelInfo]) -> Dict[str, Any]:
    return {"object": "list", "data": [build_model_object(info) for info in models]}


def _completion_response(
    object_name: str,
    id_prefix: str,
    model: str,
    output: CompletionOutput,
    choice: Dict[str, Any],
    request_id: Optional[str],
    created: Optional[int],
) -> Dict[str, Any]:
    return {
        "id": request_id or new_request_id(id_prefix),
        "object": object_name,
        "created": created if created is not None else int(time.time()),
        "model": model,
        "choices": [
            {"index": 0, **choice, "finish_reason": output.finish_reason.value}
        ],
        "usage": {
            "prompt_tokens": output.prompt_tokens,
            "completion_tokens": output.completion_tokens,
            "total_tokens": output.prompt_tokens + output.completion_tokens,
        },
    }


def build_chat_completion_response(
    model: str,
    output: CompletionOutput,
    *,
    request_id: Optional[str] = None,
    created: Optional[int] = None,
) -> Dict[str, Any]:
    return _completion_response(
        "chat.completion",
        "chatcmpl",
        model,
        output,
        {"message": {"role": "assistant", "content": output.text}},
        request_id,
        created,
    )


def build_text_completion_response(
    model: str,
    output: CompletionOutput,
    *,
    request_id: Optional[str] = None,
    created: Optional[int] = None,
) -> Dict[str, Any]:
    return _completion_response(
        "text_completion",
        "cmpl",
        model,
        output,
        {"text": output.text},
        request_id,
        created,
    )
