# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Server configuration: field table, validation, source merging, and CLI flags."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
import math
from typing import Any, Mapping

# (field, CLI flag, type, help)
_CLI_FIELDS = (
    ("host", "--host", str, "Bind address (default: 127.0.0.1)"),
    ("port", "--port", int, "Bind port (default: 8000)"),
    ("model_name", "--model-name", str, "Exposed model identifier"),
    (
        "chat_template_file",
        "--chat-template-file",
        str,
        "Optional path to Jinja2 chat template file",
    ),
    (
        "max_contexts",
        "--max-contexts",
        int,
        "Maximum number of cached Contexts (default: 4)",
    ),
    (
        "session_ttl",
        "--session-ttl",
        float,
        "Idle Context reclaim timeout in seconds (default: 300)",
    ),
    (
        "keep_alive",
        "--keep-alive",
        float,
        "Idle model unload timeout in seconds; 0 disables unload (default: 600)",
    ),
    (
        "max_queue_size",
        "--max-queue-size",
        int,
        "Maximum waiting queue length before returning 429 (default: 16)",
    ),
    (
        "queue_timeout",
        "--queue-timeout",
        float,
        "Maximum queue wait timeout in seconds (default: 60)",
    ),
    (
        "request_timeout",
        "--request-timeout",
        float,
        "Maximum execution time per request in seconds (default: 600)",
    ),
    (
        "shutdown_timeout",
        "--shutdown-timeout",
        float,
        "Graceful shutdown wait timeout in seconds (default: 10)",
    ),
    (
        "sse_ping_interval",
        "--sse-ping-interval",
        float,
        "SSE heartbeat interval in seconds during idle waits (default: 20)",
    ),
    (
        "context_overflow_policy",
        "--context-overflow-policy",
        str,
        "Action when prompt + max_tokens exceeds max_model_len: truncate or error (default: truncate)",
    ),
    (
        "context_keep_turns",
        "--context-keep-turns",
        int,
        "Recent conversation turns kept when truncating overflowed chat history (default: 6)",
    ),
)
_INT_RANGES = (
    ("port", 1, 65535),
    ("max_contexts", 1, None),
    ("max_queue_size", 0, None),
    ("context_keep_turns", 1, None),
)
_OVERFLOW_POLICIES = ("truncate", "error")
_POSITIVE_FLOATS = (
    "session_ttl",
    "queue_timeout",
    "request_timeout",
    "shutdown_timeout",
    "sse_ping_interval",
)


@dataclass(frozen=True)
class ServerConfig:
    """HTTP Server runtime configuration; effective precedence is CLI > file ``server`` section > defaults."""

    host: str = "127.0.0.1"
    port: int = 8000
    model_name: str = "local-model"
    chat_template_file: str | None = None
    max_contexts: int = 4
    session_ttl: float = 300.0
    keep_alive: float = 600.0
    max_queue_size: int = 16
    queue_timeout: float = 60.0
    request_timeout: float = 600.0
    shutdown_timeout: float = 10.0
    sse_ping_interval: float = 20.0
    context_overflow_policy: str = "truncate"
    context_keep_turns: int = 6

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate field types and ranges, raising ValueError on bad values."""
        for name in ("host", "model_name"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"server.{name} must be a non-empty string")
        template = self.chat_template_file
        if template is not None and (
            not isinstance(template, str) or not template.strip()
        ):
            raise ValueError(
                "server.chat_template_file must be a non-empty string or None"
            )
        for name, low, high in _INT_RANGES:
            value = getattr(self, name)
            valid = (
                not isinstance(value, bool) and isinstance(value, int) and value >= low
            )
            if high is not None:
                valid = valid and value <= high
            if not valid:
                bound = f"between {low} and {high}" if high is not None else f">= {low}"
                raise ValueError(f"server.{name} must be an integer {bound}")
        for name in _POSITIVE_FLOATS:
            self._require_finite(name, lambda v: v <= 0, "> 0")
        self._require_finite("keep_alive", lambda v: v < 0, ">= 0")
        if self.context_overflow_policy not in _OVERFLOW_POLICIES:
            allowed = ", ".join(_OVERFLOW_POLICIES)
            raise ValueError(
                f"server.context_overflow_policy must be one of: {allowed}"
            )

    def _require_finite(self, name: str, invalid: Any, bound: str) -> None:
        value = getattr(self, name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or invalid(value)
        ):
            raise ValueError(f"server.{name} must be a finite number {bound}")

    @classmethod
    def from_sources(
        cls,
        file_section: Mapping[str, Any] | None = None,
        cli_overrides: Mapping[str, Any] | None = None,
        *,
        default_model_name: str | None = None,
    ) -> ServerConfig:
        """Build a validated ServerConfig using precedence CLI > file > default."""
        allowed = {f.name for f in fields(cls)}
        merged: dict[str, Any] = {}
        if default_model_name is not None:
            merged["model_name"] = default_model_name
        for label, source in (
            ("config", file_section),
            ("CLI override", cli_overrides),
        ):
            if source is None:
                continue
            if not isinstance(source, Mapping):
                raise ValueError(f"server {label} must be a mapping")
            unknown = set(source) - allowed
            if unknown:
                raise ValueError(
                    f"unknown server {label} keys: {', '.join(sorted(unknown))}"
                )
            merged.update(
                {key: value for key, value in source.items() if value is not None}
            )
        return cls(**merged)


def add_server_args(parser: argparse.ArgumentParser) -> None:
    """Register every ServerConfig field as a ``--kebab-case`` flag defaulting to None (unset)."""
    for name, flag, arg_type, help_text in _CLI_FIELDS:
        parser.add_argument(
            flag, dest=name, type=arg_type, default=None, help=help_text
        )


def extract_cli_overrides(namespace: argparse.Namespace) -> dict[str, Any]:
    """Collect the ServerConfig fields the user actually passed on the command line."""
    return {
        name: getattr(namespace, name)
        for name, _, _, _ in _CLI_FIELDS
        if getattr(namespace, name, None) is not None
    }
