# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Chat template: loaded and compiled once; explicit file, then the model's tokenizer_config.json, then plain text."""

from __future__ import annotations

import json
import logging
import os
from typing import Iterable, Optional

from .service import ChatMessage

logger = logging.getLogger(__name__)
_SPECIAL_TOKENS = (
    "bos_token",
    "eos_token",
)  # Hugging Face templates commonly reference these


class ChatTemplate:
    """Renders chat messages; a missing or broken template degrades to plain text instead of failing requests."""

    def __init__(
        self, template_file: Optional[str] = None, model_dir: Optional[str] = None
    ) -> None:
        self._tokens: dict[str, str] = {}
        self._template: Optional[str] = None
        for path in (
            template_file,
            os.path.join(model_dir, "tokenizer_config.json") if model_dir else None,
        ):
            if path and os.path.isfile(path):
                try:
                    self._load(path)
                except Exception as exc:
                    logger.warning(
                        "Chat template %s is unusable (%s); using plain rendering",
                        path,
                        exc,
                    )
                if self._template:
                    break
        self._compiled = None
        if self._template is not None:
            try:
                from jinja2 import (
                    Template,
                )  # optional dependency, needed only when a template exists

                self._compiled = Template(self._template)
            except Exception as exc:
                logger.warning(
                    "Chat template failed to compile (%s); using plain rendering", exc
                )

    def _load(self, path: str) -> None:
        with open(path, encoding="utf-8") as handle:
            if not path.endswith(".json"):
                self._template = handle.read()
                return
            config = json.load(handle)
            self._template = config.get("chat_template")
            self._tokens = {
                name: config[name]
                for name in _SPECIAL_TOKENS
                if isinstance(config.get(name), str)
            }

    def render(self, messages: Iterable[ChatMessage]) -> str:
        messages = tuple(messages)
        if self._compiled is None:
            lines = [f"{m.role.capitalize()}: {m.content}" for m in messages]
            return "\n".join([*lines, "Assistant: "])
        turns = [{"role": m.role, "content": m.content} for m in messages]
        return self._compiled.render(
            messages=turns, add_generation_prompt=True, **self._tokens
        )


def truncate_messages(
    messages: Iterable[ChatMessage], keep_turns: int
) -> tuple[ChatMessage, ...]:
    """Keep leading system messages and the latest ``keep_turns`` conversation turns."""
    items = tuple(messages)
    if keep_turns < 1 or not items:
        return items
    system: list[ChatMessage] = []
    rest: list[ChatMessage] = []
    for msg in items:
        if msg.role == "system" and not rest:
            system.append(msg)
        else:
            rest.append(msg)
    if not rest:
        return tuple(system)

    turns: list[list[ChatMessage]] = []
    for msg in rest:
        if msg.role == "user" or not turns:
            turns.append([msg])
        else:
            turns[-1].append(msg)

    kept = [msg for turn in turns[-keep_turns:] for msg in turn]
    return tuple(system + kept)


def render_messages(
    messages: Iterable[ChatMessage],
    template_file: Optional[str] = None,
    model_dir: Optional[str] = None,
) -> str:
    """One-shot rendering; the orchestration layer keeps a ``ChatTemplate`` instead so templates load only once."""
    return ChatTemplate(template_file, model_dir).render(messages)
