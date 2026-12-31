# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Chat prompt formatting, thinking controls, and tool-call helpers aligned with official Qwen4.

Strictly mirrors Qwen/Qwen4-35B-A3B `encoding_qwen4.py`:
  - Four official `reasoning_effort` tiers: `xhigh`, `high` (default), `low`, `off`.
  - Exact `(enable_thinking, reasoning_effort)` normalization & conflict checks.
  - Prepends `<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n`.
  - Optional `base_reasoning_effort` for KV-cache-preserving multi-turn switching:
    keeps Position 0 pinned to a non-`off` baseline effort (never poisons Position 0
    with `off`), toggles `off` via `<think></think>`, and emits a trailing turn-level
    effort directive when switching to another thinking tier.
  - Optional `preserve_thinking` (default True): when False, strips reasoning on
    assistant turns strictly before the last `user` turn.
  - Optional `tools`, `tool_choice`, and `assistant.tool_calls` rendering plus
    `parse_qwen4_tool_calls` for OpenAI-compatible agentic loops.
  - Generation prompt prefills `<|im_start|>assistant\n<think>` (no trailing newline)
    for `xhigh`/`high`/`low` (adaptive mode) or `<|im_start|>assistant\n<think></think>`
    for `off`.

Stdlib only (zero third-party dependencies).
"""

import copy
import json
import re

__all__ = [
    "SUPPORTED_REASONING_EFFORTS",
    "DEFAULT_REASONING_EFFORT",
    "THINKING_MAPPING",
    "reasoning_effort_instruction",
    "normalize_thinking_controls",
    "extract_tool_param_types",
    "parse_qwen4_assistant_text",
    "parse_qwen4_tool_calls",
    "render_qwen4_chat_prompt",
]

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"
VISION_START = "<|vision_start|>"
VISION_END = "<|vision_end|>"
IMAGE_PAD = "<|image_pad|>"
VIDEO_PAD = "<|video_pad|>"
AUDIO_START = "<|audio_start|>"
AUDIO_END = "<|audio_end|>"
AUDIO_PAD = "<|audio_pad|>"

SUPPORTED_ROLES = ("system", "user", "assistant", "tool")
SUPPORTED_REASONING_EFFORTS = ("xhigh", "high", "low", "off")
DEFAULT_REASONING_EFFORT = "high"

# Exact (enable_thinking, reasoning_effort) -> effective_reasoning_effort matrix
# from official Qwen4 `encoding_qwen4.py`.
THINKING_MAPPING = {
    (None, None): "high",
    (None, "off"): "off",
    (None, "low"): "low",
    (None, "high"): "high",
    (None, "xhigh"): "xhigh",
    (False, None): "off",
    (False, "off"): "off",
    (False, "low"): None,
    (False, "high"): None,
    (False, "xhigh"): None,
    (True, None): "high",
    (True, "off"): None,
    (True, "low"): "low",
    (True, "high"): "high",
    (True, "xhigh"): "xhigh",
}

_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_XML_FUNC_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.S)
_XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.S)


def reasoning_effort_instruction(effort):
    """Return the official Qwen4 system instruction for a validated effort tier."""
    if effort not in SUPPORTED_REASONING_EFFORTS:
        raise ValueError(
            f"unsupported reasoning_effort value: {effort!r}, "
            f"expected one of {SUPPORTED_REASONING_EFFORTS}"
        )
    return f"Reasoning effort is set to {effort}."


def normalize_thinking_controls(enable_thinking=None, reasoning_effort=None):
    """Validate and resolve `(enable_thinking, reasoning_effort)` -> effort tier."""
    if enable_thinking is not None and not isinstance(enable_thinking, bool):
        raise ValueError(
            f"unsupported enable_thinking value: {enable_thinking!r}, "
            "expected True, False, or None"
        )
    if reasoning_effort is not None and (
        not isinstance(reasoning_effort, str)
        or reasoning_effort not in SUPPORTED_REASONING_EFFORTS
    ):
        raise ValueError(
            f"unsupported reasoning_effort value: {reasoning_effort!r}, "
            f"expected one of {SUPPORTED_REASONING_EFFORTS}"
        )

    effective = THINKING_MAPPING.get((enable_thinking, reasoning_effort), None)
    if effective is None:
        raise ValueError(
            f"conflict thinking settings: enable_thinking={enable_thinking!r} "
            f"reasoning_effort={reasoning_effort!r}"
        )
    return effective


def _json_text(value):
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False)
    except TypeError:
        return str(value)


def _as_text(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for part in value:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                ptype = part.get("type")
                if ptype in (None, "text"):
                    text = part.get("text")
                    if text is not None:
                        parts.append(_json_text(text))
                elif ptype in ("image", "image_url"):
                    parts.append(f"{VISION_START}{IMAGE_PAD}{VISION_END}")
                elif ptype in ("video", "video_url"):
                    parts.append(f"{VISION_START}{VIDEO_PAD}{VISION_END}")
                elif ptype in ("audio", "audio_url"):
                    parts.append(f"{AUDIO_START}{AUDIO_PAD}{AUDIO_END}")
                else:
                    parts.append(_json_text(part))
            else:
                parts.append(_json_text(part))
        return "".join(parts)
    return _json_text(value)


def _normalize_tools(tools):
    if tools is None:
        return []
    if not isinstance(tools, list):
        raise ValueError("field 'tools' must be a list")
    normalized = []
    for t in tools:
        if not isinstance(t, dict):
            raise ValueError("unsupported tool spec: expected dict")
        if t.get("type") == "function" and "function" in t:
            normalized.append(t)
        elif "function" in t:
            normalized.append({"type": "function", "function": t["function"]})
        else:
            normalized.append({"type": "function", "function": t})
    return normalized


def _parse_tool_choice(tool_choice):
    """Return `(mode, forced_name)` where mode is 'auto' | 'none' | 'required' | 'function'."""
    if tool_choice is None:
        return "auto", ""
    if isinstance(tool_choice, str):
        if tool_choice in ("auto", "none", "required"):
            return tool_choice, ""
        raise ValueError(
            f"unsupported tool_choice value: {tool_choice!r}, "
            "expected 'auto', 'none', 'required', or function object"
        )
    if isinstance(tool_choice, dict):
        fn = tool_choice.get("function")
        if tool_choice.get("type") == "function" and isinstance(fn, dict):
            name = fn.get("name")
            if isinstance(name, str) and name.strip():
                return "function", name.strip()
        raise ValueError(
            "unsupported tool_choice object: expected {type: 'function', function: {name}}"
        )
    raise ValueError("unsupported tool_choice type")


def extract_tool_param_types(tools):
    """Build `{func_name: {param_name: schema_type}}` map from OpenAI `tools` list."""
    out = {}
    for t in _normalize_tools(tools):
        fn = t.get("function")
        if not isinstance(fn, dict):
            continue
        fname = fn.get("name")
        params = fn.get("parameters")
        if not isinstance(fname, str) or not fname or not isinstance(params, dict):
            continue
        props = params.get("properties")
        if not isinstance(props, dict):
            continue
        pmap = {}
        for pname, pspec in props.items():
            if isinstance(pspec, dict) and isinstance(pspec.get("type"), str):
                pmap[pname] = pspec["type"]
        if pmap:
            out[fname] = pmap
    return out


def _render_tools_block(tools_norm, choice_mode, forced_name):
    parts = [
        "\n\n# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n"
    ]
    for t in tools_norm:
        parts.append(json.dumps(t, ensure_ascii=False, separators=(",", ":")) + "\n")
    parts.append(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
        "<tool_call>\n"
        "<function={function-name}>\n"
        "<parameter={parameter-name}>\n"
        "{parameter-value}\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    if choice_mode == "required":
        parts.append("\n\nYou MUST call at least one of the provided functions.")
    elif choice_mode == "function" and forced_name:
        parts.append(f"\n\nYou MUST call the function '{forced_name}'.")
    return "".join(parts)


def _render_tool_calls(tool_calls):
    if tool_calls is None:
        return ""
    if not isinstance(tool_calls, list):
        raise ValueError("assistant 'tool_calls' must be a list")
    parts = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            raise ValueError("tool_call entry must be a dict")
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("tool_call missing string 'name'")
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            args_str = raw_args.strip()
            if not args_str:
                args_obj = {}
            else:
                try:
                    args_obj = json.loads(args_str)
                except ValueError as exc:
                    raise ValueError("tool arguments not valid JSON") from exc
        elif raw_args is None:
            args_obj = {}
        elif isinstance(raw_args, dict):
            args_obj = raw_args
        else:
            raise ValueError("unsupported tool arguments type")
        if not isinstance(args_obj, dict):
            raise ValueError("tool arguments JSON must be an object")
        buf = [f"<tool_call>\n<function={name}>\n"]
        for k, v in args_obj.items():
            val_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
            buf.append(f"<parameter={k}>\n{val_str}\n</parameter>\n")
        buf.append("</function>\n</tool_call>")
        parts.append("".join(buf))
    return "".join(parts)


def _coerce_param_value(raw_val, schema_type=None):
    if schema_type == "string":
        return raw_val
    if schema_type in ("integer", "number", "boolean", "object", "array"):
        try:
            return json.loads(raw_val)
        except ValueError:
            return raw_val
    if raw_val in ("true", "false", "null") or (raw_val and raw_val[0] in ("{", "[")):
        try:
            return json.loads(raw_val)
        except ValueError:
            return raw_val
    return raw_val


def parse_qwen4_tool_calls(visible_text, *, id_prefix="call", tool_param_types=None):
    """Extract OpenAI-compatible `tool_calls` from Qwen4 visible output.

    Supports both official Qwen4 XML (`<tool_call><function=...><parameter=...>`)
    and JSON fallback (`<tool_call>{"name": ..., "arguments": ...}</tool_call>`).
    Returns `(clean_content, tool_calls)`.
    """
    if not visible_text or TOOL_CALL_OPEN not in visible_text:
        return (visible_text or "").strip(), []

    param_types = tool_param_types or {}
    tool_calls = []
    kept_segments = []
    cursor = 0

    for match in _TOOL_CALL_BLOCK_RE.finditer(visible_text):
        kept_segments.append(visible_text[cursor : match.start()])
        cursor = match.end()
        body = match.group(1).strip()

        parsed_any = False
        for fm in _XML_FUNC_RE.finditer(body):
            fname = fm.group(1).strip()
            fbody = fm.group(2)
            schema_map = param_types.get(fname, {})
            args = {}
            for pm in _XML_PARAM_RE.finditer(fbody):
                pname = pm.group(1).strip()
                pval = pm.group(2).strip()
                args[pname] = _coerce_param_value(pval, schema_map.get(pname))
            idx = len(tool_calls)
            tool_calls.append(
                {
                    "index": idx,
                    "id": f"{id_prefix}_{idx}",
                    "type": "function",
                    "function": {
                        "name": fname,
                        "arguments": json.dumps(
                            args, ensure_ascii=False, separators=(",", ":")
                        ),
                    },
                }
            )
            parsed_any = True

        if not parsed_any and body.startswith("{"):
            try:
                obj = json.loads(body)
            except ValueError:
                obj = None
            if (
                isinstance(obj, dict)
                and isinstance(obj.get("name"), str)
                and obj["name"].strip()
            ):
                fname = obj["name"].strip()
                raw_args = obj.get("arguments", {})
                if isinstance(raw_args, str):
                    args_str = raw_args
                else:
                    args_str = json.dumps(
                        raw_args if raw_args is not None else {},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                idx = len(tool_calls)
                tool_calls.append(
                    {
                        "index": idx,
                        "id": f"{id_prefix}_{idx}",
                        "type": "function",
                        "function": {"name": fname, "arguments": args_str},
                    }
                )
                parsed_any = True

        if not parsed_any:
            kept_segments.append(match.group(0))

    kept_segments.append(visible_text[cursor:])
    clean_content = "".join(kept_segments).strip()
    return clean_content, tool_calls


def parse_qwen4_assistant_text(raw_text, *, think_prefilled=True):
    """Split a generated Qwen4 assistant reply into `(reasoning_content, content)`."""
    if not raw_text:
        return "", ""
    text = raw_text
    if text.endswith(IM_END):
        text = text[: -len(IM_END)]

    # When think_prefilled is False (reasoning_effort == "off"), the prompt already
    # closed `<think></think>`, so any `<think>` in the reply is literal visible content.
    if not think_prefilled:
        return "", text.strip()

    if text.startswith(THINK_OPEN):
        close_idx = text.find(THINK_CLOSE, len(THINK_OPEN))
        if close_idx >= 0:
            reasoning = text[len(THINK_OPEN) : close_idx].strip()
            answer = text[close_idx + len(THINK_CLOSE) :].strip()
            return reasoning, answer
        return text[len(THINK_OPEN) :].strip(), ""

    close_idx = text.find(THINK_CLOSE)
    if close_idx >= 0:
        reasoning = text[:close_idx].strip()
        answer = text[close_idx + len(THINK_CLOSE) :].strip()
        return reasoning, answer
    return text.strip(), ""


def _extract_assistant_fields(msg):
    """Extract normalized `(reasoning, content)` from an assistant message dict."""
    raw_content = _as_text(msg.get("content"))
    has_explicit_reasoning = "reasoning_content" in msg or "reasoning" in msg
    if has_explicit_reasoning:
        raw_reasoning = (
            msg.get("reasoning_content")
            if "reasoning_content" in msg
            else msg.get("reasoning")
        )
        return _as_text(raw_reasoning).strip(), raw_content.strip()

    stripped = raw_content.lstrip()
    if stripped.startswith(THINK_OPEN):
        close_idx = stripped.find(THINK_CLOSE, len(THINK_OPEN))
        if close_idx >= 0:
            reasoning = stripped[len(THINK_OPEN) : close_idx].strip()
            content = stripped[close_idx + len(THINK_CLOSE) :].strip()
            return reasoning, content
    return "", raw_content.strip()


def render_qwen4_chat_prompt(
    messages,
    *,
    add_generation_prompt=True,
    enable_thinking=None,
    reasoning_effort=None,
    preserve_thinking=True,
    base_reasoning_effort=None,
    tools=None,
    tool_choice=None,
):
    """Render `messages` into the Qwen4 prompt string.

    When `base_reasoning_effort` is None, strictly matches official `encoding_qwen4.py`.
    When `base_reasoning_effort` is set, pins Position 0 to a non-`off` baseline effort
    to preserve KV-cache/GDN prefix reuse across multi-turn effort switches (`off` ->
    `<think></think>`; other tiers != baseline emit a trailing effort directive).
    """
    if preserve_thinking is not None and not isinstance(preserve_thinking, bool):
        raise ValueError(
            f"unsupported preserve_thinking value: {preserve_thinking!r}, "
            "expected True, False, or None"
        )
    if preserve_thinking is None:
        preserve_thinking = True

    effective_effort = normalize_thinking_controls(
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
    )

    if base_reasoning_effort is not None:
        if (
            not isinstance(base_reasoning_effort, str)
            or base_reasoning_effort not in SUPPORTED_REASONING_EFFORTS
        ):
            raise ValueError(
                f"unsupported base_reasoning_effort value: {base_reasoning_effort!r}, "
                f"expected one of {SUPPORTED_REASONING_EFFORTS}"
            )
        # Never poison Position 0 with "off" (locks Qwen4 to zero thinking on later turns).
        pos0_effort = (
            DEFAULT_REASONING_EFFORT
            if base_reasoning_effort == "off"
            else base_reasoning_effort
        )
    else:
        pos0_effort = effective_effort

    choice_mode, forced_name = _parse_tool_choice(tool_choice)
    tools_norm = [] if choice_mode == "none" else _normalize_tools(tools)

    msgs = copy.deepcopy(list(messages))
    for m in msgs:
        if m.get("role") == "developer":
            m["role"] = "system"
        role = m.get("role")
        if role not in SUPPORTED_ROLES:
            raise ValueError(
                f"unsupported message role: {role!r}, expected {SUPPORTED_ROLES}"
            )

    if not preserve_thinking:
        last_user = -1
        for idx in range(len(msgs) - 1, -1, -1):
            if msgs[idx].get("role") == "user":
                last_user = idx
                break
        for idx, m in enumerate(msgs):
            if idx < last_user and m.get("role") == "assistant":
                _, visible = _extract_assistant_fields(m)
                m["reasoning_content"] = ""
                m["content"] = visible

    leading_system = reasoning_effort_instruction(pos0_effort)
    if tools_norm:
        leading_system += _render_tools_block(tools_norm, choice_mode, forced_name)

    out = [f"{IM_START}system\n{leading_system}{IM_END}\n"]
    for m in msgs:
        role = m["role"]
        if role == "system":
            out.append(f"{IM_START}system\n{_as_text(m.get('content'))}{IM_END}\n")
        elif role == "user":
            out.append(f"{IM_START}user\n{_as_text(m.get('content'))}{IM_END}\n")
        elif role == "tool":
            out.append(f"{IM_START}tool\n{_as_text(m.get('content'))}\n{IM_END}\n")
        elif role == "assistant":
            reasoning, content = _extract_assistant_fields(m)
            tc_str = (
                _render_tool_calls(m.get("tool_calls"))
                if m.get("tool_calls") is not None
                else ""
            )
            out.append(
                f"{IM_START}assistant\n{THINK_OPEN}{reasoning}{THINK_CLOSE}"
                f"{content}{tc_str}{IM_END}\n"
            )

    if add_generation_prompt:
        if (
            base_reasoning_effort is not None
            and effective_effort != "off"
            and effective_effort != pos0_effort
        ):
            out.append(
                f"{IM_START}system\n{reasoning_effort_instruction(effective_effort)}{IM_END}\n"
            )
        out.append(f"{IM_START}assistant\n{THINK_OPEN}")
        if effective_effort == "off":
            out.append(THINK_CLOSE)

    return "".join(out)
