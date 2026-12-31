# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Unit tests for official Qwen4 4-tier thinking controls & prompt rendering."""

import argparse
import importlib.util
from pathlib import Path
import pytest

import cann_local_lm
from cann_local_lm import chat, generate
from cann_local_lm.chat_template import (
    DEFAULT_REASONING_EFFORT,
    SUPPORTED_REASONING_EFFORTS,
    THINKING_MAPPING,
    normalize_thinking_controls,
    parse_qwen4_assistant_text,
    reasoning_effort_instruction,
    render_qwen4_chat_prompt,
)


class TestNormalizeThinkingControls:
    def test_supported_tiers_match_official_four(self):
        assert SUPPORTED_REASONING_EFFORTS == ("xhigh", "high", "low", "off")
        assert DEFAULT_REASONING_EFFORT == "high"

    @pytest.mark.parametrize(
        "enable_thinking,reasoning_effort,expected",
        [
            (None, None, "high"),
            (None, "off", "off"),
            (None, "low", "low"),
            (None, "high", "high"),
            (None, "xhigh", "xhigh"),
            (False, None, "off"),
            (False, "off", "off"),
            (True, None, "high"),
            (True, "low", "low"),
            (True, "high", "high"),
            (True, "xhigh", "xhigh"),
        ],
    )
    def test_valid_combinations(self, enable_thinking, reasoning_effort, expected):
        assert (
            normalize_thinking_controls(enable_thinking, reasoning_effort) == expected
        )
        assert THINKING_MAPPING[(enable_thinking, reasoning_effort)] == expected

    @pytest.mark.parametrize(
        "enable_thinking,reasoning_effort",
        [
            (False, "low"),
            (False, "high"),
            (False, "xhigh"),
            (True, "off"),
        ],
    )
    def test_conflicting_combinations_raise(self, enable_thinking, reasoning_effort):
        with pytest.raises(ValueError, match="conflict thinking settings"):
            normalize_thinking_controls(enable_thinking, reasoning_effort)

    @pytest.mark.parametrize("bad_effort", ["medium", "none", "HIGH", "", 123])
    def test_invalid_effort_raises(self, bad_effort):
        with pytest.raises(ValueError, match="unsupported reasoning_effort"):
            normalize_thinking_controls(None, bad_effort)

    @pytest.mark.parametrize("bad_enable", ["true", 1, 0])
    def test_invalid_enable_thinking_type_raises(self, bad_enable):
        with pytest.raises(ValueError, match="unsupported enable_thinking"):
            normalize_thinking_controls(bad_enable, None)


class TestRenderQwen4ChatPrompt:
    @pytest.mark.parametrize("effort", ("xhigh", "high", "low"))
    def test_adaptive_tiers_inject_system_and_open_think(self, effort):
        out = render_qwen4_chat_prompt(
            [{"role": "user", "content": "1+1=?"}],
            reasoning_effort=effort,
        )
        assert out == (
            f"<|im_start|>system\n{reasoning_effort_instruction(effort)}<|im_end|>\n"
            "<|im_start|>user\n1+1=?<|im_end|>\n"
            "<|im_start|>assistant\n<think>"
        )

    def test_off_tier_prefills_empty_think_block(self):
        out = render_qwen4_chat_prompt(
            [{"role": "user", "content": "1+1=?"}],
            reasoning_effort="off",
        )
        assert out == (
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            "<|im_start|>user\n1+1=?<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>"
        )

    def test_default_is_high(self):
        out = render_qwen4_chat_prompt([{"role": "user", "content": "hi"}])
        assert out.startswith(
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
        )
        assert out.endswith("<|im_start|>assistant\n<think>")

    def test_user_system_and_developer_alias_follow_effort_instruction(self):
        out = render_qwen4_chat_prompt(
            [
                {"role": "developer", "content": "Be concise."},
                {"role": "user", "content": "hi"},
            ],
            reasoning_effort="low",
        )
        assert out == (
            "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n"
            "<|im_start|>system\nBe concise.<|im_end|>\n"
            "<|im_start|>user\nhi<|im_end|>\n"
            "<|im_start|>assistant\n<think>"
        )

    def test_preserve_thinking_true_vs_false(self):
        msgs = [
            {"role": "user", "content": "q1"},
            {
                "role": "assistant",
                "reasoning_content": "  step 1  ",
                "content": "  a1  ",
            },
            {"role": "user", "content": "q2"},
        ]
        kept = render_qwen4_chat_prompt(
            msgs, reasoning_effort="high", preserve_thinking=True
        )
        dropped = render_qwen4_chat_prompt(
            msgs, reasoning_effort="high", preserve_thinking=False
        )
        assert "<|im_start|>assistant\n<think>step 1</think>a1<|im_end|>\n" in kept
        assert "<|im_start|>assistant\n<think></think>a1<|im_end|>\n" in dropped

    def test_parse_assistant_prefilled_and_non_prefilled(self):
        assert parse_qwen4_assistant_text(
            "step 1</think>answer", think_prefilled=True
        ) == (
            "step 1",
            "answer",
        )
        assert parse_qwen4_assistant_text("</think>direct", think_prefilled=True) == (
            "",
            "direct",
        )
        assert parse_qwen4_assistant_text(
            "<think>r</think>ans<|im_end|>", think_prefilled=True
        ) == ("r", "ans")
        assert parse_qwen4_assistant_text("plain answer", think_prefilled=False) == (
            "",
            "plain answer",
        )
        # PY-01: when think_prefilled=False (reasoning_effort="off"), the prompt already
        # closed <think></think>, so literal <think> tags in the reply must NOT be stripped.
        assert parse_qwen4_assistant_text(
            "<think> tag starts a thought block", think_prefilled=False
        ) == ("", "<think> tag starts a thought block")
        assert parse_qwen4_assistant_text(
            "<think>demo</think> answer<|im_end|>", think_prefilled=False
        ) == ("", "<think>demo</think> answer")
        assert parse_qwen4_assistant_text(
            "  <think>unclosed example  ", think_prefilled=False
        ) == ("", "<think>unclosed example")
        assert parse_qwen4_assistant_text(
            "<think>unclosed thought", think_prefilled=True
        ) == ("unclosed thought", "")

    def test_as_text_multimodal_none_text_and_json_dict(self):
        # PY-02: align multimodal tokens, None text parts, and JSON serialization with encoding_qwen4.py.
        out = render_qwen4_chat_prompt(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": "cat.jpg"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://example.com/a.png"},
                        },
                        {"type": "video", "video": "clip.mp4"},
                        {
                            "type": "video_url",
                            "video_url": {"url": "https://example.com/v.mp4"},
                        },
                        {"type": "audio", "audio": "clip.wav"},
                        {
                            "type": "audio_url",
                            "audio_url": {"url": "https://example.com/a.wav"},
                        },
                        {"type": "text", "text": None},
                        {"type": "text", "text": "describe"},
                    ],
                },
                {
                    "role": "tool",
                    "content": {"temp": 22, "city": "北京", "ok": True},
                },
            ],
            reasoning_effort="off",
        )
        expected_media = (
            "<|vision_start|><|image_pad|><|vision_end|>"
            "<|vision_start|><|image_pad|><|vision_end|>"
            "<|vision_start|><|video_pad|><|vision_end|>"
            "<|vision_start|><|video_pad|><|vision_end|>"
            "<|audio_start|><|audio_pad|><|audio_end|>"
            "<|audio_start|><|audio_pad|><|audio_end|>"
            "describe"
        )
        assert f"<|im_start|>user\n{expected_media}<|im_end|>\n" in out
        assert "None" not in out
        assert (
            '<|im_start|>tool\n{"temp": 22, "city": "北京", "ok": true}\n<|im_end|>\n'
            in out
        )

        # List/dict reasoning_content with text: None should also serialize cleanly without "None".
        out_r = render_qwen4_chat_prompt(
            [
                {"role": "user", "content": "q"},
                {
                    "role": "assistant",
                    "reasoning_content": [
                        {"type": "text", "text": None},
                        {"type": "text", "text": "step 1"},
                        {"type": "meta", "k": "值"},
                    ],
                    "content": [
                        {"type": "text", "text": None},
                        {"type": "text", "text": "done"},
                    ],
                },
                {"role": "user", "content": "next"},
            ],
            reasoning_effort="high",
            preserve_thinking=True,
        )
        assert (
            '<|im_start|>assistant\n<think>step 1{"type": "meta", "k": "值"}</think>done<|im_end|>\n'
            in out_r
        )

    def test_matches_official_checkpoint_encoding_qwen4_if_present(self):
        import os
        import sys

        ckpt_dir = Path(
            os.environ.get(
                "QWEN4_CHECKPOINT_DIR",
                str(Path(__file__).resolve().parents[2] / "checkpoint"),
            )
        )
        enc_path = ckpt_dir / "encoding_qwen4.py"
        if not enc_path.is_file():
            pytest.skip("official checkpoint/encoding_qwen4.py not present")
        spec = importlib.util.spec_from_file_location("encoding_qwen4", enc_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["encoding_qwen4"] = mod
        try:
            spec.loader.exec_module(mod)
        finally:
            sys.modules.pop("encoding_qwen4", None)

        class _DummyTok:
            def tokenize_segment(self, text, *, allow_special=False):
                return []

            def decode(self, ids, **kw):
                return ""

        official = mod.Qwen4ChatEncoder(_DummyTok())
        conv = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Compute 12 * 13"},
            {
                "role": "assistant",
                "reasoning_content": "  12*13 = 156  ",
                "content": "  156  ",
            },
            {"role": "user", "content": "Now add 4"},
        ]
        # Differential check for PY-02: multimodal parts, text: None, and JSON dict content.
        conv_mm = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "cat.jpg"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://example.com/a.png"},
                    },
                    {"type": "video", "video": "clip.mp4"},
                    {
                        "type": "video_url",
                        "video_url": {"url": "https://example.com/v.mp4"},
                    },
                    {"type": "audio", "audio": "clip.wav"},
                    {
                        "type": "audio_url",
                        "audio_url": {"url": "https://example.com/a.wav"},
                    },
                    {"type": "text", "text": None},
                    {"type": "text", "text": "请描述媒体内容"},
                ],
            },
            {"role": "tool", "content": {"temp": 22, "city": "北京", "ok": True}},
            {
                "role": "assistant",
                "reasoning_content": [
                    {"type": "text", "text": "分析"},
                    {"type": "meta", "k": "值"},
                ],
                "content": [{"type": "text", "text": "  结果  "}],
            },
            {"role": "user", "content": {"query": "总结", "count": 2}},
        ]
        for case_name, messages in (("text", conv), ("multimodal_json", conv_mm)):
            for effort in ("xhigh", "high", "low", "off"):
                for preserve in (True, False):
                    ref = official.render_string(
                        messages,
                        add_generation_prompt=True,
                        reasoning_effort=effort,
                        preserve_thinking=preserve,
                    )
                    got = render_qwen4_chat_prompt(
                        messages,
                        add_generation_prompt=True,
                        reasoning_effort=effort,
                        preserve_thinking=preserve,
                    )
                    assert got == ref, (
                        f"mismatch for case={case_name}, effort={effort}, preserve={preserve}"
                    )


class TestCliThinkingIntegration:
    def test_chat_and_generate_parse_reasoning_effort(self):
        p_chat = argparse.ArgumentParser()
        chat.add_args(p_chat)
        a = p_chat.parse_args(
            [
                "--config",
                "tc.json",
                "--reasoning-effort",
                "xhigh",
                "--no-preserve-thinking",
            ]
        )
        assert a.reasoning_effort == "xhigh"
        assert a.preserve_thinking is False

        p_gen = argparse.ArgumentParser()
        generate.add_args(p_gen)
        g = p_gen.parse_args(
            ["--config", "tc.json", "--prompt", "hi", "--reasoning-effort", "low"]
        )
        assert g.reasoning_effort == "low"

    def test_chat_build_prompt_qwen4_and_conflict_exit_2(self, monkeypatch, capsys):
        p = chat.build_prompt(
            [{"role": "user", "content": "hi"}],
            reasoning_effort="low",
            system_prompt="sys",
        )
        assert p == (
            "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n"
            "<|im_start|>system\nsys<|im_end|>\n"
            "<|im_start|>user\nhi<|im_end|>\n"
            "<|im_start|>assistant\n<think>"
        )
        assert cann_local_lm.normalize_thinking_controls(True, "xhigh") == "xhigh"

        cfg = {
            "tokenizer_type": "Qwen",
            "tokenizer_path": "t.json",
            "prefill_omc_path": "p.omc",
            "decode_omc_path": "",
            "meta_json_path": "m.json",
            "prefill_weight": "w",
            "decode_weight": "w",
            "sentences": [
                {
                    "prompt": "hi",
                    "max_tokens": 16,
                    "stop_strings": [],
                    "temperature": 0.0,
                    "top_k": 0,
                    "top_p": 1.0,
                    "seed": 0,
                    "repetition_penalty": 1.0,
                }
            ],
        }
        monkeypatch.setattr("cann_local_lm.chat.load_config", lambda c: cfg)
        monkeypatch.setattr("cann_local_lm.generate.load_config", lambda c: cfg)
        bad_chat = argparse.Namespace(
            config="x",
            max_tokens=None,
            stop_strings=None,
            lib=None,
            show_paths=False,
            chat_template="qwen4",
            reasoning_effort="high",
            enable_thinking=False,
            preserve_thinking=True,
            system=None,
        )
        assert chat.run(bad_chat) == 2
        assert "conflict thinking settings" in capsys.readouterr().err

        bad_gen = argparse.Namespace(
            config="x",
            prompt="hi",
            max_tokens=None,
            stop_strings=None,
            lib=None,
            show_paths=False,
            chat_template="qwen4",
            reasoning_effort="off",
            enable_thinking=True,
            system=None,
        )
        assert generate.run(bad_gen) == 2
        assert "conflict thinking settings" in capsys.readouterr().err


class TestKvPreservingEffortAndTools:
    def test_base_reasoning_effort_never_poisons_pos0_with_off(self):
        t1 = render_qwen4_chat_prompt(
            [{"role": "user", "content": "2+3?"}],
            reasoning_effort="off",
            base_reasoning_effort="off",
        )
        assert t1 == (
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
            "<|im_start|>user\n2+3?<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>"
        )
        t2 = render_qwen4_chat_prompt(
            [
                {"role": "user", "content": "2+3?"},
                {"role": "assistant", "content": "5"},
                {"role": "user", "content": "Solve CRT"},
            ],
            reasoning_effort="high",
            base_reasoning_effort="high",
        )
        assert t2.startswith(t1 + "5<|im_end|>\n")
        assert t2.endswith("<|im_start|>assistant\n<think>")

        t3 = render_qwen4_chat_prompt(
            [
                {"role": "user", "content": "2+3?"},
                {"role": "assistant", "content": "5"},
                {"role": "user", "content": "Prove n^2+1 != 0 mod 3"},
            ],
            reasoning_effort="xhigh",
            base_reasoning_effort="high",
        )
        assert t3.startswith(t1 + "5<|im_end|>\n")
        assert t3.endswith(
            "<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n"
            "<|im_start|>assistant\n<think>"
        )

    def test_tools_tool_choice_and_tool_call_parsing(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "calc",
                    "description": "Compute",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "expr": {"type": "string"},
                            "precision": {"type": "integer"},
                            "strict": {"type": "boolean"},
                        },
                    },
                },
            }
        ]
        prompt = render_qwen4_chat_prompt(
            [
                {"role": "user", "content": "1+2"},
                {
                    "role": "assistant",
                    "reasoning_content": "call calc",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "calc",
                                "arguments": '{"expr":"1+2","precision":2}',
                            }
                        }
                    ],
                },
                {"role": "tool", "content": '{"result":3}'},
            ],
            reasoning_effort="low",
            tools=tools,
            tool_choice="required",
        )
        assert "<tools>\n" in prompt
        assert "You MUST call at least one of the provided functions." in prompt
        assert (
            "<tool_call>\n<function=calc>\n<parameter=expr>\n1+2\n</parameter>\n"
            in prompt
        )
        assert '<|im_start|>tool\n{"result":3}\n<|im_end|>\n' in prompt

        prompt_none = render_qwen4_chat_prompt(
            [{"role": "user", "content": "hi"}],
            tools=tools,
            tool_choice="none",
        )
        assert "<tools>" not in prompt_none

        pmap = cann_local_lm.extract_tool_param_types(tools)
        raw_vis = (
            "Checking now.\n"
            "<tool_call>\n<function=calc>\n"
            "<parameter=expr>\n(100 - 84.5)\n</parameter>\n"
            "<parameter=precision>\n2\n</parameter>\n"
            "<parameter=strict>\ntrue\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        clean, calls = cann_local_lm.parse_qwen4_tool_calls(
            raw_vis, id_prefix="call_t", tool_param_types=pmap
        )
        assert clean == "Checking now."
        assert len(calls) == 1
        assert calls[0]["id"] == "call_t_0"
        assert calls[0]["function"]["name"] == "calc"
        assert (
            calls[0]["function"]["arguments"]
            == '{"expr":"(100 - 84.5)","precision":2,"strict":true}'
        )

        clean2, calls2 = cann_local_lm.parse_qwen4_tool_calls(
            '<tool_call>\n{"name":"read_skill","arguments":{"skill_name":"triage"}}\n</tool_call>'
        )
        assert clean2 == ""
        assert len(calls2) == 1
        assert calls2[0]["function"]["name"] == "read_skill"
        assert calls2[0]["function"]["arguments"] == '{"skill_name":"triage"}'
