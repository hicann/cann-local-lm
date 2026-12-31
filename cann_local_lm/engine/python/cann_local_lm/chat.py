#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""cann_local_lm.chat — interactive multi-turn chat CLI (mlx_lm-style).

Mirrors `cann_local_lm.generate`: config-driven model + a REPL loop. Each turn appends
the user's input + the model's reply to a running history; build_prompt() flattens
that history into a single prompt string ending with 'Assistant: ' so the engine
continues the assistant's reply. Round cap (20) + cumulative prompt token budget
(16k, conservative estimate) guard the loop.

    cann_local_lm chat --config testcase.json
    cann_local_lm.generate chat --config testcase.json --max-tokens 128

--config provides model paths + tokenizer + sampling defaults (from
sentences[0], same contract as generate/bbit); --max-tokens overrides the
per-round generation cap. Sync generate per turn + print the reply.

Exit codes: 0 = session ended cleanly (EOF/quit/round-cap); 1 = engine/generate
failure; 2 = config/usage/no-engine-library.
"""

import argparse
import os
import sys
import threading

# Make `import cann_local_lm` resolve when run directly (python cann_local_lm/chat.py)
# or via `python -m cann_local_lm.chat` without pip install. cann_local_lm/python/ is
# the parent of this package.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cann_local_lm.config import load_config, print_resolved_paths  # noqa: E402  (package module; shared with generate, pip-installed)
import cann_local_lm  # noqa: E402  (lazy .so — get_library/Engine gate the real load)
from cann_local_lm._token_count import count_tokens  # noqa: E402  (stdlib-only budget guard)
from cann_local_lm.chat_template import (  # noqa: E402
    SUPPORTED_REASONING_EFFORTS,
    normalize_thinking_controls,
    parse_qwen4_assistant_text,
    render_qwen4_chat_prompt,
)


def add_args(p):
    """Register the chat flags on parser `p` (shared by the standalone
    `cann_local_lm.chat` command and the `cann_local_lm chat` subcommand). Mirrors
    generate.add_args minus --prompt (chat is interactive: stdin per turn)."""
    p.add_argument(
        "--config",
        required=True,
        metavar="PATH",
        help="testcase.json (model paths + tokenizer + sampling defaults)",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        metavar="N",
        help="override per-round config maxGenTokens",
    )
    p.add_argument(
        "--stop",
        action="append",
        dest="stop_strings",
        metavar="STR",
        help="stop string (repeatable; default: config stopSeq)",
    )
    p.add_argument(
        "--lib",
        metavar="PATH",
        help="explicit libcann_lm_engine.so path (else auto-discovered)",
    )
    p.add_argument(
        "--show-paths",
        action="store_true",
        help="print the config's resolved paths + on-disk existence, then exit (no .so, no Engine)",
    )
    p.add_argument(
        "--chat-template",
        choices=("plain", "qwen4"),
        default=None,
        help="prompt template: plain (default) or qwen4 (official Qwen4 ChatML + 4-tier thinking)",
    )
    p.add_argument(
        "--reasoning-effort",
        choices=SUPPORTED_REASONING_EFFORTS,
        default=None,
        help="Qwen4 thinking intensity tier (xhigh | high | low | off); implies --chat-template qwen4",
    )
    thinking_grp = p.add_mutually_exclusive_group()
    thinking_grp.add_argument(
        "--enable-thinking",
        dest="enable_thinking",
        action="store_true",
        default=None,
        help="explicitly enable Qwen4 thinking (defaults effort to high); implies --chat-template qwen4",
    )
    thinking_grp.add_argument(
        "--no-thinking",
        dest="enable_thinking",
        action="store_false",
        help="disable Qwen4 thinking (equivalent to --reasoning-effort off); implies --chat-template qwen4",
    )
    preserve_grp = p.add_mutually_exclusive_group()
    preserve_grp.add_argument(
        "--preserve-thinking",
        dest="preserve_thinking",
        action="store_true",
        default=True,
        help="keep prior assistant <think> content in multi-turn history (default)",
    )
    preserve_grp.add_argument(
        "--no-preserve-thinking",
        dest="preserve_thinking",
        action="store_false",
        help="drop assistant <think> content from turns strictly before the latest user message",
    )
    p.add_argument(
        "--system",
        default=None,
        metavar="TEXT",
        help="optional system prompt message (placed after Qwen4 reasoning-effort instruction)",
    )


# animated spinner shown while the engine generates (see _ThinkingIndicator);
# cycles thinking. -> thinking.. -> thinking... so a live generate is visibly
# distinct from a frozen hang.
_THINKING_FRAMES = ("thinking.", "thinking..", "thinking...")


class _ThinkingIndicator:
    """Animated spinner — 'thinking.' -> 'thinking..' -> 'thinking...' cycled on
    stdout (\\r + frame, flush) in a daemon thread while eng.generate() blocks.
    Gives the user live feedback that the model is working: a frozen static
    'thinking...' looks identical to a hang. stop() joins the thread and clears
    the line so the reply / error starts at column 0.

    No third-party deps — stdlib threading only."""

    def __init__(self, frames=_THINKING_FRAMES, interval=0.2):
        self._frames = frames
        self._width = max(len(f) for f in frames)
        self._interval = interval
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        out = sys.stdout
        i = 0
        while not self._stop.is_set():
            out.write("\r" + self._frames[i % len(self._frames)])
            out.flush()
            i += 1
            self._stop.wait(self._interval)  # responsive to stop()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        # overwrite the spinner with blanks, cursor back to column 0
        sys.stdout.write("\r" + " " * self._width + "\r")
        sys.stdout.flush()


def resolve_chat_template(
    chat_template=None, reasoning_effort=None, enable_thinking=None
):
    """Resolve effective chat template ('plain' or 'qwen4')."""
    if chat_template is not None:
        return chat_template
    if reasoning_effort is not None or enable_thinking is not None:
        return "qwen4"
    return "plain"


def build_prompt(
    history,
    *,
    chat_template=None,
    reasoning_effort=None,
    enable_thinking=None,
    preserve_thinking=True,
    system_prompt=None,
    base_reasoning_effort=None,
):
    """Flatten chat history into a prompt string (plain or official Qwen4)."""
    effective_template = resolve_chat_template(
        chat_template=chat_template,
        reasoning_effort=reasoning_effort,
        enable_thinking=enable_thinking,
    )
    if effective_template == "qwen4":
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(history)
        return render_qwen4_chat_prompt(
            messages,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking,
            base_reasoning_effort=base_reasoning_effort,
        )
    parts = []
    if system_prompt:
        parts.append(f"System: {system_prompt}")
    parts.extend(f"{turn['role'].capitalize()}: {turn['content']}" for turn in history)
    parts.append("Assistant: ")
    return "\n".join(parts)


# user spec: 输入轮次小于20; 总累计 prompt 不超过 16k tokens
MAX_ROUNDS = 20
MAX_PROMPT_TOKENS = 16384


def check_round_limit(rounds_completed, max_rounds=MAX_ROUNDS):
    """True if the chat loop should stop before accepting another round.

    Allows up to `max_rounds` completed rounds; the (max_rounds+1)-th is blocked.
    """
    return rounds_completed >= max_rounds


def enforce_budget(
    history, count_fn, max_tokens=MAX_PROMPT_TOKENS, prompt_fn=build_prompt
):
    """FIFO-drop oldest turns from the front until count_fn(prompt_fn(h)) <=
    max_tokens. Keeps at least 1 turn. Returns (trimmed_history, dropped_count);
    (None, 0) when even a single turn exceeds the budget (caller rejects input).

    count_fn(prompt:str)->int is injected so the budget check is testable without
    a real tokenizer (production wires it to _token_count.count_tokens).
    """
    h = list(history)
    dropped = 0
    while count_fn(prompt_fn(h)) > max_tokens and len(h) > 1:
        h.pop(0)
        dropped += 1
    if count_fn(prompt_fn(h)) > max_tokens:
        return None, 0
    return h, dropped


def run(args):
    """The chat flow: load config → (--show-paths dry-run | engine gate + REPL
    loop). Exit code."""
    # 1. config
    cfg = load_config(args.config)
    if cfg is None:
        return 2

    # 1b. --show-paths: dry-run — print resolved paths + existence, exit (no .so)
    if getattr(args, "show_paths", False):
        missing = print_resolved_paths(cfg)
        return 1 if missing else 0

    raw_template = getattr(args, "chat_template", None)
    reasoning_effort = getattr(args, "reasoning_effort", None)
    enable_thinking = getattr(args, "enable_thinking", None)
    preserve_thinking = getattr(args, "preserve_thinking", True)
    system_prompt = getattr(args, "system", None)
    effective_template = resolve_chat_template(
        chat_template=raw_template,
        reasoning_effort=reasoning_effort,
        enable_thinking=enable_thinking,
    )
    effective_effort = None
    if effective_template == "qwen4":
        try:
            effective_effort = normalize_thinking_controls(
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
            )
        except ValueError as e:
            print(f"cann_local_lm chat: {e}", file=sys.stderr)
            return 2

    def _format_prompt(hist):
        if effective_template == "plain" and system_prompt is None:
            return build_prompt(hist)
        return build_prompt(
            hist,
            chat_template=effective_template,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
            preserve_thinking=preserve_thinking,
            system_prompt=system_prompt,
        )

    # 2. engine-library gate — surface the real load failure (missing .so, or
    #    .so found but its runtime deps absent from LD_LIBRARY_PATH, or wrong arch)
    try:
        cann_local_lm.get_library(args.lib)
    except cann_local_lm.CannLmError as e:
        print(
            f"cann_local_lm chat: cannot load libcann_lm_engine.so:\n{e}",
            file=sys.stderr,
        )
        return 2

    s0 = cfg["sentences"][0]
    sp = cann_local_lm.build_sampling_params(
        temperature=s0["temperature"],
        top_k=s0["top_k"],
        top_p=s0["top_p"],
        seed=s0["seed"],
        repetition_penalty=s0["repetition_penalty"],
    )
    artifact = cann_local_lm.build_model_artifact(
        prefill_omc_path=cfg["prefill_omc_path"],
        decode_omc_path=cfg["decode_omc_path"],
        meta_json_path=cfg["meta_json_path"],
        prefill_weight=cfg["prefill_weight"],
        decode_weight=cfg["decode_weight"],
    )
    opts = cann_local_lm.build_engine_options(
        default_chunk_size=1024,
        max_concurrent_prefill=1,
        tokenizer_type=cfg["tokenizer_type"],
        tokenizer_path=cfg["tokenizer_path"],
    )
    max_tokens = args.max_tokens if args.max_tokens is not None else s0["max_tokens"]
    stop = (
        list(args.stop_strings)
        if args.stop_strings is not None
        else list(s0["stop_strings"])
    )
    tok_path = cfg["tokenizer_path"]

    # 3. Engine (one per session; init fails fast if model paths absent)
    try:
        eng = cann_local_lm.Engine(artifact=artifact, options=opts, lib_path=args.lib)
    except (cann_local_lm.CannLmError, cann_local_lm.CannLmStatusError) as e:
        print(f"cann_local_lm chat: engine init failed: {e}", file=sys.stderr)
        return 1

    # 4. REPL loop: one Context for the session; /quit / empty / EOF / Ctrl-C exit
    history = []
    rounds = 0
    try:
        ctx = eng.create_context()
        try:
            # ADR-0002: activate the session context once — every generate()
            # below belongs to it (requests target the active context)
            eng.set_context(ctx)
            while True:
                if check_round_limit(rounds, max_rounds=MAX_ROUNDS):
                    print(
                        f"cann_local_lm chat: round limit ({MAX_ROUNDS}) reached, exiting."
                    )
                    break
                try:
                    line = input("user> ")
                except (EOFError, KeyboardInterrupt):
                    break
                stripped = line.strip()
                if not stripped or stripped in ("/quit", "/exit"):
                    break
                history.append({"role": "user", "content": stripped})
                trimmed, dropped = enforce_budget(
                    history,
                    lambda p: count_tokens(p, tok_path),
                    max_tokens=MAX_PROMPT_TOKENS,
                    prompt_fn=_format_prompt,
                )
                if trimmed is None:
                    print(
                        f"cann_local_lm chat: this input alone exceeds the "
                        f"{MAX_PROMPT_TOKENS}-token budget; not sent. Try "
                        f"shorter input.",
                        file=sys.stderr,
                    )
                    history.pop()  # reject the un-sendable user turn
                    continue
                if dropped:
                    print(
                        f"cann_local_lm chat: dropped {dropped} oldest turn(s) to "
                        f"fit the {MAX_PROMPT_TOKENS}-token budget.",
                        file=sys.stderr,
                    )
                    history = trimmed
                prompt = _format_prompt(history)
                ind = _ThinkingIndicator()
                ind.start()
                try:
                    try:
                        r = eng.generate(
                            prompt,
                            sampling_params=sp,
                            max_tokens=max_tokens,
                            stop_strings=stop,
                        )
                    finally:
                        # stop the animation on EVERY generate exit — success,
                        # CannLmStatusError, an unexpected exception, or Ctrl-C —
                        # so the indicator never outlives the call that started it
                        ind.stop()  # clear spinner; reply / error starts at column 0
                except cann_local_lm.CannLmStatusError as e:
                    partial = e.result.text if (e.result is not None) else ""
                    print(
                        f"cann_local_lm chat: generate {e.status.name}: {e}",
                        file=sys.stderr,
                        flush=True,
                    )
                    if partial:
                        print(partial, flush=True)
                    history.pop()  # failed round: drop user turn, retry
                    continue
                print(f"assistant> {r.text}", flush=True)
                if effective_template == "qwen4":
                    reasoning_text, answer_text = parse_qwen4_assistant_text(
                        r.text, think_prefilled=(effective_effort != "off")
                    )
                    history.append(
                        {
                            "role": "assistant",
                            "content": answer_text,
                            "reasoning_content": reasoning_text,
                        }
                    )
                else:
                    history.append({"role": "assistant", "content": r.text})
                rounds += 1
        finally:
            eng.destroy_context(ctx.id)
    finally:
        eng.close()
    return 0


def main(argv=None):
    """Standalone `cann_local_lm.chat` command entry (also registered in pyproject).
    Also available as: cann_local_lm chat ..."""
    ap = argparse.ArgumentParser(
        prog="cann_local_lm.chat",
        description="CANN-LM interactive chat CLI (standalone). "
        "Also available as: cann_local_lm chat ...",
    )
    add_args(ap)
    args = ap.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
