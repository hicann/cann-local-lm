# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Shared utilities for multimodal benchmark scripts (OCRBench/CoVoST/MMMU/MVBench)."""

from __future__ import annotations

import ast
import json
import os
import random
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[3]  # executorch_npu/
LETTERS = "ABCDEFGHIJ"
QWEN_EOS = {248044}
GEMMA_EOS = {1, 106, 50}


def ensure_repo_paths() -> None:
    for p in (str(REPO_ROOT), str(REPO_ROOT / "python")):
        if p not in sys.path:
            sys.path.insert(0, p)


def require_env(name: str, override: str | None = None) -> str:
    val = override if override else os.environ.get(name, "")
    if not val:
        raise SystemExit(f"set --{name.lower().replace('_', '-')} or {name} env var")
    return val


def default_runner() -> Path:
    return Path(
        os.environ.get(
            "RUNNER", str(REPO_ROOT / "build/release/executorch_npu_mm_session")
        )
    )


def dump_bf16(path: Path, t: torch.Tensor) -> None:
    path.write_bytes(t.detach().cpu().contiguous().view(torch.uint16).numpy().tobytes())


def dump_f32(path: Path, t: torch.Tensor) -> None:
    path.write_bytes(t.detach().cpu().contiguous().numpy().astype("<f4").tobytes())


def dump_i64(path: Path, t: torch.Tensor) -> None:
    path.write_bytes(t.detach().cpu().contiguous().numpy().astype("<i8").tobytes())


def dump_raw(path: Path, data: torch.Tensor | np.ndarray) -> None:
    if isinstance(data, torch.Tensor):
        path.write_bytes(data.detach().cpu().contiguous().numpy().tobytes())
    else:
        path.write_bytes(np.ascontiguousarray(data).tobytes())


def load_bf16(path: str | Path) -> torch.Tensor:
    u = np.fromfile(path, dtype="<u2").astype(np.uint32)
    return torch.from_numpy(((u << 16).view(np.float32)).copy()).to(torch.bfloat16)


def load_f32(path: str | Path) -> torch.Tensor:
    return torch.from_numpy(np.fromfile(path, dtype="<f4").copy())


def load_i64(path: str | Path) -> torch.Tensor:
    return torch.from_numpy(np.fromfile(path, dtype="<i8").copy())


def load_i32(path: str | Path) -> torch.Tensor:
    return torch.from_numpy(np.fromfile(path, dtype="<i4").copy())


def load_bool(path: str | Path) -> torch.Tensor:
    return torch.from_numpy(np.fromfile(path, dtype=np.bool_).copy())


def parse_batch_tokens(path: Path) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for line in path.read_text().splitlines():
        m = re.match(r"MM_BATCH_TOKENS id=(\d+) stopped=(\w+) tokens=(.*)", line)
        if m:
            toks = [int(x) for x in m.group(3).split(",") if x.strip()]
            out[int(m.group(1))] = toks
    return out


def format_batch_line(case_id: str | int, stopped: str, tokens: list[int]) -> str:
    return (
        f"MM_BATCH_TOKENS id={case_id} stopped={stopped} "
        f"tokens={','.join(str(t) for t in tokens)}"
    )


def parse_device_id(device: str) -> int:
    """Extract numeric NPU device id from strings like ``npu:1`` (default 0)."""
    if ":" in device:
        suffix = device.rsplit(":", 1)[-1]
        if suffix.isdigit():
            return int(suffix)
    return 0


def greedy_decode_loop(
    first_logits: torch.Tensor,
    max_steps: int,
    eos_ids: set[int],
    step_fn: Callable[[int, int], torch.Tensor],
    *,
    s_total: int = 0,
    max_seq_len: int = 0,
) -> tuple[list[int], str]:
    tokens: list[int] = []
    token = int(first_logits.float().argmax(-1).item())
    if token in eos_ids:
        return tokens, "eos"
    tokens.append(token)
    decode_budget = max(0, max_steps - 1)
    if max_seq_len > 0 and s_total > 0:
        decode_budget = min(decode_budget, max(0, max_seq_len - s_total))
    for step in range(decode_budget):
        logits = step_fn(tokens[-1], step)
        token = int(logits.float().argmax(-1).item())
        if token in eos_ids:
            return tokens, "eos"
        tokens.append(token)
    return tokens, "max"


def run_runner_batch(
    runner: Path,
    mode: str,
    pte_dir: Path,
    manifest: Path,
    out_file: Path,
    *,
    device_id: int = 0,
    namespace: str = "mm-eval",
    max_steps: int = 32,
    eos: str = "248044",
    gemma_window: int | None = None,
) -> int:
    if not runner.exists():
        raise SystemExit(
            f"runner binary not found: {runner} "
            "(build executorch_npu_mm_session with -DEXECUTORCH_NPU_BUILD_RUNNER=ON; requires PR #143)"
        )
    cmd = [
        str(runner),
        mode,
        str(pte_dir / "model.pte"),
        str(pte_dir / "ascend.weights.package.ge_aot.ptd"),
        str(manifest),
        str(device_id),
        namespace,
        str(max_steps),
        eos,
    ]
    if gemma_window is not None:
        cmd.append(str(gemma_window))
    with out_file.open("w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
    return proc.returncode


def run_qwen_multi_eager(
    manifest: Path,
    model_path: str,
    max_steps: int = 64,
    max_seq_len: int = 5120,
    eos_id: int = 248044,
    device_str: str = "npu:0",
    n_max: int = 8,
    out_stream=None,
) -> None:
    """Eager reference for Qwen3.5 11-field packed scatter manifest (MMMU/MVBench)."""
    ensure_repo_paths()
    import torch_npu  # noqa: F401

    from examples.auto import AutoModelForCausalLM
    from examples.qwen3_5.export import vision as ve
    from examples.qwen3_5.export.adapter import build_causal_mask, create_cache
    from examples.qwen3_5.export.mm import (
        copy_cache_states,
        MmDecodeWrapper,
        ScatterMmPrefillWrapper,
    )
    from examples.qwen3_5.export.mm_multi_pt2 import build_seg_mask
    from examples.qwen3_5.export.vision import SegmentedVisionWrapper

    out = out_stream or sys.stdout
    device = torch.device(device_str)
    torch.npu.set_device(device)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            local_files_only=True,
            low_cpu_mem_usage=True,
            strict=True,
            attn_implementation="eager",
        )
        .to(device)
        .eval()
    )
    model.requires_grad_(False)
    visual = ve.load_vision_model(model_path, surgery=False).to(torch.bfloat16)
    ve.apply_vision_multiimg_surgery(visual)
    vision_wrapper = SegmentedVisionWrapper(visual, grid_rows=n_max).eval().to(device)
    eos_ids = {eos_id}

    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        case_id, vp, iip, iwp, pidp, cup, fip, pop, posp, s_total_s, delta_s = (
            line.split()
        )
        s_total, delta = int(s_total_s), int(delta_s)
        pv = load_bf16(vp).to(device)
        p = pv.numel() // 1536
        ii = load_i64(iip).reshape(p, 4).to(device)
        iw = load_f32(iwp).reshape(p, 4).to(device)
        pid = load_i64(pidp).reshape(p, 2).to(device)
        cu = load_i32(cup).to(device)
        full_ids = load_i64(fip).to(device).reshape(1, -1)
        pos = load_i64(pop).to(device)
        positions = load_i64(posp).to(device).reshape(3, 1, -1)
        seg_mask = build_seg_mask(cu.cpu(), p, torch.bfloat16).to(device)
        with torch.no_grad():
            feats = vision_wrapper(pv, ii, iw, pid, cu, seg_mask)
            # Fresh cache per case to prevent GDN recurrent state leakage.
            prefill_wrapper = ScatterMmPrefillWrapper(
                model,
                create_cache(
                    model.config,
                    max_seq_len=max_seq_len,
                    device=device,
                    dtype=torch.bfloat16,
                ),
            ).eval()
            full_mask = build_causal_mask(
                s_total, max_seq_len, device=device, dtype=torch.bfloat16
            )
            logits = prefill_wrapper(full_ids, pos, feats, positions, full_mask)
            decode_wrapper = MmDecodeWrapper(
                model,
                create_cache(
                    model.config,
                    max_seq_len=max_seq_len,
                    device=device,
                    dtype=torch.bfloat16,
                    decode=True,
                ),
            ).eval()
            copy_cache_states(prefill_wrapper.cache, decode_wrapper.cache)

            def _step(tok: int, step: int) -> torch.Tensor:
                return decode_wrapper(
                    torch.tensor([[tok]], dtype=torch.long, device=device),
                    torch.tensor([s_total + step], dtype=torch.long, device=device),
                    torch.full(
                        (3, 1, 1),
                        s_total + step + delta,
                        dtype=torch.long,
                        device=device,
                    ),
                )

            tokens, stopped = greedy_decode_loop(
                logits,
                max_steps,
                eos_ids,
                _step,
                s_total=s_total,
                max_seq_len=max_seq_len,
            )
        print(format_batch_line(case_id, stopped, tokens), file=out, flush=True)
    print("MM_EAGER_MULTI_DONE", file=out, flush=True)


def run_gemma_multi_eager(
    manifest: Path,
    model_path: str,
    max_steps: int = 64,
    max_seq_len: int = 4096,
    device_str: str = "npu:0",
    out_stream=None,
) -> None:
    """Eager reference for Gemma4 7-field multi-image/video manifest (MMMU/MVBench)."""
    ensure_repo_paths()
    import torch_npu  # noqa: F401

    from examples.auto import AutoModelForCausalLM
    from examples.gemma4.export import adapter, vision as ve
    from examples.gemma4.export.mm import (
        copy_cache_states,
        Gemma4ScatterPrefillWrapper,
    )

    out = out_stream or sys.stdout
    device = torch.device(device_str)
    torch.npu.set_device(device)
    dtype = torch.bfloat16
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=dtype,
            local_files_only=True,
            low_cpu_mem_usage=True,
            strict=True,
            attn_implementation="eager",
        )
        .to(device)
        .eval()
    )
    model.requires_grad_(False)
    text_config = model.config.get_text_config(decoder=True)
    window = (
        getattr(text_config, "sliding_window", None)
        if "sliding_attention" in sorted(set(text_config.layer_types))
        else None
    )
    tower, embedder, _ = ve.load_vision_parts(model_path, dtype=dtype)
    vision_wrapper = (
        ve.Gemma4DynamicVisionEncodeWrapper(tower, embedder).eval().to(device)
    )

    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        case_id, imgdir, n_imgs_s, fip, pop, posp, s_total_s = line.split()
        n_imgs, s_total = int(n_imgs_s), int(s_total_s)
        full_ids = load_i64(fip).reshape(1, -1).to(device)
        pos = load_i64(pop).to(device)
        positions = load_i64(posp).reshape(1, -1).to(device)
        with torch.no_grad():
            feats = [
                vision_wrapper(
                    load_f32(f"{imgdir}/img{j}_pixels.bin")
                    .reshape(1, 2520, 768)
                    .to(device),
                    load_i64(f"{imgdir}/img{j}_posids.bin")
                    .reshape(1, 2520, 2)
                    .to(device),
                    load_i64(f"{imgdir}/img{j}_slots.bin").to(device),
                )
                for j in range(n_imgs)
            ]
            embeds = torch.cat(feats, dim=0) if len(feats) > 1 else feats[0]
            sliding = adapter.build_mask(
                s_total, max_seq_len, window, device=device, dtype=dtype
            )
            full = adapter.build_mask(
                s_total, max_seq_len, None, device=device, dtype=dtype
            )
            prefill_wrapper = Gemma4ScatterPrefillWrapper(
                model,
                adapter.create_cache(
                    model.config, max_seq_len=max_seq_len, device=device, dtype=dtype
                ),
            ).eval()
            logits = prefill_wrapper(full_ids, pos, embeds, positions, sliding, full)
            decode_wrapper = adapter.ExportWrapper(
                model,
                adapter.create_cache(
                    model.config, max_seq_len=max_seq_len, device=device, dtype=dtype
                ),
            ).eval()
            copy_cache_states(prefill_wrapper.cache, decode_wrapper.cache)

            def _step(tok: int, step: int) -> torch.Tensor:
                return decode_wrapper(
                    torch.tensor([[tok]], dtype=torch.long, device=device),
                    torch.tensor([s_total + step], dtype=torch.long, device=device),
                )

            tokens, stopped = greedy_decode_loop(
                logits,
                max_steps,
                GEMMA_EOS,
                _step,
                s_total=s_total,
                max_seq_len=max_seq_len,
            )
        print(format_batch_line(case_id, stopped, tokens), file=out, flush=True)
    print("MM_EAGER_GEMMA_MULTI_DONE", file=out, flush=True)


def normalize_open(text: str) -> str:
    s = text.lower().strip()
    s = re.sub(r"[^a-z0-9\u4e00-\u9fff\s\.\%\$\-\/]", "", s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _reads_as_article(text: str, end: int, letter: str) -> bool:
    """Whether a matched lowercase letter is the article or the pronoun."""
    return letter in ("a", "i") and re.match(r"\s+[a-z]", text[end:]) is not None


# "answer is B", "The answer: B", "Final answer = (B)".
_ANSWER_CUE = re.compile(
    r"(?i:(?:final\s+)?answer)\s*(?:is\b|[:=])[:\s]*\**\s*\(?([A-Za-z])\)?(?![A-Za-z])"
)
_OPTION_CUE = re.compile(
    r"(?i:(?:option|choice))\s*(?i:is|:|=|be)?\s*\**\s*\(?([A-Za-z])\)?(?![A-Za-z])"
)
# A lone answer letter, optionally wrapped in brackets or markdown bold markers.
_LEADING_LETTER = re.compile(
    r"^\**\s*\(?([A-Za-z])\)?(?:[\.\,\:\)\-](?:\*|\s|$)|\**\s*$)"
)
_STANDALONE_LETTER = re.compile(r"\b([A-J])\b")


def extract_choice(text: str, options: list) -> str | None:
    n = len(options)
    valid = LETTERS[:n]
    t = text.strip()
    for pattern in (_ANSWER_CUE, _OPTION_CUE):
        for m in reversed(list(pattern.finditer(t))):
            letter = m.group(1).upper()
            if letter in valid and not _reads_as_article(t, m.end(), m.group(1)):
                return letter
    m = _LEADING_LETTER.match(t)
    if m and m.group(1).upper() in valid:
        return m.group(1).upper()
    low = t.lower()
    for i in sorted(range(n), key=lambda idx: -len(str(options[idx]))):
        o = str(options[i]).lower().strip()
        if not o:
            continue
        if o.isdigit():
            # A digit option is not part of a longer number such as "5.5" or "14".
            if re.search(rf"(?<![\w.]){re.escape(o)}(?!\.?\d)", low):
                return LETTERS[i]
        elif len(o) <= 3 or o.isalnum():
            if re.search(rf"(?<!\w){re.escape(o)}(?!\w)", low):
                return LETTERS[i]
        elif o in low:
            return LETTERS[i]
    # Without a cue, a letter that opens the output and is followed by an
    # explanation is the answer; otherwise the last standalone letter is.
    # An article or pronoun that opens the sentence is not a choice.
    found = [
        m
        for m in _STANDALONE_LETTER.finditer(t)
        if m.group(1) in valid
        and not (
            m.start() == 0
            and m.group(1) in ("A", "I")
            and re.match(r"\s+[a-z]", t[m.end() :])
        )
    ]
    if not found:
        return None
    if found[0].start() == 0 and re.match(r"\s*[a-z(]", t[found[0].end() :]):
        return found[0].group(1)
    return found[-1].group(1)


def predict_mc_one(
    meta: dict, text: str, random_fallback: bool = False
) -> tuple[str | None, bool]:
    answer = str(meta["answer"]).strip()
    if meta["question_type"] == "multiple-choice":
        opts = meta["options"]
        if isinstance(opts, str):
            opts = ast.literal_eval(opts)
        pick = extract_choice(text, opts)
        if pick is None and random_fallback:
            rng = random.Random(1000 + int(meta["id"]))
            pick = LETTERS[rng.randrange(len(opts))]
        return pick, (pick is not None and pick == answer.strip().upper())
    pred = normalize_open(text)
    return pred, (pred == normalize_open(answer))


def score_mc_one(meta: dict, text: str, random_fallback: bool = False) -> bool:
    return predict_mc_one(meta, text, random_fallback)[1]


def run_mc_score(
    tokens_path: Path,
    meta_path: Path,
    model_path: str,
    *,
    label: str = "MMMU",
    compare_path: Path | None = None,
    split: str = "",
    random_fallback: bool = False,
    out_stream=None,
) -> None:
    """Shared multiple-choice / open-QA scorer for MMMU and MVBench."""
    from transformers import AutoTokenizer

    out = out_stream or sys.stdout
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    metas = [json.loads(r) for r in meta_path.read_text().splitlines() if r.strip()]
    if split:
        metas = [m for m in metas if m.get("split") == split]
    got = parse_batch_tokens(tokens_path)

    per_subj: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    per_split: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    wrong, picks, preds = [], {}, {}
    total = correct = 0
    for m in metas:
        mid = m["id"]
        if mid not in got:
            continue
        text = tok.decode(got[mid], skip_special_tokens=True)
        pred, ok = predict_mc_one(m, text, random_fallback)
        picks[mid] = ok
        preds[mid] = pred
        total += 1
        correct += int(ok)
        per_subj[m["subject"]][1] += 1
        per_subj[m["subject"]][0] += int(ok)
        per_split[m.get("split", "all")][1] += 1
        per_split[m.get("split", "all")][0] += int(ok)
        if not ok and len(wrong) < 10:
            wrong.append(
                (mid, m["subject"], m["question_type"], m["answer"], text[:70])
            )

    print(
        f"=== {label} score: {correct}/{total} = {100.0 * correct / max(total, 1):.2f}% ===",
        file=out,
    )
    for s in sorted(per_split):
        c, n = per_split[s]
        print(f"  [{s}] {c}/{n} = {100.0 * c / max(n, 1):.1f}%", file=out)
    for s in sorted(per_subj):
        c, n = per_subj[s]
        print(f"  {s:38s} {c:3d}/{n:3d} = {100.0 * c / max(n, 1):.1f}%", file=out)
    print("--- wrong samples (first 10) ---", file=out)
    for w in wrong:
        print(
            f"  id={w[0]} [{w[1]}/{w[2]}] answer={w[3]!r} generated={w[4]!r}", file=out
        )

    if compare_path is not None:
        other = parse_batch_tokens(compare_path)
        agree = both = this_common = ocorrect = 0
        odiff_subj: dict[str, int] = defaultdict(int)
        for m in metas:
            mid = m["id"]
            if mid not in got or mid not in other:
                continue
            otext = tok.decode(other[mid], skip_special_tokens=True)
            opred, ook = predict_mc_one(m, otext, random_fallback)
            this_common += int(picks[mid])
            ocorrect += int(ook)
            both += 1
            agree += int(preds[mid] == opred and picks[mid] == ook)
            odiff_subj[m["subject"]] += int(picks[mid]) - int(ook)
        print(
            f"=== compare vs {compare_path.name}: agreement {agree}/{both} "
            f"= {100.0 * agree / max(both, 1):.1f}% ===",
            file=out,
        )
        print(
            f"=== totals (common): this {this_common}/{both} vs other {ocorrect}/{both} "
            f"delta {this_common - ocorrect:+d} "
            f"({1000.0 * (this_common - ocorrect) / max(both, 1):+.1f} permille) ===",
            file=out,
        )
        big = {k: v for k, v in odiff_subj.items() if abs(v) >= 2}
        if big:
            print(f"=== per-subject |delta|>=2: {big} ===", file=out)
