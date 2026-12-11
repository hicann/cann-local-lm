#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Audio CoVoST2 evaluation (Gemma4, en->de & X->en): prepare / eager / score / run."""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch


sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as common


SR = 16000
WINDOW = 750
AUDIO_TOKEN_ID = 258881
SIGMA_K_MAX = 280  # compiled K_a capacity (AUDIO_KA_MAX)


def to_16k_mono(data: np.ndarray, sr: int) -> np.ndarray:
    if data.size == 0:
        return data.astype(np.float32)
    if data.ndim > 1:
        data = data.mean(axis=1)
    data = data.astype(np.float32)
    if sr == SR:
        return data
    if sr % SR == 0:
        f = sr // SR
        n = (len(data) // f) * f
        return data[:n].reshape(-1, f).mean(axis=1).astype(np.float32)
    idx = np.arange(0, len(data), sr / SR)
    return np.interp(idx, np.arange(len(data)), data).astype(np.float32)


def run_prepare(args: argparse.Namespace) -> None:
    import pyarrow.parquet as pq
    import soundfile as sf
    from transformers import AutoProcessor

    model_path = common.require_env("MODEL_PATH", args.model_path)
    proc = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    if args.split == "ende":
        parquet = common.require_env("COVOST_PARQUET", args.data)
        table = pq.read_table(parquet)
        limit = args.limit if args.limit > 0 else 300
        for i in range(min(limit, table.num_rows)):
            rows.append(("en_de", i, table.slice(i, 1).to_pylist()[0]))
        prompt_text = "Translate this audio into German."
    else:
        xen_dir = Path(common.require_env("COVOST_XEN_DIR", args.data))
        limit = args.limit if args.limit > 0 else 200
        flat = sorted(xen_dir.glob("*_en.parquet"))
        if flat:
            sources = [(pf.stem, pf) for pf in flat]
        else:
            nested = sorted(xen_dir.glob("*_en/test-*.parquet")) or sorted(
                xen_dir.glob("*_en/*.parquet")
            )
            sources = [(pf.parent.name, pf) for pf in nested]
        if not sources:
            raise SystemExit(
                f"no *_en.parquet or *_en/*.parquet files found under {xen_dir}"
            )
        taken: dict[str, int] = defaultdict(int)
        for direction, pf in sources:
            rem = limit - taken[direction]
            if rem <= 0:
                continue
            table = pq.read_table(pf)
            n_take = min(rem, table.num_rows)
            for i in range(n_take):
                rows.append(
                    (
                        direction,
                        taken[direction] + i,
                        table.slice(i, 1).to_pylist()[0],
                    )
                )
            taken[direction] += n_take
        prompt_text = "Translate this audio into English."

    manifest, metas, skipped = [], [], []
    n_multi = 0
    for gi, (direction, _, row) in enumerate(rows):
        data, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        wav = to_16k_mono(data, sr)
        dur = len(wav) / SR
        if dur < 0.4 or dur > 60.0:
            skipped.append({"id": gi, "reason": f"duration {dur:.1f}s"})
            continue
        text = proc.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "audio"},
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        out0 = proc(text=[text], audio=[wav], sampling_rate=SR, return_tensors="pt")
        t_real = int(out0["input_features"].shape[1])
        n_win = math.ceil(t_real / WINDOW)
        # Waveform-level silence padding keeps frame mask all-True to match compiled constant mask.
        pad_len = n_win * WINDOW * 160 + 160 - len(wav)
        wav_p = np.concatenate([wav, np.zeros(max(pad_len, 0), dtype=np.float32)])
        out = proc(text=[text], audio=[wav_p], sampling_rate=SR, return_tensors="pt")
        feats = out["input_features"][0].numpy()
        fmask = out["input_features_mask"][0].numpy()
        if feats.shape[0] < n_win * WINDOW:
            skipped.append(
                {"id": gi, "reason": f"frames {feats.shape[0]} < {n_win * WINDOW}"}
            )
            continue
        ids = out["input_ids"][0]
        pads = (ids == AUDIO_TOKEN_ID).nonzero().flatten()
        if pads.numel() == 0 or feats.shape[0] != fmask.shape[0]:
            skipped.append({"id": gi, "reason": "no audio pads"})
            continue
        start = int(pads[0])
        before, after = ids[:start], ids[start + int(pads.numel()) :]
        ks = [
            (min(t_real, (w + 1) * WINDOW) - w * WINDOW + 3) // 4 for w in range(n_win)
        ]
        sigma_k = sum(ks)
        s_total = int(before.numel()) + sigma_k + int(after.numel())
        if sigma_k > SIGMA_K_MAX or s_total > args.max_seq_len:
            skipped.append(
                {"id": gi, "reason": f"capacity sigma_k={sigma_k} s_total={s_total}"}
            )
            continue
        wdir = args.out / "cases" / f"{gi:05d}"
        wdir.mkdir(parents=True, exist_ok=True)
        for w, k_w in enumerate(ks):
            s0, s1 = w * WINDOW, (w + 1) * WINDOW
            common.dump_raw(wdir / f"w{w}_features.bin", feats[s0:s1].astype("<f4"))
            common.dump_raw(wdir / f"w{w}_mask.bin", fmask[s0:s1].astype(np.bool_))
            common.dump_raw(wdir / f"w{w}_slots.bin", np.arange(k_w, dtype="<i8"))
        common.dump_i64(wdir / "before.bin", before.unsqueeze(0))
        common.dump_i64(wdir / "after.bin", after.unsqueeze(0))
        manifest.append(
            f"{gi} {wdir} {n_win} {wdir}/before.bin {wdir}/after.bin {s_total}"
        )
        metas.append(
            json.dumps(
                {
                    "id": gi,
                    "direction": direction,
                    "sentence": row.get("sentence", ""),
                    "translation": row["translation"],
                    "duration": round(dur, 2),
                    "n_win": n_win,
                    "sigma_k": sigma_k,
                    "s_total": s_total,
                },
                ensure_ascii=False,
            )
        )
        n_multi += int(n_win > 1)
    (args.out / "manifest.txt").write_text("\n".join(manifest) + "\n")
    (args.out / "meta.jsonl").write_text("\n".join(metas) + "\n")
    (args.out / "skipped.json").write_text(json.dumps(skipped, indent=2) + "\n")
    print(
        f"[covost-{args.split}] done: {len(manifest)} clips "
        f"({n_multi} multi-window), skipped {len(skipped)}"
    )


def run_eager(args: argparse.Namespace, out_stream=None) -> None:
    common.ensure_repo_paths()
    import torch_npu  # noqa: F401

    from examples.auto import AutoModelForCausalLM
    from examples.gemma4.export import adapter
    from examples.gemma4.export.audio import (
        apply_audio_export_surgery,
        AudioEncodeWrapper,
        build_audio_mask,
        load_audio_parts,
    )
    from examples.gemma4.export.mm import (
        copy_cache_states,
        Gemma4ScatterPrefillWrapper,
    )

    out = out_stream or sys.stdout
    model_path = common.require_env("MODEL_PATH", args.model_path)
    device = torch.device(args.device)
    torch.npu.set_device(device)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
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
    tower, embedder, _ = load_audio_parts(model_path, dtype)
    audio_mask_const = build_audio_mask(
        tower, torch.ones((1, WINDOW), dtype=torch.bool), torch.device("cpu"), dtype
    )
    apply_audio_export_surgery(tower)
    audio_wrapper = (
        AudioEncodeWrapper(tower, embedder, audio_mask_const).eval().to(device)
    )

    for line in args.manifest.read_text().splitlines():
        if not line.strip():
            continue
        case_id, wdir, n_w_s, bp, app, s_total_s = line.split()
        n_w, s_total = int(n_w_s), int(s_total_s)
        before = common.load_i64(bp).reshape(1, -1)
        after = common.load_i64(app).reshape(1, -1)
        with torch.no_grad():
            feats = [
                audio_wrapper(
                    common.load_f32(f"{wdir}/w{w}_features.bin")
                    .reshape(1, WINDOW, 128)
                    .to(device),
                    common.load_bool(f"{wdir}/w{w}_mask.bin")
                    .reshape(1, WINDOW)
                    .to(device),
                    common.load_i64(f"{wdir}/w{w}_slots.bin").to(device),
                )
                for w in range(n_w)
            ]
            embeds = torch.cat(feats, dim=0) if len(feats) > 1 else feats[0]
            k_a, s1 = int(embeds.shape[0]), int(before.shape[1])
            full_ids = torch.cat(
                [before, torch.zeros((1, k_a), dtype=torch.long), after], dim=1
            ).to(device)
            pos = torch.arange(s1, s1 + k_a, dtype=torch.long, device=device)
            positions = torch.arange(
                s_total, dtype=torch.long, device=device
            ).unsqueeze(0)
            sliding = adapter.build_mask(
                s_total, args.max_seq_len, window, device=device, dtype=dtype
            )
            full = adapter.build_mask(
                s_total, args.max_seq_len, None, device=device, dtype=dtype
            )
            prefill = Gemma4ScatterPrefillWrapper(
                model,
                adapter.create_cache(
                    model.config,
                    max_seq_len=args.max_seq_len,
                    device=device,
                    dtype=dtype,
                ),
            ).eval()
            logits = prefill(full_ids, pos, embeds, positions, sliding, full)
            decode = adapter.ExportWrapper(
                model,
                adapter.create_cache(
                    model.config,
                    max_seq_len=args.max_seq_len,
                    device=device,
                    dtype=dtype,
                ),
            ).eval()
            copy_cache_states(prefill.cache, decode.cache)

            def _step(tok: int, step: int) -> torch.Tensor:
                return decode(
                    torch.tensor([[tok]], dtype=torch.long, device=device),
                    torch.tensor([s_total + step], dtype=torch.long, device=device),
                )

            tokens, stopped = common.greedy_decode_loop(
                logits,
                args.max_steps,
                common.GEMMA_EOS,
                _step,
                s_total=s_total,
                max_seq_len=args.max_seq_len,
            )
        print(common.format_batch_line(case_id, stopped, tokens), file=out, flush=True)
    print("MM_EAGER_AUDIO_DONE", file=out, flush=True)


def _tokenize_13a(text: str) -> list[str]:
    text = text.replace("\n", " ").strip()
    text = re.sub(r"([\{-\~\[-\`\!-\&\(-\+\,-\.\:-\@\/])", r" \1 ", text)
    return [t for t in text.split() if t]


def _corpus_bleu_13a(hyps: list[str], refs: list[str]) -> float:
    total, clipped = [0, 0, 0, 0], [0, 0, 0, 0]
    hyp_len = ref_len = 0
    for h, r in zip(hyps, refs):
        ht, rt = _tokenize_13a(h), _tokenize_13a(r)
        hyp_len += len(ht)
        ref_len += len(rt)
        for n in range(1, 5):
            hg = Counter(tuple(ht[i : i + n]) for i in range(len(ht) - n + 1))
            rg = Counter(tuple(rt[i : i + n]) for i in range(len(rt) - n + 1))
            total[n - 1] += sum(hg.values())
            clipped[n - 1] += sum(min(c, rg[g]) for g, c in hg.items())
    if min(total) == 0 or hyp_len == 0 or min(clipped) == 0:
        return 0.0
    prec = [c / t for c, t in zip(clipped, total)]
    bp = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / max(hyp_len, 1))
    return 100.0 * bp * math.exp(sum(math.log(p) for p in prec) / 4)


def _sacrebleu(hyps: list[str], refs: list[str]) -> float:
    import sacrebleu

    return float(sacrebleu.corpus_bleu(hyps, [refs]).score)


def run_score(
    tokens_path: Path,
    meta_path: Path,
    model_path: str,
    *,
    use_sacrebleu: bool = False,
    compare_path: Path | None = None,
    out_stream=None,
) -> None:
    from transformers import AutoTokenizer

    out = out_stream or sys.stdout
    bleu_fn = _sacrebleu if use_sacrebleu else _corpus_bleu_13a
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    metas = {
        m["id"]: m
        for line in meta_path.read_text().splitlines()
        if line.strip()
        for m in (json.loads(line),)
    }
    got = common.parse_batch_tokens(tokens_path)
    by_dir: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    for mid in sorted(set(metas) & set(got)):
        hyp = tok.decode(got[mid], skip_special_tokens=True)
        by_dir[metas[mid].get("direction", "all")].append(
            (mid, hyp, metas[mid]["translation"])
        )
    per_dir = {
        d: bleu_fn([h for _, h, _ in items], [r for _, _, r in items])
        for d, items in sorted(by_dir.items())
    }
    macro = sum(per_dir.values()) / max(len(per_dir), 1)
    all_hyps = [h for items in by_dir.values() for _, h, _ in items]
    all_refs = [r for items in by_dir.values() for _, _, r in items]
    overall = bleu_fn(all_hyps, all_refs)
    tag = "sacrebleu" if use_sacrebleu else "builtin-13a"
    print(
        f"=== CoVoST [{tag}] macro BLEU: {macro:.2f} over {len(per_dir)} directions (n={len(all_hyps)}) ===",
        file=out,
    )
    for d, v in sorted(per_dir.items()):
        print(f"  {d:10s} {v:6.2f}  (n={len(by_dir[d])})", file=out)
    print(f"  [corpus-all] {overall:.2f}", file=out)
    if by_dir:
        for mid, h, r in by_dir[sorted(by_dir)[0]][:3]:
            print(f"  sample id={mid} ref={r!r} hyp={h!r}", file=out)
    if compare_path is not None:
        other = common.parse_batch_tokens(compare_path)
        t_by_dir: dict[str, list[tuple[str, str]]] = defaultdict(list)
        o_by_dir: dict[str, list[tuple[str, str]]] = defaultdict(list)
        agree = both = 0
        for mid in sorted(set(metas) & set(got) & set(other)):
            hyp = tok.decode(got[mid], skip_special_tokens=True)
            ohyp = tok.decode(other[mid], skip_special_tokens=True)
            dname = metas[mid].get("direction", "all")
            t_by_dir[dname].append((hyp, metas[mid]["translation"]))
            o_by_dir[dname].append((ohyp, metas[mid]["translation"]))
            agree += int(hyp == ohyp)
            both += 1
        t_per_dir = {
            d: bleu_fn([h for h, _ in items], [r for _, r in items])
            for d, items in t_by_dir.items()
        }
        o_per_dir = {
            d: bleu_fn([h for h, _ in items], [r for _, r in items])
            for d, items in o_by_dir.items()
        }
        t_macro = sum(t_per_dir.values()) / max(len(t_per_dir), 1)
        o_macro = sum(o_per_dir.values()) / max(len(o_per_dir), 1)
        print(
            f"=== compare vs {compare_path.name}: macro {t_macro:.2f} vs {o_macro:.2f} "
            f"delta {t_macro - o_macro:+.2f} pts ===",
            file=out,
        )
        diffs = {
            d: round(t_per_dir[d] - o_per_dir.get(d, 0.0), 2)
            for d in t_per_dir
            if abs(t_per_dir[d] - o_per_dir.get(d, 0.0)) >= 1.0
        }
        if diffs:
            print(f"=== per-direction |delta|>=1.0: {diffs} ===", file=out)
        print(
            f"=== per-clip exact agreement: {agree}/{both} "
            f"= {100.0 * agree / max(both, 1):.1f}% ===",
            file=out,
        )


def run_all(args: argparse.Namespace) -> None:
    model_path = common.require_env(
        "MODEL_PATH", args.model_path or os.environ.get("MODEL")
    )
    pte_dir = Path(
        common.require_env("PTE_DIR", str(args.pte_dir) if args.pte_dir else None)
    )
    bins_dir = Path(
        common.require_env("BINS_DIR", str(args.bins_dir) if args.bins_dir else None)
    )
    work_dir = Path(
        common.require_env("WORK_DIR", str(args.work_dir) if args.work_dir else None)
    )
    work_dir.mkdir(parents=True, exist_ok=True)
    mani, meta = bins_dir / "manifest.txt", bins_dir / "meta.jsonl"

    eager_file, pte_file = work_dir / "eager.txt", work_dir / "pte.txt"
    eager_args = argparse.Namespace(
        manifest=mani,
        model_path=model_path,
        max_steps=args.max_steps,
        max_seq_len=args.max_seq_len,
        device=args.device,
        dtype="bf16",
    )
    with eager_file.open("w", encoding="utf-8") as fh:
        run_eager(eager_args, out_stream=fh)

    rc = common.run_runner_batch(
        args.runner,
        "gemma4batch",
        pte_dir,
        mani,
        pte_file,
        device_id=common.parse_device_id(args.device),
        namespace=args.namespace,
        max_steps=args.max_steps,
        eos="1,106,50",
        gemma_window=512,
    )
    if rc != 0:
        raise SystemExit(f"runner gemma4batch failed rc={rc} (see {pte_file})")

    with (work_dir / "score_eager.txt").open("w", encoding="utf-8") as fh:
        run_score(
            eager_file, meta, model_path, use_sacrebleu=args.sacrebleu, out_stream=fh
        )
    with (work_dir / "score_pte.txt").open("w", encoding="utf-8") as fh:
        run_score(
            pte_file,
            meta,
            model_path,
            use_sacrebleu=args.sacrebleu,
            compare_path=eager_file,
            out_stream=fh,
        )
    print((work_dir / "score_pte.txt").read_text(), end="")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser(
        "prepare", help="CoVoST2 parquet(s) -> windowed audio bins + manifest"
    )
    p.add_argument("--split", choices=("ende", "xen"), default="xen")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model-path", default="")
    p.add_argument(
        "--data", default="", help="override COVOST_PARQUET / COVOST_XEN_DIR"
    )
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="per-direction clip cap (default 300 ende / 200 xen)",
    )
    p.add_argument("--max-seq-len", type=int, default=2048)

    e = sub.add_parser("eager", help="NPU eager audio reference")
    e.add_argument("--manifest", type=Path, required=True)
    e.add_argument("--model-path", default="")
    e.add_argument("--max-steps", type=int, default=48)
    e.add_argument("--max-seq-len", type=int, default=2048)
    e.add_argument("--device", default="npu:0")
    e.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")

    s = sub.add_parser("score", help="BLEU scoring (builtin 13a or --sacrebleu)")
    s.add_argument("--tokens", type=Path, required=True)
    s.add_argument("--meta", type=Path, required=True)
    s.add_argument("--model-path", default="")
    s.add_argument("--compare", type=Path, default=None)
    s.add_argument(
        "--sacrebleu",
        action="store_true",
        default=os.environ.get("SACREBLEU", "0") == "1",
    )
    s.add_argument("--no-sacrebleu", action="store_false", dest="sacrebleu")

    r = sub.add_parser(
        "run", help="One-shot eager -> PTE gemma4batch -> BLEU --compare"
    )
    r.add_argument("--model-path", default="")
    r.add_argument("--pte-dir", type=Path, default=None)
    r.add_argument("--bins-dir", type=Path, default=None)
    r.add_argument("--work-dir", type=Path, default=None)
    r.add_argument("--runner", type=Path, default=common.default_runner())
    r.add_argument(
        "--max-steps", type=int, default=int(os.environ.get("MAX_STEPS", "48"))
    )
    r.add_argument("--max-seq-len", type=int, default=2048)
    r.add_argument("--device", default="npu:0")
    r.add_argument("--namespace", default=os.environ.get("NS", "covost-eval"))
    r.add_argument(
        "--sacrebleu",
        action="store_true",
        default=os.environ.get("SACREBLEU", "0") == "1",
    )
    r.add_argument("--no-sacrebleu", action="store_false", dest="sacrebleu")

    args = ap.parse_args()
    if args.cmd == "prepare":
        run_prepare(args)
    elif args.cmd == "eager":
        run_eager(args)
    elif args.cmd == "score":
        run_score(
            args.tokens,
            args.meta,
            common.require_env("MODEL_PATH", args.model_path),
            use_sacrebleu=args.sacrebleu,
            compare_path=args.compare,
        )
    else:
        run_all(args)


if __name__ == "__main__":
    main()
