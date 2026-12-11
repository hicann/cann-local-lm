#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Single-image OCRBench evaluation (Qwen3.5 & Gemma4): prepare / eager / score / run."""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch


sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as common


P_MIN, P_MAX = 784, 4898 * 4  # Qwen3.5 compiled Dim ranges (K in [196, 4898])
GROUPS = {
    "Regular Text Recognition": "Text Recognition",
    "Irregular Text Recognition": "Text Recognition",
    "Artistic Text Recognition": "Text Recognition",
    "Handwriting Recognition": "Text Recognition",
    "Digit String Recognition": "Text Recognition",
    "Non-Semantic Text Recognition": "Text Recognition",
    "Scene Text-centric VQA": "SceneText-centric VQA",
    "Doc-oriented VQA": "Doc-oriented VQA",
    "Key Information Extraction": "Key Information Extraction",
    "Handwritten Mathematical Expression Recognition": "Formula Recognition (HMER)",
}


def prepare_qwen(args: argparse.Namespace) -> None:
    common.ensure_repo_paths()
    import pyarrow.parquet as pq
    from PIL import Image
    from transformers import AutoProcessor
    from transformers.vision_utils import (
        get_vision_cu_seqlens,
        get_vision_interpolation_indices_and_weights,
        get_vision_position_ids,
    )

    from examples.auto.configuration_auto import AutoConfig
    from examples.qwen3_5.export.mm import (
        compute_prefill_positions,
        make_position_calculator,
    )

    model_path = common.require_env("MODEL_PATH", args.model_path)
    parquet = common.require_env("OCRBENCH_PARQUET", args.parquet)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    image_token_id = int(
        json.loads((Path(model_path) / "config.json").read_text())["image_token_id"]
    )
    full_cfg = AutoConfig.from_pretrained(model_path)
    vcfg = full_cfg.vision_config
    num_grid_per_side = int(vcfg.num_position_embeddings**0.5)
    merge = int(vcfg.spatial_merge_size)
    calculator = make_position_calculator(full_cfg)

    table = pq.read_table(parquet)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest, metas, skipped = [], [], []
    for i in range(table.num_rows):
        if args.limit > 0 and len(manifest) >= args.limit:
            break
        row = table.slice(i, 1).to_pylist()[0]
        if args.question_type and row["question_type"] != args.question_type:
            continue
        img = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
        text = processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": row["question"]},
                    ],
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        out = processor(
            text=[text],
            images=[img],
            return_tensors="pt",
            size={"shortest_edge": P_MIN * 256, "longest_edge": P_MAX * 256},
        )
        pv = out["pixel_values"].to(torch.bfloat16)
        ids = out["input_ids"][0]
        mtt = out["mm_token_type_ids"][0].long()
        grid = out["image_grid_thw"].long()
        pads = (ids == image_token_id).nonzero().flatten()
        k_img = int(grid.prod() // (merge * merge))
        if pads.numel() != k_img:
            skipped.append({"id": i, "reason": f"pads {pads.numel()} != K {k_img}"})
            continue
        if not (P_MIN <= pv.shape[0] <= P_MAX):
            skipped.append({"id": i, "reason": f"P {pv.shape[0]} out of range"})
            continue
        first = int(pads[0])
        before, after = ids[:first].unsqueeze(0), ids[first + k_img :].unsqueeze(0)
        s_total = int(ids.numel())
        if before.shape[1] < 1 or after.shape[1] < 1 or s_total > args.max_seq_len:
            skipped.append({"id": i, "reason": f"budget s_total={s_total}"})
            continue
        if before.shape[1] > 110 or after.shape[1] > 110:
            skipped.append({"id": i, "reason": "segment over --max-text-seg 110"})
            continue
        positions, deltas = compute_prefill_positions(
            calculator, ids.unsqueeze(0), mtt.unsqueeze(0), grid
        )
        delta = int(deltas.flatten()[0])
        ii, iw = get_vision_interpolation_indices_and_weights(
            grid,
            num_grid_per_side=num_grid_per_side,
            mode="bilinear",
            align_corners=True,
            spatial_merge_size=merge,
        )
        pid = get_vision_position_ids(grid, merge)
        cu = get_vision_cu_seqlens(grid)
        cdir = args.out / "cases" / str(i)
        cdir.mkdir(parents=True, exist_ok=True)
        common.dump_bf16(cdir / "vision.bin", pv)
        common.dump_i64(cdir / "ii.bin", ii)
        common.dump_raw(cdir / "iw.bin", iw.to(torch.float32))
        common.dump_i64(cdir / "pid.bin", pid)
        common.dump_raw(cdir / "cu.bin", cu.to(torch.int32))
        common.dump_i64(cdir / "before.bin", before)
        common.dump_i64(cdir / "after.bin", after)
        common.dump_i64(cdir / "positions.bin", positions)
        manifest.append(
            f"{i} {cdir}/vision.bin {cdir}/ii.bin {cdir}/iw.bin {cdir}/pid.bin "
            f"{cdir}/cu.bin {cdir}/before.bin {cdir}/after.bin {cdir}/positions.bin "
            f"{s_total} {delta}"
        )
        metas.append(
            json.dumps(
                {
                    "id": i,
                    "dataset": row["dataset"],
                    "question_type": row["question_type"],
                    "question": row["question"],
                    "answers": row["answer"],
                    "grid": grid[0].tolist(),
                    "k": k_img,
                    "s_total": s_total,
                },
                ensure_ascii=False,
            )
        )
    (args.out / "manifest.txt").write_text("\n".join(manifest) + "\n")
    (args.out / "meta.jsonl").write_text("\n".join(metas) + "\n")
    (args.out / "skipped.json").write_text(json.dumps(skipped, indent=2) + "\n")
    print(f"[ocr-prepare-qwen] done: {len(manifest)} cases, skipped {len(skipped)}")


def prepare_gemma(args: argparse.Namespace) -> None:
    common.ensure_repo_paths()
    import pyarrow.parquet as pq
    from PIL import Image
    from transformers import AutoProcessor

    from examples.gemma4.export import vision as vision_export

    model_path = common.require_env("MODEL_PATH", args.model_path)
    parquet = common.require_env("OCRBENCH_PARQUET", args.parquet)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    image_token_id = int(
        json.loads((Path(model_path) / "config.json").read_text())["image_token_id"]
    )

    table = pq.read_table(parquet)
    cases = args.out / "cases"
    cases.mkdir(parents=True, exist_ok=True)
    manifest, metas, skipped = [], [], []
    for i in range(table.num_rows):
        if args.limit > 0 and len(manifest) >= args.limit:
            break
        row = table.slice(i, 1).to_pylist()[0]
        if args.question_type and row["question_type"] != args.question_type:
            continue
        img = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
        text = processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": row["question"]},
                    ],
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        out = processor(text=[text], images=[img], return_tensors="pt")
        pv, posids = out["pixel_values"], out["image_position_ids"]
        try:
            slot_indices = vision_export.compute_slot_indices(posids)
        except ValueError as err:
            skipped.append({"id": i, "reason": f"protocol: {err}"})
            continue
        k_img = int(slot_indices.shape[0])
        ids = out["input_ids"]
        pads = (ids[0] == image_token_id).nonzero().flatten()
        if pads.numel() != k_img or int(pads[-1] - pads[0]) != k_img - 1:
            skipped.append({"id": i, "reason": f"pads={int(pads.numel())} K={k_img}"})
            continue
        start = int(pads[0])
        before = ids[:, :start].contiguous()
        after = ids[:, start + k_img :].contiguous()
        s_total = before.shape[1] + k_img + after.shape[1]
        if before.shape[1] < 1 or after.shape[1] < 1 or s_total > args.max_seq_len:
            skipped.append({"id": i, "reason": f"budget s_total={s_total}"})
            continue
        cp = posids[0].clamp(min=0)
        grid = [int(cp[:, 0].max()) + 1, int(cp[:, 1].max()) + 1]
        cdir = cases / str(i)
        cdir.mkdir(parents=True, exist_ok=True)
        common.dump_f32(cdir / "pixels.bin", pv)
        common.dump_i64(cdir / "posids.bin", posids)
        common.dump_i64(cdir / "slotidx.bin", slot_indices)
        common.dump_i64(cdir / "before.bin", before)
        common.dump_i64(cdir / "after.bin", after)
        manifest.append(
            f"{i} {cdir}/pixels.bin {cdir}/posids.bin {cdir}/slotidx.bin "
            f"{cdir}/before.bin {cdir}/after.bin {s_total}"
        )
        metas.append(
            json.dumps(
                {
                    "id": i,
                    "dataset": row.get("dataset", ""),
                    "question_type": row.get("question_type", ""),
                    "question": row["question"],
                    "answers": row["answer"],
                    "k_img": k_img,
                    "grid": grid,
                    "image_size": list(img.size),
                    "s_total": s_total,
                },
                ensure_ascii=False,
            )
        )
    (args.out / "manifest.txt").write_text("\n".join(manifest) + "\n")
    (args.out / "meta.jsonl").write_text("\n".join(metas) + "\n")
    (args.out / "skipped.json").write_text(json.dumps(skipped, indent=2) + "\n")
    ks = [json.loads(m)["k_img"] for m in metas]
    print(
        f"[ocr-prepare-gemma] cases={len(manifest)} skipped={len(skipped)} "
        f"K=[{min(ks) if ks else 0},{max(ks) if ks else 0}]"
    )


def eager_qwen(args: argparse.Namespace, out_stream=None) -> None:
    common.ensure_repo_paths()
    import torch_npu  # noqa: F401

    from examples.auto import AutoModelForCausalLM
    from examples.qwen3_5.export import vision as ve
    from examples.qwen3_5.export.adapter import build_causal_mask, create_cache
    from examples.qwen3_5.export.mm import (
        copy_cache_states,
        MmDecodeWrapper,
        MmPrefillWrapper,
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
    visual = ve.load_vision_model(model_path, surgery=True).to(dtype)
    vision_wrapper = ve.DynamicVisionEncoderWrapper(visual).eval().to(device)
    lines = [ln for ln in args.manifest.read_text().splitlines() if ln.strip()]
    if args.limit > 0:
        lines = lines[: args.limit]
    for line in lines:
        case_id, vp, iip, iwp, pidp, cup, bp, app, posp, s_total_s, delta_s = (
            line.split()
        )
        s_total, delta = int(s_total_s), int(delta_s)
        pv = common.load_bf16(vp).to(dtype).to(device)
        p = pv.numel() // 1536
        ii = common.load_i64(iip).reshape(p, 4).to(device)
        iw = common.load_f32(iwp).reshape(p, 4).to(device)
        pid = common.load_i64(pidp).reshape(p, 2).to(device)
        cu = common.load_i32(cup).to(device)
        before = common.load_i64(bp).to(device).reshape(1, -1)
        after = common.load_i64(app).to(device).reshape(1, -1)
        positions = common.load_i64(posp).to(device).reshape(3, 1, -1)
        with torch.no_grad():
            embeds = vision_wrapper(pv, ii, iw, pid, cu)
            prefill = MmPrefillWrapper(
                model,
                create_cache(
                    model.config,
                    max_seq_len=args.max_seq_len,
                    device=device,
                    dtype=dtype,
                ),
            ).eval()
            full_mask = build_causal_mask(
                s_total, args.max_seq_len, device=device, dtype=dtype
            )
            logits = prefill(before, embeds, after, positions, full_mask)
            decode = MmDecodeWrapper(
                model,
                create_cache(
                    model.config,
                    max_seq_len=args.max_seq_len,
                    device=device,
                    dtype=dtype,
                    decode=True,
                ),
            ).eval()
            copy_cache_states(prefill.cache, decode.cache)

            def _step(tok: int, step: int) -> torch.Tensor:
                return decode(
                    torch.tensor([[tok]], dtype=torch.long, device=device),
                    torch.tensor([s_total + step], dtype=torch.long, device=device),
                    torch.full(
                        (3, 1, 1),
                        s_total + step + delta,
                        dtype=torch.long,
                        device=device,
                    ),
                )

            tokens, stopped = common.greedy_decode_loop(
                logits,
                args.max_steps,
                {args.eos_id},
                _step,
                s_total=s_total,
                max_seq_len=args.max_seq_len,
            )
        print(common.format_batch_line(case_id, stopped, tokens), file=out, flush=True)
    print("MM_EAGER_DYN_DONE", file=out, flush=True)


def eager_gemma(args: argparse.Namespace, out_stream=None) -> None:
    common.ensure_repo_paths()
    import torch_npu  # noqa: F401

    from examples.auto import AutoModelForCausalLM
    from examples.gemma4.export import adapter, vision as ve
    from examples.gemma4.export.mm import copy_cache_states, Gemma4MmPrefillWrapper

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
    tower, embedder, _ = ve.load_vision_parts(model_path, dtype=dtype)
    vision_wrapper = (
        ve.Gemma4DynamicVisionEncodeWrapper(tower, embedder).eval().to(device)
    )
    text_config = model.config.get_text_config(decoder=True)
    window = (
        getattr(text_config, "sliding_window", None)
        if "sliding_attention" in sorted(set(text_config.layer_types))
        else None
    )
    lines = [ln for ln in args.manifest.read_text().splitlines() if ln.strip()]
    if args.limit > 0:
        lines = lines[: args.limit]
    done = 0
    with torch.no_grad():
        for line in lines:
            case_id, pixels_p, posids_p, slot_p, before_p, after_p, s_total_s = (
                line.split()
            )
            s_total = int(s_total_s)
            pixels = common.load_f32(pixels_p).reshape(1, 2520, 768).to(device)
            posids = common.load_i64(posids_p).reshape(1, 2520, 2).to(device)
            slots = common.load_i64(slot_p).to(device)
            before = common.load_i64(before_p).reshape(1, -1).to(device)
            after = common.load_i64(after_p).reshape(1, -1).to(device)
            k_img = int(slots.shape[0])
            embeds = vision_wrapper(pixels, posids, slots)
            positions = torch.arange(
                s_total, dtype=torch.long, device=device
            ).unsqueeze(0)
            sliding = adapter.build_mask(
                s_total, args.max_seq_len, window, device=device, dtype=dtype
            )
            full = adapter.build_mask(
                s_total, args.max_seq_len, None, device=device, dtype=dtype
            )
            image_ids = torch.full(
                (1, k_img), text_config.pad_token_id, dtype=torch.long, device=device
            )
            prefill = Gemma4MmPrefillWrapper(
                model,
                adapter.create_cache(
                    model.config,
                    max_seq_len=args.max_seq_len,
                    device=device,
                    dtype=dtype,
                ),
            ).eval()
            decode = adapter.ExportWrapper(
                model,
                adapter.create_cache(
                    model.config,
                    max_seq_len=args.max_seq_len,
                    device=device,
                    dtype=dtype,
                ),
            ).eval()
            logits = prefill(before, embeds, after, positions, sliding, full, image_ids)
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
            print(
                common.format_batch_line(case_id, stopped, tokens), file=out, flush=True
            )
            done += 1
    print(f"MM_BATCH_DONE cases={done}", file=out, flush=True)


def run_score(
    tokens_path: Path,
    meta_path: Path,
    model_path: str,
    compare_path: Path | None = None,
    out_stream=None,
) -> None:
    from transformers import AutoTokenizer

    out = out_stream or sys.stdout
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    meta = {
        m["id"]: m
        for line in meta_path.read_text().splitlines()
        if line.strip()
        for m in (json.loads(line),)
    }
    preds = common.parse_batch_tokens(tokens_path)
    by_group: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    correct = 0
    wrong = []
    for cid, m in sorted(meta.items()):
        toks = preds.get(cid)
        if toks is None:
            continue
        raw = tok.decode(toks, skip_special_tokens=False).lower()
        clean = tok.decode(toks, skip_special_tokens=True).lower()
        ok = any(str(a).lower() in raw or str(a).lower() in clean for a in m["answers"])
        grp = GROUPS.get(m["question_type"], m["question_type"])
        by_group[grp][0] += int(ok)
        by_group[grp][1] += 1
        correct += int(ok)
        if not ok and len(wrong) < 8:
            wrong.append((cid, m["question_type"], m["answers"][:3], clean[:80]))
    n = sum(v[1] for v in by_group.values())
    print(f"=== OCRBench score: {correct}/{n} ===", file=out)
    for grp, (c, t) in sorted(by_group.items()):
        print(f"  {grp:32s} {c:4d}/{t:4d} = {c / t:6.1%}", file=out)
    if compare_path is not None:
        other = common.parse_batch_tokens(compare_path)
        agree = both = this_c = other_c = 0
        group_delta: dict[str, int] = defaultdict(int)
        for cid, m in sorted(meta.items()):
            if cid not in preds or cid not in other:
                continue
            both += 1
            agree += int(preds[cid] == other[cid])
            t_raw = tok.decode(preds[cid], skip_special_tokens=False).lower()
            t_clean = tok.decode(preds[cid], skip_special_tokens=True).lower()
            t_ok = any(
                str(a).lower() in t_raw or str(a).lower() in t_clean
                for a in m["answers"]
            )
            o_raw = tok.decode(other[cid], skip_special_tokens=False).lower()
            o_clean = tok.decode(other[cid], skip_special_tokens=True).lower()
            o_ok = any(
                str(a).lower() in o_raw or str(a).lower() in o_clean
                for a in m["answers"]
            )
            this_c += int(t_ok)
            other_c += int(o_ok)
            grp = GROUPS.get(m["question_type"], m["question_type"])
            group_delta[grp] += int(t_ok) - int(o_ok)
        print(
            f"=== compare vs {compare_path.name}: total {this_c}/{both} vs {other_c}/{both} "
            f"delta {this_c - other_c:+d} ===",
            file=out,
        )
        nonzero = {k: v for k, v in sorted(group_delta.items()) if v != 0}
        if nonzero:
            print(f"=== per-group delta: {nonzero} ===", file=out)
        print(
            f"=== agreement with {compare_path.name}: {agree}/{both} "
            f"= {100.0 * agree / max(both, 1):.1f}% ===",
            file=out,
        )
    print("--- wrong samples (first 8) ---", file=out)
    for cid, qtype, ans, gen in wrong:
        print(f"  id={cid} [{qtype}] answers={ans} generated={gen!r}", file=out)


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
    max_seq = args.max_seq_len or (2048 if args.model == "gemma" else 5120)

    run_mani = mani
    if args.limit > 0:
        lines = [ln for ln in mani.read_text().splitlines() if ln.strip()][: args.limit]
        run_mani = work_dir / "manifest.limit.txt"
        run_mani.write_text("\n".join(lines) + "\n")
    eager_args = argparse.Namespace(
        model=args.model,
        manifest=run_mani,
        model_path=model_path,
        max_steps=args.max_steps,
        max_seq_len=max_seq,
        device=args.device,
        dtype="bf16",
        eos_id=248044,
        limit=0,
    )
    eager_file, pte_file = work_dir / "eager.txt", work_dir / "pte.txt"
    with eager_file.open("w", encoding="utf-8") as fh:
        (eager_gemma if args.model == "gemma" else eager_qwen)(
            eager_args, out_stream=fh
        )

    mode = "gemma4batch" if args.model == "gemma" else "batch"
    eos = "1,106,50" if args.model == "gemma" else "248044"
    rc = common.run_runner_batch(
        args.runner,
        mode,
        pte_dir,
        run_mani,
        pte_file,
        device_id=common.parse_device_id(args.device),
        namespace=args.namespace,
        max_steps=args.max_steps,
        eos=eos,
        gemma_window=512 if args.model == "gemma" else None,
    )
    if rc != 0:
        raise SystemExit(f"runner {mode} failed rc={rc} (see {pte_file})")

    with (work_dir / "score_eager.txt").open("w", encoding="utf-8") as fh:
        run_score(eager_file, meta, model_path, out_stream=fh)
    with (work_dir / "score_pte.txt").open("w", encoding="utf-8") as fh:
        run_score(pte_file, meta, model_path, compare_path=eager_file, out_stream=fh)
    print((work_dir / "score_pte.txt").read_text(), end="")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="OCRBench parquet -> bins + manifest + meta")
    p.add_argument("--model", choices=("qwen", "gemma"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model-path", default="")
    p.add_argument("--parquet", default="")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--question-type", default="")
    p.add_argument("--max-seq-len", type=int, default=0)

    e = sub.add_parser("eager", help="NPU eager reference over manifest")
    e.add_argument("--model", choices=("qwen", "gemma"), required=True)
    e.add_argument("--manifest", type=Path, required=True)
    e.add_argument("--model-path", default="")
    e.add_argument("--max-steps", type=int, default=32)
    e.add_argument("--max-seq-len", type=int, default=0)
    e.add_argument("--eos-id", type=int, default=248044)
    e.add_argument("--device", default="npu:0")
    e.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    e.add_argument("--limit", type=int, default=0)

    s = sub.add_parser("score", help="Score MM_BATCH_TOKENS output")
    s.add_argument("--tokens", type=Path, required=True)
    s.add_argument("--meta", type=Path, required=True)
    s.add_argument("--model-path", default="")
    s.add_argument("--compare", type=Path, default=None)

    r = sub.add_parser("run", help="One-shot eager -> PTE batch -> score --compare")
    r.add_argument(
        "--model",
        choices=("qwen", "gemma"),
        default=os.environ.get("MODEL_FAMILY", "qwen"),
    )
    r.add_argument("--model-path", default="")
    r.add_argument("--pte-dir", type=Path, default=None)
    r.add_argument("--bins-dir", type=Path, default=None)
    r.add_argument("--work-dir", type=Path, default=None)
    r.add_argument("--runner", type=Path, default=common.default_runner())
    r.add_argument(
        "--max-steps", type=int, default=int(os.environ.get("MAX_STEPS", "32"))
    )
    r.add_argument("--max-seq-len", type=int, default=0)
    r.add_argument("--device", default="npu:0")
    r.add_argument("--namespace", default=os.environ.get("NS", "ocr-eval"))
    r.add_argument("--limit", type=int, default=0)

    args = ap.parse_args()
    if args.cmd == "prepare":
        args.max_seq_len = args.max_seq_len or (2048 if args.model == "gemma" else 5120)
        (prepare_gemma if args.model == "gemma" else prepare_qwen)(args)
    elif args.cmd == "eager":
        args.max_seq_len = args.max_seq_len or (2048 if args.model == "gemma" else 5120)
        (eager_gemma if args.model == "gemma" else eager_qwen)(args)
    elif args.cmd == "score":
        run_score(
            args.tokens,
            args.meta,
            common.require_env("MODEL_PATH", args.model_path),
            args.compare,
        )
    else:
        run_all(args)


if __name__ == "__main__":
    main()
