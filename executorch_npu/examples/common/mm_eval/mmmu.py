#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Multi-image MMMU evaluation (Qwen3.5 & Gemma4): prepare / eager / score / run."""

from __future__ import annotations

import argparse
import ast
import io
import json
import os
import re
import sys
from pathlib import Path

import torch


sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as common


P_MIN = 784
SIGMA_K_MAX = 4096
N_MAX = 8


def _format_question(row: dict) -> str:
    q = row["question"]
    if row["question_type"] == "multiple-choice":
        opts = row["options"]
        if isinstance(opts, str):
            opts = ast.literal_eval(opts)
        lines = [f"{common.LETTERS[i]}. {o}" for i, o in enumerate(opts)]
        return (
            q
            + "\n"
            + "\n".join(lines)
            + "\nAnswer with the option's letter from the given choices directly."
        )
    return q + "\nAnswer the question using a single word or phrase."


def _build_content(row: dict, n_imgs: int, inline: bool) -> list[dict]:
    q = _format_question(row)
    if not inline:
        return [{"type": "image", "img_idx": k} for k in range(1, n_imgs + 1)] + [
            {"type": "text", "text": q}
        ]
    parts = re.split(r"<image\s*(\d+)\s*>", q)
    content, seen = [], set()
    for i, part in enumerate(parts):
        if i % 2 == 0:
            t = re.sub(r"\s{2,}", " ", part).strip()
            if t:
                content.append({"type": "text", "text": t})
        else:
            k = int(part)
            if 1 <= k <= n_imgs and k not in seen:
                content.append({"type": "image", "img_idx": k})
                seen.add(k)
    missing = [k for k in range(1, n_imgs + 1) if k not in seen]
    if missing:
        content = [{"type": "image", "img_idx": k} for k in missing] + content
    return content


def _select_rows(snap: Path, variant: str, caps: list[int], min_images: int) -> list:
    import pyarrow.parquet as pq

    picked = []
    if variant == "subset":
        cap_map = {2: caps[0], 3: caps[1], 4: caps[2], 5: caps[3]}
        found_any = False
        for split in ("validation", "test"):
            strata_seen: dict[int, int] = {}
            split_files = sorted(snap.glob(f"*/{split}-*.parquet"))
            found_any = found_any or bool(split_files)
            for f in split_files:
                subject = f.parent.name
                t = pq.read_table(f)
                for idx in range(t.num_rows):
                    row = t.slice(idx, 1).to_pylist()[0]
                    n = 1 + sum(
                        1 for k in range(2, 8) if row.get(f"image_{k}") is not None
                    )
                    if n < 2:
                        continue
                    if split == "validation" or n >= 6:
                        take = True
                    else:
                        seen = strata_seen.get(n, 0)
                        take = seen < cap_map.get(n, 0)
                        if take:
                            strata_seen[n] = seen + 1
                    if take:
                        picked.append((split, subject, idx, n, row))
        if not found_any:
            raise SystemExit(
                f"no */validation-*.parquet or */test-*.parquet files found under {snap}"
            )
        return picked

    val_files = sorted(snap.glob("*/validation-*.parquet"))
    if not val_files:
        raise SystemExit(f"no */validation-*.parquet files found under {snap}")
    for f in val_files:
        subject = f.parent.name
        t = pq.read_table(f)
        for idx in range(t.num_rows):
            row = t.slice(idx, 1).to_pylist()[0]
            n = 1 + sum(1 for k in range(2, 8) if row.get(f"image_{k}") is not None)
            if n >= min_images:
                picked.append(("validation", subject, idx, n, row))
    return picked


def prepare_qwen(args: argparse.Namespace) -> None:
    common.ensure_repo_paths()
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
    snap = Path(common.require_env("MMMU_SNAPSHOT", args.snapshot))
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    image_token_id = int(
        json.loads((Path(model_path) / "config.json").read_text())["image_token_id"]
    )
    full_cfg = AutoConfig.from_pretrained(model_path)
    vcfg = full_cfg.vision_config
    num_grid_per_side = int(vcfg.num_position_embeddings**0.5)
    merge = int(vcfg.spatial_merge_size)
    calculator = make_position_calculator(full_cfg)

    inline = args.variant == "inline"
    rows = _select_rows(snap, args.variant, args.caps, args.min_images or 1)
    if args.limit > 0:
        rows = rows[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    manifest, metas, skipped = [], [], []
    for gi, (split, subject, idx, n_imgs, row) in enumerate(rows):
        if n_imgs > N_MAX:
            skipped.append({"id": gi, "reason": f"N {n_imgs} > N_max"})
            continue
        content = _build_content(row, n_imgs, inline=inline)
        images = [
            Image.open(io.BytesIO(row[f"image_{item['img_idx']}"]["bytes"])).convert(
                "RGB"
            )
            for item in content
            if item["type"] == "image"
        ]
        for item in content:
            item.pop("img_idx", None)
        text = processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        per_img_max = (SIGMA_K_MAX // n_imgs) * 4
        out = processor(
            text=[text],
            images=images,
            return_tensors="pt",
            size={"shortest_edge": P_MIN * 256, "longest_edge": per_img_max * 256},
        )
        pv = out["pixel_values"].to(torch.bfloat16)
        ids = out["input_ids"][0]
        mtt = out["mm_token_type_ids"][0].long()
        grid = out["image_grid_thw"].long()
        pads = (ids == image_token_id).nonzero().flatten()
        sigma_k = int(grid.prod(dim=1).sum() // (merge * merge))
        if pads.numel() != sigma_k or pv.shape[0] > SIGMA_K_MAX * 4 or sigma_k < 16:
            skipped.append({"id": gi, "reason": "pads/P/K mismatch"})
            continue
        s_total = int(ids.numel())
        if s_total > args.max_seq_len or s_total < 4:
            skipped.append({"id": gi, "reason": f"budget s_total={s_total}"})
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
        cu = get_vision_cu_seqlens(grid).to(torch.int32).flatten()
        cu = torch.cat([cu, cu[-1:].repeat(N_MAX + 1 - cu.numel())])
        cdir = args.out / "cases" / f"{gi:04d}"
        cdir.mkdir(parents=True, exist_ok=True)
        common.dump_bf16(cdir / "vision.bin", pv)
        common.dump_i64(cdir / "ii.bin", ii)
        common.dump_raw(cdir / "iw.bin", iw.to(torch.float32))
        common.dump_i64(cdir / "pid.bin", pid)
        common.dump_raw(cdir / "cu.bin", cu)
        common.dump_i64(cdir / "full_ids.bin", ids.unsqueeze(0))
        common.dump_i64(cdir / "pos.bin", pads)
        common.dump_i64(cdir / "positions.bin", positions)
        manifest.append(
            f"{gi} {cdir}/vision.bin {cdir}/ii.bin {cdir}/iw.bin {cdir}/pid.bin "
            f"{cdir}/cu.bin {cdir}/full_ids.bin {cdir}/pos.bin {cdir}/positions.bin "
            f"{s_total} {delta}"
        )
        metas.append(
            json.dumps(
                {
                    "id": gi,
                    "split": split,
                    "subject": subject,
                    "orig_idx": idx,
                    "n_images": n_imgs,
                    "question_type": row["question_type"],
                    "answer": row["answer"],
                    "options": row["options"],
                    "s_total": s_total,
                    "sigma_k": sigma_k,
                },
                ensure_ascii=False,
            )
        )
    (args.out / "manifest.txt").write_text("\n".join(manifest) + "\n")
    (args.out / "meta.jsonl").write_text("\n".join(metas) + "\n")
    (args.out / "skipped.json").write_text(json.dumps(skipped, indent=2) + "\n")
    print(
        f"[mmmu-qwen-{args.variant}] done: {len(manifest)} cases, skipped {len(skipped)}"
    )


def prepare_gemma(args: argparse.Namespace) -> None:
    common.ensure_repo_paths()
    from PIL import Image
    from transformers import AutoProcessor

    from examples.gemma4.export import vision as ve

    model_path = common.require_env("MODEL_PATH", args.model_path)
    snap = Path(common.require_env("MMMU_SNAPSHOT", args.snapshot))
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    image_token_id = int(
        json.loads((Path(model_path) / "config.json").read_text())["image_token_id"]
    )

    min_imgs = args.min_images if args.min_images > 0 else 2
    rows = _select_rows(snap, "inline", args.caps, min_imgs)
    if args.limit > 0:
        rows = rows[: args.limit]
    cases = args.out / "cases"
    cases.mkdir(parents=True, exist_ok=True)
    manifest, metas, skipped = [], [], []
    for ci, (split, subject, idx, n_imgs, row) in enumerate(rows):
        content = _build_content(row, n_imgs, inline=True)
        images = [
            Image.open(io.BytesIO(row[f"image_{item['img_idx']}"]["bytes"])).convert(
                "RGB"
            )
            for item in content
            if item["type"] == "image"
        ]
        for item in content:
            item.pop("img_idx", None)
        text = processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        out = processor(text=[text], images=images, return_tensors="pt")
        pv, posids, ids = (
            out["pixel_values"],
            out["image_position_ids"],
            out["input_ids"][0],
        )
        try:
            slots = [ve.compute_slot_indices(posids[j : j + 1]) for j in range(n_imgs)]
        except ValueError as err:
            skipped.append({"id": ci, "reason": f"protocol: {err}"})
            continue
        k_counts = [int(sl.shape[0]) for sl in slots]
        sigma_k = sum(k_counts)
        pads = (ids == image_token_id).nonzero().flatten()
        if pads.numel() != sigma_k:
            skipped.append(
                {"id": ci, "reason": f"pads={int(pads.numel())} K={sigma_k}"}
            )
            continue
        s_total = int(ids.numel())
        if s_total > args.max_seq_len:
            skipped.append({"id": ci, "reason": f"budget s_total={s_total}"})
            continue
        full_ids = ids.clone()
        full_ids[pads] = 0
        cdir = cases / f"{ci:04d}"
        cdir.mkdir(parents=True, exist_ok=True)
        for j in range(n_imgs):
            common.dump_f32(cdir / f"img{j}_pixels.bin", pv[j : j + 1])
            common.dump_i64(cdir / f"img{j}_posids.bin", posids[j : j + 1])
            common.dump_i64(cdir / f"img{j}_slots.bin", slots[j])
        common.dump_i64(cdir / "full_ids.bin", full_ids.unsqueeze(0))
        common.dump_i64(cdir / "pos.bin", pads.clone())
        common.dump_i64(
            cdir / "positions.bin", torch.arange(s_total, dtype=torch.long).unsqueeze(0)
        )
        manifest.append(
            f"{ci} {cdir} {n_imgs} {cdir}/full_ids.bin {cdir}/pos.bin "
            f"{cdir}/positions.bin {s_total}"
        )
        metas.append(
            json.dumps(
                {
                    "id": ci,
                    "split": split,
                    "subject": subject,
                    "orig_idx": idx,
                    "question_type": row["question_type"],
                    "answer": row["answer"],
                    "options": row["options"],
                    "n_images": n_imgs,
                    "k_counts": k_counts,
                    "s_total": s_total,
                },
                ensure_ascii=False,
            )
        )
    (args.out / "manifest.txt").write_text("\n".join(manifest) + "\n")
    (args.out / "meta.jsonl").write_text("\n".join(metas) + "\n")
    (args.out / "skipped.json").write_text(json.dumps(skipped, indent=2) + "\n")
    print(f"[mmmu-gemma] done: {len(manifest)} cases, skipped {len(skipped)}")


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
    max_seq = args.max_seq_len or (4096 if args.model == "gemma" else 5120)

    eager_file, pte_file = work_dir / "eager.txt", work_dir / "pte.txt"
    with eager_file.open("w", encoding="utf-8") as fh:
        if args.model == "gemma":
            common.run_gemma_multi_eager(
                mani, model_path, args.max_steps, max_seq, args.device, out_stream=fh
            )
        else:
            common.run_qwen_multi_eager(
                mani,
                model_path,
                args.max_steps,
                max_seq,
                device_str=args.device,
                out_stream=fh,
            )

    mode = "gemma4batch" if args.model == "gemma" else "batch"
    eos = "1,106,50" if args.model == "gemma" else "248044"
    rc = common.run_runner_batch(
        args.runner,
        mode,
        pte_dir,
        mani,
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
        common.run_mc_score(
            eager_file,
            meta,
            model_path,
            label="MMMU",
            random_fallback=args.random_fallback,
            out_stream=fh,
        )
    with (work_dir / "score_pte.txt").open("w", encoding="utf-8") as fh:
        common.run_mc_score(
            pte_file,
            meta,
            model_path,
            label="MMMU",
            compare_path=eager_file,
            random_fallback=args.random_fallback,
            out_stream=fh,
        )
    print((work_dir / "score_pte.txt").read_text(), end="")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="MMMU snapshot -> multi-image bins + manifest")
    p.add_argument("--model", choices=("qwen", "gemma"), required=True)
    p.add_argument(
        "--variant",
        choices=("inline", "prepended", "subset"),
        default="inline",
        help="Qwen layout/sampling variant (Gemma always uses inline multi-image)",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model-path", default="")
    p.add_argument("--snapshot", default="")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument(
        "--min-images", type=int, default=0, help="default 1 (qwen) / 2 (gemma)"
    )
    p.add_argument("--max-seq-len", type=int, default=0)
    p.add_argument("--caps", type=int, nargs=4, default=[45, 15, 30, 15])

    e = sub.add_parser("eager", help="NPU eager multi-image reference")
    e.add_argument("--model", choices=("qwen", "gemma"), required=True)
    e.add_argument("--manifest", type=Path, required=True)
    e.add_argument("--model-path", default="")
    e.add_argument("--max-steps", type=int, default=64)
    e.add_argument("--max-seq-len", type=int, default=0)
    e.add_argument("--device", default="npu:0")

    s = sub.add_parser("score", help="Score MMMU MM_BATCH_TOKENS output")
    s.add_argument("--tokens", type=Path, required=True)
    s.add_argument("--meta", type=Path, required=True)
    s.add_argument("--model-path", default="")
    s.add_argument("--compare", type=Path, default=None)
    s.add_argument("--split", default="")
    s.add_argument("--random-fallback", action="store_true")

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
        "--max-steps", type=int, default=int(os.environ.get("MAX_STEPS", "64"))
    )
    r.add_argument("--max-seq-len", type=int, default=0)
    r.add_argument("--device", default="npu:0")
    r.add_argument("--namespace", default=os.environ.get("NS", "mmmu-eval"))
    r.add_argument(
        "--random-fallback",
        action="store_true",
        default=os.environ.get("RANDOM_FALLBACK", "1") == "1",
    )
    r.add_argument("--no-random-fallback", action="store_false", dest="random_fallback")

    args = ap.parse_args()
    if args.cmd == "prepare":
        args.max_seq_len = args.max_seq_len or (4096 if args.model == "gemma" else 5120)
        (prepare_gemma if args.model == "gemma" else prepare_qwen)(args)
    elif args.cmd == "eager":
        max_seq = args.max_seq_len or (4096 if args.model == "gemma" else 5120)
        mp = common.require_env("MODEL_PATH", args.model_path)
        if args.model == "gemma":
            common.run_gemma_multi_eager(
                args.manifest, mp, args.max_steps, max_seq, args.device
            )
        else:
            common.run_qwen_multi_eager(
                args.manifest, mp, args.max_steps, max_seq, device_str=args.device
            )
    elif args.cmd == "score":
        common.run_mc_score(
            args.tokens,
            args.meta,
            common.require_env("MODEL_PATH", args.model_path),
            label="MMMU",
            compare_path=args.compare,
            split=args.split,
            random_fallback=args.random_fallback,
        )
    else:
        run_all(args)


if __name__ == "__main__":
    main()
