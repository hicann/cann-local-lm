#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Video MVBench evaluation (Qwen3.5 16-frame & Gemma4 8-frame): prepare / eager / score / run."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch


sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as common


N_MAX = 8
SIGMA_K_MAX = 4096
MAX_SIDE = 448
VIDEO_EXT = {".mp4", ".webm", ".avi", ".mkv", ".mov"}
TASKS = [
    "action_sequence",
    "action_prediction",
    "action_localization",
    "action_antonym",
    "action_count",
    "character_order",
    "counterfactual_inference",
    "egocentric_navigation",
    "episodic_reasoning",
    "fine_grained_action",
    "fine_grained_pose",
    "moving_attribute",
    "moving_count",
    "moving_direction",
    "object_existence",
    "object_interaction",
    "object_shuffle",
    "scene_transition",
    "state_change",
    "unexpected_action",
]


def _build_index(mvb_root: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for root, dirs, files in os.walk(mvb_root):
        dirs.sort()
        for f in sorted(files):
            p = Path(root) / f
            if p.suffix.lower() in VIDEO_EXT:
                index.setdefault(p.name, p)
        for d in dirs:
            p = Path(root) / d
            if p.suffix.lower() not in VIDEO_EXT:
                index.setdefault(p.name, p)
    return index


def _cap_frames(frames: np.ndarray) -> np.ndarray:
    import cv2

    h, w = frames.shape[1:3]
    m = max(h, w)
    if m <= MAX_SIDE:
        return frames
    scale = MAX_SIDE / m
    out = np.empty(
        (frames.shape[0], int(round(h * scale)), int(round(w * scale)), 3),
        dtype=np.uint8,
    )
    for i, f in enumerate(frames):
        out[i] = cv2.resize(
            f, (out.shape[2], out.shape[1]), interpolation=cv2.INTER_AREA
        )
    return out


def _sample_frames(src: Path, n: int) -> np.ndarray | None:
    import cv2

    if src.is_dir():
        paths = sorted(
            p for p in src.iterdir() if p.suffix.lower() in (".jpg", ".png", ".jpeg")
        )
        if len(paths) < n:
            return None
        idxs = np.linspace(0, len(paths) - 1, n).astype(int)
        frames = []
        for i in idxs:
            img = cv2.imread(str(paths[i]))
            if img is None:
                return None
            frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        return _cap_frames(np.stack(frames))

    cap = cv2.VideoCapture(str(src))
    all_frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        all_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not all_frames:
        return None
    idxs = np.linspace(0, len(all_frames) - 1, min(n, len(all_frames))).astype(int)
    return _cap_frames(np.stack([all_frames[int(i)] for i in idxs]))


def _resolve_tasks(args: argparse.Namespace) -> list[str]:
    if args.tasks:
        return [t.strip() for t in args.tasks.split(",") if t.strip()]
    return ["fine_grained_action"] if args.variant == "fga" else TASKS


def _find_task_json(mvb_root: Path, task: str) -> Path | None:
    for cand in (mvb_root / f"json_{task}.json", mvb_root / "json" / f"{task}.json"):
        if cand.exists():
            return cand
    return None


def prepare_qwen(args: argparse.Namespace) -> None:
    common.ensure_repo_paths()
    from transformers import AutoProcessor
    from transformers.vision_utils import (
        get_vision_cu_seqlens,
        get_vision_interpolation_indices_and_weights,
        get_vision_position_ids,
    )

    from examples.auto.configuration_auto import AutoConfig
    from examples.qwen3_5.export.mm import make_position_calculator

    model_path = common.require_env("MODEL_PATH", args.model_path)
    mvb_root = Path(common.require_env("MVBENCH_ROOT", args.mvbench_root))
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    video_token_id = int(
        json.loads((Path(model_path) / "config.json").read_text())["video_token_id"]
    )
    full_cfg = AutoConfig.from_pretrained(model_path)
    vcfg = full_cfg.vision_config
    num_grid_per_side = int(vcfg.num_position_embeddings**0.5)
    merge = int(vcfg.spatial_merge_size)
    calculator = make_position_calculator(full_cfg)

    index = _build_index(mvb_root)
    n_frames = args.n_frames or 16
    args.out.mkdir(parents=True, exist_ok=True)
    manifest, metas, skipped = [], [], []
    gi = 0
    for task in _resolve_tasks(args):
        jf = _find_task_json(mvb_root, task)
        if jf is None:
            skipped.append({"task": task, "reason": "missing json"})
            continue
        samples = json.loads(jf.read_text())
        if args.limit > 0:
            samples = samples[: args.limit]
        n_ok = 0
        for si, s in enumerate(samples):
            vname = Path(s["video"]).name
            src = index.get(vname)
            if src is None:
                skipped.append({"task": task, "id": si, "reason": f"video {vname}"})
                continue
            frames = _sample_frames(src, n_frames)
            if frames is None:
                skipped.append({"task": task, "id": si, "reason": "decode"})
                continue
            cands = s["candidates"]
            ans = str(s["answer"]).strip()
            norm_cands = [str(c).strip() for c in cands]
            if ans not in norm_cands:
                skipped.append({"task": task, "id": si, "reason": "answer_mismatch"})
                continue
            letter = common.LETTERS[norm_cands.index(ans)]
            prompt = (
                s["question"]
                + "\n"
                + "\n".join(f"{common.LETTERS[i]}. {c}" for i, c in enumerate(cands))
                + "\nAnswer with the option's letter from the given choices directly."
            )
            text = processor.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "video", "video": frames},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            out = processor(text=[text], videos=[frames], return_tensors="pt")
            pv = out["pixel_values_videos"].to(torch.bfloat16)
            ids = out["input_ids"][0]
            mtt = out["mm_token_type_ids"][0].long()
            grid = out["video_grid_thw"].long()
            if int(grid[:, 0].sum()) > N_MAX:
                skipped.append({"task": task, "id": si, "reason": "N_over_N_max"})
                continue
            pads = (ids == video_token_id).nonzero().flatten()
            sigma_k = int(grid.prod(dim=1).sum() // (merge * merge))
            if pads.numel() != sigma_k or pv.shape[0] > SIGMA_K_MAX * 4 or sigma_k < 16:
                skipped.append({"task": task, "id": si, "reason": "pads/P/K"})
                continue
            s_total = int(ids.numel())
            if s_total > args.max_seq_len or s_total < 4:
                skipped.append({"task": task, "id": si, "reason": "budget"})
                continue
            positions, deltas = calculator.get_rope_index(
                ids.unsqueeze(0),
                mm_token_type_ids=mtt.unsqueeze(0),
                video_grid_thw=grid,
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
            cdir = args.out / "cases" / f"{gi:05d}"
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
                        "task": task,
                        "split": "validation",
                        "subject": task,
                        "question_type": "multiple-choice",
                        "video": vname,
                        "question": s["question"],
                        "options": cands,
                        "answer": letter,
                        "answer_text": ans,
                        "n_frames": int(frames.shape[0]),
                        "grid": grid.tolist(),
                        "s_total": s_total,
                        "sigma_k": sigma_k,
                    },
                    ensure_ascii=False,
                )
            )
            gi += 1
            n_ok += 1
        print(f"[mvbench-qwen] task {task}: {n_ok}/{len(samples)}", flush=True)
    (args.out / "manifest.txt").write_text("\n".join(manifest) + "\n")
    (args.out / "meta.jsonl").write_text("\n".join(metas) + "\n")
    (args.out / "skipped.json").write_text(json.dumps(skipped, indent=2) + "\n")
    print(
        f"[mvbench-qwen] done: {len(manifest)} cases, skipped {len(skipped)} "
        f"({dict(Counter(x['reason'].split()[0] for x in skipped))})"
    )


def prepare_gemma(args: argparse.Namespace) -> None:
    common.ensure_repo_paths()
    from PIL import Image
    from transformers import AutoProcessor

    from examples.gemma4.export import vision as ve

    model_path = common.require_env("MODEL_PATH", args.model_path)
    mvb_root = Path(common.require_env("MVBENCH_ROOT", args.mvbench_root))
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    image_token_id = int(
        json.loads((Path(model_path) / "config.json").read_text())["image_token_id"]
    )

    index = _build_index(mvb_root)
    n_frames = args.n_frames or 8
    if n_frames > 8:
        print(
            f"[mvbench-gemma] warning: n_frames={n_frames} exceeds default "
            "Gemma4 --scatter-n-max 8; ensure the PTE supports N>8",
            flush=True,
        )
    limit = 10 if args.limit < 0 else args.limit
    cases = args.out / "cases"
    cases.mkdir(parents=True, exist_ok=True)
    manifest, metas, skipped = [], [], []
    gi = 0
    for task in _resolve_tasks(args):
        jf = _find_task_json(mvb_root, task)
        if jf is None:
            skipped.append({"task": task, "reason": "missing json"})
            continue
        samples = json.loads(jf.read_text())
        if limit > 0:
            samples = samples[:limit]
        n_ok = 0
        for si, s in enumerate(samples):
            src = index.get(Path(s["video"]).name)
            if src is None:
                skipped.append({"task": task, "id": si, "reason": "missing_video"})
                continue
            frames = _sample_frames(src, n_frames)
            if frames is None:
                skipped.append({"task": task, "id": si, "reason": "decode"})
                continue
            cands = s["candidates"]
            ans = str(s["answer"]).strip()
            norm_cands = [str(c).strip() for c in cands]
            if ans not in norm_cands:
                skipped.append({"task": task, "id": si, "reason": "answer_mismatch"})
                continue
            letter = common.LETTERS[norm_cands.index(ans)]
            prompt = (
                s["question"]
                + "\n"
                + "\n".join(f"{common.LETTERS[i]}. {c}" for i, c in enumerate(cands))
                + "\nAnswer with the option's letter from the given choices directly."
            )
            content = [{"type": "image"}] * len(frames) + [
                {"type": "text", "text": prompt}
            ]
            images = [Image.fromarray(f) for f in frames]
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
                slots = [
                    ve.compute_slot_indices(posids[j : j + 1])
                    for j in range(len(frames))
                ]
            except ValueError as err:
                skipped.append({"task": task, "id": si, "reason": f"protocol: {err}"})
                continue
            k_counts = [int(sl.shape[0]) for sl in slots]
            sigma_k = sum(k_counts)
            pads = (ids == image_token_id).nonzero().flatten()
            if pads.numel() != sigma_k:
                skipped.append({"task": task, "id": si, "reason": "pads_mismatch"})
                continue
            s_total = int(ids.numel())
            if s_total > args.max_seq_len:
                skipped.append({"task": task, "id": si, "reason": "budget"})
                continue
            full_ids = ids.clone()
            full_ids[pads] = 0
            cdir = cases / f"{gi:05d}"
            cdir.mkdir(parents=True, exist_ok=True)
            for j in range(len(frames)):
                common.dump_f32(cdir / f"img{j}_pixels.bin", pv[j : j + 1])
                common.dump_i64(cdir / f"img{j}_posids.bin", posids[j : j + 1])
                common.dump_i64(cdir / f"img{j}_slots.bin", slots[j])
            common.dump_i64(cdir / "full_ids.bin", full_ids.unsqueeze(0))
            common.dump_i64(cdir / "pos.bin", pads.clone())
            common.dump_i64(
                cdir / "positions.bin",
                torch.arange(s_total, dtype=torch.long).unsqueeze(0),
            )
            manifest.append(
                f"{gi} {cdir} {len(frames)} {cdir}/full_ids.bin {cdir}/pos.bin "
                f"{cdir}/positions.bin {s_total}"
            )
            metas.append(
                json.dumps(
                    {
                        "id": gi,
                        "split": "validation",
                        "subject": task,
                        "question_type": "multiple-choice",
                        "answer": letter,
                        "options": cands,
                        "n_images": len(frames),
                        "k_counts": k_counts,
                        "s_total": s_total,
                    },
                    ensure_ascii=False,
                )
            )
            gi += 1
            n_ok += 1
        print(f"[mvbench-gemma] task {task}: {n_ok}/{len(samples)}", flush=True)
    (args.out / "manifest.txt").write_text("\n".join(manifest) + "\n")
    (args.out / "meta.jsonl").write_text("\n".join(metas) + "\n")
    (args.out / "skipped.json").write_text(json.dumps(skipped, indent=2))
    print(
        f"[mvbench-gemma] done: {len(manifest)} cases, skipped {len(skipped)} "
        f"({dict(Counter(x['reason'].split()[0] for x in skipped))})"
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
            label="MVBench",
            random_fallback=args.random_fallback,
            out_stream=fh,
        )
    with (work_dir / "score_pte.txt").open("w", encoding="utf-8") as fh:
        common.run_mc_score(
            pte_file,
            meta,
            model_path,
            label="MVBench",
            compare_path=eager_file,
            random_fallback=args.random_fallback,
            out_stream=fh,
        )
    print((work_dir / "score_pte.txt").read_text(), end="")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="MVBench videos + json -> bins + manifest")
    p.add_argument("--model", choices=("qwen", "gemma"), required=True)
    p.add_argument("--variant", choices=("full", "fga"), default="full")
    p.add_argument("--tasks", default="", help="comma-separated task list override")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model-path", default="")
    p.add_argument("--mvbench-root", default="")
    p.add_argument(
        "--limit",
        type=int,
        default=-1,
        help="per-task sample cap (default 0/all for qwen, 10 for gemma; 0=unlimited)",
    )
    p.add_argument(
        "--n-frames", type=int, default=0, help="default 16 (qwen) / 8 (gemma)"
    )
    p.add_argument("--max-seq-len", type=int, default=0)

    e = sub.add_parser("eager", help="NPU eager video reference")
    e.add_argument("--model", choices=("qwen", "gemma"), required=True)
    e.add_argument("--manifest", type=Path, required=True)
    e.add_argument("--model-path", default="")
    e.add_argument("--max-steps", type=int, default=64)
    e.add_argument("--max-seq-len", type=int, default=0)
    e.add_argument("--device", default="npu:0")

    s = sub.add_parser("score", help="Score MVBench MM_BATCH_TOKENS output")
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
    r.add_argument("--namespace", default=os.environ.get("NS", "mv-eval"))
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
            label="MVBench",
            compare_path=args.compare,
            split=args.split,
            random_fallback=args.random_fallback,
        )
    else:
        run_all(args)


if __name__ == "__main__":
    main()
