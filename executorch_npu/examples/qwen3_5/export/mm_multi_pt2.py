# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Qwen3.5 multi-image/video export entry (REQ-MM-04/05).

Exports the formal dynamic-N multimodal chain, joint-compilable via the
existing mm_pte.py (same PT2 file names, single PTE):

  vision_encode : packed N-segment contract - pixel_values [P,C] (dynamic
                  P), host metadata (interp_indices/weights/position_ids),
                  fixed-length cu_seqlens [N_max+1], host-built block-
                  diagonal seg_mask [P,P]. One artifact covers all N<=N_max.
  mm_prefill    : scatter dynamic-N fusion - full_ids [1,S] (image slots =
                  pad id), pos [SigmaK], feats [SigmaK,hidden], M-RoPE
                  positions [3,1,S], causal mask. Input count independent
                  of N; one artifact covers all N<=N_max.
  mm_decode     : text decode contract reused unchanged.

Host case construction follows A1/A2 (design doc multi_image_video.md
§2.2): grid rows -> per-image patch counts, cu_seqlens padded to fixed
length (tail repeats last boundary), layout ids carry IMAGE_TOKEN blocks
for the official get_rope_index position calculator, scatter full_ids
carry pad ids at image slots.

Modes: default (cpu) exports PT2s + deterministic bins; --device npu:0
runs parity gates with real numerics and re-dumps bins + replay spec:
  G-seg   packed N=2 vs per-image concat       (cosine >= 0.999, bitwise rep)
  G-degen N=1 packed vs single-image path      (bitwise - hard compat gate)
  G-scat  scatter prefill vs direct reference  (bitwise)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch


def _random_text_ids(
    shape, vocab_size: int, image_token_id: int, generator
) -> torch.Tensor:
    ids = torch.randint(1, vocab_size, shape, generator=generator)
    ids[ids == image_token_id] = 1
    return ids


def pad_cu(cu: torch.Tensor, n_max: int) -> torch.Tensor:
    """Fixed-length [n_max+1] cu_seqlens; tail repeats the last boundary."""
    cu = cu.to(torch.int32).flatten()
    pad = cu[-1:].repeat(n_max + 1 - cu.numel())
    return torch.cat([cu, pad])


# SUR-MV-2: masks/constants are always host-built (in-graph fill-type
# construction mis-lowers: measured cosine 0.956 at the trace shape) — see
# docs/design/multimodal/multi_image_video.md §2.3.
def build_seg_mask(
    cu: torch.Tensor, n_patches: int, dtype=torch.bfloat16
) -> torch.Tensor:
    """Host-built additive block-diagonal mask [P,P] (A2; legal host data).

    bucketize(right=True) semantics: position p belongs to segment i when
    cu[i] <= p < cu[i+1]; padded tail boundaries map trailing positions to
    the last real segment (never exercised: P == last real boundary).
    """
    cu = cu.to(torch.long).flatten()
    positions = torch.arange(n_patches)
    seg = torch.bucketize(positions, cu[1:], right=True)
    cross = seg[:, None] != seg[None, :]
    return torch.zeros((n_patches, n_patches), dtype=dtype).masked_fill(
        cross, torch.finfo(dtype).min
    )


def build_case(
    grids: list[tuple[int, int, int]],
    text_lens: list[int],
    vocab_size: int,
    image_token_id: int,
    pad_token_id: int,
    seed: int,
):
    """Host A1/A2 for a synthetic N-image case.

    grids: per-image (t,h,w) patch grids (t=1). text_lens: N+1 text segment
    lengths. Returns layout ids (IMAGE_TOKEN blocks, for get_rope_index),
    scatter full_ids (pad blocks), pos, per-image patch counts and K counts.
    """
    generator = torch.Generator().manual_seed(seed)
    p_counts = [t * h * w for t, h, w in grids]
    k_counts = [p // 4 for p in p_counts]
    id_blocks = []
    for i, (t, h, w) in enumerate(grids):
        id_blocks.append(
            _random_text_ids((1, text_lens[i]), vocab_size, image_token_id, generator)
        )
        id_blocks.append(torch.full((1, k_counts[i]), image_token_id, dtype=torch.long))
    id_blocks.append(
        _random_text_ids((1, text_lens[-1]), vocab_size, image_token_id, generator)
    )
    layout_ids = torch.cat(id_blocks, dim=1)
    s_total = layout_ids.shape[1]
    # scatter full_ids: image slots carry pad id (embeddings overwritten)
    full_ids = layout_ids.clone()
    full_ids[layout_ids == image_token_id] = pad_token_id
    pos_blocks = []
    off = 0
    row = 0
    for i, k in enumerate(k_counts):
        off += text_lens[i]
        pos_blocks.append(torch.arange(off, off + k, dtype=torch.long))
        off += k
        row += k
    pos = torch.cat(pos_blocks)
    mm_token_type_ids = (layout_ids == image_token_id).long()
    return {
        "layout_ids": layout_ids,
        "full_ids": full_ids,
        "pos": pos,
        "mm_token_type_ids": mm_token_type_ids,
        "p_counts": p_counts,
        "k_counts": k_counts,
        "s_total": s_total,
        "sigma_k": sum(k_counts),
        "grid": torch.tensor(grids, dtype=torch.long),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path(
            os.environ.get("MODEL_PATH", "/mnt/workspace/models/Qwen3.5-0.8B")
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default=os.environ.get("DEVICE", "cpu"))
    parser.add_argument("--max-seq-len", type=int, default=5120)
    parser.add_argument(
        "--n-max",
        type=int,
        default=8,
        help="capacity bound: cu_seqlens fixed length N_max+1, grid rows N_max",
    )
    parser.add_argument(
        "--skip-export",
        action="store_true",
        help="run parity gates and dump reference bins only (no PT2 export)",
    )
    args = parser.parse_args()

    from examples.auto import AutoConfig
    from examples.common.export import dump_tensors, save_pt2
    from examples.qwen3_5.export import vision as ve
    from examples.qwen3_5.export.adapter import build_causal_mask, create_cache
    from examples.qwen3_5.export.mm import (
        compute_decode_positions,
        compute_prefill_positions,
        load_qwen_text_model,
        make_position_calculator,
        MmDecodeWrapper,
        MmPrefillWrapper,
        ScatterMmPrefillWrapper,
    )

    device = torch.device(args.device)
    if device.type == "npu":
        import torch_npu  # noqa: F401

        torch.npu.set_device(device)
    if not args.skip_export and device.type != "cpu":
        raise SystemExit(
            "PT2 export must run on CPU; pass --skip-export with --device npu:* for parity gates"
        )
    dtype = torch.bfloat16
    args.output_dir.mkdir(parents=True, exist_ok=True)
    timings: dict = {}
    started = time.perf_counter()

    full_config = AutoConfig.from_pretrained(str(args.model_path))
    image_token_id = full_config.image_token_id
    pad_token_id = full_config.get_text_config(decoder=True).pad_token_id
    if pad_token_id is None:
        # Qwen3.5 has no pad token id; image-slot filler ids are don't-care
        # (scatter overwrites their embeddings) - use the image token itself.
        pad_token_id = image_token_id
    vocab_size = full_config.get_text_config(decoder=True).vocab_size
    patch_dim = ve.VISION_PATCH_DIM

    # ---- vision tower with segmented surgery (SUR-MV-1) ----
    visual = ve.load_vision_model(args.model_path, surgery=False).to(dtype)
    ve.apply_vision_multiimg_surgery(visual)
    visual = visual.to(device).eval()
    from examples.qwen3_5.export.vision import SegmentedVisionWrapper

    vision_wrapper = SegmentedVisionWrapper(visual, grid_rows=args.n_max).eval()

    # ---- cases: trace (generic interior sizes) + runtime gates/bins ----
    trace_case = build_case(
        [(1, 20, 16)], [97, 103], vocab_size, image_token_id, pad_token_id, 999
    )  # K=80, P=320, S=280 - interior generic values
    case1 = build_case(
        [(1, 28, 28)], [23, 31], vocab_size, image_token_id, pad_token_id, 11
    )  # N=1 degeneration (K=196)
    case2 = build_case(
        [(1, 28, 28), (1, 14, 28)],
        [19, 27, 33],
        vocab_size,
        image_token_id,
        pad_token_id,
        22,
    )  # N=2 (K=196+98)
    case3 = build_case(
        [(1, 28, 28), (1, 20, 16), (1, 14, 28)],
        [17, 21, 25, 29],
        vocab_size,
        image_token_id,
        pad_token_id,
        33,
    )  # N=3
    cases = {"n1": case1, "n2": case2, "n3": case3}

    def vision_inputs(case, pixels):
        md = ve.precompute_grid_metadata(visual, case["grid"])
        cu = pad_cu(md["cu_seqlens"], args.n_max)
        seg_mask = build_seg_mask(md["cu_seqlens"], pixels.shape[0], dtype)
        return (
            {
                "pixel_values": pixels,
                "interp_indices": md["interp_indices"],
                "interp_weights": md["interp_weights"],
                "position_ids": md["position_ids"],
                "cu_seqlens": cu,
                "seg_mask": seg_mask,
            },
            md,
            cu,
            seg_mask,
        )

    def case_pixels(case, seed):
        g = torch.Generator().manual_seed(seed)
        return torch.randn((sum(case["p_counts"]), patch_dim), dtype=dtype, generator=g)

    # ---- text model + wrappers ----
    model = load_qwen_text_model(args.model_path, dtype, device)
    calculator = make_position_calculator(full_config)
    scatter_wrapper = ScatterMmPrefillWrapper(
        model,
        create_cache(
            model.config, max_seq_len=args.max_seq_len, device=device, dtype=dtype
        ),
    ).eval()
    concat_wrapper = MmPrefillWrapper(
        model,
        create_cache(
            model.config, max_seq_len=args.max_seq_len, device=device, dtype=dtype
        ),
    ).eval()
    decode_wrapper = MmDecodeWrapper(
        model,
        create_cache(
            model.config,
            max_seq_len=args.max_seq_len,
            device=device,
            dtype=dtype,
            decode=True,
        ),
    ).eval()
    timings["model_load_s"] = time.perf_counter() - started

    # trace case 的 host 布局（positions/mask）——导出用，CPU 上纯 host 计算
    trace_case["pixels"] = case_pixels(trace_case, seed=1234)
    t_v, _, _, _ = vision_inputs(trace_case, trace_case["pixels"])
    trace_case["v_in"] = t_v
    trace_case["positions"], trace_case["rope_deltas"] = compute_prefill_positions(
        calculator,
        trace_case["layout_ids"],
        trace_case["mm_token_type_ids"],
        trace_case["grid"],
    )

    text_eager = device.type != "cpu"
    expected: dict[str, dict] = {}
    for name, case in cases.items():
        pixels = case_pixels(case, seed={"n1": 101, "n2": 202, "n3": 303}[name])
        v_in, md, cu, seg_mask = vision_inputs(case, pixels)
        positions, rope_deltas = compute_prefill_positions(
            calculator,
            case["layout_ids"],
            case["mm_token_type_ids"],
            case["grid"],
        )
        full_mask = build_causal_mask(
            case["s_total"], args.max_seq_len, device=torch.device("cpu"), dtype=dtype
        )
        case["positions"] = positions
        case["rope_deltas"] = rope_deltas
        case["full_mask"] = full_mask
        case["pixels"] = pixels
        case["v_in"] = v_in
        if not text_eager:
            continue
        # 每 case 独立 cache：请求彼此独立，prefill 必须从全新状态出发。
        # Qwen3.5 的 linear_attention（GDN）层带循环状态，共享 cache 会让
        # 后一 case 的 eager 参照被前一 case 残留状态污染（编译产物每次
        # prefill 从新状态开始，参照必须同语义）。
        case_wrapper = ScatterMmPrefillWrapper(
            model,
            create_cache(
                model.config,
                max_seq_len=args.max_seq_len,
                device=device,
                dtype=dtype,
            ),
        ).eval()
        with torch.no_grad():
            feats = vision_wrapper(**{k: v.to(device) for k, v in v_in.items()})
            logits = case_wrapper(
                case["full_ids"].to(device),
                case["pos"].to(device),
                feats,
                positions.to(device),
                full_mask.to(device),
            )
        expected[name] = {"feats": feats, "logits": logits}

    if text_eager:
        # G-seg: packed N=2 vs per-image invocation (concat of per-image feats)
        c2 = cases["n2"]
        per_img = []
        with torch.no_grad():
            for i, grid_row in enumerate(c2["grid"]):
                one = build_case(
                    [tuple(grid_row.tolist())],
                    [1, 1],
                    vocab_size,
                    image_token_id,
                    pad_token_id,
                    55 + i,
                )
                # per-image pixels: slice the packed case pixels
                start = sum(c2["p_counts"][:i])
                pix_i = c2["pixels"][start : start + c2["p_counts"][i]]
                v_in_i, _, _, _ = vision_inputs(one, pix_i)
                per_img.append(
                    vision_wrapper(**{k: v.to(device) for k, v in v_in_i.items()})
                )
        cat_feats = torch.cat(per_img, dim=0)
        seg_bitwise = torch.equal(cat_feats, expected["n2"]["feats"])
        seg_cos = torch.nn.functional.cosine_similarity(
            cat_feats.float().flatten(),
            expected["n2"]["feats"].float().flatten(),
            dim=0,
        ).item()
        print(
            f"[G-seg] packed-vs-perimg N=2: bitwise={seg_bitwise} cosine={seg_cos:.8f}"
        )
        if seg_cos < 0.999:
            raise SystemExit("G-seg failed")

        # G-degen: N=1 packed vs single-image surgery path (bitwise hard gate)
        # 对照 = 已交付单图路径：StaticFullVisionAttention 手术 +
        # VisionEncodeWrapper（448 固定网格，元数据烘为 buffer）；case1
        # 网格 (1,28,28) 与其一致。
        single_visual = (
            ve.load_vision_model(args.model_path, surgery=True)
            .to(dtype)
            .to(device)
            .eval()
        )
        c1 = cases["n1"]
        single_wrapper = ve.VisionEncodeWrapper(single_visual).eval().to(device)
        with torch.no_grad():
            single_feats = single_wrapper(c1["pixels"].to(device))
        degen = torch.equal(single_feats, expected["n1"]["feats"])
        print(f"[G-degen] N=1 packed-vs-single-image: bitwise={degen}")
        if not degen:
            cos = torch.nn.functional.cosine_similarity(
                single_feats.float().flatten(),
                expected["n1"]["feats"].float().flatten(),
                dim=0,
            ).item()
            print(f"[G-degen] cosine={cos:.8f} (bitwise required by design)")
            raise SystemExit("G-degen failed")

        # G-scat: scatter prefill vs concat wrapper at N=1 (bitwise)
        c1 = cases["n1"]
        s1_len = int(c1["pos"][0].item())
        before = c1["full_ids"][:, :s1_len]
        after = c1["full_ids"][:, s1_len + c1["sigma_k"] :]
        with torch.no_grad():
            concat_logits = concat_wrapper(
                before.to(device),
                expected["n1"]["feats"],
                after.to(device),
                c1["positions"].to(device),
                c1["full_mask"].to(device),
            )
        scat = torch.equal(concat_logits, expected["n1"]["logits"])
        print(f"[G-scat] scatter-vs-concat N=1: bitwise={scat}")
        if not scat:
            raise SystemExit("G-scat failed")

    # ---- exports (CPU fake-tensor stage) ----
    k_max_total = (args.max_seq_len - 3) // 1  # capacity: SigmaK < max_seq
    k_max_total = min(k_max_total, 4096)
    if not args.skip_export:
        k_dim = torch.export.Dim("num_image_tokens", min=16, max=k_max_total)
        p_dim = 4 * k_dim
        t_in = trace_case
        t_v = t_in["v_in"]
        save_pt2(
            vision_wrapper,
            {k: v for k, v in t_v.items()},
            args.output_dir / "vision_encode.pt2",
            {
                "pixel_values": {0: p_dim},
                "interp_indices": {0: p_dim},
                "interp_weights": {0: p_dim},
                "position_ids": {0: p_dim},
                "cu_seqlens": None,
                "seg_mask": {0: p_dim, 1: p_dim},
            },
            timings=timings.setdefault("vision_encode", {}),
        )

        s_dim = torch.export.Dim(
            "seq_total", min=4, max=args.max_seq_len
        )  # 图内 guard 要求 S>=4
        k_dim_s = torch.export.Dim("sigma_k", min=2, max=k_max_total)
        save_pt2(
            scatter_wrapper,
            {
                "full_ids": t_in["full_ids"],
                "pos": t_in["pos"],
                "image_embeds": torch.randn(
                    (t_in["sigma_k"], model.get_input_embeddings().weight.shape[1]),
                    dtype=dtype,
                    generator=torch.Generator().manual_seed(5),
                ),
                "positions": t_in["positions"],
                "full_mask": build_causal_mask(
                    t_in["s_total"],
                    args.max_seq_len,
                    device=torch.device("cpu"),
                    dtype=dtype,
                ),
            },
            args.output_dir / "mm_prefill.pt2",
            {
                "full_ids": {1: s_dim},
                "pos": {0: k_dim_s},
                "image_embeds": {0: k_dim_s},
                "positions": {2: s_dim},
                "full_mask": {2: s_dim},
            },
            timings=timings.setdefault("mm_prefill", {}),
        )

        decode_token = _random_text_ids(
            (1, 1), vocab_size, image_token_id, torch.Generator().manual_seed(3)
        )
        decode_cache_position = torch.tensor([t_in["s_total"]], dtype=torch.long)
        decode_positions = compute_decode_positions(
            t_in["rope_deltas"], t_in["s_total"]
        )
        save_pt2(
            decode_wrapper,
            {
                "input_ids": decode_token,
                "cache_position": decode_cache_position,
                "positions": decode_positions,
            },
            args.output_dir / "mm_decode.pt2",
            None,
            timings=timings.setdefault("mm_decode", {}),
        )

    # ---- bins + replay spec (device numerics when available) ----
    bins = args.output_dir / "bins"
    bins.mkdir(exist_ok=True)
    spec = []
    for name, case in cases.items():
        v_in = case["v_in"]
        dump_tensors(
            bins,
            {
                f"{name}_pixels.bin": case["pixels"],
                f"{name}_ii.bin": v_in["interp_indices"],
                f"{name}_iw.bin": v_in["interp_weights"],
                f"{name}_pid.bin": v_in["position_ids"],
                f"{name}_cu.bin": v_in["cu_seqlens"],
                f"{name}_segmask.bin": v_in["seg_mask"],
                f"{name}_full_ids.bin": case["full_ids"],
                f"{name}_pos.bin": case["pos"],
                f"{name}_positions.bin": case["positions"],
                f"{name}_full_mask.bin": case["full_mask"],
                f"{name}_feats_expected.bin": expected[name]["feats"]
                if name in expected
                else None,
                f"{name}_logits_expected.bin": expected[name]["logits"]
                if name in expected
                else None,
            },
        )
        if name in expected:
            p_n = case["pixels"].shape[0]
            spec += [
                "step vision_encode",
                f"in {bins}/{name}_pixels.bin bf16 {p_n},{patch_dim}",
                f"in {bins}/{name}_ii.bin i64 {p_n},4",
                f"in {bins}/{name}_iw.bin f32 {p_n},4",
                f"in {bins}/{name}_pid.bin i64 {p_n},2",
                f"in {bins}/{name}_cu.bin i32 {args.n_max + 1}",
                f"in {bins}/{name}_segmask.bin bf16 {p_n},{p_n}",
                f"expect {bins}/{name}_feats_expected.bin",
                "tagout feats",
                "step mm_prefill",
                f"in {bins}/{name}_full_ids.bin i64 1,{case['s_total']}",
                f"in {bins}/{name}_pos.bin i64 {case['sigma_k']}",
                "in @feats",
                f"in {bins}/{name}_positions.bin i64 3,1,{case['s_total']}",
                f"in {bins}/{name}_full_mask.bin bf16 1,1,{case['s_total']},{args.max_seq_len}",
                f"expect {bins}/{name}_logits_expected.bin",
                "argmax",
            ]
    if spec:
        (bins / "replay.spec").write_text("\n".join(spec) + "\n")

    (args.output_dir / "mm_pt2_summary.json").write_text(
        json.dumps(
            {
                "contract": "qwen3_5",
                "chain": "multi",
                "methods": {
                    "vision_encode": {
                        "pt2": "vision_encode.pt2",
                        "role": "inference",
                    },
                    "mm_prefill": {"pt2": "mm_prefill.pt2", "role": "prefill"},
                    "mm_decode": {"pt2": "mm_decode.pt2", "role": "decode"},
                },
                "externals": {"gdn_proto": "libchunk_gdn_proto.so"},
                "model_path": str(args.model_path),
                "n_max": args.n_max,
                "max_seq_len": args.max_seq_len,
                "k_max_total": k_max_total,
                "trace": {
                    "grid": trace_case["grid"].tolist(),
                    "s_total": trace_case["s_total"],
                    "sigma_k": trace_case["sigma_k"],
                },
                "cases": {
                    n: {
                        "s_total": c["s_total"],
                        "sigma_k": c["sigma_k"],
                        "grids": c["grid"].tolist(),
                    }
                    for n, c in cases.items()
                },
                "timings": timings,
            },
            indent=2,
        )
    )
    print(f"[done] multi-image export -> {args.output_dir}")


if __name__ == "__main__":
    main()
