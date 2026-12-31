#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Build a slim draft_s3.omc + private SubGraph overlay bound to an existing shared weight_0.weight."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
from functools import partial
from pathlib import Path

import numpy as np


def _resolve_provider_paths(providers_dir: Path, extra_opp: list[Path]) -> list[Path]:
    extra_by_name = {p.name: p for p in extra_opp}
    manifest = providers_dir / "providers.json"
    if manifest.is_file():
        provider_paths = [
            extra_by_name.get(Path(item).name, providers_dir / item)
            for item in json.loads(manifest.read_text(encoding="utf-8"))
        ]
    else:
        by_name: dict[str, Path] = {}
        for proto_dir in sorted(providers_dir.rglob("op_proto")):
            if proto_dir.is_dir():
                vendor = proto_dir.parent
                by_name[vendor.name] = extra_by_name.get(vendor.name, vendor)
        provider_paths = [by_name[name] for name in sorted(by_name)]
    existing_names = {p.name for p in provider_paths}
    for p in extra_opp:
        if p.name not in existing_names:
            provider_paths.append(p)
    return provider_paths


def _audit_omc(omc_path: Path, pkg_dir: Path, schema_dir: Path) -> dict:
    sys.path.insert(0, str(schema_dir))
    import ge_ir_pb2

    raw = omc_path.read_bytes()
    aicpu = raw.count(b"aicpu_tf_kernel")
    libcpu = raw.count(b"libcpu_kernels.so")
    elfs = raw.count(b"\x7fELF")
    if aicpu != 0 or libcpu != 0 or elfs == 0:
        raise RuntimeError(
            f"Audit failed for {omc_path}: aicpu={aicpu} libcpu={libcpu} elfs={elfs}"
        )
    (num,) = struct.unpack_from("<I", raw, 256)
    base = 260 + num * 12
    p0 = None
    for i in range(num):
        pt, po, ps = struct.unpack_from("<III", raw, 260 + i * 12)
        if pt == 0:
            p0 = raw[base + po : base + po + ps]
    md = ge_ir_pb2.ModelDef()
    md.ParseFromString(p0)
    gop = next(op for op in md.graph[0].op if op.type == "GraphOp")
    sg_name = gop.attr["subgraph_name"].s.decode()
    sg_path = pkg_dir / "weight" / f"{sg_name}.weight"
    sg_bytes = sg_path.read_bytes()
    op_counts: dict[str, int] = {}
    for op in md.graph[1].op:
        if op.type in ("FileConstant", "Data", "Const", "NetOutput"):
            continue
        op_counts[op.type] = op_counts.get(op.type, 0) + 1
    return {
        "omc": str(omc_path),
        "omc_bytes": len(raw),
        "omc_sha256": hashlib.sha256(raw).hexdigest(),
        "elfs": elfs,
        "aicpu": aicpu,
        "libcpu": libcpu,
        "sg_name": sg_path.name,
        "sg_path": str(sg_path),
        "sg_bytes": len(sg_bytes),
        "sg_sha256": hashlib.sha256(sg_bytes).hexdigest(),
        "share_offset": gop.attr["graphop_special_share_weight_offset"].i,
        "share_size": gop.attr["graphop_special_share_weight_size"].i,
        "total_weight_size": gop.attr["graphop_weight_size"].i,
        "op_counts": dict(sorted(op_counts.items(), key=lambda kv: -kv[1])),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-root", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--from-g128", type=Path, required=True)
    ap.add_argument("--providers", type=Path, required=True)
    ap.add_argument("--extra-opp", type=Path, action="append", default=[])
    ap.add_argument("--compiler", type=Path, required=True)
    ap.add_argument("--cann-env", type=Path, required=True)
    ap.add_argument("--shared-layout", type=Path, required=True)
    ap.add_argument("--shared-bank", type=Path, default=None)
    ap.add_argument("--shared-size", type=int, default=None)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--package-dir", type=Path, required=True)
    ap.add_argument("--context", type=int, default=262144)
    ap.add_argument("--head-mode", choices=("w4g128", "w8a8", "fp16"), default="w4g128")
    ap.add_argument("--proj-mode", choices=("w8a8", "w4g128", "fp16"), default="w8a8")
    ap.add_argument(
        "--qsa-mode",
        choices=("w8a8_all", "w4g128_all", "default"),
        default="w8a8_all",
    )
    ap.add_argument("--mtp-expert-group", type=int, default=128)
    ap.add_argument("--shortlist", type=Path, default=None)
    ap.add_argument("--shortlist-size", type=int, default=None)
    ap.add_argument("--tokenizer", type=Path, default=None)
    ap.add_argument(
        "--lut12", action="store_true", help="Enable QWEN4_DRAFT_FP16_LUT12=1"
    )
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()

    model_root = args.model_root.resolve()
    sys.path.insert(0, str(model_root))
    sys.path.insert(0, str(model_root / "graph"))

    os.environ["QWEN4_DRAFT_FP16_LUT12"] = "1" if args.lut12 else "0"

    from build_qwen4_single_omc import (
        load_shortlist,
        resolve_tokenizer_path,
    )
    from compiler.epair_air import AirPackage, CompileConfig
    from mtp_draft_graph import build_draft_s3_epair
    from mtp_input_graph import NativeMtpInput
    from native_graph import epair_metadata, graph_writer
    from output_head_graph import TextReadout, vocab_range_token_ids
    from qsa_layer_graph import QsaAttention
    from routed_moe_graph import RoutedMoe
    from w4a8_graph import G128Checkpoint, load_packers

    checkpoint = G128Checkpoint(args.from_g128)
    cfg = checkpoint.config["text_config"]
    vocab_size = int(cfg["vocab_size"])

    if args.shortlist is not None:
        shortlist_ids = load_shortlist(args.shortlist, vocab_size)
    elif args.shortlist_size is not None:
        from generate_weights import _extract_special_ids, build_mtp_shortlist

        tok_path = resolve_tokenizer_path(args.tokenizer, args.checkpoint)
        extra_ids = set(_extract_special_ids(checkpoint.config)) | {248044, 248046}
        shortlist_ids = build_mtp_shortlist(
            tok_path,
            size=args.shortlist_size,
            vocab_size=vocab_size,
            extra_ids=extra_ids,
        ).tolist()
    else:
        shortlist_ids = vocab_range_token_ids(
            vocab_size, 16384, vocab_size - 512, mid_start=94208, mid_end=126976
        )

    ops_dir = model_root / "fused_ops"
    writer_fn, archive = graph_writer(ops_dir), epair_metadata()
    quantize, pack = load_packers(ops_dir)

    provider_paths = _resolve_provider_paths(args.providers, args.extra_opp)

    if args.output.exists():
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True)
    if args.package_dir.exists():
        shutil.rmtree(args.package_dir)

    config = CompileConfig(args.compiler, args.cann_env, provider_paths, None)
    air_pkg = AirPackage(
        args.package_dir,
        config,
        bank=args.shared_bank,
        index=args.shared_layout,
        bank_size=args.shared_size,
    )
    writer = partial(writer_fn, bank=air_pkg)

    draft_proj = NativeMtpInput(checkpoint, quantize, pack, proj_mode=args.proj_mode)
    draft_qsa = QsaAttention(
        checkpoint,
        0,
        quantize,
        pack,
        draft=True,
        slim_qo_w8a8=(args.qsa_mode == "default"),
        draft_proj_mode=args.qsa_mode,
    )
    draft_readout = TextReadout(
        checkpoint,
        quantize,
        pack,
        subset=shortlist_ids,
        slim_w4g128=(args.head_mode == "w4g128"),
        slim_w8a8=(args.head_mode == "w8a8"),
    )
    dmoe = RoutedMoe(
        checkpoint,
        args.from_g128,
        quantize,
        pack,
        prefix="mtp.layers.0.",
        mtp_expert_group=args.mtp_expert_group,
    )

    ep_s3 = build_draft_s3_epair(
        args.output / "draft_s3",
        writer=writer,
        archive=archive,
        checkpoint=checkpoint,
        vocab=vocab_size,
        shortlist_ids=shortlist_ids,
        draft_proj=draft_proj,
        draft_qsa=draft_qsa,
        dmoe=dmoe,
        draft_readout=draft_readout,
        prefix_end=0,
        tail_start=0,
        mid_start=0,
        mid_end=0,
        compact_idx=False,
        k8v8_inplace=True,
        fuse_hc_narrow=True,
        capacity=args.context,
    )
    air_pkg.compile("draft_s3", 1, ep_s3, args.output / "atc_draft_s3")
    air_pkg.finish()

    np.asarray(shortlist_ids, dtype="<i4").tofile(
        args.package_dir / "mtp_shortlist_ids.bin"
    )
    report = _audit_omc(
        args.package_dir / "draft_s3.omc",
        args.package_dir,
        model_root / "compiler" / "schema",
    )
    report["shortlist_len"] = len(shortlist_ids)
    report["head_mode"] = args.head_mode
    report["proj_mode"] = args.proj_mode
    report["qsa_mode"] = args.qsa_mode
    report["lut12"] = bool(args.lut12)
    (args.package_dir / "audit.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
