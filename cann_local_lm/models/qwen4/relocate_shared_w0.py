#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Relocate Qwen4 MTP3 and optional extra prefill .omc graphs against prefill's weight_0.weight.

All output .omc files share ONE byte-identical weight/weight_0.weight, with 4096-aligned
private SubGraph_*.weight banks and full link_tasks variable_weight_pointers relocation.
"""

from __future__ import annotations

from argparse import ArgumentParser
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import shutil
import struct
import sys


def build_shared_index(
    prefill_shared_path: Path, prefill_shared_consts: list[dict], mapped, aligned_ranges
):
    index: dict[tuple[int, bytes], int] = {}
    with ExitStack() as stack:
        sbank = mapped(prefill_shared_path, stack)
        for start, stop in aligned_ranges(len(sbank), prefill_shared_consts):
            with memoryview(sbank)[start:stop] as span:
                key = (len(span), sha256(span).digest())
                index.setdefault(key, start)
    return index, prefill_shared_path.stat().st_size


def relocate_against_shared(
    src_atc: Path,
    out_omc_name: str,
    out_pkg: Path,
    out_wdir: Path,
    shared_index: dict[tuple[int, bytes], int],
    shared_size: int,
    *,
    load,
    aligned_ranges,
    link_tasks,
    plan,
    partition,
    mapped,
    verify_extents,
    Relocations,
    Segment,
) -> dict:
    d_omc = src_atc / "model.omc"
    d_wdir = src_atc / "weight"
    d_comb = d_wdir / "delegate_graph_weight_combined"
    d_priv = next(d_wdir.glob("SubGraph_*.weight"))
    d_shar = d_wdir / "weight_0.weight"

    d_plan = plan(d_omc, d_comb, d_priv, d_shar)
    if d_plan["missing_constants"]:
        raise RuntimeError(
            f"Unmapped {out_omc_name} constants: {d_plan['missing_constants'][:8]}"
        )
    d_priv_consts = [e for e in d_plan["constants"].values() if e["bank"] == "private"]
    d_shar_consts = [e for e in d_plan["constants"].values() if e["bank"] == "shared"]

    priv_raw_map: list[tuple[int, int, str, int]] = []
    shar_raw_map: list[tuple[int, int, str, int]] = []
    out_d_priv = out_wdir / d_priv.name
    reused_bytes = 0
    private_bytes = 0

    with ExitStack() as stack, out_d_priv.open("wb") as stream:
        d_pbank = mapped(d_priv, stack)
        d_sbank = mapped(d_shar, stack)
        for src_bank, raw_map, consts in (
            (d_pbank, priv_raw_map, d_priv_consts),
            (d_sbank, shar_raw_map, d_shar_consts),
        ):
            for start, stop in aligned_ranges(len(src_bank), consts):
                with memoryview(src_bank)[start:stop] as span:
                    key = (len(span), sha256(span).digest())
                    hit = shared_index.get(key)
                    if hit is not None:
                        raw_map.append((start, stop, "shared", hit))
                        reused_bytes += len(span)
                    else:
                        off = stream.tell()
                        stream.write(span)
                        raw_map.append((start, stop, "private", off))
                        private_bytes += len(span)
        new_priv_size = stream.tell()
        # Page-align private bank size (4096 B) so LoadSpecialShareWeightOnClient
        # mmap(base + graphop_special_share_weight_offset) succeeds without MAP_FAILED.
        pad = (-new_priv_size) % 4096
        if pad:
            stream.write(b"\x00" * pad)
            new_priv_size += pad
    out_d_priv.chmod(0o644)
    assert new_priv_size == private_bytes + pad and new_priv_size % 4096 == 0

    priv_map = [
        (s, e, off if kind == "private" else new_priv_size + off)
        for s, e, kind, off in priv_raw_map
    ]
    shar_map = [
        (s, e, off if kind == "private" else new_priv_size + off)
        for s, e, kind, off in shar_raw_map
    ]
    reloc = Relocations(priv_map, shar_map)

    model, parts = load(d_omc)
    image = d_omc.read_bytes()
    assert image[:4] == b"IMOD" and image[82] == 4
    outer, inner = model.graph
    (op,) = [n for n in outer.op if n.type == "GraphOp"]
    old_priv_size = d_priv.stat().st_size
    old_shar_size = d_shar.stat().st_size
    verify_extents(op, old_priv_size, old_shar_size)

    tasks = partition(image, parts, 2)
    assert len(tasks) == op.attr["graphop_task_size"].i
    linked, report, _ = link_tasks(
        tasks,
        model.attr["task_gen_weight_addr"].i,
        model.attr["task_gen_variable_addr"].i,
        Segment(d_priv, 0, old_priv_size),
        Segment(d_shar, 0, old_shar_size),
        new_priv_size + shared_size,
        inner,
        d_plan["variable_resolutions"],
        reloc,
    )

    op.attr["graphop_task_size"].i = len(linked)
    op.attr["graphop_weight_size"].i = new_priv_size + shared_size
    op.attr["graphop_special_share_weight_offset"].i = new_priv_size
    op.attr["graphop_special_share_weight_size"].i = shared_size

    proto = model.SerializeToString()
    header = bytearray(image[:256])
    new_parts = [(0, 0, len(proto)), (1, len(proto), 0), (2, len(proto), len(linked))]
    table = struct.pack("<I", len(new_parts)) + b"".join(
        struct.pack("<III", *p) for p in new_parts
    )
    struct.pack_into("<I", header, 76, len(table) + len(proto) + len(linked))
    out_omc = out_pkg / out_omc_name
    out_omc.write_bytes(bytes(header) + table + proto + linked)
    out_omc.chmod(0o644)

    return {
        "omc": out_omc_name,
        "sg_name": d_priv.name,
        "sg_bytes": new_priv_size,
        "reused_bytes": reused_bytes,
        "link_report": report,
    }


def relocate_shared_w0(
    model_root: Path,
    atc_prefill: Path,
    out_pkg: Path,
    extra_atcs: list[tuple[str, Path]] | None = None,
) -> dict:
    sys.path.insert(0, str(model_root))
    from compiler.inspect_omc import load
    from compiler.type10.assemble_weights import Relocations, aligned_ranges
    from compiler.type10.link_type10 import Segment, link_tasks
    from compiler.type10.plan_constant_offsets import plan
    from compiler.type10.type10_wrapper import partition
    from compiler.type10.weight_spans import mapped, verify_extents

    p_omc = atc_prefill / "model.omc"
    p_wdir = atc_prefill / "weight"
    p_comb = p_wdir / "delegate_graph_weight_combined"
    p_priv = next(p_wdir.glob("SubGraph_*.weight"))
    p_shar = p_wdir / "weight_0.weight"

    out_wdir = out_pkg / "weight"
    out_wdir.mkdir(parents=True, exist_ok=True)

    # 1. Stage prefill weight banks (untouched) & relocate prefill.omc variable_weight_pointers
    shutil.copyfile(p_priv, out_wdir / p_priv.name)
    (out_wdir / p_priv.name).chmod(0o644)
    shutil.copyfile(p_shar, out_wdir / "weight_0.weight")
    (out_wdir / "weight_0.weight").chmod(0o644)

    # 2. Plan prefill FileConstants
    p_plan = plan(p_omc, p_comb, p_priv, p_shar)
    if p_plan["missing_constants"]:
        raise RuntimeError(
            f"Unmapped prefill constants: {p_plan['missing_constants'][:8]}"
        )
    p_shared_consts = [e for e in p_plan["constants"].values() if e["bank"] == "shared"]
    shared_index, shared_size = build_shared_index(
        p_shar, p_shared_consts, mapped, aligned_ranges
    )

    # Relocate prefill.omc tasks in-place (identity bank layout) to rewrite any
    # GE task_gen_variable_addr (0xc000000000+) FileConstant args into task_gen_weight_addr.
    p_model, p_parts = load(p_omc)
    p_image = p_omc.read_bytes()
    assert p_image[:4] == b"IMOD" and p_image[82] == 4
    p_outer, p_inner = p_model.graph
    (p_op,) = [n for n in p_outer.op if n.type == "GraphOp"]
    p_priv_size = p_priv.stat().st_size
    verify_extents(p_op, p_priv_size, shared_size)
    p_tasks = partition(p_image, p_parts, 2)
    assert len(p_tasks) == p_op.attr["graphop_task_size"].i
    p_linked, p_report, _ = link_tasks(
        p_tasks,
        p_model.attr["task_gen_weight_addr"].i,
        p_model.attr["task_gen_variable_addr"].i,
        Segment(p_priv, 0, p_priv_size),
        Segment(p_shar, p_priv_size, shared_size),
        p_priv_size + shared_size,
        p_inner,
        p_plan["variable_resolutions"],
        None,
    )
    p_op.attr["graphop_task_size"].i = len(p_linked)
    p_proto = p_model.SerializeToString()
    p_header = bytearray(p_image[:256])
    p_new_parts = [
        (0, 0, len(p_proto)),
        (1, len(p_proto), 0),
        (2, len(p_proto), len(p_linked)),
    ]
    p_table = struct.pack("<I", len(p_new_parts)) + b"".join(
        struct.pack("<III", *x) for x in p_new_parts
    )
    struct.pack_into("<I", p_header, 76, len(p_table) + len(p_proto) + len(p_linked))
    out_p_omc = out_pkg / "prefill.omc"
    out_p_omc.write_bytes(bytes(p_header) + p_table + p_proto + p_linked)
    out_p_omc.chmod(0o644)

    helpers = dict(
        load=load,
        aligned_ranges=aligned_ranges,
        link_tasks=link_tasks,
        plan=plan,
        partition=partition,
        mapped=mapped,
        verify_extents=verify_extents,
        Relocations=Relocations,
        Segment=Segment,
    )
    summary: dict = {
        "shared_w0_bytes": shared_size,
        "prefill_sg_bytes": p_priv_size,
        "prefill_link_report": p_report,
    }
    for out_name, atc_dir in extra_atcs or []:
        summary[out_name] = relocate_against_shared(
            atc_dir, out_name, out_pkg, out_wdir, shared_index, shared_size, **helpers
        )
    return summary


def main() -> None:
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--model-root", type=Path, required=True)
    ap.add_argument("--atc-prefill", type=Path, required=True)
    ap.add_argument("--extra-atc", action="append", default=[], help="name.omc=atc_dir")
    ap.add_argument("--output-pkg", type=Path, required=True)
    args = ap.parse_args()
    extras: list[tuple[str, Path]] = []
    for item in args.extra_atc:
        name, dir_str = item.split("=", 1)
        extras.append((name, Path(dir_str)))
    res = relocate_shared_w0(args.model_root, args.atc_prefill, args.output_pkg, extras)
    print("RELOCATED_SHARED_W0:", res, flush=True)


if __name__ == "__main__":
    main()
