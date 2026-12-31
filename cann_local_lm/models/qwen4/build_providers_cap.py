#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Prepare a capacity-parameterized Qwen4 worktree and build capacity-dependent Kirin X90 OPPs."""

from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


def validate_capacity(capacity: int) -> None:
    if capacity < 2048 or capacity % 2048 != 0:
        raise ValueError(
            f"Unsupported capacity={capacity}: QSA ops require capacity >= 2048 and capacity % 2048 == 0"
        )


def patch_capacity_stage(source_root: Path, stage_dir: Path, capacity: int) -> Path:
    """Copy self-contained cann_local_lm/models/qwen4 graph+compiler+fused_ops into stage_dir and patch capacity."""
    validate_capacity(capacity)
    if not stage_dir.exists():
        stage_dir.mkdir(parents=True, exist_ok=True)
        for sub in ("compiler", "graph", "tools", "fused_ops", "platforms"):
            src = source_root / sub
            if src.is_dir():
                shutil.copytree(src, stage_dir / sub)
    graph_dir = stage_dir / "graph"
    ops_root = stage_dir / "fused_ops"

    qsa_py = graph_dir / "qsa_prefill_graph.py"
    if qsa_py.is_file():
        updated, count = re.subn(
            r"CAPACITY,\s*KEY_TILE,\s*SEGMENT\s*=\s*\d+,\s*128,\s*32",
            f"CAPACITY, KEY_TILE, SEGMENT = {capacity}, 128, 32",
            qsa_py.read_text(),
            count=1,
        )
        if count != 1:
            raise RuntimeError(f"Expected 1 CAPACITY line in {qsa_py}")
        qsa_py.write_text(updated)

    header_rules = (
        (
            "qwen4_qsa_decode_contract.h",
            r"constexpr uint32_t kMaxContext\s*=\s*\d+;",
            f"constexpr uint32_t kMaxContext = {capacity};",
        ),
        (
            "qwen4_qsa_prefill_contract.h",
            r"constexpr uint32_t kMaxContext\s*=\s*\d+;",
            f"constexpr uint32_t kMaxContext = {capacity};",
        ),
        (
            "qwen4_qk_int8_cube_tiling.h",
            r"constexpr uint32_t kCapacity\s*=\s*\d+;",
            f"constexpr uint32_t kCapacity = {capacity};",
        ),
        (
            "qwen4_draft_kv_append.h",
            r"constexpr uint32_t (?:kCapacity|CAPACITY)\s*=\s*\d+;",
            f"constexpr uint32_t kCapacity = {capacity};",
        ),
    )
    for fname, pattern, new in header_rules:
        for path in sorted(ops_root.rglob(fname)):
            text = path.read_text()
            if re.search(pattern, text):
                updated, _ = re.subn(pattern, new, text)
                path.write_text(updated)
    return stage_dir


def check_opp_toolchain() -> None:
    cmake = shutil.which("cmake")
    if not cmake:
        raise RuntimeError("cmake not found in PATH")
    res = subprocess.run(
        [cmake, "--version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Broken cmake at {cmake} (rc={res.returncode}): {res.stderr.strip()}"
        )


def main() -> None:
    ap = ArgumentParser(description=__doc__)
    ap.add_argument(
        "--source-root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Self-contained cann_local_lm/models/qwen4 directory (default: script parent)",
    )
    ap.add_argument(
        "--stage-dir",
        type=Path,
        required=True,
        help="Output staged copy with patched capacity",
    )
    ap.add_argument("--capacity", type=int, required=True)
    ap.add_argument("--providers-src", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--cann-env", type=Path, required=True)
    args = ap.parse_args()

    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = ""
    os.environ["LD_LIBRARY_PATH"] = (
        f"/usr/local/lib64:{os.environ.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    )
    os.environ["PATH"] = f"/usr/bin:/bin:{os.environ.get('PATH', '')}".rstrip(":")

    check_opp_toolchain()
    stage = patch_capacity_stage(
        args.source_root.resolve(), args.stage_dir.resolve(), args.capacity
    )

    if args.output.exists():
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True)

    # Identify all one-op-per-directory operators that include or own capacity-patched headers
    ops_root = stage / "fused_ops"
    cap_headers = {
        "qwen4_qsa_decode_contract.h",
        "qwen4_qsa_prefill_contract.h",
        "qwen4_qk_int8_cube_tiling.h",
        "qwen4_draft_kv_append.h",
    }
    cap_inc_re = re.compile(
        r'#include\s+"(?:\.\./op_kernel/)?('
        + "|".join(re.escape(h) for h in cap_headers)
        + r')"'
    )
    cap_ops = []
    for d in sorted(ops_root.iterdir()):
        if not (d.is_dir() and (d / "op_host").is_dir() and (d / "op_kernel").is_dir()):
            continue
        if any((d / "op_kernel" / h).is_file() for h in cap_headers) or any(
            cap_inc_re.search(src.read_text(errors="replace"))
            for sub in ("op_host", "op_kernel")
            for src in (d / sub).iterdir()
            if src.is_file() and src.suffix in (".cpp", ".h", ".inc")
        ):
            cap_ops.append(d.name)

    ascend_home = args.cann_env.resolve().parent
    build_sh = ops_root / "build_ops.sh"

    def compile_one(op_name: str) -> str:
        env = dict(os.environ)
        env["ASCEND_HOME_PATH"] = str(ascend_home)
        env["OUT_OPP_DIR"] = str(args.output.resolve())
        env["JOBS"] = env.get("JOBS", "4")
        subprocess.run(["bash", str(build_sh), op_name], env=env, check=True)
        return op_name

    with ThreadPoolExecutor(max_workers=4) as pool:
        rebuilt = list(pool.map(compile_one, cap_ops))

    rebuilt_set = set(rebuilt)
    orig_list = json.loads((args.providers_src / "providers.json").read_text())
    final_list = []
    for item in orig_list:
        top = item.split("/")[0]
        if top in rebuilt_set:
            cand = args.output / item
            if not cand.is_dir():
                raise RuntimeError(f"Missing rebuilt OPP: {cand}")
            final_list.append(item)
        else:
            dst = args.output / top
            if not dst.exists():
                dst.symlink_to(args.providers_src / top)
            final_list.append(item)

    (args.output / "providers.json").write_text(json.dumps(final_list, indent=2) + "\n")
    print(
        f"BUILT {len(rebuilt)} cap={args.capacity} OPPs -> {args.output} ({len(final_list)} entries)",
        flush=True,
    )


if __name__ == "__main__":
    main()
