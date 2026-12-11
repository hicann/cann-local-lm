# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compile the Qwen3.5 mm chain into one PTE + shared PTD, manifest-driven.

Reads ``mm_pt2_summary.json`` written by ``mm_pt2.py`` / ``mm_multi_pt2.py``,
resolves the GDN proto shim from ``externals.gdn_proto`` (or ``--gdn-proto``),
and compiles all declared methods (default unified single PTE; ``--split`` /
``--only`` for memory-constrained hosts).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pt2-dir",
        type=Path,
        default=Path(os.environ.get("PT2_DIR", "/tmp/qwen3_5_mm_pt2")),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("OUTPUT_DIR", "/tmp/qwen3_5_mm_pte")),
    )
    parser.add_argument(
        "--acl-soc-name", default=os.environ.get("ACL_SOC_NAME", "Ascend910_9362")
    )
    parser.add_argument(
        "--host-only",
        action="store_true",
        default=os.environ.get("EXECUTORCH_NPU_HOST_ONLY", "0") == "1",
    )
    parser.add_argument(
        "--split",
        action="store_true",
        help="compile one PTE per manifest method into <output-dir>/<method>/ "
        "subdirs instead of the default unified single PTE.",
    )
    parser.add_argument(
        "--only",
        default=None,
        help="compile a single manifest method (implies --split); fresh-process "
        "per method lets the OS reclaim everything between compiles.",
    )
    parser.add_argument(
        "--gdn-proto",
        type=Path,
        default=(
            Path(os.environ["GDN_PROTO_PATH"])
            if os.environ.get("GDN_PROTO_PATH")
            else None
        ),
        help="Optional explicit path to libchunk_gdn_proto.so (default: "
        "resolved from the manifest externals under "
        "executorch_npu/build/gdn_proto/)",
    )
    args = parser.parse_args()
    if args.host_only:
        os.environ["EXECUTORCH_NPU_HOST_ONLY"] = "1"
    os.environ["ACL_SOC_NAME"] = args.acl_soc_name

    from examples.common.export import (
        compile_mm_manifest,
        patch_host_only_platform_checks,
    )

    patch_host_only_platform_checks()
    from examples.qwen3_5.export.pte import register_chunk_gdn_converter
    from examples.qwen3_5.model import modeling  # noqa: F401

    def _register_gdn(manifest: dict) -> None:
        gdn_proto = args.gdn_proto
        if gdn_proto is None:
            proto_name = manifest["externals"].get("gdn_proto")
            if proto_name:
                candidate = (
                    Path(__file__).resolve().parents[3]
                    / "build"
                    / "gdn_proto"
                    / proto_name
                )
                if candidate.exists():
                    gdn_proto = candidate
        register_chunk_gdn_converter(gdn_proto)

    compile_mm_manifest(
        args.pt2_dir,
        args.output_dir,
        acl_soc_name=args.acl_soc_name,
        split=args.split,
        only=args.only,
        before_compile=_register_gdn,
    )
    print(f"[done] mm PTE -> {args.output_dir}")


if __name__ == "__main__":
    main()
