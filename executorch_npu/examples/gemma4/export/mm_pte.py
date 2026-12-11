# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compile the Gemma4 mm chain into one PTE + shared PTD, manifest-driven.

Reads ``mm_pt2_summary.json`` written by ``mm_pt2.py`` and compiles all declared
methods into a unified single PTE by default (or per-method PTEs via
``--split`` / ``--only`` on memory-constrained hosts).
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
        default=Path(os.environ.get("PT2_DIR", "/tmp/gemma4_mm_pt2")),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("OUTPUT_DIR", "/tmp/gemma4_mm_pte")),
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
    args = parser.parse_args()
    if args.host_only:
        os.environ["EXECUTORCH_NPU_HOST_ONLY"] = "1"
    os.environ["ACL_SOC_NAME"] = args.acl_soc_name

    from examples.common.export import (
        compile_mm_manifest,
        patch_host_only_platform_checks,
    )

    patch_host_only_platform_checks()
    compile_mm_manifest(
        args.pt2_dir,
        args.output_dir,
        acl_soc_name=args.acl_soc_name,
        split=args.split,
        only=args.only,
    )
    print(f"[done] gemma4 mm PTE -> {args.output_dir}")


if __name__ == "__main__":
    main()
