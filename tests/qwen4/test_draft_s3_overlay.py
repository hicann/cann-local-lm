# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Unit tests for build_draft_s3_overlay.py and AirPackage bank_size reuse."""

from __future__ import annotations

import json
import py_compile
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
QWEN4_DIR = REPO_ROOT / "cann_local_lm" / "models" / "qwen4"


def test_draft_s3_overlay_compiles_and_help() -> None:
    for rel in (
        "build_draft_s3_overlay.py",
        "compiler/epair_air.py",
        "graph/mtp_input_graph.py",
        "graph/qsa_layer_graph.py",
    ):
        py_compile.compile(str(QWEN4_DIR / rel), doraise=True)
    script = QWEN4_DIR / "build_draft_s3_overlay.py"
    res = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "--shortlist-size" in res.stdout
    assert "--shared-size" in res.stdout
    assert "--lut12" in res.stdout


def test_air_package_reuse_with_explicit_bank_size(tmp_path: Path) -> None:
    pytest.importorskip("google.protobuf")
    sys.path.insert(0, str(QWEN4_DIR))
    from compiler.epair_air import AirPackage

    layout = {"deadbeef": {"offset": 0, "size": 4096}}
    idx_path = tmp_path / "weight_layout.json"
    idx_path.write_text(json.dumps(layout), encoding="utf-8")
    pkg_dir = tmp_path / "pkg"
    pkg = AirPackage(
        pkg_dir, config=None, bank=None, index=idx_path, bank_size=15256036864
    )
    assert pkg.reuse is True
    assert pkg._current_bank_size() == 15256036864
    assert pkg.store("deadbeef", b"\x00" * 4096) == {"offset": 0, "size": 4096}
    assert pkg.store("cafebabe", b"\x00" * 128) is None
    with pytest.raises(ValueError):
        AirPackage(
            tmp_path / "pkg_bad", config=None, bank=None, index=idx_path, bank_size=None
        )


def test_resolve_provider_paths_manifest_and_scan(tmp_path: Path) -> None:
    sys.path.insert(0, str(QWEN4_DIR))
    from build_draft_s3_overlay import _resolve_provider_paths

    prov_dir = tmp_path / "opp"
    op_a = prov_dir / "op_a" / "packages" / "vendors" / "op_a"
    (op_a / "op_proto").mkdir(parents=True)
    extra_a = tmp_path / "extra" / "op_a"
    extra_a.mkdir(parents=True)
    extra_b = tmp_path / "extra" / "op_b"
    extra_b.mkdir(parents=True)

    resolved = _resolve_provider_paths(prov_dir, [extra_a, extra_b])
    assert resolved == [extra_a, extra_b]
