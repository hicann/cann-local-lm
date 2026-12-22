# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""epair_save 的三种 output_format 与 read_epair_manifest（无 CANN 环境可跑的部分）。"""

import json
import zipfile
from pathlib import Path

import pytest
import torch

from torch_delegate import (
    EpairContents,
    EpairManifest,
    epair_load,
    epair_save,
    read_epair_manifest,
)
from torch_delegate.epair.constants import EPAIR_MANIFEST_FILENAME


def _contents() -> EpairContents:
    class AddOne(torch.nn.Module):
        def forward(self, x):
            return x + 1

    ep = torch.export.export(AddOne(), (torch.randn(2, 3),))
    manifest = EpairManifest(
        version=2,
        backend_name="ascend_ge",
        cann_version="0",
        total_nodes=1,
        converted_nodes=1,
    )
    return EpairContents(
        manifest=manifest, ep_json={"graph_module": {"graph": {"nodes": []}}}, ep=ep
    )


def _rewrite_manifest(src: Path, dst: Path, manifest: dict) -> None:
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename.endswith("/" + EPAIR_MANIFEST_FILENAME):
                data = json.dumps(manifest).encode()
            zout.writestr(item, data)


def test_origin_format_writes_annotated_manifest_without_new_fields(
    tmp_path: Path,
) -> None:
    out = tmp_path / "model.epair"
    epair_save(_contents(), out)
    with zipfile.ZipFile(out) as archive:
        name = next(
            n for n in archive.namelist() if n.endswith(EPAIR_MANIFEST_FILENAME)
        )
        raw = json.loads(archive.read(name))
    assert "epair_kind" not in raw and "compile" not in raw
    manifest = read_epair_manifest(out)
    assert manifest.epair_kind == "annotated" and manifest.compile == {}
    assert isinstance(epair_load(out), EpairContents)


def test_invalid_output_format_and_configs_are_rejected(tmp_path: Path) -> None:
    contents = _contents()
    with pytest.raises(ValueError, match="output_format"):
        epair_save(contents, tmp_path / "a.epair", output_format="pt2")
    with pytest.raises(ValueError, match="configs"):
        epair_save(
            contents, tmp_path / "b.epair", configs={"soc_version": "Ascend910B2"}
        )
    with pytest.raises(TypeError, match="Unknown AotCompileOptions keys"):
        epair_save(
            contents, tmp_path / "c.epair", output_format="aot", configs={"nope": 1}
        )


def test_reuse_session_conflicts_with_global_options(tmp_path: Path) -> None:
    contents = _contents()
    with pytest.raises(ValueError, match="reuse_existing_session"):
        epair_save(
            contents,
            tmp_path / "d.epair",
            output_format="aot",
            configs={
                "reuse_existing_session": True,
                "external_weight_dir": str(tmp_path),
            },
        )


def test_om_format_rejects_models_with_fallback_nodes(tmp_path: Path) -> None:
    contents = _contents()
    contents.manifest.converted_nodes = 0
    with pytest.raises(NotImplementedError, match="fully-NPU"):
        epair_save(contents, tmp_path / "om_dir", output_format="om")


def test_read_epair_manifest_rejects_newer_layout_version(tmp_path: Path) -> None:
    src = tmp_path / "origin.epair"
    epair_save(_contents(), src)
    dst = tmp_path / "deployable.epair"
    _rewrite_manifest(
        src,
        dst,
        {
            "version": 2,
            "backend_name": "ascend_ge",
            "cann_version": "0",
            "total_nodes": 1,
            "converted_nodes": 1,
            "epair_kind": "deployable",
            "compile": {"layout_version": 2},
        },
    )
    with pytest.raises(ValueError, match="upgrade torch_delegate"):
        read_epair_manifest(dst)


def test_epair_load_rejects_ge_aot_deployable_without_weights(tmp_path: Path) -> None:
    src = tmp_path / "origin.epair"
    epair_save(_contents(), src)
    dst = tmp_path / "deployable.epair"
    _rewrite_manifest(
        src,
        dst,
        {
            "version": 2,
            "backend_name": "ascend_ge",
            "cann_version": "0",
            "total_nodes": 1,
            "converted_nodes": 1,
            "epair_kind": "deployable",
            "compile": {"layout_version": 1, "inherits_weights": False},
        },
    )
    manifest = read_epair_manifest(dst)
    assert manifest.epair_kind == "deployable"
    assert manifest.compile["layout_version"] == 1
    with pytest.raises(ValueError, match="load_epair"):
        epair_load(dst)


def test_read_epair_manifest_rejects_unknown_fields_after_version_check(
    tmp_path: Path,
) -> None:
    src = tmp_path / "origin.epair"
    epair_save(_contents(), src)
    dst = tmp_path / "unknown.epair"
    _rewrite_manifest(
        src,
        dst,
        {
            "version": 2,
            "backend_name": "ascend_ge",
            "cann_version": "0",
            "total_nodes": 1,
            "converted_nodes": 1,
            "some_future_field": 1,
        },
    )
    # 未知字段保持存量 EpairManifest(**json) 的错误类型（TypeError），只把提示写清楚。
    with pytest.raises(TypeError, match="unknown epair manifest fields"):
        read_epair_manifest(dst)


def test_read_epair_manifest_rejects_malformed_layout_version(tmp_path: Path) -> None:
    src = tmp_path / "origin.epair"
    epair_save(_contents(), src)
    for bad in ("99", True, 0, -1):
        dst = tmp_path / f"bad_{bad}.epair"
        _rewrite_manifest(
            src,
            dst,
            {
                "version": 2,
                "backend_name": "ascend_ge",
                "cann_version": "0",
                "total_nodes": 1,
                "converted_nodes": 1,
                "epair_kind": "deployable",
                "compile": {"layout_version": bad},
            },
        )
        with pytest.raises(
            ValueError, match="layout_version must be a positive integer"
        ):
            read_epair_manifest(dst)


def test_read_epair_manifest_tolerates_null_compile_and_missing_stats(
    tmp_path: Path,
) -> None:
    src = tmp_path / "origin.epair"
    epair_save(_contents(), src)
    dst = tmp_path / "null_compile.epair"
    _rewrite_manifest(src, dst, {"epair_kind": "deployable", "compile": None})
    manifest = read_epair_manifest(dst)
    assert manifest.compile == {} and manifest.epair_kind == "deployable"


def test_om_format_allows_reuse_with_external_weight_dir(tmp_path: Path) -> None:
    # om 路径下 external_weight_dir 只是收集目录，允许与 reuse_existing_session 同时设置；
    # 含 fallback 的模型会在选项校验之后被拒绝（NotImplementedError），而不是选项冲突的 ValueError。
    contents = _contents()
    contents.manifest.converted_nodes = 0
    with pytest.raises(NotImplementedError, match="fully-NPU"):
        epair_save(
            contents,
            tmp_path / "om_reuse",
            output_format="om",
            configs={
                "reuse_existing_session": True,
                "external_weight_dir": str(tmp_path / "w"),
            },
        )
    # aot 路径仍然拒绝该组合。
    with pytest.raises(ValueError, match="reuse_existing_session"):
        epair_save(
            contents,
            tmp_path / "aot_conflict.epair",
            output_format="aot",
            configs={
                "reuse_existing_session": True,
                "external_weight_dir": str(tmp_path / "w"),
            },
        )


def test_om_format_honors_overwrite_in_configs(tmp_path: Path) -> None:
    contents = _contents()
    contents.manifest.converted_nodes = 0
    target = tmp_path / "om_exists"
    target.mkdir()
    with pytest.raises(FileExistsError):
        epair_save(contents, target, output_format="om")
    with pytest.raises(NotImplementedError, match="fully-NPU"):
        epair_save(contents, target, output_format="om", configs={"overwrite": True})
