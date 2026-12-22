# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import dataclasses
import json
import os
import zipfile
from typing import Any

import torch.export

from ..core.utils import logger
from .constants import EPAIR_ANNOTATED_MODEL_FILENAME, EPAIR_MANIFEST_FILENAME
from .schema import EpairContents, EpairManifest


def epair_load(archive_path: str | os.PathLike) -> EpairContents:
    """加载 .epair 文件并返回 EpairContents。

    从 .epair 归档中读取：
    - manifest.json: 转换元数据
    - ep_json_with_ascend_ir.json: 含 ascend_ir 注解的 EP JSON
    - 标准 EP JSON 和权重数据

    Args:
        archive_path: .epair 文件路径，支持 str 或 os.PathLike。

    Returns:
        EpairContents 对象，包含：
        - manifest: 转换元数据
        - ep_json: 含 ascend_ir 注解的 EP JSON dict
        - ep: 可执行的 ExportedProgram（可直接调用 ep.module()(...)）

    Raises:
        FileNotFoundError: 当文件不存在时抛出。
        zipfile.BadZipFile: 当文件不是有效的 ZIP 归档时抛出。
        KeyError: 当归档缺少必要文件（manifest.json 等）时抛出。

    Example:
        >>> from torch_delegate import epair_load
        >>> contents = epair_load("model.epair")
        >>> print(f"后端: {contents.manifest.backend_name}")
        >>> # 在 Python eager 模式下执行
        >>> result = contents.ep.module()(input_tensor)

    Note:
        - 加载的 ExportedProgram 可在 Python eager 模式下执行，
          也可传递给 C++ 后端进行 NPU 加速。
        - ep_json 字段包含 ascend_ir 注解，可用于分析哪些算子被转换。
    """
    logger.info(f"Loading epair from {archive_path}")
    manifest = read_epair_manifest(archive_path)
    if manifest.epair_kind == "deployable" and not manifest.compile.get(
        "inherits_weights", False
    ):
        raise ValueError(
            "epair_load cannot load a ge_aot deployable: weights are compiled into the OM and the archive "
            "no longer carries data/weights. Use torch_delegate.read_epair_manifest() for metadata or "
            "torch_delegate.load_epair() to execute it."
        )
    extra_files = {
        EPAIR_MANIFEST_FILENAME: "",
        EPAIR_ANNOTATED_MODEL_FILENAME: "",
    }
    ep = torch.export.load(archive_path, extra_files=extra_files)
    manifest = EpairManifest(**json.loads(extra_files[EPAIR_MANIFEST_FILENAME]))
    ep_json_with_ir = json.loads(extra_files[EPAIR_ANNOTATED_MODEL_FILENAME])
    logger.info(
        f"Epair loaded: backend={manifest.backend_name}, "
        f"version={manifest.version}, "
        f"{manifest.converted_nodes}/{manifest.total_nodes} nodes"
    )
    return EpairContents(manifest=manifest, ep_json=ep_json_with_ir, ep=ep)


KNOWN_LAYOUT_VERSION = 1
_ANNOTATED_KIND = "annotated"
_DEPLOYABLE_KIND = "deployable"


def _read_manifest_json(archive_path: str | os.PathLike) -> dict[str, Any]:
    """只读取 extra/epair_manifest.json，不加载 EP（ge_aot deployable 不含权重，无法完整加载）。"""
    # torch.export.save 把 extra_files 放在归档的 extra/ 下，并以归档名为前缀（如 "model/extra/epair_manifest.json"）；
    # C++ 侧的 kAnnotatedManifestJson 为去掉前缀的逻辑名，这里按逻辑名匹配。
    logical = f"extra/{EPAIR_MANIFEST_FILENAME}"
    with zipfile.ZipFile(os.fspath(archive_path)) as archive:
        matches = [
            name
            for name in archive.namelist()
            if name == logical or name.endswith("/" + logical)
        ]
        if not matches:
            raise KeyError(f"epair manifest {logical} is missing in {archive_path}")
        text = archive.read(matches[0])
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(
            f"epair manifest must be a JSON object, got {type(data).__name__}"
        )
    return data


def _check_layout_version(manifest: dict[str, Any]) -> None:
    compile_section = manifest.get("compile")
    layout_version = 1
    if isinstance(compile_section, dict):
        layout_version = compile_section.get("layout_version", 1)
    elif compile_section is not None:
        # "compile" 只能是对象或 null（无编译信息）；其他类型是损坏的 manifest，不能当成 layout_version=1 放行。
        raise ValueError(
            f"epair manifest 'compile' must be an object or null, got {type(compile_section).__name__}"
        )
    # 版本号必须是正整数：字符串 / 布尔 / 非正数一律视为损坏的 manifest，不能静默回退为 1 放行。
    if (
        isinstance(layout_version, bool)
        or not isinstance(layout_version, int)
        or layout_version < 1
    ):
        raise ValueError(
            f"deployable layout_version must be a positive integer, got {layout_version!r}"
        )
    if layout_version > KNOWN_LAYOUT_VERSION:
        raise ValueError(
            f"deployable layout_version {layout_version} is newer than this torch_delegate supports "
            f"({KNOWN_LAYOUT_VERSION}); please upgrade torch_delegate."
        )


# C++ 侧生成的 deployable manifest 继承 annotated 的统计字段；缺失时按默认值补齐而不是抛 TypeError。
_MANIFEST_DEFAULTS: dict[str, Any] = {
    "version": 2,
    "backend_name": "ascend_ge",
    "cann_version": "unknown",
    "total_nodes": 0,
    "converted_nodes": 0,
    "cpu_nodes": 0,
}


def read_epair_manifest(archive_path: str | os.PathLike) -> EpairManifest:
    """只读取 .epair 的 manifest（不加载 ExportedProgram），annotated 与 deployable 均可读。

    Args:
        archive_path: .epair 文件路径。

    Returns:
        EpairManifest；deployable 的编译信息在 ``compile`` 字典中（layout_version / subgraphs / has_cpu_segment …）。

    Raises:
        KeyError: 归档缺少 manifest。
        ValueError: manifest 不是 JSON 对象、``epair_kind`` 未知，或 ``layout_version`` 非法 / 高于当前版本支持。
        TypeError: manifest 含未知字段（与存量 ``EpairManifest(**json)`` 的行为一致）。
    """
    data = _read_manifest_json(archive_path)
    _check_layout_version(data)
    if data.get("epair_kind") not in (None, _ANNOTATED_KIND, _DEPLOYABLE_KIND):
        raise ValueError(
            f"unknown epair_kind {data.get('epair_kind')!r} in {archive_path}"
        )
    known = {field.name for field in dataclasses.fields(EpairManifest)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise TypeError(f"unknown epair manifest fields {unknown} in {archive_path}")
    # "compile": null 等价于没有编译信息（annotated）。
    if data.get("compile") is None:
        data.pop("compile", None)
    for key, value in _MANIFEST_DEFAULTS.items():
        data.setdefault(key, value)
    return EpairManifest(**data)
