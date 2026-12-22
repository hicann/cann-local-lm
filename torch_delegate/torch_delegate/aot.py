# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""AOT 导出与加载执行入口（`torch_delegate/aot.py`）。

导出语义以 :func:`torch_delegate.epair_save` 的 ``output_format`` 为准，本模块提供：

- :class:`AotCompileOptions`：与 C++ ``TdCompileOptions`` 一一对应的选项对象（单一来源）
- :func:`aot_compile`：面向 ``ExportedProgram`` 的一步式便捷封装
- :func:`load_epair` / :class:`EpairRunner`：deployable.epair 的 Python 加载执行
- :func:`is_om2_supported`：OM2 能力查询

底层经内部 C ABI 桥（``epair_compiler_c`` / ``aot_runner_c`` / ``model_artifact_builder_c``）调用 C++，
桥本身不承诺兼容，桥的变更由本模块吸收。
"""

from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

import torch

from . import _c_abi
from .core.utils import logger
from .epair.schema import EpairContents

__all__ = [
    "AotCompileError",
    "AotCompileOptions",
    "AotLoadError",
    "EpairRunner",
    "aot_compile",
    "export_om",
    "is_om2_supported",
    "load_epair",
]

UNIMPLEMENTED = 4
_ARTIFACTS_MANIFEST_NAME = "artifacts_manifest.json"


class AotCompileError(RuntimeError):
    """AOT 编译失败（非参数 / 非未实现类状态码）。"""


class AotLoadError(RuntimeError):
    """deployable.epair 加载失败。"""


@dataclasses.dataclass(frozen=True)
class AotCompileOptions:
    """与 C++ ``TdCompileOptions`` 一一对应的编译选项。"""

    backend: str = "ge_aot"
    model_format: str = "om"
    soc_version: str | None = None
    precision_mode: str | None = None
    global_options: dict[str, str] = dataclasses.field(default_factory=dict)
    build_options: dict[str, str] = dataclasses.field(default_factory=dict)
    external_weight_dir: str | None = None
    reuse_existing_session: bool = False
    keep_intermediates: bool = False


_OPTION_FIELDS = {field.name for field in dataclasses.fields(AotCompileOptions)}
_PYTHON_ONLY_KEYS = {"overwrite"}


class _TdCompileOptions(ctypes.Structure):
    """镜像 csrc/inc/external/torch_delegate/epair_compiler.h 的 TdCompileOptions 布局。"""

    _fields_ = [
        ("struct_size", ctypes.c_uint64),
        ("backend", ctypes.c_char_p),
        ("model_format", ctypes.c_char_p),
        ("soc_version", ctypes.c_char_p),
        ("precision_mode", ctypes.c_char_p),
        ("global_options_json", ctypes.c_char_p),
        ("build_options_json", ctypes.c_char_p),
        ("external_weight_dir", ctypes.c_char_p),
        ("reuse_existing_session", ctypes.c_int32),
        ("keep_intermediates", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
        ("tail_pad", ctypes.c_int32),  # 显式填充，与 C++ 结构体布局一致
    ]


class _TdArtifactOptions(ctypes.Structure):
    """镜像 csrc/inc/external/torch_delegate/model_artifact_builder.h 的 TdArtifactOptions 布局。

    该结构体不暴露 model_format（本入口只产 OM1）；字段集合与偏移必须与 C++ 一致，
    否则按 offsetof 读取的 C++ 侧会把相邻字段错位解读（如把指针当成 soc_version）。
    """

    _fields_ = [
        ("struct_size", ctypes.c_uint64),
        ("soc_version", ctypes.c_char_p),
        ("precision_mode", ctypes.c_char_p),
        ("build_options_json", ctypes.c_char_p),
        ("reserved", ctypes.c_int32),
        ("tail_pad", ctypes.c_int32),  # 显式填充，与 C++ 结构体布局一致
    ]


# 与 C++ 头文件中的 static_assert(sizeof(...) == N) 同源：布局漂移在导入期即报错，而不是静默错位。
_TD_COMPILE_OPTIONS_SIZE = 80
_TD_ARTIFACT_OPTIONS_SIZE = 40
if ctypes.sizeof(_TdCompileOptions) != _TD_COMPILE_OPTIONS_SIZE:  # pragma: no cover
    raise ImportError(
        f"_TdCompileOptions layout drift: expected {_TD_COMPILE_OPTIONS_SIZE} bytes, got {ctypes.sizeof(_TdCompileOptions)}"
    )
if ctypes.sizeof(_TdArtifactOptions) != _TD_ARTIFACT_OPTIONS_SIZE:  # pragma: no cover
    raise ImportError(
        f"_TdArtifactOptions layout drift: expected {_TD_ARTIFACT_OPTIONS_SIZE} bytes, got {ctypes.sizeof(_TdArtifactOptions)}"
    )


class _TdArtifactEntry(ctypes.Structure):
    _fields_ = [
        ("logical_name", ctypes.c_char_p),
        ("kind", ctypes.c_int32),
        ("file_mode", ctypes.c_int32),
        ("data", ctypes.c_void_p),
        ("size", ctypes.c_uint64),
    ]


class _TdArtifactOutput(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint64),
        ("entries", ctypes.POINTER(_TdArtifactEntry)),
        ("entry_count", ctypes.c_uint64),
    ]


class _TdAotTensorDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint64),
        ("addr", ctypes.c_void_p),
        ("size", ctypes.c_uint64),
        ("dtype_name", ctypes.c_char_p),
        ("dim_count", ctypes.c_uint64),
        ("dims", ctypes.POINTER(ctypes.c_int64)),
    ]


class _TdAotRunnerRunConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint64),
        ("stream", ctypes.c_void_p),
        ("input_count", ctypes.c_uint64),
        ("inputs", ctypes.POINTER(_TdAotTensorDesc)),
        ("output_capacity", ctypes.c_uint64),
        ("outputs", ctypes.POINTER(_TdAotTensorDesc)),
    ]


class _TdAotRunnerInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint64),
        ("input_count", ctypes.c_uint64),
        ("output_count", ctypes.c_uint64),
        ("backend", ctypes.c_char * 16),
        ("model_format", ctypes.c_char * 8),
    ]


def _declare_aot_abi(library: ctypes.CDLL) -> None:
    """声明 AOT 相关内部桥签名，与 epair_compiler_c.h / model_artifact_builder_c.h / aot_runner_c.h 一一对应。"""
    i64 = ctypes.c_int64
    vp = ctypes.c_void_p
    pvp = ctypes.POINTER(vp)
    # 句柄约定与 C 头一致：只有 Create/Acquire/Load 的第二个参数是 Handle **（传出句柄），
    # 其余函数直接接收 Handle *（不透明句柄值）——必须声明为 c_void_p 而不是 POINTER(c_void_p)，
    # 否则 ctypes 对 c_void_p 实例自动取地址，C 侧会把二级指针当成句柄解引用。
    signatures = {
        "TdEpairCompilerCreate": ([ctypes.POINTER(_TdCompileOptions), pvp], i64),
        "TdEpairCompilerCompileDeployable": (
            [vp, ctypes.c_char_p, ctypes.c_char_p],
            i64,
        ),
        "TdEpairCompilerDestroy": ([vp], i64),
        "TdEpairCompilerLastError": ([], ctypes.c_char_p),
        "TdIsOm2ArtifactSupported": ([], i64),
        "TdGeOfflineSessionAcquire": (
            [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, pvp],
            i64,
        ),
        "TdGeOfflineSessionRelease": ([vp], i64),
        "TdModelArtifactBuilderCreate": (
            [ctypes.POINTER(_TdArtifactOptions), pvp],
            i64,
        ),
        "TdModelArtifactBuilderBuild": (
            [
                vp,
                vp,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.POINTER(_TdArtifactOutput),
            ],
            i64,
        ),
        "TdModelArtifactBuilderDestroy": ([vp], i64),
        "TdModelArtifactBuilderLastError": ([], ctypes.c_char_p),
        "TdAotRunnerLoad": ([ctypes.c_char_p, pvp], i64),
        "TdAotRunnerGetInfo": ([vp, ctypes.POINTER(_TdAotRunnerInfo)], i64),
        "TdAotRunnerRun": ([vp, ctypes.POINTER(_TdAotRunnerRunConfig)], i64),
        "TdAotRunnerCopyOutput": ([vp, ctypes.c_uint64, vp, ctypes.c_uint64], i64),
        "TdAotRunnerSynchronize": ([vp, vp], i64),
        "TdAotRunnerUnload": ([vp], i64),
        "TdAotRunnerLastError": ([], ctypes.c_char_p),
    }
    for name, (argtypes, restype) in signatures.items():
        function = getattr(library, name, None)
        if function is None:
            raise AttributeError(name)
        function.argtypes = argtypes
        function.restype = restype


def _bridge() -> ctypes.CDLL:
    try:
        return _c_abi.load_backend_library(_declare_aot_abi)
    except (AttributeError, _c_abi.EpairModelLoaderError) as exc:
        raise AotCompileError(
            f"torch_delegate backend does not provide the AOT bridges: {exc}"
        ) from exc


def _last_error(name: str) -> str:
    raw = getattr(_bridge(), name)()
    return raw.decode("utf-8", errors="replace") if raw else ""


def _status_name(status: int) -> str:
    return _c_abi.status_name(status)


def _raise_for_status(
    operation: str,
    status: int,
    last_error: str,
    error_cls: type[Exception],
    detail: str | None = None,
) -> None:
    """``status`` 非 SUCCESS 时抛出对应异常。

    ``detail`` 用于调用方在桥层 LastError 被后续调用（如 Destroy / Unload 成功后）清掉之前取回的根因；
    未传时才按 ``last_error`` 现取。
    """
    if status == _c_abi.SUCCESS:
        return
    message = f"{operation} failed: status={_status_name(status)}"
    if detail is None:
        detail = _last_error(last_error)
    if detail:
        message = f"{message}, detail={detail}"
    if status == _c_abi.INVALID_PARAM:
        raise ValueError(message)
    if status == UNIMPLEMENTED:
        raise NotImplementedError(message)
    raise error_cls(message)


def resolve_options(
    configs: dict[str, Any] | None,
    *overrides_args: Any,
    om_path: bool = False,
    **overrides: Any,
) -> tuple[AotCompileOptions, bool]:
    """把 ``configs`` dict 与关键字覆盖合并为选项对象，并返回 ``overwrite`` 标志。

    未知键抛 ``TypeError``（严格报错）；``reuse_existing_session`` 与全局选项冲突抛 ``ValueError``。
    ``om_path=True``（output_format="om"）时 ``external_weight_dir`` 只表示收集目录、不传给 Initialize，
    因此允许与 ``reuse_existing_session`` 同时设置（``global_options`` 仍然冲突）。
    """
    del overrides_args
    merged: dict[str, Any] = dict(configs or {})
    merged.update(overrides)
    unknown = sorted(set(merged) - _OPTION_FIELDS - _PYTHON_ONLY_KEYS)
    if unknown:
        raise TypeError(
            f"Unknown AotCompileOptions keys: {unknown}; valid keys: {sorted(_OPTION_FIELDS)}"
        )
    overwrite = bool(merged.pop("overwrite", False))
    for key in ("global_options", "build_options"):
        value = merged.get(key)
        if value is not None and not isinstance(value, dict):
            raise TypeError(
                f"{key} must be a dict[str, str], got {type(value).__name__}"
            )
    options = AotCompileOptions(**merged)
    conflict = options.global_options or (options.external_weight_dir and not om_path)
    if options.reuse_existing_session and conflict:
        raise ValueError(
            "reuse_existing_session=True conflicts with global_options / external_weight_dir: "
            "GE applies global options on the first initialization only, so they cannot take effect"
        )
    return options, overwrite


def _json_or_none(options: dict[str, str] | None) -> str | None:
    if not options:
        return None
    return json.dumps(dict(options), sort_keys=True)


def _td_compile_options(options: AotCompileOptions) -> _TdCompileOptions:
    native = _TdCompileOptions()
    native.struct_size = ctypes.sizeof(native)
    native.backend = options.backend.encode() if options.backend else None
    native.model_format = (
        options.model_format.encode() if options.model_format else None
    )
    native.soc_version = options.soc_version.encode() if options.soc_version else None
    native.precision_mode = (
        options.precision_mode.encode() if options.precision_mode else None
    )
    global_json = _json_or_none(options.global_options)
    build_json = _json_or_none(options.build_options)
    native.global_options_json = global_json.encode() if global_json else None
    native.build_options_json = build_json.encode() if build_json else None
    native.external_weight_dir = (
        options.external_weight_dir.encode() if options.external_weight_dir else None
    )
    native.reuse_existing_session = 1 if options.reuse_existing_session else 0
    native.keep_intermediates = 1 if options.keep_intermediates else 0
    native.reserved = 0
    return native


def _check_output_path(path: str | os.PathLike, overwrite: bool) -> Path:
    output = Path(path)
    if output.exists() and not overwrite:
        raise FileExistsError(
            f"output already exists (pass overwrite=True to replace): {output}"
        )
    return output


def compile_epair_file(
    input_epair: str | os.PathLike,
    output_path: str | os.PathLike,
    options: AotCompileOptions,
    overwrite: bool = False,
) -> str:
    """annotated.epair 路径 → deployable.epair（离线编译机场景，直接调桥）。"""
    output = _check_output_path(output_path, overwrite)
    _ensure_runner_compile_env()
    library = _bridge()
    handle = ctypes.c_void_p()
    native = _td_compile_options(options)
    status = library.TdEpairCompilerCreate(ctypes.byref(native), ctypes.byref(handle))
    _raise_for_status(
        "EpairCompilerCreate", status, "TdEpairCompilerLastError", AotCompileError
    )
    try:
        status = library.TdEpairCompilerCompileDeployable(
            handle, os.fsencode(os.fspath(input_epair)), os.fsencode(os.fspath(output))
        )
        # Destroy 成功会清空桥层 LastError：失败时先取回根因，再销毁句柄。
        detail = (
            _last_error("TdEpairCompilerLastError")
            if status != _c_abi.SUCCESS
            else None
        )
    finally:
        library.TdEpairCompilerDestroy(handle)
    _raise_for_status(
        "CompileDeployable",
        status,
        "TdEpairCompilerLastError",
        AotCompileError,
        detail,
    )
    return str(output)


def aot_compile(
    model: Any,
    output_path: str | os.PathLike,
    *,
    overwrite: bool = False,
    options: AotCompileOptions | None = None,
    **overrides: Any,
) -> str:
    """ExportedProgram / EpairContents / .epair → deployable.epair，返回产物路径。

    一步式便捷封装（对齐 AOTI ``aot_compile``）：导出语义以 :func:`torch_delegate.epair_save` 为准。
    """
    resolved, overwrite = resolve_options(
        dataclasses.asdict(options) if options else None,
        **overrides,
        overwrite=overwrite,
    )
    from .api import epair_save

    if isinstance(model, EpairContents):
        configs = dataclasses.asdict(resolved)
        configs["overwrite"] = overwrite
        epair_save(model, output_path, output_format="aot", configs=configs)
        return os.fspath(output_path)
    if isinstance(model, (str, os.PathLike)):
        return compile_epair_file(model, output_path, resolved, overwrite)
    from .api import export_to_epair

    contents = export_to_epair(model)
    configs = dataclasses.asdict(resolved)
    configs["overwrite"] = overwrite
    epair_save(contents, output_path, output_format="aot", configs=configs)
    return os.fspath(output_path)


def is_om2_supported() -> bool:
    """OM2 能力查询，透传 ``td::IsOm2ArtifactSupported()``。"""
    return bool(_bridge().TdIsOm2ArtifactSupported())


class _GeOfflineSession:
    """GE 离线会话的 Python 侧 RAII（仅供 ``output_format="om"`` 默认自管会话）。"""

    def __init__(self, options: AotCompileOptions) -> None:
        library = _bridge()
        self._handle = ctypes.c_void_p()
        global_json = _json_or_none(options.global_options)
        status = library.TdGeOfflineSessionAcquire(
            options.soc_version.encode() if options.soc_version else None,
            global_json.encode() if global_json else None,
            options.external_weight_dir.encode()
            if options.external_weight_dir
            else None,
            ctypes.byref(self._handle),
        )
        _raise_for_status(
            "GeOfflineSessionAcquire",
            status,
            "TdEpairCompilerLastError",
            AotCompileError,
        )

    def close(self) -> None:
        if self._handle:
            _bridge().TdGeOfflineSessionRelease(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> _GeOfflineSession:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def _cann_version() -> str:
    """与 C++ 侧 cann_version.h 同源：CANN_VERSION 优先，其次读 ascend_toolkit_install.info 的 version 字段。"""
    env = os.environ.get("CANN_VERSION")
    if env:
        return env
    home = os.environ.get("ASCEND_HOME_PATH", "")
    if not home:
        return ""
    for arch in ("aarch64-linux", "x86_64-linux"):
        info = Path(home) / arch / "ascend_toolkit_install.info"
        if info.is_file():
            for line in info.read_text(encoding="utf-8").splitlines():
                if line.startswith("version="):
                    return line[len("version=") :].strip() or "unknown"
    return "unknown"


def _ensure_runner_compile_env() -> None:
    """为 runner.so 的编译补齐头文件 / libtorch 目录。

    C++ 侧 RunnerCompiler 只能从环境变量取目录；已安装的 wheel 没有源码树，td_runner_api.h 位于包内 inc/。
    调用方已显式设置的变量不覆盖。
    """
    package_dir = Path(__file__).resolve().parent
    inc_dir = package_dir / "inc"
    if inc_dir.is_dir():
        os.environ.setdefault("TORCH_DELEGATE_INC_DIR", str(inc_dir))
    torch_dir = Path(torch.__file__).resolve().parent
    os.environ.setdefault(
        "TORCH_DELEGATE_TORCH_INCLUDE_DIR", str(torch_dir / "include")
    )
    os.environ.setdefault("TORCH_DELEGATE_TORCH_LIB_DIR", str(torch_dir / "lib"))


def export_om(
    contents: EpairContents,
    f: str | os.PathLike,
    configs: dict[str, Any] | None = None,
    *,
    overwrite: bool | None = None,
) -> None:
    """``output_format="om"``：只产 OM / 权重产物目录 + ``artifacts_manifest.json``（executorch 等自有运行时）。"""
    options, resolved_overwrite = resolve_options(configs, om_path=True)
    if overwrite is not None:
        resolved_overwrite = bool(overwrite)
    overwrite = resolved_overwrite
    if not isinstance(contents, EpairContents):
        raise TypeError(
            f"contents must be EpairContents, got {type(contents).__name__}"
        )
    output = _check_output_path(f, overwrite)
    if contents.manifest.converted_nodes != contents.manifest.total_nodes:
        raise NotImplementedError(
            "output_format='om' supports fully-NPU graphs only; the model contains fallback nodes "
            f"(converted={contents.manifest.converted_nodes}, total={contents.manifest.total_nodes}). "
            "Use output_format='aot' instead."
        )
    output.mkdir(parents=True, exist_ok=True)
    from .model_loader import EpairModelLoader

    previous = os.environ.get("TORCH_DELEGATE_ENABLE_FALLBACK_CODEGEN")
    os.environ["TORCH_DELEGATE_ENABLE_FALLBACK_CODEGEN"] = "0"
    session = None
    builder = ctypes.c_void_p()
    try:
        with tempfile.TemporaryDirectory(prefix="td_om_export_") as workdir:
            annotated = os.path.join(workdir, "annotated.epair")
            from .api import epair_save

            epair_save(contents, annotated)
            if not options.reuse_existing_session:
                session = _GeOfflineSession(options)
            loader = EpairModelLoader(annotated)
            try:
                graph = loader.get_ge_graph()
            finally:
                loader.close()
            collect_dir = options.external_weight_dir
            if collect_dir:
                Path(collect_dir).mkdir(parents=True, exist_ok=True)
            library = _bridge()
            native = _TdArtifactOptions()
            native.struct_size = ctypes.sizeof(native)
            # TdArtifactOptions 没有 model_format：本入口只产 OM1（ge_aot / om）。
            # SoC 版本经会话初始化（TdGeOfflineSessionAcquire）生效，aclgrphBuildModel 不接受该选项。
            native.soc_version = None
            native.precision_mode = (
                options.precision_mode.encode() if options.precision_mode else None
            )
            build_json = _json_or_none(options.build_options)
            native.build_options_json = build_json.encode() if build_json else None
            status = library.TdModelArtifactBuilderCreate(
                ctypes.byref(native), ctypes.byref(builder)
            )
            _raise_for_status(
                "ModelArtifactBuilderCreate",
                status,
                "TdModelArtifactBuilderLastError",
                AotCompileError,
            )
            out = _TdArtifactOutput()
            # struct_size 同时是入参：运行侧据此确认调用方持有的结构体容量。
            out.struct_size = ctypes.sizeof(out)
            graph_ptr = ctypes.c_void_p(getattr(graph, "_handle", None))
            status = library.TdModelArtifactBuilderBuild(
                builder,
                graph_ptr,
                b"subgraph_0",
                os.fsencode(collect_dir) if collect_dir else None,
                ctypes.byref(out),
            )
            _raise_for_status(
                "ModelArtifactBuilderBuild",
                status,
                "TdModelArtifactBuilderLastError",
                AotCompileError,
            )
            entries = []
            for index in range(out.entry_count):
                entry = out.entries[index]
                # 条目在归档内的逻辑名带 "npu/" 前缀（deployable.epair 布局）；
                # om 产物目录按设计落盘为 <f>/subgraph_0.om 与 <f>/subgraph_0/<权重>。
                name = entry.logical_name.decode()
                if name.startswith("npu/"):
                    name = name[len("npu/") :]
                data = ctypes.string_at(entry.data, entry.size) if entry.size else b""
                target = output / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                target.chmod(entry.file_mode)
                entries.append(
                    {
                        "name": name,
                        "kind": _kind_name(entry.kind),
                        "mode": f"0{entry.file_mode:o}",
                    }
                )
            manifest = {
                "backend": options.backend,
                "model_format": options.model_format,
                "soc_version": options.soc_version or "",
                "cann_build_version": _cann_version(),
                "build_id": _build_id(contents, options),
                "inherits_weights": False,
                "entries": entries,
            }
            (output / _ARTIFACTS_MANIFEST_NAME).write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"
            )
            logger.info(f"OM artifacts exported to {output}: {len(entries)} entries")
    finally:
        if builder:
            _bridge().TdModelArtifactBuilderDestroy(builder)
        if session is not None:
            session.close()
        if previous is None:
            os.environ.pop("TORCH_DELEGATE_ENABLE_FALLBACK_CODEGEN", None)
        else:
            os.environ["TORCH_DELEGATE_ENABLE_FALLBACK_CODEGEN"] = previous


def _kind_name(kind: int) -> str:
    names = {0: "om", 1: "model_so", 2: "manifest", 3: "bin", 4: "external_weight"}
    return names.get(kind, "unknown")


def _build_id(contents: EpairContents, options: AotCompileOptions) -> str:
    normalized = (
        json.dumps(contents.ep_json, sort_keys=True)
        + "\n"
        + json.dumps(dataclasses.asdict(options), sort_keys=True)
    )
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


class EpairRunner:
    """deployable.epair 的 Python 执行句柄（对齐 AOTI ``aoti_load_package``）。

    ``__call__`` 接受 npu 张量（cpu 张量先 ``.to("npu")``），同步返回输出张量列表；
    输出拷贝到新张量，与 C++ ``Run`` 的输出生命周期解耦。
    """

    def __init__(self, path: str | os.PathLike) -> None:
        self._handle = ctypes.c_void_p()
        self._closed = False
        # 串行化 __call__（Run 到 CopyOutput 的整段）与 close()：桥层互斥只覆盖单次调用，覆盖不到两次调用之间。
        self._lock = threading.Lock()
        library = _bridge()
        status = library.TdAotRunnerLoad(
            os.fsencode(os.fspath(path)), ctypes.byref(self._handle)
        )
        if status != _c_abi.SUCCESS:
            # 加载失败：句柄无效，标记为已关闭，避免 __del__ 再去 Unload 一个空句柄。
            self._closed = True
        _raise_for_status("LoadEpair", status, "TdAotRunnerLastError", AotLoadError)
        info = _TdAotRunnerInfo()
        status = library.TdAotRunnerGetInfo(self._handle, ctypes.byref(info))
        if status != _c_abi.SUCCESS:
            # Unload 成功会清空桥层 LastError：先取回 GetInfo 的根因，再卸载句柄。
            detail = _last_error("TdAotRunnerLastError")
            library.TdAotRunnerUnload(self._handle)
            self._closed = True
            _raise_for_status(
                "GetInfo", status, "TdAotRunnerLastError", AotLoadError, detail
            )
        self._input_count = info.input_count
        self._output_count = info.output_count
        self._backend = info.backend.decode()
        self._model_format = info.model_format.decode()

    @property
    def input_count(self) -> int:
        return self._input_count

    @property
    def output_count(self) -> int:
        return self._output_count

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def model_format(self) -> str:
        return self._model_format

    def _ensure_open(self) -> None:
        if self._closed:
            raise AotLoadError("EpairRunner is closed")

    @staticmethod
    def _current_npu_stream():
        """取 torch_npu 当前流句柄；不可用时返回 None 走 ACL 默认流（同步语义）。"""
        try:
            stream = torch.npu.current_stream()
            return getattr(stream, "npu_stream", None) or getattr(
                stream, "cuda_stream", None
            )
        except (AttributeError, RuntimeError):  # torch_npu 未安装或尚未初始化设备
            return None

    def __call__(self, *inputs: torch.Tensor) -> list[torch.Tensor]:
        self._ensure_open()
        if len(inputs) != self._input_count:
            raise ValueError(f"expected {self._input_count} inputs, got {len(inputs)}")
        for tensor in inputs:
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    f"inputs must be torch.Tensor, got {type(tensor).__name__}"
                )
        # 底层 gert::Tensor / OM1 只接受连续 ND 布局：cpu 张量先搬到 npu，再统一 contiguous()，
        # 否则 x.T / x[:, ::2] / x.expand(...) 这类视图会静默读错或越界读。
        tensors = [
            (t if t.device.type == "npu" else t.to("npu")).contiguous() for t in inputs
        ]
        devices = {t.device for t in tensors}
        if len(devices) > 1:
            raise ValueError(
                f"all inputs must be on the same npu device, got {sorted(str(d) for d in devices)}"
            )
        library = _bridge()
        dims_blocks = [list(t.shape) for t in tensors]
        dims_arrays = [(ctypes.c_int64 * len(dims))(*dims) for dims in dims_blocks]
        in_descs = (_TdAotTensorDesc * len(tensors))()
        for i, tensor in enumerate(tensors):
            desc = in_descs[i]
            desc.struct_size = ctypes.sizeof(desc)
            desc.addr = tensor.data_ptr()
            desc.size = tensor.numel() * tensor.element_size()
            desc.dtype_name = str(tensor.dtype).encode()
            desc.dim_count = len(dims_blocks[i])
            desc.dims = ctypes.cast(dims_arrays[i], ctypes.POINTER(ctypes.c_int64))
        out_descs = (_TdAotTensorDesc * self._output_count)()
        config = _TdAotRunnerRunConfig()
        config.struct_size = ctypes.sizeof(config)
        stream = self._current_npu_stream()
        config.stream = stream if stream else None
        config.input_count = len(tensors)
        config.inputs = ctypes.cast(in_descs, ctypes.POINTER(_TdAotTensorDesc))
        config.output_capacity = self._output_count
        config.outputs = ctypes.cast(out_descs, ctypes.POINTER(_TdAotTensorDesc))
        # 输出显存由 runner 拥有，直到下次 Run 或 Unload 才释放。若另一线程在 Run 与 CopyOutput 之间 close()，
        # 桥层 Unload 已释放这块显存，随后的 CopyOutput 就会读到已释放的设备内存；整段持锁把 close() 挡在外面。
        with self._lock:
            self._ensure_open()
            handle = self._handle
            status = library.TdAotRunnerRun(handle, ctypes.byref(config))
            _raise_for_status("Run", status, "TdAotRunnerLastError", AotLoadError)
            outputs = []
            for i in range(self._output_count):
                desc = out_descs[i]
                dtype_name = desc.dtype_name.decode() if desc.dtype_name else ""
                if not dtype_name.startswith("torch."):
                    raise AotLoadError(
                        f"runner output {i} has an unsupported dtype ({dtype_name or 'unknown'})"
                    )
                dtype = getattr(torch, dtype_name.split(".")[-1])
                shape = [desc.dims[j] for j in range(desc.dim_count)]
                out = torch.empty(
                    shape, dtype=dtype, device=tensors[0].device if tensors else "npu"
                )
                status = library.TdAotRunnerCopyOutput(
                    handle, i, out.data_ptr(), out.numel() * out.element_size()
                )
                _raise_for_status(
                    "CopyOutput", status, "TdAotRunnerLastError", AotLoadError
                )
                outputs.append(out)
        return outputs

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                # 桥层 Unload 幂等，重复调用安全；持锁保证不会与进行中的 __call__ 交叉。
                self._closed = True
                handle, self._handle = self._handle, ctypes.c_void_p()
                _bridge().TdAotRunnerUnload(handle)

    def __enter__(self) -> EpairRunner:
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001 - 析构路径不抛出
            pass


def load_epair(path: str | os.PathLike) -> EpairRunner:
    """加载 deployable.epair，返回可直接调用的 :class:`EpairRunner`。"""
    return EpairRunner(path)
