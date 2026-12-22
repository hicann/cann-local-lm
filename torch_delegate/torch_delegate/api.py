# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import os
import json
import tempfile
from pathlib import Path
import dataclasses
from typing import Optional

import torch.export
from torch.export import ExportedProgram
from torch._export.serde.serialize import serialize
from typing import Any

from .core.utils import logger
from .converter.patch_pytorch import patch_pytorch, restore_pytorch
from .epair.schema import EpairContents, EpairManifest
from .epair.config import EpairConfig
from .epair.constants import EPAIR_ANNOTATED_MODEL_FILENAME, EPAIR_MANIFEST_FILENAME
from .epair.reader import epair_load
from .epair.writer import EpairWriter
from .lite_context import (
    LiteConversionError,
    LiteExportError,
    active_config,
    check_violations,
    export_lock,
    mark_full_initialized,
    prepare_lite_torchair,
    validate_lite_result,
)

__all__ = [
    "export_to_epair",
    "epair_save",
    "epair_load",
]


_TORCHAIR_MISSING_MESSAGE = (
    "Full EPAIR export requires TorchAir (shipped with torch_npu), but it is not "
    "importable: {detail}. Install a torch_npu build matching your torch version "
    "(torch_npu>=2.9.0) and CANN, then retry; torch_delegate never installs it "
    "automatically. Use lite_export_context() to export without a CANN runtime."
)


def _torchair_dependency_error(exc: BaseException) -> RuntimeError:
    message = _TORCHAIR_MISSING_MESSAGE.format(detail=exc)
    logger.error(message)
    return RuntimeError(message)


def export_to_epair(
    ep: ExportedProgram, config: Optional[EpairConfig] = None
) -> EpairContents:
    """将 PyTorch ExportedProgram 转换为含 Ascend IR 注解的 EpairContents。

    该函数执行以下流程：
    1. Monkey-patch PyTorch 的 do_auto_functionalized 为 v2 版本
    2. 使用 TorchAirGEConverter 将 FX 图节点转换为 Ascend GE IR
    3. 通过 EpairWriter 将 ascend_ir 字段注入 EP JSON
    4. 组装 EpairContents（含 manifest 元数据）

    Args:
        ep: PyTorch ExportedProgram，通过 torch.export.export() 获得。
        config: 转换配置，控制算子分解、模式融合等行为。默认使用 EpairConfig()。

    Returns:
        EpairContents 对象，包含：
        - manifest: 转换统计信息（总节点数、已转换节点数等）
        - ep_json: 含 ascend_ir 注解的 EP JSON dict
        - ep: 可执行的 ExportedProgram

    Raises:
        RuntimeError: 当 torchair 转换失败时抛出；完整导出模式下缺少
            torch_npu/torchair 时同样抛出，并提示安装配套版本（不会自动安装）。
        ValueError: 当 ExportedProgram 格式不合法时抛出。

    Example:
        >>> import torch
        >>> from torch_delegate import export_to_epair, epair_save
        >>> model = MyModel()
        >>> ep = torch.export.export(model, (torch.randn(2, 3),))
        >>> contents = export_to_epair(ep)
        >>> print(f"转换: {contents.manifest.converted_nodes}/{contents.manifest.total_nodes}")
        >>> epair_save(contents, "model.epair")

    Note:
        - 该函数会临时修改 PyTorch 内部函数（do_auto_functionalized），
          调用结束后自动恢复。
        - 转换结果中的 ascend_ir.source 字段标识转换来源：
          "converter" 表示成功转换，空字符串表示 fallback 节点。
    """
    if config is None:
        config = EpairConfig()
    logger.info("Exporting ExportedProgram to epair...")
    with export_lock():
        lite_config = active_config()
        if lite_config is None:
            mark_full_initialized()
        try:
            if lite_config is not None:
                prepare_lite_torchair()
            from .converter.torchair_converter import TorchAirGEConverter
        except ImportError as exc:
            if lite_config is None:
                raise _torchair_dependency_error(exc) from exc
            raise LiteConversionError.from_exception(exc) from exc
        except Exception as exc:
            if lite_config is not None:
                raise LiteConversionError.from_exception(exc) from exc
            raise

        original_func = patch_pytorch()
        logger.debug("PyTorch patched: do_auto_functionalize -> v2")

        try:
            converter = TorchAirGEConverter(config=config)
            try:
                converted_ep = converter.convert_graph(ep)
            except Exception as exc:
                if lite_config is not None and not isinstance(exc, LiteExportError):
                    raise LiteConversionError.from_exception(exc) from exc
                raise
            if lite_config is not None:
                check_violations()
            artifact = serialize(converted_ep)
            for node in converted_ep.graph_module.graph.nodes:
                if node.op == "call_function":
                    torch_fn = node.meta.get("torch_fn")
                    if torch_fn is not None:
                        node.meta["torch_fn"] = torch_fn[:-1]

            ep_json = json.loads(artifact.exported_program)
            writer = EpairWriter(converter)
            ep_json, total_nodes, converted_nodes, cpu_nodes = writer.write(ep_json)
            if lite_config is not None:
                validate_lite_result(ep_json, total_nodes, converted_nodes)

            # Device 归属报告与严格校验
            from .converter.device_decision import (
                log_device_report,
                validate_device_decisions,
            )

            device_decisions = converter.get_device_decisions()
            log_device_report(device_decisions)
            validate_device_decisions(device_decisions, config.require_aten_on_npu)

            logger.info(
                f"Export complete: {converted_nodes}/{total_nodes} nodes converted, {cpu_nodes} cpu nodes"
            )
            cann_version = (
                "unknown" if lite_config is not None else writer._get_cann_version()
            )
            manifest = EpairManifest(
                version=2,
                backend_name="ascend_ge",
                cann_version=cann_version,
                total_nodes=total_nodes,
                converted_nodes=converted_nodes,
                cpu_nodes=cpu_nodes,
            )
            contents = EpairContents(
                manifest=manifest,
                ep_json=ep_json,
                ep=converted_ep,
                decisions=list(device_decisions),
            )
            logger.info("EpairContents created successfully")
            return contents
        finally:
            restore_pytorch(original_func)
            logger.debug("PyTorch restored to original")


_EPAIR_SAVE_FORMATS = ("origin", "aot", "om")


def epair_save(
    contents: EpairContents,
    f: str | os.PathLike,
    *,
    output_format: str = "origin",
    configs: dict[str, Any] | None = None,
) -> None:
    """将 EpairContents 导出为指定格式的产物（导出统一入口）。

    形态对齐 ``torch_tensorrt.save(module, f, output_format=...)``；``configs`` 为 dict，
    对齐 AOTI ``aoti_compile_and_package(ep, package_path, configs)``。两个新参数均为 keyword-only
    且带默认值，既有 ``epair_save(contents, f)`` 调用与产物不变。

    Args:
        contents: export_to_epair() 返回的 EpairContents 对象。
        f: 输出路径。``origin`` / ``aot`` 为 .epair 文件；``om`` 为产物目录。
        output_format: ``"origin"``（默认，annotated.epair）/ ``"aot"``（deployable.epair）/
            ``"om"``（OM 产物目录，供 executorch 等自有运行时）。
        configs: 编译配置，键为 :class:`torch_delegate.aot.AotCompileOptions` 字段名加 ``overwrite``
            （bool，默认 False）；仅 ``aot`` / ``om`` 有效，未知键抛 ``TypeError``。

    Raises:
        ValueError: ``output_format`` 非法，或 ``origin`` 时给出了非空 ``configs``。
        TypeError: ``configs`` 含未知键，或 ``contents`` 类型不符。
        NotImplementedError: ``om`` 遇含 fallback 节点的模型，或 CANN 不支持所请求的格式。
        FileExistsError: 产物已存在且 ``overwrite`` 为 False（仅 ``aot`` / ``om``）。
        OSError: 文件写入失败。

    Example:
        >>> epair_save(contents, "model.epair")  # 现状行为
        >>> epair_save(contents, "model.epair", output_format="aot",
        ...            configs={"soc_version": "Ascend910B2"})
    """
    if output_format not in _EPAIR_SAVE_FORMATS:
        raise ValueError(
            f"output_format must be one of {_EPAIR_SAVE_FORMATS}, got {output_format!r}"
        )
    if output_format == "origin":
        if configs:
            raise ValueError("configs is only valid for output_format 'aot' / 'om'")
        _epair_save_origin(contents, f)
        return
    from .aot import export_om  # 延迟导入，避免包初始化期循环导入

    if not isinstance(contents, EpairContents):
        raise TypeError(
            f"contents must be EpairContents, got {type(contents).__name__}"
        )
    if output_format == "om":
        # export_om 自行解析选项：om 路径下 external_weight_dir 只是收集目录，允许与 reuse_existing_session 同时设置；
        # configs 中的 overwrite 由它透传，不能在这里先行弹掉。
        export_om(contents, f, configs)
        return
    # aot：C++ CompileDeployable 以 annotated.epair 文件为输入，先落临时文件再编译。
    from .aot import compile_epair_file, resolve_options

    options, overwrite = resolve_options(configs)

    output = Path(f)
    if output.exists() and not overwrite:
        raise FileExistsError(
            f"output already exists (pass overwrite=True to replace): {output}"
        )
    with tempfile.TemporaryDirectory(prefix="td_aot_save_") as workdir:
        annotated = os.path.join(workdir, "annotated.epair")
        _epair_save_origin(contents, annotated)
        compile_epair_file(annotated, output, options, overwrite)


def _epair_save_origin(contents: EpairContents, f: str | os.PathLike) -> None:
    """将 EpairContents 序列化为 annotated .epair 文件（``output_format="origin"`` 的现状行为）。

    .epair 文件是 PT2 兼容的 ZIP 归档，包含：
    - models/model.json: 标准 EP JSON
    - data/weights/: 模型权重
    - extra/epair_manifest.json: 转换元数据
    - extra/ep_json_with_ascend_ir.json: 含 ascend_ir 注解的 EP JSON

    Args:
        contents: export_to_epair() 返回的 EpairContents 对象。
        f: 输出文件路径，支持 str 或 os.PathLike。建议以 .epair 为后缀。

    Raises:
        OSError: 当文件写入失败时抛出。
        TypeError: 当 contents 不是 EpairContents 类型时抛出。

    Example:
        >>> from torch_delegate import export_to_epair, epair_save
        >>> contents = export_to_epair(ep)
        >>> epair_save(contents, "model.epair")

    Note:
        .epair 文件可被标准 PT2 工具部分读取（忽略 ascend_ir 字段即可），
        也可通过 epair_load() 完整加载。
    """
    logger.info(f"Saving epair to {f}")
    manifest_dict = dataclasses.asdict(contents.manifest)
    # annotated manifest 保持与改动前字节级一致：不写出可选扩展字段。
    if manifest_dict.get("epair_kind") == "annotated":
        manifest_dict.pop("epair_kind", None)
    if not manifest_dict.get("compile"):
        manifest_dict.pop("compile", None)
    extra_files = {
        EPAIR_MANIFEST_FILENAME: json.dumps(manifest_dict),
        EPAIR_ANNOTATED_MODEL_FILENAME: json.dumps(contents.ep_json),
    }
    torch.export.save(contents.ep, f, extra_files=extra_files)
    logger.info(f"Epair saved successfully to {f}")
