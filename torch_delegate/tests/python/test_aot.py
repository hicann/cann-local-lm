# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""aot.py：选项映射 / 异常映射 / 内部桥 ctypes 冒烟（需要 backend so 的用例在缺 CANN 环境下跳过）。"""

import ctypes
import re
import threading
from pathlib import Path

import pytest
import torch

from torch_delegate import aot as aot_module
from torch_delegate.aot import AotCompileOptions, resolve_options


def test_resolve_options_defaults_and_overrides() -> None:
    options, overwrite = resolve_options(
        {"soc_version": "Ascend910B2"}, keep_intermediates=True, overwrite=True
    )
    assert options.soc_version == "Ascend910B2"
    assert options.backend == "ge_aot" and options.model_format == "om"
    assert options.keep_intermediates is True
    assert overwrite is True
    assert options.global_options == {} and options.build_options == {}


def test_resolve_options_rejects_unknown_keys_and_bad_types() -> None:
    with pytest.raises(TypeError, match="Unknown AotCompileOptions keys"):
        resolve_options({"typo": 1})
    with pytest.raises(TypeError, match="must be a dict"):
        resolve_options({"build_options": "input_shape"})


def test_resolve_options_rejects_reuse_with_global_options() -> None:
    with pytest.raises(ValueError, match="reuse_existing_session"):
        resolve_options(
            {"reuse_existing_session": True, "global_options": {"ge.graphRunMode": "0"}}
        )
    options, _ = resolve_options({"reuse_existing_session": True})
    assert options.reuse_existing_session is True


def test_td_compile_options_layout_and_json_mapping() -> None:
    options = AotCompileOptions(
        soc_version="Ascend910B2",
        global_options={"ge.graphRunMode": "0"},
        build_options={"input_shape": "1~32,1024"},
        external_weight_dir="/tmp/w",
        reuse_existing_session=False,
        keep_intermediates=True,
    )
    native = aot_module._td_compile_options(options)
    assert native.struct_size == ctypes.sizeof(native)
    assert native.soc_version == b"Ascend910B2"
    assert json_keys(native.global_options_json) == ["ge.graphRunMode"]
    assert json_keys(native.build_options_json) == ["input_shape"]
    assert native.external_weight_dir == b"/tmp/w"
    assert (
        native.reuse_existing_session == 0
        and native.keep_intermediates == 1
        and native.reserved == 0
    )


def json_keys(raw: bytes | None) -> list[str]:
    import json

    return sorted(json.loads(raw)) if raw else []


def _bridge_or_skip():
    try:
        return aot_module._bridge()
    except aot_module.AotCompileError as exc:
        pytest.skip(f"backend so without AOT bridges: {exc}")


def test_compiler_bridge_rejects_struct_size_zero() -> None:
    """struct_size=0 不能静默丢弃全部选项：非法选项在 Create 即返回 INVALID_PARAM，且不产出句柄。"""
    _bridge_or_skip()
    options = AotCompileOptions(soc_version="Ascend910B2")
    native = aot_module._td_compile_options(options)
    native.struct_size = 0
    library = aot_module._bridge()
    handle = ctypes.c_void_p(1)
    status = library.TdEpairCompilerCreate(ctypes.byref(native), ctypes.byref(handle))
    assert status == 2  # INVALID_PARAM，而不是忽略选项或推迟到首次编译才报错
    assert not handle  # 失败时句柄置空，调用方不会拿到半有效对象
    assert library.TdEpairCompilerLastError()  # 失败原因可通过 LastError 读取
    assert library.TdEpairCompilerDestroy(None) == 0  # 空句柄 Destroy 幂等


def test_load_epair_rejects_missing_file() -> None:
    _bridge_or_skip()
    with pytest.raises((ValueError, aot_module.AotLoadError)):
        aot_module.load_epair("/nonexistent/deployable.epair")


def test_bridge_handle_argtypes_follow_c_signatures() -> None:
    """句柄参数必须是单级 c_void_p：C 头中只有 Create/Acquire/Load 的第二个参数是 Handle **。"""
    library = _bridge_or_skip()
    double_pointer = {
        "TdEpairCompilerCreate",
        "TdGeOfflineSessionAcquire",
        "TdModelArtifactBuilderCreate",
        "TdAotRunnerLoad",
    }
    handle_functions = [
        "TdEpairCompilerCompileDeployable",
        "TdEpairCompilerDestroy",
        "TdGeOfflineSessionRelease",
        "TdModelArtifactBuilderBuild",
        "TdModelArtifactBuilderDestroy",
        "TdAotRunnerGetInfo",
        "TdAotRunnerRun",
        "TdAotRunnerCopyOutput",
        "TdAotRunnerSynchronize",
        "TdAotRunnerUnload",
    ]
    for name in handle_functions:
        assert getattr(library, name).argtypes[0] is ctypes.c_void_p, name
    for name in double_pointer:
        assert getattr(library, name).argtypes[-1] is ctypes.POINTER(ctypes.c_void_p), (
            name
        )


_CXX_TYPE_TO_CTYPES = {
    "uint64_t": ctypes.c_uint64,
    "const char *": ctypes.c_char_p,
    "int32_t": ctypes.c_int32,
}


def _cxx_header_dir() -> Path | None:
    # 源码树：tests/python -> torch_delegate/csrc/inc/external/torch_delegate；已安装布局：包目录下 inc/。
    candidates = [
        Path(__file__).resolve().parents[2]
        / "csrc"
        / "inc"
        / "external"
        / "torch_delegate",
        Path(aot_module.__file__).resolve().parent / "inc" / "torch_delegate",
    ]
    for candidate in candidates:
        if (candidate / "epair_compiler.h").is_file():
            return candidate
    return None


def _cxx_option_fields(header: str, struct: str) -> list[tuple[str, type]]:
    """解析 C++ 选项结构体的 (字段名, ctypes 类型) 列表，作为 ctypes 镜像的权威来源。"""
    text = (_cxx_header_dir() / header).read_text(encoding="utf-8")  # type: ignore[operator]
    body = re.search(r"struct %s \{(.*?)\};" % struct, text, re.S)
    assert body is not None, f"{struct} not found in {header}"
    fields = []
    for ctype, name in re.findall(
        r"^\s*(uint64_t|const char \*|int32_t)\s*(\w+)\s*[=;]", body.group(1), re.M
    ):
        fields.append((name, _CXX_TYPE_TO_CTYPES[ctype]))
    return fields


def test_td_options_layout_matches_cxx_structs() -> None:
    # ctypes 镜像必须与 C++ 头文件逐字段一致（顺序 + 类型宽度）：按 offsetof 读取的 C++ 侧对字段错位零容忍，
    # 仅比较 sizeof 会漏掉"字段集合不同但总宽相同"的漂移（例如多出/少掉一个指针字段）。
    if _cxx_header_dir() is None:
        pytest.skip("C++ option headers are not available in this layout")
    for header, struct, mirror in (
        ("epair_compiler.h", "TdCompileOptions", aot_module._TdCompileOptions),
        (
            "model_artifact_builder.h",
            "TdArtifactOptions",
            aot_module._TdArtifactOptions,
        ),
    ):
        expected = _cxx_option_fields(header, struct)
        assert expected, f"no fields parsed for {struct}"
        assert [(name, ctype) for name, ctype in mirror._fields_] == expected, struct
        # 与 C++ 的 static_assert(sizeof(...) == N) 同源。
        assert (
            ctypes.sizeof(mirror)
            == {"TdCompileOptions": 80, "TdArtifactOptions": 40}[struct]
        )


def test_resolve_options_om_path_allows_reuse_with_weight_dir() -> None:
    options, overwrite = resolve_options(
        {
            "reuse_existing_session": True,
            "external_weight_dir": "/tmp/w",
            "overwrite": True,
        },
        om_path=True,
    )
    assert options.reuse_existing_session is True and overwrite is True
    with pytest.raises(ValueError, match="reuse_existing_session"):
        resolve_options(
            {"reuse_existing_session": True, "global_options": {"a": "b"}}, om_path=True
        )


def test_compile_epair_file_keeps_root_cause_after_destroy(tmp_path) -> None:
    """CompileDeployable 失败后 Destroy 会清空桥层 LastError：异常信息仍须带出根因，不能只剩裸状态码。"""
    _bridge_or_skip()
    output = tmp_path / "out.epair"
    with pytest.raises((ValueError, aot_module.AotCompileError)) as record:
        aot_module.compile_epair_file(
            tmp_path / "missing.epair", output, aot_module.AotCompileOptions()
        )
    assert "detail=" in str(record.value)
    assert not output.exists()


def test_runner_call_and_close_are_serialized(monkeypatch) -> None:
    """__call__ 的 Run→CopyOutput 与 close() 的 Unload 必须互斥：桥层互斥只覆盖单次调用，Unload 不能插在中间。

    桥函数用 Python 回调替代（CPU 环境没有 NPU），CopyOutput 内停住以制造并发窗口。
    """
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *args, **kwargs: self)
    calls: list[str] = []
    in_copy_output = threading.Event()
    release = threading.Event()

    class FakeBridge:
        def TdAotRunnerLoad(self, path, handle):
            handle._obj.value = 1
            return 0

        def TdAotRunnerGetInfo(self, handle, info):
            info._obj.input_count = 1
            info._obj.output_count = 1
            info._obj.backend = b"ge_aot"
            info._obj.model_format = b"om"
            return 0

        def TdAotRunnerRun(self, handle, config):
            calls.append("Run")
            # 与真实桥一致：输出描述符（dtype / 形状）由 Run 写回传入的 outputs 数组。
            desc = config._obj.outputs[0]
            desc.dtype_name = b"torch.float32"
            desc.dim_count = 0
            return 0

        def TdAotRunnerCopyOutput(self, handle, index, addr, size):
            calls.append("CopyOutput")
            in_copy_output.set()
            assert release.wait(5)
            return 0

        def TdAotRunnerUnload(self, handle):
            calls.append("Unload")
            return 0

    monkeypatch.setattr(aot_module, "_bridge", lambda: FakeBridge())
    runner = aot_module.EpairRunner("fake.epair")
    worker = threading.Thread(target=lambda: runner(torch.zeros(4)))
    worker.start()
    assert in_copy_output.wait(5)
    closer = threading.Thread(target=runner.close)
    closer.start()
    # CopyOutput 返回之前，close() 必须被挡在锁外，不能先 Unload 掉输出显存。
    closer.join(0.2)
    assert closer.is_alive()
    assert "Unload" not in calls
    release.set()
    worker.join(5)
    closer.join(5)
    assert calls == ["Run", "CopyOutput", "Unload"]
    with pytest.raises(aot_module.AotLoadError, match="closed"):
        runner(torch.zeros(4))
