# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from executorch.exir._serialize._named_data_store import NamedDataStore
from executorch.exir.backend.backend_details import (
    BackendDetails,
    PreprocessResult,
)
from executorch.exir.backend.compile_spec_schema import CompileSpec
from torch.export import ExportedProgram

from .artifacts.builder import check_manifest_set
from .artifacts.manifest import Manifest
from .compiler import compile_partition, new_staging_root
from .compiler.compile_spec import AscendCompileOptions
from .shared.constants import DISCOVERY_MANIFEST_KEY


_compilation_manifests: ContextVar[list[Manifest] | None] = ContextVar(
    "ascend_compilation_manifests", default=None
)
_compilation_store: ContextVar[NamedDataStore | None] = ContextVar(
    "ascend_compilation_store", default=None
)


@contextmanager
def compilation_session():
    """Share compiled weights and validate contracts across sequential methods."""
    if _compilation_manifests.get() is not None:
        raise RuntimeError("nested Ascend compilation sessions are unsupported")
    manifests = []
    token = _compilation_manifests.set(manifests)
    store_token = _compilation_store.set(NamedDataStore())
    try:
        yield
        check_manifest_set(manifests)
    finally:
        _compilation_store.reset(store_token)
        _compilation_manifests.reset(token)


def _encode_manifest(manifest: Manifest, store: NamedDataStore) -> bytes:
    payload = manifest.to_bytes()
    config = manifest.decoding
    if (
        config is not None
        and config.package is not None
        and manifest.delegate_index == 0
        and manifest.method == config.methods["prefill"]
    ):
        # Make the actual delegate manifest discoverable before loading any NPU methods.
        store.add_named_data(DISCOVERY_MANIFEST_KEY, payload)
    return payload


class AscendBackend(BackendDetails):
    """ExecuTorch lowering entry points for the Ascend backend."""

    @staticmethod
    def preprocess(
        edge_program: ExportedProgram,
        compile_specs: list[CompileSpec],
    ) -> PreprocessResult:
        """Compile one delegated partition and return its referenced named data."""
        specs = AscendCompileOptions.model_validate_json(bytes(compile_specs[0].value))
        store = _compilation_store.get() or NamedDataStore()
        with new_staging_root() as staging:
            manifest = compile_partition(edge_program, specs, store, Path(staging))
        collection = _compilation_manifests.get()
        if collection is not None:
            collection.append(manifest)
        payload = _encode_manifest(manifest, store)
        return PreprocessResult(
            processed_bytes=payload,
            data_store_output=store.get_named_data_store_output(),
        )

    @classmethod
    def preprocess_multimethod(
        cls,
        edge_programs: dict[str, list[ExportedProgram]],
        compile_specs: dict[str, list[list[CompileSpec]]],
    ) -> dict[str, list[PreprocessResult]]:
        """Compile all methods against one store and validate shared state.

        A single ``NamedDataStore`` lets content-addressed models and weights be
        emitted once even when prefill and decode partitions reference the same
        payload. Keep typed manifests until their shared-state metadata and reset
        ownership agree, then serialize each delegate exactly once.
        """
        store = _compilation_store.get() or NamedDataStore()
        manifests_by_method: dict[str, list[Manifest]] = {}
        with new_staging_root() as staging:
            staging_root = Path(staging)
            for method_name, programs in edge_programs.items():
                manifests_by_method[method_name] = []
                for program, raw_specs in zip(
                    programs, compile_specs[method_name], strict=True
                ):
                    specs = AscendCompileOptions.model_validate_json(
                        bytes(raw_specs[0].value)
                    )
                    manifest = compile_partition(program, specs, store, staging_root)
                    manifests_by_method[method_name].append(manifest)

        manifests = [
            manifest for values in manifests_by_method.values() for manifest in values
        ]
        collection = _compilation_manifests.get()
        if collection is None:
            check_manifest_set(manifests)
        else:
            collection.extend(manifests)
        encoded = {
            name: [_encode_manifest(manifest, store) for manifest in group]
            for name, group in manifests_by_method.items()
        }
        output = store.get_named_data_store_output()
        return {
            name: [
                PreprocessResult(processed_bytes=data, data_store_output=output)
                for data in group
            ]
            for name, group in encoded.items()
        }
