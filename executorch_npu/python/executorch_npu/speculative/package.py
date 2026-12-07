# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Read and publish DFlash packages with an embedded prefill delegate manifest."""

from __future__ import annotations

import hashlib
import mmap
import os
import struct
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, TYPE_CHECKING

from ..artifacts.manifest import Manifest
from ..shared.constants import (
    BACKEND_ID,
    DFLASH_ARTIFACT_ABI,
    DISCOVERY_MANIFEST_KEY,
    FRAMING_MAGIC,
    FRAMING_VERSION,
    MAX_MANIFEST_BYTES,
    PTD_FILE_TAG,
)


if TYPE_CHECKING:
    from executorch.exir._serialize.generated.executorch_flatbuffer.Program import (
        Program,
    )


ARTIFACT_FILES = ("model.pte", f"{PTD_FILE_TAG}.ptd")
_FRAME = struct.Struct("<4sHI")
_HASH_CHUNK = 1024 * 1024
_INDEX_ERRORS = (AttributeError, IndexError, struct.error, OverflowError)


def _manifest(payload: bytes) -> Manifest:
    if not _FRAME.size <= len(payload) <= _FRAME.size + MAX_MANIFEST_BYTES:
        raise ValueError("invalid ASCD manifest size")
    magic, version, length = _FRAME.unpack_from(payload)
    if (magic, version, length) != (
        FRAMING_MAGIC,
        FRAMING_VERSION,
        len(payload) - _FRAME.size,
    ):
        raise ValueError("invalid ASCD manifest framing")
    return Manifest.model_validate_json(payload[_FRAME.size :])


def _read_manifest(stream, span):
    start, end = span
    if end - start > MAX_MANIFEST_BYTES + _FRAME.size:
        raise ValueError("oversized ASCD manifest")
    stream.seek(start)
    return _manifest(stream.read(end - start))


@dataclass
class _PteIndex:
    program: Program
    stream: BinaryIO
    segment_base: int
    file_size: int
    named: dict[str, tuple[int, int]] = field(init=False)
    discovery: Manifest = field(init=False)

    def __post_init__(self):
        self.named = self.named_segments()

    def read_discovery(self):
        if DISCOVERY_MANIFEST_KEY not in self.named:
            raise ValueError("PTE has no embedded DFlash package manifest")
        self.discovery = _read_manifest(self.stream, self.named[DISCOVERY_MANIFEST_KEY])
        config = self.discovery.decoding
        if config is None or config.package is None:
            raise ValueError("missing decoding.package in discovery manifest")
        if (
            self.discovery.method,
            self.discovery.delegate_index,
            self.discovery.acl_soc_name,
        ) != (config.methods["prefill"], 0, config.package.soc):
            raise ValueError("invalid prefill discovery manifest")

    def segment(self, index):
        if not 0 <= index < self.program.SegmentsLength():
            raise ValueError("invalid PTE segment index")
        segment = self.program.Segments(index)
        start = self.segment_base + segment.Offset()
        end = start + segment.Size()
        if not self.segment_base <= start <= end <= self.file_size:
            raise ValueError("PTE segment outside artifact")
        return start, end

    def named_segments(self):
        result = {}
        for i in range(self.program.NamedDataLength()):
            entry = self.program.NamedData(i)
            key = entry.Key().decode("utf-8")
            if key in result:
                raise ValueError(f"duplicate PTE named data: {key}")
            result[key] = self.segment(entry.SegmentIndex())
        return result

    def delegates(self):
        count = self.program.ExecutionPlanLength()
        plans = (self.program.ExecutionPlan(i) for i in range(count))
        by_name = {plan.Name().decode("utf-8"): plan for plan in plans}
        required = set(self.discovery.decoding.methods.values())
        if count != len(required) or by_name.keys() != required:
            raise ValueError("PTE methods differ from decoding contract")
        for name, plan in by_name.items():
            for ordinal in range(plan.DelegatesLength()):
                delegate = plan.Delegates(ordinal)
                if delegate.Id() == BACKEND_ID.encode():
                    yield name, ordinal, self.delegate_manifest(delegate.Processed())

    def delegate_manifest(self, processed):
        from executorch.exir.schema import DataLocation

        index = processed.Index()
        if processed.Location() == DataLocation.SEGMENT:
            return _read_manifest(self.stream, self.segment(index))
        if processed.Location() != DataLocation.INLINE or not (
            0 <= index < self.program.BackendDelegateDataLength()
        ):
            raise ValueError("invalid PTE delegate reference")
        inline = self.program.BackendDelegateData(index)
        if not _FRAME.size <= inline.DataLength() <= MAX_MANIFEST_BYTES + _FRAME.size:
            raise ValueError("invalid ASCD manifest size")
        return _manifest(inline.DataAsNumpy().tobytes())


def _check_blob(stream, span, size, digest, label):
    start, end = span
    if end - start != size:
        raise ValueError(f"{label} identity mismatch")
    stream.seek(start)
    checksum = hashlib.sha256()
    remaining = size
    while remaining:
        chunk = stream.read(min(_HASH_CHUNK, remaining))
        if not chunk:
            raise ValueError(f"{label} identity mismatch")
        checksum.update(chunk)
        remaining -= len(chunk)
    if checksum.hexdigest() != digest:
        raise ValueError(f"{label} identity mismatch")


def _check_methods(index):
    weights, verified_models, methods = {}, {}, set()
    config = index.discovery.decoding
    artifact_abi = index.discovery.runtime_protocol.artifact_abi
    for name, ordinal, manifest in index.delegates():
        if manifest.delegate_index != ordinal:
            raise ValueError(f"invalid delegate ordinal: {name}")
        if manifest.runtime_protocol.artifact_abi != artifact_abi:
            raise ValueError(f"delegate artifact ABI differs from discovery: {name}")
        if (manifest.method, manifest.decoding, manifest.acl_soc_name) != (
            name,
            config,
            config.package.soc,
        ):
            raise ValueError(f"delegate contract differs from package manifest: {name}")
        if (
            name == config.methods["prefill"]
            and ordinal == 0
            and manifest != index.discovery
        ):
            raise ValueError("discovery manifest differs from prefill delegate")
        methods.add(name)
        model = manifest.model
        if model.named_data_key not in index.named:
            raise ValueError(f"missing OM: {model.named_data_key}")
        span = index.named[model.named_data_key]
        identity = (model.nbytes, model.sha256)
        if span not in verified_models:
            _check_blob(index.stream, span, *identity, f"{name} OM")
            verified_models[span] = identity
        elif verified_models[span] != identity:
            raise ValueError(f"{name} OM identity mismatch")
        for group in manifest.weight_groups:
            identity = (group.total_nbytes, group.sha256)
            if (
                group.weight_group_key != f"ascend.weights.{group.sha256}"
                or weights.setdefault(group.weight_group_key, identity) != identity
            ):
                raise ValueError(
                    f"inconsistent weight identity: {group.weight_group_key}"
                )
    if methods != set(config.methods.values()):
        raise ValueError("PTE methods differ from decoding contract")
    return weights


@contextmanager
def _open_pte(directory):
    from executorch.exir._serialize._flatbuffer_program import (
        _patch_generated_flatbuffer_aliases,
    )
    from executorch.exir._serialize._program import _get_extended_header
    from executorch.exir._serialize.generated.executorch_flatbuffer.Program import (
        Program,
    )

    # Use the same generated-table initialization as ExecuTorch's deserializer.
    # Only map the program index here; the OM and weight segments stay on disk.
    _patch_generated_flatbuffer_aliases()
    with (directory / ARTIFACT_FILES[0]).open("rb") as stream:
        prefix = stream.read(64)
        if prefix[4:8] != b"ET12":
            raise ValueError("invalid ExecuTorch PTE")
        header = _get_extended_header(prefix)
        if header is None:
            raise ValueError("PTE has no embedded DFlash package manifest")
        size = os.fstat(stream.fileno()).st_size
        if not 0 < header.program_size <= header.segment_base_offset <= size:
            raise ValueError("invalid PTE extended header")
        # The generated accessors visit only index entries needed by this operation.
        # Mapping just the table also bounds every FlatBuffer access to the index.
        with mmap.mmap(
            stream.fileno(), header.program_size, access=mmap.ACCESS_READ
        ) as table:
            try:
                index = _PteIndex(
                    Program.GetRootAs(table), stream, header.segment_base_offset, size
                )
                index.read_discovery()
            except _INDEX_ERRORS as error:
                raise ValueError("invalid PTE FlatBuffer index") from error
            yield index


def _check_weights(path, expected):
    from executorch.extension.flat_tensor.serialize.serialize import (
        _deserialize_to_flat_tensor,
        FlatTensorHeader,
    )

    with path.open("rb") as stream:
        prefix = stream.read(64)
        if prefix[4:8] != b"FT01":
            raise ValueError("invalid PTD header or size")
        header = FlatTensorHeader.from_bytes(prefix[8:])
        index_size = header.flatbuffer_offset + header.flatbuffer_size
        file_size = os.fstat(stream.fileno()).st_size
        if (
            not header.is_valid()
            or not 0 < index_size <= header.segment_base_offset
            or header.segment_base_offset + header.segment_data_size != file_size
        ):
            raise ValueError("invalid PTD header or size")
        with mmap.mmap(stream.fileno(), index_size, access=mmap.ACCESS_READ) as table:
            index = _deserialize_to_flat_tensor(table)
        actual = {entry.key: entry.segment_index for entry in index.named_data}
        if actual.keys() != expected.keys() or len(actual) != len(index.named_data):
            raise ValueError("PTD weight groups differ from PTE manifest")
        for key, (size, digest) in expected.items():
            if not 0 <= actual[key] < len(index.segments):
                raise ValueError(f"invalid PTD segment for {key}")
            segment = index.segments[actual[key]]
            start = header.segment_base_offset + segment.offset
            end = start + segment.size
            if not header.segment_base_offset <= start <= end <= file_size:
                raise ValueError(f"{key} weight identity mismatch")
            _check_blob(stream, (start, end), size, digest, f"{key} weight")


def _metadata(config):
    return config.package.model_dump() | {
        "decoding": config.model_dump(exclude_none=True)
    }


def _verify_package(directory, index):
    try:
        weights = _check_methods(index)
    except _INDEX_ERRORS as error:
        raise ValueError("invalid PTE delegate index") from error
    _check_weights(directory / ARTIFACT_FILES[1], weights)


def read_package(directory: Path, *, verify: bool = True) -> dict:
    """Read the decoding contract and optionally verify all referenced artifacts."""
    with _open_pte(directory) as index:
        if verify:
            _verify_package(directory, index)
        return _metadata(index.discovery.decoding)


@contextmanager
def staged_package(destination: Path):
    destination = destination.absolute()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{destination.name}-", dir=destination.parent
    ) as tmp:
        stage = Path(tmp)
        yield stage
        with _open_pte(stage) as index:
            if index.discovery.runtime_protocol.artifact_abi != DFLASH_ARTIFACT_ABI:
                raise ValueError(
                    f"publishing DFlash requires artifact ABI {DFLASH_ARTIFACT_ABI}"
                )
            _verify_package(stage, index)
        if destination.exists():
            raise FileExistsError(destination)
        os.rename(stage, destination)
