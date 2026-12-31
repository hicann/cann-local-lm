# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Read the public GE protobuf partition of an IMOD container, without loading it."""

import importlib.util
from io import BytesIO
import os
from pathlib import Path
import struct
from threading import Lock


_SCHEMAS = {}
_SCHEMA_LOCK = Lock()


def schema(pbfile):
    # Protobuf registers descriptors while the module executes. Concurrent gear
    # audits must share the first module instance as well as subsequent reads.
    with _SCHEMA_LOCK:
        if pbfile not in _SCHEMAS:
            spec = importlib.util.spec_from_file_location("source_ge_ir_pb2", pbfile)
            pb = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(pb)
            _SCHEMAS[pbfile] = pb
        return _SCHEMAS[pbfile]


def load(path):
    pbfile = Path(
        os.environ.get(
            "GE_PROTO_PY", Path(__file__).resolve().parent / "schema/ge_ir_pb2.py"
        )
    )
    pb = schema(pbfile.resolve(strict=True))
    stream = BytesIO(path) if isinstance(path, bytes) else Path(path).open("rb")
    with stream as f:
        header = f.read(256)
        if len(header) != 256 or header[:4] != b"IMOD":
            raise ValueError(f"Invalid IMOD header: {path}")
        size = len(path) if isinstance(path, bytes) else os.fstat(f.fileno()).st_size
        count = struct.unpack("<I", f.read(4))[0]
        if count < 1 or 260 + 12 * count > size:
            raise ValueError(f"Invalid IMOD partition count: {path}")
        partitions = [struct.unpack("<III", f.read(12)) for _ in range(count)]
        base = f.tell()
        if any(base + offset + extent > size for _, offset, extent in partitions):
            raise ValueError(f"IMOD partition outside file: {path}")
        _, offset, extent = next(p for p in partitions if p[0] == 0)
        f.seek(base + offset)
        model = pb.ModelDef()
        model.ParseFromString(f.read(extent))
    return model, partitions
