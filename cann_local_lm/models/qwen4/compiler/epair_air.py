# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Lower static Qwen4 EPair graphs to AIR without embedding the decode bank."""

import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from graph.epair_link import link_omc

from compiler.schema import ge_ir_pb2 as ge

_GRAPH = "prefill_ep_json_with_ascend_ir.json"
# EPair type -> (protobuf type, GE runtime type, bytes per element).
_TYPES = {
    1: (ge.DT_UINT8, 4, 1),
    2: (ge.DT_INT8, 2, 1),
    6: (ge.DT_FLOAT16, 1, 2),
    7: (ge.DT_FLOAT, 0, 4),
    100: (ge.DT_UINT64, 10, 8),
}
_CONTROLS = {4: 4, 5: 8}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _stage(directory, layout, work):
    document = _read(directory / _GRAPH)
    module = document["graph_module"]
    index = _read(directory / "weight_info.json")
    params = index["graphs"]["prefill"]
    controls, blobs, aliases = {}, {}, {}
    with (work / "data.bin").open("xb") as stream:
        for spec in module["signature"]["input_specs"]:
            if "parameter" not in spec:
                continue
            name = spec["parameter"]["parameter_name"]
            value = module["graph"]["tensor_values"][name]
            dtype = value["dtype"]
            digest = params.pop(name)
            blob = index["blobs"][digest]
            if dtype in _TYPES:
                aliases[name] = digest
                spec.clear()
                spec["user_input"] = {"arg": {"as_tensor": {"name": name}}}
                continue
            if dtype not in _CONTROLS:
                raise ValueError(f"Unexpected constant {name}")
            size = math.prod(d["as_int"] for d in value["sizes"]) * _CONTROLS[dtype]
            if size != blob["size"] or not 0 < size <= 1 << 20:
                raise ValueError(f"Unexpected control size for {name}")
            controls[name] = digest
            if digest not in blobs:
                with (directory / blob["bin"]).open("rb") as src:
                    src.seek(blob["offset"])
                    data = src.read(size)
                if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError(f"Control digest mismatch for {name}")
                blobs[digest] = dict(blob, bin="data.bin", offset=stream.tell())
                stream.write(data)
    if params:
        raise ValueError("Unreferenced EPair parameters")
    (work / _GRAPH).write_text(json.dumps(document))
    (work / "weight_info.json").write_text(
        json.dumps({"graphs": {"prefill": controls}, "blobs": blobs})
    )
    return (
        aliases,
        {d: layout[d] for d in set(aliases.values())},
        module["graph"]["tensor_values"],
    )


def _bind(model, aliases, layout, tensors):
    (graph,) = model.graph
    ports = [p for p in graph.input if p.removesuffix(":0") not in aliases]
    graph.input[:] = ports
    pending = set(aliases)
    for node in graph.op:
        if node.type != "Data":
            continue
        if node.name not in aliases:
            node.attr["index"].i = ports.index(node.name + ":0")
            continue
        pending.remove(node.name)
        digest = aliases[node.name]
        span, tensor = layout[digest], tensors[node.name]
        dtype, runtime, width = _TYPES[tensor["dtype"]]
        shape = [d["as_int"] for d in tensor["sizes"]]
        (desc,) = node.output_desc
        if (
            desc.dtype != dtype
            or desc.layout != "ND"
            or list(desc.shape.dim) != shape
            or min(shape) <= 0
            or math.prod(shape) * width != span["size"]
        ):
            raise ValueError(f"Invalid AIR descriptor for {node.name}")
        node.type = "FileConstant"
        del node.input[:]
        del node.input_desc[:]
        node.attr.clear()
        node.attr["_output_name_key"].list.s.append(b"y")
        node.attr["_output_name_key"].list.val_type = 1
        node.attr["_output_name_value"].list.i.append(0)
        node.attr["_output_name_value"].list.val_type = 2
        node.attr["_value_sha256"].s = digest.encode("ascii")
        node.attr["location"].s = b""
        node.attr["dtype"].dt = runtime
        node.attr["offset"].i = span["offset"]
        node.attr["length"].i = span["size"]
        for key in ("original_shape", "shape"):
            node.attr[key].list.i.extend(shape)
            node.attr[key].list.val_type = 2
    if pending:
        raise ValueError(f"Missing AIR weights: {sorted(pending)}")


def _signature(op, kind, inputs, outputs):
    op.type = kind
    op.attr.clear()
    op.is_input_const[:] = op.attr["is_input_const"].list.b[:] = [False] * len(op.input)
    for prefix, names in (("input", inputs), ("output", outputs)):
        keys = [n.encode() for n in names]
        op.attr[f"_{prefix}_name_key"].list.s.extend(keys)
        op.attr[f"_{prefix}_name_value"].list.i.extend(range(len(names)))
        op.attr[f"_ir_{prefix}s_key"].list.s.extend(keys)
        op.attr[f"_ir_{prefix}s_value"].list.i.extend([0] * len(names))


def _lower_concat(op):
    axis, count = op.attr["concat_dim"].i, len(op.input)
    if not 2 <= count <= 16 or op.attr["N"].i != count or len(op.input_desc) != count:
        raise ValueError(f"Unsupported join for {op.name}")
    for _ in range(16 - count):
        op.input.append(op.input[0])
        op.input_desc.add().CopyFrom(op.input_desc[0])
    _signature(op, "ConcatLocalLM", [f"x{i}" for i in range(16)], ["y"])
    op.attr["_ir_attr_names"].list.s.extend([b"count", b"axis"])
    op.attr["count"].i = count
    op.attr["axis"].i = axis


def _lower_controls(graph):
    """Keep position arithmetic, gathers and joins on the X90 AI Core."""
    nodes = {op.name: op for op in graph.op}
    live = nodes["model_calc_live"]
    extent = nodes["model_calc_extent"]
    if (
        live.type != "Add"
        or list(live.input) != ["output_pos:0", "const_one_i32:0"]
        or nodes["const_one_i32"].attr["value"].t.data != bytes([1, 0, 0, 0])
        or extent.type != "ConcatD"
        or extent.attr["concat_dim"].i != 0
        or list(extent.input) != ["model_start_pos:0", "model_calc_live:0"]
    ):
        raise ValueError("Unexpected position controls")
    if "model_calc_extent:0" in graph.output:
        raise ValueError("Cannot replace a public extent port")
    live.input[:] = [extent.input[0], live.input[0]]
    live.output_desc.add().CopyFrom(extent.output_desc[0])
    _signature(live, "SequenceExtentLocalLM", ["start", "last"], ["live", "extent"])
    for op in graph.op:
        if op.name == extent.name:
            continue
        for i, source in enumerate(op.input):
            if source == "model_calc_extent:0":
                op.input[i] = "model_calc_live:1"
        if op.type == "GatherV2":
            axis = nodes[op.input[2].split(":")[0]]
            if (
                axis.type != "Const"
                or op.input_desc[2].dtype != ge.DT_INT32
                or axis.attr["value"].t.data != bytes(4)
                or op.attr["batch_dims"].i
            ):
                raise ValueError(f"Unsupported gather axis for {op.name}")
            del op.input[2:]
            del op.input_desc[2:]
            _signature(op, "GatherLocalLM", ["x", "indices"], ["y"])
        elif op.type == "ConcatD":
            _lower_concat(op)
    graph.op.remove(extent)


def _transfer_constants(op, rows, cast, slices):
    x, y = op.input_desc[0], op.output_desc[0]
    shape = tuple(x.shape.dim)
    key = x.dtype, shape
    constants = []
    if op.type == "Cast" and key in cast:
        expected = cast[key], shape
    elif (
        op.type == "Transpose"
        and x.dtype == ge.DT_FLOAT16
        and shape in ((rows, 16, 256), (16, rows, 256))
    ):
        constants = [(1, 0, 2)]
        expected = ge.DT_FLOAT16, (shape[1], shape[0], 256)
    elif (
        op.type == "StridedSlice"
        and key in slices
        and not any(v.i for k, v in op.attr.items() if k.endswith("_mask"))
    ):
        start, size = slices[key]
        constants = [
            start,
            tuple(a + b for a, b in zip(start, size)),
            (1,) * len(shape),
        ]
        expected = x.dtype, size
    else:
        raise ValueError(f"Unsupported transfer at {op.name}")
    if (y.dtype, tuple(y.shape.dim)) != expected or len(op.input) != 1 + len(constants):
        raise ValueError(f"Incompatible transfer output at {op.name}")
    return constants


def _check_transfer_constants(op, nodes, constants):
    for wire, desc, values in zip(
        op.input[1:], op.input_desc[1:], constants, strict=True
    ):
        node = nodes.get(wire.removesuffix(":0"))
        if (
            not node
            or node.type != "Const"
            or desc.dtype != ge.DT_INT32
            or list(desc.shape.dim) != [len(values)]
            or node.attr["value"].t.data != struct.pack(f"<{len(values)}i", *values)
        ):
            raise ValueError(f"Unsupported transfer control at {op.name}")


def _lower_transfers(graph, rows):
    """Lower static casts, permutations and fixed slices in EPair."""
    if rows not in (1, 4, 128, 256, 512, 1024, 2048, 4096, 8192):
        raise ValueError("Unsupported transfer width")
    nodes = {op.name: op for op in graph.op}
    half, fp32, i32 = ge.DT_FLOAT16, ge.DT_FLOAT, ge.DT_INT32
    cast = {
        (half, (rows, 256)): fp32,
        (fp32, (rows, 8)): half,
    }
    slices = {
        (i32, (rows,)): ((0,), (1,)),
        (half, (5, 4, 128)): ((4, 0, 0), (1, 4, 128)),
        (half, (4, 8192, 4)): ((0, 0, 0), (1, 8192, 4)),
    }
    if rows == 1:
        slices[half, (5, 4, 128)] = (1, 0, 0), (1, 4, 128)
    if rows == 4:
        slices[half, (4, 8192)] = (0, 0), (3, 8192)
    for op in graph.op:
        if op.type not in ("Cast", "Transpose", "StridedSlice"):
            continue
        if (
            (rows in (1, 4) and op.type != "StridedSlice")
            or not op.input_desc
            or len(op.output_desc) != 1
            or len(op.input) != len(op.input_desc)
            or any(d.layout != "ND" for d in (*op.input_desc, *op.output_desc))
        ):
            raise ValueError(f"Invalid transfer descriptors at {op.name}")
        slot = 1 if rows == 1 else 4
        if rows == 4 and tuple(op.input_desc[0].shape.dim) == (16, 2048):
            # Each draft stream selects four consecutive rows from the normalized input.
            begin = nodes[op.input[1].removesuffix(":0")].attr["value"].t.data
            slot, column = struct.unpack("<ii", begin)
            if slot not in (0, 4, 8, 12) or column != 0:
                raise ValueError(f"Invalid verification slice at {op.name}")
            slices[half, (16, 2048)] = (slot, 0), (4, 2048)
        constants = _transfer_constants(op, rows, cast, slices)
        _check_transfer_constants(op, nodes, constants)
        y = op.output_desc[0]
        del op.input[1:]
        del op.input_desc[1:]
        _signature(op, "CastTransposeSliceLocalLM", ["x"], ["y"])
        op.attr["_ir_attr_names"].list.s.extend([b"output_type", b"tail_slot"])
        op.attr["tail_slot"].i = slot
        op.attr["output_type"].i = {half: 1, fp32: 0, i32: 3}[y.dtype]


def _lower(graph, tag, rows):
    if tag not in ("mtp_draft", "draft_prefill", "draft_s3"):
        tile = next(op for op in graph.op if op.name == "model_tile_residual")
        if tile.input_desc[0].shape.dim[0] != rows:
            raise ValueError(f"Unexpected row count for {tag}")
        _lower_controls(graph)
    _lower_transfers(graph, rows)
    for op in graph.op:
        if op.type == "DynamicQuant":
            _signature(op, "DynamicQuantLocalLM", ["x"], ["y", "scale"])
        elif op.type == "Add":
            _signature(op, "ResidualAddLocalLM", ["x1", "x2"], ["y"])
        elif op.type == "ConcatD":
            _lower_concat(op)
    uses = {src.split(":")[0] for op in graph.op for src in op.input} | set(
        graph.output
    )
    kept = [op for op in graph.op if op.type != "Const" or op.name in uses]
    del graph.op[:]
    graph.op.extend(kept)
    for i, op in enumerate(graph.op):
        op.id = i
    _optimize_memory(graph)


def _norm_tensor_ref(ref):
    name, _, idx = ref.partition(":")
    return f"{name}:{idx or '0'}"


def _add_gdn_schedule_edges(graph, by_name):
    for op in graph.op:
        if op.type not in (
            "W8a8QkvConv1dSiluSplitLocalLM",
            "W4a8QkvConv1dSiluSplitLocalLM",
        ) or not op.name.endswith("_project_conv"):
            continue
        gate_name = op.name[: -len("_project_conv")] + "_decay_and_gain"
        gate_op = by_name.get(gate_name)
        if gate_op is not None and gate_op.type == "MatmulFp16GdnGateLocalLM":
            ctrl = f"{gate_name}:-1"
            if ctrl not in op.input:
                op.input.append(ctrl)


def _collect_graph_consumers(graph):
    public_refs = {_norm_tensor_ref(out) for out in graph.output}
    consumers = {}
    for op in graph.op:
        data_inputs = (src for src in op.input if not src.endswith(":-1"))
        if op.type == "NetOutput":
            public_refs.update(_norm_tensor_ref(src) for src in data_inputs)
            continue
        for src in data_inputs:
            consumers.setdefault(_norm_tensor_ref(src), set()).add(op.name)
    return public_refs, consumers


def _resolve_inplace_input_index(op):
    if op.type == "MhcAddRmsNormDownInjectLocalLM":
        has_res = op.attr["has_residual"].i if "has_residual" in op.attr else 1
        return 0 if has_res != 0 else None
    if op.type == "PleValuePrefillLocalLM":
        fuse_res = op.attr["fuse_residual"].i if "fuse_residual" in op.attr else 0
        return 2 if fuse_res != 0 else None
    if op.type == "MhcResidualAddLocalLM":
        return 0
    return None


def _compute_ancestors(name, by_name, cache):
    if name in cache:
        return cache[name]
    seen = set()
    stack = [name]
    while stack:
        cur = by_name.get(stack.pop())
        if cur is None:
            continue
        for src in cur.input:
            parent = src.partition(":")[0]
            if parent not in seen:
                seen.add(parent)
                stack.append(parent)
    cache[name] = seen
    return seen


def _mark_inplace_residuals(graph, by_name):
    public_refs, consumers = _collect_graph_consumers(graph)
    ancestors_cache = {}
    for op in graph.op:
        in_idx = _resolve_inplace_input_index(op)
        if (
            in_idx is None
            or f"{op.name}:0" in public_refs
            or in_idx >= len(op.input)
            or in_idx >= len(op.input_desc)
            or not op.output_desc
            or op.input[in_idx].endswith(":-1")
        ):
            continue
        src_ref = _norm_tensor_ref(op.input[in_idx])
        src_op = by_name.get(src_ref.partition(":")[0])
        if (
            src_op is None
            or src_op.type in ("Data", "Const", "Constant")
            or src_ref in public_refs
        ):
            continue
        others = consumers.get(src_ref, set()) - {op.name}
        if others and not others <= _compute_ancestors(
            op.name, by_name, ancestors_cache
        ):
            continue
        in_td = op.input_desc[in_idx]
        out_td = op.output_desc[0]
        if in_td.dtype != out_td.dtype or list(in_td.shape.dim) != list(
            out_td.shape.dim
        ):
            continue
        out_td.reuse_input = True
        out_td.reuse_input_index = in_idx


def _optimize_memory(graph):
    """Apply lossless schedule control edges and in-place residual hints."""
    by_name = {op.name: op for op in graph.op}
    _add_gdn_schedule_edges(graph, by_name)
    _mark_inplace_residuals(graph, by_name)


@dataclass(frozen=True)
class CompileConfig:
    compiler: Path
    cann_env: Path
    providers: list[Path]
    opp_path: Path | None = None


def _compiler_setup(compiler, config):
    opp = os.pathsep.join(str(p.resolve(strict=True)) for p in config.providers)
    env = dict(os.environ, SOC_VERSION="KirinX90", GE_EXTERNAL_WEIGHT="0")
    env.pop("ASCEND_WORK_PATH", None)
    env["ASCEND_RT_VISIBLE_DEVICES"] = ""
    setup = [
        "bash",
        "-c",
        (
            'source "$1" || exit $?; export LD_LIBRARY_PATH="$2:$2/lib:$LD_LIBRARY_PATH"; '
            'export ASCEND_CUSTOM_OPP_PATH="$3${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"; '
            'if [[ -n "$4" ]]; then export ASCEND_OPP_PATH="$4"; fi; '
            'shift 4; exec "$@"'
        ),
        "cann-lm-ge",
        str(config.cann_env.resolve(strict=True)),
        str(compiler.parent),
        opp,
        str(config.opp_path.resolve(strict=True)) if config.opp_path else "",
    ]
    return setup, env


def compile_gear(directory, shared, config: CompileConfig, output, tag, rows):
    """Compile a static EPair without materializing a separate weight file for each gear."""
    compiler = config.compiler.resolve(strict=True)
    source = directory.resolve(strict=True)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    setup, env = _compiler_setup(compiler, config)
    with (
        TemporaryDirectory(prefix="qwen4-air-") as temp,
        (output / "compile.log").open("wb") as log,
    ):
        work = Path(temp)
        env["GE_OP_COMPILER_CACHE_DIR"] = str(work / "cache")
        aliases, used, tensors = _stage(source, shared, work)
        air = work / "model.air"

        def run(command):
            subprocess.run(
                [*setup, *command],
                check=True,
                cwd=work,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )

        run([str(compiler), "--export-air", str(air), _GRAPH, "weight_info.json"])
        model = ge.ModelDef.FromString(air.read_bytes())
        _bind(model, aliases, used, tensors)
        _lower(model.graph[0], tag, rows)
        air = work / "lowered.air"
        air.write_bytes(model.SerializeToString())
        run(
            [
                "atc",
                "--framework=1",
                f"--model={air}",
                f"--output={work / 'net'}",
                "--soc_version=KirinX90",
                "--input_format=ND",
                "--precision_mode=must_keep_origin_dtype",
            ],
        )
        omc = output / "model.omc"
        shutil.move(work / "net.omc", omc)
    return omc, used


def _digest(stream, size):
    check = hashlib.sha256()
    while size:
        part = stream.read(min(size, 8 << 20))
        if not part:
            raise ValueError("Truncated weight bank")
        check.update(part)
        size -= len(part)
    return check.hexdigest()


def verified_layout(bank, index):
    """Validate content and placement before binding any file constants."""
    spans = _read(index)
    size = bank.stat().st_size
    if not spans or size <= 0 or size % 512:
        raise ValueError("Invalid shared weight bank")
    layout = {}
    end = 0
    with bank.open("rb") as stream:
        for digest, span in sorted(spans.items(), key=lambda pair: pair[1]["offset"]):
            start, length = span["offset"], span["size"]
            if start < end or start % 512 or length <= 0 or start + length > size:
                raise ValueError(f"Invalid weight range for {digest}")
            stream.seek(start)
            if _digest(stream, length) != digest:
                raise ValueError(f"Weight checksum mismatch for {digest}")
            layout[digest] = {"offset": start, "size": length}
            end = start + length
    return layout


class AirPackage:
    """Stream unique parameters once. Keep new tensors private when reusing an immutable bank."""

    def __init__(self, root, config, bank=None, index=None, bank_size=None):
        if bank is not None and index is None:
            raise ValueError("Supply the shared bank and layout together")
        if bank is None and index is not None and bank_size is None:
            raise ValueError("Supply bank or bank_size together with layout")
        self.root = root
        self.config = config
        self.reuse = index is not None
        if bank is not None:
            self.layout = verified_layout(bank, index)
            self._bank_size = bank.stat().st_size
        elif index is not None:
            self.layout = _read(index)
            self._bank_size = int(bank_size)
        else:
            self.layout = {}
            self._bank_size = None
        self.gears = {}
        self.extra = {}
        self.bank = root / "weight" / "weight_0.weight"
        root.mkdir(parents=True)
        self.bank.parent.mkdir()
        if bank is not None:
            self.bank.symlink_to(bank.resolve(strict=True))
        elif not self.reuse:
            self.bank.touch(exist_ok=False)

    def _current_bank_size(self):
        return (
            self._bank_size if self._bank_size is not None else self.bank.stat().st_size
        )

    def store(self, digest, data):
        """Return the external span, or leave unmatched data in the current EPair."""
        if digest in self.layout:
            span = self.layout[digest]
            if len(data) != span["size"]:
                raise ValueError(f"Inconsistent weight length for {digest}")
            return span
        if self.reuse:
            return None
        with self.bank.open("ab") as dst:
            dst.write(bytes(-dst.tell() % 512))
            span = {"offset": dst.tell(), "size": len(data)}
            dst.write(data)
        self.layout[digest] = span
        return span

    def compile(self, tag, rows, directory, output):
        index = _read(directory / "weight_info.json")
        graph = _read(directory / _GRAPH)["graph_module"]["graph"]
        layout = dict(self.layout)
        extra = directory / "private.bin"
        with extra.open("xb") as stream:
            for name, digest in index["graphs"]["prefill"].items():
                if (
                    graph["tensor_values"][name]["dtype"] not in _TYPES
                    or digest in layout
                ):
                    continue
                blob = index["blobs"][digest]
                path = directory / blob["bin"]
                if path.resolve().parent != directory.resolve() or blob["offset"] < 0:
                    raise ValueError(f"Invalid weight source for {name}")
                with path.open("rb") as src:
                    src.seek(blob["offset"])
                    data = src.read(blob["size"])
                if (
                    len(data) != blob["size"]
                    or hashlib.sha256(data).hexdigest() != digest
                ):
                    raise ValueError(f"Invalid weight digest for {name}")
                span = self.store(digest, data)
                if span is None:
                    stream.write(bytes(-stream.tell() % 512))
                    span = {
                        "offset": self._current_bank_size() + stream.tell(),
                        "size": len(data),
                    }
                    stream.write(data)
                layout[digest] = span
            stream.write(bytes(-stream.tell() % 4096))
        self.gears[tag] = compile_gear(
            directory, layout, self.config, output, tag, rows
        )
        self.extra[tag] = extra
        return self.gears[tag][0]

    def finish(self):
        if not self.reuse:
            with self.bank.open("ab") as dst:
                dst.write(bytes(-dst.tell() % 512))
        size = self._current_bank_size()
        for tag, (omc, used) in self.gears.items():
            link_omc(omc, self.root, tag + ".omc", used, size, self.extra[tag])
        (self.root / "weight_layout.json").write_text(
            json.dumps(self.layout, indent=2) + "\n"
        )
