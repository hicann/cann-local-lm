#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Single-node EPair & OMC export scaffold for Qwen4MegaVerifyS4LocalLM (17 inputs, 1 output).

Enforces:
  - Strict 17-in / 1-out port contract from qwen4_mega_contract.h (w0..w9, kv_arena,
    kv_scale_arena, idx_arena, rope_table, state [160 MiB in-place], cmd [4096 int32],
    x_in [4, 8192 fp16] -> y_out [81920 uint8])
  - GE_PRECISION_MODE=must_keep_origin_dtype and ASCEND_RT_VISIBLE_DEVICES=""
  - Offline OMC & SubGraph bundle verification (aicpu=0, libcpu=0, elfs>=1, 4096-B page alignment)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Port dimensions strictly matching qwen4_mega_contract.h
OP_TYPE = "Qwen4MegaVerifyS4LocalLM"
STATE_BYTES = 160 * 1024 * 1024  # 160 MiB
CMD_WORDS = 4096  # 16 KiB
X_IN_SHAPE = (4, 8192)  # 64 KiB FP16
Y_OUT_BYTES = 81920  # 80 KiB uint8
NUM_QSA_LAYERS = 10
QSA_K_SHAPE = (262144, 2, 1, 256)
QSA_V_SHAPE = (262144, 2, 1, 256)
QSA_SCALE_SHAPE = (4, 262144)
QSA_INDEX_SHAPE = (65536, 128)
PACK4D_ROW = 4096

# EPair dtype enums (matching compiler/epair_air.py)
EPAIR_DT_UINT8 = 1
EPAIR_DT_INT8 = 2
EPAIR_DT_INT32 = 4
EPAIR_DT_FLOAT16 = 6
EPAIR_DT_FLOAT = 7


@dataclass(frozen=True)
class PortSpec:
    name: str
    dtype_str: str
    epair_dtype: int
    shape: tuple[int, ...]
    layout: str = "ND"


def _pack_4d_shape(total_bytes: int) -> tuple[int, int, int, int]:
    rows = (int(total_bytes) + PACK4D_ROW - 1) // PACK4D_ROW
    return (1, 1, rows, PACK4D_ROW)


def build_port_specs(
    *,
    seg_sizes: list[int] | None = None,
    kv_arena_bytes: int = 256 * 1024 * 1024,
    kv_scale_bytes: int = 16 * 1024 * 1024,
    idx_arena_bytes: int = 64 * 1024 * 1024,
    rope_table_bytes: int = 64 * 1024 * 1024,
    qsa_zero_copy_ports: bool = False,
    dual_delta: bool = False,
) -> tuple[list[PortSpec], PortSpec]:
    """Return port specs for Qwen4MegaVerifyS4LocalLM.

    - Legacy 3-arena mode (qsa_zero_copy_ports=False): 17 inputs, 1 output.
    - 256K zero-copy mode (qsa_zero_copy_ports=True): 54 inputs (w0..w8 FileConstant +
      45 runtime Data: w9 NCHW, k_0..9, v_0..9, qsa_scale_0..9, qsa_index_0..9,
      rope_table, state NCHW, cmd, x_in), 1 output.
    """
    sizes = list(seg_sizes) if seg_sizes is not None else [4096] * 10
    while len(sizes) < 10:
        sizes.append(4096)
    if len(sizes) != 10:
        raise ValueError(f"Expected <= 10 weight segments, got {len(sizes)}")

    if not qsa_zero_copy_ports:
        inputs = [
            PortSpec(f"w{i}", "DT_UINT8", EPAIR_DT_UINT8, (int(sizes[i]),), "ND")
            for i in range(10)
        ]
        inputs.extend(
            [
                PortSpec(
                    "kv_arena", "DT_UINT8", EPAIR_DT_UINT8, (int(kv_arena_bytes),), "ND"
                ),
                PortSpec(
                    "kv_scale_arena",
                    "DT_UINT8",
                    EPAIR_DT_UINT8,
                    (int(kv_scale_bytes),),
                    "ND",
                ),
                PortSpec(
                    "idx_arena",
                    "DT_UINT8",
                    EPAIR_DT_UINT8,
                    (int(idx_arena_bytes),),
                    "ND",
                ),
                PortSpec(
                    "rope_table",
                    "DT_UINT8",
                    EPAIR_DT_UINT8,
                    (int(rope_table_bytes),),
                    "ND",
                ),
                PortSpec("state", "DT_UINT8", EPAIR_DT_UINT8, (STATE_BYTES,), "ND"),
                PortSpec("cmd", "DT_INT32", EPAIR_DT_INT32, (CMD_WORDS,), "ND"),
                PortSpec("x_in", "DT_FLOAT16", EPAIR_DT_FLOAT16, X_IN_SHAPE, "ND"),
            ]
        )
        output = PortSpec("y_out", "DT_UINT8", EPAIR_DT_UINT8, (Y_OUT_BYTES,), "ND")
        assert len(inputs) == 17
        return inputs, output

    shared_cnt = 8 if dual_delta else 9
    inputs = [
        PortSpec(f"w{i}", "DT_UINT8", EPAIR_DT_UINT8, (int(sizes[i]),), "ND")
        for i in range(shared_cnt)
    ]
    if dual_delta:
        # w8 keeps ND in AIR (OPP registers w8 as ND -> 0 TransData); link stamps Data.input_desc[0] to NCHW
        inputs.append(
            PortSpec(
                "w8", "DT_UINT8", EPAIR_DT_UINT8, _pack_4d_shape(int(sizes[8])), "ND"
            )
        )
    inputs.append(
        PortSpec(
            "w9", "DT_UINT8", EPAIR_DT_UINT8, _pack_4d_shape(int(sizes[9])), "NCHW"
        )
    )
    inputs.extend(
        PortSpec(f"k_{i}", "DT_INT8", EPAIR_DT_INT8, QSA_K_SHAPE, "ND")
        for i in range(NUM_QSA_LAYERS)
    )
    inputs.extend(
        PortSpec(f"v_{i}", "DT_INT8", EPAIR_DT_INT8, QSA_V_SHAPE, "ND")
        for i in range(NUM_QSA_LAYERS)
    )
    inputs.extend(
        PortSpec(f"qsa_scale_{i}", "DT_FLOAT", EPAIR_DT_FLOAT, QSA_SCALE_SHAPE, "ND")
        for i in range(NUM_QSA_LAYERS)
    )
    inputs.extend(
        PortSpec(
            f"qsa_index_{i}", "DT_FLOAT16", EPAIR_DT_FLOAT16, QSA_INDEX_SHAPE, "ND"
        )
        for i in range(NUM_QSA_LAYERS)
    )
    inputs.extend(
        [
            PortSpec(
                "rope_table",
                "DT_UINT8",
                EPAIR_DT_UINT8,
                (int(rope_table_bytes), 1, 1, 1),
                "ND",
            ),
            PortSpec(
                "state", "DT_UINT8", EPAIR_DT_UINT8, _pack_4d_shape(STATE_BYTES), "NCHW"
            ),
            PortSpec("cmd", "DT_INT32", EPAIR_DT_INT32, (CMD_WORDS,), "ND"),
            PortSpec("x_in", "DT_FLOAT16", EPAIR_DT_FLOAT16, X_IN_SHAPE, "ND"),
        ]
    )
    output = PortSpec("y_out", "DT_UINT8", EPAIR_DT_UINT8, (Y_OUT_BYTES,), "ND")
    assert len(inputs) == 54
    return inputs, output


def _strides(shape: tuple[int, ...]) -> list[dict[str, int]]:
    out: list[int] = []
    acc = 1
    for d in reversed(shape):
        out.append(acc)
        acc *= int(d)
    return [{"as_int": s} for s in reversed(out)]


def export_single_node_epair(
    out_epair_dir: Path,
    *,
    seg_sizes: list[int] | None = None,
    kv_arena_bytes: int = 256 * 1024 * 1024,
    kv_scale_bytes: int = 16 * 1024 * 1024,
    idx_arena_bytes: int = 64 * 1024 * 1024,
    rope_table_bytes: int = 64 * 1024 * 1024,
    qsa_zero_copy_ports: bool = False,
    dual_delta: bool = False,
) -> Path:
    """Emit a self-contained single-node EPair directory for Qwen4MegaVerifyS4LocalLM."""
    inputs, output = build_port_specs(
        seg_sizes=seg_sizes,
        kv_arena_bytes=kv_arena_bytes,
        kv_scale_bytes=kv_scale_bytes,
        idx_arena_bytes=idx_arena_bytes,
        rope_table_bytes=rope_table_bytes,
        qsa_zero_copy_ports=qsa_zero_copy_ports,
        dual_delta=dual_delta,
    )
    if out_epair_dir.exists():
        shutil.rmtree(out_epair_dir)
    out_epair_dir.mkdir(parents=True)

    tensor_values: dict[str, Any] = {}
    input_specs: list[dict[str, Any]] = []
    node_inputs: list[dict[str, Any]] = []
    op_input_refs: list[str] = []
    op_input_descs: list[dict[str, Any]] = []
    mapping_inputs: dict[str, str] = {}

    for spec in inputs:
        tensor_values[spec.name] = {
            "dtype": spec.epair_dtype,
            "sizes": [{"as_int": int(d)} for d in spec.shape],
            "strides": _strides(spec.shape),
            "storage_offset": {"as_int": 0},
            "layout": 7,
            "requires_grad": False,
            "device": {"type": "cpu", "index": None},
        }
        input_specs.append({"user_input": {"arg": {"as_tensor": {"name": spec.name}}}})
        node_inputs.append(
            {"name": spec.name, "arg": {"as_tensor": {"name": spec.name}}, "kind": 1}
        )
        op_input_refs.append(f"{spec.name}:0")
        op_input_descs.append(
            {
                "name": spec.name,
                "dtype": spec.dtype_str,
                "layout": spec.layout,
                "shape": [int(d) for d in spec.shape],
            }
        )
        mapping_inputs[spec.name] = f"{spec.name}:0"

    tensor_values[output.name] = {
        "dtype": output.epair_dtype,
        "sizes": [{"as_int": int(d)} for d in output.shape],
        "strides": _strides(output.shape),
        "storage_offset": {"as_int": 0},
        "layout": 7,
        "requires_grad": False,
        "device": {"type": "cpu", "index": None},
    }

    node = {
        "target": "torch.ops.aten.mm.default",
        "inputs": node_inputs,
        "outputs": [{"as_tensor": {"name": output.name}}],
        "ascend_ir": {
            "source": "converter",
            "ops": [
                {
                    "name": "qwen4_mega_verify_s4",
                    "type": OP_TYPE,
                    "input": op_input_refs,
                    "inputDesc": op_input_descs,
                    "outputDesc": [
                        {
                            "name": output.name,
                            "dtype": output.dtype_str,
                            "layout": "ND",
                            "shape": [int(d) for d in output.shape],
                        }
                    ],
                    "attr": {},
                }
            ],
            "mapping": {
                "inputs": mapping_inputs,
                "outputs": {output.name: "qwen4_mega_verify_s4:0"},
            },
        },
    }

    doc = {
        "schema_version": {"major": 1, "minor": 0},
        "dialect": "epair",
        "graph_module": {
            "signature": {
                "input_specs": input_specs,
                "output_specs": [
                    {"user_output": {"arg": {"as_tensor": {"name": output.name}}}}
                ],
            },
            "graph": {
                "inputs": [{"as_tensor": {"name": s.name}} for s in inputs],
                "outputs": [{"as_tensor": {"name": output.name}}],
                "nodes": [node],
                "tensor_values": tensor_values,
                "sym_int_values": {},
                "sym_bool_values": {},
                "is_single_tensor_return": False,
                "custom_obj_values": {},
                "sym_float_values": {},
            },
            "module_call_graph": [],
            "metadata": {},
            "treespec_namedtuple_fields": {},
        },
    }

    (out_epair_dir / "prefill_ep_json_with_ascend_ir.json").write_text(
        json.dumps(doc, indent=2) + "\n", encoding="utf-8"
    )
    (out_epair_dir / "weight_info.json").write_text(
        json.dumps({"graphs": {"prefill": {}}, "blobs": {}}, indent=2) + "\n",
        encoding="utf-8",
    )
    return out_epair_dir


def build_compile_env(
    cann_env: Path, compiler: Path, opp_vendor_dirs: list[Path]
) -> dict[str, str]:
    """Construct strict offline compilation environment (zero NPU, must_keep_origin_dtype)."""
    env = dict(os.environ)
    env["ASCEND_RT_VISIBLE_DEVICES"] = ""
    env["GE_PRECISION_MODE"] = "must_keep_origin_dtype"
    env["SOC_VERSION"] = "KirinX90"
    env["CCACHE_DISABLE"] = "1"
    env["ASCEND_CUSTOM_OPP_PATH"] = ":".join(str(p) for p in opp_vendor_dirs)
    env["CANN_ENV_SCRIPT"] = str(cann_env)
    env["KINFER_GE_COMPILE"] = str(compiler)
    return env


def bind_shared_weight0_const_air(
    air_path: Path,
    lowered_air_path: Path,
    segments: list[dict[str, Any]],
    schema_dir: Path,
    nchw_ports: set[str] | None = None,
) -> dict[str, dict[str, int]]:
    """Rewrite w0..w8 Data nodes (source=='weight_0.weight') into FileConstant external refs.

    Re-indexes remaining runtime Data inputs contiguously (0..N-1) and stamps FORMAT_NCHW on
    any Data/op input descriptors listed in nchw_ports (e.g. w9, state) to prevent TransData.
    """
    import sys

    if str(schema_dir) not in sys.path:
        sys.path.insert(0, str(schema_dir))
    import ge_ir_pb2 as ge

    nchw_set = set(nchw_ports or ())
    shared_by_name: dict[str, tuple[str, int, int]] = {}
    used_layout: dict[str, dict[str, int]] = {}
    for seg in segments:
        if seg.get("source") == "weight_0.weight":
            seg_id = int(seg["seg_id"])
            name = f"w{seg_id}"
            off = int(seg["file_offset"])
            sz = int(seg["size"])
            if sz <= 0 or sz >= (1 << 31):
                raise ValueError(
                    f"Shared segment {name} size {sz} must be in (0, INT_MAX)"
                )
            if off % 512 != 0:
                raise ValueError(
                    f"Shared segment {name} offset {off} must be 512-B aligned"
                )
            digest = f"mega_wseg_{seg_id:02d}"
            shared_by_name[name] = (digest, off, sz)
            used_layout[digest] = {"offset": off, "size": sz}

    if not shared_by_name:
        raise ValueError("No weight_0.weight segments found in segment_map")

    model = ge.ModelDef.FromString(air_path.read_bytes())
    (graph,) = model.graph
    ports = [p for p in graph.input if p.removesuffix(":0") not in shared_by_name]
    graph.input[:] = ports
    pending = set(shared_by_name)

    for node in graph.op:
        if node.type == OP_TYPE and nchw_set:
            for idx, inp_ref in enumerate(node.input):
                if inp_ref.removesuffix(":0") in nchw_set and idx < len(
                    node.input_desc
                ):
                    node.input_desc[idx].layout = "NCHW"
            continue
        if node.type != "Data":
            continue
        if node.name not in shared_by_name:
            node.attr["index"].i = ports.index(node.name + ":0")
            if node.name in nchw_set:
                for td in list(node.input_desc) + list(node.output_desc):
                    td.layout = "NCHW"
            continue
        pending.remove(node.name)
        digest, off, sz = shared_by_name[node.name]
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
        node.attr["dtype"].dt = 4  # GE runtime DT_UINT8
        node.attr["offset"].i = off
        node.attr["length"].i = sz
        for key in ("original_shape", "shape"):
            node.attr[key].list.i.extend([sz])
            node.attr[key].list.val_type = 2

    if pending:
        raise ValueError(f"Missing shared weight Data nodes in AIR: {sorted(pending)}")

    lowered_air_path.write_bytes(model.SerializeToString())
    return used_layout


def link_mega_shared_weight0_omc(
    raw_omc_path: Path,
    out_pkg_dir: Path,
    omc_name: str,
    used_layout: dict[str, dict[str, int]],
    shared_bank_bytes: int,
    qwen4_root: Path,
    nchw_ports: set[str] | None = None,
) -> dict[str, Any]:
    """Relocate FileConstant w0..w8 references in raw_omc_path to shared weight_0.weight
    and emit a 4 KiB zero-stub SubGraph_*.weight (zero private weight duplication)."""
    import sys

    if str(qwen4_root) not in sys.path:
        sys.path.insert(0, str(qwen4_root))
    from graph.epair_link import (
        _one,
        _pack_image,
        _pack_mobile,
        _read,
        _relocate,
        _spans,
        require,
    )

    require(
        shared_bank_bytes > 0 and shared_bank_bytes % 512 == 0,
        "Invalid shared bank size",
    )
    raw = raw_omc_path.read_bytes()
    model, wrapper, controls, prefix, sections, native, count = _read(raw)
    require(
        wrapper.name.startswith("SubGraph_") and wrapper.name.isidentifier(),
        "Invalid subgraph name",
    )
    require(
        wrapper.attr["graphop_weight_size"].i == len(controls),
        f"Control extent mismatch: {wrapper.attr['graphop_weight_size'].i} != {len(controls)}",
    )
    if nchw_ports:
        for op in model.graph[0].op:
            if op.type == "Data" and op.name in nchw_ports and op.input_desc:
                td = op.input_desc[0]
                td.layout = "NCHW"
                td.attr["origin_format"].s = b"NCHW"
                td.attr["format_for_int"].i = 0
                td.attr["origin_format_for_int"].i = 0
    private = max(4096, (len(controls) + 4095) // 4096 * 4096)
    total = private + shared_bank_bytes
    weight = model.attr["task_gen_weight_addr"].i
    variable = model.attr["task_gen_variable_addr"].i
    require(0 < weight < weight + total < variable, "Invalid mobile address space")

    spans = _spans(model.graph[1], used_layout, variable, shared_bank_bytes)
    require(_one(native, 17, 0) == weight, "Mobile task base mismatch")
    base = weight + private
    native, hits = _relocate(native, spans, variable, base, total)
    mirror, other = _relocate(model.attr["tasks"].bt, spans, variable, base, total)
    require(hits == other, "Physical and mirror weight references differ")

    model.attr["tasks"].bt = mirror
    model.attr["weight_size"].i = total
    mobile = _pack_mobile(prefix, sections, native)
    wrapper.attr["graphop_task_size"].i = len(mobile)
    wrapper.attr["graphop_weight_size"].i = total
    model.graph[0].attr["special_share_weight_file_name"].s = b"weight_0"
    wrapper.attr["graphop_special_share_weight_offset"].i = private
    wrapper.attr["graphop_special_share_weight_size"].i = shared_bank_bytes
    image = _pack_image(raw, model, mobile)

    key = "SubGraph_" + hashlib.sha256(image + omc_name.encode()).hexdigest()
    require(len(key) == len(wrapper.name), "Unexpected subgraph key width")
    image = image.replace(wrapper.name.encode(), key.encode())

    check, bound, _, _, linked, _, tasks = _read(image)
    require(
        check.graph[0].attr["special_share_weight_file_name"].s == b"weight_0",
        "Shared weight name missing",
    )
    require(
        tasks == count and dict(linked)[2] == dict(sections)[2],
        "Execution plan changed",
    )

    w_dir = out_pkg_dir / "weight"
    w_dir.mkdir(parents=True, exist_ok=True)
    for old_sg in w_dir.glob("SubGraph_*.weight"):
        old_sg.unlink()
    sg_path = w_dir / f"{key}.weight"
    with sg_path.open("wb") as stream:
        stream.write(controls)
        stream.write(bytes(private - len(controls)))
    require(sg_path.stat().st_size == private, "Private bank size changed")

    dst_omc = out_pkg_dir / omc_name
    dst_omc.write_bytes(image)
    return {
        "omc": str(dst_omc),
        "sg_path": str(sg_path),
        "sg_bytes": private,
        "shared_bank_bytes": shared_bank_bytes,
        "tasks": count,
        "relocated_refs": sum(hits.values()),
    }


def compile_mega_verify_s4_omc(
    epair_dir: Path,
    out_pkg_dir: Path,
    *,
    compiler: Path,
    cann_env: Path,
    opp_vendor_dirs: list[Path],
    shared_weight0_const: bool = False,
    segments: list[dict[str, Any]] | None = None,
    shared_bank_bytes: int | None = None,
    qwen4_root: Path | None = None,
    qsa_zero_copy_ports: bool = False,
    dual_delta: bool = False,
) -> Path:
    """Compile single-node EPair into mega_verify_s4.omc using kinfer_ge_compile + atc.

    When shared_weight0_const=True, binds w0..w8 as FileConstant external refs to weight_0.weight
    and relocates the compiled OMC via link_mega_shared_weight0_omc (zero extra DMA, 4 KiB stub).
    """
    out_pkg_dir.mkdir(parents=True, exist_ok=True)
    w_dir = out_pkg_dir / "weight"
    w_dir.mkdir(exist_ok=True)
    env = build_compile_env(cann_env, compiler, opp_vendor_dirs)
    work = out_pkg_dir / "_compile_work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    air_path = work / "mega_verify_s4.air"
    lowered_air_path = work / "lowered.air"
    out_prefix = work / "mega_verify_s4"
    opp_str = ":".join(str(p) for p in opp_vendor_dirs)

    export_cmd = [
        "bash",
        "-c",
        (
            f'source "{cann_env}" && '
            f'export LD_LIBRARY_PATH="{compiler.parent}:{compiler.parent}/lib:${{LD_LIBRARY_PATH:-}}" && '
            f'export ASCEND_CUSTOM_OPP_PATH="{opp_str}" && '
            f"export GE_PRECISION_MODE=must_keep_origin_dtype && "
            f'export ASCEND_RT_VISIBLE_DEVICES="" && '
            f"export SOC_VERSION=KirinX90 && "
            f'"{compiler}" --export-air "{air_path}" '
            f'"{epair_dir / "prefill_ep_json_with_ascend_ir.json"}" '
            f'"{epair_dir / "weight_info.json"}"'
        ),
    ]
    subprocess.run(export_cmd, check=True, env=env)

    used_layout: dict[str, dict[str, int]] | None = None
    atc_model = air_path
    if shared_weight0_const:
        if not segments or not shared_bank_bytes or qwen4_root is None:
            raise ValueError(
                "shared_weight0_const=True requires segments, shared_bank_bytes, and qwen4_root"
            )
        used_layout = bind_shared_weight0_const_air(
            air_path,
            lowered_air_path,
            segments,
            qwen4_root / "compiler" / "schema",
            nchw_ports={"w9", "state"} if qsa_zero_copy_ports else None,
        )
        atc_model = lowered_air_path

    atc_cmd = [
        "bash",
        "-c",
        (
            f'source "{cann_env}" && '
            f'export LD_LIBRARY_PATH="{compiler.parent}:{compiler.parent}/lib:${{LD_LIBRARY_PATH:-}}" && '
            f'export ASCEND_CUSTOM_OPP_PATH="{opp_str}" && '
            f"export GE_PRECISION_MODE=must_keep_origin_dtype && "
            f'export ASCEND_RT_VISIBLE_DEVICES="" && '
            f"export SOC_VERSION=KirinX90 && "
            f'atc --framework=1 --model="{atc_model}" --output="{out_prefix}" '
            f"--soc_version=KirinX90 --input_format=ND "
            f"--precision_mode=must_keep_origin_dtype"
        ),
    ]
    subprocess.run(atc_cmd, check=True, env=env)
    src_omc = work / "mega_verify_s4.omc"
    if shared_weight0_const:
        assert (
            used_layout is not None
            and shared_bank_bytes is not None
            and qwen4_root is not None
        )
        link_nchw = (
            (
                {"w8", "w9", "rope_table", "state"}
                if dual_delta
                else {"w9", "rope_table", "state"}
            )
            if qsa_zero_copy_ports
            else None
        )
        link_mega_shared_weight0_omc(
            src_omc,
            out_pkg_dir,
            "mega_verify_s4.omc",
            used_layout,
            shared_bank_bytes,
            qwen4_root,
            nchw_ports=link_nchw,
        )
        return out_pkg_dir / "mega_verify_s4.omc"

    dst_omc = out_pkg_dir / "mega_verify_s4.omc"
    shutil.copy2(src_omc, dst_omc)
    return dst_omc


def verify_mega_omc_bundle(
    omc_path: Path,
    *,
    weight_dir: Path | None = None,
    schema_dir: Path | None = None,
    expect_shared_weight0: bool = False,
    expected_shared_bytes: int | None = None,
    qsa_zero_copy_ports: bool = False,
    dual_delta: bool = False,
) -> dict[str, Any]:
    """Verify mega_verify_s4.omc has aicpu=0, libcpu=0, elfs>=1, and page-aligned SubGraph stubs.

    When schema_dir is supplied, parses ModelDef to audit Data inputs, FileConstant refs, and
    special_share_weight_file_name / offset / size bindings.
    """
    raw = omc_path.read_bytes()
    if len(raw) < 260 or raw[:4] != b"IMOD":
        raise ValueError(f"Invalid OMC magic/header in {omc_path}")
    aicpu = raw.count(b"aicpu_tf_kernel")
    libcpu = raw.count(b"libcpu_kernels.so")
    elfs = raw.count(b"\x7fELF")
    if aicpu != 0 or libcpu != 0:
        raise ValueError(
            f"CPU fallback detected in {omc_path}: aicpu={aicpu}, libcpu={libcpu}"
        )
    if elfs < 1:
        raise ValueError(f"No embedded NPU ELF kernel found in {omc_path}")

    sg_checks: list[dict[str, Any]] = []
    if weight_dir is not None and weight_dir.is_dir():
        for sg in sorted(weight_dir.glob("SubGraph_*.weight")):
            sz = sg.stat().st_size
            if sz % 4096 != 0:
                raise ValueError(
                    f"SubGraph {sg.name} size {sz} is not 4096-B page-aligned"
                )
            sg_checks.append(
                {
                    "name": sg.name,
                    "bytes": sz,
                    "sha256": hashlib.sha256(sg.read_bytes()).hexdigest(),
                }
            )

    graph_audit: dict[str, Any] = {}
    if schema_dir is not None:
        import sys

        if str(schema_dir) not in sys.path:
            sys.path.insert(0, str(schema_dir))
        import ge_ir_pb2 as ge

        (num_parts,) = struct.unpack_from("<I", raw, 256)
        data_base = 260 + num_parts * 12
        p0 = None
        for i in range(num_parts):
            pt, po, ps = struct.unpack_from("<III", raw, 260 + i * 12)
            if pt == 0:
                p0 = raw[data_base + po : data_base + po + ps]
                break
        if p0 is None:
            raise ValueError(f"Missing ModelDef partition 0 in {omc_path}")
        md = ge.ModelDef()
        md.ParseFromString(p0)
        outer, inner = md.graph[0], md.graph[1]
        data_inputs = sorted(
            [
                (
                    op.attr["index"].i,
                    op.name,
                    int(op.input_desc[0].dtype)
                    if op.input_desc
                    else int(op.output_desc[0].dtype),
                    op.input_desc[0].layout
                    if op.input_desc
                    else op.output_desc[0].layout,
                    int(op.input_desc[0].attr["format_for_int"].i)
                    if (op.input_desc and "format_for_int" in op.input_desc[0].attr)
                    else -1,
                    list(op.output_desc[0].shape.dim),
                )
                for op in outer.op
                if op.type == "Data"
            ],
            key=lambda x: x[0],
        )
        inner_op_types = [op.type for op in inner.op]
        bad_ops = [
            t
            for t in inner_op_types
            if t in ("Cast", "TransData", "Transpose", "ReFormat")
        ]
        if bad_ops:
            raise ValueError(
                f"Unexpected GE glue ops inserted in {omc_path}: {bad_ops}"
            )
        file_consts = [
            {
                "name": op.name,
                "offset": op.attr["offset"].i,
                "length": op.attr["length"].i,
            }
            for op in inner.op
            if op.type == "FileConstant"
        ]
        gop = next(op for op in outer.op if op.type == "GraphOp")
        share_name = outer.attr["special_share_weight_file_name"].s.decode(
            errors="ignore"
        )
        share_off = gop.attr["graphop_special_share_weight_offset"].i
        share_sz = gop.attr["graphop_special_share_weight_size"].i
        graph_audit = {
            "data_inputs": [
                {
                    "index": i,
                    "name": n,
                    "dtype": dt,
                    "layout": ly,
                    "format_for_int": fi,
                    "shape": s,
                }
                for i, n, dt, ly, fi, s in data_inputs
            ],
            "file_constants": file_consts,
            "inner_compute_ops": [
                t
                for t in inner_op_types
                if t not in ("Data", "FileConstant", "NetOutput")
            ],
            "special_share_weight_file_name": share_name,
            "graphop_special_share_weight_offset": share_off,
            "graphop_special_share_weight_size": share_sz,
            "graphop_weight_size": gop.attr["graphop_weight_size"].i,
        }
        if expect_shared_weight0:
            delta_ports = ["w8", "w9"] if dual_delta else ["w9"]
            if qsa_zero_copy_ports:
                expected_names = (
                    delta_ports
                    + [f"k_{i}" for i in range(NUM_QSA_LAYERS)]
                    + [f"v_{i}" for i in range(NUM_QSA_LAYERS)]
                    + [f"qsa_scale_{i}" for i in range(NUM_QSA_LAYERS)]
                    + [f"qsa_index_{i}" for i in range(NUM_QSA_LAYERS)]
                    + ["rope_table", "state", "cmd", "x_in"]
                )
            else:
                expected_names = delta_ports + [
                    "kv_arena",
                    "kv_scale_arena",
                    "idx_arena",
                    "rope_table",
                    "state",
                    "cmd",
                    "x_in",
                ]
            got_names = [n for _, n, _, _, _, _ in data_inputs]
            if got_names != expected_names:
                raise ValueError(
                    f"Data inputs mismatch: got {got_names}, expected {expected_names}"
                )
            if qsa_zero_copy_ports:
                by_name = {n: (dt, ly, fi, s) for _, n, dt, ly, fi, s in data_inputs}
                nchw_chk = (
                    ("w8", "w9", "rope_table", "state")
                    if dual_delta
                    else ("w9", "rope_table", "state")
                )
                for p_name in nchw_chk:
                    if by_name[p_name][1] != "NCHW" or by_name[p_name][2] != 0:
                        raise ValueError(
                            f"Expected {p_name} input_desc layout='NCHW' (format_for_int=0), "
                            f"got layout={by_name[p_name][1]!r}, format_for_int={by_name[p_name][2]}"
                        )
                for i in range(NUM_QSA_LAYERS):
                    for p_name in (f"k_{i}", f"v_{i}"):
                        if (
                            by_name[p_name][3] != [262144, 2, 1, 256]
                            or by_name[p_name][1] != "ND"
                        ):
                            raise ValueError(
                                f"Expected {p_name} shape=[262144,2,1,256] ND, got {by_name[p_name]}"
                            )
            expected_fc = 8 if dual_delta else 9
            if len(file_consts) != expected_fc:
                raise ValueError(
                    f"Expected {expected_fc} FileConstant, got {len(file_consts)}"
                )
            if share_name != "weight_0":
                raise ValueError(
                    f"Expected special_share_weight_file_name='weight_0', got {share_name!r}"
                )
            if share_off != 4096:
                raise ValueError(f"Expected 4096-B stub offset, got {share_off}")
            if expected_shared_bytes is not None and share_sz != expected_shared_bytes:
                raise ValueError(
                    f"Shared weight size mismatch: {share_sz} != {expected_shared_bytes}"
                )

    return {
        "omc": str(omc_path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "elfs": elfs,
        "aicpu": aicpu,
        "libcpu": libcpu,
        "subgraphs": sg_checks,
        "graph_audit": graph_audit,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--segment-map", type=Path, default=None)
    ap.add_argument(
        "--shared-weight0-const",
        action="store_true",
        help="Bind w0..w8 as FileConstant external refs to weight_0.weight",
    )
    ap.add_argument(
        "--qsa-zero-copy-ports",
        action="store_true",
        help="Use 54-input 256K zero-copy QSA ports (40 QSA tensors + 4D NCHW w9/state)",
    )
    ap.add_argument(
        "--qwen4-root",
        type=Path,
        default=None,
        help="Path to cann_local_lm/models/qwen4 for compiler/schema & epair_link",
    )
    ap.add_argument(
        "--compile", action="store_true", help="Invoke kinfer_ge_compile + atc"
    )
    ap.add_argument("--compiler", type=Path, default=None)
    ap.add_argument("--cann-env", type=Path, default=None)
    ap.add_argument("--opp-vendor", type=Path, action="append", default=[])
    args = ap.parse_args()

    seg_sizes = None
    segments = None
    shared_bank_bytes = None
    dual_delta = False
    if args.segment_map is not None:
        smap = json.loads(args.segment_map.read_text(encoding="utf-8"))
        segments = smap["segments"]
        seg_sizes = [int(s["size"]) for s in segments]
        shared_bank_bytes = int(smap["shared_bank_bytes"])
        dual_delta = bool(smap.get("dual_delta", False))

    qwen4_root = args.qwen4_root or Path(__file__).resolve().parents[1]
    ep_dir = export_single_node_epair(
        args.out_dir / "epair",
        seg_sizes=seg_sizes,
        qsa_zero_copy_ports=args.qsa_zero_copy_ports,
        dual_delta=dual_delta,
    )
    summary: dict[str, Any] = {
        "op_type": OP_TYPE,
        "epair_dir": str(ep_dir),
        "shared_weight0_const": bool(args.shared_weight0_const),
        "qsa_zero_copy_ports": bool(args.qsa_zero_copy_ports),
        "dual_delta": dual_delta,
        "precision_mode": "must_keep_origin_dtype",
    }
    if args.compile:
        if args.compiler is None or args.cann_env is None or not args.opp_vendor:
            ap.error(
                "--compile requires --compiler, --cann-env, and at least one --opp-vendor"
            )
        omc = compile_mega_verify_s4_omc(
            ep_dir,
            args.out_dir / "pkg",
            compiler=args.compiler,
            cann_env=args.cann_env,
            opp_vendor_dirs=args.opp_vendor,
            shared_weight0_const=args.shared_weight0_const,
            segments=segments,
            shared_bank_bytes=shared_bank_bytes,
            qwen4_root=qwen4_root,
            qsa_zero_copy_ports=args.qsa_zero_copy_ports,
            dual_delta=dual_delta,
        )
        summary["audit"] = verify_mega_omc_bundle(
            omc,
            weight_dir=args.out_dir / "pkg" / "weight",
            schema_dir=(qwen4_root / "compiler" / "schema")
            if args.shared_weight0_const
            else None,
            expect_shared_weight0=args.shared_weight0_const,
            expected_shared_bytes=shared_bank_bytes,
            qsa_zero_copy_ports=args.qsa_zero_copy_ports,
            dual_delta=dual_delta,
        )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
