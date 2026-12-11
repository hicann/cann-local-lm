# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Shared PT2 serialization and Ascend PTE compilation steps."""

from __future__ import annotations

import threading
import time
from collections import Counter
from pathlib import Path
from typing import Mapping, TYPE_CHECKING


if TYPE_CHECKING:
    from torch import Tensor
    from torch.export import ExportedProgram


# Serializes the install -> to_edge -> restore window of the EP-release shim
# below: concurrent compile_pte calls would otherwise nest monkey-patches and
# leak the first shim (its closure pinning the exported dict) onto the module.
# Consistent with the backend's compile_lock, which already serializes GE
# compilation across threads.
_EDGE_SHIM_LOCK = threading.Lock()


def load_mm_manifest(pt2_dir: Path) -> dict:
    """Read the mm_pt2 export manifest (mm_pt2_summary.json).

    The manifest is the single source of truth for compilation: mm_pte
    compiles exactly the methods declared under "methods" (name -> {pt2
    filename, role}) plus any "externals" the chain needs (e.g. the qwen GDN
    proto shim). No flags, no hard-coded method names — what the export
    wrote is what gets compiled.
    """
    import json

    summary_path = Path(pt2_dir) / "mm_pt2_summary.json"
    if not summary_path.exists():
        raise SystemExit(
            f"{summary_path} not found - re-export with the current mm_pt2 "
            "entry (compilation is manifest-driven)"
        )
    summary = json.loads(summary_path.read_text())
    methods_spec = summary.get("methods")
    if not methods_spec:
        raise SystemExit(
            f"{summary_path} has no 'methods' manifest - re-export with the "
            "current mm_pt2 entry"
        )
    methods: dict = {}
    roles: dict = {}
    for name, spec in methods_spec.items():
        path = Path(pt2_dir) / spec["pt2"]
        if not path.exists():
            raise SystemExit(f"manifest method {name}: missing {path}")
        methods[name] = path
        roles[name] = spec["role"]
    return {
        "methods": methods,
        "roles": roles,
        "externals": summary.get("externals", {}),
        "chain": summary.get("chain"),
        "contract": summary.get("contract"),
    }


def save_pt2(
    wrapper,
    inputs: dict,
    output: Path,
    dynamic_shapes=None,
    *,
    timings: dict | None = None,
) -> Path:
    import torch

    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with torch.no_grad():
        program = torch.export.export(
            wrapper, args=(), kwargs=inputs, dynamic_shapes=dynamic_shapes, strict=False
        )
    captured = time.perf_counter()
    torch.export.save(program, output)
    if timings is not None:
        counts = Counter(
            str(n.target) for n in program.graph.nodes if n.op == "call_function"
        )
        timings.update(
            capture_s=captured - started,
            serialize_s=time.perf_counter() - captured,
            graph_nodes=len(list(program.graph.nodes)),
            target_counts=dict(counts),
        )
    print(output)
    return output


def _malloc_trim() -> None:
    """Return freed heap pages to the OS (glibc arenas keep them otherwise)."""
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _release_eps_after_edge(exported: dict) -> object:
    """Install a scoped shim releasing the original ExportedPrograms early.

    ``to_edge_transform_and_lower`` never touches its ``programs`` dict after
    ``_gen_edge_manager_for_partitioners`` returns (the GE lowering inside
    ``to_backend`` works off the edge manager only). Clearing the dict at that
    point frees the EP-resident weights (~archive size x method count) before
    the memory-heavy GE phase, which is what makes 3-method joint compile fit
    a 70GB host. Returns a restore() callable; no-op if the executorch
    internals moved (joint compile then behaves as before).
    """
    import gc

    try:
        from executorch.exir.program import _program as _exir
    except Exception:
        return lambda: None
    original = getattr(_exir, "_gen_edge_manager_for_partitioners", None)
    if original is None:
        return lambda: None

    def shim(partitioner_arg, aten_programs, *args, **kwargs):
        result = original(partitioner_arg, aten_programs, *args, **kwargs)
        if aten_programs is exported:
            aten_programs.clear()
            gc.collect()
            _malloc_trim()
        return result

    _exir._gen_edge_manager_for_partitioners = shim

    def restore() -> None:
        _exir._gen_edge_manager_for_partitioners = original

    return restore


def _owns_contiguous_cpu_storage(tensor: Tensor) -> bool:
    import torch

    return (
        tensor.device.type == "cpu"
        and tensor.layout == torch.strided
        and not tensor.is_quantized
        and not tensor.is_conj()
        and not tensor.is_neg()
        and tensor.is_contiguous()
        and tensor.storage_offset() == 0
        and tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
    )


def _share_weight_storages(
    reference: Mapping[str, Tensor], weights: Mapping[str, Tensor]
) -> int:
    """Rebind matching byte-identical weights to the reference storage."""
    import torch

    shared = 0
    for name, tensor in weights.items():
        ref = reference.get(name)
        if (
            ref is None
            or ref.shape != tensor.shape
            or ref.dtype != tensor.dtype
            or not _owns_contiguous_cpu_storage(ref)
            or not _owns_contiguous_cpu_storage(tensor)
            or tensor.is_set_to(ref)
        ):
            continue

        ref_bytes = ref.detach().view(-1).view(torch.uint8)
        tensor_bytes = tensor.detach().view(-1).view(torch.uint8)
        if not torch.equal(ref_bytes, tensor_bytes):
            continue
        del ref_bytes, tensor_bytes

        requires_grad = tensor.requires_grad
        if requires_grad:
            tensor.requires_grad_(False)
        try:
            with torch.no_grad():
                tensor.set_(ref.untyped_storage(), 0, ref.size(), ref.stride())
        finally:
            if requires_grad:
                tensor.requires_grad_(True)
        shared += ref.numel() * ref.element_size()
    return shared


def _dedup_cross_method_weights(exported: dict) -> int:
    """Share weights across the ExportedPrograms loaded for joint compilation."""
    import gc

    def sd_bytes(ep) -> int:
        return sum(t.numel() * t.element_size() for t in ep.state_dict.values())

    names = sorted(exported, key=lambda n: -sd_bytes(exported[n]))
    if len(names) < 2:
        return 0
    ref_sd = exported[names[0]].state_dict
    freed = sum(
        _share_weight_storages(ref_sd, exported[name].state_dict) for name in names[1:]
    )
    if freed:
        gc.collect()
        _malloc_trim()
    print(f"[DEDUP] cross-method weight storages shared: {freed / 2**30:.2f}GB")
    return freed


def compile_pte(
    methods: Mapping[str, Path],
    output_dir: Path,
    *,
    acl_soc_name: str,
    roles: Mapping[str, str],
    precision_mode: str | None = "origin",
    register_npu_ops: bool = True,
    timings: dict | None = None,
) -> Path:
    import torch

    if register_npu_ops:
        import torch_npu  # noqa: F401

        # Saved PT2 references the AIR op before any model forward runs.
        import torchair.ops._npu_fused_infer_attention_score_v2  # noqa: F401
    from executorch.exir import to_edge_transform_and_lower

    from executorch_npu import (
        AscendCompileOptions,
        AscendPartitioner,
        aten_edge_compile_config,
    )

    started = time.perf_counter()
    exported = {name: torch.export.load(path) for name, path in methods.items()}
    _dedup_cross_method_weights(exported)
    partitioners = {}
    for name in exported:
        compile_kwargs = {
            "method_name": name,
            "delegate_index": 0,
            "acl_soc_name": acl_soc_name,
            "role": roles[name],
        }
        if precision_mode is not None:
            compile_kwargs["offline_build_options"] = {
                "ge.exec.precision_mode_v2": precision_mode
            }
        options = AscendCompileOptions(**compile_kwargs)
        partitioners[name] = [AscendPartitioner(options.to_compile_specs())]

    loaded = time.perf_counter()
    with _EDGE_SHIM_LOCK:
        restore = _release_eps_after_edge(exported)
        try:
            program = to_edge_transform_and_lower(
                exported,
                partitioner=partitioners,
                compile_config=aten_edge_compile_config(),
            ).to_executorch()
        finally:
            restore()
    compiled = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    pte = output_dir / "model.pte"
    pte.write_bytes(program.buffer)
    program.write_tensor_data_to_file(output_dir)
    if timings is not None:
        timings.update(
            load_and_prepare_s=loaded - started,
            lower_and_compile_s=compiled - loaded,
            write_s=time.perf_counter() - compiled,
            total_s=time.perf_counter() - started,
        )
    print(pte)
    return pte


def write_method_signature(program, output: Path):
    """Record flattened tensor ABI without reloading a saved copy of the weights."""
    import json

    nodes = {node.name: node for node in program.graph_module.graph.nodes}

    def describe(name):
        value = nodes[str(name)].meta["val"]
        return {
            "name": str(name),
            "dtype": str(value.dtype).removeprefix("torch."),
            "shape": [dim if isinstance(dim, int) else str(dim) for dim in value.shape],
        }

    signature = {
        "inputs": [describe(name) for name in program.graph_signature.user_inputs],
        "outputs": [describe(name) for name in program.graph_signature.user_outputs],
    }
    output.with_suffix(".signature.json").write_text(
        json.dumps(signature, indent=2) + "\n"
    )


def _frozen_parameters(program: ExportedProgram) -> dict[str, Tensor]:
    weights = program.state_dict
    return {
        name: weights[name]
        for name in program.graph_signature.parameters
        if not weights[name].requires_grad
    }


def _dflash_delegate_parameters(program: ExportedProgram) -> dict[str, Tensor]:
    from executorch.exir.lowered_backend_module import LoweredBackendModule

    from executorch_npu.shared.constants import BACKEND_ID

    for module in program.graph_module.modules():
        if isinstance(module, LoweredBackendModule) and module.backend_id == BACKEND_ID:
            return _frozen_parameters(module.original_module)
    return {}


def _lower_dflash_method(
    name,
    path,
    decoding,
    state_contract,
    *,
    reference: Mapping[str, Tensor] | None = None,
):
    import torch
    from executorch.exir import to_edge_transform_and_lower

    from executorch_npu import (
        AscendCompileOptions,
        AscendPartitioner,
        aten_edge_compile_config,
    )

    options = AscendCompileOptions(
        method_name=name,
        delegate_index=0,
        role="inference",
        acl_soc_name=decoding.package.soc,
        offline_build_options={"ge.exec.precision_mode_v2": "origin"},
        state_io_contract=state_contract,
        decoding=decoding,
    )
    exported = {name: torch.export.load(path)}
    if reference:
        shared = _share_weight_storages(reference, _frozen_parameters(exported[name]))
        if shared:
            _malloc_trim()
            print(
                f"[DEDUP] DFlash {name}: {shared / 2**30:.2f} GiB shared before lowering"
            )
    with _EDGE_SHIM_LOCK:
        restore = _release_eps_after_edge(exported)
        try:
            manager = to_edge_transform_and_lower(
                exported,
                partitioner={name: [AscendPartitioner(options.to_compile_specs())]},
                compile_config=aten_edge_compile_config(),
            )
        finally:
            restore()
    program = manager.exported_program(name)
    if reference:
        # ExecuTorch retains the delegate's original program for PTE emission.
        # Share any matching storage recreated during Edge conversion as well.
        shared = _share_weight_storages(reference, _dflash_delegate_parameters(program))
        if shared:
            _malloc_trim()
    return program


def compile_dflash_pte(
    methods: Mapping[str, Path],
    output_dir: Path,
    *,
    decoding,
    state_contracts: Mapping[str, dict],
    register_npu_ops: bool = True,
) -> Path:
    """Compile the DFlash methods sequentially into one PTE and a shared PTD."""
    import gc

    from executorch.exir import EdgeProgramManager

    from executorch_npu import aten_edge_compile_config
    from executorch_npu.backend import compilation_session

    if decoding.package is None or set(decoding.methods.values()) != set(methods):
        raise ValueError("DFlash compilation requires a complete package contract")
    if methods.keys() != state_contracts.keys():
        raise ValueError("each compiled DFlash method needs its state I/O contract")
    if register_npu_ops:
        import torch_npu  # noqa: F401
        import torchair.ops._npu_fused_infer_attention_score_v2  # noqa: F401

    lowered = {}
    target_parameters: dict[str, Tensor] = {}
    draft_method = decoding.methods["draft_block"]
    with compilation_session():
        for name, path in methods.items():
            target_method = name != draft_method
            lowered[name] = _lower_dflash_method(
                name,
                path,
                decoding,
                state_contracts[name],
                reference=target_parameters if target_method else None,
            )
            if target_method and not target_parameters:
                target_parameters = _dflash_delegate_parameters(lowered[name])
            gc.collect()
    manager = EdgeProgramManager(lowered, compile_config=aten_edge_compile_config())
    program = manager.to_executorch()
    output_dir.mkdir(parents=True, exist_ok=True)
    pte = output_dir / "model.pte"
    with pte.open("wb") as stream:
        program.write_to_file(stream)
    program.write_tensor_data_to_file(output_dir)
    print(pte)
    return pte


def dump_tensor(path: Path, tensor: Tensor) -> None:
    """Serialize a tensor as contiguous little-endian raw bytes (bf16 -> uint16)."""
    import torch

    tensor = tensor.detach().cpu()
    if tensor.dtype == torch.bfloat16:
        path.write_bytes(tensor.contiguous().view(torch.uint16).numpy().tobytes())
    else:
        path.write_bytes(tensor.contiguous().numpy().tobytes())


def dump_tensors(directory: Path, items: Mapping[str, Tensor | None]) -> None:
    """Write every non-None tensor in ``items`` to ``directory / name``."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, tensor in items.items():
        if tensor is not None:
            dump_tensor(directory / name, tensor)


def random_prompt_ids(shape, vocab_size: int, reserved_token_id: int, generator):
    """Deterministic prompt token ids that avoid ``reserved_token_id``."""
    import torch

    ids = torch.randint(0, vocab_size - 1, shape, dtype=torch.long, generator=generator)
    ids[ids >= reserved_token_id] += 1
    return ids


def copy_cache_states(src_cache, dst_cache) -> int:
    """Eager mirror of runtime state handoff (prefill -> decode).

    Copies every matching-shape/dtype buffer from ``src_cache`` to
    ``dst_cache``; python-side flags remain per-instance.
    """
    import torch

    src_buffers = dict(src_cache.named_buffers())
    copied = 0
    with torch.no_grad():
        for name, buffer in dst_cache.named_buffers():
            source = src_buffers.get(name)
            if (
                source is not None
                and source.shape == buffer.shape
                and source.dtype == buffer.dtype
            ):
                buffer.copy_(source)
                copied += 1
    return copied


def op_counts_from_timings(timings: Mapping[str, dict], names) -> dict[str, dict]:
    """Collect per-method op counts already recorded by ``save_pt2``."""
    return {
        name: dict(timings[name]["target_counts"])
        for name in names
        if name in timings and "target_counts" in timings[name]
    }


def patch_torch_symbol_is_type() -> None:
    """torch 2.9/2.11 workaround for multi-symbol derived dims.

    ``torch.export._trace._replace_unbacked_bindings`` iterates
    ``shape_env.var_to_range`` keys and calls ``symbol_is_type``, which raises
    ``AssertionError("expected sympy.Symbol")`` for non-bare keys (e.g.
    ``S1 + S2 + K`` in mm_prefill). Return False for non-Symbol expressions.
    """
    import sympy
    import torch.utils._sympy.symbol as symbol_module

    if getattr(symbol_module, "_executorch_npu_expr_tolerant", False):
        return
    original = symbol_module.symbol_is_type

    def tolerant_symbol_is_type(sym, prefix):
        if not isinstance(sym, sympy.Symbol):
            return False
        return original(sym, prefix)

    symbol_module.symbol_is_type = tolerant_symbol_is_type
    symbol_module._executorch_npu_expr_tolerant = True


def patch_host_only_platform_checks() -> None:
    """Device-less (host-only) compile support for torchair ``is_arch35()``."""
    import os

    if os.environ.get("EXECUTORCH_NPU_HOST_ONLY", "0") != "1":
        return
    soc = os.environ.get("ACL_SOC_NAME", "")
    if not soc:
        return
    import torch_npu

    torch_npu.npu.get_device_name = lambda device_id=None: soc

    from torch_npu.dynamo.torchair._utils import check_platform

    answer = "Ascend910_95" in soc or "Ascend950" in soc
    check_platform.is_arch35 = lambda: answer


def compile_mm_manifest(
    pt2_dir: Path,
    output_dir: Path,
    *,
    acl_soc_name: str,
    split: bool = False,
    only: str | None = None,
    precision_mode: str = "origin",
    before_compile=None,
) -> dict:
    """Manifest-driven multimodal PTE compiler shared by Gemma4 and Qwen3.5."""
    import json

    patch_torch_symbol_is_type()
    manifest = load_mm_manifest(pt2_dir)
    if before_compile is not None:
        before_compile(manifest)

    methods, roles = manifest["methods"], manifest["roles"]
    if only is not None and only not in methods:
        raise SystemExit(
            f"--only {only} is not declared in the manifest: {sorted(methods)}"
        )

    do_split = split or only is not None
    timings: dict = {}
    started = time.perf_counter()
    if not do_split:
        compile_pte(
            methods,
            output_dir,
            acl_soc_name=acl_soc_name,
            roles=roles,
            precision_mode=precision_mode,
            timings=timings,
        )
    else:
        names = (only,) if only else tuple(methods)
        for name in names:
            batch_timings: dict = {}
            compile_pte(
                {name: methods[name]},
                output_dir / name.removeprefix("mm_"),
                acl_soc_name=acl_soc_name,
                roles={name: roles[name]},
                precision_mode=precision_mode,
                timings=batch_timings,
            )
            timings[name] = batch_timings
    timings["total_s"] = time.perf_counter() - started
    timings_name = (
        "mm_pte_timings.json"
        if only is None
        else f"{only.removeprefix('mm_')}_timings.json"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / timings_name).write_text(json.dumps(timings, indent=2) + "\n")
    return timings
