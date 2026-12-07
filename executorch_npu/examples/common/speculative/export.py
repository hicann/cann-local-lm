# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Capture the four stateful DFlash methods and compile a single PTE/PTD pair."""

from __future__ import annotations

import json
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from examples.common.export import write_method_signature
from executorch_npu.speculative.config import (
    CommitRule,
    DecodingConfig,
    PackageMetadata,
)

from .dflash import DFlashBlock, read_dflash_settings
from .weights import (
    checkpoint_fingerprint,
    checkpoint_weight_identity,
    validate_tokenizers,
)


def _configuration(args, config, settings):
    k = settings.block_size - 1 if args.draft_tokens is None else args.draft_tokens
    decoding = DecodingConfig(
        structure="chain",
        provider=args.provider,
        max_draft_tokens=k,
        depth=k,
        children=1,
        verify_width=k + 1 if args.verify_width is None else args.verify_width,
        block_size=settings.block_size,
        mask_token_id=settings.mask_token_id,
        feature_layers=list(settings.feature_layers),
    )
    capacity = args.max_seq_len + max(decoding.verify_width, settings.block_size)
    if k >= args.max_seq_len or capacity > 1048576:
        raise ValueError("invalid context capacity for the selected DFlash block")
    minimum = 4 if config.model_type == "qwen3_5_text" else 2
    if args.max_seq_len < minimum + 2:
        raise ValueError(f"--max-seq-len must be at least {minimum + 2}")
    trace = getattr(args, "trace_seq_len", None)
    if trace is None:
        trace = min(8, args.max_seq_len - 1)
    if not minimum <= trace < args.max_seq_len:
        raise ValueError(f"trace length must be in [{minimum}, {args.max_seq_len - 1}]")
    return decoding, capacity, minimum, trace


def _save_method(module, control, sources, path, dynamic_shapes=None):
    states = tuple(
        torch.zeros(spec.shape, dtype=getattr(torch, spec.dtype)) for _, spec in sources
    )
    program = torch.export.export(
        module.eval(),
        (),
        kwargs={"control": control, "states": states},
        strict=False,
        dynamic_shapes=dynamic_shapes,
    )
    torch.export.save(program, path)
    write_method_signature(program, path)
    user_inputs = program.graph_signature.user_inputs
    nodes = {node.name: node for node in program.graph_module.graph.nodes}
    bindings = []
    for name, (state_id, spec) in zip(
        user_inputs[len(control) :], sources, strict=True
    ):
        if nodes[name].users:
            bindings.append(
                {
                    "state_id": state_id,
                    "dtype": spec.dtype,
                    "shape": list(spec.shape),
                    "reset_policy": "never",
                    "reset_owner": False,
                    "host_visibility": "device_only",
                    "source_input_name": name,
                    "access": "read_only",
                }
            )
    return {"bindings": bindings, "allow_mixed": True}


def _verify_control(width, capacity):
    positions = torch.arange(width)
    mask = (torch.arange(capacity) <= positions[:, None]).reshape(1, 1, width, capacity)
    return (
        torch.zeros((1, width), dtype=torch.long),
        positions,
        positions.clone(),
        positions - 1,
        torch.tensor([width]),
        mask,
        mask.clone(),
    )


def _prefill_inputs(trace, capacity, window):
    positions = torch.arange(trace)
    columns = torch.arange(capacity)
    allowed = columns <= positions[:, None]
    sliding = allowed & (columns + window > positions[:, None]) if window else allowed
    return (
        torch.zeros((1, trace), dtype=torch.long),
        positions,
        allowed.reshape(1, 1, trace, capacity),
        sliding.reshape(1, 1, trace, capacity),
    )


def _capture_methods(modules, decoding, dimensions, destination):
    prefill, verifier, draft = modules
    capacity, minimum, maximum, trace = dimensions
    window = getattr(prefill.model.config, "sliding_window", 0) or 0
    length = torch.export.Dim("prompt_length", min=minimum, max=maximum - 1)
    control = _prefill_inputs(trace, capacity, window)
    dynamic_shapes = {
        "control": ({1: length}, {0: length}, {2: length}, {2: length}),
        "states": (),
    }
    contracts = {
        "prefill": _save_method(
            prefill, control, (), destination / "prefill.pt2", dynamic_shapes
        )
    }
    sources = [(f"target.{spec.name}", spec) for spec in prefill.specs]
    target = [
        (name, spec) for name, spec in sources if not spec.name.startswith("dflash_")
    ]
    for method, width in (("verify", decoding.verify_width), ("verify_single", 1)):
        contracts[method] = _save_method(
            verifier,
            _verify_control(width, capacity),
            target,
            destination / f"{method}.pt2",
        )
    width = decoding.block_size
    tokens = torch.full((1, width), decoding.mask_token_id, dtype=torch.long)
    control = (tokens, torch.arange(width))
    contracts["draft_block"] = _save_method(
        draft,
        control,
        [(name, spec) for name, spec in sources if spec.name.startswith("dflash_")],
        destination / "draft_block.pt2",
    )
    return contracts


def _load_modules(model_path, draft_path, settings, dimensions):
    from examples.auto import AutoModelForCausalLM

    from .prefill import TargetPrefill

    capacity, width = dimensions
    target = (
        AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            strict=True,
            local_files_only=True,
            low_cpu_mem_usage=True,
            attn_implementation="eager",
        )
        .to("cpu")
        .eval()
        .requires_grad_(False)
    )
    draft = DFlashBlock(target, draft_path, settings)
    prefill = TargetPrefill(target, capacity, draft.network)
    if target.config.model_type == "qwen3_5_text":
        from examples.qwen3_5.speculative.verify import QwenBlockVerifier as Verifier
    else:
        from examples.gemma4.speculative.verify import GemmaBlockVerifier as Verifier
    return prefill, Verifier(target, draft.network, prefill.specs, width), draft


def _state_rules(specs, width):
    return [
        CommitRule(
            target="target." + spec.name,
            source="scratch." + spec.name,
            shape=list(spec.shape),
            axis=spec.axis,
            append=spec.append,
            source_width=width,
        )
        for spec in specs
    ]


def _state_estimate(rules):
    committed = sum(prod(rule.shape) * 2 for rule in rules)
    scratch = sum(
        prod(rule.shape) // rule.shape[rule.axis] * rule.source_width * 2
        for rule in rules
    )
    return dict(
        committed_bytes=committed,
        scratch_bytes=scratch,
        auxiliary_bytes=0,
        double_buffered_device_bytes=2 * (committed + scratch),
        excludes=[
            "weights",
            "operator_workspace",
            "executor_activations",
            "cache_bookkeeping",
        ],
    )


def _metadata(args, config, capacity, minimum):
    eos = getattr(config, "eos_token_id", None)
    generation = args.model / "generation_config.json"
    if generation.exists():
        eos = json.loads(generation.read_text()).get("eos_token_id", eos)
    paths = {"target": args.model, "draft": args.draft_model}
    return {
        "version": 1,
        "target": args.model.name,
        "model_type": config.model_type,
        "execution_abi": "stateful",
        "precision": "bfloat16",
        "soc": args.soc,
        "max_seq_len": args.max_seq_len,
        "capacity": capacity,
        "prefill_min_length": minimum,
        "vocab_size": config.vocab_size,
        "window": getattr(config, "sliding_window", 0) or 0,
        "eos_ids": [] if eos is None else [eos] if isinstance(eos, int) else eos,
        "checkpoint_files": {
            name: checkpoint_fingerprint(path) for name, path in paths.items()
        },
        "checkpoint_weights": {
            name: checkpoint_weight_identity(path) for name, path in paths.items()
        },
        "validated_on_device": False,
    }


def _capture(args, directory):
    from examples.auto import AutoConfig

    if args.provider != "dflash" or args.draft_model is None:
        raise ValueError("DFlash capture requires --provider dflash and --draft-model")
    config = AutoConfig.from_pretrained(
        args.model, local_files_only=True
    ).get_text_config()
    settings = read_dflash_settings(args.draft_model, config)
    decoding, capacity, minimum, trace = _configuration(args, config, settings)
    validate_tokenizers(args.model, args.draft_model)
    modules = _load_modules(
        args.model, args.draft_model, settings, (capacity, decoding.verify_width)
    )
    contracts = _capture_methods(
        modules, decoding, (capacity, minimum, args.max_seq_len, trace), directory
    )
    rules = _state_rules(modules[0].specs, decoding.verify_width)
    signatures = {
        name: json.loads((directory / f"{name}.signature.json").read_text())
        for name in contracts
    }
    package = PackageMetadata(
        **_metadata(args, config, capacity, minimum),
        method_signatures=signatures,
        state_estimate=_state_estimate(rules),
    )
    decoding = DecodingConfig.model_validate(
        decoding.model_dump()
        | {
            "methods": {name: name for name in contracts},
            "commit_rules": rules,
            "package": package,
        }
    )
    metadata = package.model_dump() | {
        "contracts": contracts,
        "decoding": decoding.model_dump(exclude={"package"}),
    }
    (directory / "export.json").write_text(json.dumps(metadata, indent=2) + "\n")


@torch.no_grad()
def export(args):
    """Publish the PT2 methods and their shared export.json together."""
    destination = Path(args.output)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("DFlash capture directory must be new or empty")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        dir=destination.parent, prefix=f".{destination.name}-"
    ) as temporary:
        directory = Path(temporary)
        _capture(args, directory)
        directory.rename(destination)


def compile_artifacts(directory, destination, overrides=None):
    from examples.common.export import compile_dflash_pte
    from executorch_npu.speculative.package import staged_package

    directory = Path(directory)
    metadata = json.loads((directory / "export.json").read_text())
    options = overrides or {}
    metadata["soc"] = options.get("soc") or metadata["soc"]
    package = {
        key: metadata[key] for key in PackageMetadata.model_fields if key in metadata
    }
    decoding = DecodingConfig.model_validate(
        metadata["decoding"] | {"package": package}
    )
    contracts = metadata["contracts"]
    if contracts.keys() != set(decoding.methods) or any(
        name != entry for name, entry in decoding.methods.items()
    ):
        raise ValueError("DFlash capture method names differ from the graph contracts")
    if decoding.package.model_type == "qwen3_5_text":
        from examples.qwen3_5.export.pte import register_chunk_gdn_converter

        register_chunk_gdn_converter(options.get("chunk_gdn_proto"))
    elif decoding.package.model_type != "gemma4_text":
        raise ValueError(f"unsupported DFlash target {decoding.package.model_type!r}")
    with staged_package(Path(destination)) as stage:
        compile_dflash_pte(
            {name: directory / f"{name}.pt2" for name in contracts},
            stage,
            state_contracts=contracts,
            decoding=decoding,
        )
