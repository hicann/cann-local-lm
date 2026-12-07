# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""DFlash method compilation and compatibility with ordinary PTE/PTD exports."""

import shutil
from contextlib import nullcontext

import pytest
import torch
from conftest import make_manifest, read_manifest_payload
from executorch import exir
from executorch.exir import EdgeProgramManager
from executorch.exir.lowered_backend_module import LoweredBackendModule
from test_backend import (
    _fake_torch_delegate,
    _FakeOfflineCompiler,
    _mock_ge_initialization,
)

from examples.common.export import _lower_dflash_method, compile_dflash_pte
from executorch_npu import aten_edge_compile_config
from executorch_npu.artifacts.manifest import Manifest
from executorch_npu.backend import compilation_session
from executorch_npu.compiler import delegate_adapter, pipeline
from executorch_npu.speculative.config import DecodingConfig
from executorch_npu.speculative.package import (
    _open_pte,
    ARTIFACT_FILES,
    read_package,
    staged_package,
)


def config(**overrides):
    values = dict(
        structure="chain",
        provider="dflash",
        depth=2,
        children=1,
        max_draft_tokens=2,
        block_size=4,
        verify_width=2,
        mask_token_id=7,
        feature_layers=[0],
    )
    return DecodingConfig.model_validate(values | overrides)


@pytest.mark.parametrize(
    "change",
    [
        {"max_draft_tokens": 4, "depth": 4},
        {"verify_width": 4},
        {"acceptance": "sampling"},
        {"structure": "tree"},
        {"provider": "mtp"},
        {"methods": {"draft_step": "draft_step"}},
    ],
)
def test_rejects_incompatible_dflash_contract(change):
    with pytest.raises(ValueError):
        config(**change)


def test_ordinary_manifest_keeps_existing_wire_fields():
    ordinary = make_manifest()
    encoded = Manifest.model_validate(ordinary).to_bytes()
    assert read_manifest_payload(encoded) == ordinary


def compiled_config():
    methods = {
        name: name for name in ("prefill", "verify", "verify_single", "draft_block")
    }
    tensor = {"name": "x", "dtype": "float32", "shape": ["batch", 4]}
    signature = {"inputs": [tensor, tensor], "outputs": [tensor]}
    return config(
        methods=methods,
        commit_rules=[
            dict(
                target="target.k",
                source="scratch.k",
                shape=[36, 4],
                axis=0,
                append=True,
                source_width=2,
            )
        ],
        package=dict(
            version=1,
            execution_abi="stateful",
            prefill_min_length=2,
            max_seq_len=32,
            capacity=36,
            target="test",
            soc="Ascend910_9362",
            precision="bfloat16",
            model_type="gemma4_text",
            vocab_size=8,
            eos_ids=[1],
            window=0,
            method_signatures={name: signature for name in methods},
        ),
    )


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"target": "target.v"}, "duplicate scratch state"),
        ({"target": "scratch.k", "source": "scratch.v"}, "scratch aliases"),
        (
            {"target": "target.v", "source": "scratch.v", "axis": 1, "shape": [36, 35]},
            "append state width",
        ),
    ],
)
def test_package_contract_rejects_invalid_commit_rules(change, error):
    payload = compiled_config().model_dump()
    first = payload["commit_rules"][0]
    payload["commit_rules"].append(first | change)
    with pytest.raises(ValueError, match=error):
        DecodingConfig.model_validate(payload)


class WeightedAdd(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1, 4), requires_grad=False)

    def forward(self, x, y):
        return x + y + self.weight


@pytest.fixture
def captured_add(monkeypatch, tmp_path):
    _mock_ge_initialization(monkeypatch)
    monkeypatch.setattr(delegate_adapter, "torchair_reshape_inference", nullcontext)
    monkeypatch.setattr(delegate_adapter, "_load_torch_delegate", _fake_torch_delegate)
    monkeypatch.setattr(pipeline, "offline_compiler", _FakeOfflineCompiler())
    batch = torch.export.Dim("batch", min=2, max=4)
    capture = torch.export.export(
        WeightedAdd(),
        (torch.ones(2, 4), torch.ones(2, 4)),
        dynamic_shapes=({0: batch}, {0: batch}),
    )
    pt2 = tmp_path / "method.pt2"
    torch.export.save(capture, pt2)
    return pt2


def _compile_package(pt2, dest):
    decoding = compiled_config()
    with staged_package(dest) as stage:
        compile_dflash_pte(
            {name: pt2 for name in decoding.methods},
            stage,
            state_contracts={name: {} for name in decoding.methods},
            decoding=decoding,
            register_npu_ops=False,
        )
    return dest


@pytest.fixture
def compiled_package(captured_add, tmp_path):
    return _compile_package(captured_add, tmp_path / "package")


def test_target_weight_storage_is_shared_before_and_after_lowering(
    captured_add, monkeypatch, tmp_path
):
    lower = exir.to_edge_transform_and_lower
    weights = {}

    def record_weights(programs, **kwargs):
        name, program = next(iter(programs.items()))
        incoming = program.state_dict["weight"]
        if name in {"verify", "verify_single"}:
            assert incoming.is_set_to(weights["prefill"])
        manager = lower(programs, **kwargs)
        delegate = next(
            module
            for module in manager.exported_program(name).graph_module.modules()
            if isinstance(module, LoweredBackendModule)
        )
        weight = delegate.original_module.state_dict["weight"]
        if name == "verify":
            # Exercise rebinding a storage recreated by Edge conversion.
            weight = torch.nn.Parameter(weight.clone(), requires_grad=False)
            delegate.original_module.state_dict["weight"] = weight
        weights[name] = weight
        return manager

    monkeypatch.setattr(exir, "to_edge_transform_and_lower", record_weights)
    dest = _compile_package(captured_add, tmp_path / "shared")

    assert weights["prefill"].is_set_to(weights["verify"])
    assert weights["prefill"].is_set_to(weights["verify_single"])
    assert not weights["prefill"].is_set_to(weights["draft_block"])
    assert read_package(dest)["decoding"]["provider"] == "dflash"


def test_four_method_compilation_publishes_one_shared_ptd(compiled_package):
    dest = compiled_package
    decoding = compiled_config()
    assert {path.name for path in dest.iterdir()} == set(ARTIFACT_FILES)
    assert read_package(dest)["decoding"] == decoding.model_dump(exclude_none=True)
    assert (dest / ARTIFACT_FILES[1]).read_bytes().count(b"fake-weight") == 1
    with _open_pte(dest) as index:
        assert index.discovery.runtime_protocol.artifact_abi == 2
        assert {
            name: manifest.runtime_protocol.artifact_abi
            for name, _, manifest in index.delegates()
        } == dict.fromkeys(decoding.methods.values(), 2)


@pytest.mark.parametrize("legacy_package", [True, False], ids=["legacy", "mixed"])
def test_staging_rejects_legacy_delegate_abis(
    compiled_package, tmp_path, legacy_package
):
    pte_name, ptd_name = ARTIFACT_FILES
    pte = (compiled_package / pte_name).read_bytes()
    current, legacy = b'"artifact_abi":2', b'"artifact_abi":1'
    if legacy_package:
        pte = pte.replace(current, legacy)
        error = "publishing DFlash requires artifact ABI"
    else:
        with _open_pte(compiled_package) as index:
            verifier = next(m for name, _, m in index.delegates() if name == "verify")
        encoded = verifier.to_bytes()
        pte = pte.replace(encoded, encoded.replace(current, legacy))
        error = "delegate artifact ABI differs from discovery"
    destination = tmp_path / "republished"
    with pytest.raises(ValueError, match=error):
        with staged_package(destination) as stage:
            (stage / pte_name).write_bytes(pte)
            shutil.copyfile(compiled_package / ptd_name, stage / ptd_name)
            if legacy_package:
                assert read_package(stage)["decoding"]["provider"] == "dflash"
    assert not destination.exists()


def test_staging_rejects_extra_method_without_ascend_delegate(captured_add, tmp_path):
    decoding = compiled_config()
    with compilation_session():
        methods = {
            name: _lower_dflash_method(name, captured_add, decoding, {})
            for name in decoding.methods
        }
    program = EdgeProgramManager(
        methods,
        constant_methods={"extra_cpu": 1},
        compile_config=aten_edge_compile_config(),
    ).to_executorch()
    destination = tmp_path / "package"
    with pytest.raises(ValueError, match="PTE methods differ from decoding contract"):
        with staged_package(destination) as stage:
            with (stage / ARTIFACT_FILES[0]).open("wb") as stream:
                program.write_to_file(stream)
            program.write_tensor_data_to_file(stage)
    assert not destination.exists()
