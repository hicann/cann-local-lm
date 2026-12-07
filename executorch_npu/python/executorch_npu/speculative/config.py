# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""DFlash build contracts. Candidate budgets exclude the starting token."""

from __future__ import annotations

from math import prod
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


Count = Annotated[int, Field(ge=1, le=1023)]
DFLASH_METHODS = frozenset({"prefill", "verify", "verify_single", "draft_block"})


class SignatureTensor(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    name: str
    dtype: str
    shape: list[int | str]


class MethodSignature(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    inputs: list[SignatureTensor]
    outputs: list[SignatureTensor]


class StateEstimate(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    committed_bytes: Annotated[int, Field(ge=0)]
    scratch_bytes: Annotated[int, Field(ge=0)]
    auxiliary_bytes: Annotated[int, Field(ge=0)]
    double_buffered_device_bytes: Annotated[int, Field(ge=0)]
    excludes: list[str]


class PackageMetadata(BaseModel):
    """Deployment properties shared by all delegate manifests in one PTE."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    version: Literal[1]
    target: Annotated[str, Field(min_length=1)]
    soc: Annotated[str, Field(min_length=1)]
    precision: Literal["bfloat16"]
    model_type: Annotated[str, Field(min_length=1)]
    execution_abi: Literal["stateful"]
    prefill_min_length: Annotated[int, Field(ge=1)]
    max_seq_len: Annotated[int, Field(ge=2)]
    capacity: Annotated[int, Field(ge=2, le=1048576)]
    vocab_size: Annotated[int, Field(ge=2)]
    eos_ids: list[Annotated[int, Field(ge=0)]]
    window: Annotated[int, Field(ge=0)]
    checkpoint_files: dict[str, dict[str, str]] = Field(default_factory=dict)
    checkpoint_weights: dict[str, dict[str, str]] = Field(default_factory=dict)
    method_signatures: dict[str, MethodSignature] = Field(default_factory=dict)
    state_estimate: StateEstimate | None = None
    validated_on_device: bool = False

    @model_validator(mode="after")
    def validate_execution(self):
        if self.prefill_min_length >= self.max_seq_len:
            raise ValueError(
                "minimum prefill length must be smaller than context capacity"
            )
        return self


class CommitRule(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    target: Annotated[str, Field(min_length=1)]
    source: Annotated[str, Field(min_length=1)]
    shape: list[Annotated[int, Field(gt=0, le=2**63 - 1)]]
    axis: Annotated[int, Field(ge=0)]
    append: bool
    source_width: Annotated[int, Field(gt=0, le=2**63 - 1)]
    dtype: Literal["bfloat16"] = "bfloat16"

    @model_validator(mode="after")
    def validate_layout(self):
        if self.axis >= len(self.shape) or (
            not self.append and self.shape[self.axis] != 1
        ):
            raise ValueError("invalid commit layout axis/snapshot width")
        if self.target == self.source:
            raise ValueError("committed and scratch states must be distinct")
        scratch = self.shape.copy()
        scratch[self.axis] = self.source_width
        if max(prod(scratch), prod(self.shape)) > (2**64 - 1) // 2:
            raise ValueError("state size overflows runtime byte count")
        return self


class DecodingConfig(BaseModel):
    """Chain and block widths, target states and method names embedded in the PTE."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    structure: Literal["chain"]
    provider: Literal["dflash"]
    acceptance: Literal["greedy"] = "greedy"
    max_draft_tokens: Count
    depth: Count
    children: Literal[1]
    verify_width: Annotated[int, Field(ge=1, le=1024)]
    block_size: Count
    mask_token_id: Annotated[int, Field(ge=0)]
    feature_layers: Annotated[list[Annotated[int, Field(ge=0)]], Field(min_length=1)]
    methods: dict[str, str] = Field(default_factory=dict)
    commit_rules: list[CommitRule] = Field(default_factory=list)
    package: PackageMetadata | None = None

    @model_validator(mode="after")
    def validate_configuration(self):
        if self.depth != self.max_draft_tokens:
            raise ValueError("DFlash chain depth must equal the draft token budget")
        if self.max_draft_tokens >= self.block_size:
            raise ValueError("DFlash requires 1 <= K < block size")
        if self.verify_width > self.max_draft_tokens + 1:
            raise ValueError("DFlash requires 1 <= verify width <= K+1")
        if len(set(self.feature_layers)) != len(self.feature_layers):
            raise ValueError("duplicate target feature layers")
        if self.methods:
            self.validate_methods()
        targets = {rule.target for rule in self.commit_rules}
        sources = {rule.source for rule in self.commit_rules}
        if len(targets) != len(self.commit_rules):
            raise ValueError("duplicate committed state")
        if len(sources) != len(self.commit_rules):
            raise ValueError("duplicate scratch state")
        if targets & sources:
            raise ValueError("scratch aliases a committed state")
        if any(rule.source_width != self.verify_width for rule in self.commit_rules):
            raise ValueError("scratch state width must equal verify width")
        if self.package is not None:
            self._validate_package(self.package)
        return self

    def validate_methods(self):
        if self.methods.keys() != DFLASH_METHODS:
            raise ValueError(f"DFlash requires exactly {sorted(DFLASH_METHODS)}")
        mapped = self.methods.values()
        if not all(mapped) or len(set(mapped)) != len(mapped):
            raise ValueError("logical methods must map to distinct PTE methods")

    def _validate_package(self, package: PackageMetadata):
        self.validate_methods()
        if set(package.method_signatures) != set(self.methods.values()):
            raise ValueError("DFlash package requires a signature for every method")
        if not self.commit_rules:
            raise ValueError("DFlash package requires state commit rules")
        required_capacity = package.max_seq_len + max(
            self.verify_width, self.block_size
        )
        if package.capacity != required_capacity:
            raise ValueError("package cache capacity differs from decoding contract")
        if any(
            rule.append and rule.shape[rule.axis] != package.capacity
            for rule in self.commit_rules
        ):
            raise ValueError("append state width must equal package capacity")
        if self.max_draft_tokens >= package.max_seq_len:
            raise ValueError("candidate budget must be smaller than context capacity")
        if self.mask_token_id >= package.vocab_size or any(
            token >= package.vocab_size for token in package.eos_ids
        ):
            raise ValueError("mask or end-of-sequence token outside vocabulary")
