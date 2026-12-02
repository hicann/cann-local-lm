# Epair Supports AssertTensorMetadata Node Filtering

> [!NOTE] Document status
> This document is split from the design draft dated 2026-07-10, "Epair Supports SymPack Optimization and the AssertTensorMetadata Type", and keeps only the `_assert_tensor_metadata` node filtering part; the SymPack merging optimization has been retired and its content is no longer retained. For current interface documentation, see [EpairModelLoader API](../api/epair_model_loader.md).

## Introduction

### Purpose

This document describes one optimization introduced at the GE Graph construction stage of the C++ Backend:

**AssertTensorMetadata node filtering**: filter `aten._assert_tensor_metadata` nodes during the `PlanNodes` stage, solving the problem where metadata validation nodes automatically inserted by PyTorch 2.9 `torch.export` block GE graph conversion.

The optimization is implemented inside the C++ Backend. It does not modify the Python-side export flow and does not change the epair format.

### Scope

**Included**:

- `_assert_tensor_metadata` node filtering in the `PlanNodes` stage
- Comparison of the flow differences between the torchair and delegate paths

**Excluded**:

- Changes to the epair serialization format
- Python-side converter changes

---

## Overview

### Software overview

torch-delegate converts a PyTorch model into a `.epair` archive via `torch.export` + the torchair converter, then loads it on the C++ side and builds a GE Graph for execution.

#### Problem AssertTensorMetadata noise nodes

PyTorch 2.9 `torch.export` inserts an `aten._assert_tensor_metadata` validation node before every `aten.to.*`. The node schema is `-> ()` (no output) and it has no computational semantics, yet it blocks conversion because torchair has no matching converter.

This design filters the node by `node.target` during the C++ `PlanNodes` stage, leaving the EP JSON unchanged.

#### Product environment

```mermaid
flowchart TD
  subgraph Python["Python export side (unchanged)"]
    EP["torch.export.ExportedProgram<br/>(contains _assert_tensor_metadata)"]
    TA["torchair _optimize_and_convert"]
    EPAIR[".epair archive<br/>contains ascend_ir (mock assert)"]
  end

  subgraph CPP["C++ Backend (modified by this design)"]
    BUILDER["GeGraphBuilder::Build"]
    PLAN["PlanNodes<br/>(filter _assert_tensor_metadata)"]
    FINALIZE["FinalizeGraph"]
    SESSION["GeSession"]
  end

  EP --> TA --> EPAIR
  EPAIR --> BUILDER
  BUILDER --> PLAN --> FINALIZE --> SESSION
```

### Software features

| Feature | Module | Description |
|------|------|------|
| AssertTensorMetadata filtering | `PlanNodes` | Skip `_assert_tensor_metadata` by `node.target` without creating a GE GNode |

### Design constraints

1. **Do not change the epair format**: EP JSON stays unchanged
2. **Do not change the Python side**: `torchair_converter.py` and `epair/writer.py` remain unchanged
3. **Zero-overhead no-op**: for graphs without target nodes, the filtering path is a no-op
4. **Minimal changes**: for assert_tensor_metadata, add only one target-matching condition to the `PlanNodes` loop

---

## Feature `_assert_tensor_metadata` node filtering

### Overall introduction

While traversing EP JSON nodes in `PlanNodes`, skip `_assert_tensor_metadata` nodes by `node.target`. The node schema is `-> ()` (no output), so skipping it does not affect any data dependency.

### Functional requirement Filtering in the PlanNodes stage

```cpp
static bool IsAssertTensorMetadataNode(const ParsedNode &node) {
    return node.target == "torch.ops.aten._assert_tensor_metadata.default";
}

Status PlanNodes(...) {
    for (const auto &node : parser.Nodes()) {
        if (IsAssertTensorMetadataNode(node)) {
            TDLOGI("PlanNodes skipping _assert_tensor_metadata node: %s", node.name.c_str());
            continue;
        }
        // ... existing node planning logic
    }
}
```

**Safety**: the node `outputs` is empty (schema `-> ()`), with no downstream references, so no edge disconnection/reconnection is needed. Its input nodes (such as `aten.mm`) are always consumed normally by other nodes (such as `aten.to.dtype`).

### How it is produced

`torch.export.export()` internally runs `_insert_aten_to_metadata_assert_pass` (`torch/_export/utils.py:659`), inserting `aten._assert_tensor_metadata.default` before `aten.to.device` / `aten.to.dtype` / `aten.to.dtype_layout` nodes. Any model containing `tensor.to(dtype)` / `tensor.float()` / `tensor.bfloat16()` triggers it.

**FX Graph example** (a simple model with 2 `aten.to.dtype`):

```text
%mm → %_assert_tensor_metadata_default(num_users=0) → %to.dtype → %relu
     → %_assert_tensor_metadata_default_1(num_users=0) → %to.dtype → return
```

Each validation node has `num_users=0` (no consumers).

**In EP JSON** the node stays as is, and torchair's try/except creates a mock `ascend_ir` for it (`source=""`). C++ `PlanNodes` filters by `target` and does not create a GE GNode.

---

## Comparison with the torchair flow

### AssertTensorMetadata comparison

| Path | Contains the node | Behavior | Result |
|------|----------|------|------|
| torchair `torch.compile` (direct) | No (dynamo trace does not go through `torch.export`) | Naturally immune | Success |
| torchair `torch.compile` (based on EP) | Yes | `get_or_auto_gen_converter` throws RuntimeError | Failure |
| delegate epair (no filtering) | Yes | Mock node enters `PlanFallbackNode` | Failure |
| delegate epair (after filtering) | Yes (EP JSON unchanged) | PlanNodes skips by target | Success |

**Key point**: the torchair direct compile path does not go through `torch.export` and is naturally immune; delegate must go through it, and filtering at the C++ graph construction stage is enough.

---

## Non-functional requirements

### Maintainability

- assert_tensor_metadata filtering is a 3-line function placed at the top of the `PlanNodes` loop

### Testability

- assert_tensor_metadata filtering can verify the GE Graph dump with a minimal model (only `aten.to.dtype`)

### Reliability

- `_assert_tensor_metadata` has no output, so filtering carries no risk of dangling edges
- Exact string matching on `node.target` avoids affecting other nodes

### Performance

- assert_tensor_metadata filtering: one O(1) string comparison each time

---

## Interface design

This design adds no new public interfaces. Internal changes:

- `ge_graph_builder.cc`: `PlanNodes()` gains filtering

---

## Software design

### Key data structures

assert_tensor_metadata filtering adds no data structure and uses `ParsedNode::target` directly.

### Key techniques

#### assert_tensor_metadata filtering

At the top of the `PlanNodes` loop, match `node.target` exactly and `continue` to skip. The node has no output (schema `-> ()`), so no edge operations are needed. Its inputs always have other consumers (such as `aten.to.dtype`).

### Flow design

```mermaid
sequenceDiagram
  autonumber
  participant Builder as GeGraphBuilder

  Note over Builder: Build() pipeline
  Builder->>Builder: PreparePlaceholders
  Builder->>Builder: PlanNodes (filter _assert_tensor_metadata)
  Builder->>Builder: FinalizeGraph
```

### Modifications to submodules

| Module | Modification |
|------|------|
| `csrc/backend/ge_graph_builder.cc` | `PlanNodes()` gains filtering |

### Error handling

| Error | Status |
|------|--------|
| No target node in the graph | `SUCCESS` (no-op, zero overhead) |
| `_assert_tensor_metadata` non-empty outputs | Cannot happen (guaranteed by schema) |

---

## Safety check

| Check item | Description |
|--------|------|
| Resource lifetime | Filtering allocates no resources |
| Threading | All execution is synchronous |

---

## Compatibility check

| Scenario | Result |
|------|------|
| Old epair running on new code | Normal filtering, behavior unchanged |
| epair format / public API | Unchanged |

---

## DT design

### Test design

| Category | Feature | Test item | Method |
|------|------|--------|------|
| Function | Assert | EP JSON contains validation nodes | Check JSON after `torch.export` |
| Function | Assert | C++ GE Graph contains no validation nodes | Dump GE Graph to verify |
| Function | Assert | No `aten.to` → no-op | Filtering matches no node |
| Function | Assert | Output consistent after filtering | C++ vs Python reference `max‖diff‖=0` |
| Compatibility | Assert | Pure tensor model | Behavior unchanged |

### Test framework

UT uses GoogleTest (`SkipsAssertTensorMetadataNodes` in `test_ge_graph_builder.cc`), and ST uses the `examples/assert_tensor_metadata_demo` example project.

---

## Acceptance criteria

1. **AssertTensorMetadata**: EP JSON contains the node, GE Graph does not, output max|diff| = 0
2. **Compatibility**: old epair loads normally; pure tensor model behavior unchanged; EP JSON unchanged

---

## Appendix

### Appendix A `_assert_tensor_metadata` schema

```text
aten::_assert_tensor_metadata(
    Tensor a, SymInt[]? size=None, SymInt[]? stride=None,
    ScalarType? dtype=None, *, Device? device=None, Layout? layout=None
) -> ()
```

- **Output**: none (`-> ()`)
- **Semantics**: validate at runtime whether tensor metadata matches export time
- **Trigger**: the graph contains `aten.to.device` / `aten.to.dtype` / `aten.to.dtype_layout`

### Appendix B Relevant PyTorch internal code locations

| File | Line | Description |
|------|------|------|
| `torch/_export/utils.py` | 659 | Definition of `_insert_aten_to_metadata_assert_pass` |
| `torch/_export/utils.py` | 735 | Pass call site |
| `torch/_subclasses/functional_tensor.py` | 263 | Another insertion path in `FunctionalTensor.to()` |

### Appendix C Minimal verification example

```python
class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(4, 3))
    def forward(self, x):
        y = torch.mm(x, self.weight)
        y = y.to(torch.float32)     # → aten.to.dtype → _assert_tensor_metadata
        y = torch.relu(y)
        return y.to(torch.bfloat16)  # → aten.to.dtype → _assert_tensor_metadata
```

Triggered by standard `aten.to.dtype` alone; no custom operator and no fallback codegen required.
