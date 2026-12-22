# TorchDelegate Partitioning, Offline OM/OM2 Compilation, and deployable.epair Generation and Execution — Detailed Design

## Introduction

### Purpose

This document specifies the formal detailed design for the latter half of TorchDelegate capabilities: **partitioning (`EpairPartitioner`), the compiler-backend Emitter framework, AOT offline OM/OM2 artifact generation, heterogeneous code generation (`HeteroCodegen`), runner.so compilation, deployable.epair packaging (epair model packaging), and loading/execution**. The intended readers are TorchDelegate C++ developers, GE graph-compiler interface maintainers, and test designers.

This document implements all unimplemented parts of module 2 (partitioning), module 3 (compiler backend), and module 4 (heterogeneous code generation) in the "four-module overview" of [architecture.md](architecture.md), as well as steps (4)~(7) of "inter-module data flow" and the "deployable epair" format.

### Scope

This document covers:

> Implementation scope (2026-12): this iteration implements only the `ge_aot` / `om` (OM1) path and `output_format="origin"/"aot"/"om"`. `ge_jit` and the OM2 generation side are deferred; `CompileDeployable` returns `UNIMPLEMENTED` for them. Statements below about `ge_jit` / OM2 describe the target design, and the corresponding acceptance items are not delivered in this iteration. Also not delivered in this iteration (the code is authoritative): (1) extracting the shared compiler-invocation logic of `fallback_codegen` into `RunnerCompiler` / `TempDir` / `DynLib` (`fallback_codegen.cc` is unchanged; the two implementations coexist); (2) the `dlopen` probe behind `IsOm2ArtifactSupported()` (currently always returns `false`); (3) automatic environment / device detection of `soc_version` (empty by default; callers must set it); (4) "zero changes to the existing `csrc/backend/`" (`ge_graph_builder.cc`, `graph_build_utils.{h,cc}` and `epair_archive.{h,cc}` received equivalent refactors / hardening so the subgraph path can reuse them; whole-graph behaviour is unchanged).

- Module 2: `EpairPartitioner` partitioning (`ParsedModel` → `PartitionedGraph`, NPU/CPU partitioning + boundary analysis + format validation)
- Module 3: `IUnitEmitter` Emitter framework (`CpuSegmentEmitter` / `GeAotEmitter` / `GeJitEmitter` / `SyncEmitter` / `EmitterFactory`) and boundary-transfer planning (`BoundaryTransferPlanner`)
- Module 3: NPU subgraph offline compilation (OM1: `aclgrphBuildModel`; OM2: complete consumer-side implementation, generation-side interface reserved). Artifacts are returned as **in-memory entries**: OM1 is a single entry, OM2 is multiple entries, sharing the same `IModelArtifactBuilder` abstraction; the abstraction is published externally through `model_artifact_builder.h`
- Ownership of the GE offline compile session (`aclgrphBuildInitialize/Finalize`): the `CompileDeployable` orchestration layer owns exactly one Acquire/Release pair; with `reuse_existing_session=1` the session is never touched; `IModelArtifactBuilder::Build` itself never owns a session
- Compile option layering: process-level `global_options` and per-model `build_options` are passed through separately; external weight directory `external_weight_dir` (artifacts enter the archive as `kExternalWeight` entries)
- Module 4: `HeteroCodegen` (`RunnerCodegen` generates runner.cpp → `RunnerCompiler` compiles runner.so → `EpairArchiveWriter` packages deployable.epair)
- deployable.epair archive format and manifest extension
- Deployment-side runtime `td::aot` (load/run/unload deployable.epair) and the runner.so exported C ABI (`TdAotModel*`, aligned with GE OM2 ABI compatibility rules)
- External compilation entry `td::EpairCompiler::CompileDeployable`
- Python export and AOT entry points: additive extension of `epair_save` with `output_format="origin"|"om"|"aot"` + `configs` (existing export function, unified export entry, shaped after `torch_tensorrt.save` / AOTI `aoti_compile_and_package`); new module `torch_delegate/aot.py`: `aot_compile` (one-shot convenience wrapper, aligned with AOTI `aot_compile`), `load_epair` → `EpairRunner` (aligned with `aoti_load_package`, `torch.Tensor` in and out), `is_om2_supported`; `read_epair_manifest` for read-only metadata
- Complete test samples (UT/ST) and stub extension plan
- Coexistence constraints with existing functionality (`EpairModelLoader` whole-graph JIT path, Python `export_to_epair`/`epair_save`/`epair_load`)

Out of scope:

- Merging non-contiguous NPU subgraphs (merging NPU segments separated by CPU nodes; reserved in architecture, not implemented in this phase)
- Executing `ascend_ir.source == ""` fallback nodes in the graph under the **ge_aot** path (`EagerExecuteOp` is a host-callback op and cannot enter an offline OM; see the role-merging rules in "Functional Requirement 1"; such nodes go to the CPU segment under ge_aot)
- AOT compilation of dynamic-shape models (epairs whose **user inputs contain sym scalars**) is not supported in v1; the existing JIT path (declared "applicable" in the 0630 design) is unaffected. **Bounded dynamic tensor dimensions** (sym appearing only inside a shape) are not rejected at the entry check; `input_shape` is passed through by the caller via `build_options_json`; automatic generation on the torch_delegate side (data sources `ParsedTensorMeta::dynamic_dim_symbols` + `ParsedModel::FindRangeConstraint`, both already present) is listed as a follow-up optimization
- `FileConstant` **graph-level** weight externalization (`SubgraphGraphBuilder` does not emit FileConstant nodes; weights still enter the graph as Const). GE **compile-time** weight externalization can be enabled through options: pass `ge.externalWeight=1` via `build_options_json` together with `TdCompileOptions.external_weight_dir`; GE then writes Consts out as external files at compile time, and the orchestration layer collects them as `kExternalWeight` entries into the archive (see Functional Requirement 3)
- CPU/NPU asynchronous overlap execution (v1 uses the "static synchronization after each Device Emitter" strategy, consistent with architecture.md)
- Scenario 5 (`<<<...>>>` operators), the `DelegateSession` aggregation entry, and scenario E (recompilation from deployable)
- The **consumer side** of `output_format="om"` artifacts for runtimes owned by callers such as executorch (note: the export side, `epair_save(..., output_format="om")` itself, is in scope; see Functional Requirement 8) (packing into PTE/PTD, runtime loading and execution): implemented by the caller and out of scope for this design; this design only produces the OM / weight files and `artifacts_manifest.json`
- **OM artifact export** for runtimes owned by callers such as executorch (`epair_save(..., output_format="om")`): reuses `EpairModelLoader` lowering and `ModelArtifactBuilder`, producing only a `ge::Graph → OM/weights` artifact directory + `artifacts_manifest.json`, with no runner.so / deployable.epair; replaces the self-maintained Python `ge.offline_compile` wrapper in executorch_npu
- **Mixed backends** inside a single deployable (NPU segments `ge_aot` + fallback segments `ge_jit`): `CompileOptions.backend` is a global policy and this is not supported in v1; fallback nodes always go to CPU segments under ge_aot and always stay in NPU subgraphs under ge_jit (see Functional Requirement 1 Step 2)
- GE generation-side implementation of OM2 artifacts (belongs to the GE repository; this document defines the complete consumer-side interface and the generation-side abstraction, to be integrated after GE delivery)
- **Formal error-code system** (leftover item 7 of the 0630 acceptance criteria): this design uses the integral `td::Status` + `TDLOGE` logs; the error-code system (code-segment allocation, structured error messages) is a separate follow-up feature
- **DataDump / Profiling DFX integration** (watch item 5 of the 0630 acceptance criteria): not implemented in this iteration; mount points are reserved — `GertModelRunCallbacks` (pre/post execution callbacks, see `om2_model_api.h`) on the OM2 execution path and the runner.so `TdAotModelRun` entry/exit are natural instrumentation points, so a future DFX feature will not need to change this design's interface contracts

---

# Overall Overview

## Software Overview

### Project Introduction

TorchDelegate current version (0630 v1) already implements: Python-side `export_to_epair` exporting an **annotated-only annotated.epair**, and C++-side `EpairModelLoader` building the whole GE Graph and executing it via `GeSession` JIT online compilation. That path requires all compute nodes to be graphable (`GeGraphBuilder::IsFullyOffloaded()`), and compilation artifacts live in memory only — they cannot be persisted or deployed across processes.

This design completes the target form defined in architecture.md: the C++ side performs **partitioning → subgraph construction → offline compilation (OM/OM2) → heterogeneous code generation → runner.so → deployable.epair packaging**, and the deployment side loads deployable.epair directly through the `td::aot` runtime. For models containing CPU operators (scenario 3, where the existing path errors out directly), it provides CPU-segment execution capability.

### Product Environment Introduction

This solution lives on the C++ side of TorchDelegate (`csrc/`) and interacts with the following components:

```text
┌────────────────────────────────────────────────────────────────────┐
│  Python side (existing export unchanged + small manifest compat)    │
│  export_to_epair / epair_save ──► annotated.epair                   │
└──────────────────────────┬─────────────────────────────────────────┘
                           ▼
┌────────────────────────────────────────────────────────────────────┐
│  C++ compile side (new in this design)                              │
│  EpairCompiler::CompileDeployable                                   │
│    ├─ EpairPartitioner      partition → PartitionedGraph            │
│    ├─ SubgraphGraphBuilder  NpuSubgraph → ge::Graph (reuse)         │
│    ├─ IModelArtifactBuilder ge::Graph → OM1(.om)/OM2(model SO)      │
│    ├─ RunnerCodegen         PartitionedGraph → runner.cpp           │
│    │    └─ Emitter framework CPU/device/sync/boundary codegen       │
│    ├─ RunnerCompiler        runner.cpp → runner.so                  │
│    └─ EpairArchiveWriter    package → deployable.epair              │
└──────────────────────────┬─────────────────────────────────────────┘
                           ▼
┌────────────────────────────────────────────────────────────────────┐
│  C++ deployment side (new in this design)                           │
│  td::aot::LoadEpair / Run / Unload                                  │
│    └─ dlopen(runner.so) → TdAotModelCreate/Run/Destroy (C ABI)     │
│         ├─ OM1: aclmdlLoadFromMem + aclmdlExecuteAsync              │
│         ├─ OM2: dlopen(model SO) + GertModelLoad/RunAsync (C ABI)   │
│         └─ ge_jit: GeSession::AddGraph/CompileGraph/Run…            │
└────────────────────────────────────────────────────────────────────┘
```

External dependencies (call-only; **no existing GE repository code is modified**):

| Component | Header / library | Purpose |
|-----------|------------------|---------|
| GE online execution (already used) | `ge/ge_api_v2.h` → `libge_runner_v2.so` | ge_jit path `GeSession` |
| GE offline compilation (newly introduced) | `ge/ge_ir_build.h` → `libge_compiler.so` | `aclgrphBuildInitialize/aclgrphBuildModel/aclgrphBuildFinalize` |
| ACL runtime (already used) | `acl/acl_rt.h` → `libascendcl.so` | stream/memory management |
| ACL model execution (newly introduced) | `acl/acl_mdl.h` → `libascendcl.so` | OM1 `aclmdlLoad*/aclmdlExecuteAsync/aclmdlUnload` |
| OM2 model C ABI (newly introduced) | `inc/framework/om2/model_api/om2_model_api.h` | OM2 model SO `GertModelLoad/GertModelRunAsync/GertModelUnload` (executor role consumer) |
| libtorch (already used) | `libtorch_cpu` | CPU segment `at::_ops` static dispatch, `caffe2::serialize::PyTorchStreamWriter` |

## Software Features

1. **Partitioning**: read annotated.epair, classify compute nodes into NPU (converter) / NPU (fallback) / CPU roles based on `ascend_ir` annotations, merge by compiler-backend policy, merge contiguous segments into `NpuSubgraph` / `CpuSegment`, and produce a `PartitionedGraph` with topological order and boundary information
2. **Subgraph construction**: build each `NpuSubgraph` into an independent `ge::Graph` (reusing existing `GeWeightLoader`/`ConverterNodePlanner`/`FallbackNodePlanner`/`GraphBuildContext`)
3. **AOT offline compilation**: `ge::Graph` → in-memory entries (`aclgrphBuildModel`; OM1 single entry / OM2 multiple entries), written into the archive uniformly by the packaging stage; OM2 generation-side interface reserved; `ModelArtifactBuilder` is externally available and owns no GE session
4. **Heterogeneous code generation**: the Emitter framework generates runner.cpp in topological order (CPU-segment ATen calls, device-segment model execution calls, cross-segment D2H/H2D transfers, stream synchronization after each device segment)
5. **Compile and package**: runner.cpp → runner.so; packaged together with the OM artifacts and the updated manifest as deployable.epair (inherits the structural entries of the input annotated.epair; weight/constant entries are no longer stored twice — they are already baked into the OM or emitted as external-weight entries, except under ge_jit)
6. **Load and execution**: independent `td::aot::LoadEpair/Run/Unload` runtime; runner.so executes through a stable C ABI (`TdAotModel*`); three execution backends: OM1/OM2/ge_jit
7. **Coexistence and compatibility**: existing `EpairModelLoader` JIT path, annotated.epair format, and Python toolchain behavior remain completely unchanged
8. **Compile options and session control**: `global_options_json` (process-level, Initialize only) and `build_options_json` (per-model, BuildModel only) are separated; `external_weight_dir` enables GE compile-time weight externalization; `reuse_existing_session` allows embedding into a process that already has a GE session
9. **Python export and AOT entry points**: additive extension of `epair_save` with `output_format="origin"|"om"|"aot"` + `configs` (existing export function, unified export entry; `om` targets runtimes owned by callers such as executorch and produces only an OM artifact directory); `aot_compile` as a one-shot convenience wrapper (`ExportedProgram` / `EpairContents` / `.epair` → deployable.epair); `load_epair` → `EpairRunner` (`torch.Tensor` in and out, zero-copy npu inputs); `read_epair_manifest` for read-only metadata; the option object `AotCompileOptions` is the single source and maps one-to-one onto `TdCompileOptions`

## Design Constraints

- **Do not modify existing GE repository code**: only call existing GE/ACL APIs; detect OM2 capability via `dlopen + dlsym`, and explicitly error out when an older GE lacks it (following rule 2 of GE's "OM2 SO and Executor C ABI Compatibility Rules")
- **Do not modify existing TorchDelegate behavior**: zero changes to existing source files under `csrc/backend/` and to the public interface of `EpairModelLoader`; `GeGraphBuilder` keeps its existing methods (subgraph construction goes through the new class `SubgraphGraphBuilder`); four additive increments are allowed on the Python side — ① `epair/schema.py` adds optional fields to `EpairManifest` (`epair_kind`/`compile`, default empty) to accommodate the deployable manifest (the existing `reader.py` constructs `EpairManifest(**json.loads(...))`, and dataclass construction throws `TypeError` on unknown fields, so without this change `epair_load` cannot read a deployable), while the export flow `export_to_epair`/`epair_save` and reading of old annotated files are unchanged; ② new module `torch_delegate/aot.py` (AOT compile / load entry points, a purely new file that changes no existing function); ③ `epair/reader.py`: `epair_load` validates `epair_kind` / `compile.layout_version` / missing weights in ge_aot deployables before constructing `EpairManifest` (pure up-front checks, success path unchanged) and adds `read_epair_manifest` (read-only manifest); ④ `api.py` adds keyword-only default parameters `output_format` / `configs` to `epair_save` (additive extension, the `origin` path stays byte-identical)
- **ABI safety**: new external headers follow the project's existing ABI conventions (`const char*` paths, PIMPL, no `std::string`/`std::filesystem::path`/STL containers across boundaries); the runner.so-exported `TdAotModel*` C ABI follows GE OM2 ABI rules (`struct_size` tail extension, explicit `abi_pad_N`, no exceptions across boundaries, opaque handles)
- **Strict error principle**: the entire partitioning and compilation flow errors out and aborts on invalid input, never silently degrading (uses the existing `TD_ASSERT*`/`TDLOGE` system)
- **GE offline session discipline**: GE semantics are "`aclgrphBuildInitialize` takes effect on the first call only (when GELib is already initialized the passed options are ignored and success is returned), and `aclgrphBuildFinalize` is equivalent to `GELib::Finalize()` (tears down the process-level GELib, invalidating `GeSession` and external offline sessions in the same process)". Therefore init/finalize may appear exactly once as an RAII pair in the `CompileDeployable` orchestration layer only; `IModelArtifactBuilder::Build` and any sub-module must never call them; when `reuse_existing_session=1` the orchestration layer skips them as well (conflicts with global options are rejected per the strict-error principle)
- **Component size/parameter constraints**: single function ≤ 50 lines, ≤ 5 parameters (aggregate first if exceeded)
- **Test stub discipline**: all C++ UTs run on stubs (`ge_runner_v2` stub retained; a new `libge_compiler` stub and `libascendcl` stub extensions are added), following the "one `.cc` per `.so`" stub file-naming rule; ASAN is mandatory
- **Restrained format extension**: deployable.epair inherits the PT2 **structural** entries of annotated.epair (`models/**`, `extra/**`, PT2 metadata) and **does not inherit** `data/weights/**` or `data/constants/**` (weights are already baked into the OM or distributed as external-weight entries under `npu/`; keeping another copy would simply double the artifact size); it only adds top-level entries (`runner.so`, `npu/`) and manifest fields. The result is still a valid PT2 zip, but a ge_aot deployable can no longer be fully loaded by `torch.export.load` (weight data records are missing); metadata is read through `read_epair_manifest`

## Assumptions and Dependencies

- CANN ≥ 9.1.0 (`GeSession` v2, `aclgrphBuildModel`, `aclmdlExecuteAsyncV2` are all confirmed present in that version's headers)
- **OM2 generation side is an external dependency**: before the GE repository's OM2 codegen (Graph → model SO + companion manifest) is delivered, `model_format="om2"` reports `UNIMPLEMENTED` at the `CompileDeployable` entry with an explicit log; the consumer side (runner's internal `GertModel*` call sequence) is fully designed in this document and can be integrated as soon as GE delivers the interface
- Static-shape models: `ParsedModel` sym int values are all fixed at export time (`sym_int_values_`), and user inputs contain no runtime sym scalars
- CPU-segment execution depends on libtorch (`libtorch_cpu`) on the deployment side; **pure-NPU models (no CPU segment) generate a runner.so that does not link libtorch, so the deployment side needs only the ACL runtime + GE artifacts**
- The compilation machine has a system C++ compiler (default `g++`, override via `TD_RUNNER_CXX`), ABI-compatible with the deployment machine's ACL runtime (guaranteed within a CANN minor version)
- When GE is already initialized in the same process (`GeSession` JIT, TorchAir converter, an external offline compile session, etc.), the caller must set `reuse_existing_session=1` and accept that `global_options_json`/`external_weight_dir` do not take effect (GE first-init-wins semantics, decided by whoever initialized first); when only `ModelArtifactBuilder` is used, the session is owned entirely by the caller

---

# Requirements Analysis & Design for Partitioning and deployable Compile/Execute

## Overall Introduction

Core idea: turn the Python side's "annotate only, do not decide" `ascend_ir` annotations into a **persistable heterogeneous execution deliverable** on the C++ compilation side. The compilation side adds a pipeline parallel to the existing whole-graph JIT path:

```text
annotated.epair
  │ EpairPartitioner::Partition()                ← module 2 (partition)
  ▼
PartitionedGraph (ExecutionUnit topological order)
  │ RunnerCodegen (dispatches an Emitter per unit)  ← modules 3 + 4
  │   ├─ NpuSubgraph → SubgraphGraphBuilder → ge::Graph
  │   │                → IModelArtifactBuilder (ge_aot: in-memory entries, OM1 single entry / OM2 multiple entries; ge_jit: no artifact; owns no GE session)
  │   │                → generates model load/execute calls
  │   ├─ CpuSegment  → CpuSegmentEmitter generates at::_ops calls
  │   ├─ boundary tensors → BoundaryTransferPlanner generates D2H/H2D/direct-transfer code
  │   └─ after each device segment → SyncEmitter generates aclrtSynchronizeStream
  ▼
runner.cpp ──RunnerCompiler──► runner.so
  │ EpairArchiveWriter (inherit structural entries of the input epair (no weights) + npu/** entries (.om / external weights / OM2 files) + runner.so + manifest update)  ← packaging
  ▼
deployable.epair ──td::aot::LoadEpair──► RunnerHandle ──Run──► outputs
```

> Session vs. archive boundary: `aclgrphBuildInitialize/Finalize` is held by the orchestration layer through the `GeOfflineSession` RAII object, wrapping the whole unit loop (paired on both success and failure paths; a no-op when `reuse_existing_session=1`); `IModelArtifactBuilder::Build` only calls `aclgrphBuildModel` and returns in-memory entries, and archive writes are done uniformly in the packaging stage.

Key decisions (relationship with the existing path):

| Decision point | Conclusion | Rationale |
|----------------|------------|-----------|
| Ownership of fallback nodes (`source==""`) under ge_aot | **CPU segment** | FallbackCodegen produces `EagerExecuteOp`, a host-callback custom op supported only by the GeSession online execution path; offline OM execution through the ACL ModelManager does not support host ops. The CPU segment executes through ATen dispatch with equivalent semantics (the functionalized graph guarantees no side-effect conflicts) |
| Ownership of fallback nodes under ge_jit | **NPU subgraph** | Consistent with the existing whole-graph path; `FallbackNodePlanner` is reused directly |
| Is ge_aot the default | Yes; `model_format` defaults to `"om"` | Aligns with architecture.md section 5.4 "currently defaults to ge_aot" |
| Does deployable inherit annotated entries | **Inherits structural entries only** (`models/**`, `extra/**`, PT2 metadata); does not inherit `data/weights/**` or `data/constants/**`; ge_jit is the exception (full inheritance) | Weights are already baked into the OM as Const by `SubgraphGraphBuilder`, or distributed as `kExternalWeight` entries under `npu/`; keeping another `data/weights` copy in the archive is pure duplication and directly doubles artifact size for LLM scenarios. Cost: a ge_aot deployable can no longer be executed by `EpairModelLoader` whole-graph JIT, and scenario-E recompilation must be paired with the original annotated.epair; the ge_jit runner Init rebuilds the graph from the archive and therefore must keep the weights |
| runner.so ABI shape | One runner.so per model, exporting three C symbols `TdAotModelCreate/Run/Destroy` | Layering of model-private logic and generic runtime (archive extraction, dlopen, lifecycle): generic logic is implemented once (`td::aot`) and shipped with `libtorch_delegate_backend.so` |
| Does `IModelArtifactBuilder::Build` own a GE session | **No** — only `aclgrphBuildModel`; init/finalize are lifted to one pair in the orchestration layer | `aclgrphBuildFinalize` is equivalent to `GELib::Finalize()` and tears down `GeSession` / external offline sessions in the same process; placing init/finalize inside the builder (per subgraph or per process) makes the builder unusable by callers that already hold a session |
| Artifact shape | entries array (`TdArtifactEntry`) | OM2 is a multi-file directory (`model.so`/`model_manifest.json`/`.bin`); OM1 is merely the `entry_count==1` special case; once a single buffer is frozen into the ABI, landing OM2 becomes a breaking change |
| Compile options | split into `global_options` and `build_options` | One map fed to both Initialize and BuildModel has unclear semantics; the `struct_size` mechanism allows appending fields but not changing the semantics of existing fields, so v1 settles it to avoid two permanently similar maps |
| Does `output_format="om"` reuse `CompileDeployable` | **No** — it goes only as far as `ModelArtifactBuilder::Build` | The caller owns the runtime and wants neither runner.so nor deployable.epair; lowering, options, session and external-weight collection are reused, and the only difference is that nothing is packaged |

**Mapping to architecture.md target interfaces** (this document's landing names ↔ architecture.md section 8 planned names):

| architecture.md planned interface | This design's landed interface | Difference |
|-----------------------------------|-------------------------------|------------|
| `EpairPartitioner::partition` | `EpairPartitioner::Partition(archive, policy, out)` | UpperCamelCase naming (AGENTS.md C++ convention); archive is owned by the caller; policy is parameterized |
| `HeteroCodegen::emit / compile_and_package` | `HeteroCodegen::Emit / CompileAndPackage` | Same semantics; wrapped by `EpairCompiler::CompileDeployable` as a one-stop entry |
| `load_runner(epair_path) → RunnerFn` | `td::aot::LoadEpair(path, &runner)` + `td::aot::Run` | The `RunnerFn(std::function<at::Tensor>)` form depends on libtorch; the formal ABI uses gert::Tensor + stream (zero torch dependency on the deployment side). A libtorch convenience wrapper can be layered later |
| `EmitterFactory` (`ge_aot`/`ge_jit`) | `EmitterFactory::CreateDevice` dispatches `GeAotOm1Emitter/GeAotOm2Emitter/GeJitEmitter` by `backend+model_format` | OM2 is explicitly modeled as an artifact-format variant of ge_aot |

**Coverage cross-reference against unimplemented items of the 0630 overall design ([overall_design_20260630.md](overall_design_20260630.md))**:

| 0630 unimplemented item (source) | Covered by this design | Status |
|----------------------------------|------------------------|--------|
| Graph partitioning ("scope - not included") | Functional Requirement 1 | ✅ Covered |
| CPU Fallback / CPU segment generation ("scope - not included", scenario 3) | Functional Requirement 1 role classification + Functional Requirement 4 `CpuSegmentEmitter` | ✅ Covered |
| Heterogeneous scheduling code generation (HeteroCodegen + runner.so packaging) | Functional Requirements 4/5 | ✅ Covered |
| Offline deployable deployable.epair | Functional Requirement 5 (packaging) + Functional Requirement 6 (load/execute) | ✅ Covered |
| Offline scenario atc/aclgrphBuildModel (cross-feature analysis "not supported") | Functional Requirement 3 (OM1 fully implemented; OM2 generation side depends on GE delivery) | ✅ Covered |
| Error-code feature (acceptance criterion 7 "not supported yet") | Not covered; explicitly moved out of this iteration (see "Scope - out of scope") | ❌ Follow-up |
| DataDump / Profiling watch (acceptance criterion 5) | Not covered; mount points reserved (see "Scope - out of scope") | ❌ Follow-up |
| Dynamic Shape (cross-feature analysis JIT side "applicable") | JIT path left untouched; AOT path explicitly excluded | ⚠️ Boundary clarified |

## Functional Requirements

### Functional Requirement 1: Partitioning (EpairPartitioner)

1. Introduction

   Read annotated.epair, parse the EP JSON into `ParsedModel` (reusing the existing parser), classify each compute node's role, merge into execution segments by compiler-backend policy, and produce a `PartitionedGraph` with topological order, boundary inputs/outputs, and validation results. Partitioning **does not load weight values and does not call GE APIs**, so it can run independently in environments without an NPU (e.g., CI format validation).

2. Input

   - annotated.epair archive (`EpairArchive`, must contain `models/model.json`)
   - `PartitionPolicy` (derived from `CompileOptions.backend`; see "Processing")

3. Processing

   **Step 1 Node role classification** (`NodeTargetClassifier`, rule table):

   | EP JSON node feature | NodeRole | Description |
   |----------------------|----------|-------------|
   | `ascend_ir.source == "converter"` and `ops` non-empty and every op contains `name`/`type` | `kNpuConverter` | Converter-converted node |
   | `ascend_ir.source == ""` (`ops` is an attr stub) | `kNpuFallback` | FallbackCodegen target node |
   | No `ascend_ir` field | `kCpu` | Scenario-3 CPU op |
   | `placeholder` / `output` op | `kPlaceholder` / `kOutput` | Enters no ExecutionUnit; extracted as graph input/output names |

   Strict validation (Error-level `ValidationIssue`, reusing the old fixtures-spec error-code names): `ascend_ir.source == "converter"` with a non-empty `ops` that carries no op with `name`/`type` → `MISSING_OP_TYPE` (an empty `ops` is the legal TorchAir symsize NoOp node: it is classified as NPU and goes through the `PlanNoOp` alias passthrough without an error); `ascend_ir.source` that is neither `converter` nor empty → `MISSING_OP_TYPE`; a CPU segment consuming `Parameter` / `Buffer` / `TensorConstant` / `ConstantInput` → `CPU_SEGMENT_WEIGHT_INPUT` (ge_aot deployables carry no weights); a boundary input of an NPU subgraph that is not a tensor with metadata (e.g. an internal `SymInt` crossing segments) → `UNSUPPORTED_BOUNDARY_VALUE`; no compute node in the graph → `EMPTY_GRAPH` (warning); JSON deserialization failure → `INVALID_MODEL_JSON`; missing `models/model.json` → `MISSING_MODEL_JSON`.

   **Step 2 Role merging** (`PartitionPolicy`):

   | backend | kNpuConverter | kNpuFallback | kCpu |
   |---------|---------------|--------------|------|
   | `ge_aot` (default) | NPU segment | **CPU segment** (host-callback op cannot enter offline OM) | CPU segment |
   | `ge_jit` | NPU segment | NPU segment (reuse existing FallbackCodegen) | CPU segment |

   **Step 3 Contiguous-segment merging**: scan in `ParsedModel::Nodes()` original order; after role merging, merge consecutive nodes of the same NPU class into one `NpuSubgraph`, and consecutive nodes of the same CPU class into one `CpuSegment`. No cross-segment merging (merging non-contiguous NPU segments is explicitly not implemented).

   **Step 4 Boundary analysis** (producer-map algorithm):

   1. Build a global producer map: `tensor_name → (unit_index, node_name)`, from each node's `outputs[].tensor_name`
   2. For each unit, walk its nodes' `fx_input_tensor_names` (tensor-class inputs): producer belongs to another unit → add to this unit's `inputs`; producer belongs to this unit → intra-segment edge, not a boundary
   3. For each unit output: consumed by another unit **or** a member of `graph_output_names` → add to this unit's `outputs`
   4. Graph inputs (placeholder names) consumed by multiple units → add to each consuming unit's `inputs` (`shared_input` scenario)

   **Step 5 Assembly**: `graph_input_names` / `graph_output_names` are extracted from placeholder/output nodes (not relying on the EP JSON top-level `graph.inputs/outputs` fields, avoiding structure differences across versions); all units keep topological order according to `ParsedModel::Nodes()`.

   **Step 6 Validate output**: `ValidationResult` aggregates all issues; if any Error exists, `Partition()` throws `PartitionError` (carrying `ValidationResult`) and returns no partial result.

4. Output

   - `PartitionedGraph`: `ExecutionUnit` topological sequence + boundary information + graph input/output names + `archive_path`
   - Throws `PartitionError` if any Error exists

### Functional Requirement 2: NPU Subgraph Construction (SubgraphGraphBuilder)

1. Introduction

   Build an independent `ge::Graph` for each `NpuSubgraph`: create Data nodes for subgraph boundary inputs, create Const nodes (reusing `GeWeightLoader`) for weights/constants consumed inside the subgraph, plan nodes using the existing `ConverterNodePlanner` / `FallbackNodePlanner`, and finally run the same `NormalizeGraph` as the full graph (desc defaults and ascend_ir layout info). The SymPack merge optimization has been retired, so the subgraph path has no Optimize stage. **Do not modify the existing `GeGraphBuilder` class**; add a parallel class.

2. Input

   - `EpairArchive &archive` (weight data source)
   - `ParsedModel &model` (already parsed)
   - `const ExecutionUnit &unit` (NpuSubgraph: node index set + boundary inputs/outputs)

3. Processing

   Reuse the six-phase skeleton of `GeGraphBuilder::Build()`; differences:

   | Phase | Whole-graph path (existing) | Subgraph path (this design) |
   |-------|-----------------------------|-----------------------------|
   | PreparePlaceholders | All graph inputs | Only two kinds: ① subgraph boundary inputs (tensors in `unit.inputs` whose producer is a graph input or an external unit) → Data nodes, with shape/dtype from `ParsedModel::FindTensorMeta`; ② Parameter/Buffer/TensorConstant placeholders consumed inside the subgraph → `GeWeightLoader` reads weights and builds Const |
   | PlanNodes | All nodes | Only nodes in `unit.node_indices` |
   | FinalizeGraph | All graph outputs | Only the producer outputs corresponding to `unit.outputs` → `SetOutputs`, in `unit.outputs` order |
   | NormalizeGraph | desc defaults + ascend_ir layout info | Also called (same skeleton as the full graph; the SymPack merge optimization has been retired, so there is no `GeGraphOptimizer` stage) |

   Weight placeholder deduplication: when multiple subgraphs consume the same weight, each builds an independent Const (weights are embedded into each subgraph OM; size optimization is followed up as FileConstant work).

4. Output

   - `std::shared_ptr<ge::Graph>` (subgraph GE graph)

### Functional Requirement 3: AOT Offline Compilation and OM/OM2 Artifacts (IModelArtifactBuilder)

1. Introduction

   Compiles a `ge::Graph` into a persistable artifact and returns it as **in-memory entries** (it does not write the archive directly; archive writing is done uniformly by the packaging stage of Functional Requirement 5). The `IModelArtifactBuilder` interface is abstracted with an OM1 implementation (standard offline model byte stream, single entry) and a hook for an OM2 implementation (model SO, multiple entries); both formats share the same artifact shape. **`Build` owns no GE session**: it only calls `aclgrphBuildModel`, never `aclgrphBuildInitialize/Finalize`.

2. Input

   - `ge::Graph &graph` (from Functional Requirement 2)
   - `const CompileOptions &opts` (only the per-model part is consumed: `soc_version`, `precision_mode`, `build_options`)
   - Subgraph name (e.g. `subgraph_0`)
   - **Does not include** `EpairArchiveWriter` (the output target is memory; archiving is decided by the caller); **does not include** a GE session (held by the orchestration layer or the caller, see "Processing")

3. Processing

   **Session discipline (orchestration layer; `HeteroCodegen` holds the `GeOfflineSession` RAII object)**:

   ```text
   reuse_existing_session == 0 (default): Acquire → ge::aclgrphBuildInitialize(global_options)
       global_options come from global_options_json + external_weight_dir (→ ge.externalWeightDir)
   reuse_existing_session == 1: Acquire / Release are both no-ops (the caller guarantees GE is initialized)
   End of the whole unit loop (including failure paths): Release → ge::aclgrphBuildFinalize()
   ```

   Rationale from GE semantics: `aclgrphBuildInitialize` skips initialization when GELib is already initialized — the passed options are ignored but success is returned (first init wins); `aclgrphBuildFinalize` is equivalent to `GELib::Finalize()` and tears down the process-level GELib. Therefore init/finalize must not sink into `Build`, and when `reuse_existing_session=1` appears together with `global_options_json`/`external_weight_dir` the call returns `INVALID_PARAM` per the strict-error principle (those options can never take effect).

   **OM1 implementation (`Om1ArtifactBuilder`, v1 default)**:

   ```text
   For each subgraph (no init/finalize inside Build):
     build_options = { ge.exec.precision_mode }   // SoC 版本不是 per-model 选项，经 Initialize 的 ge.socVersion 生效 ∪ opts.build_options
       // opts.build_options comes from build_options_json: input_shape / ge.externalWeight / ge.exec.precision_mode_v2 …
     ge::ModelBufferData buffer;
     ge::aclgrphBuildModel(graph, build_options, buffer);
     Copy once: out.push_back({ "npu/subgraph_N.om", kOm, 0644, buffer.data, buffer.length });
       // ModelBufferData::data is a shared_ptr; after the copy the builder owns it and the caller need not care about GE lifetimes
   ```

   **External weight collection (`ExternalWeightCollector`, only when `external_weight_dir` is non-empty; the orchestration layer and the `output_format="om"` bridge share the same implementation)**: after each `Build` returns, scan `external_weight_dir` and append every new file as a `{ "npu/subgraph_N/<file>", kExternalWeight, 0644, bytes }` entry; skip GE's host-side bookkeeping file `meta.json` (not a weight payload); clear the directory after scanning so that a failed build cannot pollute the next subgraph.

   If any subgraph fails to compile → `CompileDeployable` fails as a whole, runs `Finalize` through RAII (a no-op in reuse mode) and deletes the half-written output file (no damaged deployable is left behind).

   **OM2 implementation (`Om2ArtifactBuilder`, depends on GE-side capability delivery)**:

   - Artifact shape (multiple entries): `npu/subgraph_N/model.so` (`kModelSo`, `file_mode=0755`, exporting the C symbols `GertModelLoad/GertModelRunAsync/GertModelRun/GertModelUnload`) + `npu/subgraph_N/model_manifest.json` (`kManifest`, the GE generation-side companion manifest: bin file list, constant layout, ABI version, etc.) + N `npu/subgraph_N/*.bin` files (`kBin`); the entry count is decided by the GE generation side and the interface does not change
   - The generation side calls GE OM2 codegen (an external dependency whose interface shape follows the GE delivery); until it is delivered, `CompileDeployable` returns `UNIMPLEMENTED` for `model_format=="om2"`; the capability query `td::IsOm2ArtifactSupported()` is provided externally, using the same criterion as the internal `dlsym` probe so that callers can decide before compilation starts instead of failing at the artifact stage
   - **The consumer side (runner execution sequence) is fully designed in this document**; see the OM2 execution code generation in Functional Requirement 4

4. Output

   - `ArtifactEntries` (in-memory entry array): OM1 is `entry_count==1, kind==kOm`; OM2 is multiple entries; when external weights are enabled, `kExternalWeight` entries are appended. Entries stay valid until the next `Build` or the builder's destructor
   - The packaging stage calls `WriteRecord` entry by entry according to `logical_name`: `npu/subgraph_N.om` (OM1) or `npu/subgraph_N/**` (OM2 / external weights)
   - Subgraph artifact list (name/path/format), written into the deployable manifest's `compile.subgraphs`

### Functional Requirement 4: Emitter Framework and Heterogeneous Code Generation

1. Introduction

   `RunnerCodegen` walks `PartitionedGraph`, creates an Emitter per ExecutionUnit through `EmitterFactory`, and `emit()`s runner.cpp fragments in topological order; `BoundaryTransferPlanner` handles type conversion and movement code for cross-segment tensors; `SyncEmitter` inserts stream synchronization after each device segment.

2. Input

   - `PartitionedGraph`, `CompileOptions`, `EpairArchiveWriter &out_archive` (held by `HeteroCodegen`, which writes compiled artifacts uniformly; Emitters themselves do not write the archive)

3. Processing

   **3a. Emitter interface and factory**:

   ```cpp
   // csrc/codegen/emitter.h
    struct CompileOptions {
      std::string backend = "ge_aot";        // "ge_aot" | "ge_jit"
      std::string model_format = "om";       // "om" | "om2" (ge_aot only)
      std::string soc_version;               // default: probe ASCEND_HOME_PATH / current device
      std::string precision_mode = "allow_fp32_to_fp16";
      std::map<std::string, std::string> global_options;  // fed only to aclgrphBuildInitialize (process-level, first init wins)
      std::map<std::string, std::string> build_options;   // fed only to aclgrphBuildModel (per-model)
      std::string external_weight_dir;       // non-empty → global_options["ge.externalWeightDir"] and enables external weight collection
      bool reuse_existing_session = false;   // true → do not call aclgrphBuildInitialize/Finalize
      bool keep_intermediates = false;       // keep runner.cpp and other intermediates (debugging)
    };

   class CodeWriter { /* indent()/dedent()/writeln()/write()/str() */ };

   // tensor name -> variable binding in generated code
   struct RunnerVar { std::string var; enum class Space { kDevice, kHost } space; };
   using TensorVarMap = std::map<std::string, RunnerVar>;

   class IUnitEmitter {
    public:
     virtual ~IUnitEmitter() = default;
     virtual void Emit(CodeWriter &w, TensorVarMap &vars, const EmitContext &ctx) = 0;
   };
   // EmitContext aggregates: CompileOptions, ArchiveCodegenContext, ParsedModel, unit reference

   class EmitterFactory {
    public:
     static std::unique_ptr<IUnitEmitter> CreateCpu(const CpuSegment &seg, const ParsedModel &model);
     static std::unique_ptr<IUnitEmitter> CreateDevice(const NpuSubgraph &sg, const CompileOptions &opts);
     // CreateDevice: backend=="ge_aot" && model_format=="om"  → GeAotOm1Emitter
     //              backend=="ge_aot" && model_format=="om2"  → GeAotOm2Emitter
     //              backend=="ge_jit"                         → GeJitEmitter
   };
   ```

   **3b. CpuSegmentEmitter** (CPU-segment code generation, aligned with the AOTI `CppWrapperCpu` pattern):

   Generate code per node by target; variable type is `at::Tensor` (Space::kHost):

   | target form | Generated code |
   |-------------|----------------|
   | `aten::<op>.<overload>` (overload is `default`) | `auto v_N = at::_ops::<op>::call(args...);` |
   | `aten::<op>.<overload>` (non-default) | `auto v_N = at::_ops::<op>_<overload>::call(args...);` |
   | `torch.ops.higher_order.auto_functionalized_v2` | Expand to `at::_ops::<wrapped>::call(args...)` using `effective_schema_target`; base arguments carrying a write alias in the schema are `.clone()`d first and the original variables are never written back (keeps the pure semantics of auto_functionalized_v2 so tensors consumed by other units are not mutated) |
   | Unresolvable target | Error: `UNSUPPORTED_CPU_TARGET` (strict error) |

   - Tensor-class actual argument → take the variable from `TensorVarMap`; scalar actual argument (`as_int`/`as_float`/`as_bool`/`as_string` and their list forms) → generate a C++ literal according to the schema parameter type (`int64_t(...)`, floating literal, `at::Scalar(...)`, `std::string(...)`, braced list); tensor-list actual argument → `std::vector<at::Tensor>{...}`
   - Arguments are aligned by schema parameter name; parameters omitted from EP JSON because of defaults are materialized from the `c10::FunctionSchema` default (`at::_ops::call` needs the full argument list), and default types that cannot be materialized fail with `UNIMPLEMENTED`
   - Multi-output ops bind each FX output via `std::get<i>` / list indexing; only the `aten::` namespace is supported (other namespaces have no `at::_ops` symbols)
   - Output variable naming rule for nodes in a segment: `v_<sanitized fx_tensor_name>` (`-`/`.` replaced by `_`), keeping keys consistent with `TensorVarMap`

   **3c. GeAotOm1Emitter** (OM1 device segment):

   ```text
    Emit() internally:
      1. Generate the execution code (see the generated example below); the artifact entry name is fixed as npu/subgraph_N.om
    (Graph construction and Om1ArtifactBuilder::Build happen inside the HeteroCodegen unit loop;
      Build only returns in-memory entries, and archive writing is done uniformly by HeteroCodegen)  ← Functional Requirements 2/3
   ```

   Generated runner code pattern (OM1, Init load + Run execute separated):

   ```cpp
   // ---- Init section (inside TdAotModelCreate) ----
   uint32_t mid_0 = 0;
   TD_ACL_CHECK(aclmdlLoadFromFile(art + "/npu/subgraph_0.om", &mid_0));
   desc_0 = aclmdlCreateDesc();
   TD_ACL_CHECK(aclmdlGetDesc(desc_0, mid_0));
   // ---- Run section (inside TdAotModelRun; input v_x0 is gert::Tensor*) ----
   // Input dataset: reuse the caller's input device address, zero copy
   aclmdlDataset *in_0 = aclmdlCreateDataset();
   aclDataBuffer *b_0_0 = aclCreateDataBuffer(v_x0.GetAddr(), v_x0.GetSize());
   TD_ACL_CHECK(aclmdlAddDatasetBuffer(in_0, b_0_0));
   // Output dataset: allocate from DeviceBufferPool by the size queried from aclmdlDesc
   aclmdlDataset *out_0 = aclmdlCreateDataset();
   void *o_0_0 = pool.Malloc(aclmdlGetOutputSizeByIndex(desc_0, 0));
   TD_ACL_CHECK(aclmdlAddDatasetBuffer(out_0, aclCreateDataBuffer(o_0_0, aclmdlGetOutputSizeByIndex(desc_0, 0))));
   TD_ACL_CHECK(aclmdlExecuteAsync(mid_0, in_0, out_0, stream));
   // dataset/buffer release (aclDestroyDataBuffer/aclmdlDestroyDataset)
   // Output wrapping: gert::Tensor(kOnDeviceHbm, o_0_0, shape/dtype from aclmdlDesc)
   ```

   Runtime sym-scalar inputs are rejected at the `CompileDeployable` entry (UNIMPLEMENTED), so a subgraph never contains host scalar packing and the runner does not need scalar aggregation code.

   **3d. GeAotOm2Emitter** (OM2 device segment):

   ```text
   Inside Emit():
     1. SubgraphGraphBuilder builds the graph
     2. Om2ArtifactBuilder generates npu/subgraph_N/model.so + model_manifest.json (when GE capability is ready)
     3. Generate execution code (dlopen + GertModel* C ABI, complete consumer-side design):
   ```

   ```cpp
   // ---- Init section ----
   void *so_0 = dlopen((art + "/npu/subgraph_0/model.so").c_str(), RTLD_NOW | RTLD_LOCAL);
   TD_ASSERT(so_0 != nullptr, "dlopen om2 model so failed: %s", dlerror());
   auto *load_0 = (GertModelLoadFn)dlsym(so_0, "GertModelLoad");
   auto *run_0  = (GertModelRunAsyncFn)dlsym(so_0, "GertModelRunAsync");
   auto *unload_0 = (GertModelUnloadFn)dlsym(so_0, "GertModelUnload");
   TD_ASSERT(load_0 && run_0 && unload_0, "om2 model so missing GertModel* symbols");
   // Fill GertModelLoadConfig per model_manifest.json (bin_files/constants/…; fields align with GE-delivered manifest format)
   GertModelLoadConfig cfg_0{}; cfg_0.struct_size = sizeof(cfg_0); /* …bin data from the manifest… */
   GertModelLoadOutput lo_0{sizeof(lo_0)};
   TD_CHECK(load_0(&cfg_0, &h_0, &lo_0) == 0, "GertModelLoad failed");
   // ---- Run section ----
   GertModelRunConfig rc_0{}; rc_0.struct_size = sizeof(rc_0);
   rc_0.input_count = n; rc_0.input_data = /* gert::Tensor* array */;
   rc_0.output_count = m; rc_0.output_data = pool.NewOutputTensors(/* per manifest desc */);
   TD_CHECK(run_0(h_0, (aclrtStream)stream, &rc_0, nullptr) == 0, "GertModelRunAsync failed");
   // ---- Destroy section ----
   GertModelUnloadConfig uc_0{sizeof(uc_0)};
   (void)unload_0(h_0, &uc_0, nullptr); (void)dlclose(so_0);
   ```

   Follows GE's "OM2 SO and Executor C ABI Compatibility Rules": all cross-boundary structs explicitly initialize `struct_size`; no exceptions cross the boundary; `GertModelHandle` is an opaque handle.

   **3e. GeJitEmitter** (ge_jit device segment; no persistent artifact):

   ```text
   Inside Emit() there is no compilation; generated code:
     Init section: SubgraphGraphBuilder (links torch_delegate_backend; reads inherited
                   models/model.json + data/weights from the art directory to rebuild the subgraph)
                   → session_->AddGraph/CompileGraph
     Run section: session_->RunGraphWithStreamAsync(graph_id, stream, inputs, outputs)
     Destroy section: GeSession destructor
   Deployment-side dependencies: libge_runner_v2.so + libtorch_delegate_backend.so + libtorch
   ```

   **3f. SyncEmitter**: after each device segment finishes Emit, output one line `TD_ACL_CHECK(aclrtSynchronizeStream((aclrtStream)stream));` to the writer. Statically inserted, not modeled in PartitionedGraph (aligned with step (5) of architecture.md's data flow). Correctness argument for cross-segment dependencies: before a CPU segment consumes a device segment's output, D2H must complete, and D2H uses synchronous copy (see 3g); the preceding `aclrtSynchronizeStream` guarantees the device segment has finished writing outputs.

   **3g. BoundaryTransferPlanner** (cross-segment tensor transfer):

   For each boundary tensor, generate transfer code by (producer space → consumer space):

   | Producer → Consumer | Generated code | Description |
   |---------------------|----------------|-------------|
   | Device → Device (different subgraphs) | `gert::Tensor v_b = v_a;` (shallow handle copy) | Same-stream ordering guarantees dependency |
   | Device → Host | `at::Tensor v_b = pool.D2H(v_a);` (`aclrtMemcpy` synchronous + `at::from_blob` holding the host buffer) | pool manages host lifetime |
   | Host → Device | `gert::Tensor v_b = pool.H2D(v_a);` (`aclrtMalloc` + `aclrtMemcpy`) | pool manages device memory |
   | Host → Host | `at::Tensor v_b = v_a;` | — |

   - Graph inputs (device-side `gert::Tensor` passed by the caller) → injected directly into `TensorVarMap` as Space::kDevice variables
   - Graph outputs: when the produced variable is Host, generate `pool.H2D(...)` back to device; the `gert::Tensor` output's underlying memory is owned by the runner's `DeviceBufferPool`, and `TdAotModelDestroy` uniformly `aclrtFree`s it (lifetime semantics written into the `td_runner_api.h` comments)
   - `DeviceBufferPool` is generated as a fixed helper function (`RunnerCodegen` injects it at the top of runner.cpp; no template-library dependency)

   **3h. RunnerCodegen assembles runner.cpp**:

   ```text
   runner.cpp structure (AUTO-GENERATED by TorchDelegate HeteroCodegen):
   ├── Fixed header: td_runner_api.h, acl/acl_rt.h, exe_graph/runtime/tensor.h, dlfcn.h
   │          (append only when a CPU segment exists: ATen/ATenOps headers)
   │          (append only for ge_jit: ge/ge_api_v2.h + torch_delegate subgraph-build declarations)
   ├── DeviceBufferPool / TD_ACL_CHECK / error-string helpers (fixed code block)
   ├── Per NpuSubgraph: model-handle globals (mid_N / so_N+h_N / session+graph_id_N)
   └── extern "C" { TdAotModelCreate / TdAotModelRun / TdAotModelDestroy }
        Create: load each subgraph (per 3c/3d/3e Init sections) → fill TdAotModelInfo
        Run: map model inputs → execute per unit in topological order (including boundary transfers) → collect graph outputs
        Destroy: release in reverse order (model Unload → pool.Free)
   ```

4. Output

   - runner.cpp text (written to `CodegenOptions.output_dir`; `keep_intermediates` controls retention)
   - Newly added `npu/*` compilation artifact entries in out_archive

### Functional Requirement 5: Runner Compilation and deployable.epair Packaging (HeteroCodegen + EpairArchiveWriter)

1. Introduction

   `RunnerCompiler` invokes the system compiler to turn runner.cpp into runner.so; `EpairArchiveWriter` packages deployable.epair by "inheriting the structural entries of the input annotated.epair (plus the weight entries when `backend=="ge_jit"`) + appending new entries", and updates the manifest.

2. Input

   - runner.cpp text, `CompileOptions`, input annotated.epair path, output path

3. Processing

   **3a. RunnerCompiler**:

   ```text
   CXX = getenv("TD_RUNNER_CXX", "g++")
   Base flags: -std=c++17 -O2 -fPIC -shared -Wall -Wextra
               -I<ASCEND_HOME_PATH>/include -I<td_runner_api.h distribution dir>
   On-demand flags:
     contains CPU segment → -I<Torch include> -L<Torch lib> -ltorch -ltorch_cpu -lc10
                            + -D_GLIBCXX_USE_CXX11_ABI=<consistent with deployment-side libtorch, probed from build env>
     ge_jit              → -L<deployment dir> -ltorch_delegate_backend -lge_runner_v2
   Artifact validation: non-zero compile exit code → Error (pass through compiler stderr); missing/empty artifact → Error
   ```

   **The CXX11 ABI must have a single source**: the value of `-D_GLIBCXX_USE_CXX11_ABI` must not be hard-coded independently in `runner_compiler.cc`; it must share the source used when `torch_delegate_backend` itself is compiled (injected into `CompileOptions` through a compile definition and then passed to g++) and must follow `constraints/cxx11_abi_compatibility.md`. If the two hard-coded copies drift apart, a runner.so containing CPU segments only shows the problem as undefined symbols at `dlopen` time on the deployment machine, and the error message does not point at the root cause.

   > **Existing code reuse**: compiler invocation capability **already exists** in `csrc/fallback_codegen/fallback_codegen.cc` (`BuildGccCommandFromPaths`:1482-1530 assembles the g++ command line, `CompileWithGcc`:1548-1563 popen execution + stderr capture, `LogLongError`:1532-1546 chunked passthrough of oversized errors). RunnerCompiler should **refactor and extract** this logic into a common component (`csrc/common/` or `csrc/codegen/`), incrementally adding: `TD_RUNNER_CXX` environment override (the existing version hardcodes `g++`), `-Wall -Wextra` strict warnings, and on-demand flag assembly; after the refactor, `fallback_codegen` calls the common component, with `test_fallback_codegen` fully regressed. The corresponding temp-directory management and dlopen wrappers are likewise extracted from existing code; see "Modifications to Submodules".

   **3b. EpairArchiveWriter** (new `csrc/common/epair_archive_writer.h/.cc`, wrapping `caffe2::serialize::PyTorchStreamWriter`, same underlying format as the Python-side `PT2ArchiveWriter`):

   ```text
   Open(output_path)
    CopyFrom(EpairArchiveReader &in): ListRecords() one by one → skip per the filter rules → ReadRecord() → WriteRecord()
      Always skipped: the old manifest (rewritten by WriteManifest) and the PT2 metadata managed by the writer itself
      Additionally skipped under ge_aot: data/weights/** and data/constants/** (weights already live in the .om / external-weight entries; do not store them twice)
   WriteRecord(name, data, size)
   WriteManifest(json)     // extra/epair_manifest.json
   Finish()                // write the zip end record (aligned with PyTorchStreamWriter finalization semantics)
   ```

   **3c. deployable.epair archive format** (inherits architecture.md section 4):

   ```text
   model_compiled.epair (ZIP, PT2 compatible)
    ├── (inherits the structural entries of the input annotated.epair)
   │   ├── models/model.json
    │   ├── extra/ep_json_with_ascend_ir.json
    │   └── data/weights/... data/constants/...   ← inherited only when backend=="ge_jit" (needed by runner Init to rebuild the graph)
    │                                                 not inherited under ge_aot: weights are already baked into the .om or exist as the kExternalWeight entries below
   ├── extra/epair_manifest.json          ← updated (see 3d)
    ├── runner.so                           ← RunnerCompiler output
    └── npu/
        ├── subgraph_0.om                   ← OM1 (kOm)
        ├── subgraph_0/<weight files generated by GE>   ← only when external_weight_dir is enabled (kExternalWeight, meta.json excluded)
        └── subgraph_1.om
        (OM2: npu/subgraph_N/model.so + model_manifest.json + *.bin, multiple entries)
   ```

   Weights are stored exactly once: under ge_aot the weights live inside the `.om` (baked in as Const) or in the external-weight entries under `npu/subgraph_N/`, and the archive no longer keeps `data/weights/**`. Two constraints follow: ① CPU-segment nodes must not consume weight placeholders from `data/weights/**` (the runner cannot obtain the weight bytes at run time); this is validated at partition time and a violation → `UNIMPLEMENTED`; ② a ge_aot deployable can no longer be executed by `EpairModelLoader` whole-graph JIT or fully loaded by `torch.export.load` (see the key-decision table row "Does deployable inherit annotated entries").

   **3d. manifest extension** (all new fields optional; old fields untouched; backward compatible):

   ```json
   {
     "version": 1, "backend_name": "ascend_ge", "cann_version": "9.1.0",
     "total_nodes": 8, "converted_nodes": 6,
     "epair_kind": "deployable",
     "compile": {
       "backend": "ge_aot", "model_format": "om",
       "soc_version": "Ascend910B2", "precision_mode": "allow_fp32_to_fp16",
       "cann_build_version": "9.1.0", "td_build_version": "<build.conf version>",
       "build_id": "<16 hex digits of the content hash of input epair + options>",
       "runner_entry": "runner.so", "runtime_api": "td.aot", "runtime_api_version": 1,
        "layout_version": 1,
        "has_cpu_segment": true,
        "external_weight": false,
        "inherits_weights": false,
        "subgraphs": [
          {"name": "subgraph_0", "artifact": "npu/subgraph_0.om", "format": "om", "unit_index": 0,
           "files": [{"name": "npu/subgraph_0.om", "kind": "om", "mode": "0644"}]}
       ]
     }
   }
   ```

   `EpairArchive::Kind()` decision rule (new method, existing behavior unchanged; the manifest is the **only** criterion): a manifest containing `"epair_kind": "deployable"` → `EpairKind::kDeployable` (the enum value is already reserved in `epair_archive.h`); `epair_kind` absent (including a missing manifest) → `kAnnotated`, identical to current behavior; an unknown `epair_kind` value, or a `runner.so` entry present while the manifest has no `epair_kind` field → `kInvalidKind` (strict error: hand-assembled / damaged archives are not silently classified as annotated).

   **3d'. Archive format evolution rules** (the counterpart of the runner C ABI rules; constrains every future change to deployable.epair):

   | Rule | Content |
   |---|---|
   | Version knob | `compile.layout_version` (int, v1 = 1) identifies the `npu/` layout and the field set of the `compile` section. Runtime side: `layout_version` lower than known → parse as the corresponding older layout; **higher than known → `LoadEpair` reports `INVALID_PARAM`** (forward incompatibility fails explicitly instead of guessing the layout); a missing field is treated as 1 |
   | Allowed | Adding **optional** manifest fields (with defaults) — **`layout_version` must be bumped at the same time**: C++ readers ignore unknown keys via `contains()`, but Python `epair_load` is a strict dataclass construction (and follows the project's strict-error principle), so an unknown key is always a `TypeError`; "old readers ignore it" does not hold, and only the version lets an old reader produce an explicit "please upgrade" error; adding **top-level** entries (e.g. a future `profiling/`); new values of `compile.subgraphs[].format` (a `format` the reader does not recognize → that subgraph errors out without affecting other subgraphs) |
   | Forbidden | Renaming / deleting / changing the semantics of existing entries (`models/**`, `extra/**`, `runner.so`, `npu/**`, and `data/**` under ge_jit); packaging `data/weights/**` back in under ge_aot (existing readers would wrongly conclude that whole-graph JIT is possible); changing the semantics of `epair_kind` values; stacking a use that conflicts with OM2 onto the `npu/subgraph_N/` directory semantics |
   | Layout source of truth | Which files live under `npu/`, their kinds and permissions are determined **only** by `compile.subgraphs[].files[]` (`name` / `kind` / `mode`); readers must not infer from directory names (OM1 + external weights and OM2 can both produce a `npu/subgraph_N/` directory) |
   | Compatibility commitment | Old annotated.epair on a new version: `kAnnotated`, all existing behavior unchanged; new deployable on an old version: a ge_aot deployable contains no weights, so the old `EpairModelLoader` / `torch.export.load` **fails explicitly** on the missing weight data records (whole-graph JIT compatibility is no longer promised; see the key decisions); a ge_jit deployable is fully inherited and the old `EpairModelLoader` can still run it with whole-graph JIT; old Python `epair_load` from **before** this design throws `TypeError` on unknown fields (cannot be fixed retroactively; acceptable); `reader.py` **from** this design validates `layout_version` before constructing and gives an explicit upgrade hint for higher versions instead of `TypeError` |

   **3e. `EpairCompiler` orchestration** (one-stop entry):

   ```cpp
   // csrc/inc/external/torch_delegate/epair_compiler.h (ABI-safe: POD options + PIMPL)
    struct TdCompileOptions {       // all const char* / integers, no STL across the boundary; nullptr fields take defaults
      uint64_t struct_size;         // sizeof(TdCompileOptions), forward compatible
      const char *backend;          // default "ge_aot"; optional "ge_jit"
      const char *model_format;     // default "om"; optional "om2" (ge_aot only)
      const char *soc_version;      // default: probe the current device / environment
      const char *precision_mode;   // default "allow_fp32_to_fp16"
      const char *global_options_json;  // JSON object, passed key by key to aclgrphBuildInitialize (process-level, takes effect on the first call only)
      const char *build_options_json;   // JSON object, passed key by key to aclgrphBuildModel (per-model: input_shape / ge.externalWeight / ge.exec.precision_mode_v2 …)
      const char *external_weight_dir;  // non-empty → adds ge.externalWeightDir to global_options and artifacts enter the archive as kExternalWeight entries; the caller provides a writable directory
      int32_t reuse_existing_session;   // 1 = do not call aclgrphBuildInitialize/Finalize (the caller guarantees GE is initialized); global_options_json / external_weight_dir must not be set in this case
      int32_t keep_intermediates;   // 1 = keep runner.cpp and other intermediates (debugging)
      int32_t reserved;             // reserved, set to 0
    };

    // OM2 capability query: same criterion as the dlsym probe at the CompileDeployable entry, so callers can decide before compilation starts
    bool IsOm2ArtifactSupported();

   class EpairCompiler {
    public:
     explicit EpairCompiler(const TdCompileOptions *options);  // nullptr → default options
     ~EpairCompiler();
     // input annotated.epair → output deployable.epair
      // Internally: Partition → GeOfflineSession::Acquire (skipped on reuse) → per-subgraph Build producing in-memory entries → RunnerCodegen → RunnerCompiler → Package → Release
     // failure: delete the half-finished output file, return non-SUCCESS and TDLOGE the full-chain error point
     Status CompileDeployable(const char *input_epair, const char *output_epair);
   };
   ```

    Entry pre-checks: the input archive must have `Kind()==kAnnotated` (a deployable input → `INVALID_PARAM`; scenario E is planned separately and needs the original annotated.epair to supply weights); `model_format=="om2"` with GE capability missing → `UNIMPLEMENTED`; the model contains runtime sym scalar inputs → `UNIMPLEMENTED` (dynamic-shape constraint; TDLOGW suggests the existing JIT path); `reuse_existing_session==1` together with a non-empty `global_options_json`/`external_weight_dir` → `INVALID_PARAM` (under GE's first-init-wins semantics these options can never take effect, and they are not silently ignored). The entry check **only rejects sym scalar inputs**; bounded dynamic tensor dimensions (sym appearing only inside shapes) are not rejected, and the caller passes `input_shape` via `build_options_json` (format `"l~u,l~u;..."`, in graph-signature order) — the same pass-through used by executorch_npu's existing `ge.offline_compile` pipeline.

4. Output

   - deployable.epair file (structure see 3c); no output residue on failure

### Functional Requirement 6: deployable.epair Loading and Execution (td::aot runtime)

1. Introduction

   Provide a deployment-side runtime independent of the compiler: load deployable.epair, extract necessary artifacts, dlopen runner.so, and drive execution through a stable C ABI. This runtime is compiled into `libtorch_delegate_backend.so` and is the single deployable execution implementation (a future `DelegateSession` AOT path reuses the same implementation rather than starting another).

2. Input

   - deployable.epair path (`td::aot::LoadEpair`)
   - Execution arguments: `aclrtStream` + device-side `gert::Tensor` input array

3. Processing

   **3a. runner.so exported C ABI** (`csrc/inc/external/torch_delegate/td_runner_api.h`, shipped with torch_delegate headers; each model's runner.so implements this contract):

   ```c
   #define TD_AOT_ABI_VERSION 1
   #ifdef __cplusplus
   extern "C" {
   #endif

   struct TdAotModelCreateConfig {
     uint64_t struct_size;        // caller fills sizeof(*config)
     const char *artifact_dir;    // extracted artifact directory (directory containing runner.so)
   };
   struct TdAotModelInfo {
     uint64_t struct_size;
     uint64_t input_count;
     uint64_t output_count;
     const char *backend;         // points to a static string inside runner.so; valid until dlclose
     const char *model_format;    // same as above
   };
   struct TdAotModelRunConfig {
     uint64_t struct_size;
     uint64_t input_count;
     gert::Tensor **inputs;       // device side, owned by caller
     uint64_t output_count;
     gert::Tensor **outputs;      // device side, underlying memory owned by runner DeviceBufferPool
     void *stream;                // aclrtStream
   };
   struct TdAotModelRunOutput { uint64_t struct_size; };

   int32_t TdAotModelCreate(const struct TdAotModelCreateConfig *config, void **model_handle,
                            struct TdAotModelInfo *info);
   int32_t TdAotModelRun(void *model_handle, const struct TdAotModelRunConfig *config,
                         struct TdAotModelRunOutput *output);
   int32_t TdAotModelDestroy(void *model_handle);   // release all model handles and DeviceBufferPool

   #ifdef __cplusplus
   }
   #endif
   ```

   ABI rule notes (aligned with GE's "OM2 SO and Executor C ABI Compatibility Rules"): the above structs are all 8-byte aligned with **no natural padding holes**, so no `abi_pad_N` is introduced; future extensions may only append fields at the end and rely on `struct_size` to determine field presence; once an append introduces a new alignment requirement, explicitly define `abi_pad_N` per GE rules and freeze it. No exceptions cross the ABI boundary; handles are opaque.

   Lifetime contract (written into header comments): the underlying memory of `outputs` is valid until the next `TdAotModelRun` or `TdAotModelDestroy`; no exceptions cross the ABI boundary (runner catches all internally and returns error codes).

   **3b. `td::aot` C++ interface** (`csrc/inc/external/torch_delegate/epair_runner.h`, ABI-safe; execution arguments aggregated into `RunArgs`, following the project's "≤ 5 parameters" constraint):

   ```cpp
   namespace td::aot {
   using RunnerHandle = void *;

   struct RunnerInfo {          // POD value semantics, no pointer lifetime issues
     uint64_t input_count;
     uint64_t output_count;
     char backend[16];
     char model_format[8];
   };

   struct RunArgs {             // execution argument aggregation
     void *stream;                              // aclrtStream
     const gert::Tensor *inputs;                // device side, owned by caller
     size_t input_num;
     gert::Tensor *outputs;                     // capacity = GetInfo().output_count, filled by runner
     size_t output_capacity;
     size_t *out_actual_num;                    // may be nullptr
   };

   // accepts deployable.epair only; annotated → INVALID_PARAM
   Status LoadEpair(const char *deployable_epair_path, RunnerHandle *out_runner);
   Status GetInfo(RunnerHandle runner, RunnerInfo *out_info);
   Status Run(RunnerHandle runner, const RunArgs &args);
   Status Synchronize(RunnerHandle runner, void *stream);   // internally aclrtSynchronizeStream
   void Unload(RunnerHandle runner);                        // Destroy + dlclose + clean temp dir
   }
   ```

   **3c. LoadEpair internal sequence**:

    1. Open with `EpairArchive::TryCreate`; check `Kind()==kDeployable` (`kInvalidKind` → `INVALID_PARAM`); parse the manifest `compile` section (`runner_entry`/`subgraphs[].files[]`/`has_cpu_segment`/`layout_version`); `layout_version` or `runtime_api_version` higher than the runtime's known version → `INVALID_PARAM`; `cann_build_version` major version differing from the runtime side → `TDLOGW` (non-blocking; an ACL load failure is the backstop)
    2. Extract into a private temporary directory (`mkdtemp`, mode 0700): OM1/OM2 → `runner.so` + `npu/**` (including external weight files, in the same directory as the corresponding `.om`); ge_jit → additionally extract `models/` + `data/` + `extra/` (needed by runner Init to rebuild the graph; decided by the manifest field `inherits_weights`, not inferred from the backend). File permissions are restored by entry-name rule: `.so` → 0755 (without it `dlopen` fails), everything else 0644; the PT2 zip keeps no permission bits, so archive metadata is not relied upon
    3. (When `manifest.has_cpu_segment==true`) first probe that `libtorch_cpu.so` can be loaded; if missing → `FAILED` with a hint to install libtorch (avoiding a cascade of undefined symbols from the next `dlopen`); `dlopen(<temp dir>/runner.so, RTLD_NOW | RTLD_LOCAL)`; `dlsym` the three `TdAotModel*` symbols, missing → Error (the log contains the missing symbol name)
    4. `TdAotModelCreate({artifact_dir})`; validate `info->input_count/output_count` against the manifest
    5. `RunnerHandle` wrapper: dlopen handle + function pointers + temp directory path (RAII; cleaned by `Unload`/process-exception paths)

   **3d. Run/Unload**: `Run` directly assembles `TdAotModelRunConfig` and calls it (no extra copy); `Unload` cleans up in the order `TdAotModelDestroy → dlclose → recursive temp-dir removal`.

4. Output

   - `RunnerHandle` and execution results (device-side `gert::Tensor` outputs); `TDLOGI/E` logs cover key nodes throughout (open/extract/dlopen/create/run/unload)

### Functional Requirement 7: Coexistence with Existing Functionality (compatible, non-breaking)

1. Introduction

   Ensure that after all new capabilities in this design ship, existing behavior remains byte-for-byte unchanged: the `EpairModelLoader` whole-graph JIT path, annotated.epair reading/writing (Python `epair_load`/`torch.export.load`), and the existing tests and stub system.

2. Input

   - Existing annotated.epair samples, existing test suites

3. Processing

   | Coexistence point | Handling |
   |-------------------|----------|
   | `csrc/backend/` existing source files | **Zero modification**. Subgraph construction goes through the new `SubgraphGraphBuilder` (reuses the planner/loader classes declared in headers, include only) |
   | `GeGraphBuilder::Build()` | Signature and behavior unchanged; `IsFullyOffloaded()` rejection logic kept |
   | `EpairModelLoader` | Unchanged. A **ge_jit** deployable can still be executed with whole-graph JIT (fully inherited; a regression test item); a **ge_aot** deployable fails explicitly at the parsing stage because the weight data records are missing — never silently — which is the accepted cost of "not storing weights twice" (see the key-decision table) |
   | `EpairKind` enum | `kDeployable` already reserved; this change implements the `Kind()` decision without changing enum values |
   | `csrc/CMakeLists.txt` | Only adds three glob directory lines (`partitioner/`, `codegen/`, `runtime/`) and the `ge_compiler` link item; existing target names and link relationships unchanged |
   | Python side | **Additive adaptations** (①② for compatibility, ③④ for export / execution entry points): ① `epair/schema.py` adds optional fields `epair_kind: str = "annotated"` and `compile: dict = field(default_factory=dict)` to `EpairManifest` (dataclass fields with defaults, so an old annotated manifest lacking the fields still constructs normally). **Without this change `epair_load` throws `TypeError` when reading a deployable** (`reader.py:58` is `EpairManifest(**json.loads(...))`, and dataclass construction rejects unknown fields); `export_to_epair`/`epair_save`/reading of old annotated files are unchanged; ② `epair/reader.py` validates `layout_version` before construction and raises a `ValueError` with an upgrade hint for higher versions (see the compatibility check); ③ additive extension of `epair_save` in `api.py` (keyword-only default parameters, see Functional Requirement 8); ④ new `aot.py` (Functional Requirement 8) |
   | Other GE sessions in the same process (`GeSession` JIT / TorchAir converter / external offline compile session) | In the default mode `CompileDeployable` owns exactly one init/finalize pair, with the same semantics as v1; when the caller sets `reuse_existing_session=1`, init/finalize are never called and the existing GELib is untouched; `ModelArtifactBuilder::Build` never touches the session in any mode |
   | GE repository | Zero modification; OM2 is dlsym-probed, and older GE versions (without OM2 artifacts) do not affect the full OM1/JIT functionality |
   | stub | `ge_runner_v2` stub unchanged; **add** a `libge_compiler` stub (`tests/cpp/ge_stub/ge_compiler_stub.cc`) and extend `ascendcl.cc` with `aclmdl*`/`aclrtMemcpy` symbols (incremental additions; existing symbols untouched) |

4. Output

   - Existing tests (`test_epair_model_loader.cc`, `test_ge_graph_builder.cc`, all Python pytest) pass unchanged after this design is merged

### Functional Requirement 8: Python Export and AOT Entry Points (`epair_save` extension + `torch_delegate/aot.py`)

1. Introduction

   Provides the Python-side export and AOT compile / load-and-execute entry points. **Export goes uniformly through an additive extension of the existing `epair_save`** (`output_format="origin"|"om"|"aot"` + `configs`), shaped after `torch_tensorrt.save(module, f, output_format=...)` and AOTI `aoti_compile_and_package(ep, package_path, configs)`; `aot_compile` is a one-shot convenience wrapper for `ExportedProgram` (aligned with AOTI `aot_compile`), and `load_epair` returns a directly callable object (aligned with `aoti_load_package`). These entry points sit on top of `EpairCompiler` / `td::aot` / `ModelArtifactBuilder` and are the **stable Python entry points**; underneath they call C++ through internal C ABI bridges (`epair_compiler_c` / `aot_runner_c` / `model_artifact_builder_c`), the bridges themselves promise no compatibility, and bridge changes are absorbed by the Python layer. All three formats (`origin` / `aot` / `om`) and `load_epair` are in scope; `om` targets runtimes owned by callers such as executorch and produces only an OM artifact directory — its internal pipeline is described in 3e.

2. Input

   `epair_save(..., output_format="aot")` accepts `EpairContents` per the existing contract (callers that need to insert a transformation between export and compile take this path); `aot_compile` accepts three forms corresponding to three kinds of callers:

   | Input | Caller | Description |
   |---|---|---|
   | `ExportedProgram` | torch_delegate's own path | `export_to_epair` runs first and then compilation (aligned with the AOTI one-shot form); the responsibility for `torch.export` stays with the caller, consistent with the existing `export_to_epair` contract |
   | `EpairContents` | Callers that need to insert a transformation between export and compile | e.g. executorch_npu promotes mutated buffers to runtime inputs (`_promote_mutated_buffers_to_runtime_inputs`) before compiling |
   | `.epair` path | Offline compile machine (no torch.export environment) | Only the annotated.epair file is needed |

   `load_epair` accepts a deployable.epair path; `read_epair_manifest` accepts any `.epair` path.

3. Processing

   **3a. Option object (single source)**:

   ```python
   @dataclasses.dataclass(frozen=True)
   class AotCompileOptions:
       backend: str = "ge_aot"                  # "ge_aot" | "ge_jit"
       model_format: str = "om"                 # "om" | "om2" (requires is_om2_supported())
       soc_version: str | None = None           # None → probed on the C++ side
       precision_mode: str | None = None        # None → "allow_fp32_to_fp16"
       global_options: dict[str, str] = {}      # → TdCompileOptions.global_options_json
       build_options: dict[str, str] = {}       # → build_options_json (input_shape / ge.externalWeight …)
       external_weight_dir: str | None = None
       reuse_existing_session: bool = False
       keep_intermediates: bool = False
   ```

   Fields map one-to-one onto `TdCompileOptions`; the two dicts are `json.dumps`-ed in this module before crossing the bridge (matching AOTI's `options: dict` usage, so callers never hand-write JSON); `reuse_existing_session=True` together with a non-empty `global_options` / `external_weight_dir` → this module raises `ValueError` directly without descending into C++ (the same rule as the entry check, reported earlier). The `configs` of `epair_save(output_format="aot"/"om")` and the `options` of `aot_compile` share this object: the keys of `configs` are its field names, and an unknown key → `TypeError` (strict error).

   **3b. `epair_save` extension (unified export entry point; additive extension of an existing function, located in `torch_delegate/api.py`)**:

   ```python
   def epair_save(contents: EpairContents, f: str | os.PathLike, *,
                  output_format: str = "origin", configs: dict | None = None) -> None:
       """output_format: "origin" | "om" | "aot"
          origin (default): current behavior, writes annotated.epair, byte-identical
          aot           : writes deployable.epair, equivalent to aot_compile(contents, f, options=AotCompileOptions(**configs))
          om            : writes an OM artifact directory (subgraph_N.om + external weights + artifacts_manifest.json), for runtimes owned by callers such as executorch to package themselves"""
   ```

   - Shaped after the `save(obj, path, *, output_format)` form of `torch_tensorrt.save(module, f, output_format=...)`; configuration goes through a dict, aligned with AOTI `aoti_compile_and_package(ep, package_path, configs)`. Both new parameters are keyword-only with defaults, so **existing `epair_save(contents, f)` calls and outputs are unchanged**
   - `configs=None` is equivalent to `{}`; the keys are the `AotCompileOptions` field names (see 3a) plus `overwrite` consumed on the Python side (bool, default False); an unknown key → `TypeError` (strict error); an invalid `output_format` → `ValueError`; `output_format="origin"` with a non-empty `configs` → `ValueError` (configuration must not be silently ignored)
   - `"aot"`: internally writes `contents` to a temporary annotated.epair first and then calls `CompileDeployable` (C++ takes a file as input); the temporary file is deleted afterwards; if `f` already exists and `overwrite=False` → `FileExistsError`; exception mapping is the same as `aot_compile`
   - `"om"`: `f` is a directory receiving `subgraph_N.om`, external weight files and `artifacts_manifest.json` (an entry list of name / kind / mode), for runtimes owned by callers such as executorch to pack into PTE/PTD themselves; only fully-NPU graphs are supported (CPU segments or fallback → `UNIMPLEMENTED`; use `"aot"` for such models). The internal pipeline, session semantics and entry constraints are described in 3e

   **3b'. `aot_compile` (one-shot convenience wrapper, aligned with AOTI `aot_compile`; located in `torch_delegate/aot.py`)**:

   ```python
   def aot_compile(model, output_path, *, overwrite=False, options=None, **overrides) -> str:
       """ExportedProgram / EpairContents / .epair → deployable.epair, returns the artifact path."""
   ```

   - Equivalences: an `ExportedProgram` input = `export_to_epair(ep)` → `epair_save(contents, output_path, output_format="aot", configs=…)`; an `EpairContents` input goes straight to `epair_save`; a `.epair` path input calls the bridge directly (offline compile machine). **Export semantics are defined by `epair_save`; this function is only a convenience wrapper**
   - `**overrides` override the same-named fields of `options` (`dataclasses.replace`); the common call is simply `aot_compile(ep, out, soc_version="Ascend910B2")`
   - `output_path` already exists and `overwrite=False` (default) → `FileExistsError`: deployment artifacts are never silently overwritten (consistent with the `EpairCompiler` failure-cleanup semantics)
   - Status mapping: `INVALID_PARAM` → `ValueError`; `UNIMPLEMENTED` → `NotImplementedError`; everything else → `AotCompileError` (carrying the `LastError` string, following the pattern of the existing `EpairModelLoaderError`)
   - No extra metadata is returned: `read_epair_manifest(path).compile` exposes `build_id` / `subgraphs` / `has_cpu_segment` (a ge_aot deployable contains no weights, so `epair_load` cannot fully load the EP)

   **3c. `load_epair` / `EpairRunner`** (aligned with `aoti_load_package`):

   ```python
   def load_epair(path) -> EpairRunner

   class EpairRunner:
       input_count: int; output_count: int      # from td::aot::GetInfo
       backend: str; model_format: str
       def __call__(self, *inputs: torch.Tensor) -> list[torch.Tensor]
       def close(self) -> None                  # close / __enter__ / __exit__ tri-state, same as EpairModelLoader
   ```

   - Tensor marshalling goes through the **flat POD** structures of `aot_runner_c` (`TdAotTensorDesc{addr, size, dtype, dim_count, dims}` aggregated into `TdAotRunnerRunConfig`, at most 5 parameters), and the C++ side constructs `gert::Tensor(kOnDeviceHbm, …)`: npu inputs are zero-copy reuses of `data_ptr()`; cpu inputs are first moved with `.to("npu")` (an explicit copy); dtypes are mapped through the existing `AtenTensorDescMapper`; the bridge pulls in no libtorch
   - Outputs: v1 copies into new npu tensors before returning, decoupled from the C++ `Run` contract that "output memory is valid until the next call", so there is no dangling risk on the Python side; a zero-copy DLPack wrapper is listed as a follow-up optimization
   - Stream: taken from the current torch_npu stream handle; when unavailable, `nullptr` is passed and the ACL default stream is used (the synchronization semantics are stated in the docstring)
   - `manifest.has_cpu_segment==true` while `libtorch_cpu` is unavailable → `AotLoadError` **at load time** with a hint to install libtorch (the same criterion as the load-time probe in Functional Requirement 6)
   - An annotated.epair input → `ValueError` (consistent with the C++ `INVALID_PARAM`)
   - The C++ side does **not** provide a `torch::Tensor` overload: `epair_runner.h` keeps zero libtorch dependency (AGENTS.md: propagating libtorch compile definitions externally is forbidden), and torch-tensor ergonomics are provided by this module

   **3d. Capability query and metadata read**: `is_om2_supported() -> bool` passes through `td::IsOm2ArtifactSupported()`; `read_epair_manifest(path) -> EpairManifest` (located in `epair/reader.py`) parses only `extra/epair_manifest.json` without loading the EP — a ge_aot deployable has no weights, so `epair_load` raises `ValueError` for it.

   **3e. `output_format="om"`: OM artifact export for runtimes owned by callers such as executorch** (in scope for this design; the consumer side of the artifacts — packing into PTE/PTD, runtime loading and execution — is the caller's responsibility):

   The caller only needs the `ge::Graph → OM/weights` artifacts, wants neither runner.so nor deployable.epair, and owns its own runtime (e.g. executorch_npu's `AscendBackend`). Internal pipeline:

   ```text
   EpairContents ─write temporary annotated.epair─► EpairModelLoader.get_ge_graph()     ← existing Python wrapper (model_loader.py)
        │ GeOfflineSession::Acquire (skipped when reuse_existing_session=1)          ← session functions added to the epair_compiler_c bridge
        ▼
   ModelArtifactBuilder::Build(graph, "subgraph_0", build_options)              ← model_artifact_builder_c bridge
        │ + ExternalWeightCollector (when external_weight_dir is non-empty)                 ← same implementation as the orchestration layer
        ▼
   TdArtifactOutput{entries[]} ─► write directory f + artifacts_manifest.json
   ```

   - **Entry constraint**: only fully-NPU graphs are supported. Models containing fallback nodes (`ascend_ir.source==""`) are rejected first by `manifest.converted_nodes == total_nodes`, and only then is the loader constructed — avoiding the host compilation triggered by FallbackCodegen during loader construction; while loading, `TORCH_DELEGATE_ENABLE_FALLBACK_CODEGEN=0` (the same practice executorch_npu uses today). Otherwise → `UNIMPLEMENTED` with a hint to use `"aot"` instead. This is exactly the constraint executorch_npu currently self-checks on the Python side with `converted_nodes != total_nodes`, now enforced uniformly by torch_delegate
   - **Session**: by default torch_delegate owns exactly one Acquire/Release pair through the new `TdGeOfflineSessionAcquire/Release` of `epair_compiler_c` (reusing `GeOfflineSession`, the same implementation as `CompileDeployable`); with `reuse_existing_session=True` the session is never touched. On the `om` path `external_weight_dir` always denotes the **collection directory** (new files are collected from it after Build and it is then cleared) and is passed to Initialize only when torch_delegate owns the session — therefore the `aot`-path rule that "reuse conflicts with `external_weight_dir`" does not apply to `om`
   - **Artifact directory**:

     ```text
     <f>/
     ├── subgraph_0.om                      OM1 (kind=om, 0644)
     ├── subgraph_0/<weight files>               only when external_weight_dir is enabled (kind=external_weight, meta.json excluded)
     └── artifacts_manifest.json            {backend, model_format, soc_version, cann_build_version, build_id,
                                              inherits_weights, entries: [{name, kind, mode}]}
     ```

     Once OM2 is ready, the same interface produces `subgraph_0/model.so + model_manifest.json + *.bin` (multiple entries) without any interface change
   - **Relationship with `"aot"`**: lowering, `AotCompileOptions`, exception mapping and the external-weight collection rules are all reused; the only differences are that no runner.so is generated and nothing is packaged into an epair
   - **Existing code replaced**: executorch_npu's `offline.py` (its self-maintained Python `ge.offline_compile` wrapper, 145 lines) and the hand-assembled `EpairModelLoader` + `build_model` pipeline in `delegate_adapter.py:192-218`; the caller keeps `input_shape` computation, `EpairContents` transformations (e.g. mutated-buffer promotion) and PTE/PTD packing

4. Output

   - `epair_save(output_format="aot")` → writes deployable.epair; `"om"` → writes an OM artifact directory (`subgraph_N.om` + external weights + `artifacts_manifest.json`)
   - `aot_compile` → deployable.epair path
   - `load_epair` → `EpairRunner`; `__call__` → `list[torch.Tensor]` (npu)
   - `read_epair_manifest` → `EpairManifest`

## Non-Functional Requirements

### Maintainability

- Five phases — partitioning / graph construction / artifact generation / code generation / runtime — are directory-isolated (`csrc/partitioner|backend|codegen|runtime|common`), with one-way dependencies: `runtime → none`, `codegen → partitioner+backend`, `backend → common`
- Adding an execution backend to Emitter (e.g., a future direct NPU compiler) requires only implementing `IUnitEmitter` + a factory branch, without changing `RunnerCodegen`
- Generated code uniformly carries an `AUTO-GENERATED` header and build_id, making generation parameters traceable

### Testability

- Partitioning is pure in-memory computation with no CANN dependency, so its UT can run on any CI
- Emitter code generation uses golden snapshot comparison (`tests/cpp/golden/`)
- RunnerCompiler truly invokes g++ in UT to compile a small-scale runner (CI needs a compiler; the `build_test.sh` environment already has one)
- `td::aot` uses a "hand-written minimal runner.so" fixture to verify dlopen/ABI/lifecycle without an NPU
- End-to-end UT runs on the extended stubs; on-device validation converges into ST

### Portability

- Compiler path, CANN path, and artifact directory all come from environment variables/parameters (`TD_RUNNER_CXX`, `ASCEND_HOME_PATH`); no hardcoded paths
- The OM1 path depends only on generic ACL interfaces and works on all Ascend platforms; the OM2 consumer-side interface is a platform-independent C ABI

### Reliability

- `CompileDeployable` cleans up half-finished products on failure; `LoadEpair` cleans up the temp directory and dlopen handle on failure (RAII)
- runner catches all internally; no exceptions cross the C ABI boundary
- `DeviceBufferPool` semantics are explicit: Run allocates/reuses, Destroy releases everything; UT asserts no leaks (together with the cann_stub memory ledger)

### Platform Requirements

- `soc_version` is passed explicitly or probed from the current device (`aclrtGetVersion` family); compilation options are passed through without truncation
- GE options such as precision mode are passed through verbatim; no platform branching at this layer

### Feature Cross-Analysis

| Scenario | Applicability | Analysis |
|----------|---------------|----------|
| All-NPU model (all converter) | Applicable (main path) | Single NpuSubgraph; ge_aot artifact = 1 .om + runner.so; deployment side needs only the ACL runtime |
| Contains fallback nodes (source=="") + ge_aot | Applicable (degraded CPU segment) | Fallback goes to the CPU segment and executes via libtorch; deployment side needs libtorch. TDLOGW prints the degradation list at compile time |
| Contains fallback nodes + ge_jit | Applicable | Consistent with the existing whole-graph behavior; FallbackCodegen custom ops enter the graph; deployment side needs ge_runner_v2 + torch_delegate_backend |
| Contains CPU ops (no ascend_ir) | Applicable (new capability of this design) | CpuSegment + boundary transfer; the existing path fails Build directly for this scenario |
| Dynamic Shape (user sym scalar inputs) | Not applicable | `CompileDeployable` entry returns `UNIMPLEMENTED`, suggesting the existing JIT; the constraint is documented and included in error messages |
| Runtimes owned by callers such as executorch taking OM artifacts (`output_format="om"`) | Applicable (fully-NPU graphs only) | Reuses `EpairModelLoader` lowering + `ModelArtifactBuilder`; CPU segments / fallback → `UNIMPLEMENTED`; the session may be owned by the caller (`reuse_existing_session`); the consumer side of the artifacts is the caller's responsibility |
| Bounded dynamic tensor dimensions (sym only in shapes, with bounds given by `range_constraints`) | Applicable (pass-through) | Not rejected at the entry; the caller passes `input_shape` via `build_options_json` (`"l~u,l~u;..."`), the same way as executorch_npu's existing `ge.offline_compile` pipeline; automatic generation inside torch_delegate is listed as a follow-up optimization |
| A GE session already present in the same process | Applicable (reuse) | `reuse_existing_session=1`: init/finalize are not called; global options are decided by whoever initialized first |
| Large LLM weights (externalized) | Applicable (opt-in) | `build_options_json` passes through `ge.externalWeight=1` + `external_weight_dir`, so the OM no longer embeds weights; weight files enter the archive as `kExternalWeight` entries |
| auto_functionalized_v2 (inplace) | Applicable | CPU segment clones base arguments and expands to the wrapped op; NPU segment handled by existing functionalize parsing |
| deployable loaded by EpairModelLoader | ge_aot: not applicable (explicit error); ge_jit: applicable | a ge_aot deployable contains no weight entries and cannot be run with whole-graph JIT; a ge_jit deployable is fully inherited and can be JIT-ed (regression case) |
| Old annotated.epair (without new manifest fields) | Applicable | `Kind()==kAnnotated`; all existing behavior unchanged |

## Performance

### Model Compilation Time

- Partitioning: O(N) classification + O(N) segment merging + O(E) boundary analysis (N = node count, E = edge count), millisecond range
- Subgraph construction has the same complexity as the existing whole graph; OM compilation is dominated by the GE compiler (equivalent to atc single-graph compilation)
- Multiple subgraphs compile serially; parallel compilation (subgraph-level thread pool + confirmation of `aclgrphBuildInitialize` thread safety) is listed as a follow-up optimization
- RunnerCompiler is a single g++ invocation, seconds

### deployable.epair Size and Load Memory

- Size ≈ (input epair − weights/constants) + Σ(subgraph OMs) + runner.so (tens of KB), with weights stored exactly once (inside the OM or as external entries); with weights embedded by default, a weight consumed by several subgraphs still appears once in each of their OMs; when `external_weight_dir` is enabled the OM embeds no weights and the external files enter the archive as entries (graph-level FileConstant externalization remains a follow-up optimization)
- Loading: OM1 loads streamingly via `aclmdlLoadFromFile`, process memory is managed by ACL; the temp directory only unpacks `runner.so + npu/**` (ge_jit additionally extracts all inherited entries)

### Execution Performance

- Pure-NPU model: a single `aclmdlExecuteAsync` + one stream sync, no extra host overhead; equivalent to ACL directly loading and executing the OM
- Heterogeneous model: per-device-segment sync + cross-segment D2H/H2H/H2D copies are inherent overhead (v1 static synchronization strategy); asynchronous overlap (CPU/NPU pipelining) is listed as a follow-up optimization, and the `SyncEmitter` insertion point has been reserved for it
- No graph interpretation inside the runner: the execution path is straight-line code fixed at compile time, aligned with the AOTI model

## Interface Design

### New/Modified Interface Description

**Four new external (ABI-safe) headers**:

| Header | Content |
|--------|---------|
| `inc/external/torch_delegate/epair_compiler.h` | `TdCompileOptions` (POD + const char*), `EpairCompiler` (PIMPL) |
| `inc/external/torch_delegate/epair_runner.h` | `td::aot::LoadEpair/GetInfo/Run/Synchronize/Unload`, `RunnerInfo` |
| `inc/external/torch_delegate/td_runner_api.h` | runner.so exported C ABI contract (`TdAotModel*`), also included by generated code |
| `inc/external/torch_delegate/model_artifact_builder.h` | `TdArtifactOptions` / `TdArtifactEntry` / `TdArtifactOutput` (POD), `ModelArtifactBuilder` (PIMPL); `Build` owns no GE session. `td::IsOm2ArtifactSupported` is declared in `epair_compiler.h` |

`model_artifact_builder.h` in full (the external wrapper of `IModelArtifactBuilder`, for callers that need only the `ge::Graph → artifact` step and own the GE session and archiving themselves):

```cpp
namespace td {
enum TdArtifactKind : int32_t { TD_ARTIFACT_OM = 0, TD_ARTIFACT_MODEL_SO = 1, TD_ARTIFACT_MANIFEST = 2,
                                TD_ARTIFACT_BIN = 3, TD_ARTIFACT_EXTERNAL_WEIGHT = 4 };

struct TdArtifactEntry {
  const char *logical_name;    // relative path inside the archive, nesting supported ("npu/subgraph_0/model.so")
  int32_t kind;                // TdArtifactKind: the caller decides PTE / PTD placement and deduplication from it
  int32_t file_mode;           // on-disk permission: .so 0755, others 0644
  const uint8_t *data;         // read-only; validity see TdArtifactOutput
  uint64_t size;
};

struct TdArtifactOutput {
  uint64_t struct_size;
  const TdArtifactEntry *entries;   // points into the builder's internal storage; valid until the next Build or the builder's destructor
  uint64_t entry_count;             // always 1 for OM1; multiple entries for OM2 / external weights
};

struct TdArtifactOptions {          // all const char* / integers; nullptr takes defaults
  uint64_t struct_size;
  const char *model_format;         // default "om"; "om2" depends on td::IsOm2ArtifactSupported()
  const char *soc_version;
  const char *precision_mode;       // default "allow_fp32_to_fp16"
  const char *build_options_json;   // per-model, passed key by key to aclgrphBuildModel
  int32_t reserved;
};

class ModelArtifactBuilder {
 public:
  explicit ModelArtifactBuilder(const TdArtifactOptions *options);   // nullptr → default options
  ~ModelArtifactBuilder();
  // ge::Graph → artifact. Does not call aclgrphBuildInitialize/Finalize:
  // the caller must have initialized GE (including global options such as ge.externalWeightDir)
  Status Build(ge::Graph &graph, const char *subgraph_name, TdArtifactOutput *out);
 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace td
```

> Session-level options (`global_options`, `external_weight_dir`, `reuse_existing_session`) are **provided only on `TdCompileOptions`**: `ModelArtifactBuilder::Build` owns no session, and a caller embedding into an existing session simply sets them in its own `aclgrphBuildInitialize`, so there is no need to duplicate them here.

**New internal interfaces** (summary; full signatures in each functional requirement):

| Module | Interfaces |
|--------|-----------|
| `csrc/partitioner/` | `EpairPartitioner::Partition(archive, policy, out)`, `NodeTargetClassifier`, `GraphPartitioner`, `PartitionError/ValidationResult` |
| `csrc/backend/` | `SubgraphGraphBuilder::Build(unit, out_graph)` |
| `csrc/codegen/` | `IUnitEmitter`/`EmitterFactory`/`CpuSegmentEmitter`/`GeAotOm1Emitter`/`GeAotOm2Emitter`/`GeJitEmitter`/`SyncEmitter`/`BoundaryTransferPlanner`/`RunnerCodegen`/`RunnerCompiler`/`IModelArtifactBuilder`/`Om1ArtifactBuilder`/`GeOfflineSession`/`ArtifactEntry`/`ExternalWeightCollector`; internal C ABI bridge `model_artifact_builder_c.h` (`Build` + optional external weight collection) |
| `csrc/common/` | `EpairArchiveWriter` |
| `csrc/runtime/` | `td::aot` implementation (temp directory, dlopen wrapper) |
| `csrc/runtime/` (internal C ABI) | `aot_runner_c.h`: ctypes bridge of `td::aot` describing tensors with flat POD (`TdAotTensorDesc` / `TdAotRunnerRunConfig`), no libtorch; same standing as `epair_model_loader_c.h` |
| `csrc/backend/` (internal C ABI) | `epair_compiler_c.h`: ctypes bridge of `EpairCompiler`, same form and standing as `epair_model_loader_c.h` (not shipped in the whl, no compatibility promise); also contains `TdGeOfflineSessionAcquire/Release` (reusing `GeOfflineSession`, used by the `output_format="om"` path to own the session by default) |

**New / extended external Python API** (the `epair_save` extension lives in the existing `torch_delegate/api.py`, `read_epair_manifest` in `epair/reader.py`, the rest in the new `torch_delegate/aot.py`; these are the stable entry points, the internal C ABI bridges underneath promise no compatibility, and bridge changes are absorbed by the Python layer):

| Symbol | Content |
|--------|------|
| `epair_save(contents, f, *, output_format="origin", configs=None) -> None` | **Additive extension of an existing function, unified export entry point**: `"origin"` current behavior / `"aot"` deployable.epair / `"om"` OM artifact directory (for runtimes owned by callers such as executorch, fully-NPU graphs only); shaped after `torch_tensorrt.save` and AOTI `aoti_compile_and_package` |
| `AotCompileOptions` | Frozen dataclass whose fields map one-to-one onto `TdCompileOptions`; `global_options` / `build_options` are dicts; the keys of `configs` are its field names |
| `aot_compile(model, output_path, *, overwrite=False, options=None, **overrides) -> str` | One-shot convenience wrapper: `ExportedProgram` / `EpairContents` / `.epair` → deployable.epair; semantics defined by `epair_save` |
| `load_epair(path) -> EpairRunner` / `EpairRunner.__call__(*tensors) -> list[Tensor]` | Load and execute, `torch.Tensor` in and out (aligned with `aoti_load_package`) |
| `read_epair_manifest(path) -> EpairManifest` | Reads the manifest only without loading the EP (a ge_aot deployable has no weights, so `epair_load` is unavailable) |
| `is_om2_supported() -> bool` | Passes through `td::IsOm2ArtifactSupported()` |
| `AotCompileError` / `AotLoadError` | Carry the `LastError` string; `INVALID_PARAM` / `UNIMPLEMENTED` map to `ValueError` / `NotImplementedError` respectively |

**Modified existing interfaces**: on the C++ side only `EpairArchive` gains the `Kind()` method and `csrc/CMakeLists.txt` gains new glob/link lines — no signature changes; on the Python side `epair_save` gains two keyword-only default parameters (`output_format` / `configs`, an additive extension that leaves existing calls and outputs unchanged), and `epair_load` gains up-front version / weight checks (only new error paths; the success path is unchanged).

### Interface Checklist

| **Check item** | **Sub-item** | **Involved** |
| -------------- | ------------ | :----------- |
| **Interface description** | Does the interface need review | Yes: `td_runner_api.h` is a frozen external ABI and must be reviewed under the OM2 ABI rules; `aot.py` is the stable external Python entry point and is reviewed together with the 4 C++ external headers |
| **Interface description** | Does it need supplementary documentation | Yes: runner C ABI lifetime contract written into header comments |
| **Interface description** | Does the interface doc explicitly specify prototype, function, and return values | Yes: all three new headers have full doxygen comments |
| **Interface compatibility** | Behavioral compatibility | Yes: `EpairArchive::Kind()` is purely additive; manifest fields are optional; the new `epair_save` parameters are keyword-only with defaults and the `origin` path stays byte-identical; deployable no longer inherits weight entries (ge_aot is no longer `EpairModelLoader`-compatible; see the key-decision table) |
| **Interface compatibility** | Does the new interface work on old versions | Yes: OM2 is dlsym-probed; older GE errors explicitly without crashing; OM1/JIT do not depend on new GE capabilities |
| **Interface compatibility** | Does the interface involve usage scenarios, call ordering, or other constraints | Yes: `CompileDeployable` input must be annotated; `Run` output memory lifetime constraint; the caller must have initialized GE before `ModelArtifactBuilder::Build`; `TdArtifactOutput` entries are valid until the next `Build` or destruction; global-level options do not take effect when `reuse_existing_session=1` |
| **Interface constraints** | Can it clearly error when constraints are not met | Yes: error code + `TDLOGE` with specific context (file, node, symbol name) |
| **Interface constraints** | Does it need dedicated test cases | Yes: see DT design |

## Software Design

### Key Data Structures

```cpp
// csrc/partitioner/partition_types.h
enum class NodeRole { kNpuConverter, kNpuFallback, kCpu, kPlaceholder, kOutput };

struct ValidationIssue {
  enum class Severity { kError, kWarning } severity;
  std::string code;       // MISSING_MODEL_JSON / MISSING_OP_TYPE / INVALID_MODEL_JSON / CPU_SEGMENT_WEIGHT_INPUT /
                          // UNSUPPORTED_BOUNDARY_VALUE / EMPTY_GRAPH
  std::string message;
  std::string context;    // node name or empty
};
struct ValidationResult { bool ok = true; std::vector<ValidationIssue> issues; };

struct ExecutionUnit {
  size_t index;                                  // topological index
  enum class Kind { kNpuSubgraph, kCpuSegment } kind;
  std::vector<size_t> node_indices;              // ParsedModel::Nodes() indices, original order kept
  std::vector<std::string> inputs;               // boundary input FX tensor names
  std::vector<std::string> outputs;              // boundary output FX tensor names
};
struct PartitionedGraph {
  std::string archive_path;
  std::vector<ExecutionUnit> units;              // topological order
  std::vector<std::string> graph_input_names;    // placeholder names
  std::vector<std::string> graph_output_names;   // output names
};
struct PartitionError : std::runtime_error {     // carries the full validation result
  ValidationResult validation;
};

// csrc/partitioner/epair_partitioner.h
struct PartitionPolicy {
  bool fallback_nodes_to_npu = false;   // ge_jit=true; ge_aot=false (fallback goes to CPU segment)
};
class EpairPartitioner {
 public:
  // open archive → parse ParsedModel → classify/merge/boundary analysis/validate
  // Error-level issues → throw PartitionError; success → fill out and return SUCCESS
  static Status Partition(const EpairArchive &archive, const PartitionPolicy &policy,
                          PartitionedGraph &out);
};
```

```cpp
// csrc/codegen/model_artifact_builder.h (internal form)
enum class ArtifactKind : int32_t { kOm = 0, kModelSo = 1, kManifest = 2, kBin = 3, kExternalWeight = 4 };

struct ArtifactEntry {
  std::string logical_name;        // relative path inside the archive, nesting supported: "npu/subgraph_0/model.so"
  ArtifactKind kind = ArtifactKind::kOm;
  int32_t file_mode = 0644;        // on-disk permission; 0755 for kModelSo
  std::vector<uint8_t> data;       // in-memory bytes owned by the builder
};
using ArtifactEntries = std::vector<ArtifactEntry>;

class IModelArtifactBuilder {
 public:
  virtual ~IModelArtifactBuilder() = default;
  // Calls aclgrphBuildModel only (GE codegen for OM2); never calls aclgrphBuildInitialize/Finalize.
  // The session is held by the caller or by HeteroCodegen's GeOfflineSession.
  virtual Status Build(ge::Graph &graph, const std::string &subgraph_name, const CompileOptions &opts,
                       ArtifactEntries &out) = 0;
};

// csrc/codegen/ge_offline_session.h (orchestration-layer RAII, held only by HeteroCodegen)
class GeOfflineSession {
 public:
  // reuse_existing_session → no-op; otherwise aclgrphBuildInitialize(opts.global_options + externalWeightDir)
  static Status Acquire(const CompileOptions &opts, GeOfflineSession &out);
  ~GeOfflineSession();             // aclgrphBuildFinalize() unless a no-op; paired on both success / failure paths
};
```

```cpp
// csrc/codegen/emitter.h (excerpt)
struct RunnerVar {
  std::string var;                       // variable name in generated code
  enum class Space { kDevice, kHost } space;
};
using TensorVarMap = std::map<std::string, RunnerVar>;

struct EmitContext {                     // parameter convergence (≤5 parameter rule)
  const CompileOptions &opts;
  const ParsedModel &model;
  const ExecutionUnit &unit;
  ArchiveCodegenContext &archive_ctx;    // subgraph-name allocation (artifact writing is done uniformly by HeteroCodegen)
};

// csrc/codegen/hetero_codegen.h
class HeteroCodegen {
 public:
  HeteroCodegen(const CompileOptions &opts, const std::string &work_dir);
  // Iterate PartitionedGraph: GeOfflineSession::Acquire → graph construction → Build yielding in-memory entries → external weight collection → Emitters generate runner.cpp
  Status Emit(const PartitionedGraph &graph, EpairArchiveWriter &out_archive,
              const EpairArchiveReader &in_archive);
  // runner.cpp → runner.so → write into out_archive → update manifest
  Status CompileAndPackage(EpairArchiveWriter &out_archive, const std::string &build_id);
};
```

### Key Technologies/Algorithms

**Why fallback nodes cannot enter the graph under ge_aot**: The custom op produced by FallbackCodegen is GE's local-engine `EagerExecuteOp` (host-side callback to ATen execution). The GeSession online execution path (existing) schedules this op via the GE local engine; when an offline OM is loaded and executed through the ACL ModelManager, op tasks must be schedulable on the device side (TBE/AiCPU/CPU bin), and host-callback ops are not in that mechanism. Therefore, under ge_aot the only correct path for fallback nodes is the CPU segment (direct ATen call), and semantics are guaranteed consistent by the functionalized graph.

**Why runner.so is "one per model + fixed C ABI" instead of "one generic runner"**: each model has a different unit sequence, subgraph handle count, and boundary-transfer points; straight-line code (zero interpretation) is an explicit requirement of architecture.md section 5.2; the fixed `TdAotModel*` C ABI decouples the generic runtime (extraction/dlopen/lifecycle) from model-private logic, so `td::aot` is implemented once and reusable by `DelegateSession`. The C ABI rules directly adopt GE's "OM2 SO and Executor C ABI Compatibility Rules" (struct_size / abi_pad / opaque handle / no exception crossing), guaranteeing forward/backward compatibility between runner.so and future runtimes.

**Why the GE offline session is owned by the orchestration layer rather than the builder**: on the GE side `aclgrphBuildInitialize` does not re-initialize when GELib is already initialized — the passed options are ignored but success is returned (first init wins); `aclgrphBuildFinalize` is equivalent to `GELib::Finalize()` (tearing down the process-level GELib); `ge.externalWeightDir` takes effect only at Initialize through the thread context and is not a per-model option. Two constraints follow: ① init/finalize cannot live inside `Build` — pairing per subgraph would tear down GELib repeatedly in a multi-subgraph model, while pairing per process would make the builder unusable by callers that already hold a session; ② a caller that needs `externalWeightDir` must control Initialize, so `reuse_existing_session` is provided to let the orchestration layer hand the session over as a whole instead of performing another Initialize inside the builder that "may be ignored".

**Why the artifact shape is an entries array rather than a single buffer**: OM1 is a single byte stream, OM2 is a directory of `model.so + model_manifest.json + N .bin` files, and external weights are several independent files; the three differ only in "entry count / kind / permission". External headers are a frozen ABI (`struct_size` only permits tail appends), so if v1 froze a "single buffer", landing OM2 would require either a new `TdArtifactOutputV2` or appending `entry_count` and turning the old fields into "OM1-only" redundants — both are breaking / semantically confusing changes. With an entries array, OM1 is merely the `entry_count==1` special case and the implementation needs no extra branch.

**Correctness of boundary transfer**: v1 uses "after each device segment, `aclrtSynchronizeStream` + synchronous `aclrtMemcpy`". Dependencies between device segments are guaranteed by the same-stream ordering (no extra sync needed; variables are passed directly); the D2H before a device→CPU-segment consumption relies on the post-segment sync happening first; CPU→device H2D is a synchronous copy, visible to subsequent device segments on the same stream. The whole chain has no concurrent write conflicts.

**build_id**: a 64-bit content hash (FNV-1a) over the `models/model.json` entry bytes + `CompileOptions` canonical JSON, rendered as 16 hex digits and written into the manifest, used by the deployment side for provenance and consistency checks against artifacts (`LoadEpair` verifies that runner.so and the manifest build_id match). This hash is an identifier only and is not a cryptographic digest. The normalized JSON **must include `global_options`, `build_options`, `external_weight_dir` and `reuse_existing_session`** — a change in any of these fields changes the artifact, and omitting one would let different artifacts share the same build_id.

### Flow Design

**CompileDeployable overall flow**:

```mermaid
flowchart TD
    A[EpairCompiler::CompileDeployable] --> B{Kind==Annotated?}
    B -- No --> ERR1[INVALID_PARAM]
    B -- Yes --> C[validate model_format / sym inputs]
    C -- om2 and GE capability missing --> ERR2[UNIMPLEMENTED]
    C -- pass --> D[EpairPartitioner::Partition]
    D -- PartitionError --> ERR3[FAILED + validation log]
    D -- success --> E[EpairArchiveWriter.CopyFrom input epair structural entries<br/>ge_aot skips data/weights and data/constants]
    E --> E1{reuse_existing_session?}
    E1 -- 1 --> F
    E1 -- 0 --> S0[GeOfflineSession::Acquire<br/>aclgrphBuildInitialize global_options + externalWeightDir]
    S0 --> F[RunnerCodegen.Emit iterates units]
    F --> G{unit type}
    G -- NpuSubgraph --> H[SubgraphGraphBuilder builds graph]
    H --> I{backend}
    I -- ge_aot/om --> J[Om1ArtifactBuilder<br/>aclgrphBuildModel → in-memory entries → npu/N.om]
    I -- ge_aot/om2 --> K[Om2ArtifactBuilder → npu/N/]
    I -- ge_jit --> L[no artifact; generate Init rebuild code]
    J --> M[GeAotOm1Emitter generates execution code]
    K --> N[GeAotOm2Emitter generates execution code]
    L --> O[GeJitEmitter generates execution code]
    G -- CpuSegment --> P[CpuSegmentEmitter<br/>at::_ops calls]
    M --> Q[SyncEmitter inserts stream sync]
    N --> Q
    O --> Q
    P --> R{more units?}
    Q --> R
    R -- Yes --> F
    R -- No --> S[BoundaryTransfer boundary code merged into each segment]
    S --> T[RunnerCompiler: runner.cpp → runner.so]
    T -- compile failed --> ERR4[FAILED + compiler stderr]
    T -- success --> U[WriteRecord runner.so + update manifest]
    U --> V[Finish → deployable.epair]
    V --> S1[GeOfflineSession::Release<br/>aclgrphBuildFinalize, a no-op on reuse]
```

> `GeOfflineSession` is RAII: the subgraph-compile-failure (J/K) and runner-compile-failure (ERR4) paths also run `Finalize` through the destructor; they are not drawn individually in the diagram, and when `reuse_existing_session=1` both Acquire / Release are no-ops.

**td::aot::LoadEpair / Run sequence**:

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant A as td::aot
    participant AR as EpairArchive
    participant FS as Temp dir
    participant DL as dlopen
    participant R as runner.so

    U->>A: LoadEpair("model.epair")
    A->>AR: TryCreate + Kind()==kDeployable
    A->>AR: parse manifest.compile
    A->>FS: mkdtemp + extract runner.so + npu/**
    A->>DL: dlopen(runner.so, RTLD_NOW|RTLD_LOCAL)
    A->>DL: dlsym(TdAotModelCreate/Run/Destroy)
    A->>R: TdAotModelCreate(artifact_dir)
    R-->>A: handle + TdAotModelInfo
    A-->>U: RunnerHandle

    U->>A: Run(handle, stream, inputs, outputs)
    A->>R: TdAotModelRun(handle, config)
    Note over R: topological order: aclmdlExecuteAsync /<br/>GertModelRunAsync / RunGraphWithStreamAsync<br/>+ CPU segment at::_ops + boundary transfer
    R-->>A: outputs(gert::Tensor, device)
    A-->>U: SUCCESS
    U->>A: Unload(handle)
    A->>R: TdAotModelDestroy
    A->>DL: dlclose
    A->>FS: recursive delete
```

**Complete generated runner.cpp example** (npu→cpu→npu three-segment model, ge_aot/om, showing the "directly implementable per this document" code shape):

```cpp
// AUTO-GENERATED by TorchDelegate HeteroCodegen — build_id=3fa2b1c4d5e6f7a8
// backend=ge_aot model_format=om units=3(subgraph_0, cpu_1, subgraph_2)
#include <cstdint>
#include <cstdio>
#include <dlfcn.h>
#include <string>
#include <vector>
#include <acl/acl_rt.h>
#include <acl/acl_mdl.h>
#include <exe_graph/runtime/tensor.h>
#include "torch_delegate/td_runner_api.h"
#include <ATen/ATen.h>              // injected when a CPU segment exists
#include <ATen/ops/mm.h>
#include <ATen/ops/relu.h>

namespace {
struct DeviceBufferPool {            // fixed helper code block
  std::vector<void *> owned;
  void *Malloc(size_t bytes);
  at::Tensor D2H(const gert::Tensor &t);      // aclrtMemcpy sync + from_blob
  gert::Tensor H2D(const at::Tensor &t);      // Malloc + aclrtMemcpy + wrap
  gert::Tensor NewOutput(void *addr, size_t bytes, int64_t dtype, const std::vector<int64_t> &shape);
  void FreeAll();
};
int32_t Report(const char *where, int32_t code) { /* TDLOGE + return */ return code; }

uint32_t g_mid_0 = 0, g_mid_2 = 0;             // subgraph_0 / subgraph_2 model handles
aclmdlDesc *g_desc_0 = nullptr, *g_desc_2 = nullptr;
DeviceBufferPool g_pool;
}  // namespace

extern "C" {

int32_t TdAotModelCreate(const TdAotModelCreateConfig *config, void **handle,
                         TdAotModelInfo *info) {
  try {
    if (config == nullptr || handle == nullptr || info == nullptr) { return Report("create:args", 2); }
    const std::string art(config->artifact_dir);
    if (aclmdlLoadFromFile((art + "/npu/subgraph_0.om").c_str(), &g_mid_0) != ACL_SUCCESS)
      return Report("create:load subgraph_0", 3);
    g_desc_0 = aclmdlCreateDesc();
    if (aclmdlGetDesc(g_desc_0, g_mid_0) != ACL_SUCCESS) { return Report("create:desc0", 3); }
    if (aclmdlLoadFromFile((art + "/npu/subgraph_2.om").c_str(), &g_mid_2) != ACL_SUCCESS)
      return Report("create:load subgraph_2", 3);
    g_desc_2 = aclmdlCreateDesc();
    if (aclmdlGetDesc(g_desc_2, g_mid_2) != ACL_SUCCESS) { return Report("create:desc2", 3); }
    info->struct_size = sizeof(*info);
    info->input_count = 1;                      // graph_input_names.size()
    info->output_count = 1;                     // graph_output_names.size()
    info->backend = "ge_aot"; info->model_format = "om";
    *handle = reinterpret_cast<void *>(1);      // singleton handle (model-private runner)
    return 0;
  } catch (...) { return Report("create:exception", 4); }
}

int32_t TdAotModelRun(void *handle, const TdAotModelRunConfig *config, TdAotModelRunOutput *) {
  try {
    if (handle == nullptr || config == nullptr) { return Report("run:args", 2); }
    aclrtStream stream = static_cast<aclrtStream>(config->stream);
    gert::Tensor *in0 = config->inputs[0];      // graph input "x" (device)

    // ---- unit 0: NpuSubgraph subgraph_0 (mm) ----
    aclmdlDataset *in_0 = aclmdlCreateDataset();
    aclDataBuffer *b_0_0 = aclCreateDataBuffer(in0->GetAddr(), in0->GetSize());
    aclmdlAddDatasetBuffer(in_0, b_0_0);
    aclmdlDataset *out_0 = aclmdlCreateDataset();
    const size_t sz_0_0 = aclmdlGetOutputSizeByIndex(g_desc_0, 0);
    void *o_0_0 = g_pool.Malloc(sz_0_0);
    aclmdlAddDatasetBuffer(out_0, aclCreateDataBuffer(o_0_0, sz_0_0));
    if (aclmdlExecuteAsync(g_mid_0, in_0, out_0, stream) != ACL_SUCCESS)
      return Report("run:subgraph_0", 3);
    aclDestroyDataBuffer(b_0_0); aclmdlDestroyDataset(in_0); aclmdlDestroyDataset(out_0);
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS)   // SyncEmitter
      return Report("run:sync0", 3);
    gert::Tensor v_mm_1 = g_pool.NewOutput(o_0_0, sz_0_0, /*dtype*/0, {4, 4});

    // ---- boundary transfer: Device → Host ("mm_1") ----
    at::Tensor h_mm_1 = g_pool.D2H(v_mm_1);

    // ---- unit 1: CpuSegment cpu_1 (relu) ----
    at::Tensor v_relu_1 = at::_ops::relu::call(h_mm_1);

    // ---- boundary transfer: Host → Device ("relu_1") ----
    gert::Tensor d_relu_1 = g_pool.H2D(v_relu_1);

    // ---- unit 2: NpuSubgraph subgraph_2 (abs) ----
    aclmdlDataset *in_2 = aclmdlCreateDataset();
    aclDataBuffer *b_2_0 = aclCreateDataBuffer(d_relu_1.GetAddr(), d_relu_1.GetSize());
    aclmdlAddDatasetBuffer(in_2, b_2_0);
    aclmdlDataset *out_2 = aclmdlCreateDataset();
    const size_t sz_2_0 = aclmdlGetOutputSizeByIndex(g_desc_2, 0);
    void *o_2_0 = g_pool.Malloc(sz_2_0);
    aclmdlAddDatasetBuffer(out_2, aclCreateDataBuffer(o_2_0, sz_2_0));
    if (aclmdlExecuteAsync(g_mid_2, in_2, out_2, stream) != ACL_SUCCESS)
      return Report("run:subgraph_2", 3);
    aclDestroyDataBuffer(b_2_0); aclmdlDestroyDataset(in_2); aclmdlDestroyDataset(out_2);
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS)
      return Report("run:sync2", 3);
    gert::Tensor v_abs_1 = g_pool.NewOutput(o_2_0, sz_2_0, 0, {4, 4});

    // ---- graph output "abs_1" ----
    *(config->outputs[0]) = v_abs_1;
    return 0;
  } catch (...) { return Report("run:exception", 4); }
}

int32_t TdAotModelDestroy(void *handle) {
  try {
    (void)handle;
    if (g_desc_0 != nullptr) { aclmdlDestroyDesc(g_desc_0); g_desc_0 = nullptr; }
    if (g_desc_2 != nullptr) { aclmdlDestroyDesc(g_desc_2); g_desc_2 = nullptr; }
    (void)aclmdlUnload(g_mid_0); (void)aclmdlUnload(g_mid_2);
    g_pool.FreeAll();
    return 0;
  } catch (...) { return Report("destroy:exception", 4); }
}

}  // extern "C"
```

### Modifications to Submodules

**New files**:

| Directory | Files | Responsibility |
|-----------|-------|----------------|
| `csrc/partitioner/` | `partition_types.h`, `epair_partitioner.h/.cc`, `node_target_classifier.h/.cc`, `graph_partitioner.h/.cc` | Module 2 partitioning |
| `csrc/backend/` | `subgraph_graph_builder.h/.cc`, `epair_compiler_c.h/.cc` | NPU subgraph construction (reusing the existing planner/loader/optimizer); `epair_compiler_c` is the internal ctypes bridge of `EpairCompiler` (same standing as `epair_model_loader_c`: not shipped in the whl, no compatibility promise) |
| `csrc/codegen/` | `code_writer.h/.cc`, `emitter.h`, `emitter_factory.h/.cc`, `cpu_segment_emitter.h/.cc`, `ge_aot_om1_emitter.h/.cc`, `ge_aot_om2_emitter.h/.cc`, `ge_jit_emitter.h/.cc`, `sync_emitter.h/.cc`, `boundary_transfer_planner.h/.cc`, `model_artifact_builder.h` (`ArtifactEntry`/`ArtifactEntries`/`IModelArtifactBuilder`), `om1_artifact_builder.h/.cc`, `ge_offline_session.h/.cc`, `external_weight_collector.h/.cc` (external weight collection, shared by the orchestration layer and the `om` bridge), `model_artifact_builder_c.h/.cc` (internal ctypes bridge, Build + optional collection), `runner_codegen.h/.cc`, `runner_compiler.h/.cc`, `hetero_codegen.h/.cc` | Modules 3/4. `runner_compiler` is **refactored from** `fallback_codegen.cc:1482-1563` (command assembly + popen execution + stderr pass-through), with the `TD_RUNNER_CXX` override and strict-warning flags added incrementally |
| `csrc/runtime/` | `aot_runner.h/.cc` (td::aot implementation), `aot_runner_c.h/.cc` (internal ctypes bridge, flat-POD tensor description), `temp_dir.h/.cc`, `dynlib.h/.cc` (dlopen RAII) | Deployment runtime. `temp_dir`/`dynlib` are **refactored from** the mkdtemp/cleanup/artifact-retention and dlopen/dlerror logic at `fallback_codegen.cc:1600-1709`, upgraded to RAII + recursive deletion (the existing version is an inline non-RAII implementation) |
| `csrc/common/` | `epair_archive_writer.h/.cc` | Archive writing (entirely new; csrc currently has no `PyTorchStreamWriter` usage); `CopyFrom` applies filter rules (skipping the old manifest / PT2 metadata / `data/weights/**` and `data/constants/**` under ge_aot) |
| `csrc/inc/external/torch_delegate/` | `epair_compiler.h`, `epair_runner.h`, `td_runner_api.h`, `model_artifact_builder.h` | External ABI |
| `tests/cpp/` | see DT design | Tests |
| `torch_delegate/` (Python package) | `aot.py` | Python AOT entry points (purely new module, see Functional Requirement 8) |
| `tests/python/` | `test_aot.py`, `test_epair_save_formats.py` | option mapping / exception mapping / path validation / the three `output_format` values of `epair_save` (runnable without CANN) + compile-and-load smoke test in a CANN environment |

**Modified existing files (all incremental additions)**:

| File | Change |
|------|--------|
| `csrc/CMakeLists.txt` | Add three globs (`partitioner/`, `codegen/`, `runtime/`); PRIVATE-link `ge_compiler` (stub-replaceable, variable `TORCH_DELEGATE_GE_COMPILER_LINK_TARGET`, same pattern as `ge_runner_v2`) |
| `csrc/backend/epair_archive.h/.cc` | Add the `Kind()` method (read manifest/probe entries); no existing member changes |
| `csrc/common/epair_archive_constants.h` | Add constants: `kRunnerEntryName="runner.so"`, `kNpuDirPrefix="npu/"`, `kManifestKindField="epair_kind"` |
| `cmake/modules/TorchDelegateTestStubs.cmake` | Add `torch_delegate_add_ge_compiler_stub()` (`ge_compiler_stub.cc` → `libge_compiler.so` stub) |
| `tests/cpp/cann_stub/ascendcl.cc` | Add `aclrtMemcpy`, `aclmdlLoadFromFile/FromMem`, `aclmdlUnload`, `aclmdlCreateDesc/DestroyDesc/GetDesc`, `aclmdlGetOutputSizeByIndex/GetInputSizeByIndex`, `aclmdlCreateDataset/DestroyDataset`, `aclCreateDataBuffer/DestroyDataBuffer`, `aclmdlAddDatasetBuffer`, `aclmdlExecuteAsync` (with model-handle ledger and error injection; extend `cann_stub::Reset()` to assert no model/memory leaks) |
| `tests/cpp/gen_fixtures.py` | Align fixtures with the real ascend_ir schema and add partition/deployable scenarios (see DT design); weight-entry construction **reuses** the existing implementation of `gen_annotated_mm_add()` (:363) |
| `csrc/fallback_codegen/fallback_codegen.cc` | **Refactor** (no behavior change): the compile-invocation/temp-dir/dlopen three blocks (:1482-1563, :1600-1709, :1672-1684) call the extracted common components (`runner_compiler`/`temp_dir`/`dynlib`); `TORCH_DELEGATE_KEEP_ARTIFACTS` semantics kept; `test_fallback_codegen` full regression is the refactor acceptance |
| `torch_delegate/epair/schema.py` | `EpairManifest` adds optional `epair_kind` (default `"annotated"`) and `compile` (default empty dict); `export_to_epair` does not write new fields for annotated manifests (keeping old files byte-identical) |
| `torch_delegate/epair/reader.py` | `epair_load` reads `epair_kind` / `compile.layout_version` before constructing `EpairManifest`: higher than the known version → `ValueError` (with a "please upgrade torch_delegate" hint); ge_aot deployable (`inherits_weights==false`) → `ValueError` (weights missing; suggests `read_epair_manifest` / `load_epair` instead); the parsing logic of the annotated and ge_jit paths is unchanged. Adds `read_epair_manifest(path)`: parses only `extra/epair_manifest.json` and validates `layout_version` before constructing |
| `torch_delegate/api.py` | `epair_save` gains keyword-only default parameters `output_format="origin"` / `configs=None`: the `origin` path stays byte-identical; `aot` = write a temporary annotated.epair → `EpairCompiler` bridge → write deployable.epair; `configs` key validation (unknown key → `TypeError`); `om` = write a temporary annotated.epair → reject fallback first by `converted_nodes == total_nodes` → `EpairModelLoader.get_ge_graph()` → session bridge (owned by default, skipped on reuse) → `ModelArtifactBuilder` bridge (Build + external weight collection) → write the directory + `artifacts_manifest.json` |
| `torch_delegate/_c_abi.py` | Add ctypes signature declarations for `epair_compiler_c` / `model_artifact_builder_c` / `aot_runner_c` and `TdIsOm2ArtifactSupported` (one-to-one with the internal bridge headers, following the pattern of the existing `_declare_abi`) |

### Error Handling

**System errors** (GE/ACL/compiler failures):

- `aclgrphBuildInitialize` failure: the `GEGetErrorMsgV3` message is written to `TDLOGE`, `CompileDeployable` returns `FAILED` without entering the subgraph loop, and the half-written output is deleted
- `aclgrphBuildModel` failure: the `GEGetErrorMsgV3` message + subgraph name are written to `TDLOGE`, `CompileDeployable` returns `FAILED`, runs `Finalize` through RAII and then deletes the half-written output
- runner compilation failure: full g++ stderr passed through logs (one `TDLOGE` per line), returns `FAILED`
- `dlopen`/`dlsym` failure: `dlerror()` message + missing symbol name; `LoadEpair` returns `FAILED` and cleans the temp directory
- `TdAotModelCreate` failure (including `aclmdlLoad*`): the runner return code is written to `TDLOGE` **together with the manifest's `cann_build_version` / `soc_version` and the runtime-side CANN version** — an OM is a CANN-version-sensitive artifact, and users must not be left guessing at a bare ACL error code; `LoadEpair` returns `FAILED` and cleans up the temporary directory

**Interface errors** (error codes follow `td::Status`):

| Error code | Trigger |
|------------|---------|
| `INVALID_PARAM` | deployable input to CompileDeployable; annotated input to LoadEpair; null pointer |
| `UNIMPLEMENTED` | `model_format=="om2"` with missing GE capability; AOT compilation of sym scalar inputs; non-emittable target in a CPU segment; `output_format="om"` encountering CPU segments or fallback nodes (not a fully-NPU graph; hints at using `aot` instead) |
| `INVALID_PARAM` (option conflict) | `reuse_existing_session==1` together with a non-empty `global_options_json`/`external_weight_dir` (under GE's first-init-wins semantics these can never take effect, and they are not silently ignored); `build_options_json`/`global_options_json` not a JSON object or containing non-string values |
| `INVALID_PARAM` (builder precondition) | `ModelArtifactBuilder::Build` called with a null pointer / `TdArtifactOutput` is null |
| `FAILED` | GE (including `aclgrphBuildInitialize`) / ACL / compiler / dlopen failure |
| `INVALID_PARAM` (partition Error) | `PartitionError` carries `ValidationResult`; each issue is `TDLOGE`d, then converted to `INVALID_PARAM` return |

## Security Check

### Coding Discipline

Refer to the GE coding discipline and AGENTS.md (`-Wall -Wextra -Werror` zero warnings, `DELEGATE_COMMON_FLAGS`, Google C++ Style, ≤5 parameters/≤50 lines).

### Coding Checklist

| **Check item** | **Description** | **Involved** |
| -------------- | --------------- | :----------- |
| Resource lifecycle management | None | Yes |
| Creates new threads | No | None |
| Propagates exceptions across ABI boundaries | None | Yes (eliminated) |
| Handles untrusted input | None | Yes |

## Compatibility Check

- **Old annotated.epair on the new version**: no `epair_kind` field → `kAnnotated`; existing JIT and Python paths unchanged (`EpairManifest` new fields have defaults, so old manifests construct normally; covered by regression cases)
- **New deployable.epair on an old version** (a torch_delegate without this design): a ge_aot deployable contains no `data/weights/**`, so the old `EpairModelLoader` / `torch.export.load` **fail explicitly** on the missing weight data records — whole-graph JIT compatibility is no longer promised; this is the accepted cost of not storing weights twice (see the key-decision table); the old Python `epair_load` throws `TypeError` on unknown fields when reading its manifest (acceptable; the old version has no deployable semantics anyway); a ge_jit deployable is fully inherited and behaves as before on old versions (still whole-graph JIT-able)
- **New-version Python on a deployable**: metadata is read through `read_epair_manifest(path)` (parses only `extra/epair_manifest.json`, does not load the EP); `epair_load` raises `ValueError` for a ge_aot deployable (weight data records missing, `EpairContents.ep` cannot be restored) and can fully load a ge_jit deployable whose `EpairContents.ep` is CPU-executable only — the official execution entry point of a deployable is `load_epair` / `td::aot`; `reader.py` raises a `ValueError` with an upgrade hint for a deployable whose `layout_version` is higher than the known version instead of failing with a dataclass `TypeError`
- **OM1 artifacts across CANN versions**: an OM is a CANN-version-sensitive artifact and the manifest records `cann_build_version`; `LoadEpair` checks that the runtime-side CANN major version matches the build version and emits a `TDLOGW` warning on mismatch (non-blocking; an ACL load failure is the backstop); on load failure the error message carries both versions (see error handling), turning a "bare ACL error code" into an actionable version-mismatch hint
- **OM2 artifact**: the model SO and executor follow GE OM2 ABI rules; `struct_size` probing ensures forward/backward compatibility; older GE runtimes have no `GertModel*` consumption requirement (that capability is used only by the torch_delegate runner), and dlsym failure errors explicitly
- **runner.so vs runtime version**: the manifest `runtime_api_version` is checked **one-directionally** — higher than the runtime-side `TD_AOT_ABI_VERSION` → `LoadEpair` errors and suggests upgrading torch_delegate; lower than or equal → allowed. `!=` must not be used: the runner C ABI's `struct_size` tail-extension mechanism exists precisely so that "a new runtime runs an old runner", and a two-way equality check would reject every v1 deployable once the ABI moves to v2 — exactly the scenario BC is meant to protect. The same decision logic as `layout_version`
- **GE offline session**: zero modification to existing GE repository code; this design only adds new API callers. It follows GE semantics: `aclgrphBuildInitialize` takes effect on the first call only (when GELib is already initialized the passed options are ignored and success is returned), and `aclgrphBuildFinalize` is equivalent to `GELib::Finalize()` (tearing down the process-level GELib). In the default mode `CompileDeployable` owns exactly one pair; when a `GeSession`/TorchAir/external offline session exists in the same process, the caller must set `reuse_existing_session=1` (coexistence with GeSession and the external-session-survival scenario are verified in the feature-cross ST)
- **External weight artifacts**: `external_weight_dir` artifacts are distributed with the archive as `kExternalWeight` entries and do not depend on the compile-machine directory layout; the directory convention for ACL to load an OM with external weights at run time is confirmed by an on-device ST
- **Archive layout version**: `compile.layout_version` higher than the runtime-side known version → `LoadEpair` reports `INVALID_PARAM` (forward incompatibility fails explicitly); lower → parsed as the corresponding older layout. See 3d' of Functional Requirement 5 for the evolution rules
- **Python API stability**: `aot.py` is the stable external entry point; the `*_c.h` internal bridges underneath promise no compatibility, a bridge change must be absorbed by `aot.py` within the same PR, and Python callers never depend on bridge symbols directly

## DT Design

### Test Boundaries

- **Test entry points**:
  - UT: `EpairPartitioner::Partition` (in-memory partitioning), `SubgraphGraphBuilder` (stub-environment graph construction), `Om1ArtifactBuilder`/`ModelArtifactBuilder` (stub; artifact entries and session discipline), `GeOfflineSession` (stub ledger), each Emitter (golden comparison), `HeteroCodegen::Emit` (artifact checks), `RunnerCompiler` (real g++), hand-written minimal runner.so driving `td::aot` (stub), `EpairCompiler::CompileDeployable` full chain (stub), internal C ABI bridge ctypes smoke tests (pytest), `output_format="om"` pipeline (stub: session bridge / builder bridge / collector / directory and manifest assertions)
  - ST: on-device NPU environment `export → CompileDeployable → td::aot::LoadEpair/Run`, accuracy and performance
- **Test exit criteria**: PartitionedGraph structural assertions / generated-code golden diff / archive entry and manifest assertions / runner.so exported symbols and execution-status assertions / output-tensor element-wise comparison with eager
- **Stubbed modules**: `libge_runner_v2` (existing stub retained), `libge_compiler` (new stub `tests/cpp/ge_stub/ge_compiler_stub.cc`: `aclgrphBuildInitialize/BuildModel/Finalize` record the full options passed on every call into a ledger with counts, return controllable ModelBufferData, and can drop external weight files and `meta.json` into a designated directory per test case; the `Build` path must no longer be skipped wholesale through `TORCH_DELEGATE_NO_GE_COMPILER`, so that the artifact path has coverage), `libascendcl` (existing stub extended with aclmdl*/aclrtMemcpy, with handle ledgers and error injection). All GTest fixtures follow the `SetUp() cann_stub::Reset()` / `TearDown()` zero-leak assertion discipline

### Test Design

**Fixture list** (`gen_fixtures.py` extension; aligned with the real schema: `ascend_ir={source, ops[{name,type,input,attr,...}], mapping}`):

| fixture | Graph structure | Purpose |
|---------|-----------------|---------|
| `all_npu.epair` | mm+abs, all converter | Single NPU subgraph |
| `mixed.epair` | mm(converter) + relu(no ascend_ir) | 2 segments NPU/CPU |
| `all_cpu.epair` | relu+relu all CPU | all-CPU segment (no npu/ artifact) |
| `npu_cpu_npu.epair` | abs→relu→abs | 3 alternating segments (boundary transfer) |
| `shared_input.epair` | mm(NPU), relu(CPU) sharing graph input x | multi-unit graph input |
| `non_adjacent.epair` | mm(NPU)→relu(CPU)→abs(NPU), unit0 output consumed by unit2 | non-adjacent cross-segment dependency |
| `fallback_source.epair` | mm(converter) + topk(source="") | ge_aot→CPU / ge_jit→NPU policy split |
| `empty_compute.epair` | no compute nodes | boundary scenario (0 units) |
| `weighted_mixed.epair` | contains real `data/weights/` entries + converter/CPU mixed nodes | SubgraphGraphBuilder weight Const; **weight-entry construction reuses** the existing implementation of `gen_annotated_mm_add()` (:363) (`p_weight`/`b_bias` + `_encode_*_tensor` helpers); only the "weights + partitioned mixed" combination is new |
| `auto_func.epair` | contains auto_functionalized_v2 nodes | CPU segment clones base arguments before expanding |
| `bounded_dynamic.epair` | all-converter + non-empty `range_constraints`, sym appearing only in tensor shapes, no sym scalar inputs | Not rejected at the entry; `input_shape` is passed through to BuildModel via `build_options_json` |
| `bad_no_model_json.epair` / `bad_missing_op_type.epair` / `bad_unknown_input_kind.epair` / `bad_json.epair` | error injection | PartitionError error codes |

**UT case table**:

| **Test category** | **Key test item** | **Test method** | **Case type** |
| ----------------- | ----------------- | --------------- | ------------- |
| Feature-partition | all_npu: 1 NpuSubgraph, all node_indices, empty boundary | assert units structure after Partition | UT |
| Feature-partition | mixed: 1 NpuSubgraph + 1 CpuSegment, precise boundary inputs/outputs (mm_1 appears in both directions) | structural assertion | UT |
| Feature-partition | npu_cpu_npu: 3 units alternating; unit0 output only goes to unit2 (non_adjacent rule) | structural assertion | UT |
| Feature-partition | shared_input: x appears in both units' inputs | structural assertion | UT |
| Feature-partition | fallback_source: policy=fallback_to_npu(false) → CPU segment; true → NPU segment | dual-policy assertion | UT |
| Feature-partition | graph_input/output_names come from placeholder/output nodes | compare with EP JSON | UT |
| Feature-partition | bad_*: four error injections each throw PartitionError with matching code and validation.ok==false | exception assertion | UT |
| Feature-partition | empty_compute: 0 units + graph input passthrough to graph output (legal) | structural assertion | UT |
| Feature-graph | weighted_mixed: SubgraphGraphBuilder output Graph's Data/Const/operator/NetOutput counts and types | ge stub graph traversal assertion | UT |
| Feature-graph | subgraph Data node dtype/shape match ParsedModel tensor meta | assertion | UT |
| Feature-graph | all-NPU fixture: subgraph Graph node set equivalent to existing GeGraphBuilder whole-graph Graph (regression anchor) | graph diff | UT |
| Feature-artifact | Om1ArtifactBuilder (stub): Build returns entries with entry_count==1, kind==kOm, logical_name==npu/subgraph_0.om, file_mode==0644 and bytes == stub-injected content; Build itself triggers Initialize/Finalize **0 times**; the archive contains npu/subgraph_0.om | stub ledger assertion | UT |
| Feature-session-discipline | GeOfflineSession: in the default mode CompileDeployable runs Initialize/Finalize exactly once each (also for the multi-subgraph npu_cpu_npu fixture — never paired per subgraph); reuse_existing_session=1 → 0 times | stub ledger assertion | UT |
| Feature-session-discipline | reuse_existing_session=1 with a non-empty global_options_json/external_weight_dir → INVALID_PARAM without entering partitioning | entry-check assertion | UT |
| Feature-option-layering | The Initialize ledger contains every key of global_options_json + ge.externalWeightDir and none of the build_options_json keys; the Initialize ledger contains ge.socVersion; the BuildModel ledger contains ge.exec.precision_mode and every key of build_options_json (e.g. input_shape/ge.externalWeight) and no global keys | stub ledger assertion | UT |
| Feature-option-layering | build_options_json / global_options_json not a JSON object or containing non-string values → INVALID_PARAM (not silently ignored) | entry-check assertion | UT |
| Feature-external-weight | the stub drops 2 weight files + meta.json into external_weight_dir: the archive contains 2 kExternalWeight entries (prefixed npu/subgraph_0/), does not contain meta.json, and the directory is cleared after the build; nothing remains for the next subgraph build | archive entry assertion | UT |
| Feature-external-builder | ModelArtifactBuilder: nm check shows no STL (std::string/std::vector) among exported symbols; TdArtifactOutput entries stay valid until the next Build; TdIsOm2ArtifactSupported agrees with the entry check | symbol/assertion | UT |
| Feature-C-ABI-bridge | epair_compiler_c / model_artifact_builder_c: ctypes create→call→destroy smoke test, LastError string non-empty (with stage and status-code name) | pytest (tests/python/) | UT |
| Feature-C-ABI-bridge | aot_runner_c: ctypes constructs TdAotTensorDesc → Run → output desc (addr/size/dtype/dims) read back; has_cpu_segment=true with libtorch_cpu unreachable → load fails with an install hint | pytest (tests/python/) | UT |
| Feature-Python-AOT | aot_compile: AotCompileOptions→TdCompileOptions mapping (dict→JSON); reuse_existing_session conflicting with global options → ValueError; output exists without overwrite → FileExistsError; status codes → exception mapping | pytest (runnable without CANN) | UT |
| Feature-Python-export | epair_save: default parameters produce output byte-identical to before the change (regression); output_format=aot output is byte-identical to aot_compile; origin + non-empty configs → ValueError; invalid output_format → ValueError; unknown configs key → TypeError | pytest (runnable without CANN) | UT |
| Feature-om-export | epair_save(output_format="om"): the all_npu fixture yields a directory (subgraph_0.om + artifacts_manifest.json, entries consistent with the files); mixed / fallback fixtures → NotImplementedError (hinting at aot, with FallbackCodegen host compilation not triggered); with reuse_existing_session=True the session bridge is called 0 times; with external_weight_dir enabled the directory contains the weight files, excludes meta.json, and is cleared after collection | stub ledger + directory assertion + pytest | UT |
| Feature-om-export | executorch_npu scenario: on-device artifacts of `epair_save(..., output_format="om")` are loaded and executed through ACL and match eager (FP32 error ≤ 1e-5); accuracy matches the artifacts of the existing `offline.py` pipeline | on-device ST | ST |
| Feature-Python-AOT | CANN-environment smoke test: ExportedProgram → aot_compile → load_epair → EpairRunner(...) output matches eager; annotated input to load_epair → ValueError; calling again after close via the with-statement raises | pytest (skipped without CANN) | UT |
| Feature-dynamic-dims | bounded_dynamic fixture: does not return UNIMPLEMENTED; the BuildModel ledger contains the caller-passed input_shape | entry-check + ledger assertion | UT |
| Feature-artifact | aclgrphBuildModel error injection: CompileDeployable returns FAILED and output does not exist | error-injection assertion | UT |
| Feature-codegen | CpuSegmentEmitter: mixed CPU segment generates `at::_ops::relu::call(h_mm_1);` | golden diff (golden/runner_mixed.cpp) | UT |
| Feature-codegen | GeAotOm1Emitter: generates LoadFromFile/GetDesc/ExecuteAsync call sequence | golden diff | UT |
| Feature-codegen | SyncEmitter: exactly one aclrtSynchronizeStream line after each device segment | golden diff + count assertion | UT |
| Feature-codegen | BoundaryTransfer: npu_cpu_npu golden contains D2H/H2D once each; Device→Device direct transfer has no copy call | golden diff | UT |
| Feature-codegen | auto_func: the CPU segment clones the write-aliased base argument into a named lvalue, expands the wrapped op call and binds the return value / updated base to the output (no `copy_` write-back) | generated-source string assertions + the generated code compiles with g++ + numeric comparison against ATen eager | UT |
| Feature-codegen | pure-NPU runner.cpp does not include ATen; ge_jit runner contains the torch_delegate_backend link declaration | text assertion | UT |
| Feature-packaging | EpairArchiveWriter: after CopyFrom the new archive entry set == (input − `data/weights/**` − `data/constants/**` − old manifest) ∪ {runner.so, `npu/**`, new manifest} (ge_aot); `data/**` is retained when backend=ge_jit; the manifest `inherits_weights` matches reality; `read_epair_manifest` reads the new manifest and `epair_load` raises ValueError for a ge_aot deployable | C++ assertion + pytest | UT |
| Feature-packaging | manifest: epair_kind/compile fields complete, build_id stable (same input compiled twice is identical) | JSON assertion | UT |
| Feature-packaging | Kind(): deployable→kDeployable; old annotated (no field)→kAnnotated; manifest missing→kAnnotated; runner.so present without the epair_kind field / unknown epair_kind value → kInvalidKind | assertion | UT |
| Feature-layout-version | the manifest records layout_version=1 and subgraphs[].files[] matches the actual entries; LoadEpair: layout_version=2 → INVALID_PARAM; a missing value is treated as 1; cann_build_version major-version mismatch → TDLOGW without blocking | manifest assertion + error injection | UT |
| Feature-layout-version | runtime_api_version one-directional check: equal to TD_AOT_ABI_VERSION → allowed; greater → INVALID_PARAM (with an upgrade hint); add an "old-version deployable still loads" case once the ABI is bumped | manifest assertion | UT |
| Feature-packaging | Python manifest compatibility: a deployable manifest (with epair_kind/compile) read by `read_epair_manifest` does not throw TypeError and old field values are correct; constructing `EpairManifest` from an old annotated manifest is unchanged; `epair_load` on a ge_aot deployable → ValueError (missing-weights hint); `layout_version=2` → ValueError whose message contains an upgrade hint (not TypeError) | pytest (tests/python/) | UT |
| Feature-RunnerCompiler | real g++ compiles golden runner.cpp → runner.so exists and exports the three TdAotModel* symbols (nm/dlsym check) | compile + dlsym | UT |
| Feature-RunnerCompiler | compiler path TD_RUNNER_CXX override takes effect; compile failure passes stderr through | env var + error injection | UT |
| Feature-RunnerCompiler | when a CPU segment is present the g++ command contains `-D_GLIBCXX_USE_CXX11_ABI=<value>`, and that value comes from a compile definition (consistent with the backend's own value) with no independent literal in the source | command-line assertion + source check | UT |
| Feature-td::aot | hand-written minimal runner.so fixture (compiled test source): LoadEpair→GetInfo→Run→Unload state machine passes fully | dl-driven assertion | UT |
| Feature-td::aot | annotated input LoadEpair → INVALID_PARAM; runner.so missing symbols → FAILED and temp dir cleaned | error-injection assertion | UT |
| Feature-td::aot | TdAotModelRun returns non-zero → Run maps it through a whitelist (2 → INVALID_PARAM, anything else → INTERNAL_ERROR; 4 is never passed through so it is not misreported as UNIMPLEMENTED); Run after Unload → INVALID_PARAM | state-machine assertion | UT |
| Feature-full-chain | CompileDeployable(stub): mixed fixture → deployable structure complete (entries/manifest/symbols); LoadEpair+Run again (stub runner) state machine passes | end-to-end assertion | UT |
| Feature-full-chain | model_format=om2 (GE capability missing) → UNIMPLEMENTED; sym scalar fixture → UNIMPLEMENTED | entry-validation assertion | UT |
| Feature-coexistence | deployable input to CompileDeployable → INVALID_PARAM | assertion | UT |
| Compatibility | existing regression: test_epair_model_loader / test_ge_graph_builder / all Python pytest pass unchanged | full CI | UT |
| Compatibility | common-component refactor regression: after fallback_codegen migrates to runner_compiler/temp_dir/dynlib, all test_fallback_codegen cases pass unchanged and `TORCH_DELEGATE_KEEP_ARTIFACTS` behavior is unchanged | full CI | UT |
| Compatibility | a ge_aot deployable fed to `EpairModelLoader` → construction fails and `GetInitStatus` identifies the missing weight entries (not silent, no crash); a ge_jit deployable runs whole-graph JIT successfully | stub end-to-end | UT |
| Compatibility | ge_jit path: fallback_source fixture CompileDeployable → runner Init rebuilds graph + AddGraph/CompileGraph stub ledger correct | stub ledger | UT |
| Memory | all new UTs pass under ASAN; cann_stub TearDown asserts model/stream/memory ledgers are zeroed | ASAN | UT |
| Accuracy | all_npu / mixed / npu_cpu_npu models: td::aot output vs torch eager element-wise error ≤ 1e-5 (FP32) | on-device ST | ST |
| Accuracy | ge_aot and ge_jit backends produce identical output | on-device ST | ST |
| Performance | all-NPU deployable execution time ≤ EpairModelLoader JIT steady-state time (excluding first compile) | on-device ST baseline | ST |
| Feature-cross | fallback node + ge_aot: CPU-segment result matches ge_jit in-graph result (accuracy-equivalence verification of the degradation strategy) | on-device ST | ST |
| Feature-cross | same process runs CompileDeployable (aclgrph path) then EpairModelLoader (GeSession path) without interference | on-device ST | ST |
| Feature-cross | while an external offline compile session is alive (aclgrphBuildInitialize + externalWeightDir already done), CompileDeployable(reuse_existing_session=1) in the same process succeeds and the external session can still build afterwards (GELib was not torn down) | on-device ST | ST |
| Feature-cross | while a GeSession is alive, CompileDeployable(reuse_existing_session=1) succeeds and the JIT path can still execute afterwards | on-device ST | ST |
| Feature-external-weight | external_weight_dir enabled: the deployable contains kExternalWeight entries, and on-device LoadEpair+Run accuracy matches the embedded-weights version (FP32 error ≤ 1e-5) | on-device ST | ST |

**ST example project**: add `examples/deployable_e2e/` (aligned with `examples/accuracy_compare` structure): `export_and_compile.py` (export + invoke compile tool) → `run_deployable.cc` (td::aot load/execute) → `compare.py` (compare with eager), chained by `run.sh`.

### Test Framework Design

Reuse the existing GTest + stub + pytest framework and the `build_test.sh` process (ASAN enabled by default); add a golden snapshot directory `tests/cpp/golden/` (line-by-line diff after formatting generated code; the formatter is fixed to the repository `clang-format` config to avoid whitespace noise); runner-compilation UT skips via `TD_RUNNER_CXX` in environments without g++ (`GTEST_SKIP`; CI enforces enabling).

## Acceptance Criteria

1. `all_npu` model: `export_to_epair → EpairCompiler::CompileDeployable(ge_aot/om)` produces deployable.epair containing `runner.so` and `npu/subgraph_0.om`; on-device `td::aot::LoadEpair/Run` output matches torch eager element-wise (FP32 error ≤ 1e-5)
2. `mixed` (NPU+CPU) model: CPU segment executes via `at::_ops`, cross-segment D2H/H2D boundary transfer is correct, end-to-end accuracy meets the bar; pure-NPU runner.so does not depend on libtorch (`ldd` assertion)
3. `npu_cpu_npu` alternating model: 3 units execute in topological order; `non_adjacent`/`shared_input` boundary semantics are correct
4. Fallback nodes (source==""): under ge_aot they go to the CPU segment and the degradation list is printed via `TDLOGW` at compile time; under ge_jit they enter the graph, and the two backends produce identical on-device output
5. The four partition error injections (missing model.json / missing op_type / unknown input kind / invalid json) all throw `PartitionError` with correct error codes and produce no output file
6. Stub full-chain UT (including the new ge_compiler stub and aclmdl extension) all pass; ASAN build has zero memory errors; cann_stub leak assertions all zeroed
7. Existing regression: all existing `EpairModelLoader` cases and all `tests/python/` pytest pass unchanged; old annotated.epair (no new fields) behavior unchanged; a ge_aot deployable contains no `data/weights/**` or `data/constants/**` (archive entry assertion; weights stored exactly once), and feeding it to the existing `EpairModelLoader` produces an explicit error rather than failing silently
8. Python manifest compatibility: `read_epair_manifest` reads a deployable manifest without throwing `TypeError` and old field semantics are unchanged; `epair_load` raises a `ValueError` with a missing-weights hint for a ge_aot deployable and behaves unchanged for annotated files; the annotated manifest produced by `export_to_epair` is byte-identical to before the change (no new fields written); a `layout_version` higher than the known version raises a `ValueError` with an upgrade hint
9. Common-component refactor regression: after `fallback_codegen` migrates to the `runner_compiler`/`temp_dir`/`dynlib` common components, all `test_fallback_codegen` cases and `TORCH_DELEGATE_KEEP_ARTIFACTS` behavior pass unchanged
10. OM2: `model_format=="om2"` returns `UNIMPLEMENTED` in environments lacking GE capability with explicit logs; once GE capability is ready, integrating per this document's consumer-side interface (dlsym `GertModelLoad/RunAsync/Unload`) requires no changes to the rest of torch_delegate
11. Zero modification to existing GE repository code (delivery check: GE repository diff is empty)
12. Artifact shape: the `ModelArtifactBuilder` external header (`model_artifact_builder.h`) is usable, `Build` returns entries (OM1 single entry, `kind==kOm`, `file_mode==0644`), the `nm` check shows no leaked STL symbols, and the `epair_compiler_c` / `model_artifact_builder_c` internal bridges can be called through ctypes
13. GE session discipline (stub ledger): `Om1ArtifactBuilder::Build` triggers Initialize/Finalize 0 times; `CompileDeployable` in the default mode runs each exactly once (also for multi-subgraph models); 0 times with `reuse_existing_session=1`, and a conflict with global options returns `INVALID_PARAM`; on-device ST verifies that an external offline session and a GeSession are not torn down in reuse mode
14. Option layering: `global_options_json` keys appear only in the Initialize ledger and `build_options_json` keys only in the BuildModel ledger; with `external_weight_dir` enabled the artifacts enter the archive as `kExternalWeight` entries (meta.json excluded) and load on a real device; build_id covers all option fields
15. Python export and AOT entry points: `epair_save(contents, f)` with default parameters produces output byte-identical to before the change; `epair_save(..., output_format="aot", configs=…)` is byte-identical to the `aot_compile` artifact, and the one-shot `ExportedProgram` → deployable.epair path works; `load_epair` returns an `EpairRunner` whose `__call__(torch.Tensor…)` output matches eager (FP32 error ≤ 1e-5); `has_cpu_segment=true` without libtorch fails **at load time**; the Python execution path of a pure-NPU model does not depend on libtorch
16. Backward compatibility: `compile.layout_version` and `subgraphs[].files[]` are written and match the actual entries; `LoadEpair` reports `INVALID_PARAM` for a higher `layout_version` and emits `TDLOGW` on a `cann_build_version` major-version mismatch; `Kind()` returns `kInvalidKind` for an archive containing `runner.so` without `epair_kind`; `runtime_api_version` is checked one-directionally (rejected only when higher than the runtime version)
17. executorch OM export: `epair_save(..., output_format="om")` produces `subgraph_0.om` (plus external weight files when enabled) and `artifacts_manifest.json` for a fully-NPU graph, and the on-device ACL load-and-execute accuracy meets the bar (FP32 error ≤ 1e-5); a graph with CPU segments / fallback → `UNIMPLEMENTED` without triggering FallbackCodegen host compilation; in the default mode session init/finalize run exactly once each and 0 times with `reuse_existing_session=True` (stub ledger); executorch_npu's existing `offline.py` pipeline can be replaced by it
