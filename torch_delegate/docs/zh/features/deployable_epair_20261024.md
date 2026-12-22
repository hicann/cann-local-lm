# TorchDelegate 切图、离线 OM/OM2 编译与 deployable.epair 生成执行 详细设计

## 简介

### 目的

本文档描述 TorchDelegate 后半段能力——**切图（EpairPartitioner）、编译后端 Emitter 框架、AOT 离线 OM/OM2 产物生成、异构代码生成（HeteroCodegen）、runner.so 编译、deployable.epair 打包（epair 模型打包）与加载执行**——的正式详细设计。目标读者为 TorchDelegate C++ 开发人员、GE 图编译器接口维护人员与测试设计人员。

本文档实现 [architecture.md](architecture.md) 中"四大模块概览"的模块 2（切图）、模块 3（编译后端）、模块 4（异构代码生成）全部未实现部分，以及"模块间数据流"第 (4)~(7) 步与"可部署 epair"格式。

### 范围

本文档涵盖：

> 实现范围说明（2026-12）：本迭代代码只实现 `ge_aot` / `om`（OM1）路径与 `output_format="origin"/"aot"/"om"`；`ge_jit` 与 OM2 生成侧为后续版本，`CompileDeployable` 对二者返回 `UNIMPLEMENTED`。下文涉及 `ge_jit` / OM2 的内容为目标态设计，对应验收项不在本迭代交付范围。同样未在本迭代实施、以代码为准的还有：① `fallback_codegen` 向 `RunnerCompiler` / `TempDir` / `DynLib` 的公共逻辑提取（`fallback_codegen.cc` 未改动，两者暂为并行实现）；② `IsOm2ArtifactSupported()` 的 `dlopen` 探测（当前恒返回 `false`）；③ `soc_version` 的环境 / 设备自动探测（默认空串，需调用方显式给出）；④ "存量 `csrc/backend/` 零修改"（为复用构图逻辑，`ge_graph_builder.cc`、`graph_build_utils.{h,cc}`、`epair_archive.{h,cc}` 做了等价上提 / 加固，存量整图行为不变）。

- 模块 2：`EpairPartitioner` 切图（`ParsedModel` → `PartitionedGraph`，NPU/CPU 分区 + 边界分析 + 格式校验）
- 模块 3：`IUnitEmitter` Emitter 框架（`CpuSegmentEmitter` / `GeAotEmitter` / `GeJitEmitter` / `SyncEmitter` / `EmitterFactory`）与边界传输规划（`BoundaryTransferPlanner`）
- 模块 3：NPU 子图离线编译（OM1：`aclgrphBuildModel`；OM2：模型 SO 消费侧完整实现、生成侧接口预留）。产物以**内存条目（entries）**返回：OM1 为单条目、OM2 为多条目，同一 `IModelArtifactBuilder` 抽象共用；该抽象经 `model_artifact_builder.h` 对外发布
- GE 离线编译会话（`aclgrphBuildInitialize/Finalize`）所有权：`CompileDeployable` 编排层独占一次配对；`reuse_existing_session=1` 时不触碰会话；`IModelArtifactBuilder::Build` 本身不持有会话
- 编译选项分层：进程级 `global_options` 与 per-model `build_options` 分离透传；外置权重目录 `external_weight_dir`（产物以 `kExternalWeight` 条目进入 archive）
- 模块 4：`HeteroCodegen`（`RunnerCodegen` 生成 runner.cpp → `RunnerCompiler` 编译 runner.so → `EpairArchiveWriter` 打包 deployable.epair）
- deployable.epair 归档格式与 manifest 扩展
- 部署侧运行时 `td::aot`（加载/执行/卸载 deployable.epair）与 runner.so 导出 C ABI（`TdAotModel*`，对齐 GE OM2 ABI 兼容规则）
- 对外编译入口 `td::EpairCompiler::CompileDeployable`
- Python 导出与 AOT 入口：`epair_save` 加法扩展 `output_format="origin"|"om"|"aot"` + `configs`（存量导出函数，统一导出入口，形态对齐 `torch_tensorrt.save` / AOTI `aoti_compile_and_package`）；新增 `torch_delegate/aot.py`：`aot_compile`（一步式便捷封装，对齐 AOTI `aot_compile`）、`load_epair` → `EpairRunner`（对齐 `aoti_load_package`，`torch.Tensor` 进出）、`is_om2_supported`；`read_epair_manifest` 只读元数据
- 完整测试样例（UT/ST）与 stub 扩展方案
- 与存量功能（`EpairModelLoader` 整图 JIT 路径、Python `export_to_epair`/`epair_save`/`epair_load`）的共存约束

本文档不涵盖：

- 非连续 NPU 子图合并（被 CPU 节点隔断的 NPU 段跨段合并，架构预留，本阶段不实现）
- `ascend_ir.source == ""` 的 fallback 节点在 **ge_aot** 路径下入图执行（`EagerExecuteOp` 为 host 回调算子，无法进入离线 OM；详见"功能需求 1"的角色归并规则，该类节点在 ge_aot 下归入 CPU 段）
- 动态 Shape 模型（用户输入含 **sym 标量输入**的 epair）的 AOT 编译，v1 不支持；存量 JIT 路径（0630 设计声明"适用"）不受影响。**有界动态 tensor 维度**（sym 仅出现在 shape 中）不在入口拦截范围，`input_shape` 由调用方经 `build_options_json` 透传；torch_delegate 侧自动生成（数据源 `ParsedTensorMeta::dynamic_dim_symbols` + `ParsedModel::FindRangeConstraint`，均已存在）列为后续优化
- `FileConstant` **图级**权重外置（`SubgraphGraphBuilder` 不生成 FileConstant 节点，权重仍以 Const 入图）。GE **编译期**权重外置可经选项启用：`build_options_json` 透传 `ge.externalWeight=1` + `TdCompileOptions.external_weight_dir`，GE 在编译时将 Const 落为外置文件，由编排层收集为 `kExternalWeight` 条目进入 archive（见功能需求 3）
- CPU/NPU 异步 overlap 执行（v1 采用"每个 Device Emitter 之后静态同步"策略，与 architecture.md 一致）
- 场景 5（`<<<...>>>` 算子）、`DelegateSession` 聚合入口、场景 E（基于 deployable 重新编译）
- executorch 等自有运行时对 `output_format="om"` 产物的**消费侧**（入 PTE/PTD、运行期加载执行）：由调用方自行实现，不在本设计范围；注意导出侧（`epair_save(..., output_format="om")` 本身）在范围内，见功能需求 8
- 面向 executorch 等自有运行时的 **OM 产物导出**（`epair_save(..., output_format="om")`）：复用 `EpairModelLoader` 降级与 `ModelArtifactBuilder`，只产 `ge::Graph → OM/权重` 产物目录 + `artifacts_manifest.json`，不产 runner.so / deployable.epair；替代 executorch_npu 自维护的 Python `ge.offline_compile` 封装
- 单个 deployable 内**混合 backend**（NPU 段 `ge_aot` + fallback 段 `ge_jit`）：`CompileOptions.backend` 为全局策略，v1 不支持；fallback 节点在 ge_aot 下一律 CPU 段、ge_jit 下一律 NPU 子图（见功能需求 1 Step 2）
- OM2 产物**生成侧**的 GE 能力实现（属 GE 仓范围；本文档定义消费侧完整接口与生成侧抽象，GE 交付后接入）
- **正式错误码体系**（0630 验收标准第 7 条遗留项）：本设计沿用 `td::Status` 整型 + `TDLOGE` 日志；错误码体系（码段划分、错误信息结构化）列为后续版本独立特性
- **DataDump / Profiling DFX 集成**（0630 验收标准第 5 条看护项）：本迭代不实现；挂载点已预留——OM2 执行路径的 `GertModelRunCallbacks`（执行前/后回调，见 `om2_model_api.h`）与 runner.so 的 `TdAotModelRun` 出入口为天然插桩点，后续 DFX 特性无需改动本设计的接口契约

---

# 总体概述

## 软件概述

### 项目介绍

TorchDelegate 当前版本（0630 v1）已实现：Python 侧 `export_to_epair` 导出**仅标注的 annotated.epair**，C++ 侧 `EpairModelLoader` 整图构建 GE Graph 并经 `GeSession` JIT 在线编译执行。该路径要求所有计算节点均可入图（`GeGraphBuilder::IsFullyOffloaded()`），且编译产物驻留内存、不可持久化、不可跨进程部署。

本设计补齐 architecture.md 定义的目标形态：C++ 侧完成**切图 → 子图构图 → 离线编译（OM/OM2）→ 异构代码生成 → runner.so → deployable.epair 打包**，部署侧通过 `td::aot` 运行时加载 deployable.epair 直接执行。对含 CPU 算子的模型（场景 3，存量路径直接报错的场景）提供 CPU 段执行能力。

### 产品环境介绍

本方案位于 TorchDelegate C++ 侧（`csrc/`），与下列组件交互：

```text
┌────────────────────────────────────────────────────────────────────┐
│  Python 侧（存量导出不改 + manifest 兼容小改）                       │
│  export_to_epair / epair_save ──► annotated.epair                   │
└──────────────────────────┬─────────────────────────────────────────┘
                           ▼
┌────────────────────────────────────────────────────────────────────┐
│  C++ 编译侧（本设计新增）                                            │
│  EpairCompiler::CompileDeployable                                   │
│    ├─ EpairPartitioner      切图 → PartitionedGraph                 │
│    ├─ SubgraphGraphBuilder  NpuSubgraph → ge::Graph（复用存量组件）  │
│    ├─ IModelArtifactBuilder ge::Graph → OM1(.om)/OM2(模型 SO)      │
│    ├─ RunnerCodegen         PartitionedGraph → runner.cpp           │
│    │    └─ Emitter 框架     CPU 段/设备段/同步/边界传输 代码生成      │
│    ├─ RunnerCompiler        runner.cpp → runner.so                  │
│    └─ EpairArchiveWriter    打包 → deployable.epair                 │
└──────────────────────────┬─────────────────────────────────────────┘
                           ▼
┌────────────────────────────────────────────────────────────────────┐
│  C++ 部署侧（本设计新增）                                            │
│  td::aot::LoadEpair / Run / Unload                                  │
│    └─ dlopen(runner.so) → TdAotModelCreate/Run/Destroy（C ABI）     │
│         ├─ OM1: aclmdlLoadFromMem + aclmdlExecuteAsync              │
│         ├─ OM2: dlopen(模型SO) + GertModelLoad/RunAsync（C ABI）    │
│         └─ ge_jit: GeSession::AddGraph/CompileGraph/Run…            │
└────────────────────────────────────────────────────────────────────┘
```

外部依赖（仅调用，**不修改 GE 仓任何存量代码**）：

| 组件 | 头文件 / 库 | 用途 |
|------|------------|------|
| GE 在线执行（存量已用） | `ge/ge_api_v2.h` → `libge_runner_v2.so` | ge_jit 路径 `GeSession` |
| GE 离线编译（新引入） | `ge/ge_ir_build.h` → `libge_compiler.so` | `aclgrphBuildInitialize/aclgrphBuildModel/aclgrphBuildFinalize` |
| ACL runtime（存量已用） | `acl/acl_rt.h` → `libascendcl.so` | stream/内存管理 |
| ACL 模型执行（新引入） | `acl/acl_mdl.h` → `libascendcl.so` | OM1 的 `aclmdlLoad*/aclmdlExecuteAsync/aclmdlUnload` |
| OM2 模型 C ABI（新引入） | `inc/framework/om2/model_api/om2_model_api.h` | OM2 模型 SO 的 `GertModelLoad/GertModelRunAsync/GertModelUnload`（executor 角色消费） |
| libtorch（存量已用） | `libtorch_cpu` | CPU 段 `at::_ops` 静态分发、`caffe2::serialize::PyTorchStreamWriter` |

## 软件功能

1. **切图**：读取 annotated.epair，按 `ascend_ir` 标注将计算节点分类为 NPU（converter）/ NPU（fallback）/ CPU 三种角色，按编译后端策略归并，连续段合并为 `NpuSubgraph` / `CpuSegment`，产出带拓扑顺序与边界信息的 `PartitionedGraph`
2. **子图构图**：将每个 `NpuSubgraph` 构建为独立 `ge::Graph`（复用存量 `GeWeightLoader`/`ConverterNodePlanner`/`FallbackNodePlanner`/`GraphBuildContext`）
3. **AOT 离线编译**：`ge::Graph` → 内存条目（`aclgrphBuildModel`；OM1 单条目 / OM2 多条目），由打包阶段统一写入 archive；OM2 生成侧接口预留；`ModelArtifactBuilder` 对外可用且不持有 GE 会话
4. **异构代码生成**：Emitter 框架按拓扑序生成 runner.cpp（CPU 段 ATen 调用、设备段模型执行调用、跨段边界 D2H/H2D 传输、每设备段后流同步）
5. **编译打包**：runner.cpp → runner.so；连同 OM 产物、更新后的 manifest 一起打包为 deployable.epair（继承输入 annotated.epair 的结构条目；权重/常量条目不再重复存储——已固化进 OM 或作为外置权重条目，ge_jit 除外）
6. **加载执行**：`td::aot::LoadEpair/Run/Unload` 独立运行时；runner.so 通过稳定 C ABI（`TdAotModel*`）执行；OM1/OM2/ge_jit 三种执行后端
7. **共存兼容**：存量 `EpairModelLoader` JIT 路径、annotated.epair 格式、Python 工具链行为完全不变
8. **编译选项与会话控制**：`global_options_json`（进程级，仅 Initialize）与 `build_options_json`（per-model，仅 BuildModel）分离；`external_weight_dir` 启用 GE 编译期权重外置；`reuse_existing_session` 允许嵌入已有 GE 会话的进程
9. **Python 导出与 AOT 入口**：`epair_save` 加法扩展 `output_format="origin"|"om"|"aot"` + `configs`（存量导出函数，统一导出入口；`om` 面向 executorch 等自有运行时，只产 OM 产物目录）；`aot_compile` 一步式便捷封装（`ExportedProgram` / `EpairContents` / `.epair` → deployable.epair）；`load_epair` → `EpairRunner`（`torch.Tensor` 进出，npu 输入零拷贝）；`read_epair_manifest` 只读元数据；选项对象 `AotCompileOptions` 单一来源，与 `TdCompileOptions` 一一对应

## 设计约束

- **不修改 GE 仓存量代码**：只调用 GE/ACL 既有 API；OM2 能力通过 `dlopen + dlsym` 符号探测，GE 老版本缺失该能力时明确报错（遵循 GE《OM2 SO 与 Executor C ABI 兼容规则》第 2 条的探测方式）
- **不修改 TorchDelegate 存量行为**：`csrc/backend/` 现有源文件与 `EpairModelLoader` 公开接口零改动；`GeGraphBuilder` 不改既有方法（子图构图走新增类 `SubgraphGraphBuilder`）；Python 侧允许四处增量——① `epair/schema.py` 的 `EpairManifest` 增加可选字段（`epair_kind`/`compile`，默认空）以容纳 deployable manifest（存量 `reader.py` 的 `EpairManifest(**json.loads(...))` 对未知字段会抛 `TypeError`，不改则 `epair_load` 无法读取 deployable），导出流程 `export_to_epair`/`epair_save` 与老 annotated 读取行为不变；② 新增模块 `torch_delegate/aot.py`（AOT 编译 / 加载入口，纯新增文件，不改任何既有函数）；③ `epair/reader.py`：`epair_load` 在构造 `EpairManifest` 前校验 `epair_kind` / `compile.layout_version` / ge_aot deployable 缺权重（纯前置检查，成功路径不变），并新增 `read_epair_manifest`（只读 manifest）；④ `api.py` 的 `epair_save` 增加 keyword-only 默认参数 `output_format` / `configs`（加法扩展，`origin` 路径字节级不变）
- **ABI 安全**：新增对外头遵循项目既有 ABI 约定（`const char*` 路径、PIMPL、无 `std::string`/`std::filesystem::path`/STL 容器跨边界）；runner.so 导出的 `TdAotModel*` C ABI 对齐 GE OM2 ABI 规则（`struct_size` 尾部扩展、显式 `abi_pad_N`、异常不跨边界、句柄不透明）
- **严格报错原则**：切图与编译全流程对非法输入一律 Error 并中止，不静默降级（沿用 `TD_ASSERT*`/`TDLOGE` 体系）
- **GE 离线会话纪律**：GE 语义为"`aclgrphBuildInitialize` 首次生效（GELib 已初始化时传入选项被忽略且返回成功）、`aclgrphBuildFinalize` 等价 `GELib::Finalize()`（拆除进程级 GELib，同进程 `GeSession`/外部离线会话一并失效）"。因此 init/finalize 只允许在 `CompileDeployable` 编排层经 RAII 成对出现一次；`IModelArtifactBuilder::Build` 及任何子模块不得调用；`reuse_existing_session=1` 时编排层亦跳过（与全局选项冲突时按严格报错原则拒绝）
- **组件规模/参数约束**：单函数 ≤ 50 行、参数 ≤ 5 个（超限先聚合）
- **测试 stub 纪律**：C++ UT 全部跑在 stub 上（`ge_runner_v2` stub 存量保留，新增 `libge_compiler` stub 与 `libascendcl` stub 扩展），遵循"一个 `.cc` 对应一个 `.so`"的 stub 文件命名规则；ASAN 强制开启
- **格式克制扩展**：deployable.epair 继承 annotated.epair 的 PT2 **结构**条目（`models/**`、`extra/**`、PT2 元数据），**不继承** `data/weights/**` 与 `data/constants/**`（权重已固化进 OM 或作为外置权重条目随 `npu/` 分发，再存一份只会让产物体积翻倍）；只新增顶层条目（`runner.so`、`npu/`）与 manifest 字段。仍是合法 PT2 zip，但 ge_aot deployable 不再能被 `torch.export.load` 完整加载（缺权重数据记录），元数据经 `read_epair_manifest` 读取

## 假设和依赖关系

- CANN ≥ 9.1.0（`GeSession` v2、`aclgrphBuildModel`、`aclmdlExecuteAsyncV2` 均已在该版本头文件中确认存在）
- **OM2 生成侧为外部依赖项**：GE 仓的 OM2 codegen（Graph → 模型 SO + 配套清单）交付前，`model_format="om2"` 在 `CompileDeployable` 入口报 `UNIMPLEMENTED` 并明确日志提示；消费侧（runner 内 `GertModel*` 调用序列）本文档完整设计，接口随 GE 交付即可接入
- 静态 Shape 模型：`ParsedModel` 的 sym int 值在导出时已全部固化（`sym_int_values_`），用户输入不含运行时 sym 标量
- CPU 段执行依赖部署侧存在 libtorch（`libtorch_cpu`）；**纯 NPU 模型（无 CPU 段）生成的 runner.so 不链接 libtorch，部署侧仅需 ACL runtime + GE 产物**
- 编译机存在系统 C++ 编译器（默认 `g++`，`TD_RUNNER_CXX` 环境变量可覆盖），且与部署机 ACL runtime ABI 兼容（CANN 小版本内保证）
- 同进程已存在 GE 初始化（`GeSession` JIT、TorchAir converter、外部离线编译会话等）时，调用方须置 `reuse_existing_session=1`，且接受 `global_options_json`/`external_weight_dir` 不生效（GE 首次生效语义，由最先初始化方决定）；仅使用 `ModelArtifactBuilder` 时会话完全由调用方持有

---

# 切图与 deployable 编译执行需求分析&设计

## 整体介绍

方案核心思路：把 Python 侧"只标注不决策"的 `ascend_ir` 标注，在 C++ 编译侧兑现为**可持久化的异构执行交付物**。编译侧新增一条与存量整图 JIT 路径平行的流水线：

```text
annotated.epair
  │ EpairPartitioner::Partition()                ← 模块 2（切图）
  ▼
PartitionedGraph（ExecutionUnit 拓扑序）
  │ RunnerCodegen（内部按 unit 分发 Emitter）      ← 模块 3 + 4
  │   ├─ NpuSubgraph → SubgraphGraphBuilder → ge::Graph
  │   │                → IModelArtifactBuilder（ge_aot: 内存条目，OM1 单条目/OM2 多条目；ge_jit: 无产物；不持有 GE 会话）
  │   │                → 生成模型加载/执行调用代码
  │   ├─ CpuSegment  → CpuSegmentEmitter 生成 at::_ops 调用代码
  │   ├─ 边界张量    → BoundaryTransferPlanner 生成 D2H/H2D/直传代码
  │   └─ 每设备段后  → SyncEmitter 生成 aclrtSynchronizeStream
  ▼
runner.cpp ──RunnerCompiler──► runner.so
  │ EpairArchiveWriter（继承输入 epair 结构条目（不含权重）+ npu/** 条目（.om / 外置权重 / OM2 文件）+ runner.so + manifest 更新）  ← 打包
  ▼
deployable.epair ──td::aot::LoadEpair──► RunnerHandle ──Run──► 输出
```

> 会话与归档的边界：`aclgrphBuildInitialize/Finalize` 由编排层 `GeOfflineSession` RAII 持有，包住整个 unit 循环（成功/失败路径均成对；`reuse_existing_session=1` 时为空操作）；`IModelArtifactBuilder::Build` 只调 `aclgrphBuildModel` 并返回内存条目，归档写入统一在打包阶段完成。

关键决策（与存量路径的关系）：

| 决策点 | 结论 | 理由 |
|--------|------|------|
| fallback 节点（`source==""`）在 ge_aot 下的归属 | **CPU 段** | FallbackCodegen 生成的是 `EagerExecuteOp` host 回调自定义算子，仅 GeSession 在线执行路径支持；ACL ModelManager 离线 OM 执行不支持 host 算子。CPU 段经 ATen 分发执行语义等价（functionalized 图保证无副作用冲突） |
| fallback 节点在 ge_jit 下的归属 | **NPU 子图** | 与存量整图路径行为一致，`FallbackNodePlanner` 直接复用 |
| ge_aot 是否默认 | 是，`model_format` 默认 `"om"` | 对齐 architecture.md 5.4 节"当前默认为 ge_aot" |
| deployable 是否继承 annotated 条目 | **只继承结构条目**（`models/**`、`extra/**`、PT2 元数据），不继承 `data/weights/**`、`data/constants/**`；ge_jit 例外（全量继承） | 权重经 `SubgraphGraphBuilder` 已固化为 Const 编进 OM，或作为 `kExternalWeight` 条目随 `npu/` 分发，archive 里再留一份 `data/weights` 纯属重复，LLM 场景体积直接翻倍。代价：ge_aot deployable 不再能被 `EpairModelLoader` 整图 JIT，场景 E 重编译需搭配原 annotated.epair；ge_jit 的 runner Init 要从 archive 重建图，必须保留权重 |
| runner.so ABI 形态 | 每模型一个 runner.so，导出 `TdAotModelCreate/Run/Destroy` 三个 C 符号 | 模型私有逻辑与通用 runtime（archive 解包、dlopen、生命周期）分层：通用逻辑只实现一次（`td::aot`），随 `libtorch_delegate_backend.so` 发布 |
| `IModelArtifactBuilder::Build` 是否持有 GE 会话 | **否**，仅 `aclgrphBuildModel`；init/finalize 上提到编排层一次配对 | `aclgrphBuildFinalize` 等价 `GELib::Finalize()`，会拆除同进程 `GeSession`/外部离线会话；按子图或按进程放在 builder 内都会让 builder 无法被嵌入已有会话的进程复用 |
| 产物形态 | entries 数组（`TdArtifactEntry`） | OM2 为多文件目录（`model.so`/`model_manifest.json`/`.bin`），OM1 只是 `entry_count==1` 的特例；单 buffer 一旦随 ABI 冻结，OM2 落地即破坏性变更 |
| 编译选项 | `global_options` 与 `build_options` 拆分 | 一个 map 同时喂 Initialize 与 BuildModel 语义不清；`struct_size` 机制允许尾部加字段、不允许改已有字段语义，v1 定清避免永久留两个相近 map |
| `output_format="om"` 是否复用 `CompileDeployable` | **否**，只到 `ModelArtifactBuilder::Build` | 调用方自有运行时，不要 runner.so / deployable.epair；复用降级、选项、会话与外置权重收集，差异只在不打包 |

**与 architecture.md 目标接口的映射**（本文档落地名 ↔ architecture.md 第 8 节规划名）：

| architecture.md 规划接口 | 本设计落地接口 | 差异说明 |
|--------------------------|---------------|---------|
| `EpairPartitioner::partition` | `EpairPartitioner::Partition(archive, policy, out)` | 大驼峰命名（AGENTS.md C++ 规范）；archive 由调用方持有；策略参数化 |
| `HeteroCodegen::emit / compile_and_package` | `HeteroCodegen::Emit / CompileAndPackage` | 语义一致；由 `EpairCompiler::CompileDeployable` 对外封装为一站式入口 |
| `load_runner(epair_path) → RunnerFn` | `td::aot::LoadEpair(path, &runner)` + `td::aot::Run` | `RunnerFn(std::function<at::Tensor>)` 形态依赖 libtorch；正式 ABI 采用 gert::Tensor + stream（部署侧零 torch 依赖），libtorch 便利封装可后续叠加 |
| `EmitterFactory`（`ge_aot`/`ge_jit`） | `EmitterFactory::CreateDevice` 按 `backend+model_format` 分派 `GeAotOm1Emitter/GeAotOm2Emitter/GeJitEmitter` | OM2 作为 ge_aot 的产物格式变体显式建模 |

**与 0630 总体设计（[overall_design_20260630.md](overall_design_20260630.md)）未实现项的覆盖对照**：

| 0630 未实现项（出处） | 本设计覆盖 | 状态 |
|----------------------|-----------|------|
| 图切分（"范围-不包含"） | 功能需求 1 | ✅ 覆盖 |
| CPU Fallback / CPU 段生成（"范围-不包含"、场景 3） | 功能需求 1 角色分类 + 功能需求 4 `CpuSegmentEmitter` | ✅ 覆盖 |
| 异构调度代码生成（HeteroCodegen + runner.so 打包） | 功能需求 4/5 | ✅ 覆盖 |
| 离线可部署 deployable.epair | 功能需求 5（打包）+ 功能需求 6（加载执行） | ✅ 覆盖 |
| 离线场景 atc/aclgrphBuildModel（交叉特性分析"不支持"） | 功能需求 3（OM1 完整实现；OM2 生成侧依赖 GE 交付） | ✅ 覆盖 |
| 错误码特性（验收标准第 7 条"暂不支持"） | 未覆盖，明确移出本迭代（见"范围-不涵盖"） | ❌ 后续版本 |
| DataDump / Profiling 看护（验收标准第 5 条） | 未覆盖，挂载点预留（见"范围-不涵盖"） | ❌ 后续版本 |
| 动态 Shape（交叉特性分析 JIT 侧"适用"） | JIT 路径保留不动；AOT 路径显式排除 | ⚠️ 边界明确化 |

## 功能需求

### 功能需求1：切图（EpairPartitioner）

1. 介绍

   读取 annotated.epair，将 EP JSON 解析为 `ParsedModel`（复用存量解析器），对每个计算节点做角色分类，按编译后端策略归并为执行段，产出带拓扑顺序、边界输入/输出与校验结果的 `PartitionedGraph`。切图**不加载权重数值、不调用 GE API**，可在无 NPU 环境独立运行（如 CI 格式校验）。

2. 输入

   - annotated.epair 归档（`EpairArchive`，需含 `models/model.json`）
   - `PartitionPolicy`（由 `CompileOptions.backend` 推导，见"处理"）

3. 处理

   **Step 1 节点角色分类**（`NodeTargetClassifier`，规则表）：

   | EP JSON 节点特征 | NodeRole | 说明 |
   |------------------|----------|------|
   | `ascend_ir.source == "converter"` 且 `ops` 非空且每个 op 含 `name`/`type` | `kNpuConverter` | converter 转换成功节点 |
   | `ascend_ir.source == ""`（`ops` 为 attr stub） | `kNpuFallback` | FallbackCodegen 目标节点 |
   | 无 `ascend_ir` 字段 | `kCpu` | 场景 3 CPU 算子 |
   | `placeholder` / `output` op | `kPlaceholder` / `kOutput` | 不进入任何 ExecutionUnit，提取为图输入/输出名 |

   严格校验（Error 级 `ValidationIssue`，沿用旧 fixtures 规格命名错误码）：`ascend_ir.source == "converter"` 且 `ops` 非空但没有任何带 `name`/`type` 的 op → `MISSING_OP_TYPE`（`ops` 为空是 TorchAir symsize 优化产生的合法 NoOp 节点，归类为 NPU 并走 `PlanNoOp` 别名透传，不报错）；`ascend_ir.source` 既不是 `converter` 也不是空串 → `MISSING_OP_TYPE`；CPU 段消费 `Parameter` / `Buffer` / `TensorConstant` / `ConstantInput` → `CPU_SEGMENT_WEIGHT_INPUT`（ge_aot deployable 不携带权重）；NPU 子图的边界输入不是带元数据的张量（如跨段传递的内部 `SymInt`）→ `UNSUPPORTED_BOUNDARY_VALUE`；图中没有计算节点 → `EMPTY_GRAPH`（Warning）；JSON 反序列化失败 → `INVALID_MODEL_JSON`；`models/model.json` 缺失 → `MISSING_MODEL_JSON`。

   **Step 2 角色归并**（`PartitionPolicy`）：

   | backend | kNpuConverter | kNpuFallback | kCpu |
   |---------|---------------|--------------|------|
   | `ge_aot`（默认） | NPU 段 | **CPU 段**（host 回调算子无法进离线 OM） | CPU 段 |
   | `ge_jit` | NPU 段 | NPU 段（复用存量 FallbackCodegen） | CPU 段 |

   **Step 3 连续段合并**：按 `ParsedModel::Nodes()` 原始顺序扫描，角色归并后同为 NPU 类的连续节点合并为一个 `NpuSubgraph`，同为 CPU 类的连续节点合并为一个 `CpuSegment`。不做跨段合并（非连续 NPU 合并明确不实现）。

   **Step 4 边界分析**（producer map 算法）：

   1. 构建全局 producer map：`tensor_name → (unit_index, node_name)`，来自每个节点的 `outputs[].tensor_name`
   2. 对每个 unit，遍历其节点的 `fx_input_tensor_names`（tensor 类输入）：producer 属于其他 unit → 计入本 unit 的 `inputs`；producer 属于本 unit → 段内边，不出现在边界
   3. 对每个 unit 的每条输出：被其他 unit 消费 **或** 是 `graph_output_names` 成员 → 计入本 unit 的 `outputs`
   4. 图输入（placeholder 名）被多个 unit 消费 → 计入每个消费 unit 的 `inputs`（`shared_input` 场景）

   **Step 5 组装**：`graph_input_names` / `graph_output_names` 从 placeholder/output 节点提取（不依赖 EP JSON 顶层 `graph.inputs/outputs` 字段，规避版本间结构差异）；所有 unit 按 `ParsedModel::Nodes()` 顺序保持拓扑序。

   **Step 6 校验输出**：`ValidationResult` 聚合全部 Issue；存在 Error 时 `Partition()` 抛出 `PartitionError`（携带 `ValidationResult`），不返回部分结果。

4. 输出

   - `PartitionedGraph`：`ExecutionUnit` 拓扑序列 + 边界信息 + 图输入/输出名 + `archive_path`
   - 存在 Error 时抛 `PartitionError`

### 功能需求2：NPU 子图构图（SubgraphGraphBuilder）

1. 介绍

   为每个 `NpuSubgraph` 构建独立 `ge::Graph`：子图边界输入建 Data 节点，子图内消费的权重/常量 placeholder 建 Const 节点（复用 `GeWeightLoader`），节点规划复用存量 `ConverterNodePlanner` / `FallbackNodePlanner`，最后执行与整图相同的 `NormalizeGraph`（desc 默认值与 ascend_ir 布局信息）。SymPack 合并优化已下线，子图路径不再有 Optimize 阶段。**不修改 `GeGraphBuilder` 存量类**，新增平行类。

2. 输入

   - `EpairArchive &archive`（权重数据源）
   - `ParsedModel &model`（已解析）
   - `const ExecutionUnit &unit`（NpuSubgraph：node 索引集 + 边界 inputs/outputs）

3. 处理

   复用 `GeGraphBuilder::Build()` 的六阶段骨架，差异点：

   | 阶段 | 整图路径（存量） | 子图路径（本设计） |
   |------|----------------|-------------------|
   | PreparePlaceholders | 全部图输入 | 仅两类：① 子图边界输入（`unit.inputs` 中 producer 为图输入或外部 unit 的 tensor）→ Data 节点，shape/dtype 取 `ParsedModel::FindTensorMeta`；② 子图内节点消费的 Parameter/Buffer/TensorConstant placeholder → `GeWeightLoader` 读权重建 Const |
   | PlanNodes | 全部节点 | 仅 `unit.node_indices` 中的节点 |
   | FinalizeGraph | 全部图输出 | 仅 `unit.outputs` 对应的 producer 输出 → `SetOutputs`，顺序按 `unit.outputs` |
   | NormalizeGraph | desc 默认值 + ascend_ir 布局信息 | 同样调用（与整图骨架一致；SymPack 合并优化已下线，不再有 `GeGraphOptimizer` 阶段） |

   权重 placeholder 去重：多个子图消费同一权重时，各自独立建 Const（权重内嵌各子图 OM；体积优化列为后续 FileConstant 工作）。

4. 输出

   - `std::shared_ptr<ge::Graph>`（子图 GE 图）

### 功能需求3：AOT 离线编译与 OM/OM2 产物（IModelArtifactBuilder）

1. 介绍

   将 `ge::Graph` 编译为可持久化产物，以**内存条目**返回（不直接写 archive，归档写入由功能需求 5 的打包阶段统一完成）。抽象 `IModelArtifactBuilder` 接口，提供 OM1（标准离线模型字节流，单条目）实现与 OM2（模型 SO，多条目）实现挂点，两种格式共用同一产物形态。**`Build` 不持有 GE 会话**：只调用 `aclgrphBuildModel`，不调用 `aclgrphBuildInitialize/Finalize`。

2. 输入

   - `ge::Graph &graph`（来自功能需求 2）
   - `const CompileOptions &opts`（仅消费 per-model 部分：`soc_version`、`precision_mode`、`build_options`）
   - 子图名（如 `subgraph_0`）
   - **不包含** `EpairArchiveWriter`（输出目标是内存，归档由调用方决定）；**不包含** GE 会话（由编排层或调用方持有，见"处理"）

3. 处理

   **会话纪律（编排层，`HeteroCodegen` 持有 `GeOfflineSession` RAII）**：

   ```text
   reuse_existing_session == 0（默认）：Acquire → ge::aclgrphBuildInitialize(global_options)
       global_options 来自 global_options_json + external_weight_dir（→ ge.externalWeightDir）
   reuse_existing_session == 1：Acquire / Release 均为空操作（调用方保证 GE 已初始化）
   整个 unit 循环结束（含失败路径）：Release → ge::aclgrphBuildFinalize()
   ```

   依据 GE 语义：`aclgrphBuildInitialize` 在 GELib 已初始化时跳过初始化、传入选项被忽略但返回成功（首次生效）；`aclgrphBuildFinalize` 等价 `GELib::Finalize()`，会拆除进程级 GELib。因此 init/finalize 不得下沉到 `Build`，且 `reuse_existing_session=1` 与 `global_options_json`/`external_weight_dir` 同时出现时按严格报错原则返回 `INVALID_PARAM`（选项必然不生效）。

   **OM1 实现（`Om1ArtifactBuilder`，v1 默认）**：

   ```text
   每个子图（Build 内无 init/finalize）：
     build_options = { ge.exec.precision_mode }   // SoC 版本不是 per-model 选项，经 Initialize 的 ge.socVersion 生效 ∪ opts.build_options
       // opts.build_options 来自 build_options_json：input_shape / ge.externalWeight / ge.exec.precision_mode_v2 …
     ge::ModelBufferData buffer;
     ge::aclgrphBuildModel(graph, build_options, buffer);
     拷贝一次 out.push_back({ "npu/subgraph_N.om", kOm, 0644, buffer.data, buffer.length });
       // ModelBufferData::data 为 shared_ptr，拷贝后 builder 自持，调用方无需关心 GE 生命周期
   ```

   **外置权重收集（`ExternalWeightCollector`，仅 `external_weight_dir` 非空时；编排层与 `output_format="om"` 桥共用同一实现）**：每次 `Build` 返回后扫描 `external_weight_dir`，新增文件逐个追加为 `{ "npu/subgraph_N/<file>", kExternalWeight, 0644, bytes }` 条目；跳过 GE 的宿主侧记账文件 `meta.json`（非权重载荷）；扫描后清空目录，避免失败构建残留污染下一子图。

   任一子图编译失败 → `CompileDeployable` 整体失败、经 RAII `Finalize`（reuse 模式为空操作）并删除半成品输出文件（不留损坏的 deployable）。

   **OM2 实现（`Om2ArtifactBuilder`，依赖 GE 侧能力交付）**：

   - 产物形态（多条目）：`npu/subgraph_N/model.so`（`kModelSo`，`file_mode=0755`，导出 `GertModelLoad/GertModelRunAsync/GertModelRun/GertModelUnload` C 符号）+ `npu/subgraph_N/model_manifest.json`（`kManifest`，GE 生成侧配套清单：bin 文件列表、常量布局、ABI 版本等）+ N 个 `npu/subgraph_N/*.bin`（`kBin`）；条目数由 GE 生成侧决定，接口不变
   - 生成侧调用 GE OM2 codegen（外部依赖项，接口形态以 GE 交付为准）；未交付时 `CompileDeployable` 对 `model_format=="om2"` 返回 `UNIMPLEMENTED`；对外提供 `td::IsOm2ArtifactSupported()` 能力查询，判据与内部 `dlsym` 探测一致，供调用方在编译开始前决策而非在产物阶段失败
   - **消费侧（runner 内执行序列）本文档完整设计**，见功能需求 4 的 OM2 执行代码生成

4. 输出

   - `ArtifactEntries`（内存条目数组）：OM1 为 `entry_count==1, kind==kOm`，OM2 为多条目；启用外置权重时追加 `kExternalWeight` 条目。条目有效期为下一次 `Build` 或 builder 析构前
   - 打包阶段按 `logical_name` 逐条 `WriteRecord` 进 archive：`npu/subgraph_N.om`（OM1）或 `npu/subgraph_N/**`（OM2 / 外置权重）
   - 子图产物清单（名称/路径/格式），写入 deployable manifest 的 `compile.subgraphs`

### 功能需求4：Emitter 框架与异构代码生成

1. 介绍

   `RunnerCodegen` 遍历 `PartitionedGraph`，经 `EmitterFactory` 为每个 ExecutionUnit 创建 Emitter 并按拓扑序 `emit()` 生成 runner.cpp 片段；`BoundaryTransferPlanner` 负责跨段张量的类型转换与搬运代码；`SyncEmitter` 在每个设备段后插入流同步。

2. 输入

   - `PartitionedGraph`、`CompileOptions`、`EpairArchiveWriter &out_archive`（由 `HeteroCodegen` 持有，统一写入编译产物；Emitter 本身不写 archive）

3. 处理

   **3a. Emitter 接口与工厂**：

   ```cpp
   // csrc/codegen/emitter.h
    struct CompileOptions {
      std::string backend = "ge_aot";        // "ge_aot" | "ge_jit"
      std::string model_format = "om";       // "om" | "om2"（仅 ge_aot）
      std::string soc_version;               // 默认从 ASCEND_HOME_PATH/当前设备探测
      std::string precision_mode = "allow_fp32_to_fp16";
      std::map<std::string, std::string> global_options;  // 仅进 aclgrphBuildInitialize（进程级，首次生效）
      std::map<std::string, std::string> build_options;   // 仅进 aclgrphBuildModel（per-model）
      std::string external_weight_dir;       // 非空 → global_options["ge.externalWeightDir"]，并启用外置权重收集
      bool reuse_existing_session = false;   // true → 不调用 aclgrphBuildInitialize/Finalize
      bool keep_intermediates = false;       // 保留 runner.cpp 等中间产物（调试）
    };

   class CodeWriter { /* indent()/dedent()/writeln()/write()/str() */ };

   // tensor 名 → 生成代码中的变量绑定
   struct RunnerVar { std::string var; enum class Space { kDevice, kHost } space; };
   using TensorVarMap = std::map<std::string, RunnerVar>;

   class IUnitEmitter {
    public:
     virtual ~IUnitEmitter() = default;
     virtual void Emit(CodeWriter &w, TensorVarMap &vars, const EmitContext &ctx) = 0;
   };
   // EmitContext 聚合：CompileOptions、ArchiveCodegenContext、ParsedModel、unit 引用

   class EmitterFactory {
    public:
     static std::unique_ptr<IUnitEmitter> CreateCpu(const CpuSegment &seg, const ParsedModel &model);
     static std::unique_ptr<IUnitEmitter> CreateDevice(const NpuSubgraph &sg, const CompileOptions &opts);
     // CreateDevice: backend=="ge_aot" && model_format=="om"  → GeAotOm1Emitter
     //              backend=="ge_aot" && model_format=="om2"  → GeAotOm2Emitter
     //              backend=="ge_jit"                          → GeJitEmitter
   };
   ```

   **3b. CpuSegmentEmitter**（CPU 段代码生成，对齐 AOTI `CppWrapperCpu` 模式）：

   对段内每个节点按 target 生成代码，变量类型为 `at::Tensor`（Space::kHost）：

   | target 形态 | 生成代码 |
   |-------------|---------|
   | `aten::<op>.<overload>`（overload 为 `default`） | `auto v_N = at::_ops::<op>::call(args...);` |
   | `aten::<op>.<overload>`（非 default） | `auto v_N = at::_ops::<op>_<overload>::call(args...);` |
   | `torch.ops.higher_order.auto_functionalized_v2` | 按 `effective_schema_target` 展开为 `at::_ops::<wrapped>::call(args...)`；对 schema 中带写别名的 base 入参先 `.clone()` 再传入，不回写原图变量（保持 auto_functionalized_v2 的纯函数语义，避免污染其他 unit 消费的原始张量） |
   | 无法解析的 target | Error：`UNSUPPORTED_CPU_TARGET`（严格报错） |

   - tensor 类实参 → 从 `TensorVarMap` 取变量；标量实参（`as_int`/`as_float`/`as_bool`/`as_string` 及其列表形式）→ 按 schema 参数类型生成 C++ 字面量（`int64_t(...)` / 浮点字面量 / `at::Scalar(...)` / `std::string(...)` / 花括号列表）；tensor list 实参 → `std::vector<at::Tensor>{...}`
   - 实参按 schema 参数名对齐；EP JSON 省略的带默认值参数从 `c10::FunctionSchema` 的默认值物化（`at::_ops::call` 需要全量实参），无法物化的默认值类型按 `UNIMPLEMENTED` 报错
   - 多输出算子按 `std::get<i>` / 列表下标绑定到各 FX 输出张量；仅支持 `aten::` 命名空间（其他命名空间没有 `at::_ops` 符号）
   - 段内节点输出变量名规则：`v_<fx_tensor_name 的合法化>`（`-`/`.` 替换为 `_`），保证与 `TensorVarMap` 键一致

   **3c. GeAotOm1Emitter**（OM1 设备段）：

   ```text
    Emit() 内部：
      1. 生成执行代码（见下方生成示例）；产物条目名固定为 npu/subgraph_N.om
    （构图与 Om1ArtifactBuilder::Build 在 HeteroCodegen 的 unit 循环内完成，
      Build 只返回内存条目，归档写入由 HeteroCodegen 统一完成）  ← 功能需求 2/3
   ```

   生成的 runner 代码模式（OM1，Init 加载 + Run 执行分离）：

   ```cpp
   // ---- Init 段（TdAotModelCreate 内）----
   uint32_t mid_0 = 0;
   TD_ACL_CHECK(aclmdlLoadFromFile(art + "/npu/subgraph_0.om", &mid_0));
   desc_0 = aclmdlCreateDesc();
   TD_ACL_CHECK(aclmdlGetDesc(desc_0, mid_0));
   // ---- Run 段（TdAotModelRun 内，输入 v_x0 为 gert::Tensor*）----
   // 输入 dataset：复用调用方输入 device 地址，零拷贝
   aclmdlDataset *in_0 = aclmdlCreateDataset();
   aclDataBuffer *b_0_0 = aclCreateDataBuffer(v_x0.GetAddr(), v_x0.GetSize());
   TD_ACL_CHECK(aclmdlAddDatasetBuffer(in_0, b_0_0));
   // 输出 dataset：按 aclmdlDesc 查询的 size 从 DeviceBufferPool 分配
   aclmdlDataset *out_0 = aclmdlCreateDataset();
   void *o_0_0 = pool.Malloc(aclmdlGetOutputSizeByIndex(desc_0, 0));
   TD_ACL_CHECK(aclmdlAddDatasetBuffer(out_0, aclCreateDataBuffer(o_0_0, aclmdlGetOutputSizeByIndex(desc_0, 0))));
   TD_ACL_CHECK(aclmdlExecuteAsync(mid_0, in_0, out_0, stream));
   // dataset/buffer 释放（aclDestroyDataBuffer/aclmdlDestroyDataset）
   // 输出包装：gert::Tensor(kOnDeviceHbm, o_0_0, shape/dtype 来自 aclmdlDesc)
   ```

   运行时 sym 标量输入已在 `CompileDeployable` 入口拦截（返回 `UNIMPLEMENTED`），子图不会出现 host 标量打包，runner 无需生成标量聚合代码。

   **3d. GeAotOm2Emitter**（OM2 设备段）：

   ```text
   Emit() 内部：
     1. SubgraphGraphBuilder 构图
     2. Om2ArtifactBuilder 生成 npu/subgraph_N/model.so + model_manifest.json（GE 能力就绪时）
     3. 生成执行代码（dlopen + GertModel* C ABI，消费侧完整设计）：
   ```

   ```cpp
   // ---- Init 段 ----
   void *so_0 = dlopen((art + "/npu/subgraph_0/model.so").c_str(), RTLD_NOW | RTLD_LOCAL);
   TD_ASSERT(so_0 != nullptr, "dlopen om2 model so failed: %s", dlerror());
   auto *load_0 = (GertModelLoadFn)dlsym(so_0, "GertModelLoad");
   auto *run_0  = (GertModelRunAsyncFn)dlsym(so_0, "GertModelRunAsync");
   auto *unload_0 = (GertModelUnloadFn)dlsym(so_0, "GertModelUnload");
   TD_ASSERT(load_0 && run_0 && unload_0, "om2 model so missing GertModel* symbols");
   // 按 model_manifest.json 填充 GertModelLoadConfig（bin_files/constants/…，字段对齐 GE 交付的清单格式）
   GertModelLoadConfig cfg_0{}; cfg_0.struct_size = sizeof(cfg_0); /* …bin 数据来自清单… */
   GertModelLoadOutput lo_0{sizeof(lo_0)};
   TD_CHECK(load_0(&cfg_0, &h_0, &lo_0) == 0, "GertModelLoad failed");
   // ---- Run 段 ----
   GertModelRunConfig rc_0{}; rc_0.struct_size = sizeof(rc_0);
   rc_0.input_count = n; rc_0.input_data = /* gert::Tensor* 数组 */;
   rc_0.output_count = m; rc_0.output_data = pool.NewOutputTensors(/* 按清单 desc */);
   TD_CHECK(run_0(h_0, (aclrtStream)stream, &rc_0, nullptr) == 0, "GertModelRunAsync failed");
   // ---- Destroy 段 ----
   GertModelUnloadConfig uc_0{sizeof(uc_0)};
   (void)unload_0(h_0, &uc_0, nullptr); (void)dlclose(so_0);
   ```

   遵循 GE《OM2 SO 与 Executor C ABI 兼容规则》：所有跨边界结构体 `struct_size` 显式初始化；不跨边界抛异常；`GertModelHandle` 为不透明句柄。

   **3e. GeJitEmitter**（ge_jit 设备段，无持久化产物）：

   ```text
   Emit() 内部不编译；生成代码：
     Init 段：SubgraphGraphBuilder（链接 torch_delegate_backend，从 art 目录读取继承的
              models/model.json + data/weights 重建子图）→ session_->AddGraph/CompileGraph
     Run 段：session_->RunGraphWithStreamAsync(graph_id, stream, inputs, outputs)
     Destroy 段：GeSession 析构
   部署侧依赖：libge_runner_v2.so + libtorch_delegate_backend.so + libtorch
   ```

   **3f. SyncEmitter**：每个设备段 Emit 完成后，向 writer 输出一行 `TD_ACL_CHECK(aclrtSynchronizeStream((aclrtStream)stream));`。静态插入，不在 PartitionedGraph 中建模（对齐 architecture.md 数据流第 (5) 步）。跨段依赖正确性论证：CPU 段消费设备段输出前必须完成 D2H，而 D2H 使用同步拷贝（见 3g），前置的 `aclrtSynchronizeStream` 保证设备段已写完输出。

   **3g. BoundaryTransferPlanner**（跨段张量传输）：

   对每个边界张量按（生产者空间 → 消费者空间）生成传输代码：

   | 生产者 → 消费者 | 生成代码 | 说明 |
   |----------------|---------|------|
   | Device → Device（不同子图） | `gert::Tensor v_b = v_a;`（浅拷贝句柄） | 同 stream 顺序保证依赖 |
   | Device → Host | `at::Tensor v_b = pool.D2H(v_a);`（`aclrtMemcpy` 同步 + `at::from_blob` 持有 host buffer） | pool 管理 host 生命周期 |
   | Host → Device | `gert::Tensor v_b = pool.H2D(v_a);`（`aclrtMalloc` + `aclrtMemcpy`） | pool 管理设备内存 |
   | Host → Host | `at::Tensor v_b = v_a;` | — |

   - 图输入（调用方传入的 device 侧 `gert::Tensor`）→ 直接作为 Space::kDevice 变量注入 `TensorVarMap`
   - 图输出：产出变量为 Host 时生成 `pool.H2D(...)` 回 device；输出 `gert::Tensor` 底层内存由 runner 的 `DeviceBufferPool` 拥有，`TdAotModelDestroy` 统一 `aclrtFree`（生命周期语义写入 `td_runner_api.h` 注释）
   - `DeviceBufferPool` 生成代码为固定辅助函数（`RunnerCodegen` 注入 runner.cpp 头部，非模板库依赖）

   **3h. RunnerCodegen 组装 runner.cpp**：

   ```text
   runner.cpp 结构（AUTO-GENERATED by TorchDelegate HeteroCodegen）：
   ├── 固定头：td_runner_api.h、acl/acl_rt.h、exe_graph/runtime/tensor.h、dlfcn.h
   │          （仅含 CPU 段时追加：ATen/ATenOps 头）
   │          （仅 ge_jit 时追加：ge/ge_api_v2.h + torch_delegate 子图构建声明）
   ├── DeviceBufferPool / TD_ACL_CHECK / 错误字符串辅助（固定代码块）
   ├── 每个 NpuSubgraph：模型句柄全局变量（mid_N / so_N+h_N / session+graph_id_N）
   └── extern "C" { TdAotModelCreate / TdAotModelRun / TdAotModelDestroy }
        Create：逐子图 Load（按 3c/3d/3e Init 段）→ 填 TdAotModelInfo
        Run：模型输入映射 → 按拓扑序逐 unit 执行段代码（含边界传输）→ 收集图输出
        Destroy：逆序释放（模型 Unload → pool.Free）
   ```

4. 输出

   - runner.cpp 文本（写入 `CodegenOptions.output_dir`，`keep_intermediates` 控制保留）
   - out_archive 中新增的 `npu/*` 编译产物条目

### 功能需求5：Runner 编译与 deployable.epair 打包（HeteroCodegen + EpairArchiveWriter）

1. 介绍

   `RunnerCompiler` 调用系统编译器把 runner.cpp 编译为 runner.so；`EpairArchiveWriter` 以"继承输入 annotated.epair 结构条目（`backend=="ge_jit"` 时额外继承权重条目）+ 追加新条目"的方式打包 deployable.epair，并更新 manifest。

2. 输入

   - runner.cpp 文本、`CompileOptions`、输入 annotated.epair 路径、输出路径

3. 处理

   **3a. RunnerCompiler**：

   ```text
   CXX = getenv("TD_RUNNER_CXX", "g++")
   基础 flags：-std=c++17 -O2 -fPIC -shared -Wall -Wextra
              -I<ASCEND_HOME_PATH>/include -I<td_runner_api.h 发布目录>
   按需 flags：
     含 CPU 段 → -I<Torch include> -L<Torch lib> -ltorch -ltorch_cpu -lc10
                  + -D_GLIBCXX_USE_CXX11_ABI=<与部署侧 libtorch 一致，从编译环境探测>
     ge_jit    → -L<部署目录> -ltorch_delegate_backend -lge_runner_v2
   产物校验：编译退出码非 0 → Error（透传编译器 stderr）；产物缺失/为空 → Error
   ```

   **CXX11 ABI 必须单源**：`-D_GLIBCXX_USE_CXX11_ABI` 的取值不得在 `runner_compiler.cc` 里独立硬编码，须与 `torch_delegate_backend` 自身编译时的取值同源（经编译定义注入 `CompileOptions`，再传给 g++），并遵循 `constraints/cxx11_abi_compatibility.md`。两处各自硬编码一旦漂移，含 CPU 段的 runner.so 在部署机 `dlopen` 时才以 undefined symbol 暴露，且错误信息不指向根因。

   > **存量代码复用**：编译器调用能力**已存在**于 `csrc/fallback_codegen/fallback_codegen.cc`（`BuildGccCommandFromPaths`:1482-1530 组装 g++ 命令行、`CompileWithGcc`:1548-1563 popen 执行 + stderr 捕获、`LogLongError`:1532-1546 超长错误分块透传）。RunnerCompiler 应**重构提取**该逻辑为公共组件（`csrc/common/` 或 `csrc/codegen/`），并增量补齐：`TD_RUNNER_CXX` 环境变量覆盖（存量版固定 `g++`）、`-Wall -Wextra` 严格告警、按需 flags 组装；重构后 `fallback_codegen` 改为调用公共组件，`test_fallback_codegen` 全量回归。对应的临时目录管理与 dlopen 封装同样从存量代码提取，见"对子模块的修改"。

   **3b. EpairArchiveWriter**（新增 `csrc/common/epair_archive_writer.h/.cc`，封装 `caffe2::serialize::PyTorchStreamWriter`，与 Python 侧 `PT2ArchiveWriter` 同底层格式）：

   ```text
   Open(output_path)
   CopyFrom(EpairArchiveReader &in)：逐条 ListRecords() → 按过滤规则跳过 → ReadRecord() → WriteRecord()
     固定跳过：旧 manifest（由 WriteManifest 重写）、writer 自管的 PT2 元数据
     ge_aot 额外跳过：data/weights/**、data/constants/**（权重已在 .om / 外置权重条目中，不存两份）
   WriteRecord(name, data, size)
   WriteManifest(json)     // extra/epair_manifest.json
   Finish()                // 写 zip 结束记录（对齐 PyTorchStreamWriter 收尾语义）
   ```

   **3c. deployable.epair 归档格式**（继承 architecture.md 第 4 节）：

   ```text
   model_compiled.epair（ZIP，PT2 兼容）
   ├── （继承输入 annotated.epair 的结构条目）
   │   ├── models/model.json
   │   ├── extra/ep_json_with_ascend_ir.json
   │   └── data/weights/... data/constants/...   ← 仅 backend=="ge_jit" 时继承（runner Init 重建图需要）
   │                                                 ge_aot 下不继承：权重已固化进 .om，或作为下方的 kExternalWeight 条目
   ├── extra/epair_manifest.json          ← 更新（见 3d）
    ├── runner.so                           ← RunnerCompiler 产物
    └── npu/
        ├── subgraph_0.om                   ← OM1（kOm）
        ├── subgraph_0/<ge 生成的权重文件>   ← 仅 external_weight_dir 启用时（kExternalWeight，不含 meta.json）
        └── subgraph_1.om
        （OM2 时：npu/subgraph_N/model.so + model_manifest.json + *.bin，多条目）
   ```

   权重只存一份：ge_aot 下权重在 `.om` 内（Const 固化）或 `npu/subgraph_N/` 下的外置权重条目里，archive 不再保留 `data/weights/**`。由此产生两条约束：① CPU 段节点不得消费 `data/weights/**` 的权重 placeholder（runner 运行期拿不到权重字节），切图阶段校验，违反 → `UNIMPLEMENTED`；② ge_aot deployable 不能再被 `EpairModelLoader` 整图 JIT 或 `torch.export.load` 完整加载（见关键决策表"deployable 是否继承 annotated 条目"）。

   **3d. manifest 扩展**（新增字段全部可选，旧字段不动，向后兼容）：

   ```json
   {
     "version": 1, "backend_name": "ascend_ge", "cann_version": "9.1.0",
     "total_nodes": 8, "converted_nodes": 6,
     "epair_kind": "deployable",
     "compile": {
       "backend": "ge_aot", "model_format": "om",
       "soc_version": "Ascend910B2", "precision_mode": "allow_fp32_to_fp16",
       "cann_build_version": "9.1.0", "td_build_version": "<build.conf 版本>",
       "build_id": "<输入 epair + 选项 的内容哈希，16 位十六进制>",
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

   `EpairArchive::Kind()` 判定规则（新增方法，不改存量；manifest 是**唯一**判据）：manifest 含 `"epair_kind": "deployable"` → `EpairKind::kDeployable`（枚举已预留于 `epair_archive.h`）；`epair_kind` 缺失（含 manifest 缺失）→ `kAnnotated`，行为与现状一致；`epair_kind` 值未知、或存在 `runner.so` 条目而 manifest 无 `epair_kind` 字段 → `kInvalidKind`（严格报错：手工拼装 / 损坏的归档不静默归入 annotated）。

   **3d'. 归档格式演进规则**（与 runner C ABI 规则对等，约束后续所有对 deployable.epair 的修改）：

   | 规则 | 内容 |
   |---|---|
   | 版本旋钮 | `compile.layout_version`（int，v1 = 1）标识 `npu/` 布局与 `compile` 段字段集。运行侧：`layout_version` 小于已知 → 按对应旧布局解析；**大于已知 → `LoadEpair` 报 `INVALID_PARAM`**（前向不兼容明确失败，不猜布局）；字段缺失视为 1 |
   | 允许 | 新增**可选** manifest 字段（带默认值）——**必须同时提升 `layout_version`**：C++ 读取方按 `contains()` 忽略未知键，但 Python `epair_load` 是 dataclass 严格构造（且遵循项目严格报错原则），未知键一律 `TypeError`，"老读取方忽略"不成立，只能靠版本让老读取方给出明确的"请升级"错误；新增**顶层**条目（如未来的 `profiling/`）；`compile.subgraphs[].format` 新增取值（读取方不认识的 `format` → 该子图报错，不影响其他子图） |
   | 禁止 | 改名 / 删除 / 改语义既有条目（`models/**`、`extra/**`、`runner.so`、`npu/**`，以及 ge_jit 下的 `data/**`）；ge_aot 下重新把 `data/weights/**` 打包回来（既有读取方会据此误以为可整图 JIT）；改 `epair_kind` 取值语义；在 `npu/subgraph_N/` 目录语义上叠加与 OM2 冲突的用途 |
   | 布局真相源 | `npu/` 下有哪些文件、各自种类与权限，**只**以 `compile.subgraphs[].files[]` 为准（`name` / `kind` / `mode`），读取方不得按目录名推断（OM1 + 外置权重与 OM2 都可能出现 `npu/subgraph_N/` 目录） |
   | 兼容承诺 | 老 annotated.epair 在新版本：`kAnnotated`，全部存量行为不变；新 deployable 在老版本：ge_aot deployable 不含权重，老 `EpairModelLoader` / `torch.export.load` 因缺权重数据记录**明确失败**（不再承诺整图 JIT 兼容，见关键决策）；ge_jit deployable 全量继承，老 `EpairModelLoader` 仍可整图 JIT；本设计**之前**的老 Python `epair_load` 遇未知字段抛 `TypeError`（无法追溯修复，可接受）；本设计**起**的 `reader.py` 先校验 `layout_version` 再构造，对更高版本给出明确的升级提示而非 `TypeError` |

   **3e. `EpairCompiler` 编排**（一站式入口）：

   ```cpp
   // csrc/inc/external/torch_delegate/epair_compiler.h（ABI 安全：POD 选项 + PIMPL）
    struct TdCompileOptions {       // 全 const char* / 整型，无 STL 跨边界；nullptr 字段取默认值
      uint64_t struct_size;         // sizeof(TdCompileOptions)，前向兼容
      const char *backend;          // 默认 "ge_aot"；可选 "ge_jit"
      const char *model_format;     // 默认 "om"；可选 "om2"（仅 ge_aot）
      const char *soc_version;      // 默认从当前设备/环境探测
      const char *precision_mode;   // 默认 "allow_fp32_to_fp16"
      const char *global_options_json;  // JSON 对象，逐键透传 aclgrphBuildInitialize（进程级，仅首次生效）
      const char *build_options_json;   // JSON 对象，逐键透传 aclgrphBuildModel（per-model：input_shape / ge.externalWeight / ge.exec.precision_mode_v2 …）
      const char *external_weight_dir;  // 非空 → global_options 加 ge.externalWeightDir，产物以 kExternalWeight 条目进 archive；调用方提供可写目录
      int32_t reuse_existing_session;   // 1 = 不调用 aclgrphBuildInitialize/Finalize（调用方保证 GE 已初始化）；此时不得设置 global_options_json / external_weight_dir
      int32_t keep_intermediates;   // 1 = 保留 runner.cpp 等中间产物（调试）
      int32_t reserved;             // 预留，填 0
    };

    // OM2 能力查询：与 CompileDeployable 入口的 dlsym 探测同一判据，供调用方在编译开始前决策
    bool IsOm2ArtifactSupported();

   class EpairCompiler {
    public:
     explicit EpairCompiler(const TdCompileOptions *options);  // nullptr → 默认选项
     ~EpairCompiler();
     // 输入 annotated.epair → 输出 deployable.epair
      // 内部：Partition → GeOfflineSession::Acquire（reuse 时跳过）→ 逐子图 Build 得内存条目 → RunnerCodegen → RunnerCompiler → Package → Release
     // 失败：删除半成品输出文件，返回非 SUCCESS 并 TDLOGE 全链路错误点
     Status CompileDeployable(const char *input_epair, const char *output_epair);
   };
   ```

    入口前置校验：输入 archive `Kind()==kAnnotated`（deployable 输入 → 报 `INVALID_PARAM`，场景 E 另行规划且需搭配原 annotated.epair 提供权重）；`model_format=="om2"` 且 GE 能力缺失 → `UNIMPLEMENTED`；模型含运行时 sym 标量输入 → `UNIMPLEMENTED`（动态 Shape 约束，TDLOGW 提示走存量 JIT 路径）；`reuse_existing_session==1` 且 `global_options_json`/`external_weight_dir` 非空 → `INVALID_PARAM`（GE 首次生效语义下这些选项必然不生效，不静默忽略）。入口校验**只拦截 sym 标量输入**，有界动态 tensor 维度（sym 仅出现在 shape）不拦截，由调用方经 `build_options_json` 透传 `input_shape`（格式 `"l~u,l~u;..."`，按图签名顺序）——与 executorch_npu 现行 `ge.offline_compile` 链路同一透传方式。

4. 输出

   - deployable.epair 文件（结构见 3c）；失败时无输出残留

### 功能需求6：deployable.epair 加载与执行（td::aot 运行时）

1. 介绍

   提供独立于编译器的部署侧运行时：加载 deployable.epair、解包必要产物、dlopen runner.so、经稳定 C ABI 驱动执行。该运行时编译进 `libtorch_delegate_backend.so`，是唯一的 deployable 执行实现（未来 `DelegateSession` 的 AOT 路径复用同一实现，不另起一套）。

2. 输入

   - deployable.epair 路径（`td::aot::LoadEpair`）
   - 执行参数：`aclrtStream` + device 侧 `gert::Tensor` 输入数组

3. 处理

   **3a. runner.so 导出 C ABI**（`csrc/inc/external/torch_delegate/td_runner_api.h`，随 torch_delegate 头文件发布；每模型 runner.so 实现该契约）：

   ```c
   #define TD_AOT_ABI_VERSION 1
   #ifdef __cplusplus
   extern "C" {
   #endif

   struct TdAotModelCreateConfig {
     uint64_t struct_size;        // 调用方填 sizeof(*config)
     const char *artifact_dir;    // 解包产物目录（runner.so 所在目录）
   };
   struct TdAotModelInfo {
     uint64_t struct_size;
     uint64_t input_count;
     uint64_t output_count;
     const char *backend;         // 指向 runner.so 内静态字符串，dlclose 前有效
     const char *model_format;    // 同上
   };
   struct TdAotModelRunConfig {
     uint64_t struct_size;
     uint64_t input_count;
     gert::Tensor **inputs;       // device 侧，调用方拥有
     uint64_t output_count;
     gert::Tensor **outputs;      // device 侧，底层内存由 runner DeviceBufferPool 拥有
     void *stream;                // aclrtStream
   };
   struct TdAotModelRunOutput { uint64_t struct_size; };

   int32_t TdAotModelCreate(const struct TdAotModelCreateConfig *config, void **model_handle,
                            struct TdAotModelInfo *info);
   int32_t TdAotModelRun(void *model_handle, const struct TdAotModelRunConfig *config,
                         struct TdAotModelRunOutput *output);
   int32_t TdAotModelDestroy(void *model_handle);   // 释放全部模型句柄与 DeviceBufferPool

   #ifdef __cplusplus
   }
   #endif
   ```

   ABI 规则说明（对齐 GE《OM2 SO 与 Executor C ABI 兼容规则》）：上述结构体均为 8 字节对齐、**无天然对齐空洞**，故不引入 `abi_pad_N`；后续扩展只允许在结构体末尾追加字段并依赖 `struct_size` 判定字段存在性；一旦追加后产生新的对齐需求，按 GE 规则显式定义 `abi_pad_N` 并冻结。异常不跨 ABI 边界；句柄不透明。

   生命周期约定（写入头文件注释）：`outputs` 底层内存在下一次 `TdAotModelRun` 或 `TdAotModelDestroy` 前有效；异常不跨 ABI 边界（runner 内部 catch-all 返回错误码）。

   **3b. `td::aot` C++ 接口**（`csrc/inc/external/torch_delegate/epair_runner.h`，ABI 安全；执行参数聚合为 `RunArgs`，遵循项目"参数 ≤ 5"约束）：

   ```cpp
   namespace td::aot {
   using RunnerHandle = void *;

   struct RunnerInfo {          // POD 值语义，无指针生命周期问题
     uint64_t input_count;
     uint64_t output_count;
     char backend[16];
     char model_format[8];
   };

   struct RunArgs {             // 执行参数聚合
     void *stream;                              // aclrtStream
     const gert::Tensor *inputs;                // device 侧，调用方拥有
     size_t input_num;
     gert::Tensor *outputs;                     // 容量 = GetInfo().output_count，runner 填充
     size_t output_capacity;
     size_t *out_actual_num;                    // 可为 nullptr
   };

   // 仅接受 deployable.epair；annotated → INVALID_PARAM
   Status LoadEpair(const char *deployable_epair_path, RunnerHandle *out_runner);
   Status GetInfo(RunnerHandle runner, RunnerInfo *out_info);
   Status Run(RunnerHandle runner, const RunArgs &args);
   Status Synchronize(RunnerHandle runner, void *stream);   // 内部 aclrtSynchronizeStream
   void Unload(RunnerHandle runner);                        // Destroy + dlclose + 清理临时目录
   }
   ```

   **3c. LoadEpair 内部序列**：

   1. `EpairArchive::TryCreate` 打开；`Kind()==kDeployable` 校验（`kInvalidKind` → `INVALID_PARAM`）；manifest `compile` 段解析（`runner_entry`/`subgraphs[].files[]`/`has_cpu_segment`/`layout_version`）；`layout_version` 与 `runtime_api_version` 大于运行侧已知版本 → `INVALID_PARAM`；`cann_build_version` 主版本与运行侧不一致 → `TDLOGW`（不阻断，ACL 加载失败兜底）
   2. 提取到私有临时目录（`mkdtemp`，权限 0700）：OM1/OM2 → `runner.so` + `npu/**`（含外置权重文件，与对应 `.om` 同目录）；ge_jit → 额外提取 `models/`+`data/`+`extra/`（runner Init 重建图需要；按 manifest `inherits_weights` 判定，不从 backend 推断）。落盘权限按条目名规则恢复：`.so` → 0755（缺失会导致 `dlopen` 失败），其余 0644；PT2 zip 不保留权限位，故不依赖归档元数据
   3. （`manifest.has_cpu_segment==true` 时）先探测 `libtorch_cpu.so` 可加载，缺失 → `FAILED` 并提示安装 libtorch（避免下一步 `dlopen` 报一串 undefined symbol）；`dlopen(临时目录/runner.so, RTLD_NOW | RTLD_LOCAL)`；`dlsym` 三个 `TdAotModel*` 符号，缺失 → Error（日志含缺失符号名）
   4. `TdAotModelCreate({artifact_dir})`；校验 `info->input_count/output_count` 与 manifest 一致
   5. `RunnerHandle` 封装：dlopen 句柄 + 函数指针 + 临时目录路径（RAII，`Unload`/进程异常路径清理）

   **3d. Run/Unload**：`Run` 直接组装 `TdAotModelRunConfig` 调用（无额外拷贝）；`Unload` 按 `TdAotModelDestroy → dlclose → 递归删除临时目录` 顺序清理。

4. 输出

   - `RunnerHandle` 与执行结果（device 侧 `gert::Tensor` 输出）；全流程 `TDLOGI/E` 日志覆盖关键节点（open/extract/dlopen/create/run/unload）

### 功能需求7：与存量功能的共存（兼容不破坏）

1. 介绍

   保证本设计全部新增能力上线后，存量行为逐字节不变：`EpairModelLoader` 整图 JIT 路径、annotated.epair 读写（Python `epair_load`/`torch.export.load`）、现有测试与 stub 体系。

2. 输入

   - 存量 annotated.epair 样例、存量测试套件

3. 处理

   | 共存点 | 处理方式 |
   |--------|---------|
   | `csrc/backend/` 存量源文件 | **零修改**。子图构图走新增 `SubgraphGraphBuilder`（复用头文件中的 planner/loader 类，仅 include） |
   | `GeGraphBuilder::Build()` | 不改签名与行为；`IsFullyOffloaded()` 拒绝逻辑保持 |
   | `EpairModelLoader` | 不改。对 **ge_jit** deployable 仍可整图 JIT（全量继承，回归测试项）；对 **ge_aot** deployable 因缺权重数据记录在解析阶段明确报错、不静默——这是"不重复存储权重"的已知代价（见关键决策表） |
   | `EpairKind` 枚举 | 已预留 `kDeployable`，本次实现 `Kind()` 判定，不改枚举值 |
   | `csrc/CMakeLists.txt` | 仅新增三个 glob 目录行（`partitioner/`、`codegen/`、`runtime/`）与 `ge_compiler` 链接项；现有 target 名、链接关系不变 |
   | Python 侧 | **增量适配**（①② 为兼容，③④ 为导出 / 执行入口）：① `epair/schema.py` 的 `EpairManifest` 增加可选字段 `epair_kind: str = "annotated"` 与 `compile: dict = field(default_factory=dict)`（dataclass 字段带默认值，老 annotated manifest 缺字段时正常构造）。**不做此改动则 `epair_load` 读取 deployable 时抛 `TypeError`**（`reader.py:58` 为 `EpairManifest(**json.loads(...))`，dataclass 构造不接受未知字段）；`export_to_epair`/`epair_save`/老 annotated 读取行为不变；② `epair/reader.py` 在构造前校验 `layout_version`，对更高版本给出带升级提示的 `ValueError`（见兼容性检查）；③ `api.py` 的 `epair_save` 加法扩展（keyword-only 默认参数，见功能需求 8）；④ 新增 `aot.py`（功能需求 8） |
   | 同进程其他 GE 会话（`GeSession` JIT / TorchAir converter / 外部离线编译会话） | 默认模式 `CompileDeployable` 独占 init/finalize 一次配对，语义与 v1 一致；调用方置 `reuse_existing_session=1` 时完全不调用 init/finalize，不触碰既有 GELib；`ModelArtifactBuilder::Build` 任何模式下均不触碰会话 |
   | GE 仓 | 零修改；OM2 经 dlsym 探测，GE 老版本（无 OM2 产物）不影响 OM1/JIT 全部功能 |
   | stub | `ge_runner_v2` stub 不动；**新增** `libge_compiler` stub（`tests/cpp/ge_stub/ge_compiler_stub.cc`）与 `ascendcl.cc` 增补 `aclmdl*`/`aclrtMemcpy` 符号（增量追加，不改动既有符号） |

4. 输出

   - 存量测试（`test_epair_model_loader.cc`、`test_ge_graph_builder.cc`、全部 Python pytest）在本设计合入后原样通过

### 功能需求8：Python 导出与 AOT 入口（`epair_save` 扩展 + `torch_delegate/aot.py`）

1. 介绍

   提供 Python 侧的导出与 AOT 编译 / 加载执行入口。**导出统一走存量 `epair_save` 的加法扩展**（`output_format="origin"|"om"|"aot"` + `configs`），形态对齐 `torch_tensorrt.save(module, f, output_format=...)` 与 AOTI `aoti_compile_and_package(ep, package_path, configs)`；`aot_compile` 是面向 `ExportedProgram` 的一步式便捷封装（对齐 AOTI `aot_compile`），`load_epair` 返回可直接调用的对象（对齐 `aoti_load_package`）。这些入口位于 `EpairCompiler` / `td::aot` / `ModelArtifactBuilder` 之上，是**稳定 Python 入口**；其下经内部 C ABI 桥（`epair_compiler_c` / `aot_runner_c` / `model_artifact_builder_c`）调用 C++，桥本身不承诺兼容，桥的变更由 Python 层吸收。`origin` / `aot` / `om` 三种格式与 `load_epair` 均在本设计范围内；`om` 面向 executorch 等自有运行时，只产 OM 产物目录，内部链路见 3e。

2. 输入

   `epair_save(..., output_format="aot")` 按既有契约接受 `EpairContents`（需要在导出与编译之间插入变换的调用方走这条路）；`aot_compile` 接受三种形态，对应三类调用方：

   | 输入 | 调用方 | 说明 |
   |---|---|---|
   | `ExportedProgram` | torch_delegate 自有路径 | 内部先 `export_to_epair` 再编译（对齐 AOTI 一步式）；`torch.export` 的职责仍在调用方，与既有 `export_to_epair` 契约一致 |
   | `EpairContents` | 需要在导出与编译之间插入变换的调用方 | 如 executorch_npu 把 mutated buffer 提升为运行时输入（`_promote_mutated_buffers_to_runtime_inputs`）后再编译 |
   | `.epair` 路径 | 离线编译机（无 torch.export 环境） | 只需 annotated.epair 文件 |

   `load_epair` 接受 deployable.epair 路径；`read_epair_manifest` 接受任意 `.epair` 路径。

3. 处理

   **3a. 选项对象（单一来源）**：

   ```python
   @dataclasses.dataclass(frozen=True)
   class AotCompileOptions:
       backend: str = "ge_aot"                  # "ge_aot" | "ge_jit"
       model_format: str = "om"                 # "om" | "om2"（需 is_om2_supported()）
       soc_version: str | None = None           # None → C++ 侧探测
       precision_mode: str | None = None        # None → "allow_fp32_to_fp16"
       global_options: dict[str, str] = {}      # → TdCompileOptions.global_options_json
       build_options: dict[str, str] = {}       # → build_options_json（input_shape / ge.externalWeight …）
       external_weight_dir: str | None = None
       reuse_existing_session: bool = False
       keep_intermediates: bool = False
   ```

   字段与 `TdCompileOptions` 一一对应；两个 dict 在本模块 `json.dumps` 后传桥（对齐 AOTI `options: dict` 的用法，调用方不手写 JSON）；`reuse_existing_session=True` 且 `global_options` / `external_weight_dir` 非空 → 本模块直接抛 `ValueError`，不下沉到 C++（与入口校验同一规则、更早报错）。`epair_save(output_format="aot"/"om")` 的 `configs` 与 `aot_compile` 的 `options` 共用此对象：`configs` 的键即其字段名，未知键 → `TypeError`（严格报错）。

   **3b. `epair_save` 扩展（导出接口的统一入口；存量函数加法扩展，位于 `torch_delegate/api.py`）**：

   ```python
   def epair_save(contents: EpairContents, f: str | os.PathLike, *,
                  output_format: str = "origin", configs: dict | None = None) -> None:
       """output_format: "origin" | "om" | "aot"
          origin（默认）：现状行为，写 annotated.epair，字节级不变
          aot           ：写 deployable.epair，等价于 aot_compile(contents, f, options=AotCompileOptions(**configs))
          om            ：写 OM 产物目录（subgraph_N.om + 外置权重 + artifacts_manifest.json），供 executorch 等自有运行时自行打包"""
   ```

   - 形态对齐 `torch_tensorrt.save(module, f, output_format=...)` 的 `save(obj, path, *, output_format)`；配置走 dict，对齐 AOTI `aoti_compile_and_package(ep, package_path, configs)`。两个新参数均 keyword-only 且带默认值，**既有 `epair_save(contents, f)` 调用与产物不变**
   - `configs=None` 等价 `{}`；键为 `AotCompileOptions` 字段名（见 3a）加 Python 侧消费的 `overwrite`（bool，默认 False）；未知键 → `TypeError`（严格报错）；`output_format` 非法 → `ValueError`；`output_format="origin"` 且 `configs` 非空 → `ValueError`（配置不能被静默忽略）
   - `"aot"`：内部先把 `contents` 落为临时 annotated.epair 再调 `CompileDeployable`（C++ 以文件为输入），临时文件用后即删；`f` 已存在且 `overwrite=False` → `FileExistsError`；异常映射同 `aot_compile`
   - `"om"`：`f` 为目录，写 `subgraph_N.om`、外置权重文件与 `artifacts_manifest.json`（条目 name / kind / mode 清单），供 executorch 等自有运行时自行入 PTE/PTD；仅支持全 NPU 图（含 CPU 段或 fallback → `UNIMPLEMENTED`，这类模型用 `"aot"`）。内部链路、会话语义与入口约束见 3e

   **3b'. `aot_compile`（一步式便捷封装，对齐 AOTI `aot_compile`；位于 `torch_delegate/aot.py`）**：

   ```python
   def aot_compile(model, output_path, *, overwrite=False, options=None, **overrides) -> str:
       """ExportedProgram / EpairContents / .epair → deployable.epair，返回产物路径。"""
   ```

   - 等价关系：`ExportedProgram` 输入 = `export_to_epair(ep)` → `epair_save(contents, output_path, output_format="aot", configs=…)`；`EpairContents` 输入直接走 `epair_save`；`.epair` 路径输入直接调桥（离线编译机）。**导出语义以 `epair_save` 为准，本函数只是便捷封装**
   - `**overrides` 覆盖 `options` 同名字段（`dataclasses.replace`），常用调用即 `aot_compile(ep, out, soc_version="Ascend910B2")`
   - `output_path` 已存在且 `overwrite=False`（默认）→ `FileExistsError`：部署产物不静默覆盖（与 `EpairCompiler` 失败清理语义一致）
   - 状态码映射：`INVALID_PARAM` → `ValueError`；`UNIMPLEMENTED` → `NotImplementedError`；其余 → `AotCompileError`（携带 `LastError` 串，模式同既有 `EpairModelLoaderError`）
   - 不额外返回元数据：`read_epair_manifest(path).compile` 可读 `build_id` / `subgraphs` / `has_cpu_segment`（ge_aot deployable 不含权重，`epair_load` 无法完整加载 EP）

   **3c. `load_epair` / `EpairRunner`**（对齐 `aoti_load_package`）：

   ```python
   def load_epair(path) -> EpairRunner

   class EpairRunner:
       input_count: int; output_count: int      # 来自 td::aot::GetInfo
       backend: str; model_format: str
       def __call__(self, *inputs: torch.Tensor) -> list[torch.Tensor]
       def close(self) -> None                  # close / __enter__ / __exit__ 三态，同 EpairModelLoader
   ```

   - 张量编组经 `aot_runner_c` 的**扁平 POD** 结构（`TdAotTensorDesc{addr, size, dtype, dim_count, dims}` 聚合进 `TdAotRunnerRunConfig`，参数 ≤ 5），C++ 侧构造 `gert::Tensor(kOnDeviceHbm, …)`：npu 输入零拷贝复用 `data_ptr()`；cpu 输入先 `.to("npu")`（显式拷贝）；dtype 经既有 `AtenTensorDescMapper` 映射；桥不引入 libtorch
   - 输出：v1 拷贝到新 npu 张量返回，与 C++ `Run` 的"输出内存下次调用前有效"解耦，Python 侧无悬垂风险；DLPack 零拷贝封装列为后续优化
   - stream：取 torch_npu 当前流句柄；取不到传 `nullptr` 走 ACL 默认流（同步语义在 docstring 标注）
   - `manifest.has_cpu_segment==true` 且 `libtorch_cpu` 不可用 → **加载期** `AotLoadError`，提示安装 libtorch（与功能需求 6 的加载期探测同一判据）
   - annotated.epair 输入 → `ValueError`（与 C++ `INVALID_PARAM` 一致）
   - C++ 侧**不**提供 `torch::Tensor` 重载：`epair_runner.h` 保持零 libtorch 依赖（AGENTS.md：对外禁止传播 libtorch 编译定义），torch 张量易用性由本模块提供

   **3d. 能力查询与元数据读取**：`is_om2_supported() -> bool`，透传 `td::IsOm2ArtifactSupported()`；`read_epair_manifest(path) -> EpairManifest`（位于 `epair/reader.py`，只解析 `extra/epair_manifest.json`，不加载 EP——ge_aot deployable 不含权重，`epair_load` 对其抛 `ValueError`）。

   **3e. `output_format="om"`：面向 executorch 等自有运行时的 OM 产物导出**（本设计范围内；产物的消费侧——入 PTE/PTD、运行期加载执行——由调用方负责）：

   调用方只需要 `ge::Graph → OM/权重` 产物，不要 runner.so / deployable.epair，并自有运行时（如 executorch_npu 的 `AscendBackend`）。内部链路：

   ```text
   EpairContents ─落临时 annotated.epair─► EpairModelLoader.get_ge_graph()     ← 存量 Python 封装（model_loader.py）
        │ GeOfflineSession::Acquire（reuse_existing_session=1 时跳过）          ← epair_compiler_c 桥新增会话函数
        ▼
   ModelArtifactBuilder::Build(graph, "subgraph_0", build_options)              ← model_artifact_builder_c 桥
        │ + ExternalWeightCollector（external_weight_dir 非空时）                 ← 与编排层同一实现
        ▼
   TdArtifactOutput{entries[]} ─► 写入目录 f + artifacts_manifest.json
   ```

   - **入口约束**：仅支持全 NPU 图。先按 `manifest.converted_nodes == total_nodes` 拒绝含 fallback 节点（`ascend_ir.source==""`）的模型，再构造 loader——避免 loader 构造阶段触发 FallbackCodegen 的宿主编译；加载期间 `TORCH_DELEGATE_ENABLE_FALLBACK_CODEGEN=0`（与 executorch_npu 现行做法一致）。不满足 → `UNIMPLEMENTED` 并提示改用 `"aot"`。这正是 executorch_npu 现行在 Python 侧用 `converted_nodes != total_nodes` 自查的约束，改由 torch_delegate 统一把关
   - **会话**：默认由 torch_delegate 经 `epair_compiler_c` 新增的 `TdGeOfflineSessionAcquire/Release` 自管一次配对（复用 `GeOfflineSession`，与 `CompileDeployable` 同一实现）；`reuse_existing_session=True` 时不触碰会话。`om` 路径下 `external_weight_dir` 始终表示**收集目录**（Build 后从该目录收集新文件并清空），仅当 torch_delegate 自管会话时才同时传给 Initialize——因此 `aot` 路径"reuse 与 `external_weight_dir` 冲突"的规则不适用于 `om`
   - **产物目录**：

     ```text
     <f>/
     ├── subgraph_0.om                      OM1（kind=om，0644）
     ├── subgraph_0/<权重文件>               仅 external_weight_dir 启用（kind=external_weight，不含 meta.json）
     └── artifacts_manifest.json            {backend, model_format, soc_version, cann_build_version, build_id,
                                              inherits_weights, entries: [{name, kind, mode}]}
     ```

     OM2 就绪后同一接口产出 `subgraph_0/model.so + model_manifest.json + *.bin`（多条目），接口不变
   - **与 `"aot"` 的关系**：降级、`AotCompileOptions`、异常映射、外置权重收集规则全部复用；差异只在不生成 runner.so、不打包 epair
   - **替代的存量代码**：executorch_npu 的 `offline.py`（自维护的 Python `ge.offline_compile` 封装，145 行）与 `delegate_adapter.py:192-218` 中手工拼接 `EpairModelLoader` + `build_model` 的链路；调用方保留 `input_shape` 计算、`EpairContents` 变换（如 mutated buffer 提升）与 PTE/PTD 打包

4. 输出

   - `epair_save(output_format="aot")` → 写 deployable.epair；`"om"` → 写 OM 产物目录（`subgraph_N.om` + 外置权重 + `artifacts_manifest.json`）
   - `aot_compile` → deployable.epair 路径
   - `load_epair` → `EpairRunner`；`__call__` → `list[torch.Tensor]`（npu）
   - `read_epair_manifest` → `EpairManifest`

## 非功能需求

### 可维护性

- 切图/构图/产物生成/代码生成/运行时五个阶段目录隔离（`csrc/partitioner|backend|codegen|runtime|common`），单向依赖：`runtime → 无`、`codegen → partitioner+backend`、`backend → common`
- Emitter 新增执行后端（如未来 NPU 编译器直连）只需实现 `IUnitEmitter` + 工厂分支，不改 `RunnerCodegen`
- 生成代码统一带 `AUTO-GENERATED` 头与 build_id，可追溯生成参数

### 可测试性

- 切图纯内存运算，无 CANN 依赖，UT 可在任意 CI 跑
- Emitter 代码生成走 golden 快照对比（`tests/cpp/golden/`）
- RunnerCompiler 在 UT 中真实调用 g++ 编译小规模 runner（CI 需编译器，`build_test.sh` 环境已具备）
- `td::aot` 用"手写最小 runner.so"fixture 验证 dlopen/ABI/生命周期，不依赖 NPU
- 全链路 UT 跑在扩展后的 stub 上，真机验证收敛到 ST

### 可移植性

- 编译器路径、CANN 路径、产物目录全部来自环境变量/参数（`TD_RUNNER_CXX`、`ASCEND_HOME_PATH`），无硬编码路径
- OM1 路径仅依赖 ACL 通用接口，全昇腾平台可用；OM2 消费侧接口为平台无关 C ABI

### 可靠性

- `CompileDeployable` 失败清理半成品；`LoadEpair` 失败清理临时目录与 dlopen 句柄（RAII）
- runner 内部 catch-all，异常不跨 C ABI 边界
- `DeviceBufferPool` 语义明确：Run 分配/复用，Destroy 全量释放，UT 断言无泄漏（配合 cann_stub 内存台账）

### 平台化要求

- `soc_version` 显式传入或从当前设备探测（`aclrtGetVersion` 系列），编译选项透传不截断
- 精度模式等 GE 选项原样透传，不在此层做平台分支

### 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|---------|
| 全 NPU 模型（全部 converter） | 适用（主路径） | 单 NpuSubgraph；ge_aot 产物 = 1 个 .om + runner.so；部署侧仅 ACL runtime |
| 含 fallback 节点（source==""）+ ge_aot | 适用（降级 CPU 段） | fallback 归 CPU 段经 libtorch 执行；部署侧需 libtorch。TDLOGW 在编译期打印降级清单 |
| 含 fallback 节点 + ge_jit | 适用 | 与存量整图行为一致，FallbackCodegen 自定义算子入图；部署侧需 ge_runner_v2 + torch_delegate_backend |
| 含 CPU 算子（无 ascend_ir） | 适用（本设计新增能力） | CpuSegment + 边界传输；存量路径该场景直接 Build 失败 |
| 动态 Shape（用户 sym 标量输入） | 不适用 | `CompileDeployable` 入口 `UNIMPLEMENTED`，提示走存量 JIT；约束写入文档与错误信息 |
| executorch 等自有运行时取 OM 产物（`output_format="om"`） | 适用（仅全 NPU 图） | 复用 `EpairModelLoader` 降级 + `ModelArtifactBuilder`；含 CPU 段 / fallback → `UNIMPLEMENTED`；会话可由调用方持有（`reuse_existing_session`）；产物消费侧由调用方负责 |
| 有界动态 tensor 维度（sym 仅在 shape，`range_constraints` 给出上下界） | 适用（透传） | 入口不拦截；调用方经 `build_options_json` 透传 `input_shape`（`"l~u,l~u;..."`），与 executorch_npu 现行 `ge.offline_compile` 链路同一方式；torch_delegate 自动生成列为后续优化 |
| 同进程已有 GE 会话 | 适用（reuse） | `reuse_existing_session=1`：不调用 init/finalize；全局选项由最先初始化方决定 |
| LLM 大权重（外置） | 适用（opt-in） | `build_options_json` 透传 `ge.externalWeight=1` + `external_weight_dir`，OM 不再内嵌权重；权重文件以 `kExternalWeight` 条目入 archive |
| auto_functionalized_v2（inplace） | 适用 | CPU 段对 base 入参 clone 后展开为 wrapped 算子调用；NPU 段按存量 functionalize 解析处理 |
| deployable 被 EpairModelLoader 加载 | ge_aot：不适用（明确报错）；ge_jit：适用 | ge_aot deployable 不含权重条目，无法整图 JIT；ge_jit 全量继承可 JIT（回归用例） |
| 老 annotated.epair（无新 manifest 字段） | 适用 | `Kind()==kAnnotated`，全部存量行为不变 |

## 性能

### 模型编译时长

- 切图：O(N) 分类 + O(N) 段合并 + O(E) 边界分析（N 节点数、E 边数），毫秒级
- 子图构图与存量整图同复杂度；OM 编译为 GE 编译器主导（与 atc 单图编译等价）
- 多子图串行编译；并行编译（子图级线程池 + aclgrphBuildInitialize 线程安全性确认）列为后续优化
- RunnerCompiler 一次 g++ 调用，秒级

### deployable.epair 大小与加载占用内存

- 体积 ≈ （输入 epair − 权重/常量）+ Σ(子图 OM) + runner.so（数十 KB），权重只存一份（OM 内或外置条目）；默认权重内嵌各消费子图 OM 时，被多个子图消费的权重仍会在各 OM 中各有一份；启用 `external_weight_dir` 时 OM 不内嵌权重，外置文件以条目进入 archive（图级 FileConstant 外置仍为后续优化）
- 加载：OM1 经 `aclmdlLoadFromFile` 流式加载，进程内存由 ACL 管理；临时目录解包仅落盘 `runner.so + npu/**`（ge_jit 追加全量继承条目）

### 执行性能

- 纯 NPU 模型：单次 `aclmdlExecuteAsync` + 一次流同步，无额外 host 开销；与 ACL 直接加载 OM 执行等价
- 异构模型：每个设备段后同步 + 跨段 D2H/H2H/H2D 拷贝为固有开销（v1 静态同步策略）；异步 overlap（CPU 段与 NPU 段流水）列为后续优化，`SyncEmitter` 插入点设计已为其预留
- runner 内无图解释执行：执行路径为编译期固定的直线代码，对齐 AOTI 模型

## 接口设计

### 新增/修改接口描述

**新增对外（ABI 安全）头 4 个**：

| 头文件 | 内容 |
|--------|------|
| `inc/external/torch_delegate/epair_compiler.h` | `TdCompileOptions`（POD + const char*）、`EpairCompiler`（PIMPL） |
| `inc/external/torch_delegate/epair_runner.h` | `td::aot::LoadEpair/GetInfo/Run/Synchronize/Unload`、`RunnerInfo` |
| `inc/external/torch_delegate/td_runner_api.h` | runner.so 导出 C ABI 契约（`TdAotModel*`），同时供生成代码 include |
| `inc/external/torch_delegate/model_artifact_builder.h` | `TdArtifactOptions` / `TdArtifactEntry` / `TdArtifactOutput`（POD）、`ModelArtifactBuilder`（PIMPL）；`Build` 不持有 GE 会话。`td::IsOm2ArtifactSupported` 声明在 `epair_compiler.h` |

`model_artifact_builder.h` 完整形态（`IModelArtifactBuilder` 的对外包装，供只需要 `ge::Graph → 产物` 一步、自行持有 GE 会话与归档的调用方使用）：

```cpp
namespace td {
enum TdArtifactKind : int32_t { TD_ARTIFACT_OM = 0, TD_ARTIFACT_MODEL_SO = 1, TD_ARTIFACT_MANIFEST = 2,
                                TD_ARTIFACT_BIN = 3, TD_ARTIFACT_EXTERNAL_WEIGHT = 4 };

struct TdArtifactEntry {
  const char *logical_name;    // 归档内相对路径，支持嵌套（"npu/subgraph_0/model.so"）
  int32_t kind;                // TdArtifactKind：调用方据此决定入 PTE / PTD、是否去重
  int32_t file_mode;           // 落盘权限：.so 0755，其余 0644
  const uint8_t *data;         // 只读；有效期见 TdArtifactOutput
  uint64_t size;
};

struct TdArtifactOutput {
  uint64_t struct_size;
  const TdArtifactEntry *entries;   // 指向 builder 内部存储；在下一次 Build 或 builder 析构前有效
  uint64_t entry_count;             // OM1 恒为 1；OM2 / 外置权重为多条目
};

struct TdArtifactOptions {          // 全 const char* / 整型；nullptr 取默认值
  uint64_t struct_size;
  const char *model_format;         // 默认 "om"；"om2" 依赖 td::IsOm2ArtifactSupported()
  const char *soc_version;          // 须在会话初始化时设置；Build 不接受，非空返回 INVALID_PARAM
  const char *precision_mode;       // 默认 "allow_fp32_to_fp16"；未显式设置时 build_options 里的精度选项优先
  const char *build_options_json;   // per-model，逐键透传 aclgrphBuildModel
  int32_t reserved;
};

class ModelArtifactBuilder {
 public:
  explicit ModelArtifactBuilder(const TdArtifactOptions *options);   // nullptr → 默认选项
  ~ModelArtifactBuilder();
  // ge::Graph → 产物。不调用 aclgrphBuildInitialize/Finalize：
  // 调用方须已初始化 GE（含 ge.externalWeightDir 等全局选项）
  Status Build(ge::Graph &graph, const char *subgraph_name, TdArtifactOutput *out);
 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace td
```

> 会话级选项（`global_options`、`external_weight_dir`、`reuse_existing_session`）**只在 `TdCompileOptions` 上提供**：`ModelArtifactBuilder::Build` 不持有会话，嵌入已有会话的调用方在自己的 `aclgrphBuildInitialize` 里设置即可，无需在此重复。

**新增内部接口**（摘要，完整签名见各功能需求）：

| 模块 | 接口 |
|------|------|
| `csrc/partitioner/` | `EpairPartitioner::Partition(archive, policy, out)`、`NodeTargetClassifier`、`GraphPartitioner`、`PartitionError/ValidationResult` |
| `csrc/backend/` | `SubgraphGraphBuilder::Build(unit, out_graph)` |
| `csrc/codegen/` | `IUnitEmitter`/`EmitterFactory`/`CpuSegmentEmitter`/`GeAotOm1Emitter`/`GeAotOm2Emitter`/`GeJitEmitter`/`SyncEmitter`/`BoundaryTransferPlanner`/`RunnerCodegen`/`RunnerCompiler`/`IModelArtifactBuilder`/`Om1ArtifactBuilder`/`GeOfflineSession`/`ArtifactEntry`/`ExternalWeightCollector`；内部 C ABI 桥 `model_artifact_builder_c.h`（`Build` + 可选外置权重收集） |
| `csrc/common/` | `EpairArchiveWriter` |
| `csrc/runtime/` | `td::aot` 实现（临时目录、dlopen 封装） |
| `csrc/runtime/`（内部 C ABI） | `aot_runner_c.h`：`td::aot` 的 ctypes 桥，张量以扁平 POD 描述（`TdAotTensorDesc` / `TdAotRunnerRunConfig`），不引入 libtorch；地位同 `epair_model_loader_c.h` |
| `csrc/backend/`（内部 C ABI） | `epair_compiler_c.h`：`EpairCompiler` 的 ctypes 桥，形态与地位同 `epair_model_loader_c.h`（不随 whl 发布、不承诺兼容）；另含 `TdGeOfflineSessionAcquire/Release`（复用 `GeOfflineSession`，供 `output_format="om"` 路径默认自管会话） |

**新增 / 扩展对外 Python API**（`epair_save` 扩展位于既有 `torch_delegate/api.py`，`read_epair_manifest` 位于 `epair/reader.py`，其余位于新增 `torch_delegate/aot.py`；稳定入口，其下内部 C ABI 桥不承诺兼容，桥变更由 Python 层吸收）：

| 符号 | 内容 |
|--------|------|
| `epair_save(contents, f, *, output_format="origin", configs=None) -> None` | **存量函数加法扩展，导出统一入口**：`"origin"` 现状 / `"aot"` deployable.epair / `"om"` OM 产物目录（面向 executorch 等自有运行时，仅全 NPU 图）；形态对齐 `torch_tensorrt.save` 与 AOTI `aoti_compile_and_package` |
| `AotCompileOptions` | 冻结 dataclass，字段与 `TdCompileOptions` 一一对应；`global_options` / `build_options` 为 dict；`configs` 的键即其字段名 |
| `aot_compile(model, output_path, *, overwrite=False, options=None, **overrides) -> str` | 一步式便捷封装：`ExportedProgram` / `EpairContents` / `.epair` → deployable.epair，语义以 `epair_save` 为准 |
| `load_epair(path) -> EpairRunner` / `EpairRunner.__call__(*tensors) -> list[Tensor]` | 加载执行，`torch.Tensor` 进出（对齐 `aoti_load_package`） |
| `read_epair_manifest(path) -> EpairManifest` | 只读 manifest，不加载 EP（ge_aot deployable 无权重，`epair_load` 不可用） |
| `is_om2_supported() -> bool` | 透传 `td::IsOm2ArtifactSupported()` |
| `AotCompileError` / `AotLoadError` | 携带 `LastError` 串；`INVALID_PARAM` / `UNIMPLEMENTED` 分别映射 `ValueError` / `NotImplementedError` |

**修改存量接口**：C++ 仅 `EpairArchive` 新增 `Kind()` 方法与 `csrc/CMakeLists.txt` 新增 glob/链接行，无任何签名变更；Python `epair_save` 增加两个 keyword-only 默认参数（`output_format` / `configs`，加法扩展，既有调用与产物不变），`epair_load` 增加前置版本 / 权重校验（只新增报错路径，成功路径不变）。

### 接口检查项

| **检查项** | **子检查项** | **是否涉及** |
| ------------ | ------------ | :----------- |
| **接口说明** | 接口是否需要评审 | 是：`td_runner_api.h` 为对外冻结 ABI，需按 OM2 ABI 规则评审；`aot.py` 为对外稳定 Python 入口，与 4 个 C++ 对外头一同评审 |
| **接口说明** | 是否需要补充资料说明 | 是：runner C ABI 生命周期约定写入头文件注释 |
| **接口说明** | 接口文档中是否明确接口原型、功能、返回值说明 | 是：三个新头全量 doxygen 注释 |
| **接口兼容** | 接口行为兼容性 | 是：`EpairArchive::Kind()` 纯新增；manifest 新字段可选；`epair_save` 新参数 keyword-only 带默认值，`origin` 路径字节级不变；deployable 不再继承权重条目（ge_aot 对 `EpairModelLoader` 不再兼容，见关键决策表） |
| **接口兼容** | 新接口在老版本上是否能正常工作 | 是：OM2 dlsym 探测，老 GE 明确报错不崩溃；OM1/JIT 不依赖新 GE 能力 |
| **接口兼容** | 接口是否涉及使用场景、调用时序等约束 | 是：`CompileDeployable` 输入必须 annotated；`Run` 输出内存生命周期约束；`ModelArtifactBuilder::Build` 前调用方须已初始化 GE；`TdArtifactOutput` 条目在下一次 `Build` 或析构前有效；`reuse_existing_session=1` 时 global 级选项不生效 |
| **接口约束** | 接口调用不满足约束条件时是否能清晰报错 | 是：错误码 + `TDLOGE` 含具体上下文（文件、节点、符号名） |
| **接口约束** | 是否需要设计单独的测试用例 | 是：见 DT 设计 |

## 软件设计

### 关键数据结构

```cpp
// csrc/partitioner/partition_types.h
enum class NodeRole { kNpuConverter, kNpuFallback, kCpu, kPlaceholder, kOutput };

struct ValidationIssue {
  enum class Severity { kError, kWarning } severity;
  std::string code;       // MISSING_MODEL_JSON / MISSING_OP_TYPE / INVALID_MODEL_JSON / CPU_SEGMENT_WEIGHT_INPUT /
                          // UNSUPPORTED_BOUNDARY_VALUE / EMPTY_GRAPH
  std::string message;
  std::string context;    // 节点名或空
};
struct ValidationResult { bool ok = true; std::vector<ValidationIssue> issues; };

struct ExecutionUnit {
  size_t index;                                  // 拓扑序号
  enum class Kind { kNpuSubgraph, kCpuSegment } kind;
  std::vector<size_t> node_indices;              // ParsedModel::Nodes() 下标，保持原顺序
  std::vector<std::string> inputs;               // 边界输入 FX tensor 名
  std::vector<std::string> outputs;              // 边界输出 FX tensor 名
};
struct PartitionedGraph {
  std::string archive_path;
  std::vector<ExecutionUnit> units;              // 拓扑序
  std::vector<std::string> graph_input_names;    // placeholder 名
  std::vector<std::string> graph_output_names;   // output 名
};
struct PartitionError : std::runtime_error {     // 携带完整校验结果
  ValidationResult validation;
};

// csrc/partitioner/epair_partitioner.h
struct PartitionPolicy {
  bool fallback_nodes_to_npu = false;   // ge_jit=true；ge_aot=false（fallback 归 CPU 段）
};
class EpairPartitioner {
 public:
  // 打开 archive → 解析 ParsedModel → 分类/归并/边界分析/校验
  // Error 级 issue → 抛 PartitionError；成功 → 填 out 并返回 SUCCESS
  static Status Partition(const EpairArchive &archive, const PartitionPolicy &policy,
                          PartitionedGraph &out);
};
```

```cpp
// csrc/codegen/model_artifact_builder.h（内部形态）
enum class ArtifactKind : int32_t { kOm = 0, kModelSo = 1, kManifest = 2, kBin = 3, kExternalWeight = 4 };

struct ArtifactEntry {
  std::string logical_name;        // 归档内相对路径，支持嵌套："npu/subgraph_0/model.so"
  ArtifactKind kind = ArtifactKind::kOm;
  int32_t file_mode = 0644;        // 落盘权限；kModelSo 为 0755
  std::vector<uint8_t> data;       // 内存态字节，builder 自持
};
using ArtifactEntries = std::vector<ArtifactEntry>;

class IModelArtifactBuilder {
 public:
  virtual ~IModelArtifactBuilder() = default;
  // 仅调用 aclgrphBuildModel（OM2 为 GE codegen）；不调用 aclgrphBuildInitialize/Finalize。
  // 会话由调用方或 HeteroCodegen 的 GeOfflineSession 持有。
  virtual Status Build(ge::Graph &graph, const std::string &subgraph_name, const CompileOptions &opts,
                       ArtifactEntries &out) = 0;
};

// csrc/codegen/ge_offline_session.h（编排层 RAII，仅 HeteroCodegen 持有）
class GeOfflineSession {
 public:
  // reuse_existing_session → 空操作；否则 aclgrphBuildInitialize(opts.global_options + externalWeightDir)
  static Status Acquire(const CompileOptions &opts, GeOfflineSession &out);
  ~GeOfflineSession();             // 非空操作时 aclgrphBuildFinalize()，成功 / 失败路径均成对
};
```

```cpp
// csrc/codegen/emitter.h（节选）
struct RunnerVar {
  std::string var;                       // 生成代码中的变量名
  enum class Space { kDevice, kHost } space;
};
using TensorVarMap = std::map<std::string, RunnerVar>;

struct EmitContext {                     // 参数收敛（≤5 参数原则）
  const CompileOptions &opts;
  const ParsedModel &model;
  const ExecutionUnit &unit;
  ArchiveCodegenContext &archive_ctx;    // 子图名分配（产物写入由 HeteroCodegen 统一完成）
};

// csrc/codegen/hetero_codegen.h
class HeteroCodegen {
 public:
  HeteroCodegen(const CompileOptions &opts, const std::string &work_dir);
  // 遍历 PartitionedGraph：GeOfflineSession::Acquire → 构图 → Build 得内存条目 → 外置权重收集 → Emitter 生成 runner.cpp
  Status Emit(const PartitionedGraph &graph, EpairArchiveWriter &out_archive,
              const EpairArchiveReader &in_archive);
  // runner.cpp → runner.so → 写入 out_archive → 更新 manifest
  Status CompileAndPackage(EpairArchiveWriter &out_archive, const std::string &build_id);
};
```

### 关键技术/算法

**为什么 fallback 节点在 ge_aot 下不能入图**：FallbackCodegen 产出的自定义算子是 GE 本地引擎 `EagerExecuteOp`（host 端回调 ATen 执行）。GeSession 在线执行路径（存量）由 GE 本地引擎调度该算子；离线 OM 经 ACL ModelManager 加载执行时，算子任务必须可在 device 侧调度（TBE/AiCPU/CPU bin），host 回调算子不在此机制内。因此 ge_aot 下 fallback 节点唯一正确路径是 CPU 段（ATen 直调），语义由 functionalized 图保证一致。

**runner.so 为什么是"每模型一份 + 固定 C ABI"而不是"一份通用 runner"**：每个模型的 unit 序列、子图句柄数量、边界传输点都不同，直线代码（零解释执行）是 architecture.md 5.2 节的明确要求；固定 `TdAotModel*` C ABI 使通用 runtime（解包/dlopen/生命周期）与模型私有逻辑解耦，`td::aot` 只实现一次且可被 `DelegateSession` 复用。C ABI 规则直接采用 GE《OM2 SO 与 Executor C ABI 兼容规则》（struct_size / abi_pad / 不透明句柄 / 异常不跨界），保证 runner.so 与未来 runtime 的前后向兼容。

**GE 离线会话的所有权为什么在编排层而不在 builder**：GE 侧 `aclgrphBuildInitialize` 在 GELib 已初始化时不重复初始化、传入选项被忽略但返回成功（首次生效）；`aclgrphBuildFinalize` 等价 `GELib::Finalize()`（拆除进程级 GELib）；`ge.externalWeightDir` 只在 Initialize 时经线程上下文生效，不是 per-model 选项。由此推出两条约束：① init/finalize 不能放在 `Build` 里——按子图配对会在多子图模型中反复拆除 GELib，按进程配对则让 builder 无法被"已持有会话"的调用方复用；② 需要 `externalWeightDir` 的调用方必须掌握 Initialize，因此提供 `reuse_existing_session` 让编排层整体让出会话，而不是在 builder 里再做一次"可能被忽略"的 Initialize。

**产物形态为什么是 entries 数组而不是单 buffer**：OM1 是单字节流，OM2 是 `model.so + model_manifest.json + N 个 .bin` 的目录，外置权重是若干独立文件，三者只有"条目数 / 种类 / 权限"不同。对外头是冻结 ABI（`struct_size` 只允许尾部追加），若 v1 用"单 buffer"冻结，OM2 落地时只能另起 `TdArtifactOutputV2` 或追加 `entry_count` 让旧字段变成"仅 OM1 有效"的冗余——两者都是破坏性 / 语义混淆变更。entries 数组下 OM1 只是 `entry_count==1` 的特例，实现无额外分支。

**边界传输的正确性**：v1 采用"每设备段后 `aclrtSynchronizeStream` + 同步 `aclrtMemcpy`"。设备段之间的依赖由同一 stream 的顺序性保证（无需额外同步，直传变量）；设备→CPU 段消费前的 D2H 依赖段后同步先行；CPU→设备的 H2D 为同步拷贝，其后同 stream 的设备段可见。全链路无并发写冲突。

**build_id**：对 `models/model.json` 条目字节 + `CompileOptions` 规范化 JSON 计算 64 位内容哈希（FNV-1a），输出 16 位十六进制并写入 manifest，用于部署侧与产物的溯源与一致性校验（`LoadEpair` 校验 runner.so 与 manifest 中 build_id 一致）。该哈希仅用于标识，不作为密码学摘要。规范化 JSON **必须包含 `global_options`、`build_options`、`external_weight_dir`、`reuse_existing_session`**——这些字段任一变化都会改变产物，遗漏会导致不同产物共享同一 build_id。

### 流程设计

**CompileDeployable 总流程**：

```mermaid
flowchart TD
    A[EpairCompiler::CompileDeployable] --> B{Kind==Annotated?}
    B -- 否 --> ERR1[INVALID_PARAM]
    B -- 是 --> C[校验 model_format / sym 输入]
    C -- om2 且 GE 能力缺失 --> ERR2[UNIMPLEMENTED]
    C -- 通过 --> D[EpairPartitioner::Partition]
    D -- PartitionError --> ERR3[FAILED + 校验日志]
    D -- 成功 --> E[EpairArchiveWriter.CopyFrom 输入 epair 结构条目<br/>ge_aot 跳过 data/weights 与 data/constants]
    E --> E1{reuse_existing_session?}
    E1 -- 1 --> F
    E1 -- 0 --> S0[GeOfflineSession::Acquire<br/>aclgrphBuildInitialize global_options + externalWeightDir]
    S0 --> F[RunnerCodegen.Emit 遍历 units]
    F --> G{unit 类型}
    G -- NpuSubgraph --> H[SubgraphGraphBuilder 构图]
    H --> I{backend}
    I -- ge_aot/om --> J[Om1ArtifactBuilder<br/>aclgrphBuildModel → 内存条目 → npu/N.om]
    I -- ge_aot/om2 --> K[Om2ArtifactBuilder → npu/N/]
    I -- ge_jit --> L[无产物，生成 Init 重建代码]
    J --> M[GeAotOm1Emitter 生成执行代码]
    K --> N[GeAotOm2Emitter 生成执行代码]
    L --> O[GeJitEmitter 生成执行代码]
    G -- CpuSegment --> P[CpuSegmentEmitter<br/>at::_ops 调用]
    M --> Q[SyncEmitter 插入流同步]
    N --> Q
    O --> Q
    P --> R{还有 unit?}
    Q --> R
    R -- 是 --> F
    R -- 否 --> S[BoundaryTransfer 边界代码合并进各段]
    S --> T[RunnerCompiler: runner.cpp → runner.so]
    T -- 编译失败 --> ERR4[FAILED + 编译器 stderr]
    T -- 成功 --> U[WriteRecord runner.so + 更新 manifest]
    U --> V[Finish → deployable.epair]
    V --> S1[GeOfflineSession::Release<br/>aclgrphBuildFinalize，reuse 时为空操作]
```

> `GeOfflineSession` 为 RAII：子图编译失败（J/K）与 runner 编译失败（ERR4）路径同样经析构完成 `Finalize`，图中不逐条画出；`reuse_existing_session=1` 时 Acquire / Release 均为空操作。

**td::aot::LoadEpair / Run 时序**：

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户
    participant A as td::aot
    participant AR as EpairArchive
    participant FS as 临时目录
    participant DL as dlopen
    participant R as runner.so

    U->>A: LoadEpair("model.epair")
    A->>AR: TryCreate + Kind()==kDeployable
    A->>AR: 解析 manifest.compile
    A->>FS: mkdtemp + 提取 runner.so + npu/**
    A->>DL: dlopen(runner.so, RTLD_NOW|RTLD_LOCAL)
    A->>DL: dlsym(TdAotModelCreate/Run/Destroy)
    A->>R: TdAotModelCreate(artifact_dir)
    R-->>A: handle + TdAotModelInfo
    A-->>U: RunnerHandle

    U->>A: Run(handle, stream, inputs, outputs)
    A->>R: TdAotModelRun(handle, config)
    Note over R: 按拓扑序：aclmdlExecuteAsync /<br/>GertModelRunAsync / RunGraphWithStreamAsync<br/>+ CPU 段 at::_ops + 边界传输
    R-->>A: outputs(gert::Tensor, device)
    A-->>U: SUCCESS
    U->>A: Unload(handle)
    A->>R: TdAotModelDestroy
    A->>DL: dlclose
    A->>FS: 递归删除
```

**生成 runner.cpp 完整示例**（npu→cpu→npu 三段模型，ge_aot/om，展示"按本文档可直接实现"的代码形态）：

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
#include <ATen/ATen.h>              // 含 CPU 段时注入
#include <ATen/ops/mm.h>
#include <ATen/ops/relu.h>

namespace {
struct DeviceBufferPool {            // 固定辅助代码块
  std::vector<void *> owned;
  void *Malloc(size_t bytes);
  at::Tensor D2H(const gert::Tensor &t);      // aclrtMemcpy 同步 + from_blob
  gert::Tensor H2D(const at::Tensor &t);      // Malloc + aclrtMemcpy + 包装
  gert::Tensor NewOutput(void *addr, size_t bytes, int64_t dtype, const std::vector<int64_t> &shape);
  void FreeAll();
};
int32_t Report(const char *where, int32_t code) { /* TDLOGE + return */ return code; }

uint32_t g_mid_0 = 0, g_mid_2 = 0;             // subgraph_0 / subgraph_2 模型句柄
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
    *handle = reinterpret_cast<void *>(1);      // 单例句柄（模型私有 runner）
    return 0;
  } catch (...) { return Report("create:exception", 4); }
}

int32_t TdAotModelRun(void *handle, const TdAotModelRunConfig *config, TdAotModelRunOutput *) {
  try {
    if (handle == nullptr || config == nullptr) { return Report("run:args", 2); }
    aclrtStream stream = static_cast<aclrtStream>(config->stream);
    gert::Tensor *in0 = config->inputs[0];      // 图输入 "x"（device）

    // ---- unit 0: NpuSubgraph subgraph_0（mm） ----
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

    // ---- 边界传输：Device → Host（"mm_1"） ----
    at::Tensor h_mm_1 = g_pool.D2H(v_mm_1);

    // ---- unit 1: CpuSegment cpu_1（relu） ----
    at::Tensor v_relu_1 = at::_ops::relu::call(h_mm_1);

    // ---- 边界传输：Host → Device（"relu_1"） ----
    gert::Tensor d_relu_1 = g_pool.H2D(v_relu_1);

    // ---- unit 2: NpuSubgraph subgraph_2（abs） ----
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

    // ---- 图输出 "abs_1" ----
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

### 对子模块的修改

**新增文件**：

| 目录 | 文件 | 职责 |
|------|------|------|
| `csrc/partitioner/` | `partition_types.h`、`epair_partitioner.h/.cc`、`node_target_classifier.h/.cc`、`graph_partitioner.h/.cc` | 模块 2 切图 |
| `csrc/backend/` | `subgraph_graph_builder.h/.cc`、`epair_compiler_c.h/.cc` | NPU 子图构图（复用存量 planner/loader/optimizer）；`epair_compiler_c` 为 `EpairCompiler` 内部 ctypes 桥（地位同 `epair_model_loader_c`，不随 whl 发布、不承诺兼容） |
| `csrc/codegen/` | `code_writer.h/.cc`、`emitter.h`、`emitter_factory.h/.cc`、`cpu_segment_emitter.h/.cc`、`ge_aot_om1_emitter.h/.cc`、`ge_aot_om2_emitter.h/.cc`、`ge_jit_emitter.h/.cc`、`sync_emitter.h/.cc`、`boundary_transfer_planner.h/.cc`、`model_artifact_builder.h`（`ArtifactEntry`/`ArtifactEntries`/`IModelArtifactBuilder`）、`om1_artifact_builder.h/.cc`、`ge_offline_session.h/.cc`、`external_weight_collector.h/.cc`（外置权重收集，编排层与 `om` 桥共用）、`model_artifact_builder_c.h/.cc`（内部 ctypes 桥，Build + 可选收集）、`runner_codegen.h/.cc`、`runner_compiler.h/.cc`、`hetero_codegen.h/.cc` | 模块 3/4。其中 `runner_compiler` **重构自** `fallback_codegen.cc:1482-1563`（命令组装 + popen 执行 + stderr 透传），增量补齐 `TD_RUNNER_CXX` 覆盖与严格告警 flags |
| `csrc/runtime/` | `aot_runner.h/.cc`（td::aot 实现）、`aot_runner_c.h/.cc`（内部 ctypes 桥，扁平 POD 张量描述）、`temp_dir.h/.cc`、`dynlib.h/.cc`（dlopen RAII） | 部署运行时。`temp_dir`/`dynlib` **重构自** `fallback_codegen.cc:1600-1709` 的 mkdtemp/清理/产物保留与 dlopen/dlerror 逻辑，升级为 RAII + 递归删除（存量版为内联非 RAII 实现） |
| `csrc/common/` | `epair_archive_writer.h/.cc` | 归档写入（全新，csrc 现无 `PyTorchStreamWriter` 使用）；`CopyFrom` 含过滤规则（跳过旧 manifest / PT2 元数据 / ge_aot 下的 `data/weights/**`、`data/constants/**`） |
| `csrc/inc/external/torch_delegate/` | `epair_compiler.h`、`epair_runner.h`、`td_runner_api.h`、`model_artifact_builder.h` | 对外 ABI |
| `tests/cpp/` | 见 DT 设计 | 测试 |
| `torch_delegate/`（Python 包） | `aot.py` | Python AOT 入口（纯新增模块，见功能需求 8） |
| `tests/python/` | `test_aot.py`、`test_epair_save_formats.py` | 选项映射 / 异常映射 / 路径校验 / `epair_save` 三种 `output_format`（无 CANN 可跑）+ CANN 环境编译加载冒烟 |

**修改存量文件（全部为增量追加）**：

| 文件 | 改动 |
|------|------|
| `csrc/CMakeLists.txt` | 新增 `partitioner/`、`codegen/`、`runtime/` 三个 glob；PRIVATE 链接 `ge_compiler`（stub 可替换，变量 `TORCH_DELEGATE_GE_COMPILER_LINK_TARGET`，模式同 `ge_runner_v2`） |
| `csrc/backend/epair_archive.h/.cc` | 新增 `Kind()` 方法（读 manifest/探测条目），不改既有成员 |
| `csrc/common/epair_archive_constants.h` | 新增常量：`kRunnerEntryName="runner.so"`、`kNpuDirPrefix="npu/"`、`kManifestKindField="epair_kind"` |
| `cmake/modules/TorchDelegateTestStubs.cmake` | 新增 `torch_delegate_add_ge_compiler_stub()` 函数（`ge_compiler_stub.cc` → `libge_compiler.so` stub） |
| `tests/cpp/cann_stub/ascendcl.cc` | 增补 `aclrtMemcpy`、`aclmdlLoadFromFile/FromMem`、`aclmdlUnload`、`aclmdlCreateDesc/DestroyDesc/GetDesc`、`aclmdlGetOutputSizeByIndex/GetInputSizeByIndex`、`aclmdlCreateDataset/DestroyDataset`、`aclCreateDataBuffer/DestroyDataBuffer`、`aclmdlAddDatasetBuffer`、`aclmdlExecuteAsync`（含模型句柄台账与错误注错，扩展 `cann_stub::Reset()` 断言无模型/内存泄漏） |
| `tests/cpp/gen_fixtures.py` | fixture 对齐真实 ascend_ir schema 并新增切图/deployable 场景（见 DT 设计）；权重条目构造**复用** `gen_annotated_mm_add()`（:363）的现有实现 |
| `csrc/fallback_codegen/fallback_codegen.cc` | **重构**（非行为变更）：编译调用/临时目录/dlopen 三段逻辑（:1482-1563、:1600-1709、:1672-1684）改为调用提取后的公共组件（`runner_compiler`/`temp_dir`/`dynlib`）；`TORCH_DELEGATE_KEEP_ARTIFACTS` 语义保持；`test_fallback_codegen` 全量回归作为重构验收 |
| `torch_delegate/epair/schema.py` | `EpairManifest` 增加可选字段 `epair_kind`（默认 `"annotated"`）与 `compile`（默认空 dict）；`export_to_epair` 写 annotated manifest 时不写新字段（保持老文件字节级不变） |
| `torch_delegate/epair/reader.py` | `epair_load` 在构造 `EpairManifest` 前读取 `epair_kind` / `compile.layout_version`：高于已知版本 → `ValueError`（含"请升级 torch_delegate"提示）；ge_aot deployable（`inherits_weights==false`）→ `ValueError`（缺权重，提示改用 `read_epair_manifest` / `load_epair`）；annotated 与 ge_jit 路径的解析逻辑不变。新增 `read_epair_manifest(path)`：只解析 `extra/epair_manifest.json`，构造前同样校验 `layout_version` |
| `torch_delegate/api.py` | `epair_save` 增加 keyword-only 默认参数 `output_format="origin"` / `configs=None`：`origin` 路径字节级不变；`aot` = 落临时 annotated.epair → `EpairCompiler` 桥 → 写 deployable.epair；`configs` 键校验（未知键 `TypeError`）；`om` = 落临时 annotated.epair → 先按 `converted_nodes == total_nodes` 拒绝 fallback → `EpairModelLoader.get_ge_graph()` → 会话桥（默认自管，reuse 时跳过）→ `ModelArtifactBuilder` 桥（Build + 外置权重收集）→ 写目录 + `artifacts_manifest.json` |
| `torch_delegate/_c_abi.py` | 增补 `epair_compiler_c` / `model_artifact_builder_c` / `aot_runner_c` 的 ctypes 签名声明与 `TdIsOm2ArtifactSupported`（与内部桥头文件一一对应，模式同既有 `_declare_abi`） |

### 错误处理

**系统错误**（GE/ACL/编译器失败）：

- `aclgrphBuildInitialize` 失败：`GEGetErrorMsgV3` 错误信息写入 `TDLOGE`，`CompileDeployable` 返回 `FAILED`，不进入子图循环，删除半成品
- `aclgrphBuildModel` 失败：`GEGetErrorMsgV3` 错误信息 + 子图名写入 `TDLOGE`，`CompileDeployable` 返回 `FAILED`，经 RAII `Finalize` 后删除半成品
- runner 编译失败：g++ stderr 全量透传日志（每行 `TDLOGE`），返回 `FAILED`
- `dlopen`/`dlsym` 失败：`dlerror()` 信息 + 缺失符号名，`LoadEpair` 返回 `FAILED`，清理临时目录
- `TdAotModelCreate` 失败（含 `aclmdlLoad*`）：runner 返回码写入 `TDLOGE`，并**附带 manifest 的 `cann_build_version` / `soc_version` 与运行侧 CANN 版本**——OM 为 CANN 版本敏感产物，不让用户对着裸 ACL 错误码猜测；`LoadEpair` 返回 `FAILED`，清理临时目录

**接口错误**（错误码沿用 `td::Status`）：

| 错误码 | 触发场景 |
|--------|---------|
| `INVALID_PARAM` | deployable 输入 CompileDeployable；annotated 输入 LoadEpair；空指针 |
| `UNIMPLEMENTED` | `model_format=="om2"` 且 GE 能力缺失；含 sym 标量输入的 AOT 编译；CPU 段出现不可 emit 的 target；`output_format="om"` 遇 CPU 段或 fallback 节点（非全 NPU 图，提示改用 `aot`） |
| `INVALID_PARAM`（选项冲突） | `reuse_existing_session==1` 且 `global_options_json`/`external_weight_dir` 非空（GE 首次生效语义下必然不生效，不静默忽略）；`build_options_json`/`global_options_json` 非 JSON 对象或含非字符串值 |
| `INVALID_PARAM`（builder 前置） | `ModelArtifactBuilder::Build` 传入空指针 / `TdArtifactOutput` 为空 |
| `FAILED` | GE（含 `aclgrphBuildInitialize`）/ACL/编译器/dlopen 失败 |
| `INVALID_PARAM`（切图 Error） | `PartitionError` 携带 `ValidationResult`，逐条 `TDLOGE` 后转 `INVALID_PARAM` 返回 |

## 安全检查

### 编码军规

参考 GE 编码军规与 AGENTS.md（`-Wall -Wextra -Werror` 零警告、`DELEGATE_COMMON_FLAGS`、Google C++ Style、≤5 参数/≤50 行）。

### 编码检查项

| **检查项** | **检查项说明** | **是否涉及** |
| ---------- | -------------- | :----------- |
| 是否涉及资源生命周期管理 | None | 是 |
| 是否创建新线程 | 否 | None |
| 是否跨 ABI 边界传播异常 | None | 是（已消除） |
| 是否处理不可信输入 | None | 是 |

## 兼容性检查

- **老 annotated.epair 在新版本**：无 `epair_kind` 字段 → `kAnnotated`，存量 JIT 与 Python 路径行为不变（`EpairManifest` 新增字段带默认值，老 manifest 正常构造；回归用例覆盖）
- **新 deployable.epair 在老版本**（不含本设计的 torch_delegate）：ge_aot deployable 不含 `data/weights/**`，老版本 `EpairModelLoader` / `torch.export.load` 因缺权重数据记录**明确失败**——不再承诺整图 JIT 兼容，这是不重复存储权重的已知代价（见关键决策表）；老 Python `epair_load` 读取其 manifest 会因未知字段抛 `TypeError`（可接受，老版本本就不具备 deployable 语义）；ge_jit deployable 全量继承，老版本行为同前（仍可整图 JIT）
- **新版本 Python 对 deployable**：元数据经 `read_epair_manifest(path)` 读取（只解析 `extra/epair_manifest.json`，不加载 EP）；`epair_load` 对 ge_aot deployable 抛 `ValueError`（缺权重数据记录，无法还原 `EpairContents.ep`），对 ge_jit deployable 可完整加载且 `EpairContents.ep` 仅 CPU 可执行——deployable 的正式执行入口是 `load_epair` / `td::aot`；`reader.py` 对 `layout_version` 高于已知版本的 deployable 抛带升级提示的 `ValueError`，不再以 dataclass `TypeError` 失败
- **OM1 产物跨 CANN 版本**：OM 为 CANN 版本敏感产物，manifest 记录 `cann_build_version`；`LoadEpair` 校验运行侧 CANN 与构建版本主版本一致，不一致时 `TDLOGW` 警告（不阻断，ACL 加载失败时报错兜底）；加载失败时错误信息附带两侧版本（见错误处理），把"裸 ACL 错误码"翻译成可操作的版本不匹配提示
- **OM2 产物**：模型 SO 与 Executor 间遵循 GE OM2 ABI 规则，`struct_size` 探测保证前后向兼容；GE 老版本运行时无 `GertModel*` 消费需求（该能力仅 torch_delegate runner 使用），dlsym 失败明确报错
- **runner.so 与 runtime 版本**：manifest `runtime_api_version` **单向**校验——大于运行侧 `TD_AOT_ABI_VERSION` → `LoadEpair` 报错并提示升级 torch_delegate；小于等于 → 放行。不得用 `!=`：runner C ABI 的 `struct_size` 尾部扩展机制本就是为"新运行侧跑老 runner"设计的，双向判等会在 ABI 升到 v2 后把 v1 的老 deployable 全部拒掉，正是 BC 要保护的场景。与 `layout_version` 同一套判定逻辑
- **GE 离线会话**：对 GE 仓存量代码零修改，本设计仅新增 API 调用方。遵守 GE 语义：`aclgrphBuildInitialize` 首次生效（GELib 已初始化时传入选项被忽略且返回成功）、`aclgrphBuildFinalize` 等价 `GELib::Finalize()`（拆除进程级 GELib）。默认模式 `CompileDeployable` 独占一次配对；同进程存在 `GeSession`/TorchAir/外部离线会话时调用方须置 `reuse_existing_session=1`（与 GeSession 共存及外部会话存活场景验证见特性交叉 ST）
- **外置权重产物**：`external_weight_dir` 产物以 `kExternalWeight` 条目随 archive 分发，不依赖编译机目录结构；运行期 ACL 加载外置权重 OM 的目录约定以 ST 真机确认
- **归档布局版本**：`compile.layout_version` 大于运行侧已知版本 → `LoadEpair` 报 `INVALID_PARAM`（前向不兼容明确失败）；小于 → 按对应旧布局解析。演进规则见功能需求 5 的 3d'
- **Python API 稳定性**：`aot.py` 是对外稳定入口；其下 `*_c.h` 内部桥不承诺兼容，桥的变更必须在同一 PR 内由 `aot.py` 吸收，Python 调用方不直接依赖桥符号

## DT设计

### 测试边界

- **测试入口**：
  - UT：`EpairPartitioner::Partition`（内存切图）、`SubgraphGraphBuilder`（stub 环境构图）、`Om1ArtifactBuilder`/`ModelArtifactBuilder`（stub，产物条目与会话纪律）、`GeOfflineSession`（stub 台账）、各 Emitter（golden 对比）、`HeteroCodegen::Emit`（产物检查）、`RunnerCompiler`（真实 g++）、手写最小 runner.so 驱动 `td::aot`（stub）、`EpairCompiler::CompileDeployable` 全链路（stub）、内部 C ABI 桥 ctypes 冒烟（pytest）、`output_format="om"` 链路（stub：会话桥 / builder 桥 / 收集器 / 目录与 manifest 断言）
  - ST：真机 NPU 环境 `export → CompileDeployable → td::aot::LoadEpair/Run`，精度与性能
- **测试出口**：PartitionedGraph 结构断言 / 生成代码 golden diff / archive 条目与 manifest 断言 / runner.so 导出符号与执行状态断言 / 输出张量与 eager 逐元素比对
- **打桩模块**：`libge_runner_v2`（存量 stub 保留）、`libge_compiler`（新增 stub `tests/cpp/ge_stub/ge_compiler_stub.cc`：`aclgrphBuildInitialize/BuildModel/Finalize` 记录每次调用传入的完整 options 到台账并计数、返回可控 ModelBufferData、可按用例在指定目录落盘外置权重文件与 `meta.json`；`Build` 路径不得再以 `TORCH_DELEGATE_NO_GE_COMPILER` 整体跳过，以保证产物路径有覆盖）、`libascendcl`（存量 stub 扩展 aclmdl*/aclrtMemcpy，含句柄台账与注错）。所有 GTest fixture 沿用 `SetUp() cann_stub::Reset()` / `TearDown()` 无泄漏断言纪律

### 测试设计

**fixture 清单**（`gen_fixtures.py` 扩展；对齐真实 schema：`ascend_ir={source, ops[{name,type,input,attr,...}], mapping}`）：

| fixture | 图结构 | 用途 |
|---------|--------|------|
| `all_npu.epair` | mm+abs，全 converter | 单 NPU 子图 |
| `mixed.epair` | mm(converter) + relu(无 ascend_ir) | 2 段 NPU/CPU |
| `all_cpu.epair` | relu+relu 全 CPU | 全 CPU 段（无 npu/ 产物） |
| `npu_cpu_npu.epair` | abs→relu→abs | 3 段交替（边界传输） |
| `shared_input.epair` | mm(NPU)、relu(CPU) 共享图输入 x | 多 unit 图输入 |
| `non_adjacent.epair` | mm(NPU)→relu(CPU)→abs(NPU)，unit0 输出被 unit2 消费 | 跨段非相邻依赖 |
| `fallback_source.epair` | mm(converter) + topk(source="") | ge_aot→CPU / ge_jit→NPU 策略分叉 |
| `empty_compute.epair` | 无计算节点 | 边界场景（0 个 unit） |
| `weighted_mixed.epair` | 含 `data/weights/` 真实权重条目 + converter/CPU 混合节点 | SubgraphGraphBuilder 权重 Const；**权重条目构造复用** `gen_annotated_mm_add()`（:363）的现有实现（`p_weight`/`b_bias` + `_encode_*_tensor` 辅助函数），新增的仅是"权重 + 切图混合"组合场景 |
| `auto_func.epair` | 含 auto_functionalized_v2 节点 | CPU 段 clone base 入参后展开 |
| `bounded_dynamic.epair` | 全 converter + `range_constraints` 非空、sym 仅出现在 tensor shape、无 sym 标量输入 | 入口不拦截；`input_shape` 经 `build_options_json` 透传到 BuildModel |
| `bad_no_model_json.epair` / `bad_missing_op_type.epair` / `bad_unknown_input_kind.epair` / `bad_json.epair` | 错误注入 | PartitionError 错误码 |

**UT 用例表**：

| **测试类别** | **关键测试项** | **测试方法** | **用例类型** |
| ------------ | -------------- | ------------ | ------------ |
| 功能-切图 | all_npu：1 个 NpuSubgraph，node_indices 全量、边界空 | Partition 后断言 units 结构 | UT |
| 功能-切图 | mixed：NpuSubgraph + CpuSegment 各 1，边界 inputs/outputs 精确（mm_1 双向出现） | 结构断言 | UT |
| 功能-切图 | npu_cpu_npu：3 units 交替；unit0 输出仅入 unit2（non_adjacent 规则） | 结构断言 | UT |
| 功能-切图 | shared_input：x 同时出现在两个 unit 的 inputs | 结构断言 | UT |
| 功能-切图 | fallback_source：policy=fallback_to_npu(false) → CPU 段；true → NPU 段 | 双策略断言 | UT |
| 功能-切图 | graph_input/output_names 来自 placeholder/output 节点 | 与 EP JSON 对照断言 | UT |
| 功能-切图 | bad_*：四种错误注入分别抛 PartitionError 且 code 匹配、validation.ok==false | 异常断言 | UT |
| 功能-切图 | empty_compute：0 units + 图输入直通图输出（合法） | 结构断言 | UT |
| 功能-构图 | weighted_mixed：SubgraphGraphBuilder 产出 Graph 的 Data/Const/算子/NetOutput 数量与类型 | ge stub 图遍历断言 | UT |
| 功能-构图 | 子图 Data 节点 dtype/shape 与 ParsedModel tensor meta 一致 | 断言 | UT |
| 功能-构图 | 全 NPU fixture：子图 Graph 与存量 GeGraphBuilder 整图 Graph 节点集合等价（回归锚点） | 图 diff | UT |
| 功能-编译产物 | Om1ArtifactBuilder（stub）：Build 返回 entries，entry_count==1、kind==kOm、logical_name==npu/subgraph_0.om、file_mode==0644、字节 == stub 注入内容；Build 自身触发 Initialize/Finalize **0 次**；archive 出现 npu/subgraph_0.om | stub 台账断言 | UT |
| 功能-会话纪律 | GeOfflineSession：默认模式 CompileDeployable Initialize/Finalize 各恰好 1 次（npu_cpu_npu 多子图 fixture 亦然，不得按子图配对）；reuse_existing_session=1 → 0 次 | stub 台账断言 | UT |
| 功能-会话纪律 | reuse_existing_session=1 且 global_options_json/external_weight_dir 非空 → INVALID_PARAM，不进入切图 | 入口校验断言 | UT |
| 功能-选项分层 | Initialize 台账含 global_options_json 全部键 + ge.externalWeightDir，不含 build_options_json 的键；Initialize 台账含 ge.socVersion；BuildModel 台账含 ge.exec.precision_mode、build_options_json 全部键（如 input_shape/ge.externalWeight），不含 global 键 | stub 台账断言 | UT |
| 功能-选项分层 | build_options_json / global_options_json 非 JSON 对象或含非字符串值 → INVALID_PARAM（不静默忽略） | 入口校验断言 | UT |
| 功能-外置权重 | stub 在 external_weight_dir 落盘 2 个权重文件 + meta.json：archive 含 2 个 kExternalWeight 条目（npu/subgraph_0/ 前缀）、不含 meta.json、构建后目录已清空；下一子图构建不残留 | archive 条目断言 | UT |
| 功能-对外 builder | ModelArtifactBuilder：nm 检查导出符号无 STL（std::string/std::vector）；TdArtifactOutput 条目在下一次 Build 前有效；TdIsOm2ArtifactSupported 与入口校验结论一致 | 符号/断言 | UT |
| 功能-C ABI 桥 | epair_compiler_c / model_artifact_builder_c：ctypes 创建→调用→销毁冒烟，LastError 串非空（含阶段与状态码名） | pytest（tests/python/） | UT |
| 功能-C ABI 桥 | aot_runner_c：ctypes 构造 TdAotTensorDesc → Run → 输出 desc（addr/size/dtype/dims）回读；has_cpu_segment=true 且 libtorch_cpu 不可达 → 加载失败并提示安装 | pytest（tests/python/） | UT |
| 功能-Python AOT | aot_compile：AotCompileOptions→TdCompileOptions 映射（dict→JSON）；reuse_existing_session 与全局选项冲突 → ValueError；output 已存在且未 overwrite → FileExistsError；状态码→异常映射 | pytest（无 CANN 可跑） | UT |
| 功能-Python 导出 | epair_save：默认参数产物与改动前字节级一致（回归）；output_format=aot 产物与 aot_compile 逐字节一致；origin + 非空 configs → ValueError；非法 output_format → ValueError；configs 未知键 → TypeError | pytest（无 CANN 可跑） | UT |
| 功能-om 导出 | epair_save(output_format="om")：all_npu fixture 产出目录（subgraph_0.om + artifacts_manifest.json，entries 与文件一致）；mixed / fallback fixture → NotImplementedError（提示改用 aot，且未触发 FallbackCodegen 宿主编译）；reuse_existing_session=True 时会话桥 0 次调用；external_weight_dir 启用时目录含权重文件、不含 meta.json、收集后目录已清空 | stub 台账 + 目录断言 + pytest | UT |
| 功能-om 导出 | executorch_npu 场景：`epair_save(..., output_format="om")` 真机产物经 ACL 加载执行，与 eager 一致（FP32 误差 ≤ 1e-5）；与现行 `offline.py` 链路产物精度一致 | ST 真机 | ST |
| 功能-Python AOT | CANN 环境冒烟：ExportedProgram → aot_compile → load_epair → EpairRunner(...) 输出与 eager 一致；annotated 输入 load_epair → ValueError；with 语法 close 后再调用报错 | pytest（缺 CANN 跳过） | UT |
| 功能-动态维度 | bounded_dynamic fixture：不返回 UNIMPLEMENTED；BuildModel 台账含调用方透传的 input_shape | 入口校验 + 台账断言 | UT |
| 功能-编译产物 | aclgrphBuildModel 失败注错：CompileDeployable 返回 FAILED 且输出文件不存在 | 注错断言 | UT |
| 功能-代码生成 | CpuSegmentEmitter：mixed 的 cpu 段生成 `at::_ops::relu::call(h_mm_1);` | golden diff（golden/runner_mixed.cpp） | UT |
| 功能-代码生成 | GeAotOm1Emitter：生成 LoadFromFile/GetDesc/ExecuteAsync 调用序列 | golden diff | UT |
| 功能-代码生成 | SyncEmitter：每个设备段后恰有一行 aclrtSynchronizeStream | golden diff + 计数断言 | UT |
| 功能-代码生成 | BoundaryTransfer：npu_cpu_npu golden 含 D2H/H2D 各 1 次、Device→Device 直传无拷贝调用 | golden diff | UT |
| 功能-代码生成 | auto_func：CPU 段把带写别名的 base 入参 clone 成具名左值后展开为 wrapped 算子调用，并把返回值 / 更新后的 base 绑定为输出（不生成 `copy_` 回写） | 生成代码字符串断言 + 生成代码经 g++ 编译 + 与 ATen eager 数值比对 | UT |
| 功能-代码生成 | 纯 NPU 模型 runner.cpp 不含 ATen include；ge_jit runner 含 torch_delegate_backend 链接声明 | 文本断言 | UT |
| 功能-打包 | EpairArchiveWriter：CopyFrom 后新 archive 条目集合 == (输入 − `data/weights/**` − `data/constants/**` − 旧 manifest) ∪ {runner.so, `npu/**`, 新 manifest}（ge_aot）；backend=ge_jit 时 `data/**` 保留；manifest `inherits_weights` 与实际一致；`read_epair_manifest` 可读新 manifest，`epair_load` 对 ge_aot deployable 抛 ValueError | C++ 断言 + pytest | UT |
| 功能-打包 | manifest：epair_kind/compile 段字段完整、build_id 稳定（同输入两次编译一致） | JSON 断言 | UT |
| 功能-打包 | Kind()：deployable→kDeployable；老 annotated（无字段）→kAnnotated；manifest 缺失→kAnnotated；runner.so 存在但无 epair_kind 字段 / epair_kind 值未知 → kInvalidKind | 断言 | UT |
| 功能-布局版本 | manifest 写入 layout_version=1 且 subgraphs[].files[] 与实际条目一致；LoadEpair：layout_version=2 → INVALID_PARAM；缺省视为 1；cann_build_version 主版本不一致 → TDLOGW 且不阻断 | manifest 断言 + 注错 | UT |
| 功能-布局版本 | runtime_api_version 单向校验：等于 TD_AOT_ABI_VERSION → 放行；大于 → INVALID_PARAM（提示升级）；ABI 升版后补"旧版本 deployable 仍可加载"用例 | manifest 断言 | UT |
| 功能-打包 | Python manifest 兼容：deployable manifest（含 epair_kind/compile）经 `read_epair_manifest` 读取不抛 TypeError 且旧字段值正确；老 annotated manifest 构造 `EpairManifest` 行为不变；`epair_load` 对 ge_aot deployable → ValueError（缺权重提示）；`layout_version=2` → ValueError 且消息含升级提示（不是 TypeError） | pytest（tests/python/） | UT |
| 功能-RunnerCompiler | 真实 g++ 编译 golden runner.cpp → runner.so 存在且导出三个 TdAotModel* 符号（nm/dlsym 检查） | 编译 + dlsym | UT |
| 功能-RunnerCompiler | 编译器路径 TD_RUNNER_CXX 覆盖生效；编译失败透传 stderr | 环境变量 + 注错 | UT |
| 功能-RunnerCompiler | 含 CPU 段时 g++ 命令含 `-D_GLIBCXX_USE_CXX11_ABI=<值>`，且该值来自编译定义（与 backend 自身取值一致），源码中无独立字面量 | 命令行断言 + 源码检查 | UT |
| 功能-td::aot | 手写最小 runner.so fixture（测试源码编译产物）：LoadEpair→GetInfo→Run→Unload 状态机全通 | dl 驱动断言 | UT |
| 功能-td::aot | annotated 输入 LoadEpair → INVALID_PARAM；runner.so 缺符号 → FAILED 且临时目录已清理 | 注错断言 | UT |
| 功能-td::aot | TdAotModelRun 返回非 0 → Run 按白名单映射（2 → INVALID_PARAM，其余 → INTERNAL_ERROR，不透传 4 以免误报 UNIMPLEMENTED）；Unload 后 Run → INVALID_PARAM | 状态机断言 | UT |
| 功能-全链路 | CompileDeployable(stub)：mixed fixture → deployable 结构完整（条目/manifest/符号）；再次 LoadEpair+Run（stub runner）状态机通过 | 端到端断言 | UT |
| 功能-全链路 | model_format=om2（GE 能力缺失）→ UNIMPLEMENTED；含 sym 标量 fixture → UNIMPLEMENTED | 入口校验断言 | UT |
| 功能-共存 | deployable 输入 CompileDeployable → INVALID_PARAM | 断言 | UT |
| 兼容性 | 存量回归：test_epair_model_loader / test_ge_graph_builder / 全部 Python pytest 原样通过 | CI 全量 | UT |
| 兼容性 | 公共组件重构回归：fallback_codegen 迁移到 runner_compiler/temp_dir/dynlib 后，test_fallback_codegen 全部用例原样通过、`TORCH_DELEGATE_KEEP_ARTIFACTS` 行为不变 | CI 全量 | UT |
| 兼容性 | ge_aot deployable 输入 `EpairModelLoader` → 构造失败且 `GetInitStatus` 指明缺权重条目（不静默、不崩溃）；ge_jit deployable 整图 JIT 成功 | stub 端到端 | UT |
| 兼容性 | ge_jit 路径：fallback_source fixture CompileDeployable → runner Init 重建图 + AddGraph/CompileGraph stub 台账正确 | stub 台账 | UT |
| 内存 | 全部新 UT 在 ASAN 下通过；cann_stub TearDown 断言模型/流/内存台账清零 | ASAN | UT |
| 精度 | all_npu / mixed / npu_cpu_npu 三类模型：td::aot 输出 vs torch eager 逐元素误差 ≤ 1e-5（FP32） | ST 真机 | ST |
| 精度 | ge_aot 与 ge_jit 双后端输出一致 | ST 真机 | ST |
| 性能 | 全 NPU 模型 deployable 执行耗时 ≤ EpairModelLoader JIT 路径稳态耗时（排除首次编译） | ST 真机基线 | ST |
| 特性交叉 | fallback 节点 + ge_aot：CPU 段执行结果与 ge_jit 入图执行结果一致（精度等价验证降级策略） | ST 真机 | ST |
| 特性交叉 | 同进程先 CompileDeployable（aclgrph 路径）再使用 EpairModelLoader（GeSession 路径）互不干扰 | ST 真机 | ST |
| 特性交叉 | 外部离线编译会话存活（已 aclgrphBuildInitialize + externalWeightDir）时，同进程 CompileDeployable(reuse_existing_session=1) 成功，且外部会话随后仍可 build（GELib 未被拆除） | ST 真机 | ST |
| 特性交叉 | GeSession 存活时 CompileDeployable(reuse_existing_session=1) 成功，且 JIT 路径随后仍可执行 | ST 真机 | ST |
| 功能-外置权重 | external_weight_dir 启用：deployable 含 kExternalWeight 条目，真机 LoadEpair+Run 精度与内嵌权重版本一致（FP32 误差 ≤ 1e-5） | ST 真机 | ST |

**ST 示例工程**：新增 `examples/deployable_e2e/`（对齐 `examples/accuracy_compare` 结构）：`export_and_compile.py`（导出+调用编译工具）→ `run_deployable.cc`（td::aot 加载执行）→ `compare.py`（与 eager 对比），`run.sh` 串联。

### 测试框架设计

沿用现有 GTest + stub + pytest 框架与 `build_test.sh`（ASAN 默认开启）流程；新增 golden 快照目录 `tests/cpp/golden/`（生成代码格式化后逐行 diff，格式化器固定为 `clang-format` 仓库配置，避免空白噪声）；runner 编译 UT 通过 `TD_RUNNER_CXX` 在无 g++ 环境跳过（`GTEST_SKIP`，CI 环境强制启用）。

## 验收标准

1. `all_npu` 模型：`export_to_epair → EpairCompiler::CompileDeployable(ge_aot/om)` 产出 deployable.epair，含 `runner.so` 与 `npu/subgraph_0.om`；`td::aot::LoadEpair/Run` 真机执行输出与 torch eager 逐元素一致（FP32 误差 ≤ 1e-5）
2. `mixed`（NPU+CPU）模型：CPU 段经 `at::_ops` 执行、跨段 D2H/H2D 边界传输正确，端到端精度达标；纯 NPU 模型 runner.so 不依赖 libtorch（`ldd` 断言）
3. `npu_cpu_npu` 交替模型：3 个 unit 按拓扑序执行，`non_adjacent`/`shared_input` 边界语义正确
4. fallback 节点（source==""）：ge_aot 下进 CPU 段且编译期 `TDLOGW` 打印降级清单；ge_jit 下入图执行为后续版本目标，本迭代不交付
5. 切图错误注入四类（missing model.json / missing op_type / unknown input kind / invalid json）均抛 `PartitionError` 且错误码正确，不产生输出文件
6. stub 全链路 UT（含新增 ge_compiler stub 与 aclmdl 扩展）全部通过；ASAN 构建零内存错误；cann_stub 泄漏断言全部清零
7. 存量回归：`EpairModelLoader` 全部既有用例、`tests/python/` 全部 pytest 原样通过；老 annotated.epair（无新字段）行为不变；ge_aot deployable 不含 `data/weights/**`、`data/constants/**`（archive 条目断言，权重只存一份），输入存量 `EpairModelLoader` 时明确报错而非静默
8. Python manifest 兼容：`read_epair_manifest` 读取 deployable manifest 不抛 `TypeError` 且旧字段语义不变；`epair_load` 对 ge_aot deployable 抛带缺权重提示的 `ValueError`、对 annotated 行为不变；`export_to_epair` 产出的 annotated manifest 与改动前字节级一致（不写新字段）；`layout_version` 高于已知版本时抛带升级提示的 `ValueError`
9. 公共组件重构回归：`fallback_codegen` 迁移到 `runner_compiler`/`temp_dir`/`dynlib` 公共组件后，`test_fallback_codegen` 全部用例与 `TORCH_DELEGATE_KEEP_ARTIFACTS` 行为原样通过
10. OM2：`model_format=="om2"` 在 GE 能力缺失环境返回 `UNIMPLEMENTED` 且日志明确；GE 能力就绪后按本文档消费侧接口（dlsym `GertModelLoad/RunAsync/Unload`）接入无需修改 torch_delegate 其余模块
11. GE 仓存量代码零修改（交付时以 GE 仓 diff 为空作为检查项）
12. 产物形态：`ModelArtifactBuilder` 对外头（`model_artifact_builder.h`）可用，`Build` 返回 entries（OM1 单条目、`kind==kOm`、`file_mode==0644`），`nm` 检查无 STL 符号泄露；`epair_compiler_c` / `model_artifact_builder_c` 内部桥可被 ctypes 调用
13. GE 会话纪律（stub 台账）：`Om1ArtifactBuilder::Build` 触发 Initialize/Finalize 0 次；`CompileDeployable` 默认模式各恰好 1 次（多子图亦然）；`reuse_existing_session=1` 时 0 次且与全局选项冲突返回 `INVALID_PARAM`；ST 真机验证外部离线会话与 GeSession 在 reuse 模式下不被拆除
14. 选项分层：`global_options_json` 键仅出现在 Initialize 台账，`build_options_json` 键仅出现在 BuildModel 台账；`external_weight_dir` 启用时产物以 `kExternalWeight` 条目进入 archive（不含 meta.json）且真机可加载；build_id 覆盖全部选项字段
15. Python 导出与 AOT 入口：`epair_save(contents, f)` 默认参数产物与改动前字节级一致；`epair_save(..., output_format="aot", configs=…)` 与 `aot_compile` 产物逐字节一致，一步式 `ExportedProgram` → deployable.epair；`load_epair` 返回 `EpairRunner`，`__call__(torch.Tensor…)` 输出与 eager 一致（FP32 误差 ≤ 1e-5）；`has_cpu_segment=true` 且无 libtorch 时**加载期**报错；纯 NPU 模型的 Python 执行路径不依赖 libtorch
16. 后向兼容：`compile.layout_version` 与 `subgraphs[].files[]` 写入且与实际条目一致；`LoadEpair` 对更高 `layout_version` 明确报 `INVALID_PARAM`、对 `cann_build_version` 主版本不一致 `TDLOGW`；`Kind()` 对无 `epair_kind` 却含 `runner.so` 的归档返回 `kInvalidKind`；`runtime_api_version` 为单向校验（仅大于运行侧版本才拒绝）
17. executorch 导出 OM：`epair_save(..., output_format="om")` 对全 NPU 图产出 `subgraph_0.om`（及启用时的外置权重文件）与 `artifacts_manifest.json`，真机经 ACL 加载执行精度达标（FP32 误差 ≤ 1e-5）；含 CPU 段 / fallback 的图 → `UNIMPLEMENTED` 且未触发 FallbackCodegen 宿主编译；默认模式会话 init/finalize 各恰好 1 次、`reuse_existing_session=True` 时 0 次（stub 台账）；executorch_npu 现行 `offline.py` 链路可由其替代
