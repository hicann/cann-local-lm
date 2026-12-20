# EpairModelLoader<a id="ZH-CN_TOPIC_TD_EPAIR_MODEL_LOADER"></a>

## 概览<a id="section_overview"></a>

`EpairModelLoader` 是TorchDelegate的核心C++类，封装了 `.epair` 归档文件解析、GE Graph构建、编译和执行的完整流程。该类使用PIMPL模式隔离实现细节，且对外ABI稳定。

同时，TorchDelegate提供 [Python API](python_api.md) 用于模型导出、保存和加载，支持将PyTorch `ExportedProgram` 转换为 `.epair` 文件。

头文件与库文件随whl分发，安装后位于 `<site-packages>/torch_delegate/inc/torch_delegate/` 与 `<site-packages>/torch_delegate/lib/`，CMake配置包位于 `<site-packages>/torch_delegate/lib/cmake/TorchDelegate/`。C++工程通过 `find_package(TorchDelegate)` 接入，前缀由 `torch-delegate-config --cmake-prefix`（或 `torch_delegate.cmake_prefix()`）获取；运行期需手动配置 `LD_LIBRARY_PATH`。详见 [构建指南](../guide/build.md)。

**数据流：**

```text
PyTorch Model
    │ torch.export.export()
    ▼
ExportedProgram
    │ [Python] export_to_epair()
    ▼
EpairContents
    │ [Python] epair_save()
    ▼
.epair 文件 (ZIP Archive)
    │ [C++] EpairModelLoader(archive_path)
    ▼
编译 & NPU 推理
    │ Compile(options) → CreateInstance({}, stream, instance) → instance->RunModelWithStreamAsync(...)
    │ CompileAndLoad() → RunModel() / RunModelWithStreamAsync()
    ▼
推理结果
```

---

## C++ API<a id="section_cpp_api"></a>

### 类索引<a id="section_class_index"></a>

- **[Status状态码](#section_status)**
- **[EpairModelLoader构造函数](#section_constructor)**
- **[进程初始化与显式实例](#section_instances)**
- **[GetModelInfo 与 ModelInfo](#section_model_info)**
- **[CompileAndLoad](#section_compile_and_load)**
- **[RunModel](#section_run_model_sync)**
- **[RunModelWithStreamAsync](#section_run_model)**
- **[GetGEGraph](#section_get_ge_graph)**
- **[GetInitStatus](#section_get_init_status)**

---

### Status状态码<a id="section_status"></a>

#### 头文件/库文件<a id="section_status_files"></a>

- 头文件：`#include <torch_delegate/td_types.h>`
- 库文件：`libtorch_delegate_backend.so`

#### 功能说明<a id="section_status_desc"></a>

`td::Status` 是 `int64_t` 的类型别名，用于表示TorchDelegate C++ API的返回值。

#### 状态码定义<a id="section_status_def"></a>

<a id="table_status"></a>
| 常量 | 值 | 说明 |
| --- | --- | --- |
| `td::SUCCESS` | 0 | 操作成功 |
| `td::FAILED` | 1 | 通用失败 |
| `td::INVALID_PARAM` | 2 | 非法参数 |
| `td::INTERNAL_ERROR` | 3 | 内部错误 |
| `td::UNIMPLEMENTED` | 4 | 功能未实现 |

---

### EpairModelLoader构造函数<a id="section_constructor"></a>

#### 头文件/库文件<a id="section_constructor_files"></a>

- 头文件：`#include <torch_delegate/epair_model_loader.h>`
- 库文件：`libtorch_delegate_backend.so`

#### 功能说明<a id="section_constructor_desc"></a>

从 `.epair` 归档文件构造模型加载器。构造过程会立即解析归档内容并构建GE Graph，但不执行编译。初始化失败时内部记录错误状态，不抛出异常。

#### 函数原型<a id="section_constructor_proto"></a>

```cpp
explicit EpairModelLoader(const char *archive_path)
```

#### 参数说明<a id="section_constructor_params"></a>

<a id="table_constructor"></a>
| 参数名 | 输入/输出 | 说明 |
| --- | --- | --- |
| archive_path | 输入 | `.epair` 归档文件的路径，必须非空。支持相对路径和绝对路径，相对路径相对于进程当前工作目录（CWD）解析。 |

#### 约束说明<a id="section_constructor_constraints"></a>

- `archive_path` 必须指向有效的 `.epair` 文件（由 `epair_save()` 生成的ZIP归档），支持相对路径和绝对路径
- 通过 [GetInitStatus](#section_get_init_status) 查询构造状态。空路径指针返回 `INVALID_PARAM`，归档解析或构图失败返回 `FAILED`，Loader 内部对象分配失败返回 `INTERNAL_ERROR`

---

### 进程初始化与显式实例<a id="section_instances"></a>

应用在准备好 ACL 设备和 Context 后，调用一次 `td::Initialize(global_options)`。成功后可创建多个 Loader，一次初始化适用于显式实例与原有单实例两种用法。所有异步工作完成、输出消费完毕、实例和 Loader 释放后，调用一次 `td::Finalize()`，再清理 ACL 设备。请检查两个接口返回的 `td::Status`。构造函数的 `GetInitStatus()` 只报告归档与构图结果。

```cpp
#include <acl/acl_rt.h>
#include <torch_delegate/epair_model_loader.h>

// 两条流属于调用线程当前的同一 Context。返回后应用继续持有已创建的实例。
td::Status Prepare(const char *path, void *stream0, void *stream1,
                   td::ModelInstancePtr &first, td::ModelInstancePtr &second) {
  aclrtContext context = nullptr;
  if (aclrtGetCurrentContext(&context) != ACL_SUCCESS) return td::FAILED;
  td::EpairModelLoader loader(path);
  auto status = loader.GetInitStatus();
  if (status != td::SUCCESS) return status;
  const td::Options options{{"ge.session_device_id", "0"}, {"ge.topoSortingMode", "1"}};
  status = loader.Compile(options);
  if (status != td::SUCCESS) return status;
  if (aclrtSetCurrentContext(context) != ACL_SUCCESS) return td::FAILED;
  status = loader.CreateInstance({}, stream0, first);
  if (status != td::SUCCESS) return status;
  if (aclrtSetCurrentContext(context) != ACL_SUCCESS) return td::FAILED;
  return loader.CreateInstance({}, stream1, second);
}
```

- 每个 Loader 对应一份模型和一组编译选项。调用 `Compile` 准备首图，成功后即可查询编译信息。重复编译或在同一 Loader 上混用 `Compile` 和 `CompileAndLoad` 会返回失败。
- 可选的 [GetModelInfo](#section_model_info) 可在编译前后查询。后端摘要获取失败不会阻断编译、加载或执行。
- 无加载选项时调用 `CreateInstance({}, stream, out)`。首个实例加载已准备的图。追加实例从同一份已打开的归档独立构图，在共享会话内注册、编译或读取缓存并加载。Loader 存活期间请勿原地改写归档。若原子替换路径上的文件，已有 Loader 继续使用原归档。执行内存由后端管理。
- 同一 Loader 追加实例时复用首次构图时注册的 Fallback 算子。不同 Loader 之间不保证去重。
- 加载失败时 `out` 保持原值，可以再次调用。多次创建分别生效。示例中第二次创建若失败，调用方仍持有第一个实例。Loader 可以先于实例析构。
- 执行流须与 GE 模型使用同一 Context。CANN 9.2.0 实测可先调用 `aclrtSetDevice(device_id)`，从当前 Context 创建流，工作线程再切回该 Context。若流属于另建的 Context，即使设备 ID 相同，也可能报 `107004`（模型不在当前 Context）。加载失败时恢复 Context 只用于清理，不会迁移模型或流。
- 传入显式加载流前，请在调用线程设置该流所属的 ACL Context。TD 在进入 GE 前保存当前 Context，读取失败时返回 `td::FAILED`，不提交新加载。使用 `nullptr` 时无需为新加载保存 Context。
- 首次进入后端时确定同步或异步执行方式。后端执行失败后只能用同一方式重试。TD 本地校验失败时仍可重新选择执行方式。这一规则也适用于 `CompileAndLoad` 的默认实例。
- 显式流加载后，首次执行若要换流或调用同步接口，先同步加载流。同一实例选用同步或异步方式，应用负责当前线程的 Context、访问顺序和跨流依赖。不同实例可以在不同流上异步提交。当前 GE 的同步 `RunGraph` 使用进程级非阻塞锁，即使跨会话并发也可能返回 `GE_SESS_ALREADY_RUNNING`，TD 返回 `FAILED`。
- 异步执行可传入空的 `td::Tensors outputs` 请求分配。同步后检查本次输出的实际形状、格式和类型，再确定有效字节数。预分配时请单独保存原容量。再次推理前，用原地址和最大形状重建输出描述，或同时恢复 origin shape、storage shape 及 `SetSize`。仅恢复形状可能导致输出空间不足。

**AutoFuse 兼容性**　在 CANN 9.2.0 上开启 AutoFuse 后，同一 Loader 内先同步执行并释放 A、再创建 B 并首次异步执行，可能触发 GE V2 重复加载。实测预先建好两个实例或都用异步可避开该时序。动态图包含指定固定地址的静态输入时，首次异步执行还可能丢失 `ge.exec.frozenInputIndexes` 配置。依赖该配置时建议关闭 AutoFuse，升级 GE 后按实际加载日志复核。

#### 显式流加载失败后的恢复<a id="section_load_recovery"></a>

`CreateInstance` 和 `CompileAndLoad` 在 GE 加载失败后会切回原 Context，同步原加载流，并返回加载错误。若切换 Context 或同步失败，图上可能还有在途任务。

1. 保留原流和 Context，先按应用的异常恢复流程处理。下次创建或重载时，TD 先在原 Context 重试同步。同步成功前不会移图或重新加载。
2. 同步成功后，`CompileAndLoad` 可以重新加载原图。`CreateInstance` 会移除旧图。若移图失败，本次调用返回失败并保留 `out`，下次创建使用新图 ID。
3. Loader 析构时会再次尝试同步。若仍失败，TD 保留 GE 会话，避免最后一个引用析构时提前释放图和设备内存。此时 TD 日志中会记录 `Retaining the GE session`。TD 此后不再访问原流。应用仍须确认任务完成后才能销毁流，原 Context 须保持有效至 `td::Finalize()` 成功。
4. 退出时由应用停止提交并完成设备恢复，调用 `td::Finalize()`。对于保留的会话，TD 在原 Context 下调用 `aclrtSynchronizeDevice`，成功后才释放该会话。若 Context 切换或同步失败，TD 返回失败且不调用 `GEFinalizeV2`。保持 ACL 有效，排除故障后重试。直接调用 `ge::GEFinalizeV2()` 会绕过这项保护。

#### 释放实例

同步涉及该实例的流，完成输出消费并释放后端分配的输出后，调用 `instance->Release()` 并检查返回值。调用方要协调执行和释放，禁止并发操作同一实例。首次释放后，指向该实例的所有句柄均停止接受推理，其他实例仍可使用。

通过任意句柄重复调用 `Release()` 都会返回首次释放的状态。TD 只调用一次 `RemoveGraph`，随后放弃该实例对会话的引用。移图失败时，图可能仍在共享会话中，也可能已删除但模型卸载失败。此时无法确认资源已回收，请记录错误、放弃句柄，并按应用的异常恢复流程处理。

若省略显式释放，最后一个引用析构时会尝试卸载。仅调用 `reset()` 无法检查卸载状态。

#### 选项

编译选项可以放在一张表中。`loader.Compile(options)` 等价于 `loader.Compile(options, options)`，同一份配置传给 `GeSession` 和每次 `AddGraph`。使用默认配置时调用 `loader.Compile({})`。如果两个阶段需要不同的值，或要避免 GE 对会话专属选项记录加图告警，使用双参数重载分别传入。

两种重载都只在会话选项副本中补入缺省的 `ge.constLifecycle=session`，允许调用方覆盖。TD 不修改传入的选项，也不会把编译选项自动传给 `LoadGraph`。

| 调用位置 | GE 接口 | 选项示例 |
| --- | --- | --- |
| `td::Initialize(global_options)` | `GEInitializeV2` | `ge.graphRunMode`、`ge.exec.precision_mode` |
| `Compile(options)` | `GeSession` 和每次 `AddGraph` | `ge.session_device_id`、`ge.topoSortingMode` |
| `Compile(session_options, graph_options)` 的第一个参数 | `GeSession` | `ge.session_device_id`、`ge.constLifecycle`、`ge.graph_compiler_cache_dir` |
| `Compile(session_options, graph_options)` 的第二个参数 | 每次 `AddGraph` | `ge.graph_key`、`ge.topoSortingMode` |
| `CreateInstance(load_options, stream, out)` 的第一个参数 | 本次 `LoadGraph` | `ge.exec.frozenInputIndexes`、`ge.exec.hostInputIndexes` |

使用 `ge.constLifecycle=session` 时，请确保不同图上的同名常量完全相同。避免在图和加载选项中重复配置同一个键。原有 `CompileAndLoad(options, stream)` 不补默认值，继续把同一份选项传给会话、加图和加载。

图编译缓存默认关闭。传入已有可写目录 `ge.graph_compiler_cache_dir` 和稳定键 `ge.graph_key`，两者均非空时由后端启用缓存。同一 Loader 的各实例使用相同的目录和键。应用可通过相同的目录和键跨 Loader 或进程复用兼容产物。模型、权重、编译配置或运行环境发生不兼容变更时，应用应更换键或清理对应产物。应用负责协调并发写入和清理。

[完整双实例示例](../../../examples/explicit_model_instances/main.cpp) 包含初始化、两条流、动态输出和释放顺序。安装当前版本的 wheel 后，在 `examples/explicit_model_instances` 中执行 `bash run.sh` 可导出模型并校验推理结果。

---

### GetModelInfo 与 ModelInfo<a id="section_model_info"></a>

`loader.GetModelInfo(td::ModelInfoPtr &info)` 在构造成功后返回只读的模型声明。两种编译入口均不会改变这份快照。Loader 和实例释放后，持有的快照仍然有效。

| 方法 | 可查询时点及含义 |
| --- | --- |
| `GetNumInputs()`、`GetNumOutputs()` | 构造后，返回 `size_t`。索引从 0 开始，顺序与执行时的 Tensor 一致。输入包含 Host 符号标量，排除权重与已固化常量 |
| `GetInputName(i, name)`、`GetOutputName(i, name)` | 传入 `ge::AscendString name`。查询成功后，即使 Loader 和快照都已释放，仍可用 `name.GetString()` 读取名称 |
| `GetInputName(i, &name)`、`GetOutputName(i, &name)` | 传入 `const char *name`。指针由快照持有，保留快照引用即可使用，请勿释放指针 |
| `GetInputDataType(i, dtype)`、`GetOutputDataType(i, dtype)` | 构造后，读取模型声明的 `td::DataType` |
| `GetInputShape(i, shape)`、`GetOutputShape(i, shape)` | 构造后，读取声明的 `gert::Shape`。动态维保留 `-1`，标量为零维 |
| `GetInputMaxShape(i, shape)` | 构造后，静态维取声明值，动态维取可确定的有限上界。约束缺失、无界或含未解析的复合表达式时返回 `td::FAILED` |

```cpp
// 两种模式均可在编译前按输入上界规划缓冲区。
td::Status GetFirstInputCapacity(const td::EpairModelLoader &loader, gert::Shape &shape) {
  td::ModelInfoPtr info;
  const auto status = loader.GetModelInfo(info);
  if (status != td::SUCCESS) return status;
  if (info->GetNumInputs() == 0) return td::INVALID_PARAM;
  return info->GetInputMaxShape(0, shape);
}
```

索引越界或名称出参指针为空时返回 `td::INVALID_PARAM`。所需信息不可用时对应查询返回 `td::FAILED`，其他信息仍可查询。查询失败保留原出参。

#### 编译摘要

`loader.GetCompiledOutputInfo(td::CompiledOutputInfo &info)` 在 `Compile` 或 `CompileAndLoad` 成功后可用。TD 在首图编译后、加载前调用一次 GE 的 `GetCompiledGraphSummary`。单实例加载失败时暂不公开结果，重试加载成功后可查。首实例释放后仍可查询。两类查询都只读内存，可以与执行并发，调用期间须保留 Loader。

静态图返回 `is_static_graph == true` 和按执行顺序排列的 `output_shapes`。动态图返回 `false` 和空列表。编译未完成、摘要缺失、静态形状无效或数量与模型输出数不符时返回 `FAILED`，保留原出参，不影响模型执行。多档模型可能返回最大档形状。实际形状和拷贝长度以本次执行同步后的 Tensor 为准。

---

### CompileAndLoad<a id="section_compile_and_load"></a>

#### 头文件/库文件<a id="section_compile_and_load_files"></a>

- 头文件：`#include <torch_delegate/epair_model_loader.h>`
- 库文件：`libtorch_delegate_backend.so`

#### 功能说明<a id="section_compile_and_load_desc"></a>

编译并加载模型到指定流，为图执行做准备，包括申请与管理图运行所需的内存及计算流等资源。若重复调用且模型已编译加载，接口直接返回 `SUCCESS`。

创建 Loader 前完成 GE 初始化。已初始化 GE 的应用无需再次调用 `td::Initialize`。`CompileAndLoad` 成功后，可直接在 Loader 上调用两个执行入口之一。

#### 函数原型<a id="section_compile_and_load_proto"></a>

```cpp
Status CompileAndLoad(const std::map<ge::AscendString, ge::AscendString> &options, void *stream)
```

#### 参数说明<a id="section_compile_and_load_params"></a>

<a id="table_compile_and_load"></a>
| 参数名 | 输入/输出 | 说明 |
| --- | --- | --- |
| options | 输入 | 编译选项，key和value类型为 `ge::AscendString`。一般情况下可传入空 `{}`。支持的配置项参见 [options参数说明](https://gitcode.com/cann/ge/blob/master/docs/zh/api/graph_engine_api/cpp/ge/options_params/options_parameters_description.md)。 |
| stream | 输入 | 通过 `aclrtCreateStream` 创建的 ACL 流。传入 `nullptr` 表示未指定加载流。若首次执行换流或调用同步接口，请先调用 `aclrtSynchronizeStream` 同步显式加载流。 |

#### 返回值说明<a id="section_compile_and_load_ret"></a>

<a id="table_compile_and_load_ret"></a>
| 参数名 | 类型 | 说明 |
| --- | --- | --- |
| - | td::Status | `td::SUCCESS`：编译和加载均成功<br>`td::FAILED`：初始化失败（归档解析或Graph构建失败）/ Session创建失败 / AddGraph / CompileGraph / LoadGraph任一失败<br>`td::INVALID_PARAM`：构造函数传入null路径<br>`td::INTERNAL_ERROR` 表示内存分配失败或内部异常 |

#### 约束说明<a id="section_compile_and_load_constraints"></a>

- 创建 Loader 前应已完成 GE 初始化。
- `stream` 与后续 `RunModelWithStreamAsync` 使用的流推荐为同一条；若非同一条，需在 `CompileAndLoad` 后对流调用 `aclrtSynchronizeStream` 完成同步
- 该方法包含编译和加载两个步骤，编译阶段不分配模型运行所需的内存资源，加载阶段负责内存及计算流等资源的申请与管理
- 编译后的模型由 `EpairModelLoader` 持有，通常随 Loader 析构而清理。显式流加载失败时遵循[加载失败后的恢复流程](#section_load_recovery)。

---

### RunModel<a id="section_run_model_sync"></a>

#### 头文件/库文件<a id="section_run_model_sync_files"></a>

- 头文件：`#include <torch_delegate/epair_model_loader.h>`
- 库文件：`libtorch_delegate_backend.so`

#### 功能说明<a id="section_run_model_sync_desc"></a>

同步运行模型，输出执行结果。接口阻塞直到图执行完成，返回时输出数据已就绪，无需再进行流同步。输入张量数据可位于Host侧或Device侧；输出张量调用方无需分配内存，执行完成后由GE自动分配Host内存赋值返回。该接口需在 `CompileAndLoad` 成功后调用，内部封装GE同步接口 `RunGraph`。

#### 函数原型<a id="section_run_model_sync_proto"></a>

```cpp
Status RunModel(const std::vector<gert::Tensor> &inputs, std::vector<gert::Tensor> &outputs)
```

#### 参数说明<a id="section_run_model_sync_params"></a>

<a id="table_run_model_sync"></a>
| 参数名 | 输入/输出 | 说明 |
| --- | --- | --- |
| inputs | 输入 | 输入张量列表，每个 `gert::Tensor` 需正确设置 `Shape`、`DataType`、`Format`，数据可位于Host侧或Device侧（Device侧通过 `aclrtMalloc` 分配）；SymInt/SymFloat/SymBool 输入必须位于Host侧，否则返回 `INVALID_PARAM`。若数据位于Host侧而图在Device上执行，输入进入数据队列时会对每个输入做一次内存申请和拷贝，输入较大或较多时可能存在性能瓶颈。 |
| outputs | 输出 | 输出张量列表。调用方无需分配内存空间，传入空vector即可，执行完成后由GE自动分配Host内存并赋值返回。 |

#### 返回值说明<a id="section_run_model_sync_ret"></a>

<a id="table_run_model_sync_ret"></a>
| 参数名 | 类型 | 说明 |
| --- | --- | --- |
| - | td::Status | `td::SUCCESS`：运行成功<br>`td::FAILED`：初始化失败（归档解析或Graph构建失败）/ 模型未加载（`CompileAndLoad` 未调用或失败） / `RunGraph` 失败 / 与 `RunModelWithStreamAsync` 混用（同一实例已调用过异步接口，直接报错拒绝）<br>`td::INVALID_PARAM`：构造函数传入null路径 / SymInt/SymFloat/SymBool 输入传入Device侧tensor或输入个数不足 |

#### 约束说明<a id="section_run_model_sync_constraints"></a>

- 必须先调用 `CompileAndLoad` 成功，该接口不会自动完成加载
- 接口同步执行，阻塞直到图执行完成后返回，返回后可直接读取输出，无需调用 `aclrtSynchronizeStream`
- 首次提交后，同一实例不能切换同步与异步执行方式。
- 同一实例不支持多线程并发调用，请勿在多个线程中并发使用同一实例
- SymInt/SymFloat/SymBool 输入在图中为Host侧Data节点，对应的输入tensor必须位于Host侧，本接口在执行前校验placement，不满足时返回 `INVALID_PARAM` 并打印明确日志
- 输入Tensor数据位于Device侧时，其Device侧存储地址须32字节对齐，否则可能出现未定义错误
- 输入内存需在调用前由调用方申请，调用后由调用方负责释放
- 输出内存由GE自动分配在Host侧并赋值返回，调用方无需预分配

---

### RunModelWithStreamAsync<a id="section_run_model"></a>

#### 头文件/库文件<a id="section_run_model_files"></a>

- 头文件：`#include <torch_delegate/epair_model_loader.h>`
- 库文件：`libtorch_delegate_backend.so`

#### 功能说明<a id="section_run_model_desc"></a>

异步运行模型，输出执行结果。输入和输出张量数据均位于Device侧。该接口需在 `CompileAndLoad` 成功后调用。

#### 函数原型<a id="section_run_model_proto"></a>

```cpp
Status RunModelWithStreamAsync(void *stream, const std::vector<gert::Tensor> &inputs,
                               std::vector<gert::Tensor> &outputs)
```

#### 参数说明<a id="section_run_model_params"></a>

<a id="table_run_model"></a>
| 参数名 | 输入/输出 | 说明 |
| --- | --- | --- |
| stream | 输入 | 指定图在哪个Stream上运行。 |
| inputs | 输入 | 输入张量列表，每个 `gert::Tensor` 需正确设置 `Shape`、`DataType`、`Format`，数据位于Device侧（通过 `aclrtMalloc` 分配）；SymInt/SymFloat/SymBool 输入必须位于Host侧，否则返回 `INVALID_PARAM`。 |
| outputs | 输出 | 输出张量列表。调用方传入空vector即可，GE使用内置allocator分配Device内存，生命周期与图一致，需在图卸载前（析构 `EpairModelLoader` 前）通过 `outputs.clear()` 主动释放；若传入已分配内存的Tensor，则GE使用该内存存放输出，需要保证申请的输出内存足够写入模型输出数据。 |

#### 返回值说明<a id="section_run_model_ret"></a>

<a id="table_run_model_ret"></a>
| 参数名 | 类型 | 说明 |
| --- | --- | --- |
| - | td::Status | `td::SUCCESS`：运行成功<br>`td::FAILED`：初始化失败（归档解析或Graph构建失败）/ 模型未加载（`CompileAndLoad` 未调用或失败） / `RunGraphWithStreamAsync` 失败 / 与 `RunModel` 混用（同一实例已调用过同步接口，直接报错拒绝）<br>`td::INVALID_PARAM`：构造函数传入null路径 / SymInt/SymFloat/SymBool 输入传入Device侧tensor或输入个数不足 |

#### 约束说明<a id="section_run_model_constraints"></a>

- 必须先调用 `CompileAndLoad` 成功，该接口不会自动完成加载
- 输入和输出Tensor的Device侧存储地址均须32字节对齐，否则可能出现未定义错误
- SymInt/SymFloat/SymBool 输入在图中为Host侧Data节点，对应的输入tensor必须位于Host侧，本接口在执行前校验placement，不满足时返回 `INVALID_PARAM` 并打印明确日志
- 输入内存需在调用前申请，调用后由调用方负责释放
- 若 `outputs` 传空，输出内存由GE内置allocator分配，生命周期与图一致，需在图卸载前通过 `outputs.clear()` 主动释放；当前不支持外置allocator
- 接口异步返回，需通过 `aclrtSynchronizeStream` 对stream完成同步后再读取输出；若希望调用返回后即可直接读取输出（同步语义），可使用 [RunModel](#section_run_model_sync) 接口
- 首次提交后，同一实例不能切换同步与异步执行方式。

---

### GetGEGraph<a id="section_get_ge_graph"></a>

#### 头文件/库文件<a id="section_get_ge_graph_files"></a>

- 头文件：`#include <torch_delegate/epair_model_loader.h>`
- 库文件：`libtorch_delegate_backend.so`

#### 功能说明<a id="section_get_ge_graph_desc"></a>

通过 `CopyFrom` 返回构图阶段的独立副本，调用方可自行添加到 GE 会话。两种编译路径都将已提交给 GE 的图与查询分离。若构造时的图已提交，首次查询会从仍打开的归档重新构建干净的图，可能重新读取权重。Loader 存活期间请勿原地改写归档。

#### 函数原型<a id="section_get_ge_graph_proto"></a>

```cpp
Status GetGEGraph(ge::Graph *graph) const
```

#### 参数说明<a id="section_get_ge_graph_params"></a>

<a id="table_get_ge_graph"></a>
| 参数名 | 输入/输出 | 说明 |
| --- | --- | --- |
| graph | 输出 | 输出参数，必须非空。本接口拷贝内部Graph副本返回，调用方获得返回Graph的所有权。 |

#### 返回值说明<a id="section_get_ge_graph_ret"></a>

<a id="table_get_ge_graph_ret"></a>
| 参数名 | 类型 | 说明 |
| --- | --- | --- |
| - | td::Status | `td::SUCCESS`：获取成功<br>`td::FAILED`：初始化失败（归档解析或Graph构建失败）/ 内部Graph为空 / 拷贝失败<br>`td::INVALID_PARAM`：构造函数传入null路径 / 初始化成功后传入空的 `graph` 输出指针 |

#### 约束说明<a id="section_get_ge_graph_constraints"></a>

- 构造函数必须成功执行（模型初始化成功）
- `graph` 指针必须非空，必须是有效的Graph对象
- 返回的Graph是副本，调用方拥有所有权
- **输入与EP JSON一致**：内部GE Graph构建完成后不执行额外的图优化Pass，图中Data节点的数量、index、shape与EP JSON中的输入定义一致，`RunGraph` 的输入可直接按EP JSON的输入签名构造

---

### GetInitStatus<a id="section_get_init_status"></a>

#### 头文件/库文件<a id="section_get_init_status_files"></a>

- 头文件：`#include <torch_delegate/epair_model_loader.h>`
- 库文件：`libtorch_delegate_backend.so`

#### 功能说明<a id="section_get_init_status_desc"></a>

获取构造初始化状态。构造函数不抛出异常，初始化失败时可通过本接口查询具体错误码，用于判断是否继续调用其他接口。

#### 函数原型<a id="section_get_init_status_proto"></a>

```cpp
Status GetInitStatus() const
```

#### 返回值说明<a id="section_get_init_status_ret"></a>

<a id="table_get_init_status_ret"></a>
| 参数名 | 类型 | 说明 |
| --- | --- | --- |
| - | td::Status | `td::SUCCESS`：构造初始化成功<br>`td::FAILED`：初始化失败（归档解析或Graph构建失败）<br>`td::INVALID_PARAM`：构造函数传入null路径<br>`td::INTERNAL_ERROR`：内部对象分配失败 |

#### 约束说明<a id="section_get_init_status_constraints"></a>

- 本接口仅查询构造初始化状态，不执行编译、加载或其他操作
- 返回非 `SUCCESS` 时，表示构造初始化失败，不应继续调用 `CompileAndLoad` / `RunModel` 等后续接口

---
## 相关文档<a id="section_references"></a>

- [Python API参考](python_api.md) — Python侧完整API文档
- [构建指南](../guide/build.md) — 环境配置与编译指导
- [epair格式说明](../guide/build_epair.md) — `.epair` 文件结构和用户指南
