# EpairModelLoader

## Overview<a id="section_overview"></a>

`EpairModelLoader` is the core C++ class of TorchDelegate. It encapsulates the complete workflow of parsing a `.epair` archive, building a GE Graph, compiling, and executing. The class uses the PIMPL pattern to hide implementation details and keeps a stable ABI.

TorchDelegate also provides a [Python API](python_api.md) for model export, saving, and loading, including conversion of PyTorch `ExportedProgram` into `.epair` files.

Header and library files are distributed with the whl. After installation they are located at `<site-packages>/torch_delegate/inc/torch_delegate/` and `<site-packages>/torch_delegate/lib/`, and the CMake configuration package is at `<site-packages>/torch_delegate/lib/cmake/TorchDelegate/`. C++ projects integrate through `find_package(TorchDelegate)`; the prefix is obtained via `torch-delegate-config --cmake-prefix` (or `torch_delegate.cmake_prefix()`). `LD_LIBRARY_PATH` must be configured manually at runtime. See the [Build guide](../guide/build.md).

**Data flow:**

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
.epair file (ZIP Archive)
    │ [C++] EpairModelLoader(archive_path)
    ▼
Compile & NPU inference
    │ Compile(options) → CreateInstance({}, stream, instance) → instance->RunModelWithStreamAsync(...)
    │ CompileAndLoad() → RunModel() / RunModelWithStreamAsync()
    ▼
Inference results
```

---

## C++ API<a id="section_cpp_api"></a>

### Class index<a id="section_class_index"></a>

- **[Status codes](#section_status)**
- **[EpairModelLoader constructor](#section_constructor)**
- **[Process lifetime and explicit instances](#section_instances)**
- **[GetModelInfo and ModelInfo](#section_model_info)**
- **[CompileAndLoad](#section_compile_and_load)**
- **[RunModel](#section_run_model_sync)**
- **[RunModelWithStreamAsync](#section_run_model)**
- **[GetGEGraph](#section_get_ge_graph)**
- **[GetInitStatus](#section_get_init_status)**

---

### Status codes<a id="section_status"></a>

#### Header/library<a id="section_status_files"></a>

- Header: `#include <torch_delegate/td_types.h>`
- Library: `libtorch_delegate_backend.so`

#### Description<a id="section_status_desc"></a>

`td::Status` is a type alias of `int64_t` used for return values of the TorchDelegate C++ API.

#### Status code definitions<a id="section_status_def"></a>

<a id="table_status"></a>
| Constant | Value | Description |
| --- | --- | --- |
| `td::SUCCESS` | 0 | Operation succeeded |
| `td::FAILED` | 1 | Generic failure |
| `td::INVALID_PARAM` | 2 | Invalid parameter |
| `td::INTERNAL_ERROR` | 3 | Internal error |
| `td::UNIMPLEMENTED` | 4 | Feature not implemented |

---

### EpairModelLoader constructor<a id="section_constructor"></a>

#### Header/library<a id="section_constructor_files"></a>

- Header: `#include <torch_delegate/epair_model_loader.h>`
- Library: `libtorch_delegate_backend.so`

#### Description<a id="section_constructor_desc"></a>

Constructs a model loader from a `.epair` archive. Construction immediately parses the archive contents and builds the GE Graph, but does not compile. If initialization fails, the error state is recorded internally and no exception is thrown.

#### Prototype<a id="section_constructor_proto"></a>

```cpp
explicit EpairModelLoader(const char *archive_path)
```

#### Parameters<a id="section_constructor_params"></a>

<a id="table_constructor"></a>
| Parameter | Input/Output | Description |
| --- | --- | --- |
| archive_path | Input | Path to the `.epair` archive file; must be non-null. Relative and absolute paths are supported; a relative path is resolved against the process's current working directory (CWD). |

#### Constraints<a id="section_constructor_constraints"></a>

- `archive_path` must point to a valid `.epair` file (a ZIP archive produced by `epair_save()`); relative and absolute paths are supported
- Check [GetInitStatus](#section_get_init_status) after construction. A null path pointer returns `INVALID_PARAM`, an invalid archive or graph returns `FAILED`, and failure to allocate the Loader implementation returns `INTERNAL_ERROR`.

---

### Process lifetime and explicit instances<a id="section_instances"></a>

Set up the ACL device and context, then call `td::Initialize(global_options)` once per process. Both explicit instances and the single-instance API can use this initialization. Finish all asynchronous work and release outputs, instances, and Loaders before calling `td::Finalize()` once. Check both return values before proceeding. Release the ACL device last. `GetInitStatus()` reports archive parsing and graph construction for one model.

```cpp
#include <acl/acl_rt.h>
#include <torch_delegate/epair_model_loader.h>

// Both streams belong to the current context. The returned handles can outlive the Loader.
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

- Call `Compile` once per Loader to prepare the first graph. A second successful compilation is disallowed. Choose either `Compile` or `CompileAndLoad` for a given Loader.
- The optional [GetModelInfo](#section_model_info) query works before and after compilation. An unavailable backend summary does not prevent compilation, loading, or execution.
- Call `CreateInstance({}, stream, out)` when there are no load options. The first instance loads the prepared graph. Each additional instance builds a fresh graph from the same open archive, registers it in the shared session, compiles it or reads the cache, and loads it. Avoid modifying the archive in place while the Loader is alive. Replacing the file atomically leaves an existing Loader using the previous archive. The backend manages execution memory.
- Additional instances on the same Loader reuse the fallback operators registered when building the first graph. Separate Loaders may register the same operators again.
- Each creation is independent. A failed call leaves `out` unchanged and can be retried. In the example, if creating the second instance fails, the caller still owns the first one. Instances can outlive their Loader.
- Use the same context for the execution stream and the GE model. On CANN 9.2.0, call `aclrtSetDevice(device_id)`, create the stream in the current context, and set that context on each worker thread. A stream created in a separate context on the same device can trigger `107004` (model outside the current context). Context recovery after a load failure does not move the model or the stream.
- Before passing an explicit load stream, set its ACL context on the calling thread. TD saves the current context before calling GE. If the lookup fails, TD returns `td::FAILED` without submitting a new load. Passing `nullptr` skips context capture for the new load.
- The first call submitted to the backend sets the execution mode, even if execution fails. Retry in the same mode. If TD rejects input during local validation, the mode remains open. This rule also applies to the default instance created by `CompileAndLoad`.
- Synchronize an explicit load stream before switching streams or running synchronously for the first time. Pick one execution mode per instance. The application coordinates access, thread contexts and stream dependencies. Different instances can submit asynchronously to separate streams. GE currently uses a process-wide try-lock for synchronous `RunGraph`. Concurrent calls can return `GE_SESS_ALREADY_RUNNING` even across sessions, which TD reports as `FAILED`.
- For asynchronous execution, empty `td::Tensors outputs` requests runtime allocation. After synchronization, use the returned shapes, types, and storage formats to calculate the valid byte counts. For a preallocated buffer, keep its original capacity separately. Rebuild the descriptor at the original address with the maximum shape before reuse, or restore the origin shape, storage shape, and size together. Restoring only the shapes can leave the capacity too small.

**AutoFuse compatibility**　On CANN 9.2.0 with AutoFuse enabled, running A synchronously, releasing A, then creating B on the same Loader and running B asynchronously can cause GE V2 to load B twice. Creating both instances first or running both asynchronously avoided the failure in testing. For a dynamic graph with a fixed-address static input, the first asynchronous run may also lose the `ge.exec.frozenInputIndexes` setting. If you rely on that option, disable AutoFuse and verify the load logs after upgrading GE.

#### Recovering from a failed load on an explicit stream<a id="section_load_recovery"></a>

When GE fails to load a graph, `CreateInstance` and `CompileAndLoad` switch back to the original context, try to synchronize the original load stream, and return the load error. Work may still be in flight if the context switch or synchronization failed.

1. Keep the stream and context alive and follow the application's recovery procedure. TD retries synchronization in the original context before the next creation or reload. It waits for successful synchronization before removing or reloading the graph.
2. After synchronization succeeds, `CompileAndLoad` can reload the same graph. `CreateInstance` removes the old graph. If removal fails, that call returns an error and leaves `out` unchanged. The next creation attempt uses a new graph ID.
3. The Loader destructor retries synchronization. If that fails, TD retains the GE session to prevent premature release of the graph and device memory. The TD log contains `Retaining the GE session`. TD no longer accesses the stream. Wait for outstanding tasks to finish before destroying it. Keep the original context valid until `td::Finalize()` succeeds.
4. At shutdown, stop submitting work, complete device recovery, and call `td::Finalize()`. For each retained session, TD calls `aclrtSynchronizeDevice` in the original context before releasing that session. If switching contexts or synchronizing fails, TD returns an error without calling `GEFinalizeV2`. Keep ACL active, resolve the error, and retry. Calling `ge::GEFinalizeV2()` directly bypasses this protection.

#### Releasing an instance

Synchronize the streams used by the instance, finish consuming outputs, and release runtime-allocated outputs before calling `instance->Release()` or replacing a handle. Check the returned status. Serialize access to the instance, including release. After a release attempt, all aliases of that instance reject inference. Other instances remain usable.

Repeated calls to `Release()` through any alias return the original status. TD calls `RemoveGraph` only once and drops the instance's reference to the session. On failure, the graph may still be registered in the shared session, or GE may have deleted the graph node but failed to unload the model. TD cannot confirm that GE freed the resources. Record the error, drop the handle, and follow the application's recovery procedure.

If you omit explicit release, the destructor attempts to unload the instance when the last reference goes away. Calling `reset()` alone provides no unload status.

#### Options

Pass a single map to `loader.Compile(options)` to use the same entries for `GeSession` and every `AddGraph` call. This is equivalent to `loader.Compile(options, options)`. Call `loader.Compile({})` for the defaults. Use the two-argument overload to supply different values at each stage or to avoid GE warnings about session-only options during graph registration.

Both overloads add `ge.constLifecycle=session` only to the session copy when the caller omits that key. TD leaves the caller's maps unchanged. Compilation options do not carry over to `LoadGraph`.

| Argument | GE call | Examples |
| --- | --- | --- |
| `td::Initialize(global_options)` | `GEInitializeV2` | `ge.graphRunMode`, `ge.exec.precision_mode` |
| `Compile(options)` | `GeSession` and every `AddGraph` | `ge.session_device_id`, `ge.topoSortingMode` |
| First argument of `Compile(session_options, graph_options)` | `GeSession` | `ge.session_device_id`, `ge.constLifecycle`, `ge.graph_compiler_cache_dir` |
| Second argument of `Compile(session_options, graph_options)` | Each `AddGraph` | `ge.graph_key`, `ge.topoSortingMode` |
| First argument of `CreateInstance(load_options, stream, out)` | Current `LoadGraph` | `ge.exec.frozenInputIndexes`, `ge.exec.hostInputIndexes` |

When using `ge.constLifecycle=session`, ensure that constants with the same name are identical across graphs. Avoid specifying the same key in both graph and load options. The original `CompileAndLoad(options, stream)` passes its map to session creation, graph registration, and loading without adding any defaults.

Graph compilation caching is off by default. Supply both an existing writable directory (`ge.graph_compiler_cache_dir`) and a stable key (`ge.graph_key`). The backend enables caching when both are nonempty. All instances of a Loader use the same directory and key. The application can reuse compatible artifacts across Loaders or processes by providing the same directory and key. Change the key or invalidate the entry after incompatible changes to the model, weights, compilation options, or runtime environment. The application coordinates concurrent writers and cleanup.

The [two-instance example](../../../examples/explicit_model_instances/main.cpp) covers initialization, two streams, dynamic outputs, and release order. With the current wheel installed, run `bash run.sh` from `examples/explicit_model_instances` to export the model and verify the results.

---

### GetModelInfo and ModelInfo<a id="section_model_info"></a>

After successful construction, `loader.GetModelInfo(td::ModelInfoPtr &info)` returns a read-only snapshot of the model declarations. Both compilation paths leave it unchanged. The snapshot stays valid after the Loader and instances are released.

| Method | Availability and result |
| --- | --- |
| `GetNumInputs()`, `GetNumOutputs()` | After construction, return a `size_t` count. Zero-based indices follow execution tensor order. Inputs include host symbolic scalars and exclude weights and specialized constants. |
| `GetInputName(i, name)`, `GetOutputName(i, name)` | Pass a `ge::AscendString name`. After a successful query, `name.GetString()` remains valid even after releasing both the Loader and the snapshot, as long as you keep `name` unchanged. |
| `GetInputName(i, &name)`, `GetOutputName(i, &name)` | Pass a `const char *name`. The snapshot owns the returned pointer. Keep a snapshot reference while using the pointer. Do not free it. |
| `GetInputDataType(i, dtype)`, `GetOutputDataType(i, dtype)` | After construction, return the declared `td::DataType`. |
| `GetInputShape(i, shape)`, `GetOutputShape(i, shape)` | After construction, return the declared `gert::Shape`. Dynamic dimensions are `-1`. Scalars have rank zero. |
| `GetInputMaxShape(i, shape)` | After construction, return static dimensions and reliable finite upper bounds for dynamic dimensions. Missing bounds, unbounded dimensions, and unresolved compound expressions return `td::FAILED`. |

```cpp
// Both loading modes can use input bounds to plan buffers before compilation.
td::Status GetFirstInputCapacity(const td::EpairModelLoader &loader, gert::Shape &shape) {
  td::ModelInfoPtr info;
  const auto status = loader.GetModelInfo(info);
  if (status != td::SUCCESS) return status;
  if (info->GetNumInputs() == 0) return td::INVALID_PARAM;
  return info->GetInputMaxShape(0, shape);
}
```

Out-of-range indices and null name output pointers return `td::INVALID_PARAM`. Unavailable information returns `td::FAILED` only for the affected query. Failures leave output arguments unchanged.

#### Compiled output summary

`loader.GetCompiledOutputInfo(td::CompiledOutputInfo &info)` is available after `Compile` or `CompileAndLoad` succeeds. TD calls GE's `GetCompiledGraphSummary` once after compiling the first graph and before loading it. After a failed single-instance load, the result stays private until a retry succeeds. Queries remain available after the first instance is released. Both queries read host memory and can run alongside execution while the Loader remains alive.

A static graph returns `is_static_graph == true` and `output_shapes` in execution order. A dynamic graph returns `false` and an empty list. An unfinished compilation, unavailable summary, invalid static dimensions or inconsistent output count causes `FAILED` and leaves the output argument unchanged. This does not block inference. Multi-profile graphs may report the largest profile. Use the synchronized output tensors to determine actual shapes and copy sizes.

---

### CompileAndLoad<a id="section_compile_and_load"></a>

#### Header/library<a id="section_compile_and_load_files"></a>

- Header: `#include <torch_delegate/epair_model_loader.h>`
- Library: `libtorch_delegate_backend.so`

#### Description<a id="section_compile_and_load_desc"></a>

Compiles and loads the model onto the specified stream, preparing it for graph execution, including allocating and managing the memory and compute stream resources required to run the graph. If called again after the model has been compiled and loaded, the interface returns `SUCCESS` directly.

Initialize GE before creating the Loader. If GE is already initialized, skip `td::Initialize`. After `CompileAndLoad` succeeds, use either execution method on that Loader.

#### Prototype<a id="section_compile_and_load_proto"></a>

```cpp
Status CompileAndLoad(const std::map<ge::AscendString, ge::AscendString> &options, void *stream)
```

#### Parameters<a id="section_compile_and_load_params"></a>

<a id="table_compile_and_load"></a>
| Parameter | Input/Output | Description |
| --- | --- | --- |
| options | Input | Compile options; keys and values are of type `ge::AscendString`. In most cases an empty `{}` can be passed. For supported configuration items, see [options parameter description](https://gitcode.com/cann/ge/blob/master/docs/zh/api/graph_engine_api/cpp/ge/options_params/options_parameters_description.md). |
| stream | Input | ACL stream created with `aclrtCreateStream`. Passing `nullptr` leaves the load stream unspecified. Call `aclrtSynchronizeStream` on an explicit load stream before switching streams or using synchronous execution for the first run. |

#### Return value<a id="section_compile_and_load_ret"></a>

<a id="table_compile_and_load_ret"></a>
| Parameter | Type | Description |
| --- | --- | --- |
| - | td::Status | `td::SUCCESS`: compilation and loading both succeeded<br>`td::FAILED`: initialization failed (archive parsing or Graph construction failed) / Session creation failed / any of AddGraph / CompileGraph / LoadGraph failed<br>`td::INVALID_PARAM`: a null path was passed to the constructor<br>`td::INTERNAL_ERROR` indicates an allocation failure or internal exception |

#### Constraints<a id="section_compile_and_load_constraints"></a>

- Initialize GE before creating the Loader.
- The `stream` should be the same one used by subsequent `RunModelWithStreamAsync` calls; if not, call `aclrtSynchronizeStream` on the stream after `CompileAndLoad` to synchronize
- The method has two stages: compile and load. The compile stage does not allocate memory resources needed for model execution; the load stage allocates and manages memory and compute stream resources
- The Loader owns the compiled model and normally cleans it up on destruction. For failed loads on an explicit stream, follow the [recovery procedure](#section_load_recovery).

---

### RunModel<a id="section_run_model_sync"></a>

#### Header/library<a id="section_run_model_sync_files"></a>

- Header: `#include <torch_delegate/epair_model_loader.h>`
- Library: `libtorch_delegate_backend.so`

#### Description<a id="section_run_model_sync_desc"></a>

Runs the model synchronously and outputs the execution results. The interface blocks until graph execution completes; on return the output data is ready, with no further stream synchronization needed. Input tensor data may reside on the Host or Device side; the caller does not need to allocate memory for output tensors, as GE allocates Host memory automatically after execution and returns the values. This interface must be called after `CompileAndLoad` succeeds and wraps the GE synchronous interface `RunGraph`.

#### Prototype<a id="section_run_model_sync_proto"></a>

```cpp
Status RunModel(const std::vector<gert::Tensor> &inputs, std::vector<gert::Tensor> &outputs)
```

#### Parameters<a id="section_run_model_sync_params"></a>

<a id="table_run_model_sync"></a>
| Parameter | Input/Output | Description |
| --- | --- | --- |
| inputs | Input | List of input tensors. Each `gert::Tensor` must have `Shape`, `DataType`, and `Format` set correctly. Data may reside on the Host or Device side (Device-side memory is allocated via `aclrtMalloc`); SymInt/SymFloat/SymBool inputs must reside on the Host side, otherwise `INVALID_PARAM` is returned. If the data is on the Host side while the graph executes on the Device, each input is allocated and copied once when it enters the data queue, which may become a performance bottleneck for large or numerous inputs. |
| outputs | Output | List of output tensors. The caller does not need to allocate memory; pass an empty vector, and GE allocates Host memory automatically after execution and returns the values. |

#### Return value<a id="section_run_model_sync_ret"></a>

<a id="table_run_model_sync_ret"></a>
| Parameter | Type | Description |
| --- | --- | --- |
| - | td::Status | `td::SUCCESS`: run succeeded<br>`td::FAILED`: initialization failed (archive parsing or Graph construction failed) / model not loaded (`CompileAndLoad` not called or failed) / `RunGraph` failed / mixed with `RunModelWithStreamAsync` (the same instance has already called the asynchronous interface, so the call is rejected with an error)<br>`td::INVALID_PARAM`: a null path was passed to the constructor / a Device-side tensor was passed for a SymInt/SymFloat/SymBool input, or the input count is insufficient |

#### Constraints<a id="section_run_model_sync_constraints"></a>

- `CompileAndLoad` must have been called successfully first; this interface does not perform loading automatically
- The interface executes synchronously and blocks until graph execution completes; outputs can be read directly after return without calling `aclrtSynchronizeStream`
- Keep the same execution mode on an instance after its first submission.
- The same instance does not support concurrent calls from multiple threads; do not use the same instance concurrently across threads
- SymInt/SymFloat/SymBool inputs are Host-side Data nodes in the graph; the corresponding input tensors must reside on the Host side. This interface validates the placement before execution and returns `INVALID_PARAM` with a clear log when the requirement is not met
- When input tensor data resides on the Device side, its Device-side storage address must be 32-byte aligned, otherwise undefined errors may occur
- Input memory must be allocated by the caller before the call and released by the caller afterwards
- Output memory is allocated by GE on the Host side and returned with values; the caller does not need to preallocate it

---

### RunModelWithStreamAsync<a id="section_run_model"></a>

#### Header/library<a id="section_run_model_files"></a>

- Header: `#include <torch_delegate/epair_model_loader.h>`
- Library: `libtorch_delegate_backend.so`

#### Description<a id="section_run_model_desc"></a>

Runs the model asynchronously and outputs the execution results. Both input and output tensor data reside on the Device side. This interface must be called after `CompileAndLoad` succeeds.

#### Prototype<a id="section_run_model_proto"></a>

```cpp
Status RunModelWithStreamAsync(void *stream, const std::vector<gert::Tensor> &inputs,
                               std::vector<gert::Tensor> &outputs)
```

#### Parameters<a id="section_run_model_params"></a>

<a id="table_run_model"></a>
| Parameter | Input/Output | Description |
| --- | --- | --- |
| stream | Input | Specifies the Stream on which the graph runs. |
| inputs | Input | List of input tensors. Each `gert::Tensor` must have `Shape`, `DataType`, and `Format` set correctly, and the data resides on the Device side (allocated via `aclrtMalloc`); SymInt/SymFloat/SymBool inputs must reside on the Host side, otherwise `INVALID_PARAM` is returned. |
| outputs | Output | List of output tensors. Pass an empty vector; GE allocates Device memory with the built-in allocator, and the lifetime matches the graph. It must be released explicitly via `outputs.clear()` before the graph is unloaded (before `EpairModelLoader` is destroyed); if Tensors with allocated memory are passed in, GE uses that memory to store outputs, and the allocated output memory must be large enough to hold the model output data. |

#### Return value<a id="section_run_model_ret"></a>

<a id="table_run_model_ret"></a>
| Parameter | Type | Description |
| --- | --- | --- |
| - | td::Status | `td::SUCCESS`: run succeeded<br>`td::FAILED`: initialization failed (archive parsing or Graph construction failed) / model not loaded (`CompileAndLoad` not called or failed) / `RunGraphWithStreamAsync` failed / mixed with `RunModel` (the same instance has already called the synchronous interface, so the call is rejected with an error)<br>`td::INVALID_PARAM`: a null path was passed to the constructor / a Device-side tensor was passed for a SymInt/SymFloat/SymBool input, or the input count is insufficient |

#### Constraints<a id="section_run_model_constraints"></a>

- `CompileAndLoad` must have been called successfully first; this interface does not perform loading automatically
- The Device-side storage addresses of both input and output Tensors must be 32-byte aligned, otherwise undefined errors may occur
- SymInt/SymFloat/SymBool inputs are Host-side Data nodes in the graph; the corresponding input tensors must reside on the Host side. This interface validates the placement before execution and returns `INVALID_PARAM` with a clear log when the requirement is not met
- Input memory must be allocated before the call and is released by the caller afterwards
- If `outputs` is empty, output memory is allocated by GE's built-in allocator and its lifetime matches the graph; it must be released explicitly via `outputs.clear()` before the graph is unloaded. External allocators are not supported currently
- The interface returns asynchronously; outputs can only be read after synchronizing the stream via `aclrtSynchronizeStream`. If you want to read outputs immediately after the call returns (synchronous semantics), use the [RunModel](#section_run_model_sync) interface
- Keep the same execution mode on an instance after its first submission.

---

### GetGEGraph<a id="section_get_ge_graph"></a>

#### Header/library<a id="section_get_ge_graph_files"></a>

- Header: `#include <torch_delegate/epair_model_loader.h>`
- Library: `libtorch_delegate_backend.so`

#### Description<a id="section_get_ge_graph_desc"></a>

Returns an independent copy of the original graph through `CopyFrom`. The caller can add it to a GE session. Both compilation paths keep registered graphs separate from this query. After graph registration, the first query rebuilds the original graph from the open archive and may reread weights. Avoid editing the archive in place while the Loader is alive.

#### Prototype<a id="section_get_ge_graph_proto"></a>

```cpp
Status GetGEGraph(ge::Graph *graph) const
```

#### Parameters<a id="section_get_ge_graph_params"></a>

<a id="table_get_ge_graph"></a>
| Parameter | Input/Output | Description |
| --- | --- | --- |
| graph | Output | Output parameter; must be non-null. This interface returns a copy of the internal Graph, and the caller takes ownership of the returned Graph. |

#### Return value<a id="section_get_ge_graph_ret"></a>

<a id="table_get_ge_graph_ret"></a>
| Parameter | Type | Description |
| --- | --- | --- |
| - | td::Status | `td::SUCCESS`: retrieval succeeded<br>`td::FAILED`: initialization failed (archive parsing or Graph construction failed) / internal Graph is empty / copy failed<br>`td::INVALID_PARAM`: a null path was passed to the constructor / a null `graph` output pointer was passed after successful initialization |

#### Constraints<a id="section_get_ge_graph_constraints"></a>

- The constructor must have completed successfully (model initialization succeeded)
- The `graph` pointer must be non-null and must be a valid Graph object
- The returned Graph is a copy; the caller owns it
- **Inputs are consistent with the EP JSON**: after the internal GE Graph is built, no additional graph optimization pass runs. The number, index, and shape of Data nodes in the graph are consistent with the input definitions in the EP JSON, and `RunGraph` inputs can be constructed directly from the input signature in the EP JSON

---

### GetInitStatus<a id="section_get_init_status"></a>

#### Header/library<a id="section_get_init_status_files"></a>

- Header: `#include <torch_delegate/epair_model_loader.h>`
- Library: `libtorch_delegate_backend.so`

#### Description<a id="section_get_init_status_desc"></a>

Gets the construction initialization status. The constructor does not throw; when initialization fails, this interface can be used to query the specific error code to decide whether to proceed with other interfaces.

#### Prototype<a id="section_get_init_status_proto"></a>

```cpp
Status GetInitStatus() const
```

#### Return value<a id="section_get_init_status_ret"></a>

<a id="table_get_init_status_ret"></a>
| Parameter | Type | Description |
| --- | --- | --- |
| - | td::Status | `td::SUCCESS`: construction initialization succeeded<br>`td::FAILED`: initialization failed (archive parsing or Graph construction failed)<br>`td::INVALID_PARAM`: a null path was passed to the constructor<br>`td::INTERNAL_ERROR`: internal object allocation failed |

#### Constraints<a id="section_get_init_status_constraints"></a>

- This interface only queries the construction initialization status; it does not perform compilation, loading, or any other operations
- A non-`SUCCESS` return means construction initialization failed; do not proceed with subsequent interfaces such as `CompileAndLoad` / `RunModel`

---
## Related documentation<a id="section_references"></a>

- [Python API reference](python_api.md) — Complete Python-side API documentation
- [Build guide](../guide/build.md) — Environment setup and build instructions
- [epair format description](../guide/build_epair.md) — `.epair` file structure and user guide
