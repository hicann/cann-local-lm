/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "runtime/aot_runner_c.h"

#include <acl/acl_rt.h>
#include <exe_graph/runtime/tensor.h>
#include <graph/graph.h>

#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/logging/assert_macros.h"
#include "common/logging/logging.h"
#include "torch_delegate/epair_runner.h"

namespace {

thread_local std::string g_last_error;

// 句柄状态：td::aot 句柄 + 本次 Run 的张量/形状存储 + 实例级互斥锁。
// 由注册表以 shared_ptr 持有：重复 Unload 幂等，卸载后再调用返回 INVALID_PARAM 而不是解引用悬空指针。
struct RunnerHandle {
  std::mutex mutex;
  td::aot::RunnerHandle runner = nullptr;
  // Unload 已析构 runner（输出显存已释放、runner.so 已 dlclose）：之后的 Run / CopyOutput / Synchronize 一律拒绝。
  bool unloaded = false;
  std::vector<gert::Tensor> input_tensors;
  std::vector<gert::Tensor> output_tensors;
  std::vector<std::vector<int64_t>> output_dims;
  std::vector<std::string> output_dtype_names;
  void *last_stream = nullptr;  // 最近一次 Run 使用的 stream，CopyOutput 必须同步同一条 stream
};

std::mutex g_bridge_mutex;
std::unordered_map<TdAotRunnerHandle *, std::shared_ptr<RunnerHandle>> g_handles;

void RegisterHandle(TdAotRunnerHandle *raw, std::shared_ptr<RunnerHandle> state) {
  std::lock_guard<std::mutex> lock(g_bridge_mutex);
  g_handles.emplace(raw, std::move(state));
}

std::shared_ptr<RunnerHandle> AcquireHandle(TdAotRunnerHandle *raw) {
  std::lock_guard<std::mutex> lock(g_bridge_mutex);
  const auto it = g_handles.find(raw);
  return it == g_handles.end() ? nullptr : it->second;
}

std::shared_ptr<RunnerHandle> UnregisterHandle(TdAotRunnerHandle *raw) {
  std::lock_guard<std::mutex> lock(g_bridge_mutex);
  const auto it = g_handles.find(raw);
  if (it == g_handles.end()) {
    return nullptr;
  }
  std::shared_ptr<RunnerHandle> state = it->second;
  g_handles.erase(it);
  return state;
}

void SetLastError(std::string message, td::Status status) {
  message += ": status=";
  message += td::StatusName(status);
  g_last_error = std::move(message);
}

// 持锁后调用。并发 Unload 可能发生在本调用 AcquireHandle 之后、拿到锁之前：此时句柄结构仍由 shared_ptr 保活，
// 但 runner 已被析构。CopyOutput 直接使用 output_tensors 记录的设备地址而不经过 state->runner，若不在此拦截，
// 就会对已释放的显存做 aclrtMemcpy（UAF）。
bool EnsureNotUnloaded(const RunnerHandle &state, const char *stage) {
  if (!state.unloaded) {
    return true;
  }
  SetLastError(std::string(stage) + " failed: runner is not live (already unloaded?)", td::INVALID_PARAM);
  return false;
}

template <typename Callable>
int64_t RunGuarded(const char *stage, Callable &&callable) {
  try {
    const int64_t status = callable();
    // 成功调用清掉上一次失败遗留的错误串：LastError 只在最近一次调用失败时才有意义。
    if (status == td::SUCCESS) {
      g_last_error.clear();
    }
    return status;
  } catch (const std::exception &e) {
    TDLOGE("TdAotRunner%s exception: %s", stage, e.what());
    try {
      SetLastError(std::string(stage) + " failed: " + e.what(), td::INTERNAL_ERROR);
    } catch (...) {
    }
    return td::INTERNAL_ERROR;
  } catch (...) {
    TDLOGE("TdAotRunner%s unknown exception", stage);
    try {
      SetLastError(std::string(stage) + " failed: unknown exception", td::INTERNAL_ERROR);
    } catch (...) {
    }
    return td::INTERNAL_ERROR;
  }
}

bool DtypeFromName(const char *name, ge::DataType &out) {
  static const std::pair<const char *, ge::DataType> kTable[] = {
      {"torch.float32", ge::DT_FLOAT},  {"torch.float16", ge::DT_FLOAT16}, {"torch.bfloat16", ge::DT_BF16},
      {"torch.float64", ge::DT_DOUBLE}, {"torch.int64", ge::DT_INT64},     {"torch.int32", ge::DT_INT32},
      {"torch.int16", ge::DT_INT16},    {"torch.int8", ge::DT_INT8},       {"torch.uint8", ge::DT_UINT8},
      {"torch.bool", ge::DT_BOOL}};
  for (const auto &item : kTable) {
    if (name != nullptr && std::strcmp(name, item.first) == 0) {
      out = item.second;
      return true;
    }
  }
  return false;
}

// 与 DtypeFromName 对称：runner 输出的每个 ge::DataType 都必须能映射回 torch dtype 名，
// 否则 Python 侧会拿到 "unknown" 并在构造输出张量时抛出未受控异常。
const char *DtypeName(ge::DataType dtype) {
  switch (dtype) {
    case ge::DT_FLOAT:
      return "torch.float32";
    case ge::DT_FLOAT16:
      return "torch.float16";
    case ge::DT_BF16:
      return "torch.bfloat16";
    case ge::DT_DOUBLE:
      return "torch.float64";
    case ge::DT_INT64:
      return "torch.int64";
    case ge::DT_INT32:
      return "torch.int32";
    case ge::DT_INT16:
      return "torch.int16";
    case ge::DT_INT8:
      return "torch.int8";
    case ge::DT_UINT8:
      return "torch.uint8";
    case ge::DT_BOOL:
      return "torch.bool";
    default:
      return nullptr;
  }
}

// 与生成的 runner 代码同一构造方式：零拷贝包装调用方 device 地址。
// 空张量（size == 0）的地址允许为空；0 维标量的 dims 允许为空。
bool MakeTensor(const TdAotTensorDesc &desc, gert::Tensor &out) {
  if (desc.dtype_name == nullptr || (desc.addr == nullptr && desc.size > 0) ||
      (desc.dims == nullptr && desc.dim_count > 0)) {
    return false;
  }
  ge::DataType dtype = ge::DT_UNDEFINED;
  if (!DtypeFromName(desc.dtype_name, dtype)) {
    return false;
  }
  gert::StorageShape storage;
  for (uint64_t i = 0; i < desc.dim_count; ++i) {
    if (desc.dims[i] < 0) {
      return false;
    }
    storage.MutableOriginShape().AppendDim(desc.dims[i]);
    storage.MutableStorageShape().AppendDim(desc.dims[i]);
  }
  out.GetShape() = storage;
  out.SetDataType(dtype);
  out.MutableFormat() = gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, {});
  out.SetData(gert::TensorData(const_cast<void *>(desc.addr), nullptr, desc.size, gert::kOnDeviceHbm));
  return true;
}

void ClearOutputs(RunnerHandle &state) noexcept {
  state.output_tensors.clear();
  state.output_dims.clear();
  state.output_dtype_names.clear();
}

struct OutputResetGuard {
  RunnerHandle *state = nullptr;
  ~OutputResetGuard() {
    if (state != nullptr) {
      ClearOutputs(*state);
    }
  }
  void Dismiss() noexcept {
    state = nullptr;
  }
};

td::Status PublishOutputs(RunnerHandle &state, const TdAotRunnerRunConfig &config) {
  const size_t output_count = state.output_tensors.size();
  std::vector<std::vector<int64_t>> next_dims(output_count);
  std::vector<std::string> next_dtype_names(output_count);
  for (size_t i = 0; i < output_count; ++i) {
    const gert::Tensor &tensor = state.output_tensors[i];
    const char *dtype_name = DtypeName(tensor.GetDataType());
    if (dtype_name == nullptr) {
      SetLastError("Run failed: runner output dtype is not supported by the Python bridge", td::UNIMPLEMENTED);
      return td::UNIMPLEMENTED;
    }
    next_dtype_names[i] = dtype_name;
    const size_t dim_num = tensor.GetShape().GetOriginShape().GetDimNum();
    next_dims[i].reserve(dim_num);
    for (size_t d = 0; d < dim_num; ++d) {
      next_dims[i].push_back(tensor.GetShape().GetOriginShape().GetDim(d));
    }
  }
  // 全部校验与内存分配完成后再一次性提交，避免局部失败在 config->outputs 留下悬空指针或破坏 last_stream。
  state.output_dims = std::move(next_dims);
  state.output_dtype_names = std::move(next_dtype_names);
  state.last_stream = config.stream;
  for (size_t i = 0; i < output_count; ++i) {
    const gert::Tensor &tensor = state.output_tensors[i];
    const std::vector<int64_t> &dims = state.output_dims[i];
    config.outputs[i].struct_size = sizeof(TdAotTensorDesc);
    config.outputs[i].addr = tensor.GetAddr();
    config.outputs[i].size = tensor.GetSize();
    config.outputs[i].dtype_name = state.output_dtype_names[i].c_str();
    config.outputs[i].dim_count = dims.size();
    config.outputs[i].dims = dims.empty() ? nullptr : dims.data();
  }
  return td::SUCCESS;
}

}  // namespace

int64_t TdAotRunnerLoad(const char *deployable_epair_path, TdAotRunnerHandle **handle) {
  return RunGuarded("Load", [&]() -> int64_t {
    if (handle == nullptr || deployable_epair_path == nullptr) {
      SetLastError("Load failed: null argument", td::INVALID_PARAM);
      return td::INVALID_PARAM;
    }
    *handle = nullptr;
    std::shared_ptr<RunnerHandle> state(new RunnerHandle());
    const td::Status status = td::aot::LoadEpair(deployable_epair_path, &state->runner);
    if (status != td::SUCCESS) {
      SetLastError("Load failed", status);
      return status;
    }
    *handle = reinterpret_cast<TdAotRunnerHandle *>(state.get());
    RegisterHandle(*handle, state);
    return td::SUCCESS;
  });
}

int64_t TdAotRunnerGetInfo(TdAotRunnerHandle *handle, TdAotRunnerInfo *info) {
  return RunGuarded("GetInfo", [&]() -> int64_t {
    if (handle == nullptr || info == nullptr) {
      SetLastError("GetInfo failed: null argument", td::INVALID_PARAM);
      return td::INVALID_PARAM;
    }
    const std::shared_ptr<RunnerHandle> state = AcquireHandle(handle);
    if (state == nullptr) {
      SetLastError("GetInfo failed: runner is not live (already unloaded?)", td::INVALID_PARAM);
      return td::INVALID_PARAM;
    }
    std::lock_guard<std::mutex> lock(state->mutex);
    if (!EnsureNotUnloaded(*state, "GetInfo")) {
      return td::INVALID_PARAM;
    }
    td::aot::RunnerInfo runner_info{};
    const td::Status status = td::aot::GetInfo(state->runner, &runner_info);
    if (status != td::SUCCESS) {
      SetLastError("GetInfo failed", status);
      return status;
    }
    info->struct_size = sizeof(TdAotRunnerInfo);
    info->input_count = runner_info.input_count;
    info->output_count = runner_info.output_count;
    std::snprintf(info->backend, sizeof(info->backend), "%s", runner_info.backend);
    std::snprintf(info->model_format, sizeof(info->model_format), "%s", runner_info.model_format);
    return td::SUCCESS;
  });
}

int64_t TdAotRunnerRun(TdAotRunnerHandle *handle, const TdAotRunnerRunConfig *config) {
  return RunGuarded("Run", [&]() -> int64_t {
    if (handle == nullptr || config == nullptr) {
      SetLastError("Run failed: null argument", td::INVALID_PARAM);
      return td::INVALID_PARAM;
    }
    const std::shared_ptr<RunnerHandle> state = AcquireHandle(handle);
    if (state == nullptr) {
      SetLastError("Run failed: runner is not live (already unloaded?)", td::INVALID_PARAM);
      return td::INVALID_PARAM;
    }
    std::lock_guard<std::mutex> lock(state->mutex);
    if (!EnsureNotUnloaded(*state, "Run")) {
      return td::INVALID_PARAM;
    }
    td::aot::RunnerInfo runner_info{};
    const td::Status info_status = td::aot::GetInfo(state->runner, &runner_info);
    if (info_status != td::SUCCESS) {
      SetLastError("Run failed: GetInfo", info_status);
      return info_status;
    }
    if (config->input_count != runner_info.input_count) {
      SetLastError("Run failed: input count mismatch", td::INVALID_PARAM);
      return td::INVALID_PARAM;
    }
    // 0 输入 / 0 输出模型：对应数组指针允许为空，只在数量大于 0 时校验。
    if ((config->input_count > 0 && config->inputs == nullptr) ||
        (runner_info.output_count > 0 && config->outputs == nullptr)) {
      SetLastError("Run failed: null tensor array", td::INVALID_PARAM);
      return td::INVALID_PARAM;
    }
    if (config->output_capacity < runner_info.output_count || config->output_capacity > 1024) {
      SetLastError("Run failed: invalid output capacity", td::INVALID_PARAM);
      return td::INVALID_PARAM;
    }
    // gert::Tensor 不可拷贝（TensorData 删除了拷贝语义），只能默认构造后就地填充。
    state->input_tensors.clear();
    state->input_tensors.resize(static_cast<size_t>(config->input_count));
    for (uint64_t i = 0; i < config->input_count; ++i) {
      if (!MakeTensor(config->inputs[i], state->input_tensors[i])) {
        SetLastError("Run failed: invalid input tensor descriptor", td::INVALID_PARAM);
        return td::INVALID_PARAM;
      }
    }
    state->output_tensors.clear();
    state->output_tensors.resize(static_cast<size_t>(runner_info.output_count));
    OutputResetGuard output_guard{state.get()};
    td::aot::RunArgs args{};
    args.stream = config->stream;
    args.inputs = state->input_tensors.empty() ? nullptr : state->input_tensors.data();
    args.input_num = state->input_tensors.size();
    args.outputs = state->output_tensors.empty() ? nullptr : state->output_tensors.data();
    args.output_capacity = state->output_tensors.size();
    const td::Status status = td::aot::Run(state->runner, args);
    if (status != td::SUCCESS) {
      SetLastError("Run failed", status);
      return status;
    }
    const td::Status publish_status = PublishOutputs(*state, *config);
    if (publish_status != td::SUCCESS) {
      return publish_status;
    }
    output_guard.Dismiss();
    return td::SUCCESS;
  });
}

int64_t TdAotRunnerCopyOutput(TdAotRunnerHandle *handle, uint64_t index, void *dst, uint64_t capacity) {
  return RunGuarded("CopyOutput", [&]() -> int64_t {
    if (handle == nullptr) {
      SetLastError("CopyOutput failed: null argument", td::INVALID_PARAM);
      return td::INVALID_PARAM;
    }
    const std::shared_ptr<RunnerHandle> state = AcquireHandle(handle);
    if (state == nullptr) {
      SetLastError("CopyOutput failed: runner is not live (already unloaded?)", td::INVALID_PARAM);
      return td::INVALID_PARAM;
    }
    std::lock_guard<std::mutex> lock(state->mutex);
    if (!EnsureNotUnloaded(*state, "CopyOutput")) {
      return td::INVALID_PARAM;
    }
    if (index >= state->output_tensors.size()) {
      SetLastError("CopyOutput failed: index out of range", td::INVALID_PARAM);
      return td::INVALID_PARAM;
    }
    const gert::Tensor &tensor = state->output_tensors[index];
    const uint64_t size = static_cast<uint64_t>(tensor.GetSize());
    // 空输出（size == 0）没有数据可拷贝，dst 允许为空。
    if (size == 0) {
      return td::SUCCESS;
    }
    if (dst == nullptr) {
      SetLastError("CopyOutput failed: null destination", td::INVALID_PARAM);
      return td::INVALID_PARAM;
    }
    if (size > capacity) {
      SetLastError("CopyOutput failed: capacity smaller than output", td::INVALID_PARAM);
      return td::INVALID_PARAM;
    }
    // 同步本次 Run 使用的 stream：只同步默认流时，非默认 stream 上的异步产出可能与拷贝形成数据竞争。
    if (aclrtSynchronizeStream(static_cast<aclrtStream>(state->last_stream)) != ACL_SUCCESS ||
        aclrtMemcpy(dst, capacity, tensor.GetAddr(), size, ACL_MEMCPY_DEVICE_TO_DEVICE) != ACL_SUCCESS) {
      SetLastError("CopyOutput failed: aclrtMemcpy", td::FAILED);
      return td::FAILED;
    }
    return td::SUCCESS;
  });
}

int64_t TdAotRunnerSynchronize(TdAotRunnerHandle *handle, void *stream) {
  return RunGuarded("Synchronize", [&]() -> int64_t {
    if (handle == nullptr) {
      SetLastError("Synchronize failed: null handle", td::INVALID_PARAM);
      return td::INVALID_PARAM;
    }
    const std::shared_ptr<RunnerHandle> state = AcquireHandle(handle);
    if (state == nullptr) {
      SetLastError("Synchronize failed: runner is not live (already unloaded?)", td::INVALID_PARAM);
      return td::INVALID_PARAM;
    }
    std::lock_guard<std::mutex> lock(state->mutex);
    if (!EnsureNotUnloaded(*state, "Synchronize")) {
      return td::INVALID_PARAM;
    }
    const td::Status status = td::aot::Synchronize(state->runner, stream);
    if (status != td::SUCCESS) {
      SetLastError("Synchronize failed", status);
    }
    return status;
  });
}

int64_t TdAotRunnerUnload(TdAotRunnerHandle *handle) {
  return RunGuarded("Unload", [&]() -> int64_t {
    if (handle == nullptr) {
      return td::SUCCESS;
    }
    // 重复 Unload 幂等：句柄已注销时直接返回成功。
    const std::shared_ptr<RunnerHandle> state = UnregisterHandle(handle);
    if (state == nullptr) {
      return td::SUCCESS;
    }
    std::lock_guard<std::mutex> lock(state->mutex);
    td::aot::Unload(state->runner);
    state->runner = nullptr;
    // 输出张量记录的是 runner 拥有的设备地址，随 Unload 已失效：立即丢弃，避免任何后续拷贝读到已释放显存。
    ClearOutputs(*state);
    state->unloaded = true;
    return td::SUCCESS;
  });
}

const char *TdAotRunnerLastError() {
  return g_last_error.c_str();
}
