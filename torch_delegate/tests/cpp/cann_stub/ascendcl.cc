/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <acl/acl_mdl.h>
#include <acl/acl_rt.h>

#include "cann_stub_control.h"

// ---------------------------------------------------------------------------
// Global stub state
// ---------------------------------------------------------------------------

namespace {

struct CannStubState {
  bool initialized_ = false;
  int32_t current_device_ = -1;
  std::unordered_set<void *> live_streams_;
  std::unordered_map<void *, size_t> live_allocs_;
  std::mutex state_mutex_;
  aclError next_error_ = ACL_SUCCESS;
  aclError next_sync_error_ = ACL_SUCCESS;
  cann_stub::SyncCalls sync_calls_;

  // aclmdl* 台账：模型 id / desc / dataset / data buffer 的创建销毁配对，供 TearDown 断言零泄漏。
  std::unordered_set<uint32_t> live_models_;
  std::unordered_set<void *> live_descs_;
  std::unordered_set<void *> live_datasets_;
  std::unordered_set<void *> live_buffers_;
  uint32_t next_model_id_ = 1;
  size_t model_io_size_ = 1024;
  aclError execute_status_ = ACL_SUCCESS;
  size_t execute_count_ = 0;
  size_t last_input_buffers_ = 0;
  size_t last_output_buffers_ = 0;
  aclrtContext last_execute_context_ = nullptr;  // aclmdlExecuteAsync 调用线程当时的 context
  bool execute_passthrough_ = false;  // ExecuteAsync 把第 0 个输入 buffer 原样拷到第 0 个输出 buffer
};

CannStubState g_state;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
// 真实 ACL 的"当前 context"是线程本地的：aclrtSetDevice 后线程获得默认 context，aclrtResetDevice 后不再有 context。
thread_local aclrtContext g_current_context = nullptr;

/// Consume and return the pending one-shot error (caller must hold state_mutex_).
aclError ConsumeNextError() {
  aclError err = g_state.next_error_;
  g_state.next_error_ = ACL_SUCCESS;
  return err;
}

aclError ConsumeSyncError() {
  if (const auto err = ConsumeNextError(); err != ACL_SUCCESS) {
    return err;
  }
  const auto err = g_state.next_sync_error_;
  g_state.next_sync_error_ = ACL_SUCCESS;
  return err;
}

/// Sentinel type used as the backing allocation for aclrtStream handles.
struct StreamSentinel {};
/// aclmdlDataset 句柄的背衬对象，记录追加顺序以便断言 buffer 个数。
struct DatasetSentinel {
  std::vector<aclDataBuffer *> buffers;
};
struct DescSentinel {};
struct DataBufferSentinel {
  void *data = nullptr;
  size_t size = 0;
};

}  // namespace

// ---------------------------------------------------------------------------
// Test control interface (cann_stub namespace)
// ---------------------------------------------------------------------------

namespace cann_stub {

void Reset() {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  g_state.initialized_ = false;
  g_state.current_device_ = -1;
  g_state.live_streams_.clear();
  g_state.live_allocs_.clear();
  g_state.next_error_ = ACL_SUCCESS;
  g_state.next_sync_error_ = ACL_SUCCESS;
  g_state.sync_calls_ = {};
  g_state.live_models_.clear();
  g_state.live_descs_.clear();
  g_state.live_datasets_.clear();
  g_state.live_buffers_.clear();
  g_state.next_model_id_ = 1;
  g_state.model_io_size_ = 1024;
  g_state.execute_status_ = ACL_SUCCESS;
  g_state.execute_count_ = 0;
  g_state.last_input_buffers_ = 0;
  g_state.last_output_buffers_ = 0;
  g_state.last_execute_context_ = nullptr;
  g_state.execute_passthrough_ = false;
  g_current_context = nullptr;
}

bool IsInitialized() {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  return g_state.initialized_;
}

int32_t CurrentDevice() {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  return g_state.current_device_;
}

size_t LiveStreamCount() {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  return g_state.live_streams_.size();
}

size_t LiveAllocCount() {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  return g_state.live_allocs_.size();
}

void SetNextError(aclError err) {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  g_state.next_error_ = err;
}

void SetNextSyncError(aclError err) {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  g_state.next_sync_error_ = err;
}

SyncCalls GetSyncCalls() {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  return g_state.sync_calls_;
}

std::vector<size_t> LiveAllocSizes() {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  std::vector<size_t> sizes;
  sizes.reserve(g_state.live_allocs_.size());
  for (const auto &kv : g_state.live_allocs_) {
    sizes.push_back(kv.second);
  }
  return sizes;
}

void SetModelIoSize(size_t bytes) {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  g_state.model_io_size_ = bytes;
}

void SetExecuteStatus(aclError err) {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  g_state.execute_status_ = err;
}

size_t ExecuteCount() {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  return g_state.execute_count_;
}

void SetExecutePassthrough(bool enabled) {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  g_state.execute_passthrough_ = enabled;
}

void SetCurrentThreadContext(aclrtContext context) {
  g_current_context = context;
}

aclrtContext LastExecuteContext() {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  return g_state.last_execute_context_;
}

std::pair<size_t, size_t> LastExecuteBufferCounts() {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  return {g_state.last_input_buffers_, g_state.last_output_buffers_};
}

size_t LiveModelCount() {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  return g_state.live_models_.size();
}

size_t LiveDescCount() {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  return g_state.live_descs_.size();
}

size_t LiveDatasetCount() {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  return g_state.live_datasets_.size();
}

size_t LiveDataBufferCount() {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  return g_state.live_buffers_.size();
}

}  // namespace cann_stub

// ---------------------------------------------------------------------------
// ACL runtime API stubs
// ---------------------------------------------------------------------------

aclError aclInit(const char * /*configPath*/) {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  if (aclError err = ConsumeNextError(); err != ACL_SUCCESS) {
    return err;
  }
  g_state.initialized_ = true;
  return ACL_SUCCESS;
}

aclError aclFinalize() {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  if (aclError err = ConsumeNextError(); err != ACL_SUCCESS) {
    return err;
  }
  g_state.initialized_ = false;
  return ACL_SUCCESS;
}

aclError aclrtSetDevice(int32_t deviceId) {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  if (aclError err = ConsumeNextError(); err != ACL_SUCCESS) {
    return err;
  }
  g_state.current_device_ = deviceId;
  g_current_context = &g_state;
  return ACL_SUCCESS;
}

aclError aclrtResetDevice(int32_t /*deviceId*/) {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  if (aclError err = ConsumeNextError(); err != ACL_SUCCESS) {
    return err;
  }
  g_state.current_device_ = -1;
  g_current_context = nullptr;
  return ACL_SUCCESS;
}

aclError aclrtSetCurrentContext(aclrtContext context) {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  if (aclError err = ConsumeNextError(); err != ACL_SUCCESS) {
    return err;
  }
  if (context == nullptr) {
    return ACL_ERROR_INVALID_PARAM;
  }
  g_current_context = context;
  return ACL_SUCCESS;
}

aclError aclrtGetCurrentContext(aclrtContext *context) {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  if (aclError err = ConsumeNextError(); err != ACL_SUCCESS) {
    return err;
  }
  if (context == nullptr) {
    return ACL_ERROR_INVALID_PARAM;
  }
  if (g_current_context == nullptr) {
    return ACL_ERROR_RT_CONTEXT_NULL;
  }
  *context = g_current_context;
  return ACL_SUCCESS;
}

aclError aclrtCreateStream(aclrtStream *stream) {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  if (aclError err = ConsumeNextError(); err != ACL_SUCCESS) {
    return err;
  }
  auto *sentinel = new StreamSentinel{};
  *stream = static_cast<aclrtStream>(sentinel);
  g_state.live_streams_.insert(*stream);
  return ACL_SUCCESS;
}

aclError aclrtDestroyStream(aclrtStream stream) {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  if (aclError err = ConsumeNextError(); err != ACL_SUCCESS) {
    return err;
  }
  delete static_cast<StreamSentinel *>(stream);
  g_state.live_streams_.erase(stream);
  return ACL_SUCCESS;
}

aclError aclrtSynchronizeStream(aclrtStream stream) {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  g_state.sync_calls_.streams.push_back(stream);
  g_state.sync_calls_.stream_contexts.push_back(g_current_context);
  return ConsumeSyncError();
}

aclError aclrtSynchronizeDevice() {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  g_state.sync_calls_.device_contexts.push_back(g_current_context);
  return ConsumeSyncError();
}

aclError aclrtMalloc(void **devPtr, size_t size, aclrtMemMallocPolicy /*policy*/) {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  if (aclError err = ConsumeNextError(); err != ACL_SUCCESS) {
    return err;
  }
  void *p = std::malloc(size);
  *devPtr = p;
  g_state.live_allocs_[p] = size;
  return ACL_SUCCESS;
}

aclError aclrtFree(void *devPtr) {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  if (aclError err = ConsumeNextError(); err != ACL_SUCCESS) {
    return err;
  }
  std::free(devPtr);
  g_state.live_allocs_.erase(devPtr);
  return ACL_SUCCESS;
}

// ---------------------------------------------------------------------------
// 内存拷贝 / 模型执行桩（deployable runner.so 经 dlopen 后解析到这里）
// ---------------------------------------------------------------------------

aclError aclrtMemcpy(void *dest, size_t destMax, const void *src, size_t count, aclrtMemcpyKind /*kind*/) {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  if (aclError err = ConsumeNextError(); err != ACL_SUCCESS) {
    return err;
  }
  if (count > destMax) {
    return ACL_ERROR_FAILURE;
  }
  // 桩的 device 内存即 host malloc，直接按字节拷贝，D2H / H2D 行为与真机一致。
  std::memcpy(dest, src, count);
  return ACL_SUCCESS;
}

aclmdlDesc *aclmdlCreateDesc() {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  auto *desc = new DescSentinel{};
  g_state.live_descs_.insert(static_cast<void *>(desc));
  return reinterpret_cast<aclmdlDesc *>(desc);
}

aclError aclmdlDestroyDesc(aclmdlDesc *modelDesc) {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  if (aclError err = ConsumeNextError(); err != ACL_SUCCESS) {
    return err;
  }
  g_state.live_descs_.erase(static_cast<void *>(modelDesc));
  delete reinterpret_cast<DescSentinel *>(modelDesc);
  return ACL_SUCCESS;
}

aclError aclmdlGetDesc(aclmdlDesc * /*modelDesc*/, uint32_t modelId) {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  if (aclError err = ConsumeNextError(); err != ACL_SUCCESS) {
    return err;
  }
  return g_state.live_models_.count(modelId) > 0 ? ACL_SUCCESS : ACL_ERROR_FAILURE;
}

size_t aclmdlGetInputSizeByIndex(aclmdlDesc * /*modelDesc*/, size_t /*index*/) {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  return g_state.model_io_size_;
}

size_t aclmdlGetOutputSizeByIndex(aclmdlDesc * /*modelDesc*/, size_t /*index*/) {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  return g_state.model_io_size_;
}

aclmdlDataset *aclmdlCreateDataset() {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  auto *dataset = new DatasetSentinel{};
  g_state.live_datasets_.insert(static_cast<void *>(dataset));
  return reinterpret_cast<aclmdlDataset *>(dataset);
}

aclError aclmdlDestroyDataset(const aclmdlDataset *dataset) {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  if (aclError err = ConsumeNextError(); err != ACL_SUCCESS) {
    return err;
  }
  g_state.live_datasets_.erase(const_cast<void *>(static_cast<const void *>(dataset)));
  delete reinterpret_cast<DatasetSentinel *>(const_cast<aclmdlDataset *>(dataset));
  return ACL_SUCCESS;
}

aclError aclmdlAddDatasetBuffer(aclmdlDataset *dataset, aclDataBuffer *dataBuffer) {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  if (aclError err = ConsumeNextError(); err != ACL_SUCCESS) {
    return err;
  }
  if (dataset == nullptr || dataBuffer == nullptr) {
    return ACL_ERROR_FAILURE;
  }
  reinterpret_cast<DatasetSentinel *>(dataset)->buffers.push_back(dataBuffer);
  return ACL_SUCCESS;
}

aclDataBuffer *aclCreateDataBuffer(void *data, size_t size) {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  auto *buffer = new DataBufferSentinel{data, size};
  g_state.live_buffers_.insert(static_cast<void *>(buffer));
  return reinterpret_cast<aclDataBuffer *>(buffer);
}

aclError aclDestroyDataBuffer(const aclDataBuffer *dataBuffer) {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  if (aclError err = ConsumeNextError(); err != ACL_SUCCESS) {
    return err;
  }
  g_state.live_buffers_.erase(const_cast<void *>(static_cast<const void *>(dataBuffer)));
  delete reinterpret_cast<DataBufferSentinel *>(const_cast<aclDataBuffer *>(dataBuffer));
  return ACL_SUCCESS;
}

aclError aclmdlLoadFromFile(const char *modelPath, uint32_t *modelId) {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  if (aclError err = ConsumeNextError(); err != ACL_SUCCESS) {
    return err;
  }
  // 与真实 ACL 一致：模型文件必须存在且非空。
  std::ifstream file(modelPath, std::ios::binary | std::ios::ate);
  if (!file || file.tellg() <= 0) {
    return ACL_ERROR_FAILURE;
  }
  const uint32_t id = g_state.next_model_id_++;
  g_state.live_models_.insert(id);
  *modelId = id;
  return ACL_SUCCESS;
}

aclError aclmdlUnload(uint32_t modelId) {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  if (aclError err = ConsumeNextError(); err != ACL_SUCCESS) {
    return err;
  }
  return g_state.live_models_.erase(modelId) > 0 ? ACL_SUCCESS : ACL_ERROR_FAILURE;
}

aclError aclmdlExecuteAsync(uint32_t modelId, const aclmdlDataset *input, aclmdlDataset *output,
                            aclrtStream /*stream*/) {
  std::lock_guard<std::mutex> lk(g_state.state_mutex_);
  if (g_state.live_models_.count(modelId) == 0) {
    return ACL_ERROR_FAILURE;
  }
  ++g_state.execute_count_;
  g_state.last_execute_context_ = g_current_context;
  if (g_state.execute_passthrough_ && input != nullptr && output != nullptr) {
    // "直通执行"：stub 不做真实计算，把输入 0 的内容原样写入输出 0（两者都是 host 内存），
    // 让 NPU 段 -> CPU 段的混合图端到端测试得到确定的数值结果。
    const auto &inputs = reinterpret_cast<const DatasetSentinel *>(input)->buffers;
    auto &outputs = reinterpret_cast<DatasetSentinel *>(output)->buffers;
    if (!inputs.empty() && !outputs.empty()) {
      const auto *src = reinterpret_cast<const DataBufferSentinel *>(inputs.front());
      auto *dst = reinterpret_cast<DataBufferSentinel *>(outputs.front());
      const size_t bytes = std::min(src->size, dst->size);
      std::memcpy(dst->data, src->data, bytes);
    }
  }
  g_state.last_input_buffers_ = reinterpret_cast<const DatasetSentinel *>(input)->buffers.size();
  g_state.last_output_buffers_ = reinterpret_cast<DatasetSentinel *>(output)->buffers.size();
  return g_state.execute_status_;
}
