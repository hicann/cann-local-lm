/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include <cstdint>
#include <exception>
#include <memory>
#include <vector>

#include <ge/ge_api_v2.h>

#include "backend/load_context.h"
#include "backend/model_info.h"
#include "common/logging/logging.h"
#include "torch_delegate/epair_model_loader.h"

namespace td {
namespace detail {

// Loader 和实例对外返回 Status，构图、分配及 GE 调用的异常都在此收敛。
template <typename F>
Status InvokeModelApi(const char *operation, F &&call) noexcept {
  try {
    return call();
  } catch (const std::exception &e) {
    TDLOGE("%s failed: %s", operation, e.what());
  } catch (...) {
    TDLOGE("%s failed: unknown exception", operation);
  }
  return INTERNAL_ERROR;
}

}  // namespace detail

// 从图注册成功到最后一次引用释放，始终由同一对象负责该图的清理，包括加载前的失败路径。
class ModelInstance::Impl {
 public:
  Impl(std::shared_ptr<ge::GeSession> session, uint32_t graph_id, const std::vector<int64_t> &sym_user_indices);
  ~Impl();
  Impl(const Impl &) = delete;
  Impl &operator=(const Impl &) = delete;

  Status Compile(const ge::Graph &graph, const Options &options);
  Status Release() noexcept;
  detail::CompiledSummary ReadSummary() const noexcept;
  bool IsLoaded() const {
    return state_ == GraphState::kLoaded;
  }
  bool NeedsLoadSync() const {
    return failed_load_stream_ != nullptr;
  }
  Status Load(const Options &options, const detail::LoadStream &load);
  Status RunModel(const Tensors &inputs, Tensors &outputs);
  Status RunModelWithStreamAsync(void *stream, const Tensors &inputs, Tensors &outputs);

 private:
  enum class GraphState { kUnregistered, kRegistered, kLoaded, kRemovalAttempted };
  enum class RunMode { kIdle, kSync, kAsync };
  Status DrainFailedLoad();
  Status RetryFailedLoadCleanup(bool remove_graph);
  Status RemoveGraph() noexcept;
  Status CheckRun(const Tensors &inputs, RunMode mode) const;
  Status CheckResult(ge::Status status, const char *operation) const;

  std::shared_ptr<ge::GeSession> session_;
  const std::vector<int64_t> sym_user_indices_;
  const uint32_t graph_id_;
  GraphState state_ = GraphState::kUnregistered;
  Status removal_status_ = SUCCESS;
  aclrtStream failed_load_stream_ = nullptr;
  std::unique_ptr<detail::DeferredSession> recovery_;
  RunMode run_mode_ = RunMode::kIdle;
};

}  // namespace td
