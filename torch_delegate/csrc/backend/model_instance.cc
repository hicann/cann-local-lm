/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "backend/model_instance.h"

#include <mutex>
#include <utility>

#include <acl/acl_rt.h>
#include <ge/ge_graph_compile_summary.h>

#include "common/logging/assert_macros.h"
#include "common/logging/logging.h"

namespace td {
namespace {
// sym 输入（SymInt/SymFloat/SymBool）在图中为 host placement 的 Data 节点，
// 用户传入的对应 tensor 必须位于 Host 侧；device tensor 会导致 host 侧误读 device 指针。
Status ValidateSymInputPlacements(const Tensors &inputs, const std::vector<int64_t> &sym_user_indices) {
  for (int64_t index : sym_user_indices) {
    if (index < 0 || static_cast<size_t>(index) >= inputs.size()) {
      TDLOGE("ValidateSymInputPlacements failed: sym input index %ld out of range (user input count=%zu)",
             static_cast<long>(index), inputs.size());
      return INVALID_PARAM;
    }
    const gert::TensorPlacement placement = inputs[static_cast<size_t>(index)].GetTensorData().GetPlacement();
    if (!gert::TensorPlacementUtils::IsOnHost(placement)) {
      TDLOGE("ValidateSymInputPlacements failed: sym input index %ld requires a host tensor, actual placement=%d",
             static_cast<long>(index), static_cast<int>(placement));
      return INVALID_PARAM;
    }
  }
  return SUCCESS;
}

void ReadOutputShapes(const ge::CompiledGraphSummary &summary, detail::CompiledSummary &result) {
  std::vector<ge::Shape> shapes;
  if (summary.GetOutputShapes(shapes) != ge::SUCCESS) {
    result.error = "GetOutputShapes failed";
    return;
  }
  result.shapes.reserve(shapes.size());
  for (const auto &shape : shapes) {
    const auto dims = shape.GetDims();
    if (dims.size() > gert::Shape::kMaxDimNum) {
      result.error = "Compiled output rank exceeds the runtime limit";
      return;
    }
    auto &output = result.shapes.emplace_back();
    for (const auto dim : dims) {
      if (dim < 0) {
        result.error = "Invalid static output dimension";
        return;
      }
      output.AppendDim(dim);
    }
  }
  result.error = nullptr;
}

// 加载失败且无法同步时保留的会话。有意不释放：进程静态析构阶段 ACL 可能已退出，不能再销毁 GE 会话。
void RetainSession(std::shared_ptr<ge::GeSession> session) noexcept {
  static std::mutex mutex;
  static auto *sessions = new std::vector<std::shared_ptr<ge::GeSession>>();
  std::lock_guard<std::mutex> lock(mutex);
  sessions->push_back(std::move(session));
}

}  // namespace

ModelInstance::Impl::Impl(std::shared_ptr<ge::GeSession> session, uint32_t graph_id,
                          const std::vector<int64_t> &sym_user_indices)
    : session_(std::move(session)), sym_user_indices_(sym_user_indices), graph_id_(graph_id) {}

ModelInstance::Impl::~Impl() {
  if (state_ != GraphState::kRemovalAttempted) {
    (void)Release();
  }
  if (NeedsLoadSync()) {
    // 调用方未在流所属 Context 下释放，无法确认在飞任务已完成。保留会话，不移除仍在执行的图。
    TDLOGE("Retaining the GE session: failed load on stream %p was not synchronized before destruction, graph_id=%u",
           failed_load_stream_, graph_id_);
    RetainSession(std::move(session_));
  }
}

Status ModelInstance::Impl::Release() noexcept {
  if (state_ == GraphState::kUnregistered) {
    return SUCCESS;
  }
  if (state_ == GraphState::kRemovalAttempted) {
    if (removal_status_ != SUCCESS) {
      TDLOGE("Previous RemoveGraph failed, graph_id=%u. Cleanup is unconfirmed and will not be retried", graph_id_);
    }
    return removal_status_;
  }
  if (NeedsLoadSync()) {
    return detail::InvokeModelApi("Synchronizing failed load", [this] { return RetryFailedLoadCleanup(true); });
  }
  return RemoveGraph();
}

Status ModelInstance::Impl::RemoveGraph() noexcept {
  // GE V2 无法区分删图前失败和删图后卸载失败。只尝试一次移图，所有句柄共享此次结果。
  state_ = GraphState::kRemovalAttempted;
  try {
    removal_status_ = CheckResult(session_->RemoveGraph(graph_id_), "RemoveGraph");
  } catch (...) {
    TDLOGE("RemoveGraph threw an exception, graph_id=%u", graph_id_);
    removal_status_ = INTERNAL_ERROR;
  }
  session_.reset();
  return removal_status_;
}

Status ModelInstance::Impl::CheckResult(ge::Status status, const char *operation) const {
  if (status != ge::SUCCESS) {
    TDLOGE("%s failed: ge_status=%u, graph_id=%u, session_id=%lu", operation, status, graph_id_,
           static_cast<unsigned long>(session_->GetSessionId()));
    return FAILED;
  }
  return SUCCESS;
}

Status ModelInstance::Impl::Compile(const ge::Graph &graph, const Options &options) {
  TD_CHK_STATUS(CheckResult(session_->AddGraph(graph_id_, graph, options), "AddGraph"));
  state_ = GraphState::kRegistered;
  return CheckResult(session_->CompileGraph(graph_id_), "CompileGraph");
}

detail::CompiledSummary ModelInstance::Impl::ReadSummary() const noexcept {
  detail::CompiledSummary result;
  try {
    const auto summary = session_->GetCompiledGraphSummary(graph_id_);
    if (summary == nullptr) {
      result.error = "GetCompiledGraphSummary failed";
    } else {
      result.is_static = summary->IsStatic();
      if (result.is_static) {
        ReadOutputShapes(*summary, result);
      } else {
        result.error = nullptr;
      }
    }
  } catch (...) {
    result.error = "Exception while reading compiled graph summary";
  }
  return result;
}

Status ModelInstance::Impl::DrainFailedLoad() {
  // 同步在调用线程当前的 Context 下进行。该 Context 不是流所属 Context 时 ACL 返回错误，
  // 此时保留流与会话，由调用方切到流所属 Context 后重试。
  const auto sync_status = aclrtSynchronizeStream(failed_load_stream_);
  if (sync_status != ACL_SUCCESS) {
    TDLOGE("Synchronizing failed load returned %d, graph_id=%u. Retry on the stream's Context", sync_status, graph_id_);
    return FAILED;
  }
  failed_load_stream_ = nullptr;
  return SUCCESS;
}

Status ModelInstance::Impl::RetryFailedLoadCleanup(bool remove_graph) {
  auto result = DrainFailedLoad();
  if (result == SUCCESS && remove_graph) {
    result = RemoveGraph();
  }
  return result;
}

Status ModelInstance::Impl::Load(const Options &options, void *stream) {
  if (IsLoaded()) {
    return SUCCESS;
  }
  // 显式流上的加载即使失败也可能已经下发任务。同步失败时保留原流，禁止移图或重载。
  if (NeedsLoadSync()) {
    TD_CHK_STATUS(RetryFailedLoadCleanup(false));
  }
  const auto status = detail::InvokeModelApi(
      "LoadGraph", [&] { return CheckResult(session_->LoadGraph(graph_id_, options, stream), "LoadGraph"); });
  if (status != SUCCESS) {
    if (stream != nullptr) {
      failed_load_stream_ = stream;
      (void)DrainFailedLoad();
    }
    return status;
  }
  state_ = GraphState::kLoaded;
  return SUCCESS;
}

Status ModelInstance::Impl::CheckRun(const Tensors &inputs, RunMode mode) const {
  if (!IsLoaded()) {
    TDLOGE("Model is not loaded or has been released, graph_id=%u", graph_id_);
    return FAILED;
  }
  if (run_mode_ != RunMode::kIdle && run_mode_ != mode) {
    TDLOGE("RunModel and RunModelWithStreamAsync cannot be mixed on the same instance, graph_id=%u", graph_id_);
    return FAILED;
  }
  return ValidateSymInputPlacements(inputs, sym_user_indices_);
}

Status ModelInstance::Impl::RunModel(const Tensors &inputs, Tensors &outputs) {
  TD_CHK_STATUS(CheckRun(inputs, RunMode::kSync));
  // GE 在执行前记录模式，后端返回失败也不能改用另一种模式。本地校验失败不占用模式。
  run_mode_ = RunMode::kSync;
  return detail::InvokeModelApi(
      "RunGraph", [&] { return CheckResult(session_->RunGraph(graph_id_, inputs, outputs), "RunGraph"); });
}

Status ModelInstance::Impl::RunModelWithStreamAsync(void *stream, const Tensors &inputs, Tensors &outputs) {
  TD_CHK_STATUS(CheckRun(inputs, RunMode::kAsync));
  run_mode_ = RunMode::kAsync;
  return detail::InvokeModelApi("RunGraphWithStreamAsync", [&] {
    const auto status = session_->RunGraphWithStreamAsync(graph_id_, stream, inputs, outputs);
    return CheckResult(status, "RunGraphWithStreamAsync");
  });
}

ModelInstance::ModelInstance(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
ModelInstance::~ModelInstance() = default;

Status ModelInstance::Release() {
  return impl_->Release();
}

Status ModelInstance::RunModel(const Tensors &inputs, Tensors &outputs) {
  return impl_->RunModel(inputs, outputs);
}

Status ModelInstance::RunModelWithStreamAsync(void *stream, const Tensors &inputs, Tensors &outputs) {
  return impl_->RunModelWithStreamAsync(stream, inputs, outputs);
}

}  // namespace td
