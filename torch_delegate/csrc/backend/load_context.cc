/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "backend/load_context.h"

#include <mutex>
#include <utility>

#include "common/logging/assert_macros.h"
#include "common/scope_guard.h"

namespace td::detail {
namespace {
// 仅在 Finalize 确认同步后销毁会话。进程静态析构时 ACL 可能已退出，不能再调用 GE。
std::mutex deferred_mutex;
DeferredSession *deferred_head = nullptr;

void Enqueue(std::unique_ptr<DeferredSession> entry) noexcept {
  std::lock_guard<std::mutex> lock(deferred_mutex);
  entry->next = deferred_head;
  deferred_head = entry.release();
}

std::unique_ptr<DeferredSession> Dequeue() {
  std::lock_guard<std::mutex> lock(deferred_mutex);
  std::unique_ptr<DeferredSession> entry(deferred_head);
  if (entry != nullptr) {
    deferred_head = entry->next;
    entry->next = nullptr;
  }
  return entry;
}

}  // namespace

Status GetCallerContext(aclrtContext &context) {
  const auto status = aclrtGetCurrentContext(&context);
  if (status == ACL_ERROR_RT_CONTEXT_NULL) {
    context = nullptr;
    return SUCCESS;
  }
  if (status != ACL_SUCCESS) {
    TDLOGE("aclrtGetCurrentContext returned %d", status);
    return FAILED;
  }
  return SUCCESS;
}

Status RestoreContext(aclrtContext context) {
  // 未绑定 Context 的线程可执行清理，ACL 不支持用 nullptr 解除绑定。
  if (context == nullptr) {
    return SUCCESS;
  }
  const auto status = aclrtSetCurrentContext(context);
  if (status != ACL_SUCCESS) {
    TDLOGE("aclrtSetCurrentContext returned %d", status);
    return FAILED;
  }
  return SUCCESS;
}

Status LoadStream::Capture(aclrtStream load_stream) {
  stream = load_stream;
  if (stream == nullptr) {
    return SUCCESS;
  }
  TD_CHK_STATUS(GetCallerContext(context));
  if (context == nullptr) {
    TDLOGE("Set the load stream's Context on the calling thread before loading");
    return FAILED;
  }
  return SUCCESS;
}

Status SynchronizeFailedLoad(const DeferredSession &load, aclrtStream stream) {
  TD_CHK_STATUS(RestoreContext(load.context));
  const auto sync_status = aclrtSynchronizeStream(stream);
  if (sync_status != ACL_SUCCESS) {
    TDLOGE("Synchronizing failed load returned %d, graph_id=%u. Keep the original stream and Context alive",
           sync_status, load.graph_id);
    return FAILED;
  }
  return SUCCESS;
}

void DeferSession(std::unique_ptr<DeferredSession> entry) noexcept {
  TDLOGE(
      "Failed load remains unsynchronized at destruction, graph_id=%u. Retaining the GE session. "
      "Keep its Context alive and recover the device before td::Finalize",
      entry->graph_id);
  Enqueue(std::move(entry));
}

Status DrainDeferredSessions() {
  while (auto entry = Dequeue()) {
    TD_MAKE_GUARD(requeue, [&] { Enqueue(std::move(entry)); });
    aclrtContext caller = nullptr;
    TD_CHK_STATUS(GetCallerContext(caller));
    TD_CHK_STATUS(RestoreContext(entry->context));
    // Loader 析构后原流可能已销毁。只在进程退出前对仍待清理的 Context 做设备同步。
    const auto sync_status = aclrtSynchronizeDevice();
    if (sync_status == ACL_SUCCESS) {
      entry->session.reset();
      TD_DISMISS_GUARD(requeue);
    } else {
      TDLOGE(
          "Finalize deferred: aclrtSynchronizeDevice returned %d, graph_id=%u. "
          "Recover the device and retry td::Finalize",
          sync_status, entry->graph_id);
    }
    TD_CHK_STATUS(RestoreContext(caller));
    if (sync_status != ACL_SUCCESS) {
      return FAILED;
    }
  }
  return SUCCESS;
}

}  // namespace td::detail
