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
#include <memory>

#include <acl/acl_rt.h>
#include <ge/ge_api_v2.h>

#include "torch_delegate/td_types.h"

namespace td::detail {

struct LoadStream {
  Status Capture(aclrtStream stream);

  aclrtStream stream = nullptr;
  aclrtContext context = nullptr;
};

// 在提交显式流加载前分配。析构仍无法同步时，转交会话无需再分配内存，也不保留借用的流。
struct DeferredSession {
  DeferredSession(aclrtContext context, uint32_t graph_id) : context(context), graph_id(graph_id) {}

  aclrtContext context;
  uint32_t graph_id;
  std::shared_ptr<ge::GeSession> session;
  DeferredSession *next = nullptr;
};

Status GetCallerContext(aclrtContext &context);
Status RestoreContext(aclrtContext context);
Status SynchronizeFailedLoad(const DeferredSession &load, aclrtStream stream);
void DeferSession(std::unique_ptr<DeferredSession> entry) noexcept;
Status DrainDeferredSessions();

}  // namespace td::detail
