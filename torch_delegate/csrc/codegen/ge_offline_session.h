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

#include "codegen/compile_options.h"
#include "torch_delegate/td_types.h"

namespace td {

// GE 离线编译会话的 RAII 持有者：Acquire 时 aclgrphBuildInitialize，析构时 aclgrphBuildFinalize。
// GE 语义：Initialize 首次生效（GELib 已初始化时传入选项被忽略），Finalize 等价 GELib::Finalize()，
// 因此会话只能在编排层成对出现一次，不得下沉到 IModelArtifactBuilder::Build。
class GeOfflineSession {
 public:
  GeOfflineSession() = default;
  ~GeOfflineSession();
  GeOfflineSession(const GeOfflineSession &) = delete;
  GeOfflineSession &operator=(const GeOfflineSession &) = delete;

  // reuse_existing_session → 空操作；否则 aclgrphBuildInitialize(global_options + externalWeightDir)。
  static Status Acquire(const CompileOptions &opts, GeOfflineSession &out);

  bool Active() const noexcept {
    return active_;
  }

 private:
  bool active_ = false;
};

}  // namespace td
