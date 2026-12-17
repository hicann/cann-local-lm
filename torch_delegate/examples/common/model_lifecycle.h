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

#include <iostream>

#include <acl/acl_rt.h>

#include "torch_delegate/epair_model_loader.h"

namespace td_example {

inline bool Synchronize(aclrtContext context, aclrtStream stream) {
  if (aclrtSetCurrentContext(context) != ACL_SUCCESS || aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
    std::cerr << "Stream synchronization failed during cleanup. Device recovery is required.\n";
    return false;
  }
  return true;
}

// 声明在 Loader 之前，保证加载失败时 Loader 析构仍可同步原流。
class LoadStream {
 public:
  LoadStream() = default;
  LoadStream(const LoadStream &) = delete;
  LoadStream &operator=(const LoadStream &) = delete;

  aclError Create() {
    const auto status = aclrtGetCurrentContext(&context_);
    return status == ACL_SUCCESS ? aclrtCreateStream(&stream_) : status;
  }

  aclrtStream Get() const {
    return stream_;
  }

  ~LoadStream() {
    if (stream_ == nullptr || !Synchronize(context_, stream_)) {
      return;
    }
    if (aclrtDestroyStream(stream_) != ACL_SUCCESS) {
      std::cerr << "Failed to destroy the load stream in its original Context\n";
    }
  }

 private:
  aclrtContext context_ = nullptr;
  aclrtStream stream_ = nullptr;
};

inline bool Finalize() {
  if (td::Finalize() == td::SUCCESS) {
    return true;
  }
  std::cerr << "td::Finalize failed\n";
  return false;
}

}  // namespace td_example
