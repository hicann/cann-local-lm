/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "runtime/dynlib.h"

#include <dlfcn.h>

#include "common/logging/logging.h"

namespace td {
namespace internal {

DynLib::~DynLib() {
  Close();
}

Status DynLib::Open(const std::string &path) {
  Close();
  handle_ = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle_ == nullptr) {
    const char *error = ::dlerror();
    TDLOGE("DynLib::Open failed: %s, path=%s", error == nullptr ? "unknown" : error, path.c_str());
    return FAILED;
  }
  return SUCCESS;
}

void DynLib::Close() {
  if (handle_ != nullptr) {
    (void)::dlclose(handle_);
    handle_ = nullptr;
  }
}

Status DynLib::FindSymbol(const char *symbol, void *&out) {
  out = nullptr;
  if (handle_ == nullptr || symbol == nullptr) {
    return INVALID_PARAM;
  }
  ::dlerror();
  out = ::dlsym(handle_, symbol);
  if (out == nullptr) {
    const char *error = ::dlerror();
    TDLOGE("DynLib::FindSymbol failed: symbol=%s, error=%s", symbol, error == nullptr ? "unknown" : error);
    return FAILED;
  }
  return SUCCESS;
}

}  // namespace internal
}  // namespace td
