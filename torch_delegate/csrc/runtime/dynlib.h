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

#include <string>

#include "torch_delegate/td_types.h"

namespace td {
namespace internal {

// dlopen/dlclose RAII 封装；符号查找失败时通过 FindSymbol 返回 nullptr 并记录 dlerror。
class DynLib {
 public:
  DynLib() = default;
  ~DynLib();

  DynLib(const DynLib &) = delete;
  DynLib &operator=(const DynLib &) = delete;

  Status Open(const std::string &path);
  void Close();

  template <typename Func>
  Status Load(const char *symbol, Func &out) {
    void *address = nullptr;
    const Status status = FindSymbol(symbol, address);
    if (status != SUCCESS) {
      return status;
    }
    out = reinterpret_cast<Func>(address);
    return SUCCESS;
  }

  bool IsOpen() const {
    return handle_ != nullptr;
  }

 private:
  Status FindSymbol(const char *symbol, void *&out);

  void *handle_ = nullptr;
};

}  // namespace internal
}  // namespace td
