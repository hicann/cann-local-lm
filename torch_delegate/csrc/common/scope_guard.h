/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include <utility>

namespace td {

// 作用域守卫（参考 GE 仓 GE_MAKE_GUARD / GE_DISMISS_GUARD）：析构时执行清理回调，
// 用于把正常返回与异常路径上的资源释放收拢到同一处。回调不得抛出异常。
//
// 用法：
//   TD_MAKE_GUARD(guard, [&]() { Cleanup(); });   // 获取资源后立即绑定清理动作
//   ...
//   TD_DISMISS_GUARD(guard);                      // 成功路径：资源已移交，无需清理
template <typename Callback>
class ScopeGuard {
 public:
  explicit ScopeGuard(Callback callback) : callback_(std::move(callback)) {}

  ~ScopeGuard() {
    if (active_) {
      callback_();
    }
  }

  void Dismiss() noexcept {
    active_ = false;
  }

  ScopeGuard(const ScopeGuard &) = delete;
  ScopeGuard &operator=(const ScopeGuard &) = delete;

 private:
  Callback callback_;
  bool active_ = true;
};

#define TD_SCOPE_GUARD_CONCAT_IMPL(a, b) a##b
#define TD_SCOPE_GUARD_CONCAT(a, b) TD_SCOPE_GUARD_CONCAT_IMPL(a, b)
// 变参形式以兼容回调（如 lambda 捕获列表）中的逗号。
#define TD_MAKE_GUARD(var, ...) auto var = ::td::ScopeGuard(__VA_ARGS__)
#define TD_DISMISS_GUARD(var) var.Dismiss()

}  // namespace td
