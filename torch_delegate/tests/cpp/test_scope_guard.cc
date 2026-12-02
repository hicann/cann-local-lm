/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "common/scope_guard.h"

namespace td {
namespace {

class ScopeGuardTest : public ::testing::Test {};

TEST_F(ScopeGuardTest, RunsCleanupWhenScopeExits) {
  int cleanups = 0;
  {
    TD_MAKE_GUARD(guard, [&cleanups]() { cleanups++; });
    EXPECT_EQ(cleanups, 0);
  }
  EXPECT_EQ(cleanups, 1);
}

TEST_F(ScopeGuardTest, SkipsCleanupAfterDismiss) {
  int cleanups = 0;
  {
    TD_MAKE_GUARD(guard, [&cleanups]() { cleanups++; });
    TD_DISMISS_GUARD(guard);
  }
  EXPECT_EQ(cleanups, 0);
}

// 对应 ge 仓 GE_DISMISSABLE_GUARD 的用法：中途抛出异常时仍执行清理（RAII 回滚）。
TEST_F(ScopeGuardTest, RunsCleanupWhenExceptionLeavesScope) {
  int cleanups = 0;
  bool caught = false;
  try {
    TD_MAKE_GUARD(guard, [&cleanups]() { cleanups += 10; });
    throw std::runtime_error("boom");
  } catch (const std::runtime_error &) {
    caught = true;
  }
  EXPECT_TRUE(caught);
  EXPECT_EQ(cleanups, 10);
}

// 回调可按捕获的开关决定是否清理（如 keep_artifacts 调试模式下保留临时目录）。
TEST_F(ScopeGuardTest, CleanupCallbackMayBeConditional) {
  std::vector<std::string> events;
  {
    bool cleanup = false;
    TD_MAKE_GUARD(guard, [&events, &cleanup]() {
      if (cleanup) {
        events.push_back("cleaned");
      }
    });
    cleanup = true;
  }
  ASSERT_EQ(events.size(), 1u);
  EXPECT_EQ(events.back(), "cleaned");
}

// 多重捕获的 lambda 含逗号，宏须能正确接收。
TEST_F(ScopeGuardTest, AcceptsCallbackWithCommasInsideLambdaCapture) {
  int a = 0;
  int b = 0;
  {
    TD_MAKE_GUARD(guard, [&a, &b]() {
      a = 1;
      b = 2;
    });
  }
  EXPECT_EQ(a, 1);
  EXPECT_EQ(b, 2);
}

}  // namespace
}  // namespace td
