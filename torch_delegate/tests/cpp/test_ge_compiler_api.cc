/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or in compliance with the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License in the specific language governing permissions and limitations under the License.
 */

#include <gtest/gtest.h>
#include <ge/ge_ir_build.h>

#include "codegen/ge_compiler_api.h"

// libge_compiler.so 按需加载：backend 不再以 DT_NEEDED 依赖编译器库（仅部署 runtime 的环境也能加载 backend）。
// 测试环境里 ge_compiler_stub 以同一 SONAME 被测试进程直接链接，dlopen 必须命中同一实例：
// 由此同时校验 dlsym 使用的符号名与 ge_ir_build.h 声明的重载一一对应（符号名写错会解析成空指针）。
TEST(GeCompilerApiTest, LoadsStubSymbolsMatchingHeaderDeclarations) {
  const td::internal::GeCompilerApi *api = nullptr;
  ASSERT_EQ(td::internal::AcquireGeCompilerApi(api), td::SUCCESS);
  ASSERT_NE(api, nullptr);
  EXPECT_EQ(api->initialize, static_cast<td::internal::GeBuildInitializeFn>(&ge::aclgrphBuildInitialize));
  EXPECT_EQ(api->finalize, static_cast<td::internal::GeBuildFinalizeFn>(&ge::aclgrphBuildFinalize));
  EXPECT_EQ(api->build_model, static_cast<td::internal::GeBuildModelFn>(&ge::aclgrphBuildModel));
  // 进程级只加载一次：重复获取返回同一入口表。
  const td::internal::GeCompilerApi *again = nullptr;
  ASSERT_EQ(td::internal::AcquireGeCompilerApi(again), td::SUCCESS);
  EXPECT_EQ(again, api);
}
