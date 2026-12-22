/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstdlib>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "codegen/compile_options.h"
#include "codegen/runner_compiler.h"

namespace {

class RunnerCompilerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    previous_home_ = ::getenv("ASCEND_HOME_PATH");
  }
  void TearDown() override {
    if (previous_home_ == nullptr) {
      ::unsetenv("ASCEND_HOME_PATH");
    } else {
      ::setenv("ASCEND_HOME_PATH", previous_home_, 1);
    }
  }

  static std::string Command(bool has_cpu) {
    td::CompileOptions opts;
    opts.torch_include_dir = "/torch/include";
    opts.torch_lib_dir = "/torch/lib";
    std::string command;
    EXPECT_EQ(td::RunnerCompiler::BuildCommand("/w/runner.cpp", "/w/runner.so", opts, has_cpu, command), td::SUCCESS);
    return command;
  }

  const char *previous_home_ = nullptr;
};

}  // namespace

TEST_F(RunnerCompilerTest, SourcePrecedesLibrariesSoAsNeededKeepsDtNeeded) {
  ::setenv("ASCEND_HOME_PATH", "/opt/ascend", 1);
  const std::string command = Command(true);
  // GNU ld 从左向右扫描：源文件必须排在 -l 之前，否则 --as-needed 会丢弃全部依赖库。
  const size_t source = command.find("'/w/runner.cpp'");
  const size_t torch = command.find("-ltorch");
  const size_t c10 = command.find("-lc10");
  const size_t ascendcl = command.find("-lascendcl");
  ASSERT_NE(source, std::string::npos);
  ASSERT_NE(torch, std::string::npos);
  ASSERT_NE(c10, std::string::npos);
  EXPECT_LT(source, torch);
  EXPECT_LT(source, c10);
  if (ascendcl != std::string::npos) {
    EXPECT_LT(source, ascendcl);
  }
}

TEST_F(RunnerCompilerTest, MultiWordCompilerOverrideIsSplitIntoArguments) {
  ::setenv("ASCEND_HOME_PATH", "/opt/ascend", 1);
  ::setenv("TD_RUNNER_CXX", "ccache g++", 1);
  std::string command = Command(false);
  ::unsetenv("TD_RUNNER_CXX");
  // "ccache g++" 必须拆成两个参数，而不是整体加引号当成一个不存在的程序。
  EXPECT_NE(command.find("'ccache' 'g++'"), std::string::npos) << command;
  EXPECT_EQ(command.find("'ccache g++'"), std::string::npos) << command;
}

TEST_F(RunnerCompilerTest, PrefersGppWhenItIsAvailable) {
  ::setenv("ASCEND_HOME_PATH", "/opt/ascend", 1);
  ::unsetenv("TD_RUNNER_CXX");
  if (std::system("env -u LD_PRELOAD g++ --version >/dev/null 2>&1") != 0) {
    GTEST_SKIP() << "g++ is not available";
  }
  const std::string command = Command(false);
  EXPECT_NE(command.find("'g++'"), std::string::npos) << command;
}
