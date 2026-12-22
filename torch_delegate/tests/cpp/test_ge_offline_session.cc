/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>

#include <ge/ge_ir_build.h>

#include "codegen/compile_options.h"
#include "codegen/ge_offline_session.h"
#include "ge_stub/ge_compiler_stub_control.h"

namespace {

class GeOfflineSessionTest : public ::testing::Test {
 protected:
  void SetUp() override {
    td::stub::GeCompilerStub::Instance().Reset();
  }
  void TearDown() override {
    EXPECT_FALSE(td::stub::GeCompilerStub::Instance().Initialized());
    td::stub::GeCompilerStub::Instance().Reset();
  }
};

}  // namespace

TEST_F(GeOfflineSessionTest, AcquireInitializesOnceAndReleasesOnDestruction) {
  td::CompileOptions opts;
  opts.soc_version = "Ascend910B2";
  opts.global_options = {{"ge.graphRunMode", "0"}};
  opts.external_weight_dir = "/tmp/td_ext_weight";
  {
    td::GeOfflineSession session;
    EXPECT_FALSE(session.Active());
    EXPECT_EQ(td::GeOfflineSession::Acquire(opts, session), td::SUCCESS);
    EXPECT_TRUE(session.Active());
    EXPECT_TRUE(td::stub::GeCompilerStub::Instance().Initialized());
    EXPECT_EQ(td::stub::GeCompilerStub::Instance().InitializeCount(), 1u);
    const auto options = td::stub::GeCompilerStub::Instance().InitializeOptions();
    ASSERT_EQ(options.size(), 1u);
    EXPECT_EQ(options[0].at("ge.socVersion"), "Ascend910B2");
    EXPECT_EQ(options[0].at("ge.graphRunMode"), "0");
    EXPECT_EQ(options[0].at("ge.externalWeightDir"), "/tmp/td_ext_weight");
    EXPECT_EQ(td::stub::GeCompilerStub::Instance().FinalizeCount(), 0u);
  }
  EXPECT_EQ(td::stub::GeCompilerStub::Instance().FinalizeCount(), 1u);
}

TEST_F(GeOfflineSessionTest, ReuseExistingSessionIsNoOp) {
  td::CompileOptions opts;
  opts.reuse_existing_session = true;
  {
    td::GeOfflineSession session;
    EXPECT_EQ(td::GeOfflineSession::Acquire(opts, session), td::SUCCESS);
    EXPECT_FALSE(session.Active());
  }
  EXPECT_EQ(td::stub::GeCompilerStub::Instance().InitializeCount(), 0u);
  EXPECT_EQ(td::stub::GeCompilerStub::Instance().FinalizeCount(), 0u);
}

TEST_F(GeOfflineSessionTest, InitializeFailureLeavesSessionInactive) {
  td::stub::GeCompilerStub::Instance().SetInitializeStatus(ge::GRAPH_FAILED);
  td::CompileOptions opts;
  {
    td::GeOfflineSession session;
    EXPECT_EQ(td::GeOfflineSession::Acquire(opts, session), td::FAILED);
    EXPECT_FALSE(session.Active());
  }
  EXPECT_EQ(td::stub::GeCompilerStub::Instance().InitializeCount(), 1u);
  EXPECT_EQ(td::stub::GeCompilerStub::Instance().FinalizeCount(), 0u);
}

TEST_F(GeOfflineSessionTest, NestedAcquireInitializesOnceAndFinalizesOnLastRelease) {
  // 进程级引用计数：两个会话重叠持有时只在 0->1 时 Initialize、1->0 时 Finalize。
  td::CompileOptions opts;
  {
    td::GeOfflineSession first;
    td::GeOfflineSession second;
    ASSERT_EQ(td::GeOfflineSession::Acquire(opts, first), td::SUCCESS);
    ASSERT_EQ(td::GeOfflineSession::Acquire(opts, second), td::SUCCESS);
    EXPECT_EQ(td::stub::GeCompilerStub::Instance().InitializeCount(), 1u);
    EXPECT_TRUE(td::stub::GeCompilerStub::Instance().Initialized());
  }
  EXPECT_EQ(td::stub::GeCompilerStub::Instance().FinalizeCount(), 1u);
  EXPECT_FALSE(td::stub::GeCompilerStub::Instance().Initialized());
}

TEST_F(GeOfflineSessionTest, NestedAcquireWithDifferentOptionsIsRejected) {
  td::CompileOptions first_opts;
  td::CompileOptions second_opts;
  second_opts.global_options = {{"ge.graphRunMode", "0"}};
  td::GeOfflineSession first;
  ASSERT_EQ(td::GeOfflineSession::Acquire(first_opts, first), td::SUCCESS);
  {
    td::GeOfflineSession second;
    EXPECT_EQ(td::GeOfflineSession::Acquire(second_opts, second), td::INVALID_PARAM);
    EXPECT_FALSE(second.Active());
  }
  EXPECT_EQ(td::stub::GeCompilerStub::Instance().FinalizeCount(), 0u);
}
