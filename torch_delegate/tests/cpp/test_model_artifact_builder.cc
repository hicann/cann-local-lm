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

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <ge/ge_ir_build.h>
#include <graph/graph.h>

#include "codegen/model_artifact_builder.h"
#include "codegen/model_artifact_builder_c.h"
#include "codegen/om1_artifact_builder.h"
#include "common/logging/assert_macros.h"
#include "ge_stub/ge_compiler_stub_control.h"
#include "torch_delegate/model_artifact_builder.h"

namespace {

class ModelArtifactBuilderTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // ModelArtifactBuilder 不持有 GE 会话（契约：调用方须已初始化 GE）；桩现在与真实 GE 一致，
    // 未 Initialize 时 BuildModel 失败，因此这里模拟调用方已建立的外部会话。
    td::stub::GeCompilerStub::Instance().Reset();
    td::stub::GeCompilerStub::Instance().SimulateExternalSession();
  }
  void TearDown() override {
    td::stub::GeCompilerStub::Instance().Reset();
  }
};

td::TdArtifactOptions DefaultOptions() {
  td::TdArtifactOptions options{};
  options.struct_size = sizeof(options);
  options.build_options_json = R"({"input_shape":"1~32,1024","ge.externalWeight":"1"})";
  return options;
}

// SoC 版本只能在会话初始化时设置（aclgrphBuildModel 不接受 ge.soc_version）：Build 侧显式拒绝而不是静默忽略。
TEST_F(ModelArtifactBuilderTest, SocVersionIsRejectedBecauseBuildDoesNotOwnSession) {
  td::TdArtifactOptions options = DefaultOptions();
  options.soc_version = "Ascend910B2";
  td::ModelArtifactBuilder builder(&options);
  ge::Graph graph("td_builder_graph");
  td::TdArtifactOutput out{};
  out.struct_size = sizeof(out);
  EXPECT_EQ(builder.Build(graph, "subgraph_0", &out), td::INVALID_PARAM);
  EXPECT_EQ(td::stub::GeCompilerStub::Instance().BuildModelCount(), 0u);
}

}  // namespace

TEST_F(ModelArtifactBuilderTest, BuildReturnsSingleOmEntryWithoutTouchingSession) {
  td::stub::GeCompilerStub::Instance().SetModelBytes({0x4f, 0x4d, 0x00, 0x01});
  td::TdArtifactOptions options = DefaultOptions();
  td::ModelArtifactBuilder builder(&options);
  ge::Graph graph("td_builder_graph");
  td::TdArtifactOutput out{};
  out.struct_size = sizeof(out);
  ASSERT_EQ(builder.Build(graph, "subgraph_0", &out), td::SUCCESS);

  EXPECT_EQ(out.struct_size, sizeof(out));
  ASSERT_EQ(out.entry_count, 1u);
  EXPECT_STREQ(out.entries[0].logical_name, "npu/subgraph_0.om");
  EXPECT_EQ(out.entries[0].kind, td::TD_ARTIFACT_OM);
  EXPECT_EQ(out.entries[0].file_mode, 0644);
  ASSERT_EQ(out.entries[0].size, 4u);
  EXPECT_EQ(std::memcmp(out.entries[0].data, "\x4f\x4d\x00\x01", 4), 0);
  // Build 只做 aclgrphBuildModel，不触碰会话；build_options 与 precision 一并到达 BuildModel。
  EXPECT_EQ(td::stub::GeCompilerStub::Instance().InitializeCount(), 0u);
  EXPECT_EQ(td::stub::GeCompilerStub::Instance().FinalizeCount(), 0u);
  const auto build_options = td::stub::GeCompilerStub::Instance().BuildOptions();
  ASSERT_EQ(build_options.size(), 1u);
  EXPECT_EQ(build_options[0].count("ge.soc_version"), 0u);
  EXPECT_EQ(build_options[0].at("ge.exec.precision_mode"), "allow_fp32_to_fp16");
  EXPECT_EQ(build_options[0].at("input_shape"), "1~32,1024");
  EXPECT_EQ(build_options[0].at("ge.externalWeight"), "1");
}

TEST_F(ModelArtifactBuilderTest, EntriesStayValidUntilNextBuild) {
  td::TdArtifactOptions options = DefaultOptions();
  td::ModelArtifactBuilder builder(&options);
  ge::Graph graph("td_builder_graph");
  td::TdArtifactOutput first{};
  first.struct_size = sizeof(first);
  td::TdArtifactOutput second{};
  second.struct_size = sizeof(second);
  ASSERT_EQ(builder.Build(graph, "subgraph_0", &first), td::SUCCESS);
  const std::string name = first.entries[0].logical_name;
  const std::vector<uint8_t> bytes(first.entries[0].data, first.entries[0].data + first.entries[0].size);
  ASSERT_EQ(builder.Build(graph, "subgraph_1", &second), td::SUCCESS);
  EXPECT_STREQ(second.entries[0].logical_name, "npu/subgraph_1.om");
  EXPECT_EQ(name, "npu/subgraph_0.om");
  EXPECT_FALSE(bytes.empty());
}

// TdArtifactOptions 不暴露 model_format（本入口只产出 OM1）；空指针实参显式拒绝。
TEST_F(ModelArtifactBuilderTest, RejectsNullArguments) {
  td::TdArtifactOptions options = DefaultOptions();
  td::ModelArtifactBuilder builder(&options);
  ge::Graph graph("td_builder_graph");
  td::TdArtifactOutput out{};
  out.struct_size = sizeof(out);
  EXPECT_EQ(builder.Build(graph, "subgraph_0", nullptr), td::INVALID_PARAM);
  EXPECT_EQ(builder.Build(graph, nullptr, &out), td::INVALID_PARAM);
  EXPECT_EQ(builder.Build(graph, "", &out), td::INVALID_PARAM);
}

// 非法选项在 Create 即报错且不产出句柄（不再推迟到 Build）；成功调用清掉上一次失败遗留的错误串；
// TdArtifactOutput.struct_size 是入参，未声明容量时拒绝写出。
TEST_F(ModelArtifactBuilderTest, BridgeCreateRejectsInvalidOptionsAndOutputCapacity) {
  td::TdArtifactOptions bad = DefaultOptions();
  bad.build_options_json = "not-json";
  td::ModelArtifactBuilder bad_builder(&bad);
  EXPECT_EQ(bad_builder.InitStatus(), td::INVALID_PARAM);
  TdModelArtifactBuilderHandle *handle = reinterpret_cast<TdModelArtifactBuilderHandle *>(0x1);
  EXPECT_EQ(TdModelArtifactBuilderCreate(&bad, &handle), td::INVALID_PARAM);
  EXPECT_EQ(handle, nullptr);
  EXPECT_FALSE(std::string(TdModelArtifactBuilderLastError()).empty());

  td::TdArtifactOptions options = DefaultOptions();
  td::ModelArtifactBuilder builder(&options);
  EXPECT_EQ(builder.InitStatus(), td::SUCCESS);
  ge::Graph graph("td_builder_graph");
  td::TdArtifactOutput too_small{};
  too_small.struct_size = sizeof(uint64_t);
  EXPECT_EQ(builder.Build(graph, "subgraph_0", &too_small), td::INVALID_PARAM);

  ASSERT_EQ(TdModelArtifactBuilderCreate(&options, &handle), td::SUCCESS);
  EXPECT_NE(handle, nullptr);
  EXPECT_TRUE(std::string(TdModelArtifactBuilderLastError()).empty());
  ASSERT_EQ(TdModelArtifactBuilderDestroy(handle), td::SUCCESS);
}

TEST_F(ModelArtifactBuilderTest, Om1BuilderPropagatesBuildFailure) {
  td::stub::GeCompilerStub::Instance().SetBuildStatus(ge::GRAPH_FAILED);
  td::CompileOptions opts;
  td::Om1ArtifactBuilder builder;
  ge::Graph graph("td_builder_graph");
  td::ArtifactEntries entries;
  EXPECT_EQ(builder.Build(graph, "subgraph_0", opts, entries), td::FAILED);
  EXPECT_TRUE(entries.empty());
}

TEST_F(ModelArtifactBuilderTest, BridgeCollectsExternalWeightsIntoEntries) {
  const std::filesystem::path weight_dir = std::filesystem::temp_directory_path() / "td_builder_bridge_weights";
  std::filesystem::remove_all(weight_dir);
  std::filesystem::create_directories(weight_dir);
  // 外置权重由本次构建（GE）落盘：桩在 BuildModel 时按 ge.externalWeight=1 写入 Initialize 指定的目录。
  td::stub::GeCompilerStub::Instance().SetExternalWeightFiles({"w0.bin"});
  td::stub::GeCompilerStub::Instance().SimulateExternalSession(weight_dir.string());

  td::TdArtifactOptions options = DefaultOptions();
  TdModelArtifactBuilderHandle *handle = nullptr;
  ASSERT_EQ(TdModelArtifactBuilderCreate(&options, &handle), td::SUCCESS);
  ASSERT_NE(handle, nullptr);
  ge::Graph graph("td_builder_graph");
  td::TdArtifactOutput out{};
  out.struct_size = sizeof(out);
  ASSERT_EQ(TdModelArtifactBuilderBuild(handle, &graph, "subgraph_0", weight_dir.string().c_str(), &out), td::SUCCESS);
  ASSERT_EQ(out.entry_count, 2u);
  EXPECT_STREQ(out.entries[0].logical_name, "npu/subgraph_0.om");
  EXPECT_STREQ(out.entries[1].logical_name, "npu/subgraph_0/w0.bin");
  EXPECT_EQ(out.entries[1].kind, td::TD_ARTIFACT_EXTERNAL_WEIGHT);
  EXPECT_TRUE(std::filesystem::is_empty(weight_dir));
  // 桥自行校验调用方声明的输出容量，不替调用方改写 struct_size。
  td::TdArtifactOutput too_small{};
  too_small.struct_size = sizeof(uint64_t);
  EXPECT_EQ(TdModelArtifactBuilderBuild(handle, &graph, "subgraph_0", nullptr, &too_small), td::INVALID_PARAM);
  EXPECT_EQ(TdModelArtifactBuilderBuild(nullptr, &graph, "subgraph_0", nullptr, &out), td::INVALID_PARAM);
  ASSERT_EQ(TdModelArtifactBuilderDestroy(handle), td::SUCCESS);
  std::filesystem::remove_all(weight_dir);
}

// 收集目录必须专用于本次构建：目录里既有文件不能被当作权重收集并删除，构建前非空直接拒绝。
TEST_F(ModelArtifactBuilderTest, BridgeRejectsNonEmptyWeightDir) {
  const std::filesystem::path weight_dir = std::filesystem::temp_directory_path() / "td_builder_bridge_dirty";
  std::filesystem::remove_all(weight_dir);
  std::filesystem::create_directories(weight_dir);
  const std::filesystem::path user_file = weight_dir / "model.om";
  {
    std::ofstream stream(user_file, std::ios::binary);
    stream << "user";
  }

  td::TdArtifactOptions options = DefaultOptions();
  TdModelArtifactBuilderHandle *handle = nullptr;
  ASSERT_EQ(TdModelArtifactBuilderCreate(&options, &handle), td::SUCCESS);
  ASSERT_NE(handle, nullptr);
  ge::Graph graph("td_builder_graph");
  td::TdArtifactOutput out{};
  out.struct_size = sizeof(out);
  EXPECT_EQ(TdModelArtifactBuilderBuild(handle, &graph, "subgraph_0", weight_dir.string().c_str(), &out),
            td::INVALID_PARAM);
  EXPECT_EQ(td::stub::GeCompilerStub::Instance().BuildModelCount(), 0u);  // 未进入构建
  EXPECT_TRUE(std::filesystem::exists(user_file));
  EXPECT_FALSE(std::string(TdModelArtifactBuilderLastError()).empty());
  ASSERT_EQ(TdModelArtifactBuilderDestroy(handle), td::SUCCESS);
  std::filesystem::remove_all(weight_dir);
}

// LastError 携带本次调用内最近一条 ERROR 日志：ctypes 调用方不读 plog 也能拿到具体根因。
TEST_F(ModelArtifactBuilderTest, BridgeLastErrorCarriesRootCause) {
  td::stub::GeCompilerStub::Instance().SetBuildStatus(ge::GRAPH_FAILED);
  td::TdArtifactOptions options = DefaultOptions();
  TdModelArtifactBuilderHandle *handle = nullptr;
  ASSERT_EQ(TdModelArtifactBuilderCreate(&options, &handle), td::SUCCESS);
  ASSERT_NE(handle, nullptr);
  ge::Graph graph("td_builder_graph");
  td::TdArtifactOutput out{};
  out.struct_size = sizeof(out);
  EXPECT_EQ(TdModelArtifactBuilderBuild(handle, &graph, "subgraph_0", nullptr, &out), td::FAILED);
  const std::string last_error = TdModelArtifactBuilderLastError();
  EXPECT_NE(last_error.find("aclgrphBuildModel failed"), std::string::npos) << last_error;
  ASSERT_EQ(TdModelArtifactBuilderDestroy(handle), td::SUCCESS);
}
