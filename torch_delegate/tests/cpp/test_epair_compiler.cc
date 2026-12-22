/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

#include <gtest/gtest.h>
#include <ge/ge_ir_build.h>
#include <nlohmann/json.hpp>

#include "backend/epair_archive.h"
#include "backend/epair_compiler_c.h"
#include "common/epair_archive_constants.h"
#include "common/epair_archive_reader.h"
#include "common/epair_archive_writer.h"
#include "ge_stub/ge_compiler_stub_control.h"
#include "torch_delegate/epair_compiler.h"
#include "torch_delegate/model_artifact_builder.h"

#ifndef FIXTURES_DIR
#define FIXTURES_DIR "build/tests/cpp/fixtures"
#endif

namespace {

std::string Fixture(const char *name) {
  return std::string(FIXTURES_DIR) + "/" + name;
}

std::string TempPath(const std::string &name) {
  return (std::filesystem::temp_directory_path() / name).string();
}

std::string MakeDeployable(const std::string &suffix) {
  const std::string path = TempPath("td_compiler_deployable_" + suffix + ".epair");
  std::unique_ptr<td::EpairArchiveWriter> writer;
  EXPECT_EQ(td::EpairArchiveWriter::Create(path.c_str(), writer), td::SUCCESS);
  EXPECT_EQ(writer->CopyFrom(Fixture("annotated_mm_add.epair").c_str()), td::SUCCESS);
  const char payload[] = "x";
  EXPECT_EQ(writer->WriteRecord(td::epair_spec::kRunnerEntryName, payload, sizeof(payload)), td::SUCCESS);
  // 合法的 deployable：manifest 带 epair_kind=deployable（否则 Kind() 判为 kInvalidKind，测不到 kDeployable 分支）。
  const std::string manifest = R"({"epair_kind":"deployable","compile":{"layout_version":1}})";
  EXPECT_EQ(writer->WriteRecord(td::epair_spec::kAnnotatedManifestJson, manifest.data(), manifest.size()), td::SUCCESS);
  EXPECT_EQ(writer->Finish(), td::SUCCESS);
  return path;
}

}  // namespace

TEST(EpairCompilerTest, RejectsDeployableInput) {
  const std::string input = MakeDeployable("input");
  const std::string output = TempPath("td_compiler_out_reject.epair");
  td::TdCompileOptions options{};
  options.struct_size = sizeof(options);
  td::EpairCompiler compiler(&options);
  EXPECT_EQ(compiler.CompileDeployable(input.c_str(), output.c_str()), td::INVALID_PARAM);
  EXPECT_FALSE(std::filesystem::exists(output));
  std::filesystem::remove(input);
}

TEST(EpairCompilerTest, Om2IsUnimplemented) {
  td::TdCompileOptions options{};
  options.struct_size = sizeof(options);
  options.model_format = "om2";
  td::EpairCompiler compiler(&options);
  const std::string output = TempPath("td_compiler_out_om2.epair");
  EXPECT_EQ(compiler.CompileDeployable(Fixture("annotated_mm_add.epair").c_str(), output.c_str()), td::UNIMPLEMENTED);
}

TEST(EpairCompilerTest, GeJitIsUnimplemented) {
  td::TdCompileOptions options{};
  options.struct_size = sizeof(options);
  options.backend = "ge_jit";
  td::EpairCompiler compiler(&options);
  const std::string output = TempPath("td_compiler_out_jit.epair");
  EXPECT_EQ(compiler.CompileDeployable(Fixture("annotated_mm_add.epair").c_str(), output.c_str()), td::UNIMPLEMENTED);
}

TEST(EpairCompilerTest, PartitionErrorReturnsInvalidParam) {
  td::TdCompileOptions options{};
  options.struct_size = sizeof(options);
  td::EpairCompiler compiler(&options);
  const std::string output = TempPath("td_compiler_out_bad.epair");
  EXPECT_EQ(compiler.CompileDeployable(Fixture("missing_op_type.epair").c_str(), output.c_str()), td::INVALID_PARAM);
  EXPECT_FALSE(std::filesystem::exists(output));
}

TEST(EpairCompilerTest, SymScalarInputIsUnimplemented) {
  td::TdCompileOptions options{};
  options.struct_size = sizeof(options);
  td::EpairCompiler compiler(&options);
  const std::string output = TempPath("td_compiler_out_sym.epair");
  EXPECT_EQ(compiler.CompileDeployable(Fixture("annotated_sym_int_input.epair").c_str(), output.c_str()),
            td::UNIMPLEMENTED);
}

namespace {

// 全链路（stub）：真实走 CompileDeployable → GeOfflineSession → Om1ArtifactBuilder → RunnerCompiler → 打包。
class EpairCompilerChainTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (std::getenv("ASCEND_HOME_PATH") == nullptr) {
      GTEST_SKIP() << "ASCEND_HOME_PATH is required for RunnerCompiler";
    }
    td::stub::GeCompilerStub::Instance().Reset();
    td::stub::GeCompilerStub::Instance().SetModelBytes({0x4f, 0x4d, 0x42, 0x59, 0x54, 0x45, 0x53});
    output_ = TempPath("td_compiler_chain_" + std::to_string(::getpid()) + ".epair");
    std::filesystem::remove(output_);
  }
  void TearDown() override {
    td::stub::GeCompilerStub::Instance().Reset();
    std::filesystem::remove(output_);
    std::filesystem::remove_all(weight_dir_);
  }

  static td::TdCompileOptions Options() {
    td::TdCompileOptions options{};
    options.struct_size = sizeof(options);
    options.soc_version = "Ascend910B2";
    return options;
  }

  nlohmann::json Manifest() const {
    auto archive = td::EpairArchive::TryCreate(output_.c_str());
    EXPECT_NE(archive, nullptr);
    if (archive == nullptr) {
      return nlohmann::json::object();
    }
    return nlohmann::json::parse(archive->ReadRecord(td::epair_spec::kAnnotatedManifestJson).AsString());
  }

  std::vector<std::string> RecordNames() const {
    td::EpairArchiveReader reader(output_);
    return reader.ListRecords();
  }

  std::string output_;
  std::filesystem::path weight_dir_ = std::filesystem::temp_directory_path() / "td_compiler_chain_weights";
  std::string weight_dir_str_;  // TdCompileOptions 只借用指针，字符串需与编译器对象同生命周期
};

}  // namespace

TEST_F(EpairCompilerChainTest, FullChainOwnsSessionOnceAndWritesLayoutManifest) {
  td::EpairCompiler compiler(nullptr);
  ASSERT_EQ(compiler.CompileDeployable(Fixture("annotated_mm_add.epair").c_str(), output_.c_str()), td::SUCCESS);

  auto &stub = td::stub::GeCompilerStub::Instance();
  EXPECT_EQ(stub.InitializeCount(), 1u);
  EXPECT_EQ(stub.FinalizeCount(), 1u);
  EXPECT_FALSE(stub.Initialized());
  EXPECT_GE(stub.BuildModelCount(), 1u);

  const nlohmann::json manifest = Manifest();
  ASSERT_TRUE(manifest.contains("compile"));
  const nlohmann::json &compile = manifest["compile"];
  EXPECT_EQ(compile.at("layout_version"), 1);
  EXPECT_EQ(compile.at("inherits_weights"), false);
  EXPECT_EQ(compile.at("external_weight"), false);
  ASSERT_TRUE(compile.at("subgraphs").is_array());
  ASSERT_GE(compile.at("subgraphs").size(), 1u);
  EXPECT_EQ(compile.at("subgraphs")[0].at("format"), "om");
  EXPECT_EQ(compile.at("subgraphs")[0].at("files")[0].at("kind"), "om");
  EXPECT_EQ(compile.at("subgraphs")[0].at("files")[0].at("mode"), "0644");

  bool has_om = false;
  for (const std::string &name : RecordNames()) {
    EXPECT_NE(name.compare(0, 13, "data/weights/"), 0) << name;
    EXPECT_NE(name.compare(0, 15, "data/constants/"), 0) << name;
    has_om = has_om || name == "npu/subgraph_0.om";
  }
  EXPECT_TRUE(has_om);
}

TEST_F(EpairCompilerChainTest, ReuseSessionSkipsInitializeAndFinalize) {
  td::TdCompileOptions options = Options();
  options.reuse_existing_session = 1;
  // reuse 模式由调用方保证 GE 已初始化：这里模拟进程里已存在外部会话。
  td::stub::GeCompilerStub::Instance().SimulateExternalSession();
  td::EpairCompiler compiler(&options);
  ASSERT_EQ(compiler.CompileDeployable(Fixture("annotated_mm_add.epair").c_str(), output_.c_str()), td::SUCCESS);
  EXPECT_EQ(td::stub::GeCompilerStub::Instance().InitializeCount(), 0u);
  EXPECT_EQ(td::stub::GeCompilerStub::Instance().FinalizeCount(), 0u);
}

TEST_F(EpairCompilerChainTest, OptionsLayeringReachesInitializeAndBuildModelSeparately) {
  td::TdCompileOptions options = Options();
  options.global_options_json = R"({"ge.graphRunMode":"0"})";
  options.build_options_json = R"({"input_shape":"1~32,1024","ge.externalWeight":"1"})";
  td::EpairCompiler compiler(&options);
  ASSERT_EQ(compiler.CompileDeployable(Fixture("annotated_mm_add.epair").c_str(), output_.c_str()), td::SUCCESS);

  const auto init_options = td::stub::GeCompilerStub::Instance().InitializeOptions();
  ASSERT_EQ(init_options.size(), 1u);
  EXPECT_EQ(init_options[0].at("ge.graphRunMode"), "0");
  EXPECT_EQ(init_options[0].count("input_shape"), 0u);
  EXPECT_EQ(init_options[0].count("ge.externalWeight"), 0u);
  const auto build_options = td::stub::GeCompilerStub::Instance().BuildOptions();
  ASSERT_GE(build_options.size(), 1u);
  // SoC 版本是进程级选项：只出现在 Initialize（ge.socVersion），aclgrphBuildModel 不接受 ge.soc_version。
  EXPECT_EQ(init_options[0].at("ge.socVersion"), "Ascend910B2");
  EXPECT_EQ(build_options[0].count("ge.soc_version"), 0u);
  EXPECT_EQ(build_options[0].at("input_shape"), "1~32,1024");
  EXPECT_EQ(build_options[0].count("ge.graphRunMode"), 0u);
}

TEST_F(EpairCompilerChainTest, ExternalWeightsAreCollectedIntoArchiveAndDirectoryCleared) {
  td::stub::GeCompilerStub::Instance().SetExternalWeightFiles({"w0.bin", "w1.bin"});
  td::TdCompileOptions options = Options();
  weight_dir_str_ = weight_dir_.string();
  options.external_weight_dir = weight_dir_str_.c_str();
  // 与真实链路一致：外置权重需要 per-model 的 ge.externalWeight=1。
  const std::string build_json = R"({"ge.externalWeight":"1"})";
  options.build_options_json = build_json.c_str();
  td::EpairCompiler compiler(&options);
  ASSERT_EQ(compiler.CompileDeployable(Fixture("annotated_mm_add.epair").c_str(), output_.c_str()), td::SUCCESS);

  size_t weights = 0;
  for (const std::string &name : RecordNames()) {
    if (name.compare(0, 15, "npu/subgraph_0/") == 0 && name != "npu/subgraph_0.om") {
      ++weights;
      EXPECT_EQ(name.find("meta.json"), std::string::npos) << name;
    }
  }
  EXPECT_EQ(weights, 2u);
  EXPECT_EQ(Manifest()["compile"].at("external_weight"), true);
  EXPECT_TRUE(std::filesystem::is_empty(weight_dir_));
}

TEST_F(EpairCompilerChainTest, BuildFailureReleasesSessionAndRemovesOutput) {
  td::stub::GeCompilerStub::Instance().SetBuildStatus(ge::GRAPH_FAILED);
  td::EpairCompiler compiler(nullptr);
  EXPECT_EQ(compiler.CompileDeployable(Fixture("annotated_mm_add.epair").c_str(), output_.c_str()), td::FAILED);
  EXPECT_EQ(td::stub::GeCompilerStub::Instance().InitializeCount(), 1u);
  EXPECT_EQ(td::stub::GeCompilerStub::Instance().FinalizeCount(), 1u);
  EXPECT_FALSE(std::filesystem::exists(output_));
}

TEST(EpairCompilerTest, ReuseSessionConflictsWithGlobalOptions) {
  td::TdCompileOptions options{};
  options.struct_size = sizeof(options);
  options.reuse_existing_session = 1;
  options.global_options_json = R"({"ge.graphRunMode":"0"})";
  td::EpairCompiler compiler(&options);
  const std::string output = TempPath("td_compiler_out_reuse_conflict.epair");
  EXPECT_EQ(compiler.CompileDeployable(Fixture("annotated_mm_add.epair").c_str(), output.c_str()), td::INVALID_PARAM);
  EXPECT_FALSE(std::filesystem::exists(output));
}

TEST(EpairCompilerTest, InvalidOptionsJsonIsRejected) {
  td::TdCompileOptions options{};
  options.struct_size = sizeof(options);
  options.build_options_json = "[1,2]";
  td::EpairCompiler compiler(&options);
  const std::string output = TempPath("td_compiler_out_bad_json.epair");
  EXPECT_EQ(compiler.CompileDeployable(Fixture("annotated_mm_add.epair").c_str(), output.c_str()), td::INVALID_PARAM);
  EXPECT_FALSE(std::filesystem::exists(output));
}

// 设计：CPU 段消费权重属于 v1 能力边界，CompileDeployable 返回 UNIMPLEMENTED 且不产出文件。
TEST(EpairCompilerTest, CpuSegmentWeightInputIsUnimplemented) {
  td::TdCompileOptions options{};
  options.struct_size = sizeof(options);
  td::EpairCompiler compiler(&options);
  const std::string output = TempPath("td_compiler_out_cpu_weight.epair");
  std::filesystem::remove(output);
  EXPECT_EQ(compiler.CompileDeployable(Fixture("cpu_weight_input.epair").c_str(), output.c_str()), td::UNIMPLEMENTED);
  EXPECT_FALSE(std::filesystem::exists(output));
}

TEST_F(EpairCompilerChainTest, NonEmptyExternalWeightDirIsRejected) {
  weight_dir_str_ = weight_dir_.string();
  std::filesystem::create_directories(weight_dir_);
  const std::string stray = (weight_dir_ / "user_file.bin").string();
  {
    std::ofstream stream(stray, std::ios::binary);
    stream << "user";
  }
  td::TdCompileOptions options = Options();
  options.external_weight_dir = weight_dir_str_.c_str();
  td::EpairCompiler compiler(&options);
  EXPECT_EQ(compiler.CompileDeployable(Fixture("annotated_mm_add.epair").c_str(), output_.c_str()), td::INVALID_PARAM);
  // 非空目录里用户自己的文件不能被当作权重收集或删除。
  EXPECT_TRUE(std::filesystem::exists(stray));
}

// 非法选项在 C 桥 Create 即报错且不产出句柄；成功调用清掉上一次失败遗留的错误串。
TEST(EpairCompilerTest, BridgeCreateRejectsInvalidOptionsAndClearsStaleError) {
  td::TdCompileOptions bad{};
  bad.struct_size = sizeof(bad);
  bad.build_options_json = "not-json";
  td::EpairCompiler bad_compiler(&bad);
  EXPECT_EQ(bad_compiler.InitStatus(), td::INVALID_PARAM);
  TdEpairCompilerHandle *handle = reinterpret_cast<TdEpairCompilerHandle *>(0x1);
  EXPECT_EQ(TdEpairCompilerCreate(&bad, &handle), td::INVALID_PARAM);
  EXPECT_EQ(handle, nullptr);
  EXPECT_FALSE(std::string(TdEpairCompilerLastError()).empty());

  td::TdCompileOptions options{};
  ASSERT_EQ(TdEpairCompilerCreate(&options, &handle), td::SUCCESS);
  EXPECT_NE(handle, nullptr);
  EXPECT_TRUE(std::string(TdEpairCompilerLastError()).empty());
  EXPECT_EQ(TdEpairCompilerDestroy(handle), td::SUCCESS);
}

TEST(EpairCompilerTest, StructSizeZeroIsRejected) {
  td::TdCompileOptions options{};
  options.struct_size = 0;  // 未填 struct_size 不能静默丢弃全部选项
  options.reuse_existing_session = 1;
  td::EpairCompiler compiler(&options);
  const std::string output = TempPath("td_compiler_out_struct_size.epair");
  EXPECT_EQ(compiler.CompileDeployable(Fixture("annotated_mm_add.epair").c_str(), output.c_str()), td::INVALID_PARAM);
}

TEST(EpairCompilerTest, StructSizeDefaultsToSizeof) {
  td::TdCompileOptions options{};
  EXPECT_EQ(options.struct_size, sizeof(td::TdCompileOptions));
  td::TdArtifactOptions artifact_options{};
  EXPECT_EQ(artifact_options.struct_size, sizeof(td::TdArtifactOptions));
}
