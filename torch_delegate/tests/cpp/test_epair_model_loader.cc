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

#include <map>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "torch_delegate/epair_model_loader.h"
#include "backend/epair_model_loader_c.h"
#include "backend/epair_archive.h"
#include "common/epair_archive_constants.h"
#include "ge_stub/ge_stub_control.h"

#ifndef FIXTURES_DIR
#define FIXTURES_DIR "build/tests/cpp/fixtures"
#endif

namespace {

const std::string kAnnotated = std::string(FIXTURES_DIR) + "/annotated_mm_add.epair";
const std::string kMalformedShapeDim = std::string(FIXTURES_DIR) + "/annotated_mm_add_bad_shape_dim.epair";
const std::string kCorruptedWeightRecord = std::string(FIXTURES_DIR) + "/annotated_mm_add_corrupted_record.epair";
const std::string kMissingGraphSource = std::string(FIXTURES_DIR) + "/missing_graph_source.epair";
const std::string kSymIntInput = std::string(FIXTURES_DIR) + "/annotated_sym_int_input.epair";

// 构造指定 placement 的 int64 标量 tensor；host 数据须由调用方保证生命周期。
gert::Tensor MakeInt64ScalarTensor(int64_t &host_value, void *fake_device_addr, gert::TensorPlacement placement) {
  gert::Tensor tensor;
  tensor.SetDataType(ge::DT_INT64);
  tensor.MutableFormat() = gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, {});
  void *addr = (placement == gert::kOnHost) ? static_cast<void *>(&host_value) : fake_device_addr;
  gert::TensorData tensor_data(addr, nullptr, sizeof(int64_t), placement);
  tensor.SetData(std::move(tensor_data));
  return tensor;
}

gert::Tensor MakeFloatDeviceTensor(void *fake_device_addr) {
  gert::Tensor tensor;
  tensor.SetDataType(ge::DT_FLOAT);
  tensor.MutableFormat() = gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, {});
  gert::TensorData tensor_data(fake_device_addr, nullptr, sizeof(float), gert::kOnDeviceHbm);
  tensor.SetData(std::move(tensor_data));
  return tensor;
}

}  // namespace

namespace td {

class EpairModelLoaderTest : public ::testing::Test {
 protected:
  void SetUp() override {
    stub::GeApiStub::Instance().Reset();
  }

  void TearDown() override {
    stub::GeApiStub::Instance().Reset();
  }
};

TEST_F(EpairModelLoaderTest, RunBeforeLoadRejected) {
  EpairModelLoader loader(kAnnotated.c_str());
  std::vector<gert::Tensor> inputs;
  std::vector<gert::Tensor> outputs;
  EXPECT_EQ(loader.RunModelWithStreamAsync(nullptr, inputs, outputs), FAILED);
}

TEST_F(EpairModelLoaderTest, ConstructorFailurePropagatesToCompileAndLoad) {
  EpairModelLoader loader(kMissingGraphSource.c_str());
  std::map<ge::AscendString, ge::AscendString> options;
  EXPECT_EQ(loader.CompileAndLoad(options, nullptr), FAILED);
}

TEST_F(EpairModelLoaderTest, GetInitStatusReflectsConstructionResult) {
  EpairModelLoader ok(kAnnotated.c_str());
  EXPECT_EQ(ok.GetInitStatus(), SUCCESS);

  EpairModelLoader bad(kMissingGraphSource.c_str());
  EXPECT_EQ(bad.GetInitStatus(), FAILED);
}

// 对外头文件承诺构造函数不抛出异常：畸形 / 损坏的归档只能通过 GetInitStatus 报告失败，
// 直接使用 C++ API 的调用方不会收到异常。
TEST_F(EpairModelLoaderTest, ConstructorDoesNotThrowOnMalformedArchive) {
  EpairModelLoader malformed(kMalformedShapeDim.c_str());
  EXPECT_EQ(malformed.GetInitStatus(), FAILED);

  EpairModelLoader corrupted(kCorruptedWeightRecord.c_str());
  EXPECT_EQ(corrupted.GetInitStatus(), FAILED);
}

TEST_F(EpairModelLoaderTest, CompileSucceedsForAnnotatedModel) {
  EpairModelLoader loader(kAnnotated.c_str());
  std::map<ge::AscendString, ge::AscendString> options;
  EXPECT_EQ(loader.CompileAndLoad(options, nullptr), SUCCESS);
  EXPECT_EQ(stub::GeApiStub::Instance().RegisteredGraphCount(), 1u);
}

TEST_F(EpairModelLoaderTest, CompileAndLoadSucceedsWithNullStream) {
  EpairModelLoader loader(kAnnotated.c_str());
  std::map<ge::AscendString, ge::AscendString> options;
  EXPECT_EQ(loader.CompileAndLoad(options, nullptr), SUCCESS);
}

TEST_F(EpairModelLoaderTest, CompileAndLoadIsIdempotent) {
  EpairModelLoader loader(kAnnotated.c_str());
  std::map<ge::AscendString, ge::AscendString> options;
  ASSERT_EQ(loader.CompileAndLoad(options, nullptr), SUCCESS);
  EXPECT_EQ(loader.CompileAndLoad(options, nullptr), SUCCESS);
  EXPECT_EQ(stub::GeApiStub::Instance().RegisteredGraphCount(), 1u);
}

TEST_F(EpairModelLoaderTest, RunSucceedsAfterCompileAndLoad) {
  EpairModelLoader loader(kAnnotated.c_str());
  std::map<ge::AscendString, ge::AscendString> options;
  ASSERT_EQ(loader.CompileAndLoad(options, nullptr), SUCCESS);
  std::vector<gert::Tensor> inputs;
  std::vector<gert::Tensor> outputs;
  EXPECT_EQ(loader.RunModelWithStreamAsync(nullptr, inputs, outputs), SUCCESS);
}

TEST_F(EpairModelLoaderTest, RunModelBeforeLoadRejected) {
  EpairModelLoader loader(kAnnotated.c_str());
  std::vector<gert::Tensor> inputs;
  std::vector<gert::Tensor> outputs;
  EXPECT_EQ(loader.RunModel(inputs, outputs), FAILED);
}

TEST_F(EpairModelLoaderTest, RunModelSucceedsAfterCompileAndLoad) {
  EpairModelLoader loader(kAnnotated.c_str());
  std::map<ge::AscendString, ge::AscendString> options;
  ASSERT_EQ(loader.CompileAndLoad(options, nullptr), SUCCESS);
  std::vector<gert::Tensor> inputs;
  std::vector<gert::Tensor> outputs;
  EXPECT_EQ(loader.RunModel(inputs, outputs), SUCCESS);
  EXPECT_FALSE(outputs.empty());
}

TEST_F(EpairModelLoaderTest, RunModelPropagatesGeSessionRunFailure) {
  stub::GeApiStub::Instance().SetRunGraphStatus(ge::FAILED);
  EpairModelLoader loader(kAnnotated.c_str());
  std::map<ge::AscendString, ge::AscendString> options;
  ASSERT_EQ(loader.CompileAndLoad(options, nullptr), SUCCESS);
  std::vector<gert::Tensor> inputs;
  std::vector<gert::Tensor> outputs;
  EXPECT_EQ(loader.RunModel(inputs, outputs), FAILED);
}

TEST_F(EpairModelLoaderTest, RunModelRejectedAfterAsyncRun) {
  EpairModelLoader loader(kAnnotated.c_str());
  std::map<ge::AscendString, ge::AscendString> options;
  ASSERT_EQ(loader.CompileAndLoad(options, nullptr), SUCCESS);
  std::vector<gert::Tensor> inputs;
  std::vector<gert::Tensor> outputs;
  ASSERT_EQ(loader.RunModelWithStreamAsync(nullptr, inputs, outputs), SUCCESS);
  EXPECT_EQ(loader.RunModel(inputs, outputs), FAILED);
}

TEST_F(EpairModelLoaderTest, RunModelWithStreamAsyncRejectedAfterSyncRun) {
  EpairModelLoader loader(kAnnotated.c_str());
  std::map<ge::AscendString, ge::AscendString> options;
  ASSERT_EQ(loader.CompileAndLoad(options, nullptr), SUCCESS);
  std::vector<gert::Tensor> inputs;
  std::vector<gert::Tensor> outputs;
  ASSERT_EQ(loader.RunModel(inputs, outputs), SUCCESS);
  EXPECT_EQ(loader.RunModelWithStreamAsync(nullptr, inputs, outputs), FAILED);
}

TEST_F(EpairModelLoaderTest, CompilePropagatesGeSessionAddGraphFailure) {
  stub::GeApiStub::Instance().SetAddGraphStatus(ge::FAILED);
  EpairModelLoader loader(kAnnotated.c_str());
  std::map<ge::AscendString, ge::AscendString> options;
  EXPECT_EQ(loader.CompileAndLoad(options, nullptr), FAILED);
}

// fixture 用户输入: [x(Tensor, device), batch_size(SymInt, host)]，sym 输入传 device tensor 应被拒绝
TEST_F(EpairModelLoaderTest, RunModelRejectsDeviceSymIntInput) {
  EpairModelLoader loader(kSymIntInput.c_str());
  std::map<ge::AscendString, ge::AscendString> options;
  ASSERT_EQ(loader.CompileAndLoad(options, nullptr), SUCCESS);
  int64_t host_value = 4;
  std::vector<gert::Tensor> inputs;
  inputs.push_back(MakeFloatDeviceTensor(reinterpret_cast<void *>(0x1000)));
  inputs.push_back(MakeInt64ScalarTensor(host_value, reinterpret_cast<void *>(0x2000), gert::kOnDeviceHbm));
  std::vector<gert::Tensor> outputs;
  EXPECT_EQ(loader.RunModel(inputs, outputs), INVALID_PARAM);
}

TEST_F(EpairModelLoaderTest, RunModelAcceptsHostSymIntInput) {
  EpairModelLoader loader(kSymIntInput.c_str());
  std::map<ge::AscendString, ge::AscendString> options;
  ASSERT_EQ(loader.CompileAndLoad(options, nullptr), SUCCESS);
  int64_t host_value = 4;
  std::vector<gert::Tensor> inputs;
  inputs.push_back(MakeFloatDeviceTensor(reinterpret_cast<void *>(0x1000)));
  inputs.push_back(MakeInt64ScalarTensor(host_value, nullptr, gert::kOnHost));
  std::vector<gert::Tensor> outputs;
  EXPECT_EQ(loader.RunModel(inputs, outputs), SUCCESS);
}

TEST_F(EpairModelLoaderTest, RunModelWithStreamAsyncRejectsDeviceSymIntInput) {
  EpairModelLoader loader(kSymIntInput.c_str());
  std::map<ge::AscendString, ge::AscendString> options;
  ASSERT_EQ(loader.CompileAndLoad(options, nullptr), SUCCESS);
  int64_t host_value = 4;
  std::vector<gert::Tensor> inputs;
  inputs.push_back(MakeFloatDeviceTensor(reinterpret_cast<void *>(0x1000)));
  inputs.push_back(MakeInt64ScalarTensor(host_value, reinterpret_cast<void *>(0x2000), gert::kOnDeviceHbm));
  std::vector<gert::Tensor> outputs;
  EXPECT_EQ(loader.RunModelWithStreamAsync(nullptr, inputs, outputs), INVALID_PARAM);
}

TEST_F(EpairModelLoaderTest, RunModelRejectsMissingSymIntInput) {
  EpairModelLoader loader(kSymIntInput.c_str());
  std::map<ge::AscendString, ge::AscendString> options;
  ASSERT_EQ(loader.CompileAndLoad(options, nullptr), SUCCESS);
  std::vector<gert::Tensor> inputs;
  inputs.push_back(MakeFloatDeviceTensor(reinterpret_cast<void *>(0x1000)));
  std::vector<gert::Tensor> outputs;
  EXPECT_EQ(loader.RunModel(inputs, outputs), INVALID_PARAM);
}

TEST_F(EpairModelLoaderTest, GetGEGraphReturnsValidGraph) {
  EpairModelLoader loader(kAnnotated.c_str());
  ge::Graph graph;
  EXPECT_EQ(loader.GetGEGraph(&graph), SUCCESS);
  const auto nodes = graph.GetDirectNode();
  const std::vector<std::pair<std::string, std::string>> expect_nodes = {
      {"p_weight", "Const"}, {"b_bias", "Const"}, {"x", "Data"},
      {"MatMul", "MatMul"},  {"Add", "Add"},      {"Node_Output", "NetOutput"},
  };
  EXPECT_EQ(nodes.size(), expect_nodes.size());
  for (size_t idx = 0; idx < nodes.size(); ++idx) {
    const auto &node = nodes[idx];
    ge::AscendString name;
    ge::AscendString type;
    node.GetName(name);
    node.GetType(type);
    EXPECT_EQ(expect_nodes[idx].first, name.GetString());
    EXPECT_EQ(expect_nodes[idx].second, type.GetString());
  }
}

// ===========================================================================
// 内部 C ABI（epair_model_loader_c.h）
// ===========================================================================

class EpairModelLoaderCAbiTest : public ::testing::Test {
 protected:
  void SetUp() override {
    stub::GeApiStub::Instance().Reset();
  }

  void TearDown() override {
    stub::GeApiStub::Instance().Reset();
  }
};

TEST_F(EpairModelLoaderCAbiTest, CreateRejectsNullHandleOutParam) {
  EXPECT_EQ(TdEpairModelLoaderCreate(kAnnotated.c_str(), nullptr), INVALID_PARAM);
}

TEST_F(EpairModelLoaderCAbiTest, CreateRejectsNullPath) {
  TdEpairModelLoaderHandle *handle = nullptr;
  EXPECT_EQ(TdEpairModelLoaderCreate(nullptr, &handle), INVALID_PARAM);
  EXPECT_EQ(handle, nullptr);
}

TEST_F(EpairModelLoaderCAbiTest, CreateRejectsEmptyPath) {
  TdEpairModelLoaderHandle *handle = nullptr;
  EXPECT_EQ(TdEpairModelLoaderCreate("", &handle), INVALID_PARAM);
  EXPECT_EQ(handle, nullptr);
}

TEST_F(EpairModelLoaderCAbiTest, CreateSucceedsAndOutputsHandle) {
  TdEpairModelLoaderHandle *handle = nullptr;
  EXPECT_EQ(TdEpairModelLoaderCreate(kAnnotated.c_str(), &handle), SUCCESS);
  ASSERT_NE(handle, nullptr);
  EXPECT_EQ(TdEpairModelLoaderDestroy(handle), SUCCESS);
}

TEST_F(EpairModelLoaderCAbiTest, CreateFailureSetsLastError) {
  TdEpairModelLoaderHandle *handle = nullptr;
  EXPECT_EQ(TdEpairModelLoaderCreate(kMissingGraphSource.c_str(), &handle), FAILED);
  EXPECT_EQ(handle, nullptr);
  const std::string error = TdEpairModelLoaderLastError();
  EXPECT_NE(error.find("FAILED"), std::string::npos);
  EXPECT_NE(error.find(kMissingGraphSource), std::string::npos);
}

TEST_F(EpairModelLoaderCAbiTest, GetGraphReturnsIndependentCopy) {
  TdEpairModelLoaderHandle *handle = nullptr;
  ASSERT_EQ(TdEpairModelLoaderCreate(kAnnotated.c_str(), &handle), SUCCESS);
  ASSERT_NE(handle, nullptr);

  ge::Graph graph;
  EXPECT_EQ(TdEpairModelLoaderGetGraph(handle, &graph), SUCCESS);
  EXPECT_FALSE(graph.GetDirectNode().empty());

  // 拷贝为独立副本：重复取图互不影响
  ge::Graph second;
  EXPECT_EQ(TdEpairModelLoaderGetGraph(handle, &second), SUCCESS);

  EXPECT_EQ(TdEpairModelLoaderDestroy(handle), SUCCESS);
}

TEST_F(EpairModelLoaderCAbiTest, GetGraphRejectsNullHandle) {
  ge::Graph graph;
  EXPECT_EQ(TdEpairModelLoaderGetGraph(nullptr, &graph), INTERNAL_ERROR);
  EXPECT_NE(std::string(TdEpairModelLoaderLastError()).find("handle is null"), std::string::npos);
}

TEST_F(EpairModelLoaderCAbiTest, GetGraphRejectsNullGraphParam) {
  TdEpairModelLoaderHandle *handle = nullptr;
  ASSERT_EQ(TdEpairModelLoaderCreate(kAnnotated.c_str(), &handle), SUCCESS);
  EXPECT_EQ(TdEpairModelLoaderGetGraph(handle, nullptr), INVALID_PARAM);
  EXPECT_EQ(TdEpairModelLoaderDestroy(handle), SUCCESS);
}

TEST_F(EpairModelLoaderCAbiTest, DestroyAcceptsNull) {
  TdEpairModelLoaderHandle *handle = nullptr;
  ASSERT_EQ(TdEpairModelLoaderCreate(kAnnotated.c_str(), &handle), SUCCESS);
  ASSERT_NE(handle, nullptr);
  EXPECT_EQ(TdEpairModelLoaderDestroy(handle), SUCCESS);
  // NULL 安全；同一非空句柄只能销毁一次，重复销毁为未定义行为
  EXPECT_EQ(TdEpairModelLoaderDestroy(nullptr), SUCCESS);
}

// 畸形 shape.dim 由解析器以 INVALID_PARAM 拒绝（不再抛 std::invalid_argument 穿透到 C ABI），
// 加载器构造时映射为 FAILED，调用方通过状态码与 last error 感知，而不是依赖异常边界兜底。
TEST_F(EpairModelLoaderCAbiTest, CreateRejectsMalformedShapeDimWithStatus) {
  TdEpairModelLoaderHandle *handle = nullptr;
  EXPECT_EQ(TdEpairModelLoaderCreate(kMalformedShapeDim.c_str(), &handle), FAILED);
  EXPECT_EQ(handle, nullptr);
  const std::string error = TdEpairModelLoaderLastError();
  EXPECT_NE(error.find("FAILED"), std::string::npos);
  EXPECT_NE(error.find(kMalformedShapeDim), std::string::npos);
}

// 权重记录损坏（归档可打开、记录存在，但读取时 PyTorchStreamReader 抛异常）：
// EpairArchive::ReadRecord 收敛异常后由字节数校验报错，进程不得 terminate。
TEST_F(EpairModelLoaderCAbiTest, CreateRejectsCorruptedWeightRecordWithoutTerminating) {
  TdEpairModelLoaderHandle *handle = nullptr;
  EXPECT_EQ(TdEpairModelLoaderCreate(kCorruptedWeightRecord.c_str(), &handle), FAILED);
  EXPECT_EQ(handle, nullptr);
  const std::string error = TdEpairModelLoaderLastError();
  EXPECT_NE(error.find(kCorruptedWeightRecord), std::string::npos);
}

TEST_F(EpairModelLoaderCAbiTest, CreateGetGraphDestroyFullSequence) {
  TdEpairModelLoaderHandle *handle = nullptr;
  ASSERT_EQ(TdEpairModelLoaderCreate(kAnnotated.c_str(), &handle), SUCCESS);
  ASSERT_NE(handle, nullptr);
  ge::Graph graph;
  ASSERT_EQ(TdEpairModelLoaderGetGraph(handle, &graph), SUCCESS);
  EXPECT_EQ(graph.GetDirectNode().size(), 6u);
  EXPECT_EQ(TdEpairModelLoaderDestroy(handle), SUCCESS);
}

// ===========================================================================
// manifest 内容一致性（cann_version/cpu_nodes 字段自 v2 起写入，仅作诊断信息）
// ===========================================================================

namespace {
const std::string kHostCpuFixture = std::string(FIXTURES_DIR) + "/annotated_host_cpu.epair";
}  // namespace

TEST_F(EpairModelLoaderTest, ManifestFixtureConsistent) {
  // annotated_host_cpu 的 manifest 记录导出环境信息（cann_version/cpu_nodes），
  // 归档内容自洽即可加载，版本号不参与加载期门禁。
  td::EpairArchive archive(kHostCpuFixture.c_str());
  ASSERT_TRUE(archive.HasRecord(td::epair_spec::kAnnotatedManifestJson));
  const RecordData manifest_record = archive.ReadRecord(td::epair_spec::kAnnotatedManifestJson);
  const auto manifest = nlohmann::json::parse(manifest_record.AsString());
  ASSERT_EQ(manifest["cann_version"].get<std::string>(), "9.2.0");
  ASSERT_EQ(manifest["cpu_nodes"].get<int>(), 1);
}
}  // namespace td
