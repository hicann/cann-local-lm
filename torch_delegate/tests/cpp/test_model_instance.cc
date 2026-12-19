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
#include <graph/attr_value.h>

#include <cstdlib>
#include <filesystem>
#include <future>
#include <optional>
#include <string>
#include <vector>

#include "cann_stub/cann_stub_control.h"
#include "common/scope_guard.h"
#include "ge_stub/ge_stub_control.h"
#include "torch_delegate/epair_model_loader.h"

#ifndef FIXTURES_DIR
#define FIXTURES_DIR "build/tests/cpp/fixtures"
#endif

namespace td {
namespace {
constexpr const char *kModel = FIXTURES_DIR "/annotated_mm_add.epair";
constexpr const char *kSymModel = FIXTURES_DIR "/annotated_sym_int_input.epair";
constexpr const char *kDynamicModel = FIXTURES_DIR "/annotated_dynamic_io.epair";

auto OverrideEnv(const char *name, const char *value) {
  const char *original = std::getenv(name);
  const auto saved = original == nullptr ? std::nullopt : std::optional<std::string>(original);
  setenv(name, value, 1);
  return ScopeGuard([name, saved]() {
    if (saved.has_value()) {
      setenv(name, saved->c_str(), 1);
    } else {
      unsetenv(name);
    }
  });
}

aclrtContext CurrentContext() {
  aclrtContext context = nullptr;
  EXPECT_EQ(aclrtGetCurrentContext(&context), ACL_SUCCESS);
  return context;
}

class ModelInstanceTest : public ::testing::Test {
 protected:
  void SetUp() override {
    cann_stub::Reset();
    api_.Reset();
    ASSERT_EQ(aclrtSetCurrentContext(&context_), ACL_SUCCESS);
  }

  void TearDown() override {
    EXPECT_EQ(api_.RegisteredGraphCount(), 0U);
    EXPECT_EQ(cann_stub::LiveStreamCount(), 0U);
    EXPECT_EQ(cann_stub::LiveAllocCount(), 0U);
    api_.Reset();
  }

  int context_ = 0;
  stub::GeApiStub &api_ = stub::GeApiStub::Instance();
};

TEST_F(ModelInstanceTest, GlobalOptionsArePassedUnchanged) {
  const Options options{{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}, {"custom", ""}};
  api_.SetInitializeStatus(ge::FAILED);
  EXPECT_EQ(Initialize(options), FAILED);
  api_.SetInitializeStatus(ge::SUCCESS);
  ASSERT_EQ(Initialize(options), SUCCESS);
  EXPECT_EQ(api_.GetCalls().initialize, options);
  {
    EpairModelLoader loader(kModel);
    ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
  }
  EXPECT_EQ(api_.GetCalls().finalize_count, 0U);
  api_.SetFinalizeStatus(ge::FAILED);
  EXPECT_EQ(Finalize(), FAILED);
  api_.SetFinalizeStatus(ge::SUCCESS);
  EXPECT_EQ(Finalize(), SUCCESS);
  EXPECT_TRUE(cann_stub::GetSyncCalls().device_contexts.empty());
}

TEST_F(ModelInstanceTest, FailedConstructionAndWrongOrdering) {
  ModelInstancePtr instance;
  CompiledOutputInfo info;
  EpairModelLoader invalid(nullptr);
  EXPECT_EQ(invalid.Compile({}, {}), INVALID_PARAM);
  EXPECT_EQ(invalid.GetCompiledOutputInfo(info), INVALID_PARAM);
  EXPECT_EQ(invalid.CreateInstance({}, nullptr, instance), INVALID_PARAM);
  EpairModelLoader loader(kModel);
  EXPECT_EQ(loader.CreateInstance({}, nullptr, instance), FAILED);
  EXPECT_EQ(loader.GetCompiledOutputInfo(info), FAILED);
  EXPECT_EQ(instance, nullptr);
  ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
  EXPECT_EQ(loader.Compile({}, {}), FAILED);
  EXPECT_EQ(loader.CompileAndLoad({}, nullptr), FAILED);
  ASSERT_EQ(loader.CreateInstance({}, nullptr, instance), SUCCESS);
  Tensors outputs;
  EXPECT_EQ(loader.RunModel({}, outputs), FAILED);
  EXPECT_EQ(loader.RunModelWithStreamAsync(nullptr, {}, outputs), FAILED);
  EXPECT_EQ(instance->RunModel({}, outputs), SUCCESS);
}

TEST_F(ModelInstanceTest, SessionAllocationFailureIsInternalAndCanBeRetried) {
  EpairModelLoader loader(kModel);
  api_.SetSessionAllocationFailure(true);
  EXPECT_EQ(loader.Compile({}, {}), INTERNAL_ERROR);
  EXPECT_EQ(loader.CompileAndLoad({}, nullptr), INTERNAL_ERROR);
  EXPECT_TRUE(api_.GetCalls().added.empty());
  api_.SetSessionAllocationFailure(false);
  EXPECT_EQ(loader.Compile({}, {}), SUCCESS);
}

TEST_F(ModelInstanceTest, SingleInstanceKeepsExistingOptionsAndRetry) {
  EpairModelLoader loader(kModel);
  ModelInstancePtr instance;
  const Options options{{"custom", "legacy"}};
  api_.SetLoadGraphStatus(ge::FAILED);
  EXPECT_EQ(loader.CompileAndLoad(options, nullptr), FAILED);
  api_.SetLoadGraphStatus(ge::SUCCESS);
  ASSERT_EQ(loader.CompileAndLoad(options, nullptr), SUCCESS);
  ASSERT_EQ(loader.CompileAndLoad(options, nullptr), SUCCESS);
  EXPECT_EQ(loader.CreateInstance({}, nullptr, instance), FAILED);
  EXPECT_EQ(loader.Compile({}, {}), FAILED);
  const auto calls = api_.GetCalls();
  EXPECT_EQ(calls.sessions, std::vector<Options>{options});
  EXPECT_EQ(calls.graphs, std::vector<Options>{options});
  EXPECT_EQ(calls.loads, (std::vector<Options>{options, options}));
  EXPECT_EQ(calls.summaries, calls.compiled);
  ASSERT_EQ(calls.loaded.size(), 2U);
  EXPECT_EQ(calls.loaded.front(), calls.loaded.back());
}

TEST_F(ModelInstanceTest, CompileWithoutCreateReleasesOnlyThePreparedGraph) {
  {
    EpairModelLoader loader(kModel);
    const Options session{{"ge.session_device_id", "1"}};
    ASSERT_EQ(loader.Compile(session, {}), SUCCESS);
    EXPECT_EQ(session.count("ge.constLifecycle"), 0U);
    EXPECT_EQ(api_.RegisteredGraphCount(), 1U);
    const auto calls = api_.GetCalls();
    const Options expected{{"ge.session_device_id", "1"}, {"ge.constLifecycle", "session"}};
    EXPECT_EQ(calls.sessions, std::vector<Options>{expected});
    EXPECT_EQ(calls.graphs, std::vector<Options>{Options{}});
    ASSERT_EQ(calls.added.size(), 1U);
    EXPECT_EQ(calls.compiled, calls.added);
    EXPECT_EQ(calls.summaries, calls.added);
    EXPECT_TRUE(calls.loaded.empty());
    EXPECT_TRUE(calls.removed.empty());
  }
  const auto calls = api_.GetCalls();
  EXPECT_EQ(calls.removed, calls.added);
}

TEST_F(ModelInstanceTest, RegistersIndependentGraphsThroughAddGraph) {
  EpairModelLoader loader(kModel);
  ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
  ModelInstancePtr a, b;
  ASSERT_EQ(loader.CreateInstance({}, nullptr, a), SUCCESS);
  ASSERT_EQ(loader.CreateInstance({}, nullptr, b), SUCCESS);
  auto calls = api_.GetCalls();
  ASSERT_EQ(calls.registered_graphs.size(), 2U);

  // 模拟 GE 在已注册图上设置属性，检查已有实例和后续实例均不受影响。
  const ge::AscendString marker("td_instance_test_marker");
  ge::AttrValue value;
  ASSERT_EQ(value.SetAttrValue(int64_t{1}), ge::GRAPH_SUCCESS);
  ASSERT_EQ(calls.registered_graphs[0].SetAttr(marker, value), ge::GRAPH_SUCCESS);
  ge::AttrValue result;
  EXPECT_EQ(calls.registered_graphs[0].GetAttr(marker, result), ge::GRAPH_SUCCESS);
  EXPECT_NE(calls.registered_graphs[1].GetAttr(marker, result), ge::GRAPH_SUCCESS);

  ModelInstancePtr c;
  ASSERT_EQ(loader.CreateInstance({}, nullptr, c), SUCCESS);
  calls = api_.GetCalls();
  ASSERT_EQ(calls.registered_graphs.size(), 3U);
  EXPECT_NE(calls.registered_graphs[2].GetAttr(marker, result), ge::GRAPH_SUCCESS);
  EXPECT_EQ(calls.added, (std::vector<uint32_t>{0, 1, 2}));
}

TEST_F(ModelInstanceTest, GraphRebuildsReuseFallbackOpsPreparedAtConstruction) {
  // 测试进程已注册 aten__relu 的 IR。构造后打开 codegen，空的编译路径
  // 会使任何重复触发在调用 g++ 之前失败。
  constexpr const char *model = FIXTURES_DIR "/annotated_host_cpu_shape_variants.epair";
  constexpr const char *enable = "TORCH_DELEGATE_ENABLE_FALLBACK_CODEGEN";
  const auto restore_codegen = OverrideEnv(enable, "0");
  const auto restore_torch = OverrideEnv("TORCH_PKG_DIR", "");
  EpairModelLoader loader(model), legacy(model);
  ASSERT_EQ(loader.GetInitStatus(), SUCCESS);
  ASSERT_EQ(legacy.GetInitStatus(), SUCCESS);
  ASSERT_EQ(setenv(enable, "1", 1), 0);

  api_.SetCompileGraphStatus(ge::FAILED);
  ASSERT_EQ(loader.Compile({}, {}), FAILED);
  ASSERT_EQ(legacy.CompileAndLoad({}, nullptr), FAILED);
  api_.SetCompileGraphStatus(ge::SUCCESS);
  ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
  ge::Graph copy;
  ASSERT_EQ(loader.GetGEGraph(&copy), SUCCESS);
  ModelInstancePtr a, b, c;
  ASSERT_EQ(loader.CreateInstance({}, nullptr, a), SUCCESS);
  ASSERT_EQ(loader.CreateInstance({}, nullptr, b), SUCCESS);
  ASSERT_EQ(a->Release(), SUCCESS);
  ASSERT_EQ(loader.CreateInstance({}, nullptr, c), SUCCESS);
  EXPECT_EQ(api_.GetCalls().loaded, (std::vector<uint32_t>{0, 1, 2}));
  ASSERT_EQ(legacy.CompileAndLoad({}, nullptr), SUCCESS);

  // 另一个 Loader 首次构图时仍须独立准备 Fallback。
  EpairModelLoader other(model);
  EXPECT_EQ(other.GetInitStatus(), FAILED);
}

TEST_F(ModelInstanceTest, GraphIdsStartAtZeroPerSessionAndDoNotRecycleWithinOneSession) {
  EpairModelLoader a(kModel), b(kModel), legacy(kModel);
  ModelInstancePtr first, second, other;
  ASSERT_EQ(a.Compile({}, {}), SUCCESS);
  ASSERT_EQ(a.CreateInstance({}, nullptr, first), SUCCESS);
  ASSERT_EQ(a.CreateInstance({}, nullptr, second), SUCCESS);
  ASSERT_EQ(b.Compile({}, {}), SUCCESS);
  ASSERT_EQ(b.CreateInstance({}, nullptr, other), SUCCESS);
  ASSERT_EQ(legacy.CompileAndLoad({}, nullptr), SUCCESS);
  ASSERT_EQ(first->Release(), SUCCESS);
  ASSERT_EQ(a.CreateInstance({}, nullptr, first), SUCCESS);
  EXPECT_EQ(api_.GetCalls().added, (std::vector<uint32_t>{0, 1, 0, 0, 2}));
  Tensors outputs;
  EXPECT_EQ(other->RunModel({}, outputs), SUCCESS);
  EXPECT_EQ(legacy.RunModel({}, outputs), SUCCESS);
}

TEST_F(ModelInstanceTest, GetGEGraphExcludesSessionChangesInBothModes) {
  for (const bool legacy : {false, true}) {
    EpairModelLoader loader(kModel);
    ASSERT_EQ(legacy ? loader.CompileAndLoad({}, nullptr) : loader.Compile({}, {}), SUCCESS);
    auto calls = api_.GetCalls();
    ASSERT_FALSE(calls.registered_graphs.empty());
    const ge::AscendString marker("td_injected_by_session");
    ge::AttrValue value;
    ASSERT_EQ(value.SetAttrValue(int64_t{1}), ge::GRAPH_SUCCESS);
    ASSERT_EQ(calls.registered_graphs.back().SetAttr(marker, value), ge::GRAPH_SUCCESS);
    ge::Graph first, next;
    ASSERT_EQ(loader.GetGEGraph(&first), SUCCESS);
    EXPECT_EQ(first.GetDirectNode().size(), calls.registered_graphs.back().GetDirectNode().size());
    EXPECT_NE(first.GetAttr(marker, value), ge::GRAPH_SUCCESS);
    ASSERT_EQ(first.SetAttr(marker, value), ge::GRAPH_SUCCESS);
    ASSERT_EQ(loader.GetGEGraph(&next), SUCCESS);
    EXPECT_NE(next.GetAttr(marker, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(api_.GetCalls().added.size(), calls.added.size());
  }
}

TEST_F(ModelInstanceTest, LegacyCompileFailureDoesNotReuseModifiedGraph) {
  EpairModelLoader loader(kModel);
  api_.SetCompileGraphStatus(ge::FAILED);
  ASSERT_EQ(loader.CompileAndLoad({}, nullptr), FAILED);
  auto calls = api_.GetCalls();
  ASSERT_EQ(calls.registered_graphs.size(), 1U);
  const ge::AscendString marker("td_legacy_marker");
  ge::AttrValue value;
  ASSERT_EQ(value.SetAttrValue(int64_t{1}), ge::GRAPH_SUCCESS);
  ASSERT_EQ(calls.registered_graphs[0].SetAttr(marker, value), ge::GRAPH_SUCCESS);
  api_.SetCompileGraphStatus(ge::SUCCESS);
  ASSERT_EQ(loader.CompileAndLoad({}, nullptr), SUCCESS);
  calls = api_.GetCalls();
  ASSERT_EQ(calls.registered_graphs.size(), 2U);
  EXPECT_NE(calls.registered_graphs[1].GetAttr(marker, value), ge::GRAPH_SUCCESS);
  EXPECT_EQ(calls.added, (std::vector<uint32_t>{0, 0}));
}

TEST_F(ModelInstanceTest, ReplacingModelPathDoesNotChangeExistingLoader) {
  namespace fs = std::filesystem;
  std::string path = (fs::temp_directory_path() / "td-model-XXXXXX").string();
  ASSERT_NE(mkdtemp(path.data()), nullptr);
  TD_MAKE_GUARD(cleanup, [&]() {
    std::error_code ignored;
    fs::remove_all(path, ignored);
  });
  const auto model = fs::path(path) / "model.epair";
  fs::copy_file(kModel, model);
  EpairModelLoader loader(model.c_str());
  ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
  ModelInstancePtr a, b;
  ASSERT_EQ(loader.CreateInstance({}, nullptr, a), SUCCESS);
  fs::copy_file(kSymModel, fs::path(path) / "next.epair");
  fs::rename(fs::path(path) / "next.epair", model);
  ASSERT_EQ(loader.CreateInstance({}, nullptr, b), SUCCESS);
  Tensors outputs;
  EXPECT_EQ(b->RunModel({}, outputs), SUCCESS);
  EpairModelLoader next(model.c_str());
  ASSERT_EQ(next.Compile({}, {}), SUCCESS);
  ModelInstancePtr c;
  ASSERT_EQ(next.CreateInstance({}, nullptr, c), SUCCESS);
  EXPECT_EQ(c->RunModel({}, outputs), INVALID_PARAM);
}

TEST_F(ModelInstanceTest, ExplicitOptionsReachOnlyTheirRequestedStage) {
  EpairModelLoader loader(kModel);
  const Options session{{"ge.session_device_id", "1"}, {"ge.constLifecycle", "graph"}, {"custom", "session"}};
  const Options graph{{"ge.graph_key", "v1"}, {"custom", "graph"}, {"ge.empty", ""}};
  Options supplied = graph;
  ASSERT_EQ(loader.Compile(session, supplied), SUCCESS);
  supplied.clear();  // 追加实例仍沿用首次编译的图配置。
  const Options first{{"ge.exec.hostInputIndexes", "0"}, {"custom", "load"}};
  const Options second{{"ge.exec.frozenInputIndexes", "0;1"}};
  ModelInstancePtr a, b;
  int stream = 0;
  ASSERT_EQ(loader.CreateInstance(first, &stream, a), SUCCESS);
  ASSERT_EQ(loader.CreateInstance(second, nullptr, b), SUCCESS);
  const auto calls = api_.GetCalls();
  EXPECT_EQ(calls.sessions, std::vector<Options>{session});
  EXPECT_EQ(calls.graphs, (std::vector<Options>{graph, graph}));
  EXPECT_EQ(calls.loads, (std::vector<Options>{first, second}));
  EXPECT_EQ(calls.load_streams, (std::vector<void *>{&stream, nullptr}));
  ASSERT_EQ(calls.added.size(), 2U);
  EXPECT_NE(calls.added.front(), calls.added.back());
  EXPECT_EQ(calls.added, calls.compiled);
  EXPECT_EQ(calls.compiled, calls.loaded);
  EXPECT_EQ(calls.summaries, std::vector<uint32_t>{calls.added.front()});
}

TEST_F(ModelInstanceTest, SharedCompileOptionsReachSessionAndEveryGraphButNotLoads) {
  EpairModelLoader loader(kModel);
  const Options original{
      {"ge.session_device_id", "1"}, {"ge.graph_key", "model"}, {"custom", "compile"}, {"ge.future", ""}};
  Options options = original;
  ASSERT_EQ(loader.Compile(options), SUCCESS);
  EXPECT_EQ(options, original);
  options.clear();
  const Options first{{"custom", "load"}};
  ModelInstancePtr a, b;
  ASSERT_EQ(loader.CreateInstance(first, nullptr, a), SUCCESS);
  ASSERT_EQ(loader.CreateInstance({}, nullptr, b), SUCCESS);
  Options session = original;
  session.emplace("ge.constLifecycle", "session");
  const auto calls = api_.GetCalls();
  EXPECT_EQ(calls.sessions, std::vector<Options>{session});
  EXPECT_EQ(calls.graphs, (std::vector<Options>{original, original}));
  EXPECT_EQ(calls.loads, (std::vector<Options>{first, {}}));
}

TEST_F(ModelInstanceTest, SharedCompileOptionsPreserveExplicitConstantLifecycle) {
  for (const auto *value : {"graph", "session", ""}) {
    EpairModelLoader loader(kModel);
    const Options options{{"ge.constLifecycle", value}};
    ASSERT_EQ(loader.Compile(options), SUCCESS);
    EXPECT_EQ(loader.Compile({}, {}), FAILED);
    const auto calls = api_.GetCalls();
    ASSERT_FALSE(calls.sessions.empty());
    ASSERT_FALSE(calls.graphs.empty());
    EXPECT_EQ(calls.sessions.back(), options);
    EXPECT_EQ(calls.graphs.back(), options);
  }
}

TEST_F(ModelInstanceTest, EmptyCompileOptionsCanRetryAcrossOverloads) {
  EpairModelLoader loader(kModel);
  api_.SetCompileGraphStatus(ge::FAILED);
  EXPECT_EQ(loader.Compile({}, {}), FAILED);
  api_.SetCompileGraphStatus(ge::SUCCESS);
  ASSERT_EQ(loader.Compile({}), SUCCESS);
  EXPECT_EQ(loader.Compile({}), FAILED);
  const Options session{{"ge.constLifecycle", "session"}};
  const auto calls = api_.GetCalls();
  EXPECT_EQ(calls.sessions, (std::vector<Options>{session, session}));
  EXPECT_EQ(calls.graphs, (std::vector<Options>{Options{}, Options{}}));
}

TEST_F(ModelInstanceTest, EmptyOptionsDefaultOnlyTheSessionConstantLifecycle) {
  ASSERT_EQ(Initialize({}), SUCCESS);
  {
    EpairModelLoader loader(kModel);
    ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
    ModelInstancePtr instance;
    ASSERT_EQ(loader.CreateInstance({}, nullptr, instance), SUCCESS);
    const auto calls = api_.GetCalls();
    EXPECT_TRUE(calls.initialize.empty());
    const Options expected{{"ge.constLifecycle", "session"}};
    EXPECT_EQ(calls.sessions, std::vector<Options>{expected});
    EXPECT_EQ(calls.graphs, std::vector<Options>{Options{}});
    EXPECT_EQ(calls.loads, std::vector<Options>{Options{}});
  }
  EXPECT_EQ(Finalize(), SUCCESS);
}

TEST_F(ModelInstanceTest, ModelInfoOnlyIncludesRuntimeInputsAndOutlivesLoader) {
  ModelInfoPtr before;
  ModelInfoPtr after;
  const char *input_name = nullptr;
  const char *output_name = nullptr;
  CompiledOutputInfo compiled;
  gert::Shape shape;
  {
    EpairModelLoader loader(kModel);
    ASSERT_EQ(loader.GetModelInfo(before), SUCCESS);
    ASSERT_NE(before, nullptr);
    EXPECT_EQ(before->GetNumInputs(), 1U);  // Weight and bias are not user inputs.
    EXPECT_EQ(before->GetNumOutputs(), 1U);
    EXPECT_EQ(before->GetInputName(0, &input_name), SUCCESS);
    EXPECT_EQ(before->GetOutputName(0, &output_name), SUCCESS);
    DataType dtype = ge::DT_UNDEFINED;
    EXPECT_EQ(before->GetInputDataType(0, dtype), SUCCESS);
    EXPECT_EQ(dtype, ge::DT_FLOAT);
    dtype = ge::DT_UNDEFINED;
    EXPECT_EQ(before->GetOutputDataType(0, dtype), SUCCESS);
    EXPECT_EQ(dtype, ge::DT_FLOAT);
    ASSERT_EQ(before->GetInputShape(0, shape), SUCCESS);
    EXPECT_EQ(shape, (gert::Shape{3, 3}));
    ASSERT_EQ(before->GetInputMaxShape(0, shape), SUCCESS);
    EXPECT_EQ(shape, (gert::Shape{3, 3}));
    EXPECT_TRUE(api_.GetCalls().sessions.empty());
    api_.SetSummary(true, {{2, 3}});
    ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
    ModelInstancePtr instance;
    ASSERT_EQ(loader.CreateInstance({}, nullptr, instance), SUCCESS);
    ASSERT_EQ(instance->Release(), SUCCESS);
    ASSERT_EQ(loader.GetModelInfo(after), SUCCESS);
    ASSERT_EQ(loader.GetCompiledOutputInfo(compiled), SUCCESS);
  }
  EXPECT_STREQ(input_name, "x");
  EXPECT_STREQ(output_name, "add");
  EXPECT_EQ(before, after);
  ASSERT_EQ(after->GetOutputShape(0, shape), SUCCESS);
  EXPECT_EQ(shape, (gert::Shape{3, 3}));
  ASSERT_TRUE(compiled.is_static_graph);
  ASSERT_EQ(compiled.output_shapes.size(), 1U);
  EXPECT_EQ(compiled.output_shapes.front(), (gert::Shape{2, 3}));
  EXPECT_EQ(api_.GetCalls().summaries.size(), 1U);
}

TEST_F(ModelInstanceTest, LegacySummaryIsCapturedBeforeLoadAndPublishedOnlyOnSuccess) {
  EpairModelLoader loader(kModel);
  ModelInfoPtr before;
  ModelInfoPtr after;
  api_.SetSummary(true, {{3, 3}});
  api_.SetLoadGraphStatus(ge::FAILED);
  ASSERT_EQ(loader.CompileAndLoad({}, nullptr), FAILED);
  ASSERT_EQ(loader.GetModelInfo(before), SUCCESS);
  CompiledOutputInfo legacy;
  EXPECT_EQ(loader.GetCompiledOutputInfo(legacy), FAILED);
  EXPECT_EQ(api_.GetCalls().summaries.size(), 1U);
  api_.SetLoadGraphStatus(ge::SUCCESS);
  ASSERT_EQ(loader.CompileAndLoad({}, nullptr), SUCCESS);
  EXPECT_EQ(api_.GetCalls().summaries.size(), 1U);
  ASSERT_EQ(loader.GetModelInfo(after), SUCCESS);
  EXPECT_EQ(before, after);
  ASSERT_EQ(loader.CompileAndLoad({}, nullptr), SUCCESS);
  ASSERT_EQ(loader.GetCompiledOutputInfo(legacy), SUCCESS);
  ASSERT_EQ(legacy.output_shapes.size(), 1U);
  EXPECT_EQ(legacy.output_shapes.front(), (gert::Shape{3, 3}));
  EXPECT_EQ(api_.GetCalls().summaries.size(), 1U);
}

TEST_F(ModelInstanceTest, AscendStringNamesOutliveTheLoaderAndSnapshot) {
  ge::AscendString input("old input"), output("old output");
  {
    EpairModelLoader loader(kModel);
    ModelInfoPtr info;
    ASSERT_EQ(loader.GetModelInfo(info), SUCCESS);
    ASSERT_EQ(info->GetInputName(0, input), SUCCESS);
    ASSERT_EQ(info->GetOutputName(0, output), SUCCESS);
    const char *borrowed = nullptr;
    ASSERT_EQ(info->GetInputName(0, &borrowed), SUCCESS);
    EXPECT_STREQ(borrowed, input.GetString());
    ASSERT_EQ(info->GetOutputName(0, &borrowed), SUCCESS);
    EXPECT_STREQ(borrowed, output.GetString());
  }
  EXPECT_STREQ(input.GetString(), "x");
  EXPECT_STREQ(output.GetString(), "add");
}

TEST_F(ModelInstanceTest, ModelInfoPreservesOutputsOnErrors) {
  EpairModelLoader loader(kModel);
  ModelInfoPtr info;
  ASSERT_EQ(loader.GetModelInfo(info), SUCCESS);
  auto original = info;
  EpairModelLoader invalid(nullptr);
  EXPECT_EQ(invalid.GetModelInfo(info), INVALID_PARAM);
  ASSERT_EQ(original, info);
  const char *name = "old";
  EXPECT_EQ(info->GetOutputName(1, &name), INVALID_PARAM);
  EXPECT_STREQ(name, "old");
  EXPECT_EQ(info->GetInputName(0, nullptr), INVALID_PARAM);
  ge::AscendString owned("unchanged");
  EXPECT_EQ(info->GetInputName(1, owned), INVALID_PARAM);
  EXPECT_STREQ(owned.GetString(), "unchanged");
  EXPECT_EQ(info->GetOutputName(1, owned), INVALID_PARAM);
  EXPECT_STREQ(owned.GetString(), "unchanged");
  DataType dtype = ge::DT_INT32;
  EXPECT_EQ(info->GetInputDataType(1, dtype), INVALID_PARAM);
  EXPECT_EQ(dtype, ge::DT_INT32);
  gert::Shape shape{9};
  EXPECT_EQ(info->GetInputMaxShape(1, shape), INVALID_PARAM);
  EXPECT_EQ(info->GetOutputShape(1, shape), INVALID_PARAM);
  EXPECT_EQ(shape, gert::Shape{9});
}

TEST_F(ModelInstanceTest, ModelInfoDistinguishesDeclaredDynamicDimHintAndUpperBound) {
  EpairModelLoader loader(kDynamicModel);
  ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
  ModelInfoPtr info;
  ASSERT_EQ(loader.GetModelInfo(info), SUCCESS);
  gert::Shape shape;
  ASSERT_EQ(info->GetInputShape(0, shape), SUCCESS);
  EXPECT_EQ(shape, (gert::Shape{-1, 3}));
  ASSERT_EQ(info->GetInputMaxShape(0, shape), SUCCESS);
  EXPECT_EQ(shape, (gert::Shape{8, 3}));
  CompiledOutputInfo summary;
  ASSERT_EQ(loader.GetCompiledOutputInfo(summary), SUCCESS);
  EXPECT_FALSE(summary.is_static_graph);
  EXPECT_TRUE(summary.output_shapes.empty());
  ASSERT_EQ(info->GetOutputShape(0, shape), SUCCESS);
  EXPECT_EQ(shape, (gert::Shape{-1, 3}));
}

TEST_F(ModelInstanceTest, MissingOrCompoundDimBoundsDoNotUseHintsOrFirstSymbol) {
  const char *models[] = {FIXTURES_DIR "/annotated_missing_bound.epair", FIXTURES_DIR "/annotated_compound_dim.epair"};
  for (const auto *model : models) {
    EpairModelLoader loader(model);
    ModelInfoPtr info;
    ASSERT_EQ(loader.GetModelInfo(info), SUCCESS);
    gert::Shape shape;
    ASSERT_EQ(info->GetInputShape(0, shape), SUCCESS);
    EXPECT_EQ(info->GetInputMaxShape(0, shape), FAILED);
    EXPECT_EQ(shape, (gert::Shape{-1, 3}));
  }
}

TEST_F(ModelInstanceTest, ModelInfoIncludesHostScalarInExecutionOrder) {
  EpairModelLoader loader(kSymModel);
  ModelInfoPtr info;
  ASSERT_EQ(loader.GetModelInfo(info), SUCCESS);
  ASSERT_EQ(info->GetNumInputs(), 2U);
  const char *name = nullptr;
  EXPECT_EQ(info->GetInputName(1, &name), SUCCESS);
  EXPECT_STREQ(name, "batch_size");
  DataType dtype = ge::DT_UNDEFINED;
  EXPECT_EQ(info->GetInputDataType(1, dtype), SUCCESS);
  EXPECT_EQ(dtype, ge::DT_INT64);
  gert::Shape shape{9};
  ASSERT_EQ(info->GetInputShape(1, shape), SUCCESS);
  EXPECT_EQ(shape.GetDimNum(), 0U);
  ASSERT_EQ(info->GetInputMaxShape(1, shape), SUCCESS);
  EXPECT_EQ(shape.GetDimNum(), 0U);
}

TEST_F(ModelInstanceTest, MissingOutputDeclarationDoesNotBecomeAScalar) {
  EpairModelLoader loader(FIXTURES_DIR "/annotated_missing_output_meta.epair");
  ModelInfoPtr info;
  ASSERT_EQ(loader.GetModelInfo(info), SUCCESS);
  ASSERT_EQ(info->GetNumOutputs(), 1U);
  const char *name = nullptr;
  ASSERT_EQ(info->GetOutputName(0, &name), SUCCESS);
  EXPECT_STREQ(name, "add");
  DataType dtype = ge::DT_INT32;
  gert::Shape shape{9};
  EXPECT_EQ(info->GetOutputDataType(0, dtype), FAILED);
  EXPECT_EQ(info->GetOutputShape(0, shape), FAILED);
  EXPECT_EQ(dtype, ge::DT_INT32);
  EXPECT_EQ(shape, gert::Shape{9});
}

TEST_F(ModelInstanceTest, SymbolicOutputTypesMatchScalarInputs) {
  EpairModelLoader loader(FIXTURES_DIR "/annotated_sym_outputs.epair");
  ModelInfoPtr info;
  ASSERT_EQ(loader.GetModelInfo(info), SUCCESS);
  const std::vector<DataType> expected{ge::DT_INT64, ge::DT_FLOAT, ge::DT_BOOL};
  ASSERT_EQ(info->GetNumOutputs(), expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    DataType dtype = ge::DT_UNDEFINED;
    gert::Shape shape{9};
    ASSERT_EQ(info->GetOutputDataType(i, dtype), SUCCESS);
    EXPECT_EQ(dtype, expected[i]);
    ASSERT_EQ(info->GetOutputShape(i, shape), SUCCESS);
    EXPECT_EQ(shape.GetDimNum(), 0U);
  }
}

TEST_F(ModelInstanceTest, InconsistentStaticOutputCountPreservesCallerAndDoesNotBlockRun) {
  api_.SetSummary(true, {{2}, {3}});
  for (const bool legacy : {false, true}) {
    EpairModelLoader loader(kModel);
    ASSERT_EQ(legacy ? loader.CompileAndLoad({}, nullptr) : loader.Compile({}, {}), SUCCESS);
    CompiledOutputInfo info{false, {{9}}};
    EXPECT_EQ(loader.GetCompiledOutputInfo(info), FAILED);
    EXPECT_FALSE(info.is_static_graph);
    ASSERT_EQ(info.output_shapes.size(), 1U);
    EXPECT_EQ(info.output_shapes[0], gert::Shape{9});
    Tensors outputs;
    if (legacy) {
      EXPECT_EQ(loader.RunModel({}, outputs), SUCCESS);
    } else {
      ModelInstancePtr instance;
      ASSERT_EQ(loader.CreateInstance({}, nullptr, instance), SUCCESS);
      EXPECT_EQ(instance->RunModel({}, outputs), SUCCESS);
    }
  }
}

TEST_F(ModelInstanceTest, SnapshotSurvivesReleaseAndIsIndependentOfCaller) {
  api_.SetSummary(true, {{}, {1, 0, 7}});
  EpairModelLoader loader(FIXTURES_DIR "/annotated_duplicate_outputs.epair");
  ModelInfoPtr signature;
  ASSERT_EQ(loader.GetModelInfo(signature), SUCCESS);
  ASSERT_EQ(signature->GetNumOutputs(), 2U);
  for (size_t i = 0; i < signature->GetNumOutputs(); ++i) {
    const char *name = nullptr;
    ASSERT_EQ(signature->GetOutputName(i, &name), SUCCESS);
    EXPECT_STREQ(name, "add");
  }
  ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
  CompiledOutputInfo info;
  ASSERT_EQ(loader.GetCompiledOutputInfo(info), SUCCESS);
  ASSERT_TRUE(info.is_static_graph);
  ASSERT_EQ(info.output_shapes.size(), 2U);
  EXPECT_EQ(info.output_shapes[0].GetDimNum(), 0U);
  EXPECT_EQ(info.output_shapes[1].GetDim(1), 0);
  info.output_shapes.clear();
  ModelInstancePtr a;
  ASSERT_EQ(loader.CreateInstance({}, nullptr, a), SUCCESS);
  a.reset();
  EXPECT_EQ(api_.RegisteredGraphCount(), 0U);
  ASSERT_EQ(loader.GetCompiledOutputInfo(info), SUCCESS);
  ASSERT_EQ(info.output_shapes.size(), 2U);
  EXPECT_EQ(info.output_shapes[1].GetDim(2), 7);
  ASSERT_EQ(loader.CreateInstance({}, nullptr, a), SUCCESS);
  EXPECT_EQ(api_.GetCalls().summaries.size(), 1U);
}

TEST_F(ModelInstanceTest, DynamicGraphHasNoCompiledOutputShapes) {
  EpairModelLoader loader(kModel);
  ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
  CompiledOutputInfo info{true, {{1, 1}}};
  ASSERT_EQ(loader.GetCompiledOutputInfo(info), SUCCESS);
  EXPECT_FALSE(info.is_static_graph);
  EXPECT_TRUE(info.output_shapes.empty());
}

TEST_F(ModelInstanceTest, SummaryFailureDoesNotBlockCompileLoadOrRun) {
  EpairModelLoader loader(kModel);
  api_.SetSummaryFailure(true);
  ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
  ModelInstancePtr instance;
  ASSERT_EQ(loader.CreateInstance({}, nullptr, instance), SUCCESS);
  Tensors outputs;
  EXPECT_EQ(instance->RunModel({}, outputs), SUCCESS);
  ModelInfoPtr info;
  ASSERT_EQ(loader.GetModelInfo(info), SUCCESS);
  EXPECT_EQ(info->GetNumInputs(), 1U);
  CompiledOutputInfo legacy{true, {{7}}};
  EXPECT_EQ(loader.GetCompiledOutputInfo(legacy), FAILED);
  ASSERT_EQ(legacy.output_shapes.size(), 1U);
  EXPECT_EQ(legacy.output_shapes[0], gert::Shape{7});
  EXPECT_TRUE(api_.GetCalls().removed.empty());
}

TEST_F(ModelInstanceTest, MissingOutputShapesOnlyFailSummaryQuery) {
  api_.SetSummary(true, {{1}});
  api_.SetOutputShapesStatus(ge::FAILED);
  EpairModelLoader loader(kModel);
  ASSERT_EQ(loader.CompileAndLoad({}, nullptr), SUCCESS);
  ModelInfoPtr info;
  ASSERT_EQ(loader.GetModelInfo(info), SUCCESS);
  CompiledOutputInfo summary{false, {{9}}};
  EXPECT_EQ(loader.GetCompiledOutputInfo(summary), FAILED);
  EXPECT_FALSE(summary.is_static_graph);
  ASSERT_EQ(summary.output_shapes.size(), 1U);
  EXPECT_EQ(summary.output_shapes[0], gert::Shape{9});
  EXPECT_EQ(info->GetNumOutputs(), 1U);
  Tensors outputs;
  EXPECT_EQ(loader.RunModel({}, outputs), SUCCESS);
}

TEST_F(ModelInstanceTest, InvalidStaticShapesOnlyFailShapeQuery) {
  api_.SetOutputShapesStatus(ge::SUCCESS);
  for (const auto &dims : {std::vector<int64_t>(gert::Shape::kMaxDimNum + 1, 1), std::vector<int64_t>{1, -1}}) {
    EpairModelLoader loader(kModel);
    api_.SetSummary(true, {dims});
    ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
    CompiledOutputInfo info;
    EXPECT_EQ(loader.GetCompiledOutputInfo(info), FAILED);
  }
  EpairModelLoader loader(kModel);
  api_.SetSummary(true, {std::vector<int64_t>(gert::Shape::kMaxDimNum, 1)});
  ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
  CompiledOutputInfo info;
  ASSERT_EQ(loader.GetCompiledOutputInfo(info), SUCCESS);
  ASSERT_EQ(info.output_shapes.size(), 1U);
  EXPECT_EQ(info.output_shapes.front().GetDimNum(), gert::Shape::kMaxDimNum);
}

TEST_F(ModelInstanceTest, FailedCompileRollsBackOnlyRegisteredGraphs) {
  EpairModelLoader loader(kModel);
  api_.SetAddGraphStatus(ge::FAILED);
  EXPECT_EQ(loader.Compile({}, {}), FAILED);
  EXPECT_TRUE(api_.GetCalls().removed.empty());
  api_.SetAddGraphStatus(ge::SUCCESS);
  api_.SetCompileGraphStatus(ge::FAILED);
  EXPECT_EQ(loader.Compile({}, {}), FAILED);
  EXPECT_EQ(api_.RegisteredGraphCount(), 0U);
  auto calls = api_.GetCalls();
  EXPECT_EQ(calls.compiled, calls.removed);
  api_.SetCompileGraphStatus(ge::SUCCESS);
  EXPECT_EQ(loader.Compile({}, {}), SUCCESS);
}

TEST_F(ModelInstanceTest, MissingLoadContextDoesNotConsumeGraphOrStartLegacySession) {
  int stream = 0;
  ModelInstancePtr instance;
  EpairModelLoader loader(kModel), legacy(kModel);
  ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
  cann_stub::SetNextError(5);
  EXPECT_EQ(loader.CreateInstance({}, &stream, instance), FAILED);
  EXPECT_EQ(instance, nullptr);
  EXPECT_TRUE(api_.GetCalls().loaded.empty());
  EXPECT_TRUE(api_.GetCalls().removed.empty());
  EXPECT_TRUE(cann_stub::GetSyncCalls().streams.empty());
  ASSERT_EQ(loader.CreateInstance({}, &stream, instance), SUCCESS);
  EXPECT_EQ(api_.GetCalls().loaded, std::vector<uint32_t>{0U});

  auto unbound = std::async(std::launch::async, [&] { return legacy.CompileAndLoad({}, &stream); });
  EXPECT_EQ(unbound.get(), FAILED);
  EXPECT_EQ(api_.GetCalls().sessions.size(), 1U);
  EXPECT_EQ(legacy.CompileAndLoad({}, nullptr), SUCCESS);
}

TEST_F(ModelInstanceTest, FirstLoadFailureUsesNewIdOnRetry) {
  int backend_context = 0;
  EpairModelLoader loader(kModel);
  ModelInstancePtr instance;
  ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
  api_.SetLoadGraphStatus(ge::FAILED);
  api_.SetLoadGraphHook([&] { EXPECT_EQ(aclrtSetCurrentContext(&backend_context), ACL_SUCCESS); });
  api_.SetRemoveGraphHook([&] { EXPECT_EQ(aclrtSetCurrentContext(&backend_context), ACL_SUCCESS); });
  int stream = 0;
  EXPECT_EQ(loader.CreateInstance({}, &stream, instance), FAILED);
  EXPECT_EQ(instance, nullptr);
  EXPECT_EQ(CurrentContext(), &context_);
  const auto sync = cann_stub::GetSyncCalls();
  EXPECT_EQ(sync.streams, std::vector<aclrtStream>{&stream});
  EXPECT_EQ(sync.stream_contexts, std::vector<aclrtContext>{&context_});
  EXPECT_EQ(api_.RegisteredGraphCount(), 0U);
  CompiledOutputInfo info;
  EXPECT_EQ(loader.GetCompiledOutputInfo(info), SUCCESS);
  api_.SetLoadGraphHook({});
  api_.SetRemoveGraphHook({});
  api_.SetLoadGraphStatus(ge::SUCCESS);
  ASSERT_EQ(loader.CreateInstance({}, nullptr, instance), SUCCESS);
  const auto calls = api_.GetCalls();
  ASSERT_EQ(calls.loaded.size(), 2U);
  EXPECT_NE(calls.loaded[0], calls.loaded[1]);
  EXPECT_EQ(calls.removed, std::vector<uint32_t>{calls.loaded[0]});
  EXPECT_EQ(calls.sessions.size(), 1U);
}

TEST_F(ModelInstanceTest, FailedContextSwitchDefersSyncUntilRetryOnAnotherThread) {
  int stream = 0, backend_context = 0, retry_context = 0;
  EpairModelLoader loader(kModel);
  ModelInstancePtr out;
  ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
  api_.SetLoadGraphStatus(ge::FAILED);
  api_.SetLoadGraphHook([&] {
    EXPECT_EQ(aclrtSetCurrentContext(&backend_context), ACL_SUCCESS);
    cann_stub::SetNextError(5);
  });
  EXPECT_EQ(loader.CreateInstance({}, &stream, out), FAILED);
  EXPECT_TRUE(cann_stub::GetSyncCalls().streams.empty());
  EXPECT_TRUE(api_.GetCalls().removed.empty());
  api_.SetLoadGraphHook({});
  api_.SetLoadGraphStatus(ge::SUCCESS);
  api_.SetRemoveGraphHook([&] { EXPECT_EQ(aclrtSetCurrentContext(&backend_context), ACL_SUCCESS); });
  auto retry = std::async(std::launch::async, [&] {
    EXPECT_EQ(aclrtSetCurrentContext(&retry_context), ACL_SUCCESS);
    EXPECT_EQ(loader.CreateInstance({}, nullptr, out), SUCCESS);
    return CurrentContext();
  });
  EXPECT_EQ(retry.get(), &retry_context);
  api_.SetRemoveGraphHook({});
  const auto sync = cann_stub::GetSyncCalls();
  EXPECT_EQ(sync.streams, std::vector<aclrtStream>{&stream});
  EXPECT_EQ(sync.stream_contexts, std::vector<aclrtContext>{&context_});
  EXPECT_EQ(api_.GetCalls().removed, std::vector<uint32_t>{0U});
  EXPECT_EQ(api_.GetCalls().loaded, (std::vector<uint32_t>{0U, 1U}));
}

TEST_F(ModelInstanceTest, RestoreFailureAfterRemovalDoesNotRetryTheCompletedStream) {
  int stream = 0, retry_context = 0;
  EpairModelLoader loader(kModel);
  ModelInstancePtr out;
  ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
  api_.SetLoadGraphStatus(ge::FAILED);
  cann_stub::SetNextSyncError(5);
  ASSERT_EQ(loader.CreateInstance({}, &stream, out), FAILED);
  api_.SetLoadGraphStatus(ge::SUCCESS);
  ASSERT_EQ(aclrtSetCurrentContext(&retry_context), ACL_SUCCESS);
  api_.SetRemoveGraphHook([] { cann_stub::SetNextError(6); });
  EXPECT_EQ(loader.CreateInstance({}, nullptr, out), FAILED);
  EXPECT_EQ(out, nullptr);
  api_.SetRemoveGraphHook({});
  ASSERT_EQ(aclrtSetCurrentContext(&retry_context), ACL_SUCCESS);
  ASSERT_EQ(loader.CreateInstance({}, nullptr, out), SUCCESS);
  EXPECT_EQ(cann_stub::GetSyncCalls().streams, (std::vector<aclrtStream>{&stream, &stream}));
  EXPECT_EQ(api_.GetCalls().removed, std::vector<uint32_t>{0U});
  EXPECT_EQ(api_.GetCalls().loaded, (std::vector<uint32_t>{0U, 1U}));
}

TEST_F(ModelInstanceTest, ImmediateRollbackDoesNotRetryFailedRemoval) {
  int stream = 0;
  EpairModelLoader loader(kModel);
  ModelInstancePtr instance;
  ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
  api_.SetLoadGraphStatus(ge::FAILED);
  api_.SetRemoveGraphStatus(ge::FAILED);
  EXPECT_EQ(loader.CreateInstance({}, &stream, instance), FAILED);
  EXPECT_EQ(instance, nullptr);
  api_.SetLoadGraphStatus(ge::SUCCESS);
  api_.SetRemoveGraphStatus(ge::SUCCESS);
  ASSERT_EQ(loader.CreateInstance({}, nullptr, instance), SUCCESS);
  EXPECT_EQ(api_.GetCalls().loaded, (std::vector<uint32_t>{0U, 1U}));
  EXPECT_EQ(api_.GetCalls().removed, std::vector<uint32_t>{0U});
}

TEST_F(ModelInstanceTest, FailedLoadRetainsGraphUntilOriginalStreamSynchronizes) {
  int stream = 0;
  EpairModelLoader loader(kModel);
  ModelInstancePtr instance;
  ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
  api_.SetLoadGraphStatus(ge::FAILED);
  cann_stub::SetNextSyncError(5);
  EXPECT_EQ(loader.CreateInstance({}, &stream, instance), FAILED);
  EXPECT_EQ(instance, nullptr);
  EXPECT_TRUE(api_.GetCalls().removed.empty());
  EXPECT_EQ(api_.RegisteredGraphCount(), 1U);
  api_.SetLoadGraphStatus(ge::SUCCESS);
  cann_stub::SetNextSyncError(5);
  EXPECT_EQ(loader.CreateInstance({}, nullptr, instance), FAILED);
  EXPECT_TRUE(api_.GetCalls().removed.empty());
  EXPECT_EQ(api_.GetCalls().loaded.size(), 1U);
  // A failed first load never reached the model unload stage in GE.
  api_.SetUnloadModelStatus(ge::FAILED);
  ASSERT_EQ(loader.CreateInstance({}, nullptr, instance), SUCCESS);
  api_.SetUnloadModelStatus(ge::SUCCESS);
  const auto calls = api_.GetCalls();
  EXPECT_EQ(calls.removed, std::vector<uint32_t>{0U});
  EXPECT_EQ(calls.loaded, (std::vector<uint32_t>{0U, 1U}));
}

TEST_F(ModelInstanceTest, RemoveFailureAfterLoadSyncPreservesOutputAndAllowsNextGraph) {
  int stream = 0;
  EpairModelLoader loader(kModel);
  ModelInstancePtr out;
  ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
  ASSERT_EQ(loader.CreateInstance({}, nullptr, out), SUCCESS);
  const auto original = out;
  api_.SetLoadGraphStatus(ge::FAILED);
  cann_stub::SetNextSyncError(5);
  EXPECT_EQ(loader.CreateInstance({}, &stream, out), FAILED);
  EXPECT_EQ(out, original);
  EXPECT_TRUE(api_.GetCalls().removed.empty());

  api_.SetLoadGraphStatus(ge::SUCCESS);
  api_.SetRemoveGraphStatus(ge::FAILED);
  EXPECT_EQ(loader.CreateInstance({}, nullptr, out), FAILED);
  EXPECT_EQ(out, original);
  EXPECT_EQ(api_.GetCalls().removed, std::vector<uint32_t>{1U});
  EXPECT_EQ(api_.GetCalls().added, (std::vector<uint32_t>{0U, 1U}));

  ASSERT_EQ(loader.CreateInstance({}, nullptr, out), SUCCESS);
  api_.SetRemoveGraphStatus(ge::SUCCESS);
  EXPECT_NE(out, original);
  const auto calls = api_.GetCalls();
  EXPECT_EQ(calls.sessions.size(), 1U);
  EXPECT_EQ(calls.loaded, (std::vector<uint32_t>{0U, 1U, 2U}));
  EXPECT_EQ(calls.removed, std::vector<uint32_t>{1U});
  Tensors outputs;
  EXPECT_EQ(original->RunModel({}, outputs), SUCCESS);
}

TEST_F(ModelInstanceTest, RepeatedSyncFailureAtDestructionSkipsRemoveGraph) {
  ASSERT_EQ(Initialize({}), SUCCESS);
  int other_context = 0;
  {
    int stream = 0;
    EpairModelLoader loader(kModel);
    ModelInstancePtr instance;
    ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
    api_.SetLoadGraphStatus(ge::FAILED);
    cann_stub::SetNextSyncError(5);
    EXPECT_EQ(loader.CreateInstance({}, &stream, instance), FAILED);
    ASSERT_EQ(aclrtSetCurrentContext(&other_context), ACL_SUCCESS);
    cann_stub::SetNextSyncError(5);
  }
  EXPECT_TRUE(api_.GetCalls().removed.empty());
  EXPECT_EQ(api_.RegisteredGraphCount(), 1U);
  EXPECT_EQ(CurrentContext(), &other_context);
  EXPECT_EQ(cann_stub::GetSyncCalls().stream_contexts, (std::vector<aclrtContext>{&context_, &context_}));

  cann_stub::SetNextSyncError(6);
  EXPECT_EQ(Finalize(), FAILED);
  EXPECT_EQ(CurrentContext(), &other_context);
  EXPECT_EQ(api_.GetCalls().finalize_count, 0U);
  EXPECT_EQ(api_.RegisteredGraphCount(), 1U);
  EXPECT_EQ(Finalize(), SUCCESS);
  EXPECT_EQ(CurrentContext(), &other_context);
  EXPECT_EQ(api_.GetCalls().finalize_count, 1U);
  EXPECT_EQ(api_.RegisteredGraphCount(), 0U);
  EXPECT_TRUE(api_.GetCalls().removed.empty());
  const auto sync = cann_stub::GetSyncCalls();
  EXPECT_EQ(sync.streams.size(), 2U);
  EXPECT_EQ(sync.device_contexts, (std::vector<aclrtContext>{&context_, &context_}));
}

TEST_F(ModelInstanceTest, DeferredSessionsSurviveSiblingReleaseAndIncludeLegacyLoads) {
  ASSERT_EQ(Initialize({}), SUCCESS);
  int stream = 0, legacy_stream = 0, legacy_context = 0;
  ModelInstancePtr sibling, out;
  {
    EpairModelLoader loader(kModel);
    ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
    ASSERT_EQ(loader.CreateInstance({}, nullptr, sibling), SUCCESS);
    api_.SetLoadGraphStatus(ge::FAILED);
    cann_stub::SetNextSyncError(5);
    EXPECT_EQ(loader.CreateInstance({}, &stream, out), FAILED);
    cann_stub::SetNextSyncError(5);
  }
  EXPECT_EQ(sibling->Release(), SUCCESS);
  EXPECT_EQ(api_.GetCalls().removed, std::vector<uint32_t>{0U});
  EXPECT_EQ(api_.RegisteredGraphCount(), 1U);
  {
    EpairModelLoader legacy(kModel);
    EXPECT_EQ(aclrtSetCurrentContext(&legacy_context), ACL_SUCCESS);
    cann_stub::SetNextSyncError(5);
    EXPECT_EQ(legacy.CompileAndLoad({}, &legacy_stream), FAILED);
    cann_stub::SetNextSyncError(5);
  }
  EXPECT_EQ(api_.RegisteredGraphCount(), 2U);
  cann_stub::SetNextError(5);
  EXPECT_EQ(Finalize(), FAILED);
  EXPECT_EQ(api_.RegisteredGraphCount(), 2U);
  EXPECT_EQ(api_.GetCalls().finalize_count, 0U);
  EXPECT_TRUE(cann_stub::GetSyncCalls().device_contexts.empty());
  EXPECT_EQ(Finalize(), SUCCESS);
  EXPECT_EQ(api_.RegisteredGraphCount(), 0U);
  EXPECT_EQ(api_.GetCalls().finalize_count, 1U);
  EXPECT_EQ(cann_stub::GetSyncCalls().device_contexts, (std::vector<aclrtContext>{&legacy_context, &context_}));
}

TEST_F(ModelInstanceTest, DefaultInstanceWaitsForFailedLoadBeforeRetrying) {
  int stream = 0, session_context = 0, retry_context = 0;
  EpairModelLoader loader(kModel);
  api_.SetSessionCreateHook([&] { EXPECT_EQ(aclrtSetCurrentContext(&session_context), ACL_SUCCESS); });
  api_.SetLoadGraphStatus(ge::FAILED);
  cann_stub::SetNextSyncError(5);
  EXPECT_EQ(loader.CompileAndLoad({}, &stream), FAILED);
  EXPECT_EQ(CurrentContext(), &context_);
  ASSERT_EQ(aclrtSetCurrentContext(&retry_context), ACL_SUCCESS);
  api_.SetLoadGraphStatus(ge::SUCCESS);
  cann_stub::SetNextSyncError(5);
  EXPECT_EQ(loader.CompileAndLoad({}, nullptr), FAILED);
  EXPECT_EQ(CurrentContext(), &retry_context);
  EXPECT_EQ(api_.GetCalls().loaded.size(), 1U);
  ASSERT_EQ(loader.CompileAndLoad({}, nullptr), SUCCESS);
  EXPECT_EQ(CurrentContext(), &retry_context);
  const auto sync = cann_stub::GetSyncCalls();
  EXPECT_EQ(sync.streams, (std::vector<aclrtStream>{&stream, &stream, &stream}));
  EXPECT_EQ(sync.stream_contexts, (std::vector<aclrtContext>{&context_, &context_, &context_}));
  EXPECT_EQ(api_.GetCalls().loaded, (std::vector<uint32_t>{0U, 0U}));
}

TEST_F(ModelInstanceTest, FailurePreservesExistingOutputAndOtherGraphs) {
  EpairModelLoader loader(kModel);
  ModelInstancePtr instance;
  ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
  ASSERT_EQ(loader.CreateInstance({}, nullptr, instance), SUCCESS);
  auto *original = instance.get();
  api_.SetCompileGraphStatus(ge::FAILED);
  EXPECT_EQ(loader.CreateInstance({}, nullptr, instance), FAILED);
  EXPECT_EQ(instance.get(), original);
  api_.SetCompileGraphStatus(ge::SUCCESS);
  api_.SetLoadGraphStatus(ge::FAILED);
  EXPECT_EQ(loader.CreateInstance({}, nullptr, instance), FAILED);
  EXPECT_EQ(instance.get(), original);
  EXPECT_EQ(api_.RegisteredGraphCount(), 1U);
  Tensors outputs;
  EXPECT_EQ(instance->RunModel({}, outputs), SUCCESS);
  api_.SetLoadGraphStatus(ge::SUCCESS);
  ASSERT_EQ(loader.CreateInstance({}, nullptr, instance), SUCCESS);
  EXPECT_NE(instance.get(), original);
  EXPECT_EQ(api_.RegisteredGraphCount(), 1U);
}

TEST_F(ModelInstanceTest, RemoveFailureDoesNotRecycleId) {
  EpairModelLoader loader(kModel);
  ModelInstancePtr out;
  ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
  ASSERT_EQ(loader.CreateInstance({}, nullptr, out), SUCCESS);
  api_.SetRemoveGraphStatus(ge::FAILED);
  out.reset();
  api_.SetRemoveGraphStatus(ge::SUCCESS);
  ASSERT_EQ(loader.CreateInstance({}, nullptr, out), SUCCESS);
  const auto calls = api_.GetCalls();
  ASSERT_EQ(calls.loaded.size(), 2U);
  EXPECT_NE(calls.loaded[0], calls.loaded[1]);
  EXPECT_EQ(calls.removed, std::vector<uint32_t>{calls.loaded[0]});
}

TEST_F(ModelInstanceTest, ReleaseIsIdempotentForAllAliasesAndLeavesSiblingUsable) {
  ModelInstancePtr a, b;
  {
    EpairModelLoader loader(kModel);
    ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
    ASSERT_EQ(loader.CreateInstance({}, nullptr, a), SUCCESS);
    ASSERT_EQ(loader.CreateInstance({}, nullptr, b), SUCCESS);
  }
  Tensors outputs;
  auto alias = a;
  ASSERT_EQ(a->Release(), SUCCESS);
  EXPECT_EQ(api_.RegisteredGraphCount(), 1U);
  EXPECT_EQ(alias->RunModel({}, outputs), FAILED);
  EXPECT_EQ(a->RunModelWithStreamAsync(nullptr, {}, outputs), FAILED);
  EXPECT_EQ(alias->Release(), SUCCESS);
  a.reset();
  alias.reset();
  EXPECT_EQ(api_.GetCalls().removed.size(), 1U);
  ASSERT_EQ(b->RunModel({}, outputs), SUCCESS);
  outputs.clear();
  EXPECT_EQ(b->Release(), SUCCESS);
  EXPECT_EQ(b->Release(), SUCCESS);
  EXPECT_EQ(api_.RegisteredGraphCount(), 0U);
  EXPECT_EQ(api_.GetCalls().removed, api_.GetCalls().loaded);
}

TEST_F(ModelInstanceTest, RemoveFailureBeforeEraseDoesNotKeepSessionAlive) {
  ModelInstancePtr instance;
  {
    EpairModelLoader loader(kModel);
    ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
    ASSERT_EQ(loader.CreateInstance({}, nullptr, instance), SUCCESS);
    api_.SetRemoveGraphStatus(ge::FAILED);
    EXPECT_EQ(instance->Release(), FAILED);
    EXPECT_TRUE(api_.IsGraphLoaded(0U));
  }
  EXPECT_EQ(api_.RegisteredGraphCount(), 0U);
  api_.SetRemoveGraphStatus(ge::SUCCESS);
  EXPECT_EQ(instance->Release(), FAILED);
  instance.reset();
  EXPECT_EQ(api_.GetCalls().removed, std::vector<uint32_t>{0U});
}

TEST_F(ModelInstanceTest, RemoveExceptionPreservesInternalErrorWithoutRetry) {
  EpairModelLoader loader(kModel);
  ModelInstancePtr instance;
  ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
  ASSERT_EQ(loader.CreateInstance({}, nullptr, instance), SUCCESS);
  api_.SetRemoveGraphAllocationFailure(true);
  EXPECT_EQ(instance->Release(), INTERNAL_ERROR);
  api_.SetRemoveGraphAllocationFailure(false);
  EXPECT_EQ(instance->Release(), INTERNAL_ERROR);
  instance.reset();
  EXPECT_EQ(api_.GetCalls().removed, std::vector<uint32_t>{0U});
}

TEST_F(ModelInstanceTest, UnloadFailureAfterEraseIsFinalForAllAliases) {
  EpairModelLoader loader(kModel);
  ModelInstancePtr instance, sibling;
  ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
  ASSERT_EQ(loader.CreateInstance({}, nullptr, instance), SUCCESS);
  ASSERT_EQ(loader.CreateInstance({}, nullptr, sibling), SUCCESS);
  auto alias = instance;
  api_.SetUnloadModelStatus(ge::FAILED);
  EXPECT_EQ(instance->Release(), FAILED);
  EXPECT_EQ(api_.RegisteredGraphCount(), 1U);
  EXPECT_FALSE(api_.IsGraphLoaded(0U));
  api_.SetUnloadModelStatus(ge::SUCCESS);
  EXPECT_EQ(alias->Release(), FAILED);

  Tensors outputs;
  EXPECT_EQ(instance->RunModel({}, outputs), FAILED);
  EXPECT_EQ(alias->RunModelWithStreamAsync(nullptr, {}, outputs), FAILED);
  EXPECT_TRUE(api_.GetCalls().sync_runs.empty());
  EXPECT_TRUE(api_.GetCalls().async_runs.empty());
  instance.reset();
  alias.reset();
  EXPECT_EQ(api_.GetCalls().removed, std::vector<uint32_t>{0U});
  EXPECT_EQ(sibling->RunModel({}, outputs), SUCCESS);
}

TEST_F(ModelInstanceTest, InstancesSurviveLoaderAndOwnSeparateRunModes) {
  ModelInstancePtr a;
  ModelInstancePtr b;
  {
    EpairModelLoader loader(kModel);
    ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
    ASSERT_EQ(loader.CreateInstance({}, nullptr, a), SUCCESS);
    ASSERT_EQ(loader.CreateInstance({}, nullptr, b), SUCCESS);
  }
  EXPECT_EQ(api_.RegisteredGraphCount(), 2U);
  Tensors outputs;
  api_.SetRunGraphStatus(ge::FAILED);
  EXPECT_EQ(a->RunModelWithStreamAsync(nullptr, {}, outputs), FAILED);
  EXPECT_EQ(b->RunModel({}, outputs), FAILED);
  api_.SetRunGraphStatus(ge::SUCCESS);
  EXPECT_EQ(a->RunModel({}, outputs), FAILED);
  EXPECT_EQ(b->RunModelWithStreamAsync(nullptr, {}, outputs), FAILED);
  EXPECT_EQ(api_.GetCalls().sync_runs, std::vector<uint32_t>{1U});
  EXPECT_EQ(api_.GetCalls().async_runs, std::vector<uint32_t>{0U});
  EXPECT_EQ(a->RunModelWithStreamAsync(nullptr, {}, outputs), SUCCESS);
  EXPECT_EQ(b->RunModel({}, outputs), SUCCESS);
  auto alias = a;
  a.reset();
  EXPECT_EQ(api_.RegisteredGraphCount(), 2U);
  alias.reset();
  EXPECT_EQ(api_.RegisteredGraphCount(), 1U);
  EXPECT_EQ(b->RunModel({}, outputs), SUCCESS);
}

TEST_F(ModelInstanceTest, SymbolicInputValidationSurvivesLoader) {
  ModelInstancePtr instance;
  {
    EpairModelLoader loader(kSymModel);
    ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
    ASSERT_EQ(loader.CreateInstance({}, nullptr, instance), SUCCESS);
  }
  int64_t value = 4;
  Tensors inputs(1);
  Tensors outputs;
  EXPECT_EQ(instance->RunModel(inputs, outputs), INVALID_PARAM);
  inputs.emplace_back().SetData(gert::TensorData(&value, nullptr, sizeof(value), gert::kOnDeviceHbm));
  EXPECT_EQ(instance->RunModelWithStreamAsync(nullptr, inputs, outputs), INVALID_PARAM);
  inputs.back().SetData(gert::TensorData(&value, nullptr, sizeof(value), gert::kOnHost));
  EXPECT_EQ(instance->RunModel(inputs, outputs), SUCCESS);
}

TEST_F(ModelInstanceTest, ConcurrentLegacyQueriesNeverReadBackendDuringRun) {
  EpairModelLoader loader(kModel);
  api_.SetSummary(true, {{3, 3}});
  ASSERT_EQ(loader.CompileAndLoad({}, nullptr), SUCCESS);
  ASSERT_EQ(api_.GetCalls().summaries.size(), 1U);
  api_.SetSummaryFailure(true);
  std::promise<void> start;
  auto ready = start.get_future();
  auto runner = std::async(std::launch::async, [&] {
    ready.wait();
    for (int i = 0; i < 128; ++i) {
      Tensors outputs;
      EXPECT_EQ(loader.RunModelWithStreamAsync(nullptr, {}, outputs), SUCCESS);
    }
  });
  start.set_value();
  for (int i = 0; i < 128; ++i) {
    ModelInfoPtr info;
    ASSERT_EQ(loader.GetModelInfo(info), SUCCESS);
    EXPECT_EQ(info->GetNumOutputs(), 1U);
    CompiledOutputInfo result;
    ASSERT_EQ(loader.GetCompiledOutputInfo(result), SUCCESS);
    ASSERT_TRUE(result.is_static_graph);
    ASSERT_EQ(result.output_shapes.size(), 1U);
    EXPECT_EQ(result.output_shapes[0], (gert::Shape{3, 3}));
  }
  runner.get();
  EXPECT_EQ(api_.GetCalls().summaries.size(), 1U);
  EXPECT_EQ(api_.GetCalls().async_runs.size(), 128U);
}

TEST_F(ModelInstanceTest, SeparateInstancesRunWhileAnotherIsReleasedAndReplaced) {
  EpairModelLoader loader(kModel);
  ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
  ModelInstancePtr a, b, c;
  ASSERT_EQ(loader.CreateInstance({}, nullptr, a), SUCCESS);
  ASSERT_EQ(loader.CreateInstance({}, nullptr, b), SUCCESS);
  ASSERT_EQ(loader.CreateInstance({}, nullptr, c), SUCCESS);
  std::promise<void> start;
  auto ready = start.get_future().share();
  auto run = [&ready](const ModelInstancePtr &instance) {
    ready.wait();
    for (int i = 0; i < 128; ++i) {
      Tensors outputs;
      ASSERT_EQ(instance->RunModelWithStreamAsync(nullptr, {}, outputs), SUCCESS);
      ASSERT_EQ(outputs.size(), 1U);
    }
  };
  auto first = std::async(std::launch::async, run, a);
  auto second = std::async(std::launch::async, run, b);
  start.set_value();
  ASSERT_EQ(c->Release(), SUCCESS);
  ASSERT_EQ(loader.CreateInstance({}, nullptr, c), SUCCESS);
  first.get();
  second.get();
  const auto calls = api_.GetCalls();
  EXPECT_EQ(calls.async_runs.size(), 256U);
  EXPECT_EQ(calls.added, (std::vector<uint32_t>{0, 1, 2, 3}));
  EXPECT_EQ(calls.removed, (std::vector<uint32_t>{2}));
}

TEST_F(ModelInstanceTest, ConcurrentCreationConsumesFirstGraphOnce) {
  EpairModelLoader loader(kModel);
  ASSERT_EQ(loader.Compile({}, {}), SUCCESS);
  std::vector<ModelInstancePtr> instances(8);
  std::vector<std::future<Status>> statuses;
  for (auto &instance : instances) {
    statuses.push_back(
        std::async(std::launch::async, [&loader, &instance] { return loader.CreateInstance({}, nullptr, instance); }));
  }
  for (auto &status : statuses) {
    ASSERT_EQ(status.get(), SUCCESS);
  }
  const auto calls = api_.GetCalls();
  EXPECT_EQ(calls.sessions.size(), 1U);
  EXPECT_EQ(calls.loaded.size(), instances.size());
  EXPECT_EQ(calls.compiled, calls.loaded);
  EXPECT_EQ(api_.RegisteredGraphCount(), instances.size());
}

}  // namespace
}  // namespace td
