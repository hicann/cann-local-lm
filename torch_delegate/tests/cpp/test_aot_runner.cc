/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "codegen/compile_options.h"
#include "codegen/runner_compiler.h"
#include "common/epair_archive_constants.h"
#include "common/epair_archive_writer.h"
#include "runtime/aot_runner_c.h"
#include "torch_delegate/epair_runner.h"

#ifndef FIXTURES_DIR
#define FIXTURES_DIR "build/tests/cpp/fixtures"
#endif
#ifndef TORCH_DELEGATE_SOURCE_DIR
#define TORCH_DELEGATE_SOURCE_DIR "."
#endif

namespace {

const char kRunnerFixture[] = R"CPP(
#include <cstdint>
#include "torch_delegate/td_runner_api.h"

  extern "C" {

  int32_t TdAotModelCreate(const TdAotModelCreateConfig *, void **handle, TdAotModelInfo *info) {
    if (handle == nullptr || info == nullptr) {
      return 2;
    }
    info->struct_size = sizeof(*info);
    info->input_count = 1;
    info->output_count = 1;
    info->backend = "ge_aot";
    info->model_format = "om";
    *handle = reinterpret_cast<void *>(1);
    return 0;
  }

  int32_t TdAotModelRun(void *, const TdAotModelRunConfig *, TdAotModelRunOutput *) {
    return 0;
  }

  int32_t TdAotModelDestroy(void *) {
    return 0;
  }
  }
)CPP";

// 与 kRunnerFixture 相同的契约，另导出 TdAotBuildId 并让 TdAotModelRun 返回非 0：
// 用于校验 manifest.build_id 一致性检查与 Run 的错误码透传。
const char kRunnerFixtureWithBuildId[] = R"CPP(
#include <cstdint>
#include "torch_delegate/td_runner_api.h"

  extern "C" {

  const char *TdAotBuildId() {
    return "deadbeef";
  }

  int32_t TdAotModelCreate(const TdAotModelCreateConfig *, void **handle, TdAotModelInfo *info) {
    info->struct_size = sizeof(*info);
    info->input_count = 1;
    info->output_count = 1;
    info->backend = "ge_aot";
    info->model_format = "om";
    *handle = reinterpret_cast<void *>(1);
    return 0;
  }

  int32_t TdAotModelRun(void *, const TdAotModelRunConfig *, TdAotModelRunOutput *) {
    return 3;
  }

  int32_t TdAotModelDestroy(void *) {
    return 0;
  }
  }
)CPP";

// 旧版 runner 的 catch-all 返回码是 4，与 td::UNIMPLEMENTED 同值；加载器必须把它映射为 INTERNAL_ERROR。
const char kRunnerFixtureLegacyExceptionCode[] = R"CPP(
#include <cstdint>
#include "torch_delegate/td_runner_api.h"

  extern "C" {

  const char *TdAotBuildId() {
    return "deadbeef";
  }

  int32_t TdAotModelCreate(const TdAotModelCreateConfig *, void **handle, TdAotModelInfo *info) {
    info->struct_size = sizeof(*info);
    info->input_count = 1;
    info->output_count = 1;
    info->backend = "ge_aot";
    info->model_format = "om";
    *handle = reinterpret_cast<void *>(1);
    return 0;
  }

  int32_t TdAotModelRun(void *, const TdAotModelRunConfig *, TdAotModelRunOutput *) {
    return 4;
  }

  int32_t TdAotModelDestroy(void *) {
    return 0;
  }
  }
)CPP";

// 2 输出 runner：第 0 个输出合法（DT_FLOAT），第 1 个输出为未支持 dtype（DT_UNDEFINED），
// 用于验证 C-API 桥在局部失败时不向 config->outputs 写入悬空指针且清空已缓存输出。
const char kRunnerFixturePartialUnsupportedOutput[] = R"CPP(
#include <cstdint>
#include <utility>
#include <exe_graph/runtime/tensor.h>
#include "torch_delegate/td_runner_api.h"

  extern "C" {

  int32_t TdAotModelCreate(const TdAotModelCreateConfig *, void **handle, TdAotModelInfo *info) {
    info->struct_size = sizeof(*info);
    info->input_count = 1;
    info->output_count = 2;
    info->backend = "ge_aot";
    info->model_format = "om";
    *handle = reinterpret_cast<void *>(1);
    return 0;
  }

  int32_t TdAotModelRun(void *, const TdAotModelRunConfig *cfg, TdAotModelRunOutput *) {
    static float val = 3.5f;
    gert::StorageShape shape;
    shape.MutableOriginShape().AppendDim(1);
    shape.MutableStorageShape().AppendDim(1);
    cfg->outputs[0]->GetShape() = shape;
    cfg->outputs[0]->SetDataType(ge::DT_FLOAT);
    cfg->outputs[0]->MutableFormat() = gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, {});
    gert::TensorData data(&val, nullptr, sizeof(val), gert::kOnDeviceHbm);
    cfg->outputs[0]->SetData(std::move(data));
    cfg->outputs[1]->SetDataType(ge::DT_UNDEFINED);
    return 0;
  }

  int32_t TdAotModelDestroy(void *) {
    return 0;
  }
  }
)CPP";

std::string TempPath(const std::string &name) {
  return (std::filesystem::temp_directory_path() / name).string();
}

void WriteText(const std::string &path, const std::string &text) {
  std::ofstream stream(path, std::ios::binary);
  stream.write(text.data(), static_cast<std::streamsize>(text.size()));
}

std::vector<uint8_t> ReadBytes(const std::string &path) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream) {
    return {};
  }
  const std::streamsize size = stream.tellg();
  if (size <= 0) {
    return {};
  }
  stream.seekg(0, std::ios::beg);
  std::vector<uint8_t> out(static_cast<size_t>(size));
  stream.read(reinterpret_cast<char *>(out.data()), size);
  return stream ? out : std::vector<uint8_t>{};
}

std::string BuildDeployableWithManifest(const std::string &suffix, const nlohmann::json &compile,
                                        const char *runner_source = kRunnerFixture) {
  const std::string cpp = TempPath("td_runner_fixture_" + suffix + ".cpp");
  const std::string so = TempPath("td_runner_fixture_" + suffix + ".so");
  const std::string epair = TempPath("td_deployable_" + suffix + ".epair");
  WriteText(cpp, runner_source);

  td::CompileOptions opts;
  opts.header_include_dir = std::string(TORCH_DELEGATE_SOURCE_DIR) + "/csrc/inc/external";
  if (td::RunnerCompiler::Compile(cpp, so, opts, false) != td::SUCCESS) {
    ADD_FAILURE() << "RunnerCompiler::Compile failed";
    return "";
  }

  std::unique_ptr<td::EpairArchiveWriter> writer;
  if (td::EpairArchiveWriter::Create(epair.c_str(), writer) != td::SUCCESS || writer == nullptr) {
    ADD_FAILURE() << "EpairArchiveWriter::Create failed";
    return "";
  }
  if (writer->CopyFrom((std::string(FIXTURES_DIR) + "/annotated_mm_add.epair").c_str()) != td::SUCCESS) {
    ADD_FAILURE() << "CopyFrom failed";
    return "";
  }
  const std::vector<uint8_t> runner = ReadBytes(so);
  if (runner.empty()) {
    ADD_FAILURE() << "runner.so is empty";
    return "";
  }
  if (writer->WriteRecord(td::epair_spec::kRunnerEntryName, runner.data(), runner.size()) != td::SUCCESS) {
    return "";
  }
  nlohmann::json manifest = {{"version", 1}, {"epair_kind", "deployable"}, {"compile", compile}};
  const std::string text = manifest.dump();
  if (writer->WriteRecord(td::epair_spec::kAnnotatedManifestJson, text.data(), text.size()) != td::SUCCESS) {
    return "";
  }
  if (writer->Finish() != td::SUCCESS) {
    return "";
  }
  return epair;
}

std::string BuildDeployable(const std::string &suffix) {
  nlohmann::json compile = {{"backend", "ge_aot"},      {"model_format", "om"},     {"runner_entry", "runner.so"},
                            {"runtime_api_version", 1}, {"has_cpu_segment", false}, {"input_count", 1},
                            {"output_count", 1}};
  return BuildDeployableWithManifest(suffix, compile);
}

}  // namespace

TEST(AotRunnerTest, LoadRunUnloadStateMachine) {
  const std::string epair = BuildDeployable("ok");
  ASSERT_FALSE(epair.empty());
  td::aot::RunnerHandle handle = nullptr;
  ASSERT_EQ(td::aot::LoadEpair(epair.c_str(), &handle), td::SUCCESS);
  ASSERT_NE(handle, nullptr);

  td::aot::RunnerInfo info;
  ASSERT_EQ(td::aot::GetInfo(handle, &info), td::SUCCESS);
  EXPECT_EQ(info.input_count, 1U);
  EXPECT_EQ(info.output_count, 1U);
  EXPECT_STREQ(info.backend, "ge_aot");

  gert::Tensor input;
  gert::Tensor output;
  td::aot::RunArgs args;
  args.stream = nullptr;
  args.inputs = &input;
  args.input_num = 1;
  args.outputs = &output;
  args.output_capacity = 1;
  EXPECT_EQ(td::aot::Run(handle, args), td::SUCCESS);

  td::aot::Unload(handle);
  EXPECT_EQ(td::aot::Run(handle, args), td::INVALID_PARAM);
  std::filesystem::remove(epair);
}

TEST(AotRunnerTest, RejectsAnnotatedArchive) {
  td::aot::RunnerHandle handle = nullptr;
  const std::string path = std::string(FIXTURES_DIR) + "/annotated_mm_add.epair";
  EXPECT_EQ(td::aot::LoadEpair(path.c_str(), &handle), td::INVALID_PARAM);
  EXPECT_EQ(handle, nullptr);
}

TEST(AotRunnerTest, RejectsMissingSymbols) {
  const std::string cpp = TempPath("td_bad_runner.cpp");
  const std::string so = TempPath("td_bad_runner.so");
  const std::string epair = TempPath("td_bad_deployable.epair");
  WriteText(cpp, "#include <cstdint>\nextern \"C\" int32_t TdAotModelCreate() { return 0; }\n");
  td::CompileOptions opts;
  opts.header_include_dir = std::string(TORCH_DELEGATE_SOURCE_DIR) + "/csrc/inc/external";
  ASSERT_EQ(td::RunnerCompiler::Compile(cpp, so, opts, false), td::SUCCESS);

  std::unique_ptr<td::EpairArchiveWriter> writer;
  ASSERT_EQ(td::EpairArchiveWriter::Create(epair.c_str(), writer), td::SUCCESS);
  ASSERT_EQ(writer->CopyFrom((std::string(FIXTURES_DIR) + "/annotated_mm_add.epair").c_str()), td::SUCCESS);
  const std::vector<uint8_t> runner = ReadBytes(so);
  ASSERT_EQ(writer->WriteRecord(td::epair_spec::kRunnerEntryName, runner.data(), runner.size()), td::SUCCESS);
  nlohmann::json manifest = {{"epair_kind", "deployable"},
                             {"compile", {{"runtime_api_version", 1}, {"runner_entry", "runner.so"}}}};
  const std::string text = manifest.dump();
  ASSERT_EQ(writer->WriteRecord(td::epair_spec::kAnnotatedManifestJson, text.data(), text.size()), td::SUCCESS);
  ASSERT_EQ(writer->Finish(), td::SUCCESS);

  td::aot::RunnerHandle handle = nullptr;
  EXPECT_EQ(td::aot::LoadEpair(epair.c_str(), &handle), td::FAILED);
  std::filesystem::remove(epair);
}

// 单向校验：只拒绝比运行侧更新的产物；缺省 layout_version 视为 1。
TEST(AotRunnerTest, RejectsNewerRuntimeApiVersion) {
  nlohmann::json compile = {{"runner_entry", "runner.so"}, {"runtime_api_version", 2}};
  const std::string epair = BuildDeployableWithManifest("newer_runtime", compile);
  ASSERT_FALSE(epair.empty());
  td::aot::RunnerHandle handle = nullptr;
  EXPECT_EQ(td::aot::LoadEpair(epair.c_str(), &handle), td::INVALID_PARAM);
  EXPECT_EQ(handle, nullptr);
  std::filesystem::remove(epair);
}

TEST(AotRunnerTest, RejectsNewerLayoutVersion) {
  nlohmann::json compile = {{"runner_entry", "runner.so"}, {"runtime_api_version", 1}, {"layout_version", 2}};
  const std::string epair = BuildDeployableWithManifest("newer_layout", compile);
  ASSERT_FALSE(epair.empty());
  td::aot::RunnerHandle handle = nullptr;
  EXPECT_EQ(td::aot::LoadEpair(epair.c_str(), &handle), td::INVALID_PARAM);
  EXPECT_EQ(handle, nullptr);
  std::filesystem::remove(epair);
}

TEST(AotRunnerTest, MissingLayoutVersionIsTreatedAsV1) {
  nlohmann::json compile = {{"runner_entry", "runner.so"}, {"runtime_api_version", 1}};
  const std::string epair = BuildDeployableWithManifest("legacy_layout", compile);
  ASSERT_FALSE(epair.empty());
  td::aot::RunnerHandle handle = nullptr;
  EXPECT_EQ(td::aot::LoadEpair(epair.c_str(), &handle), td::SUCCESS);
  td::aot::Unload(handle);
  std::filesystem::remove(epair);
}

// manifest 严格解析：compile 段的未知字段与非整数 layout_version 一律 INVALID_PARAM，
// 不能被静默忽略 / 回退为 v1 放行（新增字段须提升 layout_version，而更高版本已被版本校验拒绝）。
TEST(AotRunnerTest, RejectsMalformedCompileManifest) {
  const std::string unknown_field =
      BuildDeployableWithManifest("unknown_field", {{"runner_entry", "runner.so"}, {"surprise", 1}});
  ASSERT_FALSE(unknown_field.empty());
  td::aot::RunnerHandle handle = nullptr;
  EXPECT_EQ(td::aot::LoadEpair(unknown_field.c_str(), &handle), td::INVALID_PARAM);
  EXPECT_EQ(handle, nullptr);

  const std::string layout_string =
      BuildDeployableWithManifest("layout_string", {{"runner_entry", "runner.so"}, {"layout_version", "99"}});
  ASSERT_FALSE(layout_string.empty());
  EXPECT_EQ(td::aot::LoadEpair(layout_string.c_str(), &handle), td::INVALID_PARAM);
  EXPECT_EQ(handle, nullptr);
  std::filesystem::remove(unknown_field);
  std::filesystem::remove(layout_string);
}

// 产物一致性：runner.so 导出的 build_id 必须与 manifest 一致（防止归档被拼接 / 替换）。
TEST(AotRunnerTest, VerifiesBuildIdAgainstRunner) {
  const nlohmann::json compile = {{"runner_entry", "runner.so"}, {"build_id", "deadbeef"}};
  const std::string consistent = BuildDeployableWithManifest("build_id_ok", compile, kRunnerFixtureWithBuildId);
  ASSERT_FALSE(consistent.empty());
  td::aot::RunnerHandle handle = nullptr;
  ASSERT_EQ(td::aot::LoadEpair(consistent.c_str(), &handle), td::SUCCESS);
  td::aot::Unload(handle);

  const nlohmann::json tampered = {{"runner_entry", "runner.so"}, {"build_id", "cafebabe"}};
  const std::string mismatched = BuildDeployableWithManifest("build_id_bad", tampered, kRunnerFixtureWithBuildId);
  ASSERT_FALSE(mismatched.empty());
  handle = nullptr;
  EXPECT_EQ(td::aot::LoadEpair(mismatched.c_str(), &handle), td::INVALID_PARAM);
  EXPECT_EQ(handle, nullptr);
  std::filesystem::remove(consistent);
  std::filesystem::remove(mismatched);
}

// TdAotModelRun 返回非 0 时，td::aot::Run 按白名单映射 runner 的错误码（2 → INVALID_PARAM，3 → INTERNAL_ERROR），
// 而不是统一折叠为 FAILED。
TEST(AotRunnerTest, RunPropagatesRunnerErrorCode) {
  const std::string epair = BuildDeployableWithManifest(
      "run_fails", {{"runner_entry", "runner.so"}, {"build_id", "deadbeef"}}, kRunnerFixtureWithBuildId);
  ASSERT_FALSE(epair.empty());
  td::aot::RunnerHandle handle = nullptr;
  ASSERT_EQ(td::aot::LoadEpair(epair.c_str(), &handle), td::SUCCESS);
  gert::Tensor input;
  gert::Tensor output;
  td::aot::RunArgs args;
  args.stream = nullptr;
  args.inputs = &input;
  args.input_num = 1;
  args.outputs = &output;
  args.output_capacity = 1;
  EXPECT_EQ(td::aot::Run(handle, args), 3);
  td::aot::Unload(handle);
  std::filesystem::remove(epair);
}

// runner 的异常码 4 与 td::UNIMPLEMENTED 同值：不得原样透传，否则运行期异常会被 Python 侧报成 NotImplementedError。
TEST(AotRunnerTest, RunMapsLegacyExceptionCodeToInternalError) {
  const std::string epair = BuildDeployableWithManifest(
      "run_exception", {{"runner_entry", "runner.so"}, {"build_id", "deadbeef"}}, kRunnerFixtureLegacyExceptionCode);
  ASSERT_FALSE(epair.empty());
  td::aot::RunnerHandle handle = nullptr;
  ASSERT_EQ(td::aot::LoadEpair(epair.c_str(), &handle), td::SUCCESS);
  gert::Tensor input;
  gert::Tensor output;
  td::aot::RunArgs args;
  args.inputs = &input;
  args.input_num = 1;
  args.outputs = &output;
  args.output_capacity = 1;
  EXPECT_EQ(td::aot::Run(handle, args), td::INTERNAL_ERROR);
  EXPECT_NE(td::aot::Run(handle, args), td::UNIMPLEMENTED);
  td::aot::Unload(handle);
  std::filesystem::remove(epair);
}

// 并发：一个线程连续 Run，另一个线程中途 Unload。句柄由 shared_ptr 注册表保活，进行中的 Run 不受影响，
// 之后的 Run 返回 INVALID_PARAM 而不是解引用已析构的实例（ASAN 下无 UAF）。
TEST(AotRunnerTest, ConcurrentRunAndUnloadAreSafe) {
  const std::string epair = BuildDeployable("concurrent");
  ASSERT_FALSE(epair.empty());
  td::aot::RunnerHandle handle = nullptr;
  ASSERT_EQ(td::aot::LoadEpair(epair.c_str(), &handle), td::SUCCESS);
  // 手写 runner 不读张量内容：默认构造的张量即可（与 LoadRunUnloadStateMachine 一致）。
  gert::Tensor input;
  gert::Tensor output;
  td::aot::RunArgs args;
  args.inputs = &input;
  args.input_num = 1;
  args.outputs = &output;
  args.output_capacity = 1;

  std::atomic<bool> stop{false};
  std::atomic<size_t> ok_count{0};
  std::atomic<size_t> rejected{0};
  std::thread runner([&]() {
    while (!stop.load()) {
      const td::Status status = td::aot::Run(handle, args);
      if (status == td::SUCCESS) {
        ++ok_count;
      } else if (status == td::INVALID_PARAM) {
        ++rejected;
      }
    }
  });
  for (int i = 0; i < 200; ++i) {
    ASSERT_EQ(td::aot::Run(handle, args), td::SUCCESS);
  }
  td::aot::Unload(handle);
  td::aot::Unload(handle);  // 重复 Unload 幂等
  stop.store(true);
  runner.join();
  EXPECT_EQ(ok_count.load() + rejected.load() > 0, true);
  EXPECT_EQ(td::aot::Run(handle, args), td::INVALID_PARAM);
  std::filesystem::remove(epair);
}

TEST(AotRunnerTest, RejectsInvalidCompileManifestFieldTypes) {
  const std::vector<std::pair<std::string, nlohmann::json>> cases = {
      {"runtime_api_string", {{"runner_entry", "runner.so"}, {"runtime_api_version", "99"}}},
      {"runtime_api_float", {{"runner_entry", "runner.so"}, {"runtime_api_version", 2.5}}},
      {"runtime_api_negative", {{"runner_entry", "runner.so"}, {"runtime_api_version", -1}}},
      {"cpu_segment_string", {{"runner_entry", "runner.so"}, {"has_cpu_segment", "true"}}},
      {"runner_entry_int", {{"runner_entry", 123}}},
      {"input_count_string", {{"runner_entry", "runner.so"}, {"input_count", "1"}}},
      {"input_count_negative", {{"runner_entry", "runner.so"}, {"input_count", -1}, {"output_count", 1}}},
  };
  for (const auto &item : cases) {
    const std::string epair = BuildDeployableWithManifest(item.first, item.second);
    ASSERT_FALSE(epair.empty()) << item.first;
    td::aot::RunnerHandle handle = nullptr;
    EXPECT_EQ(td::aot::LoadEpair(epair.c_str(), &handle), td::INVALID_PARAM) << item.first;
    EXPECT_EQ(handle, nullptr) << item.first;
    std::filesystem::remove(epair);
  }
}

TEST(AotRunnerTest, RejectsSingleMismatchedManifestIoCount) {
  const std::string bad_input_only =
      BuildDeployableWithManifest("input_count_only", {{"runner_entry", "runner.so"}, {"input_count", 9}});
  ASSERT_FALSE(bad_input_only.empty());
  td::aot::RunnerHandle handle = nullptr;
  EXPECT_EQ(td::aot::LoadEpair(bad_input_only.c_str(), &handle), td::FAILED);
  EXPECT_EQ(handle, nullptr);

  const std::string bad_output_only =
      BuildDeployableWithManifest("output_count_only", {{"runner_entry", "runner.so"}, {"output_count", 9}});
  ASSERT_FALSE(bad_output_only.empty());
  EXPECT_EQ(td::aot::LoadEpair(bad_output_only.c_str(), &handle), td::FAILED);
  EXPECT_EQ(handle, nullptr);

  std::filesystem::remove(bad_input_only);
  std::filesystem::remove(bad_output_only);
}

TEST(AotRunnerTest, ConcurrentSynchronizeAndUnloadAreSafe) {
  const std::string epair = BuildDeployable("sync_concurrent");
  ASSERT_FALSE(epair.empty());
  td::aot::RunnerHandle handle = nullptr;
  ASSERT_EQ(td::aot::LoadEpair(epair.c_str(), &handle), td::SUCCESS);

  std::atomic<bool> started{false};
  std::atomic<bool> stop{false};
  std::atomic<size_t> ok_count{0};
  std::atomic<size_t> rejected{0};
  std::thread syncer([&]() {
    started.store(true);
    while (!stop.load()) {
      const td::Status status = td::aot::Synchronize(handle, nullptr);
      if (status == td::SUCCESS) {
        ++ok_count;
      } else if (status == td::INVALID_PARAM) {
        ++rejected;
      }
    }
  });
  while (!started.load() || ok_count.load() == 0) {
    std::this_thread::yield();
  }
  for (int i = 0; i < 200; ++i) {
    EXPECT_EQ(td::aot::Synchronize(handle, nullptr), td::SUCCESS);
  }
  td::aot::Unload(handle);
  td::aot::Unload(handle);
  stop.store(true);
  syncer.join();
  EXPECT_GT(ok_count.load(), 0U);
  EXPECT_EQ(td::aot::Synchronize(handle, nullptr), td::INVALID_PARAM);
  std::filesystem::remove(epair);
}

TEST(AotRunnerTest, CApiRunValidatesInputCountAndClearsOutputsOnFailure) {
  const std::string epair = BuildDeployable("c_api_bounds");
  ASSERT_FALSE(epair.empty());
  TdAotRunnerHandle *handle = nullptr;
  ASSERT_EQ(TdAotRunnerLoad(epair.c_str(), &handle), td::SUCCESS);
  ASSERT_NE(handle, nullptr);

  TdAotRunnerInfo info{};
  ASSERT_EQ(TdAotRunnerGetInfo(handle, &info), td::SUCCESS);
  EXPECT_EQ(info.input_count, 1U);
  EXPECT_EQ(info.output_count, 1U);

  float input_buf = 1.0f;
  int64_t dims[1] = {1};
  TdAotTensorDesc input{};
  input.struct_size = sizeof(input);
  input.addr = &input_buf;
  input.size = sizeof(input_buf);
  input.dtype_name = "torch.float32";
  input.dim_count = 1;
  input.dims = dims;
  TdAotTensorDesc output{};

  TdAotRunnerRunConfig mismatched{};
  mismatched.struct_size = sizeof(mismatched);
  mismatched.input_count = 2;
  mismatched.inputs = &input;
  mismatched.output_capacity = 1;
  mismatched.outputs = &output;
  EXPECT_EQ(TdAotRunnerRun(handle, &mismatched), td::INVALID_PARAM);

  mismatched.input_count = uint64_t{1} << 40;
  EXPECT_EQ(TdAotRunnerRun(handle, &mismatched), td::INVALID_PARAM);

  ASSERT_EQ(TdAotRunnerUnload(handle), td::SUCCESS);
  EXPECT_EQ(TdAotRunnerGetInfo(handle, &info), td::INVALID_PARAM);
  std::filesystem::remove(epair);

  const std::string failing_epair = BuildDeployableWithManifest(
      "c_api_run_fail", {{"runner_entry", "runner.so"}, {"build_id", "deadbeef"}}, kRunnerFixtureWithBuildId);
  ASSERT_FALSE(failing_epair.empty());
  handle = nullptr;
  ASSERT_EQ(TdAotRunnerLoad(failing_epair.c_str(), &handle), td::SUCCESS);

  TdAotRunnerRunConfig valid{};
  valid.struct_size = sizeof(valid);
  valid.input_count = 1;
  valid.inputs = &input;
  valid.output_capacity = 1;
  valid.outputs = &output;
  EXPECT_EQ(TdAotRunnerRun(handle, &valid), td::INTERNAL_ERROR);

  float dst = 0.0f;
  EXPECT_EQ(TdAotRunnerCopyOutput(handle, 0, &dst, sizeof(dst)), td::INVALID_PARAM);
  ASSERT_EQ(TdAotRunnerUnload(handle), td::SUCCESS);
  std::filesystem::remove(failing_epair);

  const std::string partial_epair =
      BuildDeployableWithManifest("c_api_partial_dtype", {{"runner_entry", "runner.so"}, {"runtime_api_version", 1}},
                                  kRunnerFixturePartialUnsupportedOutput);
  ASSERT_FALSE(partial_epair.empty());
  handle = nullptr;
  ASSERT_EQ(TdAotRunnerLoad(partial_epair.c_str(), &handle), td::SUCCESS);

  TdAotTensorDesc outputs[2] = {};
  TdAotRunnerRunConfig partial_cfg{};
  partial_cfg.struct_size = sizeof(partial_cfg);
  partial_cfg.input_count = 1;
  partial_cfg.inputs = &input;
  partial_cfg.output_capacity = 2;
  partial_cfg.outputs = outputs;
  EXPECT_EQ(TdAotRunnerRun(handle, &partial_cfg), td::UNIMPLEMENTED);
  EXPECT_EQ(outputs[0].dtype_name, nullptr);
  EXPECT_EQ(outputs[0].dims, nullptr);
  EXPECT_EQ(TdAotRunnerCopyOutput(handle, 0, &dst, sizeof(dst)), td::INVALID_PARAM);
  ASSERT_EQ(TdAotRunnerUnload(handle), td::SUCCESS);
  std::filesystem::remove(partial_epair);
}
