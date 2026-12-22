/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License in the specific language governing permissions and limitations under the License.
 */

// 全链路 stub 测试：CompileDeployable 生成真实 runner.so（经 g++ 编译）后，由 td::aot dlopen 并驱动执行，
// 覆盖 aclmdl 加载 / dataset 组装与释放 / 流同步 / CPU 段 ATen 调用 / 边界传输的生成代码。

#include <ATen/ATen.h>
#include <acl/acl_rt.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#include <gtest/gtest.h>

#include "backend/epair_archive.h"
#include "cann_stub/cann_stub_control.h"
#include "common/cann_version.h"
#include "common/epair_archive_constants.h"
#include "common/epair_archive_reader.h"
#include "ge_stub/ge_compiler_stub_control.h"
#include "torch_delegate/epair_compiler.h"
#include "torch_delegate/epair_runner.h"

#ifndef FIXTURES_DIR
#define FIXTURES_DIR "build/tests/cpp/fixtures"
#endif
#ifndef TORCH_DELEGATE_TORCH_INCLUDE_DIR
#define TORCH_DELEGATE_TORCH_INCLUDE_DIR ""
#endif
#ifndef TORCH_DELEGATE_TORCH_LIB_DIR
#define TORCH_DELEGATE_TORCH_LIB_DIR ""
#endif

namespace {

std::string Fixture(const char *name) {
  return std::string(FIXTURES_DIR) + "/" + name;
}

std::string TempPath(const std::string &name) {
  return (std::filesystem::temp_directory_path() / (name + "_" + std::to_string(::getpid()) + ".epair")).string();
}

// 与 aot.py 一致：含 CPU 段的 runner 需要链接 libtorch，编译期从环境变量取 torch 的 include / lib 目录。
void ExportTorchDirs() {
  ::setenv("TORCH_DELEGATE_TORCH_INCLUDE_DIR", TORCH_DELEGATE_TORCH_INCLUDE_DIR, 1);
  ::setenv("TORCH_DELEGATE_TORCH_LIB_DIR", TORCH_DELEGATE_TORCH_LIB_DIR, 1);
}

gert::Tensor MakeDeviceTensor(void *addr, size_t bytes, const std::vector<int64_t> &shape,
                              gert::TensorPlacement placement = gert::kOnDeviceHbm) {
  gert::StorageShape storage;
  for (const int64_t dim : shape) {
    storage.MutableOriginShape().AppendDim(dim);
    storage.MutableStorageShape().AppendDim(dim);
  }
  gert::Tensor tensor;
  tensor.GetShape() = storage;
  tensor.SetDataType(ge::DT_FLOAT);
  tensor.MutableFormat() = gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, {});
  tensor.SetData(gert::TensorData(addr, nullptr, bytes, placement));
  return tensor;
}

// CompileDeployable -> deployable.epair（真实 g++ 编译 runner.so，GE 编译走 stub）。
std::string Compile(const char *fixture, const char *tag) {
  const std::string output = TempPath("td_e2e_" + std::string(tag));
  std::filesystem::remove(output);
  td::TdCompileOptions options{};
  options.struct_size = sizeof(options);
  td::EpairCompiler compiler(&options);
  EXPECT_EQ(compiler.CompileDeployable(Fixture(fixture).c_str(), output.c_str()), td::SUCCESS);
  return output;
}

td::aot::RunnerHandle Load(const std::string &path) {
  td::aot::RunnerHandle handle = nullptr;
  EXPECT_EQ(td::aot::LoadEpair(path.c_str(), &handle), td::SUCCESS);
  return handle;
}

class DeployableE2eStubTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (std::getenv("ASCEND_HOME_PATH") == nullptr) {
      GTEST_SKIP() << "ASCEND_HOME_PATH is required for RunnerCompiler";
    }
    cann_stub::Reset();
    // 宿主（如 torch_npu）在使用前已 aclrtSetDevice：线程拥有默认 context，runner 在 Create 时捕获它。
    ASSERT_EQ(aclrtSetDevice(0), ACL_SUCCESS);
    cann_stub::SetModelIoSize(256);
    td::stub::GeCompilerStub::Instance().Reset();
    td::stub::GeCompilerStub::Instance().SetModelBytes({0x4f, 0x4d, 0x42, 0x59, 0x54, 0x45, 0x53});
    ExportTorchDirs();
  }

  void TearDown() override {
    // 模型 / desc / dataset / data buffer / 设备内存台账必须清零（cann_stub 泄漏断言）。
    EXPECT_EQ(aclrtResetDevice(0), ACL_SUCCESS);
    EXPECT_EQ(cann_stub::LiveModelCount(), 0U);
    EXPECT_EQ(cann_stub::LiveDescCount(), 0U);
    EXPECT_EQ(cann_stub::LiveDatasetCount(), 0U);
    EXPECT_EQ(cann_stub::LiveDataBufferCount(), 0U);
    EXPECT_EQ(cann_stub::LiveAllocCount(), 0U);
    EXPECT_EQ(td::stub::GeCompilerStub::Instance().FinalizeCount(),
              td::stub::GeCompilerStub::Instance().InitializeCount());
    td::stub::GeCompilerStub::Instance().Reset();
    cann_stub::Reset();
  }
};

}  // namespace

TEST_F(DeployableE2eStubTest, PureNpuRunnerLoadsModelAndExecutesWithZeroCopyInputs) {
  const std::string path = Compile("annotated_mm_add.epair", "pure_npu");
  ASSERT_FALSE(path.empty());
  // 纯 NPU 模型：只有 1 个运行期输入 x（p_weight / b_bias 已固化为 Const 进 OM），1 个输出 add。
  td::EpairArchiveReader reader(path);
  const std::string manifest = reader.ReadRecord(td::epair_spec::kAnnotatedManifestJson).AsString();
  EXPECT_NE(manifest.find("\"input_count\":1"), std::string::npos) << manifest;
  EXPECT_NE(manifest.find("\"cann_build_version\":\"" + td::internal::CannVersion() + "\""), std::string::npos);
  EXPECT_NE(manifest.find("\"td_build_version\""), std::string::npos);

  td::aot::RunnerHandle handle = Load(path);
  ASSERT_NE(handle, nullptr);
  td::aot::RunnerInfo info{};
  ASSERT_EQ(td::aot::GetInfo(handle, &info), td::SUCCESS);
  EXPECT_EQ(info.input_count, 1U);
  EXPECT_EQ(info.output_count, 1U);
  EXPECT_STREQ(info.backend, "ge_aot");

  void *input = nullptr;
  // 输入形状与模型一致（annotated_mm_add 为 3x3 / 36 字节），不再用 {4,4} 蒙混 stub。
  ASSERT_EQ(aclrtMalloc(&input, 36, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
  gert::Tensor input_tensor = MakeDeviceTensor(input, 36, {3, 3});
  gert::Tensor output;
  td::aot::RunArgs args;
  args.stream = nullptr;
  args.inputs = &input_tensor;
  args.input_num = 1;
  args.outputs = &output;
  args.output_capacity = 1;
  ASSERT_EQ(td::aot::Run(handle, args), td::SUCCESS);
  EXPECT_EQ(cann_stub::ExecuteCount(), 1U);
  // 输入零拷贝：dataset 里有 1 个输入 buffer，输出 1 个 buffer，大小来自 aclmdlGetOutputSizeByIndex。
  EXPECT_EQ(cann_stub::LastExecuteBufferCounts(), (std::pair<size_t, size_t>{1, 1}));
  ASSERT_NE(output.GetAddr(), nullptr);
  // 输出 add 为 3x3 float：对外 Tensor 以逻辑字节数为准（ACL buffer 的 256 字节含补齐）。
  EXPECT_EQ(output.GetSize(), 36U);
  // 执行后 dataset / data buffer 立即释放；设备内存只剩本轮回写输出，下一轮 Run 开头回收。
  EXPECT_EQ(cann_stub::LiveDatasetCount(), 0U);
  EXPECT_EQ(cann_stub::LiveDataBufferCount(), 0U);
  // 测试自身的输入 1 块 + 本轮输出 1 块。
  EXPECT_EQ(cann_stub::LiveAllocCount(), 2U);
  ASSERT_EQ(td::aot::Run(handle, args), td::SUCCESS);
  EXPECT_EQ(cann_stub::LiveAllocCount(), 2U);
  EXPECT_EQ(cann_stub::ExecuteCount(), 2U);

  td::aot::Unload(handle);
  EXPECT_EQ(cann_stub::LiveModelCount(), 0U);
  EXPECT_EQ(cann_stub::LiveAllocCount(), 1U);
  aclrtFree(input);
  EXPECT_EQ(cann_stub::LiveAllocCount(), 0U);
  std::filesystem::remove(path);
}

TEST_F(DeployableE2eStubTest, MixedRunnerExecutesCpuSegmentAndBoundaryTransfer) {
  const std::string path = Compile("annotated_mixed.epair", "mixed");
  ASSERT_FALSE(path.empty());
  td::aot::RunnerHandle handle = Load(path);
  ASSERT_NE(handle, nullptr);
  td::aot::RunnerInfo info{};
  ASSERT_EQ(td::aot::GetInfo(handle, &info), td::SUCCESS);

  // 图结构：mm(x, p_weight)[NPU 段] -> relu(mm)[CPU 段]，运行期输入只有 x（3x3，36 字节）。
  // stub 以"直通执行"把 NPU 段输入原样写进其输出，于是 CPU 段拿到的是 x，图输出应等于 relu(x)。
  ASSERT_EQ(info.input_count, 1U);
  ASSERT_EQ(info.output_count, 1U);
  at::Tensor x = at::arange(9, at::TensorOptions().dtype(at::kFloat)).reshape({3, 3}) - 4.0f;
  std::vector<void *> buffers(info.input_count, nullptr);
  std::vector<gert::Tensor> inputs;
  inputs.resize(info.input_count);
  for (uint64_t i = 0; i < info.input_count; ++i) {
    ASSERT_EQ(aclrtMalloc(&buffers[i], 36, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    std::memcpy(buffers[i], x.data_ptr(), 36);
    inputs[i] = MakeDeviceTensor(buffers[i], 36, {3, 3});
  }
  std::vector<gert::Tensor> outputs;
  outputs.resize(info.output_count);
  td::aot::RunArgs args;
  args.stream = nullptr;
  args.inputs = inputs.data();
  args.input_num = inputs.size();
  args.outputs = outputs.data();
  args.output_capacity = outputs.size();
  cann_stub::SetExecutePassthrough(true);
  // 生成代码路径：aclmdlExecuteAsync(NPU 段) -> D2H -> at::_ops(CPU 段) -> H2D -> 图输出。
  ASSERT_EQ(td::aot::Run(handle, args), td::SUCCESS);
  EXPECT_EQ(cann_stub::ExecuteCount(), 1U);
  ASSERT_NE(outputs[0].GetAddr(), nullptr);
  // 边界传输（D2H / H2D）与 CPU 段结果逐元素正确：输出 = relu(直通后的 x)。
  at::Tensor expected = at::relu(x);
  at::Tensor actual = at::empty({3, 3}, expected.options());
  std::memcpy(actual.data_ptr(), outputs[0].GetAddr(), 36);
  EXPECT_TRUE(at::allclose(actual, expected, /*rtol=*/1e-5, /*atol=*/1e-6))
      << "expected=" << expected << " actual=" << actual;
  td::aot::Unload(handle);
  for (void *buffer : buffers) {
    aclrtFree(buffer);
  }
  std::filesystem::remove(path);
}

TEST_F(DeployableE2eStubTest, ExecuteFailureIsReportedAsRunFailure) {
  const std::string path = Compile("annotated_mm_add.epair", "exec_fail");
  ASSERT_FALSE(path.empty());
  td::aot::RunnerHandle handle = nullptr;
  ASSERT_EQ(td::aot::LoadEpair(path.c_str(), &handle), td::SUCCESS);
  void *input = nullptr;
  ASSERT_EQ(aclrtMalloc(&input, 36, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
  gert::Tensor input_tensor = MakeDeviceTensor(input, 36, {3, 3});
  gert::Tensor output;
  td::aot::RunArgs args;
  args.inputs = &input_tensor;
  args.input_num = 1;
  args.outputs = &output;
  args.output_capacity = 1;
  cann_stub::SetExecuteStatus(ACL_ERROR_FAILURE);
  // runner 以 Report(..., 3) 报告执行失败，td::aot::Run 透传该错误码（与 td::Status::INTERNAL_ERROR 同值）。
  EXPECT_EQ(td::aot::Run(handle, args), td::INTERNAL_ERROR);
  td::aot::Unload(handle);
  aclrtFree(input);
  std::filesystem::remove(path);
  EXPECT_EQ(cann_stub::LiveAllocCount(), 0U);
  EXPECT_EQ(cann_stub::LiveModelCount(), 0U);
}

// 纯 CPU 模型 + 标量实参：stub 的 device 内存即 host 内存，可写入已知输入并与 ATen eager 结果逐元素比对。
TEST_F(DeployableE2eStubTest, CpuSegmentScalarsAndDefaultsMatchAtenEager) {
  const std::string path = Compile("cpu_scalar_args.epair", "cpu_scalar");
  ASSERT_FALSE(path.empty());
  td::aot::RunnerHandle handle = Load(path);
  ASSERT_NE(handle, nullptr);
  td::aot::RunnerInfo info{};
  ASSERT_EQ(td::aot::GetInfo(handle, &info), td::SUCCESS);
  ASSERT_EQ(info.input_count, 2U);
  ASSERT_EQ(info.output_count, 1U);

  at::Tensor x = at::arange(16, at::TensorOptions().dtype(at::kFloat)).reshape({4, 4}) / 8.0f;
  at::Tensor y = at::full({4, 4}, 0.5, at::TensorOptions().dtype(at::kFloat));
  std::vector<void *> buffers(2, nullptr);
  std::vector<gert::Tensor> inputs;
  inputs.resize(2);
  for (size_t i = 0; i < 2; ++i) {
    ASSERT_EQ(aclrtMalloc(&buffers[i], 64, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    std::memcpy(buffers[i], (i == 0 ? x : y).data_ptr(), 64);
    inputs[i] = MakeDeviceTensor(buffers[i], 64, {4, 4});
  }
  std::vector<gert::Tensor> outputs;
  outputs.resize(1);
  td::aot::RunArgs args;
  args.inputs = inputs.data();
  args.input_num = inputs.size();
  args.outputs = outputs.data();
  args.output_capacity = outputs.size();
  ASSERT_EQ(td::aot::Run(handle, args), td::SUCCESS);
  // softmax(x, dim=1) + alpha * y，其中 half_to_float 取 schema 默认值 False、alpha 来自 as_float。
  at::Tensor expected = at::softmax(x, 1).add(y, /*alpha=*/2.5);
  at::Tensor actual = at::empty({4, 4}, expected.options());
  std::memcpy(actual.data_ptr(), outputs[0].GetAddr(), 64);
  EXPECT_TRUE(at::allclose(actual, expected, /*rtol=*/1e-5, /*atol=*/1e-6))
      << "expected=" << expected << " actual=" << actual;
  td::aot::Unload(handle);
  for (void *buffer : buffers) {
    aclrtFree(buffer);
  }
  std::filesystem::remove(path);
}

// auto_functionalized_v2(aten.sigmoid_) 的纯 CPU 模型：原地算子的更新值经 clone 副本绑定到输出，结果等于 sigmoid(x)。
TEST_F(DeployableE2eStubTest, AutoFunctionalizedInPlaceOpMatchesAtenEager) {
  const std::string path = Compile("cpu_auto_functionalized.epair", "cpu_functionalized");
  ASSERT_FALSE(path.empty());
  td::aot::RunnerHandle handle = Load(path);
  ASSERT_NE(handle, nullptr);
  td::aot::RunnerInfo info{};
  ASSERT_EQ(td::aot::GetInfo(handle, &info), td::SUCCESS);
  ASSERT_EQ(info.input_count, 1U);
  ASSERT_EQ(info.output_count, 1U);

  at::Tensor x = at::arange(16, at::TensorOptions().dtype(at::kFloat)).reshape({4, 4}) / 8.0f - 1.0f;
  void *buffer = nullptr;
  ASSERT_EQ(aclrtMalloc(&buffer, 64, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
  std::memcpy(buffer, x.data_ptr(), 64);
  gert::Tensor input = MakeDeviceTensor(buffer, 64, {4, 4});
  gert::Tensor output;
  td::aot::RunArgs args;
  args.stream = nullptr;
  args.inputs = &input;
  args.input_num = 1;
  args.outputs = &output;
  args.output_capacity = 1;
  ASSERT_EQ(td::aot::Run(handle, args), td::SUCCESS);
  at::Tensor expected = at::sigmoid(x);
  at::Tensor actual = at::empty({4, 4}, expected.options());
  std::memcpy(actual.data_ptr(), output.GetAddr(), 64);
  EXPECT_TRUE(at::allclose(actual, expected, /*rtol=*/1e-5, /*atol=*/1e-6))
      << "expected=" << expected << " actual=" << actual;
  td::aot::Unload(handle);
  aclrtFree(buffer);
  EXPECT_EQ(cann_stub::LiveAllocCount(), 0U);
  std::filesystem::remove(path);
}

// ACL context 绑定：Create 捕获当前线程的 context；宿主尚未 aclrtSetDevice（没有 context）时明确报错，
// 而不是等到 aclmdlLoadFromFile 才因 context 缺失失败。
TEST_F(DeployableE2eStubTest, CreateRequiresACurrentContext) {
  const std::string path = Compile("annotated_mm_add.epair", "no_context");
  ASSERT_EQ(aclrtResetDevice(0), ACL_SUCCESS);  // 当前线程没有 context
  td::aot::RunnerHandle handle = reinterpret_cast<td::aot::RunnerHandle>(0x1);
  EXPECT_NE(td::aot::LoadEpair(path.c_str(), &handle), td::SUCCESS);
  EXPECT_EQ(handle, nullptr);
  EXPECT_EQ(cann_stub::LiveModelCount(), 0U);
  EXPECT_EQ(cann_stub::LiveAllocCount(), 0U);
  ASSERT_EQ(aclrtSetDevice(0), ACL_SUCCESS);
  std::filesystem::remove(path);
}

// 跨线程 / 多 context：Run 在与 Create 不同的线程、且该线程 context 不同时，仍在 Create 捕获的 context 下执行，
// 返回后线程原先的 context 保持不变。
TEST_F(DeployableE2eStubTest, RunBindsTheContextCapturedAtCreate) {
  const std::string path = Compile("annotated_mm_add.epair", "ctx_bind");
  td::aot::RunnerHandle handle = Load(path);
  ASSERT_NE(handle, nullptr);
  aclrtContext captured = nullptr;
  ASSERT_EQ(aclrtGetCurrentContext(&captured), ACL_SUCCESS);

  void *input = nullptr;
  ASSERT_EQ(aclrtMalloc(&input, 36, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
  gert::Tensor input_tensor = MakeDeviceTensor(input, 36, {3, 3});
  gert::Tensor output;
  td::aot::RunArgs args;
  args.stream = nullptr;
  args.inputs = &input_tensor;
  args.input_num = 1;
  args.outputs = &output;
  args.output_capacity = 1;

  int other_context = 0;
  td::Status run_status = td::FAILED;
  aclrtContext after_run = nullptr;
  std::thread worker([&] {
    ASSERT_EQ(aclrtSetCurrentContext(&other_context), ACL_SUCCESS);  // 该线程持有另一个 context
    run_status = td::aot::Run(handle, args);
    (void)aclrtGetCurrentContext(&after_run);
  });
  worker.join();
  EXPECT_EQ(run_status, td::SUCCESS);
  EXPECT_EQ(cann_stub::ExecuteCount(), 1U);
  EXPECT_EQ(cann_stub::LastExecuteContext(), captured);  // 执行发生在捕获的 context 下
  EXPECT_EQ(after_run, &other_context);                  // 线程原 context 已恢复

  td::aot::Unload(handle);
  EXPECT_EQ(cann_stub::LiveModelCount(), 0U);
  aclrtFree(input);
  EXPECT_EQ(cann_stub::LiveAllocCount(), 0U);
  std::filesystem::remove(path);
}

// dtype 实参走 Export 枚举（LONG=5），tiny float 实参（1e-8）不能被截断成 0：结果与 ATen eager 逐元素一致。
TEST_F(DeployableE2eStubTest, CpuSegmentDtypeAndTinyFloatArgsMatchAtenEager) {
  const std::string path = Compile("cpu_dtype_eps_args.epair", "cpu_dtype_eps");
  ASSERT_FALSE(path.empty());
  td::aot::RunnerHandle handle = Load(path);
  ASSERT_NE(handle, nullptr);
  td::aot::RunnerInfo info{};
  ASSERT_EQ(td::aot::GetInfo(handle, &info), td::SUCCESS);
  ASSERT_EQ(info.input_count, 1U);
  ASSERT_EQ(info.output_count, 2U);

  at::Tensor x = at::arange(16, at::TensorOptions().dtype(at::kFloat)).reshape({4, 4}) / 8.0f - 1.0f;
  void *buffer = nullptr;
  ASSERT_EQ(aclrtMalloc(&buffer, 64, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
  std::memcpy(buffer, x.data_ptr(), 64);
  std::vector<gert::Tensor> inputs;
  inputs.resize(1);
  inputs[0] = MakeDeviceTensor(buffer, 64, {4, 4});
  std::vector<gert::Tensor> outputs;
  outputs.resize(2);
  td::aot::RunArgs args;
  args.inputs = inputs.data();
  args.input_num = 1;
  args.outputs = outputs.data();
  args.output_capacity = 2;
  ASSERT_EQ(td::aot::Run(handle, args), td::SUCCESS);

  // copy_1 = x.to(int64)；lrelu_1 = leaky_relu(x, 1e-8)。
  at::Tensor expected_copy = x.to(at::kLong);
  at::Tensor actual_copy = at::empty({4, 4}, expected_copy.options());
  ASSERT_GE(outputs[0].GetSize(), static_cast<size_t>(actual_copy.numel() * actual_copy.element_size()));
  std::memcpy(actual_copy.data_ptr(), outputs[0].GetAddr(),
              static_cast<size_t>(actual_copy.numel() * actual_copy.element_size()));
  EXPECT_TRUE(at::equal(actual_copy, expected_copy)) << "expected=" << expected_copy << " actual=" << actual_copy;

  at::Tensor expected_lrelu = at::leaky_relu(x, 1e-8);
  at::Tensor actual_lrelu = at::empty({4, 4}, expected_lrelu.options());
  std::memcpy(actual_lrelu.data_ptr(), outputs[1].GetAddr(), 64);
  EXPECT_TRUE(at::allclose(actual_lrelu, expected_lrelu, /*rtol=*/1e-5, /*atol=*/1e-8))
      << "expected=" << expected_lrelu << " actual=" << actual_lrelu;
  td::aot::Unload(handle);
  aclrtFree(buffer);
  std::filesystem::remove(path);
}

// CPU 段产出非连续视图（transpose）作为图输出：H2D 必须先 contiguous，否则输出字节错乱。
TEST_F(DeployableE2eStubTest, NonContiguousCpuOutputIsCopiedContiguously) {
  const std::string path = Compile("cpu_noncontig_output.epair", "cpu_noncontig");
  ASSERT_FALSE(path.empty());
  td::aot::RunnerHandle handle = Load(path);
  ASSERT_NE(handle, nullptr);
  at::Tensor x = at::arange(16, at::TensorOptions().dtype(at::kFloat)).reshape({4, 4});
  void *buffer = nullptr;
  ASSERT_EQ(aclrtMalloc(&buffer, 64, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
  std::memcpy(buffer, x.data_ptr(), 64);
  std::vector<gert::Tensor> inputs;
  inputs.resize(1);
  inputs[0] = MakeDeviceTensor(buffer, 64, {4, 4});
  std::vector<gert::Tensor> outputs;
  outputs.resize(1);
  td::aot::RunArgs args;
  args.inputs = inputs.data();
  args.input_num = 1;
  args.outputs = outputs.data();
  args.output_capacity = 1;
  ASSERT_EQ(td::aot::Run(handle, args), td::SUCCESS);
  at::Tensor actual = at::empty({4, 4}, x.options());
  std::memcpy(actual.data_ptr(), outputs[0].GetAddr(), 64);
  EXPECT_TRUE(at::equal(actual, x.t())) << "expected=" << x.t() << " actual=" << actual;
  td::aot::Unload(handle);
  aclrtFree(buffer);
  std::filesystem::remove(path);
}

// 静态 sym int（as_name / as_int）与显式 device / layout / memory_format 实参：无输入的纯 CPU 图，输出与 eager 一致。
TEST_F(DeployableE2eStubTest, CpuSegmentSymIntAndMetaArgsMatchAtenEager) {
  const std::string path = Compile("cpu_sym_int_meta_args.epair", "cpu_sym_meta");
  ASSERT_FALSE(path.empty());
  td::aot::RunnerHandle handle = Load(path);
  ASSERT_NE(handle, nullptr);
  td::aot::RunnerInfo info{};
  ASSERT_EQ(td::aot::GetInfo(handle, &info), td::SUCCESS);
  ASSERT_EQ(info.input_count, 0U);
  ASSERT_EQ(info.output_count, 1U);

  std::vector<gert::Tensor> outputs;
  outputs.resize(1);
  td::aot::RunArgs args;
  args.inputs = nullptr;
  args.input_num = 0;
  args.outputs = outputs.data();
  args.output_capacity = 1;
  ASSERT_EQ(td::aot::Run(handle, args), td::SUCCESS);

  // zeros([2, 4]) + ones([4]) + arange(0, 4, 1)：arange 的三个 Scalar 形参都是单个静态 sym int（无 as_name）。
  at::Tensor actual = at::empty({2, 4}, at::TensorOptions().dtype(at::kFloat));
  ASSERT_GE(outputs[0].GetSize(), 32U);
  std::memcpy(actual.data_ptr(), outputs[0].GetAddr(), 32);
  const at::Tensor expected = at::ones({2, 4}, actual.options()) + at::arange(4, actual.options());
  EXPECT_TRUE(at::equal(actual, expected)) << "expected=" << expected << " actual=" << actual;

  td::aot::Unload(handle);
  EXPECT_EQ(cann_stub::LiveAllocCount(), 0U);
  std::filesystem::remove(path);
}

// 流同步失败属于 Run 失败路径：本轮分配的输出显存必须立即回收，不能留到下一次 Run / Destroy。
TEST_F(DeployableE2eStubTest, StreamSyncFailureRecoversDeviceMemory) {
  const std::string path = Compile("annotated_mm_add.epair", "sync_fail");
  ASSERT_FALSE(path.empty());
  td::aot::RunnerHandle handle = Load(path);
  ASSERT_NE(handle, nullptr);
  void *input = nullptr;
  ASSERT_EQ(aclrtMalloc(&input, 36, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
  gert::Tensor input_tensor = MakeDeviceTensor(input, 36, {3, 3});
  gert::Tensor output;
  td::aot::RunArgs args;
  args.inputs = &input_tensor;
  args.input_num = 1;
  args.outputs = &output;
  args.output_capacity = 1;
  cann_stub::SetNextSyncError(ACL_ERROR_FAILURE);
  // runner 以 Report(..., 3) 报告同步失败，td::aot::Run 透传该错误码（与 td::Status::INTERNAL_ERROR 同值）。
  EXPECT_EQ(td::aot::Run(handle, args), td::INTERNAL_ERROR);
  EXPECT_EQ(cann_stub::LiveAllocCount(), 1U);  // 只剩用例自己的输入，runner 本轮的输出显存已回收

  td::aot::Unload(handle);
  aclrtFree(input);
  std::filesystem::remove(path);
  EXPECT_EQ(cann_stub::LiveAllocCount(), 0U);
  EXPECT_EQ(cann_stub::LiveModelCount(), 0U);
}

// 输入必须是 device 内存且容量不小于 shape×dtype：host 内存或容量不足都在参数校验阶段被拒绝。
TEST_F(DeployableE2eStubTest, RunRejectsHostPlacementOrUndersizedInput) {
  const std::string path = Compile("annotated_mm_add.epair", "bad_input");
  ASSERT_FALSE(path.empty());
  td::aot::RunnerHandle handle = Load(path);
  ASSERT_NE(handle, nullptr);
  void *input = nullptr;
  ASSERT_EQ(aclrtMalloc(&input, 36, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
  gert::Tensor output;
  td::aot::RunArgs args;
  args.input_num = 1;
  args.outputs = &output;
  args.output_capacity = 1;

  gert::Tensor host_tensor = MakeDeviceTensor(input, 36, {3, 3}, gert::kOnHost);
  args.inputs = &host_tensor;
  EXPECT_EQ(td::aot::Run(handle, args), td::INVALID_PARAM);

  gert::Tensor small_tensor = MakeDeviceTensor(input, 4, {3, 3});
  args.inputs = &small_tensor;
  EXPECT_EQ(td::aot::Run(handle, args), td::INVALID_PARAM);

  // 校验失败不占设备内存，实例随后用合法输入仍可正常执行。
  EXPECT_EQ(cann_stub::LiveAllocCount(), 1U);
  gert::Tensor input_tensor = MakeDeviceTensor(input, 36, {3, 3});
  args.inputs = &input_tensor;
  EXPECT_EQ(td::aot::Run(handle, args), td::SUCCESS);

  td::aot::Unload(handle);
  aclrtFree(input);
  std::filesystem::remove(path);
  EXPECT_EQ(cann_stub::LiveAllocCount(), 0U);
}
