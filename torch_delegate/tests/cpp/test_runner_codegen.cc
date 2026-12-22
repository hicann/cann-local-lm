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
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unistd.h>

#include <gtest/gtest.h>

#include "backend/epair_archive.h"
#include "backend/parsed_model.h"
#include "codegen/compile_options.h"
#include "codegen/runner_codegen.h"
#include "codegen/runner_compiler.h"
#include "partitioner/epair_partitioner.h"

#ifndef FIXTURES_DIR
#define FIXTURES_DIR "build/tests/cpp/fixtures"
#endif
#ifndef TORCH_DELEGATE_SOURCE_DIR
#define TORCH_DELEGATE_SOURCE_DIR "."
#endif
// 含 CPU 段的 runner.so 需要链接 libtorch：与 aot.py 一致，从编译定义注入的 include / lib 目录取值。
#ifndef TORCH_DELEGATE_TORCH_INCLUDE_DIR
#define TORCH_DELEGATE_TORCH_INCLUDE_DIR ""
#endif
#ifndef TORCH_DELEGATE_TORCH_LIB_DIR
#define TORCH_DELEGATE_TORCH_LIB_DIR ""
#endif

namespace {

struct Generated {
  std::string cpp;
  td::PartitionedGraph graph;
};

Generated Generate(const char *name) {
  const std::string path = std::string(FIXTURES_DIR) + "/" + name;
  auto archive = td::EpairArchive::TryCreate(path.c_str());
  EXPECT_NE(archive, nullptr);
  td::PartitionPolicy policy;
  td::PartitionedGraph graph;
  td::EpairPartitioner::Partition(*archive, policy, graph);
  td::ParsedModel model;
  td::ValidationResult issues;
  EXPECT_EQ(td::EpairPartitioner::LoadModel(*archive, model, issues), td::SUCCESS);

  td::CompileOptions opts;
  opts.header_include_dir = std::string(TORCH_DELEGATE_SOURCE_DIR) + "/csrc/inc/external";
  td::RunnerCodegen codegen(opts);
  std::string cpp;
  EXPECT_EQ(codegen.Emit(graph, model, "0123456789abcdef", cpp), td::SUCCESS);
  return {cpp, graph};
}

bool Contains(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}

// 用系统编译器真实编译生成的 runner（含 libtorch 头文件与链接）。
// 工作目录带 pid：CI 的共享 /tmp 可能残留同名目录，固定路径会被复用；失败时保留源码便于排查。
void ExpectCompiles(const std::string &tag, const std::string &generated_cpp) {
  const std::filesystem::path work =
      std::filesystem::temp_directory_path() / ("td_codegen_" + tag + "_" + std::to_string(::getpid()));
  std::filesystem::remove_all(work);
  std::filesystem::create_directories(work);
  const std::string cpp = (work / "runner.cpp").string();
  const std::string so = (work / "runner.so").string();
  {
    std::ofstream stream(cpp, std::ios::binary);
    stream << generated_cpp;
  }
  td::CompileOptions opts;
  opts.header_include_dir = std::string(TORCH_DELEGATE_SOURCE_DIR) + "/csrc/inc/external";
  opts.torch_include_dir = TORCH_DELEGATE_TORCH_INCLUDE_DIR;
  opts.torch_lib_dir = TORCH_DELEGATE_TORCH_LIB_DIR;
  const td::Status compile_status = td::RunnerCompiler::Compile(cpp, so, opts, /*has_cpu_segment=*/true);
  if (compile_status == td::SUCCESS) {
    std::filesystem::remove_all(work);
  }
  EXPECT_EQ(compile_status, td::SUCCESS) << "runner source: " << cpp;
}

}  // namespace

TEST(RunnerCodegenTest, PureNpuHasNoAtenDependency) {
  const Generated generated = Generate("all_npu.epair");
  EXPECT_TRUE(Contains(generated.cpp, "aclmdlLoadFromFile"));
  EXPECT_TRUE(Contains(generated.cpp, "aclmdlExecuteAsync"));
  EXPECT_TRUE(Contains(generated.cpp, "aclrtSynchronizeStream"));
  EXPECT_TRUE(Contains(generated.cpp, "npu/subgraph_0.om"));
  EXPECT_FALSE(Contains(generated.cpp, "ATen/ATen.h"));
  EXPECT_FALSE(Contains(generated.cpp, ".D2H("));
  EXPECT_FALSE(Contains(generated.cpp, ".H2D("));
}

TEST(RunnerCodegenTest, MixedEmitsCpuCallsAndTransfers) {
  const Generated generated = Generate("mixed.epair");
  EXPECT_TRUE(Contains(generated.cpp, "at::_ops::relu::call"));
  EXPECT_TRUE(Contains(generated.cpp, "ctx->pool.D2H("));
  EXPECT_TRUE(Contains(generated.cpp, "ctx->pool.H2D("));
  EXPECT_TRUE(Contains(generated.cpp, "ATen/ATen.h"));
}

TEST(RunnerCodegenTest, SyncAfterEachDeviceUnit) {
  const Generated generated = Generate("npu_cpu_npu.epair");
  // 每个设备段后恰好一处同步（D2H 辅助函数内部另有一处 stream 同步，不在此计数）。
  size_t count = 0;
  size_t offset = generated.cpp.find("run:sync");
  while (offset != std::string::npos) {
    ++count;
    offset = generated.cpp.find("run:sync", offset + 1);
  }
  EXPECT_EQ(count, 2U);
  EXPECT_TRUE(Contains(generated.cpp, "at::_ops::relu::call"));
}

// 设计 3b：标量实参生成 C++ 字面量，EP JSON 省略的默认参数按 schema 补齐。
TEST(RunnerCodegenTest, CpuScalarsAndOmittedDefaultsAreMaterialized) {
  const Generated generated = Generate("cpu_scalar_args.epair");
  // half_to_float 在 torch 2.9 的 schema 中为 bool? =None，按 schema 默认值物化为 std::nullopt。
  EXPECT_TRUE(Contains(generated.cpp, "at::_ops::softmax_int::call(h_x, int64_t(1), std::nullopt)"));
  // 浮点字面量按 17 位有效数字输出（1e-8 等小量不被截断），简单小数仍是最短往返形式。
  EXPECT_TRUE(Contains(generated.cpp, "at::_ops::add_Tensor::call(h_softmax, h_y, at::Scalar(2.5))"));
  EXPECT_FALSE(Contains(generated.cpp, "aclmdlExecuteAsync"));
}

// 子图输出变量必须在函数作用域声明，后续图输出才能引用（不能藏在 unit 块作用域内）。
TEST(RunnerCodegenTest, SubgraphOutputsAreDeclaredAtFunctionScope) {
  const Generated generated = Generate("annotated_mixed.epair");
  // 参数 p_weight 不是运行期输入：图输入只有 x。
  EXPECT_TRUE(Contains(generated.cpp, "ShareView(*config->inputs[0])"));
  EXPECT_FALSE(Contains(generated.cpp, "config->inputs[1]"));
  const size_t declared = generated.cpp.find("gert::Tensor v_mm;");
  ASSERT_NE(declared, std::string::npos);
  EXPECT_LT(declared, generated.cpp.find("// ---- unit 0"));
  EXPECT_TRUE(Contains(generated.cpp, "aclCreateDataBuffer("));
  EXPECT_TRUE(Contains(generated.cpp, "aclmdlAddDatasetBuffer("));
  EXPECT_FALSE(Contains(generated.cpp, "aclmdlCreateDataBuffer"));
}

TEST(RunnerCodegenTest, NpuUnitKeepsDatasetUntilStreamSynced) {
  const Generated generated = Generate("all_npu.epair");
  // aclmdlExecuteAsync 之后必须先同步 stream，再由守卫析构释放 dataset / dataBuffer。
  const size_t execute = generated.cpp.find("aclmdlExecuteAsync(");
  const size_t sync = generated.cpp.find("aclrtSynchronizeStream(stream)", execute);
  const size_t block_end = generated.cpp.find("\n  }", execute);
  ASSERT_NE(execute, std::string::npos);
  ASSERT_NE(sync, std::string::npos);
  ASSERT_NE(block_end, std::string::npos);
  EXPECT_LT(sync, block_end);
  EXPECT_TRUE(Contains(generated.cpp, "DatasetGuard in_0;"));
  EXPECT_FALSE(Contains(generated.cpp, "g_slot_"));
  EXPECT_FALSE(Contains(generated.cpp, "g_pool;"));
  // 源文件必须排在 -l 之前留给 RunnerCompiler 测试；这里只确认句柄按实例分配。
  EXPECT_TRUE(Contains(generated.cpp, "std::unique_ptr<ModelContext> ctx(new ModelContext(1));"));
}

// auto_functionalized_v2 包装 aten 原地算子：base 张量先 clone 成具名左值（原地调用要求 Tensor& 实参），
// 调用被包装算子后把更新后的 base 绑定为输出。生成代码必须能通过 g++ 编译：此前把 clone() 的右值临时对象
// 直接传入原地算子、以及按返回值个数错位绑定输出，都会导致 runner.so 编译失败。
TEST(RunnerCodegenTest, AutoFunctionalizedV2ClonesBaseIntoLvalueAndCompiles) {
  const Generated generated = Generate("cpu_auto_functionalized.epair");
  EXPECT_TRUE(Contains(generated.cpp, "at::Tensor mut_x = h_x.clone();"));
  EXPECT_TRUE(Contains(generated.cpp, "at::_ops::sigmoid_::call(mut_x)"));
  EXPECT_FALSE(Contains(generated.cpp, "call(h_x.clone()"));
  // 输出位于 JSON outputs 的第 1 项（第 0 项是 as_none），落在 base 槽位：必须绑定到 clone 副本，
  // 不能按 node.outputs 的下标绑到算子返回值。
  EXPECT_TRUE(Contains(generated.cpp, "at::Tensor h_out = mut_x;")) << generated.cpp;
  EXPECT_FALSE(Contains(generated.cpp, "at::Tensor h_out = out_")) << generated.cpp;
  if (std::getenv("ASCEND_HOME_PATH") == nullptr) {
    GTEST_SKIP() << "ASCEND_HOME_PATH is required for RunnerCompiler";
  }
  ExpectCompiles("functionalized", generated.cpp);
}

// 静态 sym int 的两种形态（as_name 查 sym_int_values / as_int 直取）与 torch.export 实际导出的显式
// device / layout / memory_format 实参，须按 schema 形参类型生成可编译、语义正确的字面量。
TEST(RunnerCodegenTest, CpuSegmentSymIntAndMetaArgsEmitTypedLiterals) {
  const Generated generated = Generate("cpu_sym_int_meta_args.epair");
  EXPECT_TRUE(Contains(generated.cpp, "::call({int64_t(4)}, at::kFloat, c10::kStrided, c10::Device(\"cpu\"), false)"))
      << generated.cpp;
  EXPECT_TRUE(Contains(generated.cpp,
                       "::call({int64_t(2), int64_t(4)}, at::kFloat, c10::kStrided, c10::Device(\"cpu\"), "
                       "false)"))
      << generated.cpp;
  EXPECT_TRUE(Contains(generated.cpp, ", c10::MemoryFormat::Contiguous)")) << generated.cpp;
  // 单个静态 sym int（无 as_name）不是张量边：按 SymInt 解析为 Scalar 字面量，而不是当作空名张量。
  EXPECT_TRUE(Contains(
      generated.cpp,
      "::call(at::Scalar(int64_t(0)), at::Scalar(int64_t(4)), at::Scalar(int64_t(1)), at::kFloat, c10::kStrided,"))
      << generated.cpp;
  EXPECT_TRUE(Contains(generated.cpp, "at::_ops::arange_start_step::call(")) << generated.cpp;
  if (std::getenv("ASCEND_HOME_PATH") == nullptr) {
    GTEST_SKIP() << "ASCEND_HOME_PATH is required for RunnerCompiler";
  }
  ExpectCompiles("sym_meta", generated.cpp);
}

// 解析器丢弃 as_none 输出：max.dim 的唯一输出 idx 在 node.outputs 里下标为 0，但 schema 返回位置是 1。
TEST(RunnerCodegenTest, CpuSegmentBindsOutputsBySchemaPosition) {
  const Generated generated = Generate("cpu_multi_output_none.epair");
  EXPECT_TRUE(Contains(generated.cpp, "at::Tensor h_idx = std::get<1>(out_")) << generated.cpp;
  EXPECT_FALSE(Contains(generated.cpp, "std::get<0>(out_")) << generated.cpp;
  if (std::getenv("ASCEND_HOME_PATH") == nullptr) {
    GTEST_SKIP() << "ASCEND_HOME_PATH is required for RunnerCompiler";
  }
  ExpectCompiles("multi_output_none", generated.cpp);
}
