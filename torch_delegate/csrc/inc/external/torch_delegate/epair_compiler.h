/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef TORCH_DELEGATE_EPAIR_COMPILER_H
#define TORCH_DELEGATE_EPAIR_COMPILER_H

#include <cstdint>
#include <memory>

#include "torch_delegate/td_types.h"

namespace td {

// ABI 安全选项：全部 const char*/整型，无 STL 跨边界；nullptr 字段取默认值。
// 扩展规则：只允许在末尾追加字段，读取方按 struct_size 判定字段是否存在。
struct TdCompileOptions {
  uint64_t struct_size = sizeof(TdCompileOptions);  // 默认即当前结构体大小；读取方按 struct_size 判定字段是否存在
  const char *backend = nullptr;                    // 默认 "ge_aot"；可选 "ge_jit"
  const char *model_format = nullptr;    // 默认 "om"；可选 "om2"（仅 ge_aot）
  const char *soc_version = nullptr;     // 默认从当前设备/环境探测
  const char *precision_mode = nullptr;  // 默认 "allow_fp32_to_fp16"
  // JSON 对象，逐键透传 aclgrphBuildInitialize（进程级，仅首次生效）；nullptr/"" 不透传
  const char *global_options_json = nullptr;
  // JSON 对象，逐键透传 aclgrphBuildModel（per-model：input_shape / ge.externalWeight / ge.exec.precision_mode_v2 …）
  const char *build_options_json = nullptr;
  // 非空 → global_options 加 ge.externalWeightDir，产物以 kExternalWeight 条目进 archive；调用方提供可写目录
  const char *external_weight_dir = nullptr;
  // 1 = 不调用 aclgrphBuildInitialize/Finalize（调用方保证 GE 已初始化）；此时不得设置 global_options_json /
  // external_weight_dir（GE 首次生效语义下必然不生效，返回 INVALID_PARAM）
  int32_t reuse_existing_session = 0;
  int32_t keep_intermediates = 0;  // 1 = 保留 runner.cpp 等中间产物（调试）
  int32_t reserved = 0;            // 预留，填 0
  int32_t tail_pad = 0;            // 显式填充，消除尾部 4 字节对齐空洞；填 0
};
static_assert(sizeof(TdCompileOptions) == 80, "TdCompileOptions layout changed; tail padding must stay explicit");

// OM2 能力查询：供调用方在编译开始前决策；返回 false 时 CompileDeployable 对 model_format="om2" 报 UNIMPLEMENTED。
bool IsOm2ArtifactSupported();

// annotated.epair -> deployable.epair 一站式入口。
class EpairCompiler {
 public:
  explicit EpairCompiler(const TdCompileOptions *options);
  ~EpairCompiler();

  // 构造期选项解析结果：C 桥的 Create 据此立即报错，而不是把非法选项推迟到 Compile 才暴露。
  Status InitStatus() const;

  EpairCompiler(const EpairCompiler &) = delete;
  EpairCompiler &operator=(const EpairCompiler &) = delete;

  // 输入 annotated.epair → 输出 deployable.epair。
  // 内部：Partition → GeOfflineSession::Acquire（reuse 时跳过）→ 逐子图 Build 得内存条目
  //       → RunnerCodegen → RunnerCompiler → Package → Release
  // 失败：删除半成品输出文件，返回非 SUCCESS 并 TDLOGE 全链路错误点
  Status CompileDeployable(const char *input_epair, const char *output_epair);

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace td

#endif  // TORCH_DELEGATE_EPAIR_COMPILER_H
