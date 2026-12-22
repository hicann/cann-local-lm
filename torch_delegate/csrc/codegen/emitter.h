/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include <map>
#include <string>

#include "backend/model_types.h"
#include "backend/parsed_model.h"
#include "codegen/code_writer.h"
#include "codegen/compile_options.h"
#include "partitioner/partition_types.h"
#include "torch_delegate/td_types.h"

namespace td {

// 一个张量在生成代码里的两侧变量：device 侧 gert::Tensor 与 host 侧 at::Tensor 各一个槽位，
// 为空表示该侧尚未物化。同一张量先后被 CPU 段和 NPU 段消费时两侧变量都保留、按需复用，
// 既不会在同一作用域重复定义变量，也避免多余的 D2H/H2D 拷贝。
struct RunnerVar {
  std::string device_var;
  std::string host_var;
};

using TensorVarMap = std::map<std::string, RunnerVar>;

struct EmitContext {
  const CompileOptions &opts;
  const ParsedModel &model;
  const ExecutionUnit &unit;
  size_t slot_index = 0;  // NPU 子图在 runner 实例 ModelContext::slots 中的下标
};

struct RunnerState {
  TensorVarMap vars;
  bool has_cpu_segment = false;
  std::string build_id;
};

class IUnitEmitter {
 public:
  virtual ~IUnitEmitter() = default;
  virtual Status Emit(const EmitContext &ctx, CodeWriter &writer, RunnerState &state) = 0;
};

// 工具函数（实现于 emit_utils.cc）。
// 转为合法 C++ 标识符；原始名不是合法标识符时追加稳定哈希后缀，避免 "a.b" 与 "a_b" 这类有损替换相互碰撞。
std::string ToCIdentifier(const std::string &name);
// PT2 dtype -> ge::DataType 字面量；不支持的 dtype 返回空串，调用方须报错而不是回退为 FLOAT。
std::string GeDtypeLiteral(int64_t pt2_dtype);
std::string ShapeLiteral(const std::vector<int64_t> &sizes);
std::string AtenCallName(const std::string &target);
std::string TensorVarName(const std::string &name);

// 边界传输（实现于 boundary_transfer_planner.cc）。
Status EnsureHost(const ParsedModel &model, const std::string &name, CodeWriter &writer, RunnerState &state);
Status EnsureDevice(const ParsedModel &model, const std::string &name, CodeWriter &writer, RunnerState &state);

// 流同步（实现于 sync_emitter.cc）。
void EmitStreamSync(CodeWriter &writer, int unit_index);

}  // namespace td
