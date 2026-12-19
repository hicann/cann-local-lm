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

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "torch_delegate/epair_model_loader.h"

namespace td {
namespace detail {

// 只保留执行边界的元数据。空形状表示标量，缺失的形状表示归档没有给出可用的声明。
struct TensorSignature {
  ge::AscendString name;
  DataType dtype = ge::DT_UNDEFINED;
  std::optional<gert::Shape> shape;
  std::optional<gert::Shape> max_shape;
};

struct ModelSignature {
  std::vector<TensorSignature> inputs;
  std::vector<TensorSignature> outputs;

  void AddInput(const std::string &name, DataType dtype, const std::vector<int64_t> &dims,
                const std::vector<std::pair<int64_t, int64_t>> &ranges);
  void AddOutput(const std::string &name, DataType dtype, const std::vector<int64_t> *dims);
};

// 编译后采集一次。摘要失败不影响推理，显式查询时才报告错误。
struct CompiledSummary {
  bool is_static = false;
  std::vector<gert::Shape> shapes;
  const char *error = "No successful Compile or CompileAndLoad";
};

}  // namespace detail

class ModelInfo::Impl {
 public:
  detail::ModelSignature signature;
};

}  // namespace td
