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

#include <string>

#include "backend/parsed_model.h"
#include "codegen/compile_options.h"
#include "partitioner/partition_types.h"
#include "torch_delegate/td_types.h"

namespace td {

// PartitionedGraph -> runner.cpp（按拓扑序展开为直线代码）。
class RunnerCodegen {
 public:
  explicit RunnerCodegen(const CompileOptions &opts);

  Status Emit(const PartitionedGraph &graph, const ParsedModel &model, const std::string &build_id,
              std::string &out_cpp) const;

 private:
  const CompileOptions &opts_;
};

}  // namespace td
