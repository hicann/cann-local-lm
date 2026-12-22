/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef TORCH_DELEGATE_EPAIR_RUNNER_H
#define TORCH_DELEGATE_EPAIR_RUNNER_H

#include <cstddef>
#include <cstdint>

#include <exe_graph/runtime/tensor.h>

#include "torch_delegate/td_types.h"

namespace td {
namespace aot {

using RunnerHandle = void *;

// POD 值语义；backend/model_format 以定长字符串承载，规避跨 ABI 的 STL 生命周期问题。
struct RunnerInfo {
  uint64_t input_count = 0;
  uint64_t output_count = 0;
  char backend[16] = {};
  char model_format[8] = {};
};

struct RunArgs {
  void *stream = nullptr;                // aclrtStream
  const gert::Tensor *inputs = nullptr;  // device 侧，调用方拥有
  size_t input_num = 0;
  gert::Tensor *outputs = nullptr;  // 容量 = GetInfo().output_count
  size_t output_capacity = 0;
  size_t *out_actual_num = nullptr;  // 可为 nullptr
};

// 仅接受 deployable.epair；annotated → INVALID_PARAM。
Status LoadEpair(const char *deployable_epair_path, RunnerHandle *out_runner);
Status GetInfo(RunnerHandle runner, RunnerInfo *out_info);
Status Run(RunnerHandle runner, const RunArgs &args);
Status Synchronize(RunnerHandle runner, void *stream);
void Unload(RunnerHandle runner);

}  // namespace aot
}  // namespace td

#endif  // TORCH_DELEGATE_EPAIR_RUNNER_H
