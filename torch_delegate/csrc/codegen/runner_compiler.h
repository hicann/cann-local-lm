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

#include "codegen/compile_options.h"
#include "torch_delegate/td_types.h"

namespace td {

// runner.cpp -> runner.so（调用系统 C++ 编译器）。
class RunnerCompiler {
 public:
  static Status Compile(const std::string &cpp_path, const std::string &so_path, const CompileOptions &opts,
                        bool has_cpu_segment);

  // 组装 g++ 命令行；TD_RUNNER_CXX 可覆盖编译器。
  static Status BuildCommand(const std::string &cpp_path, const std::string &so_path, const CompileOptions &opts,
                             bool has_cpu_segment, std::string &out_command);
};

}  // namespace td
