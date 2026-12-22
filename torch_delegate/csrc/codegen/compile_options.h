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

namespace td {

// 编译侧选项（内部形态，由 TdCompileOptions 转换而来）。
struct CompileOptions {
  std::string backend = "ge_aot";
  std::string model_format = "om";
  std::string soc_version;
  std::string precision_mode = "allow_fp32_to_fp16";
  bool precision_mode_explicit = false;  // 用户是否显式设置了 precision_mode（否则 build_options 里的精度选项优先）
  std::map<std::string, std::string> global_options;  // 仅进 aclgrphBuildInitialize（进程级，首次生效）
  std::map<std::string, std::string> build_options;   // 仅进 aclgrphBuildModel（per-model）
  std::string external_weight_dir;  // 非空 → global_options["ge.externalWeightDir"]，并启用外置权重收集
  bool reuse_existing_session = false;  // true → 不调用 aclgrphBuildInitialize/Finalize
  bool keep_intermediates = false;
  std::string header_include_dir;  // td_runner_api.h 所在目录
  std::string torch_include_dir;
  std::string torch_lib_dir;
  int cxx11_abi = 1;  // 与 torch_delegate_backend 自身编译取值同源，传给 runner.so 编译命令
};

}  // namespace td
