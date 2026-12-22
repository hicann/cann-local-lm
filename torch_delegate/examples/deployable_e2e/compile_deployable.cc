/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstdio>
#include <cstdlib>

#include "torch_delegate/epair_compiler.h"

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <annotated.epair> <deployable.epair>\n", argv[0]);
    return 1;
  }
  td::TdCompileOptions options{};
  options.struct_size = sizeof(options);
  // 示例做精度比对：默认关闭 fp16 降精度（运行时默认值仍为 allow_fp32_to_fp16）。
  const char *precision = std::getenv("TD_PRECISION_MODE");
  options.precision_mode = (precision != nullptr && precision[0] != '\0') ? precision : "force_fp32";
  td::EpairCompiler compiler(&options);
  const td::Status status = compiler.CompileDeployable(argv[1], argv[2]);
  if (status != td::SUCCESS) {
    std::fprintf(stderr, "CompileDeployable failed, status=%lld\n", static_cast<long long>(status));
    return 1;
  }
  std::printf("deployable.epair written to %s\n", argv[2]);
  return 0;
}
