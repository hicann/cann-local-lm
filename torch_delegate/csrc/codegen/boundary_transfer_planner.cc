/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <string>

#include "codegen/emitter.h"
#include "common/logging/logging.h"

namespace td {

Status EnsureHost(const ParsedModel &model, const std::string &name, CodeWriter &writer, RunnerState &state) {
  (void)model;
  const auto it = state.vars.find(name);
  if (it == state.vars.end()) {
    TDLOGE("EnsureHost failed: unknown tensor %s", name.c_str());
    return INVALID_PARAM;
  }
  if (!it->second.host_var.empty()) {
    return SUCCESS;
  }
  const std::string id = ToCIdentifier(name);
  it->second.host_var = "h_" + id;
  writer.Line("at::Tensor " + it->second.host_var + " = ctx->pool.D2H(" + it->second.device_var + ", stream);");
  return SUCCESS;
}

Status EnsureDevice(const ParsedModel &model, const std::string &name, CodeWriter &writer, RunnerState &state) {
  (void)model;
  const auto it = state.vars.find(name);
  if (it == state.vars.end()) {
    TDLOGE("EnsureDevice failed: unknown tensor %s", name.c_str());
    return INVALID_PARAM;
  }
  if (!it->second.device_var.empty()) {
    return SUCCESS;
  }
  const std::string id = ToCIdentifier(name);
  it->second.device_var = "v_" + id;
  writer.Line("gert::Tensor " + it->second.device_var + " = ctx->pool.H2D(" + it->second.host_var + ");");
  return SUCCESS;
}

}  // namespace td
