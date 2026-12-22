/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "codegen/emitter_factory.h"

#include "codegen/cpu_segment_emitter.h"
#include "codegen/ge_aot_om1_emitter.h"
#include "common/logging/logging.h"

namespace td {

Status EmitterFactory::CreateDevice(const CompileOptions &opts, std::unique_ptr<IUnitEmitter> &out) {
  if (opts.backend == "ge_aot") {
    if (opts.model_format == "om") {
      out = std::make_unique<GeAotOm1Emitter>();
      return SUCCESS;
    }
    TDLOGE("EmitterFactory: model_format '%s' is not available (requires GE OM2 codegen)", opts.model_format.c_str());
    return UNIMPLEMENTED;
  }
  TDLOGE("EmitterFactory: backend '%s' is not implemented in this version", opts.backend.c_str());
  return UNIMPLEMENTED;
}

Status EmitterFactory::CreateCpu(std::unique_ptr<IUnitEmitter> &out) {
  out = std::make_unique<CpuSegmentEmitter>();
  return SUCCESS;
}

}  // namespace td
