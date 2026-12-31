// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "tiling/platform/platform_ascendc.h"

namespace qwen4_host {

inline bool ValidatePlatformCoreNum(gert::TilingContext* context, uint32_t& coreNum)
{
    if (context == nullptr) {
        OP_LOGE("Qwen4LocalLM", "tiling context is nullptr");
        return false;
    }
    auto* platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        OP_LOGE(context, "platformInfo is nullptr");
        return false;
    }
    coreNum = platform_ascendc::PlatformAscendC(platformInfo).GetCoreNumAiv();
    if (coreNum == 0U) {
        OP_LOGE(context, "aiv coreNum must be > 0");
        return false;
    }
    return true;
}

} // namespace qwen4_host
