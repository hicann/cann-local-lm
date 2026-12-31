// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <cstdint>

struct MtpDualRmsNormMatmulTiling {
    uint32_t totalRows;
    float epsilon;
    uint32_t hasLastLiveRow;
    uint32_t rowOffset;
    uint32_t panelRows;
    uint32_t hasPreviousResidual;
    uint32_t hasShiftMode;
    uint32_t reserved;
};
static_assert(sizeof(MtpDualRmsNormMatmulTiling) == 32U, "Tiling struct must be 8-byte aligned");
