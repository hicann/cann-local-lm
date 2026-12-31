// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once
#include <cstdint>

struct Qwen4PrefillQkvConvSplitPaddedSiluWeightStripesProjectConvTiling {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t groupSize;
    uint32_t cache_input;
    uint32_t norm_qk;
    float q_rms_eps;
    // Bit 0: fuse_z (1 when z_packed_x2/z_bias/z_x2_scale are bound -> compute Z [M, 4096]).
    // Bits 1..3: state_slots (1 or 4, matching state/next_state outer dimension; 0 defaults to 1).
    uint32_t flags;
};
static_assert(sizeof(Qwen4PrefillQkvConvSplitPaddedSiluWeightStripesProjectConvTiling) == 32U,
              "Tiling struct must be 8-byte aligned");
