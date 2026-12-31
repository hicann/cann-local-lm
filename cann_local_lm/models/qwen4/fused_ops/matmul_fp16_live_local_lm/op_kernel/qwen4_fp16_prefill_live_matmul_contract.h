// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#ifndef QWEN4_FP16_PREFILL_LIVE_MATMUL_CONTRACT_H
#define QWEN4_FP16_PREFILL_LIVE_MATMUL_CONTRACT_H

#include <cstdint>

namespace qwen4_fp16_prefill_live {
constexpr uint32_t kFractal = 16;
constexpr uint32_t kMTile = 128;
constexpr uint32_t kMDualTile = 96;
constexpr uint32_t kTileK = 64;
constexpr uint32_t kChunkK = 256; // 4 * kTileK per L1 load
constexpr uint32_t kMaxNTile = 256;
constexpr uint32_t kMaxDualN = 320; // split into nA + nB (each <= 160)
constexpr uint32_t kGdnHeads = 32;
constexpr uint32_t kGdnGateN = 2 * kGdnHeads; // 64 (32 decay a + 32 gain b)
} // namespace qwen4_fp16_prefill_live

struct Qwen4Fp16PrefillLiveMatmulTiling {
    uint32_t rows;
    uint32_t k;
    uint32_t n;
    uint32_t reserved;
};
static_assert(sizeof(Qwen4Fp16PrefillLiveMatmulTiling) == 16U, "Tiling struct must be 8-byte aligned");

#endif
