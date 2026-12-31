// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <cstdint>

namespace qwen4_hc {
inline constexpr uint32_t kHidden = 2048;
inline constexpr uint32_t kStreams = 4;
inline constexpr uint32_t kResidual = kHidden * kStreams;
inline constexpr uint32_t kRank = 256;
inline constexpr uint32_t kGateStride = 16;
inline constexpr uint32_t kCombinedStride = kRank + kGateStride;
inline constexpr uint32_t kMaxRows = 8192;
inline constexpr uint32_t kUpTileColumns = 128;
inline constexpr uint32_t kUpPipelineColumns = 64;
inline constexpr uint32_t kUpPackingPipelined = 2;
inline constexpr uint32_t kUpWeightFractal = 16;
inline constexpr uint32_t kUpMixPanel = 256;
inline constexpr uint32_t kUpMixResidentPanel = 1024;
inline constexpr uint32_t kDownTileColumns = 128;
inline constexpr uint32_t kDownFirstTileInner = 256;
inline constexpr uint32_t kDownSecondTileInner = 128;
inline constexpr uint32_t MAX_ROWS = kMaxRows;
inline constexpr uint32_t STREAMS = kStreams;
inline constexpr uint32_t HIDDEN_WIDTH = kHidden;
inline constexpr uint32_t WIDE_WIDTH = kResidual;
inline constexpr uint32_t RANK = kRank;
inline constexpr uint32_t MATRIX_WIDTH = kStreams * kStreams;
inline constexpr uint32_t GATE_WIDTH = kStreams;
inline constexpr uint32_t SHARED_EXPERT_WIDTH = 512;
inline constexpr uint32_t LANES = 64;
} // namespace qwen4_hc

struct Qwen4HcTiling {
    uint32_t rows;
    float epsilon;
    uint32_t fp32Mix;
    uint32_t reserved;
};
static_assert(sizeof(Qwen4HcTiling) == 16U, "Qwen4HcTiling must be 8-byte aligned");

struct Qwen4HcProjectionTiling {
    uint32_t rows;
    uint32_t stride;
};

struct Qwen4HcUpTiling {
    uint32_t rows;
    uint32_t packedWeights;
};

struct Qwen4HcUpMixTiling {
    uint32_t rows;
    uint32_t stride;
    uint32_t activationPanel;
    uint32_t reserved;
};

struct Qwen4HcFusedDecodeTiling {
    uint32_t rows;
    uint32_t upPacked;
    float epsilon;
    uint32_t reserved;
};

struct Qwen4MoeRouterGateTiling {
    uint32_t rows;
    uint32_t applySharedSigmoid;
};
