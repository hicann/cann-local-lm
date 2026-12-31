// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <cstdint>

namespace qwen4_qsa {
constexpr uint32_t kIndexHeads = 4;
constexpr uint32_t kIndexWidth = 128;
constexpr uint32_t kIndexQueryTile = 16;
constexpr uint32_t kRotaryWidth = 64;
constexpr uint32_t kGroupTokens = 4;
constexpr uint32_t kGroupsPerWord = 32;
constexpr uint32_t kGroupBudget = 512;
constexpr uint32_t kTokenBudget = kGroupBudget * kGroupTokens;
constexpr uint32_t kSlots = 2056;
constexpr uint32_t kQueryHeads = 16;
constexpr uint32_t kKvHeads = 2;
constexpr uint32_t kHeadWidth = 256;
constexpr uint32_t kGqaHeads = kQueryHeads / kKvHeads;
constexpr uint32_t kCubeSlots = 2112;
constexpr uint32_t kPackedQkSmall = 32;
constexpr uint32_t kPackedQkWide = 128;
constexpr uint32_t kCountStride = 8;
constexpr float kCubeProbabilityScale = 64.0f;
constexpr uint32_t kMaxContext = 262144;
constexpr uint32_t kMaxRows = 8192;
constexpr uint32_t kKeyTile = 128;
constexpr uint32_t kKeySegment = 32;
constexpr uint32_t INDEX_HEADS = kIndexHeads;
constexpr uint32_t INDEX_WIDTH = kIndexWidth;
constexpr uint32_t ROTARY_WIDTH = kRotaryWidth;
constexpr uint32_t GROUP_TOKENS = kGroupTokens;
constexpr uint32_t GROUPS_PER_WORD = kGroupsPerWord;
constexpr uint32_t GROUP_BUDGET = kGroupBudget;
constexpr uint32_t TOKEN_BUDGET = kTokenBudget;
constexpr uint32_t SLOTS = kSlots;
constexpr uint32_t QUERY_HEADS = kQueryHeads;
constexpr uint32_t KV_HEADS = kKvHeads;
constexpr uint32_t HEAD_WIDTH = kHeadWidth;
constexpr uint32_t MAX_CONTEXT = kMaxContext;
constexpr uint32_t MAX_ROWS = kMaxRows;
} // namespace qwen4_qsa

struct Qwen4QsaSelectTiling {
    uint32_t rows;
    uint32_t groups;
};

struct Qwen4QsaAttentionTiling {
    uint32_t rows;
    uint32_t capacity;
};

struct Qwen4QsaCompressTiling {
    uint32_t rows;
    uint32_t groups;
    float epsilon;
    uint32_t reserved;
};

struct Qwen4QsaPrepareTiling {
    uint32_t rows;
    uint32_t indexStride;
    float epsilon;
    uint32_t reserved;
};

struct Qwen4QsaAppendTiling {
    uint32_t rows;
    uint32_t capacity;
    uint32_t groups;
    uint32_t patchGroups;
};

struct Qwen4QsaIndexAppendTiling {
    uint32_t rows;
    uint32_t groups;
};

struct Qwen4QsaGateTiling {
    uint32_t elements;
    uint32_t reserved;
};

struct Qwen4QsaGatherTiling {
    uint32_t batches;
    uint32_t capacity;
};

struct Qwen4QsaIndexedValueTiling {
    uint32_t batches;
    uint32_t capacity;
    int32_t mergeGap;
    uint32_t reserved;
};

struct Qwen4QsaGatherV16Tiling {
    uint32_t batches;
    uint32_t capacity;
    uint32_t grouped;
    uint32_t reserved;
};

struct Qwen4QsaK8ScoresTiling {
    uint32_t batches;
    uint32_t capacity;
    uint32_t coalesced;
    uint32_t columns;
    uint32_t fused_nz;
    uint32_t reserved;
};

struct Qwen4QsaPackedKScoresTiling {
    uint32_t batches;
    uint32_t columns;
    uint32_t doubleBuffer;
    uint32_t reserved;
};

struct Qwen4QsaNormalizeTiling {
    uint32_t batches;
    uint32_t reserved;
};

struct Qwen4QsaMaskTiling {
    uint32_t rows;
    uint32_t pad_idle_rows;
};
