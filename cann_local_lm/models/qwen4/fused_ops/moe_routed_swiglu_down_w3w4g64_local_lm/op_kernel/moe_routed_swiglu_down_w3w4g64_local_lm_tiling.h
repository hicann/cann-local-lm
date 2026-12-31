// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <cstdint>

namespace moe_routed_w3w4g64_local_lm {

constexpr uint32_t kMaxTokens = 8192U;
constexpr uint32_t kMaxExperts = 256U;
constexpr uint32_t kMaxTopK = 8U;

constexpr uint32_t kHidden = 2048U;
constexpr uint32_t kInner = 512U;
constexpr uint32_t kGateUpCols = 2U * kInner; // 1024
constexpr uint32_t kGroupK = 64U;
constexpr uint32_t kGateGroups = kHidden / kGroupK; // 32 (K=64 blocks)
constexpr uint32_t kDownGroups = kInner / kGroupK;  // 8  (K=64 blocks)

constexpr uint32_t kFractalN = 16U;
constexpr uint32_t kTileN = 256U;
constexpr uint32_t kFracsPerTile = kTileN / kFractalN; // 16
constexpr uint32_t kGateTiles = kGateUpCols / kTileN;  // 4
constexpr uint32_t kDownTiles = kHidden / kTileN;      // 8

constexpr uint32_t kMinWaveRows = 16U;
constexpr uint32_t kWaveRows32 = 32U;
constexpr uint32_t kWaveRows64 = 64U;
constexpr uint32_t kMaxPassWaves = 4U;
constexpr uint32_t kMaxPassRows = kMaxPassWaves * kWaveRows64; // 256
constexpr uint32_t kBucketAlign = 16U;
constexpr uint32_t kRowScaleStrideF32 = 8U;
constexpr uint32_t kB1SlotBytes = 16384U; // 16 KiB (2 x N=256 K=64 W4 tiles)

// Tiling keys:
//   0: S3a standard (gate_up = W3_G64, down = W4_G64)
//   1: S3a/U1 W4    (gate_up = W4_G64, down = W4_G64, zero-unpack)
//   2: S1a W3_G32   (gate_up = W3_G32, down = W3_G32, FP16 scale)
//   3: U1  W3W3_G64 (gate_up = W3_G64, down = W3_G64, FP16 scale)
constexpr uint64_t kTilingKeyW3W4G64 = 0ULL;
constexpr uint64_t kTilingKeyW4W4G64 = 1ULL;
constexpr uint64_t kTilingKeyW3W3G32 = 2ULL;
constexpr uint64_t kTilingKeyW3W3G64 = 3ULL;

// Per-expert tensor extents (bit-exact with pack_sym_w3_w4.py):
constexpr uint32_t kGateLo2Bytes = kGateGroups * (kGateUpCols / kFractalN) * 256U; // 524,288 B
constexpr uint32_t kGateHi1Bytes = kGateGroups * (kGateUpCols / kFractalN) * 128U; // 262,144 B
constexpr uint32_t kGateW4Bytes = kGateGroups * (kGateUpCols / kFractalN) * 512U;  // 1,048,576 B
constexpr uint32_t kGateScaleG64Elems = kGateGroups * kGateUpCols;                 // 32,768 half
constexpr uint32_t kGateScaleG32Elems = 2U * kGateGroups * kGateUpCols;            // 65,536 half

constexpr uint32_t kDownW4Bytes = kDownGroups * (kHidden / kFractalN) * 512U;  // 524,288 B
constexpr uint32_t kDownLo2Bytes = kDownGroups * (kHidden / kFractalN) * 256U; // 262,144 B
constexpr uint32_t kDownHi1Bytes = kDownGroups * (kHidden / kFractalN) * 128U; // 131,072 B
constexpr uint32_t kDownScaleG64Elems = kDownGroups * kHidden;                 // 16,384 half
constexpr uint32_t kDownScaleG32Elems = 2U * kDownGroups * kHidden;            // 32,768 half
constexpr uint64_t kSysWorkspaceReserve = 128ULL;

static_assert(kGateLo2Bytes == 524288U, "gate_up_lo2 expert extent must be 524,288 B");
static_assert(kGateHi1Bytes == 262144U, "gate_up_hi1 expert extent must be 262,144 B");
static_assert(kGateW4Bytes == 1048576U, "gate_up_w4 expert extent must be 1,048,576 B");
static_assert(kDownW4Bytes == 524288U, "down_w4 expert extent must be 524,288 B");
static_assert(kDownLo2Bytes == 262144U, "down_lo2 expert extent must be 262,144 B");
static_assert(kDownHi1Bytes == 131072U, "down_hi1 expert extent must be 131,072 B");

#ifndef MOE_ROUTED_W3W4G64_INLINE
#define MOE_ROUTED_W3W4G64_INLINE inline
#define MOE_ROUTED_W3W4G64_DEFAULT_INLINE
#endif

MOE_ROUTED_W3W4G64_INLINE uint64_t AlignUp(uint64_t x, uint64_t align) { return (x + align - 1ULL) & ~(align - 1ULL); }

struct WorkspaceLayout {
    uint64_t gateA8;             // [m_tokens, 2048] int8
    uint64_t gateAlpha;          // [AlignUp(m_tokens, 16) + 16] half (Wave8KG64Engine TK=0/1/3)
    uint64_t downA8;             // [AlignUp(m_tokens, 16), 512] int8 (spilled only when M_e > 64)
    uint64_t downAlpha;          // [2 * AlignUp(m_tokens, 16)] float (spilled only when M_e > 64)
    uint64_t routeSlots;         // [paddedSlots] uint16
    uint64_t sortedProbs;        // [paddedSlots] float
    uint64_t gateSaveW1;         // [256, 512] half (256 KiB; TK=2 G32)
    uint32_t downGroupRowStride; // AlignUp(m_tokens, 16)
    uint64_t userBytes;
    uint64_t totalBytes;
};

MOE_ROUTED_W3W4G64_INLINE WorkspaceLayout MakeWorkspaceLayout(uint32_t m_tokens, uint32_t num_experts, uint32_t top_k)
{
    WorkspaceLayout w{};
    const uint64_t m = static_cast<uint64_t>(m_tokens);
    const uint64_t mAligned16 = AlignUp(m, 16ULL);
    const uint64_t paddedSlots = m * static_cast<uint64_t>(top_k) +
                                 static_cast<uint64_t>(num_experts) * static_cast<uint64_t>(kBucketAlign);
    uint64_t cur = 0ULL;
    w.gateA8 = cur;
    cur = AlignUp(cur + m * static_cast<uint64_t>(kHidden), 32ULL);
    w.gateAlpha = cur;
    cur = AlignUp(cur + (mAligned16 + 16ULL) * 2ULL, 32ULL);
    w.downA8 = cur;
    cur = AlignUp(cur + 2ULL * mAligned16 * 256ULL, 32ULL);
    w.downAlpha = cur;
    cur = AlignUp(cur + 2ULL * mAligned16 * 4ULL, 32ULL);
    w.routeSlots = cur;
    cur = AlignUp(cur + paddedSlots * 2ULL, 32ULL);
    w.sortedProbs = cur;
    cur = AlignUp(cur + paddedSlots * 4ULL, 32ULL);
    w.gateSaveW1 = cur;
    cur = AlignUp(cur + static_cast<uint64_t>(kMaxPassRows) * kInner * 2ULL, 32ULL);
    w.downGroupRowStride = static_cast<uint32_t>(mAligned16);
    w.userBytes = cur;
    w.totalBytes = cur + kSysWorkspaceReserve;
    return w;
}

#ifdef MOE_ROUTED_W3W4G64_DEFAULT_INLINE
#undef MOE_ROUTED_W3W4G64_DEFAULT_INLINE
#undef MOE_ROUTED_W3W4G64_INLINE
#endif

} // namespace moe_routed_w3w4g64_local_lm

struct MoeRoutedSwigluDownW3w4g64LocalLMTiling {
    uint32_t m_tokens;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t prob_is_fp16;
    uint32_t has_last_live_row;
    uint32_t has_shared;
    uint64_t workspace_bytes;
};

static_assert(sizeof(MoeRoutedSwigluDownW3w4g64LocalLMTiling) == 32U, "Tiling struct must be 32 bytes");
static_assert(sizeof(MoeRoutedSwigluDownW3w4g64LocalLMTiling) % 8U == 0U, "Tiling struct must be 8-byte aligned");
