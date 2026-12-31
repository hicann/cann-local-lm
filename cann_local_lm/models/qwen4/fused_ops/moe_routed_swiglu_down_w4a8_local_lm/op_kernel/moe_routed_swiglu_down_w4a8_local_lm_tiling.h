// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <cstdint>

namespace moe_routed_w4a8_local_lm {

constexpr uint32_t kMaxTokens = 8192U;
constexpr uint32_t kMaxExperts = 256U;
constexpr uint32_t kMaxTopK = 8U;

constexpr uint32_t kHidden = 2048U;
constexpr uint32_t kInner = 512U;
constexpr uint32_t kGateUpCols = 2U * kInner;
constexpr uint32_t kGroupK = 128U;
constexpr uint32_t kGateGroups = kHidden / kGroupK; // 16
constexpr uint32_t kDownGroups = kInner / kGroupK;  // 4

constexpr uint32_t kMinWaveRows = 16U;
constexpr uint32_t kWaveRows32 = 32U;
constexpr uint32_t kWaveRows64 = 64U;
constexpr uint32_t kMaxWaveRows = 128U;
constexpr uint32_t kBucketAlign = 16U;

// Per-expert tensor extents matching PR#2's zero-copy shared W4A8 G128 FRACTAL_Z weight layout:
//   gate_up_w:     [E, 1024, 1024] int8   -> [g(16), k_half(2), arm(2), n16(32), 16, 32] (1,048,576 B/expert)
//   gate_up_scale: [E, 16, 1024]   float  -> [g(16), arm(2), col512(512)]                (   65,536 B/expert)
//   down_w:        [E, 2048, 256]  int8   -> [g(4), k_half(2), n512(4), n16(32), 16, 32] (  524,288 B/expert)
//   down_scale:    [E, 4, 2048]    float  -> [g(4), col2048(2048)]                       (   32,768 B/expert)
constexpr uint32_t kNativeHalfPanelBytes = kInner * kGroupK / 4U; // 16,384 B (N=512 x K=64 W4)
constexpr uint32_t kNativeSlotBytes = 2U * kNativeHalfPanelBytes; // 32,768 B (N=512 x K=128 W4)
constexpr uint32_t kHalfN256SlotBytes = 16384U;                   // 16,384 B (N=256 x K=128 W4)
constexpr uint32_t kQuarterN128SlotBytes = 8192U;                 //  8,192 B (N=128 x K=128 W4)
constexpr uint32_t kGateBytes = kHidden * kInner;                 // 1,048,576 B
constexpr uint32_t kDownBytes = kHidden * kInner / 2U;            //   524,288 B
constexpr uint32_t kGateScales = kGateGroups * kGateUpCols;       // 16,384 floats
constexpr uint32_t kDownScales = kDownGroups * kHidden;           //  8,192 floats
constexpr uint32_t kGateScaleBytes = kGateScales * sizeof(float); // 65,536 B
constexpr uint32_t kDownScaleBytes = kDownScales * sizeof(float); // 32,768 B
constexpr uint32_t kRowScaleStrideF32 = 8U;                       // 32B-aligned per-row scale stride
constexpr uint64_t kSysWorkspaceReserve = 128ULL;

static_assert(kGateBytes == 1048576U, "gate_up_w expert extent must be 1,048,576 B");
static_assert(kDownBytes == 524288U, "down_w expert extent must be 524,288 B");
static_assert(kGateScaleBytes == 65536U, "gate_up_scale expert extent must be 65,536 B");
static_assert(kDownScaleBytes == 32768U, "down_scale expert extent must be 32,768 B");

#ifndef MOE_ROUTED_W4A8_INLINE
#define MOE_ROUTED_W4A8_INLINE inline
#define MOE_ROUTED_W4A8_DEFAULT_INLINE
#endif

MOE_ROUTED_W4A8_INLINE uint64_t AlignUp(uint64_t x, uint64_t align) { return (x + align - 1ULL) & ~(align - 1ULL); }

struct WorkspaceLayout {
    uint64_t gateA8;             // [m_tokens, 2048] int8
    uint64_t gateAlpha;          // [m_tokens, 8] float (or [AlignUp(m_tokens, 16)] half in streaming mode)
    uint64_t downA8;             // [AlignUp(m_tokens, 16), 512] int8 (spilled only when M_e > 64)
    uint64_t downAlpha;          // [2 * AlignUp(m_tokens, 16)] float (spilled only when M_e > 64)
    uint64_t routeSlots;         // [paddedSlots] uint16
    uint64_t sortedProbs;        // [paddedSlots] float
    uint32_t downGroupRowStride; // AlignUp(m_tokens, 16)
    uint64_t userBytes;
    uint64_t totalBytes;
};

MOE_ROUTED_W4A8_INLINE WorkspaceLayout MakeWorkspaceLayout(uint32_t m_tokens, uint32_t num_experts, uint32_t top_k)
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
    cur = AlignUp(cur + m * static_cast<uint64_t>(kRowScaleStrideF32) * 4ULL, 32ULL);
    w.downA8 = cur;
    cur = AlignUp(cur + 2ULL * mAligned16 * 256ULL, 32ULL);
    w.downAlpha = cur;
    cur = AlignUp(cur + 2ULL * mAligned16 * 4ULL, 32ULL);
    w.routeSlots = cur;
    cur = AlignUp(cur + paddedSlots * 2ULL, 32ULL);
    w.sortedProbs = cur;
    cur = AlignUp(cur + paddedSlots * 4ULL, 32ULL);
    w.downGroupRowStride = static_cast<uint32_t>(mAligned16);
    w.userBytes = cur;
    w.totalBytes = cur + kSysWorkspaceReserve;
    return w;
}

#ifdef MOE_ROUTED_W4A8_DEFAULT_INLINE
#undef MOE_ROUTED_W4A8_DEFAULT_INLINE
#undef MOE_ROUTED_W4A8_INLINE
#endif

} // namespace moe_routed_w4a8_local_lm

struct MoeRoutedSwigluDownW4a8LocalLMTiling {
    uint32_t m_tokens;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t prob_is_fp16;
    uint32_t has_last_live_row;
    uint32_t has_shared;
    uint64_t workspace_bytes;
};

static_assert(sizeof(MoeRoutedSwigluDownW4a8LocalLMTiling) == 32U, "Tiling struct must be 32 bytes");
static_assert(sizeof(MoeRoutedSwigluDownW4a8LocalLMTiling) % 8U == 0U, "Tiling struct must be 8-byte aligned");
