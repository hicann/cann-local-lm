// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "kernel_operator.h"
#include "qwen4_qsa_prefill_contract.h"
#include "qsa_index_top_k_prefill_tiling.h"
#include "qwen4_qsa_fast2048.h"
#include "qwen4_qsa_long_stream.h"

using namespace AscendC;

template <pipe_t Src, pipe_t Dst, event_t Ev0, event_t Ev1>
__aicore__ inline void SetFlagSlot(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(Src, Dst, Ev0);
    } else {
        set_flag(Src, Dst, Ev1);
    }
}

template <pipe_t Src, pipe_t Dst, event_t Ev0, event_t Ev1>
__aicore__ inline void WaitFlagSlot(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(Src, Dst, Ev0);
    } else {
        wait_flag(Src, Dst, Ev1);
    }
}
using namespace qwen4_qsa;

namespace {
namespace V = AscendC::MicroAPI;
constexpr uint32_t ROWS = 64U;
constexpr uint32_t WORD_BITS = GROUPS_PER_WORD;

// Read GM control scalar through MTE2 DataCopyPad into UB (never bare GM .GetValue()).
// Uses raw wait_flag with compile-time literal EVENT_ID0 so BiSheng emits immediate WAIT_FLAGI.
__aicore__ inline int32_t ReadControlScalarI32(GM_ADDR addr)
{
    LocalMemAllocator<Hardware::UB> ub;
    auto buf = ub.Alloc<int32_t>(8U);
    GlobalTensor<int32_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(addr), 1U);
    DataCopyExtParams copyParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0};
    DataCopyPad(buf, gm, copyParams, padParams);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    const int32_t val = buf.GetValue(0);
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID0);
    return val;
}

// Scan valid_tokens[0..liveRows-1] via MTE2 DMA chunks into UB to determine global max complete groups.
__aicore__ inline uint32_t ScanMaxCompleteGroups(GM_ADDR counts, uint32_t planRows, uint32_t planGroups,
                                                 uint32_t liveRows)
{
    constexpr uint32_t kChunk = 1024U;
    LocalMemAllocator<Hardware::UB> ub;
    auto chunkUb = ub.Alloc<int32_t>(kChunk);
    __ubuf__ int32_t* p = reinterpret_cast<__ubuf__ int32_t*>(chunkUb.GetPhyAddr());
    GlobalTensor<int32_t> validGm;
    validGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(counts), planRows);

    uint32_t maxComp = 0U;
    for (uint32_t base = 0U; base < liveRows; base += kChunk) {
        const uint32_t remPlan = planRows - base;
        const uint32_t copyLen = (remPlan < kChunk) ? remPlan : kChunk;
        const uint32_t remLive = liveRows - base;
        const uint32_t activeLen = (remLive < copyLen) ? remLive : copyLen;
        if (base > 0U) {
            set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        }
        DataCopy(chunkUb, validGm[base], copyLen);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        for (uint32_t i = 0U; i < activeLen; ++i) {
            const int32_t tok = p[i];
            if (tok > 0) {
                const uint32_t grp = static_cast<uint32_t>(tok) / GROUP_TOKENS;
                const uint32_t comp = (grp < planGroups) ? grp : planGroups;
                if (comp > maxComp) {
                    maxComp = comp;
                }
            }
        }
    }
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID0);
    return maxComp;
}

__aicore__ inline void WritePrefixesCompact(GlobalTensor<uint16_t> out16, LocalTensor<int32_t> visible,
                                            LocalTensor<int32_t> bits, uint32_t activeRows)
{
    static_assert(GROUP_BUDGET == 512U);
    auto outBuf = bits.ReinterpretCast<uint16_t>();
    for (uint32_t r = 0U; r < activeRows; r += 2U) {
        const uint32_t slot = (r / 2U) & 1U;
        if (r >= 4U) {
            WaitFlagSlot<PIPE_MTE3, PIPE_V, EVENT_ID0, EVENT_ID1>(slot);
        }
        auto dst = outBuf[slot * (2U * GROUP_BUDGET)];
        auto* p = reinterpret_cast<__ubuf__ uint16_t*>(dst.GetPhyAddr());
        const uint32_t pairCount = (r + 2U <= activeRows) ? 2U : 1U;
        const uint32_t a = static_cast<uint32_t>(visible.GetValue(r));
        VF_CALL<qwen4_qsa_fast2048::FillPrefixCompactVF>(p, a);
        if (pairCount == 2U) {
            const uint32_t b = static_cast<uint32_t>(visible.GetValue(r + 1U));
            VF_CALL<qwen4_qsa_fast2048::FillPrefixCompactVF>(p + GROUP_BUDGET, b);
        }
        SetFlagSlot<PIPE_V, PIPE_MTE3, EVENT_ID0, EVENT_ID1>(slot);
        WaitFlagSlot<PIPE_V, PIPE_MTE3, EVENT_ID0, EVENT_ID1>(slot);
        DataCopy(out16[static_cast<uint64_t>(r) * GROUP_BUDGET], dst, pairCount * GROUP_BUDGET);
        if (r + 4U < activeRows) {
            SetFlagSlot<PIPE_MTE3, PIPE_V, EVENT_ID0, EVENT_ID1>(slot);
        }
    }
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
}

__aicore__ inline void WritePrefixes(GlobalTensor<int32_t> out, LocalTensor<int32_t> visible, LocalTensor<int32_t> bits,
                                     uint32_t words, uint32_t activeWords, uint32_t activeRows)
{
    static_assert(GROUP_BUDGET == 512U);
    Duplicate(bits, int32_t{0}, 4U * activeWords);
    PipeBarrier<PIPE_V>();
    const DataCopyParams trimmedCopy{2U, static_cast<uint16_t>(activeWords / 8U), 0U,
                                     static_cast<uint16_t>((words - activeWords) / 8U)};
    for (uint32_t r = 0U; r < activeRows; r += 2U) {
        const uint32_t slot = r % 4U;
        if (r >= 4U) {
            WaitFlagSlot<PIPE_MTE3, PIPE_V, EVENT_ID0, EVENT_ID1>(slot);
        }
        auto dst = bits[slot * activeWords];
        auto* p = reinterpret_cast<__ubuf__ uint8_t*>(dst.GetPhyAddr());
        const uint32_t pairCount = (r + 2U <= activeRows) ? 2U : 1U;
        uint32_t a = static_cast<uint32_t>(visible.GetValue(r));
        uint32_t b = (pairCount == 2U) ? static_cast<uint32_t>(visible.GetValue(r + 1U)) : 0U;
        const uint32_t step = activeWords * sizeof(int32_t);
        __VEC_SCOPE__
        {
            auto a0 = V::UpdateMask<uint8_t>(a);
            auto a1 = V::UpdateMask<uint8_t>(a);
            auto b0 = V::UpdateMask<uint8_t>(b);
            auto b1 = V::UpdateMask<uint8_t>(b);
            V::StoreAlign<uint8_t>(p, a0);
            V::StoreAlign<uint8_t>(p + 32, a1);
            V::StoreAlign<uint8_t>(p + step, b0);
            V::StoreAlign<uint8_t>(p + step + 32, b1);
        }
        SetFlagSlot<PIPE_V, PIPE_MTE3, EVENT_ID0, EVENT_ID1>(slot);
        WaitFlagSlot<PIPE_V, PIPE_MTE3, EVENT_ID0, EVENT_ID1>(slot);
        if (pairCount == 2U && activeWords < words) {
            DataCopy(out[static_cast<uint64_t>(r) * words], dst, trimmedCopy);
        } else {
            DataCopy(out[static_cast<uint64_t>(r) * words], dst, pairCount * activeWords);
        }
        if (r + 4U < activeRows) {
            SetFlagSlot<PIPE_MTE3, PIPE_V, EVENT_ID0, EVENT_ID1>(slot);
        }
    }
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
}

// Ultra-fast dense-only path when maxCompleteGlobal <= 512 (zero Cube work, zero K loads).
__attribute__((noinline)) __aicore__ inline void RunDenseOnly(GM_ADDR counts, GM_ADDR output,
                                                              const QsaIndexTopKPrefillTilingData& plan,
                                                              uint32_t liveRows, uint32_t maxCompleteGlobal)
{
    const bool compactIds = (plan.compactIds != 0U);
    const uint32_t words = plan.groups / WORD_BITS;
    const uint32_t rawActiveW = ((maxCompleteGlobal + 32U + 255U) / 256U) * 8U;
    const uint32_t activeWords = (rawActiveW < 16U) ? 16U : ((rawActiveW > words) ? words : rawActiveW);

    LocalMemAllocator<Hardware::UB> ub;
    auto visible = ub.Alloc<int32_t>(ROWS);
    const uint32_t bitsInts = (4U * activeWords > 1024U) ? (4U * activeWords) : 1024U;
    auto bits = ub.Alloc<int32_t>(bitsInts);

    GlobalTensor<int32_t> valid, out;
    GlobalTensor<uint16_t> out16;
    valid.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(counts), plan.rows);
    out.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(output), static_cast<uint64_t>(plan.rows) * words);
    out16.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(output), static_cast<uint64_t>(plan.rows) * GROUP_BUDGET);

    for (uint32_t batch = 0U; batch < liveRows; batch += ROWS) {
        const uint32_t remaining = liveRows - batch;
        const uint32_t remPlan = plan.rows - batch;
        const uint32_t ready = (remPlan < ROWS) ? remPlan : ROWS;
        const uint32_t activeBatch = (remaining < ready) ? remaining : ready;
        DataCopy(visible, valid[batch], ready);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        for (uint32_t r = 0U; r < activeBatch; ++r) {
            const int32_t tokens = visible.GetValue(r);
            const uint32_t groups = (tokens > 0) ? (static_cast<uint32_t>(tokens) / GROUP_TOKENS) : 0U;
            const uint32_t count = (groups < plan.groups) ? groups : plan.groups;
            visible.SetValue(r, static_cast<int32_t>(count));
        }
        if (compactIds) {
            WritePrefixesCompact(out16[static_cast<uint64_t>(batch) * GROUP_BUDGET], visible, bits, activeBatch);
        } else {
            WritePrefixes(out[static_cast<uint64_t>(batch) * words], visible, bits, words, activeWords, activeBatch);
        }
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

__aicore__ inline void Run(GM_ADDR q, GM_ADDR k, GM_ADDR counts, GM_ADDR output,
                           const QsaIndexTopKPrefillTilingData& plan, uint32_t liveRows, uint32_t maxCompleteGlobal)
{
    if (maxCompleteGlobal <= GROUP_BUDGET) {
        RunDenseOnly(counts, output, plan, liveRows, maxCompleteGlobal);
        return;
    }
    if (maxCompleteGlobal <= qwen4_qsa_fast2048::kMaxPools) {
        qwen4_qsa_fast2048::RunFast2048(q, k, counts, output, plan, liveRows, maxCompleteGlobal);
        return;
    }
    qwen4_qsa_stream::RunLongStream(q, k, counts, output, plan, liveRows, maxCompleteGlobal);
}
} // namespace
