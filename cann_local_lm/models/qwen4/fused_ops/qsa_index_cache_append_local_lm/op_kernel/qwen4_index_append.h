// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "qwen4_hc_common.h"

namespace qwen4_index_append {
using namespace AscendC;
using namespace qwen4_qsa;
using qwen4_hc::Fence;
using qwen4_hc::HalfTensor;
namespace V = AscendC::MicroAPI;
constexpr uint32_t kCopyElements = 4096;
constexpr uint32_t kIoAlign = 8;
constexpr uint32_t kLanesI32 = 64;

__aicore__ inline void Copy(GlobalTensor<half> dest, GlobalTensor<half> source, uint32_t elements,
                            LocalTensor<half> work)
{
    for (uint32_t i = 0; i < elements; i += kCopyElements) {
        const uint32_t size = elements - i < kCopyElements ? elements - i : kCopyElements;
        DataCopy(work, source[static_cast<uint64_t>(i)], size);
        Fence<HardEvent::MTE2_MTE3>();
        DataCopy(dest[static_cast<uint64_t>(i)], work, size);
        Fence<HardEvent::MTE3_MTE2>();
    }
    Fence<HardEvent::MTE3_S>();
}
struct Window {
    uint32_t live;
    uint32_t end;
};

template <typename Plan>
__aicore__ inline Window Append(GM_ADDR update, GM_ADDR history, GM_ADDR extent, GM_ADDR lastLiveRow, GM_ADDR valid,
                                GM_ADDR kvRange, GM_ADDR length, const Plan& plan)
{
    GlobalTensor<int32_t> control, validOut, rangeOut;
    GlobalTensor<int64_t> lengthOut;
    control.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(extent), 2);
    validOut.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(valid), plan.rows);
    rangeOut.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(kvRange), 3);
    lengthOut.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(length), 1);
    int32_t rawPrefix = 0;
    int32_t rawRequested = 0;
    int32_t lastIdx = -1;
    const bool readLast = (plan.hasLastLive != 0U) && (lastLiveRow != nullptr);
    {
        LocalMemAllocator<Hardware::UB> scalarUb;
        auto ctlUb = scalarUb.Alloc<int32_t>(8U);
        auto liveUb = scalarUb.Alloc<int32_t>(8U);
        const DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0};
        DataCopyPad(ctlUb, control, DataCopyExtParams{1U, 2U * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U},
                    padParams);
        if (readLast) {
            GlobalTensor<int32_t> liveRowGm;
            liveRowGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lastLiveRow), 1U);
            DataCopyPad(liveUb, liveRowGm, DataCopyExtParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U},
                        padParams);
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        rawPrefix = ctlUb.GetValue(0);
        rawRequested = ctlUb.GetValue(1);
        if (readLast) {
            lastIdx = liveUb.GetValue(0);
        }
    }
    const uint32_t capacity = plan.groups * kGroupTokens;
    const bool legal = (rawPrefix >= 0) && (rawRequested >= 0) && (static_cast<uint32_t>(rawPrefix) <= capacity) &&
                       (static_cast<uint32_t>(rawRequested) <= plan.rows) &&
                       (static_cast<uint32_t>(rawRequested) <= capacity - static_cast<uint32_t>(rawPrefix));
    const uint32_t begin = legal ? static_cast<uint32_t>(rawPrefix) : 0U;
    uint32_t live = legal ? static_cast<uint32_t>(rawRequested) : 0U;
    if (legal && readLast) {
        if (lastIdx < 0) {
            live = 0U;
        } else {
            const uint32_t cap = (static_cast<uint32_t>(lastIdx) < plan.rows) ? (static_cast<uint32_t>(lastIdx) + 1U) :
                                                                                plan.rows;
            if (live > cap) {
                live = cap;
            }
        }
    }
    const uint32_t end = begin + live;
    const uint32_t oldGroups = begin / kGroupTokens;
    const uint32_t freshGroups = end / kGroupTokens - oldGroups;
    const uint32_t coreId = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t coreCount = static_cast<uint32_t>(GetBlockNum());

    LocalMemAllocator<Hardware::UB> alloc;
    auto work = alloc.Alloc<half>(kCopyElements);
    auto counts = alloc.Alloc<int32_t>(kMaxRows);
    auto range = alloc.Alloc<int32_t>(kIoAlign);
    auto finalLength = alloc.Alloc<int64_t>(4);
    auto dst = HalfTensor(history, static_cast<uint64_t>(plan.groups) * kIndexWidth);
    if (freshGroups > 0U && coreId < freshGroups) {
        const uint32_t perCore = (freshGroups + coreCount - 1U) / coreCount;
        const uint32_t gStart = coreId * perCore;
        if (gStart < freshGroups) {
            const uint32_t gCount = (freshGroups - gStart < perCore) ? (freshGroups - gStart) : perCore;
            auto fresh = HalfTensor(
                update, static_cast<uint64_t>((plan.rows + kGroupTokens - 1U) / kGroupTokens) * kIndexWidth);
            Copy(dst[static_cast<uint64_t>(oldGroups + gStart) * kIndexWidth],
                 fresh[static_cast<uint64_t>(gStart) * kIndexWidth], gCount * kIndexWidth, work);
        }
    }
    if (coreId != 0U) {
        return {live, end};
    }

    auto* cntPtr = reinterpret_cast<__ubuf__ int32_t*>(counts.GetPhyAddr());
    const uint16_t steps = static_cast<uint16_t>((plan.rows + kLanesI32 - 1U) / kLanesI32);
    __VEC_SCOPE__
    {
        auto all = V::CreateMask<int32_t>();
        V::RegTensor<int32_t> idx, baseV, liveV, zeroV, vals;
        V::MaskReg active;
        V::Arange(idx, int32_t{0});
        V::Duplicate(baseV, static_cast<int32_t>(begin + 1U), all);
        V::Duplicate(liveV, static_cast<int32_t>(live), all);
        V::Duplicate(zeroV, int32_t{0}, all);
        for (uint16_t step = 0; step < steps; ++step) {
            V::Compare<int32_t, CMPMODE::LT>(active, idx, liveV, all);
            V::Add(vals, idx, baseV, all);
            V::Select(vals, vals, zeroV, active);
            V::DataCopy(cntPtr + step * kLanesI32, vals, all);
            V::Adds(idx, idx, static_cast<int32_t>(kLanesI32), all);
        }
    }
    range.SetValue(0, static_cast<int32_t>(begin));
    range.SetValue(1, static_cast<int32_t>(end));
    range.SetValue(2, 0);
    finalLength.SetValue(0, static_cast<int64_t>(end));
    Fence<HardEvent::V_MTE3>();
    Fence<HardEvent::S_MTE3>();
    const uint32_t aligned = plan.rows / kIoAlign * kIoAlign;
    if (aligned)
        DataCopy(validOut, counts, aligned);
    if (aligned != plan.rows) {
        const DataCopyExtParams bytes{1, static_cast<uint32_t>((plan.rows - aligned) * sizeof(int32_t)), 0, 0, 0};
        DataCopyPad(validOut[aligned], counts[aligned], bytes);
    }
    DataCopyPad(rangeOut, range, {1, 3 * sizeof(int32_t), 0, 0, 0});
    DataCopyPad(lengthOut, finalLength, {1, sizeof(int64_t), 0, 0, 0});
    Fence<HardEvent::MTE3_S>();
    return {live, end};
}
} // namespace qwen4_index_append
