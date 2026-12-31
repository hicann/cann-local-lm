// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "qwen4_qsa_prefill_contract.h"
#include "qwen4_qsa_rope.h"

namespace qwen4_compress {
using namespace AscendC;
using namespace qwen4_qsa;
using qwen4_hc::Fence;
using qwen4_hc::HalfTensor;
using qwen4_hc::Load;
using qwen4_hc::RefineInverse;
using qwen4_hc::RoundHalf;
using qwen4_hc::Store;
namespace V = AscendC::MicroAPI;

constexpr uint32_t kLanes = 64;
constexpr uint32_t kGroupValues = kGroupTokens * kIndexWidth;

__aicore__ inline void CopyWindow(LocalTensor<half> dst, GlobalTensor<half> old, GlobalTensor<half> raw, uint32_t past,
                                  uint32_t begin, uint32_t length, uint32_t stride)
{
    const uint32_t oldCount = begin < past ? (past - begin < length ? past - begin : length) : 0;
    if (oldCount)
        DataCopy(dst, old[static_cast<uint64_t>(begin) * kIndexWidth], oldCount * kIndexWidth);
    if (oldCount < length) {
        const auto offset = static_cast<uint64_t>(begin + oldCount - past) * stride;
        if (stride == kIndexWidth) {
            DataCopy(dst[oldCount * kIndexWidth], raw[offset], (length - oldCount) * kIndexWidth);
        } else {
            // The four query heads precede the key, followed by optional row padding.
            const DataCopyParams layout{static_cast<uint16_t>(length - oldCount),
                                        static_cast<uint16_t>(kIndexWidth / 16U),
                                        static_cast<uint16_t>((stride - kIndexWidth) / 16U), 0U};
            DataCopy(dst[oldCount * kIndexWidth], raw[offset + kIndexHeads * kIndexWidth], layout);
        }
    }
}

__aicore__ inline void MeanAndNorm(LocalTensor<half> group, LocalTensor<half> gain, LocalTensor<half> output,
                                   float epsilon)
{
    auto* raw = reinterpret_cast<__ubuf__ half*>(group.GetPhyAddr());
    auto* gamma = reinterpret_cast<__ubuf__ half*>(gain.GetPhyAddr());
    auto* dst = reinterpret_cast<__ubuf__ half*>(output.GetPhyAddr());
    __VEC_SCOPE__
    {
        auto all = V::CreateMask<float>();
        auto first = V::CreateMask<float, V::MaskPattern::VL1>();
        V::RegTensor<float> values[2], a, norm;
#pragma unroll
        for (uint16_t part = 0; part < 2; ++part) {
            Load(values[part], raw + part * kLanes, all);
#pragma unroll
            for (uint16_t row = 1; row < kGroupTokens; ++row) {
                Load(a, raw + row * kIndexWidth + part * kLanes, all);
                V::Add(values[part], values[part], a, all);
            }
            V::Muls(values[part], values[part], 0.25f, all);
            RoundHalf(values[part], all);
        }
        V::RegTensor<float> b, inv, scale, ones;
        V::Mul(a, values[0], values[0], all);
        V::Mul(b, values[1], values[1], all);
        V::Add(a, a, b, all);
        V::ReduceSum(norm, a, all);
        V::Muls(norm, norm, 1.0f / kIndexWidth, first);
        V::Adds(norm, norm, epsilon, first);
        V::Duplicate(ones, 1.0f, first);
        RefineInverse(inv, norm, ones, first);
        V::Duplicate(scale, inv, all);
#pragma unroll
        for (uint16_t part = 0; part < 2; ++part) {
            Load(a, gamma + part * kLanes, all);
            V::Adds(a, a, 1.0f, all);
            V::Mul(b, values[part], scale, all);
            V::Mul(b, b, a, all);
            Store(dst + part * kLanes, b, all);
        }
    }
}
__aicore__ inline void Compress(GM_ADDR raw, GM_ADDR tail, GM_ADDR rotary, GM_ADDR gain, GM_ADDR extent,
                                GM_ADDR lastLiveRow, GM_ADDR patches, GM_ADDR checkpoints, GM_ADDR appendInfo,
                                const Qwen4QsaCompressTiling& plan, uint32_t stride = kIndexWidth)
{
    auto newKeys = HalfTensor(raw, static_cast<uint64_t>(plan.rows) * stride);
    auto oldTail = HalfTensor(tail, kGroupValues);
    auto rope = HalfTensor(rotary, static_cast<uint64_t>(plan.groups) * 2 * kRotaryWidth);
    auto gamma = HalfTensor(gain, kIndexWidth);
    auto output = HalfTensor(patches, static_cast<uint64_t>(plan.groups) * kIndexWidth);
    auto tailBank = HalfTensor(checkpoints, static_cast<uint64_t>(5) * kGroupValues);
    GlobalTensor<int32_t> len, info;
    len.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(extent), 2);
    info.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(appendInfo), 8);
    static_assert(sizeof(Qwen4QsaCompressTiling) % 8U == 0U, "Qwen4QsaCompressTiling must be 8-byte aligned");
    int32_t pastTokens = 0;
    int32_t requested = 0;
    int32_t lastIdx = -1;
    const bool readLast = (plan.reserved != 0U) && (lastLiveRow != nullptr);
    {
        LocalMemAllocator<Hardware::UB> scalarUb;
        auto lenUb = scalarUb.Alloc<int32_t>(8U);
        auto liveUb = scalarUb.Alloc<int32_t>(8U);
        const DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0};
        DataCopyPad(lenUb, len, DataCopyExtParams{1U, 2U * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U},
                    padParams);
        if (readLast) {
            GlobalTensor<int32_t> liveRowGm;
            liveRowGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lastLiveRow), 1U);
            DataCopyPad(liveUb, liveRowGm, DataCopyExtParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U},
                        padParams);
        }
        Fence<HardEvent::MTE2_S>();
        pastTokens = lenUb.GetValue(0);
        requested = lenUb.GetValue(1);
        if (readLast) {
            lastIdx = liveUb.GetValue(0);
        }
    }
    const bool legal = pastTokens >= 0 && static_cast<uint32_t>(pastTokens) <= kMaxContext && requested >= 0 &&
                       static_cast<uint32_t>(requested) <= plan.rows &&
                       static_cast<uint32_t>(requested) <= kMaxContext - static_cast<uint32_t>(pastTokens);
    const uint32_t past = legal ? static_cast<uint32_t>(pastTokens) % kGroupTokens : 0U;
    uint32_t live = legal ? static_cast<uint32_t>(requested) : 0U;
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
    const uint32_t completed = (past + live) / kGroupTokens;
    const uint32_t coreId = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t coreCount = static_cast<uint32_t>(GetBlockNum());
    if (completed <= coreId && coreId != 0U) {
        return;
    }
    LocalMemAllocator<Hardware::UB> ub;
    auto tile = ub.Alloc<half>(kGroupValues);
    auto factors = ub.Alloc<half>(2 * kRotaryWidth);
    auto localGain = ub.Alloc<half>(kIndexWidth);
    auto key = ub.Alloc<half>(kIndexWidth);
    auto status = ub.Alloc<int32_t>(8);
    if (completed > coreId) {
        DataCopy(localGain, gamma, kIndexWidth);
        for (uint32_t group = coreId; group < completed; group += coreCount) {
            CopyWindow(tile, oldTail, newKeys, past, group * kGroupTokens, kGroupTokens, stride);
            DataCopy(factors, rope[static_cast<uint64_t>(group) * 2 * kRotaryWidth], 2 * kRotaryWidth);
            Fence<HardEvent::MTE2_V>();
            MeanAndNorm(tile, localGain, key, plan.epsilon);
            PipeBarrier<PIPE_V>();
            Rotate(key, factors);
            Fence<HardEvent::V_MTE3>();
            DataCopy(output[static_cast<uint64_t>(group) * kIndexWidth], key, kIndexWidth);
            Fence<HardEvent::MTE3_V>();
            Fence<HardEvent::V_MTE2>();
        }
    }
    if (coreId != 0U) {
        Fence<HardEvent::MTE3_S>();
        return;
    }
    for (uint32_t slot = 0; slot < 5; ++slot) {
        const uint32_t prefix = slot == 4 || slot > live ? live : slot;
        const uint32_t tailCount = (past + prefix) % kGroupTokens;
        Duplicate(tile, static_cast<half>(0), kGroupValues);
        Fence<HardEvent::V_MTE2>();
        CopyWindow(tile, oldTail, newKeys, past, past + prefix - tailCount, tailCount, stride);
        Fence<HardEvent::MTE2_MTE3>();
        DataCopy(tailBank[static_cast<uint64_t>(slot) * kGroupValues], tile, kGroupValues);
        Fence<HardEvent::MTE3_V>();
    }
    status.SetValue(0, legal ? pastTokens / static_cast<int32_t>(kGroupTokens) : -1);
    status.SetValue(1, static_cast<int32_t>(completed));
    status.SetValue(2, static_cast<int32_t>((past + live) % kGroupTokens));
    status.SetValue(3, static_cast<int32_t>(live));
    for (uint32_t i = 4; i < 8; ++i)
        status.SetValue(i, 0);
    Fence<HardEvent::S_MTE3>();
    DataCopy(info, status, 8);
    Fence<HardEvent::MTE3_S>();
}
} // namespace qwen4_compress
