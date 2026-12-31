// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include "qwen4_draft_kv_append.h"

namespace {
using namespace AscendC;
using namespace qwen4_draft_kv;
namespace V = AscendC::MicroAPI;

constexpr uint32_t kRows = 64;
constexpr uint32_t kElements = kRows * kWidth;
constexpr uint32_t kStripe = 32;
constexpr uint32_t kStripes = kWidth / kStripe; // 8
constexpr uint32_t kPlanes = 2 * kHeads;

constexpr V::CastTrait kHalfToFloat = {V::RegLayout::ZERO, V::SatMode::SAT, V::MaskMergeMode::ZEROING,
                                       RoundMode::CAST_NONE};
constexpr V::CastTrait kFloatToHalfRint = {V::RegLayout::ZERO, V::SatMode::SAT, V::MaskMergeMode::ZEROING,
                                           RoundMode::CAST_RINT};

template <HardEvent E>
__aicore__ inline void Sync()
{
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}

__aicore__ inline uint32_t StepRows(uint32_t pos, uint32_t end)
{
    if (pos >= end) {
        return 0U;
    }
    const uint32_t tileRoom = kTile - (pos % kTile);
    const uint32_t cap = (tileRoom < kRows) ? tileRoom : kRows;
    const uint32_t rem = end - pos;
    return (rem < cap) ? rem : cap;
}

// Fused FP16 -> FP32 scale-and-normalize -> FP16(CAST_RINT) in registers (eliminates 32 KiB FP32 UB round-trip).
__simd_vf__ inline void KvScaleRowsFusedVF(__ubuf__ half* data, __ubuf__ float* dest, uint32_t rows)
{
    auto all = V::CreateMask<float>();
    auto first = V::CreateMask<float, V::MaskPattern::VL1>();
    auto halfWords = V::CreateMask<uint16_t>();
    V::MaskReg positive;
    V::RegTensor<int16_t> lanes;
    V::RegTensor<uint16_t> idx, ones;
    V::Arange(lanes, static_cast<int16_t>(0));
    V::Duplicate(ones, static_cast<uint16_t>(1U), halfWords);
    V::And(idx, reinterpret_cast<V::RegTensor<uint16_t>&>(lanes), ones, halfWords);
    V::RegTensor<float> one, zero, bound;
    V::Duplicate(one, 1.0f, all);
    V::Duplicate(zero, 0.0f, all);
    V::Duplicate(bound, 127.0f, all);
    for (uint32_t r = 0U; r < rows; ++r) {
        auto* row = data + r * kWidth;
        V::RegTensor<half> h0, h1, h2, h3;
        V::RegTensor<float> a, b, c, d, peak, tmp, reduced, maximum, scale, inverse;
        V::DataCopy<half, V::LoadDist::DIST_UNPACK_B16>(h0, row + 0U);
        V::DataCopy<half, V::LoadDist::DIST_UNPACK_B16>(h1, row + 64U);
        V::DataCopy<half, V::LoadDist::DIST_UNPACK_B16>(h2, row + 128U);
        V::DataCopy<half, V::LoadDist::DIST_UNPACK_B16>(h3, row + 192U);
        V::Cast<float, half, kHalfToFloat>(a, h0, all);
        V::Cast<float, half, kHalfToFloat>(b, h1, all);
        V::Cast<float, half, kHalfToFloat>(c, h2, all);
        V::Cast<float, half, kHalfToFloat>(d, h3, all);
        V::Abs(peak, a, all);
        V::Abs(tmp, b, all);
        V::Max(peak, peak, tmp, all);
        V::Abs(tmp, c, all);
        V::Max(peak, peak, tmp, all);
        V::Abs(tmp, d, all);
        V::Max(peak, peak, tmp, all);
        V::ReduceMax(reduced, peak, all);
        V::Gather<uint16_t, uint16_t>(reinterpret_cast<V::RegTensor<uint16_t>&>(maximum),
                                      reinterpret_cast<V::RegTensor<uint16_t>&>(reduced), idx);
        V::Compare<float, CMPMODE::GT>(positive, maximum, zero, all);
        V::Div(scale, maximum, bound, all);
        V::Select(scale, scale, one, positive);
        V::Div(inverse, one, scale, all);
        V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(dest + r, scale, first);
        V::Mul(a, a, inverse, all);
        V::Mul(b, b, inverse, all);
        V::Mul(c, c, inverse, all);
        V::Mul(d, d, inverse, all);
        V::Cast<half, float, kFloatToHalfRint>(h0, a, all);
        V::Cast<half, float, kFloatToHalfRint>(h1, b, all);
        V::Cast<half, float, kFloatToHalfRint>(h2, c, all);
        V::Cast<half, float, kFloatToHalfRint>(h3, d, all);
        V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(row + 0U, h0, all);
        V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(row + 64U, h1, all);
        V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(row + 128U, h2, all);
        V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(row + 192U, h3, all);
    }
    V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
}

__aicore__ inline void ScaleRowsFused(LocalTensor<half> halves, LocalTensor<float> scales, uint16_t rows)
{
    VF_CALL<KvScaleRowsFusedVF>(reinterpret_cast<__ubuf__ half*>(halves.GetPhyAddr()),
                                reinterpret_cast<__ubuf__ float*>(scales.GetPhyAddr()), static_cast<uint32_t>(rows));
}

// Transpose [rows, 256] INT8 -> [8 stripes, rows, 32] INT8 in UB so GM write is 1 contiguous 2D DMA burst.
__simd_vf__ inline void KvPackKeyStripesVF(__ubuf__ uint32_t* d, __ubuf__ uint32_t* s, uint32_t rows)
{
    constexpr uint32_t kRowU32 = kWidth / sizeof(uint32_t);     // 64
    constexpr uint32_t kStripeU32 = kStripe / sizeof(uint32_t); // 8
    const uint32_t stripeSpan = rows * kStripeU32;
    auto m8 = V::CreateMask<uint32_t, V::MaskPattern::VL8>();
    for (uint32_t r = 0U; r < rows; ++r) {
        auto* sr = s + r * kRowU32;
        const uint32_t dr = r * kStripeU32;
        V::RegTensor<uint32_t> t0, t1, t2, t3, t4, t5, t6, t7;
        V::DataCopy(t0, sr + 0U);
        V::DataCopy(t1, sr + 8U);
        V::DataCopy(t2, sr + 16U);
        V::DataCopy(t3, sr + 24U);
        V::DataCopy(t4, sr + 32U);
        V::DataCopy(t5, sr + 40U);
        V::DataCopy(t6, sr + 48U);
        V::DataCopy(t7, sr + 56U);
        V::DataCopy(d + 0U * stripeSpan + dr, t0, m8);
        V::DataCopy(d + 1U * stripeSpan + dr, t1, m8);
        V::DataCopy(d + 2U * stripeSpan + dr, t2, m8);
        V::DataCopy(d + 3U * stripeSpan + dr, t3, m8);
        V::DataCopy(d + 4U * stripeSpan + dr, t4, m8);
        V::DataCopy(d + 5U * stripeSpan + dr, t5, m8);
        V::DataCopy(d + 6U * stripeSpan + dr, t6, m8);
        V::DataCopy(d + 7U * stripeSpan + dr, t7, m8);
    }
    V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
}

__aicore__ inline void PackKeyStripes(LocalTensor<int8_t> dst, LocalTensor<int8_t> src, uint16_t rows)
{
    VF_CALL<KvPackKeyStripesVF>(reinterpret_cast<__ubuf__ uint32_t*>(dst.GetPhyAddr()),
                                reinterpret_cast<__ubuf__ uint32_t*>(src.GetPhyAddr()), static_cast<uint32_t>(rows));
}
} // namespace

#ifndef QWEN4_QSA_VERIFY_FUSED
extern "C" __global__ __aicore__ void qsa_kv_cache_append_local_lm(GM_ADDR keyUpdate, GM_ADDR valueUpdate,
                                                                   GM_ADDR draftValue, GM_ADDR draftKeyCodes,
                                                                   GM_ADDR draftKeyScales, GM_ADDR draftAppend,
                                                                   GM_ADDR lastLiveRow, GM_ADDR kvSync,
                                                                   GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::InitSocState();
    REGISTER_TILING_DEFAULT(AppendTiling);
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);

    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t coreCount = static_cast<uint32_t>(GetBlockNum());
    const uint32_t capacity = plan.capacity;
    if (core >= kPlanes || capacity < kMinCapacity || capacity > kMaxCapacity || (capacity % kCapacityAlign) != 0U) {
        return;
    }

    GlobalTensor<int32_t> range, sync;
    range.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(draftAppend), 3);
    sync.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(kvSync), 8);

    int32_t rawBegin = 0;
    int32_t rawEnd = 0;
    int32_t rawSource = 0;
    int32_t lastIdx = -1;
    const bool readLast = (plan.hasLastLive != 0U) && (lastLiveRow != nullptr);
    {
        LocalMemAllocator<Hardware::UB> scalarUb;
        auto rangeUb = scalarUb.Alloc<int32_t>(8U);
        auto liveUb = scalarUb.Alloc<int32_t>(8U);
        const DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0};
        DataCopyPad(rangeUb, range, DataCopyExtParams{1U, 3U * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U},
                    padParams);
        if (readLast) {
            GlobalTensor<int32_t> liveRowGm;
            liveRowGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lastLiveRow), 1U);
            DataCopyPad(liveUb, liveRowGm, DataCopyExtParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U},
                        padParams);
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        rawBegin = rangeUb.GetValue(0);
        rawEnd = rangeUb.GetValue(1);
        rawSource = rangeUb.GetValue(2);
        if (readLast) {
            lastIdx = liveUb.GetValue(0);
        }
    }
    const bool valid = (rawBegin >= 0) && (rawEnd >= rawBegin) && (static_cast<uint32_t>(rawEnd) <= capacity) &&
                       (rawSource >= 0) && (static_cast<uint32_t>(rawSource) <= plan.rows) &&
                       (static_cast<uint32_t>(rawEnd - rawBegin) <= plan.rows - static_cast<uint32_t>(rawSource));
    const uint32_t begin = valid ? static_cast<uint32_t>(rawBegin) : 0U;
    uint32_t end = valid ? static_cast<uint32_t>(rawEnd) : 0U;
    const uint32_t source = valid ? static_cast<uint32_t>(rawSource) : 0U;
    if (valid && readLast) {
        const uint32_t liveRows = (lastIdx < 0) ? 0U :
                                                  ((static_cast<uint32_t>(lastIdx) < plan.rows) ?
                                                       (static_cast<uint32_t>(lastIdx) + 1U) :
                                                       plan.rows);
        const uint32_t maxCount = (source < liveRows) ? (liveRows - source) : 0U;
        if (end - begin > maxCount) {
            end = begin + maxCount;
        }
    }

    // UB layout: 2x32 KiB halves + 2x16 KiB bytes + 16.25 KiB bytesTmp + 2x256 B factors + 32 B receipt.
    LocalMemAllocator<Hardware::UB> alloc;
    auto halvesBuf = alloc.Alloc<half>(2U * kElements);
    auto bytesBuf = alloc.Alloc<int8_t>(2U * kElements);
    auto bytesTmp = alloc.Alloc<int8_t>(kElements + 256U);
    auto factorsBuf = alloc.Alloc<float>(2U * kRows);
    auto receipt = alloc.Alloc<int32_t>(8);

    for (uint32_t plane = core; valid && plane < kPlanes; plane += coreCount) {
        if (begin >= end) {
            break;
        }
        const bool key = plane < kHeads;
        const uint32_t head = plane % kHeads;
        GlobalTensor<half> update;
        GlobalTensor<int8_t> codes;
        GlobalTensor<float> scales;
        update.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(key ? keyUpdate : valueUpdate) +
                                   static_cast<uint64_t>(head) * plan.rows * kWidth,
                               static_cast<uint64_t>(plan.rows) * kWidth);
        codes.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(key ? draftKeyCodes : draftValue) +
                                  static_cast<uint64_t>(head) * capacity * kWidth,
                              static_cast<uint64_t>(capacity) * kWidth);
        scales.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(draftKeyScales) + static_cast<uint64_t>(plane) * capacity,
            static_cast<uint64_t>(capacity));

        uint32_t pos = begin;
        uint32_t rows = StepRows(pos, end);
        DataCopy(halvesBuf[0], update[static_cast<uint64_t>(source) * kWidth], rows * kWidth);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        uint32_t step = 0U;
        while (pos < end) {
            const uint32_t cur = step & 1U;
            const uint32_t nxt = cur ^ 1U;
            const event_t evCur = cur ? EVENT_ID1 : EVENT_ID0;
            const event_t evNxt = nxt ? EVENT_ID1 : EVENT_ID0;
            const uint32_t nextPos = pos + rows;
            const uint32_t nextRows = StepRows(nextPos, end);
            const bool hasNext = nextRows > 0U;
            const bool hasNextNext = (nextPos + nextRows) < end;

            if (hasNext) {
                if (step >= 1U) {
                    WaitFlag<HardEvent::V_MTE2>(evNxt);
                }
                DataCopy(halvesBuf[nxt * kElements], update[static_cast<uint64_t>(source + nextPos - begin) * kWidth],
                         nextRows * kWidth);
                SetFlag<HardEvent::MTE2_V>(evNxt);
            }

            WaitFlag<HardEvent::MTE2_V>(evCur);
            if (step >= 2U) {
                WaitFlag<HardEvent::MTE3_V>(evCur);
            }

            auto curHalves = halvesBuf[cur * kElements];
            auto curBytes = bytesBuf[cur * kElements];
            auto curFactors = factorsBuf[cur * kRows];
            const uint32_t count = rows * kWidth;

            ScaleRowsFused(curHalves, curFactors, static_cast<uint16_t>(rows));
            PipeBarrier<PIPE_V>();
            if (key) {
                Cast(bytesTmp, curHalves, RoundMode::CAST_RINT, count);
                PipeBarrier<PIPE_V>();
                PackKeyStripes(curBytes, bytesTmp, static_cast<uint16_t>(rows));
            } else {
                Cast(curBytes, curHalves, RoundMode::CAST_RINT, count);
            }
            if (hasNextNext) {
                SetFlag<HardEvent::V_MTE2>(evCur);
            }
            SetFlag<HardEvent::V_MTE3>(evCur);
            WaitFlag<HardEvent::V_MTE3>(evCur);

            if (key) {
                const uint64_t base = static_cast<uint64_t>(pos - pos % kTile) * kWidth +
                                      static_cast<uint64_t>(pos % kTile) * kStripe;
                const DataCopyParams burstK{static_cast<uint16_t>(kStripes), static_cast<uint16_t>(rows), 0U,
                                            static_cast<uint16_t>(kTile - rows)};
                DataCopy(codes[base], curBytes, burstK);
            } else {
                DataCopy(codes[static_cast<uint64_t>(pos) * kWidth], curBytes, count);
            }
            const DataCopyExtParams span{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0};
            DataCopyPad(scales[static_cast<uint64_t>(pos)], curFactors, span);

            if (hasNextNext) {
                SetFlag<HardEvent::MTE3_V>(evCur);
            }
            pos = nextPos;
            rows = nextRows;
            ++step;
        }
        Sync<HardEvent::MTE3_V>();
        Sync<HardEvent::V_MTE2>();
        Sync<HardEvent::MTE3_MTE2>();
    }

    if (core == 0U) {
        receipt.SetValue(0, valid ? static_cast<int32_t>(end) : -1);
        for (uint32_t i = 1; i < 8; ++i) {
            receipt.SetValue(i, 0);
        }
        Sync<HardEvent::S_MTE3>();
        DataCopy(sync, receipt, 8);
    }
    Sync<HardEvent::MTE3_S>();
}
#endif
