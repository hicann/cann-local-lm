// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once
#include "gdn_recurrent_fused_tiling.h"
#include "gdn_recurrent_fused_math.h"
#include "gdn_recurrent_fused_wy_cube.h"

namespace mega_gdn {
using namespace AscendC;
using namespace gdn_fused;
namespace V = AscendC::MicroAPI;

constexpr uint32_t kUbArenaFloats = 31744U; // 124 KiB <= 128 KiB
static_assert(kUbArenaFloats * sizeof(float) <= 128U * 1024U, "UB capacity exceeded");
static_assert(3U * kSlots * kChannels * sizeof(half) + kL1StateSlots * kStateSize * sizeof(float) <= 512U * 1024U,
              "L1 capacity exceeded");

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SyncPipe()
{
    set_flag(Src, Dst, EVENT_ID0);
    wait_flag(Src, Dst, EVENT_ID0);
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv01(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else {
        set_flag(Src, Dst, EVENT_ID1);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv01(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else {
        wait_flag(Src, Dst, EVENT_ID1);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv02(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else if (s == 1U) {
        set_flag(Src, Dst, EVENT_ID1);
    } else {
        set_flag(Src, Dst, EVENT_ID2);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv02(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else if (s == 1U) {
        wait_flag(Src, Dst, EVENT_ID1);
    } else {
        wait_flag(Src, Dst, EVENT_ID2);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv45(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID4);
    } else {
        set_flag(Src, Dst, EVENT_ID5);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv45(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID4);
    } else {
        wait_flag(Src, Dst, EVENT_ID5);
    }
}

template <typename T>
__aicore__ inline GlobalTensor<T> Bind(GM_ADDR address, uint64_t count)
{
    GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address), count);
    return tensor;
}

__simd_vf__ inline void ProcessGdnRowVF(__ubuf__ half* x, __ubuf__ half* gate, __ubuf__ half* gain,
                                        __ubuf__ int8_t* codes, __ubuf__ float* stepOut, __ubuf__ float* scratch,
                                        float epsilon)
{
    __ubuf__ float* meansBuf = scratch;
    __ubuf__ half* invHalfBuf = reinterpret_cast<__ubuf__ half*>(scratch + 64U);
    auto hm = V::CreateMask<half>();
    auto fm = V::CreateMask<float>();
    auto first = V::CreateMask<float, V::MaskPattern::VL1>();
    auto mHeads = V::CreateMask<float, V::MaskPattern::VL32>();

    for (uint16_t h = 0U; h < static_cast<uint16_t>(kHeads); h += 2U) {
        const uint32_t off = static_cast<uint32_t>(h) * kWidth;
        V::RegTensor<half> xh0, xh1;
        V::DataCopy(xh0, x + off);
        V::DataCopy(xh1, x + off + kWidth);
        V::RegTensor<float> e0, o0, e1, o1, s0, s1;
        V::Cast<float, half, kEven>(e0, xh0, hm);
        V::Cast<float, half, kOdd>(o0, xh0, hm);
        V::Cast<float, half, kEven>(e1, xh1, hm);
        V::Cast<float, half, kOdd>(o1, xh1, hm);
        V::Mul(e0, e0, e0, fm);
        V::Mul(e1, e1, e1, fm);
        V::Mula(e0, o0, o0, fm);
        V::Mula(e1, o1, o1, fm);
        V::ReduceSum(s0, e0, fm);
        V::ReduceSum(s1, e1, fm);
        V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(meansBuf + h, s0, first);
        V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(meansBuf + h + 1U, s1, first);
    }
    V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();

    {
        V::RegTensor<float> m, root, ones, inv;
        V::RegTensor<half> invH;
        V::DataCopy(m, meansBuf);
        V::Muls(m, m, 1.0f / static_cast<float>(kWidth), mHeads);
        V::Adds(m, m, epsilon, mHeads);
        V::Sqrt(root, m, mHeads);
        V::Duplicate(ones, 1.0f, mHeads);
        V::Div(inv, ones, root, mHeads);
        V::Cast<half, float, kRoundF2H>(invH, inv, mHeads);
        V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(invHalfBuf, invH, mHeads);
    }
    V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();

    V::RegTensor<half> scalesH, negClamp, oneH, maxH0, maxH1;
    V::DataCopy(scalesH, gain);
    V::Duplicate(negClamp, static_cast<half>(-10.5f), hm);
    V::Duplicate(oneH, static_cast<half>(1.0f), hm);
    V::Duplicate(maxH0, static_cast<half>(0.0f), hm);
    V::Duplicate(maxH1, static_cast<half>(0.0f), hm);

    for (uint16_t h = 0U; h < static_cast<uint16_t>(kHeads); h += 2U) {
        V::RegTensor<half> f0, f1, v0, v1, z0, z1, d0, d1, p0, p1, a0, a1;
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(f0, invHalfBuf + h);
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(f1, invHalfBuf + h + 1U);
        const uint32_t off = static_cast<uint32_t>(h) * kWidth;
        V::DataCopy(z0, gate + off);
        V::DataCopy(z1, gate + off + kWidth);
        V::DataCopy(v0, x + off);
        V::DataCopy(v1, x + off + kWidth);
        V::Max(z0, z0, negClamp, hm);
        V::Max(z1, z1, negClamp, hm);
        V::Muls(z0, z0, static_cast<half>(-1.0f), hm);
        V::Muls(z1, z1, static_cast<half>(-1.0f), hm);
        V::Exp(d0, z0, hm);
        V::Exp(d1, z1, hm);
        V::Mul(v0, v0, f0, hm);
        V::Mul(v1, v1, f1, hm);
        V::Mul(v0, v0, scalesH, hm);
        V::Mul(v1, v1, scalesH, hm);
        V::Add(d0, d0, oneH, hm);
        V::Add(d1, d1, oneH, hm);
        vrec(p0, d0, hm, __cce_simd::MODE_ZEROING);
        vrec(p1, d1, hm, __cce_simd::MODE_ZEROING);
        V::Mul(v0, v0, p0, hm);
        V::Mul(v1, v1, p1, hm);
        V::DataCopy(x + off, v0, hm);
        V::DataCopy(x + off + kWidth, v1, hm);
        V::Abs(a0, v0, hm);
        V::Abs(a1, v1, hm);
        V::Max(maxH0, maxH0, a0, hm);
        V::Max(maxH1, maxH1, a1, hm);
    }
    V::Max(maxH0, maxH0, maxH1, hm);

    V::RegTensor<float> even, odd, rowScale, epsTiny, oneF, invQ;
    V::Cast<float, half, kEven>(even, maxH0, hm);
    V::Cast<float, half, kOdd>(odd, maxH0, hm);
    V::Max(even, even, odd, fm);
    V::ReduceMax(rowScale, even, fm);
    V::Muls(rowScale, rowScale, 1.0f / 127.0f, first);
    V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(stepOut, rowScale, first);
    V::Duplicate(epsTiny, 1e-30f, first);
    V::Max(rowScale, rowScale, epsTiny, first);
    V::Duplicate(oneF, 1.0f, first);
    V::Div(invQ, oneF, rowScale, first);

    V::RegTensor<half> invTmp, invVec;
    V::Cast<half, float, kNarrow>(invTmp, invQ, first);
    V::Duplicate<half, V::HighLowPart::LOWEST>(invVec, invTmp, hm);
    V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();

    for (uint16_t col = 0U; col < static_cast<uint16_t>(kChannels); col += 256U) {
        V::RegTensor<half> q0, q1;
        V::RegTensor<int8_t> c0, c1;
        V::DataCopy(q0, x + col);
        V::DataCopy(q1, x + col + 128U);
        V::Mul(q0, q0, invVec, hm);
        V::Mul(q1, q1, invVec, hm);
        V::Cast<int8_t, half, kNarrow>(c0, q0, hm);
        V::Cast<int8_t, half, kNarrow>(c1, q1, hm);
        V::DataCopy<int8_t, V::StoreDist::DIST_PACK_B16>(codes + col, c0, hm);
        V::DataCopy<int8_t, V::StoreDist::DIST_PACK_B16>(codes + col + 128U, c1, hm);
    }
}

__aicore__ inline void RunPhase3InUb(LocalTensor<float> ubF, const GlobalTensor<half>& zGm,
                                     const GlobalTensor<half>& gainGm, const GlobalTensor<int8_t>& yA8Gm,
                                     const GlobalTensor<float>& yScaleGm, uint32_t live,
                                     const GdnRecurrentFusedTiling& cfg)
{
    auto ubH = ubF.ReinterpretCast<half>();
    auto yUb = ubH[0];
    auto zUb = ubH[kSlots * kChannels];
    auto gainUb = ubH[2U * kSlots * kChannels];
    auto codesUb = ubF[16512].ReinterpretCast<int8_t>();
    auto stepsUb = ubF[20608];
    auto scratchUb = ubF[20736];

    DataCopy(zUb, zGm, live * kChannels);
    DataCopy(gainUb, gainGm, kWidth);
    SyncPipe<PIPE_MTE2, PIPE_V>();

    auto* yPtr = reinterpret_cast<__ubuf__ half*>(yUb.GetPhyAddr());
    auto* zPtr = reinterpret_cast<__ubuf__ half*>(zUb.GetPhyAddr());
    auto* gainPtr = reinterpret_cast<__ubuf__ half*>(gainUb.GetPhyAddr());
    auto* codesPtr = reinterpret_cast<__ubuf__ int8_t*>(codesUb.GetPhyAddr());
    auto* stepsPtr = reinterpret_cast<__ubuf__ float*>(stepsUb.GetPhyAddr());
    auto* scratchPtr = reinterpret_cast<__ubuf__ float*>(scratchUb.GetPhyAddr());

    for (uint32_t row = 0U; row < live; ++row) {
        VF_CALL<ProcessGdnRowVF>(yPtr + row * kChannels, zPtr + row * kChannels, gainPtr, codesPtr + row * kChannels,
                                 stepsPtr + row, scratchPtr, cfg.epsilon);
        if (row + 1U < live) {
            PipeBarrier<PIPE_V>();
        }
    }
    if (live < cfg.tokens) {
        auto codesI32 = codesUb.ReinterpretCast<int32_t>();
        Duplicate(codesI32[live * (kChannels / 4U)], int32_t{0}, (cfg.tokens - live) * (kChannels / 4U));
        SyncPipe<PIPE_V, PIPE_S>();
        for (uint32_t row = live; row < cfg.tokens; ++row) {
            stepsUb.SetValue(row, 0.0f);
        }
        SyncPipe<PIPE_S, PIPE_MTE3>();
    }
    SyncPipe<PIPE_V, PIPE_MTE3>();
    DataCopy(yA8Gm[0], codesUb, cfg.tokens * kChannels);
    DataCopyPad(yScaleGm[0], stepsUb,
                DataCopyExtParams{1U, static_cast<uint32_t>(cfg.tokens * sizeof(float)), 0U, 0U, 0U});
    PipeBarrier<PIPE_MTE3>();
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
}
} // namespace mega_gdn
