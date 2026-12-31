// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "gdn_recurrent_fused_tiling.h"
#include "gdn_recurrent_fused_math.h"
#include "gdn_recurrent_fused_wy_cube.h"

namespace {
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
} // namespace

extern "C" __global__ __aicore__ void gdn_recurrent_fused_local_lm(
    GM_ADDR packedQkv, GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR dtBiasAddr, GM_ADDR negAAddr, GM_ADDR initialState,
    GM_ADDR length, GM_ADDR committedSlot, GM_ADDR zAddr, GM_ADDR outGainAddr, GM_ADDR yA8Out, GM_ADDR yScaleOut,
    GM_ADDR finalState, GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::InitSocState();
    REGISTER_TILING_DEFAULT(GdnRecurrentFusedTiling);
    GET_TILING_DATA(data, tiling);
    static_cast<void>(workspace);
    if ((data.tokens < 1U) || (data.tokens > kSlots) || (packedQkv == nullptr) || (aAddr == nullptr) ||
        (bAddr == nullptr) || (dtBiasAddr == nullptr) || (negAAddr == nullptr) || (initialState == nullptr) ||
        (length == nullptr) || (committedSlot == nullptr) || (zAddr == nullptr) || (outGainAddr == nullptr) ||
        (yA8Out == nullptr) || (yScaleOut == nullptr) || (finalState == nullptr)) {
        return;
    }

    if (TILING_KEY_IS(1)) {
        gdn_wy_cube::RunWyCubeFp16<true, RunPhase3InUb>(packedQkv, aAddr, bAddr, dtBiasAddr, negAAddr, initialState,
                                                        length, committedSlot, zAddr, outGainAddr, yA8Out, yScaleOut,
                                                        finalState, data);
        return;
    }
    if (TILING_KEY_IS(2)) {
        gdn_wy_cube::RunWyCubeFp16<false, RunPhase3InUb>(packedQkv, aAddr, bAddr, dtBiasAddr, negAAddr, initialState,
                                                         length, committedSlot, zAddr, outGainAddr, yA8Out, yScaleOut,
                                                         finalState, data);
        return;
    }

    if (TILING_KEY_IS(0)) {
        LocalMemAllocator<Hardware::L1> l1;
        LocalMemAllocator<Hardware::UB> ub;
        auto qkL1 = l1.Alloc<TPosition::A1, half, kSlots * kChannels>();
        auto vL1 = l1.Alloc<TPosition::A1, half, kSlots * kChannels>();
        auto yRecL1 = l1.Alloc<TPosition::A1, half, kSlots * kChannels>();
        auto stateL1 = l1.Alloc<TPosition::A1, float, kL1StateSlots * kStateSize>();
        auto ubF = ub.Alloc<TPosition::VECCALC, float, kUbArenaFloats>();

        auto scalarI32 = ubF.ReinterpretCast<int32_t>();
        const DataCopyExtParams wordParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
        const DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0};
        DataCopyPad(scalarI32[0], Bind<int32_t>(length, 1U), wordParams, padParams);
        DataCopyPad(scalarI32[8], Bind<int32_t>(committedSlot, 1U), wordParams, padParams);
        SyncPipe<PIPE_MTE2, PIPE_S>();
        const int32_t liveVal = scalarI32.GetValue(0);
        const int32_t committed = scalarI32.GetValue(8);
        if ((liveVal < 1) || (static_cast<uint32_t>(liveVal) > data.tokens) || (committed < 0) ||
            (committed >= static_cast<int32_t>(kSlots))) {
            return;
        }
        const uint32_t live = static_cast<uint32_t>(liveVal);

        const auto qkvGm = Bind<half>(packedQkv, static_cast<uint64_t>(data.tokens) * kPackedWidth);
        const auto aGm = Bind<half>(aAddr, static_cast<uint64_t>(data.tokens) * data.gateColumns);
        const auto bGm = Bind<half>(bAddr, static_cast<uint64_t>(data.tokens) * data.gateColumns);
        const auto dtBiasGm = Bind<float>(dtBiasAddr, kHeads);
        const auto negAGm = Bind<float>(negAAddr, kHeads);
        const auto stateGm = Bind<float>(initialState, static_cast<uint64_t>(kSlots) * kHeads * kStateSize);
        const auto ckptGm = Bind<float>(finalState, static_cast<uint64_t>(kSlots) * kHeads * kStateSize);
        const auto zGm = Bind<half>(zAddr, static_cast<uint64_t>(data.tokens) * kChannels);
        const auto gainGm = Bind<half>(outGainAddr, kWidth);
        const auto yA8Gm = Bind<int8_t>(yA8Out, static_cast<uint64_t>(data.tokens) * kChannels);
        const auto yScaleGm = Bind<float>(yScaleOut, data.tokens);

        constexpr uint32_t kScaleOffF = kRingSlots * kChunkStateSize; // 28672 floats = 112 KiB
        constexpr uint32_t kAlphaOffF = kScaleOffF + kSlots * kHeads; // 28800 floats = 112.5 KiB
        auto scaleUb = ubF[kScaleOffF];
        auto alphaUb = ubF[kAlphaOffF];

        // Phase 1: QKV split + L2-norm + Gate beta/decay/exp -> qkL1, vL1, scaleUb, alphaUb.
        {
            auto ubH = ubF.ReinterpretCast<half>();
            auto qkUb = ubH[0];
            auto vUb = ubH[kSlots * kChannels];
            auto rstdUb = ubF[16384];
            auto gateA = ubH[33024];
            auto gateB = ubH[33280];
            auto dt64 = ubF[16768];
            auto alpha64 = ubF[16832];

            constexpr uint16_t kHalfRowBlocks = static_cast<uint16_t>((kChannels * sizeof(half)) / 32U);
            const DataCopyParams stridedQkv{static_cast<uint16_t>(live), kHalfRowBlocks, kHalfRowBlocks, 0U};
            const uint16_t gateBlocks = static_cast<uint16_t>((kHeads * sizeof(half)) / 32U);
            const uint16_t gateGap = static_cast<uint16_t>(((data.gateColumns - kHeads) * sizeof(half)) / 32U);
            const DataCopyParams stridedGate{static_cast<uint16_t>(live), gateBlocks, gateGap, 0U};
            const uint32_t betaCol = data.gateColumns - kHeads;

            SyncPipe<PIPE_S, PIPE_MTE2>();
            DataCopy(qkUb, qkvGm[0], stridedQkv);
            DataCopy(vUb, qkvGm[kChannels], stridedQkv);
            DataCopy(gateA, aGm[0], stridedGate);
            DataCopy(gateB, bGm[betaCol], stridedGate);
            DataCopy(dt64[0], dtBiasGm, kHeads);
            DataCopy(dt64[kHeads], dtBiasGm, kHeads);
            DataCopy(alpha64[0], negAGm, kHeads);
            DataCopy(alpha64[kHeads], negAGm, kHeads);
            SyncPipe<PIPE_MTE2, PIPE_MTE3>();
            DataCopy(vL1, vUb, live * kChannels);
            SyncPipe<PIPE_MTE2, PIPE_V>();
            NormalizeQkUnitGain(qkUb, rstdUb, static_cast<uint16_t>(live * 2U * kCompactHeads));
            ComputeGateBetaDecayExp(gateA, gateB, dt64, alpha64, scaleUb, alphaUb, live);
            SyncPipe<PIPE_V, PIPE_MTE3>();
            DataCopy(qkL1, qkUb, live * kChannels);
            SyncPipe<PIPE_MTE3, PIPE_MTE1>();
            SyncPipe<PIPE_MTE3, PIPE_MTE2>();
            SyncPipe<PIPE_V, PIPE_MTE2>();
        }

        // Phase 2: 32-head FP32 4-slot recurrence with 2x64 KiB L1 state ping-pong & 3x32 KiB UB ring.
        {
            auto stateRing = ubF[0];
            auto ubH = ubF.ReinterpretCast<half>();
            constexpr uint32_t kQkvBaseH = (kAlphaOffF + kSlots * kHeads) * 2U;
            auto qHalfPing = ubH[kQkvBaseH];
            auto kHalfPing = ubH[kQkvBaseH + 2U * kSlots * kWidth];
            auto vHalfPing = ubH[kQkvBaseH + 4U * kSlots * kWidth];
            auto yRing = ubH[kQkvBaseH + 6U * kSlots * kWidth];
            constexpr uint32_t kF32Base = (kQkvBaseH + 8U * kSlots * kWidth) / 2U;
            auto qF32 = ubF[kF32Base];
            auto kF32 = ubF[kF32Base + kSlots * kWidth];
            auto sumBuf = ubF[kF32Base + 2U * kSlots * kWidth];
            auto deltaBuf = ubF[kF32Base + 2U * kSlots * kWidth + kWidth];
            auto outBuf = ubF[kF32Base + 2U * kSlots * kWidth + 2U * kWidth];

            constexpr uint16_t kHeadBlks = static_cast<uint16_t>((kWidth * sizeof(half)) / 32U);
            constexpr uint16_t kGapBlks = static_cast<uint16_t>(((kHeads - 1U) * kWidth * sizeof(half)) / 32U);
            const DataCopyParams loadHeadL1{static_cast<uint16_t>(live), kHeadBlks, kGapBlks, 0U};
            const DataCopyParams storeHeadL1{static_cast<uint16_t>(live), kHeadBlks, 0U, kGapBlks};
            const DataCopyParams gmToL1Head{2U, 1024U, 0U, 0U};
            const DataCopyParams chunkCopy32K{1U, 1024U, 0U, 0U};
            const uint64_t commBase = static_cast<uint64_t>(committed) * kHeads * kStateSize;

            // Prime heads 0 & 1 into L1[0/1] (64 KiB contiguous bursts), load head 0 into UB[0/1] & qkvPing[0].
            DataCopy(stateL1[0], stateGm[commBase], gmToL1Head);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            DataCopy(stateL1[kStateSize], stateGm[commBase + kStateSize], gmToL1Head);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);

            DataCopy(qHalfPing[0], qkL1[0], loadHeadL1);
            DataCopy(kHalfPing[0], qkL1[kCompactHeads * kWidth], loadHeadL1);
            DataCopy(vHalfPing[0], vL1[0], loadHeadL1);
            set_flag(PIPE_MTE1, PIPE_V, EVENT_ID4);

            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            DataCopy(stateRing[0], stateL1[0], chunkCopy32K);
            set_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);
            DataCopy(stateRing[kChunkStateSize], stateL1[kChunkStateSize], chunkCopy32K);
            set_flag(PIPE_MTE1, PIPE_V, EVENT_ID1);
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID2);

            for (uint32_t head = 0U; head < kHeads; ++head) {
                const uint32_t nextHead = head + 1U;
                const bool hasNext = (nextHead < kHeads);
                const bool hasNextNext = (head + 2U < kHeads);
                const uint32_t l1p = head & 1U;
                const uint32_t l1n = l1p ^ 1U;
                const uint32_t qp = head & 1U;
                const uint32_t qn = qp ^ 1U;
                const uint32_t s0 = (head * 2U) % kRingSlots;
                const uint32_t s1 = (s0 + 1U == kRingSlots) ? 0U : (s0 + 1U);
                const uint32_t sNext0 = (s1 + 1U == kRingSlots) ? 0U : (s1 + 1U);

                if (hasNextNext) {
                    WaitEv01<PIPE_MTE1, PIPE_MTE2>(l1p);
                    DataCopy(stateL1[l1p * kStateSize],
                             stateGm[commBase + static_cast<uint64_t>(head + 2U) * kStateSize], gmToL1Head);
                    SetEv01<PIPE_MTE2, PIPE_MTE1>(l1p);
                }

                if (hasNext) {
                    if (head >= 1U) {
                        WaitEv45<PIPE_V, PIPE_MTE1>(qn);
                    }
                    const uint32_t nhk = nextHead >> 1;
                    DataCopy(qHalfPing[qn * kSlots * kWidth], qkL1[nhk * kWidth], loadHeadL1);
                    DataCopy(kHalfPing[qn * kSlots * kWidth], qkL1[kCompactHeads * kWidth + nhk * kWidth], loadHeadL1);
                    DataCopy(vHalfPing[qn * kSlots * kWidth], vL1[nextHead * kWidth], loadHeadL1);
                    SetEv45<PIPE_MTE1, PIPE_V>(qn);
                }

                WaitEv45<PIPE_MTE1, PIPE_V>(qp);
                auto qHalfCur = qHalfPing[qp * kSlots * kWidth];
                auto kHalfCur = kHalfPing[qp * kSlots * kWidth];
                auto vHalfCur = vHalfPing[qp * kSlots * kWidth];

                Cast(qF32, qHalfCur, RoundMode::CAST_NONE, live * kWidth);
                Cast(kF32, kHalfCur, RoundMode::CAST_NONE, live * kWidth);
                PipeBarrier<PIPE_V>();
                Muls(qF32, qF32, kInvRootWidth * data.queryScale, live * kWidth);
                Muls(kF32, kF32, kInvRootWidth, live * kWidth);
                PipeBarrier<PIPE_V>();

                if (head >= 2U) {
                    WaitEv45<PIPE_MTE3, PIPE_V>(qp);
                }
                auto yHalfCur = yRing[qp * kSlots * kWidth];

                WaitEv02<PIPE_MTE1, PIPE_V>(s0);
                DotChunkK(stateRing[s0 * kChunkStateSize], kF32[0], sumBuf, true);
                WaitEv02<PIPE_MTE1, PIPE_V>(s1);
                DotChunkK(stateRing[s1 * kChunkStateSize], kF32[kChunkRows], sumBuf, false);

                for (uint32_t row = 0U; row < live; ++row) {
                    const uint32_t index = row * kHeads + head;
                    const bool isLastRow = (row + 1U == live);
                    auto qRow = qF32[row * kWidth];
                    auto kRow = kF32[row * kWidth];
                    auto kNextRow = kF32[(isLastRow ? row : (row + 1U)) * kWidth];
                    auto vRow = vHalfCur[row * kWidth];
                    auto yRow = yHalfCur[row * kWidth];

                    ComputeDelta(sumBuf, vRow, scaleUb[index], alphaUb[index], deltaBuf);
                    if (isLastRow && hasNextNext) {
                        SetEv45<PIPE_V, PIPE_MTE1>(qp);
                    }

                    // Chunk 0 (rows 0..63, 32 KiB)
                    if (row != 0U) {
                        WaitEv02<PIPE_MTE3, PIPE_V>(s0);
                    }
                    if (!isLastRow) {
                        UpdateChunkOutAndNextDot<true>(stateRing[s0 * kChunkStateSize], qRow[0], kRow[0], kNextRow[0],
                                                       deltaBuf, alphaUb[index], outBuf, sumBuf, yRow, true, false);
                    } else {
                        UpdateChunkOutAndNextDot<false>(stateRing[s0 * kChunkStateSize], qRow[0], kRow[0], kNextRow[0],
                                                        deltaBuf, alphaUb[index], outBuf, sumBuf, yRow, true, false);
                    }
                    SetEv02<PIPE_V, PIPE_MTE3>(s0);
                    WaitEv02<PIPE_V, PIPE_MTE3>(s0);
                    DataCopy(ckptGm[static_cast<uint64_t>(index) * kStateSize], stateRing[s0 * kChunkStateSize],
                             chunkCopy32K);
                    if (!isLastRow) {
                        SetEv02<PIPE_MTE3, PIPE_V>(s0);
                    } else if (hasNext) {
                        SetEv02<PIPE_MTE3, PIPE_MTE1>(s0);
                        WaitEv01<PIPE_MTE2, PIPE_MTE1>(l1n);
                        WaitEv02<PIPE_MTE3, PIPE_MTE1>(sNext0);
                        DataCopy(stateRing[sNext0 * kChunkStateSize], stateL1[l1n * kStateSize], chunkCopy32K);
                        SetEv02<PIPE_MTE1, PIPE_V>(sNext0);
                    }

                    // Chunk 1 (rows 64..127, 32 KiB)
                    if (row != 0U) {
                        WaitEv02<PIPE_MTE3, PIPE_V>(s1);
                    }
                    if (!isLastRow) {
                        UpdateChunkOutAndNextDot<true>(stateRing[s1 * kChunkStateSize], qRow[kChunkRows],
                                                       kRow[kChunkRows], kNextRow[kChunkRows], deltaBuf, alphaUb[index],
                                                       outBuf, sumBuf, yRow, false, true);
                    } else {
                        UpdateChunkOutAndNextDot<false>(stateRing[s1 * kChunkStateSize], qRow[kChunkRows],
                                                        kRow[kChunkRows], kNextRow[kChunkRows], deltaBuf,
                                                        alphaUb[index], outBuf, sumBuf, yRow, false, true);
                    }
                    SetEv02<PIPE_V, PIPE_MTE3>(s1);
                    WaitEv02<PIPE_V, PIPE_MTE3>(s1);
                    DataCopy(ckptGm[static_cast<uint64_t>(index) * kStateSize + kChunkStateSize],
                             stateRing[s1 * kChunkStateSize], chunkCopy32K);
                    if (!isLastRow) {
                        SetEv02<PIPE_MTE3, PIPE_V>(s1);
                    } else if (hasNext) {
                        if (hasNextNext) {
                            SetEv02<PIPE_MTE3, PIPE_MTE1>(s1);
                        }
                        WaitEv02<PIPE_MTE3, PIPE_MTE1>(s0);
                        DataCopy(stateRing[s0 * kChunkStateSize], stateL1[l1n * kStateSize + kChunkStateSize],
                                 chunkCopy32K);
                        SetEv02<PIPE_MTE1, PIPE_V>(s0);
                        if (head + 3U < kHeads) {
                            SetEv01<PIPE_MTE1, PIPE_MTE2>(l1n);
                        }
                    }
                }

                SetEv45<PIPE_V, PIPE_MTE3>(qp);
                WaitEv45<PIPE_V, PIPE_MTE3>(qp);
                DataCopy(yRecL1[head * kWidth], yHalfCur, storeHeadL1);
                if (hasNextNext) {
                    SetEv45<PIPE_MTE3, PIPE_V>(qp);
                }
            }
            SyncPipe<PIPE_MTE3, PIPE_MTE1>();
            SyncPipe<PIPE_MTE3, PIPE_MTE2>();
            SyncPipe<PIPE_V, PIPE_MTE2>();
            SyncPipe<PIPE_V, PIPE_MTE1>();
        }

        // Phase 3: RMSNorm + Sigmoid(z) Mul + Per-Row INT8 Quantization -> y_a8, y_scale.
        {
            auto ubH = ubF.ReinterpretCast<half>();
            auto yUb = ubH[0];
            auto zUb = ubH[kSlots * kChannels];
            auto gainUb = ubH[2U * kSlots * kChannels];
            auto codesUb = ubF[16512].ReinterpretCast<int8_t>();
            auto stepsUb = ubF[20608];
            auto scratchUb = ubF[20736];

            DataCopy(yUb, yRecL1, live * kChannels);
            DataCopy(zUb, zGm, live * kChannels);
            DataCopy(gainUb, gainGm, kWidth);
            SyncPipe<PIPE_MTE1, PIPE_V>();
            SyncPipe<PIPE_MTE2, PIPE_V>();

            auto* yPtr = reinterpret_cast<__ubuf__ half*>(yUb.GetPhyAddr());
            auto* zPtr = reinterpret_cast<__ubuf__ half*>(zUb.GetPhyAddr());
            auto* gainPtr = reinterpret_cast<__ubuf__ half*>(gainUb.GetPhyAddr());
            auto* codesPtr = reinterpret_cast<__ubuf__ int8_t*>(codesUb.GetPhyAddr());
            auto* stepsPtr = reinterpret_cast<__ubuf__ float*>(stepsUb.GetPhyAddr());
            auto* scratchPtr = reinterpret_cast<__ubuf__ float*>(scratchUb.GetPhyAddr());

            for (uint32_t row = 0U; row < live; ++row) {
                VF_CALL<ProcessGdnRowVF>(yPtr + row * kChannels, zPtr + row * kChannels, gainPtr,
                                         codesPtr + row * kChannels, stepsPtr + row, scratchPtr, data.epsilon);
                if (row + 1U < live) {
                    PipeBarrier<PIPE_V>();
                }
            }
            if (live < data.tokens) {
                auto codesI32 = codesUb.ReinterpretCast<int32_t>();
                Duplicate(codesI32[live * (kChannels / 4U)], int32_t{0}, (data.tokens - live) * (kChannels / 4U));
                SyncPipe<PIPE_V, PIPE_S>();
                for (uint32_t row = live; row < data.tokens; ++row) {
                    stepsUb.SetValue(row, 0.0f);
                }
                SyncPipe<PIPE_S, PIPE_MTE3>();
            }
            SyncPipe<PIPE_V, PIPE_MTE3>();
            DataCopy(yA8Gm[0], codesUb, data.tokens * kChannels);
            DataCopyPad(yScaleGm[0], stepsUb,
                        DataCopyExtParams{1U, static_cast<uint32_t>(data.tokens * sizeof(float)), 0U, 0U, 0U});
            PipeBarrier<PIPE_MTE3>();
            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
        }
    }
}
