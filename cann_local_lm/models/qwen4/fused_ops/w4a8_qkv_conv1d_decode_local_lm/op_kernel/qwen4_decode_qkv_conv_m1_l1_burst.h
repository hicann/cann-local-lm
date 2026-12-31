// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

/*
 * 6-slot coupled (bL1, sL1) quarter-group ring W4a8QkvConv1dDecodeLocalLM (M=1 & M=2..4):
 * - 6 x (128 KiB W4 + 16 KiB scales) = 864 KiB L1 ring; QUARTER_N = 2048 (64 quarter-groups).
 * - Immediate MTE2 re-issue right after Cube/Fixpipe (BEFORE Fold) eliminates M=1/M=4 ring starvation.
 * - M=4 flattens hg x ls into a single qg=0..63 loop (re-issues 128 KiB every slice instead of every 2 slices).
 * - Prefetch state (64 KiB) + filter (64 KiB) into freed 128 KiB slot at qg=58 overlapped with qg=59..63.
 * - Async V_MTE1 release in M=4 Conv1D epilogue overlaps MTE1 with Convolve + SiLU + Gather.
 */
#pragma once

#include "kernel_operator.h"
#include "qwen4_decode_qkv_conv_math.h"

#if defined(__has_include) && __has_include("micro_api/kernel_micro_intf.h")
#include "micro_api/kernel_micro_intf.h"
#endif

namespace qkv_conv_m1_burst {
using AscendC::GlobalTensor;
using AscendC::HardEvent;
using AscendC::LocalTensor;
using AscendC::RoundMode;
#if defined(__has_include) && __has_include("micro_api/kernel_micro_intf.h")
namespace MicroAPI = AscendC::MicroAPI;
#else
namespace MicroAPI = AscendC::Reg;
#endif

constexpr uint32_t GEMV_TILE_N = 256;
constexpr uint32_t CONV_TILE_N = qwen4_narrow_conv_math::kTile;
static_assert(CONV_TILE_N == 512U, "kTile must match 512-channel conv panel");
constexpr uint32_t CHANNELS = 8192;
constexpr uint32_t QUARTER_N = CHANNELS / 4U; // 2048
constexpr uint32_t INPUT_K = 2048;
constexpr uint32_t GROUP_K = 128;
constexpr uint32_t TOTAL_GROUPS = INPUT_K / GROUP_K; // 16
constexpr uint32_t QUARTERS_PER_GROUP = 4U;
constexpr uint32_t TOTAL_QUARTER_GROUPS = TOTAL_GROUPS * QUARTERS_PER_GROUP; // 64
constexpr uint32_t QUARTER_TILES = QUARTER_N / GEMV_TILE_N;                  // 8
constexpr uint32_t A_FRAC_M = 16;
constexpr uint32_t A_FRAC_K = 32;
constexpr uint32_t B_FRAC_N = 16;
constexpr uint32_t B_FRAC_BYTES = 512;
constexpr uint32_t T_ACT = GEMV_TILE_N / B_FRAC_N; // 16
constexpr uint32_t RING_SLOTS = 6;
constexpr uint32_t FULL_ROW_BYTES = 262144;                     // 256 KiB (8192 / 16 * 512)
constexpr uint32_t SLAB_BYTES = 131072;                         // 128 KiB (2 x 64 KiB)
constexpr uint32_t HALF_SLAB_BYTES = 65536;                     // 64 KiB
constexpr uint32_t L0B_TILE_BYTES = GROUP_K * GEMV_TILE_N / 2U; // 16 KiB
constexpr uint32_t TAPS = 4;
constexpr uint32_t SLOTS = 4;
constexpr uint32_t PANEL = TAPS * CONV_TILE_N;    // 2048
constexpr uint32_t STATE_ELEMS = CHANNELS * TAPS; // 32768
constexpr uint32_t LANES_F32 = 64;

constexpr MicroAPI::CastTrait CAST_F32_F16 = {
    MicroAPI::RegLayout::ZERO,
    MicroAPI::SatMode::SAT,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT,
};
constexpr MicroAPI::CastTrait CAST_F16_F32 = {
    MicroAPI::RegLayout::ZERO,
    MicroAPI::SatMode::SAT,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::CAST_NONE,
};

template <HardEvent Ev>
__aicore__ inline void SetRingEv(uint32_t ring)
{
    using namespace AscendC;
    if (ring == 0U) {
        SetFlag<Ev>(EVENT_ID0);
    } else if (ring == 1U) {
        SetFlag<Ev>(EVENT_ID1);
    } else if (ring == 2U) {
        SetFlag<Ev>(EVENT_ID2);
    } else if (ring == 3U) {
        SetFlag<Ev>(EVENT_ID3);
    } else if (ring == 4U) {
        SetFlag<Ev>(EVENT_ID4);
    } else {
        SetFlag<Ev>(EVENT_ID5);
    }
}

template <HardEvent Ev>
__aicore__ inline void WaitRingEv(uint32_t ring)
{
    using namespace AscendC;
    if (ring == 0U) {
        WaitFlag<Ev>(EVENT_ID0);
    } else if (ring == 1U) {
        WaitFlag<Ev>(EVENT_ID1);
    } else if (ring == 2U) {
        WaitFlag<Ev>(EVENT_ID2);
    } else if (ring == 3U) {
        WaitFlag<Ev>(EVENT_ID3);
    } else if (ring == 4U) {
        WaitFlag<Ev>(EVENT_ID4);
    } else {
        WaitFlag<Ev>(EVENT_ID5);
    }
}

__aicore__ inline void QueueQuarterGroup(LocalTensor<int8_t> bL1, LocalTensor<int64_t> sL1, GlobalTensor<int8_t> x2Gm,
                                         GlobalTensor<int64_t> x2ScaleGm, uint32_t qg, uint32_t ring)
{
    using namespace AscendC;
    const uint32_t g = qg >> 2U;
    const uint32_t q = qg & 3U;
    const DataCopyParams burst64K{2, 1024, 0, 0};
    DataCopy(sL1[ring * QUARTER_N],
             x2ScaleGm[static_cast<uint64_t>(g) * CHANNELS + static_cast<uint64_t>(q) * QUARTER_N], QUARTER_N);
    SetRingEv<HardEvent::MTE2_FIX>(ring);
    const uint64_t offA = static_cast<uint64_t>(2U * g) * FULL_ROW_BYTES + static_cast<uint64_t>(q) * HALF_SLAB_BYTES;
    const uint64_t offB = offA + FULL_ROW_BYTES;
    DataCopy(bL1[ring * SLAB_BYTES], x2Gm[offA], burst64K);
    DataCopy(bL1[ring * SLAB_BYTES + HALF_SLAB_BYTES], x2Gm[offB], burst64K);
    SetRingEv<HardEvent::MTE2_MTE1>(ring);
}

__aicore__ inline void FusedCastAcc(LocalTensor<float> accUb, LocalTensor<half> partUb, uint32_t elems, bool isFirst)
{
    using namespace AscendC;
    auto* accPtr = reinterpret_cast<__ubuf__ float*>(accUb.GetPhyAddr());
    auto* partPtr = reinterpret_cast<__ubuf__ half*>(partUb.GetPhyAddr());
    const uint16_t chunks = static_cast<uint16_t>(elems / LANES_F32);
    __VEC_SCOPE__
    {
        auto all = MicroAPI::CreateMask<float>();
        if (isFirst) {
            for (uint16_t j = 0; j < chunks; ++j) {
                MicroAPI::RegTensor<half> pH;
                MicroAPI::RegTensor<float> pF;
                MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(pH, partPtr + j * LANES_F32);
                MicroAPI::Cast<float, half, CAST_F16_F32>(pF, pH, all);
                MicroAPI::DataCopy(accPtr + j * LANES_F32, pF, all);
            }
        } else {
            for (uint16_t j = 0; j < chunks; ++j) {
                MicroAPI::RegTensor<half> pH;
                MicroAPI::RegTensor<float> pF, aF;
                MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(pH, partPtr + j * LANES_F32);
                MicroAPI::Cast<float, half, CAST_F16_F32>(pF, pH, all);
                MicroAPI::DataCopy(aF, accPtr + j * LANES_F32);
                MicroAPI::Add<float>(aF, aF, pF, all);
                MicroAPI::DataCopy(accPtr + j * LANES_F32, aF, all);
            }
        }
    }
}

__aicore__ inline void ActivateMicro(LocalTensor<half> values, uint32_t count)
{
    using namespace AscendC;
    auto* ptr = reinterpret_cast<__ubuf__ half*>(values.GetPhyAddr());
    const uint16_t chunks = static_cast<uint16_t>(count / LANES_F32);
    __VEC_SCOPE__
    {
        auto all = MicroAPI::CreateMask<float>();
        auto allH = MicroAPI::CreateMask<half>();
        MicroAPI::RegTensor<float> ones;
        MicroAPI::Duplicate(ones, 1.0f, all);
        for (uint16_t j = 0; j < chunks; ++j) {
            MicroAPI::RegTensor<half> xH, sH, yH;
            MicroAPI::RegTensor<float> xF, denom, sig;
            MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(xH, ptr + j * LANES_F32);
            MicroAPI::Cast<float, half, CAST_F16_F32>(xF, xH, all);
            MicroAPI::Muls(denom, xF, -1.0f, all);
            MicroAPI::Exp(denom, denom, all);
            MicroAPI::Adds(denom, denom, 1.0f, all);
            MicroAPI::Div(sig, ones, denom, all);
            MicroAPI::Cast<half, float, CAST_F32_F16>(sH, sig, all);
            MicroAPI::Mul(yH, xH, sH, allH);
            MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(ptr + j * LANES_F32, yH, all);
        }
    }
}

__aicore__ inline void BuildConvIndices(LocalTensor<uint32_t> unpackIdx, LocalTensor<uint32_t> packIdx)
{
    using namespace AscendC;
    auto* uDst = reinterpret_cast<__ubuf__ int32_t*>(unpackIdx.GetPhyAddr());
    auto* pDst = reinterpret_cast<__ubuf__ int32_t*>(packIdx.GetPhyAddr());
    for (uint32_t i = 0; i < LANES_F32; ++i) {
        uDst[i] = static_cast<int32_t>(i * 8U);
    }
    for (uint32_t c = 0; c < 16U; ++c) {
        const int32_t b = static_cast<int32_t>(c * 2U);
        pDst[c * 4U + 0U] = b;
        pDst[c * 4U + 1U] = b + 1024;
        pDst[c * 4U + 2U] = b + 2048;
        pDst[c * 4U + 3U] = b + 3072;
    }
    SetFlag<HardEvent::S_V>(EVENT_ID3);
    WaitFlag<HardEvent::S_V>(EVENT_ID3);
    __VEC_SCOPE__
    {
        auto all = MicroAPI::CreateMask<int32_t>();
        MicroAPI::RegTensor<int32_t> uBase, uCur, u1, u2, u3;
        MicroAPI::DataCopy(uBase, uDst);
        for (uint16_t k = 0; k < static_cast<uint16_t>(CONV_TILE_N / LANES_F32); ++k) {
            MicroAPI::Adds(uCur, uBase, static_cast<int32_t>(k * 512U), all);
            MicroAPI::Adds(u1, uCur, int32_t{2}, all);
            MicroAPI::Adds(u2, uCur, int32_t{4}, all);
            MicroAPI::Adds(u3, uCur, int32_t{6}, all);
            const uint32_t off = static_cast<uint32_t>(k) * LANES_F32;
            MicroAPI::DataCopy(uDst + 0U * CONV_TILE_N + off, uCur, all);
            MicroAPI::DataCopy(uDst + 1U * CONV_TILE_N + off, u1, all);
            MicroAPI::DataCopy(uDst + 2U * CONV_TILE_N + off, u2, all);
            MicroAPI::DataCopy(uDst + 3U * CONV_TILE_N + off, u3, all);
        }
        MicroAPI::RegTensor<int32_t> pCur;
        MicroAPI::DataCopy(pCur, pDst);
        for (uint16_t k = 1; k < static_cast<uint16_t>(PANEL / LANES_F32); ++k) {
            MicroAPI::Adds(pCur, pCur, int32_t{32}, all);
            MicroAPI::DataCopy(pDst + static_cast<uint32_t>(k) * LANES_F32, pCur, all);
        }
    }
    PipeBarrier<PIPE_V>();
}

// ============================================================================
// Fast M=2..4 path: 6-slot coupled (bL1, sL1) quarter-group ring + 128 KiB accL1
// + immediate per-slice MTE2 re-issue + async FoldSlice + L1-prefetched Conv1D + MicroAPI SiLU.
// ============================================================================
__aicore__ inline void FoldMultiRowSliceAsync(LocalTensor<float> accL1, LocalTensor<float> accUb,
                                              LocalTensor<half> partUb, LocalTensor<half> outL1, uint32_t st,
                                              uint32_t totalSteps, uint32_t sliceElems, uint32_t sliceStride)
{
    using namespace AscendC;
    const uint32_t pSlot = st & 1U;
    const event_t pEv = (pSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
    const uint32_t pG = st >> 2U;
    const uint32_t pSl = st & 3U;
    if (st >= 2U) {
        WaitFlag<HardEvent::V_MTE1>(pEv);
        WaitFlag<HardEvent::MTE3_V>(pEv);
    }
    if (pG >= 1U && pSl == 0U) {
        WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID7);
    }
    WaitFlag<HardEvent::FIX_MTE1>(pEv);
    DataCopy(partUb[pSlot * sliceStride], outL1[pSlot * sliceStride], sliceElems);
    if (st + 2U < totalSteps) {
        SetFlag<HardEvent::MTE1_FIX>(pEv);
    }
    if (pG >= 1U) {
        WaitFlag<HardEvent::MTE3_MTE1>(pEv);
        DataCopy(accUb[pSlot * sliceStride], accL1[pSl * sliceStride], sliceElems);
    }
    SetFlag<HardEvent::MTE1_V>(pEv);
    WaitFlag<HardEvent::MTE1_V>(pEv);
    FusedCastAcc(accUb[pSlot * sliceStride], partUb[pSlot * sliceStride], sliceElems, pG == 0U);
    if (st + 2U < totalSteps) {
        SetFlag<HardEvent::V_MTE1>(pEv);
    }
    SetFlag<HardEvent::V_MTE3>(pEv);
    WaitFlag<HardEvent::V_MTE3>(pEv);
    DataCopy(accL1[pSl * sliceStride], accUb[pSlot * sliceStride], sliceElems);
    if (st >= 2U && st + 2U < totalSteps) {
        SetFlag<HardEvent::MTE3_MTE1>(pEv);
    }
    if (st + 2U < totalSteps) {
        SetFlag<HardEvent::MTE3_V>(pEv);
    }
    if (pSl == 3U && pG + 1U < TOTAL_GROUPS) {
        SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID7);
    }
}

__aicore__ inline void RunMultiRowQkvConvL1Burst(GM_ADDR x1Addr, GM_ADDR x2Addr, GM_ADDR biasAddr, GM_ADDR x1ScaleAddr,
                                                 GM_ADDR x2ScaleAddr, GM_ADDR stateAddr, GM_ADDR filterAddr,
                                                 GM_ADDR yAddr, GM_ADDR nextStateAddr, uint32_t m, uint32_t slotIdx,
                                                 uint32_t hasBias)
{
    using namespace AscendC;
    GlobalTensor<int8_t> x1Gm, x2Gm;
    GlobalTensor<half> biasGm, stateGm, filterGm, yGm, nextGm;
    GlobalTensor<float> x1ScaleGm;
    GlobalTensor<int64_t> x2ScaleGm;
    x1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1Addr));
    x2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2Addr));
    biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(biasAddr));
    x1ScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x1ScaleAddr));
    x2ScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(x2ScaleAddr));
    stateGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(stateAddr), static_cast<uint64_t>(SLOTS) * STATE_ELEMS);
    filterGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(filterAddr), STATE_ELEMS);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(yAddr));
    nextGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(nextStateAddr), static_cast<uint64_t>(SLOTS) * STATE_ELEMS);

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    LocalMemAllocator<Hardware::UB> ub;

    constexpr uint32_t SLICE_N = QUARTER_N;                     // 2048
    constexpr uint32_t SLICES_PER_G = CHANNELS / SLICE_N;       // 4
    constexpr uint32_t TILES_PER_SLICE = SLICE_N / GEMV_TILE_N; // 8
    constexpr uint32_t TOTAL_STEPS = TOTAL_QUARTER_GROUPS;      // 64

    // L1: 128K accL1 (aliases aL1 in prologue) + 96K sL1 (6x16K) + 32K outL1 (2x16K) + 768K bL1 (6x128K) = 1024 KiB
    auto accL1 = l1.Alloc<TPosition::A1, float, SLOTS * CHANNELS>();
    auto aL1 = accL1.ReinterpretCast<int8_t>();
    auto sL1 = l1.Alloc<TPosition::A1, int64_t, RING_SLOTS * QUARTER_N>();
    auto outL1 = l1.Alloc<TPosition::C1, half, 2U * SLOTS * SLICE_N>();
    auto bL1 = l1.Alloc<TPosition::B1, int8_t, RING_SLOTS * SLAB_BYTES>();

    auto aL0 = l0a.Alloc<TPosition::A2, int8_t, INPUT_K * A_FRAC_M>();
    auto bL0 = l0b.Alloc<TPosition::B2, int8_t, 2U * L0B_TILE_BYTES>();
    auto cL0 = l0c.Alloc<TPosition::CO1, int32_t, 2U * A_FRAC_M * GEMV_TILE_N>();

    // UB: 64K accUb(2x32K) + 32K partUb(2x16K) + 16K biasUb + 8K history + 4K weights + 320B = 124.3 KiB <= 128 KiB
    auto accUb = ub.Alloc<float>(2U * SLOTS * SLICE_N);
    auto partUb = ub.Alloc<half>(2U * SLOTS * SLICE_N);
    auto biasUb = ub.Alloc<half>(CHANNELS);
    auto historyUb = ub.Alloc<half>((TAPS + SLOTS) * CONV_TILE_N);
    auto weightsUb = ub.Alloc<half>(PANEL);
    auto x1ScaleUb = ub.Alloc<float>(16U);
    auto x1ScaleBlocks = ub.Alloc<float>(64U);

    DataCopyExtParams x1sP{1, static_cast<uint32_t>(m * sizeof(float)), 0, 0, 0};
    DataCopyPad(x1ScaleUb, x1ScaleGm[0], x1sP, DataCopyPadExtParams<float>());
    if (hasBias != 0U) {
        DataCopy(biasUb, biasGm[0], CHANNELS);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID7);

    Nd2NzParams nd2nz{};
    nd2nz.ndNum = 1;
    nd2nz.nValue = static_cast<uint16_t>(m);
    nd2nz.dValue = INPUT_K;
    nd2nz.srcDValue = INPUT_K;
    nd2nz.dstNzC0Stride = A_FRAC_M;
    nd2nz.dstNzNStride = 1;
    DataCopy(aL1, x1Gm[0], nd2nz);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);

    // Prime 6 coupled (bL1, sL1) quarter-group slots: qg = 0..5 (864 KiB in flight!)
    for (uint32_t p = 0; p < RING_SLOTS; ++p) {
        QueueQuarterGroup(bL1, sL1, x2Gm, x2ScaleGm, p, p);
    }

    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
    LoadData2DParams loadA{};
    loadA.startIndex = 0;
    loadA.repeatTimes = INPUT_K / A_FRAC_K;
    loadA.srcStride = 1;
    LoadData(aL0[0], aL1[0], loadA);
    SetFlag<HardEvent::MTE1_M>(EVENT_ID7);
    WaitFlag<HardEvent::MTE1_M>(EVENT_ID7); // aL1 is now free for accL1!

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);
    Brcb(x1ScaleBlocks, x1ScaleUb, 1, {1, 8});
    PipeBarrier<PIPE_V>();

    LoadData2DParams loadB{};
    loadB.repeatTimes = T_ACT;
    loadB.srcStride = 1;

    FixpipeParamsV220 fixParams{};
    fixParams.mSize = static_cast<uint16_t>(m);
    fixParams.nSize = GEMV_TILE_N;
    fixParams.srcStride = A_FRAC_M;
    fixParams.dstStride = SLICE_N;
    fixParams.ndNum = 1;
    fixParams.quantPre = QuantMode_t::VDEQF16;

    auto sU64 = sL1.ReinterpretCast<uint64_t>();
    const uint32_t sliceElems = m * SLICE_N;
    const uint32_t sliceStride = SLOTS * SLICE_N;

    SetFlag<HardEvent::FIX_MTE1>(EVENT_ID2);
    SetFlag<HardEvent::FIX_MTE1>(EVENT_ID3);
    SetFlag<HardEvent::FIX_M>(EVENT_ID2);
    SetFlag<HardEvent::FIX_M>(EVENT_ID3);

    constexpr uint32_t convPrefetchQg = TOTAL_STEPS - RING_SLOTS;      // 58
    constexpr uint32_t convPrefetchRing = convPrefetchQg % RING_SLOTS; // 4

    for (uint32_t qg = 0; qg < TOTAL_STEPS; ++qg) {
        const uint32_t g = qg >> 2U;
        const uint32_t ring = qg % RING_SLOTS;
        const uint32_t outSlot = qg & 1U;
        const event_t outEv = (outSlot == 0U) ? EVENT_ID0 : EVENT_ID1;

        const uint32_t aOff = g * GROUP_K * A_FRAC_M;
        const uint32_t sBase = ring * QUARTER_N;
        const uint32_t bBaseA = ring * SLAB_BYTES;
        const uint32_t bBaseB = bBaseA + HALF_SLAB_BYTES;
        const uint32_t outBase = outSlot * sliceStride;

        WaitRingEv<HardEvent::MTE2_FIX>(ring);
        WaitRingEv<HardEvent::MTE2_MTE1>(ring);
        if (qg >= 2U) {
            WaitFlag<HardEvent::MTE1_FIX>(outEv);
        }

        // 1-ahead bL0[0] prefetch; ZERO HardEvent::M_MTE1 (bL0[slot] freed via FIX_MTE1 after Fixpipe!)
        WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID2);
        LoadData(bL0[0], bL1[bBaseA], loadB);
        LoadData(bL0[T_ACT * B_FRAC_BYTES], bL1[bBaseB], loadB);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID2);

        for (uint32_t lt = 0; lt < TILES_PER_SLICE; ++lt) {
            const uint32_t slot = lt & 1U;
            const event_t tEv = (slot == 0U) ? EVENT_ID2 : EVENT_ID3;

            WaitFlag<HardEvent::MTE1_M>(tEv);
            WaitFlag<HardEvent::FIX_M>(tEv);
            auto cTile = cL0[slot * A_FRAC_M * GEMV_TILE_N];
            mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cTile.GetPhyAddr()),
                     reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + aOff),
                     reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + slot * L0B_TILE_BYTES), 0,
                     static_cast<uint16_t>(A_FRAC_M), static_cast<uint16_t>(GROUP_K),
                     static_cast<uint16_t>(GEMV_TILE_N), 0, false, false, true);
            SetFlag<HardEvent::M_FIX>(tEv);

            if (lt >= 1U) {
                const uint32_t pSlot = slot ^ 1U;
                const event_t pEv = (pSlot == 0U) ? EVENT_ID2 : EVENT_ID3;
                WaitFlag<HardEvent::M_FIX>(pEv);
                Fixpipe(outL1[outBase + (lt - 1U) * GEMV_TILE_N], cL0[pSlot * A_FRAC_M * GEMV_TILE_N],
                        sU64[sBase + (lt - 1U) * GEMV_TILE_N], fixParams);
                SetFlag<HardEvent::FIX_M>(pEv);
                SetFlag<HardEvent::FIX_MTE1>(pEv);
            }

            if (lt + 1U < TILES_PER_SLICE) {
                const uint32_t nextSlot = slot ^ 1U;
                const event_t nextEv = (nextSlot == 0U) ? EVENT_ID2 : EVENT_ID3;
                const uint32_t nextColBytes = (lt + 1U) * T_ACT * B_FRAC_BYTES;
                WaitFlag<HardEvent::FIX_MTE1>(nextEv);
                LoadData(bL0[nextSlot * L0B_TILE_BYTES], bL1[bBaseA + nextColBytes], loadB);
                LoadData(bL0[nextSlot * L0B_TILE_BYTES + T_ACT * B_FRAC_BYTES], bL1[bBaseB + nextColBytes], loadB);
                SetFlag<HardEvent::MTE1_M>(nextEv);
            }
        }
        WaitFlag<HardEvent::M_FIX>(EVENT_ID3);
        Fixpipe(outL1[outBase + (TILES_PER_SLICE - 1U) * GEMV_TILE_N], cL0[A_FRAC_M * GEMV_TILE_N],
                sU64[sBase + (TILES_PER_SLICE - 1U) * GEMV_TILE_N], fixParams);
        SetFlag<HardEvent::FIX_M>(EVENT_ID3);
        SetFlag<HardEvent::FIX_MTE1>(EVENT_ID3);
        SetFlag<HardEvent::FIX_MTE1>(outEv);

        // Immediately re-issue next quarter-group DMA BEFORE FoldMultiRowSliceAsync!
        if (qg + RING_SLOTS < TOTAL_STEPS) {
            SetRingEv<HardEvent::MTE1_MTE2>(ring);
            WaitRingEv<HardEvent::MTE1_MTE2>(ring);
            SetRingEv<HardEvent::FIX_MTE2>(ring);
            WaitRingEv<HardEvent::FIX_MTE2>(ring);
            QueueQuarterGroup(bL1, sL1, x2Gm, x2ScaleGm, qg + RING_SLOTS, ring);
        } else if (qg == convPrefetchQg) {
            SetRingEv<HardEvent::MTE1_MTE2>(ring);
            WaitRingEv<HardEvent::MTE1_MTE2>(ring);
            auto convL1 = bL1[ring * SLAB_BYTES].ReinterpretCast<half>();
            const DataCopyParams burst64K{2, 1024, 0, 0};
            DataCopy(convL1[0], stateGm[static_cast<uint64_t>(slotIdx) * STATE_ELEMS], burst64K);
            DataCopy(convL1[STATE_ELEMS], filterGm[0], burst64K);
            SetRingEv<HardEvent::MTE2_MTE1>(ring);
        }

        if (qg >= 1U) {
            FoldMultiRowSliceAsync(accL1, accUb, partUb, outL1, qg - 1U, TOTAL_STEPS, sliceElems, sliceStride);
        }
    }

    FoldMultiRowSliceAsync(accL1, accUb, partUb, outL1, TOTAL_STEPS - 1U, TOTAL_STEPS, sliceElems, sliceStride);
    SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID7);
    WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID7);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
    SetFlag<HardEvent::V_S>(EVENT_ID3);
    WaitFlag<HardEvent::V_S>(EVENT_ID3);

    WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID2);
    WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID3);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID3);

    // Double-buffered Conv1D + SiLU epilogue over 4 slices x 4 conv tiles (512 cols each)
    auto idxUb = accUb[sliceStride].ReinterpretCast<uint32_t>();          // 16 KiB (2 * PANEL uint32)
    auto rawStateUb = accUb[sliceStride + 4096U].ReinterpretCast<half>(); // +16K, 4 KiB
    auto rawFilterUb = rawStateUb[PANEL];                                 // +20K, 4 KiB
    auto yTileBase = rawFilterUb[PANEL];                                  // +24K, 8 KiB (2 x SLOTS*CONV_TILE_N)
    auto ckptBase = partUb;                                               // 32 KiB (2 x SLOTS*PANEL)

    BuildConvIndices(idxUb, idxUb[PANEL]);
    WaitRingEv<HardEvent::MTE2_MTE1>(convPrefetchRing);
    auto convL1 = bL1[convPrefetchRing * SLAB_BYTES].ReinterpretCast<half>();

    constexpr uint16_t yBlocks = CONV_TILE_N * sizeof(half) / 32U;
    constexpr uint16_t yGap = (CHANNELS - CONV_TILE_N) * sizeof(half) / 32U;
    const DataCopyParams yStoreP{static_cast<uint16_t>(m), yBlocks, 0, yGap};

    constexpr uint16_t nsBlocks = PANEL * sizeof(half) / 32U;
    constexpr uint16_t nsGap = (STATE_ELEMS - PANEL) * sizeof(half) / 32U;
    const DataCopyParams nsStoreP{static_cast<uint16_t>(m), nsBlocks, 0, nsGap};

    for (uint32_t sl = 0; sl < SLICES_PER_G; ++sl) {
        if (sl >= 1U) {
            SetFlag<HardEvent::V_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE1>(EVENT_ID0);
        }
        DataCopy(accUb[0], accL1[sl * sliceStride], sliceElems);
        SetFlag<HardEvent::MTE1_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_V>(EVENT_ID0);

        for (uint32_t sub = 0; sub < 4U; ++sub) {
            const uint32_t ti = sl * 4U + sub;
            const uint32_t col = ti * CONV_TILE_N;
            const uint32_t buf = ti & 1U;
            const event_t outEv = (buf == 0U) ? EVENT_ID2 : EVENT_ID3;

            if (ti >= 1U) {
                WaitFlag<HardEvent::V_MTE1>(EVENT_ID1);
            }
            DataCopy(rawStateUb[0], convL1[ti * PANEL], PANEL);
            DataCopy(rawFilterUb[0], convL1[STATE_ELEMS + ti * PANEL], PANEL);
            SetFlag<HardEvent::MTE1_V>(EVENT_ID1);

            {
                auto* accPtr = reinterpret_cast<__ubuf__ float*>(accUb.GetPhyAddr());
                auto* scalePtr = reinterpret_cast<__ubuf__ float*>(x1ScaleBlocks.GetPhyAddr());
                auto* biasPtr = reinterpret_cast<__ubuf__ half*>(biasUb[col].GetPhyAddr());
                auto* dstPtr = reinterpret_cast<__ubuf__ half*>(historyUb[PANEL].GetPhyAddr());
                const uint16_t activeRows = static_cast<uint16_t>(m);
                constexpr uint16_t chunks = CONV_TILE_N / LANES_F32;
                __VEC_SCOPE__
                {
                    auto all = MicroAPI::CreateMask<float>();
                    for (uint16_t row = 0; row < activeRows; ++row) {
                        MicroAPI::RegTensor<float> sReg;
                        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(sReg, scalePtr + row * 8U);
                        for (uint16_t j = 0; j < chunks; ++j) {
                            MicroAPI::RegTensor<float> aF, bF;
                            MicroAPI::RegTensor<half> bH, pH;
                            MicroAPI::DataCopy(aF, accPtr + row * SLICE_N + sub * CONV_TILE_N + j * LANES_F32);
                            MicroAPI::Mul<float>(aF, aF, sReg, all);
                            if (hasBias != 0U) {
                                MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(bH,
                                                                                              biasPtr + j * LANES_F32);
                                MicroAPI::Cast<float, half, CAST_F16_F32>(bF, bH, all);
                                MicroAPI::Add<float>(aF, aF, bF, all);
                            }
                            MicroAPI::Cast<half, float, CAST_F32_F16>(pH, aF, all);
                            MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(
                                dstPtr + row * CONV_TILE_N + j * LANES_F32, pH, all);
                        }
                    }
                }
            }

            WaitFlag<HardEvent::MTE1_V>(EVENT_ID1);
            Gather(historyUb, rawStateUb, idxUb, 0, PANEL);
            Gather(weightsUb, rawFilterUb, idxUb, 0, PANEL);
            if (ti + 1U < CHANNELS / CONV_TILE_N) {
                SetFlag<HardEvent::V_MTE1>(EVENT_ID1);
            }
            PipeBarrier<PIPE_V>();

            if (ti >= 2U) {
                WaitFlag<HardEvent::MTE3_V>(outEv);
            }
            auto yTileBuf = yTileBase[buf * SLOTS * CONV_TILE_N];
            auto ckptBuf = ckptBase[buf * SLOTS * PANEL];
            qwen4_narrow_conv_math::Convolve(historyUb[CONV_TILE_N], weightsUb, yTileBuf, static_cast<uint16_t>(m));
            PipeBarrier<PIPE_V>();
            ActivateMicro(yTileBuf, m * CONV_TILE_N);
            for (uint32_t row = 0; row < m; ++row) {
                Gather(ckptBuf[row * PANEL], historyUb[(row + 1U) * CONV_TILE_N], idxUb[PANEL], 0, PANEL);
            }
            SetFlag<HardEvent::V_MTE3>(outEv);
            WaitFlag<HardEvent::V_MTE3>(outEv);
            DataCopy(yGm[col], yTileBuf, yStoreP);
            DataCopy(nextGm[static_cast<uint64_t>(col) * TAPS], ckptBuf, nsStoreP);
            if (ti + 2U < CHANNELS / CONV_TILE_N) {
                SetFlag<HardEvent::MTE3_V>(outEv);
            }
        }
    }
    PipeBarrier<PIPE_MTE3>();
}

// ============================================================================
// Interleaved Contiguous Block + Inline FP16 Scale (TILING_KEY = 1)
// Identical packing layout to GemvW4a8LocalLM TK=1 (chunkN=2048, unitBytes=135,168 B):
//   cIdx = 0..3 outer (4 x 2048 cols), g = 0..15 inner (uIdx = cIdx*16 + g, 64 units)
//   Eliminates accL1<->accUb ping-pong during GEMV (accumulates all 16 groups in UB!)
//   Eliminates MTE2_FIX, FIX_MTE2, and M_MTE1; 5-ahead async 6-slot ring + sDiv16.
// ============================================================================
constexpr uint32_t PACK_CHUNK_BYTES = 135168U; // 2048 * 66 = 131072 W4 + 4096 FP16 scales

__aicore__ inline void IssuePackedQkvOrZUnit(LocalTensor<int8_t> bL1, const GlobalTensor<int8_t>& packedGm,
                                             const GlobalTensor<int8_t>& zPackedGm, uint32_t uIdx, uint32_t ring)
{
    using namespace AscendC;
    const DataCopyParams burstP{16, static_cast<uint16_t>(PACK_CHUNK_BYTES / 512U), 0, 0};
    if (uIdx < TOTAL_QUARTER_GROUPS) {
        const uint64_t srcOff = static_cast<uint64_t>(uIdx) * PACK_CHUNK_BYTES;
        DataCopy(bL1[ring * PACK_CHUNK_BYTES], packedGm[srcOff], burstP);
    } else {
        const uint64_t srcOff = static_cast<uint64_t>(uIdx - TOTAL_QUARTER_GROUPS) * PACK_CHUNK_BYTES;
        DataCopy(bL1[ring * PACK_CHUNK_BYTES], zPackedGm[srcOff], burstP);
    }
    SetRingEv<HardEvent::MTE2_MTE1>(ring);
}

__aicore__ inline void SweepQkvTiles3Slot(LocalTensor<int8_t> aL0, LocalTensor<int8_t> bL1, LocalTensor<int8_t> bL0,
                                          LocalTensor<int32_t> cL0, LocalTensor<uint64_t> sDiv16,
                                          LocalTensor<half> outL1, uint32_t aOff, uint32_t bBase, uint32_t outBase,
                                          uint32_t nTiles, const AscendC::LoadData2DParams& loadB32,
                                          const AscendC::FixpipeParamsV220& fixParams)
{
    using namespace AscendC;
    // 3-slot bL0 (48 KiB <= 64 KiB) with DEFER_B=2 via M_MTE1 (EVENT_ID2/3/4)
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
    LoadData(bL0[0], bL1[bBase], loadB32);
    SetFlag<HardEvent::MTE1_M>(EVENT_ID2);
    if (nTiles >= 2U) {
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
        LoadData(bL0[L0B_TILE_BYTES], bL1[bBase + L0B_TILE_BYTES], loadB32);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID3);
    }

    uint32_t curB = 0U;
    uint32_t nxtB2 = 2U;
    for (uint32_t lt = 0; lt < nTiles; ++lt) {
        const uint32_t cSlot = lt & 1U;
        const event_t cEv = (cSlot == 0U) ? EVENT_ID2 : EVENT_ID3;
        const event_t bEv = (curB == 0U) ? EVENT_ID2 : ((curB == 1U) ? EVENT_ID3 : EVENT_ID4);

        if (lt + 2U < nTiles) {
            const event_t nbEv = (nxtB2 == 0U) ? EVENT_ID2 : ((nxtB2 == 1U) ? EVENT_ID3 : EVENT_ID4);
            WaitFlag<HardEvent::M_MTE1>(nbEv);
            LoadData(bL0[nxtB2 * L0B_TILE_BYTES], bL1[bBase + (lt + 2U) * L0B_TILE_BYTES], loadB32);
            SetFlag<HardEvent::MTE1_M>(nbEv);
        }

        WaitFlag<HardEvent::MTE1_M>(bEv);
        WaitFlag<HardEvent::FIX_M>(cEv);
        auto cTile = cL0[cSlot * A_FRAC_M * GEMV_TILE_N];
        mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cTile.GetPhyAddr()),
                 reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + aOff),
                 reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + curB * L0B_TILE_BYTES), 0,
                 static_cast<uint16_t>(A_FRAC_M), static_cast<uint16_t>(GROUP_K), static_cast<uint16_t>(GEMV_TILE_N), 0,
                 false, false, true);
        SetFlag<HardEvent::M_MTE1>(bEv);
        SetFlag<HardEvent::M_FIX>(cEv);

        if (lt >= 1U) {
            const uint32_t prevCSlot = cSlot ^ 1U;
            const event_t prevCEv = (prevCSlot == 0U) ? EVENT_ID2 : EVENT_ID3;
            WaitFlag<HardEvent::M_FIX>(prevCEv);
            Fixpipe(outL1[outBase + (lt - 1U) * GEMV_TILE_N], cL0[prevCSlot * A_FRAC_M * GEMV_TILE_N], sDiv16[0],
                    fixParams);
            SetFlag<HardEvent::FIX_M>(prevCEv);
        }

        curB = (curB == 2U) ? 0U : (curB + 1U);
        nxtB2 = (nxtB2 == 2U) ? 0U : (nxtB2 + 1U);
    }
    const uint32_t lastCSlot = (nTiles - 1U) & 1U;
    const event_t lastCEv = (lastCSlot == 0U) ? EVENT_ID2 : EVENT_ID3;
    WaitFlag<HardEvent::M_FIX>(lastCEv);
    Fixpipe(outL1[outBase + (nTiles - 1U) * GEMV_TILE_N], cL0[lastCSlot * A_FRAC_M * GEMV_TILE_N], sDiv16[0],
            fixParams);
    SetFlag<HardEvent::FIX_M>(lastCEv);
}

__aicore__ inline void IssuePackedQkvUnit(LocalTensor<int8_t> bL1, const GlobalTensor<int8_t>& packedGm, uint32_t uIdx,
                                          uint32_t ring)
{
    using namespace AscendC;
    const uint64_t srcOff = static_cast<uint64_t>(uIdx) * PACK_CHUNK_BYTES;
    const DataCopyParams burstP{16, static_cast<uint16_t>(PACK_CHUNK_BYTES / 512U), 0, 0};
    DataCopy(bL1[ring * PACK_CHUNK_BYTES], packedGm[srcOff], burstP);
    SetRingEv<HardEvent::MTE2_MTE1>(ring);
}

__aicore__ inline void FoldQkvSliceScaledUb(LocalTensor<float> accUb, LocalTensor<half> partUb,
                                            LocalTensor<half> scaleUb, LocalTensor<half> outL1, uint32_t uIdx,
                                            uint32_t totalSteps, uint32_t gIdx, uint32_t m, uint32_t sliceElems,
                                            uint32_t sliceStride)
{
    using namespace AscendC;
    const uint32_t pSlot = uIdx & 1U;
    const event_t pEv = (pSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
    const uint32_t partBase = pSlot * sliceStride;
    const uint16_t n16 = static_cast<uint16_t>(QUARTER_N);

    WaitFlag<HardEvent::FIX_MTE1>(pEv);
    DataCopy(partUb[partBase], outL1[partBase], sliceElems);
    if (uIdx + 2U < totalSteps) {
        SetFlag<HardEvent::MTE1_FIX>(pEv);
    }
    SetFlag<HardEvent::MTE1_V>(pEv);
    WaitFlag<HardEvent::MTE1_V>(pEv);

    auto* scPtr = reinterpret_cast<__ubuf__ half*>(scaleUb[pSlot * QUARTER_N].GetPhyAddr());
    if (m == 4U) {
        auto* acc0 = reinterpret_cast<__ubuf__ float*>(accUb[0].GetPhyAddr());
        auto* acc1 = reinterpret_cast<__ubuf__ float*>(accUb[QUARTER_N].GetPhyAddr());
        auto* acc2 = reinterpret_cast<__ubuf__ float*>(accUb[2U * QUARTER_N].GetPhyAddr());
        auto* acc3 = reinterpret_cast<__ubuf__ float*>(accUb[3U * QUARTER_N].GetPhyAddr());
        auto* src0 = reinterpret_cast<__ubuf__ half*>(partUb[partBase].GetPhyAddr());
        auto* src1 = reinterpret_cast<__ubuf__ half*>(partUb[partBase + QUARTER_N].GetPhyAddr());
        auto* src2 = reinterpret_cast<__ubuf__ half*>(partUb[partBase + 2U * QUARTER_N].GetPhyAddr());
        auto* src3 = reinterpret_cast<__ubuf__ half*>(partUb[partBase + 3U * QUARTER_N].GetPhyAddr());
        if (gIdx == 0U) {
            __VEC_SCOPE__
            {
                auto all = MicroAPI::CreateMask<float>();
                for (uint16_t i = 0; i < n16; i += LANES_F32) {
                    MicroAPI::RegTensor<half> sh, vh;
                    MicroAPI::RegTensor<float> s, v;
                    MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(sh, scPtr + i);
                    MicroAPI::Cast<float, half, CAST_F16_F32>(s, sh, all);
                    MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(vh, src0 + i);
                    MicroAPI::Cast<float, half, CAST_F16_F32>(v, vh, all);
                    MicroAPI::Mul(v, v, s, all);
                    MicroAPI::DataCopy(acc0 + i, v, all);
                    MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(vh, src1 + i);
                    MicroAPI::Cast<float, half, CAST_F16_F32>(v, vh, all);
                    MicroAPI::Mul(v, v, s, all);
                    MicroAPI::DataCopy(acc1 + i, v, all);
                    MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(vh, src2 + i);
                    MicroAPI::Cast<float, half, CAST_F16_F32>(v, vh, all);
                    MicroAPI::Mul(v, v, s, all);
                    MicroAPI::DataCopy(acc2 + i, v, all);
                    MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(vh, src3 + i);
                    MicroAPI::Cast<float, half, CAST_F16_F32>(v, vh, all);
                    MicroAPI::Mul(v, v, s, all);
                    MicroAPI::DataCopy(acc3 + i, v, all);
                }
            }
        } else {
            __VEC_SCOPE__
            {
                auto all = MicroAPI::CreateMask<float>();
                for (uint16_t i = 0; i < n16; i += LANES_F32) {
                    MicroAPI::RegTensor<half> sh, vh;
                    MicroAPI::RegTensor<float> s, v, a;
                    MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(sh, scPtr + i);
                    MicroAPI::Cast<float, half, CAST_F16_F32>(s, sh, all);
                    MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(vh, src0 + i);
                    MicroAPI::Cast<float, half, CAST_F16_F32>(v, vh, all);
                    MicroAPI::Mul(v, v, s, all);
                    MicroAPI::DataCopy(a, acc0 + i);
                    MicroAPI::Add(a, a, v, all);
                    MicroAPI::DataCopy(acc0 + i, a, all);
                    MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(vh, src1 + i);
                    MicroAPI::Cast<float, half, CAST_F16_F32>(v, vh, all);
                    MicroAPI::Mul(v, v, s, all);
                    MicroAPI::DataCopy(a, acc1 + i);
                    MicroAPI::Add(a, a, v, all);
                    MicroAPI::DataCopy(acc1 + i, a, all);
                    MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(vh, src2 + i);
                    MicroAPI::Cast<float, half, CAST_F16_F32>(v, vh, all);
                    MicroAPI::Mul(v, v, s, all);
                    MicroAPI::DataCopy(a, acc2 + i);
                    MicroAPI::Add(a, a, v, all);
                    MicroAPI::DataCopy(acc2 + i, a, all);
                    MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(vh, src3 + i);
                    MicroAPI::Cast<float, half, CAST_F16_F32>(v, vh, all);
                    MicroAPI::Mul(v, v, s, all);
                    MicroAPI::DataCopy(a, acc3 + i);
                    MicroAPI::Add(a, a, v, all);
                    MicroAPI::DataCopy(acc3 + i, a, all);
                }
            }
        }
    } else {
        for (uint32_t r = 0; r < m; ++r) {
            auto* acc = reinterpret_cast<__ubuf__ float*>(accUb[r * QUARTER_N].GetPhyAddr());
            auto* src = reinterpret_cast<__ubuf__ half*>(partUb[partBase + r * QUARTER_N].GetPhyAddr());
            if (gIdx == 0U) {
                __VEC_SCOPE__
                {
                    auto all = MicroAPI::CreateMask<float>();
                    for (uint16_t i = 0; i < n16; i += LANES_F32) {
                        MicroAPI::RegTensor<half> sh, vh;
                        MicroAPI::RegTensor<float> s, v;
                        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(sh, scPtr + i);
                        MicroAPI::Cast<float, half, CAST_F16_F32>(s, sh, all);
                        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(vh, src + i);
                        MicroAPI::Cast<float, half, CAST_F16_F32>(v, vh, all);
                        MicroAPI::Mul(v, v, s, all);
                        MicroAPI::DataCopy(acc + i, v, all);
                    }
                }
            } else {
                __VEC_SCOPE__
                {
                    auto all = MicroAPI::CreateMask<float>();
                    for (uint16_t i = 0; i < n16; i += LANES_F32) {
                        MicroAPI::RegTensor<half> sh, vh;
                        MicroAPI::RegTensor<float> s, v, a;
                        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(sh, scPtr + i);
                        MicroAPI::Cast<float, half, CAST_F16_F32>(s, sh, all);
                        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(vh, src + i);
                        MicroAPI::Cast<float, half, CAST_F16_F32>(v, vh, all);
                        MicroAPI::Mul(v, v, s, all);
                        MicroAPI::DataCopy(a, acc + i);
                        MicroAPI::Add(a, a, v, all);
                        MicroAPI::DataCopy(acc + i, a, all);
                    }
                }
            }
        }
    }
    if (uIdx + 2U < totalSteps) {
        SetFlag<HardEvent::V_MTE1>(pEv);
    }
}

__aicore__ inline void RunMultiRowQkvConvInterleavedInlineScale(GM_ADDR x1Addr, GM_ADDR packedAddr, GM_ADDR biasAddr,
                                                                GM_ADDR x1ScaleAddr, GM_ADDR stateAddr,
                                                                GM_ADDR filterAddr, GM_ADDR yAddr,
                                                                GM_ADDR nextStateAddr, uint32_t m, uint32_t slotIdx,
                                                                uint32_t hasBias, GM_ADDR zPackedAddr = nullptr,
                                                                GM_ADDR zOutAddr = nullptr)
{
    using namespace AscendC;
    const bool hasZ = (zPackedAddr != nullptr && zOutAddr != nullptr);
    GlobalTensor<int8_t> x1Gm, packedGm, zPackedGm;
    GlobalTensor<half> biasGm, stateGm, filterGm, yGm, nextGm, zOutGm;
    GlobalTensor<float> x1ScaleGm;
    x1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1Addr));
    packedGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(packedAddr));
    if (hasZ) {
        zPackedGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(zPackedAddr));
        zOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(zOutAddr));
    }
    biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(biasAddr));
    x1ScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x1ScaleAddr));
    stateGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(stateAddr), static_cast<uint64_t>(SLOTS) * STATE_ELEMS);
    filterGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(filterAddr), STATE_ELEMS);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(yAddr));
    nextGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(nextStateAddr), static_cast<uint64_t>(SLOTS) * STATE_ELEMS);

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    LocalMemAllocator<Hardware::UB> ub;

    constexpr uint32_t SLICE_N = QUARTER_N;                     // 2048
    constexpr uint32_t SLICES_PER_G = CHANNELS / SLICE_N;       // 4
    constexpr uint32_t TILES_PER_SLICE = SLICE_N / GEMV_TILE_N; // 8
    constexpr uint32_t TOTAL_STEPS = TOTAL_QUARTER_GROUPS;      // 64
    constexpr uint32_t Z_SLICES = 2U;                           // Z_proj N=4096 = 2 x 2048
    constexpr uint32_t Z_STEPS = Z_SLICES * TOTAL_GROUPS;       // 32
    const uint32_t totalRingUnits = TOTAL_STEPS + (hasZ ? Z_STEPS : 0U);

    // L1: 128K accL1 (aliases aL1) + 2K sDiv16 + 32K outL1 + 792K bL1 (6x135168B) = 954 KiB <= 1024 KiB
    auto accL1 = l1.Alloc<TPosition::A1, float, SLOTS * CHANNELS>();
    auto aL1 = accL1.ReinterpretCast<int8_t>();
    auto sDiv16 = l1.Alloc<TPosition::A1, uint64_t, GEMV_TILE_N>();
    auto outL1 = l1.Alloc<TPosition::C1, half, 2U * SLOTS * SLICE_N>();
    auto bL1 = l1.Alloc<TPosition::B1, int8_t, RING_SLOTS * PACK_CHUNK_BYTES>();

    auto aL0 = l0a.Alloc<TPosition::A2, int8_t, INPUT_K * A_FRAC_M>();
    auto bL0 = l0b.Alloc<TPosition::B2, int8_t, 3U * L0B_TILE_BYTES>();
    auto cL0 = l0c.Alloc<TPosition::CO1, int32_t, 2U * A_FRAC_M * GEMV_TILE_N>();

    // UB: 64K accUb + 32K partUb + 16K biasUb + 8K historyUb (aliases scaleUb during GEMV!) + 4K weightsUb + 320B =
    // 124.3 KiB
    auto accUb = ub.Alloc<float>(2U * SLOTS * SLICE_N);
    auto partUb = ub.Alloc<half>(2U * SLOTS * SLICE_N);
    auto biasUb = ub.Alloc<half>(CHANNELS);
    auto historyUb = ub.Alloc<half>((TAPS + SLOTS) * CONV_TILE_N);
    auto scaleUb = historyUb; // 8 KiB (2 x 2048 half), disjoint in time from Conv1D epilogue
    auto weightsUb = ub.Alloc<half>(PANEL);
    auto x1ScaleUb = ub.Alloc<float>(16U);
    auto x1ScaleBlocks = ub.Alloc<float>(64U);

    // 0. Init sDiv16 (1/16.0f = 0x3D800000 in low32) via vector Duplicate (zero scalar loop / zero PIPE_ALL!)
    auto u32 = accUb.ReinterpretCast<uint32_t>();
    auto u64 = accUb.ReinterpretCast<uint64_t>();
    uint64_t evenMask[2] = {0x5555555555555555ULL, 0ULL};
    Duplicate(u32, 0U, 2U * GEMV_TILE_N);
    PipeBarrier<PIPE_V>();
    Duplicate(u32, 0x3D800000U, evenMask, static_cast<uint8_t>((2U * GEMV_TILE_N) / 64U), 1U, 8U);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID7);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID7);
    DataCopy(sDiv16, u64, DataCopyParams{1, 64, 0, 0});
    set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID7);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);

    // 1. Load x1Scale, bias, x1 -> aL1 -> aL0
    DataCopyExtParams x1sP{1, static_cast<uint32_t>(m * sizeof(float)), 0, 0, 0};
    DataCopyPad(x1ScaleUb, x1ScaleGm[0], x1sP, DataCopyPadExtParams<float>());
    if (hasBias != 0U) {
        DataCopy(biasUb, biasGm[0], CHANNELS);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID7);

    Nd2NzParams nd2nz{};
    nd2nz.ndNum = 1;
    nd2nz.nValue = static_cast<uint16_t>(m);
    nd2nz.dValue = INPUT_K;
    nd2nz.srcDValue = INPUT_K;
    nd2nz.dstNzC0Stride = A_FRAC_M;
    nd2nz.dstNzNStride = 1;
    DataCopy(aL1, x1Gm[0], nd2nz);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);

    // Async 6-slot ring prologue: pre-issue 5 units; slot 5 free for uIdx=0 prefetch
    for (uint32_t p = 0; p < RING_SLOTS - 1U; ++p) {
        IssuePackedQkvUnit(bL1, packedGm, p, p);
    }
    SetRingEv<HardEvent::MTE1_MTE2>(RING_SLOTS - 1U);

    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
    LoadData2DParams loadA{};
    loadA.startIndex = 0;
    loadA.repeatTimes = INPUT_K / A_FRAC_K;
    loadA.srcStride = 1;
    LoadData(aL0[0], aL1[0], loadA);
    SetFlag<HardEvent::MTE1_M>(EVENT_ID7);
    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
    WaitFlag<HardEvent::MTE1_M>(EVENT_ID7);
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);

    // Reuse freed 128 KiB accL1/aL1 buffer to prefetch Conv1D state (64 KiB) + filter (64 KiB) once!
    auto convL1 = accL1.ReinterpretCast<half>();
    {
        const DataCopyParams burst64K{2, 1024, 0, 0};
        DataCopy(convL1[0], stateGm[static_cast<uint64_t>(slotIdx) * STATE_ELEMS], burst64K);
        DataCopy(convL1[STATE_ELEMS], filterGm[0], burst64K);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
    }

    // Build Conv1D gather indices once in accUb[sliceStride..sliceStride+4096) (disjoint from GEMV
    // accUb[0..sliceStride))
    const uint32_t sliceElems = m * SLICE_N;
    const uint32_t sliceStride = SLOTS * SLICE_N;
    auto idxUb = accUb[sliceStride].ReinterpretCast<uint32_t>();          // 16 KiB (2 * PANEL uint32)
    auto rawStateUb = accUb[sliceStride + 4096U].ReinterpretCast<half>(); // +16K, 4 KiB
    auto rawFilterUb = rawStateUb[PANEL];                                 // +20K, 4 KiB
    auto yTileBase = rawFilterUb[PANEL];                                  // +24K, 8 KiB
    auto ckptBase = partUb;                                               // 32 KiB
    BuildConvIndices(idxUb, idxUb[PANEL]);

    // Multiply x1Scale by 16.0f to compensate for sDiv16
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);
    Muls(x1ScaleUb, x1ScaleUb, 16.0f, 8);
    PipeBarrier<PIPE_V>();
    Brcb(x1ScaleBlocks, x1ScaleUb, 1, {1, 8});
    PipeBarrier<PIPE_V>();
    float x1s16[4];
    if (hasZ) {
        SetFlag<HardEvent::V_S>(EVENT_ID7);
        WaitFlag<HardEvent::V_S>(EVENT_ID7);
        for (uint32_t r = 0; r < m; ++r) {
            x1s16[r] = x1ScaleUb.GetValue(r);
        }
    }

    LoadData2DParams loadB32{};
    loadB32.repeatTimes = static_cast<uint8_t>(2U * T_ACT); // 32 fractals = 16 KiB contiguous!
    loadB32.srcStride = 1;

    FixpipeParamsV220 fixParams{};
    fixParams.mSize = static_cast<uint16_t>(m);
    fixParams.nSize = GEMV_TILE_N;
    fixParams.srcStride = A_FRAC_M;
    fixParams.dstStride = SLICE_N;
    fixParams.ndNum = 1;
    fixParams.quantPre = QuantMode_t::VDEQF16;

    auto bL1Half = bL1.ReinterpretCast<half>();
    const DataCopyParams l12ubScales{1, static_cast<uint16_t>(QUARTER_N * sizeof(half) / 32U), 0, 0};

    constexpr uint16_t yBlocks = CONV_TILE_N * sizeof(half) / 32U;
    constexpr uint16_t yGap = (CHANNELS - CONV_TILE_N) * sizeof(half) / 32U;
    const DataCopyParams yStoreP{static_cast<uint16_t>(m), yBlocks, 0, yGap};

    constexpr uint16_t nsBlocks = PANEL * sizeof(half) / 32U;
    constexpr uint16_t nsGap = (STATE_ELEMS - PANEL) * sizeof(half) / 32U;
    const DataCopyParams nsStoreP{static_cast<uint16_t>(m), nsBlocks, 0, nsGap};

    SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
    SetFlag<HardEvent::FIX_M>(EVENT_ID2);
    SetFlag<HardEvent::FIX_M>(EVENT_ID3);

    for (uint32_t cIdx = 0; cIdx < SLICES_PER_G; ++cIdx) {
        for (uint32_t g = 0; g < TOTAL_GROUPS; ++g) {
            const uint32_t uIdx = cIdx * TOTAL_GROUPS + g;
            const uint32_t ring = uIdx % RING_SLOTS;
            const uint32_t outSlot = uIdx & 1U;
            const event_t outEv = (outSlot == 0U) ? EVENT_ID0 : EVENT_ID1;

            // Async 5-ahead prefetch at TOP of loop (seamlessly prefetches Z_proj units 0..4 during QKV tail!)
            if (uIdx + (RING_SLOTS - 1U) < totalRingUnits) {
                const uint32_t pfIdx = uIdx + (RING_SLOTS - 1U);
                const uint32_t pfRing = pfIdx % RING_SLOTS;
                WaitRingEv<HardEvent::MTE1_MTE2>(pfRing);
                IssuePackedQkvOrZUnit(bL1, packedGm, zPackedGm, pfIdx, pfRing);
            }

            WaitRingEv<HardEvent::MTE2_MTE1>(ring);
            if (uIdx >= 2U) {
                WaitFlag<HardEvent::MTE1_FIX>(outEv);
            }

            const uint32_t aOff = g * GROUP_K * A_FRAC_M;
            const uint32_t bBase = ring * PACK_CHUNK_BYTES;
            const uint32_t outBase = outSlot * sliceStride;

            SweepQkvTiles3Slot(aL0, bL1, bL0, cL0, sDiv16, outL1, aOff, bBase, outBase, TILES_PER_SLICE, loadB32,
                               fixParams);

            // Copy inline FP16 scales from bL1[ring] -> scaleUb[outSlot] BEFORE releasing ring
            if (uIdx >= 2U) {
                WaitFlag<HardEvent::V_MTE1>(outEv);
            }
            DataCopy(scaleUb[outSlot * QUARTER_N], bL1Half[(bBase + SLAB_BYTES) / 2U], l12ubScales);

            // Release bL1[ring] asynchronously
            if (uIdx + RING_SLOTS < totalRingUnits) {
                SetRingEv<HardEvent::MTE1_MTE2>(ring);
            }
            SetFlag<HardEvent::FIX_MTE1>(outEv);

            if (g >= 1U) {
                FoldQkvSliceScaledUb(accUb, partUb, scaleUb, outL1, uIdx - 1U, totalRingUnits, g - 1U, m, sliceElems,
                                     sliceStride);
            }
        }
        // Final group of slice cIdx: fold g=15 into accUb[0..sliceElems), then run Conv1D + SiLU directly in UB
        // (eliminates 256 KiB accL1 round-trip and overlaps Conv1D with next slice / Z_proj 5-ahead MTE2!).
        FoldQkvSliceScaledUb(accUb, partUb, scaleUb, outL1, cIdx * TOTAL_GROUPS + TOTAL_GROUPS - 1U, totalRingUnits,
                             TOTAL_GROUPS - 1U, m, sliceElems, sliceStride);
        PipeBarrier<PIPE_V>();

        if (cIdx == 0U) {
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
        }

        for (uint32_t sub = 0; sub < 4U; ++sub) {
            const uint32_t ti = cIdx * 4U + sub;
            const uint32_t col = ti * CONV_TILE_N;
            const uint32_t buf = sub & 1U;
            const event_t outEv = (buf == 0U) ? EVENT_ID4 : EVENT_ID5;

            if (sub >= 1U) {
                WaitFlag<HardEvent::V_MTE1>(EVENT_ID4);
            }
            DataCopy(rawStateUb[0], convL1[ti * PANEL], PANEL);
            DataCopy(rawFilterUb[0], convL1[STATE_ELEMS + ti * PANEL], PANEL);
            SetFlag<HardEvent::MTE1_V>(EVENT_ID4);

            {
                auto* accPtr = reinterpret_cast<__ubuf__ float*>(accUb.GetPhyAddr());
                auto* scalePtr = reinterpret_cast<__ubuf__ float*>(x1ScaleBlocks.GetPhyAddr());
                auto* biasPtr = reinterpret_cast<__ubuf__ half*>(biasUb[col].GetPhyAddr());
                auto* dstPtr = reinterpret_cast<__ubuf__ half*>(historyUb[PANEL].GetPhyAddr());
                const uint16_t activeRows = static_cast<uint16_t>(m);
                constexpr uint16_t chunks = CONV_TILE_N / LANES_F32;
                __VEC_SCOPE__
                {
                    auto all = MicroAPI::CreateMask<float>();
                    for (uint16_t row = 0; row < activeRows; ++row) {
                        MicroAPI::RegTensor<float> sReg;
                        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(sReg, scalePtr + row * 8U);
                        for (uint16_t j = 0; j < chunks; ++j) {
                            MicroAPI::RegTensor<float> aF, bF;
                            MicroAPI::RegTensor<half> bH, pH;
                            MicroAPI::DataCopy(aF, accPtr + row * SLICE_N + sub * CONV_TILE_N + j * LANES_F32);
                            MicroAPI::Mul<float>(aF, aF, sReg, all);
                            if (hasBias != 0U) {
                                MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(bH,
                                                                                              biasPtr + j * LANES_F32);
                                MicroAPI::Cast<float, half, CAST_F16_F32>(bF, bH, all);
                                MicroAPI::Add<float>(aF, aF, bF, all);
                            }
                            MicroAPI::Cast<half, float, CAST_F32_F16>(pH, aF, all);
                            MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(
                                dstPtr + row * CONV_TILE_N + j * LANES_F32, pH, all);
                        }
                    }
                }
            }

            WaitFlag<HardEvent::MTE1_V>(EVENT_ID4);
            Gather(historyUb, rawStateUb, idxUb, 0, PANEL);
            Gather(weightsUb, rawFilterUb, idxUb, 0, PANEL);
            if (sub + 1U < 4U) {
                SetFlag<HardEvent::V_MTE1>(EVENT_ID4);
            }
            PipeBarrier<PIPE_V>();

            if (sub >= 2U) {
                WaitFlag<HardEvent::MTE3_V>(outEv);
            }
            auto yTileBuf = yTileBase[buf * SLOTS * CONV_TILE_N];
            auto ckptBuf = ckptBase[buf * SLOTS * PANEL];
            qwen4_narrow_conv_math::Convolve(historyUb[CONV_TILE_N], weightsUb, yTileBuf, static_cast<uint16_t>(m));
            PipeBarrier<PIPE_V>();
            ActivateMicro(yTileBuf, m * CONV_TILE_N);
            for (uint32_t row = 0; row < m; ++row) {
                Gather(ckptBuf[row * PANEL], historyUb[(row + 1U) * CONV_TILE_N], idxUb[PANEL], 0, PANEL);
            }
            SetFlag<HardEvent::V_MTE3>(outEv);
            WaitFlag<HardEvent::V_MTE3>(outEv);
            DataCopy(yGm[col], yTileBuf, yStoreP);
            DataCopy(nextGm[static_cast<uint64_t>(col) * TAPS], ckptBuf, nsStoreP);
            if (sub + 2U < 4U) {
                SetFlag<HardEvent::MTE3_V>(outEv);
            }
        }

        if (cIdx + 1U < SLICES_PER_G || hasZ) {
            // Drain historyUb (aliased as scaleUb) & ckptBase (aliased as partUb) before next slice / Z_proj MTE1!
            SetFlag<HardEvent::V_MTE1>(EVENT_ID6);
            WaitFlag<HardEvent::V_MTE1>(EVENT_ID6);
            SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID6);
            WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID6);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
        }
    }

    // Fused Z_proj (N=4096 = 2 x 2048): reuses resident aL0 (32 KiB), sDiv16 (2 KiB), x1s16, and pre-fetched bL1[0..4]!
    if (hasZ) {
        auto zOutUb = yTileBase;                         // 8 KiB (2 x 2048 half), disjoint from accUb[0..8192)
        constexpr uint32_t Z_OUT_N = Z_SLICES * SLICE_N; // 4096
        for (uint32_t zc = 0; zc < Z_SLICES; ++zc) {
            const uint32_t nBase = zc * SLICE_N;
            for (uint32_t g = 0; g < TOTAL_GROUPS; ++g) {
                const uint32_t uIdx = TOTAL_STEPS + zc * TOTAL_GROUPS + g;
                const uint32_t ring = uIdx % RING_SLOTS;
                const uint32_t outSlot = uIdx & 1U;
                const event_t outEv = (outSlot == 0U) ? EVENT_ID0 : EVENT_ID1;

                if (uIdx + (RING_SLOTS - 1U) < totalRingUnits) {
                    const uint32_t pfIdx = uIdx + (RING_SLOTS - 1U);
                    const uint32_t pfRing = pfIdx % RING_SLOTS;
                    WaitRingEv<HardEvent::MTE1_MTE2>(pfRing);
                    IssuePackedQkvOrZUnit(bL1, packedGm, zPackedGm, pfIdx, pfRing);
                }

                WaitRingEv<HardEvent::MTE2_MTE1>(ring);
                WaitFlag<HardEvent::MTE1_FIX>(outEv);

                const uint32_t aOff = g * GROUP_K * A_FRAC_M;
                const uint32_t bBase = ring * PACK_CHUNK_BYTES;
                const uint32_t outBase = outSlot * sliceStride;

                SweepQkvTiles3Slot(aL0, bL1, bL0, cL0, sDiv16, outL1, aOff, bBase, outBase, TILES_PER_SLICE, loadB32,
                                   fixParams);

                WaitFlag<HardEvent::V_MTE1>(outEv);
                DataCopy(scaleUb[outSlot * QUARTER_N], bL1Half[(bBase + SLAB_BYTES) / 2U], l12ubScales);

                if (uIdx + RING_SLOTS < totalRingUnits) {
                    SetRingEv<HardEvent::MTE1_MTE2>(ring);
                }
                SetFlag<HardEvent::FIX_MTE1>(outEv);

                if (g >= 1U) {
                    FoldQkvSliceScaledUb(accUb, partUb, scaleUb, outL1, uIdx - 1U, totalRingUnits, g - 1U, m,
                                         sliceElems, sliceStride);
                }
            }
            FoldQkvSliceScaledUb(accUb, partUb, scaleUb, outL1, TOTAL_STEPS + zc * TOTAL_GROUPS + TOTAL_GROUPS - 1U,
                                 totalRingUnits, TOTAL_GROUPS - 1U, m, sliceElems, sliceStride);

            // Bit-exact match with GemvW4a8LocalLM FinalizeChunkVec (Muls x1s16[r] + Cast CAST_NONE)
            for (uint32_t r = 0; r < m; ++r) {
                const uint32_t outIdx = zc * m + r;
                const uint32_t ySlot = outIdx & 1U;
                const event_t yEv = (ySlot == 0U) ? EVENT_ID4 : EVENT_ID5;
                if (outIdx >= 2U) {
                    WaitFlag<HardEvent::MTE3_V>(yEv);
                }
                PipeBarrier<PIPE_V>();
                auto accRow = accUb[r * SLICE_N];
                auto dstBuf = zOutUb[ySlot * SLICE_N];
                Muls(accRow, accRow, x1s16[r], SLICE_N);
                PipeBarrier<PIPE_V>();
                Cast(dstBuf, accRow, RoundMode::CAST_NONE, SLICE_N);
                SetFlag<HardEvent::V_MTE3>(yEv);
                WaitFlag<HardEvent::V_MTE3>(yEv);
                DataCopy(zOutGm[static_cast<uint64_t>(r) * Z_OUT_N + nBase], dstBuf, SLICE_N);
                if (outIdx + 2U < Z_SLICES * m) {
                    SetFlag<HardEvent::MTE3_V>(yEv);
                }
            }
        }
    }

    WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID3);
    PipeBarrier<PIPE_MTE3>();
}
} // namespace qkv_conv_m1_burst
