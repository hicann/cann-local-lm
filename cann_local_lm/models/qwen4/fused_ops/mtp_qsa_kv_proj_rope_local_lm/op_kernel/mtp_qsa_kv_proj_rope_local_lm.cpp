// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_hc_common.h"
#include "qwen4_qsa_prefill_contract.h"
#include "mtp_qsa_kv_proj_rope_tiling.h"

#include <cce_aicore_intrinsics.h>
#include <cstdint>

namespace {
using namespace AscendC;
using namespace qwen4_hc;
using namespace qwen4_qsa;
namespace V = AscendC::MicroAPI;

constexpr uint32_t kL1CapBytes = 1024U * 1024U;
constexpr uint32_t kL0ACapBytes = 64U * 1024U;
constexpr uint32_t kL0BCapBytes = 64U * 1024U;
constexpr uint32_t kL0CCapBytes = 128U * 1024U;
constexpr uint32_t kUbCapBytes = 128U * 1024U;

constexpr uint32_t kK = 2048U;
constexpr uint32_t kChunkK = 1024U;
constexpr uint32_t kSubK = 64U;
constexpr uint32_t kSubsPerChunk = kChunkK / kSubK; // 16
constexpr uint32_t kTN = 256U;
constexpr uint32_t kStripN = 32U;
constexpr uint32_t kStrips256 = kTN / kStripN; // 8

// 224-row resident A super-tile: 128 + 64 + 32 = 224 rows (896 KiB L1) + 2x(32x1024) B (128 KiB L1) = 1024 KiB.
constexpr uint32_t kTM0 = 128U;
constexpr uint32_t kTM1 = 64U;
constexpr uint32_t kTM2 = 32U;
constexpr uint32_t kMSuper = kTM0 + kTM1 + kTM2; // 224

constexpr uint32_t kA0L1Elems = kTM0 * kK;           // 512 KiB
constexpr uint32_t kA1L1Elems = kTM1 * kK;           // 256 KiB
constexpr uint32_t kA2L1Elems = kTM2 * kK;           // 128 KiB
constexpr uint32_t kBStripElems = kStripN * kChunkK; // 64 KiB

constexpr uint32_t kA0S0Elems = kTM0 * kSubK;      // 16 KiB
constexpr uint32_t kA0S1Elems = kTM1 * kSubK;      // 8 KiB
constexpr uint32_t kA0S2Elems = kTM2 * kSubK;      // 4 KiB
constexpr uint32_t kB0SlotElems = kSubK * kStripN; // 4 KiB

constexpr uint32_t kC0StrideM = kTM0; // 128 -> 8 KiB/strip for panel>=2 Fixpipe
constexpr uint32_t kC1StrideM = kTM1; //  64 -> 4 KiB/strip for panel>=2 Fixpipe
constexpr uint32_t kC2StrideM = 64U;  //  64 -> 4 KiB/strip for panel>=2 Fixpipe
static_assert(kC2StrideM >= kTM2, "kC2StrideM must cover kTM2");
constexpr uint32_t kC0Elems = kC0StrideM * kTN; // 64 KiB
constexpr uint32_t kC1Elems = kC1StrideM * kTN; // 32 KiB
constexpr uint32_t kC2Elems = kC2StrideM * kTN; // 32 KiB (64 + 32 + 32 = 128 KiB L0C)

static_assert((kA0L1Elems + kA1L1Elems + kA2L1Elems + 2U * kBStripElems) * sizeof(half) <= kL1CapBytes,
              "MtpQsaKvProjRope L1 overflow");
static_assert((2U * (kA0S0Elems + kA0S1Elems + kA0S2Elems)) * sizeof(half) <= kL0ACapBytes,
              "MtpQsaKvProjRope L0A overflow");
static_assert((2U * kB0SlotElems) * sizeof(half) <= kL0BCapBytes, "MtpQsaKvProjRope L0B overflow");
static_assert((kC0Elems + kC1Elems + kC2Elems) * sizeof(half) <= kL0CCapBytes, "MtpQsaKvProjRope L0C overflow");

// UB layout: 4 x (32 x 256) half = 64 KiB + ropeAll (224 x 128) half = 56 KiB + gainF32 (256) = 1 KiB + liveUb = 32 B.
constexpr uint32_t kRopeChunkRows = 32U;
constexpr uint32_t kKUbSlots = 4U;
constexpr uint32_t kKUbSlotElems = kRopeChunkRows * kHeadWidth;   // 8192 half = 16 KiB
constexpr uint32_t kRopeAllElems = kMSuper * (2U * kRotaryWidth); // 28672 half = 56 KiB
constexpr uint32_t kUbUsedBytes = kKUbSlots * kKUbSlotElems * sizeof(half) + kRopeAllElems * sizeof(half) +
                                  kHeadWidth * sizeof(float) + 8U * sizeof(int32_t);
static_assert(kUbUsedBytes <= kUbCapBytes, "MtpQsaKvProjRope UB overflow");

constexpr FixpipeConfig kRowMajor(CO2Layout::ROW_MAJOR);
constexpr uint64_t kNoQuantNz2Nd = uint64_t{0x800U} | (static_cast<uint64_t>(QuantMode_t::NoQuant) << 2U);

constexpr uint32_t kIndexKeyRowStart = kIndexHeads * kIndexWidth; // 512

__aicore__ inline uint32_t CeilDivU(uint32_t a, uint32_t b) { return (a + b - 1U) / b; }

// Minimum 32-row L0C fractal stride avoids Kirin X90 AIC_ERROR=0x40000 on 16x32 (2-fractal) MMAD/Fixpipe tiles.
__aicore__ inline uint32_t AlignFracM(uint32_t valid)
{
    const uint32_t frac = CeilDivU(valid, 16U) * 16U;
    return (frac < 32U) ? 32U : frac;
}

__aicore__ inline void ZeroTailRowsInA1(LocalTensor<half> a1Sub, LocalTensor<half> zeroRowUb, uint32_t valid,
                                        uint32_t mFrac)
{
    auto* src = reinterpret_cast<__ubuf__ half*>(zeroRowUb.GetPhyAddr());
    for (uint32_t r = valid; r < mFrac; ++r) {
        auto* dst = reinterpret_cast<__cbuf__ half*>(a1Sub.GetPhyAddr()) + r * 16U;
        copy_ubuf_to_cbuf(dst, src, 0, static_cast<uint16_t>(kK / 16U), 1U, 0U, static_cast<uint16_t>(mFrac - 1U));
    }
}

__aicore__ inline uint32_t MinU(uint32_t a, uint32_t b) { return (a < b) ? a : b; }

template <pipe_t Src, pipe_t Dst, event_t Ev0, event_t Ev1>
__aicore__ inline void SetSlot2(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(Src, Dst, Ev0);
    } else {
        set_flag(Src, Dst, Ev1);
    }
}

template <pipe_t Src, pipe_t Dst, event_t Ev0, event_t Ev1>
__aicore__ inline void WaitSlot2(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(Src, Dst, Ev0);
    } else {
        wait_flag(Src, Dst, Ev1);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetSlot4(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else if (slot == 1U) {
        set_flag(Src, Dst, EVENT_ID1);
    } else if (slot == 2U) {
        set_flag(Src, Dst, EVENT_ID2);
    } else {
        set_flag(Src, Dst, EVENT_ID3);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitSlot4(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else if (slot == 1U) {
        wait_flag(Src, Dst, EVENT_ID1);
    } else if (slot == 2U) {
        wait_flag(Src, Dst, EVENT_ID2);
    } else {
        wait_flag(Src, Dst, EVENT_ID3);
    }
}

__aicore__ inline void PackNd2NzStride(LocalTensor<half> dst, GlobalTensor<half> src, uint32_t rows, uint32_t cols,
                                       uint32_t srcStride, uint32_t dstC0Stride)
{
    Nd2NzParams pack{};
    pack.ndNum = 1U;
    pack.nValue = static_cast<uint16_t>(rows);
    pack.dValue = static_cast<uint16_t>(cols);
    pack.srcDValue = static_cast<uint16_t>(srcStride);
    pack.dstNzC0Stride = static_cast<uint16_t>(dstC0Stride);
    pack.dstNzNStride = 1U;
    DataCopy(dst, src, pack);
}

__aicore__ inline void LoadLeft64(LocalTensor<half> a, LocalTensor<half> src, uint32_t mFrac)
{
    const LoadData2DParams ld{0U, static_cast<uint8_t>(mFrac / 16U), 1U, 0U, 3U, false, 0U};
#pragma unroll 4
    for (uint32_t k = 0U; k < 4U; ++k) {
        LoadData(a[k * 256U], src[k * mFrac * 16U], ld);
    }
}

__aicore__ inline void LoadRight64Transposed(LocalTensor<half> b, LocalTensor<half> src, uint32_t cols)
{
    LoadData2DParams p{};
    p.repeatTimes = static_cast<uint8_t>((64U * cols) / 256U);
    p.srcStride = 1U;
    LoadData(b, src, p);
}

__aicore__ inline void PrecomputeKeyGainPlusOne(LocalTensor<float> dstF32, LocalTensor<half> srcF16)
{
    auto* src = reinterpret_cast<__ubuf__ half*>(srcF16.GetPhyAddr());
    auto* dst = reinterpret_cast<__ubuf__ float*>(dstF32.GetPhyAddr());
    __VEC_SCOPE__
    {
        auto full = V::CreateMask<float>();
        for (uint16_t col = 0; col < static_cast<uint16_t>(kHeadWidth); col += static_cast<uint16_t>(kLanes)) {
            V::RegTensor<float> w;
            Load(w, src + col, full);
            V::Adds(w, w, 1.0f, full);
            V::DataCopy(dst + col, w, full);
        }
    }
}

// Exact bit-compatible fused RMSNorm<256> + Rotate<64> over a contiguous chunk of `numRows` rows in UB.
__aicore__ inline void NormalizeAndRotateChunk(LocalTensor<half> kChunk, LocalTensor<half> ropeChunk,
                                               LocalTensor<float> gainF32, uint32_t numRows, float epsilon)
{
    auto* kBase = reinterpret_cast<__ubuf__ half*>(kChunk.GetPhyAddr());
    auto* rBase = reinterpret_cast<__ubuf__ half*>(ropeChunk.GetPhyAddr());
    auto* gPtr = reinterpret_cast<__ubuf__ float*>(gainF32.GetPhyAddr());
    constexpr uint16_t kHalfRot = static_cast<uint16_t>(kRotaryWidth / 2U);   // 32
    constexpr uint16_t kRotStride = static_cast<uint16_t>(2U * kRotaryWidth); // 128

    __VEC_SCOPE__
    {
        auto mask64 = V::CreateMask<float>();
        auto mask1 = V::CreateMask<float, V::MaskPattern::VL1>();
        V::RegTensor<float> g0, g1, g2, g3, one;
        V::DataCopy(g0, gPtr + 0U);
        V::DataCopy(g1, gPtr + 64U);
        V::DataCopy(g2, gPtr + 128U);
        V::DataCopy(g3, gPtr + 192U);
        V::Duplicate(one, 1.0f, mask1);

        for (uint16_t r = 0U; r < static_cast<uint16_t>(numRows); ++r) {
            __ubuf__ half* dst = kBase + r * kHeadWidth;
            V::RegTensor<float> d0, d1, d2, d3, sum, x, mean, inverse, broadcast;
            V::Duplicate(sum, 0.0f, mask64);
            Load(d0, dst + 0U, mask64);
            V::Mul(x, d0, d0, mask64);
            V::Add(sum, sum, x, mask64);
            Load(d1, dst + 64U, mask64);
            V::Mul(x, d1, d1, mask64);
            V::Add(sum, sum, x, mask64);
            Load(d2, dst + 128U, mask64);
            V::Mul(x, d2, d2, mask64);
            V::Add(sum, sum, x, mask64);
            Load(d3, dst + 192U, mask64);
            V::Mul(x, d3, d3, mask64);
            V::Add(sum, sum, x, mask64);

            V::ReduceSum(mean, sum, mask64);
            V::Muls(mean, mean, 1.0f / static_cast<float>(kHeadWidth), mask1);
            V::Adds(mean, mean, epsilon, mask1);
            RefineInverse(inverse, mean, one, mask1);
            V::Duplicate(broadcast, inverse, mask64);

            V::Mul(d0, d0, broadcast, mask64);
            V::Mul(d0, d0, g0, mask64);
            Store(dst + 0U, d0, mask64);

            V::Mul(d1, d1, broadcast, mask64);
            V::Mul(d1, d1, g1, mask64);
            Store(dst + 64U, d1, mask64);

            V::Mul(d2, d2, broadcast, mask64);
            V::Mul(d2, d2, g2, mask64);
            Store(dst + 128U, d2, mask64);

            V::Mul(d3, d3, broadcast, mask64);
            V::Mul(d3, d3, g3, mask64);
            Store(dst + 192U, d3, mask64);
        }
    }
    PipeBarrier<PIPE_V>();
    __VEC_SCOPE__
    {
        auto mask32 = V::CreateMask<float, V::MaskPattern::VL32>();
        for (uint16_t r = 0U; r < static_cast<uint16_t>(numRows); ++r) {
            __ubuf__ half* dst = kBase + r * kHeadWidth;
            __ubuf__ half* rope = rBase + r * kRotStride;
            V::RegTensor<float> a, b, c, s, p, q;
            Load(a, dst, mask32);
            Load(b, dst + kHalfRot, mask32);
            Load(c, rope, mask32);
            Load(s, rope + kRotaryWidth, mask32);
            V::Mul(p, a, c, mask32);
            V::Mul(q, b, s, mask32);
            RoundHalf(p, mask32);
            RoundHalf(q, mask32);
            V::Sub(p, p, q, mask32);
            Store(dst, p, mask32);
            Load(c, rope + kHalfRot, mask32);
            Load(s, rope + kRotaryWidth + kHalfRot, mask32);
            V::Mul(p, b, c, mask32);
            V::Mul(q, a, s, mask32);
            RoundHalf(p, mask32);
            RoundHalf(q, mask32);
            V::Add(p, p, q, mask32);
            Store(dst + kHalfRot, p, mask32);
        }
    }
}

__aicore__ inline void DrainKeyPanelToGm(LocalTensor<half> cSub0, LocalTensor<half> cSub1, LocalTensor<half> cSub2,
                                         LocalTensor<half> kUbPool, LocalTensor<half> ropeAllUb,
                                         LocalTensor<float> gainF32, GlobalTensor<half> keyGm, uint64_t headBaseOff,
                                         uint32_t mBase, uint32_t valid0, uint32_t mFrac0, uint32_t valid1,
                                         uint32_t mFrac1, uint32_t valid2, uint32_t mFrac2, float epsilon,
                                         uint32_t& ubSeq, bool ubMte3Busy[4])
{
    set_loop3_para(1ULL);
    auto emitSub = [&](LocalTensor<half> cSub, uint32_t subOff, uint32_t valid, uint32_t mFrac) __aicore__ {
        if (valid == 0U) {
            return;
        }
        const uint64_t conv = (kNoQuantNz2Nd << 32U) | static_cast<uint64_t>(mFrac);
        for (uint32_t r0 = 0U; r0 < valid; r0 += kRopeChunkRows) {
            const uint32_t rows = MinU(kRopeChunkRows, valid - r0);
            const uint32_t slot = ubSeq & 3U;
            auto kSlot = kUbPool[slot * kKUbSlotElems];
            auto rSlot = ropeAllUb[(subOff + r0) * (2U * kRotaryWidth)];

            if (ubMte3Busy[slot]) {
                WaitSlot4<PIPE_MTE3, PIPE_FIX>(slot);
                ubMte3Busy[slot] = false;
            }
            const uint64_t geom = (static_cast<uint64_t>(kHeadWidth) << 32U) | (static_cast<uint64_t>(rows) << 16U) |
                                  (static_cast<uint64_t>(kHeadWidth) << 4U);
            copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ half*>(kSlot.GetPhyAddr()),
                                 reinterpret_cast<__cc__ half*>(cSub.GetPhyAddr()) + r0 * 16U, geom, conv);
            SetSlot4<PIPE_FIX, PIPE_V>(slot);
            WaitSlot4<PIPE_FIX, PIPE_V>(slot);

            NormalizeAndRotateChunk(kSlot, rSlot, gainF32, rows, epsilon);
            SetSlot4<PIPE_V, PIPE_MTE3>(slot);
            WaitSlot4<PIPE_V, PIPE_MTE3>(slot);

            const uint64_t dstOff = headBaseOff + static_cast<uint64_t>(mBase + subOff + r0) * kHeadWidth;
            DataCopy(keyGm[dstOff], kSlot, rows * kHeadWidth);
            SetSlot4<PIPE_MTE3, PIPE_FIX>(slot);
            ubMte3Busy[slot] = true;
            ++ubSeq;
        }
    };

    emitSub(cSub0, 0U, valid0, mFrac0);
    emitSub(cSub1, kTM0, valid1, mFrac1);
    emitSub(cSub2, kTM0 + kTM1, valid2, mFrac2);
}

__aicore__ inline void IssuePanelBLoad(LocalTensor<half> b1Slot, GlobalTensor<half> wKey, GlobalTensor<half> wVal,
                                       GlobalTensor<half> wIdx, uint32_t panel, uint32_t ch, uint32_t strip)
{
    const uint64_t kOff = static_cast<uint64_t>(ch) * kChunkK;
    if (panel == 0U) {
        const uint64_t row0 = static_cast<uint64_t>(strip * kStripN);
        PackNd2NzStride(b1Slot, wKey[row0 * kK + kOff], kStripN, kChunkK, kK, kStripN);
    } else if (panel == 1U) {
        const uint64_t row0 = static_cast<uint64_t>(kTN + strip * kStripN);
        PackNd2NzStride(b1Slot, wKey[row0 * kK + kOff], kStripN, kChunkK, kK, kStripN);
    } else if (panel == 2U) {
        const uint64_t row0 = static_cast<uint64_t>(strip * kStripN);
        PackNd2NzStride(b1Slot, wVal[row0 * kK + kOff], kStripN, kChunkK, kK, kStripN);
    } else if (panel == 3U) {
        const uint64_t row0 = static_cast<uint64_t>(kTN + strip * kStripN);
        PackNd2NzStride(b1Slot, wVal[row0 * kK + kOff], kStripN, kChunkK, kK, kStripN);
    } else {
        // Panel 4: ONLY rows 512..639 of w_index (skipping 0..511 and 640..767!)
        const uint64_t row0 = static_cast<uint64_t>(kIndexKeyRowStart + strip * kStripN);
        PackNd2NzStride(b1Slot, wIdx[row0 * kK + kOff], kStripN, kChunkK, kK, kStripN);
    }
}

__aicore__ inline void DecodeTask(uint32_t gIdx, uint32_t& panel, uint32_t& ch, uint32_t& strip)
{
    if (gIdx < 64U) {
        panel = gIdx >> 4U;
        ch = (gIdx >> 3U) & 1U;
        strip = gIdx & 7U;
    } else {
        const uint32_t rem = gIdx - 64U;
        panel = 4U;
        ch = rem >> 2U;
        strip = rem & 3U;
    }
}
} // namespace

extern "C" __global__ __aicore__ void mtp_qsa_kv_proj_rope_local_lm(
    GM_ADDR mixed, GM_ADDR kWeight, GM_ADDR vWeight, GM_ADDR indexWeight, GM_ADDR rotary, GM_ADDR keyGain,
    GM_ADDR lastLiveRow, GM_ADDR keyOut, GM_ADDR valueOut, GM_ADDR indexKeyRawOut, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    AscendC::InitSocState();
    REGISTER_TILING_DEFAULT(MtpQsaKvProjRopeTiling);
    static_cast<void>(workspace);
    if ((GetBlockIdx() != 0U) || (mixed == nullptr) || (kWeight == nullptr) || (vWeight == nullptr) ||
        (indexWeight == nullptr) || (rotary == nullptr) || (keyGain == nullptr) || (keyOut == nullptr) ||
        (valueOut == nullptr) || (indexKeyRawOut == nullptr)) {
        return;
    }
    GET_TILING_DATA(plan, tiling);
    if ((plan.rows == 0U) || (plan.indexN < (kIndexHeads + 1U) * kIndexWidth)) {
        return;
    }

    LocalMemAllocator<Hardware::UB> ub;
    auto kUbPool = ub.Alloc<half>(kKUbSlots * kKUbSlotElems);
    auto ropeAllUb = ub.Alloc<half>(kRopeAllElems);
    auto gainF32 = ub.Alloc<float>(kHeadWidth);
    auto liveUb = ub.Alloc<int32_t>(8U);

    uint32_t liveRows = plan.rows;
    if ((plan.hasLastLiveRow != 0U) && (lastLiveRow != nullptr)) {
        GlobalTensor<int32_t> liveGm;
        liveGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lastLiveRow), 1U);
        DataCopyExtParams liveParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPad(liveUb, liveGm, liveParams, DataCopyPadExtParams<int32_t>());
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        const int32_t last = liveUb.GetValue(0);
        if ((last >= 0) && (static_cast<uint32_t>(last) < plan.rows)) {
            liveRows = static_cast<uint32_t>(last) + 1U;
        }
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    }

    // Precompute key_gain + 1.0f into gainF32 once.
    auto kGainGm = HalfTensor(keyGain, kHeadWidth);
    DataCopy(kUbPool, kGainGm, kHeadWidth);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_loop3_para(1ULL);
    PrecomputeKeyGainPlusOne(gainF32, kUbPool);
    set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

    auto leftGm = HalfTensor(mixed, static_cast<uint64_t>(plan.rows) * kK);
    auto wKeyGm = HalfTensor(kWeight, static_cast<uint64_t>(kKvHeads * kHeadWidth) * kK);
    auto wValGm = HalfTensor(vWeight, static_cast<uint64_t>(kKvHeads * kHeadWidth) * kK);
    auto wIdxGm = HalfTensor(indexWeight, static_cast<uint64_t>(plan.indexN) * kK);
    auto ropeGm = HalfTensor(rotary, static_cast<uint64_t>(plan.rows) * (2U * kRotaryWidth));
    auto keyGm = HalfTensor(keyOut, static_cast<uint64_t>(kKvHeads) * plan.rows * kHeadWidth);
    auto valGm = HalfTensor(valueOut, static_cast<uint64_t>(kKvHeads) * plan.rows * kHeadWidth);
    auto rawGm = HalfTensor(indexKeyRawOut, static_cast<uint64_t>(plan.rows) * kIndexWidth);

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    auto a1Res0 = l1.Alloc<TPosition::A1, half, kA0L1Elems>();
    auto a1Res1 = l1.Alloc<TPosition::A1, half, kA1L1Elems>();
    auto a1Res2 = l1.Alloc<TPosition::A1, half, kA2L1Elems>();
    auto b1 = l1.Alloc<TPosition::B1, half, 2U * kBStripElems>();
    auto a0S0 = l0a.Alloc<TPosition::A2, half, 2U * kA0S0Elems>();
    auto a0S1 = l0a.Alloc<TPosition::A2, half, 2U * kA0S1Elems>();
    auto a0S2 = l0a.Alloc<TPosition::A2, half, 2U * kA0S2Elems>();
    auto b0 = l0b.Alloc<TPosition::B2, half, 2U * kB0SlotElems>();
    auto cSub0 = l0c.Alloc<TPosition::CO1, half, kC0Elems>();
    auto cSub1 = l0c.Alloc<TPosition::CO1, half, kC1Elems>();
    auto cSub2 = l0c.Alloc<TPosition::CO1, half, kC2Elems>();

    constexpr uint32_t kTotalTasks = 72U; // 4 panels * 16 + 1 panel * 8
    uint32_t ubSeq = 0U;
    bool ubMte3Busy[4] = {false, false, false, false};

    for (uint32_t mBase = 0U; mBase < liveRows; mBase += kMSuper) {
        const uint32_t superRows = MinU(kMSuper, liveRows - mBase);
        const uint32_t valid0 = MinU(kTM0, superRows);
        const uint32_t mFrac0 = AlignFracM(valid0);
        const uint32_t valid1 = (superRows > kTM0) ? MinU(kTM1, superRows - kTM0) : 0U;
        const uint32_t mFrac1 = (valid1 > 0U) ? AlignFracM(valid1) : 0U;
        const uint32_t valid2 = (superRows > kTM0 + kTM1) ? (superRows - (kTM0 + kTM1)) : 0U;
        const uint32_t mFrac2 = (valid2 > 0U) ? AlignFracM(valid2) : 0U;

        if (mBase > 0U) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
        }

        // Load rotary for all superRows ONCE (reused by head 0 & head 1) + load A into L1 (100% resident!).
        DataCopy(ropeAllUb, ropeGm[static_cast<uint64_t>(mBase) * (2U * kRotaryWidth)],
                 superRows * (2U * kRotaryWidth));
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);

        PackNd2NzStride(a1Res0, leftGm[static_cast<uint64_t>(mBase) * kK], valid0, kK, kK, mFrac0);
        if (valid1 > 0U) {
            PackNd2NzStride(a1Res1, leftGm[static_cast<uint64_t>(mBase + kTM0) * kK], valid1, kK, kK, mFrac1);
        }
        if (valid2 > 0U) {
            PackNd2NzStride(a1Res2, leftGm[static_cast<uint64_t>(mBase + kTM0 + kTM1) * kK], valid2, kK, kK, mFrac2);
        }
        if ((valid0 < mFrac0) || ((valid1 > 0U) && (valid1 < mFrac1)) || ((valid2 > 0U) && (valid2 < mFrac2))) {
            for (uint32_t slot = 0U; slot < kKUbSlots; ++slot) {
                if (ubMte3Busy[slot]) {
                    WaitSlot4<PIPE_MTE3, PIPE_FIX>(slot);
                    ubMte3Busy[slot] = false;
                }
            }
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
            Duplicate(kUbPool, static_cast<half>(0.0f), kK);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
            if (valid0 < mFrac0) {
                ZeroTailRowsInA1(a1Res0, kUbPool, valid0, mFrac0);
            }
            if ((valid1 > 0U) && (valid1 < mFrac1)) {
                ZeroTailRowsInA1(a1Res1, kUbPool, valid1, mFrac1);
            }
            if ((valid2 > 0U) && (valid2 < mFrac2)) {
                ZeroTailRowsInA1(a1Res2, kUbPool, valid2, mFrac2);
            }
            set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);
            set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID7);
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);

        // Prime first B strip (panel=0, ch=0, strip=0) into b1[0].
        IssuePanelBLoad(b1[0U], wKeyGm, wValGm, wIdxGm, 0U, 0U, 0U);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5); // b1[1] free

        // Initialize L0A/L0B free flags.
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);

        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);

        FixpipeParamsV220 storeV0{};
        storeV0.mSize = static_cast<uint16_t>(valid0);
        storeV0.nSize = static_cast<uint16_t>(kStripN);
        storeV0.srcStride = static_cast<uint16_t>(mFrac0);
        storeV0.dstStride = kHeadWidth;
        storeV0.ndNum = 1U;

        FixpipeParamsV220 storeV1{};
        storeV1.mSize = static_cast<uint16_t>(valid1);
        storeV1.nSize = static_cast<uint16_t>(kStripN);
        storeV1.srcStride = static_cast<uint16_t>(mFrac1);
        storeV1.dstStride = kHeadWidth;
        storeV1.ndNum = 1U;

        FixpipeParamsV220 storeV2{};
        storeV2.mSize = static_cast<uint16_t>(valid2);
        storeV2.nSize = static_cast<uint16_t>(kStripN);
        storeV2.srcStride = static_cast<uint16_t>(mFrac2);
        storeV2.dstStride = kHeadWidth;
        storeV2.ndNum = 1U;

        FixpipeParamsV220 storeI0 = storeV0;
        storeI0.dstStride = kIndexWidth;
        FixpipeParamsV220 storeI1 = storeV1;
        storeI1.dstStride = kIndexWidth;
        FixpipeParamsV220 storeI2 = storeV2;
        storeI2.dstStride = kIndexWidth;
        const bool smallFrac = (mFrac0 <= 32U) || (mFrac1 <= 32U) || (mFrac2 <= 32U);
        const bool serialCube = (valid1 == 0U) && (mFrac0 <= 48U);

        for (uint32_t gTask = 0U; gTask < kTotalTasks; ++gTask) {
            uint32_t panel = 0U, ch = 0U, strip = 0U;
            DecodeTask(gTask, panel, ch, strip);
            const uint32_t bSlot = gTask & 1U;
            const uint32_t nextBSlot = bSlot ^ 1U;
            const uint32_t sBase = ch * kSubsPerChunk;

            WaitSlot2<PIPE_MTE2, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(bSlot);
            if (gTask + 1U < kTotalTasks) {
                uint32_t np = 0U, nc = 0U, ns = 0U;
                DecodeTask(gTask + 1U, np, nc, ns);
                WaitSlot2<PIPE_MTE1, PIPE_MTE2, EVENT_ID4, EVENT_ID5>(nextBSlot);
                IssuePanelBLoad(b1[nextBSlot * kBStripElems], wKeyGm, wValGm, wIdxGm, np, nc, ns);
                SetSlot2<PIPE_MTE2, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(nextBSlot);
            }

            if ((panel > 0U) && (ch == 0U) && (strip == 0U)) {
                wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
            }

            auto b1Cur = b1[bSlot * kBStripElems];
            // panel<2 (Key) drains whole 256-col panel via cc_to_ub after strip==7 (needs contiguous mFrac).
            // panel>=2 (Value/Index) streams per-strip Fixpipe: use fixed 8/4/4 KiB strides to avoid
            // Kirin X90 AIC_ERROR=0x40000 (FIXP read vs CUBE write L0C conflict) when mFrac==16.
            const uint32_t c0StrideM = (panel < 2U) ? mFrac0 : kC0StrideM;
            const uint32_t c1StrideM = (panel < 2U) ? mFrac1 : kC1StrideM;
            const uint32_t c2StrideM = (panel < 2U) ? mFrac2 : kC2StrideM;
            auto c0Strip = cSub0[strip * kStripN * c0StrideM];
            auto c1Strip = cSub1[strip * kStripN * c1StrideM];
            auto c2Strip = cSub2[strip * kStripN * c2StrideM];

            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
            LoadLeft64(a0S0[0U], a1Res0[sBase * mFrac0 * kSubK], mFrac0);
            LoadRight64Transposed(b0[0U], b1Cur[0U], kStripN);
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

            for (uint32_t s = 0U; s < kSubsPerChunk; ++s) {
                const uint32_t cur = s & 1U;
                const uint32_t nxt = cur ^ 1U;
                const uint32_t sAbs = sBase + s;

                if (valid1 > 0U) {
                    WaitSlot2<PIPE_M, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(cur);
                    LoadLeft64(a0S1[cur * kA0S1Elems], a1Res1[sAbs * mFrac1 * kSubK], mFrac1);
                    SetSlot2<PIPE_MTE1, PIPE_M, EVENT_ID2, EVENT_ID3>(cur);
                }

                WaitSlot2<PIPE_MTE1, PIPE_M, EVENT_ID0, EVENT_ID1>(cur);
                mad(reinterpret_cast<__cc__ half*>(c0Strip.GetPhyAddr()),
                    reinterpret_cast<__ca__ half*>(a0S0[cur * kA0S0Elems].GetPhyAddr()),
                    reinterpret_cast<__cb__ half*>(b0[cur * kB0SlotElems].GetPhyAddr()), 0,
                    static_cast<uint16_t>(mFrac0), static_cast<uint16_t>(kSubK), static_cast<uint16_t>(kStripN), 0,
                    false, false, sAbs == 0U);
                if (serialCube) {
                    PipeBarrier<PIPE_M>();
                }
                SetSlot2<PIPE_M, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(cur);

                if (valid2 > 0U) {
                    WaitSlot2<PIPE_M, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(cur);
                    LoadLeft64(a0S2[cur * kA0S2Elems], a1Res2[sAbs * mFrac2 * kSubK], mFrac2);
                    SetSlot2<PIPE_MTE1, PIPE_M, EVENT_ID4, EVENT_ID5>(cur);
                }

                if (valid1 > 0U) {
                    WaitSlot2<PIPE_MTE1, PIPE_M, EVENT_ID2, EVENT_ID3>(cur);
                    mad(reinterpret_cast<__cc__ half*>(c1Strip.GetPhyAddr()),
                        reinterpret_cast<__ca__ half*>(a0S1[cur * kA0S1Elems].GetPhyAddr()),
                        reinterpret_cast<__cb__ half*>(b0[cur * kB0SlotElems].GetPhyAddr()), 0,
                        static_cast<uint16_t>(mFrac1), static_cast<uint16_t>(kSubK), static_cast<uint16_t>(kStripN), 0,
                        false, false, sAbs == 0U);
                    SetSlot2<PIPE_M, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(cur);
                }

                if (s + 1U < kSubsPerChunk) {
                    WaitSlot2<PIPE_M, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(nxt);
                    WaitSlot2<PIPE_M, PIPE_MTE1, EVENT_ID6, EVENT_ID7>(nxt);
                    LoadLeft64(a0S0[nxt * kA0S0Elems], a1Res0[(sAbs + 1U) * mFrac0 * kSubK], mFrac0);
                    LoadRight64Transposed(b0[nxt * kB0SlotElems], b1Cur[(s + 1U) * kB0SlotElems], kStripN);
                    SetSlot2<PIPE_MTE1, PIPE_M, EVENT_ID0, EVENT_ID1>(nxt);
                }

                if (valid2 > 0U) {
                    WaitSlot2<PIPE_MTE1, PIPE_M, EVENT_ID4, EVENT_ID5>(cur);
                    mad(reinterpret_cast<__cc__ half*>(c2Strip.GetPhyAddr()),
                        reinterpret_cast<__ca__ half*>(a0S2[cur * kA0S2Elems].GetPhyAddr()),
                        reinterpret_cast<__cb__ half*>(b0[cur * kB0SlotElems].GetPhyAddr()), 0,
                        static_cast<uint16_t>(mFrac2), static_cast<uint16_t>(kSubK), static_cast<uint16_t>(kStripN), 0,
                        false, false, sAbs == 0U);
                    SetSlot2<PIPE_M, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(cur);
                }
                SetSlot2<PIPE_M, PIPE_MTE1, EVENT_ID6, EVENT_ID7>(cur);
            }

            SetSlot2<PIPE_MTE1, PIPE_MTE2, EVENT_ID4, EVENT_ID5>(bSlot);

            if (ch == 1U) {
                if (panel < 2U) {
                    if (strip + 1U == kStrips256) {
                        if (panel == 0U) {
                            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
                        }
                        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                        const uint64_t headBase = static_cast<uint64_t>(panel) * plan.rows * kHeadWidth;
                        DrainKeyPanelToGm(cSub0, cSub1, cSub2, kUbPool, ropeAllUb, gainF32, keyGm, headBase, mBase,
                                          valid0, mFrac0, valid1, mFrac1, valid2, mFrac2, plan.epsilon, ubSeq,
                                          ubMte3Busy);
                        set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
                    }
                } else if (panel < 4U) {
                    const uint64_t headBase = static_cast<uint64_t>(panel - 2U) * plan.rows * kHeadWidth;
                    const uint32_t col0 = strip * kStripN;
                    switch (strip) {
                        case 0U:
                            set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                            break;
                        case 1U:
                            set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
                            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
                            break;
                        case 2U:
                            set_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
                            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
                            break;
                        case 3U:
                            set_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
                            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
                            break;
                        case 4U:
                            set_flag(PIPE_M, PIPE_FIX, EVENT_ID4);
                            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID4);
                            break;
                        case 5U:
                            set_flag(PIPE_M, PIPE_FIX, EVENT_ID5);
                            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID5);
                            break;
                        case 6U:
                            set_flag(PIPE_M, PIPE_FIX, EVENT_ID6);
                            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID6);
                            break;
                        default:
                            set_flag(PIPE_M, PIPE_FIX, EVENT_ID7);
                            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID7);
                            break;
                    }
                    Fixpipe<half, half, kRowMajor>(valGm[headBase + static_cast<uint64_t>(mBase) * kHeadWidth + col0],
                                                   c0Strip, storeV0);
                    if (valid1 > 0U) {
                        Fixpipe<half, half, kRowMajor>(
                            valGm[headBase + static_cast<uint64_t>(mBase + kTM0) * kHeadWidth + col0], c1Strip,
                            storeV1);
                    }
                    if (valid2 > 0U) {
                        Fixpipe<half, half, kRowMajor>(
                            valGm[headBase + static_cast<uint64_t>(mBase + kTM0 + kTM1) * kHeadWidth + col0], c2Strip,
                            storeV2);
                    }
                    if (smallFrac && (strip + 1U < kStrips256)) {
                        set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
                        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
                    }
                    if (strip + 1U == kStrips256) {
                        set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
                    }
                } else {
                    const uint32_t col0 = strip * kStripN;
                    switch (strip) {
                        case 0U:
                            set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                            break;
                        case 1U:
                            set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
                            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
                            break;
                        case 2U:
                            set_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
                            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
                            break;
                        default:
                            set_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
                            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
                            break;
                    }
                    Fixpipe<half, half, kRowMajor>(rawGm[static_cast<uint64_t>(mBase) * kIndexWidth + col0], c0Strip,
                                                   storeI0);
                    if (valid1 > 0U) {
                        Fixpipe<half, half, kRowMajor>(rawGm[static_cast<uint64_t>(mBase + kTM0) * kIndexWidth + col0],
                                                       c1Strip, storeI1);
                    }
                    if (valid2 > 0U) {
                        Fixpipe<half, half, kRowMajor>(
                            rawGm[static_cast<uint64_t>(mBase + kTM0 + kTM1) * kIndexWidth + col0], c2Strip, storeI2);
                    }
                    if (smallFrac && (strip + 1U < 4U)) {
                        set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
                        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
                    }
                }
            }
        }

        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
        PipeBarrier<PIPE_FIX>();
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    }

    for (uint32_t slot = 0U; slot < kKUbSlots; ++slot) {
        if (ubMte3Busy[slot]) {
            WaitSlot4<PIPE_MTE3, PIPE_FIX>(slot);
            ubMte3Busy[slot] = false;
        }
    }
    PipeBarrier<PIPE_MTE3>();
    PipeBarrier<PIPE_FIX>();
}
