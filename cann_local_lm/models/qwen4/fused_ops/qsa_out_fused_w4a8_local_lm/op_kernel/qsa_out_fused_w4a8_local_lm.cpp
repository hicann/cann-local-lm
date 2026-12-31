// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software; you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

/*
 * QsaOutFusedW4a8LocalLM (Kirin X90 dav-l300 Wave-5 v3 Hardware PIPE_FIX L1-Accumulation):
 * Fused QsaSigmoidGateQuant + o_proj W4A8 ([M, 4096] x [4096, 2048], G=128, 0 B weight repack!).
 * - Phase 1A (Sigmoid(gate)*attn + Dynamic A8 Quant -> Direct NZ in L1):
 *   * 2-row double-buffered MTE2 streaming (16 KiB attn + 16 KiB gate per burst, 4 rows in flight -> 0 MTE2 bubbles!).
 *   * 4x unrolled GateQuantRowsVF + hardware Cast<int8_t> + direct copy_ubuf_to_cbuf NZ scatter.
 *   * Overlaps prior superblock's final nt=15 outL1 -> GM drain inside Phase 1A (disjoint UB [0..80 KiB) vs [80..88
 * KiB))!
 * - Phase 1B (MSuper=192 = 2x96 A-resident 768 KiB + 3-bank 4-group B+S 108 KiB + 4-bank partialL1 96 KiB
 *             + out0/1L1 48 KiB = 1020 KiB <= 1024 KiB L1):
 *   * Hardware PIPE_FIX FP16 L1-accumulation (set_elt_src_para + copy_matrix_cc_to_cbuf eltwiseMode=1) across
 *     g=0..30 into 2 alternating FP16 L1 partial banks per sub-tile, with g=31 writing final accumulated ND sum
 *     directly into acc0Ub_/acc1Ub_ -> ZERO AddAccN128VF, ZERO raw0/1Ub, 100% bit-exact FP16 left-associative order!
 *   * In-place EpilogueInPlaceN128VF -> 192-cyc UB->L1 (out0/1L1) -> double-buffered 16-row (2x4 KiB) chunkUb_
 *     background GM drain across g=0..30 with ZERO PIPE_V usage and ZERO FIXP stall!
 *   * Balanced tail sub-tile split (128 -> 64+64).
 * - Strict Kirin X90 silicon compliance: KERNEL_TYPE_AIC_ONLY, 0 TPipe, 0 PIPE_ALL, 0 reg-form WAIT_FLAG,
 *   BAR.F bracketing every MOV_L1_TO_FB (<= 2 KiB), mFrac==16 BAR.M drain guard.
 */

#include "kernel_operator.h"
#include "qsa_out_fused_w4a8_tiling.h"

using namespace AscendC;

namespace {
namespace V = AscendC::MicroAPI;

constexpr uint32_t kK = 4096U;
constexpr uint32_t kN = 2048U;
constexpr uint32_t kGroupK = 128U;
constexpr uint32_t kGroups = kK / kGroupK; // 32
constexpr uint32_t kK1Total = kK / 32U;    // 128

constexpr uint32_t kAFracM = 16U;
constexpr uint32_t kAFracK = 32U;
constexpr uint32_t kAFracBytes = kAFracM * kAFracK; // 512 B
constexpr uint32_t kK1PerGroup = kGroupK / kAFracK; // 4
constexpr uint32_t kBFracN = 16U;
constexpr uint32_t kBFracK = 64U;
constexpr uint32_t kBFracBytes = (kBFracN * kBFracK) / 2U;         // 512 B
constexpr uint32_t kInt32PerBFrac = kBFracBytes / sizeof(int32_t); // 128
constexpr uint32_t kJPerGroup = kGroupK / kBFracK;                 // 2
constexpr uint32_t kN1Total = kN / kBFracN;                        // 128

// MSuper=192 (2x96): aL1(768) + 3-bank 4-group B+S(108) + 4-bank partialL1(96) + out0/1L1(48) = 1020 KiB <= 1024 KiB!
constexpr uint32_t kTM = 96U;
constexpr uint32_t kTN = 128U;
constexpr uint32_t kTCol = kTN / kBFracN;                      // 8
constexpr uint32_t kTileElems = kTM * kTN;                     // 12288 halfs = 24 KiB
constexpr uint32_t kAL0SlotBytes = kTM * kGroupK;              // 12 KiB
constexpr uint32_t kBL0SlotBytes = (kGroupK * kTN) / 2U;       // 8 KiB
constexpr uint32_t kASubBytes = kTM * kK;                      // 384 KiB
constexpr uint32_t kGBank = 4U;                                // 512 K per bank (4 groups; 2x 2 KiB FBUF loads!)
constexpr uint32_t kJBank = kGBank * kJPerGroup;               // 8
constexpr uint32_t kNBanks = 3U;                               // 3 banks = 1536 K resident in L1!
constexpr uint32_t kBanksPerNt = kGroups / kGBank;             // 8
constexpr uint32_t kNtTotal = kN / kTN;                        // 16
constexpr uint32_t kTotalBanks = kBanksPerNt * kNtTotal;       // 128
constexpr uint32_t kBBankBytes = kJBank * kTCol * kBFracBytes; // 32 KiB
constexpr uint32_t kSBankElems = kGBank * kTN;                 // 512 uint64 = 4 KiB
constexpr uint32_t kMSuperRows = 2U * kTM;                     // 192
constexpr uint32_t kStageBatch = 2U;                           // 2 rows/burst double-buffered = 80 KiB UB
constexpr uint32_t kOutChunkRows = 16U; // 16 rows = 4 KiB (6 chunks/sub = 12 chunks, double-buffered!)

constexpr V::CastTrait kEven{V::RegLayout::ZERO, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr V::CastTrait kOdd{V::RegLayout::ONE, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr V::CastTrait kRound{V::RegLayout::ZERO, V::SatMode::SAT, V::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

__aicore__ inline uint32_t MinU(uint32_t a, uint32_t b) { return a < b ? a : b; }
__aicore__ inline uint32_t CeilDivU(uint32_t a, uint32_t b) { return (a + b - 1U) / b; }

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Wait01(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else {
        wait_flag(Src, Dst, EVENT_ID1);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set01(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else {
        set_flag(Src, Dst, EVENT_ID1);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Wait23(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID2);
    } else {
        wait_flag(Src, Dst, EVENT_ID3);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set23(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID2);
    } else {
        set_flag(Src, Dst, EVENT_ID3);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Wait56(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID5);
    } else {
        wait_flag(Src, Dst, EVENT_ID6);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set56(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID5);
    } else {
        set_flag(Src, Dst, EVENT_ID6);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Wait012(uint32_t b)
{
    if (b == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else if (b == 1U) {
        wait_flag(Src, Dst, EVENT_ID1);
    } else {
        wait_flag(Src, Dst, EVENT_ID2);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set012(uint32_t b)
{
    if (b == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else if (b == 1U) {
        set_flag(Src, Dst, EVENT_ID1);
    } else {
        set_flag(Src, Dst, EVENT_ID2);
    }
}

// 4x unrolled bit-exact sigmoid(gate)*attention + dynamic A8 quant -> contiguous FP16 (for hardware Cast<int8_t>!)
__simd_vf__ inline void GateQuantRowsVF(__ubuf__ half* attention, __ubuf__ half* gate, __ubuf__ float* scales,
                                        uint16_t rowBatch)
{
    auto hm = V::CreateMask<half>();
    auto fm = V::CreateMask<float>();
    auto first = V::CreateMask<float, V::MaskPattern::VL1>();

    V::RegTensor<half> lower, one, high, low;
    V::Duplicate(lower, static_cast<half>(-10.5f), hm);
    V::Duplicate(one, static_cast<half>(1.0f), hm);
    V::Duplicate(high, static_cast<half>(127.0f), hm);
    V::Duplicate(low, static_cast<half>(-127.0f), hm);

    for (uint16_t row = 0U; row < rowBatch; ++row) {
        __ubuf__ half* aRow = attention + static_cast<uint32_t>(row) * kK;
        __ubuf__ half* gRow = gate + static_cast<uint32_t>(row) * kK;

        V::RegTensor<half> peak0, peak1, peak2, peak3;
        V::Duplicate(peak0, static_cast<half>(0.0f), hm);
        V::Duplicate(peak1, static_cast<half>(0.0f), hm);
        V::Duplicate(peak2, static_cast<half>(0.0f), hm);
        V::Duplicate(peak3, static_cast<half>(0.0f), hm);

        for (uint16_t col = 0U; col < static_cast<uint16_t>(kK); col += 512U) {
            V::RegTensor<half> x0, x1, x2, x3, g0, g1, g2, g3;
            V::RegTensor<half> d0, d1, d2, d3, s0, s1, s2, s3, m0, m1, m2, m3;
            V::DataCopy(x0, aRow + col);
            V::DataCopy(x1, aRow + col + 128U);
            V::DataCopy(x2, aRow + col + 256U);
            V::DataCopy(x3, aRow + col + 384U);
            V::DataCopy(g0, gRow + col);
            V::DataCopy(g1, gRow + col + 128U);
            V::DataCopy(g2, gRow + col + 256U);
            V::DataCopy(g3, gRow + col + 384U);

            V::Max(g0, g0, lower, hm);
            V::Max(g1, g1, lower, hm);
            V::Max(g2, g2, lower, hm);
            V::Max(g3, g3, lower, hm);
            V::Muls(g0, g0, static_cast<half>(-1.0f), hm);
            V::Muls(g1, g1, static_cast<half>(-1.0f), hm);
            V::Muls(g2, g2, static_cast<half>(-1.0f), hm);
            V::Muls(g3, g3, static_cast<half>(-1.0f), hm);
            V::Exp(d0, g0, hm);
            V::Exp(d1, g1, hm);
            V::Exp(d2, g2, hm);
            V::Exp(d3, g3, hm);
            V::Add(d0, d0, one, hm);
            V::Add(d1, d1, one, hm);
            V::Add(d2, d2, one, hm);
            V::Add(d3, d3, one, hm);
            vrec(s0, d0, hm, __cce_simd::MODE_ZEROING);
            vrec(s1, d1, hm, __cce_simd::MODE_ZEROING);
            vrec(s2, d2, hm, __cce_simd::MODE_ZEROING);
            vrec(s3, d3, hm, __cce_simd::MODE_ZEROING);
            V::Mul(x0, x0, s0, hm);
            V::Mul(x1, x1, s1, hm);
            V::Mul(x2, x2, s2, hm);
            V::Mul(x3, x3, s3, hm);

            V::DataCopy(aRow + col, x0, hm);
            V::DataCopy(aRow + col + 128U, x1, hm);
            V::DataCopy(aRow + col + 256U, x2, hm);
            V::DataCopy(aRow + col + 384U, x3, hm);

            V::Abs(m0, x0, hm);
            V::Abs(m1, x1, hm);
            V::Abs(m2, x2, hm);
            V::Abs(m3, x3, hm);
            V::Max(peak0, peak0, m0, hm);
            V::Max(peak1, peak1, m1, hm);
            V::Max(peak2, peak2, m2, hm);
            V::Max(peak3, peak3, m3, hm);
        }

        V::Max(peak0, peak0, peak1, hm);
        V::Max(peak2, peak2, peak3, hm);
        V::Max(peak0, peak0, peak2, hm);

        V::RegTensor<float> even, odd, scale, divisor, inverse;
        V::Cast<float, half, kEven>(even, peak0, hm);
        V::Cast<float, half, kOdd>(odd, peak0, hm);
        V::Max(even, even, odd, fm);
        V::ReduceMax(scale, even, fm);
        V::Muls(scale, scale, 1.0f / 127.0f, first);
        V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(scales + row, scale, first);
        V::Duplicate(divisor, 1e-30f, first);
        V::Max(scale, scale, divisor, first);
        V::Duplicate(divisor, 1.0f, first);
        V::Div(inverse, divisor, scale, first);

        V::RegTensor<half> reciprocal;
        V::Cast<half, float, kRound>(reciprocal, inverse, first);
        V::Duplicate<half, V::HighLowPart::LOWEST>(reciprocal, reciprocal, hm);

        V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();

        for (uint16_t col = 0U; col < static_cast<uint16_t>(kK); col += 512U) {
            V::RegTensor<half> x0, x1, x2, x3;
            V::DataCopy(x0, aRow + col);
            V::DataCopy(x1, aRow + col + 128U);
            V::DataCopy(x2, aRow + col + 256U);
            V::DataCopy(x3, aRow + col + 384U);
            V::Mul(x0, x0, reciprocal, hm);
            V::Mul(x1, x1, reciprocal, hm);
            V::Mul(x2, x2, reciprocal, hm);
            V::Mul(x3, x3, reciprocal, hm);
            V::Max(x0, x0, low, hm);
            V::Max(x1, x1, low, hm);
            V::Max(x2, x2, low, hm);
            V::Max(x3, x3, low, hm);
            V::Min(x0, x0, high, hm);
            V::Min(x1, x1, high, hm);
            V::Min(x2, x2, high, hm);
            V::Min(x3, x3, high, hm);
            V::DataCopy(gRow + col, x0, hm);
            V::DataCopy(gRow + col + 128U, x1, hm);
            V::DataCopy(gRow + col + 256U, x2, hm);
            V::DataCopy(gRow + col + 384U, x3, hm);
        }
    }
}

// 4x RVEC unrolled in-place linear epilogue (N=128); hardware PIPE_FIX already accumulated all 32 groups into acc!
__simd_vf__ inline void EpilogueInPlaceN128VF(__ubuf__ half* acc, __ubuf__ half* scaleH, __ubuf__ half* bias,
                                              uint16_t mRows)
{
    auto maskH = V::CreateMask<half>();
    V::RegTensor<half> b;
    V::DataCopy(b, bias);
    uint16_t r = 0U;
    for (; r + 4U <= mRows; r += 4U) {
        const uint32_t base = static_cast<uint32_t>(r) * 128U;
        V::RegTensor<half> s0, s1, s2, s3, a0, a1, a2, a3;
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(s0, scaleH + r);
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(s1, scaleH + r + 1U);
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(s2, scaleH + r + 2U);
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(s3, scaleH + r + 3U);
        V::DataCopy(a0, acc + base);
        V::DataCopy(a1, acc + base + 128U);
        V::DataCopy(a2, acc + base + 256U);
        V::DataCopy(a3, acc + base + 384U);
        V::Mul<half>(a0, a0, s0, maskH);
        V::Mul<half>(a1, a1, s1, maskH);
        V::Mul<half>(a2, a2, s2, maskH);
        V::Mul<half>(a3, a3, s3, maskH);
        V::Add<half>(a0, a0, b, maskH);
        V::Add<half>(a1, a1, b, maskH);
        V::Add<half>(a2, a2, b, maskH);
        V::Add<half>(a3, a3, b, maskH);
        V::DataCopy(acc + base, a0, maskH);
        V::DataCopy(acc + base + 128U, a1, maskH);
        V::DataCopy(acc + base + 256U, a2, maskH);
        V::DataCopy(acc + base + 384U, a3, maskH);
    }
    for (; r < mRows; ++r) {
        const uint32_t base = static_cast<uint32_t>(r) * 128U;
        V::RegTensor<half> s0, a0;
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(s0, scaleH + r);
        V::DataCopy(a0, acc + base);
        V::Mul<half>(a0, a0, s0, maskH);
        V::Add<half>(a0, a0, b, maskH);
        V::DataCopy(acc + base, a0, maskH);
    }
}

struct TileCtx {
    uint32_t m0;
    uint32_t mAct;
    uint32_t n1t;
    uint32_t mFrac;
};

struct PendingL1Out {
    bool active;
    bool waitMte3ToMte1;
    uint32_t m0;
    uint32_t nt;
    uint32_t mAct;
    uint32_t rowOff;
};
} // namespace

class QsaOutFusedW4a8Kernel {
public:
    __aicore__ QsaOutFusedW4a8Kernel() = default;

    __aicore__ inline void Init(GM_ADDR attnAddr, GM_ADDR gateAddr, GM_ADDR x2Addr, GM_ADDR biasAddr,
                                GM_ADDR x2ScaleAddr, GM_ADDR yAddr, uint32_t m, uint32_t liveRows)
    {
        m_ = m;
        liveRows_ = MinU(liveRows, m);

        attnGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(attnAddr), static_cast<uint64_t>(m_) * kK);
        gateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gateAddr), static_cast<uint64_t>(m_) * kK);
        x2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(x2Addr),
                              static_cast<uint64_t>(kK / kBFracK) * kN1Total * kInt32PerBFrac);
        biasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(biasAddr), kN);
        x2ScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(x2ScaleAddr),
                                   static_cast<uint64_t>(kGroups) * kN);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(yAddr), static_cast<uint64_t>(m_) * kN);

        constexpr uint32_t kL1CapBytes = 1024U * 1024U;
        constexpr uint32_t kL0ACapBytes = 64U * 1024U;
        constexpr uint32_t kL0BCapBytes = 64U * 1024U;
        constexpr uint32_t kL0CCapBytes = 128U * 1024U;
        constexpr uint32_t kUbCapBytes = 128U * 1024U;
        constexpr uint32_t kPhaseAUbBytes = 81920U;
        static_assert(2U * kASubBytes + kNBanks * kBBankBytes + kNBanks * kSBankElems * sizeof(uint64_t) +
                              6U * kTileElems * sizeof(half) <=
                          kL1CapBytes,
                      "QsaOutFusedW4a8 L1 overflow");
        static_assert(2U * kAL0SlotBytes <= kL0ACapBytes, "QsaOutFusedW4a8 L0A overflow");
        static_assert(2U * kBL0SlotBytes <= kL0BCapBytes, "QsaOutFusedW4a8 L0B overflow");
        static_assert(2U * kTileElems * sizeof(int32_t) <= kL0CCapBytes, "QsaOutFusedW4a8 L0C overflow");
        static_assert(2U * kTileElems * sizeof(half) <= kPhaseAUbBytes, "QsaOutFusedW4a8 acc UB alias overflow");
        static_assert(
            4U * (kStageBatch * kK) * sizeof(half) + 2U * (kStageBatch * kK) * sizeof(int8_t) <= kPhaseAUbBytes,
            "QsaOutFusedW4a8 Phase 1A UB alias overflow");
        static_assert(kPhaseAUbBytes + 2U * (kOutChunkRows * kTN) * sizeof(half) + kMSuperRows * sizeof(float) +
                              kMSuperRows * sizeof(half) + (2U * kTN) * sizeof(half) <=
                          kUbCapBytes,
                      "QsaOutFusedW4a8 UB overflow");

        // L1: 768 KiB A + 96 KiB (3x32K B) + 12 KiB (3x4K S) + 96 KiB (4x24K partialL1_)
        //     + 48 KiB (out0/1L1) = 1020 KiB <= 1024 KiB!
        aBufL1_ = l1_.Alloc<TPosition::A1, int8_t>(2U * kASubBytes);
        bBufL1I32_ = l1_.Alloc<TPosition::B1, int32_t>((kNBanks * kBBankBytes) / sizeof(int32_t));
        bBufL1_ = bBufL1I32_.ReinterpretCast<int8_t>();
        sBufL1U64_ = l1_.Alloc<TPosition::B1, uint64_t>(kNBanks * kSBankElems);
        partialL1_ = l1_.Alloc<TPosition::B1, half>(4U * kTileElems);
        out0L1_ = l1_.Alloc<TPosition::B1, half>(kTileElems);
        out1L1_ = l1_.Alloc<TPosition::B1, half>(kTileElems);

        // L0A: 24 KiB, L0B: 16 KiB, L0C: 96 KiB
        aBufL0_ = l0a_.Alloc<TPosition::A2, int8_t>(2U * kAL0SlotBytes);
        bBufL0_ = l0b_.Alloc<TPosition::B2, int8_t>(2U * kBL0SlotBytes);
        cBufL0_ = l0c_.Alloc<TPosition::CO1, int32_t>(2U * kTileElems);

        // UB: [0..48 KiB) acc0/1Ub_ + [48..80 KiB) pad (aliased with [0..80 KiB) Phase 1A!)
        //   + [80..88 KiB) double-buffered chunkUb_[0..1] (2x4 KiB) + 1.625 KiB aux = 89.625 KiB <= 118 KiB!
        acc0Ub_ = ub_.Alloc<TPosition::VECCALC, half>(kTileElems);                                     //  0..24 KiB
        acc1Ub_ = ub_.Alloc<TPosition::VECCALC, half>(kTileElems);                                     // 24..48 KiB
        phaseAPadUb_ = ub_.Alloc<TPosition::VECCALC, int8_t>(81920U - 2U * kTileElems * sizeof(half)); // 48..80 KiB

        // Phase 1A views [0..80 KiB): 2-row double-buffered attn/gate (64 KiB) + xRow (16 KiB)
        LocalMemAllocator<Hardware::UB> ubA;
        attnUb_[0] = ubA.Alloc<TPosition::VECCALC, half>(kStageBatch * kK);   //  0..16 KiB
        attnUb_[1] = ubA.Alloc<TPosition::VECCALC, half>(kStageBatch * kK);   // 16..32 KiB
        gateUb_[0] = ubA.Alloc<TPosition::VECCALC, half>(kStageBatch * kK);   // 32..48 KiB
        gateUb_[1] = ubA.Alloc<TPosition::VECCALC, half>(kStageBatch * kK);   // 48..64 KiB
        xRowUb_[0] = ubA.Alloc<TPosition::VECCALC, int8_t>(kStageBatch * kK); // 64..72 KiB
        xRowUb_[1] = ubA.Alloc<TPosition::VECCALC, int8_t>(kStageBatch * kK); // 72..80 KiB

        chunkUb_[0] = ub_.Alloc<TPosition::VECCALC, half>(kOutChunkRows * kTN); // 80..84 KiB
        chunkUb_[1] = ub_.Alloc<TPosition::VECCALC, half>(kOutChunkRows * kTN); // 84..88 KiB
        x1ScaleUb_ = ub_.Alloc<TPosition::VECCALC, float>(kMSuperRows);         // 0.750 KiB
        x1ScaleH_ = ub_.Alloc<TPosition::VECCALC, half>(kMSuperRows);           // 0.375 KiB
        biasUb_ = ub_.Alloc<TPosition::VECCALC, half>(2U * kTN);                // 0.500 KiB
    }

    __aicore__ inline void Process()
    {
        if (liveRows_ == 0U) {
            return;
        }
        set_loop3_para(1);
        fbuf_ = AscendCUtils::GetTemporaryFbBufferAddr<uint64_t>(0, 2U * kTN);
        fpcSlot0_ = (reinterpret_cast<uint64_t>(fbuf_) >> 7U) << 8U;
        fpcSlot1_ = (reinterpret_cast<uint64_t>(fbuf_ + kTN) >> 7U) << 8U;
        set_fpc(fpcSlot0_);
        PipeBarrier<PIPE_FIX>();

        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID1);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
        set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID2);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5); // bias0
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6); // bias1

        pend_[0] = {false, false, 0U, 0U, 0U, 0U};
        pend_[1] = {false, false, 0U, 0U, 0U, 0U};
        outL1Mte1ToMte3_[0] = false;
        outL1Mte1ToMte3_[1] = false;
        chunkMte3Pending_[0] = false;
        chunkMte3Pending_[1] = false;
        chunkNextSlot_ = 0U;

        auto* acc0Ptr = reinterpret_cast<__ubuf__ half*>(acc0Ub_.GetPhyAddr());
        auto* acc1Ptr = reinterpret_cast<__ubuf__ half*>(acc1Ub_.GetPhyAddr());

        const uint32_t numSupers = CeilDivU(liveRows_, kMSuperRows);
        for (uint32_t superIdx = 0U; superIdx < numSupers; ++superIdx) {
            const uint32_t m0Base = superIdx * kMSuperRows;
            const uint32_t totalRows = MinU(kMSuperRows, liveRows_ - m0Base);
            const bool reverse = (superIdx & 1U) != 0U;

            TileCtx ctxs[2] = {};
            uint32_t subCount = 1U;
            if (totalRows <= kTM) {
                const uint32_t n1t0 = CeilDivU(totalRows, kAFracM);
                ctxs[0] = {m0Base, totalRows, n1t0, n1t0 * kAFracM};
            } else {
                subCount = 2U;
                const uint32_t mAct0 = (totalRows == kMSuperRows) ?
                                           kTM :
                                           MinU(kTM, CeilDivU(CeilDivU(totalRows, 2U), kAFracM) * kAFracM);
                const uint32_t mAct1 = totalRows - mAct0;
                const uint32_t n1t0 = CeilDivU(mAct0, kAFracM);
                const uint32_t n1t1 = CeilDivU(mAct1, kAFracM);
                ctxs[0] = {m0Base, mAct0, n1t0, n1t0 * kAFracM};
                ctxs[1] = {m0Base + mAct0, mAct1, n1t1, n1t1 * kAFracM};
            }
            const bool isPaired = (subCount == 2U);

            auto ntOf = [&](uint32_t step) __aicore__ -> uint32_t { return reverse ? (kNtTotal - 1U - step) : step; };

            StageSuperTileToL1(m0Base, totalRows, ntOf(0U), ntOf(1U), (superIdx > 0U), ctxs);

            for (uint32_t step = 0U; step < kNtTotal; ++step) {
                const uint32_t nt = ntOf(step);
                const uint32_t bBaseIdx = kBanksPerNt * step;
                const uint32_t bank0 = bBaseIdx % kNBanks;
                const uint32_t bSlotBias = step & 1U;
                const uint32_t biasUbOff = (bSlotBias == 0U) ? 0U : kTN;

                Wait012<PIPE_MTE2, PIPE_MTE1>(bank0);
                Wait012<PIPE_MTE2, PIPE_FIX>(bank0);

                if (isPaired) {
                    const TileCtx& ctx0 = ctxs[0];
                    const TileCtx& ctx1 = ctxs[1];

                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                    LoadL1ToL0A(0U, 0U, ctx0.n1t, ctx0.mFrac);
                    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
                    LoadL1ToL0B(0U, bank0 * kBBankBytes);
                    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                    LoadL1ToL0A(1U, kASubBytes, ctx1.n1t, ctx1.mFrac);
                    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

#pragma clang loop unroll(disable)
                    for (uint32_t g = 0U; g < kGroups; ++g) {
                        const uint32_t bSlot = g & 1U;
                        const uint32_t nextBSlot = bSlot ^ 1U;
                        const uint32_t bInNt = g >> 2U;
                        const uint32_t gInB = g & 3U;
                        const uint32_t curIdx = bBaseIdx + bInNt;
                        const uint32_t curBank = curIdx % kNBanks;

                        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                        Wait23<PIPE_MTE1, PIPE_M>(bSlot);
                        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                        EmitMmad(0U, bSlot, 0U, ctx0.mFrac);
                        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);

                        if (g + 1U < kGroups) {
                            const uint32_t ng = g + 1U;
                            const uint32_t nbInNt = ng >> 2U;
                            const uint32_t ngInB = ng & 3U;
                            const uint32_t nBank = (bBaseIdx + nbInNt) % kNBanks;
                            if (ngInB == 0U) {
                                Wait012<PIPE_MTE2, PIPE_MTE1>(nBank);
                            }
                            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                            LoadL1ToL0A(0U, ng * kGroupK * ctx0.mFrac, ctx0.n1t, ctx0.mFrac);
                            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                            Wait23<PIPE_M, PIPE_MTE1>(nextBSlot);
                            LoadL1ToL0B(nextBSlot, nBank * kBBankBytes + ngInB * kJPerGroup * kTCol * kBFracBytes);
                            Set23<PIPE_MTE1, PIPE_M>(nextBSlot);
                        }

                        if (gInB == 3U) {
                            Set012<PIPE_MTE1, PIPE_MTE2>(curBank);
                        }

                        if ((gInB == 0U) && (bInNt > 0U)) {
                            Wait012<PIPE_MTE2, PIPE_FIX>(curBank);
                        }
                        if ((g & 1U) == 0U) {
                            LoadFbuf16Bursts(curBank * kSBankElems + gInB * kTN);
                        } else {
                            set_fpc(fpcSlot1_);
                        }
                        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                        AccumulateGroup<0U>(g, ctx0.mAct, ctx0.mFrac, acc0Ptr);

                        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
                        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
                        EmitMmad(1U, bSlot, 1U, ctx1.mFrac);
                        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                        Set23<PIPE_M, PIPE_MTE1>(bSlot);
                        set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);

                        if (g + 1U < kGroups) {
                            const uint32_t ng = g + 1U;
                            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                            LoadL1ToL0A(1U, kASubBytes + ng * kGroupK * ctx1.mFrac, ctx1.n1t, ctx1.mFrac);
                            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
                        }

                        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
                        AccumulateGroup<1U>(g, ctx1.mAct, ctx1.mFrac, acc1Ptr);

                        if (gInB == 3U) {
                            Set012<PIPE_FIX, PIPE_MTE2>(curBank);
                            const uint32_t nxtIdx = curIdx + kNBanks;
                            if (nxtIdx < kTotalBanks) {
                                LoadBBank(curBank, ntOf(nxtIdx / kBanksPerNt), nxtIdx % kBanksPerNt);
                            }
                        }

                        // ZERO PIPE_V during g=0..30! Evenly pace outL1 -> GM drain across even g=0..30!
                        if (g < kGroups - 1U) {
                            if (((g & 1U) == 0U) && (pend_[0].active || pend_[1].active)) {
                                StepPendingOut();
                            }
                        } else {
                            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
                            Wait56<PIPE_MTE2, PIPE_V>(bSlotBias);
                            RunEpilogue(acc0Ptr, ctx0.mAct, 0U, biasUbOff);
                            FlushPendingOutSlot(0U);
                            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(out0L1_.GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ void*>(acc0Ub_.GetPhyAddr()), 0, 1,
                                              static_cast<uint16_t>((ctx0.mAct * kTN * sizeof(half)) / 32U), 0, 0);
                            set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0);
                            set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID5);
                            pend_[0] = {true, true, ctx0.m0, nt, ctx0.mAct, 0U};
                        }
                    }

                    wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
                    RunEpilogue(acc1Ptr, ctx1.mAct, ctx0.mAct, biasUbOff);
                    Set56<PIPE_V, PIPE_MTE2>(bSlotBias);
                    if (step + 2U < kNtTotal) {
                        LoadBiasSlot(bSlotBias, ntOf(step + 2U) * kTN);
                    }
                    FlushPendingOutSlot(1U);
                    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
                    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
                    copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(out1L1_.GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ void*>(acc1Ub_.GetPhyAddr()), 0, 1,
                                      static_cast<uint16_t>((ctx1.mAct * kTN * sizeof(half)) / 32U), 0, 0);
                    set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID1);
                    set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID6);
                    pend_[1] = {true, true, ctx1.m0, nt, ctx1.mAct, 0U};
                } else {
                    const TileCtx& ctx = ctxs[0];

                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                    LoadL1ToL0A(0U, 0U, ctx.n1t, ctx.mFrac);
                    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
                    LoadL1ToL0B(0U, bank0 * kBBankBytes);
                    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);

#pragma clang loop unroll(disable)
                    for (uint32_t g = 0U; g < kGroups; ++g) {
                        const uint32_t slot = g & 1U;
                        const uint32_t nextSlot = slot ^ 1U;
                        const uint32_t bInNt = g >> 2U;
                        const uint32_t gInB = g & 3U;
                        const uint32_t curIdx = bBaseIdx + bInNt;
                        const uint32_t curBank = curIdx % kNBanks;

                        Wait01<PIPE_MTE1, PIPE_M>(slot);
                        Wait23<PIPE_MTE1, PIPE_M>(slot);
                        Wait01<PIPE_FIX, PIPE_M>(slot);
                        EmitMmad(slot, slot, slot, ctx.mFrac);
                        Set01<PIPE_M, PIPE_MTE1>(slot);
                        Set23<PIPE_M, PIPE_MTE1>(slot);
                        Set01<PIPE_M, PIPE_FIX>(slot);

                        if (g + 1U < kGroups) {
                            const uint32_t ng = g + 1U;
                            const uint32_t nbInNt = ng >> 2U;
                            const uint32_t ngInB = ng & 3U;
                            const uint32_t nBank = (bBaseIdx + nbInNt) % kNBanks;
                            if (ngInB == 0U) {
                                Wait012<PIPE_MTE2, PIPE_MTE1>(nBank);
                            }
                            Wait01<PIPE_M, PIPE_MTE1>(nextSlot);
                            LoadL1ToL0A(nextSlot, ng * kGroupK * ctx.mFrac, ctx.n1t, ctx.mFrac);
                            Set01<PIPE_MTE1, PIPE_M>(nextSlot);
                            Wait23<PIPE_M, PIPE_MTE1>(nextSlot);
                            LoadL1ToL0B(nextSlot, nBank * kBBankBytes + ngInB * kJPerGroup * kTCol * kBFracBytes);
                            Set23<PIPE_MTE1, PIPE_M>(nextSlot);
                        }

                        if (gInB == 3U) {
                            Set012<PIPE_MTE1, PIPE_MTE2>(curBank);
                        }

                        if ((gInB == 0U) && (bInNt > 0U)) {
                            Wait012<PIPE_MTE2, PIPE_FIX>(curBank);
                        }
                        if ((g & 1U) == 0U) {
                            LoadFbuf16Bursts(curBank * kSBankElems + gInB * kTN);
                        } else {
                            set_fpc(fpcSlot1_);
                        }
                        Wait01<PIPE_M, PIPE_FIX>(slot);
                        AccumulateSingle(g, slot, ctx.mAct, ctx.mFrac, acc0Ptr);

                        if (gInB == 3U) {
                            Set012<PIPE_FIX, PIPE_MTE2>(curBank);
                            const uint32_t nxtIdx = curIdx + kNBanks;
                            if (nxtIdx < kTotalBanks) {
                                LoadBBank(curBank, ntOf(nxtIdx / kBanksPerNt), nxtIdx % kBanksPerNt);
                            }
                        }

                        if ((g < kGroups - 1U) && ((g & 1U) == 0U) && (pend_[0].active || pend_[1].active)) {
                            StepPendingOut();
                        }
                    }

                    wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
                    Wait56<PIPE_MTE2, PIPE_V>(bSlotBias);
                    RunEpilogue(acc0Ptr, ctx.mAct, 0U, biasUbOff);
                    Set56<PIPE_V, PIPE_MTE2>(bSlotBias);
                    if (step + 2U < kNtTotal) {
                        LoadBiasSlot(bSlotBias, ntOf(step + 2U) * kTN);
                    }
                    FlushPendingOutSlot(0U);
                    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(out0L1_.GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ void*>(acc0Ub_.GetPhyAddr()), 0, 1,
                                      static_cast<uint16_t>((ctx.mAct * kTN * sizeof(half)) / 32U), 0, 0);
                    set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0);
                    set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID5);
                    pend_[0] = {true, true, ctx.m0, nt, ctx.mAct, 0U};
                }
            }
        }

        FlushAllPendingOut();
        for (uint32_t s = 0U; s < 2U; ++s) {
            if (chunkMte3Pending_[s]) {
                Wait01<PIPE_MTE3, PIPE_MTE1>(s);
                chunkMte3Pending_[s] = false;
            }
        }

        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID1);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);

        PipeBarrier<PIPE_MTE3>();
        PipeBarrier<PIPE_FIX>();
        AscendCUtils::FreeTemporaryFbBuffer<uint64_t>(fbuf_);
    }

private:
    __aicore__ inline void StepPendingOut()
    {
        uint32_t pick = 2U;
        if (pend_[0].active) {
            pick = 0U;
        } else if (pend_[1].active) {
            pick = 1U;
        } else {
            return;
        }
        PendingL1Out& p = pend_[pick];
        if (p.waitMte3ToMte1) {
            Wait56<PIPE_MTE3, PIPE_MTE1>(pick);
            p.waitMte3ToMte1 = false;
        }
        const uint32_t cSlot = chunkNextSlot_;
        chunkNextSlot_ ^= 1U;
        if (chunkMte3Pending_[cSlot]) {
            Wait01<PIPE_MTE3, PIPE_MTE1>(cSlot);
            chunkMte3Pending_[cSlot] = false;
        }
        const uint32_t cnt = MinU(kOutChunkRows, p.mAct - p.rowOff);
        const LocalTensor<half>& srcL1 = (pick == 0U) ? out0L1_ : out1L1_;
        copy_cbuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(chunkUb_[cSlot].GetPhyAddr()),
                          reinterpret_cast<__cbuf__ void*>(srcL1[p.rowOff * kTN].GetPhyAddr()), 0, 1,
                          static_cast<uint16_t>((cnt * kTN * sizeof(half)) / 32U), 0, 0);
        Set01<PIPE_MTE1, PIPE_MTE3>(cSlot);

        const uint32_t m0Store = p.m0 + p.rowOff;
        const uint32_t ntStore = p.nt;
        p.rowOff += cnt;
        if (p.rowOff >= p.mAct) {
            p.active = false;
            Set56<PIPE_MTE1, PIPE_MTE3>(pick);
            outL1Mte1ToMte3_[pick] = true;
        }

        Wait01<PIPE_MTE1, PIPE_MTE3>(cSlot);
        StoreTileY(chunkUb_[cSlot], m0Store, ntStore, cnt);
        Set01<PIPE_MTE3, PIPE_MTE1>(cSlot);
        chunkMte3Pending_[cSlot] = true;
    }

    __aicore__ inline void FlushPendingOutSlot(uint32_t slot)
    {
        while (pend_[slot].active) {
            StepPendingOut();
        }
        if (outL1Mte1ToMte3_[slot]) {
            Wait56<PIPE_MTE1, PIPE_MTE3>(slot);
            outL1Mte1ToMte3_[slot] = false;
        }
    }

    __aicore__ inline void FlushAllPendingOut()
    {
        while (pend_[0].active || pend_[1].active) {
            StepPendingOut();
        }
        for (uint32_t s = 0U; s < 2U; ++s) {
            if (outL1Mte1ToMte3_[s]) {
                Wait56<PIPE_MTE1, PIPE_MTE3>(s);
                outL1Mte1ToMte3_[s] = false;
            }
        }
    }

    __aicore__ inline void StageSuperTileToL1(uint32_t m0Base, uint32_t totalRows, uint32_t nt0, uint32_t nt1,
                                              bool needPrevDrain, const TileCtx (&ctxs)[2])
    {
        if (needPrevDrain) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            set_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID7);
            wait_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID7);
        }

        const uint32_t totalSteps = CeilDivU(totalRows, kStageBatch);

        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);

        auto loadBatch = [&](uint32_t stepIdx) __aicore__ {
            const uint32_t slot = stepIdx & 1U;
            const uint32_t rOff = stepIdx * kStageBatch;
            const uint32_t rows = MinU(kStageBatch, totalRows - rOff);
            const uint64_t gmOff = static_cast<uint64_t>(m0Base + rOff) * kK;
            Wait01<PIPE_V, PIPE_MTE2>(slot);
            DataCopy(attnUb_[slot], attnGm_[gmOff], rows * kK);
            DataCopy(gateUb_[slot], gateGm_[gmOff], rows * kK);
            Set01<PIPE_MTE2, PIPE_V>(slot);
        };

        loadBatch(0U);
        if (totalSteps > 1U) {
            loadBatch(1U);
        }
        bool primedB = false;

        for (uint32_t s = 0U; s < totalSteps; ++s) {
            const uint32_t slot = s & 1U;
            const uint32_t rOff = s * kStageBatch;
            const uint32_t rows = MinU(kStageBatch, totalRows - rOff);

            if ((s + 2U >= totalSteps) && !primedB) {
                LoadBBank(0U, nt0, 0U);
                LoadBiasSlot(0U, nt0 * kTN);
                LoadBBank(1U, nt0, 1U);
                LoadBBank(2U, nt0, 2U);
                LoadBiasSlot(1U, nt1 * kTN);
                primedB = true;
            }

            Wait01<PIPE_MTE2, PIPE_V>(slot);
            Wait23<PIPE_MTE3, PIPE_V>(slot);
            auto* aPtr = reinterpret_cast<__ubuf__ half*>(attnUb_[slot].GetPhyAddr());
            auto* gPtr = reinterpret_cast<__ubuf__ half*>(gateUb_[slot].GetPhyAddr());
            auto* scPtr = reinterpret_cast<__ubuf__ float*>(x1ScaleUb_[rOff].GetPhyAddr());
            VF_CALL<GateQuantRowsVF>(aPtr, gPtr, scPtr, static_cast<uint16_t>(rows));
            PipeBarrier<PIPE_V>();
            Cast(xRowUb_[slot], gateUb_[slot], RoundMode::CAST_RINT, rows * kK);

            Set01<PIPE_V, PIPE_MTE2>(slot);
            if (s + 2U < totalSteps) {
                loadBatch(s + 2U);
            }

            Set23<PIPE_V, PIPE_MTE3>(slot);
            Wait23<PIPE_V, PIPE_MTE3>(slot);
            for (uint32_t rr = 0U; rr < rows; ++rr) {
                const uint32_t rTotal = rOff + rr;
                const uint32_t sub = (rTotal < ctxs[0].mAct) ? 0U : 1U;
                const uint32_t rInSub = (sub == 0U) ? rTotal : (rTotal - ctxs[0].mAct);
                const uint32_t mFrac = ctxs[sub].mFrac;
                copy_ubuf_to_cbuf(
                    reinterpret_cast<__cbuf__ void*>(aBufL1_[sub * kASubBytes + rInSub * 32U].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ void*>(xRowUb_[slot][rr * kK].GetPhyAddr()), 0,
                    static_cast<uint16_t>(kK1Total), 1U, 0U, static_cast<uint16_t>(mFrac - 1U));
            }
            Set23<PIPE_MTE3, PIPE_V>(slot);

            if (pend_[0].active || pend_[1].active) {
                StepPendingOut();
            }
        }

        if (!primedB) {
            LoadBBank(0U, nt0, 0U);
            LoadBiasSlot(0U, nt0 * kTN);
            LoadBBank(1U, nt0, 1U);
            LoadBBank(2U, nt0, 2U);
            LoadBiasSlot(1U, nt1 * kTN);
        }

        PipeBarrier<PIPE_V>();
        Cast(x1ScaleH_, x1ScaleUb_, RoundMode::CAST_RINT, totalRows);
        PipeBarrier<PIPE_V>();

        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);

        set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID7);
        set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID7);
    }

    __aicore__ inline void LoadBBank(uint32_t bank, uint32_t nt, uint32_t bInNt)
    {
        Wait012<PIPE_MTE1, PIPE_MTE2>(bank);
        Wait012<PIPE_FIX, PIPE_MTE2>(bank);
        const uint32_t j0 = bInNt * kJBank;
        const uint32_t t0 = (nt * kTN) / kBFracN;
        const uint64_t srcBase = (static_cast<uint64_t>(j0) * kN1Total + t0) * kInt32PerBFrac;
        DataCopyExtParams bParams{static_cast<uint16_t>(kJBank), static_cast<uint32_t>(kTCol * kBFracBytes),
                                  static_cast<uint32_t>((kN1Total - kTCol) * kBFracBytes), 0U, 0U};
        DataCopyPad(bBufL1I32_[(bank * kBBankBytes) / sizeof(int32_t)], x2Gm_[srcBase], bParams,
                    DataCopyPadExtParams<int32_t>());

        const DataCopyParams sBurst{static_cast<uint16_t>(kGBank),
                                    static_cast<uint16_t>((kTN * sizeof(uint64_t)) / 32U),
                                    static_cast<uint16_t>(((kN - kTN) * sizeof(uint64_t)) / 32U), 0U};
        DataCopy(sBufL1U64_[bank * kSBankElems], x2ScaleGm_[static_cast<uint64_t>(bInNt * kGBank) * kN + nt * kTN],
                 sBurst);
        Set012<PIPE_MTE2, PIPE_MTE1>(bank);
        Set012<PIPE_MTE2, PIPE_FIX>(bank);
    }

    __aicore__ inline void LoadBiasSlot(uint32_t slot, uint32_t n0)
    {
        Wait56<PIPE_V, PIPE_MTE2>(slot);
        DataCopy(biasUb_[slot * kTN], biasGm_[n0], kTN);
        Set56<PIPE_MTE2, PIPE_V>(slot);
    }

    __aicore__ inline void LoadL1ToL0A(uint32_t l0Slot, uint32_t aL1ByteOff, uint32_t n1t, uint32_t mFrac)
    {
        LocalTensor<int8_t> aL0 = aBufL0_[l0Slot * kAL0SlotBytes];
        const LoadData2DParams ld{0U, static_cast<uint8_t>(n1t), 1U, 0U, static_cast<uint16_t>(kK1PerGroup - 1U), false,
                                  0U};
#pragma unroll 4
        for (uint32_t k1 = 0U; k1 < kK1PerGroup; ++k1) {
            LoadData(aL0[k1 * kAFracBytes], aBufL1_[aL1ByteOff + k1 * mFrac * kAFracK], ld);
        }
    }

    __aicore__ inline void LoadL1ToL0B(uint32_t l0Slot, uint32_t bL1ByteOff)
    {
        LocalTensor<int8_t> bL0 = bBufL0_[l0Slot * kBL0SlotBytes];
        LoadData2DParams params{};
        params.repeatTimes = static_cast<uint8_t>(kJPerGroup * kTCol);
        params.srcStride = 1U;
        params.dstGap = 0U;
        LoadData(bL0, bBufL1_[bL1ByteOff], params);
    }

    __aicore__ inline void EmitMmad(uint32_t aSlot, uint32_t bSlot, uint32_t cSlot, uint32_t mFrac)
    {
        auto* cPtr = reinterpret_cast<__cc__ int32_t*>(cBufL0_[cSlot * kTileElems].GetPhyAddr());
        auto* aPtr = reinterpret_cast<__ca__ int8_t*>(aBufL0_[aSlot * kAL0SlotBytes].GetPhyAddr());
        auto* bPtr = reinterpret_cast<__cb__ void*>(bBufL0_[bSlot * kBL0SlotBytes].GetPhyAddr());
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        mad_s8s4(cPtr, aPtr, bPtr, 0, static_cast<uint16_t>(mFrac), static_cast<uint16_t>(kGroupK),
                 static_cast<uint16_t>(kTN), 0, false, false, true);
        if (mFrac == kAFracM) {
            PipeBarrier<PIPE_M>();
        }
#else
#error "Unsupported NPU architecture for mad_s8s4"
#endif
    }

    __aicore__ inline void LoadFbuf16Bursts(uint32_t sL1Off)
    {
        auto* fSrc = reinterpret_cast<__cbuf__ uint64_t*>(sBufL1U64_[sL1Off].GetPhyAddr());
        PipeBarrier<PIPE_FIX>();
        copy_cbuf_to_fbuf(fbuf_, fSrc, 1U, 16U, 0U, 0U);
        PipeBarrier<PIPE_FIX>();
        set_fpc(fpcSlot0_);
    }

    // Hardware PIPE_FIX FP16 L1-accumulation across all kGroups=32 groups (g=0..30 in alternating L1 banks, g=31 ->
    // UB).
    template <uint32_t slot>
    __aicore__ inline void AccumulateGroup(uint32_t g, uint32_t mAct, uint32_t mFrac, __ubuf__ half* acc)
    {
        auto* c = reinterpret_cast<__cc__ int32_t*>(cBufL0_[slot * kTileElems].GetPhyAddr());
        auto* banks = reinterpret_cast<__cbuf__ half*>(partialL1_[slot * 2U * kTileElems].GetPhyAddr());
        if (g > 0U) {
            auto* prev = banks + ((g & 1U) ^ 1U) * kTileElems;
            set_elt_src_para(((reinterpret_cast<uint64_t>(prev) >> 5U) << 16U) | uint64_t{kTM});
        }
        if (g < kGroups - 1U) {
            copy_matrix_cc_to_cbuf(banks + (g & 1U) * kTileElems, c, 0, kTN, mFrac, kTM * 16U, mFrac, 0, 0,
                                   static_cast<uint64_t>(QuantMode_t::VDEQF16), 0, false, false, 0, 0, false, false,
                                   static_cast<uint8_t>(g != 0U), 0, false, false, false);
        } else {
            Wait01<PIPE_MTE3, PIPE_FIX>(slot);
            copy_matrix_cc_to_ub(acc, c, 0, kTN, mAct, kTN, mFrac, 0, 0, static_cast<uint64_t>(QuantMode_t::VDEQF16), 0,
                                 false, true, 0, 0, false, false, 1U, 0, false, false, false);
            Set01<PIPE_FIX, PIPE_V>(slot);
        }
        Set01<PIPE_FIX, PIPE_M>(slot);
    }

    // Lone trailing sub-tile FIX L1-accumulation (guarded by BAR.F on odd g; even g>0 already BAR.F via FBUF load).
    __aicore__ inline void AccumulateSingle(uint32_t g, uint32_t cSlot, uint32_t mAct, uint32_t mFrac,
                                            __ubuf__ half* acc)
    {
        auto* c = reinterpret_cast<__cc__ int32_t*>(cBufL0_[cSlot * kTileElems].GetPhyAddr());
        auto* banks = reinterpret_cast<__cbuf__ half*>(partialL1_.GetPhyAddr());
        if ((g & 1U) == 1U) {
            PipeBarrier<PIPE_FIX>();
        }
        if (g > 0U) {
            auto* prev = banks + ((g & 1U) ^ 1U) * kTileElems;
            set_elt_src_para(((reinterpret_cast<uint64_t>(prev) >> 5U) << 16U) | uint64_t{kTM});
        }
        if (g < kGroups - 1U) {
            copy_matrix_cc_to_cbuf(banks + (g & 1U) * kTileElems, c, 0, kTN, mFrac, kTM * 16U, mFrac, 0, 0,
                                   static_cast<uint64_t>(QuantMode_t::VDEQF16), 0, false, false, 0, 0, false, false,
                                   static_cast<uint8_t>(g != 0U), 0, false, false, false);
        } else {
            wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0);
            copy_matrix_cc_to_ub(acc, c, 0, kTN, mAct, kTN, mFrac, 0, 0, static_cast<uint64_t>(QuantMode_t::VDEQF16), 0,
                                 false, true, 0, 0, false, false, 1U, 0, false, false, false);
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
        }
        Set01<PIPE_FIX, PIPE_M>(cSlot);
    }

    __aicore__ inline void RunEpilogue(__ubuf__ half* accPtr, uint32_t mAct, uint32_t x1sOff, uint32_t biasOff)
    {
        auto* scalePtr = reinterpret_cast<__ubuf__ half*>(x1ScaleH_[x1sOff].GetPhyAddr());
        auto* biasPtr = reinterpret_cast<__ubuf__ half*>(biasUb_[biasOff].GetPhyAddr());
        VF_CALL<EpilogueInPlaceN128VF>(accPtr, scalePtr, biasPtr, static_cast<uint16_t>(mAct));
    }

    __aicore__ inline void StoreTileY(const LocalTensor<half>& src, uint32_t m0, uint32_t nt, uint32_t mAct)
    {
        constexpr uint16_t kBlockLen = static_cast<uint16_t>((kTN * sizeof(half)) / 32U);         // 8
        constexpr uint16_t kDstStride = static_cast<uint16_t>(((kN - kTN) * sizeof(half)) / 32U); // 120
        const DataCopyParams outParams{static_cast<uint16_t>(mAct), kBlockLen, 0U, kDstStride};
        DataCopy(yGm_[static_cast<uint64_t>(m0) * kN + nt * kTN], src, outParams);
    }

    uint32_t m_ = 0U;
    uint32_t liveRows_ = 0U;

    GlobalTensor<half> attnGm_, gateGm_, biasGm_, yGm_;
    GlobalTensor<int32_t> x2Gm_;
    GlobalTensor<uint64_t> x2ScaleGm_;

    LocalMemAllocator<Hardware::L1> l1_;
    LocalMemAllocator<Hardware::L0A> l0a_;
    LocalMemAllocator<Hardware::L0B> l0b_;
    LocalMemAllocator<Hardware::L0C> l0c_;
    LocalMemAllocator<Hardware::UB> ub_;

    LocalTensor<int8_t> aBufL1_, bBufL1_;
    LocalTensor<int32_t> bBufL1I32_;
    LocalTensor<uint64_t> sBufL1U64_;
    LocalTensor<half> partialL1_;
    LocalTensor<half> out0L1_, out1L1_;
    LocalTensor<int8_t> aBufL0_, bBufL0_;
    LocalTensor<int32_t> cBufL0_;

    LocalTensor<half> acc0Ub_, acc1Ub_;
    LocalTensor<int8_t> phaseAPadUb_;
    LocalTensor<half> attnUb_[2], gateUb_[2];
    LocalTensor<int8_t> xRowUb_[2];
    LocalTensor<half> chunkUb_[2];
    LocalTensor<float> x1ScaleUb_;
    LocalTensor<half> x1ScaleH_, biasUb_;

    __fbuf__ uint64_t* fbuf_ = nullptr;
    uint64_t fpcSlot0_ = 0ULL;
    uint64_t fpcSlot1_ = 0ULL;

    PendingL1Out pend_[2] = {};
    bool outL1Mte1ToMte3_[2] = {false, false};
    bool chunkMte3Pending_[2] = {false, false};
    uint32_t chunkNextSlot_ = 0U;
};

extern "C" __global__ __aicore__ void qsa_out_fused_w4a8_local_lm(GM_ADDR attention, GM_ADDR gate, GM_ADDR weight,
                                                                  GM_ADDR bias, GM_ADDR x2Scale, GM_ADDR lastLiveRow,
                                                                  GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    InitSocState();
    static_cast<void>(workspace);
    REGISTER_TILING_DEFAULT(QsaOutFusedW4a8Tiling);
    GET_TILING_DATA(plan, tiling);

    if (GetBlockIdx() != 0U) {
        return;
    }
    if (attention == nullptr || gate == nullptr || weight == nullptr || bias == nullptr || x2Scale == nullptr ||
        lastLiveRow == nullptr || y == nullptr) {
        return;
    }

    int32_t lastIdx = -1;
    {
        LocalMemAllocator<Hardware::UB> scalarUb;
        auto liveUb = scalarUb.Alloc<TPosition::VECCALC, int32_t>(8U);
        GlobalTensor<int32_t> liveGm;
        liveGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lastLiveRow), 1U);
        DataCopyPad(liveUb, liveGm, DataCopyExtParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U},
                    DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0});
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        lastIdx = liveUb.GetValue(0);
    }

    const uint32_t liveRows = (lastIdx < 0) ?
                                  0U :
                                  ((static_cast<uint32_t>(lastIdx) < plan.m) ? (static_cast<uint32_t>(lastIdx) + 1U) :
                                                                               plan.m);

    QsaOutFusedW4a8Kernel kernel;
    kernel.Init(attention, gate, weight, bias, x2Scale, y, plan.m, liveRows);
    kernel.Process();
}
