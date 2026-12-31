// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software; you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

/*
 * GdnOutFusedW4a8LocalLM V2 (Kirin X90 dav-l300 Overlapped Producer + 4-Bank B+S Ring + Direct UB->GM):
 * Fused GdnRmsNormSiluMulQuant + attention_out W4A8 ([M, 4096] x [4096, 2048], G=128, 0 B workspace!):
 * - Exploits kOutput * sizeof(half) == kK (4096 B/row) so superblock si+1's Producer (4x unrolled Phase 1 +
 *   13-reg Norm+Sigmoid+AbsMax + 4x unrolled INT8 Quant) runs 100% OVERLAPPED inside superblock si's Phase B
 *   GEMM loop, staging quantized INT8 codes into untouched y[nextBase..nextBase+nextCount) with 0 workspace!
 * - Direct accUb[0..1] -> yGm StoreTileY (deferred to g=0 / g=16 of next panel) eliminates out0/1L1 (48 KiB L1),
 *   chunkUb_[0..1] (8 KiB UB), and 12x/panel StepPendingOut MTE1+MTE3 bounces!
 * - Freed 48 KiB L1 upgrades B+S ring from 3 -> 4 banks (144 KiB = 2048 K resident, bank = idx & 3U -> 0% div!),
 *   replaces DataCopyPad with pre-built DataCopyParams, and uses 100% static L1/L0/UB views (0 [X30] spills!).
 * - Strict 0-ULP bit-exact parity with aba2088: identical FP16/FP32 Norm+Sigmoid+Quant, identical hardware
 *   PIPE_FIX FP16 left-associative L1-accumulation across g=0..31, identical EpilogueInPlaceN128VF.
 * - Kirin X90 redlines: L1 = 1012 KiB <= 1024 KiB, UB = 115.0 KiB <= 118 KiB, L0A = 24 KiB, L0B = 16 KiB,
 *   L0C = 96 KiB, zero dynamic allocators, zero full-core stalls, 0 reg-form WAIT_FLAG, BAR.F bracketing
 *   MOV_L1_TO_FB, and mFrac==16 BAR.M drain guard.
 */

#include "kernel_operator.h"
#include "gdn_out_fused_w4a8_tiling.h"

#if defined(__has_include) && __has_include("micro_api/kernel_micro_intf.h")
#include "micro_api/kernel_micro_intf.h"
#else
namespace AscendC {
namespace MicroAPI = AscendC::Reg;
}
#endif

namespace {
using namespace AscendC;
namespace V = AscendC::MicroAPI;

constexpr uint32_t kHeads = 32U;
constexpr uint32_t kHeadDim = 128U;
constexpr uint32_t kK = 4096U;
constexpr uint32_t kN = 2048U;
constexpr uint32_t kGroupK = 128U;
constexpr uint32_t kGt = kK / kGroupK; // 32
constexpr uint32_t kTileN = 128U;
constexpr uint32_t kNtTotal = kN / kTileN; // 16

constexpr uint32_t kAFracM = 16U;
constexpr uint32_t kAFracK = 32U;
constexpr uint32_t kBFracN = 16U;
constexpr uint32_t kBFracK = 64U;
constexpr uint32_t kAFracBytes = kAFracM * kAFracK; // 512 B
constexpr uint32_t kBFracBytes = 512U;
constexpr uint32_t kK1PerGroup = kGroupK / kAFracK; // 4
constexpr uint32_t kJPerGroup = kGroupK / kBFracK;  // 2
constexpr uint32_t kTCol = kTileN / kBFracN;        // 8
constexpr uint32_t kN1Total = kN / kBFracN;         // 128

// MSuper = 192 (2x96), kNBanks = 4 (power-of-2 ring -> 0 modulo divisions!).
constexpr uint32_t kTM = 96U;
constexpr uint32_t kMSuper = 2U * kTM;                         // 192
constexpr uint32_t kMinFirstRows = 64U;                        // Balanced startup tail >= 64
constexpr uint32_t kTileElems = kTM * kTileN;                  // 12,288 halfs = 24 KiB
constexpr uint32_t kASubBytes = kTM * kK;                      // 393,216 B (384 KiB)
constexpr uint32_t kAL1TotalBytes = 2U * kASubBytes;           // 786,432 B (768 KiB)
constexpr uint32_t kAL0SlotBytes = kTM * kGroupK;              // 12,288 B (12 KiB)
constexpr uint32_t kBL0SlotBytes = (kGroupK * kTileN) / 2U;    // 8,192 B (8 KiB)
constexpr uint32_t kGBank = 4U;                                // 4 groups = 512 K per bank
constexpr uint32_t kJBank = kGBank * kJPerGroup;               // 8
constexpr uint32_t kNBanks = 4U;                               // 4 banks = 2048 K resident in L1!
constexpr uint32_t kBanksPerNt = kGt / kGBank;                 // 8 (exact multiple of kNBanks=4!)
constexpr uint32_t kBBankBytes = kJBank * kTCol * kBFracBytes; // 32,768 B (32 KiB)
constexpr uint32_t kSBankElems = kGBank * kTileN;              // 512 uint64 (4 KiB)
constexpr uint32_t kPartialElems = 4U * kTileElems;            // 49,152 halfs (96 KiB)
constexpr uint32_t kScaleHStride = 256U;                       // 512 B (256B aligned per ping-pong slot!)

// 7 Producer steps per panel (g = 2, 6, 10, 14, 18, 22, 26) -> 98 pairs in nt=0..13 (finishes all 96 pairs
// of a 192-row superblock by nt=13 with 0 producer traffic on nt=14..15, avoiding epilogue g=0, 16 & g=31!).
constexpr uint32_t kProdGMask = (1U << 2U) | (1U << 6U) | (1U << 10U) | (1U << 14U) | (1U << 18U) | (1U << 22U) |
                                (1U << 26U);

// Static L1 byte layout: 768 + 128 + 16 + 96 + 4 = 1,012 KiB <= 1,024 KiB (all 512B aligned!).
constexpr uint32_t kOffAL1 = 0U;
constexpr uint32_t kOffBL1 = kOffAL1 + kAL1TotalBytes;
constexpr uint32_t kOffSL1 = kOffBL1 + kNBanks * kBBankBytes;
constexpr uint32_t kOffPartialL1 = kOffSL1 + kNBanks * kSBankElems * static_cast<uint32_t>(sizeof(uint64_t));
constexpr uint32_t kOffBiasL1 = kOffPartialL1 + kPartialElems * static_cast<uint32_t>(sizeof(half));
constexpr uint32_t kL1TotalBytes = kOffBiasL1 + kN * static_cast<uint32_t>(sizeof(half));

static_assert(kN * sizeof(half) == kK, "INT8 codes and FP16 output rows must have identical 4096B stride");
static_assert((kBanksPerNt % kNBanks) == 0U, "kBanksPerNt must be a multiple of kNBanks");
static_assert((kOffBL1 % 512U) == 0U && (kOffSL1 % 512U) == 0U && (kOffPartialL1 % 512U) == 0U &&
                  (kOffBiasL1 % 512U) == 0U,
              "GdnOutFusedW4a8 L1 512B alignment error");
static_assert(kL1TotalBytes <= 1024U * 1024U, "GdnOutFusedW4a8 L1 overflow");
static_assert(2U * kAL0SlotBytes <= 64U * 1024U, "GdnOutFusedW4a8 L0A overflow");
static_assert(2U * kBL0SlotBytes <= 64U * 1024U, "GdnOutFusedW4a8 L0B overflow");
static_assert(2U * kTileElems * sizeof(int32_t) <= 128U * 1024U, "GdnOutFusedW4a8 L0C overflow");

// Static UB byte layout: 48 (acc[0..1]) + 32 (prod value[0..1]) + 32 (prod gate/codes[0..1])
//                      + 0.75 (x1ScaleF) + 1.0 (x1ScaleH[0..1]) + 0.5 (biasUb[0..1]) + 0.25 (gain)
//                      + 0.5 (scratch) = 115.0 KiB <= 118.0 KiB (all 256B aligned, ZERO aliasing!).
constexpr uint32_t kOffAcc0Ub = 0U;                                                 //   0.00 KiB
constexpr uint32_t kOffAcc1Ub = kOffAcc0Ub + kTileElems * sizeof(half);             //  24.00 KiB
constexpr uint32_t kOffProdVal0Ub = kOffAcc1Ub + kTileElems * sizeof(half);         //  48.00 KiB
constexpr uint32_t kOffProdVal1Ub = kOffProdVal0Ub + (2U * kK) * sizeof(half);      //  64.00 KiB
constexpr uint32_t kOffProdGate0Ub = kOffProdVal1Ub + (2U * kK) * sizeof(half);     //  80.00 KiB
constexpr uint32_t kOffProdGate1Ub = kOffProdGate0Ub + (2U * kK) * sizeof(half);    //  96.00 KiB
constexpr uint32_t kOffScaleFUb = kOffProdGate1Ub + (2U * kK) * sizeof(half);       // 112.00 KiB
constexpr uint32_t kOffScaleHUb = kOffScaleFUb + kMSuper * sizeof(float);           // 112.75 KiB
constexpr uint32_t kOffBiasUb = kOffScaleHUb + 2U * kScaleHStride * sizeof(half);   // 113.75 KiB
constexpr uint32_t kOffGainUb = kOffBiasUb + 2U * kTileN * sizeof(half);            // 114.25 KiB
constexpr uint32_t kOffScratchUb = kOffGainUb + kHeadDim * sizeof(half);            // 114.50 KiB
constexpr uint32_t kOffTk1ScHUb = kOffScratchUb + 128U * sizeof(float);             // 115.00 KiB (512 half = 1.00 KiB)
constexpr uint32_t kOffTk1ScU64Ub = kOffTk1ScHUb + kGBank * kTileN * sizeof(half);  // 116.00 KiB (256 u64 = 2.00 KiB)
constexpr uint32_t kUbTotalBytes = kOffTk1ScU64Ub + 2U * kTileN * sizeof(uint64_t); // 118.00 KiB <= 118.00 KiB

static_assert((kOffAcc1Ub % 256U) == 0U && (kOffProdVal0Ub % 256U) == 0U && (kOffProdVal1Ub % 256U) == 0U &&
                  (kOffProdGate0Ub % 256U) == 0U && (kOffProdGate1Ub % 256U) == 0U && (kOffScaleFUb % 256U) == 0U &&
                  (kOffScaleHUb % 256U) == 0U && (kOffBiasUb % 256U) == 0U && (kOffGainUb % 256U) == 0U &&
                  (kOffScratchUb % 256U) == 0U && (kOffTk1ScHUb % 256U) == 0U && (kOffTk1ScU64Ub % 256U) == 0U,
              "GdnOutFusedW4a8 UB 256B alignment error");
static_assert(kUbTotalBytes <= 118U * 1024U, "GdnOutFusedW4a8 UB overflow");

constexpr V::CastTrait kEven{V::RegLayout::ZERO, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr V::CastTrait kOdd{V::RegLayout::ONE, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr V::CastTrait kRound{V::RegLayout::ZERO, V::SatMode::SAT, V::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// Compile-time immediate EVENT_ID helpers -> guarantees 0 register-form WAIT_FLAG in ASM!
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
__aicore__ inline void Wait45(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID4);
    } else {
        wait_flag(Src, Dst, EVENT_ID5);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set45(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID4);
    } else {
        set_flag(Src, Dst, EVENT_ID5);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitBank47(uint32_t b)
{
    if (b == 0U) {
        wait_flag(Src, Dst, EVENT_ID4);
    } else if (b == 1U) {
        wait_flag(Src, Dst, EVENT_ID5);
    } else if (b == 2U) {
        wait_flag(Src, Dst, EVENT_ID6);
    } else {
        wait_flag(Src, Dst, EVENT_ID7);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetBank47(uint32_t b)
{
    if (b == 0U) {
        set_flag(Src, Dst, EVENT_ID4);
    } else if (b == 1U) {
        set_flag(Src, Dst, EVENT_ID5);
    } else if (b == 2U) {
        set_flag(Src, Dst, EVENT_ID6);
    } else {
        set_flag(Src, Dst, EVENT_ID7);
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
__aicore__ inline void WaitBank(uint32_t bank)
{
    if (bank == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else if (bank == 1U) {
        wait_flag(Src, Dst, EVENT_ID1);
    } else if (bank == 2U) {
        wait_flag(Src, Dst, EVENT_ID2);
    } else {
        wait_flag(Src, Dst, EVENT_ID3);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetBank(uint32_t bank)
{
    if (bank == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else if (bank == 1U) {
        set_flag(Src, Dst, EVENT_ID1);
    } else if (bank == 2U) {
        set_flag(Src, Dst, EVENT_ID2);
    } else {
        set_flag(Src, Dst, EVENT_ID3);
    }
}

__aicore__ inline uint32_t CeilDivU(uint32_t a, uint32_t b) { return (a + b - 1U) / b; }
__aicore__ inline uint32_t MinU(uint32_t a, uint32_t b) { return (a < b) ? a : b; }

// =========================================================================
// Producer Vector Kernel: 0-ULP Bit-Exact 4x Phase1 + 13-Reg NormGate + 4x Quant
// =========================================================================
__simd_callee__ inline void ProcessRowNormGateFast(__ubuf__ half* xRow, __ubuf__ half* gRow, __ubuf__ half* invRow,
                                                   __ubuf__ float* stepOut, V::RegTensor<half>& scalesH,
                                                   V::RegTensor<half>& negClamp, V::RegTensor<half>& oneH,
                                                   V::RegTensor<half>& invVecOut, V::MaskReg hm, V::MaskReg fm,
                                                   V::MaskReg first)
{
    V::RegTensor<half> maxH0;
    V::RegTensor<half> maxH1;
    V::Duplicate(maxH0, static_cast<half>(0.0f), hm);
    V::Duplicate(maxH1, static_cast<half>(0.0f), hm);

    for (uint16_t h = 0U; h < static_cast<uint16_t>(kHeads); h += 2U) {
        V::RegTensor<half> f0;
        V::RegTensor<half> f1;
        V::RegTensor<half> v0;
        V::RegTensor<half> v1;
        V::RegTensor<half> z0;
        V::RegTensor<half> z1;
        V::RegTensor<half> d0;
        V::RegTensor<half> d1;

        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(f0, invRow + h);
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(f1, invRow + h + 1U);

        const uint32_t off = static_cast<uint32_t>(h) * kHeadDim;
        V::DataCopy(z0, gRow + off);
        V::DataCopy(z1, gRow + off + 128U);
        V::DataCopy(v0, xRow + off);
        V::DataCopy(v1, xRow + off + 128U);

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
        vrec(z0, d0, hm, __cce_simd::MODE_ZEROING);
        vrec(z1, d1, hm, __cce_simd::MODE_ZEROING);

        V::Mul(v0, v0, z0, hm);
        V::Mul(v1, v1, z1, hm);

        V::DataCopy(xRow + off, v0, hm);
        V::DataCopy(xRow + off + 128U, v1, hm);

        V::Abs(v0, v0, hm);
        V::Abs(v1, v1, hm);
        V::Max(maxH0, maxH0, v0, hm);
        V::Max(maxH1, maxH1, v1, hm);
    }

    V::Max(maxH0, maxH0, maxH1, hm);

    V::RegTensor<float> even;
    V::RegTensor<float> odd;
    V::RegTensor<float> rowScale;
    V::RegTensor<float> epsTiny;
    V::RegTensor<float> oneF;
    V::RegTensor<float> invQ;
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

    V::RegTensor<half> invTmp;
    V::Cast<half, float, kRound>(invTmp, invQ, first);
    V::Duplicate<half, V::HighLowPart::LOWEST>(invVecOut, invTmp, hm);
}

__simd_callee__ inline void QuantizeRowDirectFast(__ubuf__ half* xRow, __ubuf__ int8_t* cRow,
                                                  V::RegTensor<half>& invVec, V::MaskReg hm)
{
    for (uint16_t col = 0U; col < static_cast<uint16_t>(kK); col += 512U) {
        V::RegTensor<half> q0;
        V::RegTensor<half> q1;
        V::RegTensor<half> q2;
        V::RegTensor<half> q3;
        V::RegTensor<int8_t> c0;
        V::RegTensor<int8_t> c1;
        V::RegTensor<int8_t> c2;
        V::RegTensor<int8_t> c3;
        V::DataCopy(q0, xRow + col);
        V::DataCopy(q1, xRow + col + 128U);
        V::DataCopy(q2, xRow + col + 256U);
        V::DataCopy(q3, xRow + col + 384U);
        V::Mul(q0, q0, invVec, hm);
        V::Mul(q1, q1, invVec, hm);
        V::Mul(q2, q2, invVec, hm);
        V::Mul(q3, q3, invVec, hm);
        V::Cast<int8_t, half, kRound>(c0, q0, hm);
        V::Cast<int8_t, half, kRound>(c1, q1, hm);
        V::Cast<int8_t, half, kRound>(c2, q2, hm);
        V::Cast<int8_t, half, kRound>(c3, q3, hm);
        V::DataCopy<int8_t, V::StoreDist::DIST_PACK_B16>(cRow + col, c0, hm);
        V::DataCopy<int8_t, V::StoreDist::DIST_PACK_B16>(cRow + col + 128U, c1, hm);
        V::DataCopy<int8_t, V::StoreDist::DIST_PACK_B16>(cRow + col + 256U, c2, hm);
        V::DataCopy<int8_t, V::StoreDist::DIST_PACK_B16>(cRow + col + 384U, c3, hm);
    }
}

template <uint32_t BatchRows>
__simd_vf__ inline void ProcessGdnBatchFastVF(__ubuf__ half* x, __ubuf__ half* gate, __ubuf__ half* gain,
                                              __ubuf__ int8_t* codes, __ubuf__ float* steps, __ubuf__ float* scratch,
                                              float epsilon)
{
    static_assert(BatchRows == 1U || BatchRows == 2U);
    constexpr uint16_t kTotalHeads = static_cast<uint16_t>(BatchRows * kHeads);

    __ubuf__ float* meansBuf = scratch;
    __ubuf__ half* invHalfBuf = reinterpret_cast<__ubuf__ half*>(scratch + 64U);

    auto hm = V::CreateMask<half>();
    auto fm = V::CreateMask<float>();
    auto first = V::CreateMask<float, V::MaskPattern::VL1>();

    for (uint16_t h = 0U; h < kTotalHeads; h += 4U) {
        const uint32_t off = static_cast<uint32_t>(h) * kHeadDim;
        V::RegTensor<half> xh0;
        V::RegTensor<half> xh1;
        V::RegTensor<half> xh2;
        V::RegTensor<half> xh3;
        V::DataCopy(xh0, x + off);
        V::DataCopy(xh1, x + off + 128U);
        V::DataCopy(xh2, x + off + 256U);
        V::DataCopy(xh3, x + off + 384U);

        V::RegTensor<float> e0;
        V::RegTensor<float> o0;
        V::RegTensor<float> e1;
        V::RegTensor<float> o1;
        V::RegTensor<float> e2;
        V::RegTensor<float> o2;
        V::RegTensor<float> e3;
        V::RegTensor<float> o3;
        V::Cast<float, half, kEven>(e0, xh0, hm);
        V::Cast<float, half, kOdd>(o0, xh0, hm);
        V::Cast<float, half, kEven>(e1, xh1, hm);
        V::Cast<float, half, kOdd>(o1, xh1, hm);
        V::Cast<float, half, kEven>(e2, xh2, hm);
        V::Cast<float, half, kOdd>(o2, xh2, hm);
        V::Cast<float, half, kEven>(e3, xh3, hm);
        V::Cast<float, half, kOdd>(o3, xh3, hm);

        V::Mul(e0, e0, e0, fm);
        V::Mul(e1, e1, e1, fm);
        V::Mul(e2, e2, e2, fm);
        V::Mul(e3, e3, e3, fm);
        V::Mula(e0, o0, o0, fm);
        V::Mula(e1, o1, o1, fm);
        V::Mula(e2, o2, o2, fm);
        V::Mula(e3, o3, o3, fm);

        V::ReduceSum(o0, e0, fm);
        V::ReduceSum(o1, e1, fm);
        V::ReduceSum(o2, e2, fm);
        V::ReduceSum(o3, e3, fm);

        V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(meansBuf + h, o0, first);
        V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(meansBuf + h + 1U, o1, first);
        V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(meansBuf + h + 2U, o2, first);
        V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(meansBuf + h + 3U, o3, first);
    }

    V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();

    {
        auto mHeads = (BatchRows == 2U) ? fm : V::CreateMask<float, V::MaskPattern::VL32>();
        V::RegTensor<float> m;
        V::RegTensor<float> root;
        V::RegTensor<float> ones;
        V::RegTensor<float> inv;
        V::RegTensor<half> invH;
        V::DataCopy(m, meansBuf);
        V::Muls(m, m, 1.0f / static_cast<float>(kHeadDim), mHeads);
        V::Adds(m, m, epsilon, mHeads);
        V::Sqrt(root, m, mHeads);
        V::Duplicate(ones, 1.0f, mHeads);
        V::Div(inv, ones, root, mHeads);
        V::Cast<half, float, kRound>(invH, inv, mHeads);
        V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(invHalfBuf, invH, mHeads);
    }

    V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();

    V::RegTensor<half> scalesH;
    V::RegTensor<half> negClamp;
    V::RegTensor<half> oneH;
    V::DataCopy(scalesH, gain);
    V::Duplicate(negClamp, static_cast<half>(-10.5f), hm);
    V::Duplicate(oneH, static_cast<half>(1.0f), hm);

    V::RegTensor<half> invVec0;
    ProcessRowNormGateFast(x, gate, invHalfBuf, steps, scalesH, negClamp, oneH, invVec0, hm, fm, first);
    if constexpr (BatchRows == 2U) {
        V::RegTensor<half> invVec1;
        ProcessRowNormGateFast(x + kK, gate + kK, invHalfBuf + kHeads, steps + 1U, scalesH, negClamp, oneH, invVec1, hm,
                               fm, first);
        V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
        QuantizeRowDirectFast(x, codes, invVec0, hm);
        QuantizeRowDirectFast(x + kK, codes + kK, invVec1, hm);
    } else {
        V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
        QuantizeRowDirectFast(x, codes, invVec0, hm);
    }
    V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
}

// =========================================================================
// Phase B Vector Kernel: 4x Unrolled In-Place Epilogue (N=128)
// =========================================================================
__simd_vf__ inline void EpilogueInPlaceN128VF(__ubuf__ half* acc, __ubuf__ half* scaleH, __ubuf__ half* bias,
                                              uint16_t mRows)
{
    auto maskH = V::CreateMask<half>();
    V::RegTensor<half> bVec;
    V::DataCopy(bVec, bias);
    uint16_t r = 0U;
    for (; r + 4U <= mRows; r += 4U) {
        const uint32_t base = static_cast<uint32_t>(r) * kTileN;
        V::RegTensor<half> s0;
        V::RegTensor<half> s1;
        V::RegTensor<half> s2;
        V::RegTensor<half> s3;
        V::RegTensor<half> a0;
        V::RegTensor<half> a1;
        V::RegTensor<half> a2;
        V::RegTensor<half> a3;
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
        V::Add<half>(a0, a0, bVec, maskH);
        V::Add<half>(a1, a1, bVec, maskH);
        V::Add<half>(a2, a2, bVec, maskH);
        V::Add<half>(a3, a3, bVec, maskH);
        V::DataCopy(acc + base, a0, maskH);
        V::DataCopy(acc + base + 128U, a1, maskH);
        V::DataCopy(acc + base + 256U, a2, maskH);
        V::DataCopy(acc + base + 384U, a3, maskH);
    }
    for (; r < mRows; ++r) {
        const uint32_t base = static_cast<uint32_t>(r) * kTileN;
        V::RegTensor<half> s0;
        V::RegTensor<half> a0;
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(s0, scaleH + r);
        V::DataCopy(a0, acc + base);
        V::Mul<half>(a0, a0, s0, maskH);
        V::Add<half>(a0, a0, bVec, maskH);
        V::DataCopy(acc + base, a0, maskH);
    }
    V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
}

__simd_vf__ inline void Tk1HalfToU64VF(__ubuf__ float* dstF32, __ubuf__ half* srcH, uint16_t count)
{
    auto allF = V::CreateMask<float>();
    V::RegTensor<float> zero;
    V::Duplicate(zero, 0.0f, allF);
    for (uint16_t i = 0U; i < count; i += 64U) {
        V::RegTensor<half> hReg;
        V::RegTensor<float> fReg, d0, d1;
        V::DataCopy<half, V::LoadDist::DIST_UNPACK_B16>(hReg, srcH + i);
        V::Cast<float, half, kEven>(fReg, hReg, allF);
        V::Interleave(d0, d1, fReg, zero);
        V::DataCopy(dstF32 + 2U * i, d0, allF);
        V::DataCopy(dstF32 + 2U * i + 64U, d1, allF);
    }
    V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
}

struct SubTileCtx {
    uint32_t m0;
    uint32_t mAct;
    uint32_t n1t;
    uint32_t mFrac;
};

struct PendingPanel {
    bool active = false;
    uint32_t nt = 0U;
    uint32_t auxSlot = 0U;
    uint32_t scalePing = 0U;
    uint32_t subCount = 0U;
    uint32_t nextSub = 0U;
    uint32_t m0[2] = {0U, 0U};
    uint32_t mAct[2] = {0U, 0U};
    uint32_t scOff[2] = {0U, 0U};
};

template <bool IsTk1>
__aicore__ inline void RunGdnOutFusedW4a8(GM_ADDR recAddr, GM_ADDR zAddr, GM_ADDR gainAddr, GM_ADDR packedX2Addr,
                                          GM_ADDR biasAddr, GM_ADDR x2ScaleAddr, GM_ADDR lastLiveRowAddr, GM_ADDR yAddr,
                                          const GdnOutFusedW4a8Tiling& plan)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
    const uint32_t mTotal = plan.m;
    const float eps = plan.epsilon;

    // Static on-chip tensor views (zero dynamic allocator overhead, zero [X30] LocalTensor spills!).
    LocalTensor<int8_t> aBufL1(TPosition::A1, kOffAL1, kAL1TotalBytes);
    LocalTensor<int8_t> bBufL1(TPosition::B1, kOffBL1, kNBanks * kBBankBytes);
    LocalTensor<uint64_t> sBufL1U64(TPosition::B1, kOffSL1, kNBanks * kSBankElems);
    LocalTensor<half> partialL1(TPosition::B1, kOffPartialL1, kPartialElems);
    LocalTensor<half> biasL1(TPosition::B1, kOffBiasL1, kN);

    LocalTensor<int8_t> aBufL0(TPosition::A2, 0U, 2U * kAL0SlotBytes);
    LocalTensor<int8_t> bBufL0(TPosition::B2, 0U, 2U * kBL0SlotBytes);
    LocalTensor<int32_t> cBufL0(TPosition::CO1, 0U, 2U * kTileElems);

    LocalTensor<half> accUb0(TPosition::VECCALC, kOffAcc0Ub, kTileElems);
    LocalTensor<half> accUb1(TPosition::VECCALC, kOffAcc1Ub, kTileElems);
    LocalTensor<half> prodValUb0(TPosition::VECCALC, kOffProdVal0Ub, 2U * kK);
    LocalTensor<half> prodValUb1(TPosition::VECCALC, kOffProdVal1Ub, 2U * kK);
    LocalTensor<half> prodGateUb0(TPosition::VECCALC, kOffProdGate0Ub, 2U * kK);
    LocalTensor<half> prodGateUb1(TPosition::VECCALC, kOffProdGate1Ub, 2U * kK);
    LocalTensor<int8_t> prodCodesUb0(TPosition::VECCALC, kOffProdGate0Ub, 2U * kK);
    LocalTensor<int8_t> prodCodesUb1(TPosition::VECCALC, kOffProdGate1Ub, 2U * kK);
    LocalTensor<float> x1ScaleF(TPosition::VECCALC, kOffScaleFUb, kMSuper);
    LocalTensor<half> x1ScaleH(TPosition::VECCALC, kOffScaleHUb, 2U * kScaleHStride);
    LocalTensor<half> biasUb(TPosition::VECCALC, kOffBiasUb, 2U * kTileN);
    LocalTensor<half> gainUb(TPosition::VECCALC, kOffGainUb, kHeadDim);
    LocalTensor<float> scratchUb(TPosition::VECCALC, kOffScratchUb, 128U);
    LocalTensor<int32_t> liveUb(TPosition::VECCALC, kOffScratchUb, 8U);
    LocalTensor<half> tk1ScHUb(TPosition::VECCALC, kOffTk1ScHUb, kGBank * kTileN);
    LocalTensor<uint64_t> tk1ScU64Ub(TPosition::VECCALC, kOffTk1ScU64Ub, 2U * kTileN);
    auto* tk1ScHPtr = reinterpret_cast<__ubuf__ half*>(tk1ScHUb.GetPhyAddr());
    auto* tk1ScU64FPtr = reinterpret_cast<__ubuf__ float*>(tk1ScU64Ub.GetPhyAddr());
    bool tk1ScBusy = false;
    bool tk1ScMte3Busy = false;

    // Read last_live_row without dynamic UB allocation.
    GlobalTensor<int32_t> lastLiveGm;
    lastLiveGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lastLiveRowAddr), 1U);
    DataCopyPad(liveUb, lastLiveGm, DataCopyExtParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U},
                DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0});
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    const int32_t lastRow = liveUb.GetValue(0);
    if ((lastRow < 0) || (static_cast<uint32_t>(lastRow) >= mTotal)) {
        return;
    }
    const uint32_t liveRows = MinU(static_cast<uint32_t>(lastRow) + 1U, mTotal);

    GlobalTensor<half> recGm;
    GlobalTensor<half> zGm;
    GlobalTensor<half> gainGm;
    GlobalTensor<int8_t> x2Gm;
    GlobalTensor<half> x2HalfGm;
    GlobalTensor<half> biasGm;
    GlobalTensor<uint64_t> x2ScaleGm;
    GlobalTensor<half> yGm;
    GlobalTensor<int8_t> codesGm;

    recGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(recAddr), static_cast<uint64_t>(mTotal) * kK);
    zGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(zAddr), static_cast<uint64_t>(mTotal) * kK);
    gainGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gainAddr), kHeadDim);
    if constexpr (IsTk1) {
        x2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(packedX2Addr), static_cast<uint64_t>(kGt) * kN * 66ULL);
        x2HalfGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(packedX2Addr), static_cast<uint64_t>(kGt) * kN * 33ULL);
    } else {
        x2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(packedX2Addr),
                             static_cast<uint64_t>(kK / kBFracK) * kN1Total * kBFracBytes);
    }
    biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(biasAddr), kN);
    x2ScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(x2ScaleAddr), static_cast<uint64_t>(kGt) * kN);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(yAddr), static_cast<uint64_t>(mTotal) * kN);
    codesGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(yAddr), static_cast<uint64_t>(mTotal) * kK);

    // Cache raw on-chip addresses in scalar registers (0 stack reloads in hot g-loop!).
    auto* aL0Base = reinterpret_cast<__ca__ int8_t*>(aBufL0.GetPhyAddr());
    auto* bL0Base = reinterpret_cast<__cb__ int8_t*>(bBufL0.GetPhyAddr());
    auto* cL0Base = reinterpret_cast<__cc__ int32_t*>(cBufL0.GetPhyAddr());
    auto* partialL1Base = reinterpret_cast<__cbuf__ half*>(partialL1.GetPhyAddr());
    auto* sL1Base = reinterpret_cast<__cbuf__ uint64_t*>(sBufL1U64.GetPhyAddr());
    auto* acc0Ptr = reinterpret_cast<__ubuf__ half*>(accUb0.GetPhyAddr());
    auto* acc1Ptr = reinterpret_cast<__ubuf__ half*>(accUb1.GetPhyAddr());
    auto* prodVal0Ptr = reinterpret_cast<__ubuf__ half*>(prodValUb0.GetPhyAddr());
    auto* prodVal1Ptr = reinterpret_cast<__ubuf__ half*>(prodValUb1.GetPhyAddr());
    auto* prodGate0Ptr = reinterpret_cast<__ubuf__ half*>(prodGateUb0.GetPhyAddr());
    auto* prodGate1Ptr = reinterpret_cast<__ubuf__ half*>(prodGateUb1.GetPhyAddr());
    auto* prodCodes0Ptr = reinterpret_cast<__ubuf__ int8_t*>(prodCodesUb0.GetPhyAddr());
    auto* prodCodes1Ptr = reinterpret_cast<__ubuf__ int8_t*>(prodCodesUb1.GetPhyAddr());
    auto* scaleFPtr = reinterpret_cast<__ubuf__ float*>(x1ScaleF.GetPhyAddr());
    auto* scaleHPtr = reinterpret_cast<__ubuf__ half*>(x1ScaleH.GetPhyAddr());
    auto* biasUbPtr = reinterpret_cast<__ubuf__ half*>(biasUb.GetPhyAddr());
    auto* gainPtr = reinterpret_cast<__ubuf__ half*>(gainUb.GetPhyAddr());
    auto* scratchPtr = reinterpret_cast<__ubuf__ float*>(scratchUb.GetPhyAddr());

    set_loop3_para(1ULL);
    __fbuf__ uint64_t* fbuf = AscendCUtils::GetTemporaryFbBufferAddr<uint64_t>(0, 2U * kTileN);
    const uint64_t fpcSlot0 = (reinterpret_cast<uint64_t>(fbuf) >> 7U) << 8U;
    const uint64_t fpcSlot1 = (reinterpret_cast<uint64_t>(fbuf + kTileN) >> 7U) << 8U;
    set_fpc(fpcSlot0);
    PipeBarrier<PIPE_FIX>();

    // Load gain (256 B) into UB and ALL 2048 biases (4 KiB) into L1 ONCE at startup!
    DataCopy(gainUb, gainGm, kHeadDim);
    DataCopy(biasL1, biasGm, kN);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);

    // Pre-built constant DataCopyParams & LoadData2DParams (0 DataCopyPad in hot loop!).
    const DataCopyParams kBCopy{
        static_cast<uint16_t>(kJBank),
        static_cast<uint16_t>((kTCol * kBFracBytes) / 32U),
        static_cast<uint16_t>(((kN1Total - kTCol) * kBFracBytes) / 32U),
        0U,
    };
    const DataCopyParams kSCopy{
        static_cast<uint16_t>(kGBank),
        static_cast<uint16_t>((kTileN * sizeof(uint64_t)) / 32U),
        static_cast<uint16_t>(((kN - kTileN) * sizeof(uint64_t)) / 32U),
        0U,
    };
    const LoadData2DParams kLoadA96Params{
        0U, static_cast<uint8_t>(kTM / kAFracM), 1U, 0U, static_cast<uint16_t>(kK1PerGroup - 1U), false, 0U,
    };
    const LoadData2DParams kLoadB2DParams{
        0U, static_cast<uint8_t>(kJPerGroup * kTCol), 1U, 0U, 0U, false, 0U,
    };

    // Initialize balanced pipeline flags.
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID2);
    set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID3);
    set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID1);

    // Decoupled 1-step-ahead Producer state (writes INT8 codes into untouched y[nextBase..nextBase+nextCount)).
    uint32_t prodBase = 0U;
    uint32_t prodTarget = 0U;
    uint32_t prodPrefetched = 0U;
    uint32_t prodComputed = 0U;
    uint32_t prodPrefPing = 0U;
    uint32_t prodCompPing = 0U;
    bool prodBusy[2] = {false, false};

    auto prodPrefetchNext = [&]() __aicore__ {
        const uint32_t rowInTile = prodPrefetched;
        const uint32_t slot = prodPrefPing;
        prodPrefPing ^= 1U;
        const uint32_t n = (rowInTile + 1U < prodTarget) ? 2U : 1U;
        prodPrefetched += n;
        if (prodBusy[slot]) {
            Wait45<PIPE_MTE3, PIPE_MTE2>(slot);
            prodBusy[slot] = false;
        }
        const uint64_t offset = static_cast<uint64_t>(prodBase + rowInTile) * kK;
        if (slot == 0U) {
            DataCopy(prodValUb0, recGm[offset], n * kK);
            DataCopy(prodGateUb0, zGm[offset], n * kK);
        } else {
            DataCopy(prodValUb1, recGm[offset], n * kK);
            DataCopy(prodGateUb1, zGm[offset], n * kK);
        }
        Set45<PIPE_MTE2, PIPE_V>(slot);
    };

    auto prodComputeEmitNext = [&]() __aicore__ {
        const uint32_t rowInTile = prodComputed;
        const uint32_t slot = prodCompPing;
        prodCompPing ^= 1U;
        const uint32_t n = (rowInTile + 1U < prodTarget) ? 2U : 1U;
        prodComputed += n;
        Wait45<PIPE_MTE2, PIPE_V>(slot);
        auto* xPtr = (slot == 0U) ? prodVal0Ptr : prodVal1Ptr;
        auto* zPtr = (slot == 0U) ? prodGate0Ptr : prodGate1Ptr;
        auto* cPtr = (slot == 0U) ? prodCodes0Ptr : prodCodes1Ptr;
        auto* sPtr = scaleFPtr + rowInTile;
        if (n == 2U) {
            VF_CALL<ProcessGdnBatchFastVF<2U>>(xPtr, zPtr, gainPtr, cPtr, sPtr, scratchPtr, eps);
        } else {
            VF_CALL<ProcessGdnBatchFastVF<1U>>(xPtr, zPtr, gainPtr, cPtr, sPtr, scratchPtr, eps);
        }
        Set45<PIPE_V, PIPE_MTE3>(slot);
        Wait45<PIPE_V, PIPE_MTE3>(slot);
        const uint64_t offset = static_cast<uint64_t>(prodBase + rowInTile) * kK;
        if (slot == 0U) {
            DataCopy(codesGm[offset], prodCodesUb0, n * kK);
        } else {
            DataCopy(codesGm[offset], prodCodesUb1, n * kK);
        }
        Set45<PIPE_MTE3, PIPE_MTE2>(slot);
        prodBusy[slot] = true;
    };

    auto prodBeginTarget = [&](uint32_t base, uint32_t count) __aicore__ {
        prodBase = base;
        prodTarget = count;
        prodPrefetched = 0U;
        prodComputed = 0U;
        prodPrefPing = 0U;
        prodCompPing = 0U;
        if (count > 0U) {
            prodPrefetchNext();
        }
    };

    auto prodStepBatch = [&]() __aicore__ {
        if (prodComputed < prodTarget) {
            if (prodPrefetched < prodTarget) {
                prodPrefetchNext();
            }
            prodComputeEmitNext();
        }
    };

    auto prodDrainAndWait = [&]() __aicore__ {
        while (prodComputed < prodTarget) {
            if (prodPrefetched < prodTarget) {
                prodPrefetchNext();
            }
            prodComputeEmitNext();
        }
        if (prodBusy[0]) {
            Wait45<PIPE_MTE3, PIPE_MTE2>(0U);
            prodBusy[0] = false;
        }
        if (prodBusy[1]) {
            Wait45<PIPE_MTE3, PIPE_MTE2>(1U);
            prodBusy[1] = false;
        }
    };

    // Phase B helpers.
    auto loadBBank = [&](uint32_t bank, uint32_t nt, uint32_t bInNt) __aicore__ {
        WaitBank<PIPE_MTE1, PIPE_MTE2>(bank);
        WaitBank<PIPE_FIX, PIPE_MTE2>(bank);
        if constexpr (IsTk1) {
            constexpr uint64_t kPackChunkBytes = 135168ULL;       // 2048 * 66
            constexpr uint64_t kPackWBytes = 131072ULL;           // 2048 * 64
            const DataCopyParams kTk1WCopy{2U, 128U, 128U, 0U};   // 2 x 4 KiB (k0..63 & k64..127 of halfIdx)
            const DataCopyParams kTk1ScGmCopy{4U, 8U, 4216U, 0U}; // 4 x 256 B strided by 135,168 B in 1 DMA!
            const DataCopyParams kTk1SCopyL1{1U, 64U, 0U, 0U};    // 256 u64 = 2 KiB
            const uint32_t tileIdx = nt >> 1U;
            const uint32_t halfIdx = nt & 1U;
            const uint32_t gBase = bInNt * kGBank;
            for (uint32_t dg = 0U; dg < kGBank; ++dg) {
                const uint64_t unitBase = static_cast<uint64_t>(gBase + dg) * kPackChunkBytes;
                const uint64_t srcWOff = unitBase + static_cast<uint64_t>(tileIdx) * 16384ULL +
                                         static_cast<uint64_t>(halfIdx) * 4096ULL;
                DataCopy(bBufL1[bank * kBBankBytes + dg * 8192U], x2Gm[srcWOff], kTk1WCopy);
            }
            SetBank<PIPE_MTE2, PIPE_MTE1>(bank);
            if (tk1ScBusy) {
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
            }
            const uint64_t srcScBase = static_cast<uint64_t>(gBase) * kPackChunkBytes + kPackWBytes +
                                       static_cast<uint64_t>(nt) * kTileN * 2ULL;
            DataCopy(tk1ScHUb, x2HalfGm[srcScBase / 2ULL], kTk1ScGmCopy);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
            for (uint32_t halfBank = 0U; halfBank < 2U; ++halfBank) {
                if (tk1ScMte3Busy) {
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
                }
                VF_CALL<Tk1HalfToU64VF>(tk1ScU64FPtr, tk1ScHPtr + halfBank * (2U * kTileN),
                                        static_cast<uint16_t>(2U * kTileN));
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
                DataCopy(sBufL1U64[bank * kSBankElems + halfBank * (2U * kTileN)], tk1ScU64Ub, kTk1SCopyL1);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
                tk1ScMte3Busy = true;
            }
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
            tk1ScBusy = true;
            SetBank47<PIPE_MTE3, PIPE_FIX>(bank);
        } else {
            const uint32_t n0 = nt * kTileN;
            const uint32_t j0 = bInNt * kJBank;
            const uint64_t bOff = (static_cast<uint64_t>(j0) * kN1Total + static_cast<uint64_t>(nt) * kTCol) *
                                  kBFracBytes;
            DataCopy(bBufL1[bank * kBBankBytes], x2Gm[bOff], kBCopy);
            DataCopy(sBufL1U64[bank * kSBankElems], x2ScaleGm[static_cast<uint64_t>(bInNt * kGBank) * kN + n0], kSCopy);
            SetBank<PIPE_MTE2, PIPE_MTE1>(bank);
            SetBank<PIPE_MTE2, PIPE_FIX>(bank);
        }
    };

    auto loadL1ToL0A96 = [&](uint32_t l0Slot, uint32_t aL1ByteOff) __aicore__ {
        LocalTensor<int8_t> aL0 = aBufL0[l0Slot * kAL0SlotBytes];
        LoadData(aL0[0U * kAFracBytes], aBufL1[aL1ByteOff + 0U * kTM * kAFracK], kLoadA96Params);
        LoadData(aL0[1U * kAFracBytes], aBufL1[aL1ByteOff + 1U * kTM * kAFracK], kLoadA96Params);
        LoadData(aL0[2U * kAFracBytes], aBufL1[aL1ByteOff + 2U * kTM * kAFracK], kLoadA96Params);
        LoadData(aL0[3U * kAFracBytes], aBufL1[aL1ByteOff + 3U * kTM * kAFracK], kLoadA96Params);
    };

    auto loadL1ToL0AGen = [&](uint32_t l0Slot, uint32_t aL1ByteOff, uint32_t n1t, uint32_t mFrac) __aicore__ {
        LocalTensor<int8_t> aL0 = aBufL0[l0Slot * kAL0SlotBytes];
        const LoadData2DParams ld{0U, static_cast<uint8_t>(n1t), 1U, 0U, static_cast<uint16_t>(kK1PerGroup - 1U), false,
                                  0U};
        LoadData(aL0[0U * kAFracBytes], aBufL1[aL1ByteOff + 0U * mFrac * kAFracK], ld);
        LoadData(aL0[1U * kAFracBytes], aBufL1[aL1ByteOff + 1U * mFrac * kAFracK], ld);
        LoadData(aL0[2U * kAFracBytes], aBufL1[aL1ByteOff + 2U * mFrac * kAFracK], ld);
        LoadData(aL0[3U * kAFracBytes], aBufL1[aL1ByteOff + 3U * mFrac * kAFracK], ld);
    };

    auto loadL1ToL0B = [&](uint32_t l0Slot, uint32_t bL1ByteOff)
                           __aicore__ { LoadData(bBufL0[l0Slot * kBL0SlotBytes], bBufL1[bL1ByteOff], kLoadB2DParams); };

    auto loadFbuf16Bursts = [&](uint32_t sL1Off) __aicore__ {
        PipeBarrier<PIPE_FIX>();
        copy_cbuf_to_fbuf(fbuf, sL1Base + sL1Off, 1U, 16U, 0U, 0U);
        PipeBarrier<PIPE_FIX>();
        set_fpc(fpcSlot0);
    };

    auto accumGroup = [&](uint32_t slot, uint32_t g, uint32_t mAct, uint32_t mFrac) __aicore__ {
        auto* c = cL0Base + slot * kTileElems;
        auto* banks = partialL1Base + slot * 2U * kTileElems;
        if (g > 0U) {
            auto* prev = banks + ((g & 1U) ^ 1U) * kTileElems;
            set_elt_src_para(((reinterpret_cast<uint64_t>(prev) >> 5U) << 16U) | uint64_t{kTM});
        }
        if (g < kGt - 1U) {
            copy_matrix_cc_to_cbuf(banks + (g & 1U) * kTileElems, c, 0, kTileN, mFrac, kTM * 16U, mFrac, 0, 0,
                                   static_cast<uint64_t>(QuantMode_t::VDEQF16), 0, false, false, 0, 0, false, false,
                                   static_cast<uint8_t>(g != 0U), 0, false, false, false);
        } else {
            Wait01<PIPE_MTE3, PIPE_FIX>(slot);
            auto* accPtr = (slot == 0U) ? acc0Ptr : acc1Ptr;
            copy_matrix_cc_to_ub(accPtr, c, 0, kTileN, mAct, kTileN, mFrac, 0, 0,
                                 static_cast<uint64_t>(QuantMode_t::VDEQF16), 0, false, true, 0, 0, false, false, 1U, 0,
                                 false, false, false);
            Set01<PIPE_FIX, PIPE_V>(slot);
        }
        Set01<PIPE_FIX, PIPE_M>(slot);
    };

    auto accumSingle = [&](uint32_t g, uint32_t cSlot, uint32_t mAct, uint32_t mFrac) __aicore__ {
        auto* c = cL0Base + cSlot * kTileElems;
        auto* banks = partialL1Base;
        if ((g & 1U) == 1U) {
            PipeBarrier<PIPE_FIX>();
        }
        if (g > 0U) {
            auto* prev = banks + ((g & 1U) ^ 1U) * kTileElems;
            set_elt_src_para(((reinterpret_cast<uint64_t>(prev) >> 5U) << 16U) | uint64_t{kTM});
        }
        if (g < kGt - 1U) {
            copy_matrix_cc_to_cbuf(banks + (g & 1U) * kTileElems, c, 0, kTileN, mFrac, kTM * 16U, mFrac, 0, 0,
                                   static_cast<uint64_t>(QuantMode_t::VDEQF16), 0, false, false, 0, 0, false, false,
                                   static_cast<uint8_t>(g != 0U), 0, false, false, false);
        } else {
            wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0);
            copy_matrix_cc_to_ub(acc0Ptr, c, 0, kTileN, mAct, kTileN, mFrac, 0, 0,
                                 static_cast<uint64_t>(QuantMode_t::VDEQF16), 0, false, true, 0, 0, false, false, 1U, 0,
                                 false, false, false);
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
        }
        Set01<PIPE_FIX, PIPE_M>(cSlot);
    };

    bool biasVToMte1Busy[2] = {false, false};
    PendingPanel pend{};

    auto loadBiasL1ToUb = [&](uint32_t slot, uint32_t nt) __aicore__ {
        if (biasVToMte1Busy[slot]) {
            Wait56<PIPE_V, PIPE_MTE1>(slot);
            biasVToMte1Busy[slot] = false;
        }
        DataCopy(biasUb[slot * kTileN], biasL1[nt * kTileN], kTileN);
        Set56<PIPE_MTE1, PIPE_V>(slot);
    };

    constexpr uint16_t kYBlkLen = static_cast<uint16_t>((kTileN * sizeof(half)) / 32U);        // 8
    constexpr uint16_t kYDstGap = static_cast<uint16_t>(((kN - kTileN) * sizeof(half)) / 32U); // 120

    auto consumePendingSub = [&](uint32_t s) __aicore__ {
        if (s == 0U) {
            Wait56<PIPE_MTE1, PIPE_V>(pend.auxSlot);
        }
        Wait01<PIPE_FIX, PIPE_V>(s);
        auto* accPtr = (s == 0U) ? acc0Ptr : acc1Ptr;
        auto* scPtr = scaleHPtr + pend.scalePing * kScaleHStride + pend.scOff[s];
        auto* bPtr = biasUbPtr + pend.auxSlot * kTileN;
        const uint32_t m0 = pend.m0[s];
        const uint32_t mAct = pend.mAct[s];
        const uint32_t nt = pend.nt;
        const bool isLastSub = (s + 1U == pend.subCount);

        VF_CALL<EpilogueInPlaceN128VF>(accPtr, scPtr, bPtr, static_cast<uint16_t>(mAct));
        if (isLastSub) {
            Set56<PIPE_V, PIPE_MTE1>(pend.auxSlot);
            biasVToMte1Busy[pend.auxSlot] = true;
            pend.active = false;
        }
        Set01<PIPE_V, PIPE_MTE3>(s);
        Wait01<PIPE_V, PIPE_MTE3>(s);
        const DataCopyParams yParams{static_cast<uint16_t>(mAct), kYBlkLen, 0U, kYDstGap};
        if (s == 0U) {
            DataCopy(yGm[static_cast<uint64_t>(m0) * kN + nt * kTileN], accUb0, yParams);
        } else {
            DataCopy(yGm[static_cast<uint64_t>(m0) * kN + nt * kTileN], accUb1, yParams);
        }
        Set01<PIPE_MTE3, PIPE_FIX>(s);
    };

    auto drainPendingPanel = [&]() __aicore__ {
        while (pend.active) {
            consumePendingSub(pend.nextSub);
            ++pend.nextSub;
        }
    };

    // Balanced supertile split: puts smaller tail FIRST (e.g. 8192 = 128 + 42x192 -> -33% startup serial bubble!).
    const uint32_t numSupers = CeilDivU(liveRows, kMSuper);
    uint32_t firstCount = liveRows;
    uint32_t lastCount = liveRows;
    if (numSupers > 1U) {
        const uint32_t rem = liveRows - (numSupers - 1U) * kMSuper;
        if (rem < kMinFirstRows) {
            firstCount = kMinFirstRows;
            lastCount = rem + (kMSuper - kMinFirstRows);
        } else {
            firstCount = rem;
            lastCount = kMSuper;
        }
    }
    auto tileCount = [&](uint32_t si) __aicore__ -> uint32_t {
        if (si == 0U) {
            return firstCount;
        }
        if (si + 1U == numSupers) {
            return lastCount;
        }
        return kMSuper;
    };

    // Produce superblock 0 into yGm[0..firstCount) (only serial producer burst in entire kernel!).
    prodBeginTarget(0U, firstCount);
    prodDrainAndWait();

    uint32_t curScalePing = 0U;
    uint32_t globalAuxIdx = 0U;
    uint32_t m0Base = 0U;

    for (uint32_t superIdx = 0U; superIdx < numSupers; ++superIdx) {
        const uint32_t totalRows = tileCount(superIdx);
        const bool reverse = (superIdx & 1U) != 0U;
        auto ntOf = [&](uint32_t step) __aicore__ -> uint32_t { return reverse ? (kNtTotal - 1U - step) : step; };

        // Balanced pair split (e.g. 128 -> 64+64, 192 -> 96+96!).
        SubTileCtx ctxs[2] = {};
        uint32_t subCount = 1U;
        if (totalRows <= kTM) {
            const uint32_t n1t0 = CeilDivU(totalRows, kAFracM);
            ctxs[0] = {m0Base, totalRows, n1t0, n1t0 * kAFracM};
        } else {
            subCount = 2U;
            const uint32_t mAct0 = (totalRows == kMSuper) ?
                                       kTM :
                                       MinU(kTM, CeilDivU(CeilDivU(totalRows, 2U), kAFracM) * kAFracM);
            const uint32_t mAct1 = totalRows - mAct0;
            const uint32_t n1t0 = CeilDivU(mAct0, kAFracM);
            const uint32_t n1t1 = CeilDivU(mAct1, kAFracM);
            ctxs[0] = {m0Base, mAct0, n1t0, n1t0 * kAFracM};
            ctxs[1] = {m0Base + mAct0, mAct1, n1t1, n1t1 * kAFracM};
        }
        const bool isPaired = (subCount == 2U);
        const bool isFullPair96 = isPaired && (ctxs[0].mAct == kTM) && (ctxs[1].mAct == kTM);

        if (superIdx > 0U) {
            // Wait prior superblock's Producer codes->yGm stores AND prior MTE1 aBufL1 reads before loading A!
            prodDrainAndWait();
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        }

        // Staggered A + 4-bank B+S startup FIFO (overlaps prior superblock's final nt=15 epilogue + GM store!).
        {
            Nd2NzParams ndA0{};
            ndA0.ndNum = 1U;
            ndA0.nValue = static_cast<uint16_t>(ctxs[0].mAct);
            ndA0.dValue = static_cast<uint16_t>(kK);
            ndA0.srcDValue = static_cast<uint16_t>(kK);
            ndA0.dstNzC0Stride = static_cast<uint16_t>(ctxs[0].mFrac);
            ndA0.dstNzNStride = 1U;
            DataCopy(aBufL1[0U], codesGm[static_cast<uint64_t>(ctxs[0].m0) * kK], ndA0);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        }
        loadBBank(0U, ntOf(0U), 0U);
        loadBBank(1U, ntOf(0U), 1U);
        loadBBank(2U, ntOf(0U), 2U);
        loadBBank(3U, ntOf(0U), 3U);
        if (isPaired) {
            Nd2NzParams ndA1{};
            ndA1.ndNum = 1U;
            ndA1.nValue = static_cast<uint16_t>(ctxs[1].mAct);
            ndA1.dValue = static_cast<uint16_t>(kK);
            ndA1.srcDValue = static_cast<uint16_t>(kK);
            ndA1.dstNzC0Stride = static_cast<uint16_t>(ctxs[1].mFrac);
            ndA1.dstNzNStride = 1U;
            DataCopy(aBufL1[kASubBytes], codesGm[static_cast<uint64_t>(ctxs[1].m0) * kK], ndA1);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        }

        // Overlap prior superblock's final panel epilogue + cast new superblock's x1ScaleH behind A+B DMA!
        drainPendingPanel();
        PipeBarrier<PIPE_V>();
        Cast(x1ScaleH[curScalePing * kScaleHStride], x1ScaleF, RoundMode::CAST_RINT, totalRows);
        PipeBarrier<PIPE_V>();

        // Start producing superblock+1 into untouched yGm[nextBase..nextBase+nextCount) IN PARALLEL with Phase B!
        const uint32_t nextBase = m0Base + totalRows;
        if (superIdx + 1U < numSupers) {
            prodBeginTarget(nextBase, tileCount(superIdx + 1U));
        } else {
            prodBeginTarget(0U, 0U);
        }

        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        bool waitedA1 = !isPaired;

        uint32_t nextLoadStep = 0U;
        uint32_t nextLoadBInP = kNBanks; // 4

        for (uint32_t step = 0U; step < kNtTotal; ++step) {
            const uint32_t nt = ntOf(step);
            const uint32_t auxSlot = globalAuxIdx & 1U;
            ++globalAuxIdx;

            // bInNt == 0 ALWAYS maps to bank 0 because kBanksPerNt (8) % kNBanks (4) == 0!
            WaitBank<PIPE_MTE2, PIPE_MTE1>(0U);
            if constexpr (IsTk1) {
                WaitBank47<PIPE_MTE3, PIPE_FIX>(0U);
            } else {
                WaitBank<PIPE_MTE2, PIPE_FIX>(0U);
            }

            if (isFullPair96) {
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                loadL1ToL0A96(0U, 0U);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
                loadL1ToL0B(0U, 0U);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
                if (!waitedA1) {
                    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
                    waitedA1 = true;
                }
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                loadL1ToL0A96(1U, kASubBytes);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

#pragma clang loop unroll(disable)
                for (uint32_t g = 0U; g < kGt; ++g) {
                    const uint32_t bSlot = g & 1U;
                    const uint32_t nextBSlot = bSlot ^ 1U;
                    const uint32_t bInNt = g >> 2U;
                    const uint32_t gInB = g & 3U;
                    const uint32_t curBank = bInNt & 3U;
                    const uint32_t nextAOff = (g + 1U) * kAL0SlotBytes;
                    auto* curBL0 = bL0Base + bSlot * kBL0SlotBytes;

                    // --- sub0 MMAD ---
                    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                    Wait23<PIPE_MTE1, PIPE_M>(bSlot);
                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                    mad_s8s4(cL0Base, aL0Base, curBL0, 0ULL, kTM, kGroupK, kTileN, 0U, false, false, true);
                    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);

                    if (g + 1U < kGt) {
                        const uint32_t ngInB = (g + 1U) & 3U;
                        const uint32_t nBank = ((g + 1U) >> 2U) & 3U;
                        if (ngInB == 0U) {
                            WaitBank<PIPE_MTE2, PIPE_MTE1>(nBank);
                        }
                        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                        loadL1ToL0A96(0U, nextAOff);
                        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                        Wait23<PIPE_M, PIPE_MTE1>(nextBSlot);
                        loadL1ToL0B(nextBSlot, nBank * kBBankBytes + ngInB * kBL0SlotBytes);
                        Set23<PIPE_MTE1, PIPE_M>(nextBSlot);
                    }
                    if (gInB == 3U) {
                        SetBank<PIPE_MTE1, PIPE_MTE2>(curBank);
                    }

                    // --- sub0 FIX ---
                    if ((gInB == 0U) && (bInNt > 0U)) {
                        if constexpr (IsTk1) {
                            WaitBank47<PIPE_MTE3, PIPE_FIX>(curBank);
                        } else {
                            WaitBank<PIPE_MTE2, PIPE_FIX>(curBank);
                        }
                    }
                    if ((g & 1U) == 0U) {
                        loadFbuf16Bursts(curBank * kSBankElems + gInB * kTileN);
                    } else {
                        set_fpc(fpcSlot1);
                    }
                    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                    accumGroup(0U, g, kTM, kTM);

                    // --- sub1 MMAD (reuses L0B[bSlot]!) ---
                    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
                    mad_s8s4(cL0Base + kTileElems, aL0Base + kAL0SlotBytes, curBL0, 0ULL, kTM, kGroupK, kTileN, 0U,
                             false, false, true);
                    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                    Set23<PIPE_M, PIPE_MTE1>(bSlot);
                    set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);

                    if (g + 1U < kGt) {
                        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                        loadL1ToL0A96(1U, kASubBytes + nextAOff);
                        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
                    }

                    // --- sub1 FIX (ZERO MOV_L1_TO_FB!) ---
                    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
                    accumGroup(1U, g, kTM, kTM);

                    if (gInB == 3U) {
                        SetBank<PIPE_FIX, PIPE_MTE2>(curBank);
                        if (nextLoadStep < kNtTotal) {
                            loadBBank(curBank, ntOf(nextLoadStep), nextLoadBInP);
                            ++nextLoadBInP;
                            if (nextLoadBInP == kBanksPerNt) {
                                nextLoadBInP = 0U;
                                ++nextLoadStep;
                            }
                        }
                    }

                    // Overlap prior panel's direct Epilogue+StoreTileY at g=0, 16 & next super's Producer at 7 gs!
                    if (((g == 0U) || (g == 16U)) && pend.active) {
                        consumePendingSub(pend.nextSub);
                        ++pend.nextSub;
                    } else if (((kProdGMask >> g) & 1U) != 0U) {
                        prodStepBatch();
                    }
                }
            } else if (isPaired) {
                // Paired tail superblock (e.g. first superblock 128 = 64+64!).
                const SubTileCtx& ctx0 = ctxs[0];
                const SubTileCtx& ctx1 = ctxs[1];

                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                loadL1ToL0AGen(0U, 0U, ctx0.n1t, ctx0.mFrac);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
                loadL1ToL0B(0U, 0U);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
                if (!waitedA1) {
                    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
                    waitedA1 = true;
                }
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                loadL1ToL0AGen(1U, kASubBytes, ctx1.n1t, ctx1.mFrac);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

#pragma clang loop unroll(disable)
                for (uint32_t g = 0U; g < kGt; ++g) {
                    const uint32_t bSlot = g & 1U;
                    const uint32_t nextBSlot = bSlot ^ 1U;
                    const uint32_t bInNt = g >> 2U;
                    const uint32_t gInB = g & 3U;
                    const uint32_t curBank = bInNt & 3U;
                    auto* curBL0 = bL0Base + bSlot * kBL0SlotBytes;

                    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                    Wait23<PIPE_MTE1, PIPE_M>(bSlot);
                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                    mad_s8s4(cL0Base, aL0Base, curBL0, 0ULL, static_cast<uint16_t>(ctx0.mFrac), kGroupK, kTileN, 0U,
                             false, false, true);
                    if (ctx0.mFrac == kAFracM) {
                        PipeBarrier<PIPE_M>();
                    }
                    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);

                    if (g + 1U < kGt) {
                        const uint32_t ng = g + 1U;
                        const uint32_t ngInB = ng & 3U;
                        const uint32_t nBank = (ng >> 2U) & 3U;
                        if (ngInB == 0U) {
                            WaitBank<PIPE_MTE2, PIPE_MTE1>(nBank);
                        }
                        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                        loadL1ToL0AGen(0U, ng * kGroupK * ctx0.mFrac, ctx0.n1t, ctx0.mFrac);
                        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                        Wait23<PIPE_M, PIPE_MTE1>(nextBSlot);
                        loadL1ToL0B(nextBSlot, nBank * kBBankBytes + ngInB * kBL0SlotBytes);
                        Set23<PIPE_MTE1, PIPE_M>(nextBSlot);
                    }
                    if (gInB == 3U) {
                        SetBank<PIPE_MTE1, PIPE_MTE2>(curBank);
                    }

                    if ((gInB == 0U) && (bInNt > 0U)) {
                        if constexpr (IsTk1) {
                            WaitBank47<PIPE_MTE3, PIPE_FIX>(curBank);
                        } else {
                            WaitBank<PIPE_MTE2, PIPE_FIX>(curBank);
                        }
                    }
                    if ((g & 1U) == 0U) {
                        loadFbuf16Bursts(curBank * kSBankElems + gInB * kTileN);
                    } else {
                        set_fpc(fpcSlot1);
                    }
                    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                    accumGroup(0U, g, ctx0.mAct, ctx0.mFrac);

                    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
                    mad_s8s4(cL0Base + kTileElems, aL0Base + kAL0SlotBytes, curBL0, 0ULL,
                             static_cast<uint16_t>(ctx1.mFrac), kGroupK, kTileN, 0U, false, false, true);
                    if (ctx1.mFrac == kAFracM) {
                        PipeBarrier<PIPE_M>();
                    }
                    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                    Set23<PIPE_M, PIPE_MTE1>(bSlot);
                    set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);

                    if (g + 1U < kGt) {
                        const uint32_t ng = g + 1U;
                        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                        loadL1ToL0AGen(1U, kASubBytes + ng * kGroupK * ctx1.mFrac, ctx1.n1t, ctx1.mFrac);
                        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
                    }

                    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
                    accumGroup(1U, g, ctx1.mAct, ctx1.mFrac);

                    if (gInB == 3U) {
                        SetBank<PIPE_FIX, PIPE_MTE2>(curBank);
                        if (nextLoadStep < kNtTotal) {
                            loadBBank(curBank, ntOf(nextLoadStep), nextLoadBInP);
                            ++nextLoadBInP;
                            if (nextLoadBInP == kBanksPerNt) {
                                nextLoadBInP = 0U;
                                ++nextLoadStep;
                            }
                        }
                    }

                    if (((g == 0U) || (g == 16U)) && pend.active) {
                        consumePendingSub(pend.nextSub);
                        ++pend.nextSub;
                    } else if (((kProdGMask >> g) & 1U) != 0U) {
                        prodStepBatch();
                    }
                }
            } else {
                // Lone sub-tile (totalRows <= 96).
                const SubTileCtx& ctx = ctxs[0];
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                loadL1ToL0AGen(0U, 0U, ctx.n1t, ctx.mFrac);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
                loadL1ToL0B(0U, 0U);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);

#pragma clang loop unroll(disable)
                for (uint32_t g = 0U; g < kGt; ++g) {
                    const uint32_t slot = g & 1U;
                    const uint32_t nextSlot = slot ^ 1U;
                    const uint32_t bInNt = g >> 2U;
                    const uint32_t gInB = g & 3U;
                    const uint32_t curBank = bInNt & 3U;

                    Wait01<PIPE_MTE1, PIPE_M>(slot);
                    Wait23<PIPE_MTE1, PIPE_M>(slot);
                    Wait01<PIPE_FIX, PIPE_M>(slot);
                    mad_s8s4(cL0Base + slot * kTileElems, aL0Base + slot * kAL0SlotBytes,
                             bL0Base + slot * kBL0SlotBytes, 0ULL, static_cast<uint16_t>(ctx.mFrac), kGroupK, kTileN,
                             0U, false, false, true);
                    if (ctx.mFrac == kAFracM) {
                        PipeBarrier<PIPE_M>();
                    }
                    Set01<PIPE_M, PIPE_MTE1>(slot);
                    Set23<PIPE_M, PIPE_MTE1>(slot);
                    Set01<PIPE_M, PIPE_FIX>(slot);

                    if (g + 1U < kGt) {
                        const uint32_t ng = g + 1U;
                        const uint32_t ngInB = ng & 3U;
                        const uint32_t nBank = (ng >> 2U) & 3U;
                        if (ngInB == 0U) {
                            WaitBank<PIPE_MTE2, PIPE_MTE1>(nBank);
                        }
                        Wait01<PIPE_M, PIPE_MTE1>(nextSlot);
                        loadL1ToL0AGen(nextSlot, ng * kGroupK * ctx.mFrac, ctx.n1t, ctx.mFrac);
                        Set01<PIPE_MTE1, PIPE_M>(nextSlot);
                        Wait23<PIPE_M, PIPE_MTE1>(nextSlot);
                        loadL1ToL0B(nextSlot, nBank * kBBankBytes + ngInB * kBL0SlotBytes);
                        Set23<PIPE_MTE1, PIPE_M>(nextSlot);
                    }
                    if (gInB == 3U) {
                        SetBank<PIPE_MTE1, PIPE_MTE2>(curBank);
                    }

                    if ((gInB == 0U) && (bInNt > 0U)) {
                        if constexpr (IsTk1) {
                            WaitBank47<PIPE_MTE3, PIPE_FIX>(curBank);
                        } else {
                            WaitBank<PIPE_MTE2, PIPE_FIX>(curBank);
                        }
                    }
                    if ((g & 1U) == 0U) {
                        loadFbuf16Bursts(curBank * kSBankElems + gInB * kTileN);
                    } else {
                        set_fpc(fpcSlot1);
                    }
                    Wait01<PIPE_M, PIPE_FIX>(slot);
                    accumSingle(g, slot, ctx.mAct, ctx.mFrac);

                    if (gInB == 3U) {
                        SetBank<PIPE_FIX, PIPE_MTE2>(curBank);
                        if (nextLoadStep < kNtTotal) {
                            loadBBank(curBank, ntOf(nextLoadStep), nextLoadBInP);
                            ++nextLoadBInP;
                            if (nextLoadBInP == kBanksPerNt) {
                                nextLoadBInP = 0U;
                                ++nextLoadStep;
                            }
                        }
                    }

                    if ((g == 0U) && pend.active) {
                        consumePendingSub(pend.nextSub);
                        ++pend.nextSub;
                    } else if (((kProdGMask >> g) & 1U) != 0U) {
                        prodStepBatch();
                    }
                }
            }

            // Ensure prior panel finished, preload biasUb[auxSlot], and arm deferred Epilogue+StoreTileY!
            drainPendingPanel();
            loadBiasL1ToUb(auxSlot, nt);
            pend.active = true;
            pend.nt = nt;
            pend.auxSlot = auxSlot;
            pend.scalePing = curScalePing;
            pend.subCount = subCount;
            pend.nextSub = 0U;
            pend.m0[0] = ctxs[0].m0;
            pend.mAct[0] = ctxs[0].mAct;
            pend.scOff[0] = 0U;
            if (isPaired) {
                pend.m0[1] = ctxs[1].m0;
                pend.mAct[1] = ctxs[1].mAct;
                pend.scOff[1] = ctxs[0].mAct;
            }
        }

        curScalePing ^= 1U;
        m0Base = nextBase;
    }

    // Drain final panel, producer, and all balanced flags cleanly!
    prodDrainAndWait();
    drainPendingPanel();
    for (uint32_t sl = 0U; sl < 2U; ++sl) {
        if (biasVToMte1Busy[sl]) {
            Wait56<PIPE_V, PIPE_MTE1>(sl);
            biasVToMte1Busy[sl] = false;
        }
    }

    wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID3);
    if constexpr (IsTk1) {
        if (tk1ScBusy) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
        }
        if (tk1ScMte3Busy) {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        }
    }

    if (liveRows < mTotal) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        constexpr uint32_t kZeroElems = 8192U;
        Duplicate(accUb0, static_cast<half>(0.0f), kZeroElems);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        uint32_t row = liveRows;
        while (row < mTotal) {
            const uint32_t batch = MinU(4U, mTotal - row);
            DataCopy(yGm[static_cast<uint64_t>(row) * kN], accUb0, batch * kN);
            row += batch;
        }
    }

    PipeBarrier<PIPE_MTE3>();
    PipeBarrier<PIPE_FIX>();
    AscendCUtils::FreeTemporaryFbBuffer<uint64_t>(fbuf);
#else
#error "Unsupported NPU architecture for GdnOutFusedW4a8LocalLM"
#endif
}
} // namespace

extern "C" __global__ __aicore__ void gdn_out_fused_w4a8_local_lm(GM_ADDR recurrent, GM_ADDR z, GM_ADDR gain,
                                                                  GM_ADDR packedX2, GM_ADDR bias, GM_ADDR x2Scale,
                                                                  GM_ADDR lastLiveRow, GM_ADDR y, GM_ADDR workspace,
                                                                  GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(GdnOutFusedW4a8Tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    InitSocState();
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);
    if ((GetBlockIdx() != 0U) || (recurrent == nullptr) || (z == nullptr) || (gain == nullptr) ||
        (packedX2 == nullptr) || (bias == nullptr) || (x2Scale == nullptr) || (lastLiveRow == nullptr) ||
        (y == nullptr)) {
        return;
    }
    if ((plan.m < 64U) || (plan.m > 8192U) || ((plan.m % 64U) != 0U) || (plan.n != kN) || (plan.k != kK) ||
        (plan.groupSize != kGroupK)) {
        return;
    }
    if (TILING_KEY_IS(0)) {
        RunGdnOutFusedW4a8<false>(recurrent, z, gain, packedX2, bias, x2Scale, lastLiveRow, y, plan);
    } else if (TILING_KEY_IS(1)) {
        RunGdnOutFusedW4a8<true>(recurrent, z, gain, packedX2, bias, x2Scale, lastLiveRow, y, plan);
    }
}
