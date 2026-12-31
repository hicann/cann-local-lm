// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software; you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

/*
 * W4a8QsaQGateNormRopeLocalLM (Kirin X90 dav-l300 Wave-5 v3 Hardware PIPE_FIX L1-Accumulation):
 * Fused W4A8 Q+Gate projection ([M, 2048] x [2048, 8192], G=128) + Q RMSNorm(256) + 64-dim RoPE!
 * - kTM=80, kTN=128, kMSuperSubs=4 (MSuper=320 = 2 balanced pairs of 80+80):
 *   * L1 = 640 KiB (A) + 144 KiB (4-bank 4-group B+S) + 80 KiB (qHalf0L1) + 80 KiB (ropeL1)
 *          + 80 KiB (4-bank partialL1_) = 1024 KiB <= 1024 KiB!
 *   * UB = 40 KiB (acc0/1Ub) + 40 KiB (out0/1Ub) + 4 KiB (qLoChunkUb[0..1]) + 4 KiB (ropeChunkUb[0..1])
 *          + 5.875 KiB aux = 93.875 KiB <= 118 KiB!
 * - Hardware PIPE_FIX FP16 L1-accumulation (set_elt_src_para + copy_matrix_cc_to_cbuf eltwiseMode=1) across
 *   g=0..14 into 2 alternating FP16 L1 partial banks per sub-tile, with g=15 writing final accumulated ND sum
 *   directly into acc0Ub_/acc1Ub_ -> ZERO AddAccN128VF, ZERO raw0/1Ub, 100% bit-exact FP16 left-associative order!
 * - Dedicated out0Ub_/out1Ub_ eliminates out0/1L1_ (freeing 40 KiB L1!) and eliminates UB->L1->UB MTE1 roundtrips:
 *   epilogue writes acc0/1 -> out0/1Ub_, releasing acc0/1Ub_ to FIX immediately (ZERO MTE3->FIX dependency!),
 *   and drains out0/1Ub_ -> GM in paced 16-row chunks across g=0..14!
 * - PIPE_V is 100% FREE during g=0..14 -> Q_lo NormRopeHalf0VF drains with ZERO AddAcc competition!
 * - Strict Kirin X90 silicon compliance: KERNEL_TYPE_AIC_ONLY, 0 TPipe, 0 PIPE_ALL, 0 reg-form WAIT_FLAG,
 *   BAR.F bracketing every MOV_L1_TO_FB (<= 2 KiB), mFrac==16 BAR.M drain guard.
 */

#include "kernel_operator.h"
#include "w4a8_qsa_q_gate_norm_rope_tiling.h"

using namespace AscendC;

namespace {
namespace V = AscendC::MicroAPI;

constexpr uint32_t kK = 2048U;
constexpr uint32_t kN = 8192U;
constexpr uint32_t kQueryHeads = 16U;
constexpr uint32_t kHeadDim = 256U;
constexpr uint32_t kQueryWidth = kQueryHeads * kHeadDim; // 4096
constexpr uint32_t kRotaryWidth = 64U;
constexpr uint32_t kHalfRotary = 32U;
constexpr uint32_t kLanes = 64U;
constexpr uint32_t kGroupK = 128U;
constexpr uint32_t kGroups = kK / kGroupK; // 16

constexpr uint32_t kAFracM = 16U;
constexpr uint32_t kAFracK = 32U;
constexpr uint32_t kAFracBytes = kAFracM * kAFracK; // 512 B
constexpr uint32_t kK1PerGroup = kGroupK / kAFracK; // 4
constexpr uint32_t kBFracN = 16U;
constexpr uint32_t kBFracK = 64U;
constexpr uint32_t kBFracBytes = (kBFracN * kBFracK) / 2U;         // 512 B
constexpr uint32_t kInt32PerBFrac = kBFracBytes / sizeof(int32_t); // 128
constexpr uint32_t kJPerGroup = kGroupK / kBFracK;                 // 2
constexpr uint32_t kN1Total = kN / kBFracN;                        // 512

// kTM=80, kTN=128, kMSuperSubs=4 (MSuper=320): A(640)+B+S(144)+qHalf0(80)+rope(80)+partialL1(80) = 1024 KiB L1!
constexpr uint32_t kTM = 80U;
constexpr uint32_t kTN = 128U;
constexpr uint32_t kTCol = kTN / kBFracN;   // 8
constexpr uint32_t kTotalPanels = kN / kTN; // 64 (16 heads x [Q_lo, Q_hi, Gate_lo, Gate_hi])
constexpr uint32_t kTileElems = kTM * kTN;  // 10240 half = 20 KiB
constexpr uint32_t kMSuperSubs = 4U;
constexpr uint32_t kMSuperRows = kMSuperSubs * kTM;             // 320
constexpr uint32_t kASubBytes = kTM * kK;                       // 160 KiB (4 * 160 = 640 KiB)
constexpr uint32_t kAL0SlotBytes = kTM * kGroupK;               // 10 KiB (2 * 10 = 20 KiB <= 64 KiB)
constexpr uint32_t kBL0SlotBytes = (kGroupK * kTN) / 2U;        // 8 KiB
constexpr uint32_t kGBank = 4U;                                 // 512 K per bank
constexpr uint32_t kJBank = kGBank * kJPerGroup;                // 8
constexpr uint32_t kNBanks = 4U;                                // 4 banks = full 2048 K panel resident in L1!
constexpr uint32_t kBanksPerPanel = kGroups / kGBank;           // 4
constexpr uint32_t kTotalBanks = kBanksPerPanel * kTotalPanels; // 256
constexpr uint32_t kBBankBytes = kJBank * kTCol * kBFracBytes;  // 32 KiB
constexpr uint32_t kSBankElems = kGBank * kTN;                  // 512 uint64 = 4 KiB
constexpr uint32_t kOutChunkRows = 16U;                         // 16 rows = 4 KiB (5 chunks/sub = 10 chunks/pair)
constexpr uint32_t kQLoChunkRows = 8U;                          // 8 rows = 2 KiB (40 chunks/head, ~90 cyc RVEC!)

constexpr V::CastTrait kCastUp{V::RegLayout::ZERO, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr V::CastTrait kCastDown{V::RegLayout::ZERO, V::SatMode::SAT, V::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr V::CastTrait kWidenEven{V::RegLayout::ZERO, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING,
                                  RoundMode::UNKNOWN};
constexpr V::CastTrait kWidenOdd{V::RegLayout::ONE, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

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
__aicore__ inline void WaitBank(uint32_t b)
{
    if (b == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else if (b == 1U) {
        wait_flag(Src, Dst, EVENT_ID1);
    } else if (b == 2U) {
        wait_flag(Src, Dst, EVENT_ID2);
    } else {
        wait_flag(Src, Dst, EVENT_ID3);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetBank(uint32_t b)
{
    if (b == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else if (b == 1U) {
        set_flag(Src, Dst, EVENT_ID1);
    } else if (b == 2U) {
        set_flag(Src, Dst, EVENT_ID2);
    } else {
        set_flag(Src, Dst, EVENT_ID3);
    }
}

__simd_callee__ inline void Load(V::RegTensor<float>& dst, __ubuf__ half* src, V::MaskReg& mask)
{
    V::RegTensor<half> raw;
    V::DataCopy<half, V::LoadDist::DIST_UNPACK_B16>(raw, src);
    V::Cast<float, half, kCastUp>(dst, raw, mask);
}

__simd_callee__ inline void Store(__ubuf__ half* dst, V::RegTensor<float>& src, V::MaskReg& mask)
{
    V::RegTensor<half> packed;
    V::Cast<half, float, kCastDown>(packed, src, mask);
    V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(dst, packed, mask);
}

__simd_callee__ inline void RoundHalf(V::RegTensor<float>& v, V::MaskReg& mask)
{
    V::RegTensor<half> h;
    V::Cast<half, float, kCastDown>(h, v, mask);
    V::Cast<float, half, kCastUp>(v, h, mask);
}

__simd_callee__ inline void RefineInverse(V::RegTensor<float>& inv, V::RegTensor<float>& mean,
                                          V::RegTensor<float>& ones, V::MaskReg& mask)
{
    V::RegTensor<float> root, corr;
    V::Sqrt(root, mean, mask);
    V::Div(inv, ones, root, mask);
    V::Mul(corr, inv, inv, mask);
    V::Mul(corr, corr, mean, mask);
    V::Sub(corr, ones, corr, mask);
    V::Muls(corr, corr, 0.5f, mask);
    V::Mul(corr, inv, corr, mask);
    V::Add(inv, inv, corr, mask);
}

__aicore__ inline int32_t ReadLastLiveRow(GM_ADDR lastLiveRowAddr)
{
    LocalMemAllocator<Hardware::UB> ub;
    auto buf = ub.Alloc<TPosition::VECCALC, int32_t>(8U);
    GlobalTensor<int32_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lastLiveRowAddr), 1U);
    DataCopyExtParams copyParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0};
    DataCopyPad(buf, gm, copyParams, padParams);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    return buf.GetValue(0);
}

__aicore__ inline void PreloadGainPlusOne256(LocalTensor<float> dstTensor, LocalTensor<half> srcTensor)
{
    auto* src = reinterpret_cast<__ubuf__ half*>(srcTensor.GetPhyAddr());
    auto* dst = reinterpret_cast<__ubuf__ float*>(dstTensor.GetPhyAddr());
    __VEC_SCOPE__
    {
        auto mask = V::CreateMask<float>();
        V::RegTensor<float> w;
#pragma unroll
        for (uint16_t p = 0U; p < 4U; ++p) {
            Load(w, src + p * kLanes, mask);
            V::Adds(w, w, 1.0f, mask);
            V::DataCopy(dst + p * kLanes, w, mask);
        }
    }
}

// 4x RVEC unrolled linear Gate epilogue (N=128); hardware PIPE_FIX already accumulated all 16 groups into acc!
__simd_vf__ inline void EpilogueGateN128VF(__ubuf__ half* dst, __ubuf__ half* acc, __ubuf__ half* scaleH,
                                           __ubuf__ half* bias, uint16_t mRows)
{
    auto maskH = V::CreateMask<half>();
    V::RegTensor<half> bVec;
    V::DataCopy(bVec, bias);
    uint16_t r = 0U;
    for (; r + 4U <= mRows; r += 4U) {
        const uint32_t base = static_cast<uint32_t>(r) * 128U;
        V::RegTensor<half> s0, s1, s2, s3;
        V::RegTensor<half> a0, a1, a2, a3;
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
        V::DataCopy(dst + base, a0, maskH);
        V::DataCopy(dst + base + 128U, a1, maskH);
        V::DataCopy(dst + base + 256U, a2, maskH);
        V::DataCopy(dst + base + 384U, a3, maskH);
    }
    for (; r < mRows; ++r) {
        const uint32_t base = static_cast<uint32_t>(r) * 128U;
        V::RegTensor<half> s0, a0;
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(s0, scaleH + r);
        V::DataCopy(a0, acc + base);
        V::Mul<half>(a0, a0, s0, maskH);
        V::Add<half>(a0, a0, bVec, maskH);
        V::DataCopy(dst + base, a0, maskH);
    }
}

// 4x row-unrolled fused Q_lo epilogue + in-register FP32 partial SumSq[0..127] -> sumSqOut[r]
__simd_vf__ inline void EpilogueQLoSumSqVF(__ubuf__ half* dst, __ubuf__ half* acc, __ubuf__ half* scaleH,
                                           __ubuf__ half* bias, __ubuf__ float* sumSqOut, uint16_t mRows)
{
    auto maskH = V::CreateMask<half>();
    auto maskF = V::CreateMask<float>();
    auto first = V::CreateMask<float, V::MaskPattern::VL1>();
    V::RegTensor<half> bVec;
    V::DataCopy(bVec, bias);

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
        V::Add<half>(a0, a0, bVec, maskH);
        V::Add<half>(a1, a1, bVec, maskH);
        V::Add<half>(a2, a2, bVec, maskH);
        V::Add<half>(a3, a3, bVec, maskH);
        V::DataCopy(dst + base, a0, maskH);
        V::DataCopy(dst + base + 128U, a1, maskH);
        V::DataCopy(dst + base + 256U, a2, maskH);
        V::DataCopy(dst + base + 384U, a3, maskH);

        V::RegTensor<float> e0, o0, e1, o1, e2, o2, e3, o3, sum0, sum1, sum2, sum3;
        V::Cast<float, half, kWidenEven>(e0, a0, maskH);
        V::Cast<float, half, kWidenOdd>(o0, a0, maskH);
        V::Cast<float, half, kWidenEven>(e1, a1, maskH);
        V::Cast<float, half, kWidenOdd>(o1, a1, maskH);
        V::Cast<float, half, kWidenEven>(e2, a2, maskH);
        V::Cast<float, half, kWidenOdd>(o2, a2, maskH);
        V::Cast<float, half, kWidenEven>(e3, a3, maskH);
        V::Cast<float, half, kWidenOdd>(o3, a3, maskH);
        V::Mul(e0, e0, e0, maskF);
        V::Mul(e1, e1, e1, maskF);
        V::Mul(e2, e2, e2, maskF);
        V::Mul(e3, e3, e3, maskF);
        V::Mula(e0, o0, o0, maskF);
        V::Mula(e1, o1, o1, maskF);
        V::Mula(e2, o2, o2, maskF);
        V::Mula(e3, o3, o3, maskF);
        V::ReduceSum(sum0, e0, maskF);
        V::ReduceSum(sum1, e1, maskF);
        V::ReduceSum(sum2, e2, maskF);
        V::ReduceSum(sum3, e3, maskF);
        V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(sumSqOut + r, sum0, first);
        V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(sumSqOut + r + 1U, sum1, first);
        V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(sumSqOut + r + 2U, sum2, first);
        V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(sumSqOut + r + 3U, sum3, first);
    }
    for (; r < mRows; ++r) {
        const uint32_t base = static_cast<uint32_t>(r) * 128U;
        V::RegTensor<half> s0, a0;
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(s0, scaleH + r);
        V::DataCopy(a0, acc + base);
        V::Mul<half>(a0, a0, s0, maskH);
        V::Add<half>(a0, a0, bVec, maskH);
        V::DataCopy(dst + base, a0, maskH);

        V::RegTensor<float> e0, o0, sum0;
        V::Cast<float, half, kWidenEven>(e0, a0, maskH);
        V::Cast<float, half, kWidenOdd>(o0, a0, maskH);
        V::Mul(e0, e0, e0, maskF);
        V::Mula(e0, o0, o0, maskF);
        V::ReduceSum(sum0, e0, maskF);
        V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(sumSqOut + r, sum0, first);
    }
}

// 4x row-unrolled fused Q_hi epilogue + complete SumSq(256) + RefineInverse + normalize Q_hi[128..255]
__simd_vf__ inline void EpilogueQHiNormVF(__ubuf__ half* dst, __ubuf__ half* acc, __ubuf__ half* scaleH,
                                          __ubuf__ half* bias, __ubuf__ float* sumSqLo, __ubuf__ float* invOut,
                                          __ubuf__ float* qScaleHi, uint16_t mRows, float eps)
{
    auto maskH = V::CreateMask<half>();
    auto maskF = V::CreateMask<float>();
    auto first = V::CreateMask<float, V::MaskPattern::VL1>();
    V::RegTensor<half> bVec;
    V::DataCopy(bVec, bias);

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
        V::Add<half>(a0, a0, bVec, maskH);
        V::Add<half>(a1, a1, bVec, maskH);
        V::Add<half>(a2, a2, bVec, maskH);
        V::Add<half>(a3, a3, bVec, maskH);
        V::DataCopy(dst + base, a0, maskH);
        V::DataCopy(dst + base + 128U, a1, maskH);
        V::DataCopy(dst + base + 256U, a2, maskH);
        V::DataCopy(dst + base + 384U, a3, maskH);

        V::RegTensor<float> e0, o0, e1, o1, e2, o2, e3, o3, sum0, sum1, sum2, sum3;
        V::Cast<float, half, kWidenEven>(e0, a0, maskH);
        V::Cast<float, half, kWidenOdd>(o0, a0, maskH);
        V::Cast<float, half, kWidenEven>(e1, a1, maskH);
        V::Cast<float, half, kWidenOdd>(o1, a1, maskH);
        V::Cast<float, half, kWidenEven>(e2, a2, maskH);
        V::Cast<float, half, kWidenOdd>(o2, a2, maskH);
        V::Cast<float, half, kWidenEven>(e3, a3, maskH);
        V::Cast<float, half, kWidenOdd>(o3, a3, maskH);
        V::Mul(e0, e0, e0, maskF);
        V::Mul(e1, e1, e1, maskF);
        V::Mul(e2, e2, e2, maskF);
        V::Mul(e3, e3, e3, maskF);
        V::Mula(e0, o0, o0, maskF);
        V::Mula(e1, o1, o1, maskF);
        V::Mula(e2, o2, o2, maskF);
        V::Mula(e3, o3, o3, maskF);
        V::ReduceSum(sum0, e0, maskF);
        V::ReduceSum(sum1, e1, maskF);
        V::ReduceSum(sum2, e2, maskF);
        V::ReduceSum(sum3, e3, maskF);
        V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(invOut + r, sum0, first);
        V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(invOut + r + 1U, sum1, first);
        V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(invOut + r + 2U, sum2, first);
        V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(invOut + r + 3U, sum3, first);
    }
    for (; r < mRows; ++r) {
        const uint32_t base = static_cast<uint32_t>(r) * 128U;
        V::RegTensor<half> s0, a0;
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(s0, scaleH + r);
        V::DataCopy(a0, acc + base);
        V::Mul<half>(a0, a0, s0, maskH);
        V::Add<half>(a0, a0, bVec, maskH);
        V::DataCopy(dst + base, a0, maskH);

        V::RegTensor<float> e0, o0, sum0;
        V::Cast<float, half, kWidenEven>(e0, a0, maskH);
        V::Cast<float, half, kWidenOdd>(o0, a0, maskH);
        V::Mul(e0, e0, e0, maskF);
        V::Mula(e0, o0, o0, maskF);
        V::ReduceSum(sum0, e0, maskF);
        V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(invOut + r, sum0, first);
    }

    V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();

    {
        uint32_t cnt0 = (mRows > 64U) ? 64U : static_cast<uint32_t>(mRows);
        auto m0 = V::UpdateMask<float>(cnt0);
        V::RegTensor<float> sLo, sHi, ones, inv;
        V::DataCopy(sLo, sumSqLo);
        V::DataCopy(sHi, invOut);
        V::Add(sHi, sHi, sLo, m0);
        V::Muls(sHi, sHi, 1.0f / static_cast<float>(kHeadDim), m0);
        V::Adds(sHi, sHi, eps, m0);
        V::Duplicate(ones, 1.0f, m0);
        RefineInverse(inv, sHi, ones, m0);
        V::DataCopy(invOut, inv, m0);
    }
    if (mRows > 64U) {
        uint32_t cnt1 = static_cast<uint32_t>(mRows) - 64U;
        auto m1 = V::UpdateMask<float>(cnt1);
        V::RegTensor<float> sLo, sHi, ones, inv;
        V::DataCopy(sLo, sumSqLo + 64U);
        V::DataCopy(sHi, invOut + 64U);
        V::Add(sHi, sHi, sLo, m1);
        V::Muls(sHi, sHi, 1.0f / static_cast<float>(kHeadDim), m1);
        V::Adds(sHi, sHi, eps, m1);
        V::Duplicate(ones, 1.0f, m1);
        RefineInverse(inv, sHi, ones, m1);
        V::DataCopy(invOut + 64U, inv, m1);
    }

    V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();

    // Pass 3: 4x row-unrolled normalize Q_hi [128..255] in-place
    V::RegTensor<float> qs2, qs3;
    V::DataCopy(qs2, qScaleHi);
    V::DataCopy(qs3, qScaleHi + kLanes);
    r = 0U;
    for (; r + 4U <= mRows; r += 4U) {
        __ubuf__ half* row0 = dst + static_cast<uint32_t>(r) * 128U;
        __ubuf__ half* row1 = row0 + 128U;
        __ubuf__ half* row2 = row0 + 256U;
        __ubuf__ half* row3 = row0 + 384U;
        V::RegTensor<float> b0, b1, b2, b3, d0a, d0b, d1a, d1b, d2a, d2b, d3a, d3b;
        V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(b0, invOut + r);
        V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(b1, invOut + r + 1U);
        V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(b2, invOut + r + 2U);
        V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(b3, invOut + r + 3U);
        Load(d0a, row0, maskF);
        Load(d0b, row0 + kLanes, maskF);
        Load(d1a, row1, maskF);
        Load(d1b, row1 + kLanes, maskF);
        Load(d2a, row2, maskF);
        Load(d2b, row2 + kLanes, maskF);
        Load(d3a, row3, maskF);
        Load(d3b, row3 + kLanes, maskF);
        V::Mul(d0a, d0a, b0, maskF);
        V::Mul(d0b, d0b, b0, maskF);
        V::Mul(d1a, d1a, b1, maskF);
        V::Mul(d1b, d1b, b1, maskF);
        V::Mul(d2a, d2a, b2, maskF);
        V::Mul(d2b, d2b, b2, maskF);
        V::Mul(d3a, d3a, b3, maskF);
        V::Mul(d3b, d3b, b3, maskF);
        V::Mul(d0a, d0a, qs2, maskF);
        V::Mul(d0b, d0b, qs3, maskF);
        V::Mul(d1a, d1a, qs2, maskF);
        V::Mul(d1b, d1b, qs3, maskF);
        V::Mul(d2a, d2a, qs2, maskF);
        V::Mul(d2b, d2b, qs3, maskF);
        V::Mul(d3a, d3a, qs2, maskF);
        V::Mul(d3b, d3b, qs3, maskF);
        Store(row0, d0a, maskF);
        Store(row0 + kLanes, d0b, maskF);
        Store(row1, d1a, maskF);
        Store(row1 + kLanes, d1b, maskF);
        Store(row2, d2a, maskF);
        Store(row2 + kLanes, d2b, maskF);
        Store(row3, d3a, maskF);
        Store(row3 + kLanes, d3b, maskF);
    }
    for (; r < mRows; ++r) {
        __ubuf__ half* row0 = dst + static_cast<uint32_t>(r) * 128U;
        V::RegTensor<float> b0, d0a, d0b;
        V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(b0, invOut + r);
        Load(d0a, row0, maskF);
        Load(d0b, row0 + kLanes, maskF);
        V::Mul(d0a, d0a, b0, maskF);
        V::Mul(d0b, d0b, b0, maskF);
        V::Mul(d0a, d0a, qs2, maskF);
        V::Mul(d0b, d0b, qs3, maskF);
        Store(row0, d0a, maskF);
        Store(row0 + kLanes, d0b, maskF);
    }
}

// 2x row-unrolled deferred Q_lo [0..127] Norm + 64-dim RoPE on <= 8 rows (~90 cyc)
__simd_vf__ inline void NormRopeHalf0VF(__ubuf__ half* dst, __ubuf__ half* ropeBase, __ubuf__ float* invPtr,
                                        __ubuf__ float* qScaleLo, uint16_t mRows)
{
    auto maskF = V::CreateMask<float>();
    auto m32 = V::CreateMask<float, V::MaskPattern::VL32>();
    V::RegTensor<float> qs0Lo, qs0Hi, qs1;
    V::DataCopy(qs0Lo, qScaleLo);
    V::DataCopy(qs0Hi, qScaleLo + kHalfRotary);
    V::DataCopy(qs1, qScaleLo + kLanes);

    uint16_t r = 0U;
    for (; r + 2U <= mRows; r += 2U) {
        __ubuf__ half* row0 = dst + static_cast<uint32_t>(r) * 128U;
        __ubuf__ half* row1 = row0 + 128U;
        __ubuf__ half* rp0 = ropeBase + static_cast<uint32_t>(r) * (2U * kRotaryWidth);
        __ubuf__ half* rp1 = rp0 + (2U * kRotaryWidth);

        V::RegTensor<float> bc0, bc1, a0, b0, a1, b1;
        V::RegTensor<float> c00, s00, c01, s01, c10, s10, c11, s11;
        V::RegTensor<float> p0, q0, p1, q1, d0, d1;
        V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(bc0, invPtr + r);
        V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(bc1, invPtr + r + 1U);

        Load(a0, row0, m32);
        Load(b0, row0 + kHalfRotary, m32);
        Load(a1, row1, m32);
        Load(b1, row1 + kHalfRotary, m32);
        Load(c00, rp0, m32);
        Load(s00, rp0 + kRotaryWidth, m32);
        Load(c01, rp0 + kHalfRotary, m32);
        Load(s01, rp0 + kRotaryWidth + kHalfRotary, m32);
        Load(c10, rp1, m32);
        Load(s10, rp1 + kRotaryWidth, m32);
        Load(c11, rp1 + kHalfRotary, m32);
        Load(s11, rp1 + kRotaryWidth + kHalfRotary, m32);

        V::Mul(a0, a0, bc0, m32);
        V::Mul(b0, b0, bc0, m32);
        V::Mul(a1, a1, bc1, m32);
        V::Mul(b1, b1, bc1, m32);
        V::Mul(a0, a0, qs0Lo, m32);
        V::Mul(b0, b0, qs0Hi, m32);
        V::Mul(a1, a1, qs0Lo, m32);
        V::Mul(b1, b1, qs0Hi, m32);
        RoundHalf(a0, m32);
        RoundHalf(b0, m32);
        RoundHalf(a1, m32);
        RoundHalf(b1, m32);

        V::Mul(p0, a0, c00, m32);
        V::Mul(q0, b0, s00, m32);
        V::Mul(p1, a1, c10, m32);
        V::Mul(q1, b1, s10, m32);
        RoundHalf(p0, m32);
        RoundHalf(q0, m32);
        RoundHalf(p1, m32);
        RoundHalf(q1, m32);
        V::Sub(p0, p0, q0, m32);
        V::Sub(p1, p1, q1, m32);
        Store(row0, p0, m32);
        Store(row1, p1, m32);

        V::Mul(p0, b0, c01, m32);
        V::Mul(q0, a0, s01, m32);
        V::Mul(p1, b1, c11, m32);
        V::Mul(q1, a1, s11, m32);
        RoundHalf(p0, m32);
        RoundHalf(q0, m32);
        RoundHalf(p1, m32);
        RoundHalf(q1, m32);
        V::Add(p0, p0, q0, m32);
        V::Add(p1, p1, q1, m32);
        Store(row0 + kHalfRotary, p0, m32);
        Store(row1 + kHalfRotary, p1, m32);

        Load(d0, row0 + kLanes, maskF);
        Load(d1, row1 + kLanes, maskF);
        V::Mul(d0, d0, bc0, maskF);
        V::Mul(d1, d1, bc1, maskF);
        V::Mul(d0, d0, qs1, maskF);
        V::Mul(d1, d1, qs1, maskF);
        Store(row0 + kLanes, d0, maskF);
        Store(row1 + kLanes, d1, maskF);
    }
    for (; r < mRows; ++r) {
        __ubuf__ half* row = dst + static_cast<uint32_t>(r) * 128U;
        __ubuf__ half* rope = ropeBase + static_cast<uint32_t>(r) * (2U * kRotaryWidth);
        V::RegTensor<float> c0, s0, c1, s1, d, a, b, p, q, bcast;
        V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(bcast, invPtr + r);
        Load(c0, rope, m32);
        Load(s0, rope + kRotaryWidth, m32);
        Load(c1, rope + kHalfRotary, m32);
        Load(s1, rope + kRotaryWidth + kHalfRotary, m32);
        Load(a, row, m32);
        Load(b, row + kHalfRotary, m32);
        V::Mul(a, a, bcast, m32);
        V::Mul(b, b, bcast, m32);
        V::Mul(a, a, qs0Lo, m32);
        V::Mul(b, b, qs0Hi, m32);
        RoundHalf(a, m32);
        RoundHalf(b, m32);
        V::Mul(p, a, c0, m32);
        V::Mul(q, b, s0, m32);
        RoundHalf(p, m32);
        RoundHalf(q, m32);
        V::Sub(p, p, q, m32);
        Store(row, p, m32);
        V::Mul(p, b, c1, m32);
        V::Mul(q, a, s1, m32);
        RoundHalf(p, m32);
        RoundHalf(q, m32);
        V::Add(p, p, q, m32);
        Store(row + kHalfRotary, p, m32);
        Load(d, row + kLanes, maskF);
        V::Mul(p, d, bcast, maskF);
        V::Mul(p, p, qs1, maskF);
        Store(row + kLanes, p, maskF);
    }
}

struct TileCtx {
    uint32_t m0;
    uint32_t mAct;
    uint32_t n1t;
    uint32_t mFrac;
};

struct PendingUbOut {
    bool active;
    bool isQ;
    uint32_t m0;
    uint32_t colOut;
    uint32_t mAct;
    uint32_t rowOff;
};
} // namespace

class W4a8QsaQGateNormRopeKernel {
public:
    __aicore__ W4a8QsaQGateNormRopeKernel() = default;

    __aicore__ inline void Init(GM_ADDR xAddr, GM_ADDR x2Addr, GM_ADDR biasAddr, GM_ADDR x1ScaleAddr,
                                GM_ADDR x2ScaleAddr, GM_ADDR rotaryAddr, GM_ADDR qGainAddr, GM_ADDR queryAddr,
                                GM_ADDR gateAddr, uint32_t m, uint32_t liveRows, float eps)
    {
        m_ = m;
        liveRows_ = MinU(liveRows, m);
        eps_ = eps;

        x1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(xAddr), static_cast<uint64_t>(m_) * kK);
        x2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(x2Addr),
                              static_cast<uint64_t>(kK / kBFracK) * kN1Total * kInt32PerBFrac);
        biasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(biasAddr), kN);
        x1ScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x1ScaleAddr), m_);
        x2ScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(x2ScaleAddr),
                                   static_cast<uint64_t>(kGroups) * kN);
        rotaryGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(rotaryAddr),
                                  static_cast<uint64_t>(m_) * (2U * kRotaryWidth));
        qGainGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qGainAddr), kHeadDim);
        queryGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(queryAddr), static_cast<uint64_t>(m_) * kQueryWidth);
        gateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gateAddr), static_cast<uint64_t>(m_) * kQueryWidth);

        constexpr uint32_t kL1CapBytes = 1024U * 1024U;
        constexpr uint32_t kL0ACapBytes = 64U * 1024U;
        constexpr uint32_t kL0BCapBytes = 64U * 1024U;
        constexpr uint32_t kL0CCapBytes = 128U * 1024U;
        constexpr uint32_t kUbCapBytes = 128U * 1024U;
        static_assert(kMSuperSubs * kASubBytes + kNBanks * kBBankBytes + kNBanks * kSBankElems * sizeof(uint64_t) +
                              (kMSuperSubs + 4U) * kTileElems * sizeof(half) +
                              kMSuperRows * (2U * kRotaryWidth) * sizeof(half) <=
                          kL1CapBytes,
                      "W4a8QsaQGateNormRope L1 overflow");
        static_assert(2U * kAL0SlotBytes <= kL0ACapBytes, "W4a8QsaQGateNormRope L0A overflow");
        static_assert(2U * kBL0SlotBytes <= kL0BCapBytes, "W4a8QsaQGateNormRope L0B overflow");
        static_assert(2U * kTileElems * sizeof(int32_t) <= kL0CCapBytes, "W4a8QsaQGateNormRope L0C overflow");
        static_assert(4U * kTileElems * sizeof(half) + 2U * (kQLoChunkRows * kTN) * sizeof(half) +
                              2U * (kQLoChunkRows * 2U * kRotaryWidth) * sizeof(half) + kHeadDim * sizeof(float) +
                              3U * kMSuperRows * sizeof(float) + kMSuperRows * sizeof(half) +
                              (2U * kTN) * sizeof(half) <=
                          kUbCapBytes,
                      "W4a8QsaQGateNormRope UB overflow");

        // L1: 640(A) + 144(4-bank B+S) + 80(qHalf0L1) + 80(ropeL1) + 80(4-bank partialL1) = 1024 KiB <= 1024 KiB!
        aBufL1_ = l1_.Alloc<TPosition::A1, int8_t>(kMSuperSubs * kASubBytes);
        bBufL1I32_ = l1_.Alloc<TPosition::B1, int32_t>((kNBanks * kBBankBytes) / sizeof(int32_t));
        bBufL1_ = bBufL1I32_.ReinterpretCast<int8_t>();
        sBufL1U64_ = l1_.Alloc<TPosition::B1, uint64_t>(kNBanks * kSBankElems);
        qHalf0L1_ = l1_.Alloc<TPosition::B1, half>(kMSuperSubs * kTileElems);
        ropeL1_ = l1_.Alloc<TPosition::B1, half>(kMSuperRows * (2U * kRotaryWidth));
        partialL1_ = l1_.Alloc<TPosition::B1, half>(4U * kTileElems);

        // L0A: 20 KiB, L0B: 16 KiB, L0C: 80 KiB <= 128 KiB
        aBufL0_ = l0a_.Alloc<TPosition::A2, int8_t>(2U * kAL0SlotBytes);
        bBufL0_ = l0b_.Alloc<TPosition::B2, int8_t>(2U * kBL0SlotBytes);
        cBufL0_ = l0c_.Alloc<TPosition::CO1, int32_t>(2U * kTileElems);

        // UB: 40(acc0/1) + 40(out0/1) + 4(2x2K qLoChunk) + 4(2x2K ropeChunk) + 5.875(aux) = 93.875 KiB <= 118 KiB!
        acc0Ub_ = ub_.Alloc<TPosition::VECCALC, half>(kTileElems);
        acc1Ub_ = ub_.Alloc<TPosition::VECCALC, half>(kTileElems);
        out0Ub_ = ub_.Alloc<TPosition::VECCALC, half>(kTileElems);
        out1Ub_ = ub_.Alloc<TPosition::VECCALC, half>(kTileElems);
        qLoChunkUb_[0] = ub_.Alloc<TPosition::VECCALC, half>(kQLoChunkRows * kTN);
        qLoChunkUb_[1] = ub_.Alloc<TPosition::VECCALC, half>(kQLoChunkRows * kTN);
        ropeChunkUb_[0] = ub_.Alloc<TPosition::VECCALC, half>(kQLoChunkRows * (2U * kRotaryWidth));
        ropeChunkUb_[1] = ub_.Alloc<TPosition::VECCALC, half>(kQLoChunkRows * (2U * kRotaryWidth));
        qScaleF32_ = ub_.Alloc<TPosition::VECCALC, float>(kHeadDim);
        x1ScaleUb_ = ub_.Alloc<TPosition::VECCALC, float>(kMSuperRows);
        x1ScaleH_ = ub_.Alloc<TPosition::VECCALC, half>(kMSuperRows);
        biasUb_ = ub_.Alloc<TPosition::VECCALC, half>(2U * kTN);
        sumSqLoUb_ = ub_.Alloc<TPosition::VECCALC, float>(kMSuperRows);
        invUb_ = ub_.Alloc<TPosition::VECCALC, float>(kMSuperRows);
    }

    __aicore__ inline void Process()
    {
        set_loop3_para(1);
        fbuf_ = AscendCUtils::GetTemporaryFbBufferAddr<uint64_t>(0, 2U * kTN);
        fpcSlot0_ = (reinterpret_cast<uint64_t>(fbuf_) >> 7U) << 8U;
        fpcSlot1_ = (reinterpret_cast<uint64_t>(fbuf_ + kTN) >> 7U) << 8U;
        set_fpc(fpcSlot0_);
        PipeBarrier<PIPE_FIX>();

        // Preload q_gain + 1.0f into qScaleF32_ ONCE.
        DataCopy(out0Ub_, qGainGm_, kHeadDim);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        PreloadGainPlusOne256(qScaleF32_, out0Ub_);
        PipeBarrier<PIPE_V>();

        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);

        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4); // x1Scale
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5); // bias0
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6); // bias1

        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); // acc0Ub_ ready for FIX at g=15
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1); // acc1Ub_ ready for FIX at g=15

        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID2);
        set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID3);

        pendOut_[0] = {false, false, 0U, 0U, 0U, 0U};
        pendOut_[1] = {false, false, 0U, 0U, 0U, 0U};
        outNeedVToMte3_[0] = false;
        outNeedVToMte3_[1] = false;
        outWaitMte3_[0] = false;
        outWaitMte3_[1] = false;

        qLoReadySubs_ = 0U;
        qLoSub_ = 0U;
        qLoRowInSub_ = 0U;
        qLoHasInflight_ = false;
        qLoInflightSlot_ = 0U;
        qLoWaitMte3_[0] = false;
        qLoWaitMte3_[1] = false;
        qLoL1Mte3ToMte1Pending_ = false;
        qLoL1Mte1ToMte3Pending_ = false;

        auto* acc0Ptr = reinterpret_cast<__ubuf__ half*>(acc0Ub_.GetPhyAddr());
        auto* acc1Ptr = reinterpret_cast<__ubuf__ half*>(acc1Ub_.GetPhyAddr());
        auto* out0Ptr = reinterpret_cast<__ubuf__ half*>(out0Ub_.GetPhyAddr());
        auto* out1Ptr = reinterpret_cast<__ubuf__ half*>(out1Ub_.GetPhyAddr());
        auto* qScalePtr = reinterpret_cast<__ubuf__ float*>(qScaleF32_.GetPhyAddr());
        auto* sumSqBasePtr = reinterpret_cast<__ubuf__ float*>(sumSqLoUb_.GetPhyAddr());
        auto* invBasePtr = reinterpret_cast<__ubuf__ float*>(invUb_.GetPhyAddr());

        const uint32_t mTiles = CeilDivU(liveRows_, kTM);
        for (uint32_t mt0 = 0U; mt0 < mTiles; mt0 += kMSuperSubs) {
            const uint32_t superIdx = mt0 / kMSuperSubs;
            const bool reverse = (superIdx & 1U) != 0U;
            const uint32_t subCount = MinU(kMSuperSubs, mTiles - mt0);
            const uint32_t m0Base = mt0 * kTM;

            // Ensure prior superblock's Q_lo drain finished before reusing ropeL1_/ctxs_/invUb_!
            FlushQLoDrain();

            if (superIdx > 0U) {
                set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
                wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
            }

            uint32_t totalRows = 0U;
            for (uint32_t sub = 0U; sub < subCount; ++sub) {
                ctxs_[sub] = MakeTileCtx((mt0 + sub) * kTM);
                totalRows += ctxs_[sub].mAct;
            }
            curSubCount_ = subCount;
            LoadX1Scales(m0Base, totalRows);

            auto panelOf = [&](uint32_t step) __aicore__ -> uint32_t {
                const uint32_t headIdx = step >> 2U;
                const uint32_t h = reverse ? (kQueryHeads - 1U - headIdx) : headIdx;
                return (h << 2U) | (step & 3U);
            };

            // Full-K 2-stage A + ropeL1_ startup FIFO!
            const uint32_t firstBatch = MinU(2U, subCount);
            for (uint32_t sub = 0U; sub < firstBatch; ++sub) {
                LoadX1ToL1(aBufL1_[sub * kASubBytes], ctxs_[sub].m0, 0U, ctxs_[sub].mAct, kK, ctxs_[sub].mFrac);
            }
            // Load ALL totalRows of rotary embeddings ONCE into ropeL1_ (<= 80 KiB, 16x less rope DDR!)
            DataCopy(ropeL1_, rotaryGm_[static_cast<uint64_t>(m0Base) * (2U * kRotaryWidth)],
                     totalRows * (2U * kRotaryWidth));
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
            LoadBBank(0U, panelOf(0U), 0U);
            LoadBiasSlot(0U, panelOf(0U) * kTN);
            LoadBBank(1U, panelOf(0U), 1U);
            LoadBBank(2U, panelOf(0U), 2U);
            LoadBBank(3U, panelOf(0U), 3U);
            LoadBiasSlot(1U, panelOf(1U) * kTN);
            if (subCount > 2U) {
                for (uint32_t sub = 2U; sub < subCount; ++sub) {
                    LoadX1ToL1(aBufL1_[sub * kASubBytes], ctxs_[sub].m0, 0U, ctxs_[sub].mAct, kK, ctxs_[sub].mFrac);
                }
                set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
            }

            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

            for (uint32_t step = 0U; step < kTotalPanels; ++step) {
                const uint32_t panel = panelOf(step);
                const uint32_t pKind = step & 3U; // 0=Q_lo, 1=Q_hi, 2=Gate_lo, 3=Gate_hi
                const uint32_t h = panel >> 2U;
                const uint32_t headCol = h * kHeadDim;
                const uint32_t bBaseIdx = kBanksPerPanel * step;
                const uint32_t bank0 = bBaseIdx & 3U;
                const uint32_t bSlotBias = step & 1U;
                const uint32_t biasUbOff = (bSlotBias == 0U) ? 0U : kTN;

                if (pKind == 0U) {
                    FlushQLoDrain();
                    if (qLoL1Mte1ToMte3Pending_) {
                        wait_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID7);
                        qLoL1Mte1ToMte3Pending_ = false;
                    }
                }

                WaitBank<PIPE_MTE2, PIPE_MTE1>(bank0);
                WaitBank<PIPE_MTE2, PIPE_FIX>(bank0);

                for (uint32_t sub = 0U; sub < subCount; sub += 2U) {
                    if ((step == 0U) && (sub == 2U)) {
                        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
                    }
                    const bool isFirstPair = (sub == 0U);
                    const bool isPaired = (sub + 1U < subCount);
                    const bool isLastPair = (sub + (isPaired ? 2U : 1U) == subCount);

                    if (isPaired) {
                        const TileCtx& ctx0 = ctxs_[sub];
                        const TileCtx& ctx1 = ctxs_[sub + 1U];
                        const uint32_t aBase0 = sub * kASubBytes;
                        const uint32_t aBase1 = (sub + 1U) * kASubBytes;
                        const uint32_t x1sOff0 = sub * kTM;
                        const uint32_t x1sOff1 = (sub + 1U) * kTM;

                        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                        LoadL1ToL0A(0U, aBase0, ctx0.n1t, ctx0.mFrac);
                        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
                        LoadL1ToL0B(0U, bank0 * kBBankBytes);
                        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
                        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                        LoadL1ToL0A(1U, aBase1, ctx1.n1t, ctx1.mFrac);
                        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

#pragma clang loop unroll(disable)
                        for (uint32_t g = 0U; g < kGroups; ++g) {
                            const uint32_t bSlot = g & 1U;
                            const uint32_t nextBSlot = bSlot ^ 1U;
                            const uint32_t bInP = g >> 2U;
                            const uint32_t gInB = g & 3U;
                            const uint32_t curIdx = bBaseIdx + bInP;
                            const uint32_t curBank = curIdx & 3U;

                            // --- sub0 MMAD ---
                            wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                            Wait23<PIPE_MTE1, PIPE_M>(bSlot);
                            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                            EmitMmad(0U, bSlot, 0U, ctx0.mFrac);
                            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                            set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);

                            if (g + 1U < kGroups) {
                                const uint32_t ng = g + 1U;
                                const uint32_t nbInP = ng >> 2U;
                                const uint32_t ngInB = ng & 3U;
                                const uint32_t nBank = (bBaseIdx + nbInP) & 3U;
                                if (isFirstPair && (ngInB == 0U)) {
                                    WaitBank<PIPE_MTE2, PIPE_MTE1>(nBank);
                                }
                                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                                LoadL1ToL0A(0U, aBase0 + ng * kGroupK * ctx0.mFrac, ctx0.n1t, ctx0.mFrac);
                                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                                Wait23<PIPE_M, PIPE_MTE1>(nextBSlot);
                                LoadL1ToL0B(nextBSlot, nBank * kBBankBytes + ngInB * kJPerGroup * kTCol * kBFracBytes);
                                Set23<PIPE_MTE1, PIPE_M>(nextBSlot);
                            }

                            if (isLastPair && (gInB == 3U)) {
                                SetBank<PIPE_MTE1, PIPE_MTE2>(curBank);
                            }

                            // --- sub0 FIX (hardware L1 accumulation g=0..14, UB write g=15!) ---
                            if (isFirstPair && (gInB == 0U) && (bInP > 0U)) {
                                WaitBank<PIPE_MTE2, PIPE_FIX>(curBank);
                            }
                            if ((g & 1U) == 0U) {
                                LoadFbuf16Bursts(curBank * kSBankElems + gInB * kTN);
                            } else {
                                set_fpc(fpcSlot1_);
                            }
                            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                            AccumulateGroup<0U>(g, ctx0.mAct, ctx0.mFrac, acc0Ptr);

                            // --- sub1 MMAD (reuses L0B[bSlot]!) ---
                            wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
                            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
                            EmitMmad(1U, bSlot, 1U, ctx1.mFrac);
                            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                            Set23<PIPE_M, PIPE_MTE1>(bSlot);
                            set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);

                            if (g + 1U < kGroups) {
                                const uint32_t ng = g + 1U;
                                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                                LoadL1ToL0A(1U, aBase1 + ng * kGroupK * ctx1.mFrac, ctx1.n1t, ctx1.mFrac);
                                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
                            }

                            // --- sub1 FIX (ZERO MOV_L1_TO_FB!) ---
                            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
                            AccumulateGroup<1U>(g, ctx1.mAct, ctx1.mFrac, acc1Ptr);

                            if (isLastPair && (gInB == 3U)) {
                                SetBank<PIPE_FIX, PIPE_MTE2>(curBank);
                                const uint32_t ni = curIdx + kNBanks;
                                if (ni < kTotalBanks) {
                                    LoadBBank(curBank, panelOf(ni >> 2U), ni & 3U);
                                }
                            }

                            // ZERO AddAcc during g=0..14 -> 100% free PIPE_V for Q_lo NormRope + direct UB->GM out
                            // drain!
                            if (g < kGroups - 1U) {
                                if (pendOut_[0].active || pendOut_[1].active) {
                                    StepPendingOut();
                                }
                                if ((qLoSub_ < qLoReadySubs_) || qLoHasInflight_) {
                                    StepQLoDrain();
                                }
                            } else {
                                wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
                                if (isFirstPair) {
                                    Wait56<PIPE_MTE2, PIPE_V>(bSlotBias);
                                }
                                FlushPendingOutSlot(0U);
                                RunSubEpilogue(pKind, out0Ptr, acc0Ptr, ctx0.mAct, x1sOff0, biasUbOff,
                                               sumSqBasePtr + x1sOff0, invBasePtr + x1sOff0, qScalePtr + kTN);
                                set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                                if (pKind == 0U) {
                                    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                                    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                                    copy_ubuf_to_cbuf(
                                        reinterpret_cast<__cbuf__ void*>(qHalf0L1_[sub * kTileElems].GetPhyAddr()),
                                        reinterpret_cast<__ubuf__ void*>(out0Ub_.GetPhyAddr()), 0, 1,
                                        static_cast<uint16_t>((ctx0.mAct * kTN * sizeof(half)) / 32U), 0, 0);
                                    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                                    outWaitMte3_[0] = true;
                                } else {
                                    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                                    outNeedVToMte3_[0] = true;
                                    pendOut_[0] = {true,      (pKind == 1U),
                                                   ctx0.m0,   (pKind == 2U) ? headCol : (headCol + kTN),
                                                   ctx0.mAct, 0U};
                                }
                            }
                        }

                        // sub1 epilogue -> out1Ub_ (direct paced UB->GM drain; acc1Ub_ freed immediately!)
                        wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
                        FlushPendingOutSlot(1U);
                        RunSubEpilogue(pKind, out1Ptr, acc1Ptr, ctx1.mAct, x1sOff1, biasUbOff, sumSqBasePtr + x1sOff1,
                                       invBasePtr + x1sOff1, qScalePtr + kTN);
                        if (isLastPair) {
                            Set56<PIPE_V, PIPE_MTE2>(bSlotBias);
                            if (step + 2U < kTotalPanels) {
                                LoadBiasSlot(bSlotBias, panelOf(step + 2U) * kTN);
                            }
                        }
                        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                        if (pKind == 0U) {
                            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
                            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
                            copy_ubuf_to_cbuf(
                                reinterpret_cast<__cbuf__ void*>(qHalf0L1_[(sub + 1U) * kTileElems].GetPhyAddr()),
                                reinterpret_cast<__ubuf__ void*>(out1Ub_.GetPhyAddr()), 0, 1,
                                static_cast<uint16_t>((ctx1.mAct * kTN * sizeof(half)) / 32U), 0, 0);
                            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
                            outWaitMte3_[1] = true;
                        } else {
                            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
                            outNeedVToMte3_[1] = true;
                            pendOut_[1] = {
                                true, (pKind == 1U), ctx1.m0, (pKind == 2U) ? headCol : (headCol + kTN), ctx1.mAct, 0U};
                        }
                    } else {
                        // Lone trailing odd sub-tile (subCount == 1 or 3)
                        const TileCtx& ctx = ctxs_[sub];
                        const uint32_t aBase = sub * kASubBytes;
                        const uint32_t x1sOff = sub * kTM;

                        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                        LoadL1ToL0A(0U, aBase, ctx.n1t, ctx.mFrac);
                        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
                        LoadL1ToL0B(0U, bank0 * kBBankBytes);
                        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);

#pragma clang loop unroll(disable)
                        for (uint32_t g = 0U; g < kGroups; ++g) {
                            const uint32_t slot = g & 1U;
                            const uint32_t nextSlot = slot ^ 1U;
                            const uint32_t bInP = g >> 2U;
                            const uint32_t gInB = g & 3U;
                            const uint32_t curIdx = bBaseIdx + bInP;
                            const uint32_t curBank = curIdx & 3U;

                            Wait01<PIPE_MTE1, PIPE_M>(slot);
                            Wait23<PIPE_MTE1, PIPE_M>(slot);
                            Wait01<PIPE_FIX, PIPE_M>(slot);
                            EmitMmad(slot, slot, slot, ctx.mFrac);
                            Set01<PIPE_M, PIPE_MTE1>(slot);
                            Set23<PIPE_M, PIPE_MTE1>(slot);
                            Set01<PIPE_M, PIPE_FIX>(slot);

                            if (g + 1U < kGroups) {
                                const uint32_t ng = g + 1U;
                                const uint32_t nbInP = ng >> 2U;
                                const uint32_t ngInB = ng & 3U;
                                const uint32_t nBank = (bBaseIdx + nbInP) & 3U;
                                if (isFirstPair && (ngInB == 0U)) {
                                    WaitBank<PIPE_MTE2, PIPE_MTE1>(nBank);
                                }
                                Wait01<PIPE_M, PIPE_MTE1>(nextSlot);
                                LoadL1ToL0A(nextSlot, aBase + ng * kGroupK * ctx.mFrac, ctx.n1t, ctx.mFrac);
                                Set01<PIPE_MTE1, PIPE_M>(nextSlot);
                                Wait23<PIPE_M, PIPE_MTE1>(nextSlot);
                                LoadL1ToL0B(nextSlot, nBank * kBBankBytes + ngInB * kJPerGroup * kTCol * kBFracBytes);
                                Set23<PIPE_MTE1, PIPE_M>(nextSlot);
                            }

                            if (gInB == 3U) {
                                SetBank<PIPE_MTE1, PIPE_MTE2>(curBank);
                            }

                            if (isFirstPair && (gInB == 0U) && (bInP > 0U)) {
                                WaitBank<PIPE_MTE2, PIPE_FIX>(curBank);
                            }
                            if ((g & 1U) == 0U) {
                                LoadFbuf16Bursts(curBank * kSBankElems + gInB * kTN);
                            } else {
                                set_fpc(fpcSlot1_);
                            }
                            Wait01<PIPE_M, PIPE_FIX>(slot);
                            AccumulateSingle(g, slot, ctx.mAct, ctx.mFrac, acc0Ptr);

                            if (gInB == 3U) {
                                SetBank<PIPE_FIX, PIPE_MTE2>(curBank);
                                const uint32_t ni = curIdx + kNBanks;
                                if (ni < kTotalBanks) {
                                    LoadBBank(curBank, panelOf(ni >> 2U), ni & 3U);
                                }
                            }

                            if (g < kGroups - 1U) {
                                if (pendOut_[0].active || pendOut_[1].active) {
                                    StepPendingOut();
                                }
                                if ((qLoSub_ < qLoReadySubs_) || qLoHasInflight_) {
                                    StepQLoDrain();
                                }
                            }
                        }

                        wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
                        if (isFirstPair) {
                            Wait56<PIPE_MTE2, PIPE_V>(bSlotBias);
                        }
                        FlushPendingOutSlot(0U);
                        RunSubEpilogue(pKind, out0Ptr, acc0Ptr, ctx.mAct, x1sOff, biasUbOff, sumSqBasePtr + x1sOff,
                                       invBasePtr + x1sOff, qScalePtr + kTN);
                        Set56<PIPE_V, PIPE_MTE2>(bSlotBias);
                        if (step + 2U < kTotalPanels) {
                            LoadBiasSlot(bSlotBias, panelOf(step + 2U) * kTN);
                        }
                        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                        if (pKind == 0U) {
                            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                            copy_ubuf_to_cbuf(
                                reinterpret_cast<__cbuf__ void*>(qHalf0L1_[sub * kTileElems].GetPhyAddr()),
                                reinterpret_cast<__ubuf__ void*>(out0Ub_.GetPhyAddr()), 0, 1,
                                static_cast<uint16_t>((ctx.mAct * kTN * sizeof(half)) / 32U), 0, 0);
                            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                            outWaitMte3_[0] = true;
                        } else {
                            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                            outNeedVToMte3_[0] = true;
                            pendOut_[0] = {
                                true, (pKind == 1U), ctx.m0, (pKind == 2U) ? headCol : (headCol + kTN), ctx.mAct, 0U};
                        }
                    }

                    // As soon as Q_hi pair 0 (sub 0..1) computes invUb_[0..159], unlock Q_lo drain for sub 0..1!
                    if ((pKind == 1U) && isFirstPair) {
                        qLoHeadCol_ = headCol;
                        qLoSub_ = 0U;
                        qLoRowInSub_ = 0U;
                        qLoReadySubs_ = isPaired ? 2U : 1U;
                    }
                }

                if (pKind == 0U) {
                    set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);
                    qLoL1Mte3ToMte1Pending_ = true;
                } else if (pKind == 1U) {
                    qLoReadySubs_ = curSubCount_;
                }
            }

            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
        }

        FlushAllPendingOut();
        FlushQLoDrain();
        for (uint32_t s = 0U; s < 2U; ++s) {
            if (qLoWaitMte3_[s]) {
                Wait23<PIPE_MTE3, PIPE_MTE1>(s);
                qLoWaitMte3_[s] = false;
            }
        }
        if (qLoL1Mte1ToMte3Pending_) {
            wait_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID7);
            qLoL1Mte1ToMte3Pending_ = false;
        }

        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);

        PipeBarrier<PIPE_MTE3>();
        PipeBarrier<PIPE_FIX>();
        AscendCUtils::FreeTemporaryFbBuffer<uint64_t>(fbuf_);
    }

private:
    __aicore__ inline TileCtx MakeTileCtx(uint32_t m0) const
    {
        TileCtx ctx{};
        ctx.m0 = m0;
        ctx.mAct = MinU(kTM, liveRows_ - m0);
        ctx.n1t = CeilDivU(ctx.mAct, kAFracM);
        ctx.mFrac = ctx.n1t * kAFracM;
        return ctx;
    }

    // Direct paced 16-row UB (out0Ub_/out1Ub_) -> GM drain: ZERO MTE1 traffic, ZERO PIPE_V, ZERO outL1!
    __aicore__ inline void StepPendingOutSlot(uint32_t pick)
    {
        PendingUbOut& p = pendOut_[pick];
        if (!p.active) {
            return;
        }
        if (outNeedVToMte3_[pick]) {
            Wait01<PIPE_V, PIPE_MTE3>(pick);
            outNeedVToMte3_[pick] = false;
        }
        const uint32_t cnt = MinU(kOutChunkRows, p.mAct - p.rowOff);
        const LocalTensor<half>& srcUb = (pick == 0U) ? out0Ub_ : out1Ub_;
        StoreTileGm(p.isQ, srcUb[p.rowOff * kTN], p.m0 + p.rowOff, p.colOut, cnt);
        p.rowOff += cnt;
        if (p.rowOff >= p.mAct) {
            p.active = false;
            Set01<PIPE_MTE3, PIPE_V>(pick);
            outWaitMte3_[pick] = true;
        }
    }

    __aicore__ inline void StepPendingOut()
    {
        if (pendOut_[0].active) {
            StepPendingOutSlot(0U);
        } else if (pendOut_[1].active) {
            StepPendingOutSlot(1U);
        }
    }

    __aicore__ inline void FlushPendingOutSlot(uint32_t slot)
    {
        while (pendOut_[slot].active) {
            StepPendingOutSlot(slot);
        }
        if (outWaitMte3_[slot]) {
            Wait01<PIPE_MTE3, PIPE_V>(slot);
            outWaitMte3_[slot] = false;
        }
    }

    __aicore__ inline void FlushAllPendingOut()
    {
        FlushPendingOutSlot(0U);
        FlushPendingOutSlot(1U);
    }

    // Pipelined double-buffered 8-row Q_lo drain: L1(qHalf0L1_ + ropeL1_) -> UB -> NormRopeHalf0VF (~90 cyc) -> GM!
    __aicore__ inline void StepQLoDrain()
    {
        const bool hadInflight = qLoHasInflight_;
        const uint32_t curSlot = qLoInflightSlot_;
        const uint32_t curSub = qLoCurSub_;
        const uint32_t curRow = qLoCurRow_;
        const uint32_t curCnt = qLoCurCnt_;

        bool nextIssued = false;
        uint32_t nextSlot = hadInflight ? (curSlot ^ 1U) : 0U;
        uint32_t nextSub = 0U, nextRow = 0U, nextCnt = 0U;

        if (qLoSub_ < qLoReadySubs_) {
            if (qLoL1Mte3ToMte1Pending_) {
                wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);
                qLoL1Mte3ToMte1Pending_ = false;
            }
            if (qLoWaitMte3_[nextSlot]) {
                Wait23<PIPE_MTE3, PIPE_MTE1>(nextSlot);
                qLoWaitMte3_[nextSlot] = false;
            }
            const TileCtx& ctx = ctxs_[qLoSub_];
            const uint32_t cnt = MinU(kQLoChunkRows, ctx.mAct - qLoRowInSub_);
            const uint32_t superRowOff = qLoSub_ * kTM + qLoRowInSub_;
            copy_cbuf_to_ubuf(
                reinterpret_cast<__ubuf__ void*>(qLoChunkUb_[nextSlot].GetPhyAddr()),
                reinterpret_cast<__cbuf__ void*>(qHalf0L1_[qLoSub_ * kTileElems + qLoRowInSub_ * kTN].GetPhyAddr()), 0,
                1, static_cast<uint16_t>((cnt * kTN * sizeof(half)) / 32U), 0, 0);
            copy_cbuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(ropeChunkUb_[nextSlot].GetPhyAddr()),
                              reinterpret_cast<__cbuf__ void*>(ropeL1_[superRowOff * (2U * kRotaryWidth)].GetPhyAddr()),
                              0, 1, static_cast<uint16_t>((cnt * (2U * kRotaryWidth) * sizeof(half)) / 32U), 0, 0);
            Set23<PIPE_MTE1, PIPE_V>(nextSlot);

            nextIssued = true;
            nextSub = qLoSub_;
            nextRow = qLoRowInSub_;
            nextCnt = cnt;

            qLoRowInSub_ += cnt;
            if (qLoRowInSub_ >= ctx.mAct) {
                ++qLoSub_;
                qLoRowInSub_ = 0U;
            }
            if (qLoSub_ >= curSubCount_) {
                set_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID7);
                qLoL1Mte1ToMte3Pending_ = true;
            }
        }

        if (hadInflight) {
            Wait23<PIPE_MTE1, PIPE_V>(curSlot);
            auto* qLoPtr = reinterpret_cast<__ubuf__ half*>(qLoChunkUb_[curSlot].GetPhyAddr());
            auto* ropePtr = reinterpret_cast<__ubuf__ half*>(ropeChunkUb_[curSlot].GetPhyAddr());
            auto* invPtr = reinterpret_cast<__ubuf__ float*>(invUb_[curSub * kTM + curRow].GetPhyAddr());
            auto* qScalePtr = reinterpret_cast<__ubuf__ float*>(qScaleF32_.GetPhyAddr());
            VF_CALL<NormRopeHalf0VF>(qLoPtr, ropePtr, invPtr, qScalePtr, static_cast<uint16_t>(curCnt));
            Set23<PIPE_V, PIPE_MTE3>(curSlot);
            Wait23<PIPE_V, PIPE_MTE3>(curSlot);
            StoreTileGm(true, qLoChunkUb_[curSlot], ctxs_[curSub].m0 + curRow, qLoHeadCol_, curCnt);
            Set23<PIPE_MTE3, PIPE_MTE1>(curSlot);
            qLoWaitMte3_[curSlot] = true;
        }

        qLoHasInflight_ = nextIssued;
        if (nextIssued) {
            qLoInflightSlot_ = nextSlot;
            qLoCurSub_ = nextSub;
            qLoCurRow_ = nextRow;
            qLoCurCnt_ = nextCnt;
        }
    }

    __aicore__ inline void FlushQLoDrain()
    {
        while ((qLoSub_ < qLoReadySubs_) || qLoHasInflight_) {
            StepQLoDrain();
        }
    }

    __aicore__ inline void RunSubEpilogue(uint32_t pKind, __ubuf__ half* dstPtr, __ubuf__ half* accPtr, uint32_t mAct,
                                          uint32_t x1sOff, uint32_t biasOff, __ubuf__ float* sumSqPtr,
                                          __ubuf__ float* invPtr, __ubuf__ float* qScaleHiPtr)
    {
        auto* scaleHAddr = reinterpret_cast<__ubuf__ half*>(x1ScaleH_[x1sOff].GetPhyAddr());
        auto* biasAddr = reinterpret_cast<__ubuf__ half*>(biasUb_[biasOff].GetPhyAddr());
        if (pKind == 0U) {
            VF_CALL<EpilogueQLoSumSqVF>(dstPtr, accPtr, scaleHAddr, biasAddr, sumSqPtr, static_cast<uint16_t>(mAct));
        } else if (pKind == 1U) {
            VF_CALL<EpilogueQHiNormVF>(dstPtr, accPtr, scaleHAddr, biasAddr, sumSqPtr, invPtr, qScaleHiPtr,
                                       static_cast<uint16_t>(mAct), eps_);
        } else {
            VF_CALL<EpilogueGateN128VF>(dstPtr, accPtr, scaleHAddr, biasAddr, static_cast<uint16_t>(mAct));
        }
    }

    __aicore__ inline void StoreTileGm(bool isQ, const LocalTensor<half>& src, uint32_t m0, uint32_t colOut,
                                       uint32_t mAct)
    {
        constexpr uint16_t kBlockLen = static_cast<uint16_t>((kTN * sizeof(half)) / 32U);                  // 8
        constexpr uint16_t kDstStride = static_cast<uint16_t>(((kQueryWidth - kTN) * sizeof(half)) / 32U); // 248
        const DataCopyParams outParams{static_cast<uint16_t>(mAct), kBlockLen, 0U, kDstStride};
        const uint64_t off = static_cast<uint64_t>(m0) * kQueryWidth + colOut;
        if (isQ) {
            DataCopy(queryGm_[off], src, outParams);
        } else {
            DataCopy(gateGm_[off], src, outParams);
        }
    }

    __aicore__ inline void LoadX1ToL1(LocalTensor<int8_t> dst, uint32_t m0, uint32_t k0, uint32_t mAct, uint32_t kAct,
                                      uint32_t mFrac)
    {
        Nd2NzParams nd2nz{};
        nd2nz.ndNum = 1U;
        nd2nz.nValue = static_cast<uint16_t>(mAct);
        nd2nz.dValue = static_cast<uint16_t>(kAct);
        nd2nz.srcDValue = static_cast<uint16_t>(kK);
        nd2nz.dstNzC0Stride = static_cast<uint16_t>(mFrac);
        nd2nz.dstNzNStride = 1U;
        DataCopy(dst, x1Gm_[static_cast<uint64_t>(m0) * kK + k0], nd2nz);
    }

    __aicore__ inline void LoadBBank(uint32_t bank, uint32_t panel, uint32_t bInP)
    {
        WaitBank<PIPE_MTE1, PIPE_MTE2>(bank);
        WaitBank<PIPE_FIX, PIPE_MTE2>(bank);
        const uint32_t j0 = bInP * kJBank;
        const uint32_t n0 = panel * kTN;
        const uint32_t t0 = n0 / kBFracN;
        const uint64_t srcBase = (static_cast<uint64_t>(j0) * kN1Total + t0) * kInt32PerBFrac;
        DataCopyExtParams bParams{static_cast<uint16_t>(kJBank), static_cast<uint32_t>(kTCol * kBFracBytes),
                                  static_cast<uint32_t>((kN1Total - kTCol) * kBFracBytes), 0U, 0U};
        DataCopyPad(bBufL1I32_[(bank * kBBankBytes) / sizeof(int32_t)], x2Gm_[srcBase], bParams,
                    DataCopyPadExtParams<int32_t>());

        const DataCopyParams sBurst{static_cast<uint16_t>(kGBank),
                                    static_cast<uint16_t>((kTN * sizeof(uint64_t)) / 32U),
                                    static_cast<uint16_t>(((kN - kTN) * sizeof(uint64_t)) / 32U), 0U};
        DataCopy(sBufL1U64_[bank * kSBankElems], x2ScaleGm_[static_cast<uint64_t>(bInP * kGBank) * kN + n0], sBurst);
        SetBank<PIPE_MTE2, PIPE_MTE1>(bank);
        SetBank<PIPE_MTE2, PIPE_FIX>(bank);
    }

    __aicore__ inline void LoadX1Scales(uint32_t m0, uint32_t rows)
    {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
        DataCopyExtParams x1sParams{1U, static_cast<uint32_t>(rows * sizeof(float)), 0U, 0U, 0U};
        DataCopyPad(x1ScaleUb_, x1ScaleGm_[m0], x1sParams, DataCopyPadExtParams<float>());
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
        Cast(x1ScaleH_, x1ScaleUb_, RoundMode::CAST_RINT, rows);
        PipeBarrier<PIPE_V>();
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

    // Hardware PIPE_FIX FP16 L1-accumulation across all kGroups=16 groups (g=0..14 in alternating L1 banks, g=15 ->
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
            Wait01<PIPE_V, PIPE_FIX>(slot);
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
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            copy_matrix_cc_to_ub(acc, c, 0, kTN, mAct, kTN, mFrac, 0, 0, static_cast<uint64_t>(QuantMode_t::VDEQF16), 0,
                                 false, true, 0, 0, false, false, 1U, 0, false, false, false);
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
        }
        Set01<PIPE_FIX, PIPE_M>(cSlot);
    }

    GlobalTensor<int8_t> x1Gm_;
    GlobalTensor<int32_t> x2Gm_;
    GlobalTensor<half> biasGm_, rotaryGm_, qGainGm_, queryGm_, gateGm_;
    GlobalTensor<float> x1ScaleGm_;
    GlobalTensor<uint64_t> x2ScaleGm_;

    LocalMemAllocator<Hardware::L1> l1_;
    LocalMemAllocator<Hardware::L0A> l0a_;
    LocalMemAllocator<Hardware::L0B> l0b_;
    LocalMemAllocator<Hardware::L0C> l0c_;
    LocalMemAllocator<Hardware::UB> ub_;

    LocalTensor<int8_t> aBufL1_, bBufL1_, aBufL0_, bBufL0_;
    LocalTensor<int32_t> bBufL1I32_, cBufL0_;
    LocalTensor<uint64_t> sBufL1U64_;
    LocalTensor<half> qHalf0L1_, ropeL1_, partialL1_;

    LocalTensor<half> acc0Ub_, acc1Ub_, out0Ub_, out1Ub_;
    LocalTensor<half> qLoChunkUb_[2], ropeChunkUb_[2];
    LocalTensor<float> qScaleF32_, x1ScaleUb_, sumSqLoUb_, invUb_;
    LocalTensor<half> x1ScaleH_, biasUb_;

    TileCtx ctxs_[kMSuperSubs] = {};
    uint32_t curSubCount_ = 0U;

    PendingUbOut pendOut_[2] = {};
    bool outNeedVToMte3_[2] = {false, false};
    bool outWaitMte3_[2] = {false, false};

    uint32_t qLoReadySubs_ = 0U;
    uint32_t qLoHeadCol_ = 0U;
    uint32_t qLoSub_ = 0U;
    uint32_t qLoRowInSub_ = 0U;
    bool qLoHasInflight_ = false;
    uint32_t qLoInflightSlot_ = 0U;
    uint32_t qLoCurSub_ = 0U;
    uint32_t qLoCurRow_ = 0U;
    uint32_t qLoCurCnt_ = 0U;
    bool qLoWaitMte3_[2] = {false, false};
    bool qLoL1Mte3ToMte1Pending_ = false;
    bool qLoL1Mte1ToMte3Pending_ = false;

    uint32_t m_ = 0U;
    uint32_t liveRows_ = 0U;
    float eps_ = 1e-6f;

    __fbuf__ uint64_t* fbuf_ = nullptr;
    uint64_t fpcSlot0_ = 0ULL;
    uint64_t fpcSlot1_ = 0ULL;
};

extern "C" __global__ __aicore__ void w4a8_qsa_q_gate_norm_rope_local_lm(
    GM_ADDR x, GM_ADDR packed_x2, GM_ADDR bias, GM_ADDR x1_scale, GM_ADDR x2_scale, GM_ADDR rotary, GM_ADDR q_gain,
    GM_ADDR last_live_row, GM_ADDR query, GM_ADDR gate, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    InitSocState();
    REGISTER_TILING_DEFAULT(W4a8QsaQGateNormRopeTiling);
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);

    if ((GetBlockIdx() != 0U) || (x == nullptr) || (packed_x2 == nullptr) || (bias == nullptr) ||
        (x1_scale == nullptr) || (x2_scale == nullptr) || (rotary == nullptr) || (q_gain == nullptr) ||
        (last_live_row == nullptr) || (query == nullptr) || (gate == nullptr)) {
        return;
    }
    if ((plan.m < 64U) || (plan.m > 8192U) || ((plan.m % 64U) != 0U)) {
        return;
    }

    const int32_t last = ReadLastLiveRow(last_live_row);
    if ((last < 0) || (static_cast<uint32_t>(last) >= plan.m)) {
        return;
    }
    const uint32_t liveRows = static_cast<uint32_t>(last) + 1U;

    W4a8QsaQGateNormRopeKernel kernel;
    kernel.Init(x, packed_x2, bias, x1_scale, x2_scale, rotary, q_gain, query, gate, plan.m, liveRows, plan.epsilon);
    kernel.Process();
}
