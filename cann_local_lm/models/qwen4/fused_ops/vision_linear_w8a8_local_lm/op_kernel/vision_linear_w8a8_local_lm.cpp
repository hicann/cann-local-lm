// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Kirin X90 (dav-l300) VisionLinearW8a8LocalLM R2 kernel:
//   - Zero weight layout change, 100% G=128 exact parity.
//   - Dual L1 residency (aL1 648 KiB + bL1 372 KiB): for K=1152 (82/111 ops), full 576x1152 A_i8 and
//     double-buffered full 128x1152 B panel (2x144 KiB) stay resident in L1 (X quantized once, W read once).
//   - For K>1152 (fc2/patch_proj/merger), N-outer / mSub-inner chunking hits 8 MiB SLC and cuts DRAM W reads.
//   - 2x row-unrolled FMA (Reg::MulAddDst) AccumGroupFp32VF + contiguous xScale[g, row] + double-buffered Phase 1.

#include "kernel_operator.h"
#include "vision_linear_w8a8_tiling.h"
#include <cce_aicore_intrinsics.h>

using namespace AscendC;

namespace VisionLinearW8a8Impl {
namespace Reg = MicroAPI;

constexpr uint32_t kMT = 64U;
constexpr uint32_t kMTFrac = kMT / 16U; // 4
constexpr uint32_t kNT = 128U;
constexpr uint32_t kNTFrac = kNT / 16U;       // 8
constexpr uint32_t kKG = 128U;                // per-K128 dynamic A8 group
constexpr uint32_t kFracK = 32U;              // int8 K-fractal
constexpr uint32_t kKGFrac = kKG / kFracK;    // 4
constexpr uint32_t kFracBytes = 16U * kFracK; // 512 B
constexpr uint32_t kAL0Bytes = kMT * kKG;     //  8 KiB
constexpr uint32_t kBL0Bytes = kKG * kNT;     // 16 KiB
constexpr uint32_t kTileElems = kMT * kNT;    // 8192 elems
constexpr uint32_t kLanesF32 = 64U;
constexpr uint32_t kAL1CapBytes = 663552U;  // 648 KiB (576 x 1152 or 144 x 4608 or 128 x 4352)
constexpr uint32_t kBL1CapBytes = 380928U;  // 372 KiB (2 x 144 KiB = 288 KiB for K=1152)
constexpr uint32_t kMaxScaleFloats = 7168U; // 28 KiB UB for xScale[kGroups, chunkStride]

constexpr Reg::CastTrait kH2F{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                              RoundMode::CAST_NONE};
constexpr Reg::CastTrait kF2H{Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                              RoundMode::CAST_RINT};

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SyncPipe()
{
    set_flag(Src, Dst, EVENT_ID0);
    wait_flag(Src, Dst, EVENT_ID0);
}

template <pipe_t Src, pipe_t Dst, event_t Ev0, event_t Ev1>
__aicore__ inline void SetSlotFlag(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(Src, Dst, Ev0);
    } else {
        set_flag(Src, Dst, Ev1);
    }
}

template <pipe_t Src, pipe_t Dst, event_t Ev0, event_t Ev1>
__aicore__ inline void WaitSlotFlag(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(Src, Dst, Ev0);
    } else {
        wait_flag(Src, Dst, Ev1);
    }
}

__simd_vf__ inline void Quantize16x128ToRoundedHalfVF(__ubuf__ half* xHalfPtr, __ubuf__ half* qHalfPtr,
                                                      __ubuf__ float* xScaleGroupPtr, uint32_t mbRows, uint32_t rowBase)
{
    auto all = Reg::CreateMask<float>();
    auto first = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    Reg::RegTensor<float> epsVec, scale127, hiClamp, loClamp;
    Reg::Duplicate(epsVec, 1.0e-8f, all);
    Reg::Duplicate(scale127, 127.0f, all);
    Reg::Duplicate(hiClamp, 127.0f, all);
    Reg::Duplicate(loClamp, -127.0f, all);

    for (uint32_t r = 0U; r < 16U; ++r) {
        const uint32_t off = r * kKG;
        if (r < mbRows) {
            Reg::RegTensor<half> h0, h1;
            Reg::RegTensor<float> f0, f1, a0, a1, m0, mRed, maxBrc, scVec, invVec, q0, q1;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h0, xHalfPtr + off);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h1, xHalfPtr + off + kLanesF32);
            Reg::Cast<float, half, kH2F>(f0, h0, all);
            Reg::Cast<float, half, kH2F>(f1, h1, all);
            Reg::Abs(a0, f0, all);
            Reg::Abs(a1, f1, all);
            Reg::Max(m0, a0, a1, all);
            Reg::ReduceMax(mRed, m0, all);
            __ubuf__ float* scSlot = xScaleGroupPtr + rowBase + r;
            Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(scSlot, mRed, first);
            Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(maxBrc, scSlot);
            Reg::Max(maxBrc, maxBrc, epsVec, all);
            Reg::Div(invVec, scale127, maxBrc, all);
            Reg::Muls(scVec, maxBrc, 1.0f / 127.0f, all);
            Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(scSlot, scVec, first);
            Reg::Mul(q0, f0, invVec, all);
            Reg::Mul(q1, f1, invVec, all);
            Reg::Min(q0, q0, hiClamp, all);
            Reg::Max(q0, q0, loClamp, all);
            Reg::Min(q1, q1, hiClamp, all);
            Reg::Max(q1, q1, loClamp, all);
            Reg::Cast<half, float, kF2H>(h0, q0, all);
            Reg::Cast<half, float, kF2H>(h1, q1, all);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(qHalfPtr + off, h0, all);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(qHalfPtr + off + kLanesF32, h1, all);
        } else {
            Reg::RegTensor<half> zH;
            auto allH = Reg::CreateMask<half>();
            Reg::Duplicate(zH, static_cast<half>(0.0f), allH);
            Reg::StoreAlign(qHalfPtr + off, zH, allH);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

template <bool IsFirst>
__simd_vf__ inline void AccumGroupFp32VF(__ubuf__ float* accPtr, __ubuf__ half* deqPtr, __ubuf__ float* xScaleRowPtr,
                                         uint32_t rowsEven)
{
    auto all = Reg::CreateMask<float>();
    for (uint32_t r = 0U; r < rowsEven; r += 2U) {
        const uint32_t o0 = r * kNT;
        const uint32_t o1 = o0 + kNT;
        Reg::RegTensor<float> s0, s1, d00, d01, d10, d11;
        Reg::RegTensor<half> h00, h01, h10, h11;
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(s0, xScaleRowPtr + r);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(s1, xScaleRowPtr + r + 1U);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h00, deqPtr + o0);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h01, deqPtr + o0 + kLanesF32);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h10, deqPtr + o1);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h11, deqPtr + o1 + kLanesF32);
        Reg::Cast<float, half, kH2F>(d00, h00, all);
        Reg::Cast<float, half, kH2F>(d01, h01, all);
        Reg::Cast<float, half, kH2F>(d10, h10, all);
        Reg::Cast<float, half, kH2F>(d11, h11, all);
        if constexpr (IsFirst) {
            Reg::RegTensor<float> p00, p01, p10, p11;
            Reg::Mul(p00, d00, s0, all);
            Reg::Mul(p01, d01, s0, all);
            Reg::Mul(p10, d10, s1, all);
            Reg::Mul(p11, d11, s1, all);
            Reg::StoreAlign(accPtr + o0, p00, all);
            Reg::StoreAlign(accPtr + o0 + kLanesF32, p01, all);
            Reg::StoreAlign(accPtr + o1, p10, all);
            Reg::StoreAlign(accPtr + o1 + kLanesF32, p11, all);
        } else {
            Reg::RegTensor<float> a00, a01, a10, a11;
            Reg::LoadAlign(a00, accPtr + o0);
            Reg::LoadAlign(a01, accPtr + o0 + kLanesF32);
            Reg::LoadAlign(a10, accPtr + o1);
            Reg::LoadAlign(a11, accPtr + o1 + kLanesF32);
            Reg::MulAddDst(a00, d00, s0, all);
            Reg::MulAddDst(a01, d01, s0, all);
            Reg::MulAddDst(a10, d10, s1, all);
            Reg::MulAddDst(a11, d11, s1, all);
            Reg::StoreAlign(accPtr + o0, a00, all);
            Reg::StoreAlign(accPtr + o0 + kLanesF32, a01, all);
            Reg::StoreAlign(accPtr + o1, a10, all);
            Reg::StoreAlign(accPtr + o1 + kLanesF32, a11, all);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_callee__ inline void ApplyGeluTanhPair(Reg::RegTensor<float>& o0, Reg::RegTensor<float>& o1,
                                              Reg::RegTensor<float>& x0, Reg::RegTensor<float>& x1,
                                              Reg::RegTensor<float>& clampHi, Reg::RegTensor<float>& clampLo,
                                              Reg::MaskReg all)
{
    constexpr float kCubic = 0.044715f;
    constexpr float kNegTwoSqrt2OverPi = -1.5957691216057308f;
    Reg::RegTensor<float> x2_0, x2_1, x3_0, x3_1, u0, u1, t0, t1, e0, e1, d0, d1;
    Reg::MaskReg ltHi0, ltHi1, gtLo0, gtLo1;
    Reg::Mul(x2_0, x0, x0, all);
    Reg::Mul(x2_1, x1, x1, all);
    Reg::Mul(x3_0, x2_0, x0, all);
    Reg::Mul(x3_1, x2_1, x1, all);
    Reg::Muls(u0, x3_0, kCubic, all);
    Reg::Muls(u1, x3_1, kCubic, all);
    Reg::Add(u0, u0, x0, all);
    Reg::Add(u1, u1, x1, all);
    Reg::Muls(t0, u0, kNegTwoSqrt2OverPi, all);
    Reg::Muls(t1, u1, kNegTwoSqrt2OverPi, all);
    Reg::Compares<float, CMPMODE::LT>(ltHi0, t0, 80.0f, all);
    Reg::Compares<float, CMPMODE::LT>(ltHi1, t1, 80.0f, all);
    Reg::Select<float>(t0, t0, clampHi, ltHi0);
    Reg::Select<float>(t1, t1, clampHi, ltHi1);
    Reg::Compares<float, CMPMODE::GT>(gtLo0, t0, -80.0f, all);
    Reg::Compares<float, CMPMODE::GT>(gtLo1, t1, -80.0f, all);
    Reg::Select<float>(t0, t0, clampLo, gtLo0);
    Reg::Select<float>(t1, t1, clampLo, gtLo1);
    Reg::Exp(e0, t0, all);
    Reg::Exp(e1, t1, all);
    Reg::Adds(d0, e0, 1.0f, all);
    Reg::Adds(d1, e1, 1.0f, all);
    Reg::Div(o0, x0, d0, all);
    Reg::Div(o1, x1, d1, all);
}

__simd_callee__ inline void ApplyGeluExact(Reg::RegTensor<float>& out, Reg::RegTensor<float>& x,
                                           Reg::RegTensor<float>& ones, Reg::RegTensor<float>& clampHi,
                                           Reg::MaskReg all)
{
    constexpr float kInvSqrt2 = 0.7071067811865475244f;
    constexpr float kP = 0.3275911f;
    constexpr float kA1 = 0.254829592f;
    constexpr float kA2 = -0.284496736f;
    constexpr float kA3 = 1.421413741f;
    constexpr float kA4 = -1.453152027f;
    constexpr float kA5 = 1.061405429f;

    Reg::RegTensor<float> z, a, a2, tDen, t, poly, expArg, expVal, halfErfc, posCdf, cdf;
    Reg::MaskReg ltHi, isNeg;
    Reg::Muls(z, x, kInvSqrt2, all);
    Reg::Abs(a, z, all);
    Reg::Muls(tDen, a, kP, all);
    Reg::Adds(tDen, tDen, 1.0f, all);
    Reg::Div(t, ones, tDen, all);
    Reg::Muls(poly, t, kA5, all);
    Reg::Adds(poly, poly, kA4, all);
    Reg::Mul(poly, poly, t, all);
    Reg::Adds(poly, poly, kA3, all);
    Reg::Mul(poly, poly, t, all);
    Reg::Adds(poly, poly, kA2, all);
    Reg::Mul(poly, poly, t, all);
    Reg::Adds(poly, poly, kA1, all);
    Reg::Mul(poly, poly, t, all);
    Reg::Mul(a2, a, a, all);
    Reg::Compares<float, CMPMODE::LT>(ltHi, a2, 80.0f, all);
    Reg::Select<float>(a2, a2, clampHi, ltHi);
    Reg::Muls(expArg, a2, -1.0f, all);
    Reg::Exp(expVal, expArg, all);
    Reg::Mul(halfErfc, poly, expVal, all);
    Reg::Muls(halfErfc, halfErfc, 0.5f, all);
    Reg::Sub(posCdf, ones, halfErfc, all);
    Reg::Compares<float, CMPMODE::LT>(isNeg, x, 0.0f, all);
    Reg::Select<float>(cdf, halfErfc, posCdf, isNeg);
    Reg::Mul(out, x, cdf, all);
}

template <uint32_t kActMode>
__simd_vf__ inline void Epilogue64x128VF(__ubuf__ float* accPtr, __ubuf__ float* biasPtr, __ubuf__ half* addPtr,
                                         __ubuf__ half* outPtr, uint32_t rowsValid)
{
    auto all = Reg::CreateMask<float>();
    Reg::RegTensor<float> b0, b1, ones, clampHi, clampLo;
    Reg::LoadAlign(b0, biasPtr + 0U);
    Reg::LoadAlign(b1, biasPtr + kLanesF32);
    Reg::Duplicate(ones, 1.0f, all);
    Reg::Duplicate(clampHi, 80.0f, all);
    Reg::Duplicate(clampLo, -80.0f, all);

    for (uint32_t r = 0U; r < rowsValid; ++r) {
        const uint32_t rowOff = r * kNT;
        Reg::RegTensor<float> v0, v1, o0, o1;
        Reg::RegTensor<half> h0, h1;
        Reg::LoadAlign(v0, accPtr + rowOff);
        Reg::LoadAlign(v1, accPtr + rowOff + kLanesF32);
        Reg::Add(v0, v0, b0, all);
        Reg::Add(v1, v1, b1, all);

        if constexpr (kActMode == 0U) {
            Reg::Cast<half, float, kF2H>(h0, v0, all);
            Reg::Cast<half, float, kF2H>(h1, v1, all);
        } else if constexpr (kActMode == 1U) {
            ApplyGeluTanhPair(o0, o1, v0, v1, clampHi, clampLo, all);
            Reg::Cast<half, float, kF2H>(h0, o0, all);
            Reg::Cast<half, float, kF2H>(h1, o1, all);
        } else if constexpr (kActMode == 2U) {
            ApplyGeluExact(o0, v0, ones, clampHi, all);
            ApplyGeluExact(o1, v1, ones, clampHi, all);
            Reg::Cast<half, float, kF2H>(h0, o0, all);
            Reg::Cast<half, float, kF2H>(h1, o1, all);
        } else {
            Reg::RegTensor<half> ah0, ah1;
            Reg::RegTensor<float> af0, af1;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(ah0, addPtr + rowOff);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(ah1, addPtr + rowOff + kLanesF32);
            Reg::Cast<float, half, kH2F>(af0, ah0, all);
            Reg::Cast<float, half, kH2F>(af1, ah1, all);
            Reg::Add(o0, v0, af0, all);
            Reg::Add(o1, v1, af1, all);
            Reg::Cast<half, float, kF2H>(h0, o0, all);
            Reg::Cast<half, float, kF2H>(h1, o1, all);
        }
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(outPtr + rowOff, h0, all);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(outPtr + rowOff + kLanesF32, h1, all);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

template <bool IsFirst>
__simd_vf__ inline void UpdateRowMax16x128VF(__ubuf__ half* xHalfPtr, __ubuf__ float* rowMaxPtr, uint32_t mbRows,
                                             uint32_t rowBase)
{
    auto all = Reg::CreateMask<float>();
    auto first = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    for (uint32_t r = 0U; r < mbRows; ++r) {
        const uint32_t off = r * kKG;
        Reg::RegTensor<half> h0, h1;
        Reg::RegTensor<float> f0, f1, a0, a1, m0, mRed;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h0, xHalfPtr + off);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h1, xHalfPtr + off + kLanesF32);
        Reg::Cast<float, half, kH2F>(f0, h0, all);
        Reg::Cast<float, half, kH2F>(f1, h1, all);
        Reg::Abs(a0, f0, all);
        Reg::Abs(a1, f1, all);
        Reg::Max(m0, a0, a1, all);
        Reg::ReduceMax(mRed, m0, all);
        __ubuf__ float* slot = rowMaxPtr + rowBase + r;
        if constexpr (!IsFirst) {
            Reg::RegTensor<float> prev;
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(prev, slot);
            Reg::Max(mRed, mRed, prev, all);
        }
        Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(slot, mRed, first);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void FinalizeRowScalesVF(__ubuf__ float* rowMaxPtr, __ubuf__ float* rowScalePtr,
                                            __ubuf__ float* rowInvPtr, uint32_t numRows)
{
    auto all = Reg::CreateMask<float>();
    Reg::RegTensor<float> epsVec, scale127;
    Reg::Duplicate(epsVec, 1.0e-8f, all);
    Reg::Duplicate(scale127, 127.0f, all);
    for (uint32_t i = 0U; i < numRows; i += kLanesF32) {
        Reg::RegTensor<float> m, sc, inv;
        Reg::LoadAlign(m, rowMaxPtr + i);
        Reg::Max(m, m, epsVec, all);
        Reg::Muls(sc, m, 1.0f / 127.0f, all);
        Reg::Div(inv, scale127, m, all);
        Reg::StoreAlign(rowScalePtr + i, sc, all);
        Reg::StoreAlign(rowInvPtr + i, inv, all);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void Quantize16x128FixedScaleVF(__ubuf__ half* xHalfPtr, __ubuf__ half* qHalfPtr,
                                                   __ubuf__ float* rowInvPtr, uint32_t mbRows, uint32_t rowBase)
{
    auto all = Reg::CreateMask<float>();
    Reg::RegTensor<float> hiClamp, loClamp;
    Reg::Duplicate(hiClamp, 127.0f, all);
    Reg::Duplicate(loClamp, -127.0f, all);

    for (uint32_t r = 0U; r < 16U; ++r) {
        const uint32_t off = r * kKG;
        if (r < mbRows) {
            Reg::RegTensor<half> h0, h1;
            Reg::RegTensor<float> f0, f1, invVec, q0, q1;
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(invVec, rowInvPtr + rowBase + r);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h0, xHalfPtr + off);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h1, xHalfPtr + off + kLanesF32);
            Reg::Cast<float, half, kH2F>(f0, h0, all);
            Reg::Cast<float, half, kH2F>(f1, h1, all);
            Reg::Mul(q0, f0, invVec, all);
            Reg::Mul(q1, f1, invVec, all);
            Reg::Min(q0, q0, hiClamp, all);
            Reg::Max(q0, q0, loClamp, all);
            Reg::Min(q1, q1, hiClamp, all);
            Reg::Max(q1, q1, loClamp, all);
            Reg::Cast<half, float, kF2H>(h0, q0, all);
            Reg::Cast<half, float, kF2H>(h1, q1, all);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(qHalfPtr + off, h0, all);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(qHalfPtr + off + kLanesF32, h1, all);
        } else {
            Reg::RegTensor<half> zH;
            auto allH = Reg::CreateMask<half>();
            Reg::Duplicate(zH, static_cast<half>(0.0f), allH);
            Reg::StoreAlign(qHalfPtr + off, zH, allH);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

template <uint32_t kActMode>
__simd_vf__ inline void EpilogueFullK64x128VF(__ubuf__ half* deqPtr, __ubuf__ float* xScaleRowPtr,
                                              __ubuf__ float* biasPtr, __ubuf__ half* addPtr, __ubuf__ half* outPtr,
                                              uint32_t rowsValid)
{
    auto all = Reg::CreateMask<float>();
    Reg::RegTensor<float> b0, b1, ones, clampHi, clampLo;
    Reg::LoadAlign(b0, biasPtr + 0U);
    Reg::LoadAlign(b1, biasPtr + kLanesF32);
    Reg::Duplicate(ones, 1.0f, all);
    Reg::Duplicate(clampHi, 80.0f, all);
    Reg::Duplicate(clampLo, -80.0f, all);

    for (uint32_t r = 0U; r < rowsValid; ++r) {
        const uint32_t rowOff = r * kNT;
        Reg::RegTensor<half> dh0, dh1, h0, h1;
        Reg::RegTensor<float> sc, v0, v1, o0, o1;
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(sc, xScaleRowPtr + r);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(dh0, deqPtr + rowOff);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(dh1, deqPtr + rowOff + kLanesF32);
        Reg::Cast<float, half, kH2F>(v0, dh0, all);
        Reg::Cast<float, half, kH2F>(v1, dh1, all);
        Reg::Mul(v0, v0, sc, all);
        Reg::Mul(v1, v1, sc, all);
        Reg::Add(v0, v0, b0, all);
        Reg::Add(v1, v1, b1, all);

        if constexpr (kActMode == 0U) {
            Reg::Cast<half, float, kF2H>(h0, v0, all);
            Reg::Cast<half, float, kF2H>(h1, v1, all);
        } else if constexpr (kActMode == 1U) {
            ApplyGeluTanhPair(o0, o1, v0, v1, clampHi, clampLo, all);
            Reg::Cast<half, float, kF2H>(h0, o0, all);
            Reg::Cast<half, float, kF2H>(h1, o1, all);
        } else if constexpr (kActMode == 2U) {
            ApplyGeluExact(o0, v0, ones, clampHi, all);
            ApplyGeluExact(o1, v1, ones, clampHi, all);
            Reg::Cast<half, float, kF2H>(h0, o0, all);
            Reg::Cast<half, float, kF2H>(h1, o1, all);
        } else {
            Reg::RegTensor<half> ah0, ah1;
            Reg::RegTensor<float> af0, af1;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(ah0, addPtr + rowOff);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(ah1, addPtr + rowOff + kLanesF32);
            Reg::Cast<float, half, kH2F>(af0, ah0, all);
            Reg::Cast<float, half, kH2F>(af1, ah1, all);
            Reg::Add(o0, v0, af0, all);
            Reg::Add(o1, v1, af1, all);
            Reg::Cast<half, float, kF2H>(h0, o0, all);
            Reg::Cast<half, float, kF2H>(h1, o1, all);
        }
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(outPtr + rowOff, h0, all);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(outPtr + rowOff + kLanesF32, h1, all);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__aicore__ inline uint32_t ResolveValidRows(GM_ADDR ctrlAddr, const VisionLinearW8a8Tiling& t)
{
    if ((t.hasCtrl == 0U) || (ctrlAddr == nullptr)) {
        return t.mMax;
    }
    GlobalTensor<int32_t> ctrlGm;
    ctrlGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ctrlAddr), 1ULL);
    LocalMemAllocator<Hardware::UB> ctrlUbAlloc;
    auto ctrlUb = ctrlUbAlloc.Alloc<TPosition::VECCALC, int32_t>(8U);
    const DataCopyExtParams copyParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
    const DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0};
    DataCopyPad(ctrlUb, ctrlGm, copyParams, padParams);
    SyncPipe<PIPE_MTE2, PIPE_S>();
    const int32_t rawPatches = ctrlUb.GetValue(0);
    SyncPipe<PIPE_S, PIPE_MTE2>();
    SyncPipe<PIPE_S, PIPE_V>();
    if (rawPatches <= 0) {
        return 0U;
    }
    uint32_t validM = static_cast<uint32_t>(rawPatches) / t.rowDiv;
    if (validM > t.mMax) {
        validM = t.mMax;
    }
    return validM;
}

__aicore__ inline void RunVitLinearW8a8(GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR wScaleAddr, GM_ADDR biasAddr,
                                        GM_ADDR addAddr, GM_ADDR ctrlAddr, GM_ADDR yAddr,
                                        const VisionLinearW8a8Tiling& t)
{
    static_assert(kAL1CapBytes + kBL1CapBytes + 2U * kNT * sizeof(uint64_t) <= 1024U * 1024U, "L1 exceeded");
    static_assert(2U * kAL0Bytes <= 64U * 1024U, "L0A exceeded");
    static_assert(2U * kBL0Bytes <= 64U * 1024U, "L0B exceeded");
    static_assert(2U * kTileElems * sizeof(int32_t) <= 128U * 1024U, "L0C exceeded");

    const uint32_t mValid = ResolveValidRows(ctrlAddr, t);
    if (mValid == 0U) {
        return;
    }
    const uint32_t kDim = t.kDim;
    const uint32_t nDim = t.nDim;
    const uint32_t kGroups = kDim / kKG;
    const uint32_t nPanels = nDim / kNT;
    const uint32_t bPanelBytes = kNT * kDim;
    const uint32_t subTileABytes = kMT * kDim;
    const uint32_t mPaddedAll = ((mValid + kMT - 1U) / kMT) * kMT;

    const bool bResident = (2U * bPanelBytes <= kBL1CapBytes);
    const uint32_t maxByL1 = (kAL1CapBytes / subTileABytes) * kMT;
    const uint32_t maxByScale = ((kMaxScaleFloats / kGroups) / kMT) * kMT;
    uint32_t mChunk = (maxByL1 < maxByScale) ? maxByL1 : maxByScale;
    if (mChunk < kMT) {
        mChunk = kMT;
    }
    if (mChunk > mPaddedAll) {
        mChunk = mPaddedAll;
    }

    GlobalTensor<half> xGm, addGm, yGm;
    GlobalTensor<int8_t> wGm;
    GlobalTensor<uint64_t> wScaleGm;
    GlobalTensor<float> biasGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xAddr));
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(wAddr));
    wScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(wScaleAddr));
    biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(biasAddr));
    if (t.actMode == 3U) {
        addGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(addAddr));
    }
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(yAddr));

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    LocalMemAllocator<Hardware::UB> ub;

    auto aL1 = l1.Alloc<TPosition::A1, int8_t>(kAL1CapBytes);
    auto bL1 = l1.Alloc<TPosition::B1, int8_t>(kBL1CapBytes);
    auto scaleL1 = l1.Alloc<TPosition::A1, uint64_t>(2U * kNT);

    auto aL0 = l0a.Alloc<TPosition::A2, int8_t>(2U * kAL0Bytes);
    auto bL0 = l0b.Alloc<TPosition::B2, int8_t>(2U * kBL0Bytes);
    auto cL0 = l0c.Alloc<TPosition::CO1, int32_t>(2U * kTileElems);

    auto ubF = ub.Alloc<TPosition::VECCALC, float>(31872U); // 124.5 KiB <= 128 KiB
    auto accF32 = ubF[0U];
    auto deqUb = ubF[8192U].ReinterpretCast<half>();
    auto outHalfUb = ubF[16384U].ReinterpretCast<half>();
    auto addSrcUb = ubF[20480U].ReinterpretCast<half>();
    auto xScaleUb = ubF[24576U];
    auto biasUb = ubF[31744U];

    auto p1XHalf = ubF[0U].ReinterpretCast<half>();
    auto p1QHalf = ubF[2048U].ReinterpretCast<half>();
    auto p1QI8 = ubF[4096U].ReinterpretCast<int8_t>();

    set_loop3_para(1ULL);
    __fbuf__ uint64_t* fbuf = AscendCUtils::GetTemporaryFbBufferAddr<uint64_t>(0, kNT);
    const uint64_t fpcSlot0 = (reinterpret_cast<uint64_t>(fbuf) >> 7U) << 8U;
    set_fpc(fpcSlot0);
    PipeBarrier<PIPE_FIX>();

    constexpr uint64_t kL0CToUbModeDeqNd = static_cast<uint64_t>(0x800U) |
                                           (static_cast<uint64_t>(QuantMode_t::VDEQF16) << 2U);
    constexpr uint16_t kFbufBursts = static_cast<uint16_t>((kNT * sizeof(uint64_t)) / 128U);
    const uint16_t xSrcGap = static_cast<uint16_t>((kDim - kKG) / 16U);
    const uint16_t yGap = static_cast<uint16_t>((nDim - kNT) / 16U);
    const DataCopyParams packFrac{16U, 1U, 3U, 0U};

    LoadData2DParams loadA{};
    loadA.repeatTimes = static_cast<uint8_t>(kKGFrac);
    loadA.srcStride = static_cast<uint16_t>(kMTFrac);

    LoadData2DParams loadB{};
    loadB.repeatTimes = static_cast<uint8_t>(kKGFrac * kNTFrac);
    loadB.srcStride = 1U;

    for (uint32_t mChunkBase = 0U; mChunkBase < mValid; mChunkBase += mChunk) {
        const uint32_t chunkValidRows = ((mValid - mChunkBase) < mChunk) ? (mValid - mChunkBase) : mChunk;
        const uint32_t numSubTiles = (chunkValidRows + kMT - 1U) / kMT;
        const uint32_t chunkStride = numSubTiles * kMT;

        // Phase 1: Double-buffered dynamic A8 quantization -> aL1 [numSubTiles, kGroups, 4, 4, 16, 32]
        uint32_t p1Idx = 0U;
        for (uint32_t mSub = 0U; mSub < numSubTiles; ++mSub) {
            const uint32_t subRows = ((chunkValidRows - mSub * kMT) < kMT) ? (chunkValidRows - mSub * kMT) : kMT;
            const uint32_t subMBlocks = (subRows + 15U) / 16U;
            const uint32_t aSubBase = mSub * subTileABytes;

            for (uint32_t g = 0U; g < kGroups; ++g) {
                const uint32_t k0 = g * kKG;
                __ubuf__ float* scaleGrpPtr = reinterpret_cast<__ubuf__ float*>(xScaleUb.GetPhyAddr()) +
                                              g * chunkStride;

                for (uint32_t mb = 0U; mb < subMBlocks; ++mb) {
                    const uint32_t slot = p1Idx & 1U;
                    const uint32_t bufOff = slot * (16U * kKG);
                    const uint32_t mbBase = mb * 16U;
                    const uint32_t mbRows = ((subRows - mbBase) < 16U) ? (subRows - mbBase) : 16U;
                    const uint32_t rowInChunk = mSub * kMT + mbBase;

                    if (p1Idx >= 2U) {
                        WaitSlotFlag<PIPE_V, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(slot);
                    }
                    DataCopyParams loadX{static_cast<uint16_t>(mbRows), static_cast<uint16_t>(kKG / 16U), xSrcGap, 0U};
                    DataCopy(p1XHalf[bufOff], xGm[static_cast<uint64_t>(mChunkBase + rowInChunk) * kDim + k0], loadX);
                    SetSlotFlag<PIPE_MTE2, PIPE_V, EVENT_ID2, EVENT_ID3>(slot);

                    if (p1Idx >= 2U) {
                        WaitSlotFlag<PIPE_MTE3, PIPE_V, EVENT_ID4, EVENT_ID5>(slot);
                    }
                    WaitSlotFlag<PIPE_MTE2, PIPE_V, EVENT_ID2, EVENT_ID3>(slot);
                    VF_CALL<Quantize16x128ToRoundedHalfVF>(
                        reinterpret_cast<__ubuf__ half*>(p1XHalf[bufOff].GetPhyAddr()),
                        reinterpret_cast<__ubuf__ half*>(p1QHalf[bufOff].GetPhyAddr()), scaleGrpPtr, mbRows,
                        rowInChunk);
                    PipeBarrier<PIPE_V>();
                    Cast(p1QI8[bufOff], p1QHalf[bufOff], RoundMode::CAST_RINT, 16U * kKG);
                    SetSlotFlag<PIPE_V, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(slot);
                    SetSlotFlag<PIPE_V, PIPE_MTE3, EVENT_ID6, EVENT_ID7>(slot);

                    WaitSlotFlag<PIPE_V, PIPE_MTE3, EVENT_ID6, EVENT_ID7>(slot);
                    for (uint32_t kf = 0U; kf < kKGFrac; ++kf) {
                        const uint32_t dstOff = aSubBase + ((g * kKGFrac + kf) * kMTFrac + mb) * kFracBytes;
                        DataCopy(aL1[dstOff], p1QI8[bufOff + kf * kFracK], packFrac);
                    }
                    SetSlotFlag<PIPE_MTE3, PIPE_V, EVENT_ID4, EVENT_ID5>(slot);
                    ++p1Idx;
                }
            }
        }
        if (p1Idx >= 2U) {
            WaitSlotFlag<PIPE_V, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(0U);
            WaitSlotFlag<PIPE_V, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(1U);
            WaitSlotFlag<PIPE_MTE3, PIPE_V, EVENT_ID4, EVENT_ID5>(0U);
            WaitSlotFlag<PIPE_MTE3, PIPE_V, EVENT_ID4, EVENT_ID5>(1U);
        } else if (p1Idx == 1U) {
            WaitSlotFlag<PIPE_V, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(0U);
            WaitSlotFlag<PIPE_MTE3, PIPE_V, EVENT_ID4, EVENT_ID5>(0U);
        }
        SyncPipe<PIPE_MTE3, PIPE_MTE1>();
        SyncPipe<PIPE_V, PIPE_MTE2>();

        // Phase 2: N-outer / mSub-inner sweep
        if (bResident) {
            DataCopy(bL1[0U], wGm[0U], bPanelBytes);
            SetSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(0U);
        }

        for (uint32_t np = 0U; np < nPanels; ++np) {
            const uint32_t n0 = np * kNT;
            const uint32_t bSlot = np & 1U;
            const uint32_t bNext = bSlot ^ 1U;

            SyncPipe<PIPE_V, PIPE_MTE2>();
            SyncPipe<PIPE_FIX, PIPE_MTE2>();
            DataCopy(scaleL1[bSlot * kNT], wScaleGm[n0], kNT);
            DataCopy(biasUb, biasGm[n0], kNT);
            SyncPipe<PIPE_MTE2, PIPE_FIX>();
            SyncPipe<PIPE_MTE2, PIPE_V>();
            PipeBarrier<PIPE_FIX>();
            copy_cbuf_to_fbuf(fbuf, reinterpret_cast<__cbuf__ uint64_t*>(scaleL1[bSlot * kNT].GetPhyAddr()), 1U,
                              kFbufBursts, 0U, 0U);
            PipeBarrier<PIPE_FIX>();

            if (bResident) {
                if (np + 1U < nPanels) {
                    if (np >= 1U) {
                        WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(bNext);
                    }
                    DataCopy(bL1[bNext * bPanelBytes], wGm[static_cast<uint64_t>(np + 1U) * bPanelBytes], bPanelBytes);
                    SetSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(bNext);
                }
                WaitSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(bSlot);
            }

            for (uint32_t mSub = 0U; mSub < numSubTiles; ++mSub) {
                const uint32_t m0 = mChunkBase + mSub * kMT;
                const uint32_t rowsInTile = ((mValid - m0) < kMT) ? (mValid - m0) : kMT;
                const uint32_t rowsPadded = ((rowsInTile + 15U) / 16U) * 16U;
                const uint32_t mBlocks = rowsPadded / 16U;
                const uint32_t aSubBase = mSub * subTileABytes;

                if (t.actMode == 3U) {
                    SyncPipe<PIPE_V, PIPE_MTE2>();
                    const DataCopyParams addLoad{static_cast<uint16_t>(rowsInTile), static_cast<uint16_t>(kNT / 16U),
                                                 yGap, 0U};
                    DataCopy(addSrcUb, addGm[static_cast<uint64_t>(m0) * nDim + n0], addLoad);
                    SyncPipe<PIPE_MTE2, PIPE_V>();
                }

                MmadParams mul{};
                mul.m = static_cast<uint16_t>(rowsPadded);
                mul.n = static_cast<uint16_t>(kNT);
                mul.k = static_cast<uint16_t>(kKG);
                mul.cmatrixInitVal = true;

                const uint64_t fixGeom = (static_cast<uint64_t>(kNT) << 32U) |
                                         (static_cast<uint64_t>(rowsInTile) << 16U) |
                                         (static_cast<uint64_t>(kNT) << 4U);
                const uint64_t fixConv = (kL0CToUbModeDeqNd << 32U) | static_cast<uint64_t>(rowsPadded);

                if (!bResident) {
                    DataCopy(bL1[0U], wGm[static_cast<uint64_t>(np * kGroups) * kBL0Bytes], kBL0Bytes);
                    SetSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(0U);
                }

                for (uint32_t g = 0U; g < kGroups; ++g) {
                    const uint32_t cur = g & 1U;
                    const uint32_t nxt = cur ^ 1U;

                    if (!bResident) {
                        if (g + 1U < kGroups) {
                            if (g >= 1U) {
                                WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(nxt);
                            }
                            DataCopy(bL1[nxt * kBL0Bytes],
                                     wGm[static_cast<uint64_t>(np * kGroups + g + 1U) * kBL0Bytes], kBL0Bytes);
                            SetSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(nxt);
                        }
                        WaitSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(cur);
                    }

                    if (g >= 2U) {
                        WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(cur);
                    }
                    for (uint32_t mb = 0U; mb < mBlocks; ++mb) {
                        LoadData(aL0[cur * kAL0Bytes + mb * kKGFrac * kFracBytes],
                                 aL1[aSubBase + ((g * kKGFrac) * kMTFrac + mb) * kFracBytes], loadA);
                    }
                    if (bResident) {
                        LoadData(bL0[cur * kBL0Bytes], bL1[bSlot * bPanelBytes + g * kBL0Bytes], loadB);
                    } else {
                        LoadData(bL0[cur * kBL0Bytes], bL1[cur * kBL0Bytes], loadB);
                        SetSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(cur);
                    }
                    SetSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID2, EVENT_ID3>(cur);

                    if (g >= 2U) {
                        WaitSlotFlag<PIPE_FIX, PIPE_M, EVENT_ID4, EVENT_ID5>(cur);
                    }
                    WaitSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID2, EVENT_ID3>(cur);
                    Mmad(cL0[cur * kTileElems], aL0[cur * kAL0Bytes], bL0[cur * kBL0Bytes], mul);
                    if (rowsPadded == 16U) {
                        PipeBarrier<PIPE_M>();
                    }
                    SetSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(cur);
                    SetSlotFlag<PIPE_M, PIPE_FIX, EVENT_ID4, EVENT_ID5>(cur);

                    if (g >= 2U) {
                        WaitSlotFlag<PIPE_V, PIPE_FIX, EVENT_ID6, EVENT_ID7>(cur);
                    }
                    WaitSlotFlag<PIPE_M, PIPE_FIX, EVENT_ID4, EVENT_ID5>(cur);
                    copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ half*>(deqUb[cur * kTileElems].GetPhyAddr()),
                                         reinterpret_cast<__cc__ int32_t*>(cL0[cur * kTileElems].GetPhyAddr()), fixGeom,
                                         fixConv);
                    SetSlotFlag<PIPE_FIX, PIPE_M, EVENT_ID4, EVENT_ID5>(cur);
                    SetSlotFlag<PIPE_FIX, PIPE_V, EVENT_ID6, EVENT_ID7>(cur);

                    WaitSlotFlag<PIPE_FIX, PIPE_V, EVENT_ID6, EVENT_ID7>(cur);
                    __ubuf__ float* xScRow = reinterpret_cast<__ubuf__ float*>(xScaleUb.GetPhyAddr()) +
                                             g * chunkStride + mSub * kMT;
                    const uint32_t rowsEven = (rowsInTile + 1U) & ~1U;
                    if (g == 0U) {
                        VF_CALL<AccumGroupFp32VF<true>>(
                            reinterpret_cast<__ubuf__ float*>(accF32.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ half*>(deqUb[cur * kTileElems].GetPhyAddr()), xScRow, rowsEven);
                    } else {
                        VF_CALL<AccumGroupFp32VF<false>>(
                            reinterpret_cast<__ubuf__ float*>(accF32.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ half*>(deqUb[cur * kTileElems].GetPhyAddr()), xScRow, rowsEven);
                    }
                    SetSlotFlag<PIPE_V, PIPE_FIX, EVENT_ID6, EVENT_ID7>(cur);
                }

                if (kGroups >= 2U) {
                    if (!bResident) {
                        WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(0U);
                        WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(1U);
                    }
                    WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(0U);
                    WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(1U);
                    WaitSlotFlag<PIPE_FIX, PIPE_M, EVENT_ID4, EVENT_ID5>(0U);
                    WaitSlotFlag<PIPE_FIX, PIPE_M, EVENT_ID4, EVENT_ID5>(1U);
                    WaitSlotFlag<PIPE_V, PIPE_FIX, EVENT_ID6, EVENT_ID7>(0U);
                    WaitSlotFlag<PIPE_V, PIPE_FIX, EVENT_ID6, EVENT_ID7>(1U);
                } else {
                    if (!bResident) {
                        WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(0U);
                    }
                    WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(0U);
                    WaitSlotFlag<PIPE_FIX, PIPE_M, EVENT_ID4, EVENT_ID5>(0U);
                    WaitSlotFlag<PIPE_V, PIPE_FIX, EVENT_ID6, EVENT_ID7>(0U);
                }

                if (t.actMode == 0U) {
                    VF_CALL<Epilogue64x128VF<0U>>(reinterpret_cast<__ubuf__ float*>(accF32.GetPhyAddr()),
                                                  reinterpret_cast<__ubuf__ float*>(biasUb.GetPhyAddr()),
                                                  reinterpret_cast<__ubuf__ half*>(addSrcUb.GetPhyAddr()),
                                                  reinterpret_cast<__ubuf__ half*>(outHalfUb.GetPhyAddr()), rowsInTile);
                } else if (t.actMode == 1U) {
                    VF_CALL<Epilogue64x128VF<1U>>(reinterpret_cast<__ubuf__ float*>(accF32.GetPhyAddr()),
                                                  reinterpret_cast<__ubuf__ float*>(biasUb.GetPhyAddr()),
                                                  reinterpret_cast<__ubuf__ half*>(addSrcUb.GetPhyAddr()),
                                                  reinterpret_cast<__ubuf__ half*>(outHalfUb.GetPhyAddr()), rowsInTile);
                } else if (t.actMode == 2U) {
                    VF_CALL<Epilogue64x128VF<2U>>(reinterpret_cast<__ubuf__ float*>(accF32.GetPhyAddr()),
                                                  reinterpret_cast<__ubuf__ float*>(biasUb.GetPhyAddr()),
                                                  reinterpret_cast<__ubuf__ half*>(addSrcUb.GetPhyAddr()),
                                                  reinterpret_cast<__ubuf__ half*>(outHalfUb.GetPhyAddr()), rowsInTile);
                } else {
                    VF_CALL<Epilogue64x128VF<3U>>(reinterpret_cast<__ubuf__ float*>(accF32.GetPhyAddr()),
                                                  reinterpret_cast<__ubuf__ float*>(biasUb.GetPhyAddr()),
                                                  reinterpret_cast<__ubuf__ half*>(addSrcUb.GetPhyAddr()),
                                                  reinterpret_cast<__ubuf__ half*>(outHalfUb.GetPhyAddr()), rowsInTile);
                }
                SyncPipe<PIPE_V, PIPE_MTE3>();
                const DataCopyParams yStore{static_cast<uint16_t>(rowsInTile), static_cast<uint16_t>(kNT / 16U), 0U,
                                            yGap};
                DataCopy(yGm[static_cast<uint64_t>(m0) * nDim + n0], outHalfUb, yStore);
                SyncPipe<PIPE_MTE3, PIPE_V>();
            }
            if (bResident) {
                SetSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(bSlot);
            }
        }

        if (bResident) {
            if (nPanels >= 2U) {
                WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(0U);
                WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(1U);
            } else {
                WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(0U);
            }
        }
        SyncPipe<PIPE_MTE1, PIPE_MTE3>();
        SyncPipe<PIPE_MTE3, PIPE_MTE2>();
        SyncPipe<PIPE_V, PIPE_MTE2>();
        SyncPipe<PIPE_FIX, PIPE_MTE2>();
    }

    if (fbuf != nullptr) {
        AscendCUtils::FreeTemporaryFbBuffer<uint64_t>(fbuf);
    }
}

__aicore__ inline void RunVitLinearW8a8FullK(GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR wScaleAddr, GM_ADDR biasAddr,
                                             GM_ADDR addAddr, GM_ADDR ctrlAddr, GM_ADDR yAddr,
                                             const VisionLinearW8a8Tiling& t)
{
    const uint32_t mValid = ResolveValidRows(ctrlAddr, t);
    if (mValid == 0U) {
        return;
    }
    const uint32_t kDim = t.kDim;
    const uint32_t nDim = t.nDim;
    const uint32_t kGroups = kDim / kKG;
    const uint32_t nPanels = nDim / kNT;
    const uint32_t bPanelBytes = kNT * kDim;
    const uint32_t subTileABytes = kMT * kDim;
    const uint32_t mPaddedAll = ((mValid + kMT - 1U) / kMT) * kMT;

    const bool bResident = (2U * bPanelBytes <= kBL1CapBytes);
    constexpr uint32_t kMaxRowChunk = 1024U;
    uint32_t mChunk = (kAL1CapBytes / subTileABytes) * kMT;
    if (mChunk > kMaxRowChunk) {
        mChunk = kMaxRowChunk;
    }
    if (mChunk < kMT) {
        mChunk = kMT;
    }
    if (mChunk > mPaddedAll) {
        mChunk = mPaddedAll;
    }

    GlobalTensor<half> xGm, addGm, yGm;
    GlobalTensor<int8_t> wGm;
    GlobalTensor<uint64_t> wScaleGm;
    GlobalTensor<float> biasGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xAddr));
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(wAddr));
    wScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(wScaleAddr));
    biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(biasAddr));
    if (t.actMode == 3U) {
        addGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(addAddr));
    }
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(yAddr));

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    LocalMemAllocator<Hardware::UB> ub;

    auto aL1 = l1.Alloc<TPosition::A1, int8_t>(kAL1CapBytes);
    auto bL1 = l1.Alloc<TPosition::B1, int8_t>(kBL1CapBytes);
    auto scaleL1 = l1.Alloc<TPosition::A1, uint64_t>(2U * kNT);

    auto aL0 = l0a.Alloc<TPosition::A2, int8_t>(2U * kAL0Bytes);
    auto bL0 = l0b.Alloc<TPosition::B2, int8_t>(2U * kBL0Bytes);
    auto cL0 = l0c.Alloc<TPosition::CO1, int32_t>(kTileElems);

    // UB layout (92.5 KiB <= 128 KiB):
    //   [0,    20K): Phase 1 double-buffered scratch (xHalf 8K, qHalf 8K, qI8 4K)
    //   [20K,  36K): deqUb (16K half)
    //   [36K,  52K): outHalfUb (16K half)
    //   [52K,  68K): addSrcUb (16K half)
    //   [68K,  72K): rowMaxUb (1024 float)
    //   [72K,  76K): rowScaleUb (1024 float)
    //   [76K,  80K): rowInvUb (1024 float)
    //   [80K,  80.5K): biasUb (128 float)
    auto ubF = ub.Alloc<TPosition::VECCALC, float>(20608U);
    auto p1XHalf = ubF[0U].ReinterpretCast<half>();
    auto p1QHalf = ubF[2048U].ReinterpretCast<half>();
    auto p1QI8 = ubF[4096U].ReinterpretCast<int8_t>();
    auto deqUb = ubF[5120U].ReinterpretCast<half>();
    auto outHalfUb = ubF[9216U].ReinterpretCast<half>();
    auto addSrcUb = ubF[13312U].ReinterpretCast<half>();
    auto rowMaxUb = ubF[17408U];
    auto rowScaleUb = ubF[18432U];
    auto rowInvUb = ubF[19456U];
    auto biasUb = ubF[20480U];

    set_loop3_para(1ULL);
    __fbuf__ uint64_t* fbuf = AscendCUtils::GetTemporaryFbBufferAddr<uint64_t>(0, kNT);
    const uint64_t fpcSlot0 = (reinterpret_cast<uint64_t>(fbuf) >> 7U) << 8U;
    set_fpc(fpcSlot0);
    PipeBarrier<PIPE_FIX>();

    constexpr uint64_t kL0CToUbModeDeqNd = static_cast<uint64_t>(0x800U) |
                                           (static_cast<uint64_t>(QuantMode_t::VDEQF16) << 2U);
    constexpr uint16_t kFbufBursts = static_cast<uint16_t>((kNT * sizeof(uint64_t)) / 128U);
    const uint16_t xSrcGap = static_cast<uint16_t>((kDim - kKG) / 16U);
    const uint16_t yGap = static_cast<uint16_t>((nDim - kNT) / 16U);
    const DataCopyParams packFrac{16U, 1U, 3U, 0U};

    LoadData2DParams loadA{};
    loadA.repeatTimes = static_cast<uint8_t>(kKGFrac);
    loadA.srcStride = static_cast<uint16_t>(kMTFrac);

    LoadData2DParams loadB{};
    loadB.repeatTimes = static_cast<uint8_t>(kKGFrac * kNTFrac);
    loadB.srcStride = 1U;

    constexpr uint32_t kBurstG = 2U; // 32 KiB MTE2 burst for non-resident B panels (dav-l300 silicon-safe)

    for (uint32_t mChunkBase = 0U; mChunkBase < mValid; mChunkBase += mChunk) {
        const uint32_t chunkValidRows = ((mValid - mChunkBase) < mChunk) ? (mValid - mChunkBase) : mChunk;
        const uint32_t numSubTiles = (chunkValidRows + kMT - 1U) / kMT;
        const uint32_t chunkStride = numSubTiles * kMT;

        // Phase 1A: Compute global per-row max_abs across full K
        uint32_t p1aIdx = 0U;
        for (uint32_t mSub = 0U; mSub < numSubTiles; ++mSub) {
            const uint32_t subRows = ((chunkValidRows - mSub * kMT) < kMT) ? (chunkValidRows - mSub * kMT) : kMT;
            const uint32_t subMBlocks = (subRows + 15U) / 16U;
            for (uint32_t mb = 0U; mb < subMBlocks; ++mb) {
                const uint32_t mbBase = mb * 16U;
                const uint32_t mbRows = ((subRows - mbBase) < 16U) ? (subRows - mbBase) : 16U;
                const uint32_t rowInChunk = mSub * kMT + mbBase;
                for (uint32_t g = 0U; g < kGroups; ++g) {
                    const uint32_t slot = p1aIdx & 1U;
                    const uint32_t bufOff = slot * (16U * kKG);
                    if (p1aIdx >= 2U) {
                        WaitSlotFlag<PIPE_V, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(slot);
                    }
                    DataCopyParams loadX{static_cast<uint16_t>(mbRows), static_cast<uint16_t>(kKG / 16U), xSrcGap, 0U};
                    DataCopy(p1XHalf[bufOff], xGm[static_cast<uint64_t>(mChunkBase + rowInChunk) * kDim + g * kKG],
                             loadX);
                    SetSlotFlag<PIPE_MTE2, PIPE_V, EVENT_ID2, EVENT_ID3>(slot);

                    WaitSlotFlag<PIPE_MTE2, PIPE_V, EVENT_ID2, EVENT_ID3>(slot);
                    if (g == 0U) {
                        VF_CALL<UpdateRowMax16x128VF<true>>(
                            reinterpret_cast<__ubuf__ half*>(p1XHalf[bufOff].GetPhyAddr()),
                            reinterpret_cast<__ubuf__ float*>(rowMaxUb.GetPhyAddr()), mbRows, rowInChunk);
                    } else {
                        VF_CALL<UpdateRowMax16x128VF<false>>(
                            reinterpret_cast<__ubuf__ half*>(p1XHalf[bufOff].GetPhyAddr()),
                            reinterpret_cast<__ubuf__ float*>(rowMaxUb.GetPhyAddr()), mbRows, rowInChunk);
                    }
                    PipeBarrier<PIPE_V>();
                    SetSlotFlag<PIPE_V, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(slot);
                    ++p1aIdx;
                }
            }
        }
        if (p1aIdx >= 2U) {
            WaitSlotFlag<PIPE_V, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(0U);
            WaitSlotFlag<PIPE_V, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(1U);
        } else if (p1aIdx == 1U) {
            WaitSlotFlag<PIPE_V, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(0U);
        }
        PipeBarrier<PIPE_V>();
        VF_CALL<FinalizeRowScalesVF>(reinterpret_cast<__ubuf__ float*>(rowMaxUb.GetPhyAddr()),
                                     reinterpret_cast<__ubuf__ float*>(rowScaleUb.GetPhyAddr()),
                                     reinterpret_cast<__ubuf__ float*>(rowInvUb.GetPhyAddr()), chunkStride);
        PipeBarrier<PIPE_V>();

        // Phase 1B: Quantize chunkValidRows x kDim using global rowInvUb -> aL1
        uint32_t p1bIdx = 0U;
        for (uint32_t mSub = 0U; mSub < numSubTiles; ++mSub) {
            const uint32_t subRows = ((chunkValidRows - mSub * kMT) < kMT) ? (chunkValidRows - mSub * kMT) : kMT;
            const uint32_t subMBlocks = (subRows + 15U) / 16U;
            const uint32_t aSubBase = mSub * subTileABytes;
            for (uint32_t g = 0U; g < kGroups; ++g) {
                const uint32_t k0 = g * kKG;
                for (uint32_t mb = 0U; mb < subMBlocks; ++mb) {
                    const uint32_t slot = p1bIdx & 1U;
                    const uint32_t bufOff = slot * (16U * kKG);
                    const uint32_t mbBase = mb * 16U;
                    const uint32_t mbRows = ((subRows - mbBase) < 16U) ? (subRows - mbBase) : 16U;
                    const uint32_t rowInChunk = mSub * kMT + mbBase;

                    if (p1bIdx >= 2U) {
                        WaitSlotFlag<PIPE_V, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(slot);
                    }
                    DataCopyParams loadX{static_cast<uint16_t>(mbRows), static_cast<uint16_t>(kKG / 16U), xSrcGap, 0U};
                    DataCopy(p1XHalf[bufOff], xGm[static_cast<uint64_t>(mChunkBase + rowInChunk) * kDim + k0], loadX);
                    SetSlotFlag<PIPE_MTE2, PIPE_V, EVENT_ID2, EVENT_ID3>(slot);

                    if (p1bIdx >= 2U) {
                        WaitSlotFlag<PIPE_MTE3, PIPE_V, EVENT_ID4, EVENT_ID5>(slot);
                    }
                    WaitSlotFlag<PIPE_MTE2, PIPE_V, EVENT_ID2, EVENT_ID3>(slot);
                    VF_CALL<Quantize16x128FixedScaleVF>(reinterpret_cast<__ubuf__ half*>(p1XHalf[bufOff].GetPhyAddr()),
                                                        reinterpret_cast<__ubuf__ half*>(p1QHalf[bufOff].GetPhyAddr()),
                                                        reinterpret_cast<__ubuf__ float*>(rowInvUb.GetPhyAddr()),
                                                        mbRows, rowInChunk);
                    PipeBarrier<PIPE_V>();
                    Cast(p1QI8[bufOff], p1QHalf[bufOff], RoundMode::CAST_RINT, 16U * kKG);
                    SetSlotFlag<PIPE_V, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(slot);
                    SetSlotFlag<PIPE_V, PIPE_MTE3, EVENT_ID6, EVENT_ID7>(slot);

                    WaitSlotFlag<PIPE_V, PIPE_MTE3, EVENT_ID6, EVENT_ID7>(slot);
                    for (uint32_t kf = 0U; kf < kKGFrac; ++kf) {
                        const uint32_t dstOff = aSubBase + ((g * kKGFrac + kf) * kMTFrac + mb) * kFracBytes;
                        DataCopy(aL1[dstOff], p1QI8[bufOff + kf * kFracK], packFrac);
                    }
                    SetSlotFlag<PIPE_MTE3, PIPE_V, EVENT_ID4, EVENT_ID5>(slot);
                    ++p1bIdx;
                }
            }
        }
        if (p1bIdx >= 2U) {
            WaitSlotFlag<PIPE_V, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(0U);
            WaitSlotFlag<PIPE_V, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(1U);
            WaitSlotFlag<PIPE_MTE3, PIPE_V, EVENT_ID4, EVENT_ID5>(0U);
            WaitSlotFlag<PIPE_MTE3, PIPE_V, EVENT_ID4, EVENT_ID5>(1U);
        } else if (p1bIdx == 1U) {
            WaitSlotFlag<PIPE_V, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(0U);
            WaitSlotFlag<PIPE_MTE3, PIPE_V, EVENT_ID4, EVENT_ID5>(0U);
        }
        SyncPipe<PIPE_MTE3, PIPE_MTE1>();
        SyncPipe<PIPE_V, PIPE_MTE2>();

        // Phase 2: Full-K single-pass L0C accumulation -> 1x FIXP -> 1x fused EpilogueFullK64x128VF
        if (bResident) {
            DataCopy(bL1[0U], wGm[0U], bPanelBytes);
            SetSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(0U);
        }

        for (uint32_t np = 0U; np < nPanels; ++np) {
            const uint32_t n0 = np * kNT;
            const uint32_t bSlot = np & 1U;
            const uint32_t bNext = bSlot ^ 1U;

            SyncPipe<PIPE_V, PIPE_MTE2>();
            SyncPipe<PIPE_FIX, PIPE_MTE2>();
            DataCopy(scaleL1[bSlot * kNT], wScaleGm[n0], kNT);
            DataCopy(biasUb, biasGm[n0], kNT);
            SyncPipe<PIPE_MTE2, PIPE_FIX>();
            SyncPipe<PIPE_MTE2, PIPE_V>();
            PipeBarrier<PIPE_FIX>();
            copy_cbuf_to_fbuf(fbuf, reinterpret_cast<__cbuf__ uint64_t*>(scaleL1[bSlot * kNT].GetPhyAddr()), 1U,
                              kFbufBursts, 0U, 0U);
            PipeBarrier<PIPE_FIX>();

            if (bResident) {
                if (np + 1U < nPanels) {
                    if (np >= 1U) {
                        WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(bNext);
                    }
                    DataCopy(bL1[bNext * bPanelBytes], wGm[static_cast<uint64_t>(np + 1U) * bPanelBytes], bPanelBytes);
                    SetSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(bNext);
                }
                WaitSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(bSlot);
            }

            for (uint32_t mSub = 0U; mSub < numSubTiles; ++mSub) {
                const uint32_t m0 = mChunkBase + mSub * kMT;
                const uint32_t rowsInTile = ((mValid - m0) < kMT) ? (mValid - m0) : kMT;
                const uint32_t rowsPadded = ((rowsInTile + 15U) / 16U) * 16U;
                const uint32_t mBlocks = rowsPadded / 16U;
                const uint32_t aSubBase = mSub * subTileABytes;

                if (t.actMode == 3U) {
                    SyncPipe<PIPE_V, PIPE_MTE2>();
                    const DataCopyParams addLoad{static_cast<uint16_t>(rowsInTile), static_cast<uint16_t>(kNT / 16U),
                                                 yGap, 0U};
                    DataCopy(addSrcUb, addGm[static_cast<uint64_t>(m0) * nDim + n0], addLoad);
                    SyncPipe<PIPE_MTE2, PIPE_V>();
                }

                MmadParams mul{};
                mul.m = static_cast<uint16_t>(rowsPadded);
                mul.n = static_cast<uint16_t>(kNT);
                mul.k = static_cast<uint16_t>(kKG);

                if (bResident) {
                    for (uint32_t g = 0U; g < kGroups; ++g) {
                        const uint32_t cur = g & 1U;
                        if (g >= 2U) {
                            WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(cur);
                        }
                        for (uint32_t mb = 0U; mb < mBlocks; ++mb) {
                            LoadData(aL0[cur * kAL0Bytes + mb * kKGFrac * kFracBytes],
                                     aL1[aSubBase + ((g * kKGFrac) * kMTFrac + mb) * kFracBytes], loadA);
                        }
                        LoadData(bL0[cur * kBL0Bytes], bL1[bSlot * bPanelBytes + g * kBL0Bytes], loadB);
                        SetSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID2, EVENT_ID3>(cur);

                        WaitSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID2, EVENT_ID3>(cur);
                        mul.cmatrixInitVal = (g == 0U);
                        Mmad(cL0, aL0[cur * kAL0Bytes], bL0[cur * kBL0Bytes], mul);
                        PipeBarrier<PIPE_M>();
                        SetSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(cur);
                    }
                    if (kGroups >= 2U) {
                        WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(0U);
                        WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(1U);
                    } else {
                        WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(0U);
                    }
                } else {
                    // 64 KiB batched MTE2 bursts (kBurstG=4) double-buffered into bL1
                    const uint32_t numBursts = (kGroups + kBurstG - 1U) / kBurstG;
                    const uint32_t firstCnt = (kGroups < kBurstG) ? kGroups : kBurstG;
                    DataCopy(bL1[0U], wGm[static_cast<uint64_t>(np * kGroups) * kBL0Bytes], firstCnt * kBL0Bytes);
                    SetSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(0U);

                    uint32_t gGlobal = 0U;
                    for (uint32_t bi = 0U; bi < numBursts; ++bi) {
                        const uint32_t bs = bi & 1U;
                        const uint32_t bn = bs ^ 1U;
                        const uint32_t gStart = bi * kBurstG;
                        const uint32_t gCnt = ((kGroups - gStart) < kBurstG) ? (kGroups - gStart) : kBurstG;

                        if (bi + 1U < numBursts) {
                            if (bi >= 1U) {
                                WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(bn);
                            }
                            const uint32_t nStart = (bi + 1U) * kBurstG;
                            const uint32_t nCnt = ((kGroups - nStart) < kBurstG) ? (kGroups - nStart) : kBurstG;
                            DataCopy(bL1[bn * kBurstG * kBL0Bytes],
                                     wGm[static_cast<uint64_t>(np * kGroups + nStart) * kBL0Bytes], nCnt * kBL0Bytes);
                            SetSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(bn);
                        }

                        WaitSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(bs);
                        for (uint32_t lg = 0U; lg < gCnt; ++lg) {
                            const uint32_t g = gStart + lg;
                            const uint32_t cur = gGlobal & 1U;
                            if (gGlobal >= 2U) {
                                WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(cur);
                            }
                            for (uint32_t mb = 0U; mb < mBlocks; ++mb) {
                                LoadData(aL0[cur * kAL0Bytes + mb * kKGFrac * kFracBytes],
                                         aL1[aSubBase + ((g * kKGFrac) * kMTFrac + mb) * kFracBytes], loadA);
                            }
                            LoadData(bL0[cur * kBL0Bytes], bL1[(bs * kBurstG + lg) * kBL0Bytes], loadB);
                            SetSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID2, EVENT_ID3>(cur);

                            WaitSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID2, EVENT_ID3>(cur);
                            mul.cmatrixInitVal = (g == 0U);
                            Mmad(cL0, aL0[cur * kAL0Bytes], bL0[cur * kBL0Bytes], mul);
                            PipeBarrier<PIPE_M>();
                            SetSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(cur);
                            ++gGlobal;
                        }
                        SetSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(bs);
                    }
                    if (numBursts >= 2U) {
                        WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(0U);
                        WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(1U);
                    } else {
                        WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(0U);
                    }
                    if (kGroups >= 2U) {
                        WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(0U);
                        WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(1U);
                    } else {
                        WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(0U);
                    }
                }

                // Single FIXP + Single fused Epilogue for entire K!
                SyncPipe<PIPE_M, PIPE_FIX>();
                const uint64_t fixGeom = (static_cast<uint64_t>(kNT) << 32U) |
                                         (static_cast<uint64_t>(rowsInTile) << 16U) |
                                         (static_cast<uint64_t>(kNT) << 4U);
                const uint64_t fixConv = (kL0CToUbModeDeqNd << 32U) | static_cast<uint64_t>(rowsPadded);
                copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ half*>(deqUb.GetPhyAddr()),
                                     reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()), fixGeom, fixConv);
                SyncPipe<PIPE_FIX, PIPE_V>();

                __ubuf__ float* xScRow = reinterpret_cast<__ubuf__ float*>(rowScaleUb.GetPhyAddr()) + mSub * kMT;
                if (t.actMode == 0U) {
                    VF_CALL<EpilogueFullK64x128VF<0U>>(reinterpret_cast<__ubuf__ half*>(deqUb.GetPhyAddr()), xScRow,
                                                       reinterpret_cast<__ubuf__ float*>(biasUb.GetPhyAddr()),
                                                       reinterpret_cast<__ubuf__ half*>(addSrcUb.GetPhyAddr()),
                                                       reinterpret_cast<__ubuf__ half*>(outHalfUb.GetPhyAddr()),
                                                       rowsInTile);
                } else if (t.actMode == 1U) {
                    VF_CALL<EpilogueFullK64x128VF<1U>>(reinterpret_cast<__ubuf__ half*>(deqUb.GetPhyAddr()), xScRow,
                                                       reinterpret_cast<__ubuf__ float*>(biasUb.GetPhyAddr()),
                                                       reinterpret_cast<__ubuf__ half*>(addSrcUb.GetPhyAddr()),
                                                       reinterpret_cast<__ubuf__ half*>(outHalfUb.GetPhyAddr()),
                                                       rowsInTile);
                } else if (t.actMode == 2U) {
                    VF_CALL<EpilogueFullK64x128VF<2U>>(reinterpret_cast<__ubuf__ half*>(deqUb.GetPhyAddr()), xScRow,
                                                       reinterpret_cast<__ubuf__ float*>(biasUb.GetPhyAddr()),
                                                       reinterpret_cast<__ubuf__ half*>(addSrcUb.GetPhyAddr()),
                                                       reinterpret_cast<__ubuf__ half*>(outHalfUb.GetPhyAddr()),
                                                       rowsInTile);
                } else {
                    VF_CALL<EpilogueFullK64x128VF<3U>>(reinterpret_cast<__ubuf__ half*>(deqUb.GetPhyAddr()), xScRow,
                                                       reinterpret_cast<__ubuf__ float*>(biasUb.GetPhyAddr()),
                                                       reinterpret_cast<__ubuf__ half*>(addSrcUb.GetPhyAddr()),
                                                       reinterpret_cast<__ubuf__ half*>(outHalfUb.GetPhyAddr()),
                                                       rowsInTile);
                }
                SyncPipe<PIPE_V, PIPE_FIX>();
                SyncPipe<PIPE_V, PIPE_MTE3>();
                const DataCopyParams yStore{static_cast<uint16_t>(rowsInTile), static_cast<uint16_t>(kNT / 16U), 0U,
                                            yGap};
                DataCopy(yGm[static_cast<uint64_t>(m0) * nDim + n0], outHalfUb, yStore);
                SyncPipe<PIPE_MTE3, PIPE_V>();
                SyncPipe<PIPE_FIX, PIPE_M>();
            }
            if (bResident) {
                SetSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(bSlot);
            }
        }

        if (bResident) {
            if (nPanels >= 2U) {
                WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(0U);
                WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(1U);
            } else {
                WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(0U);
            }
        }
        SyncPipe<PIPE_MTE1, PIPE_MTE3>();
        SyncPipe<PIPE_MTE3, PIPE_MTE2>();
        SyncPipe<PIPE_V, PIPE_MTE2>();
        SyncPipe<PIPE_FIX, PIPE_MTE2>();
    }

    if (fbuf != nullptr) {
        AscendCUtils::FreeTemporaryFbBuffer<uint64_t>(fbuf);
    }
}

} // namespace VisionLinearW8a8Impl

extern "C" __global__ __aicore__ void vision_linear_w8a8_local_lm(GM_ADDR x, GM_ADDR wNz, GM_ADDR wScale, GM_ADDR bias,
                                                                  GM_ADDR addSrc, GM_ADDR ctrl, GM_ADDR y,
                                                                  GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::InitSocState();
    REGISTER_TILING_DEFAULT(VisionLinearW8a8Tiling);
    GET_TILING_DATA(t, tiling);
    static_cast<void>(workspace);
    if ((GetBlockIdx() != 0U) || (x == nullptr) || (wNz == nullptr) || (wScale == nullptr) || (bias == nullptr) ||
        (y == nullptr) || ((t.actMode == 3U) && (addSrc == nullptr)) || (t.mMax == 0U) || (t.kDim == 0U) ||
        (t.nDim == 0U) || (t.rowDiv == 0U) || ((t.kDim % 128U) != 0U) || ((t.nDim % 128U) != 0U)) {
        return;
    }
    if (TILING_KEY_IS(1)) {
        VisionLinearW8a8Impl::RunVitLinearW8a8FullK(x, wNz, wScale, bias, addSrc, ctrl, y, t);
    } else if (TILING_KEY_IS(0)) {
        VisionLinearW8a8Impl::RunVitLinearW8a8(x, wNz, wScale, bias, addSrc, ctrl, y, t);
    }
}
