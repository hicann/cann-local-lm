// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include "vision_rope_attn_tiling.h"
#include <cce_aicore_intrinsics.h>

using namespace AscendC;

namespace VisionRopeAttnImpl {
namespace Reg = MicroAPI;

constexpr uint32_t kHeads = 16U;
constexpr uint32_t kHeadDim = 72U;
constexpr uint32_t kHalfDim = 36U;
constexpr uint32_t kHeadDimPad = 80U;           // 5 * 16
constexpr uint32_t kDFrac = kHeadDimPad / 16U;  // 5
constexpr uint32_t kHidden = kHeads * kHeadDim; // 1152
constexpr uint32_t kQkvDim = 3U * kHidden;      // 3456

constexpr uint32_t kBatch = 16U;        // 16-token vectorized Phase 1/3 batch (2560 B/head)
constexpr uint32_t kBM = 64U;           // 4 * 16 query rows
constexpr uint32_t kBMFrac = kBM / 16U; // 4
constexpr uint32_t kBK = 128U;          // 8 * 16 key/value rows
constexpr uint32_t kBKFrac = kBK / 16U; // 8
constexpr uint32_t kLanesF32 = 64U;
constexpr uint32_t kMaxResidentKvTiles = 8U; // 8 * 128 = 1024 patches (320 KiB/head K+V)

constexpr float kNegInf = -1.0e30f;
constexpr float kValidMaxThreshold = -0.5e30f;

constexpr FixpipeConfig kRowMajor(CO2Layout::ROW_MAJOR);

constexpr Reg::CastTrait kH2F{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                              RoundMode::CAST_NONE};
constexpr Reg::CastTrait kF2H{Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                              RoundMode::CAST_RINT};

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

// =============================================================================
// PHASE 1 VECTOR KERNELS (Exact UB->Reg vgather2, ZERO scalar loops)
// =============================================================================
template <bool kApplyScale>
__simd_vf__ inline void RopeBatch16V2VF(__ubuf__ half* workPtr, __ubuf__ half* cosRaw, __ubuf__ half* sinRaw,
                                        __ubuf__ half* scratchH, __ubuf__ half* stagePtr, uint32_t validInBatch,
                                        float scale)
{
    auto allH = Reg::CreateMask<half>();
    auto allI16 = Reg::CreateMask<int16_t>();
    auto allU16 = Reg::CreateMask<uint16_t>();
    uint32_t c36 = kHalfDim;
    auto mask36F = Reg::UpdateMask<float>(c36);
    uint32_t c72 = kHeadDim;
    auto mask72H = Reg::UpdateMask<half>(c72);
    uint32_t c80 = kHeadDimPad;
    auto mask80H = Reg::UpdateMask<half>(c80);

    Reg::RegTensor<int16_t> ar, halfAr, add28;
    Reg::RegTensor<uint16_t> const120, idxPack;
    Reg::MaskReg mLt36, mLt72;
    Reg::Arange(ar, int16_t(0));
    Reg::ShiftRights(halfAr, ar, int16_t(1), allI16); // [0,0,1,1,...,63,63]
    auto& halfArU = reinterpret_cast<Reg::RegTensor<uint16_t>&>(halfAr);

    // Pack index for scratchH: [0..35] -> 0..35 (y0), [36..71] -> 64..99 (y1), [72..79] -> 120 (zero)
    Reg::Adds(add28, ar, int16_t(28), allI16); // 36+28=64 .. 71+28=99
    Reg::Duplicate(const120, uint16_t(120), allU16);
    Reg::Compares<int16_t, CMPMODE::LT>(mLt36, ar, int16_t(36), allI16);
    Reg::Compares<int16_t, CMPMODE::LT>(mLt72, ar, int16_t(72), allI16);
    Reg::RegTensor<uint16_t> tmpPack;
    Reg::Select<uint16_t>(tmpPack, reinterpret_cast<Reg::RegTensor<uint16_t>&>(ar),
                          reinterpret_cast<Reg::RegTensor<uint16_t>&>(add28), mLt36);
    Reg::Select<uint16_t>(idxPack, tmpPack, const120, mLt72);

    // Pre-zero scratchH[0..127] (lane 120 stays 0.0h for 72->80 zero pad)
    Reg::RegTensor<half> zeroH;
    Reg::Duplicate(zeroH, static_cast<half>(0.0f), allH);
    Reg::StoreAlign(scratchH, zeroH, allH);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    for (uint32_t lt = 0U; lt < validInBatch; ++lt) {
        Reg::RegTensor<uint16_t> csIdx0, csIdx1;
        Reg::Adds(csIdx0, halfArU, static_cast<uint16_t>(lt * kHeadDim), allU16);
        Reg::Adds(csIdx1, csIdx0, static_cast<uint16_t>(kHalfDim), allU16);

        Reg::RegTensor<half> c0H, c1H, s0H, s1H;
        Reg::RegTensor<float> c0, c1, s0, s1;
        Reg::Gather(c0H, cosRaw, csIdx0, mask72H);
        Reg::Gather(c1H, cosRaw, csIdx1, mask72H);
        Reg::Gather(s0H, sinRaw, csIdx0, mask72H);
        Reg::Gather(s1H, sinRaw, csIdx1, mask72H);
        Reg::Cast<float, half, kH2F>(c0, c0H, mask36F);
        Reg::Cast<float, half, kH2F>(c1, c1H, mask36F);
        Reg::Cast<float, half, kH2F>(s0, s0H, mask36F);
        Reg::Cast<float, half, kH2F>(s1, s1H, mask36F);

        __ubuf__ half* tokRow = workPtr + lt * kHidden;
        for (uint32_t h = 0U; h < kHeads; ++h) {
            Reg::RegTensor<uint16_t> xIdx0, xIdx1;
            Reg::Adds(xIdx0, halfArU, static_cast<uint16_t>(h * kHeadDim), allU16);
            Reg::Adds(xIdx1, xIdx0, static_cast<uint16_t>(kHalfDim), allU16);

            Reg::RegTensor<half> x0H, x1H, y0H, y1H, out80;
            Reg::RegTensor<float> x0, x1, y0, y1, tmp;
            Reg::Gather(x0H, tokRow, xIdx0, mask72H);
            Reg::Gather(x1H, tokRow, xIdx1, mask72H);
            Reg::Cast<float, half, kH2F>(x0, x0H, mask36F);
            Reg::Cast<float, half, kH2F>(x1, x1H, mask36F);

            Reg::Mul(y0, x0, c0, mask36F);
            Reg::Mul(tmp, x1, s0, mask36F);
            Reg::Sub(y0, y0, tmp, mask36F);
            Reg::Mul(y1, x1, c1, mask36F);
            Reg::Mul(tmp, x0, s1, mask36F);
            Reg::Add(y1, y1, tmp, mask36F);

            if constexpr (kApplyScale) {
                Reg::Muls(y0, y0, scale, mask36F);
                Reg::Muls(y1, y1, scale, mask36F);
            }

            Reg::Cast<half, float, kF2H>(y0H, y0, mask36F);
            Reg::Cast<half, float, kF2H>(y1H, y1, mask36F);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(scratchH + 0U, y0H, mask36F);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(scratchH + 64U, y1H, mask36F);
            Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

            Reg::Gather(out80, scratchH, idxPack, mask80H);
            Reg::StoreAlign(stagePtr + (h * kBatch + lt) * kHeadDimPad, out80, mask80H);
        }
    }
    for (uint32_t lt = validInBatch; lt < kBatch; ++lt) {
        for (uint32_t h = 0U; h < kHeads; ++h) {
            Reg::StoreAlign(stagePtr + (h * kBatch + lt) * kHeadDimPad, zeroH, mask80H);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void TransposeVBatch16V2VF(__ubuf__ half* workPtr, __ubuf__ half* stagePtr, uint32_t validInBatch)
{
    auto allH = Reg::CreateMask<half>();
    auto allI16 = Reg::CreateMask<int16_t>();
    auto allU16 = Reg::CreateMask<uint16_t>();
    uint32_t c80 = kHeadDimPad;
    auto mask80H = Reg::UpdateMask<half>(c80);

    Reg::RegTensor<int16_t> ar;
    Reg::MaskReg mLt72;
    Reg::Arange(ar, int16_t(0));
    auto& arU = reinterpret_cast<Reg::RegTensor<uint16_t>&>(ar);
    Reg::Compares<int16_t, CMPMODE::LT>(mLt72, ar, int16_t(72), allI16);

    Reg::RegTensor<half> zeroH;
    Reg::Duplicate(zeroH, static_cast<half>(0.0f), allH);

    for (uint32_t lt = 0U; lt < validInBatch; ++lt) {
        __ubuf__ half* tokRow = workPtr + lt * kHidden;
        for (uint32_t h = 0U; h < kHeads; ++h) {
            Reg::RegTensor<uint16_t> idxH;
            Reg::Adds(idxH, arU, static_cast<uint16_t>(h * kHeadDim), allU16);
            Reg::RegTensor<half> vRaw, out80;
            Reg::Gather(vRaw, tokRow, idxH, mLt72);
            Reg::Select<half>(out80, vRaw, zeroH, mLt72);
            Reg::StoreAlign(stagePtr + (h * kBatch + lt) * kHeadDimPad, out80, mask80H);
        }
    }
    for (uint32_t lt = validInBatch; lt < kBatch; ++lt) {
        for (uint32_t h = 0U; h < kHeads; ++h) {
            Reg::StoreAlign(stagePtr + (h * kBatch + lt) * kHeadDimPad, zeroH, mask80H);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void ZeroHalfSliceVF(__ubuf__ half* dst, uint32_t count)
{
    auto allH = Reg::CreateMask<half>();
    Reg::RegTensor<half> zH;
    Reg::Duplicate(zH, static_cast<half>(0.0f), allH);
    for (uint32_t i = 0U; i < count; i += 128U) {
        Reg::StoreAlign(dst + i, zH, allH);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void ZeroFloatSliceVF(__ubuf__ float* dst, uint32_t count)
{
    auto allF = Reg::CreateMask<float>();
    Reg::RegTensor<float> zF;
    Reg::Duplicate(zF, 0.0f, allF);
    for (uint32_t i = 0U; i < count; i += 64U) {
        Reg::StoreAlign(dst + i, zF, allF);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Phase 3 Vectorized Unpack: [16, kBatch, 80] -> [kBatch, 1152] via split-base vgather2 table.
// Splitting at channel 512 keeps every vgather2.b16 byte offset strictly < 32 KiB
// (lo: max 17,934 B; hi starting at head 7: max 20,622 B), avoiding dav-l300 signed 16-bit offset wrap.
__simd_vf__ inline void UnpackBatch16V2VF(__ubuf__ half* stagePtr, __ubuf__ uint16_t* unpackIdxPtr,
                                          __ubuf__ half* workPtr, uint32_t validInBatch)
{
    constexpr uint32_t kHeadBatchElems = kBatch * kHeadDimPad;
    auto allH = Reg::CreateMask<half>();
    Reg::RegTensor<half> zeroH;
    Reg::Duplicate(zeroH, static_cast<half>(0.0f), allH);

    for (uint32_t lt = 0U; lt < validInBatch; ++lt) {
        __ubuf__ half* outRow = workPtr + lt * kHidden;
        __ubuf__ half* srcBaseLo = stagePtr + lt * kHeadDimPad;
        __ubuf__ half* srcBaseHi = stagePtr + 7U * kHeadBatchElems + lt * kHeadDimPad;
        for (uint32_t c = 0U; c < 512U; c += 128U) {
            Reg::RegTensor<uint16_t> idxV;
            Reg::RegTensor<half> outV;
            Reg::LoadAlign(idxV, unpackIdxPtr + c);
            Reg::Gather(outV, srcBaseLo, idxV, allH);
            Reg::StoreAlign(outRow + c, outV, allH);
        }
        for (uint32_t c = 512U; c < kHidden; c += 128U) {
            Reg::RegTensor<uint16_t> idxV;
            Reg::RegTensor<half> outV;
            Reg::LoadAlign(idxV, unpackIdxPtr + c);
            Reg::Gather(outV, srcBaseHi, idxV, allH);
            Reg::StoreAlign(outRow + c, outV, allH);
        }
    }
    for (uint32_t lt = validInBatch; lt < kBatch; ++lt) {
        __ubuf__ half* outRow = workPtr + lt * kHidden;
        for (uint32_t c = 0U; c < kHidden; c += 128U) {
            Reg::StoreAlign(outRow + c, zeroH, allH);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// =============================================================================
// PHASE 2 VECTOR KERNELS (128-lane native FP16 Softmax + Hoisted FP32 State)
// =============================================================================
__simd_vf__ inline void InitOnlineMetaV2VF(__ubuf__ float* mOld, __ubuf__ float* lAcc)
{
    auto all = Reg::CreateMask<float>();
    Reg::RegTensor<float> negInf, zeroVec;
    Reg::Duplicate(negInf, kNegInf, all);
    Reg::Duplicate(zeroVec, 0.0f, all);
    Reg::StoreAlign(mOld, negInf, all);
    Reg::StoreAlign(lAcc, zeroVec, all);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Native 128-lane FP16 Online Softmax for 64 query rows x 128 keys (1 vector/row),
// 2-row interleaved unrolling, with per-block convex normalization P_norm = exp(S - mTile) / bSum
// so Cube FP16 P_norm @ V is bounded by max|V| (zero L0C FP16 overflow even for large V) and
// full FP32 online state update (alpha, wTile = bSum * exp(mTile - mNew)) hoisted outside the loop.
template <bool ApplyMask, bool IsFirst>
__simd_vf__ inline void OnlineSoftmax128V2VF(__ubuf__ half* sHalf, __ubuf__ half* maskH, __ubuf__ float* metaBase,
                                             uint32_t alphaSlot)
{
    __ubuf__ float* mOld = metaBase;                                              // [64] F32 (0..255B)
    __ubuf__ float* lAcc = metaBase + 64U;                                        // [64] F32 (256..511B)
    __ubuf__ float* alphaOut = metaBase + 128U + alphaSlot * 64U;                 // [2][64] F32 (512..1023B)
    __ubuf__ float* wTileOut = metaBase + 256U + alphaSlot * 64U;                 // [2][64] F32 (1024..1535B)
    __ubuf__ float* tileSumTmp = metaBase + 384U;                                 // [64] F32 (1536..1791B)
    __ubuf__ half* mTileTmpH = reinterpret_cast<__ubuf__ half*>(metaBase + 448U); // [64] F16 (1792..1919B)
    __ubuf__ half* invBSumTmpH = mTileTmpH + 64U;                                 // [64] F16 (1920..2047B)

    auto all = Reg::CreateMask<float>();
    auto allH = Reg::CreateMask<half>();
    auto all16 = Reg::CreateMask<uint16_t>();
    auto oneLane = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    auto oneLaneH = Reg::CreateMask<half, Reg::MaskPattern::VL1>();

    Reg::RegTensor<uint16_t> zeroIdx16;
    Reg::Duplicate(zeroIdx16, uint16_t(0), all16);

    Reg::RegTensor<float> negInf, zeroVec, oneVec;
    Reg::Duplicate(negInf, kNegInf, all);
    Reg::Duplicate(zeroVec, 0.0f, all);
    Reg::Duplicate(oneVec, 1.0f, all);

    Reg::RegTensor<half> negInfH, maxFiniteH, zeroH;
    Reg::Duplicate(negInfH, static_cast<half>(-32768.0f), allH);
    Reg::Duplicate(maxFiniteH, static_cast<half>(65504.0f), allH);
    Reg::Duplicate(zeroH, static_cast<half>(0.0f), allH);

    Reg::MaskReg maskV;
    if constexpr (ApplyMask) {
        Reg::RegTensor<half> mh;
        Reg::LoadAlign(mh, maskH);
        Reg::Compares<half, CMPMODE::GT>(maskV, mh, static_cast<half>(0.0f), allH);
    }

    // Pass 1: tile-local max mTile and exp(S - mTile) (max entry == 1.0h, zero underflow when mTile << mOld)
    for (uint32_t r = 0U; r < kBM; r += 2U) {
        const uint32_t rA = r;
        const uint32_t rB = r + 1U;
        __ubuf__ half* sRowA = sHalf + rA * kBK;
        __ubuf__ half* sRowB = sHalf + rB * kBK;

        Reg::RegTensor<half> a, b;
        Reg::LoadAlign(a, sRowA);
        Reg::LoadAlign(b, sRowB);
        // Clamp +/-inf to finite FP16 bounds to guard against (inf - inf) NaN on extreme outlier inputs
        Reg::Min(a, a, maxFiniteH, allH);
        Reg::Min(b, b, maxFiniteH, allH);
        Reg::Max(a, a, negInfH, allH);
        Reg::Max(b, b, negInfH, allH);

        if constexpr (ApplyMask) {
            Reg::Select<half>(a, a, negInfH, maskV);
            Reg::Select<half>(b, b, negInfH, maskV);
        }

        Reg::RegTensor<half> tMaxA, tMaxB, btMaxA, btMaxB, subA, subB, da, db, ea, eb;
        Reg::ReduceMax(tMaxA, a, allH);
        Reg::ReduceMax(tMaxB, b, allH);
        Reg::Gather<uint16_t, uint16_t>(reinterpret_cast<Reg::RegTensor<uint16_t>&>(btMaxA),
                                        reinterpret_cast<Reg::RegTensor<uint16_t>&>(tMaxA), zeroIdx16);
        Reg::Gather<uint16_t, uint16_t>(reinterpret_cast<Reg::RegTensor<uint16_t>&>(btMaxB),
                                        reinterpret_cast<Reg::RegTensor<uint16_t>&>(tMaxB), zeroIdx16);

        Reg::Maxs(subA, btMaxA, static_cast<half>(-1000.0f), allH);
        Reg::Maxs(subB, btMaxB, static_cast<half>(-1000.0f), allH);

        Reg::Sub(da, a, subA, allH);
        Reg::Sub(db, b, subB, allH);
        Reg::Exp(ea, da, allH);
        Reg::Exp(eb, db, allH);
        if constexpr (ApplyMask) {
            Reg::Select<half>(ea, ea, zeroH, maskV);
            Reg::Select<half>(eb, eb, zeroH, maskV);
        }
        Reg::StoreAlign(sRowA, ea, allH);
        Reg::StoreAlign(sRowB, eb, allH);

        Reg::DataCopy<half, Reg::StoreDist::DIST_FIRST_ELEMENT_B16>(mTileTmpH + rA, btMaxA, oneLaneH);
        Reg::DataCopy<half, Reg::StoreDist::DIST_FIRST_ELEMENT_B16>(mTileTmpH + rB, btMaxB, oneLaneH);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    // Pass 2: Exact FP32 denominator sum bSum across 128 keys
    for (uint32_t r = 0U; r < kBM; r += 2U) {
        __ubuf__ half* sRowA = sHalf + r * kBK;
        __ubuf__ half* sRowB = sHalf + (r + 1U) * kBK;
        Reg::RegTensor<half> ea0H, ea1H, eb0H, eb1H;
        Reg::RegTensor<float> ea0F, ea1F, eb0F, eb1F, sumA, sumB;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(ea0H, sRowA + 0U);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(ea1H, sRowA + kLanesF32);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(eb0H, sRowB + 0U);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(eb1H, sRowB + kLanesF32);
        Reg::Cast<float, half, kH2F>(ea0F, ea0H, all);
        Reg::Cast<float, half, kH2F>(ea1F, ea1H, all);
        Reg::Cast<float, half, kH2F>(eb0F, eb0H, all);
        Reg::Cast<float, half, kH2F>(eb1F, eb1H, all);
        Reg::Add(ea0F, ea0F, ea1F, all);
        Reg::Add(eb0F, eb0F, eb1F, all);
        Reg::ReduceSum(sumA, ea0F, all);
        Reg::ReduceSum(sumB, eb0F, all);
        Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(tileSumTmp + r, sumA, oneLane);
        Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(tileSumTmp + r + 1U, sumB, oneLane);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    // Hoisted single 64-lane FP32 vector pass: 1 vector Div for invBSum + online state update (mOld, lAcc, alpha,
    // wTile)
    {
        Reg::RegTensor<half> hMTileAll, hInvBSum;
        Reg::RegTensor<float> vMTile, vBSum, safeBSum, invRaw, vInvBSum;
        Reg::MaskReg mTileEmpty, posBSum;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hMTileAll, mTileTmpH);
        Reg::Cast<float, half, kH2F>(vMTile, hMTileAll, all);
        Reg::Compares<float, CMPMODE::LE>(mTileEmpty, vMTile, -32000.0f, all);
        Reg::Select<float>(vMTile, negInf, vMTile, mTileEmpty);
        Reg::LoadAlign(vBSum, tileSumTmp);

        Reg::Compares<float, CMPMODE::GT>(posBSum, vBSum, 0.0f, all);
        Reg::Select<float>(safeBSum, vBSum, oneVec, posBSum);
        Reg::Div(invRaw, oneVec, safeBSum, all);
        Reg::Select<float>(vInvBSum, invRaw, zeroVec, posBSum);
        Reg::Cast<half, float, kF2H>(hInvBSum, vInvBSum, all);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(invBSumTmpH, hInvBSum, all);

        if constexpr (IsFirst) {
            Reg::StoreAlign(mOld, vMTile, all);
            Reg::StoreAlign(lAcc, vBSum, all);
            Reg::StoreAlign(wTileOut, vBSum, all);
        } else {
            Reg::RegTensor<float> vMOld, vLOld, vMNew, diffOld, diffCur, alphaExp, gammaExp;
            Reg::RegTensor<float> vAlpha, vGamma, vWTile, lScaled, vLNew;
            Reg::MaskReg hadPrev, hasCur;
            Reg::LoadAlign(vMOld, mOld);
            Reg::LoadAlign(vLOld, lAcc);
            Reg::Max(vMNew, vMOld, vMTile, all);
            Reg::Compares<float, CMPMODE::GT>(hadPrev, vMOld, kValidMaxThreshold, all);
            Reg::Compares<float, CMPMODE::GT>(hasCur, vMTile, kValidMaxThreshold, all);
            Reg::Sub(diffOld, vMOld, vMNew, all);
            Reg::Sub(diffCur, vMTile, vMNew, all);
            Reg::Exp(alphaExp, diffOld, all);
            Reg::Exp(gammaExp, diffCur, all);
            Reg::Select<float>(vAlpha, alphaExp, zeroVec, hadPrev);
            Reg::Select<float>(vGamma, gammaExp, zeroVec, hasCur);
            Reg::Mul(vWTile, vBSum, vGamma, all);
            Reg::Mul(lScaled, vLOld, vAlpha, all);
            Reg::Add(vLNew, lScaled, vWTile, all);
            Reg::StoreAlign(mOld, vMNew, all);
            Reg::StoreAlign(lAcc, vLNew, all);
            Reg::StoreAlign(alphaOut, vAlpha, all);
            Reg::StoreAlign(wTileOut, vWTile, all);
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }

    // Pass 3: Normalize sHalf rows in-place by invBSum so sum_j P_norm[r, j] <= 1.0 (zero Cube FP16 L0C overflow)
    for (uint32_t r = 0U; r < kBM; r += 2U) {
        __ubuf__ half* sRowA = sHalf + r * kBK;
        __ubuf__ half* sRowB = sHalf + (r + 1U) * kBK;
        Reg::RegTensor<half> pA, pB, invA, invB;
        Reg::LoadAlign(pA, sRowA);
        Reg::LoadAlign(pB, sRowB);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(invA, invBSumTmpH + r);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(invB, invBSumTmpH + r + 1U);
        Reg::Mul(pA, pA, invA, allH);
        Reg::Mul(pB, pB, invB, allH);
        Reg::StoreAlign(sRowA, pA, allH);
        Reg::StoreAlign(sRowB, pB, allH);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

template <bool IsFirst>
__simd_vf__ inline void AccumulateOutputV2VF(__ubuf__ float* oAcc, __ubuf__ half* pvHalf, __ubuf__ float* alphaIn,
                                             __ubuf__ float* wTileIn)
{
    auto all = Reg::CreateMask<float>();
    uint32_t c16 = 16U;
    auto mask16 = Reg::UpdateMask<float>(c16);

    for (uint32_t r = 0U; r < kBM; r += 2U) {
        Reg::RegTensor<float> bW0, bW1;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(bW0, wTileIn + r);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(bW1, wTileIn + r + 1U);
        __ubuf__ float* oRow0 = oAcc + r * kHeadDimPad;
        __ubuf__ float* oRow1 = oAcc + (r + 1U) * kHeadDimPad;
        __ubuf__ half* pvRow0 = pvHalf + r * kHeadDimPad;
        __ubuf__ half* pvRow1 = pvHalf + (r + 1U) * kHeadDimPad;

        Reg::RegTensor<half> p0a, p0b, p1a, p1b;
        Reg::RegTensor<float> f0a, f0b, f1a, f1b;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(p0a, pvRow0 + 0U);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(p1a, pvRow1 + 0U);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(p0b, pvRow0 + kLanesF32);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(p1b, pvRow1 + kLanesF32);
        Reg::Cast<float, half, kH2F>(f0a, p0a, all);
        Reg::Cast<float, half, kH2F>(f1a, p1a, all);
        Reg::Cast<float, half, kH2F>(f0b, p0b, mask16);
        Reg::Cast<float, half, kH2F>(f1b, p1b, mask16);
        Reg::Mul(f0a, f0a, bW0, all);
        Reg::Mul(f1a, f1a, bW1, all);
        Reg::Mul(f0b, f0b, bW0, mask16);
        Reg::Mul(f1b, f1b, bW1, mask16);

        if constexpr (IsFirst) {
            Reg::StoreAlign(oRow0 + 0U, f0a, all);
            Reg::StoreAlign(oRow1 + 0U, f1a, all);
            Reg::StoreAlign(oRow0 + kLanesF32, f0b, mask16);
            Reg::StoreAlign(oRow1 + kLanesF32, f1b, mask16);
        } else {
            Reg::RegTensor<float> bAlpha0, bAlpha1, o0a, o0b, o1a, o1b, n0a, n0b, n1a, n1b;
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(bAlpha0, alphaIn + r);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(bAlpha1, alphaIn + r + 1U);
            Reg::LoadAlign(o0a, oRow0 + 0U);
            Reg::LoadAlign(o1a, oRow1 + 0U);
            Reg::LoadAlign(o0b, oRow0 + kLanesF32);
            Reg::LoadAlign(o1b, oRow1 + kLanesF32);
            Reg::Mul(n0a, o0a, bAlpha0, all);
            Reg::Mul(n1a, o1a, bAlpha1, all);
            Reg::Mul(n0b, o0b, bAlpha0, mask16);
            Reg::Mul(n1b, o1b, bAlpha1, mask16);
            Reg::Add(n0a, n0a, f0a, all);
            Reg::Add(n1a, n1a, f1a, all);
            Reg::Add(n0b, n0b, f0b, mask16);
            Reg::Add(n1b, n1b, f1b, mask16);
            Reg::StoreAlign(oRow0 + 0U, n0a, all);
            Reg::StoreAlign(oRow1 + 0U, n1a, all);
            Reg::StoreAlign(oRow0 + kLanesF32, n0b, mask16);
            Reg::StoreAlign(oRow1 + kLanesF32, n1b, mask16);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Hoisted 1-vector Div FinalizeOutput (64 -> 1 vector Div per Q-tile)
__simd_vf__ inline void FinalizeOutputV2VF(__ubuf__ float* oAcc, __ubuf__ float* lAcc, __ubuf__ half* outHalf)
{
    auto all = Reg::CreateMask<float>();
    uint32_t c16 = 16U;
    auto mask16 = Reg::UpdateMask<float>(c16);
    Reg::RegTensor<float> zeroVec, oneVec, vL, safeL, invRaw, vInvL;
    Reg::MaskReg posMask;
    Reg::Duplicate(zeroVec, 0.0f, all);
    Reg::Duplicate(oneVec, 1.0f, all);
    Reg::LoadAlign(vL, lAcc);
    Reg::Compares<float, CMPMODE::GT>(posMask, vL, 0.0f, all);
    Reg::Select<float>(safeL, vL, oneVec, posMask);
    Reg::Div(invRaw, oneVec, safeL, all);
    Reg::Select<float>(vInvL, invRaw, zeroVec, posMask);
    Reg::StoreAlign(lAcc, vInvL, all);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    for (uint32_t r = 0U; r < kBM; r += 2U) {
        Reg::RegTensor<float> invL0, invL1;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(invL0, lAcc + r);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(invL1, lAcc + r + 1U);
        __ubuf__ float* oRow0 = oAcc + r * kHeadDimPad;
        __ubuf__ float* oRow1 = oAcc + (r + 1U) * kHeadDimPad;
        __ubuf__ half* outRow0 = outHalf + r * kHeadDimPad;
        __ubuf__ half* outRow1 = outHalf + (r + 1U) * kHeadDimPad;

        Reg::RegTensor<float> o0a, o0b, o1a, o1b, r0a, r0b, r1a, r1b;
        Reg::RegTensor<half> h0a, h0b, h1a, h1b;
        Reg::LoadAlign(o0a, oRow0 + 0U);
        Reg::LoadAlign(o1a, oRow1 + 0U);
        Reg::LoadAlign(o0b, oRow0 + kLanesF32);
        Reg::LoadAlign(o1b, oRow1 + kLanesF32);
        Reg::Mul(r0a, o0a, invL0, all);
        Reg::Mul(r1a, o1a, invL1, all);
        Reg::Mul(r0b, o0b, invL0, mask16);
        Reg::Mul(r1b, o1b, invL1, mask16);
        Reg::Cast<half, float, kF2H>(h0a, r0a, all);
        Reg::Cast<half, float, kF2H>(h1a, r1a, all);
        Reg::Cast<half, float, kF2H>(h0b, r0b, mask16);
        Reg::Cast<half, float, kF2H>(h1b, r1b, mask16);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(outRow0 + 0U, h0a, all);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(outRow1 + 0U, h1a, all);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(outRow0 + kLanesF32, h0b, mask16);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(outRow1 + kLanesF32, h1b, mask16);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__aicore__ inline void LoadQFromL1(LocalTensor<half>& qL0A, LocalTensor<half> qL1)
{
    for (uint32_t m = 0U; m < kBMFrac; ++m) {
        LoadData2DParams p{};
        p.startIndex = 0;
        p.repeatTimes = static_cast<uint8_t>(kDFrac); // 5 d-fractals
        p.srcStride = static_cast<uint16_t>(kBMFrac); // 4 m-fractals
        p.dstGap = 0;
        p.ifTranspose = false;
        LoadData(qL0A[m * kDFrac * 256U], qL1[m * 256U], p);
    }
}

__aicore__ inline void LoadPFromL1(LocalTensor<half> pL0A, LocalTensor<half> pL1)
{
    for (uint32_t m = 0U; m < kBMFrac; ++m) {
        LoadData2DParams p{};
        p.startIndex = 0;
        p.repeatTimes = static_cast<uint8_t>(kBKFrac); // 8 k-fractals
        p.srcStride = static_cast<uint16_t>(kBMFrac);  // 4 m-fractals
        p.dstGap = 0;
        p.ifTranspose = false;
        LoadData(pL0A[m * kBKFrac * 256U], pL1[m * 256U], p);
    }
}

__aicore__ inline void LoadKFromL1(LocalTensor<half>& kL0B, LocalTensor<half> kL1)
{
    LoadData2DParams p{};
    p.startIndex = 0;
    p.repeatTimes = static_cast<uint8_t>(kDFrac * kBKFrac); // 5 * 8 = 40 fractals
    p.srcStride = 1;
    p.dstGap = 0;
    p.ifTranspose = false;
    LoadData(kL0B, kL1, p);
}

__aicore__ inline void LoadVFromL1(LocalTensor<half>& vL0B, LocalTensor<half> vL1)
{
    for (uint32_t n = 0U; n < kDFrac; ++n) {
        LoadData2dTransposeParams p{};
        p.repeatTimes = static_cast<uint8_t>(kBKFrac); // 8 k-fractals
        p.srcStride = 1;
        p.dstGap = static_cast<uint16_t>(kDFrac - 1U); // 4 -> stride 5 fractals
        p.dstFracGap = 0;
        p.addrMode = 0;
        LoadDataWithTranspose(vL0B[n * 256U], vL1[n * kBKFrac * 256U], p);
    }
}

} // namespace VisionRopeAttnImpl

extern "C" __global__ __aicore__ void vision_rope_attn_local_lm(GM_ADDR qkv_gm, GM_ADDR cos_gm, GM_ADDR sin_gm,
                                                                GM_ADDR ctrl_gm, GM_ADDR out_gm, GM_ADDR workspace,
                                                                GM_ADDR tiling)
{
    using namespace VisionRopeAttnImpl;
    REGISTER_TILING_DEFAULT(VisionRopeAttnTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    InitSocState();

    if ((GetBlockIdx() > 0U) || (qkv_gm == nullptr) || (cos_gm == nullptr) || (sin_gm == nullptr) ||
        (out_gm == nullptr) || (workspace == nullptr)) {
        return;
    }

    GET_TILING_DATA(t, tiling);
    const uint32_t nMax = t.nMax;
    const uint32_t nPad128 = t.nPad128;
    const float scale = t.scale;
    if ((nMax < 4U) || ((nMax % 4U) != 0U) || (nPad128 < nMax)) {
        return;
    }

    uint32_t validPatches = nMax;
    if ((t.hasCtrl != 0U) && (ctrl_gm != nullptr)) {
        GlobalTensor<int32_t> ctrlGm;
        ctrlGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ctrl_gm), 1ULL);
        const int32_t rawValid = ctrlGm.GetValue(0);
        validPatches = (rawValid <= 0) ?
                           0U :
                           (static_cast<uint32_t>(rawValid) > nMax ? nMax : static_cast<uint32_t>(rawValid));
    }
    if (validPatches == 0U) {
        return;
    }

    const uint32_t qPad64 = (validPatches + kBM - 1U) & ~(kBM - 1U);
    const uint32_t kvPad128 = (validPatches + kBK - 1U) & ~(kBK - 1U);
    const uint32_t numQTiles = qPad64 / kBM;
    const uint32_t numKvTiles = kvPad128 / kBK;
    const bool kvResident = (numKvTiles <= kMaxResidentKvTiles);

    const uint64_t headStride = static_cast<uint64_t>(nPad128) * kHeadDimPad;
    const uint64_t bankStride = static_cast<uint64_t>(kHeads) * headStride;

    GlobalTensor<half> qkvGm, cosGm, sinGm, outGm, wsQGm, wsKGm, wsVGm;
    qkvGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qkv_gm), static_cast<uint64_t>(nMax) * kQkvDim);
    cosGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(cos_gm), static_cast<uint64_t>(nMax) * kHeadDim);
    sinGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(sin_gm), static_cast<uint64_t>(nMax) * kHeadDim);
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out_gm), static_cast<uint64_t>(nMax) * kHidden);
    wsQGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(workspace), bankStride);
    wsKGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(workspace) + bankStride, bankStride);
    wsVGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(workspace) + 2ULL * bankStride, bankStride);

    // Static on-chip allocation (16 KiB / 32 KiB bank-aligned slots, zero TPipe reg-WAITs):
    //   L1  = 64 KiB (2xQ@16K + 2xP@16K) + 640 KiB (2x head K+V) + 64 KiB (2xS@16K + 2xPV@16K) = 768 KiB <= 1024 KiB
    //   L0A = 48 KiB (Q@16K + 2xP@16K) <= 64 KiB; L0B = 52 KiB (K@0K + V@32K) <= 64 KiB
    //   L0C = 64 KiB (2xS@16K + 2xPV@16K) <= 128 KiB
    //   UB  = 20.25 KiB (oAcc + 64F guard) + 40 KiB (work/2xS) + 40 KiB (stage/2xPV+guard) + 8 KiB (meta) = 108.25 KiB
    //   <= 128 KiB
    constexpr uint32_t kKvTileElems = kBK * kHeadDimPad;                  //  10,240 half =  20 KiB
    constexpr uint32_t kKvL0BStride = 16384U;                             //  16,384 half =  32 KiB (L0B bank aligned)
    constexpr uint32_t kHeadKvElems = kMaxResidentKvTiles * kKvTileElems; //  81,920 half = 160 KiB
    constexpr uint32_t kHeadSlotElems = 2U * kHeadKvElems;                // 163,840 half = 320 KiB
    constexpr uint32_t kQTileElems = kBM * kHeadDimPad;                   //   5,120 half =  10 KiB
    constexpr uint32_t kQTileStride = 8192U;                        //   8,192 half =  16 KiB (L1/L0A/L0C bank aligned)
    constexpr uint32_t kSTileElems = kBM * kBK;                     //   8,192 half =  16 KiB
    constexpr uint32_t kStageElems = kHeads * kBatch * kHeadDimPad; //  20,480 half =  40 KiB
    constexpr uint32_t kPvUbStride = kQTileElems + 128U;            //   5,248 half = 10.25 KiB (+256 B tail guard)

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    LocalMemAllocator<Hardware::UB> ub;

    auto l1AAll = l1.Alloc<TPosition::A1, half, 2U * kQTileStride + 2U * kSTileElems>(); //  64 KiB
    auto qL1_0 = l1AAll[0U];
    auto qL1_1 = l1AAll[kQTileStride];
    auto pL1_0 = l1AAll[2U * kQTileStride];
    auto pL1_1 = l1AAll[2U * kQTileStride + kSTileElems];

    auto l1KvAll = l1.Alloc<TPosition::B1, half, 2U * kHeadSlotElems>(); // 640 KiB

    auto l1C1All = l1.Alloc<TPosition::C1, half, 2U * kSTileElems + 2U * kQTileStride>(); //  64 KiB
    auto sC1_0 = l1C1All[0U];
    auto sC1_1 = l1C1All[kSTileElems];
    auto pvC1_0 = l1C1All[2U * kSTileElems];
    auto pvC1_1 = l1C1All[2U * kSTileElems + kQTileStride];
    LocalTensor<half> sC1AsA1_0(TPosition::A1, static_cast<uint32_t>(sC1_0.GetPhyAddr()), kSTileElems);
    LocalTensor<half> sC1AsA1_1(TPosition::A1, static_cast<uint32_t>(sC1_1.GetPhyAddr()), kSTileElems);
    LocalTensor<half> pvC1AsA1_0(TPosition::A1, static_cast<uint32_t>(pvC1_0.GetPhyAddr()), kQTileElems);
    LocalTensor<half> pvC1AsA1_1(TPosition::A1, static_cast<uint32_t>(pvC1_1.GetPhyAddr()), kQTileElems);

    auto l0AAll = l0a.Alloc<TPosition::A2, half, kQTileStride + 2U * kSTileElems>(); //  48 KiB
    auto qL0A = l0AAll[0U];
    auto pL0A_0 = l0AAll[kQTileStride];
    auto pL0A_1 = l0AAll[kQTileStride + kSTileElems];
    auto kL0B = l0b.Alloc<TPosition::B2, half, kKvL0BStride + kKvTileElems>(); //  52 KiB
    auto vL0B = kL0B[kKvL0BStride];
    auto l0CAll = l0c.Alloc<TPosition::CO1, half, 2U * kSTileElems + 2U * kQTileStride>(); // 64 KiB
    auto sL0C_0 = l0CAll[0U];
    auto sL0C_1 = l0CAll[kSTileElems];
    auto pvL0C_0 = l0CAll[2U * kSTileElems];
    auto pvL0C_1 = l0CAll[2U * kSTileElems + kQTileStride];

    auto oAccUb = ub.Alloc<float>(kQTileElems + 64U); // 20.25 KiB (+256 B tail guard)
    auto workUb = ub.Alloc<half>(kStageElems);        // 40 KiB
    auto stageUb = ub.Alloc<half>(kStageElems);       // 40 KiB
    auto metaUb = ub.Alloc<float>(2048U);             //  8 KiB
    auto metaUbH = metaUb.ReinterpretCast<half>();

    auto* oAccPtr = reinterpret_cast<__ubuf__ float*>(oAccUb.GetPhyAddr());
    auto* workPtr = reinterpret_cast<__ubuf__ half*>(workUb.GetPhyAddr());
    auto* stagePtr = reinterpret_cast<__ubuf__ half*>(stageUb.GetPhyAddr());
    auto* metaBase = reinterpret_cast<__ubuf__ float*>(metaUb.GetPhyAddr());
    auto* lAccPtr = metaBase + 64U;
    auto* alphaPtr0 = metaBase + 128U;
    auto* alphaPtr1 = metaBase + 192U;
    auto* wTilePtr0 = metaBase + 256U;
    auto* wTilePtr1 = metaBase + 320U;
    // Phase 2 maskH at offset 2048B (half offset 1024); disjoint from Phase 2 online metadata [0..2047B]
    // and only written after Phase 1 cosRawUb [2048..4607B] is finished.
    auto* maskHPtr = reinterpret_cast<__ubuf__ half*>(metaUbH[1024U].GetPhyAddr());
    // Phase 1 buffers: cosRaw at half 1024 (2048B, 1280 halfs), sinRaw at half 2304 (4608B, 1280 halfs), scratchH at
    // half 3584 (7168B, 128 halfs)
    auto cosRawUb = metaUbH[1024U];
    auto sinRawUb = metaUbH[2304U];
    auto* cosRawPtr = reinterpret_cast<__ubuf__ half*>(cosRawUb.GetPhyAddr());
    auto* sinRawPtr = reinterpret_cast<__ubuf__ half*>(sinRawUb.GetPhyAddr());
    auto* scratchHPtr = reinterpret_cast<__ubuf__ half*>(metaUbH[3584U].GetPhyAddr());

    // =========================================================================
    // PHASE 1: 100% Vectorized FP32 2D Axial RoPE + Head Transpose + 72->80 Pad
    // =========================================================================
    {
        constexpr uint32_t kHeadBatchElems = kBatch * kHeadDimPad; // 1280 halfs = 2560 B
        const uint16_t hiddenBlocks = static_cast<uint16_t>((kHidden * sizeof(half)) / 32U);
        const uint16_t qkvGapBlocks = static_cast<uint16_t>(((kQkvDim - kHidden) * sizeof(half)) / 32U);
        const uint32_t phase1Rows = (kvPad128 > qPad64) ? kvPad128 : qPad64;

        bool zeroPrimed = false;
        for (uint32_t t0 = 0U; t0 < phase1Rows; t0 += kBatch) {
            if (t0 >= validPatches) {
                if (!zeroPrimed) {
                    VF_CALL<ZeroHalfSliceVF>(stagePtr, kHeadBatchElems);
                    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    zeroPrimed = true;
                }
                for (uint32_t h = 0U; h < kHeads; ++h) {
                    const uint64_t hOff = static_cast<uint64_t>(h) * headStride +
                                          static_cast<uint64_t>(t0) * kHeadDimPad;
                    if (t0 < qPad64) {
                        DataCopy(wsQGm[hOff], stageUb[0U], kHeadBatchElems);
                    }
                    DataCopy(wsKGm[hOff], stageUb[0U], kHeadBatchElems);
                    DataCopy(wsVGm[hOff], stageUb[0U], kHeadBatchElems);
                }
                continue;
            }

            const uint32_t validInBatch = (validPatches - t0 < kBatch) ? (validPatches - t0) : kBatch;
            // copyRows is always a multiple of 4 (since nMax % 4 == 0 and kBatch == 16), guaranteeing 32B alignment and
            // zero OOB!
            const uint32_t copyRows = (nMax - t0 < kBatch) ? (nMax - t0) : kBatch;
            const DataCopyParams cpQkvSeg{static_cast<uint16_t>(copyRows), hiddenBlocks, qkvGapBlocks, 0U};

            DataCopy(cosRawUb, cosGm[static_cast<uint64_t>(t0) * kHeadDim], copyRows * kHeadDim);
            DataCopy(sinRawUb, sinGm[static_cast<uint64_t>(t0) * kHeadDim], copyRows * kHeadDim);
            DataCopy(workUb, qkvGm[static_cast<uint64_t>(t0) * kQkvDim + 0U], cpQkvSeg);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

            VF_CALL<RopeBatch16V2VF<true>>(workPtr, cosRawPtr, sinRawPtr, scratchHPtr, stagePtr, validInBatch, scale);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            DataCopy(workUb, qkvGm[static_cast<uint64_t>(t0) * kQkvDim + kHidden], cpQkvSeg);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            for (uint32_t h = 0U; h < kHeads; ++h) {
                DataCopy(wsQGm[static_cast<uint64_t>(h) * headStride + static_cast<uint64_t>(t0) * kHeadDimPad],
                         stageUb[h * kHeadBatchElems], kHeadBatchElems);
            }
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);

            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            VF_CALL<RopeBatch16V2VF<false>>(workPtr, cosRawPtr, sinRawPtr, scratchHPtr, stagePtr, validInBatch, scale);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);

            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            DataCopy(workUb, qkvGm[static_cast<uint64_t>(t0) * kQkvDim + 2U * kHidden], cpQkvSeg);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            for (uint32_t h = 0U; h < kHeads; ++h) {
                DataCopy(wsKGm[static_cast<uint64_t>(h) * headStride + static_cast<uint64_t>(t0) * kHeadDimPad],
                         stageUb[h * kHeadBatchElems], kHeadBatchElems);
            }
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
            VF_CALL<TransposeVBatch16V2VF>(workPtr, stagePtr, validInBatch);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            for (uint32_t h = 0U; h < kHeads; ++h) {
                DataCopy(wsVGm[static_cast<uint64_t>(h) * headStride + static_cast<uint64_t>(t0) * kHeadDimPad],
                         stageUb[h * kHeadBatchElems], kHeadBatchElems);
            }
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        }
        // Complete all Phase 1 MTE3 workspace writes & stageUb reads before Phase 2 MTE2/MTE1/V reuse
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    }

    // =========================================================================
    // PHASE 2: Double-Buffered Full-Head L1-Resident K/V Bidirectional FA-2
    // =========================================================================
    {
        const uint32_t tailKeys = validPatches & (kBK - 1U);
        if (tailKeys > 0U) {
            for (uint32_t c = 0U; c < kBK; ++c) {
                maskHPtr[c] = (c < tailKeys) ? static_cast<half>(1.0f) : static_cast<half>(0.0f);
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
        }

        Nd2NzParams ndQ{};
        ndQ.ndNum = 1U;
        ndQ.nValue = static_cast<uint16_t>(kBM);
        ndQ.dValue = static_cast<uint16_t>(kHeadDimPad);
        ndQ.srcDValue = static_cast<uint16_t>(kHeadDimPad);
        ndQ.dstNzC0Stride = static_cast<uint16_t>(kBM);
        ndQ.dstNzNStride = 1U;

        Nd2NzParams ndKV{};
        ndKV.ndNum = 1U;
        ndKV.nValue = static_cast<uint16_t>(kBK);
        ndKV.dValue = static_cast<uint16_t>(kHeadDimPad);
        ndKV.srcDValue = static_cast<uint16_t>(kHeadDimPad);
        ndKV.dstNzC0Stride = static_cast<uint16_t>(kBK);
        ndKV.dstNzNStride = 1U;

        Nd2NzParams ndP{};
        ndP.ndNum = 1U;
        ndP.nValue = static_cast<uint16_t>(kBM);
        ndP.dValue = static_cast<uint16_t>(kBK);
        ndP.srcDValue = static_cast<uint16_t>(kBK);
        ndP.dstNzC0Stride = static_cast<uint16_t>(kBM);
        ndP.dstNzNStride = 1U;

        FixpipeParamsV220 fixS{};
        fixS.mSize = static_cast<uint16_t>(kBM);
        fixS.nSize = static_cast<uint16_t>(kBK);
        fixS.srcStride = static_cast<uint16_t>(kBM);
        fixS.dstStride = static_cast<uint16_t>(kBK);
        fixS.ndNum = 1U;

        FixpipeParamsV220 fixPv{};
        fixPv.mSize = static_cast<uint16_t>(kBM);
        fixPv.nSize = static_cast<uint16_t>(kHeadDimPad);
        fixPv.srcStride = static_cast<uint16_t>(kBM);
        fixPv.dstStride = static_cast<uint16_t>(kHeadDimPad);
        fixPv.ndNum = 1U;

        auto sUb_0 = workUb[0U];
        auto sUb_1 = workUb[kSTileElems];
        auto pvUb_0 = stageUb[0U];
        auto pvUb_1 = stageUb[kPvUbStride];
        __ubuf__ half* sUbPtrs[2] = {workPtr, workPtr + kSTileElems};
        __ubuf__ half* pvUbPtrs[2] = {stagePtr, stagePtr + kPvUbStride};
        __ubuf__ float* alphaPtrs[2] = {alphaPtr0, alphaPtr1};
        __ubuf__ float* wTilePtrs[2] = {wTilePtr0, wTilePtr1};

        // Zero UB tail guards once so row-63 64-lane vector loads never read uninitialized memory or neighbor slots
        VF_CALL<ZeroFloatSliceVF>(oAccPtr + kQTileElems, 64U);
        VF_CALL<ZeroHalfSliceVF>(stagePtr + kQTileElems, 128U);
        VF_CALL<ZeroHalfSliceVF>(stagePtr + kPvUbStride + kQTileElems, 128U);

        // Prime head 0 K & V into slot 0 when kvResident
        bool kvHeadBusy[2] = {false, false};
        if (kvResident) {
            auto kSlot0 = l1KvAll[0U];
            auto vSlot0 = l1KvAll[kHeadKvElems];
            for (uint32_t ti = 0U; ti < numKvTiles; ++ti) {
                DataCopy(kSlot0[ti * kKvTileElems], wsKGm[static_cast<uint64_t>(ti * kBK) * kHeadDimPad], ndKV);
                DataCopy(vSlot0[ti * kKvTileElems], wsVGm[static_cast<uint64_t>(ti * kBK) * kHeadDimPad], ndKV);
            }
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        }

        for (uint32_t h = 0U; h < kHeads; ++h) {
            const uint64_t hBase = static_cast<uint64_t>(h) * headStride;
            const uint32_t hSlot = kvResident ? (h & 1U) : 0U;
            const uint32_t hNext = hSlot ^ 1U;
            auto kBankBase = l1KvAll[hSlot * kHeadSlotElems];
            auto vBankBase = l1KvAll[hSlot * kHeadSlotElems + kHeadKvElems];

            if (kvResident) {
                WaitSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(hSlot);
                // Immediately prefetch head h+1 K & V into alternate 320 KiB L1 bank
                if (h + 1U < kHeads) {
                    if (kvHeadBusy[hNext]) {
                        WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID4, EVENT_ID5>(hNext);
                        kvHeadBusy[hNext] = false;
                    }
                    const uint64_t nextHBase = static_cast<uint64_t>(h + 1U) * headStride;
                    auto kNextBank = l1KvAll[hNext * kHeadSlotElems];
                    auto vNextBank = l1KvAll[hNext * kHeadSlotElems + kHeadKvElems];
                    for (uint32_t ti = 0U; ti < numKvTiles; ++ti) {
                        DataCopy(kNextBank[ti * kKvTileElems],
                                 wsKGm[nextHBase + static_cast<uint64_t>(ti * kBK) * kHeadDimPad], ndKV);
                        DataCopy(vNextBank[ti * kKvTileElems],
                                 wsVGm[nextHBase + static_cast<uint64_t>(ti * kBK) * kHeadDimPad], ndKV);
                    }
                    SetSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(hNext);
                }
            }

            // Prime Q tile 0 into qL1_0
            DataCopy(qL1_0, wsQGm[hBase], ndQ);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
            bool qL1Busy[2] = {false, false};

            for (uint32_t qt = 0U; qt < numQTiles; ++qt) {
                const uint32_t q0 = qt * kBM;
                const uint32_t qSlot = qt & 1U;
                const uint32_t qNext = qSlot ^ 1U;

                WaitSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID6, EVENT_ID7>(qSlot);
                LoadQFromL1(qL0A, (qSlot == 0U) ? qL1_0 : qL1_1);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
                SetSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID6, EVENT_ID7>(qSlot);
                qL1Busy[qSlot] = true;

                if (qt + 1U < numQTiles) {
                    if (qL1Busy[qNext]) {
                        WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID6, EVENT_ID7>(qNext);
                        qL1Busy[qNext] = false;
                    }
                    DataCopy((qNext == 0U) ? qL1_0 : qL1_1,
                             wsQGm[hBase + static_cast<uint64_t>((qt + 1U) * kBM) * kHeadDimPad], ndQ);
                    SetSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID6, EVENT_ID7>(qNext);
                }

                VF_CALL<InitOnlineMetaV2VF>(metaBase, lAccPtr);
                PipeBarrier<PIPE_V>();
                wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);

                if (!kvResident) {
                    DataCopy(kBankBase[0U], wsKGm[hBase], ndKV);
                    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
                    DataCopy(vBankBase[0U], wsVGm[hBase], ndKV);
                    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
                    if (numKvTiles > 1U) {
                        DataCopy(kBankBase[kKvTileElems], wsKGm[hBase + static_cast<uint64_t>(kBK) * kHeadDimPad],
                                 ndKV);
                        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
                        DataCopy(vBankBase[kKvTileElems], wsVGm[hBase + static_cast<uint64_t>(kBK) * kHeadDimPad],
                                 ndKV);
                        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
                    }
                }

                auto getKBank = [&](uint32_t ti) __aicore__ {
                    return kvResident ? kBankBase[ti * kKvTileElems] : kBankBase[(ti & 1U) * kKvTileElems];
                };
                auto getVBank = [&](uint32_t ti) __aicore__ {
                    return kvResident ? vBankBase[ti * kKvTileElems] : vBankBase[(ti & 1U) * kKvTileElems];
                };

                bool kL0Busy = false;
                bool sL0CBusy[2] = {false, false};
                bool sC1Busy[2] = {false, false};
                bool sUbBusy[2] = {false, false};
                bool pL1Busy[2] = {false, false};
                bool pvL0CBusy[2] = {false, false};
                bool pvC1Busy[2] = {false, false};
                bool pvUbBusy[2] = {false, false};
                bool vL0Busy = false;
                bool pL0Busy[2] = {false, false};

                auto issueQK = [&](uint32_t ti) __aicore__ {
                    const uint32_t s = ti & 1U;
                    if (!kvResident) {
                        WaitSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(s);
                    }
                    if (kL0Busy) {
                        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
                        kL0Busy = false;
                    }
                    LoadKFromL1(kL0B, getKBank(ti));
                    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID5);

                    if (!kvResident && (ti + 2U < numKvTiles)) {
                        SetSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(s);
                        WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(s);
                        DataCopy(kBankBase[s * kKvTileElems],
                                 wsKGm[hBase + static_cast<uint64_t>((ti + 2U) * kBK) * kHeadDimPad], ndKV);
                        SetSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(s);
                    }

                    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID5);
                    if (sL0CBusy[s]) {
                        WaitSlotFlag<PIPE_FIX, PIPE_M, EVENT_ID0, EVENT_ID1>(s);
                        sL0CBusy[s] = false;
                    }
                    mad(reinterpret_cast<__cc__ half*>((s == 0U ? sL0C_0 : sL0C_1).GetPhyAddr()),
                        reinterpret_cast<__ca__ half*>(qL0A.GetPhyAddr()),
                        reinterpret_cast<__cb__ half*>(kL0B.GetPhyAddr()), 0, kBM, kHeadDimPad, kBK, 0, false, false,
                        true);
                    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
                    kL0Busy = true;
                    SetSlotFlag<PIPE_M, PIPE_FIX, EVENT_ID0, EVENT_ID1>(s);

                    WaitSlotFlag<PIPE_M, PIPE_FIX, EVENT_ID0, EVENT_ID1>(s);
                    if (sC1Busy[s]) {
                        WaitSlotFlag<PIPE_MTE1, PIPE_FIX, EVENT_ID0, EVENT_ID1>(s);
                        sC1Busy[s] = false;
                    }
                    Fixpipe<half, half, kRowMajor>(s == 0U ? sC1_0 : sC1_1, s == 0U ? sL0C_0 : sL0C_1, fixS);
                    SetSlotFlag<PIPE_FIX, PIPE_M, EVENT_ID0, EVENT_ID1>(s);
                    sL0CBusy[s] = true;
                    SetSlotFlag<PIPE_FIX, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(s);

                    WaitSlotFlag<PIPE_FIX, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(s);
                    if (sUbBusy[s]) {
                        WaitSlotFlag<PIPE_MTE3, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(s);
                        sUbBusy[s] = false;
                    }
                    DataCopy(s == 0U ? sUb_0 : sUb_1, s == 0U ? sC1AsA1_0 : sC1AsA1_1, kSTileElems);
                    SetSlotFlag<PIPE_MTE1, PIPE_FIX, EVENT_ID0, EVENT_ID1>(s);
                    sC1Busy[s] = true;
                    SetSlotFlag<PIPE_MTE1, PIPE_V, EVENT_ID0, EVENT_ID1>(s);
                };

                issueQK(0U);

                for (uint32_t ti = 0U; ti < numKvTiles; ++ti) {
                    const uint32_t s = ti & 1U;
                    const uint32_t ps = s ^ 1U;

                    WaitSlotFlag<PIPE_MTE1, PIPE_V, EVENT_ID0, EVENT_ID1>(s);
                    const bool needsMask = (tailKeys > 0U) && (ti + 1U == numKvTiles);
                    if (ti == 0U) {
                        if (needsMask) {
                            VF_CALL<OnlineSoftmax128V2VF<true, true>>(sUbPtrs[s], maskHPtr, metaBase, s);
                        } else {
                            VF_CALL<OnlineSoftmax128V2VF<false, true>>(sUbPtrs[s], maskHPtr, metaBase, s);
                        }
                    } else {
                        if (needsMask) {
                            VF_CALL<OnlineSoftmax128V2VF<true, false>>(sUbPtrs[s], maskHPtr, metaBase, s);
                        } else {
                            VF_CALL<OnlineSoftmax128V2VF<false, false>>(sUbPtrs[s], maskHPtr, metaBase, s);
                        }
                    }
                    SetSlotFlag<PIPE_V, PIPE_MTE3, EVENT_ID0, EVENT_ID1>(s);

                    WaitSlotFlag<PIPE_V, PIPE_MTE3, EVENT_ID0, EVENT_ID1>(s);
                    if (pL1Busy[s]) {
                        WaitSlotFlag<PIPE_MTE1, PIPE_MTE3, EVENT_ID0, EVENT_ID1>(s);
                        pL1Busy[s] = false;
                    }
                    DataCopy(s == 0U ? pL1_0 : pL1_1, s == 0U ? sUb_0 : sUb_1, ndP);
                    SetSlotFlag<PIPE_MTE3, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(s);
                    SetSlotFlag<PIPE_MTE3, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(s);
                    sUbBusy[s] = true;

                    if (ti + 1U < numKvTiles) {
                        issueQK(ti + 1U);
                    }
                    if (ti > 0U) {
                        WaitSlotFlag<PIPE_MTE1, PIPE_V, EVENT_ID2, EVENT_ID3>(ps);
                        if (ti == 1U) {
                            VF_CALL<AccumulateOutputV2VF<true>>(oAccPtr, pvUbPtrs[ps], alphaPtrs[ps], wTilePtrs[ps]);
                        } else {
                            VF_CALL<AccumulateOutputV2VF<false>>(oAccPtr, pvUbPtrs[ps], alphaPtrs[ps], wTilePtrs[ps]);
                        }
                        SetSlotFlag<PIPE_V, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(ps);
                        pvUbBusy[ps] = true;
                    }

                    if (!kvResident) {
                        WaitSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(s);
                    }
                    WaitSlotFlag<PIPE_MTE3, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(s);
                    if (pL0Busy[s]) {
                        WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID3, EVENT_ID4>(s);
                        pL0Busy[s] = false;
                    }
                    if (vL0Busy) {
                        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
                        vL0Busy = false;
                    }
                    LoadPFromL1(s == 0U ? pL0A_0 : pL0A_1, s == 0U ? pL1_0 : pL1_1);
                    LoadVFromL1(vL0B, getVBank(ti));
                    SetSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID2, EVENT_ID3>(s);
                    SetSlotFlag<PIPE_MTE1, PIPE_MTE3, EVENT_ID0, EVENT_ID1>(s);
                    pL1Busy[s] = true;

                    if (!kvResident && (ti + 2U < numKvTiles)) {
                        SetSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID2, EVENT_ID3>(s);
                        WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID2, EVENT_ID3>(s);
                        DataCopy(vBankBase[s * kKvTileElems],
                                 wsVGm[hBase + static_cast<uint64_t>((ti + 2U) * kBK) * kHeadDimPad], ndKV);
                        SetSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(s);
                    }

                    WaitSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID2, EVENT_ID3>(s);
                    if (pvL0CBusy[s]) {
                        WaitSlotFlag<PIPE_FIX, PIPE_M, EVENT_ID2, EVENT_ID3>(s);
                        pvL0CBusy[s] = false;
                    }
                    mad(reinterpret_cast<__cc__ half*>((s == 0U ? pvL0C_0 : pvL0C_1).GetPhyAddr()),
                        reinterpret_cast<__ca__ half*>((s == 0U ? pL0A_0 : pL0A_1).GetPhyAddr()),
                        reinterpret_cast<__cb__ half*>(vL0B.GetPhyAddr()), 0, kBM, kBK, kHeadDimPad, 0, false, false,
                        true);
                    SetSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID3, EVENT_ID4>(s);
                    pL0Busy[s] = true;
                    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
                    vL0Busy = true;
                    SetSlotFlag<PIPE_M, PIPE_FIX, EVENT_ID2, EVENT_ID3>(s);

                    WaitSlotFlag<PIPE_M, PIPE_FIX, EVENT_ID2, EVENT_ID3>(s);
                    if (pvC1Busy[s]) {
                        WaitSlotFlag<PIPE_MTE1, PIPE_FIX, EVENT_ID2, EVENT_ID3>(s);
                        pvC1Busy[s] = false;
                    }
                    Fixpipe<half, half, kRowMajor>(s == 0U ? pvC1_0 : pvC1_1, s == 0U ? pvL0C_0 : pvL0C_1, fixPv);
                    SetSlotFlag<PIPE_FIX, PIPE_M, EVENT_ID2, EVENT_ID3>(s);
                    pvL0CBusy[s] = true;
                    SetSlotFlag<PIPE_FIX, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(s);

                    WaitSlotFlag<PIPE_FIX, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(s);
                    if (pvUbBusy[s]) {
                        WaitSlotFlag<PIPE_V, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(s);
                        pvUbBusy[s] = false;
                    }
                    DataCopy(s == 0U ? pvUb_0 : pvUb_1, s == 0U ? pvC1AsA1_0 : pvC1AsA1_1, kQTileElems);
                    SetSlotFlag<PIPE_MTE1, PIPE_FIX, EVENT_ID2, EVENT_ID3>(s);
                    pvC1Busy[s] = true;
                    SetSlotFlag<PIPE_MTE1, PIPE_V, EVENT_ID2, EVENT_ID3>(s);
                }

                {
                    const uint32_t lastS = (numKvTiles - 1U) & 1U;
                    WaitSlotFlag<PIPE_MTE1, PIPE_V, EVENT_ID2, EVENT_ID3>(lastS);
                    if (numKvTiles == 1U) {
                        VF_CALL<AccumulateOutputV2VF<true>>(oAccPtr, pvUbPtrs[lastS], alphaPtrs[lastS],
                                                            wTilePtrs[lastS]);
                    } else {
                        VF_CALL<AccumulateOutputV2VF<false>>(oAccPtr, pvUbPtrs[lastS], alphaPtrs[lastS],
                                                             wTilePtrs[lastS]);
                    }
                    SetSlotFlag<PIPE_V, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(lastS);
                    pvUbBusy[lastS] = true;
                }

                if (kL0Busy) {
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
                }
                if (vL0Busy) {
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
                }
                if (pL0Busy[0]) {
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
                }
                if (pL0Busy[1]) {
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
                }
                if (sL0CBusy[0]) {
                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                }
                if (sL0CBusy[1]) {
                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
                }
                if (sC1Busy[0]) {
                    wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID0);
                }
                if (sC1Busy[1]) {
                    wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID1);
                }
                if (sUbBusy[0]) {
                    wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID4);
                }
                if (sUbBusy[1]) {
                    wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID5);
                }
                if (pL1Busy[0]) {
                    wait_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID0);
                }
                if (pL1Busy[1]) {
                    wait_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID1);
                }
                if (pvL0CBusy[0]) {
                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
                }
                if (pvL0CBusy[1]) {
                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
                }
                if (pvC1Busy[0]) {
                    wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID2);
                }
                if (pvC1Busy[1]) {
                    wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID3);
                }
                if (pvUbBusy[0]) {
                    wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID2);
                }
                if (pvUbBusy[1]) {
                    wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID3);
                }

                VF_CALL<FinalizeOutputV2VF>(oAccPtr, lAccPtr, pvUbPtrs[0]);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
                DataCopy(wsQGm[hBase + static_cast<uint64_t>(q0) * kHeadDimPad], pvUb_0, kQTileElems);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
                if (!kvResident) {
                    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
                    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
                }
            }

            if (qL1Busy[0]) {
                wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
            }
            if (qL1Busy[1]) {
                wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
            }
            if (kvResident) {
                SetSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID4, EVENT_ID5>(hSlot);
                kvHeadBusy[hSlot] = true;
            }
        }
        if (kvHeadBusy[0]) {
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        }
        if (kvHeadBusy[1]) {
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
        }

        // Synchronize Phase 2 wsQGm writes and oAccUb reads before Phase 3 MTE2/S reuse
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    }

    // =========================================================================
    // PHASE 3: 100% Vectorized Unpack wsQ[16, qPad64, 80] -> out[nMax, 1152]
    //          Uses precomputed vgather2 index table (stored in unused oAccUb)
    // =========================================================================
    {
        constexpr uint32_t kHeadBatchElems = kBatch * kHeadDimPad; // 1280 halfs = 2560 B
        auto* unpackIdxPtr = reinterpret_cast<__ubuf__ uint16_t*>(oAccUb.GetPhyAddr());
        for (uint32_t ch = 0U; ch < kHidden; ++ch) {
            const uint32_t h = ch / kHeadDim;
            const uint32_t d = ch % kHeadDim;
            const uint32_t hRel = (ch < 512U) ? h : (h - 7U);
            unpackIdxPtr[ch] = static_cast<uint16_t>(hRel * kHeadBatchElems + d);
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

        uint32_t t0 = 0U;
        for (; t0 < validPatches; t0 += kBatch) {
            for (uint32_t h = 0U; h < kHeads; ++h) {
                DataCopy(stageUb[h * kHeadBatchElems],
                         wsQGm[static_cast<uint64_t>(h) * headStride + static_cast<uint64_t>(t0) * kHeadDimPad],
                         kHeadBatchElems);
            }
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

            const uint32_t validInBatch = (validPatches - t0 < kBatch) ? (validPatches - t0) : kBatch;
            const uint32_t copyRows = (nMax - t0 < kBatch) ? (nMax - t0) : kBatch;
            VF_CALL<UnpackBatch16V2VF>(stagePtr, unpackIdxPtr, workPtr, validInBatch);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

            DataCopy(outGm[static_cast<uint64_t>(t0) * kHidden], workUb, copyRows * kHidden);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        }

        // Cleanly zero any remaining padded tail rows [t0, nMax) when ctrl specifies validPatches < nMax
        if (t0 < nMax) {
            VF_CALL<ZeroHalfSliceVF>(workPtr, kBatch * kHidden);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            for (; t0 < nMax; t0 += kBatch) {
                const uint32_t copyRows = (nMax - t0 < kBatch) ? (nMax - t0) : kBatch;
                DataCopy(outGm[static_cast<uint64_t>(t0) * kHidden], workUb, copyRows * kHidden);
            }
        }
    }

    PipeBarrier<PIPE_MTE3>();
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
}
