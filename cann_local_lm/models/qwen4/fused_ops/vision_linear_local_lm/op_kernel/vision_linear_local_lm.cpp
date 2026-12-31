// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include "vision_linear_tiling.h"
#include <cce_aicore_intrinsics.h>

using namespace AscendC;

namespace VisionLinearImpl {
namespace Reg = MicroAPI;

constexpr uint32_t kNT = 128U;
constexpr uint32_t kNTFrac = kNT / 16U; // 8
constexpr uint32_t kKL1 = 128U;
constexpr uint32_t kKSub = 64U;
constexpr uint32_t kKSubFrac = kKSub / 16U; // 4
constexpr uint32_t kKAccChunks = 6U;        // 768 K elems per FP32 UB flush
constexpr uint32_t kMaxResidentK = 1536U;
constexpr uint32_t kMaxSplitKChunks = 18U;    // 18 * 128 = 2304 -> 576 KiB L1
constexpr uint32_t kBChunkElems = kNT * kKL1; // 16,384 half = 32 KiB
constexpr uint32_t kL0BElems = kKSub * kNT;   //  8,192 half = 16 KiB
constexpr uint32_t kLanesF32 = 64U;
constexpr uint32_t kMaxDmaHalfs = 16384U; // 32 KiB strict dav-l300 GM->L1 burst cap

// Path A geometry (kMT = 128)
constexpr uint32_t kMTA = 128U;
constexpr uint32_t kMTAHalf = 64U;
constexpr uint32_t kMTAFrac = kMTA / 16U;     // 8
constexpr uint32_t kTileElemsA = kMTA * kNT;  // 16,384 half = 32 KiB
constexpr uint32_t kAL1ElemsA = kMTA * kKL1;  // 16,384 half = 32 KiB
constexpr uint32_t kL0AElemsA = kMTA * kKSub; //  8,192 half = 16 KiB

// Path B geometry (kMT = 64)
constexpr uint32_t kMTB = 64U;
constexpr uint32_t kMTBFrac = kMTB / 16U;     // 4
constexpr uint32_t kTileElemsB = kMTB * kNT;  //  8,192 half = 16 KiB
constexpr uint32_t kAL1ElemsB = kMTB * kKL1;  //  8,192 half = 16 KiB
constexpr uint32_t kL0AElemsB = kMTB * kKSub; //  4,096 half =  8 KiB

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

template <uint32_t kMT>
__aicore__ inline void PrefetchAChunk(LocalTensor<half> aSlot, GlobalTensor<half>& aGm, uint32_t m0,
                                      uint32_t rowsInTile, uint32_t k0, uint32_t kDim)
{
    Nd2NzParams ndA{};
    ndA.ndNum = 1U;
    ndA.nValue = static_cast<uint16_t>(rowsInTile);
    ndA.dValue = static_cast<uint16_t>(kKL1);
    ndA.srcNdMatrixStride = 0U;
    ndA.srcDValue = static_cast<uint16_t>(kDim);
    ndA.dstNzC0Stride = static_cast<uint16_t>(kMT);
    ndA.dstNzNStride = 1U;
    ndA.dstNzMatrixStride = 0U;
    DataCopy(aSlot, aGm[static_cast<uint64_t>(m0) * kDim + k0], ndA);
}

__aicore__ inline void PrefetchBPanelRange(LocalTensor<half> bDst, GlobalTensor<half>& bGm, uint32_t nPanel,
                                           uint32_t kcStart, uint32_t kcCount, uint32_t kDim)
{
    const uint64_t baseOff = static_cast<uint64_t>(nPanel) * kDim * kNT + static_cast<uint64_t>(kcStart) * kBChunkElems;
    const uint32_t totalElems = kcCount * kBChunkElems;
    for (uint32_t off = 0U; off < totalElems; off += kMaxDmaHalfs) {
        const uint32_t chunk = (totalElems - off < kMaxDmaHalfs) ? (totalElems - off) : kMaxDmaHalfs;
        DataCopy(bDst[off], bGm[baseOff + off], chunk);
    }
}

template <uint32_t kMTFrac>
__aicore__ inline void LoadASub(LocalTensor<half> aL0, LocalTensor<half> aL1Slot, uint32_t ks)
{
    const uint32_t kBlkBase = ks * kKSubFrac;
    for (uint32_t m = 0U; m < kMTFrac; ++m) {
        LoadData2DParams p{};
        p.startIndex = 0;
        p.repeatTimes = static_cast<uint8_t>(kKSubFrac);
        p.srcStride = static_cast<uint16_t>(kMTFrac);
        p.dstGap = 0;
        p.ifTranspose = false;
        LoadData(aL0[m * kKSubFrac * 256U], aL1Slot[(kBlkBase * kMTFrac + m) * 256U], p);
    }
}

__aicore__ inline void LoadBSub(LocalTensor<half> bL0, LocalTensor<half> bL1Chunk, uint32_t ks)
{
    LoadData2DParams p{};
    p.startIndex = 0;
    p.repeatTimes = static_cast<uint8_t>(kKSubFrac * kNTFrac); // 4 * 8 = 32 fractals
    p.srcStride = 1;
    p.dstGap = 0;
    p.ifTranspose = false;
    LoadData(bL0, bL1Chunk[ks * kL0BElems], p);
}

template <uint32_t kTileElems, bool IsFirst>
__simd_vf__ inline void AccumPartialFp32VF(__ubuf__ float* accPtr, __ubuf__ half* zPtr)
{
    auto all = Reg::CreateMask<float>();
    for (uint32_t i = 0U; i < kTileElems; i += 2U * kLanesF32) {
        Reg::RegTensor<half> zh0, zh1;
        Reg::RegTensor<float> zf0, zf1;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(zh0, zPtr + i);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(zh1, zPtr + i + kLanesF32);
        Reg::Cast<float, half, kH2F>(zf0, zh0, all);
        Reg::Cast<float, half, kH2F>(zf1, zh1, all);
        if constexpr (IsFirst) {
            Reg::StoreAlign(accPtr + i, zf0, all);
            Reg::StoreAlign(accPtr + i + kLanesF32, zf1, all);
        } else {
            Reg::RegTensor<float> aOld0, aOld1, aNew0, aNew1;
            Reg::LoadAlign(aOld0, accPtr + i);
            Reg::LoadAlign(aOld1, accPtr + i + kLanesF32);
            Reg::Add(aNew0, aOld0, zf0, all);
            Reg::Add(aNew1, aOld1, zf1, all);
            Reg::StoreAlign(accPtr + i, aNew0, all);
            Reg::StoreAlign(accPtr + i + kLanesF32, aNew1, all);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Interleaved 2-vector gelu_pytorch_tanh(x) = x / (1 + exp(clamp(-1.5957691216*(x + 0.044715*x^3), -80, 80)))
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

// Exact nn.GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2))) via Abramowitz & Stegun 7.1.26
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

// Epilogue from FP32 accPtr over rowsValid rows x 128 cols (and optional zeroing of [rowsValid, rowsOut))
template <uint32_t kActMode, bool ZeroTail>
__simd_vf__ inline void Epilogue64x128VF(__ubuf__ float* accPtr, __ubuf__ float* biasPtr, __ubuf__ half* addPtr,
                                         __ubuf__ half* outPtr, uint32_t rowsValid, uint32_t rowsOut)
{
    auto all = Reg::CreateMask<float>();
    auto allH = Reg::CreateMask<half>();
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
        Reg::LoadAlign(v0, accPtr + rowOff + 0U);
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
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(ah0, addPtr + rowOff + 0U);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(ah1, addPtr + rowOff + kLanesF32);
            Reg::Cast<float, half, kH2F>(af0, ah0, all);
            Reg::Cast<float, half, kH2F>(af1, ah1, all);
            Reg::Add(o0, v0, af0, all);
            Reg::Add(o1, v1, af1, all);
            Reg::Cast<half, float, kF2H>(h0, o0, all);
            Reg::Cast<half, float, kF2H>(h1, o1, all);
        }
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(outPtr + rowOff + 0U, h0, all);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(outPtr + rowOff + kLanesF32, h1, all);
    }

    if constexpr (ZeroTail) {
        Reg::RegTensor<half> zH;
        Reg::Duplicate(zH, static_cast<half>(0.0f), allH);
        for (uint32_t r = rowsValid; r < rowsOut; ++r) {
            Reg::StoreAlign(outPtr + r * kNT, zH, allH);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__aicore__ inline void DispatchEpilogue64x128(uint32_t actMode, __ubuf__ float* accPtr, __ubuf__ float* biasPtr,
                                              __ubuf__ half* addPtr, __ubuf__ half* outPtr, uint32_t rowsValid,
                                              uint32_t rowsOut)
{
    if (rowsValid < rowsOut) {
        if (actMode == 0U) {
            VF_CALL<Epilogue64x128VF<0U, true>>(accPtr, biasPtr, addPtr, outPtr, rowsValid, rowsOut);
        } else if (actMode == 1U) {
            VF_CALL<Epilogue64x128VF<1U, true>>(accPtr, biasPtr, addPtr, outPtr, rowsValid, rowsOut);
        } else if (actMode == 2U) {
            VF_CALL<Epilogue64x128VF<2U, true>>(accPtr, biasPtr, addPtr, outPtr, rowsValid, rowsOut);
        } else {
            VF_CALL<Epilogue64x128VF<3U, true>>(accPtr, biasPtr, addPtr, outPtr, rowsValid, rowsOut);
        }
    } else {
        if (actMode == 0U) {
            VF_CALL<Epilogue64x128VF<0U, false>>(accPtr, biasPtr, addPtr, outPtr, rowsValid, rowsOut);
        } else if (actMode == 1U) {
            VF_CALL<Epilogue64x128VF<1U, false>>(accPtr, biasPtr, addPtr, outPtr, rowsValid, rowsOut);
        } else if (actMode == 2U) {
            VF_CALL<Epilogue64x128VF<2U, false>>(accPtr, biasPtr, addPtr, outPtr, rowsValid, rowsOut);
        } else {
            VF_CALL<Epilogue64x128VF<3U, false>>(accPtr, biasPtr, addPtr, outPtr, rowsValid, rowsOut);
        }
    }
}

__aicore__ inline uint32_t ResolveValidRows(GM_ADDR ctrlAddr, const VisionLinearTiling& t)
{
    if ((t.hasCtrl == 0U) || (ctrlAddr == nullptr)) {
        return t.mMax;
    }
    GlobalTensor<int32_t> ctrlGm;
    ctrlGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ctrlAddr), 1ULL);
    const int32_t rawPatches = ctrlGm.GetValue(0);
    if (rawPatches <= 0) {
        return 0U;
    }
    uint32_t validM = static_cast<uint32_t>(rawPatches) / t.rowDiv;
    if (validM > t.mMax) {
        validM = t.mMax;
    }
    return validM;
}

// =============================================================================
// PATH A: kMT=128, kNT=128 Resident Double-Buffered B (K <= 1536) + K_acc=768
//         1-Group-Lagged Async Drain + Interleaved FP32 GELU / Residual Add
// =============================================================================
__aicore__ inline void RunVitLinearResident128(GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR biasAddr, GM_ADDR addAddr,
                                               GM_ADDR ctrlAddr, GM_ADDR yAddr, const VisionLinearTiling& t)
{
    constexpr uint32_t kMaxBPanelElems = kNT * kMaxResidentK; // 196,608 half = 384 KiB

    static_assert((2U * kMaxBPanelElems + 2U * kAL1ElemsA + 2U * kTileElemsA) * sizeof(half) <= 1024U * 1024U,
                  "Path A L1 exceeded");
    static_assert(2U * kL0AElemsA * sizeof(half) <= 64U * 1024U, "Path A L0A exceeded");
    static_assert(2U * kL0BElems * sizeof(half) <= 64U * 1024U, "Path A L0B exceeded");
    static_assert(2U * kTileElemsA * sizeof(half) <= 128U * 1024U, "Path A L0C exceeded");
    static_assert(kTileElemsA * sizeof(float) + (kTileElemsA + kMTAHalf * kNT) * sizeof(half) + kNT * sizeof(float) <=
                      128U * 1024U,
                  "Path A UB exceeded");

    const uint32_t kMMax = t.mMax;
    const uint32_t kK = t.kDim;
    const uint32_t kN = t.nDim;
    const uint32_t actMode = t.actMode;
    const bool hasAdd = (actMode == 3U);

    const uint32_t validM = ResolveValidRows(ctrlAddr, t);
    if (validM == 0U) {
        return;
    }

    const uint32_t numMTiles = (validM + kMTA - 1U) / kMTA;
    const uint32_t numNPanels = kN / kNT;
    const uint32_t kChunks = kK / kKL1;

    GlobalTensor<half> aGm, bGm, addGm, yGm;
    GlobalTensor<float> biasGm;
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xAddr), static_cast<uint64_t>(kMMax) * kK);
    bGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(wAddr), static_cast<uint64_t>(kN) * kK);
    biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(biasAddr), static_cast<uint64_t>(kN));
    if (hasAdd) {
        addGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(addAddr), static_cast<uint64_t>(kMMax) * kN);
    }
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(yAddr), static_cast<uint64_t>(kMMax) * kN);

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    LocalMemAllocator<Hardware::UB> ub;

    auto bL1 = l1.Alloc<TPosition::B1, half, 2U * kMaxBPanelElems>(); // 768 KiB L1
    auto aL1 = l1.Alloc<TPosition::A1, half, 2U * kAL1ElemsA>();      //  64 KiB L1
    auto cL1 = l1.Alloc<TPosition::C1, half, 2U * kTileElemsA>();     //  64 KiB L1
    LocalTensor<half> cL1AsA1_0(TPosition::A1, static_cast<uint32_t>(cL1[0U].GetPhyAddr()), kTileElemsA);
    LocalTensor<half> cL1AsA1_1(TPosition::A1, static_cast<uint32_t>(cL1[kTileElemsA].GetPhyAddr()), kTileElemsA);
    auto l0A = l0a.Alloc<TPosition::A2, half, 2U * kL0AElemsA>();   //  32 KiB L0A
    auto l0B = l0b.Alloc<TPosition::B2, half, 2U * kL0BElems>();    //  32 KiB L0B
    auto l0C = l0c.Alloc<TPosition::CO1, half, 2U * kTileElemsA>(); //  64 KiB L0C

    // UB: 64 KiB (acc) + 32 KiB (zUb: 2x16 KiB contiguous) + 16 KiB (add) + 0.5 KiB (bias) = 112.5 KiB <= 128 KiB
    auto accUb = ub.Alloc<float>(kTileElemsA);
    auto zUbAll = ub.Alloc<half>(kTileElemsA);
    auto zUb0 = zUbAll[0U];
    auto zUb1 = zUbAll[kMTAHalf * kNT];
    auto addUb = ub.Alloc<half>(kMTAHalf * kNT);
    auto biasUb = ub.Alloc<float>(kNT);

    auto* accPtr = reinterpret_cast<__ubuf__ float*>(accUb.GetPhyAddr());
    auto* zPtr0 = reinterpret_cast<__ubuf__ half*>(zUb0.GetPhyAddr());
    auto* zPtr1 = reinterpret_cast<__ubuf__ half*>(zUb1.GetPhyAddr());
    auto* addPtr = reinterpret_cast<__ubuf__ half*>(addUb.GetPhyAddr());
    auto* biasPtr = reinterpret_cast<__ubuf__ float*>(biasUb.GetPhyAddr());

    FixpipeParamsV220 fp{};
    fp.mSize = static_cast<uint16_t>(kMTA);
    fp.nSize = static_cast<uint16_t>(kNT);
    fp.srcStride = static_cast<uint16_t>(kMTA);
    fp.dstStride = static_cast<uint16_t>(kNT);
    fp.ndNum = 1U;

    const DataCopyParams cpC1ToUb{1U, static_cast<uint16_t>((kTileElemsA * sizeof(half)) / 32U), 0U, 0U};
    const uint16_t nBlocks = static_cast<uint16_t>((kNT * sizeof(half)) / 32U);
    const uint16_t nGapBlocks = static_cast<uint16_t>(((kN - kNT) * sizeof(half)) / 32U);

    bool l0Used[2] = {false, false};
    bool l0CUsed[2] = {false, false};
    bool cL1Used[2] = {false, false};
    bool bPanelUsed[2] = {false, false};
    bool zUbBusy = false;
    bool mte3Busy = false;
    uint32_t l0Step = 0U;
    uint32_t globalFlush = 0U;

    // Prime panel 0 into bL1[0]
    PrefetchBPanelRange(bL1[0U], bGm, 0U, 0U, kChunks, kK);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);

    for (uint32_t np = 0U; np < numNPanels; ++np) {
        const uint32_t n0 = np * kNT;
        const uint32_t bSlot = np & 1U;
        auto curBPanel = bL1[bSlot * kMaxBPanelElems];

        DataCopy(biasUb, biasGm[n0], kNT);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        WaitSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(bSlot);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);

        bool hasPending = false;
        uint32_t pendMt = 0U;
        uint32_t pendFlush = 0U;
        uint32_t pendSlot = 0U;
        bool pendIsLast = false;

        auto drainPending = [&]() __aicore__ {
            auto cL1Src = (pendSlot == 0U) ? cL1AsA1_0 : cL1AsA1_1;
            WaitSlotFlag<PIPE_FIX, PIPE_MTE1, EVENT_ID5, EVENT_ID6>(pendSlot);
            if (zUbBusy) {
                wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID7);
                zUbBusy = false;
            }
            if (mte3Busy) {
                wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);
                mte3Busy = false;
            }
            DataCopy(zUb0, cL1Src, cpC1ToUb);
            SetSlotFlag<PIPE_MTE1, PIPE_FIX, EVENT_ID5, EVENT_ID6>(pendSlot);
            cL1Used[pendSlot] = true;
            SetSlotFlag<PIPE_MTE1, PIPE_V, EVENT_ID5, EVENT_ID6>(pendSlot);

            WaitSlotFlag<PIPE_MTE1, PIPE_V, EVENT_ID5, EVENT_ID6>(pendSlot);
            if (pendFlush == 0U) {
                VF_CALL<AccumPartialFp32VF<kTileElemsA, true>>(accPtr, zPtr0);
            } else {
                VF_CALL<AccumPartialFp32VF<kTileElemsA, false>>(accPtr, zPtr0);
            }
            set_flag(PIPE_V, PIPE_MTE1, EVENT_ID7);
            zUbBusy = true;

            if (pendIsLast) {
                const uint32_t pm0 = pendMt * kMTA;
                const uint32_t pValidM = (validM - pm0 < kMTA) ? (validM - pm0) : kMTA;
                const uint32_t h0Rows = (kMMax - pm0 < kMTAHalf) ? (kMMax - pm0) : kMTAHalf;
                const uint32_t h0Valid = (pValidM < h0Rows) ? pValidM : h0Rows;

                if (hasAdd && (h0Valid > 0U)) {
                    const DataCopyParams cpAdd0{static_cast<uint16_t>(h0Valid), nBlocks, nGapBlocks, 0U};
                    DataCopy(addUb, addGm[static_cast<uint64_t>(pm0) * kN + n0], cpAdd0);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
                }
                DispatchEpilogue64x128(actMode, accPtr, biasPtr, addPtr, zPtr0, h0Valid, h0Rows);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
                {
                    const DataCopyParams cpOut0{static_cast<uint16_t>(h0Rows), nBlocks, 0U, nGapBlocks};
                    DataCopy(yGm[static_cast<uint64_t>(pm0) * kN + n0], zUb0, cpOut0);
                }
                if (hasAdd && (h0Valid > 0U)) {
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
                }

                if (pm0 + kMTAHalf < kMMax) {
                    const uint32_t pm1 = pm0 + kMTAHalf;
                    const uint32_t h1Rows = (kMMax - pm1 < kMTAHalf) ? (kMMax - pm1) : kMTAHalf;
                    const uint32_t h1Valid = (pValidM > kMTAHalf) ?
                                                 ((pValidM - kMTAHalf < h1Rows) ? (pValidM - kMTAHalf) : h1Rows) :
                                                 0U;
                    if (hasAdd && (h1Valid > 0U)) {
                        const DataCopyParams cpAdd1{static_cast<uint16_t>(h1Valid), nBlocks, nGapBlocks, 0U};
                        DataCopy(addUb, addGm[static_cast<uint64_t>(pm1) * kN + n0], cpAdd1);
                        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
                        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
                    }
                    DispatchEpilogue64x128(actMode, accPtr + kMTAHalf * kNT, biasPtr, addPtr, zPtr1, h1Valid, h1Rows);
                    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
                    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
                    {
                        const DataCopyParams cpOut1{static_cast<uint16_t>(h1Rows), nBlocks, 0U, nGapBlocks};
                        DataCopy(yGm[static_cast<uint64_t>(pm1) * kN + n0], zUb1, cpOut1);
                    }
                    if (hasAdd && (h1Valid > 0U)) {
                        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
                        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
                    }
                }
                set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);
                mte3Busy = true;
            }
            hasPending = false;
        };

        for (uint32_t mt = 0U; mt < numMTiles; ++mt) {
            const uint32_t m0 = mt * kMTA;
            const uint32_t rowsInTile = (kMMax - m0 < kMTA) ? (kMMax - m0) : kMTA;

            PrefetchAChunk<kMTA>(aL1[0U], aGm, m0, rowsInTile, 0U, kK);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            if (kChunks > 1U) {
                PrefetchAChunk<kMTA>(aL1[kAL1ElemsA], aGm, m0, rowsInTile, kKL1, kK);
                set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
            }
            // Prefetch panel np+1 into alternate bL1 slot AFTER mt=0 primes aL1[0..1]
            // so Cube starts immediately instead of stalling behind the next B-panel DMA.
            if ((mt == 0U) && (np + 1U < numNPanels)) {
                const uint32_t nextBSlot = bSlot ^ 1U;
                if (bPanelUsed[nextBSlot]) {
                    WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID2, EVENT_ID3>(nextBSlot);
                    bPanelUsed[nextBSlot] = false;
                }
                PrefetchBPanelRange(bL1[nextBSlot * kMaxBPanelElems], bGm, np + 1U, 0U, kChunks, kK);
                SetSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(nextBSlot);
            }

            uint32_t flushIdx = 0U;
            for (uint32_t kc = 0U; kc < kChunks; ++kc) {
                const uint32_t l1Slot = kc & 1U;
                auto curAL1 = aL1[l1Slot * kAL1ElemsA];
                auto curBL1 = curBPanel[kc * kBChunkElems];

                WaitSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(l1Slot);

                const uint32_t kcInGroup = kc % kKAccChunks;
                const bool isLastChunkInGroup = (kcInGroup + 1U == kKAccChunks) || (kc + 1U == kChunks);
                const uint32_t cSlot = globalFlush & 1U;
                auto curL0C = l0C[cSlot * kTileElemsA];

                // Preload both ks=0 and ks=1 into double-buffered L0A/L0B (M_MTE1 strictly EVENT_ID3..4)
                const uint32_t s0 = l0Step & 1U;
                const uint32_t s1 = s0 ^ 1U;

                if (l0Used[s0]) {
                    WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID3, EVENT_ID4>(s0);
                    l0Used[s0] = false;
                }
                LoadASub<kMTAFrac>(l0A[s0 * kL0AElemsA], curAL1, 0U);
                LoadBSub(l0B[s0 * kL0BElems], curBL1, 0U);
                SetSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID3, EVENT_ID4>(s0);

                if (l0Used[s1]) {
                    WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID3, EVENT_ID4>(s1);
                    l0Used[s1] = false;
                }
                LoadASub<kMTAFrac>(l0A[s1 * kL0AElemsA], curAL1, 1U);
                LoadBSub(l0B[s1 * kL0BElems], curBL1, 1U);
                SetSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID3, EVENT_ID4>(s1);

                if (kc + 2U < kChunks) {
                    SetSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(l1Slot);
                    WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(l1Slot);
                    PrefetchAChunk<kMTA>(curAL1, aGm, m0, rowsInTile, (kc + 2U) * kKL1, kK);
                    SetSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(l1Slot);
                }

                WaitSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID3, EVENT_ID4>(s0);
                if ((kcInGroup == 0U) && l0CUsed[cSlot]) {
                    WaitSlotFlag<PIPE_FIX, PIPE_M, EVENT_ID5, EVENT_ID6>(cSlot);
                    l0CUsed[cSlot] = false;
                }
                mad(reinterpret_cast<__cc__ half*>(curL0C.GetPhyAddr()),
                    reinterpret_cast<__ca__ half*>(l0A[s0 * kL0AElemsA].GetPhyAddr()),
                    reinterpret_cast<__cb__ half*>(l0B[s0 * kL0BElems].GetPhyAddr()), 0, kMTA, kKSub, kNT, 0, false,
                    false, (kcInGroup == 0U));
                SetSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID3, EVENT_ID4>(s0);
                l0Used[s0] = true;

                WaitSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID3, EVENT_ID4>(s1);
                mad(reinterpret_cast<__cc__ half*>(curL0C.GetPhyAddr()),
                    reinterpret_cast<__ca__ half*>(l0A[s1 * kL0AElemsA].GetPhyAddr()),
                    reinterpret_cast<__cb__ half*>(l0B[s1 * kL0BElems].GetPhyAddr()), 0, kMTA, kKSub, kNT, 0, false,
                    false, false);
                SetSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID3, EVENT_ID4>(s1);
                l0Used[s1] = true;
                l0Step += 2U;

                if ((kcInGroup == 0U) && hasPending) {
                    drainPending();
                }

                if (isLastChunkInGroup) {
                    if (hasPending) {
                        drainPending();
                    }
                    SetSlotFlag<PIPE_M, PIPE_FIX, EVENT_ID5, EVENT_ID6>(cSlot);
                    WaitSlotFlag<PIPE_M, PIPE_FIX, EVENT_ID5, EVENT_ID6>(cSlot);
                    if (cL1Used[cSlot]) {
                        WaitSlotFlag<PIPE_MTE1, PIPE_FIX, EVENT_ID5, EVENT_ID6>(cSlot);
                        cL1Used[cSlot] = false;
                    }
                    Fixpipe<half, half, kRowMajor>(cL1[cSlot * kTileElemsA], curL0C, fp);
                    SetSlotFlag<PIPE_FIX, PIPE_M, EVENT_ID5, EVENT_ID6>(cSlot);
                    l0CUsed[cSlot] = true;
                    SetSlotFlag<PIPE_FIX, PIPE_MTE1, EVENT_ID5, EVENT_ID6>(cSlot);

                    hasPending = true;
                    pendMt = mt;
                    pendFlush = flushIdx;
                    pendSlot = cSlot;
                    pendIsLast = (kc + 1U == kChunks);
                    ++flushIdx;
                    ++globalFlush;
                }
            }

            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        }

        if (hasPending) {
            drainPending();
        }
        SetSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID2, EVENT_ID3>(bSlot);
        bPanelUsed[bSlot] = true;
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
    }

    if (l0Used[0]) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    }
    if (l0Used[1]) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    }
    if (l0CUsed[0]) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
    }
    if (l0CUsed[1]) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
    }
    if (cL1Used[0]) {
        wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID5);
    }
    if (cL1Used[1]) {
        wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID6);
    }
    if (bPanelUsed[0]) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    }
    if (bPanelUsed[1]) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    }
    if (zUbBusy) {
        wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID7);
    }
    if (mte3Busy) {
        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);
    }
    PipeBarrier<PIPE_MTE3>();
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
}

// =============================================================================
// PATH B: Resident K-Split (K > 1536, N=128 Panel-NZ, kMT=64, K_acc=768)
//         Reads every weight panel from DDR ONCE + 2-stage async drain behind Cube
// =============================================================================
__aicore__ inline void RunVitLinearKSplit(GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR biasAddr, GM_ADDR addAddr,
                                          GM_ADDR ctrlAddr, GM_ADDR yAddr, GM_ADDR wsAddr, const VisionLinearTiling& t)
{
    const uint32_t kMMax = t.mMax;
    const uint32_t kK = t.kDim;
    const uint32_t kN = t.nDim;
    const uint32_t actMode = t.actMode;
    const bool hasAdd = (actMode == 3U);

    const uint32_t validM = ResolveValidRows(ctrlAddr, t);
    if (validM == 0U) {
        return;
    }

    const uint32_t numMTiles = (validM + kMTB - 1U) / kMTB;
    const uint32_t numMTilesMax = (kMMax + kMTB - 1U) / kMTB;
    const uint32_t numNPanels = kN / kNT;
    const uint32_t kChunks = kK / kKL1;
    const uint32_t numKBlocks = (kChunks + kMaxSplitKChunks - 1U) / kMaxSplitKChunks;
    const uint32_t baseChunks = kChunks / numKBlocks;
    const uint32_t remChunks = kChunks % numKBlocks;

    GlobalTensor<half> aGm, bGm, addGm, yGm;
    GlobalTensor<float> biasGm, wsGm;
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xAddr), static_cast<uint64_t>(kMMax) * kK);
    bGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(wAddr), static_cast<uint64_t>(kN) * kK);
    biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(biasAddr), static_cast<uint64_t>(kN));
    if (numKBlocks > 1U) {
        if (wsAddr == nullptr) {
            return;
        }
        wsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsAddr),
                             static_cast<uint64_t>(numMTilesMax) * kTileElemsB);
    }
    if (hasAdd) {
        addGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(addAddr), static_cast<uint64_t>(kMMax) * kN);
    }
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(yAddr), static_cast<uint64_t>(kMMax) * kN);

    // L1 = 576 + 32 + 32 = 640 KiB <= 1024 KiB; UB = 32 + 32 + 16 + 0.5 = 80.5 KiB <= 128 KiB
    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    LocalMemAllocator<Hardware::UB> ub;

    auto bL1 = l1.Alloc<TPosition::B1, half, kMaxSplitKChunks * kBChunkElems>(); // 576 KiB L1
    auto aL1 = l1.Alloc<TPosition::A1, half, 2U * kAL1ElemsB>();                 //  32 KiB L1
    auto cL1 = l1.Alloc<TPosition::C1, half, 2U * kTileElemsB>();                //  32 KiB L1
    LocalTensor<half> cL1AsA1_0(TPosition::A1, static_cast<uint32_t>(cL1[0U].GetPhyAddr()), kTileElemsB);
    LocalTensor<half> cL1AsA1_1(TPosition::A1, static_cast<uint32_t>(cL1[kTileElemsB].GetPhyAddr()), kTileElemsB);
    auto l0A = l0a.Alloc<TPosition::A2, half, 2U * kL0AElemsB>();   //  16 KiB L0A
    auto l0B = l0b.Alloc<TPosition::B2, half, 2U * kL0BElems>();    //  32 KiB L0B
    auto l0C = l0c.Alloc<TPosition::CO1, half, 2U * kTileElemsB>(); //  32 KiB L0C
    auto accUb = ub.Alloc<float>(kTileElemsB);                      //  32 KiB UB
    auto zUb = ub.Alloc<half>(2U * kTileElemsB);                    //  32 KiB UB
    auto addUb = ub.Alloc<half>(kTileElemsB);                       //  16 KiB UB
    auto biasUb = ub.Alloc<float>(kNT);                             // 512 B UB

    FixpipeParamsV220 fp{};
    fp.mSize = static_cast<uint16_t>(kMTB);
    fp.nSize = static_cast<uint16_t>(kNT);
    fp.srcStride = static_cast<uint16_t>(kMTB);
    fp.dstStride = static_cast<uint16_t>(kNT);
    fp.ndNum = 1U;

    const DataCopyParams cpC1ToUb{1U, static_cast<uint16_t>((kTileElemsB * sizeof(half)) / 32U), 0U, 0U};
    const uint16_t nBlocks = static_cast<uint16_t>((kNT * sizeof(half)) / 32U);
    const uint16_t nGapBlocks = static_cast<uint16_t>(((kN - kNT) * sizeof(half)) / 32U);

    auto* accPtr = reinterpret_cast<__ubuf__ float*>(accUb.GetPhyAddr());
    __ubuf__ half* zPtrs[2] = {reinterpret_cast<__ubuf__ half*>(zUb[0U].GetPhyAddr()),
                               reinterpret_cast<__ubuf__ half*>(zUb[kTileElemsB].GetPhyAddr())};
    auto* addPtr = reinterpret_cast<__ubuf__ half*>(addUb.GetPhyAddr());
    auto* biasPtr = reinterpret_cast<__ubuf__ float*>(biasUb.GetPhyAddr());

    bool l0Used[2] = {false, false};
    bool l0CUsed[2] = {false, false};
    bool cL1Used[2] = {false, false};
    bool zUbUsed[2] = {false, false};
    uint32_t l0Step = 0U;
    uint32_t globalFlush = 0U;

    for (uint32_t np = 0U; np < numNPanels; ++np) {
        const uint32_t n0 = np * kNT;

        DataCopy(biasUb, biasGm[n0], kNT);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);

        uint32_t kcStart = 0U;
        for (uint32_t kb = 0U; kb < numKBlocks; ++kb) {
            const uint32_t kcCount = baseChunks + ((kb < remChunks) ? 1U : 0U);
            const bool isFirstKb = (kb == 0U);
            const bool isLastKb = (kb + 1U == numKBlocks);

            if ((np > 0U) || (kb > 0U)) {
                set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
                wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
            }
            PrefetchBPanelRange(bL1, bGm, np, kcStart, kcCount, kK);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
            if (isFirstKb) {
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
            }

            for (uint32_t mt = 0U; mt < numMTiles; ++mt) {
                const uint32_t m0 = mt * kMTB;
                const uint32_t rowsInTile = (kMMax - m0 < kMTB) ? (kMMax - m0) : kMTB;
                const uint32_t curValidM = (validM - m0 < rowsInTile) ? (validM - m0) : rowsInTile;

                if (!isFirstKb) {
                    DataCopy(accUb, wsGm[static_cast<uint64_t>(mt) * kTileElemsB], kTileElemsB);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
                }
                if (isLastKb && hasAdd && (curValidM > 0U)) {
                    const DataCopyParams cpAddToUb{static_cast<uint16_t>(curValidM), nBlocks, nGapBlocks, 0U};
                    DataCopy(addUb, addGm[static_cast<uint64_t>(m0) * kN + n0], cpAddToUb);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
                }

                PrefetchAChunk<kMTB>(aL1[0U], aGm, m0, rowsInTile, kcStart * kKL1, kK);
                set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
                if (kcCount > 1U) {
                    PrefetchAChunk<kMTB>(aL1[kAL1ElemsB], aGm, m0, rowsInTile, (kcStart + 1U) * kKL1, kK);
                    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
                }

                bool hasPending = false;
                uint32_t pendFlush = 0U;
                uint32_t pendSlot = 0U;
                bool wsWaited = isFirstKb;
                uint32_t flushIdx = 0U;

                auto drainPartial = [&]() __aicore__ {
                    WaitSlotFlag<PIPE_FIX, PIPE_MTE1, EVENT_ID5, EVENT_ID6>(pendSlot);
                    if (zUbUsed[pendSlot]) {
                        WaitSlotFlag<PIPE_V, PIPE_MTE1, EVENT_ID5, EVENT_ID6>(pendSlot);
                        zUbUsed[pendSlot] = false;
                    }
                    DataCopy(zUb[pendSlot * kTileElemsB], (pendSlot == 0U) ? cL1AsA1_0 : cL1AsA1_1, cpC1ToUb);
                    SetSlotFlag<PIPE_MTE1, PIPE_FIX, EVENT_ID5, EVENT_ID6>(pendSlot);
                    cL1Used[pendSlot] = true;
                    SetSlotFlag<PIPE_MTE1, PIPE_V, EVENT_ID5, EVENT_ID6>(pendSlot);

                    WaitSlotFlag<PIPE_MTE1, PIPE_V, EVENT_ID5, EVENT_ID6>(pendSlot);
                    if (!wsWaited) {
                        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
                        wsWaited = true;
                    }
                    if (isFirstKb && (pendFlush == 0U)) {
                        VF_CALL<AccumPartialFp32VF<kTileElemsB, true>>(accPtr, zPtrs[pendSlot]);
                    } else {
                        VF_CALL<AccumPartialFp32VF<kTileElemsB, false>>(accPtr, zPtrs[pendSlot]);
                    }
                    SetSlotFlag<PIPE_V, PIPE_MTE1, EVENT_ID5, EVENT_ID6>(pendSlot);
                    zUbUsed[pendSlot] = true;
                    hasPending = false;
                };

                for (uint32_t lkc = 0U; lkc < kcCount; ++lkc) {
                    const uint32_t l1Slot = lkc & 1U;
                    auto curAL1 = aL1[l1Slot * kAL1ElemsB];
                    auto curBL1 = bL1[lkc * kBChunkElems];

                    WaitSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(l1Slot);

                    const uint32_t kcInGroup = lkc % kKAccChunks;
                    const bool isLastInGroup = (kcInGroup + 1U == kKAccChunks) || (lkc + 1U == kcCount);
                    const uint32_t cSlot = globalFlush & 1U;
                    auto curL0C = l0C[cSlot * kTileElemsB];

                    const uint32_t s0 = l0Step & 1U;
                    const uint32_t s1 = s0 ^ 1U;

                    if (l0Used[s0]) {
                        WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID3, EVENT_ID4>(s0);
                        l0Used[s0] = false;
                    }
                    LoadASub<kMTBFrac>(l0A[s0 * kL0AElemsB], curAL1, 0U);
                    LoadBSub(l0B[s0 * kL0BElems], curBL1, 0U);
                    SetSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID3, EVENT_ID4>(s0);

                    if (l0Used[s1]) {
                        WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID3, EVENT_ID4>(s1);
                        l0Used[s1] = false;
                    }
                    LoadASub<kMTBFrac>(l0A[s1 * kL0AElemsB], curAL1, 1U);
                    LoadBSub(l0B[s1 * kL0BElems], curBL1, 1U);
                    SetSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID3, EVENT_ID4>(s1);

                    if (lkc + 2U < kcCount) {
                        SetSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(l1Slot);
                        WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(l1Slot);
                        PrefetchAChunk<kMTB>(curAL1, aGm, m0, rowsInTile, (kcStart + lkc + 2U) * kKL1, kK);
                        SetSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(l1Slot);
                    }

                    WaitSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID3, EVENT_ID4>(s0);
                    if ((kcInGroup == 0U) && l0CUsed[cSlot]) {
                        WaitSlotFlag<PIPE_FIX, PIPE_M, EVENT_ID5, EVENT_ID6>(cSlot);
                        l0CUsed[cSlot] = false;
                    }
                    mad(reinterpret_cast<__cc__ half*>(curL0C.GetPhyAddr()),
                        reinterpret_cast<__ca__ half*>(l0A[s0 * kL0AElemsB].GetPhyAddr()),
                        reinterpret_cast<__cb__ half*>(l0B[s0 * kL0BElems].GetPhyAddr()), 0, kMTB, kKSub, kNT, 0, false,
                        false, (kcInGroup == 0U));
                    SetSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID3, EVENT_ID4>(s0);
                    l0Used[s0] = true;

                    WaitSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID3, EVENT_ID4>(s1);
                    mad(reinterpret_cast<__cc__ half*>(curL0C.GetPhyAddr()),
                        reinterpret_cast<__ca__ half*>(l0A[s1 * kL0AElemsB].GetPhyAddr()),
                        reinterpret_cast<__cb__ half*>(l0B[s1 * kL0BElems].GetPhyAddr()), 0, kMTB, kKSub, kNT, 0, false,
                        false, false);
                    SetSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID3, EVENT_ID4>(s1);
                    l0Used[s1] = true;
                    l0Step += 2U;

                    if ((kcInGroup == 0U) && hasPending) {
                        drainPartial();
                    }

                    if (isLastInGroup) {
                        if (hasPending) {
                            drainPartial();
                        }
                        SetSlotFlag<PIPE_M, PIPE_FIX, EVENT_ID5, EVENT_ID6>(cSlot);
                        WaitSlotFlag<PIPE_M, PIPE_FIX, EVENT_ID5, EVENT_ID6>(cSlot);
                        if (cL1Used[cSlot]) {
                            WaitSlotFlag<PIPE_MTE1, PIPE_FIX, EVENT_ID5, EVENT_ID6>(cSlot);
                            cL1Used[cSlot] = false;
                        }
                        Fixpipe<half, half, kRowMajor>(cL1[cSlot * kTileElemsB], curL0C, fp);
                        SetSlotFlag<PIPE_FIX, PIPE_M, EVENT_ID5, EVENT_ID6>(cSlot);
                        l0CUsed[cSlot] = true;
                        SetSlotFlag<PIPE_FIX, PIPE_MTE1, EVENT_ID5, EVENT_ID6>(cSlot);

                        hasPending = true;
                        pendFlush = flushIdx;
                        pendSlot = cSlot;
                        ++flushIdx;
                        ++globalFlush;
                    }
                }

                if (hasPending) {
                    drainPartial();
                }

                set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
                wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);

                if (!isLastKb) {
                    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
                    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
                    DataCopy(wsGm[static_cast<uint64_t>(mt) * kTileElemsB], accUb, kTileElemsB);
                    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                    if (!isFirstKb) {
                        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
                        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
                    }
                } else {
                    if (hasAdd && (curValidM > 0U)) {
                        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
                    }
                    if (zUbUsed[0]) {
                        wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID5);
                        zUbUsed[0] = false;
                    }
                    DispatchEpilogue64x128(actMode, accPtr, biasPtr, addPtr, zPtrs[0], curValidM, rowsInTile);
                    if (!isFirstKb) {
                        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                    }
                    if (hasAdd && (curValidM > 0U)) {
                        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
                        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
                    }
                    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
                    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
                    {
                        const DataCopyParams cpOutToGm{static_cast<uint16_t>(rowsInTile), nBlocks, 0U, nGapBlocks};
                        DataCopy(yGm[static_cast<uint64_t>(m0) * kN + n0], zUb[0U], cpOutToGm);
                    }
                    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
                    set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID6);
                    wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID6);
                }
            }

            if (!isLastKb) {
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
            }
            kcStart += kcCount;
        }

        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
    }

    if (l0Used[0]) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    }
    if (l0Used[1]) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    }
    if (l0CUsed[0]) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
    }
    if (l0CUsed[1]) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
    }
    if (cL1Used[0]) {
        wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID5);
    }
    if (cL1Used[1]) {
        wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID6);
    }
    if (zUbUsed[0]) {
        wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID5);
    }
    if (zUbUsed[1]) {
        wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID6);
    }
    PipeBarrier<PIPE_MTE3>();
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
}

} // namespace VisionLinearImpl

extern "C" __global__ __aicore__ void vision_linear_local_lm(GM_ADDR x_gm, GM_ADDR w_gm, GM_ADDR bias_gm,
                                                             GM_ADDR add_gm, GM_ADDR ctrl_gm, GM_ADDR y_gm,
                                                             GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace VisionLinearImpl;
    REGISTER_TILING_DEFAULT(VisionLinearTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    InitSocState();

    if ((GetBlockIdx() > 0U) || (x_gm == nullptr) || (w_gm == nullptr) || (bias_gm == nullptr) || (y_gm == nullptr)) {
        return;
    }

    GET_TILING_DATA(t, tiling);
    if ((t.mMax == 0U) || (t.kDim == 0U) || (t.nDim == 0U) || (t.rowDiv == 0U)) {
        return;
    }
    if ((t.actMode == 3U) && (add_gm == nullptr)) {
        return;
    }

    if (t.bResident != 0U) {
        RunVitLinearResident128(x_gm, w_gm, bias_gm, add_gm, ctrl_gm, y_gm, t);
    } else {
        RunVitLinearKSplit(x_gm, w_gm, bias_gm, add_gm, ctrl_gm, y_gm, workspace, t);
    }
}
