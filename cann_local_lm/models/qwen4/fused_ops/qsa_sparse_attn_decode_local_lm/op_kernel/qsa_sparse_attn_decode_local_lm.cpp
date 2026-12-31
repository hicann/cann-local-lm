// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

/*
 * Fused QsaSparseAttnDecodeLocalLM (Kirin X90, 1 AI Core, 0 reg-WAIT, 0 BAR.F):
 *   Replaces QsaGatherDequantKvLocalLM + QsaFlashDecodeLocalLM + QsaSigmoidGate[Quant]LocalLM
 *   for narrow decode (rows = 1..4) directly over striped K8 + row-major V8 KV cache:
 *     - B4: SIMD Squeeze/AR index compaction + zero-merge M=1 fast path + sentinel 4-way merge
 *       with kMaxCols=2560 (512 KiB L1, 113.5 KiB UB) keeping 4-row union in single-pass fast path.
 *     - B2: Non-overlapping double-buffered rawBufUb (2x16 KiB) + stageUb (2x32 KiB) for BOTH K8
 *       and V8 (0 in-place LocalMemBar), FRACTAL_NZ UB->L1 pack, 1-tile-lagged 6-pipe overlap.
 *     - B3: SIMD BuildFloatMaskVF + double-buffered overlapped probsChunk0/1 2-pass exact Softmax.
 *     - B1: Sink/Tail-isolated + 8-tile ping-pong middle-chunk L0C accumulation in Pass 3 (async flush to
 *       dead scoresC1, 0 UB/L1 added, PipeBarrier<PIPE_M> for M=16 single-bt) + DirectCcToL1/Ub (0 BAR.F)
 *       + Pass 4 FP32 multi-chunk sum & Sigmoid Gate (+ A8 quant).
 */
#include "kernel_operator.h"
#include "qwen4_qsa_decode_contract.h"
#include "qwen4_qsa_sparse_attn_decode_tiling.h"

namespace {
using namespace AscendC;
using namespace qwen4_qsa;
namespace Reg = MicroAPI;

constexpr uint32_t kGroups = kKvHeads;    // 2
constexpr uint32_t kHeads = kGqaHeads;    // 8
constexpr uint32_t kHeadDim = kHeadWidth; // 256
constexpr uint32_t kPhysM = 16U;          // 2 batch rows x 8 heads
constexpr uint32_t kMaxBatch = 4U;
constexpr uint32_t kMaxBTiles = 2U;
constexpr uint32_t kGroupElems = kHeads * kHeadDim;     // 2048
constexpr uint32_t kTotalElems = kGroups * kGroupElems; // 4096
constexpr uint32_t kPairElems = kPhysM * kHeadDim;      // 4096
constexpr uint32_t kTile = 64U;
constexpr uint32_t kTileElems = kTile * kHeadDim; // 16384 halfs = 32 KiB
constexpr uint32_t kMaxCols = 2560U;              // 40 x 64 (multiple of 256)
constexpr uint32_t kKvL1Slots = 4U;               // 4 x 32 KiB = 128 KiB
constexpr uint32_t kKvL1Mask = kKvL1Slots - 1U;
constexpr uint32_t kSoftChunk = 4U;
constexpr uint32_t kSoftSlotHalfs = kSoftChunk * kMaxCols;    // 10240 halfs = 20 KiB
constexpr uint32_t kPvL0CStrideHalf = kPhysM * kHeadDim * 2U; // 8192 half-views = 16 KiB
constexpr uint32_t kL0cSlots = 8U;                            // 8 x 16 KiB = 128 KiB <= 128 KiB
constexpr uint32_t kMidChunkTiles = 8U;                       // <= 5 mid chunks (80 KiB <= 160 KiB)
constexpr uint32_t kScaleWinTokens = 8192U;                   // 8192 f32 = 32 KiB (<32768 B Reg::Gather range!)
#ifndef QWEN4_QSA_VERIFY_FUSED
constexpr uint32_t kCompStride = 1088U; // >= kSlots + 1 (32B aligned)
#endif
constexpr uint32_t kIndexElements = ((kSlots + 63U) / 64U) * 64U; // 1088
constexpr uint32_t kLanesF32 = 64U;
constexpr uint32_t kLanesF16 = 128U;
constexpr float kAttnScale = 0.0625f;

constexpr Reg::CastTrait kH2F{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                              RoundMode::UNKNOWN};
constexpr Reg::CastTrait kS8ToH{Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                RoundMode::CAST_NONE};
constexpr Reg::CastTrait kF2H{Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                              RoundMode::CAST_RINT};
constexpr Reg::CastTrait kF2HOdd{Reg::RegLayout::ONE, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                 RoundMode::CAST_RINT};
constexpr Reg::CastTrait kEvenH2F{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                  RoundMode::UNKNOWN};
constexpr Reg::CastTrait kOddH2F{Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                 RoundMode::UNKNOWN};

template <pipe_t Src, pipe_t Dst, event_t E0, event_t E1>
__aicore__ inline void SetFlag2(uint32_t sel)
{
    if (sel == 0U) {
        set_flag(Src, Dst, E0);
    } else {
        set_flag(Src, Dst, E1);
    }
}

template <pipe_t Src, pipe_t Dst, event_t E0, event_t E1>
__aicore__ inline void WaitFlag2(uint32_t sel)
{
    if (sel == 0U) {
        wait_flag(Src, Dst, E0);
    } else {
        wait_flag(Src, Dst, E1);
    }
}

template <pipe_t Src, pipe_t Dst, event_t E0, event_t E1, event_t E2, event_t E3>
__aicore__ inline void SetFlag4(uint32_t sel)
{
    if (sel == 0U) {
        set_flag(Src, Dst, E0);
    } else if (sel == 1U) {
        set_flag(Src, Dst, E1);
    } else if (sel == 2U) {
        set_flag(Src, Dst, E2);
    } else {
        set_flag(Src, Dst, E3);
    }
}

template <pipe_t Src, pipe_t Dst, event_t E0, event_t E1, event_t E2, event_t E3>
__aicore__ inline void WaitFlag4(uint32_t sel)
{
    if (sel == 0U) {
        wait_flag(Src, Dst, E0);
    } else if (sel == 1U) {
        wait_flag(Src, Dst, E1);
    } else if (sel == 2U) {
        wait_flag(Src, Dst, E2);
    } else {
        wait_flag(Src, Dst, E3);
    }
}

// Direct Kirin X90 Fixpipe intrinsics -> ZERO BAR.F and ZERO redundant set_loop3_para!
// Requires set_loop3_para(1ULL) once before use.
__aicore__ inline void DirectCcToL1(const LocalTensor<half>& dst, const LocalTensor<half>& src, uint16_t m, uint16_t n,
                                    uint16_t srcStride, uint32_t dstStride)
{
    copy_matrix_cc_to_cbuf(
        reinterpret_cast<__cbuf__ half*>(dst.GetPhyAddr()), reinterpret_cast<__cc__ half*>(src.GetPhyAddr()), 0U, n, m,
        dstStride, srcStride, 0U, 0U, static_cast<uint64_t>(QuantMode_t::NoQuant), 0U, false, true,
        static_cast<uint64_t>(QuantMode_post::NoConv), 0U, false, false, 0U, false, false, false, false);
}

__aicore__ inline void DirectCcToUb(const LocalTensor<half>& dst, const LocalTensor<half>& src, uint16_t m, uint16_t n,
                                    uint16_t srcStride, uint32_t dstStride)
{
    copy_matrix_cc_to_ub(
        reinterpret_cast<__ubuf__ half*>(dst.GetPhyAddr()), reinterpret_cast<__cc__ half*>(src.GetPhyAddr()), 0U, n, m,
        dstStride, srcStride, 0U, 0U, static_cast<uint64_t>(QuantMode_t::NoQuant), 0U, false, true,
        static_cast<uint64_t>(QuantMode_post::NoConv), 0U, false, false, 0U, false, false, false, false);
}

// Coalesced 32 KiB window scale gather (<=256K): extracts all unionLen FP32 scales into UB-resident headScaleUb!
__simd_vf__ inline void GatherHeadWindowScalesVF(__ubuf__ uint32_t* unionIdsPtr, __ubuf__ uint32_t* winBufU32,
                                                 __ubuf__ float* dstScalePtr, uint32_t paddedLen, uint32_t wIdx,
                                                 uint32_t firstWin)
{
    auto allU32 = Reg::CreateMask<uint32_t>();
    auto allF = Reg::CreateMask<float>();
    Reg::RegTensor<uint32_t> mask24, mask8191;
    Reg::RegTensor<float> zeroF;
    Reg::Duplicate(mask24, static_cast<uint32_t>(0x00FFFFFFU), allU32);
    Reg::Duplicate(mask8191, static_cast<uint32_t>(kScaleWinTokens - 1U), allU32);
    Reg::Duplicate(zeroF, 0.0f, allF);

    for (uint32_t i = 0U; i < paddedLen; i += kLanesF32) {
        Reg::RegTensor<uint32_t> rawId, cleanId, wCur, relIdx, rawU;
        Reg::MaskReg mInWin;
        Reg::LoadAlign(rawId, unionIdsPtr + i);
        Reg::And(cleanId, rawId, mask24, allU32);
        Reg::ShiftRights(wCur, cleanId, static_cast<int16_t>(13), allU32);
        Reg::Compares<uint32_t, CMPMODE::EQ>(mInWin, wCur, wIdx, allU32);
        Reg::And(relIdx, cleanId, mask8191, allU32);
        Reg::Gather<uint32_t, uint32_t, uint32_t>(rawU, winBufU32, relIdx, mInWin);
        auto& rawF = reinterpret_cast<Reg::RegTensor<float>&>(rawU);
        Reg::RegTensor<float> outF;
        if (firstWin != 0U) {
            Reg::Select<float>(outF, rawF, zeroF, mInWin);
        } else {
            Reg::RegTensor<float> curF;
            Reg::LoadAlign(curF, dstScalePtr + i);
            Reg::Select<float>(outF, rawF, curF, mInWin);
        }
        Reg::StoreAlign(dstScalePtr + i, outF, allF);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__aicore__ inline void PreloadHeadScalesF32(GlobalTensor<float>& scaleHeadGm, uint32_t scaleEnd, uint32_t unionLen,
                                            uint32_t winMask, LocalTensor<uint32_t>& unionIdsUb,
                                            LocalTensor<int8_t>& rawBufUb, LocalTensor<float>& headScaleUb)
{
    auto winBufF = rawBufUb.ReinterpretCast<float>();
    auto* unionIdsPtr = reinterpret_cast<__ubuf__ uint32_t*>(unionIdsUb.GetPhyAddr());
    auto* winBufU32 = reinterpret_cast<__ubuf__ uint32_t*>(winBufF.GetPhyAddr());
    auto* dstScalePtr = reinterpret_cast<__ubuf__ float*>(headScaleUb.GetPhyAddr());
    const uint32_t paddedLen = (unionLen + kLanesF32 - 1U) & ~(kLanesF32 - 1U);
    bool isFirst = true;
    uint32_t wm = winMask;
    while (wm != 0U) {
        const uint32_t w = static_cast<uint32_t>(__builtin_ctz(wm));
        wm &= (wm - 1U);
        const uint32_t winBase = w << 13U;
        const uint32_t rem = (winBase < scaleEnd) ? (scaleEnd - winBase) : 0U;
        const uint32_t winToks = (rem < kScaleWinTokens) ? rem : kScaleWinTokens;
        if (winToks > 0U) {
            DataCopy(winBufF[0], scaleHeadGm[static_cast<uint64_t>(winBase)], winToks);
#ifdef QWEN4_QSA_VERIFY_FUSED
            // Sorted unique IDs imply at most winToks entries in the final
            // window. A short suffix can skip the earlier complete vectors.
            const uint32_t skip = (wm == 0U && unionLen > winToks) ? ((unionLen - winToks) & ~(kLanesF32 - 1U)) : 0U;
#else
            constexpr uint32_t skip = 0U;
#endif
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            VF_CALL<GatherHeadWindowScalesVF>(unionIdsPtr + skip, winBufU32, dstScalePtr + skip, paddedLen - skip, w,
                                              isFirst ? 1U : 0U);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            isFirst = false;
        }
    }
    PipeBarrier<PIPE_V>();
}

__simd_callee__ inline void LoadH2F(Reg::RegTensor<float>& v, __ubuf__ half* p, Reg::MaskReg m)
{
    Reg::RegTensor<half> h;
    Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h, p);
    Reg::Cast<float, half, kH2F>(v, h, m);
}

__simd_callee__ inline void RoundHalf(Reg::RegTensor<float>& dst, Reg::RegTensor<float>& src, Reg::MaskReg m)
{
    Reg::RegTensor<half> h;
    Reg::Cast<half, float, kF2H>(h, src, m);
    Reg::Cast<float, half, kH2F>(dst, h, m);
}

__simd_callee__ inline void StoreHalf(__ubuf__ half* p, Reg::RegTensor<float>& v, Reg::MaskReg m)
{
    Reg::RegTensor<half> h;
    Reg::Cast<half, float, kF2H>(h, v, m);
    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(p, h, m);
}

// Zero-vgather 0-ULP bit-exact 256-elem row FP16(exact int8) -> FP32 scale -> 2x256B linear ND FP16 (6 live regs!).
__simd_callee__ inline void ScaleAndStoreRow256Nd(Reg::RegTensor<half>& h0, Reg::RegTensor<half>& h1,
                                                  __ubuf__ float* scalePtr, Reg::MaskReg allF, Reg::MaskReg allH,
                                                  Reg::MaskReg evenMaskH, __ubuf__ half* dstRow)
{
    Reg::RegTensor<float> scale, v0, v1, v2, v3;
    Reg::RegTensor<half> o0, o1, o2, o3;
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(scale, scalePtr);
    Reg::Cast<float, half, kEvenH2F>(v0, h0, allH);
    Reg::Cast<float, half, kOddH2F>(v1, h0, allH);
    Reg::Cast<float, half, kEvenH2F>(v2, h1, allH);
    Reg::Cast<float, half, kOddH2F>(v3, h1, allH);
    Reg::Mul(v0, v0, scale, allF);
    Reg::Mul(v1, v1, scale, allF);
    Reg::Mul(v2, v2, scale, allF);
    Reg::Mul(v3, v3, scale, allF);
    Reg::Cast<half, float, kF2H>(o0, v0, allF);
    Reg::Cast<half, float, kF2HOdd>(o1, v1, allF);
    Reg::Cast<half, float, kF2H>(o2, v2, allF);
    Reg::Select<half>(o0, o0, o1, evenMaskH);
    Reg::Cast<half, float, kF2HOdd>(o3, v3, allF);
    Reg::StoreAlign(dstRow + 0U, o0, allH);
    Reg::Select<half>(o2, o2, o3, evenMaskH);
    Reg::StoreAlign(dstRow + 128U, o2, allH);
}

// Single-VF ZERO-VGATHER dequant for BOTH K8 (uniform [8 stripes, 64 rows, 32 B], const stride=64) and
// V8 (linear [64, 256] via DIST_UNPACK_B8 + kS8ToH) -> linear ND [64, 256] FP16 + integrated tail zero!
template <bool IsK8>
__simd_vf__ inline void DequantTileToNdVF(__ubuf__ int8_t* rawTile, __ubuf__ float* tileScales, __ubuf__ half* dstNd,
                                          uint32_t rows)
{
    auto allF = Reg::CreateMask<float>();
    auto allH = Reg::CreateMask<half>();
    auto allU16 = Reg::CreateMask<uint16_t>();
    auto allI8 = Reg::CreateMask<int8_t>();

    Reg::MaskReg evenMaskH;
    {
        Reg::RegTensor<int16_t> ar16;
        Reg::RegTensor<uint16_t> c1, evenBit;
        Reg::Arange(ar16, static_cast<int16_t>(0));
        Reg::Duplicate(c1, static_cast<uint16_t>(1U), allU16);
        Reg::And(evenBit, reinterpret_cast<Reg::RegTensor<uint16_t>&>(ar16), c1, allU16);
        Reg::Compares<uint16_t, CMPMODE::EQ>(evenMaskH, evenBit, static_cast<uint16_t>(0U), allU16);
    }

    for (uint32_t j = 0U; j < rows; ++j) {
        Reg::RegTensor<half> h0, h1;
        if constexpr (IsK8) {
            Reg::RegTensor<int8_t> kRow;
            Reg::RegTensor<int16_t> lo16, hi16;
            Reg::LoadAlign<int8_t, Reg::DataCopyMode::DATA_BLOCK_COPY>(kRow, rawTile + j * kKeySegment,
                                                                       static_cast<uint16_t>(kTile), allI8);
            Reg::UnPack<int16_t, int8_t, Reg::HighLowPart::LOWEST>(lo16, kRow);
            Reg::UnPack<int16_t, int8_t, Reg::HighLowPart::HIGHEST>(hi16, kRow);
            Reg::Cast<half, int8_t, kS8ToH>(h0, reinterpret_cast<Reg::RegTensor<int8_t>&>(lo16), allH);
            Reg::Cast<half, int8_t, kS8ToH>(h1, reinterpret_cast<Reg::RegTensor<int8_t>&>(hi16), allH);
        } else {
            Reg::RegTensor<int8_t> c0, c1;
            Reg::LoadAlign<int8_t, Reg::LoadDist::DIST_UNPACK_B8>(c0, rawTile + j * kHeadDim);
            Reg::LoadAlign<int8_t, Reg::LoadDist::DIST_UNPACK_B8>(c1, rawTile + j * kHeadDim + 128U);
            Reg::Cast<half, int8_t, kS8ToH>(h0, c0, allH);
            Reg::Cast<half, int8_t, kS8ToH>(h1, c1, allH);
        }
        ScaleAndStoreRow256Nd(h0, h1, tileScales + j, allF, allH, evenMaskH, dstNd + j * kHeadDim);
    }

    if (rows < kTile) {
        Reg::RegTensor<uint16_t> z16;
        Reg::Duplicate(z16, static_cast<uint16_t>(0U), allU16);
        auto* dst16 = reinterpret_cast<__ubuf__ uint16_t*>(dstNd + rows * kHeadDim);
        const uint32_t remElems = (kTile - rows) * kHeadDim;
        for (uint32_t i = 0U; i < remElems; i += 128U) {
            Reg::StoreAlign(dst16 + i, z16, allU16);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void ZeroHalfVF(__ubuf__ half* dst, uint32_t count)
{
    auto all16 = Reg::CreateMask<uint16_t>();
    Reg::RegTensor<uint16_t> z16;
    Reg::Duplicate(z16, uint16_t{0U}, all16);
    auto* dst16 = reinterpret_cast<__ubuf__ uint16_t*>(dst);
    const uint32_t n128 = (count + 127U) & ~127U;
    for (uint32_t i = 0U; i < n128; i += 128U) {
        Reg::StoreAlign(dst16 + i, z16, all16);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void CompactRowIndicesVF(__ubuf__ int32_t* src, __ubuf__ int32_t* out, int32_t limit)
{
    uint32_t left = kSlots;
    auto all = Reg::CreateMask<int32_t>();
    Reg::RegTensor<int32_t> indices, zero, bound, packed;
    Reg::Duplicate(zero, int32_t{0}, all);
    Reg::Duplicate(bound, limit, all);
    Reg::UnalignRegForStore store;
    Reg::ClearSpr<SpecialPurposeReg::AR>();
    for (uint16_t i = 0U; i < static_cast<uint16_t>(kIndexElements); i += 64U) {
        auto live = Reg::UpdateMask<int32_t>(left);
        Reg::MaskReg nonnegative, valid;
        Reg::DataCopy(indices, src + i);
        Reg::Compare<int32_t, CMPMODE::GE>(nonnegative, indices, zero, live);
        Reg::Compare<int32_t, CMPMODE::LT>(valid, indices, bound, nonnegative);
        Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(packed, indices, valid);
        Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(out, packed, store);
    }
    Reg::StoreUnAlignPost(out, store);
}

__aicore__ inline uint32_t CompactRowIndices(__ubuf__ int32_t* src, __ubuf__ uint32_t* dst, uint32_t capacity)
{
    const int32_t limit = static_cast<int32_t>(capacity);
    auto* out = reinterpret_cast<__ubuf__ int32_t*>(dst);
    VF_CALL<CompactRowIndicesVF>(src, out, limit);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    return static_cast<uint32_t>(Reg::GetSpr<SpecialPurposeReg::AR>()) >> 2U;
}

__simd_vf__ inline void BuildSingleFloatMaskVF(__ubuf__ float* maskF, uint32_t validLen, uint32_t paddedLen)
{
    auto m32 = Reg::CreateMask<int32_t>();
    Reg::RegTensor<int32_t> idx, lim;
    Reg::RegTensor<float> zeroF, negInfF, outF;
    Reg::Arange(idx, int32_t{0});
    Reg::Duplicate(lim, static_cast<int32_t>(validLen), m32);
    Reg::Duplicate(zeroF, 0.0f, m32);
    Reg::Duplicate(negInfF, -1.0e30f, m32);
    for (uint32_t i = 0U; i < paddedLen; i += kLanesF32) {
        Reg::MaskReg validM;
        Reg::Compare<int32_t, CMPMODE::LT>(validM, idx, lim, m32);
        Reg::Select<float>(outF, zeroF, negInfF, validM);
        Reg::StoreAlign(maskF + i, outF, m32);
        Reg::Adds(idx, idx, static_cast<int32_t>(kLanesF32), m32);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

template <Reg::HighLowPart Part>
__simd_callee__ inline void EmitMask64FromU16(__ubuf__ float* dst, Reg::RegTensor<uint16_t>& u16,
                                              Reg::RegTensor<int32_t>& zeroI, Reg::RegTensor<float>& zeroF,
                                              Reg::RegTensor<float>& negInfF, Reg::MaskReg m32)
{
    Reg::RegTensor<uint32_t> u32;
    Reg::RegTensor<float> outF;
    Reg::MaskReg validM;
    Reg::UnPack<uint32_t, uint16_t, Part>(u32, u16);
    Reg::Compare<int32_t, CMPMODE::NE>(validM, reinterpret_cast<Reg::RegTensor<int32_t>&>(u32), zeroI, m32);
    Reg::Select<float>(outF, zeroF, negInfF, validM);
    Reg::StoreAlign(dst, outF, m32);
}

__simd_vf__ inline void BuildBitFloatMaskVF(__ubuf__ uint8_t* colMask, __ubuf__ float* maskF, uint8_t bitMask,
                                            uint32_t paddedLen)
{
    auto m8 = Reg::CreateMask<uint8_t>();
    auto m32 = Reg::CreateMask<int32_t>();
    Reg::RegTensor<uint8_t> bitVec;
    Reg::RegTensor<int32_t> zeroI;
    Reg::RegTensor<float> zeroF, negInfF;
    Reg::Duplicate(bitVec, bitMask, m8);
    Reg::Duplicate(zeroI, int32_t{0}, m32);
    Reg::Duplicate(zeroF, 0.0f, m32);
    Reg::Duplicate(negInfF, -1.0e30f, m32);
    const uint32_t aligned256 = (paddedLen + 255U) & ~255U;
    for (uint32_t i = 0U; i < aligned256; i += 256U) {
        Reg::RegTensor<uint8_t> raw, masked;
        Reg::RegTensor<uint16_t> lo, hi;
        Reg::DataCopy(raw, colMask + i);
        Reg::And(masked, raw, bitVec, m8);
        Reg::UnPack<uint16_t, uint8_t, Reg::HighLowPart::LOWEST>(lo, masked);
        Reg::UnPack<uint16_t, uint8_t, Reg::HighLowPart::HIGHEST>(hi, masked);
        EmitMask64FromU16<Reg::HighLowPart::LOWEST>(maskF + i + 0U, lo, zeroI, zeroF, negInfF, m32);
        EmitMask64FromU16<Reg::HighLowPart::HIGHEST>(maskF + i + 64U, lo, zeroI, zeroF, negInfF, m32);
        EmitMask64FromU16<Reg::HighLowPart::LOWEST>(maskF + i + 128U, hi, zeroI, zeroF, negInfF, m32);
        EmitMask64FromU16<Reg::HighLowPart::HIGHEST>(maskF + i + 192U, hi, zeroI, zeroF, negInfF, m32);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__aicore__ inline void DequantK8TileToNd(LocalTensor<int8_t> rawK, LocalTensor<float> tileScales,
                                         LocalTensor<half> dstNd, uint32_t rows)
{
    VF_CALL<DequantTileToNdVF<true>>(reinterpret_cast<__ubuf__ int8_t*>(rawK.GetPhyAddr()),
                                     reinterpret_cast<__ubuf__ float*>(tileScales.GetPhyAddr()),
                                     reinterpret_cast<__ubuf__ half*>(dstNd.GetPhyAddr()), rows);
}

__aicore__ inline void DequantV8TileToNd(LocalTensor<int8_t> rawV, LocalTensor<float> tileScales,
                                         LocalTensor<half> dstNd, uint32_t rows)
{
    VF_CALL<DequantTileToNdVF<false>>(reinterpret_cast<__ubuf__ int8_t*>(rawV.GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ float*>(tileScales.GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ half*>(dstNd.GetPhyAddr()), rows);
}

// 2x-interleaved exact masked Softmax (<=10 live regs, 0-ULP bit-exact; drops redundant Pass-2 maskF reload!).
__simd_vf__ inline void Softmax4HeadsExactMaskedVF(__ubuf__ half* probsChunk, __ubuf__ float* rowF,
                                                   __ubuf__ float* maskF, __ubuf__ float* postScaleOut,
                                                   uint32_t paddedLen, float scaleVal)
{
    auto all = Reg::CreateMask<float>();
    auto all16 = Reg::CreateMask<uint16_t>();
    auto firstF = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    Reg::RegTensor<int16_t> idxTmp;
    Reg::RegTensor<uint16_t> one16;
    Reg::Arange(idxTmp, static_cast<int16_t>(0));
    auto& indices = reinterpret_cast<Reg::RegTensor<uint16_t>&>(idxTmp);
    Reg::Duplicate(one16, static_cast<uint16_t>(1U), all16);
    Reg::And(indices, indices, one16, all16);

    Reg::RegTensor<float> negInf, zeroF, oneF, sixteenthF;
    Reg::Duplicate(negInf, -1.0e30f, all);
    Reg::Duplicate(zeroF, 0.0f, all);
    Reg::Duplicate(oneF, 1.0f, all);
    Reg::Duplicate(sixteenthF, 0.0625f, all);
    const uint32_t len128 = paddedLen & ~127U;

    for (uint32_t qi = 0U; qi < kSoftChunk; ++qi) {
        __ubuf__ half* rowH = probsChunk + qi * kMaxCols;
        Reg::RegTensor<float> vMax0, vMax1, sMax, bMax;
        Reg::Duplicate(vMax0, -1.0e30f, all);
        Reg::Duplicate(vMax1, -1.0e30f, all);
        for (uint32_t i = 0U; i < len128; i += 128U) {
            Reg::RegTensor<half> h0, h1;
            Reg::RegTensor<float> a0, a1, mf0, mf1;
            Reg::MaskReg m0, m1;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h0, rowH + i);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h1, rowH + i + 64U);
            Reg::LoadAlign(mf0, maskF + i);
            Reg::LoadAlign(mf1, maskF + i + 64U);
            Reg::Cast<float, half, kH2F>(a0, h0, all);
            Reg::Cast<float, half, kH2F>(a1, h1, all);
            Reg::Muls(a0, a0, scaleVal, all);
            Reg::Muls(a1, a1, scaleVal, all);
            Reg::Cast<half, float, kF2H>(h0, a0, all);
            Reg::Cast<half, float, kF2H>(h1, a1, all);
            Reg::Compare<float, CMPMODE::EQ>(m0, mf0, zeroF, all);
            Reg::Compare<float, CMPMODE::EQ>(m1, mf1, zeroF, all);
            Reg::Cast<float, half, kH2F>(a0, h0, all);
            Reg::Cast<float, half, kH2F>(a1, h1, all);
            Reg::Select<float>(a0, a0, negInf, m0);
            Reg::Select<float>(a1, a1, negInf, m1);
            Reg::StoreAlign(rowF + i, a0, all);
            Reg::StoreAlign(rowF + i + 64U, a1, all);
            Reg::Max(vMax0, vMax0, a0, all);
            Reg::Max(vMax1, vMax1, a1, all);
        }
        if (len128 < paddedLen) {
            Reg::RegTensor<float> a0, mf0;
            Reg::MaskReg m0;
            LoadH2F(a0, rowH + len128, all);
            Reg::LoadAlign(mf0, maskF + len128);
            Reg::Muls(a0, a0, scaleVal, all);
            RoundHalf(a0, a0, all);
            Reg::Compare<float, CMPMODE::EQ>(m0, mf0, zeroF, all);
            Reg::Select<float>(a0, a0, negInf, m0);
            Reg::StoreAlign(rowF + len128, a0, all);
            Reg::Max(vMax0, vMax0, a0, all);
        }
        Reg::Max(vMax0, vMax0, vMax1, all);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        Reg::ReduceMax(sMax, vMax0, all);
        Reg::Gather<uint16_t, uint16_t>(reinterpret_cast<Reg::RegTensor<uint16_t>&>(bMax),
                                        reinterpret_cast<Reg::RegTensor<uint16_t>&>(sMax), indices);

        // Pass 2: masked entries are -1e30f and finite FP16 bMax >= -4096f -> Exp(-1e30f - bMax) === +0.0f exact!
        Reg::RegTensor<float> vSum0, vSum1, sSum, bSum;
        Reg::Duplicate(vSum0, 0.0f, all);
        Reg::Duplicate(vSum1, 0.0f, all);
        for (uint32_t i = 0U; i < len128; i += 128U) {
            Reg::RegTensor<float> a0, a1;
            Reg::LoadAlign(a0, rowF + i);
            Reg::LoadAlign(a1, rowF + i + 64U);
            Reg::Sub(a0, a0, bMax, all);
            Reg::Sub(a1, a1, bMax, all);
            Reg::Exp(a0, a0, all);
            Reg::Exp(a1, a1, all);
            Reg::StoreAlign(rowF + i, a0, all);
            Reg::StoreAlign(rowF + i + 64U, a1, all);
            Reg::Add(vSum0, vSum0, a0, all);
            Reg::Add(vSum1, vSum1, a1, all);
        }
        if (len128 < paddedLen) {
            Reg::RegTensor<float> a0;
            Reg::LoadAlign(a0, rowF + len128);
            Reg::Sub(a0, a0, bMax, all);
            Reg::Exp(a0, a0, all);
            Reg::StoreAlign(rowF + len128, a0, all);
            Reg::Add(vSum0, vSum0, a0, all);
        }
        Reg::Add(vSum0, vSum0, vSum1, all);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        Reg::ReduceSum(sSum, vSum0, all);
        Reg::Gather<uint16_t, uint16_t>(reinterpret_cast<Reg::RegTensor<uint16_t>&>(bSum),
                                        reinterpret_cast<Reg::RegTensor<uint16_t>&>(sSum), indices);

        Reg::RegTensor<float> invSum, invDiv, invScale, postScale;
        Reg::Div(invSum, oneF, bSum, all);
        Reg::Muls(invDiv, invSum, 16.0f, all);
        Reg::Min(invScale, invDiv, oneF, all);
        Reg::Max(postScale, invSum, sixteenthF, all);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(postScaleOut + qi * 8U, postScale, firstF);

        for (uint32_t i = 0U; i < len128; i += 128U) {
            Reg::RegTensor<float> a0, a1;
            Reg::RegTensor<half> h0, h1;
            Reg::LoadAlign(a0, rowF + i);
            Reg::LoadAlign(a1, rowF + i + 64U);
            Reg::Mul(a0, a0, invScale, all);
            Reg::Mul(a1, a1, invScale, all);
            Reg::Cast<half, float, kF2H>(h0, a0, all);
            Reg::Cast<half, float, kF2H>(h1, a1, all);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(rowH + i, h0, all);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(rowH + i + 64U, h1, all);
        }
        if (len128 < paddedLen) {
            Reg::RegTensor<float> a0;
            Reg::LoadAlign(a0, rowF + len128);
            Reg::Mul(a0, a0, invScale, all);
            StoreHalf(rowH + len128, a0, all);
        }
        Reg::LocalMemBar<Reg::MemType::VEC_LOAD, Reg::MemType::VEC_STORE>();
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }
}

__simd_callee__ inline void ApplyGateStore128(Reg::RegTensor<float>& ctx0, Reg::RegTensor<float>& ctx1,
                                              Reg::RegTensor<float>& pScale, Reg::RegTensor<float>& ones,
                                              Reg::RegTensor<float>& lower, __ubuf__ half* gateH, __ubuf__ half* outH,
                                              uint32_t i0, uint32_t i1, Reg::MaskReg all)
{
    Reg::RegTensor<float> g0, g1;
    Reg::RegTensor<half> h0, h1;
    Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h0, gateH + i0);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h1, gateH + i1);
    Reg::Mul<float>(ctx0, ctx0, pScale, all);
    Reg::Mul<float>(ctx1, ctx1, pScale, all);
    Reg::Cast<float, half, kH2F>(g0, h0, all);
    Reg::Cast<float, half, kH2F>(g1, h1, all);
    Reg::Cast<half, float, kF2H>(h0, ctx0, all);
    Reg::Cast<half, float, kF2H>(h1, ctx1, all);
    Reg::Max<float>(g0, g0, lower, all);
    Reg::Max<float>(g1, g1, lower, all);
    Reg::Muls<float>(g0, g0, -1.0f, all);
    Reg::Muls<float>(g1, g1, -1.0f, all);
    Reg::Cast<float, half, kH2F>(ctx0, h0, all);
    Reg::Cast<float, half, kH2F>(ctx1, h1, all);
    Reg::Exp<float>(g0, g0, all);
    Reg::Exp<float>(g1, g1, all);
    Reg::Adds<float>(g0, g0, 1.0f, all);
    Reg::Adds<float>(g1, g1, 1.0f, all);
    Reg::Div<float>(g0, ones, g0, all);
    Reg::Div<float>(g1, ones, g1, all);
    Reg::Cast<half, float, kF2H>(h0, g0, all);
    Reg::Cast<half, float, kF2H>(h1, g1, all);
    Reg::Cast<float, half, kH2F>(g0, h0, all);
    Reg::Cast<float, half, kH2F>(g1, h1, all);
    Reg::Mul<float>(ctx0, ctx0, g0, all);
    Reg::Mul<float>(ctx1, ctx1, g1, all);
    Reg::Cast<half, float, kF2H>(h0, ctx0, all);
    Reg::Cast<half, float, kF2H>(h1, ctx1, all);
    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(outH + i0, h0, all);
    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(outH + i1, h1, all);
}

template <uint32_t NParts>
__simd_vf__ inline void GateEpiloguePartsVF(__ubuf__ half* part0H, __ubuf__ half* part1H, __ubuf__ float* postScaleUb,
                                            __ubuf__ half* gateH, __ubuf__ half* outH, uint32_t totalHeads)
{
    auto all = Reg::CreateMask<float>();
    Reg::RegTensor<float> ones, lower;
    Reg::Duplicate<float>(ones, 1.0f, all);
    Reg::Duplicate<float>(lower, -80.0f, all);
    for (uint32_t qi = 0U; qi < totalHeads; ++qi) {
        Reg::RegTensor<float> pScale;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(pScale, postScaleUb + qi * 8U);
        const uint32_t rowBase = qi * kHeadDim;
        for (uint32_t off = 0U; off < kHeadDim; off += 128U) {
            const uint32_t i0 = rowBase + off;
            const uint32_t i1 = i0 + 64U;
            Reg::RegTensor<float> ctx0, ctx1;
            LoadH2F(ctx0, part0H + i0, all);
            LoadH2F(ctx1, part0H + i1, all);
            if constexpr (NParts >= 2U) {
                Reg::RegTensor<float> tmp0, tmp1;
                LoadH2F(tmp0, part1H + i0, all);
                LoadH2F(tmp1, part1H + i1, all);
                Reg::Add<float>(ctx0, ctx0, tmp0, all);
                Reg::Add<float>(ctx1, ctx1, tmp1, all);
            }
            ApplyGateStore128(ctx0, ctx1, pScale, ones, lower, gateH, outH, i0, i1, all);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void InitAccFp32From2HalfVF(__ubuf__ float* accF, __ubuf__ half* part0H, __ubuf__ half* part1H,
                                               uint32_t totalHeads)
{
    auto all = Reg::CreateMask<float>();
    const uint32_t totalElems = totalHeads * kHeadDim;
    for (uint32_t i = 0U; i < totalElems; i += 128U) {
        Reg::RegTensor<float> a0, a1, b0, b1;
        LoadH2F(a0, part0H + i, all);
        LoadH2F(a1, part0H + i + 64U, all);
        LoadH2F(b0, part1H + i, all);
        LoadH2F(b1, part1H + i + 64U, all);
        Reg::Add<float>(a0, a0, b0, all);
        Reg::Add<float>(a1, a1, b1, all);
        Reg::StoreAlign(accF + i, a0, all);
        Reg::StoreAlign(accF + i + 64U, a1, all);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void AccHalfToFp32VF(__ubuf__ float* accF, __ubuf__ half* chunkH, uint32_t totalHeads)
{
    auto all = Reg::CreateMask<float>();
    const uint32_t totalElems = totalHeads * kHeadDim;
    for (uint32_t i = 0U; i < totalElems; i += 128U) {
        Reg::RegTensor<float> a0, a1, b0, b1;
        Reg::LoadAlign(a0, accF + i);
        Reg::LoadAlign(a1, accF + i + 64U);
        LoadH2F(b0, chunkH + i, all);
        LoadH2F(b1, chunkH + i + 64U, all);
        Reg::Add<float>(a0, a0, b0, all);
        Reg::Add<float>(a1, a1, b1, all);
        Reg::StoreAlign(accF + i, a0, all);
        Reg::StoreAlign(accF + i + 64U, a1, all);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_LOAD, Reg::MemType::VEC_STORE>();
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void GateEpilogueFromFp32VF(__ubuf__ float* accF, __ubuf__ float* postScaleUb, __ubuf__ half* gateH,
                                               __ubuf__ half* outH, uint32_t totalHeads)
{
    auto all = Reg::CreateMask<float>();
    Reg::RegTensor<float> ones, lower;
    Reg::Duplicate<float>(ones, 1.0f, all);
    Reg::Duplicate<float>(lower, -80.0f, all);
    for (uint32_t qi = 0U; qi < totalHeads; ++qi) {
        Reg::RegTensor<float> pScale;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(pScale, postScaleUb + qi * 8U);
        const uint32_t rowBase = qi * kHeadDim;
        for (uint32_t off = 0U; off < kHeadDim; off += 128U) {
            const uint32_t i0 = rowBase + off;
            const uint32_t i1 = i0 + 64U;
            Reg::RegTensor<float> ctx0, ctx1;
            Reg::LoadAlign(ctx0, accF + i0);
            Reg::LoadAlign(ctx1, accF + i1);
            ApplyGateStore128(ctx0, ctx1, pScale, ones, lower, gateH, outH, i0, i1, all);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Exact parity with QsaSigmoidGateQuantLocalLM: per-row symmetric A8 quant across 4096 halfs.
__simd_vf__ inline void QuantizeRow4096HalfToScaledHalfVF(__ubuf__ half* inH, __ubuf__ half* scaledH,
                                                          __ubuf__ float* scaleOut)
{
    auto hm = Reg::CreateMask<half>();
    auto fm = Reg::CreateMask<float>();
    auto first = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    Reg::RegTensor<half> peak, x, mag, high, low;
    Reg::Duplicate(peak, static_cast<half>(0.0f), hm);
    Reg::Duplicate(high, static_cast<half>(127.0f), hm);
    Reg::Duplicate(low, static_cast<half>(-127.0f), hm);
    for (uint32_t col = 0U; col < kTotalElems; col += kLanesF16) {
        Reg::LoadAlign(x, inH + col);
        Reg::Abs(mag, x, hm);
        Reg::Max(peak, peak, mag, hm);
    }
    Reg::RegTensor<float> even, odd, scale, divisor, inv;
    Reg::Cast<float, half, kEvenH2F>(even, peak, hm);
    Reg::Cast<float, half, kOddH2F>(odd, peak, hm);
    Reg::Max(even, even, odd, fm);
    Reg::ReduceMax(scale, even, fm);
    Reg::Muls(scale, scale, 1.0f / 127.0f, first);
    Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(scaleOut, scale, first);
    Reg::Duplicate(divisor, 1e-30f, first);
    Reg::Max(scale, scale, divisor, first);
    Reg::Duplicate(divisor, 1.0f, first);
    Reg::Div(inv, divisor, scale, first);
    Reg::RegTensor<half> recip;
    Reg::Cast<half, float, kF2H>(recip, inv, first);
    Reg::Duplicate<half, Reg::HighLowPart::LOWEST>(recip, recip, hm);
    for (uint32_t col = 0U; col < kTotalElems; col += kLanesF16) {
        Reg::LoadAlign(x, inH + col);
        Reg::Mul(x, x, recip, hm);
        Reg::Max(x, x, low, hm);
        Reg::Min(x, x, high, hm);
        Reg::StoreAlign(scaledH + col, x, hm);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

#ifdef QWEN4_QSA_VERIFY_FUSED
using VerifyI32 = Reg::RegTensor<int32_t>;
using VerifyU32 = Reg::RegTensor<uint32_t>;

__simd_callee__ inline void GatherGroupStarts(VerifyI32& starts, __ubuf__ uint32_t* src, VerifyI32& idx,
                                              Reg::MaskReg all)
{
    Reg::Gather<uint32_t, uint32_t, uint32_t>(reinterpret_cast<VerifyU32&>(starts), src,
                                              reinterpret_cast<VerifyU32&>(idx), all);
}

// Group starts increase by at least four. Matching the expected endpoint
// therefore proves every group in between belongs to this same DMA run.
template <int32_t Step>
__simd_callee__ inline void ExtendVerifyRun(__ubuf__ uint32_t* src, VerifyI32& first, VerifyI32& start,
                                            VerifyI32& limit, VerifyI32& end, Reg::MaskReg all)
{
    VerifyI32 next, id, delta, expected;
    Reg::MaskReg contiguous;
    Reg::Adds(next, end, Step, all);
    Reg::Min(next, next, limit, all);
    GatherGroupStarts(id, src, next, all);
    Reg::Sub(delta, next, start, all);
    Reg::ShiftLefts(delta, delta, int16_t(2), all);
    Reg::Add(expected, first, delta, all);
    Reg::Compare<int32_t, CMPMODE::EQ>(contiguous, id, expected, all);
    Reg::Select(end, next, end, contiguous);
}

// Build the high-byte DMA length for 64 group starts at once. A 64-token
// output tile holds 16 groups, so four endpoint probes suffice. Both heads
// reuse these lengths for K and V without patching IDs from the scalar pipe.
__simd_vf__ inline void MarkVerifyRunsVF(__ubuf__ uint32_t* groups, __ubuf__ uint32_t* tagged, uint32_t count)
{
    static_assert(kTile == 64U && kKeyTile == 128U && kLanesF32 == 64U);
    auto all = Reg::CreateMask<int32_t>();
    VerifyI32 lane, tileMask, stripeMask;
    Reg::Arange(lane, int32_t{0});
    Reg::Duplicate(tileMask, int32_t{15}, all);
    Reg::Duplicate(stripeMask, int32_t{127}, all);
    for (uint32_t i = 0U; i < count; i += 4U * kLanesF32) {
        auto* src = groups + (i >> 2U);
        VerifyI32 remaining, last, start, first, tileLast, stripeLast, limit;
        Reg::Duplicate(remaining, static_cast<int32_t>(count - i), all);
        Reg::Duplicate(last, static_cast<int32_t>((count - i - 1U) >> 2U), all);
        // Clamp inactive lanes before gathering, including the tail at slot 256.
        Reg::Min(start, lane, last, all);
        GatherGroupStarts(first, src, start, all);
        Reg::Or(tileLast, start, tileMask, all);
        Reg::And(stripeLast, first, stripeMask, all);
        Reg::ShiftRights(stripeLast, stripeLast, int16_t(2), all);
        Reg::Sub(stripeLast, start, stripeLast, all);
        Reg::Adds(stripeLast, stripeLast, int32_t{31}, all);
        Reg::Min(limit, last, tileLast, all);
        Reg::Min(limit, limit, stripeLast, all);
        VerifyI32 end = start;
        ExtendVerifyRun<8>(src, first, start, limit, end, all);
        ExtendVerifyRun<4>(src, first, start, limit, end, all);
        ExtendVerifyRun<2>(src, first, start, limit, end, all);
        ExtendVerifyRun<1>(src, first, start, limit, end, all);
        VerifyI32 offset, run, words;
        Reg::Adds(end, end, int32_t{1}, all);
        Reg::ShiftLefts(end, end, int16_t(2), all);
        Reg::Min(end, end, remaining, all);
        Reg::ShiftLefts(offset, start, int16_t(2), all);
        Reg::Sub(run, end, offset, all);
        Reg::ShiftLefts(run, run, int16_t(24), all);
        Reg::Or(words, first, run, all);
        Reg::StoreAlign(tagged + (i >> 2U), reinterpret_cast<VerifyU32&>(words), all);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Each verify row is evaluated independently. FinishGroups supplies sorted
// four-token group starts followed by up to three consecutive tail IDs.
// The first tail ID is the base for that last partial group as well.
__simd_vf__ inline void ExpandVerifyGroupsVF(__ubuf__ uint32_t* groups, __ubuf__ uint32_t* ids, uint32_t count)
{
    auto all = Reg::CreateMask<uint32_t>();
    Reg::RegTensor<int32_t> lanes;
    Reg::Arange(lanes, int32_t{0});
    auto& lane = reinterpret_cast<Reg::RegTensor<uint32_t>&>(lanes);
    Reg::RegTensor<uint32_t> group, mask, within, zero;
    Reg::ShiftRights(group, lane, static_cast<int16_t>(2), all);
    Reg::Duplicate(mask, 3U, all);
    Reg::And(within, lane, mask, all);
    Reg::Duplicate(zero, 0U, all);
    uint32_t left = count;
    for (uint32_t i = 0U; i < count; i += kLanesF32) {
        auto valid = Reg::UpdateMask<uint32_t>(left);
        Reg::RegTensor<uint32_t> offsets, base, token;
        // The final 64-lane tile can start at group 256. Map inactive
        // lanes to offset zero before gathering to stay within the row.
        Reg::Select<uint32_t>(offsets, group, zero, valid);
        Reg::Gather<uint32_t, uint32_t, uint32_t>(base, groups + (i >> 2U), offsets, all);
        Reg::Add(token, base, within, all);
        Reg::Select<uint32_t>(token, token, zero, valid);
        Reg::StoreAlign(ids + i, token, all);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__aicore__ inline uint32_t ExpandVerifyRow(LocalTensor<int32_t>& groups, LocalTensor<uint32_t>& ids,
                                           LocalTensor<uint8_t>& colMask, uint32_t row)
{
    // Single-row softmax uses BuildSingleFloatMaskVF, leaving colMask free.
    static_assert(((kSlots + 255U) / 256U) * kLanesF32 * sizeof(uint32_t) <= kMaxCols);
    auto* tagged = reinterpret_cast<__ubuf__ uint32_t*>(colMask.GetPhyAddr());
    auto* src = reinterpret_cast<__ubuf__ uint32_t*>(groups.GetPhyAddr()) + row * kVerifyStride;
    auto* dst = reinterpret_cast<__ubuf__ uint32_t*>(ids.GetPhyAddr());
    const uint32_t count = src[kVerifyStride - 1U];
    if (count > kSlots) {
        return 0U;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    VF_CALL<MarkVerifyRunsVF>(src, tagged, count);
    PipeBarrier<PIPE_V>();
    VF_CALL<ExpandVerifyGroupsVF>(tagged, dst, count);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    return count;
}
#else
__aicore__ inline bool BuildUnion(GlobalTensor<int32_t>& idxGm, LocalTensor<int32_t>& rawIdxUb,
                                  LocalTensor<uint32_t>& compIdsUb, LocalTensor<uint32_t>& unionIdsUb,
                                  LocalTensor<uint8_t>& colMaskUb, uint32_t bStart, uint32_t bCount, uint32_t capacity,
                                  uint32_t& outUnionLen, uint32_t (&rowValidCnt)[kMaxBatch])
{
    DataCopy(rawIdxUb[0], idxGm[static_cast<uint64_t>(bStart) * static_cast<uint64_t>(kSlots)], bCount * kSlots);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    auto* rawPtr = reinterpret_cast<__ubuf__ int32_t*>(rawIdxUb.GetPhyAddr());
    auto* compPtr = reinterpret_cast<__ubuf__ uint32_t*>(compIdsUb.GetPhyAddr());
    auto* unionPtr = reinterpret_cast<__ubuf__ uint32_t*>(unionIdsUb.GetPhyAddr());
    auto* maskPtr = reinterpret_cast<__ubuf__ uint8_t*>(colMaskUb.GetPhyAddr());

    // Fast path for single-row decode (draft_s3 / mtp_draft): SIMD compact directly into unionIdsUb,
    // zero merge (relies on QsaIndexTopkDecodeFusedLocalLM outputting unique sorted indices).
    if (bCount == 1U) {
        const uint32_t uLen = CompactRowIndices(rawPtr, unionPtr, capacity);
        rowValidCnt[0] = uLen;
        const uint32_t paddedLen = (uLen == 0U) ? kTile : (((uLen + kTile - 1U) / kTile) * kTile);
        for (uint32_t j = uLen; j < paddedLen; ++j) {
            unionPtr[j] = 0U;
        }
        outUnionLen = uLen;
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        return true;
    }

    for (uint32_t lb = 0U; lb < bCount; ++lb) {
        const uint32_t n = CompactRowIndices(rawPtr + lb * kSlots, compPtr + lb * kCompStride, capacity);
        compPtr[lb * kCompStride + n] = 0xFFFFFFFFU;
        rowValidCnt[lb] = n;
    }

    // Register-cached branchless sentinel 4-way merge (4x fewer UB reads than array-indexed loop).
    uint32_t p0 = 0U;
    uint32_t p1 = 0U;
    uint32_t p2 = 0U;
    uint32_t p3 = 0U;
    uint32_t v0 = compPtr[0U * kCompStride];
    uint32_t v1 = (bCount > 1U) ? compPtr[1U * kCompStride] : 0xFFFFFFFFU;
    uint32_t v2 = (bCount > 2U) ? compPtr[2U * kCompStride] : 0xFFFFFFFFU;
    uint32_t v3 = (bCount > 3U) ? compPtr[3U * kCompStride] : 0xFFFFFFFFU;
    uint32_t uLen = 0U;

    while (true) {
        const uint32_t m01 = (v0 < v1) ? v0 : v1;
        const uint32_t m23 = (v2 < v3) ? v2 : v3;
        const uint32_t best = (m01 < m23) ? m01 : m23;
        if (best == 0xFFFFFFFFU) {
            break;
        }
        uint8_t m = 0U;
        if (v0 == best) {
            m |= 1U;
            v0 = compPtr[0U * kCompStride + (++p0)];
        }
        if (v1 == best) {
            m |= 2U;
            v1 = compPtr[1U * kCompStride + (++p1)];
        }
        if (v2 == best) {
            m |= 4U;
            v2 = compPtr[2U * kCompStride + (++p2)];
        }
        if (v3 == best) {
            m |= 8U;
            v3 = compPtr[3U * kCompStride + (++p3)];
        }
        if (uLen > 0U && best == unionPtr[uLen - 1U]) {
            maskPtr[uLen - 1U] |= m;
            continue;
        }
        if (uLen >= kMaxCols) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            return false;
        }
        unionPtr[uLen] = best;
        maskPtr[uLen] = m;
        ++uLen;
    }

    const uint32_t paddedLen = (uLen == 0U) ? kTile : (((uLen + kTile - 1U) / kTile) * kTile);
    const uint32_t maskPadEnd = (paddedLen + 255U) & ~255U;
    for (uint32_t j = uLen; j < paddedLen; ++j) {
        unionPtr[j] = 0U;
    }
    for (uint32_t j = uLen; j < maskPadEnd; ++j) {
        maskPtr[j] = 0U;
    }
    outUnionLen = uLen;
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    return true;
}
#endif

// The selected IDs are strictly increasing for BOTH verify_s4 and draft_s3.
// Two endpoints separated by the exact number of steps certify a contiguous DMA span!
__aicore__ inline uint32_t CountRun(const __ubuf__ uint32_t* ids, uint32_t count, uint32_t first)
{
    const uint32_t tileRoom = kKeyTile - first % kKeyTile;
    if (count > tileRoom) {
        count = tileRoom;
    }
    if (ids[count - 1U] == first + count - 1U) {
        return count;
    }
    uint32_t run = 0U;
    while (run + 4U <= count && ids[run + 3U] == first + run + 3U) {
        run += 4U;
    }
    if (run == 0U) {
        run = 1U;
    }
    while (run < count && ids[run] == first + run) {
        ++run;
    }
    return run;
}

// K0 traverses each 64-row tile in strictly increasing position order.
// Record the run length in the top byte of its first ID so K1, V0, and V1 reuse it in O(1)!
static_assert(kMaxContext <= (1U << 24U) && kTile < 256U);
__aicore__ inline uint32_t ReadOrMarkRun(__ubuf__ uint32_t* ids, uint32_t count, uint32_t word)
{
    const uint32_t cached = word >> 24U;
    if (cached != 0U) {
        return cached;
    }
    const uint32_t run = CountRun(ids, count, word);
    ids[0] = word | (run << 24U);
    return run;
}

// Uniform [8 stripes, 64 rows, 32 B] K8 fetch (dstStride = kTile - chunk!) — ZERO scale DMAs, ZERO KvTileMeta!
__aicore__ inline void IssueTileK8(uint32_t uSlot, uint32_t tStart, uint32_t cnt, __ubuf__ uint32_t* unionPtr,
                                   GlobalTensor<int8_t>& kCodesGm, LocalTensor<int8_t>& rawKUb, uint32_t& outRows)
{
    outRows = cnt;
    auto rawSlot = rawKUb[uSlot * kTileElems];

    for (uint32_t i = 0U; i < cnt;) {
        const uint32_t word = unionPtr[tStart + i];
        const uint32_t first = word & 0x00FFFFFFU;
#ifdef QWEN4_QSA_VERIFY_FUSED
        const uint32_t run = word >> 24U;
#else
        const uint32_t run = ReadOrMarkRun(unionPtr + tStart + i, cnt - i, word);
#endif
        // Both run producers cap the length at the K stripe boundary.
        const uint32_t rowInTile = first % kKeyTile;
        const uint64_t srcOff = static_cast<uint64_t>(first - rowInTile) * kHeadDim +
                                static_cast<uint64_t>(rowInTile) * kKeySegment;
        const DataCopyParams cpK{
            static_cast<uint16_t>(kHeadDim / kKeySegment),
            static_cast<uint16_t>(run),
            static_cast<uint16_t>(kKeyTile - run),
            static_cast<uint16_t>(kTile - run),
        };
        DataCopy(rawSlot[i * kKeySegment], kCodesGm[srcOff], cpK);
        i += run;
    }
    SetFlag2<PIPE_MTE2, PIPE_V, EVENT_ID0, EVENT_ID1>(uSlot);
}

// Pure V8 code fetch — ZERO scale DMAs, ZERO scalar idx writes, ZERO S<->V sync!
__aicore__ inline void IssueTileV8(uint32_t uSlot, uint32_t tStart, uint32_t cnt, const __ubuf__ uint32_t* unionPtr,
                                   GlobalTensor<int8_t>& vCodesGm, LocalTensor<int8_t>& rawVUb, uint32_t& outRows)
{
    outRows = cnt;
    auto rawSlot = rawVUb[uSlot * kTileElems];

    for (uint32_t i = 0U; i < cnt;) {
        const uint32_t word = unionPtr[tStart + i];
        const uint32_t first = word & 0x00FFFFFFU;
        const uint32_t run = word >> 24U;
        DataCopy(rawSlot[i * kHeadDim], vCodesGm[static_cast<uint64_t>(first) * static_cast<uint64_t>(kHeadDim)],
                 run * kHeadDim);
        i += run;
    }
    SetFlag2<PIPE_MTE2, PIPE_V, EVENT_ID0, EVENT_ID1>(uSlot);
}

struct DecodeAttnBufs {
    GlobalTensor<half>& qGm;
    GlobalTensor<int8_t>& codesGm;
    GlobalTensor<float>& scalesGm;
    GlobalTensor<int8_t>& valGm;
    GlobalTensor<half>& gateGm;
    GlobalTensor<half>& yFp16Gm;
    LocalTensor<half>& qNzL1;
    LocalTensor<half>& scoresC1;
    LocalTensor<half>& scoresA1;
    LocalTensor<half>& probsNzL1;
    LocalTensor<half>& kvL1;
    LocalTensor<half>& gatedL1;
    LocalTensor<half>& qL0A;
    LocalTensor<half>& kL0B;
    LocalTensor<half>& c0;
    LocalTensor<uint32_t>& unionIdsUb;
    LocalTensor<uint8_t>& colMaskUb;
    LocalTensor<float>& postScaleUb;
    LocalTensor<int8_t>& rawBufUb;
    LocalTensor<half>& stageUb;
    LocalTensor<float>& headScaleUb;
};

__aicore__ inline void RunQkCubeTile(DecodeAttnBufs& b, uint32_t pTi, uint32_t numBTiles, const LoadData2DParams& loadK,
                                     const MmadParams& qkMul, bool (&l1Used)[4], bool (&bUsed)[2], bool (&cUsed)[4])
{
    const uint32_t pU = pTi & 1U;
    const uint32_t pL1s = pTi & kKvL1Mask;
    const uint32_t pStart = pTi * kTile;
    WaitFlag4<PIPE_MTE3, PIPE_MTE1, EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3>(pL1s);
    if (bUsed[pU]) {
        WaitFlag2<PIPE_M, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(pU);
        bUsed[pU] = false;
    }
    LoadData(b.kL0B[pU * kTileElems], b.kvL1[pL1s * kTileElems], loadK);
    SetFlag4<PIPE_MTE1, PIPE_MTE3, EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3>(pL1s);
    l1Used[pL1s] = true;
    SetFlag2<PIPE_MTE1, PIPE_M, EVENT_ID0, EVENT_ID1>(pU);

    for (uint32_t bt = 0U; bt < numBTiles; ++bt) {
        const uint32_t cIdx = pU * 2U + bt;
        if (cUsed[cIdx]) {
            WaitFlag4<PIPE_FIX, PIPE_M, EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3>(cIdx);
            cUsed[cIdx] = false;
        }
        if (bt == 0U) {
            WaitFlag2<PIPE_MTE1, PIPE_M, EVENT_ID0, EVENT_ID1>(pU);
        }
        auto cSlot = b.c0[cIdx * kPvL0CStrideHalf];
        Mmad(cSlot, b.qL0A[bt * kPairElems], b.kL0B[pU * kTileElems], qkMul);
        if (bt + 1U == numBTiles) {
            SetFlag2<PIPE_M, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(pU);
            bUsed[pU] = true;
        }
        SetFlag4<PIPE_M, PIPE_FIX, EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3>(cIdx);
        WaitFlag4<PIPE_M, PIPE_FIX, EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3>(cIdx);
        DirectCcToL1(b.scoresC1[bt * (kPhysM * kMaxCols) + pStart], cSlot, kPhysM, kTile, kPhysM, kMaxCols);
        SetFlag4<PIPE_FIX, PIPE_M, EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3>(cIdx);
        cUsed[cIdx] = true;
    }
}

__aicore__ inline void RunPvCubeTile(DecodeAttnBufs& b, uint32_t pTi, uint32_t numTiles, uint32_t numBTiles,
                                     const LoadData2DParams& loadP, const LoadData2dTransposeParams& loadV,
                                     bool (&vL1Used)[4], bool (&vBUsed)[2], bool (&midCUsed)[2])
{
    const uint32_t pU = pTi & 1U;
    const uint32_t pL1s = pTi & kKvL1Mask;
    auto dstL1 = b.kvL1[pL1s * kTileElems];
    WaitFlag4<PIPE_MTE3, PIPE_MTE1, EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3>(pL1s);
    if (vBUsed[pU]) {
        WaitFlag2<PIPE_M, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(pU);
        vBUsed[pU] = false;
    }
    for (uint32_t bt = 0U; bt < numBTiles; ++bt) {
        const uint32_t aSlot = pU * 2U + bt;
        LoadData(b.qL0A[aSlot * 1024U], b.probsNzL1[bt * (kPhysM * kMaxCols) + (pTi * 4U) * 256U], loadP);
    }
    for (uint32_t bk = 0U; bk < 4U; ++bk) {
        LoadDataWithTranspose(b.kL0B[pU * kTileElems + bk * 4096U], dstL1[bk * 256U], loadV);
    }
    SetFlag4<PIPE_MTE1, PIPE_MTE3, EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3>(pL1s);
    vL1Used[pL1s] = true;
    SetFlag2<PIPE_MTE1, PIPE_M, EVENT_ID0, EVENT_ID1>(pU);
    WaitFlag2<PIPE_MTE1, PIPE_M, EVENT_ID0, EVENT_ID1>(pU);

    // Isolate attention sink (pTi==0, c0[0..1]) and recency tail (pTi==numTiles-1, c0[2..3]) in dedicated
    // L0C slots; split middle sparse tiles (1..numTiles-2) into <=8-tile chunks across ping-pong L0C
    // c0[4..5]/c0[6..7] and asynchronously flush completed chunks to dead scoresC1 (<=80 KiB / 160 KiB).
    const bool isSink = (pTi == 0U);
    const bool isTail = (!isSink) && (pTi + 1U == numTiles);
    const bool isMid = (!isSink) && (!isTail);
    const uint32_t midIdx = isMid ? (pTi - 1U) : 0U;
    const uint32_t mc = midIdx / kMidChunkTiles;
    const uint32_t inChunk = midIdx & (kMidChunkTiles - 1U);
    const uint32_t midPing = mc & 1U;
    const bool isFirstInChunk = isMid && (inChunk == 0U);
    const bool isLastInChunk = isMid && ((inChunk + 1U == kMidChunkTiles) || (pTi + 2U == numTiles));

    if (isFirstInChunk && midCUsed[midPing]) {
        WaitFlag2<PIPE_FIX, PIPE_M, EVENT_ID4, EVENT_ID5>(midPing);
        midCUsed[midPing] = false;
    }

    const uint32_t cBase = isSink ? 0U : (isTail ? 2U : ((2U + midPing) * 2U));
    MmadParams pvMul{};
    pvMul.m = kPhysM;
    pvMul.n = kHeadDim;
    pvMul.k = kTile;
    pvMul.cmatrixInitVal = isSink || isTail || isFirstInChunk;

    for (uint32_t bt = 0U; bt < numBTiles; ++bt) {
        const uint32_t aSlot = pU * 2U + bt;
        auto cSlot = b.c0[(cBase + bt) * kPvL0CStrideHalf];
        Mmad(cSlot, b.qL0A[aSlot * 1024U], b.kL0B[pU * kTileElems], pvMul);
    }
    // Kirin X90 AIC_ERROR 0x40000 guard: back-to-back M=16 MMAD.f162f16 accumulating into same L0C slot.
    if (numBTiles == 1U && isMid && !isLastInChunk) {
        PipeBarrier<PIPE_M>();
    }
    SetFlag2<PIPE_M, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(pU);
    vBUsed[pU] = true;

    if (isLastInChunk) {
        SetFlag2<PIPE_M, PIPE_FIX, EVENT_ID4, EVENT_ID5>(midPing);
        WaitFlag2<PIPE_M, PIPE_FIX, EVENT_ID4, EVENT_ID5>(midPing);
        for (uint32_t bt = 0U; bt < numBTiles; ++bt) {
            DirectCcToL1(b.scoresC1[mc * (kMaxBTiles * kPairElems) + bt * kPairElems],
                         b.c0[(cBase + bt) * kPvL0CStrideHalf], kPhysM, kHeadDim, kPhysM, kHeadDim);
        }
        SetFlag2<PIPE_FIX, PIPE_M, EVENT_ID4, EVENT_ID5>(midPing);
        midCUsed[midPing] = true;
    }
}

__aicore__ inline void RunUnionGroup(DecodeAttnBufs& b, uint32_t bStart, uint32_t bCount, uint32_t capacity,
                                     uint32_t unionLen, const uint32_t (&rowValidCnt)[kMaxBatch], bool emitA8)
{
    const uint32_t numBTiles = (bCount + 1U) >> 1U;
    const uint32_t paddedLen = (unionLen == 0U) ? kTile : (((unionLen + kTile - 1U) / kTile) * kTile);
    const uint32_t numTiles = paddedLen / kTile;

    // Handle degenerate all-empty union cleanly.
    if (unionLen == 0U) {
        VF_CALL<ZeroHalfVF>(reinterpret_cast<__ubuf__ half*>(b.stageUb.GetPhyAddr()), bCount * kGroupElems);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        constexpr uint16_t kGroupBlocks = static_cast<uint16_t>((kGroupElems * sizeof(half)) / 32U);
        for (uint32_t h = 0U; h < kGroups; ++h) {
            if (emitA8) {
                for (uint32_t lb = 0U; lb < bCount; ++lb) {
                    DataCopy(b.gatedL1[(bStart + lb) * kTotalElems + h * kGroupElems], b.stageUb[lb * kGroupElems],
                             kGroupElems);
                }
            } else {
                DataCopy(b.yFp16Gm[static_cast<uint64_t>(bStart) * kTotalElems + h * kGroupElems], b.stageUb[0],
                         DataCopyParams{static_cast<uint16_t>(bCount), kGroupBlocks, 0U, kGroupBlocks});
            }
        }
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        return;
    }

    // Configure LOOP3_PARA once for DirectCcToL1 / DirectCcToUb (ndNum=1, srcNdStride=0, dstNdStride=0).
    set_loop3_para(1ULL);

    DataCopyEnhancedParams vecLayout{};
    vecLayout.blockMode = BlockMode::BLOCK_MODE_VECTOR;

    // Preload Q for [bStart .. bStart + bCount) into qNzL1 (both KV heads).
    Nd2NzParams qNd2Nz{1U,
                       static_cast<uint16_t>(kHeads),
                       static_cast<uint16_t>(kHeadDim),
                       0U,
                       static_cast<uint16_t>(kHeadDim),
                       static_cast<uint16_t>(kPhysM),
                       1U,
                       0U};
    for (uint32_t h = 0U; h < kGroups; ++h) {
        for (uint32_t bt = 0U; bt < numBTiles; ++bt) {
            const uint32_t tileOff = (h * kMaxBTiles + bt) * kPairElems;
            const uint32_t r0 = bStart + bt * 2U;
            const uint32_t r1 = r0 + 1U;
            DataCopy(b.qNzL1[tileOff], b.qGm[static_cast<uint64_t>(r0) * kTotalElems + h * kGroupElems], qNd2Nz);
            if (bt * 2U + 1U < bCount) {
                DataCopy(b.qNzL1[tileOff + kHeads * 16U],
                         b.qGm[static_cast<uint64_t>(r1) * kTotalElems + h * kGroupElems], qNd2Nz);
            }
        }
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);

    // Zero unused bottom 8 rows of qNzL1 and probsNzL1 if bCount is odd.
    const uint16_t probBlocks = static_cast<uint16_t>(paddedLen / 16U);
    if ((bCount & 1U) != 0U) {
        const uint32_t lastBt = numBTiles - 1U;
        VF_CALL<ZeroHalfVF>(reinterpret_cast<__ubuf__ half*>(b.stageUb.GetPhyAddr()), kMaxCols);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
        for (uint32_t h = 0U; h < kGroups; ++h) {
            const uint32_t tileOff = (h * kMaxBTiles + lastBt) * kPairElems;
            DataCopy(b.qNzL1[tileOff + kHeads * 16U], b.stageUb[0],
                     DataCopyParams{static_cast<uint16_t>(kHeadDim / 16U), static_cast<uint16_t>(kHeads), 0U,
                                    static_cast<uint16_t>(kHeads)},
                     vecLayout);
        }
        const uint32_t probBase = lastBt * (kPhysM * kMaxCols);
        for (uint32_t qi = kHeads; qi < kPhysM; ++qi) {
            DataCopy(b.probsNzL1[probBase + qi * 16U], b.stageUb[0], DataCopyParams{probBlocks, 1U, 0U, 15U},
                     vecLayout);
        }
        set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
    }

    // FRACTAL_NZ pack for [64, 256] FP16 K/V tiles (100% overlapped with zero-vgather Vec & MTE2!).
    Nd2NzParams ndKv{};
    ndKv.ndNum = 1U;
    ndKv.nValue = static_cast<uint16_t>(kTile);
    ndKv.dValue = static_cast<uint16_t>(kHeadDim);
    ndKv.srcDValue = static_cast<uint16_t>(kHeadDim);
    ndKv.dstNzC0Stride = static_cast<uint16_t>(kTile);
    ndKv.dstNzNStride = 1U;

    LoadData2DParams loadQ{};
    loadQ.repeatTimes = kHeadDim / 16U;
    loadQ.srcStride = 1U;
    LoadData2DParams loadK{};
    loadK.repeatTimes = (kHeadDim / 16U) * (kTile / 16U);
    loadK.srcStride = 1U;
    LoadData2DParams loadP{};
    loadP.repeatTimes = kTile / 16U;
    loadP.srcStride = 1U;
    LoadData2dTransposeParams loadV{};
    loadV.repeatTimes = kHeadDim / 16U;
    loadV.srcStride = kTile / 16U;

    MmadParams qkMul{};
    qkMul.m = kPhysM;
    qkMul.n = kTile;
    qkMul.k = kHeadDim;
    qkMul.cmatrixInitVal = true;

    auto* unionPtr = reinterpret_cast<__ubuf__ uint32_t*>(b.unionIdsUb.GetPhyAddr());
    auto* maskBytePtr = reinterpret_cast<__ubuf__ uint8_t*>(b.colMaskUb.GetPhyAddr());
    const uint16_t rowBlocks = static_cast<uint16_t>((paddedLen * sizeof(half)) / 32U);
    const uint16_t rowGap = static_cast<uint16_t>(((kMaxCols - paddedLen) * sizeof(half)) / 32U);
    constexpr uint16_t kGroupBlocks = static_cast<uint16_t>((kGroupElems * sizeof(half)) / 32U);

    // Compute active 32 KiB scale windows ONCE for the entire union (O(1) fast path at <=16K!).
    const uint32_t lastId = unionPtr[unionLen - 1U] & 0x00FFFFFFU;
#ifdef QWEN4_QSA_VERIFY_FUSED
    // Round the final requested scale up to a 32-byte DMA boundary. Keep
    // capacity unchanged for head strides, including dynamic KV backing.
    const uint32_t alignedEnd = (lastId + 8U) & ~7U;
    const uint32_t scaleEnd = (alignedEnd < capacity) ? alignedEnd : capacity;
#else
    // The standalone operator also accepts externally supplied indices.
    const uint32_t scaleEnd = capacity;
#endif
    uint32_t scaleWinMask = 0U;
    {
        const uint32_t minW = (unionPtr[0] & 0x00FFFFFFU) >> 13U;
        const uint32_t maxW = lastId >> 13U;
        scaleWinMask = (1U << minW) | (1U << maxW);
        if (maxW > minW + 1U) {
            const auto* u64 = reinterpret_cast<const __ubuf__ uint64_t*>(unionPtr);
            uint32_t i = 0U;
            for (uint32_t p = 0U; i + 2U <= unionLen; ++p, i += 2U) {
                const uint64_t pair = u64[p];
                scaleWinMask |= (1U << ((static_cast<uint32_t>(pair) & 0x00FFFFFFU) >> 13U));
                scaleWinMask |= (1U << ((static_cast<uint32_t>(pair >> 32U) & 0x00FFFFFFU) >> 13U));
            }
            if (i < unionLen) {
                scaleWinMask |= (1U << ((unionPtr[i] & 0x00FFFFFFU) >> 13U));
            }
        }
    }

    for (uint32_t h = 0U; h < kGroups; ++h) {
        if (h == 0U) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        }
        for (uint32_t bt = 0U; bt < numBTiles; ++bt) {
            LoadData(b.qL0A[bt * kPairElems], b.qNzL1[(h * kMaxBTiles + bt) * kPairElems], loadQ);
        }
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);

        GlobalTensor<int8_t> kHeadGm, vHeadGm;
        GlobalTensor<float> kScaleHeadGm, vScaleHeadGm;
        kHeadGm.SetGlobalBuffer(
            const_cast<__gm__ int8_t*>(b.codesGm.GetPhyAddr()) +
                static_cast<uint64_t>(h) * static_cast<uint64_t>(capacity) * static_cast<uint64_t>(kHeadDim),
            static_cast<uint64_t>(capacity) * static_cast<uint64_t>(kHeadDim));
        vHeadGm.SetGlobalBuffer(const_cast<__gm__ int8_t*>(b.valGm.GetPhyAddr()) + static_cast<uint64_t>(h) *
                                                                                       static_cast<uint64_t>(capacity) *
                                                                                       static_cast<uint64_t>(kHeadDim),
                                static_cast<uint64_t>(capacity) * static_cast<uint64_t>(kHeadDim));
        kScaleHeadGm.SetGlobalBuffer(const_cast<__gm__ float*>(b.scalesGm.GetPhyAddr()) +
                                         static_cast<uint64_t>(h) * static_cast<uint64_t>(capacity),
                                     static_cast<uint64_t>(capacity));
        vScaleHeadGm.SetGlobalBuffer(const_cast<__gm__ float*>(b.scalesGm.GetPhyAddr()) +
                                         static_cast<uint64_t>(kGroups + h) * static_cast<uint64_t>(capacity),
                                     static_cast<uint64_t>(capacity));

        // Preload ALL unionLen FP32 kScales ONCE in coalesced 32 KiB windows into UB-resident headScaleUb!
        PreloadHeadScalesF32(kScaleHeadGm, scaleEnd, unionLen, scaleWinMask, b.unionIdsUb, b.rawBufUb, b.headScaleUb);

        // ==================== PASS 1: Q @ K^T (1-VF direct-NZ K8 + 1-burst 32 KiB MTE3, 0 BAR.F) ====================
        uint32_t kRows[2] = {0U, 0U};
        bool rawUsed[2] = {false, false};
        bool stageUsed[2] = {false, false};
        bool l1Used[4] = {false, false, false, false};
        bool bUsed[2] = {false, false};
        bool cUsed[4] = {false, false, false, false};

        {
            const uint32_t cnt0 = (unionLen < kTile) ? unionLen : kTile;
            IssueTileK8(0U, 0U, cnt0, unionPtr, kHeadGm, b.rawBufUb, kRows[0]);
        }

        for (uint32_t ti = 0U; ti < numTiles; ++ti) {
            const uint32_t u = ti & 1U;
            const uint32_t nu = u ^ 1U;
            const uint32_t l1s = ti & kKvL1Mask;

            if (ti + 1U < numTiles) {
                if (rawUsed[nu]) {
                    WaitFlag2<PIPE_V, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(nu);
                    rawUsed[nu] = false;
                }
                const uint32_t nStart = (ti + 1U) * kTile;
                const uint32_t nCnt = (unionLen - nStart < kTile) ? (unionLen - nStart) : kTile;
                IssueTileK8(nu, nStart, nCnt, unionPtr, kHeadGm, b.rawBufUb, kRows[nu]);
            }

            WaitFlag2<PIPE_MTE2, PIPE_V, EVENT_ID0, EVENT_ID1>(u);
            if (stageUsed[u]) {
                WaitFlag2<PIPE_MTE3, PIPE_V, EVENT_ID0, EVENT_ID1>(u);
                stageUsed[u] = false;
            }
            DequantK8TileToNd(b.rawBufUb[u * kTileElems], b.headScaleUb[ti * kTile], b.stageUb[u * kTileElems],
                              kRows[u]);
            SetFlag2<PIPE_V, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(u);
            rawUsed[u] = true;
            SetFlag2<PIPE_V, PIPE_MTE3, EVENT_ID0, EVENT_ID1>(u);
            WaitFlag2<PIPE_V, PIPE_MTE3, EVENT_ID0, EVENT_ID1>(u);

            if (l1Used[l1s]) {
                WaitFlag4<PIPE_MTE1, PIPE_MTE3, EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3>(l1s);
                l1Used[l1s] = false;
            }
            DataCopy(b.kvL1[l1s * kTileElems], b.stageUb[u * kTileElems], ndKv);
            SetFlag2<PIPE_MTE3, PIPE_V, EVENT_ID0, EVENT_ID1>(u);
            stageUsed[u] = true;
            SetFlag4<PIPE_MTE3, PIPE_MTE1, EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3>(l1s);

            if (ti >= 1U) {
                RunQkCubeTile(b, ti - 1U, numBTiles, loadK, qkMul, l1Used, bUsed, cUsed);
            }
        }
        RunQkCubeTile(b, numTiles - 1U, numBTiles, loadK, qkMul, l1Used, bUsed, cUsed);

        // Drain Pass 1 cleanly
        if (rawUsed[0]) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        }
        if (rawUsed[1]) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        }
        if (stageUsed[0]) {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }
        if (stageUsed[1]) {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }
        if (l1Used[0]) {
            wait_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID0);
        }
        if (l1Used[1]) {
            wait_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID1);
        }
        if (l1Used[2]) {
            wait_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID2);
        }
        if (l1Used[3]) {
            wait_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID3);
        }
        if (bUsed[0]) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        }
        if (bUsed[1]) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        }
        if (cUsed[0]) {
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        }
        if (cUsed[1]) {
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        }
        if (cUsed[2]) {
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
        }
        if (cUsed[3]) {
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
        }
        set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID5);
        wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID5);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

        // =================== PASS 2: 2-Pass Exact Masked Softmax (SIMD mask + overlapped chunks) ===================
        auto probsChunk0 = b.stageUb[0];
        auto probsChunk1 = b.stageUb[kSoftSlotHalfs];
        auto* rowFPtr = reinterpret_cast<__ubuf__ float*>(b.rawBufUb.GetPhyAddr());
        auto* maskFPtr = rowFPtr + kMaxCols;
        bool pSlotBusy[2] = {false, false};

        for (uint32_t lb = 0U; lb < bCount; ++lb) {
            const uint32_t bt = lb >> 1U;
            const uint32_t subB = lb & 1U;
            const uint32_t probBase = bt * (kPhysM * kMaxCols);

            if (rowValidCnt[lb] == 0U) {
                if (pSlotBusy[0]) {
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                    wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
                    pSlotBusy[0] = false;
                }
                VF_CALL<ZeroHalfVF>(reinterpret_cast<__ubuf__ half*>(probsChunk0.GetPhyAddr()), kMaxCols);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                for (uint32_t qi = 0U; qi < kHeads; ++qi) {
                    DataCopy(b.probsNzL1[probBase + (subB * kHeads + qi) * 16U], probsChunk0,
                             DataCopyParams{probBlocks, 1U, 0U, 15U}, vecLayout);
                    b.postScaleUb.SetValue((lb * kHeads + qi) * 8U, 0.0f);
                }
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
                pSlotBusy[0] = true;
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                continue;
            }

            // Build exact float mask in SIMD (zero scalar PIPE_S loop!).
            if (bCount == 1U) {
                VF_CALL<BuildSingleFloatMaskVF>(maskFPtr, unionLen, paddedLen);
            } else {
                VF_CALL<BuildBitFloatMaskVF>(maskBytePtr, maskFPtr, static_cast<uint8_t>(1U << lb), paddedLen);
            }

            // Overlap MTE1 loads of probsChunk0/1 with Softmax4HeadsExactMaskedVF and MTE3 writes.
            const uint32_t row0 = subB * kHeads;
            const uint32_t row1 = row0 + kSoftChunk;
            if (pSlotBusy[0]) {
                wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                pSlotBusy[0] = false;
            }
            DataCopy(probsChunk0, b.scoresA1[(bt * kPhysM + row0) * kMaxCols],
                     DataCopyParams{static_cast<uint16_t>(kSoftChunk), rowBlocks, rowGap, rowGap});
            set_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);

            if (pSlotBusy[1]) {
                wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID1);
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
                pSlotBusy[1] = false;
            }
            DataCopy(probsChunk1, b.scoresA1[(bt * kPhysM + row1) * kMaxCols],
                     DataCopyParams{static_cast<uint16_t>(kSoftChunk), rowBlocks, rowGap, rowGap});
            set_flag(PIPE_MTE1, PIPE_V, EVENT_ID1);

            wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);
            VF_CALL<Softmax4HeadsExactMaskedVF>(
                reinterpret_cast<__ubuf__ half*>(probsChunk0.GetPhyAddr()), rowFPtr, maskFPtr,
                reinterpret_cast<__ubuf__ float*>(b.postScaleUb[(lb * kHeads) * 8U].GetPhyAddr()), paddedLen,
                kAttnScale);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            for (uint32_t qi = 0U; qi < kSoftChunk; ++qi) {
                DataCopy(b.probsNzL1[probBase + (row0 + qi) * 16U], probsChunk0[qi * kMaxCols],
                         DataCopyParams{probBlocks, 1U, 0U, 15U}, vecLayout);
            }
            set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            pSlotBusy[0] = true;

            wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID1);
            VF_CALL<Softmax4HeadsExactMaskedVF>(
                reinterpret_cast<__ubuf__ half*>(probsChunk1.GetPhyAddr()), rowFPtr, maskFPtr,
                reinterpret_cast<__ubuf__ float*>(b.postScaleUb[(lb * kHeads + kSoftChunk) * 8U].GetPhyAddr()),
                paddedLen, kAttnScale);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            for (uint32_t qi = 0U; qi < kSoftChunk; ++qi) {
                DataCopy(b.probsNzL1[probBase + (row1 + qi) * 16U], probsChunk1[qi * kMaxCols],
                         DataCopyParams{probBlocks, 1U, 0U, 15U}, vecLayout);
            }
            set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID1);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
            pSlotBusy[1] = true;
        }
        if (pSlotBusy[0]) {
            wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }
        if (pSlotBusy[1]) {
            wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID1);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);

        // Preload ALL unionLen FP32 vScales ONCE in coalesced 32 KiB windows into UB-resident headScaleUb!
        PreloadHeadScalesF32(vScaleHeadGm, scaleEnd, unionLen, scaleWinMask, b.unionIdsUb, b.rawBufUb, b.headScaleUb);

        // =============== PASS 3: P @ V (1-VF direct-NZ V8 + 1-burst 32 KiB MTE3, 0 BAR.F) ===============
        uint32_t vRows[2] = {0U, 0U};
        bool vRawUsed[2] = {false, false};
        bool vStageUsed[2] = {false, false};
        bool vL1Used[4] = {false, false, false, false};
        bool vBUsed[2] = {false, false};
        bool midCUsed[2] = {false, false};

        {
            const uint32_t cnt0 = (unionLen < kTile) ? unionLen : kTile;
            IssueTileV8(0U, 0U, cnt0, unionPtr, vHeadGm, b.rawBufUb, vRows[0]);
        }

        for (uint32_t ti = 0U; ti < numTiles; ++ti) {
            const uint32_t u = ti & 1U;
            const uint32_t nu = u ^ 1U;
            const uint32_t l1s = ti & kKvL1Mask;

            if (ti + 1U < numTiles) {
                if (vRawUsed[nu]) {
                    WaitFlag2<PIPE_V, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(nu);
                    vRawUsed[nu] = false;
                }
                const uint32_t nStart = (ti + 1U) * kTile;
                const uint32_t nCnt = (unionLen - nStart < kTile) ? (unionLen - nStart) : kTile;
                IssueTileV8(nu, nStart, nCnt, unionPtr, vHeadGm, b.rawBufUb, vRows[nu]);
            }

            WaitFlag2<PIPE_MTE2, PIPE_V, EVENT_ID0, EVENT_ID1>(u);
            if (vStageUsed[u]) {
                WaitFlag2<PIPE_MTE3, PIPE_V, EVENT_ID0, EVENT_ID1>(u);
                vStageUsed[u] = false;
            }
            DequantV8TileToNd(b.rawBufUb[u * kTileElems], b.headScaleUb[ti * kTile], b.stageUb[u * kTileElems],
                              vRows[u]);
            SetFlag2<PIPE_V, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(u);
            vRawUsed[u] = true;
            SetFlag2<PIPE_V, PIPE_MTE3, EVENT_ID0, EVENT_ID1>(u);
            WaitFlag2<PIPE_V, PIPE_MTE3, EVENT_ID0, EVENT_ID1>(u);

            if (vL1Used[l1s]) {
                WaitFlag4<PIPE_MTE1, PIPE_MTE3, EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3>(l1s);
                vL1Used[l1s] = false;
            }
            DataCopy(b.kvL1[l1s * kTileElems], b.stageUb[u * kTileElems], ndKv);
            SetFlag2<PIPE_MTE3, PIPE_V, EVENT_ID0, EVENT_ID1>(u);
            vStageUsed[u] = true;
            SetFlag4<PIPE_MTE3, PIPE_MTE1, EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3>(l1s);

            if (ti >= 1U) {
                RunPvCubeTile(b, ti - 1U, numTiles, numBTiles, loadP, loadV, vL1Used, vBUsed, midCUsed);
            }
        }
        RunPvCubeTile(b, numTiles - 1U, numTiles, numBTiles, loadP, loadV, vL1Used, vBUsed, midCUsed);

        // Drain Pass 3 cleanly
        if (vRawUsed[0]) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        }
        if (vRawUsed[1]) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        }
        if (vStageUsed[0]) {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }
        if (vStageUsed[1]) {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }
        if (vL1Used[0]) {
            wait_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID0);
        }
        if (vL1Used[1]) {
            wait_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID1);
        }
        if (vL1Used[2]) {
            wait_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID2);
        }
        if (vL1Used[3]) {
            wait_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID3);
        }
        if (vBUsed[0]) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        }
        if (vBUsed[1]) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        }
        if (midCUsed[0]) {
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
        }
        if (midCUsed[1]) {
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
        }
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

        // ================ PASS 4: Direct L0C->UB + Multi-Chunk FP32 Sum + Sigmoid Gate ================
        auto gateUb = b.rawBufUb.ReinterpretCast<half>();
        auto midUb0 = b.rawBufUb[kTileElems].ReinterpretCast<half>();
        DataCopy(gateUb[0], b.gateGm[static_cast<uint64_t>(bStart) * kTotalElems + h * kGroupElems],
                 DataCopyParams{static_cast<uint16_t>(bCount), kGroupBlocks, kGroupBlocks, 0U});
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);

        const uint32_t midTiles = (numTiles >= 3U) ? (numTiles - 2U) : 0U;
        const uint32_t numMidChunks = (midTiles + kMidChunkTiles - 1U) / kMidChunkTiles;
        const uint32_t chunkElems = bCount * kGroupElems;
        if (numMidChunks >= 1U) {
            set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID5);
            wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID5);
            DataCopy(midUb0, b.scoresA1[0], chunkElems);
            set_flag(PIPE_MTE1, PIPE_V, EVENT_ID2);
        }

        const uint32_t nDirectParts = (numTiles >= 2U) ? 2U : 1U;
        for (uint32_t part = 0U; part < nDirectParts; ++part) {
            for (uint32_t bt = 0U; bt < numBTiles; ++bt) {
                DirectCcToUb(b.stageUb[(2U + part) * 8192U + bt * kPairElems],
                             b.c0[(part * 2U + bt) * kPvL0CStrideHalf], kPhysM, kHeadDim, kPhysM, kHeadDim);
            }
        }
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);

        wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
        auto* part0Ptr = reinterpret_cast<__ubuf__ half*>(b.stageUb[16384U].GetPhyAddr());
        auto* part1Ptr = reinterpret_cast<__ubuf__ half*>(b.stageUb[24576U].GetPhyAddr());
        auto* pScalePtr = reinterpret_cast<__ubuf__ float*>(b.postScaleUb.GetPhyAddr());
        auto* gatePtr = reinterpret_cast<__ubuf__ half*>(gateUb.GetPhyAddr());
        uint32_t outOff = 0U;
        if (numMidChunks == 0U) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
            auto* outPtr = reinterpret_cast<__ubuf__ half*>(b.stageUb[0].GetPhyAddr());
            if (nDirectParts == 1U) {
                VF_CALL<GateEpiloguePartsVF<1U>>(part0Ptr, part1Ptr, pScalePtr, gatePtr, outPtr, bCount * kHeads);
            } else {
                VF_CALL<GateEpiloguePartsVF<2U>>(part0Ptr, part1Ptr, pScalePtr, gatePtr, outPtr, bCount * kHeads);
            }
            outOff = 0U;
        } else {
            auto* accFPtr = reinterpret_cast<__ubuf__ float*>(b.stageUb[0].GetPhyAddr());
            VF_CALL<InitAccFp32From2HalfVF>(accFPtr, part0Ptr, part1Ptr, bCount * kHeads);
            set_flag(PIPE_V, PIPE_MTE1, EVENT_ID3);

            auto midUb1 = b.stageUb[16384U];
            bool midVFree[2] = {false, true};
            for (uint32_t mc = 0U; mc < numMidChunks; ++mc) {
                const uint32_t ms = mc & 1U;
                const uint32_t nms = ms ^ 1U;
                if (mc + 1U < numMidChunks) {
                    if (midVFree[nms]) {
                        WaitFlag2<PIPE_V, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(nms);
                        midVFree[nms] = false;
                    }
                    DataCopy((nms == 0U) ? midUb0 : midUb1, b.scoresA1[(mc + 1U) * (kMaxBTiles * kPairElems)],
                             chunkElems);
                    SetFlag2<PIPE_MTE1, PIPE_V, EVENT_ID2, EVENT_ID3>(nms);
                }
                WaitFlag2<PIPE_MTE1, PIPE_V, EVENT_ID2, EVENT_ID3>(ms);
                auto* curMidPtr = reinterpret_cast<__ubuf__ half*>(((ms == 0U) ? midUb0 : midUb1).GetPhyAddr());
                VF_CALL<AccHalfToFp32VF>(accFPtr, curMidPtr, bCount * kHeads);
                if (mc + 2U < numMidChunks) {
                    SetFlag2<PIPE_V, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(ms);
                    midVFree[ms] = true;
                }
            }
            if (midVFree[0]) {
                wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID2);
            }
            if (midVFree[1]) {
                wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID3);
            }
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
            VF_CALL<GateEpilogueFromFp32VF>(accFPtr, pScalePtr, gatePtr,
                                            reinterpret_cast<__ubuf__ half*>(b.stageUb[24576U].GetPhyAddr()),
                                            bCount * kHeads);
            outOff = 24576U;
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);

        if (emitA8) {
            for (uint32_t lb = 0U; lb < bCount; ++lb) {
                DataCopy(b.gatedL1[(bStart + lb) * kTotalElems + h * kGroupElems], b.stageUb[outOff + lb * kGroupElems],
                         kGroupElems);
            }
        } else {
            DataCopy(b.yFp16Gm[static_cast<uint64_t>(bStart) * kTotalElems + h * kGroupElems], b.stageUb[outOff],
                     DataCopyParams{static_cast<uint16_t>(bCount), kGroupBlocks, 0U, kGroupBlocks});
        }
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID5);
    }
}
} // namespace

#ifdef QWEN4_QSA_VERIFY_FUSED
__aicore__ inline void RunAttention(GM_ADDR queryAddr, GM_ADDR codesAddr, GM_ADDR scalesAddr, GM_ADDR valAddr,
                                    GM_ADDR gateAddr, GM_ADDR yAddr, GM_ADDR scaleAddr, uint32_t kvCapacity,
                                    uint32_t liveRows = kMaxBatch)
{
    const QsaSparseAttnDecodeTiling plan{liveRows, kvCapacity, 1U, 0U};
#else
extern "C" __global__ __aicore__ void qsa_sparse_attn_decode_local_lm(
    GM_ADDR queryAddr, GM_ADDR codesAddr, GM_ADDR scalesAddr, GM_ADDR valAddr, GM_ADDR gateAddr, GM_ADDR indicesAddr,
    GM_ADDR kvSyncAddr, GM_ADDR yAddr, GM_ADDR scaleAddr, GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::InitSocState();
    REGISTER_TILING_DEFAULT(QsaSparseAttnDecodeTiling);
    GET_TILING_DATA(plan, tiling);
    (void)kvSyncAddr;
    (void)workspace;

    if (queryAddr == nullptr || codesAddr == nullptr || scalesAddr == nullptr || valAddr == nullptr ||
        gateAddr == nullptr || indicesAddr == nullptr || yAddr == nullptr || scaleAddr == nullptr || plan.rows == 0U ||
        plan.rows > kMaxBatch || plan.capacity < kKeyTile || plan.capacity > kMaxContext) {
        return;
    }

#endif
    const uint32_t rows = plan.rows;
    const uint32_t capacity = plan.capacity;
    const bool emitA8 = (plan.emitA8 != 0U);

    GlobalTensor<half> qGm, gateGm, yFp16Gm;
    GlobalTensor<int8_t> codesGm, valGm, yA8Gm;
    GlobalTensor<float> scalesGm, outScaleGm;
#ifdef QWEN4_QSA_VERIFY_FUSED
    auto idxGm = VerifyIndices();
#else
    GlobalTensor<int32_t> idxGm;
#endif

    qGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(queryAddr),
                        static_cast<uint64_t>(rows) * static_cast<uint64_t>(kTotalElems));
    codesGm.SetGlobalBuffer(
        reinterpret_cast<__gm__ int8_t*>(codesAddr),
        static_cast<uint64_t>(kGroups) * static_cast<uint64_t>(capacity) * static_cast<uint64_t>(kHeadDim));
    scalesGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scalesAddr),
                             static_cast<uint64_t>(2U * kGroups) * static_cast<uint64_t>(capacity));
    valGm.SetGlobalBuffer(
        reinterpret_cast<__gm__ int8_t*>(valAddr),
        static_cast<uint64_t>(kGroups) * static_cast<uint64_t>(capacity) * static_cast<uint64_t>(kHeadDim));
    gateGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gateAddr),
                           static_cast<uint64_t>(rows) * static_cast<uint64_t>(kTotalElems));
#ifndef QWEN4_QSA_VERIFY_FUSED
    idxGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indicesAddr),
                          static_cast<uint64_t>(rows) * static_cast<uint64_t>(kSlots));
#endif
    if (emitA8) {
        yA8Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(yAddr),
                              static_cast<uint64_t>(rows) * static_cast<uint64_t>(kTotalElems));
    } else {
        yFp16Gm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(yAddr),
                                static_cast<uint64_t>(rows) * static_cast<uint64_t>(kTotalElems));
    }
    outScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scaleAddr), static_cast<uint64_t>(rows));

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    LocalMemAllocator<Hardware::UB> ub;

    // L1: 32 + 160 + 160 + 128 + 32 = 512 KiB <= 1024 KiB
    auto qNzL1 = l1.Alloc<TPosition::A1, half, kGroups * kMaxBTiles * kPairElems>();
    auto scoresC1 = l1.Alloc<TPosition::C1, half, kMaxBTiles * kPhysM * kMaxCols>();
    LocalTensor<half> scoresA1(TPosition::A1, static_cast<uint32_t>(scoresC1.GetPhyAddr()),
                               kMaxBTiles * kPhysM * kMaxCols);
    auto probsNzL1 = l1.Alloc<TPosition::A1, half, kMaxBTiles * kPhysM * kMaxCols>();
    auto kvL1 = l1.Alloc<TPosition::B1, half, kKvL1Slots * kTileElems>();
    auto gatedL1 = l1.Alloc<TPosition::A1, half, kMaxBatch * kTotalElems>();

    // L0A: 16 KiB, L0B: 64 KiB, L0C: 128 KiB (8 x 16 KiB <= 128 KiB)
    auto qL0A = l0a.Alloc<TPosition::A2, half, kMaxBTiles * kPairElems>();
    auto kL0B = l0b.Alloc<TPosition::B2, half, 2U * kTileElems>();
    auto c0 = l0c.Alloc<TPosition::CO1, half, kL0cSlots * kPvL0CStrideHalf>();

    // UB: 10.0 + 2.5 + 1.0 + 10.0 + 32.0 + 64.0 = 119.5 KiB <= 120 KiB (VerifyIndices starts at 120 KiB!)
    constexpr uint32_t kAttnUbBytes = kMaxCols * sizeof(uint32_t) + kMaxCols * sizeof(uint8_t) +
                                      kMaxBatch * kHeads * 8U * sizeof(float) + kMaxCols * sizeof(float) +
                                      2U * kTileElems * sizeof(int8_t) + 2U * kTileElems * sizeof(half);
    static_assert(kAttnUbBytes <= 120U * 1024U, "QSA decode attention UB exceeds 120 KiB VerifyIndices boundary");
    auto unionIdsUb = ub.Alloc<uint32_t>(kMaxCols);
    auto colMaskUb = ub.Alloc<uint8_t>(kMaxCols);
    auto postScaleUb = ub.Alloc<float>(kMaxBatch * kHeads * 8U);
    auto headScaleUb = ub.Alloc<float>(kMaxCols);
    auto rawBufUb = ub.Alloc<int8_t>(2U * kTileElems);
    auto stageUb = ub.Alloc<half>(2U * kTileElems);

    DecodeAttnBufs bufs{
        qGm,     codesGm, scalesGm, valGm, gateGm,     yFp16Gm,   qNzL1,       scoresC1, scoresA1, probsNzL1,   kvL1,
        gatedL1, qL0A,    kL0B,     c0,    unionIdsUb, colMaskUb, postScaleUb, rawBufUb, stageUb,  headScaleUb,
    };

    uint32_t unionLen = 0U;
    uint32_t rowValidCnt[kMaxBatch] = {0U, 0U, 0U, 0U};

#ifdef QWEN4_QSA_VERIFY_FUSED
    // Later draft rows must not shift the current row's keys across FP16 reduction boundaries.
    for (uint32_t row = 0U; row < rows; ++row) {
        unionLen = ExpandVerifyRow(idxGm, unionIdsUb, colMaskUb, row);
        rowValidCnt[0] = unionLen;
        RunUnionGroup(bufs, row, 1U, capacity, unionLen, rowValidCnt, emitA8);
    }
#else
    auto rawIdxUb = rawBufUb.ReinterpretCast<int32_t>();
    auto compIdsUb = stageUb.ReinterpretCast<uint32_t>();
    // Fast path: full cross-batch union up to 2560 cols (single-pass K8/V8 read & full M=16 Cube!).
    if (BuildUnion(idxGm, rawIdxUb, compIdsUb, unionIdsUb, colMaskUb, 0U, rows, capacity, unionLen, rowValidCnt)) {
        RunUnionGroup(bufs, 0U, rows, capacity, unionLen, rowValidCnt, emitA8);
    } else {
        // Fallback when 4-row union > 2560 cols: 2-row pairs (each guaranteed <= 2054 <= 2560!).
        for (uint32_t bStart = 0U; bStart < rows; bStart += 2U) {
            const uint32_t bCount = (rows - bStart < 2U) ? (rows - bStart) : 2U;
            BuildUnion(idxGm, rawIdxUb, compIdsUb, unionIdsUb, colMaskUb, bStart, bCount, capacity, unionLen,
                       rowValidCnt);
            RunUnionGroup(bufs, bStart, bCount, capacity, unionLen, rowValidCnt, emitA8);
        }
    }
#endif

    // Optional per-row symmetric A8 quantization across all 16 heads (4096 dims) from gatedL1.
    if (emitA8) {
        set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
        auto inRowUb = stageUb[0];                                   // 4096 halfs = 8 KiB
        auto scaledRowUb = stageUb[kTotalElems];                     // 4096 halfs = 8 KiB
        auto qRowUb = stageUb[kTileElems].ReinterpretCast<int8_t>(); // 4096 int8s = 4 KiB
        auto rowScaleUb = headScaleUb[0];                            // 8 floats
        for (uint32_t r = 0U; r < rows; ++r) {
            DataCopy(inRowUb, gatedL1[r * kTotalElems], kTotalElems);
            set_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);
            VF_CALL<QuantizeRow4096HalfToScaledHalfVF>(reinterpret_cast<__ubuf__ half*>(inRowUb.GetPhyAddr()),
                                                       reinterpret_cast<__ubuf__ half*>(scaledRowUb.GetPhyAddr()),
                                                       reinterpret_cast<__ubuf__ float*>(rowScaleUb.GetPhyAddr()));
            PipeBarrier<PIPE_V>();
            Cast(qRowUb, scaledRowUb, RoundMode::CAST_RINT, kTotalElems);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            DataCopy(yA8Gm[static_cast<uint64_t>(r) * static_cast<uint64_t>(kTotalElems)], qRowUb, kTotalElems);
            DataCopyPad(outScaleGm[static_cast<uint64_t>(r)], rowScaleUb,
                        DataCopyExtParams{1U, static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U});
            set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    set_flag(PIPE_FIX, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_S, EVENT_ID0);
}
