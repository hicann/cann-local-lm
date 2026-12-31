// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_hc_common.h"
#include "mtp_dual_rms_norm_matmul_tiling.h"

#include <cce_aicore_intrinsics.h>
#include <cstdint>

namespace {
using namespace AscendC;
using namespace qwen4_hc;
namespace V = AscendC::MicroAPI;

constexpr uint32_t kL1CapBytes = 1024U * 1024U;
constexpr uint32_t kL0ACapBytes = 64U * 1024U;
constexpr uint32_t kL0BCapBytes = 64U * 1024U;
constexpr uint32_t kL0CCapBytes = 128U * 1024U;
constexpr uint32_t kUbCapBytes = 128U * 1024U;

constexpr uint32_t kK = kHidden; // 2048
constexpr uint32_t kN = kHidden; // 2048
constexpr uint32_t kChunkK = 512U;
constexpr uint32_t kSubK = 64U;
constexpr uint32_t kKChunks = kK / kChunkK;         // 4
constexpr uint32_t kSubsPerChunk = kChunkK / kSubK; // 8
constexpr uint32_t kStripN = 64U;
constexpr uint32_t kNPanels = kN / kStripN; // 32

// V3 symmetric 224-row resident A super-tile: 112 + 112 = 224 rows (896 KiB L1)
// + 2 x (64 N x 512 K) B (128 KiB L1, 1024 B/row DDR burst!) = 1024 KiB EXACT!
// 2x wider N-strip (64 vs 32) cuts Cube/L1->L0A traffic 2x, enables 2-slot L0C ping-pong (56 KiB <= 128 KiB),
// keeps 1024 B/row contiguous B burst, and eliminates BAR.F in the hot loop!
constexpr uint32_t kTM0 = 112U;
constexpr uint32_t kTM1 = 112U;
constexpr uint32_t kMSuper = kTM0 + kTM1;        // 224 (4 * 56 tokens)
constexpr uint32_t kHToks = kMSuper / kStreams;  // 56 tokens per H-sub-batch
constexpr uint32_t kHToksHalf = kTM0 / kStreams; // 28 tokens per L0C half (exact multiple of 4 streams!)
constexpr uint32_t kEmbBatch = 4U;               // 4 embedding rows = 8192 halfs = 16 KiB
constexpr uint32_t kLanesF16 = 128U;

constexpr uint32_t kA0L1Elems = kTM0 * kK;           // 448 KiB
constexpr uint32_t kA1L1Elems = kTM1 * kK;           // 448 KiB
constexpr uint32_t kBStripElems = kStripN * kChunkK; // 64 KiB

constexpr uint32_t kA0S0Elems = kTM0 * kSubK;      // 14 KiB
constexpr uint32_t kA0S1Elems = kTM1 * kSubK;      // 14 KiB
constexpr uint32_t kB0SlotElems = kSubK * kStripN; // 16 KiB

constexpr uint32_t kCSubElems = kTM0 * kStripN;   // 28 KiB (112 x 128 half)
constexpr uint32_t kCSlotElems = 2U * kCSubElems; // 56 KiB per L0C ping-pong slot (2 slots = 112 KiB <= 128 KiB)

static_assert((kA0L1Elems + kA1L1Elems + 2U * kBStripElems) * sizeof(half) <= kL1CapBytes,
              "MtpDualRmsNormMatmul L1 overflow");
static_assert((2U * (kA0S0Elems + kA0S1Elems)) * sizeof(half) <= kL0ACapBytes, "MtpDualRmsNormMatmul L0A overflow");
static_assert((2U * kB0SlotElems) * sizeof(half) <= kL0BCapBytes, "MtpDualRmsNormMatmul L0B overflow");
static_assert((2U * kCSlotElems) * sizeof(half) <= kL0CCapBytes, "MtpDualRmsNormMatmul L0C overflow");

// Permanent UB: hidGainF32 (32 KiB) + embGainF32 (8 KiB) + liveUb (32 B) = 40.03 KiB.
// Shared workUb: 70 KiB (35,840 halfs):
//   - Norm mode: inBuf0 (16 KiB) + inBuf1 (16 KiB) + outBuf0 (16 KiB) + outBuf1 (16 KiB) = 64 KiB
//   - Fused Add mode: hUb[2] (2 * 112 * 128 half = 56 KiB) + eUb[2] (2 * 28 * 128 half = 14 KiB) = 70 KiB
constexpr uint32_t kHUbSlotElems = kTM0 * kStripN;                       // 7168 half = 14 KiB
constexpr uint32_t kEUbSlotElems = kHToksHalf * kStripN;                 // 1792 half = 3.5 KiB
constexpr uint32_t kFusedUbElems = 2U * (kHUbSlotElems + kEUbSlotElems); // 17920 half = 35 KiB
constexpr uint32_t kWorkUbElems = (kFusedUbElems > 4U * kResidual) ? kFusedUbElems : (4U * kResidual); // 64 KiB
constexpr uint32_t kUbUsedBytes = kResidual * sizeof(float) + kHidden * sizeof(float) + 8U * sizeof(int32_t) +
                                  kWorkUbElems * sizeof(half);
static_assert(kWorkUbElems >= 4U * kResidual, "workUb must hold 4x8192 norm double buffers");
static_assert(kUbUsedBytes <= kUbCapBytes, "MtpDualRmsNormMatmul UB overflow");

constexpr uint64_t kNoQuantNz2Nd = uint64_t{0x800U} | (static_cast<uint64_t>(QuantMode_t::NoQuant) << 2U);

constexpr V::CastTrait kEvenH2F{V::RegLayout::ZERO, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr V::CastTrait kOddH2F{V::RegLayout::ONE, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr V::CastTrait kEvenF2H{V::RegLayout::ZERO, V::SatMode::NO_SAT, V::MaskMergeMode::ZEROING,
                                RoundMode::CAST_RINT};
constexpr V::CastTrait kOddF2H{V::RegLayout::ONE, V::SatMode::NO_SAT, V::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

__aicore__ inline uint32_t CeilDivU(uint32_t a, uint32_t b) { return (a + b - 1U) / b; }

// Minimum 32-row L0C fractal stride avoids Kirin X90 AIC_ERROR=0x40000 on 16-row small fractional tiles.
__aicore__ inline uint32_t AlignFracM(uint32_t valid)
{
    const uint32_t frac = CeilDivU(valid, 16U) * 16U;
    return (frac < 32U) ? 32U : frac;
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

__aicore__ inline void CcToGmRowMajor(GlobalTensor<half> dstGm, LocalTensor<half> srcCc, uint32_t validM,
                                      uint32_t srcStrideM, uint32_t nSize, uint32_t dstStride)
{
    copy_matrix_cc_to_gm(
        const_cast<__gm__ half*>(dstGm.GetPhyAddr()), reinterpret_cast<__cc__ half*>(srcCc.GetPhyAddr()), 0U,
        static_cast<uint16_t>(nSize), static_cast<uint16_t>(validM), dstStride, static_cast<uint16_t>(srcStrideM), 0U,
        0U, static_cast<uint64_t>(QuantMode_t::NoQuant), 0U, false, true, static_cast<uint64_t>(QuantMode_post::NoConv),
        0U, false, false, 0U, false, false, false, false);
}

__aicore__ inline int32_t ReadScalarI32(GM_ADDR addr, LocalTensor<int32_t> scratch)
{
    GlobalTensor<int32_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(addr), 1U);
    DataCopyExtParams params{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPad(scratch, gm, params, DataCopyPadExtParams<int32_t>());
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    return scratch.GetValue(0);
}

__aicore__ inline void WriteScalarI32(GM_ADDR addr, int32_t value, LocalTensor<int32_t> scratch)
{
    GlobalTensor<int32_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(addr), 1U);
    scratch.SetValue(0, value);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    DataCopyExtParams params{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPad(gm, scratch, params);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    pipe_barrier(PIPE_MTE3);
}

// Precompute FP32 (gain + 1.0f) in even/odd deinterleaved layout per 128 channels for packed Pass-2 RMSNorm.
template <uint16_t Width>
__aicore__ inline void PrecomputeGainPlusOneDeinterleaved(LocalTensor<float> dstF32, LocalTensor<half> srcF16)
{
    auto* src = reinterpret_cast<__ubuf__ half*>(srcF16.GetPhyAddr());
    auto* dst = reinterpret_cast<__ubuf__ float*>(dstF32.GetPhyAddr());
    __VEC_SCOPE__
    {
        auto maskF = V::CreateMask<float>();
        auto maskH = V::CreateMask<half>();
        for (uint16_t col = 0U; col < Width; col += static_cast<uint16_t>(kLanesF16)) {
            V::RegTensor<half> gh;
            V::RegTensor<float> gE, gO;
            V::LoadAlign<half, V::LoadDist::DIST_NORM>(gh, src + col);
            V::Cast<float, half, kEvenH2F>(gE, gh, maskH);
            V::Cast<float, half, kOddH2F>(gO, gh, maskH);
            V::Adds(gE, gE, 1.0f, maskF);
            V::Adds(gO, gO, 1.0f, maskF);
            V::StoreAlign(dst + col, gE, maskF);
            V::StoreAlign(dst + col + static_cast<uint16_t>(kLanes), gO, maskF);
        }
    }
}

// 100% bit-exact NormalizeRmsFast:
//   - Pass 1 keeps exact 4-way sq0..sq3 accumulation order for bit-identical rsqrt factor.
//   - Pass 2 uses packed 128-lane FP16 loads/stores (2x unrolled = 256 halfs/iter, 2x fewer RVECLD/RVECST).
template <uint16_t Width>
__aicore__ inline void NormalizeRmsFast(LocalTensor<half> srcBuf, LocalTensor<half> dstBuf,
                                        LocalTensor<float> gainDeintF32, float epsilon)
{
    auto* x = reinterpret_cast<__ubuf__ half*>(srcBuf.GetPhyAddr());
    auto* y = reinterpret_cast<__ubuf__ half*>(dstBuf.GetPhyAddr());
    auto* w = reinterpret_cast<__ubuf__ float*>(gainDeintF32.GetPhyAddr());
    static_assert(Width % (4U * kLanes) == 0U, "Width must be a multiple of 4 * kLanes");
    constexpr uint16_t kStep4 = static_cast<uint16_t>(4U * kLanes);
    __VEC_SCOPE__
    {
        auto full = V::CreateMask<float>();
        auto maskH = V::CreateMask<half>();
        auto first = V::CreateMask<float, V::MaskPattern::VL1>();
        V::RegTensor<float> sq0, sq1, sq2, sq3, mean, inverse, factor, ones;
        V::Duplicate(sq0, 0.0f, full);
        V::Duplicate(sq1, 0.0f, full);
        V::Duplicate(sq2, 0.0f, full);
        V::Duplicate(sq3, 0.0f, full);
        for (uint16_t col = 0U; col < Width; col += kStep4) {
            V::RegTensor<float> v0, v1, v2, v3;
            Load(v0, x + col, full);
            Load(v1, x + col + static_cast<uint16_t>(kLanes), full);
            Load(v2, x + col + static_cast<uint16_t>(2U * kLanes), full);
            Load(v3, x + col + static_cast<uint16_t>(3U * kLanes), full);
            V::Mula(sq0, v0, v0, full);
            V::Mula(sq1, v1, v1, full);
            V::Mula(sq2, v2, v2, full);
            V::Mula(sq3, v3, v3, full);
        }
        V::Add(sq0, sq0, sq1, full);
        V::Add(sq2, sq2, sq3, full);
        V::Add(sq0, sq0, sq2, full);
        V::ReduceSum(mean, sq0, full);
        V::Muls(mean, mean, 1.0f / static_cast<float>(Width), first);
        V::Adds(mean, mean, epsilon, first);
        V::Duplicate(ones, 1.0f, first);
        RefineInverse(inverse, mean, ones, first);
        V::Duplicate(factor, inverse, full);

        V::RegTensor<int16_t> ar, oneI16, zeroI16;
        V::MaskReg evenMaskH;
        V::Arange(ar, int16_t(0));
        V::Duplicate(oneI16, int16_t(1), maskH);
        V::Duplicate(zeroI16, int16_t(0), maskH);
        V::And(ar, ar, oneI16, maskH);
        V::Compare<int16_t, CMPMODE::EQ>(evenMaskH, ar, zeroI16, maskH);

        for (uint16_t col = 0U; col < Width; col += kStep4) {
            V::RegTensor<half> h0, h1, h0E, h0O, h1E, h1O;
            V::RegTensor<float> e0, o0, e1, o1, ge0, go0, ge1, go1;
            V::LoadAlign<half, V::LoadDist::DIST_NORM>(h0, x + col);
            V::LoadAlign<half, V::LoadDist::DIST_NORM>(h1, x + col + static_cast<uint16_t>(kLanesF16));
            V::LoadAlign(ge0, w + col + 0U);
            V::LoadAlign(go0, w + col + 64U);
            V::LoadAlign(ge1, w + col + 128U);
            V::LoadAlign(go1, w + col + 192U);
            V::Cast<float, half, kEvenH2F>(e0, h0, maskH);
            V::Cast<float, half, kOddH2F>(o0, h0, maskH);
            V::Cast<float, half, kEvenH2F>(e1, h1, maskH);
            V::Cast<float, half, kOddH2F>(o1, h1, maskH);
            V::Mul(e0, e0, factor, full);
            V::Mul(o0, o0, factor, full);
            V::Mul(e1, e1, factor, full);
            V::Mul(o1, o1, factor, full);
            V::Mul(e0, e0, ge0, full);
            V::Mul(o0, o0, go0, full);
            V::Mul(e1, e1, ge1, full);
            V::Mul(o1, o1, go1, full);
            V::Cast<half, float, kEvenF2H>(h0E, e0, full);
            V::Cast<half, float, kOddF2H>(h0O, o0, full);
            V::Cast<half, float, kEvenF2H>(h1E, e1, full);
            V::Cast<half, float, kOddF2H>(h1O, o1, full);
            V::Select(h0, h0E, h0O, evenMaskH);
            V::Select(h1, h1E, h1O, evenMaskH);
            V::StoreAlign<half, V::StoreDist::DIST_NORM_B16>(y + col, h0, maskH);
            V::StoreAlign<half, V::StoreDist::DIST_NORM_B16>(y + col + static_cast<uint16_t>(kLanesF16), h1, maskH);
        }
    }
}

__aicore__ inline void LoadResidualRow(LocalTensor<half> dst, GlobalTensor<half> residualGm,
                                       GlobalTensor<half> prevResGm, bool hasPrevRes, int32_t shiftMode,
                                       uint32_t globalRow)
{
    if (shiftMode == 2) {
        if ((globalRow == 0U) && hasPrevRes) {
            DataCopy(dst, prevResGm, kResidual);
        } else {
            const uint32_t srcRow = (globalRow > 0U) ? (globalRow - 1U) : 0U;
            DataCopy(dst, residualGm[static_cast<uint64_t>(srcRow) * kResidual], kResidual);
        }
    } else {
        DataCopy(dst, residualGm[static_cast<uint64_t>(globalRow) * kResidual], kResidual);
    }
}

// Scatter 1 row of width 2048 FP16 from UB (row-major ND) directly into L1 NZ [K/16=128, mFrac/16, 16_M, 16_K].
__aicore__ inline void ScatterRowUbToL1Nz(LocalTensor<half> a1Sub, LocalTensor<half> srcRowUb, uint32_t rowInSub,
                                          uint32_t mFrac)
{
    auto* dst = reinterpret_cast<__cbuf__ half*>(a1Sub.GetPhyAddr()) + rowInSub * 16U;
    auto* src = reinterpret_cast<__ubuf__ half*>(srcRowUb.GetPhyAddr());
    copy_ubuf_to_cbuf(dst, src, 0, static_cast<uint16_t>(kK / 16U), 1U, 0U, static_cast<uint16_t>(mFrac - 1U));
}

__aicore__ inline void ScatterRowToA1(LocalTensor<half> a1Res0, LocalTensor<half> a1Res1, LocalTensor<half> srcRowUb,
                                      uint32_t rowIdx, uint32_t mFrac0, uint32_t mFrac1)
{
    if (rowIdx < kTM0) {
        ScatterRowUbToL1Nz(a1Res0, srcRowUb, rowIdx, mFrac0);
    } else {
        ScatterRowUbToL1Nz(a1Res1, srcRowUb, rowIdx - kTM0, mFrac1);
    }
}

__aicore__ inline void ZeroTailRowsInA1(LocalTensor<half> a1Sub, LocalTensor<half> zeroRowUb, uint32_t valid,
                                        uint32_t mFrac)
{
    for (uint32_t r = valid; r < mFrac; ++r) {
        ScatterRowUbToL1Nz(a1Sub, zeroRowUb, r, mFrac);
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

// Broadcast-add eBuf[t, 0..63] into hBuf[t*4 + s, 0..63] for s=0..3 (exact FP16 parity!).
__aicore__ inline void AddTokenBroadcast64(LocalTensor<half> hBuf, LocalTensor<half> eBuf, uint32_t toks)
{
    auto* hPtr = reinterpret_cast<__ubuf__ half*>(hBuf.GetPhyAddr());
    auto* ePtr = reinterpret_cast<__ubuf__ half*>(eBuf.GetPhyAddr());
    const uint16_t nToks = static_cast<uint16_t>(toks);
    __VEC_SCOPE__
    {
        auto mask64 = V::CreateMask<half, V::MaskPattern::VL64>();
        for (uint16_t t = 0U; t < nToks; ++t) {
            V::RegTensor<half> e, h0, h1, h2, h3;
            V::DataCopy(e, ePtr + t * kStripN);
            __ubuf__ half* base = hPtr + t * (kStreams * kStripN);
            V::DataCopy(h0, base + 0U * kStripN);
            V::DataCopy(h1, base + 1U * kStripN);
            V::DataCopy(h2, base + 2U * kStripN);
            V::DataCopy(h3, base + 3U * kStripN);
            V::Add(h0, h0, e, mask64);
            V::Add(h1, h1, e, mask64);
            V::Add(h2, h2, e, mask64);
            V::Add(h3, h3, e, mask64);
            V::DataCopy(base + 0U * kStripN, h0, mask64);
            V::DataCopy(base + 1U * kStripN, h1, mask64);
            V::DataCopy(base + 2U * kStripN, h2, mask64);
            V::DataCopy(base + 3U * kStripN, h3, mask64);
        }
    }
}

// Step A1: Normalize `batchToks` embedding rows (Width=2048, 4 rows/tile) and scatter directly UB->L1 NZ.
__aicore__ inline void NormalizeEmbeddingToL1(GlobalTensor<half> embGm, LocalTensor<float> embGainF32,
                                              LocalTensor<half> workUb, LocalTensor<half> a1Res0,
                                              LocalTensor<half> a1Res1, uint32_t embSrcStart, uint32_t batchToks,
                                              float epsilon, uint32_t valid0, uint32_t mFrac0, uint32_t valid1,
                                              uint32_t mFrac1)
{
    auto inBuf0 = workUb[0U];
    auto inBuf1 = workUb[kResidual];
    auto outBuf0 = workUb[2U * kResidual];
    auto outBuf1 = workUb[3U * kResidual];

    const uint32_t numTiles = CeilDivU(batchToks, kEmbBatch);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

    {
        const uint32_t rows0 = MinU(kEmbBatch, batchToks);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        DataCopy(inBuf0, embGm[static_cast<uint64_t>(embSrcStart) * kHidden], rows0 * kHidden);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    for (uint32_t tile = 0U; tile < numTiles; ++tile) {
        const uint32_t slot = tile & 1U;
        const uint32_t nxtSlot = slot ^ 1U;
        auto curIn = (slot == 0U) ? inBuf0 : inBuf1;
        auto nxtIn = (slot == 0U) ? inBuf1 : inBuf0;
        auto curOut = (slot == 0U) ? outBuf0 : outBuf1;

        const uint32_t curOff = tile * kEmbBatch;
        const uint32_t curRows = MinU(kEmbBatch, batchToks - curOff);

        if (tile + 1U < numTiles) {
            const uint32_t nxtOff = (tile + 1U) * kEmbBatch;
            const uint32_t nxtRows = MinU(kEmbBatch, batchToks - nxtOff);
            WaitSlot2<PIPE_V, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(nxtSlot);
            DataCopy(nxtIn, embGm[static_cast<uint64_t>(embSrcStart + nxtOff) * kHidden], nxtRows * kHidden);
            SetSlot2<PIPE_MTE2, PIPE_V, EVENT_ID0, EVENT_ID1>(nxtSlot);
        }

        WaitSlot2<PIPE_MTE2, PIPE_V, EVENT_ID0, EVENT_ID1>(slot);
        WaitSlot2<PIPE_MTE3, PIPE_V, EVENT_ID0, EVENT_ID1>(slot);
        for (uint32_t b = 0U; b < curRows; ++b) {
            NormalizeRmsFast<kHidden>(curIn[b * kHidden], curOut[b * kHidden], embGainF32, epsilon);
        }
        SetSlot2<PIPE_V, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(slot);
        SetSlot2<PIPE_V, PIPE_MTE3, EVENT_ID0, EVENT_ID1>(slot);

        WaitSlot2<PIPE_V, PIPE_MTE3, EVENT_ID0, EVENT_ID1>(slot);
        for (uint32_t b = 0U; b < curRows; ++b) {
            ScatterRowToA1(a1Res0, a1Res1, curOut[b * kHidden], curOff + b, mFrac0, mFrac1);
        }
        SetSlot2<PIPE_MTE3, PIPE_V, EVENT_ID0, EVENT_ID1>(slot);
    }

    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

    // Zero any fractional padding rows (including AlignFracM>=32 tail) for NaN-free L0C accumulation.
    if ((valid0 < mFrac0) || (valid1 < mFrac1)) {
        Duplicate(outBuf0, static_cast<half>(0.0f), kHidden);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        if (valid0 < mFrac0) {
            ZeroTailRowsInA1(a1Res0, outBuf0, valid0, mFrac0);
        }
        if ((valid1 > 0U) && (valid1 < mFrac1)) {
            ZeroTailRowsInA1(a1Res1, outBuf0, valid1, mFrac1);
        }
    }
    set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
}

// Step B1: Normalize `subToks` residual rows (Width=8192 = 4*2048) and scatter directly UB->L1 NZ (4*subToks rows).
__aicore__ inline void NormalizeResidualToL1(GlobalTensor<half> resGm, GlobalTensor<half> prevResGm, bool hasPrev,
                                             int32_t mode, LocalTensor<float> hidGainF32, LocalTensor<half> workUb,
                                             LocalTensor<half> a1Res0, LocalTensor<half> a1Res1,
                                             uint32_t globalRowStart, uint32_t subToks, float epsilon, uint32_t valid0,
                                             uint32_t mFrac0, uint32_t valid1, uint32_t mFrac1)
{
    auto inBuf0 = workUb[0U];
    auto inBuf1 = workUb[kResidual];
    auto outBuf0 = workUb[2U * kResidual];
    auto outBuf1 = workUb[3U * kResidual];

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    LoadResidualRow(inBuf0, resGm, prevResGm, hasPrev, mode, globalRowStart);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    for (uint32_t i = 0U; i < subToks; ++i) {
        const uint32_t slot = i & 1U;
        const uint32_t nxtSlot = slot ^ 1U;
        auto curIn = (slot == 0U) ? inBuf0 : inBuf1;
        auto nxtIn = (slot == 0U) ? inBuf1 : inBuf0;
        auto curOut = (slot == 0U) ? outBuf0 : outBuf1;

        if (i + 1U < subToks) {
            WaitSlot2<PIPE_V, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(nxtSlot);
            LoadResidualRow(nxtIn, resGm, prevResGm, hasPrev, mode, globalRowStart + i + 1U);
            SetSlot2<PIPE_MTE2, PIPE_V, EVENT_ID0, EVENT_ID1>(nxtSlot);
        }

        WaitSlot2<PIPE_MTE2, PIPE_V, EVENT_ID0, EVENT_ID1>(slot);
        WaitSlot2<PIPE_MTE3, PIPE_V, EVENT_ID0, EVENT_ID1>(slot);
        NormalizeRmsFast<kResidual>(curIn, curOut, hidGainF32, epsilon);
        SetSlot2<PIPE_V, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(slot);
        SetSlot2<PIPE_V, PIPE_MTE3, EVENT_ID0, EVENT_ID1>(slot);

        WaitSlot2<PIPE_V, PIPE_MTE3, EVENT_ID0, EVENT_ID1>(slot);
        for (uint32_t s = 0U; s < kStreams; ++s) {
            ScatterRowToA1(a1Res0, a1Res1, curOut[s * kHidden], i * kStreams + s, mFrac0, mFrac1);
        }
        SetSlot2<PIPE_MTE3, PIPE_V, EVENT_ID0, EVENT_ID1>(slot);
    }

    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

    if ((valid0 < mFrac0) || (valid1 < mFrac1)) {
        Duplicate(outBuf0, static_cast<half>(0.0f), kHidden);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        if (valid0 < mFrac0) {
            ZeroTailRowsInA1(a1Res0, outBuf0, valid0, mFrac0);
        }
        if ((valid1 > 0U) && (valid1 < mFrac1)) {
            ZeroTailRowsInA1(a1Res1, outBuf0, valid1, mFrac1);
        }
    }
    set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID7);
}

// Step A2: Cube MatMul E_norm[batchToks, 2048] @ W_token[2048, 2048]^T -> eWsGm[batchToks, 2048]
// Direct copy_matrix_cc_to_gm (0 BAR.F!), 2-slot L0C ping-pong, 128-wide B strip!
__aicore__ inline void RunMatmulToWorkspace(LocalTensor<half> a1Res0, LocalTensor<half> a1Res1, LocalTensor<half> b1,
                                            LocalTensor<half> a0S0, LocalTensor<half> a0S1, LocalTensor<half> b0,
                                            LocalTensor<half> l0cBuf, GlobalTensor<half> wTokGm,
                                            GlobalTensor<half> eWsGm, uint32_t valid0, uint32_t mFrac0, uint32_t valid1,
                                            uint32_t mFrac1, bool reverseN)
{
    constexpr uint32_t kTotalChunks = kNPanels * kKChunks; // 128
    auto ntOf = [&](uint32_t step) __aicore__ -> uint32_t { return reverseN ? (kNPanels - 1U - step) : step; };

    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);

    PackNd2NzStride(b1[0U], wTokGm[static_cast<uint64_t>(ntOf(0U) * kStripN) * kK], kStripN, kChunkK, kK, kStripN);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

    // Preserve verified Kirin X90 AIC_ERROR=0x40000 guards for small fractional tiles!
    const bool smallFrac = (mFrac0 <= 32U) || ((valid1 > 0U) && (mFrac1 <= 32U));
    const bool serialCube = (valid1 == 0U) && (mFrac0 <= 48U);
    bool cBusy[2] = {false, false};
    uint32_t gChunk = 0U;

    for (uint32_t step = 0U; step < kNPanels; ++step) {
        const uint32_t n0 = ntOf(step) * kStripN;
        const uint32_t cSlot = step & 1U;
        auto c0 = l0cBuf[cSlot * kCSlotElems];
        auto c1 = l0cBuf[cSlot * kCSlotElems + kCSubElems];

        if (cBusy[cSlot]) {
            WaitSlot2<PIPE_FIX, PIPE_M, EVENT_ID6, EVENT_ID7>(cSlot);
            cBusy[cSlot] = false;
        }
        if (smallFrac && cBusy[cSlot ^ 1U]) {
            WaitSlot2<PIPE_FIX, PIPE_M, EVENT_ID6, EVENT_ID7>(cSlot ^ 1U);
            cBusy[cSlot ^ 1U] = false;
        }

        for (uint32_t ch = 0U; ch < kKChunks; ++ch, ++gChunk) {
            const uint32_t bSlot = gChunk & 1U;
            const uint32_t nextBSlot = bSlot ^ 1U;
            const uint32_t sBase = ch * kSubsPerChunk;

            WaitSlot2<PIPE_MTE2, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(bSlot);
            if (gChunk + 1U < kTotalChunks) {
                const uint32_t ng = gChunk + 1U;
                const uint32_t nStep = ng / kKChunks;
                const uint32_t nCh = ng % kKChunks;
                const uint64_t srcOff = static_cast<uint64_t>(ntOf(nStep) * kStripN) * kK +
                                        static_cast<uint64_t>(nCh) * kChunkK;
                WaitSlot2<PIPE_MTE1, PIPE_MTE2, EVENT_ID4, EVENT_ID5>(nextBSlot);
                PackNd2NzStride(b1[nextBSlot * kBStripElems], wTokGm[srcOff], kStripN, kChunkK, kK, kStripN);
                SetSlot2<PIPE_MTE2, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(nextBSlot);
            }

            auto b1Cur = b1[bSlot * kBStripElems];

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
                mad(reinterpret_cast<__cc__ half*>(c0.GetPhyAddr()),
                    reinterpret_cast<__ca__ half*>(a0S0[cur * kA0S0Elems].GetPhyAddr()),
                    reinterpret_cast<__cb__ half*>(b0[cur * kB0SlotElems].GetPhyAddr()), 0,
                    static_cast<uint16_t>(mFrac0), static_cast<uint16_t>(kSubK), static_cast<uint16_t>(kStripN), 0,
                    false, false, sAbs == 0U);
                if (serialCube) {
                    PipeBarrier<PIPE_M>();
                }
                SetSlot2<PIPE_M, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(cur);

                if (s + 1U < kSubsPerChunk) {
                    WaitSlot2<PIPE_M, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(nxt);
                    WaitSlot2<PIPE_M, PIPE_MTE1, EVENT_ID6, EVENT_ID7>(nxt);
                    LoadLeft64(a0S0[nxt * kA0S0Elems], a1Res0[(sAbs + 1U) * mFrac0 * kSubK], mFrac0);
                    LoadRight64Transposed(b0[nxt * kB0SlotElems], b1Cur[(s + 1U) * kB0SlotElems], kStripN);
                    SetSlot2<PIPE_MTE1, PIPE_M, EVENT_ID0, EVENT_ID1>(nxt);
                }

                if (valid1 > 0U) {
                    WaitSlot2<PIPE_MTE1, PIPE_M, EVENT_ID2, EVENT_ID3>(cur);
                    mad(reinterpret_cast<__cc__ half*>(c1.GetPhyAddr()),
                        reinterpret_cast<__ca__ half*>(a0S1[cur * kA0S1Elems].GetPhyAddr()),
                        reinterpret_cast<__cb__ half*>(b0[cur * kB0SlotElems].GetPhyAddr()), 0,
                        static_cast<uint16_t>(mFrac1), static_cast<uint16_t>(kSubK), static_cast<uint16_t>(kStripN), 0,
                        false, false, sAbs == 0U);
                    SetSlot2<PIPE_M, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(cur);
                }
                SetSlot2<PIPE_M, PIPE_MTE1, EVENT_ID6, EVENT_ID7>(cur);
            }

            SetSlot2<PIPE_MTE1, PIPE_MTE2, EVENT_ID4, EVENT_ID5>(bSlot);
        }

        SetSlot2<PIPE_M, PIPE_FIX, EVENT_ID6, EVENT_ID7>(cSlot);
        WaitSlot2<PIPE_M, PIPE_FIX, EVENT_ID6, EVENT_ID7>(cSlot);
        CcToGmRowMajor(eWsGm[n0], c0, valid0, mFrac0, kStripN, kN);
        if (valid1 > 0U) {
            CcToGmRowMajor(eWsGm[static_cast<uint64_t>(kTM0) * kN + n0], c1, valid1, mFrac1, kStripN, kN);
        }
        SetSlot2<PIPE_FIX, PIPE_M, EVENT_ID6, EVENT_ID7>(cSlot);
        cBusy[cSlot] = true;
    }

    if (cBusy[0]) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
    }
    if (cBusy[1]) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
    PipeBarrier<PIPE_FIX>();
    set_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID7);
    wait_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID7);
    set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID7);
    wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID7);
}

// Step B2: Cube MatMul H_norm[4*subToks, 2048] @ W_hidden[2048, 2048]^T + Fused 128-lane Add(E_ws) -> embeddedGm!
__aicore__ inline void RunMatmulFusedAddToGm(LocalTensor<half> a1Res0, LocalTensor<half> a1Res1, LocalTensor<half> b1,
                                             LocalTensor<half> a0S0, LocalTensor<half> a0S1, LocalTensor<half> b0,
                                             LocalTensor<half> l0cBuf, LocalTensor<half> workUb,
                                             GlobalTensor<half> wHidGm, GlobalTensor<half> eWsGm,
                                             GlobalTensor<half> embeddedGm, uint32_t eWsRowStart, uint32_t outTokStart,
                                             uint32_t subToks, uint32_t valid0, uint32_t mFrac0, uint32_t valid1,
                                             uint32_t mFrac1, bool reverseN)
{
    constexpr uint32_t kTotalChunks = kNPanels * kKChunks; // 128
    auto ntOf = [&](uint32_t step) __aicore__ -> uint32_t { return reverseN ? (kNPanels - 1U - step) : step; };

    auto hUb0 = workUb[0U];
    auto hUb1 = workUb[kHUbSlotElems];
    auto eUb0 = workUb[2U * kHUbSlotElems];
    auto eUb1 = workUb[2U * kHUbSlotElems + kEUbSlotElems];

    const uint32_t toks0 = MinU(kHToksHalf, subToks);
    const uint32_t toks1 = (subToks > kHToksHalf) ? (subToks - kHToksHalf) : 0U;
    constexpr uint16_t kStripBlocks = static_cast<uint16_t>((kStripN * sizeof(half)) / 32U); // 4
    constexpr uint16_t kStrideBlocks = static_cast<uint16_t>((kN - kStripN) * 2U / 32U);     // 124
    const DataCopyParams cpE0{static_cast<uint16_t>(toks0), kStripBlocks, kStrideBlocks, 0U};
    const DataCopyParams cpE1{static_cast<uint16_t>(toks1), kStripBlocks, kStrideBlocks, 0U};

    const uint64_t geom0 = (static_cast<uint64_t>(kStripN) << 32U) | (static_cast<uint64_t>(valid0) << 16U) |
                           (static_cast<uint64_t>(kStripN) << 4U);
    const uint64_t conv0 = (kNoQuantNz2Nd << 32U) | static_cast<uint64_t>(mFrac0);
    const uint64_t geom1 = (static_cast<uint64_t>(kStripN) << 32U) | (static_cast<uint64_t>(valid1) << 16U) |
                           (static_cast<uint64_t>(kStripN) << 4U);
    const uint64_t conv1 = (kNoQuantNz2Nd << 32U) | static_cast<uint64_t>(mFrac1);

    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);

    PackNd2NzStride(b1[0U], wHidGm[static_cast<uint64_t>(ntOf(0U) * kStripN) * kK], kStripN, kChunkK, kK, kStripN);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

    // Preserve verified Kirin X90 AIC_ERROR=0x40000 guards for small fractional tiles!
    const bool smallFrac = (mFrac0 <= 32U) || ((valid1 > 0U) && (mFrac1 <= 32U));
    const bool serialCube = (valid1 == 0U) && (mFrac0 <= 48U);
    bool cBusy[2] = {false, false};
    bool eBusy[2] = {false, false};
    bool hBusy[2] = {false, false};
    uint32_t subSeq = 0U;
    uint32_t gChunk = 0U;

    for (uint32_t step = 0U; step < kNPanels; ++step) {
        const uint32_t n0 = ntOf(step) * kStripN;
        const uint32_t cSlot = step & 1U;
        auto c0 = l0cBuf[cSlot * kCSlotElems];
        auto c1 = l0cBuf[cSlot * kCSlotElems + kCSubElems];

        if (cBusy[cSlot]) {
            WaitSlot2<PIPE_FIX, PIPE_M, EVENT_ID6, EVENT_ID7>(cSlot);
            cBusy[cSlot] = false;
        }
        if (smallFrac && cBusy[cSlot ^ 1U]) {
            WaitSlot2<PIPE_FIX, PIPE_M, EVENT_ID6, EVENT_ID7>(cSlot ^ 1U);
            cBusy[cSlot ^ 1U] = false;
        }

        const uint32_t pSlot0 = subSeq & 1U;
        const uint32_t pSlot1 = pSlot0 ^ 1U;

        for (uint32_t ch = 0U; ch < kKChunks; ++ch, ++gChunk) {
            const uint32_t bSlot = gChunk & 1U;
            const uint32_t nextBSlot = bSlot ^ 1U;
            const uint32_t sBase = ch * kSubsPerChunk;

            WaitSlot2<PIPE_MTE2, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(bSlot);
            if (gChunk + 1U < kTotalChunks) {
                const uint32_t ng = gChunk + 1U;
                const uint32_t nStep = ng / kKChunks;
                const uint32_t nCh = ng % kKChunks;
                const uint64_t srcOff = static_cast<uint64_t>(ntOf(nStep) * kStripN) * kK +
                                        static_cast<uint64_t>(nCh) * kChunkK;
                WaitSlot2<PIPE_MTE1, PIPE_MTE2, EVENT_ID4, EVENT_ID5>(nextBSlot);
                PackNd2NzStride(b1[nextBSlot * kBStripElems], wHidGm[srcOff], kStripN, kChunkK, kK, kStripN);
                SetSlot2<PIPE_MTE2, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(nextBSlot);
            }

            // Prefetch E_ws[toks0, kStripN] on ch == 1 and E_ws[toks1, kStripN] on ch == 2 in parallel with Cube!
            if (ch == 1U) {
                if (eBusy[pSlot0]) {
                    WaitSlot2<PIPE_V, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(pSlot0);
                    eBusy[pSlot0] = false;
                }
                auto curE0 = (pSlot0 == 0U) ? eUb0 : eUb1;
                DataCopy(curE0, eWsGm[static_cast<uint64_t>(eWsRowStart) * kN + n0], cpE0);
                SetSlot2<PIPE_MTE2, PIPE_V, EVENT_ID0, EVENT_ID1>(pSlot0);
            } else if ((ch == 2U) && (toks1 > 0U)) {
                if (eBusy[pSlot1]) {
                    WaitSlot2<PIPE_V, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(pSlot1);
                    eBusy[pSlot1] = false;
                }
                auto curE1 = (pSlot1 == 0U) ? eUb0 : eUb1;
                DataCopy(curE1, eWsGm[static_cast<uint64_t>(eWsRowStart + kHToksHalf) * kN + n0], cpE1);
                SetSlot2<PIPE_MTE2, PIPE_V, EVENT_ID0, EVENT_ID1>(pSlot1);
            }

            auto b1Cur = b1[bSlot * kBStripElems];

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
                mad(reinterpret_cast<__cc__ half*>(c0.GetPhyAddr()),
                    reinterpret_cast<__ca__ half*>(a0S0[cur * kA0S0Elems].GetPhyAddr()),
                    reinterpret_cast<__cb__ half*>(b0[cur * kB0SlotElems].GetPhyAddr()), 0,
                    static_cast<uint16_t>(mFrac0), static_cast<uint16_t>(kSubK), static_cast<uint16_t>(kStripN), 0,
                    false, false, sAbs == 0U);
                if (serialCube) {
                    PipeBarrier<PIPE_M>();
                }
                SetSlot2<PIPE_M, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(cur);

                if (s + 1U < kSubsPerChunk) {
                    WaitSlot2<PIPE_M, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(nxt);
                    WaitSlot2<PIPE_M, PIPE_MTE1, EVENT_ID6, EVENT_ID7>(nxt);
                    LoadLeft64(a0S0[nxt * kA0S0Elems], a1Res0[(sAbs + 1U) * mFrac0 * kSubK], mFrac0);
                    LoadRight64Transposed(b0[nxt * kB0SlotElems], b1Cur[(s + 1U) * kB0SlotElems], kStripN);
                    SetSlot2<PIPE_MTE1, PIPE_M, EVENT_ID0, EVENT_ID1>(nxt);
                }

                if (valid1 > 0U) {
                    WaitSlot2<PIPE_MTE1, PIPE_M, EVENT_ID2, EVENT_ID3>(cur);
                    mad(reinterpret_cast<__cc__ half*>(c1.GetPhyAddr()),
                        reinterpret_cast<__ca__ half*>(a0S1[cur * kA0S1Elems].GetPhyAddr()),
                        reinterpret_cast<__cb__ half*>(b0[cur * kB0SlotElems].GetPhyAddr()), 0,
                        static_cast<uint16_t>(mFrac1), static_cast<uint16_t>(kSubK), static_cast<uint16_t>(kStripN), 0,
                        false, false, sAbs == 0U);
                    SetSlot2<PIPE_M, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(cur);
                }
                SetSlot2<PIPE_M, PIPE_MTE1, EVENT_ID6, EVENT_ID7>(cur);
            }

            SetSlot2<PIPE_MTE1, PIPE_MTE2, EVENT_ID4, EVENT_ID5>(bSlot);
        }

        // Drain L0C -> UB for sub0 (and sub1 if active), release cSlot immediately, overlap V/MTE3 with next Cube!
        SetSlot2<PIPE_M, PIPE_FIX, EVENT_ID6, EVENT_ID7>(cSlot);
        WaitSlot2<PIPE_M, PIPE_FIX, EVENT_ID6, EVENT_ID7>(cSlot);

        auto curH0 = (pSlot0 == 0U) ? hUb0 : hUb1;
        auto curE0 = (pSlot0 == 0U) ? eUb0 : eUb1;
        if (hBusy[pSlot0]) {
            WaitSlot2<PIPE_MTE3, PIPE_FIX, EVENT_ID2, EVENT_ID3>(pSlot0);
            hBusy[pSlot0] = false;
        }
        auto* hDst0 = reinterpret_cast<__ubuf__ half*>(curH0.GetPhyAddr());
        copy_matrix_cc_to_ub(hDst0, reinterpret_cast<__cc__ half*>(c0.GetPhyAddr()), geom0, conv0);
        SetSlot2<PIPE_FIX, PIPE_V, EVENT_ID2, EVENT_ID3>(pSlot0);

        if (toks1 > 0U) {
            auto curH1 = (pSlot1 == 0U) ? hUb0 : hUb1;
            if (hBusy[pSlot1]) {
                WaitSlot2<PIPE_MTE3, PIPE_FIX, EVENT_ID2, EVENT_ID3>(pSlot1);
                hBusy[pSlot1] = false;
            }
            auto* hDst1 = reinterpret_cast<__ubuf__ half*>(curH1.GetPhyAddr());
            copy_matrix_cc_to_ub(hDst1, reinterpret_cast<__cc__ half*>(c1.GetPhyAddr()), geom1, conv1);
            SetSlot2<PIPE_FIX, PIPE_V, EVENT_ID2, EVENT_ID3>(pSlot1);
        }

        SetSlot2<PIPE_FIX, PIPE_M, EVENT_ID6, EVENT_ID7>(cSlot);
        cBusy[cSlot] = true;

        // Sub 0: 64-lane Broadcast Add + 128 B/row GM writeback
        WaitSlot2<PIPE_MTE2, PIPE_V, EVENT_ID0, EVENT_ID1>(pSlot0);
        WaitSlot2<PIPE_FIX, PIPE_V, EVENT_ID2, EVENT_ID3>(pSlot0);
        AddTokenBroadcast64(curH0, curE0, toks0);
        SetSlot2<PIPE_V, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(pSlot0);
        eBusy[pSlot0] = true;
        SetSlot2<PIPE_V, PIPE_MTE3, EVENT_ID2, EVENT_ID3>(pSlot0);
        WaitSlot2<PIPE_V, PIPE_MTE3, EVENT_ID2, EVENT_ID3>(pSlot0);
        {
            const uint64_t outOff0 = static_cast<uint64_t>(outTokStart) * kResidual + n0;
            copy_ubuf_to_gm(const_cast<__gm__ half*>(embeddedGm[outOff0].GetPhyAddr()), hDst0, 0,
                            static_cast<uint16_t>(valid0), kStripBlocks, 0U, kStrideBlocks);
        }
        SetSlot2<PIPE_MTE3, PIPE_FIX, EVENT_ID2, EVENT_ID3>(pSlot0);
        hBusy[pSlot0] = true;
        ++subSeq;

        // Sub 1 (overlaps with Sub 0 MTE3!): 128-lane Broadcast Add + 256 B/row GM writeback
        if (toks1 > 0U) {
            auto curH1 = (pSlot1 == 0U) ? hUb0 : hUb1;
            auto curE1 = (pSlot1 == 0U) ? eUb0 : eUb1;
            auto* hDst1 = reinterpret_cast<__ubuf__ half*>(curH1.GetPhyAddr());
            WaitSlot2<PIPE_MTE2, PIPE_V, EVENT_ID0, EVENT_ID1>(pSlot1);
            WaitSlot2<PIPE_FIX, PIPE_V, EVENT_ID2, EVENT_ID3>(pSlot1);
            AddTokenBroadcast64(curH1, curE1, toks1);
            SetSlot2<PIPE_V, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(pSlot1);
            eBusy[pSlot1] = true;
            SetSlot2<PIPE_V, PIPE_MTE3, EVENT_ID2, EVENT_ID3>(pSlot1);
            WaitSlot2<PIPE_V, PIPE_MTE3, EVENT_ID2, EVENT_ID3>(pSlot1);
            const uint64_t outOff1 = static_cast<uint64_t>(outTokStart + kHToksHalf) * kResidual + n0;
            copy_ubuf_to_gm(const_cast<__gm__ half*>(embeddedGm[outOff1].GetPhyAddr()), hDst1, 0,
                            static_cast<uint16_t>(valid1), kStripBlocks, 0U, kStrideBlocks);
            SetSlot2<PIPE_MTE3, PIPE_FIX, EVENT_ID2, EVENT_ID3>(pSlot1);
            hBusy[pSlot1] = true;
            ++subSeq;
        }
    }

    if (cBusy[0]) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
    }
    if (cBusy[1]) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    }
    for (uint32_t sl = 0U; sl < 2U; ++sl) {
        if (eBusy[sl]) {
            WaitSlot2<PIPE_V, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(sl);
            eBusy[sl] = false;
        }
        if (hBusy[sl]) {
            WaitSlot2<PIPE_MTE3, PIPE_FIX, EVENT_ID2, EVENT_ID3>(sl);
            hBusy[sl] = false;
        }
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
    PipeBarrier<PIPE_MTE3>();
    PipeBarrier<PIPE_FIX>();
    set_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID7);
    wait_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID7);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
}
} // namespace

extern "C" __global__ __aicore__ void mtp_dual_rms_norm_matmul_local_lm(
    GM_ADDR residual, GM_ADDR embedding, GM_ADDR hiddenGain, GM_ADDR embeddingGain, GM_ADDR hiddenWeight,
    GM_ADDR tokenWeight, GM_ADDR lastLiveRow, GM_ADDR previousResidual, GM_ADDR shiftMode, GM_ADDR embeddedOut,
    GM_ADDR panelLastLiveOut, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    AscendC::InitSocState();
    REGISTER_TILING_DEFAULT(MtpDualRmsNormMatmulTiling);
    if ((GetBlockIdx() != 0U) || (residual == nullptr) || (embedding == nullptr) || (hiddenGain == nullptr) ||
        (embeddingGain == nullptr) || (hiddenWeight == nullptr) || (tokenWeight == nullptr) ||
        (embeddedOut == nullptr) || (panelLastLiveOut == nullptr)) {
        return;
    }
    GET_TILING_DATA(plan, tiling);
    if ((plan.totalRows == 0U) || (plan.panelRows == 0U) || (plan.rowOffset >= plan.totalRows) ||
        (plan.panelRows > plan.totalRows - plan.rowOffset)) {
        return;
    }

    // Set LOOP3_PARA once for all NZ2ND Fixpipe (cc_to_gm & cc_to_ub) -> 0 BAR.F!
    set_loop3_para(1ULL);

    LocalMemAllocator<Hardware::UB> ub;
    auto hidGainF32 = ub.Alloc<float>(kResidual);
    auto embGainF32 = ub.Alloc<float>(kHidden);
    auto liveUb = ub.Alloc<int32_t>(8U);
    auto workUb = ub.Alloc<half>(kWorkUbElems);

    uint32_t totalLiveRows = plan.totalRows;
    if ((plan.hasLastLiveRow != 0U) && (lastLiveRow != nullptr)) {
        const int32_t last = ReadScalarI32(lastLiveRow, liveUb);
        if ((last >= 0) && (static_cast<uint32_t>(last) < plan.totalRows)) {
            totalLiveRows = static_cast<uint32_t>(last) + 1U;
        }
    }

    int32_t mode = 0;
    if ((plan.hasShiftMode != 0U) && (shiftMode != nullptr)) {
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        mode = ReadScalarI32(shiftMode, liveUb);
    }

    // Exact P1-1 clamp matching MtpDualRmsNormLocalLM: prevents 1-row OOB read on embedding[globalRow + 1].
    if (mode == 1) {
        const uint32_t maxShiftedRows = (plan.totalRows > 0U) ? (plan.totalRows - 1U) : 0U;
        if (totalLiveRows > maxShiftedRows) {
            totalLiveRows = maxShiftedRows;
        }
    }

    const uint32_t rowOffset = plan.rowOffset;
    const uint32_t panelRows = plan.panelRows;
    uint32_t panelLive = 0U;
    if (totalLiveRows > rowOffset) {
        const uint32_t rem = totalLiveRows - rowOffset;
        panelLive = (rem < panelRows) ? rem : panelRows;
    }

    const int32_t pll = (panelLive > 0U) ? static_cast<int32_t>(panelLive - 1U) : 0;
    WriteScalarI32(panelLastLiveOut, pll, liveUb);

    auto embeddedGm = HalfTensor(embeddedOut, static_cast<uint64_t>(panelRows) * kResidual);
    if (panelLive == 0U) {
        Duplicate(workUb, static_cast<half>(0.0f), kResidual);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DataCopy(embeddedGm, workUb, kResidual);
        pipe_barrier(PIPE_MTE3);
        return;
    }

    // Precompute both gain+1.0f tables ONCE in even/odd deinterleaved layout into permanent UB buffers (40 KiB).
    DataCopy(workUb, HalfTensor(hiddenGain, kResidual), kResidual);
    DataCopy(workUb[kResidual], HalfTensor(embeddingGain, kHidden), kHidden);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    PrecomputeGainPlusOneDeinterleaved<kResidual>(hidGainF32, workUb);
    PrecomputeGainPlusOneDeinterleaved<kHidden>(embGainF32, workUb[kResidual]);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

    auto resGm = HalfTensor(residual, static_cast<uint64_t>(plan.totalRows) * kResidual);
    auto embGm = HalfTensor(embedding, static_cast<uint64_t>(plan.totalRows) * kHidden);
    auto wHidGm = HalfTensor(hiddenWeight, static_cast<uint64_t>(kN) * kK);
    auto wTokGm = HalfTensor(tokenWeight, static_cast<uint64_t>(kN) * kK);
    auto eWsGm = HalfTensor(workspace, static_cast<uint64_t>(kMSuper) * kN);
    const bool hasPrev = (plan.hasPreviousResidual != 0U) && (previousResidual != nullptr);
    GlobalTensor<half> prevResGm;
    if (hasPrev) {
        prevResGm = HalfTensor(previousResidual, kResidual);
    }

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    auto a1Res0 = l1.Alloc<TPosition::A1, half, kA0L1Elems>();
    auto a1Res1 = l1.Alloc<TPosition::A1, half, kA1L1Elems>();
    auto b1 = l1.Alloc<TPosition::B1, half, 2U * kBStripElems>();
    auto a0S0 = l0a.Alloc<TPosition::A2, half, 2U * kA0S0Elems>();
    auto a0S1 = l0a.Alloc<TPosition::A2, half, 2U * kA0S1Elems>();
    auto b0 = l0b.Alloc<TPosition::B2, half, 2U * kB0SlotElems>();
    auto l0cBuf = l0c.Alloc<TPosition::CO1, half, 2U * kCSlotElems>();

    const uint32_t embShift = (mode == 1) ? 1U : 0U;
    uint32_t batchIdx = 0U;
    uint32_t hSubIdx = 0U;

    for (uint32_t bBase = 0U; bBase < panelLive; bBase += kMSuper, ++batchIdx) {
        const uint32_t batchToks = MinU(kMSuper, panelLive - bBase);

        // ---- Phase A: Embedding RMSNorm (UB->L1 NZ) + E_proj -> E_ws[batchToks, 2048] ----
        const uint32_t eV0 = MinU(kTM0, batchToks);
        const uint32_t eF0 = AlignFracM(eV0);
        const uint32_t eV1 = (batchToks > kTM0) ? (batchToks - kTM0) : 0U;
        const uint32_t eF1 = (eV1 > 0U) ? AlignFracM(eV1) : 0U;

        if (batchIdx > 0U) {
            set_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID7);
            wait_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID7);
        }

        NormalizeEmbeddingToL1(embGm, embGainF32, workUb, a1Res0, a1Res1, rowOffset + bBase + embShift, batchToks,
                               plan.epsilon, eV0, eF0, eV1, eF1);

        RunMatmulToWorkspace(a1Res0, a1Res1, b1, a0S0, a0S1, b0, l0cBuf, wTokGm, eWsGm, eV0, eF0, eV1, eF1,
                             (batchIdx & 1U) != 0U);

        // ---- Phase B: 4 sub-batches of 56 tokens (224 H-rows): Residual RMSNorm + H_proj + Fused Add -> embedded ----
        for (uint32_t sbOff = 0U; sbOff < batchToks; sbOff += kHToks, ++hSubIdx) {
            const uint32_t subToks = MinU(kHToks, batchToks - sbOff);
            const uint32_t hRows = subToks * kStreams;
            const uint32_t hV0 = MinU(kTM0, hRows);
            const uint32_t hF0 = AlignFracM(hV0);
            const uint32_t hV1 = (hRows > kTM0) ? (hRows - kTM0) : 0U;
            const uint32_t hF1 = (hV1 > 0U) ? AlignFracM(hV1) : 0U;

            NormalizeResidualToL1(resGm, prevResGm, hasPrev, mode, hidGainF32, workUb, a1Res0, a1Res1,
                                  rowOffset + bBase + sbOff, subToks, plan.epsilon, hV0, hF0, hV1, hF1);

            RunMatmulFusedAddToGm(a1Res0, a1Res1, b1, a0S0, a0S1, b0, l0cBuf, workUb, wHidGm, eWsGm, embeddedGm, sbOff,
                                  bBase + sbOff, subToks, hV0, hF0, hV1, hF1, (hSubIdx & 1U) != 0U);
        }
    }

    PipeBarrier<PIPE_MTE3>();
    PipeBarrier<PIPE_FIX>();
}
