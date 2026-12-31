// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "kernel_operator.h"
#include "qwen4_hc_common.h"
#include "qwen4_ple_contract.h"
#include "qwen4_mega_contract.h"
#include "qwen4_gemv_m1_l1_burst.h"

namespace qwen4_mega_tail {
using namespace AscendC;
using namespace qwen4_ple;
using qwen4_hc::HalfTensor;
using qwen4_hc::Load;
using qwen4_hc::RefineInverse;
using qwen4_hc::RoundHalf;
using qwen4_hc::Sigmoid;
using qwen4_hc::Store;
namespace V = AscendC::MicroAPI;

constexpr uint32_t kMaxDecodeRows = 4U;
constexpr uint32_t kRingRows = kHistory + kMaxDecodeRows; // 13
constexpr uint32_t kLanes = 64U;
constexpr uint32_t kChunk = kStreamWidth;        // 2048
constexpr uint32_t kChunks = kChannels / kChunk; // 4
constexpr uint16_t kFullRowBlocks = static_cast<uint16_t>((kChannels * sizeof(half)) / 32U);
constexpr uint16_t kChunkBlocks = static_cast<uint16_t>((kChunk * sizeof(half)) / 32U);
constexpr uint16_t kChunkGap = static_cast<uint16_t>(((kChannels - kChunk) * sizeof(half)) / 32U);
constexpr float kPleGateScale = 0.02209708691207961f;

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SyncPipe()
{
    set_flag(Src, Dst, EVENT_ID0);
    wait_flag(Src, Dst, EVENT_ID0);
}

// Bit-exact match to PleDecodeFusedLocalLM per-stream RMS norm over 4 x 2048.
__aicore__ inline void NormalizeRmsInPlace4x2048(LocalTensor<half> local, LocalTensor<half> gain, float epsilon)
{
    auto* xBase = reinterpret_cast<__ubuf__ half*>(local.GetPhyAddr());
    auto* wBase = reinterpret_cast<__ubuf__ half*>(gain.GetPhyAddr());
    // Use UB scratch at 120 KiB (safe: RunPleInjectMega UB ends at 100 KiB) for lane-0 BRC broadcast
    LocalTensor<float> ubScalar(TPosition::VECCALC, 120U * 1024U, 16U);
    auto* scPtr = reinterpret_cast<__ubuf__ float*>(ubScalar.GetPhyAddr());
    __VEC_SCOPE__
    {
        auto full = V::CreateMask<float>();
        auto first = V::CreateMask<float, V::MaskPattern::VL1>();
        for (uint16_t s = 0U; s < static_cast<uint16_t>(kStreams); ++s) {
            auto* x = xBase + static_cast<uint32_t>(s) * kStreamWidth;
            auto* w = wBase + static_cast<uint32_t>(s) * kStreamWidth;
            V::RegTensor<float> sq0, sq1, mean, inverse, factor, ones;
            V::Duplicate(sq0, 0.0f, full);
            V::Duplicate(sq1, 0.0f, full);
            for (uint16_t col = 0U; col < static_cast<uint16_t>(kStreamWidth);
                 col += static_cast<uint16_t>(2U * kLanes)) {
                V::RegTensor<float> v0, v1;
                Load(v0, x + col, full);
                Load(v1, x + col + kLanes, full);
                V::MulAddDst(sq0, v0, v0, full);
                V::MulAddDst(sq1, v1, v1, full);
            }
            V::Add(sq0, sq0, sq1, full);
            V::ReduceSum(mean, sq0, full);
            V::Muls(mean, mean, 1.0f / static_cast<float>(kStreamWidth), first);
            V::Adds(mean, mean, epsilon, first);
            V::Duplicate(ones, 1.0f, first);
            RefineInverse(inverse, mean, ones, first);
            V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(scPtr, inverse, first);
            V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
            V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(factor, scPtr);
            for (uint16_t col = 0U; col < static_cast<uint16_t>(kStreamWidth);
                 col += static_cast<uint16_t>(2U * kLanes)) {
                V::RegTensor<float> v0, v1, w0, w1;
                Load(v0, x + col, full);
                Load(v1, x + col + kLanes, full);
                Load(w0, w + col, full);
                Load(w1, w + col + kLanes, full);
                V::Adds(w0, w0, 1.0f, full);
                V::Adds(w1, w1, 1.0f, full);
                V::Mul(v0, v0, factor, full);
                V::Mul(v1, v1, factor, full);
                V::Mul(v0, v0, w0, full);
                V::Mul(v1, v1, w1, full);
                Store(x + col, v0, full);
                Store(x + col + kLanes, v1, full);
            }
        }
    }
}

__aicore__ inline void PleStreamGateAll4(LocalTensor<half> keyNorm, LocalTensor<half> queryNorm,
                                         LocalTensor<half> valueRow, LocalTensor<half> gatedOut)
{
    auto* kAll = reinterpret_cast<__ubuf__ half*>(keyNorm.GetPhyAddr());
    auto* qAll = reinterpret_cast<__ubuf__ half*>(queryNorm.GetPhyAddr());
    auto* val = reinterpret_cast<__ubuf__ half*>(valueRow.GetPhyAddr());
    auto* dstAll = reinterpret_cast<__ubuf__ half*>(gatedOut.GetPhyAddr());
    LocalTensor<float> ubScalar(TPosition::VECCALC, 120U * 1024U, 16U);
    auto* scPtr = reinterpret_cast<__ubuf__ float*>(ubScalar.GetPhyAddr());
    __VEC_SCOPE__
    {
        auto all = V::CreateMask<float>();
        auto first = V::CreateMask<float, V::MaskPattern::VL1>();
        for (uint16_t s = 0U; s < static_cast<uint16_t>(kStreams); ++s) {
            const uint32_t sOff = static_cast<uint32_t>(s) * kStreamWidth;
            auto* k = kAll + sOff;
            auto* q = qAll + sOff;
            auto* dst = dstAll + sOff;
            V::RegTensor<float> a, b, sum, reduced, score;
            V::Duplicate(sum, 0.0f, all);
            for (uint16_t col = 0U; col < static_cast<uint16_t>(kStreamWidth); col += kLanes) {
                Load(a, k + col, all);
                Load(b, q + col, all);
                V::Mul(a, a, b, all);
                RoundHalf(a, all);
                V::Add(sum, sum, a, all);
            }
            V::ReduceSum(reduced, sum, all);
            RoundHalf(reduced, first);
            V::Muls(score, reduced, kPleGateScale, first);
            RoundHalf(score, first);
            V::RegTensor<float> magnitude, lower, negative, zero, signedRoot, probability, broadcast;
            V::Abs(magnitude, score, first);
            V::Duplicate(lower, 1.0e-6f, first);
            V::Max(magnitude, magnitude, lower, first);
            RoundHalf(magnitude, first);
            V::Sqrt(magnitude, magnitude, first);
            RoundHalf(magnitude, first);
            V::Muls(negative, magnitude, -1.0f, first);
            V::MaskReg negativeMask, zeroMask;
            V::CompareScalar<float, CMPMODE::LT>(negativeMask, score, 0.0f, first);
            V::CompareScalar<float, CMPMODE::EQ>(zeroMask, score, 0.0f, first);
            V::Select(signedRoot, negative, magnitude, negativeMask);
            V::Duplicate(zero, 0.0f, first);
            V::Select(signedRoot, zero, signedRoot, zeroMask);
            Sigmoid(probability, signedRoot, first);
            RoundHalf(probability, first);
            V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(scPtr, probability, first);
            V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
            V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(broadcast, scPtr);
            for (uint16_t col = 0U; col < static_cast<uint16_t>(kStreamWidth); col += kLanes) {
                Load(a, val + col, all);
                V::Mul(a, a, broadcast, all);
                Store(dst + col, a, all);
            }
        }
    }
}

__aicore__ inline void PleConvolveChunkFusedRes(LocalTensor<half> ringUb, LocalTensor<half> tapUb,
                                                LocalTensor<half> gatedUb, LocalTensor<half> resUb, uint32_t live)
{
    auto* ring = reinterpret_cast<__ubuf__ half*>(ringUb.GetPhyAddr());
    auto* weights = reinterpret_cast<__ubuf__ half*>(tapUb.GetPhyAddr());
    auto* gated = reinterpret_cast<__ubuf__ half*>(gatedUb.GetPhyAddr());
    auto* res = reinterpret_cast<__ubuf__ half*>(resUb.GetPhyAddr());
    const uint16_t liveRows = static_cast<uint16_t>(live);
    __VEC_SCOPE__
    {
        auto mask = V::CreateMask<float>();
        for (uint16_t row = 0U; row < liveRows; ++row) {
            const uint32_t r0 = static_cast<uint32_t>(row) * kChunk;
            const uint32_t r1 = static_cast<uint32_t>(row + kDilation) * kChunk;
            const uint32_t r2 = static_cast<uint32_t>(row + 2U * kDilation) * kChunk;
            const uint32_t r3 = static_cast<uint32_t>(row + 3U * kDilation) * kChunk;
            auto* gRow = gated + r0;
            auto* resRow = res + r0;
            for (uint16_t col = 0U; col < static_cast<uint16_t>(kChunk); col += kLanes) {
                V::RegTensor<float> sum, input, coeff, term, probability;
                Load(input, ring + r0 + col, mask);
                Load(coeff, weights + col, mask);
                V::Mul(sum, input, coeff, mask);

                Load(input, ring + r1 + col, mask);
                Load(coeff, weights + kChunk + col, mask);
                V::Mul(term, input, coeff, mask);
                V::Add(sum, sum, term, mask);

                Load(input, ring + r2 + col, mask);
                Load(coeff, weights + 2U * kChunk + col, mask);
                V::Mul(term, input, coeff, mask);
                V::Add(sum, sum, term, mask);

                Load(input, ring + r3 + col, mask);
                Load(coeff, weights + 3U * kChunk + col, mask);
                V::Mul(term, input, coeff, mask);
                V::Add(sum, sum, term, mask);

                RoundHalf(sum, mask);
                Sigmoid(probability, sum, mask);
                V::Mul(sum, sum, probability, mask);
                RoundHalf(sum, mask);
                Load(input, gRow + col, mask);
                V::Add(sum, sum, input, mask);
                RoundHalf(sum, mask);
                Load(input, resRow + col, mask);
                V::Add(sum, sum, input, mask);
                Store(gRow + col, sum, mask);
            }
        }
    }
}

// ============================================================================
// Part A: Layer 0->1 PLE Injection (in-place update of state_gm PLE history + h_wide)
// ============================================================================
__aicore__ __attribute__((noinline)) static void RunPleInjectMega(
    GM_ADDR hWideAddr, GM_ADDR pleEmbedAddr, GM_ADDR pleHistAddr, GM_ADDR keyGainAddr, GM_ADDR queryGainAddr,
    GM_ADDR convGainAddr, GM_ADDR tapsAddr, GM_ADDR pleKeyWAddr, GM_ADDR pleValWAddr, GM_ADDR pleKeyTmpAddr,
    GM_ADDR pleValTmpAddr, uint32_t liveTokens, float epsilon, bool doReplay = false, uint32_t committedSlot = 0U,
    bool useZn128 = false)
{
    if (liveTokens == 0U || liveTokens > kMaxDecodeRows) {
        return;
    }

    // Step 0 (ColdPle projections): ple_key = ple_embed @ W_key^T [live, 8192], ple_val = ple_embed @ W_val^T [live,
    // 2048]
    GM_ADDR keySrcAddr = hWideAddr;
    if (pleKeyWAddr != nullptr && pleKeyTmpAddr != nullptr) {
        if (useZn128) {
            qsa_mega::RunFp16GemvZn128Mega(pleEmbedAddr, pleKeyWAddr, pleKeyTmpAddr, liveTokens, kStreamWidth,
                                           kChannels);
        } else {
            qsa_mega::RunFp16GemvNkMega(pleEmbedAddr, pleKeyWAddr, pleKeyTmpAddr, liveTokens, kStreamWidth, kChannels);
        }
        keySrcAddr = pleKeyTmpAddr;
    }
    GM_ADDR valSrcAddr = pleEmbedAddr;
    if (pleValWAddr != nullptr && pleValTmpAddr != nullptr) {
        if (useZn128) {
            qsa_mega::RunFp16GemvZn128Mega(pleEmbedAddr, pleValWAddr, pleValTmpAddr, liveTokens, kStreamWidth,
                                           kStreamWidth);
        } else {
            qsa_mega::RunFp16GemvNkMega(pleEmbedAddr, pleValWAddr, pleValTmpAddr, liveTokens, kStreamWidth,
                                        kStreamWidth);
        }
        valSrcAddr = pleValTmpAddr;
    }

    LocalTensor<half> ringL1(TPosition::A1, 0U, kRingRows * kChannels);
    LocalTensor<half> gatedL1(TPosition::A1, kRingRows * kChannels * sizeof(half), kMaxDecodeRows * kChannels);
    LocalTensor<half> resL1(TPosition::A1, (kRingRows + kMaxDecodeRows) * kChannels * sizeof(half),
                            kMaxDecodeRows * kChannels);
    LocalTensor<half> tapsL1(TPosition::A1, (kRingRows + 2U * kMaxDecodeRows) * kChannels * sizeof(half),
                             kTaps * kChannels);

    LocalTensor<half> ubKey(TPosition::VECCALC, 0U, kChannels);
    LocalTensor<half> ubQuery(TPosition::VECCALC, kChannels * sizeof(half), kChannels);
    LocalTensor<half> ubKeyGain(TPosition::VECCALC, 2U * kChannels * sizeof(half), kChannels);
    LocalTensor<half> ubQueryGain(TPosition::VECCALC, 3U * kChannels * sizeof(half), kChannels);
    LocalTensor<half> ubConvGain(TPosition::VECCALC, 4U * kChannels * sizeof(half), kChannels);
    LocalTensor<half> ubGated(TPosition::VECCALC, 5U * kChannels * sizeof(half), kChannels);
    LocalTensor<half> ubVal(TPosition::VECCALC, 6U * kChannels * sizeof(half), kStreamWidth);

    const uint32_t safeSlot = (committedSlot < kMaxDecodeRows) ? committedSlot : (kMaxDecodeRows - 1U);
    GM_ADDR pleCkptBase = reinterpret_cast<GM_ADDR>(reinterpret_cast<uint64_t>(pleHistAddr) +
                                                    (qwen4_mega::kStPleCkptBaseOff - qwen4_mega::kStPleHistOff));
    GM_ADDR histReadAddr = doReplay ? reinterpret_cast<GM_ADDR>(reinterpret_cast<uint64_t>(pleCkptBase) +
                                                                static_cast<uint64_t>(safeSlot) *
                                                                    qwen4_mega::kStPleCkptSlotBytes) :
                                      pleHistAddr;

    auto hWideGm = HalfTensor(hWideAddr, static_cast<uint64_t>(liveTokens) * kChannels);
    auto pleKeyGm = HalfTensor(keySrcAddr, static_cast<uint64_t>(liveTokens) * kChannels);
    auto valGm = HalfTensor(valSrcAddr, static_cast<uint64_t>(liveTokens) * kStreamWidth);
    auto histGm = HalfTensor(histReadAddr, static_cast<uint64_t>(kHistory) * kChannels);
    auto keyGainGm = HalfTensor(keyGainAddr, kChannels);
    auto queryGainGm = HalfTensor(queryGainAddr, kChannels);
    auto convGainGm = HalfTensor(convGainAddr, kChannels);
    auto tapsGm = HalfTensor(tapsAddr, static_cast<uint64_t>(kTaps) * kChannels);

    // Load history (2D 9x512 blocks, avoids 1D 4095-block HW limit!) -> ringL1, hWide -> resL1, taps -> tapsL1
    DataCopy(ringL1[0], histGm[0], DataCopyParams{static_cast<uint16_t>(kHistory), kFullRowBlocks, 0U, 0U});
    DataCopy(resL1[0], hWideGm[0], DataCopyParams{static_cast<uint16_t>(liveTokens), kFullRowBlocks, 0U, 0U});
    DataCopy(tapsL1[0], tapsGm[0], DataCopyParams{static_cast<uint16_t>(kTaps), kFullRowBlocks, 0U, 0U});
    DataCopy(ubKeyGain, keyGainGm, kChannels);
    DataCopy(ubQueryGain, queryGainGm, kChannels);
    DataCopy(ubConvGain, convGainGm, kChannels);
    SyncPipe<PIPE_MTE2, PIPE_V>();
    SyncPipe<PIPE_MTE2, PIPE_MTE1>();

    for (uint32_t r = 0U; r < liveTokens; ++r) {
        DataCopy(ubKey, pleKeyGm[static_cast<uint64_t>(r) * kChannels], kChannels);
        DataCopy(ubQuery, hWideGm[static_cast<uint64_t>(r) * kChannels], kChannels);
        DataCopy(ubVal, valGm[static_cast<uint64_t>(r) * kStreamWidth], kStreamWidth);
        SyncPipe<PIPE_MTE2, PIPE_V>();
        NormalizeRmsInPlace4x2048(ubKey, ubKeyGain, epsilon);
        NormalizeRmsInPlace4x2048(ubQuery, ubQueryGain, epsilon);
        PipeBarrier<PIPE_V>();
        PleStreamGateAll4(ubKey, ubQuery, ubVal, ubGated);
        SyncPipe<PIPE_V, PIPE_MTE3>();
        DataCopy(gatedL1[r * kChannels], ubGated, kChannels);
        SyncPipe<PIPE_MTE3, PIPE_V>();
        // Match PleDecodeFusedLocalLM: convNorm runs on ubGated (NOT h_wide!) -> ringL1[kHistory + r]
        NormalizeRmsInPlace4x2048(ubGated, ubConvGain, epsilon);
        SyncPipe<PIPE_V, PIPE_MTE3>();
        DataCopy(ringL1[(kHistory + r) * kChannels], ubGated, kChannels);
        SyncPipe<PIPE_MTE3, PIPE_V>();
        if (r + 1U < liveTokens) {
            SyncPipe<PIPE_V, PIPE_MTE2>();
        }
    }
    SyncPipe<PIPE_V, PIPE_MTE1>();
    SyncPipe<PIPE_MTE3, PIPE_MTE1>();

    // Write all 4 exact MTP3 PLE history checkpoints in 3-row (48 KiB) double-buffered bursts (12 vs 36!)
    constexpr uint32_t kBurstRows = 3U;
    constexpr uint32_t kBurstElems = kBurstRows * kChannels; // 24,576 halfs = 48 KiB
    LocalTensor<half> ubTmp0(TPosition::VECCALC, 0U, kBurstElems);
    LocalTensor<half> ubTmp1(TPosition::VECCALC, kBurstElems * sizeof(half), kBurstElems);
    set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID1);
    uint32_t cStep = 0U;
    for (uint32_t s = 0U; s < liveTokens; ++s) {
        GM_ADDR slotDst = reinterpret_cast<GM_ADDR>(reinterpret_cast<uint64_t>(pleCkptBase) +
                                                    static_cast<uint64_t>(s) * qwen4_mega::kStPleCkptSlotBytes);
        auto ckptSlotGm = HalfTensor(slotDst, static_cast<uint64_t>(kHistory) * kChannels);
        for (uint32_t h = 0U; h < kHistory; h += kBurstRows, ++cStep) {
            const uint32_t slot = cStep & 1U;
            auto& buf = (slot == 0U) ? ubTmp0 : ubTmp1;
            if (slot == 0U) {
                wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
            } else {
                wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID1);
            }
            DataCopy(buf, ringL1[(s + 1U + h) * kChannels], kBurstElems);
            if (slot == 0U) {
                set_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID0);
            } else {
                set_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID1);
                wait_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID1);
            }
            DataCopy(ckptSlotGm[static_cast<uint64_t>(h) * kChannels], buf, kBurstElems);
            if (slot == 0U) {
                set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
            } else {
                set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID1);
            }
        }
    }
    wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID1);

    // Stage 2: 4-chunk dilated conv1d + residual add -> hWideGm
    LocalTensor<half> ubTapC(TPosition::VECCALC, 0U, kTaps * kChunk);
    LocalTensor<half> ubRingC(TPosition::VECCALC, kTaps * kChunk * sizeof(half), kRingRows * kChunk);
    LocalTensor<half> ubGatedC(TPosition::VECCALC, (kTaps + kRingRows) * kChunk * sizeof(half),
                               kMaxDecodeRows * kChunk);
    LocalTensor<half> ubResC(TPosition::VECCALC, (kTaps + kRingRows + kMaxDecodeRows) * kChunk * sizeof(half),
                             kMaxDecodeRows * kChunk);

    const DataCopyParams gatherRing{static_cast<uint16_t>(kHistory + liveTokens), kChunkBlocks, kChunkGap, 0U};
    const DataCopyParams gatherTaps{static_cast<uint16_t>(kTaps), kChunkBlocks, kChunkGap, 0U};
    const DataCopyParams gatherRows{static_cast<uint16_t>(liveTokens), kChunkBlocks, kChunkGap, 0U};
    const DataCopyParams scatterOut{static_cast<uint16_t>(liveTokens), kChunkBlocks, 0U, kChunkGap};

    for (uint32_t c = 0U; c < kChunks; ++c) {
        const uint32_t colOff = c * kChunk;
        DataCopy(ubTapC, tapsL1[colOff], gatherTaps);
        DataCopy(ubRingC, ringL1[colOff], gatherRing);
        DataCopy(ubGatedC, gatedL1[colOff], gatherRows);
        DataCopy(ubResC, resL1[colOff], gatherRows);
        SyncPipe<PIPE_MTE1, PIPE_V>();
        PleConvolveChunkFusedRes(ubRingC, ubTapC, ubGatedC, ubResC, liveTokens);
        SyncPipe<PIPE_V, PIPE_MTE3>();
        DataCopy(hWideGm[colOff], ubGatedC, scatterOut);
        SyncPipe<PIPE_MTE3, PIPE_MTE1>();
    }
    PipeBarrier<PIPE_ALL>();
}

// ============================================================================
// Part B: Final RMSNorm (2048) + Dynamic A8 Quant (writes x_a8[m, 2048] + x_scale[m])
// ============================================================================
constexpr V::CastTrait kF32ToI16 = {V::RegLayout::ZERO, V::SatMode::NO_SAT, V::MaskMergeMode::ZEROING,
                                    RoundMode::CAST_RINT};
constexpr V::CastTrait kI16ToF16 = {V::RegLayout::ZERO, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING,
                                    RoundMode::CAST_ROUND};
constexpr V::CastTrait kF16ToI8 = {V::RegLayout::ZERO, V::SatMode::SAT, V::MaskMergeMode::ZEROING,
                                   RoundMode::CAST_TRUNC};

__aicore__ __attribute__((noinline)) static void RunFinalRmsNormQuantMega(GM_ADDR xMixedAddr, GM_ADDR finalGainAddr,
                                                                          GM_ADDR xA8OutAddr, GM_ADDR xScaleOutAddr,
                                                                          uint32_t m, float epsilon)
{
    constexpr uint32_t kH = qwen4_mega::kHiddenSize; // 2048

    LocalTensor<half> ubX(TPosition::VECCALC, 0U, kMaxDecodeRows * kH);           // 16 KiB
    LocalTensor<half> ubGain(TPosition::VECCALC, 16384U, kH);                     // 4 KiB
    LocalTensor<float> ubNorm(TPosition::VECCALC, 20480U, kH);                    // 8 KiB
    LocalTensor<half> ubHalfTmp(TPosition::VECCALC, 28672U, kH);                  // 4 KiB
    LocalTensor<int8_t> ubCodes(TPosition::VECCALC, 32768U, kMaxDecodeRows * kH); // 8 KiB
    LocalTensor<float> ubScales(TPosition::VECCALC, 40960U, 16U);                 // 64 B
    LocalTensor<float> ubScalarTmp(TPosition::VECCALC, 41024U, 16U);              // 64 B

    auto xGm = HalfTensor(xMixedAddr, static_cast<uint64_t>(m) * kH);
    auto gainGm = HalfTensor(finalGainAddr, kH);
    GlobalTensor<int8_t> a8Gm;
    GlobalTensor<float> scGm;
    a8Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(xA8OutAddr), static_cast<uint64_t>(m) * kH);
    scGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xScaleOutAddr), m);

    DataCopy(ubX, xGm, m * kH);
    DataCopy(ubGain, gainGm, kH);
    SyncPipe<PIPE_MTE2, PIPE_V>();

    auto* xBase = reinterpret_cast<__ubuf__ half*>(ubX.GetPhyAddr());
    auto* gBase = reinterpret_cast<__ubuf__ half*>(ubGain.GetPhyAddr());
    auto* normPtr = reinterpret_cast<__ubuf__ float*>(ubNorm.GetPhyAddr());
    auto* scPtr = reinterpret_cast<__ubuf__ float*>(ubScales.GetPhyAddr());
    auto* tmpScPtr = reinterpret_cast<__ubuf__ float*>(ubScalarTmp.GetPhyAddr());

    // dav-l300 real-silicon safe: use DIST_BRC_B32 for lane-0 broadcast + standard AscendC::Cast for f32->f16->i8!
    for (uint32_t r = 0U; r < m; ++r) {
        __VEC_SCOPE__
        {
            auto full = V::CreateMask<float>();
            auto first = V::CreateMask<float, V::MaskPattern::VL1>();
            auto* x = xBase + r * kH;
            V::RegTensor<float> sq0, sq1, mean, inverse, factor, ones, maxVec, reduced, stepVec;
            V::Duplicate(sq0, 0.0f, full);
            V::Duplicate(sq1, 0.0f, full);
            for (uint16_t col = 0U; col < static_cast<uint16_t>(kH); col += static_cast<uint16_t>(2U * kLanes)) {
                V::RegTensor<float> v0, v1;
                Load(v0, x + col, full);
                Load(v1, x + col + kLanes, full);
                V::MulAddDst(sq0, v0, v0, full);
                V::MulAddDst(sq1, v1, v1, full);
            }
            V::Add(sq0, sq0, sq1, full);
            V::ReduceSum(mean, sq0, full);
            V::Muls(mean, mean, 1.0f / static_cast<float>(kH), first);
            V::Adds(mean, mean, epsilon, first);
            V::Duplicate(ones, 1.0f, first);
            RefineInverse(inverse, mean, ones, first);
            V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(tmpScPtr, inverse, first);
            V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
            V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(factor, tmpScPtr);

            V::Duplicate(maxVec, 0.0f, full);
            for (uint16_t col = 0U; col < static_cast<uint16_t>(kH); col += static_cast<uint16_t>(kLanes)) {
                V::RegTensor<float> v, w, a;
                Load(v, x + col, full);
                Load(w, gBase + col, full);
                V::Adds(w, w, 1.0f, full);
                V::Mul(v, v, factor, full);
                V::Mul(v, v, w, full);
                RoundHalf(v, full);
                V::DataCopy(normPtr + col, v, full);
                V::Abs(a, v, full);
                V::Max(maxVec, maxVec, a, full);
            }
            V::ReduceMax(reduced, maxVec, full);
            V::Muls(reduced, reduced, 1.0f / 127.0f, first);
            V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(scPtr + r, reduced, first);
            V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
            V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(stepVec, scPtr + r);
            V::Maxs(stepVec, stepVec, 1e-30f, full);

            for (uint16_t col = 0U; col < static_cast<uint16_t>(kH); col += static_cast<uint16_t>(kLanes)) {
                V::RegTensor<float> v;
                V::DataCopy(v, normPtr + col);
                V::Div(v, v, stepVec, full);
                V::Mins(v, v, 127.0f, full);
                V::Maxs(v, v, -127.0f, full);
                V::DataCopy(normPtr + col, v, full);
            }
        }
        PipeBarrier<PIPE_V>();
        AscendC::Cast(ubHalfTmp, ubNorm, RoundMode::CAST_RINT, kH);
        PipeBarrier<PIPE_V>();
        AscendC::Cast(ubCodes[r * kH], ubHalfTmp, RoundMode::CAST_RINT, kH);
        PipeBarrier<PIPE_V>();
    }
    SyncPipe<PIPE_V, PIPE_MTE3>();
    DataCopy(a8Gm, ubCodes, m * kH);
    DataCopyPad(scGm, ubScales, DataCopyExtParams{1U, static_cast<uint32_t>(m * sizeof(float)), 0U, 0U, 0U});
    PipeBarrier<PIPE_ALL>();
}

// ============================================================================
// Part C: GemvW4a8 TK=1 Contiguous Interleaved LM-Head (96.67 GB/s) + In-Kernel Top-1 Argmax
//   - Streams vocabSize (e.g. 248320) in 2048-col chunks using exact gemv_m1_burst TK=1 ring.
//   - Zero 2 MiB logits writeback to GM: writes only compact argmax[4] + maxLogit[4] into y_out!
// ============================================================================
__aicore__ inline void ScaleAndChunkMaxVec(LocalTensor<float> accRow, LocalTensor<float> maxOut, float x1s16,
                                           uint32_t chunkN)
{
    auto* acc = reinterpret_cast<__ubuf__ float*>(accRow.GetPhyAddr());
    auto* dst = reinterpret_cast<__ubuf__ float*>(maxOut.GetPhyAddr());
    const uint16_t n16 = static_cast<uint16_t>(chunkN);
    __VEC_SCOPE__
    {
        auto all = V::CreateMask<float>();
        auto first = V::CreateMask<float, V::MaskPattern::VL1>();
        V::RegTensor<float> bestVec;
        V::Duplicate(bestVec, -1.0e30f, all);
        for (uint16_t i = 0U; i < n16; i += 64U) {
            V::RegTensor<float> v;
            V::DataCopy(v, acc + i);
            V::Muls(v, v, x1s16, all);
            V::DataCopy(acc + i, v, all);
            V::Max(bestVec, bestVec, v, all);
        }
        V::RegTensor<float> red;
        V::ReduceMax(red, bestVec, all);
        V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(dst, red, first);
    }
}

__aicore__ __attribute__((noinline)) static void RunLmHeadTk1ArgmaxMega(GM_ADDR xA8Addr, GM_ADDR lmPackedAddr,
                                                                        GM_ADDR xScaleAddr, GM_ADDR yOutAddr,
                                                                        uint32_t m, uint32_t k, uint32_t vocabSize)
{
    using namespace gemv_m1_burst;
    if (!CanUseMultiRowContiguousBurst(m, k, vocabSize, GROUP_K)) {
        return;
    }

    GlobalTensor<int8_t> x1Gm, packedGm;
    GlobalTensor<float> x1ScaleGm;
    x1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(xA8Addr), static_cast<uint64_t>(m) * k);
    packedGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(lmPackedAddr));
    x1ScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xScaleAddr), m);

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    LocalMemAllocator<Hardware::UB> ub;

    // Identical 864 KiB L1 layout to GemvW4a8 TK=1 (96.67 GB/s interleaved 132 KiB slabs)
    auto bL1 = l1.Alloc<TPosition::B1, int8_t, RING_SLOTS * PACK_CHUNK_BYTES>();
    auto sDiv16 = l1.Alloc<TPosition::B1, uint64_t, TILE_N>();
    auto outL1 = l1.Alloc<TPosition::A1, half, 2U * 4U * MAX_CHUNK_N>();
    auto aL1 = bL1[0];

    auto aL0 = l0a.Alloc<TPosition::A2, int8_t, A_FRAC_M * 4096U>();
    auto bL0 = l0b.Alloc<TPosition::B2, int8_t, 3U * (GROUP_K * TILE_N / 2U)>();
    auto cL0 = l0c.Alloc<TPosition::CO1, int32_t, 2U * A_FRAC_M * TILE_N>();

    auto accUb = ub.Alloc<float>(4U * MAX_CHUNK_N);         // 32 KiB
    auto partialUb = ub.Alloc<half>(2U * 4U * MAX_CHUNK_N); // 32 KiB
    auto scaleUb = ub.Alloc<half>(2U * MAX_CHUNK_N);        // 8 KiB
    auto x1ScaleUb = ub.Alloc<float>(16U);                  // 64 B
    auto chunkMaxUb = ub.Alloc<float>(16U);                 // 64 B
    auto argmaxOutUb = ub.Alloc<int32_t>(16U);              // 64 B
    auto maxLogitOutUb = ub.Alloc<float>(16U);              // 64 B

    // 0. Reset SOC / Fixpipe SPRs & Init sDiv16 (1/16.0f)
    AscendC::InitSocState();
    set_nd_para(1ULL);
    set_loop3_para(1ULL);
    auto u32 = accUb.ReinterpretCast<uint32_t>();
    auto u64 = accUb.ReinterpretCast<uint64_t>();
    for (uint32_t i = 0; i < TILE_N; ++i) {
        u32.SetValue(2U * i, 0x3D800000U);
        u32.SetValue(2U * i + 1U, 0U);
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID7);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID7);
    DataCopy(sDiv16, u64, DataCopyParams{1, 64, 0, 0});
    PipeBarrier<PIPE_ALL>();

    // 1. Load x1[m, k] -> aL1 -> aL0
    DataCopyExtParams x1sP{1, static_cast<uint32_t>(m * sizeof(float)), 0, 0, 0};
    DataCopyPad(x1ScaleUb, x1ScaleGm[0], x1sP, DataCopyPadExtParams<float>());
    SetFlag<HardEvent::MTE2_S>(EVENT_ID7);
    Nd2NzParams nd2nz{};
    nd2nz.ndNum = 1;
    nd2nz.nValue = static_cast<uint16_t>(m);
    nd2nz.dValue = static_cast<uint16_t>(k);
    nd2nz.srcDValue = static_cast<uint16_t>(k);
    nd2nz.dstNzC0Stride = static_cast<uint16_t>(A_FRAC_M);
    nd2nz.dstNzNStride = 1;
    DataCopy(aL1, x1Gm[0], nd2nz);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID7);
    float x1s16[4];
    float bestVal[4];
    int32_t bestTok[4];
    for (uint32_t r = 0; r < 4U; ++r) {
        x1s16[r] = (r < m) ? (x1ScaleUb.GetValue(r) * 16.0f) : 0.0f;
        bestVal[r] = -1.0e30f;
        bestTok[r] = 0;
    }
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
    LoadData2DParams loadA{};
    loadA.repeatTimes = static_cast<uint8_t>(k / A_FRAC_K);
    loadA.srcStride = 1;
    LoadData(aL0[0], aL1[0], loadA);
    SetFlag<HardEvent::MTE1_M>(EVENT_ID7);
    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
    WaitFlag<HardEvent::MTE1_M>(EVENT_ID7);
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);

    const uint32_t totalGroups = k / GROUP_K;
    const uint32_t totalChunks = (vocabSize + MAX_CHUNK_N - 1U) / MAX_CHUNK_N;
    const uint32_t totalUnits = totalChunks * totalGroups;
    auto bL1Half = bL1.ReinterpretCast<half>();

    LoadData2DParams loadB32{};
    loadB32.repeatTimes = static_cast<uint8_t>(2U * T_ACT);
    loadB32.srcStride = 1;

    SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
    SetFlag<HardEvent::FIX_M>(EVENT_ID2);
    SetFlag<HardEvent::FIX_M>(EVENT_ID3);

    const uint32_t preN = totalUnits < (RING_SLOTS - 1U) ? totalUnits : (RING_SLOTS - 1U);
    for (uint32_t u = 0; u < preN; ++u) {
        IssuePackedUnit(bL1, packedGm, u, totalGroups, vocabSize);
    }
    if (totalUnits >= RING_SLOTS) {
        SetRingEv<HardEvent::MTE1_MTE2>(RING_SLOTS - 1U);
    }

    for (uint32_t cIdx = 0; cIdx < totalChunks; ++cIdx) {
        const uint32_t nBase = cIdx * MAX_CHUNK_N;
        const uint32_t chunkN = (vocabSize - nBase) < MAX_CHUNK_N ? (vocabSize - nBase) : MAX_CHUNK_N;
        const uint32_t nTiles = chunkN / TILE_N;
        const uint32_t wBytes = chunkN * 64U;
        const DataCopyParams l12ubAllRows{1, static_cast<uint16_t>(m * chunkN * sizeof(half) / 32U), 0, 0};
        const DataCopyParams l12ubScales{1, static_cast<uint16_t>(chunkN * sizeof(half) / 32U), 0, 0};

        FixpipeParamsV220 fixParams{};
        fixParams.mSize = static_cast<uint16_t>(m);
        fixParams.nSize = static_cast<uint16_t>(TILE_N);
        fixParams.srcStride = static_cast<uint16_t>(A_FRAC_M);
        fixParams.dstStride = static_cast<uint32_t>(chunkN);
        fixParams.ndNum = 1;
        fixParams.quantPre = QuantMode_t::VDEQF16;

        for (uint32_t g = 0; g < totalGroups; ++g) {
            const uint32_t uIdx = cIdx * totalGroups + g;
            const uint32_t ring = uIdx % RING_SLOTS;
            const uint32_t outSlot = uIdx & 1U;
            const event_t outEv = (outSlot == 0U) ? EVENT_ID0 : EVENT_ID1;

            if (uIdx + (RING_SLOTS - 1U) < totalUnits) {
                const uint32_t pfIdx = uIdx + (RING_SLOTS - 1U);
                const uint32_t pfRing = pfIdx % RING_SLOTS;
                WaitRingEv<HardEvent::MTE1_MTE2>(pfRing);
                IssuePackedUnit(bL1, packedGm, pfIdx, totalGroups, vocabSize);
            }

            WaitRingEv<HardEvent::MTE2_MTE1>(ring);
            if (uIdx >= 2U) {
                WaitFlag<HardEvent::MTE1_FIX>(outEv);
            }

            const uint32_t aOff = g * GROUP_K * A_FRAC_M;
            const uint32_t bBase = ring * PACK_CHUNK_BYTES;
            const uint32_t outL1Base = outSlot * 4U * MAX_CHUNK_N;

            SweepTiles256Contiguous(aL0, bL1, bL0, cL0, sDiv16, outL1, aOff, bBase, outL1Base, nTiles, loadB32,
                                    fixParams);

            if (uIdx >= 2U) {
                WaitFlag<HardEvent::V_MTE1>(outEv);
            }
            DataCopy(scaleUb[outSlot * MAX_CHUNK_N], bL1Half[(bBase + wBytes) / 2U], l12ubScales);

            if (uIdx + RING_SLOTS < totalUnits) {
                SetRingEv<HardEvent::MTE1_MTE2>(ring);
            }
            SetFlag<HardEvent::FIX_MTE1>(outEv);

            if (g >= 1U) {
                FoldGroupOutMultiRowScaled(accUb, partialUb, scaleUb, outL1, uIdx - 1U, totalUnits, g - 1U, m, chunkN,
                                           l12ubAllRows);
            }
        }
        FoldGroupOutMultiRowScaled(accUb, partialUb, scaleUb, outL1, cIdx * totalGroups + totalGroups - 1U, totalUnits,
                                   totalGroups - 1U, m, chunkN, l12ubAllRows);

        // In-kernel Streaming Top-1 Argmax (1 single V->S barrier per chunk for all m rows!)
        PipeBarrier<PIPE_V>();
        for (uint32_t r = 0U; r < m; ++r) {
            ScaleAndChunkMaxVec(accUb[r * MAX_CHUNK_N], chunkMaxUb[r], x1s16[r], chunkN);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID7);
        WaitFlag<HardEvent::V_S>(EVENT_ID7);
        for (uint32_t r = 0U; r < m; ++r) {
            const float cMax = chunkMaxUb.GetValue(r);
            if (cMax > bestVal[r]) {
                const uint32_t rowBase = r * MAX_CHUNK_N;
                for (uint32_t j = 0U; j < chunkN; ++j) {
                    const float v = accUb.GetValue(rowBase + j);
                    if (v > bestVal[r]) {
                        bestVal[r] = v;
                        bestTok[r] = static_cast<int32_t>(nBase + j);
                    }
                }
            }
        }
    }

    WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID3);

    for (uint32_t r = 0U; r < 4U; ++r) {
        argmaxOutUb.SetValue(r, bestTok[r]);
        maxLogitOutUb.SetValue(r, bestVal[r]);
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID7);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID7);

    GlobalTensor<int32_t> yTokGm;
    GlobalTensor<float> yLogitGm;
    yTokGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(yOutAddr + qwen4_mega::kYOutArgmaxTokOff), 4U);
    yLogitGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yOutAddr + qwen4_mega::kYOutArgmaxLogitOff), 4U);
    DataCopyPad(yTokGm, argmaxOutUb, DataCopyExtParams{1U, 16U, 0U, 0U, 0U});
    DataCopyPad(yLogitGm, maxLogitOutUb, DataCopyExtParams{1U, 16U, 0U, 0U, 0U});
    PipeBarrier<PIPE_ALL>();
}

// ============================================================================
// Tier-B2 Zero-Copy LM-Head (TK=0 separated FRACTAL_Z + uint64 scale) + Streaming Top-1 Argmax
// Directly consumes da6bea98 weight_0.weight lm_head (-250.1 MiB delta RAM!).
// ============================================================================
__aicore__ __attribute__((noinline)) static void RunLmHeadTk0ArgmaxMega(GM_ADDR xA8Addr, GM_ADDR lmWeightAddr,
                                                                        GM_ADDR lmScaleAddr, GM_ADDR xScaleAddr,
                                                                        GM_ADDR yOutAddr, uint32_t m, uint32_t k,
                                                                        uint32_t vocabSize)
{
    using namespace gemv_m1_burst;
    if (!CanUseMultiRowContiguousBurst(m, k, vocabSize, GROUP_K)) {
        return;
    }

    GlobalTensor<int8_t> x1Gm, x2Gm;
    GlobalTensor<int64_t> x2ScaleGm;
    GlobalTensor<float> x1ScaleGm;
    x1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(xA8Addr), static_cast<uint64_t>(m) * k);
    x2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(lmWeightAddr));
    x2ScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(lmScaleAddr));
    x1ScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xScaleAddr), m);

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    LocalMemAllocator<Hardware::UB> ub;

    // L1: 96K sL1 + 32K outL1 + 768K bL1 (aliases aL1 in prologue) = 896 KiB <= 1024 KiB
    auto sL1 = l1.Alloc<TPosition::A1, int64_t, RING_SLOTS * MAX_CHUNK_N>();
    auto outL1 = l1.Alloc<TPosition::C1, half, 2U * 4U * MAX_CHUNK_N>();
    auto bL1 = l1.Alloc<TPosition::B1, int8_t, RING_SLOTS * SLAB_BYTES>();
    auto aL1 = bL1;

    auto aL0 = l0a.Alloc<TPosition::A2, int8_t, A_FRAC_M * 4096U>();
    auto bL0 = l0b.Alloc<TPosition::B2, int8_t, 3U * (GROUP_K * TILE_N / 2U)>();
    auto cL0 = l0c.Alloc<TPosition::CO1, int32_t, 2U * A_FRAC_M * TILE_N>();

    auto accUb = ub.Alloc<float>(4U * MAX_CHUNK_N);         // 32 KiB
    auto partialUb = ub.Alloc<half>(2U * 4U * MAX_CHUNK_N); // 32 KiB
    auto x1ScaleUb = ub.Alloc<float>(16U);                  // 64 B
    auto chunkMaxUb = ub.Alloc<float>(16U);                 // 64 B
    auto argmaxOutUb = ub.Alloc<int32_t>(16U);              // 64 B
    auto maxLogitOutUb = ub.Alloc<float>(16U);              // 64 B

    AscendC::InitSocState();
    set_nd_para(1ULL);
    set_loop3_para(1ULL);

    // 1. Load x1[m, k] -> aL1 -> aL0
    DataCopyExtParams x1sP{1, static_cast<uint32_t>(m * sizeof(float)), 0, 0, 0};
    DataCopyPad(x1ScaleUb, x1ScaleGm[0], x1sP, DataCopyPadExtParams<float>());
    SetFlag<HardEvent::MTE2_S>(EVENT_ID7);
    Nd2NzParams nd2nz{};
    nd2nz.ndNum = 1;
    nd2nz.nValue = static_cast<uint16_t>(m);
    nd2nz.dValue = static_cast<uint16_t>(k);
    nd2nz.srcDValue = static_cast<uint16_t>(k);
    nd2nz.dstNzC0Stride = static_cast<uint16_t>(A_FRAC_M);
    nd2nz.dstNzNStride = 1;
    DataCopy(aL1, x1Gm[0], nd2nz);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID7);
    float x1s[4];
    float bestVal[4];
    int32_t bestTok[4];
    for (uint32_t r = 0; r < 4U; ++r) {
        x1s[r] = (r < m) ? x1ScaleUb.GetValue(r) : 0.0f;
        bestVal[r] = -1.0e30f;
        bestTok[r] = 0;
    }
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
    LoadData2DParams loadA{};
    loadA.repeatTimes = static_cast<uint8_t>(k / A_FRAC_K);
    loadA.srcStride = 1;
    LoadData(aL0[0], aL1[0], loadA);
    SetFlag<HardEvent::MTE1_M>(EVENT_ID7);
    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
    WaitFlag<HardEvent::MTE1_M>(EVENT_ID7);
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);

    const uint32_t totalGroups = k / GROUP_K;
    const uint32_t totalChunks = (vocabSize + MAX_CHUNK_N - 1U) / MAX_CHUNK_N;
    const uint32_t totalUnits = totalChunks * totalGroups;
    const uint64_t fullRowBytes = static_cast<uint64_t>(vocabSize / B_FRAC_N) * B_FRAC_BYTES;
    auto sU64 = sL1.ReinterpretCast<uint64_t>();

    LoadData2DParams loadB{};
    loadB.repeatTimes = static_cast<uint8_t>(T_ACT);
    loadB.srcStride = 1;

    SetFlag<HardEvent::FIX_MTE1>(EVENT_ID2);
    SetFlag<HardEvent::FIX_MTE1>(EVENT_ID3);
    SetFlag<HardEvent::FIX_M>(EVENT_ID2);
    SetFlag<HardEvent::FIX_M>(EVENT_ID3);

    uint32_t issuedUnits = 0;
    const uint32_t initUnits = totalUnits < RING_SLOTS ? totalUnits : RING_SLOTS;
    for (uint32_t u = 0; u < initUnits; ++u) {
        IssueGroupUnit(bL1, sL1, x2Gm, x2ScaleGm, u, totalGroups, vocabSize, fullRowBytes);
        ++issuedUnits;
    }

    for (uint32_t cIdx = 0; cIdx < totalChunks; ++cIdx) {
        const uint32_t nBase = cIdx * MAX_CHUNK_N;
        const uint32_t chunkN = (vocabSize - nBase) < MAX_CHUNK_N ? (vocabSize - nBase) : MAX_CHUNK_N;
        const uint32_t nTiles = chunkN / TILE_N;
        const uint32_t stripeBytes = (chunkN / B_FRAC_N) * B_FRAC_BYTES;
        const DataCopyParams l12ubAllRows{1, static_cast<uint16_t>(m * chunkN * sizeof(half) / 32U), 0, 0};

        FixpipeParamsV220 fixParams{};
        fixParams.mSize = static_cast<uint16_t>(m);
        fixParams.nSize = static_cast<uint16_t>(TILE_N);
        fixParams.srcStride = static_cast<uint16_t>(A_FRAC_M);
        fixParams.dstStride = static_cast<uint32_t>(chunkN);
        fixParams.ndNum = 1;
        fixParams.quantPre = QuantMode_t::VDEQF16;

        for (uint32_t g = 0; g < totalGroups; ++g) {
            const uint32_t uIdx = cIdx * totalGroups + g;
            const uint32_t ring = uIdx % RING_SLOTS;
            const uint32_t outSlot = uIdx & 1U;
            const event_t outEv = (outSlot == 0U) ? EVENT_ID0 : EVENT_ID1;

            WaitRingEv<HardEvent::MTE2_MTE1>(ring);
            WaitRingEv<HardEvent::MTE2_FIX>(ring);
            if (uIdx >= 2U) {
                WaitFlag<HardEvent::MTE1_FIX>(outEv);
            }

            const uint32_t aOff = g * GROUP_K * A_FRAC_M;
            const uint32_t baseA = ring * SLAB_BYTES;
            const uint32_t baseB = baseA + stripeBytes;
            const uint32_t sCurBase = ring * MAX_CHUNK_N;
            const uint32_t outL1Base = outSlot * 4U * MAX_CHUNK_N;

            SweepTiles256(aL0, bL1, bL0, cL0, sU64, outL1, aOff, baseA, baseB, sCurBase, outL1Base, nTiles, loadB,
                          fixParams);

            SetFlag<HardEvent::FIX_MTE1>(outEv);
            if (uIdx + RING_SLOTS < totalUnits) {
                SetRingEv<HardEvent::MTE1_MTE2>(ring);
                SetRingEv<HardEvent::FIX_MTE2>(ring);
                WaitRingEv<HardEvent::MTE1_MTE2>(ring);
                WaitRingEv<HardEvent::FIX_MTE2>(ring);
                IssueGroupUnit(bL1, sL1, x2Gm, x2ScaleGm, issuedUnits, totalGroups, vocabSize, fullRowBytes);
                ++issuedUnits;
            }

            if (g >= 1U) {
                FoldGroupOutMultiRow(accUb, partialUb, outL1, uIdx - 1U, totalUnits, g - 1U, m, chunkN, l12ubAllRows);
            }
        }
        FoldGroupOutMultiRow(accUb, partialUb, outL1, cIdx * totalGroups + totalGroups - 1U, totalUnits,
                             totalGroups - 1U, m, chunkN, l12ubAllRows);

        PipeBarrier<PIPE_V>();
        for (uint32_t r = 0U; r < m; ++r) {
            ScaleAndChunkMaxVec(accUb[r * MAX_CHUNK_N], chunkMaxUb[r], x1s[r], chunkN);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID7);
        WaitFlag<HardEvent::V_S>(EVENT_ID7);
        for (uint32_t r = 0U; r < m; ++r) {
            const float cMax = chunkMaxUb.GetValue(r);
            if (cMax > bestVal[r]) {
                const uint32_t rowBase = r * MAX_CHUNK_N;
                for (uint32_t j = 0U; j < chunkN; ++j) {
                    const float v = accUb.GetValue(rowBase + j);
                    if (v > bestVal[r]) {
                        bestVal[r] = v;
                        bestTok[r] = static_cast<int32_t>(nBase + j);
                    }
                }
            }
        }
    }

    WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID2);
    WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID3);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID3);

    for (uint32_t r = 0U; r < 4U; ++r) {
        argmaxOutUb.SetValue(r, bestTok[r]);
        maxLogitOutUb.SetValue(r, bestVal[r]);
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID7);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID7);

    GlobalTensor<int32_t> yTokGm;
    GlobalTensor<float> yLogitGm;
    yTokGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(yOutAddr + qwen4_mega::kYOutArgmaxTokOff), 4U);
    yLogitGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yOutAddr + qwen4_mega::kYOutArgmaxLogitOff), 4U);
    DataCopyPad(yTokGm, argmaxOutUb, DataCopyExtParams{1U, 16U, 0U, 0U, 0U});
    DataCopyPad(yLogitGm, maxLogitOutUb, DataCopyExtParams{1U, 16U, 0U, 0U, 0U});
    PipeBarrier<PIPE_ALL>();
}

} // namespace qwen4_mega_tail
