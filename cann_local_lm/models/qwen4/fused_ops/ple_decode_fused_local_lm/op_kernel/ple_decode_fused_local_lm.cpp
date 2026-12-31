// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "ple_decode_fused_tiling.h"
#include "qwen4_hc_common.h"
#include "qwen4_ple_contract.h"

namespace {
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
constexpr uint32_t kChunk = kStreamWidth;                                                          // 2048
constexpr uint32_t kChunks = kChannels / kChunk;                                                   // 4
constexpr uint16_t kFullRowBlocks = static_cast<uint16_t>((kChannels * sizeof(half)) / 32U);       // 512
constexpr uint16_t kChunkBlocks = static_cast<uint16_t>((kChunk * sizeof(half)) / 32U);            // 128
constexpr uint16_t kChunkGap = static_cast<uint16_t>(((kChannels - kChunk) * sizeof(half)) / 32U); // 384
constexpr float kGateScale = 0.02209708691207961f;

// L1 budget: ring(208K) + gated(64K) + res(64K) + taps(64K) = 400 KiB <= 1024 KiB
constexpr uint32_t kL1TotalHalfs = (kRingRows + kMaxDecodeRows + kMaxDecodeRows + kTaps) * kChannels;
static_assert(kL1TotalHalfs * sizeof(half) <= 1024U * 1024U, "L1 capacity exceeded");

// UB budget: 100 KiB <= 128 KiB (shared across Stage 1 and Stage 2)
constexpr uint32_t kUbArenaHalfs = 51200U; // 100 KiB
static_assert(kUbArenaHalfs * sizeof(half) <= 128U * 1024U, "UB capacity exceeded");
static_assert((6U * kChannels + kStreamWidth) == kUbArenaHalfs);
static_assert((kTaps + kRingRows + kMaxDecodeRows + kMaxDecodeRows) * kChunk == kUbArenaHalfs);

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SyncPipe()
{
    set_flag(Src, Dst, EVENT_ID0);
    wait_flag(Src, Dst, EVENT_ID0);
}

// Bit-exact match to MhcRmsNormLocalLM: 4 independent per-stream RMS norms over kStreamWidth=2048
// (2-accumulator sq0/sq1 + RefineInverse + (gain + 1.0f)).
__aicore__ inline void NormalizeRmsInPlace(LocalTensor<half> local, LocalTensor<half> gain, float epsilon)
{
    auto* xBase = reinterpret_cast<__ubuf__ half*>(local.GetPhyAddr());
    auto* wBase = reinterpret_cast<__ubuf__ half*>(gain.GetPhyAddr());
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
            V::Duplicate(factor, inverse, full);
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

// Bit-exact match to PleStreamGateLocalLM across all 4 streams into gatedOut[8192].
__aicore__ inline void StreamGateAll4(LocalTensor<half> keyNorm, LocalTensor<half> queryNorm,
                                      LocalTensor<half> valueRow, LocalTensor<half> gatedOut)
{
    auto* kAll = reinterpret_cast<__ubuf__ half*>(keyNorm.GetPhyAddr());
    auto* qAll = reinterpret_cast<__ubuf__ half*>(queryNorm.GetPhyAddr());
    auto* val = reinterpret_cast<__ubuf__ half*>(valueRow.GetPhyAddr());
    auto* dstAll = reinterpret_cast<__ubuf__ half*>(gatedOut.GetPhyAddr());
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
            V::Muls(score, reduced, kGateScale, first);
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
            V::Duplicate(broadcast, probability, all);
            for (uint16_t col = 0U; col < static_cast<uint16_t>(kStreamWidth); col += kLanes) {
                Load(a, val + col, all);
                V::Mul(a, a, broadcast, all);
                Store(dst + col, a, all);
            }
        }
    }
}

// Bit-exact match to PleDilatedConv1dLocalLM (+ optional FP16-rounded residual Add).
template <bool FuseResidual>
__aicore__ inline void ConvolveChunk(LocalTensor<half> ringUb, LocalTensor<half> tapUb, LocalTensor<half> gatedUb,
                                     LocalTensor<half> resUb, uint32_t live)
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
                if constexpr (FuseResidual) {
                    RoundHalf(sum, mask);
                    Load(input, resRow + col, mask);
                    V::Add(sum, sum, input, mask);
                }
                Store(gRow + col, sum, mask);
            }
        }
    }
}
} // namespace

extern "C" __global__ __aicore__ void ple_decode_fused_local_lm(GM_ADDR key, GM_ADDR value, GM_ADDR residual,
                                                                GM_ADDR keyGain, GM_ADDR queryGain, GM_ADDR convGain,
                                                                GM_ADDR taps, GM_ADDR history, GM_ADDR extent,
                                                                GM_ADDR output, GM_ADDR historyCheckpoints,
                                                                GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::InitSocState();
    REGISTER_TILING_DEFAULT(PleDecodeFusedTiling);
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);
    if ((plan.rows == 0U) || (plan.rows > kMaxDecodeRows) || (key == nullptr) || (value == nullptr) ||
        (residual == nullptr) || (keyGain == nullptr) || (queryGain == nullptr) || (convGain == nullptr) ||
        (taps == nullptr) || (history == nullptr) || (extent == nullptr) || (output == nullptr) ||
        (historyCheckpoints == nullptr)) {
        return;
    }

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::UB> ub;
    auto ringL1 = l1.Alloc<TPosition::A1, half, kRingRows * kChannels>();
    auto gatedL1 = l1.Alloc<TPosition::A1, half, kMaxDecodeRows * kChannels>();
    auto resL1 = l1.Alloc<TPosition::A1, half, kMaxDecodeRows * kChannels>();
    auto tapsL1 = l1.Alloc<TPosition::A1, half, kTaps * kChannels>();
    auto ubArena = ub.Alloc<TPosition::VECCALC, half, kUbArenaHalfs>();

    auto keyGm = HalfTensor(key, static_cast<uint64_t>(plan.rows) * kChannels);
    auto valGm = HalfTensor(value, static_cast<uint64_t>(plan.rows) * kStreamWidth);
    auto resGm = HalfTensor(residual, static_cast<uint64_t>(plan.rows) * kChannels);
    auto keyGainGm = HalfTensor(keyGain, kChannels);
    auto queryGainGm = HalfTensor(queryGain, kChannels);
    auto convGainGm = HalfTensor(convGain, kChannels);
    auto tapsGm = HalfTensor(taps, static_cast<uint64_t>(kTaps) * kChannels);
    auto histGm = HalfTensor(history, static_cast<uint64_t>(kHistory) * kChannels);
    auto outGm = HalfTensor(output, static_cast<uint64_t>(plan.rows) * kChannels);
    auto ckptGm = HalfTensor(historyCheckpoints, static_cast<uint64_t>(5U) * kHistory * kChannels);

    // Read live row count from extent[extentLen == 2 ? 1 : 0] and prefetch history[9, 8192] + taps[4, 8192] into L1.
    const uint32_t extLen = (plan.extentLen == 2U) ? 2U : 1U;
    GlobalTensor<int32_t> extGm;
    extGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(extent), extLen);
    auto extUb = ubArena.ReinterpretCast<int32_t>();
    const DataCopyExtParams wordParams{1U, static_cast<uint32_t>(extLen * sizeof(int32_t)), 0U, 0U, 0U};
    const DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0};
    DataCopyPad(extUb, extGm, wordParams, padParams);
    SyncPipe<PIPE_MTE2, PIPE_S>();
    const int32_t count = (extLen == 2U) ? extUb.GetValue(1) : extUb.GetValue(0);
    const uint32_t live = ((count >= 0) && (static_cast<uint32_t>(count) <= plan.rows)) ? static_cast<uint32_t>(count) :
                                                                                          0U;
    const bool fuseRes = (plan.fuseResidual != 0U);

    // Prefetch history (144 KiB) + taps (64 KiB) directly into L1 while Stage 1 computes norms & gate.
    DataCopy(ringL1[0], histGm[0], DataCopyParams{static_cast<uint16_t>(kHistory), kFullRowBlocks, 0U, 0U});
    if (live > 0U) {
        DataCopy(tapsL1[0], tapsGm[0], DataCopyParams{static_cast<uint16_t>(kTaps), kFullRowBlocks, 0U, 0U});
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);

    // Stage 1: Per-row KeyNorm + QueryNorm + StreamGate + ConvNorm -> gatedL1, ringL1[9..9+live), resL1.
    if (live > 0U) {
        auto keyGainUb = ubArena[0];
        auto queryGainUb = ubArena[kChannels];
        auto convGainUb = ubArena[2U * kChannels];
        auto kBuf = ubArena[3U * kChannels];
        auto qBuf = ubArena[4U * kChannels];
        auto gatedBuf = ubArena[5U * kChannels];
        auto vBuf = ubArena[6U * kChannels];

        SyncPipe<PIPE_S, PIPE_MTE2>();
        DataCopy(keyGainUb, keyGainGm, kChannels);
        DataCopy(queryGainUb, queryGainGm, kChannels);
        DataCopy(convGainUb, convGainGm, kChannels);

        for (uint32_t row = 0U; row < live; ++row) {
            const uint64_t rowOff = static_cast<uint64_t>(row) * kChannels;
            DataCopy(kBuf, keyGm[rowOff], kChannels);
            DataCopy(qBuf, resGm[rowOff], kChannels);
            DataCopy(vBuf, valGm[static_cast<uint64_t>(row) * kStreamWidth], kStreamWidth);
            SyncPipe<PIPE_MTE2, PIPE_V>();
            if (fuseRes) {
                SyncPipe<PIPE_MTE2, PIPE_MTE3>();
                DataCopy(resL1[row * kChannels], qBuf, kChannels);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
            }
            NormalizeRmsInPlace(kBuf, keyGainUb, plan.epsilon);
            if (fuseRes) {
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
            }
            NormalizeRmsInPlace(qBuf, queryGainUb, plan.epsilon);
            PipeBarrier<PIPE_V>();
            StreamGateAll4(kBuf, qBuf, vBuf, gatedBuf);
            SyncPipe<PIPE_V, PIPE_MTE3>();
            DataCopy(gatedL1[row * kChannels], gatedBuf, kChannels);
            SyncPipe<PIPE_MTE3, PIPE_V>();
            NormalizeRmsInPlace(gatedBuf, convGainUb, plan.epsilon);
            SyncPipe<PIPE_V, PIPE_MTE3>();
            DataCopy(ringL1[(kHistory + row) * kChannels], gatedBuf, kChannels);
            SyncPipe<PIPE_MTE3, PIPE_V>();
            if (row + 1U < live) {
                SyncPipe<PIPE_V, PIPE_MTE2>();
            }
        }
        if (fuseRes && (live < plan.rows)) {
            SyncPipe<PIPE_V, PIPE_MTE2>();
            for (uint32_t row = live; row < plan.rows; ++row) {
                const uint64_t rowOff = static_cast<uint64_t>(row) * kChannels;
                DataCopy(qBuf, resGm[rowOff], kChannels);
                SyncPipe<PIPE_MTE2, PIPE_MTE3>();
                DataCopy(outGm[rowOff], qBuf, kChannels);
                SyncPipe<PIPE_MTE3, PIPE_MTE2>();
            }
        }
        SyncPipe<PIPE_V, PIPE_MTE1>();
        SyncPipe<PIPE_MTE3, PIPE_MTE1>();
    } else if (fuseRes) {
        auto qBuf = ubArena[4U * kChannels];
        SyncPipe<PIPE_S, PIPE_MTE2>();
        for (uint32_t row = 0U; row < plan.rows; ++row) {
            const uint64_t rowOff = static_cast<uint64_t>(row) * kChannels;
            DataCopy(qBuf, resGm[rowOff], kChannels);
            SyncPipe<PIPE_MTE2, PIPE_MTE3>();
            DataCopy(outGm[rowOff], qBuf, kChannels);
            SyncPipe<PIPE_MTE3, PIPE_MTE2>();
        }
        SyncPipe<PIPE_MTE3, PIPE_MTE1>();
    } else {
        SyncPipe<PIPE_S, PIPE_MTE1>();
    }

    // Stage 2: 4 chunks of 2048 channels — dilated conv1d + optional residual add + 5 contiguous checkpoints.
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    auto tapUb = ubArena[0];
    auto ringUb = ubArena[kTaps * kChunk];
    auto gatedUb = ubArena[(kTaps + kRingRows) * kChunk];
    auto resUb = ubArena[(kTaps + kRingRows + kMaxDecodeRows) * kChunk];
    const uint16_t activeRingRows = static_cast<uint16_t>(kHistory + live);

    for (uint32_t c = 0U; c < kChunks; ++c) {
        const uint32_t col = c * kChunk;
        DataCopy(ringUb, ringL1[col], DataCopyParams{activeRingRows, kChunkBlocks, kChunkGap, 0U});
        if (live > 0U) {
            DataCopy(tapUb, tapsL1[col], DataCopyParams{static_cast<uint16_t>(kTaps), kChunkBlocks, kChunkGap, 0U});
            DataCopy(gatedUb, gatedL1[col], DataCopyParams{static_cast<uint16_t>(live), kChunkBlocks, kChunkGap, 0U});
            if (fuseRes) {
                DataCopy(resUb, resL1[col], DataCopyParams{static_cast<uint16_t>(live), kChunkBlocks, kChunkGap, 0U});
            }
            SyncPipe<PIPE_MTE1, PIPE_V>();
            if (fuseRes) {
                ConvolveChunk<true>(ringUb, tapUb, gatedUb, resUb, live);
            } else {
                ConvolveChunk<false>(ringUb, tapUb, gatedUb, resUb, live);
            }
            SyncPipe<PIPE_V, PIPE_MTE3>();
            DataCopy(outGm[col], gatedUb, DataCopyParams{static_cast<uint16_t>(live), kChunkBlocks, 0U, kChunkGap});
        } else {
            SyncPipe<PIPE_MTE1, PIPE_MTE3>();
        }
        for (uint32_t slot = 0U; slot < 5U; ++slot) {
            const uint32_t prefix = ((slot == 4U) || (slot > live)) ? live : slot;
            const uint64_t ckptOff = static_cast<uint64_t>(slot) * kHistory * kChannels + col;
            DataCopy(ckptGm[ckptOff], ringUb[prefix * kChunk],
                     DataCopyParams{static_cast<uint16_t>(kHistory), kChunkBlocks, 0U, kChunkGap});
        }
        if (c + 1U < kChunks) {
            SyncPipe<PIPE_MTE3, PIPE_MTE1>();
        }
    }
    PipeBarrier<PIPE_MTE3>();
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
}
