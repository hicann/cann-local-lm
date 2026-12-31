// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "kernel_operator.h"
#include "qwen4_expert_ranges.h"
#include "qwen4_moe_q3k_tiling.h"
#include "g16_q3k_pipeline.h"

namespace {
using namespace AscendC;
using namespace q3k_g16;

constexpr uint32_t kExpertCapacity = 256;
constexpr uint32_t kRouteCapacity = 64;
constexpr uint32_t kExpertBatch = 4;
constexpr uint32_t kBatch = kExpertBatch;
constexpr uint32_t kTileElements = kExpertBatch * 2048U;
constexpr uint32_t kGateK = 2048;
constexpr uint32_t kGateN = 1024;
constexpr uint32_t kHidden = 512;
constexpr uint32_t kDownK = 512;
constexpr uint32_t kDownN = 2048;

#include "local_gate_quant.h"

template <uint32_t N, uint32_t kNumSB, int Mode, int GateMode, int DownMode, bool IsGate>
__aicore__ inline void ReleaseAndPrefetchSlot(LocalTensor<uint8_t> bank, const GlobalTensor<uint8_t>& wLo,
                                              const GlobalTensor<uint8_t>& wHi, const GlobalTensor<uint8_t>& scales,
                                              const GlobalTensor<half>& super, const GlobalTensor<uint8_t>& gLoGm,
                                              const GlobalTensor<uint8_t>& gHiGm, const GlobalTensor<uint8_t>& gScGm,
                                              const GlobalTensor<half>& gSupGm, const GlobalTensor<uint8_t>& dLoGm,
                                              const GlobalTensor<uint8_t>& dHiGm, const GlobalTensor<uint8_t>& dScGm,
                                              const GlobalTensor<half>& dSupGm, uint32_t expert, uint32_t superShift,
                                              uint32_t gateSuperShift, uint32_t downSuperShift, bool hasNextExpert,
                                              uint32_t nextExpert, uint32_t doneSb, uint32_t doneSlot)
{
    constexpr uint32_t kGateSB = (kGateK / kCubeK) / kSuperBlocks;
    constexpr uint32_t kDownSB = (kDownK / kCubeK) / kSuperBlocks;
    SetRingEv<PIPE_MTE1, PIPE_MTE2>(doneSlot);
    WaitRingEv<PIPE_MTE1, PIPE_MTE2>(doneSlot);
    const uint32_t nextSb = doneSb + kDepth;
    if (nextSb < kNumSB) {
        QueueK256<N, Mode>(bank, wLo, wHi, scales, super, doneSlot, expert, nextSb, kNumSB, superShift);
    } else if constexpr (IsGate) {
        const uint32_t extra = nextSb - kNumSB;
        if (extra < kDownSB) {
            QueueK256<kDownN, DownMode>(bank, dLoGm, dHiGm, dScGm, dSupGm, doneSlot, expert, extra, kDownSB,
                                        downSuperShift);
        } else if (hasNextExpert && (extra - kDownSB) < kGateSB) {
            QueueK256<kGateN, GateMode>(bank, gLoGm, gHiGm, gScGm, gSupGm, doneSlot, nextExpert, extra - kDownSB,
                                        kGateSB, gateSuperShift);
        }
    } else {
        if constexpr (GateMode != 2) {
            if (hasNextExpert) {
                const uint32_t nextGateSb = doneSb + 1U;
                if (nextGateSb < kGateSB) {
                    QueueK256<kGateN, GateMode>(bank, gLoGm, gHiGm, gScGm, gSupGm, doneSlot, nextExpert, nextGateSb,
                                                kGateSB, gateSuperShift);
                }
            }
        }
    }
}

template <uint32_t N, uint32_t K, int Mode, int GateMode, int DownMode, bool IsGate>
__aicore__ inline uint32_t RunProjectionFlat(
    LocalTensor<int8_t> a1, LocalTensor<int8_t> a2, LocalTensor<uint8_t> bank, LocalTensor<uint8_t> unpackedB1,
    LocalTensor<int8_t> b2, LocalTensor<int32_t> cL0, LocalTensor<int32_t> dotUb, LocalTensor<float> sumsUb,
    LocalTensor<uint8_t> unpackIn, LocalTensor<uint8_t> unpackHiIn, LocalTensor<uint8_t> unpackOut,
    LocalTensor<uint8_t> scalesUb, LocalTensor<half> superUb, LocalTensor<uint8_t> workUb8K, LocalTensor<float> sxAll,
    const GlobalTensor<uint8_t>& wLo, const GlobalTensor<uint8_t>& wHi, const GlobalTensor<uint8_t>& scales,
    const GlobalTensor<half>& super, const GlobalTensor<uint8_t>& gLoGm, const GlobalTensor<uint8_t>& gHiGm,
    const GlobalTensor<uint8_t>& gScGm, const GlobalTensor<half>& gSupGm, const GlobalTensor<uint8_t>& dLoGm,
    const GlobalTensor<uint8_t>& dHiGm, const GlobalTensor<uint8_t>& dScGm, const GlobalTensor<half>& dSupGm,
    uint32_t expert, uint32_t batch, uint32_t superShift, uint32_t gateSuperShift, uint32_t downSuperShift,
    uint32_t startSlot, bool hasNextExpert, uint32_t nextExpert, bool pendingDownOut)
{
    constexpr uint32_t kBlocks = K / kCubeK;
    constexpr uint32_t kNumSB = kBlocks / kSuperBlocks;         // 8 for Gate (2048), 2 for Down (512)
    constexpr uint32_t kNumChunks = N / kChunkN;                // 2 for Gate (1024), 4 for Down (2048)
    constexpr uint32_t kTotalSteps = kSuperBlocks * kNumChunks; // 8 for Gate, 16 for Down
    constexpr uint32_t kAllSteps = kNumSB * kTotalSteps;        // 64 for Gate, 32 for Down
    constexpr uint32_t kGateSB = (kGateK / kCubeK) / kSuperBlocks;
    constexpr uint32_t kDownSB = (kDownK / kCubeK) / kSuperBlocks;
    constexpr uint32_t loBytes1 = (N / kFractalN) * 256U;
    constexpr uint32_t hiBytes1 = (Mode == 1) ? ((N / kFractalN) * 128U) : 0U;
    constexpr uint32_t scBytes1 = kSubPerCube * N;
    constexpr uint32_t loBytes4 = kSuperBlocks * loBytes1;
    constexpr uint32_t hiBytes4 = kSuperBlocks * hiBytes1;
    constexpr uint32_t scBytes4 = kSuperBlocks * scBytes1;
    constexpr uint32_t supElems = (Mode == 0) ? (2U * N) : N;
    const uint32_t mFix = batch * kSubPerCube;

    auto b2Slot0 = b2;
    auto b2Slot1 = b2[kS4TileBytes];
    auto cSlot0 = cL0;
    auto cSlot1 = cL0[kDotTile];
    const bool dbDot = (batch <= 2U);
    const uint32_t dotTileStride = dbDot ? (kDotTile / 2U) : kDotTile;

    LoadData2DParams loadA{};
    loadA.repeatTimes = 2;
    loadA.srcStride = 1;
    LoadData2DParams loadB{};
    loadB.repeatTimes = kFractalsPerTile;
    loadB.srcStride = 1;

    // Double-buffered unpackIn (0 extra UB: reuses freed workUb8K & upper 4 KiB of superUb in W3 mode!)
    auto unpackIn0 = unpackIn;
    auto unpackIn1 = workUb8K;
    auto unpackHiIn0 = unpackHiIn;
    auto unpackHiIn1 = superUb[2048U].ReinterpretCast<uint8_t>();

    // Single Prologue for gStep = 0 + async prefetch of gStep = 1 into unpackIn1
    uint32_t curSlot = startSlot;
    auto curSbL1 = bank[curSlot * kSlotBytes];
    WaitRingEv<PIPE_MTE2, PIPE_MTE1>(curSlot);
    DataCopy(unpackIn0, curSbL1, kW2ChunkBytes);
    if constexpr (Mode == 1) {
        DataCopy(unpackHiIn0, curSbL1[loBytes4], kW3HiChunkBytes);
    }
    SyncPipe<PIPE_MTE1, PIPE_V>();
    // Ensure prior PrepackActivationsG16 PIPE_V reads of workUb finished before MTE1 writes unpackIn1 (workUb8K)!
    set_flag(PIPE_V, PIPE_MTE1, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID2);
    // Fire gStep = 1 MTE1(L1->UB) in parallel with gStep = 0 Unpack!
    DataCopy(unpackIn1, curSbL1[kW2ChunkBytes], kW2ChunkBytes);
    if constexpr (Mode == 1) {
        DataCopy(unpackHiIn1, curSbL1[loBytes4 + kW3HiChunkBytes], kW3HiChunkBytes);
    }
    SetEv45<PIPE_MTE1, PIPE_V>(1U);

    if constexpr (Mode == 0) {
        UnpackChunkW2(unpackOut, unpackIn0);
    } else {
        UnpackChunkW3(unpackOut, unpackIn0, unpackHiIn0);
    }
    SetEv45<PIPE_V, PIPE_MTE1>(0U);
    SyncPipe<PIPE_V, PIPE_MTE3>();
    DataCopy(unpackedB1, unpackOut, kS4ChunkBytes);
    set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID3);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);

    // Zero-drain, zero-wait 5-pipe overlapped flat loop across all K=256 super-blocks:
    // MTE1(unpackIn[gStep+2]) + MTE3(unpackedB1[gStep+1]) + M/FIX(gStep) + V(Accumulate[gStep]) ALL overlap!
    for (uint32_t gStep = 0U; gStep < kAllSteps; ++gStep) {
        const uint32_t sb = gStep / kTotalSteps;
        const uint32_t stepInSb = gStep & (kTotalSteps - 1U);
        const uint32_t subK = stepInSb / kNumChunks;
        const uint32_t ch = stepInSb & (kNumChunks - 1U);
        const uint32_t k64 = gStep / kNumChunks;
        const uint32_t curDot = dbDot ? (gStep & 1U) : 0U;
        auto curB1 = unpackedB1[(gStep & 1U) * kS4ChunkBytes];
        auto dot0 = dotUb[curDot * kDotTile];
        auto dot1 = dotUb[curDot * kDotTile + dotTileStride];

        if (gStep > 0U) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        }
        if (ch == 0U) {
            if (gStep > 0U) {
                wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID3);
            }
            LoadData(a2, a1[k64 * kA1CubeBytes], loadA);
            DataCopy(scalesUb, curSbL1[loBytes4 + hiBytes4 + subK * scBytes1], scBytes1);
            if (superShift == 2U) {
                if (subK == 0U) {
                    DataCopy(superUb, curSbL1[loBytes4 + hiBytes4 + scBytes4].ReinterpretCast<half>(), supElems);
                }
            } else {
                const uint32_t supSub = subK >> superShift;
                DataCopy(
                    superUb,
                    curSbL1[loBytes4 + hiBytes4 + scBytes4 + supSub * supElems * sizeof(half)].ReinterpretCast<half>(),
                    supElems);
            }
            set_flag(PIPE_MTE1, PIPE_V, EVENT_ID2);
        }

        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID3);
        LoadData(b2Slot0, curB1.ReinterpretCast<int8_t>(), loadB);
        SetEv67<PIPE_MTE1, PIPE_M>(0U);
        LoadData(b2Slot1, curB1[kS4TileBytes].ReinterpretCast<int8_t>(), loadB);
        SetEv67<PIPE_MTE1, PIPE_M>(1U);

        if (gStep > 0U) {
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
        }
        WaitEv67<PIPE_MTE1, PIPE_M>(0U);
        mad_s8s4(
            reinterpret_cast<__cc__ int32_t*>(cSlot0.GetPhyAddr()), reinterpret_cast<__ca__ int8_t*>(a2.GetPhyAddr()),
            reinterpret_cast<__cb__ void*>(b2Slot0.GetPhyAddr()), 0, kCubeM, kCubeK, kTileN, 0, false, false, true);
        SetEv45<PIPE_M, PIPE_FIX>(0U);

        WaitEv67<PIPE_MTE1, PIPE_M>(1U);
        mad_s8s4(
            reinterpret_cast<__cc__ int32_t*>(cSlot1.GetPhyAddr()), reinterpret_cast<__ca__ int8_t*>(a2.GetPhyAddr()),
            reinterpret_cast<__cb__ void*>(b2Slot1.GetPhyAddr()), 0, kCubeM, kCubeK, kTileN, 0, false, false, true);
        SetEv45<PIPE_M, PIPE_FIX>(1U);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);

        if (gStep == 0U && pendingDownOut) {
            wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID6);
        }
        if (dbDot) {
            if (gStep >= 2U) {
                WaitEv45<PIPE_V, PIPE_FIX>(curDot);
            }
        } else if (gStep >= 1U) {
            WaitEv45<PIPE_V, PIPE_FIX>(0U);
        }
        WaitEv45<PIPE_M, PIPE_FIX>(0U);
        CopyL0CToUbI32(dot0, cSlot0, mFix, kTileN, kCubeM);
        WaitEv45<PIPE_M, PIPE_FIX>(1U);
        CopyL0CToUbI32(dot1, cSlot1, mFix, kTileN, kCubeM);
        SetEv45<PIPE_FIX, PIPE_V>(curDot);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);

        // Prefetch gStep + 2 into alternate unpackIn buffer (0-cycle MTE1->V wait for gStep + 1!)
        const uint32_t step2 = gStep + 2U;
        if (step2 < kAllSteps) {
            const uint32_t step2InSb = step2 & (kTotalSteps - 1U);
            if (step2InSb == 0U) {
                ReleaseAndPrefetchSlot<N, kNumSB, Mode, GateMode, DownMode, IsGate>(
                    bank, wLo, wHi, scales, super, gLoGm, gHiGm, gScGm, gSupGm, dLoGm, dHiGm, dScGm, dSupGm, expert,
                    superShift, gateSuperShift, downSuperShift, hasNextExpert, nextExpert, sb, curSlot);
                curSlot = NextRingSlot(curSlot);
                curSbL1 = bank[curSlot * kSlotBytes];
                WaitRingEv<PIPE_MTE2, PIPE_MTE1>(curSlot);
            }
            const uint32_t subK2 = step2InSb / kNumChunks;
            const uint32_t ch2 = step2InSb & (kNumChunks - 1U);
            const uint32_t buf2 = step2 & 1U;
            auto dstIn2 = (buf2 == 0U) ? unpackIn0 : unpackIn1;
            WaitEv45<PIPE_V, PIPE_MTE1>(buf2);
            DataCopy(dstIn2, curSbL1[subK2 * loBytes1 + ch2 * kW2ChunkBytes], kW2ChunkBytes);
            if constexpr (Mode == 1) {
                auto dstHi2 = (buf2 == 0U) ? unpackHiIn0 : unpackHiIn1;
                DataCopy(dstHi2, curSbL1[loBytes4 + subK2 * hiBytes1 + ch2 * kW3HiChunkBytes], kW3HiChunkBytes);
            }
            SetEv45<PIPE_MTE1, PIPE_V>(buf2);
        } else if (step2 == kAllSteps) {
            ReleaseAndPrefetchSlot<N, kNumSB, Mode, GateMode, DownMode, IsGate>(
                bank, wLo, wHi, scales, super, gLoGm, gHiGm, gScGm, gSupGm, dLoGm, dHiGm, dScGm, dSupGm, expert,
                superShift, gateSuperShift, downSuperShift, hasNextExpert, nextExpert, sb, curSlot);
            curSlot = NextRingSlot(curSlot);
        }

        // Unpack gStep + 1 (its unpackIn is ALREADY in UB -> 0-cycle MTE1->V wait!)
        const bool hasNext = (gStep + 1U < kAllSteps);
        if (hasNext) {
            const uint32_t nextStep = gStep + 1U;
            const uint32_t buf1 = nextStep & 1U;
            auto srcIn1 = (buf1 == 0U) ? unpackIn0 : unpackIn1;
            auto srcHi1 = (buf1 == 0U) ? unpackHiIn0 : unpackHiIn1;
            auto nextB1 = unpackedB1[buf1 * kS4ChunkBytes];
            WaitEv45<PIPE_MTE1, PIPE_V>(buf1);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
            if constexpr (Mode == 0) {
                UnpackChunkW2(unpackOut, srcIn1);
            } else {
                UnpackChunkW3(unpackOut, srcIn1, srcHi1);
            }
            SetEv45<PIPE_V, PIPE_MTE1>(buf1);
            SyncPipe<PIPE_V, PIPE_MTE3>();
            DataCopy(nextB1, unpackOut, kS4ChunkBytes);
            set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID3);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        }

        if (ch == 0U) {
            wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID2);
        }
        WaitEv45<PIPE_FIX, PIPE_V>(curDot);
        AccumulateChunk512<N, K, Mode>(sumsUb, dot0, dot1, scalesUb, superUb, sxAll, batch, ch, k64);
        SetEv45<PIPE_V, PIPE_FIX>(curDot);
        if (hasNext && (ch == kNumChunks - 1U)) {
            set_flag(PIPE_V, PIPE_MTE1, EVENT_ID3);
        }
    }

    // Single clean 1:1 Epilogue drain at end of entire projection
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    WaitEv45<PIPE_V, PIPE_MTE1>(0U);
    WaitEv45<PIPE_V, PIPE_MTE1>(1U);
    if (dbDot) {
        WaitEv45<PIPE_V, PIPE_FIX>(0U);
        WaitEv45<PIPE_V, PIPE_FIX>(1U);
    } else {
        WaitEv45<PIPE_V, PIPE_FIX>(0U);
    }
    if constexpr (GateMode == 2) {
        SyncPipe<PIPE_V, PIPE_MTE1>();
        SyncPipe<PIPE_MTE1, PIPE_MTE2>();
    }
    return curSlot;
}

template <uint32_t N, uint32_t K>
__aicore__ inline void RunProjectionW8G32(LocalTensor<int8_t> a1, LocalTensor<int8_t> a1Cube, LocalTensor<int8_t> a2,
                                          LocalTensor<uint8_t> bank, LocalTensor<int8_t> b2, LocalTensor<int32_t> cL0,
                                          LocalTensor<int32_t> dotUb, LocalTensor<float> sumsUb,
                                          LocalTensor<uint8_t> scratchUb, LocalTensor<uint8_t> scalesUb,
                                          LocalTensor<half> superUb, LocalTensor<int8_t> ubSrcA,
                                          LocalTensor<int8_t> ubPackA, LocalTensor<float> sxUb,
                                          const GlobalTensor<uint8_t>& w8, const GlobalTensor<uint8_t>& scales,
                                          const GlobalTensor<half>& super, uint32_t expert, uint32_t batch,
                                          uint32_t superShift)
{
    constexpr uint32_t kBlocks = K / kCubeK;
    constexpr uint32_t kNumTiles = N / kTileN;
    constexpr uint32_t wBytes = N * kCubeK;
    constexpr uint32_t scBytes = 4U * N;
    constexpr uint32_t supElems = 2U * N;
    constexpr uint32_t kW8HalfStride = (N / kFractalN) * 512U;
    const uint32_t mFix = batch * 2U;

    for (uint32_t s = 0U; s < kDepth && s < kBlocks; ++s) {
        QueueK64W8G32<N>(bank, w8, scales, super, s, expert, s, kBlocks, superShift);
    }

    for (uint32_t k64 = 0U; k64 < kBlocks; ++k64) {
        const uint32_t slot = k64 % kDepth;
        auto blkL1 = bank[slot * kSlotBytes];

        WaitRingEv<PIPE_MTE2, PIPE_MTE1>(slot);
        DataCopy(scalesUb, blkL1[wBytes], scBytes);
        DataCopy(superUb, blkL1[wBytes + scBytes].ReinterpretCast<half>(), supElems);
        PackSubgroupsG32(a2, a1Cube, a1, ubSrcA, ubPackA, sxUb, k64, batch);
        SyncPipe<PIPE_MTE1, PIPE_V>();

        for (uint32_t tile = 0U; tile < kNumTiles; ++tile) {
            const uint32_t tileFracOff = tile * kFractalsPerTile * 512U;
            LoadData2DParams loadB{};
            loadB.repeatTimes = kFractalsPerTile;
            loadB.srcStride = 1;
            LoadData(b2, blkL1[tileFracOff].ReinterpretCast<int8_t>(), loadB);
            LoadData(b2[kFractalsPerTile * 512U], blkL1[kW8HalfStride + tileFracOff].ReinterpretCast<int8_t>(), loadB);
            SyncPipe<PIPE_MTE1, PIPE_M>();

            MmadParams mad{};
            mad.m = kCubeM;
            mad.n = kTileN;
            mad.k = kCubeK;
            mad.cmatrixInitVal = true;
            Mmad(cL0, a2, b2, mad);
            SyncPipe<PIPE_M, PIPE_FIX>();
            CopyL0CToUbI32(dotUb, cL0, mFix, kTileN, kCubeM);
            SyncPipe<PIPE_FIX, PIPE_M>();
            SyncPipe<PIPE_FIX, PIPE_V>();

            AccumulateTile2SubW8<N>(sumsUb, dotUb, scalesUb, superUb, scratchUb, sxUb, batch, tile, k64 == 0U);
            SyncPipe<PIPE_V, PIPE_FIX>();
            SyncPipe<PIPE_V, PIPE_MTE1>();
        }

        SyncPipe<PIPE_MTE1, PIPE_MTE2>();
        if (k64 + kDepth < kBlocks) {
            QueueK64W8G32<N>(bank, w8, scales, super, slot, expert, k64 + kDepth, kBlocks, superShift);
        }
    }
}

__aicore__ inline void FinishGateToHalf(LocalTensor<half> gateAndUp, LocalTensor<float> sums,
                                        LocalTensor<float> tokenScales, uint32_t batch)
{
    auto* output = reinterpret_cast<__ubuf__ half*>(gateAndUp.GetPhyAddr());
    auto* source = reinterpret_cast<__ubuf__ float*>(sums.GetPhyAddr());
    auto* tokens = reinterpret_cast<__ubuf__ float*>(tokenScales.GetPhyAddr());
    constexpr uint16_t kLanes16 = 64U;
    constexpr uint16_t kHidden16 = static_cast<uint16_t>(kHidden);
    const uint16_t batch16 = static_cast<uint16_t>(batch);
    __VEC_SCOPE__
    {
        auto all = MicroAPI::CreateMask<float>();
        for (uint16_t row = 0U; row < batch16; ++row) {
            MicroAPI::RegTensor<float> token;
            MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(token, tokens + row);
            for (uint16_t proj = 0U; proj < 2U; ++proj) {
                for (uint16_t col = 0U; col < kHidden16; col += kLanes16) {
                    MicroAPI::RegTensor<float> val;
                    MicroAPI::RegTensor<half> hval;
                    const uint32_t srcOff = static_cast<uint32_t>(row) * kGateN +
                                            static_cast<uint32_t>(proj) * kHidden + static_cast<uint32_t>(col);
                    const uint32_t dstOff = (static_cast<uint32_t>(proj) * kExpertBatch + static_cast<uint32_t>(row)) *
                                                kHidden +
                                            static_cast<uint32_t>(col);
                    MicroAPI::DataCopy(val, source + srcOff);
                    MicroAPI::Mul(val, val, token, all);
                    MicroAPI::Cast<half, float, kToHalf>(hval, val, all);
                    MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(output + dstOff, hval, all);
                }
            }
        }
    }
}

__aicore__ inline void FinishDownToGmAsync(GlobalTensor<half>& output, LocalTensor<float> sums,
                                           LocalTensor<float> tokenScales, LocalTensor<half> outUb, uint32_t rowBase,
                                           uint32_t batch, bool asyncOverlap)
{
    auto* dst = reinterpret_cast<__ubuf__ half*>(outUb.GetPhyAddr());
    auto* src = reinterpret_cast<__ubuf__ float*>(sums.GetPhyAddr());
    auto* tokens = reinterpret_cast<__ubuf__ float*>(tokenScales.GetPhyAddr());
    constexpr uint16_t kLanes16 = 64U;
    constexpr uint16_t kDownN16 = static_cast<uint16_t>(kDownN);
    const uint16_t batch16 = static_cast<uint16_t>(batch);
    __VEC_SCOPE__
    {
        auto all = MicroAPI::CreateMask<float>();
        for (uint16_t row = 0U; row < batch16; ++row) {
            MicroAPI::RegTensor<float> token;
            MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(token, tokens + row * 8U);
            for (uint16_t col = 0U; col < kDownN16; col += kLanes16) {
                MicroAPI::RegTensor<float> val;
                MicroAPI::RegTensor<half> hval;
                const uint32_t off = static_cast<uint32_t>(row) * kDownN + static_cast<uint32_t>(col);
                MicroAPI::DataCopy(val, src + off);
                MicroAPI::Mul(val, val, token, all);
                MicroAPI::Cast<half, float, kToHalf>(hval, val, all);
                MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(dst + off, hval, all);
            }
        }
    }
    SyncPipe<PIPE_V, PIPE_MTE3>();
    DataCopy(output[static_cast<uint64_t>(rowBase) * kDownN], outUb, batch * kDownN);
    if (asyncOverlap) {
        set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID6);
    } else {
        SyncPipe<PIPE_MTE3, PIPE_V>();
    }
}

template <int GateMode, int DownMode>
__aicore__ inline void RunKernel(const Qwen4MoeQ3kTiling& plan, GM_ADDR x, GM_ADDR inputScales, GM_ADDR routes,
                                 GM_ADDR gateWLo, GM_ADDR gateWHi, GM_ADDR gateScales, GM_ADDR gateSuper,
                                 GM_ADDR downWLo, GM_ADDR downWHi, GM_ADDR downScales, GM_ADDR downSuper, GM_ADDR y)
{
    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    LocalMemAllocator<Hardware::UB> ub;

    constexpr uint32_t kTotalL1 = kCubeM * kGateK + kCubeM * kDownK + kA1CubeBytes + 2U * kS4ChunkBytes +
                                  kDepth * kSlotBytes;
    constexpr uint32_t kTotalL0A = kA1CubeBytes;
    constexpr uint32_t kTotalL0B = 2U * kS4TileBytes;
    constexpr uint32_t kTotalL0C = 2U * kDotTile * sizeof(int32_t);
    constexpr uint32_t kTotalUb = (2U * kDotTile * sizeof(int32_t)) + (kExpertBatch * kDownN * sizeof(float)) +
                                  kW2ChunkBytes + kW3HiChunkBytes + kS4ChunkBytes + (kSubPerCube * kDownN) +
                                  (2U * kDownN * sizeof(half)) + (kExpertBatch * kGateK) +
                                  (kExpertBatch * (kGateK / 16U) * sizeof(float)) + (kRouteCapacity * sizeof(float)) +
                                  (kExpertBatch * 8U * sizeof(float)) + (kExpertCapacity * sizeof(int64_t));
    static_assert(kTotalL1 <= 1024U * 1024U, "L1 exceeds 1024 KiB");
    static_assert(kTotalL0A <= 64U * 1024U, "L0A exceeds 64 KiB");
    static_assert(kTotalL0B <= 64U * 1024U, "L0B exceeds 64 KiB");
    static_assert(kTotalL0C <= 128U * 1024U, "L0C exceeds 128 KiB");
    static_assert(kTotalUb <= 128U * 1024U, "UB exceeds 128 KiB");

    const auto gateA1 = l1.Alloc<TPosition::A1, int8_t, kCubeM * kGateK>();
    const auto downA1 = l1.Alloc<TPosition::A1, int8_t, kCubeM * kDownK>();
    const auto a1Cube = l1.Alloc<TPosition::A1, int8_t, kA1CubeBytes>();
    const auto unpackedB1 = l1.Alloc<TPosition::B1, uint8_t, 2U * kS4ChunkBytes>();
    const auto bank = l1.Alloc<TPosition::B1, uint8_t, kDepth * kSlotBytes>();

    const auto a2 = l0a.Alloc<TPosition::A2, int8_t, kA1CubeBytes>();
    const auto b2 = l0b.Alloc<TPosition::B2, int8_t, 2U * kS4TileBytes>();
    const auto cL0 = l0c.Alloc<TPosition::CO1, int32_t, 2U * kDotTile>();

    const auto dotUb = ub.Alloc<TPosition::VECCALC, int32_t, 2U * kDotTile>();
    const auto sumsUb = ub.Alloc<TPosition::VECCALC, float, kExpertBatch * kDownN>();
    const auto unpackIn = ub.Alloc<TPosition::VECCALC, uint8_t, kW2ChunkBytes>();
    const auto unpackHiIn = ub.Alloc<TPosition::VECCALC, uint8_t, kW3HiChunkBytes>();
    const auto unpackOut = ub.Alloc<TPosition::VECCALC, uint8_t, kS4ChunkBytes>();
    const auto scalesUb = ub.Alloc<TPosition::VECCALC, uint8_t, kSubPerCube * kDownN>();
    const auto superUb = ub.Alloc<TPosition::VECCALC, half, 2U * kDownN>();
    const auto workUb = ub.Alloc<TPosition::VECCALC, int8_t, kExpertBatch * kGateK>();
    const auto sxAll = ub.Alloc<TPosition::VECCALC, float, kExpertBatch*(kGateK / 16U)>();
    const auto tokens = ub.Alloc<TPosition::VECCALC, float, kRouteCapacity>();
    const auto scaled = ub.Alloc<TPosition::VECCALC, float, kExpertBatch * 8U>();
    const auto ranges = ub.Alloc<TPosition::VECCALC, int64_t, kExpertCapacity>();

    GlobalTensor<int8_t> actGm;
    GlobalTensor<float> inScGm;
    GlobalTensor<int64_t> routeGm;
    GlobalTensor<uint8_t> gLoGm, gHiGm, gScGm, dLoGm, dHiGm, dScGm;
    GlobalTensor<half> gSupGm, dSupGm, outGm;
    actGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x), static_cast<uint64_t>(plan.rows) * kGateK);
    inScGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inputScales), plan.rows);
    routeGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(routes), plan.experts);
    gLoGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(gateWLo));
    gHiGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(gateWHi));
    gScGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(gateScales));
    gSupGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gateSuper));
    dLoGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(downWLo));
    dHiGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(downWHi));
    dScGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(downScales));
    dSupGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(downSuper));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y), static_cast<uint64_t>(plan.rows) * kDownN);

    const uint32_t listRows = plan.rows < plan.experts ? plan.rows : plan.experts;
    DataCopy(ranges, routeGm, (listRows + 3U) & ~3U);
    DataCopy(tokens, inScGm, (plan.rows + 7U) & ~7U);
    SyncPipe<PIPE_MTE2, PIPE_S>();

    uint32_t item = 0U;
    auto range = qwen4_expert_ranges::Read(ranges, item);
    uint32_t ringSlot = 0U;
    bool gatePrimed = false;
    bool pendingDownOut = false;

    for (uint32_t row = 0U; row < plan.rows;) {
        if (row == range.end && item + 1U < listRows) {
            range = qwen4_expert_ranges::Read(ranges, ++item);
        }
        if (row < range.begin || row >= range.end || range.end > plan.rows || range.expert >= plan.experts) {
            break;
        }
        const uint32_t count = range.end - row;
        const uint32_t batch = count < kExpertBatch ? count : kExpertBatch;

        // Look ahead to find nextExpert for seamless cross-expert MTE2 prefetch!
        const uint32_t nextRow = row + batch;
        bool hasNextExpert = false;
        uint32_t nextExpert = 0U;
        if (nextRow < plan.rows) {
            auto nextRange = range;
            if (nextRow == range.end && item + 1U < listRows) {
                nextRange = qwen4_expert_ranges::Read(ranges, item + 1U);
            }
            if (nextRow >= nextRange.begin && nextRow < nextRange.end && nextRange.end <= plan.rows &&
                nextRange.expert < plan.experts) {
                hasNextExpert = true;
                nextExpert = nextRange.expert;
            }
        }

        // Stage 1: Gate+Up projection
        if constexpr (GateMode == 2) {
            Nd2NzParams convert{};
            convert.ndNum = 1;
            convert.nValue = static_cast<uint16_t>(batch);
            convert.dValue = kGateK;
            convert.srcDValue = kGateK;
            convert.dstNzC0Stride = kCubeM;
            convert.dstNzNStride = 1;
            DataCopy(gateA1, actGm[static_cast<uint64_t>(row) * kGateK], convert);
            SyncPipe<PIPE_MTE2, PIPE_MTE1>();
            auto ubSrcA = unpackIn.ReinterpretCast<int8_t>();
            auto ubPackA = unpackIn[kA1CubeBytes].ReinterpretCast<int8_t>();
            RunProjectionW8G32<kGateN, kGateK>(gateA1, a1Cube, a2, bank, b2, cL0, dotUb, sumsUb, unpackOut, scalesUb,
                                               superUb, ubSrcA, ubPackA, sxAll, gLoGm, gScGm, gSupGm, range.expert,
                                               batch, plan.gate_super_shift);
            constexpr uint32_t kDownSB = (kDownK / kCubeK) / kSuperBlocks;
            for (uint32_t s = 0U; s < kDepth && s < kDownSB; ++s) {
                QueueK256<kDownN, DownMode>(bank, dLoGm, dHiGm, dScGm, dSupGm, s, range.expert, s, kDownSB,
                                            plan.down_super_shift);
            }
            ringSlot = 0U;
        } else {
            // Load [batch, 2048] into UB workUb. On expert 0, prime Gate sb=0..2 in parallel with Prepack!
            // On experts 1..N-1, Gate sb=0..2 are ALREADY pre-fetched into bank[ringSlot..] during prev Down!
            if (gatePrimed) {
                SyncPipe<PIPE_V, PIPE_MTE2>();
            }
            DataCopy(workUb, actGm[static_cast<uint64_t>(row) * kGateK], batch * kGateK);
            SyncPipe<PIPE_MTE2, PIPE_V>();
            if (!gatePrimed) {
                constexpr uint32_t kGateSB = (kGateK / kCubeK) / kSuperBlocks;
                for (uint32_t s = 0U; s < kDepth && s < kGateSB; ++s) {
                    QueueK256<kGateN, GateMode>(bank, gLoGm, gHiGm, gScGm, gSupGm, s, range.expert, s, kGateSB,
                                                plan.gate_super_shift);
                }
                ringSlot = 0U;
                gatePrimed = true;
            }
            // Use sumsUb (32 KiB) as tmpF32 scratch so dotUb is untouched while async FinishDownToGm drains!
            PrepackActivationsG16<kGateK, GateMode>(gateA1, workUb, unpackOut, sxAll, sumsUb, batch);
            ringSlot = RunProjectionFlat<kGateN, kGateK, GateMode, GateMode, DownMode, true>(
                gateA1, a2, bank, unpackedB1, b2, cL0, dotUb, sumsUb, unpackIn, unpackHiIn, unpackOut, scalesUb,
                superUb, workUb.ReinterpretCast<uint8_t>(), sxAll, gLoGm, gHiGm, gScGm, gSupGm, gLoGm, gHiGm, gScGm,
                gSupGm, dLoGm, dHiGm, dScGm, dSupGm, range.expert, batch, plan.gate_super_shift, plan.gate_super_shift,
                plan.down_super_shift, ringSlot, hasNextExpert, nextExpert, pendingDownOut);
            pendingDownOut = false;
        }

        // SwiGLU + per-token INT8 quant (Down sb=0..1 + nextExpert Gate sb=0 already streaming into L1!)
        PipeBarrier<PIPE_V>();
        auto gateHalf = workUb.ReinterpretCast<half>();
        auto upHalf = gateHalf[kExpertBatch * kHidden];
        FinishGateToHalf(gateHalf, sumsUb, tokens[row], batch);
        PipeBarrier<PIPE_V>();
        LocalTensor<int8_t> codes;
        LocalTensor<float> downTokSc;
        QuantizeRows(gateHalf, upHalf, dotUb.ReinterpretCast<float>(), sumsUb, superUb.ReinterpretCast<float>(), codes,
                     downTokSc, batch);
        PipeBarrier<PIPE_V>();
        Adds(scaled, downTokSc, 0.0f, kExpertBatch * 8U);
        PipeBarrier<PIPE_V>();

        // Pre-pack ALL 8 K=64 Down blocks from codes in UB + sxAll in ONE batched pass!
        PrepackActivationsG16<kDownK, DownMode>(downA1, codes, unpackOut, sxAll, sumsUb, batch);

        // Stage 2: Down projection (weights already in L1; pre-fetches nextExpert Gate sb=1..2!)
        ringSlot = RunProjectionFlat<kDownN, kDownK, DownMode, GateMode, DownMode, false>(
            downA1, a2, bank, unpackedB1, b2, cL0, dotUb, sumsUb, unpackIn, unpackHiIn, unpackOut, scalesUb, superUb,
            workUb.ReinterpretCast<uint8_t>(), sxAll, dLoGm, dHiGm, dScGm, dSupGm, gLoGm, gHiGm, gScGm, gSupGm, dLoGm,
            dHiGm, dScGm, dSupGm, range.expert, batch, plan.down_super_shift, plan.gate_super_shift,
            plan.down_super_shift, ringSlot, hasNextExpert, nextExpert, false);

        // Write FP16 output [batch, 2048] -> GM asynchronously when GateMode != 2 & hasNextExpert!
        PipeBarrier<PIPE_V>();
        const bool asyncOut = (GateMode != 2) && hasNextExpert;
        FinishDownToGmAsync(outGm, sumsUb, scaled, dotUb.ReinterpretCast<half>(), row, batch, asyncOut);
        pendingDownOut = asyncOut;

        row = nextRow;
    }
    PipeBarrier<PIPE_MTE3>();
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
}
} // namespace

extern "C" __global__ __aicore__ void moe_expert_swiglu_down_q3k_local_lm(
    GM_ADDR x, GM_ADDR inputScales, GM_ADDR routes, GM_ADDR gateWLo, GM_ADDR gateWHi, GM_ADDR gateScales,
    GM_ADDR gateSuper, GM_ADDR downWLo, GM_ADDR downWHi, GM_ADDR downScales, GM_ADDR downSuper, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(Qwen4MoeQ3kTiling);
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);
    if (plan.rows == 0U || plan.rows > kRouteCapacity || plan.experts == 0U || plan.experts > kExpertCapacity) {
        return;
    }
    InitSocState();
    set_loop3_para(1ULL);
    if (TILING_KEY_IS(TILING_KEY_Q3K_W2W2)) {
        RunKernel<0, 0>(plan, x, inputScales, routes, gateWLo, gateWHi, gateScales, gateSuper, downWLo, downWHi,
                        downScales, downSuper, y);
    } else if (TILING_KEY_IS(TILING_KEY_Q3K_W2W3)) {
        RunKernel<0, 1>(plan, x, inputScales, routes, gateWLo, gateWHi, gateScales, gateSuper, downWLo, downWHi,
                        downScales, downSuper, y);
    } else if (TILING_KEY_IS(TILING_KEY_Q3K_W3W3)) {
        RunKernel<1, 1>(plan, x, inputScales, routes, gateWLo, gateWHi, gateScales, gateSuper, downWLo, downWHi,
                        downScales, downSuper, y);
    } else if (TILING_KEY_IS(TILING_KEY_Q3K_W3W2)) {
        RunKernel<1, 0>(plan, x, inputScales, routes, gateWLo, gateWHi, gateScales, gateSuper, downWLo, downWHi,
                        downScales, downSuper, y);
    } else if (TILING_KEY_IS(TILING_KEY_Q3K_W8W2)) {
        RunKernel<2, 0>(plan, x, inputScales, routes, gateWLo, gateWHi, gateScales, gateSuper, downWLo, downWHi,
                        downScales, downSuper, y);
    }
}
