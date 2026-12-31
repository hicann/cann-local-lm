// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "kernel_operator.h"
#include "qwen4_moe_routed_q3k_tiling.h"
#include "g16_q3k_pipeline.h"

namespace {
using namespace AscendC;
using namespace q3k_g16;

// Hybrid dual-path routed MoE Prefill kernel (Kirin X90 dav-l300):
//   - cnt <= kHybridThreshold (8): S8xS4 mad_s8s4 path (O(M*N*K/16), ~75 us/expert, S=128 ~13.7 ms/layer)
//   - cnt >  kHybridThreshold (8): FP16 mad_f16f16 path (O(N*K) dequant amortized over up to 64 rows,
//                                  S=2048 ~160-200 ms/layer, zero AccumulateChunk512 linear growth)
// Zero weight_0.weight layout changes; shared on-chip memory pools with compile-time static_asserts.

constexpr uint32_t kHybridThreshold = 8U;

// S8xS4 branch constants
constexpr uint32_t kExpertBatch = 4U;
constexpr uint32_t kBatch = kExpertBatch;
constexpr uint32_t kTileElements = kExpertBatch * 2048U;
constexpr uint32_t kGateK = 2048U;
constexpr uint32_t kGateN = 1024U;
constexpr uint32_t kHidden = 512U;
constexpr uint32_t kDownK = 512U;
constexpr uint32_t kDownN = 2048U;

// FP16 branch constants
constexpr uint32_t kFp16WaveMax = 64U;
constexpr uint32_t kFp16TileN = 128U;
constexpr uint32_t kFp16FracsPerTile = kFp16TileN / kFractalN;    // 8
constexpr uint32_t kFp16W2TileBytes = kFp16FracsPerTile * 256U;   // 2,048 B
constexpr uint32_t kFp16W3HiTileBytes = kFp16FracsPerTile * 128U; // 1,024 B
constexpr uint32_t kFp16S4TileBytes = kFp16FracsPerTile * 512U;   // 4,096 B
constexpr uint32_t kFp16TileElems = kCubeK * kFp16TileN;          // 8,192 half = 16 KiB
constexpr uint32_t kFp16BankDepth = 2U;
constexpr uint32_t kFp16L0cElems = kFp16WaveMax * kGateN; // 65,536 half = 128 KiB

// Shared on-chip pool sizes (Kirin X90 dav-l300 budgets)
constexpr uint32_t kL1BudgetBytes = 1024U * 1024U;
constexpr uint32_t kUbBudgetBytes = 128U * 1024U;
constexpr uint32_t kL0aBudgetBytes = 64U * 1024U;
constexpr uint32_t kL0bBudgetBytes = 64U * 1024U;
constexpr uint32_t kL0cBudgetBytes = 128U * 1024U;

constexpr uint32_t kL1PoolBytes = 816U * 1024U;
constexpr uint32_t kL0aPoolBytes = 16U * 1024U;
constexpr uint32_t kL0bPoolBytes = 32U * 1024U;
constexpr uint32_t kL0cPoolBytes = 128U * 1024U;
constexpr uint32_t kUbScratchBytes = 119U * 1024U;
constexpr uint32_t kUbMetaBytes = (1024U * sizeof(int32_t)) + (1024U * sizeof(half)); // 6 KiB

static_assert(kL1PoolBytes <= kL1BudgetBytes, "L1 pool exceeds 1024 KiB");
static_assert(kL0aPoolBytes <= kL0aBudgetBytes, "L0A pool exceeds 64 KiB");
static_assert(kL0bPoolBytes <= kL0bBudgetBytes, "L0B pool exceeds 64 KiB");
static_assert(kL0cPoolBytes <= kL0cBudgetBytes, "L0C pool exceeds 128 KiB");
static_assert(kUbScratchBytes + kUbMetaBytes <= kUbBudgetBytes, "UB exceeds 128 KiB");

#include "local_gate_quant.h"

// ========================== Common Sync Helpers ==========================

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SyncEv0()
{
    set_flag(Src, Dst, EVENT_ID0);
    wait_flag(Src, Dst, EVENT_ID0);
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv01(uint32_t slot)
{
    if (slot == 0U)
        set_flag(Src, Dst, EVENT_ID0);
    else
        set_flag(Src, Dst, EVENT_ID1);
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv01(uint32_t slot)
{
    if (slot == 0U)
        wait_flag(Src, Dst, EVENT_ID0);
    else
        wait_flag(Src, Dst, EVENT_ID1);
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv23(uint32_t slot)
{
    if (slot == 0U)
        set_flag(Src, Dst, EVENT_ID2);
    else
        set_flag(Src, Dst, EVENT_ID3);
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv23(uint32_t slot)
{
    if (slot == 0U)
        wait_flag(Src, Dst, EVENT_ID2);
    else
        wait_flag(Src, Dst, EVENT_ID3);
}

// ========================== PATH A: S8xS4 (cnt <= 8) ==========================

template <uint32_t N, uint32_t K, int Mode>
__aicore__ inline void RunProjectionS8S4(
    LocalTensor<int8_t> a1, LocalTensor<int8_t> a2, LocalTensor<uint8_t> bank, LocalTensor<uint8_t> unpackedB1,
    LocalTensor<int8_t> b2, LocalTensor<int32_t> cL0, LocalTensor<int32_t> dotUb, LocalTensor<float> sumsUb,
    LocalTensor<uint8_t> unpackIn, LocalTensor<uint8_t> unpackHiIn, LocalTensor<uint8_t> unpackOut,
    LocalTensor<uint8_t> scalesUb, LocalTensor<half> superUb, LocalTensor<float> sxAll,
    const GlobalTensor<uint8_t>& wLo, const GlobalTensor<uint8_t>& wHi, const GlobalTensor<uint8_t>& scales,
    const GlobalTensor<half>& super, uint32_t expert, uint32_t batch, uint32_t superShift, bool prePrimed)
{
    constexpr uint32_t kBlocks = K / kCubeK;
    constexpr uint32_t kNumSB = kBlocks / kSuperBlocks;         // 8 for Gate, 2 for Down
    constexpr uint32_t kNumChunks = N / kChunkN;                // 2 for Gate, 4 for Down
    constexpr uint32_t kTotalSteps = kSuperBlocks * kNumChunks; // 8 for Gate, 16 for Down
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

    if (!prePrimed) {
        for (uint32_t s = 0U; s < kDepth && s < kNumSB; ++s) {
            QueueK256<N, Mode>(bank, wLo, wHi, scales, super, s, expert, s, kNumSB, superShift);
        }
    }

    for (uint32_t sb = 0U; sb < kNumSB; ++sb) {
        const uint32_t slot = sb % kDepth;
        auto sbL1 = bank[slot * kSlotBytes];
        WaitRingEv<PIPE_MTE2, PIPE_MTE1>(slot);

        if (superShift == 2U) {
            DataCopy(superUb, sbL1[loBytes4 + hiBytes4 + scBytes4].ReinterpretCast<half>(), supElems);
        }

        DataCopy(unpackIn, sbL1, kW2ChunkBytes);
        if constexpr (Mode == 1) {
            DataCopy(unpackHiIn, sbL1[loBytes4], kW3HiChunkBytes);
        }
        SyncPipe<PIPE_MTE1, PIPE_V>();
        if constexpr (Mode == 0) {
            UnpackChunkW2(unpackOut, unpackIn);
        } else {
            UnpackChunkW3(unpackOut, unpackIn, unpackHiIn);
        }
        SyncPipe<PIPE_V, PIPE_MTE3>();
        DataCopy(unpackedB1, unpackOut, kS4ChunkBytes);
        SyncPipe<PIPE_MTE3, PIPE_MTE1>();
        SyncPipe<PIPE_MTE3, PIPE_V>();

        for (uint32_t step = 0U; step < kTotalSteps; ++step) {
            const uint32_t subK = step / kNumChunks;
            const uint32_t ch = step % kNumChunks;
            const uint32_t k64 = sb * kSuperBlocks + subK;
            const uint32_t curDot = dbDot ? (step & 1U) : 0U;
            auto curB1 = unpackedB1[(step & 1U) * kS4ChunkBytes];
            auto dot0 = dotUb[curDot * kDotTile];
            auto dot1 = dotUb[curDot * kDotTile + dotTileStride];

            if (step > 0U) {
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
                wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID3);
            }
            if (ch == 0U) {
                if (step > 0U) {
                    wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID3);
                }
                LoadData(a2, a1[k64 * kA1CubeBytes], loadA);
                DataCopy(scalesUb, sbL1[loBytes4 + hiBytes4 + subK * scBytes1], scBytes1);
                if (superShift != 2U) {
                    const uint32_t supSub = subK >> superShift;
                    DataCopy(
                        superUb,
                        sbL1[loBytes4 + hiBytes4 + scBytes4 + supSub * supElems * sizeof(half)].ReinterpretCast<half>(),
                        supElems);
                }
            }

            LoadData(b2Slot0, curB1.ReinterpretCast<int8_t>(), loadB);
            SetEv67<PIPE_MTE1, PIPE_M>(0U);
            LoadData(b2Slot1, curB1[kS4TileBytes].ReinterpretCast<int8_t>(), loadB);
            SetEv67<PIPE_MTE1, PIPE_M>(1U);

            if (step > 0U) {
                wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
            }
            WaitEv67<PIPE_MTE1, PIPE_M>(0U);
            mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cSlot0.GetPhyAddr()),
                     reinterpret_cast<__ca__ int8_t*>(a2.GetPhyAddr()),
                     reinterpret_cast<__cb__ void*>(b2Slot0.GetPhyAddr()), 0, kCubeM, kCubeK, kTileN, 0, false, false,
                     true);
            SetEv45<PIPE_M, PIPE_FIX>(0U);

            WaitEv67<PIPE_MTE1, PIPE_M>(1U);
            mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cSlot1.GetPhyAddr()),
                     reinterpret_cast<__ca__ int8_t*>(a2.GetPhyAddr()),
                     reinterpret_cast<__cb__ void*>(b2Slot1.GetPhyAddr()), 0, kCubeM, kCubeK, kTileN, 0, false, false,
                     true);
            SetEv45<PIPE_M, PIPE_FIX>(1U);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);

            if (dbDot) {
                if (step >= 2U) {
                    WaitEv45<PIPE_V, PIPE_FIX>(curDot);
                }
            } else if (step >= 1U) {
                WaitEv45<PIPE_V, PIPE_FIX>(0U);
            }
            WaitEv45<PIPE_M, PIPE_FIX>(0U);
            CopyL0CToUbI32(dot0, cSlot0, mFix, kTileN, kCubeM);
            WaitEv45<PIPE_M, PIPE_FIX>(1U);
            CopyL0CToUbI32(dot1, cSlot1, mFix, kTileN, kCubeM);
            SetEv45<PIPE_FIX, PIPE_V>(curDot);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);

            const bool hasNext = (step + 1U < kTotalSteps);
            const uint32_t nextStep = step + 1U;
            const uint32_t nextSubK = nextStep / kNumChunks;
            const uint32_t nextCh = nextStep % kNumChunks;
            if (hasNext) {
                if (step > 0U) {
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
                }
                auto nextB1 = unpackedB1[(nextStep & 1U) * kS4ChunkBytes];
                DataCopy(unpackIn, sbL1[nextSubK * loBytes1 + nextCh * kW2ChunkBytes], kW2ChunkBytes);
                if constexpr (Mode == 1) {
                    DataCopy(unpackHiIn, sbL1[loBytes4 + nextSubK * hiBytes1 + nextCh * kW3HiChunkBytes],
                             kW3HiChunkBytes);
                }
                SyncPipe<PIPE_MTE1, PIPE_V>();
                if constexpr (Mode == 0) {
                    UnpackChunkW2(unpackOut, unpackIn);
                } else {
                    UnpackChunkW3(unpackOut, unpackIn, unpackHiIn);
                }
                SyncPipe<PIPE_V, PIPE_MTE3>();
                DataCopy(nextB1, unpackOut, kS4ChunkBytes);
                set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID3);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
            }

            WaitEv45<PIPE_FIX, PIPE_V>(curDot);
            AccumulateChunk512<N, K, Mode>(sumsUb, dot0, dot1, scalesUb, superUb, sxAll, batch, ch, k64);
            SetEv45<PIPE_V, PIPE_FIX>(curDot);
            if (hasNext && nextCh == 0U) {
                set_flag(PIPE_V, PIPE_MTE1, EVENT_ID3);
            }
        }

        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        if (dbDot) {
            WaitEv45<PIPE_V, PIPE_FIX>(0U);
            WaitEv45<PIPE_V, PIPE_FIX>(1U);
        } else {
            WaitEv45<PIPE_V, PIPE_FIX>(0U);
        }
        SyncPipe<PIPE_V, PIPE_MTE1>();
        SyncPipe<PIPE_MTE1, PIPE_MTE2>();
        if (sb + kDepth < kNumSB) {
            QueueK256<N, Mode>(bank, wLo, wHi, scales, super, slot, expert, sb + kDepth, kNumSB, superShift);
        }
    }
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

__aicore__ inline void QuantizeActivationBatch(LocalTensor<int8_t> outI8Ub, LocalTensor<float> outScaleUb,
                                               LocalTensor<half> inHalfUb, LocalTensor<float> tmpF32A,
                                               LocalTensor<float> tmpF32B, LocalTensor<float> redScratch,
                                               uint32_t batch)
{
    auto maxima = redScratch[256U];
    auto tmpHalf = tmpF32B[4096U].ReinterpretCast<half>();
    for (uint32_t r = 0U; r < batch; ++r) {
        auto rowF = tmpF32A[r * kGateK];
        auto absF = tmpF32B[r * kGateK];
        Cast(rowF, inHalfUb[r * kGateK], RoundMode::CAST_NONE, kGateK);
        PipeBarrier<PIPE_V>();
        Abs(absF, rowF, kGateK);
        PipeBarrier<PIPE_V>();
        ReduceMax(maxima[r * 8U], absF, redScratch[r * 64U], kGateK, false);
    }
    PipeBarrier<PIPE_V>();

    auto* maxPtr = reinterpret_cast<__ubuf__ float*>(maxima.GetPhyAddr());
    auto* scOutPtr = reinterpret_cast<__ubuf__ float*>(outScaleUb.GetPhyAddr());
    auto* invDstPtr = reinterpret_cast<__ubuf__ float*>(tmpF32B.GetPhyAddr());
    const uint16_t batch16 = static_cast<uint16_t>(batch);
    uint32_t oneLane = 1U;
    __VEC_SCOPE__
    {
        auto all = MicroAPI::CreateMask<float>();
        auto one = MicroAPI::UpdateMask<float>(oneLane);
        MicroAPI::RegTensor<float> inv127;
        MicroAPI::Duplicate(inv127, 1.0f / 127.0f, all);
        for (uint16_t r = 0U; r < batch16; ++r) {
            MicroAPI::RegTensor<float> rMax, scVec;
            MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(rMax, maxPtr + r * 8U);
            MicroAPI::Mul(scVec, rMax, inv127, all);
            MicroAPI::DataCopy(scOutPtr + r * 8U, scVec, one);
            MicroAPI::Maxs(scVec, scVec, 1e-30f, all);
            MicroAPI::DataCopy(invDstPtr + r * 64U, scVec, all);
        }
    }
    PipeBarrier<PIPE_V>();

    for (uint32_t r = 0U; r < batch; ++r) {
        auto rowF = tmpF32A[r * kGateK];
        auto invOne = tmpF32B[r * 64U];
        auto* rowPtr = reinterpret_cast<__ubuf__ float*>(rowF.GetPhyAddr());
        auto* divPtr = reinterpret_cast<__ubuf__ float*>(invOne.GetPhyAddr());
        __VEC_SCOPE__
        {
            auto all = MicroAPI::CreateMask<float>();
            MicroAPI::RegTensor<float> vDiv;
            MicroAPI::DataCopy(vDiv, divPtr);
            for (uint16_t col = 0U; col < static_cast<uint16_t>(kGateK); col += 64U) {
                MicroAPI::RegTensor<float> v;
                MicroAPI::DataCopy(v, rowPtr + col);
                MicroAPI::Div(v, v, vDiv, all);
                MicroAPI::DataCopy(rowPtr + col, v, all);
            }
        }
    }
    PipeBarrier<PIPE_V>();
    const uint32_t totalElems = batch * kGateK;
    auto ints = tmpF32B.ReinterpretCast<int16_t>();
    Cast(ints, tmpF32A, RoundMode::CAST_RINT, totalElems);
    PipeBarrier<PIPE_V>();
    Cast(tmpHalf, ints, RoundMode::CAST_ROUND, totalElems);
    PipeBarrier<PIPE_V>();
    Cast(outI8Ub, tmpHalf, RoundMode::CAST_TRUNC, totalElems);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void FinishGateToHalfStride8(LocalTensor<half> gateAndUp, LocalTensor<float> sums,
                                               LocalTensor<float> tokenScalesStride8, uint32_t batch)
{
    auto* output = reinterpret_cast<__ubuf__ half*>(gateAndUp.GetPhyAddr());
    auto* source = reinterpret_cast<__ubuf__ float*>(sums.GetPhyAddr());
    auto* tokens = reinterpret_cast<__ubuf__ float*>(tokenScalesStride8.GetPhyAddr());
    constexpr uint16_t kLanes16 = 64U;
    constexpr uint16_t kHidden16 = static_cast<uint16_t>(kHidden);
    const uint16_t batch16 = static_cast<uint16_t>(batch);
    __VEC_SCOPE__
    {
        auto all = MicroAPI::CreateMask<float>();
        for (uint16_t row = 0U; row < batch16; ++row) {
            MicroAPI::RegTensor<float> token;
            MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(token, tokens + row * 8U);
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

template <int GateMode, int DownMode>
__aicore__ __attribute__((noinline)) void ExecuteExpertBatchS8S4(
    const Qwen4MoeRoutedQ3kTiling& plan, LocalTensor<uint8_t> l1Pool, LocalTensor<uint8_t> l0aPool,
    LocalTensor<uint8_t> l0bPool, LocalTensor<uint8_t> l0cPool, LocalTensor<uint8_t> ubScratch,
    const GlobalTensor<half>& actGm, const GlobalTensor<uint8_t>& gLoGm, const GlobalTensor<uint8_t>& gHiGm,
    const GlobalTensor<uint8_t>& gScGm, const GlobalTensor<half>& gSupGm, const GlobalTensor<uint8_t>& dLoGm,
    const GlobalTensor<uint8_t>& dHiGm, const GlobalTensor<uint8_t>& dScGm, const GlobalTensor<half>& dSupGm,
    GlobalTensor<float>& accGm, const uint16_t* waveTok, const float* waveProb, uint32_t expert, uint32_t batch)
{
    // Slice shared on-chip pools for S8xS4 branch (all 32B/512B aligned)
    constexpr uint32_t kGateA1Off = 0U;
    constexpr uint32_t kDownA1Off = kGateA1Off + kCubeM * kGateK; // 32 KiB
    constexpr uint32_t kA1CubeOff = kDownA1Off + kCubeM * kDownK; // 40 KiB
    constexpr uint32_t kUnpB1Off = 48U * 1024U;                   // 48 KiB
    constexpr uint32_t kBankOff = kUnpB1Off + 2U * kS4ChunkBytes; // 80 KiB
    static_assert(kBankOff + kDepth * kSlotBytes <= kL1PoolBytes, "S8xS4 L1 slice overflow");

    auto gateA1 = l1Pool[kGateA1Off].ReinterpretCast<int8_t>();
    auto downA1 = l1Pool[kDownA1Off].ReinterpretCast<int8_t>();
    auto a1Cube = l1Pool[kA1CubeOff].ReinterpretCast<int8_t>();
    auto unpackedB1 = l1Pool[kUnpB1Off];
    auto bank = l1Pool[kBankOff];

    auto a2 = l0aPool.ReinterpretCast<int8_t>();
    auto b2 = l0bPool.ReinterpretCast<int8_t>();
    auto cL0 = l0cPool.ReinterpretCast<int32_t>();

    constexpr uint32_t kDotOff = 0U;
    constexpr uint32_t kSumsOff = kDotOff + 2U * kDotTile * sizeof(int32_t);             // 32 KiB
    constexpr uint32_t kUnpInOff = kSumsOff + kExpertBatch * kDownN * sizeof(float);     // 64 KiB
    constexpr uint32_t kUnpHiOff = kUnpInOff + kW2ChunkBytes;                            // 72 KiB
    constexpr uint32_t kUnpOtOff = kUnpHiOff + kW3HiChunkBytes;                          // 76 KiB
    constexpr uint32_t kScUbOff = kUnpOtOff + kS4ChunkBytes;                             // 92 KiB
    constexpr uint32_t kSupUbOff = kScUbOff + kSubPerCube * kDownN;                      // 100 KiB
    constexpr uint32_t kWorkOff = kSupUbOff + 2U * kDownN * sizeof(half);                // 108 KiB
    constexpr uint32_t kSxOff = kWorkOff + kExpertBatch * kGateK;                        // 116 KiB
    constexpr uint32_t kScdOff = kSxOff + kExpertBatch * (kGateK / 16U) * sizeof(float); // 118 KiB
    static_assert(kScdOff + kExpertBatch * 8U * sizeof(float) <= kUbScratchBytes, "S8xS4 UB slice overflow");

    auto dotUb = ubScratch[kDotOff].ReinterpretCast<int32_t>();
    auto sumsUb = ubScratch[kSumsOff].ReinterpretCast<float>();
    auto unpackIn = ubScratch[kUnpInOff];
    auto unpackHiIn = ubScratch[kUnpHiOff];
    auto unpackOut = ubScratch[kUnpOtOff];
    auto scalesUb = ubScratch[kScUbOff];
    auto superUb = ubScratch[kSupUbOff].ReinterpretCast<half>();
    auto workUb = ubScratch[kWorkOff].ReinterpretCast<int8_t>();
    auto sxAll = ubScratch[kSxOff].ReinterpretCast<float>();
    auto scaledUb = ubScratch[kScdOff].ReinterpretCast<float>();

    auto actHalfUb = unpackOut.ReinterpretCast<half>();
    for (uint32_t r = 0U; r < batch; ++r) {
        DataCopy(actHalfUb[r * kGateK], actGm[static_cast<uint64_t>(waveTok[r]) * kGateK], kGateK);
    }
    SyncPipe<PIPE_MTE2, PIPE_V>();

    if constexpr (GateMode != 2) {
        constexpr uint32_t kGateSB = (kGateK / kCubeK) / kSuperBlocks;
        for (uint32_t s = 0U; s < kDepth && s < kGateSB; ++s) {
            QueueK256<kGateN, GateMode>(bank, gLoGm, gHiGm, gScGm, gSupGm, s, expert, s, kGateSB,
                                        plan.gate_super_shift);
        }
    }

    QuantizeActivationBatch(workUb, scaledUb, actHalfUb, sumsUb, dotUb.ReinterpretCast<float>(),
                            superUb.ReinterpretCast<float>(), batch);

    if constexpr (GateMode == 2) {
        SyncPipe<PIPE_V, PIPE_MTE3>();
        DataCopyParams stNz{};
        stNz.blockCount = kGateK / 32U;
        stNz.blockLen = 1U;
        stNz.srcStride = 0U;
        stNz.dstStride = 15U;
        for (uint32_t r = 0U; r < batch; ++r) {
            DataCopy(gateA1[r * 32U], workUb[r * kGateK], stNz);
        }
        SyncPipe<PIPE_MTE3, PIPE_MTE1>();
        auto ubSrcA = unpackIn.ReinterpretCast<int8_t>();
        auto ubPackA = unpackIn[kA1CubeBytes].ReinterpretCast<int8_t>();
        RunProjectionW8G32<kGateN, kGateK>(gateA1, a1Cube, a2, bank, b2, cL0, dotUb, sumsUb, unpackOut, scalesUb,
                                           superUb, ubSrcA, ubPackA, sxAll, gLoGm, gScGm, gSupGm, expert, batch,
                                           plan.gate_super_shift);
    } else {
        PrepackActivationsG16<kGateK, GateMode>(gateA1, workUb, unpackOut, sxAll, dotUb.ReinterpretCast<float>(),
                                                batch);
        RunProjectionS8S4<kGateN, kGateK, GateMode>(gateA1, a2, bank, unpackedB1, b2, cL0, dotUb, sumsUb, unpackIn,
                                                    unpackHiIn, unpackOut, scalesUb, superUb, sxAll, gLoGm, gHiGm,
                                                    gScGm, gSupGm, expert, batch, plan.gate_super_shift, true);
    }

    constexpr uint32_t kDownSB = (kDownK / kCubeK) / kSuperBlocks;
    for (uint32_t s = 0U; s < kDepth && s < kDownSB; ++s) {
        QueueK256<kDownN, DownMode>(bank, dLoGm, dHiGm, dScGm, dSupGm, s, expert, s, kDownSB, plan.down_super_shift);
    }

    PipeBarrier<PIPE_V>();
    auto gateHalf = workUb.ReinterpretCast<half>();
    auto upHalf = gateHalf[kExpertBatch * kHidden];
    FinishGateToHalfStride8(gateHalf, sumsUb, scaledUb, batch);
    PipeBarrier<PIPE_V>();
    LocalTensor<int8_t> codes;
    LocalTensor<float> downTokSc;
    QuantizeRows(gateHalf, upHalf, dotUb.ReinterpretCast<float>(), sumsUb, superUb.ReinterpretCast<float>(), codes,
                 downTokSc, batch);
    PipeBarrier<PIPE_V>();
    Adds(scaledUb, downTokSc, 0.0f, kExpertBatch * 8U);
    PipeBarrier<PIPE_V>();

    PrepackActivationsG16<kDownK, DownMode>(downA1, codes, unpackOut, sxAll, dotUb.ReinterpretCast<float>(), batch);

    RunProjectionS8S4<kDownN, kDownK, DownMode>(downA1, a2, bank, unpackedB1, b2, cL0, dotUb, sumsUb, unpackIn,
                                                unpackHiIn, unpackOut, scalesUb, superUb, sxAll, dLoGm, dHiGm, dScGm,
                                                dSupGm, expert, batch, plan.down_super_shift, true);

    SyncPipe<PIPE_V, PIPE_S>();
    auto accRow = dotUb.ReinterpretCast<float>();
    for (uint32_t r = 0U; r < batch; ++r) {
        const uint32_t tok = static_cast<uint32_t>(waveTok[r]);
        const float factor = scaledUb.GetValue(r * 8U) * waveProb[r];
        DataCopy(accRow, accGm[static_cast<uint64_t>(tok) * kDownN], kDownN);
        SyncPipe<PIPE_MTE2, PIPE_V>();
        Axpy(accRow, sumsUb[r * kDownN], factor, kDownN);
        SyncPipe<PIPE_V, PIPE_MTE3>();
        DataCopy(accGm[static_cast<uint64_t>(tok) * kDownN], accRow, kDownN);
        SyncPipe<PIPE_MTE3, PIPE_MTE2>();
    }
    SyncPipe<PIPE_MTE3, PIPE_V>();
}

// ========================== PATH B: FP16 mad_f16f16 (cnt > 8) ==========================

__aicore__ inline void CopyL0CToUbHalf(LocalTensor<half> dst, LocalTensor<half> src, uint32_t mSize, uint16_t nSize,
                                       uint16_t srcStride)
{
    constexpr uint64_t kNoQuantNz2Nd = uint64_t{0x800} | (static_cast<uint64_t>(QuantMode_t::NoQuant) << 2);
    const uint64_t geom = (static_cast<uint64_t>(nSize) << 32) | (static_cast<uint64_t>(mSize) << 16) |
                          (static_cast<uint64_t>(nSize) << 4);
    const uint64_t conv = (kNoQuantNz2Nd << 32) | static_cast<uint64_t>(srcStride);
    copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ half*>(dst.GetPhyAddr()),
                         reinterpret_cast<__cc__ half*>(src.GetPhyAddr()), geom, conv);
}

__aicore__ inline void UnpackTileW2_8(LocalTensor<uint8_t> dstS4, LocalTensor<uint8_t> srcW2)
{
    auto* src = reinterpret_cast<__ubuf__ uint16_t*>(srcW2.GetPhyAddr());
    auto* dst = reinterpret_cast<__ubuf__ uint16_t*>(dstS4.GetPhyAddr());
    constexpr uint16_t kFracs16 = static_cast<uint16_t>(kFp16FracsPerTile);
    __VEC_SCOPE__
    {
        auto all = MicroAPI::CreateMask<uint16_t>();
        MicroAPI::RegTensor<uint16_t> mask3333;
        MicroAPI::RegTensor<int16_t> vShift2;
        MicroAPI::Duplicate(mask3333, uint16_t(0x3333), all);
        MicroAPI::Duplicate(vShift2, int16_t(2), all);
        for (uint16_t f = 0U; f < kFracs16; ++f) {
            MicroAPI::RegTensor<uint16_t> p, lo, hi;
            MicroAPI::DataCopy(p, src + static_cast<uint32_t>(f) * 128U);
            MicroAPI::And(lo, p, mask3333, all);
            MicroAPI::ShiftRight(hi, p, vShift2, all);
            MicroAPI::And(hi, hi, mask3333, all);
            MicroAPI::DataCopy(dst + static_cast<uint32_t>(f) * 256U, lo, all);
            MicroAPI::DataCopy(dst + static_cast<uint32_t>(f) * 256U + 128U, hi, all);
        }
    }
}

__aicore__ inline void UnpackTileW3_8(LocalTensor<uint8_t> dstS4, LocalTensor<uint8_t> srcLo2,
                                      LocalTensor<uint8_t> srcHi1)
{
    auto* loSrc = reinterpret_cast<__ubuf__ uint16_t*>(srcLo2.GetPhyAddr());
    auto* hiSrc = reinterpret_cast<__ubuf__ uint16_t*>(srcHi1.GetPhyAddr());
    auto* dst = reinterpret_cast<__ubuf__ uint16_t*>(dstS4.GetPhyAddr());
    constexpr uint16_t kFracs16 = static_cast<uint16_t>(kFp16FracsPerTile);
    uint32_t maskLen64 = 64U;
    __VEC_SCOPE__
    {
        auto mask64 = MicroAPI::UpdateMask<uint16_t>(maskLen64);
        MicroAPI::RegTensor<uint16_t> mask3333, mask1111, mulC;
        MicroAPI::RegTensor<int16_t> vShift1, vShift2;
        MicroAPI::Duplicate(mask3333, uint16_t(0x3333), mask64);
        MicroAPI::Duplicate(mask1111, uint16_t(0x1111), mask64);
        MicroAPI::Duplicate(mulC, uint16_t(0x000C), mask64);
        MicroAPI::Duplicate(vShift1, int16_t(1), mask64);
        MicroAPI::Duplicate(vShift2, int16_t(2), mask64);
        for (uint16_t f = 0U; f < kFracs16; ++f) {
            const uint32_t loBase = static_cast<uint32_t>(f) * 128U;
            const uint32_t dstBase = static_cast<uint32_t>(f) * 256U;
            MicroAPI::RegTensor<uint16_t> p0, p1, h, b0, b1, b2, b3, q0, q1, q2, q3;
            MicroAPI::DataCopy(p0, loSrc + loBase);
            MicroAPI::DataCopy(p1, loSrc + loBase + 64U);
            MicroAPI::DataCopy(h, hiSrc + static_cast<uint32_t>(f) * 64U);
            MicroAPI::And(q0, p0, mask3333, mask64);
            MicroAPI::And(b0, h, mask1111, mask64);
            MicroAPI::Mul(b0, b0, mulC, mask64);
            MicroAPI::Or(q0, q0, b0, mask64);
            MicroAPI::DataCopy(dst + dstBase, q0, mask64);
            MicroAPI::ShiftRight(h, h, vShift1, mask64);
            MicroAPI::And(q1, p1, mask3333, mask64);
            MicroAPI::And(b1, h, mask1111, mask64);
            MicroAPI::Mul(b1, b1, mulC, mask64);
            MicroAPI::Or(q1, q1, b1, mask64);
            MicroAPI::DataCopy(dst + dstBase + 64U, q1, mask64);
            MicroAPI::ShiftRight(h, h, vShift1, mask64);
            MicroAPI::ShiftRight(p0, p0, vShift2, mask64);
            MicroAPI::And(q2, p0, mask3333, mask64);
            MicroAPI::And(b2, h, mask1111, mask64);
            MicroAPI::Mul(b2, b2, mulC, mask64);
            MicroAPI::Or(q2, q2, b2, mask64);
            MicroAPI::DataCopy(dst + dstBase + 128U, q2, mask64);
            MicroAPI::ShiftRight(h, h, vShift1, mask64);
            MicroAPI::ShiftRight(p1, p1, vShift2, mask64);
            MicroAPI::And(q3, p1, mask3333, mask64);
            MicroAPI::And(b3, h, mask1111, mask64);
            MicroAPI::Mul(b3, b3, mulC, mask64);
            MicroAPI::Or(q3, q3, b3, mask64);
            MicroAPI::DataCopy(dst + dstBase + 192U, q3, mask64);
        }
    }
}

template <bool HasMin>
__aicore__ inline void ApplyScaleSubBlock2048(__ubuf__ half* dstH, __ubuf__ half* scBase, __ubuf__ half* mnBase)
{
    auto* scU16 = reinterpret_cast<__ubuf__ uint16_t*>(scBase);
    auto* mnU16 = reinterpret_cast<__ubuf__ uint16_t*>(mnBase);
    __VEC_SCOPE__
    {
        auto allH = MicroAPI::CreateMask<half>();
        MicroAPI::RegTensor<uint16_t> sRaw, s2_0, s2_1;
        MicroAPI::DataCopy(sRaw, scU16);
        MicroAPI::Interleave(s2_0, s2_1, sRaw, sRaw);

        MicroAPI::RegTensor<uint16_t> mRaw, m2_0, m2_1;
        if constexpr (HasMin) {
            MicroAPI::DataCopy(mRaw, mnU16);
            MicroAPI::Interleave(m2_0, m2_1, mRaw, mRaw);
        }

        for (uint16_t h2 = 0U; h2 < 2U; ++h2) {
            MicroAPI::RegTensor<uint16_t> s4_0, s4_1, m4_0, m4_1;
            if (h2 == 0U) {
                MicroAPI::Interleave(s4_0, s4_1, s2_0, s2_0);
                if constexpr (HasMin)
                    MicroAPI::Interleave(m4_0, m4_1, m2_0, m2_0);
            } else {
                MicroAPI::Interleave(s4_0, s4_1, s2_1, s2_1);
                if constexpr (HasMin)
                    MicroAPI::Interleave(m4_0, m4_1, m2_1, m2_1);
            }
            for (uint16_t h4 = 0U; h4 < 2U; ++h4) {
                MicroAPI::RegTensor<uint16_t> s8_0, s8_1, m8_0, m8_1;
                if (h4 == 0U) {
                    MicroAPI::Interleave(s8_0, s8_1, s4_0, s4_0);
                    if constexpr (HasMin)
                        MicroAPI::Interleave(m8_0, m8_1, m4_0, m4_0);
                } else {
                    MicroAPI::Interleave(s8_0, s8_1, s4_1, s4_1);
                    if constexpr (HasMin)
                        MicroAPI::Interleave(m8_0, m8_1, m4_1, m4_1);
                }
                for (uint16_t h8 = 0U; h8 < 2U; ++h8) {
                    MicroAPI::RegTensor<uint16_t> s16_0, s16_1, m16_0, m16_1;
                    if (h8 == 0U) {
                        MicroAPI::Interleave(s16_0, s16_1, s8_0, s8_0);
                        if constexpr (HasMin)
                            MicroAPI::Interleave(m16_0, m16_1, m8_0, m8_0);
                    } else {
                        MicroAPI::Interleave(s16_0, s16_1, s8_1, s8_1);
                        if constexpr (HasMin)
                            MicroAPI::Interleave(m16_0, m16_1, m8_1, m8_1);
                    }
                    const uint32_t off = (static_cast<uint32_t>(h2) * 4U + static_cast<uint32_t>(h4) * 2U +
                                          static_cast<uint32_t>(h8)) *
                                         256U;
                    auto& vs0 = reinterpret_cast<MicroAPI::RegTensor<half>&>(s16_0);
                    auto& vs1 = reinterpret_cast<MicroAPI::RegTensor<half>&>(s16_1);
                    MicroAPI::RegTensor<half> v0, v1;
                    MicroAPI::DataCopy(v0, dstH + off);
                    MicroAPI::DataCopy(v1, dstH + off + 128U);
                    MicroAPI::Mul(v0, v0, vs0, allH);
                    MicroAPI::Mul(v1, v1, vs1, allH);
                    if constexpr (HasMin) {
                        auto& vm0 = reinterpret_cast<MicroAPI::RegTensor<half>&>(m16_0);
                        auto& vm1 = reinterpret_cast<MicroAPI::RegTensor<half>&>(m16_1);
                        MicroAPI::Sub(v0, v0, vm0, allH);
                        MicroAPI::Sub(v1, v1, vm1, allH);
                    }
                    MicroAPI::DataCopy(dstH + off, v0, allH);
                    MicroAPI::DataCopy(dstH + off + 128U, v1, allH);
                }
            }
        }
    }
}

template <uint32_t N, int Mode>
__aicore__ inline void QueueK256Fp16(LocalTensor<uint8_t> bank, const GlobalTensor<uint8_t>& wLo,
                                     const GlobalTensor<uint8_t>& wHi, const GlobalTensor<uint8_t>& scales,
                                     const GlobalTensor<half>& super, uint32_t slot, uint64_t expert, uint32_t sbIdx,
                                     uint32_t numSuperBlocks, uint32_t superShift)
{
    constexpr uint32_t loBytes4 = kSuperBlocks * (N / kFractalN) * 256U;
    constexpr uint32_t hiBytes4 = (Mode == 1) ? (kSuperBlocks * (N / kFractalN) * 128U) : 0U;
    constexpr uint32_t scBytes4 = kSuperBlocks * kSubPerCube * N;
    constexpr uint32_t supElems = (Mode == 0) ? (2U * N) : N;
    const uint32_t supCount = kSuperBlocks >> superShift;
    auto dst = bank[slot * kSlotBytes];
    const uint64_t sbGlobal = expert * numSuperBlocks + sbIdx;
    CopyGmToL1Safe(dst, wLo, sbGlobal * loBytes4, loBytes4);
    if constexpr (Mode == 1) {
        CopyGmToL1Safe(dst[loBytes4], wHi, sbGlobal * hiBytes4, hiBytes4);
    }
    CopyGmToL1Safe(dst[loBytes4 + hiBytes4], scales, sbGlobal * scBytes4, scBytes4);
    CopyGmToL1Safe(dst[loBytes4 + hiBytes4 + scBytes4].ReinterpretCast<half>(), super, sbGlobal * supCount * supElems,
                   supCount * supElems);
    SetEv01<PIPE_MTE2, PIPE_MTE1>(slot);
}

template <uint32_t N, uint32_t NPass, int Mode>
__aicore__ inline void QueueK64SliceFp16(LocalTensor<uint8_t> bank, const GlobalTensor<uint8_t>& wLo,
                                         const GlobalTensor<uint8_t>& wHi, const GlobalTensor<uint8_t>& scales,
                                         const GlobalTensor<half>& super, uint32_t slot, uint64_t expert, uint32_t k64,
                                         uint32_t kBlocks, uint32_t superShift, uint32_t nOffset)
{
    auto dst = bank[slot * kSlotBytes];
    const uint64_t blkIdx = expert * kBlocks + k64;
    if constexpr (Mode == 2) {
        constexpr uint32_t wBytes = N * kCubeK;
        constexpr uint32_t scBytes = 4U * N;
        constexpr uint32_t supElems = 2U * N;
        CopyGmToL1Safe(dst, wLo, blkIdx * wBytes, wBytes);
        CopyGmToL1Safe(dst[wBytes], scales, blkIdx * scBytes, scBytes);
        const uint64_t supBlocks = kBlocks >> superShift;
        const uint64_t supIdx = expert * supBlocks + (k64 >> superShift);
        CopyGmToL1Safe(dst[wBytes + scBytes].ReinterpretCast<half>(), super, supIdx * supElems, supElems);
    } else {
        constexpr uint32_t fullLoBytes = (N / kFractalN) * 256U;
        constexpr uint32_t passLoBytes = (NPass / kFractalN) * 256U;
        constexpr uint32_t fullHiBytes = (Mode == 1) ? ((N / kFractalN) * 128U) : 0U;
        constexpr uint32_t passHiBytes = (Mode == 1) ? ((NPass / kFractalN) * 128U) : 0U;
        constexpr uint32_t passScBytes = kSubPerCube * NPass;
        constexpr uint32_t supRows = (Mode == 0) ? 2U : 1U;

        const uint64_t loOff = blkIdx * fullLoBytes + (nOffset / kFractalN) * 256U;
        CopyGmToL1Safe(dst, wLo, loOff, passLoBytes);
        if constexpr (Mode == 1) {
            const uint64_t hiOff = blkIdx * fullHiBytes + (nOffset / kFractalN) * 128U;
            CopyGmToL1Safe(dst[passLoBytes], wHi, hiOff, passHiBytes);
        }
        if constexpr (NPass == N) {
            CopyGmToL1Safe(dst[passLoBytes + passHiBytes], scales, blkIdx * (kSubPerCube * N), passScBytes);
        } else {
            DataCopyParams scP{};
            scP.blockCount = static_cast<uint16_t>(kSubPerCube);
            scP.blockLen = static_cast<uint16_t>(NPass / 32U);
            scP.srcStride = static_cast<uint16_t>((N - NPass) / 32U);
            scP.dstStride = 0U;
            DataCopy(dst[passLoBytes + passHiBytes], scales[blkIdx * (kSubPerCube * N) + nOffset], scP);
        }
        const uint64_t supBlocks = kBlocks >> superShift;
        const uint64_t supIdx = expert * supBlocks + (k64 >> superShift);
        if constexpr (NPass == N) {
            CopyGmToL1Safe(dst[passLoBytes + passHiBytes + passScBytes].ReinterpretCast<half>(), super,
                           supIdx * (supRows * N), supRows * N);
        } else {
            DataCopyParams supP{};
            supP.blockCount = static_cast<uint16_t>(supRows);
            supP.blockLen = static_cast<uint16_t>((NPass * sizeof(half)) / 32U);
            supP.srcStride = static_cast<uint16_t>(((N - NPass) * sizeof(half)) / 32U);
            supP.dstStride = 0U;
            DataCopy(dst[passLoBytes + passHiBytes + passScBytes].ReinterpretCast<half>(),
                     super[supIdx * (supRows * N) + nOffset], supP);
        }
    }
    SetEv01<PIPE_MTE2, PIPE_MTE1>(slot);
}

template <uint32_t NPass, int Mode>
__aicore__ inline void DequantTileToFp16Nz(LocalTensor<half> bFp16Ub, LocalTensor<uint8_t> wLoK64L1,
                                           LocalTensor<uint8_t> wHiK64L1, LocalTensor<uint8_t> unpackIn,
                                           LocalTensor<uint8_t> unpackHiIn, LocalTensor<uint8_t> unpackS4,
                                           LocalTensor<uint8_t> scalesUb, LocalTensor<half> superUb,
                                           LocalTensor<half> tmpHalf16K, LocalTensor<half> scMnHalf2K, uint32_t tile)
{
    const uint32_t nBase = tile * kFp16TileN;
    auto scHalf = scMnHalf2K;
    auto mnHalf = scMnHalf2K[512U];

    if (tile > 0U) {
        SyncEv0<PIPE_V, PIPE_MTE1>();
    }
    if constexpr (Mode == 2) {
        constexpr uint32_t kW8HalfStride = (NPass / kFractalN) * 512U;
        const uint32_t tileFracOff = tile * kFp16FracsPerTile * 512U;
        DataCopy(unpackIn, wLoK64L1[tileFracOff], kFp16FracsPerTile * 512U);
        DataCopy(unpackIn[kFp16FracsPerTile * 512U], wLoK64L1[kW8HalfStride + tileFracOff], kFp16FracsPerTile * 512U);
    } else {
        DataCopy(unpackIn, wLoK64L1[tile * kFp16W2TileBytes], kFp16W2TileBytes);
        if constexpr (Mode == 1) {
            DataCopy(unpackHiIn, wHiK64L1[tile * kFp16W3HiTileBytes], kFp16W3HiTileBytes);
        }
    }

    if constexpr (Mode == 0) {
        auto uLoBuf = unpackHiIn;
        auto uHiBuf = unpackHiIn[512U];
        auto* scPtr = reinterpret_cast<__ubuf__ uint16_t*>(scalesUb.GetPhyAddr());
        auto* loDst = reinterpret_cast<__ubuf__ uint16_t*>(uLoBuf.GetPhyAddr());
        auto* hiDst = reinterpret_cast<__ubuf__ uint16_t*>(uHiBuf.GetPhyAddr());
        uint32_t len64 = 64U;
        __VEC_SCOPE__
        {
            auto m64 = MicroAPI::UpdateMask<uint16_t>(len64);
            MicroAPI::RegTensor<uint16_t> mask0f0f;
            MicroAPI::RegTensor<int16_t> vShift4;
            MicroAPI::Duplicate(mask0f0f, uint16_t(0x0F0F), m64);
            MicroAPI::Duplicate(vShift4, int16_t(4), m64);
            for (uint16_t sub = 0U; sub < 4U; ++sub) {
                MicroAPI::RegTensor<uint16_t> p, lo, hi;
                MicroAPI::DataCopy(p, scPtr + ((static_cast<uint32_t>(sub) * NPass + nBase) >> 1));
                MicroAPI::And(lo, p, mask0f0f, m64);
                MicroAPI::ShiftRight(hi, p, vShift4, m64);
                MicroAPI::And(hi, hi, mask0f0f, m64);
                MicroAPI::DataCopy(loDst + static_cast<uint32_t>(sub) * 64U, lo, m64);
                MicroAPI::DataCopy(hiDst + static_cast<uint32_t>(sub) * 64U, hi, m64);
            }
        }
        PipeBarrier<PIPE_V>();
        Cast(scHalf, uLoBuf, RoundMode::CAST_NONE, 1024U);
        PipeBarrier<PIPE_V>();
        for (uint32_t sub = 0U; sub < 4U; ++sub) {
            Mul(scHalf[sub * kFp16TileN], scHalf[sub * kFp16TileN], superUb[nBase], kFp16TileN);
            Mul(mnHalf[sub * kFp16TileN], mnHalf[sub * kFp16TileN], superUb[NPass + nBase], kFp16TileN);
        }
        PipeBarrier<PIPE_V>();
    } else if constexpr (Mode == 1) {
        auto scalesS8 = scalesUb.ReinterpretCast<int8_t>();
        for (uint32_t sub = 0U; sub < 4U; ++sub) {
            Cast(scHalf[sub * kFp16TileN], scalesS8[sub * NPass + nBase], RoundMode::CAST_NONE, kFp16TileN);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t sub = 0U; sub < 4U; ++sub) {
            Mul(scHalf[sub * kFp16TileN], scHalf[sub * kFp16TileN], superUb[nBase], kFp16TileN);
        }
        PipeBarrier<PIPE_V>();
    } else {
        for (uint32_t sub32 = 0U; sub32 < 2U; ++sub32) {
            Cast(scHalf[sub32 * kFp16TileN], scalesUb[(sub32 * 2U + 0U) * NPass + nBase], RoundMode::CAST_NONE,
                 kFp16TileN);
            Cast(mnHalf[sub32 * kFp16TileN], scalesUb[(sub32 * 2U + 1U) * NPass + nBase], RoundMode::CAST_NONE,
                 kFp16TileN);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t sub32 = 0U; sub32 < 2U; ++sub32) {
            Mul(scHalf[sub32 * kFp16TileN], scHalf[sub32 * kFp16TileN], superUb[nBase], kFp16TileN);
            Mul(mnHalf[sub32 * kFp16TileN], mnHalf[sub32 * kFp16TileN], superUb[NPass + nBase], kFp16TileN);
        }
        PipeBarrier<PIPE_V>();
    }

    SyncEv0<PIPE_MTE1, PIPE_V>();

    if constexpr (Mode == 2) {
        Cast(tmpHalf16K, unpackIn.ReinterpretCast<int8_t>(), RoundMode::CAST_NONE, kFp16TileElems);
        PipeBarrier<PIPE_V>();
        DataCopyParams trP{};
        trP.blockCount = kFp16TileN;
        trP.blockLen = 1U;
        trP.srcStride = 1U;
        trP.dstStride = 0U;
        for (uint32_t sub32 = 0U; sub32 < 2U; ++sub32) {
            DataCopy(bFp16Ub[(sub32 * 2U + 0U) * 2048U], tmpHalf16K[sub32 * 4096U + 0U], trP);
            DataCopy(bFp16Ub[(sub32 * 2U + 1U) * 2048U], tmpHalf16K[sub32 * 4096U + 16U], trP);
        }
        PipeBarrier<PIPE_V>();
        auto* dstH = reinterpret_cast<__ubuf__ half*>(bFp16Ub.GetPhyAddr());
        auto* scPtr = reinterpret_cast<__ubuf__ half*>(scHalf.GetPhyAddr());
        auto* mnPtr = reinterpret_cast<__ubuf__ half*>(mnHalf.GetPhyAddr());
        for (uint32_t sub32 = 0U; sub32 < 2U; ++sub32) {
            ApplyScaleSubBlock2048<true>(dstH + (sub32 * 2U + 0U) * 2048U, scPtr + sub32 * kFp16TileN,
                                         mnPtr + sub32 * kFp16TileN);
            ApplyScaleSubBlock2048<true>(dstH + (sub32 * 2U + 1U) * 2048U, scPtr + sub32 * kFp16TileN,
                                         mnPtr + sub32 * kFp16TileN);
        }
    } else {
        if constexpr (Mode == 0) {
            UnpackTileW2_8(unpackS4, unpackIn);
        } else {
            UnpackTileW3_8(unpackS4, unpackIn, unpackHiIn);
        }
        PipeBarrier<PIPE_V>();

        auto* s4U16 = reinterpret_cast<__ubuf__ uint16_t*>(unpackS4.GetPhyAddr());
        auto* outU8 = reinterpret_cast<__ubuf__ uint8_t*>(unpackIn.GetPhyAddr());
        __VEC_SCOPE__
        {
            auto all16 = MicroAPI::CreateMask<uint16_t>();
            auto all8 = MicroAPI::CreateMask<uint8_t>();
            MicroAPI::RegTensor<uint16_t> mask0f0f, mask0808, mul1E;
            MicroAPI::RegTensor<int16_t> vShift4;
            MicroAPI::Duplicate(mask0f0f, uint16_t(0x0F0F), all16);
            MicroAPI::Duplicate(vShift4, int16_t(4), all16);
            if constexpr (Mode == 1) {
                MicroAPI::Duplicate(mask0808, uint16_t(0x0808), all16);
                MicroAPI::Duplicate(mul1E, uint16_t(0x001E), all16);
            }
            for (uint16_t blk = 0U; blk < 16U; ++blk) {
                MicroAPI::RegTensor<uint16_t> p, ev16, od16;
                MicroAPI::DataCopy(p, s4U16 + static_cast<uint32_t>(blk) * 128U);
                MicroAPI::And(ev16, p, mask0f0f, all16);
                MicroAPI::ShiftRight(od16, p, vShift4, all16);
                MicroAPI::And(od16, od16, mask0f0f, all16);
                if constexpr (Mode == 1) {
                    MicroAPI::RegTensor<uint16_t> se, so;
                    MicroAPI::And(se, ev16, mask0808, all16);
                    MicroAPI::And(so, od16, mask0808, all16);
                    MicroAPI::Mul(se, se, mul1E, all16);
                    MicroAPI::Mul(so, so, mul1E, all16);
                    MicroAPI::Or(ev16, ev16, se, all16);
                    MicroAPI::Or(od16, od16, so, all16);
                }
                auto& ev8 = reinterpret_cast<MicroAPI::RegTensor<uint8_t>&>(ev16);
                auto& od8 = reinterpret_cast<MicroAPI::RegTensor<uint8_t>&>(od16);
                MicroAPI::RegTensor<uint8_t> il0, il1;
                MicroAPI::Interleave(il0, il1, ev8, od8);
                MicroAPI::DataCopy(outU8 + static_cast<uint32_t>(blk) * 512U, il0, all8);
                MicroAPI::DataCopy(outU8 + static_cast<uint32_t>(blk) * 512U + 256U, il1, all8);
            }
        }
        PipeBarrier<PIPE_V>();
        if constexpr (Mode == 0) {
            Cast(tmpHalf16K, unpackIn, RoundMode::CAST_NONE, kFp16TileElems);
        } else {
            Cast(tmpHalf16K, unpackIn.ReinterpretCast<int8_t>(), RoundMode::CAST_NONE, kFp16TileElems);
        }
        PipeBarrier<PIPE_V>();

        DataCopyParams trP{};
        trP.blockCount = kFp16TileN;
        trP.blockLen = 1U;
        trP.srcStride = 3U;
        trP.dstStride = 0U;
        for (uint32_t sub = 0U; sub < 4U; ++sub) {
            DataCopy(bFp16Ub[sub * 2048U], tmpHalf16K[sub * 16U], trP);
        }
        PipeBarrier<PIPE_V>();

        auto* dstH = reinterpret_cast<__ubuf__ half*>(bFp16Ub.GetPhyAddr());
        auto* scPtr = reinterpret_cast<__ubuf__ half*>(scHalf.GetPhyAddr());
        auto* mnPtr = reinterpret_cast<__ubuf__ half*>(mnHalf.GetPhyAddr());
        for (uint32_t sub = 0U; sub < 4U; ++sub) {
            ApplyScaleSubBlock2048<(Mode == 0)>(dstH + sub * 2048U, scPtr + sub * kFp16TileN, mnPtr + sub * kFp16TileN);
        }
    }
}

template <uint32_t N, uint32_t NPass, uint32_t K, int Mode>
__aicore__ inline void RunL0cResidentPassFp16(
    LocalTensor<half> a1, LocalTensor<half> a2Pair, LocalTensor<half> b1Pair, LocalTensor<half> b2Pair,
    LocalTensor<uint8_t> bank, LocalTensor<half> cL0, LocalTensor<half> bFp16UbPair, LocalTensor<uint8_t> unpackIn,
    LocalTensor<uint8_t> unpackHiIn, LocalTensor<uint8_t> unpackS4, LocalTensor<uint8_t> scalesUb,
    LocalTensor<half> superUb, LocalTensor<half> tmpHalf16K, LocalTensor<half> scMnHalf2K,
    const GlobalTensor<uint8_t>& wLo, const GlobalTensor<uint8_t>& wHi, const GlobalTensor<uint8_t>& scales,
    const GlobalTensor<half>& super, uint32_t expert, uint32_t mPad, uint32_t superShift, uint32_t nOffset)
{
    constexpr uint32_t kBlocks = K / kCubeK;
    constexpr uint32_t kNumTiles = NPass / kFp16TileN;
    constexpr bool kUseK256 = (Mode != 2) && (NPass == N);
    constexpr uint32_t kNumUnits = kUseK256 ? (kBlocks / kSuperBlocks) : kBlocks;

    for (uint32_t u = 0U; u < kFp16BankDepth && u < kNumUnits; ++u) {
        if constexpr (kUseK256) {
            QueueK256Fp16<N, Mode>(bank, wLo, wHi, scales, super, u, expert, u, kNumUnits, superShift);
        } else {
            QueueK64SliceFp16<N, NPass, Mode>(bank, wLo, wHi, scales, super, u, expert, u, kBlocks, superShift,
                                              nOffset);
        }
    }

    SetEv23<PIPE_MTE3, PIPE_V>(0U);
    SetEv23<PIPE_MTE3, PIPE_V>(1U);
    SetEv45<PIPE_MTE1, PIPE_MTE3>(0U);
    SetEv45<PIPE_MTE1, PIPE_MTE3>(1U);
    SetEv67<PIPE_M, PIPE_MTE1>(0U);
    SetEv67<PIPE_M, PIPE_MTE1>(1U);

    uint32_t globalStep = 0U;
    for (uint32_t u = 0U; u < kNumUnits; ++u) {
        const uint32_t bankSlot = u & 1U;
        auto unitL1 = bank[bankSlot * kSlotBytes];
        WaitEv01<PIPE_MTE2, PIPE_MTE1>(bankSlot);

        constexpr uint32_t kSubSteps = kUseK256 ? kSuperBlocks : 1U;
        for (uint32_t sk = 0U; sk < kSubSteps; ++sk) {
            const uint32_t k64 = u * kSubSteps + sk;
            const uint32_t aSlot = k64 & 1U;
            auto a2 = a2Pair[aSlot * (kFp16WaveMax * kCubeK)];

            LocalTensor<uint8_t> wLoK64L1;
            LocalTensor<uint8_t> wHiK64L1;
            if constexpr (kUseK256) {
                constexpr uint32_t lo1 = (N / kFractalN) * 256U;
                constexpr uint32_t hi1 = (Mode == 1) ? ((N / kFractalN) * 128U) : 0U;
                constexpr uint32_t sc1 = kSubPerCube * N;
                constexpr uint32_t lo4 = kSuperBlocks * lo1;
                constexpr uint32_t hi4 = kSuperBlocks * hi1;
                constexpr uint32_t sc4 = kSuperBlocks * sc1;
                constexpr uint32_t supElems = (Mode == 0) ? (2U * N) : N;
                wLoK64L1 = unitL1[sk * lo1];
                wHiK64L1 = unitL1[lo4 + sk * hi1];
                if (k64 > 0U) {
                    SyncEv0<PIPE_V, PIPE_MTE1>();
                }
                DataCopy(scalesUb, unitL1[lo4 + hi4 + sk * sc1], sc1);
                if (sk == 0U || superShift == 0U) {
                    const uint32_t supLocal = (superShift == 0U) ? sk : 0U;
                    DataCopy(superUb, unitL1[lo4 + hi4 + sc4].ReinterpretCast<half>()[supLocal * supElems], supElems);
                }
            } else if constexpr (Mode == 2) {
                constexpr uint32_t wBytes = N * kCubeK;
                constexpr uint32_t scBytes = 4U * N;
                constexpr uint32_t supElems = 2U * N;
                wLoK64L1 = unitL1;
                wHiK64L1 = unitL1;
                if (k64 > 0U) {
                    SyncEv0<PIPE_V, PIPE_MTE1>();
                }
                DataCopy(scalesUb, unitL1[wBytes], scBytes);
                DataCopy(superUb, unitL1[wBytes + scBytes].ReinterpretCast<half>(), supElems);
            } else {
                constexpr uint32_t passLoBytes = (NPass / kFractalN) * 256U;
                constexpr uint32_t passHiBytes = (Mode == 1) ? ((NPass / kFractalN) * 128U) : 0U;
                constexpr uint32_t passScBytes = kSubPerCube * NPass;
                constexpr uint32_t supElems = (Mode == 0) ? (2U * NPass) : NPass;
                wLoK64L1 = unitL1;
                wHiK64L1 = unitL1[passLoBytes];
                if (k64 > 0U) {
                    SyncEv0<PIPE_V, PIPE_MTE1>();
                }
                DataCopy(scalesUb, unitL1[passLoBytes + passHiBytes], passScBytes);
                DataCopy(superUb, unitL1[passLoBytes + passHiBytes + passScBytes].ReinterpretCast<half>(), supElems);
            }
            SyncEv0<PIPE_MTE1, PIPE_V>();

            LoadData2DParams loadA{};
            loadA.repeatTimes = 4U;
            loadA.srcStride = static_cast<uint16_t>(mPad / 16U);
            const uint32_t a1Base = k64 * 4U * mPad * 16U;
            for (uint32_t mi = 0U; mi < mPad; mi += 16U) {
                LoadData(a2[mi * kCubeK], a1[a1Base + mi * 16U], loadA);
            }

            for (uint32_t tile = 0U; tile < kNumTiles; ++tile) {
                const uint32_t pSlot = globalStep & 1U;
                auto bFp16Ub = bFp16UbPair[pSlot * kFp16TileElems];
                auto b1Fp16 = b1Pair[pSlot * kFp16TileElems];
                auto b2 = b2Pair[pSlot * kFp16TileElems];

                WaitEv23<PIPE_MTE3, PIPE_V>(pSlot);
                DequantTileToFp16Nz<NPass, Mode>(bFp16Ub, wLoK64L1, wHiK64L1, unpackIn, unpackHiIn, unpackS4, scalesUb,
                                                 superUb, tmpHalf16K, scMnHalf2K, tile);
                SetEv23<PIPE_V, PIPE_MTE3>(pSlot);

                WaitEv23<PIPE_V, PIPE_MTE3>(pSlot);
                WaitEv45<PIPE_MTE1, PIPE_MTE3>(pSlot);
                DataCopy(b1Fp16, bFp16Ub, kFp16TileElems);
                SetEv23<PIPE_MTE3, PIPE_V>(pSlot);
                SetEv45<PIPE_MTE3, PIPE_MTE1>(pSlot);

                WaitEv45<PIPE_MTE3, PIPE_MTE1>(pSlot);
                WaitEv67<PIPE_M, PIPE_MTE1>(pSlot);
                LoadData2DParams loadB{};
                loadB.repeatTimes = static_cast<uint8_t>((kCubeK * kFp16TileN) / 256U);
                loadB.srcStride = 1U;
                LoadData(b2, b1Fp16, loadB);
                SetEv45<PIPE_MTE1, PIPE_MTE3>(pSlot);
                SetEv67<PIPE_MTE1, PIPE_M>(pSlot);

                WaitEv67<PIPE_MTE1, PIPE_M>(pSlot);
                auto cTile = cL0[tile * mPad * kFp16TileN];
                mad(reinterpret_cast<__cc__ half*>(cTile.GetPhyAddr()), reinterpret_cast<__ca__ half*>(a2.GetPhyAddr()),
                    reinterpret_cast<__cb__ half*>(b2.GetPhyAddr()), 0, static_cast<uint16_t>(mPad),
                    static_cast<uint16_t>(kCubeK), static_cast<uint16_t>(kFp16TileN), 0, false, false, (k64 == 0U));
                SetEv67<PIPE_M, PIPE_MTE1>(pSlot);

                ++globalStep;
            }
        }

        SetEv01<PIPE_MTE1, PIPE_MTE2>(bankSlot);
        if (u + kFp16BankDepth < kNumUnits) {
            WaitEv01<PIPE_MTE1, PIPE_MTE2>(bankSlot);
            if constexpr (kUseK256) {
                QueueK256Fp16<N, Mode>(bank, wLo, wHi, scales, super, bankSlot, expert, u + kFp16BankDepth, kNumUnits,
                                       superShift);
            } else {
                QueueK64SliceFp16<N, NPass, Mode>(bank, wLo, wHi, scales, super, bankSlot, expert, u + kFp16BankDepth,
                                                  kBlocks, superShift, nOffset);
            }
        } else {
            WaitEv01<PIPE_MTE1, PIPE_MTE2>(bankSlot);
        }
    }

    WaitEv23<PIPE_MTE3, PIPE_V>(0U);
    WaitEv23<PIPE_MTE3, PIPE_V>(1U);
    WaitEv45<PIPE_MTE1, PIPE_MTE3>(0U);
    WaitEv45<PIPE_MTE1, PIPE_MTE3>(1U);
    WaitEv67<PIPE_M, PIPE_MTE1>(0U);
    WaitEv67<PIPE_M, PIPE_MTE1>(1U);
    SyncEv0<PIPE_M, PIPE_FIX>();
}

__aicore__ inline void DrainDownPassToAccFp16(LocalTensor<half> cL0, LocalTensor<half> cUb, LocalTensor<float> tmpF32Ub,
                                              GlobalTensor<float>& accGm, const uint16_t* waveTok,
                                              const float* waveProb, uint32_t waveRows, uint32_t mPad, uint32_t nOffset,
                                              uint32_t nTiles)
{
    for (uint32_t tile = 0U; tile < nTiles; ++tile) {
        const uint32_t nBase = nOffset + tile * kFp16TileN;
        CopyL0CToUbHalf(cUb, cL0[tile * mPad * kFp16TileN], waveRows, kFp16TileN, static_cast<uint16_t>(mPad));
        SyncEv0<PIPE_FIX, PIPE_V>();

        for (uint32_t r = 0U; r < waveRows; ++r) {
            const uint32_t tok = static_cast<uint32_t>(waveTok[r]);
            const float prob = waveProb[r];
            auto accBuf = tmpF32Ub;
            auto cRowF32 = tmpF32Ub[kFp16TileN];
            DataCopy(accBuf, accGm[static_cast<uint64_t>(tok) * kDownN + nBase], kFp16TileN);
            Cast(cRowF32, cUb[r * kFp16TileN], RoundMode::CAST_NONE, kFp16TileN);
            SyncEv0<PIPE_MTE2, PIPE_V>();
            PipeBarrier<PIPE_V>();
            Axpy(accBuf, cRowF32, prob, kFp16TileN);
            SyncEv0<PIPE_V, PIPE_MTE3>();
            DataCopy(accGm[static_cast<uint64_t>(tok) * kDownN + nBase], accBuf, kFp16TileN);
            SyncEv0<PIPE_MTE3, PIPE_MTE2>();
        }
        SyncEv0<PIPE_V, PIPE_FIX>();
    }
    SyncEv0<PIPE_FIX, PIPE_M>();
}

template <int GateMode, int DownMode>
__aicore__ __attribute__((noinline)) void ExecuteExpertWaveFp16(
    const Qwen4MoeRoutedQ3kTiling& plan, LocalTensor<uint8_t> l1Pool, LocalTensor<uint8_t> l0aPool,
    LocalTensor<uint8_t> l0bPool, LocalTensor<uint8_t> l0cPool, LocalTensor<uint8_t> ubScratch,
    const GlobalTensor<half>& actGm, const GlobalTensor<uint8_t>& gLoGm, const GlobalTensor<uint8_t>& gHiGm,
    const GlobalTensor<uint8_t>& gScGm, const GlobalTensor<half>& gSupGm, const GlobalTensor<uint8_t>& dLoGm,
    const GlobalTensor<uint8_t>& dHiGm, const GlobalTensor<uint8_t>& dScGm, const GlobalTensor<half>& dSupGm,
    GlobalTensor<float>& accGm, const uint16_t* waveTok, const float* waveProb, uint32_t expert, uint32_t waveRows)
{
    // Slice shared on-chip pools for FP16 branch
    constexpr uint32_t kA1GateOff = 0U;
    constexpr uint32_t kA1DownOff = kA1GateOff + kFp16WaveMax * kGateK * sizeof(half); // 256 KiB
    constexpr uint32_t kB1PairOff = kA1DownOff + kFp16WaveMax * kDownK * sizeof(half); // 320 KiB
    constexpr uint32_t kBankOff = kB1PairOff + 2U * kFp16TileElems * sizeof(half);     // 352 KiB
    static_assert(kBankOff + kFp16BankDepth * kSlotBytes <= kL1PoolBytes, "FP16 L1 slice overflow");

    auto a1Gate = l1Pool[kA1GateOff].ReinterpretCast<half>();
    auto a1Down = l1Pool[kA1DownOff].ReinterpretCast<half>();
    auto b1Pair = l1Pool[kB1PairOff].ReinterpretCast<half>();
    auto bank = l1Pool[kBankOff];

    auto a2Pair = l0aPool.ReinterpretCast<half>();
    auto b2Pair = l0bPool.ReinterpretCast<half>();
    auto cL0 = l0cPool.ReinterpretCast<half>();

    constexpr uint32_t kCUbOff = 0U;
    constexpr uint32_t kBFp16PairOff = kCUbOff + kFp16WaveMax * kFp16TileN * sizeof(half); // 16 KiB
    constexpr uint32_t kTmpH16KOff = kBFp16PairOff + 2U * kFp16TileElems * sizeof(half);   // 48 KiB
    constexpr uint32_t kUnpInOff = kTmpH16KOff + kFp16TileElems * sizeof(half);            // 64 KiB
    constexpr uint32_t kUnpHiOff = kUnpInOff + 8192U;                                      // 72 KiB
    constexpr uint32_t kUnpS4Off = kUnpHiOff + kFp16W3HiTileBytes;                         // 73 KiB
    constexpr uint32_t kScUbOff = kUnpS4Off + kFp16S4TileBytes;                            // 77 KiB
    constexpr uint32_t kSupUbOff = kScUbOff + kSubPerCube * kDownN;                        // 85 KiB
    constexpr uint32_t kScMnOff = kSupUbOff + 2U * kDownN * sizeof(half);                  // 93 KiB
    static_assert(kScMnOff + 1024U * sizeof(half) <= kUbScratchBytes, "FP16 UB slice overflow");

    auto cUb = ubScratch[kCUbOff].ReinterpretCast<half>();
    auto bFp16UbPair = ubScratch[kBFp16PairOff].ReinterpretCast<half>();
    auto tmpHalf16K = ubScratch[kTmpH16KOff].ReinterpretCast<half>();
    auto unpackIn = ubScratch[kUnpInOff];
    auto unpackHiIn = ubScratch[kUnpHiOff];
    auto unpackS4 = ubScratch[kUnpS4Off];
    auto scalesUb = ubScratch[kScUbOff];
    auto superUb = ubScratch[kSupUbOff].ReinterpretCast<half>();
    auto scMnHalf2K = ubScratch[kScMnOff].ReinterpretCast<half>();

    const uint32_t mPad = (waveRows + 15U) & ~15U;

    DataCopyParams gatherA{};
    gatherA.blockCount = kGateK / 16U;
    gatherA.blockLen = 1U;
    gatherA.srcStride = 0U;
    gatherA.dstStride = static_cast<uint16_t>(mPad - 1U);
    for (uint32_t r = 0U; r < waveRows; ++r) {
        const uint32_t tok = static_cast<uint32_t>(waveTok[r]);
        DataCopy(a1Gate[r * 16U], actGm[static_cast<uint64_t>(tok) * kGateK], gatherA);
    }
    SyncEv0<PIPE_MTE2, PIPE_MTE1>();

    RunL0cResidentPassFp16<kGateN, kGateN, kGateK, GateMode>(
        a1Gate, a2Pair, b1Pair, b2Pair, bank, cL0, bFp16UbPair, unpackIn, unpackHiIn, unpackS4, scalesUb, superUb,
        tmpHalf16K, scMnHalf2K, gLoGm, gHiGm, gScGm, gSupGm, expert, mPad, plan.gate_super_shift, 0U);

    auto gateUb = bFp16UbPair;
    auto upUb = bFp16UbPair[kFp16TileElems];
    auto gF32 = cUb.ReinterpretCast<float>();
    auto uF32 = gF32[1024U];
    auto sigF32 = gF32[2048U];
    auto actChunkH = tmpHalf16K;

    for (uint32_t subT = 0U; subT < 4U; ++subT) {
        CopyL0CToUbHalf(gateUb, cL0[subT * mPad * kFp16TileN], waveRows, kFp16TileN, static_cast<uint16_t>(mPad));
        CopyL0CToUbHalf(upUb, cL0[(subT + 4U) * mPad * kFp16TileN], waveRows, kFp16TileN, static_cast<uint16_t>(mPad));
        SyncEv0<PIPE_FIX, PIPE_V>();

        for (uint32_t r0 = 0U; r0 < waveRows; r0 += 8U) {
            const uint32_t cnt = (waveRows - r0 < 8U) ? (waveRows - r0) : 8U;
            const uint32_t elems = cnt * kFp16TileN;
            Cast(gF32, gateUb[r0 * kFp16TileN], RoundMode::CAST_NONE, elems);
            Cast(uF32, upUb[r0 * kFp16TileN], RoundMode::CAST_NONE, elems);
            PipeBarrier<PIPE_V>();
            Muls(sigF32, gF32, -1.0f, elems);
            PipeBarrier<PIPE_V>();
            Exp(sigF32, sigF32, elems);
            PipeBarrier<PIPE_V>();
            Adds(sigF32, sigF32, 1.0f, elems);
            PipeBarrier<PIPE_V>();
            Reciprocal(sigF32, sigF32, elems);
            PipeBarrier<PIPE_V>();
            Mul(gF32, gF32, sigF32, elems);
            PipeBarrier<PIPE_V>();
            Mul(gF32, gF32, uF32, elems);
            PipeBarrier<PIPE_V>();
            Cast(actChunkH, gF32, RoundMode::CAST_RINT, elems);
            SyncEv0<PIPE_V, PIPE_MTE3>();

            DataCopyParams st{};
            st.blockCount = kFp16TileN / 16U;
            st.blockLen = 1U;
            st.srcStride = 0U;
            st.dstStride = static_cast<uint16_t>(mPad - 1U);
            const uint32_t kBaseOff = subT * 8U * mPad * 16U;
            for (uint32_t i = 0U; i < cnt; ++i) {
                DataCopy(a1Down[kBaseOff + (r0 + i) * 16U], actChunkH[i * kFp16TileN], st);
            }
            SyncEv0<PIPE_MTE3, PIPE_V>();
        }
        SyncEv0<PIPE_V, PIPE_FIX>();
    }
    SyncEv0<PIPE_MTE3, PIPE_MTE1>();
    SyncEv0<PIPE_FIX, PIPE_M>();

    if (mPad <= 32U) {
        RunL0cResidentPassFp16<kDownN, kDownN, kDownK, DownMode>(
            a1Down, a2Pair, b1Pair, b2Pair, bank, cL0, bFp16UbPair, unpackIn, unpackHiIn, unpackS4, scalesUb, superUb,
            tmpHalf16K, scMnHalf2K, dLoGm, dHiGm, dScGm, dSupGm, expert, mPad, plan.down_super_shift, 0U);
        DrainDownPassToAccFp16(cL0, cUb, tmpHalf16K.ReinterpretCast<float>(), accGm, waveTok, waveProb, waveRows, mPad,
                               0U, kDownN / kFp16TileN);
    } else {
        for (uint32_t halfPass = 0U; halfPass < 2U; ++halfPass) {
            const uint32_t nOff = halfPass * 1024U;
            RunL0cResidentPassFp16<kDownN, 1024U, kDownK, DownMode>(
                a1Down, a2Pair, b1Pair, b2Pair, bank, cL0, bFp16UbPair, unpackIn, unpackHiIn, unpackS4, scalesUb,
                superUb, tmpHalf16K, scMnHalf2K, dLoGm, dHiGm, dScGm, dSupGm, expert, mPad, plan.down_super_shift,
                nOff);
            DrainDownPassToAccFp16(cL0, cUb, tmpHalf16K.ReinterpretCast<float>(), accGm, waveTok, waveProb, waveRows,
                                   mPad, nOff, 1024U / kFp16TileN);
        }
    }
}

template <int GateMode, int DownMode>
__aicore__ inline void DispatchExpertWave(
    bool useFp16, const Qwen4MoeRoutedQ3kTiling& plan, LocalTensor<uint8_t> l1Pool, LocalTensor<uint8_t> l0aPool,
    LocalTensor<uint8_t> l0bPool, LocalTensor<uint8_t> l0cPool, LocalTensor<uint8_t> ubScratch,
    const GlobalTensor<half>& actGm, const GlobalTensor<uint8_t>& gLoGm, const GlobalTensor<uint8_t>& gHiGm,
    const GlobalTensor<uint8_t>& gScGm, const GlobalTensor<half>& gSupGm, const GlobalTensor<uint8_t>& dLoGm,
    const GlobalTensor<uint8_t>& dHiGm, const GlobalTensor<uint8_t>& dScGm, const GlobalTensor<half>& dSupGm,
    GlobalTensor<float>& accGm, const uint16_t* waveTok, const float* waveProb, uint32_t expert, uint32_t waveRows)
{
    if (useFp16) {
        ExecuteExpertWaveFp16<GateMode, DownMode>(plan, l1Pool, l0aPool, l0bPool, l0cPool, ubScratch, actGm, gLoGm,
                                                  gHiGm, gScGm, gSupGm, dLoGm, dHiGm, dScGm, dSupGm, accGm, waveTok,
                                                  waveProb, expert, waveRows);
    } else {
        ExecuteExpertBatchS8S4<GateMode, DownMode>(plan, l1Pool, l0aPool, l0bPool, l0cPool, ubScratch, actGm, gLoGm,
                                                   gHiGm, gScGm, gSupGm, dLoGm, dHiGm, dScGm, dSupGm, accGm, waveTok,
                                                   waveProb, expert, waveRows);
    }
}

// ========================== Hybrid Top-Level Dispatcher ==========================

template <int GateMode, int DownMode>
__aicore__ inline void RunRoutedKernel(const Qwen4MoeRoutedQ3kTiling& plan, GM_ADDR activation, GM_ADDR gateWLo,
                                       GM_ADDR gateWHi, GM_ADDR gateScales, GM_ADDR gateSuper, GM_ADDR downWLo,
                                       GM_ADDR downWHi, GM_ADDR downScales, GM_ADDR downSuper, GM_ADDR expertIds,
                                       GM_ADDR probabilities, GM_ADDR lastLiveRow, GM_ADDR sharedDown,
                                       GM_ADDR sharedGate, GM_ADDR result, GM_ADDR workspace)
{
    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    LocalMemAllocator<Hardware::UB> ub;

    const auto l1Pool = l1.Alloc<TPosition::A1, uint8_t, kL1PoolBytes>();
    const auto l0aPool = l0a.Alloc<TPosition::A2, uint8_t, kL0aPoolBytes>();
    const auto l0bPool = l0b.Alloc<TPosition::B2, uint8_t, kL0bPoolBytes>();
    const auto l0cPool = l0c.Alloc<TPosition::CO1, uint8_t, kL0cPoolBytes>();
    const auto ubScratch = ub.Alloc<TPosition::VECCALC, uint8_t, kUbScratchBytes>();
    const auto metaUb = ub.Alloc<TPosition::VECCALC, int32_t, 1024U>();
    const auto probUb = ub.Alloc<TPosition::VECCALC, half, 1024U>();

    GlobalTensor<half> actGm, sharedDnGm, sharedGtGm, outGm, gSupGm, dSupGm;
    GlobalTensor<uint8_t> gLoGm, gHiGm, gScGm, dLoGm, dHiGm, dScGm;
    GlobalTensor<int32_t> eIdsGm, liveGm;
    GlobalTensor<half> probsGm;
    GlobalTensor<float> accGm;

    actGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(activation));
    gLoGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(gateWLo));
    gHiGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(gateWHi));
    gScGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(gateScales));
    gSupGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gateSuper));
    dLoGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(downWLo));
    dHiGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(downWHi));
    dScGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(downScales));
    dSupGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(downSuper));
    eIdsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(expertIds));
    probsGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(probabilities));
    if (plan.has_last_live_row)
        liveGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lastLiveRow));
    if (plan.has_shared) {
        sharedDnGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(sharedDown));
        sharedGtGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(sharedGate));
    }
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(result));
    accGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));

    uint32_t liveRows = plan.m_tokens;
    if (plan.has_last_live_row) {
        DataCopy(metaUb, liveGm, 8U);
        SyncPipe<PIPE_MTE2, PIPE_S>();
        const int32_t last = metaUb.GetValue(0);
        if (last >= 0 && static_cast<uint32_t>(last + 1) < liveRows) {
            liveRows = static_cast<uint32_t>(last + 1);
        }
    }

    auto shRowHalf = ubScratch.ReinterpretCast<half>();
    auto tmpF32 = ubScratch[16384U].ReinterpretCast<float>();
    if (plan.has_shared) {
        for (uint32_t r0 = 0U; r0 < liveRows; r0 += 256U) {
            const uint32_t cnt = (liveRows - r0 < 256U) ? (liveRows - r0) : 256U;
            const uint32_t alignedCnt = (cnt + 15U) & ~15U;
            DataCopy(probUb, sharedGtGm[r0], alignedCnt);
            SyncPipe<PIPE_MTE2, PIPE_S>();
            for (uint32_t i = 0U; i < cnt; ++i) {
                const uint32_t r = r0 + i;
                const float sg = static_cast<float>(probUb.GetValue(i));
                DataCopy(shRowHalf, sharedDnGm[static_cast<uint64_t>(r) * kGateK], kGateK);
                SyncPipe<PIPE_MTE2, PIPE_V>();
                Cast(tmpF32, shRowHalf, RoundMode::CAST_NONE, kGateK);
                PipeBarrier<PIPE_V>();
                Muls(tmpF32, tmpF32, sg, kGateK);
                SyncPipe<PIPE_V, PIPE_MTE3>();
                DataCopy(accGm[static_cast<uint64_t>(r) * kGateK], tmpF32, kGateK);
                SyncPipe<PIPE_MTE3, PIPE_MTE2>();
            }
        }
    } else {
        Duplicate(tmpF32, 0.0f, kGateK);
        SyncPipe<PIPE_V, PIPE_MTE3>();
        for (uint32_t r = 0U; r < liveRows; ++r) {
            DataCopy(accGm[static_cast<uint64_t>(r) * kGateK], tmpF32, kGateK);
        }
        SyncPipe<PIPE_MTE3, PIPE_V>();
    }

    uint32_t counts[256];
    for (uint32_t e = 0U; e < plan.num_experts; ++e)
        counts[e] = 0U;

    const uint32_t topK = plan.top_k;
    const uint32_t rowsPerBatch = (1024U / topK) & ~15U;
    const uint32_t batchStep = (rowsPerBatch > 0U) ? rowsPerBatch : 16U;
    for (uint32_t r0 = 0U; r0 < liveRows; r0 += batchStep) {
        const uint32_t cnt = (liveRows - r0 < batchStep) ? (liveRows - r0) : batchStep;
        const uint32_t elems = ((cnt * topK) + 15U) & ~15U;
        DataCopy(metaUb, eIdsGm[r0 * topK], elems);
        SyncPipe<PIPE_MTE2, PIPE_S>();
        for (uint32_t i = 0U; i < cnt * topK; ++i) {
            const uint32_t e = static_cast<uint32_t>(metaUb.GetValue(i));
            if (e < plan.num_experts)
                ++counts[e];
        }
    }

    uint16_t waveTok[kFp16WaveMax];
    float waveProb[kFp16WaveMax];

    if (liveRows * topK <= 1024U) {
        const uint32_t totalElems = ((liveRows * topK) + 15U) & ~15U;
        DataCopy(metaUb, eIdsGm, totalElems);
        DataCopy(probUb, probsGm, totalElems);
        SyncPipe<PIPE_MTE2, PIPE_S>();

        for (uint32_t e = 0U; e < plan.num_experts; ++e) {
            const uint32_t eCnt = counts[e];
            if (eCnt == 0U)
                continue;
            const bool useFp16 = (eCnt > kHybridThreshold);
            const uint32_t waveCap = useFp16 ? kFp16WaveMax : kExpertBatch;
            uint32_t waveRows = 0U;
            for (uint32_t r = 0U; r < liveRows; ++r) {
                for (uint32_t k = 0U; k < topK; ++k) {
                    const uint32_t idx = r * topK + k;
                    if (static_cast<uint32_t>(metaUb.GetValue(idx)) == e) {
                        waveTok[waveRows] = static_cast<uint16_t>(r);
                        waveProb[waveRows] = static_cast<float>(probUb.GetValue(idx));
                        ++waveRows;
                        if (waveRows == waveCap) {
                            DispatchExpertWave<GateMode, DownMode>(
                                useFp16, plan, l1Pool, l0aPool, l0bPool, l0cPool, ubScratch, actGm, gLoGm, gHiGm, gScGm,
                                gSupGm, dLoGm, dHiGm, dScGm, dSupGm, accGm, waveTok, waveProb, e, waveRows);
                            waveRows = 0U;
                        }
                    }
                }
            }
            if (waveRows > 0U) {
                DispatchExpertWave<GateMode, DownMode>(useFp16, plan, l1Pool, l0aPool, l0bPool, l0cPool, ubScratch,
                                                       actGm, gLoGm, gHiGm, gScGm, gSupGm, dLoGm, dHiGm, dScGm, dSupGm,
                                                       accGm, waveTok, waveProb, e, waveRows);
            }
        }
    } else {
        for (uint32_t e = 0U; e < plan.num_experts; ++e) {
            const uint32_t eCnt = counts[e];
            if (eCnt == 0U)
                continue;
            const bool useFp16 = (eCnt > kHybridThreshold);
            const uint32_t waveCap = useFp16 ? kFp16WaveMax : kExpertBatch;
            uint32_t waveRows = 0U;
            uint32_t found = 0U;
            for (uint32_t r0 = 0U; r0 < liveRows && found < eCnt; r0 += batchStep) {
                const uint32_t cnt = (liveRows - r0 < batchStep) ? (liveRows - r0) : batchStep;
                const uint32_t elems = ((cnt * topK) + 15U) & ~15U;
                DataCopy(metaUb, eIdsGm[r0 * topK], elems);
                DataCopy(probUb, probsGm[r0 * topK], elems);
                SyncPipe<PIPE_MTE2, PIPE_S>();
                for (uint32_t i = 0U; i < cnt && found < eCnt; ++i) {
                    for (uint32_t k = 0U; k < topK; ++k) {
                        const uint32_t idx = i * topK + k;
                        if (static_cast<uint32_t>(metaUb.GetValue(idx)) == e) {
                            waveTok[waveRows] = static_cast<uint16_t>(r0 + i);
                            waveProb[waveRows] = static_cast<float>(probUb.GetValue(idx));
                            ++waveRows;
                            ++found;
                            if (waveRows == waveCap) {
                                DispatchExpertWave<GateMode, DownMode>(
                                    useFp16, plan, l1Pool, l0aPool, l0bPool, l0cPool, ubScratch, actGm, gLoGm, gHiGm,
                                    gScGm, gSupGm, dLoGm, dHiGm, dScGm, dSupGm, accGm, waveTok, waveProb, e, waveRows);
                                waveRows = 0U;
                            }
                        }
                    }
                }
            }
            if (waveRows > 0U) {
                DispatchExpertWave<GateMode, DownMode>(useFp16, plan, l1Pool, l0aPool, l0bPool, l0cPool, ubScratch,
                                                       actGm, gLoGm, gHiGm, gScGm, gSupGm, dLoGm, dHiGm, dScGm, dSupGm,
                                                       accGm, waveTok, waveProb, e, waveRows);
            }
        }
    }

    for (uint32_t r = 0U; r < liveRows; ++r) {
        DataCopy(tmpF32, accGm[static_cast<uint64_t>(r) * kGateK], kGateK);
        SyncPipe<PIPE_MTE2, PIPE_V>();
        Cast(shRowHalf, tmpF32, RoundMode::CAST_RINT, kGateK);
        SyncPipe<PIPE_V, PIPE_MTE3>();
        DataCopy(outGm[static_cast<uint64_t>(r) * kGateK], shRowHalf, kGateK);
        SyncPipe<PIPE_MTE3, PIPE_V>();
        SyncPipe<PIPE_MTE3, PIPE_MTE2>();
    }
    if (liveRows < plan.m_tokens) {
        Duplicate(shRowHalf, static_cast<half>(0.0f), kGateK);
        SyncPipe<PIPE_V, PIPE_MTE3>();
        for (uint32_t r = liveRows; r < plan.m_tokens; ++r) {
            DataCopy(outGm[static_cast<uint64_t>(r) * kGateK], shRowHalf, kGateK);
        }
    }
    PipeBarrier<PIPE_MTE3>();
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
}
} // namespace

extern "C" __global__ __aicore__ void moe_routed_swiglu_down_q3k_local_lm(
    GM_ADDR activation, GM_ADDR gateWLo, GM_ADDR gateWHi, GM_ADDR gateScales, GM_ADDR gateSuper, GM_ADDR downWLo,
    GM_ADDR downWHi, GM_ADDR downScales, GM_ADDR downSuper, GM_ADDR expertIds, GM_ADDR probabilities,
    GM_ADDR lastLiveRow, GM_ADDR sharedDown, GM_ADDR sharedGate, GM_ADDR result, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(Qwen4MoeRoutedQ3kTiling);
    GET_TILING_DATA(plan, tiling);
    if (plan.m_tokens == 0U || plan.num_experts == 0U)
        return;
    InitSocState();
    set_loop3_para(1ULL);
    if (TILING_KEY_IS(TILING_KEY_ROUTED_Q3K_W2W2)) {
        RunRoutedKernel<0, 0>(plan, activation, gateWLo, gateWHi, gateScales, gateSuper, downWLo, downWHi, downScales,
                              downSuper, expertIds, probabilities, lastLiveRow, sharedDown, sharedGate, result,
                              workspace);
    } else if (TILING_KEY_IS(TILING_KEY_ROUTED_Q3K_W2W3)) {
        RunRoutedKernel<0, 1>(plan, activation, gateWLo, gateWHi, gateScales, gateSuper, downWLo, downWHi, downScales,
                              downSuper, expertIds, probabilities, lastLiveRow, sharedDown, sharedGate, result,
                              workspace);
    } else if (TILING_KEY_IS(TILING_KEY_ROUTED_Q3K_W3W3)) {
        RunRoutedKernel<1, 1>(plan, activation, gateWLo, gateWHi, gateScales, gateSuper, downWLo, downWHi, downScales,
                              downSuper, expertIds, probabilities, lastLiveRow, sharedDown, sharedGate, result,
                              workspace);
    } else if (TILING_KEY_IS(TILING_KEY_ROUTED_Q3K_W3W2)) {
        RunRoutedKernel<1, 0>(plan, activation, gateWLo, gateWHi, gateScales, gateSuper, downWLo, downWHi, downScales,
                              downSuper, expertIds, probabilities, lastLiveRow, sharedDown, sharedGate, result,
                              workspace);
    } else if (TILING_KEY_IS(TILING_KEY_ROUTED_Q3K_W8W2)) {
        RunRoutedKernel<2, 0>(plan, activation, gateWLo, gateWHi, gateScales, gateSuper, downWLo, downWHi, downScales,
                              downSuper, expertIds, probabilities, lastLiveRow, sharedDown, sharedGate, result,
                              workspace);
    }
}
