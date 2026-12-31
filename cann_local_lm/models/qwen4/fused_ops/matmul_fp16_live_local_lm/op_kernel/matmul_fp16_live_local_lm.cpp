// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#include "kernel_operator.h"
#include "qwen4_fp16_prefill_live_matmul_contract.h"

namespace {
using namespace AscendC;
using namespace qwen4_fp16_prefill_live;

constexpr uint32_t kA1SlotElems = kMTile * kChunkK;       // 32768 halfs = 64 KiB
constexpr uint32_t kB1SlotElems = kChunkK * kMaxDualN;    // 81920 halfs = 160 KiB
constexpr uint32_t kA2SlotElems = kMTile * kTileK;        // 8192 halfs  = 16 KiB
constexpr uint32_t kB2SlotElems = kTileK * kMaxNTile;     // 16384 halfs = 32 KiB
constexpr uint32_t kL0cSlotElems = kMTile * kMaxNTile;    // 32768 halfs = 64 KiB (2 slots = 128 KiB)
constexpr uint32_t kL0cElems = 2U * kL0cSlotElems;        // 65536 halfs = 128 KiB
constexpr uint32_t kDualHalfL0c = 2U * kMDualTile * 160U; // 30720 halfs = 60 KiB
static_assert(2U * kDualHalfL0c <= kL0cElems);

// Raw CCE compile-time-literal flag helpers -> guaranteed 0 register-form WAIT_FLAG instructions!
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Wait01(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else {
        wait_flag(Src, Dst, EVENT_ID1);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set01(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else {
        set_flag(Src, Dst, EVENT_ID1);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Wait23(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(Src, Dst, EVENT_ID2);
    } else {
        wait_flag(Src, Dst, EVENT_ID3);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set23(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(Src, Dst, EVENT_ID2);
    } else {
        set_flag(Src, Dst, EVENT_ID3);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Wait45(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(Src, Dst, EVENT_ID4);
    } else {
        wait_flag(Src, Dst, EVENT_ID5);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set45(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(Src, Dst, EVENT_ID4);
    } else {
        set_flag(Src, Dst, EVENT_ID5);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Wait012(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else if (slot == 1U) {
        wait_flag(Src, Dst, EVENT_ID1);
    } else {
        wait_flag(Src, Dst, EVENT_ID2);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set012(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else if (slot == 1U) {
        set_flag(Src, Dst, EVENT_ID1);
    } else {
        set_flag(Src, Dst, EVENT_ID2);
    }
}

__aicore__ inline uint32_t CeilDivU(uint32_t a, uint32_t b) { return (a + b - 1U) / b; }

__aicore__ inline uint32_t MinU(uint32_t a, uint32_t b) { return (a < b) ? a : b; }

__aicore__ inline int32_t ReadLastLiveRow(GM_ADDR lastLiveAddr)
{
    LocalMemAllocator<Hardware::UB> ub;
    auto buf = ub.Alloc<int32_t>(8U);
    GlobalTensor<int32_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lastLiveAddr), 1U);
    DataCopyExtParams copyParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0};
    DataCopyPad(buf, gm, copyParams, padParams);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    return buf.GetValue(0);
}

__aicore__ inline void ZeroTail(GlobalTensor<half> dst, uint64_t count)
{
    constexpr uint32_t kZeroElems = 4096U;
    LocalMemAllocator<Hardware::UB> ub;
    auto zeros = ub.Alloc<half>(kZeroElems);
    Duplicate(zeros, static_cast<half>(0.0f), kZeroElems);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    for (uint64_t offset = 0U; offset < count; offset += kZeroElems) {
        const uint64_t remaining = count - offset;
        DataCopy(dst[offset], zeros, remaining < kZeroElems ? static_cast<uint32_t>(remaining) : kZeroElems);
    }
    PipeBarrier<PIPE_MTE3>();
}

__aicore__ inline Nd2NzParams MakePackA(uint16_t rows, uint16_t cols, uint16_t srcStride, uint16_t alignedM)
{
    Nd2NzParams p{};
    p.ndNum = 1U;
    p.nValue = rows;
    p.dValue = cols;
    p.srcDValue = srcStride;
    p.dstNzC0Stride = alignedM;
    p.dstNzNStride = 1U;
    return p;
}

__aicore__ inline DataCopyParams LinearB(uint32_t elems)
{
    DataCopyParams p{};
    p.blockCount = static_cast<uint16_t>(elems / 512U);
    p.blockLen = 32U;
    p.srcStride = 0U;
    p.dstStride = 0U;
    return p;
}

__aicore__ inline void LoadLeft64(LocalTensor<half> a2Cur, LocalTensor<half> a1Sub, uint32_t mFrac)
{
    const LoadData2DParams ld{0U, static_cast<uint8_t>(mFrac / kFractal), 1U, 0U, 3U, false, 0U};
#pragma unroll 4
    for (uint32_t k = 0U; k < 4U; ++k) {
        LoadData(a2Cur[k * 256U], a1Sub[k * mFrac * kFractal], ld);
    }
}

__aicore__ inline void LoadRight64(LocalTensor<half> b2Cur, LocalTensor<half> b1Sub, uint32_t nCur)
{
    LoadData2dTransposeParams loadB{};
    loadB.repeatTimes = static_cast<uint8_t>(nCur / kFractal);
    loadB.srcStride = static_cast<uint16_t>(kTileK / kFractal); // 4
#pragma unroll 4
    for (uint32_t inner = 0U; inner < kTileK; inner += kFractal) {
        LoadDataWithTranspose(b2Cur[inner * nCur], b1Sub[inner * kFractal], loadB);
    }
}

// Path 1: Entire B matrix resident in L1 (<= 512 KiB).
__aicore__ inline void RunBResidentL1(GlobalTensor<half> xGm, GlobalTensor<half> wGm, GlobalTensor<half> yGm,
                                      uint32_t liveRows, uint32_t kSize, uint32_t nSize)
{
    const uint32_t bElems = kSize * nSize;
    const uint32_t bBytes = bElems * sizeof(half);
    const uint32_t maxAChunkK = (bBytes <= 256U * 1024U) ? 1024U : 512U;
    const uint32_t aChunkK = MinU(kSize, maxAChunkK);
    const uint32_t aSlotElems = kMTile * aChunkK;

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    auto b1Buf = l1.Alloc<TPosition::B1, half>(bElems);
    auto a1Buf = l1.Alloc<TPosition::A1, half>(2U * aSlotElems);
    auto a2Buf = l0a.Alloc<TPosition::A2, half, 2U * kA2SlotElems>();
    auto b2Buf = l0b.Alloc<TPosition::B2, half, 2U * kB2SlotElems>();
    auto accL0 = l0c.Alloc<TPosition::CO1, half, kL0cElems>();

    DataCopy(b1Buf, wGm, LinearB(bElems));
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);

    const uint32_t mTiles = CeilDivU(liveRows, kMTile);
    const uint32_t kChunks = CeilDivU(kSize, aChunkK);
    const uint32_t totalTasks = mTiles * kChunks;

    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);

    auto queueA = [&](uint32_t task) __aicore__ {
        const uint32_t aSlot = task & 1U;
        const uint32_t mTile = task / kChunks;
        const uint32_t ch = task % kChunks;
        const uint32_t m0 = mTile * kMTile;
        const uint32_t validRows = MinU(kMTile, liveRows - m0);
        const uint32_t mFrac = CeilDivU(validRows, kFractal) * kFractal;
        const uint32_t kBase = ch * aChunkK;
        const uint32_t kLen = MinU(aChunkK, kSize - kBase);
        Wait45<PIPE_MTE1, PIPE_MTE2>(aSlot);
        DataCopy(a1Buf[aSlot * aSlotElems], xGm[static_cast<uint64_t>(m0) * kSize + kBase],
                 MakePackA(static_cast<uint16_t>(validRows), static_cast<uint16_t>(kLen), static_cast<uint16_t>(kSize),
                           static_cast<uint16_t>(mFrac)));
        Set45<PIPE_MTE2, PIPE_MTE1>(aSlot);
    };

    queueA(0U);
    uint32_t subGlobal = 0U;

    for (uint32_t task = 0U; task < totalTasks; ++task) {
        const uint32_t aSlot = task & 1U;
        const uint32_t mTile = task / kChunks;
        const uint32_t ch = task % kChunks;
        const uint32_t m0 = mTile * kMTile;
        const uint32_t validRows = MinU(kMTile, liveRows - m0);
        const uint32_t mFrac = CeilDivU(validRows, kFractal) * kFractal;
        const uint32_t kBase = ch * aChunkK;
        const uint32_t kLen = MinU(aChunkK, kSize - kBase);
        const uint32_t nSubs = kLen / kTileK;
        const uint32_t cSlot = mTile & 1U;

        Wait45<PIPE_MTE2, PIPE_MTE1>(aSlot);
        if (task + 1U < totalTasks) {
            queueA(task + 1U);
        }

        auto a1Chunk = a1Buf[aSlot * aSlotElems];
        auto accCur = accL0[cSlot * kL0cSlotElems];

        MmadParams mul{};
        mul.m = static_cast<uint16_t>(mFrac);
        mul.n = static_cast<uint16_t>(nSize);
        mul.k = kTileK;

        for (uint32_t sub = 0U; sub < nSubs; ++sub) {
            const uint32_t l0Slot = subGlobal & 1U;
            ++subGlobal;

            Wait01<PIPE_M, PIPE_MTE1>(l0Slot);
            LoadLeft64(a2Buf[l0Slot * kA2SlotElems], a1Chunk[sub * mFrac * kTileK], mFrac);
            LoadRight64(b2Buf[l0Slot * kB2SlotElems], b1Buf[(kBase + sub * kTileK) * nSize], nSize);
            Set01<PIPE_MTE1, PIPE_M>(l0Slot);
            Wait01<PIPE_MTE1, PIPE_M>(l0Slot);

            const bool isFirstK = (ch == 0U) && (sub == 0U);
            if (isFirstK) {
                Wait23<PIPE_FIX, PIPE_M>(cSlot);
            }
            mul.cmatrixInitVal = isFirstK;
            Mmad(accCur, a2Buf[l0Slot * kA2SlotElems], b2Buf[l0Slot * kB2SlotElems], mul);
            Set01<PIPE_M, PIPE_MTE1>(l0Slot);
        }

        Set45<PIPE_MTE1, PIPE_MTE2>(aSlot);

        if (ch + 1U == kChunks) {
            FixpipeParamsV220 storeOut{};
            storeOut.mSize = static_cast<uint16_t>(validRows);
            storeOut.nSize = static_cast<uint16_t>(nSize);
            storeOut.srcStride = static_cast<uint16_t>(mFrac);
            storeOut.dstStride = nSize;
            storeOut.ndNum = 1U;

            Set23<PIPE_M, PIPE_FIX>(cSlot);
            Wait23<PIPE_M, PIPE_FIX>(cSlot);
            Fixpipe<half, half, CFG_ROW_MAJOR>(yGm[static_cast<uint64_t>(m0) * nSize], accCur, storeOut);
            Set23<PIPE_FIX, PIPE_M>(cSlot);
        }
    }

    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
    PipeBarrier<PIPE_FIX>();
}

// Path 2: M-outer A-stationary with 3-half A ring (768 KiB) + 2-slot B chunk (256 KiB) + 2-slot L0C (128 KiB).
__aicore__ inline void RunAStationaryK2048(GlobalTensor<half> xGm, GlobalTensor<half> wGm, GlobalTensor<half> yGm,
                                           uint32_t liveRows, uint32_t nSize)
{
    constexpr uint32_t kKSize = 2048U;
    constexpr uint32_t kHalfK = 1024U;
    constexpr uint32_t kBChunkK = 256U;
    constexpr uint32_t kBChunks = kKSize / kBChunkK;
    constexpr uint32_t kSubsPerChunk = kBChunkK / kTileK;
    constexpr uint32_t kAHalfElems = kMTile * kHalfK;
    constexpr uint32_t kBChunkElems = kBChunkK * kMaxNTile;

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    auto a1Buf = l1.Alloc<TPosition::A1, half, 3U * kAHalfElems>();
    auto b1Buf = l1.Alloc<TPosition::B1, half, 2U * kBChunkElems>();
    auto a2Buf = l0a.Alloc<TPosition::A2, half, 2U * kA2SlotElems>();
    auto b2Buf = l0b.Alloc<TPosition::B2, half, 2U * kB2SlotElems>();
    auto accL0 = l0c.Alloc<TPosition::CO1, half, kL0cElems>();

    const uint32_t mTiles = CeilDivU(liveRows, kMTile);
    const uint32_t nPanels = CeilDivU(nSize, kMaxNTile);

    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);

    auto npOf = [&](uint32_t mTile, uint32_t step)
                    __aicore__ -> uint32_t { return ((mTile & 1U) != 0U) ? (nPanels - 1U - step) : step; };

    auto loadAHalf = [&](uint32_t aSlot, uint32_t mTile, uint32_t halfIdx) __aicore__ {
        const uint32_t m0 = mTile * kMTile;
        const uint32_t validRows = MinU(kMTile, liveRows - m0);
        const uint32_t mFrac = CeilDivU(validRows, kFractal) * kFractal;
        Wait012<PIPE_MTE1, PIPE_MTE2>(aSlot);
        DataCopy(a1Buf[aSlot * kAHalfElems],
                 xGm[static_cast<uint64_t>(m0) * kKSize + static_cast<uint64_t>(halfIdx) * kHalfK],
                 MakePackA(static_cast<uint16_t>(validRows), static_cast<uint16_t>(kHalfK),
                           static_cast<uint16_t>(kKSize), static_cast<uint16_t>(mFrac)));
        Set012<PIPE_MTE2, PIPE_MTE1>(aSlot);
    };

    auto loadBChunk = [&](uint32_t bSlot, uint32_t np, uint32_t ch) __aicore__ {
        const uint32_t n0 = np * kMaxNTile;
        const uint32_t nCur = MinU(kMaxNTile, nSize - n0);
        const uint64_t wTileBase = static_cast<uint64_t>(n0) * kKSize;
        Wait45<PIPE_MTE1, PIPE_MTE2>(bSlot);
        DataCopy(b1Buf[bSlot * kBChunkElems], wGm[wTileBase + static_cast<uint64_t>(ch * kBChunkK) * nCur],
                 LinearB(kBChunkK * nCur));
        Set45<PIPE_MTE2, PIPE_MTE1>(bSlot);
    };

    loadAHalf(0U, 0U, 0U);
    loadAHalf(1U, 0U, 1U);
    loadBChunk(0U, npOf(0U, 0U), 0U);

    uint32_t tileIdx = 0U;
    uint32_t subGlobal = 0U;

    for (uint32_t mTile = 0U; mTile < mTiles; ++mTile) {
        const uint32_t aS0 = (2U * mTile) % 3U;
        const uint32_t aS1 = (2U * mTile + 1U) % 3U;
        const uint32_t aS2 = (2U * mTile + 2U) % 3U;
        const uint32_t m0 = mTile * kMTile;
        const uint32_t validRows = MinU(kMTile, liveRows - m0);
        const uint32_t mFrac = CeilDivU(validRows, kFractal) * kFractal;

        Wait012<PIPE_MTE2, PIPE_MTE1>(aS0);
        if (mTile + 1U < mTiles) {
            loadAHalf(aS2, mTile + 1U, 0U);
        }

        for (uint32_t step = 0U; step < nPanels; ++step) {
            const uint32_t np = npOf(mTile, step);
            const uint32_t n0 = np * kMaxNTile;
            const uint32_t nCur = MinU(kMaxNTile, nSize - n0);
            const uint32_t cSlot = tileIdx & 1U;
            ++tileIdx;

            auto accCur = accL0[cSlot * kL0cSlotElems];
            MmadParams mul{};
            mul.m = static_cast<uint16_t>(mFrac);
            mul.n = static_cast<uint16_t>(nCur);
            mul.k = kTileK;

            for (uint32_t ch = 0U; ch < kBChunks; ++ch) {
                const uint32_t bSlot = ch & 1U;
                const uint32_t nextBSlot = bSlot ^ 1U;

                Wait45<PIPE_MTE2, PIPE_MTE1>(bSlot);
                if (ch + 1U < kBChunks) {
                    loadBChunk(nextBSlot, np, ch + 1U);
                } else if (step + 1U < nPanels) {
                    loadBChunk(nextBSlot, npOf(mTile, step + 1U), 0U);
                } else if (mTile + 1U < mTiles) {
                    loadBChunk(nextBSlot, npOf(mTile + 1U, 0U), 0U);
                }

                if ((step == 0U) && (ch == 4U)) {
                    Wait012<PIPE_MTE2, PIPE_MTE1>(aS1);
                }

                const uint32_t aSlotCur = (ch < 4U) ? aS0 : aS1;
                const uint32_t chInHalf = (ch < 4U) ? ch : (ch - 4U);
                auto a1Chunk = a1Buf[aSlotCur * kAHalfElems + chInHalf * kBChunkK * mFrac];
                auto b1Chunk = b1Buf[bSlot * kBChunkElems];

                for (uint32_t sub = 0U; sub < kSubsPerChunk; ++sub) {
                    const uint32_t l0Slot = subGlobal & 1U;
                    ++subGlobal;

                    Wait01<PIPE_M, PIPE_MTE1>(l0Slot);
                    LoadLeft64(a2Buf[l0Slot * kA2SlotElems], a1Chunk[sub * mFrac * kTileK], mFrac);
                    LoadRight64(b2Buf[l0Slot * kB2SlotElems], b1Chunk[sub * kTileK * nCur], nCur);
                    Set01<PIPE_MTE1, PIPE_M>(l0Slot);
                    Wait01<PIPE_MTE1, PIPE_M>(l0Slot);

                    const bool isFirstK = (ch == 0U) && (sub == 0U);
                    if (isFirstK) {
                        Wait23<PIPE_FIX, PIPE_M>(cSlot);
                    }
                    mul.cmatrixInitVal = isFirstK;
                    Mmad(accCur, a2Buf[l0Slot * kA2SlotElems], b2Buf[l0Slot * kB2SlotElems], mul);
                    Set01<PIPE_M, PIPE_MTE1>(l0Slot);
                }

                Set45<PIPE_MTE1, PIPE_MTE2>(bSlot);

                if (step + 1U == nPanels) {
                    if (ch == 3U) {
                        Set012<PIPE_MTE1, PIPE_MTE2>(aS0);
                        if (mTile + 1U < mTiles) {
                            loadAHalf(aS0, mTile + 1U, 1U);
                        }
                    } else if (ch == 7U) {
                        Set012<PIPE_MTE1, PIPE_MTE2>(aS1);
                    }
                }
            }

            FixpipeParamsV220 storeOut{};
            storeOut.mSize = static_cast<uint16_t>(validRows);
            storeOut.nSize = static_cast<uint16_t>(nCur);
            storeOut.srcStride = static_cast<uint16_t>(mFrac);
            storeOut.dstStride = nSize;
            storeOut.ndNum = 1U;

            Set23<PIPE_M, PIPE_FIX>(cSlot);
            Wait23<PIPE_M, PIPE_FIX>(cSlot);
            Fixpipe<half, half, CFG_ROW_MAJOR>(yGm[static_cast<uint64_t>(m0) * nSize + n0], accCur, storeOut);
            Set23<PIPE_FIX, PIPE_M>(cSlot);
        }
    }

    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    PipeBarrier<PIPE_FIX>();
}

// Path 3: General fallback covering all other valid (M, K, N), including dual-N (256 < nRem <= 320).
__aicore__ inline void RunGeneralFallback(GlobalTensor<half> xGm, GlobalTensor<half> wGm, GlobalTensor<half> yGm,
                                          uint32_t liveRows, uint32_t kSize, uint32_t nSize)
{
    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;

    auto a1Buf = l1.Alloc<TPosition::A1, half, 2U * kA1SlotElems>();
    auto b1Buf = l1.Alloc<TPosition::B1, half, 2U * kB1SlotElems>();
    auto a2Buf = l0a.Alloc<TPosition::A2, half, 2U * kA2SlotElems>();
    auto b2Buf = l0b.Alloc<TPosition::B2, half, 2U * kB2SlotElems>();
    auto accL0 = l0c.Alloc<TPosition::CO1, half, kL0cElems>();

    bool l1Mte1Busy[2] = {false, false};
    bool abBusy[2] = {false, false};
    bool bDualBusy[2] = {false, false};
    bool fixBusy = false;

    const uint32_t kChunks = (kSize + kChunkK - 1U) / kChunkK;

    for (uint32_t n0 = 0U; n0 < nSize;) {
        const uint32_t nRem = nSize - n0;
        const bool useDual = (nRem > kMaxNTile) && (nRem <= kMaxDualN);
        const uint32_t nStep = useDual ? nRem : ((nRem < kMaxNTile) ? nRem : kMaxNTile);
        const uint64_t wTileBase = static_cast<uint64_t>(n0) * kSize;

        if (!useDual) {
            const uint32_t nCur = nStep;
            LoadData2DParams loadA{};
            loadA.repeatTimes = kTileK / kFractal;
            loadA.srcStride = kMTile / kFractal;

            LoadData2dTransposeParams loadB{};
            loadB.repeatTimes = nCur / kFractal;
            loadB.srcStride = kTileK / kFractal;

            MmadParams mul{};
            mul.m = kMTile;
            mul.n = nCur;
            mul.k = kTileK;

            for (uint32_t m0 = 0U; m0 < liveRows; m0 += kMTile) {
                const uint32_t validRows = (liveRows - m0 < kMTile) ? (liveRows - m0) : kMTile;

                if (fixBusy) {
                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                    fixBusy = false;
                }

                {
                    const uint32_t c0K = (kSize < kChunkK) ? kSize : kChunkK;
                    if (l1Mte1Busy[0]) {
                        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
                        l1Mte1Busy[0] = false;
                    }
                    DataCopy(a1Buf[0], xGm[static_cast<uint64_t>(m0) * kSize],
                             MakePackA(static_cast<uint16_t>(validRows), static_cast<uint16_t>(c0K),
                                       static_cast<uint16_t>(kSize), kMTile));
                    DataCopy(b1Buf[0], wGm[wTileBase], LinearB(c0K * nCur));
                    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
                }

                uint32_t subGlobal = 0U;
                for (uint32_t ch = 0U; ch < kChunks; ++ch) {
                    const uint32_t l1Slot = ch & 1U;
                    const uint32_t nextL1Slot = l1Slot ^ 1U;

                    if (ch + 1U < kChunks) {
                        const uint32_t nkBase = (ch + 1U) * kChunkK;
                        const uint32_t nkLen = (kSize - nkBase < kChunkK) ? (kSize - nkBase) : kChunkK;
                        if (l1Mte1Busy[nextL1Slot]) {
                            Wait23<PIPE_MTE1, PIPE_MTE2>(nextL1Slot);
                            l1Mte1Busy[nextL1Slot] = false;
                        }
                        DataCopy(a1Buf[nextL1Slot * kA1SlotElems], xGm[static_cast<uint64_t>(m0) * kSize + nkBase],
                                 MakePackA(static_cast<uint16_t>(validRows), static_cast<uint16_t>(nkLen),
                                           static_cast<uint16_t>(kSize), kMTile));
                        DataCopy(b1Buf[nextL1Slot * kB1SlotElems],
                                 wGm[wTileBase + static_cast<uint64_t>(nkBase) * nCur], LinearB(nkLen * nCur));
                        Set23<PIPE_MTE2, PIPE_MTE1>(nextL1Slot);
                    }

                    const uint32_t kBase = ch * kChunkK;
                    const uint32_t kLen = (kSize - kBase < kChunkK) ? (kSize - kBase) : kChunkK;
                    const uint32_t nSubs = kLen / kTileK;

                    Wait23<PIPE_MTE2, PIPE_MTE1>(l1Slot);

                    auto a1Chunk = a1Buf[l1Slot * kA1SlotElems];
                    auto b1Chunk = b1Buf[l1Slot * kB1SlotElems];

                    for (uint32_t sub = 0U; sub < nSubs; ++sub) {
                        const uint32_t abSlot = subGlobal & 1U;
                        auto a1Sub = a1Chunk[sub * kA2SlotElems];
                        auto b1Sub = b1Chunk[sub * kTileK * nCur];
                        auto a2Cur = a2Buf[abSlot * kA2SlotElems];
                        auto b2Cur = b2Buf[abSlot * kB2SlotElems];

                        if (abBusy[abSlot]) {
                            Wait01<PIPE_M, PIPE_MTE1>(abSlot);
                        }
                        for (uint32_t mFr = 0U; mFr < kMTile / kFractal; ++mFr) {
                            LoadData(a2Cur[mFr * kTileK * kFractal], a1Sub[mFr * kFractal * kFractal], loadA);
                        }
                        for (uint32_t inner = 0U; inner < kTileK; inner += kFractal) {
                            LoadDataWithTranspose(b2Cur[inner * nCur], b1Sub[inner * kFractal], loadB);
                        }
                        Set01<PIPE_MTE1, PIPE_M>(abSlot);
                        Wait01<PIPE_MTE1, PIPE_M>(abSlot);

                        mul.cmatrixInitVal = (subGlobal == 0U);
                        Mmad(accL0, a2Cur, b2Cur, mul);
                        Set01<PIPE_M, PIPE_MTE1>(abSlot);
                        abBusy[abSlot] = true;
                        ++subGlobal;
                    }

                    Set23<PIPE_MTE1, PIPE_MTE2>(l1Slot);
                    l1Mte1Busy[l1Slot] = true;
                }

                FixpipeParamsV220 storeOut{};
                storeOut.mSize = static_cast<uint16_t>(validRows);
                storeOut.nSize = static_cast<uint16_t>(nCur);
                storeOut.srcStride = kMTile;
                storeOut.dstStride = nSize;
                storeOut.ndNum = 1U;

                set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                Fixpipe<half, half, CFG_ROW_MAJOR>(yGm[static_cast<uint64_t>(m0) * nSize + n0], accL0, storeOut);
                set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                fixBusy = true;
            }
        } else {
            if (abBusy[1]) {
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                abBusy[1] = false;
            }
            const uint32_t nA = ((nStep / 32U) + (nStep % 32U != 0U ? 1U : 0U)) * 16U;
            const uint32_t nB = nStep - nA;
            constexpr uint32_t kDualA2Elems = kMDualTile * kTileK;

            LoadData2DParams loadA{};
            loadA.repeatTimes = kTileK / kFractal;
            loadA.srcStride = kMDualTile / kFractal;

            LoadData2dTransposeParams loadBA{};
            loadBA.repeatTimes = nA / kFractal;
            loadBA.srcStride = kTileK / kFractal;

            LoadData2dTransposeParams loadBB{};
            loadBB.repeatTimes = nB / kFractal;
            loadBB.srcStride = kTileK / kFractal;

            MmadParams mulA{};
            mulA.m = kMDualTile;
            mulA.n = nA;
            mulA.k = kTileK;

            MmadParams mulB{};
            mulB.m = kMDualTile;
            mulB.n = nB;
            mulB.k = kTileK;

            for (uint32_t m0 = 0U; m0 < liveRows; m0 += kMDualTile) {
                const uint32_t validRows = (liveRows - m0 < kMDualTile) ? (liveRows - m0) : kMDualTile;

                if (fixBusy) {
                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                    fixBusy = false;
                }

                {
                    const uint32_t c0K = (kSize < kChunkK) ? kSize : kChunkK;
                    if (l1Mte1Busy[0]) {
                        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
                        l1Mte1Busy[0] = false;
                    }
                    DataCopy(a1Buf[0], xGm[static_cast<uint64_t>(m0) * kSize],
                             MakePackA(static_cast<uint16_t>(validRows), static_cast<uint16_t>(c0K),
                                       static_cast<uint16_t>(kSize), kMDualTile));
                    DataCopy(b1Buf[0], wGm[wTileBase], LinearB(c0K * nStep));
                    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
                }

                uint32_t subGlobal = 0U;
                for (uint32_t ch = 0U; ch < kChunks; ++ch) {
                    const uint32_t l1Slot = ch & 1U;
                    const uint32_t nextL1Slot = l1Slot ^ 1U;

                    if (ch + 1U < kChunks) {
                        const uint32_t nkBase = (ch + 1U) * kChunkK;
                        const uint32_t nkLen = (kSize - nkBase < kChunkK) ? (kSize - nkBase) : kChunkK;
                        if (l1Mte1Busy[nextL1Slot]) {
                            Wait23<PIPE_MTE1, PIPE_MTE2>(nextL1Slot);
                            l1Mte1Busy[nextL1Slot] = false;
                        }
                        DataCopy(a1Buf[nextL1Slot * kA1SlotElems], xGm[static_cast<uint64_t>(m0) * kSize + nkBase],
                                 MakePackA(static_cast<uint16_t>(validRows), static_cast<uint16_t>(nkLen),
                                           static_cast<uint16_t>(kSize), kMDualTile));
                        DataCopy(b1Buf[nextL1Slot * kB1SlotElems],
                                 wGm[wTileBase + static_cast<uint64_t>(nkBase) * nStep], LinearB(nkLen * nStep));
                        Set23<PIPE_MTE2, PIPE_MTE1>(nextL1Slot);
                    }

                    const uint32_t kBase = ch * kChunkK;
                    const uint32_t kLen = (kSize - kBase < kChunkK) ? (kSize - kBase) : kChunkK;
                    const uint32_t nSubs = kLen / kTileK;

                    Wait23<PIPE_MTE2, PIPE_MTE1>(l1Slot);

                    auto a1Chunk = a1Buf[l1Slot * kA1SlotElems];
                    auto b1Chunk = b1Buf[l1Slot * kB1SlotElems];

                    for (uint32_t sub = 0U; sub < nSubs; ++sub) {
                        const uint32_t aSlot = subGlobal & 1U;
                        auto a1Sub = a1Chunk[sub * kDualA2Elems];
                        auto b1SubA = b1Chunk[sub * kTileK * nStep];
                        auto b1SubB = b1Chunk[sub * kTileK * nStep + kTileK * nA];
                        auto a2Cur = a2Buf[aSlot * kA2SlotElems];
                        auto b2A = b2Buf[0];
                        auto b2B = b2Buf[kB2SlotElems];

                        if (abBusy[aSlot]) {
                            Wait01<PIPE_M, PIPE_MTE1>(aSlot);
                        }
                        for (uint32_t mFr = 0U; mFr < kMDualTile / kFractal; ++mFr) {
                            LoadData(a2Cur[mFr * kTileK * kFractal], a1Sub[mFr * kFractal * kFractal], loadA);
                        }
                        if (bDualBusy[0]) {
                            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
                        }
                        for (uint32_t inner = 0U; inner < kTileK; inner += kFractal) {
                            LoadDataWithTranspose(b2A[inner * nA], b1SubA[inner * kFractal], loadBA);
                        }
                        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
                        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
                        mulA.cmatrixInitVal = (subGlobal == 0U);
                        Mmad(accL0[0], a2Cur, b2A, mulA);
                        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
                        bDualBusy[0] = true;

                        if (bDualBusy[1]) {
                            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
                        }
                        for (uint32_t inner = 0U; inner < kTileK; inner += kFractal) {
                            LoadDataWithTranspose(b2B[inner * nB], b1SubB[inner * kFractal], loadBB);
                        }
                        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID5);
                        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID5);
                        mulB.cmatrixInitVal = (subGlobal == 0U);
                        Mmad(accL0[kDualHalfL0c], a2Cur, b2B, mulB);
                        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
                        bDualBusy[1] = true;

                        Set01<PIPE_M, PIPE_MTE1>(aSlot);
                        abBusy[aSlot] = true;
                        ++subGlobal;
                    }

                    Set23<PIPE_MTE1, PIPE_MTE2>(l1Slot);
                    l1Mte1Busy[l1Slot] = true;
                }

                FixpipeParamsV220 storeA{};
                storeA.mSize = static_cast<uint16_t>(validRows);
                storeA.nSize = static_cast<uint16_t>(nA);
                storeA.srcStride = kMDualTile;
                storeA.dstStride = nSize;
                storeA.ndNum = 1U;

                FixpipeParamsV220 storeB{};
                storeB.mSize = static_cast<uint16_t>(validRows);
                storeB.nSize = static_cast<uint16_t>(nB);
                storeB.srcStride = kMDualTile;
                storeB.dstStride = nSize;
                storeB.ndNum = 1U;

                set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                Fixpipe<half, half, CFG_ROW_MAJOR>(yGm[static_cast<uint64_t>(m0) * nSize + n0], accL0[0], storeA);
                Fixpipe<half, half, CFG_ROW_MAJOR>(yGm[static_cast<uint64_t>(m0) * nSize + n0 + nA],
                                                   accL0[kDualHalfL0c], storeB);
                set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                fixBusy = true;
            }
        }

        n0 += nStep;
    }

    if (l1Mte1Busy[0])
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    if (l1Mte1Busy[1])
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    if (abBusy[0])
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    if (abBusy[1])
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    if (bDualBusy[0])
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    if (bDualBusy[1])
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
    if (fixBusy)
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    PipeBarrier<PIPE_FIX>();
}
} // namespace

extern "C" __global__ __aicore__ void matmul_fp16_live_local_lm(GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR lastLiveAddr,
                                                                GM_ADDR yAddr, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(Qwen4Fp16PrefillLiveMatmulTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    InitSocState();
    GET_TILING_DATA(data, tiling);
    static_cast<void>(workspace);
    if ((GetBlockIdx() != 0U) || (xAddr == nullptr) || (wAddr == nullptr) || (lastLiveAddr == nullptr) ||
        (yAddr == nullptr) || (data.rows == 0U) || (data.k == 0U) || (data.n == 0U)) {
        return;
    }

    const int32_t lastLive = ReadLastLiveRow(lastLiveAddr);
    uint32_t liveRows = (lastLive < 0) ? 0U : (static_cast<uint32_t>(lastLive) + 1U);
    if (liveRows > data.rows) {
        liveRows = data.rows;
    }

    const uint32_t kSize = data.k;
    const uint32_t nSize = data.n;

    GlobalTensor<half> xGm, wGm, yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xAddr), static_cast<uint64_t>(data.rows) * kSize);
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(wAddr), static_cast<uint64_t>(kSize) * nSize);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(yAddr), static_cast<uint64_t>(data.rows) * nSize);

    if (liveRows < data.rows) {
        ZeroTail(yGm[static_cast<uint64_t>(liveRows) * nSize], static_cast<uint64_t>(data.rows - liveRows) * nSize);
    }
    if (liveRows == 0U) {
        return;
    }

    const bool canBResident = (nSize <= kMaxNTile) &&
                              (static_cast<uint64_t>(kSize) * nSize * sizeof(half) <= 512U * 1024U);
    const uint32_t nTail = nSize % kMaxNTile;
    const bool hasDualTail = (nSize > kMaxNTile) && (nTail > 0U) && (nTail <= (kMaxDualN - kMaxNTile));
    if (canBResident) {
        RunBResidentL1(xGm, wGm, yGm, liveRows, kSize, nSize);
    } else if ((kSize == 2048U) && !hasDualTail) {
        RunAStationaryK2048(xGm, wGm, yGm, liveRows, nSize);
    } else {
        RunGeneralFallback(xGm, wGm, yGm, liveRows, kSize, nSize);
    }
}
