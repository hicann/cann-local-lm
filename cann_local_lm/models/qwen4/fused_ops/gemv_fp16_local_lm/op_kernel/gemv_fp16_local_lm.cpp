// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

/*
 * Kirin X90 1-Core High-Bandwidth FP16 GEMV/Decode:
 * - weight_layout == 0: w is [N, K] FP16 ND (transpose_x2=True, matches MatMulV3)
 * - weight_layout == 1: w is [K, N] FP16 pack_fp16_prefill_nz64 (matches MatmulFp16LiveLocalLM /
 * Fp16QsaIdxPrepAppendLocalLM)
 * - Cube MMAD.f16 + direct Fixpipe<half, half, CFG_ROW_MAJOR> -> GM
 * - Zero UB, zero reg-WAIT, zero reg-SET, zero BLOCKDIM
 */
#include "kernel_operator.h"
#include "qwen4_fp16_gemv_rows_tiling.h"

namespace {
using namespace AscendC;

constexpr uint32_t kFrac = 16U;
constexpr uint32_t RESIDENT_K = 2048U;
constexpr uint32_t LONG_K = 4096U;
constexpr uint32_t MAX_NTILE = 64U;
constexpr uint32_t MAX_KTILE = 256U;
constexpr uint32_t RING_SLOTS = 3U;
constexpr uint32_t SLAB_ELEMS = MAX_NTILE * RESIDENT_K;  // 131,072 half = 256 KiB
constexpr uint32_t TILE_B_ELEMS = MAX_NTILE * MAX_KTILE; // 16,384 half = 32 KiB
constexpr uint32_t C_ELEMS = kFrac * MAX_NTILE;          // 1,024 half (2x stride = 4 KiB)
static_assert((kFrac * LONG_K + RING_SLOTS * SLAB_ELEMS) * sizeof(half) <= 1024U * 1024U, "L1 overflow");

// Layout 1 (pack_fp16_prefill_nz64) constants:
constexpr uint32_t kNz64MaxNStep = 320U;
constexpr uint32_t kNz64KBlock = 64U;
constexpr uint32_t kNz64KSub = 32U;
constexpr uint32_t kNz64SlabBlocks = 4U; // 256 K-cols per slab
constexpr uint32_t kNz64RingSlots = 4U;
constexpr uint32_t kNz64SlabElems = kNz64SlabBlocks * kNz64KBlock * kNz64MaxNStep; // 81920 half (160 KiB)
constexpr uint32_t kNz64L0BElems = kNz64KSub * kNz64MaxNStep;                      // 10240 half (20 KiB)
constexpr uint32_t kNz64L0CElems = 16384U; // 32 KiB per slot (2 slots = 64 KiB <= 128 KiB L0C)
static_assert((kFrac * RESIDENT_K + kNz64RingSlots * kNz64SlabElems) * sizeof(half) <= 1024U * 1024U,
              "NZ64 L1 overflow");
static_assert(2U * kNz64L0BElems * sizeof(half) <= 64U * 1024U, "NZ64 L0B overflow");
static_assert(2U * kNz64L0CElems * sizeof(half) <= 128U * 1024U, "NZ64 L0C overflow");

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv01(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else {
        set_flag(Src, Dst, EVENT_ID1);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv01(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else {
        wait_flag(Src, Dst, EVENT_ID1);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv23(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID2);
    } else {
        set_flag(Src, Dst, EVENT_ID3);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv23(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID2);
    } else {
        wait_flag(Src, Dst, EVENT_ID3);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv03(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else if (s == 1U) {
        set_flag(Src, Dst, EVENT_ID1);
    } else if (s == 2U) {
        set_flag(Src, Dst, EVENT_ID2);
    } else {
        set_flag(Src, Dst, EVENT_ID3);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv03(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else if (s == 1U) {
        wait_flag(Src, Dst, EVENT_ID1);
    } else if (s == 2U) {
        wait_flag(Src, Dst, EVENT_ID2);
    } else {
        wait_flag(Src, Dst, EVENT_ID3);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv45(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID4);
    } else {
        set_flag(Src, Dst, EVENT_ID5);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv45(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID4);
    } else {
        wait_flag(Src, Dst, EVENT_ID5);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv67(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID6);
    } else {
        set_flag(Src, Dst, EVENT_ID7);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv67(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID6);
    } else {
        wait_flag(Src, Dst, EVENT_ID7);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetSlabEv(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(Src, Dst, EVENT_ID4);
    } else if (slot == 1U) {
        set_flag(Src, Dst, EVENT_ID5);
    } else {
        set_flag(Src, Dst, EVENT_ID6);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitSlabEv(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(Src, Dst, EVENT_ID4);
    } else if (slot == 1U) {
        wait_flag(Src, Dst, EVENT_ID5);
    } else {
        wait_flag(Src, Dst, EVENT_ID6);
    }
}

__aicore__ inline void QueueWSlab(LocalTensor<half> bL1, const GlobalTensor<half>& wGm, uint32_t ringSlot,
                                  uint32_t nGlobalRow, uint32_t curN, uint32_t k)
{
    Nd2NzParams nd2nz{};
    nd2nz.ndNum = 1U;
    nd2nz.nValue = static_cast<uint16_t>(curN);
    nd2nz.dValue = static_cast<uint16_t>(k);
    nd2nz.srcDValue = static_cast<uint16_t>(k);
    nd2nz.dstNzC0Stride = static_cast<uint16_t>(curN);
    nd2nz.dstNzNStride = 1U;
    DataCopy(bL1[ringSlot * SLAB_ELEMS], wGm[static_cast<uint64_t>(nGlobalRow) * k], nd2nz);
    SetSlabEv<PIPE_MTE2, PIPE_MTE1>(ringSlot);
}

__aicore__ inline void QueueNz64Slab(LocalTensor<half> bL1, const GlobalTensor<half>& wGm, uint64_t stripGmBase,
                                     uint32_t ring, uint32_t kb0, uint32_t curBlocks, uint32_t nStep)
{
    const uint64_t gmOff = stripGmBase + static_cast<uint64_t>(kb0) * kNz64KBlock * nStep;
    const uint16_t blockLen = static_cast<uint16_t>((kNz64KBlock * nStep * sizeof(half)) / 32U);
    DataCopy(bL1[ring * kNz64SlabElems], wGm[gmOff],
             DataCopyParams{static_cast<uint16_t>(curBlocks), blockLen, 0U, 0U});
    SetEv03<PIPE_MTE2, PIPE_MTE1>(ring);
}

template <bool longRow>
__aicore__ inline void GemvRowsNk(GM_ADDR x, GM_ADDR w, GM_ADDR y, const GemvFp16LocalLMTiling& plan)
{
    const uint32_t m = plan.m;
    const uint32_t k = plan.k;
    const uint32_t n = plan.n;
    if (m < 1U || m > kFrac || k < 64U || (k > RESIDENT_K && !longRow) || (k % 64U) != 0U || n < kFrac ||
        (n % kFrac) != 0U || plan.blockDim != 1U) {
        return;
    }

    constexpr uint32_t nTile = longRow ? SLAB_ELEMS / LONG_K : MAX_NTILE;
    const uint32_t nBlocks = (n + nTile - 1U) / nTile;
    const uint32_t kTile = ((k % MAX_KTILE) == 0U) ? MAX_KTILE : 64U;
    const uint32_t kTiles = k / kTile;

    constexpr uint32_t activationK = longRow ? LONG_K : RESIDENT_K;
    LocalTensor<half> aL1(TPosition::A1, 0U, kFrac * activationK);
    LocalTensor<half> bL1(TPosition::B1, kFrac * activationK * sizeof(half), RING_SLOTS * SLAB_ELEMS);
    LocalTensor<half> aL0(TPosition::A2, 0U, kFrac * RESIDENT_K);
    LocalTensor<half> bL0(TPosition::B2, 0U, 2U * TILE_B_ELEMS);
    LocalTensor<half> cL0(TPosition::CO1, 0U, 2U * 2U * C_ELEMS);

    GlobalTensor<half> xGm, wGm, yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x), static_cast<uint64_t>(m) * k);
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(w), static_cast<uint64_t>(n) * k);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y), static_cast<uint64_t>(m) * n);

    Nd2NzParams nd2nzA{};
    nd2nzA.ndNum = 1U;
    nd2nzA.nValue = static_cast<uint16_t>(m);
    nd2nzA.dValue = static_cast<uint16_t>(k);
    nd2nzA.srcDValue = static_cast<uint16_t>(k);
    nd2nzA.dstNzC0Stride = kFrac;
    nd2nzA.dstNzNStride = 1U;
    DataCopy(aL1, xGm, nd2nzA);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);

    LoadData2DParams loadA{};
    loadA.repeatTimes = static_cast<uint8_t>((longRow ? kTile : k) / kFrac);
    loadA.srcStride = 1U;
    if constexpr (!longRow) {
        LoadData(aL0, aL1, loadA);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
    }

    const uint32_t prime = (nBlocks < RING_SLOTS) ? nBlocks : RING_SLOTS;
    for (uint32_t s = 0U; s < prime; ++s) {
        const uint32_t off = s * nTile;
        const uint32_t remN = n - off;
        const uint32_t curN = (remN < nTile) ? remN : nTile;
        QueueWSlab(bL1, wGm, s, off, curN, k);
    }

    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);

    uint32_t globalTile = 0U;
    for (uint32_t nb = 0U; nb < nBlocks; ++nb) {
        const uint32_t ring = nb % RING_SLOTS;
        const uint32_t off = nb * nTile;
        const uint32_t remN = n - off;
        const uint32_t curN = (remN < nTile) ? remN : nTile;
        const uint32_t cSlot = nb & 1U;

        LoadData2DParams loadB{};
        loadB.repeatTimes = static_cast<uint8_t>((kTile / kFrac) * (curN / kFrac));
        loadB.srcStride = 1U;

        MmadParams mul{};
        mul.m = kFrac;
        mul.n = static_cast<uint16_t>(curN);
        mul.k = static_cast<uint16_t>(kTile);

        WaitSlabEv<PIPE_MTE2, PIPE_MTE1>(ring);
        WaitEv23<PIPE_FIX, PIPE_M>(cSlot);

        for (uint32_t kt = 0U; kt < kTiles; ++kt, ++globalTile) {
            const uint32_t bSlot = globalTile & 1U;
            WaitEv01<PIPE_M, PIPE_MTE1>(bSlot);
            const uint32_t aOffset = (longRow ? bSlot : kt) * kFrac * kTile;
            if constexpr (longRow) {
                LoadData(aL0[aOffset], aL1[kt * kFrac * kTile], loadA);
            }
            LoadData(bL0[bSlot * TILE_B_ELEMS], bL1[ring * SLAB_ELEMS + kt * kTile * curN], loadB);
            SetEv01<PIPE_MTE1, PIPE_M>(bSlot);

            if (kt + 1U == kTiles && nb + RING_SLOTS < nBlocks) {
                const uint32_t nextNb = nb + RING_SLOTS;
                const uint32_t nextOff = nextNb * nTile;
                const uint32_t nextRem = n - nextOff;
                const uint32_t nextN = (nextRem < nTile) ? nextRem : nTile;
                SetSlabEv<PIPE_MTE1, PIPE_MTE2>(ring);
                WaitSlabEv<PIPE_MTE1, PIPE_MTE2>(ring);
                QueueWSlab(bL1, wGm, ring, nextOff, nextN, k);
            }

            WaitEv01<PIPE_MTE1, PIPE_M>(bSlot);
            mul.cmatrixInitVal = (kt == 0U);
            Mmad(cL0[cSlot * 2U * C_ELEMS], aL0[aOffset], bL0[bSlot * TILE_B_ELEMS], mul);
            SetEv01<PIPE_M, PIPE_MTE1>(bSlot);
        }

        SetEv23<PIPE_M, PIPE_FIX>(cSlot);
        WaitEv23<PIPE_M, PIPE_FIX>(cSlot);

        FixpipeParamsV220 fixParams{};
        fixParams.mSize = static_cast<uint16_t>(m);
        fixParams.nSize = static_cast<uint16_t>(curN);
        fixParams.srcStride = kFrac;
        fixParams.dstStride = (m == 1U) ? curN : n;
        fixParams.ndNum = 1U;
        Fixpipe<half, half, CFG_ROW_MAJOR>(yGm[static_cast<uint64_t>(off)], cL0[cSlot * 2U * C_ELEMS], fixParams);
        // Prevent Kirin X90 AIC_ERROR 0x40000 L0C bank conflict on small mFrac (mFrac == 16 <= 32).
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        SetEv23<PIPE_FIX, PIPE_M>(cSlot);
    }

    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    PipeBarrier<PIPE_FIX>();
    set_flag(PIPE_FIX, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_FIX, PIPE_S, EVENT_ID7);
}

__aicore__ inline void GemvRowsNz64(GM_ADDR x, GM_ADDR w, GM_ADDR y, const GemvFp16LocalLMTiling& plan)
{
    const uint32_t m = plan.m;
    const uint32_t k = plan.k;
    const uint32_t n = plan.n;
    if (m < 1U || m > kFrac || k < 64U || k > RESIDENT_K || (k % 64U) != 0U || n < kFrac || n > 4096U ||
        (n % kFrac) != 0U || plan.blockDim != 1U) {
        return;
    }

    LocalTensor<half> aL1(TPosition::A1, 0U, kFrac * RESIDENT_K);
    LocalTensor<half> bL1(TPosition::B1, kFrac * RESIDENT_K * sizeof(half), kNz64RingSlots * kNz64SlabElems);
    LocalTensor<half> aL0(TPosition::A2, 0U, kFrac * RESIDENT_K);
    LocalTensor<half> bL0(TPosition::B2, 0U, 2U * kNz64L0BElems);
    LocalTensor<half> cL0(TPosition::CO1, 0U, 2U * kNz64L0CElems);

    GlobalTensor<half> xGm, wGm, yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x), static_cast<uint64_t>(m) * k);
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(w), static_cast<uint64_t>(k) * n);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y), static_cast<uint64_t>(m) * n);

    Nd2NzParams nd2nzA{};
    nd2nzA.ndNum = 1U;
    nd2nzA.nValue = static_cast<uint16_t>(m);
    nd2nzA.dValue = static_cast<uint16_t>(k);
    nd2nzA.srcDValue = static_cast<uint16_t>(k);
    nd2nzA.dstNzC0Stride = kFrac;
    nd2nzA.dstNzNStride = 1U;
    DataCopy(aL1, xGm, nd2nzA);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);

    LoadData2DParams loadA{};
    loadA.repeatTimes = static_cast<uint8_t>(k / kFrac);
    loadA.srcStride = 1U;
    LoadData(aL0, aL1, loadA);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);

    const uint32_t kBlocks = k / kNz64KBlock;
    const uint32_t kSlabs = (kBlocks + kNz64SlabBlocks - 1U) / kNz64SlabBlocks;
    bool bL0Busy[2] = {false, false};
    bool cL0Busy[2] = {false, false};
    uint32_t bStep = 0U;
    uint32_t stripIdx = 0U;
    uint64_t stripGmBase = 0ULL;

    for (uint32_t n0 = 0U; n0 < n;) {
        const uint32_t nRem = n - n0;
        const uint32_t nStep = (nRem > 256U && nRem <= 320U) ? nRem : ((nRem < 256U) ? nRem : 256U);
        const uint32_t cSlot = stripIdx & 1U;
        const uint32_t prime = (kSlabs < kNz64RingSlots) ? kSlabs : kNz64RingSlots;

        if (stripIdx > 0U) {
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        }
        for (uint32_t s = 0U; s < prime; ++s) {
            const uint32_t kb0 = s * kNz64SlabBlocks;
            const uint32_t curBlocks = (kBlocks - kb0 < kNz64SlabBlocks) ? (kBlocks - kb0) : kNz64SlabBlocks;
            QueueNz64Slab(bL1, wGm, stripGmBase, s, kb0, curBlocks, nStep);
        }

        if (cL0Busy[cSlot]) {
            WaitEv67<PIPE_FIX, PIPE_M>(cSlot);
            cL0Busy[cSlot] = false;
        }

        LoadData2dTransposeParams loadB{};
        loadB.repeatTimes = static_cast<uint8_t>(nStep / kFrac);
        loadB.srcStride = 4U;

        MmadParams mul{};
        mul.m = kFrac;
        mul.n = static_cast<uint16_t>(nStep);
        mul.k = kNz64KSub;

        for (uint32_t s = 0U; s < kSlabs; ++s) {
            const uint32_t ring = s & 3U;
            const uint32_t kb0 = s * kNz64SlabBlocks;
            const uint32_t curBlocks = (kBlocks - kb0 < kNz64SlabBlocks) ? (kBlocks - kb0) : kNz64SlabBlocks;
            WaitEv03<PIPE_MTE2, PIPE_MTE1>(ring);
            for (uint32_t b = 0U; b < curBlocks; ++b) {
                const uint32_t kb = kb0 + b;
                const uint32_t b1Off = ring * kNz64SlabElems + b * kNz64KBlock * nStep;
                for (uint32_t kHalf = 0U; kHalf < 2U; ++kHalf, ++bStep) {
                    const uint32_t bSlot = bStep & 1U;
                    if (bL0Busy[bSlot]) {
                        WaitEv45<PIPE_M, PIPE_MTE1>(bSlot);
                        bL0Busy[bSlot] = false;
                    }
                    const uint32_t b0Off = bSlot * kNz64L0BElems;
                    LoadDataWithTranspose(bL0[b0Off], bL1[b1Off + (kHalf * 2U) * 256U], loadB);
                    LoadDataWithTranspose(bL0[b0Off + kFrac * nStep], bL1[b1Off + (kHalf * 2U + 1U) * 256U], loadB);
                    SetEv45<PIPE_MTE1, PIPE_M>(bSlot);
                    if (b + 1U == curBlocks && kHalf == 1U && s + kNz64RingSlots < kSlabs) {
                        const uint32_t nKb0 = (s + kNz64RingSlots) * kNz64SlabBlocks;
                        const uint32_t nBlocks = (kBlocks - nKb0 < kNz64SlabBlocks) ? (kBlocks - nKb0) :
                                                                                      kNz64SlabBlocks;
                        SetEv03<PIPE_MTE1, PIPE_MTE2>(ring);
                        WaitEv03<PIPE_MTE1, PIPE_MTE2>(ring);
                        QueueNz64Slab(bL1, wGm, stripGmBase, ring, nKb0, nBlocks, nStep);
                    }
                    WaitEv45<PIPE_MTE1, PIPE_M>(bSlot);
                    mul.cmatrixInitVal = (kb == 0U && kHalf == 0U);
                    Mmad(cL0[cSlot * kNz64L0CElems], aL0[(kb * 2U + kHalf) * kFrac * kNz64KSub], bL0[b0Off], mul);
                    SetEv45<PIPE_M, PIPE_MTE1>(bSlot);
                    bL0Busy[bSlot] = true;
                }
            }
        }

        SetEv67<PIPE_M, PIPE_FIX>(cSlot);
        WaitEv67<PIPE_M, PIPE_FIX>(cSlot);

        FixpipeParamsV220 fixParams{};
        fixParams.mSize = static_cast<uint16_t>(m);
        fixParams.nSize = static_cast<uint16_t>(nStep);
        fixParams.srcStride = kFrac;
        fixParams.dstStride = (m == 1U) ? nStep : n;
        fixParams.ndNum = 1U;
        Fixpipe<half, half, CFG_ROW_MAJOR>(yGm[static_cast<uint64_t>(n0)], cL0[cSlot * kNz64L0CElems], fixParams);
        // Prevent Kirin X90 AIC_ERROR 0x40000 L0C bank conflict on small mFrac (mFrac == 16 <= 32).
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        SetEv67<PIPE_FIX, PIPE_M>(cSlot);
        cL0Busy[cSlot] = true;

        stripGmBase += static_cast<uint64_t>(k) * nStep;
        n0 += nStep;
        ++stripIdx;
    }

    if (bL0Busy[0]) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    }
    if (bL0Busy[1]) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
    }
    if (cL0Busy[0]) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
    }
    if (cL0Busy[1]) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    }
    PipeBarrier<PIPE_FIX>();
    set_flag(PIPE_FIX, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_FIX, PIPE_S, EVENT_ID7);
}
} // namespace

extern "C" __global__ __aicore__ void gemv_fp16_local_lm(GM_ADDR x, GM_ADDR w, GM_ADDR y, GM_ADDR workspace,
                                                         GM_ADDR tiling)
{
    using namespace AscendC;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    InitSocState();
    REGISTER_TILING_DEFAULT(GemvFp16LocalLMTiling);
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);

    if (plan.weightLayout == 1U) {
        GemvRowsNz64(x, w, y, plan);
    } else if (plan.m == 1U && plan.k == LONG_K && plan.n == 2048U) {
        GemvRowsNk<true>(x, w, y, plan);
    } else {
        GemvRowsNk<false>(x, w, y, plan);
    }
}
