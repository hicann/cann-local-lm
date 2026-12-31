// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include <cce_aicore_intrinsics.h>
#include <cstdint>

#include "qwen4_fp16_resident_nk.inc"

namespace {
constexpr uint32_t kUbCapBytes = 128U * 1024U;

constexpr uint32_t kStep = 128U;
constexpr uint32_t kSlot = 128U * kStep;
constexpr uint32_t kLayoutNdNk = 1U;
constexpr uint32_t kLayoutDecodeNz = 2U;
// Explicit PLE key-only variant. The FP16 weight layout is still resident NK.
constexpr uint32_t kLayoutPleKeyNk = 4U;
__aicore__ inline int32_t ReadLastLiveRow(GM_ADDR lastLiveRowAddr)
{
    LocalMemAllocator<Hardware::UB> ub;
    auto buf = ub.Alloc<int32_t>(8U);
    static_assert(8U * sizeof(int32_t) <= kUbCapBytes, "UB overflow in ReadLastLiveRow");
    GlobalTensor<int32_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lastLiveRowAddr), 1U);
    DataCopyExtParams copyParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0};
    DataCopyPad(buf, gm, copyParams, padParams);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    const int32_t val = buf.GetValue(0);
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    return val;
}

__aicore__ inline void PackNd2Nz(LocalTensor<half> dst, GlobalTensor<half> src, uint32_t rows, uint32_t cols,
                                 uint32_t stride)
{
    PackNd2NzStride(dst, src, rows, cols, stride, rows);
}

__aicore__ inline void LoadLeft(LocalTensor<half> a, LocalTensor<half> src, uint32_t rows)
{
    LoadData2DParams p{};
    p.repeatTimes = static_cast<uint8_t>(kStep / 16U);
    p.srcStride = static_cast<uint16_t>(rows / 16U);
    for (uint32_t i = 0U; i < rows; i += 16U) {
        LoadData(a[i * kStep], src[i * 16U], p);
    }
}

__aicore__ inline void LoadRight(LocalTensor<half> b, LocalTensor<half> src, uint32_t cols, bool transposed)
{
    if (transposed) {
        LoadData2DParams p{};
        p.repeatTimes = static_cast<uint8_t>((kStep * cols) / 256U);
        p.srcStride = 1U;
        LoadData(b, src, p);
    } else {
        LoadData2dTransposeParams p{};
        p.repeatTimes = static_cast<uint8_t>(cols / 16U);
        p.srcStride = static_cast<uint16_t>(kStep / 16U);
        for (uint32_t i = 0U; i < kStep; i += 16U) {
            LoadDataWithTranspose(b[i * cols], src[i * 16U], p);
        }
    }
}

// 1-shot contiguous LoadDataWithTranspose for K=512 Decode NZ layout stored linearly as [32, kTN/16, 16, 16] in L1.
// Both (kTN=128, kSubK=128) and (kTN=256, kSubK=64) are 64 contiguous 16x16 fractals (32 KiB) in L1!
__aicore__ inline void LoadRight64x16DecodeNzContig(LocalTensor<half> b, LocalTensor<half> src)
{
    LoadData2dTransposeParams p{};
    p.repeatTimes = 64U;
    p.srcStride = 1U;
    LoadDataWithTranspose(b, src, p);
}

// 1-shot DataCopy for weight_layout == 2 Decode NZ layout [32, totalN/16, 16, 16] -> L1 [numSlices, kTN/16, 16, 16].
// Replaces 32 strided 512B-burst DataCopy calls with a single strided DataCopy (blockLen = kTN <= 256 < 4096).
template <uint32_t kTN>
__aicore__ inline void LoadDecodeNzK512Range(LocalTensor<half> b1Slot, GlobalTensor<half> right, uint32_t n0,
                                             uint32_t totalN, uint32_t kSlice0, uint32_t numSlices)
{
    static_assert(kTN < 4096U, "DataCopyParams::blockLen must be < 4096 on Kirin X90");
    constexpr uint32_t kDepth = 16U;
    const uint64_t srcOff = static_cast<uint64_t>(kSlice0 * kDepth) * totalN + static_cast<uint64_t>(n0) * kDepth;
    const uint32_t dstOff = kSlice0 * kDepth * kTN;
    const DataCopyParams cp{static_cast<uint16_t>(numSlices),
                            static_cast<uint16_t>(kTN),          // kTN blocks (4 or 8 KiB) < 4096
                            static_cast<uint16_t>(totalN - kTN), // totalN <= 8192 -> <= 8064
                            0U};
    DataCopy(b1Slot[dstOff], right[srcOff], cp);
}

__aicore__ inline void DrainCubePanel()
{
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
}

// M-outer A-stationary hot path for weight_layout == 2, K == 512, N % 256 == 0 (40x shared_down_proj: K=512, N=2048):
//   - liveRows <= 128 (MTE2-bound): kTN=128, kSubK=128 (halves cold-start prime & epilogue Cube+Fixpipe tail!).
//   - liveRows > 128 (Cube-bound):  kTN=256, kSubK=64 with sequential alternating L0C (0 Fixpipe stall because
//     Fixpipe 128x256 = 8.3K cyc matches Cube = 8.2K cyc, vs 2x row-starts on kTN=128!) + split-K cold-start hiding.
__aicore__ inline void RunDecodeNzK512M128(GlobalTensor<half> left, GlobalTensor<half> right, GlobalTensor<half> out,
                                           const Fp16MatmulNzPrefillTiling& t, uint32_t liveRows)
{
    constexpr uint32_t kTM = 128U;
    constexpr uint32_t kTN = 128U;
    constexpr uint32_t kSubK = 128U;
    constexpr uint32_t kKSteps = 4U;               // 512 / 128
    constexpr uint32_t kASubElems = kTM * 512U;    // 65536 halfs = 128 KiB
    constexpr uint32_t kBPanelElems = 512U * kTN;  // 65536 halfs = 128 KiB
    constexpr uint32_t kA0SlotElems = kTM * kSubK; // 16384 halfs = 32 KiB
    constexpr uint32_t kB0SlotElems = kSubK * kTN; // 16384 halfs = 32 KiB
    constexpr uint32_t kC0SlotElems = kTM * kTN;   // 16384 halfs = 32 KiB

    static_assert((kASubElems + 2U * kBPanelElems) * sizeof(half) <= kL1CapBytes, "DecodeNzK512M128 L1 overflow");
    static_assert((2U * kA0SlotElems) * sizeof(half) <= kL0ACapBytes, "DecodeNzK512M128 L0A overflow");
    static_assert((2U * kB0SlotElems) * sizeof(half) <= kL0BCapBytes, "DecodeNzK512M128 L0B overflow");
    static_assert((2U * kC0SlotElems) * sizeof(half) <= kL0CCapBytes, "DecodeNzK512M128 L0C overflow");

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    auto a1 = l1.Alloc<TPosition::A1, half, kASubElems>();          // 128 KiB
    auto b1 = l1.Alloc<TPosition::B1, half, 2U * kBPanelElems>();   // 256 KiB
    auto a0 = l0a.Alloc<TPosition::A2, half, 2U * kA0SlotElems>();  // 64 KiB
    auto b0 = l0b.Alloc<TPosition::B2, half, 2U * kB0SlotElems>();  // 64 KiB
    auto c0 = l0c.Alloc<TPosition::CO1, half, 2U * kC0SlotElems>(); // 64 KiB

    const uint32_t mFrac = CeilDivU(liveRows, 16U) * 16U;
    const uint32_t nPanels = t.n / kTN;

    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);

    PackNd2NzStride(a1[0U], left[0U], liveRows, 256U, 512U, mFrac);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);

    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    LoadDecodeNzK512Range<kTN>(b1[0U], right, 0U, t.n, 0U, 16U);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);

    PackNd2NzStride(a1[mFrac * 256U], left[256U], liveRows, 256U, 512U, mFrac);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);

    LoadDecodeNzK512Range<kTN>(b1[0U], right, 0U, t.n, 16U, 16U);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

    if (nPanels > 1U) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
        LoadDecodeNzK512Range<kTN>(b1[kBPanelElems], right, kTN, t.n, 0U, 32U);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
    }

    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);

    for (uint32_t step = 0U; step < nPanels; ++step) {
        const uint32_t n0 = step * kTN;
        const uint32_t bSlot = step & 1U;
        const uint32_t nextBSlot = bSlot ^ 1U;
        const uint32_t cSlot = step & 1U;

        if (step == 0U) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        } else {
            WaitSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(bSlot);
            if (step + 1U < nPanels) {
                WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID4, EVENT_ID5>(nextBSlot);
                LoadDecodeNzK512Range<kTN>(b1[nextBSlot * kBPanelElems], right, (step + 1U) * kTN, t.n, 0U, 32U);
                SetSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(nextBSlot);
            }
        }

        auto b1Cur = b1[bSlot * kBPanelElems];
        auto acc = c0[cSlot * kC0SlotElems];

        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        LoadLeft128(a0[0U], a1[0U], mFrac);
        LoadRight64x16DecodeNzContig(b0[0U], b1Cur[0U]);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

        for (uint32_t s = 0U; s < kKSteps; ++s) {
            const uint32_t cur = s & 1U;
            const uint32_t nxt = cur ^ 1U;
            if (s + 1U < kKSteps) {
                if ((step == 0U) && (s == 1U)) {
                    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
                    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
                }
                WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(nxt);
                LoadLeft128(a0[nxt * kA0SlotElems], a1[(s + 1U) * mFrac * kSubK], mFrac);
                LoadRight64x16DecodeNzContig(b0[nxt * kB0SlotElems], b1Cur[(s + 1U) * kB0SlotElems]);
                SetSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID0, EVENT_ID1>(nxt);
            }
            WaitSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID0, EVENT_ID1>(cur);
            if (s == 0U) {
                WaitSlotFlag<PIPE_FIX, PIPE_M, EVENT_ID2, EVENT_ID3>(cSlot);
            }
            mad(reinterpret_cast<__cc__ half*>(acc.GetPhyAddr()),
                reinterpret_cast<__ca__ half*>(a0[cur * kA0SlotElems].GetPhyAddr()),
                reinterpret_cast<__cb__ half*>(b0[cur * kB0SlotElems].GetPhyAddr()), 0, static_cast<uint16_t>(mFrac),
                static_cast<uint16_t>(kSubK), static_cast<uint16_t>(kTN), 0, false, false, s == 0U);
            SetSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(cur);
        }

        SetSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID4, EVENT_ID5>(bSlot);

        FixpipeParamsV220 store{};
        store.mSize = static_cast<uint16_t>(liveRows);
        store.nSize = static_cast<uint16_t>(kTN);
        store.srcStride = static_cast<uint16_t>(mFrac);
        store.dstStride = t.n;
        store.ndNum = 1U;
        SetSlotFlag<PIPE_M, PIPE_FIX, EVENT_ID2, EVENT_ID3>(cSlot);
        WaitSlotFlag<PIPE_M, PIPE_FIX, EVENT_ID2, EVENT_ID3>(cSlot);
        Fixpipe<half, half, kRowMajor>(out[n0], acc, store);
        SetSlotFlag<PIPE_FIX, PIPE_M, EVENT_ID2, EVENT_ID3>(cSlot);
    }

    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
    PipeBarrier<PIPE_FIX>();
}

__aicore__ inline void RunAStationaryDecodeNzK512(GlobalTensor<half> left, GlobalTensor<half> right,
                                                  GlobalTensor<half> out, const Fp16MatmulNzPrefillTiling& t,
                                                  uint32_t liveRows)
{
    if (liveRows <= 128U) {
        RunDecodeNzK512M128(left, right, out, t, liveRows);
        return;
    }

    constexpr uint32_t kTM = 128U;
    constexpr uint32_t kTN = 256U;
    constexpr uint32_t kSubK = 64U;
    constexpr uint32_t kKSteps = 8U; // 512 / 64
    constexpr uint32_t kMSuper = 512U;
    constexpr uint32_t kASubElems = kTM * 512U;    // 65536 halfs = 128 KiB
    constexpr uint32_t kBPanelElems = 512U * kTN;  // 131072 halfs = 256 KiB
    constexpr uint32_t kA0SlotElems = kTM * kSubK; // 8192 halfs = 16 KiB
    constexpr uint32_t kB0SlotElems = kSubK * kTN; // 16384 halfs = 32 KiB
    constexpr uint32_t kC0SlotElems = kTM * kTN;   // 32768 halfs = 64 KiB

    static_assert((4U * kASubElems + 2U * kBPanelElems) * sizeof(half) <= kL1CapBytes, "DecodeNzK512 L1 overflow");
    static_assert((2U * kA0SlotElems) * sizeof(half) <= kL0ACapBytes, "DecodeNzK512 L0A overflow");
    static_assert((2U * kB0SlotElems) * sizeof(half) <= kL0BCapBytes, "DecodeNzK512 L0B overflow");
    static_assert((2U * kC0SlotElems) * sizeof(half) <= kL0CCapBytes, "DecodeNzK512 L0C overflow");

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    auto a1 = l1.Alloc<TPosition::A1, half, 4U * kASubElems>();     // 512 KiB
    auto b1 = l1.Alloc<TPosition::B1, half, 2U * kBPanelElems>();   // 512 KiB
    auto a0 = l0a.Alloc<TPosition::A2, half, 2U * kA0SlotElems>();  // 32 KiB
    auto b0 = l0b.Alloc<TPosition::B2, half, 2U * kB0SlotElems>();  // 64 KiB
    auto c0 = l0c.Alloc<TPosition::CO1, half, 2U * kC0SlotElems>(); // 128 KiB

    const uint32_t nPanels = t.n / kTN;

    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);    // L0 slot 0
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);    // L0 slot 1
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);     // c0[0]
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);     // c0[1]
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4); // b1[0]
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5); // b1[1]

    uint32_t tileIdx = 0U;

    for (uint32_t mBase = 0U; mBase < liveRows; mBase += kMSuper) {
        if (mBase > 0U) {
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        }
        const uint32_t remRows = liveRows - mBase;
        const uint32_t subCount = MinU(4U, CeilDivU(remRows, kTM));
        uint32_t subValid[4] = {0U, 0U, 0U, 0U};
        uint32_t subFrac[4] = {0U, 0U, 0U, 0U};
        for (uint32_t sub = 0U; sub < subCount; ++sub) {
            const uint32_t m0 = mBase + sub * kTM;
            subValid[sub] = MinU(kTM, liveRows - m0);
            subFrac[sub] = CeilDivU(subValid[sub], 16U) * 16U;
        }

        const bool reverse = ((mBase / kMSuper) & 1U) != 0U;
        auto ntOf = [&](uint32_t step) __aicore__ -> uint32_t { return reverse ? (nPanels - 1U - step) : step; };

        auto runTile = [&](uint32_t sub, uint32_t n0, LocalTensor<half> b1Cur, bool splitSecondHalfWait) __aicore__ {
            const uint32_t m0 = mBase + sub * kTM;
            const uint32_t validRows = subValid[sub];
            const uint32_t mFrac = subFrac[sub];
            const uint32_t cSlot = tileIdx & 1U;
            ++tileIdx;

            auto a1Sub = a1[sub * kASubElems];
            auto acc = c0[cSlot * kC0SlotElems];

            // Preload s = 0 into slot 0
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            LoadLeft64(a0[0U], a1Sub[0U], mFrac);
            LoadRight64x16DecodeNzContig(b0[0U], b1Cur[0U]);
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

            for (uint32_t s = 0U; s < kKSteps; ++s) {
                const uint32_t cur = s & 1U;
                const uint32_t nxt = cur ^ 1U;
                if (s + 1U < kKSteps) {
                    if (splitSecondHalfWait && (s == 3U)) {
                        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2); // a1[0] second half
                        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4); // b1[0] second half
                    }
                    WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(nxt);
                    LoadLeft64(a0[nxt * kA0SlotElems], a1Sub[(s + 1U) * mFrac * kSubK], mFrac);
                    LoadRight64x16DecodeNzContig(b0[nxt * kB0SlotElems], b1Cur[(s + 1U) * kB0SlotElems]);
                    SetSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID0, EVENT_ID1>(nxt);
                }
                WaitSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID0, EVENT_ID1>(cur);
                if (s == 0U) {
                    WaitSlotFlag<PIPE_FIX, PIPE_M, EVENT_ID2, EVENT_ID3>(cSlot);
                }
                mad(reinterpret_cast<__cc__ half*>(acc.GetPhyAddr()),
                    reinterpret_cast<__ca__ half*>(a0[cur * kA0SlotElems].GetPhyAddr()),
                    reinterpret_cast<__cb__ half*>(b0[cur * kB0SlotElems].GetPhyAddr()), 0,
                    static_cast<uint16_t>(mFrac), static_cast<uint16_t>(kSubK), static_cast<uint16_t>(kTN), 0, false,
                    false, s == 0U);
                SetSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(cur);
            }

            FixpipeParamsV220 store{};
            store.mSize = static_cast<uint16_t>(validRows);
            store.nSize = static_cast<uint16_t>(kTN);
            store.srcStride = static_cast<uint16_t>(mFrac);
            store.dstStride = t.n;
            store.ndNum = 1U;
            SetSlotFlag<PIPE_M, PIPE_FIX, EVENT_ID2, EVENT_ID3>(cSlot);
            WaitSlotFlag<PIPE_M, PIPE_FIX, EVENT_ID2, EVENT_ID3>(cSlot);
            Fixpipe<half, half, kRowMajor>(out[static_cast<uint64_t>(m0) * t.n + n0], acc, store);
            SetSlotFlag<PIPE_FIX, PIPE_M, EVENT_ID2, EVENT_ID3>(cSlot);
        };

        // Split-K cold-start hiding: load k=0..255 of a1[0] (64 KiB) + b1[0] (128 KiB) first so Cube starts in ~10K cyc
        // instead of ~28.4K cyc while k=256..511 + a1[1..subCount-1] + b1[1] load in parallel!
        PackNd2NzStride(a1[0U], left[static_cast<uint64_t>(mBase) * 512U], subValid[0], 256U, 512U, subFrac[0]);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);

        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        const uint32_t n0_0 = ntOf(0U) * kTN;
        LoadDecodeNzK512Range<kTN>(b1[0U], right, n0_0, t.n, 0U, 16U);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);

        PackNd2NzStride(a1[subFrac[0] * 256U], left[static_cast<uint64_t>(mBase) * 512U + 256U], subValid[0], 256U,
                        512U, subFrac[0]);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);

        LoadDecodeNzK512Range<kTN>(b1[0U], right, n0_0, t.n, 16U, 16U);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

        if (subCount > 1U) {
            for (uint32_t sub = 1U; sub < subCount; ++sub) {
                const uint32_t m0 = mBase + sub * kTM;
                PackNd2NzStride(a1[sub * kASubElems], left[static_cast<uint64_t>(m0) * 512U], subValid[sub], 512U, 512U,
                                subFrac[sub]);
            }
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        }
        if (nPanels > 1U) {
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
            LoadDecodeNzK512Range<kTN>(b1[kBPanelElems], right, ntOf(1U) * kTN, t.n, 0U, 32U);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        }

        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        runTile(0U, n0_0, b1[0U], true);

        if (subCount > 1U) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
            for (uint32_t sub = 1U; sub < subCount; ++sub) {
                runTile(sub, n0_0, b1[0U], false);
            }
        }
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);

        for (uint32_t step = 1U; step < nPanels; ++step) {
            const uint32_t n0 = ntOf(step) * kTN;
            const uint32_t bSlot = step & 1U;
            const uint32_t nextBSlot = bSlot ^ 1U;

            WaitSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(bSlot);
            if (step + 1U < nPanels) {
                WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID4, EVENT_ID5>(nextBSlot);
                LoadDecodeNzK512Range<kTN>(b1[nextBSlot * kBPanelElems], right, ntOf(step + 1U) * kTN, t.n, 0U, 32U);
                SetSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(nextBSlot);
            }

            auto b1Cur = b1[bSlot * kBPanelElems];
            for (uint32_t sub = 0U; sub < subCount; ++sub) {
                runTile(sub, n0, b1Cur, false);
            }
            SetSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID4, EVENT_ID5>(bSlot);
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

__aicore__ inline void RunAStationaryResidentNkK2048(GlobalTensor<half> left, GlobalTensor<half> right,
                                                     GlobalTensor<half> out, const Fp16MatmulNzPrefillTiling& t,
                                                     uint32_t liveRows)
{
    uint32_t superIdx = 0U;
    for (uint32_t mBase = 0U; mBase < liveRows; ++superIdx) {
        const uint32_t remRows = liveRows - mBase;
        if (remRows <= 128U) {
            RunResidentNkK2048M128(left, right, out, t, mBase, remRows);
            break;
        }
        if (remRows <= 192U) {
            RunResidentNkK2048M192(left, right, out, t, mBase, remRows);
            break;
        }
        const uint32_t chunkRows = MinU(256U, remRows);
        RunResidentNkK2048M256(left, right, out, t, mBase, chunkRows, (superIdx & 1U) != 0U);
        mBase += chunkRows;
    }
    PipeBarrier<PIPE_FIX>();
}

// Keep one 128-column N panel resident in L1 across all live M tiles and accumulate K directly in L0C.
__aicore__ inline void RunResidentWeight(GlobalTensor<half> left, GlobalTensor<half> right, GlobalTensor<half> out,
                                         const Fp16MatmulNzPrefillTiling& t, uint32_t liveRows)
{
    static_assert((2U * kSlot + 2048U * 128U) * sizeof(half) <= kL1CapBytes, "ResidentWeight L1 overflow");
    static_assert((2U * kSlot) * sizeof(half) <= kL0ACapBytes, "ResidentWeight L0A overflow");
    static_assert((2U * kSlot) * sizeof(half) <= kL0BCapBytes, "ResidentWeight L0B overflow");
    static_assert((2U * kSlot) * sizeof(half) <= kL0CCapBytes, "ResidentWeight L0C overflow");

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    auto a1 = l1.Alloc<TPosition::A1, half, 2U * kSlot>();
    auto b1 = l1.Alloc<TPosition::B1, half, 2048U * 128U>();
    auto a0 = l0a.Alloc<TPosition::A2, half, 2U * kSlot>();
    auto b0 = l0b.Alloc<TPosition::B2, half, 2U * kSlot>();
    auto c0 = l0c.Alloc<TPosition::CO1, half, 2U * kSlot>();

    const uint32_t tm = ((t.m % 128U) == 0U) ? 128U : 64U;
    const uint32_t liveMTiles = (liveRows + tm - 1U) / tm;
    const uint32_t steps = t.k / kStep;
    const uint32_t tasks = liveMTiles * steps;
    const uint32_t depth = t.k / 32U;
    const DataCopyParams copyNz{8U, static_cast<uint16_t>(depth), 0U, static_cast<uint16_t>(kStep - depth)};
    FixpipeParamsV220 store{};
    store.mSize = static_cast<uint16_t>(tm);
    store.nSize = 128U;
    store.srcStride = static_cast<uint16_t>(tm);
    store.dstStride = t.n;
    store.ndNum = 1U;

    for (uint32_t n = 0U; n < t.n; n += 128U) {
        if (t.layout == kLayoutResidentNk) {
            PackNd2Nz(b1, right[static_cast<uint64_t>(n) * t.k], 128U, t.k, t.k);
        } else {
            for (uint32_t k = 0U; k < t.k; k += depth) {
                const uint32_t dst = (k / kStep) * kSlot + (k % kStep) * 16U;
                const uint64_t srcOff = static_cast<uint64_t>(k) * t.n + static_cast<uint64_t>(n) * depth;
                DataCopy(b1[dst], right[srcOff], copyNz);
            }
        }
        auto queueA = [&](uint32_t task) __aicore__ {
            const uint32_t slot = task & 1U;
            const uint64_t pos = static_cast<uint64_t>(task / steps) * tm * t.k +
                                 static_cast<uint64_t>(task % steps) * kStep;
            PackNd2Nz(a1[slot * kSlot], left[pos], tm, kStep, t.k);
            SetSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(slot);
        };
        queueA(0U);
        if (tasks > 1U) {
            queueA(1U);
        }
        for (uint32_t task = 0U; task < tasks; ++task) {
            const uint32_t slot = task & 1U;
            const uint32_t off = slot * kSlot;
            const uint32_t rowTile = task / steps;
            const uint32_t step = task % steps;
            const uint32_t cSlot = rowTile & 1U;
            auto acc = c0[cSlot * kSlot];

            WaitSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(slot);
            if (task >= 2U) {
                WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(slot);
            }
            LoadLeft(a0[off], a1[off], tm);
            LoadRight(b0[off], b1[step * kSlot], 128U, t.layout == kLayoutResidentNk);
            SetSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID0, EVENT_ID1>(slot);
            if (task + 2U < tasks) {
                SetSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(slot);
                WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(slot);
                queueA(task + 2U);
            }
            WaitSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID0, EVENT_ID1>(slot);
            if ((step == 0U) && (rowTile >= 2U)) {
                WaitSlotFlag<PIPE_FIX, PIPE_M, EVENT_ID2, EVENT_ID3>(cSlot);
            }
            mad(reinterpret_cast<__cc__ half*>(acc.GetPhyAddr()), reinterpret_cast<__ca__ half*>(a0[off].GetPhyAddr()),
                reinterpret_cast<__cb__ half*>(b0[off].GetPhyAddr()), 0, tm, kStep, 128U, 0, false, false, step == 0U);
            if (task + 2U < tasks) {
                SetSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(slot);
            }
            if (step + 1U == steps) {
                SetSlotFlag<PIPE_M, PIPE_FIX, EVENT_ID2, EVENT_ID3>(cSlot);
                WaitSlotFlag<PIPE_M, PIPE_FIX, EVENT_ID2, EVENT_ID3>(cSlot);
                const uint64_t outOff = static_cast<uint64_t>(rowTile) * tm * t.n + n;
                Fixpipe<half, half, kRowMajor>(out[outOff], acc, store);
                if (rowTile + 2U < liveMTiles) {
                    SetSlotFlag<PIPE_FIX, PIPE_M, EVENT_ID2, EVENT_ID3>(cSlot);
                }
            }
        }
        DrainCubePanel();
    }
    PipeBarrier<PIPE_FIX>();
}

__aicore__ inline void RunTiledMatmul(GlobalTensor<half> left, GlobalTensor<half> right, GlobalTensor<half> out,
                                      const Fp16MatmulNzPrefillTiling& t, uint32_t liveRows)
{
    static_assert((4U * kSlot) * sizeof(half) <= kL1CapBytes, "TiledMatmul L1 overflow");
    static_assert((2U * kSlot) * sizeof(half) <= kL0ACapBytes, "TiledMatmul L0A overflow");
    static_assert((2U * kSlot) * sizeof(half) <= kL0BCapBytes, "TiledMatmul L0B overflow");
    static_assert((kSlot) * sizeof(half) <= kL0CCapBytes, "TiledMatmul L0C overflow");

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    auto a1 = l1.Alloc<TPosition::A1, half, 2U * kSlot>();
    auto b1 = l1.Alloc<TPosition::B1, half, 2U * kSlot>();
    auto a0 = l0a.Alloc<TPosition::A2, half, 2U * kSlot>();
    auto b0 = l0b.Alloc<TPosition::B2, half, 2U * kSlot>();
    auto c0 = l0c.Alloc<TPosition::CO1, half, kSlot>();

    const uint32_t tm = ((t.m % 128U) == 0U) ? 128U : 64U;
    const uint32_t tn = (t.n == 16U) ? 16U : (((t.n % 128U) == 0U) ? 128U : 64U);
    const uint32_t liveMTiles = (liveRows + tm - 1U) / tm;
    const uint32_t nTiles = t.n / tn;
    const uint32_t steps = t.k / kStep;
    const bool transposed = (t.layout == kLayoutNdNk);
    FixpipeParamsV220 store{};
    store.mSize = static_cast<uint16_t>(tm);
    store.nSize = static_cast<uint16_t>(tn);
    store.srcStride = static_cast<uint16_t>(tm);
    store.dstStride = t.n;
    store.ndNum = 1U;

    const uint32_t totalTiles = liveMTiles * nTiles;
    for (uint32_t tile = 0U; tile < totalTiles; ++tile) {
        const uint32_t m = (tile / nTiles) * tm;
        const uint32_t n = (tile % nTiles) * tn;
        for (uint32_t step = 0U; step < steps; ++step) {
            const uint32_t k = step * kStep;
            const uint32_t slot = step & 1U;
            const uint32_t off = slot * kSlot;
            if (step >= 2U) {
                WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(slot);
            }
            PackNd2Nz(a1[off], left[static_cast<uint64_t>(m) * t.k + k], tm, kStep, t.k);
            if (transposed) {
                PackNd2Nz(b1[off], right[static_cast<uint64_t>(n) * t.k + k], tn, kStep, t.k);
            } else {
                PackNd2Nz(b1[off], right[static_cast<uint64_t>(k) * t.n + n], kStep, tn, t.n);
            }
            SetSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(slot);
            WaitSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(slot);
            if (step >= 2U) {
                WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(slot);
            }
            LoadLeft(a0[off], a1[off], tm);
            LoadRight(b0[off], b1[off], tn, transposed);
            if (step + 2U < steps) {
                SetSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(slot);
            }
            SetSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID0, EVENT_ID1>(slot);
            WaitSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID0, EVENT_ID1>(slot);
            mad(reinterpret_cast<__cc__ half*>(c0.GetPhyAddr()), reinterpret_cast<__ca__ half*>(a0[off].GetPhyAddr()),
                reinterpret_cast<__cb__ half*>(b0[off].GetPhyAddr()), 0, tm, kStep, tn, 0, false, false, step == 0U);
            if (step + 2U < steps) {
                SetSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(slot);
            }
        }
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        Fixpipe<half, half, kRowMajor>(out[static_cast<uint64_t>(m) * t.n + n], c0, store);
        DrainCubePanel();
    }
    PipeBarrier<PIPE_FIX>();
}
} // namespace

extern "C" __global__ __aicore__ void fp16_matmul_nz_prefill_local_lm(GM_ADDR x1, GM_ADDR x2, GM_ADDR lastLiveRow,
                                                                      GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(Fp16MatmulNzPrefillTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    InitSocState();
    static_cast<void>(workspace);
    if ((GetBlockIdx() > 0U) || (x1 == nullptr) || (x2 == nullptr) || (lastLiveRow == nullptr) || (y == nullptr)) {
        return;
    }
    GET_TILING_DATA(t, tiling);
    if ((t.m == 0U) || (t.k == 0U) || (t.n == 0U)) {
        return;
    }

    const int32_t last = ReadLastLiveRow(lastLiveRow);
    const uint32_t liveRows = (last >= 0 && static_cast<uint32_t>(last) < t.m) ? (static_cast<uint32_t>(last) + 1U) :
                                                                                 t.m;

    GlobalTensor<half> left;
    GlobalTensor<half> right;
    GlobalTensor<half> out;
    left.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x1), static_cast<uint64_t>(t.m) * t.k);
    right.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x2), static_cast<uint64_t>(t.k) * t.n);
    out.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y), static_cast<uint64_t>(t.m) * t.n);

    if ((t.layout == kLayoutDecodeNz) && (t.k == 512U) && ((t.n % 256U) == 0U)) {
        RunAStationaryDecodeNzK512(left, right, out, t, liveRows);
    } else if (t.layout == kLayoutPleKeyNk) {
        // The host guarantees m is a multiple of 64. A short final M256
        // panel can read full physical rows while Gate observes the original extent.
        const uint32_t rows = ((liveRows % 256U) > 192U) ? CeilDivU(liveRows, 64U) * 64U : liveRows;
        RunAStationaryResidentNkK2048(left, right, out, t, rows);
    } else if ((t.layout == kLayoutResidentNk) && (t.k == 2048U) && ((t.n % 256U) == 0U)) {
        RunAStationaryResidentNkK2048(left, right, out, t, liveRows);
    } else if ((t.layout == kLayoutDecodeNz) || (t.layout == kLayoutResidentNk)) {
        RunResidentWeight(left, right, out, t, liveRows);
    } else {
        RunTiledMatmul(left, right, out, t, liveRows);
    }
}
