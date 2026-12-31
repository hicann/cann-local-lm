// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

struct Fp16MatmulNzPrefillTiling {
    uint32_t m;
    uint32_t k;
    uint32_t n;
    uint32_t layout;
};
static_assert(sizeof(Fp16MatmulNzPrefillTiling) % 8U == 0U, "Tiling struct must be 8-byte aligned");

namespace {
using namespace AscendC;

constexpr uint32_t kL1CapBytes = 1024U * 1024U;
constexpr uint32_t kL0ACapBytes = 64U * 1024U;
constexpr uint32_t kL0BCapBytes = 64U * 1024U;
constexpr uint32_t kL0CCapBytes = 128U * 1024U;
constexpr uint32_t kLayoutResidentNk = 3U;
constexpr FixpipeConfig kRowMajor(CO2Layout::ROW_MAJOR);

__aicore__ inline uint32_t CeilDivU(uint32_t a, uint32_t b)
{
    return (a + b - 1U) / b;
}

__aicore__ inline uint32_t MinU(uint32_t a, uint32_t b)
{
    return (a < b) ? a : b;
}

// Compile-time literal event_t wrappers so bisheng ALWAYS emits immediate-form SET_FLAG / WAIT_FLAG
// (zero register-form WAIT_FLAG.*.S Xr anywhere in the compiled ELF).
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

__aicore__ inline void LoadLeft128(LocalTensor<half> a, LocalTensor<half> src, uint32_t mFrac)
{
    const LoadData2DParams ld{0U, static_cast<uint8_t>(mFrac / 16U), 1U, 0U, 7U, false, 0U};
#pragma unroll 8
    for (uint32_t k = 0U; k < 8U; ++k) {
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

__aicore__ inline void LoadRight128Transposed(LocalTensor<half> b, LocalTensor<half> src, uint32_t cols)
{
    LoadData2DParams p{};
    p.repeatTimes = static_cast<uint8_t>((128U * cols) / 256U);
    p.srcStride = 1U;
    LoadData(b, src, p);
}


// Shared Resident NK projection. The PLE value kernel supplies an inline
// Gate callback after each 32-column strip. Regular matmul has no callback.
__aicore__ inline void RunResidentNkK2048M128(GlobalTensor<half> left, GlobalTensor<half> right,
                                              GlobalTensor<half> out, const Fp16MatmulNzPrefillTiling& t,
                                              uint32_t mBase, uint32_t validRows)
{
    constexpr uint32_t kTM = 128U;
    constexpr uint32_t kTN = 64U;
    constexpr uint32_t kSubK = 128U;
    constexpr uint32_t kKSteps = 2048U / kSubK;     // 16
    constexpr uint32_t kAL1Elems = kTM * 2048U;     // 512 KiB
    constexpr uint32_t kBPanelElems = kTN * 2048U;  // 256 KiB
    constexpr uint32_t kA0SlotElems = kTM * kSubK;  // 32 KiB
    constexpr uint32_t kB0SlotElems = kSubK * kTN;  // 16 KiB
    constexpr uint32_t kC0SlotElems = kTM * kTN;    // 16 KiB

    static_assert((kAL1Elems + 2U * kBPanelElems) * sizeof(half) <= kL1CapBytes, "K2048M128 L1 overflow");
    static_assert((2U * kA0SlotElems) * sizeof(half) <= kL0ACapBytes, "K2048M128 L0A overflow");
    static_assert((2U * kB0SlotElems) * sizeof(half) <= kL0BCapBytes, "K2048M128 L0B overflow");
    static_assert((2U * kC0SlotElems) * sizeof(half) <= kL0CCapBytes, "K2048M128 L0C overflow");

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    auto a1 = l1.Alloc<TPosition::A1, half, kAL1Elems>();           // 512 KiB
    auto b1 = l1.Alloc<TPosition::B1, half, 2U * kBPanelElems>();   // 512 KiB
    auto a0 = l0a.Alloc<TPosition::A2, half, 2U * kA0SlotElems>();  // 64 KiB
    auto b0 = l0b.Alloc<TPosition::B2, half, 2U * kB0SlotElems>();  // 32 KiB
    auto c0 = l0c.Alloc<TPosition::CO1, half, 2U * kC0SlotElems>(); // 32 KiB

    const uint32_t mFrac = CeilDivU(validRows, 16U) * 16U;
    const uint32_t nTiles = t.n / kTN;

    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);

    PackNd2NzStride(a1, left[static_cast<uint64_t>(mBase) * 2048U], validRows, 2048U, 2048U, mFrac);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);

    // Prime step = 0 split into k=0..1023 (EVENT_ID6) + k=1024..2047 (EVENT_ID4) to hide cold start!
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    PackNd2NzStride(b1[0U], right[0U], kTN, 1024U, 2048U, kTN);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
    PackNd2NzStride(b1[kTN * 1024U], right[1024U], kTN, 1024U, 2048U, kTN);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

    if (nTiles > 1U) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
        PackNd2NzStride(b1[kBPanelElems], right[static_cast<uint64_t>(kTN) * 2048U], kTN, 2048U, 2048U, kTN);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
    }

    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);

    for (uint32_t step = 0U; step < nTiles; ++step) {
        const uint32_t n0 = step * kTN;
        const uint32_t bSlot = step & 1U;
        const uint32_t nextBSlot = bSlot ^ 1U;
        const uint32_t cSlot = step & 1U;

        if (step == 0U) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        } else {
            WaitSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(bSlot);
            if (step + 1U < nTiles) {
                WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID4, EVENT_ID5>(nextBSlot);
                PackNd2NzStride(b1[nextBSlot * kBPanelElems],
                                right[static_cast<uint64_t>((step + 1U) * kTN) * 2048U], kTN, 2048U, 2048U, kTN);
                SetSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(nextBSlot);
            }
        }

        auto b1Cur = b1[bSlot * kBPanelElems];
        auto acc = c0[cSlot * kC0SlotElems];

        // Preload s = 0 into L0 slot 0
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        LoadLeft128(a0[0U], a1[0U], mFrac);
        LoadRight128Transposed(b0[0U], b1Cur[0U], kTN);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

        for (uint32_t s = 0U; s < kKSteps; ++s) {
            const uint32_t cur = s & 1U;
            const uint32_t nxt = cur ^ 1U;
            if (s + 1U < kKSteps) {
                if ((step == 0U) && (s == 7U)) {
                    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
                }
                WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(nxt);
                LoadLeft128(a0[nxt * kA0SlotElems], a1[(s + 1U) * mFrac * kSubK], mFrac);
                LoadRight128Transposed(b0[nxt * kB0SlotElems], b1Cur[(s + 1U) * kB0SlotElems], kTN);
                SetSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID0, EVENT_ID1>(nxt);
            }
            WaitSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID0, EVENT_ID1>(cur);
            if (s == 0U) {
                WaitSlotFlag<PIPE_FIX, PIPE_M, EVENT_ID2, EVENT_ID3>(cSlot);
            }
            mad(reinterpret_cast<__cc__ half*>(acc.GetPhyAddr()),
                reinterpret_cast<__ca__ half*>(a0[cur * kA0SlotElems].GetPhyAddr()),
                reinterpret_cast<__cb__ half*>(b0[cur * kB0SlotElems].GetPhyAddr()),
                0, static_cast<uint16_t>(mFrac), static_cast<uint16_t>(kSubK), static_cast<uint16_t>(kTN),
                0, false, false, s == 0U);
            SetSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(cur);
        }

        SetSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID4, EVENT_ID5>(bSlot);

        FixpipeParamsV220 store{};
        store.mSize = static_cast<uint16_t>(validRows);
        store.nSize = static_cast<uint16_t>(kTN);
        store.srcStride = static_cast<uint16_t>(mFrac);
        store.dstStride = t.n;
        store.ndNum = 1U;
        SetSlotFlag<PIPE_M, PIPE_FIX, EVENT_ID2, EVENT_ID3>(cSlot);
        WaitSlotFlag<PIPE_M, PIPE_FIX, EVENT_ID2, EVENT_ID3>(cSlot);
        Fixpipe<half, half, kRowMajor>(out[static_cast<uint64_t>(mBase) * t.n + n0], acc, store);
        if (mFrac <= 32U) {
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        }
        SetSlotFlag<PIPE_FIX, PIPE_M, EVENT_ID2, EVENT_ID3>(cSlot);
    }

    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
}

// Regime B for ResidentNk K=2048 (128 < remRows <= 192):
// Keeps all <=192 rows of A resident in L1 (768 KiB) + double-buffered B kChunk=1024 (2 x 64x1024 = 256 KiB)!
// Double-buffered L0C (2 x (128x64 + 64x64) = 48 KiB) + double-buffered L0A/L0B sharing every B load across sub0 & sub1.
__aicore__ inline void RunResidentNkK2048M192(GlobalTensor<half> left, GlobalTensor<half> right,
                                              GlobalTensor<half> out, const Fp16MatmulNzPrefillTiling& t,
                                              uint32_t mBase, uint32_t remRows)
{
    constexpr uint32_t kTM0 = 128U;
    constexpr uint32_t kTM1 = 64U;
    constexpr uint32_t kTN = 64U;
    constexpr uint32_t kChunkK = 1024U;
    constexpr uint32_t kSubK = 64U;
    constexpr uint32_t kSubsPerChunk = kChunkK / kSubK; // 16
    constexpr uint32_t kA0L1Elems = kTM0 * 2048U;       // 512 KiB
    constexpr uint32_t kA1L1Elems = kTM1 * 2048U;       // 256 KiB
    constexpr uint32_t kBChunkElems = kTN * kChunkK;    // 128 KiB
    constexpr uint32_t kA0S0Elems = kTM0 * kSubK;       // 16 KiB
    constexpr uint32_t kA0S1Elems = kTM1 * kSubK;       // 8 KiB
    constexpr uint32_t kB0SlotElems = kSubK * kTN;      // 8 KiB
    constexpr uint32_t kC0Elems = kTM0 * kTN;           // 16 KiB
    constexpr uint32_t kC1Elems = kTM1 * kTN;           // 8 KiB

    static_assert((kA0L1Elems + kA1L1Elems + 2U * kBChunkElems) * sizeof(half) <= kL1CapBytes, "K2048M192 L1 overflow");
    static_assert((2U * (kA0S0Elems + kA0S1Elems)) * sizeof(half) <= kL0ACapBytes, "K2048M192 L0A overflow");
    static_assert((2U * kB0SlotElems) * sizeof(half) <= kL0BCapBytes, "K2048M192 L0B overflow");
    static_assert((2U * (kC0Elems + kC1Elems)) * sizeof(half) <= kL0CCapBytes, "K2048M192 L0C overflow");

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    auto a1 = l1.Alloc<TPosition::A1, half, kA0L1Elems + kA1L1Elems>();         // 768 KiB
    auto b1 = l1.Alloc<TPosition::B1, half, 2U * kBChunkElems>();               // 256 KiB
    auto a0 = l0a.Alloc<TPosition::A2, half, 2U * (kA0S0Elems + kA0S1Elems)>(); // 48 KiB
    auto b0 = l0b.Alloc<TPosition::B2, half, 2U * kB0SlotElems>();              // 16 KiB
    auto c0 = l0c.Alloc<TPosition::CO1, half, 2U * (kC0Elems + kC1Elems)>();    // 48 KiB

    const uint32_t valid0 = kTM0;
    const uint32_t mFrac0 = kTM0;
    const uint32_t valid1 = remRows - kTM0;
    const uint32_t mFrac1 = CeilDivU(valid1, 16U) * 16U;
    const uint32_t nTiles = t.n / kTN;

    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0); // a0_s0[0]
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1); // a0_s0[1]
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2); // a0_s1[0]
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3); // a0_s1[1]
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6); // b0[0]
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7); // b0[1]
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);  // cSlot 0
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);  // cSlot 1
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4); // b1[0]
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5); // b1[1]

    PackNd2NzStride(a1[0U], left[static_cast<uint64_t>(mBase) * 2048U], valid0, 2048U, 2048U, mFrac0);
    PackNd2NzStride(a1[kA0L1Elems], left[static_cast<uint64_t>(mBase + kTM0) * 2048U], valid1, 2048U, 2048U, mFrac1);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);

    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    PackNd2NzStride(b1[0U], right[0U], kTN, kChunkK, 2048U, kTN);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);

    for (uint32_t step = 0U; step < nTiles; ++step) {
        const uint32_t n0 = step * kTN;
        const uint32_t cSlot = step & 1U;
        auto cSub0 = c0[cSlot * (kC0Elems + kC1Elems)];
        auto cSub1 = c0[cSlot * (kC0Elems + kC1Elems) + kC0Elems];

        for (uint32_t ch = 0U; ch < 2U; ++ch) {
            const uint32_t bSlot = ch & 1U;
            const uint32_t nextBSlot = bSlot ^ 1U;
            WaitSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(bSlot);
            if (ch == 0U) {
                WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID4, EVENT_ID5>(nextBSlot);
                PackNd2NzStride(b1[nextBSlot * kBChunkElems],
                                right[static_cast<uint64_t>(n0) * 2048U + kChunkK], kTN, kChunkK, 2048U, kTN);
                SetSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(nextBSlot);
            } else if (step + 1U < nTiles) {
                WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID4, EVENT_ID5>(nextBSlot);
                PackNd2NzStride(b1[nextBSlot * kBChunkElems],
                                right[static_cast<uint64_t>((step + 1U) * kTN) * 2048U], kTN, kChunkK, 2048U, kTN);
                SetSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(nextBSlot);
            }

            auto b1Cur = b1[bSlot * kBChunkElems];
            const uint32_t sBase = ch * kSubsPerChunk;

            // Preload sub=0: a0_s0[0] + b0[0]
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
            LoadLeft64(a0[0U], a1[sBase * mFrac0 * kSubK], mFrac0);
            LoadRight64Transposed(b0[0U], b1Cur[0U], kTN);
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

            for (uint32_t s = 0U; s < kSubsPerChunk; ++s) {
                const uint32_t cur = s & 1U;
                const uint32_t nxt = cur ^ 1U;
                const uint32_t sAbs = sBase + s;

                WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(cur);
                LoadLeft64(a0[2U * kA0S0Elems + cur * kA0S1Elems],
                           a1[kA0L1Elems + sAbs * mFrac1 * kSubK], mFrac1);
                SetSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID2, EVENT_ID3>(cur);

                WaitSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID0, EVENT_ID1>(cur);
                if (sAbs == 0U) {
                    WaitSlotFlag<PIPE_FIX, PIPE_M, EVENT_ID2, EVENT_ID3>(cSlot);
                }
                mad(reinterpret_cast<__cc__ half*>(cSub0.GetPhyAddr()),
                    reinterpret_cast<__ca__ half*>(a0[cur * kA0S0Elems].GetPhyAddr()),
                    reinterpret_cast<__cb__ half*>(b0[cur * kB0SlotElems].GetPhyAddr()),
                    0, static_cast<uint16_t>(mFrac0), static_cast<uint16_t>(kSubK), static_cast<uint16_t>(kTN),
                    0, false, false, sAbs == 0U);
                SetSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(cur);

                if (s + 1U < kSubsPerChunk) {
                    WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(nxt);
                    WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID6, EVENT_ID7>(nxt);
                    LoadLeft64(a0[nxt * kA0S0Elems], a1[(sAbs + 1U) * mFrac0 * kSubK], mFrac0);
                    LoadRight64Transposed(b0[nxt * kB0SlotElems], b1Cur[(s + 1U) * kB0SlotElems], kTN);
                    SetSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID0, EVENT_ID1>(nxt);
                }

                WaitSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID2, EVENT_ID3>(cur);
                mad(reinterpret_cast<__cc__ half*>(cSub1.GetPhyAddr()),
                    reinterpret_cast<__ca__ half*>(a0[2U * kA0S0Elems + cur * kA0S1Elems].GetPhyAddr()),
                    reinterpret_cast<__cb__ half*>(b0[cur * kB0SlotElems].GetPhyAddr()),
                    0, static_cast<uint16_t>(mFrac1), static_cast<uint16_t>(kSubK), static_cast<uint16_t>(kTN),
                    0, false, false, sAbs == 0U);
                SetSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(cur);
                SetSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID6, EVENT_ID7>(cur);
            }
            SetSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID4, EVENT_ID5>(bSlot);
        }

        FixpipeParamsV220 store0{};
        store0.mSize = static_cast<uint16_t>(valid0);
        store0.nSize = static_cast<uint16_t>(kTN);
        store0.srcStride = static_cast<uint16_t>(mFrac0);
        store0.dstStride = t.n;
        store0.ndNum = 1U;
        FixpipeParamsV220 store1{};
        store1.mSize = static_cast<uint16_t>(valid1);
        store1.nSize = static_cast<uint16_t>(kTN);
        store1.srcStride = static_cast<uint16_t>(mFrac1);
        store1.dstStride = t.n;
        store1.ndNum = 1U;
        SetSlotFlag<PIPE_M, PIPE_FIX, EVENT_ID2, EVENT_ID3>(cSlot);
        WaitSlotFlag<PIPE_M, PIPE_FIX, EVENT_ID2, EVENT_ID3>(cSlot);
        Fixpipe<half, half, kRowMajor>(out[static_cast<uint64_t>(mBase) * t.n + n0], cSub0, store0);
        Fixpipe<half, half, kRowMajor>(out[static_cast<uint64_t>(mBase + kTM0) * t.n + n0], cSub1, store1);
        if (mFrac1 <= 32U) {
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        }
        SetSlotFlag<PIPE_FIX, PIPE_M, EVENT_ID2, EVENT_ID3>(cSlot);
    }

    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
}

// Regime C for ResidentNk K=2048 (193..256 rows per super-tile, e.g. draft_m256, draft_m256_p, ple_m256):
// Processes ALL 256 rows in a SINGLE pass over weight B (2x less DRAM B bandwidth vs kMSuper=192!) AND loads B in
// kChunkK=1024 (2 KiB/row -> 31% higher MTE2 Nd2Nz efficiency vs kChunkK=256!):
//   - L1 (1024 KiB): a1_res0 (128x2048 = 512 KiB) + a1_res1 (64x2048 = 256 KiB)
//                  + a1_str (64x1024 = 128 KiB, sub2) + b1 (2 x 32x1024 = 128 KiB, 8 strips/panel).
//   - L0C (128 KiB): cSub0 (128x256 = 64 KiB) + cSub1 (64x256 = 32 KiB) + cSub2 (64x256 = 32 KiB).
//   - L0A (64 KiB):  2 x (128x64 + 64x64 + 64x64) = 64 KiB; L0B (8 KiB): 2 x (64x32).
//   - On strip==0 of each ch: runs sub0+sub1 FIRST (3,072 Cube cycles) to hide a1_str GM->L1 load, then runs sub2.
//   - On strip==1..7: shares every b0 load across ALL 3 sub-tiles (sub0, sub1, sub2) with true MTE1||Cube DB!
//   - Exact same K accumulation order (0, 64, ..., 1984) -> 0 ULP bit-exact!
#ifdef QWEN4_PLE_INTERLEAVE_GATE
template <typename GateStrip>
#endif
__aicore__ inline void RunResidentNkK2048M256(GlobalTensor<half> left, GlobalTensor<half> right,
                                              GlobalTensor<half> out, const Fp16MatmulNzPrefillTiling& t,
#ifdef QWEN4_PLE_INTERLEAVE_GATE
                                              uint32_t mBase, uint32_t superRows, bool reverseN, GateStrip& issueGate)
#else
                                              uint32_t mBase, uint32_t superRows, bool reverseN)
#endif
{
    constexpr uint32_t kTM0 = 128U;
    constexpr uint32_t kTM1 = 64U;
    constexpr uint32_t kTM2 = 64U;
    constexpr uint32_t kTN = 256U;
    constexpr uint32_t kStripN = 32U;
    constexpr uint32_t kStrips = kTN / kStripN;          // 8
    constexpr uint32_t kChunkK = 1024U;
    constexpr uint32_t kSubK = 64U;
    constexpr uint32_t kSubsPerChunk = kChunkK / kSubK;  // 16
    constexpr uint32_t kA0L1Elems = kTM0 * 2048U;        // 512 KiB
    constexpr uint32_t kA1L1Elems = kTM1 * 2048U;        // 256 KiB
    constexpr uint32_t kA2StrElems = kTM2 * kChunkK;     // 128 KiB
    constexpr uint32_t kBStripElems = kStripN * kChunkK; // 64 KiB
    constexpr uint32_t kA0S0Elems = kTM0 * kSubK;        // 16 KiB
    constexpr uint32_t kA0S1Elems = kTM1 * kSubK;        // 8 KiB
    constexpr uint32_t kA0S2Elems = kTM2 * kSubK;        // 8 KiB
    constexpr uint32_t kB0SlotElems = kSubK * kStripN;   // 4 KiB
    constexpr uint32_t kC0Elems = kTM0 * kTN;            // 64 KiB
    constexpr uint32_t kC1Elems = kTM1 * kTN;            // 32 KiB
    constexpr uint32_t kC2Elems = kTM2 * kTN;            // 32 KiB

    static_assert((kA0L1Elems + kA1L1Elems + kA2StrElems + 2U * kBStripElems) * sizeof(half) <= kL1CapBytes,
                  "K2048M256 L1 overflow");
    static_assert((2U * (kA0S0Elems + kA0S1Elems + kA0S2Elems)) * sizeof(half) <= kL0ACapBytes,
                  "K2048M256 L0A overflow");
    static_assert((2U * kB0SlotElems) * sizeof(half) <= kL0BCapBytes, "K2048M256 L0B overflow");
    static_assert((kC0Elems + kC1Elems + kC2Elems) * sizeof(half) <= kL0CCapBytes, "K2048M256 L0C overflow");

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    auto a1Res0 = l1.Alloc<TPosition::A1, half, kA0L1Elems>();
    auto a1Res1 = l1.Alloc<TPosition::A1, half, kA1L1Elems>();
    auto a1Str = l1.Alloc<TPosition::A1, half, kA2StrElems>();
    auto b1 = l1.Alloc<TPosition::B1, half, 2U * kBStripElems>();
    auto a0S0 = l0a.Alloc<TPosition::A2, half, 2U * kA0S0Elems>();
    auto a0S1 = l0a.Alloc<TPosition::A2, half, 2U * kA0S1Elems>();
    auto a0S2 = l0a.Alloc<TPosition::A2, half, 2U * kA0S2Elems>();
    auto b0 = l0b.Alloc<TPosition::B2, half, 2U * kB0SlotElems>();
    auto cSub0 = l0c.Alloc<TPosition::CO1, half, kC0Elems>();
    auto cSub1 = l0c.Alloc<TPosition::CO1, half, kC1Elems>();
    auto cSub2 = l0c.Alloc<TPosition::CO1, half, kC2Elems>();

    const uint32_t valid2 = superRows - (kTM0 + kTM1);
    const uint32_t mFrac2 = CeilDivU(valid2, 16U) * 16U;
    const uint32_t nPanels = t.n / kTN;
    const uint32_t totalStrips = nPanels * 2U * kStrips;

    auto ntOf = [&](uint32_t step) __aicore__ -> uint32_t {
        return reverseN ? (nPanels - 1U - step) : step;
    };

    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0); // a0S0[0]
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1); // a0S0[1]
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2); // a0S1[0]
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3); // a0S1[1]
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4); // a0S2[0]
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID5); // a0S2[1]
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6); // b0[0]
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7); // b0[1]
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);  // strip 0 of cSub0/1/2
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);  // strips 1..7 of cSub0/1/2
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4); // b1[0]
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5); // b1[1]

    PackNd2NzStride(a1Res0, left[static_cast<uint64_t>(mBase) * 2048U], kTM0, 2048U, 2048U, kTM0);
    PackNd2NzStride(a1Res1, left[static_cast<uint64_t>(mBase + kTM0) * 2048U], kTM1, 2048U, 2048U, kTM1);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);

    // Prime (step=0, ch=0, strip=0) into b1[0], then a1Str(ch=0)
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    PackNd2NzStride(b1[0U], right[static_cast<uint64_t>(ntOf(0U) * kTN) * 2048U], kStripN, kChunkK, 2048U, kStripN);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

    PackNd2NzStride(a1Str, left[static_cast<uint64_t>(mBase + kTM0 + kTM1) * 2048U], valid2, kChunkK, 2048U, mFrac2);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);

    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);

    FixpipeParamsV220 storeStrip0{};
    storeStrip0.mSize = static_cast<uint16_t>(kTM0);
    storeStrip0.nSize = static_cast<uint16_t>(kStripN);
    storeStrip0.srcStride = static_cast<uint16_t>(kTM0);
    storeStrip0.dstStride = t.n;
    storeStrip0.ndNum = 1U;

    FixpipeParamsV220 storeStrip1{};
    storeStrip1.mSize = static_cast<uint16_t>(kTM1);
    storeStrip1.nSize = static_cast<uint16_t>(kStripN);
    storeStrip1.srcStride = static_cast<uint16_t>(kTM1);
    storeStrip1.dstStride = t.n;
    storeStrip1.ndNum = 1U;

    FixpipeParamsV220 storeStrip2{};
    storeStrip2.mSize = static_cast<uint16_t>(valid2);
    storeStrip2.nSize = static_cast<uint16_t>(kStripN);
    storeStrip2.srcStride = static_cast<uint16_t>(mFrac2);
    storeStrip2.dstStride = t.n;
    storeStrip2.ndNum = 1U;

    uint32_t gStrip = 0U;
    for (uint32_t step = 0U; step < nPanels; ++step) {
        const uint32_t n0 = ntOf(step) * kTN;
        for (uint32_t ch = 0U; ch < 2U; ++ch) {
            const uint32_t sBase = ch * kSubsPerChunk;
            for (uint32_t strip = 0U; strip < kStrips; ++strip, ++gStrip) {
                const uint32_t bSlot = gStrip & 1U;
                const uint32_t nextBSlot = bSlot ^ 1U;

                WaitSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(bSlot);
                if (gStrip + 1U < totalStrips) {
                    const uint32_t ng = gStrip + 1U;
                    const uint32_t nStep = ng >> 4U;
                    const uint32_t nCh = (ng >> 3U) & 1U;
                    const uint32_t nStrip = ng & 7U;
                    const uint64_t srcOff = static_cast<uint64_t>(ntOf(nStep) * kTN + nStrip * kStripN) * 2048U
                                          + static_cast<uint64_t>(nCh) * kChunkK;
                    WaitSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID4, EVENT_ID5>(nextBSlot);
                    PackNd2NzStride(b1[nextBSlot * kBStripElems], right[srcOff], kStripN, kChunkK, 2048U, kStripN);
                    SetSlotFlag<PIPE_MTE2, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(nextBSlot);
                }

                auto b1Cur = b1[bSlot * kBStripElems];
                auto c0Strip = cSub0[strip * kStripN * kTM0];
                auto c1Strip = cSub1[strip * kStripN * kTM1];
                // Keep fixed 4 KiB (kStripN * kTM2) strip stride so mFrac2 <= 32 tails never share an L0C bank.
                auto c2Strip = cSub2[strip * kStripN * kTM2];

                if (strip == 0U) {
                    // Run sub0 + sub1 FIRST so their 3,072 Cube cycles overlap a1Str(ch) GM->L1 transfer!
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
                    LoadLeft64(a0S0[0U], a1Res0[sBase * kTM0 * kSubK], kTM0);
                    LoadRight64Transposed(b0[0U], b1Cur[0U], kStripN);
                    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

                    for (uint32_t s = 0U; s < kSubsPerChunk; ++s) {
                        const uint32_t cur = s & 1U;
                        const uint32_t nxt = cur ^ 1U;
                        const uint32_t sAbs = sBase + s;

                        WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(cur);
                        LoadLeft64(a0S1[cur * kA0S1Elems], a1Res1[sAbs * kTM1 * kSubK], kTM1);
                        SetSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID2, EVENT_ID3>(cur);

                        WaitSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID0, EVENT_ID1>(cur);
                        if (sAbs == 0U) {
                            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2); // strip 0 of previous step finished 7 strips ago!
                        }
                        mad(reinterpret_cast<__cc__ half*>(c0Strip.GetPhyAddr()),
                            reinterpret_cast<__ca__ half*>(a0S0[cur * kA0S0Elems].GetPhyAddr()),
                            reinterpret_cast<__cb__ half*>(b0[cur * kB0SlotElems].GetPhyAddr()),
                            0, static_cast<uint16_t>(kTM0), static_cast<uint16_t>(kSubK),
                            static_cast<uint16_t>(kStripN), 0, false, false, sAbs == 0U);
                        SetSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(cur);

                        if (s + 1U < kSubsPerChunk) {
                            WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(nxt);
                            WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID6, EVENT_ID7>(nxt);
                            LoadLeft64(a0S0[nxt * kA0S0Elems], a1Res0[(sAbs + 1U) * kTM0 * kSubK], kTM0);
                            LoadRight64Transposed(b0[nxt * kB0SlotElems], b1Cur[(s + 1U) * kB0SlotElems], kStripN);
                            SetSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID0, EVENT_ID1>(nxt);
                        }

                        WaitSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID2, EVENT_ID3>(cur);
                        mad(reinterpret_cast<__cc__ half*>(c1Strip.GetPhyAddr()),
                            reinterpret_cast<__ca__ half*>(a0S1[cur * kA0S1Elems].GetPhyAddr()),
                            reinterpret_cast<__cb__ half*>(b0[cur * kB0SlotElems].GetPhyAddr()),
                            0, static_cast<uint16_t>(kTM1), static_cast<uint16_t>(kSubK),
                            static_cast<uint16_t>(kStripN), 0, false, false, sAbs == 0U);
                        SetSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(cur);
                        SetSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID6, EVENT_ID7>(cur);
                    }

                    // Now wait for a1Str(ch) and execute sub2 for strip == 0
                    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
                    LoadLeft64(a0S2[0U], a1Str[0U], mFrac2);
                    LoadRight64Transposed(b0[0U], b1Cur[0U], kStripN);
                    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);

                    for (uint32_t s = 0U; s < kSubsPerChunk; ++s) {
                        const uint32_t cur = s & 1U;
                        const uint32_t nxt = cur ^ 1U;
                        const uint32_t sAbs = sBase + s;
                        if (s + 1U < kSubsPerChunk) {
                            WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(nxt);
                            WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID6, EVENT_ID7>(nxt);
                            LoadLeft64(a0S2[nxt * kA0S2Elems], a1Str[(s + 1U) * mFrac2 * kSubK], mFrac2);
                            LoadRight64Transposed(b0[nxt * kB0SlotElems], b1Cur[(s + 1U) * kB0SlotElems], kStripN);
                            SetSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID4, EVENT_ID5>(nxt);
                        }
                        WaitSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID4, EVENT_ID5>(cur);
                        mad(reinterpret_cast<__cc__ half*>(c2Strip.GetPhyAddr()),
                            reinterpret_cast<__ca__ half*>(a0S2[cur * kA0S2Elems].GetPhyAddr()),
                            reinterpret_cast<__cb__ half*>(b0[cur * kB0SlotElems].GetPhyAddr()),
                            0, static_cast<uint16_t>(mFrac2), static_cast<uint16_t>(kSubK),
                            static_cast<uint16_t>(kStripN), 0, false, false, sAbs == 0U);
                        SetSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(cur);
                        SetSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID6, EVENT_ID7>(cur);
                    }
                    if (ch == 1U) {
                        const uint32_t col0 = n0;
                        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                        Fixpipe<half, half, kRowMajor>(out[static_cast<uint64_t>(mBase) * t.n + col0], c0Strip, storeStrip0);
                        Fixpipe<half, half, kRowMajor>(out[static_cast<uint64_t>(mBase + kTM0) * t.n + col0], c1Strip, storeStrip1);
                        Fixpipe<half, half, kRowMajor>(out[static_cast<uint64_t>(mBase + kTM0 + kTM1) * t.n + col0], c2Strip, storeStrip2);
                        if (mFrac2 <= 32U) {
                            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                        }
                        set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
                    }
                } else {
                    // strip == 1..7: a1Str is already resident -> share every b0 load across ALL 3 sub-tiles!
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
                    LoadLeft64(a0S0[0U], a1Res0[sBase * kTM0 * kSubK], kTM0);
                    LoadRight64Transposed(b0[0U], b1Cur[0U], kStripN);
                    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

                    for (uint32_t s = 0U; s < kSubsPerChunk; ++s) {
                        const uint32_t cur = s & 1U;
                        const uint32_t nxt = cur ^ 1U;
                        const uint32_t sAbs = sBase + s;

                        // Enqueue a0S1[cur] before mad(sub0)
                        WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(cur);
                        LoadLeft64(a0S1[cur * kA0S1Elems], a1Res1[sAbs * kTM1 * kSubK], kTM1);
                        SetSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID2, EVENT_ID3>(cur);

                        // Cube sub0(s)
                        WaitSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID0, EVENT_ID1>(cur);
                        if ((ch == 0U) && (strip == 1U) && (s == 0U)) {
                            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3); // strips 1..7 of previous step finished during strip=0!
                        }
                        mad(reinterpret_cast<__cc__ half*>(c0Strip.GetPhyAddr()),
                            reinterpret_cast<__ca__ half*>(a0S0[cur * kA0S0Elems].GetPhyAddr()),
                            reinterpret_cast<__cb__ half*>(b0[cur * kB0SlotElems].GetPhyAddr()),
                            0, static_cast<uint16_t>(kTM0), static_cast<uint16_t>(kSubK),
                            static_cast<uint16_t>(kStripN), 0, false, false, sAbs == 0U);
                        SetSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(cur);

                        // Enqueue a0S2[cur] before mad(sub1)
                        WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(cur);
                        LoadLeft64(a0S2[cur * kA0S2Elems], a1Str[s * mFrac2 * kSubK], mFrac2);
                        SetSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID4, EVENT_ID5>(cur);

                        // Cube sub1(s)
                        WaitSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID2, EVENT_ID3>(cur);
                        mad(reinterpret_cast<__cc__ half*>(c1Strip.GetPhyAddr()),
                            reinterpret_cast<__ca__ half*>(a0S1[cur * kA0S1Elems].GetPhyAddr()),
                            reinterpret_cast<__cb__ half*>(b0[cur * kB0SlotElems].GetPhyAddr()),
                            0, static_cast<uint16_t>(kTM1), static_cast<uint16_t>(kSubK),
                            static_cast<uint16_t>(kStripN), 0, false, false, sAbs == 0U);
                        SetSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(cur);

                        // Preload s+1 (a0S0[nxt] + b0[nxt]) before mad(sub2)!
                        if (s + 1U < kSubsPerChunk) {
                            WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(nxt);
                            WaitSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID6, EVENT_ID7>(nxt);
                            LoadLeft64(a0S0[nxt * kA0S0Elems], a1Res0[(sAbs + 1U) * kTM0 * kSubK], kTM0);
                            LoadRight64Transposed(b0[nxt * kB0SlotElems], b1Cur[(s + 1U) * kB0SlotElems], kStripN);
                            SetSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID0, EVENT_ID1>(nxt);
                        }

                        // Cube sub2(s)
                        WaitSlotFlag<PIPE_MTE1, PIPE_M, EVENT_ID4, EVENT_ID5>(cur);
                        mad(reinterpret_cast<__cc__ half*>(c2Strip.GetPhyAddr()),
                            reinterpret_cast<__ca__ half*>(a0S2[cur * kA0S2Elems].GetPhyAddr()),
                            reinterpret_cast<__cb__ half*>(b0[cur * kB0SlotElems].GetPhyAddr()),
                            0, static_cast<uint16_t>(mFrac2), static_cast<uint16_t>(kSubK),
                            static_cast<uint16_t>(kStripN), 0, false, false, sAbs == 0U);
                        SetSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(cur);
                        SetSlotFlag<PIPE_M, PIPE_MTE1, EVENT_ID6, EVENT_ID7>(cur);
                    }

// Stream out this 32-col strip IMMEDIATELY on ch==1 using distinct literal M_FIX(EVENT_ID1..7)
                    // (guaranteed double-set-free because next step waits FIX_M(EVENT_ID3) at ch==0, strip==1!).
                    if (ch == 1U) {
                        const uint32_t col0 = n0 + strip * kStripN;
                        switch (strip) {
                            case 1U: set_flag(PIPE_M, PIPE_FIX, EVENT_ID1); wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1); break;
                            case 2U: set_flag(PIPE_M, PIPE_FIX, EVENT_ID2); wait_flag(PIPE_M, PIPE_FIX, EVENT_ID2); break;
                            case 3U: set_flag(PIPE_M, PIPE_FIX, EVENT_ID3); wait_flag(PIPE_M, PIPE_FIX, EVENT_ID3); break;
                            case 4U: set_flag(PIPE_M, PIPE_FIX, EVENT_ID4); wait_flag(PIPE_M, PIPE_FIX, EVENT_ID4); break;
                            case 5U: set_flag(PIPE_M, PIPE_FIX, EVENT_ID5); wait_flag(PIPE_M, PIPE_FIX, EVENT_ID5); break;
                            case 6U: set_flag(PIPE_M, PIPE_FIX, EVENT_ID6); wait_flag(PIPE_M, PIPE_FIX, EVENT_ID6); break;
                            default: set_flag(PIPE_M, PIPE_FIX, EVENT_ID7); wait_flag(PIPE_M, PIPE_FIX, EVENT_ID7); break;
                        }
                        Fixpipe<half, half, kRowMajor>(out[static_cast<uint64_t>(mBase) * t.n + col0], c0Strip, storeStrip0);
                        Fixpipe<half, half, kRowMajor>(out[static_cast<uint64_t>(mBase + kTM0) * t.n + col0], c1Strip, storeStrip1);
                        Fixpipe<half, half, kRowMajor>(out[static_cast<uint64_t>(mBase + kTM0 + kTM1) * t.n + col0], c2Strip, storeStrip2);
                        if (mFrac2 <= 32U) {
                            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                        }
                        if (strip + 1U == kStrips) {
                            set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
                        }
                    }

                    // On last strip of this ch, immediately start prefetching a1Str for the next ch!
                    if ((strip + 1U == kStrips) && (gStrip + 1U < totalStrips)) {
                        const uint32_t nextCh = ch ^ 1U;
                        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
                        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
                        PackNd2NzStride(a1Str,
                                        left[static_cast<uint64_t>(mBase + kTM0 + kTM1) * 2048U
                                             + static_cast<uint64_t>(nextCh) * kChunkK],
                                        valid2, kChunkK, 2048U, mFrac2);
                        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
                    }
                }

                SetSlotFlag<PIPE_MTE1, PIPE_MTE2, EVENT_ID4, EVENT_ID5>(bSlot);
#ifdef QWEN4_PLE_INTERLEAVE_GATE
                // 128 strips for N=2048. Interleave four dot pairs from
                // the preceding 256-row value tile with each Cube strip.
                issueGate(gStrip);
#endif

            }
        }
    }

    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
}

} // namespace
