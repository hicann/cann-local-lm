// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "decode_conv.h"
#include "w8a8_decode_burst.h"

namespace decode_conv {
using namespace AscendC;

constexpr uint32_t kHiddenK = 2048U;
constexpr uint32_t kChunkN = w8a8::kMaxChunkN;              // 2048
constexpr uint32_t kChunks = CHANNELS / kChunkN;            // 4
constexpr uint32_t kBurstTileN = w8a8::kBurstTileN;         // 256
constexpr uint32_t kTilesPerChunk = kChunkN / kBurstTileN;  // 8
constexpr uint32_t kPanelsPerChunk = kChunkN / CONV_TILE_N; // 4
constexpr uint32_t kSlotK = 64U;
constexpr uint32_t kUnitsPerChunk = kHiddenK / kSlotK;     // 32
constexpr uint32_t kTotalUnits = kChunks * kUnitsPerChunk; // 128
constexpr uint32_t kRingSlots = 6U;
constexpr uint32_t kSlotBytes = kSlotK * kChunkN;            // 128 KiB
constexpr uint32_t kASlotBytes = w8a8::kFracM * kSlotK;      // 1 KiB
constexpr uint32_t kAL0Bytes = w8a8::kFracM * kHiddenK;      // 32 KiB (entire x resident in L0A!)
constexpr uint32_t kBBankBytes = kSlotK * kBurstTileN;       // 16 KiB
constexpr uint32_t kCTileElems = w8a8::kFracM * kBurstTileN; // 4096 int32 (16 KiB)
constexpr uint32_t kCElements = w8a8::kFracM * kChunkN;      // 32768 int32 (128 KiB)
constexpr uint32_t kOutChunkElems = SLOTS * kChunkN;         // 8192 half (16 KiB)
constexpr uint32_t kWindowSize = 2U * PANEL + SLOTS * CONV_TILE_N;
constexpr uint32_t kOutputSize = SLOTS * (PANEL + CONV_TILE_N);

// Static L1 layout (1008 KiB <= 1024 KiB, all 16 KiB-aligned):
// Caches ALL weight scales (64 KiB), ALL conv filters (64 KiB), and ALL conv state (64 KiB) in L1
// once in contiguous 64 KiB bursts -> ZERO metadata MTE2 stalls across the entire 16 MiB weight stream!
constexpr uint32_t kOffL1A = 0U;                                             //   0 ..  32 KiB
constexpr uint32_t kOffL1Out = kOffL1A + kAL0Bytes;                          //  32 ..  48 KiB
constexpr uint32_t kOffL1Scale = kOffL1Out + kOutChunkElems * sizeof(half);  //  48 .. 112 KiB
constexpr uint32_t kOffL1Filter = kOffL1Scale + CHANNELS * sizeof(uint64_t); // 112 .. 176 KiB
constexpr uint32_t kOffL1State = kOffL1Filter + STATE_ELEMS * sizeof(half);  // 176 .. 240 KiB
constexpr uint32_t kOffL1B = kOffL1State + STATE_ELEMS * sizeof(half);       // 240 .. 1008 KiB
constexpr uint32_t kL1TotalBytes = kOffL1B + kRingSlots * kSlotBytes;        // 1008 KiB
static_assert(kL1TotalBytes <= 1024U * 1024U, "QKV Conv Decode L1 overflow");
static_assert(kAL0Bytes <= 64U * 1024U, "L0A overflow");
static_assert(2U * kBBankBytes <= 64U * 1024U, "L0B overflow");
static_assert(kCElements * sizeof(int32_t) <= 128U * 1024U, "L0C overflow");

// Static UB layout (124.25 KiB <= 128 KiB, all 256B-aligned):
constexpr uint32_t kOffUbScaleFloat = 0U;                                       //   0 ..  64 B
constexpr uint32_t kOffUbTokenScale = 64U;                                      //  64 ..  96 B
constexpr uint32_t kOffUbSlotVal = 128U;                                        // 128 .. 160 B
constexpr uint32_t kOffUbBias = 256U;                                           // 0.25 .. 16.25 KiB
constexpr uint32_t kOffUbOut = kOffUbBias + CHANNELS * sizeof(half);            // 16.25 .. 32.25 KiB
constexpr uint32_t kOffUbIndices = kOffUbOut + kOutChunkElems * sizeof(half);   // 32.25 .. 48.25 KiB
constexpr uint32_t kOffUbRaw = kOffUbIndices + 2U * PANEL * sizeof(uint32_t);   // 48.25 .. 64.25 KiB
constexpr uint32_t kOffUbWindow = kOffUbRaw + 4U * PANEL * sizeof(half);        // 64.25 .. 76.25 KiB
constexpr uint32_t kOffUbOutput = kOffUbWindow + kWindowSize * sizeof(half);    // 76.25 .. 116.25 KiB
constexpr uint32_t kOffUbPre3 = kOffUbOutput + 2U * kOutputSize * sizeof(half); // 116.25 .. 124.25 KiB
constexpr uint32_t kUbTotalBytes = kOffUbPre3 + 2U * PANEL * sizeof(half);      // 124.25 KiB
static_assert(kUbTotalBytes <= 128U * 1024U, "QKV Conv Decode UB overflow");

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
__aicore__ inline void SetRing6(uint32_t r)
{
    if (r == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else if (r == 1U) {
        set_flag(Src, Dst, EVENT_ID1);
    } else if (r == 2U) {
        set_flag(Src, Dst, EVENT_ID2);
    } else if (r == 3U) {
        set_flag(Src, Dst, EVENT_ID3);
    } else if (r == 4U) {
        set_flag(Src, Dst, EVENT_ID4);
    } else {
        set_flag(Src, Dst, EVENT_ID5);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitRing6(uint32_t r)
{
    if (r == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else if (r == 1U) {
        wait_flag(Src, Dst, EVENT_ID1);
    } else if (r == 2U) {
        wait_flag(Src, Dst, EVENT_ID2);
    } else if (r == 3U) {
        wait_flag(Src, Dst, EVENT_ID3);
    } else if (r == 4U) {
        wait_flag(Src, Dst, EVENT_ID4);
    } else {
        wait_flag(Src, Dst, EVENT_ID5);
    }
}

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

__aicore__ inline void IssueWeightUnit(LocalTensor<int8_t> bL1, const GlobalTensor<int8_t>& weightGm, uint32_t u,
                                       uint32_t ring)
{
    const uint64_t byteOff = static_cast<uint64_t>(u) * kSlotBytes;
    const DataCopyParams linear128k{4U, 1024U, 0U, 0U};
    DataCopy(bL1[ring * kSlotBytes], weightGm[byteOff], linear128k);
    SetRing6<PIPE_MTE2, PIPE_MTE1>(ring);
}
} // namespace decode_conv

// NOLINTNEXTLINE(cpp/function-metrics) AscendC kernel ABI requires flat GM_ADDR arguments
extern "C" __global__ __aicore__ void w8a8_qkv_conv1d_decode_local_lm(GM_ADDR x1, GM_ADDR packed_x2, GM_ADDR bias,
                                                                      GM_ADDR x1_scale, GM_ADDR x2_scale, GM_ADDR state,
                                                                      GM_ADDR filter, GM_ADDR committed_slot, GM_ADDR y,
                                                                      GM_ADDR next_state, GM_ADDR workspace,
                                                                      GM_ADDR tiling)
{
    using namespace AscendC;
    using namespace decode_conv;

    REGISTER_TILING_DEFAULT(W8a8DenseTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    InitSocState();
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);
    if (GetBlockNum() == 0U || GetBlockIdx() != 0U || plan.m < 1U || plan.m > SLOTS || plan.k != kHiddenK ||
        plan.n != CHANNELS || (x1 == nullptr) || (packed_x2 == nullptr) || (bias == nullptr) || (x1_scale == nullptr) ||
        (x2_scale == nullptr) || (state == nullptr) || (filter == nullptr) || (committed_slot == nullptr) ||
        (y == nullptr) || (next_state == nullptr)) {
        return;
    }

    const uint16_t rows = static_cast<uint16_t>(plan.m);

    GlobalTensor<int8_t> xGm;
    GlobalTensor<int8_t> weightGm;
    GlobalTensor<half> biasGm;
    GlobalTensor<float> xScaleGm;
    GlobalTensor<uint64_t> wScaleGm;
    GlobalTensor<half> filterGm;
    GlobalTensor<int32_t> slotGm;
    GlobalTensor<half> yGm;
    GlobalTensor<half> nextGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1), static_cast<uint64_t>(rows) * kHiddenK);
    weightGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(packed_x2), static_cast<uint64_t>(CHANNELS) * kHiddenK);
    biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bias), CHANNELS);
    xScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x1_scale), rows);
    wScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(x2_scale), CHANNELS);
    filterGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(filter), STATE_ELEMS);
    slotGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(committed_slot), 1U);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y), static_cast<uint64_t>(rows) * CHANNELS);
    nextGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(next_state), static_cast<uint64_t>(SLOTS) * STATE_ELEMS);

    // Static local views (0 TPipe / 0 LocalMemAllocator overhead).
    LocalTensor<int8_t> aL1(TPosition::A1, kOffL1A, kAL0Bytes);
    LocalTensor<half> outL1(TPosition::C1, kOffL1Out, kOutChunkElems);
    LocalTensor<uint64_t> scaleL1(TPosition::A1, kOffL1Scale, CHANNELS);
    LocalTensor<half> filterL1(TPosition::A1, kOffL1Filter, STATE_ELEMS);
    LocalTensor<half> stateL1(TPosition::A1, kOffL1State, STATE_ELEMS);
    LocalTensor<int8_t> bL1(TPosition::B1, kOffL1B, kRingSlots * kSlotBytes);

    LocalTensor<int8_t> aL0(TPosition::A2, 0U, kAL0Bytes);
    LocalTensor<int8_t> bL0(TPosition::B2, 0U, 2U * kBBankBytes);
    LocalTensor<int32_t> cL0(TPosition::CO1, 0U, kCElements);

    LocalTensor<float> scaleFloat(TPosition::VECCALC, kOffUbScaleFloat, w8a8::kFracM);
    LocalTensor<half> tokenScale(TPosition::VECCALC, kOffUbTokenScale, w8a8::kFracM);
    LocalTensor<int32_t> slotVal(TPosition::VECCALC, kOffUbSlotVal, 8U);
    LocalTensor<half> biasUb(TPosition::VECCALC, kOffUbBias, CHANNELS);
    LocalTensor<half> outUb(TPosition::VECCALC, kOffUbOut, kOutChunkElems);
    LocalTensor<uint32_t> indices(TPosition::VECCALC, kOffUbIndices, 2U * PANEL);
    LocalTensor<half> rawBuf(TPosition::VECCALC, kOffUbRaw, 4U * PANEL);
    LocalTensor<half> window(TPosition::VECCALC, kOffUbWindow, kWindowSize);
    LocalTensor<half> outputBuf(TPosition::VECCALC, kOffUbOutput, 2U * kOutputSize);
    LocalTensor<half> pre3Buf(TPosition::VECCALC, kOffUbPre3, 2U * PANEL);

    auto weightsWin = window[PANEL + SLOTS * CONV_TILE_N];

    // =========================================================================
    // Prologue: saturate MTE2 immediately with tiny inputs + scale + bias + 6-slot
    // weight ring (768 KiB), hiding BuildConvIndices, Cast(tokenScale), L0A load,
    // committed_slot read, and contiguous 64 KiB filter/state loads.
    // =========================================================================
    const DataCopyExtParams slotCopy{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPad(slotVal, slotGm, slotCopy, DataCopyPadExtParams<int32_t>());
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);

    const DataCopyExtParams xScaleCopy{1U, static_cast<uint32_t>(rows * sizeof(float)), 0U, 0U, 0U};
    DataCopyPad(scaleFloat, xScaleGm, xScaleCopy, DataCopyPadExtParams<float>());
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);

    Nd2NzParams packX{};
    packX.ndNum = 1U;
    packX.nValue = rows;
    packX.dValue = kHiddenK;
    packX.srcDValue = kHiddenK;
    packX.dstNzC0Stride = w8a8::kFracM;
    packX.dstNzNStride = 1U;
    DataCopy(aL1, xGm[0], packX);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);

    DataCopy(biasUb, biasGm[0], CHANNELS);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);

    const DataCopyParams linear64k{2U, 1024U, 0U, 0U};
    DataCopy(scaleL1, wScaleGm[0], linear64k);
    set_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID6);

    for (uint32_t u = 0U; u < kRingSlots; ++u) {
        IssueWeightUnit(bL1, weightGm, u, u);
    }

    // Overlapped behind the 768 KiB weight prime:
    BuildConvIndices(indices, indices[PANEL]);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    Cast(tokenScale, scaleFloat, RoundMode::CAST_RINT, rows);
    PipeBarrier<PIPE_V>();

    LoadData2DParams loadAAll{};
    loadAAll.repeatTimes = kHiddenK / w8a8::kFracK; // 64 fractals = 32 KiB (entire x!)
    loadAAll.srcStride = 1U;
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
    LoadData(aL0[0], aL1[0], loadAAll);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
    const int32_t selected = slotVal.GetValue(0);
    if (selected < 0 || selected >= static_cast<int32_t>(SLOTS)) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        wait_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID6);
        for (uint32_t u = 0U; u < kRingSlots; ++u) {
            WaitRing6<PIPE_MTE2, PIPE_MTE1>(u);
        }
        return;
    }

    GlobalTensor<half> stateGm;
    const uint64_t stateOffset = static_cast<uint64_t>(selected) * STATE_ELEMS;
    stateGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(state) + stateOffset, STATE_ELEMS);
    DataCopy(filterL1, filterGm[0], linear64k);
    DataCopy(stateL1, stateGm[0], linear64k);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);

    // =========================================================================
    // Main loop: units u = 0 .. 126 (chunks 0..2 full + chunk 3 slots 0..30).
    // - L0A holds entire x permanently (0 LoadData(a) inside loop!).
    // - 6-slot x 128 KiB L1 weight ring streams continuously with 0 metadata MTE2 stalls.
    // - Chunks 0..2 drain smoothly at 1 panel/slot (slot = 0..3) via MTE1 (L1->UB).
    // - Chunk 3 pre-gathers all 4 panels' state+filter during slots 16..19 while V is idle!
    // =========================================================================
    LoadData2DParams loadB{};
    loadB.repeatTimes = kBurstTileN * w8a8::kFracK / w8a8::kFracBytes; // 16
    loadB.srcStride = 1U;

    MmadParams mad{};
    mad.m = w8a8::kFracM;
    mad.n = kBurstTileN;
    mad.k = kSlotK;

    FixpipeParamsV220 fixChunk{};
    fixChunk.mSize = rows;
    fixChunk.nSize = kBurstTileN;
    fixChunk.srcStride = w8a8::kFracM;
    fixChunk.dstStride = kChunkN;
    fixChunk.ndNum = 1U;
    fixChunk.quantPre = QuantMode_t::VDEQF16;

    const DataCopyParams storeY{rows, CONV_TILE_N / 16U, 0U, (CHANNELS - CONV_TILE_N) / 16U};
    const DataCopyParams storeState{rows, PANEL / 16U, 0U, (STATE_ELEMS - PANEL) / 16U};

    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);

    bool outMte3Busy[2] = {false, false};
    bool rawBusy[2] = {false, false};
    auto* tokenPtr = reinterpret_cast<__ubuf__ half*>(tokenScale.GetPhyAddr());
    auto* winPanelPtr = reinterpret_cast<__ubuf__ half*>(window[PANEL].GetPhyAddr());

#pragma clang loop unroll(disable)
    for (uint32_t u = 0U; u < kTotalUnits - 1U; ++u) {
        const uint32_t chunk = u >> 5U;
        const uint32_t slot = u & 31U;
        const uint32_t ring = u % kRingSlots;
        auto weightsB = bL1[ring * kSlotBytes];
        auto aCur = aL0[slot * kASlotBytes];

        WaitRing6<PIPE_MTE2, PIPE_MTE1>(ring);
        for (uint32_t tile = 0U; tile < kTilesPerChunk; ++tile) {
            const uint32_t bank = tile & 1U;
            auto bCur = bL0[bank * kBBankBytes];
            WaitEv23<PIPE_M, PIPE_MTE1>(bank);
            const uint32_t offset = tile * kBurstTileN * w8a8::kFracK;
            LoadData(bCur, weightsB[offset], loadB);
            LoadData(bCur[kBurstTileN * w8a8::kFracK], weightsB[offset + w8a8::kFracK * kChunkN], loadB);
            if (tile == (kTilesPerChunk - 1U) && (u + kRingSlots) < kTotalUnits) {
                SetRing6<PIPE_MTE1, PIPE_MTE2>(ring);
                WaitRing6<PIPE_MTE1, PIPE_MTE2>(ring);
                IssueWeightUnit(bL1, weightGm, u + kRingSlots, ring);
            }
            SetEv23<PIPE_MTE1, PIPE_M>(bank);
            WaitEv23<PIPE_MTE1, PIPE_M>(bank);
            mad.cmatrixInitVal = (slot == 0U);
            Mmad(cL0[tile * kCTileElems], aCur, bCur, mad);
            SetEv23<PIPE_M, PIPE_MTE1>(bank);
        }

        // Smooth 1-panel-per-slot drain of previous chunk (chunks 0, 1, 2) during slots 0..3.
        if (chunk > 0U && slot < kPanelsPerChunk) {
            const uint32_t pendChunk = chunk - 1U;
            const uint32_t panel = slot;
            const uint32_t pSlot = panel & 1U;
            const uint32_t col = pendChunk * kChunkN + panel * CONV_TILE_N;

            if (slot == 0U) {
                if (chunk == 1U) {
                    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
                } else {
                    wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID6);
                }
                wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID6);
                DataCopy(outUb, outL1, static_cast<uint32_t>(rows) * kChunkN);
                set_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID6);
            }

            if (rawBusy[pSlot]) {
                WaitEv45<PIPE_V, PIPE_MTE1>(pSlot);
                rawBusy[pSlot] = false;
            }
            auto raw = rawBuf[pSlot * 2U * PANEL];
            DataCopy(raw, stateL1[col * TAPS], PANEL);
            DataCopy(raw[PANEL], filterL1[col * TAPS], PANEL);
            SetEv45<PIPE_MTE1, PIPE_V>(pSlot);
            WaitEv45<PIPE_MTE1, PIPE_V>(pSlot);

            auto checkpoints = outputBuf[pSlot * kOutputSize];
            auto result = checkpoints[SLOTS * PANEL];
            if (outMte3Busy[pSlot]) {
                WaitEv01<PIPE_MTE3, PIPE_V>(pSlot);
                outMte3Busy[pSlot] = false;
            }
            PipeBarrier<PIPE_V>();
            Gather(window, raw, indices, 0, PANEL);
            Gather(weightsWin, raw[PANEL], indices, 0, PANEL);
            SetEv45<PIPE_V, PIPE_MTE1>(pSlot);
            rawBusy[pSlot] = true;

            auto* srcPtr = reinterpret_cast<__ubuf__ half*>(outUb[panel * CONV_TILE_N].GetPhyAddr());
            auto* biasPtr = reinterpret_cast<__ubuf__ half*>(biasUb[col].GetPhyAddr());
            VF_CALL<ProjectPanel512VF>(srcPtr, biasPtr, tokenPtr, winPanelPtr, static_cast<uint16_t>(kChunkN), rows);
            if (panel == (kPanelsPerChunk - 1U)) {
                set_flag(PIPE_V, PIPE_MTE1, EVENT_ID6);
            }
            PipeBarrier<PIPE_V>();
            qwen4_narrow_conv_math::Convolve(window[CONV_TILE_N], weightsWin, result, rows);
            PipeBarrier<PIPE_V>();
            ActivateMicro(result, static_cast<uint32_t>(rows) * CONV_TILE_N);
            PipeBarrier<PIPE_V>();
            for (uint32_t r = 0U; r < rows; ++r) {
                Gather(checkpoints[r * PANEL], window[(r + 1U) * CONV_TILE_N], indices[PANEL], 0, PANEL);
            }
            SetEv01<PIPE_V, PIPE_MTE3>(pSlot);
            WaitEv01<PIPE_V, PIPE_MTE3>(pSlot);
            DataCopy(yGm[col], result, storeY);
            DataCopy(nextGm[static_cast<uint64_t>(col) * TAPS], checkpoints, storeState);
            SetEv01<PIPE_MTE3, PIPE_V>(pSlot);
            outMte3Busy[pSlot] = true;
        }

        // Pre-gather all 4 panels of chunk 3's state+filter behind chunk 3 MTE2 while PIPE_V & outUb are idle!
        if (chunk == (kChunks - 1U) && slot >= 16U && slot < (16U + kPanelsPerChunk)) {
            const uint32_t panel = slot - 16U;
            const uint32_t col = (kChunks - 1U) * kChunkN + panel * CONV_TILE_N;
            if (panel == 0U) {
                wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID6);
                if (rawBusy[0]) {
                    wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID4);
                    rawBusy[0] = false;
                }
                if (rawBusy[1]) {
                    wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID5);
                    rawBusy[1] = false;
                }
            } else {
                wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID4);
            }
            DataCopy(outUb[0], stateL1[col * TAPS], PANEL);
            DataCopy(outUb[PANEL], filterL1[col * TAPS], PANEL);
            set_flag(PIPE_MTE1, PIPE_V, EVENT_ID4);
            wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID4);
            PipeBarrier<PIPE_V>();
            if (panel == 0U) {
                Gather(window, outUb[0], indices, 0, PANEL);
                Gather(weightsWin, outUb[PANEL], indices, 0, PANEL);
            } else if (panel == 1U) {
                Gather(rawBuf[0], outUb[0], indices, 0, PANEL);
                Gather(rawBuf[PANEL], outUb[PANEL], indices, 0, PANEL);
            } else if (panel == 2U) {
                Gather(rawBuf[2U * PANEL], outUb[0], indices, 0, PANEL);
                Gather(rawBuf[3U * PANEL], outUb[PANEL], indices, 0, PANEL);
            } else {
                Gather(pre3Buf[0], outUb[0], indices, 0, PANEL);
                Gather(pre3Buf[PANEL], outUb[PANEL], indices, 0, PANEL);
            }
            if (panel < (kPanelsPerChunk - 1U)) {
                set_flag(PIPE_V, PIPE_MTE1, EVENT_ID4);
            } else {
                set_flag(PIPE_V, PIPE_MTE1, EVENT_ID6);
            }
        }

        // Fixpipe finished chunk (0, 1, 2) to outL1 (single-buffered, drained at next chunk slot 0).
        if (slot == (kUnitsPerChunk - 1U)) {
            if (chunk == 0U) {
                wait_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID6);
            } else {
                wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID6);
            }
            set_flag(PIPE_M, PIPE_FIX, EVENT_ID6);
            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID6);
            for (uint32_t col = 0U; col < kChunkN; col += kBurstTileN) {
                Fixpipe(outL1[col], cL0[col * w8a8::kFracM], scaleL1[chunk * kChunkN + col], fixChunk);
            }
            // Prevent Kirin X90 AIC_ERROR 0x40000 L0C bank conflict on small mFrac (16 <= 32).
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
            set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID6);
        }
    }

    // =========================================================================
    // Final unit u = 127 (chunk 3, slot 31): sub-chunk pipelined per 512-col panel!
    // State+filter for all 4 panels are ALREADY pre-gathered -> 0 metaL1 copy, 0 unpack Gather!
    // =========================================================================
    {
        const uint32_t lastU = kTotalUnits - 1U;
        const uint32_t lastSlot = kUnitsPerChunk - 1U;
        const uint32_t lastRing = lastU % kRingSlots;
        auto weightsB = bL1[lastRing * kSlotBytes];
        auto aCur = aL0[lastSlot * kASlotBytes];

        FixpipeParamsV220 fixPanel{};
        fixPanel.mSize = rows;
        fixPanel.nSize = kBurstTileN;
        fixPanel.srcStride = w8a8::kFracM;
        fixPanel.dstStride = CONV_TILE_N;
        fixPanel.ndNum = 1U;
        fixPanel.quantPre = QuantMode_t::VDEQF16;

        WaitRing6<PIPE_MTE2, PIPE_MTE1>(lastRing);
        wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID6);
        wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID6);

        for (uint32_t panel = 0U; panel < kPanelsPerChunk; ++panel) {
            const uint32_t col = (kChunks - 1U) * kChunkN + panel * CONV_TILE_N;
            const uint32_t pSlot = panel & 1U;

            for (uint32_t t = 0U; t < 2U; ++t) {
                const uint32_t tile = panel * 2U + t;
                const uint32_t bank = tile & 1U;
                auto bCur = bL0[bank * kBBankBytes];
                WaitEv23<PIPE_M, PIPE_MTE1>(bank);
                const uint32_t offset = tile * kBurstTileN * w8a8::kFracK;
                LoadData(bCur, weightsB[offset], loadB);
                LoadData(bCur[kBurstTileN * w8a8::kFracK], weightsB[offset + w8a8::kFracK * kChunkN], loadB);
                SetEv23<PIPE_MTE1, PIPE_M>(bank);
                WaitEv23<PIPE_MTE1, PIPE_M>(bank);
                mad.cmatrixInitVal = false;
                Mmad(cL0[tile * kCTileElems], aCur, bCur, mad);
                SetEv23<PIPE_M, PIPE_MTE1>(bank);
            }

            set_flag(PIPE_M, PIPE_FIX, EVENT_ID6);
            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID6);
            const uint32_t panelBase = panel * SLOTS * CONV_TILE_N;
            Fixpipe(outL1[panelBase], cL0[(panel * 2U) * kCTileElems], scaleL1[col], fixPanel);
            Fixpipe(outL1[panelBase + kBurstTileN], cL0[(panel * 2U + 1U) * kCTileElems], scaleL1[col + kBurstTileN],
                    fixPanel);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6);

            SetEv03<PIPE_FIX, PIPE_MTE1>(panel);
            WaitEv03<PIPE_FIX, PIPE_MTE1>(panel);
            DataCopy(outUb[panelBase], outL1[panelBase], static_cast<uint32_t>(rows) * CONV_TILE_N);
            SetEv03<PIPE_MTE1, PIPE_V>(panel);
            WaitEv03<PIPE_MTE1, PIPE_V>(panel);

            auto checkpoints = outputBuf[pSlot * kOutputSize];
            auto result = checkpoints[SLOTS * PANEL];
            if (outMte3Busy[pSlot]) {
                WaitEv01<PIPE_MTE3, PIPE_V>(pSlot);
                outMte3Busy[pSlot] = false;
            }
            PipeBarrier<PIPE_V>();
            LocalTensor<half> curWeights = weightsWin;
            if (panel == 1U) {
                VF_CALL<CopyPanelHalfVF>(reinterpret_cast<__ubuf__ half*>(window.GetPhyAddr()),
                                         reinterpret_cast<__ubuf__ half*>(rawBuf[0].GetPhyAddr()));
                curWeights = rawBuf[PANEL];
            } else if (panel == 2U) {
                VF_CALL<CopyPanelHalfVF>(reinterpret_cast<__ubuf__ half*>(window.GetPhyAddr()),
                                         reinterpret_cast<__ubuf__ half*>(rawBuf[2U * PANEL].GetPhyAddr()));
                curWeights = rawBuf[3U * PANEL];
            } else if (panel == 3U) {
                VF_CALL<CopyPanelHalfVF>(reinterpret_cast<__ubuf__ half*>(window.GetPhyAddr()),
                                         reinterpret_cast<__ubuf__ half*>(pre3Buf[0].GetPhyAddr()));
                curWeights = pre3Buf[PANEL];
            }

            auto* srcPtr = reinterpret_cast<__ubuf__ half*>(outUb[panelBase].GetPhyAddr());
            auto* biasPtr = reinterpret_cast<__ubuf__ half*>(biasUb[col].GetPhyAddr());
            VF_CALL<ProjectPanel512VF>(srcPtr, biasPtr, tokenPtr, winPanelPtr, static_cast<uint16_t>(CONV_TILE_N),
                                       rows);
            PipeBarrier<PIPE_V>();
            qwen4_narrow_conv_math::Convolve(window[CONV_TILE_N], curWeights, result, rows);
            PipeBarrier<PIPE_V>();
            ActivateMicro(result, static_cast<uint32_t>(rows) * CONV_TILE_N);
            PipeBarrier<PIPE_V>();
            for (uint32_t r = 0U; r < rows; ++r) {
                Gather(checkpoints[r * PANEL], window[(r + 1U) * CONV_TILE_N], indices[PANEL], 0, PANEL);
            }
            SetEv01<PIPE_V, PIPE_MTE3>(pSlot);
            WaitEv01<PIPE_V, PIPE_MTE3>(pSlot);
            DataCopy(yGm[col], result, storeY);
            DataCopy(nextGm[static_cast<uint64_t>(col) * TAPS], checkpoints, storeState);
            SetEv01<PIPE_MTE3, PIPE_V>(pSlot);
            outMte3Busy[pSlot] = true;
        }
    }

    if (outMte3Busy[0]) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    }
    if (outMte3Busy[1]) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    PipeBarrier<PIPE_MTE3>();
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
}
