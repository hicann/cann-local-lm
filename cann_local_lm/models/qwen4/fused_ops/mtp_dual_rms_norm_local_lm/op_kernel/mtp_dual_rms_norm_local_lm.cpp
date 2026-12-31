// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_hc_common.h"
#include "mtp_dual_rms_norm_tiling.h"

#include <cce_aicore_intrinsics.h>

namespace {
using namespace AscendC;
using namespace qwen4_hc;

constexpr uint32_t kEmbBatch = 4U;
constexpr uint32_t kLiveUbElems = 8U;
constexpr uint32_t kUbBudgetBytes = 128U * 1024U;
constexpr uint32_t kUbUsedBytes = kResidual * sizeof(float) + 4U * kResidual * sizeof(half) +
                                  kLiveUbElems * sizeof(int32_t);
static_assert(kUbUsedBytes <= kUbBudgetBytes, "KirinX90 UB capacity (128 KiB)");
static_assert(kEmbBatch * kHidden == kResidual, "Embedding tile must fit in residual buffer");

// Compile-time immediate flag helpers (guarantees 0 register-form WAIT_FLAG.*.S / WAIT_FLAG Xr).
__aicore__ inline void WaitVMte2Slot(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    } else {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    }
}

__aicore__ inline void SetVMte2Slot(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    } else {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    }
}

__aicore__ inline void SetMte2VSlot(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    } else {
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
}

__aicore__ inline void WaitMte2VSlot(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    } else {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
}

__aicore__ inline void SetMte3VSlot(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    } else {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    }
}

__aicore__ inline void WaitMte3VSlot(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    } else {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    }
}

__aicore__ inline void SetVMte3Slot(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    } else {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    }
}

__aicore__ inline void WaitVMte3Slot(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    } else {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    }
}

template <uint16_t Width>
__aicore__ inline void PrecomputeGainPlusOne(LocalTensor<float> dstF32, LocalTensor<half> srcF16)
{
    auto* src = reinterpret_cast<__ubuf__ half*>(srcF16.GetPhyAddr());
    auto* dst = reinterpret_cast<__ubuf__ float*>(dstF32.GetPhyAddr());
    __VEC_SCOPE__
    {
        auto full = V::CreateMask<float>();
        for (uint16_t col = 0; col < Width; col += 2 * kLanes) {
            V::RegTensor<float> w0, w1;
            Load(w0, src + col, full);
            Load(w1, src + col + kLanes, full);
            V::Adds(w0, w0, 1.0f, full);
            V::Adds(w1, w1, 1.0f, full);
            V::DataCopy(dst + col, w0, full);
            V::DataCopy(dst + col + kLanes, w1, full);
        }
    }
}

template <uint16_t Width>
__aicore__ inline void NormalizeRmsFast(LocalTensor<half> srcBuf, LocalTensor<half> dstBuf,
                                        LocalTensor<float> gainPlusOneF32, float epsilon)
{
    auto* x = reinterpret_cast<__ubuf__ half*>(srcBuf.GetPhyAddr());
    auto* y = reinterpret_cast<__ubuf__ half*>(dstBuf.GetPhyAddr());
    auto* w = reinterpret_cast<__ubuf__ float*>(gainPlusOneF32.GetPhyAddr());
    static_assert(Width % (4 * kLanes) == 0, "Width must be a multiple of 4 * kLanes");
    __VEC_SCOPE__
    {
        auto full = V::CreateMask<float>();
        auto first = V::CreateMask<float, V::MaskPattern::VL1>();
        V::RegTensor<float> sq0, sq1, sq2, sq3, mean, inverse, factor, ones;
        V::Duplicate(sq0, 0.0f, full);
        V::Duplicate(sq1, 0.0f, full);
        V::Duplicate(sq2, 0.0f, full);
        V::Duplicate(sq3, 0.0f, full);
        for (uint16_t col = 0; col < Width; col += 4 * kLanes) {
            V::RegTensor<float> v0, v1, v2, v3;
            Load(v0, x + col, full);
            Load(v1, x + col + kLanes, full);
            Load(v2, x + col + 2 * kLanes, full);
            Load(v3, x + col + 3 * kLanes, full);
            V::Mula(sq0, v0, v0, full);
            V::Mula(sq1, v1, v1, full);
            V::Mula(sq2, v2, v2, full);
            V::Mula(sq3, v3, v3, full);
        }
        V::Add(sq0, sq0, sq1, full);
        V::Add(sq2, sq2, sq3, full);
        V::Add(sq0, sq0, sq2, full);
        V::ReduceSum(mean, sq0, full);
        V::Muls(mean, mean, 1.0f / Width, first);
        V::Adds(mean, mean, epsilon, first);
        V::Duplicate(ones, 1.0f, first);
        RefineInverse(inverse, mean, ones, first);
        V::Duplicate(factor, inverse, full);
        for (uint16_t col = 0; col < Width; col += 2 * kLanes) {
            V::RegTensor<float> v0, v1, w0, w1;
            Load(v0, x + col, full);
            Load(v1, x + col + kLanes, full);
            V::DataCopy(w0, w + col);
            V::DataCopy(w1, w + col + kLanes);
            V::Mul(v0, v0, factor, full);
            V::Mul(v1, v1, factor, full);
            V::Mul(v0, v0, w0, full);
            V::Mul(v1, v1, w1, full);
            Store(y + col, v0, full);
            Store(y + col + kLanes, v1, full);
        }
    }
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
    DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(gm);
    scratch.SetValue(0, value);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    DataCopyExtParams params{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPad(gm, scratch, params);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    pipe_barrier(PIPE_MTE3);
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
} // namespace

extern "C" __global__ __aicore__ void mtp_dual_rms_norm_local_lm(GM_ADDR residual, GM_ADDR embedding,
                                                                 GM_ADDR hiddenGain, GM_ADDR embeddingGain,
                                                                 GM_ADDR lastLiveRow, GM_ADDR previousResidual,
                                                                 GM_ADDR shiftMode, GM_ADDR hiddenOut, GM_ADDR tokenOut,
                                                                 GM_ADDR streamLastLiveOut, GM_ADDR workspace,
                                                                 GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    AscendC::InitSocState();
    REGISTER_TILING_DEFAULT(MtpDualRmsNormTiling);
    GET_TILING_DATA(plan, tiling);
    (void)workspace;
    if ((plan.totalRows == 0U) || (plan.panelRows == 0U) || (plan.rowOffset >= plan.totalRows) ||
        (plan.panelRows > plan.totalRows - plan.rowOffset) || (residual == nullptr) || (embedding == nullptr) ||
        (hiddenGain == nullptr) || (embeddingGain == nullptr) || (hiddenOut == nullptr) || (tokenOut == nullptr) ||
        (streamLastLiveOut == nullptr)) {
        return;
    }

    LocalMemAllocator<Hardware::UB> ub;
    auto gainF32 = ub.Alloc<float>(kResidual);
    auto inBuf0 = ub.Alloc<half>(kResidual);
    auto inBuf1 = ub.Alloc<half>(kResidual);
    auto outBuf0 = ub.Alloc<half>(kResidual);
    auto outBuf1 = ub.Alloc<half>(kResidual);
    auto liveUb = ub.Alloc<int32_t>(kLiveUbElems);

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

    // Clamp activeRows when shift_mode == 1 so Phase 2 (which reads embedding[globalRow + 1])
    // can never read 1 row past the end of `embedding` if last_live_row is omitted or == totalRows - 1.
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

    if (GetBlockIdx() == 0U) {
        const int32_t sl = (panelLive > 0U) ? static_cast<int32_t>(panelLive * kStreams - 1U) : 0;
        WriteScalarI32(streamLastLiveOut, sl, liveUb);
    }

    auto x = HalfTensor(residual, static_cast<uint64_t>(plan.totalRows) * kResidual);
    auto token = HalfTensor(embedding, static_cast<uint64_t>(plan.totalRows) * kHidden);
    auto h = HalfTensor(hiddenOut, static_cast<uint64_t>(panelRows) * kResidual);
    auto t = HalfTensor(tokenOut, static_cast<uint64_t>(panelRows) * kHidden);
    const bool hasPrev = (plan.hasPreviousResidual != 0U) && (previousResidual != nullptr);
    GlobalTensor<half> prevRes;
    if (hasPrev) {
        prevRes = HalfTensor(previousResidual, kResidual);
    }

    if (panelLive == 0U) {
        if (GetBlockIdx() == 0U) {
            Duplicate(outBuf0, static_cast<half>(0.0f), kResidual);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            DataCopy(h, outBuf0, kResidual);
            DataCopy(t, outBuf0, kHidden);
            pipe_barrier(PIPE_MTE3);
        }
        return;
    }

    const uint32_t blockIdx = GetBlockIdx();
    const uint32_t blockNum = GetBlockNum();
    const uint32_t rowsPerBlock = (panelLive + blockNum - 1U) / blockNum;
    const uint32_t rowBegin = blockIdx * rowsPerBlock;
    if (rowBegin >= panelLive) {
        return;
    }
    const uint32_t rowEnd = (rowBegin + rowsPerBlock < panelLive) ? (rowBegin + rowsPerBlock) : panelLive;
    const uint32_t localCount = rowEnd - rowBegin;

    // Phase 1: Residual RMSNorm (Width = 8192, 16 KiB/row, 3-stage MTE2 || V || MTE3)
    DataCopy(inBuf0, HalfTensor(hiddenGain, kResidual), kResidual);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    PrecomputeGainPlusOne<kResidual>(gainF32, inBuf0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    LoadResidualRow(inBuf0, x, prevRes, hasPrev, mode, rowOffset + rowBegin);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    for (uint32_t i = 0U; i < localCount; ++i) {
        const uint32_t slot = i & 1U;
        const uint32_t nxtSlot = slot ^ 1U;
        LocalTensor<half> curIn = (slot == 0U) ? inBuf0 : inBuf1;
        LocalTensor<half> nxtIn = (slot == 0U) ? inBuf1 : inBuf0;
        LocalTensor<half> curOut = (slot == 0U) ? outBuf0 : outBuf1;

        if (i + 1U < localCount) {
            WaitVMte2Slot(nxtSlot);
            LoadResidualRow(nxtIn, x, prevRes, hasPrev, mode, rowOffset + rowBegin + i + 1U);
            SetMte2VSlot(nxtSlot);
        }

        WaitMte2VSlot(slot);
        WaitMte3VSlot(slot);
        NormalizeRmsFast<kResidual>(curIn, curOut, gainF32, plan.epsilon);
        SetVMte2Slot(slot);
        SetVMte3Slot(slot);

        WaitVMte3Slot(slot);
        DataCopy(h[static_cast<uint64_t>(rowBegin + i) * kResidual], curOut, kResidual);
        SetMte3VSlot(slot);
    }

    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    pipe_barrier(PIPE_MTE3);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);

    // Phase 2: Embedding RMSNorm (Width = 2048, 4 rows = 16 KiB/tile, 3-stage MTE2 || V || MTE3)
    DataCopy(inBuf0, HalfTensor(embeddingGain, kHidden), kHidden);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    PrecomputeGainPlusOne<kHidden>(gainF32, inBuf0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

    const uint32_t embShift = (mode == 1) ? 1U : 0U;
    const uint32_t numTiles = (localCount + kEmbBatch - 1U) / kEmbBatch;

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

    {
        const uint32_t rows0 = (localCount < kEmbBatch) ? localCount : kEmbBatch;
        const uint32_t srcRow0 = rowOffset + rowBegin + embShift;
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        DataCopy(inBuf0, token[static_cast<uint64_t>(srcRow0) * kHidden], rows0 * kHidden);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    for (uint32_t tile = 0U; tile < numTiles; ++tile) {
        const uint32_t slot = tile & 1U;
        const uint32_t nxtSlot = slot ^ 1U;
        LocalTensor<half> curIn = (slot == 0U) ? inBuf0 : inBuf1;
        LocalTensor<half> nxtIn = (slot == 0U) ? inBuf1 : inBuf0;
        LocalTensor<half> curOut = (slot == 0U) ? outBuf0 : outBuf1;

        const uint32_t curOff = tile * kEmbBatch;
        const uint32_t curRows = ((localCount - curOff) < kEmbBatch) ? (localCount - curOff) : kEmbBatch;

        if (tile + 1U < numTiles) {
            const uint32_t nxtOff = (tile + 1U) * kEmbBatch;
            const uint32_t nxtRows = ((localCount - nxtOff) < kEmbBatch) ? (localCount - nxtOff) : kEmbBatch;
            const uint32_t nxtSrcRow = rowOffset + rowBegin + nxtOff + embShift;
            WaitVMte2Slot(nxtSlot);
            DataCopy(nxtIn, token[static_cast<uint64_t>(nxtSrcRow) * kHidden], nxtRows * kHidden);
            SetMte2VSlot(nxtSlot);
        }

        WaitMte2VSlot(slot);
        WaitMte3VSlot(slot);
        for (uint32_t b = 0U; b < curRows; ++b) {
            NormalizeRmsFast<kHidden>(curIn[b * kHidden], curOut[b * kHidden], gainF32, plan.epsilon);
        }
        SetVMte2Slot(slot);
        SetVMte3Slot(slot);

        WaitVMte3Slot(slot);
        DataCopy(t[static_cast<uint64_t>(rowBegin + curOff) * kHidden], curOut, curRows * kHidden);
        SetMte3VSlot(slot);
    }

    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    pipe_barrier(PIPE_MTE3);
}
