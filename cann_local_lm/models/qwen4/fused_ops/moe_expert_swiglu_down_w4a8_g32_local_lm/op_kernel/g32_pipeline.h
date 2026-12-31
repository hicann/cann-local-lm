// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "kernel_operator.h"

namespace g32 {

constexpr uint32_t kDepth = 2;
constexpr uint32_t kRows = 16;
constexpr uint32_t kSubgroups = 4;
constexpr uint32_t kCubeK = 128;
constexpr uint32_t kSlotBytes = 2048 * (kCubeK / 2 + kSubgroups * sizeof(float));

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SyncPipe()
{
    set_flag(Src, Dst, EVENT_ID0);
    wait_flag(Src, Dst, EVENT_ID0);
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv12(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(Src, Dst, EVENT_ID1);
    } else {
        set_flag(Src, Dst, EVENT_ID2);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv12(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(Src, Dst, EVENT_ID1);
    } else {
        wait_flag(Src, Dst, EVENT_ID2);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv45(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(Src, Dst, EVENT_ID4);
    } else {
        set_flag(Src, Dst, EVENT_ID5);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv45(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(Src, Dst, EVENT_ID4);
    } else {
        wait_flag(Src, Dst, EVENT_ID5);
    }
}

__aicore__ inline void CopyL0CToUbI32(AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> src,
                                      uint32_t mSize, uint16_t nSize, uint16_t srcStride)
{
    constexpr uint64_t kNoQuantNz2Nd = uint64_t{0x800} | (static_cast<uint64_t>(QuantMode_t::NoQuant) << 2);
    const uint64_t geom = (static_cast<uint64_t>(nSize) << 32) | (static_cast<uint64_t>(mSize) << 16) |
                          (static_cast<uint64_t>(nSize) << 4);
    const uint64_t conv = (kNoQuantNz2Nd << 32) | static_cast<uint64_t>(srcStride);
    copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ int32_t*>(dst.GetPhyAddr()),
                         reinterpret_cast<__cc__ int32_t*>(src.GetPhyAddr()), geom, conv);
}

template <uint32_t N>
__aicore__ inline void Queue(AscendC::LocalTensor<int8_t> bank, const AscendC::GlobalTensor<int8_t>& weights,
                             const AscendC::GlobalTensor<float>& scales, uint32_t slot, uint64_t index)
{
    using namespace AscendC;
    constexpr uint32_t weightBytes = N * kCubeK / 2;
    constexpr uint32_t scaleCount = N * kSubgroups;
    static_assert(weightBytes + scaleCount * sizeof(float) <= kSlotBytes);
    static_assert(weightBytes % (32 * 1024) == 0);
    auto dst = bank[slot * kSlotBytes];
    const DataCopyParams copy{weightBytes / (32 * 1024), 1024, 0, 0};
    DataCopy(dst, weights[index * weightBytes], copy);
    DataCopy(dst[weightBytes].ReinterpretCast<float>(), scales[index * scaleCount], scaleCount);
    SetEv12<PIPE_MTE2, PIPE_MTE1>(slot);
}

// Map each G32 sub-group to its own M rows in one K128 multiply.
// NZ block (sub, row) moves to (sub, sub * batch + row), with zeros elsewhere.
__aicore__ inline void PackSubgroups(AscendC::LocalTensor<int8_t> a2, AscendC::LocalTensor<int8_t> a1Cube,
                                     AscendC::LocalTensor<int8_t> srcA1, AscendC::LocalTensor<int32_t> scratch,
                                     uint32_t g128, uint32_t batch)
{
    using namespace AscendC;
    constexpr uint32_t bytes = kRows * kCubeK;
    auto packed = scratch.ReinterpretCast<int8_t>();
    Duplicate(scratch, int32_t{0}, bytes / sizeof(int32_t));
    SyncPipe<PIPE_V, PIPE_MTE1>();
    const DataCopyParams diagonal{kSubgroups, static_cast<uint16_t>(batch), static_cast<uint16_t>(kRows - batch),
                                  kRows};
    DataCopy(packed, srcA1[g128 * bytes], diagonal);
    SyncPipe<PIPE_MTE1, PIPE_MTE3>();
    DataCopy(a1Cube, packed, bytes);
    SyncPipe<PIPE_MTE3, PIPE_MTE1>();
    SyncPipe<PIPE_MTE3, PIPE_V>();
    LoadData2DParams load{};
    load.repeatTimes = kSubgroups;
    load.srcStride = 1;
    LoadData(a2, a1Cube, load);
    SyncPipe<PIPE_MTE1, PIPE_M>();
}

} // namespace g32
