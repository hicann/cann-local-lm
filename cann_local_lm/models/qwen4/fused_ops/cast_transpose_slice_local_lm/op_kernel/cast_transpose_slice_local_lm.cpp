// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include <cstdint>

struct EpairTransferTiling {
    uint32_t rows, width, offset, blocks;
};

namespace {
using namespace AscendC;
template <HardEvent E>
__aicore__ inline void Fence()
{
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}

template <typename In, typename Out>
__aicore__ inline void Convert(GM_ADDR x, GM_ADDR y, uint64_t count)
{
    GlobalTensor<In> src;
    GlobalTensor<Out> dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ In*>(x), count);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ Out*>(y), count);
    LocalMemAllocator<Hardware::UB> ub;
    constexpr uint32_t tile = 8192;
    auto a = ub.Alloc<In>(tile);
    auto b = ub.Alloc<Out>(tile);
    const uint64_t perCore = count / GetBlockNum();
    const uint64_t start = static_cast<uint64_t>(GetBlockIdx()) * perCore;
    for (uint64_t off = 0; off < perCore; off += tile) {
        const uint32_t size = (perCore - off < tile) ? static_cast<uint32_t>(perCore - off) : tile;
        DataCopy(a, src[start + off], size);
        Fence<HardEvent::MTE2_V>();
        Cast(b, a, sizeof(In) == 4 ? RoundMode::CAST_RINT : RoundMode::CAST_NONE, size);
        Fence<HardEvent::V_MTE3>();
        DataCopy(dst[start + off], b, size);
        Fence<HardEvent::MTE3_MTE2>();
    }
}

// Exchange token and head axes. The 256 contiguous head channels stay intact.
__aicore__ inline void TransposeHeads(GM_ADDR x, GM_ADDR y, uint32_t rows, uint32_t cols)
{
    GlobalTensor<half> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x), static_cast<uint64_t>(rows) * cols * 256ULL);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y), static_cast<uint64_t>(rows) * cols * 256ULL);
    LocalMemAllocator<Hardware::UB> ub;
    constexpr uint32_t batch = 128;
    auto data = ub.Alloc<half>(batch * 256);
    const DataCopyParams gather{batch, 16, 240, 0};
    const DataCopyParams scatter{batch, 16, 0, 240};
    const uint32_t tokens = rows == 16 ? cols : rows;
    for (uint32_t head = GetBlockIdx(); head < 16; head += GetBlockNum()) {
        for (uint32_t pos = 0; pos < tokens; pos += batch) {
            const uint64_t tokenMajor = (static_cast<uint64_t>(pos) * 16ULL + head) * 256ULL;
            const uint64_t headMajor = (static_cast<uint64_t>(head) * tokens + pos) * 256ULL;
            if (rows == 16) {
                DataCopy(data, src[headMajor], batch * 256);
                Fence<HardEvent::MTE2_MTE3>();
                DataCopy(dst[tokenMajor], data, scatter);
            } else {
                DataCopy(data, src[tokenMajor], gather);
                Fence<HardEvent::MTE2_MTE3>();
                DataCopy(dst[headMajor], data, batch * 256);
            }
            Fence<HardEvent::MTE3_MTE2>();
        }
    }
}
} // namespace

extern "C" __global__ __aicore__ void cast_transpose_slice_local_lm(GM_ADDR x, GM_ADDR y, GM_ADDR workspace,
                                                                    GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(EpairTransferTiling);
    GET_TILING_DATA(t, tiling);
    (void)workspace;
    InitSocState();
    if (t.blocks == 1) {
        GlobalTensor<uint8_t> src, dst;
        const uint32_t bytes = t.width == 1 ? 4U : 2U * t.width;
        src.SetGlobalBuffer(x, 2ULL * t.offset + bytes);
        dst.SetGlobalBuffer(y, bytes);
        LocalMemAllocator<Hardware::UB> ub;
        // DataCopyPad writes a full 32-byte UB block even for a scalar.
        auto data = ub.Alloc<uint8_t>(bytes < 32U ? 32U : bytes);
        const DataCopyExtParams span{1, bytes, 0, 0, 0};
        DataCopyPad(data, src[2ULL * t.offset], span, DataCopyPadExtParams<uint8_t>());
        Fence<HardEvent::MTE2_MTE3>();
        DataCopyPad(dst, data, span);
    } else if (t.width == 8) {
        Convert<float, half>(x, y, static_cast<uint64_t>(t.rows) * t.width);
    } else if (t.width == 256) {
        Convert<half, float>(x, y, static_cast<uint64_t>(t.rows) * t.width);
    } else {
        TransposeHeads(x, y, t.rows, t.width);
    }
    PipeBarrier<PIPE_MTE3>();
}
