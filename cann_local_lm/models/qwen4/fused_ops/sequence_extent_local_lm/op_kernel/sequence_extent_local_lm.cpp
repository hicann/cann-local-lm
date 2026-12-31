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

struct EpairExtentTiling {
    uint32_t version;
    uint32_t reserved;
};
static_assert(sizeof(EpairExtentTiling) == 8U, "EpairExtentTiling must be 8-byte aligned");

using namespace AscendC;
namespace {
__simd_vf__ inline void LiveRows(__ubuf__ int32_t* data)
{
    namespace Reg = MicroAPI;
    auto mask = Reg::CreateMask<int32_t, Reg::MaskPattern::VL1>();
    Reg::RegTensor<int32_t> last, live;
    Reg::LoadAlign<int32_t, Reg::LoadDist::DIST_BRC_B32>(last, data);
    Reg::Adds(live, last, int32_t(1), mask);
    Reg::StoreAlign(data, live, mask);
}
} // namespace

extern "C" __global__ __aicore__ void sequence_extent_local_lm(GM_ADDR start, GM_ADDR last, GM_ADDR live,
                                                               GM_ADDR extent, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(EpairExtentTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    GET_TILING_DATA(tile, tiling);
    if (tile.version != 1U || GetBlockNum() != 1U || GetBlockIdx() != 0U)
        return;
    InitSocState();
    GlobalTensor<int32_t> pos, end, count, range;
    pos.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(start), 1);
    end.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(last), 1);
    count.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(live), 1);
    range.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(extent), 2);
    LocalMemAllocator<Hardware::UB> ub;
    auto buf = ub.Alloc<int32_t>(128);
    const DataCopyExtParams word{1U, 4U, 0U, 0U, 0U};
    const DataCopyPadExtParams<int32_t> pad{true, 0U, 7U, 0};
    DataCopyPad(buf[64], pos, word, pad);
    DataCopyPad(buf, end, word, pad);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    VF_CALL<LiveRows>(reinterpret_cast<__ubuf__ int32_t*>(buf.GetPhyAddr()));
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(count, buf, word);
    DataCopyPad(range, buf[64], word);
    DataCopyPad(range[1], buf, word);
    PipeBarrier<PIPE_MTE3>();
}
