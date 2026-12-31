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

struct NativeAddTiling {
    uint32_t count;
    uint32_t reserved[3];
};

using namespace AscendC;
namespace {
namespace Reg = MicroAPI;

__simd_vf__ inline void Live(__ubuf__ int32_t* x, __ubuf__ int32_t* y)
{
    auto one = Reg::CreateMask<int32_t, Reg::MaskPattern::VL1>();
    Reg::RegTensor<int32_t> a, b;
    Reg::LoadAlign<int32_t, Reg::LoadDist::DIST_BRC_B32>(a, x);
    Reg::LoadAlign<int32_t, Reg::LoadDist::DIST_BRC_B32>(b, y);
    Reg::Add(a, a, b, one);
    Reg::StoreAlign(x, a, one);
}

__simd_vf__ inline void Residual(__ubuf__ half* x, __ubuf__ half* y)
{
    auto all = Reg::CreateMask<half>();
    for (uint32_t i = 0; i < 8192; i += 128) {
        Reg::RegTensor<half> a, b;
        Reg::LoadAlign(a, x + i);
        Reg::LoadAlign(b, y + i);
        Reg::Add(a, a, b, all);
        Reg::StoreAlign(x + i, a, all);
    }
}
} // namespace

extern "C" __global__ __aicore__ void residual_add_local_lm(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace,
                                                            GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(NativeAddTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    GET_TILING_DATA(t, tiling);
    (void)workspace;
    InitSocState();
    LocalMemAllocator<Hardware::UB> ub;
    auto a = ub.Alloc<half>(8192);
    auto b = ub.Alloc<half>(8192);
    if (t.count == 1) {
        GlobalTensor<uint8_t> left, right, out;
        left.SetGlobalBuffer(x1, 4);
        right.SetGlobalBuffer(x2, 4);
        out.SetGlobalBuffer(y, 4);
        const DataCopyExtParams span{1U, 4U, 0U, 0U, 0U};
        const DataCopyPadExtParams<uint8_t> pad{false, 0U, 0U, 0U};
        DataCopyPad(a.ReinterpretCast<uint8_t>(), left, span, pad);
        DataCopyPad(b.ReinterpretCast<uint8_t>(), right, span, pad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        VF_CALL<Live>(reinterpret_cast<__ubuf__ int32_t*>(a.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ int32_t*>(b.GetPhyAddr()));
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(out, a.ReinterpretCast<uint8_t>(), span);
    } else {
        GlobalTensor<half> left, right, out;
        left.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x1), t.count);
        right.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x2), t.count);
        out.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y), t.count);
        for (uint32_t offset = GetBlockIdx() * 8192; offset < t.count; offset += GetBlockNum() * 8192) {
            DataCopy(a, left[offset], 8192);
            DataCopy(b, right[offset], 8192);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            VF_CALL<Residual>(reinterpret_cast<__ubuf__ half*>(a.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ half*>(b.GetPhyAddr()));
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(out[offset], a, 8192);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
    PipeBarrier<PIPE_MTE3>();
}
