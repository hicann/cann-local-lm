// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "w8a8_decode_burst.h"

namespace {
using namespace AscendC;

struct DenseOutput {
    GlobalTensor<half> y;
    uint32_t n;

    __aicore__ inline void Prefetch(uint32_t, uint32_t) {}

    __aicore__ inline void Store(w8a8::DecodeChunk& data)
    {
        data.ProjectTo(data.values, 0U, data.cols);
        const DataCopyParams copy{data.rows, static_cast<uint16_t>(data.cols / 16U), 0U,
                                  static_cast<uint16_t>((n - data.cols) / 16U)};
        w8a8::Fence<HardEvent::V_MTE3>();
        DataCopy(y[data.base], data.values, copy);
    }
};

__aicore__ inline void RunBurst(const w8a8::DenseArgs& args, const W8a8DenseTiling& plan)
{
    LocalMemAllocator<Hardware::UB> ub;
    w8a8::DecodeBurst projection;
    projection.Init(ub, args, plan);
    DenseOutput output;
    output.y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(args.y), plan.m * plan.n);
    output.n = plan.n;
    projection.Run(output);
}
} // namespace

extern "C" __global__ __aicore__ void gemv_w8a8_local_lm(GM_ADDR x1, GM_ADDR packed_x2, GM_ADDR bias, GM_ADDR x1_scale,
                                                         GM_ADDR x2_scale, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace AscendC;
    REGISTER_TILING_DEFAULT(W8a8DenseTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    InitSocState();
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);
    if (GetBlockNum() == 0U || plan.m < 1U || plan.m > 4U || plan.k < 256U || plan.k > w8a8::kMaxK ||
        plan.k % 256U != 0U || (plan.n < 512U && plan.n != w8a8::kBurstTileN) || plan.n > 248320U ||
        plan.n % 16U != 0U) {
        return;
    }
    const w8a8::DenseArgs args{x1, packed_x2, bias, x1_scale, x2_scale, y};
    if (GetBlockNum() == 1U && plan.n % w8a8::kBurstTileN == 0U) {
        RunBurst(args, plan);
        return;
    }
    w8a8::RunDense<w8a8::kFracM>(args, plan, plan.m);
}
