// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "kernel_operator.h"

namespace qwen4_fold64 {

// Both callers pass a positive multiple of one l300 FP32 register.
__aicore__ inline void Max(AscendC::LocalTensor<float> src, AscendC::LocalTensor<float> dst, uint16_t count)
{
    using namespace AscendC;
    auto* source = reinterpret_cast<__ubuf__ float*>(src.GetPhyAddr());
    auto* target = reinterpret_cast<__ubuf__ float*>(dst.GetPhyAddr());
    __VEC_SCOPE__
    {
        constexpr uint16_t lanes = 64;
        auto all = MicroAPI::CreateMask<float>();
        auto first = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
        MicroAPI::RegTensor<float> peak, value;
        MicroAPI::DataCopy(peak, source);
        for (uint16_t offset = lanes; offset < count; offset += lanes) {
            MicroAPI::DataCopy(value, source + offset);
            MicroAPI::Max(peak, peak, value, all);
        }
        MicroAPI::ReduceMax(value, peak, all);
        MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B32>(target, value, first);
    }
}
} // namespace qwen4_fold64
