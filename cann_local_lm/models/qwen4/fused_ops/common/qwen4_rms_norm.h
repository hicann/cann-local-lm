// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "qwen4_hc_common.h"

namespace qwen4_hc {
template <uint16_t Width>
__aicore__ inline void NormalizeRms(AscendC::LocalTensor<half> local, AscendC::LocalTensor<half> gain, float epsilon)
{
    auto* x = reinterpret_cast<__ubuf__ half*>(local.GetPhyAddr());
    auto* w = reinterpret_cast<__ubuf__ half*>(gain.GetPhyAddr());
    __VEC_SCOPE__
    {
        auto full = V::CreateMask<float>();
        auto first = V::CreateMask<float, V::MaskPattern::VL1>();
        V::RegTensor<float> square, mean, inverse, factor, ones;
        V::Duplicate(square, 0.0f, full);
        for (uint16_t col = 0; col < Width; col += kLanes) {
            V::RegTensor<float> value;
            Load(value, x + col, full);
            V::Mul(value, value, value, full);
            V::Add(square, square, value, full);
        }
        V::ReduceSum(mean, square, full);
        V::Muls(mean, mean, 1.0f / Width, first);
        V::Adds(mean, mean, epsilon, first);
        V::Duplicate(ones, 1.0f, first);
        RefineInverse(inverse, mean, ones, first);
        V::Duplicate(factor, inverse, full);
        for (uint16_t col = 0; col < Width; col += kLanes) {
            V::RegTensor<float> value, weight;
            Load(value, x + col, full);
            Load(weight, w + col, full);
            V::Adds(weight, weight, 1.0f, full);
            V::Mul(value, value, factor, full);
            V::Mul(value, value, weight, full);
            Store(x + col, value, full);
        }
    }
}
} // namespace qwen4_hc
