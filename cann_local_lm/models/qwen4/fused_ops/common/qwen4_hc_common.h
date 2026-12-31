// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "kernel_operator.h"
#include "qwen4_hc_contract.h"

namespace qwen4_hc {
namespace V = AscendC::MicroAPI;

#include "stock_norm_math.h"

inline constexpr uint32_t kLanes = 64;

template <AscendC::HardEvent Event>
__aicore__ inline void Fence()
{
    AscendC::SetFlag<Event>(EVENT_ID0);
    AscendC::WaitFlag<Event>(EVENT_ID0);
}

__aicore__ inline AscendC::GlobalTensor<half> HalfTensor(GM_ADDR address, uint64_t count)
{
    AscendC::GlobalTensor<half> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(address), count);
    return tensor;
}

__simd_callee__ inline void Store(__ubuf__ half* destination, V::RegTensor<float>& value, V::MaskReg mask)
{
    V::RegTensor<half> rounded;
    V::Cast<half, float, CAST_ROUND>(rounded, value, mask);
    V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(destination, rounded, mask);
}

__simd_callee__ inline void RoundHalf(V::RegTensor<float>& value, V::MaskReg mask)
{
    V::RegTensor<half> rounded;
    V::Cast<half, float, CAST_ROUND>(rounded, value, mask);
    V::Cast<float, half, CAST_EXPAND>(value, rounded, mask);
}

__simd_callee__ inline void Sigmoid(V::RegTensor<float>& result, V::RegTensor<float>& x, V::MaskReg mask)
{
    V::RegTensor<float> denominator;
    V::RegTensor<float> ones;
    V::Muls(denominator, x, -1.0f, mask);
    V::Exp(denominator, denominator, mask);
    V::Adds(denominator, denominator, 1.0f, mask);
    V::Duplicate(ones, 1.0f, mask);
    V::Div(result, ones, denominator, mask);
}

__simd_callee__ inline void FastSigmoid(V::RegTensor<float>& out, V::RegTensor<float>& x, V::MaskReg mask)
{
    V::RegTensor<float> d;
    V::RegTensor<float> r;
    V::RegTensor<float> corr;
    V::Muls(d, x, -1.0f, mask);
    V::Mins(d, d, 80.0f, mask);
    V::Exp(d, d, mask);
    V::Adds(d, d, 1.0f, mask);
    vrec(r, d, mask, __cce_simd::MODE_ZEROING);
    V::Mul(corr, d, r, mask);
    V::Muls(corr, corr, -1.0f, mask);
    V::Adds(corr, corr, 2.0f, mask);
    V::Mul(out, r, corr, mask);
}
} // namespace qwen4_hc
