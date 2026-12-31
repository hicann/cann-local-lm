// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once
namespace qwen4_narrow_conv_math {
constexpr uint32_t kTile = 512U;
constexpr uint32_t kHalo = 3;
constexpr uint32_t kLanes = 256 / sizeof(half);
__aicore__ inline void Convolve(AscendC::LocalTensor<half> window, AscendC::LocalTensor<half> filter,
                                AscendC::LocalTensor<half> output, uint16_t rows)
{
    using namespace AscendC;
    auto* frames = reinterpret_cast<__ubuf__ half*>(window.GetPhyAddr());
    auto* weights = reinterpret_cast<__ubuf__ half*>(filter.GetPhyAddr());
    auto* result = reinterpret_cast<__ubuf__ half*>(output.GetPhyAddr());
    __VEC_SCOPE__
    {
        auto mask = MicroAPI::CreateMask<half>();
        for (uint16_t channel = 0; channel < kTile; channel += kLanes) {
            MicroAPI::RegTensor<half> w0, w1, w2, w3;
            MicroAPI::DataCopy(w0, weights + channel);
            MicroAPI::DataCopy(w1, weights + kTile + channel);
            MicroAPI::DataCopy(w2, weights + 2 * kTile + channel);
            MicroAPI::DataCopy(w3, weights + 3 * kTile + channel);
            MicroAPI::RegTensor<half> x0, x1, x2;
            MicroAPI::DataCopy(x0, frames + channel);
            MicroAPI::DataCopy(x1, frames + kTile + channel);
            MicroAPI::DataCopy(x2, frames + 2 * kTile + channel);
            for (uint16_t row = 0; row < rows; ++row) {
                MicroAPI::RegTensor<half> x3, value, product;
                MicroAPI::DataCopy(x3, frames + (row + kHalo) * kTile + channel);
                // Keep each FP16 product and the left-to-right FP16 adds.
                MicroAPI::Mul(value, x0, w0, mask);
                MicroAPI::Mul(product, x1, w1, mask);
                MicroAPI::Add(value, value, product, mask);
                MicroAPI::Mul(product, x2, w2, mask);
                MicroAPI::Add(value, value, product, mask);
                MicroAPI::Mul(product, x3, w3, mask);
                MicroAPI::Add(value, value, product, mask);
                MicroAPI::DataCopy(result + row * kTile + channel, value, mask);
                x0 = x1;
                x1 = x2;
                x2 = x3;
            }
        }
    }
}

} // namespace qwen4_narrow_conv_math
