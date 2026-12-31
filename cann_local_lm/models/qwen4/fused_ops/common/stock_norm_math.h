// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

constexpr AscendC::MicroAPI::CastTrait CAST_EXPAND{
    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::NO_SAT, AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_NONE};
constexpr AscendC::MicroAPI::CastTrait CAST_ROUND{
    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::NO_SAT, AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT};
constexpr AscendC::MicroAPI::CastTrait kExpand = CAST_EXPAND;
constexpr AscendC::MicroAPI::CastTrait kRound = CAST_ROUND;

__simd_callee__ inline void Load(AscendC::MicroAPI::RegTensor<float>& value, __ubuf__ half* source,
                                 AscendC::MicroAPI::MaskReg mask)
{
    namespace MicroAPI = AscendC::MicroAPI;
    MicroAPI::RegTensor<half> raw;
    MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(raw, source);
    MicroAPI::Cast<float, half, CAST_EXPAND>(value, raw, mask);
}

__simd_callee__ inline void RefineInverse(AscendC::MicroAPI::RegTensor<float>& inverse,
                                          AscendC::MicroAPI::RegTensor<float>& mean,
                                          AscendC::MicroAPI::RegTensor<float>& ones, AscendC::MicroAPI::MaskReg mask)
{
    namespace MicroAPI = AscendC::MicroAPI;
    MicroAPI::RegTensor<float> reciprocal;
    MicroAPI::RegTensor<float> root;
    MicroAPI::RegTensor<float> correction;
    MicroAPI::RegTensor<float> product;
    MicroAPI::RegTensor<float> residual;
    MicroAPI::RegTensor<float> negative;
    MicroAPI::Div(reciprocal, ones, mean, mask);
    MicroAPI::Sqrt(root, reciprocal, mask);
    MicroAPI::Muls(product, mean, -0.5f, mask);
    MicroAPI::Mul(product, product, root, mask);
    MicroAPI::Duplicate(correction, 1.5f, mask);
    MicroAPI::Mula(correction, product, root, mask);
    MicroAPI::Mul(inverse, root, correction, mask);

    MicroAPI::Duplicate(residual, 1.0f, mask);
    MicroAPI::Muls(negative, mean, -1.0f, mask);
    MicroAPI::Mula(residual, negative, reciprocal, mask);
    MicroAPI::Muls(negative, inverse, -1.0f, mask);
    MicroAPI::Mula(reciprocal, negative, inverse, mask);
    MicroAPI::Mula(residual, mean, reciprocal, mask);
    MicroAPI::Mul(residual, residual, inverse, mask);
    MicroAPI::Duplicate(correction, 0.5f, mask);
    MicroAPI::Mula(inverse, residual, correction, mask);
}
