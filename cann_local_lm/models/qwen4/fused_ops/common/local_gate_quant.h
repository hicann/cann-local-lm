// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

__aicore__ inline void QuantizeRows(AscendC::LocalTensor<half> gate, AscendC::LocalTensor<half> up,
                                    AscendC::LocalTensor<float> dotScratch, AscendC::LocalTensor<float> sumScratch,
                                    AscendC::LocalTensor<float> reduction, AscendC::LocalTensor<int8_t>& out,
                                    AscendC::LocalTensor<float>& scale, uint32_t rows)
{
    using namespace AscendC;
    constexpr uint32_t kWidth = 512;
    constexpr uint32_t kFloatVector = 64;
    constexpr uint32_t kElements = kBatch * kWidth;
    constexpr uint32_t kQuantOffset = kElements * (sizeof(float) + sizeof(half));
    constexpr uint32_t kMaxOffset = (kQuantOffset + kElements) / sizeof(float);
    static_assert((kMaxOffset + 3 * kFloatVector) * sizeof(float) <= kTileElements * sizeof(float));
    const uint32_t elements = rows * kWidth;
    auto scalar = dotScratch;
    auto exponent = dotScratch[kElements];
    auto sigmoid = sumScratch;
    auto sigmoid_half = sumScratch.ReinterpretCast<half>()[kElements * sizeof(float) / sizeof(half)];
    auto quantized = sumScratch.ReinterpretCast<int8_t>()[kQuantOffset];
    auto maxima = sumScratch[kMaxOffset];
    auto compact_max = maxima[kFloatVector];
    auto steps = compact_max[kFloatVector];
    Cast(scalar, gate, RoundMode::CAST_NONE, elements);
    PipeBarrier<PIPE_V>();
    Muls(scalar, scalar, -1.0f, elements);
    PipeBarrier<PIPE_V>();
    Exp(exponent, scalar, elements);
    PipeBarrier<PIPE_V>();
    Adds(exponent, exponent, 1.0f, elements);
    Duplicate(scalar, 1.0f, elements);
    PipeBarrier<PIPE_V>();
    Div(sigmoid, scalar, exponent, elements);
    PipeBarrier<PIPE_V>();
    // Preserve the three FP16 roundings in sigmoid, SiLU and gate*up.
    Cast(sigmoid_half, sigmoid, RoundMode::CAST_RINT, elements);
    PipeBarrier<PIPE_V>();
    Mul(gate, gate, sigmoid_half, elements);
    PipeBarrier<PIPE_V>();
    Mul(gate, gate, up, elements);
    PipeBarrier<PIPE_V>();

    Cast(scalar, gate, RoundMode::CAST_NONE, elements);
    PipeBarrier<PIPE_V>();
    Abs(exponent, scalar, elements);
    PipeBarrier<PIPE_V>();
    // Use per-row reduction scratch slices so all rows' ReduceMax calls run without intra-loop PipeBarrier walls.
    for (uint32_t row = 0; row < rows; ++row) {
        ReduceMax(maxima[row * 8], exponent[row * kWidth], reduction[row * kFloatVector], kWidth, false);
    }
    PipeBarrier<PIPE_V>();
    // Eliminate 3x V_S/S_V scalar stalls (GetValue/SetValue) by broadcasting maxima->steps->exponent purely in Vector.
    {
        auto* maxPtr = reinterpret_cast<__ubuf__ float*>(maxima.GetPhyAddr());
        auto* stepPtr = reinterpret_cast<__ubuf__ float*>(steps.GetPhyAddr());
        auto* expPtr = reinterpret_cast<__ubuf__ float*>(exponent.GetPhyAddr());
        const uint16_t rowCount = static_cast<uint16_t>(rows);
        constexpr uint16_t kWidth16 = 512;
        constexpr uint16_t kLanes16 = 64;
        uint32_t oneLane = 1;
        __VEC_SCOPE__
        {
            auto all = MicroAPI::CreateMask<float>();
            auto one = MicroAPI::UpdateMask<float>(oneLane);
            MicroAPI::RegTensor<float> inv127;
            MicroAPI::Duplicate(inv127, 1.0f / 127.0f, all);
            for (uint16_t row = 0; row < rowCount; ++row) {
                MicroAPI::RegTensor<float> rowMax, stepVec;
                MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(rowMax, maxPtr + row * 8);
                MicroAPI::Mul(stepVec, rowMax, inv127, all);
                // Store each row's scale at 32B-aligned stride (row * 8 floats) to satisfy Kirin X90 UB store
                // alignment.
                MicroAPI::DataCopy(stepPtr + row * 8, stepVec, one);
                MicroAPI::Maxs(stepVec, stepVec, 1e-30f, all);
                for (uint16_t col = 0; col < kWidth16; col += kLanes16) {
                    MicroAPI::DataCopy(expPtr + row * kWidth16 + col, stepVec, all);
                }
            }
        }
    }
    PipeBarrier<PIPE_V>();
    // Divide by the stored FP32 scale before rounding to INT8.
    Div(scalar, scalar, exponent, elements);
    PipeBarrier<PIPE_V>();
    auto integers = exponent.ReinterpretCast<int16_t>();
    Cast(integers, scalar, RoundMode::CAST_RINT, elements);
    PipeBarrier<PIPE_V>();
    Cast(gate, integers, RoundMode::CAST_ROUND, elements);
    PipeBarrier<PIPE_V>();
    Cast(quantized, gate, RoundMode::CAST_TRUNC, elements);
    PipeBarrier<PIPE_V>();
    out = quantized;
    scale = steps;
}
