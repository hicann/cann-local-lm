// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "w8a8_projection.h"

// Use the same MicroAPI or Reg namespace as the projection for the shared convolution.
namespace qwen4_narrow_conv_math {
namespace MicroAPI = w8a8::V;
}
#if defined(__has_include) && __has_include("qwen4_decode_qkv_conv_math.h")
#include "qwen4_decode_qkv_conv_math.h"
#else
#include "../../w4a8_qkv_conv1d_decode_local_lm/op_kernel/qwen4_decode_qkv_conv_math.h"
#endif

namespace decode_conv {
using AscendC::LocalTensor;
using AscendC::RoundMode;
namespace MicroAPI = w8a8::V;

constexpr uint32_t CONV_TILE_N = qwen4_narrow_conv_math::kTile;
constexpr uint32_t CHANNELS = 8192U;
constexpr uint32_t TAPS = 4U;
constexpr uint32_t SLOTS = 4U;
constexpr uint32_t PANEL = TAPS * CONV_TILE_N;
constexpr uint32_t STATE_ELEMS = CHANNELS * TAPS;
constexpr uint32_t LANES_F32 = 64U;
static_assert(CONV_TILE_N == 512U, "Gather indices expect 512 channels per tile");
static_assert(w8a8::kTileN == 128U, "Each vector holds one projection row");

constexpr MicroAPI::CastTrait CAST_F32_F16 = {
    MicroAPI::RegLayout::ZERO,
    MicroAPI::SatMode::SAT,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT,
};
constexpr MicroAPI::CastTrait CAST_F16_F32 = {
    MicroAPI::RegLayout::ZERO,
    MicroAPI::SatMode::SAT,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::CAST_NONE,
};

// Exact 0-ULP 2x-unrolled SiLU activation matching ActivateMicro instruction-for-instruction.
__simd_vf__ inline void ActivateMicro2xVF(__ubuf__ half* ptr, uint16_t chunks)
{
    auto all = MicroAPI::CreateMask<float>();
    auto allH = MicroAPI::CreateMask<half>();
    MicroAPI::RegTensor<float> ones;
    MicroAPI::Duplicate(ones, 1.0f, all);
    for (uint16_t j = 0U; j < chunks; j += 2U) {
        MicroAPI::RegTensor<half> xH0;
        MicroAPI::RegTensor<half> xH1;
        MicroAPI::RegTensor<half> sH0;
        MicroAPI::RegTensor<half> sH1;
        MicroAPI::RegTensor<half> yH0;
        MicroAPI::RegTensor<half> yH1;
        MicroAPI::RegTensor<float> xF0;
        MicroAPI::RegTensor<float> xF1;
        MicroAPI::RegTensor<float> d0;
        MicroAPI::RegTensor<float> d1;
        MicroAPI::RegTensor<float> sig0;
        MicroAPI::RegTensor<float> sig1;
        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(xH0, ptr + j * LANES_F32);
        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(xH1, ptr + (j + 1U) * LANES_F32);
        MicroAPI::Cast<float, half, CAST_F16_F32>(xF0, xH0, all);
        MicroAPI::Cast<float, half, CAST_F16_F32>(xF1, xH1, all);
        MicroAPI::Muls(d0, xF0, -1.0f, all);
        MicroAPI::Muls(d1, xF1, -1.0f, all);
        MicroAPI::Exp(d0, d0, all);
        MicroAPI::Exp(d1, d1, all);
        MicroAPI::Adds(d0, d0, 1.0f, all);
        MicroAPI::Adds(d1, d1, 1.0f, all);
        MicroAPI::Div(sig0, ones, d0, all);
        MicroAPI::Div(sig1, ones, d1, all);
        MicroAPI::Cast<half, float, CAST_F32_F16>(sH0, sig0, all);
        MicroAPI::Cast<half, float, CAST_F32_F16>(sH1, sig1, all);
        MicroAPI::Mul(yH0, xH0, sH0, allH);
        MicroAPI::Mul(yH1, xH1, sH1, allH);
        MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(ptr + j * LANES_F32, yH0, all);
        MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(ptr + (j + 1U) * LANES_F32, yH1, all);
    }
}

// Exact 0-ULP FP16 token-scale multiply + bias add for one 512-col convolution panel.
__simd_vf__ inline void ProjectPanel512VF(__ubuf__ half* src, __ubuf__ half* biases, __ubuf__ half* tokens,
                                          __ubuf__ half* out, uint16_t stride, uint16_t live)
{
    auto mask = MicroAPI::CreateMask<half>();
    MicroAPI::RegTensor<half> b0;
    MicroAPI::RegTensor<half> b1;
    MicroAPI::RegTensor<half> b2;
    MicroAPI::RegTensor<half> b3;
    MicroAPI::DataCopy(b0, biases + 0U);
    MicroAPI::DataCopy(b1, biases + 128U);
    MicroAPI::DataCopy(b2, biases + 256U);
    MicroAPI::DataCopy(b3, biases + 384U);
    for (uint16_t row = 0U; row < live; ++row) {
        MicroAPI::RegTensor<half> scale;
        MicroAPI::RegTensor<half> v0;
        MicroAPI::RegTensor<half> v1;
        MicroAPI::RegTensor<half> v2;
        MicroAPI::RegTensor<half> v3;
        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_BRC_B16>(scale, tokens + row);
        MicroAPI::DataCopy(v0, src + row * stride + 0U);
        MicroAPI::DataCopy(v1, src + row * stride + 128U);
        MicroAPI::DataCopy(v2, src + row * stride + 256U);
        MicroAPI::DataCopy(v3, src + row * stride + 384U);
        MicroAPI::Mul<half>(v0, v0, scale, mask);
        MicroAPI::Mul<half>(v1, v1, scale, mask);
        MicroAPI::Mul<half>(v2, v2, scale, mask);
        MicroAPI::Mul<half>(v3, v3, scale, mask);
        MicroAPI::Add<half>(v0, v0, b0, mask);
        MicroAPI::Add<half>(v1, v1, b1, mask);
        MicroAPI::Add<half>(v2, v2, b2, mask);
        MicroAPI::Add<half>(v3, v3, b3, mask);
        MicroAPI::DataCopy(out + row * CONV_TILE_N + 0U, v0, mask);
        MicroAPI::DataCopy(out + row * CONV_TILE_N + 128U, v1, mask);
        MicroAPI::DataCopy(out + row * CONV_TILE_N + 256U, v2, mask);
        MicroAPI::DataCopy(out + row * CONV_TILE_N + 384U, v3, mask);
    }
}

__simd_vf__ inline void CopyPanelHalfVF(__ubuf__ half* dst, __ubuf__ half* src)
{
    auto mask = MicroAPI::CreateMask<half>();
    for (uint16_t col = 0U; col < static_cast<uint16_t>(PANEL); col += 256U) {
        MicroAPI::RegTensor<half> v0;
        MicroAPI::RegTensor<half> v1;
        MicroAPI::DataCopy(v0, src + col);
        MicroAPI::DataCopy(v1, src + col + 128U);
        MicroAPI::DataCopy(dst + col, v0, mask);
        MicroAPI::DataCopy(dst + col + 128U, v1, mask);
    }
}

__aicore__ inline void ActivateMicro(LocalTensor<half> values, uint32_t count)
{
    auto* ptr = reinterpret_cast<__ubuf__ half*>(values.GetPhyAddr());
    const uint16_t chunks = static_cast<uint16_t>(count / LANES_F32);
    AscendC::VF_CALL<ActivateMicro2xVF>(ptr, chunks);
}

__aicore__ inline void BuildConvIndices(LocalTensor<uint32_t> unpackIdx, LocalTensor<uint32_t> packIdx)
{
    using namespace AscendC;
    auto* uDst = reinterpret_cast<__ubuf__ int32_t*>(unpackIdx.GetPhyAddr());
    auto* pDst = reinterpret_cast<__ubuf__ int32_t*>(packIdx.GetPhyAddr());
    for (uint32_t i = 0; i < LANES_F32; ++i) {
        uDst[i] = static_cast<int32_t>(i * 8U);
    }
    for (uint32_t c = 0; c < 16U; ++c) {
        const int32_t b = static_cast<int32_t>(c * 2U);
        pDst[c * 4U + 0U] = b;
        pDst[c * 4U + 1U] = b + 1024;
        pDst[c * 4U + 2U] = b + 2048;
        pDst[c * 4U + 3U] = b + 3072;
    }
    SetFlag<HardEvent::S_V>(EVENT_ID3);
    WaitFlag<HardEvent::S_V>(EVENT_ID3);
    __VEC_SCOPE__
    {
        auto all = MicroAPI::CreateMask<int32_t>();
        MicroAPI::RegTensor<int32_t> uBase;
        MicroAPI::RegTensor<int32_t> uCur;
        MicroAPI::RegTensor<int32_t> u1;
        MicroAPI::RegTensor<int32_t> u2;
        MicroAPI::RegTensor<int32_t> u3;
        MicroAPI::DataCopy(uBase, uDst);
        for (uint16_t k = 0; k < static_cast<uint16_t>(CONV_TILE_N / LANES_F32); ++k) {
            MicroAPI::Adds(uCur, uBase, static_cast<int32_t>(k * 512U), all);
            MicroAPI::Adds(u1, uCur, int32_t{2}, all);
            MicroAPI::Adds(u2, uCur, int32_t{4}, all);
            MicroAPI::Adds(u3, uCur, int32_t{6}, all);
            const uint32_t off = static_cast<uint32_t>(k) * LANES_F32;
            MicroAPI::DataCopy(uDst + 0U * CONV_TILE_N + off, uCur, all);
            MicroAPI::DataCopy(uDst + 1U * CONV_TILE_N + off, u1, all);
            MicroAPI::DataCopy(uDst + 2U * CONV_TILE_N + off, u2, all);
            MicroAPI::DataCopy(uDst + 3U * CONV_TILE_N + off, u3, all);
        }
        MicroAPI::RegTensor<int32_t> pCur;
        MicroAPI::DataCopy(pCur, pDst);
        for (uint16_t k = 1; k < static_cast<uint16_t>(PANEL / LANES_F32); ++k) {
            MicroAPI::Adds(pCur, pCur, int32_t{32}, all);
            MicroAPI::DataCopy(pDst + static_cast<uint32_t>(k) * LANES_F32, pCur, all);
        }
    }
    PipeBarrier<PIPE_V>();
}

} // namespace decode_conv
