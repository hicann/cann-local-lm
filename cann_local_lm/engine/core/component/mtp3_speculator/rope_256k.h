// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace cann_local_lm::engine {

/// On-demand FP16 round-to-nearest-even (RNE) RoPE row generator for Qwen4-style 64-dim partial rotary
/// attention (`[cos_0..31, cos_0..31, sin_0..31, sin_0..31]` = 128 FP16 values = 256 B/row).
/// Eliminates the 64 MiB host RAM `rotary.bin` table while matching `qsa_layer_graph.py::rope_values`.
class OnDemandRope {
public:
    static constexpr double kDefaultRopeTheta = 10000000.0;
    static constexpr uint32_t kRotaryDim = 64u;
    static constexpr uint32_t kHalfRotaryDim = kRotaryDim / 2u;
    static constexpr uint32_t kRowWidth = kRotaryDim * 2u;
    static constexpr std::size_t kRowBytes = kRowWidth * sizeof(uint16_t);

    explicit OnDemandRope(double rope_theta = kDefaultRopeTheta) noexcept : rope_theta_(rope_theta)
    {
        const float theta_f32 = static_cast<float>(rope_theta_);
        for (uint32_t j = 0; j < kHalfRotaryDim; ++j) {
            const float exponent = -static_cast<float>(2u * j) / static_cast<float>(kRotaryDim);
            inv_freq_[j] = std::pow(theta_f32, exponent);
        }
    }

    double RopeTheta() const noexcept { return rope_theta_; }
    const std::array<float, kHalfRotaryDim>& InvFreq() const noexcept { return inv_freq_; }

    static uint16_t FloatToFp16Rne(float value) noexcept;
    void ComputeRow(uint32_t pos, uint16_t* out_row) const noexcept;

    inline void ComputeRange(uint32_t start_pos, uint32_t count, uint16_t* out) const noexcept
    {
        for (uint32_t i = 0; i < count; ++i) {
            ComputeRow(start_pos + i, out + static_cast<std::size_t>(i) * kRowWidth);
        }
    }

private:
    double rope_theta_;
    std::array<float, kHalfRotaryDim> inv_freq_{};
};

} // namespace cann_local_lm::engine
