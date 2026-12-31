/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the CANN Open Software License Agreement Version 2.0.
 */

#ifndef CANN_LOCAL_LM_ENGINE_PIPELINE_MEGAKERNEL_STATE_TRANSPOSE_H
#define CANN_LOCAL_LM_ENGINE_PIPELINE_MEGAKERNEL_STATE_TRANSPOSE_H

#include "infra/status.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace cann_local_lm::engine {

/// Exact IEEE-754 round-to-nearest-even FP32 -> IEEE FP16 (binary16) conversion.
inline uint16_t Fp32ToFp16RoundNearestEven(float val) noexcept
{
    uint32_t bits = 0u;
    std::memcpy(&bits, &val, sizeof(bits));
    const uint32_t sign = (bits >> 16u) & 0x8000u;
    const uint32_t exp = (bits >> 23u) & 0xFFu;
    const uint32_t frac = bits & 0x7FFFFFu;

    if (exp == 0xFFu) {
        if (frac == 0u) {
            return static_cast<uint16_t>(sign | 0x7C00u); // Inf
        }
        uint16_t nan_payload = static_cast<uint16_t>(frac >> 13u);
        if (nan_payload == 0u) {
            nan_payload = 1u;
        }
        return static_cast<uint16_t>(sign | 0x7E00u | nan_payload); // qNaN
    }

    const int32_t unbiased = static_cast<int32_t>(exp) - 127;
    if (unbiased > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u); // Overflow -> Inf
    }
    if (unbiased < -24) {
        return static_cast<uint16_t>(sign); // Underflow -> +/-0
    }
    if (unbiased < -14) {
        const uint32_t mant = frac | 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(-1 - unbiased); // in [13, 23]
        const uint32_t half_mant = mant >> shift;
        const uint32_t rem_mask = (1u << shift) - 1u;
        const uint32_t rem = mant & rem_mask;
        const uint32_t half_bit = 1u << (shift - 1u);
        const uint32_t round_up = (rem > half_bit || (rem == half_bit && (half_mant & 1u) != 0u)) ? 1u : 0u;
        return static_cast<uint16_t>(sign | (half_mant + round_up));
    }

    const uint32_t h_exp = static_cast<uint32_t>(unbiased + 15);
    const uint32_t h_frac = frac >> 13u;
    const uint32_t rem = frac & 0x1FFFu;
    const uint32_t round_up = (rem > 0x1000u || (rem == 0x1000u && (h_frac & 1u) != 0u)) ? 1u : 0u;
    const uint32_t rounded = ((h_exp << 10u) | h_frac) + round_up;
    return static_cast<uint16_t>(sign | rounded);
}

/// Pack one GDN layer recurrent state from FP32 ND [heads, K=m, V=n] into
/// FP16 FRACTAL_ZN [heads, K1=m/16, V1=n/16, V0=16, K0=16] (m and n must be multiples of 16),
/// matching RunWyCubeFp16's Mmad(D[V,16], K^T[16,K]) + Fixpipe<CFG_NZ> layout.
inline Status TransposeGdnStateFp32NdToFp16FractalZn(const float* src_fp32, uint16_t* dst_fp16, size_t heads, size_t m,
                                                     size_t n) noexcept
{
    if (src_fp32 == nullptr || dst_fp16 == nullptr || heads == 0u || m == 0u || n == 0u || (m % 16u) != 0u ||
        (n % 16u) != 0u) {
        return Status::INVALID_ARGUMENT;
    }
    const size_t k1_cnt = m / 16u;
    const size_t v1_cnt = n / 16u;
    const size_t head_elems = m * n;

    for (size_t h = 0u; h < heads; ++h) {
        const float* head_src = src_fp32 + h * head_elems;
        uint16_t* head_dst = dst_fp16 + h * head_elems;
        for (size_t k1 = 0u; k1 < k1_cnt; ++k1) {
            const size_t k_base = k1 * 16u;
            for (size_t v1 = 0u; v1 < v1_cnt; ++v1) {
                const size_t v_base = v1 * 16u;
                uint16_t* block_dst = head_dst + (k1 * v1_cnt + v1) * 256u;
                uint16_t tile_kv[16][16];
                for (size_t k0 = 0u; k0 < 16u; ++k0) {
                    const float* row_src = head_src + (k_base + k0) * n + v_base;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                    for (size_t v0 = 0u; v0 < 16u; v0 += 4u) {
                        const float32x4_t vf = vld1q_f32(row_src + v0);
                        const float16x4_t vh = vcvt_f16_f32(vf);
                        vst1_u16(&tile_kv[k0][v0], vreinterpret_u16_f16(vh));
                    }
#else
                    for (size_t v0 = 0u; v0 < 16u; ++v0) {
                        tile_kv[k0][v0] = Fp32ToFp16RoundNearestEven(row_src[v0]);
                    }
#endif
                }
                for (size_t v0 = 0u; v0 < 16u; ++v0) {
                    uint16_t* row_dst = block_dst + v0 * 16u;
                    for (size_t k0 = 0u; k0 < 16u; ++k0) {
                        row_dst[k0] = tile_kv[k0][v0];
                    }
                }
            }
        }
    }
    return Status::SUCCESS;
}

} // namespace cann_local_lm::engine

#endif // CANN_LOCAL_LM_ENGINE_PIPELINE_MEGAKERNEL_STATE_TRANSPOSE_H
