/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the CANN Open Software License Agreement Version 2.0.
 */

#include "pipeline/megakernel_state_transpose.h"
#include "pipeline/qwen4_mega_contract.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

using namespace cann_local_lm::engine;

namespace {

uint16_t RefFp32ToFp16(float x)
{
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16u) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((u >> 23u) & 0xFFu) - 127;
    const uint32_t mant = u & 0x7FFFFFu;
    if (exp == 128) {
        return mant == 0u ? static_cast<uint16_t>(sign | 0x7C00u) :
                            static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13u) | 1u);
    }
    if (exp > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp < -24) {
        return static_cast<uint16_t>(sign);
    }
    if (exp < -14) {
        const uint32_t full = mant | 0x800000u;
        const uint32_t sh = static_cast<uint32_t>(-1 - exp);
        const uint32_t q = full >> sh;
        const uint32_t r = full & ((1u << sh) - 1u);
        const uint32_t half = 1u << (sh - 1u);
        const uint32_t inc = (r > half || (r == half && (q & 1u) != 0u)) ? 1u : 0u;
        return static_cast<uint16_t>(sign | (q + inc));
    }
    const uint32_t q = mant >> 13u;
    const uint32_t r = mant & 0x1FFFu;
    const uint32_t inc = (r > 0x1000u || (r == 0x1000u && (q & 1u) != 0u)) ? 1u : 0u;
    return static_cast<uint16_t>(sign | (((static_cast<uint32_t>(exp + 15) << 10u) | q) + inc));
}

bool TestContractLayout()
{
    static_assert(sizeof(qwen4_mega::MegaCmdHeader) == 256u, "MegaCmdHeader size");
    static_assert(sizeof(qwen4_mega::LayerOffsetDesc) == 256u, "LayerOffsetDesc size");
    static_assert(sizeof(qwen4_mega::LmHeadDesc) == 256u, "LmHeadDesc size");
    static_assert(sizeof(qwen4_mega::PleDesc) == 256u, "PleDesc size");
    static_assert(qwen4_mega::kStateTotalBytes == 160ULL * 1048576ULL, "state_gm 160 MiB");
    static_assert(qwen4_mega::kYOutTotalBytes == 81920ULL, "y_out 80 KiB");
    static_assert(qwen4_mega::kCmdInt32Count == 4096U, "cmd 16 KiB");
    return true;
}

bool TestFp32ToFp16EdgeCases()
{
    struct Case {
        float in;
        uint16_t expect;
    };
    const Case cases[] = {
        {0.0f, 0x0000u},
        {-0.0f, 0x8000u},
        {1.0f, 0x3C00u},
        {-2.0f, 0xC000u},
        {0.5f, 0x3800u},
        {65504.0f, 0x7BFFu},
        {65520.0f, 0x7C00u},
        {-65520.0f, 0xFC00u},
        {std::ldexp(1.0f, -24), 0x0001u},                                // min positive subnormal
        {std::ldexp(1.0f, -25), 0x0000u},                                // tie to even -> 0
        {1.0f + std::ldexp(1.0f, -11), 0x3C00u},                         // tie to even -> 1.0
        {1.0f + std::ldexp(1.0f, -10) + std::ldexp(1.0f, -11), 0x3C02u}, // tie to even -> 1.0 + 2^-9
        {std::numeric_limits<float>::infinity(), 0x7C00u},
        {-std::numeric_limits<float>::infinity(), 0xFC00u},
    };
    for (const auto& c : cases) {
        const uint16_t got = Fp32ToFp16RoundNearestEven(c.in);
        if (got != c.expect) {
            std::fprintf(stderr, "FAIL Fp32ToFp16(%g): got=0x%04x expect=0x%04x\n", c.in, got, c.expect);
            return false;
        }
    }
    const uint16_t nan_h = Fp32ToFp16RoundNearestEven(std::numeric_limits<float>::quiet_NaN());
    if ((nan_h & 0x7C00u) != 0x7C00u || (nan_h & 0x03FFu) == 0u) {
        std::fprintf(stderr, "FAIL Fp32ToFp16(NaN): got=0x%04x\n", nan_h);
        return false;
    }
    return true;
}

bool TestGdnTransposeFullLayer()
{
    constexpr size_t kHeads = 32u;
    constexpr size_t kM = 128u;
    constexpr size_t kN = 128u;
    constexpr size_t kTotal = kHeads * kM * kN;

    std::vector<float> src(kTotal);
    for (size_t h = 0u; h < kHeads; ++h) {
        for (size_t r = 0u; r < kM; ++r) {
            for (size_t c = 0u; c < kN; ++c) {
                const size_t idx = (h * kM + r) * kN + c;
                const float sign = ((idx & 1u) != 0u) ? -1.0f : 1.0f;
                src[idx] = sign * (0.001f * static_cast<float>((h * 131u + r * 17u + c * 7u) % 4093u) - 0.5f);
            }
        }
    }

    std::vector<uint16_t> dst(kTotal, 0xBEEFu);
    if (!TransposeGdnStateFp32NdToFp16FractalZn(src.data(), dst.data(), kHeads, kM, kN).ok()) {
        std::fprintf(stderr, "FAIL TransposeGdnStateFp32NdToFp16FractalZn returned error\n");
        return false;
    }

    // Invalid argument guards
    if (TransposeGdnStateFp32NdToFp16FractalZn(nullptr, dst.data(), kHeads, kM, kN).ok() ||
        TransposeGdnStateFp32NdToFp16FractalZn(src.data(), dst.data(), kHeads, 15u, kN).ok() ||
        TransposeGdnStateFp32NdToFp16FractalZn(src.data(), dst.data(), kHeads, kM, 17u).ok() ||
        TransposeGdnStateFp32NdToFp16FractalZn(src.data(), dst.data(), 0u, kM, kN).ok()) {
        std::fprintf(stderr, "FAIL invalid arg check\n");
        return false;
    }

    // Verify every single one of 524,288 elements is 100% bit-exact in FRACTAL_ZN [H, N1, M1, 16, 16]
    const size_t m1_cnt = kM / 16u;
    const size_t n1_cnt = kN / 16u;
    size_t diffs = 0u;
    for (size_t h = 0u; h < kHeads; ++h) {
        for (size_t r = 0u; r < kM; ++r) {
            const size_t m1 = r / 16u;
            const size_t m0 = r % 16u;
            for (size_t c = 0u; c < kN; ++c) {
                const size_t n1 = c / 16u;
                const size_t n0 = c % 16u;
                const size_t src_idx = (h * kM + r) * kN + c;
                const size_t dst_idx = (((h * n1_cnt + n1) * m1_cnt + m1) * 16u + m0) * 16u + n0;
                const uint16_t expect = RefFp32ToFp16(src[src_idx]);
                if (dst[dst_idx] != expect) {
                    if (diffs < 5u) {
                        std::fprintf(stderr, "FAIL h=%zu r=%zu c=%zu got=0x%04x expect=0x%04x\n", h, r, c, dst[dst_idx],
                                     expect);
                    }
                    ++diffs;
                }
            }
        }
    }
    if (diffs != 0u) {
        std::fprintf(stderr, "FAIL total bit diffs = %zu / %zu\n", diffs, kTotal);
        return false;
    }
    std::printf("PASS test_megakernel_verify_runner: contract=OK, fp16_edges=15/15, gdn_fractal_zn=%zu/%zu bit-exact\n",
                kTotal, kTotal);
    return true;
}

} // namespace

int main()
{
    if (!TestContractLayout() || !TestFp32ToFp16EdgeCases() || !TestGdnTransposeFullLayer()) {
        return 1;
    }
    return 0;
}
