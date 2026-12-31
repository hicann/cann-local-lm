// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

struct Qwen4MoeQ3kTiling {
    uint32_t rows;
    uint32_t experts;
    uint32_t gate_mode;        // 0 = W2_G16 (Q2_0/Q2_K), 1 = W3_G16 (Q3_K), 2 = W8_G32 (Q5_K)
    uint32_t down_mode;        // 0 = W2_G16 (Q2_0/Q2_K), 1 = W3_G16 (Q3_K)
    uint32_t gate_super_shift; // 2 for super_k=256 (Q2_K/Q3_K/Q5_K), 0 for super_k=64 (Q2_0)
    uint32_t down_super_shift; // 2 for super_k=256 (Q2_K/Q3_K), 0 for super_k=64 (Q2_0)
};

// Dedicated TILING_KEY per (gate_mode, down_mode) to eliminate hot-loop branching (P66).
#define TILING_KEY_Q3K_W2W2 0
#define TILING_KEY_Q3K_W2W3 1
#define TILING_KEY_Q3K_W3W3 2
#define TILING_KEY_Q3K_W3W2 3
#define TILING_KEY_Q3K_W8W2 4

constexpr uint64_t kTilingKeyW2W2 = TILING_KEY_Q3K_W2W2;
constexpr uint64_t kTilingKeyW2W3 = TILING_KEY_Q3K_W2W3;
constexpr uint64_t kTilingKeyW3W3 = TILING_KEY_Q3K_W3W3;
constexpr uint64_t kTilingKeyW3W2 = TILING_KEY_Q3K_W3W2;
constexpr uint64_t kTilingKeyW8W2 = TILING_KEY_Q3K_W8W2;
