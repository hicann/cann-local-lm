// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

struct Qwen4MoeRoutedQ3kTiling {
    uint32_t m_tokens;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t has_last_live_row;
    uint32_t has_shared;
    uint32_t gate_mode;        // 0 = W2_G16, 1 = W3_G16, 2 = W8_G32
    uint32_t down_mode;        // 0 = W2_G16, 1 = W3_G16
    uint32_t gate_super_shift; // 2 for super_k=256, 0 for super_k=64
    uint32_t down_super_shift; // 2 for super_k=256, 0 for super_k=64
    uint32_t ws_route_tokens_off;
    uint32_t ws_route_probs_off;
    uint32_t ws_acc_fp32_off;
    uint32_t ws_gate_up_off;
};

#define TILING_KEY_ROUTED_Q3K_W2W2 0
#define TILING_KEY_ROUTED_Q3K_W2W3 1
#define TILING_KEY_ROUTED_Q3K_W3W3 2
#define TILING_KEY_ROUTED_Q3K_W3W2 3
#define TILING_KEY_ROUTED_Q3K_W8W2 4
