// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once
#include <stdint.h>

struct Qwen4MegaVerifyS4Tiling {
    uint32_t maxTokens;
    uint32_t modeFlags;
};
static_assert(sizeof(Qwen4MegaVerifyS4Tiling) % 8U == 0U, "8-byte aligned");
