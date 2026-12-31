// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef W4A8_QSA_KV_NORM_ROPE_APPEND_TILING_H_
#define W4A8_QSA_KV_NORM_ROPE_APPEND_TILING_H_

#include <cstdint>

struct W4a8QsaKvNormRopeAppendTiling {
    uint32_t m;
    float eps;
    uint32_t capacity;
    uint32_t pad1;
};

static_assert(sizeof(W4a8QsaKvNormRopeAppendTiling) % 8U == 0U, "W4a8QsaKvNormRopeAppendTiling must be 8-byte aligned");

#endif // W4A8_QSA_KV_NORM_ROPE_APPEND_TILING_H_
