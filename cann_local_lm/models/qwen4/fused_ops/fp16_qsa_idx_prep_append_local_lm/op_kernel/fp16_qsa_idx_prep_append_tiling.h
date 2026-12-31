// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef FP16_QSA_IDX_PREP_APPEND_TILING_H_
#define FP16_QSA_IDX_PREP_APPEND_TILING_H_

#include <cstdint>

struct Fp16QsaIdxPrepAppendTiling {
    uint32_t m;
    uint32_t groups;
    float eps;
    uint32_t pad0;
};

static_assert(sizeof(Fp16QsaIdxPrepAppendTiling) % 8U == 0U, "Fp16QsaIdxPrepAppendTiling must be 8-byte aligned");

#endif // FP16_QSA_IDX_PREP_APPEND_TILING_H_
