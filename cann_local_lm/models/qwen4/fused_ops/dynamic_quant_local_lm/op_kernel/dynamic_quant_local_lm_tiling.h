// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef CANN_LOCAL_LM_QWEN4_DYNAMIC_QUANT_LOCAL_LM_TILING_H
#define CANN_LOCAL_LM_QWEN4_DYNAMIC_QUANT_LOCAL_LM_TILING_H

#include <cstdint>

namespace NsDynamicQuantLocalLM {
constexpr uint32_t HIDDEN_WIDTH = 2048;
constexpr uint32_t ATTENTION_WIDTH = 4096;
} // namespace NsDynamicQuantLocalLM

struct DynamicQuantLocalLMTilingData {
    uint32_t width;
    uint32_t rows;
};
#endif
