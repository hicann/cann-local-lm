// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

/**
 * Copyright (c) 2025. All rights reserved.
 *
 * @file tests/stub_ndk/stub_hiai_foundation.cpp
 * @brief Host stub of libhiai_foundation.so — minimal:just loadable
 *        (NDKProxy 要 nncore+hiai 两个 .so 都 Init 成功才 initialized_=true)。
 *        导出 HMS_HiAIExecutor_GetModelID(hiai_ndk_executor.cpp 用到)。
 *        其余 HMS_* 未在模型生命周期路径调用,无需桩;后续若 build/test 暴露缺口再补。
 */
#include "neural_network_runtime/neural_network_runtime_type.h" // OH_NN_ReturnCode / OH_NNExecutor

// HMS_* 签名来自 hiai_ndk_executor.cpp 的 extern "C" 声明
extern "C" {

OH_NN_ReturnCode HMS_HiAIExecutor_GetModelID(OH_NNExecutor* executor, uint32_t* modelId)
{
    (void)executor;
    if (modelId)
        *modelId = 1;
    return OH_NN_SUCCESS;
}

} // extern "C"
