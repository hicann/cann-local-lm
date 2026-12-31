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
#include "hiai_foundation/hiai_options.h"                       // HiAI_OmType / HiAI_DeviceMemoryReusePlan
#include "neural_network_runtime/neural_network_runtime_type.h" // OH_NN_ReturnCode / OH_NNExecutor

#include <cstdint>
#include <mutex>
#include <unordered_map>

#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
std::mutex g_cache_status_mtx;
std::unordered_map<const NN_Tensor*, uint8_t> g_cache_status;

struct StubCompPolicy {
    std::vector<HiAI_ExecuteDevice> devices;
    HiAI_FallbackMode fallback = HIAI_FALLBACK_ENABLED;
};
std::mutex g_policy_mtx;
std::unordered_map<const OH_NNCompilation*, StubCompPolicy> g_comp_policies;

bool StubEnvEnabled(const char* key)
{
    const char* v = std::getenv(key);
    return v != nullptr && std::strcmp(v, "1") == 0;
}
} // namespace

// HMS_* 签名来自 hiai_ndk_executor.cpp / hiai_tensor_inner.h
extern "C" {

OH_NN_ReturnCode HMS_HiAIExecutor_GetModelID(OH_NNExecutor* executor, uint32_t* modelId)
{
    (void)executor;
    if (modelId)
        *modelId = 1;
    return OH_NN_SUCCESS;
}

OH_NN_ReturnCode HMS_HiAITensor_SetCacheStatus(NN_Tensor* tensor, uint8_t cacheStatus)
{
    if (!tensor)
        return OH_NN_INVALID_PARAMETER;
    std::lock_guard<std::mutex> lk(g_cache_status_mtx);
    if (cacheStatus == 0u) {
        g_cache_status.erase(tensor);
    } else {
        g_cache_status[tensor] = cacheStatus;
    }
    return OH_NN_SUCCESS;
}

OH_NN_ReturnCode HMS_HiAITensor_GetCacheStatus(NN_Tensor* tensor, uint8_t* cacheStatus)
{
    if (!tensor || !cacheStatus)
        return OH_NN_INVALID_PARAMETER;
    std::lock_guard<std::mutex> lk(g_cache_status_mtx);
    const auto it = g_cache_status.find(tensor);
    *cacheStatus = (it != g_cache_status.end()) ? it->second : 0u;
    return OH_NN_SUCCESS;
}

OH_NN_ReturnCode HMS_HiAIOptions_SetAsyncModeEnable(OH_NNCompilation* compilation, bool isEnable)
{
    (void)isEnable;
    return compilation ? OH_NN_SUCCESS : OH_NN_INVALID_PARAMETER;
}

OH_NN_ReturnCode HMS_HiAIOptions_SetBandMode(OH_NNCompilation* compilation, HiAI_BandMode bandMode)
{
    (void)bandMode;
    return compilation ? OH_NN_SUCCESS : OH_NN_INVALID_PARAMETER;
}

OH_NN_ReturnCode HMS_HiAIOptions_SetModelCacheStrategy(OH_NNCompilation* compilation, int strategy)
{
    (void)strategy;
    return compilation ? OH_NN_SUCCESS : OH_NN_INVALID_PARAMETER;
}

OH_NN_ReturnCode HMS_HiAIOptions_SetDeviceMemoryReusePlan(OH_NNCompilation* compilation,
                                                          HiAI_DeviceMemoryReusePlan deviceMemoryReusePlan)
{
    (void)deviceMemoryReusePlan;
    return compilation ? OH_NN_SUCCESS : OH_NN_INVALID_PARAMETER;
}

OH_NN_ReturnCode HMS_HiAIOptions_SetOmOptions(OH_NNCompilation* compilation, HiAI_OmType type, const char* outputDir)
{
    (void)type;
    return (compilation && outputDir && outputDir[0] != '\0') ? OH_NN_SUCCESS : OH_NN_INVALID_PARAMETER;
}

OH_NN_ReturnCode HMS_HiAIOptions_SetOmAttr(OH_NNCompilation* compilation, const char* key, const char* value)
{
    return (compilation && key && key[0] != '\0' && value && value[0] != '\0') ? OH_NN_SUCCESS :
                                                                                 OH_NN_INVALID_PARAMETER;
}

OH_NN_ReturnCode HMS_HiAIOptions_SetModelDeviceOrder(OH_NNCompilation* compilation, HiAI_ExecuteDevice* executeDevices,
                                                     size_t deviceCount)
{
    if (!compilation || !executeDevices || deviceCount == 0u) {
        return OH_NN_INVALID_PARAMETER;
    }
    std::lock_guard<std::mutex> lk(g_policy_mtx);
    auto& pol = g_comp_policies[compilation];
    pol.devices.assign(executeDevices, executeDevices + deviceCount);
    if (StubEnvEnabled("STUB_CORRUPT_NPU_READBACK")) {
        pol.devices[0] = HIAI_EXECUTE_DEVICE_CPU;
    }
    return OH_NN_SUCCESS;
}

size_t HMS_HiAIOptions_GetModelDeviceCount(const OH_NNCompilation* compilation)
{
    if (!compilation) {
        return 0u;
    }
    std::lock_guard<std::mutex> lk(g_policy_mtx);
    const auto it = g_comp_policies.find(compilation);
    return it == g_comp_policies.end() ? 0u : it->second.devices.size();
}

HiAI_ExecuteDevice* HMS_HiAIOptions_GetModelDeviceOrder(const OH_NNCompilation* compilation)
{
    if (!compilation) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(g_policy_mtx);
    auto it = g_comp_policies.find(compilation);
    if (it == g_comp_policies.end() || it->second.devices.empty()) {
        return nullptr;
    }
    return it->second.devices.data();
}

OH_NN_ReturnCode HMS_HiAIOptions_SetFallbackMode(OH_NNCompilation* compilation, HiAI_FallbackMode fallbackMode)
{
    if (!compilation) {
        return OH_NN_INVALID_PARAMETER;
    }
    std::lock_guard<std::mutex> lk(g_policy_mtx);
    g_comp_policies[compilation].fallback = StubEnvEnabled("STUB_CORRUPT_NPU_READBACK") ? HIAI_FALLBACK_ENABLED :
                                                                                          fallbackMode;
    return OH_NN_SUCCESS;
}

HiAI_FallbackMode HMS_HiAIOptions_GetFallbackMode(const OH_NNCompilation* compilation)
{
    if (!compilation) {
        return HIAI_FALLBACK_ENABLED;
    }
    std::lock_guard<std::mutex> lk(g_policy_mtx);
    const auto it = g_comp_policies.find(compilation);
    return it == g_comp_policies.end() ? HIAI_FALLBACK_ENABLED : it->second.fallback;
}

OH_NN_ReturnCode HMS_HiAIExecutor_InitWeights(OH_NNExecutor* executor, const char* weightDir)
{
    return (executor && weightDir && weightDir[0] != '\0') ? OH_NN_SUCCESS : OH_NN_INVALID_PARAMETER;
}

OH_NN_ReturnCode HMS_HiAIExecutor_DeinitWeights(OH_NNExecutor* executor)
{
    return executor ? OH_NN_SUCCESS : OH_NN_INVALID_PARAMETER;
}

} // extern "C"
