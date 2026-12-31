/**
 * Copyright (c) 2024-2024 Huawei Technologies Co., Ltd. All rights reserved.
 */

#include "model_manager/general_model_manager/ndk/hiai_ndk/hiai_ndk_options.h"

#include "infra/assertion.h"
#include "model_manager/general_model_manager/ndk/hiai_ndk/ndk_proxy.h"

namespace hiai {
Status HIAI_NDK_HiAIOptions_SetBandMode(OH_NNCompilation* nnCompilation, HiAI_BandMode bandMode)
{
    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto setBandModeFunc = reinterpret_cast<decltype(HMS_HiAIOptions_SetBandMode)*>(
        NDKProxy::GetSymbol("HMS_HiAIOptions_SetBandMode"));
    if ((setBandModeFunc) == nullptr) {
        CANN_LLM_LOGE("setBandModeFuncnull, return FAIL.");
        return hiai::FAILURE;
    }

    OH_NN_ReturnCode retCode = setBandModeFunc(nnCompilation, bandMode);
    return retCode == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

Status HIAI_NDK_HiAIOptions_SetModelCacheStrategy(OH_NNCompilation* nnCompilation,
                                                  HiAI_ModelCacheStrategy modelCacheStrategy)
{
    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto setModelCacheStrategyFunc = reinterpret_cast<decltype(HMS_HiAIOptions_SetModelCacheStrategy)*>(
        NDKProxy::GetSymbol("HMS_HiAIOptions_SetModelCacheStrategy"));
    // 这里处理DDK和ROM版本不兼容的问题
    if ((setModelCacheStrategyFunc) == nullptr) {
        CANN_LLM_LOGE("setModelCacheStrategyFuncnull, return FAIL.");
        return SUCCESS;
    }

    OH_NN_ReturnCode retCode = setModelCacheStrategyFunc(nnCompilation, modelCacheStrategy);
    return retCode == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

Status HIAI_NDK_HiAIOptions_SetAsyncModeEnable(OH_NNCompilation* nnCompilation, bool isEnable)
{
    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto setAsyncModeEnableFunc = reinterpret_cast<decltype(HMS_HiAIOptions_SetAsyncModeEnable)*>(
        NDKProxy::GetSymbol("HMS_HiAIOptions_SetAsyncModeEnable"));
    if ((setAsyncModeEnableFunc) == nullptr) {
        CANN_LLM_LOGE("setAsyncModeEnableFuncnull, return FAIL.");
        return hiai::FAILURE;
    }

    OH_NN_ReturnCode retCode = setAsyncModeEnableFunc(nnCompilation, isEnable);
    return retCode == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

Status HIAI_NDK_HiAIOptions_TrySetAsyncModeEnable(OH_NNCompilation* nnCompilation, bool isEnable)
{
    if (nnCompilation == nullptr) {
        return INVALID_PARAM;
    }
    auto setAsyncModeEnableFunc = reinterpret_cast<decltype(HMS_HiAIOptions_SetAsyncModeEnable)*>(
        NDKProxy::GetSymbol("HMS_HiAIOptions_SetAsyncModeEnable"));
    if (setAsyncModeEnableFunc == nullptr) {
        return UNSUPPORTED;
    }
    const OH_NN_ReturnCode retCode = setAsyncModeEnableFunc(nnCompilation, isEnable);
    return retCode == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

Status HIAI_NDK_HiAIOptions_SetShareWeightsModelId(OH_NNCompilation* nnCompilation, uint32_t srcModelId)
{
    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto setShareWeightsModelIdFunc = reinterpret_cast<decltype(HMS_HiAIOptions_SetShareWeightsModelId)*>(
        NDKProxy::GetSymbol("HMS_HiAIOptions_SetShareWeightsModelId"));
    if ((setShareWeightsModelIdFunc) == nullptr) {
        CANN_LLM_LOGE("setShareWeightsModelIdFuncnull, return FAIL.");
        return hiai::FAILURE;
    }

    OH_NN_ReturnCode retCode = setShareWeightsModelIdFunc(nnCompilation, srcModelId);
    return retCode == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

Status HIAI_NDK_HiAIOptions_SetDeviceMemoryReusePlan(OH_NNCompilation* nnCompilation,
                                                     HiAI_DeviceMemoryReusePlan deviceMemoryReusePlan)
{
    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto setReusePlanFunc = reinterpret_cast<decltype(HMS_HiAIOptions_SetDeviceMemoryReusePlan)*>(
        NDKProxy::GetSymbol("HMS_HiAIOptions_SetDeviceMemoryReusePlan"));
    if (setReusePlanFunc == nullptr) {
        CANN_LLM_LOGE("setReusePlanFunc null, return FAIL.");
        return hiai::FAILURE;
    }

    OH_NN_ReturnCode retCode = setReusePlanFunc(nnCompilation, deviceMemoryReusePlan);
    return retCode == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

Status HIAI_NDK_HiAIOptions_SetOmOptions(OH_NNCompilation* nnCompilation, HiAI_OmType type, const char* outputDir)
{
    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto setOmOptionsFunc = reinterpret_cast<decltype(HMS_HiAIOptions_SetOmOptions)*>(
        NDKProxy::GetSymbol("HMS_HiAIOptions_SetOmOptions"));
    if (setOmOptionsFunc == nullptr) {
        CANN_LLM_LOGW("setOmOptionsFunc null, OM options unsupported on this runtime.");
        return hiai::FAILURE;
    }

    OH_NN_ReturnCode retCode = setOmOptionsFunc(nnCompilation, type, outputDir);
    return retCode == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

Status HIAI_NDK_HiAIOptions_SetOmAttr(OH_NNCompilation* nnCompilation, const char* key, const char* value)
{
    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto setOmAttrFunc = reinterpret_cast<decltype(HMS_HiAIOptions_SetOmAttr)*>(
        NDKProxy::GetSymbol("HMS_HiAIOptions_SetOmAttr"));
    if (setOmAttrFunc == nullptr) {
        CANN_LLM_LOGW("setOmAttrFunc null, OM attributes unsupported on this runtime.");
        return hiai::FAILURE;
    }

    OH_NN_ReturnCode retCode = setOmAttrFunc(nnCompilation, key, value);
    return retCode == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

Status HIAI_NDK_HiAIOptions_SetModelDeviceOrder(OH_NNCompilation* nnCompilation, HiAI_ExecuteDevice* executeDevices,
                                                size_t deviceCount)
{
    auto fn = reinterpret_cast<decltype(HMS_HiAIOptions_SetModelDeviceOrder)*>(
        NDKProxy::GetSymbol("HMS_HiAIOptions_SetModelDeviceOrder"));
    if (fn == nullptr) {
        return hiai::UNSUPPORTED;
    }
    OH_NN_ReturnCode retCode = fn(nnCompilation, executeDevices, deviceCount);
    return retCode == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

HiAI_ExecuteDevice* HIAI_NDK_HiAIOptions_GetModelDeviceOrder(const OH_NNCompilation* nnCompilation)
{
    auto fn = reinterpret_cast<decltype(HMS_HiAIOptions_GetModelDeviceOrder)*>(
        NDKProxy::GetSymbol("HMS_HiAIOptions_GetModelDeviceOrder"));
    return fn == nullptr ? nullptr : fn(nnCompilation);
}

size_t HIAI_NDK_HiAIOptions_GetModelDeviceCount(const OH_NNCompilation* nnCompilation)
{
    auto fn = reinterpret_cast<decltype(HMS_HiAIOptions_GetModelDeviceCount)*>(
        NDKProxy::GetSymbol("HMS_HiAIOptions_GetModelDeviceCount"));
    return fn == nullptr ? 0u : fn(nnCompilation);
}

Status HIAI_NDK_HiAIOptions_SetFallbackMode(OH_NNCompilation* nnCompilation, HiAI_FallbackMode fallbackMode)
{
    auto fn = reinterpret_cast<decltype(HMS_HiAIOptions_SetFallbackMode)*>(
        NDKProxy::GetSymbol("HMS_HiAIOptions_SetFallbackMode"));
    if (fn == nullptr) {
        return hiai::UNSUPPORTED;
    }
    OH_NN_ReturnCode retCode = fn(nnCompilation, fallbackMode);
    return retCode == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

HiAI_FallbackMode HIAI_NDK_HiAIOptions_GetFallbackMode(const OH_NNCompilation* nnCompilation)
{
    auto fn = reinterpret_cast<decltype(HMS_HiAIOptions_GetFallbackMode)*>(
        NDKProxy::GetSymbol("HMS_HiAIOptions_GetFallbackMode"));
    return fn == nullptr ? HIAI_FALLBACK_ENABLED : fn(nnCompilation);
}

Status HIAI_NDK_HiAIOptions_ConfigureNpuOnlyPolicy(OH_NNCompilation* nnCompilation, bool strict)
{
    if (nnCompilation == nullptr) {
        return hiai::INVALID_PARAM;
    }
    auto setOrder = reinterpret_cast<decltype(HMS_HiAIOptions_SetModelDeviceOrder)*>(
        NDKProxy::GetSymbol("HMS_HiAIOptions_SetModelDeviceOrder"));
    auto getOrder = reinterpret_cast<decltype(HMS_HiAIOptions_GetModelDeviceOrder)*>(
        NDKProxy::GetSymbol("HMS_HiAIOptions_GetModelDeviceOrder"));
    auto getCount = reinterpret_cast<decltype(HMS_HiAIOptions_GetModelDeviceCount)*>(
        NDKProxy::GetSymbol("HMS_HiAIOptions_GetModelDeviceCount"));
    auto setFallback = reinterpret_cast<decltype(HMS_HiAIOptions_SetFallbackMode)*>(
        NDKProxy::GetSymbol("HMS_HiAIOptions_SetFallbackMode"));
    auto getFallback = reinterpret_cast<decltype(HMS_HiAIOptions_GetFallbackMode)*>(
        NDKProxy::GetSymbol("HMS_HiAIOptions_GetFallbackMode"));

    if (setOrder == nullptr || getOrder == nullptr || getCount == nullptr || setFallback == nullptr ||
        getFallback == nullptr) {
        if (strict) {
            CANN_LLM_LOGE("hiai.options: NPU-only policy symbols unavailable under strict mode.");
            return hiai::FAILURE;
        }
        CANN_LLM_LOGW("hiai.options: NPU-only policy symbols unavailable on this runtime, continuing defensively.");
        return hiai::SUCCESS;
    }

    HiAI_ExecuteDevice npu = HIAI_EXECUTE_DEVICE_NPU;
    if (setOrder(nnCompilation, &npu, 1u) != OH_NN_SUCCESS) {
        CANN_LLM_LOGE("hiai.options: HMS_HiAIOptions_SetModelDeviceOrder(NPU) failed.");
        return strict ? hiai::FAILURE : hiai::SUCCESS;
    }
    if (setFallback(nnCompilation, HIAI_FALLBACK_DISABLED) != OH_NN_SUCCESS) {
        CANN_LLM_LOGE("hiai.options: HMS_HiAIOptions_SetFallbackMode(DISABLED) failed.");
        return strict ? hiai::FAILURE : hiai::SUCCESS;
    }

    const size_t rbCount = getCount(nnCompilation);
    const HiAI_ExecuteDevice* rbOrder = getOrder(nnCompilation);
    const HiAI_FallbackMode rbFallback = getFallback(nnCompilation);
    const bool ok = (rbCount == 1u && rbOrder != nullptr && rbOrder[0] == HIAI_EXECUTE_DEVICE_NPU &&
                     rbFallback == HIAI_FALLBACK_DISABLED);
    if (!ok) {
        CANN_LLM_LOGE("hiai.options: NPU-only policy readback mismatch (count=%zu, device=%d, fallback=%d).", rbCount,
                      (rbOrder != nullptr && rbCount > 0u) ? static_cast<int>(rbOrder[0]) : -1,
                      static_cast<int>(rbFallback));
        return strict ? hiai::FAILURE : hiai::SUCCESS;
    }
    CANN_LLM_LOGI("hiai.options: NPU-only device policy verified (count=%zu, device=NPU, fallback=DISABLED).", rbCount);
    return hiai::SUCCESS;
}

} // namespace hiai
