/**
 * Copyright 2024-2024 Huawei Technologies Co., Ltd
 */

#include "model_manager/general_model_manager/ndk/hiai_ndk/hiai_ndk_tensor.h"
#include "model_manager/general_model_manager/ndk/hiai_ndk/hiai_ndk_nncore.h"

#include "infra/assertion.h"
#include "model_manager/general_model_manager/ndk/hiai_ndk/ndk_proxy.h"

namespace hiai {
Status HIAI_NDK_HiAITensor_SetCacheStatus(NN_Tensor* tensor, uint8_t cacheStatus)
{
    if ((tensor) == nullptr) {
        CANN_LLM_LOGE("tensornull, return FAIL.");
        return hiai::FAILURE;
    }
    auto setCacheStatusFunc = reinterpret_cast<decltype(HMS_HiAITensor_SetCacheStatus)*>(
        NDKProxy::GetSymbol("HMS_HiAITensor_SetCacheStatus"));
    if ((setCacheStatusFunc) == nullptr) {
        CANN_LLM_LOGE("setCacheStatusFuncnull, return FAIL.");
        return hiai::FAILURE;
    }
    if (!(setCacheStatusFunc(tensor, cacheStatus) == OH_NN_SUCCESS)) {
        CANN_LLM_LOGE("%s is false, return FAIL.", "setCacheStatusFunc(tensor, cacheStatus) == OH_NN_SUCCESS");
        return hiai::FAILURE;
    }
    return SUCCESS;
}

Status HIAI_NDK_HiAITensor_GetCacheStatus(NN_Tensor* tensor, uint8_t* cacheStatus)
{
    if ((tensor) == nullptr) {
        CANN_LLM_LOGE("tensornull, return FAIL.");
        return hiai::FAILURE;
    }
    if ((cacheStatus) == nullptr) {
        CANN_LLM_LOGE("cacheStatusnull, return FAIL.");
        return hiai::FAILURE;
    }
    auto getCacheStatusFunc = reinterpret_cast<decltype(HMS_HiAITensor_GetCacheStatus)*>(
        NDKProxy::GetSymbol("HMS_HiAITensor_GetCacheStatus"));
    if ((getCacheStatusFunc) == nullptr) {
        CANN_LLM_LOGE("getCacheStatusFuncnull, return FAIL.");
        return hiai::FAILURE;
    }
    if (!(getCacheStatusFunc(tensor, cacheStatus) == OH_NN_SUCCESS)) {
        CANN_LLM_LOGE("%s is false, return FAIL.", "getCacheStatusFunc(tensor, cacheStatus) == OH_NN_SUCCESS");
        return hiai::FAILURE;
    }
    return SUCCESS;
}

NN_Tensor* HIAI_NDK_HiAITensor_CreateKVCache(NN_TensorDesc* tensorDesc, size_t kvCacheNum, size_t tileSize)
{
    if ((tensorDesc) == nullptr) {
        CANN_LLM_LOGE("tensorDescnull, return FAIL.");
        return nullptr;
    }
    auto createFunc = reinterpret_cast<decltype(HMS_HiAITensor_CreateKVCache)*>(
        NDKProxy::GetSymbol("HMS_HiAITensor_CreateKVCache"));
    if ((createFunc) == nullptr) {
        CANN_LLM_LOGE("createFuncnull, return FAIL.");
        return nullptr;
    }
    size_t id = HIAI_NDK_GetDeviceID();
    if (!(id != 0)) {
        CANN_LLM_LOGE("%s is false, return %s.", "id != 0", "nullptr");
        return nullptr;
    }
    return createFunc(tensorDesc, kvCacheNum, tileSize, id);
}

Status HIAI_NDK_HiAITensor_ResizeKVCache(NN_Tensor* tensor, size_t size)
{
    if ((tensor) == nullptr) {
        CANN_LLM_LOGE("tensornull, return FAIL.");
        return hiai::FAILURE;
    }
    auto resizeFunc = reinterpret_cast<decltype(HMS_HiAITensor_ResizeKVCache)*>(
        NDKProxy::GetSymbol("HMS_HiAITensor_ResizeKVCache"));
    if ((resizeFunc) == nullptr) {
        CANN_LLM_LOGE("resizeFuncnull, return FAIL.");
        return hiai::FAILURE;
    }
    if (resizeFunc(tensor, size) != OH_NN_SUCCESS) {
        return FAILURE;
    }
    return SUCCESS;
}

} // namespace hiai
