/**
 * Copyright (c) 2024-2024 Huawei Technologies Co., Ltd. All rights reserved.
 */

#include "model_manager/general_model_manager/ndk/hiai_ndk/hiai_ndk_executor.h"

#include "securec.h"
#include "infra/assertion.h"
#include "model_manager/general_model_manager/ndk/hiai_ndk/ndk_proxy.h"

namespace hiai {
Status HIAI_NDK_HiAIExecutor_InitWeights(OH_NNExecutor* executor, const char* weightDir)
{
    if ((executor) == nullptr) {
        CANN_LLM_LOGE("executornull, return FAIL.");
        return hiai::FAILURE;
    }
    auto initWeightsFunc = reinterpret_cast<decltype(HMS_HiAIExecutor_InitWeights)*>(
        NDKProxy::GetSymbol("HMS_HiAIExecutor_InitWeights"));
    if ((initWeightsFunc) == nullptr) {
        CANN_LLM_LOGE("initWeightsFuncnull, return FAIL.");
        return hiai::FAILURE;
    }
    OH_NN_ReturnCode retCode = initWeightsFunc(executor, weightDir);
    return retCode == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

Status HIAI_NDK_HiAIExecutor_DeinitWeights(OH_NNExecutor* executor)
{
    if ((executor) == nullptr) {
        CANN_LLM_LOGE("executornull, return FAIL.");
        return hiai::FAILURE;
    }
    auto deinitWeightsFunc = reinterpret_cast<decltype(HMS_HiAIExecutor_DeinitWeights)*>(
        NDKProxy::GetSymbol("HMS_HiAIExecutor_DeinitWeights"));
    if ((deinitWeightsFunc) == nullptr) {
        CANN_LLM_LOGE("deinitWeightsFuncnull, return FAIL.");
        return hiai::FAILURE;
    }
    OH_NN_ReturnCode retCode = deinitWeightsFunc(executor);
    return retCode == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

Status HIAI_NDK_HiAIExecutor_ReleaseMemory(OH_NNExecutor* executor, HiAI_MemoryMode mode)
{
    if ((executor) == nullptr) {
        CANN_LLM_LOGE("executornull, return FAIL.");
        return hiai::FAILURE;
    }
    auto releaseMemoryFunc = reinterpret_cast<decltype(HMS_HiAIExecutor_ReleaseMemory)*>(
        NDKProxy::GetSymbol("HMS_HiAIExecutor_ReleaseMemory"));
    if ((releaseMemoryFunc) == nullptr) {
        CANN_LLM_LOGE("releaseMemoryFuncnull, return FAIL.");
        return hiai::FAILURE;
    }
    OH_NN_ReturnCode retCode = releaseMemoryFunc(executor, mode);
    return retCode == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

Status HIAI_NDK_HiAIExecutor_RecoverMemory(OH_NNExecutor* executor, HiAI_MemoryMode mode)
{
    if ((executor) == nullptr) {
        CANN_LLM_LOGE("executornull, return FAIL.");
        return hiai::FAILURE;
    }
    auto recoverMemoryFunc = reinterpret_cast<decltype(HMS_HiAIExecutor_RecoverMemory)*>(
        NDKProxy::GetSymbol("HMS_HiAIExecutor_RecoverMemory"));
    if ((recoverMemoryFunc) == nullptr) {
        CANN_LLM_LOGE("recoverMemoryFuncnull, return FAIL.");
        return hiai::FAILURE;
    }
    OH_NN_ReturnCode retCode = recoverMemoryFunc(executor, mode);
    return retCode == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

Status HIAI_NDK_HiAIExecutor_GetWeightBuffer(OH_NNExecutor* executor, const char* weightName, void** data, size_t* size)
{
    if ((executor) == nullptr) {
        CANN_LLM_LOGE("executornull, return FAIL.");
        return hiai::FAILURE;
    }
    if ((weightName) == nullptr) {
        CANN_LLM_LOGE("weightNamenull, return FAIL.");
        return hiai::FAILURE;
    }
    auto getWeightBufferFunc = reinterpret_cast<decltype(HMS_HiAIExecutor_GetWeightBuffer)*>(
        NDKProxy::GetSymbol("HMS_HiAIExecutor_GetWeightBuffer"));
    if ((getWeightBufferFunc) == nullptr) {
        CANN_LLM_LOGE("getWeightBufferFuncnull, return FAIL.");
        return hiai::FAILURE;
    }
    OH_NN_ReturnCode retCode = getWeightBufferFunc(executor, weightName, data, size);
    return retCode == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

Status HIAI_NDK_HiAIExecutor_FlushWeight(OH_NNExecutor* executor, const char* weightName, size_t offset, size_t size)
{
    if ((executor) == nullptr) {
        CANN_LLM_LOGE("executornull, return FAIL.");
        return hiai::FAILURE;
    }
    if ((weightName) == nullptr) {
        CANN_LLM_LOGE("weightNamenull, return FAIL.");
        return hiai::FAILURE;
    }
    auto flushWeightFunc = reinterpret_cast<decltype(HMS_HiAIExecutor_FlushWeight)*>(
        NDKProxy::GetSymbol("HMS_HiAIExecutor_FlushWeight"));
    if ((flushWeightFunc) == nullptr) {
        CANN_LLM_LOGE("flushWeightFuncnull, return FAIL.");
        return hiai::FAILURE;
    }
    OH_NN_ReturnCode retCode = flushWeightFunc(executor, weightName, offset, size);
    return retCode == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

Status HIAI_NDK_HiAIExecutor_UpdateWeight(OH_NNExecutor* executor, const char* weightName, size_t offset, size_t size,
                                          const void* weightBuffer)
{
    if ((executor) == nullptr) {
        CANN_LLM_LOGE("executornull, return FAIL.");
        return hiai::FAILURE;
    }
    if ((weightName) == nullptr) {
        CANN_LLM_LOGE("weightNamenull, return FAIL.");
        return hiai::FAILURE;
    }
    auto updateWeightFunc = reinterpret_cast<decltype(HMS_HiAIExecutor_UpdateWeight)*>(
        NDKProxy::GetSymbol("HMS_HiAIExecutor_UpdateWeight"));
    if (updateWeightFunc != nullptr) {
        OH_NN_ReturnCode retCode = updateWeightFunc(executor, weightName, offset, size, weightBuffer);
        return retCode == OH_NN_SUCCESS ? SUCCESS : FAILURE;
    } else {
        void* weightData = nullptr;
        size_t weightSize = 0;
        if (!(HIAI_NDK_HiAIExecutor_GetWeightBuffer(executor, weightName, &weightData, &weightSize) == hiai::SUCCESS)) {
            CANN_LLM_LOGE("%s is false, return FAIL.", "HIAI_NDK_HiAIExecutor_GetWeightBuffer(executor, weightName, "
                                                       "&weightData, &weightSize) == hiai::SUCCESS");
            return hiai::FAILURE;
        }
        if ((weightData) == nullptr) {
            CANN_LLM_LOGE("weightDatanull, return FAIL.");
            return hiai::FAILURE;
        }
        if (!(weightSize > 0)) {
            CANN_LLM_LOGE("%s is false, return FAIL.", "weightSize > 0");
            return hiai::FAILURE;
        }
        if (!(weightSize >= offset + size)) {
            CANN_LLM_LOGE("%s is false, return FAIL.", "weightSize >= offset + size");
            return hiai::FAILURE;
        }

        if (!(memcpy_s(reinterpret_cast<uint8_t*>(weightData) + offset, size, weightBuffer, size) == 0)) {
            CANN_LLM_LOGE("%s is false, return FAIL.",
                          "memcpy_s(reinterpret_cast<uint8_t*>(weightData) + offset, size, weightBuffer, size) == 0");
            return hiai::FAILURE;
        }

        return HIAI_NDK_HiAIExecutor_FlushWeight(executor, weightName, offset, size);
    }
}

Status HIAI_NDK_HiAIExecutor_GetModelID(OH_NNExecutor* executor, uint32_t* modelId)
{
    if ((executor) == nullptr) {
        CANN_LLM_LOGE("executornull, return FAIL.");
        return hiai::FAILURE;
    }
    if ((modelId) == nullptr) {
        CANN_LLM_LOGE("modelIdnull, return FAIL.");
        return hiai::FAILURE;
    }
    auto getModelIDFunc = reinterpret_cast<decltype(HMS_HiAIExecutor_GetModelID)*>(
        NDKProxy::GetSymbol("HMS_HiAIExecutor_GetModelID"));
    if ((getModelIDFunc) == nullptr) {
        CANN_LLM_LOGE("getModelIDFuncnull, return FAIL.");
        return hiai::FAILURE;
    }
    OH_NN_ReturnCode retCode = getModelIDFunc(executor, modelId);
    return retCode == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}
} // namespace hiai
