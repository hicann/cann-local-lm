// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

/**
 * Copyright 2024-2024 Huawei Technologies Co., Ltd
 */

#include "model_manager_ndk_impl.h"

#include <unistd.h>
#include <algorithm>

#include "infra/assertion.h"
#include "infra/securestl.h"

#include "infra/log.h"
#ifdef AI_SUPPORT_DECODER_OFFLOAD
#include "framework/cl_itf/decode_offload_manager.h"
#endif

#include "built_model/built_model_ndk_impl.h"
#include "tensor/nd_tensor_buffer_ndk_impl.h"

#include "model_manager/general_model_manager/ndk/hiai_ndk/hiai_ndk_options.h"
#include "model_manager/general_model_manager/ndk/hiai_ndk/hiai_ndk_nncore.h"
#include "model_manager/general_model_manager/ndk/hiai_ndk/hiai_ndk_tensor.h"
#include "model_manager/general_model_manager/ndk/hiai_ndk/hiai_ndk_executor.h"
#include "types.h"
#include "model_manager/executor_container.h"

namespace hiai {
ModelManagerNDKImpl::~ModelManagerNDKImpl()
{
    if (executor_ != nullptr) {
        UnLoad();
    }
}

namespace {
Status SetInitOption(OH_NNCompilation* compilation, const ModelInitOptions& options, bool isAsyncMode)
{
    static const int MIDDLE_BAND_MIDDLE_COMPUTE_UNIT = 202;
    uint32_t bandMode = static_cast<uint32_t>(options.bandMode);
    uint32_t perfMode = static_cast<uint32_t>(options.perfMode);
    uint32_t modelCacheStrategy = static_cast<uint32_t>(options.modelCacheStrategy);
    if (perfMode == HIAI_PERFMODE_HIGH_COMPUTE_UNIT || perfMode == HIAI_PERFMODE_MIDDLE_BAND_NORMAL_COMPUTE_UNIT) {
        bandMode = perfMode / 100;
        perfMode = perfMode % 100;
    }

    Status status = HIAI_NDK_HiAIOptions_SetBandMode(compilation, static_cast<HiAI_BandMode>(bandMode));
    if (!(status == SUCCESS)) {
        CANN_LLM_LOGE("%s is false, return FAIL.", "status == SUCCESS");
        return hiai::FAILURE;
    }

    status = HIAI_NDK_NNCompilation_SetPerformanceMode(compilation, static_cast<OH_NN_PerformanceMode>(perfMode));
    if (!(status == SUCCESS)) {
        CANN_LLM_LOGE("%s is false, return FAIL.", "status == SUCCESS");
        return hiai::FAILURE;
    }

    status = HIAI_NDK_HiAIOptions_SetAsyncModeEnable(compilation, isAsyncMode);
    if (!(status == SUCCESS)) {
        CANN_LLM_LOGE("%s is false, return FAIL.", "status == SUCCESS");
        return hiai::FAILURE;
    }

    // 处理DDK和ROM不兼容：SetModelCacheStrategy为后加特性，历史版本hiai_foundtion和HDI可能不支持
    // 为了不影响加载流程，因此忽略其返回值
    static_cast<void>(HIAI_NDK_HiAIOptions_SetModelCacheStrategy(
        compilation, static_cast<HiAI_ModelCacheStrategy>(modelCacheStrategy)));

    // 权重共享绑定：id>0 绑定本 compilation 复用源模型已加载权重，绑定失败快速失败
    // （老 ROM 缺符号 shim 返 FAILURE，不让绑定请求被静默吞掉）；id=0 不调 HMS 接口，
    // 默认加载路径不受老 ROM 缺符号影响。
    if (options.shareWeightsModelId != 0) {
        status = HIAI_NDK_HiAIOptions_SetShareWeightsModelId(compilation, options.shareWeightsModelId);
        if (!(status == SUCCESS)) {
            CANN_LLM_LOGE("%s is false, return FAIL.", "status == SUCCESS");
            return hiai::FAILURE;
        }
    }
    return SUCCESS;
}

bool IsOptionsChanged(bool isAsyncMode, const ModelInitOptions& options)
{
    if (isAsyncMode || options.perfMode != PerfMode::MIDDLE || options.bandMode != PerfMode::UNSET ||
        options.shareWeightsModelId != 0) {
        CANN_LLM_LOGI("isAsync or options has changed, need reload");
        return true;
    }
    CANN_LLM_LOGI("don't need reload");
    return false;
}
} // namespace

Status ModelManagerNDKImpl::PrepareModelManager(const ModelInitOptions& options,
                                                const std::shared_ptr<IBuiltModel>& builtModel)
{
    auto builtModelNDKImpl = std::dynamic_pointer_cast<BuiltModelNDKImpl>(builtModel);
    if ((builtModelNDKImpl) == nullptr) {
        CANN_LLM_LOGE("builtModelNDKImplnull, return FAIL.");
        return hiai::FAILURE;
    }

    auto nnCompilation = builtModelNDKImpl->GetNNCompilation();
    if ((nnCompilation) == nullptr) {
        CANN_LLM_LOGE("nnCompilationnull, return FAIL.");
        return hiai::FAILURE;
    }

    // 如果加载选项有变化，需要重新加载
    uint64_t builtModelId = builtModelNDKImpl->GetBuiltModelId();
    ExecutorContainer* container = ExecutorContainer::GetInstance();
    if ((container) == nullptr) {
        CANN_LLM_LOGE("containernull, return FAIL.");
        return hiai::FAILURE;
    }
    auto executor = container->GetExecutor(builtModelId);
    if (executor == nullptr || IsOptionsChanged(isAsyncMode_, options)) {
        if (executor != nullptr) { // 卸载以前的executor
            container->RemoveExecutor(executor);
            executor.reset();
        }

        if (const hiai::Status callStatus = SetInitOption(nnCompilation.get(), options, isAsyncMode_);
            callStatus != hiai::SUCCESS) {
            return callStatus;
        }
        executor_ = std::shared_ptr<OH_NNExecutor>(HIAI_NDK_NNExecutor_Construct(nnCompilation.get()),
                                                   [](OH_NNExecutor* p) { HIAI_NDK_NNExecutor_Destroy(&p); });
        if ((executor_) == nullptr) {
            CANN_LLM_LOGE("executor_null, return FAIL.");
            return hiai::FAILURE;
        }
        container->AddExecutor(builtModelId, executor_);
    } else {
        executor_ = executor;
    }
    nnCompilation_ = nnCompilation;
    return SUCCESS;
}

Status ModelManagerNDKImpl::Init(const ModelInitOptions& options, const std::shared_ptr<IBuiltModel>& builtModel,
                                 const std::shared_ptr<IModelManagerListener>& listener)
{
    if ((builtModel) == nullptr) {
        CANN_LLM_LOGE("builtModelnull, return FAIL.");
        return hiai::FAILURE;
    }
    std::lock_guard<std::mutex> lock(modelManagerMutex_);
    if (!(executor_ == nullptr)) {
        CANN_LLM_LOGE("%s is false, return FAIL.", "executor_ == nullptr");
        return hiai::FAILURE;
    }

    customModelData_ = builtModel->GetCustomData();

    isAsyncMode_ = (listener != nullptr);

    if (const hiai::Status callStatus = PrepareModelManager(options, builtModel); callStatus != hiai::SUCCESS) {
        return callStatus;
    }

    return SUCCESS;
}

Status ModelManagerNDKImpl::InitWeights(const std::string& weightDir)
{
    if ((executor_) == nullptr) {
        CANN_LLM_LOGE("executor_null, return FAIL.");
        return hiai::FAILURE;
    }
    return HIAI_NDK_HiAIExecutor_InitWeights(executor_.get(), weightDir.c_str());
}

Status ModelManagerNDKImpl::DeinitWeights()
{
    if ((executor_) == nullptr) {
        CANN_LLM_LOGE("executor_null, return FAIL.");
        return hiai::FAILURE;
    }
    return HIAI_NDK_HiAIExecutor_DeinitWeights(executor_.get());
}

Status ModelManagerNDKImpl::ReleaseMemory(MemoryMode mode)
{
    if ((executor_) == nullptr) {
        CANN_LLM_LOGE("executor_null, return FAIL.");
        return hiai::FAILURE;
    }
    if (!(mode >= MemoryMode::ALL && mode <= MemoryMode::FEATURE_MAP)) {
        CANN_LLM_LOGE("%s is false, return %s.", "mode >= MemoryMode::ALL && mode <= MemoryMode::FEATURE_MAP",
                      "INVALID_PARAM");
        return INVALID_PARAM;
    }
    return HIAI_NDK_HiAIExecutor_ReleaseMemory(executor_.get(), static_cast<HiAI_MemoryMode>(mode));
}

Status ModelManagerNDKImpl::RecoverMemory(MemoryMode mode)
{
    if ((executor_) == nullptr) {
        CANN_LLM_LOGE("executor_null, return FAIL.");
        return hiai::FAILURE;
    }
    if (!(mode >= MemoryMode::ALL && mode <= MemoryMode::FEATURE_MAP)) {
        CANN_LLM_LOGE("%s is false, return %s.", "mode >= MemoryMode::ALL && mode <= MemoryMode::FEATURE_MAP",
                      "INVALID_PARAM");
        return INVALID_PARAM;
    }
    return HIAI_NDK_HiAIExecutor_RecoverMemory(executor_.get(), static_cast<HiAI_MemoryMode>(mode));
}

Status ModelManagerNDKImpl::GetWeightBuffer(const std::string& weightName, std::shared_ptr<IBuffer>& weightBuffer)
{
    if ((executor_) == nullptr) {
        CANN_LLM_LOGE("executor_null, return FAIL.");
        return hiai::FAILURE;
    }
    void* data = nullptr;
    size_t size = 0;
    Status ret = HIAI_NDK_HiAIExecutor_GetWeightBuffer(executor_.get(), weightName.c_str(), &data, &size);
    if (ret != SUCCESS) {
        CANN_LLM_LOGE("GetWeightBuffer failed.");
        return ret;
    }
    if ((data) == nullptr) {
        CANN_LLM_LOGE("datanull, return FAIL.");
        return hiai::FAILURE;
    }
    if (!(size > 0)) {
        CANN_LLM_LOGE("%s is false, return FAIL.", "size > 0");
        return hiai::FAILURE;
    }
    weightBuffer = CreateLocalBuffer(data, size, false);

    return SUCCESS;
}

Status ModelManagerNDKImpl::FlushWeight(const std::string& weightName, size_t offset, size_t size)
{
    if ((executor_) == nullptr) {
        CANN_LLM_LOGE("executor_null, return FAIL.");
        return hiai::FAILURE;
    }
    return HIAI_NDK_HiAIExecutor_FlushWeight(executor_.get(), weightName.c_str(), offset, size);
}

Status ModelManagerNDKImpl::UpdateWeight(const std::string& weightName, size_t offset, size_t size,
                                         const void* weightBuffer)
{
    if ((executor_) == nullptr) {
        CANN_LLM_LOGE("executor_null, return FAIL.");
        return hiai::FAILURE;
    }
    return HIAI_NDK_HiAIExecutor_UpdateWeight(executor_.get(), weightName.c_str(), offset, size, weightBuffer);
}

uint32_t ModelManagerNDKImpl::GetModelID()
{
    std::lock_guard<std::mutex> lock(modelManagerMutex_);
    uint32_t modelId = 0;
    static_cast<void>(HIAI_NDK_HiAIExecutor_GetModelID(executor_.get(), &modelId));
    return modelId;
}

namespace {
NN_Tensor* GetRawBufferFromNDTensorBufferNDK(const std::shared_ptr<INDTensorBuffer>& buffer)
{
    std::shared_ptr<NDTensorBufferNDKImpl> bufferNDKImpl = std::dynamic_pointer_cast<NDTensorBufferNDKImpl>(buffer);
    if (bufferNDKImpl == nullptr) {
        CANN_LLM_LOGE("invalid buffer");
        return nullptr;
    }
    return bufferNDKImpl->GetNNTensor();
}

std::vector<NN_Tensor*> Convert2NNTensorBuffers(const std::vector<std::shared_ptr<INDTensorBuffer>>& buffers)
{
    std::vector<NN_Tensor*> nnBuffers;
    for (size_t i = 0; i < buffers.size(); i++) {
        if ((buffers[i]) == nullptr) {
            CANN_LLM_LOGE("buffers[i]null, return FAIL.");
            return nnBuffers;
        }
        NN_Tensor* nnTensor = GetRawBufferFromNDTensorBufferNDK(buffers[i]);
        if ((nnTensor) == nullptr) {
            CANN_LLM_LOGE("nnTensornull, return FAIL.");
            return nnBuffers;
        }
        nnBuffers.push_back(nnTensor);
    }
    return nnBuffers;
}
} // namespace

Status ModelManagerNDKImpl::Run(const std::vector<std::shared_ptr<INDTensorBuffer>>& inputs,
                                std::vector<std::shared_ptr<INDTensorBuffer>>& outputs)
{
    std::vector<NN_Tensor*> nnInputs = Convert2NNTensorBuffers(inputs);
    if (!(nnInputs.size() == inputs.size())) {
        CANN_LLM_LOGE("%s is false, return %s.", "nnInputs.size() == inputs.size()", "INVALID_PARAM");
        return INVALID_PARAM;
    }

    std::vector<NN_Tensor*> nnOutputs = Convert2NNTensorBuffers(outputs);
    if (!(nnOutputs.size() == outputs.size())) {
        CANN_LLM_LOGE("%s is false, return %s.", "nnOutputs.size() == outputs.size()", "INVALID_PARAM");
        return INVALID_PARAM;
    }

    std::lock_guard<std::mutex> lock(modelManagerMutex_);
    return HIAI_NDK_NNExecutor_RunSync(executor_.get(), nnInputs, nnOutputs);
}

void ModelManagerNDKImpl::UnLoad()
{
    std::lock_guard<std::mutex> lock(modelManagerMutex_);
    ExecutorContainer* container = ExecutorContainer::GetInstance();
    if ((container) == nullptr) {
        CANN_LLM_LOGW("containernull, return FAIL.");
        return;
    }
    container->RemoveExecutor(executor_);
    executor_.reset();
    executor_ = nullptr;
}

void ModelManagerNDKImpl::DeInit() { UnLoad(); }

std::shared_ptr<IModelManager> CreateModelManagerFromNDK() { return make_shared_nothrow<ModelManagerNDKImpl>(); }
} // namespace hiai
