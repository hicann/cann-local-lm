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
#include "built_model_ndk_impl.h"

#include "model_manager/general_model_manager/ndk/hiai_ndk/hiai_ndk_align.h"
#include "model_manager/general_model_manager/ndk/hiai_ndk/hiai_ndk_nncore.h"
#include "model_manager/general_model_manager/ndk/hiai_ndk/hiai_ndk_options.h"
#include "model_manager/executor_container.h"
// inc
#include "infra/securestl.h"
#include "types.h"
// src/framework/inc
#include "infra/assertion.h"
#include "file_util.h"
#include "infra/log.h"
// src/framework
#include "built_model/customdata_util.h"

#include <functional>
#include "securec.h"

namespace hiai {
std::atomic<uint64_t> BuiltModelNDKImpl::idGenerator_{0};

BuiltModelNDKImpl::BuiltModelNDKImpl() { builtModelId_ = idGenerator_.fetch_add(1); }

BuiltModelNDKImpl::BuiltModelNDKImpl(std::shared_ptr<OH_NNCompilation> builtModel, std::shared_ptr<IBuffer> modelBuffer)
    : nnCompilation_(std::move(builtModel)), modelBuffer_(modelBuffer)
{
    builtModelId_ = idGenerator_.fetch_add(1);
}

BuiltModelNDKImpl::~BuiltModelNDKImpl() {}

std::shared_ptr<OH_NNCompilation> BuiltModelNDKImpl::GetNNCompilation() { return nnCompilation_; }

namespace {
std::string GetModelNamefromModel(const std::shared_ptr<IBuffer> buffer)
{
    if (buffer->GetSize() < sizeof(ModelFileHeader) || buffer->GetData() == nullptr) {
        CANN_LLM_LOGW("size of buffer < size of modelheader");
        return "";
    }

    std::string namePrefix = "default_";
    ModelFileHeader header = *reinterpret_cast<const ModelFileHeader*>(buffer->GetData());
    if (header.magic != MODEL_FILE_MAGIC_NUM) {
        return "";
    }
    int32_t nameLen = static_cast<int32_t>(strlen(reinterpret_cast<const char*>(header.name)));
    std::string modelName = namePrefix + std::string(reinterpret_cast<const char*>(header.name), std::min(nameLen, 32));
    return modelName;
}

Status NNTensorDescToNDTensorDesc(const NN_TensorDesc* nntensorDesc, NDTensorDesc& ndTensorDesc)
{
    int32_t* shape = nullptr;
    size_t shapeLength = 0;
    Status retCode = HIAI_NDK_NNTensorDesc_GetShape(nntensorDesc, &shape, &shapeLength);
    if (!(retCode == SUCCESS)) {
        CANN_LLM_LOGE("%s is false, return FAIL.", "retCode == SUCCESS");
        return hiai::FAILURE;
    }

    OH_NN_DataType dataType;
    retCode = HIAI_NDK_NNTensorDesc_GetDataType(nntensorDesc, &dataType);
    if (!(retCode == SUCCESS)) {
        CANN_LLM_LOGE("%s is false, return FAIL.", "retCode == SUCCESS");
        return hiai::FAILURE;
    }

    OH_NN_Format format;
    retCode = HIAI_NDK_NNTensorDesc_GetFormat(nntensorDesc, &format);
    if (!(retCode == SUCCESS)) {
        CANN_LLM_LOGE("%s is false, return FAIL.", "retCode == SUCCESS");
        return hiai::FAILURE;
    }

    const char* tensorName = nullptr;
    retCode = HIAI_NDK_NNTensorDesc_GetName(nntensorDesc, &tensorName);
    if (!(retCode == SUCCESS)) {
        CANN_LLM_LOGE("%s is false, return FAIL.", "retCode == SUCCESS");
        return hiai::FAILURE;
    }

    for (size_t i = 0; i < shapeLength; i++) {
        ndTensorDesc.dims.push_back(shape[i]);
    }
    ndTensorDesc.dataType = static_cast<DataType>(HIAIAlign::ConvertNNDataTypeToHIAI(dataType));
    ndTensorDesc.format = static_cast<Format>(HIAIAlign::ConvertNNFormatToHIAI(format));
    ndTensorDesc.tensorName = tensorName == nullptr ? "" : std::string(tensorName);
    return SUCCESS;
}
} // namespace

// buffer需要用户自己释放内存
Status BuiltModelNDKImpl::RestoreFromBuffer(const std::shared_ptr<IBuffer>& buffer)
{
    if ((buffer) == nullptr) {
        CANN_LLM_LOGE("buffernull, return FAIL.");
        return hiai::FAILURE;
    }
    if ((buffer->GetData()) == nullptr) {
        CANN_LLM_LOGE("buffer->GetData()null, return FAIL.");
        return hiai::FAILURE;
    }
    if (!(buffer->GetSize() > 0)) {
        CANN_LLM_LOGE("%s is false, return FAIL.", "buffer->GetSize() > 0");
        return hiai::FAILURE;
    }
    if (!(nnCompilation_ == nullptr)) {
        CANN_LLM_LOGE("%s is false, return FAIL.", "nnCompilation_ == nullptr");
        return hiai::FAILURE;
    }

    const std::shared_ptr<IBuffer> outBuffer = CustomDataUtil::GetModelData(buffer, customModelData_);
    if ((outBuffer) == nullptr) {
        CANN_LLM_LOGE("outBuffernull, return FAIL.");
        return hiai::FAILURE;
    }
    modelBuffer_ = outBuffer;

    OH_NNCompilation* nnCompilation = HIAI_NDK_NNCompilation_ConstructWithOfflineModelBuffer(
        reinterpret_cast<void*>(reinterpret_cast<char*>(outBuffer->GetData())), outBuffer->GetSize());
    if ((nnCompilation) == nullptr) {
        CANN_LLM_LOGE("nnCompilationnull, return FAIL.");
        return hiai::FAILURE;
    }

    if (HIAI_NDK_NNCompilation_Build(nnCompilation) != SUCCESS) {
        HIAI_NDK_NNCompilation_Destroy(&nnCompilation);
        return FAILURE;
    }

    nnCompilation_.reset(nnCompilation, [](OH_NNCompilation* p) { HIAI_NDK_NNCompilation_Destroy(&p); });
    if ((nnCompilation_) == nullptr) {
        CANN_LLM_LOGE("nnCompilation_null, return FAIL.");
        return hiai::FAILURE;
    }

    modelName_ = GetModelNamefromModel(modelBuffer_);
    return SUCCESS;
}

Status BuiltModelNDKImpl::RestoreFromFile(const char* file)
{
    if (!(file != nullptr && std::string(file) != "")) {
        CANN_LLM_LOGE("%s is false, return FAIL.", "file != nullptr && std::string(file) != \"\"");
        return hiai::FAILURE;
    }
    if (!(nnCompilation_ == nullptr)) {
        CANN_LLM_LOGE("%s is false, return FAIL.", "nnCompilation_ == nullptr");
        return hiai::FAILURE;
    }

    if (CustomDataUtil::HasCustomData(file)) {
        buffer_ = FileUtil::LoadToBuffer(file);
        if ((buffer_) == nullptr) {
            CANN_LLM_LOGE("buffer_null, return FAIL.");
            return hiai::FAILURE;
        }

        std::shared_ptr<hiai::IBuffer> buffer = CreateLocalBuffer(static_cast<void*>(buffer_->MutableData()),
                                                                  buffer_->GetSize(), false);

        return RestoreFromBuffer(buffer);
    }

    modelPath_ = std::string(file);
    OH_NNCompilation* compilation = HIAI_NDK_NNCompilation_ConstructForCache();
    if ((compilation) == nullptr) {
        CANN_LLM_LOGE("compilationnull, return FAIL.");
        return hiai::FAILURE;
    }
    HIAI_NDK_NNCompilation_SetCache(compilation, modelPath_.c_str(), 0);
    if (HIAI_NDK_NNCompilation_Build(compilation) != SUCCESS) {
        HIAI_NDK_NNCompilation_Destroy(&compilation);
        CANN_LLM_LOGE("HIAI_NDK_NNCompilation_Build failed");
        return FAILURE;
    }

    nnCompilation_.reset(compilation, [](OH_NNCompilation* p) { HIAI_NDK_NNCompilation_Destroy(&p); });
    if ((nnCompilation_) == nullptr) {
        CANN_LLM_LOGE("nnCompilation_null, return FAIL.");
        return hiai::FAILURE;
    }
    return SUCCESS;
}

std::shared_ptr<OH_NNExecutor> BuiltModelNDKImpl::GetExecutor() const
{
    if (nnCompilation_ == nullptr) {
        CANN_LLM_LOGE("please restore or build first.");
        return nullptr;
    }

    OH_NNCompilation* compilation = reinterpret_cast<OH_NNCompilation*>(nnCompilation_.get());
    ExecutorContainer* container = ExecutorContainer::GetInstance();
    if ((container) == nullptr) {
        CANN_LLM_LOGE("containernull, return FAIL.");
        return nullptr;
    }
    auto nnExecutor = container->GetExecutor(builtModelId_);
    if (nnExecutor == nullptr) {
        nnExecutor = std::shared_ptr<OH_NNExecutor>(HIAI_NDK_NNExecutor_Construct(compilation),
                                                    [](OH_NNExecutor* p) { HIAI_NDK_NNExecutor_Destroy(&p); });
        if ((nnExecutor) == nullptr) {
            CANN_LLM_LOGE("nnExecutornull, return FAIL.");
            return nullptr;
        }
        container->AddExecutor(builtModelId_, nnExecutor);
    }
    return nnExecutor;
}

std::vector<NDTensorDesc> BuiltModelNDKImpl::GetInputTensorDescs() const
{
    std::vector<NDTensorDesc> ndTensorDescs;
    auto nnExecutor = GetExecutor();
    if ((nnExecutor) == nullptr) {
        CANN_LLM_LOGE("nnExecutornull, return FAIL.");
        return ndTensorDescs;
    }

    size_t inputCount = 0;
    Status retCode = HIAI_NDK_NNExecutor_GetInputCount(nnExecutor.get(), &inputCount);
    if (retCode != SUCCESS || inputCount == 0) {
        CANN_LLM_LOGE("OH_NNExecutor_GetInputCount failed.");
        return ndTensorDescs;
    }

    for (size_t i = 0; i < inputCount; ++i) {
        NN_TensorDesc* nnTensorDesc = HIAI_NDK_NNExecutor_CreateInputTensorDesc(nnExecutor.get(), i);
        if (nnTensorDesc == nullptr) {
            CANN_LLM_LOGE("OH_NNExecutor_CreateInputTensorDesc failed.");
            break;
        }
        NDTensorDesc ndTensorDesc;
        auto status = NNTensorDescToNDTensorDesc(nnTensorDesc, ndTensorDesc);
        HIAI_NDK_NNTensorDesc_Destroy(&nnTensorDesc);
        if (status != SUCCESS) {
            CANN_LLM_LOGE("NNTensorDescToNDTensorDesc failed.");
            break;
        }
        ndTensorDescs.push_back(ndTensorDesc);
    }
    if (ndTensorDescs.size() != inputCount) {
        CANN_LLM_LOGE("ndTensorDescs size mismatch.");
        ndTensorDescs.clear();
        return ndTensorDescs;
    }
    return ndTensorDescs;
}

std::vector<NDTensorDesc> BuiltModelNDKImpl::GetOutputTensorDescs() const
{
    std::vector<NDTensorDesc> ndTensorDescs;
    auto nnExecutor = GetExecutor();
    if ((nnExecutor) == nullptr) {
        CANN_LLM_LOGE("nnExecutornull, return FAIL.");
        return ndTensorDescs;
    }

    size_t outputCount = 0;
    Status retCode = HIAI_NDK_NNExecutor_GetOutputCount(nnExecutor.get(), &outputCount);
    if (retCode != SUCCESS || outputCount == 0) {
        CANN_LLM_LOGE("OH_NNExecutor_GetOutputCount failed.");
        return ndTensorDescs;
    }

    for (size_t i = 0; i < outputCount; ++i) {
        NN_TensorDesc* nnTensorDesc = HIAI_NDK_NNExecutor_CreateOutputTensorDesc(nnExecutor.get(), i);
        if (nnTensorDesc == nullptr) {
            CANN_LLM_LOGE("OH_NNExecutor_CreateOutputTensorDesc failed.");
            break;
        }
        NDTensorDesc ndTensorDesc;
        auto status = NNTensorDescToNDTensorDesc(nnTensorDesc, ndTensorDesc);
        HIAI_NDK_NNTensorDesc_Destroy(&nnTensorDesc);
        if (status != SUCCESS) {
            CANN_LLM_LOGE("NNTensorDescToNDTensorDesc failed.");
            break;
        }
        ndTensorDescs.push_back(ndTensorDesc);
    }
    if (ndTensorDescs.size() != outputCount) {
        CANN_LLM_LOGE("ndTensorDescs size mismatch.");
        ndTensorDescs.clear();
        return ndTensorDescs;
    }
    return ndTensorDescs;
}

void BuiltModelNDKImpl::SetName(const std::string& name)
{
    if (nnCompilation_ == nullptr) {
        CANN_LLM_LOGE("please restore or build first.");
        return;
    }
    modelName_ = name;
}

void BuiltModelNDKImpl::SetCustomData(const CustomModelData& customModelData) { customModelData_ = customModelData; }

const CustomModelData& BuiltModelNDKImpl::GetCustomData() { return customModelData_; }

std::shared_ptr<IBuiltModel> CreateBuiltModelFromNDK() { return make_shared_nothrow<BuiltModelNDKImpl>(); }
} // namespace hiai
