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

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "securec.h"

namespace hiai {
std::atomic<uint64_t> BuiltModelNDKImpl::idGenerator_{0};

BuiltModelNDKImpl::BuiltModelNDKImpl() { builtModelId_ = idGenerator_.fetch_add(1); }

BuiltModelNDKImpl::BuiltModelNDKImpl(std::shared_ptr<OH_NNCompilation> builtModel, std::shared_ptr<IBuffer> modelBuffer)
    : nnCompilation_(std::move(builtModel)), modelBuffer_(modelBuffer), isCompiled_(nnCompilation_ != nullptr)
{
    builtModelId_ = idGenerator_.fetch_add(1);
}

BuiltModelNDKImpl::~BuiltModelNDKImpl() { ReleaseModelMapping(); }

void BuiltModelNDKImpl::ReleaseModelMapping()
{
    if (mappedData_ != nullptr && mappedSize_ > 0) {
#if defined(__linux__) || defined(__OHOS__)
        static_cast<void>(::madvise(mappedData_, mappedSize_, MADV_DONTNEED));
#endif
        ::munmap(mappedData_, mappedSize_);
        mappedData_ = nullptr;
        mappedSize_ = 0;
    }
#if defined(__linux__) || defined(__OHOS__)
    if (!modelPath_.empty()) {
        const int fd = ::open(modelPath_.c_str(), O_RDONLY);
        if (fd >= 0) {
            static_cast<void>(::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED));
            ::close(fd);
        }
    }
#endif
    modelBuffer_.reset();
    buffer_.reset();
}

std::shared_ptr<OH_NNCompilation> BuiltModelNDKImpl::GetNNCompilation() { return nnCompilation_; }

Status BuiltModelNDKImpl::EnsureCompiled()
{
    if (nnCompilation_ == nullptr) {
        CANN_LLM_LOGE("nnCompilation_ is null, return FAIL.");
        return hiai::FAILURE;
    }
    if (isCompiled_) {
        return SUCCESS;
    }
    if (HIAI_NDK_NNCompilation_Build(nnCompilation_.get()) != SUCCESS) {
        CANN_LLM_LOGE("HIAI_NDK_NNCompilation_Build failed");
        return FAILURE;
    }
    isCompiled_ = true;
    return SUCCESS;
}

namespace {
std::string GetModelNamefromModel(const std::shared_ptr<IBuffer> buffer)
{
    if (buffer->GetSize() < sizeof(ModelFileHeader) || buffer->GetData() == nullptr) {
        CANN_LLM_LOGW("size of buffer < size of modelheader");
        return "";
    }

    std::string namePrefix = "default_";
    // reinterpret_cast: raw buffer/ABI pointer conversion
    ModelFileHeader header = *reinterpret_cast<const ModelFileHeader*>(buffer->GetData());
    if (header.magic != MODEL_FILE_MAGIC_NUM) {
        return "";
    }
    // reinterpret_cast: raw buffer/ABI pointer conversion
    int32_t nameLen = static_cast<int32_t>(strlen(reinterpret_cast<const char*>(header.name)));
    // reinterpret_cast: raw buffer/ABI pointer conversion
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
        // reinterpret_cast: raw buffer/ABI pointer conversion
        reinterpret_cast<void*>(reinterpret_cast<char*>(outBuffer->GetData())), outBuffer->GetSize());
    if ((nnCompilation) == nullptr) {
        CANN_LLM_LOGE("nnCompilationnull, return FAIL.");
        return hiai::FAILURE;
    }

    nnCompilation_.reset(nnCompilation, [](OH_NNCompilation* p) { HIAI_NDK_NNCompilation_Destroy(&p); });
    if (nnCompilation_ == nullptr) {
        CANN_LLM_LOGE("nnCompilation_null, return FAIL.");
        return hiai::FAILURE;
    }
    isCompiled_ = false;

    modelName_ = GetModelNamefromModel(modelBuffer_);
    return SUCCESS;
}

namespace {

struct MappedModelState {
    void* mappedData = nullptr;
    size_t mappedSize = 0;
    std::shared_ptr<BaseBuffer> buffer;
    OH_NNCompilation* compilation = nullptr;
    std::string modelName;
};

bool TryOpenOfflineModelMmap(const char* file, MappedModelState& out)
{
    int fd = ::open(file, O_RDONLY);
    if (fd < 0) {
        return false;
    }
    struct stat st {};
    uint32_t magic = 0;
    const bool valid = ::fstat(fd, &st) == 0 && st.st_size > 0 &&
                       ::pread(fd, &magic, sizeof(magic), 0) == static_cast<ssize_t>(sizeof(magic)) &&
                       magic == MODEL_FILE_MAGIC_NUM;
    if (!valid) {
        ::close(fd);
        return false;
    }
    const size_t fileSize = static_cast<size_t>(st.st_size);
    void* mapped = ::mmap(nullptr, fileSize, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped != MAP_FAILED && mapped != nullptr) {
        out.mappedData = mapped;
        out.mappedSize = fileSize;
        out.compilation = HIAI_NDK_NNCompilation_ConstructWithOfflineModelBuffer(out.mappedData, out.mappedSize);
    } else {
        out.buffer = FileUtil::LoadToBuffer(file);
        if (out.buffer != nullptr) {
            out.compilation = HIAI_NDK_NNCompilation_ConstructWithOfflineModelBuffer(out.buffer->MutableData(),
                                                                                     out.buffer->GetSize());
        }
    }
    if (out.compilation == nullptr) {
        out.compilation = HIAI_NDK_NNCompilation_ConstructWithOfflineModelFile(file);
    }
    if (out.mappedData != nullptr && out.mappedSize >= sizeof(ModelFileHeader)) {
        // reinterpret_cast: raw buffer/ABI pointer conversion
        const auto header = *reinterpret_cast<const ModelFileHeader*>(out.mappedData);
        if (header.magic == MODEL_FILE_MAGIC_NUM) {
            // reinterpret_cast: raw buffer/ABI pointer conversion
            int32_t nameLen = static_cast<int32_t>(strnlen(reinterpret_cast<const char*>(header.name), 32));
            // reinterpret_cast: raw buffer/ABI pointer conversion
            out.modelName = "default_" + std::string(reinterpret_cast<const char*>(header.name), nameLen);
        }
    }
    return true;
}

} // namespace

Status BuiltModelNDKImpl::RestoreFromFile(const char* file)
{
    if (file == nullptr || std::string(file).empty() || nnCompilation_ != nullptr) {
        CANN_LLM_LOGE("RestoreFromFile: invalid file or already compiled, return FAIL.");
        return hiai::FAILURE;
    }

    if (CustomDataUtil::HasCustomData(file)) {
        buffer_ = FileUtil::LoadToBuffer(file);
        if (buffer_ == nullptr) {
            CANN_LLM_LOGE("buffer_ is null, return FAIL.");
            return hiai::FAILURE;
        }
        std::shared_ptr<hiai::IBuffer> buffer = CreateLocalBuffer(static_cast<void*>(buffer_->MutableData()),
                                                                  buffer_->GetSize(), false);
        return RestoreFromBuffer(buffer);
    }

    MappedModelState mappedState;
    if (TryOpenOfflineModelMmap(file, mappedState)) {
        mappedData_ = mappedState.mappedData;
        mappedSize_ = mappedState.mappedSize;
        buffer_ = std::move(mappedState.buffer);
        if (mappedState.compilation == nullptr) {
            ReleaseModelMapping();
            return FAILURE;
        }
        modelPath_ = std::string(file);
        nnCompilation_.reset(mappedState.compilation, [](OH_NNCompilation* p) { HIAI_NDK_NNCompilation_Destroy(&p); });
        isCompiled_ = false;
        if (!mappedState.modelName.empty()) {
            modelName_ = std::move(mappedState.modelName);
        }
        return SUCCESS;
    }

    modelPath_ = std::string(file);
    OH_NNCompilation* compilation = HIAI_NDK_NNCompilation_ConstructForCache();
    if (compilation == nullptr) {
        CANN_LLM_LOGE("compilation is null, return FAIL.");
        return hiai::FAILURE;
    }
    HIAI_NDK_NNCompilation_SetCache(compilation, modelPath_.c_str(), 0);
    nnCompilation_.reset(compilation, [](OH_NNCompilation* p) { HIAI_NDK_NNCompilation_Destroy(&p); });
    isCompiled_ = false;
    return SUCCESS;
}

std::shared_ptr<OH_NNExecutor> BuiltModelNDKImpl::GetExecutor() const
{
    if (nnCompilation_ == nullptr) {
        CANN_LLM_LOGE("please restore or build first.");
        return nullptr;
    }

    if (const_cast<BuiltModelNDKImpl*>(this)->EnsureCompiled() != SUCCESS) {
        return nullptr;
    }

    // reinterpret_cast: raw buffer/ABI pointer conversion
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
        const_cast<BuiltModelNDKImpl*>(this)->ReleaseModelMapping();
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
