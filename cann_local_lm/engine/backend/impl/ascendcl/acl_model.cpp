// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "acl_tensor.h"

#include <limits>
#include "file_util.h"
#include "infra/log.h"
#include "model_manager/model_manager.h"

namespace hiai {
namespace {
bool Describe(aclmdlDesc* desc, bool output, int32_t deviceId, std::vector<NDTensorDesc>& tensors,
              std::vector<size_t>& sizes)
{
    tensors.clear();
    sizes.clear();
    const size_t count = output ? aclmdlGetNumOutputs(desc) : aclmdlGetNumInputs(desc);
    for (size_t i = 0; i < count; ++i) {
        aclmdlIODims dims{};
        const auto status = output ? aclmdlGetOutputDims(desc, i, &dims) : aclmdlGetInputDims(desc, i, &dims);
        const auto* name = output ? aclmdlGetOutputNameByIndex(desc, i) : aclmdlGetInputNameByIndex(desc, i);
        const auto size = output ? aclmdlGetOutputSizeByIndex(desc, i) : aclmdlGetInputSizeByIndex(desc, i);
        const auto type = output ? aclmdlGetOutputDataType(desc, i) : aclmdlGetInputDataType(desc, i);
        NDTensorDesc tensor;
        tensor.dataType = FromAclType(type);
        if (!AclOk(status, "get tensor dimensions") || !name || size == 0 || tensor.dataType == DataType::RESERVED) {
            CANN_LLM_LOGE("unsupported OM tensor descriptor (output=%d, index=%zu, type=%d)", output, i, type);
            return false;
        }
        tensor.tensorName = name;
        tensor.deviceId = deviceId;
        const auto format = output ? aclmdlGetOutputFormat(desc, i) : aclmdlGetInputFormat(desc, i);
        switch (format) {
            case ACL_FORMAT_ND:
                tensor.format = Format::ND;
                break;
            case ACL_FORMAT_NCHW:
                tensor.format = Format::NCHW;
                break;
            case ACL_FORMAT_NHWC:
                tensor.format = Format::NHWC;
                break;
            default:
                CANN_LLM_LOGE("unsupported OM tensor format %d for %s", format, name);
                return false;
        }
        for (size_t j = 0; j < dims.dimCount; ++j) {
            if (dims.dims[j] <= 0 || dims.dims[j] > std::numeric_limits<int32_t>::max()) {
                CANN_LLM_LOGE("unsupported OM tensor dimension for %s", name);
                return false;
            }
            tensor.dims.push_back(static_cast<int32_t>(dims.dims[j]));
        }
        tensors.push_back(std::move(tensor));
        sizes.push_back(size);
    }
    return count > 0;
}

class AclBuiltModel final : public IBuiltModel {
public:
    Status RestoreFromFile(const char* file) override
    {
        if (!file || !*file) {
            return INVALID_PARAM;
        }
        path_ = file;
        buffer_.reset();
        return SUCCESS;
    }
    Status RestoreFromBuffer(const std::shared_ptr<IBuffer>& buffer) override
    {
        if (!buffer || !buffer->GetData() || !buffer->GetSize()) {
            return INVALID_PARAM;
        }
        buffer_ = buffer;
        path_.clear();
        return SUCCESS;
    }
    void SetName(const std::string&) override {}
    std::vector<NDTensorDesc> GetInputTensorDescs() const override { return inputs; }
    std::vector<NDTensorDesc> GetOutputTensorDescs() const override { return outputs; }
    void SetCustomData(const CustomModelData& data) override { customData_ = data; }
    const CustomModelData& GetCustomData() override { return customData_; }

    bool Load(const std::string& weights, uint32_t& modelId) const
    {
        if (weights.empty()) {
            if (!path_.empty()) {
                return AclOk(aclmdlLoadFromFile(path_.c_str(), &modelId), "aclmdlLoadFromFile");
            }
            return buffer_ &&
                   AclOk(aclmdlLoadFromMem(buffer_->GetData(), buffer_->GetSize(), &modelId), "aclmdlLoadFromMem");
        }

        // The file loader resolves external weights relative to the OM. An explicit weight
        // directory is an option of the memory loader, including for an OM supplied by path.
        auto buffer = buffer_ ? buffer_ : FileUtil::LoadToBuffer(path_);
        if (!buffer) {
            return false;
        }
        using Config = std::unique_ptr<aclmdlConfigHandle, decltype(&aclmdlDestroyConfigHandle)>;
        Config config(aclmdlCreateConfigHandle(), aclmdlDestroyConfigHandle);
        const size_t loadType = ACL_MDL_LOAD_FROM_MEM;
        const void* address = buffer->GetData();
        const size_t size = buffer->GetSize();
        const char* weightPath = weights.c_str();
        return config &&
               AclOk(aclmdlSetConfigOpt(config.get(), ACL_MDL_LOAD_TYPE_SIZET, &loadType, sizeof(loadType)),
                     "set model load type") &&
               AclOk(aclmdlSetConfigOpt(config.get(), ACL_MDL_MEM_ADDR_PTR, &address, sizeof(address)),
                     "set model address") &&
               AclOk(aclmdlSetConfigOpt(config.get(), ACL_MDL_MEM_SIZET, &size, sizeof(size)), "set model size") &&
               AclOk(aclmdlSetConfigOpt(config.get(), ACL_MDL_WEIGHT_PATH_PTR, &weightPath, sizeof(weightPath)),
                     "set model weight path") &&
               AclOk(aclmdlLoadWithConfig(config.get(), &modelId), "aclmdlLoadWithConfig");
    }

    std::vector<NDTensorDesc> inputs;
    std::vector<NDTensorDesc> outputs;

private:
    std::string path_;
    std::shared_ptr<IBuffer> buffer_;
    CustomModelData customData_;
};

class Dataset {
public:
    ~Dataset() { Clear(); }
    void Clear()
    {
        sizes.clear();
        if (!dataset_) {
            return;
        }
        for (size_t i = 0; i < aclmdlGetDatasetNumBuffers(dataset_); ++i) {
            AclOk(aclDestroyDataBuffer(aclmdlGetDatasetBuffer(dataset_, i)), "aclDestroyDataBuffer");
        }
        AclOk(aclmdlDestroyDataset(dataset_), "aclmdlDestroyDataset");
        dataset_ = nullptr;
    }
    aclmdlDataset* Get() const { return dataset_; }

    bool Bind(const std::vector<std::shared_ptr<INDTensorBuffer>>& tensors, bool output, int32_t deviceId)
    {
        if (sizes.size() != tensors.size()) {
            return false;
        }
        if (!dataset_) {
            dataset_ = aclmdlCreateDataset();
        }
        if (!dataset_) {
            return false;
        }
        for (size_t i = 0; i < tensors.size(); ++i) {
            auto* tensor = dynamic_cast<AclTensor*>(tensors[i].get());
            if (!tensor || sizes[i] != tensor->GetSize()) {
                CANN_LLM_LOGE("OM tensor mismatch (output=%d, index=%zu, expected=%zu, actual=%zu)", output, i,
                              sizes[i], tensor ? tensor->GetSize() : 0);
                return false;
            }
            if (tensor->GetTensorDesc().deviceId != deviceId) {
                CANN_LLM_LOGE("tensor %zu belongs to device %d, expected %d", i, tensor->GetTensorDesc().deviceId,
                              deviceId);
                return false;
            }
            void* ptr = tensor->DevicePtr(output);
            if (!BindBuffer(i, ptr, sizes[i])) {
                return false;
            }
            if (!output && !tensor->IsState() &&
                !AclOk(aclrtMemcpy(ptr, sizes[i], tensor->GetData(), sizes[i], ACL_MEMCPY_HOST_TO_DEVICE),
                       "copy input")) {
                return false;
            }
        }
        return true;
    }

    std::vector<size_t> sizes;

private:
    bool BindBuffer(size_t i, void* ptr, size_t size)
    {
        if (i < aclmdlGetDatasetNumBuffers(dataset_)) {
            return AclOk(aclUpdateDataBuffer(aclmdlGetDatasetBuffer(dataset_, i), ptr, size), "aclUpdateDataBuffer");
        }
        auto* buffer = aclCreateDataBuffer(ptr, size);
        if (!buffer) {
            return false;
        }
        if (!AclOk(aclmdlAddDatasetBuffer(dataset_, buffer), "aclmdlAddDatasetBuffer")) {
            aclDestroyDataBuffer(buffer);
            return false;
        }
        return true;
    }

    aclmdlDataset* dataset_ = nullptr;
};

class AclModelManager final : public IModelManager {
public:
    ~AclModelManager() override { DeInit(); }
    Status Init(const ModelInitOptions& options, const std::shared_ptr<IBuiltModel>& builtModel,
                const std::shared_ptr<IModelManagerListener>& listener) override
    {
        if (loaded_ || listener || options.shareWeightsModelId != 0) {
            return UNSUPPORTED;
        }
        auto built = std::dynamic_pointer_cast<AclBuiltModel>(builtModel);
        if (!built) {
            return INVALID_PARAM;
        }
        AclContextScope context;
        if (!context || !built->Load(options.weightDir, modelId_)) {
            return FAILURE;
        }
        context_ = context.Handle();
        loaded_ = true;
        using Desc = std::unique_ptr<aclmdlDesc, decltype(&aclmdlDestroyDesc)>;
        Desc desc(aclmdlCreateDesc(), aclmdlDestroyDesc);
        if (!desc || !AclOk(aclmdlGetDesc(desc.get(), modelId_), "aclmdlGetDesc") ||
            !Describe(desc.get(), false, context.DeviceId(), built->inputs, inputs_.sizes) ||
            !Describe(desc.get(), true, context.DeviceId(), built->outputs, outputs_.sizes)) {
            DeInit();
            return FAILURE;
        }
        weightDir_ = options.weightDir;
        return SUCCESS;
    }

    Status Run(const std::vector<std::shared_ptr<INDTensorBuffer>>& inputs,
               std::vector<std::shared_ptr<INDTensorBuffer>>& outputs) override
    {
        if (!loaded_) {
            return UNINITIALIZED;
        }
        AclContextScope context(context_);
        if (!context || !inputs_.Bind(inputs, false, context.DeviceId()) ||
            !outputs_.Bind(outputs, true, context.DeviceId()) ||
            !AclOk(aclmdlExecute(modelId_, inputs_.Get(), outputs_.Get()), "aclmdlExecute")) {
            return FAILURE;
        }
        for (const auto& output : outputs) {
            auto& tensor = static_cast<AclTensor&>(*output);
            if (!tensor.IsState() && !AclOk(aclrtMemcpy(tensor.GetData(), tensor.GetSize(), tensor.DevicePtr(true),
                                                        tensor.GetSize(), ACL_MEMCPY_DEVICE_TO_HOST),
                                            "copy output")) {
                return FAILURE;
            }
        }
        // Commit only after execution and all host results succeed. Each context tensor owns its own banks.
        for (const auto& output : outputs) {
            auto& tensor = static_cast<AclTensor&>(*output);
            if (tensor.IsState()) {
                tensor.Commit();
            }
        }
        return SUCCESS;
    }

    void DeInit() override
    {
        if (!loaded_) {
            return;
        }
        AclContextScope context(context_);
        inputs_.Clear();
        outputs_.Clear();
        if (context) {
            AclOk(aclmdlUnload(modelId_), "aclmdlUnload");
        }
        loaded_ = false;
        context_.reset();
    }

    // AscendCL loaded the external weights with the model. Zero denotes no NDK weight-sharing handle.
    uint32_t GetModelID() override { return 0; }
    Status InitWeights(const std::string& dir) override { return loaded_ && dir == weightDir_ ? SUCCESS : FAILURE; }
    Status DeinitWeights() override { return SUCCESS; }
    Status GetWeightBuffer(const std::string&, std::shared_ptr<IBuffer>&) override { return UNSUPPORTED; }
    Status FlushWeight(const std::string&, size_t, size_t) override { return UNSUPPORTED; }
    Status UpdateWeight(const std::string&, size_t, size_t, const void*) override { return UNSUPPORTED; }
    Status ReleaseMemory(MemoryMode) override { return UNSUPPORTED; }
    Status RecoverMemory(MemoryMode) override { return UNSUPPORTED; }

private:
    bool loaded_ = false;
    uint32_t modelId_ = 0;
    std::shared_ptr<AclDeviceContext> context_;
    std::string weightDir_;
    Dataset inputs_;
    Dataset outputs_;
};
} // namespace

std::shared_ptr<IBuiltModel> CreateBuiltModel() { return std::make_shared<AclBuiltModel>(); }

std::shared_ptr<IModelManager> CreateModelManager() { return std::make_shared<AclModelManager>(); }
} // namespace hiai
