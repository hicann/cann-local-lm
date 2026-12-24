// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "acl_tensor.h"

#include <limits>
#include <map>
#include <mutex>
#include "infra/log.h"
#include "securec.h"

namespace hiai {
bool AclOk(aclError result, const char* operation)
{
    if (result != ACL_SUCCESS) {
        CANN_LLM_LOGE("AscendCL: %s failed (%d)", operation, result);
        return false;
    }
    return true;
}

struct AclDeviceContext {
    int32_t deviceId = -1;
    aclrtContext native = nullptr;
    ~AclDeviceContext();
};

namespace {
class DeviceContexts {
public:
    static DeviceContexts& Instance()
    {
        static DeviceContexts devices;
        return devices;
    }

    std::shared_ptr<AclDeviceContext> Acquire(int32_t deviceId, aclrtContext& previous)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (live_ == 0) {
            const auto init = aclInit(nullptr);
            if (init != ACL_ERROR_REPEAT_INITIALIZE && !AclOk(init, "aclInit")) {
                return nullptr;
            }
        }
        aclrtGetCurrentContext(&previous);
        if (deviceId < 0) {
            deviceId = 0;
            if (previous && !AclOk(aclrtGetDevice(&deviceId), "aclrtGetDevice")) {
                ReleaseRuntimeIfIdle();
                return nullptr;
            }
        }
        auto& entry = devices_[deviceId];
        if (auto existing = entry.lock()) {
            return existing;
        }
        auto device = std::make_shared<AclDeviceContext>();
        if (!AclOk(aclrtCreateContext(&device->native, deviceId), "aclrtCreateContext")) {
            ReleaseRuntimeIfIdle();
            return nullptr;
        }
        device->deviceId = deviceId;
        ++live_;
        entry = device;
        return device;
    }

    void Release(aclrtContext context)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        AclOk(aclrtDestroyContext(context), "aclrtDestroyContext");
        --live_;
        ReleaseRuntimeIfIdle();
    }

private:
    void ReleaseRuntimeIfIdle()
    {
        // A repeated aclInit also acquires a reference. Leave other ACL users' references intact.
        if (live_ == 0) {
            AclOk(aclFinalizeReference(nullptr), "aclFinalizeReference");
        }
    }
    std::mutex mutex_;
    std::map<int32_t, std::weak_ptr<AclDeviceContext>> devices_;
    size_t live_ = 0;
};

struct TypeMapping {
    DataType tensor;
    aclDataType acl;
};

constexpr TypeMapping TYPES[] = {
    {DataType::BOOL, ACL_BOOL},   {DataType::INT8, ACL_INT8},       {DataType::UINT8, ACL_UINT8},
    {DataType::INT16, ACL_INT16}, {DataType::FLOAT16, ACL_FLOAT16}, {DataType::BFLOAT16, ACL_BF16},
    {DataType::INT32, ACL_INT32}, {DataType::UINT32, ACL_UINT32},   {DataType::FLOAT32, ACL_FLOAT},
    {DataType::INT64, ACL_INT64}, {DataType::DOUBLE, ACL_DOUBLE},
};

size_t ElementSize(DataType type)
{
    for (const auto& entry : TYPES) {
        if (entry.tensor == type) {
            return aclDataTypeSize(entry.acl);
        }
    }
    return 0;
}

std::shared_ptr<AclTensor> AllocateTensor(const NDTensorDesc& desc, bool state)
{
    size_t size = ElementSize(desc.dataType);
    if (size == 0) {
        return nullptr;
    }
    for (auto dim : desc.dims) {
        if (dim <= 0 || size > std::numeric_limits<size_t>::max() / static_cast<size_t>(dim)) {
            return nullptr;
        }
        size *= static_cast<size_t>(dim);
    }
    auto tensor = std::make_shared<AclTensor>(desc, size);
    return tensor->Allocate(state) ? tensor : nullptr;
}
} // namespace

DataType FromAclType(aclDataType type)
{
    for (const auto& entry : TYPES) {
        if (entry.acl == type) {
            return entry.tensor;
        }
    }
    return DataType::RESERVED;
}

AclDeviceContext::~AclDeviceContext()
{
    if (deviceId >= 0) {
        DeviceContexts::Instance().Release(native);
    }
}

AclContextScope::AclContextScope(int32_t deviceId)
{
    context_ = DeviceContexts::Instance().Acquire(deviceId, previous_);
    Bind();
}

AclContextScope::AclContextScope(std::shared_ptr<AclDeviceContext> context) : context_(std::move(context))
{
    aclrtGetCurrentContext(&previous_);
    Bind();
}

int32_t AclContextScope::DeviceId() const { return context_->deviceId; }

void AclContextScope::Bind()
{
    if (!context_) {
        return;
    }
    if (previous_ == context_->native) {
        previous_ = nullptr;
        active_ = true;
    } else {
        active_ = AclOk(aclrtSetCurrentContext(context_->native), "aclrtSetCurrentContext");
    }
}

AclContextScope::~AclContextScope()
{
    if (active_ && previous_ != nullptr) {
        AclOk(aclrtSetCurrentContext(previous_), "restore context");
    }
}

bool AclTensor::Allocate(bool state)
{
    AclContextScope context(desc_.deviceId);
    if (!context || !AclOk(aclrtMalloc(&device_[0], size_, ACL_MEM_MALLOC_NORMAL_ONLY), "allocate tensor")) {
        return false;
    }
    desc_.deviceId = context.DeviceId();
    context_ = context.Handle();
    if (state) {
        return AclOk(aclrtMalloc(&device_[1], size_, ACL_MEM_MALLOC_NORMAL_ONLY), "allocate next state");
    }
    host_.resize(size_);
    return true;
}

AclTensor::~AclTensor()
{
    if (!device_[0]) {
        return;
    }
    AclContextScope context(context_);
    for (void* ptr : device_) {
        if (context && ptr != nullptr) {
            AclOk(aclrtFree(ptr), "aclrtFree");
        }
    }
}

Status SetStateTensorBufferZero(INDTensorBuffer& tensor, size_t offset, size_t bytes)
{
    auto* state = dynamic_cast<AclTensor*>(&tensor);
    if (!state || !state->IsState() || offset > tensor.GetSize() || bytes > tensor.GetSize() - offset) {
        return INVALID_PARAM;
    }
    if (bytes == 0) {
        return SUCCESS;
    }
    AclContextScope context(state->GetTensorDesc().deviceId);
    auto* start = static_cast<uint8_t*>(state->DevicePtr(false)) + offset;
    return context && AclOk(aclrtMemset(start, bytes, 0, bytes), "zero state") ? SUCCESS : FAILURE;
}

std::shared_ptr<INDTensorBuffer> CreateStateTensorBuffer(const NDTensorDesc& desc)
{
    return AllocateTensor(desc, true);
}

std::shared_ptr<INDTensorBuffer> CreateNDTensorBuffer(const NDTensorDesc& desc) { return AllocateTensor(desc, false); }

std::shared_ptr<INDTensorBuffer> CreateNDTensorBuffer(const NDTensorDesc& desc, const void* data, size_t size)
{
    auto tensor = CreateNDTensorBuffer(desc);
    if (!tensor || tensor->GetSize() != size || memcpy_s(tensor->GetData(), size, data, size) != EOK) {
        return nullptr;
    }
    return tensor;
}

std::shared_ptr<INDTensorBuffer> CreateNDTensorBufferNoCopy(const NDTensorDesc&, const void*, size_t)
{
    return nullptr;
}

std::shared_ptr<INDTensorBuffer> CreateNDTensorBuffer(const NDTensorDesc&, const NativeHandle&) { return nullptr; }

std::shared_ptr<INDTensorBuffer> CreateKVCacheBuffer(const NDTensorDesc&, size_t, size_t) { return nullptr; }

Status ResizeKVCacheBuffer(const std::shared_ptr<INDTensorBuffer>&, size_t) { return UNSUPPORTED; }
} // namespace hiai
