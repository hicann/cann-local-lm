// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef CANN_LM_ENGINE_BACKEND_ASCENDCL_TENSOR_H
#define CANN_LM_ENGINE_BACKEND_ASCENDCL_TENSOR_H

#include <acl/acl.h>
#include "tensor/nd_tensor_buffer.h"

namespace hiai {
DataType FromAclType(aclDataType type);
bool AclOk(aclError result, const char* operation);

// Model loading and the scheduler's worker thread must use the same ACL context.
struct AclDeviceContext;
class AclContextScope {
public:
    explicit AclContextScope(int32_t deviceId = -1);
    explicit AclContextScope(std::shared_ptr<AclDeviceContext> context);
    int32_t DeviceId() const;
    const std::shared_ptr<AclDeviceContext>& Handle() const { return context_; }
    ~AclContextScope();
    explicit operator bool() const { return active_; }
    AclContextScope(const AclContextScope&) = delete;
    AclContextScope& operator=(const AclContextScope&) = delete;

private:
    void Bind();
    std::shared_ptr<AclDeviceContext> context_;
    aclrtContext previous_ = nullptr;
    bool active_ = false;
};

class AclTensor final : public INDTensorBuffer {
public:
    AclTensor(const NDTensorDesc& desc, size_t size) : desc_(desc), size_(size) {}
    ~AclTensor() override;
    bool Allocate(bool state);
    bool IsState() const { return device_[1] != nullptr; }
    void* DevicePtr(bool output) const { return device_[IsState() && output ? 1 : 0]; }
    void Commit() { std::swap(device_[0], device_[1]); }
    void* GetData() override { return host_.empty() ? nullptr : host_.data(); }
    size_t GetSize() const override { return size_; }
    const NDTensorDesc& GetTensorDesc() const override { return desc_; }
    void SetCacheStatus(uint8_t status) override { cacheStatus_ = status; }
    uint8_t GetCacheStatus() override { return cacheStatus_; }

private:
    NDTensorDesc desc_;
    std::shared_ptr<AclDeviceContext> context_;
    size_t size_;
    void* device_[2]{};
    std::vector<uint8_t> host_;
    uint8_t cacheStatus_ = 0;
};
} // namespace hiai
#endif
