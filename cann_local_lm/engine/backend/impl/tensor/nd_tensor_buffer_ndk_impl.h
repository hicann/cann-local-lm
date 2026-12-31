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
#ifndef FRAMEWORK_BUFFER_ND_TENSOR_BUFFER_NDK_IMPL_H
#define FRAMEWORK_BUFFER_ND_TENSOR_BUFFER_NDK_IMPL_H
#include <functional>
#include <memory>

#include "tensor/nd_tensor_buffer.h"
#include "neural_network_runtime/neural_network_core.h"

namespace hiai {

class NDTensorBufferNDKImpl : public INDTensorBuffer {
public:
    explicit NDTensorBufferNDKImpl(NN_Tensor* nnTensor);
    NDTensorBufferNDKImpl(NN_Tensor* nnTensor, const NDTensorDesc& desc);
    NDTensorBufferNDKImpl(NN_Tensor* nnTensor, const NDTensorDesc& desc, std::shared_ptr<void> backingOwner,
                          bool blobBacked = true, const void* backingRoot = nullptr);
    ~NDTensorBufferNDKImpl() override;
    NDTensorBufferNDKImpl(NDTensorBufferNDKImpl&&) noexcept = delete;
    NDTensorBufferNDKImpl& operator=(NDTensorBufferNDKImpl&&) noexcept = delete;

    NN_Tensor* GetNNTensor();
    bool IsKv35() const noexcept { return kv35Mode_ != Kv35Mode::Off; }
    size_t Kv35Committed() const noexcept { return kv35CommittedLen_; }
    bool EnsureKv35Length(size_t neededLen);
    bool CompleteKv35();

    int GetResidentFd();
    bool FlushHostWrites();
    Status ResizeKVCache(size_t size);
    void MarkDeviceWrite() { pendingInvalidate_ = true; }

    void* GetData() override;

    size_t GetSize() const override;

    const NDTensorDesc& GetTensorDesc() const override { return desc_; }

    void SetCacheStatus(uint8_t status) override;

    uint8_t GetCacheStatus() override;

    bool IsBlobBacked() const noexcept { return blobBacked_; }

    const void* BackingIdentity() const noexcept { return backingRoot_ != nullptr ? backingRoot_ : this; }

    void* PeekData() const noexcept { return cachedDataPtr_; }

#ifdef AI_SUPPORT_DECODER_OFFLOAD
    int32_t GetFd() { return -1; }
    void* GetImpl() { return nullptr; }
#endif

private:
    NDTensorBufferNDKImpl(const NDTensorBufferNDKImpl&) = delete;
    NDTensorBufferNDKImpl& operator=(const NDTensorBufferNDKImpl&) = delete;

private:
    bool SyncDeviceWrites();
    friend std::shared_ptr<INDTensorBuffer> TryCreateKv35Codes(const NDTensorDesc&, Kv35Mode);
    bool CommitKv35(size_t targetLen);
    Kv35Mode kv35Mode_{Kv35Mode::Off};
    size_t kv35Capacity_{0};
    size_t kv35CommittedLen_{0};

    NDTensorDesc desc_;
    NN_Tensor* nnTensor_{nullptr};
    std::shared_ptr<void> backingOwner_;
    const void* backingRoot_{nullptr};
    bool blobBacked_{false};
    void* cachedDataPtr_{nullptr};
    mutable size_t cachedSize_{0};
    mutable bool hasCachedSize_{false};
    int16_t cachedCacheStatus_{-1};
    int residentFd_{-1};
    bool hostAccessed_{true};
    bool pendingInvalidate_{false};
};
} // namespace hiai

#endif
