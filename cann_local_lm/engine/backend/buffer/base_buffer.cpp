// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
 */
#include "base_buffer.h"
#include <new>
#include "securec.h"
#include "infra/log.h"
// inc
#include "infra/securestl.h"
#include "infra/assertion.h"

namespace hiai {
BaseBuffer::BaseBuffer() {}

BaseBuffer::BaseBuffer(const BaseBuffer& other)
{
    if (!other.isOwner_) {
        isOwner_ = other.isOwner_;
        data_ = other.data_;
        size_ = other.size_;
    } else {
        isOwner_ = false;
        data_ = nullptr;
        size_ = 0;
        CopyFrom(other.data_, other.size_);
    }
}

BaseBuffer::BaseBuffer(uint8_t* data, size_t size, bool shouldOwn) : isOwner_(shouldOwn), data_(data), size_(size) {}

BaseBuffer::BaseBuffer(uint8_t* data, size_t size, std::function<void(uint8_t*)> freeFunc)
    : data_(data), size_(size), freeFunc_(freeFunc)
{
    isOwner_ = true;
}

BaseBuffer::~BaseBuffer() { Clear(); }

bool BaseBuffer::Init(size_t size, uint8_t defaultVal)
{
    if (size == 0) {
        return false;
    }

    Clear();

    data_ = new (std::nothrow) uint8_t[size];
    if (data_ == nullptr) {
        CANN_LLM_LOGE("new failed.");
        return false;
    }
    if (memset_s(data_, size, defaultVal, size) != EOK) {
        CANN_LLM_LOGE("buffer memset failed.");
        delete[] data_;
        data_ = nullptr;
        return false;
    }

    size_ = size;
    isOwner_ = true;
    return true;
}

bool BaseBuffer::CopyFrom(const uint8_t* data, size_t size)
{
    if (data == nullptr || size == 0) {
        return false;
    }

    Clear();

    data_ = new (std::nothrow) uint8_t[size];
    if (data_ == nullptr) {
        CANN_LLM_LOGE("new failed.");
        return false;
    }
    if (memcpy_s(data_, size, data, size) != EOK) {
        CANN_LLM_LOGE("buffer memset failed.");
        delete[] data_;
        data_ = nullptr;
        return false;
    }

    size_ = size;
    isOwner_ = true;
    return true;
}

void BaseBuffer::SetData(uint8_t* data, size_t size, bool shouldOwn)
{
    Clear();

    data_ = data;
    size_ = size;
    isOwner_ = shouldOwn;
}

const uint8_t* BaseBuffer::GetData() const { return data_; }

void* BaseBuffer::GetData() { return data_; }

uint8_t* BaseBuffer::MutableData() { return data_; }

size_t BaseBuffer::GetSize() const { return size_; }

void BaseBuffer::Clear()
{
    if (!isOwner_ || data_ == nullptr) {
        return;
    }

    if (freeFunc_ != nullptr) {
        freeFunc_(data_);
    } else {
        delete[] data_;
    }

    data_ = nullptr;
    size_ = 0;
}

// 原实现位于 support/buffer/local_buffer.cpp（LocalBuffer 纯适配器已并入 BaseBuffer）
std::shared_ptr<IBuffer> CreateLocalBuffer(size_t size)
{
    if (!(size > 0)) {
        CANN_LLM_LOGE("%s is false, return %s.", "size > 0", "nullptr");
        return nullptr;
    }

    std::shared_ptr<BaseBuffer> buffer = make_shared_nothrow<BaseBuffer>();
    if ((buffer) == nullptr) {
        CANN_LLM_LOGE("buffernull, return FAIL.");
        return nullptr;
    }

    if (!buffer->Init(size)) {
        return nullptr;
    }
    return buffer;
}

std::shared_ptr<IBuffer> CreateLocalBuffer(void* data, size_t size, bool shouldOwn)
{
    if (!(data != nullptr && size > 0)) {
        CANN_LLM_LOGE("%s is false, return %s.", "data != nullptr && size > 0", "nullptr");
        return nullptr;
    }

    std::shared_ptr<BaseBuffer> buffer = make_shared_nothrow<BaseBuffer>();
    if ((buffer) == nullptr) {
        CANN_LLM_LOGE("buffernull, return FAIL.");
        return nullptr;
    }

    buffer->SetData(static_cast<uint8_t*>(data), size, shouldOwn);
    return buffer;
}
} // namespace hiai
