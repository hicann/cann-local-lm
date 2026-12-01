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
#ifndef FRAMEWORK_TENSOR_BUFFER_H
#define FRAMEWORK_TENSOR_BUFFER_H
#include <cstddef>
#include <memory>

namespace hiai {
class IBuffer {
public:
    IBuffer() = default;
    virtual ~IBuffer() = default;

    virtual void* GetData() = 0;
    virtual size_t GetSize() const = 0;
};

// create empty buffer with [size] bytes long, buffer will release when IBuffer deconstruct
std::shared_ptr<IBuffer> CreateLocalBuffer(size_t size);

// create buffer from exist data, data must delete by user
std::shared_ptr<IBuffer> CreateLocalBuffer(void* data, size_t size, bool shouldOwn = false);
} // namespace hiai
#endif // FRAMEWORK_BUFFER_BUFFER_H
