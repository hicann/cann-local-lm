// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "ndk_create_itf.h"
#include "infra/log.h"

namespace hiai {
std::shared_ptr<INDTensorBuffer> CreateNDTensorBuffer(const NDTensorDesc& tensorDesc)
{
    return CreateNDTensorBufferFromNDK(tensorDesc);
}

std::shared_ptr<INDTensorBuffer> CreateNDTensorBuffer(const NDTensorDesc& tensorDesc, const void* data, size_t dataSize)
{
    return CreateNDTensorBufferFromNDK(tensorDesc, data, dataSize);
}

std::shared_ptr<INDTensorBuffer> CreateNDTensorBufferNoCopy(const NDTensorDesc& tensorDesc, const void* data,
                                                            size_t dataSize)
{
    static_cast<void>(tensorDesc);
    static_cast<void>(data);
    static_cast<void>(dataSize);
    CANN_LLM_LOGE("Not Support.");
    return nullptr;
}

std::shared_ptr<INDTensorBuffer> CreateNDTensorBuffer(const NDTensorDesc& tensorDesc, const NativeHandle& handle)
{
    return CreateNDTensorBufferFromNDK(tensorDesc, handle);
}

std::shared_ptr<INDTensorBuffer> CreateKVCacheBuffer(const NDTensorDesc& tensorDesc, size_t kvCacheNum, size_t tileSize)
{
    return CreateKVCacheBufferFromNDK(tensorDesc, kvCacheNum, tileSize);
}

Status ResizeKVCacheBuffer(const std::shared_ptr<INDTensorBuffer>& tensor, size_t size)
{
    return ResizeKVCacheBufferFromNDK(tensor, size);
}
} // namespace hiai
