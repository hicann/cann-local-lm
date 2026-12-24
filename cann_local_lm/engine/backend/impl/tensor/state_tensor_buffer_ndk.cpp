// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "tensor/nd_tensor_buffer.h"
#include "securec.h"

namespace hiai {
std::shared_ptr<INDTensorBuffer> CreateStateTensorBuffer(const NDTensorDesc& desc)
{
    auto buffer = CreateNDTensorBuffer(desc);
    return buffer && buffer->GetData() ? buffer : nullptr;
}

Status SetStateTensorBufferZero(INDTensorBuffer& tensor, size_t offset, size_t bytes)
{
    if (offset > tensor.GetSize() || bytes > tensor.GetSize() - offset) {
        return INVALID_PARAM;
    }
    if (bytes == 0) {
        return SUCCESS;
    }
    auto* data = static_cast<uint8_t*>(tensor.GetData());
    return data && memset_s(data + offset, bytes, 0, bytes) == EOK ? SUCCESS : FAILURE;
}
} // namespace hiai
