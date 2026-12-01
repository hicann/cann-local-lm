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
#include "customdata_util.h"

#include <cstring>

#include "securec.h"
#include "infra/log.h"
#include "base_buffer.h"
#include "file_util.h"
// src/framework/inc
#include "infra/assertion.h"
#include "types.h"

namespace hiai {
bool CheckOffsetValid(const std::shared_ptr<IBuffer>& buffer, size_t offset) { return offset <= buffer->GetSize(); }

namespace {
bool ReadCustomField(const std::shared_ptr<IBuffer>& buffer, size_t& offset, std::string& value)
{
    const size_t size = buffer->GetSize();
    if (offset > size || size - offset < sizeof(int32_t) || !buffer->GetData()) {
        return false;
    }
    const auto* data = static_cast<const char*>(buffer->GetData());
    int32_t length = 0;
    if (memcpy_s(&length, sizeof(length), data + offset, sizeof(length)) != EOK) {
        CANN_LLM_LOGE("custom data length copy failed");
        return false;
    }
    offset += sizeof(length);
    if (length <= 0 || static_cast<size_t>(length) > size - offset) {
        CANN_LLM_LOGE("invalid custom data field length: %d", length);
        return false;
    }
    value.assign(data + offset, static_cast<size_t>(length));
    offset += static_cast<size_t>(length);
    return true;
}
} // namespace

std::shared_ptr<IBuffer> SplitCustomData(const std::shared_ptr<IBuffer>& buffer, CustomModelData& customModelData)
{
    size_t offset = std::strlen(CUST_DATA_TAG) + sizeof(int32_t);
    if (!ReadCustomField(buffer, offset, customModelData.type) ||
        !ReadCustomField(buffer, offset, customModelData.value)) {
        return nullptr;
    }
    const size_t size = buffer->GetSize() - offset;
    if (size == 0) {
        CANN_LLM_LOGE("custom data has no model payload");
        return nullptr;
    }
    auto output = CreateLocalBuffer(size);
    if (!output || memcpy_s(output->GetData(), output->GetSize(), static_cast<const char*>(buffer->GetData()) + offset,
                            size) != EOK) {
        CANN_LLM_LOGE("custom model payload copy failed");
        return nullptr;
    }
    return output;
}

std::shared_ptr<IBuffer> CustomDataUtil::GetModelData(const std::shared_ptr<IBuffer>& buffer,
                                                      CustomModelData& customModelData)
{
    if (!(buffer->GetSize() > strlen(CUST_DATA_TAG))) {
        CANN_LLM_LOGE("%s is false, return %s.", "buffer->GetSize() > strlen(CUST_DATA_TAG)", "nullptr");
        return nullptr;
    }
    if ((buffer->GetData()) == nullptr) {
        CANN_LLM_LOGE("buffer->GetData()null, return FAIL.");
        return nullptr;
    }

    if (strncmp(static_cast<const char*>(buffer->GetData()), static_cast<const char*>(CUST_DATA_TAG),
                strlen(CUST_DATA_TAG)) == 0) {
        return SplitCustomData(buffer, customModelData);
    }

    return buffer;
}

bool CustomDataUtil::HasCustomData(const char* file)
{
    std::shared_ptr<BaseBuffer> buffer = FileUtil::LoadToBuffer(file, strlen(CUST_DATA_TAG));
    if (!(buffer != nullptr && buffer->GetSize() == strlen(CUST_DATA_TAG))) {
        CANN_LLM_LOGE("%s is false, return %s.", "buffer != nullptr && buffer->GetSize() == strlen(CUST_DATA_TAG)",
                      "false");
        return false;
    }

    if (strncmp(reinterpret_cast<const char*>(buffer->MutableData()), static_cast<const char*>(CUST_DATA_TAG),
                strlen(CUST_DATA_TAG)) != 0) {
        return false;
    }

    return true;
}
} // namespace hiai
