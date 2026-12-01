// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 * Description: file util impl
 *
 */

#ifndef CANN_LM_BACKEND_FILE_UTIL_IMPL_H
#define CANN_LM_BACKEND_FILE_UTIL_IMPL_H

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>
#include <memory>
#include "types.h"
#include "base_buffer.h"

namespace hiai {
class FileUtilImpl {
public:
    static Status LoadFileToBuffer(const std::string& fileName, std::shared_ptr<BaseBuffer>& buffer);
    static Status LoadFileToBuffer(const std::string& fileName, std::shared_ptr<BaseBuffer>& buffer,
                                   const uint64_t size);
    static Status LoadFileAsUint8(const std::string& fileName, uint8_t*& data, uint64_t& size);
    static Status LoadFileAsUint8ByOffsetAndSize(const std::string& fileName, uint8_t*& data, const uint64_t offset,
                                                 const uint64_t size);
};
} // namespace hiai
#endif
