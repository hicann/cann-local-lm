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
#ifndef FRAMEWORK_MODEL_MANAGER_CUSTOMDATA_UTIL_H
#define FRAMEWORK_MODEL_MANAGER_CUSTOMDATA_UTIL_H

// api/framework
#include "model/built_model.h"

namespace hiai {
const char* const CUST_DATA_TAG = "CUST";
class CustomDataUtil {
public:
    static std::shared_ptr<IBuffer> GetModelData(const std::shared_ptr<IBuffer>& buffer,
                                                 CustomModelData& customModelData);

    static bool HasCustomData(const char* file);
};
} // namespace hiai
#endif // FRAMEWORK_MODEL_MANAGER_CUSTOMDATA_UTIL_H
