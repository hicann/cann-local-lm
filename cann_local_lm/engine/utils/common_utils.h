// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef CANN_LM_ENGINE_UTILS_COMMON_UTILS_H
#define CANN_LM_ENGINE_UTILS_COMMON_UTILS_H

#include <sstream>
#include <string>
#include <vector>

namespace cann_local_lm::engine {

// 将 vector 内容转为逗号分隔的字符串，用于日志打印
template <typename T>
std::string CvtVectorToStr(std::vector<T> vec)
{
    std::stringstream ss;
    for (auto& item : vec) {
        ss << item << ",";
    }
    return ss.str();
}

} // namespace cann_local_lm::engine

#endif // CANN_LM_ENGINE_UTILS_COMMON_UTILS_H
