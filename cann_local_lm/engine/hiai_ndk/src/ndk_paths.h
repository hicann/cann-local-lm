// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

/**
 * cann_llm hiai_ndk: NDK so 候选搜索路径。
 */
#ifndef CANN_LLM_HIAI_NDK_PATHS_H
#define CANN_LLM_HIAI_NDK_PATHS_H
#include <string>
#include <vector>
namespace hiai_ndk {
inline std::vector<std::string> GetNdkSearchPaths()
{
    // 空目录项直接交给系统加载器查找裸库名。
    return {"/system/lib64/ndk", "/system/lib/ndk", "/usr/lib64", "/usr/lib", "/system/lib", ""};
}
inline std::string JoinPath(const std::string& dir, const std::string& libName)
{
    return dir.empty() ? libName : dir + "/" + libName;
}
} // namespace hiai_ndk
#endif
