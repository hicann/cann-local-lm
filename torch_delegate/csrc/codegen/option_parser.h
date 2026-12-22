/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include <cstddef>
#include <map>
#include <string>

#include <graph/ascend_string.h>

#include "torch_delegate/td_types.h"

namespace td {
namespace internal {

// 对外 POD 选项结构（struct_size 前向兼容）的字段读取工具，供 EpairCompiler / ModelArtifactBuilder 共用。
template <typename T>
bool FieldPresent(const T *options, size_t offset, size_t size) {
  return options != nullptr && options->struct_size >= offset + size;
}

template <typename T>
std::string ReadStringOption(const T *options, size_t offset, const char *fallback) {
  if (!FieldPresent(options, offset, sizeof(const char *))) {
    return fallback;
  }
  const char *value = *reinterpret_cast<const char *const *>(reinterpret_cast<const char *>(options) + offset);
  return (value != nullptr && value[0] != '\0') ? std::string(value) : std::string(fallback);
}

template <typename T>
int32_t ReadInt32Option(const T *options, size_t offset, int32_t fallback) {
  if (!FieldPresent(options, offset, sizeof(int32_t))) {
    return fallback;
  }
  return *reinterpret_cast<const int32_t *>(reinterpret_cast<const char *>(options) + offset);
}

// 解析 JSON 对象为 string->string map；非对象 / 含非字符串值按严格报错原则拒绝。
Status ParseStringMap(const std::string &json_text, const char *field, std::map<std::string, std::string> &out);

// string map -> AscendString map：aclgrphBuildInitialize / aclgrphBuildModel 的 std::string 重载已被 GE 标记弃用，
// 零警告原则下必须调用 AscendString 重载。
std::map<ge::AscendString, ge::AscendString> ToAscendStringMap(const std::map<std::string, std::string> &options);

}  // namespace internal
}  // namespace td
