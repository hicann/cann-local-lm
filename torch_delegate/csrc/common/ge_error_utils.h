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

#include <string>

#include <ge/ge_api_v2.h>

namespace td {
namespace internal {

// GE 错误串可能为空（GetString() 返回 nullptr），不能直接传给 %s。
// AscendString 持有内部字符串的共享引用：必须先接住返回值，再在其生命周期内拷贝，否则指针悬空。
inline std::string GeErrorMessage() {
  const ge::AscendString message = ge::GEGetErrorMsgV3();
  const char *text = message.GetString();
  return text == nullptr ? std::string() : std::string(text);
}

}  // namespace internal
}  // namespace td
