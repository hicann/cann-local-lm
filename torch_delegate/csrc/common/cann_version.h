/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include <string>

namespace td {
namespace internal {

// 运行侧 / 构建侧共用的 CANN 版本推导：CANN_VERSION 环境变量优先，其次读取
// ${ASCEND_HOME_PATH}/<arch>-linux/ascend_toolkit_install.info 中的 version 字段，均缺失返回 "unknown"。
// 不从安装路径字面量截取（路径形态因安装方式而异，如 cann-9.2.0 与 ascend-toolkit/9.2.0）。
std::string CannVersion();

}  // namespace internal
}  // namespace td
