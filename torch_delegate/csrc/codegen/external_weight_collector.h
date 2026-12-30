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

#include "codegen/model_artifact_builder.h"
#include "torch_delegate/td_types.h"

namespace td {

// external_weight_dir 必须是本次编译专用的目录：构建前校验为空（不存在视为空），
// 避免把用户目录里无关的文件当作权重收集或删除。
Status EnsureEmptyDirectory(const std::string &dir);

// 把 dir 下（递归）本次构建落盘的权重文件收集为 kExternalWeight 条目，prefix 为归档内前缀；
// 跳过 GE 的宿主侧记账文件 meta.json 与 meta.lock；收集后清空目录，避免失败构建残留污染下一子图。
// 编排层（HeteroCodegen）与 output_format="om" 桥共用。
Status CollectExternalWeights(const std::string &dir, const std::string &prefix, ArtifactEntries &out);

// 失败路径清理：删除 dir 下所有常规文件与空子目录。调用方须先通过 EnsureEmptyDirectory 确认目录专用。
Status ClearDirectory(const std::string &dir);

}  // namespace td
