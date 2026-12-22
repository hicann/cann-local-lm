/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/**
 * @file model_artifact_builder_c.h
 * @brief torch_delegate backend 内部 C ABI（非对外接口，仅限 Python ctypes 绑定使用，
 *        不随 whl 发布，不承诺兼容性）。ModelArtifactBuilder 的桥：Build + 可选外置权重收集。
 */
#pragma once

#include <stdint.h>

#include "torch_delegate/model_artifact_builder.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef void TdModelArtifactBuilderHandle;

int64_t TdModelArtifactBuilderCreate(const td::TdArtifactOptions *options, TdModelArtifactBuilderHandle **handle);

// graph 为 ge::Graph*；collect_dir 非空时 Build 后从该目录收集外置权重为 kExternalWeight 条目并清空目录。
// out->entries 指向句柄内部存储，在下一次 Build 或 Destroy 前有效。
int64_t TdModelArtifactBuilderBuild(TdModelArtifactBuilderHandle *handle, void *graph, const char *subgraph_name,
                                    const char *collect_dir, td::TdArtifactOutput *out);
int64_t TdModelArtifactBuilderDestroy(TdModelArtifactBuilderHandle *handle);
const char *TdModelArtifactBuilderLastError(void);

#ifdef __cplusplus
}
#endif
