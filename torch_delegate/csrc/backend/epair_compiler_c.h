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
 * @file epair_compiler_c.h
 * @brief torch_delegate backend 内部 C ABI（非对外接口，仅限 Python ctypes 绑定使用，
 *        不随 whl 发布，不承诺兼容性）。EpairCompiler 与 GE 离线会话的桥。
 */
#pragma once

#include <stdint.h>

#include "torch_delegate/epair_compiler.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef void TdEpairCompilerHandle;
typedef void TdGeOfflineSessionHandle;

int64_t TdEpairCompilerCreate(const td::TdCompileOptions *options, TdEpairCompilerHandle **handle);
int64_t TdEpairCompilerCompileDeployable(TdEpairCompilerHandle *handle, const char *input_epair,
                                         const char *output_epair);
int64_t TdEpairCompilerDestroy(TdEpairCompilerHandle *handle);
const char *TdEpairCompilerLastError(void);
int64_t TdIsOm2ArtifactSupported(void);

// GE 离线会话自管：Acquire = aclgrphBuildInitialize(soc + global_options + externalWeightDir)，
// Release = aclgrphBuildFinalize。供 output_format="om" 路径默认自管会话；reuse 模式下 Python 侧不调用。
int64_t TdGeOfflineSessionAcquire(const char *soc_version, const char *global_options_json,
                                  const char *external_weight_dir, TdGeOfflineSessionHandle **handle);
int64_t TdGeOfflineSessionRelease(TdGeOfflineSessionHandle *handle);

#ifdef __cplusplus
}
#endif
