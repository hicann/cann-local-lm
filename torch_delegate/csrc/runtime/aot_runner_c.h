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
 * @file aot_runner_c.h
 * @brief torch_delegate backend 内部 C ABI（非对外接口，仅限 Python ctypes 绑定使用，
 *        不随 whl 发布，不承诺兼容性）。td::aot 的桥：张量以扁平 POD 描述，不引入 libtorch。
 */
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// 扁平张量描述：addr 为 device 地址；dtype_name 为 torch dtype 名（如 "torch.float32"）。
typedef struct TdAotTensorDesc {
  uint64_t struct_size;
  const void *addr;
  uint64_t size;  // 字节数
  const char *dtype_name;
  uint64_t dim_count;
  const int64_t *dims;
} TdAotTensorDesc;

typedef struct TdAotRunnerRunConfig {
  uint64_t struct_size;
  void *stream;  // aclrtStream；NULL → ACL 默认流
  uint64_t input_count;
  const TdAotTensorDesc *inputs;
  uint64_t output_capacity;  // >= GetInfo().output_count
  TdAotTensorDesc *outputs;  // runner 填充 addr / size / dtype_name / dim_count / dims（指向句柄内部存储，
                             // 下一次 Run / Unload 前有效）
} TdAotRunnerRunConfig;

typedef struct TdAotRunnerInfo {
  uint64_t struct_size;
  uint64_t input_count;
  uint64_t output_count;
  char backend[16];
  char model_format[8];
} TdAotRunnerInfo;

typedef void TdAotRunnerHandle;

int64_t TdAotRunnerLoad(const char *deployable_epair_path, TdAotRunnerHandle **handle);
int64_t TdAotRunnerGetInfo(TdAotRunnerHandle *handle, TdAotRunnerInfo *info);
int64_t TdAotRunnerRun(TdAotRunnerHandle *handle, const TdAotRunnerRunConfig *config);
// 同步流后把第 index 个输出拷贝到调用方提供的 device 地址（D2D）。
int64_t TdAotRunnerCopyOutput(TdAotRunnerHandle *handle, uint64_t index, void *dst, uint64_t capacity);
int64_t TdAotRunnerSynchronize(TdAotRunnerHandle *handle, void *stream);
int64_t TdAotRunnerUnload(TdAotRunnerHandle *handle);
const char *TdAotRunnerLastError(void);

#ifdef __cplusplus
}
#endif
