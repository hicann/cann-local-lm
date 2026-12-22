/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef TORCH_DELEGATE_TD_RUNNER_API_H
#define TORCH_DELEGATE_TD_RUNNER_API_H

#include <cstdint>

#include <exe_graph/runtime/tensor.h>

/*
 * runner.so 导出的稳定 C ABI 契约（每模型一份 runner.so）。
 *
 * ABI 规则（对齐 GE《OM2 SO 与 Executor C ABI 兼容规则》）：
 *  - 结构体均 8 字节对齐且无天然对齐空洞；后续只允许在末尾追加字段，
 *    调用方通过 struct_size 判定字段是否存在。
 *  - 句柄不透明；异常不跨 ABI 边界（runner 内部 catch-all 返回错误码）。
 *  - 返回码只有三种：0 成功、2 参数错误、3 运行期失败（ACL 调用失败、显存拷贝失败、未捕获异常）。
 *    取值与 td::Status 的 SUCCESS / INVALID_PARAM / INTERNAL_ERROR 对齐；runner 不产生 4（UNIMPLEMENTED
 *    是 td 侧"能力不支持"的语义），加载器按这三种白名单映射，其余取值一律视为内部错误。
 *
 * 生命周期：
 *  - TdAotModelRun 写入 outputs 的 gert::Tensor 底层内存由 runner 的
 *    DeviceBufferPool 拥有，在下一次 TdAotModelRun 或 TdAotModelDestroy 前有效。
 */
#define TD_AOT_ABI_VERSION 1

#ifdef __cplusplus
extern "C" {
#endif

struct TdAotModelCreateConfig {
  uint64_t struct_size;
  const char *artifact_dir;  // 解包产物目录（runner.so 所在目录）
};

struct TdAotModelInfo {
  uint64_t struct_size;
  uint64_t input_count;
  uint64_t output_count;
  const char *backend;       // 指向 runner.so 内静态字符串，dlclose 前有效
  const char *model_format;  // 同上
};

struct TdAotModelRunConfig {
  uint64_t struct_size;
  uint64_t input_count;
  gert::Tensor **inputs;  // device 侧，调用方拥有
  uint64_t output_count;
  gert::Tensor **outputs;  // device 侧，底层内存由 runner 拥有
  void *stream;            // aclrtStream
};

struct TdAotModelRunOutput {
  uint64_t struct_size;
};

int32_t TdAotModelCreate(const struct TdAotModelCreateConfig *config, void **model_handle, struct TdAotModelInfo *info);
int32_t TdAotModelRun(void *model_handle, const struct TdAotModelRunConfig *config, struct TdAotModelRunOutput *output);
int32_t TdAotModelDestroy(void *model_handle);

#ifdef __cplusplus
}
#endif

#endif  // TORCH_DELEGATE_TD_RUNNER_API_H
