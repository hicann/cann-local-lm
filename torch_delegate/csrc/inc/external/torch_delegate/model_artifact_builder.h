/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef TORCH_DELEGATE_MODEL_ARTIFACT_BUILDER_H
#define TORCH_DELEGATE_MODEL_ARTIFACT_BUILDER_H

#include <cstdint>
#include <memory>

#include <graph/graph.h>

#include "torch_delegate/td_types.h"

namespace td {

// 产物条目种类：调用方据此决定入 PTE / PTD、是否去重。
enum TdArtifactKind : int32_t {
  TD_ARTIFACT_OM = 0,
  TD_ARTIFACT_MODEL_SO = 1,
  TD_ARTIFACT_MANIFEST = 2,
  TD_ARTIFACT_BIN = 3,
  TD_ARTIFACT_EXTERNAL_WEIGHT = 4,
};

struct TdArtifactEntry {
  const char *logical_name;  // 归档内相对路径，支持嵌套（"npu/subgraph_0/model.so"）
  int32_t kind;              // TdArtifactKind
  int32_t file_mode;         // 落盘权限：.so 0755，其余 0644
  const uint8_t *data;       // 只读；有效期见 TdArtifactOutput
  uint64_t size;
};

struct TdArtifactOutput {
  uint64_t struct_size;
  const TdArtifactEntry *entries;  // 指向 builder 内部存储；在下一次 Build 或 builder 析构前有效
  uint64_t entry_count;            // OM1 恒为 1；OM2 / 外置权重为多条目
};

// ABI 安全选项：全部 const char*/整型；nullptr 字段取默认值；只允许在末尾追加字段。
struct TdArtifactOptions {
  uint64_t struct_size = sizeof(TdArtifactOptions);  // 默认即当前结构体大小；读取方按 struct_size 判定字段是否存在
  const char *soc_version = nullptr;  // 须在会话初始化时设置；Build 不接受，非空返回 INVALID_PARAM
  const char *precision_mode = nullptr;      // 默认 "allow_fp32_to_fp16"
  const char *build_options_json = nullptr;  // per-model，逐键透传 aclgrphBuildModel
  int32_t reserved = 0;
  int32_t tail_pad = 0;  // 显式填充，消除尾部 4 字节对齐空洞；填 0
};
static_assert(sizeof(TdArtifactOptions) == 40, "TdArtifactOptions layout changed; tail padding must stay explicit");

// ge::Graph -> 产物（IModelArtifactBuilder 的对外包装），供只需要这一步、
// 自行持有 GE 会话与归档的调用方使用。
class ModelArtifactBuilder {
 public:
  explicit ModelArtifactBuilder(const TdArtifactOptions *options);  // nullptr → 默认选项
  ~ModelArtifactBuilder();

  // 构造期选项解析结果：C 桥的 Create 据此立即报错，而不是把非法选项推迟到 Build 才暴露。
  Status InitStatus() const;

  ModelArtifactBuilder(const ModelArtifactBuilder &) = delete;
  ModelArtifactBuilder &operator=(const ModelArtifactBuilder &) = delete;

  // ge::Graph → 产物。不调用 aclgrphBuildInitialize/Finalize：调用方须已初始化 GE（含 ge.externalWeightDir
  // 等全局选项）。 失败时 out 内容未定义；成功时 out->entries 指向 builder 内部存储，在下一次 Build 或析构前有效。
  Status Build(ge::Graph &graph, const char *subgraph_name, TdArtifactOutput *out);

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace td

#endif  // TORCH_DELEGATE_MODEL_ARTIFACT_BUILDER_H
