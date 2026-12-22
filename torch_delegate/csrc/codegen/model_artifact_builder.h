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

#include <cstdint>
#include <string>
#include <vector>

#include <graph/graph.h>

#include "codegen/compile_options.h"
#include "torch_delegate/td_types.h"

namespace td {

enum class ArtifactKind : int32_t { kOm = 0, kModelSo = 1, kManifest = 2, kBin = 3, kExternalWeight = 4 };

struct ArtifactEntry {
  std::string logical_name;  // 归档内相对路径，支持嵌套："npu/subgraph_0/model.so"
  ArtifactKind kind = ArtifactKind::kOm;
  int32_t file_mode = 0644;   // 落盘权限；kModelSo 为 0755
  std::vector<uint8_t> data;  // 内存态字节，builder 自持
};
using ArtifactEntries = std::vector<ArtifactEntry>;

// kind -> manifest 字符串（files[].kind）
const char *ArtifactKindName(ArtifactKind kind);

class IModelArtifactBuilder {
 public:
  virtual ~IModelArtifactBuilder() = default;
  // 仅调用 aclgrphBuildModel（OM2 为 GE codegen）；不调用 aclgrphBuildInitialize/Finalize。
  // 会话由调用方或 HeteroCodegen 的 GeOfflineSession 持有。
  virtual Status Build(ge::Graph &graph, const std::string &subgraph_name, const CompileOptions &opts,
                       ArtifactEntries &out) = 0;
};

}  // namespace td
