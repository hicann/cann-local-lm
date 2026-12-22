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

#include "codegen/model_artifact_builder.h"
#include "codegen/compile_options.h"

namespace td {

// ge::Graph -> OM1 字节流（仅 aclgrphBuildModel，不持有 GE 会话）。
class Om1ArtifactBuilder : public IModelArtifactBuilder {
 public:
  Status Build(ge::Graph &graph, const std::string &subgraph_name, const CompileOptions &opts,
               ArtifactEntries &out) override;
};

}  // namespace td
