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

#include <vector>

#include "backend/parsed_model.h"
#include "partitioner/partition_types.h"

namespace td {

struct PartitionPolicy {
  // ge_jit=true：fallback 节点入 NPU 子图；ge_aot=false：fallback 归 CPU 段。
  bool fallback_nodes_to_npu = false;
};

// 将已分类的角色序列归并为执行段并做边界分析。纯内存运算，不依赖 GE/ACL。
class GraphPartitioner {
 public:
  static void Partition(const ParsedModel &model, const std::vector<NodeRole> &roles, const PartitionPolicy &policy,
                        PartitionedGraph &out, ValidationResult &issues);

  static bool IsNpuRole(NodeRole role, const PartitionPolicy &policy);
};

}  // namespace td
