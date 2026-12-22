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

#include "backend/epair_archive.h"
#include "partitioner/graph_partitioner.h"
#include "partitioner/partition_types.h"
#include "torch_delegate/td_types.h"

namespace td {

// annotated.epair -> PartitionedGraph。切图不加载权重数值、不调用 GE API。
class EpairPartitioner {
 public:
  static Status Partition(const EpairArchive &archive, const PartitionPolicy &policy, PartitionedGraph &out);

  // 从 archive 读取并解析模型；record 缺失返回 INVALID_PARAM 并写入校验问题。
  static Status LoadModel(const EpairArchive &archive, ParsedModel &model, ValidationResult &issues);
};

}  // namespace td
