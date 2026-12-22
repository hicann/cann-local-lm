/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "partitioner/node_target_classifier.h"

#include <string>

#include "backend/graph_build_utils.h"
#include "common/logging/logging.h"

namespace td {
namespace {

// 精确匹配：真实 EP JSON 中 placeholder 节点的 target 就是 "placeholder"，子串匹配会把
// 名字里含 "placeholder" 的自定义算子误判为占位符并从计算图中静默丢弃。
bool HasPlaceholderTarget(const std::string &target) {
  return target == "placeholder";
}

bool HasOutputTarget(const std::string &target) {
  return target == "output" || target.find("torch.ops.prim.output") != std::string::npos;
}

void AddError(ValidationResult &issues, const std::string &code, const std::string &message,
              const std::string &context) {
  issues.Add({ValidationIssue::Severity::kError, code, message, context});
}

}  // namespace

bool NodeTargetClassifier::Classify(const ParsedNode &node, NodeRole &role, ValidationResult &issues) {
  if (HasPlaceholderTarget(node.target)) {
    role = NodeRole::kPlaceholder;
    return true;
  }
  if (HasOutputTarget(node.target)) {
    role = NodeRole::kOutput;
    return true;
  }

  // _assert_tensor_metadata 是导出期校验节点，整图路径同样跳过；若归入 CPU 段会把纯 NPU 图切碎
  // 并引入 libtorch 依赖，切图阶段直接跳过。
  if (IsAssertTensorMetadataNode(node)) {
    role = NodeRole::kSkipped;
    return true;
  }

  if (!node.ascend_ir.has_value()) {
    role = NodeRole::kCpu;
    return true;
  }

  const ParsedAscendIr &ir = node.ascend_ir.value();
  if (IsCpuNode(node)) {
    role = NodeRole::kCpu;
    return true;
  }

  if (ir.source == "converter") {
    if (HasBuildableConverterOps(node)) {
      role = NodeRole::kNpuConverter;
      return true;
    }
    // ops 为空是 TorchAir symsize 优化产生的合法 NoOp 节点（整图路径走 PlanNoOp 透传），
    // 归入 NPU 段；ops 非空但没有可用 op 才是畸形数据。
    if (ir.ops.empty()) {
      role = NodeRole::kNpuConverter;
      return true;
    }
    AddError(issues, "MISSING_OP_TYPE", "converter node has no buildable op (name/type)", node.name);
    return false;
  }

  if (ir.source.empty()) {
    // source=="" 即 fallback 节点；无 ops 校验按 fallback 处理（stub 允许）。
    role = NodeRole::kNpuFallback;
    return true;
  }

  AddError(issues, "MISSING_OP_TYPE", "unknown ascend_ir.source '" + ir.source + "'", node.name);
  return false;
}

}  // namespace td
