/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cctype>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

#include "codegen/emitter.h"
#include "common/pt2_type_constants.h"

namespace td {

std::string ToCIdentifier(const std::string &name) {
  std::string out;
  out.reserve(name.size());
  for (const char c : name) {
    out.push_back(std::isalnum(static_cast<unsigned char>(c)) != 0 ? c : '_');
  }
  if (out.empty() || std::isdigit(static_cast<unsigned char>(out.front())) != 0) {
    out.insert(out.begin(), '_');
  }
  // 替换是有损的（"a.b" 与 "a_b" 都变成 "a_b"）：原始名不是合法标识符时追加稳定哈希后缀。
  if (out != name) {
    out += "_" + std::to_string(std::hash<std::string>{}(name) % 1000003u);
  }
  return out;
}

std::string GeDtypeLiteral(int64_t pt2_dtype) {
  switch (pt2_dtype) {
    case pt2::kDtypeByte:
      return "ge::DT_UINT8";
    case pt2::kDtypeChar:
      return "ge::DT_INT8";
    case pt2::kDtypeShort:
      return "ge::DT_INT16";
    case pt2::kDtypeInt:
      return "ge::DT_INT32";
    case pt2::kDtypeLong:
      return "ge::DT_INT64";
    case pt2::kDtypeHalf:
      return "ge::DT_FLOAT16";
    case pt2::kDtypeFloat:
      return "ge::DT_FLOAT";
    case pt2::kDtypeDouble:
      return "ge::DT_DOUBLE";
    case pt2::kDtypeBool:
      return "ge::DT_BOOL";
    case pt2::kDtypeBFloat16:
      return "ge::DT_BF16";
    case pt2::kDtypeUInt16:
      return "ge::DT_UINT16";
    default:
      return "";
  }
}

std::string ShapeLiteral(const std::vector<int64_t> &sizes) {
  std::ostringstream oss;
  oss << "{";
  for (size_t i = 0; i < sizes.size(); ++i) {
    if (i != 0) {
      oss << ", ";
    }
    oss << sizes[i];
  }
  oss << "}";
  return oss.str();
}

// "torch.ops.aten.relu.default" / "aten::relu.default" / "aten::relu" -> "relu" 或 "relu_<overload>"。
std::string AtenCallName(const std::string &target) {
  std::string op = target;
  const std::string prefix = "torch.ops.";
  if (op.rfind(prefix, 0) == 0) {
    op = op.substr(prefix.size());
  }
  const size_t scope = op.find("::");
  if (scope != std::string::npos) {
    op = op.substr(scope + 2);
  } else {
    const size_t first_dot = op.find('.');
    if (first_dot != std::string::npos) {
      op = op.substr(first_dot + 1);
    }
  }
  const size_t last_dot = op.find_last_of('.');
  if (last_dot == std::string::npos) {
    return op;
  }
  const std::string name = op.substr(0, last_dot);
  const std::string overload = op.substr(last_dot + 1);
  if (overload.empty() || overload == "default") {
    return name;
  }
  return name + "_" + overload;
}

std::string TensorVarName(const std::string &name) {
  return "v_" + ToCIdentifier(name);
}

}  // namespace td
