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

#include <cctype>
#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#include <nlohmann/json.hpp>

#include "backend/model_types.h"
#include "common/logging/assert_macros.h"
#include "common/logging/logging.h"

namespace td {

inline std::optional<int64_t> ParseJsonIntLike(const OrderedJson &value) {
  if (value.is_number_integer()) {
    return value.get<int64_t>();
  }
  if (value.is_string()) {
    const std::string text = value.get<std::string>();
    if (text.empty() || std::isspace(static_cast<unsigned char>(text.front())) != 0) {
      return std::nullopt;
    }
    try {
      size_t pos = 0;
      const int64_t parsed = std::stoll(text, &pos);
      if (pos != text.size()) {
        return std::nullopt;
      }
      return parsed;
    } catch (const std::exception &) {
      return std::nullopt;
    }
  }
  return std::nullopt;
}

inline std::optional<double> ParseJsonFloatLike(const OrderedJson &value) {
  if (value.is_number()) {
    return value.get<double>();
  }
  if (value.is_string()) {
    const std::string text = value.get<std::string>();
    if (text.empty() || std::isspace(static_cast<unsigned char>(text.front())) != 0) {
      return std::nullopt;
    }
    try {
      size_t pos = 0;
      const double parsed = std::stod(text, &pos);
      if (pos != text.size()) {
        return std::nullopt;
      }
      return parsed;
    } catch (const std::exception &) {
      return std::nullopt;
    }
  }
  return std::nullopt;
}

// Strict: only accepts number_integer, {as_int}, {as_expr}. Rejects bare string integers ("123").
// Used by parser/loader for EP JSON fields with well-defined integer encoding.
// For GE attr parsing that tolerates string-encoded integers, use ParseJsonIntLike directly.
inline bool TryGetIntField(const OrderedJson &value, int64_t &out) {
  if (value.is_number_integer()) {
    out = value.get<int64_t>();
    return true;
  }
  if (!value.is_object()) return false;
  if (value.contains("as_int") && value["as_int"].is_number_integer()) {
    out = value["as_int"].get<int64_t>();
    return true;
  }
  if (value.contains("as_expr")) {
    out = -1;
    return true;
  }
  return false;
}

inline Status ParseIntList(const OrderedJson &array, const std::string &context, std::vector<int64_t> &out) {
  out.clear();
  if (!array.is_array()) {
    TDLOGE("Expected JSON array, context=%s", context.c_str());
    return INVALID_PARAM;
  }
  for (const auto &item : array) {
    int64_t value = 0;
    if (!TryGetIntField(item, value)) {
      TDLOGE("Expected integer element, context=%s", context.c_str());
      return INVALID_PARAM;
    }
    out.push_back(value);
  }
  return SUCCESS;
}

// 整个维度为 Symbol 时才能直接使用其范围。复合表达式需要单独推导。
inline std::string DirectDimSymbol(const std::string &expr) {
  constexpr char prefix[] = "Symbol('";
  constexpr size_t begin = sizeof(prefix) - 1U;
  if (expr.compare(0, begin, prefix) != 0 || expr.back() != ')' ||
      expr.find_first_of("()", begin) != expr.size() - 1U) {
    return {};
  }
  const auto end = expr.find('\'', begin);
  if (end == std::string::npos || end == begin || (expr[end + 1] != ')' && expr[end + 1] != ',')) {
    return {};
  }
  return expr.substr(begin, end - begin);
}

inline Status ParseTensorMeta(const OrderedJson &meta, const std::string &context, ParsedTensorMeta &out,
                              const std::string &prefix = "TENSOR") {
  out = ParsedTensorMeta{};
  if (!meta.is_object()) {
    TDLOGE("Tensor meta must be an object, prefix=%s, context=%s", prefix.c_str(), context.c_str());
    return INVALID_PARAM;
  }
  if (!meta.contains("dtype") || !meta["dtype"].is_number_integer()) {
    TDLOGE("Tensor meta missing integer dtype, prefix=%s, context=%s", prefix.c_str(), context.c_str());
    return INVALID_PARAM;
  } else {
    out.dtype = meta["dtype"].get<int64_t>();
  }
  if (!meta.contains("sizes")) {
    TDLOGE("Tensor meta missing sizes, prefix=%s, context=%s", prefix.c_str(), context.c_str());
    return INVALID_PARAM;
  } else {
    TD_CHK_STATUS(ParseIntList(meta["sizes"], context, out.sizes));
    if (prefix == "TENSOR" && meta["sizes"].is_array()) {
      out.dynamic_dim_symbols.resize(meta["sizes"].size());
      for (size_t i = 0; i < meta["sizes"].size(); ++i) {
        const auto &dim = meta["sizes"][i];
        if (dim.is_object() && dim.contains("as_expr") && dim["as_expr"].is_object()) {
          const auto &expr = dim["as_expr"];
          if (expr.contains("expr_str") && expr["expr_str"].is_string()) {
            const std::string &expr_str = expr["expr_str"].get_ref<const std::string &>();
            out.dynamic_dim_symbols[i] = DirectDimSymbol(expr_str);
          }
        }
      }
    }
  }
  if (meta.contains("requires_grad") && meta["requires_grad"].is_boolean()) {
    out.requires_grad = meta["requires_grad"].get<bool>();
  }
  if (meta.contains("device") && meta["device"].is_object()) {
    const auto &device = meta["device"];
    if (device.contains("type") && device["type"].is_string()) {
      out.device.type = device["type"].get<std::string>();
    }
    if (device.contains("index")) {
      if (device["index"].is_number_integer()) {
        out.device.index = device["index"].get<int64_t>();
      }
    }
  }
  if (meta.contains("strides")) {
    TD_CHK_STATUS(ParseIntList(meta["strides"], context, out.strides));
  }
  if (meta.contains("storage_offset")) {
    int64_t offset = 0;
    if (!TryGetIntField(meta["storage_offset"], offset)) {
      TDLOGE("storage_offset must be integer, prefix=%s, context=%s", prefix.c_str(), context.c_str());
      return INVALID_PARAM;
    } else {
      out.storage_offset = offset;
    }
  }
  if (meta.contains("layout") && meta["layout"].is_number_integer()) {
    out.layout = meta["layout"].get<int64_t>();
  }
  return SUCCESS;
}

// 严格按 T 取值（int64_t → 整数、double → 数值、bool → 布尔、std::string → 字符串）。
// 不可信 JSON 的字段类型与声明不符时返回 INVALID_PARAM，而不是让 nlohmann::type_error 穿出 Status 协议。
template <typename T>
inline Status ParseJsonTyped(const OrderedJson &value, const std::string &context, T &out) {
  bool matched = false;
  if constexpr (std::is_same_v<T, int64_t>) {
    matched = value.is_number_integer();
  } else if constexpr (std::is_same_v<T, double>) {
    matched = value.is_number();
  } else if constexpr (std::is_same_v<T, bool>) {
    matched = value.is_boolean();
  } else {
    static_assert(std::is_same_v<T, std::string>, "ParseJsonTyped only supports int64_t, double, bool and string");
    matched = value.is_string();
  }
  if (!matched) {
    TDLOGE("Unexpected JSON value type, context=%s, actual_type=%s", context.c_str(), value.type_name());
    return INVALID_PARAM;
  }
  out = value.get<T>();
  return SUCCESS;
}

// 按 element_size 计算 dims 描述的张量总字节数；任一维度为负或乘积溢出 size_t 时返回 nullopt，
// 防止 size_t 回绕后与真实载荷字节数“碰巧相等”而绕过一致性校验。
inline std::optional<size_t> TotalByteSize(const std::vector<int64_t> &dims, size_t element_size) {
  if (element_size == 0) {
    return std::nullopt;
  }
  size_t element_count = 1;
  for (const int64_t dim : dims) {
    if (dim < 0) {
      return std::nullopt;
    }
    // element_count 为 0 后乘积恒为 0，无需再除法判断（避免除零）。
    if (element_count != 0 && static_cast<size_t>(dim) > SIZE_MAX / element_count) {
      return std::nullopt;
    }
    element_count *= static_cast<size_t>(dim);
  }
  if (element_count > SIZE_MAX / element_size) {
    return std::nullopt;
  }
  return element_count * element_size;
}

inline std::string ToCamelCase(const std::string &value) {
  std::string result;
  bool capitalize = true;
  for (const char c : value) {
    if (c == '_' || c == '.') {
      capitalize = true;
      continue;
    }
    if (capitalize) {
      result += static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
      capitalize = false;
    } else {
      result += c;
    }
  }
  return result;
}

}  // namespace td
