/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "codegen/option_parser.h"

#include <nlohmann/json.hpp>

#include "common/logging/logging.h"

namespace td {
namespace internal {

Status ParseStringMap(const std::string &json_text, const char *field, std::map<std::string, std::string> &out) {
  if (json_text.empty()) {
    return SUCCESS;
  }
  nlohmann::json parsed;
  try {
    parsed = nlohmann::json::parse(json_text);
  } catch (const std::exception &error) {
    TDLOGE("OptionParser: %s is not valid JSON: %s", field, error.what());
    return INVALID_PARAM;
  }
  if (!parsed.is_object()) {
    TDLOGE("OptionParser: %s must be a JSON object", field);
    return INVALID_PARAM;
  }
  for (auto it = parsed.begin(); it != parsed.end(); ++it) {
    if (!it.value().is_string()) {
      TDLOGE("OptionParser: %s[%s] must be a string", field, it.key().c_str());
      return INVALID_PARAM;
    }
    out.emplace(it.key(), it.value().get<std::string>());
  }
  return SUCCESS;
}

std::map<ge::AscendString, ge::AscendString> ToAscendStringMap(const std::map<std::string, std::string> &options) {
  std::map<ge::AscendString, ge::AscendString> converted;
  for (const auto &item : options) {
    converted.emplace(ge::AscendString(item.first.c_str()), ge::AscendString(item.second.c_str()));
  }
  return converted;
}

}  // namespace internal
}  // namespace td
