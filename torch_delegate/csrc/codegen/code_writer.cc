/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "codegen/code_writer.h"

namespace td {

std::string CodeWriter::IndentUnit() const {
  return std::string(static_cast<size_t>(indent_) * 2U, ' ');
}

void CodeWriter::Indent() {
  ++indent_;
}

void CodeWriter::Outdent() {
  if (indent_ > 0) {
    --indent_;
  }
}

void CodeWriter::Line(const std::string &text) {
  lines_.push_back(IndentUnit() + text + "\n");
}

void CodeWriter::Raw(const std::string &text) {
  lines_.push_back(text);
}

std::string CodeWriter::Str() const {
  std::string out;
  for (const std::string &line : lines_) {
    out += line;
  }
  return out;
}

}  // namespace td
