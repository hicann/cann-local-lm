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
#include <vector>

namespace td {

// 生成代码写入器：负责缩进与行拼接，便于 golden 对比稳定。
class CodeWriter {
 public:
  void Indent();
  void Outdent();
  void Line(const std::string &text);
  void Raw(const std::string &text);
  std::string Str() const;

 private:
  std::string IndentUnit() const;

  int indent_ = 0;
  std::vector<std::string> lines_;
};

}  // namespace td
