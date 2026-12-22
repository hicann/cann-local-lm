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

#include "torch_delegate/td_types.h"

namespace td {
namespace internal {

// 0700 私有临时目录，析构时递归删除（RAII）。
class TempDir {
 public:
  TempDir() = default;
  ~TempDir();

  TempDir(const TempDir &) = delete;
  TempDir &operator=(const TempDir &) = delete;
  TempDir(TempDir &&other) noexcept;
  TempDir &operator=(TempDir &&other) noexcept;

  Status Create(const char *prefix);
  const std::string &Path() const {
    return path_;
  }
  // 放弃所有权且不删除目录（keep_intermediates 等调试场景）；之后析构不再清理。
  std::string Keep() {
    std::string path = path_;
    path_.clear();
    return path;
  }
  void Reset();

 private:
  std::string path_;
};

// 递归删除目录树（不存在视为成功）。
Status RemoveTree(const std::string &path);

}  // namespace internal
}  // namespace td
