/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "runtime/temp_dir.h"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

#include "common/logging/logging.h"

namespace td {
namespace internal {

Status RemoveTree(const std::string &path) {
  if (path.empty()) {
    return SUCCESS;
  }
  std::error_code ec;
  std::filesystem::remove_all(path, ec);
  if (ec) {
    TDLOGE("RemoveTree failed: %s, path=%s", ec.message().c_str(), path.c_str());
    return FAILED;
  }
  return SUCCESS;
}

TempDir::~TempDir() {
  Reset();
}

TempDir::TempDir(TempDir &&other) noexcept : path_(std::move(other.path_)) {
  other.path_.clear();
}

TempDir &TempDir::operator=(TempDir &&other) noexcept {
  if (this != &other) {
    Reset();
    path_ = std::move(other.path_);
    other.path_.clear();
  }
  return *this;
}

Status TempDir::Create(const char *prefix) {
  Reset();
  // 遵循 TMPDIR：/tmp 为 noexec 或空间不足的容器环境里，runner.so 需要落在可执行的用户目录。
  const char *tmp_root = std::getenv("TMPDIR");
  std::string base = (tmp_root != nullptr && tmp_root[0] != '\0') ? tmp_root : "/tmp";
  if (base.back() == '/') {
    base.pop_back();
  }
  std::string tmpl = base + "/" + (prefix == nullptr ? "td_aot" : prefix) + "_XXXXXX";
  std::vector<char> buffer(tmpl.begin(), tmpl.end());
  buffer.push_back('\0');
  char *created = ::mkdtemp(buffer.data());
  if (created == nullptr) {
    TDLOGE("TempDir::Create failed: mkdtemp error=%s", std::strerror(errno));
    return FAILED;
  }
  path_ = created;
  if (::chmod(path_.c_str(), S_IRWXU) != 0) {
    TDLOGW("TempDir::Create: chmod 0700 failed, path=%s", path_.c_str());
  }
  return SUCCESS;
}

void TempDir::Reset() {
  if (!path_.empty()) {
    (void)RemoveTree(path_);
    path_.clear();
  }
}

}  // namespace internal
}  // namespace td
