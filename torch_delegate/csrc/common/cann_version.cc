/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "common/cann_version.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

namespace td {
namespace internal {
namespace {

constexpr const char *kUnknownVersion = "unknown";

// 读取 <arch>-linux/ascend_toolkit_install.info 中的 "version=" 行。
std::string ReadInstallInfoVersion(const std::string &ascend_home) {
  static const char *kArchDirs[] = {"aarch64-linux", "x86_64-linux"};
  for (const char *arch : kArchDirs) {
    const std::filesystem::path info = std::filesystem::path(ascend_home) / arch / "ascend_toolkit_install.info";
    std::error_code ec;
    if (!std::filesystem::exists(info, ec)) {
      continue;
    }
    std::ifstream stream(info);
    std::string line;
    while (std::getline(stream, line)) {
      if (line.rfind("version=", 0) == 0) {
        const std::string version = line.substr(std::string("version=").size());
        return version.empty() ? kUnknownVersion : version;
      }
    }
  }
  return kUnknownVersion;
}

}  // namespace

std::string CannVersion() {
  const char *env = std::getenv("CANN_VERSION");
  if (env != nullptr && env[0] != '\0') {
    return env;
  }
  const char *home = std::getenv("ASCEND_HOME_PATH");
  if (home == nullptr || home[0] == '\0') {
    return kUnknownVersion;
  }
  return ReadInstallInfoVersion(home);
}

}  // namespace internal
}  // namespace td
