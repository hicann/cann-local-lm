/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "codegen/external_weight_collector.h"

#include <filesystem>
#include <fstream>
#include <system_error>
#include <utility>
#include <vector>

#include "common/logging/assert_macros.h"
#include "common/logging/logging.h"

namespace td {
namespace {

namespace fs = std::filesystem;

bool IsGeBookkeepingFile(const std::string &filename) {
  return filename == "meta.json" || filename == "meta.lock";
}

bool ReadAllBytes(const fs::path &path, std::vector<uint8_t> &out) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream) {
    return false;
  }
  const std::streamoff end = stream.tellg();
  if (end < 0) {
    return false;
  }
  stream.seekg(0, std::ios::beg);
  out.resize(static_cast<size_t>(end));
  if (end > 0) {
    stream.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(end));
  }
  return static_cast<bool>(stream);
}

// 递归列出 dir 下的常规文件与子目录。所有 filesystem 查询都走 error_code 重载，遍历错误不得被静默吞掉：
//  - 不使用 skip_permission_denied：无权限的目录会被静默跳过，EnsureEmptyDirectory 的判空就被绕过了；
//  - increment 的错误必须在循环条件处检查：出错时迭代器会直接变成 end，循环体内的检查根本执行不到；
//  - 条目类型按 symlink_status 判定（不跟随软链）：否则指向目录外文件的软链会被当作常规文件收进产物。
//  符号链接及其他非常规条目一律报错：GE 不会在权重目录生成它们，出现即说明目录不是本次编译专用的。
Status WalkDirectory(const std::string &dir, std::vector<fs::path> &files, std::vector<fs::path> &dirs) {
  std::error_code ec;
  fs::recursive_directory_iterator it(dir, fs::directory_options::none, ec);
  for (; !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
    std::error_code query_ec;
    const fs::file_type type = it->symlink_status(query_ec).type();
    if (query_ec) {
      TDLOGE("ExternalWeightCollector: stat %s failed: %s", it->path().string().c_str(), query_ec.message().c_str());
      return FAILED;
    }
    if (type == fs::file_type::regular) {
      files.push_back(it->path());
    } else if (type == fs::file_type::directory) {
      dirs.push_back(it->path());
    } else {
      TDLOGE(
          "ExternalWeightCollector: unsupported entry %s in external weight directory (symbolic links are not "
          "allowed)",
          it->path().string().c_str());
      return FAILED;
    }
  }
  if (ec) {
    TDLOGE("ExternalWeightCollector: iterate %s failed: %s", dir.c_str(), ec.message().c_str());
    return FAILED;
  }
  return SUCCESS;
}

Status RemoveAllEntries(const std::vector<fs::path> &files, const std::vector<fs::path> &dirs) {
  std::error_code ec;
  for (const fs::path &path : files) {
    fs::remove(path, ec);
    if (ec) {
      TDLOGE("ExternalWeightCollector: remove %s failed: %s", path.string().c_str(), ec.message().c_str());
      return FAILED;
    }
  }
  // 子目录按逆序（最深优先）删除；fs::remove 只删除空目录，不会递归销毁内容。
  for (auto it = dirs.rbegin(); it != dirs.rend(); ++it) {
    fs::remove(*it, ec);
    if (ec) {
      TDLOGE("ExternalWeightCollector: remove dir %s failed: %s", it->string().c_str(), ec.message().c_str());
      return FAILED;
    }
  }
  return SUCCESS;
}

}  // namespace

Status EnsureEmptyDirectory(const std::string &dir) {
  std::error_code ec;
  if (!fs::exists(dir, ec)) {
    return ec ? FAILED : SUCCESS;
  }
  if (!fs::is_directory(dir, ec)) {
    TDLOGE("ExternalWeightCollector: %s is not a directory", dir.c_str());
    return INVALID_PARAM;
  }
  std::vector<fs::path> files;
  std::vector<fs::path> dirs;
  TD_CHK_STATUS(WalkDirectory(dir, files, dirs));
  if (!files.empty() || !dirs.empty()) {
    TDLOGE(
        "ExternalWeightCollector: directory %s must be empty before the build (it is reserved for external "
        "weights written by this build)",
        dir.c_str());
    return INVALID_PARAM;
  }
  return SUCCESS;
}

Status CollectExternalWeights(const std::string &dir, const std::string &prefix, ArtifactEntries &out) {
  std::error_code ec;
  if (!fs::exists(dir, ec)) {
    // GE 本次没有落盘任何外置权重。
    return ec ? FAILED : SUCCESS;
  }
  std::vector<fs::path> files;
  std::vector<fs::path> dirs;
  TD_CHK_STATUS(WalkDirectory(dir, files, dirs));
  for (const fs::path &path : files) {
    if (IsGeBookkeepingFile(path.filename().string())) {
      continue;
    }
    ArtifactEntry entry;
    const fs::path relative = fs::relative(path, dir, ec);
    if (ec) {
      TDLOGE("ExternalWeightCollector: relative path of %s failed: %s", path.string().c_str(), ec.message().c_str());
      return FAILED;
    }
    entry.logical_name = prefix + relative.generic_string();
    entry.kind = ArtifactKind::kExternalWeight;
    entry.file_mode = 0644;
    if (!ReadAllBytes(path, entry.data)) {
      TDLOGE("ExternalWeightCollector: read %s failed", path.string().c_str());
      return FAILED;
    }
    TDLOGI("ExternalWeightCollector: collected %s, bytes=%zu", entry.logical_name.c_str(), entry.data.size());
    out.push_back(std::move(entry));
  }
  return RemoveAllEntries(files, dirs);
}

Status ClearDirectory(const std::string &dir) {
  std::error_code ec;
  if (!fs::exists(dir, ec)) {
    return ec ? FAILED : SUCCESS;
  }
  std::vector<fs::path> files;
  std::vector<fs::path> dirs;
  TD_CHK_STATUS(WalkDirectory(dir, files, dirs));
  return RemoveAllEntries(files, dirs);
}

}  // namespace td
