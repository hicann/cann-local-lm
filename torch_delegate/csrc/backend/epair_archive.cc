/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "epair_archive.h"

#include <exception>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>

#include <nlohmann/json.hpp>

#include "common/abi_compat_utils.h"
#include "common/epair_archive_constants.h"
#include "common/logging/assert_macros.h"
#include "common/logging/logging.h"
#include "common/memory_utils.h"

namespace td {

std::unique_ptr<EpairArchive> EpairArchive::TryCreate(const char *archive_path) {
  if (archive_path == nullptr) {
    TDLOGE("EpairArchive::TryCreate failed: archive_path is null");
    return nullptr;
  }
  try {
    std::unique_ptr<EpairArchive> archive = MakeUnique<EpairArchive>(archive_path);
    if (archive == nullptr) {
      TDLOGE("EpairArchive::TryCreate failed: memory allocation failed for %s", archive_path);
      return nullptr;
    }
    return archive;
  } catch (const std::exception &e) {
    TDLOGE("EpairArchive::TryCreate failed: %s for %s", e.what(), archive_path);
    return nullptr;
  }
}

EpairArchive::EpairArchive(const char *archive_path)
    : archive_path_(internal::CharToPath(archive_path)), reader_(archive_path_.string()) {}

EpairArchive::~EpairArchive() = default;

const char *EpairArchive::Path() const noexcept {
  return internal::PathToChar(archive_path_);
}

// PyTorchStreamReader 对损坏/截断的归档可能抛异常；这两个方法是对外 noexcept 接口，
// 异常若穿过 noexcept 边界会直接 std::terminate，因此在此收敛为空结果交由调用方按错误码处理。
bool EpairArchive::HasRecord(const char *record_name) const noexcept {
  if (record_name == nullptr) {
    return false;
  }
  try {
    return reader_.HasRecord(record_name);
  } catch (const std::exception &e) {
    TDLOGW("EpairArchive::HasRecord failed: record=%s, error=%s", record_name, e.what());
    return false;
  }
}

EpairKind EpairArchive::Kind() const noexcept {
  // manifest 是唯一判据：epair_kind=deployable → kDeployable；缺失 → kAnnotated；
  // 值未知、或存在 runner.so 却无 epair_kind 字段 → kInvalidKind（严格报错，不静默归入 annotated）。
  try {
    if (!HasRecord(epair_spec::kAnnotatedManifestJson)) {
      // manifest 缺失的存量 annotated 归档保持 kAnnotated；但带 runner.so 却无 manifest 的归档是损坏 / 手工拼装的
      // deployable，不能静默当作 annotated。
      return HasRecord(epair_spec::kRunnerEntryName) ? EpairKind::kInvalidKind : EpairKind::kAnnotated;
    }
    const RecordData record = ReadRecord(epair_spec::kAnnotatedManifestJson);
    if (record.Empty()) {
      TDLOGE("EpairArchive::Kind: manifest record is empty");
      return EpairKind::kInvalidKind;
    }
    const nlohmann::json manifest = nlohmann::json::parse(record.AsString());
    // 合法 JSON 但不是对象（如 [] / null）同样是损坏的 manifest。
    if (!manifest.is_object()) {
      TDLOGE("EpairArchive::Kind: manifest is not a JSON object");
      return EpairKind::kInvalidKind;
    }
    if (!manifest.contains(epair_spec::kManifestKindField)) {
      return HasRecord(epair_spec::kRunnerEntryName) ? EpairKind::kInvalidKind : EpairKind::kAnnotated;
    }
    const nlohmann::json &kind = manifest[epair_spec::kManifestKindField];
    if (!kind.is_string()) {
      return EpairKind::kInvalidKind;
    }
    const std::string value = kind.get<std::string>();
    if (value == epair_spec::kDeployableKindValue) {
      return EpairKind::kDeployable;
    }
    if (value == epair_spec::kAnnotatedKindValue) {
      return EpairKind::kAnnotated;
    }
    TDLOGE("EpairArchive::Kind: unknown %s=%s", epair_spec::kManifestKindField, value.c_str());
    return EpairKind::kInvalidKind;
  } catch (const std::exception &error) {
    // manifest 损坏同样属于"手工拼装 / 损坏的归档"，不静默归入 annotated。
    TDLOGE("EpairArchive::Kind: manifest parse failed, error=%s", error.what());
  }
  return EpairKind::kInvalidKind;
}

RecordData EpairArchive::ReadRecord(const char *record_name) const noexcept {
  TD_ASSERT_NOTNULL(record_name, "Invalid record_name, record_name is null");

  try {
    return reader_.ReadRecord(record_name);
  } catch (const std::exception &e) {
    TDLOGE("EpairArchive::ReadRecord failed: record=%s, error=%s", record_name, e.what());
    return {};
  }
}

}  // namespace td
