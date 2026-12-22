/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "common/epair_archive_writer.h"

#include <filesystem>
#include <string>
#include <system_error>
#include <unordered_set>
#include <utility>

#include <caffe2/serialize/inline_container.h>
#include <unistd.h>

#include "common/archive_path_utils.h"
#include "common/epair_archive_constants.h"
#include "common/epair_archive_reader.h"
#include "common/logging/logging.h"

namespace td {
namespace {

bool IsWriterManagedRecord(const std::string &name) {
  // manifest 由调用方通过 WriteRecord 重写，避免重复条目。
  return name == ".data/serialization_id" || name == ".data/version" || name == "byteorder" ||
         name == epair_spec::kAnnotatedManifestJson;
}

bool IsWeightRecord(const std::string &name) {
  return name.compare(0, sizeof(epair_spec::kWeightsDirectory) - 1, epair_spec::kWeightsDirectory) == 0 ||
         name.compare(0, sizeof(epair_spec::kConstantsDirectory) - 1, epair_spec::kConstantsDirectory) == 0;
}

}  // namespace

struct EpairArchiveWriter::Impl {
  std::string path;       // 最终目标路径
  std::string temp_path;  // 同目录临时文件：Finish 后原子重命名为 path；未 Finish 则删除
  std::unique_ptr<caffe2::serialize::PyTorchStreamWriter> writer;
  std::unordered_set<std::string> written;
  bool finished = false;
};

EpairArchiveWriter::EpairArchiveWriter(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

EpairArchiveWriter::~EpairArchiveWriter() {
  // 未 Finish 的失败路径：删除临时文件，不落盘残缺 ZIP，也不触碰目标路径。
  if (impl_ != nullptr && !impl_->finished && !impl_->temp_path.empty()) {
    impl_->writer.reset();
    std::error_code ec;
    std::filesystem::remove(impl_->temp_path, ec);
  }
}

Status EpairArchiveWriter::Create(const char *output_path, std::unique_ptr<EpairArchiveWriter> &out) {
  if (output_path == nullptr || output_path[0] == '\0') {
    TDLOGE("EpairArchiveWriter::Create failed: output path is empty");
    return INVALID_PARAM;
  }
  try {
    auto impl = std::make_unique<Impl>();
    impl->path = output_path;
    // 先写同目录临时文件，Finish 后原子 rename：输入输出同路径时不会先截断输入文件；
    // 目标已存在且编译失败时也不会误删已有文件。
    impl->temp_path = impl->path + ".td-tmp-" + std::to_string(static_cast<long long>(::getpid()));
    std::error_code ec;
    std::filesystem::remove(impl->temp_path, ec);
    impl->writer = std::make_unique<caffe2::serialize::PyTorchStreamWriter>(impl->temp_path);
    out = std::unique_ptr<EpairArchiveWriter>(new EpairArchiveWriter(std::move(impl)));
    return SUCCESS;
  } catch (const std::exception &error) {
    TDLOGE("EpairArchiveWriter::Create failed: %s, path=%s", error.what(), output_path);
    return FAILED;
  }
}

Status EpairArchiveWriter::CopyFrom(const char *source_path, bool keep_weights) {
  if (impl_ == nullptr || impl_->writer == nullptr) {
    TDLOGE("EpairArchiveWriter::CopyFrom failed: writer is not open");
    return FAILED;
  }
  if (source_path == nullptr) {
    TDLOGE("EpairArchiveWriter::CopyFrom failed: source path is null");
    return INVALID_PARAM;
  }
  if (impl_->finished) {
    TDLOGE("EpairArchiveWriter::CopyFrom failed: writer already finished");
    return INVALID_PARAM;
  }
  try {
    EpairArchiveReader reader(source_path);
    for (const std::string &name : reader.ListRecords()) {
      if (IsWriterManagedRecord(name) || (!keep_weights && IsWeightRecord(name))) {
        continue;
      }
      if (!impl_->written.insert(name).second) {
        TDLOGE("EpairArchiveWriter::CopyFrom failed: duplicate record %s", name.c_str());
        return INVALID_PARAM;
      }
      const RecordData record = reader.ReadRecord(name);
      impl_->writer->writeRecord(name, record.data.get(), record.size);
    }
    return SUCCESS;
  } catch (const std::exception &error) {
    TDLOGE("EpairArchiveWriter::CopyFrom failed: %s, source=%s", error.what(), source_path);
    return FAILED;
  }
}

Status EpairArchiveWriter::WriteRecord(const char *name, const void *data, size_t size) {
  if (impl_ == nullptr || impl_->writer == nullptr) {
    TDLOGE("EpairArchiveWriter::WriteRecord failed: writer is not open");
    return FAILED;
  }
  if (impl_->finished) {
    TDLOGE("EpairArchiveWriter::WriteRecord failed: writer already finished");
    return INVALID_PARAM;
  }
  // size 可为 0（空权重文件），此时 data 允许为空指针。
  if (name == nullptr || !internal::IsSafeRelativePath(name) || (data == nullptr && size > 0)) {
    TDLOGE("EpairArchiveWriter::WriteRecord failed: invalid record name or data, name=%s", name == nullptr ? "" : name);
    return INVALID_PARAM;
  }
  if (!impl_->written.insert(name).second) {
    TDLOGE("EpairArchiveWriter::WriteRecord failed: duplicate record %s", name);
    return INVALID_PARAM;
  }
  try {
    impl_->writer->writeRecord(name, data, size);
    return SUCCESS;
  } catch (const std::exception &error) {
    TDLOGE("EpairArchiveWriter::WriteRecord failed: %s, name=%s", error.what(), name);
    return FAILED;
  }
}

Status EpairArchiveWriter::Finish() {
  if (impl_ == nullptr || impl_->writer == nullptr) {
    return FAILED;
  }
  if (impl_->finished) {
    return SUCCESS;
  }
  try {
    impl_->writer->writeEndOfFile();
  } catch (const std::exception &error) {
    TDLOGE("EpairArchiveWriter::Finish failed: %s", error.what());
    return FAILED;
  }
  impl_->writer.reset();
  std::error_code ec;
  std::filesystem::rename(impl_->temp_path, impl_->path, ec);
  if (ec) {
    TDLOGE("EpairArchiveWriter::Finish failed: rename %s -> %s error=%s", impl_->temp_path.c_str(), impl_->path.c_str(),
           ec.message().c_str());
    std::filesystem::remove(impl_->temp_path, ec);
    return FAILED;
  }
  impl_->finished = true;
  return SUCCESS;
}

const char *EpairArchiveWriter::Path() const noexcept {
  return impl_ == nullptr ? "" : impl_->path.c_str();
}

}  // namespace td
