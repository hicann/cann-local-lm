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

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include <sys/stat.h>

#if defined(_WIN32) && !defined(S_ISREG)
#define S_ISREG(mode) (((mode) & _S_IFMT) == _S_IFREG)
#endif

namespace executorch_npu {

// Tool inputs (prompt/bin files) are loaded whole into memory, so keep a hard
// upper bound to turn a wrong path into a clear error instead of an unbounded
// allocation.
constexpr uint64_t kMaxToolInputBytes = 256ULL * 1024ULL * 1024ULL;

enum class FileReadStatus {
  kOk = 0,
  kStatFailed,
  kNotRegularFile,
  kEmptyFile,
  kTooLarge,
  kOpenFailed,
  kTellgFailed,
  kSeekFailed,
  kShortRead,
};

inline const char *FileReadStatusName(FileReadStatus status) {
  switch (status) {
    case FileReadStatus::kOk:
      return "ok";
    case FileReadStatus::kStatFailed:
      return "stat failed";
    case FileReadStatus::kNotRegularFile:
      return "not a regular file";
    case FileReadStatus::kEmptyFile:
      return "empty file";
    case FileReadStatus::kTooLarge:
      return "file too large";
    case FileReadStatus::kOpenFailed:
      return "open failed";
    case FileReadStatus::kTellgFailed:
      return "tellg failed";
    case FileReadStatus::kSeekFailed:
      return "seek failed";
    case FileReadStatus::kShortRead:
      return "short read";
  }
  return "unknown";
}

// Reads exactly `expected_size` bytes from an already opened binary stream and
// verifies that the stream actually delivered all of them. Exposed so tests can
// cover the short-read path (a file truncated between stat() and read()).
inline FileReadStatus ReadOpenedBinaryStream(std::ifstream &stream, uint64_t expected_size, std::vector<uint8_t> *data,
                                             const std::string &path, std::string *error) {
  if (data == nullptr) {
    return FileReadStatus::kOpenFailed;
  }
  data->clear();
  if (expected_size > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max())) {
    if (error) *error = "file is too large to read: '" + path + "'";
    return FileReadStatus::kTooLarge;
  }
  stream.seekg(0, std::ios::beg);
  if (!stream) {
    if (error) *error = "cannot seek to the start of '" + path + "'";
    return FileReadStatus::kSeekFailed;
  }
  data->resize(static_cast<size_t>(expected_size));
  stream.read(reinterpret_cast<char *>(data->data()), static_cast<std::streamsize>(expected_size));
  const std::streamsize got = stream.gcount();
  if (!stream || static_cast<uint64_t>(got) != expected_size) {
    data->clear();
    if (error) {
      *error = "short read from '" + path + "': expected " + std::to_string(expected_size) + " bytes, got " +
               std::to_string(got) + " bytes";
    }
    return FileReadStatus::kShortRead;
  }
  return FileReadStatus::kOk;
}

// Reads a regular file into `data` after verifying with stat() that the path
// exists, is a regular file (not a directory, FIFO or device) and is within
// `max_bytes`. Empty files are an explicit error: callers must not treat them
// as a successful read.
inline FileReadStatus ReadRegularFile(const std::string &path, std::vector<uint8_t> *data, std::string *error,
                                      uint64_t max_bytes = kMaxToolInputBytes) {
  if (data == nullptr) {
    return FileReadStatus::kOpenFailed;
  }
  data->clear();
  struct stat info {};
  if (stat(path.c_str(), &info) != 0) {
    if (error) *error = "cannot stat '" + path + "': " + std::strerror(errno);
    return FileReadStatus::kStatFailed;
  }
  if (!S_ISREG(info.st_mode)) {
    if (error) *error = "not a regular file: '" + path + "'";
    return FileReadStatus::kNotRegularFile;
  }
  if (info.st_size <= 0) {
    if (error) *error = "empty file: '" + path + "'";
    return FileReadStatus::kEmptyFile;
  }
  const uint64_t stat_size = static_cast<uint64_t>(info.st_size);
  if (stat_size > max_bytes) {
    if (error) *error = "file exceeds the " + std::to_string(max_bytes) + "-byte limit: '" + path + "'";
    return FileReadStatus::kTooLarge;
  }
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream) {
    if (error) *error = "cannot open '" + path + "'";
    return FileReadStatus::kOpenFailed;
  }
  const std::streampos position = stream.tellg();
  if (!stream || position == std::streampos(-1)) {
    if (error) *error = "cannot determine the size of '" + path + "'";
    return FileReadStatus::kTellgFailed;
  }
  const std::streamoff raw_size = position;
  if (raw_size < 0) {
    if (error) *error = "cannot determine the size of '" + path + "'";
    return FileReadStatus::kTellgFailed;
  }
  const uint64_t size = static_cast<uint64_t>(raw_size);
  if (size != stat_size) {
    if (error) *error = "file size changed while opening '" + path + "'";
    return FileReadStatus::kTellgFailed;
  }
  if (size == 0) {
    if (error) *error = "empty file: '" + path + "'";
    return FileReadStatus::kEmptyFile;
  }
  if (size > max_bytes) {
    if (error) *error = "file exceeds the " + std::to_string(max_bytes) + "-byte limit: '" + path + "'";
    return FileReadStatus::kTooLarge;
  }
  return ReadOpenedBinaryStream(stream, size, data, path, error);
}

}  // namespace executorch_npu
