/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef TORCH_DELEGATE_COMMON_LOGGING_LOGGING_H
#define TORCH_DELEGATE_COMMON_LOGGING_LOGGING_H

#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

#include "acl/acl_base_rt.h"

namespace td {
inline const char *TDBaseName(const char *path) {
  const char *base = std::strrchr(path, '/');
  return base == nullptr ? path : base + 1;
}

struct LogSite {
  const char *func;
  const char *file;
  uint32_t line;
};

inline void LogChunked(aclLogLevel level, const LogSite &site, const char *prefix, const std::string &text) {
  constexpr size_t kMaxLogChunkSize = 800;
  const size_t chunks = (text.size() + kMaxLogChunkSize - 1) / kMaxLogChunkSize;
  size_t chunk_idx = 0;
  for (size_t pos = 0; pos < text.size(); pos += kMaxLogChunkSize, ++chunk_idx) {
    aclAppLog(level, site.func, site.file, site.line, "%s [%zu/%zu]: %s", prefix, chunk_idx + 1, chunks,
              text.substr(pos, kMaxLogChunkSize).c_str());
  }
}

namespace internal {
// 本次调用内第一条 ERROR 日志的线程本地副本（最先报错处即根因，其后的 ERROR 多为逐层向上的 Check failed 包装）。
// plog 之外没有诊断通道，C ABI 的 LastError 借此带出具体根因；
// 仅在线程开启捕获（sink 非空）时才格式化，其余调用只多一次指针判空。
inline thread_local std::string *g_error_log_sink = nullptr;

inline void CaptureErrorLog(const char *fmt, ...) noexcept {
  if (g_error_log_sink == nullptr || !g_error_log_sink->empty()) {
    return;
  }
  char buffer[1024] = {0};
  va_list args;
  va_start(args, fmt);
  std::vsnprintf(buffer, sizeof(buffer), fmt, args);
  va_end(args);
  try {
    *g_error_log_sink = buffer;
  } catch (...) {
  }
}
}  // namespace internal

// RAII：构造后本线程的 ERROR 日志写入 sink，析构时关闭捕获。不支持嵌套。
class ErrorLogCapture {
 public:
  explicit ErrorLogCapture(std::string *sink) noexcept {
    internal::g_error_log_sink = sink;
    if (sink != nullptr) {
      sink->clear();
    }
  }
  ~ErrorLogCapture() {
    internal::g_error_log_sink = nullptr;
  }
  ErrorLogCapture(const ErrorLogCapture &) = delete;
  ErrorLogCapture &operator=(const ErrorLogCapture &) = delete;
};
}  // namespace td
#define TDLOGI(fmt, ...) aclAppLog(ACL_INFO, __FUNCTION__, td::TDBaseName(__FILE__), __LINE__, fmt, ##__VA_ARGS__)
#define TDLOGE(fmt, ...)                                                                        \
  do {                                                                                          \
    td::internal::CaptureErrorLog(fmt, ##__VA_ARGS__);                                          \
    aclAppLog(ACL_ERROR, __FUNCTION__, td::TDBaseName(__FILE__), __LINE__, fmt, ##__VA_ARGS__); \
  } while (0)
#define TDLOGW(fmt, ...) aclAppLog(ACL_WARNING, __FUNCTION__, td::TDBaseName(__FILE__), __LINE__, fmt, ##__VA_ARGS__)
#define TDLOGD(fmt, ...) aclAppLog(ACL_DEBUG, __FUNCTION__, td::TDBaseName(__FILE__), __LINE__, fmt, ##__VA_ARGS__)
#define TDLOG_CHUNKED(level, prefix, text) \
  td::LogChunked(level, td::LogSite{__FUNCTION__, td::TDBaseName(__FILE__), __LINE__}, prefix, text)
#endif
