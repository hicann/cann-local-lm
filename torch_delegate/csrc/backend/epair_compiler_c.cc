/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "backend/epair_compiler_c.h"

#include <cstdint>
#include <exception>
#include <memory>
#include <string>
#include <utility>

#include "codegen/compile_options.h"
#include "codegen/ge_offline_session.h"
#include "codegen/option_parser.h"
#include "common/logging/assert_macros.h"
#include "common/logging/logging.h"

namespace {

thread_local std::string g_last_error;
// 本次 C ABI 调用内第一条 ERROR 日志（根因）：LastError 借此带出具体信息（plog 之外的诊断通道）。
thread_local std::string g_error_detail;

void SetLastError(std::string message, td::Status status) {
  message += ": status=";
  message += td::StatusName(status);
  if (!g_error_detail.empty()) {
    message += " (";
    message += g_error_detail;
    message += ")";
  }
  g_last_error = std::move(message);
}

// C ABI 异常边界：C++ 异常不得穿过 ctypes 边界。
template <typename Callable>
int64_t RunGuarded(const char *stage, Callable &&callable) {
  td::ErrorLogCapture capture(&g_error_detail);
  try {
    const int64_t status = callable();
    // 成功调用清掉上一次失败遗留的错误串：LastError 只在最近一次调用失败时才有意义。
    if (status == td::SUCCESS) {
      g_last_error.clear();
    }
    return status;
  } catch (const std::exception &e) {
    try {
      SetLastError(std::string(stage) + " failed: " + e.what(), td::INTERNAL_ERROR);
    } catch (...) {
    }
    TDLOGE("TdEpairCompiler%s exception: %s", stage, e.what());
    return td::INTERNAL_ERROR;
  } catch (...) {
    try {
      SetLastError(std::string(stage) + " failed: unknown exception", td::INTERNAL_ERROR);
    } catch (...) {
    }
    TDLOGE("TdEpairCompiler%s unknown exception", stage);
    return td::INTERNAL_ERROR;
  }
}

}  // namespace

int64_t TdEpairCompilerCreate(const td::TdCompileOptions *options, TdEpairCompilerHandle **handle) {
  return RunGuarded("Create", [&]() -> int64_t {
    if (handle == nullptr) {
      SetLastError("Create failed: handle out param is null", td::INVALID_PARAM);
      TDLOGE("TdEpairCompilerCreate failed: handle out param is null");
      return td::INVALID_PARAM;
    }
    *handle = nullptr;
    std::unique_ptr<td::EpairCompiler> compiler(new td::EpairCompiler(options));
    // 选项非法（如 struct_size 未填、build_options_json 不是 JSON 对象）在 Create 即报错，不产出半有效句柄。
    const td::Status init_status = compiler->InitStatus();
    if (init_status != td::SUCCESS) {
      SetLastError("Create failed: invalid TdCompileOptions", init_status);
      return init_status;
    }
    *handle = reinterpret_cast<TdEpairCompilerHandle *>(compiler.release());
    return td::SUCCESS;
  });
}

int64_t TdEpairCompilerCompileDeployable(TdEpairCompilerHandle *handle, const char *input_epair,
                                         const char *output_epair) {
  return RunGuarded("CompileDeployable", [&]() -> int64_t {
    if (handle == nullptr) {
      SetLastError("CompileDeployable failed: handle is null", td::INVALID_PARAM);
      return td::INVALID_PARAM;
    }
    auto *compiler = reinterpret_cast<td::EpairCompiler *>(handle);
    const td::Status status = compiler->CompileDeployable(input_epair, output_epair);
    if (status != td::SUCCESS) {
      SetLastError("CompileDeployable failed", status);
    }
    return status;
  });
}

int64_t TdEpairCompilerDestroy(TdEpairCompilerHandle *handle) {
  return RunGuarded("Destroy", [&]() -> int64_t {
    if (handle == nullptr) {
      return td::SUCCESS;
    }
    delete reinterpret_cast<td::EpairCompiler *>(handle);
    return td::SUCCESS;
  });
}

const char *TdEpairCompilerLastError() {
  return g_last_error.c_str();
}

int64_t TdIsOm2ArtifactSupported() {
  return td::IsOm2ArtifactSupported() ? 1 : 0;
}

int64_t TdGeOfflineSessionAcquire(const char *soc_version, const char *global_options_json,
                                  const char *external_weight_dir, TdGeOfflineSessionHandle **handle) {
  return RunGuarded("SessionAcquire", [&]() -> int64_t {
    if (handle == nullptr) {
      SetLastError("SessionAcquire failed: handle out param is null", td::INVALID_PARAM);
      return td::INVALID_PARAM;
    }
    *handle = nullptr;
    td::CompileOptions opts;
    if (soc_version != nullptr) {
      opts.soc_version = soc_version;
    }
    if (external_weight_dir != nullptr) {
      opts.external_weight_dir = external_weight_dir;
    }
    const std::string global_json = global_options_json == nullptr ? std::string() : std::string(global_options_json);
    const td::Status parse_status =
        td::internal::ParseStringMap(global_json, "global_options_json", opts.global_options);
    if (parse_status != td::SUCCESS) {
      SetLastError("SessionAcquire failed: invalid global_options_json", parse_status);
      return parse_status;
    }
    std::unique_ptr<td::GeOfflineSession> session(new td::GeOfflineSession());
    const td::Status status = td::GeOfflineSession::Acquire(opts, *session);
    if (status != td::SUCCESS) {
      SetLastError("SessionAcquire failed", status);
      return status;
    }
    *handle = reinterpret_cast<TdGeOfflineSessionHandle *>(session.release());
    return td::SUCCESS;
  });
}

int64_t TdGeOfflineSessionRelease(TdGeOfflineSessionHandle *handle) {
  return RunGuarded("SessionRelease", [&]() -> int64_t {
    if (handle == nullptr) {
      return td::SUCCESS;
    }
    delete reinterpret_cast<td::GeOfflineSession *>(handle);
    return td::SUCCESS;
  });
}
