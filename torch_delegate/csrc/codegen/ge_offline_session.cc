/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "codegen/ge_offline_session.h"

#include <map>
#include <mutex>
#include <string>

#include <ge/ge_api_v2.h>
#include <ge/ge_ir_build.h>

#include "codegen/ge_compiler_api.h"
#include "codegen/option_parser.h"
#include "common/ge_error_utils.h"
#include "common/logging/assert_macros.h"
#include "common/logging/logging.h"

namespace td {
namespace {

// aclgrphBuildInitialize / Finalize 操作的是进程全局的 GELib：多个编译任务并发或嵌套持有时，
// 先析构者不得直接 Finalize。用进程级引用计数保证只在 0->1 时 Initialize、1->0 时 Finalize。
std::mutex g_session_mutex;
size_t g_session_refcount = 0;
std::map<std::string, std::string> g_session_options;

}  // namespace

Status GeOfflineSession::Acquire(const CompileOptions &opts, GeOfflineSession &out) {
  std::lock_guard<std::mutex> lock(g_session_mutex);
  if (out.active_) {
    TDLOGE("GeOfflineSession: session already acquired");
    return INVALID_PARAM;
  }
  if (opts.reuse_existing_session) {
    TDLOGI("GeOfflineSession: reuse existing GE session, initialize/finalize skipped");
    return SUCCESS;
  }
  // libge_compiler.so 按需加载：仅部署执行（不含编译器）的环境在这里得到 UNIMPLEMENTED，而不是加载 backend 失败。
  const internal::GeCompilerApi *ge = nullptr;
  TD_CHK_STATUS(internal::AcquireGeCompilerApi(ge));
  std::map<std::string, std::string> global_options = opts.global_options;
  if (!opts.soc_version.empty()) {
    global_options["ge.socVersion"] = opts.soc_version;
  }
  if (!opts.external_weight_dir.empty()) {
    global_options["ge.externalWeightDir"] = opts.external_weight_dir;
  }
  if (g_session_refcount > 0) {
    // 已有会话：GE 的 Initialize 只在首次生效，此时传入的选项不会生效，必须与首次一致。
    if (global_options != g_session_options) {
      TDLOGE("GeOfflineSession: a GE offline session is already active with different global options");
      return INVALID_PARAM;
    }
    ++g_session_refcount;
    out.active_ = true;
    TDLOGI("GeOfflineSession: joined the active GE offline session, refcount=%zu", g_session_refcount);
    return SUCCESS;
  }
  // AscendString 重载按非 const 引用接收 options（GE 既有签名），直接传入可变对象。
  std::map<ge::AscendString, ge::AscendString> ascend_options = internal::ToAscendStringMap(global_options);
  const ge::graphStatus status = ge->initialize(ascend_options);
  if (status != ge::GRAPH_SUCCESS) {
    TDLOGE("GeOfflineSession: aclgrphBuildInitialize failed, status=%u, error=%s", static_cast<unsigned>(status),
           internal::GeErrorMessage().c_str());
    return FAILED;
  }
  g_session_refcount = 1;
  g_session_options = global_options;
  out.active_ = true;
  TDLOGI("GeOfflineSession: GE offline session acquired");
  return SUCCESS;
}

GeOfflineSession::~GeOfflineSession() {
  if (active_) {
    std::lock_guard<std::mutex> lock(g_session_mutex);
    active_ = false;
    if (g_session_refcount == 0) {
      return;
    }
    --g_session_refcount;
    if (g_session_refcount == 0) {
      // 引用计数 > 0 说明 Acquire 已成功加载编译器入口，这里必然可用。
      const internal::GeCompilerApi *ge = nullptr;
      if (internal::AcquireGeCompilerApi(ge) != SUCCESS || ge == nullptr) {
        return;
      }
      ge->finalize();
      g_session_options.clear();
      TDLOGI("GeOfflineSession: GE offline session released");
    }
  }
}

}  // namespace td
