/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or in compliance with the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License in the specific language governing permissions and limitations under the License.
 */

#include "codegen/ge_compiler_api.h"

#include <dlfcn.h>

#include <mutex>
#include <type_traits>
#include <string>

#include "common/logging/logging.h"

namespace td {
namespace internal {
namespace {

constexpr const char *kGeCompilerLibrary = "libge_compiler.so";

// ge::aclgrphBuild* 的 C++ 符号名（Itanium ABI），与 ge_ir_build.h 中选定的重载一一对应。
// 这些签名若随 CANN 头文件变化，下方的重载解析校验会先在编译期失败。
constexpr const char *kInitializeSymbol =
    "_ZN2ge22aclgrphBuildInitializeERSt3mapINS_12AscendStringES1_"
    "St4lessIS1_ESaISt4pairIKS1_S1_EEE";
constexpr const char *kFinalizeSymbol = "_ZN2ge20aclgrphBuildFinalizeEv";
constexpr const char *kBuildModelSymbol =
    "_ZN2ge17aclgrphBuildModelERKNS_5GraphERKSt3mapINS_12AscendStringES4_"
    "St4lessIS4_ESaISt4pairIKS4_S4_EEERNS_15ModelBufferDataE";

// 编译期校验：头文件中存在与函数指针类型精确匹配的重载（签名漂移时在这里编译失败，而不是运行期错调用）。
// 只在未求值上下文中做重载解析，不产生对 aclgrphBuild* 的符号引用——backend 仍然不链接 libge_compiler。
static_assert(
    std::is_same_v<decltype(static_cast<GeBuildInitializeFn>(&ge::aclgrphBuildInitialize)), GeBuildInitializeFn>);
static_assert(std::is_same_v<decltype(static_cast<GeBuildFinalizeFn>(&ge::aclgrphBuildFinalize)), GeBuildFinalizeFn>);
static_assert(std::is_same_v<decltype(static_cast<GeBuildModelFn>(&ge::aclgrphBuildModel)), GeBuildModelFn>);

template <typename Fn>
bool LoadSymbol(void *handle, const char *name, Fn &out, std::string &error) {
  // dlsym 返回 void*；对象指针到函数指针的转换按 POSIX 约定经 reinterpret_cast 完成。
  void *symbol = ::dlsym(handle, name);
  if (symbol == nullptr) {
    const char *detail = ::dlerror();
    error = std::string(name) + ": " + (detail == nullptr ? "symbol not found" : detail);
    return false;
  }
  out = reinterpret_cast<Fn>(symbol);
  return true;
}

void LoadGeCompilerApi(GeCompilerApi &api, Status &status) {
  void *handle = ::dlopen(kGeCompilerLibrary, RTLD_NOW | RTLD_GLOBAL);
  if (handle == nullptr) {
    const char *detail = ::dlerror();
    TDLOGE("GeCompilerApi: cannot load %s, offline compilation is unavailable on this deployment: %s",
           kGeCompilerLibrary, detail == nullptr ? "unknown error" : detail);
    return;
  }
  std::string error;
  if (!LoadSymbol(handle, kInitializeSymbol, api.initialize, error) ||
      !LoadSymbol(handle, kFinalizeSymbol, api.finalize, error) ||
      !LoadSymbol(handle, kBuildModelSymbol, api.build_model, error)) {
    // 句柄不关闭：缺少符号说明运行环境的 CANN 与构建头文件不匹配，重试没有意义。
    TDLOGE("GeCompilerApi: %s does not export the expected aclgrphBuild* symbols: %s", kGeCompilerLibrary,
           error.c_str());
    return;
  }
  status = SUCCESS;
}

}  // namespace

Status AcquireGeCompilerApi(const GeCompilerApi *&out) {
  static GeCompilerApi api;
  static std::once_flag load_once;
  static Status load_status = UNIMPLEMENTED;
  std::call_once(load_once, [] { LoadGeCompilerApi(api, load_status); });
  out = load_status == SUCCESS ? &api : nullptr;
  return load_status;
}

}  // namespace internal
}  // namespace td
