/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or in compliance with the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License in the specific language governing permissions and limitations under the License.
 */

#ifndef TORCH_DELEGATE_GE_COMPILER_API_H
#define TORCH_DELEGATE_GE_COMPILER_API_H

#include <map>

#include <ge/ge_api_v2.h>
#include <ge/ge_ir_build.h>

#include "torch_delegate/td_types.h"

namespace td {
namespace internal {

// GE 离线编译入口（aclgrphBuild*），符号来自 libge_compiler.so（仅 CANN toolkit / compiler 提供）。
// backend 不以 DT_NEEDED 强依赖该库：仅部署执行 deployable.epair（td::aot::LoadEpair）的环境可以只装 runtime。
// 函数指针类型与 ge_api_v2.h / ge_ir_build.h 的声明逐一对应（见 .cc 中的重载解析校验）。
using GeBuildInitializeFn = ge::graphStatus (*)(std::map<ge::AscendString, ge::AscendString> &);
using GeBuildFinalizeFn = void (*)();
using GeBuildModelFn = ge::graphStatus (*)(const ge::Graph &, const std::map<ge::AscendString, ge::AscendString> &,
                                           ge::ModelBufferData &);

struct GeCompilerApi {
  GeBuildInitializeFn initialize = nullptr;
  GeBuildFinalizeFn finalize = nullptr;
  GeBuildModelFn build_model = nullptr;
};

// 进程级只加载一次（dlopen + dlsym，句柄常驻）。libge_compiler.so 不可加载或缺少符号时返回 UNIMPLEMENTED，
// 错误日志含 dlerror() 信息；此时所有离线编译接口（EpairCompiler / ModelArtifactBuilder）均报未实现。
Status AcquireGeCompilerApi(const GeCompilerApi *&out);

}  // namespace internal
}  // namespace td

#endif  // TORCH_DELEGATE_GE_COMPILER_API_H
