/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "codegen/om1_artifact_builder.h"

#include <cstring>
#include <map>
#include <string>
#include <utility>

#include <ge/ge_api_v2.h>
#include <ge/ge_ir_build.h>

#include "codegen/ge_compiler_api.h"
#include "codegen/option_parser.h"
#include "common/ge_error_utils.h"
#include "common/logging/assert_macros.h"
#include "common/logging/logging.h"

namespace td {
namespace {

constexpr char kPrecisionModeV1[] = "ge.exec.precision_mode";
constexpr char kPrecisionModeV2[] = "ge.exec.precision_mode_v2";

// ge.exec.precision_mode 与 ge.exec.precision_mode_v2 互斥：用户未显式设置 precision_mode 时，
// build_options 里已有的精度选项优先，不再写入默认值；显式设置与 build_options 冲突则报错而不是静默覆盖。
Status ResolvePrecisionModeOptions(const CompileOptions &opts, std::map<std::string, std::string> &build_options) {
  const bool has_v1 = build_options.count(kPrecisionModeV1) > 0;
  const bool has_v2 = build_options.count(kPrecisionModeV2) > 0;
  if (has_v1 && has_v2) {
    TDLOGE("Om1ArtifactBuilder: %s and %s are mutually exclusive", kPrecisionModeV1, kPrecisionModeV2);
    return INVALID_PARAM;
  }
  if (!opts.precision_mode_explicit) {
    if (!has_v1 && !has_v2 && !opts.precision_mode.empty()) {
      build_options[kPrecisionModeV1] = opts.precision_mode;
    }
    return SUCCESS;
  }
  if (has_v2) {
    TDLOGE("Om1ArtifactBuilder: precision_mode=%s conflicts with %s in build_options", opts.precision_mode.c_str(),
           kPrecisionModeV2);
    return INVALID_PARAM;
  }
  if (has_v1 && build_options[kPrecisionModeV1] != opts.precision_mode) {
    TDLOGE("Om1ArtifactBuilder: precision_mode=%s conflicts with %s=%s in build_options", opts.precision_mode.c_str(),
           kPrecisionModeV1, build_options[kPrecisionModeV1].c_str());
    return INVALID_PARAM;
  }
  build_options[kPrecisionModeV1] = opts.precision_mode;
  return SUCCESS;
}

}  // namespace

const char *ArtifactKindName(ArtifactKind kind) {
  switch (kind) {
    case ArtifactKind::kOm:
      return "om";
    case ArtifactKind::kModelSo:
      return "model_so";
    case ArtifactKind::kManifest:
      return "manifest";
    case ArtifactKind::kBin:
      return "bin";
    case ArtifactKind::kExternalWeight:
      return "external_weight";
  }
  return "unknown";
}

Status Om1ArtifactBuilder::Build(ge::Graph &graph, const std::string &subgraph_name, const CompileOptions &opts,
                                 ArtifactEntries &out) {
  // libge_compiler.so 按需加载：仅部署执行（不含编译器）的环境在这里得到 UNIMPLEMENTED，而不是加载 backend 失败。
  const internal::GeCompilerApi *ge = nullptr;
  TD_CHK_STATUS(internal::AcquireGeCompilerApi(ge));
  // GE 的 aclgrphBuildModel 只接受 ir_builder_suppported_options 白名单内的键（ge.exec.precision_mode / input_shape /
  // ge.externalWeight …）；SoC 版本不是 per-model 选项，只能经 aclgrphBuildInitialize 的 ge.socVersion 生效。
  std::map<std::string, std::string> build_options = opts.build_options;
  TD_CHK_STATUS(ResolvePrecisionModeOptions(opts, build_options));
  std::map<ge::AscendString, ge::AscendString> ascend_options = internal::ToAscendStringMap(build_options);
  ge::ModelBufferData model;
  const ge::graphStatus status = ge->build_model(graph, ascend_options, model);
  if (status != ge::GRAPH_SUCCESS || model.data == nullptr || model.length == 0) {
    TDLOGE("Om1ArtifactBuilder: aclgrphBuildModel failed, subgraph=%s, status=%u, error=%s", subgraph_name.c_str(),
           static_cast<unsigned>(status), internal::GeErrorMessage().c_str());
    return FAILED;
  }
  ArtifactEntry entry;
  entry.logical_name = "npu/" + subgraph_name + ".om";
  entry.kind = ArtifactKind::kOm;
  entry.file_mode = 0644;
  entry.data.resize(static_cast<size_t>(model.length));
  std::memcpy(entry.data.data(), model.data.get(), static_cast<size_t>(model.length));
  TDLOGI("Om1ArtifactBuilder: built subgraph=%s, bytes=%zu", subgraph_name.c_str(), entry.data.size());
  out.push_back(std::move(entry));
  return SUCCESS;
}

}  // namespace td
