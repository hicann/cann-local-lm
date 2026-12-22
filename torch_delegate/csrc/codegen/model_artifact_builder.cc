/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "torch_delegate/model_artifact_builder.h"

#include <cstddef>
#include <string>
#include <vector>

#include "codegen/compile_options.h"
#include "codegen/model_artifact_builder.h"
#include "codegen/om1_artifact_builder.h"
#include "codegen/option_parser.h"
#include "common/logging/assert_macros.h"
#include "common/logging/logging.h"

namespace td {

class ModelArtifactBuilder::Impl {
 public:
  explicit Impl(const TdArtifactOptions *options) {
    if (options != nullptr && options->struct_size < sizeof(uint64_t)) {
      TDLOGE("ModelArtifactBuilder: TdArtifactOptions.struct_size must be set to sizeof(TdArtifactOptions)");
      init_status_ = INVALID_PARAM;
      return;
    }
    // 本入口只产出 OM1（ge_aot / om）；TdArtifactOptions 不暴露 model_format。
    opts_.model_format = "om";
    opts_.soc_version = internal::ReadStringOption(options, offsetof(TdArtifactOptions, soc_version), "");
    const std::string precision_mode =
        internal::ReadStringOption(options, offsetof(TdArtifactOptions, precision_mode), "");
    opts_.precision_mode = precision_mode.empty() ? "allow_fp32_to_fp16" : precision_mode;
    opts_.precision_mode_explicit = !precision_mode.empty();
    const std::string build_json =
        internal::ReadStringOption(options, offsetof(TdArtifactOptions, build_options_json), "");
    init_status_ = internal::ParseStringMap(build_json, "build_options_json", opts_.build_options);
  }

  Status InitStatus() const {
    return init_status_;
  }

  Status Build(ge::Graph &graph, const std::string &subgraph_name, TdArtifactOutput *out) {
    if (init_status_ != SUCCESS) {
      return init_status_;
    }
    // struct_size 同时是入参：调用方声明自己持有的结构体容量，运行侧只在该容量内写字段。
    if (out == nullptr || subgraph_name.empty() || out->struct_size < sizeof(TdArtifactOutput)) {
      TDLOGE("ModelArtifactBuilder: null output, empty subgraph name, or TdArtifactOutput.struct_size too small");
      return INVALID_PARAM;
    }
    if (opts_.model_format != "om") {
      TDLOGE("ModelArtifactBuilder: model_format=%s is not implemented", opts_.model_format.c_str());
      return UNIMPLEMENTED;
    }
    if (!opts_.soc_version.empty()) {
      // Build 不持有 GE 会话，而 aclgrphBuildModel 不接受 SoC 选项：soc_version 只能在会话初始化时生效。
      TDLOGE(
          "ModelArtifactBuilder: soc_version cannot be applied by Build; pass it to the GE offline session "
          "(aclgrphBuildInitialize ge.socVersion) instead");
      return INVALID_PARAM;
    }
    entries_.clear();
    view_.clear();
    Om1ArtifactBuilder builder;
    TD_CHK_STATUS(builder.Build(graph, subgraph_name, opts_, entries_));
    view_.resize(entries_.size());
    for (size_t i = 0; i < entries_.size(); ++i) {
      view_[i].logical_name = entries_[i].logical_name.c_str();
      view_[i].kind = static_cast<int32_t>(entries_[i].kind);
      view_[i].file_mode = entries_[i].file_mode;
      view_[i].data = entries_[i].data.data();
      view_[i].size = entries_[i].data.size();
    }
    out->struct_size = sizeof(TdArtifactOutput);
    out->entries = view_.data();
    out->entry_count = view_.size();
    return SUCCESS;
  }

 private:
  CompileOptions opts_;
  Status init_status_ = SUCCESS;
  ArtifactEntries entries_;            // 条目存储，view_ 指向其内部字符串与字节
  std::vector<TdArtifactEntry> view_;  // 对外视图，下次 Build 前有效
};

ModelArtifactBuilder::ModelArtifactBuilder(const TdArtifactOptions *options) : impl_(std::make_unique<Impl>(options)) {}

ModelArtifactBuilder::~ModelArtifactBuilder() = default;

Status ModelArtifactBuilder::InitStatus() const {
  return impl_ == nullptr ? INTERNAL_ERROR : impl_->InitStatus();
}

Status ModelArtifactBuilder::Build(ge::Graph &graph, const char *subgraph_name, TdArtifactOutput *out) {
  if (impl_ == nullptr || subgraph_name == nullptr || out == nullptr) {
    return INVALID_PARAM;
  }
  return impl_->Build(graph, std::string(subgraph_name), out);
}

}  // namespace td
