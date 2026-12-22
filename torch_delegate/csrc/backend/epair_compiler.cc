/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "torch_delegate/epair_compiler.h"

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "backend/epair_archive.h"
#include "backend/parsed_model.h"
#include "codegen/compile_options.h"
#include "codegen/hetero_codegen.h"
#include "codegen/option_parser.h"
#include "codegen/content_hash.h"
#include "common/cann_version.h"
#include "common/epair_archive_constants.h"
#include "common/logging/assert_macros.h"
#include "common/logging/logging.h"
#include "partitioner/epair_partitioner.h"
#include "partitioner/graph_partitioner.h"
#include "partitioner/partition_types.h"
#include "runtime/temp_dir.h"

namespace td {
namespace {

Status ToCompileOptions(const TdCompileOptions *options, CompileOptions &out) {
  // struct_size 是前向兼容的基础：非空选项却未填 struct_size 时，若按"字段不存在"处理会静默丢弃全部选项
  // （例如 reuse_existing_session=1），这里直接拒绝。
  if (options != nullptr && options->struct_size < sizeof(uint64_t)) {
    TDLOGE("EpairCompiler: TdCompileOptions.struct_size must be set to sizeof(TdCompileOptions)");
    return INVALID_PARAM;
  }
  out.backend = internal::ReadStringOption(options, offsetof(TdCompileOptions, backend), "ge_aot");
  out.model_format = internal::ReadStringOption(options, offsetof(TdCompileOptions, model_format), "om");
  out.soc_version = internal::ReadStringOption(options, offsetof(TdCompileOptions, soc_version), "");
  // precision_mode 是否显式设置需要区分：未设置时 build_options 里的 ge.exec.precision_mode(_v2) 优先。
  const std::string precision_mode =
      internal::ReadStringOption(options, offsetof(TdCompileOptions, precision_mode), "");
  out.precision_mode = precision_mode.empty() ? "allow_fp32_to_fp16" : precision_mode;
  out.precision_mode_explicit = !precision_mode.empty();
  const std::string global_json =
      internal::ReadStringOption(options, offsetof(TdCompileOptions, global_options_json), "");
  const std::string build_json =
      internal::ReadStringOption(options, offsetof(TdCompileOptions, build_options_json), "");
  out.external_weight_dir = internal::ReadStringOption(options, offsetof(TdCompileOptions, external_weight_dir), "");
  out.reuse_existing_session =
      internal::ReadInt32Option(options, offsetof(TdCompileOptions, reuse_existing_session), 0) != 0;
  out.keep_intermediates = internal::ReadInt32Option(options, offsetof(TdCompileOptions, keep_intermediates), 0) != 0;
  TD_CHK_STATUS(internal::ParseStringMap(global_json, "global_options_json", out.global_options));
  TD_CHK_STATUS(internal::ParseStringMap(build_json, "build_options_json", out.build_options));
  const char *inc = std::getenv("TORCH_DELEGATE_INC_DIR");
#ifdef TORCH_DELEGATE_SOURCE_DIR
  out.header_include_dir =
      (inc == nullptr || inc[0] == '\0') ? std::string(TORCH_DELEGATE_SOURCE_DIR) + "/csrc/inc/external" : inc;
#else
  out.header_include_dir = (inc == nullptr) ? "" : inc;
#endif
  const char *torch_inc = std::getenv("TORCH_DELEGATE_TORCH_INCLUDE_DIR");
  const char *torch_lib = std::getenv("TORCH_DELEGATE_TORCH_LIB_DIR");
  out.torch_include_dir = torch_inc == nullptr ? "" : torch_inc;
  out.torch_lib_dir = torch_lib == nullptr ? "" : torch_lib;
#ifdef TORCH_DELEGATE_CXX11_ABI
  out.cxx11_abi = TORCH_DELEGATE_CXX11_ABI;
#else
  out.cxx11_abi = 1;
#endif
  // GE 首次生效语义：reuse 时 global 级选项必然不生效，按严格报错原则拒绝而不是静默忽略。
  if (out.reuse_existing_session && (!out.global_options.empty() || !out.external_weight_dir.empty())) {
    TDLOGE("EpairCompiler: reuse_existing_session=1 conflicts with global_options_json / external_weight_dir");
    return INVALID_PARAM;
  }
  return SUCCESS;
}

bool HasSymScalarInput(const ParsedModel &model) {
  for (const auto &spec : model.InputSpecs()) {
    if (spec.input_kind == NodeInputKind::SymInt || spec.input_kind == NodeInputKind::SymFloat ||
        spec.input_kind == NodeInputKind::SymBool) {
      return true;
    }
  }
  return false;
}

std::string BuildId(const EpairArchive &archive, const CompileOptions &opts) {
  const RecordData record = archive.HasRecord(epair_spec::kAnnotatedModelJson)
                                ? archive.ReadRecord(epair_spec::kAnnotatedModelJson)
                                : archive.ReadRecord(epair_spec::kModelJson);
  std::string normalized = record.AsString();
  normalized += "\n";
  normalized += opts.backend + "|" + opts.model_format + "|" + opts.soc_version + "|" + opts.precision_mode + "|" +
                std::to_string(opts.reuse_existing_session ? 1 : 0) + "|" + opts.external_weight_dir;
  for (const auto &item : opts.global_options) {
    normalized += "|g:" + item.first + "=" + item.second;
  }
  for (const auto &item : opts.build_options) {
    normalized += "|b:" + item.first + "=" + item.second;
  }
  return internal::ContentHashHex(normalized);
}

// ge_aot 下 fallback 节点（ascend_ir.source==""）降级为 CPU 段：编译期打印降级清单（TDLOGW）。
void LogFallbackDegradation(const ParsedModel &model, const PartitionedGraph &graph) {
  std::string degraded;
  for (const ExecutionUnit &unit : graph.units) {
    if (unit.kind != ExecutionUnit::Kind::kCpuSegment) {
      continue;
    }
    for (size_t node_index : unit.node_indices) {
      const ParsedNode &node = model.Nodes()[node_index];
      if (node.ascend_ir.has_value() && node.ascend_ir->source.empty()) {
        degraded += (degraded.empty() ? "" : ", ") + node.name;
      }
    }
  }
  if (!degraded.empty()) {
    TDLOGW(
        "EpairCompiler: fallback nodes are degraded to CPU segments under ge_aot (host callback ops cannot be "
        "compiled into an offline OM): [%s]",
        degraded.c_str());
  }
}

// 切图 Error 统一映射 INVALID_PARAM；CPU 段消费权重属于 v1 能力边界，按设计映射 UNIMPLEMENTED。
// 逐条 issue 已由 EpairPartitioner 在抛出前打印，这里只汇总状态，避免同一批问题打两遍日志。
Status PartitionErrorToStatus(const PartitionError &error) {
  for (const auto &issue : error.validation.issues) {
    if (issue.code == "CPU_SEGMENT_WEIGHT_INPUT") {
      return UNIMPLEMENTED;
    }
  }
  return INVALID_PARAM;
}

Status CompileWithOptions(const CompileOptions &opts, const char *input_epair, const char *output_epair) {
  std::unique_ptr<EpairArchive> archive = EpairArchive::TryCreate(input_epair);
  if (archive == nullptr) {
    TDLOGE("EpairCompiler: cannot open input archive, path=%s", input_epair);
    return INVALID_PARAM;
  }
  if (archive->Kind() != EpairKind::kAnnotated) {
    TDLOGE("EpairCompiler: input must be annotated.epair, kind=%d, path=%s", static_cast<int>(archive->Kind()),
           input_epair);
    return INVALID_PARAM;
  }

  PartitionPolicy policy;
  policy.fallback_nodes_to_npu = (opts.backend == "ge_jit");
  PartitionedGraph graph;
  try {
    TD_CHK_STATUS(EpairPartitioner::Partition(*archive, policy, graph));
  } catch (const PartitionError &error) {
    return PartitionErrorToStatus(error);
  }

  ValidationResult issues;
  ParsedModel model;
  TD_CHK_STATUS(EpairPartitioner::LoadModel(*archive, model, issues));
  if (HasSymScalarInput(model)) {
    TDLOGW("EpairCompiler: dynamic-shape sym scalar inputs are not supported by AOT; use the JIT path");
    return UNIMPLEMENTED;
  }
  LogFallbackDegradation(model, graph);

  internal::TempDir work_dir;
  TD_CHK_STATUS(work_dir.Create("td_compile"));
  const std::string build_id = BuildId(*archive, opts);
  HeteroCodegen codegen(opts, work_dir.Path(), *archive, input_epair);
  const Status status = codegen.Run(graph, model, output_epair, build_id);
  if (status == SUCCESS && opts.keep_intermediates) {
    // 中间产物（runner.cpp / runner.so）对调试有价值：按选项保留工作目录而不是随 RAII 删除。
    TDLOGI("EpairCompiler: intermediates kept at %s", work_dir.Keep().c_str());
  }
  if (status != SUCCESS) {
    // 归档写入器先写临时文件、Finish 后才原子重命名，失败时不会产生输出，也不会动已存在的目标文件。
    TDLOGE("EpairCompiler: CompileDeployable failed, status=%lld", static_cast<long long>(status));
  }
  return status;
}

}  // namespace

bool IsOm2ArtifactSupported() {
  // OM2 生成侧（GE codegen）尚未交付，当前恒为 false；供调用方在编译开始前查询能力。
  return false;
}

class EpairCompiler::Impl {
 public:
  explicit Impl(const TdCompileOptions *options) {
    init_status_ = ToCompileOptions(options, opts_);
  }

  Status InitStatus() const {
    return init_status_;
  }

  Status Compile(const char *input_epair, const char *output_epair) {
    if (init_status_ != SUCCESS) {
      return init_status_;
    }
    if (input_epair == nullptr || output_epair == nullptr) {
      TDLOGE("EpairCompiler: null path");
      return INVALID_PARAM;
    }
    if (opts_.backend != "ge_aot" || opts_.model_format != "om") {
      // 当前只实现 ge_aot/om：om2 还依赖 GE 侧 codegen（IsOm2ArtifactSupported()），ge_jit 留待后续版本。
      TDLOGE(
          "EpairCompiler: backend=%s model_format=%s is not implemented (only ge_aot/om is supported; om2 "
          "requires GE OM2 codegen, ge_jit is not implemented yet)",
          opts_.backend.c_str(), opts_.model_format.c_str());
      return UNIMPLEMENTED;
    }
    return CompileWithOptions(opts_, input_epair, output_epair);
  }

 private:
  CompileOptions opts_;
  Status init_status_ = SUCCESS;
};

EpairCompiler::EpairCompiler(const TdCompileOptions *options) : impl_(std::make_unique<Impl>(options)) {}

EpairCompiler::~EpairCompiler() = default;

Status EpairCompiler::InitStatus() const {
  return impl_ == nullptr ? INTERNAL_ERROR : impl_->InitStatus();
}

Status EpairCompiler::CompileDeployable(const char *input_epair, const char *output_epair) {
  if (impl_ == nullptr) {
    return INVALID_PARAM;
  }
  return impl_->Compile(input_epair, output_epair);
}

}  // namespace td
