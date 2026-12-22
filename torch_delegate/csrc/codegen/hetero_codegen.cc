/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "codegen/hetero_codegen.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "backend/subgraph_graph_builder.h"
#include "codegen/external_weight_collector.h"
#include "codegen/ge_offline_session.h"
#include "codegen/model_artifact_builder.h"
#include "codegen/om1_artifact_builder.h"
#include "codegen/runner_codegen.h"
#include "codegen/runner_compiler.h"
#include "common/cann_version.h"
#include "common/epair_archive_constants.h"
#include "common/epair_archive_writer.h"
#include "common/logging/assert_macros.h"
#include "common/logging/logging.h"
#include "torch_delegate/td_runner_api.h"

namespace td {

struct SubgraphArtifacts {
  size_t unit_index = 0;
  ArtifactEntries entries;
};

namespace {

constexpr int kDeployableLayoutVersion = 1;

std::string ModeToString(int32_t mode) {
  char buffer[8] = {0};
  std::snprintf(buffer, sizeof(buffer), "0%o", static_cast<unsigned>(mode));
  return buffer;
}

nlohmann::ordered_json EntryKindJson(const ArtifactEntries &entries) {
  nlohmann::ordered_json files = nlohmann::ordered_json::array();
  for (const ArtifactEntry &entry : entries) {
    nlohmann::ordered_json item = nlohmann::ordered_json::object();
    item["name"] = entry.logical_name;
    item["kind"] = ArtifactKindName(entry.kind);
    item["mode"] = ModeToString(entry.file_mode);
    files.push_back(item);
  }
  return files;
}

Status WriteFile(const std::string &path, const void *data, size_t size) {
  std::ofstream stream(path, std::ios::binary);
  if (!stream) {
    TDLOGE("HeteroCodegen: open %s for write failed", path.c_str());
    return FAILED;
  }
  stream.write(static_cast<const char *>(data), static_cast<std::streamsize>(size));
  return stream ? SUCCESS : FAILED;
}

Status ReadFile(const std::string &path, std::vector<uint8_t> &out) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream) {
    TDLOGE("HeteroCodegen: open %s for read failed", path.c_str());
    return FAILED;
  }
  const std::streamoff size = stream.tellg();
  if (size < 0) {
    TDLOGE("HeteroCodegen: tellg %s failed", path.c_str());
    return FAILED;
  }
  stream.seekg(0, std::ios::beg);
  out.resize(static_cast<size_t>(size));
  if (size > 0) {
    stream.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(size));
  }
  return stream ? SUCCESS : FAILED;
}

nlohmann::ordered_json BuildManifest(const EpairArchive &archive, const CompileOptions &opts,
                                     const PartitionedGraph &graph, const std::string &build_id,
                                     const std::vector<SubgraphArtifacts> &artifacts, bool has_cpu) {
  nlohmann::ordered_json manifest = nlohmann::ordered_json::object();
  if (archive.HasRecord(epair_spec::kAnnotatedManifestJson)) {
    try {
      manifest = nlohmann::ordered_json::parse(archive.ReadRecord(epair_spec::kAnnotatedManifestJson).AsString());
    } catch (const std::exception &error) {
      TDLOGW("HeteroCodegen: input manifest parse skipped: %s", error.what());
      manifest = nlohmann::ordered_json::object();
    }
    if (!manifest.is_object()) {
      TDLOGW("HeteroCodegen: input manifest is not a JSON object, ignored");
      manifest = nlohmann::ordered_json::object();
    }
  }
  manifest[epair_spec::kManifestKindField] = epair_spec::kDeployableKindValue;

  nlohmann::ordered_json compile = nlohmann::ordered_json::object();
  compile["backend"] = opts.backend;
  compile["model_format"] = opts.model_format;
  compile["soc_version"] = opts.soc_version;
  compile["precision_mode"] = opts.precision_mode;
  compile["cann_build_version"] = internal::CannVersion();
#ifdef TORCH_DELEGATE_TD_BUILD_VERSION
  compile["td_build_version"] = TORCH_DELEGATE_TD_BUILD_VERSION;
#else
  compile["td_build_version"] = "unknown";
#endif
  compile["build_id"] = build_id;
  compile["runner_entry"] = epair_spec::kRunnerEntryName;
  compile["runtime_api"] = "td.aot";
  compile["runtime_api_version"] = TD_AOT_ABI_VERSION;
  compile["layout_version"] = kDeployableLayoutVersion;
  compile["has_cpu_segment"] = has_cpu;
  compile["external_weight"] = !opts.external_weight_dir.empty();
  compile["inherits_weights"] = opts.backend == "ge_jit";
  compile["input_count"] = graph.graph_input_names.size();
  compile["output_count"] = graph.graph_output_names.size();
  nlohmann::ordered_json subgraphs = nlohmann::ordered_json::array();
  for (const SubgraphArtifacts &artifact : artifacts) {
    if (artifact.entries.empty()) {
      continue;
    }
    nlohmann::ordered_json item = nlohmann::ordered_json::object();
    const std::string name = "subgraph_" + std::to_string(artifact.unit_index);
    item["name"] = name;
    item["artifact"] = artifact.entries.front().logical_name;
    item["format"] = opts.model_format;
    item["unit_index"] = artifact.unit_index;
    item["files"] = EntryKindJson(artifact.entries);
    subgraphs.push_back(item);
  }
  compile["subgraphs"] = subgraphs;
  manifest["compile"] = compile;
  return manifest;
}

}  // namespace

HeteroCodegen::HeteroCodegen(const CompileOptions &opts, const std::string &work_dir, const EpairArchive &in_archive,
                             const std::string &input_path)
    : opts_(opts), work_dir_(work_dir), in_archive_(in_archive), input_path_(input_path) {}

Status HeteroCodegen::BuildNpuArtifacts(const PartitionedGraph &graph, const ParsedModel &model,
                                        std::vector<SubgraphArtifacts> &artifacts) {
  // 会话 RAII：Acquire / Finalize 在整个 unit 循环外成对一次，成功与失败路径均覆盖。
  GeOfflineSession session;
  TD_CHK_STATUS(GeOfflineSession::Acquire(opts_, session));

  Om1ArtifactBuilder builder;
  for (const ExecutionUnit &unit : graph.units) {
    if (unit.kind != ExecutionUnit::Kind::kNpuSubgraph) {
      continue;
    }
    Status status = SUCCESS;
    SubgraphGraphBuilder sub_builder(in_archive_, model, status);
    if (status != SUCCESS) {
      return status;
    }
    std::shared_ptr<ge::Graph> sub_graph;
    TD_CHK_STATUS(sub_builder.Build(unit, sub_graph));
    SubgraphArtifacts artifact;
    artifact.unit_index = unit.index;
    const std::string subgraph_name = "subgraph_" + std::to_string(unit.index);
    TD_CHK_STATUS(builder.Build(*sub_graph, subgraph_name, opts_, artifact.entries));
    if (!opts_.external_weight_dir.empty()) {
      TD_CHK_STATUS(CollectExternalWeights(
          opts_.external_weight_dir, std::string(epair_spec::kNpuDirPrefix) + subgraph_name + "/", artifact.entries));
    }
    artifacts.push_back(std::move(artifact));
  }
  return SUCCESS;
}

Status HeteroCodegen::BuildArtifacts(const PartitionedGraph &graph, const ParsedModel &model,
                                     std::vector<SubgraphArtifacts> &artifacts) {
  const bool has_npu = std::any_of(graph.units.begin(), graph.units.end(), [](const ExecutionUnit &unit) {
    return unit.kind == ExecutionUnit::Kind::kNpuSubgraph;
  });
  if (!has_npu) {
    // 纯 CPU 图不编译 OM，不初始化 GE 离线会话。
    return SUCCESS;
  }
  if (!opts_.external_weight_dir.empty()) {
    TD_CHK_STATUS(EnsureEmptyDirectory(opts_.external_weight_dir));
  }
  const Status status = BuildNpuArtifacts(graph, model, artifacts);
  if (status != SUCCESS && !opts_.external_weight_dir.empty()) {
    // 子图构建失败时清掉已落盘的外置权重残留，避免混入下一次构建。
    // 只有目录已通过"构建前为空"校验（本流程专用）才会走到这里；非空的用户目录原样保留。
    (void)ClearDirectory(opts_.external_weight_dir);
  }
  return status;
}

Status HeteroCodegen::Run(const PartitionedGraph &graph, const ParsedModel &model, const std::string &output_path,
                          const std::string &build_id) {
  std::vector<SubgraphArtifacts> artifacts;
  TD_CHK_STATUS(BuildArtifacts(graph, model, artifacts));

  const bool has_cpu = HasCpuSegment(graph);

  RunnerCodegen codegen(opts_);
  std::string runner_cpp;
  TD_CHK_STATUS(codegen.Emit(graph, model, build_id, runner_cpp));
  const std::string cpp_path = work_dir_ + "/runner.cpp";
  TD_CHK_STATUS(WriteFile(cpp_path, runner_cpp.data(), runner_cpp.size()));

  const std::string so_path = work_dir_ + "/" + epair_spec::kRunnerEntryName;
  TD_CHK_STATUS(RunnerCompiler::Compile(cpp_path, so_path, opts_, has_cpu));

  std::vector<uint8_t> runner_so;
  TD_CHK_STATUS(ReadFile(so_path, runner_so));
  if (runner_so.empty()) {
    TDLOGE("HeteroCodegen: runner.so is empty");
    return FAILED;
  }

  std::unique_ptr<EpairArchiveWriter> writer;
  TD_CHK_STATUS(EpairArchiveWriter::Create(output_path.c_str(), writer));
  // ge_jit 的 runner Init 需要从 archive 重建图，保留权重条目；ge_aot 权重已固化进 OM / 外置条目。
  TD_CHK_STATUS(writer->CopyFrom(input_path_.c_str(), opts_.backend == "ge_jit"));
  for (const SubgraphArtifacts &artifact : artifacts) {
    for (const ArtifactEntry &entry : artifact.entries) {
      TD_CHK_STATUS(writer->WriteRecord(entry.logical_name.c_str(), entry.data.data(), entry.data.size()));
    }
  }
  TD_CHK_STATUS(writer->WriteRecord(epair_spec::kRunnerEntryName, runner_so.data(), runner_so.size()));
  const nlohmann::ordered_json manifest = BuildManifest(in_archive_, opts_, graph, build_id, artifacts, has_cpu);
  const std::string manifest_text = manifest.dump();
  TD_CHK_STATUS(writer->WriteRecord(epair_spec::kAnnotatedManifestJson, manifest_text.data(), manifest_text.size()));
  TD_CHK_STATUS(writer->Finish());
  TDLOGI("HeteroCodegen: deployable.epair written to %s", output_path.c_str());
  return SUCCESS;
}

}  // namespace td
