/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "partitioner/epair_partitioner.h"

#include <string>
#include <vector>

#include "backend/parsed_model.h"
#include "common/epair_archive_constants.h"
#include "common/logging/logging.h"
#include "partitioner/node_target_classifier.h"

namespace td {
namespace {

void LogIssues(const ValidationResult &issues) {
  for (const auto &issue : issues.issues) {
    if (issue.severity == ValidationIssue::Severity::kError) {
      TDLOGE("EpairPartitioner validation: code=%s, context=%s, message=%s", issue.code.c_str(), issue.context.c_str(),
             issue.message.c_str());
    } else {
      TDLOGW("EpairPartitioner validation: code=%s, context=%s, message=%s", issue.code.c_str(), issue.context.c_str(),
             issue.message.c_str());
    }
  }
}

}  // namespace

Status EpairPartitioner::LoadModel(const EpairArchive &archive, ParsedModel &model, ValidationResult &issues) {
  const char *record_name = nullptr;
  if (archive.HasRecord(epair_spec::kAnnotatedModelJson)) {
    record_name = epair_spec::kAnnotatedModelJson;
  } else if (archive.HasRecord(epair_spec::kModelJson)) {
    record_name = epair_spec::kModelJson;
  }
  if (record_name == nullptr) {
    issues.Add(
        {ValidationIssue::Severity::kError, "MISSING_MODEL_JSON", "archive has no model json record", archive.Path()});
    TDLOGE("EpairPartitioner failed: missing model json, path=%s", archive.Path());
    return INVALID_PARAM;
  }

  const RecordData record = archive.ReadRecord(record_name);
  if (record.Empty()) {
    issues.Add({ValidationIssue::Severity::kError, "INVALID_MODEL_JSON", "model json record is empty", record_name});
    return INVALID_PARAM;
  }
  const Status status = ParsedModel::Parse(record.AsString(), model);
  if (status != SUCCESS) {
    issues.Add({ValidationIssue::Severity::kError, "INVALID_MODEL_JSON", "failed to parse model json", record_name});
    TDLOGE("EpairPartitioner failed: parse model json error, record=%s", record_name);
    return status;
  }
  return SUCCESS;
}

Status EpairPartitioner::Partition(const EpairArchive &archive, const PartitionPolicy &policy, PartitionedGraph &out) {
  ValidationResult issues;
  ParsedModel model;
  const Status load_status = LoadModel(archive, model, issues);
  if (load_status != SUCCESS || !issues.ok) {
    LogIssues(issues);
    throw PartitionError("failed to load annotated model", std::move(issues));
  }

  std::vector<NodeRole> roles;
  roles.reserve(model.Nodes().size());
  for (const ParsedNode &node : model.Nodes()) {
    NodeRole role = NodeRole::kCpu;
    if (!NodeTargetClassifier::Classify(node, role, issues)) {
      LogIssues(issues);
      throw PartitionError("node classification failed", std::move(issues));
    }
    roles.push_back(role);
  }

  GraphPartitioner::Partition(model, roles, policy, out, issues);
  out.archive_path = archive.Path();
  LogIssues(issues);
  if (!issues.ok) {
    throw PartitionError("partition validation failed", std::move(issues));
  }
  return SUCCESS;
}

}  // namespace td
