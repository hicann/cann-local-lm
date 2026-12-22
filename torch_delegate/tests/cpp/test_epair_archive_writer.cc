/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <filesystem>
#include <memory>
#include <string>

#include <unistd.h>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "backend/epair_archive.h"
#include "common/epair_archive_constants.h"
#include "common/epair_archive_reader.h"
#include "common/epair_archive_writer.h"

#ifndef FIXTURES_DIR
#define FIXTURES_DIR "build/tests/cpp/fixtures"
#endif

namespace {

std::string Fixture(const char *name) {
  return std::string(FIXTURES_DIR) + "/" + name;
}

std::string TempPath(const std::string &name) {
  return (std::filesystem::temp_directory_path() / name).string();
}

}  // namespace

TEST(EpairArchiveWriterTest, CopyFromPreservesRecords) {
  const std::string output = TempPath("td_copy_" + std::to_string(::getpid()) + ".epair");
  std::unique_ptr<td::EpairArchiveWriter> writer;
  ASSERT_EQ(td::EpairArchiveWriter::Create(output.c_str(), writer), td::SUCCESS);
  ASSERT_EQ(writer->CopyFrom(Fixture("annotated_mm_add.epair").c_str()), td::SUCCESS);
  ASSERT_EQ(writer->Finish(), td::SUCCESS);

  auto archive = td::EpairArchive::TryCreate(output.c_str());
  ASSERT_NE(archive, nullptr);
  EXPECT_TRUE(archive->HasRecord(td::epair_spec::kAnnotatedModelJson));
  EXPECT_TRUE(archive->HasRecord(td::epair_spec::kModelJson));
  EXPECT_EQ(archive->Kind(), td::EpairKind::kAnnotated);
  std::filesystem::remove(output);
}

// manifest 是唯一判据：存在 runner.so 却无 epair_kind 字段的归档不静默归入 annotated。
TEST(EpairArchiveWriterTest, RunnerEntryWithoutManifestKindIsInvalid) {
  const std::string output = TempPath("td_kind_" + std::to_string(::getpid()) + ".epair");
  std::unique_ptr<td::EpairArchiveWriter> writer;
  ASSERT_EQ(td::EpairArchiveWriter::Create(output.c_str(), writer), td::SUCCESS);
  ASSERT_EQ(writer->CopyFrom(Fixture("annotated_mm_add.epair").c_str()), td::SUCCESS);
  const char payload[] = "fake-runner";
  ASSERT_EQ(writer->WriteRecord(td::epair_spec::kRunnerEntryName, payload, sizeof(payload)), td::SUCCESS);
  ASSERT_EQ(writer->Finish(), td::SUCCESS);

  auto archive = td::EpairArchive::TryCreate(output.c_str());
  ASSERT_NE(archive, nullptr);
  EXPECT_EQ(archive->Kind(), td::EpairKind::kInvalidKind);
  std::filesystem::remove(output);
}

TEST(EpairArchiveWriterTest, UnknownManifestKindIsInvalid) {
  const std::string output = TempPath("td_kind_unknown_" + std::to_string(::getpid()) + ".epair");
  std::unique_ptr<td::EpairArchiveWriter> writer;
  ASSERT_EQ(td::EpairArchiveWriter::Create(output.c_str(), writer), td::SUCCESS);
  ASSERT_EQ(writer->CopyFrom(Fixture("annotated_mm_add.epair").c_str()), td::SUCCESS);
  const std::string text = R"({"epair_kind":"something-else"})";
  ASSERT_EQ(writer->WriteRecord(td::epair_spec::kAnnotatedManifestJson, text.data(), text.size()), td::SUCCESS);
  ASSERT_EQ(writer->Finish(), td::SUCCESS);

  auto archive = td::EpairArchive::TryCreate(output.c_str());
  ASSERT_NE(archive, nullptr);
  EXPECT_EQ(archive->Kind(), td::EpairKind::kInvalidKind);
  std::filesystem::remove(output);
}

// ge_aot deployable 不重复存储权重：keep_weights=false 时跳过 data/weights/** 与 data/constants/**。
TEST(EpairArchiveWriterTest, CopyFromDropsWeightsWhenRequested) {
  const std::string output = TempPath("td_drop_weights_" + std::to_string(::getpid()) + ".epair");
  std::unique_ptr<td::EpairArchiveWriter> writer;
  ASSERT_EQ(td::EpairArchiveWriter::Create(output.c_str(), writer), td::SUCCESS);
  ASSERT_EQ(writer->CopyFrom(Fixture("annotated_mm_add.epair").c_str(), false), td::SUCCESS);
  ASSERT_EQ(writer->Finish(), td::SUCCESS);

  td::EpairArchiveReader reader(output);
  size_t weight_records = 0;
  bool has_model_json = false;
  for (const std::string &name : reader.ListRecords()) {
    if (name.compare(0, 13, "data/weights/") == 0 || name.compare(0, 15, "data/constants/") == 0) {
      ++weight_records;
    }
    has_model_json = has_model_json || name == td::epair_spec::kModelJson;
  }
  EXPECT_EQ(weight_records, 0u);
  EXPECT_TRUE(has_model_json);
  std::filesystem::remove(output);
}

TEST(EpairArchiveWriterTest, ManifestKindMarksDeployable) {
  const std::string output = TempPath("td_kind_manifest_" + std::to_string(::getpid()) + ".epair");
  std::unique_ptr<td::EpairArchiveWriter> writer;
  ASSERT_EQ(td::EpairArchiveWriter::Create(output.c_str(), writer), td::SUCCESS);
  ASSERT_EQ(writer->CopyFrom(Fixture("annotated_mm_add.epair").c_str()), td::SUCCESS);
  nlohmann::json manifest = {{"version", 1}, {"epair_kind", "deployable"}};
  const std::string text = manifest.dump();
  ASSERT_EQ(writer->WriteRecord(td::epair_spec::kAnnotatedManifestJson, text.data(), text.size()), td::SUCCESS);
  ASSERT_EQ(writer->Finish(), td::SUCCESS);

  auto archive = td::EpairArchive::TryCreate(output.c_str());
  ASSERT_NE(archive, nullptr);
  EXPECT_EQ(archive->Kind(), td::EpairKind::kDeployable);
  std::filesystem::remove(output);
}
