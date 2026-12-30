/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include "codegen/external_weight_collector.h"

namespace {

class ExternalWeightCollectorTest : public ::testing::Test {
 protected:
  void SetUp() override {
    dir_ = std::filesystem::temp_directory_path() / "td_ext_weight_collector";
    std::filesystem::remove_all(dir_);
    std::filesystem::create_directories(dir_);
  }
  void TearDown() override {
    std::filesystem::remove_all(dir_);
  }

  void Drop(const std::string &name, const std::string &content) {
    std::ofstream stream(dir_ / name, std::ios::binary);
    stream << content;
  }

  std::filesystem::path dir_;
};

}  // namespace

TEST_F(ExternalWeightCollectorTest, CollectsFilesSkipsMetaAndClearsDirectory) {
  Drop("a.weight", "AAAA");
  Drop("b.weight", "BB");
  Drop("meta.json", "{}");
  td::ArtifactEntries entries;
  ASSERT_EQ(td::CollectExternalWeights(dir_.string(), "npu/subgraph_0/", entries), td::SUCCESS);
  ASSERT_EQ(entries.size(), 2u);
  size_t total = 0;
  for (const td::ArtifactEntry &entry : entries) {
    EXPECT_EQ(entry.kind, td::ArtifactKind::kExternalWeight);
    EXPECT_EQ(entry.file_mode, 0644);
    EXPECT_EQ(entry.logical_name.compare(0, 15, "npu/subgraph_0/"), 0);
    EXPECT_EQ(entry.logical_name.find("meta.json"), std::string::npos) << entry.logical_name;
    total += entry.data.size();
  }
  EXPECT_EQ(total, 6u);
  EXPECT_TRUE(std::filesystem::is_empty(dir_));
}

// CANN 9.3.0 会在 ge.externalWeightDir 同时写入 0 字节宿主侧簿记文件 meta.lock；
// 仅跳过保留簿记文件名，不能误伤同后缀的真实权重文件。
TEST_F(ExternalWeightCollectorTest, SkipsMetaLockAndKeepsSameExtensionWeights) {
  Drop("weight_0", "W0");
  Drop("opaque_weight.json", "JSON");
  Drop("opaque_weight.lock", "LOCK");
  Drop("meta.json", "{}");
  Drop("meta.lock", "");

  td::ArtifactEntries entries;
  ASSERT_EQ(td::CollectExternalWeights(dir_.string(), "npu/subgraph_0/", entries), td::SUCCESS);

  std::set<std::string> names;
  for (const td::ArtifactEntry &entry : entries) {
    names.insert(entry.logical_name);
  }
  const std::set<std::string> expected = {
      "npu/subgraph_0/weight_0",
      "npu/subgraph_0/opaque_weight.json",
      "npu/subgraph_0/opaque_weight.lock",
  };
  EXPECT_EQ(names, expected);
  EXPECT_TRUE(std::filesystem::is_empty(dir_));
}

TEST_F(ExternalWeightCollectorTest, MissingDirectoryIsEmpty) {
  td::ArtifactEntries entries;
  EXPECT_EQ(td::CollectExternalWeights((dir_ / "absent").string(), "npu/subgraph_0/", entries), td::SUCCESS);
  EXPECT_TRUE(entries.empty());
}

// 指向目录外文件的软链不能被跟随：既不把外部文件内容收进产物，也不删除软链或外部文件。
TEST_F(ExternalWeightCollectorTest, RejectsSymlinkWithoutFollowingIt) {
  const std::filesystem::path outside = std::filesystem::temp_directory_path() / "td_ext_weight_outside.txt";
  Drop("a.weight", "AAAA");
  {
    std::ofstream stream(outside, std::ios::binary);
    stream << "SECRET";
  }
  std::filesystem::create_symlink(outside, dir_ / "link.weight");
  td::ArtifactEntries entries;
  EXPECT_EQ(td::CollectExternalWeights(dir_.string(), "npu/subgraph_0/", entries), td::FAILED);
  EXPECT_TRUE(entries.empty());
  EXPECT_TRUE(std::filesystem::is_symlink(dir_ / "link.weight"));
  EXPECT_TRUE(std::filesystem::exists(outside));
  EXPECT_NE(td::EnsureEmptyDirectory(dir_.string()), td::SUCCESS);
  std::filesystem::remove(outside);
}

// 无权限列目录不能被当成空目录放行，否则判空被绕过、权重静默丢失。
TEST_F(ExternalWeightCollectorTest, UnreadableDirectoryIsNotTreatedAsEmpty) {
  Drop("a.weight", "AAAA");
  std::filesystem::permissions(dir_, std::filesystem::perms::none);
  std::error_code permissions_ec;
  // 非特权身份遍历目录会失败；若遍历成功说明权限位未生效（root 等特权身份），无法构造该场景。
  std::filesystem::directory_iterator probe(dir_, permissions_ec);
  if (!permissions_ec) {
    std::filesystem::permissions(dir_, std::filesystem::perms::owner_all);
    GTEST_SKIP() << "directory permissions are not enforced for the current user";
  }
  EXPECT_NE(td::EnsureEmptyDirectory(dir_.string()), td::SUCCESS);
  td::ArtifactEntries entries;
  EXPECT_NE(td::CollectExternalWeights(dir_.string(), "npu/subgraph_0/", entries), td::SUCCESS);
  std::filesystem::permissions(dir_, std::filesystem::perms::owner_all);
}
