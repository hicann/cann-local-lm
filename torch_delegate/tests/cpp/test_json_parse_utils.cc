/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>

#include "common/json_parse_utils.h"

namespace td {
namespace {

// (2^62 + 1) * 4 在 64 位 size_t 下回绕为 4。
constexpr int64_t kWrapAroundDim = 4611686018427387905LL;

TEST(JsonParseUtilsTest, TotalByteSizeMultipliesDimsWithElementSize) {
  EXPECT_EQ(TotalByteSize({}, 4), std::optional<size_t>(4));
  EXPECT_EQ(TotalByteSize({3, 3}, 4), std::optional<size_t>(36));
  EXPECT_EQ(TotalByteSize({3, 0, 7}, 8), std::optional<size_t>(0));
}

TEST(JsonParseUtilsTest, TotalByteSizeRejectsNegativeDimsAndZeroElementSize) {
  EXPECT_EQ(TotalByteSize({-1}, 4), std::nullopt);
  EXPECT_EQ(TotalByteSize({3, -1}, 4), std::nullopt);
  EXPECT_EQ(TotalByteSize({3}, 0), std::nullopt);
}

TEST(JsonParseUtilsTest, TotalByteSizeRejectsElementCountWrapAround) {
  EXPECT_EQ(TotalByteSize({kWrapAroundDim, 4}, 4), std::nullopt);
  EXPECT_EQ(TotalByteSize({kWrapAroundDim, 4, 0}, 4), std::nullopt);
}

TEST(JsonParseUtilsTest, TotalByteSizeRejectsByteCountOverflow) {
  const int64_t large_dim = static_cast<int64_t>(SIZE_MAX / 4);
  EXPECT_EQ(TotalByteSize({large_dim}, 4).has_value(), true);
  EXPECT_EQ(TotalByteSize({large_dim}, 8), std::nullopt);
}

TEST(JsonParseUtilsTest, ParseJsonTypedAcceptsMatchingTypes) {
  int64_t int_value = 0;
  ASSERT_EQ(ParseJsonTyped(OrderedJson(7), "ctx", int_value), SUCCESS);
  EXPECT_EQ(int_value, 7);

  double float_value = 0.0;
  ASSERT_EQ(ParseJsonTyped(OrderedJson(1.5), "ctx", float_value), SUCCESS);
  EXPECT_DOUBLE_EQ(float_value, 1.5);

  bool bool_value = false;
  ASSERT_EQ(ParseJsonTyped(OrderedJson(true), "ctx", bool_value), SUCCESS);
  EXPECT_TRUE(bool_value);

  std::string string_value;
  ASSERT_EQ(ParseJsonTyped(OrderedJson("text"), "ctx", string_value), SUCCESS);
  EXPECT_EQ(string_value, "text");
}

TEST(JsonParseUtilsTest, ParseJsonTypedRejectsMismatchedTypesWithoutThrowing) {
  int64_t int_value = 0;
  EXPECT_EQ(ParseJsonTyped(OrderedJson("7"), "ctx", int_value), INVALID_PARAM);
  EXPECT_EQ(ParseJsonTyped(OrderedJson(1.5), "ctx", int_value), INVALID_PARAM);
  EXPECT_EQ(ParseJsonTyped(OrderedJson(nullptr), "ctx", int_value), INVALID_PARAM);

  double float_value = 0.0;
  EXPECT_EQ(ParseJsonTyped(OrderedJson("1.5"), "ctx", float_value), INVALID_PARAM);

  bool bool_value = false;
  EXPECT_EQ(ParseJsonTyped(OrderedJson(1), "ctx", bool_value), INVALID_PARAM);

  std::string string_value;
  EXPECT_EQ(ParseJsonTyped(OrderedJson(1), "ctx", string_value), INVALID_PARAM);
  EXPECT_EQ(ParseJsonTyped(OrderedJson::object(), "ctx", string_value), INVALID_PARAM);
}

}  // namespace
}  // namespace td
