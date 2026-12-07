/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "dflash_decode.h"

#include <algorithm>
#include <cassert>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace {
using namespace executorch_npu::speculative;

class CountingModel final : public Execution {
 public:
  size_t committed = 0;
  size_t draft_calls = 0;
  int corrupt;
  explicit CountingModel(int corrupt_candidate) : corrupt(corrupt_candidate) {}

  uint64_t Epoch() override {
    return committed;
  }
  std::optional<int64_t> Prefill(const std::vector<int64_t> &prompt) override {
    if (prompt.size() < 2) return std::nullopt;
    committed = prompt.size();
    return prompt.back() + 1;
  }
  std::vector<int64_t> DraftBlock(int64_t root, size_t prefix) override {
    assert(prefix == committed);
    ++draft_calls;
    std::vector<int64_t> predictions;
    for (int i = 0; i < 7; ++i) predictions.push_back(root + i + 1 + (i == corrupt ? 100 : 0));
    return predictions;
  }
  std::vector<int64_t> Verify(const Batch &batch) override {
    assert(batch.epoch == Epoch() && batch.prefix_length == committed);
    auto predictions = batch.tokens;
    for (auto &token : predictions) ++token;
    return predictions;
  }
  void Commit(const Batch &batch, size_t accepted) override {
    assert(batch.epoch == Epoch() && batch.prefix_length == committed);
    for (size_t i = 0; i < accepted; ++i) assert(batch.tokens[i] == static_cast<int64_t>(committed + i));
    committed += accepted;
  }
};

void TestGreedyGeneration() {
  for (const size_t width : {1U, 2U, 7U, 8U}) {
    for (const size_t k : {1U, 5U, 7U}) {
      for (const int corrupt : {-1, 0, 3, 6}) {
        for (const auto &prompt : {std::vector<int64_t>{0}, std::vector<int64_t>{0, 1, 2}}) {
          for (const size_t maximum : {0U, 1U, 5U, 13U}) {
            CountingModel model(corrupt);
            DFlashDecoder decoder(model, {k, width, 8, 16, {12}});
            const auto output = decoder.Generate(prompt, maximum);
            assert(output.size() == std::min(maximum, 13 - prompt.size()));
            for (size_t i = 0; i < output.size(); ++i) assert(output[i] == static_cast<int64_t>(prompt.size() + i));
          }
        }
      }
    }
  }
}

void TestSingleVerifierRowSkipsDrafting() {
  CountingModel model(-1);
  DFlashDecoder decoder(model, {4, 1, 8, 16, {}});
  assert((decoder.Generate({0, 1}, 5) == std::vector<int64_t>{2, 3, 4, 5, 6}));
  const auto &stats = decoder.Stats();
  assert(model.draft_calls == 0);
  assert(stats.draft_calls == 0);
  assert(stats.verify_calls == 4);
  assert(stats.candidate_tokens == 0);
  assert(stats.accepted_drafts == 0);
  assert(stats.boundary_reuse_hits == 0);
}

void TestBoundaryReuseStats() {
  // The third candidate becomes the next root. The fourth fails group verification.
  CountingModel model(3);
  DFlashDecoder decoder(model, {4, 3, 8, 16, {}});
  assert((decoder.Generate({0, 1}, 6) == std::vector<int64_t>{2, 3, 4, 5, 6, 7}));
  const auto &stats = decoder.Stats();
  assert(model.draft_calls == 1);
  assert(stats.candidate_tokens == 3);
  assert(stats.accepted_drafts == 2);
  assert(stats.boundary_reuse_hits == 1);
}

void TestBoundaryMissStats() {
  // A mismatch at the group boundary discards the block and triggers another draft.
  CountingModel model(2);
  DFlashDecoder decoder(model, {4, 3, 8, 16, {}});
  assert((decoder.Generate({0, 1}, 6) == std::vector<int64_t>{2, 3, 4, 5, 6, 7}));
  const auto &stats = decoder.Stats();
  assert(model.draft_calls == 2);
  assert(stats.candidate_tokens == 4);
  assert(stats.accepted_drafts == 4);
  assert(stats.boundary_reuse_hits == 0);
}

void TestCapacity() {
  CountingModel model(-1);
  DFlashDecoder decoder(model, {5, 2, 8, 9, {}});
  for (const size_t maximum : {size_t{9}, std::numeric_limits<size_t>::max()}) {
    bool rejected = false;
    try {
      decoder.Generate({0}, maximum);
    } catch (const std::invalid_argument &error) {
      assert(std::string_view(error.what()) == "max_new_tokens exceeds the static artifact capacity");
      rejected = true;
    }
    assert(rejected);
    assert(model.committed == 0);
  }
  assert((decoder.Generate({0}, 8) == std::vector<int64_t>{1, 2, 3, 4, 5, 6, 7, 8}));
}

void TestMask() {
  const Batch batch{{2, 3}, 2, 0};
  assert((batch.Mask(3, 5, 2) == std::vector<uint8_t>{0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0}));
}
}  // namespace

int main() {
  TestGreedyGeneration();
  TestSingleVerifierRowSkipsDrafting();
  TestBoundaryReuseStats();
  TestBoundaryMissStats();
  TestCapacity();
  TestMask();
}
