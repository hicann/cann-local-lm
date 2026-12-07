/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <set>
#include <vector>

#include "session_timer.h"

namespace executorch_npu::speculative {

void ValidateGenerationBudget(size_t prompt_length, size_t max_new_tokens, size_t max_seq_len);

// Each real row is the immediate successor of the preceding row. Slots after
// the last real row are padding for the exported static verifier.
struct Batch {
  std::vector<int64_t> tokens;
  size_t prefix_length;
  uint64_t epoch;
  std::vector<uint8_t> Mask(size_t width, size_t capacity, size_t window = 0) const;
};

class Execution {
 public:
  virtual ~Execution() = default;
  virtual uint64_t Epoch() = 0;
  virtual std::optional<int64_t> Prefill(const std::vector<int64_t> &prompt) = 0;
  virtual std::vector<int64_t> DraftBlock(int64_t root, size_t position) = 0;
  virtual std::vector<int64_t> Verify(const Batch &batch) = 0;
  virtual void Commit(const Batch &batch, size_t accepted_rows) = 0;
};

struct DecodeOptions {
  size_t draft_tokens;
  size_t verify_width;
  size_t block_size;
  size_t max_seq_len;
  std::set<int64_t> eos;
};

struct DecodeStats {
  size_t candidate_tokens = 0;
  size_t accepted_drafts = 0;
  size_t draft_calls = 0;
  size_t verify_calls = 0;
  size_t boundary_reuse_hits = 0;
};

class DFlashDecoder {
 public:
  DFlashDecoder(Execution &execution, DecodeOptions options);
  std::vector<int64_t> Generate(const std::vector<int64_t> &prompt, size_t maximum, SessionTimer *timer = nullptr);
  const DecodeStats &Stats() const {
    return stats_;
  }

 private:
  int64_t Prefill(const std::vector<int64_t> &prompt);
  Batch Propose(int64_t root, size_t remaining);
  void AdvanceBlock(bool all_accepted, int64_t boundary);
  Execution &execution_;
  DecodeOptions options_;
  DecodeStats stats_;
  std::vector<int64_t> block_;
  size_t cursor_ = 0;
  size_t prefix_length_ = 0;
};
}  // namespace executorch_npu::speculative
