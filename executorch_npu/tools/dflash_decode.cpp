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
#include <limits>
#include <stdexcept>
#include <utility>

namespace executorch_npu::speculative {

void ValidateGenerationBudget(size_t prompt_length, size_t max_new_tokens, size_t max_seq_len) {
  if (prompt_length > max_seq_len || max_new_tokens > max_seq_len - prompt_length)
    throw std::invalid_argument("max_new_tokens exceeds the static artifact capacity");
}

std::vector<uint8_t> Batch::Mask(size_t width, size_t capacity, size_t window) const {
  if (tokens.empty() || width < tokens.size() || prefix_length >= capacity || width > capacity - prefix_length ||
      width > std::numeric_limits<size_t>::max() / capacity)
    throw std::invalid_argument("DFlash rows exceed KV capacity");
  std::vector<uint8_t> mask(width * capacity, 0);
  for (size_t i = 0; i < width; ++i) {
    auto row = mask.begin() + i * capacity;
    if (i >= tokens.size()) {
      row[prefix_length] = 1;
      continue;
    }
    const size_t end = prefix_length + i + 1;
    const size_t first = window && end > window ? end - window : 0;
    std::fill(row + first, row + end, 1);
  }
  return mask;
}

DFlashDecoder::DFlashDecoder(Execution &execution, DecodeOptions options)
    : execution_(execution), options_(std::move(options)) {
  if (options_.draft_tokens == 0 || options_.draft_tokens >= options_.block_size || !options_.verify_width ||
      options_.verify_width > options_.block_size || options_.max_seq_len < 2)
    throw std::invalid_argument("invalid DFlash decoding dimensions");
}

int64_t DFlashDecoder::Prefill(const std::vector<int64_t> &prompt) {
  if (const auto token = execution_.Prefill(prompt)) {
    prefix_length_ = prompt.size();
    return *token;
  }
  // A short prompt is below the dynamic prefill graph's lower bound.
  int64_t pending = 0;
  for (const auto token : prompt) {
    Batch batch{{token}, prefix_length_, execution_.Epoch()};
    const auto prediction = execution_.Verify(batch);
    if (prediction.size() != 1) throw std::runtime_error("invalid single verifier output");
    execution_.Commit(batch, 1);
    ++prefix_length_;
    pending = prediction.front();
  }
  return pending;
}

Batch DFlashDecoder::Propose(int64_t root, size_t remaining) {
  Batch batch{{root}, prefix_length_, execution_.Epoch()};
  if (options_.verify_width == 1 || remaining == 1) return batch;
  if (cursor_ == block_.size()) {
    block_ = execution_.DraftBlock(root, prefix_length_);
    if (block_.size() != options_.block_size - 1) throw std::runtime_error("unexpected native DFlash block length");
    block_.resize(std::min(options_.draft_tokens, remaining));
    cursor_ = 0;
    ++stats_.draft_calls;
  }
  const auto count = std::min({options_.verify_width - 1, block_.size() - cursor_, remaining});
  for (size_t i = 0; i < count; ++i) {
    batch.tokens.push_back(block_[cursor_ + i]);
    if (options_.eos.count(batch.tokens.back())) break;
  }
  return batch;
}

void DFlashDecoder::AdvanceBlock(bool all_accepted, int64_t boundary) {
  // A boundary match uses that candidate as the next root and retains the rest of the block.
  if (all_accepted && cursor_ < block_.size() && block_[cursor_] == boundary) {
    ++stats_.boundary_reuse_hits;
    ++cursor_;
    return;
  }
  cursor_ = block_.size();
}

std::vector<int64_t> DFlashDecoder::Generate(const std::vector<int64_t> &prompt, size_t maximum, SessionTimer *timer) {
  if (prefix_length_ != 0 || prompt.empty() || prompt.size() >= options_.max_seq_len)
    throw std::invalid_argument("invalid prompt or DFlash session reuse");
  ValidateGenerationBudget(prompt.size(), maximum, options_.max_seq_len);
  if (!maximum) return {};
  if (timer) timer->Start();
  std::vector<int64_t> output{Prefill(prompt)};
  if (timer) timer->FirstToken();
  while (output.size() < maximum && !options_.eos.count(output.back())) {
    const auto batch = Propose(output.back(), maximum - output.size());
    const auto predictions = execution_.Verify(batch);
    if (predictions.size() < batch.tokens.size()) throw std::runtime_error("missing verifier predictions");
    ++stats_.verify_calls;
    size_t accepted = 0;
    while (accepted + 1 < batch.tokens.size() && predictions[accepted] == batch.tokens[accepted + 1]) {
      output.push_back(batch.tokens[++accepted]);
    }
    execution_.Commit(batch, accepted + 1);
    prefix_length_ += accepted + 1;
    stats_.accepted_drafts += accepted;
    stats_.candidate_tokens += batch.tokens.size() - 1;
    cursor_ += accepted;
    if (output.size() == maximum || options_.eos.count(output.back())) break;
    const auto boundary = predictions[accepted];
    output.push_back(boundary);
    if (options_.verify_width > 1) AdvanceBlock(accepted + 1 == batch.tokens.size(), boundary);
  }
  if (timer) timer->Finish();
  return output;
}
}  // namespace executorch_npu::speculative
