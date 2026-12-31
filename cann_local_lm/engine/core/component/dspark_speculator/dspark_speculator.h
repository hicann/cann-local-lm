// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// ═══════════════════════════════════════════════════════════════════════════
// Native Single-Graph DSpark Speculative Decoding Component.
//
// Aligns 100% with upstream cann-local-lm single-graph architecture:
//   - Target verify model (S=8 or configurable verify_len) shares KvCachePool
//     and InputAssembler::AssembleVerify; caller commits accepted prefix via
//     KvCachePool::Advance(slot, accepted) so rejected KV slots are cleanly
//     overwritten on the next step (zero KV delta copy-back).
//   - Auto-detects target output tensors `tap_0..tap_{K-1}` (matching
//     dspark_config.json `tap_layers` order) and feeds them to optional
//     context (.omc + optional prefill.omc) -> draft (.omc) + Markov W1/W2.
//   - Optional N-gram draft lookup and `spec_max_prompt` bypass to native S=1.
//   - 100% opt-in: disabled by default with zero behavior change upstream.
// ═══════════════════════════════════════════════════════════════════════════
#pragma once

#include "api/cpp/types.h"
#include "core/component/model_executor/model_executor.h"
#include "core/component/speculator/speculator_interface.h"
#include "core/component/dspark_speculator/markov_mode.h"
#include "infra/status.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <map>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>

namespace cann_local_lm::engine {

class TextEmbedding;

constexpr int DSPARK_DEFAULT_VERIFY_LEN = 8;
constexpr int DSPARK_MAX_VERIFY_LEN = 32;
constexpr int DSPARK_DEFAULT_MARKOV_RANK = 256;

/// Runtime configuration for native single-graph DSpark speculative decoding.
struct DSparkConfig {
    bool enabled = false;

    /// Target parallel-verify model (single-graph S=verify_len, shares target KvCachePool).
    ArtifactSource verify_omc;
    std::string verify_weight;

    /// Optional DSpark auxiliary models & weights.
    std::string draft_omc;
    std::string draft_weight;
    std::string context_omc;
    std::string context_weight;
    std::string context_prefill_omc; ///< Optional larger-batch context prefill graph (shares context_weight)
    std::string markov_w1_path;
    std::string markov_w2_path;

    /// Optional path to `dspark_config.json` (merges missing fields; relative paths resolved from file dir).
    std::string config_json_path;

    int verify_len = DSPARK_DEFAULT_VERIFY_LEN; ///< S (e.g. 8 or 16)
    int draft_len = 0;                          ///< 0 => min(verify_len, 8); allows S=16 verify with S=8 draft
    int spec_max_prompt = 0;                    ///< >0: bypass speculative decode when prompt_len > spec_max_prompt
    int ngram_n = 0;                            ///< >0: try N-gram suffix draft lookup before draft model
    int draft_tail_window = 0;                  ///< >0: compact Sink+Tail draft KV budget (auto if prompt > cap)
    int draft_tail_min_prompt = 0;              ///< >0: min prompt_len before explicit draft_tail_window triggers
    bool auto_draft_tail = false;               ///< compact draft KV automatically when prompt exceeds capacity
    bool early_verify_exit = false;             ///< stop sampling verify rows after the first mismatch
    bool has_auto_draft_tail = false;
    bool has_early_verify_exit = false;
    bool spec_tree = false;               ///< true: enable lossless 2D tree speculative verification
    bool auto_wide_tree = true;           ///< true: auto-enable spec_tree when verify_len > draft_seq_len_
    bool kv_delta_seq_scratch = false;    ///< true: 3-input verify.omc uses sequential scratch slots pos[0]+r
    float tree_margin_threshold = 2.0f;   ///< margin threshold for S=8 narrow-tree side branching
    bool adaptive_spec = false;           ///< true: throttle neural draft after warmup if avg commit < threshold
    double adaptive_min_commit = 1.90;    ///< break-even commit threshold for adaptive_spec
    bool has_spec_max_prompt = false;     ///< true when JSON explicitly configured `spec_max_prompt`
    bool has_ngram_n = false;             ///< true when JSON explicitly configured `ngram_n`
    bool has_spec_tree = false;           ///< true when JSON/env explicitly configured `spec_tree`
    bool has_adaptive_spec = false;       ///< true when JSON explicitly configured `adaptive_spec`
    bool has_adaptive_min_commit = false; ///< true when JSON explicitly configured `adaptive_min_commit`
    int32_t mask_token_id = -1;
    int markov_rank = DSPARK_DEFAULT_MARKOV_RANK;
    MarkovMode markov_mode = MarkovMode::Int8;
    bool markov_file_mmap = true;
    bool markov_lock_pages = false;
    bool markov_lock_weights = false;
    int markov_threads = 2;
    std::vector<int> tap_layers; ///< Ordered target tap layer indices (defines K = tap_layers.size())

    /// Load and merge fields from a `dspark_config.json` file.
    static Status LoadFromJsonFile(const std::string& path, DSparkConfig* out);
    /// Parse and merge fields from a JSON string (`base_dir` used to resolve relative asset paths).
    static Status ParseJson(const std::string& json_text, const std::string& base_dir, DSparkConfig* out);
};

/// Result of greedy-exact chain or tree speculative verification.
struct DSparkVerifyOutcome {
    std::vector<TokenId> accepted_tokens; ///< Always 1 .. verify_len tokens (100% greedy-exact)
    int accepted_drafts = 0;              ///< Number of draft tokens accepted (0 .. verify_len - 1)
    TokenId next_anchor = 0;              ///< Last accepted token (= accepted_tokens.back())
};

/// Topologically ordered token tree (`node 0` = anchor at depth 0, `parent[0] = -1`).
struct DSparkTreePlan {
    int num_nodes = 0;
    std::array<TokenId, DSPARK_MAX_VERIFY_LEN> tokens{};
    std::array<int32_t, DSPARK_MAX_VERIFY_LEN> parent{};
    std::array<int32_t, DSPARK_MAX_VERIFY_LEN> depth{};
};

/// Pre-extracted per-step Top-K candidates used by deterministic `BuildTreePlan`.
struct DSparkTreeProbeInput {
    TokenId anchor = 0;
    int max_nodes = DSPARK_DEFAULT_VERIFY_LEN;
    int drafts_count = 7;
    float margin_threshold = 2.0f;
    std::array<std::array<TokenId, 4>, DSPARK_MAX_VERIFY_LEN> step_tokens{};
    std::array<std::array<float, 4>, DSPARK_MAX_VERIFY_LEN> step_scores{};
    std::array<int, DSPARK_MAX_VERIFY_LEN> step_counts{};
    const TokenId* ngram_tokens = nullptr;
    int ngram_count = 0;
    int ngram_order = 0;
    std::size_t gen_tokens = 0;
    std::size_t blind_lo = 0;
    std::size_t blind_hi = 0;
    const std::vector<TokenId>* history = nullptr;
    std::array<std::array<TokenId, 24>, 6> cand_pool_toks{};
    std::array<std::array<float, 24>, 6> cand_pool_logits{};
    std::array<int, 6> cand_pool_counts{};
    const uint16_t* w1_ptr = nullptr;
    const uint16_t* w2_ptr = nullptr;
    std::size_t vocab_size = 0;
};

/// Optional per-request DSpark profiling counters (active only when CANN_LM_SPEC_PROF is set).
struct DSparkProfileStats {
    std::size_t spec_steps = 0;
    std::size_t spec_drafts = 0;
    std::size_t spec_accepted = 0;
    std::size_t ngram_hits = 0;
    std::size_t draft_calls = 0;
    double draft_ms = 0.0;
    double markov_ms = 0.0;
    double prefill_context_ms = 0.0;
    double context_ms = 0.0;
    double verify_ms = 0.0;
    double sample_ms = 0.0;
    double commit_kv_ms = 0.0;
};

class DSparkSpeculator final : public ISpeculator {
public:
    struct MarkovWorkerPool;

    /// Lightweight cursor-only snapshot (zero tensor copy) for PromptCache rollback on Failed/Canceled requests.
    struct ContextSnapshot {
        int draft_kv_len = 0;
        bool draft_tail_active = false;
        int draft_sink_len = 0;
        int draft_tail_start = 0;
        int draft_tail_cap = 0;
        std::size_t draft_kv_synced_target_len = 0;
        bool draft_kv_neural_blocked = false;
    };

    /// Per-ContextId isolated DSpark Draft KV buffers and cursor/window metadata.
    struct ContextState {
        std::vector<std::shared_ptr<ITensorBuffer>> draft_kv_tensors;
        int draft_kv_len = 0;
        bool draft_tail_active = false;
        int draft_sink_len = 0;
        int draft_tail_start = 0;
        int draft_tail_cap = 0;
        std::size_t draft_kv_synced_target_len = 0;
        bool draft_kv_neural_blocked = false;
        bool draft_kv_resident_attempted = false;
        bool last_step_used_neural_draft = false;
        std::vector<uint16_t> deferred_ctx_taps;
        int deferred_ctx_offset = 0;
        int deferred_ctx_rows = 0;
    };

    DSparkSpeculator();
    ~DSparkSpeculator() override;

    DSparkSpeculator(const DSparkSpeculator&) = delete;
    DSparkSpeculator& operator=(const DSparkSpeculator&) = delete;
    DSparkSpeculator(DSparkSpeculator&&) noexcept = delete;
    DSparkSpeculator& operator=(DSparkSpeculator&&) noexcept = delete;

    SpeculatorKind Kind() const noexcept override { return SpeculatorKind::DSpark; }
    bool IsActive() const noexcept override { return Enabled(); }
    void Unload() override { Shutdown(); }
    Status DetachKvPool() override
    {
        DetachContextState();
        return Status::SUCCESS;
    }
    void OnPrefillBegin(const SpeculatorPrefillBeginArgs& args) override;
    Status OnPrefillChunk(const SpeculatorPrefillChunkArgs& args) override;

    /// Initialize optional Markov W1/W2, draft .omc, and context .omc executors.
    /// When `cfg.enabled == false`, succeeds immediately as a lightweight no-op.
    Status Initialize(const DSparkConfig& cfg, const ModelConfig& target_cfg);
    void Shutdown();

    bool Enabled() const noexcept { return cfg_.enabled; }
    const DSparkConfig& Config() const noexcept { return cfg_; }
    int VerifyLen() const noexcept { return cfg_.verify_len; }
    int DraftSeqLen() const noexcept { return draft_seq_len_; }
    int DraftCount() const noexcept
    {
        const int base = (draft_seq_len_ > 1) ? (draft_seq_len_ - 1) : (cfg_.verify_len - 1);
        return std::max(0, std::min(base, cfg_.verify_len - 1));
    }
    bool SpecTreeEnabled() const noexcept { return cfg_.spec_tree; }
    void SyncVerifyLen(int actual_verify_len) noexcept;
    bool CanUseTreeWithExecutor(const ModelExecutor& verify_exec) noexcept;
    int SpecMaxPrompt() const noexcept { return cfg_.spec_max_prompt; }
    int NgramN() const noexcept { return cfg_.ngram_n; }
    int TapCount() const noexcept { return static_cast<int>(cfg_.tap_layers.size()); }
    const std::vector<int>& TapLayers() const noexcept { return cfg_.tap_layers; }
    int DraftKvCap() const noexcept { return draft_kv_cap_; }
    int DraftKvLen() const noexcept { return draft_kv_len_; }
    int DraftTailWindow() const noexcept { return cfg_.draft_tail_window; }
    int DraftTailMinPrompt() const noexcept { return cfg_.draft_tail_min_prompt; }
    bool DraftTailActive() const noexcept { return draft_tail_active_; }
    int DraftSinkLen() const noexcept { return draft_sink_len_; }
    int DraftTailStart() const noexcept { return draft_tail_start_; }
    std::size_t DraftKvSyncedTargetLen() const noexcept { return draft_kv_synced_target_len_; }
    bool DraftKvNeuralBlocked() const noexcept { return draft_kv_neural_blocked_; }
    bool AdaptiveSpecEnabled() const noexcept { return cfg_.adaptive_spec; }
    bool EarlyVerifyExit() const noexcept { return cfg_.early_verify_exit; }
    double AdaptiveMinCommit() const noexcept { return cfg_.adaptive_min_commit; }
    static constexpr int ADAPTIVE_WARMUP_STEPS = 6;
    struct AdaptiveThrottleSample {
        int eval_steps = 0;
        int total_committed = 0;
        std::size_t prompt_len = 0;
        int epoch_committed = -1;
        int last_committed = -1;
        int prev_committed = -1;
    };
    bool ShouldThrottleAdaptive(const AdaptiveThrottleSample& sample) const noexcept;
    bool ShouldThrottleAdaptive(int eval_steps, int total_committed) const noexcept
    {
        return ShouldThrottleAdaptive(AdaptiveThrottleSample{eval_steps, total_committed, 0U, -1, -1, -1});
    }
    bool LastStepUsedNeuralDraft() const noexcept { return last_step_used_neural_draft_; }
    void SetHasNativeS1Decode(bool v) noexcept { has_native_s1_decode_ = v; }
    bool HasNativeS1Decode() const noexcept { return has_native_s1_decode_; }
    struct KvDeltaExplicitFlags {
        bool spec_max_prompt = false;
        bool ngram_n = false;
        bool adaptive_spec = false;
        bool adaptive_min_commit = false;
    };

    bool HasDraftModel() const noexcept { return static_cast<bool>(draft_exec_); }
    bool HasDraftKvInputs() const noexcept { return static_cast<bool>(draft_exec_) && !draft_kv_inputs_.empty(); }
    std::size_t DraftKvSlotCount() const noexcept { return draft_kv_inputs_.size(); }
    /// Allocate per-ContextId Draft KV tensors (all-or-nothing, zero-initialized) and metadata.
    Status CreateContextState(std::shared_ptr<ContextState>* out) const;
    /// Save current active ContextState metadata (if any), bind `state`, and zero-copy rebind Draft KV slots.
    Status BindContextState(std::shared_ptr<ContextState> state);
    /// Save current active ContextState metadata (if any), clear active pointer, and detach Draft KV slots.
    void DetachContextState();
    /// Sync live cursor/window metadata into the currently bound ContextState (if any).
    void SyncActiveContextState() noexcept;
    /// Capture/restore lightweight cursor metadata for PromptCache rollback on Failed/Canceled requests.
    static ContextSnapshot SnapshotContextState(const ContextState& state) noexcept;
    void RestoreContextState(ContextState* state, const ContextSnapshot& snapshot) noexcept;
    /// Align a ContextState's Draft KV cursor and neural eligibility with PromptCache reuse/reset before prefill.
    void AlignContextStateForPromptCache(ContextState* state, std::size_t reusable,
                                         std::size_t new_prompt_len) noexcept;
    bool HasContextModel() const noexcept { return static_cast<bool>(context_exec_); }
    bool HasMarkovWeights() const noexcept
    {
        return (w1_mmap_ptr_ != nullptr || !w1_fp16_.empty()) &&
               (!w2_q_.empty() || !w2_half_.empty() || w2_half_mapped_);
    }

    /// Decide whether a request should use speculative verification or bypass to native S=1 decode.
    /// Guarantees greedy-exact equivalence: bypasses on non-greedy sampling, repetition penalty, or
    /// `spec_max_prompt > 0 && prompt_len > spec_max_prompt`.
    bool ShouldUseSpeculative(std::size_t prompt_len, const SamplingParams& params) const noexcept;

    /// Configure per-request draft KV window (`Sink+Tail` when `prompt_len` exceeds `draft_kv_cap - margin`
    /// or `draft_tail_window`); resets draft_kv_len_ to 0.
    void BeginPromptContext(std::size_t prompt_len) noexcept;

    /// Returns true if any token in `[chunk_offset, chunk_offset + num_rows)` belongs to the active draft window.
    bool ChunkOverlapsDraftWindow(std::size_t chunk_offset, std::size_t num_rows) const noexcept;

    /// Ingest a prefill chunk's target taps `[chunk_offset, chunk_offset + num_rows)` into the draft context,
    /// feeding only Sink + Tail into compact draft KV slots when `DraftTailActive()` is true.
    Status IngestPrefillTaps(std::size_t chunk_offset, std::size_t num_rows, const uint16_t* taps_fp16,
                             std::size_t row_elems);

    /// Load rank-R FP16 Markov W1/W2 tables (`[vocab_size, rank]` FP16 each; W2 quantized to int8).
    Status LoadMarkovWeights(const std::string& w1_path, const std::string& w2_path, std::size_t vocab_size);

    /// Auto-detect target output tensor indices named `tap_<id>` supporting BOTH:
    ///   - layer-numbered taps (e.g. `tap_1, tap_6, tap_12, tap_18, tap_22`) ordered to match `tap_layers`, AND
    ///   - contiguous 0-based taps (`tap_0..tap_{K-1}`) or ascending numeric suffix when `tap_layers` is empty.
    static std::vector<std::size_t> DetectTapOutputs(const std::vector<hiai::NDTensorDesc>& out_descs,
                                                     const std::vector<int>& tap_layers = {}, int expected_taps = 0);

    struct TapExtractRange {
        std::size_t row_offset = 0;
        std::size_t num_rows = 0;
        int hidden_size = 0;
    };

    /// Gather `[num_rows, K, hidden_size]` FP16 tap activations from a target executor's outputs.
    static Status ExtractTapsFp16(const ModelExecutor& exec, const std::vector<std::size_t>& tap_indices,
                                  const TapExtractRange& range, std::vector<uint16_t>* out_taps);

    Status IngestPrefillExecutorTaps(const ModelExecutor& exec, const std::vector<std::size_t>& tap_indices,
                                     const TapExtractRange& range, std::size_t chunk_offset);

    /// Gather only committed tree node rows `commit_rows[0..M-1]` into `[M, K, hidden_size]` FP16 taps.
    static Status ExtractTapRowsFp16(const ModelExecutor& exec, const std::vector<std::size_t>& tap_indices,
                                     const std::vector<int32_t>& commit_rows, int hidden_size,
                                     std::vector<uint16_t>* out_taps);

    /// Run Context-Update graph on `[num_rows, K, hidden_size]` FP16 taps and write KV into draft buffers.
    Status UpdateDraftContext(int offset, int num_rows, const uint16_t* taps_fp16);

    /// Lookup up to `max_drafts` continuation tokens by matching the last `ngram_n` tokens in `history`.
    /// Returns true if a match with >= 1 continuation token was found.
    static bool LookupNgramDrafts(const std::vector<TokenId>& history, int ngram_n, int max_drafts,
                                  std::vector<TokenId>* out_drafts);

    /// Generate up to `max_drafts` draft tokens using optional draft logits + Markov W1/W2 chain.
    void ProposeChainFromLogits(TokenId anchor, const float* draft_logits, int max_drafts,
                                std::vector<TokenId>* out_drafts) const;

    /// Propose `DraftCount()` candidate tokens for the next verify step (N-gram -> draft+Markov -> fallback).
    Status ProposeDrafts(int context_len, TokenId anchor, const std::vector<TokenId>& history,
                         TextEmbedding* text_embedding, std::vector<TokenId>* out_drafts);

    struct TreeProposeArgs {
        int context_len = 0;
        TokenId anchor = 0;
        const std::vector<TokenId>* history = nullptr;
        TextEmbedding* text_embedding = nullptr;
        int max_nodes = 0;
        bool throttled = false;
        std::size_t gen_tokens = 0;
    };

    /// Build a topological token tree (`S=8` narrow tree or `S=16` wide tree) from per-step Top-K probes.
    static void BuildTreePlan(const DSparkTreeProbeInput& probe, DSparkTreePlan* out_plan);

    /// Run draft + Markov Top-K + N-gram grafting to propose a `max_nodes` speculative verification tree.
    Status ProposeTreeStep(const TreeProposeArgs& args, DSparkTreePlan* out_plan);

    /// Greedy-exact chain verification: compare `drafts[0..D-1]` against `target_tokens[0..D]`.
    /// Always accepts at least 1 token (`target_tokens[0]`) and up to `D + 1` tokens (all drafts + bonus).
    static DSparkVerifyOutcome EvaluateChainVerify(const std::vector<TokenId>& drafts,
                                                   const std::vector<TokenId>& target_tokens);

    /// Greedy-exact tree verification from root `0`: returns accepted path tokens and fills `out_commit_rows`.
    static DSparkVerifyOutcome EvaluateTreeVerify(const DSparkTreePlan& plan, const std::vector<TokenId>& target_tokens,
                                                  std::vector<int32_t>* out_commit_rows);

    bool ProfileEnabled() const noexcept { return prof_enabled_; }
    const DSparkProfileStats& ProfileStats() const noexcept { return prof_stats_; }
    DSparkProfileStats& MutableProfileStats() noexcept { return prof_stats_; }
    void ResetProfileStats() noexcept { prof_stats_ = DSparkProfileStats{}; }

private:
    Status InitDraftExecutor(const ModelConfig& target_cfg);
    Status InitContextExecutor(const ModelConfig& target_cfg);
    void InitPrefillContextExecutor(const ModelConfig& target_cfg);
    Status InitAuxiliaryModels();
    void ResetMarkovState();
    Status AttachFp16W2Weights(const uint16_t* w2_src, std::size_t elems, const uint16_t** w2_mmap,
                               std::size_t w2_bytes, int* w2_fd);
    void BuildPrunedMarkovBounds(std::size_t vocab_size);
    Status CopyContextOutputsToDraftKv(const ModelExecutor& exec, int dst_offset, int write_rows, int batch_seq);
    Status RunSingleContextSlice(ModelExecutor& exec, int dst_offset, int num_rows, int batch_seq,
                                 const uint16_t* taps_fp16);
    Status WriteDraftContextSlice(int dst_offset, int num_rows, const uint16_t* taps_fp16);
    bool ResolveEffectiveDraftLayout(const ModelExecutor* exec, DraftLayout* out) const noexcept;
    Status FillDraftControls(int context_len, int draft_len);
    Status FillProfileDraftControls(int context_len, int draft_len);
    void EnsureMarkovWorkerStarted() const;
    TokenId ComputeAndCacheFastMarkovBias(TokenId previous, const float* row, bool* ok) const;
    void ProposeChainFastFp16Markov(TokenId anchor, const float* draft_logits, int max_drafts,
                                    std::vector<TokenId>* out_drafts) const;
    void ProposeChainPrunedFp16Markov(TokenId anchor, const float* draft_logits, int max_drafts,
                                      std::vector<TokenId>* out_drafts) const;
    void ProposeChainQuantizedMarkov(TokenId anchor, const float* draft_logits, int max_drafts,
                                     std::vector<TokenId>* out_drafts) const;
    Status RunDraftExecutor(int context_len, TokenId anchor, int max_drafts, TextEmbedding* text_embedding);
    Status ProposeSpeculativeGraphDrafts(TokenId anchor, int max_drafts, std::vector<TokenId>* out_drafts);
    Status ProposePrunedSpeculativeDrafts(const std::vector<std::shared_ptr<ITensorBuffer>>& shards, int first,
                                          TokenId anchor, int max_drafts, std::vector<TokenId>* out_drafts);
    Status ProposeUnprunedSpeculativeDrafts(const std::vector<std::shared_ptr<ITensorBuffer>>& shards, int first,
                                            TokenId anchor, int max_drafts, std::vector<TokenId>* out_drafts);
    Status ProbeTreeFromDraftShards(TokenId anchor, int max_nodes, int drafts_count, DSparkTreeProbeInput* probe);
    Status PopulateTreeProbeFromNeuralOrMarkov(const TreeProposeArgs& args, int max_nodes, int drafts_count,
                                               DSparkTreeProbeInput* probe);
    void PrepareDraftResidentKv();
    void BuildCpuFallbackTreePlan(TokenId anchor, const std::vector<TokenId>* history, int max_nodes, int max_depth,
                                  DSparkTreePlan* out_plan) const;

public:
    void DispatchAsyncCpuJob(std::function<void()> job) const;
    void WaitAsyncCpuJob() const;
    void DispatchAsyncContextUpdate(int offset, int num_rows, std::vector<uint16_t>&& taps);
    void BufferDeferredContextTaps(int offset, int num_rows, std::vector<uint16_t>&& taps);
    Status FlushDeferredContextTaps();
    bool WillNextTreeStepBypassDraft(const std::vector<TokenId>& prompt_ids, const std::vector<TokenId>& token_ids,
                                     const std::vector<TokenId>& step_tokens) const;

private:
    void LoadContextStateMetadata(const ContextState& state) noexcept;
    void SaveContextStateMetadata(ContextState* state) noexcept;
    void ResetLiveContextMetadata() noexcept;
    Status RebindDraftKvTensors(const std::vector<std::shared_ptr<ITensorBuffer>>& tensors);
    void FlushDeferredContextTapsBefore(std::size_t reusable) noexcept;

    bool UsesFastFp16Markov() const noexcept { return cfg_.markov_mode == MarkovMode::Fp16Full; }
    bool UsesPrunedFp16Markov() const noexcept { return cfg_.markov_mode == MarkovMode::Fp16Pruned; }
    bool EnsureDraftLogitsStorage(std::size_t logits_bytes);
    const uint16_t* W1DataPtr() const noexcept { return w1_mmap_ptr_ ? w1_mmap_ptr_ : w1_fp16_.data(); }
    const uint16_t* W2HalfDataPtr() const noexcept { return w2_half_mapped_ ? w2_half_mapped_ : w2_half_.data(); }

    DSparkConfig cfg_;
    ModelConfig target_cfg_{};
    std::unique_ptr<ModelExecutor> draft_exec_;
    std::unique_ptr<ModelExecutor> context_exec_;
    std::unique_ptr<ModelExecutor> prefill_ctx_exec_;

    int draft_seq_len_ = DSPARK_DEFAULT_VERIFY_LEN;
    int draft_kv_cap_ = 0;
    int draft_kv_len_ = 0;
    bool draft_tail_active_ = false;
    int draft_sink_len_ = 0;
    int draft_tail_start_ = 0;
    int draft_tail_cap_ = 0;
    int context_seq_len_ = DSPARK_DEFAULT_VERIFY_LEN;
    int prefill_ctx_seq_len_ = 0;

    std::vector<std::size_t> draft_kv_inputs_;
    std::shared_ptr<ContextState> active_context_state_;
    std::size_t draft_kv_synced_target_len_ = 0;
    bool draft_kv_neural_blocked_ = false;

    const uint16_t* w1_mmap_ptr_ = nullptr;
    std::size_t w1_mmap_bytes_ = 0;
    int w1_mmap_fd_ = -1;
    std::vector<uint16_t> w1_fp16_;
    std::vector<int8_t> w2_q_;
    std::vector<float> w2_scale_;
    std::vector<float> w2_row_bound_;
    std::vector<float> w2_blk_bound_;
    mutable std::vector<float> markov_blk_max_;
    std::vector<uint16_t> w2_half_;
    const uint16_t* w2_half_mapped_ = nullptr;
    std::size_t w2_half_mapped_bytes_ = 0;
    int w2_half_mapped_fd_ = -1;
    mutable std::map<TokenId, std::shared_ptr<float>> markov_bias_cache_;
    std::shared_ptr<float> draft_logits_storage_;
    std::size_t draft_logits_storage_bytes_ = 0;
    std::unique_ptr<MarkovWorkerPool> prune_pool_;
    mutable std::thread markov_worker_;
    mutable std::mutex markov_mutex_;
    mutable std::condition_variable markov_condition_;
    mutable std::function<void()> markov_job_;
    mutable bool markov_stop_ = false;
    mutable bool markov_done_ = true;
    std::vector<uint16_t> pending_ctx_taps_;
    std::vector<uint16_t> deferred_ctx_taps_;
    int deferred_ctx_offset_ = 0;
    int deferred_ctx_rows_ = 0;
    mutable std::vector<TokenId> next_hist_scratch_;
    std::vector<uint16_t> prefill_tap_scratch_;
    bool last_step_used_neural_draft_ = false;
    bool has_native_s1_decode_ = false;
    bool draft_kv_resident_attempted_ = false;
    bool prof_enabled_ = false;
    bool warned_tree_fallback_ = false;
    mutable DSparkProfileStats prof_stats_{};
};

} // namespace cann_local_lm::engine
