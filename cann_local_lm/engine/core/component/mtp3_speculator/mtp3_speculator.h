// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "api/cpp/types.h"
#include "core/component/input_assembler/input_assembler.h"
#include "core/component/kv_cache_pool/kv_cache_pool.h"
#include "core/component/linear_state_pool/linear_state_pool.h"
#include "core/component/model_executor/model_executor.h"
#include "core/component/mtp3_speculator/rope_256k.h"
#include "core/component/sampler/sampler.h"
#include "core/component/speculator/speculator_interface.h"
#include "core/component/text_embedding/text_embedding.h"
#include "infra/status.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace cann_local_lm::engine {

class PleEmbeddingTable;

struct Mtp3Config {
    bool enabled = false;
    bool enable_pld = true;
    bool enable_stride_draft = false;
    bool use_draft_s3 = false;
    int verify_rows = 4;
    int draft_steps = 3;
    int pld_min_gram = 5;
    float logit_eps = 0.0f;
    std::string verify_omc_path;
    std::string mtp_draft_omc_path;
    std::string draft_prefill_omc_path;
    std::string rotary_bin_path;
    std::string shortlist_ids_path;
    std::string weight_path;
};

struct Mtp3ConstructArgs {
    Mtp3Config cfg;
    ModelConfig model_cfg;
    std::shared_ptr<KvCachePool> kv_pool;
    std::shared_ptr<InputAssembler> assembler;
    std::shared_ptr<LinearStatePool> state_pool;
    uint32_t share_weights_model_id = 0;
    ModelExecutor* zero_copy_prefill_exec = nullptr;
};

struct Mtp3PrefillInput {
    const std::vector<TokenId>* chunk_tokens = nullptr;
    std::size_t live_count = 0;
    std::size_t abs_start = 0;
    std::shared_ptr<ITensorBuffer> target_hidden;
    std::shared_ptr<ITensorBuffer> prefill_embed;
    std::size_t prefill_embed_row_offset = 0;
    TextEmbedding* text_embedding = nullptr;
    EmbeddingPath embed_path = EmbeddingPath::Embedding;
    bool has_multimodal = false;
    // Optional Qwen4 M-RoPE 3D positions (covering [mrope_full_pos_base, base + len)) & deltas.
    const int32_t* mrope_full_pos_t = nullptr;
    const int32_t* mrope_full_pos_h = nullptr;
    const int32_t* mrope_full_pos_w = nullptr;
    std::size_t mrope_full_pos_base = 0;
    std::size_t mrope_full_pos_len = 0;
    int32_t mrope_prev_delta = 0;
    int32_t mrope_delta = 0;
    std::array<int, 3> mrope_section = {11, 11, 10};
};

struct Mtp3NextEmbedRequest {
    std::size_t tok_offset = 0;
    std::size_t pair_count = 0;
    std::size_t hidden_width = 0;
    bool* reused_prefill_embed = nullptr;
};

struct Mtp3PrefillSliceArgs {
    std::size_t consumed = 0;
    std::size_t sub_abs_start = 0;
    std::size_t pair_count = 0;
    bool* reused_prefill_embed = nullptr;
    bool skip_tail_zero = false;
};

struct Mtp3StepInput {
    SlotId kv_slot = -1;
    TokenId last_token = 0;
    std::size_t abs_start = 0;
    TextEmbedding* text_embedding = nullptr;
    EmbeddingPath embed_path = EmbeddingPath::Embedding;
    PleEmbeddingTable* ple_table = nullptr;
    const std::vector<TokenId>* prompt_ids = nullptr;
    const std::vector<TokenId>* generated_ids = nullptr;
    std::size_t max_accept = 0;
    const std::vector<TokenId>* stop_token_ids = nullptr;
    int eos_token_id = -1;
    SamplingParams sampling_params{};
    Sampler::RandomState* sampling_random = nullptr;
    std::function<std::size_t(const TokenId* emitted, std::size_t count)> clamp_accepted_fn;
    int32_t mrope_delta = 0;
};

struct Mtp3CheckpointMetadata {
    std::size_t token_pos = 0;
    std::vector<uint8_t> prev_target_residual;
    std::vector<uint8_t> draft_tail;
};

struct Mtp3StepResult {
    std::vector<TokenId> emitted_tokens;
    TokenId next_token = 0;
    int accepted = 0;
    int drafted = 0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
};

struct Mtp3DraftRolloutResult {
    double draft_ms = 0.0;
    std::size_t prefetched_ple_rows = 0;
    std::array<uint32_t, 2> prefetched_ple_tail{};
    std::size_t prefetched_emb_rows = 0;
    std::size_t draft_steps = 0;
    uint16_t* ple_dst = nullptr;
    std::shared_ptr<ITensorBuffer> verify_emb_slot;
    std::size_t emb_row_bytes = 0;
    bool verify_draft_inputs_prepared = false;
    std::size_t verify_prepared_live = 0;
};

class Mtp3Speculator final : public ISpeculator {
public:
    static Mtp3Config ResolveConfig(const std::string& prefill_omc_path, const std::string& weight_path,
                                    bool required = false, const SpeculativeArtifact* spec_override = nullptr);
    static Status ReadShortlistFile(const std::string& path, int vocab_size, std::vector<TokenId>* out);
    static TokenId DecodeDraftOutput(ITensorBuffer* logits, const std::vector<TokenId>& shortlist_ids, int vocab_size,
                                     int vocab_align_size = 0);
    static Status FillPrefillNextEmbedding(const Mtp3PrefillInput& input, const Mtp3NextEmbedRequest& req,
                                           const std::shared_ptr<ITensorBuffer>& emb_in);
    static Status WriteOptionalLastLiveRow(const std::shared_ptr<ITensorBuffer>& last_live_buf, std::size_t pair_count);
    static std::size_t ClampAcceptedAtStopToken(const std::vector<TokenId>& verify_tokens, std::size_t accepted,
                                                const std::vector<TokenId>* stop_token_ids, int eos_token_id,
                                                TokenId* next_tok);
    static std::size_t ClampAcceptedWithCallback(
        const std::vector<TokenId>& verify_tokens, std::size_t accepted, TokenId* next_tok,
        const std::function<std::size_t(const TokenId*, std::size_t)>& clamp_fn);
    static bool IsGreedySampling(const SamplingParams& params) noexcept;
    static int16_t Fp16BitsToOrderedKeyForTest(uint16_t bits) noexcept;
    static TokenId ArgmaxFp16BitsForTest(const uint16_t* ptr, std::size_t count) noexcept;
    static void RunRowArgmaxPoolForTest(const uint16_t* base, std::size_t stride, std::size_t count, std::size_t nrows,
                                        TokenId* out);

    SpeculatorKind Kind() const noexcept override { return SpeculatorKind::Mtp3; }
    bool IsActive() const noexcept override { return IsLoaded(); }
    bool OwnsTargetDecode() const noexcept override { return true; }

    Status ConstructGraphs(const Mtp3ConstructArgs& args);
    Status InitWeights();
    void Unload() override;

    Status RebindKvPool(std::shared_ptr<KvCachePool> new_pool) override;
    Status DetachKvPool() override;
    void Reset() override;

    void OnPrefillBegin(const SpeculatorPrefillBeginArgs& args) override;
    void PreparePrefillForward(ModelExecutor* exec, std::size_t chunk_len, std::size_t kv_before_chunk,
                               bool has_multimodal) override;
    Status OnPrefillChunk(const SpeculatorPrefillChunkArgs& args) override;
    void ReleasePrefillFeatureMap() noexcept override;
    void ReleaseDraftPrefillFeatureMap() noexcept;

    std::size_t DraftPrefillRows() const noexcept { return draft_prefill_rows_; }

    /// Optionally alias draft_prefill's target_residual / next_embedding directly to a matching
    /// prefill executor's ION buffers (e.g. prefill_s8192) when draft_prefill supports NPU-side
    /// shift-by-1 + last_residual output, eliminating 160 MiB ION RAM and 160 MiB per-chunk copies.
    void AttachZeroCopyPrefillExecutor(ModelExecutor* prefill_exec);

    bool IsLoaded() const noexcept { return loaded_; }

    bool CanSpeculate(std::size_t current_pos, std::size_t max_pos) const noexcept;

    Status PushPrefillChunk(const Mtp3PrefillInput& input);
    Status Step(const Mtp3StepInput& input, Mtp3StepResult* out);
    Status StepSingleFallback(const Mtp3StepInput& input, TokenId* next_token_out);

    void SyncCommittedSlotZero();
    void ResetStats() noexcept;
    bool CaptureCheckpointMetadata(std::size_t token_pos, Mtp3CheckpointMetadata* out) const;
    bool RestorePrefixFromCheckpoint(const Mtp3CheckpointMetadata& meta, const std::vector<TokenId>& restored_tokens);
    void LogSummary() const override;

private:
    static constexpr std::size_t DEFAULT_VERIFY_ROWS = 4;
    static constexpr std::size_t MAX_VERIFY_ROWS = 8;
    static constexpr std::size_t DEFAULT_PREFILL_ROWS = 2048;
    static constexpr std::size_t DEFAULT_RESIDUAL_WIDTH = 8192;
    static constexpr std::size_t DEFAULT_HIDDEN_WIDTH = 2048;
    static constexpr std::size_t DEFAULT_ROTARY_WORDS = 128;
    static constexpr std::size_t COMPRESS = 4;

    struct DraftPrefillBuffers {
        std::shared_ptr<ITensorBuffer> res_in;
        std::shared_ptr<ITensorBuffer> emb_in;
        std::shared_ptr<ITensorBuffer> rope_in;
        std::shared_ptr<ITensorBuffer> grope_in;
        std::shared_ptr<ITensorBuffer> last_live_in;
        std::size_t graph_rows = 0;
        std::size_t grope_rows = 0;
    };

    struct PleVerifyState {
        std::array<uint32_t, 2> tail_snap{};
        std::shared_ptr<ITensorBuffer> slot;
        bool async_started = false;
        bool need_finish = false;
    };

    struct RotaryFillArgs {
        std::size_t dst_rows = 0;
        std::size_t start_pos = 0;
        std::size_t count = 0;
        bool skip_tail_zero = false;
        int32_t mrope_delta = 0;
    };

    struct VerifyPrefetchState {
        std::size_t ple_rows = 0;
        std::array<uint32_t, 2> ple_tail{};
        std::size_t emb_rows = 0;
        bool draft_inputs_prepared = false;
    };

    struct VerifySampleContext {
        const SamplingParams* params = nullptr;
        const std::vector<TokenId>* seen_tokens = nullptr;
        Sampler::RandomState* rng = nullptr;
        bool IsValid() const noexcept { return params != nullptr && seen_tokens != nullptr && rng != nullptr; }
    };

    void SetupVerifyStatePool();
    Status LoadMtp3Graphs(uint32_t share_id, ModelExecutor* zero_copy_prefill_exec);
    Status LoadRotaryBanksAndShortlist();
    void InferDraftDimensions();
    Status BindSharedDraftBanks();
    Status BindDraftExecBanks();
    Status ResolveDraftPrefillBuffers(const Mtp3PrefillInput& input, DraftPrefillBuffers* out) const;
    Status FillDraftPrefillRotaryAndExtent(const Mtp3PrefillInput& input, const DraftPrefillBuffers& bufs,
                                           std::size_t draft_start, std::size_t pair_count);
    Status RunDraftPrefillSubSlice(const Mtp3PrefillInput& input, const DraftPrefillBuffers& bufs, std::size_t consumed,
                                   std::size_t* sub_live_out);
    Status RunZeroCopyDraftPrefill(const Mtp3PrefillInput& input, const DraftPrefillBuffers& bufs);
    Status PrepareZeroCopyDraftInputs(const Mtp3PrefillInput& input, const DraftPrefillBuffers& bufs,
                                      std::size_t pair_count, std::size_t draft_start);
    void RecordDraftPrefillTokens(const Mtp3PrefillInput& input);
    bool CanRunZeroCopyPrefill(const Mtp3PrefillInput& input, const DraftPrefillBuffers& bufs) const noexcept;
    Status RunStandardDraftPrefill(const Mtp3PrefillInput& input, const DraftPrefillBuffers& bufs);
    Status BeginVerifyPleFill(const Mtp3StepInput& input, const std::vector<TokenId>& verify_tokens,
                              std::size_t prefetched_rows, std::array<uint32_t, 2>* prefetched_tail,
                              PleVerifyState* state);
    Status TryFillVerifyEmbedFastPath(const Mtp3StepInput& input, const std::vector<TokenId>& verify_tokens,
                                      std::size_t prefetched_emb_rows, bool* used_fast_path);
    void ApplyVerifyTargetRotary(const Mtp3StepInput& input, std::size_t live);
    Status FillVerifyDraftInputs(const Mtp3StepInput& input, std::size_t live);
    Status FillVerifyPleFastPath(const Mtp3StepInput& input, const std::vector<TokenId>& verify_tokens,
                                 VerifyPrefetchState* prefetch);
    Status FinishVerifyPleFill(const Mtp3StepInput& input, const std::vector<TokenId>& verify_tokens,
                               std::size_t prefetched_rows, std::array<uint32_t, 2>* prefetched_tail,
                               const PleVerifyState& state);
    void CleanupVerifyPleFill(const Mtp3StepInput& input, const PleVerifyState& state);
    bool TryCopyDraftTailFromCkpt(const std::shared_ptr<ITensorBuffer>& ckpt, std::size_t accepted);
    bool IsMatchingDraftTailCandidate(const std::shared_ptr<ITensorBuffer>& cand, std::size_t accepted,
                                      const std::vector<int32_t>& tail_sq) const;
    void CommitDraftTailState(std::size_t accepted);
    bool MatchVerifyToken(const std::shared_ptr<ITensorBuffer>& v_logits, std::size_t row, TokenId pred,
                          TokenId draft_tok) const;
    std::size_t EvaluateInt32VerifyLogits(const std::shared_ptr<ITensorBuffer>& v_logits,
                                          const std::vector<TokenId>& verify_tokens, TokenId* next_tok) const;
#if defined(__aarch64__)
    std::size_t EvaluateNeonVerifyLogits(const std::shared_ptr<ITensorBuffer>& v_logits,
                                         const std::vector<TokenId>& verify_tokens, TokenId* next_tok) const;
#endif
    bool TryEnableOnDemandRotary(const std::string& path, std::size_t row_bytes);
    Status LoadRotaryTable(const std::string& path);
    Status LoadShortlistIds(const std::string& path);
    Status LoadShortlistForDesc(bool has_logits, const TensorDesc& logits_desc);
    Status LoadShortlistIfNeeded();
    TokenId DraftArgmax(const std::shared_ptr<ITensorBuffer>& logits) const;
    void FillRotaryRows(const std::shared_ptr<ITensorBuffer>& dst, std::size_t dst_rows, std::size_t start_pos,
                        std::size_t count, bool skip_tail_zero = false) const;
    void FillGroupRotaryRows(const std::shared_ptr<ITensorBuffer>& dst, std::size_t dst_groups, std::size_t start_pos,
                             std::size_t count, bool skip_tail_zero = false) const;
    void FillShiftedRotaryRows(const std::shared_ptr<ITensorBuffer>& dst, const RotaryFillArgs& args) const;
    void FillShiftedGroupRotaryRows(const std::shared_ptr<ITensorBuffer>& dst, const RotaryFillArgs& args) const;
    void WritePrefillMRoPERow(std::size_t pos, const Mtp3PrefillInput& input, uint16_t* row_dst) const;
    void FillPrefillRotaryRows(const std::shared_ptr<ITensorBuffer>& dst, const RotaryFillArgs& args,
                               const Mtp3PrefillInput& input) const;
    void FillPrefillGroupRotaryRows(const std::shared_ptr<ITensorBuffer>& dst, const RotaryFillArgs& args,
                                    const Mtp3PrefillInput& input) const;
    void DetachDraftPrefillSharedSlot(const char* slot_name, const std::shared_ptr<ITensorBuffer>& other);
    void DetectZeroCopyDraftPrefill(ModelExecutor* zero_copy_prefill_exec);
    bool HasValidS3Slots() const noexcept;
    void CacheS3HotTensorSlots();
    void CacheVerifyPositionSlots();
    void CacheVerifyDraftTailCkptSlot();
    void ResetHotTensorCacheStatus();
    bool PrepareS3DraftInputs(const Mtp3StepInput& input, TokenId last_tok, std::size_t draft_start,
                              Mtp3DraftRolloutResult* rollout);
    Status CollectS3DraftOutputs(std::size_t draft_steps, const std::shared_ptr<ITensorBuffer>& verify_emb_slot,
                                 std::size_t emb_row_bytes, std::vector<TokenId>* verify_tokens,
                                 std::size_t* emb_done) const;
    Status RunDraftRolloutS3(const Mtp3StepInput& input, std::vector<TokenId>* verify_tokens,
                             Mtp3DraftRolloutResult* rollout);
    Status RunDraftRollout(const Mtp3StepInput& input, std::vector<TokenId>* verify_tokens,
                           Mtp3DraftRolloutResult* rollout);
    Status ForwardSingleDraftStep(const Mtp3StepInput& input, std::size_t step_idx, Mtp3DraftRolloutResult* rollout);
    Status RunSingleDraftStep(const Mtp3StepInput& input, std::size_t step_idx, std::vector<TokenId>* verify_tokens,
                              Mtp3DraftRolloutResult* rollout);
    Status FillSingleDraftEmbedding(const Mtp3StepInput& input, std::size_t step_idx, TokenId tok,
                                    Mtp3DraftRolloutResult* rollout);
    void RecordDraftStepHostProfile(const std::array<int64_t, 7>& ts);
    bool InitRolloutSlots(const Mtp3StepInput& input, Mtp3DraftRolloutResult* rollout) const;
    Status WriteSingleDraftInputs(const Mtp3StepInput& input, std::size_t step_idx);
    void RecordVerifyHostProfile(int64_t commit_t0, int64_t commit_t1, int64_t commit_t2);
    Status RunDraftWithTailSave(const Mtp3StepInput& input, std::size_t draft_steps,
                                std::vector<TokenId>* verify_tokens, Mtp3DraftRolloutResult* rollout);
    Status RunVerifyForwardWithPldIndex(const Mtp3StepInput& input);
    Status EvaluateAndClampVerifyStep(const Mtp3StepInput& input, const std::vector<TokenId>& verify_tokens,
                                      std::size_t* accepted_out, TokenId* next_tok_out) const;
    Status SelectSingleFallbackToken(const Mtp3StepInput& input, const std::shared_ptr<ITensorBuffer>& v_logits,
                                     TokenId* next_token_out) const;
    Status VerifyAndCommitStep(const Mtp3StepInput& input, const std::vector<TokenId>& verify_tokens,
                               const Mtp3DraftRolloutResult& rollout, Mtp3StepResult* out);
    bool TryPromptLookupDraft(const Mtp3StepInput& input, std::size_t draft_steps, std::vector<TokenId>* verify_tokens);
    Status PrepareVerifyInputs(const Mtp3StepInput& input, const std::vector<TokenId>& verify_tokens,
                               VerifyPrefetchState prefetch);
    Status AssembleVerifyPositionsFast(SlotId slot, std::size_t live);
    bool CanOverlapVerifyDraftInputs(const Mtp3StepInput& input) const noexcept;
    void TryOverlapVerifyDraftInputs(const Mtp3StepInput& input, std::size_t expected_live,
                                     Mtp3DraftRolloutResult* rollout);
    Status FillPrefillResidualAndEmbed(const Mtp3PrefillInput& input, const Mtp3PrefillSliceArgs& slice,
                                       const std::shared_ptr<ITensorBuffer>& res_in,
                                       const std::shared_ptr<ITensorBuffer>& emb_in) const;
    std::size_t EvaluateVerifyLogits(const std::shared_ptr<ITensorBuffer>& v_logits,
                                     const std::vector<TokenId>& verify_tokens, TokenId* next_tok) const;
    std::size_t EvaluateSampledVerifyLogits(const std::shared_ptr<ITensorBuffer>& v_logits,
                                            const std::vector<TokenId>& verify_tokens, const Mtp3StepInput& input,
                                            TokenId* next_tok) const;
    Status SampleVerifyLogitsRow(const std::shared_ptr<ITensorBuffer>& v_logits, std::size_t row,
                                 const VerifySampleContext& ctx, TokenId* out_tok) const;
    bool ValidatePrefillInput(const Mtp3PrefillInput& input) const noexcept;
    void RecordStepOutcome(const std::vector<TokenId>& verify_tokens, std::size_t accepted, TokenId next_tok,
                           std::pair<double, double> timings, Mtp3StepResult* out);
    Status CommitVerifyStates(std::size_t accepted, PleEmbeddingTable* ple_table,
                              const std::vector<TokenId>& verify_tokens);
    void CommitTargetPleAndQsa(std::size_t accepted, PleEmbeddingTable* ple_table,
                               const std::vector<TokenId>& verify_tokens);
    TokenId ArgmaxRow(const std::shared_ptr<ITensorBuffer>& logits, std::size_t row,
                      std::size_t override_count = 0) const;
    float ReadLogitAt(const std::shared_ptr<ITensorBuffer>& logits, std::size_t row, TokenId tok) const noexcept;
    void MarkDraftBanksNopIfNeeded();
    void ResetDraftBanksCacheStatus();
    void CacheHotTensorSlots();
    void ClearHotTensorSlots() noexcept;

    Mtp3Config cfg_{};
    ModelConfig model_cfg_{};
    bool loaded_ = false;
    bool use_draft_s3_ = false;
    std::size_t verify_rows_ = DEFAULT_VERIFY_ROWS;
    std::size_t draft_prefill_rows_ = DEFAULT_PREFILL_ROWS;
    std::size_t residual_width_ = DEFAULT_RESIDUAL_WIDTH;
    std::size_t hidden_width_ = DEFAULT_HIDDEN_WIDTH;
    std::size_t rotary_words_ = DEFAULT_ROTARY_WORDS;
    bool draft_banks_nop_ = false;

    ModelExecutor verify_exec_{nullptr, nullptr, nullptr};
    ModelExecutor draft_exec_{nullptr, nullptr, nullptr};
    ModelExecutor draft_prefill_exec_{nullptr, nullptr, nullptr};

    std::shared_ptr<KvCachePool> kv_pool_;
    std::shared_ptr<InputAssembler> assembler_;
    std::shared_ptr<LinearStatePool> state_pool_;
    std::shared_ptr<LinearStatePool> verify_state_pool_;
    bool need_state_bridge_ = false;

    std::vector<uint16_t> rotary_table_;
    OnDemandRope on_demand_rope_{};
    bool use_on_demand_rope_ = false;
    std::size_t rotary_context_ = 0;
    std::vector<TokenId> draft_shortlist_ids_;

    std::shared_ptr<ITensorBuffer> draft_key_buf_;
    std::shared_ptr<ITensorBuffer> draft_value_buf_;
    std::shared_ptr<ITensorBuffer> draft_scale_buf_;
    std::shared_ptr<ITensorBuffer> draft_index_buf_;
    std::shared_ptr<ITensorBuffer> draft_tail_buf_;
    std::shared_ptr<ITensorBuffer> draft_last_residual_out_;
    std::shared_ptr<ITensorBuffer> shared_target_residual_buf_;
    std::shared_ptr<ITensorBuffer> shared_next_embed_buf_;
    bool has_npu_shift_ = false;

    std::shared_ptr<ITensorBuffer> d_res_in_;
    std::shared_ptr<ITensorBuffer> d_emb_in_;
    std::shared_ptr<ITensorBuffer> d_rope_in_;
    std::shared_ptr<ITensorBuffer> d_grope_in_;
    std::shared_ptr<ITensorBuffer> d_extent_in_;
    std::array<std::shared_ptr<ITensorBuffer>, 3> d_s3_rope_in_;
    std::array<std::shared_ptr<ITensorBuffer>, 3> d_s3_grope_in_;
    std::array<std::shared_ptr<ITensorBuffer>, 3> d_s3_extent_in_;
    std::shared_ptr<ITensorBuffer> d_s3_ids_out_;
    std::shared_ptr<ITensorBuffer> d_s3_embs_out_;
    std::shared_ptr<ITensorBuffer> d_s3_tail_out_;
    std::shared_ptr<ITensorBuffer> v_ple_in_;
    std::shared_ptr<ITensorBuffer> v_emb_in_;
    std::shared_ptr<ITensorBuffer> v_prev_res_in_;
    std::shared_ptr<ITensorBuffer> v_rope_in_;
    std::shared_ptr<ITensorBuffer> v_grope_in_;
    std::shared_ptr<ITensorBuffer> v_target_rope_in_;
    std::shared_ptr<ITensorBuffer> v_target_grope_in_;
    std::size_t v_target_grope_rows_ = 1;
    std::size_t v_grope_rows_ = 1;
    std::size_t v_emb_graph_rows_ = 0;
    std::shared_ptr<ITensorBuffer> v_extent_in_;
    std::shared_ptr<ITensorBuffer> v_committed_slot_in_;
    std::shared_ptr<ITensorBuffer> v_pos_in_;
    std::shared_ptr<ITensorBuffer> v_kv_pos_in_;
    std::shared_ptr<ITensorBuffer> v_output_pos_in_;
    std::shared_ptr<ITensorBuffer> v_draft_tail_ckpt_out_;
    std::size_t v_pos_rows_ = 0;
    bool v_fast_assemble_ok_ = false;

    std::vector<uint8_t> saved_draft_tail_;
    std::vector<uint8_t> prev_target_residual_;
    std::vector<uint8_t> draft_emb_scratch_;
    std::vector<TokenId> draft_tokens_;
    bool verify_ckpt_dst_zeroed_ = false;
    bool draft_tail_nop_ = false;
    bool draft_res_out_nop_ = false;

    struct PldGramTable {
        std::size_t gram = 0;
        std::size_t mask = 0;
        std::vector<uint32_t> slots; // pos + 1 (0 = empty), stores latest matching pos
    };
    void EnsurePldPromptIndex(const std::vector<TokenId>& prompt, std::size_t min_g, std::size_t max_g,
                              std::size_t need);
    bool LookupPldPromptIndex(const std::vector<TokenId>& prompt, const std::vector<TokenId>& gen,
                              const PldGramTable& tbl, std::size_t need, std::vector<TokenId>* out) const;
    void ClearPldPromptIndex();

    struct GenNgramIndex {
        static constexpr std::size_t kGram = 4u;
        std::size_t indexed_upto = 0;
        std::size_t synced_len = 0;
        std::size_t synced_need = 0;
        std::size_t count = 0;
        std::size_t mask = 0;
        std::array<TokenId, 4> head{};
        TokenId last_token = 0;
        TokenId last_indexed_token = 0;
        std::vector<uint32_t> slots;
        void Clear() noexcept;
    };
    bool IsGenNgram4IndexStale(const std::vector<TokenId>& hist, std::size_t need) const noexcept;
    void RehashGenNgram4Index(const std::vector<TokenId>& hist, std::size_t delta);
    void UpdateGenNgram4Index(const std::vector<TokenId>& hist, std::size_t target_indexed, std::size_t need);
    bool LookupGenHistoryNgram4(const std::vector<TokenId>& hist, std::size_t need, std::vector<TokenId>* out);

    const TokenId* pld_prompt_ptr_ = nullptr;
    std::size_t pld_prompt_size_ = 0;
    std::size_t pld_prompt_need_ = 0;
    TokenId pld_prompt_head_ = 0;
    TokenId pld_prompt_tail_ = 0;
    std::vector<PldGramTable> pld_tables_;
    GenNgramIndex gen_ngram4_index_;

    int committed_slot_ = 0;
    std::size_t total_drafted_ = 0;
    std::size_t total_accepted_ = 0;
    std::size_t total_steps_ = 0;
    mutable std::size_t last_logged_steps_ = 0;
    std::size_t total_pld_hits_ = 0;
    double total_draft_ms_ = 0.0;
    double total_verify_ms_ = 0.0;
    double total_prep_ms_ = 0.0;
    double total_eval_ms_ = 0.0;
    double total_commit_ms_ = 0.0;

    struct HostProfileStats {
        void Reset() noexcept { *this = HostProfileStats{}; }
        int64_t d_tail_us = 0;
        int64_t d_res_us = 0;
        int64_t d_ple_q_us = 0;
        int64_t d_emb_us = 0;
        int64_t d_rot_us = 0;
        int64_t d_fwd_pre_us = 0;
        int64_t d_fwd_run_us = 0;
        int64_t d_fwd_sout_us = 0;
        int64_t d_fwd_post_us = 0;
        int64_t d_argmax_us = 0;
        int64_t p_ple_begin_us = 0;
        int64_t p_emb_us = 0;
        int64_t p_draft_in_us = 0;
        int64_t p_ple_fin_us = 0;
        int64_t v_fwd_pre_us = 0;
        int64_t v_fwd_run_us = 0;
        int64_t v_fwd_sout_us = 0;
        int64_t v_fwd_post_us = 0;
        int64_t c_rb_us = 0;
        int64_t c_ple_qsa_us = 0;
        int64_t c_dtail_us = 0;
        int64_t c_prev_res_us = 0;
    };
    HostProfileStats hp_{};
    friend struct PromptCacheTestPeer;
};

} // namespace cann_local_lm::engine
