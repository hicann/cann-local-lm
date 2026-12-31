/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the CANN Open Software License Agreement Version 2.0.
 */

#ifndef CANN_LOCAL_LM_ENGINE_PIPELINE_MEGAKERNEL_VERIFY_RUNNER_H
#define CANN_LOCAL_LM_ENGINE_PIPELINE_MEGAKERNEL_VERIFY_RUNNER_H

#include "core/component/kv_cache_pool/kv_cache_pool.h"
#include "core/component/linear_state_pool/linear_state_pool.h"
#include "core/component/model_executor/model_executor.h"
#include "infra/status.h"
#include "pipeline/megakernel_state_transpose.h"
#include "pipeline/qwen4_mega_contract.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace cann_local_lm::engine {

/// Active Verify execution backend selected by ModelExecutor / Mtp3Speculator.
enum class VerifyBackend : uint8_t {
    kGraph = 0u,
    kPaged = 1u,
    kMegakernel = 2u,
};

/// Resolve VerifyBackend preference from CANN_LM_VERIFY_BACKEND (auto|graph|paged|megakernel).
VerifyBackend ResolveVerifyBackendEnv() noexcept;

struct MegakernelVerifyConfig {
    std::string omc_path;
    std::string weight_path;
    std::string cmd_table_path; // Optional 16 KiB binary table (cmd[64..2751]) exported alongside mega_verify_s4.omc
    uint32_t share_weights_model_id = 0u;
    uint32_t num_layers = qwen4_mega::kNumLayers;
    uint32_t verify_rows = qwen4_mega::kMaxLiveTokens;
    uint32_t moe_fmt = qwen4_mega::kMoeFmtW3w3G64;
    uint32_t qsa_top_k = 2048u;
    uint32_t rope_dim = 64u;
    uint32_t vocab_size = 248320u;
    size_t state_gm_bytes = static_cast<size_t>(qwen4_mega::kStateTotalBytes); // 160 MiB
};

/// Single-dispatch 40L + LM-Head Megakernel verify runner (mega_verify_s4.omc):
/// Strictly aligned with qwen4_mega_contract.h (17 inputs, 1 output y_out 80 KiB):
/// - In  0..9  : w0..w9          (<=2 GiB zero-copy segments of weight_0.weight)
/// - In  10..13: kv_arena, kv_scale_arena, idx_arena, rope_table (external 256K KV35)
/// - In  14    : state           (160 MiB in-place ION, ZERO state_out outputs)
/// - In  15    : cmd             (int32[4096] = 16 KiB MegaCmdHeader + Layer/LmHead/Ple descs)
/// - In  16    : x_in            (float16[4, 8192] = 64 KiB wide mHC hidden input)
/// - Out 0     : y_out           (uint8[81920] = 80 KiB argmax/logits + PMU + optional hidden)
class MegakernelVerifyRunner {
public:
    MegakernelVerifyRunner() = default;
    ~MegakernelVerifyRunner();

    MegakernelVerifyRunner(const MegakernelVerifyRunner&) = delete;
    MegakernelVerifyRunner& operator=(const MegakernelVerifyRunner&) = delete;
    MegakernelVerifyRunner(MegakernelVerifyRunner&&) = delete;
    MegakernelVerifyRunner& operator=(MegakernelVerifyRunner&&) = delete;

    Status Load(const MegakernelVerifyConfig& cfg, const ModelConfig& model_cfg, std::shared_ptr<KvCachePool> kv_pool,
                std::shared_ptr<LinearStatePool> state_pool);
    Status InitWeights(const std::string& weight_path, int verify_rows);
    void Unload() noexcept;

    bool Loaded() const noexcept;
    uint32_t SharedWeightsModelId() const noexcept;
    ModelExecutor* Executor() noexcept;
    const std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>>& SharedInputs() const noexcept;

    Status RebindKvPool(std::shared_ptr<KvCachePool> new_pool);
    void InvalidateCacheStatusTracking() noexcept;

    /// Seed 30L GDN FP32 ND -> FP16 FRACTAL_ZN + 30L Conv1d + PLE history into 160 MiB state_gm once (< 1 ms).
    Status SyncPrefillGdnStatesToStateGm();

    /// Set per-step scalar parameters (KV pos, committed draft slot, live token count 1..4) from Mtp3Speculator.
    void SetStepParams(int32_t pos, int32_t committed_slot, uint32_t live, const int32_t* in_toks = nullptr) noexcept;

    /// Direct pointer to the per-step PLE value staging area (state_gm + kStPleHistOff + 256 KiB) and DCache flush.
    void* PleValueStagePtr(size_t* max_bytes_out) const noexcept;
    void FlushPleValueStage(size_t bytes) noexcept;

    /// Execute one single-dispatch Megakernel S=4 verify step.
    Status RunStep();

    const qwen4_mega::MegaCmdHeader& LastCmdHeader() const noexcept { return last_hdr_; }
    size_t StateGmBytes() const noexcept { return state_gm_bytes_; }
    const std::array<uint64_t, qwen4_mega::kMaxWeightSegs>& WeightSegPtrs() const noexcept { return weight_seg_ptrs_; }
    uint32_t NumWeightSegs() const noexcept { return num_weight_segs_; }

private:
    Status AllocateStateAndCmdBuffers();
    Status LoadStaticCmdTable();
    Status MapWeightShards();
    void UnmapWeightShards() noexcept;
    void RefreshKvMetaIntoHeader(size_t committed_kv_len);
    void BindExternalInputs(std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>>* ext_in);
    void BindDeltaWeightInputs();
    void CaptureSharedInputs();

    MegakernelVerifyConfig cfg_{};
    qwen4_mega::MegaCmdHeader last_hdr_{};
    std::array<int32_t, qwen4_mega::kCmdInt32Count> cmd_shadow_{};

    std::shared_ptr<KvCachePool> kv_pool_;
    std::shared_ptr<LinearStatePool> state_pool_;
    std::unique_ptr<ModelExecutor> exec_;

    std::shared_ptr<ITensorBuffer> state_gm_;
    std::shared_ptr<ITensorBuffer> cmd_gm_;
    std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>> shared_inputs_;
    std::vector<std::shared_ptr<ITensorBuffer>> cpu_written_inputs_;

    struct MappedWeightFile {
        int fd = -1;
        void* base = nullptr;
        size_t bytes = 0u;
    };

    int weight_fd_ = -1;
    void* weight_mmap_base_ = nullptr;
    size_t weight_mmap_bytes_ = 0u;
    std::unordered_map<std::string, MappedWeightFile> delta_files_;
    std::array<uint64_t, qwen4_mega::kMaxWeightSegs> weight_seg_ptrs_{};
    std::array<uint64_t, qwen4_mega::kMaxWeightSegs> weight_seg_bytes_{};
    std::array<int, qwen4_mega::kMaxWeightSegs> weight_seg_fds_{};
    std::array<uint64_t, qwen4_mega::kMaxWeightSegs> weight_seg_offsets_{};
    std::array<bool, qwen4_mega::kMaxWeightSegs> weight_seg_is_delta_{};
    uint32_t num_weight_segs_ = 0u;
    std::array<std::shared_ptr<ITensorBuffer>, qwen4_mega::kMaxWeightSegs> delta_weight_bufs_{};
    std::shared_ptr<ITensorBuffer> rope_table_buf_;

    int32_t step_pos_ = 0;
    int32_t step_committed_slot_ = 0;
    uint32_t step_live_ = qwen4_mega::kMaxLiveTokens;
    std::array<int32_t, qwen4_mega::kMaxLiveTokens> step_in_toks_{{-1, -1, -1, -1}};
    bool has_step_params_ = false;

    size_t state_gm_bytes_ = static_cast<size_t>(qwen4_mega::kStateTotalBytes);
    uint32_t resolved_shared_model_id_ = 0u;
    size_t last_kv_cap_ = 0u;
    uint32_t prev_live_tokens_ = qwen4_mega::kMaxLiveTokens;
    uint64_t step_count_ = 0u;
    bool state_seeded_ = false;
    bool kv_meta_dirty_ = true;
    bool loaded_ = false;
};

} // namespace cann_local_lm::engine

#endif // CANN_LOCAL_LM_ENGINE_PIPELINE_MEGAKERNEL_VERIFY_RUNNER_H
