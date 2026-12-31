// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "core/context.h"
#include "api/cpp/engine_executor.h" // EngineOptions / ContextOptions
#include "core/component/tokenizer/tokenizer.h"
#include "core/component/text_embedding/text_embedding.h"
#include "core/component/sampler/sampler.h"
#include "core/component/model_executor/model_executor.h"
#include "core/component/dspark_speculator/dspark_speculator.h"
#include "core/component/mtp3_speculator/mtp3_speculator.h"
#include "core/component/kv_cache_pool/kv_cache_pool.h"
#include "core/component/linear_state_pool/linear_state_pool.h" // Qwen3.5 状态池
#include "core/component/linear_state_pool/state_checkpoint_store.h"
#include "pipeline/preprocessor.h"
#include "pipeline/scheduler.h"
#include "pipeline/history_prompt_manager.h"
#include "pipeline/linear_checkpoints.h"
#include "api/cpp/request_handle.h"
#include "infra/status.h"
#include "api/cpp/types.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <thread>
#include <unordered_map>

namespace cann_local_lm::engine {

// ── Pipeline 类型枚举（工厂选择派生 pipeline）──────────────────────────────
// 当前唯一：Autoregressive（Prefill/Decode 两阶段 + Continuous Batching）；
// 未来其他 pipeline（非自回归等）经 PipelineExecutorBase 派生 + 工厂生成。
enum class PipelineType { Autoregressive, Qwen4Full41 /*, ...future */ };

/// L2 编排骨架的抽象基类（C6 PIMPL impl 的多态根，约束 #3）。
/// 转发上半公开 API impl；EngineExecutor::Impl 经 PipelineExecutorFactory 持有
/// unique_ptr<PipelineExecutorBase>。各派生 pipeline 实现这组虚函数。
class PipelineExecutorBase {
public:
    virtual ~PipelineExecutorBase() = default;

    virtual CacheCapability GetCacheCapability() const noexcept { return CacheCapability::None; }
    virtual int HiddenSize() const noexcept { return 0; }
    virtual std::string ModelType() const { return {}; }
    virtual Status CreateContext(Context* out) = 0;
    virtual Status CreateContextWithCachePolicy(Context* out, CachePolicyMode mode)
    {
        if (mode == CachePolicyMode::Default) {
            return CreateContext(out);
        }
        return Status::INVALID_ARGUMENT;
    }
    virtual Status DestroyContext(ContextId) = 0;
    /// ADR-0002（Session/SetContext）：显式激活某 Context 为活动上下文。
    /// 语义矩阵 S3-S5：未注册 NOT_FOUND / 有在飞 INVALID_STATE /
    /// 目标即当前活动幂等 SUCCESS。
    virtual Status SetContext(ContextId) = 0;
    virtual Status ConfigureContext(ContextId, const ContextOptions&) = 0;
    virtual Status CancelContext(ContextId) = 0;
    /// ADR-0002（Q2 裁定）：两 Generate 删除 Context 参数——请求一律归属
    /// 活动上下文（无活动 → INVALID_STATE=S2）。
    virtual Status Generate(const Prompt&, const SamplingParams&, const RequestOptions&, Result* out) = 0;
    virtual Status GenerateAsync(const Prompt&, const SamplingParams&, const RequestOptions&, RequestHandle* out,
                                 StreamCallback callback) = 0;
};

// ── 工厂（按 PipelineType 选择派生构造，约束 #3）────────────────────────────
class PipelineExecutorFactory {
public:
    // 错误: Status::INVALID_ARGUMENT（未知类型 / out 为空）
    //     | 执行器 Load 失败码（配置了模型图位而加载失败——构造内已终止初始化
    //       并完成卸载，失败实例不写入 *out）
    // 注：组件由 pipeline 构造内部创建（D-08：不再自 L1 注入）；
    //     meta_json 解析为构造内内联步骤（D-10），失败降级吸收、不影响本返回值。
    static Status create(PipelineType type, const ModelArtifact& artifact, const EngineOptions& options,
                         std::unique_ptr<PipelineExecutorBase>* out);
};

/// 自回归 pipeline 派生（当前唯一实现）：Prefill/Decode 两阶段分离 + Continuous Batching。
/// 持有全部共享组件与 L2 模块；拥有 worker 线程循环驱动 Scheduler::Step + 后处理（M-07）；
/// 拥有 ContextImpl/RequestImpl 注册表。
/// SR20260903001：单一 ModelArtifact（prefill/decode 双图位 + prefill/decode
/// 双权重位——权重路径拆分见 docs/separate_pd_weights.md §4.1）构造；meta_json
/// 三段经构造内内联解析步骤（D-10）直填三模块配置结构体；双执行器各 Load 各自
/// 图位与各自权重路径（D-03）。
class AutoregressivePipelineExecutor final : public PipelineExecutorBase {
public:
    /// 构造内完成：解析步骤（含降级 WARN）→ 组件创建 → KV 池定容 →
    /// 双执行器 Load（先 prefill 后 decode——prefill 图为形状权威，与
    /// token_identity「prefill 权威」约定统一）→ InitEmbedding_ → worker 启动。
    /// 加载失败即终止：模型图位已配置（omc path/buffer 任一非空）时，任一
    /// 执行器 Load 失败（含权重 InitWeights，如 NPU 配额耗尽）→ 终止初始化
    /// （跳过 embedding 加载与 worker 启动）→ 卸载双执行器（已加载图/权重即刻
    /// 释放回配额）→ 记入 InitStatus() 由工厂上抛（ExecutorCreate 报错）。
    /// 双图位全空 = 无模型部署形态（stub-era）：跳过加载，生命周期 API 照常，
    /// Generate 报 not-ready（原行为）。
    AutoregressivePipelineExecutor(const ModelArtifact& artifact, const EngineOptions& options);
    ~AutoregressivePipelineExecutor() override;
    AutoregressivePipelineExecutor(const AutoregressivePipelineExecutor&) = delete;
    AutoregressivePipelineExecutor& operator=(const AutoregressivePipelineExecutor&) = delete;
    AutoregressivePipelineExecutor(AutoregressivePipelineExecutor&&) noexcept = delete;
    AutoregressivePipelineExecutor& operator=(AutoregressivePipelineExecutor&&) noexcept = delete;

    /// 构造期初始化结果（工厂消费）。SUCCESS = 初始化完整完成；
    /// 非 SUCCESS = 已终止初始化并完成卸载，实例不应被交出使用。
    Status InitStatus() const noexcept { return init_status_; }

    // —— 上半 API 的 impl ——
    CacheCapability GetCacheCapability() const noexcept override { return cache_capability_; }
    int HiddenSize() const noexcept override;
    std::string ModelType() const override;
    Status CreateContext(Context* out) override;
    Status CreateContextWithCachePolicy(Context* out, CachePolicyMode mode) override;
    Status DestroyContext(ContextId) override;
    Status SetContext(ContextId) override;
    Status ConfigureContext(ContextId, const ContextOptions&) override;
    Status CancelContext(ContextId) override;
    Status Generate(const Prompt&, const SamplingParams&, const RequestOptions&, Result* out) override;
    Status GenerateAsync(const Prompt&, const SamplingParams&, const RequestOptions&, RequestHandle* out,
                         StreamCallback callback) override;

    // ── 配置解析观测点（SR20260903001 M-08 §8：TC_001–003/010/203 等 UT 载体。
    //     只读、构造后稳定；反映内联解析步骤产出，与模型加载成败无关——host 无模型
    //     场景下 GetConfig（executor 侧）不可用，故经 parsed_ 直观测）──
    const ModelConfig& ParsedModelConfig() const;         ///< TC_001/003/204/206
    const TokenizerConfig& ParsedTokenizerConfig() const; ///< TC_001/004/010/207
    const EmbeddingConfig& ParsedEmbeddingConfig() const; ///< TC_001/005/102/209/210
    int ParsedPrefillChunkSize() const;                   ///< TC_002/203（优先级链终值）
    int ParsedDecodeBatchSize() const;                    ///< batch 来源（batch_num > override > 4）
    DataType ParsedKvCacheDtype() const;                  ///< kv_cache_type 解析终值（缺省/未知 FLOAT16）
    const KvCachePool* ParsedKvPool() const;              ///< KV 池只读观测（形状接线 UT 载体）
    /// Qwen3.5 线性状态池只读观测（support_qwen3.5.md §4.6；UT 载体。
    /// 非 Qwen3.5 / 无 linear 层 → nullptr（未创建，零行为变化））
    const LinearStatePool* ParsedStatePool() const;
    const StateCheckpointStore* ParsedCheckpointStore() const;
    bool TokenizerReady() const; ///< TC_010/104/107（词表可用性）

private:
    // ① 内联解析步骤产物（D-10：.cpp 内定义的私有嵌套结构；构造期解析、构造后只读）
    struct ParsedConfigs;
    static std::unique_ptr<ParsedConfigs> BuildParsedConfigs(const ModelArtifact& artifact,
                                                             const EngineOptions& options);
    void LogConfigs() const;
    void InitializePools();
    struct PrefillBucketSpec {
        std::string path;
        std::string weight;
        int hint_rows = 0;
        uint32_t prefill_model_id = 0;
        bool is_large = false;
        bool defer_weights = false;
        const std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>>* external_inputs = nullptr;
        const std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>>* external_outputs = nullptr;
    };
    struct ExtraPrefillShareState {
        bool share_io = false;
        int largest_rows = 0;
        std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>> shared_in;
        std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>> shared_out;
        std::set<int> loaded_rows;
    };
    uint32_t SharedWeightsId(const ModelArtifact& artifact) const;
    int LoadOptionalPrefillBucket(ModelExecutor& exec, const PrefillBucketSpec& spec);
    void TryAttachExtraPrefillBucket_(const PrefillBucketSpec& base_spec, bool exact_hint,
                                      ExtraPrefillShareState& state);
    void LoadExtraPrefillBuckets_(const ModelArtifact& artifact, int base_rows, uint32_t prefill_model_id,
                                  bool defer_weights);
    Status LoadDecodeAndDspark_(const ModelArtifact& artifact, int base_rows, uint32_t prefill_model_id,
                                bool defer_weights);
    Status InitDeferredWeights_(const ModelArtifact& artifact, bool load_decode, bool mtp3_enabled);
    Status InitTwoPhaseDeferredResources_(const ModelArtifact& artifact, bool load_decode, bool mtp3_enabled);
    ModelExecutor* FindLargestPrefillExecutor_(int base_rows) noexcept;
    bool ZeroCopyPrefillConflictsWithLargerBucket_(const ModelExecutor* zc_prefill, std::size_t dp_rows) const;
    void AttachMtp3Speculator_();
    void InitPleTableEagerly_();
    Status LoadSecondaryExecutors_(const ModelArtifact& artifact, const Mtp3Config& mtp3_cfg, uint32_t prefill_model_id,
                                   int base_rows);
    void ConfigureMultiGearPrefill_(uint32_t prefill_model_id);
    Status AbortExecutorLoad_(Status exec_st);
    Status LoadExecutors(const ModelArtifact& artifact, bool omc_configured);
    void DiscoverCacheCapability(const ModelConfig& model);
    Status FinishInitialization(bool omc_configured);
    hiai::Kv35Mode ResolveKv35Mode_(int max_batch, int kv_max_len) const noexcept;
    void ConfigureContextKv35_(KvCachePool& pool) const noexcept;
    Status PopulateContextPool(KvCachePool& pool);

    std::unique_ptr<ParsedConfigs> parsed_;
    // 构造期初始化结果（默认 SUCCESS；执行器 Load 失败时置错误码，
    // 见 InitStatus()——工厂据此拒交实例并上抛）
    Status init_status_;
    // ② engine 内部多态模块（D-08：构造内创建；词表路径 = options.tokenizer_path
    //    优先，回退 meta_json tokenizer_config.tokenizer_file；算法 = options.tokenizer_type）
    std::unique_ptr<TokenizerBase> tokenizer_;
    // ③ engine 内部 embedding 模块（按值持有，InitEmbedding_ 经 embedding_config 段 Load）
    TextEmbedding text_embedding_;
    // ④ engine 内部具体类（按值持有，无多态需求）
    Sampler sampler_;

    // L2 模块（D-03：prefill/decode 双执行器各 Load 各自图位；
    //          Load 时自调 CreateModelManager() 自持 MM）
    CacheCapability cache_capability_ = CacheCapability::None; // Immutable after graph loading.
    ModelExecutor prefill_executor_; // PrefillExecutor 实例（构造期空依赖，Load 后就绪）
    struct ExtraPrefillBucket {
        std::unique_ptr<ModelExecutor> executor;
        int rows = 0;
        std::string path;
    };
    std::vector<ExtraPrefillBucket> extra_prefill_buckets_; // Optional sibling prefill buckets sorted ascending by rows
    ModelExecutor decode_executor_;                         // DecodeExecutor 实例
    ModelExecutor verify_executor_; // 可选原生单图 DSpark verify 执行器（S=verify_len，默认未加载）
    std::unique_ptr<DSparkSpeculator> speculator_; // 可选 DSpark 投机组件（默认 nullptr，零开销）
    Mtp3Speculator mtp3_;                          // Optional strict-mtp3 speculative decoding suite
    ISpeculator* active_speculator_ = nullptr;     // Active speculative backend (non-owning)
    std::shared_ptr<KvCachePool> kv_pool_;         // 模板池（解析终值定容；Load 期仅
    //                              EnsureKvDesc 记 desc 账本，KV tensor 实建
    //                              前移至 CreateContext（ADR-0002）；每 Context
    //                              池按账本同参复制构造，design §2.3）
    std::shared_ptr<InputAssembler> assembler_; // 双执行器共享（换绑期 RebindPool 同步，R9 配套）
    // Qwen3.5 线性状态池（support_qwen3.5.md §4.6；可空 = 非 Qwen3.5 / 无
    // linear 层——池不创建、全链路 no-op，零行为变化）。tensor 惰性创建：
    // 构造期仅层清单，prefill 图先 Load 时按图 desc 创建（形状权威，§5 D1），
    // decode 图 Load 校验复用；lane 复用清零经 Scheduler（ResetLane，§5 D4）。
    std::shared_ptr<LinearStatePool> state_pool_;
    std::unique_ptr<StateCheckpointStore> state_checkpoints_;
    Preprocessor preprocessor_;
    Scheduler scheduler_;

    // Context 注册表 + 并发检查（受 context_mtx_；mutable——只读取用
    // ResolveCache_ 等 const 方法仍需锁注册表）
    mutable std::mutex context_mtx_;
    std::map<ContextId, Context> contexts_;
    // ── PromptCache Context 绑定结构（design §2.3，R2/R9）+ ADR-0002 Session 化 ──
    /// 每 Context 一套：专属 KV 池（模板池 desc 账本同参复制构造；KV tensor
    /// 实建点在本 CreateContext——按模板池账本逐层 EnsureKvTensor，all-or-nothing，
    /// ADR-0002）+ 缓存台账。SetContext 把 Context 池经 BindFrom 薄壳转发登记进
    /// 模板池 + 双执行器 RebindKvPool 工位刷新（薄壳不复制数据，Q10 乙）。
    using Qwen4ImageSpan = RequestImpl::Qwen4ImageSpan;
    struct MRoPEContextState {
        int32_t delta = 0;
        std::vector<Qwen4ImageSpan> images;
    };
    struct ContextCache {
        std::shared_ptr<class LinearCheckpoints> linear;
        std::shared_ptr<KvCachePool> pool;
        std::shared_ptr<HistoryPromptManager> history;
        std::shared_ptr<DSparkSpeculator::ContextState> dspark_state;
        std::shared_ptr<MRoPEContextState> mrope;
        bool shared_state_dirty = false;
    };
    struct PreparedRequest {
        std::vector<TokenId> prompt_ids;
        ModalityRows modality_rows;
        std::vector<LinearCheckpoints::Frame> frames;
        HistoryPromptManager::MatchStats mstats;
        std::size_t reusable = 0;
        std::vector<TokenId> history_snapshot;
        std::size_t pool_snapshot = 0;
        uint64_t rollback_checkpoint_id = 0;
        DSparkSpeculator::ContextSnapshot dspark_snapshot{};
        bool has_dspark_snapshot = false;
        bool linear_cache = false;
        SlotId prefill_slot = -1;
        // Qwen4 M-RoPE request state + rollback snapshots:
        Qwen4MRoPEPositions qwen4_mrope;
        std::size_t qwen4_mrope_base = 0;
        bool has_qwen4_mrope = false;
        int32_t mrope_prev_delta = 0;
        int32_t mrope_delta = 0;
        std::array<int, 3> mrope_section = {11, 11, 10};
        std::vector<Qwen4ImageSpan> qwen4_images;
        bool has_qwen4_images = false;
        int32_t mrope_delta_snapshot = 0;
        std::vector<Qwen4ImageSpan> qwen4_images_snapshot;
    };
    Status ReserveActiveContext(ContextId& cid);
    Status ValidateDestroyLocked_(ContextId cid, bool& should_continue) const;
    void DetachActiveContextLocked_();
    Status RebindContextResources(const ContextCache& cache, ContextId cid);
    Status PrepareRequest(const Prompt& prompt, ContextId cid, PreparedRequest& prepared);
    Status ValidateMultimodalPrompt_(const Prompt& prompt, const ModelConfig& model, bool is_qwen4_mrope,
                                     bool has_linear, PreparedRequest& prepared);
    void PopulateExplicitMRoPE_(const Prompt& prompt, PreparedRequest& prepared) const;
    Status BuildQwen4MRoPEForRequest_(const Prompt& prompt, const ModelConfig& model, PreparedRequest& prepared);
    void InitTokenizePrefixCache();
    Status TokenizePrefillCached(const Prompt& prompt, std::vector<TokenId>* out_ids);
    bool NoAddedTokenSpansAcrossLcp(std::string_view cur_text, std::size_t cut_byte,
                                    std::size_t lcp_bytes) const noexcept;
    static bool PrepareImageFrames(const Prompt& prompt, PreparedRequest& prepared);
    bool HasSharedStatefulResources_() const noexcept;
    void SyncSharedStateOwnerForContext_(ContextId cid, ContextCache& cache);
    void ClampSpeculativeStepTokens_(const RequestImpl& req, std::vector<TokenId>* step_tokens,
                                     std::vector<int32_t>* commit_rows, bool* stop_string_hit_out = nullptr);
    void EnsureRollbackCheckpoint_(ContextId cid, const ContextCache& cache, PreparedRequest& prepared);
    bool TryBindOnDemandRotary_(const std::string& rotary_path, bool has_rotary_file, std::size_t default_max_pos);
    void LoadRotaryTableOnce_(const ModelArtifact& artifact);
    bool AnyExecutorHasRotaryInput_() const noexcept;
    bool TryStartFirstChunkPlePrefetch_(const PreparedRequest& prepared, std::size_t reusable_pos);
    bool TryRestoreStateCheckpoint_(ContextId cid, ContextCache& cache, PreparedRequest& prepared);
    void AlignStatePoolCache_(ContextId cid, ContextCache& cache, PreparedRequest& prepared);
    void ApplyResumeSlot_(ContextCache& cache, PreparedRequest& prepared);
    struct MRoPEAlignResult {
        int32_t linear_resumed_delta = 0;
        bool state_ckpt_restored = false;
    };
    void ClampReusableByQwen4Images_(ContextCache& cache, PreparedRequest& prepared);
    void AlignLinearPromptCache_(ContextCache& cache, PreparedRequest& prepared, int32_t& linear_resumed_delta);
    void UpdateMRoPEDeltaAfterAlign_(const ContextCache& cache, PreparedRequest& prepared,
                                     std::size_t orig_pool_snapshot, const MRoPEAlignResult& mrope_align);
    void AlignPromptCache(ContextId cid, ContextCache& cache, std::size_t keep_cap, PreparedRequest& prepared);
    static void LogPromptMatch(ContextId cid, const PreparedRequest& prepared);
    void AttachRollbackCallback_(const std::shared_ptr<RequestImpl>& req, ContextId cid, PreparedRequest& prepared);
    Status SliceRequestChunks_(ContextId cid, const PreparedRequest& prepared,
                               std::vector<std::vector<TokenId>>& chunks);
    std::shared_ptr<RequestImpl> BuildRequest(ContextId cid, const SamplingParams& sp, const RequestOptions& ro,
                                              const StreamCallback& callback, PreparedRequest& prepared);
    struct EmbeddingLoadPlan {
        EmbeddingConfig cfg;
        bool pre_found = false;
        bool load_identity = false;
        Status precheck_status = Status::SUCCESS;
    };
    EmbeddingLoadPlan BuildEmbeddingLoadPlan_(const EmbeddingConfig& config);
    Status ExecuteEmbeddingLoadPlan_(const EmbeddingLoadPlan& plan);
    bool NeedsPleEmbeddingTable_() const noexcept;
    void ReleaseIdlePrefillFeatureMaps_() noexcept;
    void AdviseDropWeightPageCache_(const ModelArtifact& artifact, const Mtp3Config& mtp3_cfg) const;
    Status ConfigureIdentitySlot(std::size_t width, bool scale_slot_pre, EmbeddingConfig& cfg);
    bool embedding_preloaded_ = false;
    Status embedding_preload_status_ = Status::SUCCESS;
    std::map<ContextId, ContextCache> context_caches_; // 取代旧 histories_
    /// 活动上下文（ADR-0002 取代 active_cache_ctx_）：最近一次 SetContext 成功
    /// 绑定、且未被销毁/另行切换的 Context；nullopt = 无活动态（S6 后回退面）。
    /// 换绑仅由 SetContext 显式触发（隐式换绑链不存在——切换永远发生在
    /// 任何 Forward 之前）。
    std::optional<ContextId> active_context_;
    std::optional<ContextId> state_pool_owner_ctx_;
    std::set<ContextId> active_generates_; // 在飞请求归属 Context 集合（S4/S7/并发检查）
    std::atomic<uint64_t> next_context_id_{1};

    // worker 线程：循环 Step + 后处理，无活任务时休眠
    bool FinishDraftPrefill(StepOutput& out, RequestImpl& req);
    void ProcessSampledStepTokens_(StepOutput& out, int slot_idx, int eos_id, RequestImpl& req,
                                   const std::vector<TokenId>& step_tokens);
    void ProcessOutput(StepOutput& out, int slot_idx, int eos_id);
    void CancelOutput(RequestImpl& req);
    void FailLinearRequests(const StepOutput& out);
    Status SampleAutoregressiveToken(const StepOutput& out, int slot, const std::vector<ITensorBuffer*>& shards,
                                     RequestImpl& req, std::vector<TokenId>& tokens);
    bool SampleOutput(const StepOutput& out, int slot_idx, RequestImpl& req, std::vector<TokenId>* step_tokens);
    Status SampleSingleSpecRow(const StepOutput& out, const std::vector<ITensorBuffer*>& shard_ptrs, RequestImpl& req,
                               int row, TokenId* out_tok);
    Status SampleTreeSpeculativeTokens(const StepOutput& out, const std::vector<ITensorBuffer*>& shard_ptrs,
                                       RequestImpl& req, std::vector<TokenId>* step_tokens,
                                       std::vector<int32_t>* commit_rows);
    Status SampleChainSpeculativeTokens(const StepOutput& out, const std::vector<ITensorBuffer*>& shard_ptrs,
                                        RequestImpl& req, std::int64_t st0, std::vector<TokenId>* step_tokens);
    Status SampleSpeculativeTokens(const StepOutput& out, const std::vector<ITensorBuffer*>& shard_ptrs,
                                   RequestImpl& req, std::vector<TokenId>* step_tokens);
    Status FinalizeSpeculativeTokens(const StepOutput& out, ModelExecutor& spec_executor, RequestImpl& req,
                                     const std::vector<TokenId>& step_tokens,
                                     const std::vector<int32_t>* commit_rows = nullptr);
    void LoadSpeculativeExecutor(const ModelArtifact& artifact, uint32_t prefill_model_id);

    void UnloadAllExecutors() noexcept;
    struct PrefillHistoryCommit {
        bool history_enabled = false;
        int32_t committed_delta = 0;
        std::vector<Qwen4ImageSpan> committed_images;
    };
    PrefillHistoryCommit ApplyPrefillHistory_(const RequestImpl& req);
    void RecordPrefillHistory(RequestImpl& req);
    void RecordSampleHistory(const RequestImpl& req, TokenId token, bool eos_hit);
    std::string DecodeSample(TokenId token, bool eos_hit);
    static bool FindFinishReason(RequestImpl& req, TokenId token, bool eos_hit, FinishReason& reason);
    void EmitSample(RequestImpl& req, TokenId token, const std::string& text_piece, bool stop_hit,
                    FinishReason finish_reason);
    void QueueTurnCheckpoint_(const RequestImpl& req);
    void RunLoop();
    /// SR20260903001：embedding_config 段直供（U-8 通道取代，D-12）——主表路径非空
    /// （embedding 路径）才 Load；失败不阻断 init（保持未加载态，tokenId 路径仍可用）。
    /// gemma4 追加（docs/gemma4_token_identity.md §5.2）：identity
    /// host 查表只服务 Embedding 部署形态——主表为空或 Load 失败（降级 TokenId）时
    /// identity 由图内自理，本流整体跳过（零行为变化）；Embedding 形态下路径空自然
    /// 短路；行宽自执行器工位 dims 推导 + 配置/图互通校验。
    /// B-10：以图为准——图声明了 identity/scale 工位而表/配置缺失、
    /// prefill/decode 行宽不一致、加载失败 ⇒ 构造致命（返回错误码，构造函数
    /// 卸载双执行器并记入 InitStatus），不带未填充工位前向。主表降级
    /// （D-11）与 TokenId/stub 形态行为不变。
    Status InitEmbedding_(const EmbeddingConfig& config);
    void ClearActiveGenerate_(ContextId cid); // 请求终态后清除并发标记
    // ── PromptCache pipeline 侧接线（design §4.4 / spec REQ-2/4/8/11）──
    /// ContextCache 拷贝取用（pool/history shared_ptr 拷贝；持 context_mtx_）
    ContextCache ResolveCache_(ContextId cid) const;
    void InvalidateAllExecutorsCacheStatus_() noexcept;
    void SaveLinearCheckpoint_(ContextId cid, int32_t mrope_delta = 0);
    void SaveLinearCheckpointForRequest_(const RequestImpl& req);
    void ClearLinearCache(ContextCache& cache, bool reset_shared_state = true);
    /// 只恢复未被覆盖的缓存前缀，已完成的请求无需回退。
    void RollbackHistoryIfNeeded_(const RequestImpl& req, RequestStatus terminal);
    uint64_t SaveStateCheckpoint_(ContextId cid, const std::vector<TokenId>& tokens, bool pinned_anchor,
                                  int32_t mrope_delta = 0, const std::vector<Qwen4ImageSpan>* qwen4_images = nullptr);
    bool TryRestoreMtp3CheckpointPrefix_(uint64_t checkpoint_id, const std::vector<TokenId>& restored_tokens);
    void LoadCheckpointMRoPEMeta_(uint64_t checkpoint_id, int32_t* mrope_delta_out,
                                  std::vector<Qwen4ImageSpan>* qwen4_images_out);
    bool RestoreStateCheckpoint_(ContextId cid, uint64_t checkpoint_id, const std::vector<TokenId>& restored_tokens,
                                 int32_t* mrope_delta_out = nullptr,
                                 std::vector<Qwen4ImageSpan>* qwen4_images_out = nullptr);
    void RebuildPleOnly_(const std::vector<TokenId>& restored_tokens);
    void RebuildPleAndResetMtp3_(const std::vector<TokenId>& restored_tokens);
    void EraseMtp3CheckpointsForContext_(ContextId cid);
    struct RollbackContextArgs {
        ContextId cid{};
        const std::vector<TokenId>* snap_hist = nullptr;
        std::size_t snap_total = 0;
        std::size_t reusable_len = 0;
        uint64_t rollback_ckpt = 0;
        RequestStatus terminal = RequestStatus::Failed;
        bool has_dspark_snap = false;
        DSparkSpeculator::ContextSnapshot snap_dspark{};
        int32_t snap_mrope_delta = 0;
        const std::vector<Qwen4ImageSpan>* snap_qwen4_images = nullptr;
    };
    void FullResetContextCache_(ContextCache& cache, SlotId bound_slot);
    void RollbackStatePoolCache_(const RollbackContextArgs& args, ContextCache& cache, SlotId bound_slot,
                                 std::size_t safe_prefix, std::size_t cur_total);
    void RollbackKvOnlyCache_(const RollbackContextArgs& args, ContextCache& cache, SlotId bound_slot,
                              std::size_t safe_prefix, std::size_t cur_total);
    void RollbackContextCache_(const RollbackContextArgs& args);
    struct PendingTurnCheckpoint {
        ContextId context_id{};
        std::vector<TokenId> tokens;
        bool pinned_anchor = false;
        int32_t mrope_delta = 0;
        std::vector<Qwen4ImageSpan> qwen4_images;
    };
    struct CheckpointMRoPEMeta {
        ContextId cid{};
        int32_t mrope_delta = 0;
        std::vector<Qwen4ImageSpan> qwen4_images;
    };
    void FlushPendingTurnCheckpoints_(bool skip_if_stopping);
    void CancelPendingTurnCheckpoints_(ContextId cid);
    std::mutex pending_ckpt_mtx_;
    std::condition_variable pending_ckpt_cv_;
    std::deque<PendingTurnCheckpoint> pending_turn_ckpts_;
    bool saving_turn_ckpt_ = false;
    std::mutex mtp3_ckpt_mtx_;
    std::unordered_map<uint64_t, std::pair<ContextId, Mtp3CheckpointMetadata>> mtp3_ckpts_;
    std::unordered_map<uint64_t, CheckpointMRoPEMeta> ckpt_mrope_meta_;
    std::vector<uint16_t> rotary_table_;
    OnDemandRope on_demand_rope_{};
    std::size_t rotary_max_pos_ = 0;
    std::thread worker_;
    std::atomic<bool> stop_{false};
    bool work_pending_{false};
    std::condition_variable worker_cv_; // worker 唤醒/休眠
    std::mutex worker_mtx_;             // 配合 worker_cv_

    // Generic 100%-bit-exact incremental prefix-token cache (zero model hardcoding):
    // caches previous prompt text, token IDs, and exact added/special-token byte->token
    // boundaries so multi-turn appends only tokenize the new suffix after the last safe
    // added-token barrier inside LCP(prev_prompt, cur_prompt).
    struct TokenizeBoundary {
        std::size_t byte_end = 0;
        std::size_t token_end = 0;
    };
    struct TokenizePrefixCache {
        const TokenizerBase* tokenizer_ptr = nullptr;
        std::string prompt_text;
        std::vector<TokenId> token_ids;
        std::vector<TokenizeBoundary> boundaries;
        bool valid = false;
        std::size_t last_reused_bytes = 0;
        std::size_t last_reused_tokens = 0;
        bool last_exact_hit = false;
    };
    struct TokenizeReuseMatch {
        std::size_t byte_end = 0;
        std::size_t token_end = 0;
        std::size_t boundary_count = 0;
    };
    TokenizeReuseMatch FindTokenizePrefixReuse_(std::string_view cur_text) const;
    Status EncodePlainTokenSegment_(std::string_view segment, std::vector<int>& seg_ids, std::vector<TokenId>& result);
    const std::pair<std::string, int>* MatchAddedTokenAt_(std::string_view text, std::size_t pos) const noexcept;
    Status EncodeTokenizeSuffix_(std::string_view suffix, std::size_t reuse_byte_end, std::vector<TokenId>& result,
                                 std::vector<TokenizeBoundary>& new_boundaries);
    Status TokenizePrefillIncremental_(const Prompt& prompt, std::string_view cur_text, bool cache_matches_tok,
                                       std::vector<TokenId>* out_ids);
    void UpdateTokenizeCache_(const std::string& prompt_text, const std::vector<TokenId>& ids,
                              std::vector<TokenizeBoundary> boundaries, const TokenizeReuseMatch& reuse);
    std::vector<std::pair<std::string, int>> tokenize_added_tokens_;
    std::array<bool, 256> tokenize_added_first_byte_{};
    std::size_t tokenize_max_added_len_ = 0;
    bool tokenize_added_loaded_ = false;
    bool tokenize_add_bos_ = false;
    int tokenize_bos_id_ = -1;
    bool tokenize_add_eos_ = false;
    int tokenize_eos_id_ = -1;
    TokenizePrefixCache tokenize_cache_;
    std::size_t prefetched_ple_reusable_pos_ = 0;

    friend struct PromptCacheTestPeer;
};

} // namespace cann_local_lm::engine
