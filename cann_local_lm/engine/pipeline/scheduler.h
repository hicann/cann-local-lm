// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "core/context.h"
#include "core/component/dspark_speculator/dspark_speculator.h"
#include "core/component/model_executor/model_executor.h"
#include "core/component/sampler/sampler.h"
#include "pipeline/preprocessor.h"
#include "core/tensor_manager.h" // ITensorBuffer（v0.12：替代 core/tensor.h）
#include "api/cpp/request_handle.h"
#include "infra/status.h"
#include "api/cpp/types.h"
#include "core/component/text_embedding/modality_rows.h"

#include <atomic>
#include <cstdint>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace cann_local_lm::engine {

class Mtp3Speculator;
class TokenizerBase;
class TextEmbedding;     // SR20260828001：构造注入的非拥有指针（定义见 text_embedding.h）
class PleEmbeddingTable; // Host pread Per-Layer Embedding (PLE) table
class ISpeculator;
class DSparkSpeculator; // 可选原生单图 DSpark 投机解码器（非拥有指针，未启用时 nullptr）

struct RequestId {
    uint64_t value = 0;
    bool operator==(const RequestId& other) const noexcept { return value == other.value; }
    explicit operator bool() const noexcept { return value != 0; }
};

/// 单请求共享状态（上半 RequestHandle 持 shared_ptr 指向此，见上半 §5）。
/// Scheduler / 后处理写，用户线程经 RequestHandle 读（线程安全见 pipeline_executor.h）。
struct RequestImpl {
    std::atomic<RequestStatus> status{RequestStatus::Queued};
    std::atomic<bool> canceled{false};
    SamplingParams sampling_params;       // 纯采样旋钮（sample 模块消费）
    Sampler::RandomState sampling_random; // Used only by the pipeline worker.
    ContextId context_id;
    StreamCallback callback; // 可空 = 非流式

    // ── 请求级终止参数（自 RequestOptions 拷入；另有 meta eos_token_id 停止
    //    在引擎侧 RunLoop 直判，不落请求字段）──
    /// 生成上限。≤0 = 默认 1024（RunLoop 判定处取默认）。
    int max_tokens = 0;
    /// id 终止集：生成 token 命中 → StopToken 终止。
    std::vector<TokenId> stop_token_ids;
    /// 模型配置 eos_token_id（供 MTP3 verify_s4 在停词处精准截断提交，防止 KV/GDN 超前）。
    int eos_token_id = -1;
    /// 字面量终止集：文本尾部命中 → StopString 终止（截去停止子串）。
    /// 依赖 detokenize 不剥离 special token（skip_special_tokens 已移出推理链路）。
    std::vector<std::string> stop_strings;
    /// REQ-9 单请求总 token 预算（输入+生成共享；GenerateAsync 提交期拷入
    /// meta 的 max_io_tokens）。每 token 采样追加后复验：prompt_len +
    /// token_ids.size() >= io_budget ⇒ MaxTokens 终止（生成总量 =
    /// max_io_tokens − prompt_len）。与请求级 max_tokens 两闸正交、先到先停。
    /// 默认 SIZE_MAX = 无预算（生产单生产者前提：GenerateAsync 恒拷入 > 0；
    /// 测试直构 RequestImpl 绕过拷入路径时不再首 token 即静默截断）。
    std::size_t io_budget = SIZE_MAX;

    // ── PromptCache 请求级记账（design §4.4；worker 单线程写，无并发面）──
    /// R10 回退快照：提交时台账副本（请求 Failed/Cancel 终态回退重灌）。
    std::vector<TokenId> history_snapshot;
    /// 提交时池 total_written 快照（与 history_snapshot 同点拷贝；终态
    /// RollbackTo 回退目标）。
    std::size_t pool_total_written_snapshot = 0;
    uint64_t rollback_checkpoint_id = 0;
    /// 提交时 DSpark per-context cursor 快照（零 tensor 拷贝；Failed/Canceled 回退目标）。
    DSparkSpeculator::ContextSnapshot dspark_snapshot{};
    bool has_dspark_snapshot = false;
    /// 本轮全量输入 ids（REQ-2.1：首个 chunk prefill 完成点一次性追加台账；
    /// R10 回退亦用其首 reusable 位对齐——快照语义已含）。
    std::vector<TokenId> prompt_ids;
    ModalityRows modality_rows;
    // Qwen4 M-RoPE per-request state (suffix [qwen4_mrope_base, prompt_ids.size())):
    Qwen4MRoPEPositions qwen4_mrope;
    std::size_t qwen4_mrope_base = 0;
    bool has_qwen4_mrope = false;
    int32_t mrope_prev_delta = 0;
    int32_t mrope_delta = 0;
    std::array<int, 3> mrope_section = {11, 11, 10};
    struct Qwen4ImageSpan {
        std::size_t begin = 0;
        std::size_t end = 0;
        std::array<int32_t, 3> grid_thw{0, 0, 0};
        ImageIdentity identity{};
        bool Same(const Qwen4ImageSpan& other) const noexcept
        {
            return begin == other.begin && end == other.end && grid_thw == other.grid_thw && identity.size != 0 &&
                   identity.size == other.identity.size && identity.digest == other.identity.digest;
        }
    };
    std::vector<Qwen4ImageSpan> qwen4_images;
    bool has_qwen4_images = false;
    /// 复用长（MatchCachedTokens 出参；REQ-2.1 台账追加起点 == 提交时台账长,
    /// prefill 完成点从 reusable 追加到全量长）。
    std::size_t reusable_len = 0;
    /// 预绑定 KV 工位：≥0 = 命中请求的台账登记工位（GenerateAsync 按台账
    /// KvSlotId 预置，首个 prefill 块通过 ResumeSlot 恢复复用位置）。
    /// -1 = miss/普通请求，走既有 AllocKvSlot 分配路径。
    int kv_slot_prefilled = -1;
    /// 实际占用工位（Step 期回写，命中预绑定/Alloc 分配两路皆覆盖；worker
    /// 单线程无竞态）：pipeline 首个 prefill 完成记账点读此值回写台账
    /// SetKvSlotId——使工位记录对 miss 请求也真实（而非恒 0 假设）。
    int kv_slot_actual = -1;
    /// 台账记账已落位标记（首个 prefill chunk 完成点一次性；无 PromptCache
    /// 台账的场景（R3）恒 false，防重入）。
    bool history_prefill_applied = false;
    std::atomic<bool> kv_mutated{false};
    bool linear_cache = false;
    /// Failed/Canceled 请求仅在发布终态之前执行一次回退。
    std::function<void()> rollback_cache;

    // ── 推理耗时观测（worker 单线程写，无并发面）──
    /// decode 阶段起点（steady_clock us；ReclaimAndFill_ 首次入 decode 池
    /// 时写入，已在池/统计跳过重写）。0 = 尚未进入 decode 阶段（失败/
    /// 取消路径无观测意义，不补写）。Completed 终态点（RunLoop）消费。
    std::int64_t decode_start_us = 0;

    // ── Online lossless adaptiveSpec state (worker single-thread, per request) ──
    int adaptive_eval_steps = 0;
    int adaptive_committed = 0;
    int adaptive_epoch_committed = 0;
    int adaptive_prev_neural_commit = -1;
    bool neural_draft_throttled = false;
    std::vector<TokenId> ngram_history_buf;

    // 输出（受 mutex 保护）
    std::vector<TokenId> token_ids;
    std::string text;
    FinishReason finish_reason{FinishReason::MaxTokens};

    // Wait/TryGetResult 同步原语
    std::mutex mtx;
    std::condition_variable cv;

    /// worker 线程调：设终态并唤醒 Wait
    void SetTerminal(RequestStatus s, FinishReason fr)
    {
        SetTerminalWithCleanup(s, fr, [&] {
            if (s != RequestStatus::Completed && rollback_cache) {
                rollback_cache();
            }
        });
    }

private:
    friend class AutoregressivePipelineExecutor;
    friend class Scheduler;

    bool IsTerminal() const noexcept
    {
        const auto current = status.load(std::memory_order_acquire);
        return current == RequestStatus::Completed || current == RequestStatus::Canceled ||
               current == RequestStatus::Failed;
    }

    template <typename Cleanup>
    void SetTerminalWithCleanup(RequestStatus s, FinishReason fr, Cleanup cleanup)
    {
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (IsTerminal()) {
                return;
            }
            finish_reason = fr;
            cleanup();
            status.store(s, std::memory_order_release);
        }
        cv.notify_all();
    }
};

/// 单次 iteration 的前向产出（Scheduler 填，pipeline 后处理消费）。
struct StepOutput {
    std::shared_ptr<ITensorBuffer> logits;                     // batched logits（N slot）
    std::vector<std::shared_ptr<ITensorBuffer>> logits_shards; // 可选分片 logits_part0..N-1（单图时为空或单元素）
    std::vector<std::shared_ptr<RequestImpl>> slots;           // slot i → 请求
    std::vector<TokenId> spec_tokens;                          // MTP3 speculative tokens (non-empty = multi-token emit)
    bool is_prefill = false;
    int32_t greedy_token = -1;
    // prefill 末块（或单块）完成点：chunk 耗尽出队分支置位。诉求：中间块
    // 出口 logits 是对本块末位 prompt 真值的预测（下一块输入带真值），采样/
    // 记账/token_ids/text 均不适用——pipeline 以此旗短路（对齐参考实现
    // "块循环层纯 Forward"分界，详见 tmp_docs/fix_prefill_sample_cache_update_
    // 202610222233.md §3 S3）。失败/未就绪出口恒 false。
    bool is_prefill_last = false;
    // Run on the worker after emitting the first nonterminal token and before the next step.
    std::function<Status()> finish_mtp_prefill;
    // 原生单图 DSpark 投机验证产出（未启用投机时恒 false，零行为变化）
    bool is_speculative = false;
    bool is_tree = false;
    bool used_neural_draft = false;
    std::vector<TokenId> spec_drafts;
    DSparkTreePlan spec_tree_plan{};
    SlotId spec_kv_slot = -1;
    std::size_t spec_kv_start = 0;
};

/// 核心组件（需求 #3）：FIFO 任务队列、decode 池（容量 = max_batch_size）、
/// iteration 级组批决策、交错策略（有空位先处理 Prefill）。
/// 不自驱跨阶段，由 pipeline 的 worker 线程循环调 Step 驱动（见 pipeline_executor.h）。
class Scheduler {
public:
    /// text_embedding：非拥有指针（与 preprocessor 同型）。SR20260828001 §2.2 接线点——
    /// prefill/decode 两输入准备点经其 FillInputs 填 input_embed 工位（embedding/tokenId
    /// 两路径皆然），取代旧 SetInputData 调用。可为 nullptr（无 embedding 组件的场景）。
    Scheduler(ModelExecutor* prefill_executor, ModelExecutor* decode_executor, Preprocessor* preprocessor,
              TextEmbedding* text_embedding, int max_batch_size);
    ~Scheduler();
    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;
    Scheduler(Scheduler&&) noexcept = delete;
    Scheduler& operator=(Scheduler&&) noexcept = delete;

    /// 可选挂载原生单图 DSpark verify 执行器与投机组件（未挂载时 100% 走标准自回归 decode）。
    /// Unified attachment for any ISpeculator backend (DSpark or MTP3).
    void AttachSpeculator(ISpeculator* speculator, ModelExecutor* verify_executor = nullptr) noexcept;
    void AttachPrefillBucket(ModelExecutor* executor, int rows);
    void ClearPrefillBuckets() noexcept;
    void AttachPrefillSmall(ModelExecutor* prefill_small_executor, int small_rows);
    void AttachPrefillLarge(ModelExecutor* prefill_large_executor, int large_rows);
    std::pair<ModelExecutor*, int> SelectPrefillBucket(std::size_t chunk_len) const;

    /// 提交请求：已预处理的 prefill chunks + 共享状态 RequestImpl。返回内部 RequestId。
    /// req->kv_slot_prefilled ≥ 0 时（PromptCache 命中请求）task 直接预绑定该
    /// 工位，Step 跳过 AllocKvSlot（工位直用，防分配路径清零恢复记账）。
    Status Submit(std::vector<std::vector<TokenId>> prefill_chunks, std::shared_ptr<RequestImpl> req, RequestId* out);

    /// 单次迭代驱动（worker 线程循环调）：
    ///   决策本 iteration 跑 Prefill（有空位优先）还是 Decode batch
    ///   → 准备输入（prefill：从队列取下个 chunk；decode：Preprocessor.PrepareDecodeStep 各 active 请求 last token）
    ///   → Executor.Forward → 填 StepOutput（logits + slot→req 映射）
    ///   无活任务返回 Status::INVALID_STATE（worker 可休眠，见 pipeline_executor.h）
    Status Step(StepOutput* out, bool track_in_flight = false);
    void EndStepPostprocess();
    void CancelPrefetches() noexcept;

    /// 取消单请求（标记 canceled，当前 iteration 后退出池；部分 token 丢弃见需求 #3）
    void Detach(const RequestImpl& req);
    Status Cancel(RequestId);
    /// 取消某 Context 所有在飞请求
    Status CancelContext(ContextId);

    /// 检查 prefill 队列、待入池请求和 decode 工位。
    bool HasActiveTasks();

    // 状态查询（可观测性）
    int ActiveDecodeCount() const noexcept;   // decode 池 active 数
    int PendingPrefillCount() const noexcept; // 待 prefill chunk 数
    int DecodeCapacity() const noexcept;      // = max_batch_size
    void SetModelDir(std::string dir) { model_dir_ = std::move(dir); }
    void SetTokenizer(TokenizerBase* tokenizer) noexcept { tokenizer_ = tokenizer; }

    void SetRotaryTable(const uint16_t* table, std::size_t max_pos, const OnDemandRope* on_demand = nullptr) noexcept
    {
        rotary_table_ = table;
        rotary_max_pos_ = max_pos;
        on_demand_rope_ = on_demand;
    }

private:
    ModelExecutor* prefill_executor_;
    ModelExecutor* decode_executor_;
    ModelExecutor* verify_executor_ = nullptr; // 可选投机 verify 执行器（非拥有）
    DSparkSpeculator* speculator_ = nullptr;   // 可选 DSpark 投机器（非拥有）
    Preprocessor* preprocessor_;
    TextEmbedding* text_embedding_ = nullptr; // 非拥有（pipeline 传入）
    int max_batch_size_;
    struct PrefillBucket {
        ModelExecutor* executor = nullptr;
        int rows = 0;
    };
    std::vector<PrefillBucket> prefill_buckets_;   // Extra prefill buckets sorted ascending by rows
    ISpeculator* active_speculator_ = nullptr;     // Active speculative backend (non-owning)
    Mtp3Speculator* mtp3_ = nullptr;               // Optional MTP3 speculative decoder (non-owning)
    std::string model_dir_;                        // Model artifact dir for sibling PLE discovery
    TokenizerBase* tokenizer_ = nullptr;           // Non-owning, for MTP3 stop_strings clamp (ENG-03)
    std::unique_ptr<PleEmbeddingTable> ple_table_; // Host pread PLE table (lazy-init)
    const uint16_t* rotary_table_ = nullptr;       // Non-owning [rotary_max_pos_, 128] FP16 table
    const OnDemandRope* on_demand_rope_ = nullptr; // Non-owning 0-RAM on-demand FP16 RNE RoPE source
    std::size_t rotary_max_pos_ = 0;

    std::shared_ptr<KvCachePool> ActivePool() const noexcept;
    bool IsDecodeOrVerifyReady() const noexcept;

    // ── 调度状态（mutex 保护）──
    struct PrefillTask {
        RequestId id;
        std::shared_ptr<RequestImpl> req;
        std::vector<std::vector<TokenId>> chunks;
        size_t next_chunk = 0; // 下一个待 prefill 的 chunk 下标
        SlotId kv_slot = -1;   // prefill 开始时从 KV 池分配
        // 首个 chunk Forward 起点观测（steady_clock us；0 = 尚未起步）。
        // 末块耗尽点消费后输出 prefill 整体耗时（含中间被 decode 批穿插的
        // 等待时间——单请求串行场景即纯 prefill 时长）。
        std::int64_t first_chunk_start_us = 0;
    };

    struct FillPleInputArgs {
        ModelExecutor* exec = nullptr;
        const TokenId* ids = nullptr;
        std::size_t count = 0;
        const TokenId* next_ids = nullptr;
        std::size_t next_count = 0;
        bool reset_table = false;
        bool is_prefill = false;
        ModelExecutor* next_direct_exec = nullptr;
    };

    Status FillPleInput(const FillPleInputArgs& args);
    Status RunDecodeForwardStep(const std::shared_ptr<KvCachePool>& pool, const std::vector<TokenId>& batch_ids,
                                const std::vector<SlotId>& slots,
                                std::vector<std::shared_ptr<RequestImpl>>& active_reqs, StepOutput* out);
    Status PreparePrefillTask(PrefillTask& task, StepOutput* out);
    Status PreparePrefillInputs(ModelExecutor& exec, int graph_rows, const PrefillTask& task,
                                const std::vector<TokenId>& chunk, ForwardOptions& opts);
    Status FillPrefillInputs(ModelExecutor& exec, const std::vector<TokenId>& chunk, int graph_rows);
    void AdvancePrefill(PrefillTask& task, StepOutput* out);
    Status ApplyModalityRows(ModelExecutor& exec, const PrefillTask& task, ForwardOptions& opts);
    void AttachQwen4MRoPEPrefillOpts_(const PrefillTask& task, std::size_t chunk_begin,
                                      ForwardOptions& opts) const noexcept;
    void AttachQwen4MRoPEDecodeOpts_(const std::vector<std::shared_ptr<RequestImpl>>& active_reqs,
                                     ForwardOptions& opts) const noexcept;
    void FailPrefillTask(const PrefillTask& task, StepOutput* out, ModelExecutor* exec = nullptr);
    Status FillPrefillChunkPle_(ModelExecutor* exec, const PrefillTask& task, const std::vector<TokenId>& chunk);
    Status PreparePrefillChunk_(ModelExecutor* exec, int graph_rows, const PrefillTask& task, ForwardOptions& opts);
    std::pair<ModelExecutor*, int> ResolvePrefillExecutor_(const RequestImpl& req, std::size_t chunk_len) const;
    static std::size_t ComputePrefillChunkBegin_(const PrefillTask& task) noexcept;
    void StartNextChunkEmbeddingPrefetch_(ModelExecutor* active_prefill, const PrefillTask& task, bool plain_text);
    void ReleaseOtherPrefillFeatureMaps_(const ModelExecutor* keep) noexcept;
    void AdviseDropPrefillPageCache_(std::size_t chunk_len, bool is_last) const noexcept;
    Status RunPrefillForward_(ModelExecutor* active_prefill, const PrefillTask& task, int32_t graph_rows,
                              const ForwardOptions& opts, std::int64_t chunk_start);
    void PrepareSpeculatorBeforePrefill_(ModelExecutor* active_prefill, const PrefillTask& task, std::size_t kv_before,
                                         bool has_multimodal);
    Status NotifySpeculatorPrefillChunk_(ModelExecutor* exec, const PrefillTask& task, std::size_t kv_before,
                                         StepOutput* out);
    Status StepPrefill(StepOutput* out);
    Status FailUnreadyTasks_(bool has_prefill, bool prefill_ready, bool has_decode, bool decode_ready);
    void SweepDeferredCanceledDecodePool_(KvCachePool* pool,
                                          std::vector<std::shared_ptr<RequestImpl>>* deferred_cancels);
    bool TryCancelInDecodePool_(RequestId id, KvCachePool* pool, bool defer_to_worker,
                                std::shared_ptr<RequestImpl>* evicted_out);
    bool StepMtp3Decode(const std::shared_ptr<KvCachePool>& pool, const std::vector<SlotId>& slots,
                        std::vector<std::shared_ptr<RequestImpl>>& active_reqs, StepOutput* out, Status* status_out);
    void FinishPrefillStep(PrefillTask& task, ModelExecutor& executor, StepOutput* out);
    bool CollectCanceledLinearDecode(StepOutput* out);
    template <class Queue>
    bool CancelQueuedContext(Queue& queue, ContextId cid, KvCachePool* pool, bool defer_all,
                             std::vector<std::shared_ptr<RequestImpl>>* evicted_out);
    void CollectDecodeBatch(std::vector<TokenId>& batch_ids, std::vector<std::shared_ptr<RequestImpl>>& active_reqs,
                            std::vector<SlotId>& slots);
    bool PrepareVerifyInputs(TokenId anchor, SlotId slot, const std::vector<TokenId>& drafts, ForwardOptions& opts);
    bool TryStepTreeSpeculative(TokenId anchor, std::vector<std::shared_ptr<RequestImpl>>& active_reqs, SlotId kv_slot,
                                std::size_t kv_start, StepOutput* out);
    bool TryStepSpeculative(const std::vector<TokenId>& batch_ids,
                            std::vector<std::shared_ptr<RequestImpl>>& active_reqs, const std::vector<SlotId>& slots,
                            StepOutput* out);
    Status StepSingleTokenViaVerify(TokenId last_token, std::vector<std::shared_ptr<RequestImpl>>& active_reqs,
                                    SlotId kv_slot, StepOutput* out);
    void FillDecodeInputs(const std::vector<TokenId>& batch_ids, const KvCachePool* pool);
    void FailDecodeBatch(KvCachePool* pool, bool rollback);
    Status StepDecode(StepOutput* out);

    struct DecodeSlot {
        RequestId id{};
        std::shared_ptr<RequestImpl> req;
        TokenId last_token = 0;
        SlotId kv_slot = -1; // KV 池槽（从 prefill 继承）
        bool active = false;
    };

    /// prefill 完成后待入 decode 池的请求（携带 KV 槽）
    struct PendingEntry {
        RequestId id{};
        std::shared_ptr<RequestImpl> req;
        SlotId kv_slot = -1;
    };

    std::mutex mtx_;
    std::condition_variable cv_;
    std::atomic<uint64_t> next_id_{1};
    std::deque<PrefillTask> prefill_queue_;                    // FIFO
    std::vector<DecodeSlot> decode_pool_;                      // 容量 = max_batch_size
    std::deque<PendingEntry> pending_decode_;                  // prefill 完成待入 decode 池
    std::vector<std::shared_ptr<RequestImpl>> in_flight_reqs_; // Worker postprocess guard (ENG-11)

    /// 内部：清理终态/canceled slot，补位 pending_decode → 空位
    void ReclaimAndFill_();
    void FillDecodeSlots();
    bool HasActiveTasksLocked() const;

    friend class AutoregressivePipelineExecutor; // pipeline 需唤醒 cv_ + 访问 decode_pool_
    friend struct PromptCacheTestPeer;
};

} // namespace cann_local_lm::engine
