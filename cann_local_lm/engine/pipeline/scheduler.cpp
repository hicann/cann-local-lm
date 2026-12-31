// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "pipeline/scheduler.h"

#include "core/component/dspark_speculator/dspark_speculator.h"
#include "core/component/mtp3_speculator/mtp3_speculator.h"
#include "core/component/text_embedding/text_embedding.h" // SR20260828001：FillInputs 接线
#include "infra/env_utils.h"
#include "infra/log.h"
#include "core/component/tokenizer/tokenizer.h"
#include "pipeline/ple_embedding_table.h"
#include "securec.h"
#include "utils/data_type_utils.h"
#include "utils/perf_timer.h" // NowUs/UsToMs：推理耗时观测（perf.* 协议见其头注释）

#include <algorithm>
#include <future>
#include <utility>

namespace cann_local_lm::engine {

Scheduler::Scheduler(ModelExecutor* prefill_executor, ModelExecutor* decode_executor, Preprocessor* preprocessor,
                     TextEmbedding* text_embedding, int max_batch_size)
    : prefill_executor_(prefill_executor),
      decode_executor_(decode_executor),
      preprocessor_(preprocessor),
      text_embedding_(text_embedding),
      max_batch_size_(max_batch_size > 0 ? max_batch_size : 1)
{
    decode_pool_.resize(max_batch_size_);
}

Scheduler::~Scheduler() = default;

void Scheduler::AttachSpeculator(ISpeculator* speculator, ModelExecutor* verify_executor) noexcept
{
    active_speculator_ = speculator;
    verify_executor_ = verify_executor;
    speculator_ = (speculator && speculator->Kind() == SpeculatorKind::DSpark) ?
                      static_cast<DSparkSpeculator*>(speculator) :
                      nullptr;
    mtp3_ = (speculator && speculator->Kind() == SpeculatorKind::Mtp3) ? static_cast<Mtp3Speculator*>(speculator) :
                                                                         nullptr;
}

void Scheduler::AttachPrefillBucket(ModelExecutor* executor, int rows)
{
    if (executor == nullptr || rows <= 0) {
        return;
    }
    for (auto& b : prefill_buckets_) {
        if (b.rows == rows) {
            b.executor = executor;
            return;
        }
    }
    prefill_buckets_.push_back(PrefillBucket{executor, rows});
    std::sort(prefill_buckets_.begin(), prefill_buckets_.end(),
              [](const PrefillBucket& a, const PrefillBucket& b) { return a.rows < b.rows; });
}

void Scheduler::ClearPrefillBuckets() noexcept { prefill_buckets_.clear(); }

void Scheduler::AttachPrefillSmall(ModelExecutor* prefill_small_executor, int small_rows)
{
    AttachPrefillBucket(prefill_small_executor, small_rows);
}

void Scheduler::AttachPrefillLarge(ModelExecutor* prefill_large_executor, int large_rows)
{
    AttachPrefillBucket(prefill_large_executor, large_rows);
}

std::shared_ptr<KvCachePool> Scheduler::ActivePool() const noexcept
{
    if (decode_executor_ && decode_executor_->Pool()) {
        return decode_executor_->Pool();
    }
    if (verify_executor_ && verify_executor_->Pool()) {
        return verify_executor_->Pool();
    }
    return prefill_executor_ ? prefill_executor_->Pool() : nullptr;
}

bool Scheduler::IsDecodeOrVerifyReady() const noexcept
{
    return (decode_executor_ && static_cast<bool>(*decode_executor_)) ||
           (verify_executor_ && static_cast<bool>(*verify_executor_)) ||
           (active_speculator_ != nullptr && active_speculator_->OwnsTargetDecode() && active_speculator_->IsActive());
}

void Scheduler::ReclaimAndFill_()
{
    auto pool = ActivePool();

    // Only the worker can retire a running request, after the previous output callback has returned.
    auto reclaim = [this, &pool](const auto& entry) {
        const auto& req = entry.req;
        if (!req) {
            return true;
        }
        const bool terminal = req->IsTerminal();
        if (!terminal && !req->canceled.load(std::memory_order_acquire)) {
            return false;
        }
        if (pool && req->kv_slot_actual >= 0) {
            static_cast<void>(pool->FreeKvSlot(req->kv_slot_actual));
        }
        if (!terminal) {
            CancelPrefetches();
            req->SetTerminal(RequestStatus::Canceled, FinishReason::Canceled);
        }
        return true;
    };
    prefill_queue_.erase(std::remove_if(prefill_queue_.begin(), prefill_queue_.end(), reclaim), prefill_queue_.end());
    pending_decode_.erase(std::remove_if(pending_decode_.begin(), pending_decode_.end(), reclaim),
                          pending_decode_.end());
    for (auto& slot : decode_pool_) {
        if (slot.active && reclaim(slot)) {
            slot = {};
        }
    }

    FillDecodeSlots();
}

void Scheduler::FillDecodeSlots()
{
    // 从 pending_decode 补位到空 slot
    for (auto& slot : decode_pool_) {
        if (slot.active) {
            continue;
        }
        if (pending_decode_.empty()) {
            break;
        }
        auto entry = std::move(pending_decode_.front());
        pending_decode_.pop_front();
        // 终态请求不入 decode 池（首 token 终止竞速防御，ut_pipeline_budget
        // U4 定案）：末块出口被 pipeline 侧预算闸/stop_token
        // 终结（SetTerminal Completed）后，请求从 pending_decode_ 取出时已
        // 终态——照旧入池会把终态覆写回 Decoding（下方 status.store），
        // 已完成请求续跑 decode 多采样越界 token。此处直接跳过即可：
        // 槽位/记账已由 pipeline 终态点（ClearActiveGenerate_）+ 本函数
        // 首段终态清理分支按各自职责收尾，无 KV 工位泄漏（kv_slot 在
        // prefill 已绑且 Completed 允许复用账面）。
        if (entry.req->status.load(std::memory_order_acquire) != RequestStatus::Decoding) {
            continue;
        }
        slot.id = entry.id;
        slot.req = std::move(entry.req);
        slot.kv_slot = entry.kv_slot;
        slot.active = true;
        // decode 阶段起点观测（首次入池写一次；重新入池的场景（decode 池
        // 逐出后再入）保持原起点——统计解码整体墙钟，不按入池分段）
        if (slot.req && slot.req->decode_start_us == 0) {
            slot.req->decode_start_us = NowUs();
        }
        slot.req->status.store(RequestStatus::Decoding, std::memory_order_release);
    }
}

Status Scheduler::Submit(std::vector<std::vector<TokenId>> prefill_chunks, std::shared_ptr<RequestImpl> req,
                         RequestId* out)
{
    if (!req || !out) {
        return Status::INVALID_ARGUMENT;
    }

    RequestId id;
    id.value = next_id_.fetch_add(1, std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> lk(mtx_);
        PrefillTask task;
        task.id = id;
        task.req = req;
        task.chunks = std::move(prefill_chunks);
        // 工位直用：预绑定工位随 task 入队，Step 的 kv_slot<0 检查直通
        // （不再 AllocKvSlot 清零）。
        if (req->kv_slot_prefilled >= 0) {
            task.kv_slot = req->kv_slot_prefilled;
        }
        req->status.store(RequestStatus::Queued, std::memory_order_release);
        prefill_queue_.push_back(std::move(task));
    }
    cv_.notify_one();
    *out = id;
    return Status::SUCCESS;
}

std::pair<ModelExecutor*, int> Scheduler::SelectPrefillBucket(std::size_t chunk_len) const
{
    ModelConfig mc;
    int base_rows = 0;
    if (prefill_executor_ && prefill_executor_->GetConfig(&mc).ok() && !mc.prefill_len.empty() &&
        mc.prefill_len[0] > 0) {
        base_rows = mc.prefill_len[0];
    }
    if (base_rows <= 0 && prefill_executor_) {
        base_rows = prefill_executor_->SeqLen();
    }
    ModelExecutor* best_exec = nullptr;
    int best_rows = 0;
    auto consider = [chunk_len, &best_exec, &best_rows](ModelExecutor* exec, int rows) {
        if (exec == nullptr || !static_cast<bool>(*exec)) {
            return;
        }
        const int eff_rows = (rows > 0) ? rows : exec->SeqLen();
        if (eff_rows <= 0 || static_cast<std::size_t>(eff_rows) < chunk_len) {
            return;
        }
        if (best_exec == nullptr || eff_rows < best_rows) {
            best_exec = exec;
            best_rows = eff_rows;
        }
    };
    consider(prefill_executor_, base_rows);
    for (const auto& bucket : prefill_buckets_) {
        consider(bucket.executor, bucket.rows);
    }
    if (best_exec != nullptr) {
        return {best_exec, best_rows};
    }
    return {prefill_executor_, base_rows};
}

namespace {

std::shared_ptr<ITensorBuffer> FindPleInputBuffer(const ModelExecutor* exec) noexcept
{
    if (exec == nullptr) {
        return nullptr;
    }
    const auto& idx = exec->InputNameIndex();
    const auto it = idx.find("ple_embedding");
    if (it == idx.end() || it->second >= exec->InputTensors().size()) {
        return nullptr;
    }
    return exec->InputTensors()[it->second];
}

std::shared_ptr<ITensorBuffer> FindNonAliasedNextPleBuffer(const std::shared_ptr<ITensorBuffer>& cur_ple_buf,
                                                           const ModelExecutor* cur_exec,
                                                           const ModelExecutor* next_exec) noexcept
{
    if (next_exec == nullptr || next_exec == cur_exec) {
        return nullptr;
    }
    const auto cand = FindPleInputBuffer(next_exec);
    if (cand == nullptr || hiai::TensorsShareBacking(cur_ple_buf, cand)) {
        return nullptr;
    }
    return cand;
}

} // namespace

Status Scheduler::FillPleInput(const FillPleInputArgs& args)
{
    if (args.exec == nullptr || args.ids == nullptr || args.count == 0u) {
        return Status::SUCCESS;
    }
    const auto cur_ple_buf = FindPleInputBuffer(args.exec);
    if (cur_ple_buf == nullptr) {
        return Status::SUCCESS;
    }
    if (ple_table_ == nullptr) {
        ple_table_ = std::make_unique<PleEmbeddingTable>();
        if (!model_dir_.empty()) {
            ple_table_->SetModelDir(model_dir_);
        }
    }
    if (args.reset_table) {
        ple_table_->Reset();
    }
    std::shared_ptr<ITensorBuffer> next_ple_tensor;
    if (args.next_ids != nullptr && args.next_count > 0u) {
        next_ple_tensor = FindNonAliasedNextPleBuffer(cur_ple_buf, args.exec, args.next_direct_exec);
    }
    const bool live_row_guarded = args.exec->SkipMask() && args.exec->InputNameIndex().count("output_pos") > 0u;
    const std::int64_t ple_t0 = args.is_prefill ? NowUs() : 0;
    const PleFillOptions fill_opts{args.next_ids, args.next_count, !live_row_guarded, next_ple_tensor};
    const Status ple_st = ple_table_->FillPleEmbedding(args.ids, args.count, cur_ple_buf, fill_opts);
    if (args.is_prefill) {
        CANN_LLM_LOGI("perf.ple.prefill: tokens=%zu elapsed=%.3f ms", args.count, UsToMs(NowUs() - ple_t0));
    }
    return ple_st;
}

Status Scheduler::PreparePrefillTask(PrefillTask& task, StepOutput* out)
{
    // 空块守卫（DTS202610220945 Fix B）：空 chunks = 无任何可前向输入，
    // 无 logits 可产出，请求无法推进——空 prompt / 上游回归可达（Fix A 后
    // 命中路径恒 ≥1 真实块，本守卫为防御纵深）。镜像 not-ready 终态模式
    // （本函数尾部分支：Failed + R10 回退 + 出队 + FAILURE）。
    // 不调 FreeKvSlot：kv_slot == -1 = 尚未分配无事可释放；预绑定工位
    // （kv_slot_prefilled ≥ 0）归缓存绑定所有——Free 会置 active=false，
    // 回退闭包只恢复记账不恢复 active，留下被下次 AllocKvSlot 复用清账
    // 的脏窗口（本 PR 不引入该窗口）。
    if (task.chunks.empty()) {
        CANN_LLM_LOGE("pipeline.step: empty prefill chunks (req=%llu), "
                      "request marked failed",
                      static_cast<unsigned long long>(task.id.value));
        auto req = std::move(task.req);
        prefill_queue_.pop_front();
        req->SetTerminal(RequestStatus::Failed, FinishReason::Error);
        return Status::FAILURE;
    }

    if (task.next_chunk > 0) {
        return Status::SUCCESS;
    }
    auto pool = prefill_executor_->Pool();
    const bool reuse = task.kv_slot >= 0;
    Status reserved = Status::FAILURE;
    if (pool) {
        reserved = reuse ? pool->ResumeSlot(task.kv_slot, task.req->reusable_len) : pool->AllocKvSlot(&task.kv_slot);
    }
    if (!reserved.ok()) {
        CANN_LLM_LOGE("pipeline.step: failed to reserve KV slot");
        FailPrefillTask(task, out);
        return Status::FAILURE;
    }
    task.req->kv_slot_actual = task.kv_slot;
    if (!reuse) {
        if (!task.req->history_snapshot.empty()) {
            pool->ResetLedgerOnSlot(task.kv_slot);
        }
        // A failed reset must not leak recurrent state into a new sequence.
        if (auto sp = prefill_executor_->StatePool(); sp && !sp->ResetLane(task.kv_slot).ok()) {
            FailPrefillTask(task, out);
            return Status::FAILURE;
        }
        if (ple_table_) {
            ple_table_->Reset();
        }
    }

    return Status::SUCCESS;
}

Status Scheduler::PreparePrefillInputs(ModelExecutor& exec, int graph_rows, const PrefillTask& task,
                                       const std::vector<TokenId>& chunk, ForwardOptions& opts)
{
    if (const auto status = FillPrefillInputs(exec, chunk, graph_rows); !status.ok()) {
        CANN_LLM_LOGE("pipeline.step: prefill FillInputs failed (st=%d), request marked failed", status.code);
        return status;
    }
    if (!task.req->modality_rows.positions.empty()) {
        if (const auto status = ApplyModalityRows(exec, task, opts); !status.ok()) {
            CANN_LLM_LOGE("pipeline.step: prefill ApplyModalityRows failed (st=%d), request failed", status.code);
            return status;
        }
    }
    return Status::SUCCESS;
}

namespace {

void ZeroTensorTailRows(const std::shared_ptr<ITensorBuffer>& slot, std::size_t live_rows, std::size_t graph_rows)
{
    if (!slot || !slot->GetData() || live_rows >= graph_rows || graph_rows == 0) {
        return;
    }
    const auto& desc = slot->GetTensorDesc();
    const std::size_t elem_bytes = DataTypeElemSize(desc.dataType);
    std::size_t row_bytes = 0;
    if (elem_bytes > 0 && !desc.dims.empty()) {
        std::size_t total_elems = 1;
        bool valid = true;
        for (int32_t d : desc.dims) {
            if (d <= 0) {
                valid = false;
                break;
            }
            total_elems *= static_cast<std::size_t>(d);
        }
        if (valid && (total_elems % graph_rows) == 0) {
            row_bytes = (total_elems / graph_rows) * elem_bytes;
        }
    }
    if (row_bytes == 0 && (slot->GetSize() % graph_rows) == 0) {
        row_bytes = slot->GetSize() / graph_rows;
    }
    const std::size_t live_bytes = live_rows * row_bytes;
    const std::size_t pad_bytes = (graph_rows - live_rows) * row_bytes;
    if (row_bytes > 0 && pad_bytes > 0 && live_bytes <= slot->GetSize() && pad_bytes <= slot->GetSize() - live_bytes) {
        auto* dst = static_cast<uint8_t*>(slot->GetData());
        static_cast<void>(memset_s(dst + live_bytes, slot->GetSize() - live_bytes, 0, pad_bytes));
    }
}

int ResolvePrefillGraphRows(const ModelExecutor& exec, const ModelConfig* mc, int graph_rows)
{
    if (graph_rows <= 0) {
        graph_rows = exec.SeqLen();
    }
    if (mc != nullptr && graph_rows <= 0 && !mc->prefill_len.empty() && mc->prefill_len[0] > 0) {
        graph_rows = mc->prefill_len[0];
    }
    return graph_rows;
}

bool IsTrailingPrefillProfile(const ModelConfig* mc)
{
    if (mc == nullptr) {
        return false;
    }
    auto prefill_profile = mc->graph_execution.profiles.find(mc->graph_role);
    if (prefill_profile == mc->graph_execution.profiles.end()) {
        prefill_profile = mc->graph_execution.profiles.find("prefill");
    }
    return prefill_profile != mc->graph_execution.profiles.end() && prefill_profile->second.trailing_tokens;
}

std::vector<TokenId> BuildPaddedPrefillIds(const std::vector<TokenId>& chunk, std::size_t graph_rows, TokenId pad,
                                           bool trailing)
{
    std::vector<TokenId> fill_ids;
    fill_ids.reserve(graph_rows);
    if (trailing) {
        fill_ids.assign(graph_rows - chunk.size(), pad);
        fill_ids.insert(fill_ids.end(), chunk.begin(), chunk.end());
    } else {
        fill_ids.assign(chunk.begin(), chunk.end());
        fill_ids.resize(graph_rows, pad);
    }
    return fill_ids;
}

void ZeroPrefillEmbedTailSlots(ModelExecutor& exec, std::size_t chunk_len, std::size_t urows)
{
    const auto& name_idx = exec.InputNameIndex();
    const auto& inputs = exec.InputTensors();
    auto zero_slot = [&name_idx, &inputs, chunk_len, urows](auto it) {
        if (it != name_idx.end() && it->second < inputs.size()) {
            ZeroTensorTailRows(inputs[it->second], chunk_len, urows);
        }
    };
    zero_slot(FindEmbedSlot(name_idx));
    zero_slot(FindEmbedScaleSlot(name_idx));
    zero_slot(name_idx.find(kTokenIdentitySlotName));
    zero_slot(FindIdentityScaleSlot(name_idx));
}

} // namespace

Status Scheduler::FillPrefillInputs(ModelExecutor& exec, const std::vector<TokenId>& chunk, int graph_rows)
{
    const size_t chunk_len = chunk.size();
    if (text_embedding_ == nullptr || chunk.empty()) {
        return Status::SUCCESS;
    }
    const ModelConfig* mc = exec.Config();
    graph_rows = ResolvePrefillGraphRows(exec, mc, graph_rows);
    const bool trailing = IsTrailingPrefillProfile(mc);
    const EmbeddingPath embed_path = text_embedding_->Loaded() ? EmbeddingPath::Embedding : EmbeddingPath::TokenId;
    if (graph_rows > static_cast<int>(chunk_len) && (trailing || embed_path == EmbeddingPath::TokenId)) {
        const TokenId pad = static_cast<TokenId>(mc != nullptr ? mc->pad_token_id : 0);
        const auto fill_ids = BuildPaddedPrefillIds(chunk, static_cast<std::size_t>(graph_rows), pad, trailing);
        return text_embedding_->FillInputs(exec.InputTensors(), exec.InputNameIndex(), embed_path, fill_ids.data(),
                                           fill_ids.size());
    }
    const Status st = text_embedding_->FillInputs(exec.InputTensors(), exec.InputNameIndex(), embed_path, chunk.data(),
                                                  chunk_len);
    if (!st.ok()) {
        return st;
    }
    const bool live_row_guarded = exec.SkipMask() && exec.InputNameIndex().count("output_pos") > 0;
    if (embed_path == EmbeddingPath::Embedding && !trailing && !live_row_guarded &&
        graph_rows > static_cast<int>(chunk_len)) {
        ZeroPrefillEmbedTailSlots(exec, chunk_len, static_cast<std::size_t>(graph_rows));
    }
    return Status::SUCCESS;
}

void Scheduler::AdvancePrefill(PrefillTask& task, StepOutput* out)
{
    auto req = task.req;
    ++task.next_chunk;

    // chunk 耗尽 → task 出 prefill 队列，req 入 pending_decode（携带 kv_slot）
    if (task.next_chunk >= task.chunks.size()) {
        // prefill 整体完成观测（自首块起点累计，含批间调度等待；
        // 须在 pop_front 之前——pop 后 task 引用失效）。
        // 吞吐分子 = 本轮实际前向 tokens（全量 − 命中复用段，与切块
        // 区间 [reusable, len) 同口径；命中复用段不计入）
        const double prefill_ms = UsToMs(NowUs() - task.first_chunk_start_us);
        const std::size_t prefill_fed = req->prompt_ids.size() - req->reusable_len;
        CANN_LLM_LOGI("perf.prefill.total: req=%llu chunks=%zu input_tokens=%zu "
                      "reusable=%zu elapsed=%.3f ms speed=%.1f tokens/s",
                      static_cast<unsigned long long>(task.id.value), task.chunks.size(), req->prompt_ids.size(),
                      req->reusable_len, prefill_ms, prefill_ms > 0.0 ? prefill_fed * 1000.0 / prefill_ms : 0.0);
        const RequestId req_id = task.id;
        const SlotId kv = task.kv_slot;
        prefill_queue_.pop_front();
        req->status.store(RequestStatus::Decoding, std::memory_order_release);
        pending_decode_.push_back({req_id, req, kv});
        // 末块完成点旗（采样/记账唯一点）：中间块出口不进本分支，
        // 恒 false——pipeline RunLoop 依此跳过采样与台账记账。
        out->is_prefill_last = true;
    }
}

void Scheduler::CancelPrefetches() noexcept
{
    if (text_embedding_ != nullptr) {
        text_embedding_->CancelPrefetch();
    }
    if (ple_table_ != nullptr) {
        ple_table_->CancelPrefetch();
    }
}

void Scheduler::FailPrefillTask(const PrefillTask& task, StepOutput* out, ModelExecutor* exec)
{
    CancelPrefetches();
    auto req = task.req;
    const SlotId kv = req->kv_slot_actual;
    ModelExecutor* owner = exec ? exec : prefill_executor_;
    auto pool = owner ? owner->Pool() : nullptr;
    if (pool && kv >= 0) {
        static_cast<void>(pool->FreeKvSlot(kv));
    }
    // R10 回退载体：失败请求照填 out->slots（同上）
    out->slots = {req};
    prefill_queue_.pop_front();
    if (!req->linear_cache) {
        req->SetTerminal(RequestStatus::Failed, FinishReason::Error);
    }
}

Status Scheduler::ApplyModalityRows(ModelExecutor& exec, const PrefillTask& task, ForwardOptions& opts)
{
    const auto& req = task.req;
    const auto chunk_len = opts.chunk_len;
    std::size_t begin = req->reusable_len;
    for (std::size_t i = 0; i < task.next_chunk; ++i) {
        begin += task.chunks[i].size();
    }
    const auto& inputs = exec.InputTensors();
    const auto& index = exec.InputNameIndex();
    const auto embedding = FindEmbedSlot(index);
    ModelConfig model;
    if (embedding == index.end() || !exec.GetConfig(&model).ok() || model.hidden_size <= 0 ||
        embedding->second >= inputs.size() || !inputs[embedding->second] || !inputs[embedding->second]->GetData() ||
        inputs[embedding->second]->GetTensorDesc().dataType != DataType::FLOAT16) {
        return Status::INVALID_ARGUMENT;
    }
    const auto& input = inputs[embedding->second];
    if (!req->modality_rows.Apply(input->GetData(), input->GetSize(), static_cast<std::size_t>(model.hidden_size),
                                  begin, chunk_len)) {
        return Status::INVALID_ARGUMENT;
    }
    input->SetCacheStatus(0u);
    if (!req->modality_rows.rotary_positions.empty()) {
        if (begin > req->modality_rows.rotary_positions.size() ||
            chunk_len > req->modality_rows.rotary_positions.size() - begin) {
            return Status::INVALID_ARGUMENT;
        }
        opts.rotary_positions = req->modality_rows.rotary_positions.data() + begin;
    }
    return Status::SUCCESS;
}

void Scheduler::AttachQwen4MRoPEPrefillOpts_(const PrefillTask& task, std::size_t chunk_begin,
                                             ForwardOptions& opts) const noexcept
{
    const auto& req = task.req;
    opts.rotary_table = rotary_table_;
    opts.on_demand_rope = on_demand_rope_;
    opts.rotary_max_pos = rotary_max_pos_;
    if (!req) {
        return;
    }
    opts.mrope_section = req->mrope_section;
    if (!req->has_qwen4_mrope) {
        return;
    }
    opts.has_mrope_delta = true;
    opts.mrope_prev_delta = req->mrope_prev_delta;
    opts.mrope_delta = req->mrope_delta;
    const auto& pos_t = req->qwen4_mrope.pos_t;
    const auto& pos_h = req->qwen4_mrope.pos_h;
    const auto& pos_w = req->qwen4_mrope.pos_w;
    if (!pos_t.empty() && pos_h.size() == pos_t.size() && pos_w.size() == pos_t.size()) {
        opts.mrope_full_pos_t = pos_t.data();
        opts.mrope_full_pos_h = pos_h.data();
        opts.mrope_full_pos_w = pos_w.data();
        opts.mrope_full_pos_base = req->qwen4_mrope_base;
        opts.mrope_full_pos_len = pos_t.size();
        if (chunk_begin >= req->qwen4_mrope_base) {
            const std::size_t off = chunk_begin - req->qwen4_mrope_base;
            if (off <= pos_t.size() && opts.chunk_len <= pos_t.size() - off) {
                opts.mrope_pos_t = pos_t.data() + off;
                opts.mrope_pos_h = pos_h.data() + off;
                opts.mrope_pos_w = pos_w.data() + off;
            }
        }
    }
}

void Scheduler::AttachQwen4MRoPEDecodeOpts_(const std::vector<std::shared_ptr<RequestImpl>>& active_reqs,
                                            ForwardOptions& opts) const noexcept
{
    opts.rotary_table = rotary_table_;
    opts.on_demand_rope = on_demand_rope_;
    opts.rotary_max_pos = rotary_max_pos_;
    if (active_reqs.empty() || !active_reqs.front()) {
        return;
    }
    const auto& req = active_reqs.front();
    opts.mrope_section = req->mrope_section;
    if (req->has_qwen4_mrope) {
        opts.has_mrope_delta = true;
        opts.mrope_prev_delta = req->mrope_delta;
        opts.mrope_delta = req->mrope_delta;
    }
}

Status Scheduler::FillPrefillChunkPle_(ModelExecutor* exec, const PrefillTask& task, const std::vector<TokenId>& chunk)
{
    if (chunk.empty()) {
        return Status::SUCCESS;
    }
    const TokenId* next_ids = nullptr;
    std::size_t next_count = 0;
    ModelExecutor* next_exec = nullptr;
    if (task.next_chunk + 1 < task.chunks.size() && !task.chunks[task.next_chunk + 1].empty()) {
        next_ids = task.chunks[task.next_chunk + 1].data();
        next_count = task.chunks[task.next_chunk + 1].size();
        const bool use_buckets = task.req->modality_rows.positions.empty() ||
                                 (task.req->has_qwen4_mrope && !task.req->linear_cache);
        next_exec = use_buckets ? SelectPrefillBucket(next_count).first : prefill_executor_;
    }
    const bool reset_ple = task.next_chunk == 0 && task.req->reusable_len == 0;
    const auto cur_ple_buf = FindPleInputBuffer(exec);
    ModelExecutor* next_direct = (FindNonAliasedNextPleBuffer(cur_ple_buf, exec, next_exec) != nullptr) ? next_exec :
                                                                                                          nullptr;
    return FillPleInput({exec, chunk.data(), chunk.size(), next_ids, next_count, reset_ple, true, next_direct});
}

Status Scheduler::PreparePrefillChunk_(ModelExecutor* exec, int graph_rows, const PrefillTask& task,
                                       ForwardOptions& opts)
{
    const auto& chunk = task.chunks[task.next_chunk];
    const bool has_ple = exec->InputNameIndex().find("ple_embedding") != exec->InputNameIndex().end();
    const bool overlap = !chunk.empty() && chunk.size() >= 64 && task.req->modality_rows.positions.empty() &&
                         text_embedding_ != nullptr && text_embedding_->Loaded() && has_ple;
    if (overlap) {
        auto embed_fut = std::async(std::launch::async, [this, exec, graph_rows, &chunk]() {
            return FillPrefillInputs(*exec, chunk, graph_rows);
        });
        const Status ple_st = FillPrefillChunkPle_(exec, task, chunk);
        const Status embed_st = embed_fut.get();
        if (!embed_st.ok()) {
            CANN_LLM_LOGE("pipeline.step: prefill FillInputs failed (st=%d), request marked failed", embed_st.code);
            return embed_st;
        }
        if (!ple_st.ok()) {
            CANN_LLM_LOGE("pipeline.step: prefill FillPleEmbedding failed (st=%d)", ple_st.code);
            return ple_st;
        }
        return Status::SUCCESS;
    }
    if (const auto status = PreparePrefillInputs(*exec, graph_rows, task, chunk, opts); !status.ok()) {
        return status;
    }
    const Status ple_st = FillPrefillChunkPle_(exec, task, chunk);
    if (!ple_st.ok()) {
        CANN_LLM_LOGE("pipeline.step: prefill FillPleEmbedding failed (st=%d)", ple_st.code);
    }
    return ple_st;
}

Status Scheduler::NotifySpeculatorPrefillChunk_(ModelExecutor* exec, const PrefillTask& task, std::size_t kv_before,
                                                StepOutput* out)
{
    if (!active_speculator_ || !active_speculator_->IsActive()) {
        return Status::SUCCESS;
    }
    const auto& chunk = task.chunks[task.next_chunk];
    SpeculatorPrefillChunkArgs chunk_args;
    chunk_args.exec = exec;
    chunk_args.kv_slot = task.kv_slot;
    chunk_args.chunk_tokens = &chunk;
    chunk_args.chunk_len = chunk.size();
    chunk_args.kv_before_chunk = kv_before;
    chunk_args.text_embedding = text_embedding_;
    chunk_args.embed_path = (text_embedding_ && text_embedding_->Loaded()) ? EmbeddingPath::Embedding :
                                                                             EmbeddingPath::TokenId;
    chunk_args.sampling_params = &task.req->sampling_params;
    chunk_args.prompt_len = task.req->prompt_ids.size();
    chunk_args.has_multimodal = !task.req->modality_rows.positions.empty();
    if (task.req->has_qwen4_mrope) {
        chunk_args.mrope_prev_delta = task.req->mrope_prev_delta;
        chunk_args.mrope_delta = task.req->mrope_delta;
        chunk_args.mrope_section = task.req->mrope_section;
        const auto& pos_t = task.req->qwen4_mrope.pos_t;
        if (!pos_t.empty() && task.req->qwen4_mrope.pos_h.size() == pos_t.size() &&
            task.req->qwen4_mrope.pos_w.size() == pos_t.size()) {
            chunk_args.mrope_full_pos_t = pos_t.data();
            chunk_args.mrope_full_pos_h = task.req->qwen4_mrope.pos_h.data();
            chunk_args.mrope_full_pos_w = task.req->qwen4_mrope.pos_w.data();
            chunk_args.mrope_full_pos_base = task.req->qwen4_mrope_base;
            chunk_args.mrope_full_pos_len = pos_t.size();
        }
    }
    const char* defer = GetEnvWithFallback("CANN_LM_DEFER_MTP_PREFILL");
    if (mtp3_ && active_speculator_ == mtp3_ && task.req->callback && task.next_chunk + 1 == task.chunks.size() &&
        defer != nullptr && defer[0] == '1' && defer[1] == '\0') {
        // AdvancePrefill releases the task. Own the tokens and req until the worker finishes the draft.
        out->finish_mtp_prefill = [draft = mtp3_, chunk_args, tokens = chunk, req = task.req]() mutable {
            (void)req;
            chunk_args.chunk_tokens = &tokens;
            return draft->OnPrefillChunk(chunk_args);
        };
        return Status::SUCCESS;
    }
    const Status spec_st = active_speculator_->OnPrefillChunk(chunk_args);
    if (!spec_st.ok()) {
        CANN_LLM_LOGE("pipeline.step: speculator OnPrefillChunk failed (st=%d), request marked failed", spec_st.code);
    }
    return spec_st;
}

std::size_t Scheduler::ComputePrefillChunkBegin_(const PrefillTask& task) noexcept
{
    std::size_t chunk_begin = task.req->reusable_len;
    for (std::size_t ci = 0; ci < task.next_chunk; ++ci) {
        chunk_begin += task.chunks[ci].size();
    }
    return chunk_begin;
}

std::pair<ModelExecutor*, int> Scheduler::ResolvePrefillExecutor_(const RequestImpl& req, std::size_t chunk_len) const
{
    const bool use_buckets = req.modality_rows.positions.empty() || (req.has_qwen4_mrope && !req.linear_cache);
    if (use_buckets) {
        return SelectPrefillBucket(chunk_len);
    }
    return {prefill_executor_, prefill_executor_ != nullptr ? prefill_executor_->SeqLen() : 0};
}

void Scheduler::StartNextChunkEmbeddingPrefetch_(ModelExecutor* active_prefill, const PrefillTask& task,
                                                 bool plain_text)
{
    if (text_embedding_ == nullptr || !text_embedding_->Loaded()) {
        return;
    }
    if (!plain_text || task.next_chunk + 1 >= task.chunks.size() || task.chunks[task.next_chunk + 1].empty()) {
        text_embedding_->ReleasePrefetchBuffer();
        return;
    }
    const auto& next_chunk = task.chunks[task.next_chunk + 1];
    ModelExecutor* next_exec = SelectPrefillBucket(next_chunk.size()).first;
    ModelExecutor* next_direct_exec = (next_exec != nullptr && next_exec != active_prefill) ? next_exec : nullptr;
    std::shared_ptr<ITensorBuffer> cur_emb_buf;
    DataType emb_dt = DataType::FLOAT16;
    const auto cur_emb_it = FindEmbedSlot(active_prefill->InputNameIndex());
    if (cur_emb_it != active_prefill->InputNameIndex().end() &&
        cur_emb_it->second < active_prefill->InputTensors().size() &&
        active_prefill->InputTensors()[cur_emb_it->second] != nullptr) {
        cur_emb_buf = active_prefill->InputTensors()[cur_emb_it->second];
        emb_dt = cur_emb_buf->GetTensorDesc().dataType;
    }
    std::shared_ptr<ITensorBuffer> next_direct_emb;
    if (next_direct_exec != nullptr) {
        const auto nxt_it = FindEmbedSlot(next_direct_exec->InputNameIndex());
        if (nxt_it != next_direct_exec->InputNameIndex().end() &&
            nxt_it->second < next_direct_exec->InputTensors().size()) {
            const auto& cand = next_direct_exec->InputTensors()[nxt_it->second];
            if (cand != nullptr && !hiai::TensorsShareBacking(cur_emb_buf, cand)) {
                next_direct_emb = cand;
            }
        }
    }
    text_embedding_->StartPrefetch(next_chunk.data(), next_chunk.size(), emb_dt, next_direct_emb);
}

void Scheduler::ReleaseOtherPrefillFeatureMaps_(const ModelExecutor* keep) noexcept
{
    if (prefill_executor_ != nullptr && prefill_executor_ != keep) {
        static_cast<void>(prefill_executor_->ReleaseFeatureMap());
    }
    for (const auto& bucket : prefill_buckets_) {
        if (bucket.executor != nullptr && bucket.executor != keep) {
            static_cast<void>(bucket.executor->ReleaseFeatureMap());
        }
    }
    if (active_speculator_ != nullptr) {
        active_speculator_->ReleasePrefillFeatureMap();
    }
}

void Scheduler::AdviseDropPrefillPageCache_(std::size_t chunk_len, bool is_last) const noexcept
{
    constexpr std::size_t kMidPrefillDropMinTokens = 2048u;
    if (!is_last && chunk_len < kMidPrefillDropMinTokens) {
        return;
    }
    if (text_embedding_ != nullptr) {
        text_embedding_->AdviseDropPageCache();
    }
    if (ple_table_ != nullptr) {
        ple_table_->AdviseDropPageCache();
    }
}

Status Scheduler::RunPrefillForward_(ModelExecutor* active_prefill, const PrefillTask& task, int32_t graph_rows,
                                     const ForwardOptions& opts, std::int64_t chunk_start)
{
    const auto& chunk = task.chunks[task.next_chunk];
    ReleaseOtherPrefillFeatureMaps_(active_prefill);
    task.req->kv_mutated.store(true, std::memory_order_release);
    if (const auto status = active_prefill->ForwardPrefill(opts); !status.ok()) {
        CANN_LLM_LOGE("pipeline.step: prefill forward failed (st=%d), request marked failed", status.code);
        return status;
    }
    CANN_LLM_LOGD("perf.prefill.chunk: req=%llu chunk=%zu/%zu chunk_len=%zu bucket_rows=%d elapsed=%.3f ms",
                  static_cast<unsigned long long>(task.id.value), task.next_chunk, task.chunks.size(), chunk.size(),
                  graph_rows > 0 ? graph_rows : active_prefill->SeqLen(), UsToMs(NowUs() - chunk_start));
    if (active_speculator_ != nullptr && active_speculator_->OwnsTargetDecode()) {
        static_cast<void>(active_prefill->ReleaseFeatureMap());
    }
    return Status::SUCCESS;
}

void Scheduler::PrepareSpeculatorBeforePrefill_(ModelExecutor* active_prefill, const PrefillTask& task,
                                                std::size_t kv_before, bool has_multimodal)
{
    if (active_speculator_ == nullptr || !active_speculator_->IsActive()) {
        return;
    }
    if (task.next_chunk == 0) {
        const SpeculatorPrefillBeginArgs begin_args{task.req->prompt_ids.size(), task.req->reusable_len, kv_before,
                                                    has_multimodal};
        active_speculator_->OnPrefillBegin(begin_args);
    }
    active_speculator_->PreparePrefillForward(active_prefill, task.chunks[task.next_chunk].size(), kv_before,
                                              has_multimodal);
}

Status Scheduler::StepPrefill(StepOutput* out)
{
    auto& task = prefill_queue_.front();
    if (task.req->linear_cache && task.req->canceled.load(std::memory_order_acquire)) {
        out->slots = {task.req};
        return Status::SUCCESS;
    }
    if (const auto status = PreparePrefillTask(task, out); !status.ok()) {
        return status;
    }
    auto req = task.req;
    const auto& chunk = task.chunks[task.next_chunk];
    if (task.next_chunk == 0 && task.first_chunk_start_us == 0) {
        task.first_chunk_start_us = NowUs();
    }
    const std::int64_t chunk_start = NowUs();
    ForwardOptions opts;
    opts.chunk_len = chunk.size();
    opts.slots = {task.kv_slot};
    const bool plain_text = req->modality_rows.positions.empty();
    const auto [active_prefill, graph_rows] = ResolvePrefillExecutor_(*req, chunk.size());
    if (const auto status = PreparePrefillChunk_(active_prefill, graph_rows, task, opts); !status.ok()) {
        FailPrefillTask(task, out, active_prefill);
        return status;
    }
    AdviseDropPrefillPageCache_(chunk.size(), false);
    AttachQwen4MRoPEPrefillOpts_(task, ComputePrefillChunkBegin_(task), opts);
    // Overlap next chunk's InFlash TextEmbedding pread + decode with this chunk's NPU ForwardPrefill.
    StartNextChunkEmbeddingPrefetch_(active_prefill, task, plain_text);
    const std::size_t kv_before = active_prefill->Pool() ? active_prefill->Pool()->TotalWritten(task.kv_slot) : 0;
    PrepareSpeculatorBeforePrefill_(active_prefill, task, kv_before, !plain_text);
    if (const auto status = RunPrefillForward_(active_prefill, task, graph_rows, opts, chunk_start); !status.ok()) {
        FailPrefillTask(task, out, active_prefill);
        return status;
    }
    if (const auto status = NotifySpeculatorPrefillChunk_(active_prefill, task, kv_before, out); !status.ok()) {
        FailPrefillTask(task, out, active_prefill);
        return status;
    }
    FinishPrefillStep(task, *active_prefill, out);
    return Status::SUCCESS;
}

void Scheduler::FinishPrefillStep(PrefillTask& task, ModelExecutor& executor, StepOutput* out)
{
    auto req = task.req;
    AdvancePrefill(task, out);
    if (out->is_prefill_last) {
        ReleaseOtherPrefillFeatureMaps_(nullptr);
        AdviseDropPrefillPageCache_(0u, true);
    }
    out->logits = executor.Logits();
    out->logits_shards = executor.LogitsShards();
    out->slots = {std::move(req)};
    out->is_prefill = true;
}

void Scheduler::CollectDecodeBatch(std::vector<TokenId>& batch_ids,
                                   std::vector<std::shared_ptr<RequestImpl>>& active_reqs, std::vector<SlotId>& slots)
{
    // 收集 active slot 的 last token（普通堆内存载体：token id 仅 host 侧
    // FillInputs 消费、不进 NPU，不占 ION——见 preprocessor_mem_use.md）
    for (auto& slot : decode_pool_) {
        if (!slot.active) {
            continue;
        }

        // 取上一步采样的 token 作为 decode 输入
        TokenId last_token = 0;
        if (!slot.req->token_ids.empty()) {
            last_token = slot.req->token_ids.back();
        }

        // PrepareDecodeStep 在本调用点恒成功（唯一失败面是 out 空指针，
        // 此处恒传栈上有效对象——其内无其他失败路径）
        std::vector<TokenId> input;
        static_cast<void>(preprocessor_->PrepareDecodeStep(last_token, &input));
        batch_ids.insert(batch_ids.end(), input.begin(), input.end());
        active_reqs.push_back(slot.req);
        slots.push_back(slot.kv_slot);
    }
}

void Scheduler::FillDecodeInputs(const std::vector<TokenId>& batch_ids, const KvCachePool* pool)
{
    if (text_embedding_ == nullptr || batch_ids.empty()) {
        return;
    }
    std::vector<TokenId> fill_ids = batch_ids;
    const ModelConfig* decode_mc = decode_executor_->Config();
    bool trailing_decode = false;
    if (decode_mc != nullptr) {
        const auto decode_profile = decode_mc->graph_execution.profiles.find("decode");
        trailing_decode = decode_profile != decode_mc->graph_execution.profiles.end() &&
                          decode_profile->second.trailing_tokens;
    }
    if (decode_mc != nullptr && trailing_decode && batch_ids.size() == 1) {
        const auto it = decode_executor_->InputNameIndex().find("input_embed");
        if (it != decode_executor_->InputNameIndex().end()) {
            const auto& t = decode_executor_->InputTensors()[it->second];
            const size_t row_bytes = static_cast<size_t>(decode_mc->hidden_size) * sizeof(uint16_t);
            if (t->GetTensorDesc().dataType == DataType::FLOAT16 && row_bytes > 0 && t->GetSize() % row_bytes == 0 &&
                t->GetSize() / row_bytes > 0) {
                fill_ids.assign(t->GetSize() / row_bytes - 1, static_cast<TokenId>(decode_mc->pad_token_id));
                fill_ids.push_back(batch_ids.front());
            }
        }
    }
    const int graph_batch = pool ? pool->max_batch_size() : static_cast<int>(fill_ids.size());
    if (graph_batch > static_cast<int>(fill_ids.size())) {
        fill_ids.resize(static_cast<std::size_t>(graph_batch), fill_ids.front());
    }
    const Status fill_status = text_embedding_->FillInputs(
        decode_executor_->InputTensors(), decode_executor_->InputNameIndex(),
        text_embedding_->Loaded() ? EmbeddingPath::Embedding : EmbeddingPath::TokenId, fill_ids.data(),
        static_cast<std::size_t>(fill_ids.size()));
    if (!fill_status.ok()) {
        CANN_LLM_LOGW("pipeline.step: decode FillInputs failed (st=%d), input_embed slot not filled", fill_status.code);
    }
}

namespace {

struct SpecDraftContext {
    TokenId last_token = 0;
    std::size_t kv_start = 0;
    TextEmbedding* text_embedding = nullptr;
};

const std::vector<TokenId>& UpdateNgramHistoryBuf(const DSparkSpeculator& speculator, RequestImpl& req)
{
    if (speculator.NgramN() <= 0) {
        req.ngram_history_buf.clear();
        return req.ngram_history_buf;
    }
    const std::size_t p_sz = req.prompt_ids.size();
    const std::size_t t_sz = req.token_ids.size();
    const std::size_t want = p_sz + t_sz;
    if (req.ngram_history_buf.size() < p_sz) {
        req.ngram_history_buf.clear();
        req.ngram_history_buf.reserve(want + 128U);
        req.ngram_history_buf.insert(req.ngram_history_buf.end(), req.prompt_ids.begin(), req.prompt_ids.end());
    }
    if (req.ngram_history_buf.size() > want) {
        req.ngram_history_buf.resize(p_sz);
    }
    if (req.ngram_history_buf.size() < want) {
        const std::size_t have_t = req.ngram_history_buf.size() - p_sz;
        req.ngram_history_buf.insert(req.ngram_history_buf.end(),
                                     req.token_ids.begin() + static_cast<std::ptrdiff_t>(have_t), req.token_ids.end());
    }
    return req.ngram_history_buf;
}

bool ProposeSpecDrafts(DSparkSpeculator& speculator, RequestImpl& req, const SpecDraftContext& ctx,
                       std::vector<TokenId>* drafts)
{
    const std::vector<TokenId>& history = UpdateNgramHistoryBuf(speculator, req);
    if (req.neural_draft_throttled) {
        const int max_drafts = std::max(speculator.DraftCount(), speculator.VerifyLen() - 1);
        const int min_order = std::max(speculator.NgramN(), (history.size() > 1024U) ? 4 : 3);
        if (speculator.NgramN() > 0 && max_drafts > 0 &&
            DSparkSpeculator::LookupNgramDrafts(history, min_order, max_drafts, drafts) && drafts->size() >= 3U) {
            drafts->resize(static_cast<std::size_t>(max_drafts), drafts->back());
            if (speculator.ProfileEnabled()) {
                speculator.MutableProfileStats().ngram_hits += 1;
            }
        } else {
            drafts->clear();
        }
        return !drafts->empty();
    }
    const Status pst = speculator.ProposeDrafts(static_cast<int>(ctx.kv_start), ctx.last_token, history,
                                                ctx.text_embedding, drafts);
    return pst.ok() && !drafts->empty();
}

bool FillAndForwardChainVerify(ModelExecutor& verify_exec, TextEmbedding* text_emb, DSparkSpeculator& speculator,
                               const std::vector<TokenId>& verify_ids, SlotId kv_slot)
{
    if (text_emb != nullptr && !text_emb
                                    ->FillInputs(verify_exec.InputTensors(), verify_exec.InputNameIndex(),
                                                 text_emb->Loaded() ? EmbeddingPath::Embedding : EmbeddingPath::TokenId,
                                                 verify_ids.data(), verify_ids.size())
                                    .ok()) {
        return false;
    }
    ForwardOptions vopts;
    vopts.chunk_len = verify_ids.size();
    vopts.slots = {kv_slot};
    vopts.verify_mode = true;
    const std::int64_t vt0 = speculator.ProfileEnabled() ? NowUs() : 0;
    const Status vst = verify_exec.Forward(vopts);
    if (speculator.ProfileEnabled()) {
        speculator.MutableProfileStats().verify_ms += UsToMs(NowUs() - vt0);
    }
    if (!vst.ok()) {
        CANN_LLM_LOGW("pipeline.step: verify forward failed (st=%d), fallback S=1 decode", vst.code);
        return false;
    }
    return true;
}

void PopulateTreeStepOutput(ModelExecutor& verify_executor, DSparkSpeculator& speculator,
                            std::vector<std::shared_ptr<RequestImpl>>&& active_reqs, const DSparkTreePlan& plan,
                            StepOutput* out)
{
    out->logits = verify_executor.Logits();
    out->logits_shards = verify_executor.LogitsShards();
    out->slots = std::move(active_reqs);
    out->is_prefill = false;
    out->is_speculative = true;
    out->is_tree = true;
    out->used_neural_draft = speculator.LastStepUsedNeuralDraft();
    out->spec_tree_plan = plan;
}

} // namespace

bool Scheduler::PrepareVerifyInputs(TokenId anchor, SlotId slot, const std::vector<TokenId>& drafts,
                                    ForwardOptions& opts)
{
    std::vector<TokenId> verify_ids;
    verify_ids.reserve(1 + drafts.size());
    verify_ids.push_back(anchor);
    verify_ids.insert(verify_ids.end(), drafts.begin(), drafts.end());
    if (text_embedding_ != nullptr &&
        !text_embedding_
             ->FillInputs(verify_executor_->InputTensors(), verify_executor_->InputNameIndex(),
                          text_embedding_->Loaded() ? EmbeddingPath::Embedding : EmbeddingPath::TokenId,
                          verify_ids.data(), verify_ids.size())
             .ok()) {
        return false;
    }
    opts.chunk_len = verify_ids.size();
    opts.slots = {slot};
    opts.verify_mode = true;
    return true;
}

bool Scheduler::TryStepTreeSpeculative(TokenId anchor, std::vector<std::shared_ptr<RequestImpl>>& active_reqs,
                                       SlotId kv_slot, std::size_t kv_start, StepOutput* out)
{
    auto& req = active_reqs[0];
    if (!speculator_->CanUseTreeWithExecutor(*verify_executor_)) {
        return false;
    }
    const std::vector<TokenId>& history = UpdateNgramHistoryBuf(*speculator_, *req);
    const int target_nodes = (verify_executor_->SeqLen() >= 2) ? verify_executor_->SeqLen() : speculator_->VerifyLen();
    const DSparkSpeculator::TreeProposeArgs pargs{
        static_cast<int>(kv_start), anchor, &history, text_embedding_, target_nodes, req->neural_draft_throttled,
        req->token_ids.size()};
    DSparkTreePlan plan;
    if (!speculator_->ProposeTreeStep(pargs, &plan).ok() || plan.num_nodes < 2) {
        return false;
    }
    const auto n_nodes = static_cast<std::size_t>(plan.num_nodes);
    if (text_embedding_ != nullptr &&
        !text_embedding_
             ->FillInputs(verify_executor_->InputTensors(), verify_executor_->InputNameIndex(),
                          text_embedding_->Loaded() ? EmbeddingPath::Embedding : EmbeddingPath::TokenId,
                          plan.tokens.data(), n_nodes)
             .ok()) {
        return false;
    }
    ForwardOptions vopts;
    vopts.chunk_len = n_nodes;
    vopts.slots = {kv_slot};
    vopts.verify_mode = true;
    vopts.tree_parents.assign(plan.parent.begin(), plan.parent.begin() + plan.num_nodes);
    vopts.tree_depths.assign(plan.depth.begin(), plan.depth.begin() + plan.num_nodes);
    const std::int64_t vt0 = speculator_->ProfileEnabled() ? NowUs() : 0;
    const Status vst = verify_executor_->Forward(vopts);
    if (speculator_->ProfileEnabled()) {
        speculator_->MutableProfileStats().verify_ms += UsToMs(NowUs() - vt0);
    }
    if (!vst.ok()) {
        CANN_LLM_LOGW("pipeline.step: tree verify forward failed (st=%d), fallback chain/S=1", vst.code);
        return false;
    }
    PopulateTreeStepOutput(*verify_executor_, *speculator_, std::move(active_reqs), plan, out);
    out->spec_kv_slot = kv_slot;
    out->spec_kv_start = kv_start;
    return true;
}

bool Scheduler::TryStepSpeculative(const std::vector<TokenId>& batch_ids,
                                   std::vector<std::shared_ptr<RequestImpl>>& active_reqs,
                                   const std::vector<SlotId>& slots, StepOutput* out)
{
    if (active_reqs.size() != 1 || verify_executor_ == nullptr || !static_cast<bool>(*verify_executor_) ||
        speculator_ == nullptr || !active_reqs[0]->modality_rows.positions.empty() ||
        !speculator_->ShouldUseSpeculative(active_reqs[0]->prompt_ids.size(), active_reqs[0]->sampling_params)) {
        return false;
    }
    const SlotId kv_slot = slots[0];
    auto pool = ActivePool();
    const std::size_t kv_start = pool ? pool->TotalWritten(kv_slot) : 0;
    if (TryStepTreeSpeculative(batch_ids[0], active_reqs, kv_slot, kv_start, out)) {
        return true;
    }
    if (active_reqs[0]->neural_draft_throttled && speculator_->CanUseTreeWithExecutor(*verify_executor_)) {
        return false;
    }
    std::vector<TokenId> drafts;
    const SpecDraftContext draft_ctx{batch_ids[0], kv_start, text_embedding_};
    if (!ProposeSpecDrafts(*speculator_, *active_reqs[0], draft_ctx, &drafts)) {
        return false;
    }
    std::vector<TokenId> verify_ids;
    verify_ids.reserve(1 + drafts.size());
    verify_ids.push_back(batch_ids[0]);
    verify_ids.insert(verify_ids.end(), drafts.begin(), drafts.end());
    if (!FillAndForwardChainVerify(*verify_executor_, text_embedding_, *speculator_, verify_ids, kv_slot)) {
        return false;
    }
    out->logits = verify_executor_->Logits();
    out->logits_shards = verify_executor_->LogitsShards();
    out->slots = std::move(active_reqs);
    out->is_prefill = false;
    out->is_speculative = true;
    out->is_tree = false;
    out->used_neural_draft = !out->slots[0]->neural_draft_throttled && !speculator_->DraftKvNeuralBlocked();
    out->spec_drafts = std::move(drafts);
    out->spec_kv_slot = kv_slot;
    out->spec_kv_start = kv_start;
    return true;
}

Status Scheduler::StepSingleTokenViaVerify(TokenId last_token, std::vector<std::shared_ptr<RequestImpl>>& active_reqs,
                                           SlotId kv_slot, StepOutput* out)
{
    auto pool = ActivePool();
    const std::size_t kv_start = pool ? pool->TotalWritten(kv_slot) : 0;
    if (text_embedding_ != nullptr) {
        const Status fst = text_embedding_->FillInputs(
            verify_executor_->InputTensors(), verify_executor_->InputNameIndex(),
            text_embedding_->Loaded() ? EmbeddingPath::Embedding : EmbeddingPath::TokenId, &last_token, 1);
        if (!fst.ok()) {
            out->slots = std::move(active_reqs);
            FailDecodeBatch(pool.get(), false);
            return fst;
        }
    }
    ForwardOptions vopts;
    vopts.chunk_len = 1;
    vopts.slots = {kv_slot};
    vopts.verify_mode = true;
    AttachQwen4MRoPEDecodeOpts_(active_reqs, vopts);
    const Status status = verify_executor_->Forward(vopts);
    if (!status.ok()) {
        out->slots = std::move(active_reqs);
        FailDecodeBatch(pool.get(), false);
        return status;
    }
    if (verify_executor_->HasKvDeltaOutputs()) {
        if (const Status cst = verify_executor_->CommitKvDelta(kv_start, 1, 0); !cst.ok()) {
            out->slots = std::move(active_reqs);
            FailDecodeBatch(pool.get(), false);
            return cst;
        }
    }
    if (pool && kv_slot >= 0) {
        static_cast<void>(pool->Advance(kv_slot, 1));
    }
    out->logits = verify_executor_->Logits();
    out->logits_shards = verify_executor_->LogitsShards();
    out->slots = std::move(active_reqs);
    out->is_prefill = false;
    return Status::SUCCESS;
}

void Scheduler::FailDecodeBatch(KvCachePool* pool, bool rollback)
{
    CancelPrefetches();
    for (auto& slot : decode_pool_) {
        if (!slot.active) {
            continue;
        }
        auto req = std::move(slot.req);
        const SlotId kv = slot.kv_slot;
        slot.id = {};
        slot.active = false;
        slot.kv_slot = -1;
        if (pool && kv >= 0) {
            static_cast<void>(pool->FreeKvSlot(kv));
        }
        if (rollback || (req && !req->linear_cache)) {
            if (req) {
                req->SetTerminal(RequestStatus::Failed, FinishReason::Error);
            }
        }
    }
}

namespace {

struct Mtp3StepBuildArgs {
    RequestImpl* req = nullptr;
    SlotId slot = -1;
    std::size_t abs_start = 0;
    TextEmbedding* text_embedding = nullptr;
    PleEmbeddingTable* ple_table = nullptr;
    TokenizerBase* tokenizer = nullptr;
};

bool MatchesAnyStopString(const std::string& acc, const std::vector<std::string>& stops)
{
    for (const auto& ss : stops) {
        if (!ss.empty() && ss.size() <= acc.size() && acc.compare(acc.size() - ss.size(), ss.size(), ss) == 0) {
            return true;
        }
    }
    return false;
}

std::function<std::size_t(const TokenId*, std::size_t)> BuildMtp3ClampAcceptedFn(const RequestImpl& req,
                                                                                 TokenizerBase* tokenizer)
{
    if (req.stop_strings.empty() || tokenizer == nullptr) {
        return {};
    }
    std::size_t max_stop_len = 0;
    for (const auto& ss : req.stop_strings) {
        max_stop_len = std::max(max_stop_len, ss.size());
    }
    if (max_stop_len == 0) {
        return {};
    }
    const std::size_t tail_keep = (max_stop_len > 1u) ? (max_stop_len - 1u) : 0u;
    std::string prefix_tail = (req.text.size() > tail_keep) ? req.text.substr(req.text.size() - tail_keep) : req.text;
    const auto* stops = &req.stop_strings;
    const int eos_id = req.eos_token_id;
    return [tokenizer, stops, eos_id, prefix_tail = std::move(prefix_tail)](const TokenId* emitted,
                                                                            std::size_t count) -> std::size_t {
        std::string acc = prefix_tail;
        DecodeOptions dec_opts;
        dec_opts.skip_special_tokens = false;
        for (std::size_t k = 0; k < count; ++k) {
            if (eos_id >= 0 && emitted[k] == static_cast<TokenId>(eos_id)) {
                return k + 1u;
            }
            std::string piece;
            if (tokenizer->decode({static_cast<int>(emitted[k])}, dec_opts, &piece).ok()) {
                acc += piece;
            }
            if (MatchesAnyStopString(acc, *stops)) {
                return k + 1u;
            }
        }
        return count;
    };
}

Mtp3StepInput BuildMtp3StepInput(const Mtp3StepBuildArgs& args)
{
    RequestImpl& req = *args.req;
    Mtp3StepInput step_in;
    step_in.kv_slot = args.slot;
    step_in.last_token = req.token_ids.back();
    step_in.abs_start = args.abs_start;
    step_in.prompt_ids = &req.prompt_ids;
    step_in.generated_ids = &req.token_ids;
    step_in.text_embedding = args.text_embedding;
    step_in.embed_path = (args.text_embedding != nullptr && args.text_embedding->Loaded()) ? EmbeddingPath::Embedding :
                                                                                             EmbeddingPath::TokenId;
    step_in.ple_table = args.ple_table;
    const std::size_t eff_max = static_cast<std::size_t>(req.max_tokens > 0 ? req.max_tokens : 1024);
    const std::size_t cur_gen = req.token_ids.size();
    const std::size_t rem_max = (eff_max > cur_gen) ? (eff_max - cur_gen) : 1u;
    const std::size_t cur_io = req.prompt_ids.size() + cur_gen;
    const std::size_t rem_io = (req.io_budget > cur_io) ? (req.io_budget - cur_io) : 1u;
    step_in.max_accept = std::min(rem_max, rem_io);
    step_in.stop_token_ids = &req.stop_token_ids;
    step_in.eos_token_id = req.eos_token_id;
    step_in.mrope_delta = req.mrope_delta;
    step_in.sampling_params = req.sampling_params;
    step_in.sampling_random = &req.sampling_random;
    step_in.clamp_accepted_fn = BuildMtp3ClampAcceptedFn(req, args.tokenizer);
    return step_in;
}

bool IsTerminalRequest(const std::shared_ptr<RequestImpl>& r)
{
    if (!r) {
        return true;
    }
    const auto s = r->status.load(std::memory_order_acquire);
    return s == RequestStatus::Completed || s == RequestStatus::Canceled || s == RequestStatus::Failed;
}

template <class Queue>
void SweepDeferredCanceledQueue(Queue& queue, KvCachePool* pool,
                                std::vector<std::shared_ptr<RequestImpl>>* deferred_cancels)
{
    auto it = queue.begin();
    while (it != queue.end()) {
        if (it->req && !it->req->linear_cache && !IsTerminalRequest(it->req) &&
            it->req->canceled.load(std::memory_order_acquire)) {
            auto req = std::move(it->req);
            const SlotId kv = req->kv_slot_actual;
            it = queue.erase(it);
            if (pool != nullptr && kv >= 0) {
                static_cast<void>(pool->FreeKvSlot(kv));
            }
            deferred_cancels->push_back(std::move(req));
        } else {
            ++it;
        }
    }
}

struct CancelLookupState {
    KvCachePool* pool = nullptr;
    bool defer_to_worker = false;
    std::shared_ptr<RequestImpl> evicted;
};

template <class Queue>
bool TryCancelInQueue(Queue& queue, RequestId id, CancelLookupState* state)
{
    for (auto it = queue.begin(); it != queue.end(); ++it) {
        if (!(it->id == id)) {
            continue;
        }
        it->req->canceled.store(true, std::memory_order_release);
        if (it->req->linear_cache || state->defer_to_worker) {
            return true;
        }
        state->evicted = std::move(it->req);
        const SlotId kv = state->evicted->kv_slot_actual;
        queue.erase(it);
        if (state->pool != nullptr && kv >= 0) {
            static_cast<void>(state->pool->FreeKvSlot(kv));
        }
        return true;
    }
    return false;
}

} // namespace

bool Scheduler::StepMtp3Decode(const std::shared_ptr<KvCachePool>& pool, const std::vector<SlotId>& slots,
                               std::vector<std::shared_ptr<RequestImpl>>& active_reqs, StepOutput* out,
                               Status* status_out)
{
    const std::size_t abs_start = pool ? pool->TotalWritten(slots[0]) : 0;
    const std::size_t max_pos = pool ? static_cast<std::size_t>(pool->kv_cache_max_len()) : 0;
    const Mtp3StepInput step_in = BuildMtp3StepInput(
        {active_reqs[0].get(), slots[0], abs_start, text_embedding_, ple_table_.get(), tokenizer_});
    Status step_st = Status::SUCCESS;
    if (mtp3_->CanSpeculate(abs_start, max_pos)) {
        Mtp3StepResult mtp_res;
        step_st = mtp3_->Step(step_in, &mtp_res);
        if (step_st.ok()) {
            out->spec_tokens = std::move(mtp_res.emitted_tokens);
        }
    } else {
        TokenId next_tok = 0;
        step_st = mtp3_->StepSingleFallback(step_in, &next_tok);
        if (step_st.ok()) {
            out->spec_tokens = {next_tok};
        }
    }
    out->slots = std::move(active_reqs);
    if (!step_st.ok()) {
        CANN_LLM_LOGE("pipeline.step: mtp3 decode failed (st=%d), marking failed", step_st.code);
        FailDecodeBatch(pool.get(), false);
        *status_out = step_st;
        return true;
    }
    out->is_prefill = false;
    *status_out = Status::SUCCESS;
    return true;
}

static bool CanUseGuardedGreedy(int batch, const SamplingParams& sampling)
{
    return batch == 1 && sampling.temperature == 1.0f && sampling.top_k <= 0 &&
           !(sampling.top_p > 0.0f && sampling.top_p < 1.0f) &&
           !(sampling.repetition_penalty > 0.0f && sampling.repetition_penalty != 1.0f);
}

static std::vector<std::int32_t> DecodePositionOffsets(const std::vector<std::shared_ptr<RequestImpl>>& active_reqs)
{
    std::vector<std::int32_t> position_offsets;
    for (const auto& req : active_reqs) {
        const auto& positions = req->modality_rows.rotary_positions;
        if (!positions.empty()) {
            position_offsets.push_back(static_cast<std::int32_t>(positions.back()) -
                                       static_cast<std::int32_t>(req->prompt_ids.size()));
        } else if (req->has_qwen4_mrope) {
            position_offsets.push_back(req->mrope_delta);
        } else {
            position_offsets.push_back(0);
        }
    }
    return position_offsets;
}

Status Scheduler::StepDecode(StepOutput* out)
{
    auto pool = ActivePool();
    std::vector<TokenId> batch_ids;
    std::vector<std::shared_ptr<RequestImpl>> active_reqs;
    std::vector<SlotId> slots;
    CollectDecodeBatch(batch_ids, active_reqs, slots);
    if (active_reqs.empty()) {
        return Status::INVALID_STATE;
    }
    for (const auto& r : active_reqs) {
        if (r) {
            r->kv_mutated.store(true, std::memory_order_release);
        }
    }
    if (TryStepSpeculative(batch_ids, active_reqs, slots, out)) {
        return Status::SUCCESS;
    }
    if (speculator_ != nullptr) {
        speculator_->WaitAsyncCpuJob();
    }
    if (!(decode_executor_ && static_cast<bool>(*decode_executor_)) && active_reqs.size() == 1 && verify_executor_ &&
        static_cast<bool>(*verify_executor_)) {
        return StepSingleTokenViaVerify(batch_ids[0], active_reqs, slots[0], out);
    }

    const bool mtp3_ready = (mtp3_ != nullptr && mtp3_->IsLoaded());
    if (mtp3_ready && active_reqs.size() == 1 && !active_reqs[0]->token_ids.empty()) {
        Status mtp_st;
        if (StepMtp3Decode(pool, slots, active_reqs, out, &mtp_st)) {
            return mtp_st;
        }
    }

    return RunDecodeForwardStep(pool, batch_ids, slots, active_reqs, out);
}

Status Scheduler::RunDecodeForwardStep(const std::shared_ptr<KvCachePool>& pool, const std::vector<TokenId>& batch_ids,
                                       const std::vector<SlotId>& slots,
                                       std::vector<std::shared_ptr<RequestImpl>>& active_reqs, StepOutput* out)
{
    ForwardOptions opts;
    opts.batch = static_cast<int>(active_reqs.size());
    opts.chunk_len = 1;
    opts.guarded_greedy = CanUseGuardedGreedy(opts.batch, active_reqs.front()->sampling_params);
    const auto position_offsets = DecodePositionOffsets(active_reqs);
    if (std::any_of(position_offsets.begin(), position_offsets.end(), [](auto n) { return n != 0; })) {
        opts.position_offsets = position_offsets.data();
    }
    opts.slots = slots;
    AttachQwen4MRoPEDecodeOpts_(active_reqs, opts);
    const std::int64_t decode_step_start = NowUs();
    FillDecodeInputs(batch_ids, pool.get());
    if (!batch_ids.empty()) {
        const Status ple_st = FillPleInput(
            {decode_executor_, batch_ids.data(), batch_ids.size(), nullptr, 0, false, false, nullptr});
        if (!ple_st.ok()) {
            CANN_LLM_LOGW("pipeline.step: decode FillPleEmbedding failed (st=%d)", ple_st.code);
        }
    }
    auto status = decode_executor_->Forward(opts);
    if (status.ok() && opts.guarded_greedy) {
        status = decode_executor_->GuardedGreedyToken(&out->greedy_token);
    }
    if (!status.ok()) {
        CANN_LLM_LOGE("pipeline.step: decode forward failed (st=%d), batch requests marked failed", status.code);
        out->slots = std::move(active_reqs);
        FailDecodeBatch(pool.get(), false);
        return status;
    }
    CANN_LLM_LOGD("perf.decode.step: batch=%zu ctx0=%llu elapsed=%.3f ms", active_reqs.size(),
                  static_cast<unsigned long long>(active_reqs.front()->context_id.value),
                  UsToMs(NowUs() - decode_step_start));

    out->logits = decode_executor_->Logits();
    out->logits_shards = decode_executor_->LogitsShards();
    out->slots = std::move(active_reqs);
    out->is_prefill = false;
    return Status::SUCCESS;
}

bool Scheduler::CollectCanceledLinearDecode(StepOutput* out)
{
    for (const auto& slot : decode_pool_) {
        if (slot.active && slot.req && slot.req->linear_cache && slot.req->canceled.load()) {
            out->slots = {slot.req};
            return true;
        }
    }
    return false;
}

Status Scheduler::FailUnreadyTasks_(bool has_prefill, bool prefill_ready, bool has_decode, bool decode_ready)
{
    // executor 未就绪但有活任务 → 将 prefill 队首标记 Failed（无法推进）
    if (has_prefill && !prefill_ready) {
        CANN_LLM_LOGE("pipeline.step: prefill executor not ready (model load failed?), request marked failed");
        auto req = std::move(prefill_queue_.front().req);
        prefill_queue_.pop_front();
        req->SetTerminal(RequestStatus::Failed, FinishReason::Error);
        return Status::FAILURE;
    }

    if (has_decode && !decode_ready) {
        // decode 池有请求但 executor 未就绪 → 标记 Failed
        CANN_LLM_LOGE("pipeline.step: decode executor not ready (model load failed?), requests marked failed");
        auto pool = ActivePool();
        FailDecodeBatch(pool.get(), true);
        return Status::FAILURE;
    }

    return Status::INVALID_STATE;
}

Status Scheduler::Step(StepOutput* out, bool track_in_flight)
{
    if (out == nullptr) {
        return Status::INVALID_ARGUMENT;
    }

    std::lock_guard<std::mutex> lk(mtx_);
    ReclaimAndFill_();
    auto finish_step = [this, track_in_flight, out](Status st) -> Status {
        if (track_in_flight && st.ok() && !out->slots.empty()) {
            in_flight_reqs_ = out->slots;
        }
        return st;
    };
    if (CollectCanceledLinearDecode(out)) {
        return finish_step(Status::SUCCESS);
    }

    // 检查是否有活任务
    const bool has_prefill = !prefill_queue_.empty();
    const bool has_decode = ActiveDecodeCount() > 0;
    if (!has_prefill && !has_decode && pending_decode_.empty()) {
        return Status::INVALID_STATE; // 无活任务 → worker 休眠
    }

    // 检查 executor 是否就绪
    const bool prefill_ready = (prefill_executor_ != nullptr && static_cast<bool>(*prefill_executor_));
    const bool decode_ready = IsDecodeOrVerifyReady();

    if (has_prefill && prefill_ready) {
        return finish_step(StepPrefill(out));
    }
    if (has_decode && decode_ready) {
        return finish_step(StepDecode(out));
    }
    return FailUnreadyTasks_(has_prefill, prefill_ready, has_decode, decode_ready);
}

void Scheduler::SweepDeferredCanceledDecodePool_(KvCachePool* pool,
                                                 std::vector<std::shared_ptr<RequestImpl>>* deferred_cancels)
{
    for (auto& slot : decode_pool_) {
        if (!slot.active || !slot.req || slot.req->linear_cache || IsTerminalRequest(slot.req) ||
            !slot.req->canceled.load(std::memory_order_acquire)) {
            continue;
        }
        auto req = std::move(slot.req);
        const SlotId kv = slot.kv_slot;
        slot.id = {};
        slot.active = false;
        slot.kv_slot = -1;
        if (pool != nullptr && kv >= 0) {
            static_cast<void>(pool->FreeKvSlot(kv));
        }
        deferred_cancels->push_back(std::move(req));
    }
}

void Scheduler::EndStepPostprocess()
{
    std::vector<std::shared_ptr<RequestImpl>> deferred_cancels;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        in_flight_reqs_.clear();
        auto pool = ActivePool();
        SweepDeferredCanceledQueue(prefill_queue_, pool.get(), &deferred_cancels);
        SweepDeferredCanceledQueue(pending_decode_, pool.get(), &deferred_cancels);
        SweepDeferredCanceledDecodePool_(pool.get(), &deferred_cancels);
    }
    if (!deferred_cancels.empty()) {
        CancelPrefetches();
        for (auto& req : deferred_cancels) {
            req->SetTerminal(RequestStatus::Canceled, FinishReason::Canceled);
        }
    }
}

// Worker-only: remove all references before publishing a terminal result.
// The context owns its KV ledger, including the cursor retained on success.
void Scheduler::Detach(const RequestImpl& req)
{
    std::lock_guard<std::mutex> lk(mtx_);
    for (auto it = prefill_queue_.begin(); it != prefill_queue_.end();) {
        if (it->req.get() == &req) {
            it = prefill_queue_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = pending_decode_.begin(); it != pending_decode_.end();) {
        if (it->req.get() == &req) {
            it = pending_decode_.erase(it);
        } else {
            ++it;
        }
    }
    int slot_to_free = req.kv_slot_actual;
    for (auto& slot : decode_pool_) {
        if (slot.req.get() == &req) {
            if (slot_to_free < 0 && slot.kv_slot >= 0) {
                slot_to_free = slot.kv_slot;
            }
            slot.id = {};
            slot.active = false;
            slot.req.reset();
            slot.kv_slot = -1;
        }
    }
    if (auto pool = ActivePool(); pool && slot_to_free >= 0) {
        static_cast<void>(pool->FreeKvSlot(slot_to_free));
    }
}

bool Scheduler::TryCancelInDecodePool_(RequestId id, KvCachePool* pool, bool defer_to_worker,
                                       std::shared_ptr<RequestImpl>* evicted_out)
{
    for (auto& slot : decode_pool_) {
        if (!slot.active || !(slot.id == id)) {
            continue;
        }
        slot.req->canceled.store(true, std::memory_order_release);
        if (slot.req->linear_cache || defer_to_worker) {
            return true;
        }
        *evicted_out = std::move(slot.req);
        const SlotId kv = slot.kv_slot;
        slot.id = {};
        slot.active = false;
        slot.kv_slot = -1;
        if (pool != nullptr && kv >= 0) {
            static_cast<void>(pool->FreeKvSlot(kv));
        }
        return true;
    }
    return false;
}

Status Scheduler::Cancel(RequestId id)
{
    CancelLookupState state{};
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        auto pool = ActivePool();
        // Defer rollback/terminalization whenever worker is executing ProcessOutput/FlushPendingTurnCheckpoints_
        // so Cancel never races state_pool_/ple_table_/mtp3_ or double-rolls back (ENG-11).
        state.pool = pool.get();
        state.defer_to_worker = !in_flight_reqs_.empty();
        found = TryCancelInQueue(prefill_queue_, id, &state) || TryCancelInQueue(pending_decode_, id, &state) ||
                TryCancelInDecodePool_(id, state.pool, state.defer_to_worker, &state.evicted);
    }

    if (!found) {
        return Status::NOT_FOUND;
    }
    if (state.evicted != nullptr) {
        CancelPrefetches();
        state.evicted->SetTerminal(RequestStatus::Canceled, FinishReason::Canceled);
    }
    return Status::SUCCESS;
}

template <class Queue>
bool Scheduler::CancelQueuedContext(Queue& queue, ContextId cid, KvCachePool* pool, bool defer_all,
                                    std::vector<std::shared_ptr<RequestImpl>>* evicted_out)
{
    bool deferred_any = false;
    auto it = queue.begin();
    while (it != queue.end()) {
        if (!it->req || it->req->context_id != cid) {
            ++it;
            continue;
        }
        it->req->canceled.store(true, std::memory_order_release);
        if (it->req->linear_cache || defer_all) {
            deferred_any = true;
            ++it;
            continue;
        }
        auto req = std::move(it->req);
        const SlotId kv = req->kv_slot_actual;
        it = queue.erase(it);
        if (pool != nullptr && kv >= 0) {
            static_cast<void>(pool->FreeKvSlot(kv));
        }
        if (evicted_out != nullptr) {
            evicted_out->push_back(std::move(req));
        }
    }
    return deferred_any;
}

Status Scheduler::CancelContext(ContextId cid)
{
    std::vector<std::shared_ptr<RequestImpl>> evicted;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        auto pool = ActivePool();
        const bool defer_to_worker = !in_flight_reqs_.empty();

        static_cast<void>(CancelQueuedContext(prefill_queue_, cid, pool.get(), defer_to_worker, &evicted));
        static_cast<void>(CancelQueuedContext(pending_decode_, cid, pool.get(), defer_to_worker, &evicted));

        // decode 池
        for (auto& slot : decode_pool_) {
            if (slot.active && slot.req && slot.req->context_id == cid) {
                slot.req->canceled.store(true, std::memory_order_release);
                if (slot.req->linear_cache || defer_to_worker) {
                    continue;
                }
                auto req = std::move(slot.req);
                const SlotId kv = slot.kv_slot;
                slot.id = {};
                slot.active = false;
                slot.kv_slot = -1;
                if (pool && kv >= 0) {
                    static_cast<void>(pool->FreeKvSlot(kv));
                }
                evicted.push_back(std::move(req));
            }
        }
    }

    if (!evicted.empty()) {
        CancelPrefetches();
        for (auto& req : evicted) {
            req->SetTerminal(RequestStatus::Canceled, FinishReason::Canceled);
        }
    }

    return Status::SUCCESS;
}

int Scheduler::ActiveDecodeCount() const noexcept
{
    int n = 0;
    for (const auto& slot : decode_pool_) {
        if (slot.active) {
            ++n;
        }
    }
    return n;
}

bool Scheduler::HasActiveTasks()
{
    std::lock_guard<std::mutex> lk(mtx_);
    return HasActiveTasksLocked();
}

bool Scheduler::HasActiveTasksLocked() const
{
    if (!prefill_queue_.empty() || !pending_decode_.empty()) {
        return true;
    }
    for (const auto& slot : decode_pool_) {
        if (slot.active) {
            return true;
        }
    }
    return false;
}

int Scheduler::PendingPrefillCount() const noexcept { return static_cast<int>(prefill_queue_.size()); }

int Scheduler::DecodeCapacity() const noexcept { return max_batch_size_; }

} // namespace cann_local_lm::engine
