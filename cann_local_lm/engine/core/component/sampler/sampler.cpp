// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// cann_local_lm/engine/core/component/sampler/sampler.cpp — L3 Sampler 实现
//
// 算法层：6 步纯函数流水线，期望行为见 tests/ut/ut_sampler.cpp；引擎接入层：
// ITensorBuffer 行提取 + SamplingParams → SamplerConfig 映射（规则见 sampler.h 头注释）。
#include "core/component/sampler/sampler.h"
#include "infra/worker_affinity.h"

#include "utils/data_type_utils.h" // HalfBitsToFloat（FLOAT16 logits → float32）

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <random>
#include <set>
#include <thread>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#if defined(__linux__) && defined(__aarch64__)
#include <sched.h>
#endif

namespace cann_local_lm::engine {

namespace {

// 数值稳定 softmax（减最大值；double 累加避免大词表下 float 累加丢小项）。处理 -inf → 0。
std::vector<float> softmax_stable(const std::vector<float>& logits)
{
    float maxv = -INFINITY;
    for (float v : logits) {
        maxv = std::max(maxv, v);
    }
    if (!std::isfinite(maxv)) {
        maxv = 0.0f; // 全 -inf 兜底（不应发生）
    }
    std::vector<float> e(logits.size());
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        double d = static_cast<double>(logits[i]) - static_cast<double>(maxv);
        double ei = std::isfinite(d) ? std::exp(d) : 0.0; // -inf → 0
        e[i] = static_cast<float>(ei);
        sum += ei;
    }
    if (sum <= 0.0) {
        // 退化（理论上不会，除非全 -inf）：均匀
        std::fill(e.begin(), e.end(), 1.0f / static_cast<float>(e.size()));
        return e;
    }
    for (float& v : e) {
        v = static_cast<float>(static_cast<double>(v) / sum);
    }
    return e;
}

int32_t argmax(const std::vector<float>& v)
{
    int32_t best = 0;
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[best]) {
            best = static_cast<int32_t>(i);
        }
    }
    return best;
}

} // namespace

// ────────────── 算法层 ──────────────

std::vector<float> Sampler::ApplyRepetitionPenalty(std::vector<float> logits, const std::vector<int32_t>& generated_ids,
                                                   std::optional<float> penalty)
{
    // ① 对已生成 token 降权：score<0 → *=p；score>=0 → /=p。镜像 HF
    // RepetitionPenaltyLogitsProcessor（从原始 logits 取分再写回，重复 token 等价单次）。
    if (!penalty || *penalty == 1.0f || generated_ids.empty()) {
        return logits;
    }
    float p = *penalty;
    std::set<int32_t> seen(generated_ids.begin(), generated_ids.end());
    for (int32_t id : seen) {
        if (id < 0 || static_cast<size_t>(id) >= logits.size()) {
            continue; // 越界保护
        }
        float s = logits[id]; // 原始分（id 唯一，未被写过）
        logits[id] = (s < 0.0f) ? (s * p) : (s / p);
    }
    return logits;
}

std::vector<float> Sampler::ApplyTemperature(std::vector<float> logits, float temperature)
{
    // ② logits / temperature；t<=0 钳到极小正值避免除零（退化为贪心）。
    float t = (temperature <= 0.0f) ? 1e-8f : temperature;
    for (float& v : logits) {
        v /= t;
    }
    return logits;
}

std::vector<float> Sampler::ApplyTopK(std::vector<float> logits, std::optional<int> top_k)
{
    // ③ 只留概率最高 k 个，其余 -inf。k/None 或 >=vocab 或 <=0 → 跳过。
    if (!top_k) {
        return logits;
    }
    int k = *top_k;
    int n = static_cast<int>(logits.size());
    if (k <= 0 || k >= n) {
        return logits;
    }
    // 找第 k 大的阈值：线性时间 nth_element 取第 k 大（与降序 sort[k-1] 数学等价）
    std::vector<float> sorted = logits;
    std::nth_element(sorted.begin(), sorted.begin() + (k - 1), sorted.end(), std::greater<float>());
    float threshold = sorted[k - 1];
    for (float& v : logits) {
        if (v < threshold) {
            v = -INFINITY;
        }
    }
    return logits;
}

std::vector<float> Sampler::ApplyPrecomputedTopK(std::vector<float> logits,
                                                 const std::optional<PrecomputedTopK>& precomputed)
{
    // ③' 复用 NPU 预算的 top-k 集合：不在集合里的置 -inf（设备已算过 top-k 的加速路径）。
    // 没给/空 → no-op（原样返回）。
    if (!precomputed || precomputed->token_ids.empty()) {
        return logits;
    }
    std::set<int32_t> keep(precomputed->token_ids.begin(), precomputed->token_ids.end());
    for (size_t i = 0; i < logits.size(); ++i) {
        if (keep.find(static_cast<int32_t>(i)) == keep.end()) {
            logits[i] = -INFINITY;
        }
    }
    return logits;
}

std::vector<float> Sampler::ApplyTopP(std::vector<float> logits, std::optional<float> top_p)
{
    // ④ 核采样：累计概率达 p 后截尾；保留最高概率项。p/None → 跳过。
    if (!top_p) {
        return logits;
    }
    const float p = *top_p;
    // 只收集非 -inf 候选（ApplyTopK 后仅剩 ~k 项），避免对全词表 -inf 做排序与 softmax
    std::vector<size_t> idx;
    idx.reserve(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) {
        if (logits[i] != -INFINITY) {
            idx.push_back(i);
        }
    }
    const size_t m = idx.size();
    if (m <= 1) {
        return logits;
    }
    std::sort(idx.begin(), idx.end(), [&logits](size_t a, size_t b) { return logits[a] > logits[b]; });
    // 排序后的 softmax + 累计
    std::vector<float> sorted_logits(m);
    for (size_t i = 0; i < m; ++i) {
        sorted_logits[i] = logits[idx[i]];
    }
    std::vector<float> probs = softmax_stable(sorted_logits);
    std::vector<char> remove(m, 0);
    float cum = 0.0f;
    for (size_t i = 0; i < m; ++i) {
        cum += probs[i];
        if (cum > p) {
            remove[i] = 1;
        }
    }
    // shift 保留首个（最高概率项必留）
    for (size_t i = m - 1; i >= 1; --i) {
        remove[i] = remove[i - 1];
    }
    remove[0] = 0;
    for (size_t i = 0; i < m; ++i) {
        if (remove[i] != 0) {
            logits[idx[i]] = -INFINITY;
        }
    }
    return logits;
}

std::vector<float> Sampler::Normalize(const std::vector<float>& logits)
{
    // ⑤ softmax 归一化（数值稳定）。
    return softmax_stable(logits);
}

int32_t Sampler::Pick(const std::vector<float>& probs, bool do_sample, std::optional<uint64_t> seed)
{
    // ⑥ do_sample=True→按概率 multinomial（inverse-CDF）；False→argmax。
    if (!do_sample) {
        return argmax(probs);
    }
    RandomState random;
    return PickWithState(probs, seed, random);
}

int32_t Sampler::PickWithState(const std::vector<float>& probs, std::optional<uint64_t> seed, RandomState& random)
{
    if (!random) {
        random.emplace(seed ? *seed : std::random_device{}());
    }
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    const float u = uni(*random);
    float c = 0.0f;
    for (size_t i = 0; i < probs.size(); ++i) {
        c += probs[i];
        if (u < c) {
            return static_cast<int32_t>(i);
        }
    }
    return static_cast<int32_t>(probs.size() - 1); // 浮点兜底
}

SamplerOutput Sampler::Sample(SamplerInputs in, const SamplerConfig& cfg)
{
    RandomState random;
    return SampleWithState(std::move(in), cfg, random);
}

SamplerOutput Sampler::SampleWithState(SamplerInputs in, const SamplerConfig& cfg, RandomState& random)
{
    // ①→②→③(precomputed 或 ApplyTopK)→④→⑤→⑥；in 按值传入，可 move in.logits 走零拷贝
    std::vector<float> x = ApplyRepetitionPenalty(std::move(in.logits), in.generated_ids, cfg.repetition_penalty);
    const bool zero_temperature = cfg.temperature <= 0.0f;
    if (!zero_temperature) {
        x = ApplyTemperature(std::move(x), cfg.temperature);
    }
    // ③ TopK：precomputed 在场则复用（覆盖 cfg.top_k，NPU 已算过）；
    // 贪心路径（!do_sample 或 temperature<=0）随后直接 argmax，ApplyTopK 对最大值与首下标 tie-break 为恒等变换。
    if (in.precomputed_topk && !in.precomputed_topk->token_ids.empty()) {
        x = ApplyPrecomputedTopK(std::move(x), in.precomputed_topk);
    } else if (cfg.do_sample && !zero_temperature) {
        x = ApplyTopK(std::move(x), cfg.top_k);
    }
    if (!zero_temperature) {
        x = ApplyTopP(std::move(x), cfg.top_p);
    }
    // 贪心免归一化快路径（R1，perf_optimize.md §4.1）：softmax 单调保序 ⇒
    // argmax(x) ≡ argmax(Normalize(x))；tie-break 语义逐字保留（argmax 首个
    // 最大值下标，:40-46 不动）。probs 惰性产出——引擎接入层只消费
    // next_token_id（:244），probs 无消费者，免 262K exp + double 累加 +
    // 262K 概率分配。正温度 do_sample=true 路径保留 softmax/multinomial。
    if (!cfg.do_sample || zero_temperature) {
        return SamplerOutput{argmax(x), std::vector<float>()};
    }
    std::vector<float> probs = Normalize(x);
    const int32_t id = PickWithState(probs, cfg.seed, random);
    return SamplerOutput{id, std::move(probs)};
}

// ────────────── 引擎接入层 ──────────────

namespace {

Status ResolveLogitsWidth(const TensorDesc& desc, size_t elems, int slot, size_t& vocab)
{
    // 行宽推导：优先 desc.dims（row-major，最后一维 = vocab，前缀积 = 行容量）；
    // dims 缺失（host 回退缓冲常见）时仅 slot==0 可整块视作单行。
    size_t rows = 0;
    if (!desc.dims.empty()) {
        if (desc.dims.back() <= 0) {
            return Status::INVALID_ARGUMENT;
        }
        int64_t r = 1;
        for (size_t i = 0; i + 1 < desc.dims.size(); ++i) {
            if (desc.dims[i] <= 0 || r > INT64_MAX / desc.dims[i]) {
                return Status::INVALID_ARGUMENT; // 前缀积溢出守卫
            }
            r *= desc.dims[i];
        }
        vocab = static_cast<size_t>(desc.dims.back());
        rows = static_cast<size_t>(r);
    } else {
        if (slot > 0) {
            return Status::FAILURE; // 无 dims 无法安全切行
        }
        vocab = elems;
        rows = 1;
    }
    if (vocab > elems || rows > elems / vocab) {
        return Status::INVALID_ARGUMENT; // desc 与缓冲不符（除法式防溢出）
    }
    if (static_cast<size_t>(slot) >= rows) {
        return Status::INVALID_ARGUMENT; // slot 越界
    }

    return Status::SUCCESS;
}

SamplerConfig BuildSamplerConfig(const SamplingParams& params)
{
    // SamplingParams → SamplerConfig（映射规则见 sampler.h 头注释）。前移到行
    // 提取之前：贪心 + 无 top-k/p 时整行向量物化被免掉（R1 配套）。
    // 默认参数 → 贪心；任一采样旋钮非默认 → 概率采样（temp<=0 显式选择贪心）。
    // repetition_penalty / seed：经 SamplingParams 对外（F-SAMPLE），
    // 关闭值 = 1.0 及一切非法值（<=0/NaN——C ABI 零初始化得 0.0，须与 top_k/top_p
    // 同按"越界视为关闭"处理，否则 p=0 除零污染分布）；precomputed_topk 仍不对外。
    SamplerConfig cfg;
    cfg.temperature = params.temperature;
    if (params.top_k > 0) {
        cfg.top_k = params.top_k;
    }
    if (params.top_p > 0.0f && params.top_p < 1.0f) {
        cfg.top_p = params.top_p;
    }
    if (params.repetition_penalty > 0.0f && params.repetition_penalty != 1.0f) {
        cfg.repetition_penalty = params.repetition_penalty;
    }
    if (params.seed != 0) {
        cfg.seed = params.seed;
    }
    cfg.do_sample = params.temperature != 1.0f || cfg.top_k.has_value() || cfg.top_p.has_value();

    return cfg;
}

bool IsFloatingLogitType(DataType dtype)
{
    return dtype == DataType::FLOAT32 || dtype == DataType::FLOAT16 || dtype == DataType::BFLOAT16;
}

std::vector<float> ReadLogitsRow(const void* data, DataType dtype, size_t offset, size_t count)
{
    if (dtype == DataType::FLOAT32) {
        const auto* row = static_cast<const float*>(data) + offset;
        return {row, row + count};
    }
    const auto* row = static_cast<const uint16_t*>(data) + offset;
    std::vector<float> values(count);
    if (dtype == DataType::BFLOAT16) {
        std::transform(row, row + count, values.begin(), BFloat16BitsToFloat);
        return values;
    }
#if defined(__aarch64__)
    constexpr size_t kNeonFp16Lanes = 8;
    constexpr size_t kNeonFp32Lanes = 4;
    size_t i = 0;
    for (; i + kNeonFp16Lanes <= count; i += kNeonFp16Lanes) {
        const float16x8_t vh = vreinterpretq_f16_u16(vld1q_u16(row + i));
        vst1q_f32(values.data() + i, vcvt_f32_f16(vget_low_f16(vh)));
        vst1q_f32(values.data() + i + kNeonFp32Lanes, vcvt_f32_f16(vget_high_f16(vh)));
    }
    for (; i < count; ++i) {
        values[i] = HalfBitsToFloat(row[i]);
    }
#else
    std::transform(row, row + count, values.begin(), HalfBitsToFloat);
#endif
    return values;
}

struct DirectGreedyInput {
    Sampler::ShardRows shards{};
    DataType dtype = DataType::FLOAT16;
    std::size_t candidates = 0;
    std::optional<float> repetition_penalty;
    const std::vector<TokenId>* generated_ids = nullptr;
};

// 贪心快速路径：repetition_penalty > 1.0 仅单调压低（或保持）已生成 token 分数，
// 若原始 argmax 未出现在 generated_ids 中，其必为惩罚后严格一致的首下标最大值。
// 返回 Status::NOT_FOUND 表示需回退到完整采样路径。
Status TrySampleDirectGreedy(const DirectGreedyInput& input, TokenId* out)
{
    const bool has_penalty = input.repetition_penalty.has_value() && input.generated_ids != nullptr &&
                             !input.generated_ids->empty();
    if (has_penalty && *input.repetition_penalty <= 1.0f) {
        return Status::NOT_FOUND;
    }
    TokenId candidate = 0;
    const Status st = Sampler::SampleShardedGreedyRowData(input.shards, input.dtype, &candidate, input.candidates);
    if (!st.ok()) {
        return st;
    }
    const bool unseen = !has_penalty || std::find(input.generated_ids->begin(), input.generated_ids->end(),
                                                  candidate) == input.generated_ids->end();
    if (!unseen) {
        return Status::NOT_FOUND;
    }
    *out = candidate;
    return Status::SUCCESS;
}

struct SingleLogitsView {
    const void* data = nullptr;
    DataType dtype = DataType::RESERVED;
    size_t elem_bytes = 0;
    size_t vocab = 0;
};

Status ValidateSingleLogits(ITensorBuffer& batch_logits, int slot, SingleLogitsView* view)
{
    // logits 缺失（pipeline 已保证非空才调，此为防御；契约与 TC203 一致）
    const void* data = batch_logits.GetData();
    if (!data) {
        return Status::FAILURE;
    }
    // dtype 支持 FLOAT32、FLOAT16、BFLOAT16 与预计算贪心 INT32（vocab==1 且 dims 至少二维）
    const DataType dtype = batch_logits.GetTensorDesc().dataType;
    if (!IsFloatingLogitType(dtype) && dtype != DataType::INT32) {
        return Status::INVALID_ARGUMENT;
    }
    const size_t elem_bytes = DataTypeSize(dtype);
    const size_t bytes = batch_logits.GetSize();
    if (bytes == 0 || bytes % elem_bytes != 0) {
        return Status::INVALID_ARGUMENT;
    }
    size_t vocab = 0;
    if (auto status = ResolveLogitsWidth(batch_logits.GetTensorDesc(), bytes / elem_bytes, slot, vocab); !status.ok()) {
        return status;
    }
    *view = {data, dtype, elem_bytes, vocab};
    return Status::SUCCESS;
}

Status SamplePrecomputedInt32Token(ITensorBuffer& batch_logits, int slot, size_t vocab_size,
                                   const SamplingParams& params, TokenId* out)
{
    const auto cfg = BuildSamplerConfig(params);
    const bool is_greedy = !cfg.do_sample || params.temperature <= 0.0f;
    const auto& dims = batch_logits.GetTensorDesc().dims;
    if (!is_greedy || cfg.repetition_penalty.has_value() || dims.size() < 2 || dims.back() != 1) {
        return Status::INVALID_ARGUMENT;
    }
    const int32_t tid = static_cast<const int32_t*>(batch_logits.GetData())[slot];
    if (tid < 0 || (vocab_size > 0 && static_cast<size_t>(tid) >= vocab_size)) {
        return Status::INVALID_ARGUMENT;
    }
    *out = static_cast<TokenId>(tid);
    return Status::SUCCESS;
}

} // namespace

Status Sampler::Sample(ITensorBuffer& batch_logits, int slot, const SamplingParams& params,
                       const std::vector<TokenId>& generated_ids, TokenId* out)
{
    RandomState random;
    return Sample(batch_logits, slot, params, {generated_ids, random}, out);
}

Status Sampler::Sample(ITensorBuffer& batch_logits, int slot, const SamplingParams& params, const RequestState& request,
                       TokenId* out)
{
    if (!out || slot < 0) {
        return Status::INVALID_ARGUMENT;
    }

    SingleLogitsView view;
    if (const Status status = ValidateSingleLogits(batch_logits, slot, &view); !status.ok()) {
        return status;
    }
    if (view.dtype == DataType::INT32) {
        return SamplePrecomputedInt32Token(batch_logits, slot, vocab_size_, params, out);
    }

    // The tensor row may be padded beyond the model vocabulary. Keep its
    // physical width for addressing, but never sample a padding token.
    const size_t candidates = vocab_size_ == 0 ? view.vocab : vocab_size_;
    if (candidates > view.vocab) {
        return Status::INVALID_ARGUMENT;
    }

    const auto cfg = BuildSamplerConfig(params);
    const size_t offset = static_cast<size_t>(slot) * view.vocab;
    if (!cfg.do_sample || params.temperature <= 0.0f) {
        const void* row_ptr = static_cast<const uint8_t*>(view.data) + offset * view.elem_bytes;
        const DirectGreedyInput greedy_in{
            {&row_ptr, &view.vocab, 1}, view.dtype, candidates, cfg.repetition_penalty, &request.generated_ids};
        const Status st = TrySampleDirectGreedy(greedy_in, out);
        if (st.code != Status::NOT_FOUND) {
            return st;
        }
    }

    SamplerInputs in;
    in.logits = ReadLogitsRow(view.data, view.dtype, offset, candidates);
    // request.generated_ids 剪枝（R1 配套）：默认零拷贝——算法层入参面是
    // const vector<int32_t>&（ApplyRepetitionPenalty），仅重复惩罚真正启用
    // 且非空时才按值物化（贪心/无惩罚轮次免上下文整拷贝）。
    if (cfg.repetition_penalty.has_value() && !request.generated_ids.empty()) {
        in.generated_ids.assign(request.generated_ids.begin(), request.generated_ids.end());
    }

    SamplerOutput res = SampleWithState(std::move(in), cfg, request.random);
    *out = static_cast<TokenId>(res.next_token_id); // 算法层返回 [0, vocab) 下标
    return Status::SUCCESS;
}

namespace {

class ArgmaxWorkerPool {
public:
    using TaskFn = std::function<void(int tid, int nthreads)>;

    explicit ArgmaxWorkerPool(int total_threads = 4);
    ~ArgmaxWorkerPool();
    ArgmaxWorkerPool(const ArgmaxWorkerPool&) = delete;
    ArgmaxWorkerPool& operator=(const ArgmaxWorkerPool&) = delete;
    ArgmaxWorkerPool(ArgmaxWorkerPool&&) noexcept = delete;
    ArgmaxWorkerPool& operator=(ArgmaxWorkerPool&&) noexcept = delete;

    int TotalThreads() const noexcept { return total_threads_; }

    void Run(const TaskFn& fn);

private:
    void WorkerLoop(int tid);

    int total_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    TaskFn task_;
    std::size_t gen_ = 0;
    std::atomic<int> pending_{0};
    bool stop_ = false;
};

ArgmaxWorkerPool::ArgmaxWorkerPool(int total_threads) : total_threads_(std::clamp(total_threads, 1, 8))
{
    for (int tid = 1; tid < total_threads_; ++tid) {
        workers_.emplace_back([this, tid]() { WorkerLoop(tid); });
    }
}

void ArgmaxWorkerPool::WorkerLoop(int tid)
{
    static_cast<void>(ApplyConfiguredWorkerAffinity());
    std::size_t seen_gen = 0;
    for (;;) {
        std::unique_lock<std::mutex> lk(mu_);
        // local helper captures surrounding state
        cv_.wait(lk, [this, seen_gen]() { return stop_ || gen_ != seen_gen; });
        if (stop_) {
            return;
        }
        seen_gen = gen_;
        const TaskFn fn = task_;
        const int nt = total_threads_;
        lk.unlock();
        if (fn) {
            fn(tid, nt);
        }
        if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> done_lk(mu_);
            done_cv_.notify_all();
        }
    }
}

ArgmaxWorkerPool::~ArgmaxWorkerPool()
{
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
        ++gen_;
    }
    cv_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) {
            w.join();
        }
    }
}

void ArgmaxWorkerPool::Run(const TaskFn& fn)
{
    if (total_threads_ <= 1 || workers_.empty()) {
        fn(0, 1);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        task_ = fn;
        pending_.store(total_threads_ - 1, std::memory_order_release);
        ++gen_;
    }
    cv_.notify_all();
    fn(0, total_threads_);
    if (pending_.load(std::memory_order_acquire) > 0) {
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [this]() { return pending_.load(std::memory_order_acquire) == 0; });
    }
}

ArgmaxWorkerPool& SharedArgmaxPool()
{
    static ArgmaxWorkerPool pool(5);
    return pool;
}

struct GreedyBest {
    bool have = false;
    float val = -INFINITY;
    std::size_t idx = 0;
};

struct GreedyShardView {
    const void* const * row_ptrs = nullptr;
    const std::size_t* starts = nullptr;
    const std::size_t* ends = nullptr;
    std::size_t num_shards = 0;
    DataType dtype = DataType::FLOAT16;
};

void ScanFp16BlockTail(const uint16_t* row, std::size_t sub_lo, std::size_t begin, std::size_t end, GreedyBest& best)
{
    for (std::size_t i = begin; i < end; ++i) {
        const float v = HalfBitsToFloat(row[i]);
        if (v > best.val) {
            best.val = v;
            best.idx = sub_lo + i;
        }
    }
}

void ScanGreedyFp16Slice(const uint16_t* row, std::size_t sub_lo, std::size_t n, GreedyBest& best)
{
    std::size_t i = 0;
    if (!best.have) {
        best.val = HalfBitsToFloat(row[0]);
        best.idx = sub_lo;
        best.have = true;
        i = 1;
    }
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    // reinterpret_cast: raw buffer/ABI pointer conversion
    const auto* hrow = reinterpret_cast<const float16_t*>(row);
    __fp16 best_h = static_cast<__fp16>(best.val);
    for (; i + 64 <= n; i += 64) {
        if (i + 128 <= n) {
            __builtin_prefetch(hrow + i + 128, 0, 0);
        }
        const float16x8_t m01 = vmaxnmq_f16(vld1q_f16(hrow + i), vld1q_f16(hrow + i + 8));
        const float16x8_t m23 = vmaxnmq_f16(vld1q_f16(hrow + i + 16), vld1q_f16(hrow + i + 24));
        const float16x8_t m45 = vmaxnmq_f16(vld1q_f16(hrow + i + 32), vld1q_f16(hrow + i + 40));
        const float16x8_t m67 = vmaxnmq_f16(vld1q_f16(hrow + i + 48), vld1q_f16(hrow + i + 56));
        const float16_t bmax = vmaxnmvq_f16(vmaxnmq_f16(vmaxnmq_f16(m01, m23), vmaxnmq_f16(m45, m67)));
        if (bmax > best_h) {
            ScanFp16BlockTail(row, sub_lo, i, i + 64, best);
            best_h = static_cast<__fp16>(best.val);
        }
    }
#elif defined(__aarch64__)
    for (; i + 64 <= n; i += 64) {
        float32x4_t vmax0 = vdupq_n_f32(best.val);
        float32x4_t vmax1 = vmax0;
        for (std::size_t k = 0; k < 64; k += 8) {
            const float16x8_t vh = vreinterpretq_f16_u16(vld1q_u16(row + i + k));
            vmax0 = vmaxnmq_f32(vmax0, vcvt_f32_f16(vget_low_f16(vh)));
            vmax1 = vmaxnmq_f32(vmax1, vcvt_f32_f16(vget_high_f16(vh)));
        }
        if (vmaxnmvq_f32(vmaxnmq_f32(vmax0, vmax1)) > best.val) {
            ScanFp16BlockTail(row, sub_lo, i, i + 64, best);
        }
    }
#endif
    ScanFp16BlockTail(row, sub_lo, i, n, best);
}

void ScanFp32BlockTail(const float* row, std::size_t sub_lo, std::size_t begin, std::size_t end, GreedyBest& best)
{
    for (std::size_t i = begin; i < end; ++i) {
        if (row[i] > best.val) {
            best.val = row[i];
            best.idx = sub_lo + i;
        }
    }
}

void ScanGreedyFp32Slice(const float* row, std::size_t sub_lo, std::size_t n, GreedyBest& best)
{
    std::size_t i = 0;
    if (!best.have) {
        best.val = row[0];
        best.idx = sub_lo;
        best.have = true;
        i = 1;
    }
#if defined(__aarch64__)
    for (; i + 64 <= n; i += 64) {
        float32x4_t vmax0 = vdupq_n_f32(best.val);
        float32x4_t vmax1 = vmax0;
        for (std::size_t k = 0; k < 64; k += 8) {
            vmax0 = vmaxnmq_f32(vmax0, vld1q_f32(row + i + k));
            vmax1 = vmaxnmq_f32(vmax1, vld1q_f32(row + i + k + 4));
        }
        if (vmaxnmvq_f32(vmaxnmq_f32(vmax0, vmax1)) > best.val) {
            ScanFp32BlockTail(row, sub_lo, i, i + 64, best);
        }
    }
#endif
    ScanFp32BlockTail(row, sub_lo, i, n, best);
}

void ScanGreedyBf16Slice(const uint16_t* row, std::size_t sub_lo, std::size_t n, GreedyBest& best)
{
    for (std::size_t i = 0; i < n; ++i) {
        const float value = BFloat16BitsToFloat(row[i]);
        if (!best.have || value > best.val) {
            best = {true, value, sub_lo + i};
        }
    }
}

void ScanGreedyShardRange(const GreedyShardView& view, std::size_t range_lo, std::size_t range_hi, GreedyBest* out)
{
    GreedyBest best;
    best.idx = range_lo;
    for (std::size_t s = 0; s < view.num_shards; ++s) {
        const std::size_t sub_lo = std::max(range_lo, view.starts[s]);
        const std::size_t sub_hi = std::min(range_hi, view.ends[s]);
        if (sub_lo >= sub_hi) {
            continue;
        }
        const std::size_t off = sub_lo - view.starts[s];
        const std::size_t n = sub_hi - sub_lo;
        if (view.dtype == DataType::FLOAT16) {
            ScanGreedyFp16Slice(static_cast<const uint16_t*>(view.row_ptrs[s]) + off, sub_lo, n, best);
        } else if (view.dtype == DataType::BFLOAT16) {
            ScanGreedyBf16Slice(static_cast<const uint16_t*>(view.row_ptrs[s]) + off, sub_lo, n, best);
        } else {
            ScanGreedyFp32Slice(static_cast<const float*>(view.row_ptrs[s]) + off, sub_lo, n, best);
        }
    }
    *out = best;
}

GreedyBest RunParallelGreedyScan(const GreedyShardView& view, std::size_t total_candidates)
{
    GreedyBest best;
    if (total_candidates <= 262144U) {
        ScanGreedyShardRange(view, 0, total_candidates, &best);
        return best;
    }
    auto& pool = SharedArgmaxPool();
    const int nt = pool.TotalThreads();
    std::array<GreedyBest, 8> results{};
    pool.Run([&view, total_candidates, &results](int tid, int nthreads) {
        const std::size_t lo = (total_candidates * static_cast<std::size_t>(tid)) / static_cast<std::size_t>(nthreads);
        const std::size_t hi = (total_candidates * static_cast<std::size_t>(tid + 1)) /
                               static_cast<std::size_t>(nthreads);
        ScanGreedyShardRange(view, lo, hi, &results[static_cast<std::size_t>(tid)]);
    });
    for (int t = 0; t < nt; ++t) {
        const auto& r = results[static_cast<std::size_t>(t)];
        if (!r.have) {
            continue;
        }
        if (!best.have || r.val > best.val || (r.val == best.val && r.idx < best.idx)) {
            best = r;
        }
    }
    return best;
}

Status ValidateLogitsShards(const std::vector<ITensorBuffer*>& shards, int slot, DataType* out_dtype,
                            std::vector<std::size_t>* shard_vocabs, std::size_t* total_vocab)
{
    DataType dtype = DataType::RESERVED;
    std::size_t rows_common = 0;
    *total_vocab = 0;
    shard_vocabs->clear();
    shard_vocabs->reserve(shards.size());
    for (std::size_t s = 0; s < shards.size(); ++s) {
        ITensorBuffer* buf = shards[s];
        if (!buf || !buf->GetData()) {
            return Status::FAILURE;
        }
        const TensorDesc& desc = buf->GetTensorDesc();
        if (s == 0) {
            dtype = desc.dataType;
            if (!IsFloatingLogitType(dtype)) {
                return Status::INVALID_ARGUMENT;
            }
        } else if (desc.dataType != dtype) {
            return Status::INVALID_ARGUMENT;
        }
        const std::size_t elem_b = DataTypeSize(dtype);
        const std::size_t bytes = buf->GetSize();
        if (bytes == 0 || bytes % elem_b != 0) {
            return Status::INVALID_ARGUMENT;
        }
        std::size_t sv = 0;
        if (const Status st = ResolveLogitsWidth(desc, bytes / elem_b, slot, sv); !st.ok()) {
            return st;
        }
        const std::size_t rows = (bytes / elem_b) / sv;
        if (s == 0) {
            rows_common = rows;
        } else if (rows != rows_common) {
            return Status::INVALID_ARGUMENT;
        }
        shard_vocabs->push_back(sv);
        *total_vocab += sv;
    }
    *out_dtype = dtype;
    return Status::SUCCESS;
}

Status TrySampleShardedDirectGreedy(const std::vector<ITensorBuffer*>& shards,
                                    const std::vector<std::size_t>& shard_vocabs, int slot,
                                    const DirectGreedyInput& base, TokenId* out)
{
    std::vector<const void*> ptrs(shards.size());
    const std::size_t elem_b = DataTypeSize(base.dtype);
    for (std::size_t s = 0; s < shards.size(); ++s) {
        const std::size_t byte_off = static_cast<std::size_t>(slot) * shard_vocabs[s] * elem_b;
        ptrs[s] = static_cast<const uint8_t*>(shards[s]->GetData()) + byte_off;
    }
    DirectGreedyInput greedy_in = base;
    greedy_in.shards = {ptrs.data(), shard_vocabs.data(), shards.size()};
    return TrySampleDirectGreedy(greedy_in, out);
}

} // namespace

Status Sampler::SampleShardedGreedyRowData(const ShardRows& shards, DataType dtype, TokenId* out,
                                           std::size_t vocab_limit)
{
    if (!shards.data || !shards.widths || shards.count == 0 || !out || !IsFloatingLogitType(dtype)) {
        return Status::INVALID_ARGUMENT;
    }
    constexpr std::size_t STACK_SHARDS = 8;
    std::array<std::size_t, STACK_SHARDS> stack_starts{};
    std::array<std::size_t, STACK_SHARDS> stack_ends{};
    std::vector<std::size_t> heap_starts;
    std::vector<std::size_t> heap_ends;
    std::size_t* shard_starts = stack_starts.data();
    std::size_t* shard_ends = stack_ends.data();
    if (shards.count > STACK_SHARDS) {
        heap_starts.resize(shards.count);
        heap_ends.resize(shards.count);
        shard_starts = heap_starts.data();
        shard_ends = heap_ends.data();
    }
    std::size_t total_candidates = 0;
    for (std::size_t s = 0; s < shards.count; ++s) {
        if (!shards.data[s]) {
            return Status::FAILURE;
        }
        std::size_t w = shards.widths[s];
        if (vocab_limit > 0) {
            w = (total_candidates >= vocab_limit) ? 0 : std::min(w, vocab_limit - total_candidates);
        }
        shard_starts[s] = total_candidates;
        total_candidates += w;
        shard_ends[s] = total_candidates;
    }
    if (total_candidates == 0) {
        return Status::INVALID_ARGUMENT;
    }
    const GreedyShardView view{shards.data, shard_starts, shard_ends, shards.count, dtype};
    const GreedyBest best = RunParallelGreedyScan(view, total_candidates);
    if (!best.have) {
        return Status::INVALID_ARGUMENT;
    }
    *out = static_cast<TokenId>(best.idx);
    return Status::SUCCESS;
}

Status Sampler::SampleSharded(const std::vector<ITensorBuffer*>& shards, int slot, const SamplingParams& params,
                              const std::vector<TokenId>& generated_ids, TokenId* out)
{
    RandomState random;
    return SampleSharded(shards, slot, params, {generated_ids, random}, out);
}

Status Sampler::SampleSharded(const std::vector<ITensorBuffer*>& shards, int slot, const SamplingParams& params,
                              const RequestState& request, TokenId* out)
{
    if (!out || slot < 0 || shards.empty()) {
        return Status::INVALID_ARGUMENT;
    }
    if (shards.size() == 1) {
        return shards[0] ? Sample(*shards[0], slot, params, request, out) : Status::FAILURE;
    }
    DataType dtype = DataType::RESERVED;
    std::vector<std::size_t> shard_vocabs;
    std::size_t total_vocab = 0;
    if (const Status st = ValidateLogitsShards(shards, slot, &dtype, &shard_vocabs, &total_vocab); !st.ok()) {
        return st;
    }
    const std::size_t candidates = (vocab_size_ == 0) ? total_vocab : vocab_size_;
    if (candidates > total_vocab) {
        return Status::INVALID_ARGUMENT;
    }
    const auto cfg = BuildSamplerConfig(params);
    if (!cfg.do_sample || params.temperature <= 0.0f) {
        const DirectGreedyInput base{{}, dtype, candidates, cfg.repetition_penalty, &request.generated_ids};
        const Status st = TrySampleShardedDirectGreedy(shards, shard_vocabs, slot, base, out);
        if (st.code != Status::NOT_FOUND) {
            return st;
        }
    }
    SamplerInputs in;
    in.logits.resize(candidates);
    std::size_t offset = 0;
    for (std::size_t s = 0; s < shards.size() && offset < candidates; ++s) {
        const std::size_t sv = shard_vocabs[s];
        const std::size_t take = std::min(sv, candidates - offset);
        const auto row = ReadLogitsRow(shards[s]->GetData(), dtype, static_cast<std::size_t>(slot) * sv, take);
        std::copy(row.begin(), row.end(), in.logits.begin() + static_cast<std::ptrdiff_t>(offset));
        offset += take;
    }
    if (cfg.repetition_penalty.has_value() && !request.generated_ids.empty()) {
        in.generated_ids.assign(request.generated_ids.begin(), request.generated_ids.end());
    }
    const SamplerOutput res = SampleWithState(std::move(in), cfg, request.random);
    *out = static_cast<TokenId>(res.next_token_id);
    return Status::SUCCESS;
}

} // namespace cann_local_lm::engine
