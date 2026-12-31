// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "core/component/dspark_speculator/dspark_speculator.h"
#include "securec.h"

#include "core/component/text_embedding/text_embedding.h"
#include "core/tensor_manager.h"
#include "infra/log.h"
#include "infra/worker_affinity.h"
#include "utils/data_type_utils.h"
#include "utils/perf_timer.h"
#include "tensor/nd_tensor_buffer.h"

#include <algorithm>
#include <atomic>
#include <cfenv>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <ctime>
#include <sched.h>
#include <thread>
#include <array>

#if defined(__ARM_FEATURE_DOTPROD) || (defined(__aarch64__) && defined(__ARM_NEON))
#include <arm_neon.h>
#endif

namespace cann_local_lm::engine {
namespace {

constexpr std::size_t MARKOV_PRUNE_BLOCK = 256U;
constexpr std::size_t MARKOV_MAX_SHARDS = 8U;

struct MarkovShardView {
    std::size_t num_shards = 0;
    bool has_logits = false;
    DataType dt = DataType::FLOAT32;
    std::array<const void*, MARKOV_MAX_SHARDS> ptrs{};
    std::array<std::size_t, MARKOV_MAX_SHARDS> starts{};
    std::array<std::size_t, MARKOV_MAX_SHARDS> ends{};
};

int32_t DotI8(const int8_t* a, const int8_t* b, int rank)
{
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc = vdupq_n_s32(0);
    int i = 0;
    for (; i + 16 <= rank; i += 16) {
        acc = vdotq_s32(acc, vld1q_s8(a + i), vld1q_s8(b + i));
    }
    int32_t sum = vaddvq_s32(acc);
    for (; i < rank; ++i) {
        sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return sum;
#elif defined(__aarch64__) && defined(__ARM_NEON)
    int32x4_t acc = vdupq_n_s32(0);
    int i = 0;
    for (; i + 16 <= rank; i += 16) {
        const int8x16_t va = vld1q_s8(a + i);
        const int8x16_t vb = vld1q_s8(b + i);
        const int16x8_t p0 = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
        const int16x8_t p1 = vmull_s8(vget_high_s8(va), vget_high_s8(vb));
        acc = vpadalq_s16(acc, vaddq_s16(p0, p1));
    }
    int32_t sum = vaddvq_s32(acc);
    for (; i < rank; ++i) {
        sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return sum;
#else
    int32_t sum = 0;
    for (int i = 0; i < rank; ++i) {
        sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return sum;
#endif
}

void LoadFp16RowRank256(const uint16_t* row, float* out_f32)
{
#if defined(__aarch64__) && defined(__ARM_NEON)
    for (int i = 0; i < DSPARK_DEFAULT_MARKOV_RANK; i += 8) {
        const float16x8_t vh = vreinterpretq_f16_u16(vld1q_u16(row + i));
        vst1q_f32(out_f32 + i, vcvt_f32_f16(vget_low_f16(vh)));
        vst1q_f32(out_f32 + i + 4, vcvt_f32_f16(vget_high_f16(vh)));
    }
#else
    for (int i = 0; i < DSPARK_DEFAULT_MARKOV_RANK; ++i) {
        out_f32[i] = HalfBitsToFloat(row[i]);
    }
#endif
}

float ComputeFp16RowL2NormRank256(const uint16_t* row)
{
    double sum_sq = 0.0;
    for (int i = 0; i < DSPARK_DEFAULT_MARKOV_RANK; ++i) {
        const double v = static_cast<double>(HalfBitsToFloat(row[i]));
        sum_sq += v * v;
    }
    return static_cast<float>(std::sqrt(sum_sq));
}

float ComputeF32RowL2NormRank256(const float* row)
{
    double sum_sq = 0.0;
    for (int i = 0; i < DSPARK_DEFAULT_MARKOV_RANK; ++i) {
        const double v = static_cast<double>(row[i]);
        sum_sq += v * v;
    }
    return static_cast<float>(std::sqrt(sum_sq));
}

float DotFp16F32Rank256(const uint16_t* w2_row, const float* query_f32)
{
#if defined(__aarch64__) && defined(__ARM_NEON)
    __builtin_prefetch(w2_row + 128, 0, 0);
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);
    for (int i = 0; i < DSPARK_DEFAULT_MARKOV_RANK; i += 16) {
        const float16x8_t vh0 = vreinterpretq_f16_u16(vld1q_u16(w2_row + i));
        const float16x8_t vh1 = vreinterpretq_f16_u16(vld1q_u16(w2_row + i + 8));
        acc0 = vfmaq_f32(acc0, vcvt_f32_f16(vget_low_f16(vh0)), vld1q_f32(query_f32 + i));
        acc1 = vfmaq_f32(acc1, vcvt_f32_f16(vget_high_f16(vh0)), vld1q_f32(query_f32 + i + 4));
        acc2 = vfmaq_f32(acc2, vcvt_f32_f16(vget_low_f16(vh1)), vld1q_f32(query_f32 + i + 8));
        acc3 = vfmaq_f32(acc3, vcvt_f32_f16(vget_high_f16(vh1)), vld1q_f32(query_f32 + i + 12));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc2), vaddq_f32(acc1, acc3)));
#else
    float acc = 0.0f;
    for (int i = 0; i < DSPARK_DEFAULT_MARKOV_RANK; ++i) {
        acc += HalfBitsToFloat(w2_row[i]) * query_f32[i];
    }
    return acc;
#endif
}

float ReadShardLogitF32(const MarkovShardView& view, std::size_t v)
{
    if (!view.has_logits) {
        return 0.0f;
    }
    for (std::size_t s = 0; s < view.num_shards; ++s) {
        if (v >= view.starts[s] && v < view.ends[s] && view.ptrs[s] != nullptr) {
            const std::size_t idx = v - view.starts[s];
            if (view.dt == DataType::FLOAT16) {
                return HalfBitsToFloat(static_cast<const uint16_t*>(view.ptrs[s])[idx]);
            }
            if (view.dt == DataType::FLOAT32) {
                return static_cast<const float*>(view.ptrs[s])[idx];
            }
            return 0.0f;
        }
    }
    return 0.0f;
}

float ComputeFp16SpanMax(const uint16_t* p, std::size_t n, float bmax)
{
    std::size_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    float16x8_t vmax0 = vreinterpretq_f16_u16(vdupq_n_u16(0xFC00U));
    float16x8_t vmax1 = vmax0;
    float16x8_t vmax2 = vmax0;
    float16x8_t vmax3 = vmax0;
    for (; i + 32U <= n; i += 32U) {
        __builtin_prefetch(p + i + 64U, 0, 0);
        vmax0 = vmaxnmq_f16(vmax0, vreinterpretq_f16_u16(vld1q_u16(p + i)));
        vmax1 = vmaxnmq_f16(vmax1, vreinterpretq_f16_u16(vld1q_u16(p + i + 8U)));
        vmax2 = vmaxnmq_f16(vmax2, vreinterpretq_f16_u16(vld1q_u16(p + i + 16U)));
        vmax3 = vmaxnmq_f16(vmax3, vreinterpretq_f16_u16(vld1q_u16(p + i + 24U)));
    }
    for (; i + 8U <= n; i += 8U) {
        vmax0 = vmaxnmq_f16(vmax0, vreinterpretq_f16_u16(vld1q_u16(p + i)));
    }
    const float16x8_t vmax_all = vmaxnmq_f16(vmaxnmq_f16(vmax0, vmax1), vmaxnmq_f16(vmax2, vmax3));
    if (n >= 8U) {
        bmax = std::max(bmax, static_cast<float>(vmaxnmvq_f16(vmax_all)));
    }
#elif defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t vmax0 = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    float32x4_t vmax1 = vmax0;
    for (; i + 16U <= n; i += 16U) {
        __builtin_prefetch(p + i + 64U, 0, 0);
        const float16x8_t h0 = vreinterpretq_f16_u16(vld1q_u16(p + i));
        const float16x8_t h1 = vreinterpretq_f16_u16(vld1q_u16(p + i + 8U));
        vmax0 = vmaxq_f32(vmax0, vmaxq_f32(vcvt_f32_f16(vget_low_f16(h0)), vcvt_f32_f16(vget_high_f16(h0))));
        vmax1 = vmaxq_f32(vmax1, vmaxq_f32(vcvt_f32_f16(vget_low_f16(h1)), vcvt_f32_f16(vget_high_f16(h1))));
    }
    for (; i + 8U <= n; i += 8U) {
        const float16x8_t h0 = vreinterpretq_f16_u16(vld1q_u16(p + i));
        vmax0 = vmaxq_f32(vmax0, vmaxq_f32(vcvt_f32_f16(vget_low_f16(h0)), vcvt_f32_f16(vget_high_f16(h0))));
    }
    bmax = std::max(bmax, vmaxvq_f32(vmaxq_f32(vmax0, vmax1)));
#endif
    for (; i < n; ++i) {
        bmax = std::max(bmax, HalfBitsToFloat(p[i]));
    }
    return bmax;
}

float ComputeF32SpanMax(const float* p, std::size_t n, float bmax)
{
    std::size_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t vmax0 = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    float32x4_t vmax1 = vmax0;
    for (; i + 8U <= n; i += 8U) {
        vmax0 = vmaxq_f32(vmax0, vld1q_f32(p + i));
        vmax1 = vmaxq_f32(vmax1, vld1q_f32(p + i + 4U));
    }
    bmax = std::max(bmax, vmaxvq_f32(vmaxq_f32(vmax0, vmax1)));
#endif
    for (; i < n; ++i) {
        bmax = std::max(bmax, p[i]);
    }
    return bmax;
}

float ComputeShardBlockMax(const MarkovShardView& view, std::size_t lo, std::size_t hi)
{
    float bmax = -std::numeric_limits<float>::infinity();
    if (!view.has_logits || lo >= hi) {
        return bmax;
    }
    for (std::size_t s = 0; s < view.num_shards; ++s) {
        const std::size_t sub_lo = std::max(lo, view.starts[s]);
        const std::size_t sub_hi = std::min(hi, view.ends[s]);
        if (sub_lo >= sub_hi || !view.ptrs[s]) {
            continue;
        }
        const std::size_t n = sub_hi - sub_lo;
        const std::size_t off = sub_lo - view.starts[s];
        if (view.dt == DataType::FLOAT16) {
            bmax = ComputeFp16SpanMax(static_cast<const uint16_t*>(view.ptrs[s]) + off, n, bmax);
        } else if (view.dt == DataType::FLOAT32) {
            bmax = ComputeF32SpanMax(static_cast<const float*>(view.ptrs[s]) + off, n, bmax);
        }
    }
    return bmax;
}

struct MarkovBest {
    float val = -std::numeric_limits<float>::infinity();
    std::size_t idx = 0U;
};

void UpdateFp16SpanArgmax(const uint16_t* p, std::size_t sub_lo, std::size_t n, MarkovBest* best)
{
    for (std::size_t i = 0; i < n; ++i) {
        const float val = HalfBitsToFloat(p[i]);
        if (val > best->val) {
            best->val = val;
            best->idx = sub_lo + i;
        }
    }
}

void UpdateF32SpanArgmax(const float* p, std::size_t sub_lo, std::size_t n, MarkovBest* best)
{
    for (std::size_t i = 0; i < n; ++i) {
        if (p[i] > best->val) {
            best->val = p[i];
            best->idx = sub_lo + i;
        }
    }
}

std::size_t FindShardBlockArgmax(const MarkovShardView& view, std::size_t lo, std::size_t hi)
{
    MarkovBest best{-std::numeric_limits<float>::infinity(), lo};
    for (std::size_t s = 0; s < view.num_shards; ++s) {
        const std::size_t sub_lo = std::max(lo, view.starts[s]);
        const std::size_t sub_hi = std::min(hi, view.ends[s]);
        if (sub_lo >= sub_hi || !view.ptrs[s]) {
            continue;
        }
        const std::size_t off = sub_lo - view.starts[s];
        const std::size_t n = sub_hi - sub_lo;
        if (view.dt == DataType::FLOAT16) {
            UpdateFp16SpanArgmax(static_cast<const uint16_t*>(view.ptrs[s]) + off, sub_lo, n, &best);
        } else if (view.dt == DataType::FLOAT32) {
            UpdateF32SpanArgmax(static_cast<const float*>(view.ptrs[s]) + off, sub_lo, n, &best);
        }
    }
    return best.idx;
}

struct MarkovEvalCtx {
    const uint16_t* w2_half = nullptr;
    const float* w2_row_bound = nullptr;
    const float* query_f32 = nullptr;
    float w1_norm = 0.0f;
    const MarkovShardView* view = nullptr;
};

void EvalMarkovCandidate(const MarkovEvalCtx& ctx, std::size_t v, float base, MarkovBest* best)
{
    if (base + ctx.w1_norm * ctx.w2_row_bound[v] < best->val) {
        return;
    }
    const float val = base + DotFp16F32Rank256(ctx.w2_half + v * static_cast<std::size_t>(DSPARK_DEFAULT_MARKOV_RANK),
                                               ctx.query_f32);
    if (val > best->val || (val == best->val && v < best->idx)) {
        best->val = val;
        best->idx = v;
    }
}

void EvalMarkovFp16ShardSpan(const MarkovEvalCtx& ctx, const uint16_t* p, std::size_t sub_lo, std::size_t n,
                             MarkovBest* best)
{
    std::size_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t vw1 = vdupq_n_f32(ctx.w1_norm);
    float32x4_t vbest = vdupq_n_f32(best->val);
    for (; i + 8U <= n; i += 8U) {
        const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(p + i));
        const std::size_t v0 = sub_lo + i;
        const float32x4_t b0 = vcvt_f32_f16(vget_low_f16(h));
        const float32x4_t b1 = vcvt_f32_f16(vget_high_f16(h));
        const float32x4_t u0 = vaddq_f32(b0, vmulq_f32(vw1, vld1q_f32(ctx.w2_row_bound + v0)));
        const float32x4_t u1 = vaddq_f32(b1, vmulq_f32(vw1, vld1q_f32(ctx.w2_row_bound + v0 + 4U)));
        const uint32x4_t m0 = vcgeq_f32(u0, vbest);
        const uint32x4_t m1 = vcgeq_f32(u1, vbest);
        if ((vmaxvq_u32(m0) | vmaxvq_u32(m1)) == 0U) {
            continue;
        }
        uint32_t mask_lanes[8];
        vst1q_u32(mask_lanes, m0);
        vst1q_u32(mask_lanes + 4, m1);
        float base8[8];
        vst1q_f32(base8, b0);
        vst1q_f32(base8 + 4, b1);
        for (std::size_t k = 0; k < 8U; ++k) {
            if (mask_lanes[k] == 0U) {
                continue;
            }
            const float prev_best = best->val;
            EvalMarkovCandidate(ctx, v0 + k, base8[k], best);
            if (best->val != prev_best) {
                vbest = vdupq_n_f32(best->val);
            }
        }
    }
#endif
    for (; i < n; ++i) {
        EvalMarkovCandidate(ctx, sub_lo + i, HalfBitsToFloat(p[i]), best);
    }
}

void EvalMarkovBlockFp16Direct(const MarkovEvalCtx& ctx, std::size_t lo, std::size_t hi, MarkovBest* best)
{
    const MarkovShardView& view = *ctx.view;
    if (!view.has_logits) {
        for (std::size_t v = lo; v < hi; ++v) {
            EvalMarkovCandidate(ctx, v, 0.0f, best);
        }
        return;
    }
    for (std::size_t s = 0; s < view.num_shards; ++s) {
        const std::size_t sub_lo = std::max(lo, view.starts[s]);
        const std::size_t sub_hi = std::min(hi, view.ends[s]);
        if (sub_lo >= sub_hi || !view.ptrs[s]) {
            continue;
        }
        const std::size_t off = sub_lo - view.starts[s];
        const std::size_t n = sub_hi - sub_lo;
        if (view.dt == DataType::FLOAT16) {
            EvalMarkovFp16ShardSpan(ctx, static_cast<const uint16_t*>(view.ptrs[s]) + off, sub_lo, n, best);
        } else if (view.dt == DataType::FLOAT32) {
            const float* p = static_cast<const float*>(view.ptrs[s]) + off;
            for (std::size_t i = 0; i < n; ++i) {
                EvalMarkovCandidate(ctx, sub_lo + i, p[i], best);
            }
        }
    }
}

void QuantizeFp16RowI8(const uint16_t* row, int rank, int8_t* out_q, float* out_scale)
{
    float maxabs = 0.0f;
    for (int i = 0; i < rank; ++i) {
        const float v = std::fabs(HalfBitsToFloat(row[i]));
        if (v > maxabs) {
            maxabs = v;
        }
    }
    const float scale = std::max(maxabs / 127.0f, 1e-8f);
    for (int i = 0; i < rank; ++i) {
        const long q = std::lrintf(HalfBitsToFloat(row[i]) / scale);
        out_q[i] = static_cast<int8_t>(std::clamp<long>(q, -128L, 127L));
    }
    *out_scale = scale;
}

struct MappedFp16File {
    const uint16_t** mmap_ptr = nullptr;
    std::size_t* mmap_bytes = nullptr;
    int* fd = nullptr;
    std::vector<uint16_t>* fallback_vec = nullptr;
};

Status MapOrReadBinaryFp16(const std::string& path, std::size_t min_elems, const MappedFp16File& out)
{
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        CANN_LLM_LOGE("dspark.load_bin: failed to open '%s'", path.c_str());
        return Status::NOT_FOUND;
    }
    struct stat st {};
    const std::size_t min_bytes = min_elems * sizeof(uint16_t);
    if (::fstat(fd, &st) != 0 || st.st_size <= 0 || static_cast<std::size_t>(st.st_size) < min_bytes) {
        CANN_LLM_LOGE("dspark.load_bin: file '%s' too small (bytes=%lld, need>=%zu)", path.c_str(),
                      static_cast<long long>(st.st_size), min_bytes);
        ::close(fd);
        return Status::INVALID_ARGUMENT;
    }
    const std::size_t file_bytes = static_cast<std::size_t>(st.st_size);
    void* mapped = ::mmap(nullptr, file_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped != MAP_FAILED && mapped != nullptr) {
        *out.mmap_ptr = static_cast<const uint16_t*>(mapped);
        *out.mmap_bytes = file_bytes;
        *out.fd = fd;
        return Status::SUCCESS;
    }
    ::close(fd);
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return Status::FAILURE;
    }
    out.fallback_vec->resize(min_elems);
    // reinterpret_cast: raw buffer/ABI pointer conversion
    if (!ifs.read(reinterpret_cast<char*>(out.fallback_vec->data()), static_cast<std::streamsize>(min_bytes))) {
        out.fallback_vec->clear();
        return Status::FAILURE;
    }
    *out.mmap_ptr = nullptr;
    *out.mmap_bytes = 0;
    *out.fd = -1;
    return Status::SUCCESS;
}

} // namespace

struct DSparkSpeculator::MarkovWorkerPool {
    using TaskFn = std::function<void(int tid, int nthreads)>;

    explicit MarkovWorkerPool(int total_threads = 4);
    MarkovWorkerPool(const MarkovWorkerPool&) = delete;
    MarkovWorkerPool& operator=(const MarkovWorkerPool&) = delete;
    MarkovWorkerPool(MarkovWorkerPool&&) noexcept = delete;
    MarkovWorkerPool& operator=(MarkovWorkerPool&&) noexcept = delete;

    ~MarkovWorkerPool();

    int TotalThreads() const noexcept { return total_threads_; }

    void Run(const TaskFn& fn);

private:
    void WorkerLoop(int tid);
    void Stop();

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

DSparkSpeculator::MarkovWorkerPool::MarkovWorkerPool(int total_threads)
    : total_threads_(std::clamp(total_threads, 1, 8))
{
    workers_.reserve(total_threads_ - 1);
    try {
        for (int tid = 1; tid < total_threads_; ++tid) {
            workers_.emplace_back([this, tid]() { WorkerLoop(tid); });
        }
    } catch (...) {
        Stop();
        throw;
    }
}

DSparkSpeculator::MarkovWorkerPool::~MarkovWorkerPool() { Stop(); }

void DSparkSpeculator::MarkovWorkerPool::Stop()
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

void DSparkSpeculator::MarkovWorkerPool::Run(const TaskFn& fn)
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
        // local helper captures surrounding state
        done_cv_.wait(lk, [this]() { return pending_.load(std::memory_order_acquire) == 0; });
    }
}

void DSparkSpeculator::MarkovWorkerPool::WorkerLoop(int tid)
{
    static_cast<void>(ApplyConfiguredWorkerAffinity());
    std::size_t seen_gen = 0;
    for (;;) {
        std::unique_lock<std::mutex> lk(mu_);
        // local helper captures surrounding state
        cv_.wait(lk, [this, &seen_gen]() { return stop_ || gen_ != seen_gen; });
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

namespace {

struct MarkovSelectCtx {
    const uint16_t* w2_half = nullptr;
    const float* w2_row_bound = nullptr;
    const float* w2_blk_bound = nullptr;
    const float* query_f32 = nullptr;
    const MarkovShardView* view = nullptr;
    std::size_t vocab_size = 0;
    const float* row_blk_max = nullptr;
    std::size_t global_argmax = 0;
    DSparkSpeculator::MarkovWorkerPool* pool = nullptr;
};

void EvalSurvivingBlocksRange(const MarkovSelectCtx& sel, const MarkovEvalCtx& eval_ctx, const uint32_t* surv_blks,
                              std::pair<std::size_t, std::size_t> range, MarkovBest* best)
{
    for (std::size_t si = range.first; si < range.second; ++si) {
        const std::size_t b = surv_blks[si];
        const float b_logit = sel.row_blk_max ? sel.row_blk_max[b] : 0.0f;
        if (b_logit + eval_ctx.w1_norm * sel.w2_blk_bound[b] < best->val) {
            continue;
        }
        const std::size_t lo = b * MARKOV_PRUNE_BLOCK;
        const std::size_t hi = std::min(sel.vocab_size, lo + MARKOV_PRUNE_BLOCK);
        EvalMarkovBlockFp16Direct(eval_ctx, lo, hi, best);
    }
}

void EvalSurvivingBlocksParallel(const MarkovSelectCtx& sel, const MarkovEvalCtx& eval_ctx, const uint32_t* surv_blks,
                                 std::size_t n_surv, MarkovBest* best)
{
    const int nthreads_max = sel.pool->TotalThreads();
    std::array<MarkovBest, 8> t_best{};
    sel.pool->Run([&sel, &eval_ctx, &surv_blks, &t_best, n_surv, best](int tid, int nthreads) {
        MarkovBest local = *best;
        const std::size_t s_lo = (n_surv * static_cast<std::size_t>(tid)) / static_cast<std::size_t>(nthreads);
        const std::size_t s_hi = (n_surv * static_cast<std::size_t>(tid + 1)) / static_cast<std::size_t>(nthreads);
        EvalSurvivingBlocksRange(sel, eval_ctx, surv_blks, {s_lo, s_hi}, &local);
        t_best[static_cast<std::size_t>(tid)] = local;
    });
    for (int t = 0; t < nthreads_max; ++t) {
        const auto& tb = t_best[static_cast<std::size_t>(t)];
        if (tb.val > best->val || (tb.val == best->val && tb.idx < best->idx)) {
            *best = tb;
        }
    }
}

std::size_t CollectLinearSurvivingBlocks(const MarkovSelectCtx& sel, std::pair<std::size_t, std::size_t> num_and_arg,
                                         std::pair<float, float> norm_and_best, float n_floor, uint32_t* surv_blks)
{
    std::size_t n_surv = 0U;
    for (std::size_t b = 0; b < num_and_arg.first; ++b) {
        if (b == num_and_arg.second) {
            continue;
        }
        const float b_logit = sel.row_blk_max ? sel.row_blk_max[b] : 0.0f;
        if (b_logit >= n_floor && b_logit + norm_and_best.first * sel.w2_blk_bound[b] >= norm_and_best.second) {
            surv_blks[n_surv] = static_cast<uint32_t>(b);
            ++n_surv;
        }
    }
    return n_surv;
}

int SelectBestMarkovTokenFp16WithPrecomputedBlocks(const MarkovSelectCtx& sel)
{
    if (sel.vocab_size == 0U || !sel.w2_half) {
        return 0;
    }
    const std::size_t num_blks = (sel.vocab_size + MARKOV_PRUNE_BLOCK - 1U) / MARKOV_PRUNE_BLOCK;
    const float w1_norm = ComputeF32RowL2NormRank256(sel.query_f32);
    const std::size_t seed_idx = std::min(sel.global_argmax, sel.vocab_size - 1U);
    const float seed_logit = ReadShardLogitF32(*sel.view, seed_idx);
    const float n_floor = (sel.vocab_size >= 4096U && sel.view && sel.view->has_logits) ?
                              (seed_logit - 5.8f) :
                              -std::numeric_limits<float>::infinity();
    MarkovBest best{
        seed_logit + DotFp16F32Rank256(sel.w2_half + seed_idx * static_cast<std::size_t>(DSPARK_DEFAULT_MARKOV_RANK),
                                       sel.query_f32),
        seed_idx};
    const MarkovEvalCtx eval_ctx{sel.w2_half, sel.w2_row_bound, sel.query_f32, w1_norm, sel.view};
    const std::size_t arg_blk = seed_idx / MARKOV_PRUNE_BLOCK;
    if (arg_blk < num_blks) {
        const std::size_t lo = arg_blk * MARKOV_PRUNE_BLOCK;
        EvalMarkovBlockFp16Direct(eval_ctx, lo, std::min(sel.vocab_size, lo + MARKOV_PRUNE_BLOCK), &best);
    }

    uint32_t stack_surv[1024];
    std::vector<uint32_t> heap_surv;
    uint32_t* surv_blks = stack_surv;
    if (num_blks > 1024U) {
        heap_surv.resize(num_blks);
        surv_blks = heap_surv.data();
    }
    const std::size_t n_surv = CollectLinearSurvivingBlocks(sel, {num_blks, arg_blk}, {w1_norm, best.val}, n_floor,
                                                            surv_blks);
    if (n_surv == 0U) {
        return static_cast<int>(best.idx);
    }
    if (n_surv <= 6U || sel.pool == nullptr || sel.pool->TotalThreads() <= 1) {
        EvalSurvivingBlocksRange(sel, eval_ctx, surv_blks, {0U, n_surv}, &best);
        return static_cast<int>(best.idx);
    }
    EvalSurvivingBlocksParallel(sel, eval_ctx, surv_blks, n_surv, &best);
    return static_cast<int>(best.idx);
}

} // namespace

DSparkSpeculator::DSparkSpeculator() = default;
DSparkSpeculator::~DSparkSpeculator() { Shutdown(); }

void DSparkSpeculator::ResetMarkovState()
{
    if (w1_mmap_ptr_ != nullptr && w1_mmap_bytes_ > 0) {
        ::munmap(const_cast<uint16_t*>(w1_mmap_ptr_), w1_mmap_bytes_);
    }
    w1_mmap_ptr_ = nullptr;
    w1_mmap_bytes_ = 0;
    if (w1_mmap_fd_ >= 0) {
        ::close(w1_mmap_fd_);
        w1_mmap_fd_ = -1;
    }
    w1_fp16_.clear();
    w2_q_.clear();
    w2_row_bound_.clear();
    w2_blk_bound_.clear();
    markov_blk_max_.clear();
    w2_half_.clear();
    if (w2_half_mapped_ != nullptr) {
        ::munmap(const_cast<uint16_t*>(w2_half_mapped_), w2_half_mapped_bytes_);
    }
    if (w2_half_mapped_fd_ >= 0) {
        ::close(w2_half_mapped_fd_);
    }
    w2_half_mapped_ = nullptr;
    w2_half_mapped_bytes_ = 0;
    w2_half_mapped_fd_ = -1;
    markov_bias_cache_.clear();
    draft_logits_storage_.reset();
    draft_logits_storage_bytes_ = 0;
    prune_pool_.reset();
    w2_scale_.clear();
}

void DSparkSpeculator::Shutdown()
{
    WaitAsyncCpuJob();
    {
        std::lock_guard<std::mutex> lock(markov_mutex_);
        markov_stop_ = true;
    }
    markov_condition_.notify_all();
    if (markov_worker_.joinable()) {
        markov_worker_.join();
    }
    markov_stop_ = false;
    markov_done_ = true;
    markov_job_ = {};
    DetachContextState();
    if (prefill_ctx_exec_) {
        static_cast<void>(prefill_ctx_exec_->Unload());
        prefill_ctx_exec_.reset();
    }
    if (context_exec_) {
        static_cast<void>(context_exec_->Unload());
        context_exec_.reset();
    }
    if (draft_exec_) {
        static_cast<void>(draft_exec_->Unload());
        draft_exec_.reset();
    }
    ResetMarkovState();
    draft_kv_inputs_.clear();
    draft_kv_len_ = 0;
    draft_kv_synced_target_len_ = 0;
    draft_kv_neural_blocked_ = false;
    draft_kv_resident_attempted_ = false;
    draft_tail_active_ = false;
    draft_sink_len_ = 0;
    draft_tail_start_ = 0;
    draft_tail_cap_ = 0;
    prefill_ctx_seq_len_ = 0;
}

void DSparkSpeculator::LoadContextStateMetadata(const ContextState& state) noexcept
{
    draft_kv_len_ = state.draft_kv_len;
    draft_tail_active_ = state.draft_tail_active;
    draft_sink_len_ = state.draft_sink_len;
    draft_tail_start_ = state.draft_tail_start;
    draft_tail_cap_ = state.draft_tail_cap;
    draft_kv_synced_target_len_ = state.draft_kv_synced_target_len;
    draft_kv_neural_blocked_ = state.draft_kv_neural_blocked;
    draft_kv_resident_attempted_ = state.draft_kv_resident_attempted;
    last_step_used_neural_draft_ = state.last_step_used_neural_draft;
    deferred_ctx_offset_ = state.deferred_ctx_offset;
    deferred_ctx_rows_ = state.deferred_ctx_rows;
    deferred_ctx_taps_ = state.deferred_ctx_taps;
}

void DSparkSpeculator::SaveContextStateMetadata(ContextState* state) noexcept
{
    if (!state) {
        return;
    }
    state->draft_kv_len = draft_kv_len_;
    state->draft_tail_active = draft_tail_active_;
    state->draft_sink_len = draft_sink_len_;
    state->draft_tail_start = draft_tail_start_;
    state->draft_tail_cap = draft_tail_cap_;
    state->draft_kv_synced_target_len = draft_kv_synced_target_len_;
    state->draft_kv_neural_blocked = draft_kv_neural_blocked_;
    state->draft_kv_resident_attempted = draft_kv_resident_attempted_;
    state->last_step_used_neural_draft = last_step_used_neural_draft_;
    state->deferred_ctx_offset = deferred_ctx_offset_;
    state->deferred_ctx_rows = deferred_ctx_rows_;
    state->deferred_ctx_taps = deferred_ctx_taps_;
}

void DSparkSpeculator::ResetLiveContextMetadata() noexcept
{
    draft_kv_len_ = 0;
    draft_tail_active_ = false;
    draft_sink_len_ = 0;
    draft_tail_start_ = 0;
    draft_tail_cap_ = 0;
    draft_kv_synced_target_len_ = 0;
    draft_kv_neural_blocked_ = false;
    draft_kv_resident_attempted_ = false;
    last_step_used_neural_draft_ = false;
    deferred_ctx_offset_ = 0;
    deferred_ctx_rows_ = 0;
    deferred_ctx_taps_.clear();
}

Status DSparkSpeculator::RebindDraftKvTensors(const std::vector<std::shared_ptr<ITensorBuffer>>& tensors)
{
    if (!HasDraftKvInputs()) {
        return Status::SUCCESS;
    }
    if (tensors.size() != draft_kv_inputs_.size()) {
        CANN_LLM_LOGE("dspark.ctx: draft KV tensor count mismatch (got=%zu, expect=%zu)", tensors.size(),
                      draft_kv_inputs_.size());
        return Status::INVALID_ARGUMENT;
    }
    for (std::size_t s = 0; s < draft_kv_inputs_.size(); ++s) {
        if (!tensors[s]) {
            CANN_LLM_LOGE("dspark.ctx: draft KV tensor slot %zu is null", s);
            return Status::INVALID_ARGUMENT;
        }
    }
    for (std::size_t s = 0; s < draft_kv_inputs_.size(); ++s) {
        if (const Status st = draft_exec_->ReplaceInputTensor(draft_kv_inputs_[s], tensors[s]); !st.ok()) {
            return st;
        }
    }
    return Status::SUCCESS;
}

Status DSparkSpeculator::CreateContextState(std::shared_ptr<ContextState>* out) const
{
    if (!out) {
        return Status::INVALID_ARGUMENT;
    }
    *out = nullptr;
    if (!cfg_.enabled || !HasDraftKvInputs()) {
        return Status::SUCCESS;
    }
    auto state = std::make_shared<ContextState>();
    state->draft_kv_tensors.reserve(draft_kv_inputs_.size());
    const auto& in_descs = draft_exec_->InputDescs();
    const int model_id = static_cast<int>(draft_exec_->ModelId());
    std::size_t total_bytes = 0;
    for (std::size_t idx : draft_kv_inputs_) {
        if (idx >= in_descs.size()) {
            return Status::INVALID_STATE;
        }
        std::shared_ptr<ITensorBuffer> tensor;
        if (const Status st = TensorManager::Instance().CreateTensor(in_descs[idx], model_id, &tensor); !st.ok()) {
            CANN_LLM_LOGE("dspark.ctx: failed to allocate draft KV slot %zu (st=%d)", idx, st.code);
            return st;
        }
        if (!tensor) {
            return Status::FAILURE;
        }
        if (tensor->GetData() && tensor->GetSize() > 0 &&
            memset_s(tensor->GetData(), tensor->GetSize(), 0, tensor->GetSize()) != EOK) {
            return Status::FAILURE;
        }
        total_bytes += tensor->GetSize();
        state->draft_kv_tensors.push_back(std::move(tensor));
    }
    CANN_LLM_LOGI("dspark.ctx: allocated per-context draft KV (slots=%zu, bytes=%zu)", state->draft_kv_tensors.size(),
                  total_bytes);
    *out = std::move(state);
    return Status::SUCCESS;
}

Status DSparkSpeculator::BindContextState(std::shared_ptr<ContextState> state)
{
    if (!cfg_.enabled) {
        return Status::SUCCESS;
    }
    if (HasDraftKvInputs() && !state) {
        return Status::INVALID_ARGUMENT;
    }
    WaitAsyncCpuJob();
    if (state && active_context_state_.get() == state.get()) {
        return Status::SUCCESS;
    }
    if (active_context_state_) {
        if (deferred_ctx_rows_ > 0) {
            static_cast<void>(FlushDeferredContextTaps());
        }
        SaveContextStateMetadata(active_context_state_.get());
    }
    if (!state) {
        active_context_state_.reset();
        ResetLiveContextMetadata();
        return Status::SUCCESS;
    }
    if (const Status st = RebindDraftKvTensors(state->draft_kv_tensors); !st.ok()) {
        return st;
    }
    LoadContextStateMetadata(*state);
    active_context_state_ = std::move(state);
    return Status::SUCCESS;
}

void DSparkSpeculator::DetachContextState()
{
    WaitAsyncCpuJob();
    if (active_context_state_) {
        if (deferred_ctx_rows_ > 0) {
            static_cast<void>(FlushDeferredContextTaps());
        }
        SaveContextStateMetadata(active_context_state_.get());
        active_context_state_.reset();
    }
    if (draft_exec_ && !draft_kv_inputs_.empty()) {
        for (std::size_t idx : draft_kv_inputs_) {
            static_cast<void>(draft_exec_->ReplaceInputTensor(idx, nullptr));
        }
    }
    ResetLiveContextMetadata();
}

void DSparkSpeculator::SyncActiveContextState() noexcept
{
    if (!active_context_state_) {
        return;
    }
    active_context_state_->draft_kv_len = draft_kv_len_;
    active_context_state_->draft_tail_active = draft_tail_active_;
    active_context_state_->draft_sink_len = draft_sink_len_;
    active_context_state_->draft_tail_start = draft_tail_start_;
    active_context_state_->draft_tail_cap = draft_tail_cap_;
    active_context_state_->draft_kv_synced_target_len = draft_kv_synced_target_len_;
    active_context_state_->draft_kv_neural_blocked = draft_kv_neural_blocked_;
    active_context_state_->draft_kv_resident_attempted = draft_kv_resident_attempted_;
    active_context_state_->last_step_used_neural_draft = last_step_used_neural_draft_;
}

DSparkSpeculator::ContextSnapshot DSparkSpeculator::SnapshotContextState(const ContextState& state) noexcept
{
    ContextSnapshot snap;
    snap.draft_kv_len = state.draft_kv_len;
    snap.draft_tail_active = state.draft_tail_active;
    snap.draft_sink_len = state.draft_sink_len;
    snap.draft_tail_start = state.draft_tail_start;
    snap.draft_tail_cap = state.draft_tail_cap;
    snap.draft_kv_synced_target_len = state.draft_kv_synced_target_len;
    snap.draft_kv_neural_blocked = state.draft_kv_neural_blocked;
    return snap;
}

void DSparkSpeculator::RestoreContextState(ContextState* state, const ContextSnapshot& snapshot) noexcept
{
    if (!state) {
        return;
    }
    const bool is_active = (active_context_state_.get() == state);
    if (is_active) {
        WaitAsyncCpuJob();
        draft_kv_len_ = snapshot.draft_kv_len;
        draft_tail_active_ = snapshot.draft_tail_active;
        draft_sink_len_ = snapshot.draft_sink_len;
        draft_tail_start_ = snapshot.draft_tail_start;
        draft_tail_cap_ = snapshot.draft_tail_cap;
        draft_kv_synced_target_len_ = snapshot.draft_kv_synced_target_len;
        draft_kv_neural_blocked_ = snapshot.draft_kv_neural_blocked;
        deferred_ctx_offset_ = 0;
        deferred_ctx_rows_ = 0;
        deferred_ctx_taps_.clear();
    }
    state->draft_kv_len = snapshot.draft_kv_len;
    state->draft_tail_active = snapshot.draft_tail_active;
    state->draft_sink_len = snapshot.draft_sink_len;
    state->draft_tail_start = snapshot.draft_tail_start;
    state->draft_tail_cap = snapshot.draft_tail_cap;
    state->draft_kv_synced_target_len = snapshot.draft_kv_synced_target_len;
    state->draft_kv_neural_blocked = snapshot.draft_kv_neural_blocked;
    state->deferred_ctx_offset = 0;
    state->deferred_ctx_rows = 0;
    state->deferred_ctx_taps.clear();
}

void DSparkSpeculator::FlushDeferredContextTapsBefore(std::size_t reusable) noexcept
{
    if (deferred_ctx_rows_ <= 0) {
        deferred_ctx_offset_ = 0;
        deferred_ctx_taps_.clear();
        return;
    }
    const int off = deferred_ctx_offset_;
    const int rows = deferred_ctx_rows_;
    std::vector<uint16_t> taps = std::move(deferred_ctx_taps_);
    deferred_ctx_offset_ = 0;
    deferred_ctx_rows_ = 0;
    deferred_ctx_taps_.clear();
    if (reusable == 0 || off < 0 || static_cast<std::size_t>(off) >= reusable || taps.empty()) {
        return;
    }
    const std::size_t keep = std::min<std::size_t>(static_cast<std::size_t>(rows),
                                                   reusable - static_cast<std::size_t>(off));
    if (keep > 0) {
        static_cast<void>(UpdateDraftContext(off, static_cast<int>(keep), taps.data()));
    }
}

namespace {

int ComputeRolledBackDraftKvLen(const DSparkSpeculator::ContextState& state, std::size_t reusable) noexcept
{
    if (!state.draft_tail_active) {
        return static_cast<int>(std::min<std::size_t>(reusable, static_cast<std::size_t>(INT32_MAX)));
    }
    const std::size_t sink = static_cast<std::size_t>(std::max(0, state.draft_sink_len));
    const std::size_t tail_start = static_cast<std::size_t>(std::max(0, state.draft_tail_start));
    if (reusable <= sink) {
        return static_cast<int>(reusable);
    }
    if (reusable <= tail_start) {
        return static_cast<int>(sink);
    }
    return static_cast<int>(std::min<std::size_t>(sink + (reusable - tail_start), static_cast<std::size_t>(INT32_MAX)));
}

bool CheckReusableDraftCapacity(const DSparkSpeculator::ContextState& state, std::size_t reusable,
                                std::size_t new_prompt_len, int draft_kv_cap, int draft_seq_len) noexcept
{
    const std::size_t seq_need = static_cast<std::size_t>(std::max(0, draft_seq_len));
    const std::size_t kv_cap = static_cast<std::size_t>(std::max(0, draft_kv_cap));
    if (!state.draft_tail_active) {
        return kv_cap > 0 && new_prompt_len <= kv_cap && seq_need <= kv_cap - new_prompt_len;
    }
    const std::size_t tail_start = static_cast<std::size_t>(std::max(0, state.draft_tail_start));
    const int raw_tail_cap = (state.draft_tail_cap > 0) ? state.draft_tail_cap :
                                                          std::max(0, draft_kv_cap - draft_seq_len);
    const std::size_t tail_cap = static_cast<std::size_t>(std::max(0, raw_tail_cap));
    const std::size_t cur_len = static_cast<std::size_t>(std::max(0, state.draft_kv_len));
    const std::size_t delta = (new_prompt_len >= reusable) ? (new_prompt_len - reusable) : 0U;
    return reusable >= tail_start && tail_cap > 0 && cur_len <= tail_cap && delta <= tail_cap - cur_len &&
           seq_need <= tail_cap - cur_len - delta;
}

} // namespace

void DSparkSpeculator::AlignContextStateForPromptCache(ContextState* state, std::size_t reusable,
                                                       std::size_t new_prompt_len) noexcept
{
    if (!state) {
        return;
    }
    const bool is_active = (active_context_state_.get() == state);
    if (is_active) {
        WaitAsyncCpuJob();
        FlushDeferredContextTapsBefore(reusable);
        SyncActiveContextState();
    }
    state->deferred_ctx_offset = 0;
    state->deferred_ctx_rows = 0;
    state->deferred_ctx_taps.clear();

    if (reusable == 0) {
        state->draft_kv_len = 0;
        state->draft_tail_active = false;
        state->draft_sink_len = 0;
        state->draft_tail_start = 0;
        state->draft_tail_cap = 0;
        state->draft_kv_synced_target_len = 0;
        state->draft_kv_neural_blocked = false;
    } else {
        state->draft_kv_len = ComputeRolledBackDraftKvLen(*state, reusable);
        const bool contiguous = (state->draft_kv_synced_target_len >= reusable);
        const bool capacity_ok = CheckReusableDraftCapacity(*state, reusable, new_prompt_len, draft_kv_cap_,
                                                            draft_seq_len_);
        if (!contiguous || !capacity_ok) {
            state->draft_kv_neural_blocked = true;
            CANN_LLM_LOGI("dspark.ctx: bypass neural draft on reused turn (reusable=%zu synced=%zu prompt=%zu "
                          "tail=%d kv_len=%d cap=%d)",
                          reusable, state->draft_kv_synced_target_len, new_prompt_len, state->draft_tail_active ? 1 : 0,
                          state->draft_kv_len, state->draft_tail_active ? state->draft_tail_cap : draft_kv_cap_);
        } else {
            state->draft_kv_neural_blocked = false;
            state->draft_kv_synced_target_len = reusable;
        }
    }
    if (is_active) {
        draft_kv_len_ = state->draft_kv_len;
        draft_tail_active_ = state->draft_tail_active;
        draft_sink_len_ = state->draft_sink_len;
        draft_tail_start_ = state->draft_tail_start;
        draft_tail_cap_ = state->draft_tail_cap;
        draft_kv_synced_target_len_ = state->draft_kv_synced_target_len;
        draft_kv_neural_blocked_ = state->draft_kv_neural_blocked;
    }
}

void DSparkSpeculator::BeginPromptContext(std::size_t prompt_len) noexcept
{
    WaitAsyncCpuJob();
    draft_kv_len_ = 0;
    draft_kv_synced_target_len_ = 0;
    draft_kv_neural_blocked_ = false;
    deferred_ctx_rows_ = 0;
    deferred_ctx_offset_ = 0;
    deferred_ctx_taps_.clear();
    draft_kv_resident_attempted_ = false;
    draft_tail_active_ = false;
    draft_sink_len_ = 0;
    draft_tail_start_ = 0;
    draft_tail_cap_ = 0;
    if ((!cfg_.auto_draft_tail && cfg_.draft_tail_window <= 0) || draft_kv_cap_ <= 0) {
        return;
    }
    const int plen = static_cast<int>(std::min<std::size_t>(prompt_len, static_cast<std::size_t>(INT32_MAX)));
    const bool kv_delta = HasKvDeltaProfile(target_cfg_.graph_execution);
    const int capacity_margin = kv_delta ? draft_kv_cap_ / 64 : draft_kv_cap_ / 16;
    const int margin = std::min(kv_delta ? 96 : 256, std::max(draft_seq_len_ * 2, capacity_margin));
    const int max_usable = std::max(1, draft_kv_cap_ - margin);
    int win_cap = 0;
    if (cfg_.auto_draft_tail && plen > max_usable) {
        win_cap = max_usable;
        if (cfg_.draft_tail_window > 0 && cfg_.draft_tail_window < win_cap) {
            win_cap = cfg_.draft_tail_window;
        }
    } else if (cfg_.draft_tail_window > 0) {
        const int capped_win = std::min(cfg_.draft_tail_window, max_usable);
        const int min_prompt = std::max(capped_win, cfg_.draft_tail_min_prompt);
        if (plen > min_prompt) {
            win_cap = capped_win;
        }
    }
    if (win_cap <= draft_seq_len_ + 16) {
        return;
    }
    const int sink = (kv_delta && win_cap >= 1024) ? 256 : std::min(64, win_cap / 4);
    const int tail = win_cap - sink;
    if (sink <= 0 || tail <= 0 || plen <= sink + tail) {
        return;
    }
    draft_tail_active_ = true;
    draft_sink_len_ = sink;
    draft_tail_start_ = plen - tail;
    draft_tail_cap_ = std::max(win_cap, draft_kv_cap_ - draft_seq_len_);
    CANN_LLM_LOGI("dspark.draft_window: Sink+Tail active prompt_len=%d draft_kv_cap=%d sink=%d tail=%d tail_start=%d",
                  plen, draft_kv_cap_, draft_sink_len_, tail, draft_tail_start_);
}

bool DSparkSpeculator::ChunkOverlapsDraftWindow(std::size_t chunk_offset, std::size_t num_rows) const noexcept
{
    if (num_rows == 0 || draft_kv_cap_ <= 0) {
        return false;
    }
    if (!draft_tail_active_) {
        return chunk_offset < static_cast<std::size_t>(draft_kv_cap_);
    }
    const std::size_t chunk_end = chunk_offset + num_rows;
    return (chunk_offset < static_cast<std::size_t>(draft_sink_len_)) ||
           (chunk_end > static_cast<std::size_t>(draft_tail_start_));
}

bool DSparkSpeculator::ShouldUseSpeculative(std::size_t prompt_len, const SamplingParams& params) const noexcept
{
    if (!cfg_.enabled) {
        return false;
    }
    if (cfg_.spec_max_prompt > 0 && prompt_len > static_cast<std::size_t>(cfg_.spec_max_prompt)) {
        return false;
    }
    // Greedy-exact verification gate: bypass to native S=1 decode if stochastic sampling or rep penalty is active.
    const bool greedy_temp = (params.temperature <= 0.0f || params.temperature == 1.0f);
    const bool no_topk = (params.top_k <= 0);
    const bool no_topp = (params.top_p <= 0.0f || params.top_p >= 1.0f);
    const bool no_rep = (params.repetition_penalty <= 0.0f || params.repetition_penalty == 1.0f);
    return greedy_temp && no_topk && no_topp && no_rep;
}

Status DSparkSpeculator::AttachFp16W2Weights(const uint16_t* w2_src, std::size_t elems, const uint16_t** w2_mmap,
                                             std::size_t w2_bytes, int* w2_fd)
{
    if (cfg_.markov_file_mmap && *w2_mmap) {
        w2_half_mapped_ = *w2_mmap;
        w2_half_mapped_bytes_ = w2_bytes;
        w2_half_mapped_fd_ = *w2_fd;
        // reinterpret_cast: raw buffer/ABI pointer conversion
        const auto* pages = reinterpret_cast<const volatile unsigned char*>(w2_half_mapped_);
        const long page_size = ::sysconf(_SC_PAGESIZE);
        if (page_size > 0) {
            const std::size_t step = static_cast<std::size_t>(page_size);
            for (std::size_t offset = 0; offset < w2_half_mapped_bytes_; offset += step) {
                static_cast<void>(pages[offset]);
            }
        }
        *w2_mmap = nullptr;
        *w2_fd = -1;
        if (cfg_.markov_lock_weights && ::mlock(w2_half_mapped_, w2_half_mapped_bytes_) != 0) {
            std::fprintf(stderr, "MARKOV_LOCK_ERROR weights\n");
            return Status::FAILURE;
        }
        return Status::SUCCESS;
    }
    w2_half_.assign(w2_src, w2_src + elems);
    return Status::SUCCESS;
}

void DSparkSpeculator::BuildPrunedMarkovBounds(std::size_t vocab_size)
{
    const std::size_t rank = static_cast<std::size_t>(cfg_.markov_rank);
    if (!prune_pool_) {
        prune_pool_ = std::make_unique<MarkovWorkerPool>(cfg_.markov_threads > 0 ? cfg_.markov_threads : 5);
    }
    w2_row_bound_.resize(vocab_size);
    const uint16_t* w2_fp16 = W2HalfDataPtr();
    prune_pool_->Run([this, vocab_size, w2_fp16, rank](int tid, int nthreads) {
        const std::size_t lo = (vocab_size * static_cast<std::size_t>(tid)) / static_cast<std::size_t>(nthreads);
        const std::size_t hi = (vocab_size * static_cast<std::size_t>(tid + 1)) / static_cast<std::size_t>(nthreads);
        for (std::size_t v = lo; v < hi; ++v) {
#if defined(__GNUC__) || defined(__clang__)
            if (v + 4 < hi) {
                __builtin_prefetch(w2_fp16 + (v + 4) * rank, 0, 0);
            }
#endif
            // 1.0005x safety margin prevents float rounding from falsely pruning a true argmax or tie.
            w2_row_bound_[v] = ComputeFp16RowL2NormRank256(w2_fp16 + v * rank) * 1.0005f;
        }
    });
    const std::size_t num_blks = (vocab_size + MARKOV_PRUNE_BLOCK - 1U) / MARKOV_PRUNE_BLOCK;
    w2_blk_bound_.assign(num_blks, 0.0f);
    for (std::size_t b = 0; b < num_blks; ++b) {
        const std::size_t lo = b * MARKOV_PRUNE_BLOCK;
        const std::size_t hi = std::min(vocab_size, lo + MARKOV_PRUNE_BLOCK);
        float m = 0.0f;
        for (std::size_t v = lo; v < hi; ++v) {
            m = std::max(m, w2_row_bound_[v]);
        }
        w2_blk_bound_[b] = m;
    }
    markov_blk_max_.resize(num_blks * static_cast<std::size_t>(std::max(1, cfg_.verify_len - 1)));
}

Status DSparkSpeculator::LoadMarkovWeights(const std::string& w1_path, const std::string& w2_path,
                                           std::size_t vocab_size)
{
    if (vocab_size == 0 || !ValidMarkovMode(cfg_.markov_mode, cfg_.markov_rank, cfg_.markov_threads) ||
        vocab_size >
            std::numeric_limits<std::size_t>::max() / (static_cast<std::size_t>(cfg_.markov_rank) * sizeof(uint16_t))) {
        return Status::INVALID_ARGUMENT;
    }
    const std::size_t rank = static_cast<std::size_t>(cfg_.markov_rank);
    const std::size_t elems = vocab_size * rank;

    Status st = MapOrReadBinaryFp16(w1_path, elems, {&w1_mmap_ptr_, &w1_mmap_bytes_, &w1_mmap_fd_, &w1_fp16_});
    if (!st.ok()) {
        return st;
    }

    const uint16_t* w2_mmap = nullptr;
    std::size_t w2_bytes = 0;
    int w2_fd = -1;
    std::vector<uint16_t> w2_vec;
    st = MapOrReadBinaryFp16(w2_path, elems, {&w2_mmap, &w2_bytes, &w2_fd, &w2_vec});
    if (!st.ok()) {
        return st;
    }
    const uint16_t* w2_src = w2_mmap ? w2_mmap : w2_vec.data();

    const bool fast_fp16_markov = UsesFastFp16Markov();
    const bool pruned_fp16_markov = UsesPrunedFp16Markov();
    const bool keep_fp16_w2 = fast_fp16_markov || pruned_fp16_markov;
    if (keep_fp16_w2) {
        st = AttachFp16W2Weights(w2_src, elems, &w2_mmap, w2_bytes, &w2_fd);
        if (!st.ok()) {
            return st;
        }
    }

    w2_q_.resize(keep_fp16_w2 ? 0 : elems);
    w2_scale_.resize(keep_fp16_w2 ? 0 : vocab_size);
    if (pruned_fp16_markov) {
        BuildPrunedMarkovBounds(vocab_size);
    } else if (!fast_fp16_markov) {
        for (std::size_t v = 0; v < vocab_size; ++v) {
            QuantizeFp16RowI8(w2_src + v * rank, cfg_.markov_rank, w2_q_.data() + v * rank, &w2_scale_[v]);
        }
    }
    if (w2_mmap != nullptr && w2_bytes > 0) {
        ::munmap(const_cast<uint16_t*>(w2_mmap), w2_bytes);
    }
    if (w2_fd >= 0) {
        ::close(w2_fd);
    }
    target_cfg_.vocab_size = vocab_size;
    return Status::SUCCESS;
}

namespace {

bool CollectFastFp16TapPtrs(const std::vector<std::shared_ptr<ITensorBuffer>>& outputs,
                            const std::vector<std::size_t>& tap_indices, const DSparkSpeculator::TapExtractRange& range,
                            std::array<const uint16_t*, 16>* src_ptrs)
{
    const std::size_t num_taps = tap_indices.size();
    if (num_taps > 16U) {
        return false;
    }
    const std::size_t hidden = static_cast<std::size_t>(range.hidden_size);
    const std::size_t req_bytes = (range.row_offset + range.num_rows) * hidden * sizeof(uint16_t);
    for (std::size_t k = 0; k < num_taps; ++k) {
        const std::size_t idx = tap_indices[k];
        if (idx >= outputs.size() || !outputs[idx] || !outputs[idx]->GetData() ||
            outputs[idx]->GetTensorDesc().dataType != DataType::FLOAT16 || outputs[idx]->GetSize() < req_bytes) {
            return false;
        }
        (*src_ptrs)[k] = static_cast<const uint16_t*>(outputs[idx]->GetData());
    }
    return true;
}

bool ResolveDraftTailPrefillSpan(std::size_t chunk_offset, std::size_t num_rows, int sink_len, int tail_start,
                                 std::pair<std::size_t, std::size_t>* out_span)
{
    const std::size_t chunk_end = chunk_offset + num_rows;
    const std::size_t sink_end = std::min(chunk_end, static_cast<std::size_t>(sink_len));
    const std::size_t tail_begin = std::max(chunk_offset, static_cast<std::size_t>(tail_start));
    const bool has_sink = (chunk_offset < sink_end);
    const bool has_tail = (tail_begin < chunk_end);
    if (!has_sink && !has_tail) {
        return false;
    }
    std::size_t rel_begin = 0U;
    std::size_t rel_end = num_rows;
    if (!has_sink && has_tail) {
        rel_begin = tail_begin - chunk_offset;
    } else if (has_sink && !has_tail) {
        rel_end = sink_end - chunk_offset;
    }
    *out_span = {rel_begin, rel_end};
    return true;
}

struct PrefillTapPackCtx {
    const std::array<const uint16_t*, 16>* src_ptrs = nullptr;
    uint16_t* dst_base = nullptr;
    std::size_t num_taps = 0;
    std::size_t hidden = 0;
    std::size_t row_offset = 0;
};

void CopyPrefillTapRows(const PrefillTapPackCtx& pctx, std::size_t lo, std::size_t hi)
{
    const std::size_t row_elems = pctx.num_taps * pctx.hidden;
    const std::size_t row_bytes = pctx.hidden * sizeof(uint16_t);
    for (std::size_t r = lo; r < hi; ++r) {
        uint16_t* drow = pctx.dst_base + r * row_elems;
        const std::size_t s_off = (pctx.row_offset + r) * pctx.hidden;
        for (std::size_t k = 0; k < pctx.num_taps; ++k) {
            static_cast<void>(memcpy_s(drow + k * pctx.hidden, row_bytes, (*pctx.src_ptrs)[k] + s_off, row_bytes));
        }
    }
}

Status CopySingleTapRowToFp16(ITensorBuffer& t, std::size_t src_r, std::size_t hidden, uint16_t* dst)
{
    const DataType dt = t.GetTensorDesc().dataType;
    const std::size_t elem_b = DataTypeElemSize(dt);
    if (elem_b == 0 || (src_r + 1U) * hidden * elem_b > t.GetSize()) {
        return Status::INVALID_ARGUMENT;
    }
    if (dt == DataType::FLOAT16) {
        const auto* src = static_cast<const uint16_t*>(t.GetData()) + src_r * hidden;
        const std::size_t bytes = hidden * sizeof(uint16_t);
        static_cast<void>(memcpy_s(dst, bytes, src, bytes));
        return Status::SUCCESS;
    }
    if (dt == DataType::FLOAT32) {
        const auto* src = static_cast<const float*>(t.GetData()) + src_r * hidden;
        for (std::size_t c = 0; c < hidden; ++c) {
            dst[c] = FloatToHalfBits(src[c]);
        }
        return Status::SUCCESS;
    }
    return Status::INVALID_ARGUMENT;
}

bool IsTrailingTapsExecutor(const ModelExecutor& exec)
{
    ModelConfig config;
    if (!exec.GetConfig(&config).ok()) {
        return false;
    }
    const auto prof = config.graph_execution.profiles.find(config.graph_role);
    return prof != config.graph_execution.profiles.end() && prof->second.trailing_taps;
}

} // namespace

Status DSparkSpeculator::IngestPrefillExecutorTaps(const ModelExecutor& exec,
                                                   const std::vector<std::size_t>& tap_indices,
                                                   const TapExtractRange& range, std::size_t chunk_offset)
{
    WaitAsyncCpuJob();
    if (!context_exec_ || !draft_exec_ || draft_kv_neural_blocked_ || range.num_rows == 0 || tap_indices.empty() ||
        range.hidden_size <= 0) {
        return Status::SUCCESS;
    }
    const auto& outputs = exec.OutputTensors();
    const std::size_t num_taps = tap_indices.size();
    const std::size_t hidden = static_cast<std::size_t>(range.hidden_size);
    std::array<const uint16_t*, 16> src_ptrs{};
    if (IsTrailingTapsExecutor(exec) || !CollectFastFp16TapPtrs(outputs, tap_indices, range, &src_ptrs)) {
        std::vector<uint16_t> fallback_taps;
        if (!ExtractTapsFp16(exec, tap_indices, range, &fallback_taps).ok()) {
            return Status::SUCCESS;
        }
        return IngestPrefillTaps(chunk_offset, range.num_rows, fallback_taps.data(), num_taps * hidden);
    }
    std::pair<std::size_t, std::size_t> span{0U, range.num_rows};
    if (draft_tail_active_ &&
        !ResolveDraftTailPrefillSpan(chunk_offset, range.num_rows, draft_sink_len_, draft_tail_start_, &span)) {
        return Status::SUCCESS;
    }
    const std::size_t extract_rows = span.second - span.first;
    const std::size_t row_elems = num_taps * hidden;
    const std::size_t total_elems = range.num_rows * row_elems;
    if (prefill_tap_scratch_.size() < total_elems) {
        prefill_tap_scratch_.resize(total_elems);
    }
    uint16_t* dst_base = prefill_tap_scratch_.data();
    const PrefillTapPackCtx pctx{&src_ptrs, dst_base, num_taps, hidden, range.row_offset};
    if (prune_pool_ && prune_pool_->TotalThreads() > 1 && extract_rows >= 128U) {
        const std::size_t rel_begin = span.first;
        prune_pool_->Run([&pctx, rel_begin, extract_rows](int tid, int nt) {
            const std::size_t lo = rel_begin +
                                   (extract_rows * static_cast<std::size_t>(tid)) / static_cast<std::size_t>(nt);
            const std::size_t hi = rel_begin +
                                   (extract_rows * static_cast<std::size_t>(tid + 1)) / static_cast<std::size_t>(nt);
            CopyPrefillTapRows(pctx, lo, hi);
        });
    } else {
        CopyPrefillTapRows(pctx, span.first, span.second);
    }
    return IngestPrefillTaps(chunk_offset, range.num_rows, dst_base, row_elems);
}

Status DSparkSpeculator::ExtractTapRowsFp16(const ModelExecutor& exec, const std::vector<std::size_t>& tap_indices,
                                            const std::vector<int32_t>& commit_rows, int hidden_size,
                                            std::vector<uint16_t>* out_taps)
{
    if (!out_taps || tap_indices.empty() || commit_rows.empty() || hidden_size <= 0) {
        return Status::INVALID_ARGUMENT;
    }
    const auto& outputs = exec.OutputTensors();
    const std::size_t num_taps = tap_indices.size();
    const std::size_t num_rows = commit_rows.size();
    const std::size_t hidden = static_cast<std::size_t>(hidden_size);
    out_taps->resize(num_rows * num_taps * hidden);
    for (std::size_t r = 0; r < num_rows; ++r) {
        if (commit_rows[r] < 0) {
            return Status::INVALID_ARGUMENT;
        }
        const auto src_r = static_cast<std::size_t>(commit_rows[r]);
        for (std::size_t k = 0; k < num_taps; ++k) {
            const std::size_t idx = tap_indices[k];
            if (idx >= outputs.size() || !outputs[idx] || !outputs[idx]->GetData()) {
                return Status::INVALID_STATE;
            }
            uint16_t* dst = out_taps->data() + (r * num_taps + k) * hidden;
            const Status st = CopySingleTapRowToFp16(*outputs[idx], src_r, hidden, dst);
            if (!st.ok()) {
                return st;
            }
        }
    }
    return Status::SUCCESS;
}

bool DSparkSpeculator::LookupNgramDrafts(const std::vector<TokenId>& history, int ngram_n, int max_drafts,
                                         std::vector<TokenId>* out_drafts)
{
    if (!out_drafts || ngram_n <= 0 || max_drafts <= 0) {
        return false;
    }
    const std::size_t n = static_cast<std::size_t>(ngram_n);
    if (history.size() <= n) {
        return false;
    }
    const std::size_t suffix_start = history.size() - n;
    // Search backwards for the most recent matching n-gram prefix with at least 1 continuation token.
    std::size_t pos = suffix_start;
    while (pos > 0) {
        --pos;
        bool match = true;
        for (std::size_t j = 0; j < n; ++j) {
            if (history[pos + j] != history[suffix_start + j]) {
                match = false;
                break;
            }
        }
        if (match) {
            const std::size_t cont_start = pos + n;
            const std::size_t avail = history.size() - cont_start;
            if (avail == 0) {
                continue;
            }
            const std::size_t take = std::min(avail, static_cast<std::size_t>(max_drafts));
            out_drafts->assign(history.begin() + static_cast<std::ptrdiff_t>(cont_start),
                               history.begin() + static_cast<std::ptrdiff_t>(cont_start + take));
            return true;
        }
    }
    return false;
}

namespace {

std::shared_ptr<float> AllocateMarkovBiasMmap(std::size_t bytes, bool lock_bias)
{
    void* storage = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (!storage || storage == MAP_FAILED) {
        return nullptr;
    }
    if (lock_bias && ::mlock(storage, bytes) != 0) {
        std::fprintf(stderr, "MARKOV_LOCK_ERROR bias\n");
        ::munmap(storage, bytes);
        return nullptr;
    }
    return std::shared_ptr<float>(static_cast<float*>(storage), [bytes, lock_bias](float* pointer) {
        if (lock_bias) {
            ::munlock(pointer, bytes);
        }
        ::munmap(pointer, bytes);
    });
}

struct FastMarkovRangeCtx {
    const uint16_t* weight_table = nullptr;
    const float* query = nullptr;
    const float* row = nullptr;
    float* bias = nullptr;
};

struct FastMarkovBest {
    TokenId token = 0;
    float max_val = -std::numeric_limits<float>::infinity();
};

void UpdateFastMarkovBest(const float* row, std::size_t token, float bias_value, FastMarkovBest* best)
{
    const float value = bias_value + (row ? row[token] : 0.0f);
    if (value > best->max_val) {
        best->max_val = value;
        best->token = static_cast<TokenId>(token);
    }
}

void ComputeFastMarkovTail(const FastMarkovRangeCtx& ctx, std::size_t token, std::size_t end, FastMarkovBest* best)
{
    constexpr std::size_t FIXED_RANK = 256;
    for (; token < end; ++token) {
        const auto* weights = ctx.weight_table + token * FIXED_RANK;
#if defined(__aarch64__) && defined(__ARM_NEON)
        float32x4_t low = vdupq_n_f32(0);
        float32x4_t high = vdupq_n_f32(0);
        for (std::size_t index = 0; index < FIXED_RANK; index += 8) {
            // reinterpret_cast: raw buffer/ABI pointer conversion
            const auto values = vld1q_f16(reinterpret_cast<const float16_t*>(weights + index));
            low = vfmaq_f32(low, vcvt_f32_f16(vget_low_f16(values)), vld1q_f32(ctx.query + index));
            high = vfmaq_f32(high, vcvt_f32_f16(vget_high_f16(values)), vld1q_f32(ctx.query + index + 4));
        }
        ctx.bias[token] = vaddvq_f32(vaddq_f32(low, high));
#else
        float acc = 0.0f;
        for (std::size_t index = 0; index < FIXED_RANK; ++index) {
            acc += HalfBitsToFloat(weights[index]) * ctx.query[index];
        }
        ctx.bias[token] = acc;
#endif
        UpdateFastMarkovBest(ctx.row, token, ctx.bias[token], best);
    }
}

#if defined(__aarch64__) && defined(__ARM_NEON)
void ComputeFastMarkovBlock4(const FastMarkovRangeCtx& ctx, std::size_t token, FastMarkovBest* best)
{
    constexpr std::size_t FIXED_RANK = 256;
    float32x4_t low[4];
    float32x4_t high[4];
    for (int r = 0; r < 4; ++r) {
        low[r] = vdupq_n_f32(0);
        high[r] = vdupq_n_f32(0);
    }
    const auto* weights = ctx.weight_table + token * FIXED_RANK;
    for (std::size_t index = 0; index < FIXED_RANK; index += 8) {
        const auto query_low = vld1q_f32(ctx.query + index);
        const auto query_high = vld1q_f32(ctx.query + index + 4);
        for (int r = 0; r < 4; ++r) {
            // reinterpret_cast: raw buffer/ABI pointer conversion
            const auto* w_ptr = reinterpret_cast<const float16_t*>(weights + r * FIXED_RANK + index);
            const auto values = vld1q_f16(w_ptr);
            low[r] = vfmaq_f32(low[r], vcvt_f32_f16(vget_low_f16(values)), query_low);
            high[r] = vfmaq_f32(high[r], vcvt_f32_f16(vget_high_f16(values)), query_high);
        }
    }
    for (int offset = 0; offset < 4; ++offset) {
        const float value = vaddvq_f32(vaddq_f32(low[offset], high[offset]));
        ctx.bias[token + offset] = value;
        UpdateFastMarkovBest(ctx.row, token + offset, value, best);
    }
}
#endif

void ComputeFastMarkovRange(const FastMarkovRangeCtx& ctx, std::size_t first, std::size_t end, FastMarkovBest* best)
{
    std::size_t token = first;
#if defined(__aarch64__) && defined(__ARM_NEON)
    for (; token + 4 <= end; token += 4) {
        ComputeFastMarkovBlock4(ctx, token, best);
    }
#endif
    ComputeFastMarkovTail(ctx, token, end, best);
}

TokenId SelectBestFromCachedBias(const float* bias, const float* row, std::size_t vocab)
{
    TokenId best = 0;
    float maximum = -std::numeric_limits<float>::infinity();
    std::size_t token = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    for (; token + 4 <= vocab; token += 4) {
        const auto values = vaddq_f32(vld1q_f32(bias + token), row ? vld1q_f32(row + token) : vdupq_n_f32(0));
        const auto mask = vcgtq_f32(values, vdupq_n_f32(maximum));
        if (vmaxvq_u32(mask) == 0) {
            continue;
        }
        float lanes[4];
        vst1q_f32(lanes, values);
        for (int lane = 0; lane < 4; ++lane) {
            if (lanes[lane] > maximum) {
                maximum = lanes[lane];
                best = static_cast<TokenId>(token + lane);
            }
        }
    }
#endif
    for (; token < vocab; ++token) {
        const float value = bias[token] + (row ? row[token] : 0.0f);
        if (value > maximum) {
            maximum = value;
            best = static_cast<TokenId>(token);
        }
    }
    return best;
}

} // namespace

void DSparkSpeculator::EnsureMarkovWorkerStarted() const
{
    if (markov_worker_.joinable()) {
        return;
    }
    markov_worker_ = std::thread([this]() {
        static_cast<void>(ApplyConfiguredWorkerAffinity());
        std::unique_lock<std::mutex> lock(markov_mutex_);
        for (;;) {
            markov_condition_.wait(lock, [this]() { return markov_stop_ || !markov_done_; });
            if (markov_stop_) {
                return;
            }
            auto job = markov_job_;
            lock.unlock();
            job();
            lock.lock();
            markov_job_ = {};
            markov_done_ = true;
            markov_condition_.notify_all();
        }
    });
}

void DSparkSpeculator::DispatchAsyncCpuJob(std::function<void()> job) const
{
    WaitAsyncCpuJob();
    EnsureMarkovWorkerStarted();
    {
        std::lock_guard<std::mutex> lock(markov_mutex_);
        markov_job_ = std::move(job);
        markov_done_ = false;
    }
    markov_condition_.notify_all();
}

Status DSparkSpeculator::FlushDeferredContextTaps()
{
    if (deferred_ctx_rows_ <= 0) {
        return Status::SUCCESS;
    }
    const int off = deferred_ctx_offset_;
    const int rows = deferred_ctx_rows_;
    deferred_ctx_rows_ = 0;
    const Status st = UpdateDraftContext(off, rows, deferred_ctx_taps_.data());
    deferred_ctx_taps_.clear();
    return st;
}

void DSparkSpeculator::BufferDeferredContextTaps(int offset, int num_rows, std::vector<uint16_t>&& taps)
{
    WaitAsyncCpuJob();
    if (taps.empty() || num_rows <= 0) {
        return;
    }
    if (deferred_ctx_rows_ == 0) {
        deferred_ctx_offset_ = offset;
        deferred_ctx_rows_ = num_rows;
        deferred_ctx_taps_ = std::move(taps);
        return;
    }
    if (offset == deferred_ctx_offset_ + deferred_ctx_rows_) {
        deferred_ctx_taps_.insert(deferred_ctx_taps_.end(), taps.begin(), taps.end());
        deferred_ctx_rows_ += num_rows;
        return;
    }
    static_cast<void>(FlushDeferredContextTaps());
    deferred_ctx_offset_ = offset;
    deferred_ctx_rows_ = num_rows;
    deferred_ctx_taps_ = std::move(taps);
}

void DSparkSpeculator::DispatchAsyncContextUpdate(int offset, int num_rows, std::vector<uint16_t>&& taps)
{
    WaitAsyncCpuJob();
    if (taps.empty() || num_rows <= 0) {
        return;
    }
    if (deferred_ctx_rows_ > 0 && offset == deferred_ctx_offset_ + deferred_ctx_rows_) {
        deferred_ctx_taps_.insert(deferred_ctx_taps_.end(), taps.begin(), taps.end());
        const int merged_off = deferred_ctx_offset_;
        const int merged_rows = deferred_ctx_rows_ + num_rows;
        deferred_ctx_rows_ = 0;
        pending_ctx_taps_ = std::move(deferred_ctx_taps_);
        deferred_ctx_taps_.clear();
        DispatchAsyncCpuJob([this, merged_off, merged_rows]() {
            static_cast<void>(UpdateDraftContext(merged_off, merged_rows, pending_ctx_taps_.data()));
        });
        return;
    }
    if (deferred_ctx_rows_ > 0) {
        static_cast<void>(FlushDeferredContextTaps());
    }
    pending_ctx_taps_ = std::move(taps);
    DispatchAsyncCpuJob([this, offset, num_rows]() {
        static_cast<void>(UpdateDraftContext(offset, num_rows, pending_ctx_taps_.data()));
    });
}

void DSparkSpeculator::WaitAsyncCpuJob() const
{
    if (!markov_worker_.joinable()) {
        return;
    }
    std::unique_lock<std::mutex> lock(markov_mutex_);
    markov_condition_.wait(lock, [this]() { return markov_done_; });
}

TokenId DSparkSpeculator::ComputeAndCacheFastMarkovBias(TokenId previous, const float* row, bool* ok) const
{
    constexpr std::size_t FIXED_RANK = 256;
    const std::size_t vocab = target_cfg_.vocab_size;
    if (cfg_.markov_rank != 256) {
        *ok = false;
        return 0;
    }
    if (markov_bias_cache_.size() >= 128) {
        markov_bias_cache_.clear();
    }
    std::shared_ptr<float> bias = AllocateMarkovBiasMmap(vocab * sizeof(float), cfg_.markov_lock_pages);
    if (!bias) {
        *ok = false;
        return 0;
    }
    alignas(64) std::array<float, FIXED_RANK> query{};
    LoadFp16RowRank256(W1DataPtr() + static_cast<std::size_t>(previous) * FIXED_RANK, query.data());
    const FastMarkovRangeCtx ctx{W2HalfDataPtr(), query.data(), row, bias.get()};
    std::array<FastMarkovBest, 2> range_best{};
    if (cfg_.markov_threads == 2) {
        EnsureMarkovWorkerStarted();
        {
            std::lock_guard<std::mutex> lock(markov_mutex_);
            // local helper captures surrounding state
            markov_job_ = [&ctx, vocab, &range_best]() {
                ComputeFastMarkovRange(ctx, vocab / 2, vocab, &range_best[1]);
            };
            markov_done_ = false;
        }
        markov_condition_.notify_all();
        ComputeFastMarkovRange(ctx, 0, vocab / 2, &range_best[0]);
        std::unique_lock<std::mutex> lock(markov_mutex_);
        markov_condition_.wait(lock, [this]() { return markov_done_; });
    } else {
        ComputeFastMarkovRange(ctx, 0, vocab, &range_best[0]);
    }
    const TokenId computed_best = (range_best[1].max_val > range_best[0].max_val) ? range_best[1].token :
                                                                                    range_best[0].token;
    markov_bias_cache_.emplace(previous, std::move(bias));
    *ok = true;
    return computed_best;
}

void DSparkSpeculator::ProposeChainFastFp16Markov(TokenId anchor, const float* draft_logits, int max_drafts,
                                                  std::vector<TokenId>* out_drafts) const
{
    const std::size_t vocab = target_cfg_.vocab_size;
    TokenId previous = anchor;
    for (int step = 0; step < max_drafts; ++step) {
        const float* row = draft_logits ? draft_logits + static_cast<std::size_t>(step) * vocab : nullptr;
        auto found = markov_bias_cache_.find(previous);
        if (found != markov_bias_cache_.end()) {
            const TokenId best = SelectBestFromCachedBias(found->second.get(), row, vocab);
            out_drafts->push_back(best);
            previous = best;
            continue;
        }
        bool ok = false;
        const TokenId computed_best = ComputeAndCacheFastMarkovBias(previous, row, &ok);
        if (!ok) {
            return;
        }
        out_drafts->push_back(computed_best);
        previous = computed_best;
    }
}

namespace {

std::size_t ComputeSingleRowBlockMaxAndArgmax(const MarkovShardView& view, std::size_t vocab, std::size_t num_blks,
                                              float* row_blk_max)
{
    float g_max = -std::numeric_limits<float>::infinity();
    std::size_t global_argmax = 0;
    for (std::size_t b = 0; b < num_blks; ++b) {
        const std::size_t lo = b * MARKOV_PRUNE_BLOCK;
        const std::size_t hi = std::min(vocab, lo + MARKOV_PRUNE_BLOCK);
        const float bmax = ComputeShardBlockMax(view, lo, hi);
        row_blk_max[b] = bmax;
        if (bmax > g_max) {
            g_max = bmax;
            global_argmax = FindShardBlockArgmax(view, lo, hi);
        }
    }
    return global_argmax;
}

} // namespace

void DSparkSpeculator::ProposeChainPrunedFp16Markov(TokenId anchor, const float* draft_logits, int max_drafts,
                                                    std::vector<TokenId>* out_drafts) const
{
    const std::size_t vocab = target_cfg_.vocab_size;
    const std::size_t num_blks = (vocab + MARKOV_PRUNE_BLOCK - 1U) / MARKOV_PRUNE_BLOCK;
    std::vector<float> row_blk_max(num_blks, 0.0f);
    TokenId prev = anchor;
    const uint16_t* w1_ptr = W1DataPtr();
    const uint16_t* w2_half = W2HalfDataPtr();
    alignas(64) float query_f32[DSPARK_DEFAULT_MARKOV_RANK]{};
    for (int step = 0; step < max_drafts; ++step) {
        const float* base_row = draft_logits ? (draft_logits + static_cast<std::size_t>(step) * vocab) : nullptr;
        MarkovShardView view;
        view.num_shards = 1;
        view.has_logits = (base_row != nullptr);
        view.dt = DataType::FLOAT32;
        view.ptrs[0] = base_row;
        view.starts[0] = 0;
        view.ends[0] = vocab;
        const std::size_t global_argmax = base_row ? ComputeSingleRowBlockMaxAndArgmax(view, vocab, num_blks,
                                                                                       row_blk_max.data()) :
                                                     0;
        const std::size_t row_idx = std::min<std::size_t>(prev, vocab - 1);
        LoadFp16RowRank256(w1_ptr + row_idx * DSPARK_DEFAULT_MARKOV_RANK, query_f32);
        const MarkovSelectCtx sel{w2_half,
                                  w2_row_bound_.data(),
                                  w2_blk_bound_.data(),
                                  query_f32,
                                  &view,
                                  vocab,
                                  base_row ? row_blk_max.data() : nullptr,
                                  global_argmax,
                                  prune_pool_.get()};
        prev = static_cast<TokenId>(SelectBestMarkovTokenFp16WithPrecomputedBlocks(sel));
        out_drafts->push_back(prev);
    }
}

void DSparkSpeculator::ProposeChainQuantizedMarkov(TokenId anchor, const float* draft_logits, int max_drafts,
                                                   std::vector<TokenId>* out_drafts) const
{
    const std::size_t vocab = target_cfg_.vocab_size;
    const bool has_markov = HasMarkovWeights();
    const int rank = cfg_.markov_rank;
    std::vector<int8_t> w1_q(static_cast<std::size_t>(rank));
    TokenId prev = anchor;

    for (int step = 0; step < max_drafts; ++step) {
        const float* base_row = draft_logits ? (draft_logits + static_cast<std::size_t>(step) * vocab) : nullptr;
        float w1_scale = 0.0f;
        if (has_markov) {
            const std::size_t row_idx = std::min<std::size_t>(prev, vocab - 1);
            QuantizeFp16RowI8(W1DataPtr() + row_idx * static_cast<std::size_t>(rank), rank, w1_q.data(), &w1_scale);
        }
        TokenId best_id = 0;
        float best_val = -std::numeric_limits<float>::infinity();
        for (std::size_t v = 0; v < vocab; ++v) {
            float score = base_row ? base_row[v] : 0.0f;
            if (has_markov) {
                const int32_t dot = DotI8(w2_q_.data() + v * static_cast<std::size_t>(rank), w1_q.data(), rank);
                score += static_cast<float>(dot) * w1_scale * w2_scale_[v];
            }
            if (score > best_val) {
                best_val = score;
                best_id = static_cast<TokenId>(v);
            }
        }
        out_drafts->push_back(best_id);
        prev = best_id;
    }
}

void DSparkSpeculator::ProposeChainFromLogits(TokenId anchor, const float* draft_logits, int max_drafts,
                                              std::vector<TokenId>* out_drafts) const
{
    if (!out_drafts || max_drafts <= 0) {
        return;
    }
    out_drafts->clear();
    out_drafts->reserve(static_cast<std::size_t>(max_drafts));

    if (target_cfg_.vocab_size == 0) {
        out_drafts->assign(static_cast<std::size_t>(max_drafts), anchor);
        return;
    }
    if (UsesFastFp16Markov() && (!w2_half_.empty() || w2_half_mapped_)) {
        ProposeChainFastFp16Markov(anchor, draft_logits, max_drafts, out_drafts);
        return;
    }
    if (UsesPrunedFp16Markov() && HasMarkovWeights() && !w2_row_bound_.empty() && !w2_blk_bound_.empty()) {
        ProposeChainPrunedFp16Markov(anchor, draft_logits, max_drafts, out_drafts);
        return;
    }
    ProposeChainQuantizedMarkov(anchor, draft_logits, max_drafts, out_drafts);
}

namespace {

void FillKvDeltaDraftMask(ITensorBuffer& mask, int row_begin, int row_end, int kv_cap, int visible)
{
    const DataType dt = mask.GetTensorDesc().dataType;
    const std::size_t vis = static_cast<std::size_t>(std::max(0, visible));
    if (dt == DataType::BOOL || dt == DataType::UINT8 || dt == DataType::INT8) {
        auto* ptr = static_cast<uint8_t*>(mask.GetData());
        static_cast<void>(memset_s(ptr, mask.GetSize(), 1, mask.GetSize()));
        for (int row = row_begin; row < row_end; ++row) {
            const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_cap);
            if (vis > 0 && row_off + vis <= mask.GetSize()) {
                static_cast<void>(memset_s(ptr + row_off, mask.GetSize() - row_off, 0, vis));
            }
        }
        return;
    }
    if (dt == DataType::FLOAT16) {
        auto* ptr = static_cast<uint16_t*>(mask.GetData());
        const std::size_t total = mask.GetSize() / sizeof(uint16_t);
        std::fill(ptr, ptr + total, FloatToHalfBits(-std::numeric_limits<float>::infinity()));
        for (int row = row_begin; row < row_end; ++row) {
            const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_cap);
            if (vis > 0 && row_off + vis <= total) {
                std::fill(ptr + row_off, ptr + row_off + vis, static_cast<uint16_t>(0));
            }
        }
        return;
    }
    if (dt == DataType::FLOAT32) {
        auto* ptr = static_cast<float*>(mask.GetData());
        const std::size_t total = mask.GetSize() / sizeof(float);
        std::fill(ptr, ptr + total, -FLT_MAX);
        for (int row = row_begin; row < row_end; ++row) {
            const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_cap);
            if (vis > 0 && row_off + vis <= total) {
                std::fill(ptr + row_off, ptr + row_off + vis, 0.0f);
            }
        }
    }
}

} // namespace

namespace {

struct KvDeltaPosBuffers {
    int32_t* positions = nullptr;
    int32_t* slots = nullptr;
    int32_t* scatter = nullptr;
    std::size_t pos_elems = 0;
    std::size_t slot_elems = 0;
    std::size_t scatter_elems = 0;
};

bool ValidDraftIntegerTensor(const std::shared_ptr<ITensorBuffer>& tensor, std::size_t elements)
{
    return !tensor || (tensor->GetData() && tensor->GetTensorDesc().dataType == DataType::INT32 &&
                       tensor->GetSize() / sizeof(int32_t) == elements && tensor->GetSize() % sizeof(int32_t) == 0);
}

bool ValidDraftIntegerTensors(const std::shared_ptr<ITensorBuffer>& positions,
                              const std::shared_ptr<ITensorBuffer>& slots,
                              const std::shared_ptr<ITensorBuffer>& scatter, std::pair<int, int> rows_and_heads)
{
    const auto rows = static_cast<std::size_t>(rows_and_heads.first);
    return ValidDraftIntegerTensor(positions, rows) && ValidDraftIntegerTensor(slots, rows) &&
           (!scatter || (rows_and_heads.second > 0 &&
                         ValidDraftIntegerTensor(scatter, rows * static_cast<std::size_t>(rows_and_heads.second) * 3)));
}

bool ValidDraftMaskTensor(ITensorBuffer& mask, int rows, int capacity)
{
    const auto type = mask.GetTensorDesc().dataType;
    const bool supported = type == DataType::BOOL || type == DataType::UINT8 || type == DataType::INT8 ||
                           type == DataType::FLOAT16 || type == DataType::FLOAT32;
    const auto size = DataTypeElemSize(type);
    return supported && mask.GetData() && size > 0 && mask.GetSize() % size == 0 &&
           mask.GetSize() / size / static_cast<std::size_t>(capacity) == static_cast<std::size_t>(rows) &&
           mask.GetSize() / size % static_cast<std::size_t>(capacity) == 0;
}

bool GetDraftPositionBuffers(const std::vector<std::shared_ptr<ITensorBuffer>>& inputs,
                             const std::unordered_map<std::string, std::size_t>& names,
                             std::pair<int, int> rows_and_heads, KvDeltaPosBuffers& buffers)
{
    auto find = [&inputs, &names](const char* name) -> std::shared_ptr<ITensorBuffer> {
        const auto it = names.find(name);
        return it == names.end() || it->second >= inputs.size() ? nullptr : inputs[it->second];
    };
    auto positions = find("position_ids");
    auto slots = find("new_kv_cache_pos");
    auto scatter = find("scatter_indices");
    if (!ValidDraftIntegerTensors(positions, slots, scatter, rows_and_heads)) {
        return false;
    }
    buffers = {positions ? static_cast<int32_t*>(positions->GetData()) : nullptr,
               slots ? static_cast<int32_t*>(slots->GetData()) : nullptr,
               scatter ? static_cast<int32_t*>(scatter->GetData()) : nullptr,
               positions ? positions->GetSize() / sizeof(int32_t) : 0,
               slots ? slots->GetSize() / sizeof(int32_t) : 0,
               scatter ? scatter->GetSize() / sizeof(int32_t) : 0};
    return true;
}

void FillKvDeltaPositionsAndScatter(const KvDeltaPosBuffers& buf, int seq_len, int first, int pos_base,
                                    std::pair<int, int> real_and_cap)
{
    const int real = real_and_cap.first;
    const int kv_cap = real_and_cap.second;
    for (int row = 0; row < seq_len; ++row) {
        const bool valid = row >= first && row < first + real;
        const int padding = row < first ? row : row - real;
        const int offset = valid ? row - first : real + padding;
        const int absolute = pos_base + std::min(offset, kv_cap - 1 - pos_base);
        if (buf.positions && static_cast<std::size_t>(row) < buf.pos_elems) {
            buf.positions[row] = absolute;
        }
        if (buf.slots && static_cast<std::size_t>(row) < buf.slot_elems) {
            buf.slots[row] = absolute;
        }
        if (!buf.scatter) {
            continue;
        }
        const std::size_t heads = buf.scatter_elems / (static_cast<std::size_t>(seq_len) * 3);
        for (std::size_t head = 0; head < heads; ++head) {
            const std::size_t index = (head * static_cast<std::size_t>(seq_len) + row) * 3;
            if (index + 2 < buf.scatter_elems) {
                buf.scatter[index] = 0;
                buf.scatter[index + 1] = head;
                buf.scatter[index + 2] = absolute;
            }
        }
    }
}

} // namespace

bool DSparkSpeculator::ResolveEffectiveDraftLayout(const ModelExecutor* exec, DraftLayout* out) const noexcept
{
    if (!out) {
        return false;
    }
    const auto profile = target_cfg_.graph_execution.profiles.find("draft");
    if (profile == target_cfg_.graph_execution.profiles.end() || !profile->second.draft_layout.configured) {
        return false;
    }
    DraftLayout layout = profile->second.draft_layout;
    if (HasKvDeltaProfile(target_cfg_.graph_execution) && exec != nullptr && layout.anchor_row < 0 &&
        layout.logits_row < 0) {
        const auto& names = exec->InputNameIndex();
        if (names.count("scatter_indices") == 0 && names.count("new_kv_cache_pos") == 0) {
            layout.trailing = false;
        }
    }
    *out = layout;
    return true;
}

Status DSparkSpeculator::FillProfileDraftControls(int context_len, int draft_len)
{
    const auto& inputs = draft_exec_->InputTensors();
    const auto& names = draft_exec_->InputNameIndex();
    auto find_opt = [&inputs, &names](const char* name) -> std::shared_ptr<ITensorBuffer> {
        auto it = names.find(name);
        return (it == names.end() || it->second >= inputs.size()) ? nullptr : inputs[it->second];
    };
    DraftLayout eff_layout;
    DraftRows plan;
    if (!ResolveEffectiveDraftLayout(draft_exec_.get(), &eff_layout) ||
        !ResolveDraftRows(eff_layout, draft_seq_len_, draft_len, plan)) {
        return Status::INVALID_ARGUMENT;
    }
    const int seq_len = draft_seq_len_;
    const int real = plan.count;
    const int kv_cap = draft_kv_cap_;
    const int first = plan.first;
    const int eff_kv = draft_tail_active_ ? draft_kv_len_ : context_len;
    if (eff_kv < 0 || seq_len > kv_cap || eff_kv > kv_cap - seq_len) {
        return Status::INVALID_ARGUMENT;
    }
    const int visible = eff_kv + real;

    if (auto mask = find_opt("attention_mask"); mask) {
        if (!ValidDraftMaskTensor(*mask, seq_len, kv_cap)) {
            return Status::INVALID_ARGUMENT;
        }
        FillKvDeltaDraftMask(*mask, first, first + real, kv_cap, visible);
    }

    KvDeltaPosBuffers buf;
    if (!GetDraftPositionBuffers(inputs, names, {seq_len, target_cfg_.num_attention_kv_heads}, buf)) {
        return Status::INVALID_ARGUMENT;
    }
    FillKvDeltaPositionsAndScatter(buf, seq_len, first, eff_kv, {real, kv_cap});
    return Status::SUCCESS;
}

Status DSparkSpeculator::FillDraftControls(int context_len, int draft_len)
{
    const auto profile = target_cfg_.graph_execution.profiles.find("draft");
    if (profile != target_cfg_.graph_execution.profiles.end() && profile->second.draft_layout.configured) {
        return FillProfileDraftControls(context_len, draft_len);
    }
    return Status::INVALID_ARGUMENT;
}

bool DSparkSpeculator::EnsureDraftLogitsStorage(std::size_t logits_bytes)
{
    if (logits_bytes == 0) {
        return false;
    }
    if (draft_logits_storage_ && draft_logits_storage_bytes_ == logits_bytes) {
        return true;
    }
    void* logits_storage = ::mmap(nullptr, logits_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (logits_storage == MAP_FAILED) {
        return false;
    }
    const bool lock_logits = cfg_.markov_lock_pages;
    if (lock_logits && ::mlock(logits_storage, logits_bytes) != 0) {
        std::fprintf(stderr, "MARKOV_LOCK_ERROR logits\n");
        ::munmap(logits_storage, logits_bytes);
        return false;
    }
    draft_logits_storage_ = std::shared_ptr<float>(static_cast<float*>(logits_storage),
                                                   [logits_bytes, lock_logits](float* pointer) {
                                                       if (lock_logits) {
                                                           ::munlock(pointer, logits_bytes);
                                                       }
                                                       ::munmap(pointer, logits_bytes);
                                                   });
    draft_logits_storage_bytes_ = logits_bytes;
    return true;
}

namespace {

struct PrunedShardLayout {
    std::array<std::size_t, MARKOV_MAX_SHARDS> starts{};
    std::array<std::size_t, MARKOV_MAX_SHARDS> ends{};
    std::array<std::size_t, MARKOV_MAX_SHARDS> widths{};
    std::array<const void*, MARKOV_MAX_SHARDS> ptrs{};
    DataType dt = DataType::FLOAT16;
};

Status BuildPrunedShardLayout(const std::vector<std::shared_ptr<ITensorBuffer>>& shards, std::size_t vocab,
                              int draft_seq_len, PrunedShardLayout* out)
{
    std::size_t column = 0;
    for (std::size_t s = 0; s < shards.size(); ++s) {
        const auto& shard = shards[s];
        if (!shard || !shard->GetData()) {
            return Status::FAILURE;
        }
        const DataType sdt = shard->GetTensorDesc().dataType;
        const std::size_t elem_size = DataTypeElemSize(sdt);
        if ((sdt != DataType::FLOAT16 && sdt != DataType::FLOAT32) || elem_size == 0) {
            return Status::FAILURE;
        }
        if (s == 0) {
            out->dt = sdt;
        } else if (sdt != out->dt) {
            return Status::INVALID_ARGUMENT;
        }
        const auto& dims = shard->GetTensorDesc().dims;
        const std::size_t width = (dims.size() >= 2 && dims.back() > 0) ?
                                      static_cast<std::size_t>(dims.back()) :
                                      shard->GetSize() / (static_cast<std::size_t>(draft_seq_len) * elem_size);
        if (width == 0 || shard->GetSize() < static_cast<std::size_t>(draft_seq_len) * width * elem_size) {
            return Status::INVALID_ARGUMENT;
        }
        out->starts[s] = column;
        out->ends[s] = std::min(vocab, column + width);
        out->widths[s] = width;
        out->ptrs[s] = shard->GetData();
        column += width;
    }
    return (column < vocab) ? Status::INVALID_ARGUMENT : Status::SUCCESS;
}

struct RowBlockMaxParams {
    const std::array<MarkovShardView, DSPARK_MAX_VERIFY_LEN>* views = nullptr;
    int max_drafts = 0;
    std::size_t vocab = 0;
    std::size_t num_blks = 0;
};

struct ThreadRowMax {
    std::array<float, DSPARK_MAX_VERIFY_LEN> max_val{};
    std::array<std::size_t, DSPARK_MAX_VERIFY_LEN> argmax{};
};

void ReduceThreadRowMaxes(const std::array<ThreadRowMax, 8>& t_rmax, int nthreads_max, int max_drafts,
                          std::array<std::size_t, DSPARK_MAX_VERIFY_LEN>* row_argmax)
{
    for (int r = 0; r < max_drafts; ++r) {
        float g_max = -std::numeric_limits<float>::infinity();
        std::size_t g_idx = 0U;
        for (int t = 0; t < nthreads_max; ++t) {
            const auto& tr = t_rmax[static_cast<std::size_t>(t)];
            const float tv = tr.max_val[static_cast<std::size_t>(r)];
            const std::size_t ti = tr.argmax[static_cast<std::size_t>(r)];
            if (tv > g_max || (tv == g_max && ti < g_idx)) {
                g_max = tv;
                g_idx = ti;
            }
        }
        (*row_argmax)[static_cast<std::size_t>(r)] = g_idx;
    }
}

void ScanRowBlockMaxRange(const RowBlockMaxParams& p, std::pair<std::size_t, std::size_t> flat_range,
                          std::vector<float>* blk_max, ThreadRowMax* tr)
{
    tr->max_val.fill(-std::numeric_limits<float>::infinity());
    tr->argmax.fill(0U);
    for (std::size_t flat = flat_range.first; flat < flat_range.second; ++flat) {
        const std::size_t r = flat / p.num_blks;
        const std::size_t b = flat - r * p.num_blks;
        const std::size_t lo = b * MARKOV_PRUNE_BLOCK;
        const std::size_t hi = std::min(p.vocab, lo + MARKOV_PRUNE_BLOCK);
        const float bmax = ComputeShardBlockMax((*p.views)[r], lo, hi);
        (*blk_max)[flat] = bmax;
        if (bmax > tr->max_val[r] || (bmax == tr->max_val[r] && lo < tr->argmax[r])) {
            const std::size_t cand = FindShardBlockArgmax((*p.views)[r], lo, hi);
            if (bmax > tr->max_val[r] || (bmax == tr->max_val[r] && cand < tr->argmax[r])) {
                tr->max_val[r] = bmax;
                tr->argmax[r] = cand;
            }
        }
    }
}

void ComputeRowBlockMaxesParallel(const RowBlockMaxParams& p, DSparkSpeculator::MarkovWorkerPool& pool,
                                  std::vector<float>* blk_max,
                                  std::array<std::size_t, DSPARK_MAX_VERIFY_LEN>* row_argmax)
{
    const std::size_t total_blks = static_cast<std::size_t>(p.max_drafts) * p.num_blks;
    std::array<ThreadRowMax, 8> t_rmax{};
    pool.Run([&p, blk_max, total_blks, &t_rmax](int tid, int nthreads) {
        const std::size_t f_lo = (total_blks * static_cast<std::size_t>(tid)) / static_cast<std::size_t>(nthreads);
        const std::size_t f_hi = (total_blks * static_cast<std::size_t>(tid + 1)) / static_cast<std::size_t>(nthreads);
        ScanRowBlockMaxRange(p, {f_lo, f_hi}, blk_max, t_rmax.data() + static_cast<std::size_t>(tid));
    });
    ReduceThreadRowMaxes(t_rmax, pool.TotalThreads(), p.max_drafts, row_argmax);
}

void ComputeRowBlockMaxesSerial(const RowBlockMaxParams& p, std::vector<float>* blk_max,
                                std::array<std::size_t, DSPARK_MAX_VERIFY_LEN>* row_argmax)
{
    for (int r = 0; r < p.max_drafts; ++r) {
        float g_max = -std::numeric_limits<float>::infinity();
        std::size_t g_idx = 0U;
        float* r_blks = blk_max->data() + static_cast<std::size_t>(r) * p.num_blks;
        for (std::size_t b = 0; b < p.num_blks; ++b) {
            const std::size_t lo = b * MARKOV_PRUNE_BLOCK;
            const std::size_t hi = std::min(p.vocab, lo + MARKOV_PRUNE_BLOCK);
            const float bmax = ComputeShardBlockMax((*p.views)[static_cast<std::size_t>(r)], lo, hi);
            r_blks[b] = bmax;
            if (bmax > g_max) {
                g_max = bmax;
                g_idx = FindShardBlockArgmax((*p.views)[static_cast<std::size_t>(r)], lo, hi);
            }
        }
        (*row_argmax)[static_cast<std::size_t>(r)] = g_idx;
    }
}

void CopyShardRowFp16ToF32(const uint16_t* base, std::size_t copy_width, float* destination)
{
#if defined(__aarch64__) && defined(__ARM_NEON)
    // reinterpret_cast: raw buffer/ABI pointer conversion
    const auto* source = reinterpret_cast<const float16_t*>(base);
    std::size_t token = 0;
    for (; token + 8 <= copy_width; token += 8) {
        const auto values = vld1q_f16(source + token);
        vst1q_f32(destination + token, vcvt_f32_f16(vget_low_f16(values)));
        vst1q_f32(destination + token + 4, vcvt_f32_f16(vget_high_f16(values)));
    }
    for (; token < copy_width; ++token) {
        // reinterpret_cast: raw buffer/ABI pointer conversion
        destination[token] = static_cast<float>(reinterpret_cast<const __fp16*>(source)[token]);
    }
#else
    for (std::size_t token = 0; token < copy_width; ++token) {
        destination[token] = HalfBitsToFloat(base[token]);
    }
#endif
}

void BuildPrunedShardViews(const PrunedShardLayout& layout, std::size_t num_shards, int first, int max_drafts,
                           std::array<MarkovShardView, DSPARK_MAX_VERIFY_LEN>* views)
{
    const std::size_t elem_size = DataTypeElemSize(layout.dt);
    for (int r = 0; r < max_drafts; ++r) {
        auto& v = (*views)[static_cast<std::size_t>(r)];
        v.num_shards = num_shards;
        v.has_logits = true;
        v.dt = layout.dt;
        const std::size_t src_row = static_cast<std::size_t>(first) + static_cast<std::size_t>(r);
        for (std::size_t s = 0; s < num_shards; ++s) {
            v.starts[s] = layout.starts[s];
            v.ends[s] = layout.ends[s];
            v.ptrs[s] = static_cast<const uint8_t*>(layout.ptrs[s]) + src_row * layout.widths[s] * elem_size;
        }
    }
}

struct UnprunedShardCopyCtx {
    std::size_t vocab = 0;
    int draft_seq_len = 0;
    int first = 0;
    int max_drafts = 0;
    float* logits_f32 = nullptr;
};

Status CopySingleUnprunedShard(const std::shared_ptr<ITensorBuffer>& shard, const UnprunedShardCopyCtx& ctx,
                               std::size_t* column)
{
    if (!shard || !shard->GetData()) {
        return Status::FAILURE;
    }
    const DataType dt = shard->GetTensorDesc().dataType;
    const std::size_t elem_size = DataTypeElemSize(dt);
    if ((dt != DataType::FLOAT16 && dt != DataType::FLOAT32) || elem_size == 0) {
        return Status::FAILURE;
    }
    const auto& dims = shard->GetTensorDesc().dims;
    const std::size_t width = (dims.size() >= 2 && dims.back() > 0) ?
                                  static_cast<std::size_t>(dims.back()) :
                                  shard->GetSize() / (static_cast<std::size_t>(ctx.draft_seq_len) * elem_size);
    if (width == 0 || shard->GetSize() < static_cast<std::size_t>(ctx.draft_seq_len) * width * elem_size) {
        return Status::INVALID_ARGUMENT;
    }
    if (*column >= ctx.vocab) {
        return Status::SUCCESS;
    }
    const std::size_t copy_width = std::min(width, ctx.vocab - *column);
    for (int row = 0; row < ctx.max_drafts; ++row) {
        const std::size_t src_row = static_cast<std::size_t>(ctx.first) + static_cast<std::size_t>(row);
        float* destination = ctx.logits_f32 + static_cast<std::size_t>(row) * ctx.vocab + *column;
        if (dt == DataType::FLOAT16) {
            CopyShardRowFp16ToF32(static_cast<const uint16_t*>(shard->GetData()) + src_row * width, copy_width,
                                  destination);
        } else {
            const auto* base = static_cast<const float*>(shard->GetData()) + src_row * width;
            static_cast<void>(memcpy_s(destination, copy_width * sizeof(float), base, copy_width * sizeof(float)));
        }
    }
    *column += width;
    return Status::SUCCESS;
}

} // namespace

Status DSparkSpeculator::ProposePrunedSpeculativeDrafts(const std::vector<std::shared_ptr<ITensorBuffer>>& shards,
                                                        int first, TokenId anchor, int max_drafts,
                                                        std::vector<TokenId>* out_drafts)
{
    const std::size_t vocab = target_cfg_.vocab_size;
    PrunedShardLayout layout;
    if (const Status st = BuildPrunedShardLayout(shards, vocab, draft_seq_len_, &layout); !st.ok()) {
        return st;
    }

    const std::int64_t mt0 = prof_enabled_ ? NowUs() : 0;
    std::array<MarkovShardView, DSPARK_MAX_VERIFY_LEN> views{};
    BuildPrunedShardViews(layout, shards.size(), first, max_drafts, &views);
    const std::size_t num_blks = (vocab + MARKOV_PRUNE_BLOCK - 1U) / MARKOV_PRUNE_BLOCK;
    const std::size_t total_blks = static_cast<std::size_t>(max_drafts) * num_blks;
    if (markov_blk_max_.size() < total_blks) {
        markov_blk_max_.resize(total_blks);
    }
    std::array<std::size_t, DSPARK_MAX_VERIFY_LEN> row_argmax{};
    const RowBlockMaxParams max_params{&views, max_drafts, vocab, num_blks};
    if (prune_pool_ && prune_pool_->TotalThreads() > 1 && total_blks >= 64U) {
        ComputeRowBlockMaxesParallel(max_params, *prune_pool_, &markov_blk_max_, &row_argmax);
    } else {
        ComputeRowBlockMaxesSerial(max_params, &markov_blk_max_, &row_argmax);
    }

    out_drafts->clear();
    out_drafts->reserve(static_cast<std::size_t>(max_drafts));
    TokenId prev = anchor;
    alignas(64) float query_f32[DSPARK_DEFAULT_MARKOV_RANK]{};
    for (int r = 0; r < max_drafts; ++r) {
        const std::size_t row_idx = std::min<std::size_t>(prev, vocab - 1);
        LoadFp16RowRank256(W1DataPtr() + row_idx * DSPARK_DEFAULT_MARKOV_RANK, query_f32);
        const MarkovSelectCtx sel{W2HalfDataPtr(),
                                  w2_row_bound_.data(),
                                  w2_blk_bound_.data(),
                                  query_f32,
                                  &views[static_cast<std::size_t>(r)],
                                  vocab,
                                  markov_blk_max_.data() + static_cast<std::size_t>(r) * num_blks,
                                  row_argmax[static_cast<std::size_t>(r)],
                                  prune_pool_.get()};
        prev = static_cast<TokenId>(SelectBestMarkovTokenFp16WithPrecomputedBlocks(sel));
        out_drafts->push_back(prev);
    }
    if (prof_enabled_) {
        prof_stats_.markov_ms += UsToMs(NowUs() - mt0);
    }
    return Status::SUCCESS;
}

Status DSparkSpeculator::ProposeUnprunedSpeculativeDrafts(const std::vector<std::shared_ptr<ITensorBuffer>>& shards,
                                                          int first, TokenId anchor, int max_drafts,
                                                          std::vector<TokenId>* out_drafts)
{
    const std::size_t vocab = target_cfg_.vocab_size;
    const std::size_t logits_bytes = static_cast<std::size_t>(max_drafts) * vocab * sizeof(float);
    if (!EnsureDraftLogitsStorage(logits_bytes)) {
        return Status::FAILURE;
    }
    const UnprunedShardCopyCtx ctx{vocab, draft_seq_len_, first, max_drafts, draft_logits_storage_.get()};
    std::size_t column = 0;
    for (const auto& shard : shards) {
        if (const Status st = CopySingleUnprunedShard(shard, ctx, &column); !st.ok()) {
            return st;
        }
    }
    if (column < vocab) {
        return Status::INVALID_ARGUMENT;
    }
    const std::int64_t mt0 = prof_enabled_ ? NowUs() : 0;
    ProposeChainFromLogits(anchor, ctx.logits_f32, max_drafts, out_drafts);
    if (prof_enabled_) {
        prof_stats_.markov_ms += UsToMs(NowUs() - mt0);
    }
    return Status::SUCCESS;
}

Status DSparkSpeculator::ProposeSpeculativeGraphDrafts(TokenId anchor, int max_drafts, std::vector<TokenId>* out_drafts)
{
    const auto shards = draft_exec_->LogitsShards();
    const std::size_t vocab = target_cfg_.vocab_size;
    if (vocab == 0 || shards.empty()) {
        return Status::INVALID_ARGUMENT;
    }
    DraftLayout eff_layout;
    DraftRows plan;
    if (!ResolveEffectiveDraftLayout(draft_exec_.get(), &eff_layout) ||
        !ResolveDraftRows(eff_layout, draft_seq_len_, max_drafts, plan)) {
        return Status::INVALID_ARGUMENT;
    }
    const int first = plan.logits;
    if (UsesPrunedFp16Markov() && HasMarkovWeights() && !w2_row_bound_.empty() && !w2_blk_bound_.empty() &&
        shards.size() <= MARKOV_MAX_SHARDS) {
        return ProposePrunedSpeculativeDrafts(shards, first, anchor, max_drafts, out_drafts);
    }
    return ProposeUnprunedSpeculativeDrafts(shards, first, anchor, max_drafts, out_drafts);
}

Status DSparkSpeculator::RunDraftExecutor(int context_len, TokenId anchor, int max_drafts,
                                          TextEmbedding* text_embedding)
{
    if (deferred_ctx_rows_ > 0) {
        static_cast<void>(FlushDeferredContextTaps());
    }
    const std::int64_t dt0 = prof_enabled_ ? NowUs() : 0;
    std::vector<TokenId> draft_ids(static_cast<std::size_t>(draft_seq_len_), static_cast<TokenId>(cfg_.mask_token_id));
    DraftLayout eff_layout;
    if (ResolveEffectiveDraftLayout(draft_exec_.get(), &eff_layout)) {
        if (!AssembleDraftTokens(eff_layout, draft_seq_len_, max_drafts, anchor,
                                 std::make_pair(static_cast<TokenId>(cfg_.mask_token_id), &draft_ids))) {
            return Status::INVALID_ARGUMENT;
        }
    } else {
        return Status::INVALID_ARGUMENT;
    }
    if (text_embedding != nullptr) {
        const Status fst = text_embedding->FillInputs(
            draft_exec_->InputTensors(), draft_exec_->InputNameIndex(),
            text_embedding->Loaded() ? EmbeddingPath::Embedding : EmbeddingPath::TokenId, draft_ids.data(),
            draft_ids.size());
        if (!fst.ok()) {
            return fst;
        }
    }
    if (const Status st = FillDraftControls(context_len, max_drafts); !st.ok()) {
        return st;
    }
    PrepareDraftResidentKv();
    if (const Status rst = draft_exec_->ForwardRaw(); !rst.ok()) {
        return rst;
    }
    if (prof_enabled_) {
        prof_stats_.draft_calls += 1;
        prof_stats_.draft_ms += UsToMs(NowUs() - dt0);
    }
    return Status::SUCCESS;
}

Status DSparkSpeculator::ProposeDrafts(int context_len, TokenId anchor, const std::vector<TokenId>& history,
                                       TextEmbedding* text_embedding, std::vector<TokenId>* out_drafts)
{
    WaitAsyncCpuJob();
    if (!out_drafts) {
        return Status::INVALID_ARGUMENT;
    }
    const int max_drafts = DraftCount();
    if (max_drafts <= 0) {
        out_drafts->clear();
        return Status::SUCCESS;
    }
    if (cfg_.ngram_n > 0 && LookupNgramDrafts(history, cfg_.ngram_n, max_drafts, out_drafts)) {
        while (static_cast<int>(out_drafts->size()) < max_drafts) {
            out_drafts->push_back(out_drafts->back());
        }
        if (prof_enabled_) {
            prof_stats_.ngram_hits += 1;
        }
        return Status::SUCCESS;
    }
    if (draft_exec_ && !draft_kv_neural_blocked_) {
        if (const Status run_st = RunDraftExecutor(context_len, anchor, max_drafts, text_embedding); !run_st.ok()) {
            return run_st;
        }
        if (target_cfg_.graph_execution.profiles.count("draft") == 0) {
            return Status::INVALID_ARGUMENT;
        }
        return ProposeSpeculativeGraphDrafts(anchor, max_drafts, out_drafts);
    }
    if (HasMarkovWeights()) {
        ProposeChainFromLogits(anchor, nullptr, max_drafts, out_drafts);
    } else {
        out_drafts->assign(static_cast<std::size_t>(max_drafts), anchor);
    }
    return Status::SUCCESS;
}

DSparkVerifyOutcome DSparkSpeculator::EvaluateChainVerify(const std::vector<TokenId>& drafts,
                                                          const std::vector<TokenId>& target_tokens)
{
    DSparkVerifyOutcome out;
    if (target_tokens.empty()) {
        return out;
    }
    const std::size_t max_drafts = std::min(drafts.size(), target_tokens.size() - 1);
    out.accepted_tokens.reserve(max_drafts + 1);

    for (std::size_t i = 0; i < max_drafts; ++i) {
        const TokenId tgt = target_tokens[i];
        out.accepted_tokens.push_back(tgt);
        if (tgt == drafts[i]) {
            ++out.accepted_drafts;
        } else {
            out.next_anchor = tgt;
            return out;
        }
    }
    // All drafts accepted: emit bonus token from the last verify position.
    const TokenId bonus = target_tokens[max_drafts];
    out.accepted_tokens.push_back(bonus);
    out.next_anchor = bonus;
    return out;
}

namespace {

struct TreeTopKEntry {
    TokenId token = 0;
    float score = -std::numeric_limits<float>::infinity();
};

void InsertTreeTopK(TreeTopKEntry* topk, int* count, int k, TokenId token, float score)
{
    int pos = *count;
    if (pos < k) {
        *count = pos + 1;
    } else if (score > topk[k - 1].score || (score == topk[k - 1].score && token < topk[k - 1].token)) {
        pos = k - 1;
    } else {
        return;
    }
    while (pos > 0 && (score > topk[pos - 1].score || (score == topk[pos - 1].score && token < topk[pos - 1].token))) {
        topk[pos] = topk[pos - 1];
        --pos;
    }
    topk[pos] = TreeTopKEntry{token, score};
}

struct TreeMarkovTopKCtx {
    const uint16_t* w2_half = nullptr;
    const float* w2_row_bound = nullptr;
    const float* w2_blk_bound = nullptr;
    const float* query_f32 = nullptr;
    float w1_norm = 0.0f;
    const MarkovShardView* view = nullptr;
    const float* row_blk_max = nullptr;
    std::size_t vocab_size = 0;
    std::size_t seed_argmax = 0;
    float max_gap = 0.0f;
    DSparkSpeculator::MarkovWorkerPool* pool = nullptr;
    float neural_floor = -std::numeric_limits<float>::infinity();
};

struct TreeTopKAccumulator {
    TreeTopKEntry* top = nullptr;
    int* got = nullptr;
    int want_k = 0;
    float min_floor = -std::numeric_limits<float>::infinity();
};

float TreeTopKFloor(const TreeMarkovTopKCtx& ctx, const TreeTopKAccumulator& acc)
{
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const int got = *acc.got;
    const float kth = (got == acc.want_k) ? acc.top[acc.want_k - 1].score : neg_inf;
    const float gap_floor = (got >= 1 && ctx.max_gap > 0.0f) ? (acc.top[0].score - ctx.max_gap) : neg_inf;
    return std::max({kth, gap_floor, acc.min_floor});
}

void EvalSingleTokenBaseIntoTopK(const TreeMarkovTopKCtx& ctx, std::size_t v, float base,
                                 const TreeTopKAccumulator& acc)
{
    if (base < ctx.neural_floor) {
        return;
    }
    const float floor_s = TreeTopKFloor(ctx, acc);
    if (ctx.w2_half && ctx.w2_row_bound) {
        if (base + ctx.w1_norm * ctx.w2_row_bound[v] < floor_s) {
            return;
        }
        const float s = base + DotFp16F32Rank256(ctx.w2_half + v * static_cast<std::size_t>(DSPARK_DEFAULT_MARKOV_RANK),
                                                 ctx.query_f32);
        if (s >= floor_s) {
            InsertTreeTopK(acc.top, acc.got, acc.want_k, static_cast<TokenId>(v), s);
        }
    } else if (base >= floor_s) {
        InsertTreeTopK(acc.top, acc.got, acc.want_k, static_cast<TokenId>(v), base);
    }
}

void EvalSingleTokenIntoTopK(const TreeMarkovTopKCtx& ctx, std::size_t v, const TreeTopKAccumulator& acc)
{
    const float base = ctx.view->has_logits ? ReadShardLogitF32(*ctx.view, v) : 0.0f;
    EvalSingleTokenBaseIntoTopK(ctx, v, base, acc);
}

struct Fp16ShardSpanArgs {
    const uint16_t* p = nullptr;
    std::size_t sub_lo = 0;
    std::size_t n = 0;
    std::size_t skip_idx = std::numeric_limits<std::size_t>::max();
};

#if defined(__aarch64__) && defined(__ARM_NEON)
void FlushNeonMaskLanesIntoTopK(const TreeMarkovTopKCtx& ctx, std::pair<std::size_t, std::size_t> v0_and_skip,
                                const uint32_t* mask_lanes, const float* base8, const TreeTopKAccumulator& acc)
{
    for (std::size_t k = 0; k < 8U; ++k) {
        if (mask_lanes[k] != 0U && (v0_and_skip.first + k) != v0_and_skip.second) {
            EvalSingleTokenBaseIntoTopK(ctx, v0_and_skip.first + k, base8[k], acc);
        }
    }
}
#endif

void EvalTreeFp16ShardSpan(const TreeMarkovTopKCtx& ctx, const Fp16ShardSpanArgs& span, const TreeTopKAccumulator& acc)
{
    std::size_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const bool has_w2 = (ctx.w2_half != nullptr && ctx.w2_row_bound != nullptr);
    const float32x4_t vw1 = vdupq_n_f32(ctx.w1_norm);
    const float32x4_t vnfloor = vdupq_n_f32(ctx.neural_floor);
    for (; i + 8U <= span.n; i += 8U) {
        const float32x4_t vfloor = vdupq_n_f32(TreeTopKFloor(ctx, acc));
        const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(span.p + i));
        const float32x4_t b0 = vcvt_f32_f16(vget_low_f16(h));
        const float32x4_t b1 = vcvt_f32_f16(vget_high_f16(h));
        uint32x4_t m0 = vcgeq_f32(b0, vnfloor);
        uint32x4_t m1 = vcgeq_f32(b1, vnfloor);
        if ((vmaxvq_u32(m0) | vmaxvq_u32(m1)) == 0U) {
            continue;
        }
        const std::size_t v0 = span.sub_lo + i;
        const float32x4_t u0 = has_w2 ? vaddq_f32(b0, vmulq_f32(vw1, vld1q_f32(ctx.w2_row_bound + v0))) : b0;
        const float32x4_t u1 = has_w2 ? vaddq_f32(b1, vmulq_f32(vw1, vld1q_f32(ctx.w2_row_bound + v0 + 4U))) : b1;
        m0 = vandq_u32(m0, vcgeq_f32(u0, vfloor));
        m1 = vandq_u32(m1, vcgeq_f32(u1, vfloor));
        if ((vmaxvq_u32(m0) | vmaxvq_u32(m1)) == 0U) {
            continue;
        }
        uint32_t mask_lanes[8];
        vst1q_u32(mask_lanes, m0);
        vst1q_u32(mask_lanes + 4, m1);
        float base8[8];
        vst1q_f32(base8, b0);
        vst1q_f32(base8 + 4, b1);
        FlushNeonMaskLanesIntoTopK(ctx, {v0, span.skip_idx}, mask_lanes, base8, acc);
    }
#endif
    for (; i < span.n; ++i) {
        if (span.sub_lo + i != span.skip_idx) {
            EvalSingleTokenBaseIntoTopK(ctx, span.sub_lo + i, HalfBitsToFloat(span.p[i]), acc);
        }
    }
}

struct Fp32ShardSpanArgs {
    const float* p = nullptr;
    std::size_t sub_lo = 0;
    std::size_t n = 0;
    std::size_t skip_idx = std::numeric_limits<std::size_t>::max();
};

void EvalTreeFp32ShardSpan(const TreeMarkovTopKCtx& ctx, const Fp32ShardSpanArgs& span, const TreeTopKAccumulator& acc)
{
    for (std::size_t i = 0; i < span.n; ++i) {
        if (span.sub_lo + i != span.skip_idx) {
            EvalSingleTokenBaseIntoTopK(ctx, span.sub_lo + i, span.p[i], acc);
        }
    }
}

void EvalBlockIntoTopK(const TreeMarkovTopKCtx& ctx, std::pair<std::size_t, std::size_t> span,
                       const TreeTopKAccumulator& acc, std::size_t skip_idx = std::numeric_limits<std::size_t>::max())
{
    if (!ctx.view || !ctx.view->has_logits) {
        for (std::size_t v = span.first; v < span.second; ++v) {
            if (v != skip_idx) {
                EvalSingleTokenBaseIntoTopK(ctx, v, 0.0f, acc);
            }
        }
        return;
    }
    const MarkovShardView& view = *ctx.view;
    for (std::size_t s = 0; s < view.num_shards; ++s) {
        const std::size_t sub_lo = std::max(span.first, view.starts[s]);
        const std::size_t sub_hi = std::min(span.second, view.ends[s]);
        if (sub_lo >= sub_hi || !view.ptrs[s]) {
            continue;
        }
        const std::size_t off = sub_lo - view.starts[s];
        const std::size_t n = sub_hi - sub_lo;
        if (view.dt == DataType::FLOAT16) {
            EvalTreeFp16ShardSpan(ctx, {static_cast<const uint16_t*>(view.ptrs[s]) + off, sub_lo, n, skip_idx}, acc);
        } else if (view.dt == DataType::FLOAT32) {
            EvalTreeFp32ShardSpan(ctx, {static_cast<const float*>(view.ptrs[s]) + off, sub_lo, n, skip_idx}, acc);
        }
    }
}

void EvalSurvivingTreeBlocksRange(const TreeMarkovTopKCtx& ctx, const uint32_t* surv_blks,
                                  std::pair<std::size_t, std::size_t> range, const TreeTopKAccumulator& acc)
{
    for (std::size_t si = range.first; si < range.second; ++si) {
        const std::size_t b = surv_blks[si];
        const float b_logit = ctx.row_blk_max ? ctx.row_blk_max[b] : 0.0f;
        if (b_logit < ctx.neural_floor) {
            continue;
        }
        const float b_markov = (ctx.w2_half && ctx.w2_blk_bound) ? (ctx.w1_norm * ctx.w2_blk_bound[b]) : 0.0f;
        if (b_logit + b_markov < TreeTopKFloor(ctx, acc)) {
            continue;
        }
        const std::size_t lo = b * MARKOV_PRUNE_BLOCK;
        EvalBlockIntoTopK(ctx, {lo, std::min(ctx.vocab_size, lo + MARKOV_PRUNE_BLOCK)}, acc);
    }
}

struct SurvivingBlockFilter {
    std::size_t num_blks = 0;
    const std::size_t* done_blks = nullptr;
    std::size_t done_cnt = 0;
    float init_floor = 0.0f;
};

bool IsDoneTreeBlock(const std::size_t* done_blks, std::size_t done_cnt, std::size_t b)
{
    for (std::size_t k = 0; k < done_cnt; ++k) {
        if (done_blks[k] == b) {
            return true;
        }
    }
    return false;
}

std::size_t CollectSurvivingTreeBlocks(const TreeMarkovTopKCtx& ctx, const SurvivingBlockFilter& filt,
                                       uint32_t* surv_blks)
{
    std::size_t n_surv = 0U;
    for (std::size_t b = 0; b < filt.num_blks; ++b) {
        if (IsDoneTreeBlock(filt.done_blks, filt.done_cnt, b)) {
            continue;
        }
        const float b_logit = ctx.row_blk_max ? ctx.row_blk_max[b] : 0.0f;
        if (b_logit < ctx.neural_floor) {
            continue;
        }
        const float b_markov = (ctx.w2_half && ctx.w2_blk_bound) ? (ctx.w1_norm * ctx.w2_blk_bound[b]) : 0.0f;
        if (b_logit + b_markov >= filt.init_floor) {
            surv_blks[n_surv] = static_cast<uint32_t>(b);
            ++n_surv;
        }
    }
    if (n_surv > 1U && ctx.row_blk_max != nullptr) {
        std::sort(surv_blks, surv_blks + n_surv, [&ctx](uint32_t a, uint32_t b) {
            const float ua = ctx.row_blk_max[a] +
                             ((ctx.w2_half && ctx.w2_blk_bound) ? (ctx.w1_norm * ctx.w2_blk_bound[a]) : 0.0f);
            const float ub = ctx.row_blk_max[b] +
                             ((ctx.w2_half && ctx.w2_blk_bound) ? (ctx.w1_norm * ctx.w2_blk_bound[b]) : 0.0f);
            return ua > ub;
        });
    }
    return n_surv;
}

void MergeSingleThreadEntryIntoTopK(const TreeMarkovTopKCtx& ctx, const TreeTopKEntry& entry,
                                    const TreeTopKAccumulator& acc)
{
    for (int k = 0; k < *acc.got; ++k) {
        if (acc.top[k].token == entry.token) {
            return;
        }
    }
    if (entry.score >= TreeTopKFloor(ctx, acc)) {
        InsertTreeTopK(acc.top, acc.got, acc.want_k, entry.token, entry.score);
    }
}

void EvalSurvivingTreeBlocksParallel(const TreeMarkovTopKCtx& ctx, const uint32_t* surv_blks, std::size_t n_surv,
                                     const TreeTopKAccumulator& acc)
{
    const int nthreads_max = std::min<int>(ctx.pool->TotalThreads(), 8);
    std::array<std::array<TreeTopKEntry, 4>, 8> t_top{};
    std::array<int, 8> t_got{};
    const int init_got = std::clamp(*acc.got, 0, 4);
    ctx.pool->Run([&ctx, surv_blks, n_surv, &acc, &t_top, &t_got, init_got](int tid, int nthreads) {
        if (tid >= 8) {
            return;
        }
        const int eff_nt = std::min(nthreads, 8);
        int local_got = init_got;
        for (int j = 0; j < init_got; ++j) {
            t_top[static_cast<std::size_t>(tid)][static_cast<std::size_t>(j)] = acc.top[j];
        }
        const TreeTopKAccumulator local_acc{t_top[static_cast<std::size_t>(tid)].data(), &local_got, acc.want_k,
                                            acc.min_floor};
        for (std::size_t si = static_cast<std::size_t>(tid); si < n_surv; si += static_cast<std::size_t>(eff_nt)) {
            EvalSurvivingTreeBlocksRange(ctx, surv_blks, {si, si + 1U}, local_acc);
        }
        t_got[static_cast<std::size_t>(tid)] = local_got;
    });
    for (int t = 0; t < nthreads_max; ++t) {
        const auto tu = static_cast<std::size_t>(t);
        for (int j = 0; j < t_got[tu]; ++j) {
            MergeSingleThreadEntryIntoTopK(ctx, t_top[tu][static_cast<std::size_t>(j)], acc);
        }
    }
}

void PreEvalTopLogitBlocks(const TreeMarkovTopKCtx& ctx, std::size_t num_blks, int want_k,
                           const TreeTopKAccumulator& seed_acc, std::pair<std::size_t*, std::size_t*> done_state)
{
    if (want_k <= 1 || ctx.row_blk_max == nullptr || num_blks <= 1U) {
        return;
    }
    const std::size_t pre_k = std::min<std::size_t>(static_cast<std::size_t>(want_k), 4U);
    for (std::size_t s = 0; s < pre_k && *done_state.second < 5U; ++s) {
        float best_bmax = ctx.neural_floor;
        std::size_t best_b = num_blks;
        for (std::size_t b = 0; b < num_blks; ++b) {
            if (!IsDoneTreeBlock(done_state.first, *done_state.second, b) && ctx.row_blk_max[b] >= best_bmax) {
                best_bmax = ctx.row_blk_max[b];
                best_b = b;
            }
        }
        if (best_b >= num_blks) {
            break;
        }
        const std::size_t lo = best_b * MARKOV_PRUNE_BLOCK;
        EvalBlockIntoTopK(ctx, {lo, std::min(ctx.vocab_size, lo + MARKOV_PRUNE_BLOCK)}, seed_acc);
        done_state.first[*done_state.second] = best_b;
        const std::size_t next_done = *done_state.second + 1U;
        *done_state.second = next_done;
    }
}

int SelectPrunedMarkovTopK(const TreeMarkovTopKCtx& base_ctx, int want_k, TreeTopKEntry* top)
{
    int got = 0;
    if (base_ctx.vocab_size == 0 || want_k <= 0) {
        return 0;
    }
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const std::size_t seed_idx = std::min(base_ctx.seed_argmax, base_ctx.vocab_size - 1U);
    TreeMarkovTopKCtx ctx = base_ctx;
    if (ctx.view && ctx.view->has_logits && ctx.vocab_size >= 4096U && !(ctx.neural_floor > neg_inf)) {
        const float win = (want_k >= 2) ? 4.6f : 4.0f;
        ctx.neural_floor = ReadShardLogitF32(*ctx.view, seed_idx) - win;
    }
    const TreeTopKAccumulator seed_acc{top, &got, want_k, neg_inf};
    EvalSingleTokenIntoTopK(ctx, seed_idx, seed_acc);

    const std::size_t num_blks = (ctx.vocab_size + MARKOV_PRUNE_BLOCK - 1U) / MARKOV_PRUNE_BLOCK;
    const std::size_t arg_blk = seed_idx / MARKOV_PRUNE_BLOCK;
    std::array<std::size_t, 5> done_blks{};
    std::size_t done_cnt = 0U;
    if (arg_blk < num_blks) {
        const std::size_t lo = arg_blk * MARKOV_PRUNE_BLOCK;
        EvalBlockIntoTopK(ctx, {lo, std::min(ctx.vocab_size, lo + MARKOV_PRUNE_BLOCK)}, seed_acc, seed_idx);
        done_blks[done_cnt] = arg_blk;
        ++done_cnt;
    }
    PreEvalTopLogitBlocks(ctx, num_blks, want_k, seed_acc, {done_blks.data(), &done_cnt});

    uint32_t stack_surv[1024];
    std::vector<uint32_t> heap_surv;
    uint32_t* surv_blks = stack_surv;
    if (num_blks > 1024U) {
        heap_surv.resize(num_blks);
        surv_blks = heap_surv.data();
    }
    const float init_floor = TreeTopKFloor(ctx, seed_acc);
    const SurvivingBlockFilter filt{num_blks, done_blks.data(), done_cnt, init_floor};
    const std::size_t n_surv = CollectSurvivingTreeBlocks(ctx, filt, surv_blks);
    if (n_surv == 0U) {
        return got;
    }
    const TreeTopKAccumulator surv_acc{top, &got, want_k, init_floor};
    if (n_surv <= 24U || ctx.pool == nullptr || ctx.pool->TotalThreads() <= 1) {
        EvalSurvivingTreeBlocksRange(ctx, surv_blks, {0U, n_surv}, surv_acc);
        return got;
    }
    EvalSurvivingTreeBlocksParallel(ctx, surv_blks, n_surv, surv_acc);
    return got;
}

int AddTreeChildNode(DSparkTreePlan* plan, int max_nodes, int max_depth, std::pair<int, TokenId> parent_and_tok,
                     bool* out_is_new)
{
    if (out_is_new != nullptr) {
        *out_is_new = false;
    }
    const int parent_idx = parent_and_tok.first;
    const TokenId tok = parent_and_tok.second;
    if (parent_idx < 0 || parent_idx >= plan->num_nodes) {
        return -1;
    }
    const int next_depth = plan->depth[static_cast<std::size_t>(parent_idx)] + 1;
    if (next_depth > max_depth) {
        return -1;
    }
    for (int c = parent_idx + 1; c < plan->num_nodes; ++c) {
        if (plan->parent[static_cast<std::size_t>(c)] == parent_idx &&
            plan->tokens[static_cast<std::size_t>(c)] == tok) {
            return c;
        }
    }
    if (plan->num_nodes >= max_nodes) {
        return -1;
    }
    const int idx = plan->num_nodes;
    ++plan->num_nodes;
    plan->tokens[static_cast<std::size_t>(idx)] = tok;
    plan->parent[static_cast<std::size_t>(idx)] = parent_idx;
    plan->depth[static_cast<std::size_t>(idx)] = next_depth;
    if (out_is_new != nullptr) {
        *out_is_new = true;
    }
    return idx;
}

struct TreeCand {
    float util = 0.0f;
    float cum_gap = 0.0f;
    TokenId tok = 0;
    int parent = 0;
    int step = 0;
};

bool HasProbeStepToken(const DSparkTreeProbeInput& probe, std::size_t step, TokenId want)
{
    const int cnt = probe.step_counts[step];
    for (int k = 0; k < cnt; ++k) {
        if (probe.step_tokens[step][static_cast<std::size_t>(k)] == want) {
            return true;
        }
    }
    return false;
}

bool HasCandPoolToken(const DSparkTreeProbeInput& probe, std::size_t step, TokenId want)
{
    if (step >= probe.cand_pool_counts.size()) {
        return false;
    }
    const int cnt = probe.cand_pool_counts[step];
    for (int k = 0; k < cnt; ++k) {
        if (probe.cand_pool_toks[step][static_cast<std::size_t>(k)] == want) {
            return true;
        }
    }
    return false;
}

bool IsConfirmedDeepUnique2Gram(const DSparkTreeProbeInput& probe)
{
    if (probe.ngram_order < 6 || probe.ngram_tokens == nullptr || probe.ngram_count < 10) {
        return false;
    }
    if (probe.ngram_order >= 7) {
        return true;
    }
    if (HasProbeStepToken(probe, 0U, probe.ngram_tokens[0])) {
        return true;
    }
    return HasCandPoolToken(probe, 1U, probe.ngram_tokens[1]) && HasCandPoolToken(probe, 2U, probe.ngram_tokens[2]);
}

void GraftWideTreeNgrams(const DSparkTreeProbeInput& probe, DSparkTreePlan* plan)
{
    if (!probe.ngram_tokens || probe.ngram_count <= 0) {
        return;
    }
    int u = 0;
    int added = 0;
    const bool deep_ok = IsConfirmedDeepUnique2Gram(probe);
    const int ng_budget = deep_ok ? 11 : ((probe.ngram_order >= 4) ? 6 : ((probe.ngram_order == 3) ? 4 : 2));
    const int max_d = deep_ok ? std::max(probe.drafts_count, probe.max_nodes - 1) : probe.drafts_count;
    for (int i = 0; i < probe.ngram_count && added < ng_budget && plan->num_nodes < probe.max_nodes; ++i) {
        bool is_new = false;
        u = AddTreeChildNode(plan, probe.max_nodes, max_d, {u, probe.ngram_tokens[i]}, &is_new);
        if (u < 0) {
            break;
        }
        if (is_new) {
            ++added;
        }
    }
}

int SeedWideTreeFrontier(const DSparkTreeProbeInput& probe, int probe_steps, std::array<TreeCand, 32>* frontier)
{
    int f_cnt = 0;
    for (int d = 0; d < probe_steps; ++d) {
        const auto du = static_cast<std::size_t>(d);
        for (int r = 1; r < probe.step_counts[du] && f_cnt < 32; ++r) {
            const float gap = probe.step_scores[du][static_cast<std::size_t>(r)] - probe.step_scores[du][0];
            (*frontier)[static_cast<std::size_t>(f_cnt)] = TreeCand{
                gap - 0.5f * static_cast<float>(d), gap, probe.step_tokens[du][static_cast<std::size_t>(r)], d, d};
            ++f_cnt;
        }
    }
    return f_cnt;
}

bool FindPassageSuffixNextToken(const std::vector<TokenId>& history, const TokenId* suffix, std::size_t n,
                                TokenId* out_next)
{
    if (history.size() <= n || n == 0U) {
        return false;
    }
    std::size_t pos = history.size() - n;
    while (pos > 0U) {
        --pos;
        bool match = true;
        for (std::size_t j = 0; j < n; ++j) {
            if (history[pos + j] != suffix[j]) {
                match = false;
                break;
            }
        }
        if (match) {
            *out_next = history[pos + n];
            return true;
        }
    }
    return false;
}

struct RowNeuralCandPoolIn {
    const MarkovShardView* view = nullptr;
    const float* row_blk_max = nullptr;
    std::size_t num_blks = 0;
    std::size_t vocab_size = 0;
    std::size_t seed_idx = 0;
};

struct RowNeuralCandPoolOut {
    TokenId* toks = nullptr;
    float* logits = nullptr;
    int* cnt = nullptr;
};

void InsertNeuralCand24(TokenId tok, float l, float floor_l, const RowNeuralCandPoolOut& out, int* got)
{
    if (l < floor_l || (*got == 24 && l <= out.logits[23])) {
        return;
    }
    int pos = 23;
    if (*got < 24) {
        pos = *got;
        const int next_got = *got + 1;
        *got = next_got;
    }
    while (pos > 0 && l > out.logits[pos - 1]) {
        out.toks[pos] = out.toks[pos - 1];
        out.logits[pos] = out.logits[pos - 1];
        --pos;
    }
    out.toks[pos] = tok;
    out.logits[pos] = l;
}

std::size_t SelectTop5NeuralBlocks(const RowNeuralCandPoolIn& in, float floor_l, std::array<std::size_t, 5>* top_blks)
{
    std::size_t b_cnt = 0U;
    const std::size_t arg_b = std::min(in.seed_idx, in.vocab_size - 1U) / MARKOV_PRUNE_BLOCK;
    if (arg_b < in.num_blks) {
        (*top_blks)[b_cnt] = arg_b;
        ++b_cnt;
    }
    for (std::size_t s = 0; s < 4U && b_cnt < top_blks->size(); ++s) {
        float best_m = floor_l;
        std::size_t best_b = in.num_blks;
        for (std::size_t b = 0; b < in.num_blks; ++b) {
            if (!IsDoneTreeBlock(top_blks->data(), b_cnt, b) && in.row_blk_max[b] >= best_m) {
                best_m = in.row_blk_max[b];
                best_b = b;
            }
        }
        if (best_b >= in.num_blks) {
            break;
        }
        (*top_blks)[b_cnt] = best_b;
        ++b_cnt;
    }
    return b_cnt;
}

void ScanFp16SubSpanForCandPool(const uint16_t* p, std::pair<std::size_t, std::size_t> sub_span, float floor_l,
                                const RowNeuralCandPoolOut& out, int* got)
{
    const std::size_t sub_lo = sub_span.first;
    const std::size_t n = sub_span.second;
    std::size_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    for (; i + 8U <= n; i += 8U) {
        const float cur_f = (*got == 24) ? out.logits[23] : floor_l;
        const float32x4_t vf = vdupq_n_f32(cur_f);
        const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(p + i));
        const float32x4_t b0 = vcvt_f32_f16(vget_low_f16(h));
        const float32x4_t b1 = vcvt_f32_f16(vget_high_f16(h));
        if ((vmaxvq_u32(vcgeq_f32(b0, vf)) | vmaxvq_u32(vcgeq_f32(b1, vf))) == 0U) {
            continue;
        }
        float vals[8];
        vst1q_f32(vals, b0);
        vst1q_f32(vals + 4, b1);
        for (std::size_t k = 0; k < 8U; ++k) {
            InsertNeuralCand24(static_cast<TokenId>(sub_lo + i + k), vals[k], floor_l, out, got);
        }
    }
#endif
    for (; i < n; ++i) {
        InsertNeuralCand24(static_cast<TokenId>(sub_lo + i), HalfBitsToFloat(p[i]), floor_l, out, got);
    }
}

int ScanFp16BlockShardsForCandPool(const MarkovShardView& view, std::pair<std::size_t, std::size_t> blk_span,
                                   float floor_l, const RowNeuralCandPoolOut& out, int got)
{
    int cur_got = got;
    for (std::size_t s = 0; s < view.num_shards; ++s) {
        const std::size_t sub_lo = std::max(blk_span.first, view.starts[s]);
        const std::size_t sub_hi = std::min(blk_span.second, view.ends[s]);
        if (sub_lo < sub_hi && view.ptrs[s] != nullptr) {
            const uint16_t* p = static_cast<const uint16_t*>(view.ptrs[s]) + (sub_lo - view.starts[s]);
            const std::pair<std::size_t, std::size_t> sub_span{sub_lo, sub_hi - sub_lo};
            ScanFp16SubSpanForCandPool(p, sub_span, floor_l, out, &cur_got);
        }
    }
    return cur_got;
}

void PopulateRowNeuralCandPool(const RowNeuralCandPoolIn& in, const RowNeuralCandPoolOut& out)
{
    *out.cnt = 0;
    if (!in.view || !in.view->has_logits || in.row_blk_max == nullptr || in.num_blks == 0U || in.vocab_size == 0U) {
        return;
    }
    const MarkovShardView& view = *in.view;
    const float seed_logit = ReadShardLogitF32(view, std::min(in.seed_idx, in.vocab_size - 1U));
    const float floor_l = seed_logit - 5.5f;
    std::array<std::size_t, 5> top_blks{};
    const std::size_t b_cnt = SelectTop5NeuralBlocks(in, floor_l, &top_blks);
    int got = 0;
    for (std::size_t bi = 0; bi < b_cnt; ++bi) {
        const std::size_t lo = top_blks[bi] * MARKOV_PRUNE_BLOCK;
        const std::size_t hi = std::min(in.vocab_size, lo + MARKOV_PRUNE_BLOCK);
        if (view.dt == DataType::FLOAT16) {
            got = ScanFp16BlockShardsForCandPool(view, {lo, hi}, floor_l, out, got);
            continue;
        }
        for (std::size_t v = lo; v < hi; ++v) {
            InsertNeuralCand24(static_cast<TokenId>(v), ReadShardLogitF32(view, v), floor_l, out, &got);
        }
    }
    *out.cnt = got;
}

void PushFrontierCand(std::array<TreeCand, 32>* frontier, int* f_cnt, const TreeCand& cand)
{
    if (*f_cnt < 32) {
        (*frontier)[static_cast<std::size_t>(*f_cnt)] = cand;
        const int next_cnt = *f_cnt + 1;
        *f_cnt = next_cnt;
    }
}

bool FindCandPassageNextToken(const DSparkTreeProbeInput& probe, const DSparkTreePlan& plan, const TreeCand& cand,
                              TokenId* out_next)
{
    if (probe.history == nullptr || cand.parent < 0 || cand.parent >= plan.num_nodes) {
        return false;
    }
    const TokenId p_tok = plan.tokens[static_cast<std::size_t>(cand.parent)];
    const int gp_idx = plan.parent[static_cast<std::size_t>(cand.parent)];
    if (gp_idx >= 0 && gp_idx < plan.num_nodes) {
        const TokenId tri[3] = {plan.tokens[static_cast<std::size_t>(gp_idx)], p_tok, cand.tok};
        if (FindPassageSuffixNextToken(*probe.history, tri, 3U, out_next)) {
            return true;
        }
    }
    if (probe.history->size() > 1024U) {
        const TokenId bi[2] = {p_tok, cand.tok};
        return FindPassageSuffixNextToken(*probe.history, bi, 2U, out_next);
    }
    return false;
}

struct FrontierExpandNode {
    TreeCand cand{};
    int new_idx = 0;
    int next_d = 0;
    bool has_passage_next = false;
    TokenId passage_next = 0;
};

bool TryPushMarkovPoolFrontier(const DSparkTreeProbeInput& probe, const FrontierExpandNode& node, float* cond_q,
                               std::array<TreeCand, 32>* frontier, int* f_cnt)
{
    const auto ndu = static_cast<std::size_t>(node.next_d);
    if (ndu >= 6U || probe.cand_pool_counts[ndu] <= 0 || probe.w1_ptr == nullptr || probe.w2_ptr == nullptr ||
        probe.vocab_size == 0U) {
        return false;
    }
    const std::size_t rank = static_cast<std::size_t>(DSPARK_DEFAULT_MARKOV_RANK);
    const std::size_t q_row = std::min<std::size_t>(static_cast<std::size_t>(node.cand.tok), probe.vocab_size - 1U);
    LoadFp16RowRank256(probe.w1_ptr + q_row * rank, cond_q);
    const int pool_n = probe.cand_pool_counts[ndu];
    float best_s0 = -std::numeric_limits<float>::infinity();
    float best_s1 = -std::numeric_limits<float>::infinity();
    TokenId c0 = probe.step_tokens[ndu][0];
    TokenId c1 = c0;
    for (int j = 0; j < pool_n; ++j) {
        const TokenId v = probe.cand_pool_toks[ndu][static_cast<std::size_t>(j)];
        const float s = probe.cand_pool_logits[ndu][static_cast<std::size_t>(j)] +
                        DotFp16F32Rank256(probe.w2_ptr + static_cast<std::size_t>(v) * rank, cond_q);
        if (s > best_s0) {
            best_s1 = best_s0;
            c1 = c0;
            best_s0 = s;
            c0 = v;
        } else if (s > best_s1 && v != c0) {
            best_s1 = s;
            c1 = v;
        }
    }
    if (!node.has_passage_next || c0 != node.passage_next) {
        const float g0 = node.cand.cum_gap - 0.25f;
        PushFrontierCand(frontier, f_cnt,
                         TreeCand{g0 - 0.35f * static_cast<float>(node.next_d), g0, c0, node.new_idx, node.next_d});
    }
    if (c1 != c0 && (!node.has_passage_next || c1 != node.passage_next) && (best_s1 - best_s0) > -1.6f) {
        const float g1 = (node.cand.cum_gap - 0.25f) + (best_s1 - best_s0);
        PushFrontierCand(frontier, f_cnt,
                         TreeCand{g1 - 0.35f * static_cast<float>(node.next_d), g1, c1, node.new_idx, node.next_d});
    }
    return true;
}

void ExpandWideTreeFrontier(const DSparkTreeProbeInput& probe, int probe_steps, DSparkTreePlan* plan)
{
    std::array<TreeCand, 32> frontier{};
    int f_cnt = SeedWideTreeFrontier(probe, probe_steps, &frontier);
    alignas(64) float cond_q[DSPARK_DEFAULT_MARKOV_RANK]{};
    while (plan->num_nodes < probe.max_nodes && f_cnt > 0) {
        int best_i = 0;
        for (int i = 1; i < f_cnt; ++i) {
            if (frontier[static_cast<std::size_t>(i)].util > frontier[static_cast<std::size_t>(best_i)].util) {
                best_i = i;
            }
        }
        const TreeCand cand = frontier[static_cast<std::size_t>(best_i)];
        --f_cnt;
        frontier[static_cast<std::size_t>(best_i)] = frontier[static_cast<std::size_t>(f_cnt)];
        bool is_new = false;
        const int new_idx = AddTreeChildNode(plan, probe.max_nodes, probe.drafts_count, {cand.parent, cand.tok},
                                             &is_new);
        const int next_d = cand.step + 1;
        if (new_idx < 0 || !is_new || next_d >= probe_steps || f_cnt >= 32) {
            continue;
        }
        TokenId passage_next = 0;
        const bool has_pnext = FindCandPassageNextToken(probe, *plan, cand, &passage_next);
        if (has_pnext) {
            const float gp = cand.cum_gap - 0.20f;
            PushFrontierCand(&frontier, &f_cnt,
                             TreeCand{gp - 0.35f * static_cast<float>(next_d), gp, passage_next, new_idx, next_d});
        }
        const FrontierExpandNode node{cand, new_idx, next_d, has_pnext, passage_next};
        if (TryPushMarkovPoolFrontier(probe, node, cond_q, &frontier, &f_cnt)) {
            continue;
        }
        const auto ndu = static_cast<std::size_t>(next_d);
        if (probe.step_counts[ndu] >= 1) {
            const TokenId c0 = probe.step_tokens[ndu][0];
            const float g0 = cand.cum_gap - 0.6f;
            PushFrontierCand(&frontier, &f_cnt,
                             TreeCand{g0 - 0.5f * static_cast<float>(next_d), g0, c0, new_idx, next_d});
            if (probe.step_counts[ndu] >= 2 && probe.step_tokens[ndu][1] != c0) {
                const float g1 = g0 + (probe.step_scores[ndu][1] - probe.step_scores[ndu][0]);
                PushFrontierCand(
                    &frontier, &f_cnt,
                    TreeCand{g1 - 0.5f * static_cast<float>(next_d), g1, probe.step_tokens[ndu][1], new_idx, next_d});
            }
        }
    }
}

struct NarrowSideChoice {
    int d_weak = -1;
    int ng_div_d = -1;
    int side_slots = 0;
};

NarrowSideChoice ChooseNarrowTreeSide(const DSparkTreeProbeInput& probe, int probe_steps)
{
    NarrowSideChoice out;
    float min_margin = probe.margin_threshold;
    for (int d = 0; d < std::min(3, probe_steps); ++d) {
        const auto du = static_cast<std::size_t>(d);
        if (probe.step_counts[du] >= 2 && probe.step_tokens[du][1] != probe.step_tokens[du][0]) {
            const float m = probe.step_scores[du][0] - probe.step_scores[du][1];
            if (m < min_margin) {
                min_margin = m;
                out.d_weak = d;
            }
        }
    }
    if (probe.ngram_tokens != nullptr && probe.ngram_count > 0 && probe.drafts_count >= 3) {
        const int max_check = std::min({probe.ngram_count, probe.drafts_count, 6});
        for (int d = 0; d < max_check; ++d) {
            const TokenId spine_t = (probe.step_counts[static_cast<std::size_t>(d)] > 0) ?
                                        probe.step_tokens[static_cast<std::size_t>(d)][0] :
                                        probe.anchor;
            if (probe.ngram_tokens[d] != spine_t) {
                out.ng_div_d = d;
                out.side_slots = std::min(2, std::min(probe.ngram_count - d, probe.drafts_count - d));
                return out;
            }
        }
    }
    if (out.d_weak >= 0 && probe.drafts_count >= 3) {
        const bool can_ext = (out.d_weak + 1 < probe_steps) && (probe.drafts_count >= 4);
        out.side_slots = (can_ext && min_margin < 0.6f * probe.margin_threshold) ? 2 : 1;
    }
    return out;
}

void AppendNarrowTreeSide(const DSparkTreeProbeInput& probe, const NarrowSideChoice& narrow, DSparkTreePlan* plan)
{
    if (narrow.ng_div_d >= 0 && narrow.side_slots > 0) {
        int u = narrow.ng_div_d;
        for (int i = narrow.ng_div_d; i < probe.ngram_count && plan->num_nodes < probe.max_nodes; ++i) {
            u = AddTreeChildNode(plan, probe.max_nodes, probe.drafts_count, {u, probe.ngram_tokens[i]}, nullptr);
            if (u < 0) {
                break;
            }
        }
        return;
    }
    if (narrow.side_slots >= 1 && narrow.d_weak >= 0) {
        bool is_new = false;
        const TokenId alt0 = probe.step_tokens[static_cast<std::size_t>(narrow.d_weak)][1];
        const int b0 = AddTreeChildNode(plan, probe.max_nodes, probe.drafts_count, {narrow.d_weak, alt0}, &is_new);
        if (b0 >= 0 && is_new && narrow.side_slots >= 2 && narrow.d_weak + 1 < probe.drafts_count) {
            const auto next_du = static_cast<std::size_t>(narrow.d_weak) + 1U;
            const TokenId alt1 = (probe.step_counts[next_du] >= 1) ? probe.step_tokens[next_du][0] : probe.anchor;
            static_cast<void>(AddTreeChildNode(plan, probe.max_nodes, probe.drafts_count, {b0, alt1}, nullptr));
        }
    }
}

void CopyChainIntoTreeProbe(const std::vector<TokenId>& chain, DSparkTreeProbeInput* probe)
{
    for (std::size_t d = 0; d < chain.size() && d < probe->step_counts.size(); ++d) {
        probe->step_counts[d] = 1;
        probe->step_tokens[d][0] = chain[d];
    }
}

int DesiredTreeStepTopK(bool wide, int step, int probe_steps)
{
    if (step >= probe_steps) {
        return 1;
    }
    if (!wide) {
        return 2;
    }
    return (step == 0) ? 4 : ((step <= 2) ? 3 : 2);
}

float ComputeTreeProbeMaxGap(bool wide, float margin_threshold)
{
    const float eff_margin = (margin_threshold > 0.0f) ? margin_threshold : 2.0f;
    return wide ? std::max(eff_margin + 0.5f, 2.5f) : eff_margin;
}

TokenId PopulateTreeProbeRow(const TreeMarkovTopKCtx& tctx, int want_k, std::size_t du, TokenId fallback,
                             DSparkTreeProbeInput* probe)
{
    TreeTopKEntry top[4]{};
    const int got = SelectPrunedMarkovTopK(tctx, want_k, top);
    probe->step_counts[du] = got;
    for (int j = 0; j < got; ++j) {
        probe->step_tokens[du][static_cast<std::size_t>(j)] = top[j].token;
        probe->step_scores[du][static_cast<std::size_t>(j)] = top[j].score;
    }
    return (got >= 1) ? top[0].token : fallback;
}

struct PassageChain {
    std::array<TokenId, DSPARK_MAX_VERIFY_LEN> toks{};
    int len = 0;
};

struct PassageLookupReq {
    int ngram_n = 0;
    int max_chains = 0;
    int max_len = 0;
};

struct PassageLookupMeta {
    int* out_total_occ = nullptr;
    std::size_t* out_first_pos = nullptr;
};

bool MatchesSuffixAtPos(const std::vector<TokenId>& history, std::size_t pos, std::size_t suffix_start, std::size_t n)
{
    for (std::size_t j = 0; j < n; ++j) {
        if (history[pos + j] != history[suffix_start + j]) {
            return false;
        }
    }
    return true;
}

bool HasDuplicateFirstToken(const PassageChain* chains, int found, TokenId first_tok)
{
    for (int k = 0; k < found; ++k) {
        if (chains[k].len > 0 && chains[k].toks[0] == first_tok) {
            return true;
        }
    }
    return false;
}

int LookupDistinctPassageChains(const std::vector<TokenId>& history, const PassageLookupReq& req,
                                PassageChain* out_chains, const PassageLookupMeta& meta = {})
{
    if (meta.out_total_occ != nullptr) {
        *meta.out_total_occ = 0;
    }
    if (meta.out_first_pos != nullptr) {
        *meta.out_first_pos = 0;
    }
    if (!out_chains || req.ngram_n <= 0 || req.max_chains <= 0 || req.max_len <= 0) {
        return 0;
    }
    const auto n = static_cast<std::size_t>(req.ngram_n);
    if (history.size() <= n) {
        return 0;
    }
    const int cap_len = std::min(req.max_len, DSPARK_MAX_VERIFY_LEN);
    const std::size_t suffix_start = history.size() - n;
    int found = 0;
    int total_occ = 0;
    std::size_t pos = suffix_start;
    while (pos > 0U && found < req.max_chains) {
        --pos;
        const std::size_t cont_start = pos + n;
        if (!MatchesSuffixAtPos(history, pos, suffix_start, n) || cont_start >= history.size()) {
            continue;
        }
        ++total_occ;
        if (HasDuplicateFirstToken(out_chains, found, history[cont_start])) {
            continue;
        }
        const int take = static_cast<int>(std::min(history.size() - cont_start, static_cast<std::size_t>(cap_len)));
        if (found == 0 && meta.out_first_pos != nullptr) {
            *meta.out_first_pos = pos;
        }
        out_chains[found].len = take;
        for (int i = 0; i < take; ++i) {
            out_chains[found].toks[static_cast<std::size_t>(i)] = history[cont_start + static_cast<std::size_t>(i)];
        }
        ++found;
    }
    if (meta.out_total_occ != nullptr) {
        *meta.out_total_occ = total_occ;
    }
    return found;
}

bool IsBlindHoleRareUnique2Gram(const std::vector<TokenId>& history, int full_chain, std::size_t gen_tokens,
                                std::pair<std::size_t, std::size_t> blind_span, PassageChain* out_chain)
{
    if (gen_tokens < 4U || blind_span.second <= blind_span.first || (blind_span.second - blind_span.first) > 32768U ||
        history.size() <= 1024U) {
        return false;
    }
    std::array<PassageChain, 2> ch2{};
    int occ2 = 0;
    std::size_t match_pos = 0;
    const int n2 = LookupDistinctPassageChains(history, {2, 2, full_chain}, ch2.data(), {&occ2, &match_pos});
    if (n2 != 1 || occ2 != 1 || ch2[0].len < 10 || match_pos < blind_span.first || match_pos >= blind_span.second) {
        return false;
    }
    const TokenId t1 = history[history.size() - 2U];
    const TokenId t0 = history[history.size() - 1U];
    int occ_t1 = 0;
    int occ_t0 = 0;
    for (std::size_t p = 0; p + 1U < history.size(); ++p) {
        occ_t1 += static_cast<int>(history[p] == t1);
        occ_t0 += static_cast<int>(history[p] == t0);
    }
    if (std::min(occ_t1, occ_t0) > 8) {
        return false;
    }
    if (out_chain != nullptr) {
        *out_chain = ch2[0];
        if (occ_t0 > 16 && out_chain->len > 11) {
            out_chain->len = 11;
        }
    }
    return true;
}

bool TryLookupLongHistory2Gram(const std::vector<TokenId>& history, int full_chain, int drafts_count,
                               std::vector<TokenId>* out_vec, DSparkTreeProbeInput* probe)
{
    PassageChain rare_ch{};
    if (IsBlindHoleRareUnique2Gram(history, full_chain, probe->gen_tokens, {probe->blind_lo, probe->blind_hi},
                                   &rare_ch)) {
        out_vec->assign(rare_ch.toks.begin(), rare_ch.toks.begin() + rare_ch.len);
        probe->drafts_count = std::min(probe->max_nodes - 1, std::max(drafts_count, static_cast<int>(out_vec->size())));
        probe->ngram_tokens = out_vec->data();
        probe->ngram_count = static_cast<int>(out_vec->size());
        probe->ngram_order = 7;
        return true;
    }
    std::array<PassageChain, 2> ch2{};
    int occ2 = 0;
    const int n2 = LookupDistinctPassageChains(history, {2, 2, full_chain}, ch2.data(), {&occ2, nullptr});
    if (n2 >= 1 && ch2[0].len > 0) {
        out_vec->assign(ch2[0].toks.begin(), ch2[0].toks.begin() + ch2[0].len);
        probe->ngram_tokens = out_vec->data();
        probe->ngram_count = static_cast<int>(out_vec->size());
        const bool deep_unique = (n2 == 1 && occ2 == 1 && probe->gen_tokens >= 4U && ch2[0].len >= 10);
        probe->ngram_order = (n2 == 1) ? (deep_unique ? 6 : 4) : 2;
    }
    return false;
}

bool LookupHierarchicalTreeNgrams(const std::vector<TokenId>& history, int min_ngram_n, int drafts_count,
                                  std::vector<TokenId>* out_vec, DSparkTreeProbeInput* probe)
{
    const int max_nodes = probe->max_nodes;
    if (min_ngram_n <= 0 || drafts_count <= 0) {
        return false;
    }
    const int bypass_order = (history.size() > 1024U) ? 4 : 5;
    const int full_chain = std::max(drafts_count, max_nodes - 1);
    if (bypass_order >= min_ngram_n &&
        DSparkSpeculator::LookupNgramDrafts(history, bypass_order, full_chain, out_vec) &&
        static_cast<int>(out_vec->size()) >= std::min(5, drafts_count)) {
        probe->drafts_count = std::min(max_nodes - 1, std::max(drafts_count, static_cast<int>(out_vec->size())));
        probe->ngram_tokens = out_vec->data();
        probe->ngram_count = static_cast<int>(out_vec->size());
        probe->ngram_order = bypass_order;
        return true;
    }
    if (history.size() > 1024U && min_ngram_n <= 3 &&
        DSparkSpeculator::LookupNgramDrafts(history, 3, drafts_count, out_vec) && !out_vec->empty()) {
        probe->ngram_tokens = out_vec->data();
        probe->ngram_count = static_cast<int>(out_vec->size());
        probe->ngram_order = 3;
        return false;
    }
    if (min_ngram_n == 2 && history.size() > 1024U) {
        const bool bypass = TryLookupLongHistory2Gram(history, full_chain, drafts_count, out_vec, probe);
        if (bypass || probe->ngram_count > 0) {
            return bypass;
        }
    }
    if (DSparkSpeculator::LookupNgramDrafts(history, min_ngram_n, drafts_count, out_vec) && !out_vec->empty()) {
        probe->ngram_tokens = out_vec->data();
        probe->ngram_count = static_cast<int>(out_vec->size());
        probe->ngram_order = min_ngram_n;
    }
    return false;
}

void ApplyBypass4GramToProbe(const std::vector<TokenId>& history, const std::vector<TokenId>& ng_main, int drafts_count,
                             std::vector<TokenId>* alt_ng, DSparkTreeProbeInput* probe)
{
    CopyChainIntoTreeProbe(ng_main, probe);
    if (DSparkSpeculator::LookupNgramDrafts(history, 2, drafts_count, alt_ng) &&
        (alt_ng->empty() || (*alt_ng)[0] != ng_main[0])) {
        probe->ngram_tokens = alt_ng->data();
        probe->ngram_count = static_cast<int>(alt_ng->size());
    } else {
        probe->ngram_tokens = nullptr;
        probe->ngram_count = 0;
    }
}

void AddPassageChainToPlan(DSparkTreePlan* plan, int max_nodes, int max_depth, const PassageChain& ch, int budget)
{
    if (!plan || ch.len <= 0 || budget <= 0) {
        return;
    }
    int u = 0;
    int added = 0;
    for (int i = 0; i < ch.len && added < budget && plan->num_nodes < max_nodes; ++i) {
        bool is_new = false;
        u = AddTreeChildNode(plan, max_nodes, max_depth, {u, ch.toks[static_cast<std::size_t>(i)]}, &is_new);
        if (u < 0) {
            break;
        }
        if (is_new) {
            ++added;
        }
    }
}

void PadRemainingTreeSlots(DSparkTreePlan* out_plan, int max_nodes, TokenId anchor)
{
    while (out_plan->num_nodes < max_nodes) {
        const int idx = out_plan->num_nodes;
        ++out_plan->num_nodes;
        out_plan->tokens[static_cast<std::size_t>(idx)] = anchor;
        out_plan->parent[static_cast<std::size_t>(idx)] = 0;
        out_plan->depth[static_cast<std::size_t>(idx)] = 1;
    }
}

struct AllPassageChains {
    std::array<PassageChain, 3> ch4{};
    std::array<PassageChain, 3> ch3{};
    std::array<PassageChain, 5> ch2{};
    std::array<PassageChain, 12> ch1{};
    int n4 = 0;
    int n3 = 0;
    int n2 = 0;
    int n1 = 0;
    int occ1 = 0;
    int occ2 = 0;
    int occ3 = 0;
};

struct ChainRecordSlice {
    const TokenId* hist = nullptr;
    std::size_t hist_len = 0;
    std::size_t cont_start = 0;
    int cap_len = 0;
    int max_chains = 0;
    int dedup_prefix = 1;
};

void TryRecordChain(const ChainRecordSlice& sl, PassageChain* arr, int* count)
{
    if (*count >= sl.max_chains || sl.cont_start >= sl.hist_len || sl.cap_len <= 0) {
        return;
    }
    const int take = static_cast<int>(std::min(sl.hist_len - sl.cont_start, static_cast<std::size_t>(sl.cap_len)));
    const int cmp_n = std::max(1, sl.dedup_prefix);
    for (int k = 0; k < *count; ++k) {
        if (arr[k].len <= 0) {
            continue;
        }
        const int m = std::min({take, arr[k].len, cmp_n});
        bool same = true;
        for (int i = 0; i < m; ++i) {
            if (arr[k].toks[static_cast<std::size_t>(i)] != sl.hist[sl.cont_start + static_cast<std::size_t>(i)]) {
                same = false;
                break;
            }
        }
        if (same && (m == cmp_n || (take == arr[k].len && m == take))) {
            return;
        }
    }
    arr[*count].len = take;
    for (int i = 0; i < take; ++i) {
        arr[*count].toks[static_cast<std::size_t>(i)] = sl.hist[sl.cont_start + static_cast<std::size_t>(i)];
    }
    const int next_count = *count + 1;
    *count = next_count;
}

void RecordHigherOrderMatchesAtPos(const TokenId* h, std::size_t sz, std::size_t p, int max_depth,
                                   AllPassageChains* out)
{
    if (sz <= 2U || p < 1U || h[p - 1U] != h[sz - 2U]) {
        return;
    }
    const std::size_t cont = p + 1U;
    ++out->occ2;
    TryRecordChain({h, sz, cont, std::min({5, max_depth, DSPARK_MAX_VERIFY_LEN}), 5, 1}, out->ch2.data(), &out->n2);
    if (sz > 3U && p >= 2U && h[p - 2U] == h[sz - 3U]) {
        ++out->occ3;
        TryRecordChain({h, sz, cont, std::min({10, max_depth, DSPARK_MAX_VERIFY_LEN}), 3, 1}, out->ch3.data(),
                       &out->n3);
        if (sz > 4U && p >= 3U && h[p - 3U] == h[sz - 4U]) {
            TryRecordChain({h, sz, cont, std::min({15, max_depth, DSPARK_MAX_VERIFY_LEN}), 3, 8}, out->ch4.data(),
                           &out->n4);
        }
    }
}

void CollectAllPassageChains(const std::vector<TokenId>& history, int max_depth, AllPassageChains* out)
{
    *out = AllPassageChains{};
    const std::size_t sz = history.size();
    if (sz <= 1U || max_depth <= 0) {
        return;
    }
    const TokenId* h = history.data();
    const TokenId t0 = h[sz - 1U];
    const int cap1 = std::min({3, max_depth, DSPARK_MAX_VERIFY_LEN});
    std::size_t p = sz - 1U;
    while (p > 0U) {
        --p;
        if (h[p] != t0) {
            continue;
        }
        ++out->occ1;
        TryRecordChain({h, sz, p + 1U, cap1, 12, 1}, out->ch1.data(), &out->n1);
        RecordHigherOrderMatchesAtPos(h, sz, p, max_depth, out);
        if (out->n4 >= 2 && out->n3 >= 3 && out->occ3 >= 4 && out->n2 >= 5 && out->n1 >= 12 && out->occ1 > 12) {
            break;
        }
    }
}

void AssemblePassageTreeFromChains(TokenId anchor, const AllPassageChains& pc, int max_nodes, int max_depth,
                                   DSparkTreePlan* out_plan)
{
    for (int i = 0; i < pc.n4; ++i) {
        AddPassageChainToPlan(out_plan, max_nodes, max_depth, pc.ch4[static_cast<std::size_t>(i)],
                              (out_plan->num_nodes == 1) ? std::max(10, max_nodes - 1) : 10);
    }
    for (int i = 0; i < pc.n3; ++i) {
        AddPassageChainToPlan(out_plan, max_nodes, max_depth, pc.ch3[static_cast<std::size_t>(i)],
                              (out_plan->num_nodes == 1) ? 10 : 4);
    }
    for (int i = 0; i < pc.n2; ++i) {
        AddPassageChainToPlan(out_plan, max_nodes, max_depth, pc.ch2[static_cast<std::size_t>(i)],
                              (out_plan->num_nodes == 1) ? 5 : 3);
    }
    std::array<int, 12> d1_idx{};
    for (int i = 0; i < pc.n1; ++i) {
        d1_idx[static_cast<std::size_t>(i)] = -1;
    }
    for (int i = 0; i < pc.n1 && out_plan->num_nodes < max_nodes; ++i) {
        if (pc.ch1[static_cast<std::size_t>(i)].len >= 1) {
            d1_idx[static_cast<std::size_t>(i)] = AddTreeChildNode(
                out_plan, max_nodes, max_depth, {0, pc.ch1[static_cast<std::size_t>(i)].toks[0]}, nullptr);
        }
    }
    for (int i = 0; i < pc.n1 && out_plan->num_nodes < max_nodes; ++i) {
        const int p1 = d1_idx[static_cast<std::size_t>(i)];
        if (p1 > 0 && pc.ch1[static_cast<std::size_t>(i)].len >= 2) {
            static_cast<void>(AddTreeChildNode(out_plan, max_nodes, max_depth,
                                               {p1, pc.ch1[static_cast<std::size_t>(i)].toks[1]}, nullptr));
        }
    }
    if (out_plan->num_nodes >= 2) {
        PadRemainingTreeSlots(out_plan, max_nodes, anchor);
    }
}

int CountUncertainEarlyProbeSteps(const DSparkTreeProbeInput& probe, int probe_steps)
{
    int uncertain_early = 0;
    for (int d = 0; d < std::min(4, probe_steps); ++d) {
        const auto du = static_cast<std::size_t>(d);
        if (probe.step_counts[du] >= 2 && (probe.step_scores[du][0] - probe.step_scores[du][1]) < 1.1f) {
            ++uncertain_early;
        }
    }
    return uncertain_early;
}

void PopulateWideTreeBranches(const DSparkTreeProbeInput& probe, int probe_steps, int max_nodes, int drafts_count,
                              DSparkTreePlan* out_plan)
{
    GraftWideTreeNgrams(probe, out_plan);
    ExpandWideTreeFrontier(probe, probe_steps, out_plan);
    if (out_plan->num_nodes < max_nodes && probe.history != nullptr) {
        std::array<PassageChain, 2> ch3{};
        const int n3 = LookupDistinctPassageChains(*probe.history, {3, 2, drafts_count}, ch3.data());
        for (int i = 0; i < n3 && out_plan->num_nodes < max_nodes; ++i) {
            AddPassageChainToPlan(out_plan, max_nodes, drafts_count, ch3[static_cast<std::size_t>(i)], 2);
        }
        std::array<PassageChain, 2> ch2{};
        const int n2 = LookupDistinctPassageChains(*probe.history, {2, 2, drafts_count}, ch2.data());
        for (int i = 0; i < n2 && out_plan->num_nodes < max_nodes; ++i) {
            AddPassageChainToPlan(out_plan, max_nodes, drafts_count, ch2[static_cast<std::size_t>(i)], 2);
        }
    }
}

} // namespace

bool DSparkSpeculator::ShouldThrottleAdaptive(const AdaptiveThrottleSample& sample) const noexcept
{
    if (!AdaptiveSpecEnabled() || sample.eval_steps < ADAPTIVE_WARMUP_STEPS) {
        return false;
    }
    if (sample.eval_steps != 6 && sample.eval_steps != 12 && sample.eval_steps != 20) {
        return false;
    }
    const double avg_commit = static_cast<double>(sample.total_committed) / static_cast<double>(sample.eval_steps);
    if (sample.prompt_len == 0U) {
        return avg_commit < cfg_.adaptive_min_commit;
    }
    const bool is_1b_tree = (target_cfg_.hidden_size > 0) && (target_cfg_.hidden_size <= 1536) && SpecTreeEnabled();
    const double base_min = std::max(1.0, cfg_.adaptive_min_commit);
    const double half_len = is_1b_tree ? 20480.0 : 16384.0;
    const double eff_min = 1.0 + (base_min - 1.0) / (1.0 + static_cast<double>(sample.prompt_len) / half_len);
    if (sample.eval_steps == 6) {
        return avg_commit < std::min(eff_min, is_1b_tree ? 1.40 : 1.25);
    }
    return avg_commit < eff_min;
}

void DSparkSpeculator::BuildCpuFallbackTreePlan(TokenId anchor, const std::vector<TokenId>* history, int max_nodes,
                                                int max_depth, DSparkTreePlan* out_plan) const
{
    *out_plan = DSparkTreePlan{};
    out_plan->num_nodes = 1;
    out_plan->tokens[0] = anchor;
    out_plan->parent[0] = -1;
    out_plan->depth[0] = 0;

    if (history == nullptr || cfg_.ngram_n <= 0) {
        return;
    }
    AllPassageChains pc;
    CollectAllPassageChains(*history, max_depth, &pc);
    const bool weak_n2 = (pc.n2 == 0 || pc.occ1 > 10);
    if (pc.n4 == 0 && pc.n3 == 0 && weak_n2 && has_native_s1_decode_) {
        return;
    }
    AssemblePassageTreeFromChains(anchor, pc, max_nodes, max_depth, out_plan);
    if (out_plan->num_nodes >= 2 && prof_enabled_) {
        prof_stats_.ngram_hits += 1;
    }
}

void DSparkSpeculator::BuildTreePlan(const DSparkTreeProbeInput& probe, DSparkTreePlan* out_plan)
{
    if (!out_plan) {
        return;
    }
    *out_plan = DSparkTreePlan{};
    const int max_nodes = std::clamp(probe.max_nodes, 1, DSPARK_MAX_VERIFY_LEN);
    const int drafts_count = std::clamp(probe.drafts_count, 0, DSPARK_MAX_VERIFY_LEN - 1);
    out_plan->num_nodes = 1;
    out_plan->tokens[0] = probe.anchor;
    out_plan->parent[0] = -1;
    out_plan->depth[0] = 0;
    if (max_nodes <= 1 || drafts_count <= 0) {
        return;
    }
    const bool wide_tree_mode = (max_nodes > drafts_count + 1);
    const int probe_steps = std::min(wide_tree_mode ? 5 : 3, drafts_count);
    const NarrowSideChoice narrow = wide_tree_mode ? NarrowSideChoice{} : ChooseNarrowTreeSide(probe, probe_steps);
    const int uncertain_early = wide_tree_mode ? CountUncertainEarlyProbeSteps(probe, probe_steps) : 0;
    const int wide_drop = (uncertain_early >= 3) ? 2 : ((uncertain_early >= 1) ? 1 : 0);
    const bool deep_ok = wide_tree_mode && IsConfirmedDeepUnique2Gram(probe);
    const int spine_len = wide_tree_mode ? (deep_ok ? std::min(3, drafts_count) :
                                                      std::max(std::min(5, drafts_count), drafts_count - wide_drop)) :
                                           std::max(1, drafts_count - narrow.side_slots);
    for (int d = 0; d < spine_len && out_plan->num_nodes < max_nodes; ++d) {
        const auto du = static_cast<std::size_t>(d);
        const TokenId tok = (probe.step_counts[du] >= 1) ? probe.step_tokens[du][0] : probe.anchor;
        static_cast<void>(AddTreeChildNode(out_plan, max_nodes, drafts_count, {d, tok}, nullptr));
    }
    if (wide_tree_mode) {
        PopulateWideTreeBranches(probe, probe_steps, max_nodes, drafts_count, out_plan);
    } else {
        AppendNarrowTreeSide(probe, narrow, out_plan);
    }
    PadRemainingTreeSlots(out_plan, max_nodes, probe.anchor);
}

namespace {

struct DraftShardScoreCtx {
    const std::array<MarkovShardView, DSPARK_MAX_VERIFY_LEN>* views = nullptr;
    const std::array<std::size_t, DSPARK_MAX_VERIFY_LEN>* row_argmax = nullptr;
    const float* blk_max_base = nullptr;
    std::size_t num_blks = 0;
    std::size_t vocab = 0;
    const uint16_t* w1_ptr = nullptr;
    const uint16_t* w2_ptr = nullptr;
    const float* row_b_ptr = nullptr;
    const float* blk_b_ptr = nullptr;
    DSparkSpeculator::MarkovWorkerPool* pool = nullptr;
    bool wide = false;
    bool has_pruned = false;
    int drafts_count = 0;
    int probe_steps = 0;
    float tree_max_gap = 0.0f;
};

void ScoreDraftShardProbeRows(TokenId anchor, const DraftShardScoreCtx& sctx, DSparkTreeProbeInput* probe)
{
    for (int d = 1; d < sctx.probe_steps && d < 6; ++d) {
        const auto du = static_cast<std::size_t>(d);
        const RowNeuralCandPoolIn pool_in{&(*sctx.views)[du], sctx.blk_max_base + du * sctx.num_blks, sctx.num_blks,
                                          sctx.vocab, (*sctx.row_argmax)[du]};
        const RowNeuralCandPoolOut pool_out{probe->cand_pool_toks[du].data(), probe->cand_pool_logits[du].data(),
                                            &probe->cand_pool_counts[du]};
        PopulateRowNeuralCandPool(pool_in, pool_out);
    }
    TokenId prev = anchor;
    alignas(64) float query_f32[DSPARK_DEFAULT_MARKOV_RANK]{};
    int uncertain_early = 0;
    int row_limit = sctx.drafts_count;
    const int early_cap = std::min(4, sctx.probe_steps);
    for (int d = 0; d < row_limit; ++d) {
        const auto du = static_cast<std::size_t>(d);
        float w1_norm = 0.0f;
        if (sctx.has_pruned) {
            const std::size_t r = std::min<std::size_t>(static_cast<std::size_t>(prev), sctx.vocab - 1U);
            LoadFp16RowRank256(sctx.w1_ptr + r * static_cast<std::size_t>(DSPARK_DEFAULT_MARKOV_RANK), query_f32);
            w1_norm = ComputeF32RowL2NormRank256(query_f32);
        }
        const int want_k = DesiredTreeStepTopK(sctx.wide, d, sctx.probe_steps);
        const float step_gap = (want_k > 1) ? sctx.tree_max_gap : 0.0f;
        const TreeMarkovTopKCtx tctx{sctx.w2_ptr,
                                     sctx.row_b_ptr,
                                     sctx.blk_b_ptr,
                                     query_f32,
                                     w1_norm,
                                     &(*sctx.views)[du],
                                     sctx.blk_max_base + du * sctx.num_blks,
                                     sctx.vocab,
                                     (*sctx.row_argmax)[du],
                                     step_gap,
                                     sctx.pool};
        prev = PopulateTreeProbeRow(tctx, want_k, du, prev, probe);
        if (sctx.wide && d < early_cap) {
            if (probe->step_counts[du] >= 2 && (probe->step_scores[du][0] - probe->step_scores[du][1]) < 1.1f) {
                ++uncertain_early;
            }
            if (d == early_cap - 1) {
                const int drop = (uncertain_early >= 3) ? 2 : ((uncertain_early >= 1) ? 1 : 0);
                row_limit = std::max(sctx.probe_steps, sctx.drafts_count - drop);
            }
        }
    }
}

} // namespace

Status DSparkSpeculator::ProbeTreeFromDraftShards(TokenId anchor, int max_nodes, int drafts_count,
                                                  DSparkTreeProbeInput* probe)
{
    const auto shards = draft_exec_->LogitsShards();
    const std::size_t vocab = target_cfg_.vocab_size;
    PrunedShardLayout layout;
    if (vocab == 0 || shards.empty() || shards.size() > MARKOV_MAX_SHARDS ||
        !BuildPrunedShardLayout(shards, vocab, draft_seq_len_, &layout).ok()) {
        return Status::INVALID_ARGUMENT;
    }
    DraftLayout eff_layout;
    DraftRows plan;
    if (!ResolveEffectiveDraftLayout(draft_exec_.get(), &eff_layout) ||
        !ResolveDraftRows(eff_layout, draft_seq_len_, drafts_count, plan)) {
        return Status::INVALID_ARGUMENT;
    }
    const int first = plan.logits;
    std::array<MarkovShardView, DSPARK_MAX_VERIFY_LEN> views{};
    BuildPrunedShardViews(layout, shards.size(), first, drafts_count, &views);
    const std::size_t num_blks = (vocab + MARKOV_PRUNE_BLOCK - 1U) / MARKOV_PRUNE_BLOCK;
    const std::size_t total_blks = static_cast<std::size_t>(drafts_count) * num_blks;
    markov_blk_max_.resize(std::max(markov_blk_max_.size(), total_blks));
    std::array<std::size_t, DSPARK_MAX_VERIFY_LEN> row_argmax{};
    const RowBlockMaxParams max_params{&views, drafts_count, vocab, num_blks};
    if (prune_pool_ && prune_pool_->TotalThreads() > 1 && total_blks >= 64U) {
        ComputeRowBlockMaxesParallel(max_params, *prune_pool_, &markov_blk_max_, &row_argmax);
    } else {
        ComputeRowBlockMaxesSerial(max_params, &markov_blk_max_, &row_argmax);
    }
    const bool wide = (max_nodes > drafts_count + 1);
    const int probe_steps = std::min(wide ? 5 : 3, drafts_count);
    const bool has_pruned = UsesPrunedFp16Markov() && HasMarkovWeights() && !w2_row_bound_.empty() &&
                            !w2_blk_bound_.empty() && (W2HalfDataPtr() != nullptr);
    probe->w1_ptr = has_pruned ? W1DataPtr() : nullptr;
    probe->w2_ptr = has_pruned ? W2HalfDataPtr() : nullptr;
    probe->vocab_size = vocab;
    const float* row_b = has_pruned ? w2_row_bound_.data() : nullptr;
    const float* blk_b = has_pruned ? w2_blk_bound_.data() : nullptr;
    const float max_gap = ComputeTreeProbeMaxGap(wide, probe->margin_threshold);
    const DraftShardScoreCtx sctx{
        &views, &row_argmax, markov_blk_max_.data(), num_blks, vocab,      probe->w1_ptr, probe->w2_ptr,
        row_b,  blk_b,       prune_pool_.get(),      wide,     has_pruned, drafts_count,  probe_steps,
        max_gap};
    ScoreDraftShardProbeRows(anchor, sctx, probe);
    return Status::SUCCESS;
}

bool DSparkSpeculator::WillNextTreeStepBypassDraft(const std::vector<TokenId>& prompt_ids,
                                                   const std::vector<TokenId>& token_ids,
                                                   const std::vector<TokenId>& step_tokens) const
{
    if (cfg_.ngram_n <= 0 || step_tokens.empty()) {
        return false;
    }
    const std::size_t total_len = prompt_ids.size() + token_ids.size() + step_tokens.size();
    if (total_len <= 4U) {
        return false;
    }
    next_hist_scratch_.clear();
    next_hist_scratch_.reserve(total_len);
    next_hist_scratch_.insert(next_hist_scratch_.end(), prompt_ids.begin(), prompt_ids.end());
    next_hist_scratch_.insert(next_hist_scratch_.end(), token_ids.begin(), token_ids.end());
    next_hist_scratch_.insert(next_hist_scratch_.end(), step_tokens.begin(), step_tokens.end());
    const int drafts_count = DraftCount();
    const int max_nodes = std::clamp(cfg_.verify_len, 2, DSPARK_MAX_VERIFY_LEN);
    const int full_depth = std::max(1, std::min(DSPARK_MAX_VERIFY_LEN - 1, std::max(drafts_count, max_nodes - 1)));
    if (total_len > 1024U) {
        AllPassageChains pc;
        CollectAllPassageChains(next_hist_scratch_, full_depth, &pc);
        if (pc.n4 > 0 || (pc.n3 == 1 && pc.occ3 >= 3)) {
            return true;
        }
        const std::size_t next_gen = token_ids.size() + step_tokens.size();
        const std::size_t b_lo = draft_tail_active_ ? static_cast<std::size_t>(std::max(0, draft_sink_len_)) : 0U;
        const std::size_t b_hi = draft_tail_active_ ? static_cast<std::size_t>(std::max(0, draft_tail_start_)) : 0U;
        if (cfg_.ngram_n == 2 &&
            IsBlindHoleRareUnique2Gram(next_hist_scratch_, full_depth, next_gen, {b_lo, b_hi}, nullptr)) {
            return true;
        }
    }
    const int bypass_order = (total_len > 1024U) ? 4 : 5;
    if (bypass_order >= cfg_.ngram_n && drafts_count > 0) {
        std::vector<TokenId> tmp;
        if (LookupNgramDrafts(next_hist_scratch_, bypass_order, full_depth, &tmp) &&
            static_cast<int>(tmp.size()) >= std::min(5, drafts_count)) {
            return true;
        }
    }
    return false;
}

namespace {

bool TryBuildLongPassageFastTree(TokenId anchor, const std::vector<TokenId>& history, int max_nodes, int full_depth,
                                 DSparkTreePlan* out_plan)
{
    AllPassageChains pc;
    CollectAllPassageChains(history, full_depth, &pc);
    if (pc.n4 <= 0 && !(pc.n3 == 1 && pc.occ3 >= 3)) {
        return false;
    }
    *out_plan = DSparkTreePlan{};
    out_plan->num_nodes = 1;
    out_plan->tokens[0] = anchor;
    out_plan->parent[0] = -1;
    out_plan->depth[0] = 0;
    AssemblePassageTreeFromChains(anchor, pc, max_nodes, full_depth, out_plan);
    return out_plan->num_nodes >= 2;
}

} // namespace

Status DSparkSpeculator::PopulateTreeProbeFromNeuralOrMarkov(const TreeProposeArgs& args, int max_nodes,
                                                             int drafts_count, DSparkTreeProbeInput* probe)
{
    if (draft_exec_ && drafts_count > 0) {
        const Status rst = RunDraftExecutor(args.context_len, args.anchor, drafts_count, args.text_embedding);
        if (!rst.ok()) {
            return rst;
        }
        last_step_used_neural_draft_ = true;
        const std::int64_t mt0 = prof_enabled_ ? NowUs() : 0;
        std::vector<TokenId> fallback;
        if (!ProbeTreeFromDraftShards(args.anchor, max_nodes, drafts_count, probe).ok() &&
            ProposeSpeculativeGraphDrafts(args.anchor, drafts_count, &fallback).ok()) {
            CopyChainIntoTreeProbe(fallback, probe);
        }
        if (prof_enabled_) {
            prof_stats_.markov_ms += UsToMs(NowUs() - mt0);
        }
        return Status::SUCCESS;
    }
    if (HasMarkovWeights() && drafts_count > 0) {
        std::vector<TokenId> chain;
        ProposeChainFromLogits(args.anchor, nullptr, drafts_count, &chain);
        CopyChainIntoTreeProbe(chain, probe);
    }
    return Status::SUCCESS;
}

Status DSparkSpeculator::ProposeTreeStep(const TreeProposeArgs& args, DSparkTreePlan* out_plan)
{
    last_step_used_neural_draft_ = false;
    if (!out_plan) {
        return Status::INVALID_ARGUMENT;
    }
    const int max_nodes = std::clamp(args.max_nodes > 0 ? args.max_nodes : cfg_.verify_len, 2, DSPARK_MAX_VERIFY_LEN);
    const int drafts_count = DraftCount();
    const int full_depth = std::max(1, std::min(DSPARK_MAX_VERIFY_LEN - 1, std::max(drafts_count, max_nodes - 1)));
    if (args.throttled || draft_kv_neural_blocked_) {
        WaitAsyncCpuJob();
        BuildCpuFallbackTreePlan(args.anchor, args.history, max_nodes, full_depth, out_plan);
        return Status::SUCCESS;
    }
    if (cfg_.ngram_n > 0 && args.history != nullptr && args.history->size() > 1024U) {
        DSparkTreePlan fast_plan{};
        if (TryBuildLongPassageFastTree(args.anchor, *args.history, max_nodes, full_depth, &fast_plan)) {
            WaitAsyncCpuJob();
            *out_plan = fast_plan;
            if (prof_enabled_) {
                prof_stats_.ngram_hits += 1;
            }
            return Status::SUCCESS;
        }
    }

    DSparkTreeProbeInput probe{args.anchor, max_nodes, drafts_count, cfg_.tree_margin_threshold};
    probe.gen_tokens = args.gen_tokens;
    probe.blind_lo = draft_tail_active_ ? static_cast<std::size_t>(std::max(0, draft_sink_len_)) : 0U;
    probe.blind_hi = draft_tail_active_ ? static_cast<std::size_t>(std::max(0, draft_tail_start_)) : 0U;
    probe.history = args.history;
    std::vector<TokenId> ng_vec;
    std::vector<TokenId> alt_ng_vec;
    const bool bypass_4gram = (cfg_.ngram_n > 0 && args.history != nullptr) &&
                              LookupHierarchicalTreeNgrams(*args.history, cfg_.ngram_n, drafts_count, &ng_vec, &probe);
    if (probe.ngram_count > 0 && prof_enabled_) {
        prof_stats_.ngram_hits += 1;
    }
    WaitAsyncCpuJob();
    if (bypass_4gram) {
        ApplyBypass4GramToProbe(*args.history, ng_vec, drafts_count, &alt_ng_vec, &probe);
    } else if (const Status pst = PopulateTreeProbeFromNeuralOrMarkov(args, max_nodes, drafts_count, &probe);
               !pst.ok()) {
        return pst;
    }
    BuildTreePlan(probe, out_plan);
    return Status::SUCCESS;
}

DSparkVerifyOutcome DSparkSpeculator::EvaluateTreeVerify(const DSparkTreePlan& plan,
                                                         const std::vector<TokenId>& target_tokens,
                                                         std::vector<int32_t>* out_commit_rows)
{
    DSparkVerifyOutcome out;
    if (out_commit_rows != nullptr) {
        out_commit_rows->clear();
    }
    const int n_nodes = std::min<int>(plan.num_nodes, static_cast<int>(target_tokens.size()));
    if (n_nodes <= 0) {
        return out;
    }
    int cur = 0;
    if (out_commit_rows != nullptr) {
        out_commit_rows->push_back(0);
    }
    while (cur >= 0 && cur < n_nodes) {
        const TokenId target_tok = target_tokens[static_cast<std::size_t>(cur)];
        int matched_child = -1;
        for (int c = cur + 1; c < n_nodes; ++c) {
            if (plan.parent[static_cast<std::size_t>(c)] == cur &&
                plan.tokens[static_cast<std::size_t>(c)] == target_tok) {
                matched_child = c;
                break;
            }
        }
        out.accepted_tokens.push_back(target_tok);
        out.next_anchor = target_tok;
        if (matched_child < 0) {
            return out;
        }
        if (out_commit_rows != nullptr) {
            out_commit_rows->push_back(matched_child);
        }
        ++out.accepted_drafts;
        cur = matched_child;
    }
    return out;
}

void DSparkSpeculator::OnPrefillBegin(const SpeculatorPrefillBeginArgs& args)
{
    if (args.kv_before_chunk == 0 && !args.has_multimodal && Enabled()) {
        BeginPromptContext(args.prompt_len);
    }
}

Status DSparkSpeculator::OnPrefillChunk(const SpeculatorPrefillChunkArgs& args)
{
    if (!args.exec || !args.sampling_params || args.has_multimodal || !Enabled() || !HasContextModel() ||
        !ShouldUseSpeculative(args.prompt_len, *args.sampling_params) ||
        !ChunkOverlapsDraftWindow(args.kv_before_chunk, args.chunk_len)) {
        return Status::SUCCESS;
    }
    const auto tap_indices = DetectTapOutputs(args.exec->OutputDescs(), TapLayers(), TapCount());
    ModelConfig mc;
    if (tap_indices.empty() || !args.exec->GetConfig(&mc).ok() || mc.hidden_size <= 0) {
        return Status::SUCCESS;
    }
    std::size_t tap_row_offset = 0;
    const int fallback_rows = mc.prefill_len.empty() ? 0 : mc.prefill_len[0];
    const int graph_rows = (args.exec->SeqLen() > 0) ? args.exec->SeqLen() : fallback_rows;
    const auto role_it = mc.graph_execution.profiles.find(mc.graph_role);
    const bool trailing_taps = (role_it != mc.graph_execution.profiles.end() && role_it->second.trailing_taps) ||
                               (ResolveInputAssembly(mc.graph_execution, mc.graph_role) == "kv_delta");
    if (trailing_taps && graph_rows > static_cast<int>(args.chunk_len)) {
        tap_row_offset = static_cast<std::size_t>(graph_rows) - args.chunk_len;
    }
    const TapExtractRange tap_range{tap_row_offset, args.chunk_len, mc.hidden_size};
    return IngestPrefillExecutorTaps(*args.exec, tap_indices, tap_range, args.kv_before_chunk);
}

} // namespace cann_local_lm::engine
