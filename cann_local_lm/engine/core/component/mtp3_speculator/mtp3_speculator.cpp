// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "core/component/mtp3_speculator/mtp3_speculator.h"
#include "core/component/text_embedding/modality_rows.h"

#include "infra/env_utils.h"
#include "infra/log.h"
#include "pipeline/ple_embedding_table.h"
#include "securec.h"
#include "utils/data_type_utils.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fstream>
#if defined(__linux__) || defined(__OHOS__)
#include <fcntl.h>
#include <unistd.h>
#endif
#include <future>
#include <limits>
#include <mutex>
#include <sys/stat.h>
#include <thread>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace cann_local_lm::engine {

namespace {

bool HostProfileEnabled() noexcept
{
    static const bool enabled = []() {
        const char* v = std::getenv("CANN_LLM_PROFILE_HOST");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return enabled;
}

bool FileReadable(const std::string& path)
{
    if (path.empty()) {
        return false;
    }
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0;
}

std::string DirName(const std::string& path)
{
    const std::size_t slash = path.find_last_of('/');
    if (slash == std::string::npos) {
        return ".";
    }
    if (slash == 0) {
        return "/";
    }
    return path.substr(0, slash);
}

int64_t NowUs()
{
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

int64_t NowUsIf(bool enabled) { return enabled ? NowUs() : 0; }

double UsToMs(int64_t us) { return static_cast<double>(us) / 1000.0; }

bool CopyBytes(void* dst, std::size_t dst_max, const void* src, std::size_t count)
{
    if (count == 0) {
        return true;
    }
    if (dst == nullptr || src == nullptr || count > dst_max) {
        return false;
    }
    return memcpy_s(dst, dst_max, src, count) == EOK;
}

bool ZeroBytes(void* dst, std::size_t dst_max, std::size_t count)
{
    if (count == 0) {
        return true;
    }
    if (dst == nullptr || count > dst_max) {
        return false;
    }
    return memset_s(dst, dst_max, 0, count) == EOK;
}

bool WriteExtentPair(const std::shared_ptr<ITensorBuffer>& buf, int32_t start, int32_t count,
                     bool set_cache_zero = false)
{
    if (!buf || !buf->GetData() || buf->GetSize() < 2 * sizeof(int32_t)) {
        return false;
    }
    int32_t vals[2] = {start, count};
    if (!CopyBytes(buf->GetData(), buf->GetSize(), vals, sizeof(vals))) {
        return false;
    }
    if (set_cache_zero) {
        buf->SetCacheStatus(0u);
    }
    return true;
}

bool SetExtentPair(const ModelExecutor& exec, const char* name, int32_t start, int32_t count)
{
    const auto& idx_map = exec.InputNameIndex();
    const auto it = idx_map.find(name);
    if (it == idx_map.end() || it->second >= exec.InputTensors().size()) {
        return false;
    }
    return WriteExtentPair(exec.InputTensors()[it->second], start, count, true);
}

Status WriteScalarTensor(const std::shared_ptr<ITensorBuffer>& buf, int32_t val, bool set_cache_zero = false)
{
    if (!buf || !buf->GetData() || buf->GetSize() < sizeof(int32_t)) {
        return Status::INVALID_STATE;
    }
    if (!CopyBytes(buf->GetData(), buf->GetSize(), &val, sizeof(val))) {
        return Status::FAILURE;
    }
    if (set_cache_zero) {
        buf->SetCacheStatus(0u);
    }
    return Status::SUCCESS;
}

std::shared_ptr<ITensorBuffer> FindInputByName(const ModelExecutor& exec, const char* name)
{
    const auto& idx_map = exec.InputNameIndex();
    const auto it = idx_map.find(name);
    if (it == idx_map.end() || it->second >= exec.InputTensors().size()) {
        return nullptr;
    }
    return exec.InputTensors()[it->second];
}

TokenId ArgmaxFloat32(const float* ptr, std::size_t count)
{
    float best_val = -std::numeric_limits<float>::infinity();
    TokenId best_id = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (ptr[i] > best_val) {
            best_val = ptr[i];
            best_id = static_cast<TokenId>(i);
        }
    }
    return best_id;
}

inline int16_t Fp16BitsToOrderedKey(uint16_t u) noexcept
{
    // Map all FP16 NaN encodings (+NaN and -NaN: (u & 0x7FFF) > 0x7C00) to INT16_MIN so NaN never beats
    // +inf (+31744), finite logits, or -inf (-31745) (ENG-10).
    if ((u & 0x7FFFu) > 0x7C00u) {
        return std::numeric_limits<int16_t>::min();
    }
    const uint16_t mask = ((u & 0x8000u) != 0u) ? static_cast<uint16_t>(0x7FFFu) : static_cast<uint16_t>(0u);
    return static_cast<int16_t>(u ^ mask);
}

#if defined(__aarch64__)
inline int16x8_t Fp16ToOrderedKeyNeon(uint16x8_t u) noexcept
{
    const uint16x8_t abs_u = vandq_u16(u, vdupq_n_u16(0x7FFFu));
    const uint16x8_t is_nan = vcgtq_u16(abs_u, vdupq_n_u16(0x7C00u));
    const uint16x8_t sign_mask = vcltq_s16(vreinterpretq_s16_u16(u), vdupq_n_s16(0));
    const int16x8_t key = vreinterpretq_s16_u16(veorq_u16(u, vandq_u16(sign_mask, vdupq_n_u16(0x7FFFu))));
    return vbslq_s16(is_nan, vdupq_n_s16(std::numeric_limits<int16_t>::min()), key);
}

void UpdateArgmaxBestRange(const uint16_t* uptr, std::size_t begin, std::size_t end, int16_t& best_key,
                           TokenId& best_id) noexcept
{
    for (std::size_t idx = begin; idx < end; ++idx) {
        const int16_t k = Fp16BitsToOrderedKey(uptr[idx]);
        if (k > best_key) {
            best_key = k;
            best_id = static_cast<TokenId>(idx);
        }
    }
}

TokenId ArgmaxFp16Neon(const __fp16* ptr, std::size_t count)
{
    const auto* uptr = reinterpret_cast<const uint16_t*>(ptr);
    int16_t best_key = std::numeric_limits<int16_t>::min();
    TokenId best_id = 0;
    std::size_t i = 0;
    for (; i + 64 <= count; i += 64) {
        int16x8_t k0 = Fp16ToOrderedKeyNeon(vld1q_u16(uptr + i));
        int16x8_t k1 = Fp16ToOrderedKeyNeon(vld1q_u16(uptr + i + 8));
        int16x8_t k2 = Fp16ToOrderedKeyNeon(vld1q_u16(uptr + i + 16));
        int16x8_t k3 = Fp16ToOrderedKeyNeon(vld1q_u16(uptr + i + 24));
        int16x8_t k4 = Fp16ToOrderedKeyNeon(vld1q_u16(uptr + i + 32));
        int16x8_t k5 = Fp16ToOrderedKeyNeon(vld1q_u16(uptr + i + 40));
        int16x8_t k6 = Fp16ToOrderedKeyNeon(vld1q_u16(uptr + i + 48));
        int16x8_t k7 = Fp16ToOrderedKeyNeon(vld1q_u16(uptr + i + 56));
        int16x8_t m0 = vmaxq_s16(vmaxq_s16(k0, k1), vmaxq_s16(k2, k3));
        int16x8_t m1 = vmaxq_s16(vmaxq_s16(k4, k5), vmaxq_s16(k6, k7));
        const int16_t blk_max = vmaxvq_s16(vmaxq_s16(m0, m1));
        if (blk_max > best_key) {
            UpdateArgmaxBestRange(uptr, i, i + 64, best_key, best_id);
        }
    }
    UpdateArgmaxBestRange(uptr, i, count, best_key, best_id);
    return best_id;
}
#endif

TokenId ArgmaxFp16Bits(const uint16_t* uptr, std::size_t count) noexcept
{
#if defined(__aarch64__)
    return ArgmaxFp16Neon(reinterpret_cast<const __fp16*>(uptr), count);
#else
    int16_t best_key = std::numeric_limits<int16_t>::min();
    TokenId best_id = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const int16_t k = Fp16BitsToOrderedKey(uptr[i]);
        if (k > best_key) {
            best_key = k;
            best_id = static_cast<TokenId>(i);
        }
    }
    return best_id;
#endif
}

class RowArgmaxPool {
public:
    static RowArgmaxPool& Instance();
    RowArgmaxPool(const RowArgmaxPool&) = delete;
    RowArgmaxPool& operator=(const RowArgmaxPool&) = delete;
    RowArgmaxPool(RowArgmaxPool&&) noexcept = delete;
    RowArgmaxPool& operator=(RowArgmaxPool&&) noexcept = delete;
    void RunRows(const uint16_t* base, std::size_t stride, std::size_t count, std::size_t nrows, TokenId* out);

private:
    static constexpr std::size_t WORKERS = 3;

    RowArgmaxPool();
    ~RowArgmaxPool();
    void WorkerLoop(std::size_t worker_id);

    std::mutex call_mu_;
    std::mutex mu_;
    std::condition_variable cv_;
    uint64_t gen_ = 0;
    bool stop_ = false;
    const uint16_t* base_ = nullptr;
    std::size_t stride_ = 0;
    std::size_t count_ = 0;
    std::size_t nrows_ = 0;
    TokenId* out_ = nullptr;
    std::atomic<int> pending_{0};
    std::thread workers_[WORKERS];
};

RowArgmaxPool& RowArgmaxPool::Instance()
{
    static RowArgmaxPool pool;
    return pool;
}

RowArgmaxPool::RowArgmaxPool()
{
    for (std::size_t w = 0; w < WORKERS; ++w) {
        workers_[w] = std::thread([this, w]() { WorkerLoop(w + 1); });
    }
}

RowArgmaxPool::~RowArgmaxPool()
{
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    for (std::size_t w = 0; w < WORKERS; ++w) {
        if (workers_[w].joinable()) {
            workers_[w].join();
        }
    }
}

void RowArgmaxPool::RunRows(const uint16_t* base, std::size_t stride, std::size_t count, std::size_t nrows,
                            TokenId* out)
{
    if (nrows <= 1) {
        if (nrows == 1) {
            out[0] = ArgmaxFp16Bits(base, count);
        }
        return;
    }
    // Serialize concurrent callers across executors on this singleton pool (ENG-06).
    std::lock_guard<std::mutex> call_lk(call_mu_);
    std::unique_lock<std::mutex> lk(mu_);
    base_ = base;
    stride_ = stride;
    count_ = count;
    nrows_ = nrows;
    out_ = out;
    pending_.store(static_cast<int>(nrows - 1), std::memory_order_release);
    ++gen_;
    lk.unlock();
    cv_.notify_all();
    out[0] = ArgmaxFp16Bits(base, count);
    while (pending_.load(std::memory_order_acquire) > 0) {
        std::this_thread::yield();
    }
}

void RowArgmaxPool::WorkerLoop(std::size_t worker_id)
{
    uint64_t seen = 0;
    while (true) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this, seen]() { return stop_ || gen_ != seen; });
        if (stop_) {
            return;
        }
        seen = gen_;
        const uint16_t* base = base_;
        const std::size_t stride = stride_;
        const std::size_t count = count_;
        const std::size_t nrows = nrows_;
        TokenId* out = out_;
        lk.unlock();
        // Strided row loop handles arbitrary nrows (including nrows >= 5) without deadlock (ENG-06).
        int completed = 0;
        std::size_t r = worker_id;
        while (r < nrows) {
            out[r] = ArgmaxFp16Bits(base + r * stride, count);
            ++completed;
            r += WORKERS;
        }
        if (completed > 0) {
            pending_.fetch_sub(completed, std::memory_order_release);
        }
    }
}

int ParseClampedEnvInt(const char* primary, const char* legacy, int fallback, int lo, int hi) noexcept
{
    const char* s = GetEnvWithFallback(primary, legacy);
    if (!s || s[0] == '\0') {
        return fallback;
    }
    const int v = std::atoi(s);
    return (v >= lo && v <= hi) ? v : fallback;
}

float ParsePositiveEnvFloat(const char* primary, const char* legacy, float fallback) noexcept
{
    const char* s = GetEnvWithFallback(primary, legacy);
    if (!s || s[0] == '\0') {
        return fallback;
    }
    const float v = std::strtof(s, nullptr);
    return (v > 0.0f) ? v : fallback;
}

bool IsDegenerateTailLoop(const std::vector<TokenId>& hist) noexcept
{
    if (hist.size() < 4) {
        return false;
    }
    const std::size_t n = hist.size();
    const TokenId last = hist[n - 1];
    const bool single_loop = (hist[n - 2] == last && hist[n - 3] == last);
    const bool pair_loop = (hist[n - 3] == last && hist[n - 2] == hist[n - 4]);
    return single_loop || pair_loop;
}

bool TryMatchStridePeriod(const std::vector<TokenId>& hist, std::size_t period, std::size_t need, int vocab,
                          std::vector<TokenId>* out)
{
    constexpr std::size_t maxPeriod = 32;
    const auto* rows = hist.data() + hist.size() - 3 * period;
    std::array<TokenId, maxPeriod> proposal{};
    bool changed = false;
    for (std::size_t i = 0; i < period; ++i) {
        const int64_t a = rows[i];
        const int64_t b = rows[period + i];
        const int64_t c = rows[2 * period + i];
        const int64_t delta = c - b;
        if (b - a != delta || (delta != 0 && changed) || a < 0 || a >= vocab || c < 0 || c >= vocab) {
            return false;
        }
        changed = changed || (delta != 0);
        if (i < need) {
            const int64_t guess = c + delta;
            if (guess < 0 || guess >= vocab) {
                return false;
            }
            proposal[i] = static_cast<TokenId>(guess);
        }
    }
    if (!changed) {
        return false;
    }
    out->insert(out->end(), proposal.data(), proposal.data() + need);
    return true;
}

// An optional proposal for templated text. Search the generated suffix only.
// At most one column may vary, with the same delta over three complete periods.
// Token IDs are opaque: no proposal is emitted without the ordinary target check.
bool MatchStridedHistory(const std::vector<TokenId>& hist, std::size_t need, int vocab, std::vector<TokenId>* out)
{
    constexpr std::size_t maxPeriod = 32;
    constexpr std::size_t minPeriod = 3;
    const auto limit = std::min(maxPeriod, hist.size() / 3);
    if (out == nullptr || need == 0u || need > limit || vocab <= 0 || IsDegenerateTailLoop(hist)) {
        return false;
    }
    for (auto period = std::max(need, minPeriod); period <= limit; ++period) {
        if (TryMatchStridePeriod(hist, period, need, vocab, out)) {
            return true;
        }
    }
    return false;
}

bool MatchPromptSuffixNgram(const std::vector<TokenId>& prompt, const std::vector<TokenId>& gen, std::size_t gram,
                            std::size_t need, std::vector<TokenId>* out)
{
    const std::size_t total = prompt.size() + gen.size();
    if (prompt.size() <= gram + need || total < gram) {
        return false;
    }
    std::vector<TokenId> suffix(gram);
    for (std::size_t k = 0; k < gram; ++k) {
        const std::size_t idx = total - gram + k;
        suffix[k] = (idx < prompt.size()) ? prompt[idx] : gen[idx - prompt.size()];
    }
    const TokenId tail_last = suffix[gram - 1];
    std::size_t pos = prompt.size() - gram - need;
    while (pos > 0) {
        --pos;
        if (prompt[pos + gram - 1] != tail_last) {
            continue;
        }
        if (std::equal(suffix.begin(), suffix.end() - 1, prompt.begin() + static_cast<std::ptrdiff_t>(pos))) {
            out->insert(out->end(), prompt.begin() + static_cast<std::ptrdiff_t>(pos + gram),
                        prompt.begin() + static_cast<std::ptrdiff_t>(pos + gram + need));
            return true;
        }
    }
    return false;
}

void InvalidateTensorBeforeCpuRead(const std::shared_ptr<ITensorBuffer>& t)
{
    if (t && t->GetCacheStatus() != 0u && hiai::InvalidateTensorForCpuRead(t) != hiai::SUCCESS) {
        CANN_LLM_LOGW("mtp3.state_sync: NPU->CPU cache invalidate failed (status=%u)",
                      static_cast<unsigned>(t->GetCacheStatus()));
    }
}

std::size_t ResolveBankSlotCount(const std::vector<int32_t>& dims, std::size_t verify_rows, int committed_slot)
{
    if (dims.empty() || committed_slot < 0) {
        return 0u;
    }
    // HiAI NDK pads 3D banked conv states [SLOTS, PACKED, 4] to 4D [1, SLOTS, PACKED, 4].
    // Check 4D-padded layout FIRST so committed_slot == 0 still resolves SLOTS instead of leading 1 (ENG-14).
    if (dims.size() >= 2 && dims[0] == 1 && verify_rows > 1 && static_cast<std::size_t>(dims[1]) == verify_rows &&
        dims[1] > committed_slot) {
        return static_cast<std::size_t>(dims[1]);
    }
    if (dims[0] > committed_slot) {
        return static_cast<std::size_t>(dims[0]);
    }
    return 0u;
}

std::vector<int32_t> StripLeadingOnes(const std::vector<int32_t>& dims)
{
    std::size_t first = 0;
    while (first + 1 < dims.size() && dims[first] == 1) {
        ++first;
    }
    return std::vector<int32_t>(dims.begin() + static_cast<std::ptrdiff_t>(first), dims.end());
}

bool IsStopOrEosToken(TokenId tok, const std::vector<TokenId>* stop_token_ids, int eos_token_id)
{
    if (eos_token_id >= 0 && tok == static_cast<TokenId>(eos_token_id)) {
        return true;
    }
    if (stop_token_ids != nullptr && !stop_token_ids->empty()) {
        return std::find(stop_token_ids->begin(), stop_token_ids->end(), tok) != stop_token_ids->end();
    }
    return false;
}

std::size_t PositiveOrOne(int32_t value) noexcept { return value > 0 ? static_cast<std::size_t>(value) : 1u; }

std::pair<std::size_t, std::size_t> ResolveSlotCounts(const std::shared_ptr<ITensorBuffer>& src,
                                                      const std::shared_ptr<ITensorBuffer>& dst, int src_slot,
                                                      std::size_t src_verify_rows, std::size_t dst_verify_rows)
{
    const auto& sd = src->GetTensorDesc().dims;
    const auto& dd = dst->GetTensorDesc().dims;
    // Distinguish unbatched single-slot tensors (e.g. conv [1,8192,4], rstate [32,128,128])
    // from batched multi-slot checkpoint tensors including HiAI NDK 4D-padded [1, SLOTS, PACKED, 4] (ENG-14).
    const auto sd_sq = StripLeadingOnes(sd);
    const auto dd_sq = StripLeadingOnes(dd);
    std::size_t s_slots = 1;
    std::size_t d_slots = 1;
    if (sd_sq.size() + 1 == dd_sq.size()) {
        d_slots = PositiveOrOne(dd_sq[0]);
    } else if (sd_sq.size() == dd_sq.size() + 1) {
        s_slots = PositiveOrOne(sd_sq[0]);
    } else if (sd_sq.size() == dd_sq.size() && (sd_sq[0] != dd_sq[0] || (sd_sq[0] > 0 && sd_sq[0] <= 16))) {
        s_slots = PositiveOrOne(sd_sq[0]);
        d_slots = PositiveOrOne(dd_sq[0]);
    }
    if (src_verify_rows > 1) {
        const std::size_t resolved = ResolveBankSlotCount(sd, src_verify_rows, std::max(0, src_slot));
        if (resolved == src_verify_rows && src->GetSize() % resolved == 0u) {
            s_slots = resolved;
        }
    }
    if (dst_verify_rows > 1) {
        const std::size_t resolved = ResolveBankSlotCount(dd, dst_verify_rows, 0);
        if (resolved == dst_verify_rows && dst->GetSize() % resolved == 0u) {
            d_slots = resolved;
        }
    }
    return {s_slots, d_slots};
}

void CopyFloat32ToFp16(const uint8_t* sp, uint16_t* dh, std::size_t elems)
{
    const auto* sf = reinterpret_cast<const float*>(sp);
    std::size_t i = 0;
#if defined(__aarch64__)
    for (; i + 8 <= elems; i += 8) {
        float16x4_t lo = vcvt_f16_f32(vld1q_f32(sf + i));
        float16x4_t hi = vcvt_f16_f32(vld1q_f32(sf + i + 4));
        vst1q_u16(dh + i, vreinterpretq_u16_f16(vcombine_f16(lo, hi)));
    }
    for (; i < elems; ++i) {
        const __fp16 h = static_cast<__fp16>(sf[i]);
        static_cast<void>(CopyBytes(dh + i, sizeof(uint16_t), &h, sizeof(uint16_t)));
    }
#else
    for (; i < elems; ++i) {
        dh[i] = FloatToHalfBits(sf[i]);
    }
#endif
}

void CopyFp16ToFloat32(const uint8_t* sp, float* df, std::size_t elems)
{
    const auto* sh = reinterpret_cast<const uint16_t*>(sp);
    std::size_t i = 0;
#if defined(__aarch64__)
    for (; i + 8 <= elems; i += 8) {
        uint16x8_t h = vld1q_u16(sh + i);
        vst1q_f32(df + i, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h))));
        vst1q_f32(df + i + 4, vcvt_high_f32_f16(vreinterpretq_f16_u16(h)));
    }
#endif
    for (; i < elems; ++i) {
        df[i] = HalfBitsToFloat(sh[i]);
    }
}

void CopySlotTensor(const std::shared_ptr<ITensorBuffer>& dst, const std::shared_ptr<ITensorBuffer>& src, int src_slot,
                    std::size_t src_verify_rows = 0, std::size_t dst_verify_rows = 0)
{
    if (!dst || !src || !dst->GetData() || !src->GetData()) {
        return;
    }
    InvalidateTensorBeforeCpuRead(src);
    if (src->GetTensorDesc().dims.empty() || dst->GetTensorDesc().dims.empty()) {
        return;
    }
    const auto [s_slots, d_slots] = ResolveSlotCounts(src, dst, src_slot, src_verify_rows, dst_verify_rows);
    const std::size_t eff_slot = (src_slot >= 0 && static_cast<std::size_t>(src_slot) < s_slots) ?
                                     static_cast<std::size_t>(src_slot) :
                                     0u;
    const std::size_t s_lane = src->GetSize() / s_slots;
    const std::size_t d_lane = dst->GetSize() / d_slots;
    const auto* sp = static_cast<const uint8_t*>(src->GetData()) + eff_slot * s_lane;
    const DataType src_dt = src->GetTensorDesc().dataType;
    const DataType dst_dt = dst->GetTensorDesc().dataType;
    if (src_dt == DataType::FLOAT32 && dst_dt == DataType::FLOAT16) {
        const std::size_t elems = std::min(s_lane / sizeof(float), d_lane / sizeof(uint16_t));
        CopyFloat32ToFp16(sp, static_cast<uint16_t*>(dst->GetData()), elems);
    } else if (src_dt == DataType::FLOAT16 && dst_dt == DataType::FLOAT32) {
        const std::size_t elems = std::min(s_lane / sizeof(uint16_t), d_lane / sizeof(float));
        CopyFp16ToFloat32(sp, static_cast<float*>(dst->GetData()), elems);
    } else {
        const std::size_t n = std::min(s_lane, d_lane);
        static_cast<void>(CopyBytes(dst->GetData(), dst->GetSize(), sp, n));
    }
    dst->SetCacheStatus(0u);
}

void CopyFullTensor(const std::shared_ptr<ITensorBuffer>& dst, const std::shared_ptr<ITensorBuffer>& src)
{
    if (!dst || !src || !dst->GetData() || !src->GetData()) {
        return;
    }
    InvalidateTensorBeforeCpuRead(src);
    const std::size_t n = std::min(dst->GetSize(), src->GetSize());
    static_cast<void>(CopyBytes(dst->GetData(), dst->GetSize(), src->GetData(), n));
    dst->SetCacheStatus(0u);
}

void CopyFullTensorIfDistinct(const std::shared_ptr<ITensorBuffer>& dst, const std::shared_ptr<ITensorBuffer>& src)
{
    if (dst != nullptr && src != nullptr && dst != src) {
        CopyFullTensor(dst, src);
    }
}

void CopyStatePoolSlot(LinearStatePool* dst, const LinearStatePool* src, int src_slot, std::size_t src_verify_rows = 0,
                       std::size_t dst_verify_rows = 0)
{
    if (dst == nullptr || src == nullptr || dst == src) {
        return;
    }
    bool logged = false;
    for (int layer : src->LinearLayerIds()) {
        auto sc = src->ConvTensor(layer);
        auto dc = dst->ConvTensor(layer);
        auto sr = src->RTensor(layer);
        auto dr = dst->RTensor(layer);
        if (!logged && sc != nullptr && dc != nullptr && sr != nullptr && dr != nullptr) {
            CANN_LLM_LOGI("mtp3.state_bridge: L%d conv(%zu B, rank=%zu, dt=%d)->(%zu B, rank=%zu, dt=%d) "
                          "r(%zu B, rank=%zu, dt=%d)->(%zu B, rank=%zu, dt=%d) src_slot=%d",
                          layer, sc->GetSize(), sc->GetTensorDesc().dims.size(),
                          static_cast<int>(sc->GetTensorDesc().dataType), dc->GetSize(),
                          dc->GetTensorDesc().dims.size(), static_cast<int>(dc->GetTensorDesc().dataType),
                          sr->GetSize(), sr->GetTensorDesc().dims.size(),
                          static_cast<int>(sr->GetTensorDesc().dataType), dr->GetSize(),
                          dr->GetTensorDesc().dims.size(), static_cast<int>(dr->GetTensorDesc().dataType), src_slot);
            logged = true;
        }
        CopySlotTensor(dc, sc, src_slot, src_verify_rows, dst_verify_rows);
        CopySlotTensor(dr, sr, src_slot, src_verify_rows, dst_verify_rows);
    }
    for (int layer : src->FullLayerIds()) {
        CopyFullTensorIfDistinct(dst->QsaTensor(layer, LinearStatePool::StateKind::QsaScale),
                                 src->QsaTensor(layer, LinearStatePool::StateKind::QsaScale));
        CopyFullTensorIfDistinct(dst->QsaTensor(layer, LinearStatePool::StateKind::QsaIndex),
                                 src->QsaTensor(layer, LinearStatePool::StateKind::QsaIndex));
        CopyFullTensorIfDistinct(dst->QsaTensor(layer, LinearStatePool::StateKind::QsaTail),
                                 src->QsaTensor(layer, LinearStatePool::StateKind::QsaTail));
    }
    CopyFullTensorIfDistinct(dst->PleHistoryTensor(), src->PleHistoryTensor());
}

std::size_t LeadingSlotsFromStateDesc(const std::vector<int32_t>& d, bool is_conv) noexcept
{
    if (is_conv) {
        if (d.size() >= 4u && d[0] == 1 && d[1] > 1 && d[1] <= 16) {
            return static_cast<std::size_t>(d[1]);
        }
        return (!d.empty() && d[0] > 0) ? static_cast<std::size_t>(d[0]) : 1u;
    }
    if ((d.size() >= 4u || d.size() == 2u) && d[0] > 0) {
        return static_cast<std::size_t>(d[0]);
    }
    if (d.size() == 3u && d[0] > 0 && d[0] <= 16) {
        return static_cast<std::size_t>(d[0]);
    }
    return 1u;
}

std::size_t DetectStatePoolSlotCount(const std::shared_ptr<LinearStatePool>& pool) noexcept
{
    if (pool == nullptr) {
        return 0u;
    }
    for (int layer : pool->LinearLayerIds()) {
        if (auto r = pool->RTensor(layer); r != nullptr) {
            return LeadingSlotsFromStateDesc(r->GetTensorDesc().dims, false);
        }
        if (auto c = pool->ConvTensor(layer); c != nullptr) {
            return LeadingSlotsFromStateDesc(c->GetTensorDesc().dims, true);
        }
    }
    return 0u;
}

std::pair<std::string, int> ResolveVerifyArtifact(const std::string& dir)
{
    const char* verify_env = GetEnvWithFallback("CANN_LM_MTP3_VERIFY_OMC", "CANN_LLM_MTP3_VERIFY_OMC");
    if (verify_env != nullptr && FileReadable(verify_env)) {
        return {std::string(verify_env), 4};
    }
    const char* backend_env = std::getenv("CANN_LM_VERIFY_BACKEND");
    const bool force_graph = (backend_env != nullptr && std::strcmp(backend_env, "graph") == 0);
    const bool force_mega = (backend_env != nullptr &&
                             (std::strcmp(backend_env, "megakernel") == 0 || std::strcmp(backend_env, "mega") == 0));
    const std::string mega = dir + "/mega_verify_s4.omc";
    if (!force_graph && FileReadable(mega)) {
        return {mega, 4};
    }
    if (force_mega) {
        return {mega, 4};
    }
    return {dir + "/verify_s4.omc", 4};
}

void ApplySpecOverride(const SpeculativeArtifact* spec_override, std::string& verify_omc, int& verify_rows,
                       std::string& draft_omc, std::string& draft_prefill_omc)
{
    if (spec_override == nullptr) {
        return;
    }
    if (!spec_override->verify_omc.path.empty() && FileReadable(spec_override->verify_omc.path)) {
        verify_omc = spec_override->verify_omc.path;
        if (spec_override->verify_len >= 2 && spec_override->verify_len <= 8) {
            verify_rows = spec_override->verify_len;
        }
    }
    if (!spec_override->draft_omc.empty() && FileReadable(spec_override->draft_omc)) {
        draft_omc = spec_override->draft_omc;
    }
    if (!spec_override->context_prefill_omc.empty() && FileReadable(spec_override->context_prefill_omc)) {
        draft_prefill_omc = spec_override->context_prefill_omc;
    }
}

bool AllMtp3ArtifactsReadable(const std::string& verify_omc, const std::string& draft_omc,
                              const std::string& draft_prefill_omc, const std::string& rotary_bin)
{
    const bool rotary_ok = OnDemandRopeEnabled() || FileReadable(rotary_bin);
    return FileReadable(verify_omc) && FileReadable(draft_omc) && FileReadable(draft_prefill_omc) && rotary_ok;
}

std::string ResolveShortlistPath(const std::string& dir)
{
    if (const char* sl_env = GetEnvWithFallback("CANN_LM_MTP3_SHORTLIST_PATH", "CANN_LLM_MTP3_SHORTLIST_PATH");
        sl_env != nullptr && FileReadable(sl_env)) {
        return sl_env;
    }
    if (FileReadable(dir + "/mtp_shortlist_ids.bin")) {
        return dir + "/mtp_shortlist_ids.bin";
    }
    if (FileReadable(dir + "/shortlist_ids.bin")) {
        return dir + "/shortlist_ids.bin";
    }
    return {};
}

std::vector<int32_t> SqueezeNonUnitDims(const std::vector<int32_t>& dims)
{
    std::vector<int32_t> sq;
    sq.reserve(dims.size());
    for (int32_t v : dims) {
        if (v != 1) {
            sq.push_back(v);
        }
    }
    return sq;
}

std::size_t LastNonUnitDim(const std::shared_ptr<ITensorBuffer>& t)
{
    if (!t) {
        return 0;
    }
    // HiAI NDK pads 2D/3D tensors to 4D NCHW with trailing 1s (e.g. [S, D, 1, 1]).
    const auto& dims = t->GetTensorDesc().dims;
    for (auto it = dims.rbegin(); it != dims.rend(); ++it) {
        if (*it > 1) {
            return static_cast<std::size_t>(*it);
        }
    }
    return 0;
}

Status BindAliasedDraftOutput(ModelExecutor& exec, std::size_t out_idx,
                              const std::vector<std::shared_ptr<ITensorBuffer>>& outputs, std::vector<bool>& used,
                              std::size_t& bound)
{
    const auto& out_tensor = exec.OutputTensors()[out_idx];
    if (!out_tensor) {
        return Status::SUCCESS;
    }
    const auto& od = out_tensor->GetTensorDesc();
    const auto od_sq = SqueezeNonUnitDims(od.dims);
    for (std::size_t bi = 0; bi < outputs.size(); ++bi) {
        if (used[bi] || !outputs[bi]) {
            continue;
        }
        const auto& bd = outputs[bi]->GetTensorDesc();
        if ((od.dims == bd.dims || od_sq == SqueezeNonUnitDims(bd.dims)) && od.dataType == bd.dataType) {
            Status st = exec.BindOutputBuffer(out_idx, outputs[bi]);
            if (!st.ok()) {
                return st;
            }
            used[bi] = true;
            ++bound;
            return Status::SUCCESS;
        }
    }
    return Status::SUCCESS;
}

Status BindMatchingDraftOutputs(ModelExecutor& exec, const std::vector<std::shared_ptr<ITensorBuffer>>& outputs,
                                std::size_t start_idx, const char* tag)
{
    const std::size_t out_cnt = exec.OutputTensorCount();
    if (out_cnt == start_idx + outputs.size()) {
        for (std::size_t i = 0; i < outputs.size(); ++i) {
            Status st = exec.BindOutputBuffer(start_idx + i, outputs[i]);
            if (!st.ok()) {
                return st;
            }
        }
        return Status::SUCCESS;
    }
    if (out_cnt < start_idx || out_cnt > start_idx + outputs.size()) {
        CANN_LLM_LOGE("mtp3.bind: unexpected %s output count=%zu (expect %zu..%zu)", tag, out_cnt, start_idx,
                      start_idx + outputs.size());
        return Status::INVALID_ARGUMENT;
    }
    std::vector<bool> used(outputs.size(), false);
    std::size_t bound = 0;
    for (std::size_t oi = start_idx; oi < out_cnt; ++oi) {
        Status st = BindAliasedDraftOutput(exec, oi, outputs, used, bound);
        if (!st.ok()) {
            return st;
        }
    }
    CANN_LLM_LOGI("mtp3.bind: %s uses in-place bank I/O (outputs=%zu, aliased=%zu, tail_aliased=%d)", tag, out_cnt,
                  bound, (!outputs.empty() && used.back()) ? 1 : 0);
    return Status::SUCCESS;
}

struct EmbedRowCopySpan {
    std::size_t pair_count = 0u;
    std::size_t row_bytes = 0u;
    bool same_backing = false;
};

Status CopyEmbedRows(uint8_t* dst, std::size_t dst_cap, const uint8_t* src, const EmbedRowCopySpan& span, bool* copied)
{
    if (!span.same_backing) {
        if (!CopyBytes(dst, dst_cap, src, span.pair_count * span.row_bytes)) {
            return Status::FAILURE;
        }
        *copied = true;
        return Status::SUCCESS;
    }
    if (dst == src) {
        *copied = true;
        return Status::SUCCESS;
    }
    if (src < dst) {
        return Status::SUCCESS;
    }
    for (std::size_t r = 0u; r < span.pair_count; ++r) {
        if (!CopyBytes(dst + r * span.row_bytes, span.row_bytes, src + r * span.row_bytes, span.row_bytes)) {
            return Status::FAILURE;
        }
    }
    *copied = true;
    return Status::SUCCESS;
}

Status TryCopyPrefillEmbedSlice(const Mtp3PrefillInput& input, const Mtp3NextEmbedRequest& req,
                                const std::shared_ptr<ITensorBuffer>& emb_in, bool* copied)
{
    *copied = false;
    const bool table_matches_fp16 = input.has_multimodal || (input.text_embedding == nullptr) ||
                                    (input.text_embedding->Loaded() &&
                                     input.text_embedding->TableType() == EmbeddingType::Fp16);
    if (!input.prefill_embed || input.prefill_embed->GetData() == nullptr || !table_matches_fp16 ||
        input.prefill_embed->GetTensorDesc().dataType != DataType::FLOAT16 ||
        emb_in->GetTensorDesc().dataType != DataType::FLOAT16) {
        return Status::SUCCESS;
    }
    if (req.tok_offset > input.live_count || req.pair_count > input.live_count - req.tok_offset) {
        return Status::SUCCESS;
    }
    const std::size_t row_emb = req.hidden_width * sizeof(uint16_t);
    const std::size_t src_rows = input.prefill_embed->GetSize() / row_emb;
    const std::size_t dst_rows = emb_in->GetSize() / row_emb;
    if (input.prefill_embed_row_offset > src_rows || req.tok_offset > src_rows - input.prefill_embed_row_offset) {
        return Status::SUCCESS;
    }
    const std::size_t src_row = input.prefill_embed_row_offset + req.tok_offset;
    if (req.pair_count > src_rows - src_row || req.pair_count > dst_rows) {
        return Status::SUCCESS;
    }
    const auto* src_bytes = static_cast<const uint8_t*>(input.prefill_embed->GetData()) + src_row * row_emb;
    auto* dst_bytes = static_cast<uint8_t*>(emb_in->GetData());
    const EmbedRowCopySpan span{req.pair_count, row_emb, hiai::TensorsShareBacking(input.prefill_embed, emb_in)};
    return CopyEmbedRows(dst_bytes, emb_in->GetSize(), src_bytes, span, copied);
}

TokenId DecodeInt32DraftToken(ITensorBuffer* logits, const std::vector<TokenId>& shortlist_ids, int vocab_size)
{
    if (logits->GetSize() < sizeof(int32_t)) {
        return 0;
    }
    const int32_t raw = *static_cast<const int32_t*>(logits->GetData());
    if (raw < 0) {
        return 0;
    }
    const std::size_t idx = static_cast<std::size_t>(raw);
    if (!shortlist_ids.empty()) {
        return idx < shortlist_ids.size() ? shortlist_ids[idx] : 0;
    }
    return (vocab_size <= 0 || raw < vocab_size) ? static_cast<TokenId>(raw) : 0;
}

TokenId ArgmaxDraftLogits(ITensorBuffer* logits, std::size_t count)
{
    if (logits->GetTensorDesc().dataType == DataType::FLOAT32) {
        if (logits->GetSize() < count * sizeof(float)) {
            return 0;
        }
        return ArgmaxFloat32(static_cast<const float*>(logits->GetData()), count);
    }
    if (logits->GetSize() < count * sizeof(uint16_t)) {
        return 0;
    }
#if defined(__aarch64__)
    return ArgmaxFp16Neon(static_cast<const __fp16*>(logits->GetData()), count);
#else
    const auto* ptr = static_cast<const uint16_t*>(logits->GetData());
    float best_val = -std::numeric_limits<float>::infinity();
    TokenId raw = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const float v = HalfBitsToFloat(ptr[i]);
        if (v > best_val) {
            best_val = v;
            raw = static_cast<TokenId>(i);
        }
    }
    return raw;
#endif
}

std::string ResolveDefaultDraftArtifact(const std::string& dir)
{
    const std::string draft_s3_omc = dir + "/draft_s3.omc";
    const char* ds3_env = GetEnvWithFallback("CANN_LM_DRAFT_S3", "CANN_LLM_DRAFT_S3");
    const bool allow_s3 = !(ds3_env != nullptr && std::strcmp(ds3_env, "0") == 0);
    return (allow_s3 && FileReadable(draft_s3_omc)) ? draft_s3_omc : (dir + "/mtp_draft.omc");
}

uint16_t RoundSubnormalFp16(uint32_t sign, uint32_t mant, int32_t half_exp) noexcept
{
    if (half_exp < -10) {
        return static_cast<uint16_t>(sign);
    }
    const uint32_t sig = mant | 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - half_exp);
    const uint32_t truncated = sig >> shift;
    const uint32_t remainder = sig & ((1u << shift) - 1u);
    const uint32_t halfway = 1u << (shift - 1u);
    uint32_t rounded = truncated;
    if (remainder > halfway || (remainder == halfway && (truncated & 1u) != 0u)) {
        ++rounded;
    }
    return static_cast<uint16_t>(sign | rounded);
}

void AdviseFileDontNeed(const std::string& path)
{
#if (defined(__linux__) || defined(__OHOS__)) && defined(POSIX_FADV_DONTNEED)
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd >= 0) {
        static_cast<void>(::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED));
        ::close(fd);
    }
#else
    static_cast<void>(path);
#endif
}

Status ValidateShortlistTokens(const std::vector<int32_t>& raw, int vocab_size, const std::string& path)
{
    bool strictly_sorted = true;
    for (std::size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] < 0 || (vocab_size > 0 && raw[i] >= vocab_size)) {
            CANN_LLM_LOGE("mtp3.shortlist: out-of-range token id %d at index %zu (vocab_size=%d)", raw[i], i,
                          vocab_size);
            return Status::INVALID_ARGUMENT;
        }
        if (i > 0 && raw[i] <= raw[i - 1]) {
            strictly_sorted = false;
        }
    }
    if (!strictly_sorted) {
        std::vector<int32_t> sorted = raw;
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
            CANN_LLM_LOGE("mtp3.shortlist: duplicate token IDs in %s", path.c_str());
            return Status::INVALID_ARGUMENT;
        }
    }
    return Status::SUCCESS;
}

bool HasVerifyMaskOrSlidingInput(const std::unordered_map<std::string, std::size_t>& idx)
{
    return (idx.find("attention_mask") != idx.end()) || (idx.find("mask_full") != idx.end()) ||
           (idx.find("mask_sliding") != idx.end()) || (idx.find("sliding_kv_pos") != idx.end());
}

bool IsOptionalInt32BufferOfSize(const std::shared_ptr<ITensorBuffer>& buf, std::size_t expected_bytes) noexcept
{
    return !buf || (buf->GetTensorDesc().dataType == DataType::INT32 && buf->GetSize() == expected_bytes);
}

} // namespace

uint16_t OnDemandRope::FloatToFp16Rne(float value) noexcept
{
    uint32_t bits = 0u;
    std::copy_n(reinterpret_cast<const unsigned char*>(&value), sizeof(bits), reinterpret_cast<unsigned char*>(&bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;
    if (exp == 0xFFu) {
        if (mant == 0u) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        const uint32_t qnan = (mant >> 13) | 0x0200u;
        return static_cast<uint16_t>(sign | 0x7C00u | qnan);
    }
    const int32_t half_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (half_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (half_exp <= 0) {
        return RoundSubnormalFp16(sign, mant, half_exp);
    }
    const uint32_t round_bias = 0x00000FFFu + ((mant >> 13) & 1u);
    const uint32_t rounded_mant = mant + round_bias;
    uint32_t out_exp = static_cast<uint32_t>(half_exp);
    uint32_t out_mant = rounded_mant >> 13;
    if (out_mant >= 0x0400u) {
        out_mant = 0u;
        ++out_exp;
        if (out_exp >= 31u) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (out_exp << 10) | (out_mant & 0x03FFu));
}

void OnDemandRope::ComputeRow(uint32_t pos, uint16_t* out_row) const noexcept
{
    const float pos_f32 = static_cast<float>(pos);
    for (uint32_t j = 0; j < kHalfRotaryDim; ++j) {
        const float angle = pos_f32 * inv_freq_[j];
        const uint16_t c16 = FloatToFp16Rne(static_cast<float>(std::cos(static_cast<double>(angle))));
        const uint16_t s16 = FloatToFp16Rne(static_cast<float>(std::sin(static_cast<double>(angle))));
        out_row[j] = c16;
        out_row[j + kHalfRotaryDim] = c16;
        out_row[j + kRotaryDim] = s16;
        out_row[j + kRotaryDim + kHalfRotaryDim] = s16;
    }
}

Mtp3Config Mtp3Speculator::ResolveConfig(const std::string& prefill_omc_path, const std::string& weight_path,
                                         bool required, const SpeculativeArtifact* spec_override)
{
    Mtp3Config cfg;
    const char* env_on = GetEnvWithFallback("CANN_LM_MTP3", "CANN_LLM_MTP3");
    if (prefill_omc_path.empty() || (!required && env_on != nullptr && std::strcmp(env_on, "0") == 0)) {
        return cfg;
    }

    const std::string dir = DirName(prefill_omc_path);
    const int req_steps = ParseClampedEnvInt("CANN_LM_MTP3_DRAFT_STEPS", "CANN_LLM_MTP3_DRAFT_STEPS", -1, 0, 3);
    auto [verify_omc, verify_rows] = ResolveVerifyArtifact(dir);
    std::string draft_omc = ResolveDefaultDraftArtifact(dir);
    std::string draft_prefill_omc = dir + "/draft_prefill.omc";
    const std::string rotary_bin = dir + "/rotary.bin";
    ApplySpecOverride(spec_override, verify_omc, verify_rows, draft_omc, draft_prefill_omc);
    const bool use_draft_s3 = draft_omc.size() >= 12u &&
                              draft_omc.compare(draft_omc.size() - 12u, 12u, "draft_s3.omc") == 0;

    if (!AllMtp3ArtifactsReadable(verify_omc, draft_omc, draft_prefill_omc, rotary_bin)) {
        if (required || (env_on != nullptr && std::strcmp(env_on, "1") == 0)) {
            CANN_LLM_LOGW("mtp3.resolve: missing artifacts in %s", dir.c_str());
        }
        return cfg;
    }

    const char* pld_env = GetEnvWithFallback("CANN_LM_MTP3_PLD", "CANN_LLM_MTP3_PLD");
    const char* stride = GetEnvWithFallback("CANN_LM_MTP3_STRIDE_DRAFT");
    cfg.enabled = true;
    cfg.enable_stride_draft = stride != nullptr && std::strcmp(stride, "1") == 0;
    cfg.enable_pld = !(pld_env != nullptr && std::strcmp(pld_env, "0") == 0);
    cfg.use_draft_s3 = use_draft_s3;
    cfg.verify_rows = ParseClampedEnvInt("CANN_LM_MTP3_VERIFY_ROWS", "CANN_LLM_MTP3_VERIFY_ROWS", verify_rows, 2, 8);
    cfg.draft_steps = (req_steps >= 0 && req_steps < cfg.verify_rows) ? req_steps : (cfg.verify_rows - 1);
    cfg.pld_min_gram = ParseClampedEnvInt("CANN_LM_MTP3_PLD_GRAM", "CANN_LLM_MTP3_PLD_GRAM", 5, 2, 6);
    cfg.logit_eps = ParsePositiveEnvFloat("CANN_LM_MTP3_LOGIT_EPS", "CANN_LLM_MTP3_LOGIT_EPS", 0.0f);
    cfg.verify_omc_path = verify_omc;
    cfg.mtp_draft_omc_path = draft_omc;
    cfg.draft_prefill_omc_path = draft_prefill_omc;
    cfg.rotary_bin_path = FileReadable(rotary_bin) ? rotary_bin : std::string{};
    cfg.shortlist_ids_path = ResolveShortlistPath(dir);
    cfg.weight_path = weight_path;
    return cfg;
}

bool Mtp3Speculator::TryEnableOnDemandRotary(const std::string& path, std::size_t row_bytes)
{
    if (!OnDemandRopeEnabled() || rotary_words_ != OnDemandRope::kRowWidth) {
        return false;
    }
    if (path.empty() || !FileReadable(path)) {
        use_on_demand_rope_ = true;
        rotary_context_ = std::max<std::size_t>(262144u,
                                                static_cast<std::size_t>(std::max(0, model_cfg_.kv_cache_max_len)));
        CANN_LLM_LOGI("mtp3.rotary: using on-demand FP16 RNE RoPE (context=%zu, 0 B host table RAM)", rotary_context_);
        return true;
    }
    std::size_t probed_rows = 0u;
    if (!ProbeRotaryBinMatchesOnDemand(path, on_demand_rope_, &probed_rows)) {
        return false;
    }
    use_on_demand_rope_ = true;
    rotary_context_ = probed_rows;
    CANN_LLM_LOGI("mtp3.rotary: verified %s matches on-demand FP16 RNE RoPE (context=%zu, saved %zu B RAM)",
                  path.c_str(), rotary_context_, probed_rows * row_bytes);
    return true;
}

Status Mtp3Speculator::LoadRotaryTable(const std::string& path)
{
    rotary_table_.clear();
    rotary_context_ = 0;
    use_on_demand_rope_ = false;
    const std::size_t row_bytes = rotary_words_ * sizeof(uint16_t);
    if (TryEnableOnDemandRotary(path, row_bytes)) {
        return Status::SUCCESS;
    }
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        CANN_LLM_LOGE("mtp3.rotary: failed to open %s", path.c_str());
        return Status::FAILURE;
    }
    const std::streamsize bytes = in.tellg();
    if (bytes <= 0 || row_bytes == 0 || static_cast<std::size_t>(bytes) % row_bytes != 0) {
        CANN_LLM_LOGE("mtp3.rotary: invalid file size %lld on %s", static_cast<long long>(bytes), path.c_str());
        return Status::INVALID_ARGUMENT;
    }
    in.seekg(0, std::ios::beg);
    rotary_table_.resize(static_cast<std::size_t>(bytes) / sizeof(uint16_t));
    // Binary read of packed FP16 rotary table directly into uint16_t backing store.
    if (!in.read(reinterpret_cast<char*>(rotary_table_.data()), bytes)) {
        CANN_LLM_LOGE("mtp3.rotary: short read on %s", path.c_str());
        rotary_table_.clear();
        return Status::FAILURE;
    }
    AdviseFileDontNeed(path);
    rotary_context_ = rotary_table_.size() / rotary_words_;
    CANN_LLM_LOGI("mtp3.rotary: loaded %zu positions (%lld bytes)", rotary_context_, static_cast<long long>(bytes));
    return Status::SUCCESS;
}

Status Mtp3Speculator::ReadShortlistFile(const std::string& path, int vocab_size, std::vector<TokenId>* out)
{
    if (out == nullptr) {
        return Status::INVALID_ARGUMENT;
    }
    out->clear();
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        CANN_LLM_LOGE("mtp3.shortlist: failed to open %s", path.c_str());
        return Status::FAILURE;
    }
    const std::streamsize bytes = in.tellg();
    if (bytes <= 0 || static_cast<std::size_t>(bytes) % sizeof(int32_t) != 0) {
        CANN_LLM_LOGE("mtp3.shortlist: invalid size %lld on %s", static_cast<long long>(bytes), path.c_str());
        return Status::INVALID_ARGUMENT;
    }
    const std::size_t count = static_cast<std::size_t>(bytes) / sizeof(int32_t);
    if (vocab_size > 0 && count >= static_cast<std::size_t>(vocab_size)) {
        CANN_LLM_LOGE("mtp3.shortlist: count %zu >= vocab_size %d on %s", count, vocab_size, path.c_str());
        return Status::INVALID_ARGUMENT;
    }
    in.seekg(0, std::ios::beg);
    std::vector<int32_t> raw(count);
    // Binary read of packed int32 shortlist token IDs directly into backing vector.
    if (!in.read(reinterpret_cast<char*>(raw.data()), bytes)) {
        CANN_LLM_LOGE("mtp3.shortlist: short read on %s", path.c_str());
        return Status::FAILURE;
    }
    const Status valid_st = ValidateShortlistTokens(raw, vocab_size, path);
    if (!valid_st.ok()) {
        return valid_st;
    }
    out->resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        (*out)[i] = static_cast<TokenId>(raw[i]);
    }
    return Status::SUCCESS;
}

Status Mtp3Speculator::LoadShortlistIds(const std::string& path)
{
    Status st = ReadShortlistFile(path, model_cfg_.vocab_size, &draft_shortlist_ids_);
    if (st.ok()) {
        CANN_LLM_LOGI("mtp3.shortlist: loaded %zu draft vocab IDs from %s", draft_shortlist_ids_.size(), path.c_str());
    }
    return st;
}

Status Mtp3Speculator::LoadShortlistForDesc(bool has_logits, const TensorDesc& desc)
{
    if (use_draft_s3_) {
        if (cfg_.shortlist_ids_path.empty()) {
            CANN_LLM_LOGE("mtp3.shortlist: draft_s3 requires mtp_shortlist_ids.bin");
            return Status::INVALID_ARGUMENT;
        }
        Status st = LoadShortlistIds(cfg_.shortlist_ids_path);
        if (st.ok() && draft_shortlist_ids_.empty()) {
            CANN_LLM_LOGE("mtp3.shortlist: empty shortlist for draft_s3");
            return Status::INVALID_ARGUMENT;
        }
        return st;
    }
    if (!has_logits) {
        return Status::SUCCESS;
    }
    if (desc.dataType == DataType::INT32) {
        if (cfg_.shortlist_ids_path.empty()) {
            return Status::SUCCESS;
        }
        return LoadShortlistIds(cfg_.shortlist_ids_path);
    }
    const std::size_t draft_vocab = !desc.dims.empty() ? static_cast<std::size_t>(desc.dims.back()) : 0;
    if (draft_vocab == 0 || draft_vocab >= static_cast<std::size_t>(model_cfg_.vocab_size)) {
        return Status::SUCCESS;
    }
    Status st = LoadShortlistIds(cfg_.shortlist_ids_path);
    if (st.ok() && draft_shortlist_ids_.size() != draft_vocab) {
        CANN_LLM_LOGE("mtp3.shortlist: size %zu != draft_vocab %zu", draft_shortlist_ids_.size(), draft_vocab);
        draft_shortlist_ids_.clear();
        return Status::INVALID_ARGUMENT;
    }
    return st;
}

Status Mtp3Speculator::LoadShortlistIfNeeded()
{
    const auto d_logits = draft_exec_.Logits();
    return LoadShortlistForDesc(d_logits != nullptr, d_logits ? d_logits->GetTensorDesc() : TensorDesc{});
}

Status Mtp3Speculator::BindDraftExecBanks()
{
    std::vector<std::pair<const char*, std::shared_ptr<ITensorBuffer>>> inputs = {
        {"draft_key", draft_key_buf_},     {"draft_value", draft_value_buf_}, {"draft_scale", draft_scale_buf_},
        {"draft_index", draft_index_buf_}, {"draft_tail", draft_tail_buf_},
    };
    for (const auto& pr : inputs) {
        Status st = draft_exec_.BindInputBuffer(pr.first, pr.second);
        if (!st.ok()) {
            return st;
        }
        st = draft_prefill_exec_.BindInputBuffer(pr.first, pr.second);
        if (!st.ok()) {
            return st;
        }
    }

    std::vector<std::shared_ptr<ITensorBuffer>> outputs = {
        draft_key_buf_, draft_value_buf_, draft_scale_buf_, draft_index_buf_, draft_tail_buf_,
    };
    Status st = BindMatchingDraftOutputs(draft_exec_, outputs, use_draft_s3_ ? 3u : 2u, "draft_exec");
    if (!st.ok()) {
        return st;
    }
    return BindMatchingDraftOutputs(draft_prefill_exec_, outputs, 0, "draft_prefill_exec");
}

Status Mtp3Speculator::BindSharedDraftBanks()
{
    const bool is_mega = verify_exec_.IsMegakernelVerify();
    const ModelExecutor& bank_owner = is_mega ? draft_exec_ : verify_exec_;
    draft_key_buf_ = FindInputByName(bank_owner, "draft_key");
    draft_value_buf_ = FindInputByName(bank_owner, "draft_value");
    draft_scale_buf_ = FindInputByName(bank_owner, "draft_scale");
    draft_index_buf_ = FindInputByName(bank_owner, "draft_index");
    draft_tail_buf_ = FindInputByName(bank_owner, "draft_tail");
    if (!draft_key_buf_ || !draft_value_buf_ || !draft_scale_buf_ || !draft_index_buf_ || !draft_tail_buf_) {
        CANN_LLM_LOGE("mtp3.bind: missing draft_* input slots on %s", is_mega ? "draft_s3.omc" : "verify_s4.omc");
        return Status::INVALID_ARGUMENT;
    }
    if (is_mega) {
        CANN_LLM_LOGI("mtp3.bind: megakernel verify mode — sharing draft_* banks between draft_exec and "
                      "draft_prefill_exec");
        return BindDraftExecBanks();
    }

    std::vector<std::shared_ptr<ITensorBuffer>> v_banks = {
        draft_key_buf_,
        draft_value_buf_,
        draft_scale_buf_,
        draft_index_buf_,
    };
    const std::size_t v_out = verify_exec_.OutputTensorCount();
    const std::size_t expected_tail_offset = v_banks.size() + 1;
    bool mirrored_v_banks = (v_out >= expected_tail_offset + 2);
    if (mirrored_v_banks) {
        const auto& outs = verify_exec_.OutputTensors();
        for (std::size_t i = 0; i < v_banks.size(); ++i) {
            const auto& od = outs[v_out - expected_tail_offset + i]->GetTensorDesc();
            const auto& bd = v_banks[i]->GetTensorDesc();
            if (od.dims != bd.dims || od.dataType != bd.dataType) {
                mirrored_v_banks = false;
                break;
            }
        }
    }
    if (mirrored_v_banks) {
        for (std::size_t i = 0; i < v_banks.size(); ++i) {
            Status st = verify_exec_.BindOutputBuffer(v_out - expected_tail_offset + i, v_banks[i]);
            if (!st.ok()) {
                return st;
            }
        }
    } else if (v_out >= 2) {
        CANN_LLM_LOGI("mtp3.bind: verify_exec uses in-place bank I/O (outputs=%zu)", v_out);
    } else {
        CANN_LLM_LOGE("mtp3.bind: unexpected verify_exec output count=%zu", v_out);
        return Status::INVALID_ARGUMENT;
    }
    return BindDraftExecBanks();
}

namespace {

std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>> CollectSharedDraftInputs(const ModelExecutor& verify)
{
    std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>> shared;
    for (const char* name : {"draft_key", "draft_value", "draft_scale", "draft_index", "draft_tail"}) {
        if (auto buf = FindInputByName(verify, name); buf != nullptr) {
            shared[name] = std::move(buf);
        }
    }
    return shared;
}

std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>> BuildDraftPrefillExternalInputs(
    const std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>>& shared_draft,
    ModelExecutor* zero_copy_prefill_exec)
{
    std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>> ext = shared_draft;
    if (zero_copy_prefill_exec == nullptr) {
        return ext;
    }
    if (auto th = zero_copy_prefill_exec->TargetHidden(); th != nullptr) {
        ext["target_residual"] = std::move(th);
    }
    const auto& zc_idx = zero_copy_prefill_exec->InputNameIndex();
    const auto emb_it = FindEmbedSlot(zc_idx);
    if (emb_it != zc_idx.end() && emb_it->second < zero_copy_prefill_exec->InputTensors().size() &&
        zero_copy_prefill_exec->InputTensors()[emb_it->second] != nullptr) {
        ext["next_embedding"] = zero_copy_prefill_exec->InputTensors()[emb_it->second];
    }
    return ext;
}

} // namespace

Status Mtp3Speculator::LoadMtp3Graphs(uint32_t share_id, ModelExecutor* zero_copy_prefill_exec)
{
    ModelExecutor::LoadOptions verify_opts{static_cast<int>(verify_rows_), share_id, true, true, true};
    verify_opts.alias_external_outputs = true;
    Status st = verify_exec_.Load(ArtifactSource{cfg_.verify_omc_path, {}}, cfg_.weight_path, model_cfg_, verify_opts);
    if (!st.ok()) {
        return st;
    }
    const bool is_mega = verify_exec_.IsMegakernelVerify();
    const auto shared_draft = is_mega ? std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>>{} :
                                        CollectSharedDraftInputs(verify_exec_);
    ModelExecutor::LoadOptions draft_opts{0, share_id, true, false, true};
    draft_opts.external_inputs = shared_draft.empty() ? nullptr : &shared_draft;
    draft_opts.alias_external_outputs = true;
    st = draft_exec_.Load(ArtifactSource{cfg_.mtp_draft_omc_path, {}}, cfg_.weight_path, model_cfg_, draft_opts);
    if (!st.ok()) {
        return st;
    }
    const auto draft_shared = is_mega ? CollectSharedDraftInputs(draft_exec_) : shared_draft;
    const auto draft_prefill_ext = BuildDraftPrefillExternalInputs(draft_shared, zero_copy_prefill_exec);
    ModelExecutor::LoadOptions draft_prefill_opts{0, share_id, true, false, false};
    draft_prefill_opts.external_inputs = &draft_prefill_ext;
    draft_prefill_opts.alias_external_outputs = true;
    return draft_prefill_exec_.Load(ArtifactSource{cfg_.draft_prefill_omc_path, {}}, cfg_.weight_path, model_cfg_,
                                    draft_prefill_opts);
}

void Mtp3Speculator::InferDraftDimensions()
{
    const auto res_in = FindInputByName(draft_prefill_exec_, "target_residual");
    const auto emb_in = FindInputByName(draft_prefill_exec_, "next_embedding");
    const auto rope_in = FindInputByName(draft_prefill_exec_, "draft_rope");
    const std::size_t inferred_res = LastNonUnitDim(res_in) > 0 ? LastNonUnitDim(res_in) :
                                                                  LastNonUnitDim(verify_exec_.TargetHidden());
    const std::size_t default_hidden = model_cfg_.hidden_size > 0 ? static_cast<std::size_t>(model_cfg_.hidden_size) :
                                                                    0u;
    residual_width_ = inferred_res > 0 ? inferred_res : (default_hidden > 0 ? default_hidden : DEFAULT_RESIDUAL_WIDTH);
    const std::size_t inferred_emb = LastNonUnitDim(emb_in);
    hidden_width_ = inferred_emb > 0 ? inferred_emb : (default_hidden > 0 ? default_hidden : DEFAULT_HIDDEN_WIDTH);
    const std::size_t inferred_rot = LastNonUnitDim(rope_in);
    rotary_words_ = inferred_rot > 0 ? inferred_rot : DEFAULT_ROTARY_WORDS;
    const std::size_t row_res_bytes = residual_width_ * sizeof(uint16_t);
    const std::size_t row_rope_bytes = rotary_words_ * sizeof(uint16_t);
    if (draft_prefill_exec_.SeqLen() > 0) {
        draft_prefill_rows_ = static_cast<std::size_t>(draft_prefill_exec_.SeqLen());
    } else if (rope_in != nullptr && row_rope_bytes > 0u && rope_in->GetSize() >= row_rope_bytes) {
        draft_prefill_rows_ = rope_in->GetSize() / row_rope_bytes;
    } else if (res_in != nullptr && row_res_bytes > 0u && res_in->GetSize() >= row_res_bytes) {
        draft_prefill_rows_ = res_in->GetSize() / row_res_bytes;
    } else {
        draft_prefill_rows_ = DEFAULT_PREFILL_ROWS;
    }
}

Status Mtp3Speculator::LoadRotaryBanksAndShortlist()
{
    InferDraftDimensions();
    const auto d_logits = draft_exec_.Logits();
    const bool has_logits = (d_logits != nullptr);
    const TensorDesc logits_desc = has_logits ? d_logits->GetTensorDesc() : TensorDesc{};
    auto rotary_fut = std::async(std::launch::async, [this]() { return LoadRotaryTable(cfg_.rotary_bin_path); });
    auto shortlist_fut = std::async(std::launch::async, [this, has_logits, logits_desc]() {
        return LoadShortlistForDesc(has_logits, logits_desc);
    });
    struct JoinGuard {
        std::future<Status>& f1;
        std::future<Status>& f2;
        ~JoinGuard()
        {
            if (f1.valid()) {
                static_cast<void>(f1.get());
            }
            if (f2.valid()) {
                static_cast<void>(f2.get());
            }
        }
    } guard{rotary_fut, shortlist_fut};
    const Status bank_st = BindSharedDraftBanks();
    const Status rot_st = rotary_fut.get();
    const Status sl_st = shortlist_fut.get();
    return !rot_st.ok() ? rot_st : (!bank_st.ok() ? bank_st : sl_st);
}

void Mtp3Speculator::SetupVerifyStatePool()
{
    const std::size_t pool_slots = DetectStatePoolSlotCount(state_pool_);
    if (state_pool_ != nullptr && pool_slots > 0u && verify_rows_ > pool_slots) {
        verify_state_pool_ = std::make_shared<LinearStatePool>(model_cfg_.layer_types);
        verify_state_pool_->ShareQsaAndPleFrom(*state_pool_);
    } else {
        verify_state_pool_ = state_pool_;
    }
    static_cast<void>(verify_exec_.AttachStatePool(verify_state_pool_));
}

Status Mtp3Speculator::ConstructGraphs(const Mtp3ConstructArgs& args)
{
    Unload();
    if (!args.cfg.enabled) {
        return Status::INVALID_ARGUMENT;
    }
    cfg_ = args.cfg;
    use_draft_s3_ = args.cfg.use_draft_s3;
    model_cfg_ = args.model_cfg;
    kv_pool_ = args.kv_pool;
    assembler_ = args.assembler;
    state_pool_ = args.state_pool;

    for (ModelExecutor* ex : {&verify_exec_, &draft_exec_, &draft_prefill_exec_}) {
        static_cast<void>(ex->AttachPool(kv_pool_));
        static_cast<void>(ex->AttachAssembler(assembler_));
    }
    verify_rows_ = static_cast<std::size_t>(std::max(2, std::min(static_cast<int>(MAX_VERIFY_ROWS), cfg_.verify_rows)));
    SetupVerifyStatePool();
    Status st = LoadMtp3Graphs(args.share_weights_model_id, args.zero_copy_prefill_exec);
    if (st.ok()) {
        st = LoadRotaryBanksAndShortlist();
    }
    if (!st.ok()) {
        Unload();
        return st;
    }
    DetectZeroCopyDraftPrefill(args.zero_copy_prefill_exec);
    saved_draft_tail_.resize(draft_tail_buf_->GetSize(), 0);
    prev_target_residual_.resize(residual_width_ * sizeof(uint16_t), 0);
    loaded_ = true;
    CacheHotTensorSlots();
    Reset();
    return Status::SUCCESS;
}

void Mtp3Speculator::DetachDraftPrefillSharedSlot(const char* slot_name, const std::shared_ptr<ITensorBuffer>& other)
{
    const auto cur = FindInputByName(draft_prefill_exec_, slot_name);
    if (cur == nullptr || other == nullptr || !hiai::TensorsShareBacking(cur, other)) {
        return;
    }
    std::shared_ptr<ITensorBuffer> fresh;
    const Status st = TensorManager::Instance().CreateTensor(cur->GetTensorDesc(),
                                                             static_cast<int>(draft_prefill_exec_.ModelId()), &fresh);
    if (st.ok() && fresh != nullptr) {
        static_cast<void>(draft_prefill_exec_.BindInputBuffer(slot_name, fresh));
    }
}

void Mtp3Speculator::DetectZeroCopyDraftPrefill(ModelExecutor* zero_copy_prefill_exec)
{
    draft_last_residual_out_.reset();
    has_npu_shift_ = false;
    const bool has_shift_inputs = FindInputByName(draft_prefill_exec_, "previous_target_residual") != nullptr &&
                                  FindInputByName(draft_prefill_exec_, "draft_shift_mode") != nullptr &&
                                  FindInputByName(draft_prefill_exec_, "draft_last_target_row") != nullptr;
    const std::size_t row_res_bytes = residual_width_ * sizeof(uint16_t);
    if (has_shift_inputs && row_res_bytes > 0u) {
        for (const auto& out_t : draft_prefill_exec_.OutputTensors()) {
            if (out_t != nullptr && out_t->GetTensorDesc().dataType == DataType::FLOAT16 &&
                out_t->GetSize() == row_res_bytes) {
                draft_last_residual_out_ = out_t;
                break;
            }
        }
        has_npu_shift_ = (draft_last_residual_out_ != nullptr);
    }
    if (has_npu_shift_) {
        CANN_LLM_LOGI("mtp3.load: draft_prefill supports NPU-side zero-copy shift (rows=%zu)", draft_prefill_rows_);
        return;
    }
    if (zero_copy_prefill_exec == nullptr) {
        return;
    }
    DetachDraftPrefillSharedSlot("target_residual", zero_copy_prefill_exec->TargetHidden());
    const auto& zc_idx = zero_copy_prefill_exec->InputNameIndex();
    const auto emb_it = FindEmbedSlot(zc_idx);
    if (emb_it != zc_idx.end() && emb_it->second < zero_copy_prefill_exec->InputTensors().size()) {
        DetachDraftPrefillSharedSlot("next_embedding", zero_copy_prefill_exec->InputTensors()[emb_it->second]);
    }
}

void Mtp3Speculator::ClearHotTensorSlots() noexcept
{
    d_res_in_.reset();
    d_emb_in_.reset();
    d_rope_in_.reset();
    d_grope_in_.reset();
    d_extent_in_.reset();
    for (std::size_t i = 0; i < 3; ++i) {
        d_s3_rope_in_[i].reset();
        d_s3_grope_in_[i].reset();
        d_s3_extent_in_[i].reset();
    }
    d_s3_ids_out_.reset();
    d_s3_embs_out_.reset();
    d_s3_tail_out_.reset();
    v_ple_in_.reset();
    v_emb_in_.reset();
    v_prev_res_in_.reset();
    v_rope_in_.reset();
    v_grope_in_.reset();
    v_target_rope_in_.reset();
    v_target_grope_in_.reset();
    v_extent_in_.reset();
    v_committed_slot_in_.reset();
    v_pos_in_.reset();
    v_kv_pos_in_.reset();
    v_output_pos_in_.reset();
    v_draft_tail_ckpt_out_.reset();
    v_pos_rows_ = 0;
    v_fast_assemble_ok_ = false;
    v_grope_rows_ = 1;
    v_target_grope_rows_ = 1;
    v_emb_graph_rows_ = 0;
    verify_ckpt_dst_zeroed_ = false;
    draft_tail_nop_ = false;
    draft_res_out_nop_ = false;
}

void Mtp3Speculator::CacheS3HotTensorSlots()
{
    static constexpr const char* ROPE_NAMES[3] = {"draft_rope_0", "draft_rope_1", "draft_rope_2"};
    static constexpr const char* GROPE_NAMES[3] = {"draft_group_rope_0", "draft_group_rope_1", "draft_group_rope_2"};
    static constexpr const char* EXTENT_NAMES[3] = {"draft_extent_0", "draft_extent_1", "draft_extent_2"};
    for (std::size_t k = 0; k < 3; ++k) {
        d_s3_rope_in_[k] = FindInputByName(draft_exec_, ROPE_NAMES[k]);
        d_s3_grope_in_[k] = FindInputByName(draft_exec_, GROPE_NAMES[k]);
        d_s3_extent_in_[k] = FindInputByName(draft_exec_, EXTENT_NAMES[k]);
        for (const auto& t : {d_s3_rope_in_[k], d_s3_grope_in_[k], d_s3_extent_in_[k]}) {
            if (t) {
                t->SetCacheStatus(0u);
            }
        }
    }
    const auto& d_outs = draft_exec_.OutputTensors();
    if (d_outs.size() >= 4) {
        d_s3_ids_out_ = d_outs[0];
        d_s3_embs_out_ = d_outs[1];
        if (d_outs[2]) {
            d_outs[2]->SetCacheStatus(4u);
        }
        d_s3_tail_out_ = d_outs[3];
        if (d_s3_tail_out_ && draft_tail_buf_ && d_s3_tail_out_.get() != draft_tail_buf_.get()) {
            d_s3_tail_out_->SetCacheStatus(4u);
        }
    }
}

void Mtp3Speculator::CacheVerifyPositionSlots()
{
    v_pos_in_ = FindInputByName(verify_exec_, "position_ids");
    v_kv_pos_in_ = FindInputByName(verify_exec_, "new_kv_cache_pos");
    v_output_pos_in_ = FindInputByName(verify_exec_, "output_pos");
    const bool has_pos_i32 = v_pos_in_ && v_pos_in_->GetTensorDesc().dataType == DataType::INT32;
    const bool has_kv_pos_i32 = v_kv_pos_in_ && v_kv_pos_in_->GetTensorDesc().dataType == DataType::INT32;
    if (has_pos_i32) {
        v_pos_rows_ = v_pos_in_->GetSize() / sizeof(int32_t);
    } else if (has_kv_pos_i32) {
        v_pos_rows_ = v_kv_pos_in_->GetSize() / sizeof(int32_t);
    } else {
        v_pos_rows_ = 0u;
    }
    const std::size_t expected_bytes = v_pos_rows_ * sizeof(int32_t);
    const bool pos_ok = IsOptionalInt32BufferOfSize(v_pos_in_, expected_bytes);
    const bool kv_pos_ok = IsOptionalInt32BufferOfSize(v_kv_pos_in_, expected_bytes);
    const bool out_pos_ok = !v_output_pos_in_ || (v_output_pos_in_->GetTensorDesc().dataType == DataType::INT32 &&
                                                  v_output_pos_in_->GetSize() >= sizeof(int32_t));
    v_fast_assemble_ok_ = !HasVerifyMaskOrSlidingInput(verify_exec_.InputNameIndex()) &&
                          (v_pos_in_ != nullptr || v_kv_pos_in_ != nullptr) && v_pos_rows_ > 0u && pos_ok &&
                          kv_pos_ok && out_pos_ok;
}

void Mtp3Speculator::CacheVerifyDraftTailCkptSlot()
{
    v_draft_tail_ckpt_out_.reset();
    if (!draft_tail_buf_ || verify_exec_.OutputTensorCount() == 0u) {
        return;
    }
    const auto& outs = verify_exec_.OutputTensors();
    const auto& target_tails = verify_exec_.VerifyQsaTailOutputs();
    const DataType tail_dt = draft_tail_buf_->GetTensorDesc().dataType;
    const std::size_t bytes = draft_tail_buf_->GetSize();
    const auto tail_sq = SqueezeNonUnitDims(draft_tail_buf_->GetTensorDesc().dims);
    for (std::size_t back = 1; back <= 2 && back <= outs.size(); ++back) {
        const auto& cand = outs[outs.size() - back];
        if (!cand || cand->GetTensorDesc().dataType != tail_dt || bytes == 0u || cand->GetSize() < bytes) {
            continue;
        }
        const auto cand_sq = SqueezeNonUnitDims(cand->GetTensorDesc().dims);
        const bool shape_ok = tail_sq.size() == 2 && cand_sq.size() == 3 && cand_sq[0] > 0 &&
                              cand_sq[1] == tail_sq[0] && cand_sq[2] == tail_sq[1];
        const bool is_target = std::find(target_tails.begin(), target_tails.end(), cand) != target_tails.end();
        if (shape_ok && !is_target) {
            v_draft_tail_ckpt_out_ = cand;
            break;
        }
    }
}

void Mtp3Speculator::ResetHotTensorCacheStatus()
{
    for (const auto& t :
         {d_res_in_, d_emb_in_, d_rope_in_, d_grope_in_, d_extent_in_, d_s3_ids_out_, d_s3_embs_out_, v_ple_in_,
          v_emb_in_, v_prev_res_in_, v_rope_in_, v_grope_in_, v_target_rope_in_, v_target_grope_in_, v_extent_in_,
          v_committed_slot_in_, v_pos_in_, v_kv_pos_in_, v_output_pos_in_}) {
        if (t) {
            t->SetCacheStatus(0u);
        }
    }
    if (d_s3_tail_out_ && d_s3_tail_out_.get() == draft_tail_buf_.get()) {
        d_s3_tail_out_->SetCacheStatus(0u);
    }
}

void Mtp3Speculator::CacheHotTensorSlots()
{
    ClearHotTensorSlots();
    d_res_in_ = FindInputByName(draft_exec_, "target_residual");
    d_emb_in_ = FindInputByName(draft_exec_, "next_embedding");
    if (use_draft_s3_) {
        CacheS3HotTensorSlots();
    } else {
        d_rope_in_ = FindInputByName(draft_exec_, "draft_rope");
        d_grope_in_ = FindInputByName(draft_exec_, "draft_group_rope");
        d_extent_in_ = FindInputByName(draft_exec_, "draft_extent");
    }
    v_ple_in_ = FindInputByName(verify_exec_, "ple_embedding");
    const auto& v_idx = verify_exec_.InputNameIndex();
    const auto it = FindEmbedSlot(v_idx);
    if (it != v_idx.end() && FindEmbedScaleSlot(v_idx) == v_idx.end() &&
        it->second < verify_exec_.InputTensors().size()) {
        v_emb_in_ = verify_exec_.InputTensors()[it->second];
    }
    if (!v_emb_in_ && verify_exec_.IsMegakernelVerify()) {
        v_emb_in_ = FindInputByName(verify_exec_, "x_in");
        if (!v_emb_in_) {
            v_emb_in_ = FindInputByName(verify_exec_, "Qwen4MegaVerifyS4LocalLM_in_16");
        }
    }
    v_prev_res_in_ = FindInputByName(verify_exec_, "previous_target_residual");
    v_rope_in_ = FindInputByName(verify_exec_, "draft_rope");
    v_grope_in_ = FindInputByName(verify_exec_, "draft_group_rope");
    v_grope_rows_ = v_grope_in_ ? std::max<std::size_t>(1u, v_grope_in_->GetSize() / (rotary_words_ * 2u)) : 1u;
    v_target_rope_in_ = FindInputByName(verify_exec_, "rotary_cos_sin");
    v_target_grope_in_ = FindInputByName(verify_exec_, "group_rotary_cos_sin");
    v_target_grope_rows_ = v_target_grope_in_ ?
                               std::max<std::size_t>(1u, v_target_grope_in_->GetSize() / (rotary_words_ * 2u)) :
                               1u;
    v_extent_in_ = FindInputByName(verify_exec_, "draft_extent");
    v_committed_slot_in_ = FindInputByName(verify_exec_, "committed_slot");
    v_emb_graph_rows_ = (v_emb_in_ && d_emb_in_ && d_emb_in_->GetSize() > 0 &&
                         v_emb_in_->GetTensorDesc().dataType == d_emb_in_->GetTensorDesc().dataType) ?
                            (v_emb_in_->GetSize() / d_emb_in_->GetSize()) :
                            0u;
    CacheVerifyPositionSlots();
    CacheVerifyDraftTailCkptSlot();
    ResetHotTensorCacheStatus();
}

Status Mtp3Speculator::InitWeights()
{
    if (!loaded_) {
        return Status::INVALID_STATE;
    }
    Status st = verify_exec_.InitWeights(cfg_.weight_path, static_cast<int>(verify_rows_));
    if (!st.ok()) {
        return st;
    }
    st = draft_exec_.InitWeights(cfg_.weight_path, 1);
    if (!st.ok()) {
        return st;
    }
    return draft_prefill_exec_.InitWeights(cfg_.weight_path, static_cast<int>(draft_prefill_rows_));
}

void Mtp3Speculator::Unload()
{
    loaded_ = false;
    use_draft_s3_ = false;
    draft_banks_nop_ = false;
    ClearHotTensorSlots();
    static_cast<void>(verify_exec_.Unload());
    static_cast<void>(draft_exec_.Unload());
    static_cast<void>(draft_prefill_exec_.Unload());
    draft_key_buf_.reset();
    draft_value_buf_.reset();
    draft_scale_buf_.reset();
    draft_index_buf_.reset();
    draft_tail_buf_.reset();
    draft_last_residual_out_.reset();
    shared_target_residual_buf_.reset();
    shared_next_embed_buf_.reset();
    has_npu_shift_ = false;
    verify_state_pool_.reset();
    need_state_bridge_ = false;
    saved_draft_tail_.clear();
    prev_target_residual_.clear();
    draft_tokens_.clear();
    rotary_table_.clear();
    use_on_demand_rope_ = false;
    rotary_context_ = 0;
    draft_shortlist_ids_.clear();
    ClearPldPromptIndex();
    committed_slot_ = 0;
    verify_exec_.InvalidateCacheStatusTracking();
    draft_exec_.InvalidateCacheStatusTracking();
}

Status Mtp3Speculator::RebindKvPool(std::shared_ptr<KvCachePool> new_pool)
{
    kv_pool_ = new_pool;
    if (!loaded_) {
        return Status::SUCCESS;
    }
    Status st = verify_exec_.RebindKvPool(new_pool);
    if (st.ok()) {
        st = draft_exec_.RebindKvPool(new_pool);
    }
    if (st.ok()) {
        st = draft_prefill_exec_.RebindKvPool(new_pool);
    }
    if (st.ok()) {
        CacheHotTensorSlots();
    }
    Reset();
    return st;
}

Status Mtp3Speculator::DetachKvPool()
{
    ClearHotTensorSlots();
    if (!loaded_) {
        return Status::SUCCESS;
    }
    static_cast<void>(verify_exec_.DetachKvPool());
    static_cast<void>(draft_exec_.DetachKvPool());
    static_cast<void>(draft_prefill_exec_.DetachKvPool());
    return Status::SUCCESS;
}

void Mtp3Speculator::ResetDraftBanksCacheStatus()
{
    for (auto* b : {&draft_key_buf_, &draft_value_buf_, &draft_scale_buf_, &draft_index_buf_, &draft_tail_buf_}) {
        if (*b && (*b)->GetData() && (*b)->GetSize() > 0) {
            static_cast<void>(ZeroBytes((*b)->GetData(), (*b)->GetSize(), (*b)->GetSize()));
            (*b)->SetCacheStatus(0u);
        }
    }
    draft_banks_nop_ = false;
    draft_tail_nop_ = false;
    draft_res_out_nop_ = false;
}

void Mtp3Speculator::MarkDraftBanksNopIfNeeded()
{
    if (draft_banks_nop_) {
        return;
    }
    for (auto* b : {&draft_key_buf_, &draft_value_buf_, &draft_scale_buf_, &draft_index_buf_}) {
        if (*b && (*b)->GetCacheStatus() != 4u) {
            (*b)->SetCacheStatus(4u);
        }
    }
    draft_banks_nop_ = true;
}

void Mtp3Speculator::ResetStats() noexcept
{
    total_drafted_ = 0;
    total_accepted_ = 0;
    total_steps_ = 0;
    last_logged_steps_ = 0;
    total_pld_hits_ = 0;
    total_draft_ms_ = 0.0;
    total_verify_ms_ = 0.0;
    total_prep_ms_ = 0.0;
    total_eval_ms_ = 0.0;
    total_commit_ms_ = 0.0;
    hp_.Reset();
}

void Mtp3Speculator::Reset()
{
    committed_slot_ = 0;
    need_state_bridge_ = (verify_state_pool_ && state_pool_ && verify_state_pool_ != state_pool_);
    if (!saved_draft_tail_.empty()) {
        std::fill(saved_draft_tail_.begin(), saved_draft_tail_.end(), 0);
    }
    if (!prev_target_residual_.empty()) {
        std::fill(prev_target_residual_.begin(), prev_target_residual_.end(), 0);
    }
    draft_tokens_.clear();
    ResetDraftBanksCacheStatus();
    verify_ckpt_dst_zeroed_ = false;
    draft_res_out_nop_ = false;
    verify_exec_.InvalidateCacheStatusTracking();
    draft_exec_.InvalidateCacheStatusTracking();
    ClearPldPromptIndex();
    ResetStats();
}

bool Mtp3Speculator::CaptureCheckpointMetadata(std::size_t token_pos, Mtp3CheckpointMetadata* out) const
{
    if (!loaded_ || !out || token_pos == 0 || prev_target_residual_.empty()) {
        return false;
    }
    out->token_pos = token_pos;
    out->prev_target_residual = prev_target_residual_;
    out->draft_tail.clear();
    if (draft_tail_buf_ && draft_tail_buf_->GetData() && draft_tail_buf_->GetSize() > 0) {
        InvalidateTensorBeforeCpuRead(draft_tail_buf_);
        out->draft_tail.resize(draft_tail_buf_->GetSize());
        if (!CopyBytes(out->draft_tail.data(), out->draft_tail.size(), draft_tail_buf_->GetData(),
                       draft_tail_buf_->GetSize())) {
            out->draft_tail.clear();
            return false;
        }
    }
    return true;
}

bool Mtp3Speculator::RestorePrefixFromCheckpoint(const Mtp3CheckpointMetadata& meta,
                                                 const std::vector<TokenId>& restored_tokens)
{
    if (!loaded_ || meta.token_pos == 0 || meta.token_pos != restored_tokens.size() ||
        meta.prev_target_residual.size() != prev_target_residual_.size()) {
        return false;
    }
    // Preserve draft KV [0..ckpt_pos) ONLY when restored_tokens is an exact prefix of the live draft KV (ENG-20).
    if (restored_tokens.size() > draft_tokens_.size() ||
        !std::equal(restored_tokens.begin(), restored_tokens.end(), draft_tokens_.begin())) {
        return false;
    }
    if (draft_tail_buf_ && draft_tail_buf_->GetData() && draft_tail_buf_->GetSize() > 0) {
        if (meta.draft_tail.size() != draft_tail_buf_->GetSize()) {
            return false;
        }
        if (!CopyBytes(draft_tail_buf_->GetData(), draft_tail_buf_->GetSize(), meta.draft_tail.data(),
                       meta.draft_tail.size())) {
            return false;
        }
        draft_tail_buf_->SetCacheStatus(0u);
        draft_tail_nop_ = false;
    }
    prev_target_residual_ = meta.prev_target_residual;
    draft_tokens_.resize(restored_tokens.size());
    committed_slot_ = 0;
    need_state_bridge_ = (verify_state_pool_ && state_pool_ && verify_state_pool_ != state_pool_);
    verify_ckpt_dst_zeroed_ = false;
    draft_res_out_nop_ = false;
    verify_exec_.InvalidateCacheStatusTracking();
    draft_exec_.InvalidateCacheStatusTracking();
    ClearPldPromptIndex();
    return true;
}

bool Mtp3Speculator::CanSpeculate(std::size_t current_pos, std::size_t max_pos) const noexcept
{
    if (!loaded_ || cfg_.draft_steps <= 0 || current_pos == 0) {
        return false;
    }
    return current_pos + verify_rows_ <= max_pos;
}

namespace {

std::size_t ClampRotaryIndex(int64_t raw, std::size_t ctx) noexcept
{
    if (ctx == 0 || raw <= 0) {
        return 0u;
    }
    const auto u = static_cast<std::size_t>(raw);
    return (u < ctx) ? u : (ctx - 1u);
}

void CopyLargeBytes(uint8_t* dst, std::size_t dst_cap, const uint8_t* src, std::size_t nbytes)
{
    constexpr std::size_t kParallelThreshold = static_cast<std::size_t>(4u) * 1024u * 1024u;
    constexpr std::size_t kWorkers = 4u;
    if (nbytes < kParallelThreshold || nbytes > dst_cap) {
        static_cast<void>(CopyBytes(dst, dst_cap, src, nbytes));
        return;
    }
    std::array<std::thread, kWorkers - 1u> workers;
    for (std::size_t w = 1; w < kWorkers; ++w) {
        const std::size_t b = (nbytes * w) / kWorkers;
        const std::size_t e = (nbytes * (w + 1u)) / kWorkers;
        workers[w - 1u] = std::thread([dst, src, b, e]() {
            if (e > b) {
                static_cast<void>(CopyBytes(dst + b, e - b, src + b, e - b));
            }
        });
    }
    const std::size_t e0 = nbytes / kWorkers;
    if (e0 > 0) {
        static_cast<void>(CopyBytes(dst, e0, src, e0));
    }
    for (auto& th : workers) {
        if (th.joinable()) {
            th.join();
        }
    }
}

void ZeroTailRows(uint8_t* base, std::size_t cap, std::size_t used_rows, std::size_t total_rows, std::size_t row_bytes)
{
    if (used_rows >= total_rows) {
        return;
    }
    const std::size_t offset = used_rows * row_bytes;
    const std::size_t pad = (total_rows - used_rows) * row_bytes;
    if (offset <= cap) {
        static_cast<void>(ZeroBytes(base + offset, cap - offset, pad));
    }
}

struct PrefillExecLayout {
    std::shared_ptr<ITensorBuffer> embed_buf;
    bool trailing_tokens = false;
    int graph_rows = 0;
};

PrefillExecLayout ResolvePrefillExecLayout(const ModelExecutor& exec)
{
    PrefillExecLayout out;
    const auto& inputs = exec.InputTensors();
    const auto& index = exec.InputNameIndex();
    const auto emb_it = FindEmbedSlot(index);
    if (emb_it != index.end() && emb_it->second < inputs.size()) {
        out.embed_buf = inputs[emb_it->second];
    }
    out.graph_rows = exec.SeqLen();
    const ModelConfig* mc = exec.Config();
    if (mc != nullptr) {
        auto prof = mc->graph_execution.profiles.find(mc->graph_role);
        if (prof == mc->graph_execution.profiles.end()) {
            prof = mc->graph_execution.profiles.find("prefill");
        }
        out.trailing_tokens = (prof != mc->graph_execution.profiles.end()) && prof->second.trailing_tokens;
        if (out.graph_rows <= 0 && !mc->prefill_len.empty() && mc->prefill_len[0] > 0) {
            out.graph_rows = mc->prefill_len[0];
        }
    }
    return out;
}

} // namespace

void Mtp3Speculator::FillRotaryRows(const std::shared_ptr<ITensorBuffer>& dst, std::size_t dst_rows,
                                    std::size_t start_pos, std::size_t count, bool skip_tail_zero) const
{
    FillShiftedRotaryRows(dst, {dst_rows, start_pos, count, skip_tail_zero, 0});
}

void Mtp3Speculator::FillShiftedRotaryRows(const std::shared_ptr<ITensorBuffer>& dst, const RotaryFillArgs& args) const
{
    if (!dst || !dst->GetData() || (!use_on_demand_rope_ && rotary_table_.empty()) || rotary_context_ == 0) {
        return;
    }
    auto* out = static_cast<uint16_t*>(dst->GetData());
    const std::size_t row_bytes = rotary_words_ * sizeof(uint16_t);
    const std::size_t safe_count = std::min(args.count, args.dst_rows);
    const int64_t shifted_start = static_cast<int64_t>(args.start_pos) + static_cast<int64_t>(args.mrope_delta);
    if (use_on_demand_rope_) {
        for (std::size_t i = 0; i < safe_count; ++i) {
            const std::size_t p = ClampRotaryIndex(shifted_start + static_cast<int64_t>(i), rotary_context_);
            on_demand_rope_.ComputeRow(static_cast<uint32_t>(p), out + i * rotary_words_);
        }
    } else if (safe_count > 0 && shifted_start >= 0 && static_cast<std::size_t>(shifted_start) < rotary_context_ &&
               safe_count <= rotary_context_ - static_cast<std::size_t>(shifted_start)) {
        const std::size_t copy_bytes = safe_count * row_bytes;
        static_cast<void>(CopyBytes(out, copy_bytes,
                                    rotary_table_.data() + static_cast<std::size_t>(shifted_start) * rotary_words_,
                                    copy_bytes));
    } else {
        for (std::size_t i = 0; i < safe_count; ++i) {
            const std::size_t p = ClampRotaryIndex(shifted_start + static_cast<int64_t>(i), rotary_context_);
            static_cast<void>(
                CopyBytes(out + i * rotary_words_, row_bytes, rotary_table_.data() + p * rotary_words_, row_bytes));
        }
    }
    if (!args.skip_tail_zero && safe_count < args.dst_rows) {
        const std::size_t rem_bytes = (args.dst_rows - safe_count) * row_bytes;
        static_cast<void>(ZeroBytes(out + safe_count * rotary_words_, rem_bytes, rem_bytes));
    }
}

void Mtp3Speculator::FillGroupRotaryRows(const std::shared_ptr<ITensorBuffer>& dst, std::size_t dst_groups,
                                         std::size_t start_pos, std::size_t count, bool skip_tail_zero) const
{
    FillShiftedGroupRotaryRows(dst, {dst_groups, start_pos, count, skip_tail_zero, 0});
}

void Mtp3Speculator::FillShiftedGroupRotaryRows(const std::shared_ptr<ITensorBuffer>& dst,
                                                const RotaryFillArgs& args) const
{
    if (!dst || !dst->GetData() || (!use_on_demand_rope_ && rotary_table_.empty()) || rotary_context_ == 0) {
        return;
    }
    auto* out = static_cast<uint16_t*>(dst->GetData());
    const std::size_t row_bytes = rotary_words_ * sizeof(uint16_t);
    const std::size_t past = args.start_pos % COMPRESS;
    const std::size_t completed = (past + args.count) / COMPRESS;
    const std::size_t base_group_pos = (args.start_pos / COMPRESS) * COMPRESS;
    const std::size_t fill_groups = std::min(std::max<std::size_t>(1, completed), args.dst_rows);
    for (std::size_t g = 0; g < fill_groups; ++g) {
        const int64_t raw = static_cast<int64_t>(base_group_pos + g * COMPRESS) +
                            static_cast<int64_t>(args.mrope_delta);
        const std::size_t p = ClampRotaryIndex(raw, rotary_context_);
        if (use_on_demand_rope_) {
            on_demand_rope_.ComputeRow(static_cast<uint32_t>(p), out + g * rotary_words_);
        } else {
            static_cast<void>(
                CopyBytes(out + g * rotary_words_, row_bytes, rotary_table_.data() + p * rotary_words_, row_bytes));
        }
    }
    if (!args.skip_tail_zero && fill_groups < args.dst_rows) {
        const std::size_t rem_bytes = (args.dst_rows - fill_groups) * row_bytes;
        static_cast<void>(ZeroBytes(out + fill_groups * rotary_words_, rem_bytes, rem_bytes));
    }
}

void Mtp3Speculator::WritePrefillMRoPERow(std::size_t pos, const Mtp3PrefillInput& input, uint16_t* row_dst) const
{
    const Qwen4RotarySource rot_src{use_on_demand_rope_ ? nullptr : rotary_table_.data(),
                                    use_on_demand_rope_ ? &on_demand_rope_ : nullptr, rotary_context_};
    if (pos >= input.mrope_full_pos_base && pos - input.mrope_full_pos_base < input.mrope_full_pos_len) {
        const std::size_t idx = pos - input.mrope_full_pos_base;
        Qwen4MRoPERotaryArgs rargs{};
        rargs.rotary_table = rot_src.table;
        rargs.max_pos = rot_src.max_pos;
        rargs.pos_t = input.mrope_full_pos_t + idx;
        rargs.pos_h = input.mrope_full_pos_h + idx;
        rargs.pos_w = input.mrope_full_pos_w + idx;
        rargs.count = 1u;
        rargs.mrope_section = input.mrope_section;
        rargs.on_demand_rope = rot_src.on_demand;
        static_cast<void>(ComposeQwen4MRoPERotary(rargs, row_dst));
        return;
    }
    const int32_t d = (pos < input.mrope_full_pos_base) ? input.mrope_prev_delta : input.mrope_delta;
    static_cast<void>(CopyQwen4RotaryRow1D(rot_src, static_cast<int64_t>(pos) + d, row_dst));
}

void Mtp3Speculator::FillPrefillRotaryRows(const std::shared_ptr<ITensorBuffer>& dst, const RotaryFillArgs& args,
                                           const Mtp3PrefillInput& input) const
{
    if (!dst || !dst->GetData() || (!use_on_demand_rope_ && rotary_table_.empty()) || rotary_context_ == 0) {
        return;
    }
    const bool has_3d = input.mrope_full_pos_t != nullptr && input.mrope_full_pos_h != nullptr &&
                        input.mrope_full_pos_w != nullptr && input.mrope_full_pos_len > 0 &&
                        rotary_words_ == kQwen4RotaryWords;
    if (!has_3d) {
        FillShiftedRotaryRows(dst, {args.dst_rows, args.start_pos, args.count, args.skip_tail_zero, input.mrope_delta});
        return;
    }
    auto* out = static_cast<uint16_t*>(dst->GetData());
    const std::size_t row_bytes = rotary_words_ * sizeof(uint16_t);
    const std::size_t safe_count = std::min(args.count, args.dst_rows);
    for (std::size_t i = 0; i < safe_count; ++i) {
        WritePrefillMRoPERow(args.start_pos + i, input, out + i * rotary_words_);
    }
    if (!args.skip_tail_zero && safe_count < args.dst_rows) {
        const std::size_t rem_bytes = (args.dst_rows - safe_count) * row_bytes;
        static_cast<void>(ZeroBytes(out + safe_count * rotary_words_, rem_bytes, rem_bytes));
    }
}

void Mtp3Speculator::FillPrefillGroupRotaryRows(const std::shared_ptr<ITensorBuffer>& dst, const RotaryFillArgs& args,
                                                const Mtp3PrefillInput& input) const
{
    if (!dst || !dst->GetData() || (!use_on_demand_rope_ && rotary_table_.empty()) || rotary_context_ == 0) {
        return;
    }
    const bool has_3d = input.mrope_full_pos_t != nullptr && input.mrope_full_pos_h != nullptr &&
                        input.mrope_full_pos_w != nullptr && input.mrope_full_pos_len > 0 &&
                        rotary_words_ == kQwen4RotaryWords;
    if (!has_3d) {
        FillShiftedGroupRotaryRows(dst,
                                   {args.dst_rows, args.start_pos, args.count, args.skip_tail_zero, input.mrope_delta});
        return;
    }
    auto* out = static_cast<uint16_t*>(dst->GetData());
    const std::size_t row_bytes = rotary_words_ * sizeof(uint16_t);
    const std::size_t past = args.start_pos % COMPRESS;
    const std::size_t completed = (past + args.count) / COMPRESS;
    const std::size_t base_group_pos = (args.start_pos / COMPRESS) * COMPRESS;
    const std::size_t fill_groups = std::min(std::max<std::size_t>(1, completed), args.dst_rows);
    for (std::size_t g = 0; g < fill_groups; ++g) {
        WritePrefillMRoPERow(base_group_pos + g * COMPRESS, input, out + g * rotary_words_);
    }
    if (!args.skip_tail_zero && fill_groups < args.dst_rows) {
        const std::size_t rem_bytes = (args.dst_rows - fill_groups) * row_bytes;
        static_cast<void>(ZeroBytes(out + fill_groups * rotary_words_, rem_bytes, rem_bytes));
    }
}

Status Mtp3Speculator::FillPrefillNextEmbedding(const Mtp3PrefillInput& input, const Mtp3NextEmbedRequest& req,
                                                const std::shared_ptr<ITensorBuffer>& emb_in)
{
    if (req.reused_prefill_embed != nullptr) {
        *req.reused_prefill_embed = false;
    }
    if (!emb_in || emb_in->GetData() == nullptr || req.hidden_width == 0) {
        return Status::INVALID_ARGUMENT;
    }
    if (req.pair_count == 0) {
        return Status::SUCCESS;
    }
    bool copied = false;
    Status copy_st = TryCopyPrefillEmbedSlice(input, req, emb_in, &copied);
    if (!copy_st.ok()) {
        return copy_st;
    }
    if (copied) {
        if (req.reused_prefill_embed != nullptr) {
            *req.reused_prefill_embed = true;
        }
        return Status::SUCCESS;
    }
    if (input.text_embedding == nullptr || input.chunk_tokens == nullptr ||
        req.tok_offset > input.chunk_tokens->size() || req.pair_count > input.chunk_tokens->size() - req.tok_offset) {
        return Status::INVALID_STATE;
    }
    return input.text_embedding->Gather(input.chunk_tokens->data() + req.tok_offset, req.pair_count, emb_in, nullptr);
}

Status Mtp3Speculator::WriteOptionalLastLiveRow(const std::shared_ptr<ITensorBuffer>& last_live_buf,
                                                std::size_t pair_count)
{
    if (!last_live_buf) {
        return Status::SUCCESS;
    }
    if (!last_live_buf->GetData() || last_live_buf->GetSize() < sizeof(int32_t)) {
        return Status::INVALID_STATE;
    }
    const int32_t val = (pair_count > 0) ? static_cast<int32_t>(pair_count - 1) : 0;
    if (!CopyBytes(last_live_buf->GetData(), last_live_buf->GetSize(), &val, sizeof(int32_t))) {
        return Status::FAILURE;
    }
    last_live_buf->SetCacheStatus(0u);
    return Status::SUCCESS;
}

namespace {

struct PrefillResidualCopyArgs {
    uint8_t* dst = nullptr;
    std::size_t dst_bytes = 0u;
    const uint8_t* src = nullptr;
    const uint8_t* prev = nullptr;
    std::size_t pair_count = 0u;
    std::size_t row_bytes = 0u;
    bool sub_abs_zero = false;
    bool same_backing = false;
};

void CopyPrefillResidualRows(const PrefillResidualCopyArgs& args)
{
    if (args.sub_abs_zero) {
        if (args.dst == args.src) {
            return;
        }
        if (args.same_backing) {
            for (std::size_t r = 0u; r < args.pair_count; ++r) {
                static_cast<void>(CopyBytes(args.dst + r * args.row_bytes, args.row_bytes,
                                            args.src + r * args.row_bytes, args.row_bytes));
            }
        } else {
            CopyLargeBytes(args.dst, args.dst_bytes, args.src, args.pair_count * args.row_bytes);
        }
        return;
    }
    if (args.pair_count > 1u && args.dst_bytes >= args.row_bytes) {
        auto* dst_shift = args.dst + args.row_bytes;
        if (!args.same_backing) {
            CopyLargeBytes(dst_shift, args.dst_bytes - args.row_bytes, args.src,
                           (args.pair_count - 1u) * args.row_bytes);
        } else if (args.src < dst_shift) {
            for (std::size_t r = args.pair_count - 1u; r > 0u; --r) {
                static_cast<void>(CopyBytes(args.dst + r * args.row_bytes, args.row_bytes,
                                            args.src + (r - 1u) * args.row_bytes, args.row_bytes));
            }
        } else if (args.src > dst_shift) {
            for (std::size_t r = 1u; r < args.pair_count; ++r) {
                static_cast<void>(CopyBytes(args.dst + r * args.row_bytes, args.row_bytes,
                                            args.src + (r - 1u) * args.row_bytes, args.row_bytes));
            }
        }
    }
    static_cast<void>(CopyBytes(args.dst, args.dst_bytes, args.prev, args.row_bytes));
}

} // namespace

Status Mtp3Speculator::FillPrefillResidualAndEmbed(const Mtp3PrefillInput& input, const Mtp3PrefillSliceArgs& slice,
                                                   const std::shared_ptr<ITensorBuffer>& res_in,
                                                   const std::shared_ptr<ITensorBuffer>& emb_in) const
{
    const std::size_t row_res_bytes = residual_width_ * sizeof(uint16_t);
    const std::size_t res_rows = (res_in->GetSize() >= row_res_bytes) ? (res_in->GetSize() / row_res_bytes) :
                                                                        draft_prefill_rows_;
    const std::size_t graph_rows = (draft_prefill_rows_ > 0u) ? std::min(draft_prefill_rows_, res_rows) : res_rows;
    if (slice.pair_count > graph_rows) {
        CANN_LLM_LOGE("mtp3.prefill: pair_count=%zu exceeds draft_prefill graph_rows=%zu", slice.pair_count,
                      graph_rows);
        return Status::INVALID_ARGUMENT;
    }
    if (input.target_hidden != nullptr && input.target_hidden->GetCacheStatus() == 4u) {
        InvalidateTensorBeforeCpuRead(input.target_hidden);
    }
    const auto* src_res = static_cast<const uint8_t*>(input.target_hidden->GetData()) + slice.consumed * row_res_bytes;
    auto* dst_res = static_cast<uint8_t*>(res_in->GetData());
    const PrefillResidualCopyArgs copy_args{
        dst_res,
        res_in->GetSize(),
        src_res,
        prev_target_residual_.data(),
        slice.pair_count,
        row_res_bytes,
        slice.sub_abs_start == 0u,
        hiai::TensorsShareBacking(input.target_hidden, res_in),
    };
    CopyPrefillResidualRows(copy_args);
    if (!slice.skip_tail_zero) {
        ZeroTailRows(dst_res, res_in->GetSize(), slice.pair_count, graph_rows, row_res_bytes);
    }
    res_in->SetCacheStatus(0u);

    const std::size_t tok_offset = (slice.sub_abs_start == 0u) ? (slice.consumed + 1u) : slice.consumed;
    const Mtp3NextEmbedRequest emb_req{tok_offset, slice.pair_count, hidden_width_, slice.reused_prefill_embed};
    Status st = FillPrefillNextEmbedding(input, emb_req, emb_in);
    if (!st.ok()) {
        return st;
    }
    const std::size_t row_emb = hidden_width_ * sizeof(uint16_t);
    const std::size_t emb_cap = (emb_in->GetSize() >= row_emb) ? (emb_in->GetSize() / row_emb) : graph_rows;
    const std::size_t emb_rows = std::min(graph_rows, emb_cap);
    if (!slice.skip_tail_zero) {
        ZeroTailRows(static_cast<uint8_t*>(emb_in->GetData()), emb_in->GetSize(), slice.pair_count, emb_rows, row_emb);
    }
    emb_in->SetCacheStatus(0u);
    return Status::SUCCESS;
}
namespace {

bool AreZeroCopyBuffersCompatible(const std::shared_ptr<ITensorBuffer>& a,
                                  const std::shared_ptr<ITensorBuffer>& b) noexcept
{
    if (a == nullptr || b == nullptr || a->GetSize() != b->GetSize() || a->GetSize() == 0u) {
        return false;
    }
    const auto& da = a->GetTensorDesc();
    const auto& db = b->GetTensorDesc();
    return da.dataType == db.dataType &&
           (da.dims == db.dims || SqueezeNonUnitDims(da.dims) == SqueezeNonUnitDims(db.dims));
}

} // namespace

void Mtp3Speculator::AttachZeroCopyPrefillExecutor(ModelExecutor* prefill_exec)
{
    shared_target_residual_buf_.reset();
    shared_next_embed_buf_.reset();
    if (!loaded_ || !has_npu_shift_ || prefill_exec == nullptr || !static_cast<bool>(*prefill_exec)) {
        return;
    }
    const auto dst_res = FindInputByName(draft_prefill_exec_, "target_residual");
    const auto dst_emb = FindInputByName(draft_prefill_exec_, "next_embedding");
    const auto src_res = prefill_exec->TargetHidden();
    const auto src_emb = ResolvePrefillExecLayout(*prefill_exec).embed_buf;
    if (AreZeroCopyBuffersCompatible(src_res, dst_res) &&
        draft_prefill_exec_.BindInputBuffer("target_residual", src_res).ok()) {
        shared_target_residual_buf_ = src_res;
    }
    if (AreZeroCopyBuffersCompatible(src_emb, dst_emb) &&
        draft_prefill_exec_.BindInputBuffer("next_embedding", src_emb).ok()) {
        shared_next_embed_buf_ = src_emb;
    }
    CANN_LLM_LOGI("mtp3.zero_copy: attached prefill(rows=%d) -> target_residual=%d next_embedding=%d",
                  prefill_exec->SeqLen(), shared_target_residual_buf_ != nullptr ? 1 : 0,
                  shared_next_embed_buf_ != nullptr ? 1 : 0);
}

void Mtp3Speculator::PreparePrefillForward(ModelExecutor* exec, std::size_t chunk_len, std::size_t kv_before_chunk,
                                           bool has_multimodal)
{
    static_cast<void>(has_multimodal);
    if (!loaded_ || exec == nullptr) {
        return;
    }
    auto th = exec->TargetHidden();
    if (!th) {
        return;
    }
    // Align keep_device_only with PushPrefillChunk's can_zero_copy_res && can_zero_copy_emb so TargetHidden is
    // NEVER marked NOP(4) when PushPrefillChunk will fall back to CPU read (ENG-08).
    bool emb_matches_zero_copy = false;
    if (shared_next_embed_buf_ != nullptr) {
        const PrefillExecLayout layout = ResolvePrefillExecLayout(*exec);
        const bool same_buf = hiai::TensorsShareBacking(layout.embed_buf, shared_next_embed_buf_);
        const bool rows_match = !layout.trailing_tokens ||
                                (layout.graph_rows > 0 && static_cast<std::size_t>(layout.graph_rows) == chunk_len);
        emb_matches_zero_copy = same_buf && rows_match;
    }
    const bool keep_device_only = has_npu_shift_ && shared_target_residual_buf_ != nullptr &&
                                  hiai::TensorsShareBacking(th, shared_target_residual_buf_) && emb_matches_zero_copy &&
                                  chunk_len <= draft_prefill_rows_ && (kv_before_chunk > 0u || chunk_len >= 2u);
    th->SetCacheStatus(keep_device_only ? 4u : 0u);
}

void Mtp3Speculator::OnPrefillBegin(const SpeculatorPrefillBeginArgs& args)
{
    if (!loaded_) {
        return;
    }
    verify_ckpt_dst_zeroed_ = false;
    if (args.reusable_len == 0) {
        Reset();
    } else {
        ResetStats();
        SyncCommittedSlotZero();
    }
}

Status Mtp3Speculator::OnPrefillChunk(const SpeculatorPrefillChunkArgs& args)
{
    if (!loaded_ || args.exec == nullptr || args.chunk_tokens == nullptr) {
        return Status::SUCCESS;
    }
    auto p_pool = args.exec->Pool();
    if (!p_pool) {
        return Status::SUCCESS;
    }
    const std::size_t total_written = p_pool->TotalWritten(args.kv_slot);
    const std::size_t abs_start = (total_written >= args.chunk_len) ? (total_written - args.chunk_len) : 0;
    Mtp3PrefillInput pf_in;
    pf_in.chunk_tokens = args.chunk_tokens;
    pf_in.live_count = args.chunk_len;
    pf_in.abs_start = abs_start;
    pf_in.target_hidden = args.exec->TargetHidden();
    pf_in.text_embedding = args.text_embedding;
    pf_in.embed_path = args.embed_path;
    pf_in.has_multimodal = args.has_multimodal;
    pf_in.mrope_full_pos_t = args.mrope_full_pos_t;
    pf_in.mrope_full_pos_h = args.mrope_full_pos_h;
    pf_in.mrope_full_pos_w = args.mrope_full_pos_w;
    pf_in.mrope_full_pos_base = args.mrope_full_pos_base;
    pf_in.mrope_full_pos_len = args.mrope_full_pos_len;
    pf_in.mrope_prev_delta = args.mrope_prev_delta;
    pf_in.mrope_delta = args.mrope_delta;
    pf_in.mrope_section = args.mrope_section;
    const PrefillExecLayout layout = ResolvePrefillExecLayout(*args.exec);
    if (layout.embed_buf) {
        if (!layout.trailing_tokens) {
            pf_in.prefill_embed = layout.embed_buf;
            pf_in.prefill_embed_row_offset = 0;
        } else if (layout.graph_rows > 0 && static_cast<std::size_t>(layout.graph_rows) >= args.chunk_len) {
            pf_in.prefill_embed = layout.embed_buf;
            pf_in.prefill_embed_row_offset = static_cast<std::size_t>(layout.graph_rows) - args.chunk_len;
        }
    }
    Status st = PushPrefillChunk(pf_in);
    if (st.ok() && verify_exec_.IsMegakernelVerify() && args.prompt_len > 0u &&
        args.kv_before_chunk + args.chunk_len >= args.prompt_len) {
        st = verify_exec_.SyncMegakernelPrefillStates();
    }
    return st;
}

bool Mtp3Speculator::ValidatePrefillInput(const Mtp3PrefillInput& input) const noexcept
{
    const std::size_t row_res_bytes = residual_width_ * sizeof(uint16_t);
    return loaded_ && input.chunk_tokens && input.target_hidden && input.target_hidden->GetData() &&
           input.live_count > 0 && input.live_count <= input.chunk_tokens->size() &&
           input.target_hidden->GetSize() >= input.live_count * row_res_bytes;
}

Status Mtp3Speculator::ResolveDraftPrefillBuffers(const Mtp3PrefillInput& input, DraftPrefillBuffers* out) const
{
    out->res_in = FindInputByName(draft_prefill_exec_, "target_residual");
    out->emb_in = FindInputByName(draft_prefill_exec_, "next_embedding");
    out->rope_in = FindInputByName(draft_prefill_exec_, "draft_rope");
    out->grope_in = FindInputByName(draft_prefill_exec_, "draft_group_rope");
    out->last_live_in = FindInputByName(draft_prefill_exec_, "last_live_row");
    if (!out->res_in || !out->emb_in || !out->rope_in || !out->grope_in ||
        (input.text_embedding == nullptr && !input.prefill_embed) || input.embed_path != EmbeddingPath::Embedding) {
        return Status::INVALID_STATE;
    }
    const std::size_t row_res_bytes = residual_width_ * sizeof(uint16_t);
    const std::size_t row_rope_bytes = rotary_words_ * sizeof(uint16_t);
    const std::size_t res_rows = (row_res_bytes > 0u && out->res_in->GetSize() >= row_res_bytes) ?
                                     (out->res_in->GetSize() / row_res_bytes) :
                                     draft_prefill_rows_;
    const std::size_t rope_rows = (row_rope_bytes > 0u && out->rope_in->GetSize() >= row_rope_bytes) ?
                                      (out->rope_in->GetSize() / row_rope_bytes) :
                                      draft_prefill_rows_;
    const std::size_t cap_rows = std::min(res_rows, rope_rows);
    out->graph_rows = (draft_prefill_rows_ > 0u) ? std::min(draft_prefill_rows_, cap_rows) : cap_rows;
    if (out->graph_rows == 0u) {
        return Status::INVALID_STATE;
    }
    out->grope_rows = (row_rope_bytes > 0u && out->grope_in->GetSize() >= row_rope_bytes) ?
                          (out->grope_in->GetSize() / row_rope_bytes) :
                          (out->graph_rows / COMPRESS);
    return Status::SUCCESS;
}

Status Mtp3Speculator::FillDraftPrefillRotaryAndExtent(const Mtp3PrefillInput& input, const DraftPrefillBuffers& bufs,
                                                       std::size_t draft_start, std::size_t pair_count)
{
    const bool skip_tail_zero = (bufs.last_live_in != nullptr);
    FillPrefillRotaryRows(bufs.rope_in, {bufs.graph_rows, draft_start, pair_count, skip_tail_zero, 0}, input);
    FillPrefillGroupRotaryRows(bufs.grope_in, {bufs.grope_rows, draft_start, pair_count, skip_tail_zero, 0}, input);
    if (bufs.rope_in) {
        bufs.rope_in->SetCacheStatus(0u);
    }
    if (bufs.grope_in) {
        bufs.grope_in->SetCacheStatus(0u);
    }
    if (!SetExtentPair(draft_prefill_exec_, "draft_extent", static_cast<int32_t>(draft_start),
                       static_cast<int32_t>(pair_count))) {
        return Status::INVALID_STATE;
    }
    return Status::SUCCESS;
}

Status Mtp3Speculator::RunDraftPrefillSubSlice(const Mtp3PrefillInput& input, const DraftPrefillBuffers& bufs,
                                               std::size_t consumed, std::size_t* sub_live_out)
{
    const std::size_t row_res_bytes = residual_width_ * sizeof(uint16_t);
    const std::size_t sub_abs_start = input.abs_start + consumed;
    const std::size_t max_sub_live = (sub_abs_start == 0) ? (bufs.graph_rows + 1) : bufs.graph_rows;
    const std::size_t sub_live = std::min(input.live_count - consumed, max_sub_live);
    const std::size_t pair_count = (sub_abs_start == 0) ? (sub_live - 1) : sub_live;
    const std::size_t draft_start = (sub_abs_start == 0) ? 0 : (sub_abs_start - 1);
    const auto* src_res = static_cast<const uint8_t*>(input.target_hidden->GetData()) + consumed * row_res_bytes;

    const std::int64_t dp_t0 = NowUs();
    std::vector<uint8_t> next_prev_res(row_res_bytes, 0u);
    static_cast<void>(CopyBytes(next_prev_res.data(), next_prev_res.size(), src_res + (sub_live - 1u) * row_res_bytes,
                                row_res_bytes));
    const bool has_last_live_row = (bufs.last_live_in != nullptr);
    bool reused_embed = false;
    const Mtp3PrefillSliceArgs slice{consumed, sub_abs_start, pair_count, &reused_embed, has_last_live_row};
    Status st = FillPrefillResidualAndEmbed(input, slice, bufs.res_in, bufs.emb_in);
    if (st.ok() && has_last_live_row) {
        st = WriteOptionalLastLiveRow(bufs.last_live_in, pair_count);
    }
    if (st.ok()) {
        st = FillDraftPrefillRotaryAndExtent(input, bufs, draft_start, pair_count);
    }
    if (!st.ok()) {
        return st;
    }
    prev_target_residual_.swap(next_prev_res);
    st = draft_prefill_exec_.ForwardRaw();
    if (!st.ok()) {
        return st;
    }
    MarkDraftBanksNopIfNeeded();
    CANN_LLM_LOGI(
        "perf.mtp3.prefill_chunk: abs_start=%zu live=%zu pair=%zu graph_rows=%zu embed_reuse=%d elapsed=%.3f ms",
        sub_abs_start, sub_live, pair_count, bufs.graph_rows, reused_embed ? 1 : 0, UsToMs(NowUs() - dp_t0));
    *sub_live_out = sub_live;
    return Status::SUCCESS;
}

Status Mtp3Speculator::PrepareZeroCopyDraftInputs(const Mtp3PrefillInput& input, const DraftPrefillBuffers& bufs,
                                                  std::size_t pair_count, std::size_t draft_start)
{
    const std::size_t row_res_bytes = residual_width_ * sizeof(uint16_t);
    const bool has_last_live_row = (bufs.last_live_in != nullptr);
    const int32_t shift_mode = (input.abs_start == 0) ? 1 : 2;
    const int32_t last_target_row = static_cast<int32_t>(input.live_count - 1);
    auto prev_res_in = FindInputByName(draft_prefill_exec_, "previous_target_residual");
    if (!prev_res_in || !prev_res_in->GetData() || prev_res_in->GetSize() < row_res_bytes) {
        return Status::INVALID_STATE;
    }
    if (shift_mode == 2) {
        if (!CopyBytes(prev_res_in->GetData(), prev_res_in->GetSize(), prev_target_residual_.data(), row_res_bytes)) {
            return Status::FAILURE;
        }
        prev_res_in->SetCacheStatus(0u);
    }
    bufs.res_in->SetCacheStatus(4u); // Device-only: produced by prefill_s8192, consumed by draft_prefill.
    bufs.emb_in->SetCacheStatus(4u); // Already flushed to DDR by prefill_s8192 before ForwardPrefill.
    Status st = draft_prefill_exec_.SetScalarInput("draft_shift_mode", shift_mode);
    if (st.ok()) {
        st = draft_prefill_exec_.SetScalarInput("draft_last_target_row", last_target_row);
    }
    if (st.ok() && has_last_live_row) {
        st = WriteOptionalLastLiveRow(bufs.last_live_in, pair_count);
    }
    if (st.ok()) {
        st = FillDraftPrefillRotaryAndExtent(input, bufs, draft_start, pair_count);
    }
    if (!st.ok()) {
        bufs.emb_in->SetCacheStatus(0u);
        return st;
    }
    return Status::SUCCESS;
}

Status Mtp3Speculator::RunZeroCopyDraftPrefill(const Mtp3PrefillInput& input, const DraftPrefillBuffers& bufs)
{
    const std::int64_t dp_t0 = NowUs();
    const std::size_t row_res_bytes = residual_width_ * sizeof(uint16_t);
    const std::size_t pair_count = (input.abs_start == 0) ? (input.live_count - 1) : input.live_count;
    const std::size_t draft_start = (input.abs_start == 0) ? 0 : (input.abs_start - 1);
    Status st = PrepareZeroCopyDraftInputs(input, bufs, pair_count, draft_start);
    if (!st.ok()) {
        return st;
    }
    if (draft_last_residual_out_) {
        draft_last_residual_out_->SetCacheStatus(0u);
    }
    st = draft_prefill_exec_.ForwardRaw();
    // Immediately restore CPU-write flushability for the next chunk's TextEmbedding write.
    bufs.emb_in->SetCacheStatus(0u);
    if (!st.ok()) {
        return st;
    }
    if (!draft_last_residual_out_ || !draft_last_residual_out_->GetData() ||
        !CopyBytes(prev_target_residual_.data(), prev_target_residual_.size(), draft_last_residual_out_->GetData(),
                   row_res_bytes)) {
        return Status::FAILURE;
    }
    MarkDraftBanksNopIfNeeded();
    CANN_LLM_LOGI("perf.mtp3.prefill_chunk: abs_start=%zu live=%zu pair=%zu graph_rows=%zu zero_copy=1 elapsed=%.3f ms",
                  input.abs_start, input.live_count, pair_count, bufs.graph_rows, UsToMs(NowUs() - dp_t0));
    return Status::SUCCESS;
}

void Mtp3Speculator::RecordDraftPrefillTokens(const Mtp3PrefillInput& input)
{
    if (input.abs_start < draft_tokens_.size()) {
        draft_tokens_.resize(input.abs_start);
    }
    if (input.abs_start == draft_tokens_.size() && input.chunk_tokens != nullptr) {
        draft_tokens_.insert(draft_tokens_.end(), input.chunk_tokens->begin(),
                             input.chunk_tokens->begin() + static_cast<std::ptrdiff_t>(input.live_count));
    } else {
        draft_tokens_.clear();
    }
}

bool Mtp3Speculator::CanRunZeroCopyPrefill(const Mtp3PrefillInput& input,
                                           const DraftPrefillBuffers& bufs) const noexcept
{
    if (!has_npu_shift_ || shared_target_residual_buf_ == nullptr || shared_next_embed_buf_ == nullptr) {
        return false;
    }
    if (input.live_count > bufs.graph_rows || (input.abs_start == 0u && input.live_count < 2u) ||
        input.prefill_embed_row_offset != 0u) {
        return false;
    }
    return hiai::TensorsShareBacking(input.target_hidden, shared_target_residual_buf_) &&
           hiai::TensorsShareBacking(input.prefill_embed, shared_next_embed_buf_);
}

Status Mtp3Speculator::RunStandardDraftPrefill(const Mtp3PrefillInput& input, const DraftPrefillBuffers& bufs)
{
    // Standard path: smaller prefill buckets (s128..s2048) or legacy draft_prefill.omc without NPU shift.
    if (input.target_hidden->GetCacheStatus() == 4u) {
        InvalidateTensorBeforeCpuRead(input.target_hidden);
    }
    if (has_npu_shift_) {
        Status st = draft_prefill_exec_.SetScalarInput("draft_shift_mode", 0);
        if (st.ok()) {
            st = draft_prefill_exec_.SetScalarInput("draft_last_target_row", 0);
        }
        if (!st.ok()) {
            return st;
        }
    }
    // Sub-slice automatically when target prefill bucket (e.g. s4096/s8192) exceeds draft_prefill graph_rows (2048).
    std::size_t consumed = 0;
    while (consumed < input.live_count) {
        std::size_t sub_live = 0;
        const Status st = RunDraftPrefillSubSlice(input, bufs, consumed, &sub_live);
        if (!st.ok()) {
            return st;
        }
        consumed += sub_live;
    }
    return Status::SUCCESS;
}

Status Mtp3Speculator::PushPrefillChunk(const Mtp3PrefillInput& input)
{
    if (!ValidatePrefillInput(input)) {
        return Status::INVALID_ARGUMENT;
    }
    if (input.abs_start == 0 && input.live_count == 1) {
        if (input.target_hidden->GetCacheStatus() == 4u) {
            InvalidateTensorBeforeCpuRead(input.target_hidden);
        }
        const std::size_t row_res_bytes = residual_width_ * sizeof(uint16_t);
        const auto* src_res_base = static_cast<const uint8_t*>(input.target_hidden->GetData());
        static_cast<void>(
            CopyBytes(prev_target_residual_.data(), prev_target_residual_.size(), src_res_base, row_res_bytes));
        RecordDraftPrefillTokens(input);
        return Status::SUCCESS;
    }
    DraftPrefillBuffers bufs;
    Status st = ResolveDraftPrefillBuffers(input, &bufs);
    if (!st.ok()) {
        return st;
    }
    // Zero-copy NPU-shift fast path: target_residual and next_embedding are already aliased to the
    // active prefill bucket's ION buffers (e.g. prefill_s8192). Eliminates 128 MiB TargetHidden
    // DMA-BUF invalidate/copy/flush + 32 MiB next_embedding copy/flush; reads only 16 KiB last_residual.
    st = CanRunZeroCopyPrefill(input, bufs) ? RunZeroCopyDraftPrefill(input, bufs) :
                                              RunStandardDraftPrefill(input, bufs);
    ReleaseDraftPrefillFeatureMap();
    if (st.ok()) {
        RecordDraftPrefillTokens(input);
    }
    return st;
}

void Mtp3Speculator::ReleaseDraftPrefillFeatureMap() noexcept
{
    if (static_cast<bool>(draft_prefill_exec_)) {
        static_cast<void>(draft_prefill_exec_.ReleaseFeatureMap());
    }
}

void Mtp3Speculator::ReleasePrefillFeatureMap() noexcept { ReleaseDraftPrefillFeatureMap(); }

TokenId Mtp3Speculator::ArgmaxRow(const std::shared_ptr<ITensorBuffer>& logits, std::size_t row,
                                  std::size_t override_count) const
{
    if (!logits || !logits->GetData()) {
        return 0;
    }
    const auto vocab = model_cfg_.vocab_size;
    const auto align_vocab = model_cfg_.vocab_align_size > 0 ? model_cfg_.vocab_align_size : vocab;
    const std::size_t stride = override_count > 0 ? override_count : static_cast<std::size_t>(align_vocab);
    const std::size_t count = override_count > 0 ? override_count : static_cast<std::size_t>(vocab);
    const DataType dt = logits->GetTensorDesc().dataType;
    const std::size_t elem_bytes = (dt == DataType::FLOAT32) ? sizeof(float) : sizeof(uint16_t);
    const std::size_t total_elems = logits->GetSize() / elem_bytes;
    if (count == 0 || stride < count || total_elems < count || row > (total_elems - count) / stride) {
        CANN_LLM_LOGE("mtp3.argmax: buffer too small (%zu B for row=%zu stride=%zu count=%zu)", logits->GetSize(), row,
                      stride, count);
        return 0;
    }
    if (dt == DataType::FLOAT32) {
        return ArgmaxFloat32(static_cast<const float*>(logits->GetData()) + row * stride, count);
    }
    return ArgmaxFp16Bits(static_cast<const uint16_t*>(logits->GetData()) + row * stride, count);
}

void Mtp3Speculator::CommitTargetPleAndQsa(std::size_t accepted, PleEmbeddingTable* ple_table,
                                           const std::vector<TokenId>& verify_tokens)
{
    const bool need_zero = !verify_ckpt_dst_zeroed_;
    const auto ple_ckpt = verify_exec_.VerifyPleHistoryOutput();
    const auto ple_dst = verify_state_pool_ ? verify_state_pool_->PleHistoryTensor() : nullptr;
    if (ple_ckpt && ple_dst && ple_dst->GetData() && ple_ckpt->GetData()) {
        const std::size_t bytes = ple_dst->GetSize();
        const std::size_t off = accepted * bytes;
        if (off + bytes <= ple_ckpt->GetSize()) {
            const auto* src = static_cast<const uint8_t*>(ple_ckpt->GetData()) + off;
            static_cast<void>(CopyBytes(ple_dst->GetData(), bytes, src, bytes));
            if (need_zero) {
                ple_dst->SetCacheStatus(0u);
            }
        }
    }
    if (ple_table != nullptr) {
        ple_table->AdvanceTail(verify_tokens.data(), accepted);
    }
    if (!verify_state_pool_) {
        verify_ckpt_dst_zeroed_ = true;
        return;
    }
    const auto& full_ids = verify_state_pool_->FullLayerIds();
    const auto& tail_ckpts = verify_exec_.VerifyQsaTailOutputs();
    const std::size_t n = std::min(full_ids.size(), tail_ckpts.size());
    for (std::size_t i = 0; i < n; ++i) {
        auto dst = verify_state_pool_->QsaTensor(full_ids[i], LinearStatePool::StateKind::QsaTail);
        const auto& src = tail_ckpts[i];
        if (!dst || !src || !dst->GetData() || !src->GetData()) {
            continue;
        }
        const std::size_t bytes = dst->GetSize();
        const std::size_t off = accepted * bytes;
        if (off + bytes > src->GetSize()) {
            continue;
        }
        const auto* src_ptr = static_cast<const uint8_t*>(src->GetData()) + off;
        static_cast<void>(CopyBytes(dst->GetData(), bytes, src_ptr, bytes));
        if (need_zero) {
            dst->SetCacheStatus(0u);
        }
    }
    verify_ckpt_dst_zeroed_ = true;
}

bool Mtp3Speculator::TryCopyDraftTailFromCkpt(const std::shared_ptr<ITensorBuffer>& ckpt, std::size_t accepted)
{
    const std::size_t bytes = draft_tail_buf_->GetSize();
    const std::size_t off = accepted * bytes;
    if (!ckpt || ckpt->GetData() == nullptr || off + bytes > ckpt->GetSize()) {
        return false;
    }
    const auto* src = static_cast<const uint8_t*>(ckpt->GetData()) + off;
    static_cast<void>(CopyBytes(draft_tail_buf_->GetData(), bytes, src, bytes));
    if (draft_tail_nop_) {
        draft_tail_buf_->SetCacheStatus(0u);
        draft_tail_nop_ = false;
    }
    return true;
}

bool Mtp3Speculator::IsMatchingDraftTailCandidate(const std::shared_ptr<ITensorBuffer>& cand, std::size_t accepted,
                                                  const std::vector<int32_t>& tail_sq) const
{
    const DataType tail_dt = draft_tail_buf_->GetTensorDesc().dataType;
    const std::size_t bytes = draft_tail_buf_->GetSize();
    const std::size_t off = accepted * bytes;
    if (!cand || cand->GetData() == nullptr || cand->GetTensorDesc().dataType != tail_dt ||
        off + bytes > cand->GetSize()) {
        return false;
    }
    const auto cand_sq = SqueezeNonUnitDims(cand->GetTensorDesc().dims);
    const bool shape_ok = tail_sq.size() == 2 && cand_sq.size() == 3 && cand_sq[0] > 0 &&
                          static_cast<std::size_t>(cand_sq[0]) >= accepted + 1 && cand_sq[1] == tail_sq[0] &&
                          cand_sq[2] == tail_sq[1];
    const auto& target_tails = verify_exec_.VerifyQsaTailOutputs();
    const bool is_target = std::find(target_tails.begin(), target_tails.end(), cand) != target_tails.end();
    return shape_ok && !is_target;
}

void Mtp3Speculator::CommitDraftTailState(std::size_t accepted)
{
    if (!draft_tail_buf_ || draft_tail_buf_->GetData() == nullptr) {
        return;
    }
    if (TryCopyDraftTailFromCkpt(v_draft_tail_ckpt_out_, accepted)) {
        return;
    }
    const std::size_t v_out = verify_exec_.OutputTensorCount();
    if (v_out == 0) {
        return;
    }
    const auto& outs = verify_exec_.OutputTensors();
    const auto tail_sq = SqueezeNonUnitDims(draft_tail_buf_->GetTensorDesc().dims);
    // keep_draft_kv_sync_out=True appends a 32 B INT32 [8] kv_sync at v_out - 1,
    // placing draft_tail_ckpt at v_out - 2; False leaves draft_tail_ckpt at v_out - 1.
    for (std::size_t back = 1; back <= 2 && back <= v_out; ++back) {
        const auto& cand = outs[v_out - back];
        if (IsMatchingDraftTailCandidate(cand, accepted, tail_sq) && TryCopyDraftTailFromCkpt(cand, accepted)) {
            return;
        }
    }
}

Status Mtp3Speculator::CommitVerifyStates(std::size_t accepted, PleEmbeddingTable* ple_table,
                                          const std::vector<TokenId>& verify_tokens)
{
    if (accepted == 0 || accepted > verify_rows_) {
        return Status::INVALID_ARGUMENT;
    }
    CommitTargetPleAndQsa(accepted, ple_table, verify_tokens);
    CommitDraftTailState(accepted);

    if (verify_exec_.IsMegakernelVerify()) {
        const auto& outs = verify_exec_.OutputTensors();
        auto y_out = !outs.empty() ? outs[0] : nullptr;
        if (y_out && y_out->GetData() != nullptr) {
            constexpr std::size_t kMegaHiddenDumpOff = 4096u;
            const std::size_t row_bytes = prev_target_residual_.size();
            const std::size_t off = kMegaHiddenDumpOff + (accepted - 1) * row_bytes;
            if (row_bytes > 0u && off + row_bytes <= y_out->GetSize()) {
                static_cast<void>(hiai::InvalidateTensorRangeForCpuRead(y_out, off, row_bytes));
                const auto* src = static_cast<const uint8_t*>(y_out->GetData()) + off;
                static_cast<void>(CopyBytes(prev_target_residual_.data(), row_bytes, src, row_bytes));
            }
        }
    } else if (auto th = verify_exec_.TargetHidden(); th && th->GetData() != nullptr) {
        const std::size_t row_bytes = prev_target_residual_.size();
        const std::size_t off = (accepted - 1) * row_bytes;
        if (off + row_bytes <= th->GetSize()) {
            const auto* src = static_cast<const uint8_t*>(th->GetData()) + off;
            static_cast<void>(CopyBytes(prev_target_residual_.data(), row_bytes, src, row_bytes));
        }
    }

    if (verify_tokens.size() >= accepted) {
        draft_tokens_.insert(draft_tokens_.end(), verify_tokens.begin(),
                             verify_tokens.begin() + static_cast<std::ptrdiff_t>(accepted));
    }
    committed_slot_ = static_cast<int>(accepted - 1);
    return Status::SUCCESS;
}

TokenId Mtp3Speculator::DecodeDraftOutput(ITensorBuffer* logits, const std::vector<TokenId>& shortlist_ids,
                                          int vocab_size, int vocab_align_size)
{
    static_cast<void>(vocab_align_size);
    if (logits == nullptr || logits->GetData() == nullptr) {
        return 0;
    }
    if (logits->GetTensorDesc().dataType == DataType::INT32) {
        return DecodeInt32DraftToken(logits, shortlist_ids, vocab_size);
    }
    const std::size_t count = !shortlist_ids.empty() ? shortlist_ids.size() :
                                                       static_cast<std::size_t>(vocab_size > 0 ? vocab_size : 0);
    if (count == 0) {
        return 0;
    }
    const TokenId raw = ArgmaxDraftLogits(logits, count);
    if (!shortlist_ids.empty()) {
        const std::size_t idx = static_cast<std::size_t>(raw);
        return idx < shortlist_ids.size() ? shortlist_ids[idx] : 0;
    }
    return raw;
}

TokenId Mtp3Speculator::DraftArgmax(const std::shared_ptr<ITensorBuffer>& logits) const
{
    return DecodeDraftOutput(logits.get(), draft_shortlist_ids_, model_cfg_.vocab_size, model_cfg_.vocab_align_size);
}

Status Mtp3Speculator::FillSingleDraftEmbedding(const Mtp3StepInput& input, std::size_t step_idx, TokenId tok,
                                                Mtp3DraftRolloutResult* rollout)
{
    const std::size_t emb_bytes = d_emb_in_->GetSize();
    if (draft_emb_scratch_.size() < emb_bytes) {
        draft_emb_scratch_.resize(emb_bytes);
    }
    const void* emb_src = nullptr;
    if (input.text_embedding->GatherToHost(tok, draft_emb_scratch_.data(), emb_bytes).ok()) {
        static_cast<void>(CopyBytes(d_emb_in_->GetData(), emb_bytes, draft_emb_scratch_.data(), emb_bytes));
        emb_src = draft_emb_scratch_.data();
    } else {
        Status st = input.text_embedding->Gather(&tok, 1, d_emb_in_, nullptr);
        if (!st.ok()) {
            return st;
        }
        emb_src = d_emb_in_->GetData();
    }
    if (rollout->verify_emb_slot && emb_src && step_idx < verify_rows_) {
        auto* v_dst = static_cast<uint8_t*>(rollout->verify_emb_slot->GetData()) + step_idx * rollout->emb_row_bytes;
        static_cast<void>(CopyBytes(v_dst, rollout->emb_row_bytes, emb_src, rollout->emb_row_bytes));
        rollout->prefetched_emb_rows = step_idx + 1;
    }
    return Status::SUCCESS;
}

void Mtp3Speculator::RecordDraftStepHostProfile(const std::array<int64_t, 7>& ts)
{
    if (!HostProfileEnabled()) {
        return;
    }
    const auto& rp = draft_exec_.LastRawProfile();
    hp_.d_res_us += (ts[1] - ts[0]);
    hp_.d_ple_q_us += (ts[2] - ts[1]);
    hp_.d_emb_us += (ts[3] - ts[2]);
    hp_.d_rot_us += (ts[4] - ts[3]);
    hp_.d_fwd_pre_us += rp.pre_us;
    hp_.d_fwd_run_us += rp.run_us;
    hp_.d_fwd_sout_us += rp.sync_out_us;
    hp_.d_fwd_post_us += rp.post_run_us;
    hp_.d_argmax_us += (ts[6] - ts[5]);
}

Status Mtp3Speculator::WriteSingleDraftInputs(const Mtp3StepInput& input, std::size_t step_idx)
{
    const std::size_t dpos = (input.abs_start - 1) + step_idx;
    const RotaryFillArgs rotary_args{1, dpos, 1, false, input.mrope_delta};
    FillShiftedRotaryRows(d_rope_in_, rotary_args);
    FillShiftedGroupRotaryRows(d_grope_in_, rotary_args);
    if (d_extent_in_) {
        return WriteExtentPair(d_extent_in_, static_cast<int32_t>(dpos), 1) ? Status::SUCCESS : Status::INVALID_STATE;
    }
    return SetExtentPair(draft_exec_, "draft_extent", static_cast<int32_t>(dpos), 1) ? Status::SUCCESS :
                                                                                       Status::INVALID_STATE;
}

Status Mtp3Speculator::ForwardSingleDraftStep(const Mtp3StepInput& input, std::size_t step_idx,
                                              Mtp3DraftRolloutResult* rollout)
{
    const bool want_nop = (step_idx + 1 == rollout->draft_steps);
    if (draft_exec_.OutputTensors().size() > 1 && draft_exec_.OutputTensors()[1] && want_nop != draft_res_out_nop_) {
        draft_exec_.OutputTensors()[1]->SetCacheStatus(want_nop ? 4u : 0u);
        draft_res_out_nop_ = want_nop;
    }
    const bool overlap_verify = (step_idx == 0) && !rollout->verify_draft_inputs_prepared &&
                                CanOverlapVerifyDraftInputs(input);
    Status st = Status::SUCCESS;
    if (overlap_verify) {
        st = draft_exec_.ForwardRawAsync();
        if (st.ok()) {
            TryOverlapVerifyDraftInputs(input, 1u + rollout->draft_steps, rollout);
            st = draft_exec_.WaitRawAsync();
        }
    } else {
        st = draft_exec_.ForwardRaw();
    }
    if (!st.ok()) {
        return st;
    }
    if (draft_tail_buf_ && !want_nop && !draft_tail_nop_) {
        draft_tail_buf_->SetCacheStatus(4u);
        draft_tail_nop_ = true;
    }
    MarkDraftBanksNopIfNeeded();
    return Status::SUCCESS;
}

Status Mtp3Speculator::RunSingleDraftStep(const Mtp3StepInput& input, std::size_t step_idx,
                                          std::vector<TokenId>* verify_tokens, Mtp3DraftRolloutResult* rollout)
{
    const bool prof = HostProfileEnabled();
    const int64_t t0 = NowUsIf(prof);
    const void* src_res = (step_idx == 0) ? static_cast<const void*>(prev_target_residual_.data()) :
                                            draft_exec_.OutputTensors()[1]->GetData();
    static_cast<void>(CopyBytes(d_res_in_->GetData(), d_res_in_->GetSize(), src_res, prev_target_residual_.size()));
    const int64_t t1 = NowUsIf(prof);

    const TokenId tok = verify_tokens->back();
    if (input.ple_table != nullptr && rollout->ple_dst != nullptr &&
        input.ple_table->StartAsyncSingleRow(step_idx, tok, &rollout->prefetched_ple_tail, rollout->ple_dst)) {
        rollout->prefetched_ple_rows = step_idx + 1;
    }
    const int64_t t2 = NowUsIf(prof);
    Status st = FillSingleDraftEmbedding(input, step_idx, tok, rollout);
    if (!st.ok()) {
        return st;
    }
    const int64_t t3 = NowUsIf(prof);
    st = WriteSingleDraftInputs(input, step_idx);
    if (!st.ok()) {
        return st;
    }
    const int64_t t4 = NowUsIf(prof);
    st = ForwardSingleDraftStep(input, step_idx, rollout);
    if (!st.ok()) {
        return st;
    }
    const int64_t t5 = NowUsIf(prof);
    verify_tokens->push_back(DraftArgmax(draft_exec_.Logits()));
    RecordDraftStepHostProfile({t0, t1, t2, t3, t4, t5, NowUsIf(prof)});
    return Status::SUCCESS;
}

bool Mtp3Speculator::HasValidS3Slots() const noexcept
{
    if (!d_res_in_ || !d_emb_in_ || !d_s3_ids_out_ || !d_s3_embs_out_) {
        return false;
    }
    for (std::size_t k = 0; k < 3; ++k) {
        if (!d_s3_rope_in_[k] || !d_s3_grope_in_[k] || !d_s3_extent_in_[k]) {
            return false;
        }
    }
    return true;
}

bool Mtp3Speculator::PrepareS3DraftInputs(const Mtp3StepInput& input, TokenId last_tok, std::size_t draft_start,
                                          Mtp3DraftRolloutResult* rollout)
{
    const bool prof = HostProfileEnabled();
    const int64_t t0 = prof ? NowUs() : 0;
    static_cast<void>(CopyBytes(d_res_in_->GetData(), d_res_in_->GetSize(), prev_target_residual_.data(),
                                prev_target_residual_.size()));
    const int64_t t1 = prof ? NowUs() : 0;

    if (input.ple_table && rollout->ple_dst &&
        input.ple_table->StartAsyncSingleRow(0, last_tok, &rollout->prefetched_ple_tail, rollout->ple_dst)) {
        rollout->prefetched_ple_rows = 1;
    }
    const int64_t t2 = prof ? NowUs() : 0;

    if (!FillSingleDraftEmbedding(input, 0, last_tok, rollout).ok()) {
        if (input.ple_table != nullptr) {
            static_cast<void>(input.ple_table->WaitAsyncRow());
        }
        return false;
    }
    const int64_t t3 = prof ? NowUs() : 0;

    for (std::size_t k = 0; k < 3; ++k) {
        const std::size_t dpos = draft_start + k;
        const RotaryFillArgs rotary_args{1, dpos, 1, false, input.mrope_delta};
        FillShiftedRotaryRows(d_s3_rope_in_[k], rotary_args);
        FillShiftedGroupRotaryRows(d_s3_grope_in_[k], rotary_args);
        if (!WriteExtentPair(d_s3_extent_in_[k], static_cast<int32_t>(dpos), 1)) {
            if (input.ple_table != nullptr) {
                static_cast<void>(input.ple_table->WaitAsyncRow());
            }
            return false;
        }
    }
    if (prof) {
        const int64_t t4 = NowUs();
        hp_.d_res_us += (t1 - t0);
        hp_.d_ple_q_us += (t2 - t1);
        hp_.d_emb_us += (t3 - t2);
        hp_.d_rot_us += (t4 - t3);
    }
    return true;
}

Status Mtp3Speculator::CollectS3DraftOutputs(std::size_t draft_steps,
                                             const std::shared_ptr<ITensorBuffer>& verify_emb_slot,
                                             std::size_t emb_row_bytes, std::vector<TokenId>* verify_tokens,
                                             std::size_t* emb_done) const
{
    const std::size_t emit = std::min<std::size_t>(draft_steps, 3);
    if (!d_s3_ids_out_->GetData() || d_s3_ids_out_->GetSize() < emit * sizeof(int32_t)) {
        return Status::FAILURE;
    }
    const auto* ids_ptr = static_cast<const int32_t*>(d_s3_ids_out_->GetData());
    for (std::size_t k = 0; k < emit; ++k) {
        const int32_t raw_idx = ids_ptr[k];
        const bool in_sl = !draft_shortlist_ids_.empty() && raw_idx >= 0 &&
                           static_cast<std::size_t>(raw_idx) < draft_shortlist_ids_.size();
        verify_tokens->push_back(in_sl ? draft_shortlist_ids_[static_cast<std::size_t>(raw_idx)] :
                                         static_cast<TokenId>(raw_idx));
    }
    if (verify_emb_slot && d_s3_embs_out_->GetData() && 1 + emit <= verify_rows_ &&
        d_s3_embs_out_->GetSize() >= emit * emb_row_bytes) {
        auto* v_dst = static_cast<uint8_t*>(verify_emb_slot->GetData()) + emb_row_bytes;
        static_cast<void>(CopyBytes(v_dst, verify_emb_slot->GetSize() - emb_row_bytes, d_s3_embs_out_->GetData(),
                                    emit * emb_row_bytes));
        *emb_done = 1 + emit;
    } else if (verify_exec_.IsMegakernelVerify() && d_s3_embs_out_->GetData() && 1 + emit <= verify_rows_) {
        *emb_done = 1 + emit;
    }
    return Status::SUCCESS;
}

Status Mtp3Speculator::RunDraftRolloutS3(const Mtp3StepInput& input, std::vector<TokenId>* verify_tokens,
                                         Mtp3DraftRolloutResult* rollout)
{
    if (!HasValidS3Slots()) {
        return Status::INVALID_STATE;
    }
    const bool prof = HostProfileEnabled();
    const int64_t t0 = NowUs();
    if (!PrepareS3DraftInputs(input, verify_tokens->back(), input.abs_start - 1, rollout)) {
        return Status::INVALID_STATE;
    }
    const std::size_t expected_live = 1u + std::min<std::size_t>(rollout->draft_steps, 3u);
    Status st = draft_exec_.ForwardRawAsync();
    if (st.ok()) {
        if (CanOverlapVerifyDraftInputs(input)) {
            TryOverlapVerifyDraftInputs(input, expected_live, rollout);
        }
        st = draft_exec_.WaitRawAsync();
    }
    if (prof) {
        const auto& rp = draft_exec_.LastRawProfile();
        hp_.d_fwd_pre_us += rp.pre_us;
        hp_.d_fwd_run_us += rp.run_us;
        hp_.d_fwd_sout_us += rp.sync_out_us;
        hp_.d_fwd_post_us += rp.post_run_us;
    }
    if (st.ok()) {
        MarkDraftBanksNopIfNeeded();
        const int64_t t5 = prof ? NowUs() : 0;
        st = CollectS3DraftOutputs(rollout->draft_steps, rollout->verify_emb_slot, rollout->emb_row_bytes,
                                   verify_tokens, &rollout->prefetched_emb_rows);
        if (prof) {
            hp_.d_argmax_us += (NowUs() - t5);
        }
    }
    if (!st.ok()) {
        if (rollout->verify_draft_inputs_prepared && kv_pool_ && input.kv_slot >= 0) {
            static_cast<void>(kv_pool_->RollbackTo(input.kv_slot, input.abs_start));
            rollout->verify_draft_inputs_prepared = false;
            rollout->verify_prepared_live = 0;
        }
        if (input.ple_table != nullptr) {
            static_cast<void>(input.ple_table->WaitAsyncRow());
        }
        return st;
    }
    rollout->draft_ms = UsToMs(NowUs() - t0);
    return Status::SUCCESS;
}

bool Mtp3Speculator::InitRolloutSlots(const Mtp3StepInput& input, Mtp3DraftRolloutResult* rollout) const
{
    if (!d_res_in_ || !d_emb_in_ || !rollout) {
        return false;
    }
    if (!use_draft_s3_ && (!d_rope_in_ || !d_grope_in_)) {
        return false;
    }
    if (verify_exec_.IsMegakernelVerify()) {
        static const bool no_mega_ple = []() {
            const char* v = std::getenv("CANN_LM_MEGA_NO_PLE");
            return v != nullptr && v[0] == '1';
        }();
        size_t ple_max_bytes = 0u;
        void* ple_ptr = no_mega_ple ? nullptr : verify_exec_.MegakernelPleValuePtr(&ple_max_bytes);
        const std::size_t need_bytes = (input.ple_table != nullptr) ?
                                           (verify_rows_ * input.ple_table->PleHidden() * sizeof(uint16_t)) :
                                           0u;
        rollout->ple_dst = (ple_ptr != nullptr && need_bytes > 0u && ple_max_bytes >= need_bytes) ?
                               static_cast<uint16_t*>(ple_ptr) :
                               nullptr;
    } else {
        const auto ple_slot = input.ple_table ? v_ple_in_ : nullptr;
        rollout->ple_dst = (ple_slot && ple_slot->GetData()) ? static_cast<uint16_t*>(ple_slot->GetData()) : nullptr;
    }
    if (input.ple_table && rollout->ple_dst) {
        rollout->prefetched_ple_tail = input.ple_table->SnapshotTail();
    }
    const std::size_t rbytes = d_emb_in_->GetSize();
    if (!verify_exec_.IsMegakernelVerify() && v_emb_in_ && v_emb_in_->GetData() && rbytes > 0 &&
        v_emb_in_->GetSize() >= verify_rows_ * rbytes &&
        v_emb_in_->GetTensorDesc().dataType == d_emb_in_->GetTensorDesc().dataType) {
        rollout->verify_emb_slot = v_emb_in_;
        rollout->emb_row_bytes = rbytes;
    }
    return true;
}

Status Mtp3Speculator::RunDraftRollout(const Mtp3StepInput& input, std::vector<TokenId>* verify_tokens,
                                       Mtp3DraftRolloutResult* rollout)
{
    if (!InitRolloutSlots(input, rollout)) {
        return Status::INVALID_STATE;
    }
    static const bool force_mega_live1 = []() {
        const char* v = std::getenv("CANN_LM_MEGA_FORCE_LIVE1");
        return v != nullptr && v[0] == '1';
    }();
    if (force_mega_live1 && verify_exec_.IsMegakernelVerify()) {
        rollout->draft_steps = 0;
        rollout->draft_ms = 0.0;
        return Status::SUCCESS;
    }
    if (use_draft_s3_) {
        if (rollout->draft_steps == 0) {
            rollout->draft_ms = 0.0;
            return Status::SUCCESS;
        }
        return RunDraftRolloutS3(input, verify_tokens, rollout);
    }
    const int64_t t0 = NowUs();
    for (std::size_t s = 0; s < rollout->draft_steps; ++s) {
        const Status st = RunSingleDraftStep(input, s, verify_tokens, rollout);
        if (!st.ok()) {
            if (rollout->verify_draft_inputs_prepared && kv_pool_ && input.kv_slot >= 0) {
                static_cast<void>(kv_pool_->RollbackTo(input.kv_slot, input.abs_start));
                rollout->verify_draft_inputs_prepared = false;
                rollout->verify_prepared_live = 0;
            }
            if (input.ple_table != nullptr) {
                static_cast<void>(input.ple_table->WaitAsyncRow());
            }
            return st;
        }
    }
    rollout->draft_ms = UsToMs(NowUs() - t0);
    return Status::SUCCESS;
}

Status Mtp3Speculator::BeginVerifyPleFill(const Mtp3StepInput& input, const std::vector<TokenId>& verify_tokens,
                                          std::size_t prefetched_rows, std::array<uint32_t, 2>* prefetched_tail,
                                          PleVerifyState* state)
{
    if (input.ple_table == nullptr) {
        return Status::SUCCESS;
    }
    state->tail_snap = input.ple_table->SnapshotTail();
    state->slot = v_ple_in_ ? v_ple_in_ : FindInputByName(verify_exec_, "ple_embedding");
    if (!state->slot || state->slot->GetData() == nullptr) {
        return Status::SUCCESS;
    }
    const std::size_t live = verify_tokens.size();
    auto* ple_dst = static_cast<uint16_t*>(state->slot->GetData());
    if (prefetched_rows > 0 && prefetched_rows <= live) {
        if (prefetched_rows < live) {
            state->async_started = input.ple_table->StartAsyncRows(prefetched_rows,
                                                                   verify_tokens.data() + prefetched_rows,
                                                                   live - prefetched_rows, prefetched_tail, ple_dst);
        } else {
            state->async_started = true;
        }
    } else {
        std::array<uint32_t, 2> ple_tail_cur = state->tail_snap;
        state->async_started = input.ple_table->StartAsyncRows(0, verify_tokens.data(), live, &ple_tail_cur, ple_dst);
    }
    state->need_finish = true;
    return Status::SUCCESS;
}

void Mtp3Speculator::CleanupVerifyPleFill(const Mtp3StepInput& input, const PleVerifyState& state)
{
    if (input.ple_table == nullptr) {
        return;
    }
    if (state.async_started) {
        static_cast<void>(input.ple_table->WaitAsyncRow());
    }
    input.ple_table->RestoreTail(state.tail_snap);
}

Status Mtp3Speculator::TryFillVerifyEmbedFastPath(const Mtp3StepInput& input, const std::vector<TokenId>& verify_tokens,
                                                  std::size_t prefetched_emb_rows, bool* used_fast_path)
{
    *used_fast_path = false;
    const std::size_t live = verify_tokens.size();
    if (prefetched_emb_rows == 0 || prefetched_emb_rows > live) {
        return Status::SUCCESS;
    }
    if (prefetched_emb_rows == live && v_emb_graph_rows_ == live && v_emb_in_) {
        *used_fast_path = true;
        return Status::SUCCESS;
    }
    const auto& d_emb_in = d_emb_in_;
    const auto& verify_emb_slot = v_emb_in_;
    if (!verify_emb_slot || verify_emb_slot->GetData() == nullptr || !d_emb_in || d_emb_in->GetData() == nullptr) {
        return Status::SUCCESS;
    }
    const std::size_t row_bytes = d_emb_in->GetSize();
    if (row_bytes == 0 || verify_emb_slot->GetSize() < verify_rows_ * row_bytes ||
        verify_emb_slot->GetTensorDesc().dataType != d_emb_in->GetTensorDesc().dataType) {
        return Status::SUCCESS;
    }
    auto* v_base = static_cast<uint8_t*>(verify_emb_slot->GetData());
    for (std::size_t r = prefetched_emb_rows; r < live; ++r) {
        if (input.text_embedding->GatherToHost(verify_tokens[r], v_base + r * row_bytes, row_bytes).ok()) {
            continue;
        }
        Status st = input.text_embedding->Gather(&verify_tokens[r], 1, d_emb_in, nullptr);
        if (!st.ok()) {
            return st;
        }
        static_cast<void>(CopyBytes(v_base + r * row_bytes, row_bytes, d_emb_in->GetData(), row_bytes));
    }
    const std::size_t graph_rows = verify_emb_slot->GetSize() / row_bytes;
    if (live < graph_rows) {
        const std::size_t pad = (graph_rows - live) * row_bytes;
        static_cast<void>(ZeroBytes(v_base + live * row_bytes, pad, pad));
    }
    *used_fast_path = true;
    return Status::SUCCESS;
}

Status Mtp3Speculator::AssembleVerifyPositionsFast(SlotId slot, std::size_t live)
{
    if (!v_fast_assemble_ok_ || !kv_pool_ || slot < 0 || live == 0 || live > v_pos_rows_) {
        return Status::INVALID_STATE;
    }
    const std::size_t kv_max = static_cast<std::size_t>(kv_pool_->kv_cache_max_len());
    auto* pos_dst = (v_pos_in_ && v_pos_in_->GetData()) ? static_cast<int32_t*>(v_pos_in_->GetData()) : nullptr;
    auto* npos_dst = (v_kv_pos_in_ && v_kv_pos_in_->GetData()) ? static_cast<int32_t*>(v_kv_pos_in_->GetData()) :
                                                                 nullptr;
    if (kv_max == 0 || (pos_dst == nullptr && npos_dst == nullptr)) {
        return Status::INVALID_STATE;
    }
    const std::size_t abs_start = kv_pool_->TotalWritten(slot);
    for (std::size_t i = 0; i < v_pos_rows_; ++i) {
        const std::size_t abs = abs_start + i;
        const std::size_t pos = (i < live) ? abs : std::min(abs, kv_max - 1u);
        if (pos_dst != nullptr) {
            pos_dst[i] = static_cast<int32_t>(pos);
        }
        if (npos_dst != nullptr) {
            npos_dst[i] = static_cast<int32_t>(kv_pool_->MapSlot(pos));
        }
    }
    if (v_output_pos_in_ && v_output_pos_in_->GetData()) {
        static_cast<int32_t*>(v_output_pos_in_->GetData())[0] = static_cast<int32_t>(live - 1u);
    }
    return kv_pool_->Advance(slot, live);
}

bool Mtp3Speculator::CanOverlapVerifyDraftInputs(const Mtp3StepInput& input) const noexcept
{
    if (!kv_pool_ || !assembler_ || input.kv_slot < 0 || input.abs_start == 0) {
        return false;
    }
    if (!v_prev_res_in_ || !v_rope_in_ || !v_grope_in_) {
        return false;
    }
    if (v_prev_res_in_.get() == d_res_in_.get() || v_rope_in_.get() == d_rope_in_.get() ||
        v_grope_in_.get() == d_grope_in_.get() || (v_target_rope_in_ && v_target_rope_in_.get() == d_rope_in_.get()) ||
        (v_target_grope_in_ && v_target_grope_in_.get() == d_grope_in_.get())) {
        return false;
    }
    return true;
}

void Mtp3Speculator::TryOverlapVerifyDraftInputs(const Mtp3StepInput& input, std::size_t expected_live,
                                                 Mtp3DraftRolloutResult* rollout)
{
    if (!rollout || expected_live == 0 || expected_live > verify_rows_) {
        return;
    }
    if (FillVerifyDraftInputs(input, expected_live).ok()) {
        rollout->verify_draft_inputs_prepared = true;
        rollout->verify_prepared_live = expected_live;
    }
}

void Mtp3Speculator::ApplyVerifyTargetRotary(const Mtp3StepInput& input, std::size_t live)
{
    if (v_target_rope_in_) {
        const RotaryFillArgs target_args{verify_rows_, input.abs_start, verify_rows_, true, input.mrope_delta};
        FillShiftedRotaryRows(v_target_rope_in_, target_args);
        v_target_rope_in_->SetCacheStatus(0u);
    }
    if (v_target_grope_in_) {
        FillShiftedGroupRotaryRows(v_target_grope_in_,
                                   {v_target_grope_rows_, input.abs_start, live, false, input.mrope_delta});
        v_target_grope_in_->SetCacheStatus(0u);
    }
    if (v_target_rope_in_ || input.mrope_delta == 0) {
        return;
    }
    const auto pos_buf = FindInputByName(verify_exec_, "position_ids");
    if (!pos_buf || pos_buf->GetData() == nullptr || pos_buf->GetTensorDesc().dataType != DataType::INT32) {
        return;
    }
    auto* pos_ptr = static_cast<int32_t*>(pos_buf->GetData());
    const std::size_t n = pos_buf->GetSize() / sizeof(int32_t);
    for (std::size_t i = 0; i < n; ++i) {
        const int64_t v = std::max<int64_t>(0, static_cast<int64_t>(pos_ptr[i]) + input.mrope_delta);
        pos_ptr[i] = static_cast<int32_t>(std::min<int64_t>(v, std::numeric_limits<int32_t>::max()));
    }
    pos_buf->SetCacheStatus(0u);
}

Status Mtp3Speculator::FillVerifyDraftInputs(const Mtp3StepInput& input, std::size_t live)
{
    Status st = v_fast_assemble_ok_ ? AssembleVerifyPositionsFast(input.kv_slot, live) : Status::INVALID_STATE;
    if (!st.ok()) {
        const InputAssembler::PrefillAssembleFlags flags{verify_exec_.SkipMask(), verify_exec_.SkipMask()};
        st = assembler_->AssemblePrefill(input.kv_slot, live, verify_exec_.InputTensorsMutable(),
                                         verify_exec_.InputNameIndex(), flags);
    }
    if (!st.ok()) {
        return st;
    }
    ApplyVerifyTargetRotary(input, live);
    st = v_committed_slot_in_ ? WriteScalarTensor(v_committed_slot_in_, committed_slot_) :
                                verify_exec_.SetScalarInput("committed_slot", committed_slot_);
    if (!st.ok()) {
        return st;
    }
    if (!v_prev_res_in_) {
        return Status::INVALID_STATE;
    }
    static_cast<void>(CopyBytes(v_prev_res_in_->GetData(), v_prev_res_in_->GetSize(), prev_target_residual_.data(),
                                prev_target_residual_.size()));

    const std::size_t draft_start = input.abs_start - 1;
    FillShiftedRotaryRows(v_rope_in_, {verify_rows_, draft_start, live, false, input.mrope_delta});
    FillShiftedGroupRotaryRows(v_grope_in_, {v_grope_rows_, draft_start, live, false, input.mrope_delta});
    const bool extent_ok = v_extent_in_ ? WriteExtentPair(v_extent_in_, static_cast<int32_t>(draft_start),
                                                          static_cast<int32_t>(live)) :
                                          SetExtentPair(verify_exec_, "draft_extent", static_cast<int32_t>(draft_start),
                                                        static_cast<int32_t>(live));
    return extent_ok ? Status::SUCCESS : Status::INVALID_STATE;
}

Status Mtp3Speculator::FinishVerifyPleFill(const Mtp3StepInput& input, const std::vector<TokenId>& verify_tokens,
                                           std::size_t prefetched_rows, std::array<uint32_t, 2>* prefetched_tail,
                                           const PleVerifyState& state)
{
    if (input.ple_table == nullptr) {
        return Status::SUCCESS;
    }
    if (!state.need_finish || !state.slot || state.slot->GetData() == nullptr) {
        input.ple_table->RestoreTail(state.tail_snap);
        return Status::SUCCESS;
    }
    const std::size_t live = verify_tokens.size();
    auto* ple_dst = static_cast<uint16_t*>(state.slot->GetData());
    Status st = Status::SUCCESS;
    if (state.async_started) {
        if (!input.ple_table->WaitAsyncRow()) {
            st = Status::FAILURE;
        }
    } else if (prefetched_rows > 0 && prefetched_rows < live) {
        for (std::size_t r = prefetched_rows; r < live && st.ok(); ++r) {
            st = input.ple_table->FillSingleRowSync(r, verify_tokens[r], prefetched_tail, ple_dst);
        }
    } else if (prefetched_rows < live) {
        st = input.ple_table->FillPleEmbedding(verify_tokens.data(), live, state.slot);
    }
    if (!st.ok()) {
        input.ple_table->RestoreTail(state.tail_snap);
        return st;
    }
    const std::size_t graph_rows = (state.slot->GetSize() / sizeof(uint16_t)) / input.ple_table->PleHidden();
    if (live < graph_rows) {
        const std::size_t pad_bytes = (graph_rows - live) * input.ple_table->PleHidden() * sizeof(uint16_t);
        static_cast<void>(ZeroBytes(ple_dst + live * input.ple_table->PleHidden(), pad_bytes, pad_bytes));
    }
    input.ple_table->RestoreTail(state.tail_snap);
    return Status::SUCCESS;
}

Status Mtp3Speculator::FillVerifyPleFastPath(const Mtp3StepInput& input, const std::vector<TokenId>& verify_tokens,
                                             VerifyPrefetchState* prefetch)
{
    if (input.ple_table == nullptr) {
        return Status::SUCCESS;
    }
    const auto tail_snap = input.ple_table->SnapshotTail();
    const auto slot = v_ple_in_ ? v_ple_in_ : FindInputByName(verify_exec_, "ple_embedding");
    if (!slot || slot->GetData() == nullptr) {
        input.ple_table->RestoreTail(tail_snap);
        return Status::SUCCESS;
    }
    const std::size_t live = verify_tokens.size();
    auto* ple_dst = static_cast<uint16_t*>(slot->GetData());
    Status st = Status::SUCCESS;
    if (prefetch->ple_rows > 0 && prefetch->ple_rows < live) {
        st = input.ple_table->FillRowsDirect(prefetch->ple_rows, verify_tokens.data() + prefetch->ple_rows,
                                             live - prefetch->ple_rows, &prefetch->ple_tail, ple_dst);
    } else if (prefetch->ple_rows >= live) {
        st = input.ple_table->WaitAsyncRow() ? Status::SUCCESS : Status::FAILURE;
    } else {
        std::array<uint32_t, 2> cur_tail = tail_snap;
        st = input.ple_table->FillRowsDirect(0, verify_tokens.data(), live, &cur_tail, ple_dst);
    }
    if (st.ok()) {
        const std::size_t ple_hidden = input.ple_table->PleHidden();
        const std::size_t graph_rows = (slot->GetSize() / sizeof(uint16_t)) / ple_hidden;
        if (live < graph_rows) {
            const std::size_t pad_bytes = (graph_rows - live) * ple_hidden * sizeof(uint16_t);
            static_cast<void>(ZeroBytes(ple_dst + live * ple_hidden, pad_bytes, pad_bytes));
        }
    }
    input.ple_table->RestoreTail(tail_snap);
    return st;
}

Status Mtp3Speculator::PrepareVerifyInputs(const Mtp3StepInput& input, const std::vector<TokenId>& verify_tokens,
                                           VerifyPrefetchState prefetch)
{
    const bool prof = HostProfileEnabled();
    const int64_t t0 = prof ? NowUs() : 0;
    const std::size_t live = verify_tokens.size();
    if (verify_exec_.IsMegakernelVerify()) {
        if (!v_emb_in_ || v_emb_in_->GetData() == nullptr) {
            CANN_LLM_LOGE("mtp3.mega: missing x_in input buffer on mega_verify_s4.omc");
            return Status::INVALID_STATE;
        }
        const std::size_t hidden_bytes = hidden_width_ * sizeof(uint16_t);
        const std::size_t wide_row_bytes = hidden_bytes * 4u;
        if (hidden_bytes == 0u || v_emb_in_->GetSize() < verify_rows_ * wide_row_bytes) {
            CANN_LLM_LOGE("mtp3.mega: x_in buffer too small (%zu B, need %zu B)", v_emb_in_->GetSize(),
                          verify_rows_ * wide_row_bytes);
            return Status::INVALID_ARGUMENT;
        }
        auto* dst = static_cast<uint8_t*>(v_emb_in_->GetData());
        // Only reuse d_emb_in_ / d_s3_embs_out_ when draft_s3 actually executed for this step (prefetch.emb_rows >=
        // live); on PLD hits or FORCE_LIVE1, draft_s3 is skipped and those buffers hold stale tokens from the prior
        // step.
        const bool can_reuse_d0 = (prefetch.emb_rows >= live) && use_draft_s3_ && d_emb_in_ &&
                                  d_emb_in_->GetData() != nullptr && d_emb_in_->GetSize() >= hidden_bytes &&
                                  d_emb_in_->GetTensorDesc().dataType == v_emb_in_->GetTensorDesc().dataType;
        const std::size_t s3_draft_rows = (live > 1u) ? (live - 1u) : 0u;
        const bool can_reuse_s3_embs = can_reuse_d0 && s3_draft_rows > 0u && d_s3_embs_out_ &&
                                       d_s3_embs_out_->GetData() != nullptr &&
                                       d_s3_embs_out_->GetSize() >= s3_draft_rows * hidden_bytes &&
                                       d_s3_embs_out_->GetTensorDesc().dataType == v_emb_in_->GetTensorDesc().dataType;
        if (can_reuse_s3_embs && d_s3_embs_out_->GetCacheStatus() != 0u) {
            static_cast<void>(hiai::InvalidateTensorRangeForCpuRead(d_s3_embs_out_, 0u, s3_draft_rows * hidden_bytes));
        }
        const auto* s3_embs_base = can_reuse_s3_embs ? static_cast<const uint8_t*>(d_s3_embs_out_->GetData()) : nullptr;
        for (std::size_t r = 0u; r < live && r < verify_rows_; ++r) {
            uint8_t* row_dst = dst + r * wide_row_bytes;
            if (r == 0u && can_reuse_d0) {
                static_cast<void>(CopyBytes(row_dst, hidden_bytes, d_emb_in_->GetData(), hidden_bytes));
            } else if (r > 0u && s3_embs_base != nullptr) {
                static_cast<void>(
                    CopyBytes(row_dst, hidden_bytes, s3_embs_base + (r - 1u) * hidden_bytes, hidden_bytes));
            } else if (!input.text_embedding->GatherToHost(verify_tokens[r], row_dst, hidden_bytes).ok()) {
                if (!d_emb_in_ || d_emb_in_->GetData() == nullptr || d_emb_in_->GetSize() < hidden_bytes) {
                    return Status::FAILURE;
                }
                const Status g_st = input.text_embedding->Gather(&verify_tokens[r], 1u, d_emb_in_, nullptr);
                if (!g_st.ok()) {
                    return g_st;
                }
                static_cast<void>(CopyBytes(row_dst, hidden_bytes, d_emb_in_->GetData(), hidden_bytes));
            }
            for (std::size_t s = 1u; s < 4u; ++s) {
                static_cast<void>(CopyBytes(row_dst + s * hidden_bytes, hidden_bytes, row_dst, hidden_bytes));
            }
        }
        if (live < verify_rows_) {
            const std::size_t pad_bytes = (verify_rows_ - live) * wide_row_bytes;
            static_cast<void>(ZeroBytes(dst + live * wide_row_bytes, pad_bytes, pad_bytes));
        }
        v_emb_in_->SetCacheStatus(0u);
        static const bool no_mega_ple = []() {
            const char* v = std::getenv("CANN_LM_MEGA_NO_PLE");
            return v != nullptr && v[0] == '1';
        }();
        if (!no_mega_ple && input.ple_table != nullptr && input.ple_table->PleHidden() > 0u) {
            size_t ple_max_bytes = 0u;
            void* ple_ptr = verify_exec_.MegakernelPleValuePtr(&ple_max_bytes);
            const std::size_t ple_hidden = input.ple_table->PleHidden();
            const std::size_t total_ple_bytes = verify_rows_ * ple_hidden * sizeof(uint16_t);
            if (ple_ptr != nullptr && ple_max_bytes >= total_ple_bytes) {
                auto* ple_dst = static_cast<uint16_t*>(ple_ptr);
                const auto orig_tail = input.ple_table->SnapshotTail();
                Status pst = Status::SUCCESS;
                if (prefetch.ple_rows >= live) {
                    pst = input.ple_table->WaitAsyncRow() ? Status::SUCCESS : Status::FAILURE;
                } else if (prefetch.ple_rows > 0u) {
                    pst = input.ple_table->FillRowsDirect(prefetch.ple_rows, verify_tokens.data() + prefetch.ple_rows,
                                                          live - prefetch.ple_rows, &prefetch.ple_tail, ple_dst);
                } else {
                    auto cur_tail = orig_tail;
                    pst = input.ple_table->FillRowsDirect(0u, verify_tokens.data(), live, &cur_tail, ple_dst);
                }
                if (!pst.ok()) {
                    input.ple_table->RestoreTail(orig_tail);
                    return pst;
                }
                if (live < verify_rows_) {
                    const std::size_t pad_bytes = (verify_rows_ - live) * ple_hidden * sizeof(uint16_t);
                    static_cast<void>(ZeroBytes(ple_dst + live * ple_hidden, pad_bytes, pad_bytes));
                }
                input.ple_table->RestoreTail(orig_tail);
                verify_exec_.FlushMegakernelPleValue(total_ple_bytes);
            }
        }
        int32_t in_toks[4] = {-1, -1, -1, -1};
        for (std::size_t r = 0u; r < live && r < 4u; ++r) {
            in_toks[r] = static_cast<int32_t>(verify_tokens[r]);
        }
        verify_exec_.SetMegakernelStepParams(static_cast<int32_t>(input.abs_start), committed_slot_,
                                             static_cast<uint32_t>(live), in_toks);
        return kv_pool_ ? kv_pool_->Advance(input.kv_slot, live) : Status::SUCCESS;
    }
    const bool emb_already_done = (prefetch.emb_rows == live && v_emb_graph_rows_ == live && v_emb_in_ != nullptr);
    if (emb_already_done && prefetch.draft_inputs_prepared) {
        const Status st = FillVerifyPleFastPath(input, verify_tokens, &prefetch);
        if (prof) {
            hp_.p_ple_fin_us += (NowUs() - t0);
        }
        return st;
    }
    PleVerifyState ple_state;
    Status st = BeginVerifyPleFill(input, verify_tokens, prefetch.ple_rows, &prefetch.ple_tail, &ple_state);
    if (!st.ok()) {
        return st;
    }
    const int64_t t1 = prof ? NowUs() : 0;
    bool used_emb_fast_path = false;
    st = TryFillVerifyEmbedFastPath(input, verify_tokens, prefetch.emb_rows, &used_emb_fast_path);
    if (st.ok() && !used_emb_fast_path) {
        st = input.text_embedding->FillInputs(verify_exec_.InputTensors(), verify_exec_.InputNameIndex(),
                                              input.embed_path, verify_tokens.data(), live);
    }
    const int64_t t2 = prof ? NowUs() : 0;
    if (st.ok() && !prefetch.draft_inputs_prepared) {
        st = FillVerifyDraftInputs(input, live);
    }
    const int64_t t3 = prof ? NowUs() : 0;
    if (!st.ok()) {
        CleanupVerifyPleFill(input, ple_state);
        return st;
    }
    st = FinishVerifyPleFill(input, verify_tokens, prefetch.ple_rows, &prefetch.ple_tail, ple_state);
    if (prof) {
        const int64_t t4 = NowUs();
        hp_.p_ple_begin_us += (t1 - t0);
        hp_.p_emb_us += (t2 - t1);
        hp_.p_draft_in_us += (t3 - t2);
        hp_.p_ple_fin_us += (t4 - t3);
    }
    return st;
}

float Mtp3Speculator::ReadLogitAt(const std::shared_ptr<ITensorBuffer>& logits, std::size_t row,
                                  TokenId tok) const noexcept
{
    const auto vocab = model_cfg_.vocab_size;
    if (!logits || !logits->GetData() || vocab <= 0 || tok >= vocab) {
        return -std::numeric_limits<float>::infinity();
    }
    const auto align_vocab = model_cfg_.vocab_align_size > 0 ? model_cfg_.vocab_align_size : vocab;
    const std::size_t stride = static_cast<std::size_t>(align_vocab);
    const std::size_t elem_bytes = (logits->GetTensorDesc().dataType == DataType::FLOAT32) ? sizeof(float) :
                                                                                             sizeof(uint16_t);
    const std::size_t total_elems = logits->GetSize() / elem_bytes;
    if (stride == 0 || static_cast<std::size_t>(tok) >= total_elems ||
        row > (total_elems - 1u - static_cast<std::size_t>(tok)) / stride) {
        return -std::numeric_limits<float>::infinity();
    }
    const std::size_t idx = row * stride + static_cast<std::size_t>(tok);
    if (logits->GetTensorDesc().dataType == DataType::FLOAT32) {
        return static_cast<const float*>(logits->GetData())[idx];
    }
    return HalfBitsToFloat(static_cast<const uint16_t*>(logits->GetData())[idx]);
}

namespace {
TokenId ReadInt32VerifyToken(ITensorBuffer& buf, std::size_t row, int vocab_size) noexcept
{
    if (!buf.GetData() || (row + 1) * sizeof(int32_t) > buf.GetSize()) {
        return 0;
    }
    const int32_t raw = static_cast<const int32_t*>(buf.GetData())[row];
    if (raw < 0 || (vocab_size > 0 && raw >= vocab_size)) {
        return 0;
    }
    return static_cast<TokenId>(raw);
}

struct SampleRowViewBuffer final : ITensorBuffer {
    TensorDesc d;
    std::vector<float> buf;
    void* GetData() override { return buf.data(); }
    std::size_t GetSize() const override { return buf.size() * sizeof(float); }
    const TensorDesc& GetTensorDesc() const override { return d; }
    void SetCacheStatus(uint8_t) override {}
    uint8_t GetCacheStatus() override { return 0; }
};

void PopulateSampleRowView(ITensorBuffer& v_logits, std::size_t row, std::size_t stride, std::size_t count,
                           SampleRowViewBuffer* view)
{
    view->d.dims = {1, static_cast<int32_t>(count)};
    view->d.dataType = DataType::FLOAT32;
    view->d.format = Format::ND;
    view->buf.resize(count);
    if (v_logits.GetTensorDesc().dataType == DataType::FLOAT32) {
        const auto* src = static_cast<const float*>(v_logits.GetData()) + row * stride;
        std::copy(src, src + count, view->buf.begin());
    } else {
        const auto* src = static_cast<const uint16_t*>(v_logits.GetData()) + row * stride;
        for (std::size_t i = 0; i < count; ++i) {
            view->buf[i] = HalfBitsToFloat(src[i]);
        }
    }
}

} // namespace

bool Mtp3Speculator::MatchVerifyToken(const std::shared_ptr<ITensorBuffer>& v_logits, std::size_t row, TokenId pred,
                                      TokenId draft_tok) const
{
    if (pred == draft_tok) {
        return true;
    }
    if (cfg_.logit_eps <= 0.0f) {
        return false;
    }
    const float max_l = ReadLogitAt(v_logits, row, pred);
    const float drf_l = ReadLogitAt(v_logits, row, draft_tok);
    return drf_l >= max_l - cfg_.logit_eps;
}

std::size_t Mtp3Speculator::EvaluateInt32VerifyLogits(const std::shared_ptr<ITensorBuffer>& v_logits,
                                                      const std::vector<TokenId>& verify_tokens,
                                                      TokenId* next_tok) const
{
    const std::size_t nrows = verify_tokens.size();
    if (cfg_.logit_eps > 0.0f) {
        CANN_LLM_LOGW("mtp3.verify: INT32 argmax verify output is incompatible with logit_eps=%.4f (> 0); "
                      "rejecting step",
                      cfg_.logit_eps);
        *next_tok = 0;
        return 0;
    }
    if (v_logits->GetSize() < nrows * sizeof(int32_t)) {
        CANN_LLM_LOGE("mtp3.verify: INT32 argmax verify buffer too small (%zu B for %zu rows)", v_logits->GetSize(),
                      nrows);
        *next_tok = 0;
        return 0;
    }
    std::size_t accepted = 1;
    TokenId pred = ReadInt32VerifyToken(*v_logits, 0, model_cfg_.vocab_size);
    *next_tok = pred;
    for (std::size_t i = 0; i + 1 < nrows; ++i) {
        if (pred != verify_tokens[i + 1]) {
            *next_tok = pred;
            break;
        }
        ++accepted;
        pred = ReadInt32VerifyToken(*v_logits, i + 1, model_cfg_.vocab_size);
        *next_tok = pred;
    }
    return accepted;
}

bool Mtp3Speculator::IsGreedySampling(const SamplingParams& params) noexcept
{
    const bool has_rep = (params.repetition_penalty > 0.0f && params.repetition_penalty != 1.0f);
    if (has_rep) {
        return false;
    }
    if (params.temperature <= 0.0f || params.top_k == 1) {
        return true;
    }
    const bool has_top_k = (params.top_k > 0);
    const bool has_top_p = (params.top_p > 0.0f && params.top_p < 1.0f);
    const bool do_sample = (params.temperature != 1.0f) || has_top_k || has_top_p;
    return !do_sample;
}

int16_t Mtp3Speculator::Fp16BitsToOrderedKeyForTest(uint16_t bits) noexcept { return Fp16BitsToOrderedKey(bits); }

TokenId Mtp3Speculator::ArgmaxFp16BitsForTest(const uint16_t* ptr, std::size_t count) noexcept
{
    return ArgmaxFp16Bits(ptr, count);
}

void Mtp3Speculator::RunRowArgmaxPoolForTest(const uint16_t* base, std::size_t stride, std::size_t count,
                                             std::size_t nrows, TokenId* out)
{
    RowArgmaxPool::Instance().RunRows(base, stride, count, nrows, out);
}

#if defined(__aarch64__)
std::size_t Mtp3Speculator::EvaluateNeonVerifyLogits(const std::shared_ptr<ITensorBuffer>& v_logits,
                                                     const std::vector<TokenId>& verify_tokens, TokenId* next_tok) const
{
    const std::size_t nrows = verify_tokens.size();
    if (!v_logits || !v_logits->GetData() || nrows == 0 || nrows > MAX_VERIFY_ROWS || model_cfg_.vocab_size <= 0) {
        *next_tok = 0;
        return 0;
    }
    TokenId preds[MAX_VERIFY_ROWS]{};
    const std::size_t count = static_cast<std::size_t>(model_cfg_.vocab_size);
    const std::size_t stride = static_cast<std::size_t>(model_cfg_.vocab_align_size > 0 ? model_cfg_.vocab_align_size :
                                                                                          model_cfg_.vocab_size);
    const std::size_t total_elems = v_logits->GetSize() / sizeof(uint16_t);
    if (stride < count || total_elems < count || (nrows - 1u) > (total_elems - count) / stride) {
        CANN_LLM_LOGE("mtp3.verify: FP16 verify logits buffer too small (%zu B for nrows=%zu stride=%zu count=%zu)",
                      v_logits->GetSize(), nrows, stride, count);
        *next_tok = 0;
        return 0;
    }
    RowArgmaxPool::Instance().RunRows(static_cast<const uint16_t*>(v_logits->GetData()), stride, count, nrows, preds);
    std::size_t accepted = 1;
    *next_tok = preds[0];
    for (std::size_t i = 0; i + 1 < nrows; ++i) {
        if (!MatchVerifyToken(v_logits, i, preds[i], verify_tokens[i + 1])) {
            *next_tok = preds[i];
            break;
        }
        ++accepted;
        *next_tok = preds[i + 1];
    }
    return accepted;
}
#endif

std::size_t Mtp3Speculator::EvaluateVerifyLogits(const std::shared_ptr<ITensorBuffer>& v_logits,
                                                 const std::vector<TokenId>& verify_tokens, TokenId* next_tok) const
{
    const std::size_t nrows = verify_tokens.size();
    if (next_tok == nullptr || nrows == 0 || !v_logits || !v_logits->GetData()) {
        if (next_tok != nullptr) {
            *next_tok = 0;
        }
        return 0;
    }
    if (v_logits->GetTensorDesc().dataType == DataType::INT32 || verify_exec_.IsMegakernelVerify()) {
        return EvaluateInt32VerifyLogits(v_logits, verify_tokens, next_tok);
    }
    const std::size_t count = static_cast<std::size_t>(model_cfg_.vocab_size);
    const std::size_t stride = static_cast<std::size_t>(model_cfg_.vocab_align_size > 0 ? model_cfg_.vocab_align_size :
                                                                                          model_cfg_.vocab_size);
    const std::size_t elem_bytes = (v_logits->GetTensorDesc().dataType == DataType::FLOAT32) ? sizeof(float) :
                                                                                               sizeof(uint16_t);
    const std::size_t total_elems = v_logits->GetSize() / elem_bytes;
    if (count == 0 || stride < count || total_elems < count || (nrows - 1u) > (total_elems - count) / stride) {
        CANN_LLM_LOGE("mtp3.verify: logits buffer too small (%zu B for nrows=%zu stride=%zu count=%zu)",
                      v_logits->GetSize(), nrows, stride, count);
        *next_tok = 0;
        return 0;
    }
#if defined(__aarch64__)
    if (v_logits->GetTensorDesc().dataType != DataType::FLOAT32 && nrows <= MAX_VERIFY_ROWS && nrows > 1) {
        return EvaluateNeonVerifyLogits(v_logits, verify_tokens, next_tok);
    }
#endif
    std::size_t accepted = 1;
    TokenId pred = ArgmaxRow(v_logits, 0);
    *next_tok = pred;
    for (std::size_t i = 0; i + 1 < nrows; ++i) {
        if (!MatchVerifyToken(v_logits, i, pred, verify_tokens[i + 1])) {
            *next_tok = pred;
            break;
        }
        ++accepted;
        pred = ArgmaxRow(v_logits, i + 1);
        *next_tok = pred;
    }
    return accepted;
}

Status Mtp3Speculator::SampleVerifyLogitsRow(const std::shared_ptr<ITensorBuffer>& v_logits, std::size_t row,
                                             const VerifySampleContext& ctx, TokenId* out_tok) const
{
    if (!v_logits || !v_logits->GetData() || out_tok == nullptr || !ctx.IsValid() || model_cfg_.vocab_size <= 0) {
        return Status::INVALID_ARGUMENT;
    }
    const std::size_t count = static_cast<std::size_t>(model_cfg_.vocab_size);
    const std::size_t stride = static_cast<std::size_t>(model_cfg_.vocab_align_size > 0 ? model_cfg_.vocab_align_size :
                                                                                          model_cfg_.vocab_size);
    const DataType dt = v_logits->GetTensorDesc().dataType;
    if (dt != DataType::FLOAT16 && dt != DataType::FLOAT32) {
        return Status::INVALID_ARGUMENT;
    }
    const std::size_t elem_bytes = (dt == DataType::FLOAT32) ? sizeof(float) : sizeof(uint16_t);
    const std::size_t total_elems = v_logits->GetSize() / elem_bytes;
    if (stride < count || total_elems < count || row > (total_elems - count) / stride) {
        CANN_LLM_LOGE("mtp3.sample: logits buffer too small (%zu B for row=%zu stride=%zu count=%zu)",
                      v_logits->GetSize(), row, stride, count);
        return Status::INVALID_ARGUMENT;
    }
    Sampler sampler(count);
    const auto& dims = v_logits->GetTensorDesc().dims;
    if (!dims.empty() && static_cast<std::size_t>(dims.back()) == stride) {
        return sampler.Sample(*v_logits, static_cast<int>(row), *ctx.params, {*ctx.seen_tokens, *ctx.rng}, out_tok);
    }
    // Fallback for flat/unshaped buffers: wrap row slice as a 1-row FP32 buffer via Sampler::Sample.
    SampleRowViewBuffer view;
    PopulateSampleRowView(*v_logits, row, stride, count, &view);
    return sampler.Sample(view, 0, *ctx.params, {*ctx.seen_tokens, *ctx.rng}, out_tok);
}

std::size_t Mtp3Speculator::EvaluateSampledVerifyLogits(const std::shared_ptr<ITensorBuffer>& v_logits,
                                                        const std::vector<TokenId>& verify_tokens,
                                                        const Mtp3StepInput& input, TokenId* next_tok) const
{
    const std::size_t nrows = verify_tokens.size();
    if (next_tok == nullptr || nrows == 0 || !v_logits || !v_logits->GetData()) {
        if (next_tok != nullptr) {
            *next_tok = 0;
        }
        return 0;
    }
    if (v_logits->GetTensorDesc().dataType == DataType::INT32) {
        CANN_LLM_LOGW("mtp3.verify: INT32 argmax verify output cannot apply non-greedy sampling; "
                      "falling back to INT32");
        return EvaluateInt32VerifyLogits(v_logits, verify_tokens, next_tok);
    }
    Sampler::RandomState local_rng;
    Sampler::RandomState& rng = input.sampling_random != nullptr ? *input.sampling_random : local_rng;
    std::vector<TokenId> seen_tokens;
    if (input.generated_ids != nullptr && !input.generated_ids->empty()) {
        seen_tokens = *input.generated_ids;
    }
    const VerifySampleContext sample_ctx{&input.sampling_params, &seen_tokens, &rng};
    TokenId pred = 0;
    if (!SampleVerifyLogitsRow(v_logits, 0, sample_ctx, &pred).ok()) {
        *next_tok = 0;
        return 0;
    }
    std::size_t accepted = 1;
    *next_tok = pred;
    for (std::size_t i = 0; i + 1 < nrows; ++i) {
        if (pred != verify_tokens[i + 1]) {
            *next_tok = pred;
            break;
        }
        seen_tokens.push_back(pred);
        ++accepted;
        if (!SampleVerifyLogitsRow(v_logits, i + 1, sample_ctx, &pred).ok()) {
            --accepted;
            *next_tok = verify_tokens[accepted];
            break;
        }
        *next_tok = pred;
    }
    return accepted;
}

void Mtp3Speculator::RecordStepOutcome(const std::vector<TokenId>& verify_tokens, std::size_t accepted,
                                       TokenId next_tok, std::pair<double, double> timings, Mtp3StepResult* out)
{
    const std::size_t draft_steps = static_cast<std::size_t>(cfg_.draft_steps);
    out->emitted_tokens.assign(verify_tokens.begin() + 1,
                               verify_tokens.begin() + static_cast<std::ptrdiff_t>(accepted));
    out->emitted_tokens.push_back(next_tok);
    *out = {std::move(out->emitted_tokens), next_tok,      static_cast<int>(accepted),
            static_cast<int>(draft_steps),  timings.first, timings.second};
    total_drafted_ += draft_steps;
    total_accepted_ += accepted;
    ++total_steps_;
    total_draft_ms_ += timings.first;
    total_verify_ms_ += timings.second;
}

namespace {
uint64_t HashNgramTokens(const TokenId* data, std::size_t gram) noexcept
{
    uint64_t h = 14695981039346656037ULL;
    for (std::size_t i = 0; i < gram; ++i) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(data[i]));
        h *= 1099511628211ULL;
    }
    h ^= (h >> 33);
    h *= 0xff51afd7ed558ccdULL;
    h ^= (h >> 33);
    return h;
}

void InsertNgram4Slot(const std::vector<TokenId>& hist, std::vector<uint32_t>& slots, std::size_t mask, std::size_t pos,
                      std::size_t& count)
{
    constexpr std::size_t kGram = 4u;
    const TokenId* cur = hist.data() + pos;
    std::size_t slot = static_cast<std::size_t>(HashNgramTokens(cur, kGram)) & mask;
    while (true) {
        const uint32_t entry = slots[slot];
        if (entry == 0u) {
            slots[slot] = static_cast<uint32_t>(pos + 1u);
            ++count;
            return;
        }
        const TokenId* prev = hist.data() + static_cast<std::size_t>(entry - 1u);
        if (std::equal(cur, cur + kGram, prev)) {
            slots[slot] = static_cast<uint32_t>(pos + 1u);
            return;
        }
        slot = (slot + 1u) & mask;
    }
}

void InsertPldGramSlot(const std::vector<TokenId>& prompt, std::size_t gram, std::size_t pos, std::size_t mask,
                       std::vector<uint32_t>& slots)
{
    const TokenId* cur = prompt.data() + pos;
    std::size_t slot = static_cast<std::size_t>(HashNgramTokens(cur, gram)) & mask;
    while (true) {
        const uint32_t entry = slots[slot];
        if (entry == 0u) {
            slots[slot] = static_cast<uint32_t>(pos + 1u);
            return;
        }
        const TokenId* prev = prompt.data() + static_cast<std::size_t>(entry - 1u);
        if (std::equal(cur, cur + gram, prev)) {
            slots[slot] = static_cast<uint32_t>(pos + 1u); // overwrite with latest pos
            return;
        }
        slot = (slot + 1u) & mask;
    }
}

} // namespace

void Mtp3Speculator::GenNgramIndex::Clear() noexcept
{
    indexed_upto = 0;
    synced_len = 0;
    synced_need = 0;
    count = 0;
    mask = 0;
    head = {};
    last_token = 0;
    last_indexed_token = 0;
    slots.clear();
}

void Mtp3Speculator::ClearPldPromptIndex()
{
    pld_prompt_ptr_ = nullptr;
    pld_prompt_size_ = 0;
    pld_prompt_need_ = 0;
    pld_prompt_head_ = 0;
    pld_prompt_tail_ = 0;
    pld_tables_.clear();
    gen_ngram4_index_.Clear();
}

bool Mtp3Speculator::IsGenNgram4IndexStale(const std::vector<TokenId>& hist, std::size_t need) const noexcept
{
    if (gen_ngram4_index_.synced_need != need || hist.size() < gen_ngram4_index_.synced_len) {
        return true;
    }
    if (gen_ngram4_index_.synced_len == 0u) {
        return false;
    }
    const std::size_t head_n = std::min<std::size_t>(4u, gen_ngram4_index_.synced_len);
    for (std::size_t i = 0; i < head_n; ++i) {
        if (hist[i] != gen_ngram4_index_.head[i]) {
            return true;
        }
    }
    if (hist[gen_ngram4_index_.synced_len - 1u] != gen_ngram4_index_.last_token) {
        return true;
    }
    return gen_ngram4_index_.indexed_upto > 0u &&
           hist[gen_ngram4_index_.indexed_upto - 1u] != gen_ngram4_index_.last_indexed_token;
}

void Mtp3Speculator::RehashGenNgram4Index(const std::vector<TokenId>& hist, std::size_t delta)
{
    std::size_t new_cap = std::max<std::size_t>(256u, gen_ngram4_index_.slots.size() * 2u);
    while (new_cap <= (gen_ngram4_index_.count + delta) * 2u) {
        new_cap <<= 1u;
    }
    const std::size_t new_mask = new_cap - 1u;
    std::vector<uint32_t> new_slots(new_cap, 0u);
    std::size_t new_count = 0u;
    for (uint32_t entry : gen_ngram4_index_.slots) {
        if (entry != 0u) {
            InsertNgram4Slot(hist, new_slots, new_mask, static_cast<std::size_t>(entry - 1u), new_count);
        }
    }
    gen_ngram4_index_.slots = std::move(new_slots);
    gen_ngram4_index_.mask = new_mask;
    gen_ngram4_index_.count = new_count;
}

void Mtp3Speculator::UpdateGenNgram4Index(const std::vector<TokenId>& hist, std::size_t target_indexed,
                                          std::size_t need)
{
    const std::size_t delta = (target_indexed > gen_ngram4_index_.indexed_upto) ?
                                  (target_indexed - gen_ngram4_index_.indexed_upto) :
                                  0u;
    if (delta > 0u) {
        if (gen_ngram4_index_.slots.empty() ||
            (gen_ngram4_index_.count + delta) * 2u >= gen_ngram4_index_.slots.size()) {
            RehashGenNgram4Index(hist, delta);
        }
        for (std::size_t pos = gen_ngram4_index_.indexed_upto; pos < target_indexed; ++pos) {
            InsertNgram4Slot(hist, gen_ngram4_index_.slots, gen_ngram4_index_.mask, pos, gen_ngram4_index_.count);
        }
        gen_ngram4_index_.indexed_upto = target_indexed;
        gen_ngram4_index_.last_indexed_token = hist[target_indexed - 1u];
    }
    gen_ngram4_index_.synced_len = hist.size();
    gen_ngram4_index_.synced_need = need;
    for (std::size_t i = 0; i < std::min<std::size_t>(4u, hist.size()); ++i) {
        gen_ngram4_index_.head[i] = hist[i];
    }
    gen_ngram4_index_.last_token = hist.back();
}

bool Mtp3Speculator::LookupGenHistoryNgram4(const std::vector<TokenId>& hist, std::size_t need,
                                            std::vector<TokenId>* out)
{
    constexpr std::size_t kGram = GenNgramIndex::kGram;
    if (out == nullptr || need == 0u || hist.size() < 2u * kGram + need || IsDegenerateTailLoop(hist)) {
        return false;
    }
    if (IsGenNgram4IndexStale(hist, need)) {
        gen_ngram4_index_.Clear();
    }
    const std::size_t target_indexed = hist.size() - (2u * kGram + need) + 1u;
    UpdateGenNgram4Index(hist, target_indexed, need);
    if (gen_ngram4_index_.slots.empty()) {
        return false;
    }
    const TokenId* pat = hist.data() + (hist.size() - kGram);
    std::size_t slot = static_cast<std::size_t>(HashNgramTokens(pat, kGram)) & gen_ngram4_index_.mask;
    while (true) {
        const uint32_t entry = gen_ngram4_index_.slots[slot];
        if (entry == 0u) {
            return false;
        }
        const std::size_t pos = static_cast<std::size_t>(entry - 1u);
        if (std::equal(pat, pat + kGram, hist.data() + pos)) {
            out->insert(out->end(), hist.begin() + static_cast<std::ptrdiff_t>(pos + kGram),
                        hist.begin() + static_cast<std::ptrdiff_t>(pos + kGram + need));
            return true;
        }
        slot = (slot + 1u) & gen_ngram4_index_.mask;
    }
}

void Mtp3Speculator::EnsurePldPromptIndex(const std::vector<TokenId>& prompt, std::size_t min_g, std::size_t max_g,
                                          std::size_t need)
{
    const TokenId head = prompt.empty() ? 0 : prompt.front();
    const TokenId tail = prompt.empty() ? 0 : prompt.back();
    if (!pld_tables_.empty() && pld_prompt_ptr_ == prompt.data() && pld_prompt_size_ == prompt.size() &&
        pld_prompt_need_ == need && pld_prompt_head_ == head && pld_prompt_tail_ == tail) {
        return;
    }
    ClearPldPromptIndex();
    pld_prompt_ptr_ = prompt.data();
    pld_prompt_size_ = prompt.size();
    pld_prompt_need_ = need;
    pld_prompt_head_ = head;
    pld_prompt_tail_ = tail;

    for (std::size_t g = max_g; g >= min_g; --g) {
        if (prompt.size() <= g + need) {
            continue;
        }
        const std::size_t limit = prompt.size() - g - need;
        std::size_t cap = 64;
        while (cap < limit * 2u) {
            cap <<= 1u;
        }
        PldGramTable tbl;
        tbl.gram = g;
        tbl.mask = cap - 1u;
        tbl.slots.assign(cap, 0u);
        for (std::size_t pos = 0; pos < limit; ++pos) {
            InsertPldGramSlot(prompt, g, pos, tbl.mask, tbl.slots);
        }
        pld_tables_.push_back(std::move(tbl));
    }
}

bool Mtp3Speculator::LookupPldPromptIndex(const std::vector<TokenId>& prompt, const std::vector<TokenId>& gen,
                                          const PldGramTable& tbl, std::size_t need, std::vector<TokenId>* out) const
{
    const std::size_t g = tbl.gram;
    const std::size_t total = prompt.size() + gen.size();
    if (tbl.slots.empty() || prompt.size() <= g + need || total < g) {
        return false;
    }
    std::array<TokenId, 8> suffix{};
    for (std::size_t k = 0; k < g; ++k) {
        const std::size_t idx = total - g + k;
        suffix[k] = (idx < prompt.size()) ? prompt[idx] : gen[idx - prompt.size()];
    }
    std::size_t slot = static_cast<std::size_t>(HashNgramTokens(suffix.data(), g)) & tbl.mask;
    while (true) {
        const uint32_t entry = tbl.slots[slot];
        if (entry == 0u) {
            return false;
        }
        const std::size_t pos = static_cast<std::size_t>(entry - 1u);
        if (std::equal(suffix.data(), suffix.data() + g, prompt.data() + pos)) {
            out->insert(out->end(), prompt.begin() + static_cast<std::ptrdiff_t>(pos + g),
                        prompt.begin() + static_cast<std::ptrdiff_t>(pos + g + need));
            return true;
        }
        slot = (slot + 1u) & tbl.mask;
    }
}

bool Mtp3Speculator::TryPromptLookupDraft(const Mtp3StepInput& input, std::size_t draft_steps,
                                          std::vector<TokenId>* verify_tokens)
{
    if (!cfg_.enable_pld || draft_steps == 0 || !input.prompt_ids || !input.generated_ids ||
        input.generated_ids->empty()) {
        return false;
    }
    if (cfg_.enable_stride_draft && cfg_.logit_eps == 0.0f &&
        MatchStridedHistory(*input.generated_ids, draft_steps, model_cfg_.vocab_size, verify_tokens)) {
        return true;
    }
    if (LookupGenHistoryNgram4(*input.generated_ids, draft_steps, verify_tokens)) {
        return true;
    }
    const std::size_t min_g = static_cast<std::size_t>(std::max(2, cfg_.pld_min_gram));
    const std::size_t max_g = std::max<std::size_t>(4, min_g);
    if (input.prompt_ids->size() >= 1024) {
        EnsurePldPromptIndex(*input.prompt_ids, min_g, max_g, draft_steps);
        for (const auto& tbl : pld_tables_) {
            if (LookupPldPromptIndex(*input.prompt_ids, *input.generated_ids, tbl, draft_steps, verify_tokens)) {
                return true;
            }
        }
        return false;
    }
    for (std::size_t g = max_g; g >= min_g; --g) {
        if (MatchPromptSuffixNgram(*input.prompt_ids, *input.generated_ids, g, draft_steps, verify_tokens)) {
            return true;
        }
    }
    return false;
}

Status Mtp3Speculator::RunDraftWithTailSave(const Mtp3StepInput& input, std::size_t draft_steps,
                                            std::vector<TokenId>* verify_tokens, Mtp3DraftRolloutResult* rollout)
{
    rollout->draft_steps = draft_steps;
    const bool prof = HostProfileEnabled();
    const int64_t t0 = prof ? NowUs() : 0;
    const bool tail_unaliased_s3 = use_draft_s3_ && d_s3_tail_out_ && draft_tail_buf_ &&
                                   d_s3_tail_out_.get() != draft_tail_buf_.get();
    const bool has_tail = !tail_unaliased_s3 && draft_tail_buf_->GetData() &&
                          saved_draft_tail_.size() == draft_tail_buf_->GetSize();
    if (has_tail) {
        static_cast<void>(CopyBytes(saved_draft_tail_.data(), saved_draft_tail_.size(), draft_tail_buf_->GetData(),
                                    saved_draft_tail_.size()));
    }
    const int64_t t1 = prof ? NowUs() : 0;
    Status st = RunDraftRollout(input, verify_tokens, rollout);
    if (!st.ok()) {
        return st;
    }
    const int64_t t2 = prof ? NowUs() : 0;
    if (has_tail) {
        static_cast<void>(CopyBytes(draft_tail_buf_->GetData(), draft_tail_buf_->GetSize(), saved_draft_tail_.data(),
                                    saved_draft_tail_.size()));
        if (draft_tail_nop_) {
            draft_tail_buf_->SetCacheStatus(0u);
            draft_tail_nop_ = false;
        }
    }
    if (prof) {
        hp_.d_tail_us += (t1 - t0) + (NowUs() - t2);
    }
    return Status::SUCCESS;
}

Status Mtp3Speculator::Step(const Mtp3StepInput& input, Mtp3StepResult* out)
{
    if (!loaded_ || !out || !input.text_embedding || input.embed_path != EmbeddingPath::Embedding ||
        input.abs_start == 0) {
        return Status::INVALID_STATE;
    }

    const std::size_t draft_steps = static_cast<std::size_t>(cfg_.draft_steps);
    std::vector<TokenId> verify_tokens = {input.last_token};
    verify_tokens.reserve(1 + draft_steps);
    Mtp3DraftRolloutResult rollout;
    Status st = Status::SUCCESS;

    if (TryPromptLookupDraft(input, draft_steps, &verify_tokens)) {
        ++total_pld_hits_;
    } else {
        st = RunDraftWithTailSave(input, draft_steps, &verify_tokens, &rollout);
        if (!st.ok()) {
            return st;
        }
    }

    return VerifyAndCommitStep(input, verify_tokens, rollout, out);
}

void Mtp3Speculator::RecordVerifyHostProfile(int64_t commit_t0, int64_t commit_t1, int64_t commit_t2)
{
    if (!HostProfileEnabled()) {
        return;
    }
    const auto& rp = verify_exec_.LastRawProfile();
    hp_.v_fwd_pre_us += rp.pre_us;
    hp_.v_fwd_run_us += rp.run_us;
    hp_.v_fwd_sout_us += rp.sync_out_us;
    hp_.v_fwd_post_us += rp.post_run_us;
    hp_.c_rb_us += (commit_t1 - commit_t0);
    hp_.c_ple_qsa_us += (commit_t2 - commit_t1);
}

Status Mtp3Speculator::RunVerifyForwardWithPldIndex(const Mtp3StepInput& input)
{
    Status st = verify_exec_.ForwardRawAsync();
    if (!st.ok()) {
        return st;
    }
    if (cfg_.enable_pld && cfg_.draft_steps > 0 && input.prompt_ids != nullptr && input.prompt_ids->size() >= 1024u &&
        pld_tables_.empty()) {
        const std::size_t min_g = static_cast<std::size_t>(std::max(2, cfg_.pld_min_gram));
        const std::size_t max_g = std::max<std::size_t>(4u, min_g);
        EnsurePldPromptIndex(*input.prompt_ids, min_g, max_g, static_cast<std::size_t>(cfg_.draft_steps));
    }
    return verify_exec_.WaitRawAsync();
}

Status Mtp3Speculator::EvaluateAndClampVerifyStep(const Mtp3StepInput& input, const std::vector<TokenId>& verify_tokens,
                                                  std::size_t* accepted_out, TokenId* next_tok_out) const
{
    const auto v_logits = verify_exec_.Logits();
    if (!v_logits || !v_logits->GetData()) {
        return Status::FAILURE;
    }
    TokenId next_tok = 0;
    std::size_t accepted = IsGreedySampling(input.sampling_params) ?
                               EvaluateVerifyLogits(v_logits, verify_tokens, &next_tok) :
                               EvaluateSampledVerifyLogits(v_logits, verify_tokens, input, &next_tok);
    if (accepted == 0) {
        return Status::FAILURE;
    }
    if (input.max_accept > 0 && accepted > input.max_accept) {
        accepted = input.max_accept;
        next_tok = verify_tokens[accepted];
    }
    accepted = ClampAcceptedAtStopToken(verify_tokens, accepted, input.stop_token_ids, input.eos_token_id, &next_tok);
    accepted = ClampAcceptedWithCallback(verify_tokens, accepted, &next_tok, input.clamp_accepted_fn);
    *accepted_out = accepted;
    *next_tok_out = next_tok;
    return Status::SUCCESS;
}

Status Mtp3Speculator::VerifyAndCommitStep(const Mtp3StepInput& input, const std::vector<TokenId>& verify_tokens,
                                           const Mtp3DraftRolloutResult& rollout, Mtp3StepResult* out)
{
    if (need_state_bridge_) {
        CopyStatePoolSlot(verify_state_pool_.get(), state_pool_.get(), 0, 0, verify_rows_);
        need_state_bridge_ = false;
    }
    const bool draft_inputs_ready = rollout.verify_draft_inputs_prepared &&
                                    rollout.verify_prepared_live == verify_tokens.size();
    const VerifyPrefetchState prefetch{rollout.prefetched_ple_rows, rollout.prefetched_ple_tail,
                                       rollout.prefetched_emb_rows, draft_inputs_ready};
    const int64_t prep_t0 = NowUs();
    Status st = PrepareVerifyInputs(input, verify_tokens, prefetch);
    const int64_t verify_t0 = NowUs();
    total_prep_ms_ += UsToMs(verify_t0 - prep_t0);
    if (st.ok()) {
        st = RunVerifyForwardWithPldIndex(input);
    }
    if (!st.ok()) {
        return st;
    }
    MarkDraftBanksNopIfNeeded();
    const int64_t eval_t0 = NowUs();
    std::size_t accepted = 0;
    TokenId next_tok = 0;
    st = EvaluateAndClampVerifyStep(input, verify_tokens, &accepted, &next_tok);
    if (!st.ok()) {
        return st;
    }
    const int64_t commit_t0 = NowUs();
    total_eval_ms_ += UsToMs(commit_t0 - eval_t0);
    st = kv_pool_->RollbackTo(input.kv_slot, input.abs_start + accepted);
    const int64_t commit_t1 = HostProfileEnabled() ? NowUs() : 0;
    if (st.ok()) {
        st = CommitVerifyStates(accepted, input.ple_table, verify_tokens);
    }
    const int64_t commit_t2 = NowUs();
    total_commit_ms_ += UsToMs(commit_t2 - commit_t0);
    RecordVerifyHostProfile(commit_t0, commit_t1, commit_t2);
    if (!st.ok()) {
        return st;
    }
    RecordStepOutcome(verify_tokens, accepted, next_tok, {rollout.draft_ms, UsToMs(eval_t0 - verify_t0)}, out);
    return Status::SUCCESS;
}

Status Mtp3Speculator::SelectSingleFallbackToken(const Mtp3StepInput& input,
                                                 const std::shared_ptr<ITensorBuffer>& v_logits,
                                                 TokenId* next_token_out) const
{
    if (v_logits->GetTensorDesc().dataType == DataType::INT32 || verify_exec_.IsMegakernelVerify()) {
        if (cfg_.logit_eps > 0.0f) {
            CANN_LLM_LOGW("mtp3.verify: INT32 argmax verify output is incompatible with logit_eps=%.4f (> 0); "
                          "rejecting fallback step",
                          cfg_.logit_eps);
            return Status::INVALID_ARGUMENT;
        }
        if (v_logits->GetSize() < sizeof(int32_t)) {
            CANN_LLM_LOGE("mtp3.verify: INT32 argmax verify buffer too small (%zu B)", v_logits->GetSize());
            return Status::FAILURE;
        }
        *next_token_out = ReadInt32VerifyToken(*v_logits, 0, model_cfg_.vocab_size);
        return Status::SUCCESS;
    }
    if (IsGreedySampling(input.sampling_params)) {
        *next_token_out = ArgmaxRow(v_logits, 0);
        return Status::SUCCESS;
    }
    Sampler::RandomState local_rng;
    Sampler::RandomState& rng = input.sampling_random != nullptr ? *input.sampling_random : local_rng;
    std::vector<TokenId> seen_tokens;
    if (input.generated_ids != nullptr && !input.generated_ids->empty()) {
        seen_tokens = *input.generated_ids;
    }
    const VerifySampleContext sample_ctx{&input.sampling_params, &seen_tokens, &rng};
    return SampleVerifyLogitsRow(v_logits, 0, sample_ctx, next_token_out);
}

Status Mtp3Speculator::StepSingleFallback(const Mtp3StepInput& input, TokenId* next_token_out)
{
    if (!loaded_ || next_token_out == nullptr || input.text_embedding == nullptr ||
        input.embed_path != EmbeddingPath::Embedding || input.abs_start == 0) {
        return Status::INVALID_STATE;
    }
    // Bridge state_pool_ -> verify_state_pool_ before running verify_exec_ when verify_rows > 4 (ENG-15).
    if (need_state_bridge_) {
        CopyStatePoolSlot(verify_state_pool_.get(), state_pool_.get(), 0, 0, verify_rows_);
        need_state_bridge_ = false;
    }
    const std::vector<TokenId> one_tok = {input.last_token};
    Status st = PrepareVerifyInputs(input, one_tok, VerifyPrefetchState{});
    if (!st.ok()) {
        return st;
    }
    st = verify_exec_.ForwardRaw();
    if (!st.ok()) {
        return st;
    }
    MarkDraftBanksNopIfNeeded();
    const auto v_logits = verify_exec_.Logits();
    if (!v_logits || !v_logits->GetData()) {
        return Status::FAILURE;
    }
    st = SelectSingleFallbackToken(input, v_logits, next_token_out);
    if (!st.ok()) {
        return st;
    }
    st = kv_pool_->RollbackTo(input.kv_slot, input.abs_start + 1);
    if (!st.ok()) {
        return st;
    }
    return CommitVerifyStates(1, input.ple_table, one_tok);
}

std::size_t Mtp3Speculator::ClampAcceptedAtStopToken(const std::vector<TokenId>& verify_tokens, std::size_t accepted,
                                                     const std::vector<TokenId>* stop_token_ids, int eos_token_id,
                                                     TokenId* next_tok)
{
    if (accepted <= 1u || verify_tokens.size() < accepted) {
        return accepted;
    }
    // Emitted sequence is [verify_tokens[1], ..., verify_tokens[accepted - 1], *next_tok].
    // Stop at the earliest stop/EOS token so KV TotalWritten and GDN/QSA/PLE state commit
    // stop right before that token instead of advancing 1..3 speculative tokens past EOS.
    for (std::size_t j = 0; j + 1 < accepted; ++j) {
        const TokenId tok = verify_tokens[j + 1];
        if (IsStopOrEosToken(tok, stop_token_ids, eos_token_id)) {
            if (next_tok != nullptr) {
                *next_tok = tok;
            }
            return j + 1;
        }
    }
    return accepted;
}

std::size_t Mtp3Speculator::ClampAcceptedWithCallback(
    const std::vector<TokenId>& verify_tokens, std::size_t accepted, TokenId* next_tok,
    const std::function<std::size_t(const TokenId*, std::size_t)>& clamp_fn)
{
    if (accepted <= 1u || !clamp_fn || next_tok == nullptr || verify_tokens.size() < accepted) {
        return accepted;
    }
    std::vector<TokenId> cand;
    cand.reserve(accepted);
    cand.insert(cand.end(), verify_tokens.begin() + 1, verify_tokens.begin() + static_cast<std::ptrdiff_t>(accepted));
    cand.push_back(*next_tok);
    const std::size_t clamped = clamp_fn(cand.data(), cand.size());
    if (clamped >= 1u && clamped < accepted) {
        *next_tok = cand[clamped - 1u];
        return clamped;
    }
    return accepted;
}

void Mtp3Speculator::SyncCommittedSlotZero()
{
    if (!loaded_ || !state_pool_) {
        return;
    }
    if (verify_state_pool_ && verify_state_pool_ != state_pool_) {
        if (!need_state_bridge_) {
            CopyStatePoolSlot(state_pool_.get(), verify_state_pool_.get(), committed_slot_, verify_rows_, 0);
            need_state_bridge_ = true;
        }
        committed_slot_ = 0;
        return;
    }
    if (committed_slot_ == 0) {
        return;
    }
    for (int layer : state_pool_->LinearLayerIds()) {
        for (auto t : {state_pool_->ConvTensor(layer), state_pool_->RTensor(layer)}) {
            if (!t || !t->GetData()) {
                continue;
            }
            const auto& dims = t->GetTensorDesc().dims;
            const std::size_t slot_count = ResolveBankSlotCount(dims, verify_rows_, committed_slot_);
            if (slot_count == 0u || t->GetSize() % slot_count != 0u) {
                continue;
            }
            const std::size_t lane_bytes = t->GetSize() / slot_count;
            const std::size_t src_off = static_cast<std::size_t>(committed_slot_) * lane_bytes;
            if (t->GetCacheStatus() != 0u) {
                static_cast<void>(hiai::InvalidateTensorRangeForCpuRead(t, src_off, lane_bytes));
            }
            auto* base = static_cast<uint8_t*>(t->GetData());
            static_cast<void>(CopyBytes(base, lane_bytes, base + src_off, lane_bytes));
            t->SetCacheStatus(0u);
        }
    }
    committed_slot_ = 0;
    verify_ckpt_dst_zeroed_ = false;
    draft_res_out_nop_ = false;
    verify_exec_.InvalidateCacheStatusTracking();
    draft_exec_.InvalidateCacheStatusTracking();
}

void Mtp3Speculator::LogSummary() const
{
    if (total_steps_ == 0 || total_steps_ == last_logged_steps_) {
        return;
    }
    last_logged_steps_ = total_steps_;
    const double avg_tau = static_cast<double>(total_accepted_) / static_cast<double>(total_steps_);
    const double avg_draft = total_draft_ms_ / static_cast<double>(total_steps_);
    const double avg_verify = total_verify_ms_ / static_cast<double>(total_steps_);
    const double avg_prep = total_prep_ms_ / static_cast<double>(total_steps_);
    const double avg_eval = total_eval_ms_ / static_cast<double>(total_steps_);
    const double avg_commit = total_commit_ms_ / static_cast<double>(total_steps_);
    CANN_LLM_LOGI("perf.mtp3.summary: steps=%zu accepted=%zu drafted=%zu tau=%.3f pld_hits=%zu "
                  "avg_draft_%d=%.3f ms avg_verify_s%zu=%.3f ms avg_prep=%.3f ms avg_eval=%.3f ms avg_commit=%.3f ms",
                  total_steps_, total_accepted_, total_drafted_, avg_tau, total_pld_hits_, cfg_.draft_steps, avg_draft,
                  verify_rows_, avg_verify, avg_prep, avg_eval, avg_commit);
    if (HostProfileEnabled()) {
        const double inv = 1.0 / (1000.0 * static_cast<double>(total_steps_));
        CANN_LLM_LOGI("perf.mtp3.host_profile(ms/step): draft[tail=%.3f res=%.3f ple_q=%.3f emb=%.3f rot=%.3f pre=%.3f "
                      "run=%.3f sout=%.3f post=%.3f argmax=%.3f] prep[ple_b=%.3f emb=%.3f d_in=%.3f ple_f=%.3f] "
                      "verify[pre=%.3f run=%.3f sout=%.3f post=%.3f] commit[rb=%.3f states=%.3f]",
                      hp_.d_tail_us * inv, hp_.d_res_us * inv, hp_.d_ple_q_us * inv, hp_.d_emb_us * inv,
                      hp_.d_rot_us * inv, hp_.d_fwd_pre_us * inv, hp_.d_fwd_run_us * inv, hp_.d_fwd_sout_us * inv,
                      hp_.d_fwd_post_us * inv, hp_.d_argmax_us * inv, hp_.p_ple_begin_us * inv, hp_.p_emb_us * inv,
                      hp_.p_draft_in_us * inv, hp_.p_ple_fin_us * inv, hp_.v_fwd_pre_us * inv, hp_.v_fwd_run_us * inv,
                      hp_.v_fwd_sout_us * inv, hp_.v_fwd_post_us * inv, hp_.c_rb_us * inv, hp_.c_ple_qsa_us * inv);
    }
}

} // namespace cann_local_lm::engine
