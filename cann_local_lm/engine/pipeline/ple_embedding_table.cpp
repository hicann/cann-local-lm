// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "pipeline/ple_embedding_table.h"

#include "infra/env_utils.h"
#include "infra/log.h"
#include "securec.h"
#include "utils/data_type_utils.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace cann_local_lm::engine {
namespace {

bool FileExistsNonEmpty(const std::string& path)
{
#if defined(_WIN32)
    static_cast<void>(path);
    return false;
#else
    struct stat st_p {};
    return !path.empty() && ::stat(path.c_str(), &st_p) == 0 && st_p.st_size > 0;
#endif
}

bool SkipJsonColonAndSpace(const std::string& json, const char* key, std::size_t* pos_out)
{
    const std::string pat = std::string("\"") + key + "\"";
    std::size_t pos = json.find(pat);
    if (pos == std::string::npos) {
        return false;
    }
    pos = json.find(':', pos + pat.size());
    if (pos == std::string::npos) {
        return false;
    }
    ++pos;
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' || json[pos] == '\r')) {
        ++pos;
    }
    *pos_out = pos;
    return true;
}

bool ParseStringField(const std::string& json, const char* key, std::string* out)
{
    std::size_t pos = 0;
    if (!SkipJsonColonAndSpace(json, key, &pos) || pos >= json.size() || json[pos] != '"') {
        return false;
    }
    ++pos;
    const std::size_t end = json.find('"', pos);
    if (end == std::string::npos) {
        return false;
    }
    *out = json.substr(pos, end - pos);
    return true;
}

bool ParseUint64Field(const std::string& json, const char* key, uint64_t* out)
{
    std::size_t pos = 0;
    if (!SkipJsonColonAndSpace(json, key, &pos)) {
        return false;
    }
    char* endp = nullptr;
    *out = std::strtoull(json.c_str() + pos, &endp, 10);
    return endp != json.c_str() + pos;
}

bool ParseDoubleField(const std::string& json, const char* key, double* out)
{
    std::size_t pos = 0;
    if (!SkipJsonColonAndSpace(json, key, &pos)) {
        return false;
    }
    char* endp = nullptr;
    *out = std::strtod(json.c_str() + pos, &endp);
    return endp != json.c_str() + pos;
}

bool ParseUint64Array(const std::string& json, const char* key, uint64_t* out, std::size_t count)
{
    const std::string pat = std::string("\"") + key + "\"";
    std::size_t pos = json.find(pat);
    if (pos == std::string::npos) {
        return false;
    }
    pos = json.find('[', pos + pat.size());
    if (pos == std::string::npos) {
        return false;
    }
    ++pos;
    for (std::size_t i = 0; i < count; ++i) {
        while (pos < json.size() && (json[pos] < '0' || json[pos] > '9')) {
            ++pos;
        }
        if (pos >= json.size()) {
            return false;
        }
        char* endp = nullptr;
        out[i] = std::strtoull(json.c_str() + pos, &endp, 10);
        if (endp == json.c_str() + pos) {
            return false;
        }
        pos = static_cast<std::size_t>(endp - json.c_str());
    }
    return true;
}

bool ParseUint32Vector(const std::string& json, const char* key, std::vector<uint32_t>* out)
{
    out->clear();
    const std::string pat = std::string("\"") + key + "\"";
    std::size_t pos = json.find(pat);
    if (pos == std::string::npos) {
        return false;
    }
    pos = json.find('[', pos + pat.size());
    if (pos == std::string::npos) {
        return false;
    }
    const std::size_t end_bracket = json.find(']', pos + 1);
    if (end_bracket == std::string::npos) {
        return false;
    }
    ++pos;
    while (pos < end_bracket) {
        while (pos < end_bracket && (json[pos] < '0' || json[pos] > '9')) {
            ++pos;
        }
        if (pos >= end_bracket) {
            break;
        }
        char* endp = nullptr;
        const uint64_t val = std::strtoull(json.c_str() + pos, &endp, 10);
        if (endp == json.c_str() + pos) {
            return false;
        }
        out->push_back(static_cast<uint32_t>(val));
        pos = static_cast<std::size_t>(endp - json.c_str());
    }
    return !out->empty();
}

constexpr uint16_t Fp8E4M3ToFp16Bits(uint8_t b) noexcept
{
    const uint32_t bits = static_cast<uint32_t>(b);
    const uint32_t sign = (bits & 0x80u) << 8u;
    const uint32_t exp = (bits >> 3u) & 0x0Fu;
    const uint32_t mant = bits & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) {
            return static_cast<uint16_t>(sign);
        }
        uint32_t e16 = 9u;
        uint32_t m = mant;
        while ((m & 0x08u) == 0u) {
            m <<= 1u;
            --e16;
        }
        return static_cast<uint16_t>(sign | (e16 << 10u) | ((m & 0x07u) << 7u));
    }
    if (exp == 15u && mant == 7u) {
        return static_cast<uint16_t>(sign | 0x7E00u);
    }
    return static_cast<uint16_t>(sign | ((exp + 8u) << 10u) | (mant << 7u));
}

void DecodeInt8ScaleRow(const uint8_t* row_buf, std::size_t row_width, uint16_t* dst) noexcept
{
    uint16_t scale_bits = 0;
    static_cast<void>(memcpy_s(&scale_bits, sizeof(scale_bits), row_buf + row_width, sizeof(scale_bits)));
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    __fp16 scale_h;
    static_cast<void>(memcpy_s(&scale_h, sizeof(scale_h), &scale_bits, sizeof(scale_bits)));
    const float scale = static_cast<float>(scale_h);
    // Byte buffer contains signed int8 weights packed before the trailing FP16 scale.
    const auto* q = reinterpret_cast<const int8_t*>(row_buf);
    const float32x4_t vscale = vdupq_n_f32(scale);
    std::size_t j = 0;
    for (; j + 16 <= row_width; j += 16) {
        const int8x16_t v8 = vld1q_s8(q + j);
        const int16x8_t v16_lo = vmovl_s8(vget_low_s8(v8));
        const int16x8_t v16_hi = vmovl_s8(vget_high_s8(v8));
        const float16x4_t h0 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16_lo))), vscale));
        const float16x4_t h1 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(v16_lo))), vscale));
        const float16x4_t h2 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16_hi))), vscale));
        const float16x4_t h3 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(v16_hi))), vscale));
        vst1q_u16(dst + j, vreinterpretq_u16_f16(vcombine_f16(h0, h1)));
        vst1q_u16(dst + j + 8, vreinterpretq_u16_f16(vcombine_f16(h2, h3)));
    }
    for (; j < row_width; ++j) {
        dst[j] = static_cast<uint16_t>(FloatToHalfBits(static_cast<float>(q[j]) * scale));
    }
#elif defined(__aarch64__) || defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 scale_h;
    static_cast<void>(memcpy_s(&scale_h, sizeof(scale_h), &scale_bits, sizeof(scale_bits)));
    const float scale = static_cast<float>(scale_h);
    // Output uint16_t buffer stores IEEE FP16 bit patterns matching __fp16.
    auto* out_h = reinterpret_cast<__fp16*>(dst);
    // Byte buffer contains signed int8 weights packed before the trailing FP16 scale.
    const auto* q = reinterpret_cast<const int8_t*>(row_buf);
    for (std::size_t j = 0; j < row_width; ++j) {
        out_h[j] = static_cast<__fp16>(static_cast<float>(q[j]) * scale);
    }
#else
    const float scale = HalfBitsToFloat(scale_bits);
    // Byte buffer contains signed int8 weights packed before the trailing FP16 scale.
    const auto* q = reinterpret_cast<const int8_t*>(row_buf);
    for (std::size_t j = 0; j < row_width; ++j) {
        dst[j] = FloatToHalfBits(static_cast<float>(q[j]) * scale);
    }
#endif
}

uint64_t QueryPleMemAvailableBytes() noexcept
{
#if defined(__linux__) || defined(__OHOS__)
    std::ifstream meminfo("/proc/meminfo");
    std::string key;
    uint64_t value_kb = 0;
    std::string unit;
    while (meminfo >> key >> value_kb >> unit) {
        if (key == "MemAvailable:") {
            return value_kb * 1024ULL;
        }
    }
#endif
    return std::numeric_limits<uint64_t>::max();
}

bool AllowPlePrefetchStaging(std::size_t needed_bytes) noexcept
{
    constexpr std::size_t kLargeStagingThreshold = std::size_t{4u} * 1024u * 1024u;
    if (needed_bytes < kLargeStagingThreshold) {
        return true;
    }
    uint64_t min_avail_mb = 2048u;
    if (const char* env = GetEnvWithFallback("CANN_LM_PREFETCH_STAGING_MIN_AVAIL_MB",
                                             "CANN_LLM_PREFETCH_STAGING_MIN_AVAIL_MB");
        env != nullptr && env[0] != '\0') {
        char* endp = nullptr;
        const unsigned long long parsed = std::strtoull(env, &endp, 10);
        if (endp != env && *endp == '\0') {
            min_avail_mb = static_cast<uint64_t>(parsed);
        }
    }
    if (min_avail_mb == 0u) {
        return true;
    }
    constexpr uint64_t kMiB = uint64_t{1024} * uint64_t{1024};
    return QueryPleMemAvailableBytes() >= min_avail_mb * kMiB;
}

std::size_t ResolvePleWorkers(std::size_t max_workers) noexcept
{
    if (const char* wenv = GetEnvWithFallback("CANN_LM_PLE_WORKERS", "CANN_LLM_PLE_WORKERS");
        wenv != nullptr && wenv[0] != '\0') {
        char* endp = nullptr;
        const long parsed_w = std::strtol(wenv, &endp, 10);
        if (endp != wenv && parsed_w > 0) {
            return std::min<std::size_t>(max_workers, static_cast<std::size_t>(parsed_w));
        }
    }
    return max_workers;
}

} // namespace

struct PleMetaParsed {
    std::string content;
    std::string meta_format;
    bool has_format = false;
    uint64_t meta_row_bytes = 0;
    bool has_row_bytes = false;
    uint64_t meta_row_width = 0;
    bool has_row_width = false;
    uint64_t meta_rows = 0;
    bool has_meta_rows = false;
};

PleEmbeddingTable::~PleEmbeddingTable() { Close(); }

std::string PleEmbeddingTable::ResolvePleDir() const
{
    if (const char* env_dir = GetEnvWithFallback("CANN_LM_PLE_DIR", "CANN_LLM_PLE_DIR");
        env_dir != nullptr && env_dir[0] != '\0') {
        return env_dir;
    }
    if (!model_dir_.empty()) {
        if (FileExistsNonEmpty(model_dir_ + "/ple_meta.json")) {
            return model_dir_;
        }
        if (FileExistsNonEmpty(model_dir_ + "/ple/ple_meta.json")) {
            return model_dir_ + "/ple";
        }
    }
    return {};
}

Status PleEmbeddingTable::LoadPleMetaFields(const std::string& meta_path, PleMetaParsed* parsed)
{
    std::ifstream mf(meta_path);
    if (!mf) {
        CANN_LLM_LOGE("ple.table: failed to open %s", meta_path.c_str());
        return Status::FAILURE;
    }
    std::stringstream ss;
    ss << mf.rdbuf();
    parsed->content = ss.str();

    std::vector<uint32_t> parsed_offsets;
    std::vector<uint32_t> parsed_vocab;
    if (!ParseUint64Field(parsed->content, "eos_token_id", &eos_u64_) ||
        !ParseUint64Array(parsed->content, "layer_multipliers", multipliers_.data(), multipliers_.size()) ||
        !ParseUint32Vector(parsed->content, "ngram_heads_offsets", &parsed_offsets) ||
        !ParseUint32Vector(parsed->content, "ngram_heads_vocab_sizes", &parsed_vocab) || parsed_offsets.empty() ||
        parsed_offsets.size() != parsed_vocab.size()) {
        CANN_LLM_LOGE("ple.table: failed to parse %s", meta_path.c_str());
        return Status::INVALID_ARGUMENT;
    }
    ple_heads_ = parsed_offsets.size();
    head_offsets_ = std::move(parsed_offsets);
    head_vocab_ = std::move(parsed_vocab);
    eos_ = static_cast<uint32_t>(eos_u64_);

    parsed->has_format = ParseStringField(parsed->content, "format", &parsed->meta_format);
    parsed->has_row_bytes = ParseUint64Field(parsed->content, "row_bytes", &parsed->meta_row_bytes);
    parsed->has_row_width = ParseUint64Field(parsed->content, "row_width", &parsed->meta_row_width) ||
                            ParseUint64Field(parsed->content, "head_dim", &parsed->meta_row_width);
    parsed->has_meta_rows = ParseUint64Field(parsed->content, "rows", &parsed->meta_rows);
    return Status::SUCCESS;
}

Status PleEmbeddingTable::ResolveExplicitPleFormat(const std::string& meta_path, const PleMetaParsed& parsed)
{
    if (parsed.meta_format == "int8_scale") {
        format_ = PleFormat::kInt8Scale;
        if (!parsed.has_row_width && parsed.has_row_bytes && parsed.meta_row_bytes > sizeof(uint16_t)) {
            ple_row_width_ = static_cast<std::size_t>(parsed.meta_row_bytes - sizeof(uint16_t));
        }
        row_bytes_ = ple_row_width_ + sizeof(uint16_t);
        return Status::SUCCESS;
    }
    if (parsed.meta_format == "fp8_e4m3fn" || parsed.meta_format == "fp8") {
        format_ = PleFormat::kFp8E4M3Fn;
        if (!parsed.has_row_width && parsed.has_row_bytes && parsed.meta_row_bytes > 0) {
            ple_row_width_ = static_cast<std::size_t>(parsed.meta_row_bytes);
        }
        row_bytes_ = ple_row_width_;
        return Status::SUCCESS;
    }
    CANN_LLM_LOGE("ple.table: unsupported format='%s' in %s", parsed.meta_format.c_str(), meta_path.c_str());
    return Status::INVALID_ARGUMENT;
}

Status PleEmbeddingTable::ResolveFormatAndBinPath(const std::string& dir, const std::string& meta_path,
                                                  const PleMetaParsed& parsed, std::string* bin_path)
{
    const std::string fp8_path = dir + "/ple_fp8.bin";
    const std::string int8_path = dir + "/ple.bin";
    const bool has_fp8_file = FileExistsNonEmpty(fp8_path);
    const bool has_int8_file = FileExistsNonEmpty(int8_path);
    ple_row_width_ = (parsed.has_row_width && parsed.meta_row_width > 0) ?
                         static_cast<std::size_t>(parsed.meta_row_width) :
                         kDefaultPleRowWidth;

    if (parsed.has_format) {
        const Status fmt_st = ResolveExplicitPleFormat(meta_path, parsed);
        if (!fmt_st.ok()) {
            return fmt_st;
        }
    } else if (parsed.has_row_bytes) {
        if (parsed.meta_row_bytes == ple_row_width_ + sizeof(uint16_t)) {
            format_ = PleFormat::kInt8Scale;
            row_bytes_ = ple_row_width_ + sizeof(uint16_t);
        } else if (parsed.meta_row_bytes == ple_row_width_) {
            format_ = PleFormat::kFp8E4M3Fn;
            row_bytes_ = ple_row_width_;
        } else {
            CANN_LLM_LOGE("ple.table: unsupported row_bytes=%llu in %s",
                          static_cast<unsigned long long>(parsed.meta_row_bytes), meta_path.c_str());
            return Status::INVALID_ARGUMENT;
        }
    } else if (has_int8_file) {
        format_ = PleFormat::kInt8Scale;
        row_bytes_ = ple_row_width_ + sizeof(uint16_t);
    } else if (has_fp8_file) {
        format_ = PleFormat::kFp8E4M3Fn;
        row_bytes_ = ple_row_width_;
    } else {
        CANN_LLM_LOGE("ple.table: neither %s nor %s exists", int8_path.c_str(), fp8_path.c_str());
        return Status::FAILURE;
    }
    if (parsed.has_row_bytes && parsed.meta_row_bytes != row_bytes_) {
        CANN_LLM_LOGE("ple.table: row_bytes=%llu in %s mismatches format %s (expected %zu)",
                      static_cast<unsigned long long>(parsed.meta_row_bytes), meta_path.c_str(),
                      format_ == PleFormat::kInt8Scale ? "int8_scale" : "fp8_e4m3fn", row_bytes_);
        return Status::INVALID_ARGUMENT;
    }
    *bin_path = (format_ == PleFormat::kInt8Scale) ? (has_int8_file ? int8_path : fp8_path) :
                                                     (has_fp8_file ? fp8_path : int8_path);
    return Status::SUCCESS;
}

Status PleEmbeddingTable::ValidateScaleAndHeads(const std::string& meta_path, const std::string& content,
                                                uint64_t* max_rows_out)
{
    double parsed_scale = 1.0;
    if (ParseDoubleField(content, "weight_scale", &parsed_scale)) {
        if (!std::isfinite(parsed_scale) || parsed_scale <= 0.0 || !std::isfinite(static_cast<float>(parsed_scale)) ||
            static_cast<float>(parsed_scale) <= 0.0f) {
            CANN_LLM_LOGE("ple.table: invalid weight_scale=%.8g in %s", parsed_scale, meta_path.c_str());
            return Status::INVALID_ARGUMENT;
        }
        fp8_weight_scale_ = static_cast<float>(parsed_scale);
    } else {
        fp8_weight_scale_ = 1.0f;
    }
    uint64_t max_rows = 0;
    for (std::size_t h = 0; h < ple_heads_; ++h) {
        if (head_vocab_[h] == 0) {
            CANN_LLM_LOGE("ple.table: zero head_vocab at head %zu", h);
            return Status::INVALID_ARGUMENT;
        }
        const uint64_t end = static_cast<uint64_t>(head_offsets_[h]) + static_cast<uint64_t>(head_vocab_[h]);
        if (end > max_rows) {
            max_rows = end;
        }
    }
    *max_rows_out = max_rows;
    return Status::SUCCESS;
}

Status PleEmbeddingTable::OpenAndValidateTableFile(const std::string& bin_path, const PleMetaParsed& parsed,
                                                   uint64_t max_rows)
{
#if defined(_WIN32)
    static_cast<void>(bin_path);
    static_cast<void>(parsed);
    static_cast<void>(max_rows);
    return Status::FAILURE;
#else
    fd_ = ::open(bin_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) {
        CANN_LLM_LOGE("ple.table: failed to open %s (errno=%d)", bin_path.c_str(), errno);
        return Status::FAILURE;
    }
#if defined(POSIX_FADV_RANDOM)
    static_cast<void>(::posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM));
#endif
    struct stat st {};
    if (::fstat(fd_, &st) != 0 || st.st_size <= 0) {
        CANN_LLM_LOGE("ple.table: fstat failed on %s", bin_path.c_str());
        Close();
        return Status::FAILURE;
    }
    file_bytes_ = static_cast<uint64_t>(st.st_size);
    const uint64_t computed_rows = file_bytes_ / static_cast<uint64_t>(row_bytes_);
    total_rows_ = static_cast<uint32_t>(
        parsed.has_meta_rows && parsed.meta_rows > 0 && parsed.meta_rows < computed_rows ? parsed.meta_rows :
                                                                                           computed_rows);
    if (parsed.has_meta_rows && computed_rows < parsed.meta_rows) {
        CANN_LLM_LOGE("ple.table: %s truncated (computed_rows=%llu < meta_rows=%llu, row_bytes=%zu)", bin_path.c_str(),
                      static_cast<unsigned long long>(computed_rows), static_cast<unsigned long long>(parsed.meta_rows),
                      row_bytes_);
        Close();
        return Status::INVALID_ARGUMENT;
    }
    if (total_rows_ < max_rows) {
        CANN_LLM_LOGE("ple.table: %s too small (rows=%u < max=%llu, row_bytes=%zu)", bin_path.c_str(), total_rows_,
                      static_cast<unsigned long long>(max_rows), row_bytes_);
        Close();
        return Status::INVALID_ARGUMENT;
    }
    return Status::SUCCESS;
#endif
}

void PleEmbeddingTable::InitFp8Lut() noexcept
{
    if (format_ != PleFormat::kFp8E4M3Fn) {
        return;
    }
    for (std::size_t i = 0; i < 256; ++i) {
        const uint16_t raw_h = Fp8E4M3ToFp16Bits(static_cast<uint8_t>(i));
        if ((raw_h & 0x7FFFu) > 0x7C00u || fp8_weight_scale_ == 1.0f) {
            fp8_lut_[i] = raw_h;
        } else {
            fp8_lut_[i] = FloatToHalfBits(HalfBitsToFloat(raw_h) * fp8_weight_scale_);
        }
    }
}

Status PleEmbeddingTable::Init()
{
    if (loaded_) {
        return Status::SUCCESS;
    }
#if defined(_WIN32)
    CANN_LLM_LOGW("ple.table: Windows host build does not support POSIX pread PLE table");
    return Status::FAILURE;
#else
    const std::string dir = ResolvePleDir();
    if (dir.empty()) {
        CANN_LLM_LOGE("ple.table: CANN_LM_PLE_DIR is not set and no sibling ple_meta.json found");
        return Status::INVALID_ARGUMENT;
    }
    const std::string meta_path = dir + "/ple_meta.json";
    PleMetaParsed parsed;
    Status st = LoadPleMetaFields(meta_path, &parsed);
    std::string bin_path;
    if (st.ok()) {
        st = ResolveFormatAndBinPath(dir, meta_path, parsed, &bin_path);
    }
    uint64_t max_rows = 0;
    if (st.ok()) {
        st = ValidateScaleAndHeads(meta_path, parsed.content, &max_rows);
    }
    if (st.ok()) {
        st = OpenAndValidateTableFile(bin_path, parsed, max_rows);
    }
    if (!st.ok()) {
        return st;
    }
    InitFp8Lut();
    tail_ = {eos_, eos_};
    InitHeadCache();
    dispatch_workers_ = ResolvePleWorkers(POOL_WORKERS);
    const char* ph = std::getenv("CANN_LLM_PROFILE_HOST");
    profile_host_ = (ph != nullptr && ph[0] == '1');
    cache_hits_.store(0, std::memory_order_relaxed);
    cache_misses_.store(0, std::memory_order_relaxed);
    loaded_ = true;
    CANN_LLM_LOGI("ple.table: initialized pread table %s (fmt=%s, heads=%zu, row_width=%zu, weight_scale=%.8g, "
                  "row_bytes=%zu, bytes=%llu, rows=%u, eos=%u, head_cache=%zux%zu, workers=%zu)",
                  bin_path.c_str(), format_ == PleFormat::kInt8Scale ? "int8_scale" : "fp8_e4m3fn", ple_heads_,
                  ple_row_width_, static_cast<double>(fp8_weight_scale_), row_bytes_,
                  static_cast<unsigned long long>(file_bytes_), total_rows_, eos_, ple_heads_, head_cache_slots_,
                  dispatch_workers_);
    return Status::SUCCESS;
#endif
}

void PleEmbeddingTable::AdviseDropPageCache() noexcept
{
#if (defined(__linux__) || defined(__OHOS__)) && defined(POSIX_FADV_DONTNEED)
    if (fd_ >= 0) {
        static_cast<void>(::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED));
    }
#endif
}

void PleEmbeddingTable::Reset() noexcept
{
    CancelPrefetch();
    tail_ = {eos_, eos_};
    AdviseDropPageCache();
}

std::array<uint32_t, 2> PleEmbeddingTable::ComputeAdvancedTail(std::array<uint32_t, 2> tail, const TokenId* ids,
                                                               std::size_t count) const noexcept
{
    if (!ids) {
        return tail;
    }
    for (std::size_t i = 0; i < count; ++i) {
        const uint32_t tok = static_cast<uint32_t>(ids[i]);
        tail = {tok == eos_ ? eos_ : tail[1], tok};
    }
    return tail;
}

void PleEmbeddingTable::AdvanceTail(const TokenId* ids, std::size_t count) noexcept
{
    tail_ = ComputeAdvancedTail(tail_, ids, count);
}

void PleEmbeddingTable::EnsureAsyncWorkerStarted()
{
    std::lock_guard<std::mutex> lk(async_mu_);
    if (async_row_thread_.joinable()) {
        return;
    }
    async_stop_ = false;
    async_row_thread_ = std::thread([this]() { AsyncRowWorkerLoop(); });
}

void PleEmbeddingTable::StopAsyncWorker() noexcept
{
    {
        std::lock_guard<std::mutex> lk(async_mu_);
        async_stop_ = true;
    }
    async_cv_.notify_all();
    if (async_row_thread_.joinable()) {
        async_row_thread_.join();
    }
    std::lock_guard<std::mutex> lk(async_mu_);
    async_queue_.clear();
    async_pending_ = 0;
    async_pending_atomic_.store(0, std::memory_order_release);
    async_ok_ = true;
}

bool PleEmbeddingTable::ExecuteAsyncRowJob(const AsyncRowJob& job) noexcept
{
    if (ple_heads_ >= kSmallHeadsDirectMinHeads && job.count > 0 && job.count <= MAX_ASYNC_ROW_BATCH) {
        return DispatchSmallHeadsDirect(
            {job.start_row, job.ids.data(), job.count, job.tail_before, job.dst_base, nullptr});
    }
    async_worker_lookups_.clear();
    if (async_worker_lookups_.capacity() < job.count * ple_heads_) {
        async_worker_lookups_.reserve(job.count * ple_heads_);
    }
    async_misses_.clear();
    if (async_misses_.capacity() < job.count * ple_heads_) {
        async_misses_.reserve(job.count * ple_heads_);
    }
    const bool probe_cache = !head_cache_rows_.empty();
    std::array<uint32_t, 2> cur_tail = job.tail_before;
    for (std::size_t r = 0; r < job.count; ++r) {
        const uint32_t tok = static_cast<uint32_t>(job.ids[r]);
        const uint64_t bigram = (static_cast<uint64_t>(tok) * multipliers_[0]) ^
                                (static_cast<uint64_t>(cur_tail[1]) * multipliers_[1]);
        const uint64_t trigram = bigram ^ (static_cast<uint64_t>(cur_tail[0]) * multipliers_[2]);
        for (std::size_t h = 0; h < ple_heads_; ++h) {
            const int64_t mod = static_cast<int64_t>(head_vocab_[h]);
            const int64_t mixed = static_cast<int64_t>(h < (ple_heads_ / 2) ? bigram : trigram);
            const int64_t res = mixed % mod;
            const uint32_t row = head_offsets_[h] + static_cast<uint32_t>(res < 0 ? res + mod : res);
            if (row >= total_rows_) {
                return false;
            }
            const uint32_t dst_offset = static_cast<uint32_t>(((job.start_row + r) * ple_heads_ + h) * ple_row_width_);
            if (probe_cache && LookupHeadCache(dst_offset, row, true, job.dst_base + dst_offset)) {
                continue;
            }
            async_misses_.push_back({row, dst_offset});
        }
        cur_tail = {tok == eos_ ? eos_ : cur_tail[1], tok};
    }
    if (async_misses_.empty()) {
        return true;
    }
    if (async_misses_.size() > 1) {
        std::sort(async_misses_.begin(), async_misses_.end(),
                  [](const Lookup& a, const Lookup& b) { return a.row < b.row; });
    }
    return DispatchPool(async_misses_, job.dst_base, /*skip_cache_lookup=*/probe_cache);
}

void PleEmbeddingTable::AsyncRowWorkerLoop()
{
    for (;;) {
        AsyncRowJob job;
        {
            std::unique_lock<std::mutex> lk(async_mu_);
            async_cv_.wait(lk, [this]() { return async_stop_ || !async_queue_.empty(); });
            if (async_stop_ && async_queue_.empty()) {
                return;
            }
            job = async_queue_.front();
            async_queue_.pop_front();
        }
        const bool ok = ExecuteAsyncRowJob(job);
        std::lock_guard<std::mutex> lk(async_mu_);
        if (!ok) {
            async_ok_ = false;
        }
        --async_pending_;
        async_pending_atomic_.store(async_pending_, std::memory_order_release);
        if (async_pending_ == 0) {
            async_done_cv_.notify_all();
        }
    }
}

void PleEmbeddingTable::QueueSmallAsyncRowJob(std::size_t start_row, const TokenId* ids, std::size_t count,
                                              std::array<uint32_t, 2>* tail_inout, uint16_t* dst_base)
{
    EnsureAsyncWorkerStarted();
    AsyncRowJob job;
    job.start_row = start_row;
    job.count = count;
    job.tail_before = *tail_inout;
    job.dst_base = dst_base;
    for (std::size_t r = 0; r < count; ++r) {
        job.ids[r] = ids[r];
        const uint32_t tok = static_cast<uint32_t>(ids[r]);
        *tail_inout = {tok == eos_ ? eos_ : (*tail_inout)[1], tok};
    }
    {
        std::lock_guard<std::mutex> lk(async_mu_);
        ++async_pending_;
        async_pending_atomic_.store(async_pending_, std::memory_order_release);
        async_queue_.push_back(job);
    }
    async_cv_.notify_one();
}

bool PleEmbeddingTable::StartAsyncRows(std::size_t start_row, const TokenId* ids, std::size_t count,
                                       std::array<uint32_t, 2>* tail_inout, uint16_t* dst_base)
{
    if (!loaded_ && !Init().ok()) {
        return false;
    }
    if (!dst_base || !tail_inout || !ids || count == 0) {
        return false;
    }
    // Cancel/wait any in-flight prefill prefetch so it cannot race the worker pool or shared tensors (ENG-17).
    CancelPrefetchOnly();
    if (count <= MAX_ASYNC_ROW_BATCH) {
        QueueSmallAsyncRowJob(start_row, ids, count, tail_inout, dst_base);
        return true;
    }
    if (!WaitAsyncRow()) {
        return false;
    }
    async_row_lookups_.clear();
    async_row_lookups_.reserve(count * ple_heads_);
    for (std::size_t r = 0; r < count; ++r) {
        const uint32_t tok = static_cast<uint32_t>(ids[r]);
        const uint64_t bigram = (static_cast<uint64_t>(tok) * multipliers_[0]) ^
                                (static_cast<uint64_t>((*tail_inout)[1]) * multipliers_[1]);
        const uint64_t trigram = bigram ^ (static_cast<uint64_t>((*tail_inout)[0]) * multipliers_[2]);
        for (std::size_t h = 0; h < ple_heads_; ++h) {
            const int64_t mod = static_cast<int64_t>(head_vocab_[h]);
            const int64_t mixed = static_cast<int64_t>(h < (ple_heads_ / 2) ? bigram : trigram);
            const int64_t res = mixed % mod;
            const uint32_t row = head_offsets_[h] + static_cast<uint32_t>(res < 0 ? res + mod : res);
            if (row >= total_rows_) {
                return false;
            }
            async_row_lookups_.push_back(
                {row, static_cast<uint32_t>(((start_row + r) * ple_heads_ + h) * ple_row_width_)});
        }
        *tail_inout = {tok == eos_ ? eos_ : (*tail_inout)[1], tok};
    }
    std::sort(async_row_lookups_.begin(), async_row_lookups_.end(),
              [](const Lookup& a, const Lookup& b) { return a.row < b.row; });
    async_row_future_ = std::async(std::launch::async,
                                   [this, dst_base]() { return DispatchPool(async_row_lookups_, dst_base); });
    return true;
}

bool PleEmbeddingTable::StartAsyncSingleRow(std::size_t row_idx, TokenId id, std::array<uint32_t, 2>* tail_inout,
                                            uint16_t* dst_base)
{
    return StartAsyncRows(row_idx, &id, 1, tail_inout, dst_base);
}

bool PleEmbeddingTable::WaitAsyncRow()
{
    bool worker_ok = true;
    if (async_pending_atomic_.load(std::memory_order_acquire) != 0 || !async_ok_) {
        std::unique_lock<std::mutex> lk(async_mu_);
        async_done_cv_.wait(lk, [this]() { return async_pending_ == 0; });
        worker_ok = async_ok_;
        async_ok_ = true;
    }
    bool future_ok = true;
    if (async_row_future_.valid()) {
        future_ok = async_row_future_.get();
    }
    return worker_ok && future_ok;
}

bool PleEmbeddingTable::CollectRowCacheMisses(const SmallHeadsDirectArgs& args, bool probe_cache,
                                              std::vector<Lookup>* misses) const noexcept
{
    misses->clear();
    const std::size_t total_lookups = args.count * ple_heads_;
    if (misses->capacity() < total_lookups) {
        misses->reserve(total_lookups);
    }
    std::array<uint32_t, 2> cur_tail = args.tail_before;
    for (std::size_t r = 0; r < args.count; ++r) {
        const uint32_t tok = static_cast<uint32_t>(args.ids[r]);
        const uint64_t bigram = (static_cast<uint64_t>(tok) * multipliers_[0]) ^
                                (static_cast<uint64_t>(cur_tail[1]) * multipliers_[1]);
        const uint64_t trigram = bigram ^ (static_cast<uint64_t>(cur_tail[0]) * multipliers_[2]);
        for (std::size_t h = 0; h < ple_heads_; ++h) {
            const int64_t mod = static_cast<int64_t>(head_vocab_[h]);
            const int64_t mixed = static_cast<int64_t>(h < (ple_heads_ / 2) ? bigram : trigram);
            const int64_t res = mixed % mod;
            const uint32_t row = head_offsets_[h] + static_cast<uint32_t>(res < 0 ? res + mod : res);
            if (row >= total_rows_) {
                return false;
            }
            const uint32_t dst_offset = static_cast<uint32_t>(((args.start_row + r) * ple_heads_ + h) * ple_row_width_);
            if (probe_cache && LookupHeadCache(dst_offset, row, true, args.dst_base + dst_offset)) {
                continue;
            }
            misses->push_back({row, dst_offset});
        }
        cur_tail = {tok == eos_ ? eos_ : cur_tail[1], tok};
    }
    if (args.tail_after_out != nullptr) {
        *args.tail_after_out = cur_tail;
    }
    return true;
}

Status PleEmbeddingTable::FillRowsDirect(std::size_t start_row, const TokenId* ids, std::size_t count,
                                         std::array<uint32_t, 2>* tail_inout, uint16_t* dst_base)
{
    if (!loaded_) {
        Status st = Init();
        if (!st.ok()) {
            return st;
        }
    }
    if (dst_base == nullptr || tail_inout == nullptr || ids == nullptr || count == 0) {
        return Status::INVALID_ARGUMENT;
    }
    CancelPrefetchOnly();
    if (!WaitAsyncRow()) {
        return Status::FAILURE;
    }
    const SmallHeadsDirectArgs req{start_row, ids, count, *tail_inout, dst_base, tail_inout};
    if (ple_heads_ >= kSmallHeadsDirectMinHeads && count <= MAX_ASYNC_ROW_BATCH) {
        return DispatchSmallHeadsDirect(req) ? Status::SUCCESS : Status::FAILURE;
    }
    const bool probe_cache = !head_cache_rows_.empty();
    if (!CollectRowCacheMisses(req, probe_cache, &direct_misses_)) {
        return Status::FAILURE;
    }
    if (direct_misses_.empty()) {
        return Status::SUCCESS;
    }
    if (direct_misses_.size() > 1) {
        std::sort(direct_misses_.begin(), direct_misses_.end(),
                  [](const Lookup& a, const Lookup& b) { return a.row < b.row; });
    }
    return DispatchPool(direct_misses_, dst_base, /*skip_cache_lookup=*/probe_cache) ? Status::SUCCESS :
                                                                                       Status::FAILURE;
}

Status PleEmbeddingTable::FillSingleRowSync(std::size_t row_idx, TokenId id, std::array<uint32_t, 2>* tail_inout,
                                            uint16_t* dst_base)
{
    if (!loaded_) {
        Status st = Init();
        if (!st.ok()) {
            return st;
        }
    }
    if (!dst_base || !tail_inout) {
        return Status::FAILURE;
    }
    if (ple_heads_ >= kSmallHeadsDirectMinHeads) {
        return FillRowsDirect(row_idx, &id, 1, tail_inout, dst_base);
    }
    CancelPrefetchOnly();
    if (!WaitAsyncRow()) {
        return Status::FAILURE;
    }
    lookups_scratch_.clear();
    lookups_scratch_.reserve(ple_heads_);
    const uint32_t tok = static_cast<uint32_t>(id);
    const uint64_t bigram = (static_cast<uint64_t>(tok) * multipliers_[0]) ^
                            (static_cast<uint64_t>((*tail_inout)[1]) * multipliers_[1]);
    const uint64_t trigram = bigram ^ (static_cast<uint64_t>((*tail_inout)[0]) * multipliers_[2]);
    for (std::size_t h = 0; h < ple_heads_; ++h) {
        const int64_t mod = static_cast<int64_t>(head_vocab_[h]);
        const int64_t mixed = static_cast<int64_t>(h < (ple_heads_ / 2) ? bigram : trigram);
        const int64_t res = mixed % mod;
        const uint32_t row = head_offsets_[h] + static_cast<uint32_t>(res < 0 ? res + mod : res);
        if (row >= total_rows_) {
            return Status::FAILURE;
        }
        lookups_scratch_.push_back({row, static_cast<uint32_t>((row_idx * ple_heads_ + h) * ple_row_width_)});
    }
    *tail_inout = {tok == eos_ ? eos_ : (*tail_inout)[1], tok};
    std::sort(lookups_scratch_.begin(), lookups_scratch_.end(),
              [](const Lookup& a, const Lookup& b) { return a.row < b.row; });
    return DispatchPool(lookups_scratch_, dst_base) ? Status::SUCCESS : Status::FAILURE;
}

bool PleEmbeddingTable::TryConsumePrefetch(const TokenId* ids, std::size_t live_count,
                                           const std::shared_ptr<ITensorBuffer>& tensor, bool* used_out)
{
    *used_out = false;
    std::lock_guard<std::mutex> lk(prefetch_mu_);
    if (!HasPrefetchLocked()) {
        return true;
    }
    const bool pf_ok = WaitPrefetchLocked();
    const uint16_t* pf_src = prefetch_direct_dst_ ? prefetch_direct_dst_ : prefetch_out_.data();
    const std::size_t ple_hidden = PleHidden();
    auto* out_u16 = static_cast<uint16_t*>(tensor->GetData());
    if (pf_ok && prefetch_start_tail_ == tail_ && prefetch_ids_.size() == live_count &&
        (live_count == 0 || std::memcmp(prefetch_ids_.data(), ids, live_count * sizeof(TokenId)) == 0)) {
        const std::size_t bytes = live_count * ple_hidden * sizeof(uint16_t);
        if (bytes != 0 && pf_src != out_u16 && !ParallelCopyBytes(out_u16, tensor->GetSize(), pf_src, bytes)) {
            prefetch_direct_tensor_.reset();
            prefetch_direct_dst_ = nullptr;
            prefetch_valid_ = false;
            return false;
        }
        // Commit tail_ ONLY after prefetch succeeds and is consumed (ENG-16).
        tail_ = prefetch_end_tail_;
        *used_out = true;
    }
    prefetch_direct_tensor_.reset();
    prefetch_direct_dst_ = nullptr;
    prefetch_valid_ = false;
    return true;
}

bool PleEmbeddingTable::ExecuteBatchLookups(const TokenId* ids, std::size_t live_count, uint16_t* out_u16)
{
    if (live_count >= kByHeadBatchThreshold && ple_heads_ > 0) {
        if (!ComputeLookupsByHead(ids, live_count, &lookups_scratch_)) {
            return false;
        }
        const bool use_head_cache = (live_count <= kHeadCacheMaxBatch);
        if (!DispatchPoolByHead(&lookups_scratch_, live_count, out_u16, use_head_cache)) {
            CANN_LLM_LOGE("ple.table: pread failed during FillPleEmbedding");
            return false;
        }
        return true;
    }
    if (!ComputeLookups(ids, live_count, &lookups_scratch_)) {
        return false;
    }
    if (lookups_scratch_.size() > 1) {
        std::sort(lookups_scratch_.begin(), lookups_scratch_.end(),
                  [](const Lookup& a, const Lookup& b) { return a.row < b.row; });
    }
    if (!DispatchPool(lookups_scratch_, out_u16)) {
        CANN_LLM_LOGE("ple.table: pread failed during FillPleEmbedding");
        return false;
    }
    return true;
}

Status PleEmbeddingTable::FinishPleFillTailAndPrefetch(uint16_t* out_u16, std::size_t live_count,
                                                       std::size_t graph_rows, const PleFillOptions& opts)
{
    const std::size_t ple_hidden = PleHidden();
    if (opts.zero_pad_tail && live_count < graph_rows) {
        const std::size_t pad_bytes = (graph_rows - live_count) * ple_hidden * sizeof(uint16_t);
        if (memset_s(out_u16 + live_count * ple_hidden, pad_bytes, 0, pad_bytes) != EOK) {
            return Status::FAILURE;
        }
    }
#if (defined(__linux__) || defined(__OHOS__)) && defined(POSIX_FADV_DONTNEED)
    // Release one-shot prefill PLE pages from OS page cache after large chunks to prevent
    // multi-GiB page-cache bloat and kswapd direct-reclaim stalls on 16K-256K prefill->decode
    // transitions, without disturbing decode locality on small batches.
    constexpr std::size_t kPrefillFadviseDontNeedMinTokens = 512u;
    if (live_count >= kPrefillFadviseDontNeedMinTokens && fd_ >= 0) {
        static_cast<void>(::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED));
    }
#endif
    if (opts.next_ids != nullptr && opts.next_live_count > 0) {
        StartPrefetch(opts.next_ids, opts.next_live_count, opts.next_direct_tensor);
    } else {
        std::lock_guard<std::mutex> lk(prefetch_mu_);
        if (!prefetch_valid_ && !prefetch_out_.empty()) {
            std::vector<uint16_t>().swap(prefetch_out_);
            std::vector<Lookup>().swap(prefetch_lookups_);
        }
    }
    return Status::SUCCESS;
}

Status PleEmbeddingTable::FillPleEmbedding(const TokenId* ids, std::size_t live_count,
                                           const std::shared_ptr<ITensorBuffer>& tensor, const PleFillOptions& opts)
{
    if (!loaded_) {
        Status st = Init();
        if (!st.ok()) {
            return st;
        }
    }
    if (!tensor || tensor->GetData() == nullptr || ids == nullptr) {
        return Status::INVALID_ARGUMENT;
    }
    const std::size_t ple_hidden = PleHidden();
    if (ple_hidden == 0) {
        return Status::INVALID_STATE;
    }
    const std::size_t total_elems = tensor->GetSize() / sizeof(uint16_t);
    const std::size_t graph_rows = total_elems / ple_hidden;
    if (live_count > graph_rows || total_elems < graph_rows * ple_hidden) {
        CANN_LLM_LOGE("ple.table: live_count=%zu exceeds ple_embedding rows=%zu", live_count, graph_rows);
        return Status::INVALID_ARGUMENT;
    }
    if (!WaitAsyncRow()) {
        return Status::FAILURE;
    }
    auto* out_u16 = static_cast<uint16_t*>(tensor->GetData());
    bool used_prefetch = false;
    if (!TryConsumePrefetch(ids, live_count, tensor, &used_prefetch)) {
        return Status::FAILURE;
    }
    if (!used_prefetch && !ExecuteBatchLookups(ids, live_count, out_u16)) {
        return Status::FAILURE;
    }
    return FinishPleFillTailAndPrefetch(out_u16, live_count, graph_rows, opts);
}

void PleEmbeddingTable::Close() noexcept
{
    CancelPrefetch();
    StopAsyncWorker();
    StopPool();
    if (profile_host_) {
        const uint64_t hits = cache_hits_.load(std::memory_order_relaxed);
        const uint64_t misses = cache_misses_.load(std::memory_order_relaxed);
        const uint64_t total = hits + misses;
        const double rate = total > 0 ? (100.0 * static_cast<double>(hits) / static_cast<double>(total)) : 0.0;
        CANN_LLM_LOGI("ple.cache.profile: slots_per_head=%zu hits=%llu misses=%llu rate=%.1f%%", head_cache_slots_,
                      static_cast<unsigned long long>(hits), static_cast<unsigned long long>(misses), rate);
    }
#if !defined(_WIN32)
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    loaded_ = false;
}

bool PleEmbeddingTable::ComputeLookups(const TokenId* ids, std::size_t live_count, std::vector<Lookup>* out) noexcept
{
    const auto start_tail = tail_;
    if (!ComputeLookupsWithTail(ids, live_count, start_tail, out)) {
        return false;
    }
    AdvanceTail(ids, live_count);
    return true;
}

bool PleEmbeddingTable::ComputeLookupsWithTail(const TokenId* ids, std::size_t live_count, std::array<uint32_t, 2> tail,
                                               std::vector<Lookup>* out) const noexcept
{
    out->clear();
    if (out->capacity() < live_count * ple_heads_) {
        out->reserve(live_count * ple_heads_);
    }
    for (std::size_t t = 0; t < live_count; ++t) {
        const uint32_t tok = static_cast<uint32_t>(ids[t]);
        const uint64_t bigram = (static_cast<uint64_t>(tok) * multipliers_[0]) ^
                                (static_cast<uint64_t>(tail[1]) * multipliers_[1]);
        const uint64_t trigram = bigram ^ (static_cast<uint64_t>(tail[0]) * multipliers_[2]);
        for (std::size_t h = 0; h < ple_heads_; ++h) {
            const int64_t mod = static_cast<int64_t>(head_vocab_[h]);
            const int64_t mixed = static_cast<int64_t>(h < (ple_heads_ / 2) ? bigram : trigram);
            const int64_t res = mixed % mod;
            const uint32_t row = head_offsets_[h] + static_cast<uint32_t>(res < 0 ? res + mod : res);
            if (row >= total_rows_) {
                CANN_LLM_LOGE("ple.table: row %u out of range [0, %u)", row, total_rows_);
                return false;
            }
            out->push_back({row, static_cast<uint32_t>((t * ple_heads_ + h) * ple_row_width_)});
        }
        tail = {tok == eos_ ? eos_ : tail[1], tok};
    }
    return true;
}

bool PleEmbeddingTable::ComputeLookupsByHeadWithTail(const TokenId* ids, std::size_t live_count,
                                                     std::array<uint32_t, 2> tail,
                                                     std::vector<Lookup>* out) const noexcept
{
    out->resize(live_count * ple_heads_);
    Lookup* dst = out->data();
    for (std::size_t t = 0; t < live_count; ++t) {
        const uint32_t tok = static_cast<uint32_t>(ids[t]);
        const uint64_t bigram = (static_cast<uint64_t>(tok) * multipliers_[0]) ^
                                (static_cast<uint64_t>(tail[1]) * multipliers_[1]);
        const uint64_t trigram = bigram ^ (static_cast<uint64_t>(tail[0]) * multipliers_[2]);
        for (std::size_t h = 0; h < ple_heads_; ++h) {
            const int64_t mod = static_cast<int64_t>(head_vocab_[h]);
            const int64_t mixed = static_cast<int64_t>(h < (ple_heads_ / 2) ? bigram : trigram);
            const int64_t res = mixed % mod;
            const uint32_t row = head_offsets_[h] + static_cast<uint32_t>(res < 0 ? res + mod : res);
            if (row >= total_rows_) {
                CANN_LLM_LOGE("ple.table: row %u out of range [0, %u)", row, total_rows_);
                return false;
            }
            dst[h * live_count + t] = {row, static_cast<uint32_t>((t * ple_heads_ + h) * ple_row_width_)};
        }
        tail = {tok == eos_ ? eos_ : tail[1], tok};
    }
    return true;
}

bool PleEmbeddingTable::ComputeLookupsByHead(const TokenId* ids, std::size_t live_count,
                                             std::vector<Lookup>* out) noexcept
{
    const auto start_tail = tail_;
    if (!ComputeLookupsByHeadWithTail(ids, live_count, start_tail, out)) {
        return false;
    }
    AdvanceTail(ids, live_count);
    return true;
}

bool PleEmbeddingTable::ParallelCopyBytes(void* dst, std::size_t dst_cap, const void* src, std::size_t bytes)
{
    if (bytes == 0) {
        return true;
    }
    if (!dst || !src || bytes > dst_cap) {
        return false;
    }
    constexpr std::size_t PARALLEL_COPY_THRESHOLD = static_cast<std::size_t>(1024u) * static_cast<std::size_t>(1024u);
    constexpr std::size_t COPY_WORKERS = 4u;
    if (bytes < PARALLEL_COPY_THRESHOLD) {
        return memcpy_s(dst, dst_cap, src, bytes) == EOK;
    }
    auto* d = static_cast<uint8_t*>(dst);
    const auto* s_ptr = static_cast<const uint8_t*>(src);
    std::atomic<bool> ok{true};
    std::array<std::thread, COPY_WORKERS - 1u> workers;
    for (std::size_t w = 1; w < COPY_WORKERS; ++w) {
        const std::size_t b = (bytes * w) / COPY_WORKERS;
        const std::size_t e = (bytes * (w + 1u)) / COPY_WORKERS;
        workers[w - 1u] = std::thread([d, s_ptr, b, e, &ok]() {
            if (e > b && memcpy_s(d + b, e - b, s_ptr + b, e - b) != EOK) {
                ok.store(false, std::memory_order_relaxed);
            }
        });
    }
    const std::size_t e0 = bytes / COPY_WORKERS;
    if (e0 > 0 && memcpy_s(d, e0, s_ptr, e0) != EOK) {
        ok.store(false, std::memory_order_relaxed);
    }
    for (auto& th : workers) {
        if (th.joinable()) {
            th.join();
        }
    }
    return ok.load(std::memory_order_relaxed);
}

bool PleEmbeddingTable::LookupHeadCache(std::size_t dst_offset, uint32_t row, bool lock_cache,
                                        uint16_t* dst) const noexcept
{
    if (head_cache_rows_.empty()) {
        return false;
    }
    const std::size_t head = (dst_offset / ple_row_width_) % ple_heads_;
    const std::size_t slot = static_cast<std::size_t>(row) & head_cache_mask_;
    const std::size_t cache_idx = head * head_cache_slots_ + slot;
    std::unique_lock<std::mutex> lk(head_cache_mu_[head], std::defer_lock);
    if (lock_cache) {
        lk.lock();
    }
    if (head_cache_rows_[cache_idx] != row) {
        return false;
    }
    const uint16_t* cached = head_cache_fp16_.data() + cache_idx * ple_row_width_;
    if (profile_host_) {
        cache_hits_.fetch_add(1, std::memory_order_relaxed);
    }
    if (dst == nullptr || ple_row_width_ == 0u) {
        return false;
    }
    std::copy_n(cached, ple_row_width_, dst);
    return true;
}

bool PleEmbeddingTable::StoreHeadCache(std::size_t dst_offset, uint32_t row, bool lock_cache,
                                       const uint16_t* src) const noexcept
{
    if (head_cache_rows_.empty()) {
        return true;
    }
    const std::size_t head = (dst_offset / ple_row_width_) % ple_heads_;
    const std::size_t slot = static_cast<std::size_t>(row) & head_cache_mask_;
    const std::size_t cache_idx = head * head_cache_slots_ + slot;
    std::unique_lock<std::mutex> lk(head_cache_mu_[head], std::defer_lock);
    if (lock_cache) {
        lk.lock();
    }
    head_cache_rows_[cache_idx] = row;
    uint16_t* cached = head_cache_fp16_.data() + cache_idx * ple_row_width_;
    if (src == nullptr || ple_row_width_ == 0u) {
        return false;
    }
    std::copy_n(src, ple_row_width_, cached);
    return true;
}

bool PleEmbeddingTable::BuildSortedSmallHeadItems(std::size_t h, const SmallHeadsJob& job,
                                                  std::array<Lookup, MAX_ASYNC_ROW_BATCH>* items) const noexcept
{
    const int64_t mod = static_cast<int64_t>(head_vocab_[h]);
    const uint32_t head_off = head_offsets_[h];
    const auto& hashes = (h < (ple_heads_ / 2)) ? job.bigrams : job.trigrams;
    for (std::size_t r = 0; r < job.count; ++r) {
        const int64_t mixed = static_cast<int64_t>(hashes[r]);
        const int64_t res = mixed % mod;
        const uint32_t row = head_off + static_cast<uint32_t>(res < 0 ? res + mod : res);
        if (row >= total_rows_) {
            return false;
        }
        const uint32_t dst_offset = static_cast<uint32_t>(((job.start_row + r) * ple_heads_ + h) * ple_row_width_);
        (*items)[r] = {row, dst_offset};
    }
    // Small inline insertion sort (count <= MAX_ASYNC_ROW_BATCH) for ascending offset & dedup.
    for (std::size_t i = 1; i < job.count; ++i) {
        const Lookup key = (*items)[i];
        std::size_t j = i;
        while (j > 0 && (*items)[j - 1].row > key.row) {
            (*items)[j] = (*items)[j - 1];
            --j;
        }
        (*items)[j] = key;
    }
    return true;
}

bool PleEmbeddingTable::ExecuteSingleSmallHead(const std::array<Lookup, MAX_ASYNC_ROW_BATCH>& head_items,
                                               std::size_t count, uint8_t* row_buf, uint16_t* out_u16) const noexcept
{
    const bool probe_cache = !head_cache_rows_.empty();
    uint32_t prev_row = UINT32_MAX;
    const uint16_t* prev_dst = nullptr;
    for (std::size_t i = 0; i < count; ++i) {
        const uint32_t row = head_items[i].row;
        uint16_t* dst = out_u16 + head_items[i].dst_offset;
        if (prev_dst != nullptr && row == prev_row) {
            std::copy_n(prev_dst, ple_row_width_, dst);
            continue;
        }
        // Workers own strictly disjoint head ranges [h_begin, h_end) and pool_call_mu_ serializes jobs.
        if (probe_cache && LookupHeadCache(head_items[i].dst_offset, row, /*lock_cache=*/false, dst)) {
            prev_row = row;
            prev_dst = dst;
            continue;
        }
        if (profile_host_) {
            cache_misses_.fetch_add(1, std::memory_order_relaxed);
        }
        const uint64_t off = static_cast<uint64_t>(row) * static_cast<uint64_t>(row_bytes_);
        if (!ReadExact(off, row_buf, row_bytes_)) {
            return false;
        }
        DecodeRowToFp16(row_buf, dst);
        if (probe_cache && !StoreHeadCache(head_items[i].dst_offset, row, /*lock_cache=*/false, dst)) {
            return false;
        }
        prev_row = row;
        prev_dst = dst;
    }
    return true;
}

bool PleEmbeddingTable::ExecuteSmallHeadsRange(std::size_t h_begin, std::size_t h_end, const SmallHeadsJob& job,
                                               uint16_t* out_u16) const noexcept
{
    std::array<uint8_t, 512> stack_buf{};
    std::vector<uint8_t> heap_buf;
    uint8_t* row_buf = stack_buf.data();
    if (row_bytes_ > stack_buf.size()) {
        heap_buf.resize(row_bytes_, 0);
        row_buf = heap_buf.data();
    }
    std::array<Lookup, MAX_ASYNC_ROW_BATCH> head_items{};
    for (std::size_t h = h_begin; h < h_end; ++h) {
        if (!BuildSortedSmallHeadItems(h, job, &head_items) ||
            !ExecuteSingleSmallHead(head_items, job.count, row_buf, out_u16)) {
            return false;
        }
    }
    return true;
}

bool PleEmbeddingTable::DispatchSmallHeadsDirect(const SmallHeadsDirectArgs& args)
{
    if (args.ids == nullptr || args.dst_base == nullptr || args.count == 0 || args.count > MAX_ASYNC_ROW_BATCH ||
        ple_heads_ == 0) {
        return false;
    }
    SmallHeadsJob sh_job{};
    sh_job.start_row = args.start_row;
    sh_job.count = args.count;
    std::array<uint32_t, 2> cur_tail = args.tail_before;
    for (std::size_t r = 0; r < args.count; ++r) {
        const uint32_t tok = static_cast<uint32_t>(args.ids[r]);
        const uint64_t bigram = (static_cast<uint64_t>(tok) * multipliers_[0]) ^
                                (static_cast<uint64_t>(cur_tail[1]) * multipliers_[1]);
        const uint64_t trigram = bigram ^ (static_cast<uint64_t>(cur_tail[0]) * multipliers_[2]);
        sh_job.bigrams[r] = bigram;
        sh_job.trigrams[r] = trigram;
        cur_tail = {tok == eos_ ? eos_ : cur_tail[1], tok};
    }
    const std::size_t num_workers = std::min<std::size_t>(dispatch_workers_, ple_heads_);
    PoolJobArgs job{};
    job.mode = PoolMode::kSmallHeadsDirect;
    job.num_workers = num_workers;
    job.out_u16 = args.dst_base;
    job.small_heads = &sh_job;
    const bool ok = RunPoolJob(job);
    if (ok && args.tail_after_out != nullptr) {
        *args.tail_after_out = cur_tail;
    }
    return ok;
}

bool PleEmbeddingTable::ExecuteHeadsRange(const ExecuteHeadsArgs& args) const noexcept
{
    for (std::size_t h = args.h_begin; h < args.h_end; ++h) {
        const std::size_t b = h * args.per_head_count;
        const std::size_t e = b + args.per_head_count;
        if (args.per_head_count > 1) {
            std::sort(args.lookups->begin() + static_cast<std::ptrdiff_t>(b),
                      args.lookups->begin() + static_cast<std::ptrdiff_t>(e),
                      [](const Lookup& a, const Lookup& b_item) { return a.row < b_item.row; });
        }
        ExecuteRangeArgs rargs{*args.lookups, args.out_u16, b, e, args.use_head_cache, false};
        if (args.use_head_cache && !head_cache_rows_.empty()) {
            std::lock_guard<std::mutex> lk(head_cache_mu_[h]);
            if (!ExecuteRange(rargs)) {
                return false;
            }
        } else if (!ExecuteRange(rargs)) {
            return false;
        }
    }
    return true;
}

bool PleEmbeddingTable::ExecuteRange(const ExecuteRangeArgs& args) const noexcept
{
    std::array<uint8_t, 512> stack_buf{};
    std::vector<uint8_t> heap_buf;
    uint8_t* row_buf = stack_buf.data();
    if (row_bytes_ > stack_buf.size()) {
        heap_buf.resize(row_bytes_, 0);
        row_buf = heap_buf.data();
    }
    const bool probe_cache = args.use_head_cache && !head_cache_rows_.empty();
    uint32_t prev_row = UINT32_MAX;
    const uint16_t* prev_dst = nullptr;
    for (std::size_t i = args.begin; i < args.end; ++i) {
        const uint32_t row = args.lookups[i].row;
        uint16_t* dst = args.out_u16 + args.lookups[i].dst_offset;
        if (prev_dst != nullptr && row == prev_row) {
            std::copy_n(prev_dst, ple_row_width_, dst);
            continue;
        }
        if (probe_cache && !args.skip_cache_lookup &&
            LookupHeadCache(args.lookups[i].dst_offset, row, args.lock_head_cache, dst)) {
            prev_row = row;
            prev_dst = dst;
            continue;
        }
        if (profile_host_) {
            cache_misses_.fetch_add(1, std::memory_order_relaxed);
        }
        const uint64_t off = static_cast<uint64_t>(row) * static_cast<uint64_t>(row_bytes_);
        if (!ReadExact(off, row_buf, row_bytes_)) {
            return false;
        }
        DecodeRowToFp16(row_buf, dst);
        if (probe_cache && !StoreHeadCache(args.lookups[i].dst_offset, row, args.lock_head_cache, dst)) {
            return false;
        }
        prev_row = row;
        prev_dst = dst;
    }
    return true;
}

void PleEmbeddingTable::SortHeadsRange(std::vector<Lookup>* lookups, std::size_t per_head_count, std::size_t h_begin,
                                       std::size_t h_end) const noexcept
{
    for (std::size_t h = h_begin; h < h_end; ++h) {
        const std::size_t b = h * per_head_count;
        const std::size_t e = b + per_head_count;
        if (per_head_count > 1) {
            std::sort(lookups->begin() + static_cast<std::ptrdiff_t>(b),
                      lookups->begin() + static_cast<std::ptrdiff_t>(e),
                      [](const Lookup& a, const Lookup& b_item) { return a.row < b_item.row; });
        }
    }
}

bool PleEmbeddingTable::ExecuteDynamicSlices(const std::vector<Lookup>& lookups, const std::vector<LookupSlice>& slices,
                                             uint16_t* out_u16) noexcept
{
    for (;;) {
        if (cur_failed_.load(std::memory_order_relaxed)) {
            return false;
        }
        const std::size_t idx = cur_slice_next_.fetch_add(1, std::memory_order_relaxed);
        if (idx >= slices.size()) {
            return true;
        }
        const LookupSlice s = slices[idx];
        const ExecuteRangeArgs rargs{lookups, out_u16, s.begin, s.end, false, false};
        if (!ExecuteRange(rargs)) {
            cur_failed_.store(true, std::memory_order_relaxed);
            return false;
        }
    }
}

bool PleEmbeddingTable::RunWorkerShare(std::size_t tid, std::size_t nw, const PoolJobArgs& job) noexcept
{
    switch (job.mode) {
        case PoolMode::kFlatRange: {
            const std::size_t b = (job.lookups->size() * tid) / nw;
            const std::size_t e = (job.lookups->size() * (tid + 1)) / nw;
            return ExecuteRange({*job.lookups, job.out_u16, b, e, job.use_head_cache, true, job.skip_cache_lookup});
        }
        case PoolMode::kHeadsSortAndExec: {
            const std::size_t hb = (ple_heads_ * tid) / nw;
            const std::size_t he = (ple_heads_ * (tid + 1)) / nw;
            return ExecuteHeadsRange({job.mut_lookups, job.per_head_count, job.out_u16, hb, he, job.use_head_cache});
        }
        case PoolMode::kHeadsSortOnly: {
            const std::size_t hb = (ple_heads_ * tid) / nw;
            const std::size_t he = (ple_heads_ * (tid + 1)) / nw;
            SortHeadsRange(job.mut_lookups, job.per_head_count, hb, he);
            return true;
        }
        case PoolMode::kDynamicSlices:
            return ExecuteDynamicSlices(*job.lookups, slices_scratch_, job.out_u16);
        case PoolMode::kSmallHeadsDirect: {
            if (!job.small_heads) {
                return false;
            }
            const std::size_t hb = (ple_heads_ * tid) / nw;
            const std::size_t he = (ple_heads_ * (tid + 1)) / nw;
            return ExecuteSmallHeadsRange(hb, he, *job.small_heads, job.out_u16);
        }
        default:
            return false;
    }
}

void PleEmbeddingTable::WorkerThreadLoop(std::size_t tid)
{
    uint64_t seen = 0;
    std::condition_variable& my_cv = (tid < SMALL_POOL_WORKERS) ? pool_cv_ : extra_pool_cv_;
    while (true) {
        PoolJobArgs job;
        {
            std::unique_lock<std::mutex> lk(pool_mu_);
            my_cv.wait(lk, [this, seen, tid] { return pool_stop_ || (job_epoch_ > seen && tid < cur_workers_); });
            if (pool_stop_) {
                return;
            }
            seen = job_epoch_;
            job.mode = cur_mode_;
            job.num_workers = cur_workers_;
            job.lookups = cur_lookups_;
            job.mut_lookups = cur_mut_lookups_;
            job.per_head_count = cur_per_head_count_;
            job.out_u16 = cur_out_;
            job.use_head_cache = cur_use_head_cache_;
            job.skip_cache_lookup = cur_skip_cache_lookup_;
            job.small_heads = cur_small_heads_;
        }
        const bool ok = RunWorkerShare(tid, job.num_workers, job);
        std::lock_guard<std::mutex> lk(pool_mu_);
        if (!ok) {
            cur_ok_ = false;
        }
        --pending_helpers_;
        if (pending_helpers_ == 0) {
            done_cv_.notify_one();
        }
    }
}

void PleEmbeddingTable::EnsurePoolStarted()
{
    if (!pool_threads_.empty()) {
        return;
    }
    pool_stop_ = false;
    const std::size_t max_workers = std::max(dispatch_workers_, std::min<std::size_t>(POOL_WORKERS, ple_heads_));
    for (std::size_t tid = 1; tid < max_workers; ++tid) {
        pool_threads_.emplace_back([this, tid]() { WorkerThreadLoop(tid); });
    }
}

void PleEmbeddingTable::StopPool() noexcept
{
    if (pool_threads_.empty()) {
        return;
    }
    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        pool_stop_ = true;
    }
    pool_cv_.notify_all();
    extra_pool_cv_.notify_all();
    for (auto& t : pool_threads_) {
        if (t.joinable()) {
            t.join();
        }
    }
    pool_threads_.clear();
}

bool PleEmbeddingTable::RunPoolJobLocked(const PoolJobArgs& job)
{
    if (job.num_workers <= 1u) {
        return RunWorkerShare(0, 1, job);
    }
    EnsurePoolStarted();
    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        cur_mode_ = job.mode;
        cur_lookups_ = job.lookups;
        cur_mut_lookups_ = job.mut_lookups;
        cur_per_head_count_ = job.per_head_count;
        cur_out_ = job.out_u16;
        cur_workers_ = job.num_workers;
        cur_use_head_cache_ = job.use_head_cache;
        cur_skip_cache_lookup_ = job.skip_cache_lookup;
        cur_small_heads_ = job.small_heads;
        cur_ok_ = true;
        pending_helpers_ = job.num_workers - 1;
        ++job_epoch_;
    }
    pool_cv_.notify_all();
    if (job.num_workers > SMALL_POOL_WORKERS) {
        extra_pool_cv_.notify_all();
    }
    const bool caller_ok = RunWorkerShare(0, job.num_workers, job);
    std::unique_lock<std::mutex> lk(pool_mu_);
    done_cv_.wait(lk, [this] { return pending_helpers_ == 0; });
    return caller_ok && cur_ok_;
}

bool PleEmbeddingTable::RunPoolJob(const PoolJobArgs& job)
{
    std::lock_guard<std::mutex> call_lk(pool_call_mu_);
    return RunPoolJobLocked(job);
}

bool PleEmbeddingTable::DispatchPoolByHead(std::vector<Lookup>* lookups, std::size_t per_head_count, uint16_t* out_u16,
                                           bool use_head_cache)
{
    if (!lookups || per_head_count == 0 || ple_heads_ == 0) {
        return true;
    }
    std::lock_guard<std::mutex> call_lk(pool_call_mu_);
    const std::size_t head_workers = std::min<std::size_t>(POOL_WORKERS, ple_heads_);
    if (use_head_cache) {
        return RunPoolJobLocked(
            {PoolMode::kHeadsSortAndExec, head_workers, lookups, lookups, per_head_count, out_u16, true});
    }
    static_cast<void>(
        RunPoolJobLocked({PoolMode::kHeadsSortOnly, head_workers, lookups, lookups, per_head_count, out_u16, false}));
    slices_scratch_.clear();
    const std::size_t est_slices = (lookups->size() + kDynamicSliceTarget - 1) / kDynamicSliceTarget + ple_heads_;
    if (slices_scratch_.capacity() < est_slices) {
        slices_scratch_.reserve(est_slices);
    }
    for (std::size_t h = 0; h < ple_heads_; ++h) {
        const std::size_t head_end = (h + 1) * per_head_count;
        std::size_t pos = h * per_head_count;
        while (pos < head_end) {
            std::size_t end = std::min(pos + kDynamicSliceTarget, head_end);
            while (end < head_end && (*lookups)[end].row == (*lookups)[end - 1].row) {
                ++end;
            }
            slices_scratch_.push_back({static_cast<uint32_t>(pos), static_cast<uint32_t>(end)});
            pos = end;
        }
    }
    cur_slice_next_.store(0, std::memory_order_relaxed);
    cur_failed_.store(false, std::memory_order_relaxed);
    const std::size_t exec_workers = std::min<std::size_t>(POOL_WORKERS, slices_scratch_.size());
    return RunPoolJobLocked({PoolMode::kDynamicSlices, exec_workers, lookups, nullptr, 0, out_u16, false});
}

bool PleEmbeddingTable::DispatchPool(const std::vector<Lookup>& lookups, uint16_t* out_u16, bool skip_cache_lookup,
                                     std::size_t max_workers_hint)
{
    const std::size_t n = lookups.size();
    if (n == 0) {
        return true;
    }
    std::lock_guard<std::mutex> call_lk(pool_call_mu_);
    const std::size_t limit = (max_workers_hint > 0) ? std::min(dispatch_workers_, max_workers_hint) :
                                                       dispatch_workers_;
    const std::size_t num_workers = std::min<std::size_t>(limit, n);
    return RunPoolJobLocked(
        {PoolMode::kFlatRange, num_workers, &lookups, nullptr, 0, out_u16, true, skip_cache_lookup});
}

bool PleEmbeddingTable::WaitPrefetchLocked()
{
    if (!prefetch_future_.valid()) {
        return false;
    }
    return prefetch_future_.get();
}

void PleEmbeddingTable::CancelPrefetchOnly() noexcept
{
    std::lock_guard<std::mutex> lk(prefetch_mu_);
    if (prefetch_future_.valid()) {
        try {
            static_cast<void>(prefetch_future_.get());
        } catch (...) {
            // Intentionally ignore async prefetch exceptions during noexcept cancellation cleanup.
        }
    }
    prefetch_direct_tensor_.reset();
    prefetch_direct_dst_ = nullptr;
    prefetch_valid_ = false;
    prefetch_ids_.clear();
    std::vector<uint16_t>().swap(prefetch_out_);
    std::vector<Lookup>().swap(prefetch_lookups_);
}

void PleEmbeddingTable::CancelPrefetch() noexcept
{
    try {
        static_cast<void>(WaitAsyncRow());
    } catch (...) {
        // Intentionally ignore async row wait exceptions during noexcept cancel/reset cleanup.
    }
    CancelPrefetchOnly();
}

uint16_t* PleEmbeddingTable::ResolvePrefetchDstLocked(std::size_t next_live_count,
                                                      const std::shared_ptr<ITensorBuffer>& next_direct_tensor)
{
    const std::size_t needed_bytes = next_live_count * PleHidden() * sizeof(uint16_t);
    if (next_direct_tensor != nullptr && next_direct_tensor->GetData() != nullptr &&
        next_direct_tensor->GetSize() >= needed_bytes) {
        prefetch_direct_tensor_ = next_direct_tensor;
        prefetch_direct_dst_ = static_cast<uint16_t*>(next_direct_tensor->GetData());
        return prefetch_direct_dst_;
    }
    prefetch_direct_tensor_.reset();
    prefetch_direct_dst_ = nullptr;
    if (!AllowPlePrefetchStaging(needed_bytes)) {
        prefetch_valid_ = false;
        prefetch_ids_.clear();
        std::vector<uint16_t>().swap(prefetch_out_);
        std::vector<Lookup>().swap(prefetch_lookups_);
        return nullptr;
    }
    prefetch_out_.resize(next_live_count * PleHidden());
    return prefetch_out_.data();
}

void PleEmbeddingTable::StartPrefetch(const TokenId* next_ids, std::size_t next_live_count,
                                      const std::shared_ptr<ITensorBuffer>& next_direct_tensor)
{
    std::lock_guard<std::mutex> lk(prefetch_mu_);
    if (prefetch_future_.valid()) {
        try {
            static_cast<void>(prefetch_future_.get());
        } catch (...) {
            // Intentionally discard exceptions from the superseded prefetch before starting a new one.
        }
    }
    // Compute end tail locally without mutating tail_; commit tail_ ONLY on TryConsumePrefetch hit (ENG-16).
    const auto start_tail = tail_;
    const auto end_tail = ComputeAdvancedTail(start_tail, next_ids, next_live_count);
    prefetch_start_tail_ = start_tail;
    prefetch_end_tail_ = end_tail;
    prefetch_ids_.assign(next_ids, next_ids + next_live_count);
    uint16_t* dst = ResolvePrefetchDstLocked(next_live_count, next_direct_tensor);
    if (dst == nullptr) {
        return;
    }
    const bool by_head = next_live_count >= kByHeadBatchThreshold && ple_heads_ > 0;
    const bool use_head_cache = (next_live_count <= kHeadCacheMaxBatch);
    prefetch_valid_ = true;
    prefetch_future_ = std::async(
        std::launch::async, [this, by_head, next_live_count, start_tail, dst, use_head_cache]() -> bool {
            if (by_head) {
                if (!ComputeLookupsByHeadWithTail(prefetch_ids_.data(), next_live_count, start_tail,
                                                  &prefetch_lookups_)) {
                    return false;
                }
                return DispatchPoolByHead(&prefetch_lookups_, next_live_count, dst, use_head_cache);
            }
            if (!ComputeLookupsWithTail(prefetch_ids_.data(), next_live_count, start_tail, &prefetch_lookups_)) {
                return false;
            }
            if (prefetch_lookups_.size() > 1) {
                std::sort(prefetch_lookups_.begin(), prefetch_lookups_.end(),
                          [](const Lookup& a, const Lookup& b) { return a.row < b.row; });
            }
            return DispatchPool(prefetch_lookups_, dst);
        });
}

bool PleEmbeddingTable::ReadExact(uint64_t offset, uint8_t* dst, std::size_t len) const noexcept
{
#if defined(_WIN32)
    static_cast<void>(offset);
    static_cast<void>(dst);
    static_cast<void>(len);
    return false;
#else
    std::size_t done = 0;
    while (done < len) {
        const ssize_t r = ::pread(fd_, dst + done, len - done, static_cast<off_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (r == 0) {
            return false;
        }
        done += static_cast<std::size_t>(r);
    }
    return true;
#endif
}

void PleEmbeddingTable::DecodeRowToFp16(const uint8_t* row_buf, uint16_t* dst) const noexcept
{
    if (format_ == PleFormat::kInt8Scale) {
        DecodeInt8ScaleRow(row_buf, ple_row_width_, dst);
        return;
    }
    std::size_t j = 0;
    for (; j + 8 <= ple_row_width_; j += 8) {
        dst[j] = fp8_lut_[row_buf[j]];
        dst[j + 1] = fp8_lut_[row_buf[j + 1]];
        dst[j + 2] = fp8_lut_[row_buf[j + 2]];
        dst[j + 3] = fp8_lut_[row_buf[j + 3]];
        dst[j + 4] = fp8_lut_[row_buf[j + 4]];
        dst[j + 5] = fp8_lut_[row_buf[j + 5]];
        dst[j + 6] = fp8_lut_[row_buf[j + 6]];
        dst[j + 7] = fp8_lut_[row_buf[j + 7]];
    }
    for (; j < ple_row_width_; ++j) {
        dst[j] = fp8_lut_[row_buf[j]];
    }
}

namespace {

bool ParsePleCacheEnvU64(const char* primary, const char* fallback, unsigned long long* out) noexcept
{
    const char* raw = GetEnvWithFallback(primary, fallback);
    if (raw == nullptr || raw[0] == '\0' || out == nullptr) {
        return false;
    }
    char* endp = nullptr;
    const unsigned long long parsed = std::strtoull(raw, &endp, 10);
    if (endp == raw || *endp != '\0') {
        return false;
    }
    *out = parsed;
    return true;
}

} // namespace

void PleEmbeddingTable::InitHeadCache()
{
    auto disable_cache = [this]() {
        head_cache_slots_ = 0;
        head_cache_mask_ = 0;
        head_cache_rows_.clear();
        head_cache_fp16_.clear();
        head_cache_mu_.reset();
    };
    std::size_t slots = DEFAULT_HEAD_CACHE_SLOTS;
    unsigned long long parsed = 0u;
    if (ParsePleCacheEnvU64("CANN_LM_PLE_CACHE_SLOTS", "CANN_LLM_PLE_CACHE_SLOTS", &parsed)) {
        if (parsed == 0u) {
            disable_cache();
            return;
        }
        if (parsed >= 64u && (parsed & (parsed - 1u)) == 0u) {
            slots = static_cast<std::size_t>(parsed);
        }
    }
    std::size_t max_bytes = MAX_HEAD_CACHE_BYTES;
    if (ParsePleCacheEnvU64("CANN_LM_PLE_CACHE_MAX_BYTES", "CANN_LLM_PLE_CACHE_MAX_BYTES", &parsed)) {
        if (parsed == 0u) {
            disable_cache();
            return;
        }
        constexpr unsigned long long kMiB = 1024ULL * 1024ULL;
        const unsigned long long bytes = (parsed < 65536ULL) ? (parsed * kMiB) : parsed;
        const auto size_max = static_cast<unsigned long long>(std::numeric_limits<std::size_t>::max());
        max_bytes = static_cast<std::size_t>(std::min<unsigned long long>(bytes, size_max));
    }
    const std::size_t bytes_per_slot_all_heads = std::max<std::size_t>(1u, ple_heads_) *
                                                 (ple_row_width_ * sizeof(uint16_t) + sizeof(uint32_t));
    while (slots > 256u && slots * bytes_per_slot_all_heads > max_bytes) {
        slots /= 2u;
    }
    head_cache_slots_ = slots;
    head_cache_mask_ = slots - 1u;
    head_cache_rows_.assign(ple_heads_ * head_cache_slots_, UINT32_MAX);
    head_cache_fp16_.assign(ple_heads_ * head_cache_slots_ * ple_row_width_, 0);
    head_cache_mu_ = std::make_unique<std::mutex[]>(ple_heads_);
}

} // namespace cann_local_lm::engine
