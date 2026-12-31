// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// ═══════════════════════════════════════════════════════════════════════════
// TextEmbedding 实现（SR20260828001，DESIGN v0.3）。
// 内部帮手（不出公开头）：
//   detail::ConvertRows/ConvertScales/ConversionSupported —— M-03 纯函数转换
//   detail::MmapTableSource / detail::FlashTableSource —— M-02 表源二态
//   （InMemory=mmap 只读映射 L2 / InFlash=open+pread 直读）
// host 只搬运与值展开，不反量化（D-01）。
// 通用 dtype 工具（fp16 位级转换/dtype 字节数与简名/格式化打印）在
// utils/data_type_utils.h，本模块不再自带。
// ═══════════════════════════════════════════════════════════════════════════
#include "core/component/text_embedding/text_embedding.h"
#include "infra/env_utils.h"
#include "securec.h"

#include "infra/log.h"
#include "utils/data_type_utils.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <new>
#include <string>
#include <future>
#include <thread>
#include <utility>
#include <vector>

namespace cann_local_lm::engine {

namespace detail {

// ── M-03：存储元素大小 ──────────────────────────────────────────────────────
size_t StorageElemSize(EmbeddingType t)
{
    switch (t) {
        case EmbeddingType::Fp32:
            return 4;
        case EmbeddingType::Fp16:
        case EmbeddingType::Bf16:
            return 2;
        case EmbeddingType::Int8:
            return 1;
        case EmbeddingType::Int4:
            return 0; // U-3：不支持
        default:
            return 0;
    }
}

size_t ScaleElemSize(EmbeddingScaleType t)
{
    switch (t) {
        case EmbeddingScaleType::Fp32:
            return 4;
        case EmbeddingScaleType::Fp16:
            return 2;
        case EmbeddingScaleType::None:
        default:
            return 0;
    }
}

/// 工位/tokenId 工位的元素大小（全 dtype 覆盖，未知 → 0）。
size_t SlotElemSize(DataType t) { return DataTypeElemSize(t); }

// ── M-03：转换矩阵（SPEC §4.1.4 唯一权威的代码落点）────────────────────────
/// 同型 = 直接字节拷贝；Fp16→FLOAT32、Bf16/Int8→FLOAT16/FLOAT32 = 值展开；
/// 其余（含 Int4，U-3）不支持。
bool ConversionSupported(EmbeddingType src, DataType dst)
{
    switch (src) {
        case EmbeddingType::Fp32:
            return dst == DataType::FLOAT32;
        case EmbeddingType::Bf16:
            return dst == DataType::BFLOAT16 || dst == DataType::FLOAT16 || dst == DataType::FLOAT32;
        case EmbeddingType::Fp16:
            return dst == DataType::FLOAT16 || dst == DataType::FLOAT32;
        case EmbeddingType::Int8:
            return dst == DataType::INT8 || dst == DataType::FLOAT16 || dst == DataType::FLOAT32;
        case EmbeddingType::Int4:
            return false; // U-3
        default:
            return false;
    }
}

/// 行数据转换：纯值展开（不乘 scale，D-01）。同型 memcpy。
Status CopyEmbeddingBytes(void* dst, const void* src, size_t bytes)
{
    return bytes == 0 || memcpy_s(dst, bytes, src, bytes) == EOK ? Status::SUCCESS : Status::FAILURE;
}

Status ConvertBfloatRows(const void* src, void* dst, DataType dst_type, size_t elem_count)
{
    const auto* bits = static_cast<const uint16_t*>(src);
    for (size_t i = 0; i < elem_count; ++i) {
        const float value = BFloat16BitsToFloat(bits[i]);
        if (dst_type == DataType::FLOAT16) {
            static_cast<fp16_t*>(dst)[i] = fp16_t(value);
        } else {
            static_cast<float*>(dst)[i] = value;
        }
    }
    return Status::SUCCESS;
}

Status ConvertRows(const void* src, EmbeddingType src_type, void* dst, DataType dst_type, size_t elem_count)
{
    if (src == nullptr || dst == nullptr) {
        return Status(Status::INVALID_ARGUMENT);
    }
    if (!ConversionSupported(src_type, dst_type)) {
        return Status(Status::INVALID_ARGUMENT);
    }

    if (src_type == EmbeddingType::Fp32) {
        return CopyEmbeddingBytes(dst, src, elem_count * 4);
    } else if (src_type == EmbeddingType::Bf16) {
        if (dst_type == DataType::BFLOAT16) {
            return CopyEmbeddingBytes(dst, src, elem_count * sizeof(uint16_t));
        }
        return ConvertBfloatRows(src, dst, dst_type, elem_count);
    } else if (src_type == EmbeddingType::Fp16) {
        if (dst_type == DataType::FLOAT16) {
            return CopyEmbeddingBytes(dst, src, elem_count * 2);
        } else { // Fp16 → FLOAT32 值展开
            auto* s = static_cast<const fp16_t*>(src);
            auto* d = static_cast<float*>(dst);
            for (size_t i = 0; i < elem_count; ++i) {
                d[i] = static_cast<float>(s[i]);
            }
        }
    } else { // Int8
        if (dst_type == DataType::INT8) {
            return CopyEmbeddingBytes(dst, src, elem_count);
        } else if (dst_type == DataType::FLOAT16) {
            auto* s = static_cast<const int8_t*>(src);
            auto* d = static_cast<fp16_t*>(dst);
            for (size_t i = 0; i < elem_count; ++i) {
                d[i] = fp16_t(static_cast<float>(s[i]));
            }
        } else { // Int8 → FLOAT32
            auto* s = static_cast<const int8_t*>(src);
            auto* d = static_cast<float*>(dst);
            for (size_t i = 0; i < elem_count; ++i) {
                d[i] = static_cast<float>(s[i]);
            }
        }
    }
    return Status();
}

/// scale 转换：目标 = 工位类型（FLOAT32/FLOAT16，D-06 工位为准）。
/// 同型 memcpy；Fp16→FLOAT32 值展开；FLOAT32→FLOAT16 经软件转换（位级精确）。
Status ConvertScales(const void* src, EmbeddingScaleType src_type, void* dst, DataType dst_type, size_t elem_count)
{
    if (src == nullptr || dst == nullptr) {
        return Status(Status::INVALID_ARGUMENT);
    }
    if (dst_type != DataType::FLOAT32 && dst_type != DataType::FLOAT16) {
        return Status(Status::INVALID_ARGUMENT);
    }
    if (src_type == EmbeddingScaleType::Fp32) {
        if (dst_type == DataType::FLOAT32) {
            return CopyEmbeddingBytes(dst, src, elem_count * 4);
        } else { // Fp32 → FLOAT16
            auto* s = static_cast<const float*>(src);
            auto* d = static_cast<fp16_t*>(dst);
            for (size_t i = 0; i < elem_count; ++i) {
                d[i] = fp16_t(s[i]);
            }
        }
    } else if (src_type == EmbeddingScaleType::Fp16) {
        if (dst_type == DataType::FLOAT16) {
            return CopyEmbeddingBytes(dst, src, elem_count * 2); // 同型
        } else {                                                 // Fp16 → FLOAT32 值展开
            auto* s = static_cast<const fp16_t*>(src);
            auto* d = static_cast<float*>(dst);
            for (size_t i = 0; i < elem_count; ++i) {
                d[i] = static_cast<float>(s[i]);
            }
        }
    } else {
        return Status(Status::INVALID_ARGUMENT);
    }
    return Status();
}

// ── 调试：查表结果打印的量纲上限（FillInputs 落工位后调用；纯读，不改行为）──
// 首 DUMP_ROWS 个 token 各详印前 DUMP_COLS 维，防 hidden/count 大时刷屏。
constexpr size_t DUMP_ROWS = 4; // 最多详印前 4 个 token
constexpr size_t DUMP_COLS = 8; // 每 token 最多详印前 8 维

// ── M-02：表源（统一 ReadRow 行读取契约，类型无关纯字节搬运）──────────────
// InMemory 载体为 mmap 只读映射（L2：RAII munmap，RowPtr 直指映射页；段偏移
// 即映射 offset，校验序 open→fstat 段尾→mmap→madvise(MADV_SEQUENTIAL)，
// 短文件在 map 前拒绝，无 SIGBUS 窗口）——TensorBuffer 仅用于模型输入/输出
// 工位，不作 host 大容量存储（TensorBuffer 内存对 CPU 可能不可写，作存储会
// 静默读 0）。
class TableSource {
public:
    virtual ~TableSource() = default;
    /// 把第 id 行 row_bytes 字节写入 dst。InFlash 短读/I/O 错 → FAILURE。
    virtual Status ReadRow(TokenId id, void* dst) const = 0;
    virtual size_t RowBytes() const = 0;
    /// InMemory：返回映射页中该行只读指针（供 FillInputs 免 staging 直转）；
    /// InFlash：nullptr（须走 ReadRow + 栈上 staging）。
    virtual const void* RowPtr(TokenId id) const = 0;
    virtual void AdviseDropPageCache() const noexcept {}
};

/// mmap 只读表源（L2）：生命周期持映射（RAII munmap），行 0 数据位于映射内
/// map_head_ 处。主表段 file_offset=0、identity 段 = 主表段之后，两段各自
/// 独立 mmap（L1 并行下两映射互不干扰；缺页即读盘，MADV_SEQUENTIAL 交内核
/// 顺序预读）。mmap offset 须页对齐：映射自段起点的页对齐下界起，段头
/// 页内残量由 map_head_ 吸收（RowPtr = map + map_head_ + id*row_bytes）。
class MmapTableSource final : public TableSource {
public:
    /// 段几何校验 + 建映射：fstat size ≥ file_offset + 段长（require_exact 时
    /// 取 ==；file_size_expect 非 0 时以它为全文件总长判等，段尾仅作映射边界）→
    /// mmap(PROT_READ|MAP_PRIVATE，页对齐下界)。
    /// 截断拒绝在 map 前完成（无 SIGBUS 窗口；运行中截断部署期不存在，R-2）。
    struct Segment {
        uint64_t file_offset = 0;
        size_t row_bytes = 0;
        size_t rows = 0;
        bool require_exact = false;
        uint64_t file_size_expect = 0;
    };
    static Status Create(const std::string& path, const Segment& segment, std::unique_ptr<TableSource>* out);
    ~MmapTableSource() override
    {
        if (map_ != nullptr) {
            ::munmap(map_, len_);
        }
        if (fd_ >= 0) {
            ::close(fd_);
        }
    }
    MmapTableSource(const MmapTableSource&) = delete;
    MmapTableSource& operator=(const MmapTableSource&) = delete;

    Status ReadRow(TokenId id, void* dst) const override { return CopyEmbeddingBytes(dst, RowPtr(id), row_bytes_); }
    size_t RowBytes() const override { return row_bytes_; }
    const void* RowPtr(TokenId id) const override
    {
        return static_cast<const char*>(map_) + map_head_ + static_cast<size_t>(id) * row_bytes_; // 直指映射页内段头
    }
    void AdviseDropPageCache() const noexcept override
    {
#if !defined(_WIN32) && defined(MADV_DONTNEED)
        if (map_ != nullptr && len_ > 0) {
            static_cast<void>(::madvise(map_, len_, MADV_DONTNEED));
        }
#endif
#if !defined(_WIN32) && defined(POSIX_FADV_DONTNEED)
        if (fd_ >= 0) {
            static_cast<void>(::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED));
        }
#endif
    }

private:
    // 私有构造：建源唯经静态工厂 Create（校验序/madvise 集中于工厂）
    MmapTableSource(void* map, size_t len, size_t map_head, size_t row_bytes, int fd)
        : map_(map), len_(len), map_head_(map_head), row_bytes_(row_bytes), fd_(fd)
    {}

    void* map_;       // RAII：Create 建立映射、析构 munmap
    size_t len_;      // 映射长（map_head + 段长，向上页取整后）
    size_t map_head_; // 段头在映射内的页内偏移（file_offset % PAGE）
    size_t row_bytes_;
    int fd_; // 保留只读 fd 供回合末 posix_fadvise(POSIX_FADV_DONTNEED) 逐出页缓存
};

class FlashTableSource final : public TableSource {
public:
    FlashTableSource(int fd, size_t row_bytes, uint64_t file_offset = 0)
        : fd_(fd), row_bytes_(row_bytes), file_offset_(file_offset)
    {
#if !defined(_WIN32) && defined(POSIX_FADV_RANDOM)
        if (fd_ >= 0) {
            static_cast<void>(::posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM));
        }
#endif
    }
    ~FlashTableSource() override
    {
        if (fd_ >= 0) {
            ::close(fd_);
        }
    }
    FlashTableSource(const FlashTableSource&) = delete;
    FlashTableSource& operator=(const FlashTableSource&) = delete;
    FlashTableSource(FlashTableSource&&) = delete;
    FlashTableSource& operator=(FlashTableSource&&) = delete;

    Status ReadRow(TokenId id, void* dst) const override;
    size_t RowBytes() const override { return row_bytes_; }
    const void* RowPtr(TokenId) const override { return nullptr; }
    void AdviseDropPageCache() const noexcept override
    {
#if !defined(_WIN32) && defined(POSIX_FADV_DONTNEED)
        if (fd_ >= 0) {
            static_cast<void>(::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED));
        }
#endif
    }

private:
    int fd_; // RAII：Load 打开、析构关闭（fd 生命周期 = 模块生命周期）
    size_t row_bytes_;
    /// 文件内段偏移（主表恒 0；identity 源 = 主表段之后，合并文件布局——Q12）。
    uint64_t file_offset_;
};

Status MmapTableSource::Create(const std::string& path, const Segment& segment, std::unique_ptr<TableSource>* out)
{
    const auto& [file_offset, row_bytes, rows, require_exact, file_size_expect] = segment;
    if (out == nullptr || row_bytes == 0 || rows == 0) {
        return Status(Status::INVALID_ARGUMENT);
    }
    // rows * row_bytes 溢出防护（调用方已防，双扣）
    if (rows > std::numeric_limits<std::size_t>::max() / row_bytes) {
        return Status(Status::INVALID_ARGUMENT);
    }
    const size_t len = rows * row_bytes;
    const uint64_t seg_end = file_offset + len; // 调用方已防回绕（双扣）
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return Status(Status::INVALID_ARGUMENT);
    }
    struct stat sb {};
    const uint64_t fsize = (::fstat(fd, &sb) == 0) ? static_cast<uint64_t>(sb.st_size) : 0;
    const bool size_ok = require_exact ? (fsize == (file_size_expect != 0 ? file_size_expect : seg_end)) :
                                         (fsize >= seg_end);
    if (::fstat(fd, &sb) != 0 || !size_ok) {
        ::close(fd);
        return Status(Status::INVALID_ARGUMENT); // 截断/超长：map 前拒绝
    }
    // 页对齐下界映射：map_off ≤ file_offset < map_off + PAGE；段尾页内
    // 越出由 mmap 向上取整页覆盖（访问仍限 [map_head_, map_head_+len)，
    // 段后页脚越读不会发生——RowPtr 恒以行界为界）
    const long page = ::sysconf(_SC_PAGESIZE);
    const uint64_t map_off = (page > 0) ? (file_offset / static_cast<uint64_t>(page)) * static_cast<uint64_t>(page) :
                                          file_offset;
    const size_t map_head = static_cast<size_t>(file_offset - map_off);
    const size_t map_len = map_head + len;
    void* map = ::mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, fd, static_cast<off_t>(map_off));
    if (map == MAP_FAILED) {
        ::close(fd);
        return Status(Status::FAILURE);
    }
#ifdef MADV_RANDOM
    ::madvise(map, map_len, MADV_RANDOM); // 避免 970 MiB embeddings.bin 触发大块顺序预读
#endif
#if !defined(_WIN32) && defined(POSIX_FADV_RANDOM)
    static_cast<void>(::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM));
#endif
    out->reset(new MmapTableSource(map, map_len, map_head, row_bytes, fd));
    return Status();
}

Status FlashTableSource::ReadRow(TokenId id, void* dst) const
{
#ifdef _WIN32
    // host 无 pread;InFlash 路径在 host 回归不用(tokenId 路径)。
    static_cast<void>(id);
    static_cast<void>(dst);
    return Status(Status::FAILURE);
#else
    const uint64_t off = file_offset_ + static_cast<uint64_t>(static_cast<size_t>(id) * row_bytes_);
    auto* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < row_bytes_) {
        const ssize_t n = ::pread(fd_, out + done, row_bytes_ - done, static_cast<off_t>(off + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return Status(Status::FAILURE);
        }
        if (n == 0) {
            return Status(Status::FAILURE); // 运行期损坏（截断/I/O），U-7
        }
        done += static_cast<size_t>(n);
    }
    return Status();
#endif
}

/// Lossless 12-bit LUT-compressed FP16 embedding table source ("EL12" format).
/// Cuts disk footprint and UFS pread bandwidth by 25% (3072 B/row vs 4096 B/row for hidden=2048)
/// while reconstructing bit-exact FP16 rows via an L1-resident 8 KiB LUT (4096 x uint16_t).
class Lut12FlashTableSource final : public TableSource {
public:
    static constexpr size_t kHeaderBytes = 32;
    static constexpr size_t kLutEntries = 4096;
    static constexpr size_t kLutBytes = kLutEntries * sizeof(uint16_t);
    static constexpr uint64_t kDataOffset = kHeaderBytes + kLutBytes;
    static constexpr size_t kDefaultCacheSlots = 2048;
    static constexpr size_t kMaxCacheSlots = 65536;

    Lut12FlashTableSource(int fd, size_t hidden_dim, const uint16_t* lut) noexcept;
    ~Lut12FlashTableSource() override;
    Lut12FlashTableSource(const Lut12FlashTableSource&) = delete;
    Lut12FlashTableSource& operator=(const Lut12FlashTableSource&) = delete;
    Lut12FlashTableSource(Lut12FlashTableSource&&) noexcept = delete;
    Lut12FlashTableSource& operator=(Lut12FlashTableSource&&) noexcept = delete;

    Status ReadRow(TokenId id, void* dst) const override;
    size_t RowBytes() const override;
    const void* RowPtr(TokenId) const override;
    void AdviseDropPageCache() const noexcept override
    {
#if !defined(_WIN32) && defined(POSIX_FADV_DONTNEED)
        if (fd_ >= 0) {
            static_cast<void>(::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED));
        }
#endif
    }

    static bool TryOpen(const std::string& path, size_t vocab_size, size_t hidden_dim,
                        std::unique_ptr<TableSource>* out);

private:
    static size_t ResolveCacheSlots() noexcept;
    Status ReadPackedRow(TokenId id, uint8_t* packed) const;
    void DecodeLut12Row(const uint8_t* p, uint16_t* out) const noexcept;

    int fd_;
    size_t hidden_dim_;
    size_t row_bytes_;
    size_t packed_row_bytes_;
    std::array<uint16_t, kLutEntries> lut_{};
    size_t cache_slots_ = kDefaultCacheSlots;
    size_t cache_mask_ = kDefaultCacheSlots - 1u;
    mutable std::mutex cache_mu_;
    mutable std::vector<TokenId> cache_ids_;
    mutable std::vector<uint8_t> cache_valid_;
    mutable std::vector<uint16_t> cache_rows_;
    bool profile_host_ = false;
    mutable std::atomic<uint64_t> cache_hits_{0};
    mutable std::atomic<uint64_t> cache_misses_{0};
};

size_t Lut12FlashTableSource::ResolveCacheSlots() noexcept
{
    const char* env = GetEnvWithFallback("CANN_LM_EMB_LUT12_CACHE_SLOTS", "CANN_LLM_EMB_LUT12_CACHE_SLOTS");
    if (env == nullptr || env[0] == '\0') {
        return kDefaultCacheSlots;
    }
    char* endp = nullptr;
    const unsigned long long parsed = std::strtoull(env, &endp, 10);
    if (endp == env || *endp != '\0') {
        return kDefaultCacheSlots;
    }
    if (parsed == 0u) {
        return 0u;
    }
    const size_t clamped = std::min<size_t>(kMaxCacheSlots, static_cast<size_t>(parsed));
    size_t pow2 = 1u;
    while ((pow2 << 1u) <= clamped) {
        pow2 <<= 1u;
    }
    return pow2;
}

Lut12FlashTableSource::Lut12FlashTableSource(int fd, size_t hidden_dim, const uint16_t* lut) noexcept
    : fd_(fd),
      hidden_dim_(hidden_dim),
      row_bytes_(hidden_dim * sizeof(uint16_t)),
      packed_row_bytes_((hidden_dim / 2) * 3)
{
#if !defined(_WIN32) && defined(POSIX_FADV_RANDOM)
    if (fd_ >= 0) {
        static_cast<void>(::posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM));
    }
#endif
    if (memcpy_s(lut_.data(), kLutBytes, lut, kLutBytes) != EOK) {
        lut_.fill(0);
    }
    cache_slots_ = ResolveCacheSlots();
    if (cache_slots_ > 0u && hidden_dim_ > 0u && cache_slots_ <= std::numeric_limits<size_t>::max() / hidden_dim_) {
        cache_mask_ = cache_slots_ - 1u;
        cache_ids_.assign(cache_slots_, 0);
        cache_valid_.assign(cache_slots_, 0);
        cache_rows_.resize(cache_slots_ * hidden_dim_);
    } else {
        cache_slots_ = 0u;
        cache_mask_ = 0u;
    }
    const char* ph = std::getenv("CANN_LLM_PROFILE_HOST");
    profile_host_ = (ph != nullptr && ph[0] == '1');
}

Lut12FlashTableSource::~Lut12FlashTableSource()
{
    if (profile_host_) {
        const uint64_t hits = cache_hits_.load(std::memory_order_relaxed);
        const uint64_t misses = cache_misses_.load(std::memory_order_relaxed);
        const uint64_t total = hits + misses;
        const double rate = total > 0 ? (100.0 * static_cast<double>(hits) / static_cast<double>(total)) : 0.0;
        CANN_LLM_LOGI("emb.lut12.profile: slots=%zu hits=%llu misses=%llu rate=%.1f%%", cache_slots_,
                      static_cast<unsigned long long>(hits), static_cast<unsigned long long>(misses), rate);
    }
#ifndef _WIN32
    if (fd_ >= 0) {
        ::close(fd_);
    }
#endif
}

Status Lut12FlashTableSource::ReadPackedRow(TokenId id, uint8_t* packed) const
{
#ifdef _WIN32
    static_cast<void>(id);
    static_cast<void>(packed);
    return Status(Status::FAILURE);
#else
    const uint64_t off = kDataOffset + static_cast<uint64_t>(static_cast<size_t>(id)) * packed_row_bytes_;
    size_t done = 0;
    while (done < packed_row_bytes_) {
        const ssize_t n = ::pread(fd_, packed + done, packed_row_bytes_ - done, static_cast<off_t>(off + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return Status(Status::FAILURE);
        }
        if (n == 0) {
            return Status(Status::FAILURE);
        }
        done += static_cast<size_t>(n);
    }
    return Status();
#endif
}

void Lut12FlashTableSource::DecodeLut12Row(const uint8_t* p, uint16_t* out) const noexcept
{
    const uint16_t* lut = lut_.data();
    const size_t pairs = hidden_dim_ / 2;
    size_t i = 0;
    for (; i + 4 <= pairs; i += 4) {
        const uint32_t a0 = p[0];
        const uint32_t a1 = p[1];
        const uint32_t a2 = p[2];
        const uint32_t b0 = p[3];
        const uint32_t b1 = p[4];
        const uint32_t b2 = p[5];
        const uint32_t c0 = p[6];
        const uint32_t c1 = p[7];
        const uint32_t c2 = p[8];
        const uint32_t d0 = p[9];
        const uint32_t d1 = p[10];
        const uint32_t d2 = p[11];
        p += 12;
        out[2 * i] = lut[a0 | ((a1 & 0x0Fu) << 8)];
        out[2 * i + 1] = lut[(a1 >> 4) | (a2 << 4)];
        out[2 * i + 2] = lut[b0 | ((b1 & 0x0Fu) << 8)];
        out[2 * i + 3] = lut[(b1 >> 4) | (b2 << 4)];
        out[2 * i + 4] = lut[c0 | ((c1 & 0x0Fu) << 8)];
        out[2 * i + 5] = lut[(c1 >> 4) | (c2 << 4)];
        out[2 * i + 6] = lut[d0 | ((d1 & 0x0Fu) << 8)];
        out[2 * i + 7] = lut[(d1 >> 4) | (d2 << 4)];
    }
    for (; i < pairs; ++i) {
        const uint32_t b0 = p[0];
        const uint32_t b1 = p[1];
        const uint32_t b2 = p[2];
        p += 3;
        out[2 * i] = lut[b0 | ((b1 & 0x0Fu) << 8)];
        out[2 * i + 1] = lut[(b1 >> 4) | (b2 << 4)];
    }
}

Status Lut12FlashTableSource::ReadRow(TokenId id, void* dst) const
{
#ifdef _WIN32
    static_cast<void>(id);
    static_cast<void>(dst);
    return Status(Status::FAILURE);
#else
    const size_t cache_slot = (cache_slots_ > 0u) ? (static_cast<size_t>(id) & cache_mask_) : 0u;
    if (cache_slots_ > 0u) {
        std::lock_guard<std::mutex> lk(cache_mu_);
        if (cache_valid_[cache_slot] != 0 && cache_ids_[cache_slot] == id) {
            if (profile_host_) {
                cache_hits_.fetch_add(1, std::memory_order_relaxed);
            }
            return memcpy_s(dst, row_bytes_, cache_rows_.data() + cache_slot * hidden_dim_, row_bytes_) == EOK ?
                       Status() :
                       Status(Status::FAILURE);
        }
    }
    if (profile_host_) {
        cache_misses_.fetch_add(1, std::memory_order_relaxed);
    }
    uint8_t stack_buf[8192];
    std::vector<uint8_t> heap_buf;
    uint8_t* packed = stack_buf;
    if (packed_row_bytes_ > sizeof(stack_buf)) {
        heap_buf.resize(packed_row_bytes_);
        packed = heap_buf.data();
    }
    if (!ReadPackedRow(id, packed).ok()) {
        return Status(Status::FAILURE);
    }
    auto* dst_u16 = static_cast<uint16_t*>(dst);
    DecodeLut12Row(packed, dst_u16);
    if (cache_slots_ > 0u) {
        std::lock_guard<std::mutex> lk(cache_mu_);
        std::copy_n(dst_u16, hidden_dim_, cache_rows_.data() + cache_slot * hidden_dim_);
        cache_ids_[cache_slot] = id;
        cache_valid_[cache_slot] = 1;
    }
    return Status();
#endif
}

size_t Lut12FlashTableSource::RowBytes() const { return row_bytes_; }

const void* Lut12FlashTableSource::RowPtr(TokenId) const { return nullptr; }

#ifndef _WIN32
bool PreadFull(int read_fd, void* dst, size_t bytes, uint64_t offset) noexcept
{
    auto* out_bytes = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(read_fd, out_bytes + done, bytes - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

bool ValidateLut12Header(int fd, size_t vocab_size, size_t hidden_dim, uint32_t& out_lut_size)
{
    uint8_t hdr[Lut12FlashTableSource::kHeaderBytes]{};
    if (!PreadFull(fd, hdr, Lut12FlashTableSource::kHeaderBytes, 0) || std::memcmp(hdr, "EL12", 4) != 0) {
        return false;
    }
    uint32_t meta[7]{};
    if (memcpy_s(meta, sizeof(meta), hdr + 4, sizeof(meta)) != EOK) {
        return false;
    }
    const uint32_t version = meta[0];
    const uint32_t f_vocab = meta[1];
    const uint32_t f_hidden = meta[2];
    const uint32_t f_lut_size = meta[3];
    const uint64_t expected_size = Lut12FlashTableSource::kDataOffset +
                                   static_cast<uint64_t>(vocab_size) * ((hidden_dim / 2) * 3);
    struct stat sb {};
    if (version != 1u || f_vocab != vocab_size || f_hidden != hidden_dim || f_lut_size == 0 ||
        f_lut_size > Lut12FlashTableSource::kLutEntries || ::fstat(fd, &sb) != 0 ||
        static_cast<uint64_t>(sb.st_size) < expected_size) {
        return false;
    }
    out_lut_size = f_lut_size;
    return true;
}
#endif

bool Lut12FlashTableSource::TryOpen(const std::string& path, size_t vocab_size, size_t hidden_dim,
                                    std::unique_ptr<TableSource>* out)
{
#ifdef _WIN32
    static_cast<void>(path);
    static_cast<void>(vocab_size);
    static_cast<void>(hidden_dim);
    static_cast<void>(out);
    return false;
#else
    if ((hidden_dim & 1u) != 0 || hidden_dim == 0 || vocab_size == 0) {
        return false;
    }
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return false;
    }
    uint32_t f_lut_size = 0;
    uint16_t lut[kLutEntries]{};
    if (!ValidateLut12Header(fd, vocab_size, hidden_dim, f_lut_size) || !PreadFull(fd, lut, kLutBytes, kHeaderBytes)) {
        ::close(fd);
        return false;
    }
    *out = std::make_unique<Lut12FlashTableSource>(fd, hidden_dim, lut);
    CANN_LLM_LOGI("embedding.load: enabled lossless LUT12 InFlash source '%s' (lut=%u, packed_row=%zu B)", path.c_str(),
                  f_lut_size, (hidden_dim / 2) * 3);
    return true;
#endif
}

struct PrefetchState {
    std::vector<TokenId> ids;
    DataType slot_type = DataType::FLOAT16;
    std::vector<char> staging;
    std::shared_ptr<ITensorBuffer> direct_tensor;
    char* direct_dst = nullptr;
    std::future<Status> future;
    bool valid = false;

    void Cancel() noexcept;
    ~PrefetchState() { Cancel(); }
};

void PrefetchState::Cancel() noexcept
{
    if (future.valid()) {
        try {
            static_cast<void>(future.get());
        } catch (...) {
            // Intentionally ignore async prefetch exceptions during noexcept cancellation and teardown.
        }
    }
    direct_tensor.reset();
    direct_dst = nullptr;
    valid = false;
    ids.clear();
}

} // namespace detail

// ═══════════════════════ M-01 façade ═══════════════════════════════════════

TextEmbedding::TextEmbedding() = default;
TextEmbedding::~TextEmbedding() { CancelPrefetch(); }

TextEmbedding::TextEmbedding(TextEmbedding&& other) noexcept
{
    other.CancelPrefetch();
    source_ = std::move(other.source_);
    scale_data_ = std::move(other.scale_data_);
    cfg_ = std::move(other.cfg_);
    row_bytes_ = other.row_bytes_;
    groups_ = other.groups_;
    loaded_ = other.loaded_;
    identity_source_ = std::move(other.identity_source_);
    identity_scale_data_ = std::move(other.identity_scale_data_);
    identity_cfg_ = std::move(other.identity_cfg_);
    identity_row_bytes_ = other.identity_row_bytes_;
    identity_loaded_ = other.identity_loaded_;
    prefetch_.reset();
    other.prefetch_.reset();
    other.loaded_ = false; // 移动后原对象置未加载态（DESIGN M-01 §3）
    other.identity_loaded_ = false;
}

TextEmbedding& TextEmbedding::operator=(TextEmbedding&& other) noexcept
{
    if (this != &other) {
        CancelPrefetch();
        other.CancelPrefetch();
        source_ = std::move(other.source_);
        scale_data_ = std::move(other.scale_data_);
        cfg_ = std::move(other.cfg_);
        row_bytes_ = other.row_bytes_;
        groups_ = other.groups_;
        loaded_ = other.loaded_;
        identity_source_ = std::move(other.identity_source_);
        identity_scale_data_ = std::move(other.identity_scale_data_);
        identity_cfg_ = std::move(other.identity_cfg_);
        identity_row_bytes_ = other.identity_row_bytes_;
        identity_loaded_ = other.identity_loaded_;
        prefetch_.reset();
        other.prefetch_.reset();
        other.loaded_ = false;
        other.identity_loaded_ = false;
    }
    return *this;
}

namespace {
struct MainSectionFields {
    const std::string& weights;
    const std::string& type;
    const std::string& scale_type;
    const std::string& quant_mode;
    const std::string& load_mode;
};

Status ParseMainSection(const MainSectionFields& fields, EmbeddingConfig* out)
{
    const auto& [weights, type, scale_type, quant_mode, load_mode] = fields;
    if (weights.empty()) {
        return Status::SUCCESS;
    }
    out->table_path = weights;

    // table_type：table_path 非空时必填（"int4" 可解析，Load 期拒绝——U-3）
    if (type == "fp32") {
        out->table_type = EmbeddingType::Fp32;
    } else if (type == "fp16") {
        out->table_type = EmbeddingType::Fp16;
    } else if (type == "int8") {
        out->table_type = EmbeddingType::Int8;
    } else if (type == "bf16") {
        out->table_type = EmbeddingType::Bf16;
    } else if (type == "int4") {
        out->table_type = EmbeddingType::Int4;
    } else {
        return Status(Status::INVALID_ARGUMENT);
    }

    // scale_type：空串与 "none" 均为 None（缺省友好）
    if (scale_type.empty() || scale_type == "none") {
        out->scale_type = EmbeddingScaleType::None;
    } else if (scale_type == "fp32") {
        out->scale_type = EmbeddingScaleType::Fp32;
    } else if (scale_type == "fp16") {
        out->scale_type = EmbeddingScaleType::Fp16;
    } else {
        return Status(Status::INVALID_ARGUMENT);
    }

    // quant_mode：空串与 "per_token" 均 PerToken
    if (quant_mode.empty() || quant_mode == "per_token") {
        out->quant_mode = EmbeddingQuantMode::PerToken;
    } else if (quant_mode == "per_group") {
        out->quant_mode = EmbeddingQuantMode::PerGroup;
    } else {
        return Status(Status::INVALID_ARGUMENT);
    }

    // load_mode：空串与 "in_memory" 均 InMemory
    if (load_mode.empty() || load_mode == "in_memory") {
        out->load_mode = EmbeddingLoadMode::InMemory;
    } else if (load_mode == "in_flash") {
        out->load_mode = EmbeddingLoadMode::InFlash;
    } else {
        return Status(Status::INVALID_ARGUMENT);
    }

    out->group_size = 0; // schema 无组大小组段（per_group 恒在 Load 期拒绝，TC_209）
    return Status::SUCCESS;
}

Status ParseIdentitySection(const std::string& identity_type, const std::string& identity_scale_type,
                            EmbeddingConfig* out)
{
    if (identity_type.empty() || identity_type == "fp16") {
        out->token_identity_type = EmbeddingType::Fp16;
    } else if (identity_type == "fp32") {
        out->token_identity_type = EmbeddingType::Fp32;
    } else if (identity_type == "bf16") {
        out->token_identity_type = EmbeddingType::Bf16;
    } else if (identity_type == "int8") {
        out->token_identity_type = EmbeddingType::Int8;
    } else if (identity_type == "int4") {
        out->token_identity_type = EmbeddingType::Int4;
    } else {
        return Status(Status::INVALID_ARGUMENT);
    }

    // identity_scale_type：identity scale 段读取类型（正拼键，meta 仅此一拼写）；
    // 缺省 fp16。仅图带 scale 工位时被消费（pipeline 依图回填 None = 不读——
    // 图缺工位属正常形态不数值化报错）；未量化 BF16 表允许 "none"。
    if (identity_scale_type.empty() || identity_scale_type == "fp16") {
        out->token_identity_scale_type = EmbeddingScaleType::Fp16;
    } else if (identity_scale_type == "none" && out->token_identity_type == EmbeddingType::Bf16) {
        out->token_identity_scale_type = EmbeddingScaleType::None;
    } else if (identity_scale_type == "fp32") {
        out->token_identity_scale_type = EmbeddingScaleType::Fp32;
    } else {
        return Status(Status::INVALID_ARGUMENT);
    }
    return Status::SUCCESS;
}

} // namespace

Status EmbeddingConfig::FromSection(const SectionSpec& spec, EmbeddingConfig* out)
{
    if (out == nullptr) {
        return Status(Status::INVALID_ARGUMENT);
    }
    *out = EmbeddingConfig{};
    out->vocab_size = spec.vocab_size;
    out->hidden_dim = spec.hidden_dim;

    // ── 主表（embedding_weights 单文件）：空 = "不加载"信号（tokenId 部署形态），
    //    主表字段不解析；identity 读取类型仍须解析（配置层独立——identity 数据
    //    与主表同一文件，启用由图工位判定；TokenId 形态下 host 查表/加载由
    //    pipeline 按 Loaded() 门控跳过）──
    if (const auto status = ParseMainSection(
            {spec.weights, spec.type, spec.scale_type, spec.quant_mode, spec.load_mode}, out);
        !status.ok()) {
        return status;
    }
    return ParseIdentitySection(spec.identity_type, spec.identity_scale_type, out);
}

namespace {
struct MainTableLayout {
    size_t row_bytes = 0;
    size_t groups = 1;
    uint64_t expected_table = 0;
    uint64_t scale_offset = 0;
    uint64_t expected_scale = 0;
};
struct IdentityTableLayout {
    size_t identity_row_bytes = 0;
    uint64_t main_table = 0;
    uint64_t identity_table = 0;
    uint64_t identity_offset = 0;
    uint64_t main_scale = 0;
    uint64_t identity_scale_offset = 0;
    uint64_t expected_scale = 0;
    uint64_t expected_total = 0;
};
using TableSourcePtr = std::unique_ptr<detail::TableSource>;

Status ComputeMainRows(const EmbeddingConfig& config, MainTableLayout& layout)
{
    // ── 参数校验（全部先于任何资源获取）──
    if (config.vocab_size == 0 || config.hidden_dim == 0 || config.table_path.empty()) {
        CANN_LLM_LOGE("embedding.load: invalid args vocab_size=%zu, hidden_dim=%zu, table_path='%s'", config.vocab_size,
                      config.hidden_dim, config.table_path.c_str());
        return Status(Status::INVALID_ARGUMENT); // TC_101/TC_103 类
    }
    if (config.table_type == EmbeddingType::Int4) {
        CANN_LLM_LOGE("embedding.load: Int4 not supported (U-3)");
        return Status(Status::INVALID_ARGUMENT); // U-3
    }
    const size_t elem = detail::StorageElemSize(config.table_type);
    // C1: overflow guard — hidden_dim * elem must not wrap (external ModelConfig input)
    if (elem != 0 && config.hidden_dim > std::numeric_limits<std::size_t>::max() / elem) {
        CANN_LLM_LOGE("embedding.load: overflow hidden_dim=%zu * elem=%zu", config.hidden_dim, elem);
        return Status(Status::INVALID_ARGUMENT);
    }
    layout.row_bytes = config.hidden_dim * elem;

    if (config.quant_mode == EmbeddingQuantMode::PerGroup) {
        if (config.group_size == 0 || config.group_size > config.hidden_dim ||
            config.hidden_dim % config.group_size != 0) {
            CANN_LLM_LOGE("embedding.load: invalid PerGroup group_size=%zu, hidden_dim=%zu", config.group_size,
                          config.hidden_dim);
            return Status(Status::INVALID_ARGUMENT); // TC_103
        }
        layout.groups = config.hidden_dim / config.group_size;
    }

    // C1: overflow guard — vocab_size * layout.row_bytes must not wrap
    if (layout.row_bytes != 0 &&
        static_cast<uint64_t>(config.vocab_size) > std::numeric_limits<std::uint64_t>::max() / layout.row_bytes) {
        CANN_LLM_LOGE("embedding.load: overflow vocab_size=%zu * row_bytes=%zu", config.vocab_size, layout.row_bytes);
        return Status(Status::INVALID_ARGUMENT);
    }
    layout.expected_table = static_cast<uint64_t>(config.vocab_size) * layout.row_bytes;
    const size_t scale_elem = detail::ScaleElemSize(config.scale_type);
    const uint64_t scale_count = config.scale_type == EmbeddingScaleType::None ?
                                     0 :
                                     static_cast<uint64_t>(config.vocab_size) * layout.groups;
    layout.expected_scale = scale_count * scale_elem;

    return Status::SUCCESS;
}

Status ComputeMainScaleOffset(const EmbeddingConfig& config, MainTableLayout& layout)
{
    // 单文件四段布局：主 scale 段位于主表段与 identity 表段之后，
    // 偏移 = vocab×hidden×elem + vocab×W×identity_elem（identity 未启用 → W=0）
    const size_t identity_elem = detail::StorageElemSize(config.token_identity_type);
    // identity 段存在（W>0）时其类型参与偏移计算：Int4 不支持（U-3，与 LoadTokenIdentity 同口径）
    if (config.token_identity_row_width > 0 && config.token_identity_type == EmbeddingType::Int4) {
        CANN_LLM_LOGE("embedding.load: identity Int4 not supported (row_width=%zu)", config.token_identity_row_width);
        return Status(Status::INVALID_ARGUMENT);
    }
    // C1: overflow guard — W × identity_elem、vocab × W、L1 + L2 不得回绕
    if (identity_elem != 0 &&
        config.token_identity_row_width > std::numeric_limits<std::size_t>::max() / identity_elem) {
        CANN_LLM_LOGE("embedding.load: overflow row_width=%zu * elem=%zu", config.token_identity_row_width,
                      identity_elem);
        return Status(Status::INVALID_ARGUMENT);
    }
    const uint64_t identity_table = static_cast<uint64_t>(config.vocab_size) * config.token_identity_row_width *
                                    identity_elem;
    if (identity_table > std::numeric_limits<std::uint64_t>::max() - layout.expected_table) {
        CANN_LLM_LOGE("embedding.load: overflow table=%lu + identity=%lu",
                      static_cast<unsigned long>(layout.expected_table), static_cast<unsigned long>(identity_table));
        return Status(Status::INVALID_ARGUMENT);
    }
    layout.scale_offset = layout.expected_table + identity_table;

    CANN_LLM_LOGI("embedding.load: expected_table=%lu bytes, identity_table=%lu bytes, scale_offset=%lu, "
                  "expected_scale=%lu bytes",
                  static_cast<unsigned long>(layout.expected_table), static_cast<unsigned long>(identity_table),
                  static_cast<unsigned long>(layout.scale_offset), static_cast<unsigned long>(layout.expected_scale));

    return Status::SUCCESS;
}

Status OpenMainTable(const EmbeddingConfig& config, const MainTableLayout& layout, TableSourcePtr& source)
{
    const auto& [row_bytes, groups, expected_table, scale_offset, expected_scale] = layout;
    // ── 主表段（InMemory mmap 只读映射 / InFlash open+fstat 校验；单文件 base=0）──
    if (config.load_mode == EmbeddingLoadMode::InMemory) {
        // mmap 段源（L2）：fstat "≥ 主表段" 放行（identity/scale 段可后随——超长
        // 放行）/ 短文件 map 前拒绝；identity 段完整性与精确总长由
        // LoadTokenIdentity 期校验兜底。RowPtr 直指映射页，FillInputs 免 staging。
        Status st = detail::MmapTableSource::Create(config.table_path, {0, row_bytes, config.vocab_size, false},
                                                    &source);
        if (!st.ok()) {
            CANN_LLM_LOGE("embedding.load: mmap table source failed st=%d, expected=%lu, path='%s'", st.code,
                          static_cast<unsigned long>(expected_table), config.table_path.c_str());
            return st; // TC_101/TC_102
        }
    } else {
        // Optional lossless 12-bit LUT-compressed FP16 table ("EL12"):
        // check table_path directly first, then sibling "embeddings.lut12.bin".
        if (config.table_type == EmbeddingType::Fp16 && config.scale_type == EmbeddingScaleType::None) {
            if (detail::Lut12FlashTableSource::TryOpen(config.table_path, config.vocab_size, config.hidden_dim,
                                                       &source)) {
                return Status::SUCCESS;
            }
            const size_t slash = config.table_path.find_last_of("/\\");
            const std::string dir = (slash == std::string::npos) ? std::string(".") :
                                                                   config.table_path.substr(0, slash);
            const std::string lut12_sibling = dir + "/embeddings.lut12.bin";
            if (lut12_sibling != config.table_path &&
                detail::Lut12FlashTableSource::TryOpen(lut12_sibling, config.vocab_size, config.hidden_dim, &source)) {
                return Status::SUCCESS;
            }
        }
        int fd = ::open(config.table_path.c_str(), O_RDONLY);
        if (fd < 0) {
            CANN_LLM_LOGE("embedding.load: cannot open(InFlash) table file '%s'", config.table_path.c_str());
            return Status(Status::INVALID_ARGUMENT); // TC_101
        }
        struct stat sb {};
        // "≥ 主表段" 即放行（identity/scale 段可后随；行偏移自文件头起，base=0，
        // 后段不触碰）；总长精确校验在 LoadTokenIdentity 期
        if (::fstat(fd, &sb) != 0 || static_cast<uint64_t>(sb.st_size) < expected_table) {
            CANN_LLM_LOGE("embedding.load: table file size mismatch fstat_size=%lu, expected=%lu, path='%s'",
                          static_cast<unsigned long>(sb.st_size), static_cast<unsigned long>(expected_table),
                          config.table_path.c_str());
            ::close(fd);
            return Status(Status::INVALID_ARGUMENT); // TC_102
        }
        // fd 所有权随即移交 FlashTableSource（后续任一失败路径 RAII 关闭）
        source = std::make_unique<detail::FlashTableSource>(fd, row_bytes);
    }

    return Status::SUCCESS;
}

Status ReadMainScales(const EmbeddingConfig& config, const MainTableLayout& layout, std::unique_ptr<char[]>& scale_data)
{
    const auto scale_offset = layout.scale_offset;
    const auto expected_scale = layout.expected_scale;
    // ── 主 scale 段（单文件 scale_offset 处；恒内存态 D-09，堆内存非 TensorBuffer）──
    if (config.scale_type != EmbeddingScaleType::None) {
        std::ifstream f(config.table_path, std::ios::binary);
        if (!f) {
            CANN_LLM_LOGE("embedding.load: cannot open file '%s'", config.table_path.c_str());
            return Status(Status::INVALID_ARGUMENT);
        }
        f.seekg(static_cast<std::streamoff>(scale_offset));
        if (!f) {
            CANN_LLM_LOGE("embedding.load: cannot seek to scale segment offset=%lu, path='%s'",
                          static_cast<unsigned long>(scale_offset), config.table_path.c_str());
            return Status(Status::INVALID_ARGUMENT);
        }
        scale_data.reset(new (std::nothrow) char[static_cast<size_t>(expected_scale)]);
        if (!scale_data) {
            CANN_LLM_LOGE("embedding.load: cannot alloc scale buffer bytes=%lu",
                          static_cast<unsigned long>(expected_scale));
            return Status(Status::FAILURE);
        }
        f.read(scale_data.get(), static_cast<std::streamsize>(expected_scale));
        // 主 scale 段之后可跟随 identity scale 段——不以 EOF 取整；仅校验主段完整
        if (static_cast<uint64_t>(f.gcount()) != expected_scale) {
            CANN_LLM_LOGE("embedding.load: scale segment size mismatch read=%lu, expected=%lu, offset=%lu, "
                          "path='%s'",
                          static_cast<unsigned long>(f.gcount()), static_cast<unsigned long>(expected_scale),
                          static_cast<unsigned long>(scale_offset), config.table_path.c_str());
            return Status(Status::INVALID_ARGUMENT); // 段过短
        }
    }

    return Status::SUCCESS;
}

Status CheckIdentityConfig(const EmbeddingConfig& config, bool want_scale)
{
    // ── 参数校验（全部先于任何资源获取；失败保持 identity 未加载态）──
    // 单文件四段布局：identity 表位于主表段之后，行宽 W 取
    // config.token_identity_row_width（pipeline 依图回填）
    if (config.vocab_size == 0 || config.hidden_dim == 0 || config.token_identity_row_width == 0 ||
        config.table_path.empty()) {
        CANN_LLM_LOGE("embedding.load_identity: invalid args vocab_size=%zu, hidden_dim=%zu, "
                      "row_width=%zu, table_path='%s'",
                      config.vocab_size, config.hidden_dim, config.token_identity_row_width, config.table_path.c_str());
        return Status(Status::INVALID_ARGUMENT);
    }
    if (config.token_identity_type == EmbeddingType::Int4) {
        CANN_LLM_LOGE("embedding.load_identity: Int4 not supported (U-3)");
        return Status(Status::INVALID_ARGUMENT);
    }
    if (want_scale && config.scale_type == EmbeddingScaleType::None) {
        // 图带 scale 工位但主表无 scale 段 → identity scale 段无从定位（调用方
        // InitEmbedding_ 依图校验应已致命；此处防御 UT/其他调用方误用）
        CANN_LLM_LOGE("embedding.load_identity: identity scale requested but main scale "
                      "absent (scale_type=%d)",
                      static_cast<int>(config.scale_type));
        return Status(Status::INVALID_ARGUMENT);
    }

    return Status::SUCCESS;
}

Status ComputeIdentityRows(const EmbeddingConfig& config, IdentityTableLayout& layout)
{
    // ── 段几何（四段偏移/大小全部可计算，无文件头）──
    const size_t main_elem = detail::StorageElemSize(config.table_type);
    // C1: overflow guard — 主表段 hidden × elem、vocab × 主行字节数
    if (main_elem != 0 && config.hidden_dim > std::numeric_limits<std::size_t>::max() / main_elem) {
        CANN_LLM_LOGE("embedding.load_identity: overflow hidden_dim=%zu * elem=%zu", config.hidden_dim, main_elem);
        return Status(Status::INVALID_ARGUMENT);
    }
    layout.main_table = static_cast<uint64_t>(config.vocab_size) * config.hidden_dim * main_elem;

    const size_t elem = detail::StorageElemSize(config.token_identity_type);
    // C1: overflow guard — W * elem 不得回绕（W 来自工位 desc，外部输入）
    if (elem != 0 && config.token_identity_row_width > std::numeric_limits<std::size_t>::max() / elem) {
        CANN_LLM_LOGE("embedding.load_identity: overflow row_width=%zu * elem=%zu", config.token_identity_row_width,
                      elem);
        return Status(Status::INVALID_ARGUMENT);
    }
    layout.identity_row_bytes = config.token_identity_row_width * elem;
    // C1: overflow guard — vocab_size * row_bytes 不得回绕
    if (layout.identity_row_bytes != 0 && static_cast<uint64_t>(config.vocab_size) >
                                              std::numeric_limits<std::uint64_t>::max() / layout.identity_row_bytes) {
        CANN_LLM_LOGE("embedding.load_identity: overflow vocab_size=%zu * row_bytes=%zu", config.vocab_size,
                      layout.identity_row_bytes);
        return Status(Status::INVALID_ARGUMENT);
    }
    layout.identity_table = static_cast<uint64_t>(config.vocab_size) * layout.identity_row_bytes;
    // C1: overflow guard — 四段和不得回绕
    if (layout.identity_table > std::numeric_limits<std::uint64_t>::max() - layout.main_table) {
        CANN_LLM_LOGE("embedding.load_identity: overflow main=%lu + identity=%lu",
                      static_cast<unsigned long>(layout.main_table), static_cast<unsigned long>(layout.identity_table));
        return Status(Status::INVALID_ARGUMENT);
    }
    layout.identity_offset = layout.main_table;

    return Status::SUCCESS;
}

Status ComputeIdentityScales(const EmbeddingConfig& config, bool want_scale, IdentityTableLayout& layout)
{
    // 主 scale 段（PerToken 口径：vocab 项；PerGroup 主表在 Load 期已拒，不可达）
    const size_t main_scale_elem = detail::ScaleElemSize(config.scale_type);
    layout.main_scale = config.scale_type != EmbeddingScaleType::None ?
                            static_cast<uint64_t>(config.vocab_size) * main_scale_elem :
                            0;
    // identity scale 段（PerToken：每词表项 1 个系数）
    const size_t scale_elem = detail::ScaleElemSize(config.token_identity_scale_type);
    layout.expected_scale = want_scale ? static_cast<uint64_t>(config.vocab_size) * scale_elem : 0;
    if (layout.main_scale > std::numeric_limits<std::uint64_t>::max() - (layout.main_table + layout.identity_table) ||
        layout.expected_scale > std::numeric_limits<std::uint64_t>::max() -
                                    (layout.main_table + layout.identity_table + layout.main_scale)) {
        CANN_LLM_LOGE("embedding.load_identity: overflow total main=%lu + identity=%lu + scale=%lu + iscale=%lu",
                      static_cast<unsigned long>(layout.main_table), static_cast<unsigned long>(layout.identity_table),
                      static_cast<unsigned long>(layout.main_scale), static_cast<unsigned long>(layout.expected_scale));
        return Status(Status::INVALID_ARGUMENT);
    }
    layout.identity_scale_offset = layout.main_table + layout.identity_table + layout.main_scale;
    layout.expected_total = layout.identity_scale_offset + layout.expected_scale;

    CANN_LLM_LOGI("embedding.load_identity: identity_offset=%lu bytes, identity_table=%lu bytes, "
                  "identity_scale_offset=%lu, expected_scale=%lu bytes (total_file=%lu)",
                  static_cast<unsigned long>(layout.identity_offset), static_cast<unsigned long>(layout.identity_table),
                  static_cast<unsigned long>(layout.identity_scale_offset),
                  static_cast<unsigned long>(layout.expected_scale), static_cast<unsigned long>(layout.expected_total));

    return Status::SUCCESS;
}

Status OpenIdentityTable(const EmbeddingConfig& config, const IdentityTableLayout& layout, TableSourcePtr& source)
{
    const auto& [identity_row_bytes, main_table, identity_table, identity_offset, main_scale, identity_scale_offset,
                 expected_scale, expected_total] = layout;
    // ── identity 表段（InMemory 自偏移 mmap 只读映射 / InFlash open+fstat 校验；同主表二态）──
    if (config.load_mode == EmbeddingLoadMode::InMemory) {
        // mmap 段源（L2）：全文件总长精确校验前移到 map 前（require_exact，
        // 判等目标 expected_total；短/超长均拒 = 文件与图不匹配）
        Status st = detail::MmapTableSource::Create(
            config.table_path, {identity_offset, identity_row_bytes, config.vocab_size, true, expected_total}, &source);
        if (!st.ok()) {
            CANN_LLM_LOGE("embedding.load_identity: mmap identity source failed st=%d "
                          "(expected=%lu, main=%lu, identity=%lu, path='%s')",
                          st.code, static_cast<unsigned long>(expected_total), static_cast<unsigned long>(main_table),
                          static_cast<unsigned long>(identity_table), config.table_path.c_str());
            return st; // 短/超长均拒绝（致命）
        }
    } else {
        // Optional lossless 12-bit LUT-compressed FP16 identity table ("EL12"):
        // NEVER probe main "embeddings.lut12.bin" or use config.hidden_dim (ENG-07).
        if (config.token_identity_type == EmbeddingType::Fp16 &&
            config.token_identity_scale_type == EmbeddingScaleType::None) {
            const size_t slash = config.table_path.find_last_of("/\\");
            const std::string dir = (slash == std::string::npos) ? std::string(".") :
                                                                   config.table_path.substr(0, slash);
            const std::string identity_lut12 = dir + "/token_identity.lut12.bin";
            if (identity_lut12 != config.table_path &&
                detail::Lut12FlashTableSource::TryOpen(identity_lut12, config.vocab_size,
                                                       config.token_identity_row_width, &source)) {
                return Status::SUCCESS;
            }
        }
        int fd = ::open(config.table_path.c_str(), O_RDONLY);
        if (fd < 0) {
            CANN_LLM_LOGE("embedding.load_identity: cannot open(InFlash) table file '%s'", config.table_path.c_str());
            return Status(Status::INVALID_ARGUMENT);
        }
        struct stat sb {};
        // 全文件总长精确校验（identity 启用时图有填充需求，多/缺一字节均说明文件与图不匹配）
        if (::fstat(fd, &sb) != 0 || static_cast<uint64_t>(sb.st_size) != expected_total) {
            CANN_LLM_LOGE("embedding.load_identity: table file size mismatch fstat_size=%lu, "
                          "expected=%lu (main=%lu + identity=%lu + scale=%lu + iscale=%lu), path='%s'",
                          static_cast<unsigned long>(sb.st_size), static_cast<unsigned long>(expected_total),
                          static_cast<unsigned long>(main_table), static_cast<unsigned long>(identity_table),
                          static_cast<unsigned long>(main_scale), static_cast<unsigned long>(expected_scale),
                          config.table_path.c_str());
            ::close(fd);
            return Status(Status::INVALID_ARGUMENT);
        }
        // 行偏移基数 = 主表段大小（identity 段从主表段之后起）
        source = std::make_unique<detail::FlashTableSource>(fd, identity_row_bytes, identity_offset);
    }

    return Status::SUCCESS;
}

Status ReadIdentityScales(const EmbeddingConfig& config, bool want_scale, const IdentityTableLayout& layout,
                          std::unique_ptr<char[]>& scale_data)
{
    const auto identity_scale_offset = layout.identity_scale_offset;
    const auto expected_scale = layout.expected_scale;
    const auto expected_total = layout.expected_total;
    // ── identity scale 段（单文件 identity_scale_offset 处；PerToken 恒内存态
    //    D-09，堆内存非 TensorBuffer；物理末段，读毕须恰为文件尾）──
    if (want_scale) {
        std::ifstream f(config.table_path, std::ios::binary);
        if (!f) {
            CANN_LLM_LOGE("embedding.load_identity: cannot open file '%s'", config.table_path.c_str());
            return Status(Status::INVALID_ARGUMENT);
        }
        f.seekg(static_cast<std::streamoff>(identity_scale_offset));
        if (!f) {
            CANN_LLM_LOGE("embedding.load_identity: cannot seek to identity scale segment "
                          "(offset=%lu, path='%s')",
                          static_cast<unsigned long>(identity_scale_offset), config.table_path.c_str());
            return Status(Status::INVALID_ARGUMENT);
        }
        scale_data.reset(new (std::nothrow) char[static_cast<size_t>(expected_scale)]);
        if (!scale_data) {
            CANN_LLM_LOGE("embedding.load_identity: cannot alloc scale buffer bytes=%lu",
                          static_cast<unsigned long>(expected_scale));
            return Status(Status::FAILURE);
        }
        f.read(scale_data.get(), static_cast<std::streamsize>(expected_scale));
        if (static_cast<uint64_t>(f.gcount()) != expected_scale || f.peek() != std::char_traits<char>::eof()) {
            CANN_LLM_LOGE("embedding.load_identity: identity scale segment size mismatch "
                          "(read=%lu, expected=%lu, file_expected=%lu, path='%s')",
                          static_cast<unsigned long>(f.gcount()), static_cast<unsigned long>(expected_scale),
                          static_cast<unsigned long>(expected_total), config.table_path.c_str());
            return Status(Status::INVALID_ARGUMENT);
        }
    }

    return Status::SUCCESS;
}

} // namespace

Status TextEmbedding::Load(const EmbeddingConfig& config)
{
    CancelPrefetch();
    CANN_LLM_LOGI("embedding.load: start path=%s, vocab_size=%zu, hidden_dim=%zu, "
                  "load_mode=%s, table_type=%d",
                  config.table_path.c_str(), config.vocab_size, config.hidden_dim,
                  config.load_mode == EmbeddingLoadMode::InMemory ? "InMemory" : "InFlash",
                  static_cast<int>(config.table_type));

    MainTableLayout layout;
    if (const auto status = ComputeMainRows(config, layout); !status.ok()) {
        return status;
    }
    if (const auto status = ComputeMainScaleOffset(config, layout); !status.ok()) {
        return status;
    }
    TableSourcePtr source;
    if (const auto status = OpenMainTable(config, layout, source); !status.ok()) {
        return status;
    }
    std::unique_ptr<char[]> scale_data;
    if (const auto status = ReadMainScales(config, layout, scale_data); !status.ok()) {
        return status;
    }

    // ── 提交（此前所有失败路径均保持未加载态）──
    CANN_LLM_LOGI("embedding.load: success");
    source_ = std::move(source);
    scale_data_ = std::move(scale_data);
    cfg_ = config;
    row_bytes_ = layout.row_bytes;
    groups_ = layout.groups;
    loaded_ = true;
    return Status();
}

Status TextEmbedding::LoadTokenIdentity(const EmbeddingConfig& config)
{
    CANN_LLM_LOGI("embedding.load_identity: start path=%s, vocab_size=%zu, row_width=%zu, "
                  "load_mode=%s, identity_type=%d",
                  config.table_path.c_str(), config.vocab_size, config.token_identity_row_width,
                  config.load_mode == EmbeddingLoadMode::InMemory ? "InMemory" : "InFlash",
                  static_cast<int>(config.token_identity_type));

    const bool want_scale = config.token_identity_scale_type != EmbeddingScaleType::None;
    if (const auto status = CheckIdentityConfig(config, want_scale); !status.ok()) {
        return status;
    }
    IdentityTableLayout layout;
    if (const auto status = ComputeIdentityRows(config, layout); !status.ok()) {
        return status;
    }
    if (const auto status = ComputeIdentityScales(config, want_scale, layout); !status.ok()) {
        return status;
    }
    TableSourcePtr source;
    if (const auto status = OpenIdentityTable(config, layout, source); !status.ok()) {
        return status;
    }
    std::unique_ptr<char[]> scale_data;
    if (const auto status = ReadIdentityScales(config, want_scale, layout, scale_data); !status.ok()) {
        return status;
    }

    // ── 提交（此前所有失败路径均保持 identity 未加载态）──
    CANN_LLM_LOGI("embedding.load_identity: success");
    identity_source_ = std::move(source);
    identity_scale_data_ = std::move(scale_data);
    identity_cfg_ = config;
    identity_row_bytes_ = layout.identity_row_bytes;
    identity_loaded_ = true;
    return Status();
}

namespace {

constexpr size_t kFlashDedupMinCount = 8;
constexpr size_t kSmallFlashParallelMinCount = 2;
constexpr size_t kFlashParallelMinRuns = 128;
constexpr size_t kFlashMaxWorkers = 16;

class FlashGatherPool {
public:
    static FlashGatherPool& Instance()
    {
        static FlashGatherPool pool;
        return pool;
    }

    using SliceFn = void (*)(void*, size_t, size_t);

    void ParallelFor(size_t num_items, size_t num_workers, SliceFn fn, void* ctx);

private:
    FlashGatherPool() = default;
    ~FlashGatherPool();
    void EnsureStarted();
    void WorkerLoop(size_t tid);

    std::mutex dispatch_mu_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::vector<std::thread> workers_;
    bool stop_ = false;
    uint64_t epoch_ = 0;
    size_t pending_ = 0;
    SliceFn cur_fn_ = nullptr;
    void* cur_ctx_ = nullptr;
    size_t cur_items_ = 0;
    size_t cur_workers_ = 1;
};

void FlashGatherPool::ParallelFor(size_t num_items, size_t num_workers, SliceFn fn, void* ctx)
{
    if (num_workers <= 1u || num_items <= 1u) {
        fn(ctx, 0, num_items);
        return;
    }
    std::unique_lock<std::mutex> dispatch_lk(dispatch_mu_, std::try_to_lock);
    if (!dispatch_lk.owns_lock()) {
        fn(ctx, 0, num_items);
        return;
    }
    const size_t capped = std::min<size_t>(num_workers, kFlashMaxWorkers);
    EnsureStarted();
    {
        std::lock_guard<std::mutex> lk(mu_);
        cur_fn_ = fn;
        cur_ctx_ = ctx;
        cur_items_ = num_items;
        cur_workers_ = capped;
        pending_ = capped - 1u;
        ++epoch_;
    }
    cv_.notify_all();
    fn(ctx, 0, num_items / capped);
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [this] { return pending_ == 0u; });
}

FlashGatherPool::~FlashGatherPool()
{
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) {
            t.join();
        }
    }
}

void FlashGatherPool::EnsureStarted()
{
    if (!workers_.empty()) {
        return;
    }
    workers_.reserve(kFlashMaxWorkers - 1u);
    for (size_t tid = 1u; tid < kFlashMaxWorkers; ++tid) {
        workers_.emplace_back([this, tid]() { WorkerLoop(tid); });
    }
}

void FlashGatherPool::WorkerLoop(size_t tid)
{
    uint64_t seen = 0;
    while (true) {
        SliceFn fn = nullptr;
        void* ctx = nullptr;
        size_t items = 0;
        size_t nw = 1;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [this, seen] { return stop_ || epoch_ > seen; });
            if (stop_) {
                return;
            }
            seen = epoch_;
            if (tid >= cur_workers_) {
                continue;
            }
            fn = cur_fn_;
            ctx = cur_ctx_;
            items = cur_items_;
            nw = cur_workers_;
        }
        const size_t b = (items * tid) / nw;
        const size_t e = (items * (tid + 1u)) / nw;
        fn(ctx, b, e);
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (--pending_ == 0u) {
                done_cv_.notify_one();
            }
        }
    }
}

struct FlashTokenPos {
    TokenId id = 0;
    uint32_t pos = 0;
};

struct FlashUniqueRun {
    TokenId id = 0;
    uint32_t first_pos = 0;
    uint32_t dup_begin = 0;
    uint32_t dup_end = 0;
};

struct FlashDedupRequest {
    const detail::TableSource* table = nullptr;
    EmbeddingType src_type = EmbeddingType::Fp16;
    size_t width = 0;
    size_t src_row_bytes = 0;
    DataType dst_type = DataType::FLOAT16;
    char* dst = nullptr;
    size_t dst_row_bytes = 0;
    const TokenId* ids = nullptr;
    size_t count = 0;
    bool raw_copy = false;
};

bool ValidTokenIds(const TokenId* ids, size_t count, size_t vocabSize)
{
    return std::all_of(ids, ids + count, [vocabSize](TokenId id) { return id < vocabSize; });
}

bool IsSameTypeDirectCopy(EmbeddingType src, DataType dst)
{
    return (src == EmbeddingType::Bf16 && dst == DataType::BFLOAT16) ||
           (src == EmbeddingType::Fp16 && dst == DataType::FLOAT16) ||
           (src == EmbeddingType::Fp32 && dst == DataType::FLOAT32) ||
           (src == EmbeddingType::Int8 && dst == DataType::INT8);
}

struct SmallFlashDedup {
    std::array<TokenId, kFlashDedupMinCount> uniq_ids{};
    std::array<size_t, kFlashDedupMinCount> uniq_first_pos{};
    std::array<size_t, kFlashDedupMinCount> dup_of{};
    size_t num_uniq = 0;
};

SmallFlashDedup BuildSmallFlashDedup(const TokenId* ids, size_t count) noexcept
{
    SmallFlashDedup dedup{};
    for (size_t i = 0; i < count; ++i) {
        size_t found = kFlashDedupMinCount;
        for (size_t u = 0; u < dedup.num_uniq; ++u) {
            if (dedup.uniq_ids[u] == ids[i]) {
                found = u;
                break;
            }
        }
        if (found == kFlashDedupMinCount) {
            dedup.uniq_ids[dedup.num_uniq] = ids[i];
            dedup.uniq_first_pos[dedup.num_uniq] = i;
            dedup.dup_of[i] = i;
            ++dedup.num_uniq;
        } else {
            dedup.dup_of[i] = dedup.uniq_first_pos[found];
        }
    }
    return dedup;
}

struct SmallFlashReadCtx {
    const detail::TableSource* table = nullptr;
    char* dst = nullptr;
    size_t row_bytes = 0;
    const TokenId* uniq_ids = nullptr;
    const size_t* uniq_pos = nullptr;
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    Status first_err{Status::SUCCESS};
};

void SmallFlashReadSlice(void* raw, size_t begin, size_t end)
{
    auto* c = static_cast<SmallFlashReadCtx*>(raw);
    for (size_t u = begin; u < end; ++u) {
        if (c->failed.load(std::memory_order_acquire)) {
            return;
        }
        const Status st = c->table->ReadRow(c->uniq_ids[u], c->dst + c->uniq_pos[u] * c->row_bytes);
        if (!st.ok()) {
            std::lock_guard<std::mutex> lk(c->err_mu);
            if (c->first_err.ok()) {
                c->first_err = st;
            }
            c->failed.store(true, std::memory_order_release);
            return;
        }
    }
}

// Parallelize small flash embedding batches (2..7 tokens, e.g. MTP3 PLD hits) with zero heap allocation.
Status GatherSmallFlashParallel(const detail::TableSource& table, char* dst, size_t row_bytes, const TokenId* ids,
                                size_t count)
{
    const SmallFlashDedup dedup = BuildSmallFlashDedup(ids, count);
    if (dedup.num_uniq <= 1u) {
        const Status st = table.ReadRow(dedup.uniq_ids[0], dst + dedup.uniq_first_pos[0] * row_bytes);
        if (!st.ok()) {
            return st;
        }
    } else {
        SmallFlashReadCtx ctx{};
        ctx.table = &table;
        ctx.dst = dst;
        ctx.row_bytes = row_bytes;
        ctx.uniq_ids = dedup.uniq_ids.data();
        ctx.uniq_pos = dedup.uniq_first_pos.data();
        FlashGatherPool::Instance().ParallelFor(dedup.num_uniq, dedup.num_uniq, &SmallFlashReadSlice, &ctx);
        if (ctx.failed.load(std::memory_order_acquire)) {
            return ctx.first_err;
        }
    }
    for (size_t i = 0; i < count; ++i) {
        if (dedup.dup_of[i] != i && row_bytes > 0u) {
            std::copy_n(dst + dedup.dup_of[i] * row_bytes, row_bytes, dst + i * row_bytes);
        }
    }
    return Status::SUCCESS;
}

void BuildFlashUniqueRuns(const TokenId* ids, size_t count, std::vector<FlashTokenPos>& order,
                          std::vector<FlashUniqueRun>& runs)
{
    order.resize(count);
    for (size_t i = 0; i < count; ++i) {
        order[i] = {ids[i], static_cast<uint32_t>(i)};
    }
    std::sort(order.begin(), order.end(), [](const FlashTokenPos& a, const FlashTokenPos& b) {
        return a.id < b.id || (a.id == b.id && a.pos < b.pos);
    });
    runs.clear();
    runs.reserve(std::min<size_t>(count, 4096u));
    size_t i = 0;
    while (i < count) {
        size_t j = i + 1;
        while (j < count && order[j].id == order[i].id) {
            ++j;
        }
        runs.push_back({order[i].id, order[i].pos, static_cast<uint32_t>(i + 1), static_cast<uint32_t>(j)});
        i = j;
    }
}

struct FlashDedupCtx {
    const FlashDedupRequest* req = nullptr;
    const std::vector<FlashTokenPos>* order = nullptr;
    const std::vector<FlashUniqueRun>* runs = nullptr;
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    Status first_err{Status::SUCCESS};
};

void RecordFlashDedupError(FlashDedupCtx& ctx, Status st)
{
    std::lock_guard<std::mutex> lk(ctx.err_mu);
    if (ctx.first_err.ok()) {
        ctx.first_err = st;
    }
    ctx.failed.store(true, std::memory_order_release);
}

Status ProcessOneFlashRun(const FlashDedupRequest& req, const std::vector<FlashTokenPos>& order,
                          const FlashUniqueRun& run, std::vector<char>& staging)
{
    char* first_dst = req.dst + static_cast<size_t>(run.first_pos) * req.dst_row_bytes;
    if (req.raw_copy) {
        const Status st = req.table->ReadRow(run.id, first_dst);
        if (!st.ok()) {
            return st;
        }
    } else {
        if (staging.empty()) {
            staging.resize(req.src_row_bytes);
        }
        Status st = req.table->ReadRow(run.id, staging.data());
        if (!st.ok()) {
            return st;
        }
        st = detail::ConvertRows(staging.data(), req.src_type, first_dst, req.dst_type, req.width);
        if (!st.ok()) {
            return st;
        }
    }
    for (uint32_t k = run.dup_begin; k < run.dup_end; ++k) {
        char* dup_dst = req.dst + static_cast<size_t>(order[k].pos) * req.dst_row_bytes;
        if (req.dst_row_bytes > 0 && memcpy_s(dup_dst, req.dst_row_bytes, first_dst, req.dst_row_bytes) != EOK) {
            return Status::FAILURE;
        }
    }
    return Status::SUCCESS;
}

void FlashDedupSlice(void* raw, size_t begin, size_t end)
{
    auto* ctx = static_cast<FlashDedupCtx*>(raw);
    std::vector<char> staging;
    for (size_t r = begin; r < end; ++r) {
        if (ctx->failed.load(std::memory_order_acquire)) {
            return;
        }
        const Status st = ProcessOneFlashRun(*ctx->req, *ctx->order, (*ctx->runs)[r], staging);
        if (!st.ok()) {
            RecordFlashDedupError(*ctx, st);
            return;
        }
    }
}

Status GatherFlashDeduplicated(const FlashDedupRequest& req)
{
    std::vector<FlashTokenPos> order;
    std::vector<FlashUniqueRun> runs;
    BuildFlashUniqueRuns(req.ids, req.count, order, runs);

    FlashDedupCtx ctx{};
    ctx.req = &req;
    ctx.order = &order;
    ctx.runs = &runs;

    const size_t num_runs = runs.size();
    const size_t worker_hint = std::min<size_t>(kFlashMaxWorkers, std::max<size_t>(2u, num_runs / 32u));
    const size_t num_workers = (num_runs >= kFlashParallelMinRuns) ? worker_hint : 1u;
    if (num_workers <= 1u) {
        FlashDedupSlice(&ctx, 0, num_runs);
    } else {
        FlashGatherPool::Instance().ParallelFor(num_runs, num_workers, &FlashDedupSlice, &ctx);
    }
    return ctx.first_err;
}

Status GatherRawEmbedRows(const FlashDedupRequest& req)
{
    const bool is_flash = req.table->RowPtr(req.ids[0]) == nullptr;
    if (is_flash && req.count >= kFlashDedupMinCount && req.count <= std::numeric_limits<uint32_t>::max()) {
        return GatherFlashDeduplicated(req);
    }
    if (is_flash && req.count >= kSmallFlashParallelMinCount && req.count < kFlashDedupMinCount) {
        return GatherSmallFlashParallel(*req.table, req.dst, req.dst_row_bytes, req.ids, req.count);
    }
    for (size_t i = 0; i < req.count; ++i) {
        if (is_flash && i > 0 && req.ids[i] == req.ids[i - 1]) {
            if (req.dst_row_bytes > 0 && memcpy_s(req.dst + i * req.dst_row_bytes, req.dst_row_bytes,
                                                  req.dst + (i - 1) * req.dst_row_bytes, req.dst_row_bytes) != EOK) {
                return Status::FAILURE;
            }
            continue;
        }
        const Status st = req.table->ReadRow(req.ids[i], req.dst + i * req.dst_row_bytes);
        if (!st.ok()) {
            return st; // TC_111（FAILURE）
        }
    }
    return Status::SUCCESS;
}

Status GatherRawScales(const char* scale_src, const TokenId* ids, size_t count, size_t row_scale_bytes,
                       ITensorBuffer& out_scales)
{
    auto* scale_dst = static_cast<char*>(out_scales.GetData());
    for (size_t i = 0; i < count; ++i) {
        const size_t offset = i * row_scale_bytes;
        if (memcpy_s(scale_dst + offset, out_scales.GetSize() - offset,
                     scale_src + static_cast<size_t>(ids[i]) * row_scale_bytes, row_scale_bytes) != EOK) {
            return Status::FAILURE;
        }
    }
    return Status::SUCCESS;
}

} // namespace

Status TextEmbedding::Gather(const TokenId* ids, size_t count, std::shared_ptr<ITensorBuffer> out_embed,
                             std::shared_ptr<ITensorBuffer> out_scales) const
{
    if (!loaded_) {
        return Status(Status::INVALID_STATE); // TC_106
    }
    if (count == 0) {
        return Status(); // TC_201
    }
    if (ids == nullptr || out_embed == nullptr || out_embed->GetData() == nullptr ||
        out_embed->GetSize() < count * row_bytes_) {
        return Status(Status::INVALID_ARGUMENT); // TC_109/TC_110/TC_112
    }
    const size_t scale_elem = detail::ScaleElemSize(cfg_.scale_type);
    const bool has_scale = cfg_.scale_type != EmbeddingScaleType::None;
    if (has_scale && (out_scales == nullptr || out_scales->GetData() == nullptr ||
                      out_scales->GetSize() < count * groups_ * scale_elem)) {
        return Status(Status::INVALID_ARGUMENT); // TC_109/TC_112
    }
    // 先全量校验 ids 再拷贝（整批拒绝，不部分产出——TC_105）
    if (!ValidTokenIds(ids, count, cfg_.vocab_size)) {
        return Status(Status::INVALID_ARGUMENT);
    }
    FlashDedupRequest req{source_.get(),
                          cfg_.table_type,
                          cfg_.hidden_dim,
                          row_bytes_,
                          DataType::FLOAT16,
                          static_cast<char*>(out_embed->GetData()),
                          row_bytes_,
                          ids,
                          count,
                          /*raw_copy=*/true};
    if (const Status st = GatherRawEmbedRows(req); !st.ok()) {
        return st; // TC_111（FAILURE）
    }
    if (count >= 512u && source_->RowPtr(ids[0]) == nullptr) {
        source_->AdviseDropPageCache();
    }
    if (has_scale) {
        return GatherRawScales(scale_data_.get(), ids, count, groups_ * scale_elem, *out_scales);
    }
    return Status();
}

Status TextEmbedding::GatherToHost(TokenId id, void* dst, size_t dst_bytes) const
{
    if (!loaded_) {
        return Status(Status::INVALID_STATE);
    }
    if (id >= cfg_.vocab_size || dst == nullptr || dst_bytes < row_bytes_ ||
        cfg_.scale_type != EmbeddingScaleType::None) {
        return Status(Status::INVALID_ARGUMENT);
    }
    return source_->ReadRow(id, dst);
}

namespace {

struct RowSource {
    const detail::TableSource& table;
    EmbeddingType dtype;
    size_t width;
    size_t bytesPerRow;
};

struct ScaleSource {
    const char* data;
    EmbeddingScaleType dtype;
    size_t groups;
};

bool SlotHasRows(const ITensorBuffer& slot, size_t rows, size_t width, size_t elementBytes)
{
    if (width != 0 && rows > std::numeric_limits<size_t>::max() / width) {
        return false;
    }
    const size_t elements = rows * width;
    return (elementBytes == 0 || elements <= std::numeric_limits<size_t>::max() / elementBytes) &&
           slot.GetSize() >= elements * elementBytes;
}

Status WriteOneTableRow(const RowSource& source, DataType dtype, TokenId id, char* dst_row, std::vector<char>& staging)
{
    const void* row = source.table.RowPtr(id);
    if (row != nullptr) {
        return detail::ConvertRows(row, source.dtype, dst_row, dtype, source.width);
    }
    if (IsSameTypeDirectCopy(source.dtype, dtype)) {
        return source.table.ReadRow(id, dst_row);
    }
    if (staging.empty()) {
        staging.resize(source.bytesPerRow);
    }
    const auto status = source.table.ReadRow(id, staging.data());
    if (!status.ok()) {
        return status;
    }
    return detail::ConvertRows(staging.data(), source.dtype, dst_row, dtype, source.width);
}

Status WriteTableRows(const RowSource& source, ITensorBuffer& slot, const TokenId* ids, size_t count)
{
    if (count == 0) {
        return Status::SUCCESS;
    }
    const auto dtype = slot.GetTensorDesc().dataType;
    auto* dst = static_cast<char*>(slot.GetData());
    const auto rowBytes = source.width * detail::SlotElemSize(dtype);
    const bool is_flash = source.table.RowPtr(ids[0]) == nullptr;
    const bool raw_copy = IsSameTypeDirectCopy(source.dtype, dtype);
    if (is_flash && count >= kFlashDedupMinCount && count <= std::numeric_limits<uint32_t>::max()) {
        FlashDedupRequest req{&source.table, source.dtype, source.width, source.bytesPerRow, dtype, dst, rowBytes,
                              ids,           count,        raw_copy};
        return GatherFlashDeduplicated(req);
    }
    if (is_flash && raw_copy && count >= kSmallFlashParallelMinCount && count < kFlashDedupMinCount) {
        return GatherSmallFlashParallel(source.table, dst, rowBytes, ids, count);
    }
    std::vector<char> staging;
    for (size_t i = 0; i < count; ++i) {
        if (i > 0 && ids[i] == ids[i - 1]) {
            if (memcpy_s(dst + i * rowBytes, rowBytes, dst + (i - 1) * rowBytes, rowBytes) != EOK) {
                return Status::FAILURE;
            }
            continue;
        }
        if (const auto status = WriteOneTableRow(source, dtype, ids[i], dst + i * rowBytes, staging); !status.ok()) {
            return status;
        }
    }
    return Status::SUCCESS;
}

Status GatherSlotScales(const ScaleSource& source, ITensorBuffer& slot, const TokenId* ids, size_t count)
{
    if (source.dtype == EmbeddingScaleType::None) {
        // None describes the file. The graph input determines how to encode the unit scale.
        const auto elements = count * source.groups;
        switch (slot.GetTensorDesc().dataType) {
            case DataType::FLOAT32:
                std::fill_n(static_cast<float*>(slot.GetData()), elements, 1.0f);
                break;
            case DataType::FLOAT16:
                std::fill_n(static_cast<fp16_t*>(slot.GetData()), elements, fp16_t(1.0f));
                break;
            case DataType::BFLOAT16:
                std::fill_n(static_cast<uint16_t*>(slot.GetData()), elements, uint16_t{0x3f80});
                break;
            default:
                return Status::INVALID_ARGUMENT;
        }
        return Status::SUCCESS;
    }
    const auto bytesPerRow = source.groups * detail::ScaleElemSize(source.dtype);
    std::vector<char> raw(count * bytesPerRow);
    for (size_t i = 0; i < count; ++i) {
        const auto offset = i * bytesPerRow;
        if (memcpy_s(raw.data() + offset, raw.size() - offset, source.data + size_t{ids[i]} * bytesPerRow,
                     bytesPerRow) != EOK) {
            return Status::FAILURE;
        }
    }
    return detail::ConvertScales(raw.data(), source.dtype, slot.GetData(), slot.GetTensorDesc().dataType,
                                 count * source.groups);
}

Status ResolveScaleSlot(const std::vector<std::shared_ptr<ITensorBuffer>>& inputs, size_t index, size_t count,
                        size_t groups, EmbeddingScaleType sourceType, std::shared_ptr<ITensorBuffer>& slot)
{
    if (index >= inputs.size()) {
        return Status::NOT_FOUND;
    }
    slot = inputs[index];
    if (!slot || !slot->GetData()) {
        return Status::INVALID_ARGUMENT;
    }
    const auto type = slot->GetTensorDesc().dataType;
    const bool supported = type == DataType::FLOAT32 || type == DataType::FLOAT16 ||
                           (sourceType == EmbeddingScaleType::None && type == DataType::BFLOAT16);
    if (!supported || !SlotHasRows(*slot, count, groups, detail::SlotElemSize(type))) {
        return Status::INVALID_ARGUMENT;
    }
    return Status::SUCCESS;
}

Status WriteTokenIds(ITensorBuffer& embed_slot, DataType slot_type, const TokenId* ids, size_t count)
{
    if (slot_type != DataType::INT32 && slot_type != DataType::INT64) {
        return Status(Status::INVALID_ARGUMENT);
    }
    const size_t slot_elem = detail::SlotElemSize(slot_type);
    if (embed_slot.GetSize() < count * slot_elem) {
        return Status(Status::INVALID_ARGUMENT);
    }
    if (slot_type == DataType::INT32) {
        auto* dst = static_cast<int32_t*>(embed_slot.GetData());
        for (size_t i = 0; i < count; ++i) {
            dst[i] = static_cast<int32_t>(ids[i]);
        }
    } else {
        auto* dst = static_cast<int64_t*>(embed_slot.GetData());
        for (size_t i = 0; i < count; ++i) {
            dst[i] = static_cast<int64_t>(ids[i]);
        }
    }
    // per_layer_token_identity：TokenId 部署形态不查表（identity 由图内
    // 自理，host 零触碰——docs/gemma4_token_identity.md §5.3）
    return Status();
}

} // namespace

Status TextEmbedding::FillInputs(const std::vector<std::shared_ptr<ITensorBuffer>>& inputs,
                                 const std::unordered_map<std::string, size_t>& name_index, EmbeddingPath path,
                                 const TokenId* ids, size_t count)
{
    if (count == 0) {
        return Status();
    }
    if (ids == nullptr) {
        return Status(Status::INVALID_ARGUMENT); // TC_110
    }

    // 工位解析：规范名 input_embed 优先，omc 导出别名 embeddings 兜底
    // （问题 1 方案 b——om 实名见 10100915_debug.log [6] name=embeddings）。
    auto it = FindEmbedSlot(name_index);
    if (it == name_index.end() || it->second >= inputs.size()) {
        return Status(Status::NOT_FOUND); // TC_107
    }
    const auto& embed_slot = inputs[it->second];
    if (!embed_slot || embed_slot->GetData() == nullptr) {
        return Status(Status::INVALID_ARGUMENT); // TC_112
    }
    const DataType slot_type = embed_slot->GetTensorDesc().dataType;

    if (path == EmbeddingPath::TokenId) {
        return WriteTokenIds(*embed_slot, slot_type, ids, count);
    }
    if (!loaded_) {
        return Status::INVALID_STATE;
    }
    if (auto status = FillTokenIdentitySlot_(inputs, name_index, ids, count); !status.ok()) {
        return status;
    }
    if (!detail::ConversionSupported(cfg_.table_type, slot_type) ||
        !SlotHasRows(*embed_slot, count, cfg_.hidden_dim, detail::SlotElemSize(slot_type))) {
        return Status::INVALID_ARGUMENT;
    }
    std::shared_ptr<ITensorBuffer> scale;
    const auto pos = FindEmbedScaleSlot(name_index);
    if (cfg_.scale_type != EmbeddingScaleType::None ||
        (cfg_.table_type == EmbeddingType::Bf16 && pos != name_index.end())) {
        const auto index = pos == name_index.end() ? inputs.size() : pos->second;
        if (auto status = ResolveScaleSlot(inputs, index, count, groups_, cfg_.scale_type, scale); !status.ok()) {
            return status;
        }
    }
    return FillMainTable(*embed_slot, scale.get(), ids, count);
}

void TextEmbedding::CancelPrefetch() noexcept
{
    std::lock_guard<std::mutex> lk(prefetch_mtx_);
    if (prefetch_) {
        prefetch_->Cancel();
    }
}

void TextEmbedding::ReleasePrefetchBuffer() noexcept
{
    std::lock_guard<std::mutex> lk(prefetch_mtx_);
    if (prefetch_) {
        prefetch_->Cancel();
        std::vector<char>().swap(prefetch_->staging);
        std::vector<TokenId>().swap(prefetch_->ids);
    }
}

namespace {

enum class PrefetchConsumeResult { NotUsed, Used, Failed };

struct ParallelCopyCtx {
    char* d = nullptr;
    const char* s = nullptr;
    std::atomic<bool> ok{true};
};

void ParallelCopySlice(void* raw, size_t begin, size_t end)
{
    auto* c = static_cast<ParallelCopyCtx*>(raw);
    if (end > begin && memcpy_s(c->d + begin, end - begin, c->s + begin, end - begin) != EOK) {
        c->ok.store(false, std::memory_order_relaxed);
    }
}

Status CopyPrefetchBuffer(char* dst, size_t dst_cap, const char* src, size_t bytes)
{
    if (bytes == 0 || src == dst) {
        return Status::SUCCESS;
    }
    constexpr size_t kParallelCopyMin = static_cast<size_t>(1024u) * static_cast<size_t>(1024u);
    if (bytes >= kParallelCopyMin) {
        ParallelCopyCtx ctx{dst, src};
        FlashGatherPool::Instance().ParallelFor(bytes, 4u, &ParallelCopySlice, &ctx);
        return ctx.ok.load(std::memory_order_relaxed) ? Status::SUCCESS : Status::FAILURE;
    }
    return memcpy_s(dst, dst_cap, src, bytes) == EOK ? Status::SUCCESS : Status::FAILURE;
}

char* SelectPrefetchTarget(detail::PrefetchState& pf, DataType slot_type, size_t total_bytes,
                           const std::shared_ptr<ITensorBuffer>& next_direct_tensor)
{
    if (next_direct_tensor != nullptr && next_direct_tensor->GetData() != nullptr &&
        next_direct_tensor->GetTensorDesc().dataType == slot_type && next_direct_tensor->GetSize() >= total_bytes) {
        pf.direct_tensor = next_direct_tensor;
        pf.direct_dst = static_cast<char*>(next_direct_tensor->GetData());
        return pf.direct_dst;
    }
    pf.direct_tensor.reset();
    pf.direct_dst = nullptr;
    pf.staging.resize(total_bytes);
    return pf.staging.data();
}

PrefetchConsumeResult ConsumePrefetch(detail::PrefetchState& pf, size_t hidden_dim, ITensorBuffer& slot,
                                      const TokenId* ids, size_t count)
{
    const Status pf_st = pf.future.get();
    const auto slot_type = slot.GetTensorDesc().dataType;
    const size_t bytes = count * (hidden_dim * detail::SlotElemSize(slot_type));
    const char* pf_src = (pf.direct_dst != nullptr) ? pf.direct_dst : pf.staging.data();
    const bool matched = pf_st.ok() && pf.slot_type == slot_type && pf.ids.size() == count &&
                         (count == 0 || std::memcmp(pf.ids.data(), ids, count * sizeof(TokenId)) == 0);
    PrefetchConsumeResult result = PrefetchConsumeResult::NotUsed;
    if (matched) {
        auto* dst = static_cast<char*>(slot.GetData());
        result = CopyPrefetchBuffer(dst, slot.GetSize(), pf_src, bytes).ok() ? PrefetchConsumeResult::Used :
                                                                               PrefetchConsumeResult::Failed;
    }
    pf.direct_tensor.reset();
    pf.direct_dst = nullptr;
    pf.valid = false;
    return result;
}

bool IsFlashPrefetchEligible(const EmbeddingConfig& cfg, const detail::TableSource* source, const TokenId* ids,
                             size_t count, DataType slot_type) noexcept
{
    if (source == nullptr || ids == nullptr || count < kFlashDedupMinCount ||
        count > std::numeric_limits<uint32_t>::max() || cfg.scale_type != EmbeddingScaleType::None) {
        return false;
    }
    return detail::ConversionSupported(cfg.table_type, slot_type) && ValidTokenIds(ids, count, cfg.vocab_size) &&
           source->RowPtr(ids[0]) == nullptr;
}

} // namespace

void TextEmbedding::StartPrefetch(const TokenId* ids, size_t count, DataType slot_type,
                                  const std::shared_ptr<ITensorBuffer>& next_direct_tensor)
{
    std::lock_guard<std::mutex> lk(prefetch_mtx_);
    if (prefetch_ != nullptr) {
        prefetch_->Cancel();
    }
    if (!loaded_ || identity_loaded_ || !IsFlashPrefetchEligible(cfg_, source_.get(), ids, count, slot_type)) {
        return;
    }
    const size_t dst_row_bytes = cfg_.hidden_dim * detail::SlotElemSize(slot_type);
    if (dst_row_bytes == 0 || count > std::numeric_limits<size_t>::max() / dst_row_bytes) {
        return;
    }
    if (prefetch_ == nullptr) {
        prefetch_ = std::make_unique<detail::PrefetchState>();
    }
    prefetch_->ids.assign(ids, ids + count);
    prefetch_->slot_type = slot_type;
    char* dst = SelectPrefetchTarget(*prefetch_, slot_type, count * dst_row_bytes, next_direct_tensor);
    FlashDedupRequest req{source_.get(),   cfg_.table_type,
                          cfg_.hidden_dim, row_bytes_,
                          slot_type,       dst,
                          dst_row_bytes,   prefetch_->ids.data(),
                          count,           IsSameTypeDirectCopy(cfg_.table_type, slot_type)};
    prefetch_->valid = true;
    prefetch_->future = std::async(std::launch::async, [req]() {
        const Status st = GatherFlashDeduplicated(req);
        if (st.ok() && req.count >= 512u && req.table != nullptr) {
            req.table->AdviseDropPageCache();
        }
        return st;
    });
}

Status TextEmbedding::FillMainTable(ITensorBuffer& slot, ITensorBuffer* scale, const TokenId* ids, size_t count)
{
    if (!ValidTokenIds(ids, count, cfg_.vocab_size)) {
        return Status::INVALID_ARGUMENT;
    }
    PrefetchConsumeResult pf_res = PrefetchConsumeResult::NotUsed;
    {
        std::lock_guard<std::mutex> lk(prefetch_mtx_);
        if (prefetch_ != nullptr && prefetch_->valid && prefetch_->future.valid()) {
            pf_res = ConsumePrefetch(*prefetch_, cfg_.hidden_dim, slot, ids, count);
        }
    }
    if (pf_res == PrefetchConsumeResult::Failed) {
        return Status::FAILURE;
    }
    if (pf_res == PrefetchConsumeResult::NotUsed) {
        const RowSource rows{*source_, cfg_.table_type, cfg_.hidden_dim, row_bytes_};
        if (auto status = WriteTableRows(rows, slot, ids, count); !status.ok()) {
            return status;
        }
        if (count >= 512u) {
            source_->AdviseDropPageCache();
        }
    }
    slot.SetCacheStatus(0u);
    if (scale != nullptr) {
        const ScaleSource scales{scale_data_.get(), cfg_.scale_type, groups_};
        if (auto status = GatherSlotScales(scales, *scale, ids, count); !status.ok()) {
            return status;
        }
        scale->SetCacheStatus(0u);
    }
    LogMainInput(slot, scale, ids, count);
    return Status::SUCCESS;
}

void TextEmbedding::LogMainInput(ITensorBuffer& slot, ITensorBuffer* scale_slot, const TokenId* ids, size_t count) const
{
    // 调试：打印查表结果（input_embed 工位刚写入的行向量；含 id 便于对位）
    {
        const void* dst = slot.GetData();
        const auto slot_type = slot.GetTensorDesc().dataType;
        const size_t cols = std::min(cfg_.hidden_dim, detail::DUMP_COLS);
        CANN_LLM_LOGD("embedding.fill_inputs: Embedding lookup done, count=%zu, hidden=%zu, "
                      "dtype=%s, table_type=%d",
                      count, cfg_.hidden_dim, DataTypeName(slot_type), static_cast<int>(cfg_.table_type));
        const size_t rows = std::min(count, detail::DUMP_ROWS);
        for (size_t i = 0; i < rows; ++i) {
            CANN_LLM_LOGD("embedding.fill_inputs: token[%zu] id=%u, head=[%s]", i, ids[i],
                          FormatElems(dst, slot_type, i * cfg_.hidden_dim, cols).c_str());
        }
        if (cfg_.scale_type != EmbeddingScaleType::None) {
            const size_t sc = std::min(groups_, detail::DUMP_COLS);
            CANN_LLM_LOGD("embedding.fill_inputs: token[0] scales(head %zu)=[%s]", sc,
                          FormatElems(scale_slot->GetData(), scale_slot->GetTensorDesc().dataType, 0, sc).c_str());
        }
    }
}

// ── per_layer_token_identity 落位（§5.3；沿 Embedding 路径落位风格）──
Status TextEmbedding::FillTokenIdentitySlot_(const std::vector<std::shared_ptr<ITensorBuffer>>& inputs,
                                             const std::unordered_map<std::string, size_t>& name_index,
                                             const TokenId* ids, size_t count)
{
    if (!identity_loaded_) {
        return Status(); // 未启用（零行为变化，旧图/未配置）
    }

    const EmbeddingConfig& ic = identity_cfg_;

    // 工位查找（工位缺失 = 图不带该输入，非本能力管辖 → NOT_FOUND）
    auto it = name_index.find(kTokenIdentitySlotName);
    if (it == name_index.end() || it->second >= inputs.size()) {
        return Status(Status::NOT_FOUND);
    }
    const auto& slot = inputs[it->second];
    if (!slot || slot->GetData() == nullptr) {
        return Status(Status::INVALID_ARGUMENT);
    }
    const DataType slot_type = slot->GetTensorDesc().dataType;
    if (!detail::ConversionSupported(ic.token_identity_type, slot_type) ||
        !SlotHasRows(*slot, count, ic.token_identity_row_width, detail::SlotElemSize(slot_type))) {
        return Status::INVALID_ARGUMENT;
    }
    std::shared_ptr<ITensorBuffer> scale;
    const auto pos = FindIdentityScaleSlot(name_index);
    if (ic.token_identity_scale_type != EmbeddingScaleType::None ||
        (ic.token_identity_type == EmbeddingType::Bf16 && pos != name_index.end())) {
        const auto index = pos == name_index.end() ? inputs.size() : pos->second;
        if (auto status = ResolveScaleSlot(inputs, index, count, 1, ic.token_identity_scale_type, scale);
            !status.ok()) {
            return status;
        }
    }
    return FillIdentityTable(*slot, scale.get(), ids, count);
}

Status TextEmbedding::FillIdentityTable(ITensorBuffer& slot, ITensorBuffer* scale, const TokenId* ids, size_t count)
{
    const auto& config = identity_cfg_;
    if (!ValidTokenIds(ids, count, config.vocab_size)) {
        return Status::INVALID_ARGUMENT;
    }
    const RowSource rows{*identity_source_, config.token_identity_type, config.token_identity_row_width,
                         identity_row_bytes_};
    if (auto status = WriteTableRows(rows, slot, ids, count); !status.ok()) {
        return status;
    }
    if (scale != nullptr) {
        const ScaleSource scales{identity_scale_data_.get(), config.token_identity_scale_type, 1};
        if (auto status = GatherSlotScales(scales, *scale, ids, count); !status.ok()) {
            return status;
        }
    }
    LogIdentityInput(slot, scale, ids, count);
    return Status::SUCCESS;
}

void TextEmbedding::LogIdentityInput(ITensorBuffer& slot, ITensorBuffer* scale_slot, const TokenId* ids,
                                     size_t count) const
{
    const auto& ic = identity_cfg_;
    const auto width = ic.token_identity_row_width;
    // 调试：打印查表结果（per_layer_token_identity 工位刚写入；含 id 便于对位）
    {
        const void* dst = slot.GetData();
        const auto slot_type = slot.GetTensorDesc().dataType;
        const size_t cols = std::min(width, detail::DUMP_COLS);
        CANN_LLM_LOGD("embedding.fill_identity: identity lookup done, count=%zu, width=%zu, "
                      "dtype=%s, type=%d",
                      count, width, DataTypeName(slot_type), static_cast<int>(ic.token_identity_type));
        const size_t rows = std::min(count, detail::DUMP_ROWS);
        for (size_t i = 0; i < rows; ++i) {
            CANN_LLM_LOGD("embedding.fill_identity: token[%zu] id=%u, head=[%s]", i, ids[i],
                          FormatElems(dst, slot_type, i * width, cols).c_str());
        }
        if (scale_slot != nullptr) {
            CANN_LLM_LOGD("embedding.fill_identity: token[0] scale=[%s]",
                          FormatElems(scale_slot->GetData(), scale_slot->GetTensorDesc().dataType, 0, 1).c_str());
        }
    }
}

EmbeddingType TextEmbedding::TableType() const
{
    return loaded_ ? cfg_.table_type : EmbeddingType::Fp32; // 哨兵 + Loaded() 判别
}

EmbeddingLoadMode TextEmbedding::LoadMode() const
{
    return loaded_ ? cfg_.load_mode : EmbeddingLoadMode::InMemory; // 哨兵
}

bool TextEmbedding::Loaded() const { return loaded_; }

bool TextEmbedding::IdentityLoaded() const { return identity_loaded_; }

void TextEmbedding::AdviseDropPageCache() const noexcept
{
    if (source_) {
        source_->AdviseDropPageCache();
    }
    if (identity_source_) {
        identity_source_->AdviseDropPageCache();
    }
}

} // namespace cann_local_lm::engine
