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
#include "securec.h"

#include "infra/log.h"
#include "utils/data_type_utils.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <new>
#include <string>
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
    }
    return 0;
}

size_t ScaleElemSize(EmbeddingScaleType t)
{
    switch (t) {
        case EmbeddingScaleType::Fp32:
            return 4;
        case EmbeddingScaleType::Fp16:
            return 2;
        case EmbeddingScaleType::None:
            return 0;
    }
    return 0;
}

/// 工位/tokenId 工位的元素大小（全 dtype 覆盖，未知 → 0）。
size_t SlotElemSize(DataType t) { return DataTypeElemSize(t); }

// ── M-03：转换矩阵（SPEC §4.1.4 唯一权威的代码落点）────────────────────────
/// 同型 = 直接字节拷贝；Fp16→FLOAT32、Int8→FLOAT16/FLOAT32 = 值展开；
/// 其余（含 Int4，U-3）不支持。
bool ConversionSupported(EmbeddingType src, DataType dst)
{
    switch (src) {
        case EmbeddingType::Fp32:
            return dst == DataType::FLOAT32;
        case EmbeddingType::Bf16:
            return dst == DataType::BFLOAT16;
        case EmbeddingType::Fp16:
            return dst == DataType::FLOAT16 || dst == DataType::FLOAT32;
        case EmbeddingType::Int8:
            return dst == DataType::INT8 || dst == DataType::FLOAT16 || dst == DataType::FLOAT32;
        case EmbeddingType::Int4:
            return false; // U-3
    }
    return false;
}

/// 行数据转换：纯值展开（不乘 scale，D-01）。同型 memcpy。
Status CopyEmbeddingBytes(void* dst, const void* src, size_t bytes)
{
    return bytes == 0 || memcpy_s(dst, bytes, src, bytes) == EOK ? Status::SUCCESS : Status::FAILURE;
}

Status ConvertRows(const void* src, EmbeddingType src_type, void* dst, DataType dst_type, size_t elem_count)
{
    if (src == nullptr || dst == nullptr) {
        return Status(Status::INVALID_ARGUMENT);
    }
    if (!ConversionSupported(src_type, dst_type)) {
        return Status(Status::INVALID_ARGUMENT);
    }

    if (src_type == EmbeddingType::Fp32) { // 同型 memcpy
        return CopyEmbeddingBytes(dst, src, elem_count * 4);
    } else if (src_type == EmbeddingType::Bf16) {
        return CopyEmbeddingBytes(dst, src, elem_count * sizeof(uint16_t));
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
        uint64_t file_offset;
        size_t row_bytes;
        size_t rows;
        bool require_exact;
        uint64_t file_size_expect = 0;
    };
    static Status Create(const std::string& path, const Segment& segment, std::unique_ptr<TableSource>* out);
    ~MmapTableSource() override
    {
        if (map_ != nullptr) {
            ::munmap(map_, len_);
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

private:
    // 私有构造：建源唯经静态工厂 Create（校验序/madvise 集中于工厂）
    MmapTableSource(void* map, size_t len, size_t map_head, size_t row_bytes)
        : map_(map), len_(len), map_head_(map_head), row_bytes_(row_bytes)
    {}

    void* map_;       // RAII：Create 建立映射、析构 munmap
    size_t len_;      // 映射长（map_head + 段长，向上页取整后）
    size_t map_head_; // 段头在映射内的页内偏移（file_offset % PAGE）
    size_t row_bytes_;
};

class FlashTableSource final : public TableSource {
public:
    FlashTableSource(int fd, size_t row_bytes, uint64_t file_offset = 0)
        : fd_(fd), row_bytes_(row_bytes), file_offset_(file_offset)
    {}
    ~FlashTableSource() override
    {
        if (fd_ >= 0) {
            ::close(fd_);
        }
    }
    FlashTableSource(const FlashTableSource&) = delete;
    FlashTableSource& operator=(const FlashTableSource&) = delete;

    Status ReadRow(TokenId id, void* dst) const override;
    size_t RowBytes() const override { return row_bytes_; }
    const void* RowPtr(TokenId) const override { return nullptr; }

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
    int fd = ::open(path.c_str(), O_RDONLY);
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
    ::close(fd); // 映射建立后 fd 即可关（映射生命周期独立于 fd）
    if (map == MAP_FAILED) {
        return Status(Status::FAILURE);
    }
#ifdef MADV_SEQUENTIAL
    ::madvise(map, map_len, MADV_SEQUENTIAL); // 内核顺序预读替代 stream 两跳
#endif
    out->reset(new MmapTableSource(map, map_len, map_head, row_bytes));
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
    ssize_t n = ::pread(fd_, dst, row_bytes_, static_cast<off_t>(off));
    if (n < 0 || static_cast<size_t>(n) != row_bytes_) {
        return Status(Status::FAILURE); // 运行期损坏（截断/I/O），U-7
    }
    return Status();
#endif
}

} // namespace detail

// ═══════════════════════ M-01 façade ═══════════════════════════════════════

TextEmbedding::TextEmbedding() = default;
TextEmbedding::~TextEmbedding() = default;

TextEmbedding::TextEmbedding(TextEmbedding&& other) noexcept
    : source_(std::move(other.source_)),
      scale_data_(std::move(other.scale_data_)),
      cfg_(std::move(other.cfg_)),
      row_bytes_(other.row_bytes_),
      groups_(other.groups_),
      loaded_(other.loaded_),
      identity_source_(std::move(other.identity_source_)),
      identity_scale_data_(std::move(other.identity_scale_data_)),
      identity_cfg_(std::move(other.identity_cfg_)),
      identity_row_bytes_(other.identity_row_bytes_),
      identity_loaded_(other.identity_loaded_)
{
    other.loaded_ = false; // 移动后原对象置未加载态（DESIGN M-01 §3）
    other.identity_loaded_ = false;
}

TextEmbedding& TextEmbedding::operator=(TextEmbedding&& other) noexcept
{
    if (this != &other) {
        source_ = std::move(other.source_);
        scale_data_ = std::move(other.scale_data_);
        cfg_ = std::move(other.cfg_);
        row_bytes_ = other.row_bytes_;
        groups_ = other.groups_;
        loaded_ = other.loaded_;
        other.loaded_ = false;

        identity_source_ = std::move(other.identity_source_);
        identity_scale_data_ = std::move(other.identity_scale_data_);
        identity_cfg_ = std::move(other.identity_cfg_);
        identity_row_bytes_ = other.identity_row_bytes_;
        identity_loaded_ = other.identity_loaded_;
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
    } else if (type == "bf16") {
        out->table_type = EmbeddingType::Bf16;
    } else if (type == "int8") {
        out->table_type = EmbeddingType::Int8;
    } else if (type == "int4") {
        out->table_type = EmbeddingType::Int4;
    } else {
        return Status(Status::INVALID_ARGUMENT); // 未知/缺失（TC_113）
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

Status EmbeddingConfig::FromSection(const std::string& weights, const std::string& type, const std::string& scale_type,
                                    const std::string& quant_mode, const std::string& load_mode,
                                    const std::string& identity_type, const std::string& identity_scale_type,
                                    size_t vocab_size, size_t hidden_dim, EmbeddingConfig* out)
{
    if (out == nullptr) {
        return Status(Status::INVALID_ARGUMENT);
    }
    *out = EmbeddingConfig{};
    out->vocab_size = vocab_size;
    out->hidden_dim = hidden_dim;

    // ── 主表（embedding_weights 单文件）：空 = "不加载"信号（tokenId 部署形态），
    //    主表字段不解析；identity 读取类型仍须解析（配置层独立——identity 数据
    //    与主表同一文件，启用由图工位判定；TokenId 形态下 host 查表/加载由
    //    pipeline 按 Loaded() 门控跳过）──
    if (const auto status = ParseMainSection({weights, type, scale_type, quant_mode, load_mode}, out); !status.ok()) {
        return status;
    }
    return ParseIdentitySection(identity_type, identity_scale_type, out);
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

Status TextEmbedding::Gather(const TokenId* ids, size_t count, std::shared_ptr<ITensorBuffer> out_embed,
                             std::shared_ptr<ITensorBuffer> out_scales) const
{
    if (!loaded_) {
        return Status(Status::INVALID_STATE); // TC_106
    }
    if (count == 0) {
        return Status(); // TC_201
    }
    if (ids == nullptr) {
        return Status(Status::INVALID_ARGUMENT); // TC_110
    }
    if (!out_embed || out_embed->GetData() == nullptr || out_embed->GetSize() < count * row_bytes_) {
        return Status(Status::INVALID_ARGUMENT); // TC_109/TC_112
    }

    const size_t scale_elem = detail::ScaleElemSize(cfg_.scale_type);
    const bool has_scale = cfg_.scale_type != EmbeddingScaleType::None;
    if (has_scale &&
        (!out_scales || out_scales->GetData() == nullptr || out_scales->GetSize() < count * groups_ * scale_elem)) {
        return Status(Status::INVALID_ARGUMENT); // TC_109/TC_112
    }

    // 先全量校验 ids 再拷贝（整批拒绝，不部分产出——TC_105）
    for (size_t i = 0; i < count; ++i) {
        if (ids[i] >= cfg_.vocab_size) {
            return Status(Status::INVALID_ARGUMENT);
        }
    }

    auto* embed_dst = static_cast<char*>(out_embed->GetData());
    for (size_t i = 0; i < count; ++i) {
        Status st = source_->ReadRow(ids[i], embed_dst + i * row_bytes_);
        if (!st.ok()) {
            return st; // TC_111（FAILURE）
        }
    }

    if (has_scale) {
        const char* scale_src = scale_data_.get();
        auto* scale_dst = static_cast<char*>(out_scales->GetData());
        const size_t row_scale_bytes = groups_ * scale_elem;
        for (size_t i = 0; i < count; ++i) {
            const size_t offset = i * row_scale_bytes;
            if (memcpy_s(scale_dst + offset, out_scales->GetSize() - offset,
                         scale_src + static_cast<size_t>(ids[i]) * row_scale_bytes, row_scale_bytes) != EOK) {
                return Status::FAILURE;
            }
        }
    }
    return Status();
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

bool ValidTokenIds(const TokenId* ids, size_t count, size_t vocabSize)
{
    return std::all_of(ids, ids + count, [vocabSize](TokenId id) { return id < vocabSize; });
}

Status WriteTableRows(const RowSource& source, ITensorBuffer& slot, const TokenId* ids, size_t count)
{
    const auto dtype = slot.GetTensorDesc().dataType;
    auto* dst = static_cast<char*>(slot.GetData());
    const auto rowBytes = source.width * detail::SlotElemSize(dtype);
    std::vector<char> staging;
    for (size_t i = 0; i < count; ++i) {
        const void* row = source.table.RowPtr(ids[i]);
        if (!row) {
            if (staging.empty()) {
                staging.resize(source.bytesPerRow);
            }
            const auto status = source.table.ReadRow(ids[i], staging.data());
            if (!status.ok()) {
                return status;
            }
            row = staging.data();
        }
        const auto status = detail::ConvertRows(row, source.dtype, dst + i * rowBytes, dtype, source.width);
        if (!status.ok()) {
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

Status TextEmbedding::FillMainTable(ITensorBuffer& slot, ITensorBuffer* scale, const TokenId* ids, size_t count)
{
    if (!ValidTokenIds(ids, count, cfg_.vocab_size)) {
        return Status::INVALID_ARGUMENT;
    }
    const RowSource rows{*source_, cfg_.table_type, cfg_.hidden_dim, row_bytes_};
    if (auto status = WriteTableRows(rows, slot, ids, count); !status.ok()) {
        return status;
    }
    if (scale) {
        const ScaleSource scales{scale_data_.get(), cfg_.scale_type, groups_};
        if (auto status = GatherSlotScales(scales, *scale, ids, count); !status.ok()) {
            return status;
        }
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
    if (scale) {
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
        if (scale_slot) {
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

} // namespace cann_local_lm::engine
