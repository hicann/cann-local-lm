// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "core/component/tokenizer/tokenizer.h"

#include "infra/log.h"

#include <nlohmann/json.hpp>

#include <sys/stat.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

namespace cann_local_lm::engine {

// ── tokenizer.json SAX 解析器（D-09：nlohmann 流式，控制大文件内存）────────
// 仅捕获模块所需字段：model.type/byte_fallback/unk_token、model.vocab、
// model.merges、added_tokens[]、normalizer(Replace 型)。其余子树跳过。
// 注：Qwen 实物 vocab 为 dict（id 连续 0..N-1）、added_tokens 追加式（id > base）；
// gemma4 实物 added_tokens 为 base 内联式（id 落在 base 范围内，属既有条目的
// special 标记）——两种形态统一按 overlay 处理（added 优先，允许同 id 同内容）。
namespace {

class TokenizerJsonSax {
public:
    // nlohmann SAX 接口
    bool null();
    bool boolean(bool v);
    bool number_integer(std::int64_t v) { return HandleNumber(v); }
    bool number_unsigned(std::uint64_t v) { return HandleNumber(static_cast<std::int64_t>(v)); }
    bool number_float(double, const std::string&) { return true; }
    bool string(std::string& v);
    bool binary(nlohmann::json::binary_t&) { return true; }
    bool start_object(std::size_t);
    bool key(std::string& k);
    bool end_object();
    bool start_array(std::size_t);
    bool end_array();
    bool parse_error(std::size_t, const std::string&, const nlohmann::detail::exception&)
    {
        parse_ok_ = false;
        return false;
    }

    // 结果访问
    bool parse_ok() const { return parse_ok_; }
    const std::vector<std::pair<std::string, std::int64_t>>& added_tokens() const { return added_tokens_; }
    const std::vector<std::int64_t>& special_ids() const { return special_ids_; }
    const std::vector<std::string>& merges_raw() const { return merges_raw_; } // 字符串格式
    const std::vector<std::pair<std::string, std::string>>& merge_pairs() const
    {
        return merge_pairs_; // 数组格式
    }
    const std::vector<std::pair<std::string, std::int64_t>>& vocab_pairs() const { return vocab_pairs_; }
    const std::string& model_type() const { return model_type_; }
    bool byte_fallback() const { return byte_fallback_; }
    const std::string& unk_token() const { return unk_token_; }
    const std::string& normalizer_type() const { return normalizer_type_; }
    const std::string& normalizer_pattern() const { return normalizer_pattern_; }
    const std::string& normalizer_content() const { return normalizer_content_; }
    void ClearTransient() noexcept
    {
        std::vector<std::pair<std::string, std::int64_t>>().swap(added_tokens_);
        std::vector<std::int64_t>().swap(special_ids_);
        std::vector<std::pair<std::string, std::int64_t>>().swap(vocab_pairs_);
        std::vector<std::string>().swap(merges_raw_);
        std::vector<std::pair<std::string, std::string>>().swap(merge_pairs_);
        std::vector<std::string>().swap(merge_pair_);
    }

private:
    bool HandleNumber(std::int64_t v);
    void ReadModelKey(const std::string& k);
    void ReadRootKey(const std::string& k);

    // 进入跳过态：未识别键的子树整体丢弃。
    // 退出规则（外审 F-05 修复）：仅 end_object/end_array 递减深度；
    // 标量事件在 depth==0 时（值为标量）立即退出，depth>0（嵌套容器内）忽略——
    // 若标量也递减，嵌套对象内部的标量会提前耗尽深度导致误退（外审实证）。
    void EnterSkip()
    {
        skip_return_ = state_;
        skip_depth_ = 0;
        state_ = State::Skip;
    }
    void ExitSkipOnScalar()
    { // 未识别键的值为标量：消费即退出
        if (skip_depth_ == 0) {
            state_ = skip_return_;
        }
    }
    void ExitSkipOnEnd()
    { // 容器结束：递减深度，归零退出
        if (skip_depth_ > 0) {
            --skip_depth_;
        }
        if (skip_depth_ == 0) {
            state_ = skip_return_;
        }
    }

    enum class State {
        Root,
        RootKeyAdded,
        RootKeyModel,
        RootKeyNormalizer,
        AddedElem,
        AddedId,
        AddedContent,
        AddedSpecial,
        Model,
        ModelType,
        ModelByteFallback,
        ModelUnk,
        Vocab,
        VocabValue,
        Merges,
        MergesItem,
        MergesPair,
        Normalizer,
        NormalizerType,
        NormalizerContent,
        NormalizerPatternObj,
        NormalizerPattern,
        Skip,
    };
    State state_ = State::Root;
    State skip_return_ = State::Root;
    std::size_t skip_depth_ = 0;
    bool parse_ok_ = true;

    std::int64_t added_id_ = -1;
    std::string added_content_;
    bool added_special_ = false;
    std::vector<std::pair<std::string, std::int64_t>> added_tokens_;
    std::vector<std::int64_t> special_ids_;

    std::string vocab_key_;
    std::vector<std::pair<std::string, std::int64_t>> vocab_pairs_;
    std::vector<std::string> merges_raw_;
    std::vector<std::pair<std::string, std::string>> merge_pairs_; // 数组格式（免拼接）
    std::vector<std::string> merge_pair_;                          // 数组格式 merges 的当前二元组

    std::string model_type_;
    bool byte_fallback_ = false;
    std::string unk_token_;
    std::string normalizer_type_;
    std::string normalizer_pattern_;
    std::string normalizer_content_;
};

bool TokenizerJsonSax::null()
{
    if (state_ == State::Skip) {
        ExitSkipOnScalar();
        return true;
    }
    // 已识别键的 null 值（"normalizer": null、"unk_token": null 等）→ 统一回退父态
    switch (state_) {
        case State::RootKeyAdded:
        case State::RootKeyModel:
        case State::RootKeyNormalizer:
            state_ = State::Root;
            break;
        case State::AddedId:
        case State::AddedContent:
        case State::AddedSpecial:
            state_ = State::AddedElem;
            break;
        case State::ModelType:
        case State::ModelByteFallback:
        case State::ModelUnk:
            state_ = State::Model;
            break;
        case State::VocabValue:
            state_ = State::Vocab;
            break;
        case State::NormalizerType:
        case State::NormalizerContent:
            state_ = State::Normalizer;
            break;
        case State::NormalizerPattern:
            state_ = State::NormalizerPatternObj;
            break;
        default:
            break;
    }
    return true;
}

bool TokenizerJsonSax::boolean(bool v)
{
    if (state_ == State::Skip) {
        ExitSkipOnScalar();
        return true;
    }
    if (state_ == State::AddedSpecial) {
        added_special_ = v;
        state_ = State::AddedElem;
    } else if (state_ == State::ModelByteFallback) {
        byte_fallback_ = v;
        state_ = State::Model;
    }
    return true;
}

bool TokenizerJsonSax::string(std::string& v)
{
    if (state_ == State::Skip) {
        ExitSkipOnScalar();
        return true;
    }
    switch (state_) {
        case State::ModelType:
            model_type_ = v;
            state_ = State::Model;
            break;
        case State::ModelUnk:
            unk_token_ = v;
            state_ = State::Model;
            break;
        case State::AddedContent:
            added_content_ = v;
            state_ = State::AddedElem;
            break;
        case State::MergesItem:
            merges_raw_.push_back(v);
            break; // 字符串格式 "A B"
        case State::MergesPair:
            merge_pair_.push_back(v);
            break; // 数组格式 ["A","B"]
        case State::NormalizerType:
            normalizer_type_ = v;
            state_ = State::Normalizer;
            break;
        case State::NormalizerContent:
            normalizer_content_ = v;
            state_ = State::Normalizer;
            break;
        case State::NormalizerPattern:
            normalizer_pattern_ = v;
            state_ = State::NormalizerPatternObj;
            break;
        default:
            break; // 其余字符串（version 等）丢弃
    }
    return true;
}

bool TokenizerJsonSax::start_object(std::size_t)
{
    if (state_ == State::Skip) {
        ++skip_depth_;
        return true;
    }
    switch (state_) {
        case State::RootKeyAdded:
            state_ = State::AddedElem;
            break;
        case State::RootKeyModel:
            state_ = State::Model;
            break;
        case State::RootKeyNormalizer:
            state_ = State::Normalizer;
            break;
        case State::NormalizerPatternObj:
            break; // pattern 对象内层，保持
        default:
            break;
    }
    return true;
}

void TokenizerJsonSax::ReadModelKey(const std::string& k)
{
    if (k == "type") {
        state_ = State::ModelType;
    } else if (k == "byte_fallback") {
        state_ = State::ModelByteFallback;
    } else if (k == "unk_token") {
        state_ = State::ModelUnk;
    } else if (k == "vocab") {
        state_ = State::Vocab;
    } else if (k == "merges") {
        state_ = State::Merges;
    } else {
        EnterSkip(); // ignore_merges/dropout/continuing_subword 等跳过
    }
}

void TokenizerJsonSax::ReadRootKey(const std::string& k)
{
    if (k == "added_tokens") {
        state_ = State::RootKeyAdded;
    } else if (k == "model") {
        state_ = State::RootKeyModel;
    } else if (k == "normalizer") {
        state_ = State::RootKeyNormalizer;
    } else if (!k.empty()) {
        EnterSkip(); // version/truncation/padding/pre_tokenizer/... 跳过
    }
}

bool TokenizerJsonSax::key(std::string& k)
{
    if (state_ == State::Skip) {
        return true;
    }
    switch (state_) {
        case State::Root:
            ReadRootKey(k);
            break;
        case State::AddedElem:
            if (k == "id") {
                state_ = State::AddedId;
            } else if (k == "content") {
                state_ = State::AddedContent;
            } else if (k == "special") {
                state_ = State::AddedSpecial;
            } else {
                EnterSkip(); // lstrip/rstrip/single_word/normalized 等跳过
            }
            break;
        case State::Model:
            ReadModelKey(k);
            break;
        case State::Vocab:
            vocab_key_ = k;
            state_ = State::VocabValue;
            break;
        case State::Normalizer:
            if (k == "type") {
                state_ = State::NormalizerType;
            } else if (k == "content") {
                state_ = State::NormalizerContent;
            } else if (k == "pattern") {
                state_ = State::NormalizerPatternObj;
            } else {
                EnterSkip();
            }
            break;
        case State::NormalizerPatternObj:
            if (k == "String") {
                state_ = State::NormalizerPattern;
            } else {
                EnterSkip(); // Regex 类型 pattern（本模块不实现）跳过
            }
            break;
        default:
            break;
    }
    return true;
}

bool TokenizerJsonSax::end_object()
{
    if (state_ == State::Skip) {
        ExitSkipOnEnd();
        return true;
    }
    switch (state_) {
        case State::AddedElem:
            if (added_id_ >= 0) {
                added_tokens_.emplace_back(added_content_, added_id_);
                if (added_special_) {
                    special_ids_.push_back(added_id_);
                }
            }
            added_id_ = -1;
            added_content_.clear();
            added_special_ = false;
            state_ = State::RootKeyAdded; // 数组内继续或由 end_array 收尾
            break;
        case State::Vocab:
            state_ = State::Model;
            break;
        case State::Model:
            state_ = State::Root;
            break;
        case State::Normalizer:
            state_ = State::Root;
            break;
        case State::NormalizerPatternObj:
            state_ = State::Normalizer;
            break;
        default:
            break;
    }
    return true;
}

bool TokenizerJsonSax::start_array(std::size_t)
{
    if (state_ == State::Skip) {
        ++skip_depth_;
        return true;
    }
    if (state_ == State::Merges) {
        state_ = State::MergesItem;
    } else if (state_ == State::MergesItem) {
        // 数组格式 merges：元素为 ["A","B"] 二元组（tokenizers≥0.20 保存形态）
        merge_pair_.clear();
        state_ = State::MergesPair;
    }
    // RootKeyAdded（added_tokens 数组）保持，元素对象由 start_object 处理
    return true;
}

bool TokenizerJsonSax::end_array()
{
    if (state_ == State::Skip) {
        ExitSkipOnEnd();
        return true;
    }
    if (state_ == State::MergesPair) {
        if (merge_pair_.size() == 2) {
            // 数组格式直接产出 pair（F-04：免拼接，token 含空格也不失真）
            merge_pairs_.emplace_back(std::move(merge_pair_[0]), std::move(merge_pair_[1]));
        }
        merge_pair_.clear();
        state_ = State::MergesItem;
    } else if (state_ == State::MergesItem) {
        state_ = State::Model;
    } else if (state_ == State::RootKeyAdded) {
        state_ = State::Root;
    }
    return true;
}

bool TokenizerJsonSax::HandleNumber(std::int64_t v)
{
    if (state_ == State::Skip) {
        ExitSkipOnScalar();
        return true;
    }
    if (state_ == State::AddedId) {
        added_id_ = v; // int64 原样保存，范围校验在 load 期（F-01）
        state_ = State::AddedElem;
    } else if (state_ == State::VocabValue && !vocab_key_.empty()) {
        vocab_pairs_.emplace_back(vocab_key_, v);
        state_ = State::Vocab;
    }
    return true;
}

} // namespace

// ── L4 .bincache sidecar（perf_optimize.md §3.4）──────────────────────────────
// 二进制缓存：紧邻 tokenizer.json 的 "<json>.bincache"。收益 = 二次启动起
// 绕过 SAX+hash 构建（262K 词表 ~870ms → 顺序 read + 容器批量填充 ~百 ms 级）。
// 正确性由回退保证：一致性键（magic+version+源 size+mtime）任一不符、或读取
// 中途任何失败 ⇒ 整包丢弃走 JSON 全量（行为 = 现状）。缓存装载走与 JSON 完全
// 相同的构建+校验管道（仅输入源不同），使结构合法性（F-01 上界/双向映射冲突
// 拒/merges 交叉校验）在缓存面同样成立——被篡改/位漂的缓存最坏以失败告终回
// 退，不产 polluted 字表。first-run 落盘失败（只读分区）静默——第二次启动
// 照走 JSON。
// 运维开关（2026-10-30 反转为默认关，opt-in）：env `CANN_LM_TOKENIZER_
// BINCACHE` 显式开启缓存面——设置且非 "0" 才试命中+落盘；未设/显式 "0" =
// JSON 直载（= L4 合入前的基线行为：sidecar 不读不写，部署目录零副作用）。
// 归因：缓存收益仅在"目录持久、多次启动"形态成立——"开机整目录还原"形态
// 下缓存每次被抹，miss 态反而比无缓存多付 Serialize 16.5MB 写（真机实测
// miss 1267ms > 基线 925.6ms，perf_optimize.md §6.4），且默认开会令未受益
// 部署凭空多出 sidecar 文件。故默认走 JSON 直载，确知目录持久的部署显式开。

namespace {

// 头部 POD 定长、字段显式逐段 r/w（不做整 struct memcpy——规避 padding 布局
// 与字节序假设落盘；段间无 alignment 要求，r/w 全部经 helper）。
constexpr char CACHE_MAGIC[8] = {'C', 'L', 'M', 'V', 'B', 'I', 'N', '1'};
constexpr std::uint32_t CACHE_VERSION = 1;

/// 缓存面总开关（env CANN_LM_TOKENIZER_BINCACHE，默认关/opt-in）：设置且
/// 非"0"即开——运维侧 export 任意非空值即开，显式 ="0" 关闭。取值语义与
/// debug_tensor_dump 的"非空即设"对齐（"0"为显式关）。每次 load 各查一次
/// 不缓存——load 一生一次，无热路径开销。
bool BincacheEnabled()
{
    const char* v = std::getenv("CANN_LM_TOKENIZER_BINCACHE");
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

// 源文件一致性键（mtime 以 st_mtime 秒粒度——同秒内改写由 size 兜底；部署
// 产物 mtime 由镜像/OTA 整目录替换，粒度足够）
bool SourceKey(const std::filesystem::path& json_path, std::uint64_t* size, std::int64_t* mtime)
{
    struct stat sb {};
    if (::stat(json_path.c_str(), &sb) != 0) {
        return false;
    }
    // fit：fs::file_size() 返回 uintmax_t（host 64 位），st_size 为有符号——
    // 双向入宽符号统一后再写缓存头
    *size = static_cast<std::uint64_t>(sb.st_size);
    *mtime = static_cast<std::int64_t>(sb.st_mtime);
    return true;
}

bool WriteU32(std::ostream& out, std::uint32_t v)
{
    return static_cast<bool>(out.write(reinterpret_cast<const char*>(&v), 4));
}
bool ReadU32(std::istream& in, std::uint32_t* v) { return static_cast<bool>(in.read(reinterpret_cast<char*>(v), 4)); }
bool WriteI64(std::ostream& out, std::int64_t v)
{
    return static_cast<bool>(out.write(reinterpret_cast<const char*>(&v), 8));
}
bool ReadI64(std::istream& in, std::int64_t* v) { return static_cast<bool>(in.read(reinterpret_cast<char*>(v), 8)); }
bool WriteStr(std::ostream& out, const std::string& s)
{
    if (s.size() > 0xFFFFFFFFu) {
        return false;
    }
    if (!WriteU32(out, static_cast<std::uint32_t>(s.size()))) {
        return false;
    }
    return static_cast<bool>(out.write(s.data(), static_cast<std::streamsize>(s.size())));
}
bool ReadStr(std::istream& in, std::string* s)
{
    std::uint32_t n = 0;
    if (!ReadU32(in, &n)) {
        return false;
    }
    s->assign(n, '\0');
    if (n == 0) {
        return true;
    }
    in.read(s->data(), static_cast<std::streamsize>(n));
    return static_cast<std::size_t>(in.gcount()) == static_cast<std::size_t>(n);
}

/// 键位回填（load 落缓存成功路径）：头部 offset 12（8 magic + 4 version）起
/// 12 字（u32 lo + u32 hi + i64 mtime）。半写窗口安全：truncate 起步首 8 字
/// 即零 → magic 失配拒；本函数执行前（键位为零）对任何真实源恒失配拒。
void PlugKey(const std::filesystem::path& cache_path, std::uint64_t size, std::int64_t mtime)
{
    std::ofstream f(cache_path, std::ios::binary | std::ios::in);
    if (!f) {
        return;
    }
    f.seekp(12, std::ios::beg);
    WriteU32(f, static_cast<std::uint32_t>(size));
    WriteU32(f, static_cast<std::uint32_t>(size >> 32));
    WriteI64(f, mtime);
}

} // namespace

bool VocabStore::WriteCacheTables(std::ofstream& out) const
{
    for (const auto& [lit, id] : tok2id_) {
        if (!WriteStr(out, lit) || !WriteU32(out, static_cast<std::uint32_t>(id))) {
            return false;
        }
    }
    for (const auto& s : id2tok_) {
        if (!WriteStr(out, s)) {
            return false;
        }
    }
    for (const auto& [a, b] : merges_) {
        if (!WriteStr(out, a) || !WriteStr(out, b)) {
            return false;
        }
    }
    for (const auto& [lit, id] : added_tokens_) {
        if (!WriteStr(out, lit) || !WriteU32(out, static_cast<std::uint32_t>(id))) {
            return false;
        }
    }
    for (const int id : special_strip_ids_) {
        if (!WriteU32(out, static_cast<std::uint32_t>(id))) {
            return false;
        }
    }
    return true;
}

Status VocabStore::Serialize(const std::filesystem::path& cache_path) const
{
    // 落盘失败静默（load 分流点 (void)Serialize——只读分区/权限缺失为常态
    // 部署形态，缓存纯增益，不改变加载结果）。公开重载仅写数据段（键位补
    // 写由 load 分流点 TakeKey+PatchKey 完成——Serialize 不持 json 路径）。
    std::ofstream out(cache_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return Status::FAILURE;
    }

    out.write(CACHE_MAGIC, 8);
    WriteU32(out, CACHE_VERSION);
    WriteU32(out, 0); // source_size_lo 键位（load 分流点回填，见 PlugKey）
    WriteU32(out, 0); // source_size_hi
    WriteI64(out, 0); // source_mtime 键位
    WriteU32(out, static_cast<std::uint32_t>(tok2id_.size()));
    WriteU32(out, static_cast<std::uint32_t>(id2tok_.size()));
    WriteU32(out, static_cast<std::uint32_t>(merges_.size()));
    WriteU32(out, static_cast<std::uint32_t>(added_tokens_.size()));
    WriteU32(out, static_cast<std::uint32_t>(special_strip_ids_.size()));

    if (!WriteCacheTables(out)) {
        return Status::FAILURE;
    }
    if (!WriteStr(out, model_type_)) {
        return Status::FAILURE;
    }
    if (!out.write(reinterpret_cast<const char*>(&byte_fallback_), 1)) {
        return Status::FAILURE;
    }
    if (!WriteStr(out, unk_token_)) {
        return Status::FAILURE;
    }
    if (!out.write(reinterpret_cast<const char*>(&has_replace_normalizer_), 1)) {
        return Status::FAILURE;
    }
    if (!WriteStr(out, replace_normalizer_.first)) {
        return Status::FAILURE;
    }
    if (!WriteStr(out, replace_normalizer_.second)) {
        return Status::FAILURE;
    }
    out.flush();
    return out.good() ? Status::SUCCESS : Status::FAILURE;
}

namespace {

constexpr std::int64_t MAX_REASONABLE_TOKEN_ID = 10'000'000;

struct VocabLoadData {
    std::unordered_map<std::string, int> tok2id;
    std::vector<std::string> id2tok;
    std::vector<std::pair<std::string, std::string>> merges;
    std::vector<std::pair<std::string, int>> added_tokens;
    std::vector<int> special_strip_ids;
    std::string model_type;
    std::string unk_token;
    bool byte_fallback = false;
    bool has_replace_normalizer = false;
    std::pair<std::string, std::string> replace_normalizer;
};

struct CacheCounts {
    std::uint32_t vocab_num = 0;
    std::uint32_t id2tok_num = 0;
    std::uint32_t merge_num = 0;
    std::uint32_t added_num = 0;
    std::uint32_t special_num = 0;
};

bool ReadCacheKey(std::ifstream& in, std::uint64_t sourceSize, std::int64_t sourceMtime)
{
    char magic[8] = {};
    std::uint32_t version = 0;
    std::uint32_t sizeLow = 0;
    std::uint32_t sizeHigh = 0;
    std::int64_t mtime = 0;
    if (!in.read(magic, sizeof(magic)) || std::memcmp(magic, CACHE_MAGIC, sizeof(magic)) != 0 ||
        !ReadU32(in, &version) || version != CACHE_VERSION || !ReadU32(in, &sizeLow) || !ReadU32(in, &sizeHigh)) {
        return false;
    }
    const auto size = static_cast<std::uint64_t>(sizeLow) | (static_cast<std::uint64_t>(sizeHigh) << 32);
    return size == sourceSize && ReadI64(in, &mtime) && mtime == sourceMtime;
}

bool ReadCacheCounts(std::ifstream& in, CacheCounts& counts)
{
    return ReadU32(in, &counts.vocab_num) && ReadU32(in, &counts.id2tok_num) && ReadU32(in, &counts.merge_num) &&
           ReadU32(in, &counts.added_num) && ReadU32(in, &counts.special_num) && counts.vocab_num != 0 &&
           counts.id2tok_num != 0;
}

bool ReadCacheVocabulary(std::ifstream& in, const CacheCounts& counts, VocabLoadData& data)
{
    data.tok2id.reserve(counts.vocab_num);
    for (std::uint32_t i = 0; i < counts.vocab_num; ++i) {
        std::string lit;
        std::uint32_t id32 = 0;
        if (!ReadStr(in, &lit) || !ReadU32(in, &id32)) {
            return false;
        }
        if (id32 > static_cast<std::uint32_t>(MAX_REASONABLE_TOKEN_ID)) {
            return false;
        }
        if (!data.tok2id.emplace(std::move(lit), static_cast<int>(id32)).second) {
            return false; // 同一字面量双 id
        }
    }
    data.id2tok.reserve(counts.id2tok_num);
    for (std::uint32_t i = 0; i < counts.id2tok_num; ++i) {
        std::string s;
        if (!ReadStr(in, &s)) {
            return false;
        }
        data.id2tok.push_back(std::move(s));
    }
    if (data.id2tok.size() != counts.id2tok_num) {
        return false;
    }
    for (std::uint32_t i = 0; i < counts.id2tok_num; ++i) {
        // 同一 id 多字面量：非空字面量冲突拒；空串（gap id）放行——与 JSON
        // 路径 data.id2tok 空 gap 语义一致（id_to_token 对空串返回 nullopt）
        const std::string& s = data.id2tok[i];
        if (!s.empty() && !data.tok2id.count(s)) {
            return false;
        }
    }
    return true;
}

bool ReadCacheExtras(std::ifstream& in, const CacheCounts& counts, VocabLoadData& data)
{
    data.merges.reserve(counts.merge_num);
    for (std::uint32_t i = 0; i < counts.merge_num; ++i) {
        std::string a;
        std::string b;
        if (!ReadStr(in, &a) || !ReadStr(in, &b)) {
            return false;
        }
        data.merges.emplace_back(std::move(a), std::move(b));
    }
    data.added_tokens.reserve(counts.added_num);
    for (std::uint32_t i = 0; i < counts.added_num; ++i) {
        std::string lit;
        std::uint32_t id32 = 0;
        if (!ReadStr(in, &lit) || !ReadU32(in, &id32)) {
            return false;
        }
        if (id32 > static_cast<std::uint32_t>(MAX_REASONABLE_TOKEN_ID)) {
            return false;
        }
        data.added_tokens.emplace_back(std::move(lit), static_cast<int>(id32));
    }
    data.special_strip_ids.reserve(counts.special_num);
    for (std::uint32_t i = 0; i < counts.special_num; ++i) {
        std::uint32_t id32 = 0;
        if (!ReadU32(in, &id32)) {
            return false;
        }
        if (id32 > static_cast<std::uint32_t>(MAX_REASONABLE_TOKEN_ID)) {
            return false;
        }
        data.special_strip_ids.push_back(static_cast<int>(id32));
    }
    // 后置排序（缓存写出序未必有序——特殊集源序无序）
    std::sort(data.special_strip_ids.begin(), data.special_strip_ids.end());
    return true;
}

bool ValidateCacheTables(const CacheCounts& counts, const VocabLoadData& data)
{
    // data.merges 交叉校验（与 JSON 路径同构：引用 token 必在词表）
    for (const auto& [a, b] : data.merges) {
        if (!data.tok2id.count(a) || !data.tok2id.count(b)) {
            return false;
        }
    }
    // id 一致性：data.id2tok 非空槽位的 id 必须回查 data.tok2id 一致（防 id↔lit 翻转位
    // 漂——双表互证）
    for (std::uint32_t i = 0; i < counts.id2tok_num; ++i) {
        const std::string& s = data.id2tok[i];
        if (s.empty()) {
            continue;
        }
        auto it = data.tok2id.find(s);
        if (it == data.tok2id.end() || it->second != static_cast<int>(i)) {
            return false;
        }
    }

    return true;
}

bool ReadCacheMetadata(std::ifstream& in, VocabLoadData& data)
{
    // 尾部元信息
    std::uint8_t byte_fback_u8 = 0;
    std::uint8_t has_replace_u8 = 0;
    if (!ReadStr(in, &data.model_type)) {
        return false;
    }
    if (!in.read(reinterpret_cast<char*>(&byte_fback_u8), 1)) {
        return false;
    }
    if (!ReadStr(in, &data.unk_token)) {
        return false;
    }
    if (!in.read(reinterpret_cast<char*>(&has_replace_u8), 1)) {
        return false;
    }
    std::string pat;
    std::string rep;
    if (!ReadStr(in, &pat) || !ReadStr(in, &rep)) {
        return false;
    }
    // 尾字节之后必须恰为 EOF（防拼接到别的缓存的截断头+段组合通过校验）
    if (in.get() != std::istream::traits_type::eof()) {
        return false;
    }

    data.byte_fallback = byte_fback_u8 != 0;
    data.has_replace_normalizer = has_replace_u8 != 0;
    if (data.has_replace_normalizer && pat.empty()) {
        return false;
    }
    if (data.has_replace_normalizer) {
        data.replace_normalizer = {std::move(pat), std::move(rep)};
    }

    return true;
}

bool BuildBaseVocab(const TokenizerJsonSax& sax, VocabLoadData& data)
{
    // base vocab
    if (sax.vocab_pairs().empty()) {
        return false; // 空词表：结构非法
    }
    std::int64_t max_id = -1;
    for (const auto& [lit, id] : sax.vocab_pairs()) {
        if (id < 0 || id > MAX_REASONABLE_TOKEN_ID) {
            return false;
        }
        if (!data.tok2id.emplace(lit, static_cast<int>(id)).second) {
            return false; // 同一字面量双 id
        }
        max_id = std::max(max_id, id);
    }
    data.id2tok.assign(static_cast<size_t>(max_id) + 1, std::string());
    for (const auto& [lit, id] : sax.vocab_pairs()) {
        if (!data.id2tok[static_cast<size_t>(id)].empty()) {
            return false; // 同一 id 多字面量（vocab dict 内冲突）
        }
        data.id2tok[static_cast<size_t>(id)] = lit;
    }

    return true;
}

bool OverlayAddedTokens(const TokenizerJsonSax& sax, VocabLoadData& data)
{
    // data.added_tokens overlay（Qwen 追加式 / gemma 内联式统一：added 覆写双向映射，
    // 与 HF AddedVocabulary 语义一致——外审 F-03 注释订正）
    for (const auto& [lit, id64] : sax.added_tokens()) {
        if (id64 < 0 || id64 > MAX_REASONABLE_TOKEN_ID) {
            return false;
        }
        const int id = static_cast<int>(id64);
        const size_t uid = static_cast<size_t>(id);
        data.added_tokens.emplace_back(lit, id);
        if (uid >= data.id2tok.size()) {
            data.id2tok.resize(uid + 1);
        }
        data.id2tok[uid] = lit;
        data.tok2id[lit] = id;
    }
    for (const auto id64 : sax.special_ids()) {
        data.special_strip_ids.push_back(static_cast<int>(id64));
    }
    std::sort(data.special_strip_ids.begin(), data.special_strip_ids.end());

    return true;
}

bool BuildMerges(const TokenizerJsonSax& sax, VocabLoadData& data)
{
    // data.merges：字符串格式（"A B" 按首空格二分，token 不得含空格）+ 数组格式
    // （["A","B"] 直出 pair，token 可含空格——外审 F-04）
    for (const auto& m : sax.merges_raw()) {
        const auto sep = m.find(' ');
        if (sep == std::string::npos || m.find(' ', sep + 1) != std::string::npos) {
            return false; // data.merges 条目非 "A B" 二元组：结构非法
        }
        data.merges.emplace_back(m.substr(0, sep), m.substr(sep + 1));
    }
    data.merges.insert(data.merges.end(), sax.merge_pairs().begin(), sax.merge_pairs().end());
    // 交叉校验：data.merges 引用的 token 必须在词表中（TC_102）
    for (const auto& [a, b] : data.merges) {
        if (!data.tok2id.count(a) || !data.tok2id.count(b)) {
            return false;
        }
    }

    return true;
}

} // namespace

Status VocabStore::TryLoadFromCache(const std::filesystem::path& json_path, const std::filesystem::path& cache_path)
{
    // 键校验失败/文件缺失/任何读失败 → FAILURE（调用方回退 JSON 全量）。
    std::uint64_t src_size = 0;
    std::int64_t src_mtime = 0;
    if (!SourceKey(json_path, &src_size, &src_mtime)) {
        return Status::FAILURE;
    }

    std::ifstream in(cache_path, std::ios::binary);
    if (!in) {
        return Status::FAILURE;
    }

    CacheCounts counts;
    VocabLoadData data;
    if (!ReadCacheKey(in, src_size, src_mtime) || !ReadCacheCounts(in, counts) ||
        !ReadCacheVocabulary(in, counts, data) || !ReadCacheExtras(in, counts, data) ||
        !ValidateCacheTables(counts, data) || !ReadCacheMetadata(in, data)) {
        return Status::FAILURE;
    }
    // 全部校验通过：提交成员
    tok2id_ = std::move(data.tok2id);
    id2tok_ = std::move(data.id2tok);
    merges_ = std::move(data.merges);
    added_tokens_ = std::move(data.added_tokens);
    special_strip_ids_ = std::move(data.special_strip_ids);
    model_type_ = std::move(data.model_type);
    byte_fallback_ = data.byte_fallback;
    unk_token_ = std::move(data.unk_token);
    has_replace_normalizer_ = data.has_replace_normalizer;
    replace_normalizer_ = std::move(data.replace_normalizer);
    return Status::SUCCESS;
}

// ── VocabStore ──────────────────────────────────────────────────────────────

// L4：JSON 全量解析（原 load 本体，SAX → 九成员局部构建 → 校验 → 提交）。
Status VocabStore::load_from_json_(const VocabSource& src)
{
    // 读取产物（路径或内存内容 → 统一流解析，避免整文件双缓冲——外审 F-06）
    std::ifstream file;
    std::istringstream memory;
    std::istream* in = nullptr;
    if (const auto* path = std::get_if<std::filesystem::path>(&src.artifact)) {
        std::error_code ec;
        if (!std::filesystem::exists(*path, ec)) {
            return Status::FAILURE;
        }
        file.open(*path, std::ios::binary);
        if (!file) {
            return Status::FAILURE;
        }
        in = &file;
    } else if (const auto* bytes = std::get_if<std::vector<std::byte>>(&src.artifact)) {
        memory.str(std::string(reinterpret_cast<const char*>(bytes->data()), bytes->size()));
        in = &memory;
    } else {
        return Status::FAILURE;
    }

    // SAX 解析（流式，无中间 string 拷贝）
    TokenizerJsonSax sax;
    if (!nlohmann::json::sax_parse(*in, &sax) || !sax.parse_ok()) {
        return Status::FAILURE;
    }

    VocabLoadData data;
    if (!BuildBaseVocab(sax, data) || !OverlayAddedTokens(sax, data) || !BuildMerges(sax, data)) {
        return Status::FAILURE;
    }
    // 元信息
    data.model_type = sax.model_type();
    data.byte_fallback = sax.byte_fallback();
    data.unk_token = sax.unk_token();
    if (sax.normalizer_type() == "Replace" && !sax.normalizer_pattern().empty()) {
        data.has_replace_normalizer = true;
        data.replace_normalizer = {sax.normalizer_pattern(), sax.normalizer_content()};
    }
    sax.ClearTransient();

    // 全部校验通过：提交成员
    tok2id_ = std::move(data.tok2id);
    id2tok_ = std::move(data.id2tok);
    merges_ = std::move(data.merges);
    added_tokens_ = std::move(data.added_tokens);
    special_strip_ids_ = std::move(data.special_strip_ids);
    model_type_ = std::move(data.model_type);
    byte_fallback_ = data.byte_fallback;
    unk_token_ = std::move(data.unk_token);
    has_replace_normalizer_ = data.has_replace_normalizer;
    replace_normalizer_ = std::move(data.replace_normalizer);
    return Status::SUCCESS;
}
// load 入口（L4 分流）：path 态且 BincacheEnabled（env CANN_LM_TOKENIZER_
// BINCACHE，默认未设 = 关）→ 先试 .bincache → 失败回退 JSON 全量；成功且
// JSON 路径生效时静默落缓存。默认关与 bytes 态（内存）无缓存面，直走 JSON
// （= L4 合入前基线行为：sidecar 不读不写）。
Status VocabStore::load(const VocabSource& src)
{
    if (const auto* path = std::get_if<std::filesystem::path>(&src.artifact)) {
        if (!BincacheEnabled()) {
            CANN_LLM_LOGD("vocab.bincache: cache off (env CANN_LM_TOKENIZER_BINCACHE unset/\"0\"), "
                          "json direct, path=%s",
                          path->c_str());
            return load_from_json_(src);
        }
        // 先试缓存（键校验在 TryLoadFromCache 内部：源不存在时 SourceKey 失败
        // → FAILURE，与现状 exists() 拒绝语义一致）
        std::filesystem::path cache = *path;
        cache += ".bincache";
        if (TryLoadFromCache(*path, cache).ok()) {
            CANN_LLM_LOGD("vocab.bincache: cache hit path=%s", path->c_str());
            return Status::SUCCESS;
        }
        const Status st = load_from_json_(src);
        if (st.ok()) {
            // 静默落缓存（失败无声——下次启动照走 JSON）：先取源键再写数据，
            // 后键位回填（两个窗口：truncate 首字节仍非 CLMVBIN1 即整包拒，
            // 键位零值对任何真实源恒失配——半写缓存不可用，安全）。
            std::uint64_t src_size = 0;
            std::int64_t src_mtime = 0;
            if (SourceKey(*path, &src_size, &src_mtime) && Serialize(cache).ok()) {
                PlugKey(cache, src_size, src_mtime);
            }
        }
        return st;
    }
    return load_from_json_(src);
}

std::optional<int> VocabStore::token_to_id(std::string_view tok) const
{
    // C++17 unordered_map 无 string_view 异构查找（透明哈希为 C++20）——构造
    // string 查找；encode 热点开销登记 U-1 优化项（string_view 键/透明哈希）
    auto it = tok2id_.find(std::string(tok));
    if (it == tok2id_.end()) {
        return std::nullopt;
    }
    return it->second;
}

std::optional<std::string_view> VocabStore::id_to_token(int id) const
{
    if (id < 0 || static_cast<size_t>(id) >= id2tok_.size()) {
        return std::nullopt;
    }
    const std::string& s = id2tok_[static_cast<size_t>(id)];
    if (s.empty()) {
        return std::nullopt;
    }
    return std::string_view(s);
}

size_t VocabStore::vocab_size() const { return id2tok_.size(); }

const std::vector<std::pair<std::string, std::string>>& VocabStore::merges() const { return merges_; }

void VocabStore::ReleaseMerges() noexcept { std::vector<std::pair<std::string, std::string>>().swap(merges_); }

const std::vector<std::pair<std::string, int>>& VocabStore::added_tokens() const { return added_tokens_; }

const std::vector<int>& VocabStore::special_strip_ids() const { return special_strip_ids_; }

} // namespace cann_local_lm::engine
