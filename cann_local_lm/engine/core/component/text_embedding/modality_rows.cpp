// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "core/component/text_embedding/modality_rows.h"
#include "core/component/tokenizer/tokenizer.h"
#include "infra/env_utils.h"
#include "securec.h"
#include "utils/data_type_utils.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#if (defined(__linux__) || defined(__OHOS__))
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace cann_local_lm::engine {

namespace {

constexpr std::uint32_t PACKED_POSITION = 0x40000000U;
constexpr int MAX_POSITION = 0xffff;
constexpr int OFFSET_BIAS = 64;
constexpr uint32_t MAX_FEATURE_ROWS = 72;
constexpr uint32_t MAX_SLICES = 9;

bool ValidGrid(ImageGrid grid, uint32_t maxArea) { return grid.rows && grid.cols && grid.rows <= maxArea / grid.cols; }

bool ImageCanvas(const ImageLayout& layout, ImageGrid& canvas)
{
    canvas = layout.thumbnail;
    if (!ValidGrid(canvas, MAX_FEATURE_ROWS)) {
        return false;
    }
    if (!layout.slices.rows && !layout.slices.cols) {
        return !layout.tile.rows && !layout.tile.cols && canvas.rows < OFFSET_BIAS && canvas.cols < OFFSET_BIAS;
    }
    if (!ValidGrid(layout.slices, MAX_SLICES) || !ValidGrid(layout.tile, MAX_FEATURE_ROWS)) {
        return false;
    }
    canvas = {layout.slices.rows * layout.tile.rows, layout.slices.cols * layout.tile.cols};
    return canvas.rows < OFFSET_BIAS && canvas.cols < OFFSET_BIAS;
}

bool ResolveMarkers(TokenizerBase& tokenizer, std::array<TokenId, 6>& ids)
{
    constexpr std::array<std::string_view, 6> names{"<image>",  "</image>", "<slice>",
                                                    "</slice>", "\n",       "<|image_pad|>"};
    EncodeOptions options{};
    options.add_special_tokens = false;
    std::vector<int> token;
    for (size_t i = 0; i < names.size(); ++i) {
        if (!tokenizer.encode(names[i], options, &token).ok() || token.size() != 1 || token.front() < 0) {
            return false;
        }
        const auto marker = static_cast<TokenId>(token.front());
        const auto resolvedEnd = ids.begin() + i;
        if (std::find(ids.begin(), resolvedEnd, marker) != resolvedEnd) {
            return false;
        }
        ids[i] = marker;
    }
    return true;
}

// Nearest integer with ties to even, matching the image thumbnail interpolation rule.
int Stretch(uint32_t index, uint32_t source, uint32_t target)
{
    if (source == 1) {
        return 0;
    }
    const uint32_t num = index * (target - 1);
    const uint32_t den = source - 1;
    const uint32_t whole = num / den;
    const uint32_t remainder = num % den;
    return static_cast<int>(whole + (2 * remainder > den || (2 * remainder == den && whole % 2)));
}

struct PositionBuilder {
    const std::vector<TokenId>& ids;
    std::vector<uint32_t>& positions;
    TokenId placeholder;
    int contextLength;

    bool Append(int primary, int height = 0, int width = 0);

    bool At(TokenId token) const { return positions.size() < ids.size() && ids[positions.size()] == token; }

    bool Crop(ImageGrid grid, ImageGrid canvas, int origin, int row, int col);

    bool DetailRow(const ImageLayout& layout, ImageGrid canvas, const std::array<TokenId, 6>& marker, int origin,
                   uint32_t row);

    bool Frame(const ImageLayout& layout, const std::array<TokenId, 6>& marker, int& cursor, size_t& start);
};

bool PositionBuilder::Append(int primary, int height, int width)
{
    if (positions.size() >= ids.size() || primary < 0 || primary > MAX_POSITION || primary >= contextLength ||
        height < -OFFSET_BIAS || height >= OFFSET_BIAS || width < -OFFSET_BIAS || width >= OFFSET_BIAS ||
        primary + height < 0 || primary + height >= contextLength || primary + width < 0 ||
        primary + width >= contextLength) {
        return false;
    }
    positions.push_back(PACKED_POSITION | static_cast<uint32_t>(primary) |
                        (static_cast<uint32_t>(height + OFFSET_BIAS) << 16) |
                        (static_cast<uint32_t>(width + OFFSET_BIAS) << 23));
    return true;
}

bool PositionBuilder::Crop(ImageGrid grid, ImageGrid canvas, int origin, int row, int col)
{
    for (uint32_t h = 0; h < grid.rows; ++h) {
        for (uint32_t w = 0; w < grid.cols; ++w) {
            if (!At(placeholder) ||
                !Append(origin, row + Stretch(h, grid.rows, canvas.rows), col + Stretch(w, grid.cols, canvas.cols))) {
                return false;
            }
        }
    }
    return true;
}

bool PositionBuilder::DetailRow(const ImageLayout& layout, ImageGrid canvas, const std::array<TokenId, 6>& marker,
                                int origin, uint32_t row)
{
    const int h = static_cast<int>(row * layout.tile.rows);
    if (row && (!At(marker[4]) || !Append(origin, h - 1, static_cast<int>(canvas.cols)))) {
        return false;
    }
    for (uint32_t col = 0; col < layout.slices.cols; ++col) {
        const int w = static_cast<int>(col * layout.tile.cols);
        if (!At(marker[2]) || !Append(origin, h, w) || !Crop(layout.tile, layout.tile, origin, h, w) ||
            !At(marker[3]) ||
            !Append(origin, h + static_cast<int>(layout.tile.rows) - 1, w + static_cast<int>(layout.tile.cols) - 1)) {
            return false;
        }
    }
    return true;
}

bool PositionBuilder::Frame(const ImageLayout& layout, const std::array<TokenId, 6>& marker, int& cursor, size_t& start)
{
    ImageGrid canvas;
    if (!ImageCanvas(layout, canvas)) {
        return false;
    }
    while (!At(marker[0])) {
        if (At(placeholder) || !Append(cursor++)) {
            return false;
        }
    }
    start = positions.size();
    const int halo = cursor == 0 ? 0 : -1;
    if (!Append(cursor, halo, halo) || !Crop(layout.thumbnail, canvas, cursor, 0, 0) || !At(marker[1]) ||
        !Append(cursor, static_cast<int>(canvas.rows), static_cast<int>(canvas.cols))) {
        return false;
    }
    for (uint32_t row = 0; row < layout.slices.rows; ++row) {
        if (!DetailRow(layout, canvas, marker, cursor, row)) {
            return false;
        }
    }
    while (At(marker[4])) {
        if (!Append(cursor)) {
            return false;
        }
    }
    cursor += static_cast<int>(std::max(canvas.rows, canvas.cols)) + 1;
    return true;
}

} // namespace

bool ModalityRows::BuildRotaryPositions(TokenizerBase& tokenizer, const std::vector<TokenId>& ids,
                                        const std::vector<ImageLayout>& layouts, TokenId imageToken, int contextLength)
{
    std::array<TokenId, 6> markers{};
    if (layouts.empty() || !rotary_positions.empty() || !ResolveMarkers(tokenizer, markers) ||
        markers.back() != imageToken) {
        return false;
    }
    rotary_positions.reserve(ids.size() + 1);
    PositionBuilder builder{ids, rotary_positions, imageToken, contextLength};
    int cursor = 0;
    for (const auto& layout : layouts) {
        size_t start = 0;
        if (!builder.Frame(layout, markers, cursor, start)) {
            return false;
        }
        frames.emplace_back(start, rotary_positions.size());
    }
    while (rotary_positions.size() < ids.size()) {
        if (builder.At(imageToken) || !builder.Append(cursor++)) {
            return false;
        }
    }
    if (cursor >= contextLength || static_cast<size_t>(cursor) > ids.size()) {
        return false;
    }
    rotary_positions.push_back(static_cast<uint32_t>(cursor));
    return true;
}

bool ModalityRows::CopyRotaryPositions(const ModalityEmbedding& item, std::size_t count)
{
    const auto& input = item.embedding;
    if (!input.data || !rotary_positions.empty() || count >= rotary_positions.max_size() ||
        input.size != (count + 1) * sizeof(std::uint32_t)) {
        return false;
    }
    rotary_positions.resize(count + 1);
    if (memcpy_s(rotary_positions.data(), input.size, input.data, input.size) != EOK) {
        return false;
    }
    return rotary_positions.back() <= count &&
           std::all_of(rotary_positions.begin(), rotary_positions.end(), [](auto position) {
               return position <= static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max());
           });
}

bool ModalityRows::Prepare(const Prompt& prompt, const std::vector<TokenId>& ids, int image_token_id,
                           std::size_t hidden)
{
    positions.clear();
    bytes.clear();
    rotary_positions.clear();
    if (image_token_id < 0 || hidden == 0 || hidden > bytes.max_size() / sizeof(std::uint16_t)) {
        return false;
    }
    const std::size_t row_bytes = hidden * sizeof(std::uint16_t);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] == static_cast<TokenId>(image_token_id)) {
            positions.push_back(i);
        }
    }
    if (positions.empty() || positions.size() > bytes.max_size() / row_bytes) {
        return false;
    }
    const std::size_t expected = positions.size() * row_bytes;
    for (const auto& item : prompt.embeddings) {
        if (item.tag == ModalityTag::RotaryPositions) {
            if (!CopyRotaryPositions(item, ids.size())) {
                return false;
            }
            continue;
        }
        const auto size = item.embedding.size;
        if (item.tag != ModalityTag::Image || !item.embedding.data || size == 0 || size % row_bytes != 0 ||
            size > expected - bytes.size()) {
            return false;
        }
        const auto* data = static_cast<const std::uint8_t*>(item.embedding.data);
        bytes.insert(bytes.end(), data, data + size);
    }
    return bytes.size() == expected;
}

bool ModalityRows::Apply(void* target, std::size_t capacity, std::size_t hidden, std::size_t begin,
                         std::size_t count) const
{
    if (!target || !hidden || hidden > capacity / sizeof(std::uint16_t)) {
        return false;
    }
    const std::size_t row_bytes = hidden * sizeof(std::uint16_t);
    if (count > capacity / row_bytes || positions.size() > bytes.size() / row_bytes) {
        return false;
    }
    auto* data = static_cast<std::uint8_t*>(target);
    for (std::size_t i = 0; i < positions.size(); ++i) {
        if (positions[i] >= begin && positions[i] - begin < count) {
            const auto offset = (positions[i] - begin) * row_bytes;
            if (memcpy_s(data + offset, capacity - offset, bytes.data() + i * row_bytes, row_bytes) != EOK) {
                return false;
            }
        }
    }
    return true;
}

namespace {

std::size_t ClampRotaryPos(int64_t pos, std::size_t max_pos) noexcept
{
    if (max_pos == 0 || pos <= 0) {
        return 0;
    }
    const auto u = static_cast<std::size_t>(pos);
    return (u < max_pos) ? u : (max_pos - 1);
}

std::size_t IntegerSqrtExact(std::size_t n) noexcept
{
    if (n == 0) {
        return 0;
    }
    auto r = static_cast<std::size_t>(std::sqrt(static_cast<double>(n)));
    while ((r + 1) <= n / (r + 1)) {
        ++r;
    }
    while (r > 0 && r > n / r) {
        --r;
    }
    return (r * r == n) ? r : 0;
}

struct Qwen4MRoPETriple {
    int32_t t = 0;
    int32_t h = 0;
    int32_t w = 0;
};

struct Qwen4MRoPEArrays {
    const int32_t* t = nullptr;
    const int32_t* h = nullptr;
    const int32_t* w = nullptr;

    bool Valid() const noexcept { return t != nullptr && h != nullptr && w != nullptr; }
    Qwen4MRoPETriple At(std::size_t idx) const noexcept { return {t[idx], h[idx], w[idx]}; }
};

struct MRoPECursor {
    int64_t st = 0;
    std::size_t grid_idx = 0;
    Qwen4MRoPEPositions* out = nullptr;
};

struct GroupMRoPEContext {
    Qwen4RotarySource source{};
    std::size_t kv_start = 0;
    std::size_t live_rows = 0;
    bool wide_prefill = false;
    int32_t prev_mrope_delta = 0;
    int32_t mrope_delta = 0;
    Qwen4MRoPEArrays chunk{};
    Qwen4MRoPEArrays full{};
    std::size_t full_pos_base = 0;
    std::size_t full_pos_len = 0;
    std::array<int, 3> mrope_section{};
};

void ApplyMRoPEAxis(const uint16_t* src_row, int freq_offset, int count, uint16_t* dst) noexcept
{
    const int n = std::max(0, count);
    for (int k = 0; k < n; ++k) {
        const int j = freq_offset + 3 * k;
        if (j >= 32) {
            break;
        }
        const auto uj = static_cast<std::size_t>(j);
        dst[uj] = src_row[uj];
        dst[uj + 32u] = src_row[uj + 32u];
        dst[uj + 64u] = src_row[uj + 64u];
        dst[uj + 96u] = src_row[uj + 96u];
    }
}

void ComposeSingleQwen4MRoPERow(const Qwen4RotarySource& source, const Qwen4MRoPETriple& pos,
                                const std::array<int, 3>& mrope_section, uint16_t* dst) noexcept
{
    const std::size_t ti = ClampRotaryPos(pos.t, source.max_pos);
    const std::size_t hi = ClampRotaryPos(pos.h, source.max_pos);
    const std::size_t wi = ClampRotaryPos(pos.w, source.max_pos);
    if (source.table != nullptr) {
        const uint16_t* row_t = source.table + ti * kQwen4RotaryWords;
        constexpr std::size_t kRowBytes = kQwen4RotaryWords * sizeof(uint16_t);
        static_cast<void>(memcpy_s(dst, kRowBytes, row_t, kRowBytes));
        if (hi != ti) {
            ApplyMRoPEAxis(source.table + hi * kQwen4RotaryWords, 1, mrope_section[1], dst);
        }
        if (wi != ti) {
            ApplyMRoPEAxis(source.table + wi * kQwen4RotaryWords, 2, mrope_section[2], dst);
        }
        return;
    }
    source.on_demand->ComputeRow(static_cast<uint32_t>(ti), dst);
    if (hi != ti) {
        std::array<uint16_t, OnDemandRope::kRowWidth> row_h{};
        source.on_demand->ComputeRow(static_cast<uint32_t>(hi), row_h.data());
        ApplyMRoPEAxis(row_h.data(), 1, mrope_section[1], dst);
    }
    if (wi != ti) {
        std::array<uint16_t, OnDemandRope::kRowWidth> row_w{};
        source.on_demand->ComputeRow(static_cast<uint32_t>(wi), row_w.data());
        ApplyMRoPEAxis(row_w.data(), 2, mrope_section[2], dst);
    }
}

std::array<std::size_t, 3> RotaryProbePositions(std::size_t file_rows) noexcept
{
    return {std::min<std::size_t>(1u, file_rows - 1u), std::min<std::size_t>(256u, file_rows - 1u), file_rows - 1u};
}

bool RotaryRowMatchesOnDemand(const OnDemandRope& rope, std::size_t pos,
                              const std::array<uint16_t, OnDemandRope::kRowWidth>& disk_row) noexcept
{
    std::array<uint16_t, OnDemandRope::kRowWidth> calc_row{};
    rope.ComputeRow(static_cast<uint32_t>(pos), calc_row.data());
    return disk_row == calc_row;
}

#if (defined(__linux__) || defined(__OHOS__))
bool PreadExactRotary(int fd, uint64_t offset, void* dst, std::size_t bytes) noexcept
{
    auto* out = static_cast<uint8_t*>(dst);
    std::size_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd, out + done, bytes - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            return false;
        }
        done += static_cast<std::size_t>(n);
    }
    return true;
}

bool ProbeRotaryFilePosix(const std::string& path, const OnDemandRope& rope, std::size_t* rows_out)
{
    constexpr std::size_t kRowBytes = OnDemandRope::kRowBytes;
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return false;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0 || static_cast<std::size_t>(st.st_size) % kRowBytes != 0) {
        ::close(fd);
        return false;
    }
    const std::size_t file_rows = static_cast<std::size_t>(st.st_size) / kRowBytes;
    std::array<uint16_t, OnDemandRope::kRowWidth> disk_row{};
    bool matched = true;
    for (std::size_t pos : RotaryProbePositions(file_rows)) {
        const uint64_t off = static_cast<uint64_t>(pos) * kRowBytes;
        if (!PreadExactRotary(fd, off, disk_row.data(), kRowBytes) || !RotaryRowMatchesOnDemand(rope, pos, disk_row)) {
            matched = false;
            break;
        }
    }
#if defined(POSIX_FADV_DONTNEED)
    static_cast<void>(::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED));
#endif
    ::close(fd);
    if (matched && rows_out != nullptr) {
        *rows_out = file_rows;
    }
    return matched;
}
#else
bool ProbeRotaryFileStream(const std::string& path, const OnDemandRope& rope, std::size_t* rows_out)
{
    constexpr std::size_t kRowBytes = OnDemandRope::kRowBytes;
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        return false;
    }
    const std::streamoff bytes = in.tellg();
    if (bytes <= 0 || static_cast<std::size_t>(bytes) % kRowBytes != 0) {
        return false;
    }
    const std::size_t file_rows = static_cast<std::size_t>(bytes) / kRowBytes;
    std::array<uint16_t, OnDemandRope::kRowWidth> disk_row{};
    for (std::size_t pos : RotaryProbePositions(file_rows)) {
        in.seekg(static_cast<std::streamoff>(pos * kRowBytes), std::ios::beg);
        if (!in.read(reinterpret_cast<char*>(disk_row.data()), static_cast<std::streamsize>(kRowBytes)) ||
            !RotaryRowMatchesOnDemand(rope, pos, disk_row)) {
            return false;
        }
    }
    if (rows_out != nullptr) {
        *rows_out = file_rows;
    }
    return true;
}
#endif

bool AppendSingleGridMRoPE(const std::array<int32_t, 3>& thw, int spatial_merge_size, std::size_t& remaining,
                           MRoPECursor& cursor)
{
    if (thw[0] <= 0 || thw[1] <= 0 || thw[2] <= 0 || thw[1] % spatial_merge_size != 0 ||
        thw[2] % spatial_merge_size != 0) {
        return false;
    }
    const int64_t llm_t = thw[0];
    const int64_t llm_h = thw[1] / spatial_merge_size;
    const int64_t llm_w = thw[2] / spatial_merge_size;
    if (llm_h <= 0 || llm_w <= 0) {
        return false;
    }
    const int64_t hw = llm_h * llm_w;
    if (llm_t > static_cast<int64_t>(remaining) / hw) {
        return false;
    }
    const auto n = static_cast<std::size_t>(llm_t * hw);
    if (n == 0 || n > remaining) {
        return false;
    }
    for (std::size_t idx = 0; idx < n; ++idx) {
        const int64_t t = static_cast<int64_t>(idx) / hw;
        const int64_t rem = static_cast<int64_t>(idx) % hw;
        cursor.out->pos_t.push_back(static_cast<int32_t>(cursor.st + t));
        cursor.out->pos_h.push_back(static_cast<int32_t>(cursor.st + rem / llm_w));
        cursor.out->pos_w.push_back(static_cast<int32_t>(cursor.st + rem % llm_w));
    }
    cursor.st += std::max({llm_t, llm_h, llm_w});
    remaining -= n;
    return true;
}

bool AppendSquareFallbackMRoPE(std::size_t remaining, MRoPECursor& cursor)
{
    const std::size_t side = IntegerSqrtExact(remaining);
    if (side == 0) {
        return false;
    }
    const auto llm_h = static_cast<int64_t>(side);
    const auto llm_w = static_cast<int64_t>(side);
    for (std::size_t idx = 0; idx < remaining; ++idx) {
        const int64_t h = static_cast<int64_t>(idx) / llm_w;
        const int64_t w = static_cast<int64_t>(idx) % llm_w;
        cursor.out->pos_t.push_back(static_cast<int32_t>(cursor.st));
        cursor.out->pos_h.push_back(static_cast<int32_t>(cursor.st + h));
        cursor.out->pos_w.push_back(static_cast<int32_t>(cursor.st + w));
    }
    cursor.st += std::max<int64_t>(1, llm_h);
    return true;
}

bool AppendImageRunMRoPE(const std::vector<std::array<int32_t, 3>>& image_grid_thw, int spatial_merge_size,
                         std::size_t run_len, MRoPECursor& cursor)
{
    if (image_grid_thw.empty()) {
        return AppendSquareFallbackMRoPE(run_len, cursor);
    }
    std::size_t remaining = run_len;
    while (remaining > 0) {
        if (cursor.grid_idx >= image_grid_thw.size()) {
            return false;
        }
        const auto& thw = image_grid_thw[cursor.grid_idx++];
        if (!AppendSingleGridMRoPE(thw, spatial_merge_size, remaining, cursor)) {
            return false;
        }
    }
    return true;
}

void ComposeOneGroupMRoPERow(const GroupMRoPEContext& ctx, std::size_t kv_anchor, uint16_t* row_dst)
{
    const int64_t off = static_cast<int64_t>(kv_anchor) - static_cast<int64_t>(ctx.kv_start);
    const bool in_chunk = (off >= 0 && static_cast<std::size_t>(off) < ctx.live_rows);
    if (ctx.chunk.Valid() && in_chunk) {
        ComposeSingleQwen4MRoPERow(ctx.source, ctx.chunk.At(static_cast<std::size_t>(off)), ctx.mrope_section, row_dst);
        return;
    }
    const bool in_full = (off < 0 && ctx.full_pos_len > 0 && kv_anchor >= ctx.full_pos_base &&
                          kv_anchor - ctx.full_pos_base < ctx.full_pos_len);
    if (ctx.full.Valid() && in_full) {
        ComposeSingleQwen4MRoPERow(ctx.source, ctx.full.At(kv_anchor - ctx.full_pos_base), ctx.mrope_section, row_dst);
        return;
    }
    const bool use_prev_delta = ctx.wide_prefill && (off < 0 || in_chunk);
    const int32_t delta = use_prev_delta ? ctx.prev_mrope_delta : ctx.mrope_delta;
    CopyQwen4RotaryRow1D(ctx.source, static_cast<int64_t>(kv_anchor) + delta, row_dst);
}

} // namespace

bool OnDemandRopeEnabled() noexcept
{
    const char* env = GetEnvWithFallback("CANN_LM_ON_DEMAND_ROPE", "CANN_LLM_ON_DEMAND_ROPE");
    if (env == nullptr || env[0] == '\0') {
        return true;
    }
    return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 && std::strcmp(env, "off") != 0 &&
           std::strcmp(env, "FALSE") != 0 && std::strcmp(env, "OFF") != 0;
}

bool ProbeRotaryBinMatchesOnDemand(const std::string& path, const OnDemandRope& rope, std::size_t* rows_out)
{
    if (rows_out != nullptr) {
        *rows_out = 0;
    }
    if (path.empty()) {
        return false;
    }
#if (defined(__linux__) || defined(__OHOS__))
    return ProbeRotaryFilePosix(path, rope, rows_out);
#else
    return ProbeRotaryFileStream(path, rope, rows_out);
#endif
}

std::vector<uint16_t> BuildDefaultQwen4RotaryTable(std::size_t max_pos, double rope_theta, int rotary_dim)
{
    if (max_pos == 0 || rotary_dim <= 0 || rotary_dim % 2 != 0 || rope_theta <= 0.0) {
        return {};
    }
    const int half = rotary_dim / 2;
    if (half != 32) {
        return {};
    }
    std::array<float, 32> inv_freq{};
    for (int j = 0; j < 32; ++j) {
        const double exponent = -static_cast<double>(2 * j) / static_cast<double>(rotary_dim);
        inv_freq[static_cast<std::size_t>(j)] = static_cast<float>(std::pow(rope_theta, exponent));
    }
    std::vector<uint16_t> table(max_pos * kQwen4RotaryWords);
    for (std::size_t pos = 0; pos < max_pos; ++pos) {
        uint16_t* row = table.data() + pos * kQwen4RotaryWords;
        const float pf = static_cast<float>(pos);
        for (int j = 0; j < 32; ++j) {
            const float phase = pf * inv_freq[static_cast<std::size_t>(j)];
            const uint16_t c = FloatToHalfBits(std::cos(phase));
            const uint16_t s = FloatToHalfBits(std::sin(phase));
            row[j] = c;
            row[j + 32] = c;
            row[j + 64] = s;
            row[j + 96] = s;
        }
    }
    return table;
}

bool BuildQwen4MRoPE(const Qwen4MRoPEBuildArgs& args, Qwen4MRoPEPositions* out)
{
    if (out == nullptr || args.spatial_merge_size <= 0 || (args.len > 0 && args.token_ids == nullptr)) {
        return false;
    }
    static const std::vector<std::array<int32_t, 3>> kEmptyGrid;
    const auto& grid_thw = (args.image_grid_thw != nullptr) ? *args.image_grid_thw : kEmptyGrid;
    out->pos_t.clear();
    out->pos_h.clear();
    out->pos_w.clear();
    out->pos_t.reserve(args.len);
    out->pos_h.reserve(args.len);
    out->pos_w.reserve(args.len);

    MRoPECursor cursor{static_cast<int64_t>(args.kv_start) + static_cast<int64_t>(args.prev_mrope_delta), 0, out};
    std::size_t i = 0;
    while (i < args.len) {
        if (args.image_token_id >= 0 && args.token_ids[i] == static_cast<TokenId>(args.image_token_id)) {
            std::size_t run_end = i;
            while (run_end < args.len && args.token_ids[run_end] == static_cast<TokenId>(args.image_token_id)) {
                ++run_end;
            }
            if (!AppendImageRunMRoPE(grid_thw, args.spatial_merge_size, run_end - i, cursor)) {
                return false;
            }
            i = run_end;
            continue;
        }
        const auto pos = static_cast<int32_t>(cursor.st);
        out->pos_t.push_back(pos);
        out->pos_h.push_back(pos);
        out->pos_w.push_back(pos);
        ++cursor.st;
        ++i;
    }
    if (!grid_thw.empty() && cursor.grid_idx != grid_thw.size()) {
        return false;
    }
    out->delta = static_cast<int32_t>(cursor.st -
                                      (static_cast<int64_t>(args.kv_start) + static_cast<int64_t>(args.len)));
    return true;
}

bool CopyQwen4RotaryRow1D(const Qwen4RotarySource& source, int64_t rope_pos, uint16_t* dst)
{
    if (!source.Valid() || dst == nullptr) {
        return false;
    }
    const std::size_t idx = ClampRotaryPos(rope_pos, source.max_pos);
    if (source.table != nullptr) {
        constexpr std::size_t kRowBytes = kQwen4RotaryWords * sizeof(uint16_t);
        return memcpy_s(dst, kRowBytes, source.table + idx * kQwen4RotaryWords, kRowBytes) == EOK;
    }
    source.on_demand->ComputeRow(static_cast<uint32_t>(idx), dst);
    return true;
}

bool CopyQwen4RotaryRow1D(const uint16_t* rotary_table, std::size_t max_pos, int64_t rope_pos, uint16_t* dst)
{
    return CopyQwen4RotaryRow1D(Qwen4RotarySource{rotary_table, nullptr, max_pos}, rope_pos, dst);
}

bool ComposeQwen4MRoPERotary(const Qwen4MRoPERotaryArgs& args, uint16_t* dst)
{
    if (args.count == 0) {
        return true;
    }
    const Qwen4RotarySource source{args.rotary_table, args.on_demand_rope, args.max_pos};
    if (!source.Valid() || args.pos_t == nullptr || args.pos_h == nullptr || args.pos_w == nullptr || dst == nullptr) {
        return false;
    }
    for (std::size_t r = 0; r < args.count; ++r) {
        ComposeSingleQwen4MRoPERow(source, {args.pos_t[r], args.pos_h[r], args.pos_w[r]}, args.mrope_section,
                                   dst + r * kQwen4RotaryWords);
    }
    return true;
}

bool ComposeQwen4GroupMRoPERotary(const Qwen4GroupMRoPERotaryArgs& args, uint16_t* dst)
{
    if (args.group_rows == 0) {
        return true;
    }
    const Qwen4RotarySource source{args.rotary_table, args.on_demand_rope, args.max_pos};
    if (!source.Valid() || dst == nullptr) {
        return false;
    }
    GroupMRoPEContext ctx{};
    ctx.source = source;
    ctx.kv_start = args.kv_start;
    ctx.live_rows = args.live_rows;
    ctx.wide_prefill = (args.graph_rows > 4);
    ctx.prev_mrope_delta = args.prev_mrope_delta;
    ctx.mrope_delta = args.mrope_delta;
    ctx.chunk = {args.pos_t, args.pos_h, args.pos_w};
    ctx.full = {args.full_pos_t, args.full_pos_h, args.full_pos_w};
    ctx.full_pos_base = args.full_pos_base;
    ctx.full_pos_len = args.full_pos_len;
    ctx.mrope_section = args.mrope_section;

    const std::size_t base_group = args.kv_start / 4;
    for (std::size_t g = 0; g < args.group_rows; ++g) {
        ComposeOneGroupMRoPERow(ctx, (base_group + g) * 4, dst + g * kQwen4RotaryWords);
    }
    return true;
}

} // namespace cann_local_lm::engine
