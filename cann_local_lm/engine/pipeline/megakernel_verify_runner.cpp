/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the CANN Open Software License Agreement Version 2.0.
 */

#include "pipeline/megakernel_verify_runner.h"

#include "backend/api/tensor/nd_tensor_buffer.h"
#include "infra/log.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <sys/stat.h>
#include <thread>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(_WIN32)
#include <io.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace cann_local_lm::engine {
namespace {

constexpr size_t kWeightShardMaxBytes = 1920ull * 1024ull * 1024ull; // 1,920 MiB (< INT_MAX) logical shard ceiling
constexpr uint32_t kCacheStatusNop = 4u;

#if defined(__aarch64__)
size_t Arm64CacheLineStride() noexcept
{
    static const size_t stride = []() noexcept -> size_t {
        uint64_t ctr = 0u;
        asm volatile("mrs %0, ctr_el0" : "=r"(ctr));
        const size_t dminline = static_cast<size_t>(4u) << ((ctr >> 16u) & 0xFu);
        return (dminline >= 16u && dminline <= 256u) ? dminline : 64u;
    }();
    return stride;
}
#endif

void CleanCpuRangeCvac(void* addr, size_t bytes) noexcept
{
#if defined(__aarch64__)
    if (addr == nullptr || bytes == 0u) {
        return;
    }
    const size_t stride = Arm64CacheLineStride();
    // Align virtual address down to DminLine boundary for EL0 dc cvac cache clean.
    uintptr_t p = reinterpret_cast<uintptr_t>(addr) & ~(stride - 1u);
    // Compute exclusive end address for cache-line loop.
    const uintptr_t end = reinterpret_cast<uintptr_t>(addr) + bytes;
    for (; p < end; p += stride) {
        asm volatile("dc cvac, %0" ::"r"(p) : "memory");
    }
    asm volatile("dsb sy" ::: "memory");
#else
    static_cast<void>(addr);
    static_cast<void>(bytes);
#endif
}

size_t ResolveMegaStateBytes(size_t cfg_bytes) noexcept
{
    const char* env = std::getenv("CANN_LM_MEGA_STATE_MB");
    if (env != nullptr && env[0] != '\0') {
        const unsigned long mb = std::strtoul(env, nullptr, 10);
        if (mb >= 160ul && mb <= 512ul) {
            return static_cast<size_t>(mb) * static_cast<size_t>(qwen4_mega::kMiB);
        }
    }
    const size_t min_bytes = static_cast<size_t>(qwen4_mega::kStateTotalBytes);
    return cfg_bytes >= min_bytes ? cfg_bytes : min_bytes;
}

uint32_t ResolveMegaMoeFmt(uint32_t cfg_fmt) noexcept
{
    const char* env = std::getenv("CANN_LM_MEGA_MOE_FMT");
    if (env != nullptr && env[0] != '\0') {
        if (std::strcmp(env, "w4") == 0 || std::strcmp(env, "W4") == 0 || std::strcmp(env, "w4w4") == 0) {
            return qwen4_mega::kMoeFmtW4w4G64;
        }
        if (std::strcmp(env, "w3w4") == 0 || std::strcmp(env, "W3W4") == 0) {
            return qwen4_mega::kMoeFmtW3w4G64;
        }
        if (std::strcmp(env, "w3v2") == 0) {
            return qwen4_mega::kMoeFmtW3V2;
        }
        return qwen4_mega::kMoeFmtW3w3G64;
    }
    return cfg_fmt;
}

bool IsCpuWrittenStepInput(const std::string& name) noexcept
{
    return name == "x_in" || name == "Qwen4MegaVerifyS4LocalLM_in_16" || name == "input_embed" ||
           name == "ple_embedding" || name == "new_kv_cache_pos" || name == "output_pos" || name == "committed_slot" ||
           name == "live" || name == "rotary" || name == "group_rotary" || name == "extent" || name == "draft_rope" ||
           name == "draft_group_rope" || name == "draft_extent" || name == "previous_target_residual" ||
           name == "ple_history" || name == "draft_tail" || name.find("qsa_tail") != std::string::npos;
}

int32_t ReadScalarInputOrDefault(const std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>>& inputs,
                                 const char* name, int32_t fallback) noexcept
{
    const auto it = inputs.find(name);
    if (it == inputs.end() || !it->second || it->second->GetData() == nullptr ||
        it->second->GetSize() < sizeof(int32_t)) {
        return fallback;
    }
    int32_t v = fallback;
    std::memcpy(&v, it->second->GetData(), sizeof(int32_t));
    return v;
}

std::string ResolveWeightBinPath(const std::string& weight_path)
{
    if (weight_path.empty()) {
        return {};
    }
    struct stat st {};
    if (stat(weight_path.c_str(), &st) == 0 && (st.st_mode & S_IFDIR) != 0) {
        const char last = weight_path.back();
        const std::string prefix = (last == '/' || last == '\\') ? weight_path : (weight_path + "/");
        return prefix + "weight_0.weight";
    }
    return weight_path;
}

std::string ParentDirOfPath(const std::string& path)
{
    const size_t slash = path.find_last_of("/\\");
    return (slash == std::string::npos) ? std::string(".") : path.substr(0u, slash);
}

void FlushHostBufferRange(const std::shared_ptr<ITensorBuffer>& buf, void* addr, size_t bytes) noexcept
{
    if (!buf || addr == nullptr || bytes == 0u) {
        return;
    }
    CleanCpuRangeCvac(addr, bytes);
    hiai::CommitTensorHostRange(*buf, addr, bytes);
    buf->SetCacheStatus(kCacheStatusNop);
}

} // namespace

VerifyBackend ResolveVerifyBackendEnv() noexcept
{
    const char* env = std::getenv("CANN_LM_VERIFY_BACKEND");
    if (env == nullptr || env[0] == '\0') {
        return VerifyBackend::kGraph;
    }
    if (std::strcmp(env, "megakernel") == 0 || std::strcmp(env, "mega") == 0) {
        return VerifyBackend::kMegakernel;
    }
    if (std::strcmp(env, "paged") == 0) {
        return VerifyBackend::kPaged;
    }
    return VerifyBackend::kGraph;
}

MegakernelVerifyRunner::~MegakernelVerifyRunner() { Unload(); }

bool MegakernelVerifyRunner::Loaded() const noexcept { return loaded_; }

uint32_t MegakernelVerifyRunner::SharedWeightsModelId() const noexcept { return resolved_shared_model_id_; }

ModelExecutor* MegakernelVerifyRunner::Executor() noexcept { return exec_.get(); }

const std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>>& MegakernelVerifyRunner::SharedInputs()
    const noexcept
{
    return shared_inputs_;
}

Status MegakernelVerifyRunner::AllocateStateAndCmdBuffers()
{
    state_gm_bytes_ = ResolveMegaStateBytes(cfg_.state_gm_bytes);
    TensorDesc state_desc{};
    state_desc.tensorName = "state";
    state_desc.dataType = DataType::UINT8;
    if ((state_gm_bytes_ % 4096u) == 0u) {
        state_desc.format = Format::NCHW;
        state_desc.dims = {1, 1, static_cast<int32_t>(state_gm_bytes_ / 4096u), 4096};
    } else {
        state_desc.format = Format::ND;
        state_desc.dims = {static_cast<int32_t>(state_gm_bytes_), 1, 1, 1};
    }
    Status st = TensorManager::Instance().CreateTensor(state_desc, static_cast<int>(cfg_.share_weights_model_id),
                                                       &state_gm_);
    if (!st.ok() || !state_gm_ || state_gm_->GetData() == nullptr) {
        CANN_LLM_LOGE("mega_verify: failed to allocate in-place state (%zu bytes)", state_gm_bytes_);
        return Status::FAILURE;
    }
    std::memset(state_gm_->GetData(), 0, state_gm_->GetSize());
    FlushHostBufferRange(state_gm_, state_gm_->GetData(), state_gm_->GetSize());

    TensorDesc cmd_desc{};
    cmd_desc.tensorName = "cmd";
    cmd_desc.dataType = DataType::INT32;
    cmd_desc.format = Format::ND;
    cmd_desc.dims = {static_cast<int32_t>(qwen4_mega::kCmdInt32Count), 1, 1, 1};
    st = TensorManager::Instance().CreateTensor(cmd_desc, static_cast<int>(cfg_.share_weights_model_id), &cmd_gm_);
    if (!st.ok() || !cmd_gm_ || cmd_gm_->GetData() == nullptr) {
        CANN_LLM_LOGE("mega_verify: failed to allocate cmd (int32[%u] = 16 KiB)", qwen4_mega::kCmdInt32Count);
        return Status::FAILURE;
    }
    cmd_shadow_.fill(0);
    std::memset(cmd_gm_->GetData(), 0, cmd_gm_->GetSize());
    FlushHostBufferRange(cmd_gm_, cmd_gm_->GetData(), cmd_gm_->GetSize());
    return Status::SUCCESS;
}

Status MegakernelVerifyRunner::LoadStaticCmdTable()
{
    std::vector<std::string> candidates;
    if (!cfg_.cmd_table_path.empty()) {
        candidates.push_back(cfg_.cmd_table_path);
    }
    if (!cfg_.omc_path.empty()) {
        const std::string dir = ParentDirOfPath(cfg_.omc_path);
        candidates.push_back(dir + "/cmd_gm.bin");
        candidates.push_back(dir + "/mega_cmd_table.bin");
    }
    std::ifstream ifs;
    std::string table_path;
    for (const auto& cand : candidates) {
        ifs.open(cand, std::ios::binary);
        if (ifs.is_open()) {
            table_path = cand;
            break;
        }
    }
    if (!ifs.is_open()) {
        return Status::SUCCESS;
    }
    const size_t max_bytes = cmd_shadow_.size() * sizeof(int32_t);
    // Read precomputed 16 KiB command & LayerOffsetDesc/LmHeadDesc/PleDesc table exported by track 3.
    ifs.read(reinterpret_cast<char*>(cmd_shadow_.data()), static_cast<std::streamsize>(max_bytes));
    const std::streamsize got = ifs.gcount();
    if (got >= static_cast<std::streamsize>(sizeof(qwen4_mega::MegaCmdHeader))) {
        std::memcpy(&last_hdr_, cmd_shadow_.data(), sizeof(qwen4_mega::MegaCmdHeader));
        if (cmd_gm_ && cmd_gm_->GetData() != nullptr && cmd_gm_->GetSize() >= static_cast<size_t>(got)) {
            std::memcpy(cmd_gm_->GetData(), cmd_shadow_.data(), static_cast<size_t>(got));
            FlushHostBufferRange(cmd_gm_, cmd_gm_->GetData(), static_cast<size_t>(got));
        }
        CANN_LLM_LOGI("mega_verify: loaded static cmd table '%s' (%lld B)", table_path.c_str(),
                      static_cast<long long>(got));
    }
    return Status::SUCCESS;
}

Status MegakernelVerifyRunner::MapWeightShards()
{
    UnmapWeightShards();
    const std::string bin_path = ResolveWeightBinPath(cfg_.weight_path);
    const std::string omc_dir = cfg_.omc_path.empty() ? std::string{} : ParentDirOfPath(cfg_.omc_path);
    const std::string seg_map_path = omc_dir.empty() ? std::string{} : (omc_dir + "/segment_map.json");
#if !defined(_WIN32)
    auto mmap_readonly = [](const std::string& path, int* fd_out, void** base_out, size_t* bytes_out) {
        if (path.empty()) {
            return;
        }
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            return;
        }
        struct stat st {};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
            ::close(fd);
            return;
        }
        const size_t sz = static_cast<size_t>(st.st_size);
        void* mapped = ::mmap(nullptr, sz, PROT_READ, MAP_SHARED, fd, 0);
        if (mapped == MAP_FAILED) {
            ::close(fd);
            return;
        }
        *fd_out = fd;
        *base_out = mapped;
        *bytes_out = sz;
    };

    auto get_or_map_delta = [&](const std::string& src) -> const MappedWeightFile* {
        if (src.empty() || omc_dir.empty()) {
            return nullptr;
        }
        auto it = delta_files_.find(src);
        if (it != delta_files_.end()) {
            return &it->second;
        }
        const std::string full_path = (src.front() == '/') ? src : (omc_dir + "/" + src);
        MappedWeightFile mf{};
        mmap_readonly(full_path, &mf.fd, &mf.base, &mf.bytes);
        if (mf.base == nullptr || mf.bytes == 0u) {
            CANN_LLM_LOGW("mega_verify: failed to mmap delta file '%s'", full_path.c_str());
            return nullptr;
        }
        auto [ins_it, _] = delta_files_.emplace(src, mf);
        return &ins_it->second;
    };

    // Parse segment_map.json: weight_0.weight segments are shared via HiAI FileConstant;
    // any non-weight_0.weight delta segment (e.g. mega_delta_hi.bin -> w8, mega_delta_lo.bin -> w9)
    // is mmapped per source file and bound into its own BLOB/DMA-BUF tensor in BindExternalInputs().
    bool parsed_segment_map = false;
    if (!seg_map_path.empty()) {
        std::ifstream sifs(seg_map_path);
        if (sifs.is_open()) {
            try {
                nlohmann::json doc;
                sifs >> doc;
                if (doc.contains("segments") && doc["segments"].is_array()) {
                    for (const auto& entry : doc["segments"]) {
                        const uint32_t seg_id = entry.value("seg_id", 0u);
                        if (seg_id >= qwen4_mega::kMaxWeightSegs) {
                            continue;
                        }
                        const std::string src = entry.value("source", std::string("weight_0.weight"));
                        const uint64_t foff = entry.value("file_offset", uint64_t{0u});
                        const uint64_t sz = entry.value("size", uint64_t{0u});
                        const bool is_delta = (src.find("weight_0.weight") == std::string::npos);
                        if (!is_delta) {
                            continue;
                        }
                        // Skip delta files whose weight port (e.g. w8 in 45-port single-delta OMC) is absent.
                        if (exec_ != nullptr) {
                            const auto& idx_map = exec_->InputNameIndex();
                            const std::string wn = "w" + std::to_string(seg_id);
                            const std::string fn = "Qwen4MegaVerifyS4LocalLM_in_" + std::to_string(seg_id);
                            if (idx_map.find(wn) == idx_map.end() && idx_map.find(fn) == idx_map.end()) {
                                CANN_LLM_LOGI(
                                    "mega_verify: skip unused delta seg[%u] '%s' (port absent in %zu-input OMC)",
                                    seg_id, src.c_str(), exec_->InputDescs().size());
                                continue;
                            }
                        }
                        const MappedWeightFile* mf = get_or_map_delta(src);
                        if (mf != nullptr && foff <= mf->bytes && sz <= mf->bytes - foff) {
                            const uintptr_t base_addr = reinterpret_cast<uintptr_t>(mf->base);
                            weight_seg_ptrs_[seg_id] = static_cast<uint64_t>(base_addr + static_cast<size_t>(foff));
                            weight_seg_bytes_[seg_id] = sz;
                            weight_seg_fds_[seg_id] = mf->fd;
                            weight_seg_offsets_[seg_id] = foff;
                            weight_seg_is_delta_[seg_id] = true;
                            num_weight_segs_ = std::max<uint32_t>(num_weight_segs_, seg_id + 1u);
                            CANN_LLM_LOGI("mega_verify: seg[%u] src=%s off=%llu size=%llu", seg_id, src.c_str(),
                                          static_cast<unsigned long long>(foff), static_cast<unsigned long long>(sz));
                        }
                    }
                    parsed_segment_map = (num_weight_segs_ > 0u);
                }
            } catch (const std::exception& ex) {
                CANN_LLM_LOGW("mega_verify: failed to parse '%s': %s", seg_map_path.c_str(), ex.what());
            }
        }
    }

    if (!parsed_segment_map) {
        mmap_readonly(bin_path, &weight_fd_, &weight_mmap_base_, &weight_mmap_bytes_);
    }
    if (!parsed_segment_map && weight_mmap_base_ != nullptr && weight_mmap_bytes_ > 0u) {
        // Fallback: uniform <=1,920 MiB logical shard pointers (w0..w9).
        const uintptr_t base_addr = reinterpret_cast<uintptr_t>(weight_mmap_base_);
        uint32_t seg = 0u;
        size_t off = 0u;
        while (off < weight_mmap_bytes_ && seg < qwen4_mega::kMaxWeightSegs) {
            const size_t seg_len = std::min<size_t>(kWeightShardMaxBytes, weight_mmap_bytes_ - off);
            weight_seg_ptrs_[seg] = static_cast<uint64_t>(base_addr + off);
            weight_seg_bytes_[seg] = static_cast<uint64_t>(seg_len);
            weight_seg_fds_[seg] = weight_fd_;
            weight_seg_offsets_[seg] = static_cast<uint64_t>(off);
            off += seg_len;
            ++seg;
        }
        num_weight_segs_ = seg;
    }
#else
    static_cast<void>(bin_path);
    static_cast<void>(seg_map_path);
#endif
    return Status::SUCCESS;
}

void MegakernelVerifyRunner::UnmapWeightShards() noexcept
{
#if !defined(_WIN32)
    if (weight_mmap_base_ != nullptr && weight_mmap_bytes_ > 0u) {
        static_cast<void>(::munmap(weight_mmap_base_, weight_mmap_bytes_));
    }
    if (weight_fd_ >= 0) {
        static_cast<void>(::close(weight_fd_));
    }
    for (auto& kv : delta_files_) {
        if (kv.second.base != nullptr && kv.second.bytes > 0u) {
            static_cast<void>(::munmap(kv.second.base, kv.second.bytes));
        }
        if (kv.second.fd >= 0) {
            static_cast<void>(::close(kv.second.fd));
        }
    }
#endif
    weight_mmap_base_ = nullptr;
    weight_mmap_bytes_ = 0u;
    weight_fd_ = -1;
    delta_files_.clear();
    weight_seg_ptrs_.fill(0u);
    weight_seg_bytes_.fill(0u);
    weight_seg_fds_.fill(-1);
    weight_seg_offsets_.fill(0u);
    weight_seg_is_delta_.fill(false);
    num_weight_segs_ = 0u;
    delta_weight_bufs_.fill(nullptr);
    rope_table_buf_.reset();
}

void MegakernelVerifyRunner::BindDeltaWeightInputs()
{
    if (!exec_) {
        return;
    }
    const auto& idx_map = exec_->InputNameIndex();
    // Shared weight_0.weight segments (w0..w7 in 46-port or w0..w8 in 45-port) use HiAI FileConstant zero-copy sharing.
    // Delta segments present in the loaded OMC (w8+w9 in 46-port, w9 only in 45-port) each allocate their own
    // OH_NativeBuffer BLOB / DMA-BUF tensor (4096-aligned 4D NCHW) and bind by port name.
    constexpr uint64_t kMaxDeltaIonBytes = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
    for (uint32_t s = 0u; s < num_weight_segs_ && s < qwen4_mega::kMaxWeightSegs; ++s) {
        if (!weight_seg_is_delta_[s] || weight_seg_ptrs_[s] == 0u || weight_seg_bytes_[s] == 0u) {
            continue;
        }
        const std::string wn = "w" + std::to_string(s);
        const std::string fn = "Qwen4MegaVerifyS4LocalLM_in_" + std::to_string(s);
        const bool has_wn = (idx_map.find(wn) != idx_map.end());
        const bool has_fn = (idx_map.find(fn) != idx_map.end());
        if (!has_wn && !has_fn) {
            continue;
        }
        if (weight_seg_bytes_[s] > kMaxDeltaIonBytes) {
            CANN_LLM_LOGE("mega_verify: delta seg[%u] (%llu B) exceeds INT32_MAX limit (%llu B)", s,
                          static_cast<unsigned long long>(weight_seg_bytes_[s]),
                          static_cast<unsigned long long>(kMaxDeltaIonBytes));
            continue;
        }
        if (!delta_weight_bufs_[s]) {
            hiai::NDTensorDesc w_desc{};
            if ((weight_seg_bytes_[s] % 4096u) == 0u) {
                w_desc.dims = {1, 1, static_cast<int32_t>(weight_seg_bytes_[s] / 4096u), 4096};
                w_desc.format = hiai::Format::NCHW;
            } else {
                w_desc.dims = {static_cast<int32_t>(weight_seg_bytes_[s]), 1, 1, 1};
                w_desc.format = hiai::Format::ND;
            }
            w_desc.dataType = hiai::DataType::UINT8;
            w_desc.tensorName = wn;
            if (auto w_buf = hiai::CreateNDTensorBuffer(w_desc); w_buf && w_buf->GetData() != nullptr) {
                const auto* src = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(weight_seg_ptrs_[s]));
                std::memcpy(w_buf->GetData(), src, static_cast<size_t>(weight_seg_bytes_[s]));
                FlushHostBufferRange(w_buf, w_buf->GetData(), static_cast<size_t>(weight_seg_bytes_[s]));
                delta_weight_bufs_[s] = std::move(w_buf);
                CANN_LLM_LOGI("mega_verify: bound delta seg[%u] '%s' (%llu B) into ION/DMA-BUF (ext_in=%zu)", s,
                              wn.c_str(), static_cast<unsigned long long>(weight_seg_bytes_[s]),
                              exec_->InputDescs().size());
            } else {
                CANN_LLM_LOGE("mega_verify: CreateNDTensorBuffer failed for delta seg[%u] '%s' (%llu B)", s, wn.c_str(),
                              static_cast<unsigned long long>(weight_seg_bytes_[s]));
            }
        }
        if (delta_weight_bufs_[s]) {
            if (has_wn) {
                static_cast<void>(exec_->BindInputBuffer(wn, delta_weight_bufs_[s]));
            }
            if (has_fn) {
                static_cast<void>(exec_->BindInputBuffer(fn, delta_weight_bufs_[s]));
            }
        }
    }
}

void MegakernelVerifyRunner::BindExternalInputs(std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>>* ext_in)
{
    // Delta weight segments (w8/w9) are bound post-Load in BindDeltaWeightInputs() so 45-port OMCs skip w8 alloc.
    // Contract In 13: rope_table (fixed 64 MiB 1D UINT8 ND matching compiled graph, zero-padded from rotary.bin).
    if (!rope_table_buf_ && !cfg_.omc_path.empty()) {
        constexpr size_t kRopeTableBytes = 64u * 1024u * 1024u;
        const std::string rope_path = ParentDirOfPath(cfg_.omc_path) + "/rotary.bin";
        std::ifstream rfs(rope_path, std::ios::binary | std::ios::ate);
        if (rfs.is_open()) {
            const std::streamoff rsz = rfs.tellg();
            if (rsz > 0) {
                rfs.seekg(0, std::ios::beg);
                hiai::NDTensorDesc r_desc{};
                r_desc.dims = {static_cast<int32_t>(kRopeTableBytes), 1, 1, 1};
                r_desc.dataType = hiai::DataType::UINT8;
                r_desc.format = hiai::Format::ND;
                r_desc.tensorName = "rope_table";
                if (auto r_buf = hiai::CreateNDTensorBuffer(r_desc); r_buf && r_buf->GetData() != nullptr) {
                    std::memset(r_buf->GetData(), 0, kRopeTableBytes);
                    const size_t copy_bytes = std::min<size_t>(static_cast<size_t>(rsz), kRopeTableBytes);
                    if (rfs.read(static_cast<char*>(r_buf->GetData()), static_cast<std::streamsize>(copy_bytes))) {
                        FlushHostBufferRange(r_buf, r_buf->GetData(), kRopeTableBytes);
                        rope_table_buf_ = std::move(r_buf);
                    } else {
                        CANN_LLM_LOGE("mega_verify: failed reading '%s' (%zu B)", rope_path.c_str(), copy_bytes);
                    }
                } else {
                    CANN_LLM_LOGE("mega_verify: CreateNDTensorBuffer failed for rope_table (%zu B)", kRopeTableBytes);
                }
            } else {
                CANN_LLM_LOGE("mega_verify: empty rope_table file '%s'", rope_path.c_str());
            }
        } else {
            CANN_LLM_LOGE("mega_verify: missing rope_table file '%s'", rope_path.c_str());
        }
    }
    if (rope_table_buf_) {
        (*ext_in)["rope_table"] = rope_table_buf_;
        (*ext_in)["Qwen4MegaVerifyS4LocalLM_in_13"] = rope_table_buf_;
    }
    // Contract In 14 & In 15: in-place 160 MiB state + 16 KiB cmd.
    if (state_gm_) {
        (*ext_in)["state"] = state_gm_;
        (*ext_in)["state_gm"] = state_gm_;
        (*ext_in)["Qwen4MegaVerifyS4LocalLM_in_14"] = state_gm_;
    }
    if (cmd_gm_) {
        (*ext_in)["cmd"] = cmd_gm_;
        (*ext_in)["cmd_gm"] = cmd_gm_;
        (*ext_in)["Qwen4MegaVerifyS4LocalLM_in_15"] = cmd_gm_;
    }
    // External 256K QSA handles: 10-layer zero-copy k_0..9, v_0..9, qsa_scale_0..9, qsa_index_0..9
    // plus legacy single-arena aliases (kv_arena, kv_scale_arena, idx_arena).
    if (kv_pool_) {
        const auto& kv_layers = kv_pool_->KvLayerIds();
        if (!kv_layers.empty()) {
            if (auto k0 = kv_pool_->KTensor(kv_layers.front())) {
                (*ext_in)["kv_arena"] = k0;
                (*ext_in)["Qwen4MegaVerifyS4LocalLM_in_10"] = k0;
            }
        }
        for (size_t i = 0u; i < kv_layers.size() && i < qwen4_mega::kNumQsaLayers; ++i) {
            const int l = kv_layers[i];
            const std::string idx_str = std::to_string(i);
            if (auto k = kv_pool_->KTensor(l)) {
                (*ext_in)["k_" + idx_str] = k;
                (*ext_in)["k_cache_" + idx_str] = k;
            }
            if (auto v = kv_pool_->VTensor(l)) {
                (*ext_in)["v_" + idx_str] = v;
                (*ext_in)["v_cache_" + idx_str] = v;
            }
        }
    }
    if (state_pool_) {
        const auto& full_layers = state_pool_->FullLayerIds();
        if (!full_layers.empty()) {
            const int l0 = full_layers.front();
            if (auto qs0 = state_pool_->QsaTensor(l0, LinearStatePool::StateKind::QsaScale)) {
                (*ext_in)["kv_scale_arena"] = qs0;
                (*ext_in)["Qwen4MegaVerifyS4LocalLM_in_11"] = qs0;
            }
            if (auto qi0 = state_pool_->QsaTensor(l0, LinearStatePool::StateKind::QsaIndex)) {
                (*ext_in)["idx_arena"] = qi0;
                (*ext_in)["Qwen4MegaVerifyS4LocalLM_in_12"] = qi0;
            }
        }
        for (size_t i = 0u; i < full_layers.size() && i < qwen4_mega::kNumQsaLayers; ++i) {
            const int l = full_layers[i];
            const std::string idx_str = std::to_string(i);
            if (auto qs = state_pool_->QsaTensor(l, LinearStatePool::StateKind::QsaScale)) {
                (*ext_in)["qsa_scale_" + idx_str] = qs;
            }
            if (auto qi = state_pool_->QsaTensor(l, LinearStatePool::StateKind::QsaIndex)) {
                (*ext_in)["qsa_index_" + idx_str] = qi;
            }
        }
    }
}

void MegakernelVerifyRunner::CaptureSharedInputs()
{
    shared_inputs_.clear();
    cpu_written_inputs_.clear();
    if (!exec_) {
        return;
    }
    const auto& ins = exec_->InputTensors();
    const auto& descs = exec_->InputDescs();
    for (size_t i = 0u; i < ins.size() && i < descs.size(); ++i) {
        if (!ins[i]) {
            continue;
        }
        const std::string& nm = descs[i].tensorName;
        if (hiai::IsWeightInput(nm) || nm == "state" || nm == "state_gm" || nm == "cmd" || nm == "cmd_gm") {
            continue;
        }
        shared_inputs_[nm] = ins[i];
        if (IsCpuWrittenStepInput(nm)) {
            cpu_written_inputs_.push_back(ins[i]);
        }
    }
}

Status MegakernelVerifyRunner::Load(const MegakernelVerifyConfig& cfg, const ModelConfig& model_cfg,
                                    std::shared_ptr<KvCachePool> kv_pool, std::shared_ptr<LinearStatePool> state_pool)
{
    Unload();
    if (cfg.omc_path.empty()) {
        return Status::INVALID_ARGUMENT;
    }
    cfg_ = cfg;
    kv_pool_ = std::move(kv_pool);
    state_pool_ = std::move(state_pool);

    std::memset(&last_hdr_, 0, sizeof(last_hdr_));
    last_hdr_.magic = qwen4_mega::kMegaMagic;
    last_hdr_.version = qwen4_mega::kMegaVersion;
    last_hdr_.flags = qwen4_mega::kFlagRunLmHead | qwen4_mega::kFlagRunPle | qwen4_mega::kFlagDeferGdnWrite |
                      qwen4_mega::kFlagDumpHiddenYout;
    last_hdr_.liveTokens = cfg_.verify_rows;
    last_hdr_.startLayer = 0u;
    last_hdr_.endLayer = cfg_.num_layers;
    last_hdr_.kvFmt = qwen4_mega::kKvFmtK8v8G64;
    last_hdr_.qsaTopK = cfg_.qsa_top_k;
    last_hdr_.ropeDim = cfg_.rope_dim;
    last_hdr_.vocabSize = (model_cfg.vocab_size > 0) ? static_cast<uint32_t>(model_cfg.vocab_size) : cfg_.vocab_size;

    Status st = AllocateStateAndCmdBuffers();
    if (!st.ok()) {
        Unload();
        return st;
    }
    static_cast<void>(LoadStaticCmdTable());

    // Apply optional runtime MoE format override across all 40 LayerOffsetDesc entries.
    const uint32_t moe_fmt = ResolveMegaMoeFmt(cfg_.moe_fmt);
    for (uint32_t l = 0u; l < qwen4_mega::kNumLayers; ++l) {
        const size_t base_w = static_cast<size_t>(qwen4_mega::kCmdLayersBaseWord + l * qwen4_mega::kLayerDescWords);
        qwen4_mega::LayerOffsetDesc desc{};
        std::memcpy(&desc, cmd_shadow_.data() + base_w, sizeof(desc));
        if (desc.moeFmt != moe_fmt && (std::getenv("CANN_LM_MEGA_MOE_FMT") != nullptr)) {
            desc.moeFmt = moe_fmt;
            std::memcpy(cmd_shadow_.data() + base_w, &desc, sizeof(desc));
        }
    }

    exec_ = std::make_unique<ModelExecutor>(kv_pool_, nullptr, nullptr);
    if (kv_pool_) {
        static_cast<void>(exec_->AttachPool(kv_pool_));
    }
    // The runner seeds one packed state tensor from the prefill pool. The
    // inner graph has no per-layer Conv/R ports to register with that pool.
    if (!state_pool_ || state_pool_->NumLinearLayers() != qwen4_mega::kNumGdnLayers ||
        state_pool_->FullLayerIds().size() != qwen4_mega::kNumQsaLayers) {
        CANN_LLM_LOGE("mega_verify: expected 30 GDN and 10 QSA layers");
        Unload();
        return Status::INVALID_ARGUMENT;
    }
    std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>> ext_in;
    BindExternalInputs(&ext_in);

    ModelExecutor::LoadOptions opts{};
    opts.seq_len = static_cast<int>(cfg_.verify_rows);
    opts.share_weights_model_id = cfg_.share_weights_model_id;
    // mega_verify_s4.omc has no HiAI external SubGraph weights (all weights arrive via w0..w9 Data inputs);
    // skip InitWeights completely to avoid HiAI memAllocator_ null failure.
    opts.defer_weights = true;
    opts.verify_mode = true;
    opts.enable_async = false;
    opts.external_inputs = ext_in.empty() ? nullptr : &ext_in;
    opts.alias_external_outputs = false;
    opts.allow_partial_layers = true;
    opts.defer_external_inputs = true;

    st = exec_->Load(ArtifactSource{cfg_.omc_path, {}}, cfg_.weight_path, model_cfg, opts);
    if (!st.ok()) {
        CANN_LLM_LOGE("mega_verify: failed to load '%s' (st=%d)", cfg_.omc_path.c_str(), st.code);
        Unload();
        return st;
    }
    if (!exec_->InputNameIndex().count("q4w_b0")) {
        static_cast<void>(MapWeightShards());
        BindDeltaWeightInputs();
    }
    if (kv_pool_ && kv_pool_->TensorCount() > 0u) {
        if (const Status rb = exec_->RebindKvPool(kv_pool_); !rb.ok()) {
            Unload();
            return rb;
        }
    }
    resolved_shared_model_id_ = (cfg_.share_weights_model_id != 0u) ? cfg_.share_weights_model_id : exec_->ModelId();
    CaptureSharedInputs();
    kv_meta_dirty_ = true;
    state_seeded_ = false;
    prev_live_tokens_ = cfg_.verify_rows;
    loaded_ = true;
    CANN_LLM_LOGI("mega_verify: loaded '%s' (model_id=%u, ext_in=%zu, state=%zu MiB, w_segs=%u, moe_fmt=%u)",
                  cfg_.omc_path.c_str(), resolved_shared_model_id_, exec_->InputDescs().size(),
                  state_gm_bytes_ / static_cast<size_t>(qwen4_mega::kMiB), num_weight_segs_, moe_fmt);
    return Status::SUCCESS;
}

Status MegakernelVerifyRunner::InitWeights(const std::string& weight_path, int verify_rows)
{
    if (!loaded_ || !exec_) {
        return Status::FAILURE;
    }
    const auto& idx_map = exec_->InputNameIndex();
    const bool has_data_w0 = (idx_map.find("w0") != idx_map.end()) ||
                             (idx_map.find("Qwen4MegaVerifyS4LocalLM_in_0") != idx_map.end());
    if (has_data_w0) {
        return Status::SUCCESS;
    }
    const std::string& effective_weight = !weight_path.empty() ? weight_path : cfg_.weight_path;
    if (effective_weight.empty()) {
        return Status::SUCCESS;
    }
    const int rows = (verify_rows > 0) ? verify_rows : static_cast<int>(cfg_.verify_rows);
    const Status wst = exec_->InitWeights(effective_weight, rows);
    if (!wst.ok()) {
        CANN_LLM_LOGE("mega_verify: InitWeights('%s') failed (st=%d)", effective_weight.c_str(), wst.code);
        return wst;
    }
    return Status::SUCCESS;
}

void MegakernelVerifyRunner::Unload() noexcept
{
    if (exec_) {
        static_cast<void>(exec_->Unload());
        exec_.reset();
    }
    UnmapWeightShards();
    shared_inputs_.clear();
    cpu_written_inputs_.clear();
    state_gm_.reset();
    cmd_gm_.reset();
    kv_pool_.reset();
    state_pool_.reset();
    resolved_shared_model_id_ = 0u;
    last_kv_cap_ = 0u;
    prev_live_tokens_ = qwen4_mega::kMaxLiveTokens;
    step_count_ = 0u;
    state_seeded_ = false;
    kv_meta_dirty_ = true;
    loaded_ = false;
}

Status MegakernelVerifyRunner::RebindKvPool(std::shared_ptr<KvCachePool> new_pool)
{
    kv_pool_ = std::move(new_pool);
    kv_meta_dirty_ = true;
    last_kv_cap_ = 0u;
    if (exec_) {
        const Status st = exec_->RebindKvPool(kv_pool_);
        if (!st.ok()) {
            return st;
        }
        if (kv_pool_) {
            const auto& kv_layers = kv_pool_->KvLayerIds();
            if (!kv_layers.empty()) {
                if (auto k0 = kv_pool_->KTensor(kv_layers.front())) {
                    static_cast<void>(exec_->BindInputBuffer("kv_arena", k0));
                    static_cast<void>(exec_->BindInputBuffer("Qwen4MegaVerifyS4LocalLM_in_10", k0));
                }
            }
            for (size_t i = 0u; i < kv_layers.size() && i < qwen4_mega::kNumQsaLayers; ++i) {
                const int l = kv_layers[i];
                const std::string idx_str = std::to_string(i);
                if (auto k = kv_pool_->KTensor(l)) {
                    static_cast<void>(exec_->BindInputBuffer("k_" + idx_str, k));
                    static_cast<void>(exec_->BindInputBuffer("k_cache_" + idx_str, k));
                }
                if (auto v = kv_pool_->VTensor(l)) {
                    static_cast<void>(exec_->BindInputBuffer("v_" + idx_str, v));
                    static_cast<void>(exec_->BindInputBuffer("v_cache_" + idx_str, v));
                }
            }
        }
        if (state_pool_) {
            const auto& full_layers = state_pool_->FullLayerIds();
            if (!full_layers.empty()) {
                const int l0 = full_layers.front();
                if (auto qs0 = state_pool_->QsaTensor(l0, LinearStatePool::StateKind::QsaScale)) {
                    static_cast<void>(exec_->BindInputBuffer("kv_scale_arena", qs0));
                    static_cast<void>(exec_->BindInputBuffer("Qwen4MegaVerifyS4LocalLM_in_11", qs0));
                }
                if (auto qi0 = state_pool_->QsaTensor(l0, LinearStatePool::StateKind::QsaIndex)) {
                    static_cast<void>(exec_->BindInputBuffer("idx_arena", qi0));
                    static_cast<void>(exec_->BindInputBuffer("Qwen4MegaVerifyS4LocalLM_in_12", qi0));
                }
            }
            for (size_t i = 0u; i < full_layers.size() && i < qwen4_mega::kNumQsaLayers; ++i) {
                const int l = full_layers[i];
                const std::string idx_str = std::to_string(i);
                if (auto qs = state_pool_->QsaTensor(l, LinearStatePool::StateKind::QsaScale)) {
                    static_cast<void>(exec_->BindInputBuffer("qsa_scale_" + idx_str, qs));
                }
                if (auto qi = state_pool_->QsaTensor(l, LinearStatePool::StateKind::QsaIndex)) {
                    static_cast<void>(exec_->BindInputBuffer("qsa_index_" + idx_str, qi));
                }
            }
        }
    }
    return Status::SUCCESS;
}

void MegakernelVerifyRunner::InvalidateCacheStatusTracking() noexcept
{
    state_seeded_ = false;
    kv_meta_dirty_ = true;
    step_count_ = 0u;
    prev_live_tokens_ = cfg_.verify_rows;
    last_hdr_.gdnBank = 0u;
    if (exec_) {
        exec_->InvalidateCacheStatusTracking();
    }
}

void MegakernelVerifyRunner::RefreshKvMetaIntoHeader(size_t committed_kv_len)
{
    last_hdr_.kvCap = static_cast<uint32_t>(committed_kv_len);
    uint64_t kv_layer_stride = 0u;
    uint64_t kv_scale_stride = 0u;
    uint64_t idx_layer_stride = 0u;

    if (kv_pool_) {
        const auto& kv_layers = kv_pool_->KvLayerIds();
        if (!kv_layers.empty()) {
            const int l0 = kv_layers.front();
            if (auto k0 = kv_pool_->KTensor(l0)) {
                kv_layer_stride = static_cast<uint64_t>(k0->GetSize());
            }
        }
    }
    if (state_pool_) {
        const auto& full_layers = state_pool_->FullLayerIds();
        if (!full_layers.empty()) {
            const int l0 = full_layers.front();
            if (auto qs0 = state_pool_->QsaTensor(l0, LinearStatePool::StateKind::QsaScale)) {
                kv_scale_stride = static_cast<uint64_t>(qs0->GetSize());
            }
            if (auto qi0 = state_pool_->QsaTensor(l0, LinearStatePool::StateKind::QsaIndex)) {
                idx_layer_stride = static_cast<uint64_t>(qi0->GetSize());
            }
        }
    }

    last_hdr_.kvLayerStrideLo = static_cast<uint32_t>(kv_layer_stride & 0xFFFFFFFFull);
    last_hdr_.kvLayerStrideHi = static_cast<uint32_t>((kv_layer_stride >> 32u) & 0xFFFFFFFFull);
    last_hdr_.kvScaleLayerStrideLo = static_cast<uint32_t>(kv_scale_stride & 0xFFFFFFFFull);
    last_hdr_.kvScaleLayerStrideHi = static_cast<uint32_t>((kv_scale_stride >> 32u) & 0xFFFFFFFFull);
    last_hdr_.idxLayerStrideLo = static_cast<uint32_t>(idx_layer_stride & 0xFFFFFFFFull);
    last_hdr_.idxLayerStrideHi = static_cast<uint32_t>((idx_layer_stride >> 32u) & 0xFFFFFFFFull);

    last_kv_cap_ = committed_kv_len;
    kv_meta_dirty_ = false;
}

Status MegakernelVerifyRunner::SyncPrefillGdnStatesToStateGm()
{
    if (!state_gm_ || state_gm_->GetData() == nullptr) {
        return Status::INVALID_STATE;
    }
    if (!state_pool_) {
        state_seeded_ = true;
        return Status::SUCCESS;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const auto& lin_layers = state_pool_->LinearLayerIds();
    const size_t n_lin = std::min<size_t>(lin_layers.size(), static_cast<size_t>(qwen4_mega::kNumGdnLayers));

    auto* state_base = static_cast<uint8_t*>(state_gm_->GetData());
    // Bank 0 base in 160 MiB state_gm for 30L FP16 FRACTAL_ZN GDN states (1 MiB/layer).
    auto* gdn_dst_base = reinterpret_cast<uint16_t*>(state_base + qwen4_mega::kStGdnBank0Off);
    uint8_t* conv_dst_base = state_base + qwen4_mega::kStConvRingOff;

    auto convert_range = [&](size_t begin_idx, size_t end_idx) {
        for (size_t idx = begin_idx; idx < end_idx; ++idx) {
            const int layer = lin_layers[idx];
            if (auto r_buf = state_pool_->RTensor(layer); r_buf && r_buf->GetData() != nullptr) {
                const auto& dims = r_buf->GetTensorDesc().dims;
                size_t heads = qwen4_mega::kGdnHeads;
                size_t m = qwen4_mega::kGdnHeadDim;
                size_t n = qwen4_mega::kGdnHeadDim;
                if (dims.size() >= 4u && dims[1] > 0 && dims[2] > 0 && dims[3] > 0) {
                    heads = static_cast<size_t>(dims[1]);
                    m = static_cast<size_t>(dims[2]);
                    n = static_cast<size_t>(dims[3]);
                } else if (dims.size() == 3u && dims[0] > 0 && dims[1] > 0 && dims[2] > 0) {
                    heads = static_cast<size_t>(dims[0]);
                    m = static_cast<size_t>(dims[1]);
                    n = static_cast<size_t>(dims[2]);
                }
                const size_t layer_elems = heads * m * n;
                const size_t need_fp32_bytes = layer_elems * sizeof(float);
                if (r_buf->GetSize() >= need_fp32_bytes &&
                    layer_elems * sizeof(uint16_t) <= static_cast<size_t>(qwen4_mega::kStGdnLayerBytes)) {
                    static_cast<void>(hiai::InvalidateTensorForCpuRead(r_buf));
                    const auto* src = static_cast<const float*>(r_buf->GetData());
                    uint16_t* dst = gdn_dst_base +
                                    idx * (static_cast<size_t>(qwen4_mega::kStGdnLayerBytes) / sizeof(uint16_t));
                    static_cast<void>(TransposeGdnStateFp32NdToFp16FractalZn(src, dst, heads, m, n));
                }
            }
            if (auto c_buf = state_pool_->ConvTensor(layer); c_buf && c_buf->GetData() != nullptr) {
                const size_t stride = static_cast<size_t>(qwen4_mega::kStConvLayerBytes); // 256 KiB/layer
                const size_t copy_bytes = std::min<size_t>(c_buf->GetSize(), stride);
                if ((idx + 1u) * stride <=
                    static_cast<size_t>(qwen4_mega::kStGdnDeferRplOff - qwen4_mega::kStConvRingOff)) {
                    static_cast<void>(hiai::InvalidateTensorForCpuRead(c_buf));
                    std::memcpy(conv_dst_base + idx * stride, c_buf->GetData(), copy_bytes);
                }
            }
        }
    };

    const size_t n_threads = std::min<size_t>(n_lin, 8u);
    if (n_threads <= 1u) {
        convert_range(0u, n_lin);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(n_threads - 1u);
        const size_t chunk = (n_lin + n_threads - 1u) / n_threads;
        for (size_t t = 1u; t < n_threads; ++t) {
            const size_t b = t * chunk;
            const size_t e = std::min<size_t>(n_lin, b + chunk);
            if (b < e) {
                threads.emplace_back(convert_range, b, e);
            }
        }
        convert_range(0u, std::min<size_t>(n_lin, chunk));
        for (auto& th : threads) {
            th.join();
        }
    }

    if (auto ple = state_pool_->PleHistoryTensor(); ple && ple->GetData() != nullptr) {
        constexpr size_t kPleHistMaxBytes = 256u * 1024u;
        const size_t max_ple = std::min<size_t>(static_cast<size_t>(qwen4_mega::kStActBase - qwen4_mega::kStPleHistOff),
                                                kPleHistMaxBytes);
        const size_t copy_bytes = std::min<size_t>(ple->GetSize(), max_ple);
        static_cast<void>(hiai::InvalidateTensorForCpuRead(ple));
        std::memcpy(state_base + qwen4_mega::kStPleHistOff, ple->GetData(), copy_bytes);
    }

    const auto& full_layers = state_pool_->FullLayerIds();
    const size_t n_qsa = std::min<size_t>(full_layers.size(), static_cast<size_t>(qwen4_mega::kNumQsaLayers));
    size_t seeded_qsa_tails = 0u;
    for (size_t sub = 0u; sub < n_qsa; ++sub) {
        if (auto qt = state_pool_->QsaTensor(full_layers[sub], LinearStatePool::StateKind::QsaTail);
            qt && qt->GetData() != nullptr) {
            constexpr size_t kQsaTailSlotBytes = 1024u; // [4, 128] FP16 = 1024 B
            const uint64_t dst_off = qwen4_mega::kStQsaIdxTailBase +
                                     static_cast<uint64_t>(sub) * qwen4_mega::kStQsaIdxTailStride;
            const size_t copy_bytes = std::min<size_t>(qt->GetSize(), kQsaTailSlotBytes);
            if (dst_off + qwen4_mega::kStQsaIdxTailStride <= state_gm_->GetSize()) {
                static_cast<void>(hiai::InvalidateTensorForCpuRead(qt));
                std::memset(state_base + dst_off, 0, static_cast<size_t>(qwen4_mega::kStQsaIdxTailStride));
                std::memcpy(state_base + dst_off, qt->GetData(), copy_bytes);
                ++seeded_qsa_tails;
            }
        }
    }

    // Flush Bank 0 (30 MiB) + Conv Ring (8 MiB) + PLE History (1 MiB) + 10x QSA idx_tail (40 KiB) via EL0 + DMA sync.
    FlushHostBufferRange(state_gm_, state_base + qwen4_mega::kStGdnBank0Off,
                         static_cast<size_t>(qwen4_mega::kStGdnBank1Off - qwen4_mega::kStGdnBank0Off));
    FlushHostBufferRange(state_gm_, state_base + qwen4_mega::kStConvRingOff,
                         static_cast<size_t>(qwen4_mega::kStGdnDeferRplOff - qwen4_mega::kStConvRingOff));
    FlushHostBufferRange(state_gm_, state_base + qwen4_mega::kStPleHistOff,
                         static_cast<size_t>(qwen4_mega::kStActBase - qwen4_mega::kStPleHistOff));
    if (seeded_qsa_tails > 0u) {
        FlushHostBufferRange(state_gm_, state_base + qwen4_mega::kStQsaIdxTailBase,
                             static_cast<size_t>(qwen4_mega::kNumQsaLayers * qwen4_mega::kStQsaIdxTailStride));
    }
    last_hdr_.gdnBank = 0u;
    step_count_ = 0u;
    prev_live_tokens_ = cfg_.verify_rows;
    state_seeded_ = true;

    const double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CANN_LLM_LOGI("mega_verify: seeded %zu GDN FP32->FP16 FRACTAL_ZN + Conv + PLE + %zu QSA idx_tail states in %.3f ms",
                  n_lin, seeded_qsa_tails, elapsed_ms);
    return Status::SUCCESS;
}

void MegakernelVerifyRunner::SetStepParams(int32_t pos, int32_t committed_slot, uint32_t live,
                                           const int32_t* in_toks) noexcept
{
    step_pos_ = pos;
    step_committed_slot_ = committed_slot;
    step_live_ = live;
    step_in_toks_.fill(-1);
    if (in_toks != nullptr) {
        const uint32_t n = std::min<uint32_t>(live, qwen4_mega::kMaxLiveTokens);
        for (uint32_t i = 0u; i < n; ++i) {
            step_in_toks_[i] = in_toks[i];
        }
    }
    has_step_params_ = true;
}

void* MegakernelVerifyRunner::PleValueStagePtr(size_t* max_bytes_out) const noexcept
{
    constexpr uint64_t kPleValOff = qwen4_mega::kStPleHistOff + 256ull * 1024ull;
    if (!state_gm_ || state_gm_->GetData() == nullptr || state_gm_->GetSize() <= kPleValOff ||
        qwen4_mega::kStActBase <= kPleValOff) {
        if (max_bytes_out != nullptr) {
            *max_bytes_out = 0u;
        }
        return nullptr;
    }
    if (max_bytes_out != nullptr) {
        const size_t avail = static_cast<size_t>(std::min<uint64_t>(state_gm_->GetSize(), qwen4_mega::kStActBase) -
                                                 kPleValOff);
        *max_bytes_out = avail;
    }
    return static_cast<uint8_t*>(state_gm_->GetData()) + kPleValOff;
}

void MegakernelVerifyRunner::FlushPleValueStage(size_t bytes) noexcept
{
    size_t max_bytes = 0u;
    void* ptr = PleValueStagePtr(&max_bytes);
    if (ptr != nullptr && max_bytes > 0u) {
        const size_t n = std::min<size_t>(bytes, max_bytes);
        if (n > 0u) {
            // Hot path: only clean the 16 KiB ple_value slice via EL0 dc cvac;
            // never call CommitTensorHostRange on the 160 MiB state_gm fd (would flush all 160 MiB -> +1.1 ms/step).
            CleanCpuRangeCvac(ptr, n);
            state_gm_->SetCacheStatus(kCacheStatusNop);
        }
    }
}

Status MegakernelVerifyRunner::RunStep()
{
    if (!loaded_ || !exec_ || !cmd_gm_ || !state_gm_) {
        return Status::INVALID_STATE;
    }

    const int32_t pos = has_step_params_ ? step_pos_ : ReadScalarInputOrDefault(shared_inputs_, "new_kv_cache_pos", 0);
    const int32_t committed_slot = has_step_params_ ? step_committed_slot_ :
                                                      ReadScalarInputOrDefault(shared_inputs_, "committed_slot", 0);
    const int32_t output_pos = ReadScalarInputOrDefault(shared_inputs_, "output_pos", -1);
    const uint32_t live = has_step_params_ ?
                              step_live_ :
                              ((output_pos >= 0) ? static_cast<uint32_t>(output_pos + 1) : cfg_.verify_rows);

    // KV35 dynamic backing commits physical pages on demand, while virtual head stride stays kv_cache_max_len (262144).
    const size_t kv_cap = kv_pool_ ? static_cast<size_t>(kv_pool_->kv_cache_max_len()) : 0u;
    if (kv_pool_ && kv_pool_->IsKv35Dynamic()) {
        const size_t need_len = static_cast<size_t>(std::max<int32_t>(0, pos)) + 16u + 128u;
        if (const Status kv_st = kv_pool_->EnsureKv35Committed(need_len); !kv_st.ok()) {
            return kv_st;
        }
    }
    if (kv_meta_dirty_ || kv_cap != last_kv_cap_) {
        RefreshKvMetaIntoHeader(kv_cap);
    }

    if (!state_seeded_) {
        if (const Status st = SyncPrefillGdnStatesToStateGm(); !st.ok()) {
            return st;
        }
    }

    last_hdr_.magic = qwen4_mega::kMegaMagic;
    last_hdr_.version = qwen4_mega::kMegaVersion;
    last_hdr_.pos = static_cast<uint32_t>(std::max<int32_t>(0, pos));
    last_hdr_.committedSlot = static_cast<uint32_t>(std::clamp<int32_t>(committed_slot, 0, 3));
    last_hdr_.liveTokens = std::clamp<uint32_t>(live, 1u, qwen4_mega::kMaxLiveTokens);

    uint32_t flags = qwen4_mega::kFlagRunLmHead | qwen4_mega::kFlagRunPle | qwen4_mega::kFlagDeferGdnWrite |
                     qwen4_mega::kFlagDumpHiddenYout;
    if (const char* no_ple = std::getenv("CANN_LM_MEGA_NO_PLE"); no_ple != nullptr && no_ple[0] == '1') {
        flags &= ~qwen4_mega::kFlagRunPle;
    }
    if (const char* no_lm = std::getenv("CANN_LM_MEGA_NO_LM"); no_lm != nullptr && no_lm[0] == '1') {
        flags &= ~qwen4_mega::kFlagRunLmHead;
        flags |= qwen4_mega::kFlagDumpHiddenYout;
    }
    if (const char* end_l = std::getenv("CANN_LM_MEGA_END_LAYER"); end_l != nullptr && end_l[0] != '\0') {
        const unsigned long el = std::strtoul(end_l, nullptr, 10);
        if (el >= 1ul && el <= static_cast<unsigned long>(qwen4_mega::kNumLayers)) {
            last_hdr_.endLayer = static_cast<uint32_t>(el);
        }
    }
    if (step_count_ > 0u) {
        flags |= qwen4_mega::kFlagRunGdnRollback;
    }
    last_hdr_.flags = flags;

    std::memcpy(cmd_shadow_.data(), &last_hdr_, sizeof(qwen4_mega::MegaCmdHeader));
    std::memcpy(cmd_gm_->GetData(), &last_hdr_, sizeof(qwen4_mega::MegaCmdHeader));
    CleanCpuRangeCvac(cmd_gm_->GetData(), sizeof(qwen4_mega::MegaCmdHeader));
    cmd_gm_->SetCacheStatus(kCacheStatusNop);

    for (const auto& buf : cpu_written_inputs_) {
        if (buf && buf->GetData() != nullptr && buf->GetSize() > 0u) {
            CleanCpuRangeCvac(buf->GetData(), buf->GetSize());
            buf->SetCacheStatus(kCacheStatusNop);
        }
    }

    {
        const auto& ins_check = exec_->InputTensors();
        bool has_unbound = false;
        for (const auto& t : ins_check) {
            if (t == nullptr) {
                has_unbound = true;
                break;
            }
        }
        if (has_unbound && kv_pool_) {
            static_cast<void>(RebindKvPool(kv_pool_));
        }
    }
    const auto& ins = exec_->InputTensors();
    const auto& descs = exec_->InputDescs();
    for (size_t i = 0u; i < ins.size(); ++i) {
        if (ins[i] == nullptr) {
            const char* nm = (i < descs.size()) ? descs[i].tensorName.c_str() : "?";
            CANN_LLM_LOGE("mega_verify: unbound deferred external input[%zu] '%s'", i, nm);
            return Status::INVALID_STATE;
        }
    }
    if (step_count_ == 0u) {
        auto fmt_dims = [](const std::vector<int32_t>& v) {
            std::string s = "[";
            for (size_t j = 0u; j < v.size(); ++j) {
                if (j > 0u) {
                    s += ",";
                }
                s += std::to_string(v[j]);
            }
            s += "]";
            return s;
        };
        size_t mismatch_cnt = 0u;
        for (size_t i = 0u; i < ins.size() && i < descs.size(); ++i) {
            const auto& exp = descs[i];
            hiai::NDTensorDesc act{};
            const bool native_ok = hiai::QueryNativeTensorDesc(ins[i], &act);
            const bool diff = (exp.dims != act.dims || exp.dataType != act.dataType || exp.format != act.format);
            if (diff) {
                ++mismatch_cnt;
            }
            const bool sample_slot = (i <= 2u || i == 12u || i == 22u || i == 32u ||
                                      (ins.size() >= 4u && i + 4u >= ins.size()));
            if (diff || sample_slot) {
                CANN_LLM_LOGW(
                    "mega_verify.native_desc[%zu] '%s' %s: exp=(dims=%s dt=%d fmt=%d) native=(ok=%d dims=%s dt=%d "
                    "fmt=%d bytes=%zu)",
                    i, exp.tensorName.c_str(), diff ? "MISMATCH" : "OK", fmt_dims(exp.dims).c_str(),
                    static_cast<int>(exp.dataType), static_cast<int>(exp.format), native_ok ? 1 : 0,
                    fmt_dims(act.dims).c_str(), static_cast<int>(act.dataType), static_cast<int>(act.format),
                    ins[i]->GetSize());
            }
        }
        const auto& outs = exec_->OutputTensors();
        const auto& out_descs = exec_->OutputDescs();
        for (size_t i = 0u; i < outs.size() && i < out_descs.size(); ++i) {
            if (!outs[i]) {
                continue;
            }
            const auto& exp = out_descs[i];
            hiai::NDTensorDesc act{};
            const bool native_ok = hiai::QueryNativeTensorDesc(outs[i], &act);
            const bool diff = (exp.dims != act.dims || exp.dataType != act.dataType || exp.format != act.format);
            if (diff) {
                ++mismatch_cnt;
            }
            CANN_LLM_LOGW(
                "mega_verify.native_out[%zu] '%s' %s: exp=(dims=%s dt=%d fmt=%d) native=(ok=%d dims=%s dt=%d fmt=%d "
                "bytes=%zu)",
                i, exp.tensorName.c_str(), diff ? "MISMATCH" : "OK", fmt_dims(exp.dims).c_str(),
                static_cast<int>(exp.dataType), static_cast<int>(exp.format), native_ok ? 1 : 0,
                fmt_dims(act.dims).c_str(), static_cast<int>(act.dataType), static_cast<int>(act.format),
                outs[i]->GetSize());
        }
        CANN_LLM_LOGI("mega_verify.desc_audit: checked_in=%zu checked_out=%zu native_mismatches=%zu", ins.size(),
                      outs.size(), mismatch_cnt);
    }

    // Keep y_out in NOP(4) so HiAI skips full 80 KiB output sync on every RunSync;
    // selectively invalidate only the 32 B argmax/logit header here (CommitVerifyStates invalidates the 16 KiB hFinal
    // row).
    const auto& outs_pre = exec_->OutputTensors();
    if (!outs_pre.empty() && outs_pre[0] && outs_pre[0]->GetCacheStatus() != kCacheStatusNop) {
        outs_pre[0]->SetCacheStatus(kCacheStatusNop);
    }

    const Status st = exec_->ForwardRaw();
    if (st.ok()) {
        const auto& outs = exec_->OutputTensors();
        if (!outs.empty() && outs[0] && outs[0]->GetData() != nullptr) {
            if ((last_hdr_.flags & qwen4_mega::kFlagRunLmHead) != 0u) {
                static_cast<void>(hiai::InvalidateTensorRangeForCpuRead(outs[0], 0u, 32u));
            } else {
                static_cast<void>(hiai::InvalidateTensorForCpuRead(outs[0]));
            }
        }
        if (step_count_ < 6u) {
            if (!outs.empty() && outs[0] && outs[0]->GetData() != nullptr) {
                const auto* raw = static_cast<const uint8_t*>(outs[0]->GetData());
                const size_t y_bytes = outs[0]->GetSize();
                if ((last_hdr_.flags & qwen4_mega::kFlagRunLmHead) != 0u && y_bytes >= 32u) {
                    int32_t toks[4] = {};
                    float logits[4] = {};
                    std::memcpy(toks, raw + qwen4_mega::kYOutArgmaxTokOff, sizeof(toks));
                    std::memcpy(logits, raw + qwen4_mega::kYOutArgmaxLogitOff, sizeof(logits));
                    CANN_LLM_LOGW(
                        "mega_verify.diag_argmax[step=%llu endL=%u pos=%u live=%u cslot=%u bank=%u flags=0x%x]: "
                        "in_tok=[%d,%d,%d,%d] tok=[%d,%d,%d,%d] logit=[%.3f,%.3f,%.3f,%.3f]",
                        static_cast<unsigned long long>(step_count_), last_hdr_.endLayer, last_hdr_.pos,
                        last_hdr_.liveTokens, last_hdr_.committedSlot, last_hdr_.gdnBank, last_hdr_.flags,
                        step_in_toks_[0], step_in_toks_[1], step_in_toks_[2], step_in_toks_[3], toks[0], toks[1],
                        toks[2], toks[3], logits[0], logits[1], logits[2], logits[3]);
                } else {
                    auto fp16_to_f32 = [](uint16_t h) noexcept -> float {
                        const uint32_t s = (static_cast<uint32_t>(h & 0x8000u)) << 16u;
                        const uint32_t e = (h >> 10u) & 0x1Fu;
                        const uint32_t m = h & 0x03FFu;
                        uint32_t f = 0u;
                        if (e == 0u) {
                            if (m != 0u) {
                                uint32_t mm = m;
                                int32_t ee = -14;
                                while ((mm & 0x0400u) == 0u) {
                                    mm <<= 1u;
                                    --ee;
                                }
                                f = s | (static_cast<uint32_t>(ee + 127) << 23u) | ((mm & 0x03FFu) << 13u);
                            } else {
                                f = s;
                            }
                        } else if (e == 31u) {
                            f = s | 0x7F800000u | (m << 13u);
                        } else {
                            f = s | ((e + 112u) << 23u) | (m << 13u);
                        }
                        float out = 0.0f;
                        std::memcpy(&out, &f, sizeof(out));
                        return out;
                    };
                    const size_t n_elems = std::min<size_t>(
                        static_cast<size_t>(last_hdr_.liveTokens) * qwen4_mega::kWideHiddenSize,
                        y_bytes / sizeof(uint16_t));
                    const auto* h16 = reinterpret_cast<const uint16_t*>(raw);
                    double l2_sq = 0.0;
                    float vmin = std::numeric_limits<float>::infinity();
                    float vmax = -std::numeric_limits<float>::infinity();
                    size_t nan_cnt = 0u, inf_cnt = 0u, zero_cnt = 0u;
                    float first4[4] = {};
                    for (size_t i = 0u; i < n_elems; ++i) {
                        const float v = fp16_to_f32(h16[i]);
                        if (i < 4u) {
                            first4[i] = v;
                        }
                        if (std::isnan(v)) {
                            ++nan_cnt;
                        } else if (std::isinf(v)) {
                            ++inf_cnt;
                        } else {
                            if (v == 0.0f) {
                                ++zero_cnt;
                            }
                            vmin = std::min(vmin, v);
                            vmax = std::max(vmax, v);
                            l2_sq += static_cast<double>(v) * static_cast<double>(v);
                        }
                    }
                    CANN_LLM_LOGW("mega_verify.diag_hidden[step=%llu endL=%u live=%u flags=0x%x elems=%zu]: "
                                  "min=%.4f max=%.4f l2=%.4f nan=%zu inf=%zu zero=%zu first4=[%.4f,%.4f,%.4f,%.4f]",
                                  static_cast<unsigned long long>(step_count_), last_hdr_.endLayer,
                                  last_hdr_.liveTokens, last_hdr_.flags, n_elems, vmin, vmax, std::sqrt(l2_sq), nan_cnt,
                                  inf_cnt, zero_cnt, first4[0], first4[1], first4[2], first4[3]);
                }
            }
        }
        prev_live_tokens_ = last_hdr_.liveTokens;
        last_hdr_.gdnBank ^= 1u;
        ++step_count_;
    }
    return st;
}

} // namespace cann_local_lm::engine
