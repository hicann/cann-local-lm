// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the
// implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the License for more details.
#pragma once

#include "api/cpp/types.h"
#include "infra/status.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace cann_local_lm::engine {

/// Configuration for the KirinX90 v70 (edgemoe-real-mobile@v0.2.0)
/// P/D-Decoupled Tri-IP Qwen4-35B-A3B + DFlash2 G2 + KV4_HAD16 256K persistent runner.
/// Preserves the Qwen4V68Config name for ABI/source compatibility with existing callers.
struct Qwen4V68Config {
    // Decode OMCs (3):
    std::string decode_omc;  // dec70_full41_s1_s8.omc (EmoeQ4Full41, 47-in Mega-OMC or 44-in legacy)
    std::string dflash2_omc; // dec70_df2_5l.omc       (EmoeDf2Fused, 6 inputs)
    std::string ar_s1_omc;   // dec70_ar_s1.omc        (Optional standalone pure AR S=1, 44 inputs)

    // Prefill OMCs (6, Tri-IP NPU + 12T CPU + Maleoon 916 OpenCL):
    // If omitted, auto-resolved from omc_dir (or parent dir of prefill_omc / decode_omc).
    std::string prefill_omc;       // Legacy / primary prefill OMC hint (e.g. pf70_hc_ap.omc)
    std::string omc_dir;           // Directory containing all 9 v0.2.0 OMCs
    std::string pf70_hc_ap_omc;    // pf70_hc_ap.omc
    std::string pf70_gdn_ao_omc;   // pf70_gdn_ao.omc
    std::string pf70_qsa_ao_omc;   // pf70_qsa_ao.omc
    std::string pf70_ffn_moe_omc;  // pf70_ffn_moe.omc
    std::string pf70_df2_ctx_omc;  // pf70_df2_ctx.omc
    std::string pf70_outhc_lm_omc; // pf70_outhc_lm.omc

    // Weight & sidecar directories:
    std::string weight_dir; // Bank dir containing ar_toc.bin + ar_bank_00..40.bin (TOC v7 AW4_B128 / TOC v6 W3_G128 /
                            // TOC v4 W8_G256)
    std::string base_dir;   // Shared asset dir containing ar_embed_f16.bin, ar_ple_meta.bin,
                            // ar_ple_fp8_index_device.json, PLE shards, ar_vocab.bin
    std::string dflash2_weight_dir;  // Dir containing df2_g2_aw4g128_bank.bin (Package::T57) or
                                     // df2_v64_bf16_hyb_bank.bin (Package::HybridV2)
    std::string sparse_indexer_path; // QIDX sparse indexer sidecar (ar_sparse_indexer.bin)
    std::string
        scratch_dir; // Scratch dir for W24 O_DIRECT paged KV4 & FreeLong LRU backing files (defaults to base_dir)

    // Execution parameters:
    std::string weight_format = "auto";      // "auto" | "tap_lowio_v2_aw4" | "w3_g128" | "w8_g256"
    std::string decode_mode = "b8_selector"; // "b8_selector" | "b6_selector" | "b8_unary" | "ar"
    std::string sparse_qsa = "auto";         // "auto" (sparse when L>4096 or KV4 active) | "strict" | "off"
    bool enable_prefill_512 = true;          // Kept for v68_config backwards compatibility
    bool enable_layer_major2 = true;         // Dual 432 MiB workArena single-pass 8K layer-major MoE (W32)
    bool enable_kv4_256k = true; // KV4_HAD16 256K store (auto-used for L>16384; in-RAM on W32, O_DIRECT paged on W24)
    bool enable_freelong = true; // Always-on FreeLong (L23 0-AR-seed, PagedKv4Pool, lazy refresh K=4)
    bool enable_ngram_prematch = true; // N-gram Pre-Match speculative acceleration
    uint32_t freelong_refresh = 4u;    // FreeLong lazy refresh interval K (default 4)
    uint32_t offload_slots = 0u;   // 0 = auto (256 on W32, 144 on W24); 128..224 forces W24 lossless O_DIRECT offload
    uint32_t macro_cap = 4096u;    // Prefill macro chunk size (128..4096, power of 2)
    uint32_t cpu_moe_pct = 45u;    // Decode CPU MoE W3 offload percentage (0..80, W32 W3_G128 only; auto-0 on W24)
    uint32_t cpu_moe_workers = 8u; // Decode CPU MoE worker threads (8 Big + main = 9 cores)
    uint32_t ple_cache_pow2 = 12u; // Kept for v68_config backwards compatibility
    uint32_t ple_cache_ways = 4u;
    int32_t eos_token_id = 248044; // Primary EOS token ID for PLE n-gram boundary
};

using Qwen4V70Config = Qwen4V68Config;

struct Qwen4V68Stats {
    double prefill_ms = 0.0;
    double prefill_tok_s = 0.0;
    double decode_ms = 0.0;
    double decode_tok_s = 0.0;
    double decode_ms_tok = 0.0;
    double mean_accept_len = 1.0;
    int32_t decode_steps = 0;
    std::string active_mode;
};

using Qwen4V70Stats = Qwen4V68Stats;

/// Persistent KirinX90 v70 (edgemoe-real-mobile@v0.2.0) Qwen4-35B-A3B runner with:
///   - FlexAda AW4_B128 Attention + W3_G128_MTAIL (TOC v7), W3_G128 (TOC v6), and W8_G256 (TOC v4) auto-detection
///   - KV4_HAD16 256K context (262,144 tokens, 160 B/head-tok + 4-tok kblk_i8; <=19.12 GB W32, <=11.03 GB W24)
///   - 6-OMC Tri-IP PrefillProducer (NPU + 12T CPU + Maleoon 916 OpenCL) -> SealedPdState handoff
///   - 3-OMC Decode suite: 47-in Mega-OMC (dec70_full41_s1_s8) + DFlash2 G2 (Package::T57) + standalone dec70_ar_s1
///   - Always-on FreeLong (L23 0-AR-seed PagedKv4Pool) + N-gram Pre-Match
///   - HAD-W24 C=144 100% lossless exact O_DIRECT offload (Belady W=16 + 6T coalesced async SSD reload)
///   - Zero-copy DMA-BUF aliases across all 9 OMCs + MADV_DONTNEED page-cache eviction between turns.
class Qwen4V68Runner {
public:
    Qwen4V68Runner();
    ~Qwen4V68Runner();
    Qwen4V68Runner(const Qwen4V68Runner&) = delete;
    Qwen4V68Runner& operator=(const Qwen4V68Runner&) = delete;

    Status Init(const Qwen4V68Config& cfg);

    uint32_t MaxContext() const noexcept;

    Status Generate(const std::vector<TokenId>& prompt_tokens, int max_new_tokens,
                    const std::function<bool(TokenId)>& on_token, const std::atomic<bool>* canceled,
                    std::vector<TokenId>* out_tokens, Qwen4V68Stats* out_stats);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

using Qwen4V70Runner = Qwen4V68Runner;

} // namespace cann_local_lm::engine
