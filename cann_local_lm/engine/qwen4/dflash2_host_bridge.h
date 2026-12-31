#pragma once
// ============================================================================
// dflash2_host_bridge.h — Native Single-Dispatch 5L DFlash2 Host Bridge (v64)
//   Model:  RadixArk/Qwen4-35B-A3B-Dflash2 (395.16M params, 81 tensors)
//   Target: AutoRound/Qwen4-35B-A3B-W4A16-AutoRound (40L hybrid GDN+QSA, H=2048)
//   Kernel: df2_5l_native_v64.omc (EmoeDf25lV64, single-dispatch KirinX90 NPU)
// ============================================================================
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace emoe::v64 {

// ---- Exact Verified RadixArk/Qwen4-35B-A3B-Dflash2 Contract ----
// Model weight bank: df2_v64_hybrid_bank.bin (W8_G256 for L0 + L1..L4 conv_proj + selector;
//   MSE-clipped AW4_G256 for L1..L4 Q/K/V/O/gate/up/down + fc; 148.75 MiB active draft,
//   159.06 MiB used, zero-padded to 167,444,480 B = 159.69 MiB drop-in for in_t[0])
//   + df2_real_fp32_aux.bin (431,104 B = 421.0 KiB FP32 norms & dynamic conv biases).
// Target tapping contract for AutoRound/Qwen4-35B-A3B-W4A16-AutoRound (40L, hc_count=4):
//   target_layer_ids = [19, 23, 27, 31, 35] (0-indexed QSA layer outputs, captured as the
//   inputs entering target layers [20, 24, 28, 32, 36] in SGLang/Qwen4).
//   Because Qwen4 maintains 4 HC residual streams [4, 2048], tap each layer L using
//   Df2TapMode::kHcMix (layers[L+1].attn_hc.mix(h_wide) = exact SCR_X entering layer L+1)
//   or Df2TapMode::kHcMean (0.25 * sum(h_wide)) if testing ablation.
enum class Df2TapMode : uint8_t {
    kHcMix = 0,  // Recommended: layers[L+1].attn_hc.mix(h_wide[4,2048]) -> [2048] (exact layer L+1 input)
    kHcMean = 1, // Fallback: 0.25f * sum_{s=0..3} h_wide[s, :]
};

static constexpr int32_t kDf2NumLayers = 5;
static constexpr int32_t kDf2HiddenSize = 2048;
static constexpr int32_t kDf2InterSize = 6144;
static constexpr int32_t kDf2NumQHeads = 16;
static constexpr int32_t kDf2NumKvHeads = 2;
static constexpr int32_t kDf2HeadDim = 128;
static constexpr int32_t kDf2SlidingWindow = 2048;
static constexpr float kDf2RopeTheta = 10000000.0f;
static constexpr float kDf2RmsEps = 1e-6f;
static constexpr int32_t kDf2DefaultBlock = 8; // 1 anchor + 7 masked proposals
static constexpr int32_t kDf2MaxBlock = 8;
static constexpr int32_t kDf2MaskTokenId = 248077; // "<|MASK|>"
static constexpr int32_t kDf2VocabSize = 248320;
static constexpr int32_t kDf2ConvKernelSize = 2;
static constexpr int32_t kDf2ConvGroupSize = 16;
static constexpr int32_t kDf2SelectorRank = 256;
static constexpr int32_t kDf2SelectorTopK = 16;
static constexpr int32_t kDf2NumTargetTaps = 5;
static constexpr int32_t kDf2TargetLayerIds[kDf2NumTargetTaps] = {19, 23, 27, 31, 35};

// Tensor byte sizes for df2_5l_native_v64.omc / df2_5l_native_v65.omc
//   v5 legacy: 159.69 MiB | v6 Hybrid v2: 168.90 MiB | v6 All-W8: 257.50 MiB | v65 t00574080 AW4_G128: 140.74 MiB
static constexpr size_t kDf2BankBytes = 1022ULL * 163840ULL;    // Legacy v5 bank: 167,444,480 B (159.69 MiB)
static constexpr size_t kDf2BankMaxBytes = 1650ULL * 163840ULL; // v6 unified bank: 270,336,000 B (257.81 MiB)
static constexpr size_t kDf2T57Aw4G128Bytes = 147574784ULL;     // t00574080 QAT AW4_G128 bank (140.738 MiB)
static constexpr size_t kDf2AuxBytes = 431104ULL;               // 421.0 KiB (107,776 floats)
static constexpr uint32_t kDf2YOffSelProj = 16384u;             // [B-1, 256] floats
static constexpr uint32_t kDf2YOffPmu = 18432u;                 // 8 x int64_t (16 floats)
static constexpr uint32_t kDf2YOffTop16Tok = 18448u;            // v66: int32[8][16] (128 ints)
static constexpr uint32_t kDf2YOffTop16Logit = 18576u;          // v66: float[8][16] (128 floats)
static constexpr uint32_t kDf2YOffTop1Tok = 18704u;             // v66: int32[8]
static constexpr uint32_t kDf2YOffTop1Logit = 18712u;           // v66: float[8]
static constexpr uint32_t kDf2YOffXrayPmu = 18720u;             // v68: 8 x int64_t exclusive X-Ray cycles (16 floats)

// v68 8-slot non-overlapping hardware GetSystemCycle() (6.4 MHz: cyc / 6400.0 = ms) sub-stages:
//   xray_cyc[0] = UpdateCtx_FC_KV     (FC + enc_norm + 5L K/V + K norm/RoPE + KV ring scatter)
//   xray_cyc[1] = ActQuant_G256_G128  (LoadX_Dense_G256 / LoadX_Paired_G128 + fused quant scatter)
//   xray_cyc[2] = Linear_GEMMs        (aL0 preload + weight ring + Cube + FixPipe + VfDrain + GM store)
//   xray_cyc[3] = GroupedConv         (VecGroupedConv pre-conv + post-conv residual)
//   xray_cyc[4] = SlidingAttn_2K      (CubeGqaAttn / VecGqaAttn 2048-window sliding GQA)
//   xray_cyc[5] = FFN_SiLU_Quant      (Init prologue + PrecomputeRope + RmsNorm + NormRope + FFN SiLU*Up)
//   xray_cyc[6] = DraftLM_GEMM        (SymW4_B128 quant + Cube + FixPipe + span accumulation)
//   xray_cyc[7] = DraftLM_Top16       (candidate filter, merge and Top-16/Top-1 export)
// These are issue-side intervals; compare [6]+[7] when work overlaps across pipes.
struct Df2PmuStats {
    double wall_ms = 0.0;
    int64_t total_cyc = 0;
    int64_t gemm_cyc = 0;
    int64_t attn_cyc = 0;
    int64_t vec_cyc = 0;
    int64_t total_chunks = 0;
    int64_t ctx_cyc = 0;
    int64_t fused_lm_cyc = 0;
    int64_t xray_cyc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    double update_ctx_ms() const { return static_cast<double>(xray_cyc[0]) / 6400.0; }
    double act_quant_ms() const { return static_cast<double>(xray_cyc[1]) / 6400.0; }
    double linear_gemms_ms() const { return static_cast<double>(xray_cyc[2]) / 6400.0; }
    double grouped_conv_ms() const { return static_cast<double>(xray_cyc[3]) / 6400.0; }
    double sliding_attn_ms() const { return static_cast<double>(xray_cyc[4]) / 6400.0; }
    double ffn_silu_norm_ms() const { return static_cast<double>(xray_cyc[5]) / 6400.0; }
    double draft_lm_gemm_ms() const { return static_cast<double>(xray_cyc[6]) / 6400.0; }
    double draft_lm_top16_ms() const { return static_cast<double>(xray_cyc[7]) / 6400.0; }
    double total_npu_ms() const { return static_cast<double>(total_cyc) / 6400.0; }
};

#if defined(__aarch64__)
static inline void Df2CacheFlush(const void* ptr, size_t bytes)
{
    uintptr_t p = reinterpret_cast<uintptr_t>(ptr) & ~63ULL;
    uintptr_t end = reinterpret_cast<uintptr_t>(ptr) + bytes;
    for (; p < end; p += 64ULL) {
        asm volatile("dc civac, %0" ::"r"(p) : "memory");
    }
    asm volatile("dsb sy" ::: "memory");
}
static inline void Df2CacheInvalidate(const void* ptr, size_t bytes) { Df2CacheFlush(ptr, bytes); }
#else
static inline void Df2CacheFlush(const void*, size_t) {}
static inline void Df2CacheInvalidate(const void*, size_t) {}
#endif

// Helper: collapse Qwen4-35B-A3B 4-stream HC residual [4, 2048] at target_layer_ids {19,23,27,31,35}
// into a single [2048] feature vector for fc.weight concatenation ([5 * 2048 = 10240]).
// - For Df2TapMode::kHcMix: pass the 4 normalized HC mix weights w[4] from layers[L+1].attn_hc (or
//   directly copy SCR_X before layers[L+1].input_layernorm!).
// - For Df2TapMode::kHcMean: pass nullptr for hc_mix_w4 (defaults to uniform 0.25f per stream).
static inline void Df2ReduceQwen4HcStreams(const float* h_wide_4x2048, float* dst_2048,
                                           const float* hc_mix_w4 = nullptr)
{
    const float* s0 = h_wide_4x2048 + 0 * kDf2HiddenSize;
    const float* s1 = h_wide_4x2048 + 1 * kDf2HiddenSize;
    const float* s2 = h_wide_4x2048 + 2 * kDf2HiddenSize;
    const float* s3 = h_wide_4x2048 + 3 * kDf2HiddenSize;
    const float w0 = hc_mix_w4 ? hc_mix_w4[0] : 0.25f;
    const float w1 = hc_mix_w4 ? hc_mix_w4[1] : 0.25f;
    const float w2 = hc_mix_w4 ? hc_mix_w4[2] : 0.25f;
    const float w3 = hc_mix_w4 ? hc_mix_w4[3] : 0.25f;
    for (int i = 0; i < kDf2HiddenSize; ++i) {
        dst_2048[i] = w0 * s0[i] + w1 * s1[i] + w2 * s2[i] + w3 * s3[i];
    }
}

// Helper: pack B-token draft input embeddings x_init[B, 2048]:
//   row 0      = embed(anchor_tok)
//   rows 1..B-1 = embed(kDf2MaskTokenId)
static inline void Df2BuildBlockInput(const float* anchor_emb_2048, const float* mask_emb_2048, int32_t block_size,
                                      float* x_init_out)
{
    std::memcpy(x_init_out, anchor_emb_2048, kDf2HiddenSize * sizeof(float));
    for (int r = 1; r < block_size; ++r) {
        std::memcpy(x_init_out + static_cast<size_t>(r) * kDf2HiddenSize, mask_emb_2048,
                    kDf2HiddenSize * sizeof(float));
    }
}

// Exact DFlash2 CandidateSelector sequential greedy path walk over top-K=16 logits.
// If pre_codebook or suc_codebook is nullptr, falls back to direct argmax(logits[i]).
static inline void Df2SelectCandidates(
    const float* logits_bm1_x_vocab, // [(B-1), vocab_size]
    const float* sel_proj_bm1_x_256, // [(B-1), 256] (optional if codebooks == nullptr)
    const float* pre_codebook,       // [vocab_size, 256] FP32 (or nullptr -> argmax)
    const float* suc_codebook,       // [vocab_size, 256] FP32 (or nullptr -> argmax)
    int32_t anchor_tok,
    int32_t num_proposals, // B - 1 (7 for B=8)
    int32_t vocab_size, int32_t* draft_tokens_out)
{
    if (!pre_codebook || !suc_codebook || !sel_proj_bm1_x_256) {
        for (int i = 0; i < num_proposals; ++i) {
            const float* row = logits_bm1_x_vocab + static_cast<size_t>(i) * vocab_size;
            int32_t best_id = 0;
            float best_v = row[0];
            for (int v = 1; v < vocab_size; ++v) {
                if (row[v] > best_v) {
                    best_v = row[v];
                    best_id = v;
                }
            }
            draft_tokens_out[i] = best_id;
        }
        return;
    }

    int32_t prev = anchor_tok;
    std::pair<float, int32_t> topk[kDf2SelectorTopK];
    for (int i = 0; i < num_proposals; ++i) {
        const float* row = logits_bm1_x_vocab + static_cast<size_t>(i) * vocab_size;
        for (int k = 0; k < kDf2SelectorTopK; ++k)
            topk[k] = {-1e30f, 0};
        for (int v = 0; v < vocab_size; ++v) {
            float lv = row[v];
            if (lv > topk[kDf2SelectorTopK - 1].first) {
                int p = kDf2SelectorTopK - 1;
                while (p > 0 && lv > topk[p - 1].first) {
                    topk[p] = topk[p - 1];
                    --p;
                }
                topk[p] = {lv, v};
            }
        }
        const float* pre = pre_codebook + static_cast<size_t>(prev) * kDf2SelectorRank;
        const float* prj = sel_proj_bm1_x_256 + static_cast<size_t>(i) * kDf2SelectorRank;
        float best_score = -1e30f;
        int32_t best_id = topk[0].second;
        for (int k = 0; k < kDf2SelectorTopK; ++k) {
            const float* suc = suc_codebook + static_cast<size_t>(topk[k].second) * kDf2SelectorRank;
            float dot = 0.0f;
            for (int d = 0; d < kDf2SelectorRank; ++d)
                dot += pre[d] * suc[d] * prj[d];
            float score = topk[k].first + dot;
            if (score > best_score) {
                best_score = score;
                best_id = topk[k].second;
            }
        }
        draft_tokens_out[i] = best_id;
        prev = best_id;
    }
}

// ============================================================================
// Compact Per-Row Int8 CandidateSelector Codebooks (df2_selector_codebooks_q8.bin)
//   64B header ("DF2SCQ8\0") + pre_codebook[248320] + suc_codebook[248320]
//   Each row: int8_t q[256] + float scale (260 B) -> 123.145 MiB total
//   Parity vs BF16: mean cos = 0.9999992, top-1 match = 99.8%
// ============================================================================
struct Df2SelQ8Header {
    char magic[8];        // "DF2SCQ8\0"
    uint32_t version;     // 1
    uint32_t vocab_size;  // 248320
    uint32_t rank;        // 256
    uint32_t row_stride;  // 260
    uint32_t top_k;       // 16
    uint32_t reserved;    // 0
    uint64_t pre_offset;  // 64
    uint64_t suc_offset;  // 64563264
    uint64_t total_bytes; // 129126464
    uint64_t pad;         // 0
};
static_assert(sizeof(Df2SelQ8Header) == 64, "Df2SelQ8Header must be 64B");

struct Df2SelQ8Row {
    int8_t q[256];
    float scale;
};
static_assert(sizeof(Df2SelQ8Row) == 260, "Df2SelQ8Row must be 260B");

struct Df2SelectorStats {
    int n_positions = 0;
    int n_flipped = 0;
    float sum_abs_dot = 0.0f;
    float sum_margin = 0.0f;
};

struct Df2SelectorCodebooksQ8 {
    int fd = -1;
    uint8_t* map_base = nullptr;
    size_t map_bytes = 0;
    const Df2SelQ8Row* pre_rows = nullptr;
    const Df2SelQ8Row* suc_rows = nullptr;
    int32_t vocab_size = 0;
    int32_t top_k = 16;

    bool Load(const std::string& path)
    {
        Unload();
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0)
            return false;
        struct stat st {};
        if (fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(Df2SelQ8Header))) {
            ::close(fd);
            fd = -1;
            return false;
        }
        map_bytes = static_cast<size_t>(st.st_size);
        void* p = mmap(nullptr, map_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            ::close(fd);
            fd = -1;
            map_bytes = 0;
            return false;
        }
        map_base = static_cast<uint8_t*>(p);
        const Df2SelQ8Header* hdr = reinterpret_cast<const Df2SelQ8Header*>(map_base);
        if (std::memcmp(hdr->magic, "DF2SCQ8\0", 8) != 0 || hdr->version != 1u || hdr->rank != 256u ||
            hdr->row_stride != sizeof(Df2SelQ8Row) ||
            hdr->pre_offset + static_cast<uint64_t>(hdr->vocab_size) * sizeof(Df2SelQ8Row) > map_bytes ||
            hdr->suc_offset + static_cast<uint64_t>(hdr->vocab_size) * sizeof(Df2SelQ8Row) > map_bytes) {
            Unload();
            return false;
        }
        madvise(map_base, map_bytes, MADV_RANDOM);
        pre_rows = reinterpret_cast<const Df2SelQ8Row*>(map_base + hdr->pre_offset);
        suc_rows = reinterpret_cast<const Df2SelQ8Row*>(map_base + hdr->suc_offset);
        vocab_size = static_cast<int32_t>(hdr->vocab_size);
        top_k = static_cast<int32_t>(hdr->top_k);
        return true;
    }

    void Unload()
    {
        if (map_base) {
            munmap(map_base, map_bytes);
            map_base = nullptr;
        }
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
        map_bytes = 0;
        pre_rows = nullptr;
        suc_rows = nullptr;
        vocab_size = 0;
    }

    bool ready() const { return pre_rows != nullptr && suc_rows != nullptr && vocab_size > 0; }
    ~Df2SelectorCodebooksQ8() { Unload(); }
};

static inline float Df2DotCtxQ8_256(const float* __restrict__ ctx256, const int8_t* __restrict__ q256, float qScale)
{
#if defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);
    for (int d = 0; d < 256; d += 16) {
        int8x16_t vq = vld1q_s8(q256 + d);
        int16x8_t lo16 = vmovl_s8(vget_low_s8(vq));
        int16x8_t hi16 = vmovl_s8(vget_high_s8(vq));
        float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
        float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
        float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
        float32x4_t f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
        acc0 = vfmaq_f32(acc0, vld1q_f32(ctx256 + d + 0), f0);
        acc1 = vfmaq_f32(acc1, vld1q_f32(ctx256 + d + 4), f1);
        acc2 = vfmaq_f32(acc2, vld1q_f32(ctx256 + d + 8), f2);
        acc3 = vfmaq_f32(acc3, vld1q_f32(ctx256 + d + 12), f3);
    }
    float32x4_t sum = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    return vaddvq_f32(sum) * qScale;
#else
    float sum = 0.0f;
    for (int d = 0; d < 256; ++d)
        sum += ctx256[d] * static_cast<float>(q256[d]);
    return sum * qScale;
#endif
}

// Fast (<0.02 ms) Exact DFlash2 CandidateSelector over NPU-exported Top-16 (tok, logit) + Q8 codebooks!
//   S_t(prev, cand) = unary_logit(cand) + <pre_codebook[prev] * sel_proj[t], suc_codebook[cand]>
static inline void Df2SelectCandidatesQ8(const Df2SelectorCodebooksQ8& cb,
                                         const int32_t* top16_tok,      // [num_proposals, 16]
                                         const float* top16_logit,      // [num_proposals, 16]
                                         const float* sel_proj_bm1_256, // [num_proposals, 256]
                                         int32_t anchor_tok,
                                         int32_t num_proposals, // K = B - 1
                                         int32_t* draft_tokens_out, Df2SelectorStats* stats = nullptr)
{
    if (!cb.ready() || !sel_proj_bm1_256) {
        for (int i = 0; i < num_proposals; ++i)
            draft_tokens_out[i] = top16_tok[i * 16];
        return;
    }
    alignas(64) float ctx[256];
    int32_t prev = anchor_tok;
    for (int i = 0; i < num_proposals; ++i) {
        const int32_t* cTok = top16_tok + i * 16;
        const float* cLog = top16_logit + i * 16;
        if (prev < 0 || prev >= cb.vocab_size) {
            draft_tokens_out[i] = cTok[0];
            prev = cTok[0];
            continue;
        }
        const Df2SelQ8Row& preRow = cb.pre_rows[prev];
        const float* prj = sel_proj_bm1_256 + static_cast<size_t>(i) * 256u;
        const float preSc = preRow.scale;
#if defined(__aarch64__)
        float32x4_t vPreSc = vdupq_n_f32(preSc);
        for (int d = 0; d < 256; d += 16) {
            int8x16_t vq = vld1q_s8(preRow.q + d);
            int16x8_t lo16 = vmovl_s8(vget_low_s8(vq));
            int16x8_t hi16 = vmovl_s8(vget_high_s8(vq));
            float32x4_t f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), vPreSc);
            float32x4_t f1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vPreSc);
            float32x4_t f2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), vPreSc);
            float32x4_t f3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vPreSc);
            vst1q_f32(ctx + d + 0, vmulq_f32(f0, vld1q_f32(prj + d + 0)));
            vst1q_f32(ctx + d + 4, vmulq_f32(f1, vld1q_f32(prj + d + 4)));
            vst1q_f32(ctx + d + 8, vmulq_f32(f2, vld1q_f32(prj + d + 8)));
            vst1q_f32(ctx + d + 12, vmulq_f32(f3, vld1q_f32(prj + d + 12)));
        }
#else
        for (int d = 0; d < 256; ++d) {
            ctx[d] = (static_cast<float>(preRow.q[d]) * preSc) * prj[d];
        }
#endif
        int bestK = 0;
        float bestScore = -1e30f;
        float dot0 = 0.0f;
        for (int k = 0; k < 16; ++k) {
            int32_t cid = cTok[k];
            if (cid < 0 || cid >= cb.vocab_size)
                continue;
            const Df2SelQ8Row& sucRow = cb.suc_rows[cid];
            float dot = Df2DotCtxQ8_256(ctx, sucRow.q, sucRow.scale);
            if (k == 0)
                dot0 = dot;
            float sc = cLog[k] + dot;
            if (sc > bestScore) {
                bestScore = sc;
                bestK = k;
            }
        }
        if (stats) {
            ++stats->n_positions;
            if (bestK != 0)
                ++stats->n_flipped;
            stats->sum_abs_dot += std::fabs(dot0);
            if (cTok[1] >= 0)
                stats->sum_margin += (cLog[0] - cLog[1]);
        }
        draft_tokens_out[i] = cTok[bestK];
        prev = cTok[bestK];
    }
}

struct DFlash2Bridge {
    void* rt_lib = nullptr;
    void* hiai_lib = nullptr;
    void* comp = nullptr;
    void* exec = nullptr;
    void* in_t[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    void* dummy_lm_t = nullptr; // 16 MiB [16, 1048576] UINT8 placeholder for 6-input OMC when unfused
    void* out_t[1] = {nullptr};
    size_t n_inputs = 5;

    uint8_t* w_bank = nullptr;  // 160-258 MiB ION
    float* aux_f32 = nullptr;   // 512 KiB ION
    float* state_kv = nullptr;  // 16 MiB ION (10 MiB FP16 KV + 6 MiB FP32 scratch)
    int32_t* cmd_buf = nullptr; // 1 KiB ION
    float* x_in = nullptr;      // 384 KiB ION
    float* y_out = nullptr;     // 80 KiB ION

    uint32_t ctx_len = 0;      // Total committed context positions in persistent KV cache
    bool all_w8 = false;       // v6: false = Hybrid v2 (fc+L0 W8, L1..4 AW4); true = All-W8 (fc+L0..4 W8)
    bool aw4_g128 = false;     // v65: true = t00574080 QAT AW4_G128 bank (flags & 8u)
    bool has_fused_lm = false; // v66: true when 6-input OMC has valid external SymW4_B128 lm_bank bound
    bool owns_lm_t = false;    // external tensors and the separate dummy are not owned via in_t[5]
    uint32_t lm_byte_off = 0;  // byte offset into in_t[5] (0 for unified bank_40, 16 MiB for OutHC+SymW4 bank_40)
    size_t bank_cap = 0;       // Allocated w_bank ION tensor size
    bool ready = false;

    using RunSyncFn = int (*)(void*, void**, size_t, void**, size_t);
    using DestroyPtrFn = void (*)(void**);
    RunSyncFn fn_run_sync = nullptr;
    DestroyPtrFn fn_destroy_t = nullptr;
    DestroyPtrFn fn_destroy_ex = nullptr;
    DestroyPtrFn fn_destroy_cmp = nullptr;

    static bool LoadFileIntoBuf(const std::string& path, void* dst, size_t expected_bytes, bool allow_smaller = false)
    {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0)
            return false;
        struct stat st {};
        if (fstat(fd, &st) != 0 || st.st_size <= 0) {
            ::close(fd);
            return false;
        }
        size_t want = static_cast<size_t>(st.st_size);
        if (allow_smaller) {
            if (want > expected_bytes) {
                ::close(fd);
                return false;
            }
        } else {
            if (want != expected_bytes) {
                ::close(fd);
                return false;
            }
        }
        size_t got = 0;
        uint8_t* p = static_cast<uint8_t*>(dst);
        while (got < want) {
            ssize_t r = ::pread(fd, p + got, std::min<size_t>(16ULL << 20, want - got), static_cast<off_t>(got));
            if (r <= 0)
                break;
            got += static_cast<size_t>(r);
        }
        ::close(fd);
        if (got != want)
            return false;
        Df2CacheFlush(dst, want);
        return true;
    }

    int ReloadBank(const std::string& bank_path, bool use_all_w8, bool use_aw4_g128 = false)
    {
        if (!ready || !w_bank || bank_cap == 0)
            return -1;
        if (!LoadFileIntoBuf(bank_path, w_bank, bank_cap, true))
            return -2;
        all_w8 = use_all_w8;
        aw4_g128 = use_aw4_g128 || (bank_path.find("aw4g128") != std::string::npos);
        return 0;
    }

    int Init(const std::string& omc_path, const std::string& bank_path, const std::string& aux_path,
             bool use_aw4_g128 = false, void* ext_lm_bank_tensor = nullptr, uint32_t ext_lm_byte_off = 0u)
    {
        Destroy();
        rt_lib = dlopen("libneural_network_runtime.so", RTLD_NOW);
        if (!rt_lib)
            return -1;

        using GetAllDevFn = int (*)(const size_t**, uint32_t*);
        using GetDevNameFn = int (*)(size_t, const char**);
        using CtorFileFn = void* (*)(const char*);
        using SetDevFn = int (*)(void*, size_t);
        using SetPerfFn = int (*)(void*, int);
        using BuildFn = int (*)(void*);
        using CtorExecFn = void* (*)(void*);
        using CreateDescFn = void* (*)(const void*, size_t);
        using CreateTensorFn = void* (*)(size_t, void*);
        using GetDataFn = void* (*)(void*);

        auto getAllDev = reinterpret_cast<GetAllDevFn>(dlsym(rt_lib, "OH_NNDevice_GetAllDevicesID"));
        auto getDevName = reinterpret_cast<GetDevNameFn>(dlsym(rt_lib, "OH_NNDevice_GetName"));
        auto ctorFile = reinterpret_cast<CtorFileFn>(dlsym(rt_lib, "OH_NNCompilation_ConstructWithOfflineModelFile"));
        auto setDev = reinterpret_cast<SetDevFn>(dlsym(rt_lib, "OH_NNCompilation_SetDevice"));
        auto setPerf = reinterpret_cast<SetPerfFn>(dlsym(rt_lib, "OH_NNCompilation_SetPerformanceMode"));
        auto build = reinterpret_cast<BuildFn>(dlsym(rt_lib, "OH_NNCompilation_Build"));
        auto ctorExec = reinterpret_cast<CtorExecFn>(dlsym(rt_lib, "OH_NNExecutor_Construct"));
        auto createInD = reinterpret_cast<CreateDescFn>(dlsym(rt_lib, "OH_NNExecutor_CreateInputTensorDesc"));
        auto createOutD = reinterpret_cast<CreateDescFn>(dlsym(rt_lib, "OH_NNExecutor_CreateOutputTensorDesc"));
        auto destroyDesc = reinterpret_cast<DestroyPtrFn>(dlsym(rt_lib, "OH_NNTensorDesc_Destroy"));
        auto createTensor = reinterpret_cast<CreateTensorFn>(dlsym(rt_lib, "OH_NNTensor_Create"));
        auto getData = reinterpret_cast<GetDataFn>(dlsym(rt_lib, "OH_NNTensor_GetDataBuffer"));
        using GetSizeFn = int (*)(void*, size_t*);
        auto getSize = reinterpret_cast<GetSizeFn>(dlsym(rt_lib, "OH_NNTensor_GetSize"));
        fn_run_sync = reinterpret_cast<RunSyncFn>(dlsym(rt_lib, "OH_NNExecutor_RunSync"));
        fn_destroy_t = reinterpret_cast<DestroyPtrFn>(dlsym(rt_lib, "OH_NNTensor_Destroy"));
        fn_destroy_ex = reinterpret_cast<DestroyPtrFn>(dlsym(rt_lib, "OH_NNExecutor_Destroy"));
        fn_destroy_cmp = reinterpret_cast<DestroyPtrFn>(dlsym(rt_lib, "OH_NNCompilation_Destroy"));

        hiai_lib = dlopen("libhiai_foundation.so", RTLD_NOW);
        using SetDevOrderFn = int (*)(void*, const int*, size_t);
        using SetCacheFn = int (*)(void*, uint8_t);
        auto setDevOrder = hiai_lib ?
                               reinterpret_cast<SetDevOrderFn>(dlsym(hiai_lib, "HMS_HiAIOptions_SetModelDeviceOrder")) :
                               nullptr;
        auto setCache = hiai_lib ? reinterpret_cast<SetCacheFn>(dlsym(hiai_lib, "HMS_HiAITensor_SetCacheStatus")) :
                                   nullptr;

        const size_t* devs = nullptr;
        uint32_t nd = 0;
        if (!getAllDev || getAllDev(&devs, &nd) != 0 || nd == 0)
            return -2;
        size_t npu_id = devs[0];
        for (uint32_t i = 0; i < nd; ++i) {
            const char* nm = nullptr;
            if (getDevName(devs[i], &nm) == 0 && nm && std::strcmp(nm, "HIAI_F") == 0) {
                npu_id = devs[i];
                break;
            }
        }

        comp = ctorFile(omc_path.c_str());
        if (!comp)
            return -3;
        setDev(comp, npu_id);
        if (setPerf)
            setPerf(comp, 4); // EXTREME (note: do NOT call SetBandMode(3) which halves KirinX90 NPU clock!)
        if (setDevOrder) {
            int dord[1] = {0};
            setDevOrder(comp, dord, 1);
        }
        if (build(comp) != 0)
            return -4;

        exec = ctorExec(comp);
        if (!exec)
            return -5;
        for (size_t i = 0; i < 5; ++i) {
            void* d = createInD(exec, i);
            in_t[i] = createTensor(npu_id, d);
            destroyDesc(&d);
            if (!in_t[i])
                return -6;
        }
        // Auto-detect v66/v68 6-input OMC (input 5 = external zero-copy SymW4_B128 lm_bank [16, 1048576] UINT8).
        // Always allocate a matching [16, 1048576] UINT8 dummy_lm_t placeholder so unfused 6-input dispatches
        // satisfy HiAI's OH_NNTensorDesc shape check (never alias in_t[0] whose shape is [1650, 163840]!).
        n_inputs = 5;
        has_fused_lm = false;
        owns_lm_t = false;
        lm_byte_off = 0u;
        {
            void* d5 = createInD(exec, 5);
            if (d5) {
                n_inputs = 6;
                dummy_lm_t = createTensor(npu_id, d5);
                destroyDesc(&d5);
                if (!dummy_lm_t)
                    return -6;
                if (setCache)
                    setCache(dummy_lm_t, 2);
                if (ext_lm_bank_tensor) {
                    in_t[5] = ext_lm_bank_tensor;
                    owns_lm_t = false;
                    has_fused_lm = true;
                    lm_byte_off = ext_lm_byte_off;
                } else {
                    in_t[5] = dummy_lm_t;
                    owns_lm_t = false;
                    has_fused_lm = false;
                    lm_byte_off = 0u;
                }
            }
        }
        {
            void* d = createOutD(exec, 0);
            out_t[0] = createTensor(npu_id, d);
            destroyDesc(&d);
            if (!out_t[0])
                return -7;
        }

        // Disable redundant per-dispatch kernel ION cache flushing on 160 MiB w_bank + 16 MiB state_kv
        // (we flush/invalidate only the tiny active cmd/x_in/y_out ranges via dc civac!).
        if (setCache) {
            for (size_t i = 0; i < 5; ++i)
                setCache(in_t[i], 2);
            setCache(out_t[0], 2);
        }

        w_bank = static_cast<uint8_t*>(getData(in_t[0]));
        aux_f32 = static_cast<float*>(getData(in_t[1]));
        state_kv = static_cast<float*>(getData(in_t[2]));
        cmd_buf = static_cast<int32_t*>(getData(in_t[3]));
        x_in = static_cast<float*>(getData(in_t[4]));
        y_out = static_cast<float*>(getData(out_t[0]));

        bank_cap = kDf2BankBytes;
        if (getSize)
            getSize(in_t[0], &bank_cap);

        if (!LoadFileIntoBuf(bank_path, w_bank, bank_cap, true))
            return -8;
        if (!LoadFileIntoBuf(aux_path, aux_f32, kDf2AuxBytes, false))
            return -9;
        std::memset(state_kv, 0, 16ULL * 1024ULL * 1024ULL);
        Df2CacheFlush(state_kv, 16ULL * 1024ULL * 1024ULL);

        ctx_len = 0;
        all_w8 = false;
        aw4_g128 = use_aw4_g128 || (bank_path.find("aw4g128") != std::string::npos);
        ready = true;
        return 0;
    }

    void BindExternalLmBank(void* ext_lm_bank_tensor, uint32_t ext_lm_byte_off)
    {
        if (n_inputs < 6)
            return;
        if (owns_lm_t && in_t[5] && fn_destroy_t)
            fn_destroy_t(&in_t[5]);
        owns_lm_t = false;
        if (ext_lm_bank_tensor) {
            in_t[5] = ext_lm_bank_tensor;
            has_fused_lm = true;
            lm_byte_off = ext_lm_byte_off;
        } else {
            in_t[5] = dummy_lm_t;
            has_fused_lm = false;
            lm_byte_off = 0u;
        }
    }

    void Destroy()
    {
        ready = false;
        if (owns_lm_t && in_t[5] && fn_destroy_t)
            fn_destroy_t(&in_t[5]);
        in_t[5] = nullptr;
        if (dummy_lm_t && fn_destroy_t)
            fn_destroy_t(&dummy_lm_t);
        dummy_lm_t = nullptr;
        owns_lm_t = false;
        has_fused_lm = false;
        n_inputs = 5;
        for (size_t i = 0; i < 5; ++i) {
            if (in_t[i] && fn_destroy_t)
                fn_destroy_t(&in_t[i]);
            in_t[i] = nullptr;
        }
        if (out_t[0] && fn_destroy_t)
            fn_destroy_t(&out_t[0]);
        out_t[0] = nullptr;
        if (exec && fn_destroy_ex)
            fn_destroy_ex(&exec);
        exec = nullptr;
        if (comp && fn_destroy_cmp)
            fn_destroy_cmp(&comp);
        comp = nullptr;
        if (hiai_lib) {
            dlclose(hiai_lib);
            hiai_lib = nullptr;
        }
        if (rt_lib) {
            dlclose(rt_lib);
            rt_lib = nullptr;
        }
    }

    ~DFlash2Bridge() { Destroy(); }

    int DispatchAndReadPmu(Df2PmuStats* stats)
    {
        Df2CacheFlush(cmd_buf, 256 * sizeof(int32_t));
        auto t0 = std::chrono::steady_clock::now();
        int rc = fn_run_sync(exec, in_t, n_inputs, out_t, 1);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!rc)
            ReadDf2Output(stats, ms);
        return rc;
    }

    // Read-only after either successful RunSync or a matching device ticket.
    void ReadDf2Output(Df2PmuStats* stats, double ms) const
    {
        // Fused LM with skip_hfinal_copy writes only the selector, PMU and
        // candidate tail. Keep the full invalidate for every other command.
        if ((cmd_buf[6] & 48) == 48) {
            Df2CacheInvalidate(y_out + kDf2YOffSelProj, (kDf2YOffXrayPmu + 16u - kDf2YOffSelProj) * sizeof(float));
        } else {
            Df2CacheInvalidate(y_out, 20480 * sizeof(float));
        }
        if (stats) {
            stats->wall_ms = ms;
            const int64_t* p = reinterpret_cast<const int64_t*>(y_out + kDf2YOffPmu);
            stats->total_cyc = p[0];
            stats->gemm_cyc = p[1];
            stats->attn_cyc = p[2];
            stats->vec_cyc = p[3];
            stats->total_chunks = p[4];
            stats->ctx_cyc = p[5];
            stats->fused_lm_cyc = (n_inputs >= 6) ? p[6] : 0;
            const int64_t* xr = reinterpret_cast<const int64_t*>(y_out + kDf2YOffXrayPmu);
            for (int i = 0; i < 8; ++i)
                stats->xray_cyc[i] = (n_inputs >= 6) ? xr[i] : 0;
        }
    }

    // Ingest new_ctx (any count >= 1; automatically chunks in batches of 8) concatenated
    // 5-layer target hidden states [new_ctx, 10240] into DFlash2's persistent KV cache.
    int UpdateCtx(const float* ctx_cat_10240, uint32_t new_ctx, float* ctx_h_out = nullptr,
                  Df2PmuStats* stats = nullptr)
    {
        if (!ready)
            return -1;
        uint32_t done = 0;
        while (done < new_ctx) {
            uint32_t n = std::min<uint32_t>(8u, new_ctx - done);
            std::memcpy(x_in + 16384u, ctx_cat_10240 + static_cast<size_t>(done) * 10240u,
                        static_cast<size_t>(n) * 10240u * sizeof(float));
            Df2CacheFlush(x_in + 16384u, static_cast<size_t>(n) * 10240u * sizeof(float));
            cmd_buf[0] = 1; // UPDATE_CTX
            cmd_buf[1] = kDf2DefaultBlock;
            cmd_buf[2] = static_cast<int32_t>(ctx_len);
            cmd_buf[3] = static_cast<int32_t>(ctx_len);
            cmd_buf[4] = static_cast<int32_t>(n);
            cmd_buf[5] = static_cast<int32_t>(ctx_len);
            cmd_buf[6] = (all_w8 ? 4 : 0) | (aw4_g128 ? 8 : 0);
            int rc = DispatchAndReadPmu(stats);
            if (rc != 0)
                return rc;
            if (ctx_h_out) {
                std::memcpy(ctx_h_out + static_cast<size_t>(done) * kDf2HiddenSize, y_out,
                            static_cast<size_t>(n) * kDf2HiddenSize * sizeof(float));
            }
            ctx_len += n;
            done += n;
        }
        return 0;
    }

    // Run 5-layer DFlash2 draft block in ONE single NPU dispatch (B in [1..8]).
    int DraftBlock(const float* x_init_b_x_2048, uint32_t block_size, float* h_final_out, float* sel_proj_out = nullptr,
                   bool run_selector = true, Df2PmuStats* stats = nullptr)
    {
        if (!ready || block_size == 0 || block_size > 8)
            return -1;
        std::memcpy(x_in, x_init_b_x_2048, static_cast<size_t>(block_size) * kDf2HiddenSize * sizeof(float));
        Df2CacheFlush(x_in, static_cast<size_t>(block_size) * kDf2HiddenSize * sizeof(float));
        cmd_buf[0] = 0; // DRAFT_BLOCK
        cmd_buf[1] = static_cast<int32_t>(block_size);
        cmd_buf[2] = static_cast<int32_t>(ctx_len);
        cmd_buf[3] = static_cast<int32_t>(ctx_len);
        cmd_buf[4] = 0;
        cmd_buf[5] = 0;
        cmd_buf[6] = (run_selector ? 1 : 0) | (all_w8 ? 4 : 0) | (aw4_g128 ? 8 : 0);
        int rc = DispatchAndReadPmu(stats);
        if (rc != 0)
            return rc;
        if (h_final_out) {
            std::memcpy(h_final_out, y_out, static_cast<size_t>(block_size) * kDf2HiddenSize * sizeof(float));
        }
        if (sel_proj_out && run_selector && block_size > 1) {
            std::memcpy(sel_proj_out, y_out + kDf2YOffSelProj,
                        static_cast<size_t>(block_size - 1) * kDf2SelectorRank * sizeof(float));
        }
        return 0;
    }

    // FUSED single-dispatch context append (1 <= new_ctx <= 8) + 5L draft block!
    // Ideal for the steady-state speculative decode loop after target verify accepts `new_ctx` tokens.
    int UpdateCtxAndDraft(const float* ctx_cat_10240, uint32_t new_ctx, const float* x_init_b_x_2048,
                          uint32_t block_size, float* h_final_out, float* sel_proj_out = nullptr,
                          bool run_selector = true, Df2PmuStats* stats = nullptr)
    {
        if (!ready || block_size == 0 || block_size > 8)
            return -1;
        if (new_ctx == 0) {
            return DraftBlock(x_init_b_x_2048, block_size, h_final_out, sel_proj_out, run_selector, stats);
        }
        if (new_ctx > 8) {
            int rc = UpdateCtx(ctx_cat_10240, new_ctx - 8, nullptr, nullptr);
            if (rc != 0)
                return rc;
            ctx_cat_10240 += static_cast<size_t>(new_ctx - 8) * 10240u;
            new_ctx = 8;
        }
        std::memcpy(x_in, x_init_b_x_2048, static_cast<size_t>(block_size) * kDf2HiddenSize * sizeof(float));
        std::memcpy(x_in + 16384u, ctx_cat_10240, static_cast<size_t>(new_ctx) * 10240u * sizeof(float));
        Df2CacheFlush(x_in, (16384u + static_cast<size_t>(new_ctx) * 10240u) * sizeof(float));
        cmd_buf[0] = 2; // FUSED UPDATE_CTX_AND_DRAFT
        cmd_buf[1] = static_cast<int32_t>(block_size);
        cmd_buf[2] = static_cast<int32_t>(ctx_len);
        cmd_buf[3] = static_cast<int32_t>(ctx_len + new_ctx);
        cmd_buf[4] = static_cast<int32_t>(new_ctx);
        cmd_buf[5] = static_cast<int32_t>(ctx_len);
        cmd_buf[6] = (run_selector ? 1 : 0) | (all_w8 ? 4 : 0) | (aw4_g128 ? 8 : 0);
        int rc = DispatchAndReadPmu(stats);
        if (rc != 0)
            return rc;
        ctx_len += new_ctx;
        if (h_final_out) {
            std::memcpy(h_final_out, y_out, static_cast<size_t>(block_size) * kDf2HiddenSize * sizeof(float));
        }
        if (sel_proj_out && run_selector && block_size > 1) {
            std::memcpy(sel_proj_out, y_out + kDf2YOffSelProj,
                        static_cast<size_t>(block_size - 1) * kDf2SelectorRank * sizeof(float));
        }
        return 0;
    }

    // Stage one fused dispatch without advancing KV. The owner must join a
    // successful RunSync before committing new_ctx or reusing these buffers.
    int PrepareFusedLm(const float* ctx_cat_10240, uint32_t new_ctx, const float* x_init_b_x_2048, uint32_t block_size,
                       bool run_selector, uint32_t ticket)
    {
        if (!ready || !has_fused_lm || n_inputs < 6 || block_size < 2 || block_size > 8 || new_ctx > 8)
            return -1;
        // A caller may prepare the block directly in the ION input. The
        // context starts after all eight rows, even on a short tail step.
        if (x_init_b_x_2048 != x_in) {
            std::memcpy(x_in, x_init_b_x_2048, static_cast<size_t>(block_size) * kDf2HiddenSize * sizeof(float));
        }
        if (new_ctx > 0) {
            std::memcpy(x_in + 16384u, ctx_cat_10240, static_cast<size_t>(new_ctx) * 10240u * sizeof(float));
            Df2CacheFlush(x_in, (16384u + static_cast<size_t>(new_ctx) * 10240u) * sizeof(float));
            cmd_buf[0] = 2; // FUSED UPDATE_CTX_AND_DRAFT
            cmd_buf[1] = static_cast<int32_t>(block_size);
            cmd_buf[2] = static_cast<int32_t>(ctx_len);
            cmd_buf[3] = static_cast<int32_t>(ctx_len + new_ctx);
            cmd_buf[4] = static_cast<int32_t>(new_ctx);
            cmd_buf[5] = static_cast<int32_t>(ctx_len);
        } else {
            Df2CacheFlush(x_in, static_cast<size_t>(block_size) * kDf2HiddenSize * sizeof(float));
            cmd_buf[0] = 0; // DRAFT_BLOCK
            cmd_buf[1] = static_cast<int32_t>(block_size);
            cmd_buf[2] = static_cast<int32_t>(ctx_len);
            cmd_buf[3] = static_cast<int32_t>(ctx_len);
            cmd_buf[4] = 0;
            cmd_buf[5] = 0;
        }
        // flags: bit0=selector, bit2=all_w8, bit3=aw4_g128, bit4=fused_lm_top16, bit5=skip_hfinal_copy
        cmd_buf[6] = (run_selector ? 1 : 0) | (all_w8 ? 4 : 0) | (aw4_g128 ? 8 : 0) | 16 | 32;
        cmd_buf[7] = static_cast<int32_t>(lm_byte_off);
        cmd_buf[8] = static_cast<int32_t>(ticket);
        if (ticket)
            cmd_buf[6] |= 128; // early output notification on supported W32 kernels
        return 0;
    }

    // v66 synchronous API, including the Ki-DLV and independent reference paths.
    int UpdateCtxAndDraftFusedLm(const float* ctx_cat_10240, uint32_t new_ctx, const float* x_init_b_x_2048,
                                 uint32_t block_size, float* sel_proj_out, int32_t* top1_tok_out, float* top1_logit_out,
                                 int32_t* top16_tok_out, float* top16_logit_out, bool run_selector = true,
                                 Df2PmuStats* stats = nullptr)
    {
        if (!ready || !has_fused_lm || n_inputs < 6 || block_size < 2 || block_size > 8)
            return -1;
        if (new_ctx > 8) {
            int rc = UpdateCtx(ctx_cat_10240, new_ctx - 8, nullptr, nullptr);
            if (rc != 0)
                return rc;
            ctx_cat_10240 += static_cast<size_t>(new_ctx - 8) * 10240u;
            new_ctx = 8;
        }
        int rc = PrepareFusedLm(ctx_cat_10240, new_ctx, x_init_b_x_2048, block_size, run_selector, 0);
        if (rc != 0)
            return rc;
        rc = DispatchAndReadPmu(stats);
        if (rc != 0)
            return rc;
        ctx_len += new_ctx;
        const uint32_t K = block_size - 1u;
        if (sel_proj_out && run_selector) {
            std::memcpy(sel_proj_out, y_out + kDf2YOffSelProj,
                        static_cast<size_t>(K) * kDf2SelectorRank * sizeof(float));
        }
        const int32_t* yI32 = reinterpret_cast<const int32_t*>(y_out);
        if (top1_tok_out)
            std::memcpy(top1_tok_out, yI32 + kDf2YOffTop1Tok, static_cast<size_t>(K) * sizeof(int32_t));
        if (top1_logit_out)
            std::memcpy(top1_logit_out, y_out + kDf2YOffTop1Logit, static_cast<size_t>(K) * sizeof(float));
        if (top16_tok_out)
            std::memcpy(top16_tok_out, yI32 + kDf2YOffTop16Tok, static_cast<size_t>(K) * 16u * sizeof(int32_t));
        if (top16_logit_out)
            std::memcpy(top16_logit_out, y_out + kDf2YOffTop16Logit, static_cast<size_t>(K) * 16u * sizeof(float));
        return 0;
    }

    // O(1) rollback of persistent context KV length (zero copy; ring slots >= new_ctx_len are ignored).
    void Rollback(uint32_t new_ctx_len)
    {
        if (new_ctx_len < ctx_len)
            ctx_len = new_ctx_len;
    }
};

// ---- Clean C-style Integration API for v64/v65/v66 Runner ----
inline int df2_init(DFlash2Bridge* b, const char* omc_path, const char* bank_path, const char* aux_path,
                    bool use_aw4_g128 = false, void* ext_lm_bank_tensor = nullptr, uint32_t ext_lm_byte_off = 0u)
{
    return b->Init(omc_path, bank_path, aux_path, use_aw4_g128, ext_lm_bank_tensor, ext_lm_byte_off);
}
inline int df2_update_ctx(DFlash2Bridge* b, const float* ctx_cat_10240, uint32_t new_ctx, float* ctx_h_out = nullptr,
                          Df2PmuStats* stats = nullptr)
{
    return b->UpdateCtx(ctx_cat_10240, new_ctx, ctx_h_out, stats);
}
inline int df2_draft_block(DFlash2Bridge* b, const float* x_init_b_x_2048, uint32_t block_size, float* h_final_out,
                           float* sel_proj_out = nullptr, bool run_selector = true, Df2PmuStats* stats = nullptr)
{
    return b->DraftBlock(x_init_b_x_2048, block_size, h_final_out, sel_proj_out, run_selector, stats);
}
inline int df2_update_and_draft(DFlash2Bridge* b, const float* ctx_cat_10240, uint32_t new_ctx,
                                const float* x_init_b_x_2048, uint32_t block_size, float* h_final_out,
                                float* sel_proj_out = nullptr, bool run_selector = true, Df2PmuStats* stats = nullptr)
{
    return b->UpdateCtxAndDraft(ctx_cat_10240, new_ctx, x_init_b_x_2048, block_size, h_final_out, sel_proj_out,
                                run_selector, stats);
}
inline void df2_rollback(DFlash2Bridge* b, uint32_t new_ctx_len) { b->Rollback(new_ctx_len); }
inline void df2_destroy(DFlash2Bridge* b) { b->Destroy(); }

} // namespace emoe::v64
