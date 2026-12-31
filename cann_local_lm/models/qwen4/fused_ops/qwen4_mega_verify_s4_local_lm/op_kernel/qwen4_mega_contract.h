// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <stdint.h>

namespace qwen4_mega {

// ============================================================================
// Qwen4-35B-A3B 256K Megakernel Shared Contract (AscendC + OHOS C++ + Exporter)
// ============================================================================
// Port Contract for Qwen4MegaVerifyS4LocalLM (54 inputs, 1 output, ZERO-COPY 256K):
//   In  0..9  : w0..w9                (uint8, ND/NCHW, <=1920 MiB segments of weight_0.weight + w9 delta)
//   In 10..19 : k_0..k_9              (int8, ND, [2, 262144, 256], 10x independent QSA K caches)
//   In 20..29 : v_0..v_9              (int8, ND, [1, 2, 262144, 256], 10x independent QSA V8 caches)
//   In 30..39 : qsa_scale_0..9        (float32, ND, [4, 262144], 10x independent QSA K8/V8 scales)
//   In 40..49 : qsa_index_0..9        (float16, ND, [65536, 128], 10x independent QSA sparse index caches)
//   In 50     : rope_table            (uint8/float16, ND, external 256K RoPE cos/sin table)
//   In 51     : state                 (uint8, ND/NCHW, 160 MiB in-place state + scratch, ZERO state_out!)
//   In 52     : cmd                   (int32, ND, [4096] = 16 KiB command & per-layer offset table)
//   In 53     : x_in                  (float16, ND, [4, 8192] = 64 KiB wide mHC hidden input)
//   Out 0     : y_out                 (uint8, ND, 80 KiB compact output: header + argmax/logits + optional hidden +
//   PMU)

constexpr uint32_t kMegaMagic = 0x51344D47U; // "Q4MG"
constexpr uint32_t kMegaVersion = 1U;
constexpr uint32_t kMaxWeightSegs = 10U;
constexpr uint32_t kNumLayers = 40U;
constexpr uint32_t kNumGdnLayers = 30U;
constexpr uint32_t kNumQsaLayers = 10U;
constexpr uint32_t kMaxLiveTokens = 4U;
constexpr uint32_t kHiddenSize = 2048U;
constexpr uint32_t kWideHiddenSize = 8192U;
constexpr uint32_t kGdnHeads = 32U;
constexpr uint32_t kGdnCompactHeads = 16U;
constexpr uint32_t kGdnHeadDim = 128U;
constexpr uint32_t kGdnChannels = 4096U;
constexpr uint32_t kGdnPackedQkvWidth = 8192U;
constexpr uint32_t kGdnGateCols = 64U;
constexpr uint32_t kCmdInt32Count = 4096U;

// MegaCmdHeader::flags bitmask
constexpr uint32_t kFlagRunLmHead = 1U << 0;
constexpr uint32_t kFlagDeferGdnWrite = 1U << 1;
constexpr uint32_t kFlagRunGdnRollback = 1U << 2;
constexpr uint32_t kFlagDumpHiddenYout = 1U << 3;
constexpr uint32_t kFlagEnablePmu = 1U << 4;
constexpr uint32_t kFlagSingleLayerMode = 1U << 5;
constexpr uint32_t kFlagRunPle = 1U << 6;

// Format enums
constexpr uint32_t kLayerTypeGdn = 0U;
constexpr uint32_t kLayerTypeQsa = 1U;

constexpr uint32_t kMhcFmtFp16 = 0U;
constexpr uint32_t kMhcFmtW8a8Pc = 1U;

constexpr uint32_t kAttnFmtW4a8Tk1 = 0U;
constexpr uint32_t kAttnFmtW8a8 = 1U;
constexpr uint32_t kAttnFmtW4a8Tk0 = 2U;

constexpr uint32_t kMoeFmtW3w3G64 = 0U;
constexpr uint32_t kMoeFmtW3w4G64 = 1U;
constexpr uint32_t kMoeFmtW4w4G64 = 2U;
constexpr uint32_t kMoeFmtW3V2 = 3U;

constexpr uint32_t kKvFmtK8v8G64 = 0U;
constexpr uint32_t kKvFmtFp16 = 1U;

// ============================================================================
// Command Buffer Layout (cmd[0 .. 4095] int32 = 16 KiB)
// ============================================================================
constexpr uint32_t kCmdHdrWords = 64U;
constexpr uint32_t kLayerDescWords = 64U;
constexpr uint32_t kCmdLayersBaseWord = 64U;                                               // cmd[64 .. 2623] (40 x 64)
constexpr uint32_t kCmdLmHeadBaseWord = kCmdLayersBaseWord + kNumLayers * kLayerDescWords; // cmd[2624 .. 2687]
constexpr uint32_t kCmdPleBaseWord = kCmdLmHeadBaseWord + 64U;                             // cmd[2688 .. 2751]

struct MegaCmdHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t flags;
    uint32_t liveTokens;           // 1..4
    uint32_t startLayer;           // 0..39 (inclusive)
    uint32_t endLayer;             // 1..40 (exclusive)
    uint32_t pos;                  // 0..262143 current KV position
    uint32_t kvCap;                // 16384..262144 KV35 allocated capacity
    uint32_t kvFmt;                // kKvFmtK8v8G64 / kKvFmtFp16
    uint32_t gdnBank;              // 0 or 1 (ping-pong active GDN state bank)
    uint32_t committedSlot;        // 0..3 (accepted draft count for rollback)
    uint32_t qsaTopK;              // sparse indexer top-k (e.g. 2048)
    uint32_t kvLayerStrideLo;      // bytes per QSA layer in kv_arena (lo32)
    uint32_t kvLayerStrideHi;      // bytes per QSA layer in kv_arena (hi32)
    uint32_t kvScaleLayerStrideLo; // bytes per QSA layer in kv_scale_arena (lo32)
    uint32_t kvScaleLayerStrideHi; // bytes per QSA layer in kv_scale_arena (hi32)
    uint32_t idxLayerStrideLo;     // bytes per QSA layer in idx_arena (lo32)
    uint32_t idxLayerStrideHi;     // bytes per QSA layer in idx_arena (hi32)
    uint32_t ropeDim;              // 64 or 128
    uint32_t vocabSize;            // 248320
    uint32_t lmSeg;                // weight segment index for output head + lm_head
    uint32_t lmMhcFmt;             // kMhcFmtFp16 / kMhcFmtW8a8Pc
    uint32_t lmWeightFmt;          // 0 = W4A8_TK1_INTERLEAVED
    uint32_t pleSeg;               // weight segment index for PLE
    uint32_t reserved[40];
};
static_assert(sizeof(MegaCmdHeader) == kCmdHdrWords * sizeof(uint32_t), "MegaCmdHeader must be 256 B");

struct LayerOffsetDesc {
    // Control & segment routing (8 words)
    uint32_t layerType;       // kLayerTypeGdn (0) or kLayerTypeQsa (1)
    uint32_t subLayerIdx;     // 0..29 (GDN) or 0..9 (QSA)
    uint32_t weightSeg;       // non-MoE weight segment index (0..9)
    uint32_t moeSeg;          // MoE weight segment index (0..9)
    uint32_t mhcFmt;          // kMhcFmtFp16 / kMhcFmtW8a8Pc
    uint32_t attnFmt;         // kAttnFmtW4a8Tk1 / kAttnFmtW8a8
    uint32_t moeFmt;          // kMoeFmtW3w3G64 / W3w4G64 / W4w4G64 / W3V2
    uint32_t residentExperts; // 256 (or 224)

    // Pre-Attention mHC offsets relative to w[weightSeg] (6 words)
    uint32_t mhc1NormOff;
    uint32_t mhc1DownOff;
    uint32_t mhc1DownScaleOff;
    uint32_t mhc1UpOff;
    uint32_t mhc1UpScaleOff;
    uint32_t mhc1InjectOff;

    // Attention offsets relative to w[weightSeg] (14 words)
    //   GDN: a0=qkvPacked, a1=convW, a2=abW, a3=dtBias, a4=negA, a5=zPacked, a6=outGain, a7=oPacked
    //   QSA: a0=qGateW, a1=qGateScale, a2=kvW, a3=kvScale, a4=qNorm, a5=kNorm, a6=idxW, a7=idxScale,
    //        a8=oW, a9=oScale, a10=idxQNorm, a11=idxKNorm, a12=idxProjW, a13=idxProjScale
    uint32_t attnOff[14];

    // Post-Attention / Pre-MoE mHC offsets relative to w[weightSeg] (6 words)
    uint32_t mhc2NormOff;
    uint32_t mhc2DownOff;
    uint32_t mhc2DownScaleOff;
    uint32_t mhc2UpOff;
    uint32_t mhc2UpScaleOff;
    uint32_t mhc2InjectOff;

    // MoE Router + Shared Expert offsets relative to w[weightSeg] (6 words)
    uint32_t routerWOff;
    uint32_t sharedGateUpOff;
    uint32_t sharedGateUpScaleOff;
    uint32_t sharedDownOff;
    uint32_t sharedDownScaleOff;
    uint32_t sharedGateWOff;

    // Routed MoE Expert offsets relative to w[moeSeg] (6 words)
    uint32_t moeGateWLoOff;
    uint32_t moeGateWHiOff;
    uint32_t moeGateScaleOff;
    uint32_t moeDownWLoOff;
    uint32_t moeDownWHiOff;
    uint32_t moeDownScaleOff;

    // Layer scalar params (FP32 bit patterns) + padding (18 words)
    uint32_t queryScaleBits; // GDN: 0.0883883476f; QSA: attn scale
    uint32_t epsBits;        // 1e-6f
    uint32_t ropeScaleBits;  // 1.0f
    uint32_t convRingOff;    // byte offset inside state_gm CONV_RING (or subLayerIdx * stride)
    // reserved[0] (word 50): bit 0 = QSA idx_proj ZN128
    // reserved[1] (word 51): QSA W8A8 weight segs (q=[7:0], k=[15:8], v=[23:16], o=[31:24];
    // 0=default, 1..10=wSegs[enc-1]) reserved[2] (word 52): QSA W8A8 scale segs  (qSc=[7:0], kSc=[15:8], vSc=[23:16],
    // oSc=[31:24]) reserved[3] (word 53): Tier-A zero-copy Router+Shared segs (router=[7:0], shGateW=[15:8],
    // shGateNz=[23:16], shUpNz=[31:24]) reserved[4] (word 54): Tier-A zero-copy segs (shDownNz=[7:0], mhc1Norm=[15:8],
    // mhc2Norm=[23:16], gdnConv/qsaQGain=[31:24]) reserved[5] (word 55): Tier-A zero-copy norm/misc segs
    // (dtBias/kGain=[7:0], negA/iqGain=[15:8], outGain/ikGain=[23:16], abW/idxProj=[31:24]) reserved[6] (word 56):
    // Tier-B1 GDN W4A8 TK=0 segs (qkvW=[7:0], qkvSc=[15:8], zW=[23:16], zSc=[31:24]) reserved[7] (word 57): Tier-B1 GDN
    // W4A8 TK=0 segs (oW=[7:0], oSc=[15:8])
    uint32_t reserved[14];
};
static_assert(sizeof(LayerOffsetDesc) == kLayerDescWords * sizeof(uint32_t), "LayerOffsetDesc must be 256 B");

struct LmHeadDesc {
    uint32_t mhcNormOff;
    uint32_t mhcDownOff;
    uint32_t mhcDownScaleOff;
    uint32_t mhcUpOff;
    uint32_t mhcUpScaleOff;
    uint32_t mhcInjectOff;
    uint32_t finalNormOff;
    uint32_t lmWeightOff; // TK=1 interleaved W4A8 [248320, 2048]
    uint32_t epsBits;
    // reserved[0]: Tier-B2 LM-Head TK=0 u64 scale offset (when hdr.lmWeightFmt == 1)
    // reserved[1]: Tier-B2 cross-seg (lmWeight=[7:0], lmScale=[15:8], mhcNorm=[23:16]; 0=default
    // hdr.lmSeg, 1..10=wSegs[enc-1])
    uint32_t reserved[55];
};
static_assert(sizeof(LmHeadDesc) == 64U * sizeof(uint32_t), "LmHeadDesc must be 256 B");

struct PleDesc {
    uint32_t pleGateOff;
    uint32_t pleProjOff;
    uint32_t pleNormOff;
    uint32_t pleScaleBits;
    uint32_t reserved[60];
};
static_assert(sizeof(PleDesc) == 64U * sizeof(uint32_t), "PleDesc must be 256 B");

// ============================================================================
// In-Place state_gm Byte Map (160 MiB = 167,772,160 B, ZERO state_out!)
// ============================================================================
constexpr uint64_t kMiB = 1048576ULL;
constexpr uint64_t kStateTotalBytes = 160ULL * kMiB;

// [0 .. 30 MiB): 30L FP16 FRACTAL_ZN GDN State Slot 0 (1.0 MiB / layer, seeded by prefill)
constexpr uint64_t kStGdnBank0Off = 0ULL * kMiB;
constexpr uint64_t kStGdnLayerBytes = 1ULL * kMiB; // 32 x 128 x 128 x 2 B

// [30 .. 60 MiB): 30L FP16 FRACTAL_ZN GDN State Slot 1
constexpr uint64_t kStGdnBank1Off = 30ULL * kMiB;

// [60 .. 68 MiB): 30L Conv1d Ring Bank 0 (4 slots x 4 taps x 8192 x 2B = 256 KiB/layer = 7.5 MiB)
constexpr uint64_t kStConvRingOff = 60ULL * kMiB;
constexpr uint64_t kStConvLayerBytes = 262144ULL; // 4 x 4 x 8192 x 2 B (256 KiB)
constexpr uint64_t kStConvSnapOff = 68ULL * kMiB; // [68 .. 76 MiB): Conv1d Ring Bank 1 (7.5 MiB)

// [76 .. 82 MiB): 2-slot zero-copy ping-pong GDN defer buffer (30L x 2 x 72 KiB = 4.32 MiB < 6 MiB) + Defer Meta at 82
// MiB [83 .. 84 MiB): PLE History (144 KiB) + PLE Embed (+256 KiB) + 4-slot PLE Checkpoints (+288 KiB, 576 KiB)
constexpr uint64_t kStGdnDeferRplOff = 76ULL * kMiB;
constexpr uint64_t kStGdnDeferSlotBytes = 73728ULL; // 64 KiB qkv + 4 KiB a + 4 KiB b = 72 KiB (4 KiB-aligned)
constexpr uint64_t kStGdnDeferStride = 2ULL * kStGdnDeferSlotBytes; // 144 KiB/layer (2 ping-pong slots -> ZERO copy!)
constexpr uint64_t kStDeferMetaOff = 82ULL * kMiB;                  // 32 B MegaDeferMeta
constexpr uint64_t kStPleHistOff = 83ULL * kMiB;
constexpr uint64_t kStPleCkptBaseOff = kStPleHistOff + 294912ULL; // +288 KiB: 4 x 144 KiB = 576 KiB
constexpr uint64_t kStPleCkptSlotBytes = 147456ULL;               // 9 x 8192 x 2 B = 144 KiB
constexpr uint32_t kDeferMetaMagic = 0xDEFEC0DEU;

struct alignas(32) MegaDeferMeta {
    uint32_t magic;
    uint32_t lastPos;
    uint32_t lastCmdBank;
    uint32_t gdnActiveBank;
    uint32_t pad[4];
};

// [100 .. 130 MiB): 30L FP16 FRACTAL_ZN GDN State Slot 2 (1.0 MiB / layer)
constexpr uint64_t kStGdnSlot2Off = 100ULL * kMiB;
// [130 .. 160 MiB): 30L FP16 FRACTAL_ZN GDN State Slot 3 (1.0 MiB / layer)
constexpr uint64_t kStGdnSlot3Off = 130ULL * kMiB;

// [84 .. 100 MiB): Inter-Substage Activation Scratch (all 4 KiB-aligned)
constexpr uint64_t kStActBase = 84ULL * kMiB;
constexpr uint64_t kStActHWideOff = kStActBase + 0ULL;           // 4 x 8192 x 2B = 64 KiB
constexpr uint64_t kStActXNormOff = kStActBase + 65536ULL;       // 4 x 2048 x 2B = 16 KiB
constexpr uint64_t kStActXA8Off = kStActBase + 81920ULL;         // 4 x 2048 x 1B = 8 KiB
constexpr uint64_t kStActXScaleOff = kStActBase + 90112ULL;      // 4 x 4B -> 4 KiB aligned
constexpr uint64_t kStActQkvOff = kStActBase + 94208ULL;         // 4 x 8192 x 2B = 64 KiB
constexpr uint64_t kStActZOff = kStActBase + 159744ULL;          // 4 x 4096 x 2B = 32 KiB
constexpr uint64_t kStActAOff = kStActBase + 192512ULL;          // 4 x 64 x 2B -> 4 KiB
constexpr uint64_t kStActBOff = kStActBase + 196608ULL;          // 4 x 64 x 2B -> 4 KiB
constexpr uint64_t kStActGdnYA8Off = kStActBase + 200704ULL;     // 4 x 4096 x 1B = 16 KiB
constexpr uint64_t kStActGdnYScaleOff = kStActBase + 217088ULL;  // 4 x 4B -> 4 KiB
constexpr uint64_t kStActBlkOutOff = kStActBase + 221184ULL;     // 4 x 2048 x 2B = 16 KiB
constexpr uint64_t kStActRouterIdxOff = kStActBase + 237568ULL;  // 4 x 8 x 4B -> 4 KiB
constexpr uint64_t kStActRouterWtOff = kStActBase + 241664ULL;   // 4 x 8 x 4B -> 4 KiB
constexpr uint64_t kStActGroupCntOff = kStActBase + 245760ULL;   // 256 x 4B -> 4 KiB
constexpr uint64_t kStActSharedOutOff = kStActBase + 249856ULL;  // 4 x 2048 x 2B = 16 KiB
constexpr uint64_t kStActSharedGateOff = kStActBase + 266240ULL; // 4 x 2B -> 4 KiB
constexpr uint64_t kStActMoeOutOff = kStActBase + 270336ULL;     // 4 x 2048 x 2B = 16 KiB
constexpr uint64_t kStActSeqLenOff = kStActBase + 286720ULL;     // 1 x 4B -> 4 KiB
constexpr uint64_t kStActPrevAccOff = kStActBase + 286784ULL;    // 1 x 4B (prevAccepted for GDN defer commit)
constexpr uint64_t kStActCommitSlotOff = kStActBase + 290816ULL; // 1 x 4B -> 4 KiB
constexpr uint64_t kStActGates1Off = kStActBase + 294912ULL;     // 4 x 16 x 2B -> 4 KiB
constexpr uint64_t kStActGates2Off = kStActBase + 299008ULL;     // 4 x 16 x 2B -> 4 KiB
constexpr uint64_t kStActHWideAltOff = kStActBase + 303104ULL;   // 4 x 8192 x 2B = 64 KiB (mHC ping-pong)
constexpr uint64_t kStActConvNextOff = kStActBase + 368640ULL;   // 256 KiB conv next_state scratch
constexpr uint64_t kStActQsaTmpOff = kStActBase + 655360ULL;     // 1 MiB scratch for QSA
constexpr uint64_t kStQsaIdxTailBase = kStActBase +
                                       1802240ULL; // 10 x 4 KiB QSA initial idxTail (Runtime SeedFromPrefill)
constexpr uint64_t kStQsaIdxTailStride = 4096ULL;
constexpr uint64_t kStQsaIdxTailCkptBase = kStQsaIdxTailBase +
                                           40960ULL; // 10 x 8 KiB QSA 5-slot tailCkpts (MTP3 rollback)
constexpr uint64_t kStQsaIdxTailCkptStride = 8192ULL;

// ============================================================================
// Compact y_out Byte Map (80 KiB = 81,920 B)
// ============================================================================
constexpr uint64_t kYOutTotalBytes = 81920ULL;
constexpr uint64_t kYOutArgmaxTokOff = 0ULL;     // int32[4]   = 16 B
constexpr uint64_t kYOutArgmaxLogitOff = 16ULL;  // float32[4] = 16 B
constexpr uint64_t kYOutPmuOff = 64ULL;          // int64[16]  = 128 B (stage cycle counters)
constexpr uint64_t kYOutHiddenDumpOff = 4096ULL; // float16[4, 8192] = 65,536 B (Wave 1 single-layer check)

} // namespace qwen4_mega
