// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software; you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef QWEN4_QSA_LONG_STREAM_H_
#define QWEN4_QSA_LONG_STREAM_H_

#include "kernel_operator.h"
#include "qsa_index_top_k_prefill_tiling.h"

namespace qwen4_qsa_stream {
using namespace AscendC;
namespace Reg = MicroAPI;

// Wave-5 V15 Hybrid Q64-Permanent-L0A, Direct-Fixpipe-ReLU, 1024-Group 3-Way-Overlapped FilterPanel,
// Recency+Sink-First Panel-0, Pure-Vector chistv2+FindBin Exact Top-512 Engine for Kirin X90 (dav-l300).
// 100% lossless FP32 score order + ascending group-ID tie-breaking, 0 ABI / graph / weight changes:
//   1. Q_BLOCK = 64 rows (2 x 32-row Cube tiles = 64 KiB) loaded ONCE into L0A per block -> ZERO Q DDR reloads
//      and ZERO LoadA across Panel 0 and ALL streaming panels p = 1..30 (960 KiB <= 1024 KiB L1!).
//   2. Full K=128 single-MMAD + double-buffered 64 KiB L0B + direct copy_matrix_cc_to_ub L0C->UB with hardware
//      ReLU (0x880 -> 0 sC1, 0 CopyL1ToUb, 0 BAR.F) -> ~520 cyc/tile ComputePanel (2x faster than baseline!).
//   3. Recency+Sink-First Panel 0 ([0..512) U [tailStart..maxCompBlock)) + 3-slice ascending ID compaction
//      immediately raises tau on recent + sink tokens -> crushes streaming survivors & merges on real LLMs!
//   4. kPanel = 1024 + kSurvCap = 1024 (kProactive = 800 / 896 penultimate) + Count64PanelMasksAndIotaVF +
//      0-hit panel & row skip + 3-way overlapped MTE1||MTE3||VEC FilterPanel (0 regression even on dense IID!).
//   5. 4-byte hardware chistv2 + In-Vector FindBin128/256 SelectBatch (2.5x faster than 7-pivot binary search,
//      ignores scattered -1.0f alignment sentinel pads natively!).
//   6. Compile-time literal EVENT_IDs everywhere -> 0 register-form WAIT_FLAG / WAIT_FLAG.*.S.

constexpr uint32_t kHeads = 4U;
constexpr uint32_t kK = 128U;
constexpr uint32_t kKFrac = kK / 16U; // 8
constexpr uint32_t kSuperRows = 32U;
constexpr uint32_t kQBlock = 64U;
constexpr uint32_t kMT = kSuperRows * kHeads; // 128
constexpr uint32_t kMTFrac = kMT / 16U;       // 8
constexpr uint32_t kNT = 128U;
constexpr uint32_t kNTFrac = kNT / 16U; // 8
constexpr uint32_t kTopK = 512U;
constexpr uint32_t kGroupTokens = 4U;
constexpr uint32_t kBatch = 8U;

constexpr uint32_t kPanel0 = 2048U;
constexpr uint32_t kPanel = 1024U;
constexpr uint32_t kSurvCap = 1024U;             // 64 * 16 survivors/row -> minimal proactive merges!
constexpr uint32_t kProactiveMergeThresh = 800U; // 896 on penultimate panel
constexpr uint32_t kMergeMax = kTopK + kSurvCap; // 1536 (exact multiple of 256!)
constexpr uint32_t kFiltScoreStride = 1152U;     // 1024 + 128 f32 guard (16 pad + 64 StoreUnAlignPost <= 128)
constexpr uint32_t kFiltIdStride = 1152U;        // 1024 + 128 u16 guard
constexpr uint32_t kMaskRowU32 = 32U;            // 128 B = 1024 mask bits/row

constexpr uint32_t kATileElems = kMT * kK;       // 16384 half = 32 KiB
constexpr uint32_t kBTileElems = kNT * kK;       // 16384 half = 32 KiB
constexpr uint32_t kCTileElems = kMT * kNT;      // 16384 half = 32 KiB
constexpr uint32_t kRedElems = kSuperRows * kNT; // 4096 float = 16 KiB

// Direct L0C->UB Fixpipe ROW_MAJOR + ReLU mode (bit 11 = NZ2ND, bit 7 = ReLU -> 0x880).
constexpr uint64_t kFixNdReluMode = 0x880ULL;
constexpr uint64_t kFixGeom128x128 = (static_cast<uint64_t>(kNT) << 32U) | (static_cast<uint64_t>(kMT) << 16U) |
                                     (static_cast<uint64_t>(kNT) << 4U);
constexpr uint64_t kFixConv128x128 = (kFixNdReluMode << 32U) | static_cast<uint64_t>(kMT);

// L1 layout (960 KiB <= 1024 KiB):
//   aL1 (64K) + bL1 (64K) + topIdL1 (64K) + topScoreL1 (128K) + unionL1 (512K) + survIdL1 (128K) = 960 KiB.
//   unionL1 aliases sP0L1 [0..512K) during Panel 0, and sPanelL1 [0..256K) | survScoreL1 [256..512K) during streaming!
constexpr uint32_t kUnionL1ElemsF32 = kQBlock * kPanel0;     // 131072 f32 = 512 KiB
constexpr uint32_t kSurvScoreUnionOffF32 = kQBlock * kPanel; //  65536 f32 = 256 KiB

// UB layout (123.5 KiB <= 127.75 KiB, all regions 256B-aligned):
//   bigBuf  [  0 ..  96.0 KiB] = 24576 f32:
//     Compute: tileUb0[0..32] | tileUb1[32..64] | redUb0[64..80] | redUb1[80..96]
//     Panel0 : sBase[0..64] | shBase[64..96] (alias outS[64..80], outI[80..88])
//     Merge  : sBase[0..48] | idBase[48..72] | shBase[72..96] (alias outS[72..88], outI[88..96])
//     Filter : sPanelUb[0..32] | filtScore[32..68] | filtId[68..86]
//   auxBuf  [ 96 .. 118.0 KiB] = 5632 u32 (22 KiB):
//     [   0 .. 1535] u32 ( 6.0 KiB): candBase[8 * 192 i32] (SelectBatch) / outIdPtr (WriteBitmaskBlock)
//     [1536 .. 2687] u32 ( 4.5 KiB): eqIdsTmp[2304 u16] (SelectBatch tie resolution)
//     [2688 .. 2815] u32 ( 0.5 KiB): hitCnt[8 * 16 i16] (FilterPanel)
//     [2816 .. 4863] u32 ( 8.0 KiB): panelMaskU32[64 * 32 u32] (untouched by Merge!) / p0Id[2048 u16] (P0)
//     [4864 .. 5375] u32 ( 2.0 KiB): iotaPanelU16[1024 u16] (FilterPanel, untouched by Merge!)
//   workBuf [118 .. 123.5 KiB] = 1408 u32 (5.5 KiB):
//     [   0 ..  511] u32 ( 2.0 KiB): compUb[64 * 8 i32]
//     [ 512 .. 1023] u32 ( 2.0 KiB): tauUb[64 * 8 i32]
//     [1024 .. 1151] u32 ( 0.5 KiB): maskTmp[64 u32 + guard]
//     [1152 .. 1279] u32 ( 0.5 KiB): vfParam[8 * 8 i32] | validTokUb[64 i32]
//     [1280 .. 1407] u32 ( 0.5 KiB): histRes[8 * 16 u32]
constexpr uint32_t kBigBufF32 = 24576U; // 96.0 KiB
constexpr uint32_t kAuxBufU32 = 5632U;  // 22.0 KiB
constexpr uint32_t kWorkBufU32 = 1408U; //  5.5 KiB

constexpr uint32_t kRedUbOffF32 = 16384U; // 64 KiB (redUb0: 64..80K, redUb1: 80..96K)

constexpr uint32_t kP0OutScoreOffF32 = 16384U; // 64 KiB
constexpr uint32_t kP0OutIdOffU16 = 40960U;    // 80 KiB (8 KiB -> 88 KiB)

constexpr uint32_t kMergeIdOffU16 = 24576U;       // 48 KiB (8 * 1536 u16 = 24 KiB -> 72 KiB)
constexpr uint32_t kMergeOutScoreOffF32 = 18432U; // 72 KiB (8 * 512 f32 = 16 KiB -> 88 KiB)
constexpr uint32_t kMergeOutIdOffU16 = 45056U;    // 88 KiB (8 * 512 u16 = 8 KiB -> 96 KiB)

constexpr uint32_t kFiltScoreOffF32 = 8192U; // 32 KiB (8 * 1152 f32 = 36 KiB -> 68 KiB)
constexpr uint32_t kFiltIdOffU16 = 34816U;   // 68 KiB (8 * 1152 u16 = 18 KiB -> 86 KiB)

constexpr uint32_t kAuxCandOffI32 = 0U;         //  0.0 ..  6.0 KiB (8 * 192 i32)
constexpr uint32_t kAuxEqIdsOffU16 = 3072U;     //  6.0 .. 10.5 KiB (2304 u16)
constexpr uint32_t kAuxHitOffU32 = 2688U;       // 10.5 .. 11.0 KiB (8 * 16 i16 = 256B + guard)
constexpr uint32_t kAuxPanelMaskOffU32 = 2816U; // 11.0 .. 19.0 KiB (64 * 32 u32 = 8 KiB)
constexpr uint32_t kAuxP0IdOffU16 = 5632U;      // 11.0 .. 15.0 KiB (2048 u16 = 4 KiB, aliases panelMask in P0!)
constexpr uint32_t kAuxIotaPanelOffU16 = 9728U; // 19.0 .. 21.0 KiB (1024 u16 = 2 KiB)

constexpr uint32_t kCompUbOffI32 = 0U;         // 0.0 .. 2.0 KiB
constexpr uint32_t kTauUbOffI32 = 512U;        // 2.0 .. 4.0 KiB
constexpr uint32_t kCompactMaskOffU32 = 1024U; // 4.0 .. 4.5 KiB (256B + 256B guard)
constexpr uint32_t kVfParamOffI32 = 1152U;     // 4.50 .. 4.75 KiB
constexpr uint32_t kValidTokOffI32 = 1216U;    // 4.75 .. 5.00 KiB
constexpr uint32_t kHistResOffU32 = 1280U;     // 5.0 .. 5.5 KiB (512B)
static_assert(kVfParamOffI32 + 64U <= kValidTokOffI32 && kValidTokOffI32 + kQBlock <= kHistResOffU32);
constexpr uint32_t kCandStride = 192U;        // 128 + 64 guard
constexpr uint32_t kCandU16Stride = 256U;     // 128 + 128 u16 guard (512B/row, 4 KiB <= 6 KiB)
constexpr uint32_t kBatchMaskRowBytes = 256U; // 2048 mask bits/row (2 KiB <= 6 KiB)

constexpr uint32_t kL1TotalBytes = 2U * kATileElems * sizeof(half) + 2U * kBTileElems * sizeof(half) +
                                   kQBlock * kTopK * sizeof(uint16_t) + kQBlock * kTopK * sizeof(float) +
                                   kUnionL1ElemsF32 * sizeof(float) + kQBlock * kSurvCap * sizeof(uint16_t);
constexpr uint32_t kUbTotalBytes = kBigBufF32 * sizeof(float) + kAuxBufU32 * sizeof(uint32_t) +
                                   kWorkBufU32 * sizeof(uint32_t);

static_assert(kL1TotalBytes <= 1024U * 1024U, "L1 budget exceeds Kirin X90 1 MiB");
static_assert((kSurvScoreUnionOffF32 + kQBlock * kSurvCap) <= kUnionL1ElemsF32, "survScoreL1 exceeds 512 KiB unionL1");
static_assert(2U * kATileElems * sizeof(half) <= 64U * 1024U, "L0A exceeds 64 KiB");
static_assert(2U * kBTileElems * sizeof(half) <= 64U * 1024U, "L0B exceeds 64 KiB");
static_assert(2U * kCTileElems * sizeof(half) <= 128U * 1024U, "L0C exceeds 128 KiB");
static_assert(kUbTotalBytes <= 128U * 1024U - 256U, "UB budget exceeds Kirin X90 128 KiB");
static_assert(kMergeMax >= ((kTopK + kSurvCap + 255U) & ~255U), "kMergeMax must hold ceil256(512+kSurvCap)");
static_assert((kMergeOutIdOffU16 + kBatch * kTopK) * sizeof(uint16_t) <= kBigBufF32 * sizeof(float),
              "Merge outId exceeds bigBuf");
static_assert((kFiltScoreOffF32 + kBatch * kFiltScoreStride) * sizeof(float) <= kFiltIdOffU16 * sizeof(uint16_t),
              "filtScore overlaps filtId");
static_assert((kFiltIdOffU16 + kBatch * kFiltIdStride) * sizeof(uint16_t) <= kBigBufF32 * sizeof(float),
              "filtId exceeds bigBuf");
static_assert((kAuxCandOffI32 + kBatch * kCandStride) * sizeof(int32_t) <= kAuxEqIdsOffU16 * sizeof(uint16_t),
              "candBase overlaps eqIds");
static_assert((kBatch * kCandU16Stride) * sizeof(uint16_t) <= kAuxEqIdsOffU16 * sizeof(uint16_t),
              "candU16 overlaps eqIds");
static_assert((kBatch * kBatchMaskRowBytes) <= kAuxEqIdsOffU16 * sizeof(uint16_t), "batchMaskBuf overlaps eqIds");
static_assert((kAuxEqIdsOffU16 + kPanel0 + 256U) * sizeof(uint16_t) <= kAuxHitOffU32 * sizeof(uint32_t),
              "eqIds overlaps hitCnt");
static_assert((kAuxPanelMaskOffU32 + kQBlock * kMaskRowU32) * sizeof(uint32_t) <=
                  kAuxIotaPanelOffU16 * sizeof(uint16_t),
              "panelMask overlaps iotaPanel");
static_assert((kAuxIotaPanelOffU16 + kPanel) * sizeof(uint16_t) <= kAuxBufU32 * sizeof(uint32_t),
              "iotaPanel exceeds auxBuf");
static_assert((kHistResOffU32 + kBatch * 16U) <= kWorkBufU32, "histRes exceeds workBuf");
static_assert((kBatch * kPanel0 * sizeof(float) / 32U) < 4096U, "P0 CopyL1ToUb blockLen >= 4096");
static_assert((kQBlock * kTopK * sizeof(uint16_t) / 32U) < 4096U, "Compact GM blockLen >= 4096");

constexpr Reg::CastTrait kH2F = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                 RoundMode::UNKNOWN};
constexpr Reg::CastTrait kH2FOdd = {Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                    RoundMode::UNKNOWN};

// 1-instruction raw CCE data-movement helpers.
__aicore__ inline void CopyL1ToUb(__ubuf__ void* dst, __cbuf__ void* src, uint16_t nBurst, uint16_t len32B,
                                  uint16_t srcGap = 0U, uint16_t dstGap = 0U)
{
    copy_cbuf_to_ubuf(dst, src, 0, nBurst, len32B, srcGap, dstGap);
}

__aicore__ inline void CopyUbToL1(__cbuf__ void* dst, __ubuf__ void* src, uint16_t nBurst, uint16_t len32B,
                                  uint16_t srcGap = 0U, uint16_t dstGap = 0U)
{
    copy_ubuf_to_cbuf(dst, src, 0, nBurst, len32B, srcGap, dstGap);
}

__aicore__ inline void CopyUbToGm(__gm__ void* dst, __ubuf__ void* src, uint16_t nBurst, uint16_t len32B,
                                  uint16_t srcGap = 0U, uint16_t dstGap = 0U)
{
    copy_ubuf_to_gm(dst, src, 0, nBurst, len32B, srcGap, dstGap);
}

// Compile-time immediate flag helpers (0 register-form WAIT_FLAG / WAIT_FLAG.*.S!).
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set01(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else {
        set_flag(Src, Dst, EVENT_ID1);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Wait01(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else {
        wait_flag(Src, Dst, EVENT_ID1);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set23(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID2);
    } else {
        set_flag(Src, Dst, EVENT_ID3);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Wait23(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID2);
    } else {
        wait_flag(Src, Dst, EVENT_ID3);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set45(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID4);
    } else {
        set_flag(Src, Dst, EVENT_ID5);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Wait45(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID4);
    } else {
        wait_flag(Src, Dst, EVENT_ID5);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Fence6()
{
    set_flag(Src, Dst, EVENT_ID6);
    wait_flag(Src, Dst, EVENT_ID6);
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Fence7()
{
    set_flag(Src, Dst, EVENT_ID7);
    wait_flag(Src, Dst, EVENT_ID7);
}

__aicore__ inline void PrefetchANz(LocalTensor<half> dstL1, GlobalTensor<half>& srcGm, uint32_t m0, uint32_t validRowsM)
{
    Nd2NzParams nd{};
    nd.ndNum = 1U;
    nd.nValue = static_cast<uint16_t>(validRowsM);
    nd.dValue = static_cast<uint16_t>(kK);
    nd.srcNdMatrixStride = 0U;
    nd.srcDValue = static_cast<uint16_t>(kK);
    nd.dstNzC0Stride = static_cast<uint16_t>(kMT);
    nd.dstNzNStride = 1U;
    nd.dstNzMatrixStride = 0U;
    DataCopy(dstL1, srcGm[static_cast<uint64_t>(m0) * kK], nd);
}

__aicore__ inline void PrefetchBNz(LocalTensor<half> dstL1, GlobalTensor<half>& srcGm, uint32_t n0, uint32_t validN)
{
    Nd2NzParams nd{};
    nd.ndNum = 1U;
    nd.nValue = static_cast<uint16_t>(validN);
    nd.dValue = static_cast<uint16_t>(kK);
    nd.srcNdMatrixStride = 0U;
    nd.srcDValue = static_cast<uint16_t>(kK);
    nd.dstNzC0Stride = static_cast<uint16_t>(kNT);
    nd.dstNzNStride = 1U;
    nd.dstNzMatrixStride = 0U;
    DataCopy(dstL1, srcGm[static_cast<uint64_t>(n0) * kK], nd);
}

__aicore__ inline void LoadAFull(LocalTensor<half> aL0, LocalTensor<half> aL1Slot)
{
#pragma clang loop unroll(disable)
    for (uint32_t m = 0U; m < kMTFrac; ++m) {
        LoadData2DParams p{};
        p.startIndex = 0;
        p.repeatTimes = static_cast<uint8_t>(kKFrac);
        p.srcStride = static_cast<uint16_t>(kMTFrac);
        p.dstGap = 0;
        p.ifTranspose = false;
        LoadData(aL0[m * kKFrac * 256U], aL1Slot[m * 256U], p);
    }
}

__aicore__ inline void LoadBFull(LocalTensor<half> bL0, LocalTensor<half> bL1Tile)
{
    LoadData2DParams pb{};
    pb.startIndex = 0;
    pb.repeatTimes = static_cast<uint8_t>(kKFrac * kNTFrac);
    pb.srcStride = 1;
    pb.dstGap = 0;
    pb.ifTranspose = false;
    LoadData(bL0, bL1Tile, pb);
}

// ======================= Vector Callees & Functions =======================

__simd_callee__ inline void Reduce8I16ToUb(Reg::RegTensor<int16_t>& a0, Reg::RegTensor<int16_t>& a1,
                                           Reg::RegTensor<int16_t>& a2, Reg::RegTensor<int16_t>& a3,
                                           Reg::RegTensor<int16_t>& a4, Reg::RegTensor<int16_t>& a5,
                                           Reg::RegTensor<int16_t>& a6, Reg::RegTensor<int16_t>& a7,
                                           __ubuf__ int16_t* cntOutI16)
{
    auto allI16 = Reg::CreateMask<int16_t>();
    Reg::RegTensor<int16_t> ev, od, z;
    Reg::Duplicate(z, int16_t(0), allI16);
    Reg::DeInterleave(ev, od, a0, a1);
    Reg::Add(a0, ev, od, allI16);
    Reg::DeInterleave(ev, od, a2, a3);
    Reg::Add(a2, ev, od, allI16);
    Reg::DeInterleave(ev, od, a4, a5);
    Reg::Add(a4, ev, od, allI16);
    Reg::DeInterleave(ev, od, a6, a7);
    Reg::Add(a6, ev, od, allI16);
    Reg::DeInterleave(ev, od, a0, a2);
    Reg::Add(a0, ev, od, allI16);
    Reg::DeInterleave(ev, od, a4, a6);
    Reg::Add(a4, ev, od, allI16);
    Reg::DeInterleave(ev, od, a0, a4);
    Reg::Add(a0, ev, od, allI16);
    Reg::DeInterleave(ev, od, a0, z);
    Reg::Add(a0, ev, od, allI16);
    Reg::DeInterleave(ev, od, a0, z);
    Reg::Add(a0, ev, od, allI16);
    Reg::DeInterleave(ev, od, a0, z);
    Reg::Add(a0, ev, od, allI16);
    Reg::DeInterleave(ev, od, a0, z);
    Reg::Add(a0, ev, od, allI16);
    auto m8 = Reg::CreateMask<int16_t, Reg::MaskPattern::VL8>();
    Reg::StoreAlign(cntOutI16, a0, m8);
}

// In-Vector FindBin on 256-bin cumulative histogram: writes [bin|(prev<<16)] at resRow[0] and [cur] at resRow[1]!
__simd_callee__ inline void FindBin256ToUb(Reg::RegTensor<uint16_t>& cum0, Reg::RegTensor<uint16_t>& cum1,
                                           uint16_t drop, Reg::RegTensor<uint16_t>& idx0,
                                           Reg::RegTensor<uint16_t>& idx1, Reg::RegTensor<uint16_t>& c256,
                                           Reg::RegTensor<uint16_t>& c0, Reg::RegTensor<uint16_t>& cMax,
                                           __ubuf__ uint32_t* resRow)
{
    auto allU16 = Reg::CreateMask<uint16_t>();
    auto twoU32 = Reg::CreateMask<uint32_t, Reg::MaskPattern::VL2>();
    Reg::MaskReg gt0, le0, gt1, le1;
    Reg::RegTensor<uint16_t> id0, id1, idM, p0, p1, pM, cu0, cu1, cuM, binV, prevV, curV, bp, unused;
    Reg::RegTensor<uint32_t> outU32, unU32;
    Reg::Compares<uint16_t, CMPMODE::GT>(gt0, cum0, drop, allU16);
    Reg::Compares<uint16_t, CMPMODE::LE>(le0, cum0, drop, allU16);
    Reg::Compares<uint16_t, CMPMODE::GT>(gt1, cum1, drop, allU16);
    Reg::Compares<uint16_t, CMPMODE::LE>(le1, cum1, drop, allU16);
    Reg::Select<uint16_t>(id0, idx0, c256, gt0);
    Reg::Select<uint16_t>(id1, idx1, c256, gt1);
    Reg::Min(idM, id0, id1, allU16);
    Reg::Select<uint16_t>(p0, cum0, c0, le0);
    Reg::Select<uint16_t>(p1, cum1, c0, le1);
    Reg::Max(pM, p0, p1, allU16);
    Reg::Select<uint16_t>(cu0, cum0, cMax, gt0);
    Reg::Select<uint16_t>(cu1, cum1, cMax, gt1);
    Reg::Min(cuM, cu0, cu1, allU16);
    Reg::ReduceMin(binV, idM, allU16);
    Reg::ReduceMax(prevV, pM, allU16);
    Reg::ReduceMin(curV, cuM, allU16);
    Reg::Interleave(bp, unused, binV, prevV);
    Reg::Interleave(outU32, unU32, reinterpret_cast<Reg::RegTensor<uint32_t>&>(bp),
                    reinterpret_cast<Reg::RegTensor<uint32_t>&>(curV));
    Reg::StoreAlign(resRow, outU32, twoU32);
}

// 7-cycle in-register lane-0 broadcast for uint16_t (ZERO UB store, ZERO LocalMemBar!).
__simd_callee__ inline void BroadcastLane0U16(Reg::RegTensor<uint16_t>& v)
{
    Reg::RegTensor<uint16_t> t;
    Reg::RegTensor<uint16_t> u;
    Reg::Interleave(t, u, v, v);
    Reg::Interleave(v, u, t, t);
    Reg::Interleave(t, u, v, v);
    Reg::Interleave(v, u, t, t);
    Reg::Interleave(t, u, v, v);
    Reg::Interleave(v, u, t, t);
    Reg::Interleave(t, u, v, v);
    v = t;
}

// In-register 128-bin FindBin: lane 0 of binV = bin, lane 0 of prevV = prev.
__simd_callee__ inline void FindBin128InReg(Reg::RegTensor<uint16_t>& cum0, uint16_t drop,
                                            Reg::RegTensor<uint16_t>& idx0, Reg::RegTensor<uint16_t>& c256,
                                            Reg::RegTensor<uint16_t>& c0, Reg::RegTensor<uint16_t>& binV,
                                            Reg::RegTensor<uint16_t>& prevV)
{
    auto allU16 = Reg::CreateMask<uint16_t>();
    Reg::MaskReg gt0;
    Reg::MaskReg le0;
    Reg::RegTensor<uint16_t> idS;
    Reg::RegTensor<uint16_t> pS;
    Reg::Compares<uint16_t, CMPMODE::GT>(gt0, cum0, drop, allU16);
    Reg::Compares<uint16_t, CMPMODE::LE>(le0, cum0, drop, allU16);
    Reg::Select<uint16_t>(idS, idx0, c256, gt0);
    Reg::Select<uint16_t>(pS, cum0, c0, le0);
    Reg::ReduceMin(binV, idS, allU16);
    Reg::ReduceMax(prevV, pS, allU16);
}

// In-register 256-bin FindBin with vector dropV: lane 0 outputs binV, prevV, curV.
__simd_callee__ inline void FindBin256VecInReg(Reg::RegTensor<uint16_t>& cum0, Reg::RegTensor<uint16_t>& cum1,
                                               Reg::RegTensor<uint16_t>& dropV, Reg::RegTensor<uint16_t>& idx0,
                                               Reg::RegTensor<uint16_t>& idx1, Reg::RegTensor<uint16_t>& c256,
                                               Reg::RegTensor<uint16_t>& c0, Reg::RegTensor<uint16_t>& cMax,
                                               Reg::RegTensor<uint16_t>& binV, Reg::RegTensor<uint16_t>& prevV,
                                               Reg::RegTensor<uint16_t>& curV)
{
    auto allU16 = Reg::CreateMask<uint16_t>();
    Reg::MaskReg gt0;
    Reg::MaskReg le0;
    Reg::MaskReg gt1;
    Reg::MaskReg le1;
    Reg::RegTensor<uint16_t> id0;
    Reg::RegTensor<uint16_t> id1;
    Reg::RegTensor<uint16_t> idM;
    Reg::RegTensor<uint16_t> p0;
    Reg::RegTensor<uint16_t> p1;
    Reg::RegTensor<uint16_t> pM;
    Reg::RegTensor<uint16_t> cu0;
    Reg::RegTensor<uint16_t> cu1;
    Reg::RegTensor<uint16_t> cuM;
    Reg::Compare<uint16_t, CMPMODE::GT>(gt0, cum0, dropV, allU16);
    Reg::Compare<uint16_t, CMPMODE::LE>(le0, cum0, dropV, allU16);
    Reg::Compare<uint16_t, CMPMODE::GT>(gt1, cum1, dropV, allU16);
    Reg::Compare<uint16_t, CMPMODE::LE>(le1, cum1, dropV, allU16);
    Reg::Select<uint16_t>(id0, idx0, c256, gt0);
    Reg::Select<uint16_t>(id1, idx1, c256, gt1);
    Reg::Min(idM, id0, id1, allU16);
    Reg::Select<uint16_t>(p0, cum0, c0, le0);
    Reg::Select<uint16_t>(p1, cum1, c0, le1);
    Reg::Max(pM, p0, p1, allU16);
    Reg::Select<uint16_t>(cu0, cum0, cMax, gt0);
    Reg::Select<uint16_t>(cu1, cum1, cMax, gt1);
    Reg::Min(cuM, cu0, cu1, allU16);
    Reg::ReduceMin(binV, idM, allU16);
    Reg::ReduceMax(prevV, pM, allU16);
    Reg::ReduceMin(curV, cuM, allU16);
}

// Pack lane-0 [a0|(a1<<16), b0|(b1<<16), cLo, 0] into resRow[0..3] in ONE StoreAlign (VL4 u32).
__simd_callee__ inline void PackRes3ToUb(Reg::RegTensor<uint16_t>& a0, Reg::RegTensor<uint16_t>& a1,
                                         Reg::RegTensor<uint16_t>& b0, Reg::RegTensor<uint16_t>& b1,
                                         Reg::RegTensor<uint16_t>& cLo, Reg::RegTensor<uint16_t>& c0,
                                         __ubuf__ uint32_t* resRow)
{
    auto vl4U32 = Reg::CreateMask<uint32_t, Reg::MaskPattern::VL4>();
    Reg::RegTensor<uint16_t> bp0;
    Reg::RegTensor<uint16_t> bp1;
    Reg::RegTensor<uint16_t> cLo0;
    Reg::RegTensor<uint16_t> un16;
    Reg::RegTensor<uint32_t> ev;
    Reg::RegTensor<uint32_t> od;
    Reg::RegTensor<uint32_t> out4;
    Reg::RegTensor<uint32_t> un32;
    Reg::Interleave(bp0, un16, a0, a1);
    Reg::Interleave(bp1, un16, b0, b1);
    Reg::Interleave(cLo0, un16, cLo, c0);
    Reg::Interleave(ev, un32, reinterpret_cast<Reg::RegTensor<uint32_t>&>(bp0),
                    reinterpret_cast<Reg::RegTensor<uint32_t>&>(cLo0));
    Reg::Interleave(od, un32, reinterpret_cast<Reg::RegTensor<uint32_t>&>(bp1),
                    reinterpret_cast<Reg::RegTensor<uint32_t>&>(c0));
    Reg::Interleave(out4, un32, ev, od);
    Reg::StoreAlign(resRow, out4, vl4U32);
}

// Initialize Panel-0 ascending group IDs: [0..511] followed by [tailStart .. tailStart+1535].
__simd_vf__ inline void InitP0IdsVF(__ubuf__ uint16_t* p0IdU16, uint32_t tailStart)
{
    auto allU16 = Reg::CreateMask<uint16_t>();
    Reg::RegTensor<int16_t> b16, s16;
    Reg::Arange(b16, int16_t(0));
    Reg::Duplicate(s16, int16_t(128), allU16);
    for (uint32_t c = 0U; c < kTopK; c += 128U) {
        Reg::StoreAlign(p0IdU16 + c, reinterpret_cast<Reg::RegTensor<uint16_t>&>(b16), allU16);
        Reg::Add(b16, b16, s16, allU16);
    }
    Reg::Arange(b16, static_cast<int16_t>(tailStart));
    for (uint32_t c = kTopK; c < kPanel0; c += 128U) {
        Reg::StoreAlign(p0IdU16 + c, reinterpret_cast<Reg::RegTensor<uint16_t>&>(b16), allU16);
        Reg::Add(b16, b16, s16, allU16);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Panel-0 32x128 4-head FP32 sum: full 256B LoadAlign + EVEN/ODD Cast + exact (((f0+f1)+f2)+f3) order!
__simd_vf__ inline void ReduceTile32P0VF(__ubuf__ half* tilePtr, __ubuf__ float* redOutPtr, uint32_t activeRows)
{
    auto all = Reg::CreateMask<float>();
    auto allH = Reg::CreateMask<half>();
    __ubuf__ half* rowTile = tilePtr;
    __ubuf__ float* dstRow = redOutPtr;
    for (uint32_t r = 0U; r < activeRows; ++r) {
        Reg::RegTensor<half> h0;
        Reg::RegTensor<half> h1;
        Reg::RegTensor<half> h2;
        Reg::RegTensor<half> h3;
        Reg::RegTensor<float> fe0;
        Reg::RegTensor<float> fo0;
        Reg::RegTensor<float> fe1;
        Reg::RegTensor<float> fo1;
        Reg::RegTensor<float> s0;
        Reg::RegTensor<float> s1;
        Reg::LoadAlign(h0, rowTile + 0U * kNT);
        Reg::LoadAlign(h1, rowTile + 1U * kNT);
        Reg::LoadAlign(h2, rowTile + 2U * kNT);
        Reg::LoadAlign(h3, rowTile + 3U * kNT);
        Reg::Cast<float, half, kH2F>(fe0, h0, allH);
        Reg::Cast<float, half, kH2FOdd>(fo0, h0, allH);
        Reg::Cast<float, half, kH2F>(fe1, h1, allH);
        Reg::Cast<float, half, kH2FOdd>(fo1, h1, allH);
        Reg::Add(fe0, fe0, fe1, all);
        Reg::Add(fo0, fo0, fo1, all);
        Reg::Cast<float, half, kH2F>(fe1, h2, allH);
        Reg::Cast<float, half, kH2FOdd>(fo1, h2, allH);
        Reg::Add(fe0, fe0, fe1, all);
        Reg::Add(fo0, fo0, fo1, all);
        Reg::Cast<float, half, kH2F>(fe1, h3, allH);
        Reg::Cast<float, half, kH2FOdd>(fo1, h3, allH);
        Reg::Add(fe0, fe0, fe1, all);
        Reg::Add(fo0, fo0, fo1, all);
        Reg::Interleave(
            reinterpret_cast<Reg::RegTensor<uint32_t>&>(s0), reinterpret_cast<Reg::RegTensor<uint32_t>&>(s1),
            reinterpret_cast<Reg::RegTensor<uint32_t>&>(fe0), reinterpret_cast<Reg::RegTensor<uint32_t>&>(fo0));
        Reg::StoreAlign(dstRow, s0, all);
        Reg::StoreAlign(dstRow + 64U, s1, all);
        rowTile += kHeads * kNT;
        dstRow += kNT;
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Panels p >= 1 Interior: full 256B LoadAlign + EVEN/ODD Cast -> redOutPtr + 16B-packed panelMask!
__simd_vf__ inline void ReduceTile32FilterInteriorVF(__ubuf__ half* tilePtr, __ubuf__ float* redOutPtr,
                                                     __ubuf__ int32_t* tauFilterStride8, __ubuf__ uint8_t* panelMask32,
                                                     uint32_t ntAndActR)
{
    auto all = Reg::CreateMask<float>();
    auto allH = Reg::CreateMask<half>();
    auto allI = Reg::CreateMask<int32_t>();
    const uint32_t maskColOff = (ntAndActR & 0xFFU) * 16U;
    const uint32_t activeRows = ntAndActR >> 8U;

    __ubuf__ half* rowTile = tilePtr;
    __ubuf__ float* dstRow = redOutPtr;
    __ubuf__ int32_t* tauCur = tauFilterStride8;
    __ubuf__ uint8_t* maskCur = panelMask32 + maskColOff;

    for (uint32_t r = 0U; r < activeRows; ++r) {
        Reg::RegTensor<int32_t> tauV;
        Reg::RegTensor<half> h0;
        Reg::RegTensor<half> h1;
        Reg::RegTensor<half> h2;
        Reg::RegTensor<half> h3;
        Reg::RegTensor<float> fe0;
        Reg::RegTensor<float> fo0;
        Reg::RegTensor<float> fe1;
        Reg::RegTensor<float> fo1;
        Reg::RegTensor<float> sAll0;
        Reg::RegTensor<float> sAll1;
        Reg::MaskReg m0;
        Reg::MaskReg m1;
        Reg::MaskReg p16;
        Reg::MaskReg unused;

        Reg::LoadAlign<int32_t, Reg::LoadDist::DIST_BRC_B32>(tauV, tauCur);
        Reg::LoadAlign(h0, rowTile + 0U * kNT);
        Reg::LoadAlign(h1, rowTile + 1U * kNT);
        Reg::LoadAlign(h2, rowTile + 2U * kNT);
        Reg::LoadAlign(h3, rowTile + 3U * kNT);
        Reg::Cast<float, half, kH2F>(fe0, h0, allH);
        Reg::Cast<float, half, kH2FOdd>(fo0, h0, allH);
        Reg::Cast<float, half, kH2F>(fe1, h1, allH);
        Reg::Cast<float, half, kH2FOdd>(fo1, h1, allH);
        Reg::Add(fe0, fe0, fe1, all);
        Reg::Add(fo0, fo0, fo1, all);
        Reg::Cast<float, half, kH2F>(fe1, h2, allH);
        Reg::Cast<float, half, kH2FOdd>(fo1, h2, allH);
        Reg::Add(fe0, fe0, fe1, all);
        Reg::Add(fo0, fo0, fo1, all);
        Reg::Cast<float, half, kH2F>(fe1, h3, allH);
        Reg::Cast<float, half, kH2FOdd>(fo1, h3, allH);
        Reg::Add(fe0, fe0, fe1, all);
        Reg::Add(fo0, fo0, fo1, all);
        Reg::Interleave(
            reinterpret_cast<Reg::RegTensor<uint32_t>&>(sAll0), reinterpret_cast<Reg::RegTensor<uint32_t>&>(sAll1),
            reinterpret_cast<Reg::RegTensor<uint32_t>&>(fe0), reinterpret_cast<Reg::RegTensor<uint32_t>&>(fo0));
        Reg::StoreAlign(dstRow, sAll0, all);
        Reg::StoreAlign(dstRow + 64U, sAll1, all);
        Reg::Compare<int32_t, CMPMODE::GT>(m0, reinterpret_cast<Reg::RegTensor<int32_t>&>(sAll0), tauV, allI);
        Reg::Compare<int32_t, CMPMODE::GT>(m1, reinterpret_cast<Reg::RegTensor<int32_t>&>(sAll1), tauV, allI);
        Reg::DeInterleave<uint8_t>(p16, unused, m0, m1);
        Reg::StoreAlign<uint8_t, Reg::MaskDist::DIST_PACK>(maskCur, p16);

        rowTile += kHeads * kNT;
        dstRow += kNT;
        tauCur += 8U;
        maskCur += 128U;
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Panels p >= 1 Boundary: full 256B LoadAlign + EVEN/ODD Cast + Causal Mask + Strict-GT panelMask!
__simd_vf__ inline void ReduceTile32FilterBoundaryVF(__ubuf__ half* tilePtr, __ubuf__ float* redOutPtr,
                                                     __ubuf__ int32_t* compStride8, __ubuf__ int32_t* tauFilterStride8,
                                                     __ubuf__ uint8_t* panelMask32, uint32_t gStart, uint32_t ntAndActR)
{
    auto all = Reg::CreateMask<float>();
    auto allH = Reg::CreateMask<half>();
    auto allI = Reg::CreateMask<int32_t>();
    const uint32_t maskColOff = (ntAndActR & 0xFFU) * 16U;
    const uint32_t activeRows = ntAndActR >> 8U;

    Reg::RegTensor<int32_t> gIdx0;
    Reg::RegTensor<int32_t> gIdx1;
    Reg::Arange(gIdx0, static_cast<int32_t>(gStart));
    Reg::Arange(gIdx1, static_cast<int32_t>(gStart + 64U));

    __ubuf__ half* rowTile = tilePtr;
    __ubuf__ float* dstRow = redOutPtr;
    __ubuf__ int32_t* compCur = compStride8;
    __ubuf__ int32_t* tauCur = tauFilterStride8;
    __ubuf__ uint8_t* maskCur = panelMask32 + maskColOff;

    for (uint32_t r = 0U; r < activeRows; ++r) {
        Reg::RegTensor<int32_t> compV;
        Reg::RegTensor<int32_t> tauV;
        Reg::RegTensor<half> h0;
        Reg::RegTensor<half> h1;
        Reg::RegTensor<half> h2;
        Reg::RegTensor<half> h3;
        Reg::RegTensor<float> fe0;
        Reg::RegTensor<float> fo0;
        Reg::RegTensor<float> fe1;
        Reg::RegTensor<float> fo1;
        Reg::RegTensor<float> sAll0;
        Reg::RegTensor<float> sAll1;
        Reg::MaskReg v0;
        Reg::MaskReg v1;
        Reg::MaskReg gt0;
        Reg::MaskReg gt1;
        Reg::MaskReg m0;
        Reg::MaskReg m1;
        Reg::MaskReg p16;
        Reg::MaskReg unused;

        Reg::LoadAlign<int32_t, Reg::LoadDist::DIST_BRC_B32>(compV, compCur);
        Reg::LoadAlign<int32_t, Reg::LoadDist::DIST_BRC_B32>(tauV, tauCur);
        Reg::LoadAlign(h0, rowTile + 0U * kNT);
        Reg::LoadAlign(h1, rowTile + 1U * kNT);
        Reg::LoadAlign(h2, rowTile + 2U * kNT);
        Reg::LoadAlign(h3, rowTile + 3U * kNT);
        Reg::Cast<float, half, kH2F>(fe0, h0, allH);
        Reg::Cast<float, half, kH2FOdd>(fo0, h0, allH);
        Reg::Cast<float, half, kH2F>(fe1, h1, allH);
        Reg::Cast<float, half, kH2FOdd>(fo1, h1, allH);
        Reg::Add(fe0, fe0, fe1, all);
        Reg::Add(fo0, fo0, fo1, all);
        Reg::Cast<float, half, kH2F>(fe1, h2, allH);
        Reg::Cast<float, half, kH2FOdd>(fo1, h2, allH);
        Reg::Add(fe0, fe0, fe1, all);
        Reg::Add(fo0, fo0, fo1, all);
        Reg::Cast<float, half, kH2F>(fe1, h3, allH);
        Reg::Cast<float, half, kH2FOdd>(fo1, h3, allH);
        Reg::Add(fe0, fe0, fe1, all);
        Reg::Add(fo0, fo0, fo1, all);
        Reg::Interleave(
            reinterpret_cast<Reg::RegTensor<uint32_t>&>(sAll0), reinterpret_cast<Reg::RegTensor<uint32_t>&>(sAll1),
            reinterpret_cast<Reg::RegTensor<uint32_t>&>(fe0), reinterpret_cast<Reg::RegTensor<uint32_t>&>(fo0));
        Reg::StoreAlign(dstRow, sAll0, all);
        Reg::StoreAlign(dstRow + 64U, sAll1, all);
        Reg::Compare<int32_t, CMPMODE::LT>(v0, gIdx0, compV, allI);
        Reg::Compare<int32_t, CMPMODE::GT>(gt0, reinterpret_cast<Reg::RegTensor<int32_t>&>(sAll0), tauV, allI);
        Reg::And(m0, v0, gt0, allI);
        Reg::Compare<int32_t, CMPMODE::LT>(v1, gIdx1, compV, allI);
        Reg::Compare<int32_t, CMPMODE::GT>(gt1, reinterpret_cast<Reg::RegTensor<int32_t>&>(sAll1), tauV, allI);
        Reg::And(m1, v1, gt1, allI);
        Reg::DeInterleave<uint8_t>(p16, unused, m0, m1);
        Reg::StoreAlign<uint8_t, Reg::MaskDist::DIST_PACK>(maskCur, p16);

        rowTile += kHeads * kNT;
        dstRow += kNT;
        compCur += 8U;
        tauCur += 8U;
        maskCur += 128U;
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Compute 64-row 1024-group popcounts + generate panelStart + [0..1023] iota in ONE ~400-cycle VF!
__simd_vf__ inline void Count64PanelMasksAndIotaVF(__ubuf__ uint32_t* panelMaskU32, __ubuf__ uint16_t* iotaPanelU16,
                                                   __ubuf__ int16_t* hitCntOut8x16, uint32_t panelStart,
                                                   uint32_t rows0AndS0, uint32_t rows1AndS1)
{
    auto allU16 = Reg::CreateMask<uint16_t>();
    auto allI16 = Reg::CreateMask<int16_t>();
    Reg::RegTensor<int16_t> b16, step16;
    Reg::Arange(b16, static_cast<int16_t>(panelStart));
    Reg::Duplicate(step16, int16_t(128), allI16);
    for (uint32_t c = 0U; c < kPanel; c += 128U) {
        Reg::StoreAlign(iotaPanelU16 + c, reinterpret_cast<Reg::RegTensor<uint16_t>&>(b16), allU16);
        Reg::Add(b16, b16, step16, allI16);
    }

    for (uint32_t sub = 0U; sub < 2U; ++sub) {
        const uint32_t packed = (sub == 0U) ? rows0AndS0 : rows1AndS1;
        const uint32_t activeRows = packed & 0xFFU;
        const uint32_t nStrips = packed >> 8U;
        if (activeRows == 0U)
            continue;
        const uint32_t nGrp = (activeRows + 7U) >> 3U;
        for (uint32_t g = 0U; g < nGrp; ++g) {
            const uint32_t r0 = sub * kSuperRows + g * 8U;
            Reg::RegTensor<int16_t> c0, c1, c2, c3, c4, c5, c6, c7;
            Reg::Duplicate(c0, int16_t(0), allI16);
            Reg::Duplicate(c1, int16_t(0), allI16);
            Reg::Duplicate(c2, int16_t(0), allI16);
            Reg::Duplicate(c3, int16_t(0), allI16);
            Reg::Duplicate(c4, int16_t(0), allI16);
            Reg::Duplicate(c5, int16_t(0), allI16);
            Reg::Duplicate(c6, int16_t(0), allI16);
            Reg::Duplicate(c7, int16_t(0), allI16);
            for (uint32_t nt = 0U; nt < nStrips; ++nt) {
                const uint32_t off = nt * 4U;
                Reg::MaskReg p0, p1, p2, p3, p4, p5, p6, p7;
                Reg::LoadAlign<uint32_t, Reg::MaskDist::DIST_US>(p0, panelMaskU32 + (r0 + 0U) * 32U + off);
                Reg::LoadAlign<uint32_t, Reg::MaskDist::DIST_US>(p1, panelMaskU32 + (r0 + 1U) * 32U + off);
                Reg::LoadAlign<uint32_t, Reg::MaskDist::DIST_US>(p2, panelMaskU32 + (r0 + 2U) * 32U + off);
                Reg::LoadAlign<uint32_t, Reg::MaskDist::DIST_US>(p3, panelMaskU32 + (r0 + 3U) * 32U + off);
                Reg::Adds<int16_t, int16_t, Reg::MaskMergeMode::MERGING>(c0, c0, int16_t(1), p0);
                Reg::Adds<int16_t, int16_t, Reg::MaskMergeMode::MERGING>(c1, c1, int16_t(1), p1);
                Reg::Adds<int16_t, int16_t, Reg::MaskMergeMode::MERGING>(c2, c2, int16_t(1), p2);
                Reg::Adds<int16_t, int16_t, Reg::MaskMergeMode::MERGING>(c3, c3, int16_t(1), p3);

                Reg::LoadAlign<uint32_t, Reg::MaskDist::DIST_US>(p4, panelMaskU32 + (r0 + 4U) * 32U + off);
                Reg::LoadAlign<uint32_t, Reg::MaskDist::DIST_US>(p5, panelMaskU32 + (r0 + 5U) * 32U + off);
                Reg::LoadAlign<uint32_t, Reg::MaskDist::DIST_US>(p6, panelMaskU32 + (r0 + 6U) * 32U + off);
                Reg::LoadAlign<uint32_t, Reg::MaskDist::DIST_US>(p7, panelMaskU32 + (r0 + 7U) * 32U + off);
                Reg::Adds<int16_t, int16_t, Reg::MaskMergeMode::MERGING>(c4, c4, int16_t(1), p4);
                Reg::Adds<int16_t, int16_t, Reg::MaskMergeMode::MERGING>(c5, c5, int16_t(1), p5);
                Reg::Adds<int16_t, int16_t, Reg::MaskMergeMode::MERGING>(c6, c6, int16_t(1), p6);
                Reg::Adds<int16_t, int16_t, Reg::MaskMergeMode::MERGING>(c7, c7, int16_t(1), p7);
            }
            Reduce8I16ToUb(c0, c1, c2, c3, c4, c5, c6, c7, hitCntOut8x16 + (sub * 4U + g) * 16U);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Squeeze 1024-group scores from precomputed panelMask + unconditional 16-elem -1.0f sentinel tail!
__simd_vf__ inline void FilterScoreFromMaskBatchVF(__ubuf__ float* sPanelBase, __ubuf__ uint32_t* panelMaskBaseU32,
                                                   __ubuf__ float* filtScoreBase, uint32_t batchCnt, uint32_t rowLo,
                                                   uint32_t rowHi, uint32_t colsLo, uint32_t colsHi)
{
    auto allF = Reg::CreateMask<float>();
    auto vl16 = Reg::CreateMask<float, Reg::MaskPattern::VL16>();
    Reg::RegTensor<float> negOneV, neg16;
    Reg::Duplicate(negOneV, -1.0f, allF);

    uint32_t rPack = rowLo;
    uint32_t cPack = colsLo;
    for (uint32_t b = 0U; b < batchCnt; ++b) {
        if (b == 4U) {
            rPack = rowHi;
            cPack = colsHi;
        }
        const uint32_t r = rPack & 0xFFU;
        const uint32_t cols128 = (cPack & 0xFFU) << 7U;
        rPack >>= 8U;
        cPack >>= 8U;

        __ubuf__ float* sPtr = sPanelBase + b * kPanel;
        __ubuf__ uint32_t* rowMask = panelMaskBaseU32 + r * kMaskRowU32;
        __ubuf__ float* dstSCur = filtScoreBase + b * kFiltScoreStride;

        Reg::UnalignRegForStore uS;
        Reg::ClearSpr<SpecialPurposeReg::AR>();
        for (uint32_t c = 0U; c < cols128; c += 128U) {
            Reg::RegTensor<float> sv0, sv1, sq0, sq1;
            Reg::MaskReg p16, m0, m1;
            Reg::LoadAlign<uint32_t, Reg::MaskDist::DIST_US>(p16, rowMask + (c >> 5U));
            Reg::LoadAlign(sv0, sPtr + c + 0U);
            Reg::Interleave<uint8_t>(m0, m1, p16, p16);
            Reg::Squeeze<float, Reg::GatherMaskMode::STORE_REG>(sq0, sv0, m0);
            Reg::LoadAlign(sv1, sPtr + c + 64U);
            Reg::StoreUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(dstSCur, sq0, uS);
            Reg::Squeeze<float, Reg::GatherMaskMode::STORE_REG>(sq1, sv1, m1);
            Reg::StoreUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(dstSCur, sq1, uS);
        }
        Reg::Squeeze<float, Reg::GatherMaskMode::STORE_REG>(neg16, negOneV, vl16);
        Reg::StoreUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(dstSCur, neg16, uS);
        Reg::StoreUnAlignPost(dstSCur, uS);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Squeeze 1024-group IDs from precomputed panelMask + iotaPanel (overlapped with MTE1 & MTE3!).
__simd_vf__ inline void FilterIdFromPanelMaskBatchVF(__ubuf__ uint32_t* panelMaskBaseU32,
                                                     __ubuf__ uint16_t* iotaPanelU16, __ubuf__ uint16_t* filtIdBase,
                                                     uint32_t batchCnt, uint32_t rowLo, uint32_t rowHi, uint32_t colsLo,
                                                     uint32_t colsHi)
{
    uint32_t rPack = rowLo;
    uint32_t cPack = colsLo;
    for (uint32_t b = 0U; b < batchCnt; ++b) {
        if (b == 4U) {
            rPack = rowHi;
            cPack = colsHi;
        }
        const uint32_t r = rPack & 0xFFU;
        const uint32_t cols128 = (cPack & 0xFFU) << 7U;
        rPack >>= 8U;
        cPack >>= 8U;

        __ubuf__ uint32_t* rowMask = panelMaskBaseU32 + r * kMaskRowU32;
        __ubuf__ uint16_t* dstICur = filtIdBase + b * kFiltIdStride;

        Reg::UnalignRegForStore uI;
        Reg::ClearSpr<SpecialPurposeReg::AR>();
        Reg::RegTensor<uint16_t> idCur, sqI;
        Reg::MaskReg pCur;
        Reg::LoadAlign<uint32_t, Reg::MaskDist::DIST_US>(pCur, rowMask + 0U);
        Reg::LoadAlign(idCur, iotaPanelU16 + 0U);
        for (uint32_t c = 0U; c + 128U < cols128; c += 128U) {
            Reg::Squeeze<uint16_t, Reg::GatherMaskMode::STORE_REG>(sqI, idCur, pCur);
            Reg::LoadAlign<uint32_t, Reg::MaskDist::DIST_US>(pCur, rowMask + ((c + 128U) >> 5U));
            Reg::LoadAlign(idCur, iotaPanelU16 + c + 128U);
            Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(dstICur, sqI, uI);
        }
        Reg::Squeeze<uint16_t, Reg::GatherMaskMode::STORE_REG>(sqI, idCur, pCur);
        Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(dstICur, sqI, uI);
        Reg::StoreUnAlignPost(dstICur, uI);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// ==================== 4-Byte Hardware chistv2 + Speculative Hi8/Lo8 + Fused Byte1/0 VFs ====================

// Stage 1 + Speculative Stage 2: Pad tail with -1.0f, chistv2 hi8 + speculative lo8 (ZERO shBase store!),
// 7-cycle in-register BroadcastLane0U16 -> FindBin256 -> pack [hi|prevHi, lo|prevLo, curLo] in ONE StoreAlign!
__simd_vf__ inline void HistHi8AndSpecLo8BatchVF(__ubuf__ float* sBase, __ubuf__ uint32_t* resBase,
                                                 uint32_t batchPredStride, uint32_t vl01, uint32_t vl23, uint32_t vl45,
                                                 uint32_t vl67, uint32_t dr01, uint32_t dr23, uint32_t dr45,
                                                 uint32_t dr67)
{
    auto allI = Reg::CreateMask<int32_t>();
    auto allU16 = Reg::CreateMask<uint16_t>();
    auto allU8 = Reg::CreateMask<uint8_t>();
    const uint32_t batchCnt = batchPredStride & 0xFFU;
    const uint8_t predHi = static_cast<uint8_t>((batchPredStride >> 8U) & 0xFFU);
    const uint32_t stride = batchPredStride >> 16U;

    Reg::RegTensor<int32_t> negOneI;
    Reg::RegTensor<int32_t> lane0;
    Reg::RegTensor<int32_t> lane1;
    Reg::RegTensor<int32_t> lane2;
    Reg::RegTensor<int32_t> lane3;
    Reg::Duplicate(negOneI, static_cast<int32_t>(0xBF800000U), allI);
    Reg::Arange(lane0, static_cast<int32_t>(0));
    Reg::Arange(lane1, static_cast<int32_t>(64));
    Reg::Arange(lane2, static_cast<int32_t>(128));
    Reg::Arange(lane3, static_cast<int32_t>(192));

    Reg::RegTensor<int16_t> idx0I;
    Reg::RegTensor<int16_t> idx1I;
    Reg::Arange(idx0I, static_cast<int16_t>(0));
    Reg::Arange(idx1I, static_cast<int16_t>(128));
    auto& idx0 = reinterpret_cast<Reg::RegTensor<uint16_t>&>(idx0I);
    auto& idx1 = reinterpret_cast<Reg::RegTensor<uint16_t>&>(idx1I);
    Reg::RegTensor<uint16_t> c256;
    Reg::RegTensor<uint16_t> c0;
    Reg::RegTensor<uint16_t> cMax;
    Reg::Duplicate(c256, static_cast<uint16_t>(256U), allU16);
    Reg::Duplicate(c0, static_cast<uint16_t>(0U), allU16);
    Reg::Duplicate(cMax, static_cast<uint16_t>(65535U), allU16);

    __ubuf__ float* sRowF = sBase;
    __ubuf__ uint32_t* resRow = resBase;
    uint32_t vPack = vl01;
    uint32_t dPack = dr01;

    for (uint32_t b = 0U; b < batchCnt; ++b) {
        if (b == 2U) {
            vPack = vl23;
            dPack = dr23;
        } else if (b == 4U) {
            vPack = vl45;
            dPack = dr45;
        } else if (b == 6U) {
            vPack = vl67;
            dPack = dr67;
        }
        const uint32_t vLen = vPack & 0xFFFFU;
        const uint16_t drop = static_cast<uint16_t>(dPack & 0xFFFFU);
        vPack >>= 16U;
        dPack >>= 16U;

        const uint32_t full256 = vLen & ~255U;
        const uint32_t cols256 = (vLen + 255U) & ~255U;
        __ubuf__ uint16_t* sU16 = reinterpret_cast<__ubuf__ uint16_t*>(sRowF);
        __ubuf__ int32_t* sI32 = reinterpret_cast<__ubuf__ int32_t*>(sRowF);

        if (full256 < vLen) {
            const int32_t rem = static_cast<int32_t>(vLen - full256);
            Reg::RegTensor<int32_t> v0;
            Reg::RegTensor<int32_t> v1;
            Reg::RegTensor<int32_t> v2;
            Reg::RegTensor<int32_t> v3;
            Reg::RegTensor<int32_t> m0v;
            Reg::RegTensor<int32_t> m1v;
            Reg::RegTensor<int32_t> m2v;
            Reg::RegTensor<int32_t> m3v;
            Reg::MaskReg k0;
            Reg::MaskReg k1;
            Reg::MaskReg k2;
            Reg::MaskReg k3;
            Reg::Compares<int32_t, CMPMODE::LT>(k0, lane0, rem, allI);
            Reg::Compares<int32_t, CMPMODE::LT>(k1, lane1, rem, allI);
            Reg::Compares<int32_t, CMPMODE::LT>(k2, lane2, rem, allI);
            Reg::Compares<int32_t, CMPMODE::LT>(k3, lane3, rem, allI);
            Reg::LoadAlign(v0, sI32 + full256 + 0U);
            Reg::LoadAlign(v1, sI32 + full256 + 64U);
            Reg::LoadAlign(v2, sI32 + full256 + 128U);
            Reg::LoadAlign(v3, sI32 + full256 + 192U);
            Reg::Select<int32_t>(m0v, v0, negOneI, k0);
            Reg::Select<int32_t>(m1v, v1, negOneI, k1);
            Reg::Select<int32_t>(m2v, v2, negOneI, k2);
            Reg::Select<int32_t>(m3v, v3, negOneI, k3);
            Reg::StoreAlign(sI32 + full256 + 0U, m0v, allI);
            Reg::StoreAlign(sI32 + full256 + 64U, m1v, allI);
            Reg::StoreAlign(sI32 + full256 + 128U, m2v, allI);
            Reg::StoreAlign(sI32 + full256 + 192U, m3v, allI);
            Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        }

        Reg::RegTensor<uint16_t> cumHi;
        Reg::RegTensor<uint16_t> cumLo0;
        Reg::RegTensor<uint16_t> cumLo1;
        Reg::Duplicate(cumHi, static_cast<uint16_t>(0U), allU16);
        Reg::Duplicate(cumLo0, static_cast<uint16_t>(0U), allU16);
        Reg::Duplicate(cumLo1, static_cast<uint16_t>(0U), allU16);
        for (uint32_t c = 0U; c < cols256; c += 256U) {
            Reg::RegTensor<uint16_t> raw0;
            Reg::RegTensor<uint16_t> raw1;
            Reg::RegTensor<uint16_t> raw2;
            Reg::RegTensor<uint16_t> raw3;
            Reg::RegTensor<uint16_t> lo16;
            Reg::RegTensor<uint16_t> bf0;
            Reg::RegTensor<uint16_t> bf1;
            Reg::RegTensor<uint8_t> lo8;
            Reg::RegTensor<uint8_t> hi8;
            Reg::MaskReg mPred;
            Reg::LoadAlign(raw0, sU16 + (c << 1U) + 0U);
            Reg::LoadAlign(raw1, sU16 + (c << 1U) + 128U);
            Reg::LoadAlign(raw2, sU16 + (c << 1U) + 256U);
            Reg::LoadAlign(raw3, sU16 + (c << 1U) + 384U);
            Reg::DeInterleave(lo16, bf0, raw0, raw1);
            Reg::DeInterleave(lo16, bf1, raw2, raw3);
            Reg::DeInterleave(lo8, hi8, reinterpret_cast<Reg::RegTensor<uint8_t>&>(bf0),
                              reinterpret_cast<Reg::RegTensor<uint8_t>&>(bf1));
            Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN0, Reg::HistogramsType::ACCUMULATE>(
                cumHi, hi8, allU8);
            Reg::Compares<uint8_t, CMPMODE::EQ>(mPred, hi8, predHi, allU8);
            Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN0, Reg::HistogramsType::ACCUMULATE>(
                cumLo0, lo8, mPred);
            Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN1, Reg::HistogramsType::ACCUMULATE>(
                cumLo1, lo8, mPred);
        }

        Reg::RegTensor<uint16_t> hiBinV;
        Reg::RegTensor<uint16_t> prevHiV;
        Reg::RegTensor<uint16_t> prevHiBrc;
        Reg::RegTensor<uint16_t> dropV;
        Reg::RegTensor<uint16_t> drop1V;
        Reg::RegTensor<uint16_t> loBinV;
        Reg::RegTensor<uint16_t> prevLoV;
        Reg::RegTensor<uint16_t> curLoV;
        FindBin128InReg(cumHi, drop, idx0, c256, c0, hiBinV, prevHiV);
        prevHiBrc = prevHiV;
        BroadcastLane0U16(prevHiBrc);
        Reg::Duplicate(dropV, drop, allU16);
        Reg::Sub(drop1V, dropV, prevHiBrc, allU16);
        FindBin256VecInReg(cumLo0, cumLo1, drop1V, idx0, idx1, c256, c0, cMax, loBinV, prevLoV, curLoV);
        PackRes3ToUb(hiBinV, prevHiV, loBinV, prevLoV, curLoV, c0, resRow);

        sRowF += stride;
        resRow += 16U;
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Rare (<5%) Stage 2 Fallback when hiStar != predHi: reads sU16 directly (ZERO shBase!).
__simd_vf__ inline void HistLo8FallbackBatchVF(__ubuf__ float* sBase, __ubuf__ uint32_t* resBase,
                                               uint32_t batchMaskStride, uint32_t colsLo, uint32_t colsHi,
                                               uint32_t hiLo, uint32_t hiHi, uint32_t dr01, uint32_t dr23,
                                               uint32_t dr45, uint32_t dr67)
{
    auto allU16 = Reg::CreateMask<uint16_t>();
    auto allU8 = Reg::CreateMask<uint8_t>();
    const uint32_t batchCnt = batchMaskStride & 0xFFU;
    uint32_t actMask = (batchMaskStride >> 8U) & 0xFFU;
    const uint32_t stride = batchMaskStride >> 16U;

    Reg::RegTensor<int16_t> idx0I;
    Reg::RegTensor<int16_t> idx1I;
    Reg::Arange(idx0I, static_cast<int16_t>(0));
    Reg::Arange(idx1I, static_cast<int16_t>(128));
    auto& idx0 = reinterpret_cast<Reg::RegTensor<uint16_t>&>(idx0I);
    auto& idx1 = reinterpret_cast<Reg::RegTensor<uint16_t>&>(idx1I);
    Reg::RegTensor<uint16_t> c256;
    Reg::RegTensor<uint16_t> c0;
    Reg::RegTensor<uint16_t> cMax;
    Reg::Duplicate(c256, static_cast<uint16_t>(256U), allU16);
    Reg::Duplicate(c0, static_cast<uint16_t>(0U), allU16);
    Reg::Duplicate(cMax, static_cast<uint16_t>(65535U), allU16);

    __ubuf__ float* sRowF = sBase;
    __ubuf__ uint32_t* resRow = resBase;
    uint32_t cPack = colsLo;
    uint32_t hPack = hiLo;
    uint32_t dPack = dr01;

    for (uint32_t b = 0U; b < batchCnt; ++b) {
        if (b == 4U) {
            cPack = colsHi;
            hPack = hiHi;
        }
        if (b == 2U) {
            dPack = dr23;
        } else if (b == 4U) {
            dPack = dr45;
        } else if (b == 6U) {
            dPack = dr67;
        }
        const uint32_t cols256 = (cPack & 0xFFU) << 8U;
        const uint8_t hiStar = static_cast<uint8_t>(hPack & 0xFFU);
        const uint16_t drop = static_cast<uint16_t>(dPack & 0xFFFFU);
        cPack >>= 8U;
        hPack >>= 8U;
        dPack >>= 16U;

        if ((actMask & 1U) != 0U) {
            __ubuf__ uint16_t* sU16 = reinterpret_cast<__ubuf__ uint16_t*>(sRowF);
            Reg::RegTensor<uint16_t> cum0;
            Reg::RegTensor<uint16_t> cum1;
            Reg::Duplicate(cum0, static_cast<uint16_t>(0U), allU16);
            Reg::Duplicate(cum1, static_cast<uint16_t>(0U), allU16);
            for (uint32_t c = 0U; c < cols256; c += 256U) {
                Reg::RegTensor<uint16_t> raw0;
                Reg::RegTensor<uint16_t> raw1;
                Reg::RegTensor<uint16_t> raw2;
                Reg::RegTensor<uint16_t> raw3;
                Reg::RegTensor<uint16_t> lo16;
                Reg::RegTensor<uint16_t> bf0;
                Reg::RegTensor<uint16_t> bf1;
                Reg::RegTensor<uint8_t> lo8;
                Reg::RegTensor<uint8_t> hi8;
                Reg::MaskReg mHi;
                Reg::LoadAlign(raw0, sU16 + (c << 1U) + 0U);
                Reg::LoadAlign(raw1, sU16 + (c << 1U) + 128U);
                Reg::LoadAlign(raw2, sU16 + (c << 1U) + 256U);
                Reg::LoadAlign(raw3, sU16 + (c << 1U) + 384U);
                Reg::DeInterleave(lo16, bf0, raw0, raw1);
                Reg::DeInterleave(lo16, bf1, raw2, raw3);
                Reg::DeInterleave(lo8, hi8, reinterpret_cast<Reg::RegTensor<uint8_t>&>(bf0),
                                  reinterpret_cast<Reg::RegTensor<uint8_t>&>(bf1));
                Reg::Compares<uint8_t, CMPMODE::EQ>(mHi, hi8, hiStar, allU8);
                Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN0, Reg::HistogramsType::ACCUMULATE>(
                    cum0, lo8, mHi);
                Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN1, Reg::HistogramsType::ACCUMULATE>(
                    cum1, lo8, mHi);
            }
            FindBin256ToUb(cum0, cum1, drop, idx0, idx1, c256, c0, cMax, resRow);
        }
        actMask >>= 1U;
        sRowF += stride;
        resRow += 16U;
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Fused Stage 3 + Stage 4: 16-bit lo16 Squeeze directly from sU16 (-33% loads, -50% squeezes, ZERO shBase!),
// 1 LocalMemBar, then byte-1 + 7-cycle BroadcastLane0U16 + byte-0 in ONE pass (ZERO Stage 3->4 V->S stall!).
__simd_vf__ inline void SqueezeBf16AndHistLow16BatchVF(__ubuf__ int32_t* sBase, __ubuf__ uint16_t* candU16Base,
                                                       __ubuf__ uint32_t* resBase, uint32_t batchMaskStride,
                                                       uint32_t colsLo, uint32_t colsHi, uint32_t bf01, uint32_t bf23,
                                                       uint32_t bf45, uint32_t bf67, uint32_t bd01, uint32_t bd23,
                                                       uint32_t bd45, uint32_t bd67)
{
    auto allU16 = Reg::CreateMask<uint16_t>();
    auto allU8 = Reg::CreateMask<uint8_t>();
    const uint32_t batchCnt = batchMaskStride & 0xFFU;
    const uint32_t actMask0 = (batchMaskStride >> 8U) & 0xFFU;
    const uint32_t stride = batchMaskStride >> 16U;

    // Pass 1: Squeeze matching BF16 bucket's lo16 directly into candU16Base[b] (6 ops/128 elems vs 9!)
    {
        uint32_t actMask = actMask0;
        uint32_t cPack = colsLo;
        uint32_t bfPack = bf01;
        __ubuf__ int32_t* sPtr = sBase;
        __ubuf__ uint16_t* candPtr = candU16Base;

        for (uint32_t b = 0U; b < batchCnt; ++b) {
            if (b == 4U) {
                cPack = colsHi;
            }
            if (b == 2U) {
                bfPack = bf23;
            } else if (b == 4U) {
                bfPack = bf45;
            } else if (b == 6U) {
                bfPack = bf67;
            }
            const uint32_t cols128 = (cPack & 0xFFU) << 7U;
            const uint16_t bfStar = static_cast<uint16_t>(bfPack & 0xFFFFU);
            cPack >>= 8U;
            bfPack >>= 16U;

            if ((actMask & 1U) != 0U) {
                __ubuf__ uint16_t* sU16 = reinterpret_cast<__ubuf__ uint16_t*>(sPtr);
                __ubuf__ uint16_t* dstCur = candPtr;
                Reg::UnalignRegForStore ureg;
                Reg::ClearSpr<SpecialPurposeReg::AR>();
                for (uint32_t c = 0U; c < cols128; c += 128U) {
                    Reg::RegTensor<uint16_t> raw0;
                    Reg::RegTensor<uint16_t> raw1;
                    Reg::RegTensor<uint16_t> lo16;
                    Reg::RegTensor<uint16_t> bfv;
                    Reg::RegTensor<uint16_t> sqLo;
                    Reg::MaskReg m16;
                    Reg::LoadAlign(raw0, sU16 + (c << 1U) + 0U);
                    Reg::LoadAlign(raw1, sU16 + (c << 1U) + 128U);
                    Reg::DeInterleave(lo16, bfv, raw0, raw1);
                    Reg::Compares<uint16_t, CMPMODE::EQ>(m16, bfv, bfStar, allU16);
                    Reg::Squeeze<uint16_t, Reg::GatherMaskMode::STORE_REG>(sqLo, lo16, m16);
                    Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(dstCur, sqLo, ureg);
                }
                Reg::StoreUnAlignPost(dstCur, ureg);
            }
            actMask >>= 1U;
            sPtr += stride;
            candPtr += kCandU16Stride;
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    // Pass 2: Fused byte-1 + byte-0 chistv2 + FindBin256 in registers (ZERO UB reload, ZERO LocalMemBar!)
    {
        Reg::RegTensor<int16_t> idx0I;
        Reg::RegTensor<int16_t> idx1I;
        Reg::Arange(idx0I, static_cast<int16_t>(0));
        Reg::Arange(idx1I, static_cast<int16_t>(128));
        auto& idx0 = reinterpret_cast<Reg::RegTensor<uint16_t>&>(idx0I);
        auto& idx1 = reinterpret_cast<Reg::RegTensor<uint16_t>&>(idx1I);
        Reg::RegTensor<uint16_t> c256;
        Reg::RegTensor<uint16_t> c0;
        Reg::RegTensor<uint16_t> cMax;
        Reg::Duplicate(c256, static_cast<uint16_t>(256U), allU16);
        Reg::Duplicate(c0, static_cast<uint16_t>(0U), allU16);
        Reg::Duplicate(cMax, static_cast<uint16_t>(65535U), allU16);

        uint32_t actMask = actMask0;
        uint32_t bdPack = bd01;
        __ubuf__ uint16_t* candPtr = candU16Base;
        __ubuf__ uint32_t* resRow = resBase;

        for (uint32_t b = 0U; b < batchCnt; ++b) {
            if (b == 2U) {
                bdPack = bd23;
            } else if (b == 4U) {
                bdPack = bd45;
            } else if (b == 6U) {
                bdPack = bd67;
            }
            uint32_t rem = bdPack & 0xFFU;
            const uint16_t drop1 = static_cast<uint16_t>((bdPack >> 8U) & 0xFFU);
            bdPack >>= 16U;

            if ((actMask & 1U) != 0U) {
                auto mAct = Reg::UpdateMask<uint8_t>(rem);
                Reg::RegTensor<uint16_t> lo16;
                Reg::RegTensor<uint16_t> cum0;
                Reg::RegTensor<uint16_t> cum1;
                Reg::RegTensor<uint16_t> drop1V;
                Reg::RegTensor<uint16_t> b1BinV;
                Reg::RegTensor<uint16_t> prev1V;
                Reg::RegTensor<uint16_t> cur1V;
                Reg::RegTensor<uint16_t> b1Brc;
                Reg::RegTensor<uint16_t> prev1Brc;
                Reg::RegTensor<uint16_t> drop0V;
                Reg::RegTensor<uint16_t> b0BinV;
                Reg::RegTensor<uint16_t> prev0V;
                Reg::RegTensor<uint16_t> cur0V;
                Reg::RegTensor<uint8_t> b0;
                Reg::RegTensor<uint8_t> b1;
                Reg::RegTensor<uint8_t> b1StarU8;
                Reg::RegTensor<uint8_t> unU8;
                Reg::MaskReg mEqB1;
                Reg::MaskReg mSel;

                Reg::LoadAlign(lo16, candPtr);
                Reg::DeInterleave(b0, b1, reinterpret_cast<Reg::RegTensor<uint8_t>&>(lo16),
                                  reinterpret_cast<Reg::RegTensor<uint8_t>&>(c0));
                Reg::Duplicate(cum0, static_cast<uint16_t>(0U), allU16);
                Reg::Duplicate(cum1, static_cast<uint16_t>(0U), allU16);
                Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN0, Reg::HistogramsType::ACCUMULATE>(
                    cum0, b1, mAct);
                Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN1, Reg::HistogramsType::ACCUMULATE>(
                    cum1, b1, mAct);
                Reg::Duplicate(drop1V, drop1, allU16);
                FindBin256VecInReg(cum0, cum1, drop1V, idx0, idx1, c256, c0, cMax, b1BinV, prev1V, cur1V);

                b1Brc = b1BinV;
                BroadcastLane0U16(b1Brc);
                prev1Brc = prev1V;
                BroadcastLane0U16(prev1Brc);
                Reg::Sub(drop0V, drop1V, prev1Brc, allU16);
                Reg::DeInterleave(b1StarU8, unU8, reinterpret_cast<Reg::RegTensor<uint8_t>&>(b1Brc),
                                  reinterpret_cast<Reg::RegTensor<uint8_t>&>(b1Brc));
                Reg::Compare<uint8_t, CMPMODE::EQ>(mEqB1, b1, b1StarU8, allU8);
                Reg::And(mSel, mEqB1, mAct, allU8);

                Reg::Duplicate(cum0, static_cast<uint16_t>(0U), allU16);
                Reg::Duplicate(cum1, static_cast<uint16_t>(0U), allU16);
                Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN0, Reg::HistogramsType::ACCUMULATE>(
                    cum0, b0, mSel);
                Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN1, Reg::HistogramsType::ACCUMULATE>(
                    cum1, b0, mSel);
                FindBin256VecInReg(cum0, cum1, drop0V, idx0, idx1, c256, c0, cMax, b0BinV, prev0V, cur0V);
                PackRes3ToUb(b1BinV, prev1V, b0BinV, prev0V, cur0V, c0, resRow);
            }
            actMask >>= 1U;
            candPtr += kCandU16Stride;
            resRow += 16U;
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Cold single-row hardware histogram on FP32 byte 1 or byte 0 + In-Vector FindBin256 when BF16 bucket > 128 elems.
__simd_vf__ inline void HistLowBytesRowVF(__ubuf__ uint16_t* sU16Row, __ubuf__ uint32_t* resOut, uint32_t cols256,
                                          uint32_t targetTop, uint32_t dropAndByte0)
{
    auto allU16 = Reg::CreateMask<uint16_t>();
    auto allU8 = Reg::CreateMask<uint8_t>();
    const uint16_t drop = static_cast<uint16_t>(dropAndByte0 & 0xFFFFU);
    const uint32_t isByte0 = dropAndByte0 >> 16U;
    const uint16_t bfStar = static_cast<uint16_t>((isByte0 != 0U) ? (targetTop >> 8U) : targetTop);
    const uint8_t b1Star = static_cast<uint8_t>(targetTop & 0xFFU);

    Reg::RegTensor<uint16_t> cum0, cum1;
    Reg::Duplicate(cum0, static_cast<uint16_t>(0), allU16);
    Reg::Duplicate(cum1, static_cast<uint16_t>(0), allU16);

    for (uint32_t c = 0U; c < cols256; c += 256U) {
        Reg::RegTensor<uint16_t> raw0, raw1, raw2, raw3, lo16_0, bf0, lo16_1, bf1;
        Reg::RegTensor<uint8_t> b0, b1;
        Reg::MaskReg eq0, eq1, mBf, mSel, unused;
        Reg::LoadAlign(raw0, sU16Row + (c << 1U) + 0U);
        Reg::LoadAlign(raw1, sU16Row + (c << 1U) + 128U);
        Reg::LoadAlign(raw2, sU16Row + (c << 1U) + 256U);
        Reg::LoadAlign(raw3, sU16Row + (c << 1U) + 384U);
        Reg::DeInterleave(lo16_0, bf0, raw0, raw1);
        Reg::DeInterleave(lo16_1, bf1, raw2, raw3);
        Reg::Compares<uint16_t, CMPMODE::EQ>(eq0, bf0, bfStar, allU16);
        Reg::Compares<uint16_t, CMPMODE::EQ>(eq1, bf1, bfStar, allU16);
        Reg::DeInterleave<uint8_t>(mBf, unused, eq0, eq1);
        Reg::DeInterleave(b0, b1, reinterpret_cast<Reg::RegTensor<uint8_t>&>(lo16_0),
                          reinterpret_cast<Reg::RegTensor<uint8_t>&>(lo16_1));
        if (isByte0 != 0U) {
            Reg::MaskReg eqB1;
            Reg::Compares<uint8_t, CMPMODE::EQ>(eqB1, b1, b1Star, allU8);
            Reg::And(mSel, mBf, eqB1, allU8);
            Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN0, Reg::HistogramsType::ACCUMULATE>(cum0, b0,
                                                                                                              mSel);
            Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN1, Reg::HistogramsType::ACCUMULATE>(cum1, b0,
                                                                                                              mSel);
        } else {
            Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN0, Reg::HistogramsType::ACCUMULATE>(cum0, b1,
                                                                                                              mBf);
            Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN1, Reg::HistogramsType::ACCUMULATE>(cum1, b1,
                                                                                                              mBf);
        }
    }
    Reg::RegTensor<int16_t> idx0I, idx1I;
    Reg::Arange(idx0I, static_cast<int16_t>(0));
    Reg::Arange(idx1I, static_cast<int16_t>(128));
    auto& idx0 = reinterpret_cast<Reg::RegTensor<uint16_t>&>(idx0I);
    auto& idx1 = reinterpret_cast<Reg::RegTensor<uint16_t>&>(idx1I);
    Reg::RegTensor<uint16_t> c256, c0, cMax;
    Reg::Duplicate(c256, static_cast<uint16_t>(256U), allU16);
    Reg::Duplicate(c0, static_cast<uint16_t>(0U), allU16);
    Reg::Duplicate(cMax, static_cast<uint16_t>(65535U), allU16);
    FindBin256ToUb(cum0, cum1, drop, idx0, idx1, c256, c0, cMax, resOut);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Squeeze actual uint16 group IDs of elements with sI32 == tauI32 (cold tie path).
__simd_vf__ inline void SqueezeEqIdsVF(__ubuf__ int32_t* sRow, __ubuf__ uint16_t* idRow, __ubuf__ uint16_t* dstEqIds,
                                       int32_t tauI32, uint32_t cols128)
{
    auto allI = Reg::CreateMask<int32_t>();
    Reg::UnalignRegForStore uI;
    Reg::ClearSpr<SpecialPurposeReg::AR>();
    __ubuf__ uint16_t* dstCur = dstEqIds;
    for (uint32_t c = 0U; c < cols128; c += 128U) {
        Reg::RegTensor<int32_t> sv0, sv1;
        Reg::RegTensor<uint16_t> idv, sq;
        Reg::MaskReg e0, e1, eq16, unused;
        Reg::LoadAlign(sv0, sRow + c + 0U);
        Reg::LoadAlign(sv1, sRow + c + 64U);
        Reg::LoadAlign(idv, idRow + c);
        Reg::Compares<int32_t, CMPMODE::EQ>(e0, sv0, tauI32, allI);
        Reg::Compares<int32_t, CMPMODE::EQ>(e1, sv1, tauI32, allI);
        Reg::DeInterleave<uint8_t>(eq16, unused, e0, e1);
        Reg::Squeeze<uint16_t, Reg::GatherMaskMode::STORE_REG>(sq, idv, eq16);
        Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(dstCur, sq, uI);
    }
    Reg::StoreUnAlignPost(dstCur, uI);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Helpers for Merge 3-slice compaction (0..512 split into lo < tailStart and hi >= tailStart).
__simd_callee__ inline void MergeScoreLoChunk(__ubuf__ int32_t* sRow, __ubuf__ uint16_t* idSrc,
                                              __ubuf__ uint8_t* maskLo, __ubuf__ uint8_t* maskHi, uint32_t c,
                                              Reg::RegTensor<int32_t>& thV, uint16_t tailStart, __ubuf__ int32_t*& dstS,
                                              Reg::UnalignRegForStore& uS, Reg::MaskReg& pHiOut)
{
    auto allI = Reg::CreateMask<int32_t>();
    auto allU16 = Reg::CreateMask<uint16_t>();
    Reg::RegTensor<int32_t> sv0;
    Reg::RegTensor<int32_t> sv1;
    Reg::RegTensor<int32_t> sq0;
    Reg::RegTensor<int32_t> sq1;
    Reg::RegTensor<uint16_t> idv;
    Reg::MaskReg m0;
    Reg::MaskReg m1;
    Reg::MaskReg p16;
    Reg::MaskReg ltT;
    Reg::MaskReg geT;
    Reg::MaskReg pLo;
    Reg::MaskReg mLo0;
    Reg::MaskReg mLo1;
    Reg::MaskReg unused;
    Reg::LoadAlign(sv0, sRow + c + 0U);
    Reg::LoadAlign(sv1, sRow + c + 64U);
    Reg::LoadAlign(idv, idSrc + c);
    Reg::Compare<int32_t, CMPMODE::GE>(m0, sv0, thV, allI);
    Reg::Compare<int32_t, CMPMODE::GE>(m1, sv1, thV, allI);
    Reg::DeInterleave<uint8_t>(p16, unused, m0, m1);
    Reg::Compares<uint16_t, CMPMODE::LT>(ltT, idv, tailStart, allU16);
    Reg::Compares<uint16_t, CMPMODE::GE>(geT, idv, tailStart, allU16);
    Reg::And(pLo, p16, ltT, allU16);
    Reg::And(pHiOut, p16, geT, allU16);
    Reg::StoreAlign<uint8_t, Reg::MaskDist::DIST_PACK>(maskLo + (c >> 3U), pLo);
    Reg::StoreAlign<uint8_t, Reg::MaskDist::DIST_PACK>(maskHi + (c >> 3U), pHiOut);
    Reg::Interleave<uint8_t>(mLo0, mLo1, pLo, pLo);
    Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(sq0, sv0, mLo0);
    Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(dstS, sq0, uS);
    Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(sq1, sv1, mLo1);
    Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(dstS, sq1, uS);
}

__simd_callee__ inline void MergeScoreHiChunk(__ubuf__ int32_t* sRow, uint32_t c, Reg::MaskReg& pHi,
                                              __ubuf__ int32_t*& dstS, Reg::UnalignRegForStore& uS)
{
    Reg::RegTensor<int32_t> sv0;
    Reg::RegTensor<int32_t> sv1;
    Reg::RegTensor<int32_t> sq0;
    Reg::RegTensor<int32_t> sq1;
    Reg::MaskReg mHi0;
    Reg::MaskReg mHi1;
    Reg::Interleave<uint8_t>(mHi0, mHi1, pHi, pHi);
    Reg::LoadAlign(sv0, sRow + c + 0U);
    Reg::LoadAlign(sv1, sRow + c + 64U);
    Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(sq0, sv0, mHi0);
    Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(dstS, sq0, uS);
    Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(sq1, sv1, mHi1);
    Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(dstS, sq1, uS);
}

__simd_callee__ inline void MergeIdLoChunk(__ubuf__ int32_t* sRow, __ubuf__ uint16_t* idSrc, uint32_t c,
                                           Reg::RegTensor<int32_t>& thV, uint16_t tailStart, __ubuf__ uint16_t*& dstI,
                                           Reg::UnalignRegForStore& uI, Reg::MaskReg& pHiOut)
{
    auto allI = Reg::CreateMask<int32_t>();
    auto allU16 = Reg::CreateMask<uint16_t>();
    Reg::RegTensor<int32_t> sv0;
    Reg::RegTensor<int32_t> sv1;
    Reg::RegTensor<uint16_t> idv;
    Reg::RegTensor<uint16_t> sqI;
    Reg::MaskReg m0;
    Reg::MaskReg m1;
    Reg::MaskReg p16;
    Reg::MaskReg ltT;
    Reg::MaskReg geT;
    Reg::MaskReg pLo;
    Reg::MaskReg unused;
    Reg::LoadAlign(sv0, sRow + c + 0U);
    Reg::LoadAlign(sv1, sRow + c + 64U);
    Reg::LoadAlign(idv, idSrc + c);
    Reg::Compare<int32_t, CMPMODE::GE>(m0, sv0, thV, allI);
    Reg::Compare<int32_t, CMPMODE::GE>(m1, sv1, thV, allI);
    Reg::DeInterleave<uint8_t>(p16, unused, m0, m1);
    Reg::Compares<uint16_t, CMPMODE::LT>(ltT, idv, tailStart, allU16);
    Reg::Compares<uint16_t, CMPMODE::GE>(geT, idv, tailStart, allU16);
    Reg::And(pLo, p16, ltT, allU16);
    Reg::And(pHiOut, p16, geT, allU16);
    Reg::Squeeze<uint16_t, Reg::GatherMaskMode::STORE_REG>(sqI, idv, pLo);
    Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(dstI, sqI, uI);
}

__simd_callee__ inline void MergeIdHiChunk(__ubuf__ uint16_t* idSrc, uint32_t c, Reg::MaskReg& pHi,
                                           __ubuf__ uint16_t*& dstI, Reg::UnalignRegForStore& uI)
{
    Reg::RegTensor<uint16_t> idv;
    Reg::RegTensor<uint16_t> sqI;
    Reg::LoadAlign(idv, idSrc + c);
    Reg::Squeeze<uint16_t, Reg::GatherMaskMode::STORE_REG>(sqI, idv, pHi);
    Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(dstI, sqI, uI);
}

// Batched Compaction with multi-row maskBuf (2 LocalMemBars/batch vs 16!) + fused 3-slice Merge!
__simd_vf__ inline void CompactGePairsBatchVF(__ubuf__ int32_t* sBase, __ubuf__ uint16_t* idBase,
                                              __ubuf__ int32_t* dstScoreBase, __ubuf__ uint16_t* dstIdBase,
                                              __ubuf__ uint8_t* maskBuf, __ubuf__ int32_t* threshStride8,
                                              uint32_t batchAndFlags, uint32_t stridesAndTail, uint32_t colsLo,
                                              uint32_t colsHi)
{
    auto allI = Reg::CreateMask<int32_t>();
    const uint32_t batchCnt = batchAndFlags & 0xFFU;
    const uint32_t actMask0 = (batchAndFlags >> 8U) & 0xFFU;
    const uint32_t isMerge = (batchAndFlags >> 16U) & 1U;
    const uint32_t stride = stridesAndTail & 0xFFFFU;
    const uint16_t tailStart = static_cast<uint16_t>(stridesAndTail >> 16U);

    // Pass 1: Score compaction + per-row mask save for ALL active rows!
    {
        uint32_t actMask = actMask0;
        uint32_t cPack = colsLo;
        __ubuf__ int32_t* sRow = sBase;
        __ubuf__ uint16_t* idSrc = idBase;
        __ubuf__ int32_t* dstSBase = dstScoreBase;
        __ubuf__ int32_t* thPtr = threshStride8;
        __ubuf__ uint8_t* rowMask = maskBuf;

        for (uint32_t b = 0U; b < batchCnt; ++b) {
            if (b == 4U) {
                cPack = colsHi;
            }
            const uint32_t cols128 = (cPack & 0xFFU) << 7U;
            cPack >>= 8U;

            if ((actMask & 1U) != 0U) {
                __ubuf__ int32_t* dstS = dstSBase;
                Reg::RegTensor<int32_t> thV;
                Reg::LoadAlign<int32_t, Reg::LoadDist::DIST_BRC_B32>(thV, thPtr);
                Reg::UnalignRegForStore uS;
                Reg::ClearSpr<SpecialPurposeReg::AR>();

                if (isMerge == 0U) {
                    for (uint32_t c = 0U; c < cols128; c += 128U) {
                        Reg::RegTensor<int32_t> sv0;
                        Reg::RegTensor<int32_t> sv1;
                        Reg::RegTensor<int32_t> sq0;
                        Reg::RegTensor<int32_t> sq1;
                        Reg::MaskReg m0;
                        Reg::MaskReg m1;
                        Reg::MaskReg p16;
                        Reg::MaskReg unused;
                        Reg::LoadAlign(sv0, sRow + c + 0U);
                        Reg::LoadAlign(sv1, sRow + c + 64U);
                        Reg::Compare<int32_t, CMPMODE::GE>(m0, sv0, thV, allI);
                        Reg::Compare<int32_t, CMPMODE::GE>(m1, sv1, thV, allI);
                        Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(sq0, sv0, m0);
                        Reg::DeInterleave<uint8_t>(p16, unused, m0, m1);
                        Reg::StoreAlign<uint8_t, Reg::MaskDist::DIST_PACK>(rowMask + (c >> 3U), p16);
                        Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(dstS, sq0, uS);
                        Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(sq1, sv1, m1);
                        Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(dstS, sq1, uS);
                    }
                } else {
                    __ubuf__ uint8_t* maskLo = rowMask + 0U;
                    __ubuf__ uint8_t* maskHi = rowMask + 64U;
                    __ubuf__ uint8_t* maskSurv = rowMask + 128U;
                    Reg::MaskReg pHi0;
                    Reg::MaskReg pHi1;
                    Reg::MaskReg pHi2;
                    Reg::MaskReg pHi3;
                    MergeScoreLoChunk(sRow, idSrc, maskLo, maskHi, 0U, thV, tailStart, dstS, uS, pHi0);
                    MergeScoreLoChunk(sRow, idSrc, maskLo, maskHi, 128U, thV, tailStart, dstS, uS, pHi1);
                    MergeScoreLoChunk(sRow, idSrc, maskLo, maskHi, 256U, thV, tailStart, dstS, uS, pHi2);
                    MergeScoreLoChunk(sRow, idSrc, maskLo, maskHi, 384U, thV, tailStart, dstS, uS, pHi3);

                    for (uint32_t c = kTopK; c < cols128; c += 128U) {
                        Reg::RegTensor<int32_t> sv0;
                        Reg::RegTensor<int32_t> sv1;
                        Reg::RegTensor<int32_t> sq0;
                        Reg::RegTensor<int32_t> sq1;
                        Reg::MaskReg m0;
                        Reg::MaskReg m1;
                        Reg::MaskReg p16;
                        Reg::MaskReg unused;
                        Reg::LoadAlign(sv0, sRow + c + 0U);
                        Reg::LoadAlign(sv1, sRow + c + 64U);
                        Reg::Compare<int32_t, CMPMODE::GE>(m0, sv0, thV, allI);
                        Reg::Compare<int32_t, CMPMODE::GE>(m1, sv1, thV, allI);
                        Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(sq0, sv0, m0);
                        Reg::DeInterleave<uint8_t>(p16, unused, m0, m1);
                        Reg::StoreAlign<uint8_t, Reg::MaskDist::DIST_PACK>(maskSurv + ((c - kTopK) >> 3U), p16);
                        Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(dstS, sq0, uS);
                        Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(sq1, sv1, m1);
                        Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(dstS, sq1, uS);
                    }
                    MergeScoreHiChunk(sRow, 0U, pHi0, dstS, uS);
                    MergeScoreHiChunk(sRow, 128U, pHi1, dstS, uS);
                    MergeScoreHiChunk(sRow, 256U, pHi2, dstS, uS);
                    MergeScoreHiChunk(sRow, 384U, pHi3, dstS, uS);
                }
                Reg::StoreUnAlignPost(dstS, uS);
            }
            actMask >>= 1U;
            sRow += stride;
            if (isMerge != 0U) {
                idSrc += stride;
            }
            dstSBase += kTopK;
            thPtr += 8U;
            rowMask += kBatchMaskRowBytes;
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    // Pass 2: ID compaction for ALL active rows from saved masks (ZERO compares!)
    {
        uint32_t actMask = actMask0;
        uint32_t cPack = colsLo;
        __ubuf__ uint16_t* idSrc = idBase;
        __ubuf__ uint16_t* dstIBase = dstIdBase;
        __ubuf__ uint8_t* rowMask = maskBuf;

        for (uint32_t b = 0U; b < batchCnt; ++b) {
            if (b == 4U) {
                cPack = colsHi;
            }
            const uint32_t cols128 = (cPack & 0xFFU) << 7U;
            cPack >>= 8U;

            if ((actMask & 1U) != 0U) {
                __ubuf__ uint16_t* dstI = dstIBase;
                __ubuf__ uint32_t* rowMaskU32 = reinterpret_cast<__ubuf__ uint32_t*>(rowMask);
                Reg::UnalignRegForStore uI;
                Reg::ClearSpr<SpecialPurposeReg::AR>();

                if (isMerge == 0U) {
                    Reg::RegTensor<uint16_t> idCur;
                    Reg::RegTensor<uint16_t> sqI;
                    Reg::MaskReg pCur;
                    Reg::LoadAlign<uint32_t, Reg::MaskDist::DIST_US>(pCur, rowMaskU32 + 0U);
                    Reg::LoadAlign(idCur, idSrc + 0U);
                    for (uint32_t c = 0U; c + 128U < cols128; c += 128U) {
                        Reg::Squeeze<uint16_t, Reg::GatherMaskMode::STORE_REG>(sqI, idCur, pCur);
                        Reg::LoadAlign<uint32_t, Reg::MaskDist::DIST_US>(pCur, rowMaskU32 + ((c + 128U) >> 5U));
                        Reg::LoadAlign(idCur, idSrc + c + 128U);
                        Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(dstI, sqI, uI);
                    }
                    Reg::Squeeze<uint16_t, Reg::GatherMaskMode::STORE_REG>(sqI, idCur, pCur);
                    Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(dstI, sqI, uI);
                } else {
                    __ubuf__ uint32_t* maskLoU32 = rowMaskU32 + 0U;
                    __ubuf__ uint32_t* maskHiU32 = rowMaskU32 + 16U;
                    __ubuf__ uint32_t* maskSurvU32 = rowMaskU32 + 32U;
                    for (uint32_t c = 0U; c < kTopK; c += 128U) {
                        Reg::RegTensor<uint16_t> idv;
                        Reg::RegTensor<uint16_t> sqI;
                        Reg::MaskReg pLo;
                        Reg::LoadAlign<uint32_t, Reg::MaskDist::DIST_US>(pLo, maskLoU32 + (c >> 5U));
                        Reg::LoadAlign(idv, idSrc + c);
                        Reg::Squeeze<uint16_t, Reg::GatherMaskMode::STORE_REG>(sqI, idv, pLo);
                        Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(dstI, sqI, uI);
                    }
                    for (uint32_t c = kTopK; c < cols128; c += 128U) {
                        Reg::RegTensor<uint16_t> idv;
                        Reg::RegTensor<uint16_t> sqI;
                        Reg::MaskReg p16;
                        Reg::LoadAlign<uint32_t, Reg::MaskDist::DIST_US>(p16, maskSurvU32 + ((c - kTopK) >> 5U));
                        Reg::LoadAlign(idv, idSrc + c);
                        Reg::Squeeze<uint16_t, Reg::GatherMaskMode::STORE_REG>(sqI, idv, p16);
                        Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(dstI, sqI, uI);
                    }
                    for (uint32_t c = 0U; c < kTopK; c += 128U) {
                        Reg::RegTensor<uint16_t> idv;
                        Reg::RegTensor<uint16_t> sqI;
                        Reg::MaskReg pHi;
                        Reg::LoadAlign<uint32_t, Reg::MaskDist::DIST_US>(pHi, maskHiU32 + (c >> 5U));
                        Reg::LoadAlign(idv, idSrc + c);
                        Reg::Squeeze<uint16_t, Reg::GatherMaskMode::STORE_REG>(sqI, idv, pHi);
                        Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(dstI, sqI, uI);
                    }
                }
                Reg::StoreUnAlignPost(dstI, uI);
            }
            actMask >>= 1U;
            if (isMerge != 0U) {
                idSrc += stride;
            }
            dstIBase += kTopK;
            rowMask += kBatchMaskRowBytes;
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Batched ID-Only Compaction (Final Merge uses 4 MaskRegs pHi0..3 -> ZERO sRow reload on tail pass!).
__simd_vf__ inline void CompactIdOnlyBatchVF(__ubuf__ int32_t* sBase, __ubuf__ uint16_t* idBase,
                                             __ubuf__ uint16_t* dstIdBase, __ubuf__ int32_t* threshStride8,
                                             uint32_t batchAndFlags, uint32_t stridesAndTail, uint32_t colsLo,
                                             uint32_t colsHi)
{
    auto allI = Reg::CreateMask<int32_t>();
    const uint32_t batchCnt = batchAndFlags & 0xFFU;
    uint32_t actMask = (batchAndFlags >> 8U) & 0xFFU;
    const uint32_t isMerge = (batchAndFlags >> 16U) & 1U;
    const uint32_t stride = stridesAndTail & 0xFFFFU;
    const uint16_t tailStart = static_cast<uint16_t>(stridesAndTail >> 16U);

    uint32_t cPack = colsLo;
    __ubuf__ int32_t* sRow = sBase;
    __ubuf__ uint16_t* idSrc = idBase;
    __ubuf__ uint16_t* dstIBase = dstIdBase;
    __ubuf__ int32_t* thPtr = threshStride8;

    for (uint32_t b = 0U; b < batchCnt; ++b) {
        if (b == 4U) {
            cPack = colsHi;
        }
        const uint32_t cols128 = (cPack & 0xFFU) << 7U;
        cPack >>= 8U;

        if ((actMask & 1U) != 0U) {
            __ubuf__ uint16_t* dstI = dstIBase;
            Reg::RegTensor<int32_t> thV;
            Reg::LoadAlign<int32_t, Reg::LoadDist::DIST_BRC_B32>(thV, thPtr);

            Reg::UnalignRegForStore uI;
            Reg::ClearSpr<SpecialPurposeReg::AR>();
            if (isMerge == 0U) {
                for (uint32_t c = 0U; c < cols128; c += 128U) {
                    Reg::RegTensor<int32_t> sv0;
                    Reg::RegTensor<int32_t> sv1;
                    Reg::RegTensor<uint16_t> idv;
                    Reg::RegTensor<uint16_t> sqI;
                    Reg::MaskReg m0;
                    Reg::MaskReg m1;
                    Reg::MaskReg p16;
                    Reg::MaskReg unused;
                    Reg::LoadAlign(sv0, sRow + c + 0U);
                    Reg::LoadAlign(sv1, sRow + c + 64U);
                    Reg::LoadAlign(idv, idSrc + c);
                    Reg::Compare<int32_t, CMPMODE::GE>(m0, sv0, thV, allI);
                    Reg::Compare<int32_t, CMPMODE::GE>(m1, sv1, thV, allI);
                    Reg::DeInterleave<uint8_t>(p16, unused, m0, m1);
                    Reg::Squeeze<uint16_t, Reg::GatherMaskMode::STORE_REG>(sqI, idv, p16);
                    Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(dstI, sqI, uI);
                }
            } else {
                Reg::MaskReg pHi0;
                Reg::MaskReg pHi1;
                Reg::MaskReg pHi2;
                Reg::MaskReg pHi3;
                MergeIdLoChunk(sRow, idSrc, 0U, thV, tailStart, dstI, uI, pHi0);
                MergeIdLoChunk(sRow, idSrc, 128U, thV, tailStart, dstI, uI, pHi1);
                MergeIdLoChunk(sRow, idSrc, 256U, thV, tailStart, dstI, uI, pHi2);
                MergeIdLoChunk(sRow, idSrc, 384U, thV, tailStart, dstI, uI, pHi3);

                for (uint32_t c = kTopK; c < cols128; c += 128U) {
                    Reg::RegTensor<int32_t> sv0;
                    Reg::RegTensor<int32_t> sv1;
                    Reg::RegTensor<uint16_t> idv;
                    Reg::RegTensor<uint16_t> sqI;
                    Reg::MaskReg m0;
                    Reg::MaskReg m1;
                    Reg::MaskReg p16;
                    Reg::MaskReg unused;
                    Reg::LoadAlign(sv0, sRow + c + 0U);
                    Reg::LoadAlign(sv1, sRow + c + 64U);
                    Reg::LoadAlign(idv, idSrc + c);
                    Reg::Compare<int32_t, CMPMODE::GE>(m0, sv0, thV, allI);
                    Reg::Compare<int32_t, CMPMODE::GE>(m1, sv1, thV, allI);
                    Reg::DeInterleave<uint8_t>(p16, unused, m0, m1);
                    Reg::Squeeze<uint16_t, Reg::GatherMaskMode::STORE_REG>(sqI, idv, p16);
                    Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(dstI, sqI, uI);
                }
                MergeIdHiChunk(idSrc, 0U, pHi0, dstI, uI);
                MergeIdHiChunk(idSrc, 128U, pHi1, dstI, uI);
                MergeIdHiChunk(idSrc, 256U, pHi2, dstI, uI);
                MergeIdHiChunk(idSrc, 384U, pHi3, dstI, uI);
            }
            Reg::StoreUnAlignPost(dstI, uI);
        }
        actMask >>= 1U;
        sRow += stride;
        if (isMerge != 0U) {
            idSrc += stride;
        }
        dstIBase += kTopK;
        thPtr += 8U;
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Cold single-row tie compaction by exact GROUP ID.
__simd_vf__ inline void CompactTieRowVF(__ubuf__ int32_t* sRow, __ubuf__ uint16_t* idSrc, __ubuf__ int32_t* dstScore,
                                        __ubuf__ uint16_t* dstId, __ubuf__ uint8_t* maskTmp, int32_t tauI32,
                                        uint32_t cutAndTail, uint32_t colsAndFlags)
{
    auto allI = Reg::CreateMask<int32_t>();
    auto allU16 = Reg::CreateMask<uint16_t>();
    const uint16_t cutoffId = static_cast<uint16_t>(cutAndTail & 0xFFFFU);
    const uint16_t tailStart = static_cast<uint16_t>(cutAndTail >> 16U);
    const uint32_t cols128 = colsAndFlags & 0xFFFFU;
    const uint32_t isMerge = (colsAndFlags >> 16U) & 1U;
    const uint32_t writeScore = (colsAndFlags >> 17U) & 1U;
    __ubuf__ uint32_t* maskU32 = reinterpret_cast<__ubuf__ uint32_t*>(maskTmp);

    for (uint32_t c = 0U; c < cols128; c += 128U) {
        Reg::RegTensor<int32_t> sv0, sv1;
        Reg::RegTensor<uint16_t> idv;
        Reg::MaskReg g0, g1, e0, e1, gt16, eq16, leId, eqTk, tk16, unused;
        Reg::LoadAlign(sv0, sRow + c + 0U);
        Reg::LoadAlign(sv1, sRow + c + 64U);
        Reg::LoadAlign(idv, idSrc + c);
        Reg::Compares<int32_t, CMPMODE::GT>(g0, sv0, tauI32, allI);
        Reg::Compares<int32_t, CMPMODE::GT>(g1, sv1, tauI32, allI);
        Reg::DeInterleave<uint8_t>(gt16, unused, g0, g1);
        Reg::Compares<int32_t, CMPMODE::EQ>(e0, sv0, tauI32, allI);
        Reg::Compares<int32_t, CMPMODE::EQ>(e1, sv1, tauI32, allI);
        Reg::DeInterleave<uint8_t>(eq16, unused, e0, e1);
        Reg::Compares<uint16_t, CMPMODE::LE>(leId, idv, cutoffId, allU16);
        Reg::And(eqTk, eq16, leId, allU16);
        Reg::Or(tk16, gt16, eqTk, allU16);
        Reg::StoreAlign<uint8_t, Reg::MaskDist::DIST_PACK>(maskTmp + (c >> 3U), tk16);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    if (writeScore != 0U) {
        Reg::UnalignRegForStore uS;
        Reg::ClearSpr<SpecialPurposeReg::AR>();
        __ubuf__ int32_t* dS = dstScore;
        if (isMerge == 0U) {
            for (uint32_t c = 0U; c < cols128; c += 128U) {
                Reg::RegTensor<int32_t> sv0, sv1, sq0, sq1;
                Reg::MaskReg p16, m0, m1;
                Reg::LoadAlign<uint32_t, Reg::MaskDist::DIST_US>(p16, maskU32 + (c >> 5U));
                Reg::Interleave<uint8_t>(m0, m1, p16, p16);
                Reg::LoadAlign(sv0, sRow + c + 0U);
                Reg::LoadAlign(sv1, sRow + c + 64U);
                Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(sq0, sv0, m0);
                Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(dS, sq0, uS);
                Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(sq1, sv1, m1);
                Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(dS, sq1, uS);
            }
        } else {
            for (uint32_t c = 0U; c < kTopK; c += 128U) {
                Reg::RegTensor<uint16_t> idv;
                Reg::RegTensor<int32_t> sv0, sv1, sq0, sq1;
                Reg::MaskReg p16, ltT, tk16, m0, m1;
                Reg::LoadAlign<uint32_t, Reg::MaskDist::DIST_US>(p16, maskU32 + (c >> 5U));
                Reg::LoadAlign(idv, idSrc + c);
                Reg::Compares<uint16_t, CMPMODE::LT>(ltT, idv, tailStart, allU16);
                Reg::And(tk16, p16, ltT, allU16);
                Reg::Interleave<uint8_t>(m0, m1, tk16, tk16);
                Reg::LoadAlign(sv0, sRow + c + 0U);
                Reg::LoadAlign(sv1, sRow + c + 64U);
                Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(sq0, sv0, m0);
                Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(dS, sq0, uS);
                Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(sq1, sv1, m1);
                Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(dS, sq1, uS);
            }
            for (uint32_t c = kTopK; c < cols128; c += 128U) {
                Reg::RegTensor<int32_t> sv0, sv1, sq0, sq1;
                Reg::MaskReg p16, m0, m1;
                Reg::LoadAlign<uint32_t, Reg::MaskDist::DIST_US>(p16, maskU32 + (c >> 5U));
                Reg::Interleave<uint8_t>(m0, m1, p16, p16);
                Reg::LoadAlign(sv0, sRow + c + 0U);
                Reg::LoadAlign(sv1, sRow + c + 64U);
                Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(sq0, sv0, m0);
                Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(dS, sq0, uS);
                Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(sq1, sv1, m1);
                Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(dS, sq1, uS);
            }
            for (uint32_t c = 0U; c < kTopK; c += 128U) {
                Reg::RegTensor<uint16_t> idv;
                Reg::RegTensor<int32_t> sv0, sv1, sq0, sq1;
                Reg::MaskReg p16, geT, tk16, m0, m1;
                Reg::LoadAlign<uint32_t, Reg::MaskDist::DIST_US>(p16, maskU32 + (c >> 5U));
                Reg::LoadAlign(idv, idSrc + c);
                Reg::Compares<uint16_t, CMPMODE::GE>(geT, idv, tailStart, allU16);
                Reg::And(tk16, p16, geT, allU16);
                Reg::Interleave<uint8_t>(m0, m1, tk16, tk16);
                Reg::LoadAlign(sv0, sRow + c + 0U);
                Reg::LoadAlign(sv1, sRow + c + 64U);
                Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(sq0, sv0, m0);
                Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(dS, sq0, uS);
                Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(sq1, sv1, m1);
                Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(dS, sq1, uS);
            }
        }
        Reg::StoreUnAlignPost(dS, uS);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }

    {
        Reg::UnalignRegForStore uI;
        Reg::ClearSpr<SpecialPurposeReg::AR>();
        __ubuf__ uint16_t* dI = dstId;
        if (isMerge == 0U) {
            for (uint32_t c = 0U; c < cols128; c += 128U) {
                Reg::RegTensor<uint16_t> idv, sqI;
                Reg::MaskReg p16;
                Reg::LoadAlign<uint32_t, Reg::MaskDist::DIST_US>(p16, maskU32 + (c >> 5U));
                Reg::LoadAlign(idv, idSrc + c);
                Reg::Squeeze<uint16_t, Reg::GatherMaskMode::STORE_REG>(sqI, idv, p16);
                Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(dI, sqI, uI);
            }
        } else {
            for (uint32_t c = 0U; c < kTopK; c += 128U) {
                Reg::RegTensor<uint16_t> idv, sqI;
                Reg::MaskReg p16, ltT, tk16;
                Reg::LoadAlign<uint32_t, Reg::MaskDist::DIST_US>(p16, maskU32 + (c >> 5U));
                Reg::LoadAlign(idv, idSrc + c);
                Reg::Compares<uint16_t, CMPMODE::LT>(ltT, idv, tailStart, allU16);
                Reg::And(tk16, p16, ltT, allU16);
                Reg::Squeeze<uint16_t, Reg::GatherMaskMode::STORE_REG>(sqI, idv, tk16);
                Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(dI, sqI, uI);
            }
            for (uint32_t c = kTopK; c < cols128; c += 128U) {
                Reg::RegTensor<uint16_t> idv, sqI;
                Reg::MaskReg p16;
                Reg::LoadAlign<uint32_t, Reg::MaskDist::DIST_US>(p16, maskU32 + (c >> 5U));
                Reg::LoadAlign(idv, idSrc + c);
                Reg::Squeeze<uint16_t, Reg::GatherMaskMode::STORE_REG>(sqI, idv, p16);
                Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(dI, sqI, uI);
            }
            for (uint32_t c = 0U; c < kTopK; c += 128U) {
                Reg::RegTensor<uint16_t> idv, sqI;
                Reg::MaskReg p16, geT, tk16;
                Reg::LoadAlign<uint32_t, Reg::MaskDist::DIST_US>(p16, maskU32 + (c >> 5U));
                Reg::LoadAlign(idv, idSrc + c);
                Reg::Compares<uint16_t, CMPMODE::GE>(geT, idv, tailStart, allU16);
                Reg::And(tk16, p16, geT, allU16);
                Reg::Squeeze<uint16_t, Reg::GatherMaskMode::STORE_REG>(sqI, idv, tk16);
                Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(dI, sqI, uI);
            }
        }
        Reg::StoreUnAlignPost(dI, uI);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }
}

__simd_vf__ inline void FillPrefixCompactVF(__ubuf__ uint16_t* dstU16, uint32_t complete)
{
    auto allU16 = Reg::CreateMask<uint16_t>();
    Reg::RegTensor<uint16_t> padV, compV;
    Reg::Duplicate(padV, uint16_t(0xFFFFU), allU16);
    Reg::Duplicate(compV, static_cast<uint16_t>(complete), allU16);
    Reg::RegTensor<int16_t> base16, step16;
    Reg::Arange(base16, int16_t(0));
    Reg::Duplicate(step16, int16_t(128), allU16);
    for (uint32_t c = 0U; c < kTopK; c += 128U) {
        auto& u = reinterpret_cast<Reg::RegTensor<uint16_t>&>(base16);
        Reg::MaskReg lt;
        Reg::RegTensor<uint16_t> out;
        Reg::Compare<uint16_t, CMPMODE::LT>(lt, u, compV, allU16);
        Reg::Select<uint16_t>(out, u, padV, lt);
        Reg::StoreAlign(dstU16 + c, out, allU16);
        Reg::Add(base16, base16, step16, allU16);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void ZeroU32VF(__ubuf__ uint32_t* dstU32, uint32_t words64)
{
    auto allU = Reg::CreateMask<uint32_t>();
    Reg::RegTensor<uint32_t> z;
    Reg::Duplicate(z, uint32_t(0), allU);
    for (uint32_t c = 0U; c < words64; c += 64U) {
        Reg::StoreAlign(dstU32 + c, z, allU);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void FillPrefixBitsVF(__ubuf__ uint8_t* dstBytes, uint32_t complete, uint32_t totalBytes256)
{
    auto all8 = Reg::CreateMask<uint8_t>();
    Reg::RegTensor<uint8_t> zeroV;
    Reg::Duplicate(zeroV, uint8_t(0), all8);
    for (uint32_t off = 0U; off < totalBytes256; off += 256U) {
        Reg::StoreAlign(dstBytes + off, zeroV, all8);
    }
    uint32_t rem = complete;
    auto m0 = Reg::UpdateMask<uint8_t>(rem);
    auto m1 = Reg::UpdateMask<uint8_t>(rem);
    Reg::StoreAlign<uint8_t>(dstBytes, m0);
    Reg::StoreAlign<uint8_t>(dstBytes + 32U, m1);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// ======================= V15 Long-Context Streaming Engine =======================

struct LongStreamEngine {
    QsaIndexTopKPrefillTilingData plan;
    uint32_t liveRows;
    uint32_t words;
    uint32_t curRowBase;
    uint32_t curTailStart;
    uint32_t predHi;
    uint64_t writtenGmMask;
    bool pendingSelectMte3;

    GlobalTensor<half> qGm, kGm;
    GlobalTensor<int32_t> validGm;
    __gm__ uint16_t* out16GmPtr;
    __gm__ int32_t* out32GmPtr;

    LocalTensor<half> aL1, bL1Lo;
    LocalTensor<half> l0A, l0B, l0C;
    LocalTensor<uint32_t> workU32;

    __cbuf__ float* topScoreL1Ptr;
    __cbuf__ uint16_t* topIdL1Ptr;
    __cbuf__ float* sP0L1Ptr;
    __cbuf__ float* sPanelL1Ptr;
    __cbuf__ float* survScoreL1Ptr;
    __cbuf__ uint16_t* survIdL1Ptr;

    __ubuf__ float* bigF32Ptr;
    __ubuf__ int32_t* bigI32Ptr;
    __ubuf__ half* bigHalfPtr;
    __ubuf__ uint16_t* bigU16Ptr;
    __ubuf__ uint32_t* auxU32Ptr;
    __ubuf__ uint16_t* auxU16Ptr;
    __ubuf__ uint32_t* workU32Ptr;
    __ubuf__ int32_t* compUbPtr;
    __ubuf__ int32_t* tauUbPtr;

    uint32_t compArr[kQBlock];
    int32_t tauFilterArr[kQBlock];
    uint16_t survBufCnt[kQBlock];
    uint16_t survTrueCnt[kQBlock];

    __aicore__ inline void Init(GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR countsAddr, GM_ADDR outputAddr,
                                const QsaIndexTopKPrefillTilingData& tilingPlan, uint32_t live)
    {
        plan = tilingPlan;
        liveRows = live;
        words = plan.groups / 32U;
        curRowBase = 0U;
        curTailStart = kTopK;
        predHi = 0x41U;
        writtenGmMask = 0ULL;
        pendingSelectMte3 = false;

        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qAddr), static_cast<uint64_t>(plan.rows) * kHeads * kK);
        kGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(kAddr), static_cast<uint64_t>(plan.groups) * kK);
        validGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(countsAddr), plan.rows);
        out16GmPtr = reinterpret_cast<__gm__ uint16_t*>(outputAddr);
        out32GmPtr = reinterpret_cast<__gm__ int32_t*>(outputAddr);

        LocalMemAllocator<Hardware::L1> l1;
        LocalMemAllocator<Hardware::L0A> l0a;
        LocalMemAllocator<Hardware::L0B> l0b;
        LocalMemAllocator<Hardware::L0C> l0c;
        LocalMemAllocator<Hardware::UB> ub;

        aL1 = l1.Alloc<TPosition::A1, half, 2U * kATileElems>();
        bL1Lo = l1.Alloc<TPosition::B1, half, 2U * kBTileElems>();
        auto topIdL1 = l1.Alloc<TPosition::A1, uint16_t, kQBlock * kTopK>();
        auto topScoreL1 = l1.Alloc<TPosition::A1, float, kQBlock * kTopK>();
        auto unionL1 = l1.Alloc<TPosition::A1, float, kUnionL1ElemsF32>();
        auto survIdL1 = l1.Alloc<TPosition::A1, uint16_t, kQBlock * kSurvCap>();

        topIdL1Ptr = reinterpret_cast<__cbuf__ uint16_t*>(topIdL1.GetPhyAddr());
        topScoreL1Ptr = reinterpret_cast<__cbuf__ float*>(topScoreL1.GetPhyAddr());
        sP0L1Ptr = reinterpret_cast<__cbuf__ float*>(unionL1.GetPhyAddr());
        sPanelL1Ptr = sP0L1Ptr;
        survScoreL1Ptr = sP0L1Ptr + kSurvScoreUnionOffF32;
        survIdL1Ptr = reinterpret_cast<__cbuf__ uint16_t*>(survIdL1.GetPhyAddr());

        l0A = l0a.Alloc<TPosition::A2, half, 2U * kATileElems>();
        l0B = l0b.Alloc<TPosition::B2, half, 2U * kBTileElems>();
        l0C = l0c.Alloc<TPosition::CO1, half, 2U * kCTileElems>();

        auto bigF32 = ub.Alloc<float>(kBigBufF32);
        auto auxU32 = ub.Alloc<uint32_t>(kAuxBufU32);
        workU32 = ub.Alloc<uint32_t>(kWorkBufU32);

        bigF32Ptr = reinterpret_cast<__ubuf__ float*>(bigF32.GetPhyAddr());
        bigI32Ptr = reinterpret_cast<__ubuf__ int32_t*>(bigF32.GetPhyAddr());
        bigHalfPtr = reinterpret_cast<__ubuf__ half*>(bigF32.GetPhyAddr());
        bigU16Ptr = reinterpret_cast<__ubuf__ uint16_t*>(bigF32.GetPhyAddr());
        auxU32Ptr = reinterpret_cast<__ubuf__ uint32_t*>(auxU32.GetPhyAddr());
        auxU16Ptr = reinterpret_cast<__ubuf__ uint16_t*>(auxU32.GetPhyAddr());
        workU32Ptr = reinterpret_cast<__ubuf__ uint32_t*>(workU32.GetPhyAddr());
        compUbPtr = reinterpret_cast<__ubuf__ int32_t*>(workU32Ptr + kCompUbOffI32);
        tauUbPtr = reinterpret_cast<__ubuf__ int32_t*>(workU32Ptr + kTauUbOffI32);

        set_loop3_para(1ULL);
        PipeBarrier<PIPE_FIX>();
    }

    __aicore__ inline void DrainSelectMte3(bool syncMte1)
    {
        if (pendingSelectMte3) {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
            pendingSelectMte3 = false;
        }
        if (syncMte1)
            Fence7<PIPE_MTE3, PIPE_MTE1>();
    }

    __aicore__ inline void LoadBlockToL0A(uint32_t rowBase, uint32_t rows0, uint32_t rows1)
    {
        Fence7<PIPE_M, PIPE_MTE1>();
        Fence7<PIPE_MTE1, PIPE_MTE2>();
        if (rows0 > 0U)
            PrefetchANz(aL1[0U], qGm, rowBase * kHeads, rows0 * kHeads);
        if (rows1 > 0U)
            PrefetchANz(aL1[kATileElems], qGm, (rowBase + kSuperRows) * kHeads, rows1 * kHeads);
        Fence7<PIPE_MTE2, PIPE_MTE1>();
        if (rows0 > 0U)
            LoadAFull(l0A[0U], aL1[0U]);
        if (rows1 > 0U)
            LoadAFull(l0A[kATileElems], aL1[kATileElems]);
        Fence7<PIPE_MTE1, PIPE_M>();
    }

    // ==================== Panel 0 Compute (64 rows -> 512 KiB sP0L1) ====================
    __attribute__((noinline)) __aicore__ void ComputePanel0SubPair(uint32_t rows0, uint32_t rows1, uint32_t maxComp0,
                                                                   uint32_t maxComp1, uint32_t tailStart)
    {
        const uint32_t maxPair = (maxComp0 > maxComp1) ? maxComp0 : maxComp1;
        uint32_t stripG[16];
        uint32_t stripCol[16];
        uint32_t nStrips = 0U;
        for (uint32_t nt = 0U; nt < 4U; ++nt) {
            const uint32_t g = nt * kNT;
            if (g < maxPair) {
                stripG[nStrips] = g;
                stripCol[nStrips] = nt * kNT;
                ++nStrips;
            }
        }
        if (maxPair > tailStart) {
            const uint32_t tailStrips = (maxPair - tailStart + kNT - 1U) / kNT;
            for (uint32_t nt = 0U; nt < tailStrips && nt < 12U; ++nt) {
                stripG[nStrips] = tailStart + nt * kNT;
                stripCol[nStrips] = kTopK + nt * kNT;
                ++nStrips;
            }
        }
        if (nStrips == 0U)
            return;

        const uint16_t dstStrideBlk = static_cast<uint16_t>((kPanel0 - kNT) * sizeof(float) / 32U);
        {
            const uint32_t remG = plan.groups - stripG[0];
            PrefetchBNz(bL1Lo[0U], kGm, stripG[0], (remG < kNT) ? remG : kNT);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        }

        uint32_t tileSeq = 0U;

#pragma clang loop unroll(disable)
        for (uint32_t si = 0U; si < nStrips; ++si) {
            const uint32_t gStart = stripG[si];
            const uint32_t colOff = stripCol[si];
            const uint32_t bSlot = si & 1U;

            if (si + 1U < nStrips) {
                const uint32_t nSlot = bSlot ^ 1U;
                if (si >= 1U) {
                    Wait01<PIPE_MTE1, PIPE_MTE2>(nSlot);
                }
                const uint32_t nG = stripG[si + 1U];
                const uint32_t remG = plan.groups - nG;
                PrefetchBNz(bL1Lo[nSlot * kBTileElems], kGm, nG, (remG < kNT) ? remG : kNT);
                Set01<PIPE_MTE2, PIPE_MTE1>(nSlot);
            }

            Wait01<PIPE_MTE2, PIPE_MTE1>(bSlot);
            if (si >= 2U) {
                Wait23<PIPE_M, PIPE_MTE1>(bSlot);
            }
            LoadBFull(l0B[bSlot * kBTileElems], bL1Lo[bSlot * kBTileElems]);
            Set01<PIPE_MTE1, PIPE_MTE2>(bSlot);
            Set23<PIPE_MTE1, PIPE_M>(bSlot);
            Wait23<PIPE_MTE1, PIPE_M>(bSlot);

#pragma clang loop unroll(disable)
            for (uint32_t sub = 0U; sub < 2U; ++sub) {
                const uint32_t actR = (sub == 0U) ? rows0 : rows1;
                const uint32_t maxC = (sub == 0U) ? maxComp0 : maxComp1;
                if (actR == 0U || gStart >= maxC) {
                    continue;
                }

                const uint32_t cSlot = tileSeq & 1U;
                if (tileSeq >= 2U) {
                    Wait45<PIPE_FIX, PIPE_M>(cSlot);
                }
                mad(reinterpret_cast<__cc__ half*>(l0C[cSlot * kCTileElems].GetPhyAddr()),
                    reinterpret_cast<__ca__ half*>(l0A[sub * kATileElems].GetPhyAddr()),
                    reinterpret_cast<__cb__ half*>(l0B[bSlot * kBTileElems].GetPhyAddr()), 0, kMT, kK, kNT, 0, false,
                    false, true);
                Set45<PIPE_M, PIPE_FIX>(cSlot);

                Wait45<PIPE_M, PIPE_FIX>(cSlot);
                if (tileSeq >= 2U) {
                    Wait01<PIPE_V, PIPE_FIX>(cSlot);
                }
                copy_matrix_cc_to_ub(bigHalfPtr + cSlot * kCTileElems,
                                     reinterpret_cast<__cc__ half*>(l0C[cSlot * kCTileElems].GetPhyAddr()),
                                     kFixGeom128x128, kFixConv128x128);
                Set45<PIPE_FIX, PIPE_M>(cSlot);
                Set01<PIPE_FIX, PIPE_V>(cSlot);

                Wait01<PIPE_FIX, PIPE_V>(cSlot);
                if (tileSeq >= 2U) {
                    Wait23<PIPE_MTE3, PIPE_V>(cSlot);
                }
                __ubuf__ float* redPtr = bigF32Ptr + kRedUbOffF32 + cSlot * kRedElems;
                VF_CALL<ReduceTile32P0VF>(bigHalfPtr + cSlot * kCTileElems, redPtr, actR);
                Set01<PIPE_V, PIPE_FIX>(cSlot);
                Set23<PIPE_V, PIPE_MTE3>(cSlot);

                Wait23<PIPE_V, PIPE_MTE3>(cSlot);
                CopyUbToL1(sP0L1Ptr + sub * kSuperRows * kPanel0 + colOff, redPtr, static_cast<uint16_t>(actR), 16U, 0U,
                           dstStrideBlk);
                Set23<PIPE_MTE3, PIPE_V>(cSlot);
                ++tileSeq;
            }
            Set23<PIPE_M, PIPE_MTE1>(bSlot);
        }

        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        if (nStrips >= 2U) {
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        }
        if (tileSeq >= 1U) {
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        }
        if (tileSeq >= 2U) {
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        }
        Fence7<PIPE_MTE3, PIPE_MTE1>();
    }

    // ==================== Panels p >= 1 Compute: Permanent-L0A + Direct L0C->UB ReLU + 1024-Group ====================
    __attribute__((noinline)) __aicore__ void ComputeStreamPanel(uint32_t panelStart, uint32_t pWidth, uint32_t rows0,
                                                                 uint32_t rows1, uint32_t minComp0, uint32_t maxComp0,
                                                                 uint32_t minComp1, uint32_t maxComp1)
    {
        const uint32_t panelEnd = panelStart + pWidth;
        const uint32_t maxC0 = (maxComp0 < panelEnd) ? maxComp0 : panelEnd;
        const uint32_t maxC1 = (maxComp1 < panelEnd) ? maxComp1 : panelEnd;
        const uint32_t maxPair = (maxC0 > maxC1) ? maxC0 : maxC1;
        if (maxPair <= panelStart) {
            return;
        }
        const uint32_t nStrips = (maxPair - panelStart + kNT - 1U) / kNT;

        const uint16_t dstStrideBlk = static_cast<uint16_t>((kPanel - kNT) * sizeof(float) / 32U);
        __ubuf__ uint8_t* panelMaskU8 = reinterpret_cast<__ubuf__ uint8_t*>(auxU32Ptr + kAuxPanelMaskOffU32);
        {
            const uint32_t remG = plan.groups - panelStart;
            PrefetchBNz(bL1Lo[0U], kGm, panelStart, (remG < kNT) ? remG : kNT);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        }

        uint32_t tileSeq = 0U;

#pragma clang loop unroll(disable)
        for (uint32_t si = 0U; si < nStrips; ++si) {
            const uint32_t gStart = panelStart + si * kNT;
            const uint32_t colOff = si * kNT;
            const uint32_t bSlot = si & 1U;

            if (si + 1U < nStrips) {
                const uint32_t nSlot = bSlot ^ 1U;
                if (si >= 1U) {
                    Wait01<PIPE_MTE1, PIPE_MTE2>(nSlot);
                }
                const uint32_t nG = panelStart + (si + 1U) * kNT;
                const uint32_t remG = plan.groups - nG;
                PrefetchBNz(bL1Lo[nSlot * kBTileElems], kGm, nG, (remG < kNT) ? remG : kNT);
                Set01<PIPE_MTE2, PIPE_MTE1>(nSlot);
            }

            Wait01<PIPE_MTE2, PIPE_MTE1>(bSlot);
            if (si >= 2U) {
                Wait23<PIPE_M, PIPE_MTE1>(bSlot);
            }
            LoadBFull(l0B[bSlot * kBTileElems], bL1Lo[bSlot * kBTileElems]);
            Set01<PIPE_MTE1, PIPE_MTE2>(bSlot);
            Set23<PIPE_MTE1, PIPE_M>(bSlot);
            Wait23<PIPE_MTE1, PIPE_M>(bSlot);

#pragma clang loop unroll(disable)
            for (uint32_t sub = 0U; sub < 2U; ++sub) {
                const uint32_t actR = (sub == 0U) ? rows0 : rows1;
                const uint32_t maxC = (sub == 0U) ? maxC0 : maxC1;
                const uint32_t minC = (sub == 0U) ? minComp0 : minComp1;
                if (actR == 0U || gStart >= maxC) {
                    continue;
                }

                const uint32_t cSlot = tileSeq & 1U;
                const uint32_t rOff = sub * kSuperRows;
                if (tileSeq >= 2U) {
                    Wait45<PIPE_FIX, PIPE_M>(cSlot);
                }
                mad(reinterpret_cast<__cc__ half*>(l0C[cSlot * kCTileElems].GetPhyAddr()),
                    reinterpret_cast<__ca__ half*>(l0A[sub * kATileElems].GetPhyAddr()),
                    reinterpret_cast<__cb__ half*>(l0B[bSlot * kBTileElems].GetPhyAddr()), 0, kMT, kK, kNT, 0, false,
                    false, true);
                Set45<PIPE_M, PIPE_FIX>(cSlot);

                Wait45<PIPE_M, PIPE_FIX>(cSlot);
                if (tileSeq >= 2U) {
                    Wait01<PIPE_V, PIPE_FIX>(cSlot);
                }
                copy_matrix_cc_to_ub(bigHalfPtr + cSlot * kCTileElems,
                                     reinterpret_cast<__cc__ half*>(l0C[cSlot * kCTileElems].GetPhyAddr()),
                                     kFixGeom128x128, kFixConv128x128);
                Set45<PIPE_FIX, PIPE_M>(cSlot);
                Set01<PIPE_FIX, PIPE_V>(cSlot);

                Wait01<PIPE_FIX, PIPE_V>(cSlot);
                if (tileSeq >= 2U) {
                    Wait23<PIPE_MTE3, PIPE_V>(cSlot);
                }
                __ubuf__ float* redPtr = bigF32Ptr + kRedUbOffF32 + cSlot * kRedElems;
                __ubuf__ uint8_t* maskSub = panelMaskU8 + rOff * 128U;
                const uint32_t ntAndAct = si | (actR << 8U);
                if (gStart + kNT <= minC) {
                    VF_CALL<ReduceTile32FilterInteriorVF>(bigHalfPtr + cSlot * kCTileElems, redPtr,
                                                          tauUbPtr + rOff * 8U, maskSub, ntAndAct);
                } else {
                    VF_CALL<ReduceTile32FilterBoundaryVF>(bigHalfPtr + cSlot * kCTileElems, redPtr,
                                                          compUbPtr + rOff * 8U, tauUbPtr + rOff * 8U, maskSub, gStart,
                                                          ntAndAct);
                }
                Set01<PIPE_V, PIPE_FIX>(cSlot);
                Set23<PIPE_V, PIPE_MTE3>(cSlot);

                Wait23<PIPE_V, PIPE_MTE3>(cSlot);
                CopyUbToL1(sPanelL1Ptr + rOff * kPanel + colOff, redPtr, static_cast<uint16_t>(actR), 16U, 0U,
                           dstStrideBlk);
                Set23<PIPE_MTE3, PIPE_V>(cSlot);
                ++tileSeq;
            }
            Set23<PIPE_M, PIPE_MTE1>(bSlot);
        }

        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        if (nStrips >= 2U) {
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        }
        if (tileSeq >= 1U) {
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        }
        if (tileSeq >= 2U) {
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        }
        Fence7<PIPE_MTE3, PIPE_MTE1>();
    }

    // ==================== 3-Way Overlapped MTE1 || MTE3 || VEC FilterPanel (1024 Groups, 0-Hit Skip!) ===============
    __attribute__((noinline)) __aicore__ void FilterRowSubset(const uint8_t* rows, const uint16_t* kPads,
                                                              const uint16_t* hcs, const uint8_t* colsDiv128,
                                                              uint32_t nRows)
    {
        __ubuf__ float* fScoreBase = bigF32Ptr + kFiltScoreOffF32;
        __ubuf__ uint16_t* fIdBase = bigU16Ptr + kFiltIdOffU16;
        __ubuf__ uint32_t* panelMaskU32 = auxU32Ptr + kAuxPanelMaskOffU32;
        __ubuf__ uint16_t* iotaPanelU16 = auxU16Ptr + kAuxIotaPanelOffU16;

        bool prefetched = false;
        bool pendingMte3V = false;

#pragma clang loop unroll(disable)
        for (uint32_t idx = 0U; idx < nRows; idx += kBatch) {
            const uint32_t cnt = (nRows - idx < kBatch) ? (nRows - idx) : kBatch;
            uint32_t rowLo = 0U, rowHi = 0U;
            uint32_t colsLo = 0U, colsHi = 0U;
            bool contiguous = true;
#pragma clang loop unroll(disable)
            for (uint32_t b = 0U; b < cnt; ++b) {
                const uint32_t r = static_cast<uint32_t>(rows[idx + b]);
                const uint32_t cd = static_cast<uint32_t>(colsDiv128[idx + b]);
                if (b > 0U && r != static_cast<uint32_t>(rows[idx]) + b)
                    contiguous = false;
                if (b < 4U) {
                    rowLo |= (r << (b << 3U));
                    colsLo |= (cd << (b << 3U));
                } else {
                    rowHi |= (r << ((b - 4U) << 3U));
                    colsHi |= (cd << ((b - 4U) << 3U));
                }
            }

            if (!prefetched) {
                set_flag(PIPE_V, PIPE_MTE1, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID0);
                if (contiguous) {
                    CopyL1ToUb(bigF32Ptr, sPanelL1Ptr + static_cast<uint32_t>(rows[idx]) * kPanel, 1U,
                               static_cast<uint16_t>(cnt * (kPanel * 4U / 32U)));
                } else {
#pragma clang loop unroll(disable)
                    for (uint32_t b = 0U; b < cnt; ++b) {
                        CopyL1ToUb(bigF32Ptr + b * kPanel, sPanelL1Ptr + static_cast<uint32_t>(rows[idx + b]) * kPanel,
                                   1U, static_cast<uint16_t>(kPanel * 4U / 32U));
                    }
                }
                set_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);
            }
            wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);
            if (pendingMte3V) {
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
                pendingMte3V = false;
            }

            // 1) Squeeze scores from precomputed panelMask + 16x -1.0f tail!
            VF_CALL<FilterScoreFromMaskBatchVF>(bigF32Ptr, panelMaskU32, fScoreBase, cnt, rowLo, rowHi, colsLo, colsHi);

            // 2) 3-WAY OVERLAP: MTE1(next batch sPanel) || MTE3(cur filtScore) || VEC(FilterId)!
            if (idx + kBatch < nRows) {
                const uint32_t nIdx = idx + kBatch;
                const uint32_t nCnt = (nRows - nIdx < kBatch) ? (nRows - nIdx) : kBatch;
                bool nContig = true;
                for (uint32_t b = 1U; b < nCnt; ++b) {
                    if (rows[nIdx + b] != rows[nIdx] + b) {
                        nContig = false;
                        break;
                    }
                }
                set_flag(PIPE_V, PIPE_MTE1, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID0);
                if (nContig) {
                    CopyL1ToUb(bigF32Ptr, sPanelL1Ptr + static_cast<uint32_t>(rows[nIdx]) * kPanel, 1U,
                               static_cast<uint16_t>(nCnt * (kPanel * 4U / 32U)));
                } else {
#pragma clang loop unroll(disable)
                    for (uint32_t b = 0U; b < nCnt; ++b) {
                        CopyL1ToUb(bigF32Ptr + b * kPanel, sPanelL1Ptr + static_cast<uint32_t>(rows[nIdx + b]) * kPanel,
                                   1U, static_cast<uint16_t>(kPanel * 4U / 32U));
                    }
                }
                set_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);
                prefetched = true;
            } else {
                prefetched = false;
            }

            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
#pragma clang loop unroll(disable)
            for (uint32_t b = 0U; b < cnt; ++b) {
                const uint32_t r = static_cast<uint32_t>(rows[idx + b]);
                const uint32_t kp = static_cast<uint32_t>(kPads[idx + b]);
                CopyUbToL1(survScoreL1Ptr + r * kSurvCap + static_cast<uint32_t>(survBufCnt[r]),
                           fScoreBase + b * kFiltScoreStride, 1U, static_cast<uint16_t>(kp * 4U / 32U));
            }

            VF_CALL<FilterIdFromPanelMaskBatchVF>(panelMaskU32, iotaPanelU16, fIdBase, cnt, rowLo, rowHi, colsLo,
                                                  colsHi);

            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
#pragma clang loop unroll(disable)
            for (uint32_t b = 0U; b < cnt; ++b) {
                const uint32_t r = static_cast<uint32_t>(rows[idx + b]);
                const uint32_t kp = static_cast<uint32_t>(kPads[idx + b]);
                const uint32_t hc = static_cast<uint32_t>(hcs[idx + b]);
                const uint32_t sc = static_cast<uint32_t>(survBufCnt[r]);
                CopyUbToL1(survIdL1Ptr + r * kSurvCap + sc, fIdBase + b * kFiltIdStride, 1U,
                           static_cast<uint16_t>(kp * 2U / 32U));
                survBufCnt[r] = static_cast<uint16_t>(sc + kp);
                survTrueCnt[r] = static_cast<uint16_t>(static_cast<uint32_t>(survTrueCnt[r]) + hc);
            }
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
            pendingMte3V = true;
        }

        if (pendingMte3V) {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
            pendingMte3V = false;
        }
        Fence7<PIPE_MTE3, PIPE_MTE1>();
    }

    __attribute__((noinline)) __aicore__ bool FilterPanel(uint32_t panelStart, uint32_t pWidth, uint32_t rowsInBlock,
                                                          uint32_t rowsSub0, uint32_t nStrips0, uint32_t rowsSub1,
                                                          uint32_t nStrips1)
    {
        __ubuf__ uint32_t* panelMaskU32 = auxU32Ptr + kAuxPanelMaskOffU32;
        __ubuf__ uint16_t* iotaPanelU16 = auxU16Ptr + kAuxIotaPanelOffU16;
        __ubuf__ int16_t* hitCntI16Ptr = reinterpret_cast<__ubuf__ int16_t*>(auxU32Ptr + kAuxHitOffU32);

        VF_CALL<Count64PanelMasksAndIotaVF>(panelMaskU32, iotaPanelU16, hitCntI16Ptr, panelStart,
                                            rowsSub0 | (nStrips0 << 8U), rowsSub1 | (nStrips1 << 8U));
        Fence6<PIPE_V, PIPE_S>();

        uint8_t normRows[kQBlock];
        uint16_t normKPad[kQBlock];
        uint16_t normHc[kQBlock];
        uint8_t normColsDiv128[kQBlock];
        uint32_t nNorm = 0U;

        uint32_t ovfRowsU32[kQBlock];
        uint8_t ovfRows[kQBlock];
        uint16_t ovfKPad[kQBlock];
        uint16_t ovfHc[kQBlock];
        uint8_t ovfColsDiv128[kQBlock];
        uint32_t nOvf = 0U;

#pragma clang loop unroll(disable)
        for (uint32_t g = 0U; g < 8U; ++g) {
            const uint32_t r0 = g << 3U;
            if (r0 >= rowsInBlock)
                break;
            const __ubuf__ uint64_t* h64 = reinterpret_cast<const __ubuf__ uint64_t*>(hitCntI16Ptr + (g << 4U));
            const uint64_t w0 = h64[0];
            const uint64_t w1 = h64[1];
            if ((w0 | w1) == 0ULL)
                continue;
            const uint32_t rEnd = (rowsInBlock - r0 < 8U) ? (rowsInBlock - r0) : 8U;
#pragma clang loop unroll(disable)
            for (uint32_t k = 0U; k < rEnd; ++k) {
                const uint64_t wk = (k < 4U) ? w0 : w1;
                const uint32_t hc = static_cast<uint32_t>((wk >> ((k & 3U) << 4U)) & 0xFFFFU);
                if (hc == 0U)
                    continue;
                const uint32_t r = r0 + k;
                if (compArr[r] <= panelStart)
                    continue;
                const uint32_t kp = (hc + 15U) & ~15U;
                const uint32_t rRem = compArr[r] - panelStart;
                const uint32_t rValid = (rRem < pWidth) ? rRem : pWidth;
                const uint32_t c128 = (rValid + 127U) & ~127U;
                if (static_cast<uint32_t>(survBufCnt[r]) + kp <= kSurvCap) {
                    normRows[nNorm] = static_cast<uint8_t>(r);
                    normKPad[nNorm] = static_cast<uint16_t>(kp);
                    normHc[nNorm] = static_cast<uint16_t>(hc);
                    normColsDiv128[nNorm] = static_cast<uint8_t>(c128 >> 7U);
                    ++nNorm;
                } else {
                    ovfRowsU32[nOvf] = r;
                    ovfRows[nOvf] = static_cast<uint8_t>(r);
                    ovfKPad[nOvf] = static_cast<uint16_t>(kp);
                    ovfHc[nOvf] = static_cast<uint16_t>(hc);
                    ovfColsDiv128[nOvf] = static_cast<uint8_t>(c128 >> 7U);
                    ++nOvf;
                }
            }
        }

        if (nNorm > 0U) {
            FilterRowSubset(normRows, normKPad, normHc, normColsDiv128, nNorm);
        }
        if (nOvf > 0U) {
            // Merge overflow rows first (sPanelL1, panelMaskU32, iotaPanelU16 are untouched!), then append kp <= 1024!
            MergeRowList(ovfRowsU32, nOvf, false);
            FilterRowSubset(ovfRows, ovfKPad, ovfHc, ovfColsDiv128, nOvf);
            return true;
        }
        return false;
    }

    // ==================== 4-Byte Hardware chistv2 + In-Vector FindBin SelectBatch ====================

    // Cold helper: resolve BF16 bucket > 128 elems via 2-stage chistv2 + In-Vector FindBin256!
    __attribute__((noinline)) __aicore__ void ResolveLargeBucketHist(uint32_t b, uint32_t stride, uint32_t cols256,
                                                                     uint32_t bfStar, uint32_t needDropInBf,
                                                                     __ubuf__ uint32_t* resTmp, int32_t& tauI32Out,
                                                                     uint8_t& isTieOut, uint16_t& takeEqOut)
    {
        __ubuf__ uint16_t* sU16 = reinterpret_cast<__ubuf__ uint16_t*>(bigI32Ptr + b * stride);
        VF_CALL<HistLowBytesRowVF>(sU16, resTmp, cols256, bfStar, needDropInBf);
        Fence6<PIPE_V, PIPE_S>();
        const uint32_t w1 = resTmp[0];
        const uint32_t b1 = w1 & 0xFFFFU;
        const uint32_t prev1 = w1 >> 16U;
        if (prev1 == needDropInBf) {
            tauI32Out = static_cast<int32_t>((bfStar << 16U) | (b1 << 8U));
            isTieOut = 0U;
            takeEqOut = 0U;
            return;
        }
        const uint32_t needDrop1 = needDropInBf - prev1;

        VF_CALL<HistLowBytesRowVF>(sU16, resTmp, cols256, (bfStar << 8U) | b1, needDrop1 | (1U << 16U));
        Fence6<PIPE_V, PIPE_S>();
        const uint64_t q0 = reinterpret_cast<const __ubuf__ uint64_t*>(resTmp)[0];
        const uint32_t b0 = static_cast<uint32_t>(q0 & 0xFFFFULL);
        const uint32_t prev0 = static_cast<uint32_t>((q0 >> 16U) & 0xFFFFULL);
        const uint32_t cur0 = static_cast<uint32_t>((q0 >> 32U) & 0xFFFFULL);
        tauI32Out = static_cast<int32_t>((bfStar << 16U) | (b1 << 8U) | b0);
        if (prev0 == needDrop1) {
            isTieOut = 0U;
            takeEqOut = 0U;
        } else {
            isTieOut = 1U;
            takeEqOut = static_cast<uint16_t>(cur0 - needDrop1);
        }
    }

    // Cold helper: exact tie resolution by group ID using [top_lo, top_hi, surv] order invariant.
    __attribute__((noinline)) __aicore__ uint16_t ResolveTieCutoffId(uint32_t b, uint32_t stride, uint32_t cols128,
                                                                     int32_t tauI32, uint32_t takeEq, bool isPanel0,
                                                                     uint16_t tailStart, __ubuf__ uint16_t* eqIds)
    {
        __ubuf__ int32_t* sRow = bigI32Ptr + b * stride;
        __ubuf__ uint16_t* idRow = isPanel0 ? (auxU16Ptr + kAuxP0IdOffU16) : (bigU16Ptr + kMergeIdOffU16 + b * stride);
        VF_CALL<SqueezeEqIdsVF>(sRow, idRow, eqIds, tauI32, cols128);
        Fence6<PIPE_V, PIPE_S>();
        const uint32_t eqTotal = static_cast<uint32_t>(Reg::GetSpr<SpecialPurposeReg::AR>() >> 1U);
        if (isPanel0 || eqTotal <= 1U) {
            return eqIds[takeEq - 1U];
        }
        uint32_t cLo = 0U;
        while (cLo < eqTotal && eqIds[cLo] < tailStart)
            ++cLo;
        uint32_t cHi = 0U;
        while (cLo + cHi < eqTotal && eqIds[cLo + cHi] >= tailStart)
            ++cHi;
        const uint32_t cSurv = eqTotal - cLo - cHi;
        if (takeEq <= cLo)
            return eqIds[takeEq - 1U];
        if (takeEq <= cLo + cSurv)
            return eqIds[cLo + cHi + (takeEq - cLo) - 1U];
        return eqIds[cLo + (takeEq - cLo - cSurv) - 1U];
    }

    __attribute__((noinline)) __aicore__ void SelectBatch(const uint32_t* rowIdxArr, const uint32_t* bufLenArr,
                                                          const uint32_t* trueLenArr, uint32_t batchCnt, bool isPanel0,
                                                          bool isFinal)
    {
        const uint32_t stride = isPanel0 ? kPanel0 : kMergeMax;
        __ubuf__ uint16_t* idBase = isPanel0 ? (auxU16Ptr + kAuxP0IdOffU16) : (bigU16Ptr + kMergeIdOffU16);
        __ubuf__ int32_t* outScoreBase = bigI32Ptr + (isPanel0 ? kP0OutScoreOffF32 : kMergeOutScoreOffF32);
        __ubuf__ uint16_t* outIdBase = bigU16Ptr + (isPanel0 ? kP0OutIdOffU16 : kMergeOutIdOffU16);
        __ubuf__ uint16_t* eqIdsTmp = auxU16Ptr + kAuxEqIdsOffU16;
        __ubuf__ uint16_t* candU16Base = reinterpret_cast<__ubuf__ uint16_t*>(auxU32Ptr + kAuxCandOffI32);
        __ubuf__ uint8_t* batchMaskBuf = reinterpret_cast<__ubuf__ uint8_t*>(auxU32Ptr + kAuxCandOffI32);
        __ubuf__ int32_t* vfParam = reinterpret_cast<__ubuf__ int32_t*>(workU32Ptr + kVfParamOffI32);
        __ubuf__ uint8_t* maskTmp = reinterpret_cast<__ubuf__ uint8_t*>(workU32Ptr + kCompactMaskOffU32);
        __ubuf__ uint32_t* histRes = workU32Ptr + kHistResOffU32;

        // NOTE: Stage 1..4 NEVER write outScoreBase/outIdBase (shBase eliminated!) ->
        // previous batch's pendingSelectMte3 overlaps 100% with Stage 1..4!
        uint32_t vlP[4] = {0U, 0U, 0U, 0U};
        uint32_t drP0[4] = {0U, 0U, 0U, 0U};
        uint32_t c256P[2] = {0U, 0U};
        uint32_t c128P[2] = {0U, 0U};
        uint16_t cols128Arr[kBatch];
        uint16_t cols256Arr[kBatch];
#pragma clang loop unroll(disable)
        for (uint32_t b = 0U; b < batchCnt; ++b) {
            const uint32_t vl = bufLenArr[b];
            const uint32_t dr = trueLenArr[b] - kTopK;
            const uint32_t c128 = (vl + 127U) & ~127U;
            const uint32_t c256 = (vl + 255U) & ~255U;
            cols128Arr[b] = static_cast<uint16_t>(c128);
            cols256Arr[b] = static_cast<uint16_t>(c256);
            vlP[b >> 1U] |= (vl << ((b & 1U) << 4U));
            drP0[b >> 1U] |= (dr << ((b & 1U) << 4U));
            c128P[b >> 2U] |= ((c128 >> 7U) << ((b & 3U) << 3U));
            c256P[b >> 2U] |= ((c256 >> 8U) << ((b & 3U) << 3U));
        }

        // Stage 1 + Speculative Stage 2 in ONE pass over sBase (ZERO shBase store, >95% skips HistLo8!)
        const uint32_t curPredHi = predHi;
        VF_CALL<HistHi8AndSpecLo8BatchVF>(bigF32Ptr, histRes, batchCnt | (curPredHi << 8U) | (stride << 16U), vlP[0],
                                          vlP[1], vlP[2], vlP[3], drP0[0], drP0[1], drP0[2], drP0[3]);
        Fence6<PIPE_V, PIPE_S>();

        uint8_t hiStarArr[kBatch];
        uint16_t needDropArr[kBatch];
        int32_t tauI32[kBatch];
        uint8_t rowMode[kBatch];
        uint16_t takeEqArr[kBatch];
        uint16_t bfStarArr[kBatch];

        uint32_t lo8MissMask = 0U;
        uint32_t hiP[2] = {0U, 0U};
        uint32_t drP[4] = {0U, 0U, 0U, 0U};
        uint32_t smallMask = 0U;
        uint32_t bfP[4] = {0U, 0U, 0U, 0U};
        uint32_t bdP[4] = {0U, 0U, 0U, 0U};
        bool anyLarge = false;
        uint32_t nextPredHi = curPredHi;

#pragma clang loop unroll(disable)
        for (uint32_t b = 0U; b < batchCnt; ++b) {
            const uint32_t drop = trueLenArr[b] - kTopK;
            const uint64_t q01 = reinterpret_cast<const __ubuf__ uint64_t*>(histRes + b * 16U)[0];
            const uint32_t w0 = static_cast<uint32_t>(q01 & 0xFFFFFFFFULL);
            const uint32_t hi = w0 & 0xFFFFU;
            const uint32_t prev = w0 >> 16U;
            hiStarArr[b] = static_cast<uint8_t>(hi);
            takeEqArr[b] = 0U;
            bfStarArr[b] = 0U;
            if (prev == drop) {
                tauI32[b] = static_cast<int32_t>(hi << 24U);
                rowMode[b] = 1U;
            } else {
                const uint32_t nd = drop - prev;
                nextPredHi = hi;
                if (hi == curPredHi) {
                    const uint32_t w1 = static_cast<uint32_t>(q01 >> 32U);
                    const uint32_t lo = w1 & 0xFFFFU;
                    const uint32_t prevLo = w1 >> 16U;
                    const uint32_t curLo = histRes[b * 16U + 2U];
                    const uint32_t bfStar = (hi << 8U) | lo;
                    bfStarArr[b] = static_cast<uint16_t>(bfStar);
                    if (prevLo == nd) {
                        tauI32[b] = static_cast<int32_t>(bfStar << 16U);
                        rowMode[b] = 1U;
                    } else {
                        const uint32_t bandCnt = curLo - prevLo;
                        const uint32_t nd1 = nd - prevLo;
                        needDropArr[b] = static_cast<uint16_t>(nd1);
                        if (bandCnt <= 128U) {
                            rowMode[b] = 3U;
                            smallMask |= (1U << b);
                            bfP[b >> 1U] |= (bfStar << ((b & 1U) << 4U));
                            bdP[b >> 1U] |= ((bandCnt | (nd1 << 8U)) << ((b & 1U) << 4U));
                        } else {
                            rowMode[b] = 4U;
                            anyLarge = true;
                        }
                    }
                } else {
                    needDropArr[b] = static_cast<uint16_t>(nd);
                    rowMode[b] = 0U;
                    lo8MissMask |= (1U << b);
                    hiP[b >> 2U] |= (hi << ((b & 3U) << 3U));
                    drP[b >> 1U] |= (nd << ((b & 1U) << 4U));
                }
            }
        }
        predHi = nextPredHi & 0x7FU;

        // Rare (<5%) Stage 2 Fallback ONLY for rows where hiStar != curPredHi
        if (lo8MissMask != 0U) {
            VF_CALL<HistLo8FallbackBatchVF>(bigF32Ptr, histRes, batchCnt | (lo8MissMask << 8U) | (stride << 16U),
                                            c256P[0], c256P[1], hiP[0], hiP[1], drP[0], drP[1], drP[2], drP[3]);
            Fence6<PIPE_V, PIPE_S>();

#pragma clang loop unroll(disable)
            for (uint32_t b = 0U; b < batchCnt; ++b) {
                if (rowMode[b] != 0U) {
                    continue;
                }
                const uint64_t q = reinterpret_cast<const __ubuf__ uint64_t*>(histRes + b * 16U)[0];
                const uint32_t lo = static_cast<uint32_t>(q & 0xFFFFULL);
                const uint32_t prev = static_cast<uint32_t>((q >> 16U) & 0xFFFFULL);
                const uint32_t cur = static_cast<uint32_t>((q >> 32U) & 0xFFFFULL);
                const uint32_t nd = static_cast<uint32_t>(needDropArr[b]);
                const uint32_t bfStar = (static_cast<uint32_t>(hiStarArr[b]) << 8U) | lo;
                bfStarArr[b] = static_cast<uint16_t>(bfStar);
                if (prev == nd) {
                    tauI32[b] = static_cast<int32_t>(bfStar << 16U);
                    rowMode[b] = 1U;
                } else {
                    const uint32_t bandCnt = cur - prev;
                    const uint32_t nd1 = nd - prev;
                    needDropArr[b] = static_cast<uint16_t>(nd1);
                    if (bandCnt <= 128U) {
                        rowMode[b] = 3U;
                        smallMask |= (1U << b);
                        bfP[b >> 1U] |= (bfStar << ((b & 1U) << 4U));
                        bdP[b >> 1U] |= ((bandCnt | (nd1 << 8U)) << ((b & 1U) << 4U));
                    } else {
                        rowMode[b] = 4U;
                        anyLarge = true;
                    }
                }
            }
        }

        // Fused Stage 3 + Stage 4: 16-bit lo16 Squeeze + in-register byte1 & byte0 chistv2 (ONE VF_CALL!)
        if (smallMask != 0U) {
            VF_CALL<SqueezeBf16AndHistLow16BatchVF>(bigI32Ptr, candU16Base, histRes,
                                                    batchCnt | (smallMask << 8U) | (stride << 16U), c128P[0], c128P[1],
                                                    bfP[0], bfP[1], bfP[2], bfP[3], bdP[0], bdP[1], bdP[2], bdP[3]);
            Fence6<PIPE_V, PIPE_S>();

#pragma clang loop unroll(disable)
            for (uint32_t b = 0U; b < batchCnt; ++b) {
                if (rowMode[b] != 3U) {
                    continue;
                }
                const uint64_t q01 = reinterpret_cast<const __ubuf__ uint64_t*>(histRes + b * 16U)[0];
                const uint32_t w1 = static_cast<uint32_t>(q01 & 0xFFFFFFFFULL);
                const uint32_t b1 = w1 & 0xFFFFU;
                const uint32_t prev1 = w1 >> 16U;
                const uint32_t nd1 = static_cast<uint32_t>(needDropArr[b]);
                if (prev1 == nd1) {
                    tauI32[b] = static_cast<int32_t>((static_cast<uint32_t>(bfStarArr[b]) << 16U) | (b1 << 8U));
                    rowMode[b] = 1U;
                } else {
                    const uint32_t w0 = static_cast<uint32_t>(q01 >> 32U);
                    const uint32_t b0 = w0 & 0xFFFFU;
                    const uint32_t prev0 = w0 >> 16U;
                    const uint32_t cur0 = histRes[b * 16U + 2U];
                    const uint32_t nd0 = nd1 - prev1;
                    tauI32[b] = static_cast<int32_t>((static_cast<uint32_t>(bfStarArr[b]) << 16U) | (b1 << 8U) | b0);
                    if (prev0 == nd0) {
                        rowMode[b] = 1U;
                    } else {
                        rowMode[b] = 2U;
                        takeEqArr[b] = static_cast<uint16_t>(cur0 - nd0);
                    }
                }
            }
        }

        // Cold path: buckets > 128 elements
        if (anyLarge) {
#pragma clang loop unroll(disable)
            for (uint32_t b = 0U; b < batchCnt; ++b) {
                if (rowMode[b] != 4U) {
                    continue;
                }
                uint8_t isTie = 0U;
                ResolveLargeBucketHist(b, stride, static_cast<uint32_t>(cols256Arr[b]),
                                       static_cast<uint32_t>(bfStarArr[b]), static_cast<uint32_t>(needDropArr[b]),
                                       histRes, tauI32[b], isTie, takeEqArr[b]);
                rowMode[b] = isTie ? 2U : 1U;
            }
        }

        // Resolve exact ties by group ID & prepare compaction parameters
        uint16_t cutoffIdArr[kBatch];
        uint32_t geMask = 0U;
        uint32_t tieMask = 0U;
        bool contiguous = true;

#pragma clang loop unroll(disable)
        for (uint32_t b = 0U; b < batchCnt; ++b) {
            const uint32_t r = rowIdxArr[b];
            if (b > 0U && r != rowIdxArr[0] + b) {
                contiguous = false;
            }
            cutoffIdArr[b] = 0U;
            if (rowMode[b] == 1U) {
                geMask |= (1U << b);
                vfParam[b * 8U] = tauI32[b];
                tauFilterArr[r] = (tauI32[b] > 0) ? (tauI32[b] - 1) : 0;
            } else {
                tieMask |= (1U << b);
                const uint16_t cid = ResolveTieCutoffId(b, stride, static_cast<uint32_t>(cols128Arr[b]), tauI32[b],
                                                        static_cast<uint32_t>(takeEqArr[b]), isPanel0,
                                                        static_cast<uint16_t>(curTailStart), eqIdsTmp);
                cutoffIdArr[b] = cid;
                const bool needGe = (tauI32[b] > 0) && (static_cast<uint32_t>(cid) >= curTailStart);
                tauFilterArr[r] = needGe ? (tauI32[b] - 1) : tauI32[b];
            }
        }

        // Stage 5: Wait previous batch's MTE3 (already completed during Stage 1..4!) + Batched Compaction!
        if (pendingSelectMte3) {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
            pendingSelectMte3 = false;
        }
        Fence6<PIPE_S, PIPE_V>();
        const uint32_t isMergeFlag = isPanel0 ? 0U : 1U;
        const uint32_t stridesAndTail = stride | (curTailStart << 16U);

        if (geMask != 0U) {
            if (isFinal) {
                VF_CALL<CompactIdOnlyBatchVF>(bigI32Ptr, idBase, outIdBase, vfParam,
                                              batchCnt | (geMask << 8U) | (isMergeFlag << 16U), stridesAndTail,
                                              c128P[0], c128P[1]);
            } else {
                VF_CALL<CompactGePairsBatchVF>(bigI32Ptr, idBase, outScoreBase, outIdBase, batchMaskBuf, vfParam,
                                               batchCnt | (geMask << 8U) | (isMergeFlag << 16U), stridesAndTail,
                                               c128P[0], c128P[1]);
            }
        }
        if (tieMask != 0U) {
            PipeBarrier<PIPE_V>();
#pragma clang loop unroll(disable)
            for (uint32_t b = 0U; b < batchCnt; ++b) {
                if (((tieMask >> b) & 1U) == 0U)
                    continue;
                __ubuf__ uint16_t* idRow = isPanel0 ? idBase : (idBase + b * stride);
                const uint32_t cutAndTail = static_cast<uint32_t>(cutoffIdArr[b]) | (curTailStart << 16U);
                const uint32_t colsAndFlags = static_cast<uint32_t>(cols128Arr[b]) | (isMergeFlag << 16U) |
                                              ((isFinal ? 0U : 1U) << 17U);
                VF_CALL<CompactTieRowVF>(bigI32Ptr + b * stride, idRow, outScoreBase + b * kTopK, outIdBase + b * kTopK,
                                         maskTmp, tauI32[b], cutAndTail, colsAndFlags);
                PipeBarrier<PIPE_V>();
            }
        }

        // Stage 6: Writeback (overlapped with next batch's MTE1!)
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        if (isFinal && plan.compactIds != 0U) {
            if (contiguous) {
                CopyUbToGm(out16GmPtr + static_cast<uint64_t>(curRowBase + rowIdxArr[0]) * kTopK, outIdBase, 1U,
                           static_cast<uint16_t>(batchCnt * (kTopK * 2U / 32U)));
            } else {
#pragma clang loop unroll(disable)
                for (uint32_t b = 0U; b < batchCnt; ++b) {
                    CopyUbToGm(out16GmPtr + static_cast<uint64_t>(curRowBase + rowIdxArr[b]) * kTopK,
                               outIdBase + b * kTopK, 1U, static_cast<uint16_t>(kTopK * 2U / 32U));
                }
            }
            for (uint32_t b = 0U; b < batchCnt; ++b) {
                writtenGmMask |= (1ULL << rowIdxArr[b]);
            }
        } else if (isFinal) {
            if (contiguous) {
                CopyUbToL1(topIdL1Ptr + rowIdxArr[0] * kTopK, outIdBase, 1U,
                           static_cast<uint16_t>(batchCnt * (kTopK * 2U / 32U)));
            } else {
#pragma clang loop unroll(disable)
                for (uint32_t b = 0U; b < batchCnt; ++b) {
                    CopyUbToL1(topIdL1Ptr + rowIdxArr[b] * kTopK, outIdBase + b * kTopK, 1U,
                               static_cast<uint16_t>(kTopK * 2U / 32U));
                }
            }
        } else {
            if (contiguous) {
                CopyUbToL1(topScoreL1Ptr + rowIdxArr[0] * kTopK, outScoreBase, 1U,
                           static_cast<uint16_t>(batchCnt * (kTopK * 4U / 32U)));
                CopyUbToL1(topIdL1Ptr + rowIdxArr[0] * kTopK, outIdBase, 1U,
                           static_cast<uint16_t>(batchCnt * (kTopK * 2U / 32U)));
            } else {
#pragma clang loop unroll(disable)
                for (uint32_t b = 0U; b < batchCnt; ++b) {
                    const uint32_t r = rowIdxArr[b];
                    CopyUbToL1(topScoreL1Ptr + r * kTopK, outScoreBase + b * kTopK, 1U,
                               static_cast<uint16_t>(kTopK * 4U / 32U));
                    CopyUbToL1(topIdL1Ptr + r * kTopK, outIdBase + b * kTopK, 1U,
                               static_cast<uint16_t>(kTopK * 2U / 32U));
                }
            }
        }
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        pendingSelectMte3 = true;
    }

    // Merge rowsList: loads top512 + 16-elem aligned survL1 (0 stageBuf, 0 scalar UB copies!)
    __attribute__((noinline)) __aicore__ void MergeRowList(const uint32_t* rowsList, uint32_t totalRows, bool isFinal)
    {
        Fence7<PIPE_MTE3, PIPE_MTE1>();
#pragma clang loop unroll(disable)
        for (uint32_t idx = 0U; idx < totalRows; idx += kBatch) {
            const uint32_t cnt = (totalRows - idx < kBatch) ? (totalRows - idx) : kBatch;
            uint32_t bufLen[kBatch];
            uint32_t trueLen[kBatch];

            Fence7<PIPE_V, PIPE_MTE1>();
#pragma clang loop unroll(disable)
            for (uint32_t b = 0U; b < cnt; ++b) {
                const uint32_t r = rowsList[idx + b];
                const uint32_t sc = static_cast<uint32_t>(survBufCnt[r]);
                const uint32_t st = static_cast<uint32_t>(survTrueCnt[r]);
                CopyL1ToUb(bigF32Ptr + b * kMergeMax, topScoreL1Ptr + r * kTopK, 1U,
                           static_cast<uint16_t>(kTopK * 4U / 32U));
                CopyL1ToUb(bigU16Ptr + kMergeIdOffU16 + b * kMergeMax, topIdL1Ptr + r * kTopK, 1U,
                           static_cast<uint16_t>(kTopK * 2U / 32U));
                if (sc > 0U) {
                    CopyL1ToUb(bigF32Ptr + b * kMergeMax + kTopK, survScoreL1Ptr + r * kSurvCap, 1U,
                               static_cast<uint16_t>(sc * 4U / 32U));
                    CopyL1ToUb(bigU16Ptr + kMergeIdOffU16 + b * kMergeMax + kTopK, survIdL1Ptr + r * kSurvCap, 1U,
                               static_cast<uint16_t>(sc * 2U / 32U));
                }
                survBufCnt[r] = 0U;
                survTrueCnt[r] = 0U;
                bufLen[b] = kTopK + sc;
                trueLen[b] = kTopK + st;
            }
            Fence7<PIPE_MTE1, PIPE_V>();
            SelectBatch(rowsList + idx, bufLen, trueLen, cnt, false, isFinal);
        }
        DrainSelectMte3(true);
    }

    __attribute__((noinline)) __aicore__ void WriteRemainingCompactGm(uint32_t rowBase, uint32_t rowsInBlock,
                                                                      bool anyAbove512)
    {
        const uint64_t fullM = (rowsInBlock >= 64U) ? ~0ULL : ((1ULL << rowsInBlock) - 1ULL);
        if (writtenGmMask == fullM)
            return;

        Fence7<PIPE_V, PIPE_MTE1>();
        if (anyAbove512) {
            CopyL1ToUb(bigU16Ptr, topIdL1Ptr, 1U, static_cast<uint16_t>(rowsInBlock * (kTopK * 2U / 32U)));
            Fence7<PIPE_MTE1, PIPE_V>();
            Fence7<PIPE_MTE1, PIPE_MTE3>();
        }
        bool anyDense = false;
        for (uint32_t r = 0U; r < rowsInBlock; ++r) {
            if (((writtenGmMask >> r) & 1ULL) == 0ULL && compArr[r] <= kTopK) {
                VF_CALL<FillPrefixCompactVF>(bigU16Ptr + r * kTopK, compArr[r]);
                anyDense = true;
            }
        }
        if (anyDense)
            Fence7<PIPE_V, PIPE_MTE3>();
        uint32_t r = 0U;
        while (r < rowsInBlock) {
            while (r < rowsInBlock && ((writtenGmMask >> r) & 1ULL) != 0ULL)
                ++r;
            if (r >= rowsInBlock)
                break;
            const uint32_t runStart = r;
            while (r < rowsInBlock && ((writtenGmMask >> r) & 1ULL) == 0ULL)
                ++r;
            const uint32_t runLen = r - runStart;
            CopyUbToGm(out16GmPtr + static_cast<uint64_t>(rowBase + runStart) * kTopK, bigU16Ptr + runStart * kTopK, 1U,
                       static_cast<uint16_t>(runLen * (kTopK * 2U / 32U)));
        }
        Fence7<PIPE_MTE3, PIPE_V>();
        Fence7<PIPE_MTE3, PIPE_MTE1>();
    }

    __attribute__((noinline)) __aicore__ void WriteBitmaskBlock(uint32_t rowBase, uint32_t rowsInBlock)
    {
        __ubuf__ uint32_t* bitsU32 = reinterpret_cast<__ubuf__ uint32_t*>(bigF32Ptr);
        __ubuf__ uint8_t* bitsU8 = reinterpret_cast<__ubuf__ uint8_t*>(bigF32Ptr);
        __ubuf__ uint16_t* outIdPtr = reinterpret_cast<__ubuf__ uint16_t*>(auxU32Ptr);
        const uint32_t words64 = (words + 63U) & ~63U;
        const uint32_t totalBytes256 = (words * static_cast<uint32_t>(sizeof(uint32_t)) + 255U) & ~255U;

        for (uint32_t r = 0U; r < rowsInBlock; ++r) {
            if (compArr[r] <= kTopK) {
                VF_CALL<FillPrefixBitsVF>(bitsU8, compArr[r], totalBytes256);
                Fence7<PIPE_V, PIPE_MTE3>();
            } else {
                VF_CALL<ZeroU32VF>(bitsU32, words64);
                Fence7<PIPE_V, PIPE_MTE1>();
                CopyL1ToUb(outIdPtr, topIdL1Ptr + r * kTopK, 1U, static_cast<uint16_t>(kTopK * 2U / 32U));
                Fence6<PIPE_V, PIPE_S>();
                Fence6<PIPE_MTE1, PIPE_S>();
                for (uint32_t i = 0U; i < kTopK; ++i) {
                    const uint32_t gid = static_cast<uint32_t>(outIdPtr[i]);
                    bitsU32[gid >> 5U] |= (1U << (gid & 31U));
                }
                Fence6<PIPE_S, PIPE_MTE3>();
                Fence6<PIPE_S, PIPE_V>();
                Fence6<PIPE_S, PIPE_MTE1>();
            }
            CopyUbToGm(out32GmPtr + static_cast<uint64_t>(rowBase + r) * words, bitsU32, 1U,
                       static_cast<uint16_t>(words * 4U / 32U));
            Fence7<PIPE_MTE3, PIPE_V>();
            Fence6<PIPE_MTE3, PIPE_S>();
        }
    }

    __aicore__ inline void RefreshTauUb(uint32_t rowsInBlock)
    {
        Fence6<PIPE_V, PIPE_S>();
        for (uint32_t r = 0U; r < rowsInBlock; ++r) {
            tauUbPtr[r * 8U] = tauFilterArr[r];
        }
        Fence6<PIPE_S, PIPE_V>();
    }

    __aicore__ inline void Process()
    {
        __ubuf__ int32_t* validTokPtr = reinterpret_cast<__ubuf__ int32_t*>(workU32Ptr + kValidTokOffI32);
        auto validTokUb = workU32.ReinterpretCast<int32_t>()[kValidTokOffI32];

        for (uint32_t rowBase = 0U; rowBase < liveRows; rowBase += kQBlock) {
            curRowBase = rowBase;
            writtenGmMask = 0ULL;
            const uint32_t rowsInBlock = (liveRows - rowBase < kQBlock) ? (liveRows - rowBase) : kQBlock;
            const uint32_t rows0 = (rowsInBlock < kSuperRows) ? rowsInBlock : kSuperRows;
            const uint32_t rows1 = (rowsInBlock > kSuperRows) ? (rowsInBlock - kSuperRows) : 0U;

            DataCopyExtParams cpValid{};
            cpValid.blockCount = 1U;
            cpValid.blockLen = rowsInBlock * sizeof(int32_t);
            DataCopyPadExtParams<int32_t> padValid{false, 0, 0, 0};
            // The next MTE2 fetch may issue before the last VF of the previous block.
            // Keep counts and per-row cutoffs disjoint and drain outstanding vector reads.
            if (rowBase != 0U) {
                Fence7<PIPE_V, PIPE_MTE2>();
            }
            DataCopyPad(validTokUb, validGm[rowBase], cpValid, padValid);
            Fence6<PIPE_MTE2, PIPE_S>();

            uint32_t maxCompBlock = 0U;
            uint32_t minCompSub[2] = {plan.groups, plan.groups};
            uint32_t maxCompSub[2] = {0U, 0U};
            bool anyAbove512 = false;

            for (uint32_t r = 0U; r < kQBlock; ++r) {
                uint32_t comp = 0U;
                if (r < rowsInBlock) {
                    const int32_t tok = validTokPtr[r];
                    if (tok > 0) {
                        const uint32_t g = static_cast<uint32_t>(tok) / kGroupTokens;
                        comp = (g < plan.groups) ? g : plan.groups;
                    }
                }
                compArr[r] = comp;
                compUbPtr[r * 8U] = static_cast<int32_t>(comp);
                tauFilterArr[r] = 0;
                survBufCnt[r] = 0U;
                survTrueCnt[r] = 0U;
                if (comp > kTopK)
                    anyAbove512 = true;
                if (comp > maxCompBlock)
                    maxCompBlock = comp;
                if (r < rowsInBlock) {
                    const uint32_t s = r >> 5U;
                    if (comp < minCompSub[s])
                        minCompSub[s] = comp;
                    if (comp > maxCompSub[s])
                        maxCompSub[s] = comp;
                }
            }
            Fence6<PIPE_S, PIPE_MTE2>();
            Fence6<PIPE_S, PIPE_V>();

            if (anyAbove512) {
                curTailStart = (maxCompBlock > kPanel0) ? ((maxCompBlock - 1536U + 127U) & ~127U) : kTopK;
                VF_CALL<InitP0IdsVF>(auxU16Ptr + kAuxP0IdOffU16, curTailStart);
                PipeBarrier<PIPE_V>();

                // Load ALL 64 Q rows ONCE into L0A (permanent residency for Panel 0 + ALL streaming panels!).
                LoadBlockToL0A(rowBase, rows0, rows1);

                ComputePanel0SubPair(rows0, rows1, maxCompSub[0], maxCompSub[1], curTailStart);

#pragma clang loop unroll(disable)
                for (uint32_t bg = 0U; bg < rowsInBlock; bg += kBatch) {
                    const uint32_t bRows = (rowsInBlock - bg < kBatch) ? (rowsInBlock - bg) : kBatch;
                    uint32_t rIdx[kBatch];
                    uint32_t vLen[kBatch];
                    uint32_t actCnt = 0U;
                    bool allFinishedInP0 = true;
                    for (uint32_t b = 0U; b < bRows; ++b) {
                        const uint32_t r = bg + b;
                        if (compArr[r] > kTopK) {
                            rIdx[actCnt] = r;
                            vLen[actCnt] = (compArr[r] <= curTailStart) ? kTopK : (kTopK + (compArr[r] - curTailStart));
                            if (curTailStart > kTopK)
                                allFinishedInP0 = false;
                            ++actCnt;
                        }
                    }
                    if (actCnt == 0U)
                        continue;
                    Fence7<PIPE_V, PIPE_MTE1>();
                    if (actCnt == bRows && bRows == kBatch) {
                        CopyL1ToUb(bigF32Ptr, sP0L1Ptr + bg * kPanel0, 1U,
                                   static_cast<uint16_t>(kBatch * (kPanel0 * 4U / 32U)));
                    } else {
                        for (uint32_t b = 0U; b < actCnt; ++b) {
                            CopyL1ToUb(bigF32Ptr + b * kPanel0, sP0L1Ptr + rIdx[b] * kPanel0, 1U,
                                       static_cast<uint16_t>(kPanel0 * 4U / 32U));
                        }
                    }
                    Fence7<PIPE_MTE1, PIPE_V>();
                    SelectBatch(rIdx, vLen, vLen, actCnt, true, allFinishedInP0);
                }
                DrainSelectMte3(true);
                Fence7<PIPE_MTE1, PIPE_MTE3>();

                if (curTailStart > kTopK) {
                    bool tauDirty = true;
#pragma clang loop unroll(disable)
                    for (uint32_t panelStart = kTopK; panelStart < curTailStart; panelStart += kPanel) {
                        if (tauDirty) {
                            RefreshTauUb(rowsInBlock);
                            tauDirty = false;
                        }
                        const uint32_t remCols = curTailStart - panelStart;
                        const uint32_t pWidth = (remCols < kPanel) ? remCols : kPanel;
                        const bool hasNextPanel = (panelStart + kPanel < curTailStart);

                        ComputeStreamPanel(panelStart, pWidth, rows0, rows1, minCompSub[0], maxCompSub[0],
                                           minCompSub[1], maxCompSub[1]);

                        const uint32_t rem0 = (maxCompSub[0] > panelStart) ? (maxCompSub[0] - panelStart) : 0U;
                        const uint32_t w0 = (rem0 < pWidth) ? rem0 : pWidth;
                        const uint32_t rem1 = (maxCompSub[1] > panelStart) ? (maxCompSub[1] - panelStart) : 0U;
                        const uint32_t w1 = (rem1 < pWidth) ? rem1 : pWidth;
                        if (FilterPanel(panelStart, pWidth, rowsInBlock, rows0, (w0 + kNT - 1U) >> 7U, rows1,
                                        (w1 + kNT - 1U) >> 7U)) {
                            tauDirty = true;
                        }

                        if (hasNextPanel) {
                            const uint32_t proThresh = (panelStart + 2U * kPanel >= curTailStart) ?
                                                           896U :
                                                           kProactiveMergeThresh;
                            uint32_t proRows[kQBlock];
                            uint32_t proCnt = 0U;
                            for (uint32_t r = 0U; r < rowsInBlock; ++r) {
                                if (static_cast<uint32_t>(survBufCnt[r]) >= proThresh) {
                                    proRows[proCnt++] = r;
                                }
                            }
                            if (proCnt > 0U) {
                                MergeRowList(proRows, proCnt, false);
                                tauDirty = true;
                            }
                        }
                        Fence7<PIPE_MTE1, PIPE_MTE3>();
                    }

                    uint32_t finalRows[kQBlock];
                    uint32_t finalCnt = 0U;
                    for (uint32_t r = 0U; r < rowsInBlock; ++r) {
                        if (survTrueCnt[r] > 0U) {
                            finalRows[finalCnt++] = r;
                        }
                    }
                    if (finalCnt > 0U) {
                        MergeRowList(finalRows, finalCnt, true);
                    }
                }
            }

            if (plan.compactIds != 0U) {
                WriteRemainingCompactGm(rowBase, rowsInBlock, anyAbove512);
            } else {
                WriteBitmaskBlock(rowBase, rowsInBlock);
            }
        }
    }
};

__aicore__ inline void RunLongStream(GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR countsAddr, GM_ADDR outputAddr,
                                     const QsaIndexTopKPrefillTilingData& plan, uint32_t liveRows,
                                     uint32_t maxCompleteGlobal)
{
    static_cast<void>(maxCompleteGlobal);
    LongStreamEngine engine;
    engine.Init(qAddr, kAddr, countsAddr, outputAddr, plan, liveRows);
    engine.Process();
}

} // namespace qwen4_qsa_stream

#endif // QWEN4_QSA_LONG_STREAM_H_
