// Decode v70: DFlash2 incremental context, draft and fused Bank-40 LM.
#include <stdint.h>
#include "kernel_operator.h"
using namespace AscendC;
#include "dec70_df2_vfs_gemm.inl"
#include "dec70_df2_vfs_attn_lm.inl"
struct Df2Linear {
#include "dec70_df2_gemm_w8.inl"
#include "dec70_df2_gemm_aw4.inl"
};

struct Df2NativeCtx : Df2Linear {
    // T57 only: retain the shared A quantizers and the exact VF accumulation
    // order. Each L1 slot holds four 32 KiB B panels followed by 4 KiB each
    // of scales and offsets. Zip the latter in two strided MTE1 issues into
    // alternating 8 KiB halves of smH[0..8192); burstScaleH starts at 12288.
    __aicore__ inline void StageAffine(uint32_t slot, uint32_t bank)
    {
        auto* dst = reinterpret_cast<__ubuf__ half*>(smH.GetPhyAddr()) + bank * 4096u;
        auto* src = reinterpret_cast<__cbuf__ half*>(bL1Half.GetPhyAddr()) + (slot * L1_SLOT_BYTES + 131072u) / 2u;
        copy_cbuf_to_ubuf(dst, src, 0, 4, 32, 0, 32);
        copy_cbuf_to_ubuf(dst + 512u, src + 2048u, 0, 4, 32, 0, 32);
    }

    template <bool kFp32Acc>
    __aicore__ __attribute__((noinline)) void GemmAW4_G128(uint64_t byte_off, uint32_t n_tiles, uint32_t k_spans,
                                                           uint32_t xBase, uint32_t xStride, uint32_t yBase,
                                                           uint32_t yStride, uint32_t B, bool reuse_a = false,
                                                           bool zeroLow32K = true, uint32_t upBase = 0u)
    {
        int64_t start = GetSystemCycle();
        constexpr uint32_t RING_N = 4u;
        uint32_t nPairs = k_spans * 2u;
        uint32_t total_chunks = (n_tiles * k_spans) >> 1u;
        uint32_t total_pairs = total_chunks * 4u;
        uint32_t preN = total_chunks < RING_N - 1u ? total_chunks : RING_N - 1u;
        pmu[4] += total_chunks;
        GM_ADDR weights = w_bank_gm + byte_off;
        EnsureFbuf(2048u);
        if (!reuse_a) {
            if (upBase != 0u) {
                LoadActSiluQuant_Paired_G128<kFp32Acc>(xBase, upBase, xStride, k_spans, B, zeroLow32K, weights, preN);
            } else {
                LoadX_Paired_G128<kFp32Acc>(xBase, xStride, k_spans, B, zeroLow32K, weights, preN);
            }
        } else {
            for (uint32_t p = 0u; p < preN; ++p) {
                CopyGmToL1_AW4G128(bL1[p * L1_SLOT_BYTES], weights + p * DF2_AW4G128_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
            }
            for (uint32_t p = preN; p < RING_N; ++p) {
                SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(p));
            }
        }
        if (!inUpdateCtx)
            XraySwitch(XRAY_LINEAR_GEMMS);
        uint32_t tag = (2u << 28u) | (k_spans << 20u) | (B << 16u) | (xBase & 0xffffu);
        if (nPairs <= 16u) {
            if (!reuse_a || aL0ValidTag != tag) {
                LoadData2DParams lp{};
                lp.repeatTimes = static_cast<uint8_t>(nPairs * 8u);
                lp.srcStride = 1;
                LoadData(aL0, aL1, lp); // published by the first B panel's MTE1_M
                aL0ValidTag = tag;
            }
        } else {
            aL0ValidTag = 0u;
        }

        if (total_chunks >= RING_N) {
            WaitFlag<HardEvent::MTE1_MTE2>(3);
            CopyGmToL1_AW4G128(bL1[3u * L1_SLOT_BYTES], weights + 3u * DF2_AW4G128_CHUNK);
            SetFlag<HardEvent::MTE2_MTE1>(3);
        }
        bool mte3Pending[2] = {false, false};
        // Issue i, drain i-1. At entry, FIX(i-2) -> V -> MTE1(7) has
        // released both L0B and L0C for i (MTE1_M publishes to Cube).
        // The extra trip only drains the last pair; no speculative tail DMA.
        for (uint32_t i = 0u; i < total_pairs + 1u; ++i) {
            if (i < total_pairs) {
                uint32_t ch = i >> 2u;
                uint32_t slot = ch & 3u;
                uint32_t q = i & 3u;
                uint32_t pp = i & 1u;
                if (q == 0u) {
                    WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(slot));
                    StageAffine(slot, ch & 1u);
                    SetFlag<HardEvent::MTE1_V>(4);
                }
                LoadL1ToL0B_32K(bL0[pp * 32768u], bL1[slot * L1_SLOT_BYTES + q * 32768u]);
                uint32_t aOff = (i % nPairs) * 4096u;
                if (nPairs > 16u) {
                    LoadData2DParams lp{};
                    lp.repeatTimes = 8u;
                    lp.srcStride = 1;
                    LoadData(aL0[pp * 4096u], aL1[aOff], lp);
                    aOff = pp * 4096u;
                }
                SetFlag<HardEvent::MTE1_M>(0);
                WaitFlag<HardEvent::MTE1_M>(0);
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * 4096u,
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + aOff),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + pp * 32768u), 0, 16u, 256u, 256u, 0, false,
                         false, true);
                SetFlag<HardEvent::M_FIX>(static_cast<uint8_t>(pp));
                // Refill after the last L1 read, concurrent with MAD and before the previous drain.
                if (q == 3u) {
                    SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(slot));
                    if (ch + RING_N < total_chunks) {
                        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(slot));
                        CopyGmToL1_AW4G128(bL1[slot * L1_SLOT_BYTES], weights + (ch + RING_N) * DF2_AW4G128_CHUNK);
                        SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(slot));
                    }
                }
                // Order the UB write port before FIX, including the cross-chunk drain.
                if (q == 0u)
                    WaitFlag<HardEvent::MTE1_V>(4);
            }
            if (i > 0u) {
                uint32_t prev = i - 1u;
                uint32_t pp = prev & 1u;
                uint32_t pair = prev % nPairs;
                uint32_t nTile = prev / nPairs;
                uint8_t ae = static_cast<uint8_t>(nTile & 1u);
                uint32_t acc = (nTile & 1u) * 2048u;
                // This V -> FIX -> V chain also orders successive accumulator
                // VFs. Only the final half -> float cast needs a local V barrier.
                set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                WaitFlag<HardEvent::M_FIX>(static_cast<uint8_t>(pp));
                wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                FixL0cToUb_Direct(partialH[pp * 4096u], cL0[pp * 4096u], static_cast<uint16_t>(2u * B));
                set_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
                SetFlag<HardEvent::V_MTE1>(7);
                WaitFlag<HardEvent::V_MTE1>(7);

                auto* part = reinterpret_cast<__ubuf__ half*>(partialH.GetPhyAddr()) + pp * 4096u;
                auto* sm = reinterpret_cast<__ubuf__ half*>(smH.GetPhyAddr()) + (prev & 7u) * 1024u;
                if constexpr (kFp32Acc) {
                    if (pair == 0u && mte3Pending[ae]) {
                        WaitFlag<HardEvent::MTE3_V>(ae);
                        mte3Pending[ae] = false;
                    }
                    auto* dst = reinterpret_cast<__ubuf__ float*>(accF.GetPhyAddr()) + acc;
                    auto* gs = reinterpret_cast<__ubuf__ float*>(burstGsumF.GetPhyAddr()) + pair * 16u;
                    auto* sc = reinterpret_cast<__ubuf__ float*>(burstScaleF.GetPhyAddr()) + pair * 16u;
                    if (pair == 0u)
                        VfAccumAW4G128_Pair_H<0u>(dst, part, sm, gs, sc, B);
                    else if (pair + 1u < nPairs)
                        VfAccumAW4G128_Pair_H<1u>(dst, part, sm, gs, sc, B);
                    else
                        VfAccumAW4G128_Pair_H<2u>(dst, part, sm, gs, sc, B);
                } else {
                    VfDrainAW4G128_Pair_F16(reinterpret_cast<__ubuf__ half*>(accH.GetPhyAddr()) + acc, part, sm,
                                            sm + 512u,
                                            reinterpret_cast<__ubuf__ half*>(burstGsumH.GetPhyAddr()) + pair * 16u,
                                            reinterpret_cast<__ubuf__ half*>(burstScaleH.GetPhyAddr()) + pair * 16u, B,
                                            pair == 0u ? 1u : 0u);
                }
                if (pair + 1u == nPairs) {
                    if constexpr (!kFp32Acc) {
                        if (mte3Pending[ae])
                            WaitFlag<HardEvent::MTE3_V>(ae);
                        PipeBarrier<PIPE_V>();
                        Cast(tmpF[acc], accH[acc], RoundMode::CAST_NONE, static_cast<int32_t>(B * 256u));
                    }
                    SetFlag<HardEvent::V_MTE3>(ae);
                    WaitFlag<HardEvent::V_MTE3>(ae);
                    LocalTensor<float> result = kFp32Acc ? accF[acc] : tmpF[acc];
                    if (yStride == 256u) {
                        DataCopy(gSt[yBase], result, B * 256u);
                    } else {
                        DataCopyParams out{static_cast<uint16_t>(B), 32u, 0u,
                                           static_cast<uint16_t>((yStride - 256u) / 8u)};
                        DataCopy(gSt[yBase + nTile * 256u], result, out);
                    }
                    SetFlag<HardEvent::MTE3_V>(ae);
                    mte3Pending[ae] = true;
                }
            }
        }
        for (uint32_t e = 0u; e < 2u; ++e) {
            if (mte3Pending[e])
                WaitFlag<HardEvent::MTE3_V>(static_cast<uint8_t>(e));
        }
        for (uint8_t e = 0u; e < RING_N; ++e)
            WaitFlag<HardEvent::MTE1_MTE2>(e);
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);
        pmu[1] += GetSystemCycle() - start;
        if (!inUpdateCtx)
            XraySwitch(XRAY_FFN_SILU_NORM);
    }

#include "dec70_df2_attn.inl"
#include "dec70_df2_lm.inl"
#include "dec70_df2_phase.inl"
};

extern "C" __global__ __aicore__ void emoe_df2_fused(GM_ADDR w_bank, GM_ADDR aux_f32, GM_ADDR state_kv, GM_ADDR cmd,
                                                     GM_ADDR x_in, GM_ADDR lm_bank, GM_ADDR y_out, GM_ADDR workspace,
                                                     GM_ADDR tiling)
{
    int64_t tEntry = GetSystemCycle();
    (void)tiling; // Static layout; no ATC-generated tiling decoder required.
    Df2NativeCtx ctx;
    ctx.Init(w_bank, aux_f32, state_kv, cmd, x_in, lm_bank, y_out, tEntry);
    ctx.Run();
}
