// OMC 3 (M_Q=128 (16 tok x 8 Q-heads) Ping-Pong ND2NZ FlashAttention-2 + Ping-Pong MTE3_S Probs
// + Direct WholeReduceMax/Sum<half> + Cube-Hidden Sparse/Dense Mask + 128-wide .f16 Gate/Quant/W8/AO).
// Command (LE u32): PFQ3, start, valid, layer, capacity, generation, nonce,
// sparse_flags (bit0=sparse, bit1=aoSkipInject, bit2=aoTo248, bit3=w3Trunk),
// sub_ctrl: bits[2:0]=subMode. Bit 12 selects packed c5 (word 9=count)
// or long c6 (word 9 high half=free-block rank). Legacy commands leave it clear.
#include "pf70_common_isa.h"

namespace {
using namespace pf70isa;
constexpr U Gated = 128 * MiB, Ao = 192 * MiB, X = 224 * MiB, Act = 232 * MiB;
constexpr U Ap = 248 * MiB, Workspace = Ap + 72 * MiB, Meta = 344 * MiB;
constexpr U Sc2 = Meta + 16 * KiB, Sc4 = Meta + 32 * KiB, Inj = Meta + 1088 * KiB, Status = Meta + 6048 * KiB;
constexpr U QsaDbOut = Meta + 6084 * KiB, QsaDbIn = Meta + 6088 * KiB;
constexpr U Qidx = 192 * KiB, Score = 256 * KiB, Selected = 1408 * KiB, TileActive = 1728 * KiB, SelectedT = 1792 * KiB;
constexpr U QidxH = 2560 * KiB, IdxTmp = 6656 * KiB;
static_assert(Qidx == 64 * 768 * 4 && Score + 4608 * 256 == Selected && TileActive + 144 * 32 <= SelectedT);
static_assert(SelectedT + 144 * 4096 <= QidxH && QidxH + 4096 * 512 * 2 <= IdxTmp &&
              IdxTmp + 4096 * 512 * 4 <= 24 * MiB);

// Attention L1 (KiB): 4 Q[128,256] ZZ (256K), 4 OutH[128,256] FP16 (256K),
// Ping-Pong K0/V0 (128K) + K1/V1 (128K), 4 P[128,128] NZ (128K), MaskL1[64,128] (16K) = 912 KiB <= 1008 KiB!
constexpr U OutH = 256 * KiB, K0 = 512 * KiB, V0 = 576 * KiB, K1 = 640 * KiB, V1 = 704 * KiB, Probs = 768 * KiB,
            MaskL1 = 896 * KiB;
constexpr U Wslot = 528 * KiB, AoAccL1 = 784 * KiB;
static_assert(MaskL1 + 16384 <= 1008 * KiB && AoAccL1 + 128 * KiB <= 1008 * KiB);

// Index phase L1: 4x16K NZ Q panels [0..64K), Ping-Pong 64K ZN B0/B1 [64K..192K), L1 FP16 Score [192K..768K) (ALL 4608
// blocks!).
constexpr U IndexB = 64 * KiB, IndexB1 = 128 * KiB, ScoreL1 = 192 * KiB, MaxL1Blocks = 4608;
static_assert(IndexB1 + 65536 <= ScoreL1 && ScoreL1 + MaxL1Blocks * 128 <= 1008 * KiB);

// UB aliases by phase. [0..64K) Ping-Pong S0/S1 (Phase 1) or PV (Phase 2);
// [64K..96K) RedH/RedF/MaskH (Phase 1) or OutPing0/1 (Phase 2); [96K..127K) persistent!
constexpr U D = 32 * KiB, T = 64 * KiB, Tmp = 96 * KiB;
constexpr U RedH = 64 * KiB, RedF = 68 * KiB, MaskH = 76 * KiB, MaskF = 64 * KiB;
constexpr U OutPing0 = 64 * KiB, OutPing1 = 80 * KiB;
constexpr U Mall = 96 * KiB, Lall = 98 * KiB, WoHall = 100 * KiB, WnHall = 101 * KiB, NegMsH = 102 * KiB;
constexpr U WoF = 104 * KiB, WnF = WoF + 512, MsF = WnF + 512, SelT0 = 106 * KiB, SelT1 = 110 * KiB;
constexpr U Bits = 120 * KiB, Factor = 124 * KiB;
static_assert(RedF + 4608 <= MaskH && MaskH + 4096 <= OutPing1 && OutPing1 + 16384 <= Mall);
static_assert(MsF + 512 <= SelT0 && SelT1 + 4096 <= Bits && Bits + 4096 <= Factor && Factor + 256 <= Health);

constexpr U SelectedH = IdxTmp, PanelGatedH = 12 * MiB, HostMask = 14 * MiB, HostMaskPanelStride = 144u * 256u;
constexpr U HostMaskSlotStride = 2560u * KiB, HostTileActOffset = 2304u * KiB, HostTileActPanelStride = 2560u;
static_assert(SelectedH + 4608 * 128 <= PanelGatedH && PanelGatedH + 16 * 32768 <= HostMask &&
              HostMask + 2u * HostMaskSlotStride <= 24 * MiB && 64u * HostMaskPanelStride <= HostTileActOffset &&
              HostTileActOffset + 64u * HostTileActPanelStride <= HostMaskSlotStride);
// Packed c5: each half of the ten KV slots is one K plane followed by one V plane.
// 16 groups x two panels. The idle score scratch holds up to 256 transposed tiles.
constexpr U BatchDesc = HostMaskSlotStride - 512u, BatchPanels = 32u;
static_assert(BatchPanels * 65536u <= HostTileActOffset && HostTileActOffset + BatchPanels * 4096u <= BatchDesc);
static_assert(Score + 256u * 4096u <= TileActive && SelectedH + 256u * 4096u <= PanelGatedH);
constexpr U GateO = 16 * KiB, ActSlot0 = Bits + 3072, ActSlot1 = Bits + 3200;
constexpr U W4 = 135168, W4Aw4 = 139264, W8 = 132096, Context = 18432;
constexpr U QnormOffset = 441653248 - 2048 - 256 * 1622016;
constexpr float Empty = -3.40282346e38f;
constexpr float MaskAddVal = -32000.f;
constexpr float Ln8 = 2.07944154f;
constexpr U SubPmuMagic = 0x51534131u;
constexpr Reg::CastTrait PackF32ToF16{Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                      RoundMode::CAST_RINT};

__simd_callee__ inline void brc(F& x, Floats src) { Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(x, src); }
__simd_callee__ inline void brcH(Reg::RegTensor<half>& x, __ubuf__ half* src)
{
    Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(x, src);
}

struct Qsa : Core {
    GM_ADDR work;
    GM_ADDR pd;
    GM_ADDR weights;
    GM_ADDR side;
    GM_ADDR kv;
    GM_ADDR blk;
    GM_ADDR raw;
    GM_ADDR ws;
    U sparse, skipInject, aoTo248, w3Trunk, kv4Window, aw4Attn, subMode, mLo, mHi, gLo, gHi, uPastBlks;
    U kvSlot, hostMaskSlot, passCtrl, batchCount, maskPanel, scoreRank;
    GM_ADDR kvV;
    GM_ADDR selTiles;
    uint64_t tIdx, tScore, tSel, tQ8, tKey, tAtt, tGate;

    __aicore__ inline U qnormOff() const { return QnormOffset + (aw4Attn ? 104u * 4096u : 0u); }

    __aicore__ inline GM_ADDR plane(U p, U m) { return work + Ap + (4096 * p + m) * 512; }
    __aicore__ inline GM_ADDR gated(U head, U m) { return work + Gated + (4096 * head + m) * 1024; }
    __aicore__ inline uint64_t mark()
    {
        PipeBarrier<PIPE_ALL>();
        return GetSystemCycle();
    }

    __aicore__ inline __ubuf__ U* control(GM_ADDR src, U bytes)
    {
        copy_gm_to_ubuf(ptr(126 * KiB), src, 0, 1, bytes / 32, 0, 0);
        edge<HardEvent::MTE2_S>();
        return reinterpret_cast<__ubuf__ U*>(ptr(126 * KiB));
    }

    __aicore__ inline bool init(GM_ADDR cmd, GM_ADDR bank, GM_ADDR state, GM_ADDR arena)
    {
        work = arena;
        pd = state;
        ws = work + Workspace;
        tIdx = tScore = tSel = tQ8 = tKey = tAtt = tGate = 0;
        copy_gm_to_ubuf(ptr(0), cmd, 0, 1, 2, 0, 0);
        edge<HardEvent::MTE2_S>();
        auto u = ub.ReinterpretCast<U>();
        start = u.GetValue(1);
        valid = u.GetValue(2);
        layer = u.GetValue(3);
        capacity = u.GetValue(4);
        generation = u.GetValue(5);
        nonce = u.GetValue(6);
        U spWord = u.GetValue(7);
        sparse = spWord & 1u;
        skipInject = (spWord >> 1) & 1u;
        aoTo248 = (spWord >> 2) & 1u;
        w3Trunk = (spWord >> 3) & 1u;
        kv4Window = (spWord >> 4) & 1u;
        aw4Attn = (spWord >> 5) & 1u;
        U subWord = u.GetValue(8);
        subMode = subWord & 7u;
        const U useRange = (subWord >> 11u) & 1u;
        mLo = useRange ? (((subWord >> 16u) & 0x7Fu) * 64u) : ((subWord >> 16u) * 128u);
        mHi = useRange ? (((subWord >> 23u) & 0x7Fu) * 64u) : valid;
        const U useKvSlot = (subWord >> 3) & 1u;
        kvSlot = useKvSlot ? ((subWord >> 4) & 15u) : (layer >> 2);
        hostMaskSlot = (subWord >> 8) & 1u;
        passCtrl = (subWord >> 9) & 3u;
        gLo = u.GetValue(9);
        gHi = u.GetValue(10);
        uPastBlks = u.GetValue(11);
        const bool extended = (subWord & 4096u) != 0u;
        batchCount = 0u;
        maskPanel = 0u;
        scoreRank = 492u;
        if (extended) {
            if (!kv4Window || !sparse || start < 32768u)
                return false;
            if (subMode == 5u) {
                if (!useKvSlot || kvSlot != 5u * hostMaskSlot || passCtrl || !gLo || gLo > 16u || gHi || uPastBlks)
                    return false;
                batchCount = gLo;
            } else if (subMode == 6u) {
                scoreRank = gLo >> 16u;
                gLo &= 65535u;
                if (!scoreRank || scoreRank > 492u)
                    return false;
            } else
                return false;
        }
        const U minCap = w3Trunk ? 128u : 192u;
        const U maxStart = kv4Window ? 262136u : 18424u;
        if (u.GetValue(0) != 0x33514650 || start % 64 || !valid || valid > 4096 || start > maxStart - valid ||
            layer >= 40 || layer % 4 != 3 || (capacity != 256 && (capacity < minCap || capacity > 224)) ||
            !generation || !nonce || (spWord > 63u) || (aoTo248 && !skipInject) ||
            (kv4Window && subMode != 1u && subMode != 3u && subMode != 5u && subMode != 6u) || (subWord & 0xE000u) ||
            (subMode > 6u) ||
            (useRange && ((subMode != 2u && subMode != 4u) || (subWord >> 30u) || mLo > mHi || mHi > valid)) ||
            (!useRange && (mLo > valid || (subMode != 2u && subMode != 4u && mLo))) ||
            (subMode != 5u && (useKvSlot || hostMaskSlot || passCtrl)) || (kvSlot >= 10u))
            return false;
        if (u.GetValue(12) | u.GetValue(13) | u.GetValue(14) | u.GetValue(15))
            return false;
        if (batchCount) {
            // Each group is validated before its first DMA in runGatheredBatch.
            gLo = 0u;
        } else if (subMode == 5u) {
            const bool pastOnly = (passCtrl == 1u || passCtrl == 2u);
            if (!kv4Window || !sparse || (gLo % 64u) || gLo >= gHi || gHi > valid || (gHi != valid && (gHi % 64u)) ||
                (passCtrl && (gHi - gLo) > 64u) || uPastBlks < 544u || (uPastBlks % 32u) ||
                uPastBlks * 4u + (pastOnly ? 0u : (gHi - gLo)) > Context)
                return false;
        } else if (subMode == 6u) {
            if (!kv4Window || !sparse || gLo < 525u || gLo > 65536u || !gHi || gHi > 2048u || uPastBlks)
                return false;
        } else if (gLo | gHi | uPastBlks) {
            return false;
        }
        padded = (valid + 127) & ~127u;
        uint64_t expStride = w3Trunk ? 1277952ULL : 1622016ULL;
        weights = bank + static_cast<uint64_t>(capacity) * expStride;
        U i = layer >> 2;
        kv = pd + 46137344 * 4 + (subMode == 5u ? kvSlot : i) * Context * 2048;
        kvV = kv + (batchCount ? 5u : 1u) * Context * 1024u;
        selTiles = ws + (batchCount ? Score : SelectedT);
        if (sparse) {
            side = pd + 796 * MiB;
            copy_gm_to_ubuf(ptr(64), side, 0, 1, 2, 0, 0);
            edge<HardEvent::MTE2_S>();
            if (u.GetValue(16) != 0x58444951 || u.GetValue(17) != 1 || u.GetValue(18) != 10 || u.GetValue(19) != 10 ||
                u.GetValue(20) != 4 || u.GetValue(21) != 1 || u.GetValue(22) != 128 || u.GetValue(23) != 64 ||
                u.GetValue(24) != 4 || u.GetValue(25) != 2048 || u.GetValue(26) != 640 || u.GetValue(27) != 768 ||
                u.GetValue(28) != 2048 || u.GetValue(29) != 1586176 || u.GetValue(30) != 10000000 ||
                u.GetValue(31) != 1)
                return false;
            side += 64 + i * 1586176;
            raw = pd + 212860928 * 4 + i * 8192;
            blk = pd + 213123072 * 4 + i * 4608 * 256;
        }
        return true;
    }

#include "pf70_qsa_index_prep.inl"
#include "pf70_qsa_select_q8.inl"
#include "pf70_qsa_score_256k.inl"
#include "pf70_qsa_attn128.inl"
#include "pf70_qsa_attn64_panels.inl"
#include "pf70_qsa_ao_proj.inl"

    // Stage P1-E: 3-in-1 Persistent Doorbell (publishKV+idx -> ring Host -> panels -> wait Host -> residual)
    __aicore__ inline bool window(uint64_t& caches, uint64_t& quantTicks, uint64_t& packed, uint64_t& exit)
    {
        publishKV();
        caches = mark();
        if (sparse) {
            publishIndexAll();
            tIdx += mark() - caches;
        }
        const U tickBase = 0x5C000000u | ((nonce & 0xFFFFu) << 8u);
        Duplicate(ub.ReinterpretCast<U>()[0], tickBase | 1u, 16);
        vectorDone();
        write(work + QsaDbOut, 0, 64);
        (void)control(work + QsaDbOut, 64u);
        if (mLo < mHi)
            panels(quantTicks, false, mLo, mHi);
        const U wantRes = tickBase | 0x80u;
        const uint64_t waitLimit = GetSystemCycle() + 4480000ULL;
        bool ready = false;
        for (U st = 0u; st < 256000000u; st += 64u) {
            auto p = control(work + QsaDbIn, 64u);
            const U got = p[0];
            if (got == wantRes) {
                ready = true;
                break;
            }
            if (got == 0xDEADBEEFu)
                break;
            if (((st >> 6u) & 255u) == 255u && GetSystemCycle() > waitLimit)
                break;
        }
        packed = mark();
        if (!ready) {
            exit = packed;
            return false;
        }
        residual();
        exit = mark();
        return true;
    }
};
} // namespace

extern "C" __global__ __aicore__ void pf70_qsa_ao(GM_ADDR cmd, GM_ADDR bank, GM_ADDR pd_state_gm, GM_ADDR pf70_work_gm,
                                                  GM_ADDR result, GM_ADDR, GM_ADDR)
{
    LocalTensor<uint8_t> ub(TPosition::VECCALC, 0, 131072);
    LocalTensor<uint8_t> l1(TPosition::A1, 0, 1040384);
    LocalTensor<uint8_t> a(TPosition::A2, 0, 65536);
    LocalTensor<uint8_t> b(TPosition::B2, 0, 65536);
    LocalTensor<uint8_t> c(TPosition::CO1, 0, 131072);
    Qsa op;
    op.ub = ub;
    op.l1 = l1;
    op.a = a;
    op.b = b;
    op.c = c;
    set_loop3_para(1ULL);
    set_fmatrix_b(128ULL | (1ULL << 16));
    if (op.init(cmd, bank, pd_state_gm, pf70_work_gm)) {
        op.fill(Health, 0, 64);
        auto enter = op.mark();
        op.LoadFbufOnce();
        uint64_t caches = enter, packed = enter, exit = enter, quantTicks = 0;
        if (op.subMode == 0u) {
            op.publishKV();
            caches = op.mark();
            op.panels(quantTicks, true, 0u, op.valid);
            packed = op.mark();
            op.residual();
            exit = op.mark();
        } else if (op.subMode == 1u) {
            op.publishKV();
            caches = op.mark();
            if (op.sparse)
                op.publishIndexAll();
            packed = op.mark();
            exit = packed;
            if (op.sparse)
                op.tIdx += packed - caches;
        } else if (op.subMode == 2u) {
            caches = enter;
            op.panels(quantTicks, false, op.mLo, op.mHi);
            packed = op.mark();
            exit = packed;
        } else if (op.subMode == 3u) {
            caches = enter;
            packed = enter;
            op.residual();
            exit = op.mark();
        } else if (op.subMode == 5u) {
            caches = enter;
            if (op.batchCount)
                op.runGatheredBatch(quantTicks);
            else
                op.panelsGathered(quantTicks);
            packed = op.mark();
            exit = packed;
        } else if (op.subMode == 6u) {
            caches = enter;
            op.score256kS8();
            packed = op.mark();
            exit = packed;
        } else {
            if (!op.window(caches, quantTicks, packed, exit))
                op.fill(Health, 1, 64);
        }
        uint64_t attnTicks = (packed - caches) > quantTicks ? (packed - caches - quantTicks) : 0;
        auto tick = ub.ReinterpretCast<U>();
        Duplicate(tick[0], U(caches - enter), 8);
        Duplicate(tick[8], U(attnTicks), 8);
        Duplicate(tick[16], U(quantTicks), 8);
        Duplicate(tick[24], U(exit - packed), 8);
        Duplicate(tick[32], SubPmuMagic, 8);
        Duplicate(tick[40], U(op.tIdx), 8);
        Duplicate(tick[48], U(op.tScore), 8);
        Duplicate(tick[56], U(op.tSel), 8);
        Duplicate(tick[64], U(op.tQ8), 8);
        Duplicate(tick[72], U(op.tKey), 8);
        Duplicate(tick[80], U(op.tAtt), 8);
        Duplicate(tick[88], U(op.tGate), 8);
        vectorDone();
        auto srcU = reinterpret_cast<__ubuf__ U*>(op.ptr(0));
        __VEC_SCOPE__
        {
            U n = 64;
            Mask all = Reg::UpdateMask<U>(n), m;
            I lane, idx, k, c;
            Index vals;
            Reg::Arange<int32_t>(lane, 0);
            Reg::ShiftRights(idx, lane, int16_t(3), all);
            Reg::Muls(idx, idx, 8, all);
            Reg::Duplicate(c, 7, all);
            Reg::Compare<int32_t, CMPMODE::EQ>(m, lane, c, all);
            Reg::Duplicate(k, 32, all);
            Reg::Select(idx, k, idx, m);
            Reg::Duplicate(c, 9, all);
            Reg::Compare<int32_t, CMPMODE::GE>(m, lane, c, all);
            Reg::Duplicate(c, 16, all);
            Mask hi;
            Reg::Compare<int32_t, CMPMODE::LT>(hi, lane, c, all);
            Reg::Adds(k, lane, -4, all);
            Reg::Muls(k, k, 8, all);
            Reg::Select(k, k, idx, hi);
            Reg::Select(idx, k, idx, m);
            Reg::Duplicate(c, 32, all);
            Reg::Compare<int32_t, CMPMODE::LT>(m, lane, c, all);
            Reg::Duplicate(k, 0, all);
            Reg::Select(idx, idx, k, m);
            Reg::Gather(vals, srcU, (Index&)idx, all);
            Reg::StoreAlign(srcU + 128, vals, all);
        }
        vectorDone();
        op.write(result + 256, 512, 128);
        op.write(pf70_work_gm + Status + 256, 512, 128);
        op.complete(result + 384, enter, exit);
    } else
        op.fill(Health, 1, 64);
    op.write(result, Health, 256);
    op.write(pf70_work_gm + Status, Health, 256);
    PipeBarrier<PIPE_ALL>();
}
