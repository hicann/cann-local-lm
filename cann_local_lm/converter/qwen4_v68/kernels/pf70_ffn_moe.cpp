// OMC 4 (Wave-2 Perf v10):
// - Front (m512 L1-resident + 3-pipe 4xM=32 W8_G256):
//   * downProjectF16: m512 L1 AccH (ZERO Phase GM!), dual-event A8 ping-pong (EVENT_ID2/3), 4xM=32 W8_G256
//   * injectGateF16: 4-row k-outer 128-wide .f16 Reg::Mula + BlockReduceSum<half/float>
//   * upMixAndPublishF16: ct-outer m512 L0B-stationary, dual async ACC0/ACC1 MTE3 + XN0/XN1 MTE2,
//     fused single-pass L1-buffered publishA2AndGate (shGate + MaxRow + Gate + S2 + ping-pong A2!)
//   * sharedAll: m512 SLC-hot ResGu + L1-resident ResAct + 1x L0A shared_down + double-buffered FP32 write-out
// - Routed SymW4 (opt0=1) & Lossless t00574080 W3_G128_MTAIL (opt0=3):
//   * 4-Pipe Overlapped 4-Group Fused Ping-Pong M=16 Engine (gu4GrpLoop64 + down4GrpM64Step) + software-pipelined VLDI
//   * 100% L1-resident routedTile160/routedTile224 (SymW4) & routedTile160W3 (W3) — ZERO ResGu GM, ZERO 4x RI reloads!
//   * Cube MMAD.s8 w3ComputeGsumIn + batched 4-tile w3PackMDown4Tiles + M=128 Cube MMAD.f162f16 M_Down!
#include "pf70_m6_hc.h"

namespace {
namespace pf70m6 {
#include "pf70_ffn_w3_isa.inl"
struct Experts : Hyper {
    U fnBankMiB;
#include "pf70_ffn_front_down.inl"
#include "pf70_ffn_front_up.inl"
#include "pf70_ffn_shared_w8.inl"
    __aicore__ inline void front(bool isW3 = false, U mode = 0, bool isAw4 = false)
    {
        const U w4Ch = isAw4 ? W4Aw4 : W4;
        U gu = capacity * (isW3 ? W3Exp : 1622016u) + (layer % 4 == 3 ? 96u : 128u) * w4Ch;
        U downW = gu + 16 * W8;
        U norm = downW + 8 * W8 + 32768 + 32 * W8 + 65536;
        U mixDown = norm + 32768, inj = mixDown + 16 * W8, mixUp = inj + 65536, shg = mixUp + 16 * W8;
        if (mode == 2) {
            sharedAll(gu, downW, shg + 8192, 2);
            return;
        }
        if (!(opt1 & 1u))
            prepareFast(norm);
        downProjectF32(mixDown);
        injectGateF16(inj);
        upMixAndPublishF16(mixUp, shg);
        sharedAll(gu, downW, shg + 8192, mode);
    }

#include "pf70_ffn_post248.inl"
#include "pf70_ffn_routed_symw4.inl"
#include "pf70_ffn_routed_w3.inl"
    // Stage P1-C: single-window (opt0=1/3) or persistent 1-call-per-wave doorbell loop (opt0=5/6).
    // Mailbox in meta[Unused] (work + Meta + 6064 KiB): DB_IN[wi] @ +0 KiB + wi*64, DB_OUT[wi] @ +4 KiB + wi*64.
    __aicore__ inline bool window(bool isW3 = false, bool loopMode = false)
    {
        if (isW3)
            w3BuildOnesL1();
        const U origValid = valid, origPadded = padded, origOpt1 = opt1, origOpt2 = opt2;
        fnBankMiB = 296u;
        const U nW = loopMode ? opt2 : 1u;
        if (!nW || (loopMode && nW > 64u))
            return false;
        const U tickBase = 0x5A000000u | ((nonce & 0xFFFFu) << 8u);
        for (U step = 0u; step < nW; ++step) {
            const U wantTick = tickBase | (step + 1u);
            U dbTicks = 0u;
            GM_ADDR dbIn = work + Meta + 6064u * KiB + step * 64u;
            GM_ADDR dbOut = work + Meta + 6068u * KiB + step * 64u;
            if (loopMode) {
                const uint64_t beforeDb = GetSystemCycle();
                const uint64_t waitLimit = beforeDb + 960000ULL; // 150 ms cap (<< 1.0s watchdog, ZERO DCCI!)
                bool ready = false;
                for (U st = 0u; st < 256000000u; st += 64u) {
                    auto p = control(dbIn, 64u);
                    const U got = p[0];
                    if (got == wantTick) {
                        opt1 = p[1];
                        valid = p[2];
                        padded = p[3];
                        opt2 = p[4];
                        const U fnId = p[5];
                        // A2 [224,232) stays live through the last Pack. A4 [232,248)
                        // is retired. Only the even half of [416,448) fits work_gm.
                        const U pair = fnId - 0x464e3200u;
                        if (pair < 3u)
                            fnBankMiB = 128u + 32u * pair;
                        else if (pair < 5u)
                            fnBankMiB = 352u + 32u * (pair - 3u);
                        else if (pair == 5u)
                            fnBankMiB = 416u - 16u * opt1;
                        else if (fnId == 0x464e3400u)
                            fnBankMiB = 232u - 16u * opt1;
                        else if (fnId == 0x464e3136u)
                            fnBankMiB = 192u;
                        else
                            fnBankMiB = 296u;
                        ready = true;
                        break;
                    }
                    if (got == 0xDEADBEEFu)
                        break;
                    if (((st >> 6u) & 255u) == 255u && GetSystemCycle() > waitLimit)
                        break;
                }
                dbTicks = U(GetSystemCycle() - beforeDb);
                if (!ready) {
                    valid = origValid;
                    padded = origPadded;
                    opt1 = origOpt1;
                    opt2 = origOpt2;
                    fnBankMiB = 296u;
                    return false;
                }
            }
            bool ok = !(opt1 > 1 || !opt2 || opt2 > capacity || padded % 16);
            U rows = 0, real = 0;
            bool carry119 = false;
            U reuse120 = 0u;
            if (ok)
                for (U i = 0; i < opt2; ++i) {
                    const bool hasNext = (i + 1u < opt2);
                    auto f = control(work + Meta + (5920 + 64 * opt1) * KiB + (i / 2) * 32, 64u) + (i % 2) * 4;
                    U slot = f[0], first = f[1], count = f[2], extent = f[3];
                    U nSlot = f[4], nFirst = f[5], nCount = f[6], nExtent = f[7];
                    if (slot > capacity - 1 || first != rows || !count || count > padded - rows ||
                        extent != ((count + 15) & ~15u) || extent > padded - rows) {
                        ok = false;
                        break;
                    }
                    if (isW3) {
                        if (extent <= 64) {
                            if (extent == 16)
                                routedTileW3<16>(slot, first);
                            if (extent == 32)
                                routedTileW3<32>(slot, first);
                            if (extent == 48)
                                routedTileW3<48>(slot, first);
                            if (extent == 64)
                                routedTileW3<64>(slot, first);
                        } else if (extent <= 160) {
                            U next119 = 0u, slot119 = 0u;
                            if (hasNext && nSlot < capacity && nFirst == first + extent && nCount &&
                                nCount <= padded - first - extent && nExtent == ((nCount + 15u) & ~15u) &&
                                nExtent > 64u && nExtent <= 160u && nExtent <= padded - first - extent) {
                                next119 = nExtent;
                                slot119 = nSlot;
                            }
                            routedTile160W3(slot, first, extent, carry119, next119, slot119);
                            carry119 = (next119 != 0u);
                        } else if (extent <= 224) {
                            routedTile224W3(slot, first, extent);
                        } else {
                            U next120 = 0u, slot120 = 0u;
                            if (extent <= 736u && hasNext && nSlot < capacity && nFirst == first + extent && nCount &&
                                nCount <= padded - first - extent && nExtent == ((nCount + 15u) & ~15u) &&
                                nExtent >= 240u && nExtent <= 736u && nExtent <= padded - first - extent) {
                                next120 = 1u;
                                slot120 = nSlot;
                            }
                            routedFragmentWideW3(slot, first, extent, reuse120, next120, slot120);
                            reuse120 = next120;
                        }
                    } else {
                        if (extent <= 64) {
                            if (extent == 16)
                                routedTile<16>(slot, first);
                            if (extent == 32)
                                routedTile<32>(slot, first);
                            if (extent == 48)
                                routedTile<48>(slot, first);
                            if (extent == 64)
                                routedTile<64>(slot, first);
                        } else if (extent <= 160) {
                            routedTile160(slot, first, extent);
                        } else if (extent <= 224) {
                            routedTile224(slot, first, extent);
                        } else {
                            routedFragmentWide(slot, first, extent);
                        }
                    }
                    rows += extent;
                    real += count;
                }
            if (ok && (rows != padded || real != valid))
                ok = false;
            if (loopMode) {
                Duplicate(ub.ReinterpretCast<U>()[Control / 4], ok ? wantTick : 0xDEAD0001u, 8);
                Duplicate(ub.ReinterpretCast<U>()[Control / 4 + 8], dbTicks, 8);
                vectorDone();
                write(dbOut, Control, 64);
                (void)control(dbOut, 64u);
            }
            if (!ok) {
                valid = origValid;
                padded = origPadded;
                opt1 = origOpt1;
                opt2 = origOpt2;
                fnBankMiB = 296u;
                return false;
            }
        }
        valid = origValid;
        padded = origPadded;
        opt1 = origOpt1;
        opt2 = origOpt2;
        fnBankMiB = 296u;
        return true;
    }
    __aicore__ inline bool run()
    {
        fnBankMiB = 296u;
        const bool isW3Op = (opt0 == 2u || opt0 == 3u || opt0 == 5u || (opt0 == 4u && ((opt1 & 2u) != 0u)));
        const U minCap = isW3Op ? 128u : 192u;
        if (layer >= 40 || padded > 4096 || opt0 > 6 || (capacity != 256 && (capacity < minCap || capacity > 224)))
            return false;
        LoadFbufOnce();
        if (opt0 == 1)
            return window(false, false);
        if (opt0 == 3)
            return window(true, false);
        if (opt0 == 5)
            return window(true, true);
        if (opt0 == 6)
            return window(false, true);
        if (opt0 == 4) {
            if (start % 128 || !valid || start > 4096 - valid || padded != ((valid + 127) & ~127u) || (opt1 & ~7u) ||
                opt2 > 1)
                return false;
            bool fused = (opt1 & 1u) != 0u, isW3 = (opt1 & 2u) != 0u, isAw4 = (opt1 & 4u) != 0u;
            U expStride = isW3 ? W3Exp : 1622016u;
            U dW4 = isAw4 ? W4Aw4Delta : 0u;
            U normOff = capacity * expStride + (layer % 4 == 3 ? (16146432u + 96u * dW4) : (20471808u + 128u * dW4));
            if (opt2 == 0)
                normOff += 32768u + 32u * W8 + 65536u;
            post248(normOff, fused);
            return true;
        }
        if (start % 128 || start > 262136u - valid || padded != ((valid + 127) & ~127u) || (opt1 & ~3u) || opt2 > 2)
            return false;
        front(opt0 == 2, opt2, (opt1 & 2u) != 0u);
        return true;
    }
};
} // namespace pf70m6
} // namespace

extern "C" __global__ __aicore__ void pf70_ffn_moe(GM_ADDR cmd, GM_ADDR bank, GM_ADDR pf70_work_gm, GM_ADDR result,
                                                   GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace AscendC;
    uint64_t enter = GetSystemCycle();
    LocalTensor<uint8_t> ub(TPosition::VECCALC, 0, 131072);
    LocalTensor<uint8_t> l1(TPosition::A1, 0, 1040384);
    LocalTensor<uint8_t> a(TPosition::A2, 0, 65536);
    LocalTensor<uint8_t> b(TPosition::B2, 0, 65536);
    LocalTensor<uint8_t> c(TPosition::CO1, 0, 131072);
    pf70m6::Experts op;
    op.ub = ub;
    op.l1 = l1;
    op.a = a;
    op.b = b;
    op.c = c;
    bool ok = op.begin(cmd, bank, pf70_work_gm) && op.run();
    op.finish(result, enter, ok);
}
