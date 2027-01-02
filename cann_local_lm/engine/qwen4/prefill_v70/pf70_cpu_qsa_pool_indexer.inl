// Private modular unit included by pf70_cpu_qsa.h — do not include directly.

constexpr u64 kQnormOffset = 441653248ULL - 2048ULL - 256ULL * 1622016ULL;
constexpr u64 kKvOffBytes  = 46137344ULL * 4ULL;
constexpr u64 kBlkOffBytes = 213123072ULL * 4ULL;
constexpr u64 kCosOffBytes = 40894464ULL * 4ULL;
constexpr u64 kSinOffBytes = 41484288ULL * 4ULL;
constexpr u64 kGatedOffBytes = 128ULL * MiB;
constexpr u64 kActOffBytes = 232ULL * MiB;
constexpr u64 kApOffBytes  = 248ULL * MiB;
constexpr u64 kQidxHBytes  = 320ULL * MiB + 2560ULL * KiB;
constexpr u64 kHostMaskOffBytes = 320ULL * MiB + 14ULL * MiB;
constexpr u32 kHostMaskPanelStride = 144u * 256u;
constexpr u64 kHostMaskSlotStride  = 2560ULL * KiB;
constexpr u64 kHostTileActOffset   = 2304ULL * KiB;
constexpr u32 kHostTileActPanelStride = 2560u;
constexpr u64 kS6KZnOffBytes      = kGatedOffBytes + 0ULL;
constexpr u64 kS6KScOffBytes      = kGatedOffBytes + 8ULL * MiB;
constexpr u64 kS6QNzOffBytes      = kGatedOffBytes + 8ULL * MiB + 256ULL * KiB;
constexpr u64 kS6QScOffBytes      = kGatedOffBytes + 10ULL * MiB + 256ULL * KiB;
constexpr u64 kS6SurvMaskOffBytes = kGatedOffBytes + 12ULL * MiB;
constexpr u64 kSc4OffBytes = 344ULL * MiB + 32ULL * KiB;
constexpr float kLn8       = 2.07944154f;

inline void civacNoBar(const void *ptr, size_t bytes) noexcept {
#if defined(__aarch64__) && (defined(__linux__) || defined(__OHOS__))
    if (!ptr || !bytes) return;
    uintptr_t p = reinterpret_cast<uintptr_t>(ptr) & ~uintptr_t(63);
    uintptr_t e = reinterpret_cast<uintptr_t>(ptr) + bytes;
    for (; p < e; p += 64) asm volatile("dc civac, %0" :: "r"(p) : "memory");
#else
    (void)ptr; (void)bytes;
#endif
}

inline void civacBarrier() noexcept {
#if defined(__aarch64__) && (defined(__linux__) || defined(__OHOS__))
    asm volatile("dsb sy" ::: "memory");
#endif
}

template<class Pool, class Fn>
auto dispatchTop8Impl(Pool &pool, u32 items, u32 grain, Fn &&fn, int)
    -> decltype(pool.parallelForTop(items, grain, 8u, std::forward<Fn>(fn)), void()) {
    pool.parallelForTop(items, grain, 8u, std::forward<Fn>(fn));
}

template<class Pool, class Fn>
void dispatchTop8Impl(Pool &pool, u32 items, u32 grain, Fn &&fn, long) {
    if (items <= grain) { fn(0u, items); return; }
    std::atomic<u32> cursor{0u};
    pool.parallelFor(12u, [&](u32 tid, u32) {
        if (tid == 4u || tid == 5u || tid >= 10u) return;
        if (tid == 0u) csr::pinThreadCpu(18);
        for (;;) {
            u32 lo = cursor.fetch_add(grain, std::memory_order_relaxed);
            if (lo >= items) break;
            u32 hi = lo + grain < items ? lo + grain : items;
            fn(lo, hi);
        }
    });
}

template<class Pool, class Fn>
inline void dispatchTop8(Pool &pool, u32 items, u32 grain, Fn &&fn) {
    dispatchTop8Impl(pool, items, grain, std::forward<Fn>(fn), 0);
}

// Runtime-selectable extra-thread mode for Wave-7 heterogeneous KirinX90 work-stealing:
// 0: 8 Big physical only {18,16,14,12,10,8,6,4}
// 1: 8 Big + 4 Little physical {3,2,1,0} (12 threads, smart straggler reserve on Little)
// 2: 8 Big + 4 Prime SMT {19,17,15,13} (12 threads)
// 3: 8 Big + 4 Prime SMT {19,17,15,13} + 4 Little {3,2,1,0} (16 threads, default!)
// 4: 8 Big + 4 Prime SMT + 3 Mid SMT {11,9,7} + 4 Little {3,2,1,0} (19 threads; CPU 5 free for NPU/OS)
// 5: 8 Big + 4 Prime SMT + 3 Mid SMT {11,9,7} (15 threads; ZERO Little cores -> CPUs 0..3 & 5 free for NPU/OS!)
inline std::atomic<int> gQsaExtraMode{4};

// Persistent zero-idle-burn extra worker pool (parks immediately after join so 0% CPU burn outside QSA).
class QsaExtraPool {
    static constexpr u32 kMaxExtra = 11u;
    static constexpr int kExtraCpus[kMaxExtra] = {19, 17, 15, 13, 3, 2, 1, 0, 11, 9, 7};
    static constexpr bool kIsLittle[kMaxExtra] = {false, false, false, false, true, true, true, true, false, false, false};

    std::array<::cann_local_lm::qwen4::LargeStackThread, kMaxExtra> workers;
    std::mutex parkMtx;
    std::condition_variable parkCv;
    std::function<void(u32)> taskFn;
    std::atomic<u32> *sharedLo = nullptr;
    std::atomic<u32> *sharedHi = nullptr;
    u32 totalItems = 0u;
    u32 activeMask = 0u;
    u32 littleReserve = 24u;
    bool initialized = false;
    alignas(64) std::atomic<u64> epoch{0};
    alignas(64) std::atomic<u32> doneCount{0};
    alignas(64) std::atomic<u32> sleeping{0};
    alignas(64) std::atomic<bool> stop{false};
    alignas(64) std::atomic<bool> parked{true};

    // Double-ended lock-free steal: Big+SMT threads claim heaviest tasks from the top (hiCursor--),
    // while Little cores claim lightest tasks from the bottom (loCursor++) ONLY while plenty of
    // runway (hi - lo > littleReserve) remains, guaranteeing zero little-core tail stragglers!
    static inline bool claimHigh(std::atomic<u32> &loA, std::atomic<u32> &hiA, u32 &outTask) noexcept {
        for (;;) {
            u32 hi = hiA.load(std::memory_order_relaxed);
            u32 lo = loA.load(std::memory_order_relaxed);
            if (hi <= lo) return false;
            if (hiA.compare_exchange_weak(hi, hi - 1u, std::memory_order_relaxed)) {
                outTask = hi - 1u;
                return true;
            }
        }
    }
    static inline bool claimLow(std::atomic<u32> &loA, std::atomic<u32> &hiA, u32 reserve, u32 &outTask) noexcept {
        for (;;) {
            u32 lo = loA.load(std::memory_order_relaxed);
            u32 hi = hiA.load(std::memory_order_relaxed);
            if (lo + reserve >= hi) return false;
            if (loA.compare_exchange_weak(lo, lo + 1u, std::memory_order_relaxed)) {
                outTask = lo;
                return true;
            }
        }
    }

    void workerLoop(u32 idx) {
        csr::pinThreadCpu(kExtraCpus[idx]);
        const bool little = kIsLittle[idx];
        u64 seen = 0;
        for (;;) {
            for (;;) {
                if (stop.load(std::memory_order_acquire)) return;
                u64 cur = epoch.load(std::memory_order_acquire);
                if (cur != seen) { seen = cur; break; }
                if (parked.load(std::memory_order_acquire)) {
                    sleeping.fetch_add(1, std::memory_order_seq_cst);
                    {
                        std::unique_lock<std::mutex> lk(parkMtx);
                        parkCv.wait(lk, [&] {
                            return stop.load(std::memory_order_acquire) ||
                                   !parked.load(std::memory_order_acquire) ||
                                   epoch.load(std::memory_order_seq_cst) != seen;
                        });
                    }
                    sleeping.fetch_sub(1, std::memory_order_seq_cst);
                } else {
                    for (int k = 0; k < 4; ++k) csr::spinYield();
                }
            }
            if (stop.load(std::memory_order_acquire)) return;
            if ((activeMask >> idx) & 1u) {
                auto &loA = *sharedLo;
                auto &hiA = *sharedHi;
                const u32 res = littleReserve;
                u32 t = 0u;
                if (little) {
                    while (claimLow(loA, hiA, res, t)) taskFn(t);
                } else {
                    while (claimHigh(loA, hiA, t)) taskFn(t);
                }
            }
            doneCount.fetch_add(1, std::memory_order_release);
        }
    }

    void ensureInit() {
        if (initialized) return;
        initialized = true;
        for (u32 i = 0; i < kMaxExtra; ++i)
            workers[i] = ::cann_local_lm::qwen4::LargeStackThread([this, i] { workerLoop(i); });
    }

public:
    QsaExtraPool() = default;
    ~QsaExtraPool() {
        if (!initialized) return;
        {
            std::lock_guard<std::mutex> lk(parkMtx);
            parked.store(false, std::memory_order_release);
            stop.store(true, std::memory_order_seq_cst);
            epoch.fetch_add(1, std::memory_order_seq_cst);
        }
        parkCv.notify_all();
        for (auto &w : workers) if (w.joinable()) w.join();
    }
    QsaExtraPool(const QsaExtraPool&) = delete;
    QsaExtraPool &operator=(const QsaExtraPool&) = delete;

    static u32 modeToMask(int mode) noexcept {
        switch (mode) {
            case 1:  return 0x0F0u; // 4 Little {3,2,1,0}
            case 2:  return 0x00Fu; // 4 Prime SMT {19,17,15,13}
            case 3:  return 0x0FFu; // 4 Prime SMT + 4 Little
            case 4:  return 0x7FFu; // 4 Prime SMT + 4 Little + 3 Mid SMT
            case 5:  return 0x70Fu; // 4 Prime SMT + 3 Mid SMT (no Little)
            default: return 0u;     // 8 Big physical only
        }
    }

    template<class Pool, class Fn>
    void dispatch(Pool &cpu12, u32 nTasks, int mode, u32 reserve, Fn &&fn) {
        const u32 mask = (nTasks >= 8u) ? modeToMask(mode) : 0u;
        if (mask == 0u) {
            dispatchTop8(cpu12, nTasks, 1u, [&](u32 lo, u32 hi) {
                for (u32 rev = lo; rev < hi; ++rev) fn(nTasks - 1u - rev);
            });
            return;
        }
        ensureInit();
        alignas(64) std::atomic<u32> loCursor{0u};
        alignas(64) std::atomic<u32> hiCursor{nTasks};
        taskFn = [&](u32 t) { fn(t); };
        sharedLo = &loCursor;
        sharedHi = &hiCursor;
        totalItems = nTasks;
        activeMask = mask;
        littleReserve = reserve;
        doneCount.store(0u, std::memory_order_relaxed);
        parked.store(false, std::memory_order_release);
        epoch.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping.load(std::memory_order_seq_cst) > 0u) {
            std::lock_guard<std::mutex> lk(parkMtx);
            parkCv.notify_all();
        }
        dispatchTop8(cpu12, 8u, 1u, [&](u32, u32) {
            u32 t = 0u;
            while (claimHigh(loCursor, hiCursor, t)) fn(t);
        });
        while (doneCount.load(std::memory_order_acquire) < kMaxExtra) csr::spinYield();
        parked.store(true, std::memory_order_release);
        taskFn = {};
    }
};

inline QsaExtraPool &extraPool() {
    static QsaExtraPool pool;
    return pool;
}

inline float sigmoidScalar(float x) noexcept {
    x = x < -40.f ? -40.f : (x > 40.f ? 40.f : x);
    return 1.f / (1.f + std::exp(-x));
}

#if PF70_HAS_NEON
inline float32x4_t fastExpNeg4(float32x4_t x) noexcept {
    const float32x4_t vZero   = vdupq_n_f32(0.0f);
    const float32x4_t vMin    = vdupq_n_f32(-87.33654475f);
    const float32x4_t vInvLn2 = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t vNegL2H = vdupq_n_f32(-0.693145751953125f);
    const float32x4_t vNegL2L = vdupq_n_f32(-1.428606765330187e-06f);
    uint32x4_t under = vcltq_f32(x, vMin);
    x = vminq_f32(vmaxq_f32(x, vMin), vZero);
    float32x4_t kf = vrndnq_f32(vmulq_f32(x, vInvLn2));
    float32x4_t r  = vfmaq_f32(x, kf, vNegL2H);
    r              = vfmaq_f32(r, kf, vNegL2L);
    float32x4_t p  = vdupq_n_f32(1.3888889e-3f);
    p = vfmaq_f32(vdupq_n_f32(8.3333336e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1666668e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000000e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0000000e+0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0000000e+0f), p, r);
    int32x4_t ki = vcvtnq_s32_f32(kf);
    int32x4_t pow2 = vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23);
    float32x4_t res = vmulq_f32(p, vreinterpretq_f32_s32(pow2));
    return vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(res), under));
}

inline float32x4_t fastSigmoid4(float32x4_t x) noexcept {
    const float32x4_t vOne  = vdupq_n_f32(1.0f);
    const float32x4_t vZero = vdupq_n_f32(0.0f);
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-40.0f)), vdupq_n_f32(40.0f));
    float32x4_t e = fastExpNeg4(vnegq_f32(vabsq_f32(x)));
    return vdivq_f32(vbslq_f32(vcgeq_f32(x, vZero), vOne, e), vaddq_f32(vOne, e));
}
#endif

// RMSNorm + Split-Half RoPE + 0.0625f (1/sqrt(256)) Q-scale -> FP16 [256]
inline void normRotateScaleQ256(Half *__restrict__ dstH, const Half *__restrict__ srcH,
                                const float *__restrict__ w, const Half *__restrict__ wH,
                                const float *__restrict__ co, const float *__restrict__ sn) noexcept {
#if PF70_QSA_HAS_FP16_NEON
    alignas(64) float tmp0[64];
    float32x4_t s0 = vdupq_n_f32(0.f), s1 = vdupq_n_f32(0.f);
    float32x4_t s2 = vdupq_n_f32(0.f), s3 = vdupq_n_f32(0.f);
    const float16_t *sp = reinterpret_cast<const float16_t*>(srcH);
    for (u32 i = 0; i < 64; i += 16) {
        float16x8_t h0 = vld1q_f16(sp + i);
        float16x8_t h1 = vld1q_f16(sp + i + 8);
        float32x4_t f0 = vcvt_f32_f16(vget_low_f16(h0));
        float32x4_t f1 = vcvt_f32_f16(vget_high_f16(h0));
        float32x4_t f2 = vcvt_f32_f16(vget_low_f16(h1));
        float32x4_t f3 = vcvt_f32_f16(vget_high_f16(h1));
        vst1q_f32(tmp0 + i + 0,  f0);
        vst1q_f32(tmp0 + i + 4,  f1);
        vst1q_f32(tmp0 + i + 8,  f2);
        vst1q_f32(tmp0 + i + 12, f3);
        s0 = vfmaq_f32(s0, f0, f0);
        s1 = vfmaq_f32(s1, f1, f1);
        s2 = vfmaq_f32(s2, f2, f2);
        s3 = vfmaq_f32(s3, f3, f3);
    }
    for (u32 i = 64; i < 256; i += 16) {
        float16x8_t h0 = vld1q_f16(sp + i);
        float16x8_t h1 = vld1q_f16(sp + i + 8);
        float32x4_t f0 = vcvt_f32_f16(vget_low_f16(h0));
        float32x4_t f1 = vcvt_f32_f16(vget_high_f16(h0));
        float32x4_t f2 = vcvt_f32_f16(vget_low_f16(h1));
        float32x4_t f3 = vcvt_f32_f16(vget_high_f16(h1));
        s0 = vfmaq_f32(s0, f0, f0);
        s1 = vfmaq_f32(s1, f1, f1);
        s2 = vfmaq_f32(s2, f2, f2);
        s3 = vfmaq_f32(s3, f3, f3);
    }
    float ss = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    const float inv = 0.0625f / std::sqrt(ss * (1.f / 256.f) + 1.e-6f);
    const float32x4_t vInv = vdupq_n_f32(inv);
    float16_t *dp = reinterpret_cast<float16_t*>(dstH);
    for (u32 i = 0; i < 32; i += 4) {
        float32x4_t x = vmulq_f32(vmulq_f32(vld1q_f32(tmp0 + i),      vld1q_f32(w + i)),      vInv);
        float32x4_t y = vmulq_f32(vmulq_f32(vld1q_f32(tmp0 + i + 32), vld1q_f32(w + i + 32)), vInv);
        float32x4_t c = vld1q_f32(co + i);
        float32x4_t s = vld1q_f32(sn + i);
        float32x4_t rx = vfmsq_f32(vmulq_f32(x, c), y, s);
        float32x4_t ry = vfmaq_f32(vmulq_f32(y, c), x, s);
        vst1_f16(dp + i,      vcvt_f16_f32(rx));
        vst1_f16(dp + i + 32, vcvt_f16_f32(ry));
    }
    const float16x8_t vInvH = vdupq_n_f16(static_cast<float16_t>(inv));
    const float16_t *whp = reinterpret_cast<const float16_t*>(wH);
    for (u32 i = 64; i < 256; i += 16) {
        vst1q_f16(dp + i,     vmulq_f16(vmulq_f16(vld1q_f16(sp + i),     vld1q_f16(whp + i)),     vInvH));
        vst1q_f16(dp + i + 8, vmulq_f16(vmulq_f16(vld1q_f16(sp + i + 8), vld1q_f16(whp + i + 8)), vInvH));
    }
#else
    (void)wH;
    alignas(64) float tmp[256];
    float ss = 0.f;
    for (u32 i = 0; i < 256; ++i) {
        float x = float(srcH[i]);
        tmp[i] = x;
        ss += x * x;
    }
    const float inv = 0.0625f / std::sqrt(ss * (1.f / 256.f) + 1.e-6f);
    for (u32 i = 0; i < 256; ++i) tmp[i] *= w[i] * inv;
    for (u32 i = 0; i < 32; ++i) {
        float x = tmp[i], y = tmp[i + 32], c = co[i], s = sn[i];
        tmp[i]      = x * c - y * s;
        tmp[i + 32] = y * c + x * s;
    }
    for (u32 i = 0; i < 256; ++i) dstH[i] = Half(tmp[i]);
#endif
}

// Sparse Indexer (single-token fallback for mixed boundary around pos==2099)
inline void selectSparseBlocks508(uint16_t *__restrict__ selOut, const Half *__restrict__ q0,
                                  const Half *__restrict__ q1, const Half *__restrict__ q2,
                                  const Half *__restrict__ q3, const Half *__restrict__ kblk,
                                  u32 nBlocks) noexcept {
    alignas(64) float scores[4608];
    float hiOrig = 0.f;

#if PF70_QSA_HAS_FP16_NEON
    const float16_t *qp0 = reinterpret_cast<const float16_t*>(q0);
    const float16_t *qp1 = reinterpret_cast<const float16_t*>(q1);
    const float16_t *qp2 = reinterpret_cast<const float16_t*>(q2);
    const float16_t *qp3 = reinterpret_cast<const float16_t*>(q3);
    const float16_t *kbp = reinterpret_cast<const float16_t*>(kblk);
    const float16x8_t vZeroH = vdupq_n_f16(static_cast<float16_t>(0.f));

    auto hsumF16x8 = [](float16x8_t v) -> float {
        return vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(v)), vcvt_f32_f16(vget_high_f16(v))));
    };

    u32 b = 0;
    for (; b + 4 <= nBlocks; b += 4) {
        if (b + 8 <= nBlocks) {
            __builtin_prefetch(kbp + size_t(b + 4) * 128u, 0, 1);
            __builtin_prefetch(kbp + size_t(b + 6) * 128u, 0, 1);
        }
        const float16_t *k0 = kbp + size_t(b + 0) * 128u;
        const float16_t *k1 = kbp + size_t(b + 1) * 128u;
        const float16_t *k2 = kbp + size_t(b + 2) * 128u;
        const float16_t *k3 = kbp + size_t(b + 3) * 128u;
        float16x8_t c00 = vZeroH, c01 = vZeroH, c02 = vZeroH, c03 = vZeroH;
        float16x8_t c10 = vZeroH, c11 = vZeroH, c12 = vZeroH, c13 = vZeroH;
        float16x8_t c20 = vZeroH, c21 = vZeroH, c22 = vZeroH, c23 = vZeroH;
        float16x8_t c30 = vZeroH, c31 = vZeroH, c32 = vZeroH, c33 = vZeroH;
        for (u32 j = 0; j < 128; j += 8) {
            float16x8_t vk0 = vld1q_f16(k0 + j);
            float16x8_t vk1 = vld1q_f16(k1 + j);
            float16x8_t vk2 = vld1q_f16(k2 + j);
            float16x8_t vk3 = vld1q_f16(k3 + j);
            float16x8_t vq0 = vld1q_f16(qp0 + j);
            c00 = vfmaq_f16(c00, vq0, vk0); c01 = vfmaq_f16(c01, vq0, vk1);
            c02 = vfmaq_f16(c02, vq0, vk2); c03 = vfmaq_f16(c03, vq0, vk3);
            float16x8_t vq1 = vld1q_f16(qp1 + j);
            c10 = vfmaq_f16(c10, vq1, vk0); c11 = vfmaq_f16(c11, vq1, vk1);
            c12 = vfmaq_f16(c12, vq1, vk2); c13 = vfmaq_f16(c13, vq1, vk3);
            float16x8_t vq2 = vld1q_f16(qp2 + j);
            c20 = vfmaq_f16(c20, vq2, vk0); c21 = vfmaq_f16(c21, vq2, vk1);
            c22 = vfmaq_f16(c22, vq2, vk2); c23 = vfmaq_f16(c23, vq2, vk3);
            float16x8_t vq3 = vld1q_f16(qp3 + j);
            c30 = vfmaq_f16(c30, vq3, vk0); c31 = vfmaq_f16(c31, vq3, vk1);
            c32 = vfmaq_f16(c32, vq3, vk2); c33 = vfmaq_f16(c33, vq3, vk3);
        }
        float s0 = std::max(0.f, hsumF16x8(c00)) + std::max(0.f, hsumF16x8(c10)) +
                   std::max(0.f, hsumF16x8(c20)) + std::max(0.f, hsumF16x8(c30));
        float s1 = std::max(0.f, hsumF16x8(c01)) + std::max(0.f, hsumF16x8(c11)) +
                   std::max(0.f, hsumF16x8(c21)) + std::max(0.f, hsumF16x8(c31));
        float s2 = std::max(0.f, hsumF16x8(c02)) + std::max(0.f, hsumF16x8(c12)) +
                   std::max(0.f, hsumF16x8(c22)) + std::max(0.f, hsumF16x8(c32));
        float s3 = std::max(0.f, hsumF16x8(c03)) + std::max(0.f, hsumF16x8(c13)) +
                   std::max(0.f, hsumF16x8(c23)) + std::max(0.f, hsumF16x8(c33));
        scores[b + 0] = s0; scores[b + 1] = s1; scores[b + 2] = s2; scores[b + 3] = s3;
        hiOrig = std::max(hiOrig, std::max(std::max(s0, s1), std::max(s2, s3)));
    }
    for (; b < nBlocks; ++b) {
        const float16_t *k0 = kbp + size_t(b) * 128u;
        float16x8_t c0 = vZeroH, c1 = vZeroH, c2 = vZeroH, c3 = vZeroH;
        for (u32 j = 0; j < 128; j += 8) {
            float16x8_t vk = vld1q_f16(k0 + j);
            c0 = vfmaq_f16(c0, vld1q_f16(qp0 + j), vk);
            c1 = vfmaq_f16(c1, vld1q_f16(qp1 + j), vk);
            c2 = vfmaq_f16(c2, vld1q_f16(qp2 + j), vk);
            c3 = vfmaq_f16(c3, vld1q_f16(qp3 + j), vk);
        }
        float s = std::max(0.f, hsumF16x8(c0)) + std::max(0.f, hsumF16x8(c1)) +
                  std::max(0.f, hsumF16x8(c2)) + std::max(0.f, hsumF16x8(c3));
        scores[b] = s;
        hiOrig = std::max(hiOrig, s);
    }
#else
    const Half *qps[4] = {q0, q1, q2, q3};
    for (u32 b = 0; b < nBlocks; ++b) {
        const Half *kb = kblk + size_t(b) * 128u;
        float s = 0.f;
        for (u32 h = 0; h < 4; ++h) {
            float d = 0.f;
            for (u32 j = 0; j < 128; ++j) d += float(qps[h][j]) * float(kb[j]);
            s += std::max(0.f, float(Half(d)));
        }
        scores[b] = s;
        hiOrig = std::max(hiOrig, s);
    }
#endif

    const float pinVal = hiOrig + 16.f;
    const u32 nFree = nBlocks - 16u;
    for (u32 b = nFree; b < nBlocks; ++b) scores[b] = pinVal;

    float lo = 0.f, hi = hiOrig;
    for (u32 step = 0; step < 12; ++step) {
        const float mid = 0.5f * (lo + hi);
        u32 total = 16u;
#if PF70_HAS_NEON
        const float32x4_t vMid = vdupq_n_f32(mid);
        uint32x4_t acc0 = vdupq_n_u32(0), acc1 = vdupq_n_u32(0);
        u32 b = 0;
        for (; b + 8 <= nFree; b += 8) {
            acc0 = vsubq_u32(acc0, vcgeq_f32(vld1q_f32(scores + b),     vMid));
            acc1 = vsubq_u32(acc1, vcgeq_f32(vld1q_f32(scores + b + 4), vMid));
        }
        total += vaddvq_u32(vaddq_u32(acc0, acc1));
        for (; b < nFree; ++b) total += (scores[b] >= mid) ? 1u : 0u;
#else
        for (u32 b = 0; b < nFree; ++b) total += (scores[b] >= mid) ? 1u : 0u;
#endif
        if (total >= 508u) lo = mid; else hi = mid;
    }

    u32 strict = 16u;
    for (u32 b = 0; b < nFree; ++b) strict += (scores[b] > hi) ? 1u : 0u;
    const u32 need = strict < 508u ? (508u - strict) : 0u;
    u32 prefix = 0, outCount = 0;
    for (u32 b = 0; b < nFree; ++b) {
        const float v = scores[b];
        if (v > hi) {
            selOut[outCount++] = static_cast<uint16_t>(b);
        } else if (v >= lo && prefix < need) {
            ++prefix;
            selOut[outCount++] = static_cast<uint16_t>(b);
        }
    }
    for (u32 b = nFree; b < nBlocks; ++b) selOut[outCount++] = static_cast<uint16_t>(b);
    require(outCount == 508u);
}

// Wave-5 4x4 Batched Sparse Indexer: 4 tokens x 4 blocks per head (2.0 FMAs/load, 4x less kblk traffic!)
// + 8-wide FP16 bisection (matching NPU ScoreL1 precision!).
inline void selectSparseBlocks508x4(uint16_t selOut[4][508], const Half *__restrict__ qidxH,
                                    u32 mb, const Half *__restrict__ kblk, const u32 compArr[4]) noexcept {
    const Half *qPtrs[4][4];
    for (u32 r = 0; r < 4; ++r)
        for (u32 h = 0; h < 4; ++h)
            qPtrs[r][h] = qidxH + (size_t(h) * 4096ULL + size_t(mb + r)) * 128ULL;

#if PF70_QSA_HAS_FP16_NEON
    const u32 maxBlocks = std::max(std::max(compArr[0], compArr[1]), std::max(compArr[2], compArr[3]));
    alignas(64) float16_t scoresH[4][4608];
    const float16_t *kbp = reinterpret_cast<const float16_t*>(kblk);
    const float16x8_t vZeroH = vdupq_n_f16(static_cast<float16_t>(0.f));
    const float32x4_t vZeroF = vdupq_n_f32(0.f);
    float32x4_t vHi[4] = {vZeroF, vZeroF, vZeroF, vZeroF};
    float hiOrig[4] = {0.f, 0.f, 0.f, 0.f};

    auto hsum4F = [](float16x8_t a0, float16x8_t a1, float16x8_t a2, float16x8_t a3) -> float32x4_t {
        float32x4_t f0 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a0)), vcvt_f32_f16(vget_high_f16(a0)));
        float32x4_t f1 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a1)), vcvt_f32_f16(vget_high_f16(a1)));
        float32x4_t f2 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a2)), vcvt_f32_f16(vget_high_f16(a2)));
        float32x4_t f3 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a3)), vcvt_f32_f16(vget_high_f16(a3)));
        return vmaxq_f32(vpaddq_f32(vpaddq_f32(f0, f1), vpaddq_f32(f2, f3)), vdupq_n_f32(0.f));
    };

    u32 b = 0;
    for (; b + 4 <= maxBlocks; b += 4) {
        if (b + 8 <= maxBlocks) {
            __builtin_prefetch(kbp + size_t(b + 4) * 128u, 0, 1);
            __builtin_prefetch(kbp + size_t(b + 6) * 128u, 0, 1);
        }
        const float16_t *k0 = kbp + size_t(b + 0) * 128u;
        const float16_t *k1 = kbp + size_t(b + 1) * 128u;
        const float16_t *k2 = kbp + size_t(b + 2) * 128u;
        const float16_t *k3 = kbp + size_t(b + 3) * 128u;
        float32x4_t acc0 = vZeroF, acc1 = vZeroF, acc2 = vZeroF, acc3 = vZeroF;
        for (u32 h = 0; h < 4; ++h) {
            const float16_t *q0 = reinterpret_cast<const float16_t*>(qPtrs[0][h]);
            const float16_t *q1 = reinterpret_cast<const float16_t*>(qPtrs[1][h]);
            const float16_t *q2 = reinterpret_cast<const float16_t*>(qPtrs[2][h]);
            const float16_t *q3 = reinterpret_cast<const float16_t*>(qPtrs[3][h]);
            float16x8_t c00 = vZeroH, c01 = vZeroH, c02 = vZeroH, c03 = vZeroH;
            float16x8_t c10 = vZeroH, c11 = vZeroH, c12 = vZeroH, c13 = vZeroH;
            float16x8_t c20 = vZeroH, c21 = vZeroH, c22 = vZeroH, c23 = vZeroH;
            float16x8_t c30 = vZeroH, c31 = vZeroH, c32 = vZeroH, c33 = vZeroH;
            for (u32 j = 0; j < 128; j += 8) {
                float16x8_t vk0 = vld1q_f16(k0 + j);
                float16x8_t vk1 = vld1q_f16(k1 + j);
                float16x8_t vk2 = vld1q_f16(k2 + j);
                float16x8_t vk3 = vld1q_f16(k3 + j);
                float16x8_t vq0 = vld1q_f16(q0 + j);
                c00 = vfmaq_f16(c00, vq0, vk0); c01 = vfmaq_f16(c01, vq0, vk1);
                c02 = vfmaq_f16(c02, vq0, vk2); c03 = vfmaq_f16(c03, vq0, vk3);
                float16x8_t vq1 = vld1q_f16(q1 + j);
                c10 = vfmaq_f16(c10, vq1, vk0); c11 = vfmaq_f16(c11, vq1, vk1);
                c12 = vfmaq_f16(c12, vq1, vk2); c13 = vfmaq_f16(c13, vq1, vk3);
                float16x8_t vq2 = vld1q_f16(q2 + j);
                c20 = vfmaq_f16(c20, vq2, vk0); c21 = vfmaq_f16(c21, vq2, vk1);
                c22 = vfmaq_f16(c22, vq2, vk2); c23 = vfmaq_f16(c23, vq2, vk3);
                float16x8_t vq3 = vld1q_f16(q3 + j);
                c30 = vfmaq_f16(c30, vq3, vk0); c31 = vfmaq_f16(c31, vq3, vk1);
                c32 = vfmaq_f16(c32, vq3, vk2); c33 = vfmaq_f16(c33, vq3, vk3);
            }
            acc0 = vaddq_f32(acc0, hsum4F(c00, c01, c02, c03));
            acc1 = vaddq_f32(acc1, hsum4F(c10, c11, c12, c13));
            acc2 = vaddq_f32(acc2, hsum4F(c20, c21, c22, c23));
            acc3 = vaddq_f32(acc3, hsum4F(c30, c31, c32, c33));
        }
        vst1_f16(scoresH[0] + b, vcvt_f16_f32(acc0));
        vst1_f16(scoresH[1] + b, vcvt_f16_f32(acc1));
        vst1_f16(scoresH[2] + b, vcvt_f16_f32(acc2));
        vst1_f16(scoresH[3] + b, vcvt_f16_f32(acc3));
        if (b + 4 <= compArr[0]) vHi[0] = vmaxq_f32(vHi[0], acc0);
        if (b + 4 <= compArr[1]) vHi[1] = vmaxq_f32(vHi[1], acc1);
        if (b + 4 <= compArr[2]) vHi[2] = vmaxq_f32(vHi[2], acc2);
        if (b + 4 <= compArr[3]) vHi[3] = vmaxq_f32(vHi[3], acc3);
    }
    for (u32 r = 0; r < 4; ++r) hiOrig[r] = vmaxvq_f32(vHi[r]);
    for (; b < maxBlocks; ++b) {
        const float16_t *kb = kbp + size_t(b) * 128u;
        for (u32 r = 0; r < 4; ++r) {
            float16x8_t c0 = vZeroH, c1 = vZeroH, c2 = vZeroH, c3 = vZeroH;
            const float16_t *q0 = reinterpret_cast<const float16_t*>(qPtrs[r][0]);
            const float16_t *q1 = reinterpret_cast<const float16_t*>(qPtrs[r][1]);
            const float16_t *q2 = reinterpret_cast<const float16_t*>(qPtrs[r][2]);
            const float16_t *q3 = reinterpret_cast<const float16_t*>(qPtrs[r][3]);
            for (u32 j = 0; j < 128; j += 8) {
                float16x8_t vk = vld1q_f16(kb + j);
                c0 = vfmaq_f16(c0, vld1q_f16(q0 + j), vk);
                c1 = vfmaq_f16(c1, vld1q_f16(q1 + j), vk);
                c2 = vfmaq_f16(c2, vld1q_f16(q2 + j), vk);
                c3 = vfmaq_f16(c3, vld1q_f16(q3 + j), vk);
            }
            float s = vaddvq_f32(hsum4F(c0, c1, c2, c3));
            scoresH[r][b] = static_cast<float16_t>(s);
            if (b < compArr[r]) hiOrig[r] = std::max(hiOrig[r], float(scoresH[r][b]));
        }
    }

    for (u32 r = 0; r < 4; ++r) {
        const u32 nBlocks = compArr[r];
        const u32 nFree = nBlocks - 16u;
        float16_t *sc = scoresH[r];
        for (u32 bi = (nFree & ~3u); bi < nFree; ++bi) hiOrig[r] = std::max(hiOrig[r], float(sc[bi]));
        const float16_t pinVal = static_cast<float16_t>(std::min(hiOrig[r] + 16.f, 65504.f));
        for (u32 bi = nFree; bi < nBlocks; ++bi) sc[bi] = pinVal;

        float lo = 0.f, hi = float(static_cast<float16_t>(std::min(hiOrig[r], 65504.f)));
        // Wave-7 4-step 8-way FP16 bisection (4 scans instead of 12 scans = 3x faster, exact 12-bit precision!)
        for (u32 step = 0; step < 4; ++step) {
            const float m4 = 0.5f * (lo + hi);
            const float m2 = 0.5f * (lo + m4), m6 = 0.5f * (m4 + hi);
            const float m1 = 0.5f * (lo + m2), m3 = 0.5f * (m2 + m4);
            const float m5 = 0.5f * (m4 + m6), m7 = 0.5f * (m6 + hi);
            const float16_t pH[7] = {
                static_cast<float16_t>(m1), static_cast<float16_t>(m2), static_cast<float16_t>(m3),
                static_cast<float16_t>(m4), static_cast<float16_t>(m5), static_cast<float16_t>(m6),
                static_cast<float16_t>(m7)
            };
            const float16x8_t vp0 = vdupq_n_f16(pH[0]), vp1 = vdupq_n_f16(pH[1]), vp2 = vdupq_n_f16(pH[2]);
            const float16x8_t vp3 = vdupq_n_f16(pH[3]), vp4 = vdupq_n_f16(pH[4]), vp5 = vdupq_n_f16(pH[5]);
            const float16x8_t vp6 = vdupq_n_f16(pH[6]);
            uint16x8_t a0 = vdupq_n_u16(0), a1 = vdupq_n_u16(0), a2 = vdupq_n_u16(0), a3 = vdupq_n_u16(0);
            uint16x8_t a4 = vdupq_n_u16(0), a5 = vdupq_n_u16(0), a6 = vdupq_n_u16(0);
            u32 bi = 0;
            for (; bi + 16 <= nFree; bi += 16) {
                float16x8_t x0 = vld1q_f16(sc + bi), x1 = vld1q_f16(sc + bi + 8);
                a0 = vsubq_u16(vsubq_u16(a0, vcgeq_f16(x0, vp0)), vcgeq_f16(x1, vp0));
                a1 = vsubq_u16(vsubq_u16(a1, vcgeq_f16(x0, vp1)), vcgeq_f16(x1, vp1));
                a2 = vsubq_u16(vsubq_u16(a2, vcgeq_f16(x0, vp2)), vcgeq_f16(x1, vp2));
                a3 = vsubq_u16(vsubq_u16(a3, vcgeq_f16(x0, vp3)), vcgeq_f16(x1, vp3));
                a4 = vsubq_u16(vsubq_u16(a4, vcgeq_f16(x0, vp4)), vcgeq_f16(x1, vp4));
                a5 = vsubq_u16(vsubq_u16(a5, vcgeq_f16(x0, vp5)), vcgeq_f16(x1, vp5));
                a6 = vsubq_u16(vsubq_u16(a6, vcgeq_f16(x0, vp6)), vcgeq_f16(x1, vp6));
            }
            u32 c[7] = {
                16u + u32(vaddvq_u16(a0)), 16u + u32(vaddvq_u16(a1)), 16u + u32(vaddvq_u16(a2)),
                16u + u32(vaddvq_u16(a3)), 16u + u32(vaddvq_u16(a4)), 16u + u32(vaddvq_u16(a5)),
                16u + u32(vaddvq_u16(a6))
            };
            for (; bi < nFree; ++bi) {
                const float16_t xv = sc[bi];
                for (u32 k = 0; k < 7; ++k) c[k] += (xv >= pH[k]) ? 1u : 0u;
            }
            u32 idx = 3u;
            if (c[idx] >= 508u) { lo = float(pH[idx]); idx = 5u; } else { hi = float(pH[idx]); idx = 1u; }
            if (c[idx] >= 508u) { lo = float(pH[idx]); idx += 1u; } else { hi = float(pH[idx]); idx -= 1u; }
            if (c[idx] >= 508u) { lo = float(pH[idx]); } else { hi = float(pH[idx]); }
        }

        const float16_t hiH = static_cast<float16_t>(hi);
        const float16_t loH = static_cast<float16_t>(lo);
        const float16x8_t vHiH = vdupq_n_f16(hiH);
        uint16x8_t st0 = vdupq_n_u16(0), st1 = vdupq_n_u16(0);
        u32 bi = 0;
        for (; bi + 16 <= nFree; bi += 16) {
            st0 = vsubq_u16(st0, vcgtq_f16(vld1q_f16(sc + bi + 0), vHiH));
            st1 = vsubq_u16(st1, vcgtq_f16(vld1q_f16(sc + bi + 8), vHiH));
        }
        u32 strict = 16u + u32(vaddvq_u16(vaddq_u16(st0, st1)));
        for (; bi < nFree; ++bi) strict += (sc[bi] > hiH) ? 1u : 0u;
        const u32 need = strict < 508u ? (508u - strict) : 0u;
        u32 prefix = 0, outCount = 0;
        for (bi = 0; bi < nFree; ++bi) {
            const float16_t v = sc[bi];
            if (v > hiH) {
                selOut[r][outCount++] = static_cast<uint16_t>(bi);
            } else if (v >= loH && prefix < need) {
                ++prefix;
                selOut[r][outCount++] = static_cast<uint16_t>(bi);
            }
        }
        for (bi = nFree; bi < nBlocks; ++bi) selOut[r][outCount++] = static_cast<uint16_t>(bi);
        require(outCount == 508u);
    }
#else
    for (u32 r = 0; r < 4; ++r) {
        selectSparseBlocks508(selOut[r], qPtrs[r][0], qPtrs[r][1], qPtrs[r][2], qPtrs[r][3], kblk, compArr[r]);
    }
#endif
}
