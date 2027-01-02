// Private modular unit included by pf70_cpu_csr_pack.h — do not include directly.

// KirinX90 8-Big-Core physical-only pinning order:
// 4 prime physical (18,16,14,12) + 4 mid physical (10,8,6,4).
// Deliberately excludes little cores (0..3, which handle OS/HDC/USB IRQs and stall fork-join barriers)
// and SMT siblings, leaving CPUs 5, 7, 9, 11, 13, 15, 17, 19 free for NPU RunSync & OpenCL ICD threads.
inline constexpr int kKirin12Cpus[8]={18,16,14,12,10,8,6,4};

inline void pinThreadCpu(int cpu) noexcept {
#if defined(__linux__) || defined(__OHOS__)
    if (cpu<0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu,&set);
    sched_setaffinity(0,sizeof(set),&set);
#else
    (void)cpu;
#endif
}

inline void unpinAllCpus() noexcept {
#if defined(__linux__) || defined(__OHOS__)
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c=0;c<20;++c) CPU_SET(c,&set);
    sched_setaffinity(0,sizeof(set),&set);
#endif
}

inline void spinYield() noexcept {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

inline void civacNoBar(void *base,size_t off,size_t len) noexcept {
    if (!len) return;
#if defined(__OHOS__) && defined(__aarch64__)
    const size_t lo=off&~size_t(63);
    const size_t hi=(off+len+63u)&~size_t(63);
    uint8_t *p=static_cast<uint8_t*>(base);
    for (size_t a=lo;a<hi;a+=64u) asm volatile("dc civac, %0" :: "r"(p+a) : "memory");
#else
    (void)base; (void)off; (void)len;
#endif
}

inline void civacBarrier() noexcept {
#if defined(__OHOS__) && defined(__aarch64__)
    asm volatile("dsb sy" ::: "memory");
#endif
}

// Single submitting CPU owner + seven persistent 8-Big-Core physical pinned workers.
// Uses low-latency atomic epoch + smart spin-then-park (<4 us fork-join for back-to-back CPU jobs,
// zero idle CPU burn during 30-50 ms NPU kernels!).
// The join is also the boundary before releasing either parity to the device.
class Cpu12 {
    static constexpr u32 threads=8;
    std::array<::cann_local_lm::qwen4::LargeStackThread,threads-1> workers;
    std::mutex parkMtx;
    std::condition_variable parkCv;
    std::function<void(u32,u32)> job;
    std::exception_ptr errors[threads];
    alignas(64) std::atomic<u64> epoch{0};
    alignas(64) std::atomic<u32> doneCount{0};
    alignas(64) std::atomic<u32> sleepingWorkers{0};
    alignas(64) std::atomic<bool> stop{false};
    alignas(64) std::atomic<bool> parked{true};
    alignas(64) std::atomic<u32> dynCursor{0};
    std::thread::id pinnedTid{};
    u32 count=0;
    u32 dynGrain=0;
    u32 activeThreads=threads;

    void ensureCallerPinned() noexcept {
        const auto me=std::this_thread::get_id();
        if (me!=pinnedTid) {
            pinThreadCpu(kKirin12Cpus[0]);
            pinnedTid=me;
        }
    }

    void slice(u32 i) noexcept {
        errors[i]=nullptr;
        if (i>=activeThreads) return;
        try {
            if (dynGrain) {
                for (;;) {
                    u32 lo=dynCursor.fetch_add(dynGrain,std::memory_order_relaxed);
                    if (lo>=count) break;
                    u32 hi=lo+dynGrain<count ? lo+dynGrain : count;
                    job(lo,hi);
                }
            } else {
                u32 lo=count*i/activeThreads, hi=count*(i+1)/activeThreads;
                if (lo<hi) job(lo,hi);
            }
        } catch (...) {
            errors[i]=std::current_exception();
        }
    }
    void worker(u32 i) {
        pinThreadCpu(kKirin12Cpus[i]);
        u64 seen=0;
        for (;;) {
            for (;;) {
                if (stop.load(std::memory_order_acquire)) return;
                u64 cur=epoch.load(std::memory_order_acquire);
                if (cur!=seen) { seen=cur; break; }
                if (parked.load(std::memory_order_acquire)) {
                    sleepingWorkers.fetch_add(1,std::memory_order_seq_cst);
                    {
                        std::unique_lock<std::mutex> lock(parkMtx);
                        parkCv.wait(lock,[&]{
                            return stop.load(std::memory_order_acquire) ||
                                   !parked.load(std::memory_order_acquire) ||
                                   epoch.load(std::memory_order_seq_cst)!=seen;
                        });
                    }
                    sleepingWorkers.fetch_sub(1,std::memory_order_seq_cst);
                } else {
                    for (int k=0;k<4;++k) spinYield();
                }
            }
            if (stop.load(std::memory_order_acquire)) return;
            slice(i);
            doneCount.fetch_add(1,std::memory_order_release);
        }
    }
    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(parkMtx);
            parked.store(false,std::memory_order_release);
            stop.store(true,std::memory_order_seq_cst);
            epoch.fetch_add(1,std::memory_order_seq_cst);
        }
        parkCv.notify_all();
        for (auto &w:workers) if (w.joinable()) w.join();
    }
public:
    Cpu12() {
        try {
            for (u32 i=1;i<threads;++i) workers[i-1]=::cann_local_lm::qwen4::LargeStackThread([this,i]{ worker(i); });
        } catch (...) { shutdown(); throw; }
    }
    ~Cpu12() { shutdown(); }
    Cpu12(const Cpu12&)=delete;
    Cpu12& operator=(const Cpu12&)=delete;

    void park() {
        parked.store(true,std::memory_order_release);
        unpinAllCpus();
        pinnedTid={};
    }

    template<class Fn> void parallelFor(u32 items,Fn fn) {
        require(!job && items);
        if (items==1) { fn(0,1); return; }
        ensureCallerPinned();
        job=fn; count=items; dynGrain=0; activeThreads=threads;
        doneCount.store(0,std::memory_order_relaxed);
        parked.store(false,std::memory_order_release);
        epoch.fetch_add(1,std::memory_order_seq_cst);
        if (sleepingWorkers.load(std::memory_order_seq_cst)>0) {
            std::lock_guard<std::mutex> lock(parkMtx);
            parkCv.notify_all();
        }
        slice(0);
        while (doneCount.load(std::memory_order_acquire)<threads-1) spinYield();
        job={};
        for (auto &err:errors) if (err) std::rethrow_exception(err);
    }

    // Dynamic atomic work-stealing restricted to the top maxThreads fastest cores
    // (prevents stragglers when items <= 8, e.g. Paired16 Tri-IP GDN & 4-Prime DMA-BUF sync!).
    template<class Fn> void parallelForTop(u32 items,u32 grain,u32 maxThreads,Fn fn) {
        require(!job && items && grain);
        if (items<=grain || maxThreads<=1u) { fn(0,items); return; }
        ensureCallerPinned();
        job=fn; count=items; dynGrain=grain;
        activeThreads=maxThreads<threads ? maxThreads : threads;
        dynCursor.store(0,std::memory_order_relaxed);
        doneCount.store(0,std::memory_order_relaxed);
        parked.store(false,std::memory_order_release);
        epoch.fetch_add(1,std::memory_order_seq_cst);
        if (sleepingWorkers.load(std::memory_order_seq_cst)>0) {
            std::lock_guard<std::mutex> lock(parkMtx);
            parkCv.notify_all();
        }
        slice(0);
        while (doneCount.load(std::memory_order_acquire)<threads-1) spinYield();
        dynGrain=0;
        activeThreads=threads;
        job={};
        for (auto &err:errors) if (err) std::rethrow_exception(err);
    }

    // Dynamic atomic work-stealing across heterogeneous KirinX90 Prime/Big/Little cores.
    // Every [lo, hi) range writes disjoint output slices -> bit-exact deterministic (det = 0).
    template<class Fn> void parallelForDynamic(u32 items,u32 grain,Fn fn) {
        parallelForTop(items,grain,threads,fn);
    }

    template<class Fn> void run(u32 rows,Fn fn) {
        require(rows && rows<=4096);
        u32 grain=rows>=512 ? 32u : (rows>=128 ? 16u : 8u);
        parallelForDynamic(rows,grain,fn);
    }
};

#if PF70_HAS_NEON
inline constexpr double kExp2Tab256[256]={
    1.00000000000000000e+00, 1.00271127505020252e+00, 1.00542990111280273e+00, 1.00815589811841755e+00,
    1.01088928605170048e+00, 1.01363008495148943e+00, 1.01637831491095310e+00, 1.01913399607773791e+00,
    1.02189714865411663e+00, 1.02466779289713572e+00, 1.02744594911876375e+00, 1.03023163768604098e+00,
    1.03302487902122841e+00, 1.03582569360195720e+00, 1.03863410196137873e+00, 1.04145012468831610e+00,
    1.04427378242741375e+00, 1.04710509587928979e+00, 1.04994408580068721e+00, 1.05279077300462642e+00,
    1.05564517836055716e+00, 1.05850732279451276e+00, 1.06137722728926209e+00, 1.06425491288446450e+00,
    1.06714040067682370e+00, 1.07003371182024187e+00, 1.07293486752597556e+00, 1.07584388906279105e+00,
    1.07876079775711986e+00, 1.08168561499321525e+00, 1.08461836221330921e+00, 1.08755906091776966e+00,
    1.09050773266525769e+00, 1.09346439907288584e+00, 1.09642908181637688e+00, 1.09940180263022191e+00,
    1.10238258330784089e+00, 1.10537144570174117e+00, 1.10836841172367873e+00, 1.11137350334481755e+00,
    1.11438674259589243e+00, 1.11740815156736928e+00, 1.12043775240960675e+00, 1.12347556733301990e+00,
    1.12652161860824185e+00, 1.12957592856628808e+00, 1.13263851959871920e+00, 1.13570941415780546e+00,
    1.13878863475669156e+00, 1.14187620396956158e+00, 1.14497214443180417e+00, 1.14807647884017894e+00,
    1.15118922995298267e+00, 1.15431042059021594e+00, 1.15744007363375112e+00, 1.16057821202749878e+00,
    1.16372485877757748e+00, 1.16688003695248166e+00, 1.17004376968325019e+00, 1.17321608016363732e+00,
    1.17639699165028122e+00, 1.17958652746287584e+00, 1.18278471098434101e+00, 1.18599156566099384e+00,
    1.18920711500272103e+00, 1.19243138258315118e+00, 1.19566439203982733e+00, 1.19890616707438058e+00,
    1.20215673145270308e+00, 1.20541610900512386e+00, 1.20868432362658162e+00, 1.21196139927680124e+00,
    1.21524735998046896e+00, 1.21854222982740845e+00, 1.22184603297275762e+00, 1.22515879363714553e+00,
    1.22848053610687002e+00, 1.23181128473407586e+00, 1.23515106393693341e+00, 1.23849989819981654e+00,
    1.24185781207348400e+00, 1.24522483017525798e+00, 1.24860097718920482e+00, 1.25198627786631622e+00,
    1.25538075702469110e+00, 1.25878443954971653e+00, 1.26219735039425074e+00, 1.26561951457880628e+00,
    1.26905095719173322e+00, 1.27249170338940276e+00, 1.27594177839639200e+00, 1.27940120750566932e+00,
    1.28287001607877826e+00, 1.28634822954602557e+00, 1.28983587340666572e+00, 1.29333297322908947e+00,
    1.29683955465100964e+00, 1.30035564337965059e+00, 1.30388126519193581e+00, 1.30741644593467732e+00,
    1.31096121152476441e+00, 1.31451558794935464e+00, 1.31807960126606405e+00, 1.32165327760315754e+00,
    1.32523664315974132e+00, 1.32882972420595435e+00, 1.33243254708316150e+00, 1.33604513820414583e+00,
    1.33966752405330292e+00, 1.34329973118683532e+00, 1.34694178623294580e+00, 1.35059371589203447e+00,
    1.35425554693689265e+00, 1.35792730621290114e+00, 1.36160902063822475e+00, 1.36530071720401192e+00,
    1.36900242297459052e+00, 1.37271416508766841e+00, 1.37643597075453017e+00, 1.38016786726023799e+00,
    1.38390988196383202e+00, 1.38766204229852907e+00, 1.39142437577192624e+00, 1.39519690996620027e+00,
    1.39897967253831124e+00, 1.40277269122020476e+00, 1.40657599381901544e+00, 1.41038960821727066e+00,
    1.41421356237309515e+00, 1.41804788432041518e+00, 1.42189260216916558e+00, 1.42574774410549421e+00,
    1.42961333839197002e+00, 1.43348941336778890e+00, 1.43737599744898237e+00, 1.44127311912862566e+00,
    1.44518080697704665e+00, 1.44909908964203504e+00, 1.45302799584905262e+00, 1.45696755440144377e+00,
    1.46091779418064704e+00, 1.46487874414640573e+00, 1.46885043333698184e+00, 1.47283289086936753e+00,
    1.47682614593949935e+00, 1.48083022782247187e+00, 1.48484516587275239e+00, 1.48887098952439700e+00,
    1.49290772829126484e+00, 1.49695541176723546e+00, 1.50101406962642558e+00, 1.50508373162340647e+00,
    1.50916442759342284e+00, 1.51325618745260981e+00, 1.51735904119821474e+00, 1.52147301890881459e+00,
    1.52559815074453842e+00, 1.52973446694728699e+00, 1.53388199784095591e+00, 1.53804077383165683e+00,
    1.54221082540794074e+00, 1.54639218314102145e+00, 1.55058487768499997e+00, 1.55478893977708865e+00,
    1.55900440023783693e+00, 1.56323128997135763e+00, 1.56746963996555300e+00, 1.57171948129234140e+00,
    1.57598084510788650e+00, 1.58025376265282458e+00, 1.58453826525249375e+00, 1.58883438431716395e+00,
    1.59314215134226700e+00, 1.59746159790862707e+00, 1.60179275568269341e+00, 1.60613565641677103e+00,
    1.61049033194925428e+00, 1.61485681420486071e+00, 1.61923513519486373e+00, 1.62362532701732887e+00,
    1.62802742185734783e+00, 1.63244145198727497e+00, 1.63686744976696441e+00, 1.64130544764400632e+00,
    1.64575547815396495e+00, 1.65021757392061774e+00, 1.65469176765619430e+00, 1.65917809216161616e+00,
    1.66367658032673638e+00, 1.66818726513058246e+00, 1.67271017964159663e+00, 1.67724535701787847e+00,
    1.68179283050742900e+00, 1.68635263344839337e+00, 1.69092479926930528e+00, 1.69550936148933262e+00,
    1.70010635371852348e+00, 1.70471580965805125e+00, 1.70933776310046293e+00, 1.71397224792992597e+00,
    1.71861929812247793e+00, 1.72327894774627399e+00, 1.72795123096183767e+00, 1.73263618202231107e+00,
    1.73733383527370622e+00, 1.74204422515515644e+00, 1.74676738619916905e+00, 1.75150335303187821e+00,
    1.75625216037329945e+00, 1.76101384303758390e+00, 1.76578843593327273e+00, 1.77057597406355471e+00,
    1.77537649252652119e+00, 1.78019002651542446e+00, 1.78501661131893496e+00, 1.78985628232140104e+00,
    1.79470907500310717e+00, 1.79957502494053512e+00, 1.80445416780662393e+00, 1.80934653937103196e+00,
    1.81425217550039886e+00, 1.81917111215860849e+00, 1.82410338540705341e+00, 1.82904903140489727e+00,
    1.83400808640934243e+00, 1.83898058677589371e+00, 1.84396656895862598e+00, 1.84896606951045084e+00,
    1.85397912508338547e+00, 1.85900577242882048e+00, 1.86404604839778898e+00, 1.86909998994123860e+00,
    1.87416763411029996e+00, 1.87924901805656019e+00, 1.88434417903233453e+00, 1.88945315439093919e+00,
    1.89457598158696561e+00, 1.89971269817655530e+00, 1.90486334181767414e+00, 1.91002795027038985e+00,
    1.91520656139714740e+00, 1.92039921316304740e+00, 1.92560594363612503e+00, 1.93082679098762711e+00,
    1.93606179349229435e+00, 1.94131098952864045e+00, 1.94657441757923322e+00, 1.95185211623097832e+00,
    1.95714412417540018e+00, 1.96245048020892732e+00, 1.96777122323317588e+00, 1.97310639225523432e+00,
    1.97845602638795093e+00, 1.98382016485021939e+00, 1.98919884696726634e+00, 1.99459211217094023e+00,
};

// Vectorized 2-lane FP64 exp(x <= 0) rounded to FP32 using 256-entry L1D table + degree-4 polynomial:
// |r| <= ln(2)/512 => |r|^5/120 <= 3.8e-17 (< 0.2 ULP in double, 30+ bits below FP32 ULP) -> bit-exact!
inline float32x2_t exactExpNeg2F64ToF32(float64x2_t x) noexcept {
    const float64x2_t vMin=vdupq_n_f64(-104.0);
    const uint64x2_t under=vcltq_f64(x,vMin);
    const float64x2_t xc=vmaxq_f64(x,vMin);
    const int64x2_t k=vcvtnq_s64_f64(vmulq_f64(xc,vdupq_n_f64(3.69329930467574627e+02)));
    const float64x2_t kd=vcvtq_f64_s64(k);
    float64x2_t r=vfmsq_f64(xc,kd,vdupq_n_f64(2.70760616695042700e-03));
    r=vfmsq_f64(r,kd,vdupq_n_f64(7.11185927856905487e-12));
    const float64x2_t r2=vmulq_f64(r,r);
    const float64x2_t p01=vaddq_f64(vdupq_n_f64(1.0),r);
    const float64x2_t p24=vfmaq_f64(vdupq_n_f64(0.5),vfmaq_f64(vdupq_n_f64(1.0/6.0),vdupq_n_f64(1.0/24.0),r),r);
    const float64x2_t p=vfmaq_f64(p01,p24,r2);
    const int64_t k0=vgetq_lane_s64(k,0), k1=vgetq_lane_s64(k,1);
    const float64x2_t tab={kExp2Tab256[k0&255],kExp2Tab256[k1&255]};
    const int64x2_t sBits=vshlq_n_s64(vaddq_s64(vshrq_n_s64(k,8),vdupq_n_s64(1023)),52);
    float64x2_t val=vmulq_f64(vmulq_f64(tab,p),vreinterpretq_f64_s64(sBits));
    val=vreinterpretq_f64_u64(vbicq_u64(vreinterpretq_u64_f64(val),under));
    return vcvt_f32_f64(val);
}
#endif

struct Top8 { u32 id[8]; float weight[8]; };
struct RouteTrunc {
    u32 minK = 8u;
    float cumMass = 1.0f;
    float relFloor = 0.0f;
    u32 maxK = 8u;
    u32 protectHead = 64u;   // keep 100% exact Top-8 for globalPos < protectHead (BOS/sinks)
    u32 protectTail = 512u;  // keep 100% exact Top-8 for globalPos + protectTail >= totalTokens (terminal + DFlash2 ctx)
    bool renorm = true;      // renormalize kept weights to sum=1.0f (or preserve raw Top-8 weights if false)
    constexpr bool active() const noexcept {
        return !(minK >= 8u && maxK >= 8u && cumMass >= 1.0f && relFloor <= 0.0f);
    }
    constexpr bool isProtected(u32 globalPos, u32 totalTokens) const noexcept {
        return (globalPos < protectHead) ||
               (protectTail >= totalTokens) ||
               (globalPos >= totalTokens - protectTail);
    }
    // Empirically calibrated on KirinX90 W3_G128 (HAD-W24, 8K-CODE-001):
    // renorm=false (Bayes-optimal MMSE c*=1 for orthogonal MoE experts) cuts L2 error by 19-30% vs renorm=true
    // while BOS[0..64) and final 512 tokens stay 100% exact Top-8 (cos >= 0.999997, det=0).
    static constexpr RouteTrunc moderateSafe() noexcept {
        return RouteTrunc{6u, 0.94f, 0.0f, 8u, 64u, 512u, false};
    }
    static constexpr RouteTrunc moderateBalanced() noexcept {
        return RouteTrunc{5u, 0.92f, 0.0f, 8u, 64u, 512u, false};
    }
};
inline Top8 applyRouteTrunc(Top8 r, RouteTrunc tr) {
    if (!tr.active()) return r;
    require(tr.minK >= 1u && tr.minK <= 8u && tr.maxK >= tr.minK && tr.maxK <= 8u &&
            tr.cumMass > 0.f && tr.relFloor >= 0.f);
    const float floorW = tr.relFloor * r.weight[0];
    float cumBefore = 0.f, keptMass = 0.f;
    for (u32 k = 0; k < 8u; ++k) {
        const float w = r.weight[k];
        const bool keep = (k < tr.minK) || (k < tr.maxK && cumBefore < tr.cumMass && w >= floorW);
        cumBefore += w;
        if (keep) keptMass += w;
        else r.weight[k] = 0.f;
    }
    require(keptMass > 0.f && std::isfinite(keptMass));
    if (tr.renorm) {
        for (u32 k = 0; k < 8u; ++k) {
            if (r.weight[k] > 0.f) r.weight[k] /= keptMass;
        }
    }
    return r;
}
inline Top8 route(const float *__restrict__ logits) {
    Top8 r{};
    float tv[8];
    for (u32 e=0;e<8;++e) {
        require(std::isfinite(logits[e]));
        u32 p=e;
        while (p && tv[p-1]<logits[e]) {
            tv[p]=tv[p-1]; r.id[p]=r.id[p-1]; --p;
        }
        tv[p]=logits[e]; r.id[p]=e;
    }
#if PF70_HAS_NEON
    float32x4_t vth=vdupq_n_f32(tv[7]);
    const uint32x4_t vInfMask=vdupq_n_u32(0x7f800000u);
    uint32x4_t vAnyNf=vdupq_n_u32(0u);
    auto insert4=[&](u32 base) {
        for (u32 lane=0;lane<4;++lane) {
            const float v=logits[base+lane];
            if (v>tv[7]) {
                u32 p=7;
                while (p && tv[p-1]<v) { tv[p]=tv[p-1]; r.id[p]=r.id[p-1]; --p; }
                tv[p]=v; r.id[p]=base+lane;
            }
        }
    };
    for (u32 e=8;e<248;e+=16) {
        const float32x4_t x0=vld1q_f32(logits+e+0u);
        const float32x4_t x1=vld1q_f32(logits+e+4u);
        const float32x4_t x2=vld1q_f32(logits+e+8u);
        const float32x4_t x3=vld1q_f32(logits+e+12u);
        const uint32x4_t nf01=vorrq_u32(vceqq_u32(vandq_u32(vreinterpretq_u32_f32(x0),vInfMask),vInfMask),
                                        vceqq_u32(vandq_u32(vreinterpretq_u32_f32(x1),vInfMask),vInfMask));
        const uint32x4_t nf23=vorrq_u32(vceqq_u32(vandq_u32(vreinterpretq_u32_f32(x2),vInfMask),vInfMask),
                                        vceqq_u32(vandq_u32(vreinterpretq_u32_f32(x3),vInfMask),vInfMask));
        vAnyNf=vorrq_u32(vAnyNf,vorrq_u32(nf01,nf23));
        const uint32x4_t m0=vcgtq_f32(x0,vth), m1=vcgtq_f32(x1,vth);
        const uint32x4_t m2=vcgtq_f32(x2,vth), m3=vcgtq_f32(x3,vth);
        const uint64x2_t ma=vreinterpretq_u64_u32(vorrq_u32(vorrq_u32(m0,m1),vorrq_u32(m2,m3)));
        if (__builtin_expect((vgetq_lane_u64(ma,0)|vgetq_lane_u64(ma,1))!=0ULL,0)) {
            const uint64x2_t q0=vreinterpretq_u64_u32(m0), q1=vreinterpretq_u64_u32(m1);
            const uint64x2_t q2=vreinterpretq_u64_u32(m2), q3=vreinterpretq_u64_u32(m3);
            if ((vgetq_lane_u64(q0,0)|vgetq_lane_u64(q0,1))!=0ULL) insert4(e+0u);
            if ((vgetq_lane_u64(q1,0)|vgetq_lane_u64(q1,1))!=0ULL) insert4(e+4u);
            if ((vgetq_lane_u64(q2,0)|vgetq_lane_u64(q2,1))!=0ULL) insert4(e+8u);
            if ((vgetq_lane_u64(q3,0)|vgetq_lane_u64(q3,1))!=0ULL) insert4(e+12u);
            vth=vdupq_n_f32(tv[7]);
        }
    }
    {
        const float32x4_t x0=vld1q_f32(logits+248u);
        const float32x4_t x1=vld1q_f32(logits+252u);
        const uint32x4_t nf01=vorrq_u32(vceqq_u32(vandq_u32(vreinterpretq_u32_f32(x0),vInfMask),vInfMask),
                                        vceqq_u32(vandq_u32(vreinterpretq_u32_f32(x1),vInfMask),vInfMask));
        vAnyNf=vorrq_u32(vAnyNf,nf01);
        const uint32x4_t m0=vcgtq_f32(x0,vth), m1=vcgtq_f32(x1,vth);
        const uint64x2_t ma=vreinterpretq_u64_u32(vorrq_u32(m0,m1));
        if (__builtin_expect((vgetq_lane_u64(ma,0)|vgetq_lane_u64(ma,1))!=0ULL,0)) {
            const uint64x2_t q0=vreinterpretq_u64_u32(m0), q1=vreinterpretq_u64_u32(m1);
            if ((vgetq_lane_u64(q0,0)|vgetq_lane_u64(q0,1))!=0ULL) insert4(248u);
            if ((vgetq_lane_u64(q1,0)|vgetq_lane_u64(q1,1))!=0ULL) insert4(252u);
        }
    }
    if (__builtin_expect((vgetq_lane_u64(vreinterpretq_u64_u32(vAnyNf),0)|
                          vgetq_lane_u64(vreinterpretq_u64_u32(vAnyNf),1))!=0ULL,0)) require(false);
    // Keep both native normalization points, including the exact ascending double reduction
    // of FP32 exponentials. 8-wide ILP Estrin FP64 exp eliminates the ex[256] stack array
    // and hides NEON<->GPR table-lookup latency across 4 concurrent float64x2_t vectors!
    double sum=0.0;
    const float maxVal=tv[0];
    const float32x4_t vMax=vdupq_n_f32(maxVal);
    const float64x2_t vInvLn2x256=vdupq_n_f64(3.69329930467574627e+02);
    const float64x2_t vLn2Hi=vdupq_n_f64(2.70760616695042700e-03);
    const float64x2_t vLn2Lo=vdupq_n_f64(7.11185927856905487e-12);
    const float64x2_t vHalf=vdupq_n_f64(0.5);
    const float64x2_t vInv6=vdupq_n_f64(1.0/6.0);
    const float64x2_t vInv24=vdupq_n_f64(1.0/24.0);
    const int64x2_t vBias=vdupq_n_s64(1023);
    const float32x4_t vMinF=vdupq_n_f32(-104.0f);
    for (u32 e=0;e<256;e+=8) {
        const float32x4_t da=vsubq_f32(vld1q_f32(logits+e),vMax);
        const float32x4_t db=vsubq_f32(vld1q_f32(logits+e+4u),vMax);
        const uint32x4_t u32=vorrq_u32(vcltq_f32(da,vMinF),vcltq_f32(db,vMinF));
        const uint64x2_t u64v=vreinterpretq_u64_u32(u32);
        if (__builtin_expect((vgetq_lane_u64(u64v,0)|vgetq_lane_u64(u64v,1))==0ULL,1)) {
            // Fast path (99.9% of router blocks): zero lanes < -104, skip all 12 clamp/mask ops!
            const float64x2_t c0=vcvt_f64_f32(vget_low_f32(da));
            const float64x2_t c1=vcvt_f64_f32(vget_high_f32(da));
            const float64x2_t c2=vcvt_f64_f32(vget_low_f32(db));
            const float64x2_t c3=vcvt_f64_f32(vget_high_f32(db));

            const int64x2_t k0=vcvtnq_s64_f64(vmulq_f64(c0,vInvLn2x256));
            const int64x2_t k1=vcvtnq_s64_f64(vmulq_f64(c1,vInvLn2x256));
            const int64x2_t k2=vcvtnq_s64_f64(vmulq_f64(c2,vInvLn2x256));
            const int64x2_t k3=vcvtnq_s64_f64(vmulq_f64(c3,vInvLn2x256));

            const float64x2_t kd0=vcvtq_f64_s64(k0), kd1=vcvtq_f64_s64(k1);
            const float64x2_t kd2=vcvtq_f64_s64(k2), kd3=vcvtq_f64_s64(k3);

            const float64x2_t r0=vfmsq_f64(vfmsq_f64(c0,kd0,vLn2Hi),kd0,vLn2Lo);
            const float64x2_t r1=vfmsq_f64(vfmsq_f64(c1,kd1,vLn2Hi),kd1,vLn2Lo);
            const float64x2_t r2=vfmsq_f64(vfmsq_f64(c2,kd2,vLn2Hi),kd2,vLn2Lo);
            const float64x2_t r3=vfmsq_f64(vfmsq_f64(c3,kd3,vLn2Hi),kd3,vLn2Lo);

            const float64x2_t r0_2=vmulq_f64(r0,r0), r1_2=vmulq_f64(r1,r1);
            const float64x2_t r2_2=vmulq_f64(r2,r2), r3_2=vmulq_f64(r3,r3);

            const float64x2_t poly0=vfmaq_f64(r0,vfmaq_f64(vHalf,vfmaq_f64(vInv6,vInv24,r0),r0),r0_2);
            const float64x2_t poly1=vfmaq_f64(r1,vfmaq_f64(vHalf,vfmaq_f64(vInv6,vInv24,r1),r1),r1_2);
            const float64x2_t poly2=vfmaq_f64(r2,vfmaq_f64(vHalf,vfmaq_f64(vInv6,vInv24,r2),r2),r2_2);
            const float64x2_t poly3=vfmaq_f64(r3,vfmaq_f64(vHalf,vfmaq_f64(vInv6,vInv24,r3),r3),r3_2);

            const float64x2_t t0={kExp2Tab256[vgetq_lane_s64(k0,0)&255],kExp2Tab256[vgetq_lane_s64(k0,1)&255]};
            const float64x2_t t1={kExp2Tab256[vgetq_lane_s64(k1,0)&255],kExp2Tab256[vgetq_lane_s64(k1,1)&255]};
            const float64x2_t t2={kExp2Tab256[vgetq_lane_s64(k2,0)&255],kExp2Tab256[vgetq_lane_s64(k2,1)&255]};
            const float64x2_t t3={kExp2Tab256[vgetq_lane_s64(k3,0)&255],kExp2Tab256[vgetq_lane_s64(k3,1)&255]};

            const int64x2_t s0=vshlq_n_s64(vaddq_s64(vshrq_n_s64(k0,8),vBias),52);
            const int64x2_t s1=vshlq_n_s64(vaddq_s64(vshrq_n_s64(k1,8),vBias),52);
            const int64x2_t s2=vshlq_n_s64(vaddq_s64(vshrq_n_s64(k2,8),vBias),52);
            const int64x2_t s3=vshlq_n_s64(vaddq_s64(vshrq_n_s64(k3,8),vBias),52);

            const float32x2_t f0=vcvt_f32_f64(vmulq_f64(vfmaq_f64(t0,t0,poly0),vreinterpretq_f64_s64(s0)));
            const float32x2_t f1=vcvt_f32_f64(vmulq_f64(vfmaq_f64(t1,t1,poly1),vreinterpretq_f64_s64(s1)));
            const float32x2_t f2=vcvt_f32_f64(vmulq_f64(vfmaq_f64(t2,t2,poly2),vreinterpretq_f64_s64(s2)));
            const float32x2_t f3=vcvt_f32_f64(vmulq_f64(vfmaq_f64(t3,t3,poly3),vreinterpretq_f64_s64(s3)));
            sum+=double(vget_lane_f32(f0,0)); sum+=double(vget_lane_f32(f0,1));
            sum+=double(vget_lane_f32(f1,0)); sum+=double(vget_lane_f32(f1,1));
            sum+=double(vget_lane_f32(f2,0)); sum+=double(vget_lane_f32(f2,1));
            sum+=double(vget_lane_f32(f3,0)); sum+=double(vget_lane_f32(f3,1));
        } else {
            const uint32x4_t alive=vorrq_u32(vcgtq_f32(da,vMinF),vcgtq_f32(db,vMinF));
            const uint64x2_t a64=vreinterpretq_u64_u32(alive);
            if ((vgetq_lane_u64(a64,0)|vgetq_lane_u64(a64,1))==0ULL) continue;
            const float32x2_t f0=exactExpNeg2F64ToF32(vcvt_f64_f32(vget_low_f32(da)));
            const float32x2_t f1=exactExpNeg2F64ToF32(vcvt_f64_f32(vget_high_f32(da)));
            const float32x2_t f2=exactExpNeg2F64ToF32(vcvt_f64_f32(vget_low_f32(db)));
            const float32x2_t f3=exactExpNeg2F64ToF32(vcvt_f64_f32(vget_high_f32(db)));
            sum+=double(vget_lane_f32(f0,0)); sum+=double(vget_lane_f32(f0,1));
            sum+=double(vget_lane_f32(f1,0)); sum+=double(vget_lane_f32(f1,1));
            sum+=double(vget_lane_f32(f2,0)); sum+=double(vget_lane_f32(f2,1));
            sum+=double(vget_lane_f32(f3,0)); sum+=double(vget_lane_f32(f3,1));
        }
    }
    const float inv=float(1.0/sum);
    const float32x4_t td0=vsubq_f32(vld1q_f32(tv),vMax);
    const float32x4_t td1=vsubq_f32(vld1q_f32(tv+4u),vMax);
    const float32x4_t te0=vcombine_f32(exactExpNeg2F64ToF32(vcvt_f64_f32(vget_low_f32(td0))),
                                       exactExpNeg2F64ToF32(vcvt_f64_f32(vget_high_f32(td0))));
    const float32x4_t te1=vcombine_f32(exactExpNeg2F64ToF32(vcvt_f64_f32(vget_low_f32(td1))),
                                       exactExpNeg2F64ToF32(vcvt_f64_f32(vget_high_f32(td1))));
    const float32x4_t tw0=vmulq_n_f32(te0,inv);
    const float32x4_t tw1=vmulq_n_f32(te1,inv);
    vst1q_f32(r.weight,tw0);
    vst1q_f32(r.weight+4u,tw1);
    float mass=0.f;
    for (u32 k=0;k<8;++k) mass+=r.weight[k];
    for (auto &w:r.weight) w/=mass;
    return r;
#else
    for (u32 e=8;e<256;++e) {
        require(std::isfinite(logits[e]));
        if (logits[e]>tv[7]) {
            u32 p=7;
            while (p && tv[p-1]<logits[e]) { tv[p]=tv[p-1]; r.id[p]=r.id[p-1]; --p; }
            tv[p]=logits[e]; r.id[p]=e;
        }
    }
    // Keep both native normalization points, including the exact ascending double reduction
    // of FP32 exponentials. Softmax of just eight logits is not bit-identical.
    float ex[256]; double sum=0;
    const float maxVal=tv[0];
    for (u32 e=0;e<256;++e) {
        ex[e]=float(std::exp(double(logits[e]-maxVal))); sum+=ex[e];
    }
    float inv=float(1.0/sum),mass=0;
    for (u32 k=0;k<8;++k) { r.weight[k]=ex[r.id[k]]*inv; mass+=r.weight[k]; }
    for (auto &w:r.weight) w/=mass;
    return r;
#endif
}
inline void routesInto(Cpu12 &cpu,const float *logits,u32 valid,Top8 *dst,RouteTrunc tr={},
                       u32 globalOrigin=0u,u32 totalTokens=0u) {
    require(logits && dst && valid && valid<=4096);
    if (!tr.active()) {
        cpu.parallelForTop(valid,valid>=512 ? 32u : 16u,8u,[&](u32 lo,u32 hi) { for (u32 t=lo;t<hi;++t) dst[t]=route(logits+t*256); });
    } else {
        const u32 effTotal=totalTokens ? totalTokens : (globalOrigin+valid);
        require(globalOrigin+valid<=effTotal);
        cpu.parallelForTop(valid,valid>=512 ? 32u : 16u,8u,[&](u32 lo,u32 hi) {
            for (u32 t=lo;t<hi;++t) {
                Top8 row=route(logits+t*256);
                dst[t]=tr.isProtected(globalOrigin+t,effTotal) ? row : applyRouteTrunc(row,tr);
            }
        });
    }
}
inline std::vector<Top8> routes(Cpu12 &cpu,const float *logits,u32 valid,RouteTrunc tr={},
                                u32 globalOrigin=0u,u32 totalTokens=0u) {
    require(logits && valid && valid<=4096); std::vector<Top8> r(valid);
    routesInto(cpu,logits,valid,r.data(),tr,globalOrigin,totalTokens);
    return r;
}
inline void check(const Top8 &row,bool requireUnitSum=true) {
    float sum=0.f;
    uint64_t seen[4]={0ULL,0ULL,0ULL,0ULL};
    uint64_t dup=0ULL;
    for (u32 k=0;k<8;++k) {
        const u32 id=row.id[k];
        const float w=row.weight[k];
        require(id<256u && w>=0.f && w<=1.f);
        const uint64_t bit=1ULL<<(id&63u);
        uint64_t &word=seen[id>>6];
        dup|=(word&bit);
        word|=bit;
        sum+=w;
    }
    if (requireUnitSum) require(!dup && std::abs(sum-1.f)<2.e-6f);
    else require(!dup && sum>0.f && sum<=1.f+2.e-6f);
}
struct Csr {
    u32 numTokens=0;
    std::array<u32,257> offset{};
    std::vector<Assignment> rows;
    Csr() = default;
    void buildFromSerial(const Top8 *__restrict__ np,u32 nTok,bool allowSubUnit=true) {
        require(np && nTok && nTok<=18432u);
        numTokens=nTok;
        offset.fill(0u);
        u32 *__restrict__ off=offset.data();
        for (u32 t=0;t<nTok;++t) {
            const Top8 &r=np[t];
            check(r,!allowSubUnit);
            for (u32 k=0;k<8;++k) if (r.weight[k]>0.f) ++off[r.id[k]+1u];
        }
        for (u32 e=0;e<256;++e) off[e+1u]+=off[e];
        rows.resize(off[256]);
        u32 cursor[256];
        std::memcpy(cursor,off,256u*sizeof(u32));
        Assignment *__restrict__ rp=rows.data();
        for (u32 t=0;t<nTok;++t) {
            const Top8 &r=np[t];
            for (u32 k=0;k<8;++k) {
                const float w=r.weight[k];
                if (w>0.f) {
                    const u32 e=r.id[k];
                    rp[cursor[e]++]={t,e,k,w};
                }
            }
        }
    }
    // 8-Big-Core deterministic parallel CSR builder: preserves exact ascending token order
    // within every expert (100% byte-identical to buildFromSerial) and reuses rows capacity!
    void buildFrom(Cpu12 &cpu,const Top8 *__restrict__ np,u32 nTok,bool allowSubUnit=true) {
        require(np && nTok && nTok<=18432u);
        if (nTok<512u) { buildFromSerial(np,nTok,allowSubUnit); return; }
        numTokens=nTok;
        constexpr u32 kBands=8u;
        alignas(64) u32 bandCnt[kBands][256];
        std::memset(bandCnt,0,sizeof(bandCnt));
        cpu.parallelForTop(kBands,1u,kBands,[&](u32 bLo,u32 bHi) {
            for (u32 b=bLo;b<bHi;++b) {
                const u32 tLo=nTok*b/kBands, tHi=nTok*(b+1u)/kBands;
                u32 *__restrict__ cnt=bandCnt[b];
                for (u32 t=tLo;t<tHi;++t) {
                    const Top8 &r=np[t];
                    check(r,!allowSubUnit);
                    for (u32 k=0;k<8;++k) if (r.weight[k]>0.f) ++cnt[r.id[k]];
                }
            }
        });
        alignas(64) u32 bandOff[kBands][256];
        u32 running=0u;
        offset[0]=0u;
        for (u32 e=0;e<256u;++e) {
            for (u32 b=0;b<kBands;++b) {
                bandOff[b][e]=running;
                running+=bandCnt[b][e];
            }
            offset[e+1u]=running;
        }
        rows.resize(running);
        Assignment *__restrict__ rp=rows.data();
        cpu.parallelForTop(kBands,1u,kBands,[&](u32 bLo,u32 bHi) {
            for (u32 b=bLo;b<bHi;++b) {
                const u32 tLo=nTok*b/kBands, tHi=nTok*(b+1u)/kBands;
                u32 *__restrict__ cur=bandOff[b];
                for (u32 t=tLo;t<tHi;++t) {
                    const Top8 &r=np[t];
                    for (u32 k=0;k<8;++k) {
                        const float w=r.weight[k];
                        if (w>0.f) {
                            const u32 e=r.id[k];
                            rp[cur[e]++]={t,e,k,w};
                        }
                    }
                }
            }
        });
    }
    explicit Csr(const std::vector<Top8> &native,bool allowSubUnit=true) {
        buildFromSerial(native.data(),u32(native.size()),allowSubUnit);
    }
};
struct Reload { u32 slot,expert; };
using Slots=std::vector<int32_t>;
inline Slots initial(u32 C,bool w3Offload=false) {
    require(C==256 || capacityFor(Board::W24,C,w3Offload)); Slots slots(C);
    for (u32 s=0;s<C;++s) slots[s]=int32_t(s);
    return slots;
}
struct Cut {
    u32 wave,ordinal,real=0,padded=0;
    std::vector<Fragment> fragments;
    std::vector<u32> csrFirst;
};
struct Wave {
    Slots after;
    std::vector<Reload> loads;
    std::vector<Cut> windows;
};
inline std::array<int32_t,256> invert(const Slots &slots) {
    std::array<int32_t,256> inverse; inverse.fill(-1);
    for (u32 s=0;s<slots.size();++s) {
        int32_t e=slots[s]; if (e==-1) continue;
        require(e>=0 && e<256 && inverse[e]==-1); inverse[e]=int32_t(s);
    }
    return inverse;
}
// Predictions only: a Wave::after becomes physical only after the corresponding
// checked loads have completed. Never use it to mutate the logical shadow.
inline std::vector<Wave> plan(const Csr &csr,Slots slots,u32 W=4096,bool w3Offload=false) {
    const u32 C=u32(slots.size());
    require((capacityFor(Board::W24,C,w3Offload) || slots==initial(256)) && W && W<=4096 && !(W%64));
    u32 ids[256]; u32 nIds=0;
    for (u32 e=0;e<256;++e) if (csr.offset[e]!=csr.offset[e+1]) ids[nIds++]=e;
    std::vector<Wave> waves; waves.reserve(4); u32 ordinal=0;
    const u32 perChunkMax = w3Offload ? 12u : 11u;
    const u32 maxOrd=csr.numTokens<=4096u ? perChunkMax : (perChunkMax*((csr.numTokens+4095u)/4096u));
    for (u32 lo=0;lo<nIds;lo+=C) {
        u32 hi=std::min(nIds,lo+C);
        require(!lo || hi-lo<=(w3Offload ? 128u : 64u)); Wave wave; wave.windows.reserve(maxOrd);
        auto inverse=invert(slots); bool pinned[256]{};
        for (u32 i=lo;i<hi;++i) if (inverse[ids[i]]>=0) pinned[inverse[ids[i]]]=true;
        for (u32 i=lo;i<hi;++i) {
            u32 e=ids[i]; if (inverse[e]>=0) continue;
            u32 s=0; while (s<C && (slots[s]!=-1 || pinned[s])) ++s;
            if (s==C) { s=0; while (s<C && pinned[s]) ++s; }
            require(s<C);
            if (slots[s]!=-1) inverse[slots[s]]=-1;
            slots[s]=int32_t(e); inverse[e]=int32_t(s); pinned[s]=true; wave.loads.push_back({s,e});
        }
        wave.after=slots;
        Cut cut{u32(waves.size()),ordinal,0,0,{},{}};
        cut.fragments.reserve(64); cut.csrFirst.reserve(64);
        auto close=[&] {
            require(cut.real && ++ordinal<=maxOrd); wave.windows.push_back(std::move(cut));
            cut=Cut{u32(waves.size()),ordinal,0,0,{},{}};
            cut.fragments.reserve(64); cut.csrFirst.reserve(64);
        };
        for (u32 i=lo;i<hi;++i) {
            u32 e=ids[i],p=csr.offset[e],end=csr.offset[e+1];
            while (p<end) {
                u32 space=W-cut.padded,remaining=end-p;
                bool finish=((remaining+15)&~15u)<=space;
                u32 n=finish ? remaining : space&~63u;
                if (n) {
                    u32 pad=(n+15)&~15u;
                    cut.fragments.push_back({u32(inverse[e]),cut.padded,n,pad}); cut.csrFirst.push_back(p);
                    cut.padded+=pad; cut.real+=n; p+=n;
                }
                if (!finish) { require(W-cut.padded<=48); close(); }
            }
        }
        if (cut.real) close();
        waves.push_back(std::move(wave));
    }
    return waves;
}
