// Private modular unit included by pf70_maleoon_cl.h — do not include directly.

constexpr u32 nz(u32 m,u32 k) {
    return (k/512*32+m/128)*65536+((k%512/32)*128+m%128)*32+k%32;
}
constexpr u32 xn(u32 m,u32 k) { return (k/2048*4096+m)*2048+k%2048; }
inline float product(float a,float b) { volatile float p=a*b; return p; }
inline float finite(float x) { require(__builtin_isfinite(x)); return x; }
inline int8_t code(float v,float sc) {
    require(sc>0 && __builtin_isfinite(sc));
    float a=finite(v)/sc;
    if (a>=127.f) return 127;
    if (a<=-127.f) return -127;
    int i=int(a); float d=__builtin_fabsf(a-i);
    return int8_t(i+((d>.5f || (d==.5f && i%2)) ? (a<0 ? -1 : 1) : 0));
}
struct Staging {
    int8_t *a8;
    _Float16 *x16;
    float *sc,*rx;
    void store(u32 m,const float *x,float maximum) const {
        require(a8 && x16 && sc && rx && m<4096);
        float peak=__builtin_fmaxf(1.e-6f,finite(maximum));
        sc[m]=x ? peak/127.f : 0; rx[m]=x ? peak/16.f : 0;
        for (u32 k=0;k<8192;++k) {
            a8[nz(m,k)]=x ? code(x[k],sc[m]) : 0;
            x16[xn(m,k)]=x ? _Float16(x[k]/rx[m]) : _Float16(0);
        }
    }
};
// CPU execution of the 256-lane arithmetic, including the workgroup tree.
inline void cpu(u32 layer,u32 valid,float *h,const float *block,const float *gate,
                const float *nextNorm,Staging dst,float *status) {
    bool fused=layer!=0 && layer!=39;
    require(layer<40 && valid && valid<=4096 && h && block && gate && status && (!fused || nextNorm));
    for (u32 m=0;m<valid;++m) {
        float x[8192],peak=0;
        status[m]=1;
        for (u32 s=0;s<4;++s) {
            float ss[256]{};
            for (u32 c=0;c<2048;++c) {
                u32 i=m*8192+s*2048+c;
                float v=finite(h[i]+product(gate[m*4+s],block[m*2048+c]));
                h[i]=v;
                if (fused) ss[c%256]+=product(v,v);
            }
            if (!fused) continue;
            for (u32 step=128;step;step/=2)
                for (u32 j=0;j<step;++j) ss[j]+=ss[step+j];
            float inv=1.f/__builtin_sqrtf(finite(ss[0])/2048.f+1.e-6f);
            for (u32 c=0;c<2048;++c) {
                u32 k=s*2048+c;
                x[k]=finite(product(h[m*8192+k],nextNorm[k])*inv);
                peak=__builtin_fmaxf(peak,__builtin_fabsf(x[k]));
            }
        }
        if (fused) dst.store(m,x,peak);
        status[m]=0;
    }
    if (fused) for (u32 m=valid;m<((valid+127)&~127u);++m) dst.store(m,nullptr,0);
}

using Context=_cl_context*; using Queue=_cl_command_queue*; using Mem=_cl_mem*;
using Event=_cl_event*; using Kernel=_cl_kernel*;
using Transfer=int (*)(Queue,u32,const Mem*,u32,const Event*,Event*);
// Resolve from the selected platform, not the first ICD in the process.
// The owner must build pf70_post with options above and check FP capability.
struct Api {
    Mem (*clCreateBufferWithProperties)(Context,const u64*,u64,size_t,void*,int*);
    Transfer clEnqueueAcquireExternalMemObjectsKHR,clEnqueueReleaseExternalMemObjectsKHR;
    int (*clSetKernelArg)(Kernel,u32,size_t,const void*);
    int (*clEnqueueNDRangeKernel)(Queue,Kernel,u32,const size_t*,const size_t*,const size_t*,u32,const Event*,Event*);
    int (*clFinish)(Queue);
    int (*clGetEventInfo)(Event,u32,size_t,void*,size_t*);
    int (*clReleaseEvent)(Event);
    int (*clReleaseMemObject)(Mem);
    int (*clWaitForEvents)(u32,const Event*)=nullptr;
    int (*clFlush)(Queue)=nullptr;
    void check(const char *extensions) const {
        constexpr char ext[]="cl_khr_external_memory_dma_buf";
        bool found=false;
        if (extensions) for (const char *p=extensions;*p;++p)
            if ((p==extensions || p[-1]==' ') && !strncmp(p,ext,sizeof(ext)-1) &&
                (p[sizeof(ext)-1]==' ' || !p[sizeof(ext)-1])) found=true;
        require(found && clCreateBufferWithProperties && clEnqueueAcquireExternalMemObjectsKHR &&
                clEnqueueReleaseExternalMemObjectsKHR && clSetKernelArg && clEnqueueNDRangeKernel &&
                clFinish && clGetEventInfo && clReleaseEvent && clReleaseMemObject,Error::Visibility);
    }
};
// Driver callbacks implement real producer waits and consumer cache acquisition.
// validateStatus must acquire/invalidate and check all valid META status lanes.
struct Ownership {
    void *context;
    bool (*waitProducers)(void*);
    bool (*validateStatus)(void*,u32);
    bool (*deviceAcquire)(void*);
    void (*quarantine)(void*);
};
class Import {
    const Api api;
    Mem work=nullptr;
    Event foldEv[2]={nullptr,nullptr};
    std::vector<int8_t> cpuA8Stage; // 32 MiB normal cached host RAM for Mid-Post Phase 1->2 (ZERO DMA-BUF pollution!)
    bool poisoned=false,owned=false;
    void waitFoldSlot(Queue q,u32 slot) {
        if (!foldEv[slot]) return;
        bool ok=api.clWaitForEvents ? !api.clWaitForEvents(1,&foldEv[slot]) : !api.clFinish(q);
        if (api.clReleaseEvent(foldEv[slot])) ok=false;
        foldEv[slot]=nullptr;
        require(ok,Error::Visibility);
    }
    void releaseFoldEvents() {
        for (u32 s=0;s<2;++s) {
            if (foldEv[s]) { (void)api.clReleaseEvent(foldEv[s]); foldEv[s]=nullptr; }
        }
    }
public:
    Import(const Api &a,Context context,const char *extensions,int fd,u64 bytes):api(a) {
        api.check(extensions); require(context && fd>=0 && bytes==pf70_work_gm.n);
        int copy=dup(fd); require(copy>=0,Error::Visibility);
        // Upon a successful DMA-BUF import the ICD owns the duplicate only.
        u64 props[]={0x2067,u64(copy),0}; int err=-1;
        work=api.clCreateBufferWithProperties(context,props,1,bytes,nullptr,&err);
        if (!work || err) { close(copy); throw Error::Visibility; }
    }
    Import(const Import&)=delete;
    Import& operator=(const Import&)=delete;
    ~Import() { releaseFoldEvents(); if (work && !owned) api.clReleaseMemObject(work); }
    Mem mem() const { return work; }

    // Legacy KHR Acquire/Release path (retained for qualification & fake ICD tests).
    // nextNorm is a separate immutable device buffer, 8192 floats at offset
    // zero. Residual-only calls bind a null memory object and never read it.
    void run(Queue q,Kernel kernel,Mem nextNorm,u32 layer,u32 valid,Ownership fences) {
        require(!poisoned && !owned && work && q && kernel && layer<40 && valid && valid<=4096 &&
                (nextNorm || layer==0 || layer==39) && fences.waitProducers && fences.validateStatus &&
                fences.deviceAcquire && fences.quarantine);
        poisoned=true;
        Event acquire=nullptr,compute=nullptr,release=nullptr;
        size_t local=256,global=valid*local;
        bool ok=fences.waitProducers(fences.context) &&
            !api.clSetKernelArg(kernel,0,sizeof(work),&work) && !api.clSetKernelArg(kernel,1,sizeof(nextNorm),&nextNorm) &&
            !api.clSetKernelArg(kernel,2,sizeof(layer),&layer) && !api.clSetKernelArg(kernel,3,sizeof(valid),&valid);
        if (ok) {
            owned=!api.clEnqueueAcquireExternalMemObjectsKHR(q,1,&work,0,nullptr,&acquire);
            ok=owned && acquire && !api.clEnqueueNDRangeKernel(q,kernel,1,nullptr,&global,&local,1,&acquire,&compute)
               && compute;
            if (owned && acquire) {
                // An enqueue failure still requires a release after acquire.
                Event dep=ok ? compute : acquire;
                int rc=api.clEnqueueReleaseExternalMemObjectsKHR(q,1,&work,1,&dep,&release);
                ok=ok && !rc && release;
            }
            bool finished=api.clFinish(q)==0;
            ok=ok && finished;
            Event events[]={acquire,compute,release};
            for (Event e:events) if (e) {
                int status=-1;
                bool done=!api.clGetEventInfo(e,0x11D3,sizeof(status),&status,nullptr) && status==0;
                if (e==release && done && finished) owned=false;
                ok=ok && done;
                if (api.clReleaseEvent(e)) ok=false;
            }
        }
        if (!ok || owned || !fences.validateStatus(fences.context,valid) || !fences.deviceAcquire(fences.context)) {
            fences.quarantine(fences.context); throw Error::Visibility;
        }
        poisoned=false;
    }

    void acquireDirect(Queue q) {
        require(!poisoned && !owned && work && q);
        Event ev=nullptr;
        require(!api.clEnqueueAcquireExternalMemObjectsKHR(q,1,&work,0,nullptr,&ev) && ev,Error::Visibility);
        owned=true;
        require(!api.clReleaseEvent(ev),Error::Visibility);
    }

    void releaseDirect(Queue q,bool waitFinish=true) {
        require(!poisoned && owned && work && q);
        Event ev=nullptr;
        require(!api.clEnqueueReleaseExternalMemObjectsKHR(q,1,&work,0,nullptr,&ev) && ev,Error::Visibility);
        require(!api.clReleaseEvent(ev),Error::Visibility);
        if (waitFinish) {
            require(!api.clFinish(q),Error::Visibility);
            releaseFoldEvents();
        }
        owned=false;
    }

    // Race-free 2-slot ping-pong direct 0x2067 enqueue for KirinX90 Maleoon 916 ION DMA-BUF.
    // Guarantees any prior fold on parity^1 has completed before returning so CPU/NPU can safely
    // reuse FOLD_WIN[parity^1] and Output[parity^1] while GPU asynchronously folds parity!
    void enqueueFoldDirect(Queue q,Kernel foldKernel,u32 paritySpec,u32 valid) {
        const u32 parity=paritySpec&1u;
        require(!poisoned && work && q && foldKernel && (paritySpec & ~3u)==0u && valid && valid<=4096);
        waitFoldSlot(q,parity);
        size_t gsz[2]={512,valid}, lsz[2]={64,1};
        Event ev=nullptr;
        bool ok=!api.clSetKernelArg(foldKernel,0,sizeof(work),&work) &&
                !api.clSetKernelArg(foldKernel,1,sizeof(paritySpec),&paritySpec) &&
                !api.clSetKernelArg(foldKernel,2,sizeof(valid),&valid) &&
                !api.clEnqueueNDRangeKernel(q,foldKernel,2,nullptr,gsz,lsz,0,nullptr,&ev);
        if (ok && ev) foldEv[parity]=ev;
        if (ok && api.clFlush) (void)api.clFlush(q);
        require(ok,Error::Visibility);
        // Drain parity^1 before returning so caller's publish of nextFoldTbl -> FOLD_WIN[parity^1]
        // and next NPU launch into Output[parity^1] are 100% race-free!
        waitFoldSlot(q,parity^1u);
    }

    void drainFoldDirect(Queue q) {
        waitFoldSlot(q,0);
        waitFoldSlot(q,1);
    }

    void finishQueue(Queue q) {
        require(!poisoned && work && q,Error::Visibility);
        require(!api.clFinish(q),Error::Visibility);
        releaseFoldEvents();
    }

    // Async arbitrary 128-row-aligned [rowLo, rowHi) Maleoon GPU post_v2 enqueue (flushes & returns immediately!).
    // When rowHi < totalValid, sets skipPad bit so tail owner handles padding [totalValid, totalPadded).
    void enqueuePostV2RangeDirect(Queue q,Kernel p1Kernel,Kernel p2Kernel,Mem nextNormCl,
                                  bool fused,u32 rowLo,u32 rowHi,u32 totalValid,u32 blockMiB=248u) {
        require(!poisoned && work && q && p1Kernel && totalValid && totalValid<=4096u &&
                (rowLo & 127u)==0u && rowLo<=rowHi && rowHi<=totalValid &&
                (rowHi==totalValid || (rowHi & 127u)==0u) &&
                (blockMiB==248u || blockMiB==192u) && (!fused || (p2Kernel && nextNormCl)));
        if (rowLo==rowHi) return;
        const u32 fusedArg=(fused ? 1u : 0u) | (rowHi<totalValid ? 2u : 0u);
        const u32 blkArg=(rowLo<<16) | blockMiB;
        size_t g1[2]={256,rowHi-rowLo}, l1[2]={256,1};
        bool ok=!api.clSetKernelArg(p1Kernel,0,sizeof(work),&work) &&
                !api.clSetKernelArg(p1Kernel,1,sizeof(nextNormCl),&nextNormCl) &&
                !api.clSetKernelArg(p1Kernel,2,sizeof(fusedArg),&fusedArg) &&
                !api.clSetKernelArg(p1Kernel,3,sizeof(rowHi),&rowHi) &&
                !api.clSetKernelArg(p1Kernel,4,sizeof(blkArg),&blkArg) &&
                !api.clEnqueueNDRangeKernel(q,p1Kernel,2,nullptr,g1,l1,0,nullptr,nullptr);
        if (ok && fused && blockMiB==192u) {
            const u32 padEnd=(rowHi<totalValid) ? rowHi : ((totalValid+127u)&~127u);
            const u32 validArg2=(rowLo<<16) | rowHi;
            size_t g2[2]={1024,padEnd-rowLo}, l2[2]={4,16};
            ok=!api.clSetKernelArg(p2Kernel,0,sizeof(work),&work) &&
               !api.clSetKernelArg(p2Kernel,1,sizeof(nextNormCl),&nextNormCl) &&
               !api.clSetKernelArg(p2Kernel,2,sizeof(validArg2),&validArg2) &&
               !api.clEnqueueNDRangeKernel(q,p2Kernel,2,nullptr,g2,l2,0,nullptr,nullptr);
        }
        if (ok && api.clFlush) (void)api.clFlush(q);
        require(ok,Error::Visibility);
    }

    // High-bandwidth 1-pass (blockMiB=248) / 2-pass (blockMiB=192) pf70_post_v2 execution.
    // blockMiB = 248 for post-FFN Block (1 single pass, 384 MiB); blockMiB = 192 for mid-layer AO_F32.
    void runPostV2Direct(Queue q,Kernel p1Kernel,Kernel p2Kernel,Kernel p2StatusKernel,
                         Mem nextNorm,bool fused,u32 valid,u32 blockMiB=248u,bool waitFinish=true) {
        (void)p2StatusKernel;
        require(!poisoned && work && q && p1Kernel && valid && valid<=4096 &&
                (blockMiB==248u || blockMiB==192u) && (!fused || (p2Kernel && nextNorm)));
        u32 fusedU=fused ? 1u : 0u;
        size_t g1[2]={256,valid}, l1[2]={256,1};
        bool ok=!api.clSetKernelArg(p1Kernel,0,sizeof(work),&work) &&
                !api.clSetKernelArg(p1Kernel,1,sizeof(nextNorm),&nextNorm) &&
                !api.clSetKernelArg(p1Kernel,2,sizeof(fusedU),&fusedU) &&
                !api.clSetKernelArg(p1Kernel,3,sizeof(valid),&valid) &&
                !api.clSetKernelArg(p1Kernel,4,sizeof(blockMiB),&blockMiB) &&
                !api.clEnqueueNDRangeKernel(q,p1Kernel,2,nullptr,g1,l1,0,nullptr,nullptr);
        if (ok && fused && blockMiB==192u) {
            const u32 padded=(valid+127u)&~127u;
            size_t g2[2]={1024,padded}, l2[2]={4,16};
            ok=!api.clSetKernelArg(p2Kernel,0,sizeof(work),&work) &&
               !api.clSetKernelArg(p2Kernel,1,sizeof(nextNorm),&nextNorm) &&
               !api.clSetKernelArg(p2Kernel,2,sizeof(valid),&valid) &&
               !api.clEnqueueNDRangeKernel(q,p2Kernel,2,nullptr,g2,l2,0,nullptr,nullptr);
        }
        if (ok && waitFinish) {
            ok=!api.clFinish(q);
            releaseFoldEvents();
        }
        require(ok,Error::Visibility);
    }

#include "pf70_maleoon_post_cpu.inl"
#include "pf70_maleoon_post_fused_cpu.inl"

    // Empirical Wave-7 Pareto-optimal post248 split on KirinX90 (HAD-W24, top-app CPUs 0..19):
    //   1) Cached hostBlock (post_end, 80 calls): pure 8-Big-Core STNP+PRFM+civac saturates 59.5 GB/s
    //      (6.77 ms @ 4096, 6.14 ms @ 3673; 10T/12T/16T/20T are 4-22% slower due to SMT/little-core contention).
    //   2) DMA-248 Block (post_mid, 80 calls): 2-IP NPU opt0=4 [0, npuRows) || 8-Big-Core STNP+PRFM [npuRows, valid)
    //      (zero Maleoon GPU!) bypasses CPU DSU contention on warm sustained runs:
    //      valid=4096: 6.845/6.905 ms (58.8 GB/s) vs 8.088/9.032 ms pure CPU DMA-248 (-23.5% avg!)
    //      valid=3673: 6.053/6.135 ms (59.6 GB/s) vs 7.355/7.391 ms pure CPU DMA-248 (-17.0% avg!)
    static inline void recommendedPost248Split(u32 valid,u32 &npuRows,u32 &gpuRows) noexcept {
        npuRows=(valid>=3840u) ? 1280u : ((valid>=2048u) ? 1024u : 0u);
        gpuRows=0u;
    }

    // Strike E1 (Wave-3): True 3-IP Post V2 helper for NPU [0, npuRows) || Maleoon GPU [npuRows, gpuEnd) ||
    // 8-Core CPU [gpuEnd, valid). Caller launches NPU opt0=4 on [0, npuRows) concurrently on NpuSyncWorker,
    // then calls runPostV23Ip() which dispatches GPU asynchronously (clFlush) + runs CPU + finishes GPU!
    template<class ParallelFor>
    void runPostV23Ip(Queue q,Kernel p1Kernel,Kernel p2Kernel,Kernel p2StatusKernel,
                      Mem nextNormCl,const float *nextNormHost,uint8_t *workHost,
                      ParallelFor &&parFor,bool fused,u32 valid,u32 npuRows,u32 gpuRows,
                      u32 blockMiB=248u) {
        (void)p2StatusKernel;
        require(!poisoned && work && q && p1Kernel && valid && valid<=4096u &&
                (npuRows & 127u)==0u && npuRows<=valid && (blockMiB==248u || blockMiB==192u) &&
                (!fused || (p2Kernel && nextNormCl)));
        if (blockMiB==248u && (foldEv[0] || foldEv[1])) drainFoldDirect(q);
        const u32 gpuLo=npuRows;
        u32 gpuHi=gpuLo+(gpuRows & ~127u);
        if (gpuHi>valid || !workHost || (fused && !nextNormHost)) gpuHi=valid;
        if (gpuLo>=valid) {
            releaseFoldEvents();
            return;
        }
        if (!fused || blockMiB==248u) {
            if (gpuHi>gpuLo)
                enqueuePostV2RangeDirect(q,p1Kernel,p2Kernel,nextNormCl,fused,gpuLo,gpuHi,valid,blockMiB);
            if (gpuHi<valid)
                postRowsCpu(parFor,workHost,nextNormHost,fused,gpuHi,valid,blockMiB,0u);
            if (gpuHi>gpuLo) finishQueue(q);
            else releaseFoldEvents();
            return;
        }
        // blockMiB == 192u && fused: 2-phase barrier (safe when npuRows == 0; uses cached host cpuA8Stage!)
        if (gpuHi<valid && cpuA8Stage.size()<32ULL*MiB) cpuA8Stage.resize(32ULL*MiB);
        if (gpuHi>gpuLo) {
            const u32 fusedArg=1u | (gpuHi<valid ? 2u : 0u);
            const u32 blkArg=(gpuLo<<16) | 192u;
            size_t g1[2]={256,gpuHi-gpuLo}, l1[2]={256,1};
            bool ok=!api.clSetKernelArg(p1Kernel,0,sizeof(work),&work) &&
                    !api.clSetKernelArg(p1Kernel,1,sizeof(nextNormCl),&nextNormCl) &&
                    !api.clSetKernelArg(p1Kernel,2,sizeof(fusedArg),&fusedArg) &&
                    !api.clSetKernelArg(p1Kernel,3,sizeof(gpuHi),&gpuHi) &&
                    !api.clSetKernelArg(p1Kernel,4,sizeof(blkArg),&blkArg) &&
                    !api.clEnqueueNDRangeKernel(q,p1Kernel,2,nullptr,g1,l1,0,nullptr,nullptr);
            if (ok && api.clFlush) (void)api.clFlush(q);
            require(ok,Error::Visibility);
        }
        if (gpuHi<valid)
            postRowsCpu(parFor,workHost,nextNormHost,true,gpuHi,valid,192u,1u,cpuA8Stage.data());
        if (gpuHi>gpuLo) require(!api.clFinish(q),Error::Visibility);
        if (gpuHi>gpuLo) {
            const u32 padEnd=(gpuHi<valid) ? gpuHi : ((valid+127u)&~127u);
            const u32 validArg2=(gpuLo<<16) | gpuHi;
            size_t g2[2]={1024,padEnd-gpuLo}, l2[2]={4,16};
            bool ok=!api.clSetKernelArg(p2Kernel,0,sizeof(work),&work) &&
                    !api.clSetKernelArg(p2Kernel,1,sizeof(nextNormCl),&nextNormCl) &&
                    !api.clSetKernelArg(p2Kernel,2,sizeof(validArg2),&validArg2) &&
                    !api.clEnqueueNDRangeKernel(q,p2Kernel,2,nullptr,g2,l2,0,nullptr,nullptr);
            if (ok && api.clFlush) (void)api.clFlush(q);
            require(ok,Error::Visibility);
        }
        if (gpuHi<valid)
            postRowsCpu(parFor,workHost,nextNormHost,true,gpuHi,valid,192u,2u,cpuA8Stage.data());
        if (gpuHi>gpuLo) finishQueue(q);
        else releaseFoldEvents();
    }

    // Lever 1: Hybrid Maleoon 916 GPU [0, gpuRows) || 8-Core NEON CPU [gpuRows, valid) post_v2!
    // Keeps every buffer 100% 64B cache-line disjoint (gpuRows % 128 == 0) with zero ABI change.
    // For blockMiB == 248u with default gpuRowsOverride == 0u, runs pure 8-Core CPU postRowsCpu (gpuRows=0),
    // which hits the measured 56.2 GB/s KirinX90 LPDDR5X roofline (7.20 ms @ 4096 / 6.42 ms @ 3673).
    template<class ParallelFor>
    void runPostV2Hybrid(Queue q,Kernel p1Kernel,Kernel p2Kernel,Kernel p2StatusKernel,
                         Mem nextNormCl,const float *nextNormHost,uint8_t *workHost,
                         ParallelFor &&parFor,bool fused,u32 valid,u32 blockMiB=248u,
                         u32 gpuRowsOverride=0u) {
        if (!workHost || (fused && !nextNormHost) || (blockMiB!=248u && valid<256u)) {
            runPostV2Direct(q,p1Kernel,p2Kernel,p2StatusKernel,nextNormCl,fused,valid,blockMiB,true);
            return;
        }
        u32 gpuRows=0u;
        if (gpuRowsOverride) {
            gpuRows=gpuRowsOverride & ~127u;
        } else if (blockMiB==192u) {
            gpuRows=((valid*2u/8u)+64u) & ~127u;
        }
        if (gpuRows>=valid) {
            runPostV2Direct(q,p1Kernel,p2Kernel,p2StatusKernel,nextNormCl,fused,valid,blockMiB,true);
            return;
        }
        runPostV23Ip(q,p1Kernel,p2Kernel,p2StatusKernel,nextNormCl,nextNormHost,workHost,
                     parFor,fused,valid,0u,gpuRows,blockMiB);
    }

    // Quarantined imports survive failure until the session proves a drain.
    void releaseAfterDrain(bool drained) {
        require(drained && work,Error::Visibility);
        releaseFoldEvents();
        owned=true;
        require(!api.clReleaseMemObject(work),Error::Visibility); work=nullptr; owned=false;
    }
};

enum class Owner { CPU,GPU,NPU };
// Use only inside a synchronized CPU ownership interval. No prior clean of
// stale returned lines; the release callback cleans the new dirty contents.
inline bool dirtyLine(volatile u32 *line,const u32 *expected,const u32 *next) {
    require(line && !(uintptr_t(line)%64) && next);
    if (expected) for (u32 i=0;i<16;++i) if (line[i]!=expected[i]) return false;
    for (u32 i=0;i<16;++i) line[i]=next[i];
    return true;
}
struct Sentinel {
    // Each transition must wait for its predecessor, acquire, compare all 16
    // words on the named engine, overwrite and release. CPU writes stay dirty
    // until the release. A delayed predecessor tests the dependency chain.
    void *context;
    bool (*transfer)(void*,Owner,u32,const u32*,const u32*,bool);
};
inline void probe(Sentinel test,u32 seed) {
    require(test.transfer && seed);
    u32 expected[2][16]{},next[16];
    const Owner path[]={Owner::CPU,Owner::NPU,Owner::CPU,Owner::GPU,Owner::NPU,Owner::GPU,Owner::CPU,Owner::NPU,Owner::CPU};
    for (u32 round=0;round<8;++round) {
        u32 parity=round&1,stage=0;
        for (Owner owner:path) {
            for (u32 i=0;i<16;++i) next[i]=seed ^ ((1+round*9+stage)*0x9e3779b9u+i*0x01010101u);
            require(test.transfer(test.context,owner,parity,round<2 && !stage ? nullptr : expected[parity],next,
                                  (stage+round)%3==1),Error::Visibility);
            memcpy(expected[parity],next,sizeof(next)); ++stage;
        }
    }
}
