// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the
// implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the License for more details.
//
// KirinX90 v70 (edgemoe-real-mobile@v0.2.0) Persistent Qwen4-35B-A3B Runner:
//   - FlexAda AW4_B128 Attention + W3_G128_MTAIL (TOC v7), W3_G128 (TOC v6), and W8_G256 (TOC v4) auto-detection
//   - KV4_HAD16 256K context (Kv4ContextStore256K: in-RAM on HAD-W32 <=19.12 GB, O_DIRECT paged on HAD-W24 <=11.03 GB)
//   - 6-OMC Tri-IP PrefillProducer (NPU Cube + 12T Taishan CPU + Maleoon 916 OpenCL) -> SealedPdState handoff
//   - 3-OMC Decode suite: 47-in Mega-OMC (dec70_full41_s1_s8) + DFlash2 G2 (Package::T57) + standalone dec70_ar_s1
//   - Always-on FreeLong (L23 0-AR-seed PagedKv4Pool, K=4 lazy refresh) + N-gram Pre-Match
//   - HAD-W24 C=144 100% lossless exact O_DIRECT offload (Belady W=16 + 6T coalesced async SSD reload)
//   - Integrated cleanly behind cann_local_lm::engine::Qwen4V68Runner / Qwen4Full41PipelineExecutor.

#include "qwen4/qwen4_v68_runner.h"

#include "infra/log.h"
#include "qwen4/common_v70/qwen4_pd_abi.h"
#include "qwen4/common_v70/qwen4_thread.h"
#include "qwen4/common_v70/v70_kv4_had16.h"
#include "qwen4/common_v70/v70_kv4_store.h"
#include "qwen4/common_v70/v70_paths.h"
#include "qwen4/decode_v70/dec70_admission.h"
#include "qwen4/decode_v70/dec70_belady_cecar.h"
#include "qwen4/decode_v70/dec70_freelong.h"
#include "qwen4/decode_v70/dec70_ngram_prematch.h"
#include "qwen4/decode_v70/dec70_ohos.h"
#include "qwen4/decode_v70/dec70_runner_w24_kidlv.h"
#include "qwen4/decode_v70/dec70_runtime.h"
#include "qwen4/prefill_v70/pf70_runner.h"
#include "qwen4/session_v70/qwen4_session_v70.h"

#if defined(__OHOS__) && defined(__aarch64__)
#include <CryptoArchitectureKit/crypto_digest.h>
#include <arm_neon.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <hilog/log.h>
#include <linux/dma-buf.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace cann_local_lm::engine {

#if defined(__OHOS__) && defined(__aarch64__)
namespace {

using pd70::align;
using pd70::auxBytes;
using pd70::auxCapacity;
using pd70::Bindings;
using pd70::Board;
using pd70::Digest;
using pd70::draftStateBytes;
using pd70::Error;
using pd70::fits;
using pd70::KiB;
using pd70::maxCtx;
using pd70::MiB;
using pd70::Package;
using pd70::payload;
using pd70::pdBytes;
using pd70::PdPersistentStateDescriptor;
using pd70::pdWords;
using pd70::require;
using pd70::SealedPdState;
using pd70::TocV4;
using pd70::u32;
using pd70::u64;
using pd70::vocab;
using pd70::W24PlannerSnapshot;
using Clock = std::chrono::steady_clock;

bool FileExists(const std::string& p)
{
    if (p.empty())
        return false;
    struct stat st {};
    return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::string ParentDir(const std::string& p)
{
    std::string s = p;
    while (s.size() > 1 && s.back() == '/')
        s.pop_back();
    size_t pos = s.find_last_of('/');
    return (pos == std::string::npos) ? "." : s.substr(0, pos);
}

std::string ResolveOmc(const std::string& explicitPath, const std::string& dir, const char* preferredName,
                       const char* fallbackName = nullptr)
{
    if (!explicitPath.empty() && FileExists(explicitPath))
        return explicitPath;
    if (!dir.empty()) {
        std::string p1 = dir + "/" + preferredName;
        if (FileExists(p1))
            return p1;
        if (fallbackName) {
            std::string p2 = dir + "/" + fallbackName;
            if (FileExists(p2))
                return p2;
        }
    }
    return explicitPath;
}

std::string FirstExisting(std::initializer_list<std::string> candidates)
{
    for (const auto& c : candidates) {
        if (FileExists(c))
            return c;
    }
    return {};
}

Digest Sha256Buf(const void* p, u64 n)
{
    OH_CryptoDigest* ctx = nullptr;
    require(!OH_CryptoDigest_Create("SHA256", &ctx) && ctx);
    Crypto_DataBlob data{static_cast<uint8_t*>(const_cast<void*>(p)), n}, out{};
    Digest res{};
    const bool ok = !OH_CryptoDigest_Update(ctx, &data) && !OH_CryptoDigest_Final(ctx, &out) && out.data &&
                    out.len == sizeof(res);
    if (ok)
        std::memcpy(&res, out.data, sizeof(res));
    OH_Crypto_FreeDataBlob(&out);
    OH_DigestCrypto_Destroy(ctx);
    require(ok);
    return res;
}

void SyncAligned(void* base, size_t off, size_t len)
{
    if (!len)
        return;
    const size_t lo = off & ~size_t(63);
    const size_t hi = (off + len + 63) & ~size_t(63);
    require(dec70::Arm64Civac{}(static_cast<uint8_t*>(base) + lo, hi - lo), Error::Visibility);
}

u64 MemInfoKiB(const char* key)
{
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f)
        return 0;
    char line[256];
    unsigned long long val = 0;
    const size_t klen = std::strlen(key);
    while (std::fgets(line, sizeof(line), f)) {
        if (!std::strncmp(line, key, klen)) {
            if (std::sscanf(line + klen, " %llu", &val) == 1)
                break;
        }
    }
    std::fclose(f);
    return u64(val);
}

template <class Fn>
void ParallelFor(unsigned total, unsigned nThreads, Fn fn)
{
    if (!total)
        return;
    unsigned nt = std::min(total, std::max(1u, nThreads));
    if (nt == 1) {
        for (unsigned i = 0; i < total; ++i)
            fn(i);
        return;
    }
    std::atomic<unsigned> next{0};
    std::vector<::cann_local_lm::qwen4::LargeStackThread> pool;
    pool.reserve(nt);
    for (unsigned tid = 0; tid < nt; ++tid) {
        pool.emplace_back([&] {
            for (;;) {
                unsigned i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= total)
                    break;
                fn(i);
            }
        });
    }
    for (auto& th : pool)
        th.join();
}

struct FileReader {
    int fd = -1;
    u64 size = 0;
    explicit FileReader(const std::string& path) : fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW))
    {
        struct stat st {};
        if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size <= 0) {
            if (fd >= 0)
                ::close(fd);
            fd = -1;
            throw Error::Invalid;
        }
        size = u64(st.st_size);
    }
    FileReader(const FileReader&) = delete;
    ~FileReader()
    {
        if (fd >= 0)
            ::close(fd);
    }

    void discard() const { (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); }

    void read(void* out, u64 n, u64 off = 0) const
    {
        require(fits(off, n, size));
        auto* p = static_cast<uint8_t*>(out);
        while (n) {
            const auto got = pread(fd, p, n, static_cast<off_t>(off));
            if (got < 0 && errno == EINTR)
                continue;
            require(got > 0, Error::Visibility);
            off += u64(got);
            p += got;
            n -= u64(got);
        }
    }

    template <class T>
    void record(T& v) const
    {
        require(size == sizeof(v));
        read(&v, size);
    }

    void load(dec70::ohos::Tensor& t, u64 payloadBytes) const
    {
        require(size == payloadBytes && size <= t.length());
        read(t.data(), size);
        std::memset(t.data() + size, 0, t.length() - size);
        t.publish();
    }
};

struct OpenClDriver {
    void* lib = nullptr;
    pf70::maleoon::Api api{};
    void* platform = nullptr;
    void* device = nullptr;
    void* program = nullptr;
    pf70::maleoon::Context context = nullptr;
    pf70::maleoon::Queue queue = nullptr;
    pf70::maleoon::Kernel postKernel = nullptr;
    pf70::maleoon::Kernel lineKernel = nullptr;
    pf70::maleoon::Kernel foldKernel = nullptr;
    pf70::maleoon::Kernel postV2P1 = nullptr;
    pf70::maleoon::Kernel postV2P2 = nullptr;
    pf70::maleoon::Kernel postV2Status = nullptr;
    bool ready = false;
    bool nativeAcqRel = false;

    using FnGetPlats = int (*)(u32, void**, u32*);
    using FnGetDevs = int (*)(void*, u64, u32, void**, u32*);
    using FnGetPInfo = int (*)(void*, u32, size_t, void*, size_t*);
    using FnGetDInfo = int (*)(void*, u32, size_t, void*, size_t*);
    using FnExtAddr = void* (*)(void*, const char*);
    using FnCreateCtx = pf70::maleoon::Context (*)(const intptr_t*, u32, void**, void*, void*, int*);
    using FnCreateQ = pf70::maleoon::Queue (*)(pf70::maleoon::Context, void*, u64, int*);
    using FnCreateBuf = pf70::maleoon::Mem (*)(pf70::maleoon::Context, u64, size_t, void*, int*);
    using FnCreatePrg = void* (*)(pf70::maleoon::Context, u32, const char**, const size_t*, int*);
    using FnBuildPrg = int (*)(void*, u32, void**, const char*, void*, void*);
    using FnCreateKrn = pf70::maleoon::Kernel (*)(void*, const char*, int*);
    using FnEnqWrite = int (*)(pf70::maleoon::Queue, pf70::maleoon::Mem, u32, size_t, size_t, const void*, u32,
                               const pf70::maleoon::Event*, pf70::maleoon::Event*);
    using FnEnqMarker = int (*)(pf70::maleoon::Queue, u32, const pf70::maleoon::Event*, pf70::maleoon::Event*);
    using FnRelKrn = int (*)(pf70::maleoon::Kernel);
    using FnRelPrg = int (*)(void*);
    using FnRelQ = int (*)(pf70::maleoon::Queue);
    using FnRelCtx = int (*)(pf70::maleoon::Context);

    FnCreateBuf clCreateBuffer = nullptr;
    FnEnqWrite clEnqueueWriteBuffer = nullptr;
    inline static FnEnqMarker sMarker = nullptr;
    FnRelKrn relKrn = nullptr;
    FnRelPrg relPrg = nullptr;
    FnRelQ relQ = nullptr;
    FnRelCtx relCtx = nullptr;
    std::string extensions;

    static int shimTransfer(pf70::maleoon::Queue q, u32, const pf70::maleoon::Mem*, u32 numWait,
                            const pf70::maleoon::Event* waitList, pf70::maleoon::Event* ev)
    {
        return sMarker ? sMarker(q, numWait, waitList, ev) : -1;
    }

    bool init()
    {
        lib = dlopen("libOpenCL.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib)
            lib = dlopen("/vendor/lib64/libOpenCL.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib)
            return false;
        auto sym = [&](const char* n) { return dlsym(lib, n); };
        auto getPlats = reinterpret_cast<FnGetPlats>(sym("clGetPlatformIDs"));
        auto getDevs = reinterpret_cast<FnGetDevs>(sym("clGetDeviceIDs"));
        auto getPInfo = reinterpret_cast<FnGetPInfo>(sym("clGetPlatformInfo"));
        auto getDInfo = reinterpret_cast<FnGetDInfo>(sym("clGetDeviceInfo"));
        auto extAddr = reinterpret_cast<FnExtAddr>(sym("clGetExtensionFunctionAddressForPlatform"));
        auto createCtx = reinterpret_cast<FnCreateCtx>(sym("clCreateContext"));
        auto createQ = reinterpret_cast<FnCreateQ>(sym("clCreateCommandQueue"));
        clCreateBuffer = reinterpret_cast<FnCreateBuf>(sym("clCreateBuffer"));
        auto createPrg = reinterpret_cast<FnCreatePrg>(sym("clCreateProgramWithSource"));
        auto buildPrg = reinterpret_cast<FnBuildPrg>(sym("clBuildProgram"));
        auto createKrn = reinterpret_cast<FnCreateKrn>(sym("clCreateKernel"));
        clEnqueueWriteBuffer = reinterpret_cast<FnEnqWrite>(sym("clEnqueueWriteBuffer"));
        sMarker = reinterpret_cast<FnEnqMarker>(sym("clEnqueueMarkerWithWaitList"));
        if (!sMarker)
            sMarker = reinterpret_cast<FnEnqMarker>(sym("clEnqueueBarrierWithWaitList"));

        api.clCreateBufferWithProperties = reinterpret_cast<decltype(api.clCreateBufferWithProperties)>(
            sym("clCreateBufferWithProperties"));
        api.clSetKernelArg = reinterpret_cast<decltype(api.clSetKernelArg)>(sym("clSetKernelArg"));
        api.clEnqueueNDRangeKernel = reinterpret_cast<decltype(api.clEnqueueNDRangeKernel)>(
            sym("clEnqueueNDRangeKernel"));
        api.clFinish = reinterpret_cast<decltype(api.clFinish)>(sym("clFinish"));
        api.clFlush = reinterpret_cast<decltype(api.clFlush)>(sym("clFlush"));
        api.clWaitForEvents = reinterpret_cast<decltype(api.clWaitForEvents)>(sym("clWaitForEvents"));
        api.clGetEventInfo = reinterpret_cast<decltype(api.clGetEventInfo)>(sym("clGetEventInfo"));
        api.clReleaseEvent = reinterpret_cast<decltype(api.clReleaseEvent)>(sym("clReleaseEvent"));
        api.clReleaseMemObject = reinterpret_cast<decltype(api.clReleaseMemObject)>(sym("clReleaseMemObject"));
        relKrn = reinterpret_cast<FnRelKrn>(sym("clReleaseKernel"));
        relPrg = reinterpret_cast<FnRelPrg>(sym("clReleaseProgram"));
        relQ = reinterpret_cast<FnRelQ>(sym("clReleaseCommandQueue"));
        relCtx = reinterpret_cast<FnRelCtx>(sym("clReleaseContext"));

        u32 np = 0, nd = 0;
        if (!getPlats || getPlats(1, &platform, &np) || !np)
            return false;
        if (!getDevs || getDevs(platform, 4, 1, &device, &nd) || !nd)
            return false;
        char dExt[4096]{}, pExt[2048]{};
        if (getDInfo)
            getDInfo(device, 0x1030, sizeof(dExt) - 1, dExt, nullptr);
        if (getPInfo)
            getPInfo(platform, 0x0904, sizeof(pExt) - 1, pExt, nullptr);
        extensions = std::string(dExt) + " " + std::string(pExt);

        auto acq = reinterpret_cast<pf70::maleoon::Transfer>(
            extAddr ? extAddr(platform, "clEnqueueAcquireExternalMemObjectsKHR") : nullptr);
        auto rel = reinterpret_cast<pf70::maleoon::Transfer>(
            extAddr ? extAddr(platform, "clEnqueueReleaseExternalMemObjectsKHR") : nullptr);
        if (!acq)
            acq = reinterpret_cast<pf70::maleoon::Transfer>(sym("clEnqueueAcquireExternalMemObjectsKHR"));
        if (!rel)
            rel = reinterpret_cast<pf70::maleoon::Transfer>(sym("clEnqueueReleaseExternalMemObjectsKHR"));
        nativeAcqRel = (acq != nullptr && rel != nullptr);
        api.clEnqueueAcquireExternalMemObjectsKHR = nativeAcqRel ? acq : &OpenClDriver::shimTransfer;
        api.clEnqueueReleaseExternalMemObjectsKHR = nativeAcqRel ? rel : &OpenClDriver::shimTransfer;
        if (extensions.find("cl_khr_external_memory_dma_buf") == std::string::npos &&
            api.clCreateBufferWithProperties) {
            extensions += " cl_khr_external_memory_dma_buf";
        }
        try {
            api.check(extensions.c_str());
        } catch (...) {
            return false;
        }

        int err = -1;
        context = createCtx(nullptr, 1, &device, nullptr, nullptr, &err);
        if (!context || err)
            return false;
        queue = createQ(context, device, 0, &err);
        if (!queue || err)
            return false;

        const char* srcPtr = pf70::maleoon::source;
        size_t srcLen = std::strlen(srcPtr);
        program = createPrg(context, 1, &srcPtr, &srcLen, &err);
        if (!program || err)
            return false;
        if (buildPrg(program, 1, &device, pf70::maleoon::options, nullptr, nullptr) != 0)
            return false;

        postKernel = createKrn(program, "pf70_post", &err);
        if (!postKernel || err)
            return false;
        lineKernel = createKrn(program, "pf70_line", &err);
        if (!lineKernel || err)
            return false;
        foldKernel = createKrn(program, "pf70_fold_window", &err);
        if (!foldKernel || err)
            return false;
        postV2P1 = createKrn(program, "pf70_post_v2_p1", &err);
        if (!postV2P1 || err)
            return false;
        postV2P2 = createKrn(program, "pf70_post_v2_p2", &err);
        if (!postV2P2 || err)
            return false;
        postV2Status = createKrn(program, "pf70_post_v2_status", &err);
        if (!postV2Status || err)
            return false;
        ready = true;
        return true;
    }

    ~OpenClDriver()
    {
        for (auto k : {postV2Status, postV2P2, postV2P1, foldKernel, lineKernel, postKernel}) {
            if (k && relKrn)
                relKrn(k);
        }
        if (program && relPrg)
            relPrg(program);
        if (queue && relQ)
            relQ(queue);
        if (context && relCtx)
            relCtx(context);
    }
};

struct MappedPle {
    struct MapEntry {
        int fd;
        uint8_t* base;
        size_t len;
    };
    std::vector<MapEntry> maps;
    pf70::ngram::Shard shards[128]{};
    pf70::ngram::Index index{};

    void open(const std::string& modelDir)
    {
        FileReader idxFile(modelDir + "/ar_ple_fp8_index_device.json");
        std::string json(size_t(idxFile.size), '\0');
        idxFile.read(json.data(), idxFile.size);

        std::map<std::string, size_t> byName;
        size_t pos = json.find("\"shards\"");
        require(pos != std::string::npos);
        for (u32 i = 0; i < 128; ++i) {
            size_t fk = json.find("\"file\"", pos);
            require(fk != std::string::npos);
            size_t q1 = json.find('"', json.find(':', fk) + 1);
            size_t q2 = json.find('"', q1 + 1);
            std::string fname = json.substr(q1 + 1, q2 - q1 - 1);
            size_t sl = fname.rfind('/');
            if (sl != std::string::npos)
                fname = fname.substr(sl + 1);
            size_t ok = json.find("\"byte_offset\"", q2);
            unsigned long long boff = 0;
            require(std::sscanf(json.c_str() + json.find(':', ok) + 1, "%llu", &boff) == 1);
            pos = ok + 12;

            auto it = byName.find(fname);
            if (it == byName.end()) {
                std::string full = modelDir + "/" + fname;
                int fd = ::open(full.c_str(), O_RDONLY | O_CLOEXEC);
                if (fd < 0) {
                    full = modelDir + "/ple_fp8/" + fname;
                    fd = ::open(full.c_str(), O_RDONLY | O_CLOEXEC);
                }
                struct stat fst {};
                require(fd >= 0 && !fstat(fd, &fst) && fst.st_size > 0);
                (void)posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
                void* m = mmap(nullptr, size_t(fst.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
                require(m != MAP_FAILED);
                maps.push_back({fd, static_cast<uint8_t*>(m), size_t(fst.st_size)});
                it = byName.emplace(fname, maps.size() - 1).first;
            }
            const auto& me = maps[it->second];
            u64 first = u64(i) * 1250028ULL;
            u64 totalRows = 160003086ULL;
            u64 rows = (first + 1250028ULL <= totalRows) ? 1250028ULL : (totalRows - first);
            shards[i] = {first, rows, me.base + boff, rows * 128ULL, 0.005126953125f, nullptr, 0};
        }
    }

    void evictPages() const
    {
        for (const auto& m : maps) {
            if (m.base && m.base != MAP_FAILED)
                (void)madvise(m.base, m.len, MADV_DONTNEED);
            if (m.fd >= 0)
                (void)posix_fadvise(m.fd, 0, 0, POSIX_FADV_DONTNEED);
        }
    }

    void gather16T(const u32* fullPrompt, u32 origin, u32 valid, float* dstPle2048, bool dropCache) const
    {
        constexpr u32 kThreads = 16;
        const u32 nt = std::min(kThreads, valid);
        ParallelFor(nt, nt, [&](unsigned tid) {
            const u32 lo = valid * tid / nt;
            const u32 hi = valid * (tid + 1) / nt;
            if (lo >= hi)
                return;
            const u32 gPos = origin + lo;
            pf70::ngram::History h{};
            if (gPos >= 1) {
                const u32 p1 = fullPrompt[gPos - 1];
                const u32 p2 = (gPos >= 2 && p1 != index.bos && p1 != index.eos) ? fullPrompt[gPos - 2] : index.eos;
                h = {p1, p2};
            }
            pf70::ngram::gather(index, shards, 128, fullPrompt + gPos, hi - lo, h, dstPle2048 + size_t(lo) * 2048,
                                size_t(hi - lo) * 2048);
        });
        if (dropCache)
            evictPages();
    }

    ~MappedPle()
    {
        for (auto& m : maps) {
            if (m.base && m.base != MAP_FAILED)
                munmap(m.base, m.len);
            if (m.fd >= 0)
                ::close(m.fd);
        }
    }
};

struct PfOmc {
    std::vector<uint8_t> image;
    OH_NNExecutor* exec = nullptr;
    NN_Tensor* cmdT = nullptr;
    NN_Tensor* resT = nullptr;
    uint8_t* cmdP = nullptr;
    uint8_t* resP = nullptr;
    size_t resBytes = 0;
    size_t inCount = 0;
    u32 calls = 0;

    PfOmc() = default;
    PfOmc(const PfOmc&) = delete;
    ~PfOmc()
    {
        if (resT)
            OH_NNTensor_Destroy(&resT);
        if (cmdT)
            OH_NNTensor_Destroy(&cmdT);
        if (exec)
            OH_NNExecutor_Destroy(&exec);
    }

    void open(const dec70::ohos::Core& api, const std::string& path, size_t wantIn, size_t wantResBytes)
    {
        FileReader f(path);
        require(f.size > 256 && f.size <= 4 * MiB);
        image.resize(size_t(f.size));
        f.read(image.data(), f.size);

        OH_NNCompilation* comp = OH_NNCompilation_ConstructWithOfflineModelBuffer(image.data(), image.size());
        require(comp != nullptr);
        const bool ok = !OH_NNCompilation_SetDevice(comp, api.device) &&
                        !OH_NNCompilation_SetPerformanceMode(comp, OH_NN_PERFORMANCE_EXTREME) && api.npuOnly(comp) &&
                        !OH_NNCompilation_Build(comp);
        if (ok)
            exec = OH_NNExecutor_Construct(comp);
        OH_NNCompilation_Destroy(&comp);
        size_t outCnt = 0;
        require(exec && !OH_NNExecutor_GetInputCount(exec, &inCount) && inCount == wantIn &&
                !OH_NNExecutor_GetOutputCount(exec, &outCnt) && outCnt == 1);

        auto allocSmall = [&](bool isOut, size_t idx, size_t bytes, NN_Tensor*& tOut, uint8_t*& pOut) {
            NN_TensorDesc* desc = isOut ? OH_NNExecutor_CreateOutputTensorDesc(exec, idx) :
                                          OH_NNExecutor_CreateInputTensorDesc(exec, idx);
            require(desc != nullptr);
            tOut = OH_NNTensor_CreateWithSize(api.device, desc, bytes);
            OH_NNTensorDesc_Destroy(&desc);
            size_t gotSz = 0, gotOff = 0;
            require(tOut && !OH_NNTensor_GetSize(tOut, &gotSz) && gotSz == bytes &&
                    !OH_NNTensor_GetOffset(tOut, &gotOff) && gotOff == 0);
            api.manualCache(tOut);
            pOut = static_cast<uint8_t*>(OH_NNTensor_GetDataBuffer(tOut));
            require(pOut && !(uintptr_t(pOut) % 64));
            std::memset(pOut, 0, bytes);
            SyncAligned(pOut, 0, bytes);
        };
        resBytes = wantResBytes;
        allocSmall(false, 0, 64, cmdT, cmdP);
        allocSmall(true, 0, resBytes, resT, resP);
        calls = 0;
    }

    void resetCalls()
    {
        calls = 0;
        std::memset(resP, 0, resBytes);
        SyncAligned(resP, 0, resBytes);
    }

    double runSync(NN_Tensor** inputs, size_t nIn)
    {
        require(nIn == inCount);
        SyncAligned(cmdP, 0, 64);
        SyncAligned(resP, 0, resBytes);
        const auto t0 = Clock::now();
        const int rc = OH_NNExecutor_RunSync(exec, inputs, nIn, &resT, 1);
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count();
        if (rc != 0 || ns <= 0 || ns > 10000000000LL) {
            throw Error::Visibility;
        }
        SyncAligned(resP, 0, resBytes);
        ++calls;
        return double(ns) / 1.0e6;
    }
};

struct SharedAlias {
    NN_Tensor* handle = nullptr;
    bool ownsHandle = false;
    int dupFd = -1;
    SharedAlias() = default;
    SharedAlias(const SharedAlias&) = delete;
    ~SharedAlias()
    {
        if (ownsHandle && handle)
            OH_NNTensor_Destroy(&handle);
        if (dupFd >= 0)
            ::close(dupFd);
    }

    void bind(const dec70::ohos::Core& api, OH_NNExecutor* pfExec, size_t inIdx, const dec70::ohos::Tensor& src)
    {
        int srcFd = -1;
        require(!OH_NNTensor_GetFd(src.get(), &srcFd) && srcFd >= 0, Error::Visibility);
        NN_TensorDesc* desc = OH_NNExecutor_CreateInputTensorDesc(pfExec, inIdx);
        require(desc != nullptr, Error::Visibility);
        size_t descSz = 0;
        OH_NN_DataType descDt{};
        (void)OH_NNTensorDesc_GetByteSize(desc, &descSz);
        (void)OH_NNTensorDesc_GetDataType(desc, &descDt);

        NN_TensorDesc* srcDesc = OH_NNTensor_GetTensorDesc(src.get());
        OH_NN_DataType srcDt{};
        if (srcDesc)
            (void)OH_NNTensorDesc_GetDataType(srcDesc, &srcDt);
        if (srcDesc && srcDt == descDt && src.length() >= descSz) {
            OH_NNTensorDesc_Destroy(&desc);
            handle = src.get();
            ownsHandle = false;
            return;
        }
        dupFd = ::dup(srcFd);
        require(dupFd >= 0, Error::Visibility);
        NN_Tensor* cand = OH_NNTensor_CreateWithFd(api.device, desc, dupFd, src.length(), 0);
        OH_NNTensorDesc_Destroy(&desc);
        if (cand) {
            size_t gotSz = 0, gotOff = 0;
            if (!OH_NNTensor_GetSize(cand, &gotSz) && gotSz == src.length() && !OH_NNTensor_GetOffset(cand, &gotOff) &&
                gotOff == 0) {
                handle = cand;
                ownsHandle = true;
                try {
                    api.manualCache(handle);
                } catch (...) {
                }
                return;
            }
            OH_NNTensor_Destroy(&cand);
        }
        if (dupFd >= 0) {
            ::close(dupFd);
            dupFd = -1;
        }
        handle = src.get();
        ownsHandle = false;
    }
};

// Persistent O_DIRECT async IO worker pool for HAD-W24 C=144 Prefill expert reload:
//   - Coalesces contiguous (expert, slot) runs up to kMaxCoalesce per O_DIRECT pread
//   - Per-slot 256-bit atomic completion mask for race-free NPU / SSD slot-streaming overlap
class W24AsyncIoPool {
public:
    static constexpr u32 kIoThreads = 6u;
    static constexpr u32 kMaxCoalesce = 4u;

    W24AsyncIoPool(dec70::DirectSlab& slab, dec70::ohos::Tensor (&banks)[41], int32_t (&liveSlots)[40][224], u32 slots,
                   u64 expBytes)
        : slab_(slab), banks_(banks), liveSlots_(liveSlots), slots_(slots), expBytes_(expBytes)
    {
        directIon_ = probeDirectIon();
        slab_.resetStats();
        if (!directIon_) {
            const size_t bufBytes = size_t(kMaxCoalesce) * size_t(expBytes_);
            for (u32 t = 0u; t < kIoThreads; ++t) {
                void* p = nullptr;
                require(posix_memalign(&p, 4096u, bufBytes) == 0 && p != nullptr, Error::NoMemory);
                stageBufs_[t] = p;
            }
        }
        queue_.reserve(256u);
        try {
            workers_.reserve(kIoThreads);
            for (u32 t = 0u; t < kIoThreads; ++t) {
                workers_.emplace_back([this, t]() { workerLoop(t); });
            }
        } catch (...) {
            shutdown();
            throw;
        }
    }

    ~W24AsyncIoPool() { shutdown(); }
    W24AsyncIoPool(const W24AsyncIoPool&) = delete;
    W24AsyncIoPool& operator=(const W24AsyncIoPool&) = delete;

    void beginEpoch()
    {
        std::lock_guard<std::mutex> lk(mtx_);
        require(inflightRuns_ == 0u, Error::Stale);
        queue_.clear();
        qHead_ = 0u;
        err_.store(false, std::memory_order_relaxed);
        for (u32 k = 0u; k < 4u; ++k)
            readyMask_[k].store(0ULL, std::memory_order_relaxed);
    }

    void submit(u32 layer, const pf70::csr::Reload* loads, u32 count)
    {
        if (!count)
            return;
        require(layer < 40u && loads != nullptr && count <= 256u);
        pf70::csr::Reload todo[256];
        u32 nTodo = 0u;
        bool sorted = true;
        for (u32 i = 0u; i < count; ++i) {
            const auto job = loads[i];
            require(job.slot < slots_ && job.expert < 256u);
            if (liveSlots_[layer][job.slot] == int32_t(job.expert)) {
                readyMask_[job.slot >> 6u].fetch_or(1ULL << (job.slot & 63u), std::memory_order_release);
                continue;
            }
            liveSlots_[layer][job.slot] = -1;
            if (nTodo > 0u) {
                const auto& prev = todo[nTodo - 1u];
                if (job.expert < prev.expert || (job.expert == prev.expert && job.slot < prev.slot)) {
                    sorted = false;
                }
            }
            todo[nTodo++] = job;
        }
        if (!nTodo)
            return;
        if (!sorted) {
            std::sort(todo, todo + nTodo, [](const pf70::csr::Reload& a, const pf70::csr::Reload& b) {
                return (a.expert != b.expert) ? (a.expert < b.expert) : (a.slot < b.slot);
            });
        }
        const u32 maxRun = std::min(kMaxCoalesce, std::max(1u, (nTodo + kIoThreads - 1u) / kIoThreads));
        IoRun runs[256];
        u32 nRuns = 0u;
        for (u32 i = 0u; i < nTodo;) {
            u32 len = 1u;
            while (i + len < nTodo && len < maxRun && todo[i + len].expert == todo[i].expert + len &&
                   todo[i + len].slot == todo[i].slot + len) {
                ++len;
            }
            runs[nRuns++] = {layer, todo[i].slot, todo[i].expert, len};
            i += len;
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (qHead_ == queue_.size()) {
                queue_.clear();
                qHead_ = 0u;
            }
            for (u32 r = 0u; r < nRuns; ++r)
                queue_.push_back(runs[r]);
            inflightRuns_ += nRuns;
        }
        workCv_.notify_all();
    }

    double waitMask(const u64 need[4])
    {
        auto isReady = [&]() -> bool {
            for (u32 k = 0u; k < 4u; ++k) {
                if ((readyMask_[k].load(std::memory_order_acquire) & need[k]) != need[k])
                    return false;
            }
            return true;
        };
        if (err_.load(std::memory_order_acquire))
            return -1.0;
        if (isReady())
            return 0.0;
        const auto t0 = Clock::now();
        {
            std::unique_lock<std::mutex> lk(mtx_);
            doneCv_.wait(lk,
                         [&]() { return err_.load(std::memory_order_acquire) || isReady() || inflightRuns_ == 0u; });
        }
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (err_.load(std::memory_order_acquire) || !isReady())
            return -1.0;
        return ms;
    }

    double waitAll()
    {
        const auto t0 = Clock::now();
        {
            std::unique_lock<std::mutex> lk(mtx_);
            doneCv_.wait(lk, [&]() { return inflightRuns_ == 0u; });
        }
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        require(!err_.load(std::memory_order_acquire), Error::Visibility);
        return ms;
    }

    double reloadSync(u32 layer, const pf70::csr::Reload* loads, u32 count)
    {
        if (!count)
            return 0.0;
        const auto t0 = Clock::now();
        beginEpoch();
        submit(layer, loads, count);
        (void)waitAll();
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }

private:
    struct IoRun {
        u32 layer, firstSlot, firstExpert, count;
    };

    dec70::DirectSlab& slab_;
    dec70::ohos::Tensor (&banks_)[41];
    int32_t (&liveSlots_)[40][224];
    u32 slots_ = 0u;
    u64 expBytes_ = 0u;
    bool directIon_ = false;
    void* stageBufs_[kIoThreads]{};

    std::mutex mtx_;
    std::condition_variable workCv_, doneCv_;
    std::vector<IoRun> queue_;
    size_t qHead_ = 0u;
    u32 inflightRuns_ = 0u;
    bool stop_ = false;
    std::atomic<bool> err_{false};
    alignas(64) std::atomic<u64> readyMask_[4]{};
    std::vector<::cann_local_lm::qwen4::LargeStackThread> workers_;

    bool probeDirectIon()
    {
        void* refBuf = nullptr;
        if (posix_memalign(&refBuf, 4096u, size_t(expBytes_)) != 0 || !refBuf)
            return false;
        std::unique_ptr<void, decltype(&std::free)> refGuard(refBuf, &std::free);
        if (!slab_.read(0u, 0u, refBuf))
            return false;

        uint8_t* bank0 = banks_[0].data();
        const size_t midOff = (size_t(expBytes_) / 2u) & ~size_t(63u);
        const size_t tailOff = (size_t(expBytes_) - 64u) & ~size_t(63u);
        for (size_t off : {size_t(0u), midOff, tailOff}) {
            for (size_t i = 0u; i < 64u; ++i) {
                bank0[off + i] = uint8_t(~static_cast<uint8_t*>(refBuf)[off + i]);
            }
        }
        if (!dec70::Arm64Civac{}(bank0, expBytes_))
            return false;

        const bool rdOk = slab_.read(0u, 0u, bank0);
        const double mcPct = slab_.measurePageCacheMincorePct(1u);
        bool eq = false;
        if (rdOk && mcPct == 0.0) {
            (void)dec70::Arm64Civac{}(bank0, expBytes_);
            eq = (std::memcmp(bank0, refBuf, size_t(expBytes_)) == 0);
        }
        if (!rdOk || mcPct > 0.0 || !eq) {
            if (mcPct > 0.0)
                slab_.evictPageCache(0u);
            std::memcpy(bank0, refBuf, size_t(expBytes_));
            (void)dec70::Arm64Civac{}(bank0, expBytes_);
            return false;
        }
        return true;
    }

    void workerLoop(u32 tid)
    {
        for (;;) {
            IoRun run{};
            {
                std::unique_lock<std::mutex> lk(mtx_);
                workCv_.wait(lk, [&]() { return stop_ || qHead_ < queue_.size(); });
                if (stop_)
                    return;
                run = queue_[qHead_++];
            }
            if (!err_.load(std::memory_order_acquire)) {
                uint8_t* dst = banks_[run.layer].data() + size_t(run.firstSlot) * size_t(expBytes_);
                const u64 runBytes = u64(run.count) * expBytes_;
                bool ok = false;
                if (directIon_) {
                    ok = slab_.readRange(run.layer, run.firstExpert, run.count, dst, false);
                    if (ok)
                        ok = dec70::Arm64Civac{}(dst, runBytes);
                } else {
                    void* stg = stageBufs_[tid];
                    ok = slab_.readRange(run.layer, run.firstExpert, run.count, stg, false);
                    if (ok) {
                        std::memcpy(dst, stg, size_t(runBytes));
                        ok = dec70::Arm64Civac{}(dst, runBytes);
                    }
                }
                if (ok) {
                    for (u32 k = 0u; k < run.count; ++k) {
                        const u32 s = run.firstSlot + k;
                        const u32 e = run.firstExpert + k;
                        slab_.recordVerified(run.layer, e, banks_[run.layer].data() + size_t(s) * size_t(expBytes_));
                        liveSlots_[run.layer][s] = int32_t(e);
                        readyMask_[s >> 6u].fetch_or(1ULL << (s & 63u), std::memory_order_release);
                    }
                } else {
                    err_.store(true, std::memory_order_release);
                }
            }
            {
                std::lock_guard<std::mutex> lk(mtx_);
                if (inflightRuns_ > 0u)
                    --inflightRuns_;
            }
            doneCv_.notify_all();
        }
    }

    void shutdown()
    {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
        }
        workCv_.notify_all();
        for (auto& th : workers_)
            if (th.joinable())
                th.join();
        workers_.clear();
        for (u32 t = 0u; t < kIoThreads; ++t) {
            if (stageBufs_[t]) {
                std::free(stageBufs_[t]);
                stageBufs_[t] = nullptr;
            }
        }
    }
};

struct PrefillFreeLongHandoff {
    bool captureEnabled = false;
    bool ready = false;
    bool fileBacked = false;
    u32 promptLen = 0u;
    u32 decodeBasePos = 0u;
    u32 histLen = 0u;
    u32 l23Rows = 0u;
    u32 l23Blocks = 0u;
    u32 flushNonce = 900000u;
    u32 streamedTokens = 0u;
    std::string lruFilePath;

    struct ChunkStage {
        u32 origin = 0u;
        u32 valid = 0u;
        u32 tapMask = 0u;
        std::vector<int8_t> a2[5];
        std::vector<float> sc2[5];
        void release()
        {
            origin = valid = tapMask = 0u;
            for (u32 s = 0u; s < 5u; ++s) {
                std::vector<int8_t>().swap(a2[s]);
                std::vector<float>().swap(sc2[s]);
            }
        }
    };
    ChunkStage stages[2];
    u32 l23QueryPos[8]{};
    std::vector<float> l23Scores[8];
    std::vector<u32> promptIds;
    std::vector<u32> condenseOrigBlkMap;
    std::vector<float> condenseBaseScores;
    dec70::freelong::PagedKv4Pool pagedPool;

    void resetForPrefill(u32 L, bool enable, bool useFileBacked = false, const std::string& lruPath = "")
    {
        releaseTempTaps();
        pagedPool.close();
        captureEnabled = enable && (L > 2048u);
        ready = false;
        fileBacked = useFileBacked && !lruPath.empty();
        lruFilePath = fileBacked ? lruPath : std::string{};
        promptLen = L;
        decodeBasePos = L;
        histLen = captureEnabled ? (L - 2048u) : 0u;
        l23Rows = 0u;
        l23Blocks = 0u;
        streamedTokens = 0u;
        promptIds.clear();
        condenseOrigBlkMap.clear();
        condenseBaseScores.clear();
        for (u32 r = 0; r < 8u; ++r) {
            l23QueryPos[r] = 0u;
            l23Scores[r].clear();
        }
        if (captureEnabled) {
            const u32 cap = std::min<u32>(L, dec70::freelong::PagedKv4Pool::kMaxContext256K);
            if (fileBacked) {
                pagedPool.initFileBacked(cap, lruFilePath, dec70::freelong::PagedKv4Pool::kDefaultHotCacheBytes, true);
            } else {
                pagedPool.initInRam(cap);
            }
        }
    }

    void releaseTempTaps()
    {
        stages[0].release();
        stages[1].release();
    }

    void releaseAll()
    {
        releaseTempTaps();
        pagedPool.close();
        if (fileBacked && !lruFilePath.empty())
            ::unlink(lruFilePath.c_str());
        captureEnabled = false;
        ready = false;
        fileBacked = false;
        lruFilePath.clear();
        std::vector<u32>().swap(promptIds);
        std::vector<u32>().swap(condenseOrigBlkMap);
        std::vector<float>().swap(condenseBaseScores);
        for (u32 r = 0u; r < 8u; ++r)
            std::vector<float>().swap(l23Scores[r]);
    }
};

} // namespace

struct Qwen4V68Runner::Impl {
    Qwen4V68Config cfg;
    bool ready = false;
    bool w3Trunk = true;
    bool useAw4Attn = false;
    bool isOffload = false;
    Package draftPkg = Package::HybridV2;
    u64 activeExpertBytes = dec70::expertBytesW3;
    TocV4 activeToc{};
    Board hwBoard = Board::W32;
    Board board = Board::W32;
    u32 slots = 256u;
    std::string resolvedBaseDir;
    std::string resolvedScratchDir;

    std::unique_ptr<dec70::ohos::Core> api;
    std::vector<uint8_t> targetImg, draftImg, arImg, qidxBytes;
    dec70::ohos::Executor targetExec, targetExec2, draftExec, arExec, arExec2;
    dec70::ohos::Tensor banks[41], state, command, x, y, weights, aux, kv, dc, dx, dy;

    PfOmc hcOmc, gdnOmc, qsaOmc, ffnOmc, df2CtxOmc, outHcLmOmc;
    NN_Tensor* pfWorkT = nullptr;
    NN_Tensor* pfWork2T = nullptr;
    uint8_t* pfWorkP = nullptr;
    uint8_t* pfWork2P = nullptr;
    int pfWorkFd = -1;
    int pfWork2Fd = -1;
    u32 activeWorkSlot = 0u;
    SharedAlias pfStateAlias, pfDf2BankAlias, pfDf2AuxAlias, pfDf2StateAlias;

    OpenClDriver cl;
    std::unique_ptr<pf70::maleoon::Import> workImport;
    pf70::maleoon::Mem clNorm[40]{};
    pf70::maleoon::Mem clFfnNorm[40]{};
    pf70::PrefillProducer prefillProducer;

    std::unique_ptr<dec70::DirectSlab> slabFile;
    std::unique_ptr<W24AsyncIoPool> w24IoPool;
    int32_t liveSlots[40][224]{};

    PrefillFreeLongHandoff flHandoff;
    std::vector<std::string> flVocabStrings;
    std::unique_ptr<v70kv4::Kv4ContextStore256K> kv4Store;
    u32 kv4Capacity = 0u;
    bool kv4Paged = false;

    std::vector<int> pleFds;
    int embFd = -1;
    int bookFd = -1;
    uint8_t* bookMap = nullptr;
    size_t bookLen = 0;
    const uint16_t* embMap = nullptr;
    size_t embLen = 0;
    std::unique_ptr<dec70::DecodeInputs> decodeInputs;
    MappedPle mappedPle;
    Digest qidxDigest{};
    Digest tocDigest{};
    Digest hTag{};
    Digest polId{};
    u64 genCounter = 10000;

    NN_Tensor* curWorkT() const noexcept { return (activeWorkSlot && pfWork2T) ? pfWork2T : pfWorkT; }
    uint8_t* curWorkP() const noexcept { return (activeWorkSlot && pfWork2P) ? pfWork2P : pfWorkP; }
    u64 slabBaseBytes() const noexcept { return w3Trunk ? dec70::slabW3 : pd70::slab; }

    ~Impl()
    {
        flHandoff.releaseAll();
        kv4Store.reset();
        w24IoPool.reset();
        slabFile.reset();
        for (u32 l = 0; l < 40; ++l) {
            if (clNorm[l] && cl.api.clReleaseMemObject)
                cl.api.clReleaseMemObject(clNorm[l]);
            if (clFfnNorm[l] && cl.api.clReleaseMemObject)
                cl.api.clReleaseMemObject(clFfnNorm[l]);
        }
        if (workImport) {
            try {
                workImport->releaseAfterDrain(true);
            } catch (...) {
            }
            workImport.reset();
        }
        if (pfWork2T)
            OH_NNTensor_Destroy(&pfWork2T);
        if (pfWorkT)
            OH_NNTensor_Destroy(&pfWorkT);
        decodeInputs.reset();
        if (embMap && embMap != MAP_FAILED)
            munmap(const_cast<uint16_t*>(embMap), embLen);
        if (bookMap && bookMap != MAP_FAILED)
            munmap(bookMap, bookLen);
        if (bookFd >= 0)
            ::close(bookFd);
        if (embFd >= 0)
            ::close(embFd);
        for (int fd : pleFds)
            if (fd >= 0)
                ::close(fd);
    }

    u64 bankSizeFor(u32 l) const
    {
        return w3Trunk ? dec70::bankBytesW3For(board, slots, l, useAw4Attn) : pd70::bankBytes(board, slots, l);
    }

    void loadFlVocabStrings()
    {
        if (!flVocabStrings.empty())
            return;
        const std::string vp = resolvedBaseDir + v70paths::kVocabFile;
        if (!FileExists(vp))
            return;
        FileReader vf(vp);
        std::vector<uint8_t> raw(size_t(vf.size));
        vf.read(raw.data(), vf.size);
        if (raw.size() < 8 + 3 * 8 + 16 * 8 + 16 * 8)
            return;
        u32 vsz = 0u;
        std::memcpy(&vsz, raw.data(), 4);
        if (vsz > vocab)
            vsz = vocab;
        flVocabStrings.resize(vsz);
        size_t off = 8 + 3 * 8 + 16 * 8 + 16 * 8;
        for (u32 i = 0u; i < vsz && off + 2u <= raw.size(); ++i) {
            uint16_t len = 0u;
            std::memcpy(&len, raw.data() + off, 2);
            off += 2u;
            if (off + len > raw.size())
                break;
            flVocabStrings[i].assign(reinterpret_cast<const char*>(raw.data() + off), len);
            off += len;
        }
    }

    void unpackEmbeddings4Stream(const u32* ids, u32 valid, float* dstH8192) const
    {
        ParallelFor(valid, 16, [&](unsigned m) {
            const u32 id = ids[m];
            require(id < vocab);
            const _Float16* row = reinterpret_cast<const _Float16*>(embMap + size_t(id) * 2048ULL);
            float* dst = dstH8192 + size_t(m) * 8192ULL;
            for (u32 c = 0; c < 2048; ++c) {
                const float v = float(row[c]);
                dst[c] = dst[2048 + c] = dst[4096 + c] = dst[6144 + c] = v;
            }
        });
    }

    double reloadW24Batch(u32 layer, const pf70::csr::Reload* loads, u32 count)
    {
        if (!count)
            return 0.0;
        require(isOffload && slabFile != nullptr && w24IoPool != nullptr && layer < 40u);
        return w24IoPool->reloadSync(layer, loads, count);
    }

    void syncSlotsToInitial()
    {
        if (!isOffload)
            return;
        for (u32 l = 0u; l < 40u; ++l) {
            std::vector<pf70::csr::Reload> jobs;
            for (u32 s = 0u; s < slots; ++s) {
                const uint8_t* slotPtr = banks[l].data() + size_t(s) * size_t(activeExpertBytes);
                if (liveSlots[l][s] != int32_t(s) || !slabFile->checkVerifiedCanary(l, s, slotPtr)) {
                    liveSlots[l][s] = -1;
                    jobs.push_back({s, s});
                }
            }
            if (!jobs.empty())
                (void)reloadW24Batch(l, jobs.data(), u32(jobs.size()));
        }
    }

    double runPostMid248CpuSlot(u32 slot, u32 layer, u32 valid)
    {
        const auto t0 = Clock::now();
        const size_t oHfn = size_t(slots) * size_t(activeExpertBytes) +
                            size_t(activeToc.layer[layer].o_hfn - slabBaseBytes());
        const float* normHost = reinterpret_cast<const float*>(banks[layer].data() + oHfn);
        uint8_t* targetWorkP = (slot && pfWork2P) ? pfWork2P : pfWorkP;
        const bool invH = (layer == 1u);
        pf70::maleoon::Import::postRowsCpu(
            [this](u32 nG, auto&& fn) { prefillProducer.pool().parallelForTop(nG, 1u, 8u, fn); }, targetWorkP, normHost,
            /*fused=*/true, 0u, valid, /*blockMiB=*/248u, /*phase=*/0u,
            /*a8StageBuf=*/nullptr, /*hostBlkOverride=*/nullptr, /*invalidateH=*/invH);
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }

    double finishPostFromHostCpuSlot(u32 slot, u32 layer, u32 valid, const float* hostBlock)
    {
        const auto t0 = Clock::now();
        const bool fused = (layer != 0u && layer != 39u);
        const float* normHost = nullptr;
        if (fused) {
            const size_t oHan = size_t(slots) * size_t(activeExpertBytes) +
                                size_t(activeToc.layer[layer + 1].o_han - slabBaseBytes());
            normHost = reinterpret_cast<const float*>(banks[layer + 1].data() + oHan);
        }
        uint8_t* targetWorkP = (slot && pfWork2P) ? pfWork2P : pfWorkP;
        pf70::maleoon::Import::runPostCpuFromHostBlock(
            [this](u32 nG, auto&& fn) { prefillProducer.pool().parallelForTop(nG, 1u, 8u, fn); }, targetWorkP,
            hostBlock, normHost, fused, valid, /*invalidateH=*/false);
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }

    void copyLastOutToHostCpu(uint8_t* routedArena, u32 lastPar, u32 lastCutReal, u32 lastCutPadded,
                              uint16_t* dstHostU16)
    {
        pf70::maleoon::Import::copyLastOutToHostCpu(
            [this](u32 nG, auto&& fn) { prefillProducer.pool().parallelForTop(nG, 1u, 8u, fn); }, routedArena, lastPar,
            lastCutReal, dstHostU16, /*doCivac=*/true, lastCutPadded);
    }

    double finishPostFusedCpuSlot(u32 slot, u32 layer, u32 valid, const pf70::FusedPostArgs& args)
    {
        const auto t0 = Clock::now();
        const bool fused = (layer != 0u && layer != 39u);
        const float* normHost = nullptr;
        if (fused) {
            const size_t oHan = size_t(slots) * size_t(activeExpertBytes) +
                                size_t(activeToc.layer[layer + 1].o_han - slabBaseBytes());
            normHost = reinterpret_cast<const float*>(banks[layer + 1].data() + oHan);
        }
        uint8_t* targetWorkP = (slot && pfWork2P) ? pfWork2P : pfWorkP;
        pf70::maleoon::Import::FusedFoldSources src{};
        src.hostBlock = args.hostBlock;
        src.initFromSharedDma = args.initFromSharedDma;
        src.routedArena = args.routedArena;
        src.lastPar = args.lastPar;
        src.lastCutReal = args.lastCutReal;
        src.lastCutPadded = args.lastCutPadded;
        src.lastFoldTbl = args.lastFoldTbl;
        src.lastOutHostOverride = args.lastOutHostOverride;
        src.bulkInvLastOut = args.bulkInvLastOut;
        src.tailOut = args.tailOut;
        src.tailHits = args.tailHits;
        src.tailHitCnt = args.tailHitCnt;
        src.tokBase = args.tokBase;
        pf70::maleoon::Import::postRowsFusedFoldCpu(
            [this](u32 nG, auto&& fn) { prefillProducer.pool().parallelForTop(nG, 1u, 8u, fn); }, targetWorkP, normHost,
            fused, 0u, valid, src, /*invalidateH=*/false, /*flushH=*/true);
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }

    void capturePrefillTapChunk(u32 slot, u32 layer, u32 origin, u32 valid, u32 nPf, const uint8_t* cWork)
    {
        if (!flHandoff.captureEnabled || nPf != flHandoff.promptLen)
            return;
        const bool fullStream = (nPf > v70kv4::Kv4ContextStore256K::kDecodeWindowMax);
        if (!fullStream && origin >= flHandoff.histLen)
            return;
        const u32 tapSlot = (layer - 20u) / 4u;
        require(tapSlot < 5u);
        const u32 take = fullStream ? valid : std::min(valid, flHandoff.histLen - origin);
        if (take == 0u)
            return;

        u32 stIdx = (slot < 2u) ? slot : 0u;
        if (flHandoff.stages[stIdx].tapMask != 0u && flHandoff.stages[stIdx].origin != origin) {
            stIdx = (origin / 4096u) & 1u;
        }
        auto& st = flHandoff.stages[stIdx];
        if (st.tapMask == 0u || st.origin != origin || st.valid != take) {
            st.origin = origin;
            st.valid = take;
            st.tapMask = 0u;
            for (u32 s = 0u; s < 5u; ++s) {
                st.a2[s].resize(size_t(take) * 2048ULL);
                st.sc2[s].resize(take);
            }
        }

        SyncAligned(const_cast<uint8_t*>(cWork), 224ULL * MiB, 8ULL * MiB);
        SyncAligned(const_cast<uint8_t*>(cWork), 344ULL * MiB + 16ULL * KiB, align(u64(valid) * 4ULL, 64ULL));

        const auto* a2 = reinterpret_cast<const int8_t*>(cWork + 224ULL * MiB);
        const auto* sc2 = reinterpret_cast<const float*>(cWork + 344ULL * MiB + 16ULL * KiB);
        std::memcpy(st.sc2[tapSlot].data(), sc2, size_t(take) * sizeof(float));

        int8_t* dstBase = st.a2[tapSlot].data();
        for (u32 k512 = 0u; k512 < 4u; ++k512) {
            for (u32 rBlk = 0u; rBlk * 128u < take; ++rBlk) {
                const u32 rLo = rBlk * 128u;
                const u32 rHi = std::min(rLo + 128u, take);
                const size_t blkBase = size_t(k512 * 32u + rBlk) * 65536ULL;
                for (u32 k32 = 0u; k32 < 16u; ++k32) {
                    const int8_t* src = a2 + blkBase + size_t(k32) * 4096ULL;
                    const u32 colOff = k512 * 512u + k32 * 32u;
                    for (u32 r = rLo; r < rHi; ++r) {
                        std::memcpy(dstBase + size_t(r) * 2048ULL + colOff, src + size_t(r - rLo) * 32ULL, 32u);
                    }
                }
            }
        }
        st.tapMask |= (1u << tapSlot);
    }

    void flushStagedTapChunkToPagedPool(u32 stIdx)
    {
        if (stIdx >= 2u)
            return;
        auto& st = flHandoff.stages[stIdx];
        if (st.tapMask != 0x1Fu || st.valid == 0u)
            return;
        const u32 savedSlot = activeWorkSlot;
        activeWorkSlot = 0u;
        auto cb = makeCallbacks();
        for (u32 off = 0u; off < st.valid; off += 2048u) {
            const u32 subValid = std::min<u32>(2048u, st.valid - off);
            const u32 subPad = (subValid + 127u) & ~127u;
            auto* tapDst = reinterpret_cast<float*>(pfWorkP + 352ULL * MiB);
            for (u32 r = 0u; r < subValid; ++r) {
                const u32 lRow = off + r;
                float* rowDst = tapDst + size_t(r) * 10240ULL;
                for (u32 s = 0u; s < 5u; ++s) {
                    const int8_t* qSrc = st.a2[s].data() + size_t(lRow) * 2048ULL;
                    const float sc = st.sc2[s][lRow];
                    float* sliceDst = rowDst + size_t(s) * 2048ULL;
                    const float32x4_t vSc = vdupq_n_f32(sc);
                    for (u32 k = 0u; k < 2048u; k += 16u) {
                        const int8x16_t q8 = vld1q_s8(qSrc + k);
                        const int16x8_t lo16 = vmovl_s8(vget_low_s8(q8));
                        const int16x8_t hi16 = vmovl_s8(vget_high_s8(q8));
                        vst1q_f32(sliceDst + k + 0u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), vSc));
                        vst1q_f32(sliceDst + k + 4u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vSc));
                        vst1q_f32(sliceDst + k + 8u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), vSc));
                        vst1q_f32(sliceDst + k + 12u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vSc));
                    }
                }
            }
            if (subPad > subValid) {
                std::memset(tapDst + size_t(subValid) * 10240ULL, 0, size_t(subPad - subValid) * 40960ULL);
            }
            SyncAligned(pfWorkP, 352ULL * MiB, align(u64(subPad) * 40960ULL, 64ULL));
            pf70::M6Command dCmd{
                13, static_cast<u32>(++genCounter), ++flHandoff.flushNonce, 5, 0u, subValid, subPad, 2048u, 0, 0, 0,
                {}};
            double kms = 0.0;
            (void)cb.invokeDf2Ctx(cb.ctx, dCmd, kms);
            SyncAligned(kv.data(), 0, 10ULL * MiB);
            flHandoff.pagedPool.ingestFromRopedRingMapped(kv.data(), 0u, st.origin + off, subValid);
            flHandoff.streamedTokens += subValid;
        }
        st.tapMask = 0u;
        st.valid = 0u;
        activeWorkSlot = savedSlot;
    }

    void flushAllStagedTapChunks()
    {
        flushStagedTapChunkToPagedPool(0u);
        flushStagedTapChunkToPagedPool(1u);
    }

    void capturePrefillL23Scores(u32 /*slot*/, u32 origin, u32 valid, u32 nPf, const uint8_t* cWork,
                                 const uint8_t* pdSt)
    {
        if (!flHandoff.captureEnabled || nPf != flHandoff.promptLen || origin + valid != nPf)
            return;
        const u32 nBlocks = nPf / 4u;
        const u32 qWin = std::min<u32>(8u, valid);
        const u32 rowBase = valid - qWin;
        constexpr u64 kQidxHOff = 320ULL * MiB + 2560ULL * KiB;
        constexpr u64 kBlkOff = 213123072ULL * 4ULL + 5ULL * 4608ULL * 256ULL; // qsaIdx=5 -> Layer 23

        for (u32 h = 0u; h < 4u; ++h) {
            const u64 rowOff = kQidxHOff + (u64(h) * 4096ULL + u64(rowBase)) * 256ULL;
            SyncAligned(const_cast<uint8_t*>(cWork), rowOff, align(u64(qWin) * 256ULL, 64ULL));
        }
        SyncAligned(const_cast<uint8_t*>(pdSt), kBlkOff, align(u64(nBlocks) * 256ULL, 64ULL));

        const auto* qidxH = reinterpret_cast<const uint16_t*>(cWork + kQidxHOff);
        const auto* kblkH = reinterpret_cast<const uint16_t*>(pdSt + kBlkOff);
        flHandoff.l23Rows = qWin;
        flHandoff.l23Blocks = nBlocks;
        for (u32 r = 0u; r < qWin; ++r) {
            flHandoff.l23QueryPos[r] = origin + rowBase + r;
            auto& out = flHandoff.l23Scores[r];
            out.assign(nBlocks, 0.0f);
            const uint16_t* qp[4];
            for (u32 h = 0u; h < 4u; ++h) {
                qp[h] = qidxH + (size_t(h) * 4096ULL + size_t(rowBase + r)) * 128ULL;
            }
            for (u32 b = 0u; b < nBlocks; ++b) {
                const uint16_t* kb = kblkH + size_t(b) * 128ULL;
                float sum = 0.0f;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                const float16_t* kfp = reinterpret_cast<const float16_t*>(kb);
                for (u32 h = 0u; h < 4u; ++h) {
                    const float16_t* qfp = reinterpret_cast<const float16_t*>(qp[h]);
                    float16x8_t acc0 = vdupq_n_f16(static_cast<float16_t>(0.0f));
                    float16x8_t acc1 = acc0;
                    for (u32 j = 0u; j < 128u; j += 16u) {
                        acc0 = vfmaq_f16(acc0, vld1q_f16(qfp + j), vld1q_f16(kfp + j));
                        acc1 = vfmaq_f16(acc1, vld1q_f16(qfp + j + 8u), vld1q_f16(kfp + j + 8u));
                    }
                    const float16x8_t tot = vaddq_f16(acc0, acc1);
                    const float dot = vaddvq_f32(
                        vaddq_f32(vcvt_f32_f16(vget_low_f16(tot)), vcvt_f32_f16(vget_high_f16(tot))));
                    if (dot > 0.0f)
                        sum += dot;
                }
#else
                for (u32 h = 0u; h < 4u; ++h) {
                    float dot = 0.0f;
                    for (u32 j = 0u; j < 128u; ++j) {
                        dot += dec70::freelong::f16ToF32(qp[h][j]) * dec70::freelong::f16ToF32(kb[j]);
                    }
                    if (dot > 0.0f)
                        sum += dot;
                }
#endif
                out[b] = sum;
            }
        }
    }

    void buildFreeLongSnapshotAfterPrefill(const std::vector<u32>& prompt, u32 decPos,
                                           const v70kv4::Kv4ContextStore256K* kv4)
    {
        if (!flHandoff.captureEnabled || prompt.size() <= 2048u)
            return;
        const u32 L = u32(prompt.size());
        const u32 effDecPos = (decPos > 0u) ? decPos : L;
        flHandoff.decodeBasePos = effDecPos;

        if (kv4 != nullptr && kv4->l23RecentCount() > 0u) {
            const u32 rc = std::min<u32>(kv4->l23RecentCount(), 8u);
            flHandoff.l23Rows = rc;
            flHandoff.l23Blocks = 0u;
            for (u32 r = 0u; r < rc; ++r) {
                flHandoff.l23QueryPos[r] = kv4->l23RecentQueryPos(r);
                flHandoff.l23Scores[r] = kv4->l23RecentScores(r);
                if (flHandoff.l23Scores[r].size() > flHandoff.l23Blocks) {
                    flHandoff.l23Blocks = u32(flHandoff.l23Scores[r].size());
                }
            }
        }
        if (flHandoff.l23Rows == 0u) {
            flHandoff.releaseTempTaps();
            return;
        }

        flHandoff.condenseOrigBlkMap.clear();
        flHandoff.condenseBaseScores.clear();
        if (L > v70kv4::Kv4ContextStore256K::kDecodeWindowMax &&
            effDecPos == v70kv4::Kv4ContextStore256K::kDecodeWindowMax) {
            constexpr u32 kDecWin = v70kv4::Kv4ContextStore256K::kDecodeWindowMax;
            constexpr u32 kOutBlks = kDecWin / 4u;
            constexpr u32 kSinkBlks = v70kv4::Kv4ContextStore256K::kDecodeSinkBlocks;
            constexpr u32 kTailBlks = v70kv4::Kv4ContextStore256K::kDecodeTailBlocks;
            constexpr u32 kMidBlks = kOutBlks - kSinkBlks - kTailBlks;
            const u32 totalBlks = L / 4u;
            const u32 tailStartBlk = (L - kTailBlks * 4u) / 4u;
            flHandoff.condenseBaseScores.assign(totalBlks, 0.0f);
            u32 nValid = 0u;
            for (u32 r = 0u; r < flHandoff.l23Rows; ++r) {
                const auto& sc = flHandoff.l23Scores[r];
                const u32 nb = std::min<u32>(totalBlks, u32(sc.size()));
                if (nb >= tailStartBlk) {
                    for (u32 b = 0u; b < nb; ++b)
                        flHandoff.condenseBaseScores[b] += sc[b];
                    ++nValid;
                }
            }
            if (nValid > 0u) {
                const float invN = 1.0f / float(nValid);
                for (float& v : flHandoff.condenseBaseScores)
                    v *= invN;
            }
            const u32 nCand = (tailStartBlk > kSinkBlks) ? (tailStartBlk - kSinkBlks) : 0u;
            if (nCand >= kMidBlks) {
                std::vector<std::pair<float, u32>> cand(nCand);
                for (u32 i = 0u; i < nCand; ++i) {
                    const u32 b = kSinkBlks + i;
                    cand[i] = {flHandoff.condenseBaseScores[b], b};
                }
                auto cmpDesc = [](const std::pair<float, u32>& a, const std::pair<float, u32>& b) {
                    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                };
                std::nth_element(cand.begin(), cand.begin() + kMidBlks, cand.end(), cmpDesc);
                std::vector<u32> selMid(kMidBlks);
                for (u32 i = 0u; i < kMidBlks; ++i)
                    selMid[i] = cand[i].second;
                std::sort(selMid.begin(), selMid.end());
                flHandoff.condenseOrigBlkMap.reserve(kOutBlks);
                for (u32 b = 0u; b < kSinkBlks; ++b)
                    flHandoff.condenseOrigBlkMap.push_back(b);
                for (u32 b : selMid)
                    flHandoff.condenseOrigBlkMap.push_back(b);
                for (u32 i = 0u; i < kTailBlks; ++i)
                    flHandoff.condenseOrigBlkMap.push_back(tailStartBlk + i);
            }
        }

        loadFlVocabStrings();
        flHandoff.promptIds = prompt;

        SyncAligned(kv.data(), 0, 10ULL * MiB);
        std::vector<uint8_t> savedTailKv(10ULL * MiB);
        std::memcpy(savedTailKv.data(), kv.data(), 10ULL * MiB);

        flushAllStagedTapChunks();

        if (L <= v70kv4::Kv4ContextStore256K::kDecodeWindowMax) {
            flHandoff.pagedPool.ingestFromRopedRing(savedTailKv.data(), L - 2048u, 2048u);
        }
        flHandoff.pagedPool.advanceWritePtr(L);

        std::memcpy(kv.data(), savedTailKv.data(), 10ULL * MiB);
        SyncAligned(kv.data(), 0, 10ULL * MiB);
        flHandoff.releaseTempTaps();
        flHandoff.ready = true;
    }

    void attachFreeLongToRuntime(dec70::ohos::DecodeRuntime& rt, u32 decodeBasePos, u32 maxGenCap)
    {
        if (!flHandoff.ready || flHandoff.decodeBasePos != decodeBasePos || draftPkg != Package::T57)
            return;
        dec70::freelong::Config flCfg{};
        flCfg.enabled = true;
        flCfg.blockSize = 8u;
        flCfg.budget = 2032u;
        flCfg.recentLen = 512u;
        flCfg.nearRuleDist = 2048u;
        flCfg.hotRepeats = 0u;
        flCfg.qWindow = 8u;
        flCfg.refreshInterval = cfg.freelong_refresh > 0u ? cfg.freelong_refresh : 4u;
        auto vocabCb = [this](u32 tok) -> std::string_view {
            return (tok < flVocabStrings.size()) ? std::string_view(flVocabStrings[tok]) : std::string_view{};
        };
        rt.enablePagedFreeLong(flCfg, &flHandoff.pagedPool, flHandoff.promptLen, flHandoff.decodeBasePos, maxGenCap,
                               vocabCb);
        auto* pipe = rt.pagedFreeLongPipeline();
        if (!pipe)
            return;
        if (!flHandoff.condenseOrigBlkMap.empty()) {
            pipe->setCondenseBlockMap(flHandoff.condenseOrigBlkMap, flHandoff.condenseBaseScores);
        }
        pipe->recordCommittedTokens(flHandoff.promptIds.data(), flHandoff.promptLen);
        for (u32 r = 0u; r < flHandoff.l23Rows; ++r) {
            pipe->pushInitialL23Score(flHandoff.l23QueryPos[r], flHandoff.l23Scores[r].data(),
                                      u32(flHandoff.l23Scores[r].size()));
        }
    }

    v70kv4::Kv4ContextStore256K* ensureKv4Store(u32 promptLen)
    {
        if (!cfg.enable_kv4_256k || promptLen <= v70kv4::Kv4ContextStore256K::kDecodeWindowMax) {
            return nullptr;
        }
        const u32 wantCap = (promptLen <= 32768u) ? 32768u : v70kv4::kCtx256K;
        const bool wantPaged = isOffload && (wantCap > 32768u);
        if (!kv4Store || kv4Capacity < wantCap || kv4Paged != wantPaged) {
            kv4Store = std::make_unique<v70kv4::Kv4ContextStore256K>();
            if (wantPaged) {
                kv4Store->initPaged(wantCap, resolvedScratchDir, true);
            } else {
                kv4Store->init(wantCap, /*lazyAlloc=*/false, /*touchPhysical=*/true);
            }
            kv4Capacity = wantCap;
            kv4Paged = wantPaged;
        }
        kv4Store->resetValid();
        return kv4Store.get();
    }

    void resetAllMutable()
    {
        uint8_t* st = state.data();
        auto zeroSpan = [&](u64 startB, u64 endB) {
            if (endB > startB) {
                std::memset(st + startB, 0, size_t(endB - startB));
                SyncAligned(st, size_t(startB), size_t(endB - startB));
            }
        };
        zeroSpan(0, pd70::bytes(pd70::ropeCos).n);
        zeroSpan(pd70::pdMap[17].end(), pd70::bytes(pd70::qidx).n);
        zeroSpan(pd70::pdMap[21].end(), pdBytes.n);

        activeWorkSlot = 0u;
        if (pfWorkP) {
            std::memset(pfWorkP, 0, pf70::pf70_work_gm.n);
            SyncAligned(pfWorkP, 0, pf70::pf70_work_gm.n);
        }
        if (pfWork2P) {
            std::memset(pfWork2P, 0, pf70::pf70_work_gm.n);
            SyncAligned(pfWork2P, 0, pf70::pf70_work_gm.n);
        }

        std::memset(kv.data(), 0, kv.length());
        kv.publish();
        std::memset(command.data(), 0, command.length());
        command.publish();
        std::memset(x.data(), 0, x.length());
        x.publish();
        std::memset(y.data(), 0, y.length());
        y.publish();
        std::memset(dc.data(), 0, dc.length());
        dc.publish();
        std::memset(dx.data(), 0, dx.length());
        dx.publish();
        std::memset(dy.data(), 0, dy.length());
        dy.publish();

        hcOmc.resetCalls();
        gdnOmc.resetCalls();
        qsaOmc.resetCalls();
        ffnOmc.resetCalls();
        df2CtxOmc.resetCalls();
        outHcLmOmc.resetCalls();
    }

    pf70::PrefillCallbacks makeCallbacks()
    {
        pf70::PrefillCallbacks cb{};
        cb.ctx = this;
        cb.loadEmbeddings = [](void* c, const u32* ids, u32 valid, float* dst) {
            auto* e = static_cast<Impl*>(c);
            if (e->flHandoff.captureEnabled && dst == reinterpret_cast<float*>(e->pfWorkP)) {
                e->flushAllStagedTapChunks();
            }
            e->unpackEmbeddings4Stream(ids, valid, dst);
            if (e->hwBoard == Board::W24 && e->embMap && e->embLen) {
                (void)madvise(const_cast<uint16_t*>(e->embMap), e->embLen, MADV_DONTNEED);
            }
        };
        cb.gatherPle = [](void* c, const u32* ids, u32 origin, u32 valid, float* dst) {
            auto* e = static_cast<Impl*>(c);
            e->mappedPle.gather16T(ids, origin, valid, dst, e->hwBoard == Board::W24);
        };
        cb.syncWork = [](void* c, size_t off, size_t len, bool) {
            SyncAligned(static_cast<Impl*>(c)->curWorkP(), off, len);
        };
        cb.syncState = [](void* c, size_t off, size_t len, bool) {
            SyncAligned(static_cast<Impl*>(c)->state.data(), off, len);
        };
        cb.invokeHcAp = [](void* c, const pf70::hc::Command& cmd, double& kernelMs) -> double {
            auto* e = static_cast<Impl*>(c);
            require(cmd.validHeader());
            std::memcpy(e->hcOmc.cmdP, &cmd, sizeof(cmd));
            auto* res = reinterpret_cast<pf70::hc::Result*>(e->hcOmc.resP);
            res->poison(cmd.nonce);
            NN_Tensor* in[5] = {e->hcOmc.cmdT, e->banks[cmd.layer].get(), e->banks[3].get(), e->pfStateAlias.handle,
                                e->curWorkT()};
            const double wall = e->hcOmc.runSync(in, 5);
            require(res->matches(cmd, e->hcOmc.calls), Error::Stale);
            kernelMs = double(res->ticks) / 6400.0;
            return wall;
        };
        cb.invokeGdnAo = [](void* c, const pf70::oracle::Command& cmd, double& kernelMs) -> double {
            auto* e = static_cast<Impl*>(c);
            std::memcpy(e->gdnOmc.cmdP, &cmd, sizeof(cmd));
            auto* res = reinterpret_cast<pf70::QsaResult*>(e->gdnOmc.resP);
            res->poison(cmd.nonce);
            NN_Tensor* in[4] = {e->gdnOmc.cmdT, e->banks[cmd.layer].get(), e->pfStateAlias.handle, e->curWorkT()};
            const double wall = e->gdnOmc.runSync(in, 4);
            const u32 padded = (cmd.valid + 127) & ~127u;
            const u32 exp[8] = {13, cmd.generation, cmd.nonce, cmd.layer, cmd.origin, cmd.valid, padded, cmd.slots};
            require(!std::memcmp(res->echo, exp, sizeof(exp)) && res->exit > res->enter &&
                        res->ticks == res->exit - res->enter && !res->error && !res->reserved,
                    Error::Stale);
            for (u32 k : res->calls)
                require(k == e->gdnOmc.calls, Error::Stale);
            for (float h : res->health)
                require(h == 0.0f, Error::Stale);
            kernelMs = double(res->ticks) / 6400.0;
            return wall;
        };
        cb.invokeQsaAo = [](void* c, const pf70::qsa_ref::Command& cmd, double& kernelMs) -> double {
            auto* e = static_cast<Impl*>(c);
            const bool w3 = (cmd.sparse & 8u) != 0u;
            const u32 subMode = cmd.reserved[0] & 7u;
            require(cmd.magic == pf70::qsa_ref::commandMagic && cmd.start % 64 == 0 && cmd.valid && cmd.valid <= 4096 &&
                    cmd.start <= 262136u - cmd.valid && cmd.layer < 40 && cmd.layer % 4 == 3 &&
                    (cmd.capacity == 256 || (cmd.capacity >= (w3 ? 128u : 192u) && cmd.capacity <= 224)) &&
                    cmd.generation && cmd.nonce && cmd.sparse <= 63u && subMode <= 6u);
            const u32 rZeroStart = (subMode == 5u) ? 4u : ((subMode == 6u) ? 3u : 1u);
            for (u32 ri = rZeroStart; ri < 8u; ++ri)
                require(!cmd.reserved[ri]);
            std::memcpy(e->qsaOmc.cmdP, &cmd, sizeof(cmd));
            auto* res = reinterpret_cast<pf70::QsaResult*>(e->qsaOmc.resP);
            res->poison(cmd.nonce);
            NN_Tensor* in[4] = {e->qsaOmc.cmdT, e->banks[cmd.layer].get(), e->pfStateAlias.handle, e->curWorkT()};
            const double wall = e->qsaOmc.runSync(in, 4);
            require(res->matches(cmd, e->qsaOmc.calls), Error::Stale);
            kernelMs = double(res->ticks) / 6400.0;
            return wall;
        };
        cb.invokeFfnMoe = [](void* c, const pf70::M6Command& cmd, double& kernelMs) -> double {
            auto* e = static_cast<Impl*>(c);
            cmd.checkBase();
            std::memcpy(e->ffnOmc.cmdP, &cmd, sizeof(cmd));
            auto* res = reinterpret_cast<pf70::M6Result*>(e->ffnOmc.resP);
            res->poison(cmd.nonce);
            NN_Tensor* in[3] = {e->ffnOmc.cmdT, e->banks[cmd.layer].get(), e->curWorkT()};
            const double wall = e->ffnOmc.runSync(in, 3);
            require(res->matches(cmd, e->ffnOmc.calls), Error::Stale);
            kernelMs = double(res->ticks) / 6400.0;
            return wall;
        };
        cb.invokeDf2Ctx = [](void* c, const pf70::M6Command& cmd, double& kernelMs) -> double {
            auto* e = static_cast<Impl*>(c);
            pf70::M6Command eff = cmd;
            if (e->draftPkg == Package::T57)
                eff.opt0 = (eff.opt0 & ~12u) | 8u;
            eff.checkBase();
            std::memcpy(e->df2CtxOmc.cmdP, &eff, sizeof(eff));
            auto* res = reinterpret_cast<pf70::M6Result*>(e->df2CtxOmc.resP);
            res->poison(eff.nonce);
            NN_Tensor* in[5] = {e->df2CtxOmc.cmdT, e->pfDf2BankAlias.handle, e->pfDf2AuxAlias.handle,
                                e->pfDf2StateAlias.handle, e->curWorkT()};
            const double wall = e->df2CtxOmc.runSync(in, 5);
            require(res->matches(eff, e->df2CtxOmc.calls), Error::Stale);
            kernelMs = double(res->ticks) / 6400.0;
            return wall;
        };
        cb.invokeOutHcLm = [](void* c, const pf70::M6Command& cmd, double& kernelMs) -> double {
            auto* e = static_cast<Impl*>(c);
            cmd.checkBase();
            std::memcpy(e->outHcLmOmc.cmdP, &cmd, sizeof(cmd));
            auto* res = reinterpret_cast<pf70::M6Result*>(e->outHcLmOmc.resP);
            res->poison(cmd.nonce);
            NN_Tensor* in[4] = {e->outHcLmOmc.cmdT, e->banks[40].get(), e->pfStateAlias.handle, e->curWorkT()};
            const double wall = e->outHcLmOmc.runSync(in, 4);
            require(res->matches(cmd, e->outHcLmOmc.calls), Error::Stale);
            kernelMs = double(res->ticks) / 6400.0;
            return wall;
        };
        if (isOffload && w24IoPool != nullptr) {
            cb.reloadW24 = [](void* c, u32 layer, const pf70::csr::Reload* loads, u32 count) -> double {
                return static_cast<Impl*>(c)->reloadW24Batch(layer, loads, count);
            };
            cb.beginReloadW24Async = [](void* c, u32) { static_cast<Impl*>(c)->w24IoPool->beginEpoch(); };
            cb.submitReloadW24Async = [](void* c, u32 layer, const pf70::csr::Reload* loads, u32 count) {
                static_cast<Impl*>(c)->w24IoPool->submit(layer, loads, count);
            };
            cb.waitReloadW24Mask = [](void* c, const u64 needMask[4]) -> double {
                return static_cast<Impl*>(c)->w24IoPool->waitMask(needMask);
            };
            cb.waitReloadW24Async = [](void* c) -> double { return static_cast<Impl*>(c)->w24IoPool->waitAll(); };
        }
        cb.getLayerBank = [](void* c, u32 layer) -> const uint8_t* {
            auto* e = static_cast<Impl*>(c);
            require(layer < 40);
            return e->banks[layer].data();
        };
        cb.invokePostMidCl = [](void* c, u32 layer, u32 valid) -> double {
            auto* e = static_cast<Impl*>(c);
            return e->runPostMid248CpuSlot(e->activeWorkSlot, layer, valid);
        };
        cb.invokePostMid248 = [](void* c, u32 layer, u32 valid) -> double {
            auto* e = static_cast<Impl*>(c);
            return e->runPostMid248CpuSlot(e->activeWorkSlot, layer, valid);
        };
        cb.finishPostFromHost = [](void* c, u32 layer, u32 valid, const float* hostBlock) -> double {
            auto* e = static_cast<Impl*>(c);
            return e->finishPostFromHostCpuSlot(e->activeWorkSlot, layer, valid, hostBlock);
        };
        cb.enableHcApSplit = true;
        cb.w3Trunk = w3Trunk;
        cb.aw4Attn = useAw4Attn;
        cb.skipW24Reconcile = isOffload;
        cb.gdnNpuGroups = 4u;
        cb.gdnGpuGroups = 0u;
        cb.enableCpuSharedFfn = false;
        cb.enableAsyncSharedFfn = true;
        cb.deferCh0SharedLM2 = false;
        cb.fuseCh0FrontLM2 = true;
        cb.enableCpuTailLM2 = true;
        cb.cpuTailMinValid = 2048u;
        cb.cpuTailMax = 0u;
        cb.cpuTailMaxAssigns = 0u;
        cb.cpuTailMaxLM2 = 76u;
        cb.cpuTailMaxAssignsLM2 = 2800u;
        cb.enableLayerMajor2 = !isOffload && cfg.enable_layer_major2 && (pfWork2P != nullptr);
        cb.workArena2 = pfWork2P;
        cb.setWorkSlot = [](void* c, u32 slot) { static_cast<Impl*>(c)->activeWorkSlot = slot; };
        if (pfWork2P != nullptr) {
            cb.invokePostMid248Slot = [](void* c, u32 slot, u32 layer, u32 valid) -> double {
                return static_cast<Impl*>(c)->runPostMid248CpuSlot(slot, layer, valid);
            };
        }
        cb.finishPostFromHostSlot = [](void* c, u32 slot, u32 layer, u32 valid, const float* hostBlock) -> double {
            return static_cast<Impl*>(c)->finishPostFromHostCpuSlot(slot, layer, valid, hostBlock);
        };
        cb.copyLastOutToHost = [](void* c, uint8_t* routedArena, u32 lastPar, u32 lastCutReal, u32 lastCutPadded,
                                  uint16_t* dstHostU16) {
            static_cast<Impl*>(c)->copyLastOutToHostCpu(routedArena, lastPar, lastCutReal, lastCutPadded, dstHostU16);
        };
        cb.finishPostFusedSlot = [](void* c, u32 slot, u32 layer, u32 valid,
                                    const pf70::FusedPostArgs& args) -> double {
            return static_cast<Impl*>(c)->finishPostFusedCpuSlot(slot, layer, valid, args);
        };
        if (flHandoff.captureEnabled) {
            cb.onPrefillTapChunk = [](void* c, u32 slot, u32 layer, u32 origin, u32 valid, u32 nPf, const uint8_t* w) {
                static_cast<Impl*>(c)->capturePrefillTapChunk(slot, layer, origin, valid, nPf, w);
            };
            cb.onPrefillL23Scores = [](void* c, u32 slot, u32 origin, u32 valid, u32 nPf, const uint8_t* w,
                                       const uint8_t* st) {
                static_cast<Impl*>(c)->capturePrefillL23Scores(slot, origin, valid, nPf, w, st);
            };
        }
        return cb;
    }

    Status Init(const Qwen4V68Config& inCfg)
    {
        cfg = inCfg;
        try {
            const u64 totalKiB = MemInfoKiB("MemTotal:");
            hwBoard = (totalKiB > 26000000ULL) ? Board::W32 : Board::W24;
            if (cfg.offload_slots > 0u) {
                slots = cfg.offload_slots;
                isOffload = (slots < 256u);
            } else if (hwBoard == Board::W24) {
                slots = 144u;
                isOffload = true;
            } else {
                slots = 256u;
                isOffload = false;
            }
            board = isOffload ? Board::W24 : Board::W32;

            std::string baseDir = cfg.base_dir;
            if (baseDir.empty()) {
                baseDir = FileExists(cfg.weight_dir + "/ar_embed_f16.bin") ? cfg.weight_dir : ParentDir(cfg.weight_dir);
            }
            resolvedBaseDir = baseDir;
            resolvedScratchDir = cfg.scratch_dir.empty() ? baseDir : cfg.scratch_dir;

            std::string omcDir = cfg.omc_dir;
            if (omcDir.empty()) {
                if (!cfg.prefill_omc.empty())
                    omcDir = ParentDir(cfg.prefill_omc);
                else if (!cfg.decode_omc.empty())
                    omcDir = ParentDir(cfg.decode_omc);
                else
                    omcDir = baseDir;
            }
            if (!FileExists(omcDir + "/pf70_hc_ap.omc") && FileExists(baseDir + "/omc/pf70_hc_ap.omc")) {
                omcDir = baseDir + "/omc";
            }
            std::string df2Dir = cfg.dflash2_weight_dir.empty() ? baseDir : cfg.dflash2_weight_dir;

            const std::string pDec = ResolveOmc(cfg.decode_omc, omcDir, "dec70_full41_s1_s8.omc");
            const std::string pDf2 = ResolveOmc(cfg.dflash2_omc, omcDir, "dec70_df2_5l.omc");
            const std::string pAr = ResolveOmc(cfg.ar_s1_omc, omcDir, "dec70_ar_s1.omc");
            const std::string pHc = ResolveOmc(cfg.pf70_hc_ap_omc, omcDir, "pf70_hc_ap.omc");
            const std::string pGdn = ResolveOmc(cfg.pf70_gdn_ao_omc, omcDir, "pf70_gdn_ao.omc");
            const std::string pQsa = ResolveOmc(cfg.pf70_qsa_ao_omc, omcDir, "pf70_qsa_ao.omc");
            const std::string pFfn = ResolveOmc(cfg.pf70_ffn_moe_omc, omcDir, "pf70_ffn_moe.omc");
            const std::string pCtx = ResolveOmc(cfg.pf70_df2_ctx_omc, omcDir, "pf70_df2_ctx.omc");
            const std::string pLm = ResolveOmc(cfg.pf70_outhc_lm_omc, omcDir, "pf70_outhc_lm.omc");

            // 1. Detect TOC version: v7 (AW4_B128 + W3_G128), v6 (SymW4 + W3_G128), or v4 (W8_G256)
            {
                FileReader tf(cfg.weight_dir + "/ar_toc.bin");
                tf.record(activeToc);
                if (dec70::validTocW3Any(activeToc, sizeof(activeToc), &useAw4Attn)) {
                    w3Trunk = true;
                    activeExpertBytes = dec70::expertBytesW3;
                } else if (pd70::validToc(activeToc, sizeof(activeToc))) {
                    w3Trunk = false;
                    useAw4Attn = false;
                    activeExpertBytes = pd70::expertBytes;
                } else {
                    CANN_LLM_LOGE("qwen4.v70: unsupported ar_toc.bin version=%u in %s", activeToc.header.version,
                                  cfg.weight_dir.c_str());
                    return Status::INVALID_ARGUMENT;
                }
                tocDigest = Sha256Buf(&activeToc, sizeof(activeToc));
            }
            if (isOffload) {
                require(w3Trunk, Error::Invalid);
                require(dec70::Offload11GBudget::admitBytes(slots, true, dec70::kOffload11GBudgetBytes, useAw4Attn) <=
                            dec70::kOffload11GBudgetBytes,
                        Error::NoMemory);
            }

            // Detect DFlash2 package (G2 W4G128 Package::T57 vs legacy Package::HybridV2)
            const std::string t57Bank = FirstExisting(
                {df2Dir + "/df2_g2_aw4g128_bank.bin", df2Dir + "/draft/df2_g2_aw4g128_bank.bin",
                 baseDir + "/draft/df2_g2_aw4g128_bank.bin", cfg.weight_dir + "/df2_g2_aw4g128_bank.bin",
                 v70paths::resolveDf2Bank(df2Dir, true), v70paths::resolveDf2Bank(baseDir, true)});
            const std::string t57Aux = FirstExisting(
                {df2Dir + "/df2_g2_fp32_aux.bin", df2Dir + "/draft/df2_g2_fp32_aux.bin",
                 baseDir + "/draft/df2_g2_fp32_aux.bin", cfg.weight_dir + "/df2_g2_fp32_aux.bin",
                 v70paths::resolveDf2Aux(df2Dir, true), v70paths::resolveDf2Aux(baseDir, true)});
            const std::string t57Sel = FirstExisting(
                {df2Dir + "/df2_g2_selector_q8.bin", df2Dir + "/draft/df2_g2_selector_q8.bin",
                 baseDir + "/draft/df2_g2_selector_q8.bin", cfg.weight_dir + "/df2_g2_selector_q8.bin",
                 v70paths::resolveDf2Selector(df2Dir, true), v70paths::resolveDf2Selector(baseDir, true)});
            std::string dfwPath, dfaPath, bookPath;
            if (!t57Bank.empty() && !t57Aux.empty() && !t57Sel.empty()) {
                draftPkg = Package::T57;
                dfwPath = t57Bank;
                dfaPath = t57Aux;
                bookPath = t57Sel;
            } else {
                draftPkg = Package::HybridV2;
                dfwPath = FirstExisting(
                    {df2Dir + "/df2_v64_bf16_hyb_bank.bin", baseDir + "/df2_v64_bf16_hyb_bank.bin"});
                dfaPath = FirstExisting({df2Dir + "/df2_bf16_fp32_aux.bin", baseDir + "/df2_bf16_fp32_aux.bin"});
                bookPath = FirstExisting(
                    {df2Dir + "/df2_selector_codebooks_q8.bin", baseDir + "/df2_selector_codebooks_q8.bin"});
            }
            require(!dfwPath.empty() && !dfaPath.empty() && !bookPath.empty(), Error::Invalid);

            // 2. Open HiAI NNRT core & all 9 v0.2.0 OMCs (3 Decode + 6 Prefill)
            api = std::make_unique<dec70::ohos::Core>();
            {
                FileReader f(pDec);
                targetImg.resize(size_t(f.size));
                f.read(targetImg.data(), f.size);
                try {
                    targetExec.open(*api, targetImg.data(), targetImg.size(), 47);
                    if (!isOffload) {
                        targetExec2.open(*api, targetImg.data(), targetImg.size(), 47, 4);
                        CANN_LLM_LOGI("qwen4.v70: 47-in Mega-OMC dual-executor ping-pong armed (0B extra ION)");
                    }
                } catch (Error) {
                    targetExec.open(*api, targetImg.data(), targetImg.size(), 44);
                }
            }
            {
                FileReader f(pDf2);
                draftImg.resize(size_t(f.size));
                f.read(draftImg.data(), f.size);
                draftExec.open(*api, draftImg.data(), draftImg.size(), 6);
            }
            if (!pAr.empty() && FileExists(pAr)) {
                FileReader f(pAr);
                arImg.resize(size_t(f.size));
                f.read(arImg.data(), f.size);
                arExec.open(*api, arImg.data(), arImg.size(), 44);
                if (!isOffload) {
                    arExec2.open(*api, arImg.data(), arImg.size(), 44, 4);
                }
                CANN_LLM_LOGI("qwen4.v70: standalone dec70_ar_s1.omc (arity 44) armed");
            }
            hcOmc.open(*api, pHc, 5, sizeof(pf70::hc::Result));
            gdnOmc.open(*api, pGdn, 4, sizeof(pf70::QsaResult));
            qsaOmc.open(*api, pQsa, 4, sizeof(pf70::QsaResult));
            ffnOmc.open(*api, pFfn, 3, sizeof(pf70::M6Result));
            df2CtxOmc.open(*api, pCtx, 5, sizeof(pf70::M6Result));
            outHcLmOmc.open(*api, pLm, 4, sizeof(pf70::M6Result));

            // 3. Open embeddings, PLE shards, selector codebooks, and sparse indexer sidecar
            {
                dec70::PleMeta meta{};
                FileReader(baseDir + "/ar_ple_meta.bin").record(meta);
                FileReader idxFile(baseDir + "/ar_ple_fp8_index_device.json");
                std::string json(size_t(idxFile.size), '\0');
                idxFile.read(json.data(), idxFile.size);
                dec70::PleShard shards[128]{};
                std::map<std::string, std::pair<int, u64>> opened;
                size_t pos = json.find("\"shards\"");
                require(pos != std::string::npos);
                for (u32 i = 0; i < 128; ++i) {
                    size_t fk = json.find("\"file\"", pos);
                    require(fk != std::string::npos);
                    size_t q1 = json.find('"', json.find(':', fk) + 1);
                    size_t q2 = json.find('"', q1 + 1);
                    std::string fname = json.substr(q1 + 1, q2 - q1 - 1);
                    size_t sl = fname.rfind('/');
                    if (sl != std::string::npos)
                        fname = fname.substr(sl + 1);
                    size_t ok = json.find("\"byte_offset\"", q2);
                    unsigned long long boff = 0;
                    require(std::sscanf(json.c_str() + json.find(':', ok) + 1, "%llu", &boff) == 1);
                    pos = ok + 12;
                    auto it = opened.find(fname);
                    if (it == opened.end()) {
                        std::string fp = baseDir + "/" + fname;
                        int fd = ::open(fp.c_str(), O_RDONLY | O_CLOEXEC);
                        if (fd < 0) {
                            fp = baseDir + "/ple_fp8/" + fname;
                            fd = ::open(fp.c_str(), O_RDONLY | O_CLOEXEC);
                        }
                        struct stat st {};
                        require(fd >= 0 && !fstat(fd, &st) && st.st_size > 0);
                        (void)posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
                        pleFds.push_back(fd);
                        it = opened.emplace(fname, std::make_pair(fd, u64(st.st_size))).first;
                    }
                    shards[i] = {it->second.first, u64(boff), it->second.second};
                }

                embFd = ::open((baseDir + "/ar_embed_f16.bin").c_str(), O_RDONLY | O_CLOEXEC);
                struct stat est {};
                require(embFd >= 0 && !fstat(embFd, &est) && u64(est.st_size) == u64(vocab) * 4096ULL);
                embLen = size_t(est.st_size);
                void* em = mmap(nullptr, embLen, PROT_READ, MAP_PRIVATE, embFd, 0);
                require(em != MAP_FAILED);
                embMap = static_cast<const uint16_t*>(em);

                bookFd = ::open(bookPath.c_str(), O_RDONLY | O_CLOEXEC);
                struct stat bst {};
                require(bookFd >= 0 && !fstat(bookFd, &bst) && bst.st_size == 129126464);
                bookLen = size_t(bst.st_size);
                bookMap = static_cast<uint8_t*>(mmap(nullptr, bookLen, PROT_READ, MAP_PRIVATE, bookFd, 0));
                require(bookMap != MAP_FAILED);
                if (hwBoard == Board::W32)
                    (void)madvise(bookMap, bookLen, MADV_WILLNEED);

                decodeInputs = std::make_unique<dec70::DecodeInputs>(meta, shards, embFd, u64(vocab) * 4096ULL, bookMap,
                                                                     bookLen);
                mappedPle.open(baseDir);

                std::string qPath = FirstExisting({cfg.sparse_indexer_path, cfg.weight_dir + "/ar_sparse_indexer.bin",
                                                   baseDir + "/ar_sparse_indexer.bin"});
                require(!qPath.empty(), Error::Invalid);
                FileReader qf(qPath);
                require(qf.size == pd70::pdMap[21].size.n);
                qidxBytes.resize(size_t(qf.size));
                qf.read(qidxBytes.data(), qf.size);
                qidxDigest = Sha256Buf(qidxBytes.data(), qidxBytes.size());
            }

            // 4. Open O_DIRECT DirectSlab when offloading on HAD-W24 (C=144)
            if (isOffload) {
                slabFile = std::make_unique<dec70::DirectSlab>(cfg.weight_dir, nullptr, 0, dec70::expertBytesW3,
                                                               useAw4Attn);
            }

            // 5. Allocate & load 41 weight banks + state + DFlash2 + workArena(s)
            for (u32 l = 0; l <= 40; ++l) {
                const u64 n = bankSizeFor(l);
                banks[l].allocate(*api, targetExec, l, n, 16 * MiB, OH_NN_UINT8, true);
                char fname[64];
                std::snprintf(fname, sizeof(fname), "/ar_bank_%02u.bin", l);
                FileReader bf(cfg.weight_dir + fname);
                if (!isOffload) {
                    bf.load(banks[l], l == 40 ? activeToc.outHc[3] : activeToc.layer[l].end);
                } else if (l < 40u) {
                    const u64 expRegion = u64(slots) * activeExpertBytes;
                    const u64 trunkLen = activeToc.layer[l].end - dec70::slabW3;
                    require(bf.size == activeToc.layer[l].end && expRegion + trunkLen <= banks[l].length());
                    bf.read(banks[l].data(), expRegion, 0ULL);
                    bf.read(banks[l].data() + expRegion, trunkLen, dec70::slabW3);
                    if (expRegion + trunkLen < banks[l].length()) {
                        std::memset(banks[l].data() + expRegion + trunkLen, 0,
                                    banks[l].length() - (expRegion + trunkLen));
                    }
                    for (u32 s = 0u; s < slots; ++s) {
                        slabFile->recordVerified(l, s, banks[l].data() + u64(s) * activeExpertBytes);
                    }
                    banks[l].publish();
                } else {
                    const u64 lmBytes = activeToc.outHc[0];
                    const u64 outHcBytes = activeToc.outHc[3] - activeToc.outHc[0];
                    constexpr u64 kW24LmOff = 16777216ULL;
                    require(bf.size == activeToc.outHc[3] && outHcBytes <= kW24LmOff &&
                            kW24LmOff + lmBytes <= banks[40].length());
                    std::memset(banks[40].data(), 0, banks[40].length());
                    bf.read(banks[40].data(), outHcBytes, lmBytes);
                    bf.read(banks[40].data() + kW24LmOff, lmBytes, 0ULL);
                    banks[40].publish();
                }
                bf.discard();
            }

            for (u32 l = 0u; l < 40u; ++l) {
                for (u32 s = 0u; s < 224u; ++s) {
                    liveSlots[l][s] = (isOffload && s < slots) ? int32_t(s) : -1;
                }
            }
            if (isOffload) {
                w24IoPool = std::make_unique<W24AsyncIoPool>(*slabFile, banks, liveSlots, slots, activeExpertBytes);
            }

            auto allocDec = [&](dec70::ohos::Tensor& t, const dec70::ohos::Executor& ex, size_t idx, size_t n,
                                size_t descN, OH_NN_DataType dt, bool sys) {
                t.allocate(*api, ex, idx, n, descN, dt, sys);
                std::memset(t.data(), 0, n);
                t.publish();
            };
            allocDec(state, targetExec, 41, pdBytes.n, 96 * MiB, OH_NN_FLOAT32, true);
            allocDec(command, targetExec, 42, sizeof(dec70::TargetCommand), sizeof(dec70::TargetCommand), OH_NN_INT32,
                     false);
            allocDec(x, targetExec, 43, pd70::bytes(dec70::x_in).n, pd70::bytes(dec70::x_in).n, OH_NN_FLOAT32, false);
            allocDec(y, targetExec, targetExec.inputCount(), pd70::bytes(dec70::y_out).n, pd70::bytes(dec70::y_out).n,
                     OH_NN_FLOAT32, false);

            constexpr u64 df2WeightCap = 1100ULL * 163840ULL;
            allocDec(weights, draftExec, 0, df2WeightCap, df2WeightCap, OH_NN_UINT8, true);
            allocDec(aux, draftExec, 1, auxCapacity, auxCapacity, OH_NN_FLOAT32, false);
            allocDec(kv, draftExec, 2, draftStateBytes.n, draftStateBytes.n, OH_NN_FLOAT32, true);
            allocDec(dc, draftExec, 3, 1024, 1024, OH_NN_INT32, false);
            allocDec(dx, draftExec, 4, pd70::bytes(dec70::df2::x).n, pd70::bytes(dec70::df2::x).n, OH_NN_FLOAT32,
                     false);
            allocDec(dy, draftExec, 6, pd70::bytes(dec70::df2::y).n, pd70::bytes(dec70::df2::y).n, OH_NN_FLOAT32,
                     false);

            {
                FileReader dfw(dfwPath);
                dfw.load(weights, payload(draftPkg));
                dfw.discard();

                FileReader dfa(dfaPath);
                dfa.load(aux, auxBytes);
                dfa.discard();
            }

            {
                NN_TensorDesc* desc = OH_NNExecutor_CreateInputTensorDesc(hcOmc.exec, 4);
                require(desc != nullptr);
                pfWorkT = OH_NNTensor_CreateWithSize(api->device, desc, pf70::pf70_work_gm.n);
                if (!isOffload && cfg.enable_layer_major2) {
                    pfWork2T = OH_NNTensor_CreateWithSize(api->device, desc, pf70::pf70_work_gm.n);
                }
                OH_NNTensorDesc_Destroy(&desc);
                size_t gotSz = 0, gotOff = 0;
                require(pfWorkT && !OH_NNTensor_GetSize(pfWorkT, &gotSz) && gotSz == pf70::pf70_work_gm.n &&
                            !OH_NNTensor_GetOffset(pfWorkT, &gotOff) && gotOff == 0 &&
                            !OH_NNTensor_GetFd(pfWorkT, &pfWorkFd) && pfWorkFd >= 0,
                        Error::NoMemory);
                api->manualCache(pfWorkT);
                pfWorkP = static_cast<uint8_t*>(OH_NNTensor_GetDataBuffer(pfWorkT));
                require(pfWorkP && !(uintptr_t(pfWorkP) % 4096));
                std::memset(pfWorkP, 0, pf70::pf70_work_gm.n);
                SyncAligned(pfWorkP, 0, pf70::pf70_work_gm.n);
                if (pfWork2T) {
                    size_t gotSz2 = 0, gotOff2 = 0;
                    require(!OH_NNTensor_GetSize(pfWork2T, &gotSz2) && gotSz2 == pf70::pf70_work_gm.n &&
                                !OH_NNTensor_GetOffset(pfWork2T, &gotOff2) && gotOff2 == 0 &&
                                !OH_NNTensor_GetFd(pfWork2T, &pfWork2Fd) && pfWork2Fd >= 0,
                            Error::NoMemory);
                    api->manualCache(pfWork2T);
                    pfWork2P = static_cast<uint8_t*>(OH_NNTensor_GetDataBuffer(pfWork2T));
                    require(pfWork2P && !(uintptr_t(pfWork2P) % 4096));
                    std::memset(pfWork2P, 0, pf70::pf70_work_gm.n);
                    SyncAligned(pfWork2P, 0, pf70::pf70_work_gm.n);
                }
            }

            pfStateAlias.bind(*api, hcOmc.exec, 3, state);
            pfDf2BankAlias.bind(*api, df2CtxOmc.exec, 1, weights);
            pfDf2AuxAlias.bind(*api, df2CtxOmc.exec, 2, aux);
            pfDf2StateAlias.bind(*api, df2CtxOmc.exec, 3, kv);

            dec70::DecodeInputs::installTables(state.data<u32>(), qidxBytes.data(), qidxBytes.size(), qidxDigest,
                                               qidxDigest);
            state.publish();

            if (cl.init()) {
                workImport = std::make_unique<pf70::maleoon::Import>(cl.api, cl.context, cl.extensions.c_str(),
                                                                     pfWorkFd, pf70::pf70_work_gm.n);
            }

            hTag = Sha256Buf("CANN_LM_V70_V020", 16);
            polId = isOffload ? Sha256Buf("W24_KIDLV_R8_V70", 16) : Sha256Buf("W32_GREEDY_V70", 14);
            ready = true;
            CANN_LLM_LOGI(
                "qwen4.v70: v0.2.0 ready board=%s C=%u fmt=%s aw4=%d df2=%s ar_s1=%d kv4_256k=%d workSlots=%d",
                isOffload ? "W24-offload" : "W32-resident", slots, w3Trunk ? "W3_G128" : "W8_G256", int(useAw4Attn),
                draftPkg == Package::T57 ? "G2_T57" : "HybridV2", int(arExec.inputCount() == 44),
                int(cfg.enable_kv4_256k), pfWork2P ? 2 : 1);
#if defined(__OHOS__)
            (void)OH_LOG_Print(
                LOG_APP, LOG_INFO, 0x0010, "QWEN4_V70_INIT",
                "hwBoard=%{public}s board=%{public}s C=%{public}u cfgSlots=%{public}u totalKiB=%{public}llu "
                "fmt=%{public}s aw4=%{public}d df2=%{public}s kv4_256k=%{public}d workSlots=%{public}d",
                hwBoard == Board::W24 ? "W24" : "W32", isOffload ? "W24-offload" : "W32-resident", slots,
                cfg.offload_slots, static_cast<unsigned long long>(totalKiB), w3Trunk ? "W3_G128" : "W8_G256",
                int(useAw4Attn), draftPkg == Package::T57 ? "G2_T57" : "HybridV2", int(cfg.enable_kv4_256k),
                pfWork2P ? 2 : 1);
#endif
            return Status::SUCCESS;
        } catch (Error e) {
            CANN_LLM_LOGE("qwen4.v70: init failed pd70::Error=%u", static_cast<unsigned>(e));
            return Status::FAILURE;
        } catch (const std::exception& e) {
            CANN_LLM_LOGE("qwen4.v70: init failed: %s", e.what());
            return Status::FAILURE;
        } catch (...) {
            CANN_LLM_LOGE("qwen4.v70: init failed (unknown exception)");
            return Status::FAILURE;
        }
    }

    // Standalone pure non-speculative AR S=1 loop using dec70_ar_s1.omc (arity 44)
    void runStandaloneArLoop(const Bindings& owner, const PdPersistentStateDescriptor& desc,
                             const W24PlannerSnapshot* planPtr, u32 prefixOlder, u32 budget,
                             const std::function<bool(TokenId)>& on_token, const std::atomic<bool>* canceled,
                             std::vector<TokenId>* out_tokens, u32& emitted, u32& steps, u32& decCommitted,
                             bool& stopped)
    {
        dec70::ohos::Executor& execA = arExec;
        dec70::ohos::Executor* execB = (!isOffload && arExec2.inputCount() == 44) ? &arExec2 : nullptr;

        dec70::ohos::Resident res{
            owner,     execA, draftExec, {}, state,         command,        x,           y,  weights, aux,
            kv,        dc,    dx,        dy, *decodeInputs, slabFile.get(), prefixOlder, {}, w3Trunk, execB,
            useAw4Attn};
        for (u32 l = 0u; l <= 40u; ++l)
            res.banks[l] = &banks[l];

        std::vector<u32> tokSink(budget + 16u, 0u);
        dec70::ohos::Tokens outTok{tokSink.data(), static_cast<u32>(tokSink.size())};
        dec70::ohos::DecodeRuntime rt(res, outTok, false);
        if (isOffload && planPtr)
            rt.bindPlanner(*planPtr);

        std::unique_ptr<dec70::KidlvResponder<dec70::ohos::DecodeRuntime, dec70::DirectSlab>> responder;
        if (isOffload && planPtr) {
            responder = std::make_unique<dec70::KidlvResponder<dec70::ohos::DecodeRuntime, dec70::DirectSlab>>(
                rt, *slabFile, slots, *planPtr, w3Trunk, useAw4Attn);
        }

        dec70::Buffers b = rt.buffers();
        auto& c = *b.targetCmd;
        c = w3Trunk ? dec70::initialCommandW3For(board, slots, desc.pos, desc.sparse != 0u, useAw4Attn) :
                      dec70::initialCommand(board, slots, desc.pos, desc.sparse != 0u);

        const bool fastArPipe = !isOffload;
        NN_Tensor* in44[44]{};
        if (fastArPipe) {
            for (u32 i = 0u; i <= 40u; ++i)
                in44[i] = banks[i].get();
            in44[41] = state.get();
            in44[42] = command.get();
            in44[43] = x.get();
        }

        u32 pos = desc.pos;
        u32 anchor = desc.anchorTok;
        u32 last = desc.lastId;
        u32 older = desc.olderId;
        const u32 eos = desc.eosId;
        bool cmdInstalled = false;
        u32 stepSlot = 0u;
        u32 ticketSeq = 0u;
        u32 pleSeq = 0u;
        int estUs = 24000;

        while (!stopped && emitted < budget && pos <= maxCtx - 8u) {
            if (canceled && canceled->load(std::memory_order_acquire)) {
                stopped = true;
                break;
            }
            const u32 id = anchor;
            const u32 effOlder = (last == eos) ? eos : older;
            auto* h = c.header;
            h[1] = static_cast<int32_t>(pos);
            h[18] = 0;
            for (u32 hi = 23u; hi <= 31u; ++hi)
                h[hi] = 0;

            if (fastArPipe) {
                require(rt.embedOnlyBatch(1u, &id, b.x, true), Error::Visibility);
                std::memcpy(b.x + 8192u, b.state + pd70::ropeCos.n + pos * 32u, 128u);
                std::memcpy(b.x + 8224u, b.state + pd70::ropeSin.n + pos * 32u, 128u);
                require(rt.release(b.x, 8256u * 4u), Error::Visibility);

                pleSeq = (pleSeq + 1u) & 0x00ffffffu;
                if (!pleSeq)
                    pleSeq = 1u;
                const u32 pleTick = 0x5b000000u | pleSeq;
                u32* pleBell = b.state + dec70::SCR_B_MB_RX.n + 16u;
                std::memset(pleBell, 0, 64);
                require(rt.release(pleBell, 64), Error::Visibility);
                float* pleDst = reinterpret_cast<float*>(b.state + dec70::single[dec70::PLE_E].start.n / 4u);
                rt.startAsyncPle(1u, &id, &last, &effOlder, pleDst, pleTick, pleBell);
                h[30] = static_cast<int32_t>(pleTick);

                ticketSeq = (ticketSeq + 1u) & 0x00ffffffu;
                if (!ticketSeq)
                    ticketSeq = 1u;
                const u32 bellTick = 0x5a000000u | ticketSeq;
                h[29] = static_cast<int32_t>(bellTick);

                std::memset(b.y + 10304, 0, 64);
                std::memset(b.y + 10496, 0, 64);
                require(rt.release(b.y + 10304, 64) && rt.release(b.y + 10496, 64), Error::Visibility);
                if (!cmdInstalled) {
                    require(rt.release(&c, sizeof(c)), Error::Visibility);
                    cmdInstalled = true;
                } else {
                    require(rt.release(c.header, 128), Error::Visibility);
                }

                const u32 s = stepSlot++ & 1u;
                dec70::ohos::Executor& curEx = (s && execB) ? *execB : execA;
                dec70::ohos::Executor& prevEx = ((!s) && execB) ? *execB : execA;
                require(curEx.waitIdle(), Error::Visibility);
                auto joinPrev = [&prevEx, execB]() {
                    if (execB && prevEx.pending())
                        require(prevEx.waitIdle(), Error::Visibility);
                };
                require(curEx.startTagged(in44, y.get(), b.y + 10496, bellTick, estUs, 2200, joinPrev),
                        Error::Visibility);
                require(rt.waitAsyncPle(), Error::Visibility);
            } else {
                require(rt.embed(id, last, effOlder, b.x, b.x + 8256), Error::Visibility);
                for (u32 s = 1u; s < 4u; ++s)
                    std::memcpy(b.x + 2048u * s, b.x, 8192u);
                std::memcpy(b.x + 8192u, b.state + pd70::ropeCos.n + pos * 32u, 128u);
                std::memcpy(b.x + 8224u, b.state + pd70::ropeSin.n + pos * 32u, 128u);
                require(rt.release(b.x, 10304u * 4u), Error::Visibility);
                std::memset(b.y + 10304, 0, 64);
                require(rt.release(b.y + 10304, 64), Error::Visibility);
                if (!cmdInstalled) {
                    require(rt.release(&c, sizeof(c)), Error::Visibility);
                    cmdInstalled = true;
                } else {
                    require(rt.release(c.header, 128), Error::Visibility);
                }
                if (responder)
                    require(responder->target(b), Error::Visibility);
                else
                    require(rt.target(b), Error::Visibility);
            }

            require(rt.acquire(b.y + 10304, 832), Error::Visibility);
            int64_t pmuStep[8]{};
            std::memcpy(pmuStep, b.y + 10304, sizeof(pmuStep));
            require(pmuStep[0] > 0, Error::Visibility);
            const int stepUs = static_cast<int>((pmuStep[0] * 10LL) / 64LL);
            if (stepUs >= 8000 && stepUs <= 120000) {
                estUs = (stepUs < estUs) ? ((estUs + 3 * stepUs) / 4) : ((3 * estUs + stepUs) / 4);
            }
            u32 nextAnchor = 0u;
            std::memcpy(&nextAnchor, b.y + 10320, 4);
            require(nextAnchor < vocab && __builtin_isfinite(b.y[10321]), Error::Stale);

            ++steps;
            ++decCommitted;
            ++emitted;
            const TokenId tok = static_cast<TokenId>(nextAnchor);
            if (out_tokens)
                out_tokens->push_back(tok);
            if (on_token && on_token(tok)) {
                stopped = true;
                break;
            }
            older = last;
            last = id;
            anchor = nextAnchor;
            ++pos;
        }
        require(rt.quiesce(), Error::Visibility);
    }

    template <class Target>
    void driveDecodeRunner(dec70::DecodeRunner<dec70::ohos::DecodeRuntime, Target>& runner, bool isAr, u32 baseB,
                           bool tagged, u32 maxGenTokens, u32 budget, const std::function<bool(TokenId)>& on_token,
                           const std::atomic<bool>* canceled, std::vector<TokenId>* out_tokens, u32& emitted,
                           u32& steps, u32& decCommitted, bool& stopped)
    {
        dec70::GreedyPolicy greedy;
        while (!stopped && emitted < budget) {
            if (canceled && canceled->load(std::memory_order_acquire)) {
                stopped = true;
                break;
            }
            const auto& st = runner.state();
            if (st.pos > maxCtx - 8u || st.emitted >= maxGenTokens)
                break;

            if (isAr) {
                const u32 tok = runner.arStep();
                ++steps;
                ++decCommitted;
                ++emitted;
                if (out_tokens)
                    out_tokens->push_back(static_cast<TokenId>(tok));
                if (on_token && on_token(static_cast<TokenId>(tok))) {
                    stopped = true;
                    break;
                }
            } else {
                const auto stepRes = runner.verifyStep(baseB, greedy, /*fold=*/true, tagged);
                ++steps;
                decCommitted += stepRes.E;
                for (u32 i = 0; i < stepRes.E && emitted < budget; ++i) {
                    const TokenId tok = static_cast<TokenId>(stepRes.emitted[i]);
                    ++emitted;
                    if (out_tokens)
                        out_tokens->push_back(tok);
                    if (on_token && on_token(tok)) {
                        stopped = true;
                        break;
                    }
                }
            }
        }
        runner.drain();
    }

    Status Generate(const std::vector<TokenId>& prompt_tokens, int max_new_tokens,
                    const std::function<bool(TokenId)>& on_token, const std::atomic<bool>* canceled,
                    std::vector<TokenId>* out_tokens, Qwen4V68Stats* out_stats)
    {
        if (!ready)
            return Status::FAILURE;
        if (prompt_tokens.empty() || max_new_tokens <= 0)
            return Status::INVALID_ARGUMENT;
        const u32 L = static_cast<u32>(prompt_tokens.size());
        const u32 maxPrompt = cfg.enable_kv4_256k ? (v70kv4::kCtx256K - 8u) : (maxCtx - 8u);
        if (L > maxPrompt)
            return Status::INVALID_ARGUMENT;

        try {
            std::vector<u32> promptU32(L);
            for (u32 i = 0; i < L; ++i) {
                require(prompt_tokens[i] >= 0 && static_cast<u32>(prompt_tokens[i]) < vocab);
                promptU32[i] = static_cast<u32>(prompt_tokens[i]);
            }

            v70kv4::Kv4ContextStore256K* activeKv4 = ensureKv4Store(L);
            const bool wantSparse = (activeKv4 != nullptr) ||
                                    (cfg.sparse_qsa == "strict" || cfg.sparse_qsa == "relaxed" ||
                                     cfg.sparse_qsa == "union") ||
                                    (cfg.sparse_qsa == "auto" && L > 4096u);
            const u32 macroCap = (cfg.macro_cap == 128u || cfg.macro_cap == 256u || cfg.macro_cap == 512u ||
                                  cfg.macro_cap == 1024u || cfg.macro_cap == 2048u || cfg.macro_cap == 4096u) ?
                                     cfg.macro_cap :
                                     4096u;
            const bool isAr = (cfg.decode_mode == "ar");
            const bool wantFl = !isAr && cfg.enable_freelong && (draftPkg == Package::T57) && wantSparse &&
                                (L > 2032u) && (targetExec.inputCount() == 47);

            resetAllMutable();
            if (isOffload)
                syncSlotsToInitial();
            const std::string flLruPath = isOffload ? (resolvedScratchDir + "/v70_fl_lru.bin") : std::string{};
            flHandoff.resetForPrefill(L, wantFl, isOffload, flLruPath);

            Bindings owner{};
            owner.generation = ++genCounter;
            for (u32 l = 0; l <= 40; ++l)
                owner.banks[l] = l + 1;
            owner.state = 100;
            owner.draftState = 101;
            owner.draftBank = 102;
            owner.model = hTag;
            owner.toc = tocDigest;
            owner.sidecars = qidxDigest;
            owner.draft = hTag;
            owner.layout = hTag;
            owner.policy = polId;
            owner.board = board;
            owner.C = slots;

            auto cb = makeCallbacks();
            cb.kv4Store = activeKv4;
            auto prod = prefillProducer.execute(owner, promptU32.data(), L, pd70::PF_FULL_L, wantSparse, macroCap,
                                                2048u, 970u, state.data(), pfWorkP, cb);

            const u32 decPos = prod.descriptor.pos;
            if (wantFl) {
                buildFreeLongSnapshotAfterPrefill(promptU32, decPos, activeKv4);
            }
            const bool flLive = wantFl && flHandoff.ready;

            const u32 maxAllowed = (maxCtx - 8u) - decPos;
            const u32 budget = std::min<u32>(static_cast<u32>(max_new_tokens), maxAllowed);
            if (!budget) {
                flHandoff.releaseAll();
                mappedPle.evictPages();
                return Status::INVALID_ARGUMENT;
            }
            prod.descriptor.maxGenTokens = (budget > 1u) ? (budget - 1u) : 1u;

            if (out_stats) {
                out_stats->prefill_ms = prod.stats.totalMs;
                out_stats->prefill_tok_s = prod.stats.totalMs > 0.0 ? (double(L) * 1000.0 / prod.stats.totalMs) : 0.0;
                out_stats->active_mode = std::string(w3Trunk ? (useAw4Attn ? "v020_aw4_w3_" : "v020_w3_") :
                                                               "v020_w8_") +
                                         cfg.decode_mode + (activeKv4 ? "_kv4" : "") + (flLive ? "_fl" : "") +
                                         (isOffload ? "_w24" : "_w32");
            }

            // Emit prefill terminal anchor token first
            const TokenId firstTok = static_cast<TokenId>(prod.descriptor.anchorTok);
            if (out_tokens)
                out_tokens->push_back(firstTok);
            bool stopped = false;
            if (on_token && on_token(firstTok))
                stopped = true;
            if (canceled && canceled->load(std::memory_order_acquire))
                stopped = true;
            if (stopped || budget == 1u) {
                flHandoff.releaseAll();
                mappedPle.evictPages();
                return (canceled && canceled->load(std::memory_order_acquire)) ? Status::CANCELED : Status::SUCCESS;
            }

            // Prepare SealedPdState handoff & DecodeRuntime
            prefillProducer.pool().park();
            const u32 effCpuMoePct = dec70::ohos::KidlvCpuIsolation::effectiveCpuMoePct(isOffload, slots, w3Trunk,
                                                                                        cfg.cpu_moe_pct);
            dec70::ohos::DecodeRuntime::cpuMoePct.store(effCpuMoePct, std::memory_order_relaxed);
            dec70::ohos::DecodeRuntime::cpuMoeWorkers.store(cfg.cpu_moe_workers, std::memory_order_relaxed);
            dec70::ohos::DecodeRuntime::ngramEnabled.store(cfg.enable_ngram_prematch, std::memory_order_relaxed);
            decodeInputs->setUnaryOnly(cfg.decode_mode == "b8_unary");

            const u32 eos = static_cast<u32>(cfg.eos_token_id);
            const u32 prefixOlder = (L > 2u) ? promptU32[L - 3u] : eos;
            W24PlannerSnapshot handoffPlan{};
            const W24PlannerSnapshot* planPtr = nullptr;
            if (isOffload) {
                handoffPlan = prod.planner;
                planPtr = &handoffPlan;
            }

            u32 emitted = 1u;
            u32 steps = 0u;
            u32 decCommitted = 0u;

            struct ScopedSpin {
                int64_t prevMaxNs;
                explicit ScopedSpin(bool offload)
                    : prevMaxNs(dec70::ohos::Executor::maxNs.exchange(offload ? 950000000LL : 320000000LL,
                                                                      std::memory_order_relaxed))
                {
                    dec70::ohos::Executor::turboEnabled.store(true, std::memory_order_relaxed);
                    dec70::ohos::Executor::verbose.store(false, std::memory_order_release);
                }
                ~ScopedSpin()
                {
                    dec70::ohos::Executor::maxNs.store(prevMaxNs, std::memory_order_relaxed);
                    dec70::ohos::Executor::verbose.store(true, std::memory_order_release);
                }
            } spinGuard(isOffload);

            const auto tDec0 = Clock::now();
            if (isAr && arExec.inputCount() == 44) {
                runStandaloneArLoop(owner, prod.descriptor, planPtr, prefixOlder, budget, on_token, canceled,
                                    out_tokens, emitted, steps, decCommitted, stopped);
            } else {
                dec70::ohos::Resident res{owner,
                                          targetExec,
                                          draftExec,
                                          {},
                                          state,
                                          command,
                                          x,
                                          y,
                                          weights,
                                          aux,
                                          kv,
                                          dc,
                                          dx,
                                          dy,
                                          *decodeInputs,
                                          slabFile.get(),
                                          prefixOlder,
                                          {},
                                          w3Trunk,
                                          (!isOffload && targetExec2.inputCount() == 47u) ? &targetExec2 : nullptr,
                                          useAw4Attn};
                for (u32 l = 0; l <= 40; ++l)
                    res.banks[l] = &banks[l];

                std::vector<u32> tokSink(budget + 16u, 0u);
                dec70::ohos::Tokens outTok{tokSink.data(), static_cast<u32>(tokSink.size())};
                dec70::ohos::DecodeRuntime runtime(res, outTok, false);
                if (planPtr)
                    runtime.bindPlanner(*planPtr);
                if (flLive)
                    attachFreeLongToRuntime(runtime, decPos, budget + 32u);
                if (cfg.enable_ngram_prematch)
                    runtime.enableNgramPreMatch(promptU32.data(), L);

                SealedPdState seal(owner.generation);
                const Digest recHash = dec70::ohos::DecodeRuntime::recordDigest(prod.descriptor, planPtr);
                seal.publish(prod.descriptor, owner, planPtr, prod.descriptor.recordBytes, recHash, w3Trunk);

                const u32 baseB = (cfg.decode_mode == "b6_selector") ? 6u : 8u;
                if (isOffload && planPtr) {
                    dec70::KidlvResponder<dec70::ohos::DecodeRuntime, dec70::DirectSlab> responder(
                        runtime, *slabFile, slots, *planPtr, w3Trunk, useAw4Attn);
                    dec70::DecodeRunner<dec70::ohos::DecodeRuntime, decltype(responder)> runner(
                        runtime, responder, runtime.buffers(), seal, prod.descriptor, owner, planPtr, recHash,
                        draftPkg);
                    driveDecodeRunner(runner, isAr, baseB, /*tagged=*/false, prod.descriptor.maxGenTokens, budget,
                                      on_token, canceled, out_tokens, emitted, steps, decCommitted, stopped);
                } else {
                    dec70::DecodeRunner<dec70::ohos::DecodeRuntime> runner(
                        runtime, runtime, runtime.buffers(), seal, prod.descriptor, owner, nullptr, recHash, draftPkg);
                    driveDecodeRunner(runner, isAr, baseB, /*tagged=*/true, prod.descriptor.maxGenTokens, budget,
                                      on_token, canceled, out_tokens, emitted, steps, decCommitted, stopped);
                }
            }
            const double decMs = std::chrono::duration<double, std::milli>(Clock::now() - tDec0).count();
            flHandoff.releaseAll();
            mappedPle.evictPages();

            if (out_stats) {
                out_stats->decode_ms = decMs;
                out_stats->decode_steps = static_cast<int32_t>(steps);
                out_stats->decode_tok_s = (decMs > 0.0 && decCommitted > 0u) ? (double(decCommitted) * 1000.0 / decMs) :
                                                                               0.0;
                out_stats->decode_ms_tok = (decCommitted > 0u) ? (decMs / double(decCommitted)) : 0.0;
                out_stats->mean_accept_len = (steps > 0u) ? (double(decCommitted) / double(steps)) : 1.0;
            }
            return (canceled && canceled->load(std::memory_order_acquire)) ? Status::CANCELED : Status::SUCCESS;
        } catch (Error e) {
            (void)OH_LOG_Print(LOG_APP, LOG_ERROR, 0x0010, "QWEN4_V70_ERR",
                               "generate failed pd70::Error=%{public}u L=%{public}u", static_cast<unsigned>(e), L);
            CANN_LLM_LOGE("qwen4.v70: generate failed pd70::Error=%u", static_cast<unsigned>(e));
            flHandoff.releaseAll();
            mappedPle.evictPages();
            return Status::FAILURE;
        } catch (const std::exception& e) {
            (void)OH_LOG_Print(LOG_APP, LOG_ERROR, 0x0010, "QWEN4_V70_ERR",
                               "generate failed std::exception=%{public}s L=%{public}u", e.what(), L);
            CANN_LLM_LOGE("qwen4.v70: generate failed: %s", e.what());
            flHandoff.releaseAll();
            mappedPle.evictPages();
            return Status::FAILURE;
        } catch (...) {
            CANN_LLM_LOGE("qwen4.v70: generate failed (unknown exception)");
            flHandoff.releaseAll();
            mappedPle.evictPages();
            return Status::FAILURE;
        }
    }
};

#else

struct Qwen4V68Runner::Impl {
    Qwen4V68Config cfg;
    Status Init(const Qwen4V68Config& inCfg)
    {
        cfg = inCfg;
        CANN_LLM_LOGW("qwen4.v70: KirinX90 OHOS NDK runtime required for real-silicon execution");
        return Status::FAILURE;
    }
    Status Generate(const std::vector<TokenId>&, int, const std::function<bool(TokenId)>&, const std::atomic<bool>*,
                    std::vector<TokenId>*, Qwen4V68Stats*)
    {
        return Status::FAILURE;
    }
};

#endif

Qwen4V68Runner::Qwen4V68Runner() : impl_(std::make_unique<Impl>()) {}
Qwen4V68Runner::~Qwen4V68Runner() = default;

Status Qwen4V68Runner::Init(const Qwen4V68Config& cfg) { return impl_->Init(cfg); }

uint32_t Qwen4V68Runner::MaxContext() const noexcept
{
    return (impl_ && !impl_->cfg.enable_kv4_256k) ? pd70::maxCtx : v70kv4::kCtx256K;
}

Status Qwen4V68Runner::Generate(const std::vector<TokenId>& prompt_tokens, int max_new_tokens,
                                const std::function<bool(TokenId)>& on_token, const std::atomic<bool>* canceled,
                                std::vector<TokenId>* out_tokens, Qwen4V68Stats* out_stats)
{
    return impl_->Generate(prompt_tokens, max_new_tokens, on_token, canceled, out_tokens, out_stats);
}

} // namespace cann_local_lm::engine
