/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
/*
 * infiniLLM推理器 - cann-local-lm engine NAPI bridge (native side).
 *
 * 设计约束：
 *   1. 推理走稳定 C ABI，计数通过可选内部 C++ 观察器获取；
 *   2. ArkTS 侧只看到 JSON 字符串 + token 事件回调，避免 NAPI 结构体耦合；
 *   3. 引擎回调线程不得阻塞，token 经 napi_threadsafe_function 送回 JS 线程；
 *   4. 多模型：每个模型由唯一 modelId 标识，各自持有 Executor/Context/OMC buffer/
 *      tokenizerType/activeRequests；不同模型可并发推理；
 *   5. 单次 load/unload 仍由引擎工作线程串行执行（gOpBusy），长耗时操作不持 gMutex。
 */

#include "engine_bridge.h"

#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

#include "api/c/c_api.h"
#include "pipeline/prompt_usage.h"
#include "omc_scan.h"

#include "vision_input.h"

#if __has_include(<multimedia/image_framework/image/image_source_native.h>) && \
    __has_include(<multimedia/image_framework/image/pixelmap_native.h>)
#define MODELDOCK_HAS_IMAGE_NDK 1
#include <multimedia/image_framework/image/image_source_native.h>
#include <multimedia/image_framework/image/pixelmap_native.h>
#else
#define MODELDOCK_HAS_IMAGE_NDK 0
#endif

namespace modeldock {
// 诊断探针（nn_probe.cpp）：把 NPU 设备枚举与 NN 编译各步返回码暴露给 ArkTS 日志
napi_value InitNnProbe(napi_env env, napi_value exports);
} // namespace modeldock

namespace modeldock {
namespace {
using json = nlohmann::json;

// ── JSON 序列化统一入口 ──────────────────────────────────────────
// 模型输出可能恰好截断在多字节 UTF-8 中间（例如用户点「停止」、请求被取消），
// nlohmann 默认 dump 会抛 type_error.316（invalid UTF-8）并在看护线程里 abort 进程。
// 这里统一用 replace 策略：非法字节替换为 U+FFFD，保证上层总能拿到合法 JSON。
static std::string DumpJson(const json& value) { return value.dump(-1, ' ', false, json::error_handler_t::replace); }

// 锁定 v7 (1c101d8) 公开 C ABI，避免与公共分支新增结构体混用。
static_assert(sizeof(CANN_LMEngine_ModelArtifact) == 96, "v7 ModelArtifact ABI");
static_assert(offsetof(CANN_LMEngine_ModelArtifact, isEnableSharedWeight) == 88, "v7 ModelArtifact ABI");
static_assert(sizeof(CANN_LMEngine_EngineOptions) == 32, "v7 EngineOptions ABI");
static_assert(sizeof(CANN_LMEngine_RequestOptions) == 40, "v7 RequestOptions ABI");
static_assert(sizeof(CANN_LMEngine_Prompt) == 72, "v7 Prompt ABI");
static_assert(offsetof(CANN_LMEngine_Prompt, image_keys) == 56, "v7 Prompt ABI");
static_assert(offsetof(CANN_LMEngine_Prompt, image_keys_count) == 64, "v7 Prompt ABI");
static_assert(sizeof(CANN_LMEngine_VisionCrop) == 24, "v7 VisionCrop ABI");
static_assert(sizeof(CANN_LMEngine_ModalityEmbedding) == 24, "v7 ModalityEmbedding ABI");

std::string DirNameOf(const std::string& path)
{
    const std::size_t pos = path.find_last_of('/');
    return pos == std::string::npos ? std::string() : path.substr(0, pos);
}

bool IsReadableFile(const std::string& path) { return !path.empty() && ::access(path.c_str(), R_OK) == 0; }

bool IsVerifyOmcPath(const std::string& path)
{
    static constexpr const char VERIFY_OMC[] = "/verify_s4.omc";
    static constexpr std::size_t VERIFY_LEN = sizeof(VERIFY_OMC) - 1;
    return path == "verify_s4.omc" ||
           (path.size() >= VERIFY_LEN && path.compare(path.size() - VERIFY_LEN, VERIFY_LEN, VERIFY_OMC) == 0);
}

std::mutex g_envMutex;

class ScopedEnvVar {
public:
    explicit ScopedEnvVar(const char* name) : name_(name)
    {
        const char* cur = std::getenv(name_);
        if (cur != nullptr) {
            hadPrev_ = true;
            prev_ = cur;
        }
    }

    ~ScopedEnvVar()
    {
        if (!mutated_) {
            return;
        }
        if (hadPrev_) {
            ::setenv(name_, prev_.c_str(), 1);
        } else {
            ::unsetenv(name_);
        }
    }

    ScopedEnvVar(const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

    bool HadPrev() const { return hadPrev_; }

    void SetIfDifferent(const std::string& val)
    {
        if (hadPrev_ && prev_ == val) {
            return;
        }
        ::setenv(name_, val.c_str(), 1);
        mutated_ = true;
    }

private:
    const char* name_;
    bool hadPrev_ = false;
    bool mutated_ = false;
    std::string prev_;
};

// 线程安全且作用域受限的 Qwen4 运行时环境变量守卫：
// 仅在 ExecutorCreate 期间持 g_envMutex 临时设置 PLE/MTP3 环境变量，返回后立即恢复原值，
// 避免并发 load 竞态修改全局 environ，也避免多模型之间互相覆盖进程级配置。
class ScopedQwen4RuntimeEnv {
public:
    explicit ScopedQwen4RuntimeEnv(const std::string& prefillOmc, int offloadSlots = 0)
        : lock_(g_envMutex),
          llmPle_("CANN_LLM_PLE_DIR"),
          lmPle_("CANN_LM_PLE_DIR"),
          lmMtp3_("CANN_LM_MTP3"),
          llmMtp3_("CANN_LLM_MTP3"),
          verifyBackend_("CANN_LM_VERIFY_BACKEND"),
          qwen4Offload_("CANN_LM_QWEN4_OFFLOAD_SLOTS")
    {
        if (offloadSlots > 0) {
            qwen4Offload_.SetIfDifferent(std::to_string(offloadSlots));
        }
        const std::string modelDir = DirNameOf(prefillOmc);
        if (!modelDir.empty() && IsReadableFile(modelDir + "/verify_s4.omc") &&
            IsReadableFile(modelDir + "/mega_verify_s4.omc") && !verifyBackend_.HadPrev()) {
            verifyBackend_.SetIfDifferent("graph");
        }
        std::string pleDir;
        if (!modelDir.empty()) {
            if (IsReadableFile(modelDir + "/ple_meta.json")) {
                pleDir = modelDir;
            } else if (IsReadableFile(modelDir + "/ple/ple_meta.json")) {
                pleDir = modelDir + "/ple";
            }
        }
        if (!pleDir.empty()) {
            llmPle_.SetIfDifferent(pleDir);
            lmPle_.SetIfDifferent(pleDir);
        }

        const bool hasMtp3Quartet = !modelDir.empty() && IsReadableFile(modelDir + "/verify_s4.omc") &&
                                    IsReadableFile(modelDir + "/mtp_draft.omc") &&
                                    IsReadableFile(modelDir + "/draft_prefill.omc") &&
                                    IsReadableFile(modelDir + "/rotary.bin");
        if (hasMtp3Quartet && !lmMtp3_.HadPrev() && !llmMtp3_.HadPrev()) {
            lmMtp3_.SetIfDifferent("1");
            llmMtp3_.SetIfDifferent("1");
        }
    }

    ScopedQwen4RuntimeEnv(const ScopedQwen4RuntimeEnv&) = delete;
    ScopedQwen4RuntimeEnv& operator=(const ScopedQwen4RuntimeEnv&) = delete;

private:
    std::lock_guard<std::mutex> lock_;
    ScopedEnvVar llmPle_;
    ScopedEnvVar lmPle_;
    ScopedEnvVar lmMtp3_;
    ScopedEnvVar llmMtp3_;
    ScopedEnvVar verifyBackend_;
    ScopedEnvVar qwen4Offload_;
};

// ── 类型安全的 JSON 字段提取（缺省或 null 回落默认值，类型不匹配返回明确错误）──

bool GetJsonString(const json& obj, const char* key, const std::string& defaultVal, std::string* out, std::string* err)
{
    if (!obj.contains(key) || obj[key].is_null()) {
        *out = defaultVal;
        return true;
    }
    if (obj[key].is_string()) {
        *out = obj[key].get<std::string>();
        return true;
    }
    if (err != nullptr) {
        *err = std::string("field '") + key + "' must be a string";
    }
    return false;
}

bool GetJsonBool(const json& obj, const char* key, bool defaultVal, bool* out, std::string* err)
{
    if (!obj.contains(key) || obj[key].is_null()) {
        *out = defaultVal;
        return true;
    }
    if (obj[key].is_boolean()) {
        *out = obj[key].get<bool>();
        return true;
    }
    if (err != nullptr) {
        *err = std::string("field '") + key + "' must be a boolean";
    }
    return false;
}

bool GetJsonDouble(const json& obj, const char* key, double defaultVal, double* out, std::string* err)
{
    if (!obj.contains(key) || obj[key].is_null()) {
        *out = defaultVal;
        return true;
    }
    if (obj[key].is_number()) {
        const double v = obj[key].get<double>();
        if (std::isfinite(v)) {
            *out = v;
            return true;
        }
    }
    if (err != nullptr) {
        *err = std::string("field '") + key + "' must be a finite number";
    }
    return false;
}

bool GetJsonInt64(const json& obj, const char* key, int64_t defaultVal, int64_t* out, std::string* err)
{
    if (!obj.contains(key) || obj[key].is_null()) {
        *out = defaultVal;
        return true;
    }
    const auto& v = obj[key];
    if (v.is_number_unsigned()) {
        const uint64_t u = v.get<uint64_t>();
        if (u <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            *out = static_cast<int64_t>(u);
            return true;
        }
    } else if (v.is_number_integer()) {
        *out = v.get<int64_t>();
        return true;
    } else if (v.is_number_float()) {
        const double d = v.get<double>();
        if (std::isfinite(d) && std::trunc(d) == d && d >= static_cast<double>(std::numeric_limits<int64_t>::min()) &&
            d <= static_cast<double>(std::numeric_limits<int64_t>::max())) {
            *out = static_cast<int64_t>(d);
            return true;
        }
    }
    if (err != nullptr) {
        *err = std::string("field '") + key + "' must be an integer";
    }
    return false;
}

bool GetJsonInt(const json& obj, const char* key, int defaultVal, int* out, std::string* err)
{
    int64_t parsed = 0;
    if (!GetJsonInt64(obj, key, static_cast<int64_t>(defaultVal), &parsed, err)) {
        return false;
    }
    if (parsed < std::numeric_limits<int>::min() || parsed > std::numeric_limits<int>::max()) {
        if (err != nullptr) {
            *err = std::string("field '") + key + "' out of int range";
        }
        return false;
    }
    *out = static_cast<int>(parsed);
    return true;
}

bool GetJsonUInt64Seed(const json& obj, const char* key, uint64_t defaultVal, uint64_t* out, std::string* err)
{
    if (!obj.contains(key) || obj[key].is_null()) {
        *out = defaultVal;
        return true;
    }
    const auto& v = obj[key];
    if (v.is_number_unsigned()) {
        *out = v.get<uint64_t>();
        return true;
    }
    if (v.is_number_integer()) {
        const int64_t s = v.get<int64_t>();
        *out = s < 0 ? 0ULL : static_cast<uint64_t>(s);
        return true;
    }
    if (v.is_number_float()) {
        const double d = v.get<double>();
        if (std::isfinite(d) && std::trunc(d) == d) {
            if (d < 0.0) {
                *out = 0ULL;
                return true;
            }
            if (d <= static_cast<double>(std::numeric_limits<uint64_t>::max())) {
                *out = static_cast<uint64_t>(d);
                return true;
            }
        }
    }
    if (err != nullptr) {
        *err = std::string("field '") + key + "' must be an integer";
    }
    return false;
}

// 从 load config 中提取 modelId（供 status 的 opModelId 使用；解析失败返回空串，
// 具体错误由 DoLoadModel 统一返回）。
std::string ParseModelIdFromConfig(const std::string& cfgText)
{
    try {
        const json cfg = json::parse(cfgText);
        if (cfg.is_object() && cfg.contains("modelId") && cfg["modelId"].is_string()) {
            return cfg["modelId"].get<std::string>();
        }
    } catch (const std::exception&) {
        // 非法 JSON 由 DoLoadModel 报告，这里只负责尽力提取
    }
    return std::string();
}

struct LoadedModel;

struct ActiveTextRequest {
    CANN_LMEngine_Request* request = nullptr;
    std::shared_ptr<std::atomic<bool>> cancelFlag;
};

struct ActiveMediaRequest {
    std::shared_ptr<std::atomic<bool>> cancelFlag;
    std::shared_ptr<LoadedModel> model;
};

std::mutex gMutex;
// 全部已加载模型的在飞请求总数（status 展示用）；各模型自己的在飞数见 LoadedModel
int gActiveRequests = 0;
uint64_t gNextRequestId = 1;
std::map<uint64_t, ActiveTextRequest> gRequests;
// 多模态（同步 GenerateMultiModal）请求的取消标记与所属模型，key 同 requestId；受 gMutex 保护
std::map<uint64_t, ActiveMediaRequest> gMediaCancels;
std::string gLastError;
// gLastError 有独立的锁：FailResult 会在已持 gMutex 的路径（cancel 等）被调用，
// 用同一把锁会自锁；而装载在引擎线程写、status 在 JS 线程读，必须加锁。
std::mutex gErrorMutex;
// 当前 load/unload 操作的目标 modelId（空闲时为空串）；受 gMutex 保护，status 在 JS 线程读取
std::string gOpModelId;

// ── 装载/卸载状态（供 UI 轮询展示进度；全部为原子量，读取不需要 gMutex）──────
enum class EngineOp : int {
    kNone = 0,
    kLoad = 1,
    kUnload = 2,
};

enum class EnginePhase : int {
    kIdle = 0,
    kScan = 1,     // 兼容性预检（.omc 流式扫描）
    kMap = 2,      // 图文件映射
    kExecutor = 3, // ExecutorCreate（NPU 构图，通常最慢）
    kContext = 4,  // ContextCreate + SetContext
    kRelease = 5,  // 卸载：Context/Executor 释放
};

int64_t NowMs()
{
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

const char* OpName(EngineOp op)
{
    switch (op) {
        case EngineOp::kLoad:
            return "load";
        case EngineOp::kUnload:
            return "unload";
        default:
            return "none";
    }
}

const char* PhaseName(EnginePhase phase)
{
    switch (phase) {
        case EnginePhase::kScan:
            return "scan";
        case EnginePhase::kMap:
            return "map";
        case EnginePhase::kExecutor:
            return "executor";
        case EnginePhase::kContext:
            return "context";
        case EnginePhase::kRelease:
            return "release";
        default:
            return "idle";
    }
}

std::atomic<bool> gOpBusy{false};
std::atomic<int> gOpKind{static_cast<int>(EngineOp::kNone)};
std::atomic<int> gOpPhase{static_cast<int>(EnginePhase::kIdle)};
std::atomic<int64_t> gOpStartedMs{0};
std::atomic<int64_t> gLastLoadMs{0};
std::atomic<int64_t> gLastUnloadMs{0};

// .omc 以 buffer 形态交给引擎：引擎 RestoreFromFile 走 ConstructForCache+SetCache，
// 该路径在本机 NNRT 上 Build 失败；buffer 形态走 ConstructWithOfflineModelBuffer
// （与官方 codelab 一致），实测可 Build 成功。引擎以非拥有方式引用 buffer，
// 故 buffer 由对应 LoadedModel 持有，必须存活到该模型 Executor 析构。
//
// 用 mmap（MAP_PRIVATE，私有写映射）替代「整文件读进 vector」：
//   1. 不再有整文件拷贝，装载少一次 GB 级 memcpy，峰值内存也降下来；
//   2. 即便是冷读，页缓存命中与否都只在本进程按需缺页；
//   3. PROT_WRITE + MAP_PRIVATE 保证引擎若写入也只是 COW，不会 SIGSEGV、不会落盘。
struct OmcBuffer {
    const void* data = nullptr;
    size_t size = 0;
    void* mapping = nullptr;
    /** mmap 不可用时的回退载体（必须与 data 同生命周期） */
    std::vector<char> owned;

    void Reset()
    {
        if (mapping != nullptr) {
            ::munmap(mapping, size);
            mapping = nullptr;
        }
        data = nullptr;
        size = 0;
        owned.clear();
        owned.shrink_to_fit();
    }

    bool Load(const std::string& path)
    {
        Reset();
        if (path.empty()) {
            return false;
        }
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            struct stat st {};
            if (::fstat(fd, &st) == 0 && st.st_size > 0) {
                const size_t bytes = static_cast<size_t>(st.st_size);
                void* addr = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
                ::close(fd);
                if (addr != MAP_FAILED) {
                    mapping = addr;
                    data = addr;
                    size = bytes;
                    return true;
                }
            } else {
                ::close(fd);
            }
        }
        // 映射失败（非常规文件系统）时回退到整文件读入
        std::ifstream in(path, std::ios::binary);
        if (!in.good()) {
            return false;
        }
        in.seekg(0, std::ios::end);
        const std::streamoff length = in.tellg();
        if (length <= 0) {
            return false;
        }
        in.seekg(0, std::ios::beg);
        owned.resize(static_cast<size_t>(length));
        in.read(owned.data(), length);
        if (!in.good()) {
            Reset();
            return false;
        }
        data = owned.data();
        size = owned.size();
        return true;
    }
};

// ── MiniCPM-V4.7 图像预处理与视觉塔编码（v7 Vision API）─────────────────────
// OpenCV handles image pixels. Keep the v7 OMC patch layout and six input ports here.
constexpr int kPositionGrid = 70;
constexpr uint32_t kHiddenSize = 1024;
const std::string kImageSentinel = "[[image]]";

std::vector<uint8_t> MakeImageMask(int valid, int capacity)
{
    std::vector<uint8_t> mask(static_cast<size_t>(capacity) * capacity, 1);
    for (int row = 0; row < capacity; ++row) {
        std::fill_n(mask.begin() + row * capacity, valid, 0);
    }
    return mask;
}

std::vector<int32_t> MakeMergeOrder(int height, int width, int capacity)
{
    std::vector<int32_t> indices;
    indices.reserve(capacity);
    for (int row = 0; row < height; row += 2) {
        for (int col = 0; col < width; col += 2) {
            const int top = row * width + col;
            indices.insert(indices.end(), {top, top + 1, top + width, top + width + 1});
        }
    }
    for (int pad = height * width; pad < capacity; ++pad) {
        indices.push_back(pad);
    }
    return indices;
}

std::vector<int32_t> MakePositionIds(int height, int width)
{
    std::vector<int32_t> result(kCapacity, 0);
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            result[row * width + col] = (row * kPositionGrid / height) * kPositionGrid + col * kPositionGrid / width;
        }
    }
    return result;
}

std::vector<uint16_t> PackImagePixels(const ImageRaster& raster)
{
    constexpr int kRowSize = kCapacity * kPatch;
    std::vector<uint16_t> result(static_cast<size_t>(kChannels) * kPatch * kRowSize, 0);
    const int patchesPerRow = raster.width / kPatch;
    for (int y = 0; y < raster.height; ++y) {
        for (int x = 0; x < raster.width; ++x) {
            const int patch = y / kPatch * patchesPerRow + x / kPatch;
            const int position = y % kPatch * kRowSize + patch * kPatch + x % kPatch;
            const int source = (y * raster.width + x) * kChannels;
            for (int channel = 0; channel < kChannels; ++channel) {
                result[static_cast<size_t>(channel) * kPatch * kRowSize + position] = raster.rgb[source + channel];
            }
        }
    }
    return result;
}

void AppendBytes(std::vector<uint8_t>& out, const uint8_t* data, size_t bytes)
{
    out.insert(out.end(), data, data + bytes);
}

template <typename T>
void AppendValues(std::vector<uint8_t>& out, const std::vector<T>& values)
{
    const auto* data = reinterpret_cast<const uint8_t*>(values.data());
    AppendBytes(out, data, values.size() * sizeof(T));
}

bool PackImageCrop(const ImageRaster& crop, size_t expectedBytes, std::vector<uint8_t>& bytes)
{
    const int height = crop.height / kPatch;
    const int width = crop.width / kPatch;
    const int valid = height * width;
    if (height % 4 != 0 || width % 4 != 0 || valid <= 0 || valid > kCapacity) {
        return false;
    }
    bytes.clear();
    bytes.reserve(expectedBytes);
    const auto mask = MakeImageMask(valid, kCapacity);
    AppendValues(bytes, mask);
    const auto halfOrder = MakeMergeOrder(height / 2, width / 2, kCapacity / 4);
    AppendValues(bytes, halfOrder);
    const auto halfMask = MakeImageMask(valid / 4, kCapacity / 4);
    AppendValues(bytes, halfMask);
    const auto pixels = PackImagePixels(crop);
    AppendValues(bytes, pixels);
    const auto positions = MakePositionIds(height, width);
    AppendValues(bytes, positions);
    const auto order = MakeMergeOrder(height, width, kCapacity);
    AppendValues(bytes, order);
    return bytes.size() == expectedBytes;
}

// ── Qwen4 视觉预处理与编码辅助（1-input ViT + mrope_grid_thw + RAM 感知临时加载）──
constexpr int kQwen4Patch = 16;
constexpr int kQwen4CoeffScale = 1 << 22;
constexpr size_t kQwen4PatchFlat = 3U * 2U * 16U * 16U;                 // 1536
constexpr size_t kQwen4PatchBytes = kQwen4PatchFlat * sizeof(uint16_t); // 3072
constexpr size_t kMiniCpmVisionInputBytes = static_cast<size_t>(kCapacity) * kCapacity +
                                            (kCapacity / 4) * sizeof(int32_t) + (kCapacity / 4) * (kCapacity / 4) +
                                            static_cast<size_t>(kChannels) * kPatch * (kCapacity * kPatch) *
                                                sizeof(uint16_t) +
                                            kCapacity * sizeof(int32_t) +
                                            kCapacity * sizeof(int32_t); // 2,775,168 bytes
constexpr uint32_t kQwen4DefaultOutHiddenSize = 2048;
constexpr double kQwen4EphemeralThresholdMiB = 1600.0;
constexpr size_t kQwen4MaxImageFileBytes = 32U * 1024U * 1024U;
constexpr int kQwen4MaxImageDim = 16384;
constexpr uint64_t kQwen4MaxImagePixels = 64ULL * 1024ULL * 1024ULL;
const std::string kQwen4SingleImageSpan = "<|vision_start|><|image_pad|><|vision_end|>";

enum class VisionArch {
    kUnknown = 0,
    kMiniCpmV47 = 1,
    kQwen4 = 2,
};

struct Qwen4RgbRaster {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb; // width * height * 3 (R, G, B)
};

struct Qwen4BicubicFilter {
    int first = 0;
    std::vector<int64_t> weights;
};

double Qwen4CubicWeight(double distance)
{
    const double x = std::abs(distance);
    if (x < 1.0) {
        return ((1.5 * x - 2.5) * x) * x + 1.0;
    }
    if (x < 2.0) {
        return (((-0.5 * x + 2.5) * x - 4.0) * x) + 2.0;
    }
    return 0.0;
}

Qwen4BicubicFilter MakeQwen4BicubicFilter(int inputSize, int outputSize, int pos)
{
    const double scale = static_cast<double>(inputSize) / static_cast<double>(outputSize);
    const double support = std::max(1.0, scale);
    const double center = (static_cast<double>(pos) + 0.5) * scale;
    const int first = std::max(0, static_cast<int>(center - 2.0 * support + 0.5));
    const int end = std::min(inputSize, static_cast<int>(center + 2.0 * support + 0.5));
    std::vector<double> weights;
    weights.reserve(static_cast<size_t>(std::max(0, end - first)));
    for (int pixel = first; pixel < end; ++pixel) {
        weights.push_back(Qwen4CubicWeight((static_cast<double>(pixel) - center + 0.5) / support));
    }
    const double sum = std::accumulate(weights.begin(), weights.end(), 0.0);
    Qwen4BicubicFilter result{first, {}};
    if (sum == 0.0) {
        result.weights.push_back(kQwen4CoeffScale);
        return result;
    }
    result.weights.reserve(weights.size());
    for (double weight : weights) {
        result.weights.push_back(static_cast<int64_t>(std::llround(weight / sum * kQwen4CoeffScale)));
    }
    return result;
}

void FilterQwen4ImageLine(const uint8_t* source, uint8_t* result, size_t stride, const Qwen4BicubicFilter& filter)
{
    for (int channel = 0; channel < kChannels; ++channel) {
        int64_t total = kQwen4CoeffScale / 2;
        for (size_t k = 0; k < filter.weights.size(); ++k) {
            const size_t idx = static_cast<size_t>(filter.first + static_cast<int>(k));
            total += filter.weights[k] * static_cast<int64_t>(source[idx * stride + static_cast<size_t>(channel)]);
        }
        result[channel] = static_cast<uint8_t>(std::clamp<int64_t>(total >> 22, 0, 255));
    }
}

Qwen4RgbRaster ResizeQwen4RgbAxis(const Qwen4RgbRaster& input, int outputSize, bool horizontal)
{
    const int originalSize = horizontal ? input.width : input.height;
    if (originalSize == outputSize) {
        return input;
    }
    const int lines = horizontal ? input.height : input.width;
    const size_t inputStep = horizontal ? static_cast<size_t>(kChannels) :
                                          static_cast<size_t>(input.width) * static_cast<size_t>(kChannels);
    const size_t outputStep = horizontal ? static_cast<size_t>(kChannels) :
                                           static_cast<size_t>(input.width) * static_cast<size_t>(kChannels);
    const size_t inputLine = horizontal ? static_cast<size_t>(input.width) * static_cast<size_t>(kChannels) :
                                          static_cast<size_t>(kChannels);
    const size_t outputLine = horizontal ? static_cast<size_t>(outputSize) * static_cast<size_t>(kChannels) :
                                           static_cast<size_t>(kChannels);
    Qwen4RgbRaster result;
    result.width = horizontal ? outputSize : input.width;
    result.height = horizontal ? input.height : outputSize;
    result.rgb.resize(static_cast<size_t>(outputSize) * static_cast<size_t>(lines) * static_cast<size_t>(kChannels));
    for (int pos = 0; pos < outputSize; ++pos) {
        const Qwen4BicubicFilter filter = MakeQwen4BicubicFilter(originalSize, outputSize, pos);
        for (int line = 0; line < lines; ++line) {
            FilterQwen4ImageLine(
                input.rgb.data() + static_cast<size_t>(line) * inputLine,
                result.rgb.data() + static_cast<size_t>(line) * outputLine + static_cast<size_t>(pos) * outputStep,
                inputStep, filter);
        }
    }
    return result;
}

uint16_t Qwen4FloatToHalf(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16U) & 0x8000U;
    const int32_t exponent = static_cast<int32_t>((bits >> 23U) & 0xFFU) - 127;
    const uint32_t mantissa = bits & 0x7FFFFFU;
    if (exponent == 128) {
        return (mantissa != 0U) ? static_cast<uint16_t>(sign | 0x7E00U) : static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (exponent > 15) {
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (exponent < -14) {
        if (exponent < -25) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t m = mantissa | 0x800000U;
        const uint32_t shift = static_cast<uint32_t>(-1 - exponent);
        uint32_t half = m >> shift;
        const uint32_t rem = m & ((1U << shift) - 1U);
        const uint32_t halfway = 1U << (shift - 1U);
        if (rem > halfway || (rem == halfway && (half & 1U) != 0U)) {
            ++half;
        }
        return static_cast<uint16_t>(sign | half);
    }
    uint32_t half = (static_cast<uint32_t>(exponent + 15) << 10U) | (mantissa >> 13U);
    const uint32_t rem = mantissa & 0x1FFFU;
    if (rem > 0x1000U || (rem == 0x1000U && (half & 1U) != 0U)) {
        ++half;
    }
    return static_cast<uint16_t>(sign | half);
}

std::string ToLowerAscii(std::string s)
{
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

double ReadMemAvailableMiB()
{
    std::ifstream in("/proc/meminfo");
    std::string line;
    static constexpr const char kKey[] = "MemAvailable:";
    static constexpr size_t kKeyLen = sizeof(kKey) - 1;
    while (std::getline(in, line)) {
        if (line.compare(0, kKeyLen, kKey) == 0) {
            const char* p = line.c_str() + kKeyLen;
            while (*p == ' ' || *p == '\t') {
                ++p;
            }
            const uint64_t kb = std::strtoull(p, nullptr, 10);
            return static_cast<double>(kb) / 1024.0;
        }
    }
    return 0.0;
}

bool IsReadableDir(const std::string& path)
{
    if (path.empty()) {
        return false;
    }
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

std::string AutoResolveVisionWeightDir(const std::string& visionOmcPath)
{
    const std::string dir = DirNameOf(visionOmcPath);
    if (dir.empty()) {
        return std::string();
    }
    const std::string candidates[] = {
        dir + "/weight", dir + "/vision_weight", dir + "/vision-weight", dir + "/vision/weight", dir,
    };
    for (const std::string& cand : candidates) {
        if (IsReadableDir(cand)) {
            return cand;
        }
    }
    return dir;
}

bool ReadTextFileLimited(const std::string& path, size_t maxBytes, std::string& out)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    out.clear();
    char buf[4096];
    while (in && out.size() < maxBytes) {
        in.read(buf, static_cast<std::streamsize>(std::min<size_t>(sizeof(buf), maxBytes - out.size())));
        const std::streamsize n = in.gcount();
        if (n <= 0) {
            break;
        }
        out.append(buf, static_cast<size_t>(n));
    }
    return !out.empty();
}

bool ProbeQwen4VisionMetaFile(const std::string& visionOmcPath, int& gridH, int& gridW, uint32_t& outHiddenSize,
                              bool& isQwen4Meta)
{
    isQwen4Meta = false;
    const std::string dir = DirNameOf(visionOmcPath);
    if (dir.empty()) {
        return false;
    }
    std::string text;
    if (!ReadTextFileLimited(dir + "/vision_meta.json", 256U * 1024U, text)) {
        return false;
    }
    try {
        const json meta = json::parse(text);
        if (!meta.is_object()) {
            return false;
        }
        if (meta.contains("model_type") && meta["model_type"].is_string()) {
            const std::string mt = ToLowerAscii(meta["model_type"].get<std::string>());
            if (mt.find("qwen4") != std::string::npos) {
                isQwen4Meta = true;
            }
        }
        bool loadedGrid = false;
        if (meta.contains("grid_h") && meta["grid_h"].is_number_integer() && meta.contains("grid_w") &&
            meta["grid_w"].is_number_integer()) {
            const int gh = meta["grid_h"].get<int>();
            const int gw = meta["grid_w"].get<int>();
            if (gh > 0 && gw > 0 && (gh % 2) == 0 && (gw % 2) == 0) {
                gridH = gh;
                gridW = gw;
                loadedGrid = true;
                isQwen4Meta = true;
            }
        }
        if (meta.contains("out_hidden_size") && meta["out_hidden_size"].is_number_integer()) {
            const int hs = meta["out_hidden_size"].get<int>();
            if (hs > 0) {
                outHiddenSize = static_cast<uint32_t>(hs);
            }
        } else if (meta.contains("output_shape") && meta["output_shape"].is_array() &&
                   meta["output_shape"].size() >= 2 && meta["output_shape"][1].is_number_integer()) {
            const int hs = meta["output_shape"][1].get<int>();
            if (hs > 0) {
                outHiddenSize = static_cast<uint32_t>(hs);
            }
        }
        return loadedGrid;
    } catch (const std::exception&) {
        return false;
    }
}

bool DetectMetaJsonIsQwen4(const std::string& metaJsonPath)
{
    if (metaJsonPath.empty()) {
        return false;
    }
    std::string text;
    if (!ReadTextFileLimited(metaJsonPath, 512U * 1024U, text)) {
        return false;
    }
    try {
        const json meta = json::parse(text);
        if (!meta.is_object()) {
            return false;
        }
        std::string modelType;
        if (meta.contains("model_config") && meta["model_config"].is_object() &&
            meta["model_config"].contains("model_type") && meta["model_config"]["model_type"].is_string()) {
            modelType = ToLowerAscii(meta["model_config"]["model_type"].get<std::string>());
        } else if (meta.contains("model_type") && meta["model_type"].is_string()) {
            modelType = ToLowerAscii(meta["model_type"].get<std::string>());
        }
        return !modelType.empty() &&
               (modelType.find("qwen4") != std::string::npos || modelType.find("qwen3_5") != std::string::npos) &&
               modelType.find("minicpm") == std::string::npos;
    } catch (const std::exception&) {
        return false;
    }
}

bool DetectMetaJsonIsQwen4V70(const std::string& metaJsonPath)
{
    if (metaJsonPath.empty()) {
        return false;
    }
    std::string text;
    if (!ReadTextFileLimited(metaJsonPath, 512U * 1024U, text)) {
        return false;
    }
    try {
        const json meta = json::parse(text);
        if (!meta.is_object()) {
            return false;
        }
        const auto mc_it = meta.find("model_config");
        if (mc_it == meta.end() || !mc_it->is_object()) {
            return false;
        }
        const auto& mc = *mc_it;
        if (mc.contains("v70_config") && mc["v70_config"].is_object()) {
            return true;
        }
        if (mc.contains("v68_config") && mc["v68_config"].is_object()) {
            return true;
        }
        if (mc.contains("model_type") && mc["model_type"].is_string()) {
            const std::string mt = ToLowerAscii(mc["model_type"].get<std::string>());
            if (mt == "qwen4_v70" || mt == "qwen4_v68" || mt == "qwen4_full41" || mt == "qwen4_dflash2") {
                return true;
            }
        }
        return false;
    } catch (const std::exception&) {
        return false;
    }
}

bool IsQwen4VisionInputBytes(size_t inputBytes)
{
    return inputBytes > 0 && inputBytes != kMiniCpmVisionInputBytes && (inputBytes % kQwen4PatchBytes) == 0;
}

bool ResolveQwen4GridFromBytes(size_t inputBytes, bool metaLoaded, int& gridH, int& gridW, std::string& error)
{
    if (!IsQwen4VisionInputBytes(inputBytes)) {
        error = "invalid Qwen4 ViT input bytes: " + std::to_string(inputBytes);
        return false;
    }
    const size_t numPatches = inputBytes / kQwen4PatchBytes;
    if (metaLoaded && gridH > 0 && gridW > 0 && (gridH % 2) == 0 && (gridW % 2) == 0 &&
        static_cast<size_t>(gridH) * static_cast<size_t>(gridW) == numPatches) {
        return true;
    }
    const int side = static_cast<int>(std::lround(std::sqrt(static_cast<double>(numPatches))));
    if (side <= 0 || (side % 2) != 0 || static_cast<size_t>(side) * static_cast<size_t>(side) != numPatches) {
        error = "cannot infer even square Qwen4 vision grid from num_patches=" + std::to_string(numPatches);
        return false;
    }
    gridH = side;
    gridW = side;
    return true;
}

// Qwen4 精确预处理与打包：[grid_h/2, grid_w/2, 2, 2, C=3, T=2, 16, 16] -> [grid_h*grid_w, 1536] FP16
bool PackQwen4ImagePatches(const Qwen4RgbRaster& raster, int gridH, int gridW, size_t expectedBytes,
                           std::vector<uint8_t>& bytes)
{
    if (gridH <= 0 || gridW <= 0 || (gridH % 2) != 0 || (gridW % 2) != 0) {
        return false;
    }
    if (raster.width <= 0 || raster.height <= 0 ||
        raster.rgb.size() != static_cast<size_t>(raster.width) * static_cast<size_t>(raster.height) * kChannels) {
        return false;
    }
    const int dstW = gridW * kQwen4Patch;
    const int dstH = gridH * kQwen4Patch;
    const Qwen4RgbRaster resized = ResizeQwen4RgbAxis(ResizeQwen4RgbAxis(raster, dstW, true), dstH, false);

    static const std::array<uint16_t, 256> kNormFp16Lut = []() {
        std::array<uint16_t, 256> lut{};
        for (int v = 0; v < 256; ++v) {
            const float norm = static_cast<float>(v) * (1.0f / 127.5f) - 1.0f;
            lut[static_cast<size_t>(v)] = Qwen4FloatToHalf(norm);
        }
        return lut;
    }();

    const size_t numPatches = static_cast<size_t>(gridH) * static_cast<size_t>(gridW);
    const size_t totalBytes = numPatches * kQwen4PatchBytes;
    if (expectedBytes != 0 && totalBytes != expectedBytes) {
        return false;
    }
    std::vector<uint16_t> packed(numPatches * kQwen4PatchFlat);
    size_t patchIdx = 0;
    const int mergeH = gridH / 2;
    const int mergeW = gridW / 2;
    for (int mh = 0; mh < mergeH; ++mh) {
        for (int mw = 0; mw < mergeW; ++mw) {
            for (int bh = 0; bh < 2; ++bh) {
                for (int bw = 0; bw < 2; ++bw) {
                    const int py = mh * 2 + bh;
                    const int px = mw * 2 + bw;
                    uint16_t* patchDst = packed.data() + patchIdx * kQwen4PatchFlat;
                    for (int c = 0; c < kChannels; ++c) {
                        uint16_t* t0Dst = patchDst + static_cast<size_t>(c) * 2U * 256U;
                        uint16_t* t1Dst = t0Dst + 256U;
                        for (int ph = 0; ph < 16; ++ph) {
                            const size_t rowOff = (static_cast<size_t>(py * 16 + ph) * static_cast<size_t>(dstW) +
                                                   static_cast<size_t>(px * 16)) *
                                                      kChannels +
                                                  static_cast<size_t>(c);
                            uint16_t* rowDst = t0Dst + static_cast<size_t>(ph) * 16U;
                            for (int pw = 0; pw < 16; ++pw) {
                                rowDst[pw] = kNormFp16Lut[resized.rgb[rowOff + static_cast<size_t>(pw) * kChannels]];
                            }
                        }
                        std::memcpy(t1Dst, t0Dst, 256U * sizeof(uint16_t));
                    }
                    ++patchIdx;
                }
            }
        }
    }
    bytes.resize(totalBytes);
    std::memcpy(bytes.data(), packed.data(), totalBytes);
    return true;
}

constexpr size_t kBridgeVisionCacheDefaultEntries = 16U;
constexpr size_t kBridgeVisionCacheMaxBytes = 32U * 1024U * 1024U; // 32 MiB cap
constexpr int kQwen4SmartResizeFactor = 32;
[[maybe_unused]] constexpr int64_t kQwen4SmartResizeMinPixels = 65536LL;
[[maybe_unused]] constexpr int64_t kQwen4SmartResizeMaxPixels = 16777216LL;

// ── Self-Contained FIPS 180-4 SHA-256 ──

using Sha256Digest = std::array<uint8_t, 32>;

class Sha256Hasher {
public:
    Sha256Hasher() { Reset(); }

    void Reset()
    {
        state_[0] = 0x6a09e667U;
        state_[1] = 0xbb67ae85U;
        state_[2] = 0x3c6ef372U;
        state_[3] = 0xa54ff53aU;
        state_[4] = 0x510e527fU;
        state_[5] = 0x9b05688cU;
        state_[6] = 0x1f83d9abU;
        state_[7] = 0x5be0cd19U;
        totalBytes_ = 0;
        bufLen_ = 0;
    }

    void Update(const void* data, size_t len)
    {
        const auto* bytes = static_cast<const uint8_t*>(data);
        totalBytes_ += static_cast<uint64_t>(len);
        size_t offset = 0;
        if (bufLen_ > 0) {
            const size_t take = std::min<size_t>(64U - bufLen_, len);
            std::memcpy(buf_ + bufLen_, bytes, take);
            bufLen_ += take;
            offset += take;
            if (bufLen_ == 64U) {
                Transform(buf_);
                bufLen_ = 0;
            }
        }
        while (offset + 64U <= len) {
            Transform(bytes + offset);
            offset += 64U;
        }
        if (offset < len) {
            const size_t rem = len - offset;
            std::memcpy(buf_, bytes + offset, rem);
            bufLen_ = rem;
        }
    }

    void UpdateU32LE(uint32_t v)
    {
        const uint8_t b[4] = {
            static_cast<uint8_t>(v & 0xFFU),
            static_cast<uint8_t>((v >> 8U) & 0xFFU),
            static_cast<uint8_t>((v >> 16U) & 0xFFU),
            static_cast<uint8_t>((v >> 24U) & 0xFFU),
        };
        Update(b, sizeof(b));
    }

    void UpdateU64LE(uint64_t v)
    {
        const uint8_t b[8] = {
            static_cast<uint8_t>(v & 0xFFU),          static_cast<uint8_t>((v >> 8U) & 0xFFU),
            static_cast<uint8_t>((v >> 16U) & 0xFFU), static_cast<uint8_t>((v >> 24U) & 0xFFU),
            static_cast<uint8_t>((v >> 32U) & 0xFFU), static_cast<uint8_t>((v >> 40U) & 0xFFU),
            static_cast<uint8_t>((v >> 48U) & 0xFFU), static_cast<uint8_t>((v >> 56U) & 0xFFU),
        };
        Update(b, sizeof(b));
    }

    Sha256Digest Final()
    {
        const uint64_t totalBits = totalBytes_ * 8ULL;
        buf_[bufLen_++] = 0x80U;
        if (bufLen_ > 56U) {
            std::memset(buf_ + bufLen_, 0, 64U - bufLen_);
            Transform(buf_);
            bufLen_ = 0;
        }
        std::memset(buf_ + bufLen_, 0, 56U - bufLen_);
        for (int i = 0; i < 8; ++i) {
            buf_[56 + i] = static_cast<uint8_t>((totalBits >> static_cast<unsigned>(56 - i * 8)) & 0xFFU);
        }
        Transform(buf_);

        Sha256Digest out{};
        for (int i = 0; i < 8; ++i) {
            out[static_cast<size_t>(i * 4 + 0)] = static_cast<uint8_t>((state_[i] >> 24U) & 0xFFU);
            out[static_cast<size_t>(i * 4 + 1)] = static_cast<uint8_t>((state_[i] >> 16U) & 0xFFU);
            out[static_cast<size_t>(i * 4 + 2)] = static_cast<uint8_t>((state_[i] >> 8U) & 0xFFU);
            out[static_cast<size_t>(i * 4 + 3)] = static_cast<uint8_t>(state_[i] & 0xFFU);
        }
        return out;
    }

private:
    static uint32_t Rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32U - n)); }

    void Transform(const uint8_t block[64])
    {
        static constexpr uint32_t kRound[64] = {
            0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
            0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
            0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
            0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
            0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
            0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
            0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
            0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24U) | (static_cast<uint32_t>(block[i * 4 + 1]) << 16U) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8U) | static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = Rotr(w[i - 15], 7U) ^ Rotr(w[i - 15], 18U) ^ (w[i - 15] >> 3U);
            const uint32_t s1 = Rotr(w[i - 2], 17U) ^ Rotr(w[i - 2], 19U) ^ (w[i - 2] >> 10U);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state_[0];
        uint32_t b = state_[1];
        uint32_t c = state_[2];
        uint32_t d = state_[3];
        uint32_t e = state_[4];
        uint32_t f = state_[5];
        uint32_t g = state_[6];
        uint32_t h = state_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = Rotr(e, 6U) ^ Rotr(e, 11U) ^ Rotr(e, 25U);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + s1 + ch + kRound[i] + w[i];
            const uint32_t s0 = Rotr(a, 2U) ^ Rotr(a, 13U) ^ Rotr(a, 22U);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    uint32_t state_[8]{};
    uint64_t totalBytes_ = 0;
    uint8_t buf_[64]{};
    size_t bufLen_ = 0;
};

Sha256Digest ComputeVisionCacheKey(const uint8_t* rawImageBytes, size_t rawImageSize,
                                   const std::string& manifestFingerprint, uint32_t outHiddenSize)
{
    Sha256Hasher h;
    static constexpr const char kDomain[] = "qwen4-vis-cache-v1";
    h.Update(kDomain, sizeof(kDomain));
    h.UpdateU64LE(static_cast<uint64_t>(manifestFingerprint.size()));
    h.Update(manifestFingerprint.data(), manifestFingerprint.size());
    h.UpdateU32LE(outHiddenSize);
    h.UpdateU64LE(static_cast<uint64_t>(rawImageSize));
    if (rawImageBytes != nullptr && rawImageSize > 0) {
        h.Update(rawImageBytes, rawImageSize);
    }
    return h.Final();
}

struct CachedVisionFeature {
    int gridH = 0;
    int gridW = 0;
    std::vector<uint16_t> features;
};

struct Sha256DigestHash {
    size_t operator()(const Sha256Digest& d) const noexcept
    {
        uint64_t v = 0;
        std::memcpy(&v, d.data(), sizeof(v));
        return static_cast<size_t>(v);
    }
};

class VisionFeatureCache {
public:
    void Configure(size_t maxEntries, size_t maxBytes)
    {
        maxEntries_ = maxEntries;
        maxBytes_ = maxBytes;
        EvictIfNeeded();
    }

    void Clear()
    {
        lru_.clear();
        index_.clear();
        totalBytes_ = 0;
    }

    bool Get(const Sha256Digest& key, CachedVisionFeature* out)
    {
        if (maxEntries_ == 0 || maxBytes_ == 0) {
            return false;
        }
        auto it = index_.find(key);
        if (it == index_.end()) {
            return false;
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        if (out != nullptr) {
            *out = it->second->second;
        }
        return true;
    }

    void Put(const Sha256Digest& key, CachedVisionFeature entry)
    {
        if (maxEntries_ == 0 || maxBytes_ == 0) {
            return;
        }
        const size_t entryBytes = entry.features.size() * sizeof(uint16_t);
        if (entryBytes == 0 || entryBytes > maxBytes_) {
            return;
        }
        auto it = index_.find(key);
        if (it != index_.end()) {
            totalBytes_ -= it->second->second.features.size() * sizeof(uint16_t);
            it->second->second = std::move(entry);
            totalBytes_ += entryBytes;
            lru_.splice(lru_.begin(), lru_, it->second);
            EvictIfNeeded();
            return;
        }
        lru_.emplace_front(key, std::move(entry));
        index_[key] = lru_.begin();
        totalBytes_ += entryBytes;
        EvictIfNeeded();
    }

    size_t Size() const { return lru_.size(); }
    size_t TotalBytes() const { return totalBytes_; }

private:
    void EvictIfNeeded()
    {
        while (!lru_.empty() && (lru_.size() > maxEntries_ || totalBytes_ > maxBytes_)) {
            const auto& victim = lru_.back();
            totalBytes_ -= victim.second.features.size() * sizeof(uint16_t);
            index_.erase(victim.first);
            lru_.pop_back();
        }
    }

    using EntryList = std::list<std::pair<Sha256Digest, CachedVisionFeature>>;
    EntryList lru_;
    std::unordered_map<Sha256Digest, EntryList::iterator, Sha256DigestHash> index_;
    size_t maxEntries_ = kBridgeVisionCacheDefaultEntries;
    size_t maxBytes_ = kBridgeVisionCacheMaxBytes;
    size_t totalBytes_ = 0;
};

struct Qwen4VisionBucket {
    int gridH = 24;
    int gridW = 24;
    uint32_t outHiddenSize = kQwen4DefaultOutHiddenSize;
    bool metaLoaded = false;
    std::string omcPath;
    std::string weightDir;
};

int64_t RoundHalfToEven(double x)
{
    const double fl = std::floor(x);
    const double frac = x - fl;
    if (frac < 0.5) {
        return static_cast<int64_t>(fl);
    }
    if (frac > 0.5) {
        return static_cast<int64_t>(fl) + 1LL;
    }
    const int64_t n = static_cast<int64_t>(fl);
    return (n & 1LL) == 0 ? n : (n + 1LL);
}

bool SmartResizeQwen4(int height, int width, int factor, int64_t minPixels, int64_t maxPixels, int& hBarOut,
                      int& wBarOut)
{
    if (height <= 0 || width <= 0 || factor <= 0 || minPixels <= 0 || maxPixels < minPixels) {
        return false;
    }
    const double hi = static_cast<double>(std::max(height, width));
    const double lo = static_cast<double>(std::min(height, width));
    if (hi / lo > 200.0) {
        return false;
    }
    const double dfactor = static_cast<double>(factor);
    int64_t hBar = RoundHalfToEven(static_cast<double>(height) / dfactor) * static_cast<int64_t>(factor);
    int64_t wBar = RoundHalfToEven(static_cast<double>(width) / dfactor) * static_cast<int64_t>(factor);
    if (hBar * wBar > maxPixels) {
        const double beta = std::sqrt((static_cast<double>(height) * static_cast<double>(width)) /
                                      static_cast<double>(maxPixels));
        hBar = std::max<int64_t>(
            factor, static_cast<int64_t>(std::floor(static_cast<double>(height) / beta / dfactor)) * factor);
        wBar = std::max<int64_t>(
            factor, static_cast<int64_t>(std::floor(static_cast<double>(width) / beta / dfactor)) * factor);
    } else if (hBar * wBar < minPixels) {
        const double beta = std::sqrt(static_cast<double>(minPixels) /
                                      (static_cast<double>(height) * static_cast<double>(width)));
        hBar = static_cast<int64_t>(std::ceil(static_cast<double>(height) * beta / dfactor)) * factor;
        wBar = static_cast<int64_t>(std::ceil(static_cast<double>(width) * beta / dfactor)) * factor;
    }
    hBarOut = static_cast<int>(hBar);
    wBarOut = static_cast<int>(wBar);
    return true;
}

size_t SelectQwen4VisionBucket(int srcH, int srcW, const std::vector<Qwen4VisionBucket>& buckets)
{
    if (buckets.size() <= 1U) {
        return 0U;
    }
    int64_t minBucketPx = std::numeric_limits<int64_t>::max();
    int64_t maxBucketPx = 0;
    for (const auto& b : buckets) {
        const int64_t px = static_cast<int64_t>(b.gridH) * static_cast<int64_t>(b.gridW) * 256LL;
        minBucketPx = std::min(minBucketPx, px);
        maxBucketPx = std::max(maxBucketPx, px);
    }
    int th = srcH;
    int tw = srcW;
    if (!SmartResizeQwen4(srcH, srcW, kQwen4SmartResizeFactor, minBucketPx, maxBucketPx, th, tw)) {
        th = std::max(1, srcH);
        tw = std::max(1, srcW);
    }
    const double targetAspect = static_cast<double>(tw) / static_cast<double>(th);
    const double targetArea = static_cast<double>(tw) * static_cast<double>(th);
    size_t bestIdx = 0U;
    double bestCost = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < buckets.size(); ++i) {
        const double bh = static_cast<double>(buckets[i].gridH);
        const double bw = static_cast<double>(buckets[i].gridW);
        const double aspectErr = std::abs(std::log((bw / bh) / targetAspect));
        const double areaErr = std::abs(std::log((bw * bh * 256.0) / targetArea));
        const double cost = 2.0 * aspectErr + 0.5 * areaErr;
        if (cost < bestCost) {
            bestCost = cost;
            bestIdx = i;
        }
    }
    return bestIdx;
}

bool ParseStrictPositiveDecimal(const std::string& s, int& out)
{
    if (s.empty()) {
        return false;
    }
    int64_t val = 0;
    for (char ch : s) {
        if (ch < '0' || ch > '9') {
            return false;
        }
        val = val * 10 + (ch - '0');
        if (val > 1024) {
            return false;
        }
    }
    if (val <= 0) {
        return false;
    }
    out = static_cast<int>(val);
    return true;
}

bool ParseSiblingBucketFilename(const std::string& filename, int& gridH, int& gridW)
{
    static constexpr const char kPrefix[] = "vision_";
    static constexpr const char kSuffix[] = ".omc";
    static constexpr size_t kPrefLen = sizeof(kPrefix) - 1;
    static constexpr size_t kSuffLen = sizeof(kSuffix) - 1;
    if (filename.size() <= kPrefLen + kSuffLen + 2U) {
        return false;
    }
    if (filename.compare(0, kPrefLen, kPrefix) != 0 ||
        filename.compare(filename.size() - kSuffLen, kSuffLen, kSuffix) != 0) {
        return false;
    }
    const std::string mid = filename.substr(kPrefLen, filename.size() - kPrefLen - kSuffLen);
    const size_t xpos = mid.find('x');
    if (xpos == std::string::npos || xpos == 0 || xpos + 1 >= mid.size() ||
        mid.find('x', xpos + 1) != std::string::npos) {
        return false;
    }
    int gh = 0;
    int gw = 0;
    if (!ParseStrictPositiveDecimal(mid.substr(0, xpos), gh) || !ParseStrictPositiveDecimal(mid.substr(xpos + 1), gw)) {
        return false;
    }
    if ((gh % 2) != 0 || (gw % 2) != 0 || ((gh * gw) % 64) != 0) {
        return false;
    }
    gridH = gh;
    gridW = gw;
    return true;
}

bool ProbeSpecificVisionMetaFile(const std::string& metaPath, int& gridH, int& gridW, uint32_t& outHiddenSize)
{
    std::string text;
    if (!ReadTextFileLimited(metaPath, 256U * 1024U, text)) {
        return false;
    }
    try {
        const json meta = json::parse(text);
        if (!meta.is_object()) {
            return false;
        }
        bool loadedGrid = false;
        if (meta.contains("grid_h") && meta["grid_h"].is_number_integer() && meta.contains("grid_w") &&
            meta["grid_w"].is_number_integer()) {
            const int gh = meta["grid_h"].get<int>();
            const int gw = meta["grid_w"].get<int>();
            if (gh > 0 && gw > 0 && (gh % 2) == 0 && (gw % 2) == 0) {
                gridH = gh;
                gridW = gw;
                loadedGrid = true;
            }
        }
        if (meta.contains("out_hidden_size") && meta["out_hidden_size"].is_number_integer()) {
            const int hs = meta["out_hidden_size"].get<int>();
            if (hs > 0) {
                outHiddenSize = static_cast<uint32_t>(hs);
            }
        } else if (meta.contains("output_shape") && meta["output_shape"].is_array() &&
                   meta["output_shape"].size() >= 2 && meta["output_shape"][1].is_number_integer()) {
            const int hs = meta["output_shape"][1].get<int>();
            if (hs > 0) {
                outHiddenSize = static_cast<uint32_t>(hs);
            }
        }
        return loadedGrid;
    } catch (const std::exception&) {
        return false;
    }
}

std::string BuildQwen4ManifestFingerprint(const std::string& visDir, const std::vector<Qwen4VisionBucket>& buckets)
{
    std::string out = "dir=" + visDir + ";";
    for (const auto& b : buckets) {
        struct stat st {};
        uint64_t sz = 0;
        int64_t mtime = 0;
        if (::stat(b.omcPath.c_str(), &st) == 0) {
            sz = static_cast<uint64_t>(st.st_size);
            mtime = static_cast<int64_t>(st.st_mtime);
        }
        out += "b=" + std::to_string(b.gridH) + "x" + std::to_string(b.gridW) + ":" + b.omcPath + ":" +
               std::to_string(sz) + ":" + std::to_string(mtime) + ":" + b.weightDir + ":" +
               std::to_string(b.outHiddenSize) + ";";
    }
    return out;
}

void DiscoverQwen4VisionBuckets(const std::string& primaryOmc, const std::string& sharedWeightDir, int primaryGridH,
                                int primaryGridW, uint32_t primaryHidden, bool primaryMetaLoaded,
                                std::vector<Qwen4VisionBucket>& bucketsOut, int& primaryIdxOut)
{
    bucketsOut.clear();
    Qwen4VisionBucket primary{};
    primary.gridH = primaryGridH;
    primary.gridW = primaryGridW;
    primary.outHiddenSize = primaryHidden;
    primary.metaLoaded = primaryMetaLoaded;
    primary.omcPath = primaryOmc;
    primary.weightDir = sharedWeightDir;
    bucketsOut.push_back(primary);

    const std::string visDir = DirNameOf(primaryOmc);
    if (!visDir.empty()) {
        DIR* dp = ::opendir(visDir.c_str());
        if (dp != nullptr) {
            while (struct dirent* ent = ::readdir(dp)) {
                const std::string fname(ent->d_name);
                int sgh = 0;
                int sgw = 0;
                if (!ParseSiblingBucketFilename(fname, sgh, sgw)) {
                    continue;
                }
                const std::string fullPath = visDir + "/" + fname;
                struct stat st {};
                if (::stat(fullPath.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
                    continue;
                }
                bool dup = false;
                for (const auto& existing : bucketsOut) {
                    if (existing.gridH == sgh && existing.gridW == sgw) {
                        dup = true;
                        break;
                    }
                }
                if (dup) {
                    continue;
                }
                Qwen4VisionBucket b{};
                b.gridH = sgh;
                b.gridW = sgw;
                b.outHiddenSize = primaryHidden;
                b.omcPath = fullPath;
                const std::string tag = std::to_string(sgh) + "x" + std::to_string(sgw);
                const std::string bucketWeight = visDir + "/weight_" + tag;
                b.weightDir = IsReadableDir(bucketWeight) ? bucketWeight : sharedWeightDir;
                int metaGh = sgh;
                int metaGw = sgw;
                if (ProbeSpecificVisionMetaFile(visDir + "/vision_" + tag + "_meta.json", metaGh, metaGw,
                                                b.outHiddenSize)) {
                    b.gridH = metaGh;
                    b.gridW = metaGw;
                }
                b.metaLoaded = true;
                bucketsOut.push_back(std::move(b));
            }
            ::closedir(dp);
        }
    }

    std::sort(bucketsOut.begin(), bucketsOut.end(), [](const Qwen4VisionBucket& a, const Qwen4VisionBucket& b) {
        const int areaA = a.gridH * a.gridW;
        const int areaB = b.gridH * b.gridW;
        if (areaA != areaB) {
            return areaA < areaB;
        }
        if (a.gridH != b.gridH) {
            return a.gridH < b.gridH;
        }
        return a.gridW < b.gridW;
    });

    primaryIdxOut = 0;
    for (size_t i = 0; i < bucketsOut.size(); ++i) {
        if (bucketsOut[i].omcPath == primaryOmc) {
            primaryIdxOut = static_cast<int>(i);
            break;
        }
    }
}

bool ReadImageFileBytesCapped(const std::string& path, size_t maxBytes, std::vector<uint8_t>& out, std::string& error)
{
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        error = "open image failed: " + path;
        return false;
    }
    const std::streamoff sz = in.tellg();
    if (sz <= 0) {
        error = "empty or unreadable image: " + path;
        return false;
    }
    if (static_cast<uint64_t>(sz) > static_cast<uint64_t>(maxBytes)) {
        error = "image exceeds 32 MiB limit: " + path;
        return false;
    }
    out.resize(static_cast<size_t>(sz));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(out.data()), sz)) {
        error = "read image failed: " + path;
        return false;
    }
    return true;
}

bool ExpandQwen4ImagePrompt(const std::string& prompt, const std::vector<uint32_t>& mergedTokensPerImage,
                            std::string& expanded, std::string& error)
{
    const std::string& marker = (prompt.find(kImageSentinel) != std::string::npos) ? kImageSentinel :
                                                                                     kQwen4SingleImageSpan;
    size_t placeholders = 0;
    for (size_t pos = 0; (pos = prompt.find(marker, pos)) != std::string::npos; pos += marker.size()) {
        ++placeholders;
    }
    if (placeholders != mergedTokensPerImage.size()) {
        error = "image placeholder count mismatch: prompt=" + std::to_string(placeholders) +
                " images=" + std::to_string(mergedTokensPerImage.size());
        return false;
    }
    size_t extraBytes = 0;
    for (uint32_t tok : mergedTokensPerImage) {
        extraBytes += 32U + static_cast<size_t>(tok) * 13U;
    }
    expanded.clear();
    expanded.reserve(prompt.size() + extraBytes);
    size_t cursor = 0;
    size_t idx = 0;
    for (;;) {
        const size_t found = prompt.find(marker, cursor);
        if (found == std::string::npos) {
            expanded.append(prompt, cursor, std::string::npos);
            break;
        }
        expanded.append(prompt, cursor, found - cursor);
        expanded += "<|vision_start|>";
        const uint32_t tok = mergedTokensPerImage[idx];
        for (uint32_t t = 0; t < tok; ++t) {
            expanded += "<|image_pad|>";
        }
        expanded += "<|vision_end|>";
        cursor = found + marker.size();
        ++idx;
    }
    return true;
}

uint16_t Qwen4ReadU16LE(const uint8_t* p)
{
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8U));
}

uint32_t Qwen4ReadU32LE(const uint8_t* p)
{
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8U) | (static_cast<uint32_t>(p[2]) << 16U) |
           (static_cast<uint32_t>(p[3]) << 24U);
}

int32_t Qwen4ReadI32LE(const uint8_t* p)
{
    const uint32_t u = Qwen4ReadU32LE(p);
    int32_t s = 0;
    std::memcpy(&s, &u, sizeof(s));
    return s;
}

bool ValidateQwen4ImageDims(int width, int height, std::string& error)
{
    if (width <= 0 || height <= 0 || width > kQwen4MaxImageDim || height > kQwen4MaxImageDim) {
        error = "invalid image dimensions";
        return false;
    }
    if (static_cast<uint64_t>(width) * static_cast<uint64_t>(height) > kQwen4MaxImagePixels) {
        error = "image pixel count exceeds 64M limit";
        return false;
    }
    return true;
}

bool DecodeQwen4PpmP6(const uint8_t* data, size_t size, Qwen4RgbRaster& out, std::string& error)
{
    if (size < 7 || data[0] != 'P' || data[1] != '6') {
        return false;
    }
    size_t pos = 2;
    auto isWs = [](uint8_t c) -> bool {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
    };
    auto readUint = [&](int& valOut) -> bool {
        while (pos < size) {
            if (isWs(data[pos])) {
                ++pos;
            } else if (data[pos] == '#') {
                while (pos < size && data[pos] != '\n') {
                    ++pos;
                }
            } else {
                break;
            }
        }
        if (pos >= size || data[pos] < '0' || data[pos] > '9') {
            return false;
        }
        uint64_t v = 0;
        while (pos < size && data[pos] >= '0' && data[pos] <= '9') {
            v = v * 10ULL + static_cast<uint64_t>(data[pos] - '0');
            if (v > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
                return false;
            }
            ++pos;
        }
        valOut = static_cast<int>(v);
        return true;
    };
    int width = 0;
    int height = 0;
    int maxval = 0;
    if (!readUint(width) || !readUint(height) || !readUint(maxval)) {
        error = "invalid PPM P6 header";
        return false;
    }
    if (!ValidateQwen4ImageDims(width, height, error)) {
        return false;
    }
    if (maxval <= 0 || maxval > 255) {
        error = "unsupported PPM P6 maxval (expected 1..255)";
        return false;
    }
    while (pos < size && data[pos] == '#') {
        while (pos < size && data[pos] != '\n') {
            ++pos;
        }
    }
    if (pos >= size || !isWs(data[pos])) {
        error = "malformed PPM P6 header separator";
        return false;
    }
    const size_t need = static_cast<size_t>(width) * static_cast<size_t>(height) * 3U;
    if (data[pos] == '\r' && pos + 1 < size && data[pos + 1] == '\n' && size - (pos + 2) == need) {
        pos += 2;
    } else {
        pos += 1;
    }
    if (size - pos < need) {
        error = "truncated PPM P6 pixel data";
        return false;
    }
    out.width = width;
    out.height = height;
    out.rgb.resize(need);
    if (maxval == 255) {
        std::memcpy(out.rgb.data(), data + pos, need);
    } else {
        for (size_t i = 0; i < need; ++i) {
            out.rgb[i] = static_cast<uint8_t>((static_cast<int>(data[pos + i]) * 255 + maxval / 2) / maxval);
        }
    }
    return true;
}

bool DecodeQwen4Bmp(const uint8_t* data, size_t size, Qwen4RgbRaster& out, std::string& error)
{
    if (size < 54 || data[0] != 'B' || data[1] != 'M') {
        return false;
    }
    const uint32_t pixelOffset = Qwen4ReadU32LE(data + 10);
    const uint32_t dibSize = Qwen4ReadU32LE(data + 14);
    if (dibSize < 40U || 14U + dibSize > size) {
        error = "unsupported or truncated BMP DIB header";
        return false;
    }
    const int32_t rawW = Qwen4ReadI32LE(data + 18);
    const int32_t rawH = Qwen4ReadI32LE(data + 22);
    const uint16_t planes = Qwen4ReadU16LE(data + 26);
    const uint16_t bpp = Qwen4ReadU16LE(data + 28);
    const uint32_t compression = Qwen4ReadU32LE(data + 30);
    if (planes != 1U || (bpp != 24U && bpp != 32U)) {
        error = "unsupported BMP format (expected uncompressed 24-bit or 32-bit)";
        return false;
    }
    if (compression != 0U && !(compression == 3U && bpp == 32U)) {
        error = "unsupported compressed BMP";
        return false;
    }
    const int64_t width64 = static_cast<int64_t>(rawW);
    const bool topDown = (rawH < 0);
    const int64_t height64 = topDown ? -static_cast<int64_t>(rawH) : static_cast<int64_t>(rawH);
    if (width64 <= 0 || height64 <= 0 || width64 > kQwen4MaxImageDim || height64 > kQwen4MaxImageDim) {
        error = "invalid BMP dimensions";
        return false;
    }
    const int width = static_cast<int>(width64);
    const int height = static_cast<int>(height64);
    if (!ValidateQwen4ImageDims(width, height, error)) {
        return false;
    }
    int rIdx = 2;
    int gIdx = 1;
    int bIdx = 0;
    if (compression == 3U && bpp == 32U) {
        const size_t maskOff = (dibSize >= 52U) ? 54U : (14U + dibSize);
        if (maskOff + 12U > size) {
            error = "truncated BMP BI_BITFIELDS masks";
            return false;
        }
        auto maskByte = [](uint32_t m) -> int {
            if (m == 0x000000FFU)
                return 0;
            if (m == 0x0000FF00U)
                return 1;
            if (m == 0x00FF0000U)
                return 2;
            if (m == 0xFF000000U)
                return 3;
            return -1;
        };
        rIdx = maskByte(Qwen4ReadU32LE(data + maskOff));
        gIdx = maskByte(Qwen4ReadU32LE(data + maskOff + 4U));
        bIdx = maskByte(Qwen4ReadU32LE(data + maskOff + 8U));
        if (rIdx < 0 || gIdx < 0 || bIdx < 0) {
            error = "unsupported BMP BI_BITFIELDS channel masks";
            return false;
        }
    }
    const uint64_t bppBytes = static_cast<uint64_t>(bpp / 8U);
    const uint64_t rowStride = (static_cast<uint64_t>(width) * bppBytes + 3ULL) & ~3ULL;
    const uint64_t totalBytes = rowStride * static_cast<uint64_t>(height);
    if (pixelOffset > size || totalBytes > static_cast<uint64_t>(size - pixelOffset)) {
        error = "truncated BMP pixel data";
        return false;
    }
    out.width = width;
    out.height = height;
    out.rgb.resize(static_cast<size_t>(width) * static_cast<size_t>(height) * 3U);
    for (int y = 0; y < height; ++y) {
        const int srcY = topDown ? y : (height - 1 - y);
        const uint8_t* srcRow = data + pixelOffset + static_cast<size_t>(srcY) * static_cast<size_t>(rowStride);
        uint8_t* dstRow = out.rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(width) * 3U;
        if (bpp == 24U) {
            for (int x = 0; x < width; ++x) {
                dstRow[x * 3 + 0] = srcRow[x * 3 + 2];
                dstRow[x * 3 + 1] = srcRow[x * 3 + 1];
                dstRow[x * 3 + 2] = srcRow[x * 3 + 0];
            }
        } else {
            for (int x = 0; x < width; ++x) {
                dstRow[x * 3 + 0] = srcRow[x * 4 + rIdx];
                dstRow[x * 3 + 1] = srcRow[x * 4 + gIdx];
                dstRow[x * 3 + 2] = srcRow[x * 4 + bIdx];
            }
        }
    }
    return true;
}

#if MODELDOCK_HAS_IMAGE_NDK
struct ImageNdkApi {
    void* sourceLib = nullptr;
    void* pixelLib = nullptr;
    decltype(&OH_ImageSourceNative_CreateFromFd) createFromFd = nullptr;
    decltype(&OH_ImageSourceNative_CreatePixelmap) createPixelmap = nullptr;
    decltype(&OH_ImageSourceNative_Release) sourceRelease = nullptr;
    decltype(&OH_DecodingOptions_Create) decodingOptionsCreate = nullptr;
    decltype(&OH_DecodingOptions_SetPixelFormat) decodingOptionsSetPixelFormat = nullptr;
    decltype(&OH_DecodingOptions_Release) decodingOptionsRelease = nullptr;
    decltype(&OH_PixelmapNative_GetImageInfo) getImageInfo = nullptr;
    decltype(&OH_PixelmapNative_ReadPixels) readPixels = nullptr;
    decltype(&OH_PixelmapNative_Release) pixelmapRelease = nullptr;
    decltype(&OH_PixelmapImageInfo_Create) imageInfoCreate = nullptr;
    decltype(&OH_PixelmapImageInfo_GetWidth) infoGetWidth = nullptr;
    decltype(&OH_PixelmapImageInfo_GetHeight) infoGetHeight = nullptr;
    decltype(&OH_PixelmapImageInfo_GetRowStride) infoGetRowStride = nullptr;
    decltype(&OH_PixelmapImageInfo_GetPixelFormat) infoGetPixelFormat = nullptr;
    decltype(&OH_PixelmapImageInfo_Release) infoRelease = nullptr;
    bool ok = false;
    std::string error;
};

template <typename Fn>
bool ResolveImageSymbol(void* first, void* second, const char* name, Fn& out)
{
    void* symbol = nullptr;
    if (first != nullptr) {
        symbol = ::dlsym(first, name);
    }
    if (symbol == nullptr && second != nullptr) {
        symbol = ::dlsym(second, name);
    }
    if (symbol == nullptr) {
        return false;
    }
    out = reinterpret_cast<Fn>(symbol);
    return true;
}

void* OpenImageLibrary(const char* const * names, size_t count)
{
    for (size_t i = 0; i < count; ++i) {
        void* handle = ::dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
        if (handle != nullptr) {
            return handle;
        }
    }
    return nullptr;
}

const ImageNdkApi& GetImageNdkApi()
{
    static const ImageNdkApi api = [] {
        static const char* const kSourceNames[] = {
            "libimage_source.so", "libimage_source.z.so", "/system/lib64/libimage_source.so",
            "/system/lib64/ndk/libimage_source.so", "/system/lib64/platformsdk/libimage_source.so"};
        static const char* const kPixelNames[] = {"libpixelmap.so", "libpixelmap.z.so", "/system/lib64/libpixelmap.so",
                                                  "/system/lib64/ndk/libpixelmap.so",
                                                  "/system/lib64/platformsdk/libpixelmap.so"};
        ImageNdkApi value;
        value.sourceLib = OpenImageLibrary(kSourceNames, sizeof(kSourceNames) / sizeof(kSourceNames[0]));
        value.pixelLib = OpenImageLibrary(kPixelNames, sizeof(kPixelNames) / sizeof(kPixelNames[0]));
        bool ok = value.sourceLib != nullptr || value.pixelLib != nullptr;
        ok = ok && ResolveImageSymbol(value.sourceLib, value.pixelLib, "OH_ImageSourceNative_CreateFromFd",
                                      value.createFromFd);
        ok = ok && ResolveImageSymbol(value.sourceLib, value.pixelLib, "OH_ImageSourceNative_CreatePixelmap",
                                      value.createPixelmap);
        ok = ok &&
             ResolveImageSymbol(value.sourceLib, value.pixelLib, "OH_ImageSourceNative_Release", value.sourceRelease);
        ok = ok && ResolveImageSymbol(value.sourceLib, value.pixelLib, "OH_DecodingOptions_Create",
                                      value.decodingOptionsCreate);
        ok = ok && ResolveImageSymbol(value.sourceLib, value.pixelLib, "OH_DecodingOptions_SetPixelFormat",
                                      value.decodingOptionsSetPixelFormat);
        ok = ok && ResolveImageSymbol(value.sourceLib, value.pixelLib, "OH_DecodingOptions_Release",
                                      value.decodingOptionsRelease);
        ok = ok &&
             ResolveImageSymbol(value.sourceLib, value.pixelLib, "OH_PixelmapNative_GetImageInfo", value.getImageInfo);
        ok = ok &&
             ResolveImageSymbol(value.sourceLib, value.pixelLib, "OH_PixelmapNative_ReadPixels", value.readPixels);
        ok = ok &&
             ResolveImageSymbol(value.sourceLib, value.pixelLib, "OH_PixelmapNative_Release", value.pixelmapRelease);
        ok = ok &&
             ResolveImageSymbol(value.sourceLib, value.pixelLib, "OH_PixelmapImageInfo_Create", value.imageInfoCreate);
        ok = ok &&
             ResolveImageSymbol(value.sourceLib, value.pixelLib, "OH_PixelmapImageInfo_GetWidth", value.infoGetWidth);
        ok = ok &&
             ResolveImageSymbol(value.sourceLib, value.pixelLib, "OH_PixelmapImageInfo_GetHeight", value.infoGetHeight);
        ok = ok && ResolveImageSymbol(value.sourceLib, value.pixelLib, "OH_PixelmapImageInfo_GetRowStride",
                                      value.infoGetRowStride);
        ok = ok && ResolveImageSymbol(value.sourceLib, value.pixelLib, "OH_PixelmapImageInfo_GetPixelFormat",
                                      value.infoGetPixelFormat);
        ok = ok &&
             ResolveImageSymbol(value.sourceLib, value.pixelLib, "OH_PixelmapImageInfo_Release", value.infoRelease);
        value.ok = ok;
        if (!ok) {
            value.error = "OHOS image decoder unavailable (libimage_source/libpixelmap)";
        }
        return value;
    }();
    return api;
}

bool ReadPixelmapRgb(const ImageNdkApi& api, OH_PixelmapNative* pixelmap, Qwen4RgbRaster& out, std::string& error)
{
    OH_Pixelmap_ImageInfo* info = nullptr;
    if (api.imageInfoCreate(&info) != IMAGE_SUCCESS || info == nullptr) {
        error = "image info create failed";
        return false;
    }
    const Image_ErrorCode infoStatus = api.getImageInfo(pixelmap, info);
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t stride = 0;
    int32_t format = 0;
    if (infoStatus == IMAGE_SUCCESS) {
        api.infoGetWidth(info, &width);
        api.infoGetHeight(info, &height);
        api.infoGetRowStride(info, &stride);
        api.infoGetPixelFormat(info, &format);
    }
    api.infoRelease(info);
    if (infoStatus != IMAGE_SUCCESS || width == 0 || height == 0) {
        error = "image info failed";
        return false;
    }
    const uint32_t bpp = format == PIXEL_FORMAT_RGB_888 ?
                             3U :
                             ((format == PIXEL_FORMAT_RGBA_8888 || format == PIXEL_FORMAT_BGRA_8888) ? 4U : 0U);
    if (bpp == 0) {
        error = "unsupported decoded pixel format: " + std::to_string(format);
        return false;
    }
    const size_t minStride = static_cast<size_t>(width) * bpp;
    const size_t rowStride = stride >= minStride ? static_cast<size_t>(stride) : minStride;
    std::vector<uint8_t> raw(rowStride * height + 64);
    size_t bufferSize = raw.size();
    const Image_ErrorCode readStatus = api.readPixels(pixelmap, raw.data(), &bufferSize);
    if (readStatus != IMAGE_SUCCESS) {
        error = "image read pixels failed: " + std::to_string(readStatus);
        return false;
    }
    out.width = static_cast<int>(width);
    out.height = static_cast<int>(height);
    out.rgb.resize(static_cast<size_t>(width) * height * kChannels);
    for (uint32_t y = 0; y < height; ++y) {
        const uint8_t* src = raw.data() + static_cast<size_t>(y) * rowStride;
        uint8_t* dst = out.rgb.data() + static_cast<size_t>(y) * width * kChannels;
        if (format == PIXEL_FORMAT_RGB_888) {
            std::memcpy(dst, src, static_cast<size_t>(width) * kChannels);
        } else if (format == PIXEL_FORMAT_BGRA_8888) {
            for (uint32_t x = 0; x < width; ++x) {
                dst[x * 3] = src[x * 4 + 2];
                dst[x * 3 + 1] = src[x * 4 + 1];
                dst[x * 3 + 2] = src[x * 4];
            }
        } else {
            for (uint32_t x = 0; x < width; ++x) {
                dst[x * 3] = src[x * 4];
                dst[x * 3 + 1] = src[x * 4 + 1];
                dst[x * 3 + 2] = src[x * 4 + 2];
            }
        }
    }
    return true;
}
#endif

bool DecodeQwen4ImageToRaster(const std::string& path, Qwen4RgbRaster& out, std::string& error)
{
    // Fast zero-dependency path for raw PPM P6 and uncompressed 24/32-bit BMP.
    {
        std::ifstream probe(path, std::ios::binary | std::ios::ate);
        if (!probe) {
            error = "open image failed: " + path;
            return false;
        }
        const std::streamoff sz = probe.tellg();
        if (sz >= 2 && static_cast<uint64_t>(sz) <= kQwen4MaxImageFileBytes) {
            uint8_t magic[2] = {0, 0};
            probe.seekg(0);
            if (probe.read(reinterpret_cast<char*>(magic), 2) &&
                ((magic[0] == 'P' && magic[1] == '6') || (magic[0] == 'B' && magic[1] == 'M'))) {
                std::vector<uint8_t> buf(static_cast<size_t>(sz));
                probe.seekg(0);
                if (!probe.read(reinterpret_cast<char*>(buf.data()), sz)) {
                    error = "read image failed: " + path;
                    return false;
                }
                return (magic[0] == 'P') ? DecodeQwen4PpmP6(buf.data(), buf.size(), out, error) :
                                           DecodeQwen4Bmp(buf.data(), buf.size(), out, error);
            }
        }
    }
#if MODELDOCK_HAS_IMAGE_NDK
    const ImageNdkApi& api = GetImageNdkApi();
    if (!api.ok) {
        error = api.error;
        return false;
    }
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        error = "open image failed: " + path;
        return false;
    }
    OH_ImageSourceNative* source = nullptr;
    Image_ErrorCode status = api.createFromFd(fd, &source);
    if (status != IMAGE_SUCCESS || source == nullptr) {
        ::close(fd);
        error = "create image source failed: " + path + " status=" + std::to_string(status);
        return false;
    }
    OH_DecodingOptions* options = nullptr;
    api.decodingOptionsCreate(&options);
    if (options != nullptr) {
        api.decodingOptionsSetPixelFormat(options, PIXEL_FORMAT_RGBA_8888);
    }
    OH_PixelmapNative* pixelmap = nullptr;
    status = api.createPixelmap(source, options, &pixelmap);
    if (options != nullptr) {
        api.decodingOptionsRelease(options);
    }
    api.sourceRelease(source);
    ::close(fd);
    if (status != IMAGE_SUCCESS || pixelmap == nullptr) {
        error = "decode image failed: " + path + " status=" + std::to_string(status);
        return false;
    }
    const bool ok = ReadPixelmapRgb(api, pixelmap, out, error);
    api.pixelmapRelease(pixelmap);
    return ok;
#else
    (void)out;
    error = "OHOS image decoder unavailable (only PPM P6 and 24/32-bit BMP supported without OHOS image headers)";
    return false;
#endif
}

void BuildImageBlock(size_t index, const ImageGeometry& geo, std::string& out)
{
    const std::string pad = "<|image_pad|>";
    out += "<image_id>" + std::to_string(index) + "</image_id><image>";
    const uint32_t thumbTokens = geo.thumbnailRows * geo.thumbnailCols;
    for (uint32_t i = 0; i < thumbTokens; ++i) {
        out += pad;
    }
    out += "</image>";
    const uint32_t tileTokens = geo.tileRows * geo.tileCols;
    for (uint32_t row = 0; row < geo.sliceRows; ++row) {
        if (row > 0) {
            out += "\n";
        }
        for (uint32_t col = 0; col < geo.sliceCols; ++col) {
            out += "<slice>";
            for (uint32_t i = 0; i < tileTokens; ++i) {
                out += pad;
            }
            out += "</slice>";
        }
    }
    out += "\n";
}

bool ExpandImagePrompt(const std::string& prompt, const std::vector<ImageGeometry>& geometries, std::string& expanded,
                       std::string& error)
{
    size_t sentinels = 0;
    for (size_t pos = 0; (pos = prompt.find(kImageSentinel, pos)) != std::string::npos; pos += kImageSentinel.size()) {
        ++sentinels;
    }
    if (sentinels != geometries.size()) {
        error = "image placeholder count mismatch: prompt=" + std::to_string(sentinels) +
                " images=" + std::to_string(geometries.size());
        return false;
    }
    expanded.clear();
    expanded.reserve(prompt.size() + geometries.size() * 2048);
    size_t cursor = 0;
    size_t index = 0;
    for (;;) {
        const size_t found = prompt.find(kImageSentinel, cursor);
        if (found == std::string::npos) {
            expanded.append(prompt, cursor, std::string::npos);
            break;
        }
        expanded.append(prompt, cursor, found - cursor);
        BuildImageBlock(index, geometries[index], expanded);
        cursor = found + kImageSentinel.size();
        ++index;
    }
    return true;
}

bool PrepareImageSet(const std::vector<std::string>& paths, PreparedImageSet& out, std::string& error)
{
    // Resolve lazily so missing platform codecs cannot prevent text inference.
    static std::string loadError;
    static const auto prepare = []() -> PrepareImages {
        void* lib = dlopen("libdockvision.so", RTLD_NOW | RTLD_LOCAL);
        auto fn = lib ? reinterpret_cast<PrepareImages>(dlsym(lib, "DockPrepareImages")) : nullptr;
        if (!fn) {
            const char* detail = dlerror();
            loadError = detail ? detail : "missing DockPrepareImages";
        }
        return fn;
    }();
    if (!prepare) {
        error = "OpenCV backend unavailable: " + loadError;
        return false;
    }
    return prepare(paths, out, error);
}

// 一个已装载模型的全部 native 状态：插入 gModels 后 executor/contextId/tokenizerType/loadMs
// 不再变更；activeRequests 与注册表读写均在 gMutex 内进行，对象本身由 shared_ptr 保活。
struct LoadedModel {
    std::string modelId;
    CANN_LMEngine_Executor* executor = nullptr;
    CANN_LMEngine_ContextId contextId = 0;
    bool hasContext = false;
    std::string tokenizerType;
    OmcBuffer prefillOmc;
    OmcBuffer decodeOmc;
    int activeRequests = 0;
    int64_t loadMs = 0;
    // 视觉塔（MiniCPM-V4.7 常驻 / Qwen4 RAM 感知临时加载）：与 Executor 同生命周期
    std::string modelFamily;
    std::string metaJson;
    std::string visionOmc;
    std::string visionWeight;
    VisionArch visionArch = VisionArch::kUnknown;
    int qwen4GridH = 24;
    int qwen4GridW = 24;
    uint32_t qwen4OutHiddenSize = kQwen4DefaultOutHiddenSize;
    bool qwen4MetaLoaded = false;
    bool qwen4Ephemeral = false;
    std::atomic<uint64_t> prefetchGeneration{0};
    std::vector<Qwen4VisionBucket> qwen4Buckets;
    int primaryVisionBucketIdx = 0;
    int activeVisionBucketIdx = -1;
    std::string visionManifestFingerprint;
    VisionFeatureCache visionCache;
    CANN_LMEngine_Vision* vision = nullptr;
    size_t visionInputBytes = 0;
    std::mutex visionMutex;

    ~LoadedModel()
    {
        visionCache.Clear();
        if (vision != nullptr) {
            CANN_LMEngine_VisionDestroy(vision);
            vision = nullptr;
        }
        // 正常卸载在 ExecutorDestroy 之后已显式 Reset；这里兜底释放 mmap，
        // 覆盖装载失败等提前返回路径。
        prefillOmc.Reset();
        decodeOmc.Reset();
    }
};

// 调用方须持有 model.visionMutex，且持续持锁直到 VisionEncode + ExecutorGenerateMultiModal 完成。
bool EnsureModelVisionLocked(LoadedModel& model, std::string& error)
{
    if (model.vision != nullptr) {
        return true;
    }
    if (model.visionOmc.empty() || model.visionWeight.empty()) {
        error = "vision artifacts not configured";
        return false;
    }
    const CANN_LMEngine_VisionArtifact artifact{model.visionOmc.c_str(), model.visionWeight.c_str()};
    CANN_LMEngine_Vision* vision = nullptr;
    CANN_LMEngine_Status status = CANN_LMEngine_VisionCreate(&artifact, &vision);
    if (status != CANN_LM_ENGINE_SUCCESS || vision == nullptr) {
        error = std::string("VisionCreate failed, status=") + std::to_string(status);
        return false;
    }
    size_t inputBytes = 0;
    status = CANN_LMEngine_VisionGetInputBytes(vision, &inputBytes);
    if (status != CANN_LM_ENGINE_SUCCESS || inputBytes == 0) {
        CANN_LMEngine_VisionDestroy(vision);
        error = std::string("VisionGetInputBytes failed, status=") + std::to_string(status);
        return false;
    }
    model.vision = vision;
    model.visionInputBytes = inputBytes;
    return true;
}

void DestroyModelVisionLocked(LoadedModel& model)
{
    if (model.vision != nullptr) {
        CANN_LMEngine_VisionDestroy(model.vision);
        model.vision = nullptr;
        model.visionInputBytes = 0;
        model.activeVisionBucketIdx = -1;
    }
}

bool EnsureModelVisionBucketLocked(LoadedModel& model, int bucketIdx, std::string& error)
{
    if (bucketIdx < 0 || static_cast<size_t>(bucketIdx) >= model.qwen4Buckets.size()) {
        error = "invalid vision bucket index";
        return false;
    }
    if (model.vision != nullptr && model.activeVisionBucketIdx == bucketIdx) {
        return true;
    }
    // Single-active-slot RAM guard: destroy previous vision handle before loading another bucket.
    DestroyModelVisionLocked(model);
    const Qwen4VisionBucket& bucket = model.qwen4Buckets[static_cast<size_t>(bucketIdx)];
    if (bucket.omcPath.empty() || bucket.weightDir.empty()) {
        error = "vision bucket artifacts not configured";
        return false;
    }
    const CANN_LMEngine_VisionArtifact artifact{bucket.omcPath.c_str(), bucket.weightDir.c_str()};
    CANN_LMEngine_Vision* vision = nullptr;
    CANN_LMEngine_Status status = CANN_LMEngine_VisionCreate(&artifact, &vision);
    if (status != CANN_LM_ENGINE_SUCCESS || vision == nullptr) {
        error = std::string("VisionCreate failed, status=") + std::to_string(status);
        return false;
    }
    size_t inputBytes = 0;
    status = CANN_LMEngine_VisionGetInputBytes(vision, &inputBytes);
    if (status != CANN_LM_ENGINE_SUCCESS || inputBytes == 0) {
        CANN_LMEngine_VisionDestroy(vision);
        error = std::string("VisionGetInputBytes failed, status=") + std::to_string(status);
        return false;
    }
    model.vision = vision;
    model.visionInputBytes = inputBytes;
    model.activeVisionBucketIdx = bucketIdx;
    return true;
}

void EnsureQwen4BucketsInitialized(LoadedModel& model)
{
    if (!model.qwen4Buckets.empty() || model.visionOmc.empty()) {
        return;
    }
    if (model.visionWeight.empty()) {
        model.visionWeight = AutoResolveVisionWeightDir(model.visionOmc);
    }
    DiscoverQwen4VisionBuckets(model.visionOmc, model.visionWeight, model.qwen4GridH, model.qwen4GridW,
                               model.qwen4OutHiddenSize, model.qwen4MetaLoaded, model.qwen4Buckets,
                               model.primaryVisionBucketIdx);
    model.visionManifestFingerprint = BuildQwen4ManifestFingerprint(DirNameOf(model.visionOmc), model.qwen4Buckets);
}

void InitModelVisionMeta(LoadedModel& model)
{
    model.visionCache.Configure(kBridgeVisionCacheDefaultEntries, kBridgeVisionCacheMaxBytes);
    if (model.visionOmc.empty()) {
        return;
    }
    if (model.visionWeight.empty()) {
        model.visionWeight = AutoResolveVisionWeightDir(model.visionOmc);
    }
    bool isQwen4Meta = false;
    model.qwen4MetaLoaded = ProbeQwen4VisionMetaFile(model.visionOmc, model.qwen4GridH, model.qwen4GridW,
                                                     model.qwen4OutHiddenSize, isQwen4Meta);
    const std::string lowerFamily = ToLowerAscii(model.modelFamily);
    const std::string lowerId = ToLowerAscii(model.modelId);
    if (lowerFamily.find("qwen4") != std::string::npos) {
        model.visionArch = VisionArch::kQwen4;
    } else if (lowerFamily.find("minicpm") != std::string::npos || lowerFamily == "v47") {
        model.visionArch = VisionArch::kMiniCpmV47;
    } else if (isQwen4Meta || DetectMetaJsonIsQwen4(model.metaJson) || lowerId.find("qwen4") != std::string::npos) {
        model.visionArch = VisionArch::kQwen4;
    } else {
        model.visionArch = VisionArch::kUnknown;
    }
    if (model.visionArch == VisionArch::kQwen4) {
        model.qwen4Ephemeral = true;
        EnsureQwen4BucketsInitialized(model);
    }
}

// 多模型注册表：key 为 ArkTS 侧传入的唯一 modelId（entry.id）。
// 所有读写都必须在 gMutex 内；装载长耗时操作本身不持锁。
std::map<std::string, std::shared_ptr<LoadedModel>> gModels;

// 引擎内 QwenTokenizer / MiniCPMTokenizer 已在 decode() 中完成 ByteLevel 还原并输出原始 UTF-8 字节；
// BPETokenizer（Gemma-4 等）已直接输出 UTF-8 字节流（含 <0xXX> 字节展开）。
// 因此仅当 tokenizerType 显式为 "ByteLevel" 时才需要在桥接层反转 GPT-2 ByteLevel 码点；
// 对所有 tokenizer，流式路径一律在 pendingUtf8 中缓冲跨 token 的不完整 UTF-8 字节序列。
bool IsByteLevelTokenizer(const std::string& tokenizerType) { return tokenizerType == "ByteLevel"; }

// ── 辅助：JS 字符串 ←→ std::string ───────────────────────────────────────────

std::string GetString(napi_env env, napi_value value)
{
    size_t len = 0;
    if (napi_get_value_string_utf8(env, value, nullptr, 0, &len) != napi_ok) {
        return std::string();
    }
    std::string out(len, '\0');
    size_t copied = 0;
    if (napi_get_value_string_utf8(env, value, out.data(), len + 1, &copied) != napi_ok) {
        return std::string();
    }
    out.resize(copied);
    return out;
}

napi_value MakeString(napi_env env, const std::string& text)
{
    napi_value out = nullptr;
    napi_create_string_utf8(env, text.c_str(), text.size(), &out);
    return out;
}

std::string OkResult() { return DumpJson(json{{"ok", true}}); }

std::string FailResult(const std::string& message)
{
    {
        std::lock_guard<std::mutex> guard(gErrorMutex);
        gLastError = message;
    }
    return DumpJson(json{{"ok", false}, {"message", message}});
}

const char* FinishReasonName(CANN_LMEngine_FinishReason reason)
{
    switch (reason) {
        case CANN_LM_ENGINE_FINISH_MAX_TOKENS:
            return "max_tokens";
        case CANN_LM_ENGINE_FINISH_STOP_TOKEN:
            return "stop_token";
        case CANN_LM_ENGINE_FINISH_STOP_STRING:
            return "stop_string";
        case CANN_LM_ENGINE_FINISH_CANCELED:
            return "canceled";
        case CANN_LM_ENGINE_FINISH_ERROR:
            return "error";
        default:
            return "unknown";
    }
}

// ── token 事件投递 ─────────────────────────────────────────────────────────

struct StreamChannel {
    napi_threadsafe_function tsfn = nullptr;
    uint64_t requestId = 0;
    // 请求所属模型：保活 LoadedModel，请求收尾时用它递减 activeRequests。
    std::shared_ptr<LoadedModel> model;
    std::string modelId;
    // 仅显式 "ByteLevel" tokenizer 需先做 GPT-2 码点→字节还原；
    // pendingUtf8 对全部 tokenizer 始终用于拼接跨 token 拆分的 UTF-8 多字节序列。
    bool byteLevel = false;
    std::string pendingUtf8;
    // 请求级取消标记（文本异步请求与多模态同步请求共用）：Cancel() 置位后立即抑制后续 token 投递。
    std::shared_ptr<std::atomic<bool>> cancelFlag;
    std::atomic<uint64_t> emittedTokens{0};
};

// ── GPT-2 ByteLevel 解码（应用侧适配，不改引擎）──────────────────────────────
// 依据 tokenizer.json 的 byte-level 约定：byte b ↦ 可见字符，映射表与 GPT-2 相同。
static const std::unordered_map<int, uint8_t>& ByteLevelReverseTable()
{
    static const std::unordered_map<int, uint8_t>* table = [] {
        auto* built = new std::unordered_map<int, uint8_t>();
        std::vector<int> bytes;
        for (int b = 33; b <= 126; b++) {
            bytes.push_back(b);
        }
        for (int b = 161; b <= 172; b++) {
            bytes.push_back(b);
        }
        for (int b = 174; b <= 255; b++) {
            bytes.push_back(b);
        }
        std::vector<int> chars = bytes;
        int extra = 0;
        for (int b = 0; b < 256; b++) {
            if (std::find(bytes.begin(), bytes.end(), b) == bytes.end()) {
                bytes.push_back(b);
                chars.push_back(256 + extra);
                extra++;
            }
        }
        for (size_t i = 0; i < bytes.size(); i++) {
            (*built)[chars[i]] = static_cast<uint8_t>(bytes[i]);
        }
        return built;
    }();
    return *table;
}

// 取 UTF-8 完整前缀长度（仅将末尾合法但尚未收齐的多字节序列留在 pending 里）
static size_t Utf8CompleteLength(const std::string& s)
{
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        size_t need = 0;
        if (c < 0x80) {
            need = 1;
        } else if (c >= 0xC2 && c <= 0xDF) {
            need = 2;
        } else if (c >= 0xE0 && c <= 0xEF) {
            need = 3;
        } else if (c >= 0xF0 && c <= 0xF4) {
            need = 4;
        } else {
            // 无效起始字节（0x80-0xC1 或 0xF5-0xFF），单字节推进避免卡住后续字符
            ++i;
            continue;
        }
        if (i + need > s.size()) {
            bool validPrefix = true;
            for (size_t k = 1; i + k < s.size(); ++k) {
                if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) {
                    validPrefix = false;
                    break;
                }
            }
            if (!validPrefix) {
                ++i;
                continue;
            }
            break;
        }
        bool validCont = true;
        for (size_t k = 1; k < need; ++k) {
            if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) {
                validCont = false;
                break;
            }
        }
        i += validCont ? need : 1;
    }
    return i;
}

// 对原始 UTF-8 字节流（Qwen / MiniCPM / BPE）做跨 token 拼接，仅释放完整 UTF-8 前缀
static std::string AssembleUtf8Stream(const std::string& piece, std::string& pending)
{
    pending.append(piece);
    const size_t complete = Utf8CompleteLength(pending);
    std::string out = pending.substr(0, complete);
    pending.erase(0, complete);
    return out;
}

// 把 token 文本还原为真实 UTF-8 文本；跨 token 的残字节留在 pending
static std::string DecodeByteLevel(const std::string& piece, std::string& pending)
{
    const auto& reverse = ByteLevelReverseTable();
    size_t i = 0;
    while (i < piece.size()) {
        const unsigned char c = static_cast<unsigned char>(piece[i]);
        size_t len = 1;
        int cp = c;
        if ((c & 0xE0) == 0xC0) {
            len = 2;
            cp = c & 0x1F;
        } else if ((c & 0xF0) == 0xE0) {
            len = 3;
            cp = c & 0x0F;
        } else if ((c & 0xF8) == 0xF0) {
            len = 4;
            cp = c & 0x07;
        }
        if (i + len > piece.size()) {
            pending.append(piece, i, std::string::npos);
            break;
        }
        for (size_t k = 1; k < len; k++) {
            cp = (cp << 6) | (static_cast<unsigned char>(piece[i + k]) & 0x3F);
        }
        const auto it = reverse.find(cp);
        if (it != reverse.end()) {
            pending.push_back(static_cast<char>(it->second));
        } else {
            pending.append(piece, i, len); // 非映射字符（如普通中文）原样保留
        }
        i += len;
    }
    const size_t complete = Utf8CompleteLength(pending);
    std::string out = pending.substr(0, complete);
    pending.erase(0, complete);
    return out;
}

struct EventPayload {
    std::string text;
};

void CallJs(napi_env env, napi_value jsCb, void* /*context*/, void* data)
{
    EventPayload* payload = static_cast<EventPayload*>(data);
    if (payload == nullptr) {
        return;
    }
    if (env != nullptr && jsCb != nullptr) {
        napi_value argv[1] = {MakeString(env, payload->text)};
        napi_value undefined = nullptr;
        napi_get_undefined(env, &undefined);
        napi_call_function(env, undefined, jsCb, 1, argv, nullptr);
    }
    delete payload;
}

void AddPromptUsage(json& event, const cann_local_lm::engine::internal::PromptUsage& counts)
{
    if (counts.available) {
        event["promptTokens"] = counts.prompt;
        event["cachedTokens"] = counts.cached;
    }
}

void Emit(StreamChannel* channel, const json& event)
{
    if (channel == nullptr || channel->tsfn == nullptr) {
        return;
    }
    napi_threadsafe_function tsfn = channel->tsfn;
    std::string text = DumpJson(event);
    napi_call_threadsafe_function(tsfn, new EventPayload{text}, napi_tsfn_blocking);
}

// 引擎 token 回调（pipeline 内部线程）：只做拷贝 + 投递，不阻塞、不回调引擎。
void OnToken(CANN_LMEngine_TokenId token, const char* text, size_t textLen, void* userData)
{
    StreamChannel* channel = static_cast<StreamChannel*>(userData);
    if (channel == nullptr) {
        return;
    }
    if (channel->cancelFlag != nullptr && channel->cancelFlag->load()) {
        return;
    }
    channel->emittedTokens.fetch_add(1, std::memory_order_relaxed);
    std::string piece(text != nullptr ? text : "", text != nullptr ? textLen : 0);
    if (channel->byteLevel) {
        piece = DecodeByteLevel(piece, channel->pendingUtf8);
    } else {
        piece = AssembleUtf8Stream(piece, channel->pendingUtf8);
    }
    if (piece.empty()) {
        return; // 多字节字符尚未凑齐，等下一个 token
    }
    json event{
        {"type", "token"},
        {"requestId", channel->requestId},
        {"modelId", channel->modelId},
        {"tokenId", static_cast<uint32_t>(token)},
        {"text", piece},
    };
    Emit(channel, event);
}

// 请求启动失败时回滚在飞计数；调用方须持有 gMutex。
void RollbackRequestCountsLocked(const std::shared_ptr<LoadedModel>& model)
{
    if (gActiveRequests > 0) {
        --gActiveRequests;
    }
    if (model != nullptr && model->activeRequests > 0) {
        --model->activeRequests;
    }
}

// 请求看护线程：等待请求结束 → 销毁请求句柄并归还 native 计数 → 投递 done/error → 释放通道。
void WatchRequest(CANN_LMEngine_Request* request, StreamChannel* channel)
{
    CANN_LMEngine_Result result{};
    cann_local_lm::engine::internal::PromptUsageScope usage;
    CANN_LMEngine_Status status = CANN_LMEngine_RequestWait(request, &result);

    const bool canceled = (status == CANN_LM_ENGINE_CANCELED) ||
                          (status == CANN_LM_ENGINE_SUCCESS &&
                           result.finish_reason == CANN_LM_ENGINE_FINISH_CANCELED) ||
                          (channel->cancelFlag != nullptr && channel->cancelFlag->load());

    // 先构造终态事件（text 需要在 ResultDestroy 前拷贝出来）
    json event{{"type", "done"}, {"requestId", channel->requestId}, {"modelId", channel->modelId}};
    if (canceled) {
        // 取消时只发射单条 done(finishReason="canceled")，不覆盖已流式输出的有效文本（由 ArkTS 侧按 canceled 语义收尾）
        event["finishReason"] = "canceled";
        const uint64_t tokCount = (status == CANN_LM_ENGINE_SUCCESS && result.token_ids_count > 0) ?
                                      static_cast<uint64_t>(result.token_ids_count) :
                                      channel->emittedTokens.load(std::memory_order_relaxed);
        event["tokens"] = tokCount;
    } else if (status == CANN_LM_ENGINE_SUCCESS) {
        std::string full(result.text != nullptr ? result.text : "");
        if (channel->byteLevel) {
            std::string pending;
            full = DecodeByteLevel(full, pending); // 丢弃末尾不完整的多字节残片，避免下游 JSON 出现非法 UTF-8
        } else {
            full.resize(Utf8CompleteLength(full));
        }
        event["text"] = full;
        event["finishReason"] = FinishReasonName(result.finish_reason);
        event["tokens"] = static_cast<uint64_t>(result.token_ids_count);
        AddPromptUsage(event, usage.counts);
    } else {
        event["type"] = "error";
        event["message"] = std::string("request failed, status=") + std::to_string(status);
    }

    CANN_LMEngine_ResultDestroy(&result);

    // 关键顺序：先摘除 gRequests 登记（阻断并发 Cancel），再销毁 request 句柄，
    // 最后才递减 activeRequests 并 Emit done/error。
    // 确保 DoUnloadModel 在看到 activeRequests == 0 销毁 executor 前，request 已彻底释放。
    {
        std::lock_guard<std::mutex> guard(gMutex);
        gRequests.erase(channel->requestId);
    }

    CANN_LMEngine_RequestDestroy(request);

    {
        std::lock_guard<std::mutex> guard(gMutex);
        if (gActiveRequests > 0) {
            --gActiveRequests;
        }
        if (channel->model != nullptr && channel->model->activeRequests > 0) {
            --channel->model->activeRequests;
        }
    }

    Emit(channel, event);
    napi_release_threadsafe_function(channel->tsfn, napi_tsfn_release);
    delete channel;
}

// ── 多模态（图文）请求：v7 只有同步 ExecutorGenerateMultiModal ──────────────
// 视觉编码 + 同步生成放到独立线程执行，事件仍经 tsfn 送回 JS 线程。
struct MediaTask {
    std::shared_ptr<LoadedModel> model;
    StreamChannel* channel = nullptr;
    std::string prompt;
    std::vector<std::string> imagePaths;
    CANN_LMEngine_SamplingParams sampling{};
    int maxTokens = 0;
    std::vector<CANN_LMEngine_TokenId> stopTokenIds;
    std::vector<std::string> stopStrings;
};

void FinishMediaRequest(StreamChannel* channel)
{
    {
        std::lock_guard<std::mutex> guard(gMutex);
        gMediaCancels.erase(channel->requestId);
        if (gActiveRequests > 0) {
            --gActiveRequests;
        }
        if (channel->model != nullptr && channel->model->activeRequests > 0) {
            --channel->model->activeRequests;
        }
    }
}

bool EncodePreparedImagesLocked(LoadedModel& model, const PreparedImageSet& prepared,
                                const std::shared_ptr<std::atomic<bool>>& cancelFlag, std::vector<uint16_t>& features,
                                std::string& error)
{
    size_t totalRows = 0;
    for (const PreparedCrop& crop : prepared.crops) {
        totalRows += crop.featureRows;
    }
    if (totalRows == 0) {
        error = "no image feature rows";
        return false;
    }
    features.assign(totalRows * kHiddenSize, 0);
    size_t offsetRows = 0;
    std::vector<uint8_t> packed;
    for (const PreparedCrop& crop : prepared.crops) {
        if (cancelFlag != nullptr && cancelFlag->load()) {
            error = "canceled";
            return false;
        }
        if (!PackImageCrop(crop.raster, model.visionInputBytes, packed)) {
            error = "pack image crop failed (input bytes mismatch)";
            return false;
        }
        const size_t elements = static_cast<size_t>(crop.featureRows) * kHiddenSize;
        const CANN_LMEngine_VisionCrop input{{packed.data(), packed.size()}, crop.featureRows};
        const CANN_LMEngine_Status status = CANN_LMEngine_VisionEncode(
            model.vision, &input, features.data() + offsetRows * kHiddenSize, elements * sizeof(uint16_t));
        if (status != CANN_LM_ENGINE_SUCCESS) {
            error = std::string("VisionEncode failed, status=") + std::to_string(status);
            return false;
        }
        offsetRows += crop.featureRows;
    }
    for (uint16_t value : features) {
        if ((value & 0x7C00U) == 0x7C00U) {
            error = "nonfinite image embedding";
            return false;
        }
    }
    return true;
}

std::vector<uint32_t> BuildImageLayout(const std::vector<ImageGeometry>& geometries)
{
    std::vector<uint32_t> layout;
    layout.reserve(geometries.size() * 6);
    for (const ImageGeometry& geo : geometries) {
        layout.push_back(geo.thumbnailRows);
        layout.push_back(geo.thumbnailCols);
        layout.push_back(geo.sliceRows);
        layout.push_back(geo.sliceCols);
        layout.push_back(geo.tileRows);
        layout.push_back(geo.tileCols);
    }
    return layout;
}

bool ExecuteMultiModalPromptLocked(const MediaTask& task, const std::string& expandedPrompt,
                                   const std::vector<uint16_t>& features, const CANN_LMEngine_Tensor& control,
                                   CANN_LMEngine_Result& result, CANN_LMEngine_Status& status, std::string& error)
{
    CANN_LMEngine_ModalityEmbedding embedding{};
    embedding.tag = CANN_LM_ENGINE_MODALITY_IMAGE;
    embedding.dtype = CANN_LM_ENGINE_EMBEDDING_FP16;
    embedding.embedding = CANN_LMEngine_Buffer{features.data(), features.size() * sizeof(uint16_t)};
    CANN_LMEngine_Prompt prompt{};
    prompt.text = expandedPrompt.c_str();
    prompt.embeddings = &embedding;
    prompt.embeddings_count = 1;
    prompt.reserved_images = nullptr;
    prompt.reserved_images_count = 0;
    prompt.graph_inputs = &control;
    prompt.graph_inputs_count = 1;
    prompt.image_keys = nullptr;
    prompt.image_keys_count = 0;
    std::vector<const char*> stopPointers;
    stopPointers.reserve(task.stopStrings.size());
    for (const std::string& stop : task.stopStrings) {
        stopPointers.push_back(stop.c_str());
    }
    CANN_LMEngine_RequestOptions options{};
    options.max_tokens = task.maxTokens;
    options.stop_token_ids = task.stopTokenIds.empty() ? nullptr : task.stopTokenIds.data();
    options.stop_token_ids_count = task.stopTokenIds.size();
    options.stop_strings = stopPointers.empty() ? nullptr : stopPointers.data();
    options.stop_strings_count = stopPointers.size();
    status = CANN_LMEngine_ExecutorGenerateMultiModal(task.model->executor, &prompt, &task.sampling, &options, &result);
    if (status != CANN_LM_ENGINE_SUCCESS) {
        if (error.empty()) {
            error = std::string("ExecutorGenerateMultiModal failed, status=") + std::to_string(status);
        }
        return false;
    }
    return true;
}

bool ReadQwen4RawImageFiles(const std::vector<std::string>& imagePaths,
                            const std::shared_ptr<std::atomic<bool>>& cancelFlag,
                            std::vector<std::vector<uint8_t>>& rawFiles, CANN_LMEngine_Status& status,
                            std::string& error)
{
    rawFiles.clear();
    rawFiles.reserve(imagePaths.size());
    for (const std::string& path : imagePaths) {
        if (cancelFlag != nullptr && cancelFlag->load()) {
            status = CANN_LM_ENGINE_CANCELED;
            error = "canceled";
            return false;
        }
        std::vector<uint8_t> raw;
        if (!ReadImageFileBytesCapped(path, kQwen4MaxImageFileBytes, raw, error)) {
            return false;
        }
        rawFiles.push_back(std::move(raw));
    }
    return true;
}

struct Qwen4MissedImage {
    size_t slotIdx = 0;
    size_t bucketIdx = 0;
    Qwen4RgbRaster rgb;
};

struct Qwen4CallStatus {
    CANN_LMEngine_Status* status = nullptr;
    std::string* error = nullptr;
};

struct Qwen4EphemeralGuard {
    LoadedModel* m;
    bool destroyOnExit;

    Qwen4EphemeralGuard(LoadedModel* model, bool destroy) : m(model), destroyOnExit(destroy) {}
    Qwen4EphemeralGuard(const Qwen4EphemeralGuard&) = delete;
    Qwen4EphemeralGuard& operator=(const Qwen4EphemeralGuard&) = delete;
    Qwen4EphemeralGuard(Qwen4EphemeralGuard&&) = delete;
    Qwen4EphemeralGuard& operator=(Qwen4EphemeralGuard&&) = delete;
    ~Qwen4EphemeralGuard()
    {
        if (destroyOnExit && m != nullptr) {
            DestroyModelVisionLocked(*m);
        }
    }
};

bool CheckQwen4Canceled(const std::shared_ptr<std::atomic<bool>>& cancelFlag, Qwen4CallStatus out)
{
    if (cancelFlag != nullptr && cancelFlag->load()) {
        *out.status = CANN_LM_ENGINE_CANCELED;
        *out.error = "canceled";
        return true;
    }
    return false;
}

bool DecodeQwen4RawBytes(const std::vector<uint8_t>& raw, const std::string& path, Qwen4RgbRaster& rgb,
                         std::string& error)
{
    if (raw.size() >= 2 && raw[0] == 'P' && raw[1] == '6') {
        return DecodeQwen4PpmP6(raw.data(), raw.size(), rgb, error);
    }
    if (raw.size() >= 2 && raw[0] == 'B' && raw[1] == 'M') {
        return DecodeQwen4Bmp(raw.data(), raw.size(), rgb, error);
    }
    return DecodeQwen4ImageToRaster(path, rgb, error);
}

struct Qwen4ProbeOut {
    std::vector<CachedVisionFeature>* slotResults = nullptr;
    std::vector<Sha256Digest>* slotKeys = nullptr;
    std::vector<Qwen4MissedImage>* misses = nullptr;
};

struct Qwen4GridSpec {
    int gridH = 0;
    int gridW = 0;
    uint32_t outHidden = 0;
};

bool ProbeQwen4VisionCache(MediaTask& task, const std::vector<std::vector<uint8_t>>& rawFiles,
                           const std::shared_ptr<std::atomic<bool>>& cancelFlag, Qwen4ProbeOut probeOut,
                           Qwen4CallStatus out)
{
    LoadedModel& model = *task.model;
    const uint32_t outHidden = model.qwen4OutHiddenSize > 0 ? model.qwen4OutHiddenSize : kQwen4DefaultOutHiddenSize;
    const size_t numImages = rawFiles.size();
    probeOut.slotResults->resize(numImages);
    probeOut.slotKeys->resize(numImages);

    for (size_t i = 0; i < numImages; ++i) {
        if (CheckQwen4Canceled(cancelFlag, out)) {
            return false;
        }
        (*probeOut.slotKeys)[i] = ComputeVisionCacheKey(rawFiles[i].data(), rawFiles[i].size(),
                                                        model.visionManifestFingerprint, outHidden);
        if (model.visionCache.Get((*probeOut.slotKeys)[i], &(*probeOut.slotResults)[i])) {
            continue;
        }
        Qwen4RgbRaster rgb{};
        if (!DecodeQwen4RawBytes(rawFiles[i], task.imagePaths[i], rgb, *out.error)) {
            return false;
        }
        const size_t bIdx = SelectQwen4VisionBucket(rgb.height, rgb.width, model.qwen4Buckets);
        probeOut.misses->push_back(Qwen4MissedImage{i, bIdx, std::move(rgb)});
    }
    return true;
}

bool EncodeQwen4SingleMiss(LoadedModel& model, const Qwen4MissedImage& miss, const Qwen4GridSpec& spec,
                           CachedVisionFeature& feat, std::string& error)
{
    std::vector<uint8_t> packed;
    if (!PackQwen4ImagePatches(miss.rgb, spec.gridH, spec.gridW, model.visionInputBytes, packed)) {
        error = "pack Qwen4 image patches failed (input bytes mismatch)";
        return false;
    }
    const uint32_t mergedTokens = static_cast<uint32_t>((spec.gridH / 2) * (spec.gridW / 2));
    const size_t elemsPerImg = static_cast<size_t>(mergedTokens) * static_cast<size_t>(spec.outHidden);
    const size_t outputCapacity = elemsPerImg * sizeof(uint16_t);
    feat.gridH = spec.gridH;
    feat.gridW = spec.gridW;
    feat.features.resize(elemsPerImg);
    const CANN_LMEngine_VisionCrop input{{packed.data(), packed.size()}, mergedTokens};
    const CANN_LMEngine_Status encStatus = CANN_LMEngine_VisionEncode(model.vision, &input, feat.features.data(),
                                                                      outputCapacity);
    if (encStatus != CANN_LM_ENGINE_SUCCESS) {
        error = std::string("VisionEncode failed, status=") + std::to_string(encStatus);
        return false;
    }
    for (uint16_t val : feat.features) {
        if ((val & 0x7C00U) == 0x7C00U) {
            error = "nonfinite Qwen4 image embedding";
            return false;
        }
    }
    return true;
}

struct Qwen4EncodeBatchArgs {
    LoadedModel* model = nullptr;
    const std::vector<Qwen4MissedImage>* misses = nullptr;
    const std::vector<Sha256Digest>* slotKeys = nullptr;
    std::vector<CachedVisionFeature>* slotResults = nullptr;
    const std::shared_ptr<std::atomic<bool>>* cancelFlag = nullptr;
    Qwen4CallStatus out{};
};

bool EncodeQwen4BucketRangeLocked(const Qwen4EncodeBatchArgs& args, size_t mPos, size_t mEnd)
{
    LoadedModel& model = *args.model;
    const size_t bIdx = (*args.misses)[mPos].bucketIdx;
    if (!EnsureModelVisionBucketLocked(model, static_cast<int>(bIdx), *args.out.error)) {
        return false;
    }
    Qwen4VisionBucket& bucket = model.qwen4Buckets[bIdx];
    int gridH = bucket.gridH;
    int gridW = bucket.gridW;
    if (!ResolveQwen4GridFromBytes(model.visionInputBytes, bucket.metaLoaded, gridH, gridW, *args.out.error)) {
        return false;
    }
    bucket.gridH = gridH;
    bucket.gridW = gridW;
    if (static_cast<int>(bIdx) == model.primaryVisionBucketIdx) {
        model.qwen4GridH = gridH;
        model.qwen4GridW = gridW;
    }
    const uint32_t outHidden = model.qwen4OutHiddenSize > 0 ? model.qwen4OutHiddenSize : kQwen4DefaultOutHiddenSize;
    const uint32_t bucketHidden = bucket.outHiddenSize > 0 ? bucket.outHiddenSize : outHidden;

    const Qwen4GridSpec spec{gridH, gridW, bucketHidden};
    for (size_t mi = mPos; mi < mEnd; ++mi) {
        if (CheckQwen4Canceled(*args.cancelFlag, args.out)) {
            return false;
        }
        CachedVisionFeature feat{};
        if (!EncodeQwen4SingleMiss(model, (*args.misses)[mi], spec, feat, *args.out.error)) {
            return false;
        }
        const size_t slotIdx = (*args.misses)[mi].slotIdx;
        (*args.slotResults)[slotIdx] = feat;
        model.visionCache.Put((*args.slotKeys)[slotIdx], std::move(feat));
    }
    return true;
}

bool EncodeQwen4MissesLocked(const Qwen4EncodeBatchArgs& args, bool ephemeral)
{
    Qwen4EphemeralGuard guard(args.model, ephemeral);
    const auto& misses = *args.misses;
    size_t mPos = 0;
    while (mPos < misses.size()) {
        const size_t bIdx = misses[mPos].bucketIdx;
        size_t mEnd = mPos + 1;
        while (mEnd < misses.size() && misses[mEnd].bucketIdx == bIdx) {
            ++mEnd;
        }
        if (!EncodeQwen4BucketRangeLocked(args, mPos, mEnd)) {
            return false;
        }
        mPos = mEnd;
    }
    return true;
}

bool PrepareQwen4FeaturesLocked(MediaTask& task, const std::vector<std::vector<uint8_t>>& rawFiles,
                                const std::shared_ptr<std::atomic<bool>>& cancelFlag,
                                std::vector<CachedVisionFeature>& slotResults, Qwen4CallStatus out)
{
    LoadedModel& model = *task.model;
    EnsureQwen4BucketsInitialized(model);
    if (model.qwen4Buckets.empty()) {
        *out.error = "Qwen4 vision artifacts not configured";
        return false;
    }
    const double availMiB = ReadMemAvailableMiB();
    const bool ephemeral = model.qwen4Ephemeral || (availMiB > 0.0 && availMiB < kQwen4EphemeralThresholdMiB);
    std::vector<Sha256Digest> slotKeys;
    std::vector<Qwen4MissedImage> misses;
    const Qwen4ProbeOut probeOut{&slotResults, &slotKeys, &misses};
    if (!ProbeQwen4VisionCache(task, rawFiles, cancelFlag, probeOut, out)) {
        return false;
    }
    if (!misses.empty()) {
        std::stable_sort(misses.begin(), misses.end(), [](const Qwen4MissedImage& a, const Qwen4MissedImage& b) {
            return a.bucketIdx < b.bucketIdx;
        });
        const Qwen4EncodeBatchArgs batchArgs{&model, &misses, &slotKeys, &slotResults, &cancelFlag, out};
        if (!EncodeQwen4MissesLocked(batchArgs, ephemeral)) {
            return false;
        }
    } else if (ephemeral && model.vision != nullptr) {
        DestroyModelVisionLocked(model);
    }
    return !CheckQwen4Canceled(cancelFlag, out);
}

bool RunQwen4MultiModalCallLocked(MediaTask& task, const std::vector<std::vector<uint8_t>>& rawFiles,
                                  const std::shared_ptr<std::atomic<bool>>& cancelFlag, CANN_LMEngine_Result& result,
                                  Qwen4CallStatus out)
{
    CANN_LMEngine_Status& status = *out.status;
    std::string& error = *out.error;
    std::vector<CachedVisionFeature> slotResults;
    if (!PrepareQwen4FeaturesLocked(task, rawFiles, cancelFlag, slotResults, out)) {
        return false;
    }
    const size_t numImages = slotResults.size();
    // 3. Assemble concatenated features, per-image mrope_grid_thw, and per-image prompt spans in message order.
    size_t totalElems = 0;
    std::vector<uint32_t> mergedTokensPerImage;
    mergedTokensPerImage.reserve(numImages);
    std::vector<int32_t> gridThw;
    gridThw.reserve(numImages * 3U);
    for (size_t i = 0; i < numImages; ++i) {
        const auto& sr = slotResults[i];
        totalElems += sr.features.size();
        mergedTokensPerImage.push_back(static_cast<uint32_t>((sr.gridH / 2) * (sr.gridW / 2)));
        gridThw.push_back(1);
        gridThw.push_back(sr.gridH);
        gridThw.push_back(sr.gridW);
    }
    std::vector<uint16_t> features;
    features.reserve(totalElems);
    for (size_t i = 0; i < numImages; ++i) {
        features.insert(features.end(), slotResults[i].features.begin(), slotResults[i].features.end());
    }

    std::string expandedPrompt;
    if (!ExpandQwen4ImagePrompt(task.prompt, mergedTokensPerImage, expandedPrompt, error)) {
        return false;
    }

    int32_t dimensions[2] = {static_cast<int32_t>(numImages), 3};
    CANN_LMEngine_Tensor control{};
    control.name = "mrope_grid_thw";
    control.dtype = CANN_LM_ENGINE_TENSOR_INT32;
    control.dimensions = dimensions;
    control.rank = 2;
    control.data = CANN_LMEngine_Buffer{gridThw.data(), gridThw.size() * sizeof(int32_t)};
    return ExecuteMultiModalPromptLocked(task, expandedPrompt, features, control, result, status, error);
}

bool RunMiniCpmPreparedLocked(MediaTask& task, const PreparedImageSet& prepared, const std::string& expandedPrompt,
                              const std::shared_ptr<std::atomic<bool>>& cancelFlag, CANN_LMEngine_Result& result,
                              CANN_LMEngine_Status& status, std::string& error)
{
    if (!EnsureModelVisionLocked(*task.model, error)) {
        return false;
    }
    std::vector<uint16_t> features;
    if (!EncodePreparedImagesLocked(*task.model, prepared, cancelFlag, features, error)) {
        if (cancelFlag != nullptr && cancelFlag->load()) {
            status = CANN_LM_ENGINE_CANCELED;
        }
        return false;
    }
    if (cancelFlag != nullptr && cancelFlag->load()) {
        status = CANN_LM_ENGINE_CANCELED;
        error = "canceled";
        return false;
    }
    const std::vector<uint32_t> layout = BuildImageLayout(prepared.geometries);
    int32_t dimensions[2] = {static_cast<int32_t>(prepared.geometries.size()), 6};
    CANN_LMEngine_Tensor control{};
    control.name = "image_layout";
    control.dtype = CANN_LM_ENGINE_TENSOR_UINT32;
    control.dimensions = dimensions;
    control.rank = 2;
    control.data = CANN_LMEngine_Buffer{layout.data(), layout.size() * sizeof(uint32_t)};
    return ExecuteMultiModalPromptLocked(task, expandedPrompt, features, control, result, status, error);
}

bool RunMultiModalCall(MediaTask& task, CANN_LMEngine_Result& result, CANN_LMEngine_Status& status, std::string& error)
{
    const auto& cancelFlag = task.channel != nullptr ? task.channel->cancelFlag : std::shared_ptr<std::atomic<bool>>();
    if (!task.model || task.model->executor == nullptr) {
        error = "model executor unavailable";
        return false;
    }
    if (cancelFlag != nullptr && cancelFlag->load()) {
        status = CANN_LM_ENGINE_CANCELED;
        error = "canceled";
        return false;
    }
    if (task.imagePaths.empty()) {
        error = "no image paths provided";
        return false;
    }

    // MiniCPM-V4.7 走上游 OpenCV 预处理（libdockvision.so）且不持 visionMutex 解码。
    if (task.model->visionArch == VisionArch::kMiniCpmV47) {
        PreparedImageSet prepared;
        if (!PrepareImageSet(task.imagePaths, prepared, error)) {
            return false;
        }
        std::string expandedPrompt;
        if (!ExpandImagePrompt(task.prompt, prepared.geometries, expandedPrompt, error)) {
            return false;
        }
        // 严格遵守 c_api.h 串行化要求：全程持 visionMutex 覆盖 VisionCreate / VisionEncode /
        // ExecutorGenerateMultiModal。
        std::lock_guard<std::mutex> visionGuard(task.model->visionMutex);
        if (cancelFlag != nullptr && cancelFlag->load()) {
            status = CANN_LM_ENGINE_CANCELED;
            error = "canceled";
            return false;
        }
        return RunMiniCpmPreparedLocked(task, prepared, expandedPrompt, cancelFlag, result, status, error);
    }

    // Qwen4：先读原始文件字节，进入锁内先查 SHA-256 LRU 缓存（全命中直接 0 ms 跳过解码与 ViT）。
    if (task.model->visionArch == VisionArch::kQwen4) {
        std::vector<std::vector<uint8_t>> rawFiles;
        if (!ReadQwen4RawImageFiles(task.imagePaths, cancelFlag, rawFiles, status, error)) {
            return false;
        }
        std::lock_guard<std::mutex> visionGuard(task.model->visionMutex);
        if (cancelFlag != nullptr && cancelFlag->load()) {
            status = CANN_LM_ENGINE_CANCELED;
            error = "canceled";
            return false;
        }
        return RunQwen4MultiModalCallLocked(task, rawFiles, cancelFlag, result, Qwen4CallStatus{&status, &error});
    }

    // 未知视觉架构：先探测 VisionGetInputBytes，再自动分派 Qwen4 或 MiniCPM-V4.7。
    std::lock_guard<std::mutex> visionGuard(task.model->visionMutex);
    if (cancelFlag != nullptr && cancelFlag->load()) {
        status = CANN_LM_ENGINE_CANCELED;
        error = "canceled";
        return false;
    }
    if (!EnsureModelVisionLocked(*task.model, error)) {
        return false;
    }
    if (IsQwen4VisionInputBytes(task.model->visionInputBytes)) {
        task.model->visionArch = VisionArch::kQwen4;
        task.model->qwen4Ephemeral = true;
        EnsureQwen4BucketsInitialized(*task.model);
        task.model->activeVisionBucketIdx = task.model->primaryVisionBucketIdx;
        std::vector<std::vector<uint8_t>> rawFiles;
        if (!ReadQwen4RawImageFiles(task.imagePaths, cancelFlag, rawFiles, status, error)) {
            if (task.model->qwen4Ephemeral) {
                DestroyModelVisionLocked(*task.model);
            }
            return false;
        }
        return RunQwen4MultiModalCallLocked(task, rawFiles, cancelFlag, result, Qwen4CallStatus{&status, &error});
    }
    task.model->visionArch = VisionArch::kMiniCpmV47;
    PreparedImageSet prepared;
    if (!PrepareImageSet(task.imagePaths, prepared, error)) {
        return false;
    }
    std::string expandedPrompt;
    if (!ExpandImagePrompt(task.prompt, prepared.geometries, expandedPrompt, error)) {
        return false;
    }
    return RunMiniCpmPreparedLocked(task, prepared, expandedPrompt, cancelFlag, result, status, error);
}

void RunMediaRequest(MediaTask task)
{
    StreamChannel* channel = task.channel;
    CANN_LMEngine_Result result{};
    CANN_LMEngine_Status status = CANN_LM_ENGINE_FAILURE;
    std::string error;
    cann_local_lm::engine::internal::PromptUsageScope usage;
    const bool ok = RunMultiModalCall(task, result, status, error);
    const bool canceled = (channel->cancelFlag != nullptr && channel->cancelFlag->load()) ||
                          (status == CANN_LM_ENGINE_CANCELED) ||
                          (ok && result.finish_reason == CANN_LM_ENGINE_FINISH_CANCELED);
    std::string fullText = (!canceled && ok && result.text != nullptr) ? std::string(result.text) : std::string();
    fullText.resize(Utf8CompleteLength(fullText));
    const uint64_t tokens = (!canceled && ok) ? static_cast<uint64_t>(result.token_ids_count) : 0;
    const std::string finishReason = canceled ? std::string("canceled") :
                                                (ok ? std::string(FinishReasonName(result.finish_reason)) :
                                                      std::string("error"));
    CANN_LMEngine_ResultDestroy(&result);
    // 先归还计数并摘除取消标记，再投递终态事件：JS 收到 done/error 后可立即 unload/续发。
    FinishMediaRequest(channel);
    if (canceled) {
        // 取消时抑制剩余文本输出，仅发射单条 done(finishReason="canceled")
        json doneEvent{{"type", "done"},
                       {"requestId", channel->requestId},
                       {"modelId", channel->modelId},
                       {"finishReason", "canceled"},
                       {"tokens", 0}};
        Emit(channel, doneEvent);
    } else if (!ok) {
        json event{{"type", "error"},
                   {"requestId", channel->requestId},
                   {"modelId", channel->modelId},
                   {"message", error.empty() ? std::string("multimodal request failed") : error}};
        Emit(channel, event);
    } else {
        if (!fullText.empty()) {
            json tokenEvent{{"type", "token"},
                            {"requestId", channel->requestId},
                            {"modelId", channel->modelId},
                            {"text", fullText}};
            Emit(channel, tokenEvent);
        }
        json doneEvent{{"type", "done"},   {"requestId", channel->requestId}, {"modelId", channel->modelId},
                       {"text", fullText}, {"finishReason", finishReason},    {"tokens", tokens}};
        AddPromptUsage(doneEvent, usage.counts);
        Emit(channel, doneEvent);
    }
    napi_release_threadsafe_function(channel->tsfn, napi_tsfn_release);
    delete channel;
}

// ── NAPI 方法 ─────────────────────────────────────────────────────────────

// ── 装载 / 卸载：核心实现 ─────────────────────────────────────────────────
//
// 硬性约束：
//   1. ExecutorCreate / ExecutorDestroy 是长耗时同步调用（NPU 构图、权重加载、
//      显存释放，实测可达数十秒），绝不能跑在 ArkTS 主线程上——主线程被占住时
//      画面不刷新、点击无响应，用户只会看到「卡死」。对外提供异步版
//      （loadModelAsync / unloadModelAsync），在专用引擎线程执行；
//   2. 长耗时期间不持 gMutex：status() / generate() 必须随时可返回，
//      否则 UI 的进度轮询自己也会被阻塞；
//   3. 同一时刻只允许一个装载/卸载（gOpBusy），但可与已加载模型的推理并行；
//   4. 装载/卸载固定在同一线程执行，规避底层 NN/ACL 上下文可能的线程亲和问题。

void SetPhase(EnginePhase phase) { gOpPhase.store(static_cast<int>(phase)); }

bool BeginOp(EngineOp op)
{
    bool expected = false;
    if (!gOpBusy.compare_exchange_strong(expected, true)) {
        return false;
    }
    gOpKind.store(static_cast<int>(op));
    gOpPhase.store(static_cast<int>(EnginePhase::kIdle));
    gOpStartedMs.store(NowMs());
    return true;
}

// 设置当前 load/unload 操作的目标 modelId（工作线程开始执行 op 时调用）
void SetOpModelId(const std::string& modelId)
{
    std::lock_guard<std::mutex> guard(gMutex);
    gOpModelId = modelId;
}

std::string EndOp(std::string result)
{
    {
        std::lock_guard<std::mutex> guard(gMutex);
        gOpModelId.clear();
    }
    gOpKind.store(static_cast<int>(EngineOp::kNone));
    gOpPhase.store(static_cast<int>(EnginePhase::kIdle));
    gOpStartedMs.store(0);
    gOpBusy.store(false);
    return result;
}

std::string OpBusyResult() { return FailResult("引擎正在装载/卸载中，请稍候"); }

// load(configJson) 的核心实现：返回
//   {"ok":true,"modelId":...,...耗时} | {"ok":false,"message":...}
// config: { modelId, prefillOmc, decodeOmc, prefillWeight, decodeWeight, metaJson,
//           tokenizerType, tokenizerPath, sharedWeight, ...spec* }
struct ParsedLoadConfig {
    std::string modelId;
    std::string prefillOmc;
    std::string decodeOmc;
    std::string prefillWeight;
    std::string decodeWeight;
    std::string metaJson;
    std::string tokenizerType;
    std::string tokenizerPath;
    std::string modelFamily;
    std::string visionOmc;
    std::string visionWeight;
    bool sharedWeight = false;
    int defaultChunkSize = 0;
    int maxBatchSizeOverride = 0;
    int offloadSlots = 0;
};

bool ParseLoadConfigOrFail(const std::string& cfgText, ParsedLoadConfig& out, std::string& errorResult)
{
    try {
        const json cfg = json::parse(cfgText);
        if (!cfg.is_object()) {
            errorResult = FailResult("config json parse error: expected object");
            return false;
        }
        std::string fieldErr;
        if (!GetJsonString(cfg, "modelId", "", &out.modelId, &fieldErr)) {
            errorResult = FailResult("load(): " + fieldErr);
            return false;
        }
        if (out.modelId.empty()) {
            errorResult = FailResult("load(): missing modelId");
            return false;
        }
        if (!GetJsonString(cfg, "prefillOmc", "", &out.prefillOmc, &fieldErr) ||
            !GetJsonString(cfg, "decodeOmc", "", &out.decodeOmc, &fieldErr) ||
            !GetJsonString(cfg, "prefillWeight", "", &out.prefillWeight, &fieldErr) ||
            !GetJsonString(cfg, "decodeWeight", "", &out.decodeWeight, &fieldErr) ||
            !GetJsonString(cfg, "metaJson", "", &out.metaJson, &fieldErr) ||
            !GetJsonString(cfg, "tokenizerType", "", &out.tokenizerType, &fieldErr) ||
            !GetJsonString(cfg, "tokenizerPath", "", &out.tokenizerPath, &fieldErr) ||
            !GetJsonString(cfg, "modelFamily", "", &out.modelFamily, &fieldErr) ||
            !GetJsonString(cfg, "visionOmc", "", &out.visionOmc, &fieldErr) ||
            !GetJsonString(cfg, "visionWeight", "", &out.visionWeight, &fieldErr) ||
            !GetJsonBool(cfg, "sharedWeight", false, &out.sharedWeight, &fieldErr) ||
            !GetJsonInt(cfg, "defaultChunkSize", 0, &out.defaultChunkSize, &fieldErr) ||
            !GetJsonInt(cfg, "maxBatchSizeOverride", 0, &out.maxBatchSizeOverride, &fieldErr) ||
            !GetJsonInt(cfg, "offloadSlots", 0, &out.offloadSlots, &fieldErr)) {
            errorResult = FailResult("load(): " + fieldErr);
            return false;
        }
        if (out.modelFamily.empty() && cfg.contains("model_family")) {
            if (!GetJsonString(cfg, "model_family", "", &out.modelFamily, &fieldErr)) {
                errorResult = FailResult("load(): " + fieldErr);
                return false;
            }
        }
        return true;
    } catch (const std::exception& e) {
        errorResult = FailResult(std::string("config json parse error: ") + e.what());
        return false;
    }
}

void MapModelOmcBuffers(const ParsedLoadConfig& parsed, LoadedModel& model, CANN_LMEngine_ModelArtifact& artifact)
{
    const bool decodeIsVerify = IsVerifyOmcPath(parsed.decodeOmc);
    const bool hasDecode = !decodeIsVerify && !parsed.decodeOmc.empty();
    const bool prefillBuffered = !parsed.prefillOmc.empty() && model.prefillOmc.Load(parsed.prefillOmc);
    const bool decodeSharesPrefill = !hasDecode || parsed.decodeOmc == parsed.prefillOmc;
    const bool decodeBuffered = !decodeSharesPrefill && hasDecode && model.decodeOmc.Load(parsed.decodeOmc);
    artifact.prefill_omc_path = parsed.prefillOmc.empty() ? nullptr : parsed.prefillOmc.c_str();
    if (prefillBuffered) {
        artifact.prefill_omc_buf.data = model.prefillOmc.data;
        artifact.prefill_omc_buf.size = model.prefillOmc.size;
    }
    if (hasDecode && (decodeSharesPrefill ? prefillBuffered : decodeBuffered)) {
        const OmcBuffer& decodeBuf = decodeSharesPrefill ? model.prefillOmc : model.decodeOmc;
        artifact.decode_omc_buf.data = decodeBuf.data;
        artifact.decode_omc_buf.size = decodeBuf.size;
    }
    // 直接指向调用方持有的 parsed.decodeOmc，避免三目运算符构造局部临时 std::string 导致 UAF
    artifact.decode_omc_path = (decodeIsVerify || parsed.decodeOmc.empty()) ? nullptr : parsed.decodeOmc.c_str();
    artifact.prefill_weight = parsed.prefillWeight.empty() ? nullptr : parsed.prefillWeight.c_str();
    artifact.decode_weight = parsed.decodeWeight.empty() ? nullptr : parsed.decodeWeight.c_str();
    artifact.meta_json_path = parsed.metaJson.empty() ? nullptr : parsed.metaJson.c_str();
    artifact.isEnableSharedWeight = parsed.sharedWeight;
}

struct ContextInitResult {
    int64_t executorMs = 0;
    int64_t contextMs = 0;
    std::string errorResult;
};

bool CreateAndInitContext(const CANN_LMEngine_ModelArtifact& artifact, const ParsedLoadConfig& parsed,
                          LoadedModel& model, ContextInitResult& initResult)
{
    CANN_LMEngine_EngineOptions options{};
    options.default_chunk_size = parsed.defaultChunkSize;
    options.max_batch_size_override = parsed.maxBatchSizeOverride;
    options.tokenizer_type = parsed.tokenizerType.empty() ? nullptr : parsed.tokenizerType.c_str();
    options.tokenizer_path = parsed.tokenizerPath.empty() ? nullptr : parsed.tokenizerPath.c_str();
    SetPhase(EnginePhase::kExecutor);
    const int64_t executorStarted = NowMs();
    CANN_LMEngine_Executor* executor = nullptr;
    CANN_LMEngine_Status status = CANN_LM_ENGINE_FAILURE;
    {
        ScopedQwen4RuntimeEnv envGuard(parsed.prefillOmc, parsed.offloadSlots);
        status = CANN_LMEngine_ExecutorCreate(&artifact, &options, &executor);
    }
    initResult.executorMs = NowMs() - executorStarted;
    if (status != CANN_LM_ENGINE_SUCCESS || executor == nullptr) {
        model.prefillOmc.Reset();
        model.decodeOmc.Reset();
        initResult.errorResult = FailResult(std::string("ExecutorCreate failed, status=") + std::to_string(status));
        return false;
    }
    SetPhase(EnginePhase::kContext);
    const int64_t contextStarted = NowMs();
    CANN_LMEngine_ContextId contextId = 0;
    status = CANN_LMEngine_ContextCreate(executor, &contextId);
    if (status != CANN_LM_ENGINE_SUCCESS) {
        CANN_LMEngine_ExecutorDestroy(executor);
        model.prefillOmc.Reset();
        model.decodeOmc.Reset();
        initResult.errorResult = FailResult(std::string("ContextCreate failed, status=") + std::to_string(status));
        return false;
    }
    status = CANN_LMEngine_ExecutorSetContext(executor, contextId);
    if (status != CANN_LM_ENGINE_SUCCESS) {
        CANN_LMEngine_ContextDestroy(executor, contextId);
        CANN_LMEngine_ExecutorDestroy(executor);
        model.prefillOmc.Reset();
        model.decodeOmc.Reset();
        initResult.errorResult = FailResult(std::string("ExecutorSetContext failed, status=") + std::to_string(status));
        return false;
    }
    initResult.contextMs = NowMs() - contextStarted;
    model.executor = executor;
    model.contextId = contextId;
    model.hasContext = true;
    return true;
}

bool IsModelLoaded(const std::string& modelId)
{
    std::lock_guard<std::mutex> guard(gMutex);
    return gModels.find(modelId) != gModels.end();
}

bool RegisterLoadedModelOrFail(const std::string& modelId, const std::shared_ptr<LoadedModel>& model,
                               std::string& errorResult)
{
    std::lock_guard<std::mutex> guard(gMutex);
    if (gModels.find(modelId) == gModels.end()) {
        gModels[modelId] = model;
        return true;
    }
    CANN_LMEngine_ContextDestroy(model->executor, model->contextId);
    CANN_LMEngine_ExecutorDestroy(model->executor);
    model->executor = nullptr;
    model->hasContext = false;
    model->prefillOmc.Reset();
    model->decodeOmc.Reset();
    errorResult = FailResult("model already loaded: " + modelId);
    return false;
}

std::string DoLoadModel(const std::string& cfgText)
{
    const int64_t startedMs = NowMs();
    ParsedLoadConfig parsed;
    std::string errorResult;
    if (!ParseLoadConfigOrFail(cfgText, parsed, errorResult)) {
        return errorResult;
    }
    if (IsModelLoaded(parsed.modelId)) {
        return FailResult("model already loaded: " + parsed.modelId);
    }
    auto model = std::make_shared<LoadedModel>();
    model->modelId = parsed.modelId;
    model->tokenizerType = parsed.tokenizerType;
    model->modelFamily = parsed.modelFamily;
    model->metaJson = parsed.metaJson;
    model->visionOmc = parsed.visionOmc;
    model->visionWeight = parsed.visionWeight;
    const bool qwen4V70Model = DetectMetaJsonIsQwen4V70(parsed.metaJson);
    SetPhase(EnginePhase::kScan);
    const int64_t scanStarted = NowMs();
    const OmcScanResult scan = (qwen4V70Model || parsed.prefillOmc.empty())
        ? OmcScanResult{} : ScanOmcFile(parsed.prefillOmc);
    const int64_t scanMs = NowMs() - scanStarted;
    if (!qwen4V70Model && scan.clearlyIncompatible()) {
        return FailResult("模型缺少 cann-local-lm 约定的 KV 工位命名（past_key_in<layer>），非本引擎导出格式");
    }
    SetPhase(EnginePhase::kMap);
    const int64_t mapStarted = NowMs();
    CANN_LMEngine_ModelArtifact artifact{};
    MapModelOmcBuffers(parsed, *model, artifact);
    const int64_t mapMs = NowMs() - mapStarted;
    ContextInitResult initResult;
    if (!CreateAndInitContext(artifact, parsed, *model, initResult)) {
        return initResult.errorResult;
    }
    InitModelVisionMeta(*model);
    const int64_t totalMs = NowMs() - startedMs;
    model->loadMs = totalMs;
    if (!RegisterLoadedModelOrFail(parsed.modelId, model, errorResult)) {
        return errorResult;
    }
    {
        std::lock_guard<std::mutex> guard(gErrorMutex);
        gLastError.clear();
    }
    gLastLoadMs.store(totalMs);
    return DumpJson(json{
        {"ok", true},
        {"modelId", parsed.modelId},
        {"loadMs", totalMs},
        {"scanMs", scanMs},
        {"mapMs", mapMs},
        {"executorMs", initResult.executorMs},
        {"contextMs", initResult.contextMs},
        {"compatKv", scan.kvSlots},
        {"compatScanned", scan.scanned},
        {"speculative", false},
    });
}

// unloadModel(modelId) 的核心实现：先从注册表摘除该模型，再销毁其 Context/Executor
std::string DoUnloadModel(const std::string& modelId)
{
    if (modelId.empty()) {
        return FailResult("unload(): missing modelId");
    }
    const int64_t startedMs = NowMs();
    SetPhase(EnginePhase::kRelease);

    bool alreadyUnloaded = false;
    bool activeRequestsInFlight = false;
    std::shared_ptr<LoadedModel> model;
    {
        std::lock_guard<std::mutex> guard(gMutex);
        auto it = gModels.find(modelId);
        if (it == gModels.end()) {
            alreadyUnloaded = true;
        } else if (it->second == nullptr) {
            gModels.erase(it);
            alreadyUnloaded = true;
        } else if (it->second->activeRequests > 0) {
            activeRequestsInFlight = true;
        } else {
            model = it->second;
            gModels.erase(it);
        }
    }
    if (alreadyUnloaded) {
        // 幂等：未加载视为已卸载，不影响其他模型
        return DumpJson(json{
            {"ok", true},
            {"modelId", modelId},
            {"unloadMs", 0},
            {"destroyMs", 0},
            {"alreadyUnloaded", true},
        });
    }
    if (activeRequestsInFlight) {
        return FailResult("active requests in flight, cancel first");
    }
    if (model == nullptr) {
        return FailResult("model not loaded: " + modelId);
    }

    const int64_t destroyStarted = NowMs();
    {
        std::lock_guard<std::mutex> visionGuard(model->visionMutex);
        model->visionCache.Clear();
        DestroyModelVisionLocked(*model);
    }
    if (model->executor != nullptr) {
        if (model->hasContext) {
            CANN_LMEngine_ContextDestroy(model->executor, model->contextId);
        }
        CANN_LMEngine_ExecutorDestroy(model->executor);
        model->executor = nullptr;
    }
    model->contextId = 0;
    model->hasContext = false;
    const int64_t destroyMs = NowMs() - destroyStarted;

    // buffer 必须晚于 Executor 销毁再释放（引擎以非拥有指针引用）
    model->prefillOmc.Reset();
    model->decodeOmc.Reset();
    const int64_t totalMs = NowMs() - startedMs;
    gLastUnloadMs.store(totalMs);
    return DumpJson(json{
        {"ok", true},
        {"modelId", modelId},
        {"unloadMs", totalMs},
        {"destroyMs", destroyMs},
    });
}

// ── 异步装载/卸载：专用引擎线程 + Promise（供 UI 调用，不阻塞 JS 线程）──────

struct AsyncDone {
    napi_deferred deferred = nullptr;
    napi_threadsafe_function tsfn = nullptr;
};

std::mutex gDoneMutex;

// JS 线程：把结果 resolve 回 Promise，随后释放 tsfn（触发 finalize）
void CallResolve(napi_env env, napi_value /*jsCb*/, void* context, void* data)
{
    auto* holder = static_cast<std::shared_ptr<AsyncDone>*>(context);
    std::shared_ptr<AsyncDone> done = holder != nullptr ? *holder : nullptr;
    EventPayload* payload = static_cast<EventPayload*>(data);
    if (done != nullptr && env != nullptr && done->deferred != nullptr) {
        const std::string text = payload != nullptr ? payload->text : FailResult("engine op abandoned");
        napi_deferred deferred = done->deferred;
        done->deferred = nullptr;
        napi_resolve_deferred(env, deferred, MakeString(env, text));
    }
    delete payload;
    if (done != nullptr && done->tsfn != nullptr) {
        napi_threadsafe_function tsfn = done->tsfn;
        done->tsfn = nullptr;
        napi_release_threadsafe_function(tsfn, napi_tsfn_release);
    }
}

// env 销毁时：只摘句柄，对象由 shared_ptr 持有，避免引擎线程 use-after-free
void FinalizeDone(napi_env /*env*/, void* data, void* /*hint*/)
{
    auto* holder = static_cast<std::shared_ptr<AsyncDone>*>(data);
    if (holder == nullptr) {
        return;
    }
    {
        std::lock_guard<std::mutex> guard(gDoneMutex);
        (*holder)->tsfn = nullptr;
    }
    delete holder;
}

void DispatchResult(const std::shared_ptr<AsyncDone>& done, const std::string& result)
{
    std::lock_guard<std::mutex> guard(gDoneMutex);
    if (done == nullptr || done->tsfn == nullptr) {
        return;
    }
    napi_call_threadsafe_function(done->tsfn, new EventPayload{result}, napi_tsfn_nonblocking);
}

struct OpTask {
    EngineOp kind = EngineOp::kNone;
    std::string config;
    // 目标模型：load 从 config 解析，unload 用调用参数
    std::string modelId;
    std::shared_ptr<AsyncDone> done;
};

std::mutex gQueueMutex;
std::condition_variable gQueueCv;
std::deque<OpTask> gQueue;

void EngineWorkerLoop()
{
    for (;;) {
        OpTask task;
        {
            std::unique_lock<std::mutex> lock(gQueueMutex);
            gQueueCv.wait(lock, [] { return !gQueue.empty(); });
            task = std::move(gQueue.front());
            gQueue.pop_front();
        }
        std::string result;
        try {
            if (task.kind == EngineOp::kLoad) {
                SetOpModelId(task.modelId);
                result = EndOp(DoLoadModel(task.config));
            } else {
                SetOpModelId(task.modelId);
                result = EndOp(DoUnloadModel(task.modelId));
            }
        } catch (const std::exception& e) {
            result = EndOp(FailResult(std::string("engine op exception: ") + e.what()));
        } catch (...) {
            result = EndOp(FailResult("engine op unknown exception"));
        }
        DispatchResult(task.done, result);
    }
}

void* EngineWorkerTrampoline(void*)
{
    EngineWorkerLoop();
    return nullptr;
}

void EnsureEngineWorker()
{
    static std::once_flag once;
    std::call_once(once, [] {
        pthread_attr_t attr;
        pthread_t tid{};
        if (pthread_attr_init(&attr) == 0) {
            (void)pthread_attr_setstacksize(&attr, 4u * 1024u * 1024u);
            (void)pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
            const int rc = pthread_create(&tid, &attr, &EngineWorkerTrampoline, nullptr);
            (void)pthread_attr_destroy(&attr);
            if (rc == 0) {
                return;
            }
        }
        std::thread(EngineWorkerLoop).detach();
    });
}

napi_value SubmitOp(napi_env env, EngineOp kind, const std::string& config, const std::string& modelId)
{
    napi_deferred deferred = nullptr;
    napi_value promise = nullptr;
    if (napi_create_promise(env, &deferred, &promise) != napi_ok) {
        return MakeString(env, FailResult("create promise failed"));
    }
    if (!BeginOp(kind)) {
        napi_resolve_deferred(env, deferred, MakeString(env, OpBusyResult()));
        return promise;
    }
    EnsureEngineWorker();

    auto done = std::make_shared<AsyncDone>();
    done->deferred = deferred;
    auto* holder = new std::shared_ptr<AsyncDone>(done);
    napi_value resourceName = nullptr;
    napi_create_string_utf8(env, "cannlmEngineOp", NAPI_AUTO_LENGTH, &resourceName);
    const napi_status status = napi_create_threadsafe_function(env, nullptr, nullptr, resourceName, 0, 1, holder,
                                                               FinalizeDone, holder, CallResolve, &done->tsfn);
    if (status != napi_ok) {
        delete holder;
        EndOp("");
        napi_resolve_deferred(env, deferred, MakeString(env, FailResult("create threadsafe function failed")));
        return promise;
    }
    {
        std::lock_guard<std::mutex> guard(gQueueMutex);
        gQueue.push_back(OpTask{kind, config, modelId, done});
    }
    gQueueCv.notify_one();
    return promise;
}

// 同步版：仅用于命令行/诊断调试；在 JS 线程调用会阻塞，UI 请用异步版
napi_value LoadModel(napi_env env, napi_callback_info info)
{
    bool opStarted = false;
    try {
        size_t argc = 1;
        napi_value args[1] = {nullptr};
        napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
        if (argc < 1) {
            return MakeString(env, FailResult("load(): missing config json"));
        }
        const std::string config = GetString(env, args[0]);
        if (!BeginOp(EngineOp::kLoad)) {
            return MakeString(env, OpBusyResult());
        }
        opStarted = true;
        SetOpModelId(ParseModelIdFromConfig(config));
        const std::string res = DoLoadModel(config);
        opStarted = false;
        return MakeString(env, EndOp(res));
    } catch (const std::exception& e) {
        const std::string err = FailResult(std::string("loadModel() exception: ") + e.what());
        return MakeString(env, opStarted ? EndOp(err) : err);
    } catch (...) {
        const std::string err = FailResult("loadModel() unknown exception");
        return MakeString(env, opStarted ? EndOp(err) : err);
    }
}

// unloadModel(modelId)
napi_value UnloadModel(napi_env env, napi_callback_info info)
{
    bool opStarted = false;
    try {
        size_t argc = 1;
        napi_value args[1] = {nullptr};
        napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
        if (argc < 1) {
            return MakeString(env, FailResult("unload(): missing modelId"));
        }
        const std::string modelId = GetString(env, args[0]);
        if (modelId.empty()) {
            return MakeString(env, FailResult("unload(): missing modelId"));
        }
        if (!BeginOp(EngineOp::kUnload)) {
            return MakeString(env, OpBusyResult());
        }
        opStarted = true;
        SetOpModelId(modelId);
        const std::string res = DoUnloadModel(modelId);
        opStarted = false;
        return MakeString(env, EndOp(res));
    } catch (const std::exception& e) {
        const std::string err = FailResult(std::string("unloadModel() exception: ") + e.what());
        return MakeString(env, opStarted ? EndOp(err) : err);
    } catch (...) {
        const std::string err = FailResult("unloadModel() unknown exception");
        return MakeString(env, opStarted ? EndOp(err) : err);
    }
}

// loadModelAsync(configJson) → Promise<resultJson>（引擎线程执行，不卡 UI）
napi_value LoadModelAsync(napi_env env, napi_callback_info info)
{
    try {
        size_t argc = 1;
        napi_value args[1] = {nullptr};
        napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
        if (argc < 1) {
            return MakeString(env, FailResult("loadModelAsync(): missing config json"));
        }
        const std::string config = GetString(env, args[0]);
        return SubmitOp(env, EngineOp::kLoad, config, ParseModelIdFromConfig(config));
    } catch (const std::exception& e) {
        return MakeString(env, FailResult(std::string("loadModelAsync() exception: ") + e.what()));
    } catch (...) {
        return MakeString(env, FailResult("loadModelAsync() unknown exception"));
    }
}

// unloadModelAsync(modelId) → Promise<resultJson>
napi_value UnloadModelAsync(napi_env env, napi_callback_info info)
{
    try {
        size_t argc = 1;
        napi_value args[1] = {nullptr};
        napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
        if (argc < 1) {
            return MakeString(env, FailResult("unload(): missing modelId"));
        }
        const std::string modelId = GetString(env, args[0]);
        if (modelId.empty()) {
            return MakeString(env, FailResult("unload(): missing modelId"));
        }
        return SubmitOp(env, EngineOp::kUnload, std::string(), modelId);
    } catch (const std::exception& e) {
        return MakeString(env, FailResult(std::string("unloadModelAsync() exception: ") + e.what()));
    } catch (...) {
        return MakeString(env, FailResult("unloadModelAsync() unknown exception"));
    }
}

napi_value Status(napi_env env, napi_callback_info /*info*/)
{
    try {
        std::string lastError;
        {
            std::lock_guard<std::mutex> guard(gErrorMutex);
            lastError = gLastError;
        }
        std::lock_guard<std::mutex> guard(gMutex);
        const int64_t startedMs = gOpStartedMs.load();
        const int64_t elapsedMs = startedMs > 0 ? NowMs() - startedMs : 0;
        json models = json::array();
        for (const auto& entry : gModels) {
            const std::shared_ptr<LoadedModel>& model = entry.second;
            models.push_back(json{
                {"modelId", entry.first},
                {"activeRequests", model != nullptr ? model->activeRequests : 0},
                {"loadMs", model != nullptr ? model->loadMs : 0},
            });
        }
        const std::string text = DumpJson(json{
            {"loaded", !gModels.empty()},
            {"loadedCount", static_cast<int64_t>(gModels.size())},
            {"activeRequests", gActiveRequests},
            {"lastError", lastError},
            // 装载/卸载进度：UI 轮询展示「阶段 + 已耗时」
            {"op", OpName(static_cast<EngineOp>(gOpKind.load()))},
            {"opModelId", gOpModelId},
            {"phase", PhaseName(static_cast<EnginePhase>(gOpPhase.load()))},
            {"elapsedMs", elapsedMs},
            {"lastLoadMs", gLastLoadMs.load()},
            {"lastUnloadMs", gLastUnloadMs.load()},
            {"models", models},
        });
        return MakeString(env, text);
    } catch (const std::exception& e) {
        return MakeString(env, FailResult(std::string("status() exception: ") + e.what()));
    } catch (...) {
        return MakeString(env, FailResult("status() unknown exception"));
    }
}

// generate(requestJson, onEvent) → { ok, requestId } | { ok:false, message }
// request: { modelId, prompt, temperature, topK, topP, seed, repetitionPenalty,
//            maxTokens, stopStrings[], stopTokenIds[] }
// modelId 缺失/为空时：当且仅当当前恰好加载 1 个模型，回退使用该模型
// A speculative job only primes the model-local LRU. No prompt, context or generation is submitted.
struct VisionWarmup {
    napi_async_work work = nullptr;
    std::weak_ptr<LoadedModel> model;
    uint64_t generation = 0;
    std::vector<std::string> paths;
};

void WarmVision(napi_env, void* data)
{
    try {
        auto& job = *static_cast<VisionWarmup*>(data);
        MediaTask task;
        task.model = job.model.lock();
        if (!task.model || task.model->prefetchGeneration != job.generation || gOpBusy.load()) {
            return;
        }
        if (ReadMemAvailableMiB() < kQwen4EphemeralThresholdMiB) {
            return;
        }
        task.imagePaths = std::move(job.paths);
        std::vector<std::vector<uint8_t>> raw;
        std::string error;
        CANN_LMEngine_Status status = CANN_LM_ENGINE_SUCCESS;
        if (!ReadQwen4RawImageFiles(task.imagePaths, nullptr, raw, status, error)) {
            return;
        }
        // Unload removes the registry entry before taking visionMutex. Recheck after acquiring it.
        std::unique_lock<std::mutex> vision(task.model->visionMutex);
        {
            std::lock_guard<std::mutex> guard(gMutex);
            const auto it = gModels.find(task.model->modelId);
            const bool stale = it == gModels.end() || it->second != task.model || gActiveRequests || gOpBusy.load() ||
                               job.generation != task.model->prefetchGeneration ||
                               task.model->visionArch != VisionArch::kQwen4;
            if (stale) {
                return;
            }
        }
        std::vector<CachedVisionFeature> features;
        PrepareQwen4FeaturesLocked(task, raw, nullptr, features, Qwen4CallStatus{&status, &error});
    } catch (...) {
        // A cache miss at send time always follows the normal synchronous path.
    }
}

void FinishVisionWarmup(napi_env env, napi_status, void* data)
{
    std::unique_ptr<VisionWarmup> job(static_cast<VisionWarmup*>(data));
    napi_delete_async_work(env, job->work);
}

napi_value PrefetchVision(napi_env env, napi_callback_info info)
{
    napi_value result = nullptr;
    napi_get_undefined(env, &result);
    try {
        size_t argc = 2;
        napi_value args[2]{};
        if (napi_get_cb_info(env, info, &argc, args, nullptr, nullptr) != napi_ok || argc != 2) {
            return result;
        }
        auto job = std::make_unique<VisionWarmup>();
        const auto id = GetString(env, args[0]);
        const auto paths = json::parse(GetString(env, args[1]), nullptr, false);
        if (!paths.is_array() || paths.size() > 4) {
            return result;
        }
        job->paths = paths.get<std::vector<std::string>>();
        {
            std::lock_guard<std::mutex> guard(gMutex);
            auto it = gModels.find(id);
            if (it == gModels.end() || !it->second) {
                return result;
            }
            ++it->second->prefetchGeneration;
            job->generation = it->second->prefetchGeneration;
            job->model = it->second;
        }
        if (job->paths.empty()) {
            return result; // Invalidate pending jobs on removal.
        }
        auto label = MakeString(env, "Qwen4VisionPrefetch");
        if (napi_create_async_work(env, nullptr, label, WarmVision, FinishVisionWarmup, job.get(), &job->work) !=
            napi_ok) {
            return result;
        }
        if (napi_queue_async_work(env, job->work) == napi_ok) {
            job.release(); // Owned by FinishVisionWarmup.
        } else {
            napi_delete_async_work(env, job->work);
        }
    } catch (...) {
        // Best effort. Never fail image selection.
    }
    return result;
}

napi_value Generate(napi_env env, napi_callback_info info)
{
    std::shared_ptr<LoadedModel> model;
    bool countsIncremented = false;
    StreamChannel* channel = nullptr;
    CANN_LMEngine_Request* request = nullptr;
    uint64_t requestId = 0;
    bool registeredInRequests = false;
    bool registeredInMedia = false;

    auto cleanupOnError = [&]() {
        if (registeredInRequests) {
            std::lock_guard<std::mutex> guard(gMutex);
            gRequests.erase(requestId);
            registeredInRequests = false;
        }
        if (registeredInMedia) {
            std::lock_guard<std::mutex> guard(gMutex);
            gMediaCancels.erase(requestId);
            registeredInMedia = false;
        }
        if (channel != nullptr && channel->cancelFlag != nullptr) {
            channel->cancelFlag->store(true);
        }
        if (request != nullptr) {
            CANN_LMEngine_RequestCancel(request);
            CANN_LMEngine_Result discard{};
            CANN_LMEngine_RequestWait(request, &discard);
            CANN_LMEngine_ResultDestroy(&discard);
            CANN_LMEngine_RequestDestroy(request);
            request = nullptr;
        }
        if (countsIncremented) {
            std::lock_guard<std::mutex> guard(gMutex);
            RollbackRequestCountsLocked(model);
            countsIncremented = false;
        }
        if (channel != nullptr) {
            if (channel->tsfn != nullptr) {
                napi_release_threadsafe_function(channel->tsfn, napi_tsfn_release);
                channel->tsfn = nullptr;
            }
            delete channel;
            channel = nullptr;
        }
    };

    try {
        size_t argc = 2;
        napi_value args[2] = {nullptr, nullptr};
        napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
        if (argc < 2) {
            return MakeString(env, FailResult("generate(): need (requestJson, callback)"));
        }

        const std::string reqText = GetString(env, args[0]);
        const json req = json::parse(reqText);
        if (!req.is_object()) {
            return MakeString(env, FailResult("request json parse error: expected object"));
        }

        napi_valuetype cbType = napi_undefined;
        napi_typeof(env, args[1], &cbType);
        if (cbType != napi_function) {
            return MakeString(env, FailResult("generate(): callback must be a function"));
        }

        // 先完成全部 JSON 字段校验与提取，再递增 activeRequests，防止任何参数错误泄露在飞计数或抛异常跨 NAPI
        std::string fieldErr;
        std::string prompt;
        if (!GetJsonString(req, "prompt", "", &prompt, &fieldErr)) {
            return MakeString(env, FailResult("generate(): " + fieldErr));
        }
        if (prompt.empty()) {
            return MakeString(env, FailResult("generate(): empty prompt"));
        }

        std::vector<std::string> imagePaths;
        if (req.contains("imagePaths") && !req["imagePaths"].is_null()) {
            if (!req["imagePaths"].is_array()) {
                return MakeString(env, FailResult("generate(): field 'imagePaths' must be an array"));
            }
            for (const auto& item : req["imagePaths"]) {
                if (item.is_string()) {
                    imagePaths.push_back(item.get<std::string>());
                } else if (!item.is_null()) {
                    return MakeString(env, FailResult("generate(): field 'imagePaths' elements must be strings"));
                }
            }
        }
        const bool multimodal = !imagePaths.empty();

        std::string modelId;
        if (!GetJsonString(req, "modelId", "", &modelId, &fieldErr)) {
            return MakeString(env, FailResult("generate(): " + fieldErr));
        }

        std::vector<std::string> stopStrings;
        if (req.contains("stopStrings") && !req["stopStrings"].is_null()) {
            if (req["stopStrings"].is_string()) {
                const std::string s = req["stopStrings"].get<std::string>();
                if (!s.empty()) {
                    stopStrings.push_back(s);
                }
            } else if (req["stopStrings"].is_array()) {
                for (const auto& item : req["stopStrings"]) {
                    if (item.is_string()) {
                        stopStrings.push_back(item.get<std::string>());
                    } else if (!item.is_null()) {
                        return MakeString(env, FailResult("generate(): field 'stopStrings' elements must be strings"));
                    }
                }
            } else {
                return MakeString(env, FailResult("generate(): field 'stopStrings' must be an array or string"));
            }
        }

        std::vector<CANN_LMEngine_TokenId> stopTokenIds;
        if (req.contains("stopTokenIds") && !req["stopTokenIds"].is_null()) {
            if (!req["stopTokenIds"].is_array()) {
                return MakeString(env, FailResult("generate(): field 'stopTokenIds' must be an array"));
            }
            for (const auto& item : req["stopTokenIds"]) {
                if (item.is_number_unsigned()) {
                    const uint64_t value = item.get<uint64_t>();
                    if (value <= std::numeric_limits<CANN_LMEngine_TokenId>::max()) {
                        stopTokenIds.push_back(static_cast<CANN_LMEngine_TokenId>(value));
                    } else {
                        return MakeString(env, FailResult("generate(): stopTokenId out of range"));
                    }
                } else if (item.is_number_integer()) {
                    const int64_t value = item.get<int64_t>();
                    if (value >= 0 &&
                        value <= static_cast<int64_t>(std::numeric_limits<CANN_LMEngine_TokenId>::max())) {
                        stopTokenIds.push_back(static_cast<CANN_LMEngine_TokenId>(value));
                    } else {
                        return MakeString(env, FailResult("generate(): stopTokenId must be non-negative"));
                    }
                } else if (!item.is_null()) {
                    return MakeString(env, FailResult("generate(): field 'stopTokenIds' elements must be integers"));
                }
            }
        }

        double temperature = 1.0;
        int topK = 0;
        double topP = 1.0;
        uint64_t seed = 0;
        double repetitionPenalty = 1.0;
        int maxTokens = 0;
        if (!GetJsonDouble(req, "temperature", 1.0, &temperature, &fieldErr) ||
            !GetJsonInt(req, "topK", 0, &topK, &fieldErr) || !GetJsonDouble(req, "topP", 1.0, &topP, &fieldErr) ||
            !GetJsonUInt64Seed(req, "seed", 0, &seed, &fieldErr) ||
            !GetJsonDouble(req, "repetitionPenalty", 1.0, &repetitionPenalty, &fieldErr) ||
            !GetJsonInt(req, "maxTokens", 0, &maxTokens, &fieldErr)) {
            return MakeString(env, FailResult("generate(): " + fieldErr));
        }

        CANN_LMEngine_SamplingParams sampling{};
        sampling.temperature = static_cast<float>(temperature);
        sampling.top_k = topK;
        sampling.top_p = static_cast<float>(topP);
        sampling.seed = seed;
        sampling.repetition_penalty = static_cast<float>(repetitionPenalty);

        std::vector<const char*> stopStringPtrs;
        stopStringPtrs.reserve(stopStrings.size());
        for (const auto& item : stopStrings) {
            stopStringPtrs.push_back(item.c_str());
        }

        CANN_LMEngine_RequestOptions requestOptions{};
        requestOptions.max_tokens = maxTokens;
        requestOptions.stop_token_ids = stopTokenIds.empty() ? nullptr : stopTokenIds.data();
        requestOptions.stop_token_ids_count = stopTokenIds.size();
        requestOptions.stop_strings = stopStringPtrs.empty() ? nullptr : stopStringPtrs.data();
        requestOptions.stop_strings_count = stopStringPtrs.size();

        CANN_LMEngine_Executor* executor = nullptr;
        bool byteLevel = false;
        std::string error;
        {
            std::lock_guard<std::mutex> guard(gMutex);
            std::string resolvedModelId = modelId;
            if (resolvedModelId.empty() && gModels.size() == 1) {
                // 单模型兼容：request 未带 modelId 且当前恰好只加载一个模型时回退使用它
                resolvedModelId = gModels.begin()->first;
            }
            if (resolvedModelId.empty()) {
                error = "generate(): missing modelId";
            } else {
                auto it = gModels.find(resolvedModelId);
                if (it == gModels.end() || it->second == nullptr || it->second->executor == nullptr ||
                    !it->second->hasContext) {
                    error = "model not loaded: " + resolvedModelId;
                } else {
                    model = it->second;
                    executor = model->executor;
                    modelId = resolvedModelId;
                    byteLevel = IsByteLevelTokenizer(model->tokenizerType);
                    ++model->activeRequests;
                    ++gActiveRequests;
                    countsIncremented = true;
                    requestId = gNextRequestId++;
                }
            }
        }
        if (!error.empty()) {
            return MakeString(env, FailResult(error));
        }

        channel = new StreamChannel();
        channel->byteLevel = multimodal ? false : byteLevel;
        channel->requestId = requestId;
        channel->model = model;
        channel->modelId = modelId;
        channel->cancelFlag = std::make_shared<std::atomic<bool>>(false);

        napi_value resourceName = nullptr;
        napi_create_string_utf8(env, "cannlmTokenStream", NAPI_AUTO_LENGTH, &resourceName);
        const napi_status napiStatus = napi_create_threadsafe_function(
            env, args[1], nullptr, resourceName, 0, 1, nullptr, nullptr, channel, CallJs, &channel->tsfn);
        if (napiStatus != napi_ok) {
            cleanupOnError();
            return MakeString(env, FailResult("create threadsafe function failed"));
        }

        if (multimodal) {
            if (model->visionOmc.empty() || model->visionWeight.empty()) {
                cleanupOnError();
                return MakeString(env, FailResult("generate(): model has no vision artifacts"));
            }
            MediaTask task;
            task.model = model;
            task.channel = channel;
            task.prompt = prompt;
            task.imagePaths = imagePaths;
            task.sampling = sampling;
            task.maxTokens = requestOptions.max_tokens;
            task.stopTokenIds = stopTokenIds;
            task.stopStrings = stopStrings;
            {
                std::lock_guard<std::mutex> guard(gMutex);
                gMediaCancels[requestId] = ActiveMediaRequest{channel->cancelFlag, model};
                registeredInMedia = true;
            }
            try {
                std::thread worker(RunMediaRequest, std::move(task));
                worker.detach();
            } catch (const std::exception&) {
                cleanupOnError();
                return MakeString(env, FailResult("generate(): spawn media worker failed"));
            }
            // 所有权已移交工作线程
            channel = nullptr;
            countsIncremented = false;
            registeredInMedia = false;
            const std::string mediaText = DumpJson(json{{"ok", true}, {"requestId", requestId}});
            return MakeString(env, mediaText);
        }

        const CANN_LMEngine_Status status = CANN_LMEngine_ExecutorGenerateAsync(
            executor, prompt.c_str(), &sampling, &requestOptions, &request, OnToken, channel);
        if (status != CANN_LM_ENGINE_SUCCESS || request == nullptr) {
            request = nullptr;
            cleanupOnError();
            return MakeString(
                env, FailResult(std::string("ExecutorGenerateAsync failed, status=") + std::to_string(status)));
        }

        {
            std::lock_guard<std::mutex> guard(gMutex);
            gRequests[requestId] = ActiveTextRequest{request, channel->cancelFlag};
            registeredInRequests = true;
        }
        try {
            std::thread watchdog(WatchRequest, request, channel);
            watchdog.detach();
        } catch (const std::exception&) {
            cleanupOnError();
            return MakeString(env, FailResult("generate(): spawn watchdog thread failed"));
        }

        // 所有权已移交 watchdog 线程
        request = nullptr;
        channel = nullptr;
        countsIncremented = false;
        registeredInRequests = false;
        const std::string text = DumpJson(json{{"ok", true}, {"requestId", requestId}});
        return MakeString(env, text);
    } catch (const std::exception& e) {
        cleanupOnError();
        return MakeString(env, FailResult(std::string("generate() exception: ") + e.what()));
    } catch (...) {
        cleanupOnError();
        return MakeString(env, FailResult("generate() unknown exception"));
    }
}

// cancel(requestId) → {"ok":true} | {"ok":false,...}
napi_value Cancel(napi_env env, napi_callback_info info)
{
    try {
        size_t argc = 1;
        napi_value args[1] = {nullptr};
        napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
        if (argc < 1) {
            return MakeString(env, FailResult("cancel(): need requestId"));
        }
        int64_t requestId = 0;
        if (napi_get_value_int64(env, args[0], &requestId) != napi_ok) {
            return MakeString(env, FailResult("cancel(): requestId must be a number"));
        }

        std::lock_guard<std::mutex> guard(gMutex);
        const uint64_t id = static_cast<uint64_t>(requestId);
        auto it = gRequests.find(id);
        if (it != gRequests.end()) {
            if (it->second.cancelFlag != nullptr) {
                it->second.cancelFlag->store(true);
            }
            const CANN_LMEngine_Status status = CANN_LMEngine_RequestCancel(it->second.request);
            if (status != CANN_LM_ENGINE_SUCCESS) {
                return MakeString(env,
                                  FailResult(std::string("RequestCancel failed, status=") + std::to_string(status)));
            }
            return MakeString(env, OkResult());
        }
        auto mediaIt = gMediaCancels.find(id);
        if (mediaIt != gMediaCancels.end() && mediaIt->second.cancelFlag != nullptr) {
            mediaIt->second.cancelFlag->store(true);
            const std::shared_ptr<LoadedModel>& model = mediaIt->second.model;
            if (model != nullptr && model->executor != nullptr && model->hasContext) {
                const CANN_LMEngine_Status status = CANN_LMEngine_ContextCancel(model->executor, model->contextId);
                if (status != CANN_LM_ENGINE_SUCCESS && status != CANN_LM_ENGINE_CANCELED) {
                    return MakeString(
                        env, FailResult(std::string("ContextCancel failed, status=") + std::to_string(status)));
                }
            }
            return MakeString(env, OkResult());
        }
        return MakeString(env, FailResult("cancel(): unknown requestId"));
    } catch (const std::exception& e) {
        return MakeString(env, FailResult(std::string("cancel() exception: ") + e.what()));
    } catch (...) {
        return MakeString(env, FailResult("cancel() unknown exception"));
    }
}

// ping() → 引擎共享库是否被真实加载（用于首屏自检）
napi_value Ping(napi_env env, napi_callback_info /*info*/)
{
    void* handle = dlopen("libcann_lm_engine.so", RTLD_NOW | RTLD_NOLOAD);
    bool loaded = handle != nullptr;
    if (handle != nullptr) {
        dlclose(handle);
    }
    std::string text = DumpJson(json{{"ok", true}, {"engineLoaded", loaded}});
    return MakeString(env, text);
}

napi_value InitImpl(napi_env env, napi_value exports)
{
    napi_property_descriptor desc[] = {
        {"loadModel", nullptr, LoadModel, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"loadModelAsync", nullptr, LoadModelAsync, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"unloadModel", nullptr, UnloadModel, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"unloadModelAsync", nullptr, UnloadModelAsync, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"prefetchVision", nullptr, PrefetchVision, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"generate", nullptr, Generate, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"cancel", nullptr, Cancel, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"status", nullptr, Status, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"ping", nullptr, Ping, nullptr, nullptr, nullptr, napi_default, nullptr},
    };
    napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);
    modeldock::InitNnProbe(env, exports);
    return exports;
}

} // namespace

napi_value Init(napi_env env, napi_value exports) { return InitImpl(env, exports); }

} // namespace modeldock
