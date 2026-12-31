/*
 * infiniLLM推理器 — NNRT 探针（仅用于诊断，不参与推理路径）
 *
 * 目的：把「装载失败」拆成可观测的具体步骤，回答
 *   1. 当前应用能否看到 NPU 设备（HIAI_F）；
 *   2. ConstructForCache / SetCache / SetDevice / Build 各自返回什么码。
 *
 * 只用 dlopen + 公开符号，不依赖引擎内部头文件；不修改引擎任何代码。
 */

#include "napi/native_api.h"

#include <dlfcn.h>
#include <cstdint>
#include <exception>
#include <fstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "omc_scan.h"

namespace modeldock {
namespace {

using json = nlohmann::json;

// OH_NN_ReturnCode
constexpr int OH_NN_SUCCESS = 0;

using GetAllDevicesFn = int (*)(const size_t**, uint32_t*);
using GetDeviceNameFn = int (*)(size_t, const char**);
using ConstructForCacheFn = void* (*)();
using SetCacheFn = int (*)(void*, const char*, uint32_t);
using SetDeviceFn = int (*)(void*, size_t);
using BuildFn = int (*)(void*);
using DestroyFn = void (*)(void**);
using ConstructBufferFn = void* (*)(const void*, size_t);
using ConstructFileFn = void* (*)(const char*);
using SetPerfFn = int (*)(void*, int);
using SetOmOptionsFn = int (*)(void*, int, const char*);
using SetTuningFn = int (*)(void*, int);
using ExecConstructFn = void* (*)(void*);
using ExecDestroyFn = void (*)(void**);
using GetCountFn = int (*)(void*, size_t*);
using CreateDescFn = void* (*)(void*, size_t);
using DescGetNameFn = int (*)(const void*, const char**);
using DescGetShapeFn = int (*)(const void*, int32_t**, size_t*);
using DescGetTypeFn = int (*)(const void*, int*);
using DescDestroyFn = int (*)(void**);

// 诊断探针读入 .omc 的安全大小上限（防止 OOM 场景下再次触发 OOM/ANR）
constexpr std::streamoff kMaxProbeOmcBytes = 256LL * 1024LL * 1024LL;

std::string DumpJsonSafe(const json& value)
{
    return value.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

std::string GetNapiStringSafe(napi_env env, napi_value value)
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

struct ScopedTensorDesc {
    void* desc = nullptr;
    DescDestroyFn destroy = nullptr;

    ~ScopedTensorDesc()
    {
        if (desc != nullptr && destroy != nullptr) {
            destroy(&desc);
        }
    }

    ScopedTensorDesc(const ScopedTensorDesc&) = delete;
    ScopedTensorDesc& operator=(const ScopedTensorDesc&) = delete;
};

struct NnLibs {
    void* nncore = nullptr;
    void* hiai = nullptr;

    ~NnLibs()
    {
        if (nncore != nullptr) {
            dlclose(nncore);
            nncore = nullptr;
        }
        if (hiai != nullptr) {
            dlclose(hiai);
            hiai = nullptr;
        }
    }

    NnLibs() = default;
    NnLibs(const NnLibs&) = delete;
    NnLibs& operator=(const NnLibs&) = delete;
};

void OpenLibs(NnLibs& libs)
{
    libs.nncore = dlopen("libneural_network_core.so", RTLD_NOW | RTLD_LOCAL);
    libs.hiai = dlopen("libhiai_foundation.so", RTLD_NOW | RTLD_LOCAL);
}

template <typename T>
T Resolve(NnLibs& libs, const char* symbol)
{
    void* handle = libs.nncore != nullptr ? libs.nncore : libs.hiai;
    void* sym = handle != nullptr ? dlsym(handle, symbol) : nullptr;
    if (sym == nullptr && libs.hiai != nullptr && libs.hiai != handle) {
        sym = dlsym(libs.hiai, symbol);
    }
    return reinterpret_cast<T>(sym);
}

napi_value ProbeNn(napi_env env, napi_callback_info info)
{
    std::string text;
    try {
        size_t argc = 1;
        napi_value args[1] = {nullptr};
        napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

        std::string omcPath;
        if (argc >= 1 && args[0] != nullptr) {
            omcPath = GetNapiStringSafe(env, args[0]);
        }

        json result;
        NnLibs libs;
        OpenLibs(libs);
        result["nncoreLoaded"] = libs.nncore != nullptr;
        result["hiaiLoaded"] = libs.hiai != nullptr;

        std::vector<std::string> devices;
        size_t npuDevice = 0;
        if (auto getAll = Resolve<GetAllDevicesFn>(libs, "OH_NNDevice_GetAllDevicesID")) {
            auto getName = Resolve<GetDeviceNameFn>(libs, "OH_NNDevice_GetName");
            const size_t* ids = nullptr;
            uint32_t count = 0;
            int rc = getAll(&ids, &count);
            result["getAllDevicesRc"] = rc;
            result["deviceCount"] = count;
            if (rc == OH_NN_SUCCESS && ids != nullptr && getName != nullptr) {
                for (uint32_t i = 0; i < count; i++) {
                    const char* name = nullptr;
                    if (getName(ids[i], &name) == OH_NN_SUCCESS && name != nullptr) {
                        std::string n(name);
                        devices.push_back(n);
                        if (n == "HIAI_F") {
                            npuDevice = ids[i];
                        }
                    }
                }
            }
        } else {
            result["getAllDevicesRc"] = -1000;
        }
        result["devices"] = devices;
        result["npuDeviceFound"] = npuDevice != 0;
        result["npuDeviceId"] = npuDevice;

        if (!omcPath.empty()) {
            auto construct = Resolve<ConstructForCacheFn>(libs, "OH_NNCompilation_ConstructForCache");
            auto setCache = Resolve<SetCacheFn>(libs, "OH_NNCompilation_SetCache");
            auto setDevice = Resolve<SetDeviceFn>(libs, "OH_NNCompilation_SetDevice");
            auto build = Resolve<BuildFn>(libs, "OH_NNCompilation_Build");
            auto destroy = Resolve<DestroyFn>(libs, "OH_NNCompilation_Destroy");

            result["symbols"] = json{
                {"construct", construct != nullptr}, {"setCache", setCache != nullptr},
                {"setDevice", setDevice != nullptr}, {"build", build != nullptr},
                {"destroy", destroy != nullptr},
            };
            if (construct != nullptr && build != nullptr) {
                void* compilation = construct();
                result["constructOk"] = compilation != nullptr;
                if (compilation != nullptr) {
                    if (setDevice != nullptr && npuDevice != 0) {
                        result["setDeviceRc"] = setDevice(compilation, npuDevice);
                    }
                    if (setCache != nullptr) {
                        result["setCacheRc"] = setCache(compilation, omcPath.c_str(), 0);
                    }
                    result["buildRc"] = build(compilation);
                    if (destroy != nullptr) {
                        destroy(&compilation);
                    }
                }
            }

            // 参考工程路径：offline model buffer + PerformanceMode + HIAI 选项
            auto constructBuf = Resolve<ConstructBufferFn>(libs, "OH_NNCompilation_ConstructWithOfflineModelBuffer");
            auto constructFile = Resolve<ConstructFileFn>(libs, "OH_NNCompilation_ConstructWithOfflineModelFile");
            auto setPerf = Resolve<SetPerfFn>(libs, "OH_NNCompilation_SetPerformanceMode");
            auto setOm = Resolve<SetOmOptionsFn>(libs, "HMS_HiAIOptions_SetOmOptions");
            auto setTuning = Resolve<SetTuningFn>(libs, "HMS_HiAIOptions_SetTuningStrategy");
            result["symbolsBuffer"] = json{
                {"constructBuffer", constructBuf != nullptr}, {"constructFile", constructFile != nullptr},
                {"setPerformance", setPerf != nullptr},       {"setOmOptions", setOm != nullptr},
                {"setTuning", setTuning != nullptr},
            };
            if (constructFile != nullptr && build != nullptr) {
                void* compilation = constructFile(omcPath.c_str());
                result["constructFileOk"] = compilation != nullptr;
                if (compilation != nullptr) {
                    if (setDevice != nullptr && npuDevice != 0) {
                        result["setDeviceFileRc"] = setDevice(compilation, npuDevice);
                    }
                    result["buildFileRc"] = build(compilation);
                    if (destroy != nullptr) {
                        destroy(&compilation);
                    }
                }
            }
            std::ifstream in(omcPath, std::ios::binary | std::ios::ate);
            if (constructBuf != nullptr && build != nullptr && in.good()) {
                const std::streamoff fileSize = in.tellg();
                if (fileSize <= 0) {
                    result["omcBytes"] = 0;
                    result["bufferProbeSkipped"] = "empty_or_unreadable";
                } else if (fileSize > kMaxProbeOmcBytes) {
                    result["omcBytes"] = static_cast<uint64_t>(fileSize);
                    result["bufferProbeSkipped"] = "file_too_large";
                } else {
                    std::vector<uint8_t> model(static_cast<size_t>(fileSize));
                    in.seekg(0, std::ios::beg);
                    if (!in.read(reinterpret_cast<char*>(model.data()), fileSize) || in.gcount() != fileSize) {
                        result["omcBytes"] = 0;
                        result["bufferProbeSkipped"] = "read_failed";
                    } else {
                        result["omcBytes"] = model.size();
                        void* compilation = constructBuf(model.data(), model.size());
                        result["constructBufferOk"] = compilation != nullptr;
                        if (compilation != nullptr) {
                            if (setPerf != nullptr) {
                                result["setPerformanceRc"] = setPerf(compilation, 0);
                            }
                            if (setOm != nullptr) {
                                result["setOmOptionsRc"] = setOm(compilation, 0, "/data/storage/el2/base/haps/entry");
                            }
                            if (setTuning != nullptr) {
                                result["setTuningRc"] = setTuning(compilation, 1);
                            }
                            if (setDevice != nullptr && npuDevice != 0) {
                                result["setDeviceBufferRc"] = setDevice(compilation, npuDevice);
                            }
                            result["buildBufferRc"] = build(compilation);
                            // 构图成功后枚举图输入/输出张量（名字 + 形状 + dtype），用于对齐 meta
                            if (result["buildBufferRc"] == OH_NN_SUCCESS) {
                                auto execConstruct = Resolve<ExecConstructFn>(libs, "OH_NNExecutor_Construct");
                                auto execDestroy = Resolve<ExecDestroyFn>(libs, "OH_NNExecutor_Destroy");
                                auto getInCount = Resolve<GetCountFn>(libs, "OH_NNExecutor_GetInputCount");
                                auto getOutCount = Resolve<GetCountFn>(libs, "OH_NNExecutor_GetOutputCount");
                                auto createInDesc = Resolve<CreateDescFn>(libs, "OH_NNExecutor_CreateInputTensorDesc");
                                auto createOutDesc = Resolve<CreateDescFn>(libs,
                                                                           "OH_NNExecutor_CreateOutputTensorDesc");
                                auto descName = Resolve<DescGetNameFn>(libs, "OH_NNTensorDesc_GetName");
                                auto descShape = Resolve<DescGetShapeFn>(libs, "OH_NNTensorDesc_GetShape");
                                auto descType = Resolve<DescGetTypeFn>(libs, "OH_NNTensorDesc_GetDataType");
                                auto destroyDesc = Resolve<DescDestroyFn>(libs, "OH_NNTensorDesc_Destroy");
                                void* executor = (execConstruct != nullptr) ? execConstruct(compilation) : nullptr;
                                result["executorOk"] = executor != nullptr;
                                if (executor != nullptr && descName != nullptr && descShape != nullptr) {
                                    auto dumpOne = [&](void* desc, json& out) {
                                        const char* name = nullptr;
                                        if (descName(desc, &name) == OH_NN_SUCCESS && name != nullptr) {
                                            out["name"] = std::string(name);
                                        }
                                        int32_t* shape = nullptr;
                                        size_t shapeLen = 0;
                                        if (descShape(desc, &shape, &shapeLen) == OH_NN_SUCCESS && shape != nullptr) {
                                            std::vector<int32_t> dims(shape, shape + shapeLen);
                                            out["shape"] = dims;
                                        }
                                        if (descType != nullptr) {
                                            int type = -1;
                                            if (descType(desc, &type) == OH_NN_SUCCESS) {
                                                out["dtype"] = type;
                                            }
                                        }
                                    };
                                    json inputs = json::array();
                                    size_t inCount = 0;
                                    if (getInCount != nullptr && getInCount(executor, &inCount) == OH_NN_SUCCESS &&
                                        createInDesc != nullptr) {
                                        for (size_t i = 0; i < inCount; i++) {
                                            ScopedTensorDesc descGuard{createInDesc(executor, i), destroyDesc};
                                            if (descGuard.desc == nullptr) {
                                                continue;
                                            }
                                            json one;
                                            dumpOne(descGuard.desc, one);
                                            inputs.push_back(one);
                                        }
                                    }
                                    result["graphInputs"] = inputs;
                                    json outputs = json::array();
                                    size_t outCount = 0;
                                    if (getOutCount != nullptr && getOutCount(executor, &outCount) == OH_NN_SUCCESS &&
                                        createOutDesc != nullptr) {
                                        for (size_t i = 0; i < outCount; i++) {
                                            ScopedTensorDesc descGuard{createOutDesc(executor, i), destroyDesc};
                                            if (descGuard.desc == nullptr) {
                                                continue;
                                            }
                                            json one;
                                            dumpOne(descGuard.desc, one);
                                            outputs.push_back(one);
                                        }
                                    }
                                    result["graphOutputs"] = outputs;
                                }
                                if (executor != nullptr && execDestroy != nullptr) {
                                    execDestroy(&executor);
                                }
                            }
                            if (destroy != nullptr) {
                                destroy(&compilation);
                            }
                            void* plain = constructBuf(model.data(), model.size());
                            if (plain != nullptr) {
                                if (setDevice != nullptr && npuDevice != 0) {
                                    result["setDevicePlainRc"] = setDevice(plain, npuDevice);
                                }
                                result["buildPlainRc"] = build(plain);
                                if (destroy != nullptr) {
                                    destroy(&plain);
                                }
                            }
                        }
                    }
                }
            }
        }
        text = DumpJsonSafe(result);
        if (!omcPath.empty()) {
            std::ofstream dumpOut(omcPath + ".graph.json", std::ios::binary | std::ios::trunc);
            if (dumpOut.good()) {
                dumpOut << text;
            }
        }
    } catch (const std::exception& e) {
        text = DumpJsonSafe(json{{"error", std::string("probeNn exception: ") + e.what()}});
    } catch (...) {
        text = R"({"error":"probeNn unknown exception"})";
    }
    napi_value out = nullptr;
    napi_create_string_utf8(env, text.c_str(), text.size(), &out);
    return out;
}

} // namespace

// 读取 omc 内可打印片段，判断是否含 cann-local-lm 期望的 KV 工位命名/权重特性
napi_value OmcCompat(napi_env env, napi_callback_info info)
{
    std::string text;
    try {
        size_t argc = 1;
        napi_value args[1] = {nullptr};
        napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
        std::string path;
        if (argc >= 1 && args[0] != nullptr) {
            path = GetNapiStringSafe(env, args[0]);
        }
        json result;
        result["path"] = path;
        // 流式扫描（见 omc_scan.h）：不再把整个 .omc 读成 std::string，
        // 1GB 级产物从「十几秒 + 等量内存」降到「按块扫描、命中即退出 + 结果缓存」。
        const OmcScanResult scan = ScanOmcFile(path);
        result["ok"] = scan.readOk;
        result["bytes"] = scan.bytes;
        result["scanned"] = scan.scanned;
        result["kvSlots"] = scan.kvSlots;
        result["shareWeightAttr"] = scan.shareWeight;
        result["truncated"] = scan.truncated;
        result["elapsedMs"] = scan.elapsedMs;
        // truncated = 扫描上限内没找到 needle，无法断言不兼容 → 交由引擎判定
        result["compatible"] = scan.readOk && !scan.clearlyIncompatible();
        if (!scan.readOk) {
            result["message"] = "omc 不可读";
        } else if (scan.clearlyIncompatible()) {
            result["message"] = "模型缺少 cann-local-lm 约定的 KV 工位（past_key_in / past_key_values_ / "
                                "kv_N），非本引擎导出格式";
        } else if (scan.shareWeight) {
            result["message"] = "模型使用特殊权值共享特性，需要设备 NNRT 支持 extension config";
        }
        text = DumpJsonSafe(result);
    } catch (const std::exception& e) {
        text = DumpJsonSafe(json{{"ok", false}, {"error", std::string("omcCompat exception: ") + e.what()}});
    } catch (...) {
        text = R"({"ok":false,"error":"omcCompat unknown exception"})";
    }
    napi_value out = nullptr;
    napi_create_string_utf8(env, text.c_str(), text.size(), &out);
    return out;
}

napi_value InitNnProbe(napi_env env, napi_value exports)
{
    napi_property_descriptor desc[] = {
        {"probeNn", nullptr, ProbeNn, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"omcCompat", nullptr, OmcCompat, nullptr, nullptr, nullptr, napi_default, nullptr},
    };
    napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);
    return exports;
}

} // namespace modeldock
