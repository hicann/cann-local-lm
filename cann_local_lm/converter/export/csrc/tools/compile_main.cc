// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "ge/ge_api_v2.h"
#include "graph/graph.h"
#include "graph/attr_value.h"
#include "graph/ge_error_codes.h"
#include "graph/ascend_string.h"
#include "ge/ge_ir_build.h"
#include "torch_delegate/epair_model_loader.h"
#include <cctype>
#include <iostream>
#include <string>
#include <vector>
#include <cstdlib>
#include <filesystem>
#include <dlfcn.h>
#include <unistd.h>

// ── CustomPass: fix QuantBatchMatmulV4 x1/x2 format after SecondInferformat ──
// 注册逻辑在独立 .so (libcustom_pass_plugin.so, 旧 ABI 编译) 中, 由 dlopen 加载。
// 必须在 aclgrphBuildInitialize 之前 dlopen, 使 PassReceiver 静态初始化
// 将 pass 注册到 libregister.so 全局注册表。
static void* LoadCustomPassPlugin()
{
    // 1. 优先同目录 libcustom_pass_plugin.so
    // 2. 回退 LD_LIBRARY_PATH 搜索
    void* handle = dlopen("libcustom_pass_plugin.so", RTLD_NOW | RTLD_GLOBAL);
    if (handle == nullptr) {
        std::cerr << "[WARN] dlopen libcustom_pass_plugin.so failed: " << dlerror() << std::endl;
        std::cerr << "[WARN] QuantBatchMatmulV4 format fix CustomPass NOT loaded." << std::endl;
    } else {
        std::cout << "[INFO] CustomPass plugin loaded (libcustom_pass_plugin.so)" << std::endl;
    }
    return handle;
}

namespace {

const char* kStageSep = "========================================";

void PrintStage(size_t index, size_t total, const std::string& name)
{
    std::cout << std::endl;
    std::cout << kStageSep << std::endl;
    std::cout << " [" << index << "/" << total << "] " << name << std::endl;
    std::cout << kStageSep << std::endl;
}

// Split a tap list value by ';' or ',' (trim whitespace). 支持 --tap "a;b;c" / --tap=a,b / 多次 --tap 混用.
std::vector<std::string> SplitTapList(const std::string& s)
{
    std::vector<std::string> out;
    std::string cur;
    auto flush = [&out, &cur]() {
        size_t b = 0, e = cur.size();
        while (b < e && std::isspace(static_cast<unsigned char>(cur[b])))
            ++b;
        while (e > b && std::isspace(static_cast<unsigned char>(cur[e - 1])))
            --e;
        if (e > b)
            out.push_back(cur.substr(b, e - b));
        cur.clear();
    };
    for (char c : s) {
        if (c == ';' || c == ',')
            flush();
        else
            cur.push_back(c);
    }
    flush();
    return out;
}

std::map<ge::AscendString, ge::AscendString> GlobalOptionsWithSoc(const std::string& soc_version)
{
    std::map<ge::AscendString, ge::AscendString> opts;
    if (!soc_version.empty()) {
        opts.emplace(ge::AscendString("ge.socVersion"), ge::AscendString(soc_version.c_str()));
    }
    if (const char* v = std::getenv("GE_FUSION_SWITCH_FILE")) {
        opts.emplace(ge::AscendString("ge.fusionSwitchFile"), ge::AscendString(v));
    }
    if (const char* cache = std::getenv("GE_OP_COMPILER_CACHE_DIR"); cache && *cache) {
        opts.emplace(ge::AscendString("ge.op_compiler_cache_dir"), ge::AscendString(cache));
    }
    if (const char* v = std::getenv("GE_JIT_COMPILE")) {
        opts.emplace(ge::AscendString("ge.jit_compile"), ge::AscendString(v));
    }
    return opts;
}

// GE may append the host OS and CPU to an OM containing host kernels. Publish
// the requested name for both graph types, even if an older OM already exists.
ge::graphStatus SaveA3Model(const std::string& output_name, const ge::ModelBufferData& model)
{
    namespace fs = std::filesystem;
    const fs::path output = fs::absolute(output_name);
    const std::string prefix = output.filename().string() + ".building-" + std::to_string(getpid());
    const auto status = ge::aclgrphSaveModel((output.parent_path() / prefix).c_str(), model);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    for (const auto& entry : fs::directory_iterator(output.parent_path())) {
        const auto& path = entry.path();
        const auto stem = path.stem().string();
        if (path.extension() == ".om" && (stem == prefix || stem.rfind(prefix + "_", 0) == 0)) {
            fs::rename(path, output.string() + ".om");
            return ge::GRAPH_SUCCESS;
        }
    }
    std::cerr << "[ERROR] GE saved no OM for " << output << std::endl;
    return ge::GRAPH_FAILED;
}

std::string DeriveOutputName(const std::string& model_json_path)
{
    std::string filename = model_json_path;
    size_t last_sep = filename.find_last_of('/');
    if (last_sep != std::string::npos) {
        filename = filename.substr(last_sep + 1);
    }
    const std::string kEpSuffix = "_ep_json_with_ascend_ir.json";
    if (filename.size() >= kEpSuffix.size() &&
        filename.compare(filename.size() - kEpSuffix.size(), kEpSuffix.size(), kEpSuffix) == 0) {
        std::string stem = filename.substr(0, filename.size() - kEpSuffix.size());
        return stem.empty() ? std::string("model") : stem;
    }
    const std::string kJsonSuffix = ".json";
    if (filename.size() >= kJsonSuffix.size() &&
        filename.compare(filename.size() - kJsonSuffix.size(), kJsonSuffix.size(), kJsonSuffix) == 0) {
        filename = filename.substr(0, filename.size() - kJsonSuffix.size());
    }
    return filename.empty() ? std::string("model") : filename;
}

// GE accepts an empty value, 0 (weights embedded in the OM), 1 (one file per weight) and
// 2 (one combined file for all weights).
bool ExternalWeightValueValid(const std::string& value)
{
    return value.empty() || value == "0" || value == "1" || value == "2";
}

std::string ToLower(std::string value)
{
    for (auto& ch : value) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return value;
}

// GE looks a SoC up by its exact name among the platform_config ini files of the CANN
// toolkit; a name missing there makes GE abort while initializing. Without a known
// platform_config directory the check is left to GE.
bool SocVersionSupported(const std::string& soc_version, const std::string& cann_home, std::string& case_match)
{
    if (cann_home.empty()) {
        return true;
    }
    const std::string kSuffix = "/data/platform_config";
    const std::vector<std::string> dirs = {cann_home + "/aarch64-linux" + kSuffix,
                                           cann_home + "/x86_64-linux" + kSuffix, cann_home + kSuffix};
    const std::string soc_lower = ToLower(soc_version);
    bool found_dir = false;
    for (const auto& dir : dirs) {
        std::error_code ec;
        if (!std::filesystem::is_directory(dir, ec)) {
            continue;
        }
        found_dir = true;
        for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
            if (entry.path().extension() != ".ini") {
                continue;
            }
            const std::string name = entry.path().stem().string();
            if (name == soc_version) {
                return true;
            }
            if (case_match.empty() && ToLower(name) == soc_lower) {
                case_match = name;
            }
        }
    }
    return !found_dir;
}

} // namespace

int main(int argc, char* argv[])
{
    // 解析: --tap "a;b;c" (单条 flag, ;/, 分隔) + 位置参数 [model_json] [weights_index] [output_name]
    std::vector<std::string> tap_outputs;
    std::vector<std::string> positional;
    std::string export_air;
    bool tap_seen = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--export-air") {
            if (!export_air.empty() || i + 1 >= argc || argv[i + 1][0] == '\0') {
                std::cerr << "[ERROR] --export-air requires one output path" << std::endl;
                std::quick_exit(EXIT_FAILURE);
            }
            export_air = argv[++i];
        } else if (arg == "--tap" || arg.rfind("--tap=", 0) == 0) {
            if (tap_seen) {
                std::cerr << "[ERROR] multiple --tap not allowed; use ONE --tap with ';' / ',' separated list,"
                          << " e.g. --tap \"mm;add_1\"" << std::endl;
                return -1;
            }
            tap_seen = true;
            std::string val;
            if (arg == "--tap") {
                if (i + 1 >= argc) {
                    std::cerr << "[ERROR] --tap requires a tensor name list (e.g. --tap \"mm;add_1\")" << std::endl;
                    return -1;
                }
                val = argv[++i];
            } else {
                val = arg.substr(6);
            }
            std::vector<std::string> parts = SplitTapList(val);
            if (parts.empty()) {
                std::cerr << "[ERROR] --tap has no valid names after splitting (e.g. --tap \"mm;add_1\")" << std::endl;
                return -1;
            }
            tap_outputs = std::move(parts);
        } else {
            positional.push_back(arg);
        }
    }

    if (positional.size() < 2 || (!export_air.empty() && positional.size() != 2)) {
        std::cerr << "[ERROR] Usage: " << argv[0]
                  << " <model_json_path> <weights_index_path> [output_name] [--tap \"<name>;<name>...\"]" << std::endl;
        std::cerr << "  or: " << argv[0] << " --export-air <path> <model_json_path> <weights_index_path>" << std::endl;
        std::cerr << "  output_name defaults to the model_json filename stem" << std::endl;
        std::cerr << "  --tap \"n1;n2\"  tap intermediate FX output tensors as extra graph outputs"
                  << " (ONE --tap, ';' / ',' separated; single-output node uses node.name, e.g. \"mm;add_1\")"
                  << std::endl;
        if (!export_air.empty()) {
            std::quick_exit(EXIT_FAILURE);
        }
        return -1;
    }

    const char* external_weight_env = std::getenv("GE_EXTERNAL_WEIGHT");
    const std::string external_weight = (external_weight_env != nullptr) ? external_weight_env : "";
    if (!ExternalWeightValueValid(external_weight)) {
        std::cerr << "[ERROR] GE_EXTERNAL_WEIGHT='" << external_weight
                  << "' is invalid; expected 0 (weights embedded in the OM), 1 (one file per weight)"
                     " or 2 (one combined file for all weights)"
                  << std::endl;
        return -1;
    }

    constexpr size_t kTotalStages = 3;
    const std::string model_json_path = positional[0];
    const std::string weights_index_path = positional[1];
    const std::string output_name = (positional.size() >= 3) ? positional[2] : DeriveOutputName(model_json_path);

    // [1/3] Load epair and build GE Graph
    PrintStage(1, kTotalStages, "Load epair and build GE Graph");
    std::cout << "  model_json:   " << model_json_path << std::endl;
    std::cout << "  weights_index:" << weights_index_path << std::endl;
    std::cout << "  output_name: " << output_name << std::endl;

    const char* soc_env = std::getenv("SOC_VERSION");
    const std::string soc_version = (soc_env != nullptr) ? std::string(soc_env) : std::string("KirinX90");
    if (soc_env == nullptr) {
        std::cout << "[INFO] SOC_VERSION is not set; using " << soc_version << std::endl;
    }
    const char* cann_home_env = std::getenv("ASCEND_HOME_PATH");
    const std::string cann_home = (cann_home_env != nullptr) ? cann_home_env : "";
    std::string soc_case_match;
    if (!SocVersionSupported(soc_version, cann_home, soc_case_match)) {
        std::cerr << "[ERROR] SOC_VERSION='" << soc_version << "' is not a SoC of the CANN toolkit at " << cann_home
                  << " (no platform_config/" << soc_version << ".ini)." << std::endl;
        if (!soc_case_match.empty()) {
            std::cerr << "        SoC names are case-sensitive; use '" << soc_case_match << "'." << std::endl;
        }
        return -1;
    }
    std::map<ge::AscendString, ge::AscendString> init_options = GlobalOptionsWithSoc(soc_version);

    // Case-insensitive, matching Python is_ascend_a3/is_ascend_a5/is_ascend_edge.
    const std::string soc_lower = ToLower(soc_version);
    const bool is_kirin = soc_lower.rfind("kirin", 0) == 0;
    const bool is_a3 = soc_lower.rfind("ascend910_93", 0) == 0;
    // ascend910_95: keep in sync with Python is_ascend_a5 (torchair is_arch35 naming).
    const bool is_a5 = soc_lower.rfind("ascend950", 0) == 0 || soc_lower.rfind("ascend910_95", 0) == 0;
    const bool is_edge350 = soc_lower.rfind("ascend350", 0) == 0;
    const bool is_ascend_dc = is_a3 || is_a5;
    // All Ascend SoCs here (A3/A5 datacenter + 350 edge) save a plain .om via the
    // GE offline flow and auto-relocate external weights; only Kirin goes mobile (.omc).
    const bool is_ascend = is_ascend_dc || is_edge350;
    if (is_ascend_dc) {
        // ChunkGatedDeltaRule requires a BF16 recurrent state on datacenter SoCs.
        // GE can promote it to FP32 and select a kernel unavailable on the device.
        init_options.emplace(ge::AscendString("ge.exec.precision_mode"), ge::AscendString("must_keep_origin_dtype"));
    } else if (is_edge350) {
        // 350 qwen3.5 no-ops decomposition computes chunk_gated_delta_rule in FP32
        // (Neumann doubling). GE's default precision mode downgrades FP32
        // BatchMatMulV3 to FP16 on ascend350 (peak |A^2^j| intermediates can
        // overflow fp16 range on real weight distributions) — keep origin dtype.
        init_options.emplace(ge::AscendString("ge.exec.precision_mode"), ge::AscendString("must_keep_origin_dtype"));
        std::cout << "[INFO] ascend350: ge.exec.precision_mode=must_keep_origin_dtype" << std::endl;
    }
    // Weight externalization: only Kirin sets ge.externalWeightDir explicitly; Ascend
    // SoCs (A3/A5/350/A2) must NOT — GE there auto-relocates weights to <om>/weight,
    // gated only by the ge.externalWeight build option. An explicit extDir leaves a
    // dir prefix in the FileConstant location that the load side prepends again
    // (file_constant_kernel) -> aclmdlLoadFromFile 500002.
    std::string weight_dir_path;
    if (export_air.empty() && !external_weight.empty() && external_weight != "0" && is_kirin) {
        std::filesystem::path weight_dir = std::filesystem::path(output_name).parent_path() / "weight";
        std::filesystem::create_directories(weight_dir);
        weight_dir_path = weight_dir.string();
        init_options.emplace(ge::AscendString("ge.externalWeightDir"), ge::AscendString(weight_dir_path.c_str()));
        std::cout << "[INFO] ge.externalWeightDir=" << weight_dir_path << std::endl;
    }
    // Load CustomPass plugin (must be before aclgrphBuildInitialize so PassReceiver
    // static init registers the pass into libregister.so global registry)
    void* custom_pass_handle = LoadCustomPassPlugin();
    (void)custom_pass_handle; // keep alive for process lifetime

    ge::graphStatus init_status = aclgrphBuildInitialize(init_options);
    if (init_status != ge::GRAPH_SUCCESS) {
        std::cerr << "[ERROR] aclgrphBuildInitialize failed, status: " << init_status << std::endl;
        return -1;
    }
    td::EpairModelLoader loader(model_json_path.c_str(), weights_index_path.c_str(), tap_outputs);
    if (!tap_outputs.empty()) {
        std::cout << "[INFO] tap outputs (" << tap_outputs.size() << "):";
        for (const auto& t : tap_outputs)
            std::cout << " " << t;
        std::cout << std::endl;
    }
    std::cout << "[PASS] EpairModelLoader constructed" << std::endl;

    // [2/3] Extract GE Graph (also validates initialization)
    PrintStage(2, kTotalStages, "Extract GE Graph");

    ge::Graph graph("delegate_graph");
    td::Status graph_status = loader.GetGEGraph(&graph);
    if (graph_status != td::SUCCESS) {
        std::cerr << "[ERROR] GetGEGraph failed, status: " << graph_status << std::endl;
        ge::aclgrphBuildFinalize();
        std::cerr.flush();
        std::quick_exit(-1);
    }
    std::cout << "[PASS] GE Graph extracted successfully" << std::endl;

    // QuantBatchMatmulV4 x1/x2 format 修正由 ge_symbol_bridge.cpp 的 CustomPass 在
    // kAfterOriginGraphOptimize 阶段执行 (GE SecondInferformat 之后), 不在此处修改
    // (BuildModel 前修改会被内部 pass 覆盖)。

    // 可选: 保存编译前 GE 图为 .air (ge::Graph::SaveToFile, 二进制 protobuf).
    // env SAVE_AIR_FILE=<path> 触发; 若仅设 SAVE_AIR=1 则用 <output_name>.air.
    std::string air_path = export_air;
    if (!export_air.empty()) {
        PrintStage(3, kTotalStages, "Export AIR");
    } else if (const char* air_env = std::getenv("SAVE_AIR_FILE"); air_env != nullptr && air_env[0] != '\0') {
        air_path = air_env;
    } else if (const char* air = std::getenv("SAVE_AIR"); air != nullptr && air[0] == '1') {
        air_path = output_name + ".air";
    }
    if (!air_path.empty()) {
        const ge::graphStatus save_status = graph.SaveToFile(air_path.c_str());
        if (save_status == ge::GRAPH_SUCCESS) {
            std::cout << "[PASS] graph.SaveToFile saved: " << air_path << std::endl;
        } else {
            std::cerr << (export_air.empty() ? "[WARN]" : "[ERROR]") << " graph.SaveToFile failed: " << save_status
                      << std::endl;
        }
        if (!export_air.empty()) {
            ge::aclgrphBuildFinalize();
            std::quick_exit(save_status == ge::GRAPH_SUCCESS ? EXIT_SUCCESS : EXIT_FAILURE);
        }
    }

    // [3/3] Compile graph
    PrintStage(3, kTotalStages, "Compile graph");

    std::cout << "[PASS] aclgrphBuildInitialize succeeded" << std::endl;

    ge::ModelBufferData model;
    std::map<ge::AscendString, ge::AscendString> build_options;
    build_options.emplace(ge::AscendString("input_format"), ge::AscendString("ND"));
    if (const char* v = std::getenv("GE_BUFFER_OPT")) {
        build_options.emplace(ge::AscendString("ge.bufferOptimize"), ge::AscendString(v));
    }
    if (const char* v = std::getenv("GE_OO_LEVEL")) {
        build_options.emplace(ge::AscendString("ge.oo.level"), ge::AscendString(v));
    }
    if (const char* v = std::getenv("GE_OPT_SWITCH")) {
        build_options.emplace(ge::AscendString("ge.optimizationSwitch"), ge::AscendString(v));
    }
    if (!external_weight.empty()) {
        build_options.emplace(ge::AscendString("ge.externalWeight"), ge::AscendString(external_weight.c_str()));
        std::cout << "[INFO] ge.externalWeight=" << external_weight << " (0=内嵌/1=分文件/2=全合一)" << std::endl;
    } else {
        std::cout
            << "[INFO] ge.externalWeight 未设置: 权重内嵌进 OM (设置 GE_EXTERNAL_WEIGHT=2 生成外置权重目录 weight/)"
            << std::endl;
    }
    // Some mobile GE builds select OMC by default and reject an explicit offline mode.
    const char* disable_offline_mode = std::getenv("CANN_LM_DISABLE_OFFLINE_MODE");
    if (soc_lower == "kirinx90" && (disable_offline_mode == nullptr || std::string(disable_offline_mode) != "1")) {
        build_options.emplace(ge::AscendString("ge.offlineMode"), ge::AscendString("40"));
    }
    ge::graphStatus build_status = aclgrphBuildModel(graph, build_options, model);
    if (build_status != ge::GRAPH_SUCCESS) {
        std::cerr << "[ERROR] aclgrphBuildModel failed, status: " << build_status << std::endl;
        ge::aclgrphBuildFinalize();
        std::cerr.flush();
        std::quick_exit(-1);
    }
    std::cout << "[PASS] aclgrphBuildModel succeeded" << std::endl;

    // kirinx90里面调用aclgrphSaveModel流程里面自己调用的SaveToOmModel流程
    const std::string mobile_tmp = "onlinec";
    if (is_kirin && std::filesystem::exists(mobile_tmp)) {
        const std::string dst = output_name + ".omc";
        std::filesystem::rename(mobile_tmp, dst);
        std::cout << "[PASS] mobile model path: renamed " << mobile_tmp << " -> " << dst
                  << " (size: " << std::filesystem::file_size(dst) << " bytes)" << std::endl;
    } else {
        std::cout << "[INFO] model size: " << model.length << " bytes" << std::endl;
        // Ascend (A3/A5/350): GE may append a host os/arch suffix to the OM;
        // SaveA3Model normalizes it back to <output_name>.om.
        ge::graphStatus save_status = is_ascend ? SaveA3Model(output_name, model) :
                                                  ge::aclgrphSaveModel(output_name.c_str(), model);
        if (save_status != ge::GRAPH_SUCCESS) {
            std::cerr << "[ERROR] aclgrphSaveModel failed, status: " << save_status << std::endl;
            ge::aclgrphBuildFinalize();
            std::cerr.flush();
            std::quick_exit(-1);
        }
        std::cout << "[PASS] aclgrphSaveModel succeeded, " << output_name << ".om generated" << std::endl;
    }

    ge::aclgrphBuildFinalize();
    std::cout << "[PASS] aclgrphBuildFinalize succeeded" << std::endl;

    std::cout << std::endl;
    std::cout << kStageSep << std::endl;
    std::cout << " All " << kTotalStages << " stages passed" << std::endl;
    std::cout << kStageSep << std::endl;
    std::cout.flush();
    std::quick_exit(0);
}
