// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "api/c/c_api.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double ElapsedMs(Clock::time_point t0, Clock::time_point t1)
{
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

bool ReadFileToString(const std::string& path, std::string* out)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    *out = ss.str();
    return true;
}

uint64_t ReadMemInfoKb(const char* key)
{
    std::ifstream in("/proc/meminfo");
    std::string line;
    const std::size_t klen = std::strlen(key);
    while (std::getline(in, line)) {
        if (line.compare(0, klen, key) == 0 && line.size() > klen && line[klen] == ':') {
            const char* p = line.c_str() + klen + 1;
            while (*p == ' ' || *p == '\t') {
                ++p;
            }
            return std::strtoull(p, nullptr, 10);
        }
    }
    return 0;
}

uint64_t FileSizeOrZero(const std::string& path)
{
    std::error_code ec;
    const auto sz = std::filesystem::file_size(path, ec);
    return ec ? 0 : static_cast<uint64_t>(sz);
}

uint64_t DirWeightBytes(const std::string& dir, int* file_count, bool* has_w0)
{
    uint64_t total = 0;
    *file_count = 0;
    *has_w0 = false;
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) {
        return 0;
    }
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) {
            continue;
        }
        const std::string fname = entry.path().filename().string();
        if (fname.size() >= 7 && fname.compare(fname.size() - 7, 7, ".weight") == 0) {
            total += static_cast<uint64_t>(entry.file_size(ec));
            ++(*file_count);
            if (fname == "weight_0.weight") {
                *has_w0 = true;
            }
        }
    }
    return total;
}

struct StreamTiming {
    Clock::time_point submit_time;
    Clock::time_point first_cb_time;
    Clock::time_point last_cb_time;
    std::vector<double> inter_ms;
    std::size_t callbacks = 0;
};

void OnTokenCallback(CANN_LMEngine_TokenId /*token*/, const char* /*text*/, size_t /*text_len*/, void* user_data)
{
    auto* st = static_cast<StreamTiming*>(user_data);
    const auto now = Clock::now();
    if (st->callbacks == 0) {
        st->first_cb_time = now;
    } else {
        st->inter_ms.push_back(ElapsedMs(st->last_cb_time, now));
    }
    st->last_cb_time = now;
    ++st->callbacks;
}

std::vector<std::string> SplitComma(const std::string& s)
{
    std::vector<std::string> out;
    std::size_t pos = 0;
    while (pos <= s.size()) {
        const std::size_t comma = s.find(',', pos);
        const std::string item = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
        if (!item.empty()) {
            out.push_back(item);
        }
        if (comma == std::string::npos) {
            break;
        }
        pos = comma + 1;
    }
    return out;
}

void PrintHelp(const char* prog)
{
    std::printf(
        "Usage: %s [options]\n"
        "  --model-dir <dir>              Model directory (default: .)\n"
        "  --shared <0|1>                 isEnableSharedWeight (default: 1)\n"
        "  --prompt-tokens <N>            Approx prompt token count (default: 8)\n"
        "  --decode-steps <K>             max_tokens per turn (default: 16)\n"
        "  --prompt-text <str>            Explicit single-turn prompt text\n"
        "  --prompt-file <path>           Read single-turn prompt text from file\n"
        "  --multi-turn-files <f1,f2,...> Comma-separated prompt files in one Context\n"
        "  --multi-turn-dir <dir>         Directory of sorted *.txt turn files in one Context\n"
        "  --multi-turn-append <0|1>      1 = accumulate prior prompt+reply+next file (default: 0)\n"
        "  --multi-turn-delta <0|1>       1 = send delta turns and prepend cached history in engine (default: 0)\n"
        "  --chat-template <0|1>          With --multi-turn-append 1, wrap turns in Qwen ChatML (default: 0)\n"
        "  --meta-json <path>             Override model.json path (default: <model-dir>/model.json)\n"
        "  --tokenizer-type <type>        Tokenizer type: Qwen|BPE|SPM (default: Qwen)\n"
        "  --reserve-gib <G>              RAM safety reserve in GiB (default: 4.0)\n"
        "  --ram-check-only               Only run RAM prediction & gate check, do not load\n"
        "  --help                         Show this help\n",
        prog);
}

bool RunOneTurn(CANN_LMEngine_Executor* exec, int turn_idx, bool multi_turn, const std::string& prompt_text,
                int decode_steps, std::string* reply_out)
{
    CANN_LMEngine_SamplingParams sp{};
    sp.temperature = 0.0f;
    sp.top_k = 0;
    sp.top_p = 1.0f;
    sp.seed = 0;
    sp.repetition_penalty = 1.0f;

    CANN_LMEngine_RequestOptions ro{};
    ro.max_tokens = decode_steps;

    StreamTiming timing{};
    timing.submit_time = Clock::now();
    CANN_LMEngine_Request* req = nullptr;
    CANN_LMEngine_Status st = CANN_LMEngine_ExecutorGenerateAsync(exec, prompt_text.c_str(), &sp, &ro, &req,
                                                                  OnTokenCallback, &timing);
    if (st != CANN_LM_ENGINE_SUCCESS || !req) {
        std::fprintf(stderr, "ERROR: ExecutorGenerateAsync failed on turn %d (status=%d)\n", turn_idx, st);
        return false;
    }

    CANN_LMEngine_Result res{};
    st = CANN_LMEngine_RequestWait(req, &res);
    const auto done_time = Clock::now();
    CANN_LMEngine_RequestDestroy(req);
    if (st != CANN_LM_ENGINE_SUCCESS) {
        std::fprintf(stderr, "ERROR: RequestWait failed on turn %d (status=%d)\n", turn_idx, st);
        CANN_LMEngine_ResultDestroy(&res);
        return false;
    }

    const double total_ms = ElapsedMs(timing.submit_time, done_time);
    const double prefill_ms = (timing.callbacks > 0) ? ElapsedMs(timing.submit_time, timing.first_cb_time) : total_ms;
    const double decode_ms = (timing.callbacks > 0) ? ElapsedMs(timing.first_cb_time, done_time) : 0.0;
    const std::size_t decode_steps_actual = (res.token_ids_count > 1) ? (res.token_ids_count - 1) : 0;
    const double ms_per_tok = (decode_steps_actual > 0) ? (decode_ms / static_cast<double>(decode_steps_actual)) : 0.0;
    const double tok_s = (decode_ms > 0.0 && decode_steps_actual > 0) ?
                             (static_cast<double>(decode_steps_actual) * 1000.0 / decode_ms) :
                             0.0;

    if (multi_turn) {
        std::printf("=== TURN %d ===\n", turn_idx);
        std::printf("TURN=%d PROMPT_CHARS=%zu PREFILL_WALL_MS=%.2f DECODE_WALL_MS=%.2f DECODE_STEPS=%zu "
                    "DECODE_MS_PER_TOK=%.2f DECODE_TOK_S=%.2f GENERATED_TOKENS=%zu FINISH_REASON=%d\n",
                    turn_idx, prompt_text.size(), prefill_ms, decode_ms, decode_steps_actual, ms_per_tok, tok_s,
                    res.token_ids_count, static_cast<int>(res.finish_reason));
    } else {
        std::printf("=== INFERENCE ===\n");
        std::printf("prompt_chars=%zu\n", prompt_text.size());
        std::printf("finish_reason=%d generated_tokens=%zu callbacks=%zu total_wall_ms=%.2f\n",
                    static_cast<int>(res.finish_reason), res.token_ids_count, timing.callbacks, total_ms);
        std::printf(
            "PREFILL_WALL_MS=%.2f DECODE_WALL_MS=%.2f DECODE_STEPS=%zu DECODE_MS_PER_TOK=%.2f DECODE_TOK_S=%.2f\n",
            prefill_ms, decode_ms, decode_steps_actual, ms_per_tok, tok_s);
    }

    std::printf("CALLBACK_INTER_TOKEN_MS:");
    for (double dt : timing.inter_ms) {
        std::printf(" %.2f", dt);
    }
    if (timing.callbacks > 0) {
        std::printf(" (final->done=%.2f)", ElapsedMs(timing.last_cb_time, done_time));
    }
    std::printf("\n");

    std::printf("GENERATED_TOKEN_IDS:");
    for (std::size_t i = 0; i < res.token_ids_count; ++i) {
        std::printf("%s%" PRIu32, (i == 0 ? " " : ","), res.token_ids[i]);
    }
    std::printf("\n");

    const std::string reply_text = res.text ? std::string(res.text) : std::string();
    std::printf("DECODED_TEXT_BEGIN\n%s\nDECODED_TEXT_END\n", reply_text.c_str());
    std::fflush(stdout);

    if (reply_out) {
        *reply_out = reply_text;
    }
    CANN_LMEngine_ResultDestroy(&res);
    return true;
}

} // namespace

int main(int argc, char** argv)
{
    std::string model_dir = ".";
    bool shared = true;
    int prompt_tokens_req = 8;
    int decode_steps = 16;
    std::string prompt_text;
    std::string prompt_file;
    std::string multi_turn_files_arg;
    std::string multi_turn_dir;
    bool multi_turn_append = false;
    bool multi_turn_delta = false;
    bool chat_template = false;
    std::string meta_json;
    std::string tokenizer_type = "Qwen";
    double reserve_gib = 4.0;
    bool ram_check_only = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", name);
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            PrintHelp(argv[0]);
            return 0;
        } else if (arg == "--model-dir") {
            model_dir = need_val("--model-dir");
        } else if (arg == "--shared") {
            shared = (std::atoi(need_val("--shared").c_str()) != 0);
        } else if (arg == "--prompt-tokens") {
            prompt_tokens_req = std::atoi(need_val("--prompt-tokens").c_str());
        } else if (arg == "--decode-steps") {
            decode_steps = std::atoi(need_val("--decode-steps").c_str());
        } else if (arg == "--prompt-text") {
            prompt_text = need_val("--prompt-text");
        } else if (arg == "--prompt-file") {
            prompt_file = need_val("--prompt-file");
        } else if (arg == "--multi-turn-files") {
            multi_turn_files_arg = need_val("--multi-turn-files");
        } else if (arg == "--multi-turn-dir") {
            multi_turn_dir = need_val("--multi-turn-dir");
        } else if (arg == "--multi-turn-append") {
            multi_turn_append = (std::atoi(need_val("--multi-turn-append").c_str()) != 0);
        } else if (arg == "--multi-turn-delta") {
            multi_turn_delta = (std::atoi(need_val("--multi-turn-delta").c_str()) != 0);
        } else if (arg == "--chat-template") {
            chat_template = (std::atoi(need_val("--chat-template").c_str()) != 0);
        } else if (arg == "--meta-json") {
            meta_json = need_val("--meta-json");
        } else if (arg == "--tokenizer-type") {
            tokenizer_type = need_val("--tokenizer-type");
        } else if (arg == "--reserve-gib") {
            reserve_gib = std::atof(need_val("--reserve-gib").c_str());
        } else if (arg == "--ram-check-only") {
            ram_check_only = true;
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", arg.c_str());
            return 2;
        }
    }

    if (meta_json.empty()) {
        meta_json = model_dir + "/model.json";
    }
    const std::string prefill_omc = model_dir + "/prefill.omc";
    const std::string decode_omc = model_dir + "/decode.omc";
    const std::string weight_dir = model_dir + "/weight";
    const std::string tokenizer_json = model_dir + "/tokenizer.json";

    int w_files = 0;
    bool has_w0 = false;
    const uint64_t w_bytes = DirWeightBytes(weight_dir, &w_files, &has_w0);
    uint64_t emb_bytes = FileSizeOrZero(model_dir + "/embeddings.bin");
    if (emb_bytes == 0) {
        emb_bytes = FileSizeOrZero(model_dir + "/embeddings.lut12.bin");
    }
    if (emb_bytes == 0) {
        emb_bytes = FileSizeOrZero(model_dir + "/embedding.bin");
    }
    std::string meta_text;
    const bool emb_in_flash = ReadFileToString(meta_json, &meta_text) &&
                              (meta_text.find("in_flash") != std::string::npos);

    const char* mtp3_env = std::getenv("CANN_LLM_MTP3");
    const bool is_qwen4 = (meta_text.find("\"qwen4\"") != std::string::npos);
    const bool mtp3_allowed = is_qwen4 || !(mtp3_env != nullptr && std::strcmp(mtp3_env, "0") == 0);
    bool mtp3_active = false;
    uint64_t mtp3_bytes = 0;
    if (mtp3_allowed) {
        uint64_t verify_bytes = 0;
        const char* verify_env = std::getenv("CANN_LLM_MTP3_VERIFY_OMC");
        if (verify_env != nullptr && verify_env[0] != '\0') {
            verify_bytes = FileSizeOrZero(verify_env);
        }
        if (verify_bytes == 0) {
            verify_bytes = FileSizeOrZero(model_dir + "/verify_s4.omc");
        }
        const uint64_t draft_bytes = FileSizeOrZero(model_dir + "/mtp_draft.omc");
        const uint64_t draft_prefill_bytes = FileSizeOrZero(model_dir + "/draft_prefill.omc");
        const uint64_t rotary_bytes = FileSizeOrZero(model_dir + "/rotary.bin");
        if (verify_bytes > 0 && draft_bytes > 0 && draft_prefill_bytes > 0 && rotary_bytes > 0) {
            mtp3_active = true;
            mtp3_bytes = verify_bytes + draft_bytes + draft_prefill_bytes + rotary_bytes;
        }
    }
    const bool load_decode = !mtp3_active;
    const uint64_t omc_bytes = FileSizeOrZero(prefill_omc) + (load_decode ? FileSizeOrZero(decode_omc) : 0) +
                               mtp3_bytes;
    const double w_mib = static_cast<double>(w_bytes) / (1024.0 * 1024.0);
    const double emb_mib = static_cast<double>(emb_bytes) / (1024.0 * 1024.0);
    const double omc_mib = static_cast<double>(omc_bytes) / (1024.0 * 1024.0);

    std::printf("=== CONFIG ===\n");
    std::printf("model_dir=%s\nisEnableSharedWeight=%d\nprompt_tokens_req=%d decode_steps=%d tokenizer_type=%s\n",
                model_dir.c_str(), shared ? 1 : 0, prompt_tokens_req, decode_steps, tokenizer_type.c_str());
    std::printf("weight_files=%d has_weight0=%d total_mib=%.2f embeddings_mib=%.2f omc_mib=%.2f "
                "emb_in_flash=%d mtp3=%d\n",
                w_files, has_w0 ? 1 : 0, w_mib, emb_mib, omc_mib, emb_in_flash ? 1 : 0, mtp3_active ? 1 : 0);

    const uint64_t mem_total_kb = ReadMemInfoKb("MemTotal");
    const uint64_t mem_avail_kb = ReadMemInfoKb("MemAvailable");
    const double files_mib = w_mib + (emb_in_flash ? 0.0 : emb_mib) + omc_mib;
    const double predicted_mib = files_mib + 512.0;
    const double budget_mib = static_cast<double>(mem_avail_kb) / 1024.0 - reserve_gib * 1024.0;
    const bool ram_pass = (mem_total_kb == 0) || (predicted_mib <= budget_mib);

    std::printf("=== RAM GATE ===\n");
    std::printf("MEM_TOTAL_KB=%" PRIu64 " (%.2f GiB)\n", mem_total_kb,
                static_cast<double>(mem_total_kb) / (1024.0 * 1024.0));
    std::printf("MEM_BEFORE_KB=%" PRIu64 " (%.2f GiB)\n", mem_avail_kb,
                static_cast<double>(mem_avail_kb) / (1024.0 * 1024.0));
    std::printf("PREDICTED_LOAD_MIB=%.2f (%.2f GiB)\n", predicted_mib, predicted_mib / 1024.0);
    std::printf("RAM_BUDGET_MIB=%.2f (%.2f GiB) [MemAvailable - %.2f GiB]\n", budget_mib, budget_mib / 1024.0,
                reserve_gib);
    std::printf("RAM_GATE=%s\n", ram_pass ? "PASS" : "FAIL");
    std::fflush(stdout);
    if (!ram_pass) {
        return 3;
    }
    if (ram_check_only) {
        return 0;
    }

    // Collect turn files if multi-turn mode is requested.
    std::vector<std::string> turn_files;
    if (!multi_turn_files_arg.empty()) {
        turn_files = SplitComma(multi_turn_files_arg);
    } else if (!multi_turn_dir.empty()) {
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(multi_turn_dir, ec)) {
            if (!entry.is_regular_file(ec)) {
                continue;
            }
            const std::string p = entry.path().string();
            if (p.size() >= 4 && p.compare(p.size() - 4, 4, ".txt") == 0) {
                turn_files.push_back(p);
            }
        }
        std::sort(turn_files.begin(), turn_files.end());
    }
    const bool is_multi_turn = !turn_files.empty();
    if (!is_multi_turn) {
        if (!prompt_file.empty()) {
            if (!ReadFileToString(prompt_file, &prompt_text)) {
                std::fprintf(stderr, "ERROR: failed to read prompt file %s\n", prompt_file.c_str());
                return 2;
            }
        } else if (prompt_text.empty()) {
            prompt_text = "Hello";
            for (int i = 1; i < prompt_tokens_req; ++i) {
                prompt_text += " world";
            }
        }
    }

    CANN_LMEngine_ModelArtifact artifact{};
    artifact.prefill_omc_path = prefill_omc.c_str();
    artifact.decode_omc_path = load_decode ? decode_omc.c_str() : nullptr;
    artifact.prefill_weight = weight_dir.c_str();
    artifact.decode_weight = weight_dir.c_str();
    artifact.meta_json_path = meta_json.c_str();
    artifact.isEnableSharedWeight = shared;

    CANN_LMEngine_EngineOptions eopts{};
    eopts.tokenizer_type = tokenizer_type.c_str();
    eopts.tokenizer_path = tokenizer_json.c_str();

    std::printf("=== LOAD ===\n");
    const auto load_t0 = Clock::now();
    CANN_LMEngine_Executor* exec = nullptr;
    CANN_LMEngine_Status st = CANN_LMEngine_ExecutorCreate(&artifact, &eopts, &exec);
    const double load_ms = ElapsedMs(load_t0, Clock::now());
    const uint64_t mem_after_load_kb = ReadMemInfoKb("MemAvailable");
    std::printf("ExecutorCreate_status=%d load_wall_ms=%.2f executor=%p\n", st, load_ms, static_cast<void*>(exec));
    std::printf("MEM_AFTER_LOAD_KB=%" PRIu64 " (%.2f GiB) DELTA_LOAD_KB=%" PRId64 "\n", mem_after_load_kb,
                static_cast<double>(mem_after_load_kb) / (1024.0 * 1024.0),
                static_cast<int64_t>(mem_avail_kb) - static_cast<int64_t>(mem_after_load_kb));
    std::fflush(stdout);
    if (st != CANN_LM_ENGINE_SUCCESS || !exec) {
        return 1;
    }

    CANN_LMEngine_ContextId ctx_id = 0;
    st = CANN_LMEngine_ContextCreate(exec, &ctx_id);
    if (st != CANN_LM_ENGINE_SUCCESS) {
        std::fprintf(stderr, "ERROR: ContextCreate failed (%d)\n", st);
        CANN_LMEngine_ExecutorDestroy(exec);
        return 1;
    }
    st = CANN_LMEngine_ExecutorSetContext(exec, ctx_id);
    if (st != CANN_LM_ENGINE_SUCCESS) {
        std::fprintf(stderr, "ERROR: ExecutorSetContext failed (%d)\n", st);
        CANN_LMEngine_ContextDestroy(exec, ctx_id);
        CANN_LMEngine_ExecutorDestroy(exec);
        return 1;
    }

    bool all_ok = true;
    if (!is_multi_turn) {
        all_ok = RunOneTurn(exec, 1, false, prompt_text, decode_steps, nullptr);
    } else {
        if (multi_turn_delta) {
            setenv("CANN_LLM_MULTI_TURN_DELTA", "1", 1);
        }
        std::string cumulative;
        for (std::size_t ti = 0; ti < turn_files.size(); ++ti) {
            std::string raw_turn;
            if (!ReadFileToString(turn_files[ti], &raw_turn)) {
                std::fprintf(stderr, "ERROR: failed to read turn file %s\n", turn_files[ti].c_str());
                all_ok = false;
                break;
            }
            std::string turn_prompt;
            if (multi_turn_delta) {
                if (chat_template) {
                    if (ti == 0) {
                        turn_prompt = "<|im_start|>user\n" + raw_turn + "<|im_end|>\n<|im_start|>assistant\n";
                    } else {
                        turn_prompt = "<|im_end|>\n<|im_start|>user\n" + raw_turn +
                                      "<|im_end|>\n<|im_start|>assistant\n";
                    }
                } else {
                    turn_prompt = raw_turn;
                }
            } else if (multi_turn_append) {
                if (chat_template) {
                    cumulative += "<|im_start|>user\n" + raw_turn + "<|im_end|>\n<|im_start|>assistant\n";
                } else {
                    cumulative += raw_turn;
                }
                turn_prompt = cumulative;
            } else {
                turn_prompt = raw_turn;
            }
            std::string reply;
            if (!RunOneTurn(exec, static_cast<int>(ti + 1), true, turn_prompt, decode_steps, &reply)) {
                all_ok = false;
                break;
            }
            if (multi_turn_append && !multi_turn_delta) {
                cumulative += reply;
                if (chat_template) {
                    cumulative += "<|im_end|>\n";
                }
            }
        }
    }

    const uint64_t mem_after_infer_kb = ReadMemInfoKb("MemAvailable");
    std::printf("MEM_AFTER_INFER_KB=%" PRIu64 " (%.2f GiB)\n", mem_after_infer_kb,
                static_cast<double>(mem_after_infer_kb) / (1024.0 * 1024.0));
    CANN_LMEngine_ContextDestroy(exec, ctx_id);
    CANN_LMEngine_ExecutorDestroy(exec);
    const uint64_t mem_after_destroy_kb = ReadMemInfoKb("MemAvailable");
    std::printf("MEM_AFTER_DESTROY_KB=%" PRIu64 " (%.2f GiB)\n", mem_after_destroy_kb,
                static_cast<double>(mem_after_destroy_kb) / (1024.0 * 1024.0));
    return all_ok ? 0 : 1;
}
