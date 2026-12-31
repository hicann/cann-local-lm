// Diagnostic control only. Run from an extracted package with its metadata filename.
#include "c_api.h"
#include <cstdio>
#include <cstring>
int main(int argc, char** argv)
{
    if (argc != 2)
        return 2;
    const bool vision = !strcmp(argv[1], "minicpm_v4_7.json");
    CANN_LMEngine_ModelArtifact a{};
    a.prefill_omc_path = "prefill.omc";
    a.decode_omc_path = "decode.omc";
    a.prefill_weight = a.decode_weight = "language-weight";
    a.meta_json_path = argv[1];
    a.isEnableSharedWeight = true;
    CANN_LMEngine_EngineOptions o{};
    o.tokenizer_type = vision ? "Qwen" : "MiniCPM";
    o.tokenizer_path = "tokenizer.json";
    CANN_LMEngine_Executor* ex = nullptr;
    auto status = CANN_LMEngine_ExecutorCreate(&a, &o, &ex);
    printf("create=%d\n", status);
    if (status)
        return 1;
    CANN_LMEngine_ContextId id{};
    status = CANN_LMEngine_ContextCreate(ex, &id);
    if (!status) {
        status = CANN_LMEngine_ExecutorSetContext(ex, id);
        CANN_LMEngine_Result result{};
        CANN_LMEngine_SamplingParams sp{0.8f, 40, 0.9f, 0, 1.1f};
        CANN_LMEngine_TokenId stops[] = {1, 130073, 248044, 248046};
        CANN_LMEngine_RequestOptions req{24, stops + (vision ? 2 : 0), 2, nullptr, 0};
        const char* prompt = "<s><|im_start|>user\nWhat is 2+3? Reply with one short sentence. /no_think<|im_end|>\n"
                             "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        if (!status)
            status = CANN_LMEngine_ExecutorGenerate(ex, prompt + (vision ? 3 : 0), &sp, &req, &result);
        printf("generate=%d tokens=%zu text=%s\n", status, result.token_ids_count, result.text ? result.text : "");
        CANN_LMEngine_ResultDestroy(&result);
        CANN_LMEngine_ContextDestroy(ex, id);
    }
    CANN_LMEngine_ExecutorDestroy(ex);
    return status;
}
