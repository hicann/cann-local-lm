// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "api/c/c_api.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char** argv)
{
    if (argc != 4)
        return 2;
    CANN_LMEngine_VisionArtifact artifact = {argv[1], argv[2]};
    CANN_LMEngine_Vision* vision = NULL;
    if (CANN_LMEngine_VisionCreate(&artifact, &vision))
        return 1;
    size_t bytes = 0;
    int status = 1;
    FILE* file = fopen(argv[3], "wbx");
    uint16_t* input = NULL;
    const size_t outputBytes = 589824;
    void* output = malloc(outputBytes);
    if (CANN_LMEngine_VisionGetInputBytes(vision, &bytes) || bytes != 1769472)
        goto done;
    input = malloc(bytes);
    if (!file || !input || !output)
        goto done;
    CANN_LMEngine_VisionCrop crop = {{input, bytes}, 144};
    for (size_t r = 0; r < 10; ++r) {
        for (size_t i = 0; i < bytes / 2; ++i) {
            input[i] = r == 0 ? 0 : (0x3000 + (i * 32771 + r * 97) % 2048) | (i % 3 == 1 ? 0x8000 : 0);
        }
        if (CANN_LMEngine_VisionEncode(vision, &crop, output, outputBytes))
            goto done;
        if (fwrite(output, 1, outputBytes, file) != outputBytes)
            goto done;
    }
    status = 0;
done:
    if (file && fclose(file))
        status = 1;
    free(input);
    free(output);
    CANN_LMEngine_VisionDestroy(vision);
    return status;
}
