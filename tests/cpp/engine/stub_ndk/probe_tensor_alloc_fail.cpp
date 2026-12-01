// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// tests/stub_ndk/probe_tensor_alloc_fail.cpp
// H6: STUB_TENSOR_ALLOC_FAIL -> nullptr tensor; Load/Run must not crash.
#include "probe_common.h"
using namespace cann_llm_engine;

int main()
{
    // setup with flag UNSET (so Init's own tensor allocs succeed)
    probe::ManagerEnv e;
    if (!probe::setup(e))
        return 1;
    std::vector<std::shared_ptr<ITensorBuffer>> inputs, outputs;
    probe::makeTensors(*e.built, e.type, inputs, outputs);

    // now flip the flag ON + Run -> shim's RunModel creates output tensors (nullptr) -> graceful?
    probe::setEnv("STUB_TENSOR_ALLOC_FAIL", "1");
    Status st = e.mm->Run(inputs, outputs);
    probe::clearEnv("STUB_TENSOR_ALLOC_FAIL");
    fprintf(stderr, "[probe] Run(STUB_TENSOR_ALLOC_FAIL) -> %d\n", static_cast<int>(st));
    // Reaching here without crash = pass. Run may return FAILED (nullptr tensor) — that's graceful.
    e.mm->DeInit();
    printf("probe_tensor_alloc_fail: PASS (nullptr tensor path, no crash)\n");
    return 0;
}
