// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_hc_mix_host.h"
#include "qwen4_host_utils.h"

namespace ops {
class MhcStreamMixLocalLM : public OpDef {
public:
    explicit MhcStreamMixLocalLM(const char* name) : OpDef(name)
    {
        using namespace qwen4_hc;
        using namespace qwen4_hc::host;
        for (const char* input : {"normalized", "mix_logits", "inject_logits"}) {
            Input(input).ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        }
        Output("mixed").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("gates").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        SetInferShape(MixShape).SetInferDataType(HalfOutputs<2>);
        AICore().SetTiling(TileProjection<2, kGateStride>);
        AICore().AddConfig("kirinx90");
    }
};
OP_ADD(MhcStreamMixLocalLM);
} // namespace ops
