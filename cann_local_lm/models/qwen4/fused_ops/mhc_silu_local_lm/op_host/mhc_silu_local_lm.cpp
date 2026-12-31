// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_hc_mix_host.h"
#include "qwen4_host_utils.h"

namespace {
using namespace qwen4_hc;
using namespace qwen4_hc::host;

ge::graphStatus SiluShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MhcSiluLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto* x = context->GetInputShape(0);
    auto* y = context->GetOutputShape(0);
    if ((!ValidRows(x, kRank) && !ValidRows(x, kCombinedStride)) || !y) {
        OP_LOGE(context, "invalid input or output shape");
        return ge::GRAPH_FAILED;
    }
    *y = gert::Shape({x->GetDim(0), kRank});
    return ge::GRAPH_SUCCESS;
}

} // namespace

namespace ops {
class MhcSiluLocalLM : public OpDef {
public:
    explicit MhcSiluLocalLM(const char* name) : OpDef(name)
    {
        Input("logits").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("activation").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        SetInferShape(SiluShape).SetInferDataType(HalfOutputs<1>);
        AICore().SetTiling(TileProjection<0, kRank>);
        AICore().AddConfig("kirinx90");
    }
};
OP_ADD(MhcSiluLocalLM);
} // namespace ops
