// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "register/op_def_registry.h"
#include "qwen4_host_utils.h"
#include "../op_kernel/qwen4_lm_head_refine_contract.h"

namespace {
using namespace qwen4_lm_head_refine;

bool ValidInputs(const gert::Shape* x, const gert::Shape* weight, const gert::Shape* coarse)
{
    if (x == nullptr || weight == nullptr || coarse == nullptr || !(*weight == gert::Shape({kHidden, kVocab}))) {
        return false;
    }
    return (*x == gert::Shape({kRows, kHidden}) && *coarse == gert::Shape({kRows, kVocab})) ||
           (*x == gert::Shape({kDraftRows, kHidden}) && *coarse == gert::Shape({kDraftRows, kDraftVocab}));
}

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto* y = context->GetOutputShape(0);
    if (y == nullptr || !ValidInputs(context->GetInputShape(0), context->GetInputShape(1), context->GetInputShape(2))) {
        OP_LOGE(context, "expected FP16 NZ [2048,248320], K=2048 and coarse [4,248320] or [1,49664]");
        return ge::GRAPH_FAILED;
    }
    *y = gert::Shape({context->GetInputShape(0)->GetDim(0)});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (context->GetInputDataType(0) != ge::DT_FLOAT16 || context->GetInputDataType(1) != ge::DT_FLOAT16 ||
        context->GetInputDataType(2) != ge::DT_FLOAT16) {
        OP_LOGE(context, "all three inputs must be DT_FLOAT16");
        return ge::GRAPH_FAILED;
    }
    return context->SetOutputDataType(0, ge::DT_INT32);
}

ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    uint32_t cores = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(context, cores)) {
        return ge::GRAPH_FAILED;
    }
    const auto* x = context->GetInputShape(0);
    const auto* weight = context->GetInputShape(1);
    const auto* coarse = context->GetInputShape(2);
    const auto* y = context->GetOutputDesc(0);
    if (x == nullptr || weight == nullptr || coarse == nullptr || y == nullptr || y->GetDataType() != ge::DT_INT32 ||
        !ValidInputs(&x->GetStorageShape(), &weight->GetStorageShape(), &coarse->GetStorageShape())) {
        OP_LOGE(context, "invalid physical shape or output type for LM head refine");
        return ge::GRAPH_FAILED;
    }
    auto* plan = context->GetTilingData<qwen4_lm_head_refine::TilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (plan == nullptr || workspace == nullptr || context->SetBlockDim(1U) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "failed to configure single-block LM head refine");
        return ge::GRAPH_FAILED;
    }
    const auto& shape = coarse->GetStorageShape();
    *plan = {static_cast<uint32_t>(shape.GetDim(0)), kHidden, static_cast<uint32_t>(shape.GetDim(1)), 0U};
    workspace[0] = 0U;
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace ops {
class LmHeadRefineLocalLM : public OpDef {
public:
    explicit LmHeadRefineLocalLM(const char* name);
};

LmHeadRefineLocalLM::LmHeadRefineLocalLM(const char* name) : OpDef(name)
{
    Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("weight").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("coarse").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Output("y").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    SetInferShape(InferShape).SetInferDataType(InferDataType);
    AICore().SetTiling(TilingFunc).AddConfig("kirinx90");
}
OP_ADD(LmHeadRefineLocalLM);
} // namespace ops
