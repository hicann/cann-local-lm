// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "../op_kernel/gdn_recurrent_fused_tiling.h"
#include "qwen4_host_utils.h"
#include "register/op_def_registry.h"

#include <cmath>
#include <cstdint>

namespace {
constexpr int64_t kMaxTokens = 4;
constexpr int64_t kSlots = 4;
constexpr int64_t kHeads = 32;
constexpr int64_t kWidth = 128;
constexpr int64_t kChannels = kHeads * kWidth; // 4096
constexpr int64_t kPackedQkv = 2 * kChannels;  // 8192

bool ValidInputs(const gert::Shape* packedQkv, const gert::Shape* a, const gert::Shape* b, const gert::Shape* dtBias,
                 const gert::Shape* negA, const gert::Shape* initState, const gert::Shape* actualSeqLen,
                 const gert::Shape* committedSlot, const gert::Shape* z, const gert::Shape* outGain, int64_t& tokensOut,
                 int64_t& gateColsOut, int64_t& stateSlotsOut)
{
    if ((packedQkv == nullptr) || (a == nullptr) || (b == nullptr) || (dtBias == nullptr) || (negA == nullptr) ||
        (initState == nullptr) || (actualSeqLen == nullptr) || (committedSlot == nullptr) || (z == nullptr) ||
        (outGain == nullptr)) {
        return false;
    }
    if ((packedQkv->GetDimNum() != 3U) || (packedQkv->GetDim(0) != 1) || (packedQkv->GetDim(1) < 1) ||
        (packedQkv->GetDim(1) > kMaxTokens) || (packedQkv->GetDim(2) != kPackedQkv)) {
        return false;
    }
    const int64_t tokens = packedQkv->GetDim(1);
    if ((a->GetDimNum() != 2U) || (a->GetDim(0) != tokens)) {
        return false;
    }
    const int64_t gateCols = a->GetDim(1);
    if ((gateCols != kHeads) && (gateCols != 2 * kHeads)) {
        return false;
    }
    if ((initState->GetDimNum() != 4U) || ((initState->GetDim(0) != kSlots) && (initState->GetDim(0) != 1)) ||
        (initState->GetDim(1) != kHeads) || (initState->GetDim(2) != kWidth) || (initState->GetDim(3) != kWidth)) {
        return false;
    }
    if ((*b != gert::Shape({tokens, gateCols})) || (*dtBias != gert::Shape({kHeads})) ||
        (*negA != gert::Shape({kHeads})) || (*actualSeqLen != gert::Shape({1})) ||
        (*committedSlot != gert::Shape({1})) || (*z != gert::Shape({tokens, kChannels})) ||
        (*outGain != gert::Shape({kWidth}))) {
        return false;
    }
    tokensOut = tokens;
    gateColsOut = gateCols;
    stateSlotsOut = initState->GetDim(0);
    return true;
}

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("GdnRecurrentFusedLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    int64_t tokens = 0;
    int64_t gateCols = 0;
    int64_t stateSlots = 0;
    auto* yA8 = context->GetOutputShape(0);
    auto* yScale = context->GetOutputShape(1);
    auto* finalState = context->GetOutputShape(2);
    if ((yA8 == nullptr) || (yScale == nullptr) || (finalState == nullptr) ||
        !ValidInputs(context->GetInputShape(0), context->GetInputShape(1), context->GetInputShape(2),
                     context->GetInputShape(3), context->GetInputShape(4), context->GetInputShape(5),
                     context->GetInputShape(6), context->GetInputShape(7), context->GetInputShape(8),
                     context->GetInputShape(9), tokens, gateCols, stateSlots)) {
        OP_LOGE(context, "invalid input or output shape");
        return ge::GRAPH_FAILED;
    }
    *yA8 = gert::Shape({tokens, kChannels});
    *yScale = gert::Shape({tokens});
    *finalState = gert::Shape({stateSlots, kHeads, kWidth, kWidth});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("GdnRecurrentFusedLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto stateDtype = context->GetInputDataType(5);
    if ((context->GetInputDataType(0) != ge::DT_FLOAT16) || (context->GetInputDataType(1) != ge::DT_FLOAT16) ||
        (context->GetInputDataType(2) != ge::DT_FLOAT16) || (context->GetInputDataType(3) != ge::DT_FLOAT) ||
        (context->GetInputDataType(4) != ge::DT_FLOAT) ||
        ((stateDtype != ge::DT_FLOAT) && (stateDtype != ge::DT_FLOAT16)) ||
        (context->GetInputDataType(6) != ge::DT_INT32) || (context->GetInputDataType(7) != ge::DT_INT32) ||
        (context->GetInputDataType(8) != ge::DT_FLOAT16) || (context->GetInputDataType(9) != ge::DT_FLOAT16)) {
        OP_LOGE(context, "invalid input data type");
        return ge::GRAPH_FAILED;
    }
    if ((context->SetOutputDataType(0, ge::DT_INT8) != ge::GRAPH_SUCCESS) ||
        (context->SetOutputDataType(1, ge::DT_FLOAT) != ge::GRAPH_SUCCESS) ||
        (context->SetOutputDataType(2, stateDtype) != ge::GRAPH_SUCCESS)) {
        OP_LOGE(context, "SetOutputDataType failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tiling(gert::TilingContext* context)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(context, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* shapes[10] = {};
    for (uint32_t i = 0U; i < 10U; ++i) {
        const auto* s = context->GetInputShape(i);
        if (s == nullptr) {
            OP_LOGE(context, "input shape is nullptr");
            return ge::GRAPH_FAILED;
        }
        shapes[i] = &s->GetStorageShape();
    }
    int64_t tokens = 0;
    int64_t gateCols = 0;
    int64_t stateSlots = 0;
    if (!ValidInputs(shapes[0], shapes[1], shapes[2], shapes[3], shapes[4], shapes[5], shapes[6], shapes[7], shapes[8],
                     shapes[9], tokens, gateCols, stateSlots)) {
        OP_LOGE(context, "invalid tiling shapes");
        return ge::GRAPH_FAILED;
    }
    const auto* stateDesc = context->GetInputDesc(5);
    if (stateDesc == nullptr) {
        OP_LOGE(context, "initial_state desc is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto stateDtype = stateDesc->GetDataType();
    uint64_t tilingKey = 0U;
    if (stateDtype == ge::DT_FLOAT) {
        if (stateSlots != kSlots) {
            OP_LOGE(context, "FP32 state requires 4 slots");
            return ge::GRAPH_FAILED;
        }
        tilingKey = 0U;
    } else if (stateDtype == ge::DT_FLOAT16) {
        tilingKey = (stateSlots == 1) ? 2U : 1U;
    } else {
        OP_LOGE(context, "unsupported initial_state dtype");
        return ge::GRAPH_FAILED;
    }
    float queryScale = 0.08838834764831843f;
    float epsilon = 1.0e-6f;
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const auto* scalePtr = attrs->GetFloat(0);
        if (scalePtr != nullptr) {
            if (!std::isfinite(*scalePtr) || (*scalePtr <= 0.0f)) {
                OP_LOGE(context, "invalid scale_value attribute");
                return ge::GRAPH_FAILED;
            }
            queryScale = *scalePtr;
        }
        const auto* epsPtr = attrs->GetFloat(1);
        if (epsPtr != nullptr) {
            if (!std::isfinite(*epsPtr) || (*epsPtr <= 0.0f)) {
                OP_LOGE(context, "invalid epsilon attribute");
                return ge::GRAPH_FAILED;
            }
            epsilon = *epsPtr;
        }
    }
    auto* plan = context->GetTilingData<GdnRecurrentFusedTiling>();
    auto* ws = context->GetWorkspaceSizes(1);
    if ((plan == nullptr) || (ws == nullptr)) {
        OP_LOGE(context, "GetTilingData or GetWorkspaceSizes returned nullptr");
        return ge::GRAPH_FAILED;
    }
    *plan = {};
    plan->tokens = static_cast<uint32_t>(tokens);
    plan->gateColumns = static_cast<uint32_t>(gateCols);
    plan->queryScale = queryScale;
    plan->epsilon = epsilon;
    ws[0] = 0U;
    if (context->SetBlockDim(1U) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetBlockDim failed");
        return ge::GRAPH_FAILED;
    }
    if (context->SetTilingKey(tilingKey) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetTilingKey failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace ops {
class GdnRecurrentFusedLocalLM : public OpDef {
public:
    explicit GdnRecurrentFusedLocalLM(const char* name) : OpDef(name)
    {
        Input("packed_qkv")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Input("a")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Input("b")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Input("dt_bias")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Input("negative_a")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Input("initial_state")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Input("actual_seq_lengths")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Input("committed_slot")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Input("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Input("out_gain")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Output("y_a8").ParamType(REQUIRED).DataType({ge::DT_INT8, ge::DT_INT8}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Output("y_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Output("final_state")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Attr("scale_value").AttrType(OPTIONAL).Float(0.08838834764831843f);
        Attr("epsilon").AttrType(OPTIONAL).Float(1.0e-6f);
        SetInferShape(InferShape).SetInferDataType(InferDataType);
        AICore().SetTiling(Tiling).AddConfig("kirinx90");
    }
};
OP_ADD(GdnRecurrentFusedLocalLM);
} // namespace ops
