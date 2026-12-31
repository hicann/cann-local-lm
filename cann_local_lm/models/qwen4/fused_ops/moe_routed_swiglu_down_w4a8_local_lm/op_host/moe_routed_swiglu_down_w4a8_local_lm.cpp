// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "register/op_def_registry.h"
#include "qwen4_host_utils.h"
#include "../op_kernel/moe_routed_swiglu_down_w4a8_local_lm_tiling.h"

#include <algorithm>
#include <cstdint>

namespace {

constexpr size_t kIdxActivation = 0U;
constexpr size_t kIdxGateUpW = 1U;
constexpr size_t kIdxGateUpScale = 2U;
constexpr size_t kIdxDownW = 3U;
constexpr size_t kIdxDownScale = 4U;
constexpr size_t kIdxExpertIds = 5U;
constexpr size_t kIdxProbabilities = 6U;
constexpr size_t kIdxLastLiveRow = 7U;
constexpr size_t kIdxSharedDown = 8U;
constexpr size_t kIdxSharedGate = 9U;

struct ParsedShapes {
    uint32_t mTokens = 0U;
    uint32_t numExperts = 0U;
    uint32_t topK = 0U;
    uint32_t hasLastLiveRow = 0U;
    uint32_t hasShared = 0U;
};

bool ValidProbType(ge::DataType dtype) { return (dtype == ge::DT_FLOAT16) || (dtype == ge::DT_FLOAT); }

bool ValidOptionalLastLiveShape(const gert::Shape* lastLiveRow)
{
    if (lastLiveRow == nullptr) {
        return true;
    }
    return (lastLiveRow->GetDimNum() == 0U) || (*lastLiveRow == gert::Shape({1}));
}

bool ParseAndValidateShapes(const gert::Shape* act, const gert::Shape* gateUpW, const gert::Shape* gateUpScale,
                            const gert::Shape* downW, const gert::Shape* downScale, const gert::Shape* expertIds,
                            const gert::Shape* probs, const gert::Shape* lastLiveRow, const gert::Shape* sharedDown,
                            const gert::Shape* sharedGate, ParsedShapes& out)
{
    namespace cfg = moe_routed_w4a8_local_lm;
    if ((act == nullptr) || (gateUpW == nullptr) || (gateUpScale == nullptr) || (downW == nullptr) ||
        (downScale == nullptr) || (expertIds == nullptr) || (probs == nullptr)) {
        return false;
    }
    if ((act->GetDimNum() != 2U) || (act->GetDim(1) != static_cast<int64_t>(cfg::kHidden))) {
        return false;
    }
    const int64_t mTokens = act->GetDim(0);
    if ((mTokens < 1) || (mTokens > static_cast<int64_t>(cfg::kMaxTokens))) {
        return false;
    }
    if (gateUpW->GetDimNum() != 3U) {
        return false;
    }
    const int64_t numExperts = gateUpW->GetDim(0);
    if ((numExperts < 1) || (numExperts > static_cast<int64_t>(cfg::kMaxExperts))) {
        return false;
    }
    const gert::Shape expectedGateUpW(
        {numExperts, static_cast<int64_t>(cfg::kGateUpCols), static_cast<int64_t>(cfg::kHidden / 2U)});
    const gert::Shape expectedGateUpScale(
        {numExperts, static_cast<int64_t>(cfg::kGateGroups), static_cast<int64_t>(cfg::kGateUpCols)});
    const gert::Shape expectedDownW(
        {numExperts, static_cast<int64_t>(cfg::kHidden), static_cast<int64_t>(cfg::kInner / 2U)});
    const gert::Shape expectedDownScale(
        {numExperts, static_cast<int64_t>(cfg::kDownGroups), static_cast<int64_t>(cfg::kHidden)});
    if ((*gateUpW != expectedGateUpW) || (*gateUpScale != expectedGateUpScale) || (*downW != expectedDownW) ||
        (*downScale != expectedDownScale)) {
        return false;
    }
    if ((expertIds->GetDimNum() != 2U) || (expertIds->GetDim(0) != mTokens)) {
        return false;
    }
    const int64_t topK = expertIds->GetDim(1);
    if ((topK < 1) || (topK > static_cast<int64_t>(cfg::kMaxTopK)) || (topK > numExperts)) {
        return false;
    }
    if (*probs != gert::Shape({mTokens, topK})) {
        return false;
    }
    if (!ValidOptionalLastLiveShape(lastLiveRow)) {
        return false;
    }
    const bool hasShDown = (sharedDown != nullptr);
    const bool hasShGate = (sharedGate != nullptr);
    if (hasShDown != hasShGate) {
        return false;
    }
    if (hasShDown) {
        const bool shDownOk = (*sharedDown == gert::Shape({mTokens, static_cast<int64_t>(cfg::kHidden)}));
        const bool shGateOk = (*sharedGate == gert::Shape({mTokens, 1})) || (*sharedGate == gert::Shape({mTokens}));
        if (!shDownOk || !shGateOk) {
            return false;
        }
    }
    out.mTokens = static_cast<uint32_t>(mTokens);
    out.numExperts = static_cast<uint32_t>(numExperts);
    out.topK = static_cast<uint32_t>(topK);
    out.hasLastLiveRow = (lastLiveRow != nullptr) ? 1U : 0U;
    out.hasShared = hasShDown ? 1U : 0U;
    return true;
}

} // namespace

namespace optiling {

static ge::graphStatus TileMoeRoutedSwigluDownW4a8(gert::TilingContext* context)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(context, coreNum)) {
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape* reqShapes[7] = {};
    const gert::CompileTimeTensorDesc* reqDescs[7] = {};
    for (size_t i = 0U; i < 7U; ++i) {
        reqShapes[i] = context->GetInputShape(i);
        reqDescs[i] = context->GetInputDesc(i);
        if ((reqShapes[i] == nullptr) || (reqDescs[i] == nullptr)) {
            OP_LOGE(context, "missing required input shape or descriptor");
            return ge::GRAPH_FAILED;
        }
        if (reqDescs[i]->GetStorageFormat() != ge::FORMAT_ND) {
            OP_LOGE(context, "all required inputs must use FORMAT_ND");
            return ge::GRAPH_FAILED;
        }
    }

    const ge::DataType probDtype = reqDescs[kIdxProbabilities]->GetDataType();
    if ((reqDescs[kIdxActivation]->GetDataType() != ge::DT_FLOAT16) ||
        (reqDescs[kIdxGateUpW]->GetDataType() != ge::DT_INT8) ||
        (reqDescs[kIdxGateUpScale]->GetDataType() != ge::DT_FLOAT) ||
        (reqDescs[kIdxDownW]->GetDataType() != ge::DT_INT8) ||
        (reqDescs[kIdxDownScale]->GetDataType() != ge::DT_FLOAT) ||
        (reqDescs[kIdxExpertIds]->GetDataType() != ge::DT_INT32) || !ValidProbType(probDtype)) {
        OP_LOGE(context, "invalid required input data type");
        return ge::GRAPH_FAILED;
    }

    const auto* lastLiveShape = context->GetOptionalInputShape(kIdxLastLiveRow);
    const auto* lastLiveDesc = context->GetOptionalInputDesc(kIdxLastLiveRow);
    if ((lastLiveShape != nullptr) != (lastLiveDesc != nullptr)) {
        OP_LOGE(context, "inconsistent optional last_live_row shape and descriptor");
        return ge::GRAPH_FAILED;
    }
    if (lastLiveDesc != nullptr) {
        if ((lastLiveDesc->GetDataType() != ge::DT_INT32) || (lastLiveDesc->GetStorageFormat() != ge::FORMAT_ND)) {
            OP_LOGE(context, "last_live_row must be DT_INT32 FORMAT_ND");
            return ge::GRAPH_FAILED;
        }
    }

    const auto* sharedDownShape = context->GetOptionalInputShape(kIdxSharedDown);
    const auto* sharedDownDesc = context->GetOptionalInputDesc(kIdxSharedDown);
    const auto* sharedGateShape = context->GetOptionalInputShape(kIdxSharedGate);
    const auto* sharedGateDesc = context->GetOptionalInputDesc(kIdxSharedGate);
    if (((sharedDownShape != nullptr) != (sharedDownDesc != nullptr)) ||
        ((sharedGateShape != nullptr) != (sharedGateDesc != nullptr))) {
        OP_LOGE(context, "inconsistent optional shared expert shape and descriptor");
        return ge::GRAPH_FAILED;
    }
    if ((sharedDownDesc != nullptr) != (sharedGateDesc != nullptr)) {
        OP_LOGE(context, "shared_down and shared_gate must be provided together or both omitted");
        return ge::GRAPH_FAILED;
    }
    if (sharedDownDesc != nullptr) {
        if ((sharedDownDesc->GetDataType() != ge::DT_FLOAT16) ||
            (sharedDownDesc->GetStorageFormat() != ge::FORMAT_ND) ||
            (sharedGateDesc->GetDataType() != ge::DT_FLOAT16) ||
            (sharedGateDesc->GetStorageFormat() != ge::FORMAT_ND)) {
            OP_LOGE(context, "shared_down and shared_gate must be DT_FLOAT16 FORMAT_ND");
            return ge::GRAPH_FAILED;
        }
    }

    const auto* outShape = context->GetOutputShape(0U);
    const auto* outDesc = context->GetOutputDesc(0U);
    if ((outShape == nullptr) || (outDesc == nullptr) || (outDesc->GetDataType() != ge::DT_FLOAT16) ||
        (outDesc->GetStorageFormat() != ge::FORMAT_ND)) {
        OP_LOGE(context, "result output must be DT_FLOAT16 FORMAT_ND");
        return ge::GRAPH_FAILED;
    }

    ParsedShapes parsed{};
    if (!ParseAndValidateShapes(
            &reqShapes[kIdxActivation]->GetStorageShape(), &reqShapes[kIdxGateUpW]->GetStorageShape(),
            &reqShapes[kIdxGateUpScale]->GetStorageShape(), &reqShapes[kIdxDownW]->GetStorageShape(),
            &reqShapes[kIdxDownScale]->GetStorageShape(), &reqShapes[kIdxExpertIds]->GetStorageShape(),
            &reqShapes[kIdxProbabilities]->GetStorageShape(),
            (lastLiveShape != nullptr) ? &lastLiveShape->GetStorageShape() : nullptr,
            (sharedDownShape != nullptr) ? &sharedDownShape->GetStorageShape() : nullptr,
            (sharedGateShape != nullptr) ? &sharedGateShape->GetStorageShape() : nullptr, parsed)) {
        OP_LOGE(context, "invalid input tensor shapes");
        return ge::GRAPH_FAILED;
    }

    const gert::Shape expectedOut(
        {static_cast<int64_t>(parsed.mTokens), static_cast<int64_t>(moe_routed_w4a8_local_lm::kHidden)});
    if (outShape->GetStorageShape() != expectedOut) {
        OP_LOGE(context, "result output shape mismatch");
        return ge::GRAPH_FAILED;
    }

    auto* ws = context->GetWorkspaceSizes(1U);
    auto* tiling = context->GetTilingData<MoeRoutedSwigluDownW4a8LocalLMTiling>();
    if ((ws == nullptr) || (tiling == nullptr)) {
        OP_LOGE(context, "GetWorkspaceSizes or GetTilingData returned nullptr");
        return ge::GRAPH_FAILED;
    }

    const auto wsLayout = moe_routed_w4a8_local_lm::MakeWorkspaceLayout(parsed.mTokens, parsed.numExperts, parsed.topK);

    *tiling = {};
    tiling->m_tokens = parsed.mTokens;
    tiling->num_experts = parsed.numExperts;
    tiling->top_k = parsed.topK;
    tiling->prob_is_fp16 = (probDtype == ge::DT_FLOAT16) ? 1U : 0U;
    tiling->has_last_live_row = parsed.hasLastLiveRow;
    tiling->has_shared = parsed.hasShared;
    tiling->workspace_bytes = wsLayout.totalBytes;
    ws[0] = static_cast<size_t>(wsLayout.totalBytes);

    if (context->SetBlockDim(1U) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetBlockDim failed");
        return ge::GRAPH_FAILED;
    }
    if (context->SetTilingKey(0U) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetTilingKey failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {

static graphStatus InferShapeMoeRoutedSwigluDownW4a8(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MoeRoutedSwigluDownW4a8LocalLM", "context is nullptr");
        return GRAPH_FAILED;
    }
    auto* result = context->GetOutputShape(0U);
    ParsedShapes parsed{};
    if ((result == nullptr) ||
        !ParseAndValidateShapes(
            context->GetInputShape(kIdxActivation), context->GetInputShape(kIdxGateUpW),
            context->GetInputShape(kIdxGateUpScale), context->GetInputShape(kIdxDownW),
            context->GetInputShape(kIdxDownScale), context->GetInputShape(kIdxExpertIds),
            context->GetInputShape(kIdxProbabilities), context->GetOptionalInputShape(kIdxLastLiveRow),
            context->GetOptionalInputShape(kIdxSharedDown), context->GetOptionalInputShape(kIdxSharedGate), parsed)) {
        OP_LOGE(context, "invalid input or output shape");
        return GRAPH_FAILED;
    }
    *result = gert::Shape(
        {static_cast<int64_t>(parsed.mTokens), static_cast<int64_t>(moe_routed_w4a8_local_lm::kHidden)});
    return GRAPH_SUCCESS;
}

static graphStatus InferDataTypeMoeRoutedSwigluDownW4a8(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MoeRoutedSwigluDownW4a8LocalLM", "context is nullptr");
        return GRAPH_FAILED;
    }
    if ((context->GetInputDataType(kIdxActivation) != DT_FLOAT16) ||
        (context->GetInputDataType(kIdxGateUpW) != DT_INT8) ||
        (context->GetInputDataType(kIdxGateUpScale) != DT_FLOAT) || (context->GetInputDataType(kIdxDownW) != DT_INT8) ||
        (context->GetInputDataType(kIdxDownScale) != DT_FLOAT) ||
        (context->GetInputDataType(kIdxExpertIds) != DT_INT32) ||
        !ValidProbType(context->GetInputDataType(kIdxProbabilities))) {
        OP_LOGE(context, "invalid required input data type");
        return GRAPH_FAILED;
    }
    const auto lastLiveType = context->GetOptionalInputDataType(kIdxLastLiveRow);
    if ((lastLiveType != DT_UNDEFINED) && (lastLiveType != DT_INT32)) {
        OP_LOGE(context, "expected DT_INT32 for optional last_live_row");
        return GRAPH_FAILED;
    }
    const auto sharedDownType = context->GetOptionalInputDataType(kIdxSharedDown);
    const auto sharedGateType = context->GetOptionalInputDataType(kIdxSharedGate);
    if ((sharedDownType == DT_UNDEFINED) != (sharedGateType == DT_UNDEFINED)) {
        OP_LOGE(context, "shared_down and shared_gate must be provided together or both omitted");
        return GRAPH_FAILED;
    }
    if ((sharedDownType != DT_UNDEFINED) && ((sharedDownType != DT_FLOAT16) || (sharedGateType != DT_FLOAT16))) {
        OP_LOGE(context, "expected DT_FLOAT16 for optional shared_down and shared_gate");
        return GRAPH_FAILED;
    }
    if (context->SetOutputDataType(0U, DT_FLOAT16) != GRAPH_SUCCESS) {
        OP_LOGE(context, "SetOutputDataType failed");
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}

} // namespace ge

namespace ops {

class MoeRoutedSwigluDownW4a8LocalLM : public OpDef {
public:
    explicit MoeRoutedSwigluDownW4a8LocalLM(const char* name) : OpDef(name)
    {
        this->Input("activation")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("gate_up_w")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("gate_up_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("down_w")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("down_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("expert_ids")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("probabilities")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("last_live_row")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("shared_down")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("shared_gate")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("result")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeMoeRoutedSwigluDownW4a8)
            .SetInferDataType(ge::InferDataTypeMoeRoutedSwigluDownW4a8);
        this->AICore().SetTiling(optiling::TileMoeRoutedSwigluDownW4a8).AddConfig("kirinx90");
    }
};

OP_ADD(MoeRoutedSwigluDownW4a8LocalLM);

} // namespace ops
