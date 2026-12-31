// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "register/op_def_registry.h"
#include "qwen4_host_utils.h"
#include "../op_kernel/moe_routed_swiglu_down_w3w4g64_local_lm_tiling.h"

#include <cstdint>

namespace {

constexpr size_t kIdxActivation = 0U;
constexpr size_t kIdxGateUpLo2 = 1U;
constexpr size_t kIdxGateUpHi1 = 2U;
constexpr size_t kIdxGateUpScale = 3U;
constexpr size_t kIdxDownW4 = 4U;
constexpr size_t kIdxDownScale = 5U;
constexpr size_t kIdxExpertIds = 6U;
constexpr size_t kIdxProbabilities = 7U;
constexpr size_t kIdxLastLiveRow = 8U;
constexpr size_t kIdxSharedDown = 9U;
constexpr size_t kIdxSharedGate = 10U;
constexpr size_t kIdxDownHi1 = 11U;

struct ParsedShapes {
    uint32_t mTokens = 0U;
    uint32_t numExperts = 0U;
    uint32_t topK = 0U;
    uint32_t hasLastLiveRow = 0U;
    uint32_t hasShared = 0U;
    uint64_t tilingKey = 0ULL;
};

bool ValidProbType(ge::DataType dtype) { return (dtype == ge::DT_FLOAT16) || (dtype == ge::DT_FLOAT); }

bool ValidOptionalLastLiveShape(const gert::Shape* lastLiveRow)
{
    if (lastLiveRow == nullptr) {
        return true;
    }
    return (lastLiveRow->GetDimNum() == 0U) || (*lastLiveRow == gert::Shape({1}));
}

bool ParseAndValidateShapes(const gert::Shape* act, const gert::Shape* gateUpLo2, const gert::Shape* gateUpHi1,
                            const gert::Shape* gateUpScale, const gert::Shape* downW4, const gert::Shape* downScale,
                            const gert::Shape* expertIds, const gert::Shape* probs, const gert::Shape* lastLiveRow,
                            const gert::Shape* sharedDown, const gert::Shape* sharedGate, const gert::Shape* downHi1,
                            ParsedShapes& out)
{
    namespace cfg = moe_routed_w3w4g64_local_lm;
    if ((act == nullptr) || (gateUpLo2 == nullptr) || (gateUpHi1 == nullptr) || (gateUpScale == nullptr) ||
        (downW4 == nullptr) || (downScale == nullptr) || (expertIds == nullptr) || (probs == nullptr)) {
        return false;
    }
    if ((act->GetDimNum() != 2U) || (act->GetDim(1) != static_cast<int64_t>(cfg::kHidden))) {
        return false;
    }
    const int64_t mTokens = act->GetDim(0);
    if ((mTokens < 1) || (mTokens > static_cast<int64_t>(cfg::kMaxTokens))) {
        return false;
    }
    if ((gateUpLo2->GetDimNum() != 4U) && (gateUpLo2->GetDimNum() != 5U)) {
        return false;
    }
    const int64_t numExperts = gateUpLo2->GetDim(0);
    if ((numExperts < 1) || (numExperts > static_cast<int64_t>(cfg::kMaxExperts))) {
        return false;
    }

    const gert::Shape expGateLo2W3({numExperts, static_cast<int64_t>(cfg::kGateGroups),
                                    static_cast<int64_t>(cfg::kGateUpCols / cfg::kFractalN), 256});
    const gert::Shape expGateHi1W3({numExperts, static_cast<int64_t>(cfg::kGateGroups),
                                    static_cast<int64_t>(cfg::kGateUpCols / cfg::kFractalN), 128});
    const gert::Shape expGateW4({numExperts, static_cast<int64_t>(cfg::kGateGroups),
                                 static_cast<int64_t>(cfg::kGateUpCols / cfg::kFractalN), 16, 32});
    const gert::Shape expGateScG64(
        {numExperts, static_cast<int64_t>(cfg::kGateGroups), static_cast<int64_t>(cfg::kGateUpCols)});
    const gert::Shape expGateScG32(
        {numExperts, static_cast<int64_t>(2U * cfg::kGateGroups), static_cast<int64_t>(cfg::kGateUpCols)});

    const gert::Shape expDownW4({numExperts, static_cast<int64_t>(cfg::kDownGroups),
                                 static_cast<int64_t>(cfg::kHidden / cfg::kFractalN), 16, 32});
    const gert::Shape expDownLo2W3(
        {numExperts, static_cast<int64_t>(cfg::kDownGroups), static_cast<int64_t>(cfg::kHidden / cfg::kFractalN), 256});
    const gert::Shape expDownHi1W3(
        {numExperts, static_cast<int64_t>(cfg::kDownGroups), static_cast<int64_t>(cfg::kHidden / cfg::kFractalN), 128});
    const gert::Shape expDownScG64(
        {numExperts, static_cast<int64_t>(cfg::kDownGroups), static_cast<int64_t>(cfg::kHidden)});
    const gert::Shape expDownScG32(
        {numExperts, static_cast<int64_t>(2U * cfg::kDownGroups), static_cast<int64_t>(cfg::kHidden)});

    uint64_t tKey = cfg::kTilingKeyW3W4G64;
    if ((*gateUpLo2 == expGateLo2W3) && (*gateUpHi1 == expGateHi1W3) && (*gateUpScale == expGateScG64) &&
        (*downW4 == expDownW4) && (*downScale == expDownScG64) && (downHi1 == nullptr)) {
        tKey = cfg::kTilingKeyW3W4G64;
    } else if ((*gateUpLo2 == expGateW4) && (*gateUpScale == expGateScG64) && (*downW4 == expDownW4) &&
               (*downScale == expDownScG64) && (downHi1 == nullptr)) {
        tKey = cfg::kTilingKeyW4W4G64;
    } else if ((*gateUpLo2 == expGateLo2W3) && (*gateUpHi1 == expGateHi1W3) && (*gateUpScale == expGateScG32) &&
               (*downW4 == expDownLo2W3) && (*downScale == expDownScG32) && (downHi1 != nullptr) &&
               (*downHi1 == expDownHi1W3)) {
        tKey = cfg::kTilingKeyW3W3G32;
    } else if ((*gateUpLo2 == expGateLo2W3) && (*gateUpHi1 == expGateHi1W3) && (*gateUpScale == expGateScG64) &&
               (*downW4 == expDownLo2W3) && (*downScale == expDownScG64) && (downHi1 != nullptr) &&
               (*downHi1 == expDownHi1W3)) {
        tKey = cfg::kTilingKeyW3W3G64;
    } else {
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
    out.tilingKey = tKey;
    return true;
}

} // namespace

namespace optiling {

static ge::graphStatus TileMoeRoutedSwigluDownW3w4g64(gert::TilingContext* context)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(context, coreNum)) {
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape* reqShapes[8] = {};
    const gert::CompileTimeTensorDesc* reqDescs[8] = {};
    for (size_t i = 0U; i < 8U; ++i) {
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
        (reqDescs[kIdxGateUpLo2]->GetDataType() != ge::DT_UINT8) ||
        (reqDescs[kIdxGateUpHi1]->GetDataType() != ge::DT_UINT8) ||
        (reqDescs[kIdxGateUpScale]->GetDataType() != ge::DT_FLOAT16) ||
        (reqDescs[kIdxDownW4]->GetDataType() != ge::DT_UINT8) ||
        (reqDescs[kIdxDownScale]->GetDataType() != ge::DT_FLOAT16) ||
        (reqDescs[kIdxExpertIds]->GetDataType() != ge::DT_INT32) || !ValidProbType(probDtype)) {
        OP_LOGE(context, "invalid required input data type");
        return ge::GRAPH_FAILED;
    }

    const auto* lastLiveShape = context->GetOptionalInputShape(kIdxLastLiveRow);
    const auto* lastLiveDesc = context->GetOptionalInputDesc(kIdxLastLiveRow);
    if ((lastLiveShape != nullptr) != (lastLiveDesc != nullptr)) {
        OP_LOGE(context, "inconsistent optional last_live_row");
        return ge::GRAPH_FAILED;
    }
    if ((lastLiveDesc != nullptr) &&
        ((lastLiveDesc->GetDataType() != ge::DT_INT32) || (lastLiveDesc->GetStorageFormat() != ge::FORMAT_ND))) {
        OP_LOGE(context, "last_live_row must be DT_INT32 FORMAT_ND");
        return ge::GRAPH_FAILED;
    }

    const auto* sharedDownShape = context->GetOptionalInputShape(kIdxSharedDown);
    const auto* sharedDownDesc = context->GetOptionalInputDesc(kIdxSharedDown);
    const auto* sharedGateShape = context->GetOptionalInputShape(kIdxSharedGate);
    const auto* sharedGateDesc = context->GetOptionalInputDesc(kIdxSharedGate);
    if (((sharedDownShape != nullptr) != (sharedDownDesc != nullptr)) ||
        ((sharedGateShape != nullptr) != (sharedGateDesc != nullptr)) ||
        ((sharedDownDesc != nullptr) != (sharedGateDesc != nullptr))) {
        OP_LOGE(context, "inconsistent optional shared expert inputs");
        return ge::GRAPH_FAILED;
    }
    if ((sharedDownDesc != nullptr) &&
        ((sharedDownDesc->GetDataType() != ge::DT_FLOAT16) || (sharedDownDesc->GetStorageFormat() != ge::FORMAT_ND) ||
         (sharedGateDesc->GetDataType() != ge::DT_FLOAT16) || (sharedGateDesc->GetStorageFormat() != ge::FORMAT_ND))) {
        OP_LOGE(context, "shared_down and shared_gate must be DT_FLOAT16 FORMAT_ND");
        return ge::GRAPH_FAILED;
    }

    const auto* downHi1Shape = context->GetOptionalInputShape(kIdxDownHi1);
    const auto* downHi1Desc = context->GetOptionalInputDesc(kIdxDownHi1);
    if ((downHi1Shape != nullptr) != (downHi1Desc != nullptr)) {
        OP_LOGE(context, "inconsistent optional down_hi1");
        return ge::GRAPH_FAILED;
    }
    if ((downHi1Desc != nullptr) &&
        ((downHi1Desc->GetDataType() != ge::DT_UINT8) || (downHi1Desc->GetStorageFormat() != ge::FORMAT_ND))) {
        OP_LOGE(context, "down_hi1 must be DT_UINT8 FORMAT_ND");
        return ge::GRAPH_FAILED;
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
            &reqShapes[kIdxActivation]->GetStorageShape(), &reqShapes[kIdxGateUpLo2]->GetStorageShape(),
            &reqShapes[kIdxGateUpHi1]->GetStorageShape(), &reqShapes[kIdxGateUpScale]->GetStorageShape(),
            &reqShapes[kIdxDownW4]->GetStorageShape(), &reqShapes[kIdxDownScale]->GetStorageShape(),
            &reqShapes[kIdxExpertIds]->GetStorageShape(), &reqShapes[kIdxProbabilities]->GetStorageShape(),
            (lastLiveShape != nullptr) ? &lastLiveShape->GetStorageShape() : nullptr,
            (sharedDownShape != nullptr) ? &sharedDownShape->GetStorageShape() : nullptr,
            (sharedGateShape != nullptr) ? &sharedGateShape->GetStorageShape() : nullptr,
            (downHi1Shape != nullptr) ? &downHi1Shape->GetStorageShape() : nullptr, parsed)) {
        OP_LOGE(context, "invalid input tensor shapes");
        return ge::GRAPH_FAILED;
    }

    const gert::Shape expectedOut(
        {static_cast<int64_t>(parsed.mTokens), static_cast<int64_t>(moe_routed_w3w4g64_local_lm::kHidden)});
    if (outShape->GetStorageShape() != expectedOut) {
        OP_LOGE(context, "result output shape mismatch");
        return ge::GRAPH_FAILED;
    }

    auto* ws = context->GetWorkspaceSizes(1U);
    auto* tiling = context->GetTilingData<MoeRoutedSwigluDownW3w4g64LocalLMTiling>();
    if ((ws == nullptr) || (tiling == nullptr)) {
        OP_LOGE(context, "GetWorkspaceSizes or GetTilingData returned nullptr");
        return ge::GRAPH_FAILED;
    }

    const auto wsLayout = moe_routed_w3w4g64_local_lm::MakeWorkspaceLayout(parsed.mTokens, parsed.numExperts,
                                                                           parsed.topK);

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
    if (context->SetTilingKey(parsed.tilingKey) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetTilingKey failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {

static graphStatus InferShapeMoeRoutedSwigluDownW3w4g64(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MoeRoutedSwigluDownW3w4g64LocalLM", "context is nullptr");
        return GRAPH_FAILED;
    }
    auto* result = context->GetOutputShape(0U);
    ParsedShapes parsed{};
    if ((result == nullptr) ||
        !ParseAndValidateShapes(
            context->GetInputShape(kIdxActivation), context->GetInputShape(kIdxGateUpLo2),
            context->GetInputShape(kIdxGateUpHi1), context->GetInputShape(kIdxGateUpScale),
            context->GetInputShape(kIdxDownW4), context->GetInputShape(kIdxDownScale),
            context->GetInputShape(kIdxExpertIds), context->GetInputShape(kIdxProbabilities),
            context->GetOptionalInputShape(kIdxLastLiveRow), context->GetOptionalInputShape(kIdxSharedDown),
            context->GetOptionalInputShape(kIdxSharedGate), context->GetOptionalInputShape(kIdxDownHi1), parsed)) {
        OP_LOGE(context, "invalid input or output shape");
        return GRAPH_FAILED;
    }
    *result = gert::Shape(
        {static_cast<int64_t>(parsed.mTokens), static_cast<int64_t>(moe_routed_w3w4g64_local_lm::kHidden)});
    return GRAPH_SUCCESS;
}

static graphStatus InferDataTypeMoeRoutedSwigluDownW3w4g64(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MoeRoutedSwigluDownW3w4g64LocalLM", "context is nullptr");
        return GRAPH_FAILED;
    }
    if ((context->GetInputDataType(kIdxActivation) != DT_FLOAT16) ||
        (context->GetInputDataType(kIdxGateUpLo2) != DT_UINT8) ||
        (context->GetInputDataType(kIdxGateUpHi1) != DT_UINT8) ||
        (context->GetInputDataType(kIdxGateUpScale) != DT_FLOAT16) ||
        (context->GetInputDataType(kIdxDownW4) != DT_UINT8) ||
        (context->GetInputDataType(kIdxDownScale) != DT_FLOAT16) ||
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
    const auto downHi1Type = context->GetOptionalInputDataType(kIdxDownHi1);
    if ((downHi1Type != DT_UNDEFINED) && (downHi1Type != DT_UINT8)) {
        OP_LOGE(context, "expected DT_UINT8 for optional down_hi1");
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

class MoeRoutedSwigluDownW3w4g64LocalLM : public OpDef {
public:
    explicit MoeRoutedSwigluDownW3w4g64LocalLM(const char* name) : OpDef(name)
    {
        this->Input("activation")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("gate_up_lo2")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8, ge::DT_UINT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("gate_up_hi1")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8, ge::DT_UINT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("gate_up_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("down_w4")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8, ge::DT_UINT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("down_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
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
        this->Input("down_hi1")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_UINT8, ge::DT_UINT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("result")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeMoeRoutedSwigluDownW3w4g64)
            .SetInferDataType(ge::InferDataTypeMoeRoutedSwigluDownW3w4g64);
        this->AICore().SetTiling(optiling::TileMoeRoutedSwigluDownW3w4g64).AddConfig("kirinx90");
    }
};

OP_ADD(MoeRoutedSwigluDownW3w4g64LocalLM);

} // namespace ops
