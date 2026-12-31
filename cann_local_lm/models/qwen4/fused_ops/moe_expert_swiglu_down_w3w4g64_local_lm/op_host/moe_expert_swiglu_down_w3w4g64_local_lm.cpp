// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "register/op_def_registry.h"
#include "qwen4_host_utils.h"
#include "tiling/tiling_api.h"
#include <algorithm>

namespace {
constexpr int64_t kTopK = 8;
constexpr int64_t kMaxCombineTokens = 4;
constexpr int64_t kGateGroups = 32;
constexpr int64_t kGateFractals = 64;
constexpr int64_t kDownGroups = 8;
constexpr int64_t kDownFractals = 128;
constexpr uint64_t kTilingKeyW3W4G64 = 0ULL;
constexpr uint64_t kTilingKeyW4W4G64 = 1ULL;
constexpr uint64_t kTilingKeyW3W3G64 = 2ULL;

bool DownShape(const gert::Shape* weights, const gert::Shape* factors, const gert::Shape* downHi, int64_t experts,
               bool& downIsW3Out)
{
    if (!weights || !factors)
        return false;
    if (*factors != gert::Shape({experts, kDownGroups, 2048}))
        return false;
    const bool hasW3Hi = (downHi != nullptr) && (*downHi == gert::Shape({experts, kDownGroups, kDownFractals, 128}));
    if (hasW3Hi) {
        downIsW3Out = true;
        return (*weights == gert::Shape({experts, kDownGroups, kDownFractals, 256}));
    }
    if (downHi != nullptr && downHi->GetShapeSize() > 1) {
        return false;
    }
    downIsW3Out = false;
    return (*weights == gert::Shape({experts, 2048, 256})) ||
           (*weights == gert::Shape({experts, kDownGroups, kDownFractals, 16, 32}));
}

bool ValidCombineShapes(const gert::Shape* rowIdx, const gert::Shape* scales, const gert::Shape* sharedExpert,
                        const gert::Shape* sharedGate, int64_t routes, uint32_t& combineTokens)
{
    const bool hasAny = (rowIdx != nullptr) || (scales != nullptr) || (sharedExpert != nullptr) ||
                        (sharedGate != nullptr);
    if (!hasAny) {
        combineTokens = 0U;
        return true;
    }
    if (!rowIdx || !scales || !sharedExpert || !sharedGate) {
        return false;
    }
    if ((routes % kTopK) != 0) {
        return false;
    }
    const int64_t tokens = routes / kTopK;
    if (tokens < 1 || tokens > kMaxCombineTokens) {
        return false;
    }
    const bool validGate = (*sharedGate == gert::Shape({tokens, 1})) || (*sharedGate == gert::Shape({tokens}));
    if (*rowIdx != gert::Shape({routes}) || *scales != gert::Shape({tokens, kTopK}) ||
        *sharedExpert != gert::Shape({tokens, 2048}) || !validGate) {
        return false;
    }
    combineTokens = static_cast<uint32_t>(tokens);
    return true;
}

bool GetPlan(const gert::Shape* x, const gert::Shape* gateLo, const gert::Shape* gateHi, const gert::Shape* gateScales,
             const gert::Shape* tokenScale, const gert::Shape* count, uint32_t& rowsOut, uint32_t& kOut, uint32_t& nOut,
             uint32_t& expertsOut, uint64_t& tilingKeyOut)
{
    if (!x || !gateLo || !gateHi || !gateScales || !tokenScale || !count || x->GetDimNum() != 2 ||
        gateScales->GetDimNum() != 3) {
        return false;
    }
    const int64_t rows = x->GetDim(0);
    const int64_t k = x->GetDim(1);
    const int64_t experts = gateScales->GetDim(0);
    const int64_t n = 1024;
    if ((rows != 8 && rows != 16 && rows != 24 && rows != 32 && rows != 48 && rows != 64) || (k != 2048) ||
        (experts != 4 && experts != 64 && experts != 256) || *gateScales != gert::Shape({experts, kGateGroups, n}) ||
        *tokenScale != gert::Shape({rows}) || *count != gert::Shape({experts})) {
        return false;
    }
    const bool isW3 = (*gateLo == gert::Shape({experts, kGateGroups, kGateFractals, 256})) &&
                      (*gateHi == gert::Shape({experts, kGateGroups, kGateFractals, 128}));
    const bool isW4 = (*gateLo == gert::Shape({experts, kGateGroups, kGateFractals, 16, 32}) ||
                       *gateLo == gert::Shape({experts, n, k / 2})) &&
                      (gateHi->GetShapeSize() >= 1);
    if (!isW3 && !isW4) {
        return false;
    }
    rowsOut = static_cast<uint32_t>(rows);
    kOut = static_cast<uint32_t>(k);
    nOut = static_cast<uint32_t>(n);
    expertsOut = static_cast<uint32_t>(experts);
    tilingKeyOut = isW4 ? kTilingKeyW4W4G64 : kTilingKeyW3W4G64;
    return true;
}
} // namespace

namespace optiling {
BEGIN_TILING_DATA_DEF(MoeExpertSwigluDownW3w4g64Tiling)
TILING_DATA_FIELD_DEF(uint32_t, rows);
TILING_DATA_FIELD_DEF(uint32_t, k);
TILING_DATA_FIELD_DEF(uint32_t, n);
TILING_DATA_FIELD_DEF(uint32_t, experts);
TILING_DATA_FIELD_DEF(uint32_t, combineTokens);
TILING_DATA_FIELD_DEF(uint32_t, reserved);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(MoeExpertSwigluDownW3w4g64LocalLM, MoeExpertSwigluDownW3w4g64Tiling)

static ge::graphStatus Tile(gert::TilingContext* context)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(context, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    const gert::StorageShape* inputs[8];
    for (size_t i = 0; i < 8; ++i) {
        inputs[i] = context->GetInputShape(i);
        if (!inputs[i]) {
            OP_LOGE(context, "invalid tiling parameters");
            return ge::GRAPH_FAILED;
        }
    }
    const auto* optDownHi = context->GetOptionalInputShape(12);
    uint32_t rows = 0U, k = 0U, n = 0U, experts = 0U;
    uint64_t tilingKey = kTilingKeyW3W4G64;
    bool downIsW3 = false;
    if (!GetPlan(&inputs[0]->GetStorageShape(), &inputs[1]->GetStorageShape(), &inputs[2]->GetStorageShape(),
                 &inputs[3]->GetStorageShape(), &inputs[4]->GetStorageShape(), &inputs[5]->GetStorageShape(), rows, k,
                 n, experts, tilingKey) ||
        !DownShape(&inputs[6]->GetStorageShape(), &inputs[7]->GetStorageShape(),
                   optDownHi ? &optDownHi->GetStorageShape() : nullptr, experts, downIsW3)) {
        OP_LOGE(context, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    if (downIsW3) {
        if (tilingKey != kTilingKeyW3W4G64) {
            OP_LOGE(context, "W4 gate + W3 down is not supported");
            return ge::GRAPH_FAILED;
        }
        tilingKey = kTilingKeyW3W3G64;
    }
    context->SetTilingKey(tilingKey);
    const auto* optRowIdx = context->GetOptionalInputShape(8);
    const auto* optScales = context->GetOptionalInputShape(9);
    const auto* optShared = context->GetOptionalInputShape(10);
    const auto* optGate = context->GetOptionalInputShape(11);
    uint32_t combineTokens = 0U;
    if (!ValidCombineShapes(optRowIdx ? &optRowIdx->GetStorageShape() : nullptr,
                            optScales ? &optScales->GetStorageShape() : nullptr,
                            optShared ? &optShared->GetStorageShape() : nullptr,
                            optGate ? &optGate->GetStorageShape() : nullptr, rows, combineTokens)) {
        OP_LOGE(context, "invalid optional combine shapes");
        return ge::GRAPH_FAILED;
    }
    MoeExpertSwigluDownW3w4g64Tiling tiling;
    tiling.set_rows(rows);
    tiling.set_k(k);
    tiling.set_n(n);
    tiling.set_experts(experts);
    tiling.set_combineTokens(combineTokens);
    tiling.set_reserved(0U);
    auto* rawTiling = context->GetRawTilingData();
    if (rawTiling == nullptr || rawTiling->GetData() == nullptr || rawTiling->GetCapacity() < tiling.GetDataSize()) {
        OP_LOGE(context, "GetRawTilingData failed or buffer capacity is insufficient");
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
    rawTiling->SetDataSize(tiling.GetDataSize());
    if (context->SetBlockDim(std::min(1U, coreNum)) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetBlockDim failed");
        return ge::GRAPH_FAILED;
    }
    auto* ws = context->GetWorkspaceSizes(1);
    if (ws == nullptr) {
        OP_LOGE(context, "GetWorkspaceSizes returned nullptr");
        return ge::GRAPH_FAILED;
    }
    ws[0] = 0U;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static graphStatus Infer(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MoeExpertSwigluDownW3w4g64LocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    uint32_t rows = 0U, k = 0U, n = 0U, experts = 0U;
    uint32_t combineTokens = 0U;
    uint64_t tilingKey = kTilingKeyW3W4G64;
    bool downIsW3 = false;
    auto* y = context->GetOutputShape(0);
    if (!y ||
        !GetPlan(context->GetInputShape(0), context->GetInputShape(1), context->GetInputShape(2),
                 context->GetInputShape(3), context->GetInputShape(4), context->GetInputShape(5), rows, k, n, experts,
                 tilingKey) ||
        !DownShape(context->GetInputShape(6), context->GetInputShape(7), context->GetOptionalInputShape(12), experts,
                   downIsW3) ||
        (downIsW3 && tilingKey != kTilingKeyW3W4G64) ||
        !ValidCombineShapes(context->GetOptionalInputShape(8), context->GetOptionalInputShape(9),
                            context->GetOptionalInputShape(10), context->GetOptionalInputShape(11), rows,
                            combineTokens)) {
        OP_LOGE(context, "invalid input or output shape");
        return GRAPH_FAILED;
    }
    *y = gert::Shape({combineTokens > 0U ? static_cast<int64_t>(combineTokens) : static_cast<int64_t>(rows), 2048});
    return GRAPH_SUCCESS;
}

static graphStatus InferType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MoeExpertSwigluDownW3w4g64LocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    auto isByte = [](DataType dt) { return dt == DT_INT8 || dt == DT_UINT8; };
    if (context->GetInputDataType(0) != DT_INT8 || !isByte(context->GetInputDataType(1)) ||
        !isByte(context->GetInputDataType(2)) || context->GetInputDataType(3) != DT_FLOAT16 ||
        context->GetInputDataType(4) != DT_FLOAT || context->GetInputDataType(5) != DT_INT64 ||
        !isByte(context->GetInputDataType(6)) || context->GetInputDataType(7) != DT_FLOAT16) {
        OP_LOGE(context, "invalid input data type");
        return GRAPH_FAILED;
    }
    const auto t8 = context->GetOptionalInputDataType(8);
    const auto t9 = context->GetOptionalInputDataType(9);
    const auto t10 = context->GetOptionalInputDataType(10);
    const auto t11 = context->GetOptionalInputDataType(11);
    const bool allUndef = (t8 == DT_UNDEFINED && t9 == DT_UNDEFINED && t10 == DT_UNDEFINED && t11 == DT_UNDEFINED);
    const bool allValid = (t8 == DT_INT32 && t9 == DT_FLOAT16 && t10 == DT_FLOAT16 && t11 == DT_FLOAT16);
    if (!allUndef && !allValid) {
        OP_LOGE(context, "invalid optional combine input data types");
        return GRAPH_FAILED;
    }
    const auto t12 = context->GetOptionalInputDataType(12);
    if (t12 != DT_UNDEFINED && !isByte(t12)) {
        OP_LOGE(context, "invalid optional down_w_hi data type");
        return GRAPH_FAILED;
    }
    if (context->SetOutputDataType(0, DT_FLOAT16) != GRAPH_SUCCESS) {
        OP_LOGE(context, "SetOutputDataType failed");
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class MoeExpertSwigluDownW3w4g64LocalLM : public OpDef {
public:
    explicit MoeExpertSwigluDownW3w4g64LocalLM(const char* name) : OpDef(name)
    {
        Input("x").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Input("gate_w_lo").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Input("gate_w_hi").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Input("gate_scales").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("token_scales").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        Input("group_count").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        Input("down_packed").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Input("down_scales").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("expanded_row_idx").ParamType(OPTIONAL).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Input("scales").ParamType(OPTIONAL).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("shared_expert").ParamType(OPTIONAL).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("shared_gate").ParamType(OPTIONAL).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("down_w_hi").ParamType(OPTIONAL).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        SetInferShape(ge::Infer).SetInferDataType(ge::InferType);
        AICore().SetTiling(optiling::Tile);
        AICore().AddConfig("kirinx90");
    }
};
OP_ADD(MoeExpertSwigluDownW3w4g64LocalLM);
} // namespace ops
