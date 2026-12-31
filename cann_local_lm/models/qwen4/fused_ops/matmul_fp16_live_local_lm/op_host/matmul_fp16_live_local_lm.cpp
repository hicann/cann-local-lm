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
#include "../op_kernel/qwen4_fp16_prefill_live_matmul_contract.h"

namespace {
using namespace qwen4_fp16_prefill_live;

bool ValidInputs(const gert::Shape* x, const gert::Shape* w, const gert::Shape* lastLive)
{
    if (!x || !w || !lastLive || x->GetDimNum() != 2 || w->GetDimNum() != 2) {
        return false;
    }
    const auto m = x->GetDim(0);
    const auto k = x->GetDim(1);
    const auto n = w->GetDim(1);
    return m >= 1 && m <= 8192 && k >= kTileK && k <= 8192 && (k % kTileK == 0) && w->GetDim(0) == k && n >= kFractal &&
           n <= 4096 && (n % kFractal == 0) && (lastLive->GetDimNum() == 0 || *lastLive == gert::Shape({1}));
}

bool ValidGdnGateInputs(const gert::Shape* x, const gert::Shape* w, const gert::Shape* lastLive,
                        const gert::Shape* dtBias, const gert::Shape* negA)
{
    if (!ValidInputs(x, w, lastLive) || !dtBias || !negA) {
        return false;
    }
    return x->GetDim(1) <= 2048 && w->GetDim(1) == static_cast<int64_t>(kGdnGateN) &&
           *dtBias == gert::Shape({static_cast<int64_t>(kGdnHeads)}) &&
           *negA == gert::Shape({static_cast<int64_t>(kGdnHeads)});
}

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MatmulFp16LiveLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto* x = context->GetInputShape(0);
    const auto* w = context->GetInputShape(1);
    const auto* lastLive = context->GetInputShape(2);
    auto* y = context->GetOutputShape(0);
    if (!y || !ValidInputs(x, w, lastLive)) {
        OP_LOGE(context, "invalid input shape");
        return ge::GRAPH_FAILED;
    }
    *y = gert::Shape({x->GetDim(0), w->GetDim(1)});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MatmulFp16LiveLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (context->GetInputDataType(0) != ge::DT_FLOAT16 || context->GetInputDataType(1) != ge::DT_FLOAT16 ||
        context->GetInputDataType(2) != ge::DT_INT32) {
        OP_LOGE(context, "invalid input data type");
        return ge::GRAPH_FAILED;
    }
    if (context->SetOutputDataType(0, ge::DT_FLOAT16) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetOutputDataType failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(context, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    const auto* x = context->GetInputShape(0);
    const auto* w = context->GetInputShape(1);
    const auto* lastLive = context->GetInputShape(2);
    auto* spec = context->GetTilingData<Qwen4Fp16PrefillLiveMatmulTiling>();
    if (!x || !w || !lastLive || !spec ||
        !ValidInputs(&x->GetStorageShape(), &w->GetStorageShape(), &lastLive->GetStorageShape())) {
        OP_LOGE(context, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    *spec = {};
    spec->rows = static_cast<uint32_t>(x->GetStorageShape().GetDim(0));
    spec->k = static_cast<uint32_t>(x->GetStorageShape().GetDim(1));
    spec->n = static_cast<uint32_t>(w->GetStorageShape().GetDim(1));
    if (context->SetBlockDim(std::min(1U, coreNum)) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetBlockDim failed");
        return ge::GRAPH_FAILED;
    }
    auto* ws = context->GetWorkspaceSizes(1);
    if (ws == nullptr) {
        OP_LOGE(context, "GetWorkspaceSizes returned nullptr");
        return ge::GRAPH_FAILED;
    }
    ws[0] = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferShapeGdnGate(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MatmulFp16GdnGateLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto* x = context->GetInputShape(0);
    const auto* w = context->GetInputShape(1);
    const auto* lastLive = context->GetInputShape(2);
    const auto* dtBias = context->GetInputShape(3);
    const auto* negA = context->GetInputShape(4);
    auto* beta = context->GetOutputShape(0);
    auto* decay = context->GetOutputShape(1);
    if (!beta || !decay || !ValidGdnGateInputs(x, w, lastLive, dtBias, negA)) {
        OP_LOGE(context, "invalid input shape");
        return ge::GRAPH_FAILED;
    }
    *beta = gert::Shape({x->GetDim(0), static_cast<int64_t>(kGdnHeads)});
    *decay = gert::Shape({x->GetDim(0), static_cast<int64_t>(kGdnHeads)});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeGdnGate(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MatmulFp16GdnGateLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (context->GetInputDataType(0) != ge::DT_FLOAT16 || context->GetInputDataType(1) != ge::DT_FLOAT16 ||
        context->GetInputDataType(2) != ge::DT_INT32 || context->GetInputDataType(3) != ge::DT_FLOAT ||
        context->GetInputDataType(4) != ge::DT_FLOAT) {
        OP_LOGE(context, "invalid input data type");
        return ge::GRAPH_FAILED;
    }
    if (context->SetOutputDataType(0, ge::DT_FLOAT16) != ge::GRAPH_SUCCESS ||
        context->SetOutputDataType(1, ge::DT_FLOAT) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetOutputDataType failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingFuncGdnGate(gert::TilingContext* context)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(context, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    const auto* x = context->GetInputShape(0);
    const auto* w = context->GetInputShape(1);
    const auto* lastLive = context->GetInputShape(2);
    const auto* dtBias = context->GetInputShape(3);
    const auto* negA = context->GetInputShape(4);
    auto* spec = context->GetTilingData<Qwen4Fp16PrefillLiveMatmulTiling>();
    if (!x || !w || !lastLive || !dtBias || !negA || !spec ||
        !ValidGdnGateInputs(&x->GetStorageShape(), &w->GetStorageShape(), &lastLive->GetStorageShape(),
                            &dtBias->GetStorageShape(), &negA->GetStorageShape())) {
        OP_LOGE(context, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    *spec = {};
    spec->rows = static_cast<uint32_t>(x->GetStorageShape().GetDim(0));
    spec->k = static_cast<uint32_t>(x->GetStorageShape().GetDim(1));
    spec->n = static_cast<uint32_t>(w->GetStorageShape().GetDim(1));
    spec->reserved = 1U;
    if (context->SetBlockDim(std::min(1U, coreNum)) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetBlockDim failed");
        return ge::GRAPH_FAILED;
    }
    auto* ws = context->GetWorkspaceSizes(1);
    if (ws == nullptr) {
        OP_LOGE(context, "GetWorkspaceSizes returned nullptr");
        return ge::GRAPH_FAILED;
    }
    ws[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace ops {
class MatmulFp16LiveLocalLM : public OpDef {
public:
    explicit MatmulFp16LiveLocalLM(const char* name);
};

MatmulFp16LiveLocalLM::MatmulFp16LiveLocalLM(const char* name) : OpDef(name)
{
    Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("w").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("last_live_row").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    SetInferShape(InferShape).SetInferDataType(InferDataType);
    AICore().SetTiling(TilingFunc).AddConfig("kirinx90");
}
OP_ADD(MatmulFp16LiveLocalLM);

class MatmulFp16GdnGateLocalLM : public OpDef {
public:
    explicit MatmulFp16GdnGateLocalLM(const char* name);
};

MatmulFp16GdnGateLocalLM::MatmulFp16GdnGateLocalLM(const char* name) : OpDef(name)
{
    Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("w").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("last_live_row").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Input("dt_bias").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    Input("negative_a").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    Output("beta").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Output("g").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    SetInferShape(InferShapeGdnGate).SetInferDataType(InferDataTypeGdnGate);
    AICore().SetTiling(TilingFuncGdnGate).AddConfig("kirinx90");
}
OP_ADD(MatmulFp16GdnGateLocalLM);
} // namespace ops
