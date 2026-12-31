// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#define QWEN4_WIDE_PROJECTION
#include "register/op_def_registry.h"
#include "qwen4_host_utils.h"
#include <algorithm>
#include "qwen4_gemv_rows_tiling.h"

namespace {
constexpr int64_t kGroup = 128;
constexpr int64_t kInterleavedBytesPerColGroup = 66; // 64 B W4 + 2 B inline FP16 scale
#if defined(QWEN4_WIDE_HEAD) || defined(QWEN4_WIDE_PROJECTION)
constexpr int64_t kTile = 512;
constexpr int64_t kMinRows = 1;
#else
constexpr int64_t kTile = 256;
constexpr int64_t kMinRows = 1;
#endif

bool IsInterleavedPacked(const gert::Shape* packed, const gert::Shape* groupScale, int64_t n, int64_t k)
{
    return *packed == gert::Shape({n, (k / kGroup) * kInterleavedBytesPerColGroup}) && *groupScale == gert::Shape({1});
}

bool ValidPacked(const gert::Shape* history, const gert::Shape* filter, const gert::Shape* slot)
{
    return history && filter && slot && *history == gert::Shape({4, 8192, 4}) && *filter == gert::Shape({8192, 1, 4}) &&
           *slot == gert::Shape({1});
}

bool Valid(const gert::Shape* x, const gert::Shape* packed, const gert::Shape* bias, const gert::Shape* tokenScale,
           const gert::Shape* groupScale)
{
    if (!x || !packed || !bias || !tokenScale || !groupScale || x->GetDimNum() != 2 || bias->GetDimNum() != 1) {
        return false;
    }
    const int64_t k = x->GetDim(1);
    const int64_t m = x->GetDim(0);
    const int64_t n = bias->GetDim(0);
#ifdef QWEN4_WIDE_HEAD
    if (n != 248320 || k != 2048)
        return false;
#elif defined(QWEN4_WIDE_PROJECTION)
    if (n != 8192 || k != 2048)
        return false;
#endif
    if (!(k >= 256 && k <= 4096 && k % 256 == 0 && n >= 512 && n <= 248320 && n % kTile == 0 && m >= kMinRows &&
          m <= 4 && *x == gert::Shape({m, k}) && *tokenScale == gert::Shape({m}))) {
        return false;
    }
    const bool isLegacy = (*packed == gert::Shape({n, k / 2})) && (*groupScale == gert::Shape({k / kGroup, n}));
    return isLegacy || IsInterleavedPacked(packed, groupScale, n, k);
}
} // namespace

namespace optiling {
static ge::graphStatus TileGemv(gert::TilingContext* context)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(context, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    const auto* x = context->GetInputShape(0);
    const auto* pack = context->GetInputShape(1);
    const auto* bias = context->GetInputShape(2);
    const auto* s1 = context->GetInputShape(3);
    const auto* s2 = context->GetInputShape(4);
    const auto* history = context->GetInputShape(5);
    const auto* filter = context->GetInputShape(6);
    const auto* slot = context->GetInputShape(7);
    if (!history || !filter || !slot ||
        !ValidPacked(&history->GetStorageShape(), &filter->GetStorageShape(), &slot->GetStorageShape())) {
        OP_LOGE(context, "invalid conv state or filter shape");
        return ge::GRAPH_FAILED;
    }
    auto* plan = context->GetTilingData<Qwen4GemvRowsTiling>();
    if (!x || !pack || !bias || !s1 || !s2 || !plan ||
        !Valid(&x->GetStorageShape(), &pack->GetStorageShape(), &bias->GetStorageShape(), &s1->GetStorageShape(),
               &s2->GetStorageShape())) {
        OP_LOGE(context, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    const auto n = static_cast<int32_t>(bias->GetStorageShape().GetDim(0));
    const auto k = static_cast<int32_t>(x->GetStorageShape().GetDim(1));
    const bool isInterleaved = IsInterleavedPacked(&pack->GetStorageShape(), &s2->GetStorageShape(), n, k);
    *plan = {static_cast<int32_t>(x->GetStorageShape().GetDim(0)), n, k, kGroup, 16, kTile, 1, 1, 0};
    static_assert(sizeof(Qwen4GemvRowsTiling) % 8U == 0U, "Qwen4GemvRowsTiling must be 8-byte aligned");
    if (context->SetTilingKey(isInterleaved ? 1U : 0U) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetTilingKey failed");
        return ge::GRAPH_FAILED;
    }
    if (context->SetBlockDim(1U) != ge::GRAPH_SUCCESS) {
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
static graphStatus InferShapeGemv(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("W4a8QkvConv1dDecodeLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    auto* y = context->GetOutputShape(0);
    auto* next = context->GetOutputShape(1);
    const auto* history = context->GetInputShape(5);
    if (!next || !ValidPacked(history, context->GetInputShape(6), context->GetInputShape(7))) {
        OP_LOGE(context, "invalid conv state or filter shape");
        return GRAPH_FAILED;
    }
    if (!y || !Valid(context->GetInputShape(0), context->GetInputShape(1), context->GetInputShape(2),
                     context->GetInputShape(3), context->GetInputShape(4))) {
        OP_LOGE(context, "invalid input shape");
        return GRAPH_FAILED;
    }
    *next = *history;
    *y = gert::Shape({1, context->GetInputShape(0)->GetDim(0), context->GetInputShape(2)->GetDim(0)});
    return GRAPH_SUCCESS;
}

static graphStatus InferTypeGemv(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("W4a8QkvConv1dDecodeLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (context->GetInputDataType(0) != DT_INT8 || context->GetInputDataType(1) != DT_INT8 ||
        context->GetInputDataType(2) != DT_FLOAT16 || context->GetInputDataType(3) != DT_FLOAT ||
        context->GetInputDataType(4) != DT_UINT64 || context->GetInputDataType(5) != DT_FLOAT16 ||
        context->GetInputDataType(6) != DT_FLOAT16 || context->GetInputDataType(7) != DT_INT32) {
        OP_LOGE(context, "invalid input data type");
        return GRAPH_FAILED;
    }
    if (context->SetOutputDataType(0, DT_FLOAT16) != GRAPH_SUCCESS ||
        context->SetOutputDataType(1, DT_FLOAT16) != GRAPH_SUCCESS) {
        OP_LOGE(context, "SetOutputDataType failed");
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class W4a8QkvConv1dDecodeLocalLM : public OpDef {
public:
    explicit W4a8QkvConv1dDecodeLocalLM(const char* name) : OpDef(name)
    {
        Input("x1").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Input("packed_x2").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Input("bias").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("x1_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        Input("x2_scale").ParamType(REQUIRED).DataType({ge::DT_UINT64}).Format({ge::FORMAT_ND});
        Input("state").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("filter").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("committed_slot").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("next_state").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        SetInferShape(ge::InferShapeGemv).SetInferDataType(ge::InferTypeGemv);
        AICore().SetTiling(optiling::TileGemv);
        AICore().AddConfig("kirinx90");
    }
};
OP_ADD(W4a8QkvConv1dDecodeLocalLM);
} // namespace ops
