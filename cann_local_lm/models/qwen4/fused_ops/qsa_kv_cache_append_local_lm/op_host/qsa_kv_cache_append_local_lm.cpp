// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "register/op_def_registry.h"
#include "qwen4_host_utils.h"
#include <algorithm>
#include "../op_kernel/qwen4_draft_kv_append.h"

namespace {
using namespace qwen4_draft_kv;

int64_t Rows(const gert::RuntimeAttrs* attrs)
{
    const auto* rows = attrs ? attrs->GetInt(0) : nullptr;
    return rows ? *rows : 0;
}

template <class Shapes>
bool ValidShapes(Shapes shape, const gert::Shape* lastLive, int64_t rows, uint32_t& capacityOut)
{
    if (rows < 1 || rows > 8192) {
        return false;
    }
    if (lastLive && !(lastLive->GetDimNum() == 0 || *lastLive == gert::Shape({1}))) {
        return false;
    }
    for (uint32_t i = 0; i < 6; ++i) {
        if (!shape(i)) {
            return false;
        }
    }
    if (shape(3)->GetDimNum() != 3) {
        return false;
    }
    const int64_t cap = shape(3)->GetDim(1);
    if (cap < static_cast<int64_t>(kMinCapacity) || cap > static_cast<int64_t>(kMaxCapacity) ||
        (cap % static_cast<int64_t>(kCapacityAlign)) != 0) {
        return false;
    }
    const bool ok = *shape(0) == gert::Shape({kHeads * rows, kWidth}) && *shape(1) == *shape(0) &&
                    *shape(2) == gert::Shape({1, kHeads, cap, kWidth}) &&
                    *shape(3) == gert::Shape({kHeads, cap, kWidth}) && *shape(4) == gert::Shape({2 * kHeads, cap}) &&
                    *shape(5) == gert::Shape({3});
    if (!ok) {
        return false;
    }
    capacityOut = static_cast<uint32_t>(cap);
    return true;
}
} // namespace

namespace optiling {
static ge::graphStatus Tile(gert::TilingContext* context)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(context, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    const auto rows = Rows(context->GetAttrs());
    auto* tiling = context->GetTilingData<AppendTiling>();
    const auto* lastLive = context->GetOptionalInputShape(6);
    const gert::Shape* lastLiveShape = lastLive ? &lastLive->GetStorageShape() : nullptr;
    uint32_t capacity = 0U;
    if (!tiling || !ValidShapes(
                       [context](uint32_t i) -> const gert::Shape* {
                           const auto* input = context->GetInputShape(i);
                           return input ? &input->GetStorageShape() : nullptr;
                       },
                       lastLiveShape, rows, capacity)) {
        OP_LOGE(context, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    *tiling = {};
    tiling->rows = static_cast<uint32_t>(rows);
    tiling->cores = 1U;
    tiling->hasLastLive = (lastLiveShape != nullptr) ? 1U : 0U;
    tiling->capacity = capacity;
    if (context->SetBlockDim(1U) != ge::GRAPH_SUCCESS) {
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
} // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("QsaKvCacheAppendLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    uint32_t capacity = 0U;
    if (!ValidShapes([context](uint32_t i) { return context->GetInputShape(i); }, context->GetOptionalInputShape(6),
                     Rows(context->GetAttrs()), capacity)) {
        OP_LOGE(context, "invalid input shape");
        return GRAPH_FAILED;
    }
    auto* output = context->GetOutputShape(0);
    if (!output) {
        OP_LOGE(context, "invalid output shape");
        return GRAPH_FAILED;
    }
    *output = gert::Shape({8});
    return GRAPH_SUCCESS;
}

static graphStatus InferType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("QsaKvCacheAppendLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (context->GetInputDataType(0) != ge::DT_FLOAT16 || context->GetInputDataType(1) != ge::DT_FLOAT16 ||
        context->GetInputDataType(2) != ge::DT_INT8 || context->GetInputDataType(3) != ge::DT_INT8 ||
        context->GetInputDataType(4) != ge::DT_FLOAT || context->GetInputDataType(5) != ge::DT_INT32) {
        OP_LOGE(context, "invalid input data type");
        return ge::GRAPH_FAILED;
    }
    const auto lastLiveDtype = context->GetOptionalInputDataType(6);
    if (lastLiveDtype != ge::DT_UNDEFINED && lastLiveDtype != ge::DT_INT32) {
        OP_LOGE(context, "expected DT_INT32 for optional last_live_row");
        return ge::GRAPH_FAILED;
    }
    if (context->SetOutputDataType(0, ge::DT_INT32) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetOutputDataType failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class QsaKvCacheAppendLocalLM : public OpDef {
public:
    explicit QsaKvCacheAppendLocalLM(const char* name) : OpDef(name)
    {
        Input("key_update").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("value_update").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("draft_value").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Input("draft_key_codes").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Input("draft_key_scales").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        Input("draft_append").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Input("last_live_row").ParamType(OPTIONAL).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("kv_sync").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Attr("rows").AttrType(REQUIRED).Int();
        SetInferShape(ge::InferShape).SetInferDataType(ge::InferType);
        AICore().SetTiling(optiling::Tile);
        AICore().AddConfig("kirinx90");
    }
};
OP_ADD(QsaKvCacheAppendLocalLM);
} // namespace ops
