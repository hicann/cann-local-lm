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
#include "tiling/tiling_api.h"

namespace {
constexpr int64_t kMaxOutputCols = 1048576;
constexpr int64_t kMaxNz64Cols = 4096;
constexpr int64_t kLayoutNk = 0;
constexpr int64_t kLayoutPrefillNz64 = 1;

int64_t ReadWeightLayout(const gert::RuntimeAttrs* attrs)
{
    if (attrs == nullptr) {
        return kLayoutNk;
    }
    const auto* val = attrs->GetInt(0);
    return (val != nullptr) ? *val : kLayoutNk;
}

bool ValidFp16GemvShape(const gert::Shape& sx, const gert::Shape& sw, int64_t weightLayout, int64_t& m, int64_t& k,
                        int64_t& n)
{
    if (sw.GetDimNum() != 2 || (weightLayout != kLayoutNk && weightLayout != kLayoutPrefillNz64)) {
        return false;
    }
    if (sx.GetDimNum() == 2) {
        m = sx.GetDim(0);
        k = sx.GetDim(1);
    } else if (sx.GetDimNum() == 3 && sx.GetDim(0) == 1) {
        m = sx.GetDim(1);
        k = sx.GetDim(2);
    } else {
        return false;
    }
    if (weightLayout == kLayoutPrefillNz64) {
        if (sw.GetDim(0) != k) {
            return false;
        }
        n = sw.GetDim(1);
        return m >= 1 && m <= 16 && k >= 64 && k <= 2048 && (k % 64) == 0 && n >= 16 && n <= kMaxNz64Cols &&
               (n % 16) == 0;
    }
    n = sw.GetDim(0);
    if (sw.GetDim(1) != k) {
        return false;
    }
    const bool longRow = m == 1 && k == 4096 && n == 2048;
    return m >= 1 && m <= 16 && k >= 64 && (k <= 2048 || longRow) && (k % 64) == 0 && n >= 16 && n <= kMaxOutputCols &&
           (n % 16) == 0;
}
} // namespace

namespace optiling {
BEGIN_TILING_DATA_DEF(GemvFp16LocalLMTiling)
TILING_DATA_FIELD_DEF(uint32_t, m);
TILING_DATA_FIELD_DEF(uint32_t, k);
TILING_DATA_FIELD_DEF(uint32_t, n);
TILING_DATA_FIELD_DEF(uint32_t, blockDim);
TILING_DATA_FIELD_DEF(uint32_t, weightLayout);
TILING_DATA_FIELD_DEF(uint32_t, reserved);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(GemvFp16LocalLM, GemvFp16LocalLMTiling)

static ge::graphStatus TilingFp16GemvRows(gert::TilingContext* context)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(context, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    const auto* x = context->GetInputShape(0);
    const auto* w = context->GetInputShape(1);
    if (!x || !w) {
        OP_LOGE(context, "input shape is nullptr");
        return ge::GRAPH_FAILED;
    }
    const int64_t weightLayout = ReadWeightLayout(context->GetAttrs());
    int64_t m = 0;
    int64_t k = 0;
    int64_t n = 0;
    if (!ValidFp16GemvShape(x->GetStorageShape(), w->GetStorageShape(), weightLayout, m, k, n)) {
        OP_LOGE(context, "invalid input shape for tiling");
        return ge::GRAPH_FAILED;
    }

    const uint32_t bdim = std::min(1U, coreNum);

    GemvFp16LocalLMTiling tiling;
    tiling.set_m(static_cast<uint32_t>(m));
    tiling.set_k(static_cast<uint32_t>(k));
    tiling.set_n(static_cast<uint32_t>(n));
    tiling.set_blockDim(bdim);
    tiling.set_weightLayout(static_cast<uint32_t>(weightLayout));
    tiling.set_reserved(0U);
    auto* rawTiling = context->GetRawTilingData();
    if (rawTiling == nullptr || rawTiling->GetData() == nullptr || rawTiling->GetCapacity() < tiling.GetDataSize()) {
        OP_LOGE(context, "GetRawTilingData failed or buffer capacity is insufficient");
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
    rawTiling->SetDataSize(tiling.GetDataSize());
    if (context->SetBlockDim(bdim) != ge::GRAPH_SUCCESS) {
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
static graphStatus InferShapeFp16GemvRows(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("GemvFp16LocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto* x = context->GetInputShape(0);
    const auto* w = context->GetInputShape(1);
    auto* y = context->GetOutputShape(0);
    const int64_t weightLayout = ReadWeightLayout(context->GetAttrs());
    int64_t m = 0;
    int64_t k = 0;
    int64_t n = 0;
    if (!x || !w || !y || !ValidFp16GemvShape(*x, *w, weightLayout, m, k, n)) {
        OP_LOGE(context, "invalid input shape");
        return GRAPH_FAILED;
    }
    if (x->GetDimNum() == 2) {
        *y = gert::Shape({x->GetDim(0), n});
    } else if (x->GetDimNum() == 3) {
        *y = gert::Shape({x->GetDim(0), x->GetDim(1), n});
    } else {
        OP_LOGE(context, "unsupported input rank");
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}

static graphStatus InferDtypeFp16GemvRows(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("GemvFp16LocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (context->GetInputDataType(0) != ge::DT_FLOAT16 || context->GetInputDataType(1) != ge::DT_FLOAT16) {
        OP_LOGE(context, "expected DT_FLOAT16 inputs");
        return ge::GRAPH_FAILED;
    }
    if (context->SetOutputDataType(0, ge::DT_FLOAT16) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetOutputDataType failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class GemvFp16LocalLM : public OpDef {
public:
    explicit GemvFp16LocalLM(const char* name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("w").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Attr("weight_layout").AttrType(OPTIONAL).Int(kLayoutNk);
        this->SetInferShape(ge::InferShapeFp16GemvRows).SetInferDataType(ge::InferDtypeFp16GemvRows);
        this->AICore().SetTiling(optiling::TilingFp16GemvRows);
        this->AICore().AddConfig("kirinx90");
    }
};
OP_ADD(GemvFp16LocalLM);
} // namespace ops
