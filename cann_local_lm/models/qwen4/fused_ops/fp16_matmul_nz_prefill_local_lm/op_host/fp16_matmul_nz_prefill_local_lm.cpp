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
#include <cstdint>

struct Fp16MatmulNzPrefillTiling {
    uint32_t m;
    uint32_t k;
    uint32_t n;
    uint32_t layout;
};
static_assert(sizeof(Fp16MatmulNzPrefillTiling) == 16U, "Tiling struct must be 8-byte aligned");

namespace {
constexpr int64_t kMinRows = 64;
constexpr int64_t kMaxRows = 8192;
constexpr int64_t kMaxResidentK = 2048;
constexpr int64_t kMaxDim = 8192;
constexpr uint32_t kLayoutNdKn = 0U;
constexpr uint32_t kLayoutNdNk = 1U;
constexpr uint32_t kLayoutDecodeNz = 2U;
constexpr uint32_t kLayoutResidentNk = 3U;
// Explicit PLE key-only variant. The FP16 weight layout is still resident NK.
constexpr uint32_t kLayoutPleKeyNk = 4U;

bool ValidLastLiveRow(const gert::Shape* lastLiveRow)
{
    if (lastLiveRow == nullptr) {
        return false;
    }
    return (lastLiveRow->GetDimNum() == 0) || (*lastLiveRow == gert::Shape({1}));
}

bool PlanMatmul(const gert::Shape& a, const gert::Shape& b, const gert::Shape* lastLiveRow, int64_t layoutAttr,
                Fp16MatmulNzPrefillTiling& out)
{
    if ((a.GetDimNum() != 2) || !ValidLastLiveRow(lastLiveRow)) {
        return false;
    }
    const int64_t m = a.GetDim(0);
    const int64_t k = a.GetDim(1);
    if ((m < kMinRows) || (m > kMaxRows) || ((m % kMinRows) != 0)) {
        return false;
    }
    if ((layoutAttr < 0) || (layoutAttr > static_cast<int64_t>(kLayoutPleKeyNk))) {
        return false;
    }
    const uint32_t layout = static_cast<uint32_t>(layoutAttr);

    if (layout == kLayoutDecodeNz) {
        if ((k < 512) || (k > kMaxResidentK) || ((k % 512) != 0)) {
            return false;
        }
        int64_t n = 0;
        if (b.GetDimNum() == 4) {
            if ((b.GetDim(0) != 32) || (b.GetDim(2) != (k / 32)) || (b.GetDim(3) != 16)) {
                return false;
            }
            n = b.GetDim(1) * 16;
        } else if (b.GetDimNum() == 2) {
            if (b.GetDim(0) != k) {
                return false;
            }
            n = b.GetDim(1);
        } else {
            return false;
        }
        if ((n < 128) || (n > kMaxDim) || ((n % 128) != 0)) {
            return false;
        }
        out = {static_cast<uint32_t>(m), static_cast<uint32_t>(k), static_cast<uint32_t>(n), layout};
        return true;
    }

    if (b.GetDimNum() != 2) {
        return false;
    }

    if (layout == kLayoutPleKeyNk && ((k != 2048) || (b.GetDim(0) != 8192))) {
        return false;
    }
    if (layout == kLayoutResidentNk || layout == kLayoutPleKeyNk) {
        const int64_t n = b.GetDim(0);
        if ((b.GetDim(1) != k) || (k < 256) || (k > kMaxResidentK) || ((k % 128) != 0) || (n < 128) || (n > kMaxDim) ||
            ((n % 128) != 0)) {
            return false;
        }
        out = {static_cast<uint32_t>(m), static_cast<uint32_t>(k), static_cast<uint32_t>(n), layout};
        return true;
    }

    const bool transposed = (layout == kLayoutNdNk);
    const int64_t bK = transposed ? b.GetDim(1) : b.GetDim(0);
    const int64_t n = transposed ? b.GetDim(0) : b.GetDim(1);
    const bool validN = (n == 16) || ((n >= 64) && (n <= kMaxDim) && ((n % 64) == 0));
    if ((bK != k) || (k < 128) || (k > kMaxDim) || ((k % 128) != 0) || !validN) {
        return false;
    }
    out = {static_cast<uint32_t>(m), static_cast<uint32_t>(k), static_cast<uint32_t>(n), layout};
    return true;
}

int64_t ReadLayoutAttr(const gert::RuntimeAttrs* attrs)
{
    if (attrs == nullptr) {
        return static_cast<int64_t>(kLayoutDecodeNz);
    }
    const auto* val = attrs->GetInt(0);
    return (val != nullptr) ? *val : static_cast<int64_t>(kLayoutDecodeNz);
}

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("Fp16MatmulNzPrefillLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto* x1 = context->GetInputShape(0);
    const auto* x2 = context->GetInputShape(1);
    const auto* lastLiveRow = context->GetInputShape(2);
    auto* y = context->GetOutputShape(0);
    Fp16MatmulNzPrefillTiling plan{};
    if ((x1 == nullptr) || (x2 == nullptr) || (y == nullptr) ||
        !PlanMatmul(*x1, *x2, lastLiveRow, ReadLayoutAttr(context->GetAttrs()), plan)) {
        OP_LOGE(context, "invalid input shapes");
        return ge::GRAPH_FAILED;
    }
    *y = gert::Shape({plan.m, plan.n});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("Fp16MatmulNzPrefillLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if ((context->GetInputDataType(0) != ge::DT_FLOAT16) || (context->GetInputDataType(1) != ge::DT_FLOAT16) ||
        (context->GetInputDataType(2) != ge::DT_INT32)) {
        OP_LOGE(context, "invalid input dtypes");
        return ge::GRAPH_FAILED;
    }
    if (context->SetOutputDataType(0, ge::DT_FLOAT16) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetOutputDataType failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tile(gert::TilingContext* context)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(context, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    const auto* x1 = context->GetInputShape(0);
    const auto* x2 = context->GetInputShape(1);
    const auto* lastLiveRow = context->GetInputShape(2);
    auto* plan = context->GetTilingData<Fp16MatmulNzPrefillTiling>();
    if ((x1 == nullptr) || (x2 == nullptr) || (lastLiveRow == nullptr) || (plan == nullptr)) {
        OP_LOGE(context, "input shape or tiling data is nullptr");
        return ge::GRAPH_FAILED;
    }
    *plan = {};
    if (!PlanMatmul(x1->GetStorageShape(), x2->GetStorageShape(), &lastLiveRow->GetStorageShape(),
                    ReadLayoutAttr(context->GetAttrs()), *plan)) {
        OP_LOGE(context, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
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
class Fp16MatmulNzPrefillLocalLM : public OpDef {
public:
    explicit Fp16MatmulNzPrefillLocalLM(const char* name) : OpDef(name)
    {
        Input("x1").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("x2").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("last_live_row").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Attr("weight_layout").AttrType(OPTIONAL).Int(static_cast<int64_t>(kLayoutDecodeNz));
        SetInferShape(InferShape).SetInferDataType(InferDataType);
        AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(Fp16MatmulNzPrefillLocalLM);
} // namespace ops
