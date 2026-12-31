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
#include "tiling/tiling_api.h"
#include "../op_kernel/qwen4_lm_head_fp16_contract.h"

namespace {
using namespace qwen4_lm_head_fp16;

struct LmHeadAttrs {
    bool greedyArgmax = false;
    bool compactIdx = false;
    bool hasStaticRange = false;
    uint32_t prefixEnd = 0U;
    uint32_t midStart = 0U;
    uint32_t midEnd = 0U;
    uint32_t tailStart = 0U;
};

bool ParseAttrs(const gert::RuntimeAttrs* attrs, int64_t vocab, LmHeadAttrs& out)
{
    out = {};
    if (attrs == nullptr) {
        return true;
    }
    const auto* greedyPtr = attrs->GetInt(0);
    if (greedyPtr != nullptr) {
        if (*greedyPtr != 0 && *greedyPtr != 1) {
            return false;
        }
        out.greedyArgmax = (*greedyPtr != 0);
    }
    const auto* compactPtr = attrs->GetInt(3);
    if (compactPtr != nullptr) {
        if (*compactPtr != 0 && *compactPtr != 1) {
            return false;
        }
        out.compactIdx = (*compactPtr != 0);
    }
    const auto* prefixPtr = attrs->GetInt(1);
    const auto* tailPtr = attrs->GetInt(2);
    const auto* midStartPtr = attrs->GetInt(4);
    const auto* midEndPtr = attrs->GetInt(5);
    const int64_t prefix = (prefixPtr != nullptr) ? *prefixPtr : 0;
    const int64_t tail = (tailPtr != nullptr) ? *tailPtr : 0;
    const int64_t midStart = (midStartPtr != nullptr) ? *midStartPtr : 0;
    const int64_t midEnd = (midEndPtr != nullptr) ? *midEndPtr : 0;
    if (prefix == 0 && midStart == 0 && midEnd == 0 && tail == 0) {
        return true;
    }
    const int64_t tile = static_cast<int64_t>(kNTile);
    if (prefix < 0 || midStart < 0 || midEnd < 0 || tail < 0 || tail > vocab || (prefix % tile != 0) ||
        (midStart % tile != 0) || (midEnd % tile != 0) || (tail % tile != 0)) {
        return false;
    }
    if (midStart == 0 && midEnd == 0) {
        if (prefix >= tail || (prefix == 0 && tail == vocab)) {
            return false;
        }
    } else if (!(prefix <= midStart && midStart < midEnd && midEnd <= tail)) {
        return false;
    }
    out.hasStaticRange = true;
    out.prefixEnd = static_cast<uint32_t>(prefix);
    out.midStart = static_cast<uint32_t>(midStart);
    out.midEnd = static_cast<uint32_t>(midEnd);
    out.tailStart = static_cast<uint32_t>(tail);
    return true;
}

bool ValidOptionalVocabRange(const gert::Shape* rangeShape)
{
    if (rangeShape == nullptr) {
        return true;
    }
    return *rangeShape == gert::Shape({2});
}

bool ValidInputs(const gert::Shape* x, const gert::Shape* w, const gert::Shape* rangeShape)
{
    if (!x || !w || x->GetDimNum() != 2 || w->GetDimNum() != 2 || !ValidOptionalVocabRange(rangeShape)) {
        return false;
    }
    const auto rows = x->GetDim(0);
    const auto hidden = x->GetDim(1);
    const auto vocab = w->GetDim(1);
    return rows >= 1 && rows <= kMaxRows && (hidden == kHidden || hidden == kMaxHidden) && w->GetDim(0) == hidden &&
           vocab >= kNTile && vocab <= kVocab && (vocab % kNTile == 0);
}

int64_t StaticOutCols(int64_t vocab, const LmHeadAttrs& attrs)
{
    if (!attrs.hasStaticRange) {
        return vocab;
    }
    return static_cast<int64_t>(attrs.prefixEnd) +
           (static_cast<int64_t>(attrs.midEnd) - static_cast<int64_t>(attrs.midStart)) +
           (vocab - static_cast<int64_t>(attrs.tailStart));
}

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("LmHeadFp16LocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto* x = context->GetInputShape(0);
    const auto* w = context->GetInputShape(1);
    const auto* rangeShape = context->GetOptionalInputShape(2);
    auto* y = context->GetOutputShape(0);
    if (!y || !ValidInputs(x, w, rangeShape)) {
        OP_LOGE(context, "invalid input shape");
        return ge::GRAPH_FAILED;
    }
    LmHeadAttrs attrs{};
    if (!ParseAttrs(context->GetAttrs(), w->GetDim(1), attrs)) {
        OP_LOGE(context, "invalid attributes");
        return ge::GRAPH_FAILED;
    }
    if (!attrs.greedyArgmax && rangeShape != nullptr) {
        OP_LOGE(context, "runtime vocab_range requires greedy_argmax=1");
        return ge::GRAPH_FAILED;
    }
    if (attrs.greedyArgmax) {
        *y = gert::Shape({x->GetDim(0)});
    } else {
        *y = gert::Shape({x->GetDim(0), StaticOutCols(w->GetDim(1), attrs)});
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("LmHeadFp16LocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (context->GetInputDataType(0) != ge::DT_FLOAT16 || context->GetInputDataType(1) != ge::DT_FLOAT16) {
        OP_LOGE(context, "expected DT_FLOAT16 inputs");
        return ge::GRAPH_FAILED;
    }
    const auto rangeDtype = context->GetOptionalInputDataType(2);
    if (rangeDtype != ge::DT_UNDEFINED && rangeDtype != ge::DT_INT32) {
        OP_LOGE(context, "expected DT_INT32 optional vocab_range");
        return ge::GRAPH_FAILED;
    }
    const auto* attrs = context->GetAttrs();
    const auto* greedyPtr = (attrs != nullptr) ? attrs->GetInt(0) : nullptr;
    if (greedyPtr != nullptr && *greedyPtr != 0 && *greedyPtr != 1) {
        OP_LOGE(context, "invalid greedy_argmax attribute");
        return ge::GRAPH_FAILED;
    }
    const ge::DataType outDtype = (greedyPtr != nullptr && *greedyPtr != 0) ? ge::DT_INT32 : ge::DT_FLOAT16;
    if (context->SetOutputDataType(0, outDtype) != ge::GRAPH_SUCCESS) {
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
    const auto* rangeShape = context->GetOptionalInputShape(2);
    const auto* yDesc = context->GetOutputDesc(0);
    auto* spec = context->GetTilingData<Qwen4LmHeadFp16Tiling>();
    const gert::Shape* rangeStorage = (rangeShape != nullptr) ? &rangeShape->GetStorageShape() : nullptr;
    if (!x || !w || !yDesc || !spec || !ValidInputs(&x->GetStorageShape(), &w->GetStorageShape(), rangeStorage)) {
        OP_LOGE(context, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    const int64_t vocab = w->GetStorageShape().GetDim(1);
    LmHeadAttrs attrs{};
    if (!ParseAttrs(context->GetAttrs(), vocab, attrs)) {
        OP_LOGE(context, "invalid attributes");
        return ge::GRAPH_FAILED;
    }
    if (!attrs.greedyArgmax && rangeStorage != nullptr) {
        OP_LOGE(context, "runtime vocab_range requires greedy_argmax=1");
        return ge::GRAPH_FAILED;
    }
    const ge::DataType expectedOut = attrs.greedyArgmax ? ge::DT_INT32 : ge::DT_FLOAT16;
    if (yDesc->GetDataType() != expectedOut) {
        OP_LOGE(context, "output dtype mismatch");
        return ge::GRAPH_FAILED;
    }
    *spec = {};
    spec->rows = static_cast<uint32_t>(x->GetStorageShape().GetDim(0));
    spec->vocab = static_cast<uint32_t>(vocab);
    spec->hidden = static_cast<uint32_t>(x->GetStorageShape().GetDim(1));
    spec->greedyArgmax = attrs.greedyArgmax ? 1U : 0U;
    spec->prefixEnd = attrs.prefixEnd;
    spec->midStart = attrs.midStart;
    spec->midEnd = attrs.midEnd;
    spec->tailStart = attrs.tailStart;
    spec->hasVocabRange = (rangeStorage != nullptr) ? 1U : 0U;
    spec->compactIdx = attrs.compactIdx ? 1U : 0U;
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
class LmHeadFp16LocalLM : public OpDef {
public:
    explicit LmHeadFp16LocalLM(const char* name);
};

LmHeadFp16LocalLM::LmHeadFp16LocalLM(const char* name) : OpDef(name)
{
    Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16, ge::DT_FLOAT16}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
    Input("weight")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND, ge::FORMAT_ND});
    Input("vocab_range")
        .ParamType(OPTIONAL)
        .DataType({ge::DT_INT32, ge::DT_INT32})
        .Format({ge::FORMAT_ND, ge::FORMAT_ND});
    Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16, ge::DT_INT32}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
    Attr("greedy_argmax").AttrType(OPTIONAL).Int(0);
    Attr("prefix_end").AttrType(OPTIONAL).Int(0);
    Attr("tail_start").AttrType(OPTIONAL).Int(0);
    Attr("compact_idx").AttrType(OPTIONAL).Int(0);
    Attr("mid_start").AttrType(OPTIONAL).Int(0);
    Attr("mid_end").AttrType(OPTIONAL).Int(0);
    SetInferShape(InferShape).SetInferDataType(InferDataType);
    AICore().SetTiling(TilingFunc).AddConfig("kirinx90");
}
OP_ADD(LmHeadFp16LocalLM);
} // namespace ops
