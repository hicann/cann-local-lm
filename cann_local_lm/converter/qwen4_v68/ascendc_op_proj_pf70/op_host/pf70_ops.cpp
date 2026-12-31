#include "pf70_ops_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
static ge::graphStatus Pf70TilingFunc(gert::TilingContext* context)
{
    Pf70EmptyTilingData tiling;
    tiling.set_reserved(0);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetTilingKey(0);
    context->SetBlockDim(1);
    size_t* ws = context->GetWorkspaceSizes(1);
    ws[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
template <int64_t OUT_BYTES>
static ge::graphStatus Pf70InferShape(gert::InferShapeContext* context)
{
    gert::Shape* y = context->GetOutputShape(0);
    y->SetDimNum(2);
    y->SetDim(0, 1);
    y->SetDim(1, OUT_BYTES);
    return GRAPH_SUCCESS;
}
static ge::graphStatus Pf70InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_UINT8);
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {

class Pf70HcAp : public OpDef {
public:
    explicit Pf70HcAp(const char* name) : OpDef(name)
    {
        this->Input("cmd")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("bank")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("bank3")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("pd_state_gm")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("pf70_work_gm")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("result")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(ge::Pf70InferShape<448>).SetInferDataType(ge::Pf70InferDataType);
        this->AICore().SetTiling(optiling::Pf70TilingFunc);
        this->AICore().AddConfig("kirinx90");
    }
};
OP_ADD(Pf70HcAp);

class Pf70GdnAo : public OpDef {
public:
    explicit Pf70GdnAo(const char* name) : OpDef(name)
    {
        this->Input("cmd")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("bank")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("pd_state_gm")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("pf70_work_gm")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("result")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(ge::Pf70InferShape<512>).SetInferDataType(ge::Pf70InferDataType);
        this->AICore().SetTiling(optiling::Pf70TilingFunc);
        this->AICore().AddConfig("kirinx90");
    }
};
OP_ADD(Pf70GdnAo);

class Pf70QsaAo : public OpDef {
public:
    explicit Pf70QsaAo(const char* name) : OpDef(name)
    {
        this->Input("cmd")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("bank")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("pd_state_gm")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("pf70_work_gm")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("result")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(ge::Pf70InferShape<512>).SetInferDataType(ge::Pf70InferDataType);
        this->AICore().SetTiling(optiling::Pf70TilingFunc);
        this->AICore().AddConfig("kirinx90");
    }
};
OP_ADD(Pf70QsaAo);

class Pf70FfnMoe : public OpDef {
public:
    explicit Pf70FfnMoe(const char* name) : OpDef(name)
    {
        this->Input("cmd")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("bank")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("pf70_work_gm")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("result")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(ge::Pf70InferShape<384>).SetInferDataType(ge::Pf70InferDataType);
        this->AICore().SetTiling(optiling::Pf70TilingFunc);
        this->AICore().AddConfig("kirinx90");
    }
};
OP_ADD(Pf70FfnMoe);

class Pf70Df2Ctx : public OpDef {
public:
    explicit Pf70Df2Ctx(const char* name) : OpDef(name)
    {
        this->Input("cmd")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("bank")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("aux")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("df2_state_gm")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("pf70_work_gm")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("result")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(ge::Pf70InferShape<384>).SetInferDataType(ge::Pf70InferDataType);
        this->AICore().SetTiling(optiling::Pf70TilingFunc);
        this->AICore().AddConfig("kirinx90");
    }
};
OP_ADD(Pf70Df2Ctx);

class Pf70OuthcLm : public OpDef {
public:
    explicit Pf70OuthcLm(const char* name) : OpDef(name)
    {
        this->Input("cmd")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("bank")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("pd_state_gm")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("pf70_work_gm")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("result")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(ge::Pf70InferShape<384>).SetInferDataType(ge::Pf70InferDataType);
        this->AICore().SetTiling(optiling::Pf70TilingFunc);
        this->AICore().AddConfig("kirinx90");
    }
};
OP_ADD(Pf70OuthcLm);

} // namespace ops
