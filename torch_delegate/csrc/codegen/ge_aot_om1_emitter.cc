/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "codegen/ge_aot_om1_emitter.h"

#include <string>
#include <vector>

#include <acl/acl_mdl.h>

#include "codegen/emitter.h"
#include "common/logging/logging.h"

namespace td {
namespace {

std::string SlotExpr(size_t unit_index) {
  return "ctx->slots[" + std::to_string(unit_index) + "]";
}

}  // namespace

Status GeAotOm1Emitter::Emit(const EmitContext &ctx, CodeWriter &writer, RunnerState &state) {
  const std::string idx = std::to_string(ctx.unit.index);
  const std::string slot = SlotExpr(ctx.slot_index);

  // 输出变量必须在函数作用域声明：后续 unit 与图输出都要引用，不能藏在下面的块作用域里。
  std::vector<std::string> output_vars;
  std::vector<const ParsedTensorMeta *> output_metas;
  for (const std::string &output : ctx.unit.outputs) {
    const ParsedTensorMeta *meta = ctx.model.FindTensorMeta(output);
    if (meta == nullptr) {
      TDLOGE("GeAotOm1Emitter: missing tensor meta for output %s", output.c_str());
      return INVALID_PARAM;
    }
    if (GeDtypeLiteral(meta->dtype).empty()) {
      TDLOGE("GeAotOm1Emitter: unsupported dtype %lld for output %s", static_cast<long long>(meta->dtype),
             output.c_str());
      return UNIMPLEMENTED;
    }
    output_metas.push_back(meta);
    const std::string var = TensorVarName(output);
    writer.Line("gert::Tensor " + var + ";");
    output_vars.push_back(var);
  }

  std::vector<std::string> input_vars;
  for (const std::string &input : ctx.unit.inputs) {
    if (EnsureDevice(ctx.model, input, writer, state) != SUCCESS) {
      TDLOGE("GeAotOm1Emitter: missing device input %s", input.c_str());
      return INVALID_PARAM;
    }
    input_vars.push_back(state.vars.at(input).device_var);
  }

  writer.Line("// ---- unit " + idx + ": NpuSubgraph subgraph_" + idx + " ----");
  writer.Line("{");
  writer.Indent();
  // dataset / dataBuffer 由 RAII 守卫持有：块结束（已同步 stream）时才释放，满足 ACL 异步执行的生命周期要求。
  writer.Line("DatasetGuard in_" + idx + ";");
  for (size_t i = 0; i < input_vars.size(); ++i) {
    // 输入 dataset 复用调用方 / 上游 unit 的 device 地址（零拷贝）；空张量用 1 个元素占位缓冲（ACL 不接受 0 字节
    // buffer）。占位只用于 dataset，不能覆盖图输入变量本身：后续 unit 仍要按原 shape（0 元素）读取它。
    const std::string &var = input_vars[i];
    const std::string view = "in_" + idx + "_" + std::to_string(i);
    writer.Line("gert::Tensor " + view + " = ShareView(" + var + ");");
    writer.Line("if (" + view + ".GetSize() == 0) { " + view + " = ctx->pool.NewOutput(ctx->pool.Malloc(ElementSize(" +
                var + ".GetDataType())), ElementSize(" + var + ".GetDataType()), " + var + ".GetDataType(), {}); }");
    writer.Line("if (!DatasetAdd(in_" + idx + ", " + view + ".GetAddr(), " + view +
                ".GetSize())) { ctx->pool.FreeAll(); return Report(\"run:subgraph_" + idx + ":dataset\", 3); }");
  }

  // 输出 dataset：大小按 aclmdlDesc 查询，内存来自 DeviceBufferPool（分配失败、查询失败均报错）。
  std::vector<std::string> out_addr;
  std::vector<std::string> out_size;
  writer.Line("DatasetGuard out_" + idx + ";");
  for (size_t i = 0; i < ctx.unit.outputs.size(); ++i) {
    const std::string j = std::to_string(i);
    const std::string size = "sz_" + idx + "_" + j;
    writer.Line("const size_t " + size + " = aclmdlGetOutputSizeByIndex(" + slot + ".desc, " + j + ");");
    writer.Line("if (" + size + " == 0) { ctx->pool.FreeAll(); return Report(\"run:subgraph_" + idx + ":output_size_" +
                j + "\", 3); }");
    writer.Line("void *o_" + idx + "_" + j + " = ctx->pool.Malloc(" + size + ");");
    writer.Line("if (o_" + idx + "_" + j + " == nullptr) { ctx->pool.FreeAll(); return Report(\"run:subgraph_" + idx +
                ":malloc_" + j + "\", 3); }");
    writer.Line("if (!DatasetAdd(out_" + idx + ", o_" + idx + "_" + j + ", " + size +
                ")) { ctx->pool.FreeAll(); return Report(\"run:subgraph_" + idx + ":dataset_" + j + "\", 3); }");
    out_addr.push_back("o_" + idx + "_" + j);
    out_size.push_back(size);
  }

  writer.Line("const aclError exec_status_" + idx + " = aclmdlExecuteAsync(" + slot + ".mid, in_" + idx +
              ".dataset, out_" + idx + ".dataset, stream);");
  writer.Line("if (exec_status_" + idx + " != ACL_SUCCESS) { ctx->pool.FreeAll(); return Report(\"run:subgraph_" + idx +
              "\", 3); }");
  // 异步执行：先等 stream 上的任务完成，块结束时的守卫析构才会释放 dataset / dataBuffer。
  EmitStreamSync(writer, static_cast<int>(ctx.unit.index));

  for (size_t i = 0; i < ctx.unit.outputs.size(); ++i) {
    const ParsedTensorMeta *meta = output_metas[i];
    const std::string j = std::to_string(i);
    writer.Line(output_vars[i] + " = ctx->pool.NewOutput(o_" + idx + "_" + j + ", sz_" + idx + "_" + j + ", " +
                GeDtypeLiteral(meta->dtype) + ", std::vector<int64_t>" + ShapeLiteral(meta->sizes) + ");");
    RunnerVar &slot_var = state.vars[ctx.unit.outputs[i]];
    slot_var.device_var = output_vars[i];
    slot_var.host_var.clear();
  }
  writer.Outdent();
  writer.Line("}");
  return SUCCESS;
}

}  // namespace td
