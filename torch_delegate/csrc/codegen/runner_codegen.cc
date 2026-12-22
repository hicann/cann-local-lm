/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "codegen/runner_codegen.h"

#include <algorithm>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "codegen/code_writer.h"
#include "codegen/emitter.h"
#include "codegen/emitter_factory.h"
#include "common/logging/logging.h"

namespace td {
namespace {

const char *kAtenHelperBlock = R"CPP(
  // 不支持的 dtype 必须报错：静默回退 FLOAT 会因字节宽度不匹配造成内存损坏。
  at::ScalarType ToAtenScalarType(ge::DataType dtype) {
    switch (dtype) {
      case ge::DT_FLOAT:
        return at::kFloat;
      case ge::DT_FLOAT16:
        return at::kHalf;
      case ge::DT_BF16:
        return at::kBFloat16;
      case ge::DT_DOUBLE:
        return at::kDouble;
      case ge::DT_INT64:
        return at::kLong;
      case ge::DT_INT32:
        return at::kInt;
      case ge::DT_INT16:
        return at::kShort;
      case ge::DT_INT8:
        return at::kChar;
      case ge::DT_UINT8:
        return at::kByte;
      case ge::DT_UINT16:
        return at::kUInt16;
      case ge::DT_BOOL:
        return at::kBool;
      default:
        throw std::runtime_error("unsupported ge::DataType for host copy");
    }
  }

  ge::DataType ToGeDataType(at::ScalarType dtype) {
    switch (dtype) {
      case at::kFloat:
        return ge::DT_FLOAT;
      case at::kHalf:
        return ge::DT_FLOAT16;
      case at::kBFloat16:
        return ge::DT_BF16;
      case at::kDouble:
        return ge::DT_DOUBLE;
      case at::kLong:
        return ge::DT_INT64;
      case at::kInt:
        return ge::DT_INT32;
      case at::kShort:
        return ge::DT_INT16;
      case at::kChar:
        return ge::DT_INT8;
      case at::kByte:
        return ge::DT_UINT8;
      case at::kUInt16:
        return ge::DT_UINT16;
      case at::kBool:
        return ge::DT_BOOL;
      default:
        throw std::runtime_error("unsupported at::ScalarType for device copy");
    }
  }
)CPP";

const char *kPoolBlock = R"CPP(
  struct DeviceBufferPool {
    std::vector<void *> owned;
    std::unordered_set<const void *> owned_set;

    void *Malloc(size_t bytes) {
      void *ptr = nullptr;
      if (bytes == 0) {
        bytes = 1;
      }
      if (aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return nullptr;
      }
      owned.push_back(ptr);
      owned_set.insert(ptr);
      return ptr;
    }

    void FreeAll() {
      for (void *ptr : owned) {
        (void)aclrtFree(ptr);
      }
      owned.clear();
      owned_set.clear();
    }

    // 地址是否由本池分配：上一轮输出在本轮 Run 开头被回收，不能再作为输入传入。
    bool Owns(const void *ptr) const {
      return owned_set.count(ptr) > 0;
    }

    gert::Tensor NewOutput(void *addr, size_t bytes, ge::DataType dtype, const std::vector<int64_t> &shape) {
      gert::StorageShape storage;
      for (const int64_t dim : shape) {
        storage.MutableOriginShape().AppendDim(dim);
        storage.MutableStorageShape().AppendDim(dim);
      }
      gert::Tensor out;
      out.GetShape() = storage;
      out.SetDataType(dtype);
      out.MutableFormat() = gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, {});
      // ACL 返回的输出 buffer 大小可能含对齐补齐；对外的 gert::Tensor 以 shape/dtype 的逻辑字节数为准，
      // 后续 D2H 按该大小拷贝，避免写越界。buffer 小于逻辑字节数说明 shape 与实际输出不符，截断会静默丢数据。
      const size_t logical = static_cast<size_t>(out.GetShapeSize()) * ElementSize(dtype);
      if (bytes < logical) {
        throw std::runtime_error("output buffer is smaller than its shape");
      }
      gert::TensorData data(addr, nullptr, logical, gert::kOnDeviceHbm);
      out.SetData(std::move(data));
      return out;
    }
    APROXY_D2H_H2D
  };

  // aclmdlDataset 的 RAII 守卫：异步执行完成（同步 stream）之后才释放 dataset 与 dataBuffer。
  struct DatasetGuard {
    aclmdlDataset *dataset = nullptr;
    std::vector<aclDataBuffer *> buffers;

    ~DatasetGuard() {
      for (aclDataBuffer *buffer : buffers) {
        (void)aclDestroyDataBuffer(buffer);
      }
      if (dataset != nullptr) {
        (void)aclmdlDestroyDataset(dataset);
      }
    }
  };

  bool DatasetAdd(DatasetGuard &guard, void *addr, size_t size) {
    if (guard.dataset == nullptr) {
      guard.dataset = aclmdlCreateDataset();
      if (guard.dataset == nullptr) {
        return false;
      }
    }
    aclDataBuffer *buffer = aclCreateDataBuffer(addr, size);
    if (buffer == nullptr) {
      return false;
    }
    if (aclmdlAddDatasetBuffer(guard.dataset, buffer) != ACL_SUCCESS) {
      (void)aclDestroyDataBuffer(buffer);
      return false;
    }
    guard.buffers.push_back(buffer);
    return true;
  }
)CPP";

const char *kD2HBlock = R"CPP(
  // D2H 是同步拷贝：调用方可能在 stream 上异步产出该张量，拷贝前必须先同步 stream。
  // host 侧输出内存由 at::Tensor 持有，按逻辑字节数拷贝，避免把 ACL 返回的对齐补齐字节写越界。
  at::Tensor D2H(const gert::Tensor &tensor, aclrtStream stream) {
    const size_t ndim = tensor.GetShape().GetOriginShape().GetDimNum();
    std::vector<int64_t> shape;
    shape.reserve(ndim);
    for (size_t i = 0; i < ndim; ++i) {
      shape.push_back(tensor.GetShape().GetOriginShape().GetDim(i));
    }
    at::Tensor host = at::empty(shape, at::TensorOptions().dtype(ToAtenScalarType(tensor.GetDataType())));
    const size_t bytes = static_cast<size_t>(host.numel()) * host.element_size();
    if (tensor.GetSize() < bytes) {
      Report("transfer:d2h:size", 2);
      throw std::runtime_error("device tensor is smaller than its shape");
    }
    if (bytes == 0) {
      return host;
    }
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS ||
        aclrtMemcpy(host.data_ptr(), bytes, tensor.GetAddr(), bytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
      Report("transfer:d2h", 3);
      throw std::runtime_error("aclrtMemcpy device-to-host failed");
    }
    return host;
  }

  gert::Tensor H2D(const at::Tensor &tensor) {
    // 底层 gert::Tensor / OM1 只接受连续 ND 布局：transpose / slice / expand 等视图必须先连续化。
    const at::Tensor contiguous = tensor.contiguous();
    const size_t bytes = static_cast<size_t>(contiguous.nbytes());
    void *device = Malloc(bytes);
    if (device == nullptr) {
      Report("transfer:h2d:malloc", 3);
      throw std::runtime_error("aclrtMalloc failed");
    }
    if (bytes > 0 && aclrtMemcpy(device, bytes, contiguous.data_ptr(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
      Report("transfer:h2d", 3);
      throw std::runtime_error("aclrtMemcpy host-to-device failed");
    }
    std::vector<int64_t> shape(contiguous.sizes().begin(), contiguous.sizes().end());
    return NewOutput(device, bytes, ToGeDataType(contiguous.scalar_type()), shape);
  }
)CPP";

std::string BuildPrelude(const std::string &build_id, const CompileOptions &opts, const PartitionedGraph &graph,
                         bool has_cpu) {
  CodeWriter writer;
  writer.Raw("// AUTO-GENERATED by TorchDelegate HeteroCodegen - build_id=" + build_id + "\n");
  writer.Raw("// backend=" + opts.backend + " model_format=" + opts.model_format +
             " units=" + std::to_string(graph.units.size()) + "\n");
  writer.Raw(
      "#include <algorithm>\n#include <cstddef>\n#include <cstdint>\n#include <cstdio>\n#include <memory>\n"
      "#include <mutex>\n#include <stdexcept>\n#include <string>\n#include <unordered_set>\n#include <vector>\n\n");
  // runner.so 只依赖 ACL runtime 与 GE 的基础类型头（无 libgraph / libtorch 符号依赖），部署侧最小化。
  writer.Raw("#include <acl/acl_rt.h>\n#include <acl/acl_mdl.h>\n#include <graph/types.h>\n");
  writer.Raw("#include <exe_graph/runtime/tensor.h>\n#include \"torch_delegate/td_runner_api.h\"\n");
  if (has_cpu) {
    writer.Raw("#include <ATen/ATen.h>\n");
  }
  writer.Raw("\nnamespace {\n");

  writer.Raw("int32_t Report(const char *where, int32_t code) {\n");
  writer.Raw("  std::fprintf(stderr, \"[td_runner] %s failed, code=%d\\n\", where, code);\n");
  writer.Raw("  return code;\n}\n\n");
  // ge::DataType 的元素字节数（与 GetSizeInBytes 一致；内联实现，避免 runner.so 依赖 libgraph 符号）。
  writer.Raw("size_t ElementSize(ge::DataType dtype) {\n");
  writer.Raw("  switch (dtype) {\n");
  writer.Raw("    case ge::DT_DOUBLE:\n    case ge::DT_INT64:\n    case ge::DT_UINT64:\n      return 8U;\n");
  writer.Raw("    case ge::DT_FLOAT:\n    case ge::DT_INT32:\n    case ge::DT_UINT32:\n      return 4U;\n");
  writer.Raw(
      "    case ge::DT_FLOAT16:\n    case ge::DT_BF16:\n    case ge::DT_INT16:\n    case ge::DT_UINT16:\n"
      "      return 2U;\n");
  writer.Raw("    case ge::DT_INT8:\n    case ge::DT_UINT8:\n    case ge::DT_BOOL:\n      return 1U;\n");
  writer.Raw("    default:\n      throw std::runtime_error(\"unsupported dtype for output tensor\");\n  }\n}\n\n");
  // gert::Tensor 不可拷贝（TensorData 删除了拷贝语义）：输入/输出张量以共享 TensorData 的视图传递，零拷贝。
  writer.Raw("gert::Tensor ShareView(const gert::Tensor &src) {\n");
  writer.Raw("  gert::Tensor dst;\n");
  writer.Raw("  dst.GetShape() = src.GetShape();\n");
  writer.Raw("  dst.SetDataType(src.GetDataType());\n");
  writer.Raw("  dst.MutableFormat() = src.GetFormat();\n");
  writer.Raw("  dst.MutableTensorData().ShareFrom(src.GetTensorData());\n");
  writer.Raw("  return dst;\n}\n\n");

  if (has_cpu) {
    writer.Raw(kAtenHelperBlock);
  }

  std::string pool = kPoolBlock;
  const std::string marker = "APROXY_D2H_H2D";
  const size_t pos = pool.find(marker);
  if (pos != std::string::npos) {
    pool.replace(pos, marker.size(), has_cpu ? kD2HBlock : "");
  }
  writer.Raw(pool);

  // 每个模型实例一份上下文（堆分配、由句柄持有）：支持同一 runner.so 的多实例；
  // 创建中途失败时由 unique_ptr 析构回滚已加载的 OM / desc；Run 用实例级互斥锁串行化。
  writer.Raw("\nstruct ModelSlot { uint32_t mid = 0; aclmdlDesc *desc = nullptr; bool loaded = false; };\n");
  writer.Raw("struct ModelContext {\n");
  writer.Raw("  std::vector<ModelSlot> slots;\n");
  writer.Raw("  DeviceBufferPool pool;\n");
  writer.Raw("  std::mutex run_mutex;\n");
  writer.Raw("  aclrtContext context = nullptr;  // Create 时捕获的 ACL context，Run / Destroy 在该 context 下执行\n");
  writer.Raw("  explicit ModelContext(size_t slot_count) : slots(slot_count) {}\n");
  writer.Raw("  ~ModelContext() {\n");
  writer.Raw("    pool.FreeAll();\n");
  writer.Raw("    for (ModelSlot &slot : slots) {\n");
  writer.Raw("      if (slot.desc != nullptr) {\n");
  writer.Raw("        (void)aclmdlDestroyDesc(slot.desc);\n");
  writer.Raw("        slot.desc = nullptr;\n");
  writer.Raw("      }\n");
  writer.Raw("      if (slot.loaded) {\n");
  writer.Raw("        (void)aclmdlUnload(slot.mid);\n");
  writer.Raw("        slot.loaded = false;\n");
  writer.Raw("      }\n");
  writer.Raw("    }\n");
  writer.Raw("  }\n");
  writer.Raw("};\n");
  // ACL 的"当前 context"是线程本地的：Create 在调用线程捕获，Run / Destroy 显式切回该 context 再执行，
  // 否则跨线程 / 多卡调用会因 context 错配而失败。作用域结束时恢复线程原先的 context。
  writer.Raw("\nstruct ContextScope {\n");
  writer.Raw("  aclrtContext previous = nullptr;\n");
  writer.Raw("  aclrtContext target = nullptr;\n");
  writer.Raw("  bool Enter(ModelContext *ctx) {\n");
  writer.Raw("    target = ctx->context;\n");
  writer.Raw(
      "    (void)aclrtGetCurrentContext(&previous);  // 线程可能没有 context：previous 保持为空，退出时无需恢复\n");
  writer.Raw("    return previous == target || aclrtSetCurrentContext(target) == ACL_SUCCESS;\n");
  writer.Raw("  }\n");
  writer.Raw("  ~ContextScope() {\n");
  writer.Raw("    if (previous != nullptr && previous != target) {\n");
  writer.Raw("      (void)aclrtSetCurrentContext(previous);\n");
  writer.Raw("    }\n");
  writer.Raw("  }\n");
  writer.Raw("};\n");
  // Run 失败（含传输 / 流同步抛异常或返回失败）时回收本轮设备内存；成功返回前置位 committed 以保留输出。
  // 析构发生在 run_mutex 释放之前，回收不会与并发的下一次 Run 交错。
  writer.Raw("\nstruct PoolGuard {\n");
  writer.Raw("  DeviceBufferPool *pool = nullptr;\n");
  writer.Raw("  bool committed = false;\n");
  writer.Raw("  ~PoolGuard() {\n");
  writer.Raw("    if (!committed && pool != nullptr) {\n");
  writer.Raw("      pool->FreeAll();\n");
  writer.Raw("    }\n");
  writer.Raw("  }\n");
  writer.Raw("};\n");
  writer.Raw("}  // namespace\n\n");
  return writer.Str();
}

}  // namespace

RunnerCodegen::RunnerCodegen(const CompileOptions &opts) : opts_(opts) {}

Status RunnerCodegen::Emit(const PartitionedGraph &graph, const ParsedModel &model, const std::string &build_id,
                           std::string &out_cpp) const {
  const bool has_cpu = HasCpuSegment(graph);
  std::vector<size_t> npu_units;
  for (const ExecutionUnit &unit : graph.units) {
    if (unit.kind == ExecutionUnit::Kind::kNpuSubgraph) {
      npu_units.push_back(unit.index);
    }
  }
  const bool has_npu = !npu_units.empty();
  const std::string input_count = std::to_string(graph.graph_input_names.size());
  const std::string output_count = std::to_string(graph.graph_output_names.size());

  CodeWriter writer;
  writer.Raw(BuildPrelude(build_id, opts_, graph, has_cpu));
  writer.Line("extern \"C\" {");
  writer.Raw("\n");
  // runner 内嵌 build_id：LoadEpair 据此校验 runner.so 与 manifest 的产物一致性。
  writer.Line("const char *TdAotBuildId() { return \"" + build_id + "\"; }");
  writer.Raw("\n");

  writer.Line(
      "int32_t TdAotModelCreate(const TdAotModelCreateConfig *config, void **handle, "
      "TdAotModelInfo *info) {");
  writer.Indent();
  writer.Line("try {");
  writer.Indent();
  writer.Line("if (config == nullptr || handle == nullptr || info == nullptr) { return Report(\"create:args\", 2); }");
  writer.Line(
      "if (config->struct_size < offsetof(TdAotModelCreateConfig, artifact_dir) + sizeof(const char *) || "
      "config->artifact_dir == nullptr) { return Report(\"create:config\", 2); }");
  writer.Line("if (*handle != nullptr) { return Report(\"create:handle\", 2); }");
  writer.Line(
      "if (info->struct_size < offsetof(TdAotModelInfo, model_format) + sizeof(const char *)) { return "
      "Report(\"create:info\", 2); }");
  writer.Line("std::unique_ptr<ModelContext> ctx(new ModelContext(" + std::to_string(npu_units.size()) + "));");
  // 宿主（如 torch_npu）须先 aclrtSetDevice / aclrtCreateContext：没有当前 context 时 OM 无法加载，直接报错。
  writer.Line(
      "if (aclrtGetCurrentContext(&ctx->context) != ACL_SUCCESS || ctx->context == nullptr) { return "
      "Report(\"create:context\", 3); }");
  if (has_npu) {
    writer.Line("const std::string art(config->artifact_dir);");
    for (size_t i = 0; i < npu_units.size(); ++i) {
      const std::string idx = std::to_string(npu_units[i]);
      const std::string slot = "ctx->slots[" + std::to_string(i) + "]";
      writer.Line("if (aclmdlLoadFromFile((art + \"/npu/subgraph_" + idx + ".om\").c_str(), &" + slot +
                  ".mid) != ACL_SUCCESS) { return Report(\"create:subgraph_" + idx + "\", 3); }");
      writer.Line(slot + ".loaded = true;");
      writer.Line(slot + ".desc = aclmdlCreateDesc();");
      writer.Line("if (" + slot + ".desc == nullptr) { return Report(\"create:desc_" + idx + "\", 3); }");
      writer.Line("if (aclmdlGetDesc(" + slot + ".desc, " + slot +
                  ".mid) != ACL_SUCCESS) { return "
                  "Report(\"create:get_desc_" +
                  idx + "\", 3); }");
    }
  } else {
    writer.Line("(void)config;");
  }
  writer.Line("info->struct_size = sizeof(*info);");
  writer.Line("info->input_count = " + input_count + ";");
  writer.Line("info->output_count = " + output_count + ";");
  writer.Line("info->backend = \"" + opts_.backend + "\";");
  writer.Line("info->model_format = \"" + opts_.model_format + "\";");
  writer.Line("*handle = ctx.release();");
  writer.Line("return 0;");
  writer.Outdent();
  writer.Line("} catch (...) { return Report(\"create:exception\", 3); }");
  writer.Outdent();
  writer.Line("}");
  writer.Raw("\n");

  writer.Line("int32_t TdAotModelRun(void *handle, const TdAotModelRunConfig *config, TdAotModelRunOutput *) {");
  writer.Indent();
  writer.Line("try {");
  writer.Indent();
  writer.Line("if (handle == nullptr || config == nullptr) { return Report(\"run:args\", 2); }");
  writer.Line("ModelContext *ctx = static_cast<ModelContext *>(handle);");
  writer.Line("std::lock_guard<std::mutex> run_lock(ctx->run_mutex);");
  // 后续所有 ACL 调用（显存分配 / 拷贝 / 下发）都在 Create 捕获的 context 下执行，返回前恢复线程原 context。
  writer.Line("ContextScope context_scope;");
  writer.Line("if (!context_scope.Enter(ctx)) { return Report(\"run:context\", 3); }");
  // struct_size 须覆盖到 stream：Run 会无条件读取 config->stream。
  writer.Line(
      "if (config->struct_size < offsetof(TdAotModelRunConfig, stream) + sizeof(void *)) { return "
      "Report(\"run:config\", 2); }");
  writer.Line("if (config->input_count != " + input_count + " || config->output_count < " + output_count +
              ") { return Report(\"run:io_count\", 2); }");
  writer.Line("if ((config->input_count > 0 && config->inputs == nullptr) || (" + output_count +
              " > 0 && config->outputs == nullptr)) { return Report(\"run:io_null\", 2); }");
  // 参数校验先于回收上一轮输出：输入若指向本池内存（上一轮输出），回收后再读取就是 UAF，直接拒绝。
  for (size_t i = 0; i < graph.graph_input_names.size(); ++i) {
    const std::string n = std::to_string(i);
    writer.Line("const gert::Tensor *in_" + n + " = config->inputs[" + n + "];");
    writer.Line("if (in_" + n + " == nullptr) { return Report(\"run:input_" + n + "\", 2); }");
    writer.Line("if (ctx->pool.Owns(in_" + n + "->GetAddr())) { return Report(\"run:input_alias_" + n + "\", 2); }");
    writer.Line("for (uint64_t d = 0; d < in_" + n + "->GetShape().GetOriginShape().GetDimNum(); ++d) { if (in_" + n +
                "->GetShape().GetOriginShape().GetDim(static_cast<size_t>(d)) < 0) { return Report(\"run:input_dim_" +
                n + "\", 2); } }");
    writer.Line("if (in_" + n + "->GetSize() > 0 && in_" + n +
                "->GetAddr() == nullptr) { return "
                "Report(\"run:input_addr_" +
                n + "\", 2); }");
    // 输入必须是 device 内存，且容量不小于 shape×dtype 的逻辑字节数：不足会在后续拷贝中越界读。
    writer.Line("if (in_" + n + "->GetPlacement() != gert::kOnDeviceHbm) { return Report(\"run:input_placement_" + n +
                "\", 2); }");
    writer.Line("if (in_" + n + "->GetSize() < ElementSize(in_" + n + "->GetDataType()) * static_cast<size_t>(in_" + n +
                "->GetShapeSize())) { return Report(\"run:input_size_" + n + "\", 2); }");
  }
  // ABI 约定：输出内存在下一次 Run 或 Destroy 前有效，因此每次 Run 开头回收上一轮的设备内存。
  writer.Line("ctx->pool.FreeAll();");
  writer.Line("PoolGuard pool_guard;");
  writer.Line("pool_guard.pool = &ctx->pool;");
  writer.Line("aclrtStream stream = static_cast<aclrtStream>(config->stream);");

  RunnerState state;
  state.build_id = build_id;
  state.has_cpu_segment = has_cpu;
  for (size_t i = 0; i < graph.graph_input_names.size(); ++i) {
    const std::string &name = graph.graph_input_names[i];
    const std::string var = TensorVarName(name);
    writer.Line("gert::Tensor " + var + " = ShareView(*config->inputs[" + std::to_string(i) + "]);");
    state.vars[name] = RunnerVar{var, ""};
  }

  size_t next_slot = 0;
  for (const ExecutionUnit &unit : graph.units) {
    const size_t slot_index = next_slot;
    if (unit.kind == ExecutionUnit::Kind::kNpuSubgraph) {
      ++next_slot;
    }
    EmitContext ctx{opts_, model, unit, slot_index};
    std::unique_ptr<IUnitEmitter> emitter;
    Status status = SUCCESS;
    if (unit.kind == ExecutionUnit::Kind::kCpuSegment) {
      status = EmitterFactory::CreateCpu(emitter);
    } else {
      status = EmitterFactory::CreateDevice(opts_, emitter);
    }
    if (status != SUCCESS || emitter == nullptr) {
      TDLOGE("RunnerCodegen: failed to create emitter for unit %zu", unit.index);
      return status == SUCCESS ? UNIMPLEMENTED : status;
    }
    status = emitter->Emit(ctx, writer, state);
    if (status != SUCCESS) {
      TDLOGE("RunnerCodegen: emit failed for unit %zu", unit.index);
      return status;
    }
  }

  for (size_t i = 0; i < graph.graph_output_names.size(); ++i) {
    const std::string &name = graph.graph_output_names[i];
    if (EnsureDevice(model, name, writer, state) != SUCCESS) {
      TDLOGE("RunnerCodegen: graph output %s has no producer", name.c_str());
      return INVALID_PARAM;
    }
    writer.Line("*(config->outputs[" + std::to_string(i) + "]) = ShareView(" + state.vars.at(name).device_var + ");");
  }
  writer.Line("pool_guard.committed = true;");
  writer.Line("return 0;");
  writer.Outdent();
  writer.Line("} catch (...) { return Report(\"run:exception\", 3); }");
  writer.Outdent();
  writer.Line("}");
  writer.Raw("\n");

  writer.Line("int32_t TdAotModelDestroy(void *handle) {");
  writer.Indent();
  writer.Line("try {");
  writer.Indent();
  writer.Line("if (handle == nullptr) { return 0; }");
  writer.Line("ModelContext *ctx = static_cast<ModelContext *>(handle);");
  writer.Line("{ std::lock_guard<std::mutex> run_lock(ctx->run_mutex); }");
  // 析构顺序：释放设备内存 -> 销毁 desc -> 卸载已加载的 OM（未加载的槽位不调用 Unload）；
  // 卸载 OM 必须在 Create 时捕获的 context 下进行。
  writer.Line("ContextScope context_scope;");
  writer.Line("(void)context_scope.Enter(ctx);");
  writer.Line("delete ctx;");
  writer.Line("return 0;");
  writer.Outdent();
  writer.Line("} catch (...) { return Report(\"destroy:exception\", 3); }");
  writer.Outdent();
  writer.Line("}");
  writer.Raw("\n}  // extern \"C\"\n");

  out_cpp = writer.Str();
  return SUCCESS;
}

}  // namespace td
