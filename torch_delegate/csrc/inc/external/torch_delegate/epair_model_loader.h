/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include <cstddef>
#include <map>
#include <memory>
#include <vector>

#include <exe_graph/runtime/runtime_tensor.h>
#include <graph/ascend_string.h>
#include <graph/graph.h>

#include "torch_delegate/td_types.h"

namespace td {

using Options = std::map<ge::AscendString, ge::AscendString>;
using Tensors = std::vector<gert::Tensor>;
using DataType = ge::DataType;
using Format = ge::Format;

/// 由应用在构造第一个 Loader 前调用一次。原样传递 GE 全局选项，设备、Context、流由调用方管理。
Status Initialize(const Options &global_options);
/// 等待所有任务完成并释放输出、实例和 Loader 后调用。成功后再清理 ACL。
/// 析构时若仍有未同步的失败加载，本接口先在原 Context 同步设备，再释放保留的会话。
/// 同步失败时不会调用 GEFinalizeV2，请保持原 Context 有效，恢复设备后重试。
Status Finalize();

struct CompiledOutputInfo {
  bool is_static_graph = false;
  std::vector<gert::Shape> output_shapes;
};

/// 模型信息的只读快照，可在 Loader 和实例释放后继续使用。
/// 索引与执行时 Tensor 的顺序一致，从 0 开始。查询失败时不修改出参。
class ModelInfo {
 public:
  ~ModelInfo();
  ModelInfo(const ModelInfo &) = delete;
  ModelInfo &operator=(const ModelInfo &) = delete;

  size_t GetNumInputs() const;
  size_t GetNumOutputs() const;
  /// 返回的名称可在模型快照释放后继续使用。
  Status GetInputName(size_t index, ge::AscendString &name) const;
  Status GetOutputName(size_t index, ge::AscendString &name) const;
  /// 名称由快照持有，调用方不得释放。最后一个快照引用释放后指针失效。
  Status GetInputName(size_t index, const char **name) const;
  Status GetOutputName(size_t index, const char **name) const;
  Status GetInputDataType(size_t index, DataType &dtype) const;
  Status GetOutputDataType(size_t index, DataType &dtype) const;
  /// 模型声明的形状。动态维为 -1，标量为零维。
  Status GetInputShape(size_t index, gert::Shape &shape) const;
  Status GetOutputShape(size_t index, gert::Shape &shape) const;
  /// 供输入预分配使用。无法确定有限上界时返回 FAILED。
  Status GetInputMaxShape(size_t index, gert::Shape &shape) const;

 private:
  friend class EpairModelLoader;
  class Impl;
  explicit ModelInfo(std::unique_ptr<Impl> impl);
  std::unique_ptr<const Impl> impl_;
};

using ModelInfoPtr = std::shared_ptr<const ModelInfo>;

/// 独立的执行实例，可比创建它的 Loader 存活更久。调用方负责同一实例的访问顺序。
/// 首次提交给后端后执行方式固定，即使该次执行失败。仅本地参数校验失败时可切换方式。
/// Release 或最后一个引用释放前须完成异步任务和输出消费。
class ModelInstance {
 public:
  ~ModelInstance();
  ModelInstance(const ModelInstance &) = delete;
  ModelInstance &operator=(const ModelInstance &) = delete;

  /// 同步执行，返回时可读取 Host 输出。符号标量输入必须位于 Host。
  Status RunModel(const Tensors &inputs, Tensors &outputs);
  /// 异步执行。空 outputs 请求运行时分配。复用预分配缓冲区时需恢复容量和两种形状。
  Status RunModelWithStreamAsync(void *stream, const Tensors &inputs, Tensors &outputs);
  /// 卸载当前实例，所有共享此实例的句柄均停止接受推理。不可与该实例的执行并发调用。
  /// 重复调用返回首次释放的状态。移图失败时无法确认资源已回收，析构和后续调用均不再移图。
  /// 若未显式释放，最后一个引用析构时会尝试卸载。
  Status Release();

 private:
  friend class EpairModelLoader;
  class Impl;
  explicit ModelInstance(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

using ModelInstancePtr = std::shared_ptr<ModelInstance>;

/**
 * @brief EP 模型加载器，负责从 .epair 归档文件构建并执行 GE 计算图。
 *
 * EpairModelLoader 封装了 epair 归档解析、GE Graph 构建、编译和执行的完整流程。
 * 该类使用 PIMPL 模式隔离实现细节，确保对外 ABI 稳定。
 *
 * 应用初始化设备和 td::Initialize 后，可以选择单实例或显式实例方式。以下省略状态检查。
 * @code
 *   td::EpairModelLoader loader("/path/to/model.epair");
 *   loader.Compile(options);
 *   td::ModelInstancePtr instance;
 *   loader.CreateInstance({}, stream, instance);
 *   instance->RunModelWithStreamAsync(stream, inputs, outputs);
 *   // 同步流，消费并释放输出。
 *   instance->Release();
 *   // 所有实例和 Loader 释放后调用 td::Finalize()。
 * @endcode
 */
class EpairModelLoader {
 public:
  /**
   * @brief 从 .epair 归档文件构造模型加载器。
   * @param archive_path epair 归档文件路径，必须非空；支持相对路径与绝对路径，相对路径相对进程当前工作目录（CWD）解析。
   * @note 构造过程会解析归档并构建 GE Graph，但不执行编译。
   */
  explicit EpairModelLoader(const char *archive_path);

  ~EpairModelLoader();

  EpairModelLoader(const EpairModelLoader &) = delete;
  EpairModelLoader &operator=(const EpairModelLoader &) = delete;

  /// 等价于 Compile(options, options)。仅会话副本补入缺省的 ge.constLifecycle=session。
  Status Compile(const Options &options);

  /// 准备首图。会话选项 ge.constLifecycle 默认为 session，调用方可覆盖。
  /// 其余会话和图选项分别原样传给 GeSession 和 AddGraph，后续实例复用相同配置。
  /// 成功后重复调用或与 CompileAndLoad 混用均返回 FAILED。
  Status Compile(const Options &session_options, const Options &graph_options);

  /// 构造成功后可查询模型声明，编译和加载不改变这份只读快照。失败时保留原指针。
  Status GetModelInfo(ModelInfoPtr &info) const;

  /// Compile 或 CompileAndLoad 成功后返回首图的编译摘要。动态图返回 false 和空列表。
  /// 摘要不可用或静态输出数量与声明不符时返回 FAILED，保留原出参。查询不调用 GE。
  Status GetCompiledOutputInfo(CompiledOutputInfo &info) const;

  /// load_options 仅传给本次 LoadGraph，无加载选项时传入 {}。
  /// 首个实例加载已编译的图，后续实例可能触发编译。失败时 out 保持原值。
  /// nullptr 表示未指定加载流。若首次执行换流或使用同步执行，应先同步显式加载流。
  /// 传入显式流前请先设置其 Context。加载失败时 TD 在该 Context 同步原流。
  /// 同步失败须保留原流和 Context 供重试或析构。析构仍失败时原 Context 须保持到 Finalize 成功。
  /// 重试同步成功后若旧图移除失败，本次创建返回失败，再次创建使用新图 ID。
  /// 替换 out 前调用方需保证原实例已可安全释放。
  Status CreateInstance(const Options &load_options, void *stream, ModelInstancePtr &out);

  /**
   * @brief 编译并加载模型到指定流。
   * @param options 编译选项。
   * @param stream ACL 流指针，用于异步执行。
   * @return 成功返回 Status::SUCCESS，失败返回对应错误码。
   * @note 该方法组合了 Compile 和 Load 两个步骤。
   *       传入显式流前请先设置其 Context。加载失败后，TD 在该 Context 同步原流。
   *       同步失败须保留原流和 Context 供重试或析构。析构仍失败时原 Context 须保持到 Finalize 成功。
   */
  Status CompileAndLoad(const std::map<ge::AscendString, ge::AscendString> &options, void *stream);

  /**
   * @brief 在指定流上异步运行模型。
   * @param stream ACL 流指针，指定图在哪个Stream上运行。
   * @param inputs 输入张量列表, tensor 输入数据位于 Device 侧；SymInt/SymFloat/SymBool
   *               输入必须位于 Host 侧（否则返回 INVALID_PARAM）。
   * @param outputs 输出张量列表，用于存储计算结果，数据位于 Device 侧。
   * @return 成功返回 Status::SUCCESS，失败返回对应错误码。
   * @pre 必须先调用 CompileAndLoad 成功。
   * @note 本接口与 RunModel 互斥，同一模型不可混用：若同一实例已调用过
   *       RunModel，本接口将直接返回错误并打印明确日志提示互斥。
   */
  Status RunModelWithStreamAsync(void *stream, const std::vector<gert::Tensor> &inputs,
                                 std::vector<gert::Tensor> &outputs);

  /**
   * @brief 同步运行模型，阻塞直到图执行完成后再返回。
   * @param inputs 输入张量列表，tensor 输入数据可位于 Host 侧或 Device 侧；
   *               SymInt/SymFloat/SymBool 输入必须位于 Host 侧（否则返回 INVALID_PARAM）。
   * @param outputs 输出张量列表，调用方无需分配内存，执行完成后由 GE 自动分配
   *                Host 内存赋值返回。
   * @return 成功返回 Status::SUCCESS，失败返回对应错误码。
   * @pre 必须先调用 CompileAndLoad 成功。
   * @note 与 RunModelWithStreamAsync 不同，本接口返回时输出已可读取，
   *       无需再调用 aclrtSynchronizeStream 同步；本接口与 RunModelWithStreamAsync
   *       互斥，同一模型不可混用：若同一实例已调用过 RunModelWithStreamAsync，
   *       本接口将直接返回错误并打印明确日志提示互斥。内部封装 GE 同步接口
   *       RunGraph；同一实例不支持多线程并发调用。
   */
  Status RunModel(const std::vector<gert::Tensor> &inputs, std::vector<gert::Tensor> &outputs);

  /**
   * @brief 获取内部 GE Graph 的副本。
   * @param graph 输出参数，用于存储 GE Graph 的副本，必须非空。
   * @return 成功返回 Status::SUCCESS，失败返回对应错误码。
   * @pre 构造函数必须成功执行（模型初始化成功）。
   * @note 该方法通过拷贝返回内部 Graph 副本，可单独编译和执行。
   */
  Status GetGEGraph(ge::Graph *graph) const;

  /**
   * @brief 获取构造初始化状态。
   * @return 构造初始化成功返回 Status::SUCCESS，失败返回对应错误码。
   * @note 构造函数不抛出异常，初始化失败时可通过本方法查询具体错误码；
   *       初始化失败后继续调用其他方法均返回对应错误码。
   */
  Status GetInitStatus() const;

 private:
  class Impl;
  std::shared_ptr<Impl> impl_;
};

}  // namespace td
