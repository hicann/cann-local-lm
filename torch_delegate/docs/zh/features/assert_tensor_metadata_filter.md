# Epair支持AssertTensorMetadata节点过滤

> [!NOTE]文档状态
> 本文由2026-07-10的设计稿《Epair支持SymPack优化与AssertTensorMetadata类型》拆分而来，仅保留 `_assert_tensor_metadata` 节点过滤部分；SymPack合并优化已下线，相关内容不再保留。当前接口说明请参考[《EpairModelLoader API》](../api/epair_model_loader.md)。

## 简介

### 目的

本文档描述在C++ Backend的GE Graph构建阶段引入的一项优化：

**AssertTensorMetadata节点过滤**：在 `PlanNodes` 阶段过滤 `aten._assert_tensor_metadata` 节点，解决PyTorch 2.9 `torch.export` 自动插入的元数据校验节点阻断GE图转换的问题。

该优化在C++ Backend内部完成，不修改Python侧导出流程，不修改epair格式。

### 范围

**包含**：

- `PlanNodes` 阶段的 `_assert_tensor_metadata` 节点过滤
- torchair与delegate路径的流程差异对比

**不包含**：

- epair序列化格式变更
- Python侧converter修改

---

## 总体概述

### 软件概述

torch-delegate将PyTorch模型通过 `torch.export` + torchair converter转换为 `.epair` 归档，在C++侧加载并构建GE Graph执行。

#### 问题AssertTensorMetadata噪音节点

PyTorch 2.9的 `torch.export` 在每个 `aten.to.*` 前插入 `aten._assert_tensor_metadata` 校验节点。该节点schema为 `-> ()`（无输出），无计算语义，却因torchair无可匹配converter而阻断转换。

本设计在C++ `PlanNodes` 阶段按 `node.target` 过滤该节点，EP JSON保持原样。

#### 产品环境介绍

```mermaid
flowchart TD
  subgraph Python["Python 导出侧（不修改）"]
    EP["torch.export.ExportedProgram<br/>（含 _assert_tensor_metadata）"]
    TA["torchair _optimize_and_convert"]
    EPAIR[".epair 归档<br/>含 ascend_ir（mock assert）"]
  end

  subgraph CPP["C++ Backend（本设计修改范围）"]
    BUILDER["GeGraphBuilder::Build"]
    PLAN["PlanNodes<br/>（过滤 _assert_tensor_metadata）"]
    FINALIZE["FinalizeGraph"]
    SESSION["GeSession"]
  end

  EP --> TA --> EPAIR
  EPAIR --> BUILDER
  BUILDER --> PLAN --> FINALIZE --> SESSION
```

### 软件功能

| 功能 | 模块 | 描述 |
|------|------|------|
| AssertTensorMetadata过滤 | `PlanNodes` | 按 `node.target` 跳过 `_assert_tensor_metadata`，不创建GE GNode |

### 设计约束

1. **不改epair格式**：EP JSON保持原样
2. **不改Python侧**：`torchair_converter.py`、`epair/writer.py` 不变
3. **零开销no-op**：对不含目标节点的图，过滤路径为no-op
4. **修改最小**：assert_tensor_metadata仅在 `PlanNodes` 循环增加一个target匹配条件

---

## 特性 `_assert_tensor_metadata` 节点过滤

### 整体介绍

在 `PlanNodes` 遍历EP JSON节点时，按 `node.target` 跳过 `_assert_tensor_metadata` 节点。该节点schema为 `-> ()`（无输出），跳过不影响任何数据依赖。

### 功能需求 PlanNodes阶段过滤

```cpp
static bool IsAssertTensorMetadataNode(const ParsedNode &node) {
    return node.target == "torch.ops.aten._assert_tensor_metadata.default";
}

Status PlanNodes(...) {
    for (const auto &node : parser.Nodes()) {
        if (IsAssertTensorMetadataNode(node)) {
            TDLOGI("PlanNodes skipping _assert_tensor_metadata node: %s", node.name.c_str());
            continue;
        }
        // ... existing node planning logic
    }
}
```

**安全性**：节点 `outputs` 为空（schema `-> ()`），无下游引用，不需要断边/重连。其输入节点（如 `aten.mm`）始终被其他节点（如 `aten.to.dtype`）正常消费。

### 产生机制

`torch.export.export()` 内部执行 `_insert_aten_to_metadata_assert_pass`（`torch/_export/utils.py:659`），在 `aten.to.device` / `aten.to.dtype` / `aten.to.dtype_layout` 节点前插入 `aten._assert_tensor_metadata.default`。任何含 `tensor.to(dtype)` / `tensor.float()` / `tensor.bfloat16()` 的模型均触发。

**FX Graph示例**（含2个 `aten.to.dtype` 的简单模型）：

```text
%mm → %_assert_tensor_metadata_default(num_users=0) → %to.dtype → %relu
     → %_assert_tensor_metadata_default_1(num_users=0) → %to.dtype → return
```

每个校验节点 `num_users=0`（无消费者）。

**EP JSON中**该节点保持原样，torchair try/except为其创建mock `ascend_ir`（`source=""`）。C++ `PlanNodes` 按 `target` 过滤，不创建GE GNode。

---

## 与torchair流程对比

### AssertTensorMetadata对比

| 路径 | 含该节点 | 行为 | 结果 |
|------|----------|------|------|
| torchair `torch.compile`（直接） | 否（dynamo trace不经过 `torch.export`） | 天然免疫 | 成功 |
| torchair `torch.compile`（基于EP） | 是 | `get_or_auto_gen_converter` 抛出RuntimeError | 失败 |
| delegate epair（不过滤） | 是 | mock节点进入 `PlanFallbackNode` | 失败 |
| delegate epair（过滤后） | 是（EP JSON不变） | PlanNodes按target跳过 | 成功 |

**核心**：torchair直接编译路径不经过 `torch.export` 天然免疫；delegate必须经过，在C++构图阶段过滤即可。

---

## 非功能需求

### 可维护性

- assert_tensor_metadata过滤为3行函数，放在 `PlanNodes` 循环顶部

### 可测试性

- assert_tensor_metadata过滤可构造最小模型（仅 `aten.to.dtype`）验证GE Graph dump

### 可靠性

- `_assert_tensor_metadata` 无输出，过滤无悬空边风险
- 精确字符串匹配 `node.target`，不误伤其他节点

### 性能

- assert_tensor_metadata过滤：每次O(1) 字符串比较

---

## 接口设计

本设计不新增对外公开接口。内部变更：

- `ge_graph_builder.cc`：`PlanNodes()` 新增过滤

---

## 软件设计

### 关键数据结构

assert_tensor_metadata过滤不新增数据结构，直接使用 `ParsedNode::target`。

### 关键技术

#### assert_tensor_metadata过滤

在 `PlanNodes` 循环顶部按 `node.target` 精确匹配，`continue` 跳过。节点无输出（schema `-> ()`），无需任何边操作。其输入始终有其他消费者（如 `aten.to.dtype`）。

### 流程设计

```mermaid
sequenceDiagram
  autonumber
  participant Builder as GeGraphBuilder

  Note over Builder: Build() 流水线
  Builder->>Builder: PreparePlaceholders
  Builder->>Builder: PlanNodes（过滤 _assert_tensor_metadata）
  Builder->>Builder: FinalizeGraph
```

### 对子模块的修改

| 模块 | 修改 |
|------|------|
| `csrc/backend/ge_graph_builder.cc` | `PlanNodes()` 新增过滤 |

### 错误处理

| 错误 | Status |
|------|--------|
| 图中无目标节点 | `SUCCESS`（no-op，零开销） |
| `_assert_tensor_metadata` outputs非空 | 不会发生（schema保证） |

---

## 安全检查

| 检查项 | 说明 |
|--------|------|
| 资源生命周期 | 过滤无资源分配 |
| 线程 | 均为同步执行 |

---

## 兼容性检查

| 场景 | 结果 |
|------|------|
| 老epair在新代码上运行 | 正常过滤，行为不变 |
| epair格式 / 公开API | 不修改 |

---

## DT设计

### 测试设计

| 类别 | 特性 | 测试项 | 方法 |
|------|------|--------|------|
| 功能 | Assert | EP JSON含校验节点 | `torch.export` 后检查JSON |
| 功能 | Assert | C++ GE Graph不含校验节点 | dump GE Graph验证 |
| 功能 | Assert | 无 `aten.to` → no-op | 过滤不匹配任何节点 |
| 功能 | Assert | 过滤后输出一致 | C++ vs Python参考 `max‖diff‖=0` |
| 兼容 | Assert | 纯tensor模型 | 行为不变 |

### 测试框架

UT用GoogleTest（`test_ge_graph_builder.cc` 的 `SkipsAssertTensorMetadataNodes`），ST用 `examples/assert_tensor_metadata_demo` 示例项目。

---

## 验收标准

1. **AssertTensorMetadata**：EP JSON含节点，GE Graph不含，输出max|diff| = 0
2. **兼容**：老epair正常加载；纯tensor模型行为不变；EP JSON不变

---

## 附录

### 附录A `_assert_tensor_metadata` schema

```text
aten::_assert_tensor_metadata(
    Tensor a, SymInt[]? size=None, SymInt[]? stride=None,
    ScalarType? dtype=None, *, Device? device=None, Layout? layout=None
) -> ()
```

- **输出**：无（`-> ()`）
- **语义**：运行时校验tensor元数据是否与导出时一致
- **触发**：图中存在 `aten.to.device` / `aten.to.dtype` / `aten.to.dtype_layout`

### 附录B相关PyTorch内部代码位置

| 文件 | 行号 | 说明 |
|------|------|------|
| `torch/_export/utils.py` | 659 | `_insert_aten_to_metadata_assert_pass` 定义 |
| `torch/_export/utils.py` | 735 | pass调用点 |
| `torch/_subclasses/functional_tensor.py` | 263 | `FunctionalTensor.to()` 另一插入路径 |

### 附录C最小验证示例

```python
class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(4, 3))
    def forward(self, x):
        y = torch.mm(x, self.weight)
        y = y.to(torch.float32)     # → aten.to.dtype → _assert_tensor_metadata
        y = torch.relu(y)
        return y.to(torch.bfloat16)  # → aten.to.dtype → _assert_tensor_metadata
```

仅靠标准 `aten.to.dtype` 触发，无需自定义算子，无需fallback codegen。
