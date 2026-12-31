# kirinx90 端侧部署实测记录（运行时 / 设备侧）

> 本文只记录**运行时与设备侧**的坑；编译侧的规避见
> [`../cann_lm_converter/kirinx90_compile_workarounds.md`](../cann_lm_converter/kirinx90_compile_workarounds.md)。
> 实测环境：HarmonyOS PC（KirinX90 / `dav_3003`）、`GE_OFFLINE_MODE=40` 的 mobile omc、
> 仓内 `examples/test_engine/bbit` + `build_ohos` 构建并自签名的 `libcann_lm_engine.so`。

## 已验证可跑通的模型

| 模型 | 量化 | 结果 |
|---|---|---|
| MiniCPM5-1B（24 层） | W4A8（`QuantBatchMatmulV3`） | `bbit flow 28/28 passed`，出中/英/日可读文字 |
| MiniCPM5-2B（42 层） | fp16 | `bbit flow 28/28 passed`，出可读文字 |
| MiniCPM-V-4.6（24 层，含 `linear_attention`） | fp16 | `bbit flow 25/25 passed`，出字（见 §6）|
| MiniCPM-V-4.7-1B（24 层，含 `linear_attention`） | fp16 | `bbit flow 25/25 passed`，出字（见 §6）|

---

## 1. `tokenizer_type` 大小写敏感；`BPE` 解码不做字节级还原

`pipeline_executor.cpp`：

```cpp
if (type.empty() || type == "BPE")  return Algorithm::BPE;   // 默认分支
if (type == "Qwen")                 return Algorithm::Qwen;
if (type == "SPM")                  return Algorithm::SPM;
```

`BpeTokenizer::decode` **不做** GPT-2 `bytes_to_unicode` 逆映射，`QwenTokenizer::decode` 做。
因此 Qwen / LLaMA 系词表（token 字面量是 `Ġxxx`、`äºº` 这类字节级形式）配 `"BPE"` 会输出**假乱码**。

同一组 token id `[90370, 309, 639]` 实测：

| `tokenizer_type` | decode 输出 hex | 文本 |
|---|---|---|
| `BPE` | `7a 65 65 73 c3 a0 c2 b8 c3 a4 c2 ba c2 ba` | `zeesà¸äºº` ❌ |
| `Qwen` | `7a 65 65 73 e0 b8 e4 ba ba` | `zees人` ✅ |

**⇒ 结论：Qwen 系词表必须传 `"Qwen"`（注意大小写，写 `"QWEN"` 会静默回落到 `BPE`）。**

**⇒ 快速判定手法**：对"乱码"输出做一次 GPT-2 `bytes_to_unicode` 逆映射，若能读则与模型/量化/omc 无关，
问题在 tokenizer 选型。

```python
bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
cs = bs[:]; n = 0
for b in range(256):
    if b not in bs: bs.append(b); cs.append(256 + n); n += 1
u2b = {c: b for b, c in zip(bs, [chr(c) for c in cs])}
def decode(s):
    o = bytearray()
    for ch in s:
        o.append(u2b[ch]) if ch in u2b else o.extend(ch.encode("utf-8"))
    return o.decode("utf-8", errors="replace")
```


**⚠️ 边界：选对 tokenizer 是**必要但不充分**。**

2026-12-09/10 实测：`tokenizer_type: "Qwen"` 下，MiniCPM5-1B、gemma4-E2B、MiniCPM-V-4.6、
V-4.7-1B **全部**输出语义不连贯（例：`iodiel\ufffdastos experience relianceulkuhu`）。

**判别手法**：换两个**完全不同**的 prompt，若输出开头相同（实测两个 prompt 都以 `iodiel` 开头）
⇒ 是 **prompt 条件化失效**，与 tokenizer 选型无关。
另已验证：对输出再做一次上面的 GPT-2 逆映射后**结果不变** ⇒ 引擎的 byte 还原是正确的。

---

## 2. 导出端状态命名与引擎期望不一致（`linear_attention` 模型）

`model_executor.h`：

```cpp
inline constexpr char kConvStateInPrefix[] = "conv_state_in_layer_";   // 对应 rstate_in_layer_<layer>
```

而导出 `linear_attention` 模型时，omc 的状态输入名来自
`_drive_layers(..., delta_states=(conv_list, rec_list))` 这个 tuple 形参，
`torch.export` 自动生成为 `delta_states_0_<layer>` / `delta_states_1_<layer>`。
引擎源码里没有 `delta_states` 字样，`make_input_output_names()` 当前也没有调用点。

**⚠️ 不要用"导出后 sed 改 epair"的办法**（本文早期版本曾这样建议，**已实测会破坏 GE 编译**）：

| 改动 | 结果 |
|---|---|
| 只改 KV 名（epair 层） | `GetGEGraph failed, status: 1` |
| 改 state + KV 名（epair 层） | `aclgrphBuildModel failed, status: 1343225857` |
| 只改 state 名（epair 层） | `GE Graph extracted successfully`，但 `aclgrphBuildModel failed, 1343225857` |

**原因**：epair 里的名字与图内部 node/edge/tiling 键绑定，`cann_lm_compile` 在图构建阶段校验一致性，
事后改名必破。

**⇒ 正确修法（二选一）：**

- **引擎侧（已在 V-4.6 / V-4.7-1B 验证，约 25 行改动）**：在
  `ModelExecutor::RegisterGraphInput` 里加 fallback，把 `delta_states_<kind>_<layerOrdinal>`
  解析成 `(kind, 真实层号)`；层号再按 `config.layer_types` 从"线性层序数"折成真实层号。
- **导出侧（更正统）**：在 `cann_lm/models/qwen3_5/export_wrapper.py` 真正接上
  `make_input_output_names()`（当前是死代码、无调用点）。

**⇒ 命名规律（实测确认，kind 在前）**：
`delta_states_0_0 … delta_states_0_17` 是 **conv**，形状 `[1,1,6144,4]`；
`delta_states_1_0 … delta_states_1_17` 是 **recurrent**，形状 `[1,16,128,128]`。
第二下标是 `linear_attention` 层的**序数**，不是真实层号。

---

## 3. `attn_output_gate` 默认值对 Llama 系 checkpoint 是错的

`cann_lm/models/qwen3_5/configuration_qwen3_5.py`：

```python
# Qwen3.5-0.8B sets attn_output_gate=true.
attn_output_gate: bool = True
```

Llama 系 checkpoint（如 MiniCPM5-2B）没有这个键 → 用默认 `True` → 走
`torch.chunk(q, 2, dim=-1)`。

**判断依据（checkpoint 实测）：**

```
model.layers.0.self_attn.q_proj.weight: (2048, 2048)   # = heads(16) × head_dim(128) → 无 gate
# 有 gate 应为 (4096, 2048)
```

**症状**：图里出现 `Sigmoid` + `SplitV` + `Send`/`Recv`（GE 跨 engine 通信），
mobile omc 的 NNRt 直接拒绝构造 executor（`OH_NNExecutor_Construct` 返回 null）。

**修法**：把默认值改成 `False`。改后子图算子 86 个，与可用的 MiniCPM5-1B 完全一致。
另：`Sigmoid` 在 kirinx90 无 kernel，需在 `_kirin_converter_patches.py` 里把
`aten.sigmoid` 转成 `ForeachSigmoid`。

---

## 4. `ExecutorCreate` 失败时如何拿到真实错误

`cann_local_lm` 的日志宏把格式参数全标成私有，`hilog` 里只能看到 `<private>`。
**关键：必须跨域抓，不能只看 `CANN_LLM_OPEN`。**

```bash
hilog -x | grep -iE 'NNRt|HiAI|ACL|hiai_|graph_op_execution|ModelManager' | tail -20
```

真正的错误在 `AI_FMK` / `AI_INFRA` / `NNRt` 域里，`CANN_LLM_OPEN` 只有一句无信息的
`backend Init failed`。例如：

```
AI_INFRA: graph_op_execution.cpp ContainCustomOp(37): GetBytes(subGraphOpDesc, hiai::SUBGRAPH, ...) is false
AI_FMK  : graph_op_execution.cpp Prepare(104): graph executor init return error:1443629059, type:GraphOp
AI_FMK  : hiai_hcl_model.cpp ModelManagerInit(349): "HIAI_HCL_ModelManager_InitV2 failed."
NNRt    : OH_NNExecutor_Construct failed, failed to get hiai modelId.
```

张量落盘（默认关，零行为变化）：

```bash
CANN_LM_DEBUG_DUMP_TENSORS=1 CANN_LM_DEBUG_DUMP_DIR=/abs/dir/dump/ ./bbit --config testcase.json
```

---

**⇒ 更简单的方法（本会话采用，不需要 hilog 权限）**：把 `engine/infra/log.h` 里
**第二个** `#ifdef __OHOS__` 改成 `#if 0`（并补 `#include <stdio.h>`），重编引擎后日志直接进
**stderr**：

```cpp
// log.h：把 OHOS 分支（走 OH_LOG_*）关掉，落到 fprintf(stderr, ...)
#ifdef __OHOS__
#include <stdio.h>
#include <hilog/log.h>
...
#if 0                    // ★ 原为 #ifdef __OHOS__
```

**⇒ 设备上 `hilog` 常报 `socket connect result : -1`（无权限），此法是本次定位全部四个卡点的前提。**

## 5. 自定义算子：`opp/built-in` 与 `opp/vendors` 只影响编译期

以 kirinx90 自建 fp16 版 `ChunkGatedDeltaRule` 为例（`ops-transformer` 的
`attention/chunk_gated_delta_rule`，`kirinx90:arch22`），改动 4 处：
`def.cpp` 全改 `DT_FLOAT16` + 构造函数内 `AddConfig("kirinx90", ...)`；
`tiling.cpp` 放开 fp16；`arch22/*.h` 的 `bfloat16_t` → `half`（AscendC 的 fp16 类型是 `half`）；
kernel 入口按 `ORIG_DTYPE_QUERY` 派发。

**三种构建形态要分清：**

| 命令 | 产物 | 形态 |
|---|---|---|
| `build.sh --pkg --soc=kirinx90 -j16` | `cann-kirinx90-ops-transformer_*.run` | **built-in** |
| `build.sh --pkg --soc=kirinx90 --ops=<op> -j16` | `cann-ops-transformer-custom_*.run` | vendor（装 `vendors/`）|
| `--vendor_name=xxx` | `vendors/xxx_transformer/` | 需 `ASCEND_CUSTOM_OPP_PATH`，实测曾致 TBE 子进程段错误 |

- 改完源码必须 `rm -rf build build_out output`（增量缓存会带走旧产物）。
- built-in 安装：`run --noexec --extract=/tmp/pkgx`，再
  `cp -a /tmp/pkgx/opp/built-in/. $ASCEND_HOME_PATH/opp/built-in/`
  （`--install` 参数不被接受，会打帮助）。
- built-in 的 tiling 是独立 `.so`（`op_host/lib/linux/aarch64/libophost_transformer.so`），
  不会覆盖 nn/math 的 `liboptiling.so`，可安全铺。
- vendor 形态下 `run --install` **不会覆盖**
  `op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so`，必须手工 `cp`，
  否则永远报旧代码的错误。
- `simplifiedKey` 里 dtype 位编码：`1` = fp16，`2` = bf16。

**⇒ 但请特别注意：`opp/built-in` 与 `opp/vendors` 只影响 GE 编译期怎么找 tiling/kernel，
不影响设备运行时认不认这个算子名（见 §6）。**

---

## 6. `linear_attention` 模型的设备侧卡点（**已跑通**，四个真实卡点）

**⇒ 2026-12-09/10 更新：MiniCPM-V-4.6 与 MiniCPM-V-4.7-1B（`linear_attention` +
`chunk_gated_delta_rule`）均已跑通，`bbit flow 25/25 passed`，omc 全原生 `AICPU=0`。**

**⇒ 自定义算子是**通过 vendor 包（`ASCEND_CUSTOM_OPP_PATH`）被设备正常接受**的 ——
本文早期版本"自定义算子上设备只有 A（复用设备已知算子名）/ B（设备侧算子库新增）两条路"的判断不成立。**

### 卡点 1：KV 槽名里的"序数"必须**无条件**折成真实层号

`model_executor.cpp::RegisterGraphInput` 的 KV 分支。omc 的 KV 槽名是
`past_key_values_<i>_<0|1>`，其中 **`i` 是 `full_attention` 层的序数（0..5），不是真实层号**。

```cpp
// 正确写法：无条件折算
int kv_layer = layer;
if (!config.layer_types.empty()) {
    int ordinal = -1;
    for (std::size_t i = 0; i < config.layer_types.size(); ++i) {
        if (config.layer_types[i] == "full_attention") {
            ++ordinal;
            if (ordinal == layer) { kv_layer = static_cast<int>(i); break; }
        }
    }
}
RegisterKvInput(d, config, kv_layer, is_value);
```

**⚠️ 我们最初多加了 `config.layer_types[layer] != "full_attention"` 前置条件，结果：**
序数 3 对应的真实层是 15，但 `layer_types[3]` **本来就是** `full_attention` ⇒ 不折算 ⇒
仍按 layer 3 调 `EnsureKvDesc` ⇒ 复验同层直接返回 ⇒ **真实层 15 的 desc 永远缺失** ⇒
`KvCachePool::DescLedgerComplete()` 恒 false ⇒
`pipeline.create_context: template desc ledger incomplete — 拒绝建 Context（all-or-nothing）`。

### 卡点 2：被 GE 截断成 2 维的 state 输出，其**缓冲**要按 recurrent 4 维分配

GE 会把**最后一个** state 输出截成 2 维：`output_48_Transpose_276_0 shape=[1,16]`
（epair 里该节点输入是 4 维、`Const_1577` perm=`[0,1,3,2]`、aten 语义 `transpose(-1,-2)` 都正确，
是编译期的 shape 推导截断）。它既不匹配 conv 也不匹配 recurrent 形状 ⇒
`RegisterStateOutput` 里 `if (!hit) return SUCCESS` **静默跳过** ⇒ 图有 49 个输出但只绑了 48 个 ⇒
`executor.forward: backend Run failed (st=1)`。

**修法**（`model_executor.cpp::RegisterGraphOutputs` 默认建 tensor 分支）：

```cpp
TensorDesc d_alloc = d;
if (state_om && shapes.recurrent && d.dataType == shapes.recurrent->dataType &&
    d.dims.size() == 2) {            // ★ 只提升 rank==2
    d_alloc.dims = shapes.recurrent->dims;
}
CreateTensor(d_alloc, ...);
```

**⇒ 三个坑：**
- 写成 `rank < 4` 会把 **logits**（rank=3, `[1,1,248094]`）也提升 ⇒ flow 掉到 `17/20`；
- 写成"循环结束后末尾补绑"会变 **50 个输出**（图是 49）⇒ 仍失败；
- 必须**原地替换 dims**、保持输出数量不变。

### 卡点 3：设备侧权重布局是 `weight_0.weight` + `SubGraph_*.weight` + `meta.json`

**⇒ `delegate_graph_weight_combined` 只是 `cann_lm_compile` 的**编译期**输入，设备侧不需要。**
**⇒ 只传它会报 `loader.load.init_weights: backend InitWeights failed (st=1)`。**
**⇒ 换成 `weight_0.weight`（1,503,442,432 B）+ 2×`SubGraph_*.weight`（68,026,368 B）+ `meta.json` 后立刻成功。**
**⇒ 判断方法：拿一个已知能跑的模型（如 MiniCPM5-1B）的 `weight/` 目录，看有哪几类文件名，照抄。**

### 卡点 4：`model.json` 必须有 `tokenizer_config` 段

`pipeline_executor.cpp::ParseTokenizerSection` 要求 8 个键（缺一即整段降级为默认）：
`tokenizer_file` / `bos_token_id` / `eos_token_id` / `bos_token` / `eos_token` /
`add_bos` / `add_eos` / `special_tokens`。

**⇒ 缺失时 `bbit flow` 从 `25/25` 掉到 `16/18`（第二个 sentence 与 async 流式返回 status 3）。**
**⇒ V-4.6 / V-4.7-1B 的正确取值（从 `tokenizer.json` 的 `added_tokens` 查得，在词表末尾）：**

```json
"tokenizer_config": {
  "tokenizer_file": "",
  "bos_token_id": 248045, "eos_token_id": 248046,
  "bos_token": "<|im_start|>", "eos_token": "<|im_end|>",
  "add_bos": true, "add_eos": false, "special_tokens": {}
}
```

**⇒ 各模型不同：MiniCPM5-1B / 2B（词表 130560）是 `bos=0` / `eos=1`（`<bos>` / `<eos>`）。**

---

## Qwen4 流式推理的可选设置

分词时按首字节筛选新增词，保留同一首字节内原有的最长优先顺序。下列环境变量互相独立，默认关闭。启动进程前设置为 `1` 开启。

| 变量 | 适用条件与行为 |
|---|---|
| `CANN_LM_DEFER_MTP_PREFILL` | 有流式回调的 MTP3 请求可先发布目标模型的首个非终止 token，再由同一工作线程完成最后一块草稿预填充。终止 token 仍在草稿完成后发布。若草稿失败，请求以错误结束，调用方可能已收到一个 token。 |
| `CANN_LM_MTP3_STRIDE_DRAFT` | 仅用于开启历史查找且严格验证的 MTP3 请求。若已生成的三段等长后缀仅有一列 ID 呈等差变化，尝试外推下一段。所有候选仍由目标模型校验。无匹配时沿用常规查找和草稿路径。 |

验收时对同一输入固定采样参数、生成长度和频率，分别记录提交到首回调、首至次回调、总耗时及输出 ID。草稿后移会增加首至次回调的等待时间，短回答按首回调到结束计算的解码速率可能下降。对短回答或要求稳定逐 token 延迟的服务，建议保持关闭。ID 等差并不代表语义相关，规则序列上的吞吐变化不能外推到自由文本。

## 7. 附：跑通一个模型的完整步骤

1. **导出**：`python -m cann_lm.converter.cann_lm_converter --hf-path <hf> --output-dir <out> --mode prefill-decode --use-embeddings --seq-len 64 --num-layers <N> --target-soc KirinX90`
2. **编译**：`cann_lm_compile {prefill,decode}_ep_json_with_ascend_ir.json weight_info.json out/<st>/<st>`，
   环境 `SOC_VERSION=KirinX90 GE_EXTERNAL_WEIGHT=2 GE_OFFLINE_MODE=40`；
   要权重共享加 `GE_MOBILE_WEIGHT_SHARE_OPS=QuantBatchMatmulV3`
   （`SubGraph_*.weight` 从 1.0 GB 降到 67 MB，`weight_0.weight` 从 150 KB 涨到 936 MB，
   prefill/decode 两份内容相同、只需传一份）。
3. **部署**：每图 `xxx.omc` + `weight/{SubGraph_<hash>.weight, meta.json, weight_0.weight}`；
   公共 `host_weights_0.bin` / `tokenizer.json` / `model.json` / `testcase.json`。
   `delegate_graph_weight_combined` 不参与推理，不必传。
4. **运行**：`LD_LIBRARY_PATH=<引擎目录>:/system/lib64 <引擎目录>/bbit --config testcase.json`
   → 期望 `bbit flow: 28/28 passed`。

**`model.json` 三个必对字段**：`hidden_size` / `vocab_size` / `num_hidden_layers`（= `--num-layers`）
必须与导出的 `model_config.json` 完全一致，且
**`host_weights_0.bin` 大小 == `vocab_size × hidden_size × 2`**
（fp16 且 `embedding_scale_type: "none"`）。对不上就会 `ExecutorCreate` 失败。

**`testcase.json`** 的 `stopSeq` 为必填；`tokenizer_type` 见 §1。
