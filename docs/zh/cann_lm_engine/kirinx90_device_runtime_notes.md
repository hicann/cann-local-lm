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
| MiniCPM-V-4.6 / V-4.7-1B（含 `linear_attention`） | fp16 | 编译通过，**设备侧未跑通**（见 §6）|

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

**⇒ 临时对齐（导出后改 epair 再编译）：**

```bash
sed -i 's/delta_states_0_/conv_state_in_layer_/g; s/delta_states_1_/rstate_in_layer_/g' \
  prefill_ep_json_with_ascend_ir.json decode_ep_json_with_ascend_ir.json
```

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

## 6. `linear_attention` 模型的设备侧卡点（未跑通）

编译通过、内核已内嵌进 omc（`strings` 可见 `ChunkGatedDeltaRule_`），但设备报：

```
ContainCustomOp: GetBytes(subGraphOpDesc, hiai::SUBGRAPH, subGraphBuffer) is false
Prepare: graph executor init return error:1443629059, op name:SubGraph_<hash>, type:GraphOp
→ OH_NNExecutor_Construct failed, failed to get hiai modelId
```

已排除"omc 打包"：与可跑的 MiniCPM5-1B 逐项对比，**GraphOp 的 19 个 attr 完全一致、
`cl_name` 都是 `NPUCL`、无缺无多**，差别只在子图里有什么算子。

**⇒ 结论：自定义算子上设备只有两条路** ——

- **A. 复用设备已知算子名，只换实现/精度**（类似 ViT 的 int8×int8 matmul，名字仍是 `MatMulV3`）；
- **B. 设备侧算子库新增该名字**（`hiaiserver` 侧）。

---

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
