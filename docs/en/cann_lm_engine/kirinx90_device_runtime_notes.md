# kirinx90 On-Device Deployment Notes (Runtime / Device Side)

> This document covers **runtime and device-side** pitfalls only. For compile-side
> workarounds see
> [`../cann_lm_converter/kirinx90_compile_workarounds.md`](../cann_lm_converter/kirinx90_compile_workarounds.md).
> Tested on HarmonyOS PC (KirinX90 / `dav_3003`) with `GE_OFFLINE_MODE=40` mobile omc,
> using this repo's `examples/test_engine/bbit` plus a self-signed
> `libcann_lm_engine.so` built by `build_ohos`.

## Models verified working

| Model | Quantization | Result |
|---|---|---|
| MiniCPM5-1B (24 layers) | W4A8 (`QuantBatchMatmulV3`) | `bbit flow 28/28 passed`, readable zh/en/ja text |
| MiniCPM5-2B (42 layers) | fp16 | `bbit flow 28/28 passed`, readable text |
| MiniCPM-V-4.6 / V-4.7-1B (`linear_attention`) | fp16 | compiles, **not runnable on device** (see §6) |

---

## 1. `tokenizer_type` is case-sensitive; `BPE` decode does no byte-level restoration

`pipeline_executor.cpp`:

```cpp
if (type.empty() || type == "BPE")  return Algorithm::BPE;   // default branch
if (type == "Qwen")                 return Algorithm::Qwen;
if (type == "SPM")                  return Algorithm::SPM;
```

`BpeTokenizer::decode` does **not** perform the GPT-2 `bytes_to_unicode` inverse mapping;
`QwenTokenizer::decode` does. Qwen / LLaMA vocabularies store tokens in byte-level form
(`Ġxxx`, `äºº`, ...), so using `"BPE"` produces **fake mojibake**.

Measured with token ids `[90370, 309, 639]`:

| `tokenizer_type` | decode output hex | text |
|---|---|---|
| `BPE` | `7a 65 65 73 c3 a0 c2 b8 c3 a4 c2 ba c2 ba` | `zeesà¸äºº` ❌ |
| `Qwen` | `7a 65 65 73 e0 b8 e4 ba ba` | `zees人` ✅ |

**⇒ Qwen-family vocabularies must pass `"Qwen"` (note the casing; `"QWEN"` silently falls back to `BPE`).**

**⇒ Quick diagnosis**: apply a GPT-2 `bytes_to_unicode` inverse mapping to the "mojibake"
output. If it becomes readable, the problem is tokenizer selection — not the model,
quantization or omc.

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

## 2. Exported state names do not match what the engine expects (`linear_attention`)

`model_executor.h`:

```cpp
inline constexpr char kConvStateInPrefix[] = "conv_state_in_layer_";   // and rstate_in_layer_<layer>
```

When exporting a `linear_attention` model, the omc's state inputs are named after the tuple
parameter `_drive_layers(..., delta_states=(conv_list, rec_list))`, so `torch.export`
generates `delta_states_0_<layer>` / `delta_states_1_<layer>`. The engine source contains no
`delta_states` string, and `make_input_output_names()` currently has no call site.

**⇒ Temporary alignment (rename in the epair before compiling):**

```bash
sed -i 's/delta_states_0_/conv_state_in_layer_/g; s/delta_states_1_/rstate_in_layer_/g' \
  prefill_ep_json_with_ascend_ir.json decode_ep_json_with_ascend_ir.json
```

---

## 3. The `attn_output_gate` default is wrong for Llama-family checkpoints

`cann_lm/models/qwen3_5/configuration_qwen3_5.py`:

```python
# Qwen3.5-0.8B sets attn_output_gate=true.
attn_output_gate: bool = True
```

Llama-family checkpoints (e.g. MiniCPM5-2B) have no such key → the default `True` applies →
`torch.chunk(q, 2, dim=-1)` is emitted.

**How to tell (measured on the checkpoint):**

```
model.layers.0.self_attn.q_proj.weight: (2048, 2048)   # = heads(16) × head_dim(128) → no gate
# with a gate it should be (4096, 2048)
```

**Symptom**: the graph gains `Sigmoid` + `SplitV` + `Send`/`Recv` (GE cross-engine
communication), and the mobile omc's NNRt rejects the executor outright
(`OH_NNExecutor_Construct` returns null).

**Fix**: change the default to `False`. The subgraph then has 86 ops, identical to the
working MiniCPM5-1B. Note `Sigmoid` has no kirinx90 kernel — map `aten.sigmoid` to
`ForeachSigmoid` in `_kirin_converter_patches.py`.

---

## 4. How to get the real error when `ExecutorCreate` fails

`cann_local_lm`'s logging macros mark every format argument private, so `hilog` shows only
`<private>`. **You must grep all domains, not just `CANN_LLM_OPEN`.**

```bash
hilog -x | grep -iE 'NNRt|HiAI|ACL|hiai_|graph_op_execution|ModelManager' | tail -20
```

The real error lives in the `AI_FMK` / `AI_INFRA` / `NNRt` domains; `CANN_LLM_OPEN` only
carries an uninformative `backend Init failed`. Example:

```
AI_INFRA: graph_op_execution.cpp ContainCustomOp(37): GetBytes(subGraphOpDesc, hiai::SUBGRAPH, ...) is false
AI_FMK  : graph_op_execution.cpp Prepare(104): graph executor init return error:1443629059, type:GraphOp
AI_FMK  : hiai_hcl_model.cpp ModelManagerInit(349): "HIAI_HCL_ModelManager_InitV2 failed."
NNRt    : OH_NNExecutor_Construct failed, failed to get hiai modelId.
```

Tensor dumping (off by default, zero behavior change):

```bash
CANN_LM_DEBUG_DUMP_TENSORS=1 CANN_LM_DEBUG_DUMP_DIR=/abs/dir/dump/ ./bbit --config testcase.json
```

---

## 5. Custom operators: `opp/built-in` vs `opp/vendors` only affects compile time

Example: a self-built fp16 `ChunkGatedDeltaRule` for kirinx90 (`ops-transformer`,
`attention/chunk_gated_delta_rule`, `kirinx90:arch22`). Four changes are required:
`def.cpp` — all dtypes to `DT_FLOAT16` plus `AddConfig("kirinx90", ...)` inside the
constructor; `tiling.cpp` — allow fp16; `arch22/*.h` — `bfloat16_t` → `half`
(AscendC spells fp16 `half`); kernel entry — dispatch on `ORIG_DTYPE_QUERY`.

**Three build forms must not be confused:**

| Command | Artifact | Form |
|---|---|---|
| `build.sh --pkg --soc=kirinx90 -j16` | `cann-kirinx90-ops-transformer_*.run` | **built-in** |
| `build.sh --pkg --soc=kirinx90 --ops=<op> -j16` | `cann-ops-transformer-custom_*.run` | vendor (`vendors/`) |
| `--vendor_name=xxx` | `vendors/xxx_transformer/` | needs `ASCEND_CUSTOM_OPP_PATH`; caused a TBE subprocess segfault in our runs |

- After editing sources you must `rm -rf build build_out output` (the incremental cache
  carries stale artifacts).
- built-in install: `run --noexec --extract=/tmp/pkgx` then
  `cp -a /tmp/pkgx/opp/built-in/. $ASCEND_HOME_PATH/opp/built-in/`
  (`--install` is not accepted and just prints help).
- built-in tiling ships as a separate `.so`
  (`op_host/lib/linux/aarch64/libophost_transformer.so`) and does **not** overwrite the
  nn/math `liboptiling.so`, so layering it is safe.
- In vendor form `run --install` does **not** overwrite
  `op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so`; copy it manually, otherwise
  errors always come from the stale code.
- In `simplifiedKey`, the dtype field is encoded as `1` = fp16, `2` = bf16.

**⇒ Important: `opp/built-in` vs `opp/vendors` only affects how GE finds tiling/kernel at
compile time. It does **not** affect whether the device runtime recognizes the operator
name (see §6).**

---

## 6. Device-side blocker for `linear_attention` models (not resolved)

Compilation succeeds and the kernel is embedded in the omc (`strings` shows
`ChunkGatedDeltaRule_`), yet the device reports:

```
ContainCustomOp: GetBytes(subGraphOpDesc, hiai::SUBGRAPH, subGraphBuffer) is false
Prepare: graph executor init return error:1443629059, op name:SubGraph_<hash>, type:GraphOp
→ OH_NNExecutor_Construct failed, failed to get hiai modelId
```

"omc packaging" was ruled out: compared against the working MiniCPM5-1B, the **GraphOp has
the same 19 attrs, the same `cl_name = NPUCL`, nothing missing or extra**; the only
difference is which operators live in the subgraph.

**⇒ There are only two ways to run a custom operator on the device:**

- **A. Reuse an operator name the device already knows, changing only implementation/precision**
  (like the ViT int8×int8 matmul, where the name stays `MatMulV3`);
- **B. Add the new name to the device-side operator library** (`hiaiserver`).

---

## 7. Appendix: end-to-end steps for a working model

1. **Export**: `python -m cann_lm.converter.cann_lm_converter --hf-path <hf> --output-dir <out> --mode prefill-decode --use-embeddings --seq-len 64 --num-layers <N> --target-soc KirinX90`
2. **Compile**: `cann_lm_compile {prefill,decode}_ep_json_with_ascend_ir.json weight_info.json out/<st>/<st>`
   with `SOC_VERSION=KirinX90 GE_EXTERNAL_WEIGHT=2 GE_OFFLINE_MODE=40`.
   For weight sharing add `GE_MOBILE_WEIGHT_SHARE_OPS=QuantBatchMatmulV3`
   (`SubGraph_*.weight` drops from 1.0 GB to 67 MB and `weight_0.weight` grows from 150 KB to
   936 MB; the prefill/decode copies are identical, so only one needs shipping).
3. **Deploy**: per graph `xxx.omc` + `weight/{SubGraph_<hash>.weight, meta.json, weight_0.weight}`;
   shared `host_weights_0.bin` / `tokenizer.json` / `model.json` / `testcase.json`.
   `delegate_graph_weight_combined` is not used at inference and need not be shipped.
4. **Run**: `LD_LIBRARY_PATH=<engine_dir>:/system/lib64 <engine_dir>/bbit --config testcase.json`
   → expect `bbit flow: 28/28 passed`.

**Three `model.json` fields must match the exported `model_config.json` exactly**:
`hidden_size`, `vocab_size`, `num_hidden_layers` (= `--num-layers`), and
**`host_weights_0.bin` size == `vocab_size × hidden_size × 2`**
(fp16 with `embedding_scale_type: "none"`). A mismatch makes `ExecutorCreate` fail.

**`testcase.json`**: `stopSeq` is mandatory; `tokenizer_type` per §1.
