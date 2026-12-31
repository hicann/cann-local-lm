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
| MiniCPM-V-4.6 (24 layers, `linear_attention`) | fp16 | `bbit flow 25/25 passed`, emits text (see §6) |
| MiniCPM-V-4.7-1B (24 layers, `linear_attention`) | fp16 | `bbit flow 25/25 passed`, emits text (see §6) |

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


**⚠️ Boundary: choosing the right tokenizer is necessary but NOT sufficient.**

Measured on 2026-12-09/10: with `tokenizer_type: "Qwen"`, MiniCPM5-1B, gemma4-E2B,
MiniCPM-V-4.6 and V-4.7-1B **all** emit semantically incoherent text
(e.g. `iodiel\ufffdastos experience relianceulkuhu`).

**Diagnostic**: feed two **completely different** prompts. If the output prefix is identical
(measured: both prompts started with `iodiel`) ⇒ **prompt conditioning is broken**, which is
unrelated to tokenizer selection. Also verified: applying the GPT-2 inverse mapping **again**
to the output changes nothing ⇒ the engine's byte-level restoration is correct.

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

**⚠️ Do NOT "sed-rename the epair after export"** (this doc suggested it earlier;
**it is now proven to break the GE build**):

| Change | Result |
|---|---|
| Rename only KV slots (epair) | `GetGEGraph failed, status: 1` |
| Rename state + KV slots (epair) | `aclgrphBuildModel failed, status: 1343225857` |
| Rename only state slots (epair) | `GE Graph extracted successfully`, but `aclgrphBuildModel failed, 1343225857` |

**Why**: names in the epair are bound to internal node/edge/tiling keys, and `cann_lm_compile`
validates consistency at graph-build time, so post-hoc renaming always breaks.

**⇒ Correct fixes (either one):**

- **Engine side (verified on V-4.6 / V-4.7-1B, ~25 lines)**: add a fallback in
  `ModelExecutor::RegisterGraphInput` that parses `delta_states_<kind>_<layerOrdinal>` into
  `(kind, real layer)`, then maps the ordinal to a real layer via `config.layer_types`.
- **Exporter side (cleaner)**: actually wire up `make_input_output_names()` in
  `cann_lm/models/qwen3_5/export_wrapper.py` (currently dead code with no call site).

**⇒ Naming convention (measured, kind first)**:
`delta_states_0_0 … delta_states_0_17` are **conv**, shape `[1,1,6144,4]`;
`delta_states_1_0 … delta_states_1_17` are **recurrent**, shape `[1,16,128,128]`.
The second index is the **ordinal** of the `linear_attention` layer, not the real layer index.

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

**⇒ Simpler alternative used in this session (no hilog permission needed)**: change the
**second** `#ifdef __OHOS__` in `engine/infra/log.h` to `#if 0` (and add `#include <stdio.h>`),
rebuild the engine, and logs go straight to **stderr**:

```cpp
// log.h: disable the OHOS branch (which goes through OH_LOG_*) so it falls back to fprintf(stderr, ...)
#ifdef __OHOS__
#include <stdio.h>
#include <hilog/log.h>
...
#if 0                    // ★ was #ifdef __OHOS__
```

**⇒ On device `hilog` often reports `socket connect result : -1` (no permission); this was the
prerequisite for localizing all four blockers above.**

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

## 6. Device-side blockers for `linear_attention` models (**resolved**)

**⇒ Updated 2026-12-09/10: both MiniCPM-V-4.6 and MiniCPM-V-4.7-1B (`linear_attention` +
`chunk_gated_delta_rule`) now run on device with `bbit flow 25/25 passed`, and their omc are
fully native (`AICPU=0`).**

**⇒ Custom operators are accepted by the device via **vendor packages**
(`ASCEND_CUSTOM_OPP_PATH`), so the earlier claim that there are only two ways
(A: reuse a known op name; B: add the name to the device-side operator library) does not hold.**

### Blocker 1: the KV slot ordinal must **unconditionally** be mapped to a real layer index

In the KV branch of `model_executor.cpp::RegisterGraphInput`. The omc names KV slots
`past_key_values_<i>_<0|1>`, where **`i` is the ordinal of the `full_attention` layer (0..5),
not the real layer index**.

```cpp
// Correct: unconditional mapping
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

**⚠️ We first added a guard `config.layer_types[layer] != "full_attention"`, which broke it:**
ordinal 3 maps to real layer 15, but `layer_types[3]` **is itself** `full_attention` ⇒ no mapping ⇒
`EnsureKvDesc` is called with layer 3 again ⇒ the re-check hits the same layer and returns early ⇒
**real layer 15 never gets a desc** ⇒ `KvCachePool::DescLedgerComplete()` stays false ⇒
`pipeline.create_context: template desc ledger incomplete — 拒绝建 Context（all-or-nothing）`.

### Blocker 2: the buffer for the state output that GE truncates to 2-D must be allocated as 4-D recurrent

GE truncates the **last** state output to 2-D: `output_48_Transpose_276_0 shape=[1,16]`
(in the epair the node's input is 4-D, `Const_1577` perm is `[0,1,3,2]`, and the aten semantics
`transpose(-1,-2)` are all correct — the truncation happens in compile-time shape inference).
It matches neither the conv nor the recurrent shape ⇒ `RegisterStateOutput`'s
`if (!hit) return SUCCESS` **silently skips it** ⇒ the graph has 49 outputs but only 48 are bound ⇒
`executor.forward: backend Run failed (st=1)`.

**Fix** (default tensor-creation branch of `model_executor.cpp::RegisterGraphOutputs`):

```cpp
TensorDesc d_alloc = d;
if (state_om && shapes.recurrent && d.dataType == shapes.recurrent->dataType &&
    d.dims.size() == 2) {            // ★ only promote rank==2
    d_alloc.dims = shapes.recurrent->dims;
}
CreateTensor(d_alloc, ...);
```

**⇒ Three pitfalls:**
- Using `rank < 4` also promotes **logits** (rank=3, `[1,1,248094]`) ⇒ flow drops to `17/20`;
- Appending the missing slot after the loop yields **50 outputs** (the graph has 49) ⇒ still fails;
- You must **replace dims in place** and keep the output count unchanged.

### Blocker 3: device-side weight layout is `weight_0.weight` + `SubGraph_*.weight` + `meta.json`

**⇒ `delegate_graph_weight_combined` is only a **compile-time** input of `cann_lm_compile`;
the device does not need it.**
**⇒ Shipping only that file yields
`loader.load.init_weights: backend InitWeights failed (st=1)`.**
**⇒ Replacing it with `weight_0.weight` (1,503,442,432 B) + 2×`SubGraph_*.weight` (68,026,368 B)
+ `meta.json` makes it succeed immediately.**
**⇒ Rule of thumb: look at the `weight/` directory of a model known to work (e.g. MiniCPM5-1B)
and mirror the file kinds you find there.**

### Blocker 4: `model.json` must contain a `tokenizer_config` section

`pipeline_executor.cpp::ParseTokenizerSection` requires 8 keys (any missing one downgrades the
whole section to defaults): `tokenizer_file` / `bos_token_id` / `eos_token_id` / `bos_token` /
`eos_token` / `add_bos` / `add_eos` / `special_tokens`.

**⇒ Without it, `bbit flow` drops from `25/25` to `16/18` (the second sentence and the async
stream return status 3).**
**⇒ Correct values for V-4.6 / V-4.7-1B (from `added_tokens` in `tokenizer.json`, at the end of
the vocab):**

```json
"tokenizer_config": {
  "tokenizer_file": "",
  "bos_token_id": 248045, "eos_token_id": 248046,
  "bos_token": "<|im_start|>", "eos_token": "<|im_end|>",
  "add_bos": true, "add_eos": false, "special_tokens": {}
}
```

**⇒ It differs per model: MiniCPM5-1B / 2B (vocab 130560) use `bos=0` / `eos=1`
(`<bos>` / `<eos>`).**

---

## Optional settings for Qwen4 streaming inference

The tokenizer filters added tokens by their leading byte and retains the original longest-first order within each bucket. Set any of the following environment variables to `1` before starting the process. Each is independent and off by default.

| Variable | Scope and behavior |
|---|---|
| `CANN_LM_DEFER_MTP_PREFILL` | For MTP3 streaming requests, emit the first nonterminal target token before completing the final draft prefill chunk on the same worker. Terminal tokens still wait for draft completion. If the draft fails, the request ends in error and the caller may already have received one token. |
| `CANN_LM_MTP3_STRIDE_DRAFT` | Requires MTP3 history lookup and strict verification. Look for three equal-length segments at the end of the generated sequence. If only one column changes by a constant ID delta, propose the next segment. The target model verifies every proposal. On a miss, use the existing lookup and draft paths. |

Keep the prompt, sampling settings, generation length and clock rates fixed. Compare submission to first callback, first to second callback, total time and output IDs. Deferring the last draft chunk can lengthen the first-to-second interval and reduce throughput measured after the first callback for short answers. Leave it off for short replies or latency-sensitive streaming. ID spacing has no inherent semantic meaning. Measure free-form text separately from regular sequences.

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
