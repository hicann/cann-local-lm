# Qwen4-35B-A3B Q3_K (W2/W3A8 MoE + W8A8 Attention) X90 256K 复现说明

本文档记录 `PR #32`（`feat/qwen4-gsq-rco-q3k`）从公开 `ISTA-DASLab` `Q3_K` GGUF 到 Kirin X90 (`dav-l300`) 6 档 `AIR=1` 单 OMC 端侧交付包的完整权重来源、构建命令与校验清单。

## 1. 源 GGUF 文件与公开版本核验

- **公开仓库**：`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`（Hugging Face / ModelScope 镜像一致）
- **实际使用文件**：`Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf`（单文件已包含全部 `911` 个张量：`120` 个 Routed MoE + `788` 个非 MoE）
- **精确字节数**：`16,614,736,160 B`（`15.47 GiB`）
- **SHA-256**：`9dfb9b4696d471f16497e8053fd209550858f3dd64ebee7e2572a6e76cfc54f5`

## 2. 分模块权重来源核查（按实际代码路径）

| 模块 / 文件 | 实际权重来源 | 代码加载路径与处理说明 |
|---|---|---|
| **40L Routed MoE** (`layers.0..39.mlp.experts`) | **ISTA GGUF** (`q3k_moe/`) | `Q3kExperts` + `pack_gsq_rco_q3k.py`：`Q2_0/Q2_K -> W2A8_G16`、`Q3_K -> W3A8_G16`、`L38 gate_up Q5_K -> W8_G32`（与 GGUF 反量化 `max_abs_diff = 0.0`） |
| **40L Attention** (`GDN + QSA`) | **ISTA GGUF** (`q3k_non_moe/`) | `IstaGgufCheckpoint` 读取 `blk.{i}.attn_qkv_gate`/`ssm_out`/`attn_{q,k,v,output}`（逆转 llama.cpp GDN 奇偶头重排），按每通道对称 INT8 打包为 `W8A8` |
| **40L Shared Expert** (`mlp.shared_expert.*`) | **ISTA GGUF** (`q3k_non_moe/`) | `blk.{i}.ffn_{gate,up,down}_shexp` (`Q8_0`) 反量化并打包为原生 FP16 NZ |
| **40L mHC / Router / Norm / Conv1d** | **ISTA GGUF** (`q3k_non_moe/`) | `blk.{i}.hc_*` (`Q8_0/F32`)、`ffn_gate_inp`、`ffn_gate_inp_shexp`、`ssm_conv1d`、`ssm_a`、`ssm_dt.bias`、`ssm_norm` |
| **LM Head** (`lm_head.weight`) | **ISTA GGUF** (`q3k_non_moe/`) | `output.weight` (`Q6_K`) 反量化并打包为 FP16 NZ (`970 MiB`) |
| **Embedding（图内 `draft_s3` 49,664 shortlist）** | **ISTA GGUF** (`q3k_non_moe/`) | `IstaGgufCheckpoint.tensor` 通过 `TensorSpan` 直接读取 `token_embd.weight.bin` (`BF16`) |
| **Embedding（端侧主机 `embeddings.bin`）** | **原始 BF16 HF 检查点** (`Qwen4-35B-A3B`) | `generate_weights.py --from-bf16`（或 `--emit-runtime-assets`）直接将 `embed_tokens.weight` (`BF16`) 导出为 `FP16` (`SHA-256: 76ae7ee5...`) |
| **PLE（图内 Layer 1 权重）** | **ISTA GGUF** (`q3k_non_moe/`) | `blk.1.ple_{key,value,conv1d,norm_key,norm_query,norm_conv}` |
| **PLE（端侧主机 `ple_fp8.bin` + `ple_meta.json`）** | **原始 BF16 HF 检查点** (`Qwen4-35B-A3B`) | `generate_weights.py --from-bf16` 按 128 分片全局 `BF16(amax / 448.0)` (`0.005126953125`) 流式量化导出为 `float8_e4m3fn` (`SHA-256: c7fc1c3c...`) |
| **MTP3 (`mtp.layers.0.*`)** | **原始 BF16 HF 检查点** (`Qwen4-35B-A3B`) | `Bf16MtpExperts` / `generate_weights.py --from-bf16` 直接将 `mtp.layers.0.mlp.experts.*` 按 `G=32` 50 步 MSE 网格量化为 `W4A8` `FRACTAL_Z` (`480 MiB`)，其余 29 个 `mtp.*` 张量由 `HfCheckpoint` 直接读取 BF16，**零 `--from-g128` 依赖** |
| **`rotary.bin`** | 确定性计算生成 | 由 `QsaAttention.rope_factors` 按 `config.json` 生成，与既有版本 SHA-256 (`880da6ea...`) 逐字节一致 |

## 3. 从 GGUF 到最终设备权重的完整执行命令

所有路径均参数化，按实际环境替换以下环境变量：

```bash
# 1. 环境与路径配置
export CANN_ENV=/path/to/cann-9.3.0/set_env.sh
export PYTHON_BIN=/path/to/python3            # 需含 torch, safetensors, numpy, protobuf
export COMPILER=/path/to/kinfer_ge_compile    # 支持 --export-air 的 GE 编译器
export REPO_DIR=/path/to/cann-local-lm
export QWEN4_DIR="${REPO_DIR}/cann_local_lm/models/qwen4"

export GGUF_FILE=/path/to/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf
export ISTA_EXTRACTED_DIR=/path/to/qwen4_q3k_extracted
export BF16_DIR=/path/to/Qwen4-35B-A3B-BF16            # 原始 BF16 HF 检查点（零 G128 依赖）
export WEIGHTS_DIR=/path/to/qwen4_bf16_runtime_assets  # 存放 embeddings.bin / ple_fp8.bin / ple_meta.json / MTP W4_G32
export OPP_DIR=/path/to/compiled_opp_out
export RUN_DIR=/path/to/compile_run
export PKG_DIR=/path/to/pkg_40l

# 2. 提取 ISTA-DASLab GGUF 张量（120 Routed MoE + 788 非 MoE）
"${PYTHON_BIN}" "${QWEN4_DIR}/extract_ista_gguf.py" \
  --gguf "${GGUF_FILE}" \
  --out-dir "${ISTA_EXTRACTED_DIR}"

# 3. 从原始 BF16 检查点直接生成端侧主机资产（embeddings.bin + ple_fp8.bin + ple_meta.json + MTP W4_G32）
OMP_NUM_THREADS=16 "${PYTHON_BIN}" -u "${QWEN4_DIR}/generate_weights.py" \
  --from-bf16 "${BF16_DIR}" \
  --output "${WEIGHTS_DIR}"

# 4. 编译全部自定义算子（含 moe_expert_swiglu_down_q3k_local_lm 与 moe_routed_swiglu_down_q3k_local_lm）
unset CMAKE_PREFIX_PATH ASCEND_AICPU_PATH ASCEND_OPP_PATH ASCEND_TOOLKIT_HOME ASCEND_HOME_PATH ASCEND_CANN_PACKAGE_PATH
source "${CANN_ENV}"
(cd "${QWEN4_DIR}/fused_ops" && bash build_ops.sh all)

# 5. 开启全部 7 项无损融合开关并编译 40L AIR=1 6 档单 OMC 包（零 --from-g128 依赖；--experts-root 亦可省略由图构建直接量化 MTP）
export QWEN4_FUSE_QSA_DECODE=1
export QWEN4_PLE_PREFILL_FUSED=4
export QWEN4_FUSE_QSA_GATE=1
export QWEN4_FUSE_GDN_W8_OUT=1
export QWEN4_FUSE_GDN_Z=1
export CANN_LM_QSA_PREFILL_APPEND_TOPK=1
export CANN_LM_QSA_PREFILL_PREPARE_COMPRESS=1

OMP_NUM_THREADS=16 "${PYTHON_BIN}" -u "${QWEN4_DIR}/build_qwen4_single_omc.py" \
  --model-root "${QWEN4_DIR}" \
  --bf16-dir "${BF16_DIR}" \
  --q3k-moe-dir "${ISTA_EXTRACTED_DIR}/q3k_moe" \
  --ista-non-moe-dir "${ISTA_EXTRACTED_DIR}/q3k_non_moe" \
  --embeddings "${WEIGHTS_DIR}/embeddings.bin" \
  --providers "${OPP_DIR}" \
  --compiler "${COMPILER}" \
  --cann-env "${CANN_ENV}" \
  --air \
  --mrope \
  --output "${RUN_DIR}" \
  --package-dir "${PKG_DIR}" \
  --layers all \
  --prefill-rows 2048 \
  --extra-prefill-rows 4096,128 \
  --draft-greedy-argmax \
  --build-draft-s3 \
  --context 262144 \
  --device-dir /data/local/tmp/qwen4_q3k_256k \
  --relocate-python "${PYTHON_BIN}"
# 可选默认关闭的 Tier-1 权重瘦身开关（总计节省 -419.9 MiB -> weight_0.weight 降至 ~15.85 GiB，零算子改动）：
#   --slim-tier1 （等价于同时开启 --slim-l38-w3g16 --slim-mtp-w4g128 --slim-mtp-qo-w8a8）
```

## 4. 最终生成产物清单及 SHA-256 校验值

全部 6 个 `.omc` 均通过 `aicpu = 0`、`libcpu_kernels.so = 0`、`weight_0` 外部权重引用 `= 1` 核验。

| 文件路径（相对 `pkg_40l/`） | 字节数 | SHA-256 |
|---|---:|---|
| `prefill.omc` (`S=2048`) | `6,188,590` | `d89226208847117a3fc90cb0f248db291970a455ceed39e99fd2e1bc609236a8` |
| `prefill_s4096.omc` (`S=4096`) | `6,124,295` | `5983f2e1d9e8221be012f098fdbd3b8afc3072bf93c32e061029a944f5e384e7` |
| `prefill_s128.omc` (`S=128`) | `6,155,236` | `166b78906fd876efb49b82f4879b301a5510461816c051bc7570c0b769607081` |
| `verify_s4.omc` (`S=4`) | `5,708,731` | `aae591145db414d52ebac2403224ea9cc6cb4b5efae9d146e28f7d1d7e8b7bff` |
| `draft_s3.omc` | `825,640` | `d824b3dbb034dd75addef7c64835236460c7b5d3b10d4e739dd1f7e2426b100e` |
| `draft_prefill.omc` | `283,732` | `788cacf83987cf0a57a60a67be07c76d8df555464f94ed70ac366851534c5574` |
| `weight/weight_0.weight` | `17,457,600,000` | `1b16e4f20224eeada5b2755d2a8454fd9f2f14af9a7f38d33171ca1b2842eddc` |
| `weight/SubGraph_6368c3009c03a4314ad4eeac384e03f8fed7c187a03c0b7dccea3784fdcb494b.weight` | `4,096` | `ad7facb2586fc6e966c004d7d1d16b024f5805ff7cb47c7a85dabd8b48892ca7` |
| `weight/SubGraph_b4ce8c9d6d5f7416c71e2af646f66d55888ea2557fdb8336aee96e14e4307f12.weight` | `4,096` | `ad7facb2586fc6e966c004d7d1d16b024f5805ff7cb47c7a85dabd8b48892ca7` |
| `weight/SubGraph_d4495808a9d22f393772163e431382a98220bcf46ddf94b2c84e4e063f75e15a.weight` | `4,096` | `ad7facb2586fc6e966c004d7d1d16b024f5805ff7cb47c7a85dabd8b48892ca7` |
| `weight/SubGraph_d4ce375f86fdec808be709ea3cc511d2cd91310cc9b5cd1492341885907a88f9.weight` | `4,096` | `ad7facb2586fc6e966c004d7d1d16b024f5805ff7cb47c7a85dabd8b48892ca7` |
| `weight/SubGraph_e7443ed98f882d91cf0d0acd9f87c674d62068326cbda0be314dc3e13d836f1c.weight` | `4,096` | `ad7facb2586fc6e966c004d7d1d16b024f5805ff7cb47c7a85dabd8b48892ca7` |
| `weight/SubGraph_f8581917ccea6ac24124fea6bb919738a44bacfb699e8c317dc56aa7bd9d43d9.weight` | `4,096` | `ad7facb2586fc6e966c004d7d1d16b024f5805ff7cb47c7a85dabd8b48892ca7` |
| `model.json` | `1,972` | `35ca5d4d5e08a0d88dd5837d59ece0ed7cfd2fb5ffc7dfda09b01a4342b5d92c` |
| `mtp_shortlist_ids.bin` | `198,656` | `7047f83f2665d8741205ae7cb4b7c8d6b2c29a2b8ae07575ee7927710d66c9c2` |
| `rotary.bin` | `67,108,864` | `880da6eac6e3b99ed617629c3e45f3d77c470e2dce121e6482b7a8db332fff65` |
| `weight_layout.json` | `152,434` | `57c8470f5f92f86fa98f529b6837f213a000915370347ba7532bf764488b898b` |

注：`embeddings.bin`、`ple_fp8.bin`、`ple_meta.json`、`tokenizer.json`、`vision.omc` 直接复用既有端侧交付包（未变动）。
