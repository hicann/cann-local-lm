# Qwen4-35B-A3B Zero-Min Symmetric W3W4_G64 (S3d & U1-16G) X90 256K 复现说明

本文档记录 `PR #34`（`feat/qwen4-w3w4-g64-40l`）从官方 `Qwen4-35B-A3B` BF16 检查点到 Kirin X90 (`dav-l300`) 6 档 `AIR=1` 单 OMC 端侧交付包的完整权重来源、构建命令、产物 SHA-256 清单与 40L 真机实测数据。

## 1. 方案概览（`S3d` 18G 与 `U1` 16.4G）

- **核心思想**：去除非对称量化中的 `min` 偏置项，对 40 层 Routed MoE 采用 `G=64` 零最小对称打包，并在单一双算子对内通过 `TK` 控制混合精度：
  - **`S3d`（`weight_0 = 17.995 GiB`）**：`--w4-gu-layers 0,1,2,3,6,7,9,12,14,38`，30 层 `Gate+Up W3_G64 (TK=0)` + 10 层 `Gate+Up W4_G64 (TK=1)`，40 层 `Down W4_G64`；A5 100q 离线精度 `60.44 / 64.97`。
  - **`U1`（`weight_0 = 16.4007 GiB`）**：`--u1-16g`（等价 `--w4-gu-layers 0,1,2,3,7,9,38 --w3-dn-layers 4-6,8,10-37,39`，`12.8438 GiB` MoE）配合可选瘦身开关 `--slim-lm-head-w8a8 --slim-mtp-w4g128 --slim-mtp-qo-w8a8`，Prefill 支持 `W3W3_G64 (TK=3)`、Decode 支持 `W3W3_G64 (TK=2)`，单文件体积再降 `-1.594 GiB`。
- **双单算子扁平目录**：
  - `cann_local_lm/models/qwen4/fused_ops/moe_routed_swiglu_down_w3w4g64_local_lm/`（Prefill R3 + `TK=3` `W3W3_G64`）
  - `cann_local_lm/models/qwen4/fused_ops/moe_expert_swiglu_down_w3w4g64_local_lm/`（Decode R3c + `TK=2` `W3W3_G64`，5/5 0-ULP）

## 2. 分模块权重来源核查（零 `--from-g128` 依赖）

| 模块 / 文件 | 实际权重来源 | 代码加载路径与处理说明 |
|---|---|---|
| **40L Routed MoE** (`layers.0..39.mlp.experts`) | **官方 BF16 HF 检查点** (`Qwen4-35B-A3B`) | `pack_sym_w3_w4.py`（`--scheme s3a_bf16_w3w4_g64`，支持 `--w4-gu-layers` 与 `--w3-dn-layers` / `--u1-16g`） |
| **40L Attention** (`GDN + QSA`) | **官方 BF16 HF 检查点** (`Qwen4-35B-A3B`) | 按每通道对称 INT8 打包为 `W8A8` |
| **40L Shared Expert / mHC / Router / Norm / Conv1d** | **官方 BF16 HF 检查点** (`Qwen4-35B-A3B`) | `HfCheckpoint` 直接读取并打包进 `weight_0.weight` |
| **LM Head** (`lm_head.weight`) | **官方 BF16 HF 检查点** (`Qwen4-35B-A3B`) | 默认 FP16 NZ；开启 `--slim-lm-head-w8a8` 时按对称每通道 W8A8 走 `GemvW8a8LocalLM` |
| **Embedding（端侧主机 `embeddings.bin`）** | **官方 BF16 HF 检查点** (`Qwen4-35B-A3B`) | `generate_weights.py --from-bf16` 直接将 `embed_tokens.weight` (`BF16`) 导出为 `FP16` |
| **PLE（端侧主机 `ple_fp8.bin` + `ple_meta.json`）** | **官方 BF16 HF 检查点** (`Qwen4-35B-A3B`) | `generate_weights.py --from-bf16` 流式量化导出为 `float8_e4m3fn` |
| **MTP3 (`mtp.layers.0.*`)** | **官方 BF16 HF 检查点** (`Qwen4-35B-A3B`) | `Bf16MtpExperts` 直接量化为 `W4A8` `FRACTAL_Z`（默认 `G=32`，`--slim-mtp-w4g128` 切换 `G=128`） |
| **`rotary.bin`** | 确定性计算生成 | 由 `QsaAttention.rope_factors` 按 `config.json` 生成 |

## 3. 从官方 BF16 到最终设备权重的完整执行命令

所有路径均参数化，按实际环境替换以下环境变量：

```bash
# 1. 环境与路径配置
export CANN_ENV=/path/to/cann-9.3.0/set_env.sh
export PYTHON_BIN=/path/to/python3            # 需含 torch, safetensors, numpy, protobuf
export COMPILER=/path/to/kinfer_ge_compile    # 支持 --export-air 的 GE 编译器
export REPO_DIR=/path/to/cann-local-lm
export QWEN4_DIR="${REPO_DIR}/cann_local_lm/models/qwen4"

export BF16_DIR=/path/to/Qwen4-35B-A3B-BF16
export WEIGHTS_DIR=/path/to/qwen4_bf16_runtime_assets
export OPP_DIR=/path/to/compiled_opp_out

# 2. 从官方 BF16 生成端侧主机资产（embeddings.bin + ple_fp8.bin + ple_meta.json + MTP W4_G32）
OMP_NUM_THREADS=16 "${PYTHON_BIN}" -u "${QWEN4_DIR}/generate_weights.py" \
  --from-bf16 "${BF16_DIR}" \
  --output "${WEIGHTS_DIR}"

# 3. 编译全部自定义算子（含 moe_expert_swiglu_down_w3w4g64_local_lm 与 moe_routed_swiglu_down_w3w4g64_local_lm）
unset CMAKE_PREFIX_PATH ASCEND_AICPU_PATH ASCEND_OPP_PATH ASCEND_TOOLKIT_HOME ASCEND_HOME_PATH ASCEND_CANN_PACKAGE_PATH
source "${CANN_ENV}"
(cd "${QWEN4_DIR}/fused_ops" && bash build_ops.sh all)

# 4. 开启全部 8 项无损融合开关
export QWEN4_FUSE_QSA_DECODE=1
export QWEN4_PLE_PREFILL_FUSED=4
export QWEN4_FUSE_QSA_GATE=1
export QWEN4_FUSE_GDN_W8_OUT=1
export QWEN4_FUSE_GDN_Z=1
export QWEN4_FUSE_QKV_CONV_PIPELINE=1
export CANN_LM_QSA_PREFILL_APPEND_TOPK=1
export CANN_LM_QSA_PREFILL_PREPARE_COMPRESS=1
```

### 3.1 `U1-16G`（默认推荐一键复现，`weight_0 = 16.4007 GiB`）

`pack_sym_w3_w4.py` 默认即启用 `U1-16G`（`7L W4W4_G64 + 33L W3W3_G64`）；`build_qwen4_single_omc.py` 在传入 `--w3w4-g64-moe-dir` 且未指定 `--s3d` / `--no-u1-16g` 时默认开启 `U1-16G` 全套配置（`--u1-16g` + `--slim-lm-head-w8a8` + `--slim-mtp-w4g128` + `--slim-mtp-qo-w8a8`），无需额外参数即可直接复现：

```bash
export U1_MOE_DIR=/path/to/qwen4_w3w4_g64_u1_moe
export U1_RUN_DIR=/path/to/compile_run_u1_40l
export U1_PKG_DIR=/path/to/pkg_40l_u1

# 1) 默认即走 U1-16G 权重打包（0,1,2,3,7,9,38 Gate+Up W4；4-6,8,10-37,39 Down W3）
"${PYTHON_BIN}" -u "${QWEN4_DIR}/pack_sym_w3_w4.py" \
  --bf16-dir "${BF16_DIR}" \
  --out-dir "${U1_MOE_DIR}" \
  --layers all --workers 8 --threads 8

# 2) 默认即走 U1-16G 全套编译（含 W8A8 lm_head + G128/W8A8 MTP 瘦身）
OMP_NUM_THREADS=16 "${PYTHON_BIN}" -u "${QWEN4_DIR}/build_qwen4_single_omc.py" \
  --model-root "${QWEN4_DIR}" --bf16-dir "${BF16_DIR}" \
  --w3w4-g64-moe-dir "${U1_MOE_DIR}" \
  --embeddings "${WEIGHTS_DIR}/embeddings.bin" \
  --providers "${OPP_DIR}" --compiler "${COMPILER}" --cann-env "${CANN_ENV}" \
  --air --mrope --output "${U1_RUN_DIR}" --package-dir "${U1_PKG_DIR}" \
  --layers all --prefill-rows 4096 --extra-prefill-rows 128 \
  --draft-greedy-argmax --build-draft-s3 --context 262144 \
  --device-dir /data/local/tmp/qwen4_u1_16g_256k --relocate-python "${PYTHON_BIN}"
```

### 3.2 可选对照：`S3d`（`17.995 GiB`，显式传入 `--s3d`）

```bash
export S3D_MOE_DIR=/path/to/qwen4_w3w4_g64_s3d_moe
export S3D_RUN_DIR=/path/to/compile_run_s3d_40l
export S3D_PKG_DIR=/path/to/pkg_40l_s3d

"${PYTHON_BIN}" -u "${QWEN4_DIR}/pack_sym_w3_w4.py" \
  --bf16-dir "${BF16_DIR}" \
  --out-dir "${S3D_MOE_DIR}" \
  --s3d \
  --layers all --workers 8 --threads 8

OMP_NUM_THREADS=16 "${PYTHON_BIN}" -u "${QWEN4_DIR}/build_qwen4_single_omc.py" \
  --model-root "${QWEN4_DIR}" --bf16-dir "${BF16_DIR}" \
  --w3w4-g64-moe-dir "${S3D_MOE_DIR}" --s3d \
  --embeddings "${WEIGHTS_DIR}/embeddings.bin" \
  --providers "${OPP_DIR}" --compiler "${COMPILER}" --cann-env "${CANN_ENV}" \
  --air --mrope --output "${S3D_RUN_DIR}" --package-dir "${S3D_PKG_DIR}" \
  --layers all --prefill-rows 4096 --extra-prefill-rows 128 \
  --draft-greedy-argmax --build-draft-s3 --context 262144 \
  --device-dir /data/local/tmp/qwen4_w3w4_g64_256k --relocate-python "${PYTHON_BIN}"
```

## 4. 最终生成产物清单及 SHA-256 校验值

全部 6 档 `.omc` 均通过 `aicpu = 0`、`libcpu_kernels.so = 0` 与共享 `weight_0.weight` 外部权重引用核验。

### 4.1 `S3d` 40L 交付产物（`weight_0.weight = 17.995 GiB`）

| 文件路径（相对 `pkg_40l_s3d/`） | 字节数 | SHA-256 |
|---|---:|---|
| `prefill.omc` (`S=2048`) | `5,872,747` | `cdcc8f499e7c3433679cb0fca275dfd39583820f3efb7bd40cc37ea298757286` |
| `prefill_s4096.omc` (`S=4096`) | `5,808,269` | `e8f37c7846f95a9e2dadeda58bc39455f775882b9b26f3d35a46e0128120b05f` |
| `prefill_s128.omc` (`S=128`) | `5,842,587` | `48adc29b3d0bc0bda72561855d0782cfaca2b73e39862fcf23cc252149899486` |
| `verify_s4.omc` (`S=4`) | `5,127,657` | `c98b2dfa63ad98d6e07e2580e491771983e4c9fdd6d541eb112b7befbea4ef35` |
| `draft_s3.omc` | `826,658` | `ee7828f2e7361cb333f3a6abf901e4935d8a2f0e6e6c54b4b87d7145b4fd4a52` |
| `draft_prefill.omc` | `283,924` | `a1db6b5c0bdcc6ab1f14d746f7e119c62f0cf4306c29c4c9b9bc32abcfaa0cfa` |
| `weight/weight_0.weight` | `19,321,968,128` | `9bd793b3823cc3e3239db5f69ea911c875904df7f9b127962129e8b4ed92f01b` |
| `model.json` | `1,972` | `35ca5d4d5e08a0d88dd5837d59ece0ed7cfd2fb5ffc7dfda09b01a4342b5d92c` |
| `mtp_shortlist_ids.bin` | `198,656` | `7047f83f2665d8741205ae7cb4b7c8d6b2c29a2b8ae07575ee7927710d66c9c2` |

### 4.2 `U1` 40L 交付产物（`weight_0.weight = 16.4007 GiB`）

| 文件路径（相对 `pkg_40l_u1/`） | 字节数 | SHA-256 |
|---|---:|---|
| `prefill.omc` (`S=2048`) | `5,939,193` | `613aeec62b68f0a67759c0195ff32aa034b0db63ea43b9996da5e7905f584f3f` |
| `prefill_s4096.omc` (`S=4096`) | `5,874,715` | `dc840ec81331979835bdfd9b826dcc2d67ff8f5be6e4c9cbda63dc12b1eddef6` |
| `prefill_s128.omc` (`S=128`) | `5,908,777` | `8f22e0793a9c63213b1dcf6aa287a7159a37175d8290cfc2dd42f9a44f4a18ad` |
| `verify_s4.omc` (`S=4`) | `5,193,617` | `c42f58b3775e52978e38974dc3405c95668ee46e442544f93feff1e60014db87` |
| `draft_s3.omc` | `856,419` | `578375059787f02e5e3af48c51629d26c8271234ab547d2884a527bde7791310` |
| `draft_prefill.omc` | `283,924` | `f73ef494553538ddc42eaabaef849c8c41bd024ad110f972d6214e9498a78dfb` |
| `weight/weight_0.weight` | `17,610,111,488` | `0c4ae206458a0f13fd7a57fe8f5411a97234cbd45608ef468b51e01bb7522120` |
| `model.json` | `1,972` | `35ca5d4d5e08a0d88dd5837d59ece0ed7cfd2fb5ffc7dfda09b01a4342b5d92c` |
| `mtp_shortlist_ids.bin` | `198,656` | `7047f83f2665d8741205ae7cb4b7c8d6b2c29a2b8ae07575ee7927710d66c9c2` |

## 5. Kirin X90 40L 整网真机实测结果（`S3d`, 1270 MHz 锁定）

全部 5/5 门禁用例通过（`0` trap、`0` OOM、答案准确流畅）：

| 测试用例 | 输入 -> 输出 | Prefill | Decode | 内存水位 (`MemAvailable` / DMA) |
|---|---|---|---|---|
| `gate0_short` | 短题算术 | `485.7 ms` | 准确输出 `"4."` | `MEM_AFTER_INFER = 3.63 GiB` |
| `8K-MATH-031` | `7,557 -> 256 tok` | `15,372.6 ms` (`491.6 tok/s` Wall) / **`14,125.5 ms` (`535.0 tok/s` FORP)** | **`33.3 tok/s` Eng / `32.84 tok/s` Wall** (`tau=2.602`, `avg_verify_s4=70.164 ms`, `avg_draft_3=5.736 ms`, `pld_hits=55`) | `AFTER_LOAD=6.10 GiB`, `AFTER_INFER=3.45 GiB`, `peak_DmaHeap=22.12 GiB` |
| `holdout_off` | `7,797 -> 16 tok` | `14.95 s` (`521.6 tok/s`) | `22.3 tok/s`（准确输出协议答案） | — |
| `holdout_high` | `7,796 -> 105 tok` | `15.15 s` (`514.5 tok/s`) | `30.1 tok/s`（准确输出协议答案） | — |

- **`1270 MHz` FORP 逐算子拆解（`21,057/21,057 >= 1270 MHz` PASS）**：
  - `verify_s4` 纯 NPU **`66.731 ms`**（较 PR #26 W4A8 `61.386 ms` 仅差 `+5.35 ms` / `+8.7%`，较初版 Q3_K `121.58 ms` 提速 **`1.82×`**）；其中 `moeexpertswigludownw3w4g64locallm` 为 **`20.214 ms`**（`505.4 µs/层`，占比 `30.3%`）。
  - `prefill.omc` (`S=2048`) 纯 NPU **`3,561.181 ms/chunk`**；其中 `moeroutedswigludownw3w4g64locallm` 为 **`1,863.712 ms`**（`46.593 ms/层`，占比 `52.3%`）。
  - `draft_s3 = 11.366 ms`、`draft_prefill = 26.338 ms`。

## 6. Kirin X90 40L 整网真机实测结果（`U1-16G`, 1270 MHz 锁定）

在 Kirin X90 (`3QC0225430000290`, 32 GB UMA) 实测 **5/5 冒烟通过**（`0` trap、`0` OOM、答案准确流畅），A5 100q 离线精度 **`58.38 / 62.33`**：

| 指标 | `U1-16G` 40L Kirin X90 实测值 |
|---|---|
| **统一权重 `weight_0.weight`** | `17,610,111,488 B`（`16.4007 GiB`），SHA-256: `0c4ae206458a0f13fd7a57fe8f5411a97234cbd45608ef468b51e01bb7522120` |
| **内存水位与峰值 DMA** | `MEM_AFTER_LOAD = 7.86–7.92 GiB`，`MEM_AFTER_INFER = 5.16–5.26 GiB`，`peak_DmaHeap = 20.52 GiB` |
| **8K Prefill** | **`17.02 s`** / **`444.0 tok/s`** |
| **8K Decode** | **`32.2 tok/s` Engine** / **`31.94 tok/s` Wall** |
| **A5 100q 离线精度** | `58.38 / 62.33` |
| **端侧冒烟门禁** | X90 **5/5 PASS**（`0` trap、`0` OOM） |

- **`1270 MHz` FORP 逐算子拆解（`U1-16G`）**：
  - `prefill.omc` (`S=2048`) 单块 **`4.450 s`**；其中 `moeroutedswigludownw3w4g64locallm` 为 **`56.59 ms/层`**。
  - `verify_s4` 纯 NPU **`67.867 ms`**；其中 `moeexpertswigludownw3w4g64locallm` 为 **`639.8 µs/层`**。
  - `draft_s3 = 10.330 ms`。

### 6.1 `U1-16G` 官方 100 题 `@4096` 双 Kirin X90 真机实测成绩单

- **真机环境与一致性**：双 Kirin X90 并行实测（`3QC0225430000290` 覆盖 `0..54` + `013917249A004528` 覆盖 `50..99`，5 题重叠 **5/5 逐字一致**），100/100 计分，`0` truncated / `0` empty / `0` infra_error / `0` OOM。
- **综合得分**：**Macro `60.56` / Micro `66.18`**
  - 对比 BF16 基线（`59.66 / 64.40`）：**`+0.90 / +1.78 pp`**
  - 对比 PR #26 W4A8 基线（`58.27 / 61.82`）：**`+2.29 / +4.36 pp`**
  - 高于 A5 仿真（`58.38 / 62.33`）
- **8 场景明细**：

| 场景 | 多语言 | 编程 | 知识问答 | 搜索Agent | 长上下文 | 指令遵循 | 数学逻辑 | 通用Agent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`U1-16G` 真机得分** | `82.32` | `77.78` | `70.83` | `70.50` | `70.37` | `57.14` | `55.56` | `0.00` |

- **全 100 题双机逐题合并实测速度与内存汇总**（两台 Kirin X90 均具完整逐题 `prefill_ms` / `decode_ms` / `mem_avail_mib` 服务端实测日志，`100/100` 完整对齐，`0` OOM）：

| 统计维度 | 机 1 (`3QC0225430000290`, `0..49`) | 机 2 (`013917249A004528`, `50..99`) | 全 100 题双机合并 |
|---|---:|---:|---:|
| **题数 / 均输入 / 均输出 (tok)** | `50` / `7,723.2` / `374.8` | `50` / `7,756.9` / `69.6` | **`100` / `7,740.1` / `222.2`** |
| **TTFT 均值 (s)** | `18.06 s` | `13.62 s` | **`15.84 s`** |
| **Prefill 加权 / 算术均值 / 中位数 (tok/s)** | `427.61` / `427.63` / `426.06` | `569.63` / `569.79` / `568.89` | **`488.66` / `498.71` / `499.75`** |
| **Decode 全量加权 (`ct-1` / `ct` 口径, tok/s)** | `32.95` / `33.04` | `29.51` / `29.94` | **`32.37` / `32.51`** |
| **Decode `>=64 tok` 加权 / 算术均值 (tok/s)** | `33.26` / `32.62` (`19` 题) | `30.49` / `31.02` (`11` 题) | **`32.84` / `32.03`** (`30` 题) |
| **端到端总耗时 / 单题均值** | `1,509.36 s` / `30.19 s/题` | `798.70 s` / `15.97 s/题` | **`2,308.06 s` / `23.08 s/题`** |
| **可用内存谷值 (`vision=0` / `vision=1`)** | `4.39 GiB`（`0..54` 谷值 `4.31 GiB`） / — | `4.22 GiB` / `4.19 GiB` | **`4.22 GiB`**（`4.22–5.28 GiB`） / **`4.19 GiB`** |

- 5 题重叠（`50..54`）双机 **5/5 逐字一致**，机 2 端到端耗时较机 1 快 `1.23–1.33×`（如 `8K-MATH-031` `22.73 s` vs `28.03 s`）。
- 8K 单题标定双机均值：Prefill **`515.4 tok/s`**（机 1 `444.0` / 机 2 `586.7`）、Decode **`34.1 tok/s`**（机 1 `32.2` / 机 2 `36.0`）。

- **零改量化内存峰值优化（默认 `4096+128` 双档 + 回合末页缓存释放 + `MADV_RANDOM`）**：
  - `scripts/repro_qwen4_x90_256k.sh` 默认 `PREFILL_ROWS=4096`、`EXTRA_PREFILL_ROWS=128`（消除 `2048` + `4096` 双份大 Prefill workspace，保留环境变量可随时切 `PREFILL_ROWS=2048 EXTRA_PREFILL_ROWS=128`）；
  - `PleEmbeddingTable::Reset()` 与 `TextEmbedding::AdviseDropPageCache()` 在回合末通过 `POSIX_FADV_DONTNEED` 释放 `ple_fp8.bin` 与 `embeddings.bin` 冷文件页缓存，并将 `embeddings.bin` `mmap` 设为 `MADV_RANDOM` 避免大块顺序预读；
  - Kirin X90 真机实测（`3QC0225430000290`，4/4 组 `256/256` 逐字一致、`0` trap、`0` OOM）：`4096+128` 省 `-0.27 GiB` DMA 且保持 `542.2 tok/s` Prefill / `33.18 tok/s` Decode，6 轮连续推理 `MemAvailable` 稳定不掉。

## 7. 性能、内存与精度统一评测入口（PR #35 `scripts/bench/`）

性能、内存水位、FORP 逐算子拆解及三档精度（`5q` 小测 / `100q` 中测 / `267q` 8K 评测）已统一收口至 PR #35 的 `scripts/bench/` 评测套件（本分支聚焦 `U1-16G` 算子、打包、编译与复现入口）：

- **性能与内存水位**：`scripts/bench/bench_perf_mem.py`
- **锁频 FORP 逐算子拆解**：`scripts/bench/forp_profiler.py`
- **三档精度评测（支持分片并行与重叠校验）**：`scripts/bench/bench_accuracy.py`（`--tier 5q|100q|267q`）

```bash
# 端侧服务启动后，使用 PR #35 统一入口执行性能/内存与三档精度评测
python3 scripts/bench/bench_perf_mem.py --help
python3 scripts/bench/forp_profiler.py --help
python3 scripts/bench/bench_accuracy.py --tier 100q --base-url http://127.0.0.1:11449/v1 --dataset /path/to/text_7k_8k_100q.jsonl
```
