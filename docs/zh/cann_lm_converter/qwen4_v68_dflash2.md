# Qwen4-35B-A3B `v70` (`edgemoe-real-mobile@v0.2.0-preview.1`) 32K + DFlash2 (`cann_local_lm` 统一 API) 复现指南

本指南说明如何在 Kirin X90（32 GB UMA HarmonyOS PC）上从源码一键导出 **`v70`（`edgemoe-real-mobile@v0.2.0-preview.1`, `W3_G128 C=256` 无损片上解包 + P/D 解耦 8-OMC Tri-IP + 32K 上下文 `maxCtx=36,864`, `pd_state_gm=960 MiB`）** 的 **8 个 OMC**、**打包权重**、**Tokenizer / `model.json`**，并核对 **SHA-256** 后通过 `cann_local_lm` 统一 C/C++ API 与 `cllm` CLI 运行推理。

> 完整 32K 真机实测与多版本横向对比（`v70 preview.1 32K` vs `v68 32K` vs `v68 16K` vs 同事版 `develop1218 U2 PR #39`）请见 [qwen4_v70_preview1_32k_report.md](./qwen4_v70_preview1_32k_report.md)。

---

## 一、一键导出 8 个 `v70` 离线 OMC 模型（CANN 9.3.0 / `KirinX90` + 静态安全审计）

```bash
source /path/to/cann-9.3.0/set_env.sh
chmod +x cann_local_lm/converter/qwen4_v68/export_omc.sh

# 一键编译并导出全部 8 个 32K OMC（自动清理 ~/atc_data/kernel_cache 并逐一执行 audit_dav_l300_omc.py）
bash cann_local_lm/converter/qwen4_v68/export_omc.sh \
    --out-dir ./out_v70_omc_32k \
    --target all32k

# 如需与上游 v0.2.0-preview.1 比特对齐的 16K 版本（maxCtx=18,432, pd_state_gm=864 MiB）
bash cann_local_lm/converter/qwen4_v68/export_omc.sh \
    --out-dir ./out_v70_omc_16k \
    --target all16k
```

导出产物与真机验证 SHA-256（全部通过 `audit_dav_l300_omc.py` 0 报错；完整清单见 [examples/test_engine/qwen4_v68/SHA256SUMS.txt](../../../examples/test_engine/qwen4_v68/SHA256SUMS.txt)）：

| 产物文件名 | 大小 (Bytes) | 用途 | SHA-256 |
|---|---:|---|---|
| `dec70_full41_s1_s8_32k.omc` | `700,922` | Target 40L+LM Decode/Verify (`S=1..8`, `W3_G128` + Wave-B Async PLE + 9C CPU MoE) | `43fcc29804225349752bfd6beacd0686793ef3a15d6e5d94aa62d7d1886e84b7` |
| `dec70_df2_5l_32k.omc` | `173,984` | 独立 5 层 DFlash2 6-input 融合 Draft LM (`B=6/8` + `Selector Q8`) | `c5cd42fa9cc05eab8f41f904f9abdb6a73cc02c30ca0a70c55e8bf2cd928af02` |
| `pf70_hc_ap_32k.omc` | `190,372` | Prefill OMC 1: Layer-1 PLE + Attention mHC + BA + AP (`M64×2`) | `7b66135efa0c6c049ecbce976a0d71714042059d382706939c54facc14e126b1` |
| `pf70_gdn_ao_32k.omc` | `134,522` | Prefill OMC 2: Chunk64 WY GDN + AO（3-IP 协同） | `b06bcfa130075de1c394df0457bc53d5068d83d6302f89514e6189cab3cfcb1e` |
| `pf70_qsa_ao_32k.omc` | `284,544` | Prefill OMC 3: Wave-8c 零气泡 FlashAttn2 QSA（Dense/Sparse）+ AO | `c1da784371c3075c6e8a91018307ec5011e0f7559fc498279bd0b881bd4ce348` |
| `pf70_ffn_moe_32k.omc` | `1,374,235` | Prefill OMC 4: W8 Shared `fuse_tail0` + `W3_G128` 路由专家窗口 | `017878c88cafbf1d28eaeeca92d2b259ad05e2f2b79682ed14e1f0b39dc4a956` |
| `pf70_df2_ctx_32k.omc` | `143,163` | Prefill OMC 5: 批量 DFlash2 上下文环缓注入 (`2048`-slot wrap) | `c8162244e7b5a413e461f8f7dbdd03d68b76e902c2e552aea56dd665d7eaaf87` |
| `pf70_outhc_lm.omc` | `71,446` | Prefill OMC 6: 终态 OutputHC + `248,320` 词表 LM-Head | `995592ad740913570ce86906a59a15476dc57efc453772cf615aab4f8ed8ee75` |

对应 12 个内核源码与 ISA 头文件位于 `cann_local_lm/converter/qwen4_v68/kernels/`，通过 `-DV70_CTX_32K=1` 开关在 **16K (`864 MiB`)** 与 **32K (`960 MiB`)** 布局间零拷贝切换（完整 SHA-256 见 `SHA256SUMS.txt`）。

---

## 二、一键导出打包权重、Tokenizer 与 `model.json`

### 模式 A：`t57_w8`（`t00574080` `flexada-stream-packed/v4` + `DFlash2 w4g128_final`，推荐）

```bash
chmod +x cann_local_lm/converter/qwen4_v68/export_weights.sh

bash cann_local_lm/converter/qwen4_v68/export_weights.sh \
    --mode t57_w8 \
    --t57-dir  /mnt/e/models/t00574080/Qwen4_35B_A3B \
    --qwen-dir /mnt/e/models/Qwen/Qwen4-35B-A3B \
    --df2-dir  /mnt/e/models/t00574080/dflash2_qwen4_35b_a3b_t00574080_w4g128_final \
    --out-dir  ./out_v68_weights_t57 \
    --device-root /data/local/tmp/qwen4_v68
```

### 模式 B：`w8_g256`（AutoRound SymW4 + W8_G256 `ver=4` + `B=1024` 快速 Prefill）

```bash
bash cann_local_lm/converter/qwen4_v68/export_weights.sh \
    --mode w8_g256 \
    --qwen-dir /mnt/e/models/Qwen/Qwen4-35B-A3B \
    --ar-dir   /mnt/e/models/AutoRound/Qwen4-35B-A3B-W4A16-AutoRound \
    --out-dir  ./out_v68_weights_w8 \
    --device-root /data/local/tmp/qwen4_v68
```

核心权重产物 SHA-256 核查锚点（全部 41 Bank 见 `examples/test_engine/qwen4_v68/SHA256SUMS.txt`）：

| 文件 | 大小 (Bytes) | SHA-256 |
|---|---:|---|
| `t57_v66/df2_t00574080_aw4g128_bank.bin` | `147,574,784` | `12fe0cc190cb1c81c73922386509fa6003200aa9e1429ddf3857fd783ce554bf` |
| `t57_v66/df2_t00574080_fp32_aux.bin` | `431,104` | `e8bc0603437774640c46f3c32fa52021b7e9c021840ce18447f5001dac741852` |
| `t57_v66/df2_t00574080_selector_q8.bin` | `129,126,464` | `59a59a2b1220db3b996cdf0673688591a04bc5d5e1adbf6d755b6fd7302de049` |
| `t57_w8/t57_sparse_indexer.bin` | `15,861,824` | `d5eaf46ea18a2d9fe2f66b8ce2deb948c6d0c2efeca895dc142e4bee63e3e98b` |
| `ar_ple_meta.bin` | `304` | `255ce54f49cadf8b34c2fb28c33b20ad2ad14bce1c74e5c224534a298fbfe38c` |
| `ar_ple_fp8_index_device.json` | `37,375` | `8006547aa282019e8ffd6c7c8ff5be1f84de1bd6a1c685352e32b5e77edbc1fe` |
| `t00574080_v66/ar_toc.bin` (`ver=3`) | `6,144` | `42778ac6940375d283989809c4a7c902a18bf71c87921c9242b3bc93b950570f` |
| `w8_g256/ar_toc.bin` (`ver=4`) | `6,144` | `2cf3981405ad05300fbafaa7d34d915e5c51d004f0975cd39c5a3a0cb4f3ec96` |

> 导出脚本结束时会在目标目录自动生成 `SHA256SUMS_WEIGHTS.txt`，同事可直接用 `sha256sum -c` 比对。

---

## 三、构建 OHOS `libcann_lm_engine.so` 并通过统一 API / `cllm` 运行

1. **构建引擎库**：沿用仓库现有 OHOS 交叉编译入口（`cann_local_lm/engine/ohos/CMakeLists.txt` 已自动开启 `-DV70_CTX_32K=1 -fexceptions -ffp-contract=off`，编入 `dec70_runtime.cpp`、`qwen4_session_ohos.cpp`、`qwen4_v68_runner.cpp`、`qwen4_pipeline.cpp` 并链接 `neural_network_core` 与 `ohcrypto`）：

   ```bash
   bash scripts/build_ohos.sh   # 产物为 libcann_lm_engine.so + libc++_shared.so
   ```

2. **推送产物到设备 `/data/local/tmp/qwen4_v70/`**（含 8 个 32K `.omc`、`t00_w3_g128_v70/` 或 `w8_g256/`、`df2_bf16_*` / `df2_selector_codebooks_q8.bin`、`ar_sparse_indexer.bin`、共享 `ar_embed_f16.bin` / `ar_ple_meta.bin` / `ar_ple_fp8_index_device.json` / `model-fp8-ple-*.safetensors`、`tokenizer.json`、`model.json`、`testcase.json`）。
3. **统一 API / `cllm` 调用**：

   ```bash
   cllm generate --config examples/test_engine/qwen4_v68/testcase.json \
       --prompt "The capital of France is"
   cllm chat --config examples/test_engine/qwen4_v68/testcase.json
   ```

   所有底层 `CANN_LMEngine_ExecutorCreate` / `ContextCreate` / `ExecutorSetContext` / `ExecutorGenerate` / `ExecutorGenerateAsync` 均自动通过 `model_config.model_type = "qwen4_v70"`（同时向后兼容 `"qwen4_v68"`）路由到 `Qwen4Full41PipelineExecutor` + `Qwen4V70Runner`（`Qwen4V68Runner` 别名）。

---

## 四、HAD-W32（KirinX90 32 GB UMA）32K 真机参考指标（`W3_G128` 13.54 GiB）

完整评测与对比见 [qwen4_v70_preview1_32k_report.md](./qwen4_v70_preview1_32k_report.md)：

- **8K Dense（7 题均值 `L=7,700T`）**：Prefill 计算纯耗时 **`10.55 s`（`729.7 tok/s`）**（热 PLE `11.07 s / 701.7 tok/s`，冷盘 PLE 均值 `13.06 s / 589.8 tok/s`，最快 `8K-IF-001` `11.64 s / 642.7 tok/s`），Decode（`B=8 Sel` + Wave-B Async PLE + 9C CPU MoE）单题峰值 **`92.06 tok/s`**（`8K-CODE-001_sparse`）；
- **16K / 24K / 32K NIAH（Dense QSA）**：Prefill **`30.04 s (545.3 tok/s)` / `48.27 s (509.2 tok/s)` / `69.60 s (470.8 tok/s)`**（剔除冷 PLE 为 `26.06 / 43.06 / 62.94 s`），较 `v68 32K` 提速 **`1.94× ~ 2.05×`**；16K/24K `B=6` Decode 提速至 **`32.89 / 29.85 tok/s`**（16K 反超 `v68 32K`）；9 / 9（100%）精确召回密钥；
- **长思考闭合与稳定性**：全套 18 / 18 轮均自然 EOS 闭合（`8K-MATH-015__high` 在 `2,759T` 正常闭合答对）；**`MaxIon = 15.70 GiB`** 恒定零泄漏，**`MinAvail = 8.29–9.13 GiB`**（高于 `>= 5.5 GiB` 硬门禁 `+2.79 GiB`）。
