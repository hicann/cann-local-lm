# Qwen4-35B-A3B KirinX90 v70 (`edgemoe-real-mobile@v0.2.0`) Engine Integration

本目录将 `edgemoe-real-mobile@v0.2.0`（Tag `9c89e77`, runtime `0e950fb`）的 **v70 P/D 解耦 9-OMC Tri-IP + `FlexAda AW4_B128/W3_G128` + `KV4_HAD16` 256K + 常驻 `FreeLong` + `N-gram Pre-Match` + 独立 `dec70_ar_s1` + HAD-W24 `C=144` 无损 `O_DIRECT` 卸载** 架构完整集成到 `cann_local_lm` 统一 C/C++ Engine API 下。

## 架构概览

- **双路径共存入口**：`EngineExecutor` 仅在 `model_type` 显式为 `qwen4_v70`/`qwen4_v68`/`qwen4_full41`/`qwen4_dflash2` 或 `model_config` 包含 `v70_config`/`v68_config` 时路由到 `Qwen4Full41PipelineExecutor`，保证既有 `develop1218` / `256K Megakernel` 的 `"model_type": "qwen4"` 路径完全不受影响。
- **P/D 解耦 9-OMC 引擎（统一 `pd_state_gm = 864 MiB` + 256K `KV4_HAD16`）**：
  - **Prefill（6 OMC，Tri-IP NPU + 12T CPU + Maleoon 916）**：`pf70_hc_ap.omc`、`pf70_gdn_ao.omc`、`pf70_qsa_ao.omc`（支持 256K `KV4` `subMode 5/6`）、`pf70_ffn_moe.omc`（zero-`M_MTE1` 流水线）、`pf70_df2_ctx.omc`、`pf70_outhc_lm.omc`。
  - **Decode（3 OMC）**：
    - `dec70_full41_s1_s8.omc`（47 输入 Mega-OMC，Target+DF2 双执行器乒乓 + Wave-B 异步 PLE + 9 核 CPU MoE 协同）
    - `dec70_df2_5l.omc`（6 输入 5L DFlash2 G2 W4G128）
    - `dec70_ar_s1.omc`（44 输入独立纯 AR `S=1`，Wave-B 异步 PLE + 双执行器早唤醒）
- **三权重格式自动识别**：
  - **`TAP Low-IO v2` (`TOC v7`, `FlexAda AW4_B128` + `W3_G128_MTAIL`, `13.57 GiB`)**：v0.2.0 默认推荐，配套 `DFlash2 G2 (Package::T57)`。
  - **`W3_G128_MTAIL` (`TOC v6`, `13.54 GiB`)** 与 **`W8_G256` (`TOC v4`, `16.95 GiB`)**：向后兼容。
- **256K 上下文与双档硬件自适应**：
  - **HAD-W32（32 GB，`C=256` 全驻留，`<= 20.0 GB`）**：256K 实测峰值 `19.12 GB`，冷 Prefill `371.86 s` (`704.94 tok/s`)，AR `35.82 tok/s`，Spec `79.77 tok/s`。
  - **HAD-W24（24 GB，`C=144` 100% 无损 `O_DIRECT` 卸载，`<= 11.8 GB`）**：256K 实测峰值 `11.03 GB`，冷 Prefill `538.62 s` (`486.68 tok/s`)，AR `25.14 tok/s`，Spec `39.51 tok/s`。
- **常驻 `FreeLong` + `N-gram Pre-Match`**：Prefill 阶段在层 `{20,24,28,32,36}` 零开销流式采集 INT8 Tap 并经 NPU `pf70_df2_ctx` 写入 `PagedKv4Pool`（W32 驻留内存 / W24 64 MiB `O_DIRECT` LRU），结合 L23 索引得分与 `N-gram Pre-Match` 实现 0-AR-seed 256K 投机加速。

## 关键目录结构

- `common_v70/` — `qwen4_pd_abi.h`, `v70_kv4_had16.h`, `v70_kv4_store.h`, `v70_paths.h`（零 `getenv`）
- `decode_v70/` — `dec70_runtime.{h,cpp}`, `dec70_runner_w32.h`, `dec70_runner_w24_kidlv.h`, `dec70_belady_cecar.h`, `dec70_freelong.h`, `dec70_ngram_prematch.h`, `dec70_cpu_moe.h`, `dec70_inputs.h`, `dec70_ohos.h`, `ar_s1/`
- `prefill_v70/` — `pf70_runner.h`（含 `lm2_exact4k`）, `pf70_cpu_{gdn,qsa,moe,csr_pack}.h`, `pf70_maleoon_cl.h`（含 `pf70_maleoon_kv4_cl.inl`）, `pf70_ple_ngram.h`
- `session_v70/` — `qwen4_session_v70.h`, `qwen4_session_ohos.{h,cpp}`
- `qwen4_v68_runner.{h,cpp}` & `qwen4_pipeline.{h,cpp}` — 面向 `cann_local_lm` 的持久化 Runner 与 Pipeline 适配层

## 更多文档

参见 [docs/zh/cann_lm_converter/qwen4_v70_v020_release_report.md](../../../docs/zh/cann_lm_converter/qwen4_v70_v020_release_report.md) 与 [examples/test_engine/qwen4_v68/SHA256SUMS.txt](../../../examples/test_engine/qwen4_v68/SHA256SUMS.txt)。
