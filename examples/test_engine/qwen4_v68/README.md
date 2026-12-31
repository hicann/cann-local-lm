# Qwen4-35B-A3B v70 (`edgemoe-real-mobile@v0.2.0`) 256K Engine Example (`cann_local_lm`)

本目录提供与 `cann_local_lm` 统一 API (`CANN_LMEngine_*`) 和 `cllm` CLI 对接的 **Qwen4-35B-A3B v70 (`edgemoe-real-mobile@v0.2.0`, runtime `0e950fb`) 256K 上下文 (`KV4_HAD16` + `FlexAda AW4_B128/W3_G128` + `DFlash2 G2` + 常驻 `FreeLong` + `N-gram Pre-Match` + 独立 `dec70_ar_s1`)** 配置模板与 SHA-256 核查清单：

- `model.json` / `model_v020_256k_w32.json`：**默认推荐（HAD-W32 32 GB 全驻留 `C=256`, <= 20.0 GB）** — `TAP Low-IO v2` (`TOC v7`, `FlexAda AW4_B128` + `W3_G128_MTAIL`) + 9-OMC Tri-IP Prefill/Decode + `KV4_HAD16` 256K + `DFlash2 G2 (Package::T57)` + 常驻 `FreeLong (K=4)` + `N-gram Pre-Match` + 独立 `dec70_ar_s1.omc`
- `model_v020_256k_w24_c144.json`：**HAD-W24 24 GB 无损卸载（`C=144`, <= 11.8 GB）** — 100% 无损 `O_DIRECT` 专家换入（Belady `W=16` + 6T 异步合并预取）+ `O_DIRECT` 分页 256K `KV4` + 64 MiB `FreeLong` LRU
- `model_w3_g128_32k.json` / `model_w8_g256_32k.json` / `model_w8_g256.json`：历史兼容配置
- `testcase.json`：`cllm generate` / `cllm chat` 直接可用的测试配置
- `SHA256SUMS.txt`：9 个 `v0.2.0` 内核源码、9 个严格审计通过的 `v0.2.0` OMC 及权重/草稿资产的完整 SHA-256 清单

完整 `v0.2.0` 四档真机实测与 267 题精度报告请见 [docs/zh/cann_lm_converter/qwen4_v70_v020_release_report.md](../../../docs/zh/cann_lm_converter/qwen4_v70_v020_release_report.md)。
