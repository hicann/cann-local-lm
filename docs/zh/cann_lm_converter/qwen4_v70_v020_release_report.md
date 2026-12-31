# Qwen4-35B-A3B KirinX90 `v70` (`edgemoe-real-mobile@v0.2.0`) 256K 正式发布同步与四档真机验收报告

- **日期**：2026-12-31
- **上游算法基线**：`AgentInfer/edgemoe-real-mobile` 正式发布标签 **`v0.2.0`**（commit `9c89e77`，runtime 构建 commit `0e950fb`）
- **工程同步分支**：`Joey_guo/cann-local-lm` 分支 **`feat/qwen4-merge-1218-256k-v70-32k`**（PR 目标：`cann/cann-local-lm` 分支 `feat/qwen4-support`）
- **模型与资产分发仓库**：
  - **OpenHarmony Models**：`openharmony-models/Qwen4-35B-A3B` 目录 **`Qwen4-35B-A3B-X90-EdgeMoE-v0.2.0-20261231`**
  - **ModelScope**：**`AgentInfer/Qwen4_35B_A3B-TAP-LowIO-v2-AW4-KirinX90-v0.2.0`**
- **目标芯片与测试设备**：Kirin X90（`dav-l300`, `__NPU_ARCH__ == 3003`），HUAWEI **HAD-W32（32 GB UMA, `C=256` 全驻留）** 与 HUAWEI **HAD-W24（24 GB UMA, `C=144` 无损 `O_DIRECT` 卸载）**，HarmonyOS PC 前台全 20 核（`top-app`, CPUs `0..19`），`power-shell setmode 602`，`fl_live_all=1`，`concurrency=1`，`greedy T=0`，冷 Prefill（0 prefix cache）。

---

## 一、核心升级概览（`v0.2.0-preview.1` → 正式版 `v0.2.0`）

本次将 `edgemoe-real-mobile@v0.2.0`（`9c89e77`）全部特性完整同步至 `cann_local_lm/engine/qwen4/` 与 `cann_local_lm/converter/qwen4_v68/`，并全面接通 `Qwen4V68Runner` / `Qwen4Full41PipelineExecutor` / `export_omc.sh` / `export_weights.sh`：

1. **`KV4_HAD16` 原生 256K 上下文（`v70_kv4_had16.h`, `v70_kv4_store.h`）**：
   - 采用 Hadamard-16 旋转 + Four-Over-Six E2M1 量化（`160 B/head-tok`）+ 4-token `kblk_i8`（`132 B/block`），将原生上下文由早期 `V70_CTX_32K`（`36,864`）一举扩展至 **256K（`262,144` tokens）**，同时回归标准 `pd_state_gm = 864 MiB`，与官方 9 个统一 OMC 100% ABI 对齐。
   - **HAD-W32** 驻留内存（`1,682.5 MiB` @ 256K）；**HAD-W24** 自动切换 `O_DIRECT` 分页模式（`242.5 MiB` 驻留，`mincore = 0.0%`）。
2. **`FlexAda AW4_B128` Attention（TOC v7）+ `TAP Low-IO v2` + `DFlash2 G2 (Package::T57)`**：
   - 30 层 GDN + 10 层 QSA 共 100 个注意力权重矩阵全面升级为 `FlexAda AW4_B128`（`TOC v7`），MoE 路由专家采用 `FlexAda W3_G128_MTAIL`（30,720 矩阵，`1,277,952 B/expert`），41-Bank 总计 `13.57 GiB`（同时向后兼容 TOC v6 `W3_G128` 与 TOC v4 `W8_G256`）。
   - 投机草稿升级为 `DFlash2 G2 W4G128`（`Package::T57`，`147.6 MB` 权重 + `129.1 MB` Q8 Selector）。
3. **常驻 `FreeLong`（`dec70_freelong.h`）+ `N-gram Pre-Match`（`dec70_ngram_prematch.h`）**：
   - Prefill 阶段在 `{20, 24, 28, 32, 36}` 层流式捕获紧凑 INT8 Tap，并经 NPU `pf70_df2_ctx` 写入 `PagedKv4Pool`（W32 内存 / W24 64 MiB `O_DIRECT` LRU），结合 Layer 23 块索引得分与 256K 压缩映射表实现 **0-AR-seed** 全程常驻 `FreeLong`（`K=4` 懒刷新）；同步接入 `N-gram Pre-Match`（267 题长文评测命中率 `29.5%`）。
4. **独立纯 AR `S=1` 算子 `dec70_ar_s1.omc`（`decode_v70/ar_s1/`）**：
   - 与 47 输入 BatchVerify/Mega-OMC 物理隔离，独占全部 L1/UB/寄存器预算，支持 Wave-B 异步 PLE 与双执行器 Tagged Early Wakeup，将纯 AR 解码拉升至 **`35.82–36.39 tok/s`（HAD-W32）** 与 **`25.14–27.38 tok/s`（HAD-W24）**。
5. **HAD-W24 `C=144` 100% 无损精确 `O_DIRECT` 卸载（`dec70_belady_cecar.h`, `dec70_runner_w24_kidlv.h`）**：
   - `C=144`（56.25% 专家驻留）+ `WorkGmOverlay` + Belady `W=16` / CECAR 路由 + 6 线程合并异步 `O_DIRECT` 重载与 NPU Wave 重叠 + `KidlvCpuIsolation`（自动关闭 `CpuMoePool`），实现 **<= 11.8 GB（实测峰值 `11.03 GB`）** 下的 256K 100% 无损运行。
6. **256K Prefill 全栈优化（`pf70_hc_ap`, `pf70_gdn_ao`, `pf70_qsa_ao`, `pf70_ffn_moe`）**：
   - `zero-M_MTE1` FFN Front Down/Up 流水线、Batch KV4 panels、`subMode 5/6` NPU 256K 稀疏索引与多通乒乓 QSA、路由折叠合批，实现 **`831.7 tok/s` @ 8K 峰值**、**`693.65 tok/s` @ 32K**、**`704.94 tok/s` @ 256K**（`L <= 32,768` 严格比特精确；`nPf > 32,768` 启用标定 Cube AP/AO 与中段 96+16 修剪）。
7. **零 `getenv()` 路径单一真源（`v70_paths.h`）与 9/9 OMC 零告警静态审计**：
   - 全部 9 个官方 OMC 通过 `audit_dav_l300_omc.py --strict-omc --fail-on-warn --allow-legacy-m-mte1 0`（**9/9 PASS：0 fail / 0 warn**）。

---

## 二、官方 `v0.2.0` 四档真机验收数据汇总

> 复现协议：统一单包（`v020-signed.hap` + 9 个 `v0.2.0` OMCs），`concurrency=1`，`greedy T=0`，`maxGen=256`（短序列 `128`），冷 Prefill（0 prefix cache），`top-app` CPUs `0..19`，`power-shell setmode 602`，`fl_live_all=1`。

| 验收档位 | 硬件平台 | 驻留槽位 (`C`) | 内存上限 | **实测峰值内存** | 静态内存 (`Spec OFF / ON`) | **冷 Prefill TTFT** | **Prefill 吞吐** | **纯 AR (`dec70_ar_s1`)** | **Speculative (`DF2 G2 + FL + N-gram`)** | 投机加速比 (`mean_E`, 接受率) | `mincore` (`slab / kv4 / fl`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **256K 全驻留** | **HAD-W32** (32 GB) | `256` (100%) | `20.0 GB` | **`19.12 GB`** (`17.807 GiB`) | `17.98 / 18.65 GB` | **`371.86 s`** | **`704.94 tok/s`** | **`35.82 tok/s`** | **`79.77 tok/s`** (`79.45–80.08`) | **`2.23×`** (`4.267`, `47.62%`) | `0.0% / 0.0% / 0.0%` |
| **256K 无损卸载** | **HAD-W24** (24 GB) | `144` (56.25%) | `11.8 GB` | **`11.03 GB`** (`10.272 GiB`) | `10.40 / 10.70 GB` | **`538.62 s`** | **`486.68 tok/s`** | **`25.14 tok/s`** | **`39.51 tok/s`** (`39.47–39.55`) | **`1.57×`** (`4.129`, `44.70%`) | `0.0% / 0.0% / 2.05%` |
| **32K 全驻留** (3 cases) | **HAD-W32** (32 GB) | `256` (100%) | `20.0 GB` | **`16.89 GB`** (`15.729 GiB`) | `16.43 / 16.74 GB` | **`47.24 s`** (`46.94–47.66`) | **`693.65 tok/s`** | **`36.39 tok/s`** (`36.30–36.48`) | **`91.31 tok/s`** (`80.44–112.42`) | **`2.51×`** (`5.050`, `58.99%`) | `0.0% / 0.0% / 0.0%` |
| **32K 无损卸载** (3 cases) | **HAD-W24** (24 GB) | `144` (56.25%) | `11.8 GB` | **`10.80 GB`** (`10.059 GiB`) | `10.36 / 10.65 GB` | **`63.80 s`** (`63.56–64.23`) | **`513.62 tok/s`** | **`27.38 tok/s`** (`26.39–28.96`) | **`49.34 tok/s`** (`43.31–59.75`) | **`1.79×`** (`5.206`, `61.17%`) | `0.0% / 0.0% / 0.0%` |

- **8K Prefill 峰值**：**`831.7 tok/s`**（热 PLE 单题峰值；全集 267 题加权 `615.68 tok/s`，均值 `620.63 tok/s`，峰值 `730.6 tok/s`）。
- **HAD-W24 `C=144` 256K 命中率**：AR 命中率 **`96.28%`**，Spec 命中率 **`96.88%`**，零回退、零近似，100% 无损精确卸载。

---

## 三、267 题真机端到端长上下文精度验收（Official Strict Scorer v2）

> `L <= 32,768` 路径与 `v0.2.0-rc.2` 在 3× HAD-W32 上完成的全量 267 题真机端到端评测保持 **100% 比特精确一致**；使用 `eval_longctx_official_v2.py`（启用 `jsonschema FormatChecker` 严格模式）独立裁判：

| 评测指标 | 实测结果 | 相对基准 |
|---|---:|---|
| **Full 267 题总分（Official v2）** | **`72.56%`** | **`97.34%`** of BF16 / **`97.19%`** of GPU TAP |
| **Full 267 题宏平均（Macro）** | **`67.10%`** | — |
| **Non-truncated 255 题得分** | **`75.30%`** | **`101.20%`** of BF16 |
| **Short 100 子集得分** | **`72.40%`** | — |
| **总计真实处理 Token 量** | `2.06M` prompt + `353.7K` output | 3× HAD-W32 全程真机端到端 |
| **7K–8K Prefill 加权 / 均值 / 峰值** | **`615.68 / 620.63 / 730.6 tok/s`** | — |
| **Spec Decode 加权吞吐 / 区间** | **`77.22 tok/s`** (`34.6–139.8 tok/s`) | 加权 `mean_E = 4.293`, `N-gram` 命中 `29.5%` |

---

## 四、统一 9-OMC 清单与静态安全审计（9/9 PASS, 0 fail / 0 warn）

| # | OMC 文件名 | 角色 | 输入数 | 字节数 | 静态审计 | SHA-256 |
|---|---|---|---:|---:|---|---|
| 1 | `dec70_full41_s1_s8.omc` | 47-in Mega-OMC Decode+DF2 | `47` | `887,528` | PASS (`0/0`) | `c73dce78d4b8c93960f096d8271a1376c85f76a94239acec332e303a704279eb` |
| 2 | `dec70_df2_5l.omc` | 5L DFlash2 G2 Fused LM | `6` | `173,117` | PASS (`0/0`) | `6bdcf6032729fad027fa07a0b67cf61c07697cbca371d40a3fc28bc472afac47` |
| 3 | `dec70_ar_s1.omc` | 独立纯 AR `S=1` + Wave-B PLE | `44` | `458,469` | PASS (`0/0`) | `39f2b22472a69a34124bd5f6ab978b3d01316b6fb62dce58c6bbb3482bc7212f` |
| 4 | `pf70_hc_ap.omc` | Prefill mHC + PLE + AW4 AP | `5` | `259,232` | PASS (`0/0`) | `975e226e945714645cba96e8ea230d7d4c5c8d3630ec43655d2eaf25e56e4bd4` |
| 5 | `pf70_gdn_ao.omc` | Prefill GDN WY + AW4 AO | `4` | `181,315` | PASS (`0/0`) | `a67710cd7a7abd320f89eb3c9757460e3f72581f32af05e81d478a1b43a11eaa` |
| 6 | `pf70_qsa_ao.omc` | Prefill FlashAttn2 + 256K KV4 | `4` | `405,438` | PASS (`0/0`) | `717a5378c4d4000fbd989f9931c1c47864f36e1ab34639a7131e900924a7a7a2` |
| 7 | `pf70_ffn_moe.omc` | Prefill zero-`M_MTE1` FFN+MoE | `3` | `1,749,321` | PASS (`0/0`) | `217a291c1b450eb9aa0870c7b2467a6acc8393e7369876ad10e5e0f0349d143c` |
| 8 | `pf70_df2_ctx.omc` | Prefill DF2 G2 2048 KV 环 | `5` | `145,907` | PASS (`0/0`) | `6d5c4e5d918cee1fc8d4643765666ea71563b05ec7ea7b0593aa1809b2a87f2a` |
| 9 | `pf70_outhc_lm.omc` | Prefill OutHC + 248K LM-Head | `4` | `69,268` | PASS (`0/0`) | `0de2ffd1ad7bc5cd64278925194c340517afadd4b50ace72da47fcc22ee90ac7` |

---

## 五、在 `cann-local-lm` 中复现与部署

1. **构建 OHOS 引擎**：
   - `cann_local_lm/engine/ohos/CMakeLists.txt` 与 `cann_local_lm/engine/CMakeLists.txt` 已移除旧 `V70_CTX_32K=1` 宏，默认与官方 `v0.2.0` 9-OMC（`pd_state_gm = 864 MiB` + 256K `KV4_HAD16`）保持 100% ABI 一致。
2. **模型配置选择**：
   - **HAD-W32（32 GB）**：使用 [`examples/test_engine/qwen4_v68/model_v020_256k_w32.json`](../../../examples/test_engine/qwen4_v68/model_v020_256k_w32.json)
   - **HAD-W24（24 GB, `C=144`）**：使用 [`examples/test_engine/qwen4_v68/model_v020_256k_w24_c144.json`](../../../examples/test_engine/qwen4_v68/model_v020_256k_w24_c144.json)
3. **权重与 OMC 复现导出**：
   - OMC 全量编译与严格静态审计：`bash cann_local_lm/converter/qwen4_v68/export_omc.sh --target all --out-dir ./out_omc`
   - 权重打包（TOC v7 `AW4_B128` + `W3_G128` + `DF2 G2`）：`bash cann_local_lm/converter/qwen4_v68/export_weights.sh --mode tap_lowio_v2_aw4 --ctx 256k --qwen-dir <src> --df2-dir <df2> --out-dir ./out_weights`
4. **预打包官方资产获取**：
   - OpenHarmony Models：`openharmony-models/Qwen4-35B-A3B` → `Qwen4-35B-A3B-X90-EdgeMoE-v0.2.0-20261231`
   - ModelScope：`AgentInfer/Qwen4_35B_A3B-TAP-LowIO-v2-AW4-KirinX90-v0.2.0`
