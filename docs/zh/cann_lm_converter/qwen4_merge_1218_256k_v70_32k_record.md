# 三分支合并与冲突解决修改记录（`develop1218` + `qwen4-256k-megakernel-squash` + `qwen4-v70-preview1-32k`）

- **日期**：2026-12-29
- **目标仓库**：`https://gitcode.com/Joey_guo/cann-local-lm`
- **新建合并分支**：`feat/qwen4-merge-1218-256k-v70-32k`
- **源分支与基线提交**：
  1. `feat/develop1218`：`9fddc1f`（`!45 merge feat/local_inference_app into feat/develop1218`）
  2. `feat/qwen4-256k-megakernel-squash`：`9cff046`（`feat(qwen4): add Qwen4 256K Megakernel support for Kirin X90`）
  3. `feat/qwen4-v70-preview1-32k`：`d06c6ac`（`feat(qwen4-v70): sync feat/v70-perf-triip@06d349d with 32K OMC rebuild and A/B silicon report`）

---

## 一、合并拓扑与分阶段提交记录

采用严格两阶段 `--no-ff` 合并策略，保留全部三个源分支的完整祖先链，未改动或覆盖任何源分支：

1. **阶段 1（`875cfc5`）**：基于 `feat/develop1218`（`9fddc1f`）合并 `feat/qwen4-256k-megakernel-squash`（`9cff046`）
2. **阶段 2（`d0ef2c2`）**：在阶段 1 解冲突结果之上合并 `feat/qwen4-v70-preview1-32k`（`d06c6ac`）
3. **阶段 3（本提交）**：补充本修改记录文档

---

## 二、阶段 1 冲突分析与解决（`feat/develop1218` + `feat/qwen4-256k-megakernel-squash`）

### 1. 代码树逐字节取证结论

通过对比两个分支的提交时间线与全仓文件树，确认了精确的包含关系：

- `feat/qwen4-256k-megakernel-squash`（`9cff046`，2026-12-29 19:46:30）是基于 `origin/agent_dev_01`（`a3647c7`）压缩生成的 256K Megakernel 单提交分支。
- `feat/develop1218` 在 `b9e06aa`（`!43 merge feat/qwen4-256k-megakernel into feat/develop1218`，2026-12-29 20:03:47）已将同一套 256K Megakernel 实现完整合入，并在其前后合入了两个更新 PR：
  - **`!44`（`0eb6504`，16:15:12）**：CBG CodeCheck 静态检查整改（16 个 `cann_local_lm/engine` 文件）。
  - **`!45`（`4fe417b` / `9fddc1f`，20:25:51）**：`examples/app/modelstack` 应用更新（WorkBuddy 入口、Prompt 前缀缓存稳定化、系统托盘与后台保活、图标与 UI 优化，共 57 个文件）。
- **逐字节验证**：
  - `git diff b9e06aa 9cff046` 与 `git diff 0eb6504 0eb6504~1` 逐字节完全一致（`Exact match == True`）。
  - `git diff --name-only 9fddc1f 9cff046` 全部 73 个差异文件恰好等于 `0eb6504`（16 个文件）与 `!45`（57 个文件）的并集，余集为空（0 个遗漏文件）。

### 2. 冲突明细（共 54 个文件）与裁决

由于 `9cff046` 经 squash 重写了提交父链，Git 三方合并产生 54 个冲突文件：

| 类别 | 冲突数量 | 典型文件 | 冲突类型 | 解决策略与理由 |
|---|---|---|---|---|
| 引擎 CBG CodeCheck 整改 | 4 | `modality_rows.h`, `hiai_ndk_nncore.h`, `hiai_ndk_nncore.cpp`, `hiai_ndk_tensor.cpp` | `content` / `add/add` | 保留 `feat/develop1218`（`!44` `0eb6504` 最新版，含注释格式与华为版权头整改） |
| ModelStack 应用更新 | 50 | `examples/app/modelstack/**`（`CMakeLists.txt`, `EntryAbility.ets`, `HttpServer.ets`, `DownloadManager.ets`, `WorkbuddyConfig.ets`, 资源图片等） | `add/add`（含 7 个 PNG 二进制冲突） | 保留 `feat/develop1218`（`!45` `9fddc1f` 最新版，避免回退托盘/WorkBuddy/前缀缓存修复） |

阶段 1 合并结果完整保留 100% 的 256K Megakernel 能力、`!44` CodeCheck 修复与 `!45` ModelStack 更新，同时在 Git 图谱中统一了 `9fddc1f` 与 `9cff046` 双父节点。

---

## 三、阶段 2 冲突分析、共存架构改造与解决（`+ feat/qwen4-v70-preview1-32k`）

阶段 2 将 `feat/qwen4-v70-preview1-32k`（`d06c6ac`，含 Qwen4 v70 P/D 解耦 8-OMC 32K 引擎、无损 `W3_G128` 权重与 DFlash2 投机、`cann_local_lm/converter/qwen4_v68/` 工具链与算子源码）合入阶段 1 底座。

### 1. 显式合并冲突解决（6 个文件 + 7 个废弃目录清理）

| 文件路径 | 冲突类型 | 解决策略与修改内容 |
|---|---|---|
| `cann_local_lm/engine/CMakeLists.txt` | `content`（2 处） | 1. 保留 `develop1218` 的 `$<$<STREQUAL:${CANN_LM_ENGINE_BACKEND},CANN_KIT>:CANN_LM_ENGINE_HAS_VISION_EXECUTOR>` 生成器表达式，确保 Ascend 后端构建不受影响；<br>2. 将 `CANN_LM_BUILD_QWEN4_V68` 收敛为严格仅限 OHOS 平台（`if(OHOS OR OHOS_PLATFORM OR CMAKE_SYSTEM_NAME STREQUAL "OHOS")`），避免在 Linux aarch64 Ascend CI 上因缺少 OHOS NDK 头文件（`<CryptoArchitectureKit/crypto_digest.h>`、`neural_network_core`、`ohcrypto`）触发编译失败；<br>3. 完整保留 OHOS 侧的 `CANN_LM_ENABLE_QWEN4_V68`、`V70_CTX_32K=1`、4 个 Qwen4 v70 源文件的 ARMv8.2+fp16+dotprod 编译选项，以及 `hilog_ndk.z` / `neural_network_core` / `ohcrypto` 链接依赖。 |
| `cann_local_lm/engine/pipeline/pipeline_executor.cpp` | `content`（1 处） | 头文件区同时保留 `develop1218` 的 `#include "pipeline/ple_embedding_table.h"` 与 `v70` 的 `#if defined(CANN_LM_ENABLE_QWEN4_V68) #include "qwen4/qwen4_pipeline.h" #endif`；`PipelineExecutorFactory::create` 中的 `PipelineType::Qwen4Full41` 与 `PipelineType::Autoregressive` 双分支均完整保留。 |
| `demo/app/modelservicemgr/README.md`<br>`demo/app/modelservicemgr/entry/src/main/cpp/CMakeLists.txt`<br>`demo/app/modelservicemgr/entry/src/main/cpp/engine_bridge.cpp`<br>`demo/app/modelstack/docs/10-release-readiness.md` | `modify/delete`（4 处） | `develop1218` 已在 `65733fe`（`chore(repo): 清理开源分支内部应用、评审文档与证据`）主动移除旧 `demo/app/` 目录并将应用迁移至 `examples/app/modelstack/`（含更新后的 `packaging/` 与 `docs/manual-model-import.md`）。这 4 个冲突文件及同源于旧 `joey/master`（`723918c` / `5c160ee`）的 7 个新增 `demo/app/*` 文件全部通过 `git rm -rf demo/app` 清理，保持与 `develop1218` 目录结构一致。 |

### 2. 自动合并后的关键语义冲突修复（双 Qwen4 引擎无缝共存）

| 文件路径 | 发现的隐患 | 修复内容 |
|---|---|---|
| `cann_local_lm/engine/api/cpp/engine_executor.cpp` | 原 `v70` 分支将 `model_type == "qwen4"` 无条件路由到 `PipelineType::Qwen4Full41`；但 `develop1218` + `256k-megakernel` 全部 Qwen4 模型（256K Megakernel / U1-U2 / M-RoPE）及单测（`test_qwen4_mrope.cpp`、`test_prompt_cache.cpp`）均使用 `"model_type": "qwen4"` 并依赖 `AutoregressivePipelineExecutor`，直接合并会导致 256K Megakernel 与既有单测被错误劫持。 | 新增 `ShouldUseQwen4Full41Pipeline(const ModelArtifact&)` 精确路由：<br>- 显式 `model_type` 为 `"qwen4_v70"` / `"qwen4_v68"` / `"qwen4_full41"` / `"qwen4_dflash2"` → `PipelineType::Qwen4Full41`；<br>- `model_type` 为 `"qwen4"` 或 `"qwen4exp"` 且 `model_config` 显式包含 `"v70_config"` 或 `"v68_config"` 对象 → `PipelineType::Qwen4Full41`；<br>- 其余（包括 `develop1218` / 256K Megakernel 标准 `"model_type": "qwen4"`）→ 保持走 `PipelineType::Autoregressive`。 |
| `cann_local_lm/engine/qwen4/qwen4_pipeline.h`<br>`cann_local_lm/engine/qwen4/qwen4_pipeline.cpp` | `develop1218` 在 `PipelineExecutorBase` 新增了 `ModelType()` 与 `HiddenSize()` 虚函数接口；原 `Qwen4Full41PipelineExecutor` 未覆写，导致上层查询返回空字符串与 `0`。 | 补齐 `ModelType()`（返回解析出的 `model_type`，默认 `"qwen4_v70"`）与 `HiddenSize()`（返回 `2048`）覆写，与 `AutoregressivePipelineExecutor` 对外元数据行为一致。 |

### 3. 其他自动合并核心文件核查（均确认无语义冲突）

- `cann_local_lm/engine/ohos/CMakeLists.txt`：同时保留 `develop1218` 的 `megakernel_verify_runner.cpp` / `ple_embedding_table.cpp` / `cache_*` / `linear_checkpoints.cpp` 与 `v70` 的 4 个 `qwen4/` 源文件、`CANN_LM_ENABLE_QWEN4_V68` / `V70_CTX_32K=1` 宏及 `neural_network_core` / `ohcrypto` 链接库。
- `cann_local_lm/engine/pipeline/pipeline_executor.h`：`PipelineType` 枚举包含 `Autoregressive` 与 `Qwen4Full41`。
- `cann_local_lm/engine/api/cpp/request_handle.h` & `cann_local_lm/engine/core/context.h`：保留 `friend class Qwen4Full41PipelineExecutor`。

---

## 四、编译与静态检查验证结果

### 1. OHOS ARM64 (`aarch64-linux-ohos`) `clang++` 实编验证

使用 OpenHarmony DevEco NDK `clang++`（`--target=aarch64-linux-ohos -std=c++17 -O3 -DCANN_LM_ENABLE_QWEN4_V68 -DV70_CTX_32K=1 -DCANN_LM_ENGINE_HAS_VISION_EXECUTOR`），对合并后的 8 个核心引擎与 Qwen4 v70 编译单元全量实编，**8 / 8 零错误通过**：

| 编译单元 | 编译参数集 | 产物大小 | 结果 |
|---|---|---|---|
| `cann_local_lm/engine/api/cpp/engine_executor.cpp` | OHOS arm64 strict (`-Wall -Wextra -Wpedantic`) | `313,760 B` | PASS |
| `cann_local_lm/engine/pipeline/pipeline_executor.cpp` | OHOS arm64 strict (`-Wall -Wextra -Wpedantic`) | `976,120 B` | PASS |
| `cann_local_lm/engine/pipeline/megakernel_verify_runner.cpp` | OHOS arm64 strict (`-Wall -Wextra -Wpedantic`) | `417,600 B` | PASS |
| `cann_local_lm/engine/pipeline/ple_embedding_table.cpp` | OHOS arm64 strict (`-Wall -Wextra -Wpedantic`) | `188,144 B` | PASS |
| `cann_local_lm/engine/qwen4/decode_v70/dec70_runtime.cpp` | OHOS arm64 qwen4-v70 (`-march=armv8.2-a+fp16+dotprod`) | `126,184 B` | PASS |
| `cann_local_lm/engine/qwen4/session_v70/qwen4_session_ohos.cpp` | OHOS arm64 qwen4-v70 (`-march=armv8.2-a+fp16+dotprod`) | `178,344 B` | PASS |
| `cann_local_lm/engine/qwen4/qwen4_v68_runner.cpp` | OHOS arm64 qwen4-v70 (`-march=armv8.2-a+fp16+dotprod`) | `1,291,608 B` | PASS |
| `cann_local_lm/engine/qwen4/qwen4_pipeline.cpp` | OHOS arm64 qwen4-v70 (`-march=armv8.2-a+fp16+dotprod`) | `404,424 B` | PASS |

### 2. 脚本、配置与安全扫描

- **冲突标记残留检查**：0 处残留（`<<<<<<<` / `=======` / `>>>>>>>`）。
- **Python 语法检查**（`py_compile` 覆盖 `cann_local_lm/converter/qwen4_v68/**/*.py`）：全部 PASS。
- **JSON 合法性检查**（19 个 `examples/test_engine/qwen4_v68/*.json` 与 `converter/qwen4_v68/**/*.json`）：19 / 19 PASS。
- **Shell 语法检查**（`bash -n` 覆盖 `cann_local_lm/converter/qwen4_v68/**/*.sh`）：全部 PASS。
- **敏感信息安全扫描**：0 处泄露。
