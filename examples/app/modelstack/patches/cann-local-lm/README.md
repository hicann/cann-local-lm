# cann-local-lm 本地补丁

引擎源码不入库：`scripts/sync-engine.sh` 每次构建时把仓库根的
`cann_local_lm/engine` 拷贝到 `entry/src/main/cpp/third_party/cann_local_lm/engine`，
再按文件名顺序应用本目录的补丁。上游源码保持不动。

> 2026-12-17：本地 `cann_local_lm/engine` 已合入上游 PR #319（MiniCPM5 投机解码、
> 多模态、graph_execution 等）。0001 / 0002 已按 PR 后的代码重新适配，0003 未变。

| 补丁 | 修改 | 目的 |
|------|------|------|
| `0001-built-model-ndk-impl-performance-tuning.patch` | `backend/impl/built_model/built_model_ndk_impl.cpp` | 构图前调用 `SetPerformanceMode(HIGH)` / `SetTuningStrategy(ON_DEVICE_TUNING)`，对齐官方 codelab，避免大内存模型 NNRT 鉴权失败（PR319 起 Build 移入 `EnsureCompiled`，补丁位置同步调整） |
| `0002-input-assembler-maskless.patch` | `core/component/input_assembler/input_assembler.cpp` | 支持图中没有任何 mask 工位的模型（MiniCPM-V 等）：`ResolveGraphInputs` / `AssemblePrefill` / `AssembleDecode` / `AssembleVerify` / `AssembleVerifyTree` 的 mask 工位校验与行数推导均兼容 Maskless |
| `0003-kv-cache-pool-len-first-layout.patch` | `core/component/kv_cache_pool/kv_cache_pool.cpp` | 兼容 `[kv_len, heads, batch, dim]`（len-first）KV 布局（batch=1 无损映射） |

- 更新上游引擎后：先重跑 `sh scripts/sync-engine.sh`；若补丁失效，按新上游代码
  重做对应补丁，并同步更新本说明。
- 校验：`sh scripts/verify-engine.sh` 在临时目录重新执行「拷贝 + 打补丁」，
  与工程内副本逐文件比对。
