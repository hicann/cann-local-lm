# 上游 cann-local-lm PR #319 补丁

- 来源：<https://gitcode.com/cann/cann-local-lm/pull/319>
- 文件：`cann-local-lm-pr319.patch`（13 个提交，已省略邮件头和签署行中的个人邮箱，原始署名记录见上游 PR）
- 内容：Vision/异步多模态 C API、MiniCPM5 DSpark 投机解码、MiniCPM tokenizer、
  `graph_execution` 显式图接口、树投机 / tail prefill、ARM64 decode 优化等。

## 本地使用

本仓库工作区已将补丁应用到 `cann_local_lm/engine`（`tests/`、`scripts/` 同步修改）；
应用构建时 `scripts/sync-engine.sh` 直接拷贝当前 `cann_local_lm/engine`，无需再次打补丁。

新的 cann-local-lm 检出需要复现时，在仓库根目录执行：

```sh
git apply examples/app/modelstack/patches/upstream/pr319/cann-local-lm-pr319.patch
```

> 该补丁**不**放在 `patches/cann-local-lm/`：那里是应用侧的小补丁，会被
> `sync-engine.sh` 每次自动应用到引擎副本上，重复应用 PR 补丁会失败。
