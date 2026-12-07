# DFlash 投机推理

简体中文 | [English](dflash_en.md)

Gemma4 和 Qwen3.5 的 `export-pt2`、`export-pte` 和 `session` 默认使用普通推理，也可以显式指定 `--provider off`。需要 DFlash 时，在三个入口分别加上 `--provider dflash`。已有的普通 PTE/PTD 可以继续配合原会话命令使用。

## 导出和运行

下面的 Gemma4 DFlash2 示例从仓库根目录开始，使用已加载 CANN 的导出环境。请将模型路径和 SoC 换成实际配置，为 DFlash 选择独立的输出目录。环境依赖见[模型导出](export.md)和[C++ 运行](runtime.md)。

```bash
cd executorch_npu
MODEL=/path/to/models/gemma-4-E2B-it
DRAFT=/path/to/models/gemma-4-E2B-it-dflash
OUT=/tmp/gemma4-dflash
FAMILY=gemma4

bash examples/scripts/run.sh "$FAMILY" export-pt2 --provider dflash \
  --model-path "$MODEL" --draft-model "$DRAFT" --output-dir "$OUT/pt2" \
  --max-seq-len 2048 --draft-tokens 7 --verify-width 3 --device cpu
bash examples/scripts/run.sh "$FAMILY" export-pte --provider dflash \
  --pt2-dir "$OUT/pt2" --output-dir "$OUT/pte" --acl-soc-name Ascend910B3 --host-only
bash examples/scripts/build_runner.sh
bash examples/scripts/run.sh "$FAMILY" session --provider dflash \
  --model-path "$MODEL" --pte-dir "$OUT/pte" --draft-tokens 2 \
  --prompt "What is speculative decoding?" --max-new-tokens 64
```

Qwen3.5 使用同样的命令。将 `FAMILY` 设为 `qwen3_5`，`MODEL` 和 `DRAFT` 指向配对的检查点（例如 `Qwen3.5-0.8B` 和 `Qwen3.5-0.8B-DFlash`），并为 `OUT` 选择新目录。在 `export-pte` 前，从 `executorch_npu` 目录执行 `bash examples/scripts/build_chunk_gdn_proto.sh` 注册 Qwen 的 Chunk GDN 算子。

| 参数 | 作用 |
|---|---|
| `--model-path` | `session` 优先使用命令行指定的目标模型目录，省略时读取环境变量 `MODEL_PATH`。 |
| `--draft-model` | 捕获时读取配对的本地 DFlash 权重。运行时只需目标模型的配置、分词器和编译产物。 |
| `--draft-tokens K` | 捕获时指定每轮最多提议的 token 数，默认是检查点块长减一。运行时可在 1 到捕获上限之间选择，省略时使用捕获上限。 |
| `--verify-width W` | 捕获时指定目标模型每次验证的行数，取值为 1 到 K+1，默认为 K+1。 |
| `--max-seq-len` | 捕获时指定提示和生成 token 共用的上下文上限，运行时从包中读取。 |
| `--runner` | 在 `session` 中指定 DFlash runner 路径，默认使用构建目录中的 `executorch_npu_dflash_runner`。 |

提示长度与生成预算之和必须在产物的 `max_seq_len` 内。普通 runner、DFlash 单请求和 DFlash 常驻基准均会拒绝超限请求。

## 产物和执行过程

`export-pt2` 在 CPU 上捕获动态 prefill、块草稿和目标验证图。`export-pte` 将 `prefill`、`draft_block`、`verify` 和 `verify_single` 编译到同一个 `model.pte`，配套权重写入 `ascend.weights.package.ge_aot.ptd`。部署时将同一次导出的两个文件放在同一目录。

`export-pte` 逐方法加载 PT2。目标模型的三个方法共享同名、形状和类型一致且字节相同的冻结参数存储，减少宿主机上的重复权重。每个 PT2 仍包含自身编译所需的参数。

新导出的 DFlash 包使用 artifact ABI 2。部署前请更新设备上的 DFlash runner 和 Ascend 后端。仅支持 ABI 1 的后端会在加载包时报告 ABI 不兼容。

目标模型首先处理提示，并为草稿模型提供选定层的上下文特征。草稿模型一次提出一串 token，目标模型用贪心结果逐个核对。运行时只提交已接受前缀的 KV、草稿上下文和模型状态，遇到第一个不匹配的位置就采用目标模型的 token。

当 `W=1` 时，runner 每次只验证组首 token，并跳过起草和跨组草稿比较。日志中的 `candidates` 统计送入目标验证的草稿 token，`accepted_drafts` 统计其中被接受的 token。`boundary_reuse_hits` 单独记录下一组的首 token 与当前草稿块的下一候选匹配的次数。
