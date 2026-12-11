# 多模态评测支撑（mm_eval）

四个评测基准（单图 OCRBench、音频 CoVoST2、多图 MMMU、视频 MVBench）
的一体化评测工具集：**每个基准一个独立脚本**，内置 `prepare`（数据准备）、
`eager`（NPU eager 参照）、`score`（计分与对比）、`run`（一键跑通 eager +
PTE runner + 计分对比）四个子命令。

> **前置依赖（Depends on PR #143）**：本评测套件直接调用 PR #143 提供的 `examples/{qwen3_5,gemma4}/export/*` 模块及 `build/release/executorch_npu_mm_session` 二进制，请在合入 PR #143 后使用。

方案说明与通过标准见 `docs/design/multimodal/overview_for_test.md`（位于配套测试总览 PR）；判据与门禁定义见
`docs/design/multimodal/README.md`（K3/C6）。

## 使用流程

```text
1. 下载数据集（见下表）与模型，按现场修改并 source env.sh（模板见 env.sh.example）；
   评测额外依赖：`pip install pyarrow==26.0.0 soundfile==0.14.0 opencv-python-headless==5.1.0 sacrebleu==2.6.0`
   （已固定于 `requirements-examples.txt`）
2. 准备确定性输入 bins（CPU）：
   python3 ocrbench.py prepare --model qwen|gemma ...
   python3 covost.py   prepare --split ende|xen ...
   python3 mmmu.py     prepare --model qwen|gemma ...
   python3 mvbench.py  prepare --model qwen|gemma ...
3. 使用 `examples/{qwen3_5,gemma4}/export/mm_pt2*.py` 与 `mm_pte.py` 导出并编译 PTE；
4. source env.sh 后一键执行端到端评测（eager 参照 + mm_session PTE 跑批 + score 对比）：
   单图 OCRBench：python3 ocrbench.py run --model qwen|gemma
   音频 CoVoST2 ：python3 covost.py   run
   多图 MMMU    ：python3 mmmu.py     run --model qwen|gemma
   视频 MVBench ：python3 mvbench.py  run --model qwen|gemma
5. 产出位于 `$WORK_DIR`：`eager.txt`、`pte.txt` 与计分报告 `score_*.txt`。
```

所有脚本也支持单独调用 `prepare` / `eager` / `score` 子命令（`python3 <bench>.py <subcmd> --help` 查看全部参数）。
NPU 工具链环境（`set_env.sh`、`PYTHONPATH`、`LD_LIBRARY_PATH`、`ACL_SOC_NAME` 等）由 `env.sh` 提供，模板见 `env.sh.example`。

## 数据集来源

| 基准 | 来源 | 环境变量 |
|---|---|---|
| OCRBench | HF `echo840/OCRBench`（test parquet，1000 题） | `OCRBENCH_PARQUET` |
| CoVoST2 | HF `fixie-ai/covost2`（`en_de/test-00000-of-00008.parquet`；X→en 为 21 个 `{lang}_en` 目录的 test shard0） | `COVOST_PARQUET` / `COVOST_XEN_DIR` |
| MMMU | HF `MMMU/MMMU`（snapshot，validation 900 题） | `MMMU_SNAPSHOT` |
| MVBench | HF `OpenGVLab/MVBench`（`json/*.json` + `video/*.zip` 解压；`fine_grained_pose` 的 NTU 视频不随仓库分发，该任务自动跳过） | `MVBENCH_ROOT` |

模型：`MODEL` / `MODEL_PATH` 指向本地 `Qwen3.5-0.8B` 或 `gemma-4-E2B-it` 目录。

## 文件清单

| 文件 | 作用 | 支持模型 / 模式 |
|---|---|---|
| `ocrbench.py` | OCRBench 单图评测（`prepare` / `eager` / `score` / `run`） | `--model qwen\|gemma`（原生动态视觉，严协议计分） |
| `covost.py` | CoVoST2 音频评测（`prepare` / `eager` / `score` / `run`） | Gemma4，`--split ende\|xen`（7.5s 窗波形补齐 + 13a/sacrebleu BLEU） |
| `mmmu.py` | MMMU 多图评测（`prepare` / `eager` / `score` / `run`） | `--model qwen\|gemma`（Qwen 支持 `--variant inline\|prepended\|subset`；Gemma 支持全部多图内联布局） |
| `mvbench.py` | MVBench 视频评测（`prepare` / `eager` / `score` / `run`） | `--model qwen\|gemma`（Qwen 16 帧 `--variant full\|fga`；Gemma 8 帧原生动态 K（单帧上界 280）19 任务×10 题） |
| `_common.py` | 评测公共工具（二进制 I/O、runner 调用、贪心解码循环、Qwen/Gemma 多图 eager 核心、选择题计分） | 上述四个脚本共用 |
| `env.sh.example` | 环境变量模板 | 通用 |

## 约定

- `prepare` 全部确定性（无随机采样；子集抽样规则写死在脚本内），同输入必得同 bins；
- `eager` 参照与 `mm_session` runner 批处理**必须使用同一份 bins 与 `manifest.txt`**；
- `eager` 参照每 case 独立 KV/GDN cache，避免跨请求状态残留；
- 计分对比统一走 `score --compare`（输出总分差、分类目差、逐条一致率）；
- 默认生成步数：OCRBench 32、CoVoST 48、MMMU/MVBench 64（官方对齐复跑通过 `--max-steps` 调整，如 128/512/2048）；
- Gemma 多图/视频的 PTE 须以 `--with-scatter-prefill` 导出且 scatter prefill 的 K 维上界覆盖 ΣK（`mm_pt2.py --scatter-n-max`，默认 8 即 8×280=2240），`MAX_SEQ_LEN=4096`；单图/音频产物不受影响。
