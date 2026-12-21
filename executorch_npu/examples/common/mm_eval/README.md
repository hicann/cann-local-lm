# 多模态评测支撑（mm_eval）

四个评测基准（单图 OCRBench、音频 CoVoST2、多图 MMMU、视频 MVBench）
的一体化评测工具集：**每个基准一个独立脚本**，内置 `prepare`（数据准备）、
`eager`（NPU eager 参照）、`score`（计分与对比）、`run`（一键跑通 eager +
PTE runner + 计分对比）四个子命令。

评测套件依赖仓库内的多模态导出模块 `examples/{qwen3_5,gemma4}/export/*` 和
runner 可执行文件 `executorch_npu_mm_session`。验收判据见
[多模态设计说明](../../../docs/design/multimodal/README.md)（K3 / C6）。

## 使用流程

下面的命令都在 `executorch_npu/` 目录下执行。`MODEL_PATH`、`PTE_DIR`、
`BINS_DIR`、`WORK_DIR` 等变量由 `env.sh` 提供。

### 1. 准备环境

```bash
pip install -r requirements-examples.txt
cp examples/common/mm_eval/env.sh.example env.sh    # 按现场路径修改
source env.sh
cmake --build build/release --target executorch_npu_mm_session
```

CMake 配置时需要打开 `-DEXECUTORCH_NPU_BUILD_RUNNER=ON`，否则没有
`executorch_npu_mm_session` 这个构建目标。`env.sh` 需要加载 CANN 的
`set_env.sh`，并设置 `ACL_SOC_NAME`。

### 2. 准备输入

```bash
python3 examples/common/mm_eval/ocrbench.py prepare --model gemma --out $BINS_DIR/ocr
python3 examples/common/mm_eval/covost.py   prepare --split ende  --out $BINS_DIR/covost
python3 examples/common/mm_eval/mmmu.py     prepare --model qwen  --out $BINS_DIR/mmmu
python3 examples/common/mm_eval/mvbench.py  prepare --model gemma --out $BINS_DIR/mvbench
```

数据集路径取自 `env.sh`，来源见下一节的表。首次使用可以加 `--limit 10`，
只准备少量样本。每个基准的输出目录里有 `manifest.txt`、`meta.jsonl` 和
`cases/`。

### 3. 导出并编译 PTE

按模型和基准选择对应的产物：

```bash
# Qwen3.5 单图（OCRBench）
python -m examples.qwen3_5.export.mm_pt2 --model-path $MODEL_PATH --dynamic-vision \
    --device npu:0 --output-dir $WORK_DIR/qwen_image
python -m examples.qwen3_5.export.mm_pte --pt2-dir $WORK_DIR/qwen_image --output-dir $WORK_DIR/qwen_image/pte

# Qwen3.5 多图、视频（MMMU、MVBench）
python -m examples.qwen3_5.export.mm_multi_pt2 --model-path $MODEL_PATH \
    --device npu:0 --output-dir $WORK_DIR/qwen_multi
python -m examples.qwen3_5.export.mm_pte --pt2-dir $WORK_DIR/qwen_multi --output-dir $WORK_DIR/qwen_multi/pte

# Gemma4 单图、音频（OCRBench、CoVoST2）
python -m examples.gemma4.export.mm_pt2 --model-path $MODEL_PATH --with-scatter-prefill --with-audio \
    --max-seq-len 2048 --device npu:0 --output-dir $WORK_DIR/gemma_2048
python -m examples.gemma4.export.mm_pte --pt2-dir $WORK_DIR/gemma_2048 --output-dir $WORK_DIR/gemma_2048/pte

# Gemma4 多图、视频（MMMU、MVBench）
python -m examples.gemma4.export.mm_pt2 --model-path $MODEL_PATH --with-scatter-prefill \
    --max-seq-len 4096 --device npu:0 --output-dir $WORK_DIR/gemma_4096
python -m examples.gemma4.export.mm_pte --pt2-dir $WORK_DIR/gemma_4096 --output-dir $WORK_DIR/gemma_4096/pte
```

编译输出的目录里有 `model.pte` 和 `ascend.weights.package.ge_aot.ptd`，
评测时把 `PTE_DIR` 指向这个目录。

### 4. 运行评测

```bash
python3 examples/common/mm_eval/ocrbench.py run --model gemma    # 单图
python3 examples/common/mm_eval/covost.py   run                  # 音频
python3 examples/common/mm_eval/mmmu.py     run --model qwen     # 多图
python3 examples/common/mm_eval/mvbench.py  run --model gemma    # 视频
```

`run` 依次完成 eager 参照、runner 批处理和计分对比。`PTE_DIR`、`BINS_DIR`、
`WORK_DIR` 取自 `env.sh`，也可以用 `--pte-dir`、`--bins-dir`、`--work-dir`
逐个指定。只想跑少量样本时加 `--limit 10`。

### 5. 查看结果

结果写在 `WORK_DIR` 下：

| 文件 | 内容 |
|---|---|
| `score_pte.txt` | PTE 的得分，以及与 eager 的得分差、逐条一致率 |
| `score_eager.txt` | eager 参照的得分 |
| `pte.txt` | runner 输出的 token 序列 |
| `eager.txt` | eager 参照输出的 token 序列 |

### 分步执行

排查问题时可以分开运行。`eager` 把 token 序列写到标准输出，需要保存到文件：

```bash
B=examples/common/mm_eval; M=$BINS_DIR/mmmu/manifest.txt; META=$BINS_DIR/mmmu/meta.jsonl
python3 $B/mmmu.py eager --model gemma --manifest $M > $WORK_DIR/eager.txt
build/release/executorch_npu_mm_session gemma4batch $PTE_DIR/model.pte \
    $PTE_DIR/ascend.weights.package.ge_aot.ptd $M 0 mm-eval 64 1,106,50 512 > $WORK_DIR/pte.txt
python3 $B/mmmu.py score --tokens $WORK_DIR/pte.txt --meta $META --compare $WORK_DIR/eager.txt
```

上面 runner 的调用形式属于 Gemma4。Qwen3.5 使用 `batch` 模式，结束符为
`248044`，并且没有最后的窗口参数。各子命令的全部参数用
`python3 <脚本> <子命令> --help` 查看。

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
