# Gemma4示例

简体中文 | [English](README_en.md)

Sliding/full attention；导出prefill提供sliding_mask与full_mask。

通过 `--provider dflash` 启用投机推理，完整命令见 [DFlash 导出和运行](../../docs/dflash.md)。

## 目录

- `model/`：模型配置与前向实现；两个模型的Cache实现在 `examples/common/cache.py`。
- `export/`：`adapter.py` 提供模型专属wrapper，`pt2.py` 和 `pte.py` 是导出入口。
- `inference/`：`eager.py` 运行单次前向，`session.py` 执行prefill/decode。
- `mmlu/`：`prepare.py`、`evaluate.py`、`report.py` 分别负责数据、评分、报告。

两个模型目录具有完全相同的相对文件路径。公共实现位于 `examples/common`。

## 环境

从仓库根目录执行命令，先加载CANN与delegate环境：

```bash
conda activate executorch_npu
# 先加载已安装的 CANN/delegate 环境，或设置对应 setup 脚本的环境变量。
source examples/scripts/env.sh
```

环境脚本使用当前Python环境；可配置项见 [scripts/README.md](../scripts/README.md)。

## 导出

```bash
# 替换为你本地的模型目录和运行目录。
MODEL_PATH=/path/to/models/gemma-4-E2B-it
RUN_DIR=/path/to/gemma4_run
python -m examples.gemma4.export.pt2 --model-path "$MODEL_PATH" \
  --output-dir "$RUN_DIR/pt2" --max-seq-len 5120 --trace-seq-len 8 --device cpu
python -m examples.gemma4.export.pte --pt2-dir "$RUN_DIR/pt2" \
  --output-dir "$RUN_DIR/pte" --acl-soc-name Ascend910B3 --host-only
```

默认导出 `prefill` 和 `decode` 两个method。PT2/PTE产物位于运行目录。

## 推理

```bash
python -m examples.gemma4.inference.eager
python -m examples.gemma4.inference.session --model-path "$MODEL_PATH" \
  --pte-dir "$RUN_DIR/pte" --max-seq-len 5120 --prompt "Hello"
```

## MMLU

```bash
python -m examples.gemma4.mmlu.prepare --model-path "$MODEL_PATH" \
  --output-dir "$RUN_DIR/mmlu/inputs" --max-length 5119 --source parquet
CHOICE_IDS="$(cat "$RUN_DIR/mmlu/choice_token_ids.txt")"
python -m examples.gemma4.mmlu.evaluate --backend pte \
  --manifest "$RUN_DIR/mmlu/inputs/manifest.tsv" \
  --choice-token-ids "$CHOICE_IDS" --pte "$RUN_DIR/pte/model.pte" \
  --ptd "$RUN_DIR/pte/ascend.weights.package.ge_aot.ptd" \
  --max-seq-len 5120 --output "$RUN_DIR/mmlu/pte.log"
python -m examples.gemma4.mmlu.evaluate --backend npu-eager \
  --model-path "$MODEL_PATH" --manifest "$RUN_DIR/mmlu/inputs/manifest.tsv" \
  --choice-token-ids "$CHOICE_IDS" --output "$RUN_DIR/mmlu/eager.log"
python -m examples.gemma4.mmlu.report \
  --samples "$RUN_DIR/mmlu/inputs/samples.jsonl" \
  --logs "$RUN_DIR/mmlu/pte.log" --output "$RUN_DIR/mmlu/pte-summary.json"
python -m examples.gemma4.mmlu.report \
  --samples "$RUN_DIR/mmlu/inputs/samples.jsonl" \
  --logs "$RUN_DIR/mmlu/eager.log" --output "$RUN_DIR/mmlu/eager-summary.json" \
  --reference "$RUN_DIR/mmlu/pte-summary.jsonl"
```

`--max-seq-len` 是导出容量；报告里的实际输入长度来自样本。历史完整MMLU的最长输入约3.1K。

## 本地完整MMLU验证

模型为 `gemma-4-E2B-it`，在Ascend 910B3、`executorch_npu` 环境下使用BF16、batch size 1验证。软件版本为CANN 9.1.0、PyTorch 2.11.0+cpu、torch_npu 2.11.0.post3.dev20260924、ExecuTorch 1.5.0、Transformers 5.17.0。

英文MMLU共 **14,042题**，采用5-shot和A/B/C/D候选token logits评分；数据revision为 `c30699e8356da336a370243923dbaf21066bb9fe`。导出容量为 **5120 tokens**，实际输入长度为 **233～3075 tokens**（P50=525，P95=1726），截断题数为 **0**。

| 模式 | 正确 / 总题数 | 准确率 | 相对eager（百分点） | 与eager预测一致率 | 完整评分墙钟耗时 |
|---|---:|---:|---:|---:|---:|
| NPU eager | 6872 / 14042 | 48.9389% | +0.0000 | 100.0000% | 01:42:22 |
| export PTE | 6877 / 14042 | 48.9745% | +0.0356 | 97.6499% | 00:36:29 |
| lite export PTE | 6863 / 14042 | 48.8748% | -0.0641 | 97.6642% | 00:36:05 |

`export` 使用NPU捕获PT2；`lite export` 使用CPU捕获PT2，并通过host-only路径编译PTE。CPU捕获时屏蔽NPU，KV Cache图中保留 `torch_npu.scatter_update_`，不注册CPU kernel。NPU eager基线使用 `use_cache=False`；PTE使用固定容量Cache。

表中耗时包括评分进程加载和预热，不含PT2/PTE导出、独立推理检查及pilot。各组并非全部在相同资源占用下运行：eager评分存在任务重叠。这些耗时用于记录本次运行，不作为独占性能加速比。

标准PTE已通过短输入及最长3075 token输入的prefill/decode检查。prefill的sliding/full attention mask由调用方提供，避免在GE图内计算mask所产生的精度偏差；最后一个token的logits导出为一维词表输出。

**MMMLU尚未完成验证**，本节结果仅代表英文MMLU。

## 多语言MMMLU

MMMLU使用 `openai/MMMLU` 的语言CSV和lm-eval `openai-mmmlu` 任务描述。
从同语言、同科目的test数据选择5-shot示范，并排除当前待评估题。
先将 `mmlu_ZH-CN.csv`、`mmlu_ES-LA.csv` 等文件放到独立的数据目录。

```bash
MMMLU_DATA_DIR=/path/to/mmmlu_data/test
MMMLU_RUN_DIR="$RUN_DIR/mmmlu"
python -m examples.gemma4.mmlu.prepare --benchmark mmmlu \
  --model-path "$MODEL_PATH" --data-dir "$MMMLU_DATA_DIR" \
  --languages ZH_CN,ES_LA --num-fewshot 5 \
  --output-dir "$MMMLU_RUN_DIR/inputs" --max-length 5119
CHOICE_IDS="$(cat "$MMMLU_RUN_DIR/choice_token_ids.txt")"
python -m examples.gemma4.mmlu.evaluate --backend pte \
  --manifest "$MMMLU_RUN_DIR/inputs/manifest.tsv" \
  --choice-token-ids "$CHOICE_IDS" --pte "$RUN_DIR/pte/model.pte" \
  --ptd "$RUN_DIR/pte/ascend.weights.package.ge_aot.ptd" \
  --max-seq-len 5120 --output "$MMMLU_RUN_DIR/pte.log"
python -m examples.gemma4.mmlu.report --benchmark mmmlu \
  --samples "$MMMLU_RUN_DIR/inputs/samples.jsonl" \
  --logs "$MMMLU_RUN_DIR/pte.log" \
  --output "$MMMLU_RUN_DIR/pte-summary.json"
```

MMMLU报告包含总准确率、各语言准确率、语言×科目准确率和截断题数。
MMMLU与英文MMLU的样本及报告应放在不同运行目录。

## 多模态（image→text）

设计与验证结论见 `docs/design/multimodal/README.md`。文本产物与导出路径完全不变（双产物旁路，纯增量文件）；多模态为独立入口：

- `export/vision.py`：视觉塔手术（唯一手术点`hidden[pooler_mask]`→host槽位索引+图内gather，bitwise等价，`modeling.py`零修改）与视觉权重加载器（`model.vision_tower.*`+`model.embed_vision.*`）。**原生动态K方案（默认，零拉伸）**：processor保比例缩放+尾部留白，K=有效块数/9随图变化（动态维挂slot_indices输入长度）；拉伸式固定画布为遗留备选（`--canvas-mode fixed`）。
- `export/mm.py`：三输入concat融合（E4）+ PLE契约（`per_layer_inputs`与`image_ids`均host构造显式传入——规避111GiB嵌入反查与GE对symbolic-shape `aten.full`的错误降级）、eager状态交接工具。
- `export/mm_pt2.py`/`mm_pte.py`：多模态method导出/编译；mm_decode原样复用文本`adapter.ExportWrapper`。编译为**manifest驱动**：mm_pt2写出`mm_pt2_summary.json`（`methods: {name: {pt2, role}}`，含scatter/audio变体的实际文件名映射），mm_pte照单编译全部声明method、不认变体flag。默认**归一单PTE**（交付形态）；内存受限host用`--split`/`--only`逐method进程隔离拆分编译，跨PTE状态经`(device_id, state_namespace)`设备级注册表自动衔接。
- `tools/mm_session.cpp`：`gemma4`（三段会话对bins校验）/`gemma4demo`（单图greedy生成）/`gemma4batch`（7字段manifest评测批量，多值EOS）三模式；双契约自动检测（vision 2/3输入、prefill 6/7输入）。

```bash
# 导出（CPU）：单图默认 3-method；追加 --with-scatter-prefill（--scatter-n-max 8）/ --with-audio 启用多图视频与音频
python -m examples.gemma4.export.mm_pt2 --output-dir /tmp/gemma4/mm_pt2 --max-seq-len 2048
# gate0/gate1等价门禁与expected bins（需NPU eager；视觉塔含npu_rms_norm）
python -m examples.gemma4.export.mm_pt2 --skip-export --device npu:0 \
  --output-dir /tmp/gemma4/mm_pt2 --max-seq-len 2048
# 真实图bins（processor原生路径零拉伸，端到端验证用）
python -m examples.gemma4.export.mm_pt2 --skip-export --device npu:0 \
  --demo-image photo.jpg --output-dir /tmp/gemma4/mm_demo
# 编译（NPU设备模式）：manifest驱动，默认归一单PTE
IGNORE_INFER_ERROR=1 python -m examples.gemma4.export.mm_pte \
  --pt2-dir /tmp/gemma4/mm_pt2 --output-dir /tmp/gemma4/mm_pte --acl-soc-name Ascend910_9362
# 内存受限host（如70GB cgroup下编fp32）：--split/--only 逐method进程隔离
for M in vision_encode mm_prefill mm_decode; do
  IGNORE_INFER_ERROR=1 python -m examples.gemma4.export.mm_pte \
    --pt2-dir /tmp/gemma4/mm_pt2 --output-dir /tmp/gemma4/mm_pte \
    --only $M --acl-soc-name Ascend910_9362
done
# 会话校验 / 端到端生成（归一形态：PTE PTD BINS DEV NS；拆分形态：三PTE六路径）
build/release/executorch_npu_mm_session gemma4 \
  /tmp/gemma4/mm_pte/model.pte /tmp/gemma4/mm_pte/ascend.weights.package.ge_aot.ptd \
  /tmp/gemma4/mm_demo/bins 0 gemma-session
build/release/executorch_npu_mm_session gemma4 \
  /tmp/gemma4/mm_pte/vision_encode/model.pte /tmp/gemma4/mm_pte/vision_encode/ascend.weights.package.ge_aot.ptd \
  /tmp/gemma4/mm_pte/prefill/model.pte /tmp/gemma4/mm_pte/prefill/ascend.weights.package.ge_aot.ptd \
  /tmp/gemma4/mm_pte/decode/model.pte /tmp/gemma4/mm_pte/decode/ascend.weights.package.ge_aot.ptd \
  /tmp/gemma4/mm_demo/bins 0 gemma-session
build/release/executorch_npu_mm_session gemma4demo \
  /tmp/gemma4/mm_pte/model.pte /tmp/gemma4/mm_pte/ascend.weights.package.ge_aot.ptd \
  /tmp/gemma4/mm_demo/bins 0 gemma-demo 32
```

评测套件见配套评测 PR 的 `examples/common/mm_eval/`。实测：OCRBench 1000题原生路径 PTE 646 vs eager 640（任务级噪声带）；gate0/gate1 bitwise；validate三段cosine 0.9997–0.99998。注意：动态形状下的图内`aten.full`类填充算子GE降级值错误（编译零报错），image_ids等常量张量一律host构造——详见设计文档 `docs/design/multimodal/single_image.md`。
