# Gemma4 Example

English | [简体中文](README.md)

Sliding/full attention; the exported prefill provides sliding_mask and full_mask.

To enable speculative decoding, pass `--provider dflash`. See [Export and run with DFlash](../../docs/dflash_en.md).

## Directories

- `model/`: model configuration and forward implementation; the Cache implementation for both models is in `examples/common/cache.py`.
- `export/`: `adapter.py` provides the model-specific wrapper, and `pt2.py` and `pte.py` are the export entry points.
- `inference/`: `eager.py` runs a single forward pass, and `session.py` performs prefill/decode.
- `mmlu/`: `prepare.py`, `evaluate.py`, and `report.py` are responsible for data, scoring, and reporting respectively.

The two model directories have exactly the same relative file paths. Shared implementations are located in `examples/common`.

## Environment

Run the commands from the repository root, and load the CANN and delegate environment first:

```bash
conda activate executorch_npu
# Load the installed CANN/delegate environment first, or set the environment variables of the corresponding setup script.
source examples/scripts/env.sh
```

The environment script uses the current Python environment; for the configurable options, see [scripts/README.md](../scripts/README_en.md).

## Export

```bash
# Replace with your local model directory and run directory.
MODEL_PATH=/path/to/models/gemma-4-E2B-it
RUN_DIR=/path/to/gemma4_run
python -m examples.gemma4.export.pt2 --model-path "$MODEL_PATH" \
  --output-dir "$RUN_DIR/pt2" --max-seq-len 5120 --trace-seq-len 8 --device cpu
python -m examples.gemma4.export.pte --pt2-dir "$RUN_DIR/pt2" \
  --output-dir "$RUN_DIR/pte" --acl-soc-name Ascend910B3 --host-only
```

By default, the two methods `prefill` and `decode` are exported. The PT2/PTE artifacts are located in the run directory.

## Inference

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

`--max-seq-len` is the export capacity; the actual input lengths in the report come from the samples. The longest input in historical full MMLU runs was about 3.1K.

## Local Full MMLU Validation

The model is `gemma-4-E2B-it`, validated with BF16 and batch size 1 on Ascend 910B3 in the `executorch_npu` environment. The software versions are CANN 9.1.0, PyTorch 2.11.0+cpu, torch_npu 2.11.0.post3.dev20260924, ExecuTorch 1.5.0, and Transformers 5.17.0.

The English MMLU contains **14,042 questions**, scored with 5-shot prompting and A/B/C/D candidate token logits; the data revision is `c30699e8356da336a370243923dbaf21066bb9fe`. The export capacity is **5120 tokens**, the actual input lengths are **233–3075 tokens** (P50=525, P95=1726), and the number of truncated questions is **0**.

| Mode | Correct / Total Questions | Accuracy | Relative to eager (percentage points) | Agreement with eager predictions | Full scoring wall-clock time |
|---|---:|---:|---:|---:|---:|
| NPU eager | 6872 / 14042 | 48.9389% | +0.0000 | 100.0000% | 01:42:22 |
| export PTE | 6877 / 14042 | 48.9745% | +0.0356 | 97.6499% | 00:36:29 |
| lite export PTE | 6863 / 14042 | 48.8748% | -0.0641 | 97.6642% | 00:36:05 |

`export` captures PT2 on the NPU; `lite export` captures PT2 on the CPU and compiles the PTE through the host-only path. During CPU capture, the NPU is masked, `torch_npu.scatter_update_` is retained in the KV Cache graph, and no CPU kernel is registered. The NPU eager baseline uses `use_cache=False`; the PTE uses a fixed-capacity Cache.

The times in the table include scoring process loading and warm-up, and exclude PT2/PTE export, standalone inference checks, and the pilot. Not all groups ran under the same resource occupancy: the eager scoring had overlapping tasks. These times document this run and are not intended as exclusive performance speedups.

The standard PTE has passed prefill/decode checks with short inputs and with inputs up to 3075 tokens. The sliding/full attention masks for prefill are provided by the caller, avoiding the accuracy deviation caused by computing the masks inside the GE graph; the logits of the last token are exported as a one-dimensional vocabulary output.

**MMMLU validation is not yet complete**; the results in this section only represent the English MMLU.

## Multilingual MMMLU

MMMLU uses the language CSVs from `openai/MMMLU` and the lm-eval `openai-mmmlu` task descriptions.
The 5-shot demonstrations are selected from the test data of the same language and subject, and the question currently being evaluated is excluded.
First, place files such as `mmlu_ZH-CN.csv` and `mmlu_ES-LA.csv` in a separate data directory.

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

The MMMLU report includes the overall accuracy, per-language accuracy, language×subject accuracy, and the number of truncated questions.
The samples and reports of MMMLU and of the English MMLU should be placed in different run directories.

## Multimodal (image→text)

See `docs/design/multimodal/README_en.md` for the design and validation results. Text artifacts and export paths are completely unchanged (double-artifact bypass, purely additive files); multimodal is a separate entry:

- `export/vision.py`: vision tower surgery (the single surgery point `hidden[pooler_mask]` → host slot indices + in-graph gather, bitwise-equivalent; `modeling.py` untouched) and the vision weight loader (`model.vision_tower.*`+`model.embed_vision.*`). **Native dynamic-K strategy (default, zero stretching)**: the processor resizes aspect-preservingly with tail padding; K = valid_patches/9 varies per image (a dynamic dim riding the slot_indices input length). The stretched fixed canvas remains as a legacy option (`--canvas-mode fixed`).
- `export/mm.py`: three-input concat fusion (E4) + the PLE contract (`per_layer_inputs` and `image_ids` both host-built and passed explicitly — avoiding the 111GiB embedding inversion and GE's mis-lowering of symbolic-shape `aten.full`), eager state-handoff utilities.
- `export/mm_pt2.py`/`mm_pte.py`: multimodal method export/compile; mm_decode reuses the text `adapter.ExportWrapper` unchanged. Compilation is **manifest-driven**: mm_pt2 writes `mm_pt2_summary.json` (`methods: {name: {pt2, role}}`, carrying the actual file mapping of the scatter/audio variants) and mm_pte compiles exactly the declared methods — no variant flags. Default is the **unified single PTE** (delivered form); memory-constrained hosts use `--split`/`--only` for per-method process-isolated compiles, with cross-PTE state binding automatically through the device-level `(device_id, state_namespace)` registry.
- `tools/mm_session.cpp`: the `gemma4` (three-stage session replay against bins), `gemma4demo` (single-image greedy generation), and `gemma4batch` (7-field manifest evaluation batch, multi-value EOS) modes; dual-contract auto-detection (vision 2/3 inputs, prefill 6/7 inputs).

```bash
# Export (CPU): 3-method single-image by default; add --with-scatter-prefill (--scatter-n-max 8) / --with-audio for multi-image/video and audio
python -m examples.gemma4.export.mm_pt2 --output-dir /tmp/gemma4/mm_pt2 --max-seq-len 2048
# gate0/gate1 parity gates and expected bins (needs NPU eager; the vision tower calls npu_rms_norm)
python -m examples.gemma4.export.mm_pt2 --skip-export --device npu:0 \
  --output-dir /tmp/gemma4/mm_pt2 --max-seq-len 2048
# Real-image bins (processor native path, zero stretching; for end-to-end validation)
python -m examples.gemma4.export.mm_pt2 --skip-export --device npu:0 \
  --demo-image photo.jpg --output-dir /tmp/gemma4/mm_demo
# Compile (NPU device mode): manifest-driven, unified single PTE by default
IGNORE_INFER_ERROR=1 python -m examples.gemma4.export.mm_pte \
  --pt2-dir /tmp/gemma4/mm_pt2 --output-dir /tmp/gemma4/mm_pte --acl-soc-name Ascend910_9362
# memory-constrained hosts (e.g. fp32 under a 70GB cgroup): --split/--only per method
for M in vision_encode mm_prefill mm_decode; do
  IGNORE_INFER_ERROR=1 python -m examples.gemma4.export.mm_pte \
    --pt2-dir /tmp/gemma4/mm_pt2 --output-dir /tmp/gemma4/mm_pte \
    --only $M --acl-soc-name Ascend910_9362
done
# Session validation / end-to-end generation (unified single PTE default; split 3-PTE form also supported)
build/release/executorch_npu_mm_session gemma4 \
  /tmp/gemma4/mm_pte/model.pte /tmp/gemma4/mm_pte/ascend.weights.package.ge_aot.ptd \
  /tmp/gemma4/mm_demo/bins 0 gemma-session
# Split 3-PTE form:
build/release/executorch_npu_mm_session gemma4 \
  /tmp/gemma4/mm_pte/vision_encode/model.pte /tmp/gemma4/mm_pte/vision_encode/ascend.weights.package.ge_aot.ptd \
  /tmp/gemma4/mm_pte/prefill/model.pte /tmp/gemma4/mm_pte/prefill/ascend.weights.package.ge_aot.ptd \
  /tmp/gemma4/mm_pte/decode/model.pte /tmp/gemma4/mm_pte/decode/ascend.weights.package.ge_aot.ptd \
  /tmp/gemma4/mm_demo/bins 0 gemma-session
build/release/executorch_npu_mm_session gemma4demo \
  /tmp/gemma4/mm_pte/model.pte /tmp/gemma4/mm_pte/ascend.weights.package.ge_aot.ptd \
  /tmp/gemma4/mm_demo/bins 0 gemma-demo 32
```

Evaluation scripts live in `examples/common/mm_eval/` (companion eval PR). Measured: OCRBench 1000 native path PTE 646 vs eager 640 (task-level noise band); gate0/gate1 bitwise; validate three-stage cosine 0.9997–0.99998. Note: in-graph `aten.full`-style fill ops with dynamic shapes are mis-lowered by GE (clean compile, wrong runtime values) — constant tensors like image_ids are always host-built; see `docs/design/multimodal/single_image_en.md`.
