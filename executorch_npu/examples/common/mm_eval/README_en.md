# Multimodal Evaluation Suite (`mm_eval`)

Self-contained evaluation toolkit covering four multimodal benchmarks
(single-image OCRBench, audio CoVoST2, multi-image MMMU, video MVBench):
**one file per benchmark**, each exposing four subcommands: `prepare`
(deterministic dataset preparation), `eager` (NPU eager reference),
`score` (metric computation and comparison), and `run` (end-to-end eager +
PTE runner + score comparison).

The suite builds on the in-repo multimodal export modules
`examples/{qwen3_5,gemma4}/export/*` and on the runner executable
`executorch_npu_mm_session`. Acceptance criteria are defined in the
[multimodal design notes](../../../docs/design/multimodal/README_en.md) (K3 / C6).

## Workflow

Run every command below from the `executorch_npu/` directory. `MODEL_PATH`,
`PTE_DIR`, `BINS_DIR` and `WORK_DIR` come from `env.sh`.

### 1. Set up the environment

```bash
pip install -r requirements-examples.txt
cp examples/common/mm_eval/env.sh.example env.sh    # edit the paths
source env.sh
cmake --build build/release --target executorch_npu_mm_session
```

CMake must be configured with `-DEXECUTORCH_NPU_BUILD_RUNNER=ON`; otherwise the
`executorch_npu_mm_session` target does not exist. `env.sh` has to load the CANN
`set_env.sh` and set `ACL_SOC_NAME`.

### 2. Prepare the inputs

```bash
python3 examples/common/mm_eval/ocrbench.py prepare --model gemma --out $BINS_DIR/ocr
python3 examples/common/mm_eval/covost.py   prepare --split ende  --out $BINS_DIR/covost
python3 examples/common/mm_eval/mmmu.py     prepare --model qwen  --out $BINS_DIR/mmmu
python3 examples/common/mm_eval/mvbench.py  prepare --model gemma --out $BINS_DIR/mvbench
```

Dataset locations come from `env.sh`; sources are listed in the next section.
Add `--limit 10` for a quick run on a few samples. Each output directory holds
`manifest.txt`, `meta.jsonl` and `cases/`.

### 3. Export and compile the PTE

Pick the artifact that matches the model and the benchmark:

```bash
# Qwen3.5 single image (OCRBench)
python -m examples.qwen3_5.export.mm_pt2 --model-path $MODEL_PATH --dynamic-vision \
    --device npu:0 --output-dir $WORK_DIR/qwen_image
python -m examples.qwen3_5.export.mm_pte --pt2-dir $WORK_DIR/qwen_image --output-dir $WORK_DIR/qwen_image/pte

# Qwen3.5 multi-image and video (MMMU, MVBench)
python -m examples.qwen3_5.export.mm_multi_pt2 --model-path $MODEL_PATH \
    --device npu:0 --output-dir $WORK_DIR/qwen_multi
python -m examples.qwen3_5.export.mm_pte --pt2-dir $WORK_DIR/qwen_multi --output-dir $WORK_DIR/qwen_multi/pte

# Gemma4 single image and audio (OCRBench, CoVoST2)
python -m examples.gemma4.export.mm_pt2 --model-path $MODEL_PATH --with-scatter-prefill --with-audio \
    --max-seq-len 2048 --device npu:0 --output-dir $WORK_DIR/gemma_2048
python -m examples.gemma4.export.mm_pte --pt2-dir $WORK_DIR/gemma_2048 --output-dir $WORK_DIR/gemma_2048/pte

# Gemma4 multi-image and video (MMMU, MVBench)
python -m examples.gemma4.export.mm_pt2 --model-path $MODEL_PATH --with-scatter-prefill \
    --max-seq-len 4096 --device npu:0 --output-dir $WORK_DIR/gemma_4096
python -m examples.gemma4.export.mm_pte --pt2-dir $WORK_DIR/gemma_4096 --output-dir $WORK_DIR/gemma_4096/pte
```

Each compiled directory contains `model.pte` and
`ascend.weights.package.ge_aot.ptd`; point `PTE_DIR` at it for evaluation.

### 4. Run the evaluation

```bash
python3 examples/common/mm_eval/ocrbench.py run --model gemma    # single image
python3 examples/common/mm_eval/covost.py   run                  # audio
python3 examples/common/mm_eval/mmmu.py     run --model qwen     # multi-image
python3 examples/common/mm_eval/mvbench.py  run --model gemma    # video
```

`run` performs the eager reference, the runner batch and the score comparison
in sequence. `PTE_DIR`, `BINS_DIR` and `WORK_DIR` are read from `env.sh` and
can be overridden with `--pte-dir`, `--bins-dir` and `--work-dir`. Add
`--limit 10` to run a few samples only.

### 5. Read the results

The results are written to `WORK_DIR`:

| File | Content |
|---|---|
| `score_pte.txt` | PTE score, score delta against eager and item-level agreement |
| `score_eager.txt` | Score of the eager reference |
| `pte.txt` | Token sequences emitted by the runner |
| `eager.txt` | Token sequences emitted by the eager reference |

### Running the steps separately

Use this when investigating a problem. `eager` writes the token sequences to
stdout, so redirect them to a file:

```bash
B=examples/common/mm_eval; M=$BINS_DIR/mmmu/manifest.txt; META=$BINS_DIR/mmmu/meta.jsonl
python3 $B/mmmu.py eager --model gemma --manifest $M > $WORK_DIR/eager.txt
build/release/executorch_npu_mm_session gemma4batch $PTE_DIR/model.pte \
    $PTE_DIR/ascend.weights.package.ge_aot.ptd $M 0 mm-eval 64 1,106,50 512 > $WORK_DIR/pte.txt
python3 $B/mmmu.py score --tokens $WORK_DIR/pte.txt --meta $META --compare $WORK_DIR/eager.txt
```

The runner invocation above is the Gemma4 form. Qwen3.5 uses `batch` mode with
end-of-sequence id `248044` and without the trailing window argument. Run
`python3 <script> <subcommand> --help` for the full option list.

## Datasets

| Benchmark | Source | Environment Variable |
|---|---|---|
| OCRBench | HF `echo840/OCRBench` (test parquet, 1,000 items) | `OCRBENCH_PARQUET` |
| CoVoST2 | HF `fixie-ai/covost2` (`en_de/test-00000-of-00008.parquet`; X→en uses test shard0 from 21 `{lang}_en` subsets) | `COVOST_PARQUET` / `COVOST_XEN_DIR` |
| MMMU | HF `MMMU/MMMU` (snapshot, 900 validation items) | `MMMU_SNAPSHOT` |
| MVBench | HF `OpenGVLab/MVBench` (`json/*.json` + extracted `video/*.zip`; `fine_grained_pose` NTU videos are not redistributed and are skipped automatically) | `MVBENCH_ROOT` |

Models: point `MODEL` / `MODEL_PATH` to a local `Qwen3.5-0.8B` or `gemma-4-E2B-it` directory.

## File Inventory

| File | Role | Models / Modes |
|---|---|---|
| `ocrbench.py` | Single-image OCRBench (`prepare` / `eager` / `score` / `run`) | `--model qwen\|gemma` (native dynamic vision, strict protocol scoring) |
| `covost.py` | Audio CoVoST2 (`prepare` / `eager` / `score` / `run`) | Gemma4, `--split ende\|xen` (7.5s windowed waveform padding + 13a/sacrebleu BLEU) |
| `mmmu.py` | Multi-image MMMU (`prepare` / `eager` / `score` / `run`) | `--model qwen\|gemma` (Qwen `--variant inline\|prepended\|subset`; Gemma multi-image inline) |
| `mvbench.py` | Video MVBench (`prepare` / `eager` / `score` / `run`) | `--model qwen\|gemma` (Qwen 16 frames `--variant full\|fga`; Gemma 8-frame native dynamic-K (up to 280 soft tokens/frame), 19 tasks × 10) |
| `_common.py` | Shared helpers (binary I/O, runner invocation, greedy decode loop, Qwen/Gemma multi-image eager core, multiple-choice scoring) | Shared by all 4 benchmark scripts |
| `env.sh.example` | Environment variable template | Common |

## Conventions

- All `prepare` stages are deterministic (no unseeded sampling; subset rules are fixed in code), guaranteeing identical bins for identical inputs;
- `eager` reference and `mm_session` runner batches **must consume the exact same bins and `manifest.txt`**;
- `eager` allocates a fresh KV/GDN cache per case so state never leaks across requests;
- Use `score --compare` for PTE-vs-eager parity reports (total delta, per-category delta, item-level agreement rate);
- Default decode budgets: OCRBench 32, CoVoST 48, MMMU/MVBench 64 (override via `--max-steps`, e.g., 128/512/2048 for official-alignment reruns);
- Gemma multi-image/video PTEs require `--with-scatter-prefill` with scatter K upper bound covering ΣK (`mm_pt2.py --scatter-n-max`, default 8 = 8×280 = 2240) and `MAX_SEQ_LEN=4096`; single-image/audio artifacts are unaffected.
