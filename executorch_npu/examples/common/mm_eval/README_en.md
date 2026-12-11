# Multimodal Evaluation Suite (`mm_eval`)

Self-contained evaluation toolkit covering four multimodal benchmarks
(single-image OCRBench, audio CoVoST2, multi-image MMMU, video MVBench):
**one file per benchmark**, each exposing four subcommands — `prepare`
(deterministic dataset preparation), `eager` (NPU eager reference),
`score` (metric computation and comparison), and `run` (end-to-end eager +
PTE runner + score comparison).

> **Prerequisite (Depends on PR #143)**: This suite imports `examples/{qwen3_5,gemma4}/export/*` and invokes `build/release/executorch_npu_mm_session` introduced by PR #143.

See `docs/design/multimodal/overview_for_test_en.md` (companion test-overview PR) for test plans and pass
criteria, and `docs/design/multimodal/README_en.md` (K3/C6) for gate
definitions.

## Workflow

```text
1. Download datasets (see table below) and model weights, adapt env.sh from
   env.sh.example, and run `source env.sh`.
   Extra evaluation dependencies:
   `pip install pyarrow==26.0.0 soundfile==0.14.0 opencv-python-headless==5.1.0 sacrebleu==2.6.0`
   (pinned in `requirements-examples.txt`).
2. Prepare deterministic binary inputs (CPU):
   python3 ocrbench.py prepare --model qwen|gemma ...
   python3 covost.py   prepare --split ende|xen ...
   python3 mmmu.py     prepare --model qwen|gemma ...
   python3 mvbench.py  prepare --model qwen|gemma ...
3. Export and compile the PTE via `examples/{qwen3_5,gemma4}/export/mm_pt2*.py`
   and `mm_pte.py`.
4. After `source env.sh`, run end-to-end evaluation (eager + mm_session PTE + score):
   Single image (OCRBench): python3 ocrbench.py run --model qwen|gemma
   Audio (CoVoST2)        : python3 covost.py   run
   Multi-image (MMMU)     : python3 mmmu.py     run --model qwen|gemma
   Video (MVBench)        : python3 mvbench.py  run --model qwen|gemma
5. Outputs are written to `$WORK_DIR`: `eager.txt`, `pte.txt`, and `score_*.txt`.
```

Each subcommand (`prepare`, `eager`, `score`, `run`) can also be invoked
independently; run `python3 <bench>.py <subcmd> --help` for full options.
NPU toolchain variables (`set_env.sh`, `PYTHONPATH`, `LD_LIBRARY_PATH`,
`ACL_SOC_NAME`, etc.) are supplied by `env.sh` (template: `env.sh.example`).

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
