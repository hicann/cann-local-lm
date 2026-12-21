# DFlash speculative decoding

[简体中文](dflash.md) | English

The Gemma4 and Qwen3.5 `export-pt2`, `export-pte` and `session` entry points default to ordinary decoding. You can also request it explicitly with `--provider off`. Pass `--provider dflash` to each stage to use DFlash. Existing ordinary PTE/PTD pairs continue to use the original session command.

## Target and draft checkpoints

Before running `export-pt2 --provider dflash`, download both the **target model** and its **paired DFlash / DFlash2 draft checkpoint** (HuggingFace safetensors format, not GGUF) to local directories on the CPU export host:

| Family | Target model | Paired draft checkpoint (example) | Draft config requirement |
|---|---|---|---|
| `gemma4` | [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it) | [rasyosef/gemma-4-E2B-it-dflash2](https://huggingface.co/rasyosef/gemma-4-E2B-it-dflash2) | DFlash2 (`"speculators_model_type": "dflash2"` in `config.json`) |
| `qwen3_5` | [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | [Moonlight556/Qwen3.5-0.8B-DFlash](https://huggingface.co/Moonlight556/Qwen3.5-0.8B-DFlash) | DFlash (`"dflash_config"` in `config.json`) |

You can download the checkpoints using `hf download` or the repository's `scripts/pull_models.sh` (`git-lfs`), for example:

```bash
# Download from HuggingFace (Gemma4 requires accepting the license and authenticating on HuggingFace)
hf download google/gemma-4-E2B-it --local-dir /path/to/models/gemma-4-E2B-it
hf download rasyosef/gemma-4-E2B-it-dflash2 --local-dir /path/to/models/gemma-4-E2B-it-dflash

hf download Qwen/Qwen3.5-0.8B --local-dir /path/to/models/Qwen3.5-0.8B
hf download Moonlight556/Qwen3.5-0.8B-DFlash --local-dir /path/to/models/Qwen3.5-0.8B-DFlash
```

Equivalent mirrors (such as ModelScope) or custom-trained DFlash / DFlash2 checkpoints are also supported as long as the draft checkpoint matches the target model's `hidden_size`, `vocab_size`, and target layer count. Both target and draft checkpoints are required on CPU during capture (`export-pt2`); on-device `session` runs only need the target configuration, tokenizer, and compiled package.

## Export and run

Start at the repository root with the CANN export environment active. This example pairs Gemma4 with its DFlash2 checkpoint. Set the paths and SoC for your machine and choose a separate output directory. See [Model export](export_en.md) and [C++ runtime](runtime_en.md) for environment setup.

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

For Qwen3.5, set `FAMILY=qwen3_5`, choose a fresh output directory, and point `MODEL` and `DRAFT` to a matched pair such as `Qwen3.5-0.8B` and `Qwen3.5-0.8B-DFlash`. Run `bash examples/scripts/build_chunk_gdn_proto.sh` from `executorch_npu` before `export-pte` to build Qwen's Chunk GDN operator registration.

| Option | Meaning |
|---|---|
| `--model-path` | Target checkpoint directory for `session`. Defaults to the `MODEL_PATH` environment variable. |
| `--draft-model` | Paired local DFlash checkpoint for capture. Inference uses the target configuration, tokenizer and compiled package. |
| `--draft-tokens K` | Maximum proposals per round at capture. Defaults to the checkpoint block size minus one. A session can request any value from 1 to this maximum and defaults to the maximum. |
| `--verify-width W` | Rows per target verifier call. Choose 1 through K+1 at capture. Defaults to K+1. |
| `--max-seq-len` | Context capacity shared by prompt and generated tokens. The session reads the captured value from the PTE. |
| `--runner` | Optional path to the DFlash runner. The session defaults to `executorch_npu_dflash_runner` in the build directory. |

The sum of the prompt length and the generation budget must fit within the artifact's `max_seq_len`. The ordinary runner, single-request DFlash runner, and resident DFlash benchmark all reject requests that exceed this limit.

## Artifacts and execution

`export-pt2` captures dynamic prefill, block draft and target verifier graphs on CPU. `export-pte` compiles `prefill`, `draft_block`, `verify` and `verify_single` into one `model.pte` with a companion `ascend.weights.package.ge_aot.ptd`. Deploy both files from the same build in one directory.

`export-pte` loads one PT2 at a time. The three target methods share host storage for frozen parameters with matching names, shapes, types, and bytes. Each PT2 contains the parameters needed to compile its own method.

New DFlash exports use artifact ABI 2. Deploy the DFlash runner and Ascend backend with ABI 2 support on the device before loading the package. A backend that supports only ABI 1 reports an incompatible artifact ABI at load time.

The target processes the prompt and projects selected layer outputs into context for the draft. DFlash proposes a block of tokens. The target compares them with its greedy predictions in order. The runner commits KV caches, draft context and model state for the accepted prefix and uses the target token at the first mismatch.

With `W=1`, the runner verifies only the first token of each group and skips drafting and cross-group draft comparisons. The `candidates` counter records the draft tokens sent to the target verifier, and `accepted_drafts` records how many of those tokens were accepted. The `boundary_reuse_hits` counter records when the first token of the next group matches the next candidate in the current draft block.
