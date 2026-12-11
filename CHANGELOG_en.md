# CHANGELOG

English | [简体中文](CHANGELOG.md)

> This document records important changes for each version, listed in reverse chronological order.

## 2026.11

- executorch_npu adds **full-chain multimodal support** (single image / audio / multi-image / video; dual-artifact bypass leaves text-only export paths and artifacts untouched):
  - **Qwen3.5** (`examples/qwen3_5/export/{vision,mm,mm_pt2,mm_multi_pt2,mm_pte}.py` + `inference/mm_demo.py`): vision-tower export surgery with zero edits to `modeling.py`, covering fixed canvas, fully dynamic native resolution (`--dynamic-vision`), packed multi-image/video vision encoding (fixed-length `cu_seqlens` + host-built block-diagonal mask), scatter dynamic-N prefill, and host-injected M-RoPE positions;
  - **Gemma4** (`examples/gemma4/export/{vision,audio,mm,mm_pt2,mm_pte}.py`): native dynamic-K vision (zero stretching, `slot_indices` + in-graph gather, up to `2520/9=280` soft tokens per image), `audio_encode` as the 4th method (`--with-audio`, fixed 750-frame window + SUR-AU-1..5 rewrites), scatter dynamic-N prefill (`--with-scatter-prefill` / `--scatter-n-max` covering multi-image and 8-frame video), reusing the text `ExportWrapper` unchanged as `mm_decode`;
  - **Manifest-driven compilation & C++ runner** (`examples/common/export.py` + `tools/mm_session.cpp`): export entries emit `mm_pt2_summary.json` and `mm_pte` compiles all declared methods into a unified single PTE by default (`--split`/`--only` for memory-constrained hosts); `executorch_npu_mm_session` supports single-image validate/demo/batch, multi-window audio (with `K_w=1` GE size-1 guard), multi-image/video batching, and generic spec-driven `replay`. The evaluation suite (`examples/common/mm_eval/`) and bilingual design volumes (`docs/design/multimodal/`) are delivered in companion PRs.
- Embedding weights and scale merged into a single `embedding_weights` file (four-segment layout: main table → per_layer table → main scale → per_layer scale; no file header, no inter-segment padding); the engine read side now loads the single file — table/scale are replaced atomically in one file, eliminating silent mismatch from updating only one of them, and one fewer deployment artifact
- `embedding_dequant_scale` config key deprecated: a leftover non-empty value only produces a WARN and does not affect parsing; existing dual-file artifacts must be re-exported under the new four-segment layout before loading
- With identity (per_layer segments) enabled, the whole-file total length must exactly equal the four-segment sum (load-time validation, guarding against row width W mismatching the file/graph)

## 2026.10

- Converter current capabilities: HuggingFace model → epair export (torch.export + FX→GE conversion + weight separation), supports W4A8 quantization
- Engine current capabilities: three-layer inference engine architecture, supports Continuous Batching, KV Cache management, asynchronous streaming inference, multi-turn continuation, request cancellation
- Fix omc output reading by actual dtype (FP16/BF16 golden comparison false positive)
- CLI parameter simplification: dtype derived from `--target-soc`, `--use-embeddings` fixed to True
- Quantization operator dump + simulated inference + hook consistency verification
- Converter documentation cleanup (removed 8 deprecated docs, merged converter_design into README)
