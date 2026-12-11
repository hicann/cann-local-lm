# Multimodal Design Documents

Design of the image→text / audio→text / multi-image & video capabilities,
organized as three volumes (sharing one set of architectural principles and
one acceptance framework, each volume adding its modality incrementally):

| Vol. | Document | Scope |
|---|---|---|
| I | [single_image_en.md](single_image_en.md) | Single image: dual-canvas route, surgery specifications, fusion and model-specific contracts, artifact inventory, G0-G6 acceptance |
| II | [audio_en.md](audio_en.md) | Audio: audio_encode as the fourth method, fixed-window host protocol, five classes of equivalence-preserving rewrites (incl. ④ interface-semantics mismatch), reuse of the single-image prefill/decode |
| III | [multi_image_video_en.md](multi_image_video_en.md) | Multi-image & video: N-segment packed vision, block-diagonal mask, scatter dynamic-N fusion, video reduced to multi-image, N=1 degeneration-compatibility gates |

Every volume is organized in three parts: **overall functionality to deliver /
implementation plan / acceptance method**, and §2 follows the same skeleton:
**2.1 overall architecture → 2.2 host protocol (modality extensions) →
2.3 surgery specifications and equivalence-preserving rewrites → 2.4 encoding
and fusion contracts → 2.5 dynamic shapes and capacity → 2.6 artifact
organization and runner**. Framework-level shared conventions live in this
README; the key changes of multimodal relative to the text chain are in
"Key Changes" (K1-K3); each volume only covers its own modality increment.
For the existing text-chain design see `../qwen3_5_export_design_en.md` and
`../gemma4_e2b_it_export_design_en.md` in the parent directory.

## Framework Conventions (shared by all three volumes, C1-C6)

### C1 Three-stage decomposition and session loop

Inference is decomposed into multiple independently compilable methods
(physically unified per chain into a single PTE; the delivered topology is
in K2). All three volumes share the same skeleton:

| Method role | Responsibility | State role |
|---|---|---|
| encode family (vision_encode / audio_encode) | modality input → features [K, hidden] | stateless |
| `mm_prefill` | consumes text segments + feature segments in one pass → first token + KV | state reset owner |
| `mm_decode` | token-by-token generation | state consumer |

Four-layer division of labor:

```text
┌ host protocol layer ─ A1 feature extraction / A2 sequence layout & metadata / A3 consistency checks
├ export layer ──────── model-adaptation wrappers + surgery → EP/PT2 (fake-tensor tracing, CPU-capable)
├ compile layer ─────── GE offline compilation → PTE + weight PTD (content-addressed dedup)
└ runtime layer ─────── C++ runner: state namespace binding, session loop, evaluation batching
```

Session-loop template (orchestrated by the runner; each volume's §2.6 gives
the modality-specific data flow):

```text
A1 artifacts → encode (vision/audio) → features [K,hidden]
A2 layout → mm_prefill → first token (host takes logits argmax)
          → mm_decode loop until EOS (each step feeds the previous token)
```

### C2 A1/A2/A3 host protocol roles

- **A1 feature extraction**: modality input → encoder input tensors
  (pixels/mel) + structural metadata (grids/windows), all computed
  host-side deterministically;
- **A2 sequence layout & metadata**: text-segment splitting, placeholder-slot
  weaving, position/mask construction — every "values decide structure"
  computation happens here and is delivered to the graph as fixed-length /
  dynamic-dim tensors;
- **A3 consistency checks**: pre-execution verification of count/capacity
  constraints (placeholder count == feature rows, ΣS+K ≤ max_seq_len, etc.);
  violations are deterministically rejected.

### C3 Runner modes

| Mode | Purpose |
|---|---|
| validate | stage-by-stage comparison of artifact outputs vs eager reference bins (executor of the G3/G4 gates) |
| demo | single-sample end-to-end session (for G5 human review) |
| batch | manifest-driven batch evaluation, per-sample token streams (for G6) |
| replay | spec-file-driven replay of arbitrary method sequences (regression debugging); model-specific subcommands (gemma4/gemma4demo/gemma4batch/vdyn) are documented in each model's README |

### C4 AOT surgery discipline

The three dispatches (bake-as-constant / dynamic dim / tensorize-host-ify)
are in K1; additionally: **equivalence gates must include an independent
reference** — a self-consistent surgery-vs-in-repo-original comparison
cannot catch interface-semantics-mismatch errors (the lesson of audio
volume §2.3 row 5); surgeries touching official implementations with
dispatch semantics must also be gated against the official (stock
transformers) implementation.

### C5 Noise band

Compiled artifacts and the eager reference differ at the bf16
reduction-order level (measured cross-path absolute logit differences
0.1–0.9); greedy decoding flips ties when the top1/top2 gap falls inside
the noise band, and autoregression amplifies per token — **token-level
agreement decreases with generation length (measured 78%–99.5%); this is a
noise property, not a functional error**. Task-level total-score
differences cancel symmetrically and land in the permille-to-percent range
(the K3 criterion). Agreement is disclosed with reports and is not a gate;
judgement uses task-level score deltas + numerical gates (gate scripts
enforce cosine/bitwise and illegal-value checks; argmax identity is a
recorded item — identical in every measured run).

### C6 Acceptance template

- Gate structure: each volume's §3.1 gate table, **numbered per volume**
  (the gate sets differ across volumes; the same number does not mean the
  same thing across volumes). Semantic mapping:

| Semantics | Volume I | Volume II | Volume III |
|---|---|---|---|
| surgery equivalence | G0 | G0a (in-repo ref) / G0b (official ref) | G0 (N-segment) |
| zero impact | G1 | G1 | G1 |
| fusion equivalence | G2 | G2 | G0' (eager) / G2 (compiled artifacts) |
| state handoff | G3 | — (prefill/decode are the same methods as single image; covered by volume I G3 and this volume's G1) | — (same) |
| artifact numerics | G4 | G3 | G4 |
| end-to-end | G5 | G4 | G5 |
| evaluation alignment | G6 | G5 | G6 |
| video position equivalence | — | — | G3 |

- Benchmark acceptance five steps: prepare data (parquet → bins+manifest+
  meta, deterministic scripts) → build artifacts (export+compile+gates) →
  run the eager reference → run the artifact (same bins, same manifest) →
  score comparison (same scorer with --compare);
- **Protocol elements must be recorded in the acceptance report**:
  generation budget (max_steps), stop conditions (EOS set), prompt
  template, image/audio/video preprocessing parameters, scorer
  configuration, **deterministic subset selection rules (fixed prefix / stratified, no unseeded sampling)** — the
  precondition for "same questions, same protocol".

## Key Changes (multimodal relative to the text chain)

### K1 The value-to-structure problem and rewrite principles

**Problem**: AOT compilation requires the exported graph's shapes and control
flow to be fixed at compile time, while HF eager models are full of
"tensor content (values in memory) determines shape/control flow" patterns —
boolean-mask indexing (output rows = number of true elements), nonzero,
.item() feeding Python branches, loop counts driven by data values, etc. Such
patterns either fail to export, or export a graph that is only valid for the
single traced input.

**Conceptual treatment** (three dispatches; the concrete per-modality
surgeries are in each volume's §2.3):

| Dispatch | Applies to | Treatment |
|---|---|---|
| bake as constant | values that never change at runtime (config constants, architecture parameters) | frozen into the graph at export |
| dynamic dim | runtime-varying sizes whose identity is "shape" (patch count P, feature counts K/K_a, sequence length S) | declared as bounded dynamic dims; the actual size travels with the tensor descriptor; the graph is compiled once |
| tensorize / host-ify | values participating in computation or deciding structure | values that participate in computation → become tensor inputs (grid metadata, image_ids); values that decide structure → the structural computation moves to the host (legal in eager) and its result feeds the graph in a legal form (fixed-length arrays, index tensors, pre-built masks) |

### K2 PTE content changes

**Design requirement: PTE unification** — all methods of a chain are packaged
into a single model.pte, with weights in a single content-addressed,
deduplicated model.ptd (the text chain is likewise a single model.pte).

| Chain | PTE content | Change relative to the text chain |
|---|---|---|
| single image | vision_encode / mm_prefill / mm_decode (three methods) | **new vision_encode method** (vision-tower front end: pixels → features [K,hidden], an entire new network with its own weights); mm_prefill is an input generalization of the text prefill (pure ids → ids segments + feature segments); mm_decode unchanged |
| audio | the three single-image methods + audio_encode (four methods; Qwen3.5 has no audio tower and stays at three) | prefill/decode are **the same method definitions** as single image (the unified 4-method PTE uses the scatter `mm_prefill` contract: `full_ids` with pad at audio slots + `pos` + audio features; single-image concat is also compatible) |
| multi-image/video | packed vision_encode / scatter-fusion mm_prefill / mm_decode | the packed vision method takes pixels + precomputed metadata + fixed-length `cu_seqlens` + block-diagonal mask (6 inputs total; **`grid_thw` is host-side precomputation only, not a runtime graph input**); prefill fusion becomes scatter (full_ids+pos+feats, **input count independent of N — dynamic N, one artifact covers all N≤N_max**) |

**Delivered topology (as used in acceptance)** — "one PTE per chain" holds
per chain; four artifacts coexist across chains (including the Gemma4 `MAX_SEQ_LEN=4096` multi-image/video profile). The **formal prefill
contract is scatter dynamic-N** (the single-image concat three-slot form is
its N=1 special case; the two are bitwise equivalent, see volume III G0'):

| Artifact | Model | Contained methods | Serves |
|---|---|---|---|
| gemma unified PTE (2048) | Gemma4-E2B | vision_encode + audio_encode + mm_prefill(scatter) + mm_decode | single image + audio |
| gemma unified PTE (4096) | Gemma4-E2B | vision_encode + mm_prefill(scatter, `--scatter-n-max 8`) + mm_decode | multi-image + video |
| qwen single-image PTE | Qwen3.5-0.8B | vision_encode(dynamic vision) + mm_prefill(concat, delivered baseline) + mm_decode | single image |
| qwen multi-image PTE | Qwen3.5-0.8B | vision_encode(packed) + mm_prefill(scatter) + mm_decode | multi-image + video |

Cross-PTE cooperation: when memory-constrained hosts split compilation via `--split`/`--only`, `mm_prefill` and `mm_decode` live in separate PTE files (`vision_encode`/`audio_encode` are stateless) and KV state hands off automatically across PTEs through the **(device_id, state_namespace) device-level registry** (same namespace = same session state domain; split and unified forms share this mechanism).

### K3 Acceptance dataset summary (aligned with the official model cards)

One primary acceptance benchmark per modality, all taken from the official
model-card evaluation suites and actually runnable by this design (once
adaptation is complete):

| Modality | Primary benchmark | Official source (reference value) | Scale and capacity requirements |
|---|---|---|---|
| single image | OCRBench (strict-protocol substring-match total) | Qwen official (0.8B: 74.5 non-thinking / 79.1 thinking) | full 1000 questions |
| multi-image | MMMU multi-image subset | Qwen official (0.8B: 49.0 non-thinking / 47.4 thinking); the Gemma4 card only lists MMMU Pro 44.2% (a different benchmark, not used as reference) | Qwen ≥100 questions (158-question subset); Gemma4 all 43 multi-image validation questions (official inline layout); delivered capacity N_max=8 (cu_seqlens fixed at 9 entries), covering the schema requirement (image_1…image_7, ≥7) |
| audio | CoVoST (speech translation, BLEU) | Gemma4 official (E2B: 33.47) | ≥200 real speech clips (segments beyond the 7.5s window use the multi-window split-and-concatenate protocol) |
| video | MVBench (short-video multiple choice) | Qwen official (0.8B: 55.8) | Qwen fixed subset ≥100 clips; Gemma4 19 tasks × 10 questions = 180 clips at 8 frames per clip; delivered capacity N_max=8 (16-frame uniform sampling = 8 segments, exactly full); official fps-dynamic sampling beyond 8 segments is currently unsupported (over-capacity samples excluded and disclosed); N_max≥16 is an evolution direction (requires recompilation); N_max × per-segment patches ≤ P_max (≤20 at 448² frames) is a resource-analysis bound, not a delivery gate |

Official-reference column notes: the paired Qwen card values are the
non-thinking / thinking columns — our greedy non-thinking decoding
corresponds to the **non-thinking column**; **official values are sanity
references only, not gates** (the official harness's generation budget,
shot count, and answer-extraction implementation are not fully public).
**Subset selection rules are fully deterministic (fixed prefix / stratified, no unseeded sampling)** (the
reproducibility precondition for the MMMU 158-question and MVBench subsets,
part of "same questions, same protocol").

Unified criterion: PTE vs eager on the **same questions under the same
protocol** (protocol-element recording requirements in C6). **Acceptance
criterion (derived from the C5 noise model)**: with n questions and
answer-level agreement a, the number of discordant questions is d=n(1−a);
under C5's symmetric tie-flip model each discordant question flips either
way with equal probability, so the total-score difference Δ has random
spread σ=√d=√(n(1−a)). The criterion:

- **count-based benchmarks: |Δ| ≤ 2σ** (σ=√(n(1−a)); adapts to sample size
  and agreement automatically);
- **BLEU-based (CoVoST): macro-average difference ≤ 0.5 points and
  per-direction differences ≤ a few points** (continuous scores do not fit
  the question-count σ model);
- per-category differences ≤ a few questions (points); token-level agreement
  disclosed with the report, not gated (C5).

Measured verification (all ≤2σ / within gates):

| Benchmark | n | agreement a | σ=√(n(1−a)) | observed Δ | Δ/σ |
|---|---|---|---|---|---|
| OCRBench Gemma | 1000 | 82.8% | 13.1 | +6 | 0.46 |
| OCRBench Qwen | 1000 | 88.4% | 10.8 | +6 | 0.56 |
| MMMU multi-image subset @32 steps (prepended image layout) | 158 | 98.7% | 1.4 | −2 | 1.40 |
| MMMU full @512 steps (prepended image layout) | 900 | 89.4% | 9.8 | −9 | 0.92 |
| MMMU full @2048 steps (inline layout, official-alignment protocol) | 900 | 85.7% | 11.3 | +3 | 0.26 |
| MVBench fga | 200 | 99.5% | 1.0 | +1 | 1.00 |
| MVBench full | 3780 | 98.0% | 8.7 | +2 | 0.23 |
| MMMU multi-image Gemma (inline layout, 64 steps) | 43 | 100.0% | 0 | 0 | 0 |
| MVBench Gemma 19 tasks × 10 (8 frames) | 180 | 93.3% | 3.5 | −2 | 0.58 |
| CoVoST en→de / X→en | 293 / 3619 | 84.3% / 80.0% | — (BLEU class) | −0.14 / −0.08 | within gate |

(Historical note: earlier documents said "total-score difference ≤1‰ order";
under that literal absolute threshold only the MVBench full run would pass —
superseded by the 2σ criterion above.)

**Per-benchmark generation protocol (max_steps / stop conditions)**:
OCRBench 32 steps (acceptance), 128 steps (official-alignment rerun; Qwen
PTE 746 vs official 745); CoVoST 48 steps; MMMU 32 steps (multi-image
subset acceptance), 64/512 (two full rounds), 2048 (official alignment,
inline layout); MVBench 32 (single task), 64 (full); EOS per each model's official set. **Disclosed
category-level phenomenon**: on OCRBench Formula Recognition (HMER) both
models score 0/100 on eager and PTE alike — the models emit verbose text
instead of bare formulas, so the strict substring protocol fails on both
sides equally and the Δ criterion is unaffected; insufficient generation
budget depresses absolute scores (truncation falls with max_steps: Qwen
OCRBench 33.8% at 32 steps → 10.5% at 128), so absolute-score comparisons
against officials require aligned generation budgets.

Extended references (not gates, run on demand): MMMU Pro / OmniDocBench 1.5 /
MATH-Vision / MedXpertQA-MM (published by both the Qwen and Gemma4 cards),
RealWorldQA / MMBench /
AI2D (Qwen vision), FLEURS (Gemma4 audio, E2B official WER 0.09, lower is better),
VideoMMMU / MLVU (Qwen video); LVBench (long video) is excluded for now due
to frame-budget and decode-duration constraints; Gemma4 video benchmarks are
not listed officially; acceptance uses the fixed MVBench subset.
Each volume's §3.1 gate table references this summary.
