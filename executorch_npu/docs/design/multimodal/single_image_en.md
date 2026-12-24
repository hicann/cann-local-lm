# Multimodal Design · Volume I: Single Image (image→text)

> The multimodal design series has three volumes: single image (this
> document), [audio](audio_en.md), and [multi-image & video](multi_image_video_en.md).
> The shared framework conventions (three-stage decomposition and session
> loop / A1-A2-A3 host protocol / runner modes / AOT surgery discipline /
> noise band / acceptance template) are in the [README](README_en.md), shared by
> all three volumes; the latter two volumes define increments on top of this
> one. For the existing text-chain design see
> `../qwen3_5_export_design_en.md` and `../gemma4_e2b_it_export_design_en.md`.

## 1. Overall Functionality to Deliver

### 1.1 Scope

- **Single-image QA**: given one image and a text prompt, perform vision
  encoding, image-text fusion prefill, and autoregressive decoding entirely
  on device, emitting a text token stream (stopping on EOS or a step cap);
- **Models covered**: Qwen3.5 (dynamic block-count route) and Gemma4
  (aspect-preserving native canvas, dynamic-K route); the architecture is
  model-agnostic — new models plug in via an adaptation layer;
- **Artifact-based delivery**: all capabilities live in compiled artifacts
  (PTE/PTD) and the C++ runner; no Python and no training-framework
  dependency at the deployment side;
- **Zero impact on the text chain (hard constraint)**: the existing
  text-only export entries, artifact bytes, and runtime protocol stay
  exactly unchanged; multimodal is a strictly additive set of artifacts.

### 1.2 Non-goals (this phase)

Multi-image, video, audio (see series volumes II and III); weight
quantization; multimodal continuous-batching scheduling; training and
fine-tuning.

### 1.3 Quality goal

The compiled chain is **task-level lossless** relative to the HF eager
reference: numerical gates quantify this level by level (§3), and on public
benchmarks the PTE-vs-eager task-score difference stays within the greedy
flip noise band (the noise band being last-bit rounding-level differences
produced by bf16 reduction-order changes, cosine ≥ 0.9999 order).

## 2. Implementation Plan

### 2.1 Overall architecture

The three-stage decomposition, four-layer division of labor, and session-loop
template are in the README's framework conventions; the single-image chain
instantiates the methods as:

| Method | Responsibility | State role |
|---|---|---|
| `vision_encode` | pixel tensor → image features [K, hidden] | stateless |
| `mm_prefill` | consumes prefix + image features + suffix in one pass → first token + KV | state reset owner |
| `mm_decode` | token-by-token generation | state consumer |

**What is added relative to the text chain (prefill/decode)**: an entire
vision front-end network (the vision tower — its own weights, its own dozens
of layers, turning pixels into features [K,hidden] in the LLM embedding
space), i.e. vision_encode; mm_prefill is an input generalization of the
text prefill (pure ids → ids segments + feature segments); mm_decode is
unchanged. Reasons vision_encode is its own method: ① different call
frequency (called per image — multi-image/video call it N times while
prefill runs once; in multi-turn sessions the image is encoded once and the
features reused); ② a different dynamic-dim system (P/K vs S, each declaring
its own ranges and capacity budget); ③ the natural boundary for host-side
consistency checks (A3) between the two stages; ④ extensibility — a new
modality = a new encode method (the audio volume's audio_encode is the
fourth), prefill/decode untouched; ⑤ compile resources — joint-compile memory
stays within the compile-machine budget thanks to in-repo optimizations.
Note that method separation is a logical necessity; physically all methods
are **unified into a single PTE** (§2.6, a design requirement).

Single-image end-to-end flow:

```mermaid
flowchart LR
    U["image + text"] --> A1["host A1<br/>image preprocessing"]
    A1 --> VE
    VE --> A2["host A2/A3<br/>layout + checks"]
    A2 --> PF
    PF --> DC
    DC -->|"EOS"| OUT["text output"]
    DC -->|"not EOS"| DC
    PF -. "KV state" .-> DC
    class A1,A2 host
    subgraph P1["model.pte · encoding"]
        VE["vision_encode<br/>image → features"]
    end
    subgraph P2["model.pte · fusion & decoding"]
        PF["mm_prefill<br/>→ first token"]
        DC["mm_decode<br/>token-by-token"]
    end
    classDef host fill:#fef9c3,stroke:#ca8a04
    style P1 fill:#dbeafe,stroke:#3b82f6
    style P2 fill:#dbeafe,stroke:#3b82f6
```

*(Yellow = host steps; the two blue boxes are methods inside the same
model.pte, shown separately by invocation phase.)*

### 2.2 Host protocol (A1/A2/A3, single-image extensions)

The A1/A2/A3 role division is in the README; the single-image increments,
split by model:

| Stage | Qwen3.5 (dynamic block-splitting route) | Gemma4 (fixed-canvas route) |
|---|---|---|
| A1 image preprocessing | training-identical smart_resize, dynamic block splitting → packed pixels [P,C] + grid_thw [1,3] | aspect-preserving resize + tail blanking → fixed canvas [1,2520,768] + canvas positions + slot_indices [K] (K = valid blocks / merge ratio) |
| A2 positions | M-RoPE 3-D [3,1,S] (same algorithm as get_rope_index) | 1-D sequential [S] |
| A2 masks | single causal mask | dual masks (sliding-window + full) |
| A2 extra metadata | — | image_ids [K] (pad ids; host-supplied in concat form, used in-graph to form `full_ids` and compute `per_layer_inputs`) |

Common to both models: A2 splits the prefix/suffix text segments at the
placeholder block and performs capacity checks; A3 verifies image-token
count == feature-row count == placeholder-block length, and ΣS+K ≤
max_seq_len; over-budget or inconsistent inputs are deterministically
rejected.

### 2.3 Surgery specifications and equivalence-preserving rewrites

The AOT-legality principles (the two legal shape/value channels, the single
illegal value-to-structure form, the three dispatches) are in README K1.
All single-image surgery points belong to the **① value→structure (AOT
illegal)** class (the single-image chain encountered no unsupported-op or
mis-lowering classes; those appear in the audio and multi-image volumes'
§2.3):

| ID | Original form | Root cause → approach | Rewrite (code location) | Equivalence |
|---|---|---|---|---|
| SUR-SI-1 | per-image split/loop in vision attention | **① value→structure**: loop count and slice boundaries decided by cu_seqlens values; under the single-image protocol there is always exactly one segment → degenerates to whole-segment equivalent computation, removing the in-graph split | instance-level class replacement with whole-segment attention (qwen3_5/export/vision.py dynamic-vision wrapper) | bitwise |
| SUR-SI-2 | masked_scatter fusion + count assertion | **① value→structure**: the assertion is in-graph control flow; scatter locates by mask values → fusion becomes concatenation, checks move to the host | LLaVA-style three-input concat (E4); consistency checks moved out to A3 (both models' export/mm.py prefill wrappers) | bitwise (against the original fusion path) |
| SUR-SI-3 | grid structure deciding interpolation indices/weights and block coordinates (Qwen) | **① value→structure**: grid size (h,w) determines interpolation tensor shapes → structural information tensorized; the grid becomes values | host precomputes (training-identical smart_resize) and injects; grid structure encoded into metadata-tensor values (route A; host-side `qwen3_5/export/vision.py` `precompute_grid_metadata`; consumer side qwen3_5/export/vision.py `DynamicVisionEncoderWrapper`, co-located with SUR-SI-1) | bitwise |
| SUR-SI-4 | Gemma blanking removal (boolean indexing) | **① value→structure**: output row count = valid block count (decided by canvas content) → structuralized: the row count is carried by an input's length | host slot indices + in-graph gather; K rides the index-input length as a dynamic dim (route B; gemma4/export/vision.py) | bitwise |
| SUR-SI-5 | Gemma "recover image ids from embeddings" | **① value→structure + memory blow-up**: nonzero's output rows are value-decided, and the full-vocab comparison materializes a [1,S,vocab,hidden] intermediate → host builds the ids directly | image_ids as the Nth input; in-graph only cat + lookup (gemma4/export/mm.py) | bitwise |

### 2.4 Encoding and fusion contracts (model-specific)

**Common to both models**

- **Fusion (E4)**: LLaVA-style three-input concat —
  `mm_prefill(prompt_before, image_embeds, prompt_after, positions, mask…)`;
  the embedding lookup and concatenation happen in-graph; the original
  masked_scatter fusion and count assertion do not enter the graph — the
  consistency check moves to the runner host side (A3). Equivalence is gated
  bitwise against the original fusion path. The multi-image volume
  generalizes fusion to the **scatter dynamic-N contract**
  (full_ids+pos+feats, input count independent of N) — single image is its
  N=1 degeneration, and the two are bitwise equivalent (multi-image volume
  §2.4). **Delivery mapping**: scatter is the formal multimodal fusion
  contract (README K2); the Qwen single-image PTE delivers the concat form
  (the earlier delivered baseline) while the Gemma unified PTE (single
  image + audio) delivers the scatter form — the two forms are bitwise
  equivalent per the G2/G0' gates and interchangeable for evaluation.
- **State reset**: mm_prefill zeroes the cumulative length with a constant
  (reset owner), avoiding an input whose length is a multi-symbol expression.

**Qwen3.5: dynamic canvas (route A)**

- **Vision encoding**: the total block count P is a bounded dynamic dim
  (constructed as P=4K by the merge ratio, so divisibility holds by
  construction); the grid structure (h,w) is encoded into metadata-tensor
  values (interpolation indices/weights, block coordinates, sequence
  boundaries), precomputed and injected by the host with the
  training-identical smart_resize; the output K=P/4 is a dynamic dim. One
  artifact covers any resolution/aspect ratio with no geometric distortion.
- **Positional encoding**: M-RoPE 3-D positions `[3,1,S]` (the model's own
  get_rope_index algorithm), computed host-side and delivered as a graph
  input; decode position = past_len + delta.
- **Masks**: a single causal mask — the text tower has only one mask
  semantics (standard lower-triangular full causal; the causality of its 3:1
  linear_attention hybrid layers is intrinsic to the recurrence and needs no
  explicit mask), host-built, with the kv dim fixed at max_seq_len.

**Gemma4: native fixed canvas + dynamic K (route B)**

- **Vision encoding**: "fixed" refers only to the processor's upstream
  contract: any image, after an **aspect-preserving resize**, is tail-blanked
  into a fixed 2520-block input tensor (constant shape, **zero stretching, no
  geometric distortion**). The valid content is dynamic: the host derives the
  valid feature count K (= valid blocks // merge ratio, varying per image)
  and the slot indices from the blanking; the in-graph gather removes the
  blanks, and K rides the index-input length as a dynamic dim. The protocol
  guarantees the valid slots form a contiguous prefix with a fixed block
  count per slot (host-verified per image). One artifact covers all aspect
  ratios. The difference from route A is only the level at which dynamism
  appears: A's input block count P is dynamic (the processor splits by
  original size), B's input shape is constant while the output feature count
  K is dynamic (the processor's fixed canvas) — both are aspect-preserving
  native-resolution routes.
- **Positional encoding**: 1-D sequential positions; decode derives them
  in-graph from cache_position (the decode wrapper directly reuses the text
  export wrapper).
- **Masks**: dual masks — the text tower alternates 4:1 between
  sliding_attention (sliding-window causal mask, window 512: lower triangle
  ∩ last 512 positions) and full_attention (full causal mask); each layer
  takes its own by layer type (image tokens sliding out of the window in
  local layers is the model's native semantics, faithfully replicated). Both
  are host-built with the kv dim fixed at max_seq_len.
- **PLE contract**: the wrapper calls `get_per_layer_inputs(full_ids)` in-graph to supply `per_layer_inputs` explicitly (avoiding the 111GiB embedding inversion); the lookup-id sequence for the image
  slots (`image_ids`) is host-built as the Nth input, with only concat and
  lookup in-graph (avoiding the official code's "recover ids from embeddings"
  path — doubly infeasible due to the full-vocab comparison's memory blow-up
  and its value→structure form).

### 2.5 Dynamic shapes and capacity budget

S1 (prefix), S2 (suffix), K (image feature count), and S_total are
independent bounded dynamic dims; the identity S_total=S1+K+S2 is recorded
as a deferred runtime assertion via in-graph broadcast ops, and the runner
supplies consistent dims by construction. The interval budget satisfies the
sum constraint: the sum of per-dim upper bounds ≤ max_seq_len (knobs: text
segment caps / image token cap, re-balanced per product form).

### 2.6 Artifact organization and runner

**Artifact inventory (per model · single-image chain)** — **PTE unification
(design requirement)**: a single model.pte (three methods packaged together)
+ a single model.ptd:

| Contained method (same PTE) | Inputs | Outputs |
|---|---|---|
| vision_encode | Qwen dynamic (5 inputs): pixel_values [P,C] + interp_indices [P,4] + interp_weights [P,4] + position_ids [P,2] + cu_seqlens [2] (`grid_thw` is host-side precomputation only, not a runtime graph input); Gemma native (3 inputs): fixed canvas [1,2520,768] + positions [1,2520,2] + slot_indices [K] (dynamic K) | image features [K,hidden] (Qwen K=P/4; Gemma hidden=1536) |
| mm_prefill | prefix ids [1,S1], image features [K,hidden], suffix ids [1,S2], positions (Qwen M-RoPE [3,1,S] / Gemma 1-D [1,S]), masks (Qwen single / Gemma dual); Gemma concat form additionally takes image_ids [1,K] (`per_layer_inputs` is computed in-graph from `full_ids`) | first-token logits [vocab]; KV state written to the device registry (reset owner) |
| mm_decode | token_id [1,1], cache_position [1], positions (Qwen only [3,1,1]; none for Gemma; neither model takes an external mask input in decode) | logits [vocab] (1-D); KV state read/write (consumer) |
| — (model.ptd) | content-addressed model weights (external constant data, not compute graph), injected into GE by name at runtime | — |

This section covers **how the methods cooperate into one session** (the
session-loop template is in the README):

```text
A1 artifacts → vision_encode → features [K,hidden]
A2 layout → mm_prefill → first token (host takes logits argmax)
          → mm_decode loop until EOS (each step feeds the previous token)
```

Single-image runner increments: in batch mode the runner synthesizes
positions/mask per the A2 rules (evaluation determinism); validate compares
against eager reference bins stage by stage over the three-stage session.

## 3. Acceptance Method

### 3.1 Numerical gates (all must pass before delivery)

| Gate | Content | Pass line |
|---|---|---|
| G0 surgery equivalence | surgery wrapper vs original forward (real weights, target device, random and real images, both blanked and full-canvas inputs) | bitwise identical |
| G1 text zero-impact | text PT2 hashes before/after the change; text evaluation regression | sha256 byte-identical; scores do not regress |
| G2 fusion equivalence | concat path vs original masked_scatter path (incl. PLE and other auxiliary contracts) | bitwise identical |
| G3 state handoff | decode output after the prefill→decode handoff vs eager reference | cosine ≥ 0.99 and no illegal values (script-enforced); argmax identity is a recorded item (identical in every measured run; automatic enforcement is a follow-up) |
| G4 artifact numerics | three-stage artifact replay vs eager reference bins (both random and real image sets) | per-stage cosine ≥ 0.99, no illegal values (script-enforced); argmax identity is a recorded item (identical in every measured run) |
| G5 end-to-end | demo generation on a real image | semantically correct (human review); greedy token stream identical to eager or differing within the C5 noise band |
| G6 evaluation alignment | **primary acceptance benchmark: OCRBench** (Qwen3.5's official vision benchmark, strict-protocol substring-match total, full 1000 questions), PTE vs eager on the same bins under the same protocol (generation protocol: acceptance max_steps=32; official-alignment rerun 128 steps, Qwen PTE 746 vs official 745) | README K3 count-class criterion \|Δ\| ≤ 2σ with σ=√(n(1−agreement)) (measured ±6 questions = 0.46σ/0.56σ); per-category differences ≤ a few questions; token-level agreement disclosed, not gated (C5); the HMER double-zero phenomenon is disclosed in README K3 |

Benchmark selection (the four modalities' primary benchmarks with official
reference values, extended reference lists, scale and scoring conventions)
is unified in README "Key Changes" K3.

### 3.2 Performance and resources

- Per-stage latency baselines (P99) established per model; the dynamic-canvas
  form must not regress against its static-equivalent baseline;
- the three-method joint compile completes within the 70.3GB-cgroup compile
  pod: after the memory optimizations the bf16 joint-compile peak measures
  59.8GB with rc=0 (before the optimizations it exceeded 70GB and was
  memcg-OOM-killed; `mm_pte --split`/`--only` remains available for
  memory-constrained hosts, and this before/after contrast is recorded in
  this volume and the acceptance notes); **the joint compile
  must run alone on the compile machine** — the 59.8GB peak leaves only
  ~10GB headroom under the 70.3GB cgroup, and running concurrently with any
  other compile or large eager job exceeds the limit and gets the pod killed
  (verified by the 2026-11-30 concurrent-overlimit incident);
- weight deduplication effective (the unified form shares a single weight
  copy); KV memory on the same budget as the text chain — multimodal
  introduces no extra resident device memory.

### 3.3 Engineering acceptance

- lint/format all green; documentation bilingual and complete
  (design/README/CHANGELOG);
- the full command chain is reproducible: export → gates → compile →
  validate → demo → batch, each step with an independent entry point and
  explicit arguments;
- gates and evaluations scripted and CI-integrable (when devices are
  available);
- evaluation support — scripts ship in-repo under
  `examples/common/mm_eval/` (dataset sources, script inventory and one-shot
  drivers in its README): dataset preparation (parquet → per-case bins + manifest + meta),
  OCRBench strict-protocol substring scoring (`ocrbench.py score`; `--compare`
  emits total/per-category deltas and per-item agreement), eager reference
  evaluation scripts (same bins and protocol as the PTE, outputs directly
  diffable).
