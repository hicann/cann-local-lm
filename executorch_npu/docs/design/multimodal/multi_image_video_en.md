# Multimodal Design · Volume III: Multi-Image & Video (multi-image / video→text)

> Series volume III. Framework conventions: see the [README](README_en.md);
> the architectural principles, state contracts, and acceptance framework
> carry over from [volume I (single image)](single_image_en.md); audio segment
> integration is in [volume II (audio)](audio_en.md). This volume defines the
> incremental design for N-image interleaving and video frame sequences.
> Core conclusion first: **video reduces strictly to multi-image at both the
> positional-encoding and vision-computation levels** (frames are images),
> so the two capabilities share one mechanism and differ only in the host
> protocol.

## 1. Overall Functionality to Deliver

### 1.1 Scope

- **Multi-image QA (N ≤ N_max)**: N images interleaved with text
  (text-image-text-image-text); on-device N-segment vision encoding, scatter
  fusion prefill, and autoregressive decoding; at N=1 the chain is bitwise
  equivalent to the single-image chain (backward compatibility is a hard
  gate). **N_max is a capacity bound; the delivered capacity is N_max=8**
  (cu_seqlens fixed at 9 entries, the --n-max default): the multi-image
  requirement ≥7 (the MMMU data schema is image_1…image_7, at most 7 images
  per question) is covered; fusion is dynamic-N — one artifact covers all
  N≤N_max (§2.4);
- **Video QA (Qwen3.5 route)**: video is frame-sampled host-side into N
  frame segments (timestamp tokens interleaved); vision and positional
  encoding follow the multi-image mechanism; N = sampled frames /
  temporal_patch_size (=2). The delivered capacity N_max=8 corresponds to
  16-frame uniform sampling (the original MVBench protocol); the official
  fps-dynamic sampling (5–60s clips → N≈5–30 segments) beyond 8 segments is
  currently unsupported — over-capacity samples are excluded and disclosed
  (one source of the absolute-score gap vs officials); extending to
  N_max≥16 is an evolution direction (requires recompilation); the resource
  constraint analysis **N_max × per-segment patches ≤ P_max** (448×448
  frames → 784/segment → N≤20; per-frame resolution tradeable for segments)
  is a capacity-analysis bound, not a delivery gate;
- **Video QA (Gemma4 route)**: a frame is an image — after uniform host
  frame sampling each frame goes through the native dynamic-K vision tower
  (up to `2520 patches / 9 = 280` soft tokens per frame, varying with
  aspect-ratio padding), reducing video to the multi-image chain (§2.4).
  At the upper bound, 16 frames would require `16 × 280 = 4480` tokens
  exceeding the 4096 budget, so **8 frames per clip are delivered** (upper
  bound ΣK ≤ `8 × 280 = 2240`, leaving room for text; artifact
  `max_seq_len=4096`, `--scatter-n-max 8`). The official 32-frame sampling exceeds the
  budget and is not supported;
- **Models covered**: Qwen3.5 (multi-image + video), Gemma4 (multi-image + video);
- Artifact-based delivery / zero impact on text and single image: same
  constraints as volume I.

### 1.2 Non-goals (this phase)

Long video (hierarchical summarization/retrieval beyond the frame budget);
video generation; Gemma4 sampling denser than 8 frames (the official
32-frame protocol); batched multi-image sessions with N > N_max; tri-modal
audio+image+video mixed acceptance (architecturally reserved — the scatter
dynamic-N fusion contract natively supports mixing feature segments of
arbitrary modalities).

### 1.3 Quality goal

The N-segment vision surgeries and scatter fusion are task-level lossless
relative to the eager reference; on multi-image/video benchmarks the
PTE-vs-eager task-score difference stays within the noise band; the N=1
degeneration is bitwise equivalent to the single-image path.

## 2. Implementation Plan

### 2.1 Overall architecture

The three-stage skeleton (README) is unchanged; two methods' contracts are
generalized to N segments:

```text
vision_encode : N packed patch segments → image features [ΣK_i, hidden] (one call)
                or per-image calls (same artifact, segment-count=1 degeneration)
mm_prefill    : scatter fusion (full_ids + pos + features → first token + KV),
                dynamic N — input count independent of N; one artifact covers all N≤N_max
mm_decode     : unchanged
```

Multi-image/video end-to-end flow:

```mermaid
flowchart LR
    U["N images/video + text"] --> V{"video?"}
    V -->|"yes"| FR["host<br/>frame sampling → N frame segments"]
    V -->|"no"| A1
    FR --> A1["host A1<br/>per-image preprocessing"]
    A1 --> VE
    VE --> A2["host A2/A3<br/>full_ids/pos layout + checks"]
    A2 --> PF
    PF --> DC
    DC -->|"EOS"| OUT["text output"]
    DC -->|"not EOS"| DC
    PF -. "KV state" .-> DC
    class V,FR,A1,A2 host
    subgraph P1["model.pte · encoding"]
        VE["vision_encode<br/>→ per-image features"]
    end
    subgraph P2["model.pte · fusion & decoding (scatter dynamic-N)"]
        PF["mm_prefill<br/>→ first token"]
        DC["mm_decode<br/>token-by-token"]
    end
    classDef host fill:#fef9c3,stroke:#ca8a04
    style P1 fill:#dbeafe,stroke:#3b82f6
    style P2 fill:#dbeafe,stroke:#3b82f6
```

*(Yellow = host steps; the two blue boxes are methods inside the same
model.pte — one artifact covers all N.)*

### 2.2 Host protocol (A1/A2/A3, multi-image/video extensions)

The A1/A2/A3 role division is in the README; this volume's increments, split
by model:

| Stage | Qwen3.5 (multi-image + video) | Gemma4 (multi-image + video) |
|---|---|---|
| A1 feature extraction | multi-image: N packed pixel groups + N-row grid table [N_max,3] + cu_seqlens [N_max+1] (fixed length, tail repeats the last boundary); video: host frame sampling (frame-count/pixel-budget protocol; evaluation inputs can pre-generate frame bins offline), each frame enters the table as one segment | N aspect-preserving fixed canvases [1,2520,768] + per-image slot_indices [K_i] (each K_i derived from its own blanking count); video: after host frame sampling, one single-image bin group per frame in the same format (a frame is an image) |
| A2 positions | M-RoPE computed by get_rope_index — the official function's parameter definition natively accepts an [N,3] multi-row grid table (internal loop: on encountering the i-th image placeholder block it consumes the i-th grid row to compute 2D positions), so multi-image needs **zero new code**; internally it is a Python loop + .item() value reads (value→structure) and must stay in host eager — the computed [3,1,S] is delivered as a graph input, with zero in-graph position computation. Video: the official semantics is exactly "a timestamp-separated frame sequence" — after splitting video_grid_thw into per-frame t=1 segments it is equivalent to a multi-image grid (position outputs **bitwise identical** to per-frame image-grid outputs, frozen as a gate); the host increment = frame sampling + timestamp-token layout | 1-D sequential positions unchanged (placeholder blocks total ΣK_i) |
| A2 masks | vision side: block-diagonal mask [P,P] built host-side from segment boundaries (§2.3); text side: single causal | text-side dual-mask (sliding-window + full) contract unchanged |

Common to both models:

- **A2 text layout**: the host weaves text segments and image slots into the
  whole `full_ids [S_total]` (image slots filled with the pad id) + image
  position indices `pos [ΣK_i]` (scatter fusion inputs, see §2.4);
- **A3 pre-execution checks**: ΣS_text + ΣK_i ≤ max_seq_len; ΣK_i ≥ 2 (a
  lone feature row is padded by row duplication — same-value scatter is
  idempotent); N_max × per-segment patches ≤ P_max; violations are
  deterministically rejected.

### 2.3 Surgery specifications and equivalence-preserving rewrites

The AOT-legality principles and three dispatches are in README K1; root
causes follow volume II §2.3's four-way classification: **① value→structure
(AOT-illegal) ② unsupported op (fails to compile) ③ op mis-lowering
(compiles, runs functionally wrong values) ④ interface-semantics mismatch**.
This volume's surgery points:

| ID | Original form | Root cause → approach | Rewrite (code location) | Equivalence (delivery pass line) |
|---|---|---|---|---|
| SUR-MV-1 | per-image split/loop by segment boundaries (Qwen vision attention) | **① value→structure (double)**: loop count = segment count N decided by cu_seqlens values, and slice boundaries are data values → do not split; forbid cross-image attention with a mask | **block-diagonal mask + one whole-segment attention pass**: the host builds an additive block-diagonal mask [P,P] from the segment boundaries (0 for same-image position pairs, -inf-level across images, so cross-image softmax weights are exactly zero), and the graph runs one masked full attention — mathematically identical to per-segment computation (the vision tower's attention is per-image segmented by model design; cross-image interaction happens in prefill's full self-attention — precisely why per-image calls and a single packed call are equivalent and interchangeable) (qwen3_5/export/vision.py segmented-attention class replacement) | at N=1 the mask is all-zero and the result is **bitwise** identical to the single-image artifact (backward-compatibility gate, delivery-enforced); N>1 **bf16 cosine ≥ 0.999 (delivery pass line; measured 0.99907, margin 7e-5 disclosed)**; fp32 bitwise is the expectation under fp32 numerics (fp32 chain not delivered, see the §3.2 note) |
| SUR-MV-2 | in-graph construction of masks/constants (fill-type subgraphs) | **③ op mis-lowering**: dynamically-shaped fill/construction subgraphs compile cleanly but run functionally wrong values (measured: in-graph block-diagonal mask construction gave cosine 0.956 at the trace shape) → masks/constants are always built in host eager and passed as inputs | block-diagonal mask [P,P] host-built (mm_multi_pt2.py `build_seg_mask`, torch.bucketize legal in host eager); masks constant under the fixed window can be baked as in-graph constant buffers | bitwise (construction happens in host eager; the graph only consumes values) |
| SUR-MV-3 (**fallback design — not implemented, not gated**; document-side ID, no code entity) | in-graph computation of "which image each patch belongs to" (segment ids; only needed when window partitioning or in-segment position offsets require in-graph segment membership) | **② unsupported op (fails to compile)**: eager uses bucketize to binary-search segment membership over cu_seqlens; bucketize is non-core ATen with no GE converter → replace the lookup with counting: segment id = how many boundaries ≤ current position | seg_id[j] = Σ_i (j ≥ cu_seqlens[i]): broadcast comparison [P,1] ≥ [1,N_max+1] then sum along the boundary dim — only the two core ops ge+sum; must match bucketize's right=True semantics (right=False differs by one at boundary values). **The delivered implementation needs no in-graph segment ids (host-built masks suffice); this row is a contingency design only** | equivalent by construction (integer counting); not implemented, not gated |
| — (reuse) | Gemma4 multi-image | the vision tower computes per canvas independently (batch dim never interacts) — no new surgery | reuse the single-image surgery artifacts (SUR-SI-1..5): per-image calls or static batch tiers (§2.4) | volume I gates carry over |

**Mask cost and form choice**: the mask is a graph input with both dims
riding the dynamic dim P (upper bound P_max), built by the host per request
at the actual P — memory O(P²) grows near-quadratically with N (at the
delivered capacity N_max=8 with 448² frames: P=6272 → ~79MB bf16 per call;
extended to 16 segments P=12544 → ~300MB per call, plus host O(P²)
construction per request), and the dense whole-segment attention amplifies
compute ≈ N× (equal-length segments; masked positions are still computed) —
at large N switch to the per-image call form (§2.4 recommendation: zero
mask, zero amplification).

### 2.4 Encoding and fusion contracts

**Fusion (both models): scatter dynamic-N**

Prefill fusion becomes "whole sequence + position-indexed overwrite":

```text
inputs (constant count, independent of N):
  full_ids [1,S_total]   the whole id sequence woven by the host (image slots = pad id)
  pos      [ΣK_i]        target positions of the image feature rows (value channel — N hides here)
  feats    [ΣK_i,hidden] the N segments' features concatenated in order
  positions / masks (Qwen single causal / Gemma dual masks)
in-graph:
  embeds = embed(full_ids)
  fused  = embeds.scatter(1, pos expanded, feats)   ← image slots precisely overwritten by features
  PLE (Gemma): get_per_layer_inputs(full_ids) — the same ids as the embedding;
  the pad ids in image slots carry the same contract semantics as single-image
  image_ids, naturally position-aligned
```

- **Dynamic N**: S_total/ΣK_i are dynamic dims and N exists only in the
  values of pos/full_ids → **one prefill artifact covers all N≤N_max**. A
  runtime-varying concatenated length ≠ value→structure: the graph's input
  count and structure are fixed at compile time, while segment lengths
  (sizes) are dynamic dims — symbolic shapes with declared ranges at export,
  actual sizes carried by tensor descriptors at runtime; K_i/position
  indices are computed by the host and enter the graph as input tensors —
  everything is "dims" and "values", never values read in-graph to decide
  structure (what value→structure forbids is tensor content deciding
  shape/control flow, e.g. nonzero's row count). The declared ranges per
  chain (code is authoritative): single-image Gemma K∈[1,280] (fixed-canvas
  2520/9=280 bound), single-image Qwen K∈[16,4898] (dynamic-canvas compile
  range), multi-image packed ΣK∈[16,4096] with prefill-side ΣK∈[2,4096]
  (the lower bound 2 is the size-1 specialization clamp); the OCRBench
  measured distribution [230,280] (Gemma) is a runtime-value sample, not a
  declared range. Single image already uses this mechanism; multi-image
  adds nothing new;
- **Ops**: scatter (3 inputs, preferred); where+index_select (4 inputs,
  fallback);
- **K≥2 protocol constraint**: the K dynamic dim's effective lower bound is
  2; for a lone feature row the host pads by row duplication (same-value
  scatter is idempotent);
- Two runtime forms for obtaining image features: one packed call returning
  all-segment features [ΣK_i, hidden] straight into scatter prefill (no
  splitting), or per-image calls concatenated in order by the host
  — the runner protocol picks one; the artifact contract is the same.
  **Form recommendation**: packed single call for small-N multi-image (≤7);
  per-image calls for large-N video (≥8 segments) — the block-diagonal mask
  scheme's dense whole-segment attention costs ≈ N× per-segment (equal
  segments), and the [P,P] mask memory grows with P² (delivered capacity
  8 segments, P=6272 → ~79MB bf16 per call; extension scenario 16 segments,
  P=12544 → ~300MB per call, plus host O(P²) construction per request), while
  per-image calls reuse the single-image vision artifact N times with zero
  mask and zero dense amplification; feature-row order and pos indices come
  from the same host layout plan, so they are consistent by construction;
- trace samples: S/ΣK take generic interior values of the ranges, away from
  expected runtime values.

**Qwen3.5 multi-image/video: packed vision encoding** (its vision tower
natively consumes the cu_seqlens segmented format; in one sentence: how many
images and how large each is are only known at runtime, while the graph's
input count and shapes must be fixed at compile time — so "fix all shapes,
hide the variation in values"):

- **patches flattened into one sequence**: the N images' patches are
  concatenated head-to-tail into a single pixel sequence (total length
  P=P₁+…+P_N, the only dynamic dim, upper bound P_max) — any number of
  images goes through the same input port; more or fewer images only shows
  up as the length of P;
- **boundaries as one fixed-length array**: the host passes segment
  boundaries `cu_seqlens=[0, P₁, P₁+P₂, …, P]` (the standard packed-sequence
  format) telling the graph which patch stretch belongs to which image; the
  array is **fixed-length** at N_max+1 entries (a compile-time constant,
  e.g. N_max=7 → always 8), with the tail repeating the last boundary when
  there are fewer images — static shape, "actual image count" hidden in the
  values;
- **host-side grid metadata precomputation**: each image's `(t,h,w)` triple
  (t=temporal, 1 for images; h/w = patch counts along height/width) is
  consumed **on the host** to precompute `interp_indices [P,4]`,
  `interp_weights [P,4]`, `position_ids [P,2]`, and fixed-length
  `cu_seqlens [N_max+1]` (delivered `N_max=8`, i.e., `cu_seqlens` always
  has 9 entries with repeated final boundary) — **`grid_thw` itself is NOT
  a runtime graph input** (the wrapper holds only a placeholder buffer).
  Example: 3 images (448×448, 224×448, 896×448, patch16) yield
  `cu_seqlens=[0,784,1176,2744,2744,...]` on the host; graph arity stays
  fixed at 6 inputs regardless of N.

**Gemma4 multi-image: per-image fixed canvas**

The processor natively outputs per-image aspect-preserving fixed canvases
[1,2520,768] (zero stretching); each image's K_i derives from its own blanking
count (volume I route B's slot indices applied per image); features are
concatenated in order into the scatter fusion. **The image count N never
enters the graph as a runtime value** (the value→structure constraint binds
only inside the exported graph; host control flow is unconstrained); two
legal forms, pick one:

- **per-image calls** (delivered form, zero additions): reuse the
  single-image vision_encode inside the unified PTE (batch dim constantly 1)
  N times, the host concatenating the features in image order into
  [ΣK_i, hidden]; N exists only in the host runner loop;
- **static batch tiers**: compile at batch=N_max (a compile-time constant);
  when the actual image count falls short, blank canvases pad the batch dim
  (the same trick as fixed-length cu_seqlens: static shape, actual count
  carried by values); blank canvases have K_i=0 and their features are
  discarded host-side via the slot indices.

### 2.5 Dynamic shapes and capacity budget

- P (packed total length) is the vision side's only dynamic dim, upper bound
  P_max; S_total and ΣK_i are independent bounded dynamic dims on the
  prefill side (Qwen `mm_multi_pt2.py` sets lower bound 2 against size-1
  specialization while Gemma4 `mm_pt2.py` declares `min=1`; for Gemma4
  K_max_total = min(k_max × n_max, max_seq_len - 2),
  declared by the export entry `mm_pt2.py --scatter-n-max`, default 8 → 2240);
- capacity budget: ΣS_text + ΣK_i ≤ max_seq_len (knobs: per-image text
  segment cap, per-image token cap, allocated against the N_max capacity);
- hard capacity constraint: **N_max × per-segment patches ≤ P_max**
  (448×448 frames → 784/segment → N≤20; per-frame resolution can be traded
  for segment count).

### 2.6 Artifact organization and runner

**Artifact inventory (PTE unification, see README K2)** — multi-image/video
is a **single model.pte** (three methods packaged; one artifact covers all
N≤N_max) + a single model.ptd:

| Contained method (same PTE) | Inputs | Outputs |
|---|---|---|
| vision_encode (multi-image packed version; **only Qwen and only the packed form needs a new compile** — its input signature is incompatible with the single-image method; one artifact covers all N≤N_max. Gemma4 and both models' per-image call form reuse the single-image PTE's vision_encode method, zero additions) | packed version (6 inputs): pixel_values [P,C] + interp_indices [P,4] + interp_weights [P,4] + position_ids [P,2] + cu_seqlens [N_max+1] + block-diagonal mask [P,P] (host-built, both dims riding P; `grid` is not a graph input) | all-segment features [ΣK_i, hidden] (passed directly into scatter prefill without splitting); the per-image call form yields one segment's features [K_i, hidden] per call |
| mm_prefill (**scatter fusion, one artifact covers all N≤N_max**) | full_ids [1,S_total] + pos [ΣK_i] + feats [ΣK_i,hidden] (all dynamic dims) + positions + masks (Qwen single causal / Gemma dual masks; PLE uses the same full_ids) | first-token logits; KV written to the registry |
| mm_decode (same method as single image, zero changes) | token_id [1,1] + cache_position [1] + positions (Qwen only [3,1,1]; no external mask in decode) | logits [vocab] (1-D) |
| — (model.ptd, content-addressed sharing and dedup with the single-image chain) | — | — |

Gemma4 multi-image vision side: per-image calls reuse the vision_encode
method inside the unified PTE (delivered form, zero additions); the host
concatenates the features in image order into [ΣK_i, hidden] and feeds the
scatter-form mm_prefill. The unified PTE used for multi-image/video is
exported at `MAX_SEQ_LEN=4096` (single-image/audio keep the 2048 artifact;
neither affects the other). Video shares the same
inventory as multi-image (frame segments are image segments); the host side
adds offline frame-sampling artifacts (frame bins).

This section covers **how the methods cooperate into one session** (multi-image
example; video replaces "image" with "frame segment" and A2 adds the
timestamp text layout):

```text
A1 artifacts (N pixel bin groups + N grid rows)
→ vision_encode: one packed call (all N images computed at once, all-segment
  features [ΣK_i, hidden] passed straight into scatter prefill without
  splitting) or per-image
  calls (loop the single-image PTE's method N times, each yielding
  [K_i, hidden]; outputs referenced across steps must be deep-copied)
A2 layout (cu_seqlens / block-diagonal mask / positions / full_ids+pos weaving /
  feats concatenation in order)
→ mm_prefill (single PTE) → first token (host takes logits argmax)
→ mm_decode loop until EOS (each step feeds the previous token)
```

Runner increments:

- **manifest field generalization**: the evaluation case list generalizes
  from "one bin group per case (raw tensor files)" to "**N image bin groups
  + a segment-length list** per case" — the segment lengths (each S_j/K_j)
  let the runner assemble cu_seqlens, the full_ids/pos weave, and the
  block-diagonal mask; the delivered Gemma4 per-image format is a 7-field
  line `id imgdir N full_ids pos positions s_total` (per image under imgdir:
  `img{j}_pixels / img{j}_posids / img{j}_slots.bin`; full_ids [1,s_total]
  and pos [ΣK_i] are produced offline by prepare) — the runner calls
  vision_encode per image, checks s_total against ΣK_i, then feeds
  full_ids/pos straight into the scatter prefill;
- **multi-image / video runner modes**: Qwen packed multi-image validation and batching run through `replay` and `batch` (6-input vision auto-detection + host-rebuilt `seg_mask`); Gemma4 per-image multi-segment batching runs through `gemma4batch` (7-field multi-segment manifest auto-detection);
- **outputs referenced across steps must be deep-copied**: in multi-step
  sessions (e.g. video frame i's features wait for all N frames to be
  encoded before prefill), any output referenced across steps must first be
  deep-copied into an owned buffer, or dangling/stale data is read;
- **video batch protocol**: video evaluation inputs = frame bins,
  **generated offline** by the host frame-sampling script (same format as
  image bins) — evaluations stay deterministic and reproducible and the
  runner needs no video-decoding dependency; an online frame-sampling
  interface (runtime decoding in the runner) is deferred.

## 3. Acceptance Method

### 3.1 Numerical gates

| Gate | Content | Pass line |
|---|---|---|
| G0 N-segment surgery equivalence | block-diagonal-mask attention vs the original per-segment path (real weights, random + real images; the delivery gate measures N=2 — N=4 is design coverage without a separate gate) | bf16 cosine ≥ 0.999 (script-enforced; measured 0.99907 — bitwise=False is bf16 reduction-order difference, printed for the record); fp32 bitwise is the fp32-chain expectation (not delivered, §3.2 note) |
| G0' fusion equivalence | scatter fusion vs the concat reference path (N=1, real weights, target-device eager); vs the direct reference (N≥2 layouts) | bitwise identical |
| G1 existing zero impact | text and single-image artifact hashes, evaluation regressions | byte-identical; scores do not regress |
| G2 fusion equivalence (compiled artifacts) | one scatter PTE × multiple runtime shapes (N=1/2, large/small layouts) vs eager reference | per-shape cosine ≥ 0.99 (script-enforced); argmax identity is a recorded item (identical in every measured run; automatic enforcement is a follow-up) |
| G3 video position equivalence | video_grid_thw position output vs per-frame image-grid position output | bitwise identical (torch.equal) |
| G4 artifact numerics | N-segment full-chain replay (vision→prefill→decode) vs eager bins | per-segment cosine ≥ 0.99 (script-enforced); argmax identity is a recorded item (identical in every measured run); decode token stream identical to eager or differing within the noise band |
| G5 end-to-end | N=2 real-image QA demo; video sample demo (Qwen) | semantically correct (human review: cross-image reference / frame-order understanding) |
| G6 evaluation alignment | **multi-image primary benchmark: MMMU multi-image subset** (in Qwen's official benchmark suite, naturally contains multi-image questions, ≥100; the Gemma4 card only lists MMMU Pro — a different benchmark, not used as reference); **video primary benchmark: MVBench** (Qwen3.5's official video benchmark, short-video multiple choice, fixed subset ≥100 clips). PTE vs eager on the same questions under the same protocol (generation protocol: MMMU subset max_steps=32 / full 64 / official alignment 512–2048; MVBench single-task 32 / full 64) | README K3 count-class criterion \|Δ\| ≤ 2σ with σ=√(n(1−agreement)) (measured: MMMU subset −2 questions = 1.40σ; MVBench full +2 questions = 0.23σ; Gemma4 MMMU multi-image 43 questions Δ=0, agreement 100%; Gemma4 MVBench 180 clips −2 questions = 0.58σ); per-category differences ≤ a few questions |

Primary benchmarks and official reference values: see README "Key Changes"
K3. **N-capacity mapping conclusions**: the delivered capacity is
**N_max=8** (cu_seqlens fixed at 9 entries) — the MMMU schema
image_1…image_7 (at most 7 images per question) is covered; MVBench 16-frame
uniform sampling = 8 frame segments fills it exactly; the official
fps-dynamic sampling (temporal_patch_size=2; 5–60s clips → N≈5–30 segments)
beyond 8 segments is currently unsupported — over-capacity samples are
excluded and disclosed (one source of the -7.6-point gap vs the official
55.8, alongside the missing pose task). Extension analysis: N_max≥16 is the
recommended evolution value for fps sampling (requires recompilation);
N≤20 is the P_max resource-constraint analysis bound (448×448 frames →
784/segment), not a delivery gate (per-frame resolution tradeable for
segment count). The Gemma4 video acceptance suite is in §3.4.

### 3.2 Performance and resources

- N-segment packed vision encoding latency ≤ N × single-image encoding
  latency (packing gains quantifiable); prefill latency linearity in
  S_total matches the text baseline;
- the block-diagonal mask memory [P,P] at the P upper bound is included in
  the compile/runtime memory budget (when over budget, pack segments in
  groups — recorded as a design knob);
- the unified joint compile completes within the 70.3GB-cgroup compile
  pod: after the memory optimizations the bf16 joint-compile peak measures
  59.8GB with rc=0 (before the optimizations it exceeded 70GB and was
  memcg-OOM-killed; `mm_pte --split`/`--only` remains available for
  memory-constrained hosts, and this before/after contrast is recorded in
  this volume and the acceptance notes); **the joint compile
  must run alone on the compile machine** — the 59.8GB peak leaves only
  ~10GB headroom under the 70.3GB cgroup, and running concurrently with any
  other compile or large eager job exceeds the limit and gets the pod killed
  (verified by the 2026-11-30 concurrent-overlimit incident); fp32
  text-method compilation exceeds the limit and is not delivered (note below).

> fp32 scope note: "fp32 bitwise" in §2.3/§3.1 is the equivalence expectation
> under fp32 numerics; the delivered chain is bf16 (fp32 full-chain
> compilation is blocked by Qwen's bf16-only fused GDN kernel and by the
> Gemma text-method cgroup overflow — not delivered). Delivery pass lines
> are the bf16 rows.

### 3.3 Engineering acceptance

- lint/format all green; documentation bilingual and complete;
- the full command chain is reproducible: N-image/video host layout → export
  → gates → compile → validate → demo → batch;
- evaluation support — scripts ship in-repo under
  `examples/common/mm_eval/` (dataset sources, script inventory and one-shot
  drivers in its README): multi-image/video dataset preparation scripts (16-frame sampling
  protocol; both inline and prepended MMMU image layouts), eager reference
  scripts, multiple-choice scoring (letter extraction + `--random-fallback`
  official random-fallback mode, broken down per subject/task).
  Strict/lenient dual-track scoring is not delivered (single official-mode
  track).

### 3.4 Gemma4 video (a frame is an image) acceptance

- protocol: MVBench 19 tasks × 10 questions per task = a fixed 180-clip
  subset (the full 3780 clips × 8 frames of pixels would be ~250GB, not
  feasible on disk); 8-frame uniform sampling; 64-step greedy; the
  fine_grained_pose task is skipped and disclosed automatically because its
  NTU videos are not distributed with the dataset;
- artifacts: shares the 4096 unified PTE with multi-image (§2.6); no
  video-specific method;
- measured (PTE vs eager, same questions under the same protocol): eager
  77/180 vs PTE 75/180, Δ−2 questions = 0.58σ (agreement 93.3%, σ=3.46), PASS.
