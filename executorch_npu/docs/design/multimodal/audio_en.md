# Multimodal Design · Volume II: Audio (audio→text)

> Series volume II. Framework conventions: see the [README](README_en.md);
> the architectural principles, state contracts, and acceptance framework
> carry over from [volume I (single image)](single_image_en.md) — this document
> defines the audio increment only. Applicable model: Gemma4 (has an audio
> tower and audio embedding path; the current Qwen3.5 checkpoint has no audio
> path — the architecture reserves room for it).

## 1. Overall Functionality to Deliver

### 1.1 Scope

- **Audio QA**: given one audio clip (speech / ambient sound) and a text
  prompt, perform audio encoding, audio-text fusion prefill, and
  autoregressive decoding entirely on device, emitting a text token stream;
- **Fixed-window delivery**: audio is feature-extracted host-side into a
  fixed frame window (Gemma4: 7.5s / 750-frame window × 128 mel bins); any duration
  within the window (short audio is padded; the host computes the valid
  token count); long audio is split into multiple windows, the same method
  is invoked per window, and the features are concatenated (§2.5
  multi-window protocol);
- **Reuse of the single-image infrastructure**: audio features enter **the
  same** mm_prefill contract as image features ([K_a, hidden] feature
  segment + PLE auxiliary inputs); zero additions on the text-side
  artifacts and runner;
- **Artifact-based delivery / zero text impact**: same constraints as
  volume I.

### 1.2 Non-goals (this phase)

Streaming audio (incremental feeding); mixed audio+image input
(architecturally compatible, acceptance defined separately); dedicated
optimization for paralinguistic tasks (speaker/emotion); audio generation.

### 1.3 Quality goal

The audio-encoding surgeries and the compiled chain are task-level lossless
relative to the HF eager reference (gates in §3); on speech-content
understanding benchmarks the PTE-vs-eager task-score difference stays within
the noise band.

## 2. Implementation Plan

### 2.1 Overall architecture

A fourth method is added on top of the three-stage skeleton (README);
everything else is reused:

```text
audio_encode : mel features → audio features [K_a, hidden]   (stateless, packaged in the same PTE)
mm_prefill   : prefix + audio features + suffix → first token + KV (same method as single image, zero changes)
mm_decode    : token-by-token generation                     (same method as single image, zero changes)
```

Audio end-to-end flow (including multi-window for long audio):

```mermaid
flowchart LR
    U["audio (any duration) + text"] --> W["host<br/>split 7.5s windows + mel"]
    W --> AE
    AE --> CAT["host<br/>feature concat + A2/A3 layout checks"]
    CAT --> PF
    PF --> DC
    DC -->|"EOS"| OUT["text output"]
    DC -->|"not EOS"| DC
    PF -. "KV state" .-> DC
    class W,CAT host
    subgraph P1["model.pte · encoding"]
        AE["audio_encode × windows<br/>audio → features"]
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
model.pte — the three single-image methods + audio_encode.)*

### 2.2 Host protocol (A1/A2/A3, audio extensions)

The A1/A2/A3 role division is in the README; the audio increments:

- **A1 feature extraction**: waveform → mel spectrogram (the model's own
  feature extractor, fixed 750-frame window), done host-side; output
  `input_features [1,750,128] fp32` + valid-frame mask;
- **A2 layout**: from the **real-duration frame count T_real (before
  silence padding)** the host mirrors the conv downsampling rate to compute
  the valid soft-token count **K_a = ceil(T_real / 4)** (round up, matching
  the tower's downsampling implementation) and generates the prefix slot
  indices `slot_indices = arange(K_a)` (under the waveform-padding protocol
  the frame mask is all-valid and no longer derives K_a, see §2.5); the
  number of audio placeholder tokens in the text prompt must equal K_a
  (prefix/suffix are split after this check);
  the blocked attention mask is host-built with the official masking utils
  (constant under the fixed window — bakeable as an in-graph constant
  buffer);
- **A3 checks**: audio placeholder count == K_a == slot-index length;
  over-budget inputs are deterministically rejected.

### 2.3 Surgery specifications and equivalence-preserving rewrites (audio_encode)

The AOT-legality principles and the three dispatches are in README K1. The
audio tower (conv downsampling → relative positional encoding → blocked
attention layers × N → output projection → audio embedding projection)
receives five classes of rewrites, all equivalence-preserving. Root causes
fall into four classes: ① AOT-illegal (value→structure); ② unsupported op
(fails to compile); ③ op mis-lowering (compiles, but runs functionally wrong
values — not a precision deviation; must be caught by equivalence gates, not
tolerances); ④ interface-semantics mismatch (the same code drifts in meaning
under different dispatch configurations):

| ID | Original form | Root cause → approach | Rewrite (code location) | Equivalence (delivery pass line) |
|---|---|---|---|---|
| SUR-AU-1 | boolean-index blanking removal at fusion (output rows = valid count) | **① value→structure (AOT-illegal)**: output row count decided by data values → structuralized: indices move to the host, K_a becomes a dynamic dim | host slot indices + in-graph gather (K_a rides the index-input length, dynamic dim) (audio.py `AudioEncodeWrapper.forward`) | bitwise |
| SUR-AU-2 | unfold sliding window for block context | **② unsupported op (fails to compile)**: unfold decomposes to as_strided, no backend converter → express the same data movement with supported ops | pad + static index_select + reshape (indices constant under the fixed window) (audio.py `_extract_block_context_ge`) | bitwise |
| SUR-AU-3 | blocked-attention 5D batched matmul | **③ op mis-lowering**: compiles but the backend lowers it wrongly (measured whole-tower cosine 0.21 — functional, not precision) → same math, a correctly-lowered layout | (B,H,C) folded into the batch dim as 3D bmm (elementwise/softmax/shift ops keep their original shapes) (audio.py `_folded_audio_attn_forward`) | **bf16 cosine ≥ 0.9999 (delivery pass line = the whole-tower [gate-audio] script threshold; the delivered chain is bf16)**; fp32 bitwise is the equivalence expectation under fp32 numerics (fp32 full-chain compilation is not delivered, see the §3.2 note) |
| SUR-AU-4 | depthwise causal conv1d (groups==channels) | **③ op mis-lowering**: the backend mis-lowers groups==channels (measured cosine 0.033) → unroll the convolution definition into multiply-adds using only correctly-lowered ops | K shifted-slice multiply-adds (fp32 accumulation then cast; all core ops) (audio.py `_causal_conv1d_shifted`) | bitwise-level (identical fp32 accumulation order) |
| SUR-AU-5 | blocked attention mask: masking_utils builds it per `_attn_implementation` dispatch, while the attention consumer assumes sdpa bool semantics (`masked_fill(logical_not)`) | **④ interface-semantics mismatch**: under the export config (eager) an ADDITIVE mask is built, which the bool-semantics consumer **inverts**; moreover the eager/sdpa paths build different allowed-position sets (measured 1221 vs 834 of 2016) → the pattern follows the official sdpa path; the representation is unified to additive (GE-friendly) | host forces the sdpa interface for the pattern → converts to additive (0 = attend, finfo.min = blocked); the in-graph consumer becomes `attn + mask` (blocked logits underflow to zero weight in the fp32 softmax — bitwise equivalent to the official masked_fill) (modeling.py `Gemma4AudioAttention.forward`/`Gemma4AudioModel.forward`; audio.py `build_audio_mask`/`_folded_audio_attn_forward`) | features vs the **official stock tower**: cosine ≥ 0.9998 (gate measured 0.99997902); end-to-end translation semantically correct |

### 2.4 Encoding and fusion contracts (audio-specific)

- **Fixed-window encoding contract**: the input side is fully static (750
  frames + 128 mel); any duration within the window — short audio is padded
  and the host computes the valid token count K_a; after downsampling and
  projection the audio features are an ordinary `[K_a, hidden]` segment;
- **Fusion = reuse of the single-/multi-image scatter contract**: to prefill, audio
  features are indistinguishable from image features (the delivered 4-method unified PTE uses
  `Gemma4ScatterPrefillWrapper`: `full_ids` with pad at audio slots + `pos` + audio features;
  single-image concat `image_ids` is also compatible) — the direct payoff of the modality-agnostic fusion contract: zero
  additions to the text-side artifacts and the runner.

### 2.5 Dynamic shapes and capacity

- The mel input side is statically shaped (the official processor's
  fixed-window contract): `input_features [1,750,128]`, frame mask
  `[1,750]` — duration variation is absorbed by the host fixed-window
  protocol: **the waveform is silence-padded to the full window** and the
  mask is all-valid (the constant blocked mask is built for a full valid
  window, §2.3 row 5); the valid token count K_a=ceil(T_real/4) is
  host-computed and the prefix slot_indices select the real-speech region;
  the fixed window is the precondition for constantizing the blocked mask /
  unfold indices (§2.3). **Precision-cost disclosure**: silence padding
  makes the tower attention cover trailing silence frames (the constant mask
  is built for a full valid window), a perception-distribution shift vs the
  official native variable-length path (no padding) — one factor behind
  CoVoST absolute BLEU sitting below the official reference (alongside
  direction-set and resampling-implementation differences); the PTE-vs-eager
  comparison is unaffected (both sides share the same bins and protocol);
- **Long-audio multi-window protocol**: audio beyond 7.5s is split by the
  host into multiple windows (the last window is likewise silence-padded to
  full), **the same audio_encode method is invoked per window** (constant
  input shape — one artifact suffices), and the per-window features are
  concatenated by the host **before entering the graph**, in window order,
  into a single [ΣK_a, hidden] tensor for prefill (placeholder count =
  ΣK_a) — to prefill this remains a **single feature segment under exactly
  the single-image contract**; the window count only shows up in the host
  loop and the value of ΣK_a, and the prefill input count is independent of
  the window count (isomorphic to multi-image per-image invocation with
  host concatenation — zero additions on the compile side);
- **Two capacity bounds (do not conflate under one symbol)**:
  - **K_win = 188** (= ceil(750/4), derived from the window frame count and
    downsample rate): audio_encode's only dynamic dim — the per-window K_a
    rides the slot_indices input length, declared range [1, K_win]; the
    output [K_a, hidden] is dynamic accordingly. **K_a=1 tail window**:
    a last window with ≤4 valid frames yields K_w=1, which GE specializes
    for size-1 dims (same mechanism as the multi-image ΣK≥2 clamp); the
    runner feeds the lone slot duplicated as `[0,0]` to audio_encode and
    keeps only the first output row (same-value gather is idempotent,
    numerics unchanged; exercised by the CoVoST X→en 3619-clip run);
  - **K_total = 280** (= 2520/9, the prefill-side capacity shared with the
    single-image image slots): the interval upper bound of ΣK_a, setting the
    total-duration cap (≈ K_total/K_win × 7.5s ≈ 11.2s; samples beyond it
    are excluded and disclosed);
- The prefill-side capacity budget follows volume I's formula:
  S1+K_a+S2 ≤ max_seq_len (the K_a cap counts toward the interval-sum
  constraint).

### 2.6 Artifact organization and runner

**Artifact inventory (PTE unification, see README K2)** — the audio chain
and the single-image chain are packaged into **the same model.pte** (Gemma4:
four methods; Qwen3.5 stays at three, having no audio tower), with weights
in the single content-addressed deduplicated model.ptd:

| Contained method (same PTE) | Inputs | Outputs |
|---|---|---|
| audio_encode (**the only new method**, stateless, role=inference) | input_features [1,750,128] fp32 + frame mask [1,750] bool + slot_indices [K_a] (dynamic K_a∈[1,K_win], K_win=188, see §2.5) | audio features [K_a, hidden] |
| mm_prefill (**the same scatter method** as single-/multi-image, zero additions — `full_ids` with pad at audio slots + `pos` + audio features) | `full_ids [1,S]` + `pos [ΣK_a]` + `feats [ΣK_a,hidden]` + `positions [1,S]` + dual masks (concat form also compatible) | first-token logits [vocab]; KV written to the registry |
| mm_decode (**the same method** as single image, zero changes) | as volume I §2.6 | logits |
| — (model.ptd: audio-tower weights merged into the content-addressed PTD, deduplicated against the text-side weights) | — | — |

This section covers **how the methods cooperate into one session** (KV state
hands off between methods through the device-level registry):

```text
A1 artifacts (audio features [1,750,128] + frame mask + slot_indices [K_a])
→ audio_encode → audio features [K_a, hidden]
A2 layout (full_ids with pad at audio slots + pos + positions/dual masks; or concat image_ids)
→ mm_prefill → first token (host takes logits argmax)
→ mm_decode loop until EOS (each step feeds the previous token)
```

Runner increments: replay mode (spec-driven multi-module replay) covers
acceptance and debugging; the batch-mode manifest extends with audio bin
fields (features / frame mask / slot indices).

## 3. Acceptance Method

### 3.1 Numerical gates

| Gate | Content | Pass line |
|---|---|---|
| G0a surgery equivalence (in-repo reference) | surgery wrapper (all five rewrite classes applied) vs the in-repo original audio-tower forward + the original fusion path (real weights, target device, `mm_pt2.py` gate `seed(7)` synthetic fixed-window Gaussian input); gate script `[gate-audio]` | bitwise identical (folded attention allows fp32 bitwise / bf16 cosine ≥ 0.9999) |
| G0b surgery equivalence (official reference) | surgery wrapper vs the **official transformers audio tower** (stock `Gemma4AudioModel`+`Gemma4MultimodalEmbedder` — an independent reference: G0a is self-consistent and cannot catch class-④ interface-semantics mismatches, see §2.3 row 5); gate script `[gate-audio-stock]` | cosine ≥ 0.9998 (`[gate-audio-stock]` `mm_pt2.py` synthetic `seed(7)` Gaussian input measured **0.99997902**; see note below for probe measurements and input conditions) |
| G1 text & single-image zero impact | existing text/single-image artifact hashes and evaluation regressions | byte-identical; scores do not regress |
| G2 fusion equivalence | audio features into prefill via the scatter / concat path vs the original masked_scatter path | bitwise identical |
| G3 artifact numerics | audio_encode PTE vs eager bins; prefill/decode replay | per-stage cosine ≥ 0.99, no illegal values (script-checked); argmax recorded per C5 (identical on every run) |
| G4 end-to-end | demo generation on real speech samples (real speech with reference transcripts, not synthetic tones) | semantically correct (transcription/translation reviewed against the reference text); PTE and eager greedy token streams identical or differing within the noise band |
| G5 evaluation alignment | **primary acceptance benchmark: CoVoST** (Gemma4's official audio benchmark, speech translation, BLEU), PTE vs eager on the same clips under the same protocol (generation protocol max_steps=48, EOS per the official set) | README K3 BLEU-class criterion: macro-average difference ≤ 0.5 points and per-direction differences ≤ a few points (measured: en→de -0.14; 21-direction macro -0.08, one direction with \|Δ\|≥1.0) |

Note on G0b measured values: all three measurements correspond to different
inputs and configurations and all pass — `mm_pt2.py` gate synthetic `seed(7)` Gaussian input 0.99997902; real 3s
220Hz sine probe (after the SUR-AU-5 fix, in-repo RMSNorm) 0.99983, while the
same probe measured 0.928 before the fix (root-cause evidence); real CoVoST
clip probe (RMSNorm monkeypatched to stock fp32) 0.99999821.

Benchmark notes (official reference values, scale conventions, the FLEURS
extended reference) are in README "Key Changes" K3; speech beyond the 7.5s
window is split and concatenated per the §2.5 multi-window protocol.

Note: synthetic audio (sine/chirp) is only for chain bring-up and gates
G0-G3; semantic acceptance (G4/G5) must use real speech data.

### 3.2 Performance and resources

> fp32 scope note: "fp32 bitwise" in the §2.3 equivalence column is the
> equivalence expectation under fp32 numerics; the delivered chain is bf16.
> fp32 full-chain compilation is not delivered — Qwen's fused GDN kernel is
> bf16-only, and Gemma fp32 text-method compilation exceeds the 70.3G
> cgroup limit (only the small audio_encode method has been fp32
> split-compile verified). Delivery pass lines are the bf16 rows.

- audio_encode latency baseline (fixed window, P99); end-to-end first-token
  latency = feature extraction (host) + audio_encode + prefill;
- the audio tower is small (~305M params, ~0.6G bf16 archive) — its
  joint-compile memory increment is negligible; however **the joint compile
  (four methods) must run alone on the compile machine** — the 59.8GB
  measured peak was triggered precisely by the Gemma4 four-method artifact
  including audio_encode, leaving only ~10GB headroom under the 70.3GB
  cgroup; concurrency with any other compile or large eager job exceeds the
  limit (peak/headroom figures and the 2026-11-30 concurrent-overlimit
  incident: see volume I §3.2);
- audio features entering prefill add no text-side device memory/state
  overhead.

### 3.3 Engineering acceptance

- lint/format all green; documentation bilingual and complete;
- the full command chain is reproducible: feature extraction → export →
  gates → compile → replay → batch;
- evaluation support — scripts ship in-repo under
  `examples/common/mm_eval/` (dataset sources, script inventory and one-shot
  drivers in its README): audio dataset preparation scripts (waveform → bins + manifest +
  meta; waveform-level silence padding, ΣK_a≤280 capacity exclusion), eager
  reference scripts, BLEU scoring (built-in 13a tokenizer + `--sacrebleu`
  official tokenizer, per-direction + macro; the recorded X→en macro
  acceptance value requires `--sacrebleu`, pinned 2.6.0). ASR (FLEURS/WER)
  is an extended reference; no scorer delivered this phase.
