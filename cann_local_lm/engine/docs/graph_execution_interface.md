# Explicit graph execution contracts

The default standard model path remains available when graph_execution and profiles are absent.
Model names, layer counts, vocabulary constants and input/output counts do not select a graph role.
The pipeline supplies the role at each load: prefill, decode, verify, draft, context or context_prefill.

## Metadata

Specialized graph execution is opt-in through model_config.graph_execution.profiles.
Each loaded Prefill, Decode, Verify, Draft, Context or Context-prefill graph selects
a profile by its role. If graph_execution is present, it must contain profiles.
Omitting graph_execution entirely keeps the upstream standard model path.
Each profile lists ALL inputs and outputs in physical tensor order. Every binding specifies:

- source: exact tensor name reported by the runtime.
- name: semantic name understood by the engine.
- shape: explicit logical shape; element count must equal the runtime shape.
- data_type: the numeric engine DataType value from backend/api/types.h.
- cpu_read: optional boolean for outputs, defaults to true. Set false only for
  audited device-only outputs such as resident in-place KV. Logits, taps and
  semantic KV-delta outputs read by the engine always require CPU synchronization.

A profile may set kv_capacity for independent draft caches, and trailing_taps for
trailing-valid tap outputs. No graph name, layer count or tensor-count heuristic supplies these values.
Prefill and decode profiles may set trailing_tokens to place valid input rows at the
end of the static tensor. Decode may set sample_row (-2: caller slot, -1: last
row, or an absolute row). resident_kv selects off, optional or required device
residency per role. Optional falls back to CPU-backed KV if the backend declines;
required fails the run. inplace_kv is an optional boolean (default false) for
kv_delta profiles whose attention kernel writes new K/V directly in-place into
the input past_key_values buffers; when true, the engine skips CPU KV-delta
scatter copies and omits CPU read synchronization for kv_L_k/v outputs whose
cpu_read binding is false. These fields must reflect the exported graph and runtime
cache ABI. Unprofiled graphs use standard assembly, caller-selected sampling
and non-resident KV behavior.
The loader validates both complete binding lists before changing either descriptor list.
A profile shape cannot change the tensor dtype or element count.
Do not invent a layout from sizes: exporter metadata or an audited descriptor report must supply it.

Example illustrating the schema (not a deployable model):

```json
{
  "graph_execution": {
    "profiles": {
      "draft": {
        "kv_capacity": 97,
        "draft_layout": {
          "valid_rows": "trailing",
          "anchor_row": -1,
          "logits_row": -1,
          "padding_token_id": 5
        },
        "inputs": [
          {"source": "physical_input", "name": "input_embed", "shape": [1, 3, 7], "data_type": 2}
        ],
        "outputs": [
          {"source": "physical_scores", "name": "logits_part0", "shape": [1, 3, 11], "data_type": 2}
        ]
      }
    }
  }
}
```

Semantic names include input_embed, attention_mask, position_ids, new_kv_cache_pos,
scatter_indices, kv_and_actual_m_1, past_key_values_L_K, logits_partN, tap_L and
kv_L_k/kv_L_v. The layer/head geometry comes from model configuration and descriptors.
Tap layer identity is supplied in names and ordered by the explicit DSpark tap_layers list.
There is no implicit mapping from 24/42 layers to tap locations.
Logit shard widths and count are described individually; vocabulary truncation still uses vocab_size.

Static-M native KV retains the trailing-valid-row BOOL mask/INT32 scatter/FLOAT32
actual-M contract, single-request assembly and contiguous KV layout. Static row
count is derived from buffers and KV heads from model configuration; M128 and two
heads are not implicit selection rules. This does not claim support for arbitrary
KV layouts. Kernel/model exports must implement the selected contract.

## Migrating existing exports

Each prefill/decode/verify profile selects input_assembly explicitly:
standard, static_m_native_kv, or kv_delta. Omitting it selects standard for that role.
static_m_native_kv requires the documented
trailing-row mask/scatter/actual-M ABI. kv_delta selects trailing-row assembly
for multirow non-verify runs with KV-delta outputs; verify and single-row decode
use the standard assembler. Declare trailing_tokens consistently for embedding
placement, and trailing_taps for corresponding tap outputs. Auxiliary graphs
use their independent draft/context contracts and cannot set input_assembly.
Models with no graph_execution use their upstream standard interface.
Speculative Draft and Context graphs always require explicit profiles.

Previously accepted speculative packages relied on guessed descriptor names/shapes.
They must receive explicit profiles before this engine can load them.
Existing accepted packages and metadata should be retained during migration.
No OMC recompilation is required solely for descriptor aliases, provided audited
runtime shapes, dtype, element counts and semantic bindings match.

The descriptor report is an object keyed by role and follows the profile schema
above. It must come from the exporter or an audited runtime descriptor listing,
not a model-family guess. Write the resulting profile to a new metadata file
and retain the source metadata until device validation passes.

Adaptive thresholds, prompt cutoffs and ngram_n are speculative configuration,
not inferred from hidden width. Preserve desired values explicitly in the DSpark
configuration. auto_draft_tail and early_verify_exit are independent DSpark policy
booleans. Set them explicitly when migrating a speculative model to profiles;
an explicit draft_tail_window can enable Sink+Tail without automatic activation.
Rank-specific optimized Markov algorithms retain their documented
algorithmic restrictions and fallback paths.

Markov selection is independent of graph_execution and uses markov_mode in the
DSpark configuration: int8 (default), fp16_full or fp16_pruned. Both FP16
implementations require markov_rank=256. Full scan supports markov_threads=1/2;
pruning supports 1..8 and uses that configured worker count. Incompatible values
are rejected rather than silently changing precision or clamping worker counts.
The source W1/W2 files are FP16 in all modes; int8 quantizes them for computation.
To preserve an old native FP16 deployment, explicitly select fp16_full and its
previous 1/2 threads. To preserve the previous pruned deployment, explicitly select
fp16_pruned and 4 threads. Do not omit the mode and assume graph flags select FP16.

Speculative draft profiles require draft_layout. valid_rows selects leading or
trailing placement of DraftCount() active rows. anchor_row and logits_row are
absolute zero-based rows; -1 resolves to the first active row. The anchor is written
at anchor_row, active rows otherwise contain the configured mask token, and inactive
rows contain the explicit padding_token_id. logits_row starts the contiguous output
rows used for candidate selection. Each range is checked against runtime row count.
Row count comes from the position_ids binding, not the verify length or model name.

This profile contract uses block-visible attention for active rows. All other mask
rows are masked; active positions are contiguous from the effective context length.
Inactive rows receive distinct positions after the active range. KV capacity must
accommodate the whole static row block. Scatter geometry uses the configured KV
head count and validates the buffer size. Causal or arbitrary noncontiguous layouts
require a separate contract. Official standard models with no graph_execution
continue to use the upstream causal interface.

For explicit profiles, output aliases determine logits/shard identity regardless
of physical order. Unrecognized outputs are not treated as output-0 logits.
Output CPU reads use binding policy plus mandatory semantic consumers; raw/forward
and graph-family switches no longer choose the read set. An official standard
model with no graph_execution retains the pre-existing output-0 fallback.
Profiles default to CPU reads for correctness, so
device-only outputs must be marked deliberately to avoid unnecessary transfers.

For profiled Context and Context-prefill graphs, alias the tap input as
context_taps and the position input as position_ids. Alias each Context KV output
as `kv_N_k` or `kv_N_v`, where N matches the Draft input's layer number.
The engine validates FP16/FP32 dtype and four-dimensional geometry on both ends,
then copies using the Draft tensor's actual heads, head dimension and capacity.
An unmatched layer, changed dtype or invalid copy range fails before the copy.
DSpark Draft and Context graphs require these explicit profiles.

Worker threads inherit the OS affinity by default. Optional CANN_LM_WORKER_CPUS
accepts comma-separated CPU IDs, for example 4,5,6. The engine contains no default
platform CPU numbering policy.

Neural draft execution requires an explicit mask_token_id in the DSpark
configuration, within the target vocabulary. There is no default vocabulary token.
Disabled and ngram-only execution do not require a mask token. Auxiliary model,
weight and Markov paths must be supplied explicitly through the API or DSpark
configuration; relative JSON paths resolve against the configuration directory.
Files next to the configuration are never auto-discovered.

Performance policy does not depend on graph_execution. Unconfigured loads retain
the upstream EXTREME_HIGH performance, HIGH bandwidth and UNSET memory-reuse
defaults. A deployment can explicitly set CANN_LM_PERF_MODE (0/1/2/3/4/103),
CANN_LM_BAND_MODE (0/1/2/3) and CANN_LM_MEMREUSE (off/low/high).
In particular, BAND_MODE=0 skips SetBandMode. Preserve previously validated
platform settings explicitly when migrating an existing KV-delta deployment.

## Multimodal requests

Image requests use autoregressive decoding, including the graph's rotary positions
and guarded greedy result when available. DSpark draft and verify execution remains
available for eligible text requests. Image requests require standard prefill and
decode input assembly with leading token rows. Requests with incompatible profiles
return an invalid argument before changing the context cache.

## ARM64 decode build

The FP16 vector and dot product kernels can be enabled for deployment targets that
support both CPU features. For an ARM64 CMake build, configure with
`-DCANN_LM_ARM_DECODE_OPTIMIZATIONS=ON`. For the OHOS build script, use:

```sh
CANN_LM_ARM_DECODE_OPTIMIZATIONS=ON bash scripts/cann_lm_engine/build_ohos.sh
```

The default build keeps the baseline ARM64 instruction set. The optimized build
requires ARMv8.2-A with FP16 vector arithmetic and dot product support.

## Validation

tests/cpp/engine/test_graph_interface_dry.cpp checks standard-path preservation,
explicit role selection, arbitrary shape sizes, dtype/name mismatch, configuration
errors and failure without partial descriptor edits.
Run the registered host check from the CMake build directory:

```sh
ctest -R '^ut_graph_interface_dry$' --output-on-failure
```
