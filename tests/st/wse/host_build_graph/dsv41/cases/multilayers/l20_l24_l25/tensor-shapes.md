# L20 → L24 → L25

The Simpler test in this directory checks the logical outputs against the CPU reference and verifies the resident Device and Core bindings.

One Host submission runs the same eight tokens through all three layers.
One NEXT_LEVEL group dispatches the combined graph to four Devices. Each
Device receives 120 SRAM windows and one home-GM pool view; only child 0
has a writable pool argument. The Host waits once, after submission, with
no layer-boundary wait, readback or resubmission. The top-level `Binding`
owns the SRAM batch, registrations and completion. `binding.runs` is the
one-element tuple `(binding.completion,)`; all three layer views refer to
that same Run. The task and Block budgets below apply to both placements.
The Worker allocates cache replicas and headers per Core. WO Input and
HC FFN each reserve a private 64 KiB per participating Core in each layer.

`multilayers.l20_l24_l25.program.build` builds one kernel set. L24
rescores with its own arguments and dependencies using the shared indexed
kernels. Only L20 invokes cache writers K60 and K132 and uses compensated
WO-A. L24 and L25 share the standard WO-A kernel.

| Layer | Tasks | Blocks | Producer and consumer |
| ----- | ----: | -----: | --------------------- |
| L20 | 89 | 1832 | K60 and K132 update the caches, K138 publishes selections and candidate replicas, K134 reads selected records |
| L24 | 84 | 1744 | K138 rescores the L20 candidates, K134 reads the new selection |
| L25 | 68 | 1360 | K134 uses the accepted L24 selection and L20 pool |
| Full chain | 241 | 4936 | One grouped root, four Device dispatches and one final wait |

Each indexed layer includes 64 K130 projection Blocks and 120 K130
postprocessing Blocks (15 active stripes for each of eight tokens).

```bash
python -m pytest tests/st/wse/host_build_graph/dsv41/cases/multilayers/l20_l24_l25 --platform wsesim --manual include --device 0-3
```

Set `DSV41_MULTI_WORK` to a fresh directory to keep the default and
`remapped` results. `measurement.json` records deployment calls only.
`evidence.json` joins the Host events to the four dispatch identities by
Worker, Run ID and callable digest and checks a single task slot. The
`launch` section reports task and Block counts, per-Core SRAM address
high-water marks (including holes), upload bytes, deployment time and
the interval from `Worker.submit` entry through `wait` return. Deployment
includes preparation and graph compilation but excludes input generation,
the initial program build, Golden checks, output reads and negative controls.
With `SIMPLER_WSE_CAPTURE_SYNC=1`, `SIMPLER_WSE_CAPTURE_MEMORY=0` and a
fresh `SIMPLER_WSE_MEMORY_CAPTURE_ID`, `layer_gaps_ns` gives the interval
on each Device from the last K136 PE return to the first successor K201
PE start. Without these records the gaps are unknown, not zero. Compare
WSEsim timings only under matching builds, placements and capture settings;
they do not measure hardware speedup.

## Historical four-Device comparison with `619fac6f8`

Both versions used the same 1K fixtures, 30-Core profile and sync capture
with memory tracing off. The stock macOS simulator intermittently failed
in `wait WSE groups` on both versions. For this comparison only, an isolated
WSEsim build supplied identical non-fixed `mmap` hints across processes
for the GroupService control regions. No barrier or kernel was disabled.

The baseline submitted three Runs, three NEXT_LEVEL groups and twelve
dispatches. Its seven `wait` calls covered three distinct handles and four
repeat confirmations. The combined graph submitted one Run, one group and
four dispatches, with one final wait. Both layouts and both versions had
241 Tasks, 5,176 Blocks, 792,545,876 H2D bytes and a maximum per-Core
SRAM address high-water mark of 67,263,108 bytes.

Single samples, baseline → combined (gap ranges span the four Devices):

- Default: deployment 150.43 → 77.99 s; first submit to last wait
  101.60 → 41.27 s. L20 → L24 gap 22.85–22.87 s → 19.7–26.1 ms;
  L24 → L25 gap 33.57–33.58 s → 6.4–15.5 ms.
- Remapped: deployment 103.45 → 71.86 s; first submit to last wait
  82.67 → 41.26 s. L20 → L24 gap 17.69 s → 9.2–14.5 ms;
  L24 → L25 gap 23.27–23.28 s → 9.9–16.4 ms.

In each placement all 346 output byte digests matched the baseline, as
did the corresponding CPU reference digests. Both versions failed the
same three exact checks out of 233: `l24_selected_positions` (212 byte
differences), `l25_selected` (2) and `l25_slot2_index_6` (1). The checks
and tolerances remain unchanged; these are not passing Golden runs.

## 1K context and Top-512

A single sequence starts with 1,016 historical rows. The eight decode tokens
write positions 1,016–1,023. Token `t` sees positions 0 through `1016 + t`.
The private U8 window has 256 rows of 544 bytes. Each token reads the most
recent 128 rows in time order, ending at physical slot `248 + t`.

The CPU scores all visible L20 positions with its own Q and head weights.
It computes the candidate pool independently from the maximum score in
each eight-position block, always qualifying the partial last block.
All 128 blocks fit the Top-2048 pool for every token. L24 recomputes Q and
head weights from the L20 layer output, expands only the candidate blocks
and excludes future positions. Both scans break score ties by smaller
position and publish their Top-512 in ascending position order.

The test compares sets as well as the exact ordered records. With the fixed
inputs, L24 replaces 259, 253, 266, 251, 263, 243, 270 and 238 L20 positions
for tokens 0 through 7 respectively.

## Attention handoff

L20 and L24 use separate Indexer projections. Only scoring stripes need Q
and a 64-byte BF16 weight row. L24 checks the inherited transform and
the exact BF16 matrix digest before reading L20 split K and scales.

| Producer and data | Producer device layout | Consumer and access method |
| ----------------- | ---------------------- | -------------------------- |
| L20 `compressed_pool` | Home GM, [1024, 320] U8, one compressed KV per row | L20, L24 and L25 K134 kernels use the same shared home-GM payload |
| `compressed_pages` | 8 U32 values at each of 32 primary readers | L24 and L25 retain the L20 reader tables |
| `split_pages` | 8 U32 values initialized on each of the 120 L24 scan cores at startup | L24 scans read local SRAM directly |
| L20 split K and scales | Cores 0–7 each store [1024, 64] U8 codes and [1024, 4] U8 scales | L24 scan tasks read according to the page table and candidate block positions |
| L20 `combined_k` and `combined_pages` | Cores 0–7 each hold [128, 544] U8 and 8 U32 page IDs | Each record packs eight 64-byte keys followed by eight 4-byte scales. The CPU reindexes this layout independently of the native split cache |
| L20 `candidate_blocks` → `cand_pool` | Eight roots supply I32[2049] headers containing count, logical block IDs and -1 padding | L24 scan reads its local L20 header on all 120 Cores |
| L24 `selected_positions` | One I32[513] record per token, containing count, logical positions, and -1 padding | Scan 138 publishes to 80 FA Cores. L24 and L25 attention kernels share each local replica |

The physical roots in logical token order are 0, 3, 30, 33, 60, 63, 90
and 93. The SRAM initialization batch sets the unused fields to -1.
K138 joins the root PEs and sends only the bounded count and ID prefix.
The original full headers, including all padding, are checked exactly.

The L20 cache producer (K132 on child 0, K60 elsewhere) and L20 K138
feed L24 K138 through explicit dependencies. L25 K134 depends on the
L20 cache producer and L24 K138. The graph check separates repeated
kernel IDs by reachability from each K201, then resolves the two K130
tasks within each indexed layer by their edges to and from K216.

K138 writes ten selection headers per token during L20 and L24.
K134 consumes the resident header
on each of the 80 attention Cores. For each token four primary readers
load up to 128 records each and share them with their paired readers.
L25 reuses L24's selections. Each layer has 64 live record buffers.

The test resolves the source address in each receiving K138 directory
against the token's L24 root. After completion, it checks that the shared
batch rejects an upload to the directory. Swapping the expected L20 and
L24 producer labels for token 0 must fail verification on stripe 1 without
modifying the Device pointer.
Candidate headers are compared exactly and separately from layer precision.

## MoE to the next layer frontend

In every layer the graph orders Gate, FFN Down and K136 explicitly.
K136 uses the same 80 dense HC positions and the same four Devices.
Rank `r` writes both `x` and `pre_mix` on child `r % 4`, Core `r // 4`.
An explicit K136 → K201 edge orders each successor HC stage, which
consumes those same SRAM views. The allocations and shared cache remain
valid through the final reader.
See [task completion](../../common/tensor-shapes.md#task-completion).

Each layer retains the full BF16 Down outputs in Gate order. Ranks 0–79
hold three routed shards of shape `[capacity,64]`. Ranks 80–119 hold
one shared shard of shape `[capacity,128]`. The default capacity is 16.
Each producer packs the eight local rows in token order. Combine receives
only `[8,64]` for each expert. After K244 drains its packed writes and
joins the full-die Group, K136 gathers the shared half-rows directly
from source SRAM. Shared owner `80+j` supplies columns 0–63 to logical
consumer `2j` and columns 64–127 to `2j+1`. Each consumer reserves
1 KiB of local SRAM for those eight BF16 half-rows and uses them in the
weighted sum. The trace requires all six K244 Group rounds and checks the
last arrival of the post-pack round against the first K136 start. The case
compares all gathered rows byte for byte.
The Gate counts and origin maps stay with the Down computation.

CPU computes experts 3–5 for the fixed sample from each layer's independent reference FFN inputs, producing unweighted BF16 rows with shape [8 token, 3 experts, 5120 hidden]. Deployment splits hidden into 80 shards of [8, 3, 64] and writes them directly to combine-core SRAM before startup. Device `ffn_entry` computes local experts 0–2 and shared.

`combine` looks up BF16 expert rows in the Top-6 order provided by device Gate, multiplying and accumulating directly with FP32 routing weights. The sum of six routed branches is first rounded to BF16, then added to BF16 shared and rounded to BF16, before applying the HC residual and coefficients. Four PEs each process two tokens, with two 32-column vector tiles per PE. The [multi-layer Golden](golden.py) checks the combined activations.

| Layer-tail tensor | Logical shape and type | Local layout on cores 0–79 |
| ----------------- | ---------------------- | -------------------------- |
| `x` | [8, 4, 5120] BF16 | Core `b` holds the corresponding 64 columns with shape [8, 4, 64] |
| `pre_mix` | [8, 4] FP32 | One identical [8, 4] replica per core |

The chain retains all three layers' frames through final comparison.
Gate's eight selection records follow the score producers, which may use
different Cores from the FFN output shards when the caller remaps the stages.
The cross-Device Group membership is fixed for the whole submission.
WO, HC-FFN and Gate scoring share Group 3 when they use the dense Core
set. Other placements receive separate slots by physical membership:
6 and 5 for reusable sets, then 1 and 0 for sets used in one layer since
local attention and Scan groups also use those logical IDs. Consecutive
WO and HC-FFN stages with identical membership in one layer count once,
even if their Core orders differ. An unsupported combination is rejected
before any upload.

Only a successful terminal wait permits publication to standalone callers.
Rejection tests use a separate Host-only Run as a wrong completion and
also check missing completions, substituted views and premature overwrites.
`binding.close()` or replacing the shared batch releases the allocations
and publications. A malformed L25 expert input and an out-of-bounds SRAM
plan exercise rollback before any layer can launch.
The `run_with_worker` context owns the binding from successful deployment
through the case checks. It closes the binding on audit errors and reports
Golden mismatches after the lifetime or placement controls and cleanup.

## Numerical acceptance

All three resident layers use Recipes Gate dispatch, compensated FFN projections
with BF16 rounding before SwiGLU, compensated WQ-B and online softmax.
L20 uses compensated WO-A. L25 selects WQ-B entry 137. The CPU chain uses
`evaluate_recipes(..., wse_mhc=True)` for L20 and L24 and the standalone
L25 reference for reuse. Each layer applies HC Post by multiplying the
FFN output by the post coefficient and accumulating the four residual
streams in order with FP32 fused multiply-add before BF16 conversion.
L24 consumes logical L20 combined K and pages. The chain checks every
replica of the L20 split and combined K bytes exactly. The single-layer
FP4 byte budget applies only to standalone L20.

Primary acceptance uses CPU to compute caches, selected positions, `x`, and `pre_mix` layer by layer from the logical L20 inputs. This recurrence is the reference for L24 and L25 windows, expert outputs, routing weights, and `pre_mix`. Page tables, selected positions, routing IDs, and historical window records are compared exactly item by item; each layer also checks that all 80 `pre_mix` replicas match elementwise.

The full-layer `x` NRMS limits for L20, L24, and L25 are 0.8%, 1%, and 3%, respectively. Accounting for accumulated inter-layer BF16 and FP8 error, newly written L24 and L25 window records are checked row by row using decoded values, with NRMS limits of 1% and 5.5%; the per-row limits for expert outputs are 2.5% and 6.5%.

The 1K case propagates only CPU boundaries via `context_1k.evaluate_chain`. The short-case diagnostic with captured boundaries remains separate.

### Rounding at the Top-512 boundary

Replaying the fixed CPU inputs for each layer through the standalone
WSEsim attention kernel isolates rounding from inter-layer propagation.
Before the kernel correction, 11, 12 and 33 of the 262,144 BF16 elements
differed from the CPU reference for L20, L24 and L25 respectively. After
inverse rotation, those differences changed 1, 1 and 2 MXFP8 WO codes.
The updated kernel matches both the BF16 reference and the WO codes on
all three replays.

At L20 token 2, head 40, channel 396, the old kernel produced
−0.0037689208984375 (WO code `0xc7`). The updated kernel produces
−0.0037841796875 (WO code `0xc8`), matching the original CPU result.
This difference can change the next layer's Top-512 membership.
The end-to-end check still derives all positions from the independent
CPU chain and compares the device selections exactly.

### Propagation into L25 routing

After correcting attention, one residual element of L20 token 4 (stream 0,
channel 976) still differed from the CPU result. With the same expert row
and residual, the old [FFN mHC kernel](../../hc_ffn/tensor-shapes.md)
produced a post-mix factor of 1.7458695. The combined value was 240.5,
which rounds to 240 in BF16. The CPU value of 240.50003 rounds to 241.
Replaying the L20 boundary through the CPU chain swapped L25 experts
1 and 2 for that token.

The updated mHC reduction and sigmoid give a factor of 1.7458696 and a
combined value of 240.50002, which rounds to 241. This isolated replay
uses the same FP32 combine operations for both sets of coefficients.
The full chain compares expert IDs and slot indices exactly.
