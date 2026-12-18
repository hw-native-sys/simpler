# L20 → L24 → L25

One Worker runs L20, L24 and L25 serially across four Devices with 30 Cores each.
Logical owner `i` maps to Device slot `i // 30` and local Core `i % 30`.
Each Core runs four PEs. Run the manual case from the repository root with

```bash
python -m pytest tests/st/wse/host_build_graph/dsv41/cases/multilayers/l20_l24_l25 \
    --platform wsesim --device 0-3 --manual include --max-parallel 1
```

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

L20 and L24 reserve separate Indexer Q, Weights and 64-byte scan-weight
regions. Each scan reads the local Q row from its own eight-record view.
L24 inherits the L20 transform and explicit matrix unless its caller
provides them. Before reading split K and scales, L24 checks that the resulting
basis matches the producer tag, including the exact BF16 matrix digest.

| Producer and data | Producer device layout | Consumer and access method |
| ----------------- | ---------------------- | -------------------------- |
| L20 `compressed_pool` | Home GM, [1024, 320] U8, one compressed KV per row | L20, L24 and L25 Fetch use the same shared home-GM payload |
| `compressed_pages` | 8 U32 values initialized on each of the 80 FA cores at startup | L20 uses its private table. L24 and L25 share the same resident copy on each Core |
| `split_pages` | 8 U32 values initialized on each of the 120 L24 scan cores at startup | L24 scans read local SRAM directly |
| L20 split K and scales | Cores 0–7 each store [1024, 64] U8 codes and [1024, 4] U8 scales | L24 scan tasks read according to the page table and candidate block positions |
| L20 `combined_k` and `combined_pages` | Cores 0–7 each hold [128, 544] U8 and 8 U32 page IDs | Each record packs eight 64-byte keys followed by eight 4-byte scales. The CPU reindexes this layout independently of the native split cache |
| L20 `candidate_blocks` → `cand_pool` | Eight roots supply I32[2049] headers containing count, logical block IDs and -1 padding | L24 scan reads its local L20 header on all 120 Cores |
| L24 `selected_positions` | One I32[513] record per token, containing count, logical positions, and -1 padding | Scan 138 publishes to 80 FA Cores. L24 and L25 Fetch share each local replica |

The token root cores for both index record types are 0, 3, 30, 33, 60, 63, 90, 93 in order. Host loads weights, initial caches, page tables, and task descriptors at startup. Data is accessed through device-buffer bindings during execution, and end-state observations are used for golden comparison.

| Layer | Ordered retrieval and attention tasks |
| ----- | ------------------------------------- |
| L20 | Full Scan 138 → gen_cand_pool 120 → Fetch 56 → Attention 134 |
| L24 | Pool Scan 138 → Fetch 56 → Attention 134 |
| L25 | Fetch 56 → Attention 134 |

Scan publishes selections after the four root PEs join. For each query
the first ten stripes receive the I32[513] header. The 16 five-Core groups
each process 32 heads. Lane 0 computes the local window. Lanes 1–4 each
read up to 128 records of 320 bytes and pass a U32 count to Attention.
The chain records 80 local headers and 64 record buffers for each Fetch.
It checks the actual Scan and Fetch bindings, the local page tables,
the eight split K and scale owners and all 120 candidate copies.

Each scan receiver derives its source from the first summary address
in its SRAM metadata plus the offset from the summary to the selection.
The check resolves this address against the token's L24 root and compares
the local destination with the actual L24 and L25 Fetch tensor arguments.
L25 issues no selection gather. The negative test points Core 6 at token
0's L20 record and verifies that the address check rejects it.
The independent `l20_cand_pool` comparison is exact and separate from
`layer_precision`.

## MoE to the next layer frontend

The complete Down Run on all four Devices precedes each layer's combine input transfers and computation. The 80 combine outputs use the HC layout. Rank `r` writes both `x` and `pre_mix` on child `r % 4`, Core `r // 4`. The next HC stage consumes those same SRAM views. See [task completion](../../common/tensor-shapes.md#task-completion).

Each layer retains the full BF16 Down outputs in Gate order. Ranks 0–79
hold three routed shards of shape `[capacity,64]`. Ranks 80–119 hold
one shared shard of shape `[capacity,128]`. The default capacity is 16.
Each producer packs the eight local rows in token order. Combine receives
only `[8,64]` for each expert, including its half of the shared shard.
The Gate counts and origin maps stay with the Down computation.

CPU computes experts 3–5 for the fixed sample from each layer's independent reference FFN inputs, producing unweighted BF16 rows with shape [8 token, 3 experts, 5120 hidden]. Deployment splits hidden into 80 shards of [8, 3, 64] and writes them directly to combine-core SRAM before startup. Device `ffn_entry` computes local experts 0–2 and shared.

`combine` looks up BF16 expert rows in the Top-6 order provided by device Gate, multiplying and accumulating directly with FP32 routing weights. The sum of six routed branches is first rounded to BF16, then added to BF16 shared and rounded to BF16, before applying the HC residual and coefficients. Four PEs each process two tokens, with two 32-column vector tiles per PE.

| Layer-tail tensor | Logical shape and type | Local layout on cores 0–79 |
| ----------------- | ---------------------- | -------------------------- |
| `x` | [8, 4, 5120] BF16 | Core `b` holds the corresponding 64 columns with shape [8, 4, 64] |
| `pre_mix` | [8, 4] FP32 | One identical [8, 4] replica per core |

L24 and L25 `hc_qa` directly read the two addresses written by the preceding layer on the same core. Each layer's activations and indices remain resident until validation ends, for platform trace and final comparison access.

## Numerical acceptance

All three resident layers use ordinary Gate dispatch, BF16 FFN projection
outputs, compensated FFN and WQ-B projections, and online softmax. L25
selects WQ-B entry 137. The CPU chain uses
`evaluate_recipes(..., wse_mhc=True)` for L20 and L24. L25 retains its
standalone pre-dispatch calculation with a window RMS epsilon of `1e-6`
and the original FP32 expert projections before SwiGLU. Each layer combines
its own expert rows before passing the result to the next layer.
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
