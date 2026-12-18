# L20 → L24 → L25

This document preserves the source model shapes and logical owner numbering. Source Plan commands refer to kernel-lib; native execution uses the sibling test entry. The migration report records the actual native Device/Core bindings and transport differences.

The three layers execute serially within one 120-core Plan, with a one-to-one correspondence between physical cores and logical blocks. The same batch of 8 tokens passes through the frontends, attention, and FFN of L20, L24, and L25 in order. The three routed slots and one shared slot retain the routing contract of the single-layer cases.

```bash
examples/dsv41/run.sh multilayers/l20_l24_l25 --prepared
```

## Attention handoff

L20 and L24 reserve separate Indexer Q, Weights and 64-byte scan-weight
regions. Each scan reads the local Q row from its own eight-record view.
L24 inherits the L20 transform and explicit matrix unless its caller
provides them. Before reading split K and scales, L24 checks that the resulting
basis matches the producer tag, including the exact BF16 matrix digest.

| Producer and data | Producer device layout | Consumer and access method |
| ----------------- | ---------------------- | -------------------------- |
| L20 `compressed_pool` | Bailu, [256, 320] U8, one compressed KV per row | L20, L24 and L25 Fetch use the same shared home-GM payload |
| `compressed_pages` | 2 U32 values initialized on each of the 80 FA cores at startup | L20 uses its private table. L24 and L25 share the same resident copy on each Core |
| `split_pages` | 1 U32 value initialized on each of the 120 L24 scan cores at startup | L24 scans read local SRAM directly |
| L20 split K and scales | Cores 0–7 each store [128, 64] U8 codes and [128, 4] U8 scales | L24 scan tasks read according to the page table and candidate block positions |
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
the eight split K and scale owners and all 120 candidate copies. The independent
`l20_cand_pool` comparison is exact and separate from `layer_precision`.

## MoE to the next layer frontend

Each layer submits FFN Down, shared-GM publication and Combine in one Worker Run.
FFN kernel 47 computes and packs the Down shards on 120 Cores. The 120-Core
publication task depends on Down and copies inputs with foreign readers to shared GM.
Combine kernel 136 depends on the grouped publication's completion across all four
Devices. Its 80 Cores gather the required segments from source SRAM or shared GM
into local SRAM and apply the expert weights. Rank `r` writes `x` and `pre_mix` on
child `r % 4`, Core `r // 4`. The next HC stage consumes these SRAM views.
[Task completion](../../common/tensor-shapes.md#task-completion).

Each layer retains the full BF16 Down outputs in Gate order. Ranks 0–79
hold three routed shards of shape `[capacity,64]`. Ranks 80–119 hold
one shared shard of shape `[capacity,128]`. The default capacity is 16.
Each producer packs the eight local rows in token order. Combine receives
only `[8,64]` for each expert, including its half of the shared shard.
The Gate counts and origin maps stay with the Down computation.

CPU computes experts 3–5 for the fixed sample from each layer's independent reference FFN inputs, producing unweighted BF16 rows with shape [8 token, 3 experts, 5120 hidden]. Deployment splits hidden into 80 shards of [8, 3, 64] and writes them directly to combine-core SRAM before startup. Device `ffn_entry` computes local experts 0–2 and shared.

`combine` looks up BF16 expert rows in the Top-6 order provided by device Gate, multiplying and accumulating directly with FP32 routing weights. The sum of six routed branches is first rounded to BF16, then added to BF16 shared and rounded to BF16, before applying the HC residual and coefficients. Four PEs each process two tokens, with two 32-column vector tiles per PE. The rounding order is validated elementwise by the combine numerical case (source reference: `examples/dsv41/cases/ffn_combine_rounding/tensor-shapes.md`). Source reference; no matching native case document is delivered here.

| Layer-tail tensor | Logical shape and type | Local layout on cores 0–79 |
| ----------------- | ---------------------- | -------------------------- |
| `x` | [8, 4, 5120] BF16 | Core `b` holds the corresponding 64 columns with shape [8, 4, 64] |
| `pre_mix` | [8, 4] FP32 | One identical [8, 4] replica per core |

L24 and L25 `hc_qa` directly read the two addresses written by the preceding layer on the same core. Each layer's activations and indices remain resident until validation ends, for platform trace and final comparison access.

## Numerical acceptance

All three resident layers use ordinary Gate dispatch, BF16 FFN projection
outputs, compensated FFN and WQ-B projections, and online softmax. L25
selects WQ-B entry 137. The CPU reference runs `evaluate_recipes` with
`wse_mhc=True` for L20 and L24, then L25's own `evaluate`. L24 consumes
the logical L20 combined K and pages. Each reference layer combines its
own expert rows before passing the result to the next reference layer.
This case requires exact L20 split and combined K bytes, including all
replicas. The single-layer FP4 byte budget applies only to standalone L20.

Primary acceptance uses CPU to compute caches, selected positions, `x`, and `pre_mix` layer by layer from the logical L20 inputs. This recurrence is the reference for L24 and L25 windows, expert outputs, routing weights, and `pre_mix`. Page tables, selected positions, routing IDs, and historical window records are compared exactly item by item; each layer also checks that all 80 `pre_mix` replicas match elementwise.

The full-layer `x` NRMS limits for L20, L24, and L25 are 0.8%, 1%, and 3%, respectively. Accounting for accumulated inter-layer BF16 and FP8 error, newly written L24 and L25 window records are checked row by row using decoded values, with NRMS limits of 1% and 5.5%; the per-row limits for expert outputs are 2.5% and 6.5%.

To investigate a single-layer discrepancy, pass the simulation snapshot to `reference(..., actual_boundary=...)` to recompute downstream results from the captured preceding-layer `x` and `pre_mix`.
