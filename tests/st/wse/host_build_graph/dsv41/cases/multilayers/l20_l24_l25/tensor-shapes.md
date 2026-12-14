# L20 → L24 → L25

This document preserves the source model shapes and logical owner numbering. Source Plan commands refer to kernel-lib; native execution uses the sibling test entry. The migration report records the actual native Device/Core bindings and transport differences.

The three layers execute serially within one 120-core Plan, with a one-to-one correspondence between physical cores and logical blocks. The same batch of 8 tokens passes through the frontends, attention, and FFN of L20, L24, and L25 in order. The three routed slots and one shared slot retain the routing contract of the single-layer cases.

```bash
examples/dsv41/run.sh multilayers/l20_l24_l25 --prepared
```

## Attention handoff

| Producer and data | Producer device layout | Consumer and access method |
| ----------------- | ---------------------- | -------------------------- |
| L20 `compressed_pool` | Bailu, [256, 320] U8, one compressed KV per row | L24 and L25 fetch bind to the same Bailu address |
| `compressed_pages` | 2 U32 values initialized on each of the 80 FA cores at startup | L24 and L25 fetch read the same local SRAM page table |
| `combined_pages` | 1 U32 value initialized on each of the 120 L24 scan cores at startup | L24 scans read local SRAM directly |
| L20 `combined_k` | Cores 0–7 each store [16, 544] U8 combined records, each containing 8×64 B codewords and 8×4 B scales | L24 scan tasks read according to the page table and candidate block positions |
| L20 `candidate_blocks` | One I32[2049] record per token, containing count, logical block IDs, and -1 padding | L24 scan cores fetch candidates from the writing root by token |
| L24 `selected_positions` | One I32[513] record per token, containing count, logical positions, and -1 padding | L24 distributes to 80 FA cores; L24 and L25 fetch read the same local replica directly |

The token root cores for both index record types are 0, 3, 30, 33, 60, 63, 90, 93 in order. Host loads weights, initial caches, page tables, and task descriptors at startup. Data is accessed through device-buffer bindings during execution, and end-state observations are used for golden comparison.

L20 `c1_retrieval_scan_and_select` (kernel 138) publishes candidate blocks. L24 `gather_segments` distributes candidates from the resident L20 buffer. The following `scan_and_select` (kernel 75) fuses history reads, scoring, and position selection. `selected_to_fa` distributes selected positions to 80 FA cores; the cross-layer selection trace connects this gather to L25 fetch.

## MoE to the next layer frontend

Each layer's `ffn_entry` leaves BF16 expert rows on the Down producer cores. For each of the three routed slots, cores 0–79 hold [capacity, 64] shards in column order, and core `b` runs `combine` to read its three local shards directly. For the shared slot, cores 80–119 hold [capacity, 128] shards in column order, with two `combine` cores each reading 64 columns from each shard. The default capacity is 16.

CPU computes experts 3–5 for the fixed sample from each layer's independent reference FFN inputs, producing unweighted BF16 rows with shape [8 token, 3 experts, 5120 hidden]. Deployment splits hidden into 80 shards of [8, 3, 64] and writes them directly to combine-core SRAM before startup. Device `ffn_entry` computes local experts 0–2 and shared.

`combine` looks up BF16 expert rows in the Top-6 order provided by device Gate, multiplying and accumulating directly with FP32 routing weights. The sum of six routed branches is first rounded to BF16, then added to BF16 shared and rounded to BF16, before applying the HC residual and coefficients. Four PEs each process two tokens, with two 32-column vector tiles per PE. The rounding order is validated elementwise by the combine numerical case (source reference: `examples/dsv41/cases/ffn_combine_rounding/tensor-shapes.md`). Source reference; no matching native case document is delivered here.

| Layer-tail tensor | Logical shape and type | Local layout on cores 0–79 |
| ----------------- | ---------------------- | -------------------------- |
| `x` | [8, 4, 5120] BF16 | Core `b` holds the corresponding 64 columns with shape [8, 4, 64] |
| `pre_mix` | [8, 4] FP32 | One identical [8, 4] replica per core |

L24 and L25 `hc_qa` directly read the two addresses written by the preceding layer on the same core. Each layer's activations and indices remain resident until validation ends, for platform trace and final comparison access.

## Numerical acceptance

Primary acceptance uses CPU to compute caches, selected positions, `x`, and `pre_mix` layer by layer from the logical L20 inputs. This recurrence is the reference for L24 and L25 windows, expert outputs, routing weights, and `pre_mix`. Page tables, selected positions, routing IDs, and historical window records are compared exactly item by item; each layer also checks that all 80 `pre_mix` replicas match elementwise.

The full-layer `x` NRMS limits for L20, L24, and L25 are 0.8%, 1%, and 3%, respectively. Accounting for accumulated inter-layer BF16 and FP8 error, newly written L24 and L25 window records are checked row by row using decoded values, with NRMS limits of 1% and 5.5%; the per-row limits for expert outputs are 2.5% and 6.5%.

To investigate a single-layer discrepancy, pass the simulation snapshot to `reference(..., actual_boundary=...)` to recompute downstream results from the captured preceding-layer `x` and `pre_mix`.
