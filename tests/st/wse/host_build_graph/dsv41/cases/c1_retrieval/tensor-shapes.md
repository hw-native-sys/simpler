# Source tensor contract: c1_retrieval

## Source 120-Core deployment

Each nonempty stripe loads Q codes, scales and one row of 32 BF16
weights once for all four PEs. The same Q tile serves successive
128-position K panels. Complete contiguous local K and scale panels can
be read directly. Other panels use checked indexed copies of the live
rows. Each dense stripe binds only the split page entries covering its
blocks and subtracts the first logical page before indexing the slice.
Empty dense stripes need no page entries. In score-observation mode,
the last physical block and the padded final matrix remain visible.
The combined table remains
available for consumers of interleaved records.

Selection uses two score-byte and four ID-byte histogram rounds.
Ties favor smaller global IDs. Local packets retain raw BF16 scores.
Final sorting ranks the selected IDs in 32-ID tiles, using an INT_MAX
sentinel for a short tile. Only the final IDs enter the public header.

L20 scans the full history, publishes Top-512 positions and up to 2048 candidate blocks, and exposes the main KV pool for attention.

In L24, [C1 Reindex](../c1_reindex_fa/tensor-shapes.md) reads one `cand_pool` row (`I32[2049]`) per Core. Each stripe receives the full split page table because the candidate blocks can appear in any order. It rescores the listed blocks and publishes up to 512 positions per query. An empty row selects no positions.

## Inputs, shards and delivery

| Stage | Logical inputs and types | Effective shards and compute members | Output, layout and delivery |
| ----- | ------------------------ | ------------------------------------ | --------------------------- |
| Index pages | Separate pages and interleaved pages, each with its own page table | Each of 8 cache Cores holds a copy | Each position has 64 B of FP4 codes and 4 B of E8M0 scales. In the interleaved layout, each eight-position block has 512 B of codes followed by 32 B of scales |
| Main KV pool | 320 B compressed records on Bailu and the main page table | FA maps selected logical positions to physical rows | Each physical row is 128×page_table[logical_position//128]+offset_within_page |
| LI scan and selection | 32 heads per query, head dimension 128; K grouped FP4/E8M0, scaled weights BF16[32] (64 B); valid history length floor((start+t+1)/1) | 15 Cores across three columns of one reticle split the sequence into blocks of 8 positions. Each Core scores 128 positions per tile (32 per PE). The final tile is padded as needed. After ReLU, each PE converts QK to BF16 and accumulates heads 0–31 in order using BF16 TFMA, rounding once per fused multiply-add | Each query root merges nonempty summaries into an I32 count and 512 I32 position IDs padded with -1. The full scan also publishes a count and up to 2048 block IDs |

## Tasks and synchronization

`RetrievalMode.C1` runs Top-K with `cutoff_last=false`. The root publishes
the count and 512 position IDs to the ten FA receivers on stripes 0–9.
The [scan placement](../common/tensor-shapes.md#retrieval-scan-and-selection)
follows the query endpoints when projection and retrieval run together.

Linked Q binds either a local 2176-byte record with zero stride or an
eight-row view with a 2176-byte token stride. The local weight row
contains 32 scaled BF16 values.

Standalone preparation initializes read-only pages and publishes the scaled
BF16 weight row on all fifteen Cores for each query. Linked Scan binds
the original Q and W endpoints. Each active stripe has two 40-byte local
Endpoint records pointing to the actual K and scale replicas.
`retrieval_scan_and_select` (ID 138) gathers remote summaries in stripe
order. For candidate discovery the four PEs also reduce blocks of eight
positions. A final partial block has maximum +Inf. Its private maxima and
the externally observed score range occupy separate storage.

The L20 Compressor writes the main KV pool. The K pipeline publishes index
pages before Scan. The original selection and candidate owners retain
their fixed terminal storage. All fifteen stripes join the publication
barriers in [C1 publication](../../operators/retrieval/kernels/incore/kernel.cpp). Rank
zero supplies its own header and ranks 1 through 9 gather the count and
up to 512 valid IDs. Preparation places the static `-1` tail directly at
each destination. The complete public extent stays 2052 bytes.
Each of the eighty local headers is checked against its query root.

In L20 the eight ordered candidate roots are also the final local copies.
The same publication round delivers the count and the valid block IDs to
the remaining 112 Cores. Static padding completes each 8196-byte header.
[Sparse attention](../sparse_attn/tensor-shapes.md)
(ID 134) consumes Scan's real selection headers in the same graph.
The main pool remains live through the final cache consumer.

Without a placement override, Host inputs place the eight K and scale
replicas on the largest jointly consumed ranges. A score stripe can move
within its token group. The fixed output root and receiver positions
stay in logical order, independently of the scoring order.

For zero-base standalone Scan, the frame starts with the original
128-byte control record. Selection receivers keep their headers at
+128 bytes and a root with no explicit candidate offset stores its block
header at +2304 bytes. The tables, scoring and merge fields follow these
outputs. A conflicting allocation fails before the first upload.

Standalone cases check position and candidate headers against independent
scores. Every scan weight is checked exactly and again by the logical
precision check. The `history_513` case also checks visible scores on every
stripe. The [capacity alias](../c1_candidate_capacity/tensor-shapes.md)
uses the same implementation and checks as `candidate_capacity`.
The [cache writeback cases](../c1_cache_writeback/tensor-shapes.md) verify the
two page layouts. The following final-state views are for `fixed_batch`.

| Final-state tensor | Observed shape per owner | dtype | Physical owner |
| ------------------ | ------------------------ | ----- | -------------- |
| `selected_positions` | `[1, 2052]` | u8 | 0,3,30,33,60,63,90,93 |
| `candidate_blocks` | `[1, 8196]` | u8 | 0,3,30,33,60,63,90,93 |
| `scan_weights` | `[1, 32]` | bf16 | 0–119 |

[Physical coordinates, data types and address lookup](../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses) · [Deployment](../../operators/retrieval/kernels/orchestration/deploy.py)
