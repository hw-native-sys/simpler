# Source tensor contract: c1_retrieval

## Source 120-Core deployment

Each nonempty scan stripe loads its Q codes, scales and 32 head weights
once for all four PEs and reuses them across 128-position K blocks.
In a full scan, each stripe receives the split page entries covering
its own blocks at their original offsets. Empty stripes receive no entries.
The cache retains its combined table for consumers of interleaved records.

The root shares the selected IDs in groups of 32 and pads the tail with
`INT_MAX`. Each PE accumulates ranks in a local Tile and scatters valid
IDs and score bits directly. The final score restore follows a Core barrier.

L20 scans the full history, publishes Top-512 positions and up to 2048 candidate blocks, and exposes the main KV pool for Fetch.

In L24, [C1 Reindex](../c1_reindex_fa/tensor-shapes.md) reads one `cand_pool` row (`I32[2049]`) per Core. Each stripe receives the full split page table because the candidate blocks can appear in any order. It rescores the listed blocks and publishes up to 512 positions per query. An empty row selects no positions.

## Inputs, shards and delivery

| Stage | Logical inputs and types | Effective shards and compute members | Output, layout and delivery |
| ----- | ------------------------ | ------------------------------------ | --------------------------- |
| Index pages | Separate pages and interleaved pages, each with its own page table | Each of 8 cache Cores holds a copy | Each position has 64 B of FP4 codes and 4 B of E8M0 scales. In the interleaved layout, each eight-position block has 512 B of codes followed by 32 B of scales |
| Main KV pool | 320 B compressed records on Bailu and the main page table | FA maps selected logical positions to physical rows | Each physical row is 128×page_table[logical_position//128]+offset_within_page |
| LI scan and selection | 32 heads per query, head dimension 128; K grouped FP4/E8M0, scaled weights BF16[32] (64 B); valid history length floor((start+t+1)/1) | 15 Cores across three columns of one reticle split the sequence into blocks of 8 positions. Each Core scores 128 positions per tile (32 per PE). The final tile is padded as needed. After ReLU, each PE converts QK to BF16 and accumulates heads 0–31 in order using BF16 TFMA, rounding once per fused multiply-add | Each query root merges 15 summaries into an I32 count and 512 I32 position IDs padded with -1. The full scan also publishes a count and up to 2048 block IDs |

## Tasks and synchronization

`RetrievalMode.C1` runs Top-K with `cutoff_last=false`. The root publishes
the count and 512 position IDs to the ten FA receivers on stripes 0–9.
The [scan placement](../common/tensor-shapes.md#retrieval-scan-and-selection)
follows the query endpoints when projection and retrieval run together.

Linked Q binds either a local 2176-byte record with zero stride or an
eight-row view with a 2176-byte token stride. The local weight row
contains 32 scaled BF16 values.

For standalone deployment, the Host first prepares read-only pages and rounds scaled FP32 logical weights to BF16, writes them to each query's 15 scanning Cores, and exports them through `scan_weights`. When the caller provides `scan_q`, scanning directly binds the already scaled upstream `scan_weights`. The compute entry is `retrieval_scan_and_select` (ID 138, 120 Cores). Native cache publication precedes this entry for foreign sources. Local shards read owner SRAM directly. Each PE stages up to four historical K blocks in the Core buffer for 32 positions. After all four PEs publish scores, four lanes gather each stripe's summary. The root Core waits until all four PEs have gathered summaries before publishing selected positions and candidate blocks. Code midpoint cases are accepted in the [K cases](../k/tensor-shapes.md).

The L20 Compressor writes the main KV pool, while the K pipeline publishes index pages and directly binds the existing 2176 B query record on each Core and 64 B of weights per query. Inside Scan, the root's four PEs synchronize after writing the selection header. All 15 stripes join the two lane barriers in [publish_selection_fa](../../common/selection_fa.h). Ranks 0 through 9 each gather one 2052-byte header from the root into separate local storage. Across eight queries this produces 80 copies. The operator checks each copy against its root.

L20 distributes the candidate header to all 120 Cores (ID 120), then runs [Fetch](../../common/sparse_attn/fetch.py) (ID 56) and [sparse attention](../sparse_attn/tensor-shapes.md) (ID 134). The main pool remains live through the final cache consumer.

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
