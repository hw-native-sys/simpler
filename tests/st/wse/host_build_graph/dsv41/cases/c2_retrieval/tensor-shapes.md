# Source tensor contract: c2_retrieval

## Source 120-Core deployment

Each nonempty scan stripe loads its Q codes, scales and 32 head weights
once for all four PEs and reuses them across 128-position K blocks.
Each stripe receives the split page entries covering its own blocks
at their original offsets. Empty stripes receive no page entries.
The cache retains its combined table for consumers of interleaved records.

The root shares the selected IDs in groups of 32 and pads the tail with
`INT_MAX`. Each PE accumulates ranks in a local Tile and scatters valid
IDs and score bits directly. The final score restore follows a Core barrier.

Retrieval reads populated index pages and the main KV pool. Each query scans blocks of eight positions across three columns, totaling 15 Cores, in one reticle; padding is masked by valid counts, and the root Core merges Top-512. C2 produces one compressed record per two rows.

## Inputs, shards and delivery

| Stage | Logical inputs and types | Effective shards and compute members | Output, layout and delivery |
| ----- | ------------------------ | ------------------------------------ | --------------------------- |
| Index pages | Separate pages and interleaved pages, each with its own page table | Each of 8 cache Cores holds a copy | Each position has 64 B of FP4 codes and 4 B of E8M0 scales. In the interleaved layout, each eight-position block has 512 B of codes followed by 32 B of scales |
| Main KV pool | 320 B compressed records on Bailu and the main page table | FA maps selected logical positions to physical rows | The physical row is 128×page_table[logical_position//128]+offset_within_page |
| LI scan and selection | 32 heads per query, head dimension 128; K grouped FP4/E8M0, scaled weights BF16[32] (64 B); valid history length floor((start+t+1)/2) | 15 Cores in three columns of the same reticle partition S in blocks of 8 positions; four PEs take turns handling matrix tiles of 32 positions, padding only the final matrix tile. Head-by-head BF16 accumulation preserves the original rounding order, and only final position scores go to Top-K | Each query root gathers 15 summaries and selects at most 512 positions; the header contains an I32 valid count plus 512 I32 IDs, with unused IDs=-1 |

## Tasks and synchronization

Linked Q binds either a local 2176-byte record with zero stride or an
eight-row view with a 2176-byte token stride. The local weight row
contains 32 scaled BF16 values.

`RetrievalMode.C2` runs Top-K with `cutoff_last=true`, including in
`ratio_one_history_16401`. After the root's four PEs finish writing the
selection, all 15 Cores of the query participate in a Gather within the scan
entry. The first ten stripes each receive an identical local I32[1, 513]
`selection_fa` header. The original header is also exported from the root.
The [scan placement](../common/tensor-shapes.md#retrieval-scan-and-selection)
follows the query endpoints when projection and retrieval run together.
When requested, `scan_scores` exposes BF16 [max(16, padded),8] per stripe.

The Host prepares read-only caches during standalone deployment, rounds scaled FP32 logical weights to BF16 and writes them to scanning Cores, exporting them through `scan_weights`; the device executes only `retrieval_scan_and_select` (ID 138, 120 Cores). L2 `scan_weights` have already been scaled by the upstream projection, and retrieval directly binds those shards. L2 receives caches already written by Compressor and C2 Indexer and explicitly deploys [sparse_attn](../sparse_attn/tensor-shapes.md) after `retrieval_scan_and_select`, reading retrieval's Top-512 output and the compressed pool. Cache bytes and quantization midpoints are validated in the [dedicated C2 writeback cases](https://github.com/zhusy54/wse-kernel-lib/blob/0daa09741e6e3dc8af6109c872d9f2e82e34479e/examples/dsv41/cases/c2_cache_writeback/tensor-shapes.md).

- For valid stripes each PE stages up to four historical K blocks in the Core buffer. Empty stripes publish empty summaries directly. After ReLU, QK is converted to BF16 and accumulated in head order 0–31 using BF16 TFMA, with one rounding per fused multiply-add. For stripes longer than 512 positions, two rounds of Tile histograms locate the threshold, and the four PEs write their own summary intervals according to selected counts. Ties at the threshold favor smaller global position IDs. If any PE has more than 512 candidates, the four PEs filter summaries in groups and PE0 merges retained candidates.

The following device final-state views are for `fixed_batch`. Shapes include the capacity and padding actually observed by this case.

| Final-state tensor | Observed shape per owner | dtype | Physical owner |
| ------------------ | ------------------------ | ----- | -------------- |
| `selected_positions` | `[1, 2052]` | u8 | 0,3,30,33,60,63,90,93 |
| `selection_fa` | `[1, 513]` | i32 | Columns 0, 1, 3 and 4 of each reticle |
| `scan_weights` | `[1, 32]` | bf16 | 0–119 |

[Physical coordinates, data types and address lookup](../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses) · [Deployment](../../operators/retrieval/kernels/orchestration/deploy.py)

The scan accepts index pages with `ratio=1` and additionally outputs at most 2048 candidate blocks. `ratio_one_history_16401` covers both long-stripe Top‑K and candidate-block output.
