# Source tensor contract: c1_retrieval

## Source 120-Core deployment

Retrieval reads populated index pages and the main KV pool. Each query scans blocks of eight positions across three columns, totaling 15 Cores, in one reticle; padding is masked by valid counts, and the root Core merges Top-512 while also producing at most 2048 candidate blocks.

## Inputs, shards and delivery

| Stage | Logical inputs and types | Effective shards and compute members | Output, layout and delivery |
| ----- | ------------------------ | ------------------------------------ | --------------------------- |
| Index pages | Separate pages and interleaved pages, each with its own page table | Each of 8 cache Cores holds a copy | Each position has 64 B of FP4 codes and 4 B of E8M0 scales. In the interleaved layout, each eight-position block has 512 B of codes followed by 32 B of scales |
| Main KV pool | 320 B compressed records on Bailu and the main page table | FA maps selected logical positions to physical rows | Each physical row is 128×page_table[logical_position//128]+offset_within_page |
| LI scan and selection | 32 heads per query, head dimension 128; K grouped FP4/E8M0, scaled weights BF16[32] (64 B); valid history length floor((start+t+1)/1) | 15 Cores in three columns of the same reticle partition S in blocks of 8 positions; four PEs handle matrix Tiles of 32 positions, padding only the final Tile. After ReLU, QK is converted to BF16 and accumulated in head order 0–31 using BF16 TFMA, with one rounding per fused multiply-add | Each query root gathers 15 summaries and selects at most 512 positions; the header contains an I32 valid count plus 512 I32 IDs, with unused IDs=-1; it also publishes a valid block count and at most 2048 eight-position block IDs |

## Tasks and synchronization

For standalone deployment, the Host first prepares read-only pages and rounds scaled FP32 logical weights to BF16, writes them to each query's 15 scanning Cores, and exports them through `scan_weights`. When the caller provides `scan_q`, scanning directly binds the already scaled upstream `scan_weights`. The device executes only `c1_retrieval_scan_and_select` (120 Cores). Each PE directly reads four historical K blocks remotely into its own matrix input buffer for 32 positions. After all four PEs publish scores, four lanes gather each stripe's summary. The root Core waits until all four PEs have gathered summaries before publishing selected positions and candidate blocks. Code midpoint cases are accepted in the [K cases](../k/tensor-shapes.md).

The L20 Compressor writes the main KV pool, while the K pipeline publishes index pages and directly binds the existing 2176 B query record on each Core and 64 B of weights per query. The complete layer explicitly deploys [sparse_attn](../sparse_attn/tensor-shapes.md) after `c1_retrieval_scan_and_select`, consuming positions selected by that same scan and the main pool written by Compressor.

Standalone cases validate device-generated selected positions, candidate blocks, scan weights and attention. Writeback bytes are accepted in the [dedicated C1 cache writeback cases](https://github.com/zhusy54/wse-kernel-lib/blob/905c503cf3446ca451de3b11add676dc61c4757e/examples/dsv41/cases/c1_cache_writeback/tensor-shapes.md). The following final-state views are for `fixed_batch`; shapes include the capacity and padding actually observed by this case.

| Final-state tensor | Observed shape per owner | dtype | Physical owner |
| ------------------ | ------------------------ | ----- | -------------- |
| `selected_positions` | `[1, 2052]` | u8 | 0,3,30,33,60,63,90,93 |
| `candidate_blocks` | `[1, 8196]` | u8 | 0,3,30,33,60,63,90,93 |
| `scan_weights` | `[1, 32]` | bf16 | 0–119 |

[Physical coordinates, data types and address lookup](../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses) · [Deployment](../../operators/c1_retrieval/kernels/orchestration/deploy.py)
