# Source tensor contract: c2_retrieval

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

Retrieval reads the populated split index pages. C2 produces one
compressed record per two rows. Attention consumes the main KV pool.

## Inputs, shards and delivery

| Stage | Logical inputs and types | Effective shards and compute members | Output, layout and delivery |
| ----- | ------------------------ | ------------------------------------ | --------------------------- |
| Index pages | Separate pages and interleaved pages, each with its own page table | Each of 8 cache Cores holds a copy | Each position has 64 B of FP4 codes and 4 B of E8M0 scales. In the interleaved layout, each eight-position block has 512 B of codes followed by 32 B of scales |
| Main KV pool | 320 B compressed records on Bailu and the main page table | FA maps selected logical positions to physical rows | The physical row is 128×page_table[logical_position//128]+offset_within_page |
| LI scan and selection | 32 heads per query, head dimension 128; K grouped FP4/E8M0, scaled weights BF16[32] (64 B); valid history length floor((start+t+1)/2) | 15 Cores in three columns of the same reticle partition S in blocks of 8 positions; four PEs take turns handling matrix tiles of 32 positions, padding only the final matrix tile. Head-by-head BF16 accumulation preserves the original rounding order, and only final position scores go to Top-K | The merger combines nonempty summaries in stripe order and selects at most 512 positions; the header contains an I32 valid count plus 512 I32 IDs, with unused IDs=-1 |

## Tasks and synchronization

Linked Q binds either a local 2176-byte record with zero stride or an
eight-row view with a 2176-byte token stride. The local weight row
contains 32 scaled BF16 values.

`RetrievalMode.C2` runs Top-K with `cutoff_last=true`, including in
`ratio_one_history_16401`. After final selection, all 60 query PEs gather
the count and valid IDs into ten local `selection_fa` headers. The eight
root headers remain visible as `selected_positions` and retain their -1
tails.
The [scan placement](../common/tensor-shapes.md#retrieval-scan-and-selection)
follows the query endpoints when projection and retrieval run together.
When requested, `scan_scores` exposes BF16 [max(16, padded),8] per stripe.

Standalone preparation rounds scaled FP32 weights to BF16, initializes
the read-only caches and exposes `scan_weights` on all 120 Cores.
In the absence of explicit placement, Host K/S replicas are assigned
together to the eight largest consuming intervals. Bound caches retain
their producer placements and immutable page order.
The device entry is `retrieval_scan_and_select` (ID 138).
The [L2 graph](../layers/l2_c2_full/tensor-shapes.md) uses the already
scaled upstream weights. K138 and paged K134 share a single submission.
The [C2 writeback cases](../c2_cache_writeback/tensor-shapes.md) verify
cache bytes and quantization midpoints.

Four PEs accumulate BF16 scores in head order 0 through 31 with one
rounding per TFMA. The merger gathers only valid remote IDs and scores,
using its own compact interval directly. An empty stripe joins the
required barriers without sending a packet. A separate result owner
receives the count and valid IDs. The original header owner and the
-1 tail are preserved.

The following device final-state views are for `fixed_batch`. Shapes include the capacity and padding actually observed by this case.

| Final-state tensor | Observed shape per owner | dtype | Physical owner |
| ------------------ | ------------------------ | ----- | -------------- |
| `selected_positions` | `[1, 2052]` | u8 | 0,3,30,33,60,63,90,93 |
| `selection_fa` | `[1, 513]` | i32 | Columns 0, 1, 3 and 4 of each reticle |
| `scan_weights` | `[1, 32]` | bf16 | 0–119 |

[Physical coordinates, data types and address lookup](../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses) · [Deployment](../../operators/retrieval/kernels/orchestration/deploy.py)

The scan accepts index pages with `ratio=1` and additionally outputs at most 2048 candidate blocks. `ratio_one_history_16401` covers both long-stripe Top‑K and candidate-block output.
