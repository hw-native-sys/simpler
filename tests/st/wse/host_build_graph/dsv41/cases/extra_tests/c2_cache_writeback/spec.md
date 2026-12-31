# C2 cache writeback

One single-Device root composes the Compressor, K and optional distributed writeback.
The Compressor writes four main-cache rows and supplies eight BF16 K64 shards directly in
the K input allocations. Each shard has four valid rows and an initialized 124-row zero tail. K 132 uses eight Cores on the Device and one record owner.
Fused K keeps the rotation angles in FP32 and selects the smaller
magnitude at E2M1 midpoints. The scan uses the same fused Q and K
formats as [C2 Full](../../../layers/l2_c2_full/spec.md).

| Case | Check |
| ---- | ----- |
| `single_page` | Odd start 11, main and index writes |
| `cross_page_two_batches` | Token starts 251 and 259, compressed positions 125–132, carry and both K inputs |
| `key_midpoints` | Direct normalized input, exact RoPE, FP4 ties and adjacent BF16 values |
| `scan_top512` | Start 1059, 120 local Q and weight views, every live score and the ordered Top-512 |
| `delayed_index_writer` | Start 251, with the eighth local K writer delayed before publishing its replica. |

The delayed case checks all eight copies of the split codes and scales,
scan scores and selections. As in the [L2 regression](../../../layers/l2_c2_full/spec.md),
K138 reads the split replicas written by K132.

In a double batch, K61 directly populates two separate K prefixes and forms the real
second carry from the first projection. The two prefixes never share writable bytes.
The two batches update disjoint cache rows.

The three page maps are independent. Let `R` be 640 for `scan_top512`
and 384 otherwise. All history and untouched slots compare exactly.
By default Scan uses owners 0–7 on the Device. The other cases use owners
2, 5, 18, 26, 44, 65, 89 and 110 across the four regions.

## Owner placement

This standalone caller fixes K inputs at Cores 0–7 on the Device for observation.
The caller may supply a permutation of all 120 physical owners as
`scope_owners`. Each replica and reader uses physical Core
`30 * (owner // 30) + owner % 30`, where `owner = scope_owners[block]`.
The compressor uses 80 interleaved projection sites. Four pool producers share
the eight prefix sites. The remapped regression swaps owners 114 and 115,
0 and 1, and 2 and 34.

The root owns 24 writable replica tensors. When all eight replica sites
match the K132 Cores, K132 writes the local replicas in place. Otherwise
K62 broadcasts the records and writes all eight replicas. Scan reads the
Post outputs and the split cache rows covered by the final score tile.
A physical gap between nonconsecutive pages can cause a conservative
TensorMap overlap. The graph check verifies the exact overlapping spans.

## Outputs

| Output | Shape per owner | Dtype |
| ------ | --------------- | ----- |
| `compressed_pool` | `[R,320]` | u8 |
| `split_k`, `split_s` | `[R,64]`, `[R,4]` | u8 |
| `combined_k` | `[R/8,544]` | u8 |
| `k_input_<batch>` | `[128,64]` on each of eight ranks | BF16 |
| `records_<batch>` | `[4,68]` on the result owner | u8 |
| `key_rope_<batch>` | `[4,128]` for midpoints | BF16 |
| `scan_q`, `scan_weights` | `[1,2176]`, `[1,32]` on all 120 owners | u8, BF16 |
| `selected_positions` | Count plus 512 ordered indices on each of eight roots | int32 |
| `scan_scores` | Live positions in each of 15 stripes per token | BF16 |

## Distributed publication

K62 uses 120 Blocks and Group 4. The record owner broadcasts to the
eight replica owners in physical order. The source may also own a replica.
Each writer stores two runs of split codes, split scales and packed
codes and scales. The final group synchronization completes those stores.

Each Block binds 12 U8 views and two scalar controls. All ranks consume
the 12-byte role header in disjoint pieces. Active ranks read the
broadcast table and use a local payload buffer. The source reads the
K records and receivers update their notification state. Each writer
binds eight outputs derived from the actual cache roots. The workspace
occupies 1,152 bytes per Core.
