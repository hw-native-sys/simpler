# C2 cache writeback

The Compressor writes four main-cache rows and exposes eight resident
BF16 K64 shards. Each shard has four valid rows in an eight-row allocation.
Gather 120 reads 512 bytes per shard and leaves the remaining 124 rows of
each K input zero. K 132 uses eight Cores on child 0 and one record owner.
The default path quantizes BF16 RoPE directly using E2M1 nearest-even.

| Case | Check |
| ---- | ----- |
| `single_page` | Odd start 11, main and index writes |
| `cross_page_two_batches` | Token starts 251 and 259, compressed positions 125–132, carry and both K inputs |
| `key_midpoints` | Direct normalized input, exact RoPE, FP4 ties and adjacent BF16 values |
| `scan_top512` | Start 1059, 120 local Q and weight views, every live score and the ordered Top-512 |
| `delayed_index_writer` | Q and weights precede K on child 0, Cores 8–15. Rank 3 on Core 11 delays publication to cache Cores 0–7. Scan depends on the completed writeback in the same Run. |

The delayed case checks the actual record and replica endpoints, all split
codes and scales, and the resulting scan scores and selections. Synchronization
capture checks the last writeback return against the first Retrieval launch.
The [L2 regression](../layers/l2_c2_full/tensor-shapes.md) separately exercises
the host wait between Runs.

The double batch retains a separate first-batch latent. The two-batch
Compressor writes both main-cache updates and provides the final latent.
Each K publication completes before the 120-member gather reads the
latest record on logical block 114. That read completes before the next
batch writes the shared index pages.

The three page maps are independent. Let `R` be 640 for `scan_top512`
and 384 otherwise. All history and untouched slots compare exactly.
By default Scan uses owners 0–7 on child 0. The other cases use owners
2, 5, 18, 26, 44, 65, 89 and 110 across the four Devices.

## Owner placement

The caller may supply a permutation of all 120 physical owners as
`scope_owners`. Index replicas and every reader use the Device child
and Core given by `divmod(scope_owners[block], 30)`. The 15 stripes of
a Scan token must stay on one Device. The Compressor orders its 80
physical owners into 80 dense slots, distributed round-robin over four
Devices. K preserves the first eight logical shards and runs its local
SUM on child 0. Each source binding retains the actual producer address.

The remapped `single_page` regression swaps owners 114 and 115, 0 and 1,
and 2 and 34. The latest record lands on child 3, Core 25. Five replicas
receive K records through shared GM. The test checks each replica, the
K64 gather, the probe's live source ranges and the full reference.

## Outputs

| Output | Shape per owner | Dtype |
| ------ | --------------- | ----- |
| `compressed_pool` | `[R,320]` | u8 |
| `split_k`, `split_s` | `[R,64]`, `[R,4]` | u8 |
| `combined_k` | `[R/8,544]` | u8 |
| `k_input_<batch>` | `[128,64]` on each of eight ranks | BF16 |
| `records_<batch>` | `[4,68]` on the result owner | u8 |
| `latest_<batch>` | `[16,68]` on the probe | u8 |
| `key_rope_<batch>` | `[4,128]` for midpoints | BF16 |
| `scan_q`, `scan_weights` | `[1,2176]`, `[1,32]` on all 120 owners | u8, BF16 |
| `selected_positions` | Count plus 512 ordered indices on each of eight roots | int32 |
| `scan_scores` | Live positions in each of 15 stripes per token | BF16 |
