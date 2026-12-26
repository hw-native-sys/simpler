# C2 cache writeback

One grouped root composes the Compressor, K and the original latest-record probe.
The Compressor writes four main-cache rows and supplies eight BF16 K64 shards directly in
the K input allocations. Each shard has four valid rows and an initialized 124-row zero tail. K 132 uses eight Cores on child 0 and one record owner.
Fused K keeps the rotation angles in FP32 and selects the smaller
magnitude at E2M1 midpoints. The scan uses the same fused Q and K
formats as [C2 Full](../layers/l2_c2_full/tensor-shapes.md).

| Case | Check |
| ---- | ----- |
| `single_page` | Odd start 11, main and index writes |
| `cross_page_two_batches` | Token starts 251 and 259, compressed positions 125–132, carry and both K inputs |
| `key_midpoints` | Direct normalized input, exact RoPE, FP4 ties and adjacent BF16 values |
| `scan_top512` | Start 1059, 120 local Q and weight views, every live score and the ordered Top-512 |
| `delayed_index_writer` | Start 251, with the eighth local K writer delayed before publishing its replica. |

The delayed case checks all eight copies of the split codes and scales,
the latest-record probe, scan scores and selections. K62 probes the
completed writes before K138. The [L2 regression](../layers/l2_c2_full/tensor-shapes.md)
checks the direct K132 to K138 dependency without the probe.

In a double batch, K61 directly populates two separate K prefixes and forms the real
second carry from the first projection. The two prefixes never share writable bytes.
Each K publication completes before the 120-member gather reads the
latest record on logical block 114. That read completes before the next
batch writes the shared index pages.

The three page maps are independent. Let `R` be 640 for `scan_top512`
and 384 otherwise. All history and untouched slots compare exactly.
By default Scan uses owners 0–7 on child 0. The other cases use owners
2, 5, 18, 26, 44, 65, 89 and 110 across the four Devices.

## Owner placement

This standalone caller fixes K inputs at Cores 0–7 on child 0 for observation.
The caller may supply a permutation of all 120 physical owners as
`scope_owners`. Index replicas and every reader use the Device child
and Core given by `divmod(scope_owners[block], 30)`. With Scan, the
permutation must preserve each Device boundary. The Compressor orders its 80
physical owners into 80 dense slots, distributed round-robin over four
Devices. Four pool producers share the eight prefix sites on child 0. K preserves the first eight logical shards and runs its local
SUM on child 0. Each source binding retains the actual producer address.

The remapped `single_page` regression swaps owners 114 and 115, 0 and 1,
and 2 and 34. The latest record lands on child 3, Core 25. Five replicas
receive K records from another Device through AllToAllV. The test checks each replica, the
actual K64 inputs, the probe's live source ranges and the full reference.
The distributed path calls the shared K record writer inside K62. It delivers each
68-byte source once per receiver to the two local formats and drains before the probe.
When the eight replica sites match the K132 Cores, each K132 writer binds the
replica at its physical Core, even if the logical order differs. K62 only probes
them. If a replica lies outside those Cores, K62 writes all eight replicas and
synchronizes before probing. Each probe observes eight ordered groups of four
spans with widths 64, 4, 64 and 4 bytes. The optional Scan waits for both the
probe and the Q and Weight projections in the same invocation.

K62 uses two rank-local AllToAllV plans. The first delivers any records needed
by remote writers. The second sends 32 cache fragments to the probe's 1,088-byte
result. The placement audit checks each source and destination SRAM offset,
fragment size, receiver counter and expected remote byte count.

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
