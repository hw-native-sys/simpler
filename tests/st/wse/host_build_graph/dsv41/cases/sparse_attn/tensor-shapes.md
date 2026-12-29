# sparse_attn

## Source contract

See the [Simpler deployment](../../operators/sparse_attn/kernels/orchestration/deploy.py) and [shared computation](../../common/sparse_attn/sparse_attn_multi.hpp).

Eight queries each carry 64 heads of dimension 512. Each query has two 32-head groups,
each group has five KV owners. By default, logical `(token, half, lane)` maps to physical
`device_ids[token // 2]`, local Core `6 * lane + 3 * (token % 2) + half`.
An optional `scope_owners` permutation remaps those Cores within each Device.
Each Device uses 20 Cores with four PEs; the selected model has 30 Cores per Device.
Standalone lane 0 returns BF16 `[32,512]` for each group. Reconstructed output is `[16,32,512]`.

| Case | Window | Cache pool | Selected cache | Seed | Comparison |
| ---- | ------ | ---------- | -------------- | ---- | ---------- |
| hybrid640 | 128 FP8 records | 640 FP4 records | 512 positions per query | 42002 | atol .003, rtol .03, zero outliers |
| dense128 | 128 FP8 records | empty | empty | 42001 | atol .003, rtol .03, zero outliers |
| rounding_sink | two visible positions, final query empty | empty | empty | 42001 | exact |

Window rows store 512 E4M3 codes plus 16 BF16 scales (544 bytes).
Compressed rows store 256 packed E2M1 bytes plus 32 BF16 scales (320 bytes).
Host preparation resolves static page indices before H2D. The C1 paths and
`c2_reuse_fa` use [paired readers](../../operators/sparse_attn/kernels/orchestration/reuse.py)
to deliver up to 128 records of 320 bytes to each active compressed lane.
Static window and cache rows are packed in order of first use. Repeated
positions preserve their original order and reference the same row.
In [L2](../layers/l2_c2_full/tensor-shapes.md), one primary per active
segment uses dynamic Scan IDs and the real home-GM pool. An indexed
transfer shares each read with both halves. The paired lanes decode
local records. The physical output owner can hold a cache lane.

## Device storage and arithmetic

The Host packer reads exactly 32 heads per half and packs BF16 `[64,512]` for Shared QK.
PE p owns eight real heads at rows `16*p..16*p+7`; the remaining eight rows are zero.
A compact chained Q `[32,512]` is packed with device PTO loads/stores into private Q storage.

Each Core holds 32 Shared BF16 panels of shape `[128,16]` through QK and PV.
PE p decodes slots `32*p..32*p+31` in selection order. Nonempty indexed
shards load only the available positions into an M32 Tile. For delivered
cache records, `TGPR2T` generates an M32 column of lane numbers, `TCVT`
widens them to INT32 and `TADDS` adds the shard's first row. This path
never reads the positions list. Padding uses the same `-1`
sentinel as masked positions. `TCVT` widens the indices to INT64 before
`TMULS` applies the 544-byte window or 320-byte cache stride.

For remote windows, `exchange::copy_bytes` stages the selected records in
local SRAM. `MGATHER_MASK` reads only valid local codes and scales.
One FP8 group produces two K16 fragments and
one FP4 group produces one. Each PE contributes a Local M32 `[32,16]`
fragment to each panel, including zeros for padding and empty shards.
`TMOV<15>` with a Shared `TileWriter` places the four fragments at offsets
0, 8, 16 and 24 in 128-byte units. Shared reads wait for all four fragments.

Window QK uses Shared `TMATMUL` and accumulates the K16 panels in order
with `TADD`. Compressed QK uses `TMOV` to read 32-row views into Local M32
tiles. Both paths reuse the same Shared panels for PV, where
`transpose_b()` selects the logical `[keys, dims]` orientation and each
PE supplies its own Local probabilities.

For compressed QK, the CPU reference rounds each K16 dot product once to
FP32. The simulator's BF16 `TMATMUL` rounds after each addition within a
panel. That difference can cross a BF16 probability midpoint before PV.
The vector path trades Cube throughput for a broadcast multiply, FP64
conversion and reduction, and conversion back to FP32 per head and panel.
It accumulates the 32 rounded panels in order across up to 32 keys at once.

The M32 reduction returns one key per row. The M16 softmax and PV layout
requires one head per row, so the kernel stages each head's contiguous
scores in SRAM and reloads the head-major tile. A full 128-key lane writes
four 128-byte batches per head, or 32 stores per PE and 8,192 per layer
at Top-512. The last batch stores only its live rows. Batching reduces
the store count while the score payload remains 4 KiB per PE.

The common arithmetic workspace occupies 197312 bytes through the end
of the partial output. The output owner needs another 32768 bytes for gathered
numerators and 32768 bytes for BF16 output at byte 230080. Its workspace
therefore ends at byte 262848. Each role appends a 128-byte sink and,
where the valid positions are static, a 512-byte FP32 mask. Window lanes
also retain visibility and any remote row list. Active primaries have
two 40-byte Endpoints. Reuse inputs append the actual record capacity
and a four-byte count where the selection length is dynamic. L2 reads
selected IDs from the local Scan header and stages decoded KV records in
the partial-output area before PV. Reuse inputs may stage a remote ID
prefix there while retaining the records in their appended range.
Shared reads complete the KV assembly before PV overwrites these slices.
The remapped `hybrid640` test leaves 326 KiB per Core for
the entire frame, including standalone inputs.
Keep input and workspace ownership until every consumer completes.

Each Device reduces four token halves independently. Five Cores with four
PEs each exchange peaks, corrected masses and numerators for one half.
All 20 PEs participate, including lanes with no valid records. The five
peer addresses are in logical rank order even after a physical remap.

K134 binds four native Device-local Groups, one per five-Core head group.
Each executes 19 reduction rounds. After the root writes its output and
the pipeline drains, standalone attention synchronizes the same 20 PEs.
In a composed layer the reductions use logical IDs 8 through 11 on each
Device. All 320 PEs synchronize once to publish the 16 roots to WO.
The standalone L0 SWA layer uses Group 1 for this publication. Paged
C1 and C2 layers and the entire L0–L39 graph use Group 2. Paged cache
delivery pairs use Device-local Groups 0 and 1.

The runtime owns the Group epochs and wakes waiters on member failure.
K134 keeps no counters in Kernel Sync SRAM. A rejected graph can be
corrected and submitted on the same Worker. After a failure during
execution, close the Worker and recreate it before submitting again.
See [Group recovery](../../../../../../../src/wse/docs/groups-and-peer-dma.md#failure-and-recovery)
and the [early exit and admission tests](../../../groups/test_paired_read.py).

## Entry selection and precision

The standalone and MLA entries launch kernel 134 with preinitialized SRAM controls.
Paged inputs use the same kernel after decoding the four local fields and the shared home view.
The kernel uses online softmax. Each logical tile uses the maximum of
the sink and all scores through the end of that tile. It rounds the exponentials
relative to that peak to BF16 before PV. The denominator uses the FP32
exponentials of valid positions. Each rank sums eight interleaved columns,
combines them in a balanced tree and adds the remaining values in order.
A dense prefix uses eight-column fragments of the exponential tile directly.
For 128 keys, only the eight column sums per real head (256 bytes per PE)
leave the tile for the final tree. If the mask has interior gaps, all heads
share one ordered list of live indices. PV always reads the original tile.

The five ranks gather maxima and masses separately. With compressed KV, the running denominator
starts at one for the sink and the numerator starts at zero. Before adding
each rank's contribution, multiply both running values by the exponential
of the previous peak minus the current peak. The kernel reuses the consumed
mass slots to publish these factors to the root. The root gathers four
head rows at a time and divides once after merging ranks 0 through 4.

[SWA](../swa/tensor-shapes.md) and dense attention split one 128-key tile
across five ranks. All ranks use the same peak. The denominator starts at
exp(sink minus peak), so the root adds masses and PV without rescaling.
With compressed KV, rank 0 owns the window and ranks 1–4 each own a
separate tile of up to 128 selected records.

The standalone check assembles all 16 roots into `[8,64,512]` and compares
against an independent CPU online softmax. `rounding_sink` must match exactly.
