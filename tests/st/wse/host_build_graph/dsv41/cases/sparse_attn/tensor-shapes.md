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

Each Core decodes up to 128 KV records to BF16 `[128,512]`, with PE p decoding rows
p, p+4, ... and a native Block barrier publishing them before QK and PV.
Window QK uses Shared `TMATMUL` and accumulates 32 K16 panels with `TADD`
in order. PV uses Local `TMATMUL` for both layouts.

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

The common arithmetic workspace occupies 328384 bytes through the end
of decoded KV. The output owner needs another 32768 bytes for gathered
numerators and 32768 bytes for BF16 output at byte 361152. Its workspace
therefore ends at byte 393920. Each role appends a 128-byte sink and,
where the valid positions are static, a 512-byte FP32 mask. Window lanes
also retain visibility and any remote row list. Active primaries have
two 40-byte Endpoints. Reuse inputs append the actual record capacity
and a four-byte count where the selection length is dynamic. L2 temporary
records and remote IDs occupy disjoint slices of the partial-output area
before PV. A Block join after decoding protects the subsequent reuse.
Keep input and workspace ownership until every consumer completes.

One Group spans all four PEs on the 20 participating Cores per Device.
The local five-Core peer tables preserve each cohort's logical rank order.
All members execute the same barriers, including ranks without root-only arithmetic.
The reduction stays within each Device. A completed selection root can reside on another Device.

## Entry selection and precision

The standalone and MLA entries launch kernel 134 with preinitialized SRAM controls.
Paged inputs use the same kernel after decoding the four local fields and the shared home view.
The kernel uses online softmax. For each head, rank i takes the maximum
of the sink and the scores on ranks 0 through i. It rounds the exponentials
relative to that peak to BF16 before PV. The denominator uses the FP32
exponentials of valid positions. Each rank sums eight interleaved columns,
combines them in a balanced tree and adds the remaining values in order.
A dense prefix uses eight-column fragments of the exponential tile directly.
For 128 keys, only the eight column sums per real head (256 bytes per PE)
leave the tile for the final tree. If the mask has interior gaps, all heads
share one ordered list of live indices. PV always reads the original tile.

The five ranks gather maxima and masses separately. The running denominator
starts at one for the sink and the numerator starts at zero. Before adding
each rank's contribution, multiply both running values by the exponential
of the previous peak minus the current peak. The kernel reuses the consumed
mass slots to publish these factors to the root. The root gathers four
head rows at a time and divides once after merging ranks 0 through 4.

[SWA](../swa/tensor-shapes.md) and dense attention split the 128 window
slots across five ranks before masking padding. With compressed KV, rank 0
owns the window and ranks 1–4 each own up to 128 selected records.

The standalone check assembles all 16 roots into `[8,64,512]` and compares
against an independent CPU online softmax. `rounding_sink` must match exactly.
