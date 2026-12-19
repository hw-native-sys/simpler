# sparse_attn

## Source contract

Source revision: `7ac79f42060231d9b320d50587ae83337497b235`.
Original operator: `models/dsv41/operators/sparse_attn/deploy.py`.
Shared computation: `models/dsv41/common/sparse_attn/{kernel.cpp,sparse_attn_multi.hpp}`.

Eight queries each carry 64 heads of dimension 512. Each query has two 32-head groups,
each group has five KV owners. By default, logical `(token, half, lane)` maps to physical
`device_ids[token // 2]`, local Core `6 * lane + 3 * (token % 2) + half`.
An optional `scope_owners` permutation remaps those Cores within each Device.
Each Device uses 20 Cores with four PEs; the selected model has 30 Cores per Device.
Each group root (lane 0) returns BF16 `[32,512]`; reconstructed output is `[16,32,512]`.

| Case | Window | Cache pool | Selected cache | Seed | Comparison |
| ---- | ------ | ---------- | -------------- | ---- | ---------- |
| hybrid640 | 128 FP8 records | 640 FP4 records | 512 positions per query | 42002 | atol .003, rtol .03, zero outliers |
| dense128 | 128 FP8 records | empty | empty | 42001 | atol .003, rtol .03, zero outliers |
| rounding_sink | two visible positions, final query empty | empty | empty | 42001 | exact |

Window rows store 512 E4M3 codes plus 16 BF16 scales (544 bytes).
Compressed rows store 256 packed E2M1 bytes plus 32 BF16 scales (320 bytes).
Standalone attention resolves page indices on the host. The C1 paths and
`c2_reuse_fa` use [Fetch](../../common/sparse_attn/fetch.cpp) to supply
lanes 1–4 with local `U8[128,320]` records and one `U32` count each.
In `l2_c2_full`, attention reads the paged cache directly.

## Device storage and arithmetic

Standalone Q is padded BF16 `[128,512]`; the Shared QK reads its first 64 rows.
PE p owns eight real heads at rows `16*p..16*p+7`; the remaining eight rows are zero.
A compact chained Q `[32,512]` is packed with device PTO loads/stores into private Q storage.

Each Core decodes up to 128 KV records to BF16 `[128,512]`, with PE p decoding rows
p, p+4, ... and a native Block barrier publishing them before QK and PV.
Window QK uses Shared `TMATMUL` and accumulates 32 K16 panels with `TADD`
in order. For compressed keys each PE caches its eight queries as FP32
panels. It multiplies the BF16 operands in FP32, sums each group of 16
products in FP64, rounds the group once to FP32 and sums the 32 panel
results in order. PV uses Local `TMATMUL` for both layouts.

The private workspace occupies 467840 bytes per participating Core. Query, sink, positions,
window, records and lengths are separately bound ordinary device Tensors. Workspace metadata
contains binding flags, dimensions, record counts and the KV layout. Input and workspace owners
must remain alive through grouped completion; buffers cannot be reused while attention runs.

Four full-PE Groups (IDs 0..3) on each Device retain logical five-Core rank order.
Merging four PE lane barriers into one 20-member native Group keeps compatible barrier sequences;
root-only arithmetic never skips the next rendezvous. No cross-Device payload transport is required.

## Entry selection and precision

The standalone program binds child ID 1. Chained calls bind ID 134.
Both entries use online softmax. For each head, rank i takes the maximum
of the sink and the scores on ranks 0 through i. It rounds the exponentials
relative to that peak to BF16 before PV. The denominator uses the FP32
exponentials of valid positions. Each rank sums eight interleaved columns,
combines them in a balanced tree and adds the remaining values in order.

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
