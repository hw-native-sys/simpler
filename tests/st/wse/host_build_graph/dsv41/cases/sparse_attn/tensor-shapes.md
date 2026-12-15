# sparse_attn

## Source contract

Source revision: `7ac79f42060231d9b320d50587ae83337497b235`.
Original operator: `models/dsv41/operators/sparse_attn/deploy.py`.
Shared computation: `models/dsv41/common/sparse_attn/{kernel.cpp,sparse_attn_multi.hpp}`.

Eight queries each carry 64 heads of dimension 512. Each query has two 32-head groups,
each group has five KV owners. Logical `(token, half, lane)` maps to physical
`device_ids[token // 2]`, local Core `6 * lane + 3 * (token % 2) + half`.
Each Device uses 20 Cores with four PEs; the selected model has 30 Cores per Device.
Each group root (lane 0) returns BF16 `[32,512]`; reconstructed output is `[16,32,512]`.

| Case | Window | Cache pool | Selected cache | Seed | Comparison |
| ---- | ------ | ---------- | -------------- | ---- | ---------- |
| hybrid640 | 128 FP8 records | 640 FP4 records | 512 positions per query | 42002 | atol .003, rtol .03, zero outliers |
| dense128 | 128 FP8 records | empty | empty | 42001 | atol .003, rtol .03, zero outliers |
| rounding_sink | two visible positions, final query empty | empty | empty | 42001 | exact |

Window rows store 512 E4M3 codes plus 16 BF16 scales (544 bytes).
Compressed rows store 256 packed E2M1 bytes plus 32 BF16 scales (320 bytes).
Host standalone deployment resolves the original page table and slices selected positions;
C1 binds the local `records[128,320]` and single u32 count produced by
[Fetch](../../common/sparse_attn/fetch.cpp). C2 supplies its own Fetch records and
a one-word view at byte offset 4 in its two-word lengths buffer.
Only lanes 1 through 4 consume records and counts. The window lane's
unused Tensor slots have matching dtypes for native Block admission.
The common attention does not gather selections or fetch cache pages on C1's behalf.

## Device storage and arithmetic

Standalone Q is padded BF16 `[128,512]`; the Shared QK reads its first 64 rows.
PE p owns eight real heads at rows `16*p..16*p+7`; the remaining eight rows are zero.
A compact chained Q `[32,512]` is packed with device PTO loads/stores into private Q storage.

Each Core decodes up to 128 KV records to BF16 `[128,512]`, with PE p decoding rows
p, p+4, ... and a native Block barrier publishing them before Shared QK/PV.
Non-online QK preserves eight K64 `TMATMUL` panels followed by `TADD` in source order.
Online QK preserves 32 K16 panels. Both modes retain native Shared operands and matrix instructions.
Statistics gather occurs twice over five ranks; root merge gathers four real head rows per
round and adds ranks 0..4 in order, preserving source BF16 probability/output conversion points.

The private workspace occupies 467840 bytes per participating Core. Query, sink, positions,
window, records and lengths are separately bound ordinary device Tensors. Workspace metadata
contains only static flags, dimensions and source case counts/modes. Input and workspace owners
must remain alive through grouped completion; buffers cannot be reused while attention runs.

Four full-PE Groups (IDs 0..3) on each Device retain logical five-Core rank order.
Merging four PE lane barriers into one 20-member native Group keeps compatible barrier sequences;
root-only arithmetic never skips the next rendezvous. No cross-Device payload transport is required.

## Entry selection and precision

The standalone program binds child ID 1. Chained calls bind ID 134.
One native object contains both template instantiations. Binding metadata selects
online softmax for standalone sparse attention, C1 reindex, C1 reuse and all
three C1 layers.
SWA and C2 use the regular softmax path. The standalone final check assembles
all 16 roots into `[8,64,512]` and compares against an independent CPU online
softmax, including an exact check for `rounding_sink`.
