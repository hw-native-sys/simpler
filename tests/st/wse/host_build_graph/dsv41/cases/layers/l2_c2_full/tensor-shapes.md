# l2_c2_full

The default Gate score producers store `selected` and `weights` for token `r`
on child `r % 4`, Core `r // 4`. Slot outputs use the expert placement.

See [the Simpler case](application.py) and [its CPU reference](golden.py).

The full die has four Devices, each with 30 Cores and four PEs. Logical
geometry owner `o` is Device child `o // 30`, Core `o % 30`; physical
Device IDs come from the selected ordered Device list. Dense weight and
compressor ranks use child `r % 4`, Core `r // 4`, with actual common
Tensor transfers at geometry boundaries. Expert placement is the public
balanced expert contract; roots 0, 30, 60, 90 occupy four different Devices.

| Source terminal | Per-owner shape | Storage | Original logical owners |
| --------------- | --------------- | ------- | ----------------------- |
| window | [256,544] | u8 | all 80 FA owners: columns 0,1,3,4 on all rows/Devices |
| selected | [1,24] | u8 | 0..7 |
| weights | [1,6] | fp32 | 0..7 |
| slot0_result .. slot3_result | [16,5120] | bf16 | roots 0,30,60,90 |
| slot0_count .. slot2_count | [1,8] | u8 | each routed slot's original 24 members |
| slot3_count | [1,8] | u8 | 24,25,54,55,84,85,90..119 |
| slot0_map .. slot2_map | [16,8] | u8 | roots 0,30,60 |
| slot[0..2]_index_[row] | [1,4] | u8 | roots 0,30,60; all 16 capacity rows |
| slot[0..2]_weight_[row] | [1,1] | fp32 | roots 0,30,60; all 16 capacity rows |

Original comparisons stay unchanged: weights, C2 state and route weights
use atol=1e-5, rtol=1e-4, max_nrms=0.008; expert results use atol=0.002,
rtol=0.016, max_nrms=0.008; every other field, including selected IDs,
uses exact equality. Owner axes remain ordered. Complete dimensions and
padding come from the original golden rather than reduced diagnostic cases.

| Additional L2 terminal | Per-owner shape | Storage | Source owner |
| ---------------------- | --------------- | ------- | ------------ |
| split_k | [128,64] | u8 | 0..7, first selected Device, Core0..7 |
| split_s | [128,4] | u8 | 0..7, first selected Device, Core0..7 |
| combined_k | [16,544] | u8 | 0..7, first selected Device, Core0..7 |
| compressed_pool | [256,320] | u8 | one shared home-GM payload |
| selected_positions | [1,2052] | u8 | 0,3,30,33,60,63,90,93 |
| compressed_pages | [1,8] | u8 | 0 |
| combined_pages | [1,4] | u8 | 0 |
| c2_state | [2,64] | fp32 | K64 ranks 0..7, balanced dense placement |

The table shows the default short history. For split and combined page
table lengths `s` and `c`, the first three shapes become `[128*s,64]`,
`[128*s,4]` and `[16*c,544]`. A pool with `p` physical rows and `h` entries
in the logical main page table uses `[p,320]`, `[1,4*h]` and `[1,4*c]`
for the pool, compressed pages and combined pages respectively. Repeated
page IDs still occupy every original table position. The 323 fixed owners
occupy 11819008 B. The remaining 27 owners contribute
`8*(128*s*68 + 16*c*544) + 320*p + 4*(h+c)` B. The default total is
12040204 B. Each invocation checks every original shape independently.

## Layer graph and placement

The layer uses the Flash checkpoint RMSNorm epsilon of `1e-20`.
Standalone QA normalization retains its operator default of `1e-6`.

The C2 Q path keeps compact FP32 `[8,32,128]` in SRAM, rotates the
two halves of the last 64 channels and rounds E2M1 ties away from zero.
The C2 K path keeps FP32 rotation angles and selects the lower magnitude at E2M1 midpoints
(`rope-mxfp4-fused-k-v1`). Any nonempty history must use the same
`index_cache_basis`. `cross_page_top512` starts at `index_start=1023`
(511 history rows) and writes rows 511..514 across two physical pages.

The [program](../../../layers/l2_c2_full/program.py) plans one SRAM batch.
The [root](../../../layers/l2_c2_full/kernels/orchestration/orchestration.cpp)
uses 121 Tensor arguments per child. Slots 0 through 29 hold the local
SRAM windows in Core order. Slots 30 through 119 hold the other children's
read-only windows in child and Core order. Slot 120 binds this child's
U8 [p,320] home view of the GM pool. Only child zero writes the four
scheduled rows. Generated stage descriptors preserve the original data
types, strides, physical offsets and access directions.

The default layer has 85 Tasks and 1640 Blocks across four Devices.
MLA accounts for 40 Tasks and 736 Blocks. K61 reads each of the 80 local
normalized X shards and writes the four compressed pool rows, the eight
state outputs and eight BF16 [4,64] K input prefixes. K132 reads each
prefix with its own static zero tail, starting at logical cache position
`index_start // 2`. It updates 4352 B in 128 ordered targets across
eight split and combined replicas. K132 uses the fused K quantization
basis described above for both the incoming history and the new rows.

Weights (K131) consumes the same 80 normalized inputs and produces one
BF16 [8,32] matrix. Each of 64 K130 projection Blocks uses the local
K226 replica with U8 [8,1280] codes and U8 [8,40] scales. K130 postprocessing
combines 256-byte FP32 half-heads in logical order at the active stripe sites.
Each consumer reads its U8 [1,2176] record and one BF16 [1,32] weight row
locally. Empty stripes have no projected payload. The count of active
postprocessing Blocks depends on the actual visible rows.

## Scan and paged attention

One grouped invocation covers all four Devices. Each Device runs 30
four-PE Scan Blocks followed by 20 four-PE attention Blocks. K138 takes
the actual K and Post dependencies. K134 requires both the K138 TaskId
and the completed Query and Window deliveries. Its single Group 2 round
publishes the sixteen BF16 outputs before WO reads them.
WO through FFN accounts for 20 Tasks and 464 Blocks.

K138 enters Group 4 on all 480 PEs before the first remote index read.
Child 0 depends on K132. Other Devices can enter the barrier earlier.
The delayed-writer regression holds Core 7 after K132 shares the records
from Core 0. Its four PEs rendezvous locally before writing their replica.
The trace must show K132 completing before the first Scan barrier release.
The test also compares all split codes, scales and combined records against
the four source rows at each of the eight physical destinations.

Each child decodes 150 Scan Tensors and three physical row words from
the [Scan contract](../../common/tensor-shapes.md#retrieval-scan-and-selection).
The attention descriptor contains 80 workspace, Query, Window and page
views plus this child's home view. Its nineteen scalars give the child,
Group 2, four Device IDs, twelve FA row words and a role word.
Bits 0–19 select paired Blocks, 20–31 select four reduction lanes and
32–39 select the primary half of each cache segment.

For the original short history, tokens 0–7 have 1, 1, 2, 2, 3, 3, 4 and
4 valid IDs. K138 scores these positions and publishes the actual sorted
IDs at the eight original physical roots. The selection owner can also
read the first segment for attention. K134 reads each selected ID from
the local `selection_fa` header, resolves it through the local page
prefix, reads one 320-byte physical record and writes it to both halves.
Empty segments read no IDs or records. Groups 0 and 1 synchronize the
active pairs on each Device after Scan retires. Group 2 covers all 320 FA
PEs, including empty lanes. Mathematical rank order remains 0 through 4.
See [attention storage](../../sparse_attn/tensor-shapes.md#device-storage-and-arithmetic).

K138 uses the current selection length for every tile in its six radix
passes and compaction. A final partial column has `min(32, n - p)` valid
rows through loads, predicates, indexed atomics and scatters. The rank
step retains its own full cells and original ID sentinels. Scratch keeps
its existing physical capacity and alignment. Each written prefix covers
the union of the valid lengths of the stages sharing that field.

The [layer owner](../../../layers/l2_c2_full/kernels/orchestration/publication.py)
retains the dynamic frames through WO and final observation. Static
initialization and the four new cache rows have separate write permissions.
Only a successful wait on the actual producing invocation establishes a
published version. Replays require continuous ownership of the original
Q, W, K, scales, Window, Query and static edge storage.

Before either terminal collection or export reads a byte, validate all
118 fields and 350 owners against their actual producer allocations,
authorized window views, physical addresses and completed generation.
Export runs the original comparisons, verifies a private archive and
binds the acceptance to the actual layer completion. A single
directory rename publishes the complete archive. A rejected export leaves
the final destination unused and grants no new handoff.
The [L2 and L3 pair](../../../multilayers/l2_l3/program.py) prepares the
L3 reader against L2's planned Scan and cache in the same SRAM binding.
Only the accepted L2 generation can start the second submission.
The separate cross-batch test retains the eight whole selection allocations
(342016 B), the four original 8 B page tables and the shared 81920 B pool
through the last L3 paged-attention read. Cooperating writers check all home aliases
and the physical byte ranges of retained SRAM. Direct external writes
outside the application's exclusive Worker protocol are unsupported.

A rejected public deployment releases its own registrations and frames
after confirmed retirement. A retry within a live caller keeps that
caller's completed inputs. If cancellation or cleanup is unconfirmed,
preserve the original error and all referenced resources until the Worker
is closed. An exception from unregister leaves that specific registration
with the Worker for teardown. Continue releasing confirmed resources and
keep the first error. Reusing the Worker requires confirmed retirement.

## Public execution and SRAM allocations

The default L2 test records `l2-scope.json` beside `measurement.json`.
The same check covers the resident producer, replay, changed input and
fresh runs. Each entry in `covered` indexes a half-open range of successful
events in the original measurement. The public call starts after the
rejected preparation prefix and ends when `deploy_checked` returns.
Every success must belong to one identified action in order.

- `failed_prefix` contains the two transfers before the injected failure.
  The failed attempt remains in the original measurement.
- `layer` covers the complete initialization, the four-child grouped call,
  its parent submission and the wait on that Run. The SRAM copy count
  follows the actual initializers. The GM pool is uploaded once.
- `writer_control` covers the successful disjoint cache writes preceding
  replay. The checker matches five fields per replica to their payloads,
  original window identities, offsets and eight physical destinations.
- `replay` starts after the first Run completes and waits only on its own Run.
  The replay issues no uploads. The test counts the unrelated resident
  control and the successor separately. K104 executes inside L14.

The inventory distinguishes prior allocations, their retirement and each
new allocation made during the public call. All 120 sites have a separate
count and reserved byte total. Each new identity must remain live and
match both a declared static or runtime range and a concrete submitted
field, including fields reached through nested MLA arguments. An entire
root window cannot establish such a role. The checker rounds the declared
end to the allocator's 128 B unit. Scan additionally reserves the full
Scratch capacity and 384 B for 512 B placement. The last counter occupies
four bytes in its final 512 B block. These checks reject an extra
reservation or an unused trailing unit without fixing the layer's total
number of uploads.

## Run identity and input replacement

The cross-batch lease test saves the unrelated native Run ID as soon as submission
returns and waits on that exact handle. It compares the saved ID with the
measured L2 submission on the same Worker. In `resident/resident.json`,
`negative_control_run` is the numeric ID. The existing `source_run_id`
identifies the accepted export by UUID.

The changed-X test keeps the original FP32 [8,4,5120] input. Logical rank
`r` takes columns `64*r` through `64*r+63` for every token and stream. Its
BF16 [8,4,64] shard occupies 4096 B at the start of the HC allocation on
child `r % 4`. The HC Core list at index `r // 4` selects the physical Core.
The test resolves both the HC field and the enclosing root window, then
checks the exact bytes of the measured Host transfer against the independent
BF16 conversion. It adds no Device readback.

`changed_input/x-shards.json` records the Worker, batch and actual Run for
each phase. In `first`, `changed` and `fresh`, each of 80 ordered entries
includes the logical column, physical Device and Core, allocation identity,
window base, offset, absolute address and both byte digests. `host_sha256`
covers the FP32 shard in row order. `sha256` covers the uploaded BF16 bytes.
`event` indexes the phase's original `measurement.json` events, including
any earlier failed preparation prefix. Transfer counts in this file cover X
only. The original measurement files still describe the entire layer.

- `replay` keeps the first batch and all 80 allocations and addresses. A
  new Run consumes those inputs with zero Host uploads.
- `changed` replaces X with `BF16(x * 0.875 + 0.0625)` on the same Worker.
  Every shard gets a new allocation identity and new bytes at its original
  address.
- `fresh` uses another Worker. The checker resolves its addresses separately
  and compares all 80 logical shards with the changed input. A numeric
  address alone cannot establish sharing across Workers.

## L14 `with_engram`

The `with_engram` case selects L14. [Engram](../../engram/tensor-shapes.md)
runs K104 on the same 80 dense HC owners as K201. Its 4 Tasks and
80 Blocks are part of the layer's only Run. All four Devices have an
explicit K104 to K201 dependency. Each K104 Block writes the actual HC
residual slot in the enclosing layer batch. The BF16 `engram_y` view has shape
`[80,8,256]`. HC QA and HC FFN both consume the same local residual
addresses. The original floating check applies per owner with atol 0.002,
rtol 0.016 and max_nrms 0.008. The original `l2_c2_full` case has no Engram
input or output.

The C2 manifest checks the case, layer number, logical owners and complete
output set against the source itinerary and its route capacity. L3 accepts
only L2 from `l2_c2_full`, including when L14 uses the same cache geometry.
The cross-page case verifies its own archive locally and cannot issue a
resident L3 handoff or overwrite the baseline export.

## C2 Full and Reuse migration notes

This port combines wse-kernel-lib #145 (`b86aeffa`) and #146 (`a0b71023`).
Each operator and layer under `tests/st/wse/host_build_graph/dsv41` has a
`program.py` build entry point. Device kernels live in `kernels/incore`
and orchestration code lives in `kernels/orchestration`.

| Component | Build and runtime behavior |
| --------- | -------------------------- |
| K | The single-core entry point in `operators/k/program.py` takes five input tensors, five read/write tensors and one scalar. The pipeline takes two tensors and eleven scalars. |
| Q and index cache | The Q postprocessing descriptor uses mode 3 for fused Q and preserves modes 0, 1 and 2. `require_index_cache_basis` checks the K cache layout. |
| QA normalization and C2 compression | L2 passes `flash_norm=True` to the MLA front end and compressor to set `DSV41_LAYER_RMS_NORM_EPS` to `1e-20f`. Standalone operators default to `1e-6f`. |
| Index quantization | For exponent 0, `encode_main_group` uses `TANDS` to preserve the sign bit before conversion. For exponent 255, it clears the group with `TEXPANDS` and returns. `TLOAD` and `TSTORE` transfer eight bytes per group. |
| Sparse attention | L3 and C2 Reuse FA set `c2_reuse_mla=True` to enable `DSV41_C2_REUSE_MLA` without changing the kernel signature. |
| FFN | L2 and L3 use the standard projection; routed FP4 weights use `TMATMUL_MX_ACC`, shared FP8 weights use panel sums, and Gate/Up round to BF16 before SwiGLU. |

### Reference computation and replay

In `cases/common/golden`, `evaluate_recipes` calls `hc_pre`, `recipes_rms_norm`
and `hc_post` and retains `post_z` and `ffn_coeff`. L3 uses these values in
`layer_reference` to compute expert outputs. WSE compensates WO-A panel sums before
BF16 rounding. Both CPU references use the dense Recipes output projection.
In `cases/layers/c1_recipes.py`, `execute` forwards the attention type and FFN
normalization parameters. `index_replay` and `reuse_mla` share the A5 mixed-quant
sparse MLA invocation and `index_retrieval` provides the CPU reference.

The changed-X rebind case sets `owner_front=True`. K201 sums the squares of
two 32-lane halves per Core, then adds the 80 FP32 subtotals in rank order.
K1 accumulates the 80 FP32 K64 contributions in the same order. Either
reduction can move a result across a BF16 midpoint before MX32 quantization.
The CPU reference computes both from the original operands. The test checks
all 80 Norm shards [8,64] and QA replicas [8,1280] exactly on both the
rebound and fresh Workers. The final layer checks retain their tolerances.

A5 Full sets `a5_mhc=True` to model FP32 accumulation rounding in K16 blocks.
With the FP64 reference, all four expert outputs exceeded tolerance in
`cross_page_top512`, including 960 of 81920 elements in `slot0_result`.
This setting is independent of the MLA mode. WSE and L3 retain the FP64 reference.
