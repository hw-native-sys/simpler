# L2 C2 Full

[Host program](program.py) · [Entry](kernels/orchestration/orchestration.cpp) · [Graph](kernels/orchestration/orchestration.h) · [Inputs](../../cases/layers/l2_c2_full/inputs.py) · [Reference](../../cases/layers/l2_c2_full/golden.py)

One direct L2 Worker runs one graph on one Device. Each of four Regions
uses 30 Cores by default. Logical owner `o` maps to Core
`30 * (o // 30) + o % 30`. An explicit placement indexes physical Cores
by logical owner. Dense ranks use Region `r % 4` and local Core `r // 4`.
Gate stores the token outputs in rank order. Expert roots are logical
owners 0, 30, 60 and 90.

| Source terminal | Per-owner shape | Storage | Original logical owners |
| --------------- | --------------- | ------- | ----------------------- |
| window | [256,544] | u8 | all 80 FA owners: columns 0,1,3,4 on all rows/Regions |
| selected | [1,24] | u8 | 0..7 |
| weights | [1,6] | fp32 | 0..7 |
| slot0_result .. slot3_result | [16,5120] | bf16 | roots 0,30,60,90 |
| slot0_count .. slot2_count | [1,8] | u8 | each routed slot's original 24 members |
| slot3_count | [1,8] | u8 | 24,25,54,55,84,85,90..119 |
| slot0_map .. slot2_map | [16,8] | u8 | roots 0,30,60 |
| slot[0..2]_index_[row] | [1,4] | u8 | roots 0,30,60 for all 16 capacity rows |
| slot[0..2]_weight_[row] | [1,1] | fp32 | roots 0,30,60 for all 16 capacity rows |

Weights, C2 state and route weights
use atol=1e-5, rtol=1e-4, max_nrms=0.008. Expert results use atol=0.002,
rtol=0.016, max_nrms=0.008. Every other field, including selected IDs,
uses exact equality. Owner axes remain ordered. Complete dimensions and
padding follow the full reference tensors.

| Additional L2 terminal | Per-owner shape | Storage | Source owner |
| ---------------------- | --------------- | ------- | ------------ |
| split_k | [128,64] | u8 | 0..7, Core 0..7 |
| split_s | [128,4] | u8 | 0..7, Core 0..7 |
| combined_k | [16,544] | u8 | 0..7, Core 0..7 |
| compressed_pool | [256,320] | u8 | one shared home-GM payload |
| selected_positions | [1,2052] | u8 | 0,3,30,33,60,63,90,93 |
| compressed_pages | [1,8] | u8 | 0 |
| combined_pages | [1,4] | u8 | 0 |
| c2_state | [2,64] | fp32 | K61 state ranks 0..7 on Cores 0,30,60,90,1,31,61,91 |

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

K130 builds with `fused_q=True`. The C2 Q path keeps compact FP32 `[8,32,128]` in SRAM, rotates the
two halves of the last 64 channels and rounds E2M1 ties away from zero.
The C2 K path keeps FP32 rotation angles and selects the lower magnitude at E2M1 midpoints
(`rope-mxfp4-fused-k-v1`). Any nonempty history must use the same
`index_cache_basis`. `cross_page_top512` starts at `index_start=1023`
(511 history rows) and writes rows 511..514 across two physical pages.

`build_full` and `deploy_full` use one field-level entry. The supplied Worker
retains ownership of the Device. No nested stage launches a second Run.
The short entry has 2157 tensors and the 128K entry has 2622. All variants use
zero scalars. At start 1023 the index uses all 120 owners while the odd
cache start retains the carry field, for 2623 tensors. The pinned short
variant swaps owner 0 and owner 113 of Scan, FA and Gate. It adds one W
row and two remote Scan page slices, for 2160 tensors. Core 0 keeps its cache server,
MLA and local expert responsibilities alongside idle Scan owner 113. Only this pinned variant binds
slots 1425–1520 as U8[2048]. K26 has a sender on Core 113 with a byte
operand in slot 2. The main roles read the original 8×32×2 FP32 rotation
values from that same byte layout. All other standalone variants keep
the FP32 rotation tensor.

With this placement K216 and K221 still publish on Core 0. K134 appends
Core 0 as a sender to the 80 FA blocks. The first receiver runs on Core
113. Every placement uses byte-addressed compact and local Query
records. The metadata and mask byte encodings apply to the short remap.

| Entry slots | Field | Remapped storage | Encoding and alignment |
| ----------- | ----- | ---------------- | ---------------------- |
| 200–279 | compact | U8[32768] | BF16[32,512], 64 bytes |
| 1880–1959 | fa_meta | U8[64] | UINT64[8], 8 bytes |
| 1960–2039 | fa_mask | U8[512] | FP32[128], 4 bytes |

Core 0 sends the compact query in one 32768-byte transfer. Core 113
expands it locally before sending four 8192-byte pieces to each of the
other lanes. Slot 2040 holds the original 128 signed positions in 512
bytes. The first window uses rows 0 and 1 in order, so the sender reads
1088 bytes. After rebinding, the prefix is −1, 1, 1. The sender reads
only row 1 at offset 544 for 544 bytes. The two occurrences use the same
received row. Both requests have 2160 tensors and no scalars.

The short L14 variant appends 104 Engram inputs and runs
K104 before K201. It binds the 4096-byte residual to the beginning of
HCQA.work and restricts K201's writable region to the remaining bytes.

| Slots | Ordered roots |
| ----- | ------------- |
| 0–79 | Window replicas |
| 80–199 | One private workspace on each active Core |
| 200–359 | Compact queries and slot numbers |
| 360 | The writable compressed pool in GM |
| 361–800 | K221 masks, HCQA.work, QA packets, Query, KV, Window shards, Hidden and QR |
| 801–1264 | WO pack, local, reduce, attention, HC post, FFN activations and coefficients |
| 1265–1520 | Residual, pre-mix and rotation |
| 1521–1640 | One read-only ModelWeights allocation on each active Core |
| 1641–1770 | Gate requests, external inputs, selection, dispatch and expert outputs |
| 1771 onward | Indexer, C2, K, cache replicas, FA and Scan |

Each of the 120 model and workspace columns starts on its actual Core.
Segments follow MLA, compression and K, Indexer, Scan, FA, WO and HC,
Gate and FFN, then optional Engram. Each nonempty segment begins at
a 128-byte boundary. The root ends at the last byte of its final segment.
The entry decodes one bounded view per stage. Model data remains read-only.

Scan and FA page slices and split pages use byte storage with U32 page
numbers. Window positions, eight selection roots and 80 distinct receiver
headers retain the signed I32 encoding. Each header is 2052 bytes with
count first. Short binds these as INOUT and protects the unused −1 suffix.
128K binds them as OUTPUT_EXISTING. Combined and main page tables use U32.

In the standalone LocalExperts configurations the graph has 22 Tasks.
Short uses 1776 Blocks and 128K uses 1832. The second K130 Task
uses 64 or 120 Blocks respectively. K201 feeds Hidden, K61, K131 and
the HC projection independently. K226 supplies Query and QB. K216
gathers local Query. Post consumes QB and weights. Window replication depends on
the private Window update. K132 consumes K61, independently of Post.

K61 reads each of the 80 local
normalized X shards and writes the four compressed pool rows, the eight
state outputs and eight BF16 [4,64] K input prefixes in U8[16384] records. K132 reads each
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

K138 waits for K132 and Post. K134 consumes selection, Query and
Window. The default Scan has 120 Blocks and FA has 80. The 16 FA
roots feed WO in token and half order, then HC, Gate and FFN.
K26 only uses local packet groups if all 16 sources are in the pack
placement and no remote rotation is needed. Standalone execution ends at K244. In the parent graph, K136 consumes
the local expert results and publishes the next activation. The three
1024-byte sends from the packed-row owner Core to the K136 receiver Core
retain slot order 0, 1, 2.

The delayed-writer regression holds Core 7 after K132 shares the records
from Core 0. Its four PEs rendezvous locally before writing their replica.
The trace must show K132 completing before the first Scan barrier release.
The test also compares all split codes, scales and combined records against
the four source rows at each of the eight physical destinations.

For the original short history, tokens 0–7 have 1, 1, 2, 2, 3, 3, 4 and
4 valid IDs. K138 scores these positions and publishes the actual sorted
IDs at the eight original physical roots. The selection owner can also
read the first segment for attention. K134 reads each selected ID from
the local `C2.fa` header, resolves it through the local page
prefix, reads one 320-byte physical record and writes it to both halves.

At 128K the start is 131064, with 65532 history rows and four
updates. Token `t` sees `(131065 + t) // 2` rows. Every root supplies
512 distinct visible IDs. Each window contains the last 128 positions
modulo 256.

## Publication and replay

The [layer owner](program.py)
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
The [L2 and L3 pair](../../multilayers/l2_l3/program.py) prepares the
L3 reader against L2's planned Scan and cache in the same SRAM binding.
Only the accepted L2 generation can start the second submission.
The common Host holds the pool, page mapping, eight roots and 80 headers through
the final L3 reader. Each root covers ten local FA headers. Passing
a valid generation does not establish rejection of a substituted
local header. The cross-batch test checks overlapping writes and
expired bindings.

`activate` returns a FullSession with one registration for repeated invocations on fixed
operands. Only the last unexported successful invocation can be
replayed. Both writers must be renewed before the next launch.
Changing inputs or placement requires a fresh binding. Unconfirmed
retirement quarantines the Worker and prevents publication.
