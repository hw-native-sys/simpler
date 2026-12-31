# FFN on one Device

## Shared layer tail

The layer selects local expert outputs, pack cores and communication
groups. It allocates model and workspace segments using `tail_plan` in
WO/HC then Gate/expert order. `local_tail_children` selects the matching
kernel variants. `prepare_tail` reserves both sets of fields in the layer
batch. Full binds before allocating the segments. Reuse allocates first.

After FA, the layer passes rotation, residual, coefficients and FA results
to `ffn::orchestrate_tail`. WO reads the FA results and HC reads WO's
attention shards. Gate consumes HC's xffn views and produces the dispatch
records for the local experts. The layer retains ownership through completion
and readback. A layer that publishes an activation supplies its output views
to `orchestrate_combine`. Combine reads Gate selections, packed expert rows,
HC post_z and coefficients, and the remote EP inputs.
The three-layer and backbone entries bind the rows from
`tail_graph_fields` with `bind_graph`. The group callback belongs to
the enclosing entry. For both graphs FFN assigns the HC-to-Gate and
HC-to-Combine results on the HC Core before dividing the remaining WO/HC
workspace. K136 receives the shared expert rows in the receiver's own
33 KiB Combine reservation. These targets require no Host arguments.
Kernel IDs select the compiled WO, Gate and expert
variants before submission.

## Program boundaries

`preset_experts_entry` runs the standard expert projection with preloaded
inputs. Its 440 roots are 120 independent model records, 120 workspaces,
108 Up activation records, 88 records containing the additional Down counts
and four result buffers. The 17 Scalars encode 15 words of physical Core
IDs, the M8-aligned capacity and the dispatch Group ID. Each Up record contains the local codes,
scales and count. Each count record covers only the other Down roles
on its Core.

`resident_experts_entry` consumes the 108 original dispatch records from
a completed Gate call. Its 352 roots contain 120 models, 120 independent
workspaces, 108 read-only Gate records and four result buffers. The last
of 16 Scalars selects the Group. The producer retains all dispatch
allocations until the reader completes. Each expert first uses an eligible
replica on its own Core, then the first eligible replica in the expert group.
For a disjoint slot the first external source sends to a relay, which
forwards covered intervals inside the group. The external sender binds
six disjoint slices of its actual source. All receivers wait for their
byte counters before the internal exchange.

`expert_fields_entry` runs Gate and the standard or compensated experts
in one graph. The local endpoint accepts 450 roots. The first 320 are
120 models, 120 workspaces and 80 Xffn shards. The remaining 130 follow
the C2 order of seven request columns, eight selections, three pairs,
72 routed and 36 shared dispatch buffers, and four expert outputs.
The activation endpoint accepts 1253 roots. The 803 additional tensors
are three selection replicas, 120 local and 120 packed results, and
seven columns of 80 tensors each for post_z, coefficients, remote EP,
x, pre_mix, shared landing and communication workspace. Both signatures
contain zero Scalars.

Layer callers use `expert_plan` for per-Core weight and workspace sizes.
Each combined model holds Gate constants, the applicable Up matrices and
their scales, then Down matrices and scales in slot order. Each workspace
holds disjoint Gate and expert regions. `bind_expert_fields` prepares the
130 public fields for the C2 tail. `orchestrate_experts` consumes the HC
outputs in that graph. The expert blocks declare the Gate dispatch
replicas they read as inputs. K244 has six Tensor and fourteen Scalar
arguments. The first two are the communication plan and the expert model.
Other arguments cover the local inputs, outputs and workspace sections.
The projection uses the same arithmetic for resident and preloaded inputs.

For the backbone, Gate and expert ranks share a Core. The Host budgets
the entire stage by role. Routed and shared roots receive 908 and 825 KiB.
Other selection owners receive 382 KiB. Down-only ranks receive 292 or
161 KiB. Shared Up ranks receive 459 or 328 KiB and routed Up ranks
receive 376 or 245 KiB, respectively for routed or shared Down.
C++ prepares all shared dispatch frames from one request and reserves
the routed packed rows for K136. Packed shared rows remain observable
for bytewise comparison at the receiving Cores. The orchestration then
checks that the exact Gate and expert scratch fits. Unused capacity stays
outside the leaf arguments.

## Routed and shared experts

R is the actual row count, C is the M8-aligned capacity, D=5120 and F=2304. There are 120 resident Cores, with four PEs per Core; Up still directly reuses the public groups of 24/24/24/36 Cores, matching Gate.

| Tensor | Per-Core routed expert | Per-Core shared expert | dtype and handoff |
| ------ | ---------------------- | ---------------------- | ----------------- |
| Up input codes/scales | [C,5120]/[C,160] | Same | FP8 E4M3/E8M0, K32 scales |
| Gate/Up weights | [5120,96], scales [96,160] | [5120,64], scales [64,160] | Routed FP4/shared FP8, E8M0 scales |
| Projection and activation Tile | M8×N32, FP32 1 KiB per value or residual | Same | Local Cube Tile, without SRAM writes |
| Local H codes/scales | [C,96]/[C,3] | [C,64]/[C,2] | FP8/E8M0, written out for platform gathering |
| Down complete H codes/scales | [C,2304]/[C,72] per expert, three experts per Core | One expert [C,2304]/[C,72] | Separate SRAM buffers, FP8/E8M0 |
| Down weights | [2304,64] per expert, scales [64,72] | [2304,128], scales [128,72] | Routed FP4/shared FP8, E8M0 scales |
| Down compute Tile | M8×N16 per PE | M8×N32 per PE | K128×18, FP32 accumulation, direct conversion to BF16 |
| Down shards | [C,64] per expert | [C,128] | BF16 in Gate row order |
| Final expert output | [C,5120] | Same | BF16; roots are 0/30/60/90 |

Host preparation packs each active weight lane in local SRAM. K128 loads
use row pitches of 96 or 64 Gate/Up columns and 64 or 128 Down columns,
with two FP4 values per byte or one FP8 value per byte. E8M0 factors
retain row pitches of 160 and 72 bytes. H and root output padding for
known-length shards is initialized by the Host. Routed counts produced
by Gate determine the dynamic padding on each invocation.

Up and Down load each M8×K128 activation panel and its four MX scales per
row once per Core. A shared Tile supplies the PEs computing different output
columns. Gate and Up reuse the same panel.

The 108 Up producers consume matching Gate replicas in local SRAM.
The 84616-byte dispatch row contains a U64 count at byte 84480
and the origin map at byte 84488. Dense rows retain eight-byte alignment.
Both producers and readers check the physical Core and row bounds.
Only remote count and origin metadata cross Cores in the default placement.
Down consumers receive only the count and, when packing for Combine, origins
unless they also need that slot’s codes and scales for Up. The C2 tail uses the same physical mapping for both stages. Ranks 0–79 compute
the three routed Down experts and ranks 80–119 compute the shared expert.
The four Up→Down transfers use `wse::allgather(24/36)` over each Up group (24/24/24/36 members, fixed strides `RoutedPackStride = 100 B` / `SharedPackStride = 68 B`) followed by concurrent `wse::broadcast` from `Up ∩ Down` intersection cores to the 80/80/80/40 Down consumers.

Root-only output uses root-first column order. Retaining Down shards
for Combine uses ascending logical rank order. Each lane supplies
one contiguous column interval to the root through `wse::gather(80/40)`. Resident
Down shards retain all C rows. For Combine,
one PE per expert reads the Gate origin map once and packs the eight local
rows in token order.

When a layer publishes its output, K136 follows K244 in the same graph.
K244 drains the packed Down writes and synchronizes across all 120 Cores
before returning. The 80 hidden owners execute K136 in interleaved region order. Additional
source Cores participate only in delivery. Each main Block binds a 32 KiB
communication workspace, 1024-byte shared landing, 4096-byte x output,
128-byte pre_mix output and eight actual input slices. Its 16 Scalars
include the local slot or receive offset for each operand. Each external
sender binds twelve read-only slices and the six ordered descriptor pairs
in its 16 Scalars. Each unused descriptor pair is zero.

In receiver rank order, the plan issues that rank’s three routed slots
before shared transfers. A shared shard in the receiver group sends the
eight rows for the even receiver before the eight rows for its odd partner.
A shared shard outside the group lands on the even receiver, which
forwards the two halves in token order.

AllToAllV delivers the three routed shards and the eight alternating
128-byte shared rows for each destination. The shared rows land in the
independent 1 KiB landing buffer. The kernel consumes local fields directly.
An external Core sending all three routed shards issues three separate
1024-byte DMA requests in slot order, even for adjacent sources. With
communication arena offset W, the destinations begin at W + 16384,
W + 17408 and W + 18432. A sender and receiver share one byte counter
at W + 11968 + 8 × slot, where slot is the receiver's notification index.
The receiver waits for the accumulated 3072 bytes before the internal
exchange. The entry computes the notification offset in 64 bits and rejects
values at or above 2²⁷ before packing the destination Core field.

The default root takes token zero from its own Gate selection and tokens
one through seven from its replica. The eight 48-byte records reach the
broadcast source in token order before `wse::broadcast(80, 384 B)`.
In the three-layer remap, Core 143 supplies the first 48-byte record
and the other seven score owners send their individual records to Core 0.
Each transfer retains the destination token offset.
Host EP returns occupy 3072 bytes per Core. The last input is split at
384-byte token boundaries so every main Block has eight real inputs.
The published outputs are contiguous BF16 `x[8,4,64]` and FP32 `pre_mix[8,4]` on each
of the 80 hidden owners. K136 joins the dense HC QA Group once at exit,
after draining those writes.

The four H `allgather` + `broadcast` exchanges read immutable Up shards and write separate expert fields.
Together they cover all 480 PEs, as do the four Down `gather` publications. Each set of
transfers shares one ready barrier and one completion barrier on the 120-Core
Group. The root Core's four PEs take turns zeroing tail rows with a 16×16 BF16
zero Tile in M16 layout (512 B). The standalone test reads complete H views on
the first 20 Up Cores of each expert for comparison with the exact reference.

The standalone projection uses standard accumulation. The caller selects compensated accumulation for the activation test.

## Draft EP128

`build_draft_moe` binds `draft_moe_entry` and `draft_moe_config` from
the same translation unit as the standalone expert entry. Its 960 Tensor
arguments are ordered by field and then Rank. Ten Core words, the local
expert ID and the request count follow. The model root at group nine holds gate_w, bias, up_w and down_w at offsets 0, 16384, 16896 and 16896 plus the rank-specific Up length. Group ten holds only the 5280-byte request. Nested Draft calls use the same
validation and three submissions in their caller's graph.

The [Draft Gate](../gate/spec.md#draft-ep128) and K244 use the same
activation replicas. K244 reads dispatch, packed and the two weight shards,
with no business scalars. Up uses 24 routed ranks with 96 columns and 36 shared
ranks with 64 columns. K244 issues one AllGatherV of the packed M8 hidden
panels. Each Core receives 24 blocks of 792 bytes and 36 blocks of 528
bytes. The other 20 ranks have no Up payload and still run both Down
projections. Each participant computes [8,64] BF16 Down shards for both
experts. The synthetic checkpoint uses routed FP4 and shared FP8 weights
with E8M0 scales. Each PE loads four code panels at a time using strided
4×96 or 4×64 tiles, and twelve scale panels with 12×3 or 12×2 tiles.
Contiguous stores reconstruct two hidden matrices of [8,2304] codes and
[8,72] scales, including zero-filled tails. The hidden diagnostics and
Down results are separate outputs. K244 has its own read/write workspace
with the collective table, counters and hidden panels.

K136 waits for all 80 K244 Blocks and reads both Down shards locally. Its
only business scalar is the local expert ID. It reads the Top3 selection,
dispatch map, HC post_z [8,4,64] and FP32 coefficients [8,24]. The Host supplies unweighted synthetic
remote returns in BF16 [8,3,64] per Core with an INT32 [8,3] lookup table
of expert IDs. Unused entries are -1. Each token gathers its local Down row by
the dispatch map and the other returns by ID. The three FP32 weighted terms
accumulate in Gate order. Round once to BF16 before adding shared, then again
before HC Post. Each Core publishes separate BF16 X [8,4,64] and FP32
pre_mix [8,4] outputs. Each PE copies the first four coefficients of its
valid tokens, and the PAD owner writes a zero row in both outputs. The next
layer consumes the resident outputs. The caller rejects any mismatch between
device routes and remote IDs after the final wait.

Run [the Draft expert test](../../cases/extra_tests/ffn/test_ffn_extra.py) with
`--platform wsesim --manual include`.
