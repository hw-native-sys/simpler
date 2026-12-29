# Source tensor contract: 80-Core routed, 40-Core shared FFN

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
Any missing replica arrives via a peer transfer before the Block barrier.
Down consumers receive only the count and, when packing for Combine, origins
unless they also need that slot’s codes and scales for Up. Gate and
FFN can map a rank to different physical Cores. Each operator's `placement`
contains 120 distinct Core IDs in logical owner order. Ranks 0–79 compute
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
before returning. The 80 hidden owners execute K136 on Core `30 * (r % 4) + r // 4` for rank `r`. Additional
source Cores participate only in delivery. Each receiver has a 600-byte
input directory describing three routed shards, one shared shard, eight
selections, the HC residual, coefficients and EP returns. Orchestration
resolves physical addresses and prepares an AllToAllV plan. Each owner has
a separate 32 KiB communication arena for the plans and received fields.

AllToAllV delivers the three routed shards and the eight alternating
128-byte shared rows for each destination. The shared rows land in the
1 KiB output-frame scratch. The kernel consumes local fields directly.
When all eight Gate selection records (48 B each) reside within the 80 Combine
cores, K136 collects them via `wse::gather(8/9, 48 B)` onto the root and then
distributes all 384 B via `wse::broadcast(80, 384 B)` (otherwise the root stages
the external records before broadcasting).
Host EP returns occupy 3072
bytes per Core. Resident returns keep their original views. The published
outputs are contiguous BF16 `x[8,4,64]` and FP32 `pre_mix[8,4]` on each
of the 80 hidden owners. K136 joins the dense HC QA Group once at exit,
after draining those writes.

The four H `allgather` + `broadcast` exchanges read immutable Up shards and write separate expert fields.
Together they cover all 480 PEs, as do the four Down `gather` publications. Each set of
transfers shares one ready barrier and one completion barrier on the 120-Core
Group. The root Core's four PEs take turns zeroing tail rows with a 16×16 BF16
zero Tile in M16 layout (512 B). The standalone test reads complete H views on
the first 20 Up Cores of each expert for comparison with the exact reference.

The six named local scenarios and six backbone layers share the [caller-specific projection modes](README.md#gate-and-up-projection). Numerical accuracy thresholds, output shapes of the four experts, dtypes and root Cores remain unchanged.

## Draft EP128

The [Draft Gate](../gate/tensor-shapes.md#draft-ep128) and K244 use the same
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

Run [the Draft expert test](../layers/dspark_swa/test_moe.py) with
`--platform wsesim --manual include`.
