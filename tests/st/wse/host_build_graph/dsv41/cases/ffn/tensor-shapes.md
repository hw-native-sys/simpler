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
contains four rows of 30 Core IDs in local logical order. Ranks 0–79 compute
the three routed Down experts and ranks 80–119 compute the shared expert.
The four `gather_rows` peer tables retain 24/24/24/36 members in Up column
order, including all producers. Only 80/80/80/40 Down consumers receive H.
Producer-only members participate in the barriers with zero payload.

Root-only output uses root-first column order. Retaining Down shards
for Combine uses ascending logical rank order. Each lane supplies
one contiguous column interval to the root through `gather_rows`. Resident
Down shards retain all C rows. For Combine,
one PE per expert reads the Gate origin map once and packs the eight local
rows in token order.

When a layer publishes its output, K136 follows K244 in the same graph.
K244 drains the packed Down writes and synchronizes across all 120 Cores
before returning. K136 rank `r` executes on child `r % 4`, Core `r // 4`.
Each Combine Core receives a 600-byte SRAM table in the layer initialization batch.
It names three routed `[8,64]` shards, shared shard `r // 2` of shape
`[8,128]`, eight ordered Gate selections, the HC residual, HC coefficients
and the caller's `[8,3,64]` EP returns. Gate roots hold a complete gathered
selection table. HC produces identical coefficients at every AllReduce
participant. Each receiver uses its local replicas when present.

K136 uses `gather_segments` to bring half `r % 2` of each shared row into
a dedicated 1 KiB SRAM region on the consumer Core. Each PE gathers
tokens `pe` and `pe + 4` and calls `pipe_sync()` before consuming those rows.
For the routed sum and HC residual, each PE reads local rows directly
and uses indexed transfers into its unpublished output row for peer rows.
A Core without a local HC coefficient replica also needs a 96-byte row per
PE until the residual computation finishes. Host EP returns occupy 3072
bytes per Core. Resident returns keep their original views. The published
outputs are contiguous BF16 `x[8,4,64]` and FP32 `pre_mix[8,4]` on each
of the 80 hidden owners. K136 joins the dense HC QA Group once at exit,
after draining those writes.

The four H gathers read immutable Up shards and write separate expert fields.
Together they cover all 480 PEs, as do the four Down publications. Each set of
transfers shares one ready barrier and one completion barrier on the 120-Core
Group. The root Core's four PEs take turns zeroing tail rows with a 16×16 BF16
zero Tile in M16 layout (512 B). The standalone test reads complete H views on
the first 20 Up Cores of each expert for comparison with the exact reference.

The six named local scenarios and six backbone layers share the [caller-specific projection modes](README.md#gate-and-up-projection). Numerical accuracy thresholds, output shapes of the four experts, dtypes and root Cores remain unchanged.
