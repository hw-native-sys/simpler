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

The 108 Up producers consume matching Gate replicas in local SRAM. K244
launches 30 Blocks per Device. Deployment initializes receive counters and
targets once before the first input Group barrier. Remote replicas, counts and optional origin
maps arrive through rank-local AllToAllV plans. A Block barrier makes them
visible to the other PEs. Gate and FFN may use different placements.

For each slot, PE 0 and PE 1 gather the active H codes and scales,
respectively, with two independent AllGather calls. The four Up groups
have 24, 24, 24 and 36 members. Every producer participates even when
its Core has no Down projection for that slot. Empty slots skip both calls.
On Cores that also compute Down, four PEs transpose the gathered packets to
the original row order. The remaining Down consumers receive the active
rows from one of these Cores. Each PE sends one quarter of the codes and
PE 0 also sends all scales in the same AllToAllV invocation.

Ranks 0–79 compute the three routed Down experts and ranks 80–119 compute
the shared expert. Each slot uses Gather to assemble the active BF16
column blocks at its root. The Host provides a root-first rank table and
a separate column map. The root unpacks the blocks into the original
column order and clears dynamic tail rows. When Combine is enabled,
each expert also packs eight local rows in token order.

K136 follows K244 in the same graph. Its 120 Cores participate in one
input Group barrier with cumulative notification targets. The 80 hidden
owners compute on child `r % 4`, Core `r // 4`. Other Cores can send shared
expert shards. A remote shared shard sends eight 128-byte half-rows into a compact
1024-byte landing. A local owner reads its half in the original 256-byte row stride.
Rank-local AllToAllV plans place remote packed shards,
HC residuals, coefficients and resident EP returns into aligned SRAM
ranges after the 4224-byte output. Host EP returns occupy 3072 bytes
per owner. Each 600-byte directory names the local payloads and the
eight Gate Top-6 selections, which retain their indexed reads. A local
selection replica is used when available.

Each PE handles tokens `pe` and `pe + 4` in selection order and uses half
`r % 2` of each shared expert row. The outputs remain contiguous BF16
`x[8,4,64]` and FP32 `pre_mix[8,4]` on each hidden owner.

The six named local scenarios and six backbone layers share the [caller-specific projection modes](README.md#gate-and-up-projection). Numerical accuracy thresholds, output shapes of the four experts, dtypes and root Cores remain unchanged.
