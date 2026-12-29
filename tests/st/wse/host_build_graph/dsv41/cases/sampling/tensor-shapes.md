# Greedy sampling on WSE

The standalone case packs its float32 fixture into BF16 logits[8,129280]
and uploads 120 row-major local shards. The connected Target uses K2's
resident BF16 output directly. Vocabulary rank i owns the half-open interval from
16⌊8080i/120⌋ to 16⌊8080(i+1)/120⌋. Its physical Core is the LM
owner 30(i mod 4) + ⌊i/4⌋ mapped through the placement. The eight rows
are independent. Each PE scans one contiguous quarter of 1072 or 1088
columns. K254 widens each BF16 tile to FP32 before reduction. It processes
eight full 32-row tiles and one tile with 12 or 16 active rows.
The same validity mask applies to load, conversion, maximum, finite
check and tie comparison. This preserves negative maxima in the tail.

| Local resource | Bytes | Use |
| -------------- | ----: | --- |
| BF16 input | 17152 or 17408 | Eight rows of one vocabulary shard |
| Result | 36 | Separate OUT view on rank 0 with INT32 predictions[8] and INT32 status |
| Workspace | 10240 | INOUT per Core, including the following subregions and alignment padding |
| Collective tables | 8644 | One group, two independent sets of 120 buffer records |
| PE winners and reduction inputs | 352 | Four sets of eight score/ID pairs, local and global scores, candidate IDs |
| Tile maxima | 256 | Four PE-local FP32 scalar slots aligned to 64 bytes |
| MAX scratch and counters | 72 + 104 | Maximum requirements across all ranks, 13 slots |
| MIN scratch and counters | 256 + 56 | Maximum requirements across all ranks, 7 slots |

Each Core runs four PEs. A Block barrier publishes the four local results.
PE 0 picks the first maximum and runs FP32 MAX AllReduce, followed by
INT32 MIN Reduce to rank 0. An invalid column contributes positive infinity
and INT32_MAX, so all PEs complete both communication phases and the final
Block barrier. Status 1 publishes all eight IDs, status -1 rejects the
entire batch. The Host waits before reading the 36-byte result. Replay
retains the counters and advances the targets on the same SRAM binding.

The standalone entry takes 120 input score views, 120 workspaces, one
output and 15 packed placement words. Each nonroot Block writes a
private 32-byte candidate vector. The root Block writes the prediction
and status view. Neither path uploads a Host-computed winner.
