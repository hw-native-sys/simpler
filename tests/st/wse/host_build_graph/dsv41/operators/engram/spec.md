# Engram in C2 Full

The independent `with_engram` case selects layer 14. Only a nonempty unmasked
set selects K104. The layer owns the batch and one graph submission. The
default C2 layer and resident L2 to L3 pair have no Engram arguments or task.

## Request and model

For rank r in 0 through 79 the physical core is `30 * (r % 4) + r // 4`.
The layer appends 104 independent UINT8 inputs in column order. Each column
lists ranks in ascending order. Every field has unit byte stride.

| Field | Ranks | Bytes per rank | Encoding |
| ----- | ----- | -------------: | -------- |
| image_mask | 0–79 | 8 | Eight boolean bytes |
| windows | 0–3 | 32 | INT32[2,4] for tokens 2r and 2r+1 |
| multipliers | 0–3 | 32 | INT64[4] |
| buckets | 0–3 | 96 | INT32[3,8] |
| offsets | 0–3 | 96 | INT32[24] exclusive prefix |
| count | 0–3 | 4 | UINT32[1] |
| table_ids | 0–3 | 192 | Sorted INT32[48] |

The layer 14 sample masks tokens 1 and 5. Each lookup owner needs 48
distinct rows. Preparation checks coverage and rejects a different count.
The same sorted subset selects the local codes and scales. Each run binds
the request and model from the same input generation.

Each participating core has a read-only model segment containing transposed
WKV codes (1966080 B), scales (61440 B) and Gate weights (1024 B).
Columns are the local 64 columns of each of five streams. The first four
ranks append 48 rows of 256 B codes followed by 48 rows of 8 B scales.

## Execution

K104 uses 80 synchronous blocks with four PEs each and group 3. T0 is
the writable work slice, T1 the independent BF16[8,4,64] first.x input,
T2 the read-only directory, T3 the writable first 4096 bytes of HCQA.work,
and T4 the mask. Lookup ranks read the six hash fields in T5 through T10
and the full local model in T11. Other ranks read six consecutive
327680 B code slices in T5 through T10 and the scales and Gate in T11.
The three scalars are group, rank and zero for observe.

| Ranks | Model bytes | Work bytes | Directory offset | Total workspace bytes |
| ----- | ----------: | ---------: | ---------------: | --------------------: |
| 0–3 | 2041216 | 119744 | 119808 | 124416 |
| 4–79 | 2028544 | 68544 | 68608 | 73216 |

Both segments start on 128 B boundaries. The layer zeroes the workspace
on allocation. The orchestrator publishes the 4608 B directory after
initializing the notification region and collective tables. Four lookup
owners gather 12672 B packets, then each broadcasts 50688 B to its group
of 20. Statistics use the ordered 80-member FP64 allreduce. K201 waits
for K104 and reads the updated residual directly. K234 consumes the same
residual. The batch keeps that slice live through terminal readback.

## Standalone execution

An active request binds five 80-rank columns in order. They hold input x,
updated y, model, workspace and mask. The six four-rank columns follow.
The group and observation switch precede ten physical placement words.
All-masked input passes through without K104 or a submission.

Observation adds 5120 bytes per core for KV, and rank zero also stores
768 bytes of row IDs, 49152 code bytes and 1536 scale bytes. The four
lookup ranks gather two tokens each into rank zero after the packet
broadcast. Rank zero publishes codes and scales in token order. Model
records remain read-only through observation and replay.

For a second Engram layer the six hash fields start at byte offsets
32, 32, 96, 96, 4 and 192 within the corresponding two-row columns.
T6 reads 64-bit multipliers. T5 and T7 through T10 use 32-bit scalar
reads. Non-lookup ranks at these positions still require 64-byte
alignment for their model panels.

## Resident backbone

In the backbone, the four lookup owners derive bucket offsets and the
resident row count from the supplied bucket sizes and table IDs. Their
workspace budgets include the directory and these two private fields.
