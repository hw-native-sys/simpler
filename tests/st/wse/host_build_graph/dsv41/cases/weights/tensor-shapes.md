# Indexer head weights

The 80 ordered members each own 64 of the 5,120 hidden channels.
A resident source supplies eight BF16 rows per shard with explicit
owner, stride, extent and producer completion. The segment gather
retains every member of the caller's scope, including empty receivers.
Each PE copies 32 bytes of a 128-byte row. Same-domain peers read SRAM directly.

The local X operand has eight live rows padded to BF16 `[64,64]`.
W occupies BF16 `[32,64]`. Four PEs participate in the M64 matmul and
each owns 16 output rows. PE0 stores all eight valid rows to the local
FP32 `[8,32]` partial buffer. The `sum_fixture` case supplies those partials
directly. The `projection_pipeline` case starts from X and W.

Projection, ordered reduction and result gathering run as three dependent
four-Device groups. Each Device has 20 members. Reducers load partial rows
from the producer's SRAM throughout the domain. Ranks 0–7 each reduce one
row in rank order. Only the selected owner gathers the complete FP32 result.
PE0 on that owner multiplies by 1/64 and rounds to BF16. The only `weights` endpoint
is 512 bytes. Scan consumes one 64-byte token row per receiver.
Entry IDs are 0 for standalone, 2 for LI and 131 for Indexer.
