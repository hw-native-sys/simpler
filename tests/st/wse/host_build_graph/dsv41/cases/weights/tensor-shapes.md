# Indexer head weights

The 80 ordered members each own 64 of the 5,120 hidden channels.
A resident source supplies eight BF16 rows per shard with explicit
owner, stride, extent and producer completion. Inputs resident at their
consuming Core are bound in place.
The remaining contiguous shards are delivered as whole 1024-byte
fields. Strided inputs use their eight valid 128-byte rows. The same
grouped invocation includes this exchange and the weight projection.

The Matrix input uses the original BF16 X `[8,64]` and the transposed
BF16 weight panel `[32,64]`. Each PE owns 16 rows in the M64 result.
PE0 stores the eight valid rows to the local FP32 `[8,32]` partial buffer.
The `sum_fixture` case supplies FP32 partials directly and checks their
contents after reduction.

Each of the four Devices runs one projection task with 20 members.
It performs projection, ordered reduction and result gathering with
three Group barriers inside the task. The Indexer uses K131. Receiver
`(owner + row) % 80` reads its row from all 80 partials in logical rank
order. Only the selected owner gathers the seven remaining FP32 rows.
PE0 on that owner multiplies by 1/64 and rounds to BF16. The only
`weights` endpoint is 512 bytes. Scan consumes one 64-byte token row
per receiver. Entry IDs are 0 for standalone, 2 for LI and 131 for Indexer.
