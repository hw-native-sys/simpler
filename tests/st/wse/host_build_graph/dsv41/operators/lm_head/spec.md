# Full vocabulary projection

One L2 Worker on one Device runs the standalone projection with one Entry,
one submission and one K2 task. Each of its 120 blocks uses four PEs on the
physical core selected for its vocabulary rank. The caller initializes and
closes the Worker, builds the chip with `build`, and calls
`run(binding, chip, config)` inside `with prepare(worker, inputs) as binding`.
The batch owns its SRAM through the last read. Each standalone run registers
its chip once and retires that handle after confirmed completion or rejection.
If reclamation remains unconfirmed, the Worker retains the binding and handle
until teardown. A failed unregister independently blocks reuse until teardown.
It is never retried and cannot replace an earlier execution error.

## Layout and ownership

Rank r owns rows [b(r), b(r+1)) where b(r) = 16 × floor(8080r / 120).
The 121 boundaries cover token IDs 0 through 129279 exactly. The width d is
1072 on 80 cores and 1088 on 40. Rank r uses owner 30 × (r mod 4) + floor(r / 4).
The default physical core is 36 × (r mod 4) + floor(r / 4). A placement
override supplies all 120 distinct physical cores in owner order, including
the case with owner 0 on core 119. The rank, weights and results move together.

| Standalone slot | View | Direction | Local storage |
| --------------- | ---- | --------- | ------------- |
| 3r | source | IN | Complete normalized BF16 X[8,5120], 81920 B at frame start |
| 3r + 1 | partial | INOUT | BF16 scores[8,d], 16d B at frame offset 81920 |
| 3r + 2 | w | IN | Independent read-only BF16 W[d,5120], 10240d B |
| scalar 0–14 | placement | IN | Eight physical IDs per uint64, low byte first, rank order |

The three tensors are contiguous UINT8 byte views. The leaf receives them
in the same order and a single rank scalar. K2 writes every output element
without reading prior scores. The host registers partial as writable output
without uploading an initial value. No graph pool or cross-core exchange is
needed. The maximum local payload is 11141120 + 81920 + 17408 = 11240448 B.
The full upload is 1323827200 B of weights and 9830400 B of X.

For resident reuse, pass the 120 original weight endpoints keyed by rank
before closing the previous binding. Each must belong to the same live
allocation set, Worker, Device, rank, core and width. Preparation retires the
previous execution and transient frames before borrowing the weights into
a new batch. Only X is reloaded. Replay on an unchanged binding needs no
upload.

## Computation and delivery

The four PEs share each local X panel via TLOAD<8>. The 80 K64 panels run
in increasing order. Each PE maintains 9 + 8 FP32 accumulators for 17
groups. Group g on PE p starts at column 64g + 16p. On a 1072-column
shard the last group on PE3 rereads column 1024 and skips the invalid
store. Each valid tile is converted to BF16 once before strided writeback.

After successful wait, the host reads 2068480 B in total and expands the
BF16 values to float32. The two arrays `partial_1072` and `partial_1088`
have shapes [80,8,1072] and [40,8,1088] in increasing rank order within
each width. Token v at position t has byte offset 2 × (t × d + v − b(r))
in its rank's output.

The [output head](../../layers/lm_head/spec.md) builds K2 with
`head_child` and binds W and logits with `prepare_projection`.
K255 supplies local replicas, K2 takes IN, OUT, IN and rank, and the graph
retains the result for [sampling](../sampling/spec.md) on Target or direct
readback on Draft. Target has eight valid rows and Draft has seven.
The nested projection adds no separate Run.
