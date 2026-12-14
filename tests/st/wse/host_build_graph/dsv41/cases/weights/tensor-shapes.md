# weights tensor contract

See the [model tensor shapes](../common/li-frontend-tensor-shapes.md#weights80) for logical shapes, storage, quantization, and handoff bytes.

Weights uses four PEs on each of 80 ordered member cores. The configured weight_owner owns the final BF16 result; SUM members retain their FP32 results.

The projection input stores the eight BF16 token rows at the start of a
zero-padded `[64,64]` tile. All four PEs participate in the M64 MAC, with
16 consecutive output rows per PE. PE0 owns all eight valid rows and stores
its FP32 `[8,32]` tile once into the in-place SUM buffer. On the result owner,
PE0 scales the sum by 1/64 and rounds to BF16. The kernel argument block is
80 bytes, including base and stride.

Both named cases publish a single `weights` view, BF16 `[8,32]` (512 bytes)
on the configured owner. `projection_pipeline` computes its reference from
the 80 logical X and W shards. `sum_fixture` supplies the 80 FP32 partials
directly. Both references sum in member order and apply the same scaling and
BF16 rounding as the LI handoff.
