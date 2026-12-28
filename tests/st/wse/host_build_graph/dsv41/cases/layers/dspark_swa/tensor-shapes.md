# Draft SWA

Each layer has eight initial history positions. The first n rows of C[8,5120]
extend them. The first seven rows of X[8,4,5120] and pre_mix[8,4] are live.
All seven attend to 8 + n + 7 keys, including the last valid query. Logical
-1 entries in the visibility and position maps do not address cache slots.

## Device execution

- History uses K231, K18, K20 and K221. It updates n records of the
  private UINT8[256,544] window. The other records are preserved.
  Before the first task, each layer prepares one K221 exchange for
  History (4n shards) and one for Query (28 shards). Each shard is 136 B.
  Submission uses these two separate tables. Replay refreshes both
  tables and preserves the notification counters.
- K201 reads X and pre_mix. K229 feeds the query stage, which writes seven temporary records outside that prefix.
  K134 publishes on Group 2 and runs 19 reduction rounds on each of
  Groups 32 through 47. The two PAD half-head groups still participate.
  WO and HC FFN provide BF16 post_z[8,4,5120], BF16 xffn[8,5120] and
  FP32 coefficients[8,24]. K234 receives these three views directly.
  K238 consumes xffn. K136 consumes post_z and the coefficients. The
  producer and consumers share the exact same storage for each field.
- K238 selects three out of 128 experts and dispatches valid rows.
  K244 consumes the dispatch and packed inputs to evaluate both experts.
  All Down columns must be visible before K136 starts. K136 applies the weights
  to local and remote returns once and restores X and pre_mix. The PAD
  IDs are -1 and the PAD activations and weights are zero.
