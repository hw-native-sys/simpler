# Draft SWA

Each layer has eight initial history positions. The first n rows of C[8,5120]
extend them. The first seven rows of X[8,4,5120] and pre_mix[8,4] are live.
All seven attend to 8 + n + 7 keys, including the last valid query. Logical
-1 entries in the visibility and position maps do not address cache slots.

## Device execution

- History uses K231, K18, K20 and K221. It updates n records of the
  private UINT8[256,544] window. The other records are preserved.
  Each layer prepares separate K221 exchanges for History and Query.
  Each exchange gathers 32 shards of 136 bytes. K20 writes 4n live
  History shards and 28 live Query shards. K221 reads those shards
  and fills the remaining gather positions from each source's pre-zeroed
  workspace. Only the live prefixes are applied to the Window.
  Submission uses these two separate tables. Replay refreshes both
  tables and preserves the notification counters. Both K221 submissions use
  the same window view. Query replication waits for history replication
  while K201 can start as soon as its activation is ready. K201 uses
  group 1, independently of the shared group 4 of the two replications.
  The local Query and gathered Query use U8[8192] and U8[32768] records
  containing the original 8 and 32 rows of 512 BF16 values.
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

## Entry and storage

Independent attention binds 2648 tensors. It has 688 complete outputs,
1312 mutable fields and 648 inputs including 120 per-core model records.
Placement and valid length are compile-time constants. The independent
MoE binds 960 tensors and 12 scalars using the FFN Draft entry. Its
80 read-only model records are separate from the external requests
and unweighted remote results.

In the three-layer graph, each K231 receives a shared C projection.
Each receiving block publishes a 2048-byte record after two disjoint
1024-byte deliveries. K18 reads only that layer's record. History and
Query update separate slots in the same window before K134 reads it.
The first seven queries see 16, 19 or 23 keys for n equal to 1, 4 or 8.
The eighth query has no visible keys and its SWA output is exactly zero.
Each successful replay advances both notification words by 2048.
