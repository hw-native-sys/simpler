# MLA front end

The default single Device spans four regions of 30 cores each. A batch
contains eight tokens. L2 Full and L3 Reuse invoke the front end inside
the layer with fixed receivers. The layer registers every field in one
batch and keeps it live through completion and readback.

Each request supplies 80 BF16[8,4,64] residual shards and 80 FP32[8,4]
copies of pre_mix. Active Engram publishes x in the first 4096 bytes of
the local HCQA.work frame. K201 reads that slice and starts its writable
view at byte 4096.

## C2 entry columns and core order

I means INPUT, M means INOUT and O means OUTPUT_EXISTING.

| Layer slots | Fields and access | Physical core order |
| ----------- | ----------------- | ------------------- |
| 0–79, 200–279, 280–359 | Window U8[256,544] M, compact U8[32768] O, slot_storage U32[8] I | Ascending within each region where local % 3 differs from 2 |
| 361–400 | K221.gather_mask U32[1] M | The other ten cores per region in ascending order |
| 401–480, 481–560 | HCQA.work U8[215040] M, QANorm.packet U8[132] O | Rank r maps to 30 × (r % 4) + floor(r / 4) |
| 561–624, 737–800 | QKV.query U8[8192] O, MLA.qr U8[10560] O | Ascending Query cores |
| 625–664, 697–736 | QKV.kv U8[70720] M, MLA.hidden U8[2048] O | Interleave the four regions for local columns 20–29 |
| 665–696 | Window.shard U8[136] O | Ascending cores for the first 32 KV ranks |
| 1265–1344, 1345–1424 | first.x I, first.pre_mix I | HC QA rank order |
| 1425–1520 | rotation FP32[8,32,2] I | Ascending cores for all Query ranks and the first 32 KV ranks |

K17 and K137 write 8 × 512 BF16 values into each 8192-byte Query
record. K216 reads these records and writes 32 × 512 BF16 values into
each 32768-byte compact record. Both fields are byte-addressed from
allocation through the final reader, including Draft. Their byte offsets
apply once. The remapped sender also uses U8[2048] for rotation.
K216 and K221 keep the original compact and Window endpoints on core 0
when the corresponding attention reader moves to core 113.

The layer holds 120 read-only ModelWeights roots and 120 writable Workspace
roots. On each participating core the HC QA record occupies 193920 bytes
before the Window record. The latter holds the local QA normalization,
Query or KV projection and cache gamma fields for that core's roles.
The base workspace on each Core contains 24576 bytes for Window
communication, 100352 shared by QR and Query, and 4096 for Hidden.
A managed Query receiver that also represents a gather reserves another
32768 bytes for its incoming broadcast.

## Delivery and synchronization

All three deliveries use synchronous start with four PEs per Block.
The orchestrator resolves each view's effective start to a core-local SRAM
offset. Collectives write directly to fixed destinations. Query tables and
counters start at offset 98304 in the shared workspace, clear of live QR data.

- K229 uses 120 cores. AllToAllV sends two consecutive 1024-byte
  HC Norm shards in rank order to each KV rank.
- K226 uses 80 cores. Each region lists 16 Query cores before
  the other four QA cores. After gathering 132 bytes per core, the root
  restores 10240 code bytes and 320 scale bytes in logical rank order and
  broadcasts them to 64 Query cores.
- K216 uses 120 cores. Sixteen four-core gathers precede the
  transpose. Each region uses Query columns 0, 7, 8 and 15 as gather roots.
  Gathering the second quartet of each half in reverse order places its
  root outside the indexed attention receivers. The transpose restores
  logical head order. Two eight-core AllToAll exchanges follow. The 16
  roots send before receiving. Each group publishes five 32768-byte copies.
  A root outside the receiver set also joins the broadcast. Delivery
  interleaves regions. FA consumes by region, head group and five lanes.

In L2 and L3, K216 gathers the Query after K137. The Indexer Post
reads its own W and QB projections. K221 waits only for K20. FA waits for both Query
and Window publication. K26 borrows local rotation in region, half and local
column order. HC FFN borrows the residual and 768-byte coefficient slice
in the original rank order.

## Independent entry and composition

The independent entry binds 1176 tensors in this order. Window, compact,
slots and mask precede HC work, K14 packets, Query, KV, Window shards,
Hidden, QR, x, pre_mix, rotation, model and workspace. The 18 scalars
contain the compensation switch, two epsilon bit patterns, ten QA placement
words and five KV placement words. Host and
Entry both check receiver placement, including swaps of equal-valued copies.
K17 uses ordinary accumulation and K137 uses compensated accumulation.

Each layer owns its Window and slot
table. The graph pool allocates
2048 bytes per K229 receiver (40), 10560 per K226 receiver (64) and 32768
per K216 receiver (80). K216 preserves the fixed output's BF16 row order in
a byte-addressed root. The broadcast lands at offset 65536 on Cores
outside the AllToAll. Representatives use that range for AllToAll and
receive broadcasts at offset 100352. Each PE copies 8192 bytes into
the managed receiver, applying the byte offset once. K134 consumes this root.

K229 binds a Norm input and a read-only send plan on 80 senders. Its 40
receivers update the notification state and publish Hidden. The managed
receivers stage the payload at offset 2048. K226 binds the K14 packet
and a work view within the first 32768 bytes of Query workspace. Its
third slot holds the QR output on 64 cores or the local query flag at
offset 32704 on the remaining 16. Gather leaves read their table, while
relays also use scratch and notification counters.

K216 and K226 share the same workspace root. K216 prepares its tables
above the live K226 range. K216 can reuse the lower buffers after the
Query projection reads QR and writes all 64 local Query records. Each
K216 Block binds three U8 views and one scalar. The low two bits of
that scalar indicate receiver and source, respectively. The
remaining bits give the byte origin of the work view.

| K216 role | Slot 0 | Slot 1 | Slot 2 |
| --------- | ------ | ------ | ------ |
| Source and receiver | Work and header M | Compact O | Query I |
| Source only | Gather table I or collective work M | Header I | Query I |
| Receiver only | Broadcast work M | Compact O | Header I |
| No payload | Gather and representative flags I | Broadcast root ID I | Broadcast receiver ID I |

The header starts at byte 100288. The source and receiver intersection
has 56 cores for the default C2 placement and 44 for SWA and Draft.
The remaining role counts follow the actual placement. Each source
view and its Gather table address the same bytes. The output view is
the fixed broadcast destination or the managed copy destination.
TensorMap orders K134 after K216 through those same roots.

Draft K231 starts 80 senders and 40 receivers
synchronously. Senders read C and the plan. Each pair sends two ordered
1024-byte halves. The receiver publishes the complete Hidden shard and
updates its local counters. K18 reads the 2048-byte result. The history
update precedes the current Window update.
