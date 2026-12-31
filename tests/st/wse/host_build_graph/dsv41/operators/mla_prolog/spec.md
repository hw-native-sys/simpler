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
| 0–79, 200–279, 280–359 | Window U8[256,544] M, compact BF16[32,512] O, slot_storage U32[8] I | Ascending within each region where local % 3 differs from 2 |
| 361–400 | K221.gather_mask U32[1] M | The other ten cores per region in ascending order |
| 401–480, 481–560 | HCQA.work U8[215040] M, QANorm.packet U8[132] O | Rank r maps to 30 × (r % 4) + floor(r / 4) |
| 561–624, 737–800 | QKV.query BF16[8,512] O, MLA.qr U8[10560] O | Ascending Query cores |
| 625–664, 697–736 | QKV.kv U8[70720] M, MLA.hidden U8[2048] O | Interleave the four regions for local columns 20–29 |
| 665–696 | Window.shard U8[136] O | Ascending cores for the first 32 KV ranks |
| 1265–1344, 1345–1424 | first.x I, first.pre_mix I | HC QA rank order |
| 1425–1520 | rotation FP32[8,32,2] I | Ascending cores for all Query ranks and the first 32 KV ranks |

Only the fixed remapped L2 variant binds slots 200–279 as U8[32768].
It keeps the original 64-byte alignment, BF16 row order and physical
placement. K216 computes the address using the actual element size,
so the start offset counts bytes for these roots and BF16 elements for
the default roots. The remapped sender also uses U8[2048] for rotation.
K216 and K221 keep the original compact and Window endpoints on core 0
when the corresponding attention reader moves to core 113.

The layer holds 120 read-only ModelWeights roots and 120 writable Workspace
roots. On each participating core the HC QA record occupies 193920 bytes
before the Window record. The latter holds the local QA normalization,
Query or KV projection and cache gamma fields for that core's roles.
The standalone 129024-byte workspace on each core contains 24576 bytes for Window
communication, 100352 shared by QR and Query, and 4096 for Hidden.

The resident backbone and C1 chain budget 345 KiB per dense Core and
196 KiB per KV Core. MLA assigns 128-byte-aligned views after the
communication regions, including a private HC QA frame on each dense
Core and a four-byte K221 mask on each non-receiver. Both stay inside
the layer workspace. HC QA owns frame initialization. K229 reads the
1024-byte Norm shard directly and its input view identifies the precise
post-Run observation. The projection writes 8192 bytes of BF16 data
per Query rank. K216 gathers from those fixed locations. K18 owns a
70720-byte KV record on each KV rank, including its reduction tables
and counters. K20 writes a separate 136-byte shard on each of the first
32 ranks for K221. The backbone also keeps the QA packet here. The C1
chain exposes the packet for inspection. Changing the order of private
views within budget does not change either graph's external signature.

## Delivery and synchronization

All three deliveries use synchronous start with four PEs per Block.
The orchestrator resolves each view's effective start to a core-local SRAM
offset. Collectives write directly to fixed destinations. Query tables and
counters start at offset 98304 in the shared workspace, clear of live QR data.

- K229 uses 120 cores in group 4. AllToAllV sends two consecutive 1024-byte
  HC Norm shards in rank order to each KV rank.
- K226 uses 80 cores in C2 group 3. Each region lists 16 Query cores before
  the other four QA cores. After gathering 132 bytes per core, the root
  restores 10240 code bytes and 320 scale bytes in logical rank order and
  broadcasts them to 64 Query cores.
- K216 uses 120 cores in group 4. Sixteen four-core gathers precede the
  transpose. Two eight-core AllToAll exchanges restore head order. The 16
  roots send before receiving. Each group publishes five 32768-byte copies.
  A root outside the receiver set also joins the broadcast. Delivery
  interleaves regions. FA consumes by region, head group and five lanes.

L2 waits for K137, QB and the Index weights branch before K216. L3 gathers
after K137. In both layers K221 waits only for K20. FA waits for both Query
and Window publication. K26 borrows local rotation in region, half and local
column order. HC FFN borrows the residual and 768-byte coefficient slice
in the original rank order.

## Independent entry and composition

The independent entry binds 1176 tensors in this order. Window, compact,
slots and mask precede HC work, K14 packets, Query, KV, Window shards,
Hidden, QR, x, pre_mix, rotation, model and workspace. The 20 scalars
contain the compensation switch, two epsilon bit patterns, ten QA placement
words, five KV placement words, the HC group and the KV group. Host and
Entry both check receiver placement, including swaps of equal-valued copies.
K17 uses ordinary accumulation and K137 uses compensated accumulation.

Standalone L0 uses groups 2, 4 and 7. Each layer owns its Window and slot
table. The 40-layer graph uses groups 3, 4 and 7. The graph pool allocates
2048 bytes per K229 receiver (40), 10560 per K226 receiver (64) and 32768
per K216 receiver (80). K216 preserves the fixed output's BF16 row order in
a byte-addressed root. Each PE copies 8192 bytes, applying the byte offset
once. K134 consumes this root.

Each delivery takes a group ID and a receiver flag. K229 binds its
workspace and either an input Norm shard or a Hidden output. Its AllToAllV
plan starts at byte 64 in the workspace. K226 binds its local K14 packet
before the workspace and delivery slots. K216 binds just the workspace
and delivery slots. Byte receivers publish their output through the
delivery slot. Other participants use it to read their 64-byte header at
workspace offset 32704 for K226 or 100288 for K216.

K216 reads Query and writes fixed BF16 destinations through collective
tables. Its explicit projection waits and publication cover these indirect
accesses. The tables stay live through the last communication. Query may
reuse the QR workspace after the projection has consumed K226's result.

Draft uses groups 1, 4 and 7. K231 starts 80 senders and 40 receivers
synchronously. Senders read C and the plan. Each pair sends two ordered
1024-byte halves. The receiver publishes the complete Hidden shard and
updates its local counters. K18 reads the 2048-byte result. The history
update precedes the current Window update.
