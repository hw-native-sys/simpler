# Indexer head weights

K131 runs 80 synchronous Blocks of four PEs in Group 3. The default
physical Core of rank r is 30 × (r mod 4) + floor(r / 4). Projection
reads a BF16[8,64] normalized shard and a separate read-only
BF16[32,64] model panel. Standalone reduction can instead consume
FP32[8,32] partials directly.

The private workspace reserves 16384 bytes for the reduction table,
scratch and notification counters. Each projected rank writes a
1024-byte FP32 partial. The owner reserves 1024 further bytes for the
reduced sum. PE zero reduces in owner-first order followed by the
remaining ranks in original order. After a block barrier the owner
applies the 1/64 factor and writes all eight BF16[32] rows to one
512-byte output. Post borrows that result through its final send.

K131 uses eight Tensor and two scalar slots. The reduction table is read
only. With c children in the owner-first tree, each rank produces
(c+1) × 1024 scratch bytes within this task. Only ranks with children
update counters, using 8c bytes. Neither scratch nor the projected partial
depends on its previous contents. The owner also produces the reduced
sum before reading it for the final conversion. Ranks with fewer active
fields split the table into adjacent input views. The kernel checks the
root, stride, cumulative offset and total extent before using the table.

Standalone W and independent Indexer QW default to rank 37. A layer
selects the first normalized rank that receives Post, falling back to
rank zero. Short C1 therefore uses physical Core 13. Normal C2 and
full-coverage C1 use Core 0.

The independent resident path waits for the actual HC generation and
transfers ownership of its storage to the consuming batch. Local
shards are borrowed. Remapped shards are delivered to their target
Core before K131. The five-slot Exchange retains the native BF16
source and landing views. K131 reads the same landing root, so the graph
orders delivery without a separate task handle. A participating writer retires the publication before
overwriting any live normalization row. Reclamation uncertainty and
unconfirmed unregistration both require Worker teardown.
