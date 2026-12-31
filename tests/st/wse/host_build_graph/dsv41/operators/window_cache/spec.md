# C2 window update

K20 runs on the first 32 KV ranks with four PEs each. Blocks launch in
region order. Block `8r+j` uses KV rank `4j+r` on physical core
`30r + column[j]`, with columns 21, 22, 24, 25, 27, 28, 26, 29.
Shard roots use ascending physical core order. Each active block reads
row j of the FP32 sums (2048 bytes) and 256 bytes of BF16 gamma. Only
region 3 rotates the last 64 channels. Its PE2 and PE3 together read
row j of the FP32 rotation (256 bytes).

K20 keeps four tensor slots. In regions 0–2, matching sum and rotation
slot types let the first two slots carry adjacent 1024-byte halves
of the sum row. This includes the managed byte layout and standalone
FP32 inputs. The Kernel checks that both halves belong to one contiguous
row. Fixed byte sums with FP32 rotation use a single sum row and retain
the unused rotation descriptor with NO_DEP. The scalar arguments are
rank, the FP32 epsilon bits and the valid row count (1–8). Each
136-byte shard remains live through the K221 gather. For a short
prefix, ranks with `rank / 4 >= valid_rows` return before accessing any
tensor. These fixed-address Blocks retain their four descriptors with
NO_DEP. The fixed-size gather reads the pre-zeroed 136 bytes at workspace
offset 17088 on each inactive source. Only live rows update the window.

K221 uses group 4 and four PEs on all 120 cores. The exchange tables address
the original shard order within each region. Representatives gather,
exchange four 1088-byte buffers and broadcast 4352 bytes per region.
K221 binds four tensors and three scalars per Block. On each active
gather source, slot 3 reads the same shard as its local table entry.
This creates four direct K20 data dependencies per live row. On other
receivers, slot 3 reads the broadcast table and slot 2 ends before it.
The 80 receivers update UINT8[256,544] windows. For repeated slots only
the latest token writes. FA reads the updated windows.

Each receiver reads the first `4 * valid_rows` bytes of its slot table in
slot 1. On each of the other 40 cores, slot 0 reads the receive flag at
workspace offset 24572 and slot 1 reads a four-byte gather mask. The
orchestrator rebuilds the mask when it installs the exchange tables.
K221 uses one dtype for slot 1 across all Blocks. In the resident backbone
and C1 chain, the Host supplies UINT8[32] slot tables and MLA reserves
UINT8[4] masks in its workspace. Standalone and Draft use UINT32[8] slot
tables and UINT32[1] masks. Both forms address four-byte-aligned
little-endian words with unit stride.

Without a gather, slots 2 and 3 each read half of the four-byte
representative flag at 18068. Participating cores include the selected
table, gather size and required scratch and counters. Only relay cores
need a writable slice.
An inactive gather leaf reads its zero source in slot 3. On an inactive
relay, slot 2 already covers the zero source between scratch and counters.
Slot 3 then supplies the read-only table selected by the gather mask.
All participants execute the four gather synchronizations and final barrier.

## Independent updates

The Entry takes 32 shard outputs, 80 windows, 120 communication frames,
32 sums, 32 rotations, 32 gamma slices, 80 slot tables and 40 masks.
Group, epsilon and valid rows precede 15 placement words. Gamma is a
read-only BF16 input. K20 runs on local columns 20 through 27 in each
region. K221 waits only for K20 and uses the last matching token within
the valid prefix for each repeated slot. Unselected rows retain their
original bytes.

Draft uses separate communication frames and slot views for history
and query. The two updates share the actual window. K231 produces the
history inputs consumed by K18 before the history update.
