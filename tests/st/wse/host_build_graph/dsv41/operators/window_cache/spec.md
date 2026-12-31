# C2 window update

K20 runs on the first 32 KV ranks with four PEs each. Blocks launch in
region order. Block `8r+j` uses KV rank `4j+r` on physical core
`36r + column[j]`, with columns 21, 22, 24, 25, 27, 28, 26, 29.
Shard roots use ascending physical core order. Each block reads a 16384-byte
FP32 sum, an FP32[8,32,2] rotation and 256 bytes of BF16 gamma. The scalar
arguments are rank, the FP32 bits of 1e-20 and eight valid rows. Each
136-byte shard remains live through the K221 gather.

K221 uses group 4 and four PEs on all 120 cores. The exchange tables address
the original shard order within each region. Representatives gather,
exchange four 1088-byte buffers and broadcast 4352 bytes per region.
The 80 receivers update UINT8[256,544] windows using eight UINT32 slots.
For repeated slots only the latest token writes. FA reads the updated windows.

On each of the other 40 cores, slot 0 reads the receive flag at workspace
offset 24572 and slot 1 reads an independent UINT32 gather mask. The
orchestrator rebuilds the mask when it installs the exchange tables.
K221 requires one dtype for slot 1 across all blocks. In the resident
backbone and C1 chain the slot table is a contiguous 32-byte input
and the mask is a four-byte view of MLA workspace, both UINT8 with
four-byte alignment. Standalone and Draft use UINT32 views. Both forms
address the same little-endian words with unit stride.
Without a gather, slot 2 reads only the four-byte representative flag at
18068. Participating cores include the selected table, gather size and
required scratch and counters. Only relay cores need a writable slice.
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
