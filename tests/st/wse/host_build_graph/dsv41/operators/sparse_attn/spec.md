# Sparse attention and selection reuse

The L2 Full and L3 Reuse layer entries submit K134 once. Each of the 80 blocks starts with four PEs. For token `t`, half `h` and lane `l`, block `10t + 5h + l` runs on core `36⌊t/2⌋ + 3(t mod 2) + h + 6l`. K216 supplies compact BF16 Query on this core. Lane zero also consumes its local K221 Window.

## Storage and leaf arguments

The layer reserves one 128-byte read-only FP32 sink record per participating core in ModelWeights. Half `h` uses heads `32h..32h+31`. The reduction uses 209024 bytes on each non-root lane and 249984 on each head root. Its initial Query padding is zero. The communication tables, notifications, FP32 partials, relay rows and gather destination stay live until publication.

K134 binds nine tensors and fifteen scalars per block. Slots 0–3 hold writable Workspace, compact Query, eight UINT64 metadata words and 128 FP32 mask values. Slots 4–8 use byte views.

| Role | 4 | 5 | 6 | 7 | 8 |
| ---- | - | - | - | - | - |
| Window | Sink | Window | 128 signed positions | Result output | Partial and gathered rows |
| Compressed reader | Sink | GM pool | Selection | Unsigned pages | Partial rows or record output |
| Paired receiver or empty lane | PE0 sink | PE1 sink | PE2 sink | PE3 sink | Partial rows or record output |

Each PE loads eight FP32 values. Separate PE views are disjoint 32-byte slices. Slot 8 holds a separate output on nonempty CPU/file and dynamic C1 compressed lanes, where slot 0 spans the full workspace. Otherwise slot 0 ends at byte 77952 and slot 8 starts there. The layer supplies 16 distinct 32768-byte result outputs. Each contains 32 rows of 512 BF16 values, read directly by K26 in token and half order.

## Resident layer graphs

The layer reserves the sixteen K134 or K251 targets in its per-Core Attention
budget before giving the remaining space to Attention. Each target stays
live through the K26 reads. Attention bounds-checks each private slice and
builds the eight metadata words from the actual pool, start and lane role.
It derives each window mask from the supplied positions, preserving every
masked slot. Compressed static masks use the lane capacity. Metadata and
masks use U8 views with eight-byte and four-byte alignment respectively.
The physical page prefixes and signed window positions remain inputs.

Active C1 lanes use a length and record buffer on each half. Ordinary
graphs keep both private. The three-layer fetch check reads both outputs.
The six-layer generation check reads only the records of L37. An observed
field replaces its private target and remains live through Host readback.

## Pages, selection and synchronization

The independent C2 layer passes K134 a `FaRange` with the first result slot, the first page slot read by K134, the exclusive end, the number of compressed lanes and the selection source. The prefix contains 16 results, optional CPU record outputs for both halves, 80 metadata rows, 80 masks and 16 position rows. The layer validates any intervening resident replicas. Each of the eight tokens contributes one page root per active reader in lane order.

`Source::Scan` receives headers from the graph producer outside this range. `Source::Resident` binds read-only U8 header prefixes after the pages in reader order. `Source::Cpu` binds read-only U8 ID segments after the pages in ascending core order. The layer supplies its pool separately from these columns. No operator reads an absolute pool slot.

Page indices and signed positions or IDs retain their four-byte little-endian encoding and alignment. Short contexts use lane one for compressed records. At 128K all four compressed lanes participate. The first half reads the page prefix on its own core and delivers the records to the second half. The eight selection roots remain separate from the 80 local Scan headers.

* L2 and resident L3 bind only the live IDs of each lane, up to 128. The first ID in lane `l` starts at word `1+128(l−1)` of the local header. The page list covers every visible row. L3 borrows the same completed generation.
* Independent L3 consumes a headerless local segment of at most 128 IDs. Its page count is one plus the highest segment ID divided by 128, rounded down. The two halves each receive an independent record output of 320 bytes per ID.

The token group `16+t` synchronizes before and after paired delivery. PE0 sends 320 bytes per selected row after block synchronization. The head groups 32–47 retain Max AllGather, Mass Gather, PV synchronization, eight output gathers and the release broadcasts between rounds. Empty lanes still participate in the head reductions and final publication on group 2. K26 depends on the published task.

## C1 and SWA

The C1 primary reads the U8 page prefix carrying four-byte unsigned page
indices. Core 6 borrows the valid prefix of its original main page table.
A dynamic pair reads the Count on both halves. Each computes the actual
number of live IDs from Count, lane and capacity. Slot 3 then holds a
four-byte U32 length output and slot 8 the local 320-byte records.
The paired receiver reads its own Count and only the primary reads IDs.
The primary binds the prefix from Count through the end of its lane's
capacity. A 512-ID header yields prefixes of 516, 1028, 1540 and
2052 bytes in lane order. The Kernel skips preceding IDs and reads
only the live segment.
A zero segment does no row access. Static masks contain 128 FP32 values.
When sharing a slot with length outputs, masks and lengths use independent
four-byte-aligned U8 columns. L25 reads L24 selection and L20 pool in the
three-layer graph. An independent L25 receives headerless CPU ID segments.

SWA splits 128 positions into lengths 26, 26, 26, 25 and 25 on both
halves. All five lanes read the current private Window and their own I32
position vectors. Draft binds one request per owner with the metadata
at byte 0, mask at 64 and positions at 576. The sink stays in ModelWeights.
The result starts at byte 249984 of the root work area. A fully masked
lane has no live rows and still participates in the five-way reductions.

Every K216 result is a U8[32768] view holding BF16[32,512]. The fixed,
managed and Draft paths all bind the producer view as the Query input.
Element offsets are scaled by the actual element size exactly once.
An independently prepared dense or hybrid request supplies its own padded
BF16[64,512] query and local packed records. An empty selection has no
record operand. Each PE reads its assigned part of the sink.

## Explicit root sources

Across batches, Source::Roots identifies eight completed token headers.
The first primary lane receives Count with the first ID segment. Later
lanes receive only their own IDs. Each participating pair waits before
using its local segment. The source remains live through K134 completion.

The independent C2 reuse deployment with eight external sender cores has
80 compute blocks and eight pure senders. The full 640-row sample binds
553 tensors, zero automatic pools and 20 scalar words. Word 0 selects the
group, words 1 through 10 encode physical lane placement, words 11 through
18 hold the eight counts, and word 19 carries eight sender cores in
little-endian order. The GM pool is first. Per block, workspace, sink,
query, metadata and mask precede the role fields. Window lanes add window,
positions and result. Active compressed lanes add records. A primary also
binds pages. Its first segment binds the token header once.

Only this external-sender deployment supplies independent U8 allocations
for the 65536-byte padded BF16 query, 64-byte UINT64 metadata and 512-byte
FP32 mask. The query contains four groups of 16 rows with the first eight
rows of each group populated. Metadata remains eight-byte aligned and
mask words remain four-byte aligned. No data conversion occurs in Entry.
Each sender consumes Count and eight consecutive disjoint slices of its
live ID prefix. At Count 512 the slices each contain 64 IDs. In ascending
sender core order, four separate destinations receive 516, 512, 512 and
512 bytes from offsets 0, 516, 1028 and 1540. Each notification belongs
to one sender and one receiving lane. The destination reuses its private
partial workspace after consumption. No ID beyond Count participates.

## Fixed L2 short placement with a remote head root

When the first head root moves from core 0 to 113, K216 and K221 keep
the original compact query and Window on core 0. K134 then launches 80
compute blocks and one sender. This placement pairs the U8[32768] compact
query with eight UINT64 metadata words and 128 FP32 mask values in
separate U8[64] and U8[512] fields at their producers. The
alignments are 64, 8 and 4 bytes respectively. The first head still
receives the original I32 positions in a 512-byte field. Metadata word
6 marks the remote Window in bit 6 and word 7 counts distinct live rows.

The sender's input views cover exactly the Query and selected Window
rows. For one contiguous Window range, eight 4096-byte Query slices and
one Window slice cover the source. Core 0 sends the full 32768-byte Query
first. The Window transfer follows in first-use order, merging consecutive
source and destination rows. Positions 0 and 1 need 1088 bytes. Repeated
position 1 needs one 544-byte transfer at offset 544. Both messages share
one completion counter on 113. After this completion the root expands
Query in place in descending part order. Each of the other four lanes
receives four 8192-byte parts. The root remaps visible physical IDs to
compact row indices and consumes the delivered Window before reusing the
partial-output region. K26 waits for the normal K134 publication.
