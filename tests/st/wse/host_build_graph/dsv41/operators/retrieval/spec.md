# Retrieval and ordered selection

## C2 Full

The C2 Full entry calls `scan_plan`, `bind_scan_fields` and `scan_children` for
start 1, 1023 or 131064 on the default placement. Scan consumes the Post result
and holds no model constants. Its private workspace follows the Indexer
segment on each owner, aligned to 128 bytes.

| Storage per owner (bytes) | Short | 128K |
| ------------------------- | ----: | ---: |
| Root and Merge | 56960 | 192640 |
| Other stripe | 16512 | 149632 |
| Additional server space on owners 0 through 7 | 24576 | 24576 |

The active frame starts with the 128-byte plan. Local scores, stripe
summaries, 8192 code bytes, 512 scale bytes and Merge summaries precede
the 512-byte aligned scratch space. The last 16384 bytes carry collective
state. An idle FA receiver has a 128-byte plan and an idle nonreceiver
has a 16-byte participant record followed by communication state at byte
64. Server storage starts after the frame reservation, including alignment.

## Fields and roles

The layer passes `decode_fields` the first page slot, the authorized field
count and the context mode. Short and L14 requests grant 94 fields.
Cross-page and 128K requests grant 200. Pinned short placement swaps logical owner zero with core 113 and grants 96 fields, including eight remote pages. The L14 Engram suffix of 104 fields belongs to
the layer. All three variants require UINT8 throughout the Scan range.

Scan binds 6 or 112 independent split page slices, 8 roots and 80 FA heads
in ascending physical core order within each column. All are contiguous
byte vectors. Page words are unsigned 32-bit indices. The eight Cache
replicas supply the local slices for active owners below 8. A remote
reader uses its own page slice and requests data from owner modulo 8.
A short batch needs six remote readers. A long batch has 14 per server.

For Q and W delivery, the Host prefers split-K replicas on Scan cores.
If the two placements are disjoint, all eight replicas are candidates.
C++ orchestration builds the collective groups and combines roles on
each physical core.

The 2052-byte selection vectors encode one signed count and 512 signed IDs.
K138 writes the first `4 * (1 + min(512, visible))` bytes. Slot 6 is an
output on the eight root blocks, distinct from the local FA heads in
slot 7. Each FA receiver declares the live prefix as an output. Idle
receivers update the eight-byte notification and read the receive pair
and transfer metadata. Standalone short layers register the remaining
-1 suffix as Host input. Long batches write the complete vector.

Each server combines its local and remote requests using their actual page
maps. The split input views span the first through last requested physical
row. An observed score requests the complete last eight-row block. Rescan
can select any visible block until candidate IDs arrive. A single contiguous
view can include gaps between disjoint mapped pages. The kernel still reads
only the requested rows.

K138 uses eight byte tensors and two scalars per block. The first scalar
selects the token and layer groups. The second carries the communication offset and role controls. Each block uses disjoint views of its own fields.

| Role | Slots 0 through 7 |
| ---- | ----------------- |
| Active local Merge | Frame with server, Q, W, pages, K, S, root, FA head |
| Active local stripe | Compute frame, Q, W, pages, K, S, communication with server if receiving, FA head or server |
| Active remote Merge | Compute frame, Q, W, pages, communication, scratch, root, FA head |
| Active remote stripe | Compute frame, Q, W, pages, reader and gather state, scratch, FA send state, FA head or remaining FA state |
| Idle FA receiver | Roles, reader flag, server address, FA flag, 8-byte FA notification, four control words, receive pair, FA head |
| Idle nonreceiver | Roles, reader flag, server address, FA flag, send count, receive bytes, self bytes, token |

An idle server uses K, server workspace and S in slots 1–3 for either role.
The nine idle receivers per token update the counter at communication
offset 192. The token root copies its own head locally.

## Ordering and lifetime

A single synchronous task waits for K and Post through the supplied split
cache and projection views. In the standalone writeback case it reads
the split replicas produced by K132 or K62. Its eight ordered groups
each have 15 blocks of four PEs. All blocks enter the layer barrier before
serving requests. Active stripes score in input order and select locally.
Long batches gather IDs and scores before global selection. Each root
copies once to its own FA head and sends nine prefixes in stripe order.
The token barrier and final layer barrier complete before the next task.
K134 reads the primary FA heads on their original cores. The layer keeps
the workspace through communication readback. The pair owner retains all
eight roots and 80 heads through the last dependent run and its checks.

## C1 Full and Rescan

L20 consumes eight split-cache replicas and the current Index Post query
records. L24 consumes L20's ordered candidates and cache with its own
Post results. A later reuse layer reads the most recent selection.
The caller supplies the start, rescan flag and ownership of the split
pages. The independent L24 caller provides all active pages. Graph-local
owners 0 through 7 borrow the K page range from the same cache generation.

For token t let v = start + t + 1. Full assigns the interval of blocks
[floor(bs/15), floor(b(s+1)/15)) to stripe s, where b = ceil(v/8).
Each block contains up to eight rows. The rescan partitions by the actual
candidate count and moves a partial block to the end of its own stripe.
Capacity bounds cover all counts up to min(b, 2048). A zero-row participant
still joins the two gather barriers and both publication barriers. An empty
merge can consume a candidate header without a page, Q or W. A rescan
stripe with zero selection capacity consumes a plan fragment in the
candidate slot and still participates in its communication groups.

Each local page word is U32. The 120 candidate headers use 8196 bytes each.
The 80 selection headers use 2052 bytes each. Each header stores a signed
I32 Count followed by signed I32 IDs, contiguous and four-byte aligned.
Each field has its own U8 allocation. An inactive reader has no page
operand. Its slot carries a disjoint part of the local Plan that it reads.
Full broadcasts a selection to ten local readers and candidates to fifteen
stripes. Rescan reads the original candidate header and broadcasts only the
new selection. Standalone layers protect unused suffixes with -1 on the
Host. K138 fills any runtime shortfall inside its authorized prefix before
publication.

## Direct entry

The standalone entry consumes separate split K/S roots, eight server
workspaces, per-stripe work and active inputs, selection roots and FA
receivers. The explicit placement describes each stripe's core, token-local
slot, merge stripe and server rank. Shared server workspaces place the
24576-byte server after the compute frame. A local replica with no scoring
rows and no remote requests binds plan fragments in slots 4 and 5.
Remote requests alone still require both split cache inputs. Eight tokens
with fifteen stripes each cover all 120 Cores, so every server and FA
receiver is a stripe block. A separate rescan invocation may
include K134 in the same graph. The attention inputs follow the scan fields
and K134 receives the local selection views from the producer.

The Worker owns prepared data until completion. Replay retains immutable
inputs and resets the communication state. Rebinding invalidates the old
batch. A replacement of the cache invalidates the old generation before
its first write.

## Resident backbone

MultiLayer grants Scan its exact scratch and the candidate and selection
targets for each generation. The Host registers complete observed headers
as outputs. C++ initializes each new header to -1, including internal
targets, before K138 publishes its live prefix. A rescan borrows L20
candidates read-only and initializes only its new selection headers.
The backbone observes only numeric roots. The long-history probe also reads selected
first-lane replicas. The C1 chain observes all candidate and FA replicas.
