# L20 → L24 → L25

The caller supplies an initialized L2 Worker and owns its lifetime. Call
`build` and `deploy` in [program.py](program.py). The returned binding owns
all observations through `close()`. Each invocation uses one graph and a
single final fence. A timed out wait retries the same Run. Unconfirmed
reclamation isolates the Worker and retains the registration and storage.
No output is published after a failed invocation.

Pass the compiled kernel set returned by `build` directly to `deploy`.
The single-layer program omits the plain WO projection. The three-layer
program requires both K101 and K247. Each deployment checks the original
kernel bindings before preparing inputs or registering the graph.

Read-only model images and mutable workspaces occupy separate physical
columns per Core. Each stage starts at a 128-byte boundary. The Entry
checks column bounds and gives kernels only their own slices. Window,
selection, page and expert records belong to the request.

## Shared history and layer boundaries

The graph consumes eight tokens after 1,016 history positions. The caller
supplies each layer's own remote expert results, window and weights.
L20 writes the only GM pool in slot 0. The default layout has 2,383
tensors. C++ initializes the HC frame and K221 masks and assigns the
Indexer Post records consumed by Scan. The chain retains observed weight
rows, candidate lists and selection replicas. Each layer reserves its
16 Attention results for WO. The three-layer test reads fetched records
and lengths on both halves. The single Combine case needs neither.
K pads its BF16 projection in a 17 KiB byte workspace per Core. The compressor
and K132 use slices of the same root for the live prefix and the full tile.
MLA reserves the projected
Query, KV reduction record and Window shard in its workspace. FFN assigns
the HC outputs for Gate and Combine on the HC owner's Core. Each K136
receiver has a 33 KiB budget per layer, including shared expert delivery.
The notification offsets must fit 32 bits. The test captures each K136
receiver Core, landing view (slot 1) and X output (slot 2) at submission.
It matches X to the layer and checks the landing range within that Core's
reservation. After completion it compares the eight 128-byte rows there
with the corresponding half of the packed shared expert result. WO/HC allocates its packed
results, projection scratch and attention views within the remaining
per-Core workspace. Physical remapping changes column participation and
can change the count. The direct path has no scalars or injected SRAM
pool arguments. The table counts Blocks in both deployments,
including sender-only Blocks.

| Layer | Tasks | Default blocks | Remapped blocks | Producer and consumer |
| ----- | ----: | -------------: | --------------: | --------------------- |
| L20 | 23 | 1952 | 2010 | K60 and K132 update the caches, K138 publishes selections and candidate replicas, K134 reads selected records |
| L24 | 21 | 1864 | 1912 | K138 rescores the L20 candidates, K134 reads the new selection |
| L25 | 17 | 1480 | 1526 | K134 uses the accepted L24 selection and L20 pool |
| Full chain | 61 | 5296 | 5448 | One Host submission, one Device dispatch and one final wait |

| Producer and data | Producer device layout | Consumer and access method |
| ----------------- | ---------------------- | -------------------------- |
| L20 `compressed_pool` | Home GM, [1024, 320] U8, one compressed KV per row | L20, L24 and L25 K134 kernels use the same shared home-GM payload |
| `compressed_pages` | 8 U32 values at each of 32 primary readers | L24 and L25 retain the L20 reader tables |
| `split_pages` | 8 U32 values initialized on each of the 120 L24 scan cores at startup | L24 scans read local SRAM directly |
| L20 split K and scales | Cores 0–7 each store [1024, 64] U8 codes and [1024, 4] U8 scales | L24 scan tasks read according to the page table and candidate block positions |
| L20 `combined_k` and `combined_pages` | Cores 0–7 each hold [128, 544] U8 and 8 U32 page IDs | Each record packs eight 64-byte keys followed by eight 4-byte scales. The CPU reindexes this layout independently of the native split cache |
| L20 `candidate_blocks` → `cand_pool` | Eight roots supply I32[2049] headers containing count, logical block IDs and -1 padding | L24 scan reads its local L20 header on all 120 Cores |
| L24 `selected_positions` | One I32[513] record per token, containing count, logical positions, and -1 padding | Scan 138 publishes to 80 FA Cores. L24 and L25 attention kernels share each local replica |

The two K138 producers have distinct selection rows. K134 in L25 consumes
the L24 row on every receiver, including the root. The index basis and page
order must match L20. The main table on Core 6 and the split page tables
are U8 views of little-endian four-byte words. The same allocations support
K and the last Scan or FA read. The Host registers complete candidate and
selection rows as outputs without payloads, including short L20. C++
initializes each new row to -1 before K138 writes the count and live IDs.
L24 only reads the L20 candidate rows. Each layer has a separate K136 receiver
workspace. The three outgoing 1024-byte transfers to a common destination
retain slot order and their shared notification. Each next HC reads both
x and pre-mix only after the preceding Combine barrier.

The single L20 activation case uses the same call sequence through its
first Combine, with 8 history positions and 1,919 tensors. The three-layer
remap test swaps Cores 0 and 119 for Gate, then permutes that mapping
for WO by layer. FFN owners also move. HC retains its original Cores.
That placement has 2,471 tensors. WO attention uses 1,024 bytes per
layer and rank on that path. The default placement keeps BF16[8,64].

## Optional index transform

L24 inherits omitted L20 transform options, then verifies the original
basis. For a transformed graph the only scalar contains L20's mode in
bits 0–1 and L24's mode in bits 2–3 when present. The compiled placement
and the submitted modes must agree. Fixed panels belong to model weights
and add no entry tensors. Each request-mode search in the 1K graph adds
120 native BF16[128,128] columns, ordered by physical Core with L20 first.
K132 borrows the same L20 Core 0 allocation as Post. The single short
L20 graph has one native matrix for K132 and 16 byte-encoded Post inputs,
as in [L20](../../layers/l20_c1_full/spec.md).
