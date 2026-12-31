# l20_c1_full

The caller supplies an initialized L2 Worker and owns its lifetime. Call
`build` and `deploy` in [program.py](program.py). The returned binding owns
all observations through `close()`. Each invocation uses one graph and a
single final fence. A timed out wait retries the same Run. Unconfirmed
reclamation isolates the Worker and retains the registration and storage.
No output is published after a failed invocation.

Read-only model images and mutable workspaces occupy separate physical
columns per Core. Each stage starts at a 128-byte boundary. The Entry
checks column bounds and gives kernels only their own slices. Window,
selection, page and expert records belong to the request.

L20 produces the pool, both index representations and all 120 candidate
headers. K60 and K132 branch from MLA Norm independently of W. K138 waits
for K132 and Post. K134 consumes the local selection after Query gather
and Window replication. Core 6 borrows the valid prefix of the main
table, four bytes for the short request. The separate activation case
uses the [resident graph](../../multilayers/l20_l24_l25/spec.md).

## Independent entry

Short and 128K requests start at positions 8 and 131064, respectively.
Direct requests have 2364 and 2740 tensors, no scalars and no injected pool.
Slot 360 holds the U8 compressed pool with 320 bytes per row.
This entry ends at LocalExperts. The [resident graph](../../multilayers/l20_l24_l25/spec.md)
calls the same layer function and submits K136 for activation delivery.
Position and selection columns store little-endian signed 32-bit values
in four-byte-aligned byte rows. Pages and lengths use unsigned words.
A selection contains a count followed by at most 512 valid IDs.

## Index transform

The direct path has no scalars. For normalized Hadamard, scalar 0 is 1
for a fixed panel or 2 for a request transpose. The history fingerprint
includes the exact matrix bytes. Fused K cannot accept a transform.
Each active Post Core adds an 8192-byte zero tail to its workspace and
the fixed variant adds 32768 bytes to its local model.

For a request, append matrices after the selection columns in increasing
physical Core order. The 16 active short Post Cores read the little-endian
BF16 transpose as U8[32768] at a 64-byte-aligned address. Sender-only
blocks have byte fields in the same K130 slot. The 120 long Post Cores
read native BF16[128,128].

K132 on Core 0 adds 2048 workspace bytes and owns a separate 32768-byte
fixed panel. In request mode its BF16[128,128] matrix precedes the 16 short
Post inputs. In the long case K and the local Post share one native
matrix. Request totals are 2381 and 2860 tensors.

## Short request observations

Gate score rank r maps to Core `30*(r%4)+r//4` on the same Device.
Logical owners in the table follow the original output order.

| End-state tensor | Observed shape per owner | dtype | Logical owner |
| ---------------- | ------------------------ | ----- | ------------- |
| `split_k` | `[128, 64]` | u8 | 0–7 |
| `split_s` | `[128, 4]` | u8 | 0–7 |
| `combined_k` | `[16, 544]` | u8 | 0–7 |
| `compressed_pool` | `[256, 320]` | u8 | Shared home GM |
| `selected_positions` | `[1, 2052]` | u8 | 0, 3, 30, 33, 60, 63, 90, 93 |
| `cand_pool` | `[1, 8196]` | u8 | 0–119, one I32 count and 2048 block IDs per Core |
| `candidate_blocks` | `[1, 8196]` | u8 | 0, 3, 30, 33, 60, 63, 90, 93 |
| `compressed_pages` | `[1, 8]` | u8 | 0 |
| `combined_pages` | `[1, 4]` | u8 | 0 |
| `slot0_result` | `[16, 5120]` | bf16 | 0 |
| `slot1_result` | `[16, 5120]` | bf16 | 30 |
| `slot2_result` | `[16, 5120]` | bf16 | 60 |
| `slot3_result` | `[16, 5120]` | bf16 | 90 |
| `window` | `[256, 544]` | u8 | 0–1, 3–4, 6–7, 9–10, 12–13, 15–16, 18–19, 21–22, 24–25, 27–28, 30–31, 33–34, 36–37, 39–40, 42–43, 45–46, 48–49, 51–52, 54–55, 57–58, 60–61, 63–64, 66–67, 69–70, 72–73, 75–76, 78–79, 81–82, 84–85, 87–88, 90–91, 93–94, 96–97, 99–100, 102–103, 105–106, 108–109, 111–112, 114–115, 117–118 |
| `selected` | `[1, 24]` | u8 | 0–7 |
| `weights` | `[1, 6]` | fp32 | 0–7 |
| `slot0_count` | `[1, 8]` | u8 | 0–23 |
| `slot0_map` | `[16, 8]` | u8 | 0 |
| `slot0_index_[i]` | `[1, 4]` | u8 | 0 |
| `slot0_weight_[i]` | `[1, 1]` | fp32 | 0 |
| `slot1_count` | `[1, 8]` | u8 | 30–53 |
| `slot1_map` | `[16, 8]` | u8 | 30 |
| `slot1_index_[i]` | `[1, 4]` | u8 | 30 |
| `slot1_weight_[i]` | `[1, 1]` | fp32 | 30 |
| `slot2_count` | `[1, 8]` | u8 | 60–83 |
| `slot2_map` | `[16, 8]` | u8 | 60 |
| `slot2_index_[i]` | `[1, 4]` | u8 | 60 |
| `slot2_weight_[i]` | `[1, 1]` | fp32 | 60 |
| `slot3_count` | `[1, 8]` | u8 | 24–25, 54–55, 84–85, 90–119 |
