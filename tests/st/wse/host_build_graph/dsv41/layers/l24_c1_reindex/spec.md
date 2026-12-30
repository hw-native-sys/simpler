# l24_c1_reindex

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

L24 verifies L20's projection basis and rescans its block IDs against
the split cache with new projections. It leaves the main pool untouched.
The standalone entry takes eight replicas of each split field. In a
combined graph it borrows L20's columns and publishes a new selection
for the following reuse layers.

## Independent entry

Short and 128K requests start at positions 8 and 131064, respectively.
Direct requests have 2315 and 2699 tensors, no scalars and no injected pool.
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

Reindex checks the exact L20 basis before any upload. Its request totals
are 2331 and 2819 tensors. A different basis requires a new history.

## Short request observations

Gate score rank r maps to Core `30*(r%4)+r//4` on the same Device.
Logical owners in the table follow the original output order.

| End-state tensor | Observed shape per owner | dtype | Logical owner |
| ---------------- | ------------------------ | ----- | ------------- |
| `selected_positions` | `[1, 2052]` | u8 | 0, 3, 30, 33, 60, 63, 90, 93 |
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
