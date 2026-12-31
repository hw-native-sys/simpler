# l25_c1_reuse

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

L25 reads L20's original pool and the latest L24 selection. The standalone
entry takes CPU or archived predecessor IDs. In the combined graph all 80
local headers remain in their L24 allocations through K134. Gate dispatch
and all four expert outputs are observable. The layer never rescans.

## Independent entry

Short and 128K requests start at positions 8 and 131064, respectively.
They have 1995 and 2091 tensors, no scalars and no injected pool.
Slot 360 holds the U8 compressed pool with 320 bytes per row.
This entry ends at LocalExperts. The [resident graph](../../multilayers/l20_l24_l25/spec.md)
calls the same layer function and submits K136 for activation delivery.
Position and selection columns store little-endian signed 32-bit values
in four-byte-aligned byte rows. Pages and lengths use unsigned words.
A selection contains a count followed by at most 512 valid IDs.

## Short request observations

Gate score rank r maps to Core `30*(r%4)+r//4` on the same Device.
Logical owners in the table follow the original output order.

| End-state tensor | Observed shape per owner | dtype | Logical owner |
| ---------------- | ------------------------ | ----- | ------------- |
| `slot0_result` | `[16, 5120]` | bf16 | 0 |
| `slot1_result` | `[16, 5120]` | bf16 | 30 |
| `slot2_result` | `[16, 5120]` | bf16 | 60 |
| `slot3_result` | `[16, 5120]` | bf16 | 90 |
| `window` | `[256, 544]` | u8 | 0–1, 3–4, 6–7, 9–10, 12–13, 15–16, 18–19, 21–22, 24–25, 27–28, 30–31, 33–34, 36–37, 39–40, 42–43, 45–46, 48–49, 51–52, 54–55, 57–58, 60–61, 63–64, 66–67, 69–70, 72–73, 75–76, 78–79, 81–82, 84–85, 87–88, 90–91, 93–94, 96–97, 99–100, 102–103, 105–106, 108–109, 111–112, 114–115, 117–118 |
| `selected` | `[1, 24]` | u8 | 0–7 |
| `weights` | `[1, 6]` | fp32 | 0–7 |
| `slot0_count` | `[1, 8]` | u8 | 0–23 |
| `slot0_expert_input_q` | `[16, 5120]` | u8 (E4M3) | 0–23 |
| `slot0_expert_input_s` | `[16, 160]` | u8 (E8M0) | 0–23 |
| `slot0_map` | `[16, 8]` | u8 | 0 |
| `slot0_index_[i]` | `[1, 4]` | u8 | 0 |
| `slot0_weight_[i]` | `[1, 1]` | fp32 | 0 |
| `slot1_count` | `[1, 8]` | u8 | 30–53 |
| `slot1_expert_input_q` | `[16, 5120]` | u8 (E4M3) | 30–53 |
| `slot1_expert_input_s` | `[16, 160]` | u8 (E8M0) | 30–53 |
| `slot1_map` | `[16, 8]` | u8 | 30 |
| `slot1_index_[i]` | `[1, 4]` | u8 | 30 |
| `slot1_weight_[i]` | `[1, 1]` | fp32 | 30 |
| `slot2_count` | `[1, 8]` | u8 | 60–83 |
| `slot2_expert_input_q` | `[16, 5120]` | u8 (E4M3) | 60–83 |
| `slot2_expert_input_s` | `[16, 160]` | u8 (E8M0) | 60–83 |
| `slot2_map` | `[16, 8]` | u8 | 60 |
| `slot2_index_[i]` | `[1, 4]` | u8 | 60 |
| `slot2_weight_[i]` | `[1, 1]` | fp32 | 60 |
| `slot3_count` | `[1, 8]` | u8 | 24–25, 54–55, 84–85, 90–119 |
| `slot3_expert_input_q` | `[16, 5120]` | u8 (E4M3) | 24–25, 54–55, 84–85, 90–119 |
| `slot3_expert_input_s` | `[16, 160]` | u8 (E8M0) | 24–25, 54–55, 84–85, 90–119 |
