---
name: wse-collective-migration
description: Migrate or review kernel-managed inter-core communication in Simpler WSE operators, including DSV41, DMA Write with Notify, cross-Device groups and barrier removal. Use when replacing legacy peer, exchange or allreduce paths while preserving local TileOps. Preserve TopK and KV-cache index exchange and the existing WO Input and HC FFN startup reads.
---

# Migrate WSE inter-core communication

Apply this guide when an InCore kernel manages its own communication. Leave transfers between independent tasks under Simpler orchestration so the scheduler can choose when to send and when to wait.

Replace every in-scope data exchange between distinct WSE cores, including across devices, with the platform collective API. Preserve the original operator everywhere else. For review or analysis requests, produce findings without editing files.

## Establish the migration boundary

Start from the original operator and its actual callers, including the layer, orchestration and deployed buffer bindings. Migrate the original operator in place, preserving its entry points. Integrate the original single-operator cases, orchestration, program bindings and layer callers. Remove superseded `*_collective` operators and case directories after accounting for unique coverage. Keep the independent CPU golden and standalone primitive tests. Remove obsolete communication paths only after checking consumers, including fused layers and generated code. Avoid parallel algorithms and copied compute bodies.

Trace each communication path through its helpers. For every transfer, determine the source and destination `(device_id, core_id)`, actual byte ranges, ordering, reduction and first consumer. Record which path is local, collective or exempt. Look through indirect calls, address tables, GM staging and deployment plans. Search terms include `publish_rows`, `sum_in_place`, `gather_segments`, `gather_rows`, `allgather_inplace`, `copy_bytes`, `peer_address`, `TLOAD`, `TSTORE` and direct DMA calls.

| What the transfer does | Required action |
| ---------------------- | --------------- |
| Moves data within one core, including between its PEs | Keep the original local implementation, helper, tile type, PE partition and synchronization. |
| Exchanges TopK results or KV-cache indices | Preserve the existing path. Identify the exact payload and call site. |
| Reads the initial WO Input or HC FFN tensors | Keep the original remote reads and input synchronization. |
| Moves any other payload between cores | Use the collective API, including one-to-one, sparse, same-device and cross-device transfers. |
| Mixes local processing, exempt metadata and cross-core payloads | Isolate the transfer at the narrowest boundary. Preserve the local work and exempt path. |

Apply exemptions to the specific data being exchanged. K/V tensors, cache contents, writeback payloads, activations and partial sums remain in scope even when indices select their addresses. An operator name, integer dtype or proximity to TopK does not establish an exemption.

## Preserve the computation

- Keep local math, precision, reduction order required by the reference, tiling, packing, transpose, unpacking, PE ownership, local barriers and output layout. Leave unrelated phases, validation, host I/O and CPU golden logic intact.
- Keep local calls to `common/` helpers, including `exchange::copy_bytes` and `peer::copy_bytes`. Trace the pointers before deciding. Never replace local TileOps with `memcpy`, `memmove`, scalar loops or a new DMA path just to remove a helper dependency.
- Limit supporting changes to what the exchange needs, such as group membership, per-rank SRAM windows, communication storage, launch arguments and completion dependencies. Check remaining consumers before removing legacy code. Leave shared helpers used elsewhere intact.
- When a primitive cannot express the original placement or aliasing, first try communication-only staging or a sequence of collectives that preserves the producer and consumer contracts. Report any unavoidable change outside this boundary before expanding scope.

### WO Input regression example

Under `tests/st/wse/host_build_graph/dsv41/`, inspect `operators/wo_input/kernels/incore/kernel.cpp` and `common/exchange/rows.h`. Compare the original packet reads through `exchange::gather_rows` with the current `wse::allgather` and `unpack_wo_heads`. Preserve the local producer, the PE rendezvous before consumption and the two local copies per token and head.

```cpp
exchange::copy_bytes(codes_base + 4096 * t + 512 * h, packet + 4224 * h + 512 * t, 512);
exchange::copy_bytes(scales_base + 128 * t + 16 * h, packet + 4224 * h + 4096 + 16 * t, 16);
```

These copies use the M16 TileOp path in `common/peer.h`. `common/exchange/segments.cpp` can pass a peer address into the same copy helper. Migrate that remote data flow. A blanket replacement of `exchange::` calls would lose the WO TileOps.

## Select and bind the collective

Read the checkout's `src/wse/platform/include/wse/collective.h` and `dma_types.h`. Match actual data flow, including self contributions and group order.

| Data flow | Primitive |
| --------- | --------- |
| One root sends identical data or distinct equal slices | Broadcast or Scatter, respectively |
| Equal blocks concatenate at one root or every rank | Gather or AllGather, respectively |
| Each sender replicates one variable block at the same relative displacement on all receivers | AllGatherV |
| Elementwise reduction delivered to one root, all ranks or sharded owners | Reduce, AllReduce or ReduceScatter, respectively |
| Per-destination blocks, equal and packed or variable and sparse | AllToAll or AllToAllV, respectively |

Preserve the original root and owner mapping. Account for rank-zero rooted primitives and the actual source order before changing group order. A helper such as `gather_segments` can implement several patterns. Determine whether all destinations receive the same data.

Read [the collective contract](../../../src/wse/docs/collectives.md) and trace the caller through deployment, orchestration and the kernel.

1. Build a `wse::CollectiveGroup<N>` per Core with its local rank and distinct ordered (Device, Core) pairs. Bind local SRAM windows as operands. Across Devices in one GM domain, list each remote Core once in `launch.collective_peers` and submit the children together. Before upload, verify that deployment device IDs match Worker child order. Check domain configuration and actual physical placement. Do not infer a peer address from the sender's local layout.
2. Query per-rank scratch bytes, counter count and alignment at compile time with `wse::<primitive>_requirements` (for example, `wse::allreduce_requirements<double>(n, rank, bytes)`). For a uniform layout reserve the maxima across all ranks. Except for AllToAllV, provide one `CollectiveBuffer` per rank with byte offsets and capacities for source, destination, scratch and notification counters. Reserve `wse::collective_counter_bytes(counter_count)` bytes for the arrival words and cumulative targets. Include the arena offset once. Account for live inputs, disjoint writes, intermediate buffers and surplus ranks. Give send-only ranks zero receive capacity when appropriate. Check bounds in the layout and deployment plan. Leave platform checks in the primitive.
3. Call the named primitive directly, for example `wse::allreduce<double>(args, group, buffers, bytes, wse::ReduceOp::SUM)`. Use the actual accumulator precision. Preserve rounding boundaries and check any changed summation order against the existing reference. Do not replace the collective with raw peer reads, GM relays or a private DMA protocol.
4. For AllGatherV use one `DmaLayout` block per source. For AllToAllV pass only the calling rank's `AllToAllVSend` list, count and `AllToAllVReceive`. Each send gives destination rank, local source offset, destination offset, bytes and destination counter offset. Validate disjoint writes across all senders and against live sources and counters at deployment. Sum incoming remote bytes per destination, excluding local copies. Use `alltoallv_requirements(remote_bytes)` and wait once per receiver. Give send-only and idle ranks zero receive bytes.

## Replace barriers with data dependencies

- Draw the original per-Core tasks, their producer and consumer edges, phase completion dependencies, synchronized starts and group barriers. Identify the last local reader of each outgoing buffer and the first consumer of each incoming slice.
- Allocate receive buffers and initialize counters and targets to zero before the first send. Use distinct counters for butterfly steps. Reuse only after the prior invocation and all consumers finish, or allocate disjoint resources for overlapping calls. Never clear a live receive counter in a late-starting kernel.
- Consume all outstanding DMA tickets on the calling PE with `dma_wait_source` before entering a collective. Completed tickets still occupy slots.
- The primitive issues unicast DMA writes directly into peer SRAM. Internally `dma_wait_notify` checks local incoming bytes and `dma_wait_source` consumes an outgoing ticket. Return guarantees local completion only. A peer can still be executing. No separate release or per-peer ready handshake is needed.
- Remove `sync_start`, `group.sync()` and phase boundaries only where these dependencies cover their purpose. Fuse communication phases when safe. Keep unrelated task dependencies and any necessary PE rendezvous. Report a remaining dependency that cannot be expressed safely.
- Prepare complete buffer records and Core membership during Host deployment. Designate one issuing thread per Core and synchronize local producers and consumers. For WO Input and HC FFN, allocate I/O first. The standalone entry or the enclosing layer then distributes the remaining contiguous SRAM per Core and resets each workspace marker. C++ orchestration plans computation intermediates and collective resources in that workspace, checks capacity and builds tables in SRAM on first use. Keep layout queries out of Python. The collective library advances cumulative targets across replay. Keep the input Group barriers until data dependencies are handled separately. Retire all users and reinitialize both arrays before 32-bit overflow.
- WO Input and HC FFN retain their input reads and existing synchronized starts. Keep the 16 and 20 Blocks per Device and their input barriers. Do not launch extra source Blocks for these two input paths.
- In WO Input, keep the upstream resident input bindings. PE 0 runs AllGather on each eight-head group. Preserve three local Block barriers around shared buffers. In HC FFN each thread owns two rows. Widen FP32 partials to FP64, issue one 2,048-byte AllReduce per Core over all 80 Cores, then round once before normalization. Check the 16 surplus ranks as well as the 64 butterfly ranks.

## Verify the boundary

1. Review the diff against the original, including unchanged helpers reached by new arguments. For each remaining remote path, provide evidence of a collective or a scoped exemption. Identify any unconverted path explicitly.
2. Inspect removed local copies, TileOps and barriers, plus newly added byte copies in kernels and helpers. Restore any accidental substitutions before reporting success. Confirm local PE work did not move to a serial root loop.
3. Check counters per rank and step, including sparse or self transfers. Repeat with reused storage, nonzero arena offsets and remapped owners when applicable.
4. Run the affected operator on WSESim against its independent CPU golden. Exercise applicable same-device and cross-device paths, uneven or zero blocks, owners and writeback. Trace the affected layer callers and run their precision checks. For Window QKV check the original Q/KV entry and all replicas, for K check owner selection and cache writeback, for WO check input redistribution, and for Engram check lookup and statistics. Confirm the intended cases actually ran, including manual cases when needed.
5. Report the original call, endpoints, replacement, preserved local operations, exceptions, checks run and remaining gaps. Distinguish local results from remote CI. Do not infer migration coverage from a green test alone.
