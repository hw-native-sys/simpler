# Tasks, synchronization and temporary storage

Use `#include "orchestration_api.h"` with caller-supplied operands. Check `launch_spec.h`, `host/submission.cpp` and `host/auto_sram.cpp` under `src/wse/runtime/host_build_graph/` and Kernel primitives under `src/wse/platform/include/wse/`. The limits here describe Simpler `07f936505` on WSEsim.

## Choose where to store results and who allocates them

| Use | Storage |
| --- | ------- |
| Host or cross-graph readers, weights and Cache that need stable identity | Allocate physical storage externally or protect the lifetime of borrowed storage. |
| Intermediates shared across Tasks in one graph, incoming shards and managed notifications | Prefer the Graph Pool. The Runtime plans base addresses, live ranges and notification words. |
| Private communication tables, addresses written in advance, scratch space with special alignment or manual reuse | Reserve explicit Workspace. At each C++ level, slice only the authorized range. |
| Consecutive operations on one Core | Prefer registers or Tiles. Write to SRAM only for handoff or coordination. |

**Direct L2.** In `build_hbg_callable` supply distinct `(core, bytes)` pairs covering logical roots and managed notification receivers. A Core selector may read TaskArgs. Each size must be a positive multiple of 4 B. Submission injects private INOUT byte Tensors before Scalars and reclaims them with the Run. Never append them manually. Call `rt_wse_bind_sram(application_tensor_count)` once in Entry before any Task. Use direct Auto Scope and unconditional Tasks with ordinary completion. No Graph recording or manual dependency Scope.

**Grouped L3** has no automatic injection. Use authorized external Views and Kernels with explicit completion protocols. A future scheme might reserve once per Core and hand unused Workspace to the Runtime. No such interface is available. Do not implement or call it.

Reserve explicit Workspace separately. This example adds a `D.INOUT` byte root for one Core before all scalars. Initialize it to zero only if the protocol requires it. Keep the original allocation for release at the end.

```python
(ws_addr,) = mem.alloc_local([core], shape=(budget,), dtype=DataType.UINT8)
worker.copy_to(ws_addr, bytearray(budget))
args.add_tensor(ws_addr.tensor((budget,), DataType.UINT8), T.INOUT)
```

First sum the requirements of all roles by `(device, core)`. The Host sets the budget. Each leaf reports capacity, alignment and special lifetime requirements to its immediate parent. Each parent and leaf uses its own private layout calculation for both sizing and slicing. For a positive power-of-two alignment A, verify the actual base address and rule out overflow in additions and multiplications before computing `begin = (cursor + A - 1) & ~(A - 1)`. Require `begin <= capacity && bytes <= capacity - begin` and check that the indices fit their types. Keep the View alive with `auto scratch = ws.slice(0, begin, begin + bytes);` and pass it to the Task with its actual access direction.

- If A and B need 32 and 64 KiB on the same Core and their lifetimes may overlap, reserve 96 KiB plus padding. Reuse a single 64 KiB region only when you can prove ordering through the last reads and writes, forwarding and in-flight DMA. Tables initialized during graph construction must not overwrite each other even if the Tasks run serially.
- Account for reserved regions, weights, borrowed storage, external destinations, Workspace, Graph Pool, concurrent requests and rounding allocations up to multiples of 128 B. Check contiguous space. Include notification words and peak usage after alignment within the pool. Report physical allocation failure, insufficient explicit budget and excess graph peak usage separately. Include the module, device, Core, required and available bytes, and alignment.
- **Calculate peak Graph Pool usage per Core.** Align explicit Workspace according to the fields and Kernel ABI. The current planner aligns the start of each managed root within the pool to 1024 B and rounds its length up to a multiple of 64 B. See `src/common/host_build_graph/constants.h` for `PACKED_OUTPUT_ALIGN` and `CHIP_ALIGN_SIZE`, and `host/heap_planner.cpp` for the layout algorithm. Start with a conservative estimate by aligning and adding each root in turn. Slices share their root. Two 64 B roots with overlapping lifetimes can occupy offsets 0 and 1024 for a peak of 1088 B. Reserve another 4 B at the end of the receiving Core's pool for each notification counter actually allocated. One counter brings the minimum to 1092 B. Check WSE HBG's `host/auto_sram.cpp` and `runtime/sim_counter_bindings.h`. In `wse_sram.json`, verify `peak + counter_bytes <= bytes` for each Core. Reduce the budget only when live ranges justify it.
- In `f9a76b5ab`, the planner reserves the roots of `DATA_DRIVEN` Tensors, managed cross-Core push destinations and remotely written `AUTO` Tensors for the entire graph. Keep landing ranges disjoint. Notified output Views on one Core can share a counter if they have the same nonempty set of consuming Task and Block pairs and the total bytes fit in `uint32`. Managed transfers keep separate counters. Check the actual allocation and release waits. Arrival alone does not prove writer completion.
- `rt_wse_tensor(core, info, DepMode::AUTO)` has no stable address yet. Do not dereference it. Pass existing destinations for public outputs, shards distributed across Blocks and outputs with notifications. With a managed pool, a single Block and no `block_args`, an internal AUTO temporary on the same Core can also use `op.add_output(info)` where `info` is a named `TensorCreateInfo` object. Keep the submission result and call `result.get_ref(0)` only after checking success. The reference must not escape this Entry invocation. Without a managed pool binding, you cannot directly use logical roots, implicit outputs or framework communication Tasks.

## Set up Blocks and dependencies

- Set `call.launch_spec.set_block_num(n)` and call `launch.placement.emplace_back(core)` once per Block. Filter for the local device with `rt_wse_device_id()` and keep the `local_block → rank` mapping. Identical arguments can use a shared list. When arguments differ by Block, leave Tensors and Scalars out of the shared list and use `launch.block_args.push_back(&blocks[b])`. Give each Block its own shard with the same signature and types. `CoreTaskArgs` cannot be copied or moved. Size the array up front and reserve enough space in the vector that holds the Views. Keep all borrowed objects valid until submission returns. Never pass a temporary slice directly to `add_input`.
- The default mode is `WseKernelMode::MULTI_THREAD`. Set the default number of participating PEs with `launch.thread_num` or select PEs explicitly with `launch.placement.emplace_back(core, std::vector<uint32_t>{1, 3})`. Distinguish physical PE IDs from logical participant indices. `SINGLE_THREAD` must match the registered mode and requires a `thread_num` of 1, no PE list, no synchronization group and no synchronized start. For a synchronized start, `call.launch_spec.set_require_sync_start(true)` requires direct submission of at least two Blocks, each on a distinct Core.
- Leaves call `rt_submit_wse_task(id, call, launch)`. After each binding, group definition, logical Tensor creation, submission or call to a child that can fail, check `if (rt_is_fatal()) return;` before continuing graph construction. Throw an exception for invalid operator inputs. Never silently return success.
- Managed AUTO uses actual accesses to overlapping bytes. Two reads need no ordering. A write followed by a read or a read followed by a write creates an automatic edge. Two write-only accesses require a provable existing path or the framework rejects them. Use `add_inout` only when the operation depends on the old value. Blocks in one Task may share reads or write disjoint shards. Conflicting accesses are forbidden. For new logical destinations and external OUT Tensors, fully write every range before reading it. If a producer writes only a prefix, pass only that prefix. For a dynamic length, you can pass a separate `Count` and pad as the ABI specifies.

When a graph has no pool binding and relies only on the generic TensorMap, the managed AUTO rules for overwriting after a read and for repeated write-only accesses do not apply. See [Verify ordering with and without a pool](migration.md#verify-ordering-with-and-without-a-pool).

## Audit predecessor dependencies

Removing `graph.call` still leaves hidden ordering if `scale` forwards a predecessor list to `set_dependencies`. Here the parent owns `packed`.

```cpp
TaskId done = pack(in, packed);
scale(ScaleInputs{packed.values}, out, std::vector<TaskId>{done});
```

Instead, declare `add_output(packed.values)` in `pack` and `add_input(in.values)` in `scale` on the same View.

```cpp
pack(in, packed);
if (rt_is_fatal()) return;
scale(ScaleInputs{packed.values}, out);
if (rt_is_fatal()) return;
```

Verify producer and consumer byte ranges and completion. This rewrite requires the same written View, ordinary visibility on completion and no other control requirement. Declaring a table leaves an indirectly read shard unprotected. Prove its authorization, order and lifetime first. Report gaps. Never drop edges blindly, invent empty accesses or label a pure write INOUT.

Keep IDs in the smallest scope owning the protocol. For non-data control name the event and failure without it. Use `const auto id = result.task_id(); call.set_dependencies(&id, 1);` on common Task arguments. Retain `id` until submit returns. For communication rounds see `previous_round` below. Never chain all computations or hide predecessors in returned structures.

## Choose a delivery path

**Ordinary producer and a reader on another Core.** Check the ABI first. If the producer cannot write directly with notification, it can write to a local AUTO Tensor. The immediate parent can then submit a framework transfer to an AUTO Tensor on the receiving Core. Each consumer must explicitly read all required branches. A transfer takes one source, one destination and no scalars. You can omit `spec` for contiguous ranges of equal length. The example transfers four rows of 256 B each. Both endpoints need a span of at least 1792 B, and 1024 B actually arrive.

```cpp
CoreTaskArgs tx;
tx.add_input(src);
tx.add_output(dst);
WseCommSpec spec;
spec.rows = 4;
spec.row_bytes = 256;
spec.src_pitch = spec.dst_pitch = 512;
const auto sent = rt_submit_wse_comm_task(tx, spec);
if (rt_is_fatal()) return;
```

Specify pitches in bytes. For a noncontiguous two-dimensional View, the last dimension must be contiguous and the row count, width and pitch must match the transfer. Check every row for bounds and local overlap. The framework selects same-address aliasing, a local copy or a remote write with notification. Remote counters use the receiving Core's pool. Use `next.previous_round = sent.task_id();` only for a valid subsequent remote transfer to the same destination slot in the same graph, with unchanged geometry and all previous reads and forwarding complete. The cumulative thresholds for two consecutive rounds are 1024 and 2048. Guard against `uint32` overflow.

**Direct Kernel writes with notification to a managed remote destination.** Prefer `DepMode::DATA_DRIVEN` for the logical root on the receiving Core. Each contiguous output View has exactly one producing Block. Point `add_output` at that View. Multiple producers may write disjoint slices. A reader's `add_input` waits for every overlapping producer View to arrive in full, even if the reader needs only part of it. Readers with a synchronized start take the union of their waits. The same Task may also have ordinary outputs.

```cpp
// The Kernel includes "tensor.h" and <wse/dma.h>. Use slot for the output index and src for the visible source byte address.
const auto &output = *reinterpret_cast<const Tensor *>(args[slot]);
auto first = wse::write_with_notify(args, output, src, 512);
auto second = wse::write_with_notify(args, output, src + 512, 512, 512);
wse::dma_wait_source(args, first);
wse::dma_wait_source(args, second);
```

Use a reference to the original descriptor and a `uint64_t` source address. The final writes with notification must cover every byte of the 1024 B View exactly once, with no duplicates or gaps. Intermediate writes do not count. Each ticket must have one owner who consumes it exactly once. Use a fresh logical root for each new round. Early arrival releases readers only. It does not authorize overwrite or reclamation. For ordinary AUTO, the producer must meet the completion guarantee before returning and cannot rely on early arrival.

**Private Kernel communication.** Use supported DMA or Collectives. Distinguish enqueue, source release, destination visibility and last use including forwarding. Check Kernel waits against Task start conditions. If A awaits an acknowledgment, notification or barrier from B and B needs A to return before starting, both stall. Private notifications cannot replace managed output notifications. Keep ordinary Tile accesses off remote SRAM. Assess coalescing before choosing a TileOp. Check CellReg layout, alignment, tails, PE assignments and `pipe_sync`. Convert element-based `start_offset` and `strides` to bytes only once for `buffer.addr`.

## Synchronization and collectives

- For a rendezvous within a Core, include `<wse/group.h>` and call `wse::init_block_group(args).sync()`. For an explicit single-device group, collect the ordered `(core, pe)` pairs in a `std::vector<wse::GroupMember>`. Call `rt_define_wse_group(id, members)` before submission, set `launch.group_ids = {id};` at launch and call `wse::init_group(args, id).sync()` in the Kernel. All members must participate in the same rounds. The immediate parent requests shared groups and the Entry coordinates them. Define private groups within the assigned range.
- For a cross-device group in one domain, call `rt_define_wse_domain_group(id, endpoints)` on each device with the same ordered `std::vector<wse::GroupEndpoint>` of (device, core, pe) triples. Submit all participants together in one valid grouped submission. A barrier neither transfers data nor grants remote access.
- Explicit groups must be nonempty with distinct, valid members. Order determines rank. List only previously defined IDs at launch, without duplicates. Logical IDs must be below `WSE_GROUP_COUNT`. Physical slots have additional restrictions on region, membership and duration of use. For single-device rebinding, prove in the graph that every new user follows every old user. Cross-device groups may occupy slots until the entire grouped submission ends. Do not size resources using fixed Core or group counts from an example.
- A Collective has one rank per distinct (device, core) pair. In the leaf, include `<wse/collective_group.h>` and use `wse::CollectiveGroup<N>{rank, members}`. Each Core has a different local rank. Use the same rank order for the member list, root selection and all buffer indices. Collectives alone need no synchronization group ID. Across devices, also register each distinct remote Core with `launch.collective_peers.push_back({device, core})` and verify the authorized windows and how long they remain valid.
- Check `<wse/collective_requirements.h>`. For example, use `auto req = wse::uniform_requirements(N, bytes, wse::allreduce_requirements<float>);`. Follow `req.alignment` when placing the local source, destination, `req.scratch_bytes` of scratch space, `wse::collective_counter_bytes(req.counter_count)` bytes of counters and any extra tables. Fill each `wse::CollectiveBuffer` in order with `src_offset`, `src_bytes`, `dst_offset`, `dst_bytes`, `scratch_offset`, `scratch_bytes`, `notify_offset` and `counter_count`. Offsets are bytes relative to the **application SRAM window of the corresponding Core**, including the start of Workspace within that window. Check ranges, alignment and conversions to `uint32`.
- Before the first send, prepare each Core's tables and zero both `uint32` arrays in full, including arrival words and cumulative receiver thresholds. Give independent operations separate slots. Consume all outstanding DMA tickets before entering a Collective. Typically, PEs write disjoint regions, finish their local pipelines and rendezvous within the Core. Designate one participant to call the primitive from `<wse/collective.h>`, for example `wse::allreduce<float>(args, group, buffers, bytes, wse::ReduceOp::SUM)`, where `buffers` is a `std::array<wse::CollectiveBuffer, N>` in the same rank order. Rendezvous again within the Core and consume the result according to the primitive's guarantees. A local barrier cannot establish that all remote readers have finished.
