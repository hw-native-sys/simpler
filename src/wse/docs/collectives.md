# WSE collectives within a GM domain

Plan capacities at compile time. During Host orchestration, write each Core's group
and buffer records to its local SRAM before submitting the task. The kernel reads
these records by const reference. Each rank binds one application
SRAM window. Group ranks select distinct (Device, Core) pairs. Offsets and lengths
are bytes relative to the owning Core's window. Rank 0 is the root for rooted
operations. All ranks agree on member order. Each AllToAllV rank supplies its own arguments. The other operations share a resource table.

## Compile-time resource queries

Include [collective_requirements.h](../platform/include/wse/collective_requirements.h)
alone for planning, or include `wse/collective.h` in a kernel. Query each logical
rank before placing its buffers. No physical mapping, DMA or allocation is needed.

```cpp
#include <wse/collective_requirements.h>

constexpr auto req = wse::allreduce_requirements<double>(80, 0, 2048);
static_assert(req.scratch_bytes == 4064 && req.counter_count == 13);
static_assert(req.alignment == 8);
```

Each function returns `CollectiveRequirements`. Reserve `scratch_bytes` bytes
and `wse::collective_counter_bytes(counter_count)` bytes at `notify_offset`.
For a capacity of N, the first N uint32 words hold DMA arrival counts.
The next N words hold the corresponding receiver-owned cumulative targets.
Use the reserved capacity even when a rank needs fewer than N counters. The common byte alignment
`alignment` is sufficient for the start of every region. Individual counters
remain four bytes apart. Input, output and padding are additional.

| Query | Arguments | Payload meaning |
| ----- | --------- | --------------- |
| `broadcast_requirements`, `reduce_requirements<T>`, `allreduce_requirements<T>` | `n, rank, bytes` | Whole vector |
| `scatter_requirements`, `gather_requirements`, `allgather_requirements`, `reduce_scatter_requirements<T>`, `alltoall_requirements` | `n, rank, bytes` | One block |
| `allgatherv_requirements` | `rank, blocks` | One `DmaLayout<N>` |
| `alltoallv_requirements` | `remote_bytes` | Sum of incoming remote bytes on this rank |

Use the same reduction type as the kernel (default FP32). A variable layout
requires one counter only if this rank receives a nonempty remote block.
The queries size auxiliary storage. Window bounds and actual read/write
conflicts are checked by the primitive where visible. For AllToAllV,
deployment validates conflicts across independent send lists.

For HC FFN each Core reduces 2048 bytes of FP64 data. Ranks 0 through 15
require 4064 bytes and 13 counters, ranks 16 through 63 need 2016 bytes
and 12 counters, and ranks 64 through 79 need only one counter. The
[operator](../../../tests/st/wse/host_build_graph/dsv41/operators/hc_ffn/kernels/orchestration/layout.h)
takes the maximum across all ranks and rounds the scratch stride to 4096 bytes
to preserve its existing 64-byte layout.

## Resource lifetime

Allocate communication buffers and counters before launch. Each rank can
send as soon as its source is ready, even if its peer has yet to subscribe.

| Phase | Responsibility |
| ----- | -------------- |
| Layout | Choose logical ranks, query per-rank requirements and budget space for metadata, data, scratch and counters. |
| Before launch | Bind physical Cores, write the group and buffer records into each local workspace and initialize the counters. |
| Execution | Read the local table and use the reserved ranges directly. DMA makes the payload visible before adding its byte count to the receiver's counter. |

Zero both arrays at deployment before any producer can send. Each receive
advances its own target by the expected remote bytes for that step. For example,
rounds of 192, 192 and 128 bytes wait for 192, 384 and 512 respectively.
The receiver computes the next target from the preceding target so writes
that arrive before subscription still count. Waiting leaves both words intact.
Each slot has a single receiver. Independent operations need disjoint slots.

## Logical rank selection

All ten primitives take a [`wse::CollectiveGroup<N>`](../platform/include/wse/collective_group.h).
Each Core has one logical rank. The Host stores the local rank and the same
ordered array of distinct `{device_id, core_id}` pairs in each Core's SRAM.
The array order determines buffer indices, roots and AllToAllV destinations.
No synchronization Group ID or registration is required.

One thread issues the collective for its Core. The operator must order local
producers before that call and local consumers after it. The group itself
does not elect a thread. WO Input gathers eight heads per group. HC FFN
combines all eight rows in one 80-Core AllReduce across four Devices.
These operators retain the original input synchronization separately.

## Device membership

Bind local SRAM windows as tensor operands. For cross-Device operations,
list the remote Cores needed by this launch once per child. For example,
given an ordered group spanning Devices 4 and 6 in the same GM domain,

```cpp
for (const auto &member : group.members)
    if (member.device_id != rt_wse_device_id())
        launch.collective_peers.push_back(member);
```

The runtime uses this list to publish remote SRAM windows. Rank order comes
from the group in SRAM. Submit the children together. Bind each local application window as a tensor and
keep all sources live through completion. Initialize counters and targets before any child
can send. Each process resolves the physical Device and Core to its own mapping
and adds the corresponding rank's byte offset. DMA writes the payload to peer
SRAM and updates the receiving Core's counter. See the
[interleaved four-Device test](../../../tests/st/wse/host_build_graph/collective/domain.cpp).

The default profile has one Device per GM domain. Use a shared-domain profile
for multiple Devices. A foreign GM read grant does not extend this scope.

## Primitive operands

The kernel calls a named primitive. Each primitive issues DMA operations
directly. For operations other than AllToAllV, supply a C array or `std::array` of P `CollectiveBuffer` records in
group rank order. The group maps each rank to a physical core. The resource
table contains only addresses and capacities. The function selects the operation.

| Functions in namespace `wse` | Arguments in order |
| ---------------------------- | ------------------ |
| `broadcast`, `scatter`, `gather`, `allgather`, `alltoall` | args, group, buffers, payload_bytes |
| `reduce`, `reduce_scatter`, `allreduce` | args, group, buffers, payload_bytes, op |
| `allgatherv` | args, group, buffers, blocks of type `DmaLayout<P>` |
| `alltoallv` | args, group, sends (`const AllToAllVSend *`), count, receive (`AllToAllVReceive`) |

## Local TileOps and peer DMA

The kernel uses PTO TileOps for local SRAM work. For example, Broadcast
copies the root input to its own output with `TLOAD` and `TSTORE`. The root
and intermediate ranks then send from their outputs with `dma_submit`.
A non-root rank waits for its parent's bytes before forwarding.

Reduce, ReduceScatter and AllReduce wait for incoming bytes, load the local
accumulator and the received slice, then apply `TADD`, `TMAX` or `TMIN` and
store the result back. Arithmetic uses the reduction element type, including
FP64 for HC FFN. The order of partner exchanges is unchanged.

Copies use M16 tiles with up to 128 byte columns. A 131-byte copy uses 128
valid columns followed by three. Reductions use M32 tiles with up to 32
rows of one element each, which also supports 64-bit elements. A 132-byte
FP32 reduction uses 32 valid rows followed by one. Neither path pads the
last store.
Only remote writes contribute to notification counters.

## Core-local byte notifications after TSTORE

A WSE Sync Agent (SA) counter belongs to the Core that receives the
payload. Multiple senders can contribute bytes to that Core. Only the
receiver can initialize, reset, subscribe to or wait on its counter.
A broadcast to four receivers therefore needs four keys. Chip-wide
publish/subscribe belongs to a separate synchronization mechanism.

Include [`<wse/sa.h>`](../platform/include/wse/sa.h) in the kernel.
For example, order three ordinary single-Block tasks with explicit
dependencies. The receiver initializes the key on Core 6, a producer
writes from Core 2, and a later task reads the data on Core 6.

```cpp
CoreTaskArgs setup, producer, consumer;
const auto ready = rt_submit_wse_task(0, setup, {.placement = {{6}}}).task_id();
producer.set_dependencies(&ready, 1);
const auto sent = rt_submit_wse_task(1, producer, {.placement = {{2}}}).task_id();
consumer.set_dependencies(&sent, 1);
rt_submit_wse_task(2, consumer, {.placement = {{6}}});
```

Each kernel obtains the same key and its own handle.

```cpp
const auto sa = wse::bind_sa(args);
const auto key = get_kernel_sync_region(args).at(0, 8, 8);
```

```cpp
// Setup on Core 6
sa.init(key);

// Producer on Core 2, after each successful synchronous store to Core 6
sa.publish(key, 64);
sa.publish(key, 128);

// Consumer on Core 6
sa.subscribe(key, 192, 6);
sa.wait(6);  // Both stores are visible. The consumer can now TLOAD.
```

`bind_sa` borrows the Device port from `GlobalContext` and the task and
physical Core IDs from `LocalContext`. Keep the handle within that kernel
invocation. Build the kernel, executor and Platform together.
[Sync start](deployment.md#core-and-pe-placement) remains an explicit launch
choice. SA creates no scheduling dependencies and does not enable sync start.
For concurrent tasks, make sure every producer can run while consumers wait.
A waiter would block a producer scheduled on a later row of the same Core.

| Kernel call | Effect |
| ----------- | ------ |
| `sa.init(key, initial_bytes = 0)` | Allocate a local counter or reset the existing one. Reset only after all producers finish and all events have been consumed. |
| `sa.publish(key, bytes)` | Release earlier stores and add their valid payload bytes. Exclude padding and stride gaps. Overflow leaves the count unchanged. |
| `sa.subscribe(key, expected, event_id)` | Arm a local event for an absolute cumulative byte target. Earlier publications count toward the target. |
| `sa.wait(event_id)` | Wait until the count reaches or exceeds the target, acquire the stores and consume the event. The counter retains its value. |

The Platform owns one [`SyncAgent`](../platform/include/wse/host/sync_agent.h)
per Device Run. Its [`NotificationState`](../platform/include/wse/host/notification_state.h)
binds each key to a [`WseCounterRef`](../platform/include/common/hardware_spec.h)
containing the receiver's Core ID and local counter ID. The graph takes
the first IDs in each [Core's budget](sram.md). Each new SA key takes
one remaining ID on its owner. A reset reuses the same ID. Another
Device or a new Run starts with independent state.

Keys are opaque 8-byte-aligned addresses at or above 4096. The simulator
never dereferences them. Keep distinct keys for independent protocols.
The simulator serializes registration, publication and subscription.
A publication wakes waiters on the destination Core, and each waiter
rechecks its own threshold.

Event IDs 0 through 6 are available. ID 7 is reserved. PEs on one Core share
the slots. Only the subscribing task can consume its event on that Core.
Until consumption, the Core cannot reuse the slot or subscribe again to the
same counter. Different Cores can use the same event ID concurrently. The
executor checks for unconsumed events when the task finishes its last Block
on each Core. This check leaves other tasks' subscriptions and shared counts
intact. Run cancellation wakes all SA waiters. An unsatisfied wait times out
after 15 seconds and leaves the event claimed until Run teardown.

The [teaching kernels](../../../examples/wse/host_build_graph/sa_collectives/kernels/collectives.cpp)
use two ordinary SPMD tasks with one PE per Core. In the
[setup task](../../../examples/wse/host_build_graph/sa_collectives/kernels/setup.cpp),
each receiver initializes its own keys. The communication task depends
on setup and needs no Group or synchronized start. Each sender stores a
4,096-byte FP32 tile in its own slot in the receiver's SRAM. Core 2 waits
for 8,192 bytes from the two producers. In ReduceSum only the root waits
for the three remote tiles.

AllGather and All-to-All copy the local tile synchronously and count
only the three remote contributions. Each AllGather receiver uses a
separate key and four SRAM slots per round. Both rounds wait for 12,288
bytes each. An early second-round write cannot overwrite first-round
data or count toward the first wait.

### Combining DMA and SA on one counter

In the two-producer example, Core 2 initializes one key in the Device's
kernel sync region. Core 0 pushes 4,096 bytes from its local SRAM using
that key. Core 1 writes a separate tile with `wse::tstore_publish`,
which publishes 4,096 bytes on completion. Only Core 2 subscribes. Its
8,192-byte wait covers both contributions in either order.

```cpp
// Core 0 uses <wse/dma.h>. The DMA credits each completed copy.
auto ticket = wse::dma_submit(args, {dst, src, 1, bytes, 0, 0, key});
wse::dma_wait_source(args, ticket);

// Core 1 uses <wse/tstore_with_notify.h> and its own slot on Core 2.
wse::tstore_publish(args, target, tile, key);

// Core 2 waits for both producers before reading either slot.
const auto sa = wse::bind_sa(args);
sa.subscribe(key, 8192, 6);
sa.wait(6);
```

[`wse::tstore_publish`](../platform/include/wse/tstore_with_notify.h)
binds the sender's SA from `args` and calls `pto::TSTORE_WITH_NOTIFY`.
Pass a PTO destination view and the receiver's registered SA key.
The sender needs no DMA ticket or separate publish. For a graph-managed
Tensor, use [`wse::tstore_with_notify`](sram.md#data-driven-kernel-outputs)
and let the graph bind the counter.

Both paths publish once after the synchronous LINX CPU store succeeds
when notification is enabled. Only the valid rectangle contributes
bytes, excluding stride gaps and inactive elements.
The helper rejects sub-byte Tile types before calling `TSTORE`. The LINX
CPU backend reads the destination byte for each 4-bit update, even with
an even element count. Remote writes must be push-only. Pack each pair
of 4-bit values locally into a `uint8_t` Tile and use a byte destination
view. For 32 FP4 values, publish and wait for 16 bytes.
A rejected store publishes nothing. A publication error does not undo a
completed store. Do not call `sa.publish` again for these bytes. Local
copies in the examples use ordinary `pto::TSTORE` and contribute zero bytes.

The key identifies the receiving Core's SA counter. The engine checks
the owner and reserves the payload bytes before accepting the request.
Pending DMA prevents a reset and counts toward the uint32 limit.
Only bytes already copied count toward the wait. Publishing the same
DMA bytes again would double count them. The sender must still consume
its source ticket.

A [raw DMA counter](sram.md#write-with-notify-and-receiver-subscriptions)
uses a word in the destination SRAM and a `dma_wait_notify` wait.
Use that path for transfers across Devices. SA keys belong to one Device Run.

Run the examples from the repository root after building `wsesim`.

```bash
python examples/wse/host_build_graph/sa_collectives/run.py
```

## Butterfly AllReduce

### 1. Choose the logical group and plan each SRAM window at compile time

The example fixes ranks 0 through 7 before sizing the buffers. Eight ranks
require three butterfly steps per phase. Physical Core IDs can be bound later.

Each rank sums 128 KiB of FP32 data. Scratch receives 64, 32 and 16 KiB
in consecutive ReduceScatter steps. AllGather writes directly to the output.
Each step has one arrival word and one target. Data, scratch and counters use 368 KiB plus 48 bytes. The table below needs another 324 bytes per Core.

```cpp
#include <wse/collective_group.h>
#include <wse/collective_requirements.h>
#include <cstring>

inline constexpr uint32_t INPUT_BYTES   = 128 * 1024;
inline constexpr uint32_t OUTPUT_BYTES  = INPUT_BYTES;
inline constexpr auto REQ = wse::allreduce_requirements<float>(8, 0, INPUT_BYTES);
inline constexpr uint32_t SCRATCH_BYTES = REQ.scratch_bytes;
inline constexpr uint32_t COUNTER_COUNT = REQ.counter_count;

inline constexpr uint32_t SRC_OFFSET     = 0;
inline constexpr uint32_t DST_OFFSET     = SRC_OFFSET + INPUT_BYTES;
inline constexpr uint32_t SCRATCH_OFFSET = DST_OFFSET + OUTPUT_BYTES;
inline constexpr uint32_t NOTIFY_OFFSET  = SCRATCH_OFFSET + SCRATCH_BYTES;
inline constexpr uint32_t TOTAL_BYTES    = NOTIFY_OFFSET + wse::collective_counter_bytes(COUNTER_COUNT);
static_assert(TOTAL_BYTES == 376880);
```

### 2. Reserve space for the local table

The shared layout header defines the table type and its offset. The Host fills
the records after binding the physical Cores. The same layout works for an
asymmetric deployment when the Host fills each record from its owner's offsets.

```cpp
struct AllReduceTable {
    wse::CollectiveGroup<8> group;
    std::array<wse::CollectiveBuffer, 8> buffers;
};
inline constexpr uint32_t TABLE_OFFSET = TOTAL_BYTES;
static_assert(TABLE_OFFSET % alignof(AllReduceTable) == 0);
inline constexpr uint32_t WINDOW_BYTES = TABLE_OFFSET + sizeof(AllReduceTable);
static_assert(WINDOW_BYTES == 377204);
```

### 3. Bind Cores and construct the records on the Host

Reserve at least `WINDOW_BYTES` in each application window. This example uses
identical offsets on Cores 1, 3, 5, 7, 9, 11, 13 and 15 in rank order.

```cpp
AllReduceTable table{};
for (unsigned r = 0; r < 8; ++r) {
    table.group.members[r] = {rt_wse_device_id(), 2 * r + 1};
    table.buffers[r] = {SRC_OFFSET, INPUT_BYTES, DST_OFFSET, OUTPUT_BYTES,
                        SCRATCH_OFFSET, SCRATCH_BYTES, NOTIFY_OFFSET, COUNTER_COUNT};
}
```

### 4. Install one copy per Core before the first launch

Set each local rank and clear only the arrival and target words. Replays reuse
the table and advance the counters. Reinitialize on a fresh deployment after
all previous users have retired.

```cpp
for (unsigned r = 0; r < 8; ++r) {
    table.group.local_rank = r;
    auto base = rt_wse_local_sram(table.group.member(r).core_id).base;
    std::memset(reinterpret_cast<void *>(base + NOTIFY_OFFSET), 0,
                wse::collective_counter_bytes(COUNTER_COUNT));
    std::memcpy(reinterpret_cast<void *>(base + TABLE_OFFSET), &table, sizeof(table));
}
```

### 5. Read the local table and call AllReduce

The kernel includes `wse/collective.h` and the shared layout header.
Rank 0 resolves rank 4 to Core 9 and uses `table.buffers[4]` for its scratch and counters.

```cpp
void reduce_core(int64_t *args, uint64_t base) {
    const auto &table = *reinterpret_cast<const AllReduceTable *>(base + TABLE_OFFSET);
    wse::allreduce(args, table.group, table.buffers, INPUT_BYTES, wse::ReduceOp::SUM);
}
```

The [test orchestration](../../../tests/st/wse/host_build_graph/collective/layout.h)
also prepares subgroup records, sparse layouts and per-rank AllToAllV descriptors.
The [managed DMA handoff test](../../../tests/st/wse/host_build_graph/write_notify/progress/kernels/mixed.cpp)
uses a graph-allocated scratch tensor. The Host stores relative offsets in SRAM.
Once the graph has assigned the tensor address, the kernel adds its offset to
the destination and notification fields in a local copy.

Each buffer record contains the source offset and capacity, destination offset
and capacity, scratch offset and capacity, then counter offset and count.
Source, destination, scratch and counters must be disjoint. Reductions default to FP32.
Pass an explicit element type as the first template argument and select
`ReduceOp::SUM`, `ReduceOp::MAX` or `ReduceOp::MIN` as the last operand.
The implementation chooses the XOR order. Floating-point rounding depends
on that order.

| Stage | Partner | Received KiB | Local counter index | Destination |
| ----- | ------- | ------------ | ------------------- | ----------- |
| R0 | rank XOR 4 | 64 | 0 | scratch + 0 KiB |
| R1 | rank XOR 2 | 32 | 1 | scratch + 64 KiB |
| R2 | rank XOR 1 | 16 | 2 | scratch + 96 KiB |
| G2 | rank XOR 1 | 16 | 5 | missing output slice |
| G1 | rank XOR 2 | 32 | 4 | missing output slice |
| G0 | rank XOR 4 | 64 | 3 | missing output slice |

ReduceScatter halves the current slice on element boundaries. Each partner
submits the discarded half directly to its peer's scratch with the peer's
counter address. It waits for its own counter, folds the received bytes into
the retained half and consumes its outgoing ticket. AllGather reverses the
pairs and writes the missing slices directly into each peer's output.

For P ranks, use one XOR bit per level of the largest power of two M at most P.
Surplus rank M+i sends its input to rank i before the butterfly and receives
the result from i afterwards. Reserve one additional full input and one
additional counter on rank i, and one result counter on rank M+i. For uneven
splits each stage reserves the larger half rounded up to a whole element.

## Shared butterfly topology

Seven operations select partners with `rank ^ bit`. A rooted operation uses
one direction of each pair. AllGather, ReduceScatter and AllReduce exchange
both ways. The table shows eight ranks. B denotes `payload_bytes`. Counts are
in units of B and describe one active transfer per direction at each step.

| Operation | XOR bits | Transfer sizes | Maximum counters per rank |
| --------- | -------- | -------------- | ------------------------- |
| Broadcast | 4, 2, 1 | 1, 1, 1 | 1 |
| Scatter | 4, 2, 1 | 4, 2, 1 | 1 |
| Gather | 1, 2, 4 | 1, 2, 4 | 3 |
| Reduce | 1, 2, 4 | 1, 1, 1 | 3 |
| AllGather | 1, 2, 4 | 1, 2, 4 | 3 |
| ReduceScatter | 4, 2, 1 | 4, 2, 1 | 3 |
| AllReduce | 4, 2, 1 then 1, 2, 4 | 1/2, 1/4, 1/8 then 1/8, 1/4, 1/2 | 6 |

For Broadcast and Reduce, B is the whole vector. For Scatter, Gather,
AllGather and ReduceScatter, B is one rank's block. Rank order fixes the bit sequence
so each transfer covers a contiguous interval.

Broadcast and Scatter start at rank 0. In an eight-rank group, rank 0 sends
to 4, then ranks 0 and 4 send to 2 and 6, then even ranks send to odd ranks.
Gather and Reduce reverse these edges. A rank waits only for its own inputs.
Missing ranks are pruned. Each non-root receives once on the outward path.
Each child has a separate counter on the inward path.

- Broadcast relays from the output. Scatter and Gather require non-root
  intermediates to reserve scratch for their subtree, including their own
  block. Rank r covers min(lowest set bit of r, P minus r) blocks.
- Reduce needs one B-byte accumulator and one B-byte slot per child.
- AllGather doubles the interval in the output. ReduceScatter halves it in
  scratch. For power-of-two groups, ReduceScatter reserves P blocks for the
  accumulator and P minus one blocks for stage inputs.

For AllGather and ReduceScatter with P greater than M, the first P minus M
adjacent pairs each form one logical rank. The even member represents both
blocks, preserving rank order. Its extra counter tracks the odd member's
initial contribution. The odd member waits on one counter for its final
result. ReduceScatter representatives need room for the P-block accumulator,
the retained interval at each level and a further P blocks if paired.

## Direct exchanges

All three direct exchanges use one unicast DMA per nonempty remote block.
AllToAll sends one B-byte block per destination and receives in source order.
AllGatherV uses a `DmaLayout<P>` with one block
`blocks[source]` for every destination. Each block gives source and
destination displacements and a byte length. Zero lengths skip the transfer.
Source and destination capacities may overlap if actual reads and writes
are disjoint. Capacities must fit the window and stay clear of scratch and counters.

### AllToAllV with per-rank arguments

Deployment gives each Core its own nonempty sends and one receive record.
Offsets are bytes from the respective application SRAM bases. For example,
rank 0 sends two blocks to rank 1. The destination counter is at offset 64 and its target at 68
on rank 1. Other ranks have no work in this example.

```cpp
if (group.rank() == 0) {
    // Destination rank, local source, peer destination, bytes, peer counter.
    const wse::AllToAllVSend sends[] = {{1, 128, 256, 32, 64}, {1, 160, 320, 16, 64}};
    wse::alltoallv(args, group, sends, 2, {});  // Drain source tickets only.
} else if (group.rank() == 1) {
    wse::alltoallv(args, group, nullptr, 0, {64, 48});  // Wait once for 32 + 16 bytes.
} else {
    wse::alltoallv(args, group, nullptr, 0, {});
}
```

A rank can send and receive in the same call.
Self copies use TileOps and contribute zero notification bytes.

Before launch, verify that all remote sends to a receiver name its one
aligned counter and sum to the current round's `remote_bytes`. Check all
incoming writes, including self copies, against each other, live sources
and both notification words. Reads may repeat. The primitive checks the supplied
list and window bounds locally. It cannot detect conflicts with another
rank's list or a mismatched threshold. A wrong threshold can cause early
completion or an indefinite wait.

## Completion and reuse

All primitives share the issuer's two slots with ordinary DMA.
Consume every earlier ticket on that thread with `dma_wait_source` before entry.
Even a completed transfer holds a slot until its ticket is consumed. WSESim
rejects a busy caller before it makes a local copy or submits DMA.
This is a local check. It does not synchronize peers or roll back their writes.

Each primitive blocks until this rank's output is available and its own tickets have
been consumed. No operation calls a group barrier. A receiver may subscribe
after the write arrives. WSESim bounds each collective notification wait
to 15 seconds even without a registered synchronization Group. The [DMA API](sram.md#write-with-notify-and-receiver-subscriptions)
distinguishes local source reuse from incoming data visibility.

Replay keeps the same SRAM and advances the targets without a Host upload.
The caller must order successive uses so later writes cannot count toward
an earlier round or overwrite data still in use. Retire all producers, DMA
updates and consumers before resetting or releasing the state. Redeploy
before a cumulative target would exceed `UINT32_MAX`. An out-of-range
subscription fails and does not reset the channel. Discard the deployment
after a failed or cancelled run that may have partially advanced it.

WSESim validates the group, windows,
capacities, counter counts and write ranges visible to the caller before issuing DMA. See the [test layouts](../../../tests/st/wse/host_build_graph/collective/layout.h)
for independent invocations and asymmetric offsets.

## Building and deploying WSE components

Rebuild and deploy the Runtime, orchestration libraries, PE Executor and kernels
together. Start a fresh Worker with the new binaries and replace any cached
callables. The launch descriptor includes the kernel thread mode and remote
collective members.
Each counter slot needs eight bytes for the arrival and target words.

WSE registration checks the orchestration entry, context binding and cleanup
exports. DeviceRunner loads `wse_create_run_with_gm_windows`. The kernel loader
checks the simulator family and resolves `kernel_entry`. Multi-thread kernels
also require `wse_linx_bind_kernel`.
These interfaces have no version suffix or fallback.
