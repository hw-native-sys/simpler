# WSE collectives within a GM domain

Declare a static resource table in the kernel's layout header. Each rank binds one application
SRAM window. Group ranks select distinct (Device, Core) pairs. Offsets and lengths
are bytes relative to the owning Core's window. Rank 0 is the root for rooted
operations. All ranks agree on member order. Each AllToAllV rank supplies its own arguments. The other operations share a resource table.

## Compile-time resource queries

Include [collective_requirements.h](../platform/include/wse/collective_requirements.h)
alone for planning, or include `wse/collective.h` in a kernel. Query each logical
rank before placing its buffers. No physical mapping, DMA or allocation is needed.

```cpp
#include <wse/collective_requirements.h>

constexpr auto req = wse::allreduce_requirements<double>(80, 0, 512);
static_assert(req.scratch_bytes == 1016 && req.counter_count == 13);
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

For HC FFN each PE reduces 512 bytes of FP64 data. Ranks 0 through 15
require 1016 bytes and 13 counters, ranks 16 through 63 need 504 bytes
and 12 counters, and ranks 64 through 79 need only one counter. The
[operator](../../../tests/st/wse/host_build_graph/dsv41/operators/hc_ffn/kernels/orchestration/layout.h)
takes the maximum across all ranks and rounds the scratch stride to 1024 bytes
to preserve its existing 64-byte layout.

## Resource lifetime

Allocate communication buffers and counters before launch. Each rank can
send as soon as its source is ready, even if its peer has yet to subscribe.

| Phase | Responsibility |
| ----- | -------------- |
| Layout | Define per-rank byte offsets and capacities for source, destination, required scratch and counters in the static table. |
| Before launch | Bind each Core's SRAM window, reserve the ranges and establish how counters will be initialized. |
| Execution | Use the reserved ranges directly. DMA makes the payload visible before adding its byte count to the receiver's counter. |

Zero both arrays at deployment before any producer can send. Each receive
advances its own target by the expected remote bytes for that step. For example,
rounds of 192, 192 and 128 bytes wait for 192, 384 and 512 respectively.
The receiver computes the next target from the preceding target so writes
that arrive before subscription still count. Waiting leaves both words intact.
Each slot has a single receiver. Independent operations need disjoint slots.

## Logical rank selection

The DSv4.1 operators retain their existing input reads, synchronized starts
and registered PE membership. The Host precomputes the parent indices in
logical rank order and each rank's buffer offsets and capacities.
`wse::GroupRanks<N>{group, indices, first}` selects parent rank
`first + indices[i]` for logical rank `i`. The optional base defaults to zero.
WO Input selects eight PE 0 members on one Device. HC FFN selects the same
PE lane on 80 Cores across four Devices. The selection consumes no Group ID
and has no barrier. Both operators read the buffer records directly from SRAM.

## Device membership

All ten primitives accept local and cross-Device groups. Use `rt_define_wse_group`
for local pairs. For a cross-Device invocation, each participating child declares
the same ordered physical endpoints and binds the group to its local launch.

```cpp
// With four Devices per GM domain, Devices 4 and 6 share a domain.
rt_define_wse_domain_group(0, {{6, 1, 0}, {4, 1, 0}});
launch.group_ids = {0};
```

Submit the children together. Bind each local application window as a tensor and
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

## Butterfly AllReduce

### 1. Choose the logical group and plan each SRAM window at compile time

The example fixes ranks 0 through 7 before sizing the buffers. Eight ranks
require three butterfly steps per phase. Physical Core IDs can be bound later.

Each rank sums 128 KiB of FP32 data. Scratch receives 64, 32 and 16 KiB
in consecutive ReduceScatter steps. AllGather writes directly to the output.
Each step has one arrival word and one target. Each window needs 368 KiB plus 48 bytes.

```cpp
#include <wse/collective.h>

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

### 2. Build the resource table at compile time

These eight ranks use identical offsets in separate windows. For asymmetric
layouts, fill the table by rank and size each window independently.

```cpp
inline constexpr auto buffers = [] {
    std::array<wse::CollectiveBuffer, 8> table{};
    for (auto &b : table) {
        b = {SRC_OFFSET,     INPUT_BYTES,
             DST_OFFSET,     OUTPUT_BYTES,
             SCRATCH_OFFSET, SCRATCH_BYTES,
             NOTIFY_OFFSET,  COUNTER_COUNT};
    }
    return table;
}();
```

### 3. Place ranks and prepare SRAM before launch

Use PE 0 of Cores 1, 3, 5, 7, 9, 11, 13 and 15 in rank order on one Device.
Bind at least `TOTAL_BYTES` per Core, reserve the ranges above and clear 48 bytes
starting at `NOTIFY_OFFSET` before any producer can send.

### 4. Register the ordered members and bind the group during host orchestration

This excerpt shows only group 0 of the [local test](../../../tests/st/wse/host_build_graph/collective/orchestration.cpp).
Block placement and arguments are omitted.

```cpp
std::vector<wse::GroupMember> members;
for (unsigned r = 0; r < 8; ++r) members.push_back({2 * r + 1, 0});
rt_define_wse_group(0, members);
launch.group_ids = {0};
rt_submit_wse_task(0, invocation, launch);
```

### 5. Look up the bound group and use the reserved ranges in the kernel

Every member passes group ID 0 to `init_group`. No group barrier is needed.
In the first exchange, rank 0 resolves rank 4 to Core 9 through the group
and uses `buffers[4]` to locate its scratch and counter within that window.

```cpp
extern "C" void kernel_entry(int64_t *args) {
    auto group = wse::init_group(args, 0);
    wse::allreduce(args, group, buffers, INPUT_BYTES, wse::ReduceOp::SUM);
}
```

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

All primitives share the calling PE's two slots with ordinary DMA.
Consume every earlier ticket on that PE with `dma_wait_source` before entry.
Even a completed transfer holds a slot until its ticket is consumed. WSESim
rejects a busy caller before that PE makes a local copy or submits DMA.
This is a local check. It does not synchronize peers or roll back their writes.

Each primitive blocks until this rank's output is available and its own tickets have
been consumed. No operation calls a group barrier. A receiver may subscribe
after the write arrives. The [DMA API](sram.md#write-with-notify-and-receiver-subscriptions)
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

## Binary compatibility

Regenerate old layouts that reserved only four bytes per counter.
The buffer record still has eight fields, but each logical slot now uses eight bytes.
Rebuild the simulator, PE executor and kernels together. The DMA port now
consumes a ticket in one call and Group lookup returns a Device endpoint.
DeviceRunner requires `wse_create_run_with_gm_windows_v4` and the kernel loader
requires `wse_linx_bind_kernel_v3` before passing the new port layouts.
