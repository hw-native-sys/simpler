# `host_build_graph` Runtime Design

## 1. Execution Model

`host_build_graph` separates graph construction from device execution:

```text
host register: materialize + dlopen orchestration SO
        ↓
host run/bind: stage external tensors, execute orchestration to completion
        ↓
host: copy the prebuilt graph image to device memory
        ↓
device: attach/reset the image, then prepare, classify and dispatch concurrently
        ↓
host: collect outputs and destroy/reset per-run state
```

The device has no orchestration thread. Graph runs reserve M for preparation and P for completion
resolution; the remaining S threads own AICore workers. The highest-index
thread attaches the image, then all threads join task-state initialization.
P/S classify outer-task strides incrementally while M publishes prepared Graph
prefixes; each Graph has one S intake owner.

This ordering is the defining constraint of the runtime. The host constructs the
whole graph before any device task can complete.

## 2. Callable and Run Lifecycle

### 2.1 Registration

`register_callable_impl` materializes the orchestration bytes as a temporary
shared object, opens it with `dlopen(RTLD_LOCAL)`, and resolves:

- the callable's named entry, usually `aicpu_orchestration_entry`
- `framework_check_orch_abi`
- `framework_bind_orch_context`
- `framework_finish_orch` when present

A2/A3 passes a zero capability mask and rejects nonempty Calendar resource
lists at submission. Rebuild even zero-edge orchestration libraries with
the matching runtime. See the [shared ABI contract](../../../../../docs/developer-guide.md#host-build-graph-orchestration-abi).

The resolved handle and entry points belong to the registered callable and stay
alive across prepared runs. Unregister/context teardown closes the handle and
removes its temporary file.

The Host resolves AIC/AIV kernel IDs against the active registration at bind
time. Ordinary tasks carry their entry addresses in the initial `TaskPayload`.
All invocations of a recorded Graph share one set of child entries by local
task index. The launch image also carries argument directions for kernels
selected for dumping. The AICPU uses the same binding for dispatch, completion
and timeout capture.

### 2.2 Host Graph Construction

For each run, the host:

1. validates and stages external tensors into a run-owned host accessor;
2. reserves one backing arena for runtime/shared-memory subregions;
3. binds the runtime to the orchestration DSO;
4. calls the orchestration entry synchronously;
5. finalizes task counts and records the prepared metadata sources in Runtime's host-only pending publication;
6. returns from bind, then synchronously publishes Graph images, any resident
   scheduler state, and finally the shared-memory image with the copied zone.

The exclusive pipeline slot retains only `OrchestrationScratch`: TensorMap
arrays and the fan-in epoch array. Each bind owns a fresh `OrchestratorState`,
borrows those arrays, and returns them after Graph recorder teardown on every
exit. Fatal state, counters, mirror/heap pointers and Graph bindings belong to
that run. A bind also holds a local owning reference. `ChipWorker::finalize()`
drains native runs, finalizes and destroys the runner, and only then closes
`host_runtime.so`, which owns the scratch deleter and shared-pointer control-block
code. A failed device finalization retains both the runner and module for retry.
Callable and executor libraries closed inside runner finalization are separate
modules. `HostApiOps` is host-only: all providers and consumers must use the same
table definition and be built together. Null fallback covers omitted callbacks
in that definition, not shorter tables from older binaries.

TensorMap resets bucket heads, every retained task head and allocation cursors without
reconstructing unused entries. Bucket and entry-pool storage is reused while
its own size matches; task-head and fan-in storage grow only. Changing the
active task capacity does not reconstruct the unchanged entry pool. A failed
TensorMap resize preserves the prior layout and contents; a successful init
empties the map. With default capacities the arrays retain approximately
8.72 MiB per used slot until finalization. Pool-size changes can temporarily
hold old and replacement arrays. No new lock or device allocation is involved.

Ready-queue populations are accumulated when a task slot receives its final
classification. Ordinary tasks, hidden allocation tasks and outer Graph tasks
participate. Bind folds the recorded sub-tasks into the queue counts. Output
layout entries are initialized and read only at `OUTPUT` argument positions.

`publish_run_image_impl` is the single metadata consumer. Recorded Graph images and compact task
image sources are retained by the exclusive pipeline slot; A5 scheduler source
storage moves into the same pending record. Device allocations keep their
existing owners. No rebind/growth may replace borrowed staging before the copy
returns. Consuming the record also consumes it on failure: later regions are not
written, launch is forbidden, and failed-prepare cleanup retires run-owned
allocations. Abandoning a bind clears its sources without performing metadata
copies. Tensor copy-in and host get/set remain preparation effects; failed
publication cannot undo them.

One owner-checked host phase trace covers bind and publication. GraphUpload and
ArenaH2d measure their actual successful copies and preserve byte-count details;
packing is preparation work. A completed run's release cannot close a successor's
trace. Publication is synchronous; these lifetimes do not cover asynchronous DMA
or captured graphs.

An orchestration fatal stops this sequence before the upload. The orchestrator
runs on the host, so its code is latched in `OrchestratorState::fatal_code` and
never reaches shared memory; the bind maps it onto the status the caller sees.

Step 1 packs nonempty `HOST/H2D` tensors into 1024-byte-aligned slices.
A saved plan keeps the bound entry arguments across commit attempts.
The successful attempt borrows the accepted descriptors until finalization.
Output delivery pairs the bound address with the host destination at the
same tensor index. The platform manages the storage lifetime.

A bind with only device arguments skips the retained slot lookup. For a
nonempty retained block the prepare plan saves the original allocation
address returned by the platform. A retry verifies the address and capacity
before reusing a graph with embedded device pointers.

On A2/A3 onboard HBG Program runs with a managed workspace and diagnostics
disabled, read-only `IN` H2D tensors take slices of a separate workspace
`ExecutionInput` block, and the retained buffer carries only the remaining H2D
tensors. The input block belongs to the workspace ledger, is retained until the
run's device execution is proved retired, and can then be reused by a prepare
on any pipeline slot. A saved graph keeps the block across a prepare retry; an
abandoned attempt returns the reference. The mechanism (`RetainedTempBump`,
`src/common/utils/retained_temp_bump.h`) is shared with
`tensormap_and_ringbuffer`; that runtime's `RUNTIME_LOGIC.md` §2.4 carries the
grow/slice details.

HOST/NONE arguments bypass the temporary buffer. They remain HOST views for
host orchestration's `get_tensor_data` (IN/INOUT) and `set_tensor_data`
(OUT/INOUT). HOST/H2D arguments become DEVICE views after binding and cannot be
accessed through those host entries. DEVICE task and Graph boundary arguments
must be DEVICE. When both sides need the same control data, the caller passes
separate HOST/NONE and HOST/H2D (or DEVICE/NONE) arguments; host writes do not
mirror into the device argument. Device-produced host controls require an
explicit completed copy before submitting the dependent call.

An empty caller tensor addresses nothing, so it takes no slice and reaches
orchestration with a null address. **This is a change in what hbg accepts.**
Before the retained temporary buffer, a zero-byte non-child tensor that was not a pure
`OUT` failed the bind: it was handed to `HostTensorAccessor::add`, which rejects
an empty region, and the bind reported `no host view for tensor N`. It is now
passed through, which is what `tensormap_and_ringbuffer` has always done.

A pure `OUT` tensor gets a slice but is never copied in, and nothing
zero-fills it, so the bytes a kernel does not write are whatever the slice last
held. That was already true of a fresh `device_malloc` — the allocator pools and
reuses device memory — but the residue is no longer always arbitrary. **On a run
that reuses the retained buffer unchanged, it is whatever the previous tensor
occupying that byte range left there.** The slot is keyed by pipeline slot
alone, not by callable or by tensor identity, so that is the same tensor's own
bytes only when the same callable runs consecutively with the same argument
layout; a slot alternating between callables leaves another callable's bytes.
A run that allocated or grew the buffer gets uninitialized allocator memory as
before, and so does the first run of any Worker, because
`RetainedTempBump::begin()` neither preserves nor initializes a buffer it
replaces. So a kernel that writes only part of its output fails
deterministically across the steady-state rounds of a fixed-shape workload —
where a golden check is least likely to catch it — and randomly everywhere
else. `device_memset` exists for zero-filling pure outputs;
neither runtime uses it, because it would cost a device operation per output per
run.

### 2.3 Device Execution and Teardown

The boot thread attaches the already-populated arena without resetting it. All
threads classify/dispatch their core partitions and then shut those cores down.
The last arriving thread destroys the attached runtime before publishing cleanup
eligibility. Exactly one returning AICPU thread claims that eligibility and
resets executor/scheduler state for the next run.

Publishing cleanup only after destruction prevents `deinit()` from racing the
runtime arena or this run's host accessor.

## 3. Prebuilt Graph Image

The shared image uses three per-slot structures:

| Structure | Purpose |
| --------- | ------- |
| `TaskDescriptor` | Full task ID, kernel IDs, packed-buffer addresses |
| `TaskPayload` | Argument counts, predicate, dispatch metadata, and a delta naming each of its tensor, scalar and fanin regions — the arguments themselves live in the pool segments, so the payload is a fixed three cache lines regardless of the argument caps |
| `ChipTaskSlotState` | Active mask, attributes, block/subtask counters, completion state, task/payload bindings |

The host/device boundary is POD and position-independent. Fanins are integer
producer IDs, not pointers, and a slot state names its payload and descriptor — and
a payload names its three argument regions — by a delta from the naming field's own
address, so the image needs no fixup on either side of the copy. A delta is only
correct for the layout it was taken in, so `compact_live_image` re-takes every one
of them against the shipped image; the copy to the device moves a field and its
target together and leaves them all correct.

### 3.1 What Ships: the Arena's Two Zones

Three rules decide every byte of the runtime arena:

1. **Whoever generates a value writes it.** Content the host generates is written
   on the host and copied down. Content that is a function of the *layout* rather
   than of the *run* is written by the side that reads it.
2. **A copy carries per-run content, never an initialization pattern.** Shipping
   bytes the device could derive from the layout spends link bandwidth
   transporting a constant.
3. **Initialize once.** A region whose content does not differ between runs is
   established once, not re-established per bind.

They partition the arena into two contiguous zones, and `runtime_reserve_layout`
reserves them in this order:

| Zone | Regions | Copied | Allocated on device | Written by |
| ---- | ------- | ------ | ------------------- | ---------- |
| device-only | `sm_handle`, the completion mailbox, `SchedulerState` and its thirteen queue slot arrays | never | yes | AICPU at boot |
| copied | `[off_copied_begin, off_copied_end)`: the runtime header | whole zone, one copy | yes | host |

The copied zone comes last, so `bind` is a single contiguous `copy_to_device`
starting at `off_copied_begin` — and the device's shared-memory tail begins
exactly where that zone ends. Both bounds are layout fields, so no consumer infers
a boundary from which region happens to be reserved first —
`bind_callable_to_runtime_impl` asserts only that they are ordered and in range.

**Why the orchestrator is not in the arena at all.** hbg has no device-side
orchestrator, so nothing on the device reads its state: not the `fanin_seen_epoch`
table, not the scope arrays, not the TensorMap (~9.3 MB between them). It is
therefore a plain host object that owns those arrays — `OrchestratorState::init`
allocates them — and the host-side `OrchContext` is what reaches it, through a
pointer `RuntimeContext` does not carry, so no host address can cross the boundary
in the first place. A `static_assert` keeps `RuntimeContext` trivially copyable,
which is what forbids putting an owning member back inside it. The one orchestrator
value the device-side scheduler reads, the count of tasks completed inline during
orchestration, is a scalar `rt_orchestration_done` publishes into the runtime header.

**Why the scheduler state is device-written.** `SchedulerState` holds no
per-run content: `sm_header` and the task-header pointer derive from a pooled SM base,
queue capacities are compile-time constants, polling reserves no wiring or
dependency pool (readiness comes from the task table's `task_states`, which
the task header owns), and it has no host-side entry point at all. So the host would
only be writing an initialization pattern dominated by `AsyncWaitList::entries`
for the device to receive and never read. `RuntimeContext` therefore holds a *pointer* to it, wired from
`off_scheduler` on each side, and the AICPU calls `init_data_from_layout` at boot.

"Never read" holds for `entries` itself, not for the scalars that index it. The
region arrives holding the pooled allocation's previous generation, so every
field the dispatch loop reads before anything writes it needs a value from
`init_data_from_layout`: the queue headers, and `AsyncWaitList`'s `busy` and
`count`. A residual `count` is the length the resolution thread's poll walks
`entries` by, so it reads past the region and faults on an address that belongs
to no mapping (issue #2121); a residual `busy` is the same miss inverted, making
every drain a no-op and stranding deferred completions.

Each wait condition holds a completion token and a flag indicating whether it
has been satisfied. The wait list shares one `CompletionPollContext` across
tasks. A [`CompletionPoller`](../../backend/completion_poller.h) scans one
task at a time. Its counter cache-line hint expires at the end of that scan.
The context's IN_DIE cursor cache starts each bind with empty indices.
Insertion initializes a cursor before use. Resetting the indices leaves the
queue tails in a retained domain intact.

**Why the queue slots are device-written.** `push` claims `slots[pos & mask]` only
when that slot's `sequence` already equals `pos`, so an empty queue is a
`0..capacity-1` ramp, not zeroed memory: on zeroed slots position 0 happens to
match and every later position reads a lower sequence, which is the full-queue
signal, so such a queue accepts one push and then reports full. The ramp is
mandatory but it is a function of `capacity` alone, so
`SchedulerState::seed_queue_slots()` writes it on the device rather than `bind`
shipping 1,775,616 bytes of it. The ready queues are still *not* bounded to
`total_tasks`: graph execution expands a GRAPH task into on-device sub-tasks that
push past the host task count, so every slot must carry a valid sequence.

Both run before the boot thread publishes `runtime_init_ready_`, which is what
releases the peer threads into the dispatch loop, so no push can observe an
uninitialized queue.

**Boot cost, not per-run cost.** The sequence invariant is lap-relative: a free
slot's sequence tracks the position it serves, and `pop` releases a slot with
exactly the value the next lap's `push` expects. A drained queue is therefore
already an empty queue, which is why `tensormap_and_ringbuffer` can leave
`ChipReadyQueue::reset_for_reuse()` empty and never touch the positions. hbg
re-establishes both on every attach today because the queue *headers* are reset
per bind; the combination to avoid is resetting the positions while leaving the
sequences mid-lap, which makes `push` read a sequence above its position and spin
as if a peer were mid-publish.

**Why the mailbox is device-written, and why zeroing `seq` is not optional.**
`try_pop` bounds its scan with `head` and gates publication on
`entries[t].seq == t + 1`, while a producer bumps `head` *before* it stores `seq`.
So between those two a consumer already sees `t < head` and reads that slot: a
residual `seq` equal to `t + 1` would hand out a message the producer has not
written. `init_empty()` therefore zeroes `head`, `tail` and every slot's `seq`; the
remaining message fields are written before their `seq` and never read ahead of
`head`, so they need nothing. This is the one region whose device-side
initialization is *not* O(1), and only because the cursors restart at zero every
bind — once they persist, positions never repeat, a residual `seq` is always below
`t + 1`, and the whole thing collapses to `tail := head`, which also discards what
an error-aborted run left undrained. `MonotonicSeqSurvivesCapacityWrapWithoutZeroing`
pins the invariant that makes that safe.

### 3.2 Bounded H2D Upload

The shared-memory mirror is dimensioned for the run's configured task count
(`runtime_env.ring_task_window`, default `CHIP_DEFAULT_GRAPH_TASKS`) but a run only
writes `[0, total_tasks)`, and the device boots scheduler-only and reads no SM slot
past `total_tasks`. So the SM H2D shipped each run is bounded, not capacity-sized —
the contract that keeps `bind` proportional to the workload.

The header is zeroed on the host; `descriptors`, `payloads`, `slot_states` and
`task_states` are each written per task at submit. Per-slot reset is
init-on-write in `orch::prepare_task` as each slot is claimed — there is no
table-wide reset. In the mirror those four live prefixes are a full reservation
apart, so `compact_live_image` restacks them (plus the three argument pools) into
an image pitched to `total_tasks`, where they are contiguous and travel as **one**
`copy_to_device`. The device attaches with the same pitch.

The mirror itself is the platform runner's, one buffer per pipeline slot, held
across binds and grown to the largest capacity any bind has asked for
(`HostApi::acquire_sm_mirror`). At the configured task capacity it is tens of MB,
so a per-bind buffer is an `mmap` and an `munmap` per bind. The block is handed
over uninitialized, so first touch still commits it and a run pays only for the
bytes it writes. Init-on-write is what makes the reuse safe, and reuse does not
weaken it: every byte a device-side reader reaches inside a shipped prefix is
written by the bind that ships it. The one shipped byte range no reader reaches is
the alignment padding the fanin cursor rounds past, which lies outside every
payload's `fanin_count`.

## 4. Whole-Graph Capacity

The runtime uses one task table, one graph heap, and one TensorMap pool. They are
capacity-bounded storage, not streaming flow-control buffers:

- the task table and the graph heap are forward-only bump allocators;
- task slots and heap bytes are never recycled mid-run; and
- TensorMap entries are held for the whole run.

There is no reclaim channel from the scheduler back to the allocator, so the
allocators carry no reclaim pointer and no back-pressure wait. A task id is
therefore also its slot index: ids run `0..capacity-1`, never wrap, and every
segment is indexed by the id directly — there is no slot mask, so the capacity need
not be a power of two.

Completion is published per task, in `task_states[local_id]`, and reclaims
neither task slots nor heap.

There is no post-run sweep that makes graph space reusable. Runtime destruction
releases the complete arena, and the next run starts from a newly initialized
image.

### 4.1 Allocation Failure

The graph must fit the configured task count, the fanin capacity, and the TensorMap
pool. The task count comes from `runtime_env.ring_task_window` (default
`CHIP_DEFAULT_GRAPH_TASKS`); the host mirror is allocated at that size and
committed by first touch, so a run pays only for the slots it writes. Because
nothing is reclaimed, a request that does not fit can never become satisfiable —
the allocator names the exhausted resource and fails on the spot. There is no wait
and no timeout.

Representative allocator output is:

```text
FATAL: Graph Too Large!
The whole graph must fit at once; nothing is reclaimed mid-run.
  Tasks:      used=.../...
  Graph heap: used=.../..., available=...
  Requested:  ... bytes + 1 task slot
```

This is host-orchestration logging. The allocator records the corresponding
runtime error and unwinds; it does not terminate the process directly.

Orchestration measures heap use in a virtual window. At bind time the host
compares the aligned requirement with `runtime_env.ring_heap` (slot 0,
default 256 MiB) as an upper-bound cap. An oversized graph fails with the
required and configured byte counts. On success the device commits a pooled
heap covering the graph's requirement and grows it monotonically on demand
within that cap.

## 5. Submission and Dependencies

### 5.1 Mixed Tasks and Logical Blocks

An active mask selects AIC, AIV0, and AIV1 lanes. `block_num` is a logical SPMD
width and may exceed the physical device width when sync-start is not requested;
the scheduler dispatches those blocks in waves.

Before a slot is allocated or published, submission requires:

```text
block_num >= 1
block_num * popcount(active_mask) <= INT16_MAX
```

The product is stored in the 16-bit `total_required_subtasks` field. Sync-start
adds a separate co-residency limit: AIV tasks use the available AIV count, while
AIC/MIX tasks use the available cluster count.

### 5.2 TensorMap and Fanins

TensorMap maps tensor regions to producer task IDs. For every task:

1. INPUT/INOUT regions look up overlapping producers.
2. Explicit and discovered producers are deduplicated into the payload's fanin
   region.
3. OUTPUT/INOUT regions register the new task as producer.
4. Each producer tracks its highest consumer local ID for completion metadata.

There is no fanout adjacency or dependency pool. A per-slot progress state is
the readiness truth on device.

## 6. Boot Classification and Wake Lists

Submit does not push tasks into ready queues. After the graph arrives on device,
P/S intake classifies each submitted outer task exactly once in disjoint
strides, with bounded work per scheduler iteration:

- a task whose fanins are all complete is routed to its shape queue;
- otherwise it registers on its latest-submitted unmet producer's intrusive
  wake list -- the producer likeliest to complete last, which minimises how
  often a waiter is transferred between wake lists and the CAS contention
  those transfers cause; and
- producer completion reclassifies every detached waiter.

There is no classification-complete barrier before dispatch. M publishes
`published_tasks` only after constructing a Graph slice; its S intake owner
registers dependencies before advancing `admitted_tasks`. External readiness
and the admitted prefix jointly gate root routing. Ordinary intake continues
past a Graph whose next slice is not ready, and intake errors stop dispatch
before another queued task is issued.

Completion flags are monotonic, so this consumer-pull scheme cannot miss a
producer transition and does not require periodic dependency polling.

The dispatchable shapes are `AIC`, `AIV`, and `MIX`; dependency-only `DUMMY`
tasks use a dedicated queue and complete without AICore dispatch.

Early dispatch is detected by the publish list, the wake list's dual keyed on
publication instead of completion. The host qualifies candidates at submit
(at least one producer, every producer flagged and none of them a Graph shell —
a shell has no publication event — no dispatch predicate, dispatchable
shape) and sorts
a candidate's fanin row by ascending local id; a candidate hangs on its
latest-submitted unpublished producer, the producer's publish event seals the
chain (sentinel
exchange) and hands the detached waiters to idle threads, and an all-published
rescan verdict queues the candidate for pre-staging. Release rings the staged
doorbells at the ready funnel (`push_ready_routed`), the moment readiness is
decided. Completion readiness itself remains the boot classifier + wake lists.

## 7. Dispatch and Completion

- AIC/AIV dispatch claims ranges of logical block indices from
  `next_block_idx` and requeues unfinished wide tasks.
- MIX dispatch selects cluster offsets whose used lanes share one valid
  placement. The tracker uses a 128-bit bitset because the flattened offset is
  `cluster * 3`, reaching above bit 63 on supported devices.
- Sync-start cohorts stage locally when possible; wider ownership spans use a
  generation-tagged global drain before launch.
- Every lane completion increments `completed_subtasks`. The task completes once
  that count equals `block_num * popcount(active_mask)`.
- Completion sets the task's flag and reclassifies its wake-list consumers.

The drain's `pending_task` stays valid for the complete attempt: all participant
threads load it before the coordinator can pass the stage-done barrier and clear
it. A recovery return for a null pointer would describe an unreachable state and
could strand the drain protocol, so the active path relies on that invariant.

## 8. Scalar Access During Construction

`get_tensor_data` and `set_tensor_data` operate only on explicit `HOST/NONE`
arguments with registered bounds and compatible directions. Device arguments
and graph-heap allocations are refused; there is no implicit mapping or device
copy fallback. See [SCALAR_DATA_ACCESS.md](SCALAR_DATA_ACCESS.md) and the shared
[HBG host data access contract](../../../../../docs/hbg-host-data-access.md).

## 9. Errors and Diagnostics

The runtime latches a fatal code and maps it to the negative run status the host
observes. The two reporters latch in different places: a scheduler code goes into
the shared-memory header, and an orchestration code into
`OrchestratorState::fatal_code` in host memory, since this runtime's orchestrator
runs on the host. Important validation paths include:

- invalid arguments (`-100801`)
- sync-start residency violations (`-100301`)
- scheduler timeout (`-200201`)

Device logs contain scheduler records only. Host graph-construction diagnostics
remain host-side. See [device_log_profiling.md](device_log_profiling.md).

## 10. Verification

Runtime C++ changes require rebuilding the editable package, then running both
simulation variants:

```bash
pip install --no-build-isolation -e .
pytest examples tests/st --platform a2a3sim --runtime host_build_graph
pytest examples tests/st --platform a5sim --runtime host_build_graph
```

Pure scheduler/core-tracker and lifecycle primitives also have C++ unit tests
under `tests/ut/cpp`.

## Residual MIX lane priority

The AICPU scheduler preserves physical lanes needed by residual MIX work. A queued MIX captures
its AIC/AIV0/AIV1 mask when published; pure work can use the other lanes. Masks 3 and 5 leave one
vector lane available, mask 6 leaves AIC available, and mask 7 reserves all three. The shape-agnostic
early sync-start queue counts only its MIX entries; a pure entry has no MIX demand.

Priority prefixes are ready-sync, ready-sync plus regular-ready, and then both normal sources plus
early sync-start and regular-early. Early demand never protects lanes against normal-ready work.
Each pure bucket, refill and block-range claim refreshes the applicable prefix and retains demand
already observed during that attempt. The normal tiers share that observation; the next attempt
starts fresh. Any nonzero pending-drain state reserves all lanes. These are scheduling snapshots,
not an atomic reservation across scheduler threads.

Each scheduler publishes a three-bit `IdleCoreHint` for idle AICs, idle AIVs and fully idle
clusters (MIX). It samples its own tracker at core assignment, after a dispatch batch that can
occupy idle cores (IDLE placement or any MIX batch, including MIX PENDING) and when a completion
batch releases cores. Pure AIC/AIV PENDING placements leave idle bits unchanged and skip the
update. A matching peer hint can defer local PENDING placement so an idle peer can pick up the
work. The sample can be stale. It grants no ownership and is never used for deadlines or the
synchronized capacity check in a drain.

CoreTracker filters physical offsets before preparing pure IDLE or PENDING work. A pure vector
block's logical AIV0 subtask may execute on either physical vector lane. A shape-only peer-idle hint
does not suppress local PENDING work when only one physical vector lane is eligible. PMU keeps
IDLE placement and disables PENDING and early staging. Normal admission and early sync-start
cohort ownership remain independent of lane-demand accounting.

A pure ready sync-start cohort uses one filtered bucket for its complete fit and claim. If it cannot
fit while MIX protects any lane of its shape, it is requeued rather than entering a global drain
that would bypass the lane filter. An exact fit uses the spare lanes. With no intersecting demand,
the existing global-drain path remains available. A failed normal requeue reports
`SIMPLER_ERROR_READY_QUEUE_OVERFLOW` and stops the dispatch pass.

The shared `TaggedPtr` and `LaneDemandCounter` headers serve all four scheduler
backends. The counter packs three 21-bit population counts into one atomic word.
For these priority-prefix queues, a successful MIX batch claim adds its aggregate
demand once before publishing the first cell. Batch pops capture all original
handles and TaskIds, subtract one aggregate, then free the cells. A failed push
claim, plain queue operation, or empty demand performs no counter RMW. The batch
aggregate conservatively protects the claimed group; it is not a per-cell
publication timestamp. A5 TMR uses the same types with its reservation-before-claim
admission policy and corresponding in-flight capacity budget.

Partial requeues retain the original tag. Early candidates retain their TaskId
snapshot, including local sync-start cancellation. Normal entries retain the
invalid-TaskId convention in both profiling and ordinary paths. Plain entries
have an empty tag and no lane accounting. Queue cells remain 24 bytes; headers
remain 192 bytes with enqueue/dequeue positions at offsets 64/128. Initialization
resets demand; retained-position reuse does not. Failed normal requeue latches
the error code and first reporting thread, and records all reporters in the
error bitmap before stopping the pass.

Host and AICPU components must come from matching runtime builds. Unchanged
layout sizes do not make tagged entries compatible with a scheduler that treats
every cell as an untagged pointer. The MIX/pure scene test checks numerical
correctness; it does not assert temporal overlap. Production-scheduler unit
tests check lane eligibility and placement.

## Graph preparation threads

A run with a recorded Graph requires five active AICPU threads. Three
S threads own AICore clusters, P resolves completed tasks and external Graph
gates, and M prepares Graph bodies. Runs without recorded Graphs use
`min(4, usable)` active threads, reserving one for P and the rest for S.
The host rejects pools with fewer than five usable CPUs for recorded Graphs
or fewer than two otherwise.

`HbgThreadPlan` defines the active participant count and derives the S/P/M
indices for both Host validation and device initialization. The platform maps
its colocated prefix onto the probed CPUs. `GraphMaterializer` owns preparation
progress and publication completion; S and P observe that progress through one
interface while retaining their own stall clocks. All roles share diagnostic
finalization after their last role-specific record.

Classification initializes ordinary ready queues and Graph wake lists, then
releases P/S without a Graph-collection pass. M walks the Host task list directly
in submission order. It creates each shell, copies the recorded fanin CSR into
that invocation's storage and publishes slices of materialized sub-tasks. A completion may precede shell
creation: an atomic readiness latch and release/acquire shell publication form a
two-sided handoff, so either M consumes the signal or P acquires the shell.
Root routing requires external readiness and a prefix admitted by S. The
route cursor gives every root exactly one routing owner. Independent ordinary
kernels can dispatch and complete before M reaches the first Graph.

M does not wait for external fanin and does not join the S drain barrier.
Published tasks execute only after their ordinary dependencies are satisfied.
M uses its own launch-package Graph image view. Invalid identities, BUSY results
and zero-progress pending slices terminate through the scheduler error protocol.

Each S thread checks its own running cores against its deadline. Staging
blocks during sync-start counts as progress. A capacity retry alone does not.
S marks its completion queue busy before launching on its first core. When
its last core becomes idle, S publishes the device timestamp after delivering
the completions. The timestamp also covers partial retirements of wide tasks
that leave the completion queue empty.

At its deadline, P checks these published states, each completion queue,
the next published mailbox message and M progress. It reports a global stall
only if work remains after a full idle interval. A reserved mailbox entry
without a published message cannot keep the watchdog from firing.

Materialization progress contributes to the S/P stall budget. Normal completion
requires both all submitted tasks and M publication-tail completion. The executor
retains every participant through its final completion gate before teardown.
