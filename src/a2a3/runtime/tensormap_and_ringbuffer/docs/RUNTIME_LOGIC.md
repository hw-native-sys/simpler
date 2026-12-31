# `tensormap_and_ringbuffer` Runtime Design

## Overview

`tensormap_and_ringbuffer` is a runtime for executing task graphs on Ascend AI processors. It coordinates four layers of execution:

- **Host** (x86/ARM CPU): compiles kernels, allocates device memory, initializes the Runtime, and launches AICPU/AICore threads.
- **AICPU** (device ARM cores): runs the orchestrator (task graph builder) and scheduler threads.
- **AICore** (AI compute cores): executes kernel functions dispatched by the scheduler.
- **Shared Memory** (Global Memory): ring buffers, task descriptors, heap, and TensorMap shared between orchestrator and schedulers.

```text
┌───────────────────────────────────────────────────────────────────────┐
│                            Host (CPU)                                 │
│  test_*.py (SceneTestCase) → compile kernels → init Runtime           │
│  → upload binaries → launch AICPU/AICore → collect results            │
└───────────────────────────┬───────────────────────────────────────────┘
                            │ device memory / GM
┌───────────────────────────▼───────────────────────────────────────────┐
│                     AICPU (4 active threads shown)                    │
│  Thread 3: Orchestrator (builds task graph)                           │
│  Threads 0-2: Schedulers (dispatch tasks to AICore)                   │
│                                                                       │
│  ┌─────────────────────────────────────────────────────────────────┐  │
│  │                   Shared Memory (GM)                             │  │
│  │  SharedMemoryHeader │ TaskDescriptors[] │ DepListPool           │  │
│  │  GM Heap (output buffers)                                       │  │
│  └─────────────────────────────────────────────────────────────────┘  │
│                                                                       │
│  Scheduler ──Handshake/Registers──► AICore workers (AIC + AIV)        │
└───────────────────────────────────────────────────────────────────────┘
```

---

## 1. Runtime Variants

Two runtime backends exist under `src/runtime/`, each representing a different orchestration and scheduling strategy.

### 1.1 host_build_graph

The host builds the complete task graph before launching device execution. The orchestration SO is loaded and executed on the host CPU.

- **Task storage**: fixed `Task[]` array (up to 131072 tasks)
- **Scheduling**: AICPU receives the pre-built graph and dispatches tasks by traversing dependencies
- **Use case**: development and debugging; no device-side orchestration overhead

### 1.2 tensormap_and_ringbuffer

The primary production runtime. Uses ring buffers for task slots and output memory, with a TensorMap for automatic dependency tracking.

- **Task storage**: `TaskDescriptor[]` in shared memory ring buffer
- **Memory**: GM Heap ring for output buffer allocation
- **Dependencies**: automatically derived from tensor read/write patterns via TensorMap
- **Thread model**: one orchestrator and up to three scheduler threads on AICPU
- **Multi-ring**: HeapRing, TaskRing, and DepPool are split into `CHIP_MAX_RING_DEPTH` (4) independent instances for nested scope isolation. See [MULTI_RING.md](MULTI_RING.md) for details.
- **Use case**: production workloads; supports streaming, flow control, and large batch sizes

---

## 2. Platform Abstraction

Two platform implementations exist under `src/platform/`, sharing a common interface.

### 2.1 a2a3 (Real Ascend Hardware)

| Component | Description |
| --------- | ----------- |
| `device_runner.cpp` | Uses CANN APIs: `rtMalloc`, `rtMemcpy`, `rtLaunchKernel` |
| `memory_allocator.cpp` | Wraps `rtMalloc`/`rtFree` with allocation tracking |
| `aicore/kernel.cpp` | `KERNEL_ENTRY(aicore_kernel)` → `aicore_execute` |
| `aicpu/kernel.cpp` | `DynTileFwkBackendKernelServer` entry → `aicpu_execute` |
| `spin_hint.h` | ARM `wfe`/`yield` instructions for efficient spinning |

### 2.2 a2a3sim (Thread Simulation)

| Component | Description |
| --------- | ----------- |
| `device_runner.cpp` | Uses `std::thread` to simulate AICPU/AICore |
| `memory_allocator.cpp` | Wraps `malloc`/`free` |
| `aicore/kernel.cpp` | `aicore_execute_wrapper_checked` sets the borrowed register-base cell per core |
| `upload_chip_callable_buffer` | Copy ChipCallable bytes to a host scratch, `dlopen` each child SO, `dlsym` "kernel_entry", patch the scratch's `resolved_addr_` with the function pointer |

### 2.3 Platform Constants (`platform_config.h`)

| Constant | Value | Description |
| -------- | ----- | ----------- |
| `PLATFORM_MAX_BLOCKDIM` | 24 | Maximum blocks (each = 1 AIC + 2 AIV) |
| `PLATFORM_DEFAULT_AICPU_THREAD_NUM` | 4 | TMR active thread target (3 schedulers + 1 orchestrator) |
| `PLATFORM_MAX_AICPU_THREADS` | 5 | Platform limit for active threads across runtimes |
| `PLATFORM_MAX_AICPU_THREADS_JUST_FOR_LAUNCH` | 6 | Physical launch limit for affinity selection |
| `PLATFORM_MAX_AIC_PER_THREAD` | 24 | Max AIC cores per scheduler thread |
| `PLATFORM_MAX_AIV_PER_THREAD` | 48 | Max AIV cores per scheduler thread |
| `PLATFORM_PROF_SYS_CNT_FREQ` | 50 MHz | System counter frequency for profiling |

### 2.4 Host Temporary Buffer

TMR uses a retained device buffer to stage Program arguments marked
`HOST/H2D`. Device tensors keep their original addresses. Kernel mode accepts
only `DEVICE/NONE` tensors in TMR, so eager launches and graph capture require
no staging allocation or tensor upload.

Each pipeline slot can retain a buffer. During binding, `packed_temp_bytes`
sums the sizes of the nonempty host tensors, rounding each up to 1024 bytes.
For a nonzero total, `RetainedTempBump::begin_status` requests that size plus
1023 bytes through `acquire_retained_temp` so the first slice can start at an
aligned address. The platform can reuse an available block or obtain a larger
one. It keeps storage in use by another execution alive until release.

`RetainedTempBump::acquire` assigns one aligned slice per nonempty host
tensor. A failed request or a slice that does not fit fails the bind.
The bound entry tensor stores the slice address. The runtime reads the
host address, size and direction from the accepted argument at the same
index. Its direction selects input and output copies for this run. The
platform owns the storage. A bind with no staging bytes skips the slot lookup.

A pure `OUT` tensor also takes a slice. It skips input copy and zero-fill,
so the kernel must write every output byte that the caller reads. A reused
slice can contain bytes from a different tensor or an earlier run.

The selected device memory's `malloc` and `free` allocate and release caller-owned
device buffers through `device_malloc_ctx` and `device_free_ctx`. TRB uses the
retained buffer for internal temporary tensor staging.

---

## 3. Shared Memory Layout

The orchestrator and schedulers communicate through a contiguous shared memory region in Global Memory (GM). Each ring level has its own TaskDescriptor and DepListPool sections. See [MULTI_RING.md §4.3–4.4](MULTI_RING.md) for the per-ring shared memory header and handle layout.

```text
┌─────────────────────────────┐  offset 0
│  SharedMemoryHeader     │  (per-ring flow control + layout, global flags)
├─────────────────────────────┤  aligned
│  Per-ring regions ×4:       │
│    TaskDescriptor[N]    │  N = task_window_size per ring
│    TaskPayload[N]       │
│    ChipTaskSlotState[N]     │
└─────────────────────────────┘
```

### 3.1 SharedMemoryHeader Fields

| Field | Writer | Reader | Purpose |
| ----- | ------ | ------ | ------- |
| `current_task_index` | Orchestrator | Scheduler | Next task ID to allocate (task ring head) |
| `last_task_alive` | Scheduler | Orchestrator | Oldest still-active task (task ring tail) |
| `orchestrator_done` | Orchestrator | Scheduler | Signals orchestration completion |
| `task_window_size` | Init | Both | Number of task slots (per-ring, in `SharedMemoryRingHeader`) |
| `heap_size` | Init | Both | Heap total size (per-ring, in `SharedMemoryRingHeader`) |
| `task_descriptors_offset` | Init | Both | Offset to TaskDescriptor array in SM (per-ring) |
| `total_size` | Init | Both | Total shared memory size |

### 3.2 Size Calculation

```text
total = ALIGN(Header)
      + Σ_ring [ ALIGN(window_size * sizeof(TaskDescriptor))
               + ALIGN(window_size * sizeof(TaskPayload))
               + ALIGN(window_size * sizeof(ChipTaskSlotState)) ]
```

Alignment is 64 bytes (`CHIP_ALIGN_SIZE`).

---

## 4. Ring Buffer Mechanisms

> **Multi-ring extension**: All three ring buffers (TaskRing, HeapRing, DepPool) are replicated per scope depth. Each ring level has independent watermarks and reclamation. See [MULTI_RING.md](MULTI_RING.md) for details.

### 4.1 Task Ring

The task ring manages task slot allocation with back-pressure flow control.

**Structure** (the task-window half of `TaskAllocator`):

- `descriptors`: pointer to `TaskDescriptor[]` in shared memory
- `window_size`: number of slots (power of 2)
- `current_index`: next task ID to allocate (monotonically increasing)
- `last_alive_ptr`: pointer to `header->last_task_alive`

**Slot mapping**: `slot = task_id & (window_size - 1)`

**Allocation** (`TaskAllocator::alloc`):

```text
active_count = current_index - *last_alive_ptr
if active_count < window_size - 1:
    task_state[current_index & mask] = PENDING
    current_index++
    release_store(current_task_index, current_index)
else:
    spin-wait (back-pressure from scheduler)
```

The orchestrator resets each slot's scheduling fields once per allocation.
On wrap it first acquires the slot's fanout lock. A scheduler can publish
the retirement watermark while the owner of the previous task still holds
that lock. First use initializes the lock without reading its storage.
Storing `PENDING` before publishing the new head prevents a scheduler scan
from treating the previous task's `CONSUMED` state as the new task's state.
The scheduler can scan the state as soon as the ring head is published.
An eligible task can enter an `EARLY` queue before normal readiness (§8.6).
The scheduler can then read the prepared payload and reserve core slots.
Execution waits for wiring to finish and all `DEP_WAIT` edges to be satisfied.
With orchestration profiling enabled, allocation wait time includes capacity
stalls and subsequent lock contention exactly once.

**Reclamation** advances `last_task_alive` across the contiguous prefix of
consumed tasks. The scheduler leaves each slot's completion state and balanced
fanout counts intact until the orchestrator reuses it.

**Flow control**: When the ring is full, the orchestrator blocks until the scheduler advances `last_task_alive`. With a 16-slot `runtime_env.ring_task_window` and 208 tasks, slots are recycled ~13 times each.

### 4.2 Heap Ring

The heap ring manages output buffer allocation from a circular GM heap.

The orchestrator's `TaskAllocator` keeps both `heap_top_` and `heap_tail_` private.
It allocates contiguous buffers from `heap_top_` and wraps to the beginning
only when the buffer fits there. A buffer never straddles the boundary.

The scheduler publishes `last_task_alive`. When this advances, the allocator
reads `packed_buffer_end` from the last consumed task and updates `heap_tail_`.

When an empty ring is parked at a non-zero offset and neither free arc can hold a request that fits the full
capacity, allocation restarts at offset zero. `heap_tail_` resets to zero and `heap_top_` advances past the new
allocation. Reclaim markers from tasks in the preceding coordinate space are ignored until the first post-rebase
allocation retires.

### 4.3 Dependency List Pool

A simple bump allocator for `DepListEntry` nodes used in fanin/fanout linked lists.

- **Entry 0**: NULL sentinel (`task_id=-1, next_offset=0`)
- **Allocation**: `pool->top++`, wraps around when full
- **Reclamation**: implicit — old entries become unreachable as `last_task_alive` advances

### 4.4 Flow Control and Back-Pressure

The ring buffer mechanism provides **flow control** between the orchestrator (producer) and the scheduler (consumer). When a ring is exhausted, the orchestrator **blocks** — it cannot submit new tasks or allocate more output memory until the scheduler reclaims slots/space by advancing the watermarks.

**Task Ring back-pressure**: When `active_count = current_index - last_task_alive >= window_size - 1`, `TaskAllocator::alloc` spin-waits until the scheduler completes tasks and advances `last_task_alive`.

When the heap lacks contiguous space, `TaskAllocator::alloc` waits for
`last_task_alive` to advance, updates its local tail and retries the allocation.

**TensorMap pool back-pressure**: Before STEP 4 registers a task's outputs, the orchestrator's `ensure_tensormap_capacity` reserves pool space for the inserts. When the shared entry pool is exhausted, it reclaims retired entries across all rings and spin-waits until reclaim actually frees entries, with a 500 ms wall-clock deadlock backstop (see Section 5.4).

This back-pressure is essential for correctness with small ring sizes — for example, with a 16-slot `runtime_env.ring_task_window` and 208 tasks, the orchestrator blocks ~192 times, each time waiting for the scheduler to drain completed tasks before continuing.

### 4.5 Deadlock Detection

A task can move from `COMPLETED` to `CONSUMED` only when
`fanout_refcount == fanout_count`. The low 31 bits count consumers and the
high bit represents the owning scope. With two consumers, both counters
equal `0x80000002` after the consumers and the scope release their references.

If the oldest task belongs to an open scope and the ring fills, the
orchestrator cannot reach `scope_end()`. Even if every consumer has released
its reference, the scope bit is missing from `fanout_refcount`. The scheduler
cannot retire the task or advance `last_task_alive`, so allocation cannot
resume. The allocator checks for this cycle when reclamation stalls. A
500 ms no-progress timeout covers stalls that the open-scope check cannot
identify.

**Sizing guideline**: `task_window_size` must be larger than the maximum number of tasks in any single `SIMPLER_SCOPE`. A safe choice is `2 × max_tasks_per_scope` or simply the default 65536 for production.

---

## 5. TensorMap and Automatic Dependency Tracking

### 5.1 Purpose

TensorMap maintains a mapping from tensor memory regions to their producer task IDs. When a new task reads a tensor (INPUT/INOUT), TensorMap automatically discovers the producer and establishes a dependency edge.

### 5.2 Hash Table Design

- **Key**: tensor base address (`buffer.addr`)
- **Value**: producer task ID, with overlap detection for sub-regions
- **Overlap**: `COVERED` (new region fully contains old) or `OTHER` (partial overlap)
- Sub-tensors of the same base tensor hash to the same bucket, enabling overlap detection

### 5.3 Entry Pool Management

Unlike the Task Ring and Heap Ring, TensorMap entries are **not** managed by a ring buffer. Instead, a **fixed-size pool + free list** is used:

1. **Free list first**: `free_entry_list[]` stores pointers to released entries. Allocation pops from here (O(1)).
2. **Bump allocation**: if free list is empty, `entry_pool[next_entry_idx++]` allocates from the end of the pool.
3. **Blocking reclaim**: if the pool is short of the inserts a task needs, the orchestrator's `ensure_tensormap_capacity` reads the latest `last_task_alive` for every ring and calls `reclaim_retired_all` (`cleanup_retired` per ring) to batch-free entries belonging to retired tasks, returning them to the free list, before the inserts proceed.

This design avoids the complexity of ring-based wrapping while still being bounded by `CHIP_TENSORMAP_POOL_SIZE` (default 65536 entries).

### 5.4 Stale Entry Cleanup: Three-Layer Defense

TensorMap must ensure entries for retired tasks (`producer_task_id < last_task_alive`) are removed, so that:

- The pool does not grow unboundedly (capacity is finite)
- Lookup performance does not degrade as stale entries accumulate in bucket chains

Three complementary mechanisms achieve this:

**Layer 1 — Chain Truncation during Lookup** (lazy, per-bucket):

Since `insert` always prepends to the bucket head, entries in each bucket chain are in **descending task_id order**. When `ChipTensorMap::lookup` encounters the first stale entry (`producer_task_id < last_task_alive`), all subsequent entries in the chain are guaranteed stale too. The entire tail is truncated in one operation using `prev_in_bucket` pointers for O(1) unlinking.

This guarantees lookup only traverses valid entries — O(valid_entries_in_bucket), not O(total_entries).

**Layer 2 — Periodic Batch Cleanup** (`cleanup_retired`, per-task):

Every time the orchestrator submits a task (Step 0 of `OrchestratorState::submit_task`), it calls `ChipTensorMap::sync_tensormap`. When `last_task_alive` has advanced by more than `CHIP_TENSORMAP_CLEANUP_INTERVAL` (default 64) tasks since the last cleanup, `ChipTensorMap::cleanup_retired` runs:

This uses the **per-task entry chain** (`task_entry_head[task_slot]`) — each task's entries are doubly-linked together at insert time via `next_in_task`/`prev_in_task`. A slot's chain can hold more than one task's entries: a task at `local_id + N * window` reuses the slot and prepends to the chain already there, and cleanup can lag that reuse. Cleanup therefore walks the chain and frees only the entries whose `producer_task_id` matches the retiring task, unlinking each and leaving the rest linked — O(entries_in_slot), with no scan of the entire pool or all buckets. Freed entries are returned to `free_entry_list` for immediate reuse.

**Layer 3 — Back-Pressure on Pool Exhaustion** (blocking):

Before STEP 4 inserts a task's outputs, `ensure_tensormap_capacity` checks the free list + bump region against the task's needed entry count. If short, it reclaims retired entries across all rings and blocks until reclaim frees enough entries. Progress is measured by entries actually freed, not by watermark movement — a ring can retire zero-output tasks, advancing `last_task_alive` without freeing any entry. A pool that frees nothing for a 500 ms wall-clock timeout is a genuine deadlock: it latches `SIMPLER_ERROR_TENSORMAP_OVERFLOW` and unwinds, matching the task allocator and fanin spill pool.

This forms a back-pressure mechanism analogous to the Task Ring's flow control.

**Summary**:

| Layer | Trigger | Method | Guarantees |
| ----- | ------- | ------ | ---------- |
| Chain Truncation | Every lookup | Truncate stale tail of bucket chain | Lookup only visits valid entries |
| Periodic Cleanup | Every 64 retired tasks | Walk per-task chains, free entries | Pool capacity reclaimed in bounded time |
| Pool Back-Pressure | Pool exhausted | Block until scheduler advances watermark | Hard capacity bound, no OOM |

In steady state, the number of valid TensorMap entries ≈ `active_tasks × avg_outputs_per_task`. With the default `task_window=65536` and `pool_size=65536`, this is well within bounds. With small windows (e.g., `task_window=16`), active entries are even fewer (~16 × a few), and cleanup runs frequently.

### 5.5 Dependency Discovery Flow

When `OrchestratorState::submit_task` processes parameters:

1. **INPUT/INOUT**: `ChipTensorMap::lookup` searches for overlapping producers (with chain truncation)
2. For each producer found: `append_fanin_or_fail` adds the dependency
3. **OUTPUT/INOUT**: `ChipTensorMap::insert` registers the current task as the new producer at bucket head
4. Stale entries are pruned lazily during lookup (Layer 1) and periodically by cleanup (Layer 2)

---

## 6. Task Descriptor and States

### 6.1 TaskDescriptor and ChipTaskSlotState

| Field | Description |
| ----- | ----------- |
| `task_id` | Canonical mixed-task ID (64-bit: `ring_id << 32 \| local_id`). See [MULTI_RING.md §3](MULTI_RING.md). |
| `kernel_id[3]` | Per-slot kernel IDs: `[AIC, AIV0, AIV1]`; `INVALID_KERNEL_ID` = inactive |
| `packed_buffer_base` | Start of the packed output buffer in the heap |
| `packed_buffer_end` | End of the packed output buffer for heap reclamation |

The descriptor above is bound to a `ChipTaskSlotState` with these scheduling fields.

| Field | Description |
| ----- | ----------- |
| `task_state` | Published as `PENDING` to reclaim scans before the payload is ready for dispatch |
| `active_mask` | Active subtask slots, with bits 0, 1 and 2 for AIC, AIV0 and AIV1 |
| `completed_subtasks` | Atomic count of finished subtasks |
| `fanin_count` | Readiness threshold for an ordinary task. Count the `DEP_WAIT` edges left after reduction and add one for wiring. |
| `fanin_refcount` | Number of satisfied `DEP_WAIT` edges plus one when the orchestrator finishes wiring. |
| `fanout_lock` | Serializes consumer claims, scheduler completion, consumption and slot reuse |
| `fanout_head` | Head of the consumer list protected by `fanout_lock` |
| `fanout_count` | Bit 31 represents the owning scope. Bits 0–30 count consumer references. |
| `fanout_refcount` | Bit 31 records scope release. Bits 0–30 count released consumer references. |

### 6.1b TaskPayload (Cold Path)

| Field | Description |
| ----- | ----------- |
| `tensors[16]` | Tensor descriptors for parameters |
| `scalar_value[16]` | Scalar parameter values |
| `is_tensor[16]` | Whether each parameter is tensor or scalar |
| `param_count` | Number of valid parameters |
| `fanin_inline_edges[]` | Producer slots and dependency flags. Extra edges use `fanin_spill_pool`. |
| `fanin_actual_count` | Total fanin edge count (all flag combinations, including RETAIN-only and reduction-dropped entries) |
| `fanin_wait_count` | Number of `DEP_WAIT` edges after reduction, excluding the wiring reference |
| `early_dispatch_blocked` | set when reduction dropped an edge to a producer that does not allow early resolve; `early_dispatch_target()` = `fanin_wait_count` + this, so that producer keeps this task ineligible for early dispatch exactly as it did before reduction |

### 6.2 Task State Machine

```text
  [0] PENDING ──worker(s) done──► [1] COMPLETED ──fanout done──► [2] CONSUMED
      ▲                                                                │
      │                                                                ▼
      └──────────────────── slot recycled ◄───────────────────────────┘
```

Each slot stores its state in `std::atomic<ChipTaskState>`.

- **0 (PENDING)**: slot is allocated and remains PENDING through "waiting on
  producers", "queued in ready queue", and "dispatched to a worker"; ready vs
  running is derived from `fanin_refcount` and per-core `running_slot_state`
- **1 (COMPLETED)**: hardware execution complete, output may still be in use
- **2 (CONSUMED)** requires a completed task and equal fanout counts. The slot is reusable once the retirement watermark passes it.

---

## 7. Orchestrator

### 7.1 OrchestratorState

The orchestrator runs on AICPU Thread 3 and builds the task graph by calling the user-provided orchestration function.

Key members:

- `rings[CHIP_MAX_RING_DEPTH]`: per-ring `ChipRingSet` (`TaskAllocator` + `FaninPool`). See [MULTI_RING.md §4.2](MULTI_RING.md).
- `tensor_map`, `tensor_pool`: dependency tracking
- `scope_tasks[]`, `scope_begins[]`, `scope_stack_top`: scope nesting stack (flat buffer partitioned by level)
- `scheduler`: pointer to scheduler state (for Orch-side wiring helpers and ready queue access)
- `gm_heap_base` points to the output heap. Each ring allocator holds its own capacity.
- `wait_reach[CHIP_MAX_RING_DEPTH]`, `submit_seq`: per-slot frozen WAIT-ancestor bitmap plus its global submission sequence (`WaitReachEntry`, 16 B per slot), backing the step-5.5 bounded reduction. Orchestrator-private runtime-arena storage, never read by scheduler threads. Costs `16 B x window_size` per ring — **1 MiB** at the default 4 rings x 16384 slots, and linear in `runtime_env.ring_task_window` if a ring is enlarged.

### 7.2 Task Submission Flow (`OrchestratorState::submit_task`)

| Step | Operation |
| ---- | --------- |
| 0 | `ChipTensorMap::sync_tensormap` — prune stale TensorMap entries |
| 1 | `TaskAllocator::alloc` — allocate task slot (may block on flow control) |
| 2 | Initialize task descriptor + slot state, copy parameters |
| 3 | **Lookup**: for each INPUT/INOUT param, search TensorMap for producers; collect producer pointers in `FaninBuilder` |
| 4 | **Insert**: register OUTPUT/INOUT args in TensorMap |
| 5 | **Record fanin metadata**: store producer edges (slot pointer + `DepFlags` packed in the low bits) in `payload->fanin_inline_edges[]` (+ spill pool if >64); claim each live producer by incrementing `fanout_count` under that producer's `fanout_lock`. Creator edges are `DEP_WAIT\|DEP_RETAIN`, tensormap-modifier edges `DEP_WAIT`. This step runs **before** `payload.init()`. |
| 5.5 | **Bounded transitive reduction** (`reduce_wait_edges`, issue #1376): publish this task's frozen 64-bit WAIT-ancestor bitmap over the last `WAIT_REACH_WINDOW` global submissions, then clear `DEP_WAIT` on any direct edge already covered by a WAIT path through another producer's transitive ancestors (`WAIT\|RETAIN` demotes to RETAIN-only; `WAIT`-only drops to `DEP_NONE`, the entry stays for pin accounting). Candidates beyond the window keep their WAIT. Runs before the payload flush, so `fanin_wait_count` reflects the reduced readiness set. |
| 6 | **Orch-side wiring / ready publish**: the orchestrator wires live fanout edges into the per-ring dep_pool; zero-fanin and already-completed fanin tasks publish directly to ready queues. Only `DEP_WAIT` edges gate readiness — they count toward `fanin_count` and are linked onto the producer's `fanout_head` for completion notification. A `DEP_WAIT`-only edge releases its submit→wire retention pin **at wiring** (and on the already-completed fast path), so its producer can be CONSUMED without waiting for this consumer; a `DEP_RETAIN` edge keeps the pin until this consumer's `on_task_release`. A `RETAIN`-only edge — produced by step 5.5 when it demotes a redundant `WAIT\|RETAIN` edge — neither gates readiness nor links a fanout node; it only holds the lifetime pin until this consumer's `on_task_release`. |

### 7.3 Orch-Side Fanout Wiring

A newly allocated slot has `fanin_refcount / fanin_count` of `0/0`. A task
with no predecessors reaches `1/1` when the orchestrator finishes wiring.
Tasks with no predecessors or with all producers already complete skip
dependency pool allocation and go directly to the routed ready queue.

For tasks with live producers, the orchestrator does the following.

1. Set `fanin_count = fanin_wait_count + 1`. The extra reference prevents
   producer completions from releasing the task while wiring is in progress.
2. For each `DEP_WAIT` edge, hold the producer's `fanout_lock` while checking
   its state. Count a completed producer immediately or link the consumer
   into the live producer's `fanout_head`.
3. Add the completed producer count and the wiring reference to
   `fanin_refcount` in one atomic operation.

Whichever thread reaches the threshold calls `route_ready_once` to release
staged work and queue any remaining work.

The scheduler's completion handler mirrors this:

1. **Acquire** `fanout_lock`, mark `task_state = COMPLETED`, read `fanout_head`, **release** lock
2. Traverse fanout list, incrementing each consumer's `fanin_refcount`
3. Under `fanout_lock`, detach the list and publish `CONSUMED` only if the task is `COMPLETED` and `fanout_refcount == fanout_count`.

This protocol guarantees every consumer is accounted for exactly once.

### 7.4 Scope Mechanism (`SIMPLER_SCOPE`)

Scopes control the lifetime of intermediate buffers. Each scope:

- Tracks tasks submitted within it via a flat `scope_tasks[]` buffer partitioned by `scope_begins[]`
- At `scope_end()`, releases each task's scope reference by setting the high bit in `fanout_refcount`. Reclamation requires completion, matching counts and in-order retirement.

```cpp
SIMPLER_SCOPE(rt) {
    // Tasks submitted here belong to this scope
    rt_submit_aic_task(FUNC_QK, args);
    rt_submit_aiv_task(FUNC_SF, args);
}
// scope_end: scope reference released from all tasks above
```

**Output tensor lifetime — single-scope only.** `submit_task` returns a
`TaskOutputTensors`, and `get_ref(i)` hands back a `const Tensor&`. Both are
backed by pointers into the submitting task's `TaskPayload::tensors[]`,
which lives in a ring-buffer slot. After `scope_end` and the last retained
consumer release, the scheduler can retire the completed task. Once the
published watermark passes it, a later allocation can reuse the slot and
overwrite the same tensor storage in place.

Therefore the `TaskOutputTensors` instance, the references it returns, and
any pointer derived from them MUST NOT outlive the `SIMPLER_SCOPE` in which
submit was called. The typical safe pattern is:

```cpp
SIMPLER_SCOPE() {
    TaskOutputTensors outs = rt_submit_aic_task(FUNC_QK, args);
    const Tensor &y = outs.get_ref(0);
    // Use y here and in subsequent submits within the same scope.
}   // outs and y both go out of scope; no dangling references can escape.
```

Anti-patterns that compile but silently break:

```cpp
const Tensor *kept = nullptr;
SIMPLER_SCOPE() {
    TaskOutputTensors outs = rt_submit_aic_task(FUNC_QK, args);
    kept = &outs.get_ref(0);          // escapes the scope
}
// `kept` still points at a payload slot. After enough submits in later
// scopes, the slot is reused and `*kept` aliases an unrelated task's
// tensor — a wrong-tensor read with no runtime diagnostic.

TaskOutputTensors outs;               // declared in outer scope
SIMPLER_SCOPE() {
    outs = rt_submit_aic_task(FUNC_QK, args);
}
const Tensor &t = outs.get_ref(0);    // same hazard: outs survives scope
```

This invariant is intentionally not runtime-checked. A reused slot carries
a different but valid `owner_task_id`, so an assertion based on
`owner_task_id` cannot distinguish "still the original task" from
"silently aliased to a newer task". Treat the rule as a static contract,
verified by review.

---

## 8. Scheduler

### 8.1 Thread Model

The runtime selects `min(4, usable)` active AICPU threads and requires at
least two usable CPUs. One thread runs orchestration. The others share
the detected clusters. On a 24-cluster device with four active threads,
the assignment is as follows.

| Thread | Role | Cores |
| ------ | ---- | ----- |
| 0 | Scheduler | 8 AIC + 16 AIV |
| 1 | Scheduler | 8 AIC + 16 AIV |
| 2 | Scheduler | 8 AIC + 16 AIV |
| 3 | Orchestrator | none |

### 8.2 Scheduler Main Loop

Each scheduler thread runs a tight loop with two main phases:

**Phase 1 — Completion Handling**:

- Poll register `COND` on each managed core
- On `TASK_FIN_STATE`, record the subtask completion. Once all subtasks and any deferred conditions finish, the scheduler publishes `COMPLETED` under `fanout_lock` and notifies consumers. The task reaches `CONSUMED` only after the scope and all consumer references are released. The scheduler can then advance the contiguous retirement watermark.

**Phase 2 — Dispatch** (full model in §8.6):

- Service each source (normal ready ▸ speculative early) in occupancy order — `sync_start`
  Tier-0 ▸ MIX ▸ AIC/AIV, idle ▸ pending — popping from the matching shape-based ready queue
  (lock-free MPMC Vyukov queue, one per resource shape)
- Build `DispatchPayload` from `TaskDescriptor` with `task_id`, `subslot`, `kernel_id`, and `core_type`
- Write task pointer to `Handshake.task`, signal AICore via register `DATA_MAIN_BASE`

After these phases, the scheduler updates profiling headers and checks for termination (all tasks completed and orchestrator done).

### 8.3 Ready Queue Design

Ready queues use a lock-free bounded MPMC (Vyukov) design:

- One `ChipReadyQueue` per resource shape — 3 shapes (`NUM_RESOURCE_SHAPES`): `MIX`
  (AIC+AIV cluster), `AIC`, `AIV`. Alongside `ready_queues[]` there is a per-shape
  `ready_sync_queues[]` (sync_start Tier-0) and the speculative `early_dispatch_queues[]` /
  `early_sync_start_queue` — see §8.6 for the full source × tier model.
- **Push** — The orchestrator or scheduler routes ready work by `active_mask.to_shape()`, using the sync lane for sync_start cohorts. Fully staged work can bypass the ready queues (§8.6).
- **Pop**: scheduler threads pop from the queue matching the idle core's resource shape
- Per-slot sequence counters prevent ABA problems
- `enqueue_pos` and `dequeue_pos` are on separate cache lines to avoid false sharing

### 8.4 Watermark Advancement (last_task_alive)

When a task reaches `CONSUMED`, the scheduler tries to advance `last_task_alive` up to the published ring head.

```text
advance_ring_pointers(ring_id):  // protected by per-ring advance_lock
    head = acquire_load(ring.fc.current_task_index)
    while last_task_alive < head:
        if acquire_load(task_state[last_task_alive & mask]) != CONSUMED: break
        last_task_alive++
    sync_to_sm()  // release-store last_task_alive
```

This is protected by a per-ring try-lock (`advance_lock`) in `RingSchedState`, ensuring only one scheduler thread advances a given ring's watermark at a time. If a scheduler thread changes a ring head to `CONSUMED` but loses this try-lock, it sets the ring bit in `advance_pending_mask`. Scheduler no-progress iterations drain that mask: each pending ring retries the same in-order `advance_ring_pointers()` under `advance_lock`, leaves the bit set while the lock is still busy, and treats a successful watermark advance as scheduler progress.

For ring-heap stall triage, a `CONSUMED` head whose ring bit is still set means no retry has acquired `advance_lock` and cleared the deferred request yet. If the bit clears and the published `last_task_alive` remains pinned, the stall is outside this deferred consumed-head advance path.

### 8.5 SchedulerContext

All scheduler-side state and methods live in `SchedulerContext` (`runtime/scheduler/scheduler_context.h`). It is held as a `sched_ctx_` member of `AicpuExecutor`; `AicpuExecutor` is a thin wrapper that owns the lifecycle atomics and the orchestration SO handle, and delegates everything else to `SchedulerContext`.

Public surface (called from `AicpuExecutor::init/run/deinit`):

| Method | Phase | Purpose |
| ------ | ----- | ------- |
| `pre_handshake_init(runtime, aicpu_thread_num, sched_thread_num, regs_base)` | leader, once per run | Initialize scheduler state with the resolved thread counts and latch `regs_base` before the handshake |
| `post_handshake_profiling_init(runtime)` | DFX leader, after assignments | Publish the core mapping and initialize profiling after the scheduler handshake barrier |
| `bind_runtime(rt)` | device-orch only | Wire `sched_` to `rt->scheduler` once the orchestrator thread creates `rt` |
| `resolve_and_dispatch(runtime, thread_idx)` | per scheduler thread | Main dispatch loop |
| `shutdown(thread_idx, runtime)` | per thread on exit, before the completion count | Account for owned cores when PMU is enabled on a healthy run. With a bound runtime and a successful handoff on a decoupled 4-thread, 72-core run, each scheduler retires 18 cores and the orchestrator retires the remaining 18. See [worker retirement](../../../../../docs/troubleshooting/a2a3-worker-retirement.md) for abort and failure handling. |
| `on_orchestration_done(runtime, rt, thread_idx, total_tasks)` | orchestrator thread | Latch task count, fold inline-completed tasks, publish `orchestrator_done_` and report a latched orchestration error to `handle_failure` |
| `deinit()` | once per run | Reset coordination, bindings, active tracker counts and masks, and idle hints. Unused core ID slots may retain their values. |
| Read-only accessors | various | `aic_count()` / `aiv_count()` / `is_completed()` / `completed_tasks_count()` |

The scheduler implementation is split by responsibility:

- `scheduler_completion.cpp` — completion polling, drain protocol
- `scheduler_dispatch.cpp` — task dispatch loop and helpers
- `scheduler_failure.cpp` (shared TMR AICPU source) — setup failure release, local error publication, shared failure routing and stall classification
- `scheduler_cold_path.cpp` — exit checks, timeout reporting, owner-local core diagnostics, profiling, lifecycle (`pre_handshake_init` / `handshake_partition` / `handshake_owned_clusters` / `post_handshake_init` / `post_handshake_profiling_init` / `deinit`), core management (`assign_cores_to_threads` / `assign_own_clusters` / `emergency_shutdown`), and `on_orchestration_done`

On the decoupled path, each scheduler calls `assign_own_clusters()` after
`handshake_owned_clusters()`. On the serial path, `post_handshake_init()`
calls `assign_cores_to_threads()`. Both paths fill the core ID map before
`CoreTracker::init()` publishes the cluster count. Multi-scheduler runs then
publish the initial `IdleCoreHint` for each owner. The hint only guides
dispatch. Cooperative retirement leaves dispatch ownership unchanged.

**No-progress timeout.** Each scheduler times its own running cores, including
during orchestration and sync-start retries. A drain reports how many blocks
this scheduler staged in that attempt. Waiting for capacity leaves the clock
unchanged.

After observing the final task count, an idle scheduler that reaches its
deadline reports it in `IdleDeadlines` and keeps polling. Once all schedulers
have reported, each confirms at an idle loop boundary and pauses dispatch
while the others confirm. New work invalidates the confirmations. A pending
sync-start drain releases the participants so they can acknowledge the drain.
Only unanimous confirmation with unfinished tasks indicates a stall. This
keeps a FIN that has cleared its slot but has yet to reach the shared completion
count from looking like a dependency deadlock. Regular dispatch does not update
the deadline mask.

**AICPU failure handling.** Once AICores have launched, the action depends on how far orchestration has progressed:

- If `run_orchestration` rejects the callable, arguments, or runtime setup, `AicpuExecutor::run` passes the failure to `SchedulerContext::handle_failure`. It releases `runtime_init_ready_` while `rt` is null. Each scheduler skips dispatch, retires its own cores, and reaches the completion gate. The orchestrator contributes its execution return to the terminal record.
- With a bound runtime, `on_orchestration_done` or a scheduler's idle check can observe a shared fatal code. The handler preserves that code. A scheduler that detects a progress timeout enters through `handle_timeout_exit`. The handler attempts to latch `SIMPLER_ERROR_SCHEDULER_TIMEOUT` (`200201`). The winning reporter publishes the stall classification and task/core information.
- For a shared fatal, progress timeout, or explicit abort, `begin_emergency_shutdown` elects one thread to request retirement of all cores via `emergency_shutdown`. The timeout reporter and the retirement owner can be different threads. All participants still run their own teardown and contribute to the terminal result. An exit request alone does not establish that a core acknowledged it.
- When FIN reports a completion error or the asynchronous wait list fails during polling, the detecting scheduler calls `handle_failure` with `LocalSchedulerFailure`. It preserves the first scheduler code and reporter, adds its reporter bit and stops dispatch before the next ready task in that iteration. A ready queue that cannot accept a requeued task reports `SIMPLER_ERROR_READY_QUEUE_OVERFLOW` (`200101`) through the same handler. Participants retire their own assigned cores on exit. A concurrent emergency request can claim those cores first.

### 8.6 Dispatch model — two sources, sync tiers, occupancy order

`resolve_and_dispatch` places ready and speculative work onto AICore cores under one
occupancy model. Two orthogonal axes decide *what* runs and *where*:

- **Source** — `NORMAL` work has reached its readiness threshold and can launch on
  pickup. `EARLY` work can be staged before readiness. Its non-zero `src_payload`
  gates execution until a doorbell releases it. Normal queues take priority.
- **Cohort** — `SYNC_START` (an SPMD cohort that must launch atomically) vs `REGULAR` (each
  block launches independently). "is it ready" (source) and "does it need a rendezvous"
  (cohort) are orthogonal.

Within a source, `sync_start` takes priority. For regular work, `run_staging_order`
tries local IDLE placements before PENDING placements and considers MIX first in
each phase. PMU disables PENDING placement.

Each scheduler publishes a three-bit `IdleCoreHint` for idle AICs, idle AIVs and fully idle
clusters (MIX). It samples its own tracker at core assignment, after a dispatch batch that can
occupy idle cores (IDLE placement or any MIX batch, including MIX PENDING) and when a completion
batch releases cores. Pure AIC/AIV PENDING placements leave idle bits unchanged and skip the
update. A matching peer hint can defer local PENDING placement so an idle peer can pick up the
work. The sample can be stale. It grants no ownership and is never used for deadlines or the
synchronized capacity check in a drain.

#### Queues

| Source | Regular lanes | sync_start lane |
| ------ | ------------- | --------------- |
| NORMAL (ready) | `ready_queues[MIX\|AIC\|AIV]` | `ready_sync_queues[MIX\|AIC\|AIV]` (per-shape) |
| EARLY (speculative) | `early_dispatch_queues[MIX\|AIC\|AIV]` | `early_sync_start_queue` (single) |

A task routes to the sync lane iff `task_attrs.requires_sync_start()`. Each queue scan
visits the sync lane before the regular lane (`sync_start > MIX > C/V`). A drain can
hand off one ordinary MIX wave between full-width groups as described below.
Early dispatch requires *both* normal lanes to be empty. An empty MIX queue skips
its dispatch call. If all early queues are empty, the scheduler skips the early
pass. A concurrent enqueue remains visible to the next scan.

#### Full-width ready MIX priority and handoff

A ready sync MIX using all three lanes of every configured cluster holds one
registration from its first queue publication through dispatch publication.
Popping or requeuing that task does not release or duplicate the registration.
An ordinary ready MIX consumer checks the count after acquiring the batch's
cell sequences and before each attempt to advance the dequeue position. While
the count is nonzero, the regular dispatch pass leaves that batch shared
with its lane demand intact. Both the local and global early sync-start paths
therefore see the ordinary task in the normal queue. A batch that has already
been claimed remains outside this guarantee.

If one producer registers a full-width group and then publishes an ordinary
sibling, the release and acquire on the sibling's queue cell order the
registration before the count check. The local owner or global coordinator
releases the registration once all blocks have been published. It does not
wait for kernel completion. Other shapes and speculative staging do not register.

When the full-width group finishes publishing and another full-width ready
registration remains, the exclusive publisher can take one published ordinary
MIX head before reopening dispatch. This is the sole local owner or the global
coordinator with every owner at the stage barrier. It advances the drain attempt
with a fixed exclusive block limit, at most one cluster wave past the head's
current cursor. Owners continue polling for capacity. Once the entire range
fits, they dispatch their own slices. Idle lanes use running slots and busy
lanes with a free next slot can take pending work, except under PMU where
all used lanes must be idle. No early doorbell gates this ready task. The
coordinator queues any remainder once at the tail, then reopens dispatch.
Other ordinary heads wait for their own turn. The handoff does not apply
to an unpublished queue head or to early sync groups.

**Asymmetry (deliberate):** the normal sync lane is per-shape (3 queues) because a ready sync
cohort can dispatch *inline* when it fits, reusing the per-shape `dispatch_shape`; the early
sync lane is a single, shape-agnostic queue because its per-task owner must make one
all-or-nothing decision. The owner stages locally when its tracker can hold the complete
cohort and falls back to the global drain only when local capacity is short. Both paths use
the same gated, core-counting rendezvous.

#### sync_start local fast path, drain fallback, and rendezvous

A sync_start cohort of `block_num` logical blocks must occupy all of its required core slots
before any core runs. The early Tier-0 owner first asks its own `CoreTracker` for complete
idle+pending capacity. AIC/AIV capacity is counted in cores; MIX capacity is counted in
logical clusters even though each block may stage multiple cores.

1. **Local Case A** — if no global drain is already published and one owner tracker has at
   least `block_num` slots, that scheduler force-gates and stages the entire cohort
   synchronously. It does not modify `sync_start_pending`, the drain generation, or ack
   tokens. Once staging starts it cannot cancel or partially fall back.
2. **Global Case B** — otherwise `enter_drain_mode` uses a CAS on `sync_start_pending`
   (0 → −1) to select one global drain. Scheduler thread 0 coordinates the
   generation-tagged ack tree and checks global capacity before releasing parallel staging.
   If short, it advances the attempt and retries after completions free cores.
3. **Parallel fallback stage** — after thread 0 broadcasts the completed root token, each
   scheduler CAS-claims a block range and stages only its own cores. The generation-tagged
   barrier also serializes a global coordinator with any local staging that raced drain
   publication: the local scheduler cannot ack until its tracker mutations are complete.
4. **Rendezvous launch** — both paths publish every `staged_core_mask` word before storing
   the final `running_slot_count` seed. `try_launch_sync_start_cohort` reads the seed first and then
   the mask; when the counts match **and** the producer has released, one launch-latch winner
   rings every gated core's doorbell together.

Per-task ownership plus all-or-nothing admission prevents two cohorts from each partially
occupying the available cluster set. The global drain remains single-owner; independent local
cohorts may proceed on disjoint scheduler-owned trackers. See the completion path's
`pending_gated` classification for why a promoted-but-still-gated block is not mistaken for a
normal task.

#### Early-candidate gate: producer must publish every block (deadlock avoidance)

Producer-side `propagate_dispatch_fanin` no-ops until the producer is **fully published**:
`published_block_count == logical_block_num`. Normal dispatch, regular early staging, and
both local and global sync staging increment this counter only after the claimed range's
payloads and MMIO dispatch tokens are visible. A staged producer also waits for release and
completion of its owned doorbell pass before exposing fanout.

This is load-bearing: a flagged SPMD producer with more blocks than cores (for example, a
50-block AIC projection on 24 AIC cores) dispatches in waves. If its first wave triggered a
downstream MIX cohort to gate every running and pending slot, the remaining producer blocks
would find no core, never complete, and the cohort rendezvous waiting for producer release would
never ring. Full publication is stronger than full reservation: every producer block has both a
reserved core slot and a launch-visible payload before a consumer can pre-occupy resources.
`next_block_idx` records reservation progress; `published_block_count` independently establishes
publication and early-candidate readiness.

The producer's slot-local dispatch-propagated bit in `lifecycle_flags` and fanout snapshot are
serialized under `fanout_lock` with consumer wiring. Wiring already locks and reads the
producer's 64-byte `ChipTaskSlotState`, so testing this bit does not read a producer payload
cache line. An edge already in the snapshot is counted by scheduler propagation; wiring seeds
an edge added after the claim and enqueues the consumer if that seed completes
`dispatch_fanin`. This gives each eligible producer-consumer edge exactly one early-candidate
contribution regardless of which side acquires the lock first.

An early queue entry may outlive its slot generation. Capacity checks use the
captured lane mask. Under the slot's fanout lock the scheduler checks the
captured ring ID and local task number against the ring's reclaim watermark
before reading the descriptor or payload. The allocator observes this watermark
before taking the same lock to reset a reused slot. An old candidate therefore
cannot read a new task while the orchestrator rebinds the slot.

For ordinary AIC, AIV and MIX tasks, the early owner checks the captured task
ID and STAGING state under the lock when claiming blocks. Release changes
STAGING to DISPATCHED under the same lock. For sync groups, the owner latch
protects the whole cohort once the generation has been validated.
If the early owner wins, release sees the advanced cursor. If release wins, the
early owner cannot claim the remaining range. The ready entry always owns at
least one unclaimed block, so the slot cannot complete and be reused while the
entry waits for a regular pop or a MIX handoff. Both paths release the lock
before preparing payloads, publishing work or walking fanout.

#### MIX per-core placement

A MIX task spans a cluster (1 AIC + 2 AIV). `classify_mix_cluster` admits a cluster whenever
every used core has a free slot; `prepare_block_for_dispatch` then places **per core**
(`to_pending && !is_core_idle`): idle cores → running, busy cores → pending. Cross-core start
skew within a block is tolerated by AICore incore synchronization.

---

## 9. AICore Worker Interaction

### 9.1 Handshake Protocol

Each AICore worker has a `Handshake` struct in shared memory:

| Field | Direction | Purpose |
| ----- | --------- | ------- |
| `task` | AICPU→AICore | Pointer to `DispatchPayload` |
| `control` | AICPU→AICore | 0=normal, 1=shutdown |
| `perf_records_addr` | AICPU→AICore | Performance buffer address |

### 9.2 Register-Based Dispatch

Instead of polling a shared-memory status flag, the production protocol uses hardware registers.

> **Multi-ring note**: `task_id` is 64-bit but registers are 32-bit. A per-core monotonic dispatch counter (`s_dispatch_seq`) replaces `task_id` in register writes to prevent collisions. See [MULTI_RING.md §6](MULTI_RING.md).

| Register | Direction | Usage |
| -------- | --------- | ----- |
| `DATA_MAIN_BASE` | AICPU→AICore | Write `task_id` to dispatch (idle=0x7FFFFFFD); `EXIT_SIGNAL` to shut down |
| `COND` | AICore→AICPU | `[bit31=state, bits30:0=task_id]`: ACK (state=0) or FIN (state=1) |

**AICore execution loop**:

1. Poll `DATA_MAIN_BASE` for value != AICPU_IDLE_TASK_ID
2. Read payload from `Handshake.task`
3. Write ACK to `COND`
4. Execute kernel function via `func_id_to_addr` lookup
5. Write FIN to `COND`

### 9.3 DispatchPayload

Built by the scheduler from `TaskDescriptor`:

| Field | Description |
| ----- | ----------- |
| `task_id` | Mixed-task identifier (for completion aggregation) |
| `subslot` | Which subtask slot this dispatch represents (`AIC`, `AIV0`, or `AIV1`) |
| `kernel_id` | Function ID for this subtask slot |
| `core_type` | AIC or AIV |
| `function_bin_addr` | GM address of compiled kernel binary |
| `num_args` | Number of arguments |
| `args[]` | Tensor addresses and scalar values |

---

## 10. Kernel and Orchestration Loading

### 10.1 Kernel Binary Loading

1. **Host** compiles each kernel source (`.cpp`) into a binary (`.o` or `.so`)
   and packs all children into a single `ChipCallable` buffer alongside the
   orchestration SO.
2. `host_api.upload_chip_callable_buffer(callable)` H2Ds the whole buffer
   once and returns the device address of the ChipCallable header.
3. For each child, the same call computes
   `chip_dev + offsetof(ChipCallable, storage_) + callable->child_offset(i)`
   and stores it at index `child_func_id(i)` of a table it lays in the aligned
   tail of that same allocation. A bind publishes that table's device address
   and length in `Runtime.dev.callable_table_addr_` / `callable_table_len_`.
4. When dispatching, the scheduler reads the table entry for `fid`, casts to
   `const CoreCallable*`, reads `resolved_addr_`, and copies that into
   `DispatchPayload.function_bin_addr`.

### 10.2 Orchestration SO Loading

1. **Host** compiles the orchestration source into a shared library (`.so`)
2. The SO binary is embedded into `Runtime.device_orch_so_storage_[]` and copied to device
3. The orchestrator thread writes the SO to a temp file, calls `dlopen`
4. `dlsym("aicpu_orchestration_config")` returns configuration (expected arg count)
5. `dlsym("aicpu_orchestration_entry")` returns the orchestration function pointer
6. The orchestrator thread creates a `RuntimeContext`, calls the orchestration function within a `SIMPLER_SCOPE`
7. After orchestration completes: `dlclose`, delete temp file

### 10.3 Thread Startup Synchronization

| Flag | Set by | Waited by | Purpose |
| ---- | ------ | --------- | ------- |
| `runtime_init_ready_` | Orchestrator thread | Scheduler threads | Per-run reset and binding finished, or startup failed |
| `orchestrator_done_` | Orchestrator thread | Scheduler threads when `SIMPLER_TMR_SERIAL_ORCH_SCHED_ENABLE=1` | Orchestration ended and no more tasks can be submitted |

The leader initializes the swimlane collector before handshake. At level 3
and above it publishes the full core-to-thread map once, after all schedulers
have joined the DFX handshake or after serial assignment succeeds. The map
records dispatch ownership even when the orchestrator assists retirement.
The orchestrator can finish before assignment and owns dependency collection.

The device constructs the Runtime and its shared-memory handle once per
arena instance. Each execution starts with the following steps.

1. The Orchestrator resets the resident instance, binds the execution's
   operations and core counts, and publishes `runtime_init_ready_`.
2. Scheduler threads wait for this signal before using the instance. On a
   startup error the Orchestrator also signals them, leaving a null runtime
   so they skip dispatch and retire their cores.
3. The Orchestrator runs the orchestration function and signals
   `orchestrator_done_` when submission ends, including on a fatal error.

With `SIMPLER_TMR_SERIAL_ORCH_SCHED_ENABLE=1`, scheduler threads still wait for
`runtime_init_ready_` first, then additionally wait for `orchestrator_done_`
before entering `resolve_and_dispatch()`. The default is off, preserving the
current overlapped orch/sched pipeline. Serial mode is intended for measurement
and debugging. It does not dispatch AICore work until `orchestrator_done_` is
set. Large graphs may still require larger task-ring, heap, or dependency-pool
capacity because no task execution/reclaim happens during graph build.

---

## 11. Orchestration API

The orchestration API is defined in `orchestration_api.h`. Orchestration code depends only on this header.

### 11.1 Core API

| Function/Macro | Purpose |
| -------------- | ------- |
| `rt_submit_task(mixed_kernels, args)` | Submit a mixed task with `MixedKernels` struct |
| `rt_submit_aic_task(kernel_id, args)` | Convenience: submit AIC-only task |
| `rt_submit_aiv_task(kernel_id, args)` | Convenience: submit AIV-only task |
| `SIMPLER_SCOPE() { ... }` | RAII scope for buffer lifetime |
| `rt_orchestration_done()` | Signal orchestration complete |

### 11.2 Parameter Construction

| Function | Description |
| -------- | ----------- |
| `make_tensor_external(ptr, shapes, ndim, dtype)` | Wrap an existing device pointer as a tensor |
| `TensorCreateInfo(shapes, ndim, dtype)` | Describe a runtime-created output buffer |
| `Arg::add_input(tensor)` | INPUT parameter — read by the task |
| `Arg::add_output(create_info)` | OUTPUT parameter — runtime allocates and returns a Tensor |
| `Arg::add_inout(tensor)` | INOUT parameter — existing tensor read then written |
| `Arg::add_scalar(value)` | 64-bit scalar parameter |

### 11.3 Resource Shapes

Tasks are queued by resource shape, which is derived from the `active_mask` in the `MixedKernels` struct:

| Shape | Active Mask | Description |
| ----- | ----------- | ----------- |
| `AIC_ONLY` | AIC only | AIC cores (matrix multiplication) |
| `AIV_X1` | AIV0 or AIV1 only | Single AIV core (vector operations) |
| `AIV_X2` | AIV0 + AIV1 | Two AIV cores |
| `AIC_AIV_X1` | AIC + one AIV | AIC + single AIV core |
| `AIC_AIV_X2` | AIC + AIV0 + AIV1 | Full cluster (AIC + two AIV cores) |

### 11.4 Orchestration Export Interface

Each orchestration `.so` must export:

```cpp
extern "C" OrchestrationConfig aicpu_orchestration_config(uint64_t* args, int arg_count);
extern "C" void aicpu_orchestration_entry(uint64_t* args, int arg_count);
```

---

## 12. Example: Batch Paged Attention

### 12.1 Kernel Configuration (`kernel_config.py`)

```python
KERNELS = [
    {"func_id": 0, "name": "QK",      "source": "aic/aic_qk_matmul.cpp",       "core_type": "aic"},
    {"func_id": 1, "name": "SF",      "source": "aiv/aiv_softmax_prepare.cpp", "core_type": "aiv"},
    {"func_id": 2, "name": "PV",      "source": "aic/aic_pv_matmul.cpp",       "core_type": "aic"},
    {"func_id": 3, "name": "UP",      "source": "aiv/aiv_online_update.cpp",   "core_type": "aiv"},
    {"func_id": 5, "name": "AIV_HUB", "source": "aiv/aiv_hub.cpp",            "core_type": "aiv"},
]

ORCHESTRATION = {
    "source": "orchestration/paged_attention_orch.cpp",
    "function_name": "aicpu_orchestration_entry",
}

@scene_test(level=2, runtime="tensormap_and_ringbuffer")
class TestBatchPagedAttention(SceneTestCase):
    CALLABLE = {"orchestration": ORCHESTRATION, "incores": KERNELS}
    CASES = [
        {"name": "default", "platforms": ["a2a3sim", "a2a3"], "params": {}},
    ]
```

### 12.2 Orchestration Structure

```cpp
void aicpu_orchestration_entry(uint64_t* args, int arg_count) {
    // Unpack args: query, key_cache, value_cache, block_table, context_lens, out, config
    for (q_idx = 0; q_idx < q_loop; q_idx++) {
        for (batch_start = 0; batch_start < batch; batch_start += IN_CORE_BATCH) {
            SIMPLER_SCOPE() {
                // Describe accumulator tensors (oi, li, mi) with TensorCreateInfo
                // Submit AIV_HUB to initialize accumulators
                for (bn = 0; bn < max_bn; bn++) {
                    // Allocate intermediate tensors (sij, pij, mij, lij, oi_new)
                    // Submit QK (CUBE) → SF (VECTOR) → PV (CUBE) → UP (VECTOR)
                }
            }
        }
    }
}
```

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
