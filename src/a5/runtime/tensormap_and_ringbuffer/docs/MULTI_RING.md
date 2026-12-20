# Multi-Ring Buffer Architecture

> Extension to `tensormap_and_ringbuffer`. For the base architecture, see [RUNTIME_LOGIC.md](RUNTIME_LOGIC.md).

## 1. Problem

The single-ring design uses one `last_task_alive` watermark shared by HeapRing, TaskRing, and DepPool. When tasks from an inner scope (e.g., per-block iteration) complete, their resources cannot be reclaimed until **all** prior tasks — including those from the outer scope — also complete. This wastes ring capacity and can trigger deadlocks when ring sizes are small.

## 2. Solution

Split HeapRing, TaskRing, and DepPool into arrays of `CHIP_MAX_RING_DEPTH` (4) independent instances. Each scope depth maps to its own ring, with an independent `last_task_alive` watermark.

```text
Scope depth 0  ──►  rings[0] = { HeapRing, TaskRing, DepPool }
Scope depth 1  ──►  rings[1] = { HeapRing, TaskRing, DepPool }
Scope depth 2  ──►  rings[2] = { HeapRing, TaskRing, DepPool }
Scope depth ≥3 ──►  rings[3] = { HeapRing, TaskRing, DepPool }  (clamped)
```

Inner-scope tasks can now be reclaimed independently without waiting for outer-scope tasks to complete.

## 3. Task ID Encoding

Task IDs are widened from 32-bit to 64-bit to carry the ring identity:

```text
TaskId::to_uint64(task_id) == (ring_id << 32) | local_id
```

`TaskId` is this runtime's own type, declared with its encoding in
`src/common/tensormap_and_ringbuffer/task_id.h`. The encoding is private, so a
factory is the only way to mint a handle and an accessor the only way to read a
field out of one:

| API | Purpose |
| --- | ------- |
| `TaskId::make(ring_id, local_id)` | Compose a 64-bit task ID (`TaskId`) |
| `task_id.ring()` | Extract `ring_id` (bits 39-32) |
| `task_id.local_id()` | Extract `local_id` (bits 31-0) |
| `TaskId::to_uint64(task_id)` | The packed encoding as one integer, for the uses that need a number rather than the handle: log formatting, JSON serialization, hash distribution |

Type changes:

| Field | Before | After |
| ----- | ------ | ----- |
| `TaskDescriptor.task_id` | `int32_t` | `TaskId` |
| `ChipTensorMapEntry.producer_task_id` | `int32_t` | `TaskId` |
| `ChipTaskSlotState.ring_id` | N/A | `uint8_t` (new, denormalized for fast access) |

## 4. Data Structures

### 4.1 ChipRingSet (new)

Bundles the per-ring resources into a single aggregate (`ring_buffer.h`):

```cpp
struct ChipRingSet {
    TaskAllocator task_allocator;
    FaninPool fanin_pool;
};
```

`TaskAllocator` owns both the task window and the heap. The two are always
allocated together, so it checks each before committing to either and needs no
rollback on partial failure — which is why there is no separate heap-ring or
task-ring type to hold.

### 4.2 OrchestratorState (modified)

```cpp
// Before: one set of ring resources, held directly
TaskAllocator task_allocator;
DepListPool dep_pool;

// After: per-ring array (dep_pool moved to scheduler, see §4.5)
ChipRingSet rings[CHIP_MAX_RING_DEPTH];
```

Ring selection: `current_ring_id() = min(scope_stack_top, CHIP_MAX_RING_DEPTH - 1)`.

### 4.3 SharedMemoryHeader (modified)

Per-ring flow control and per-ring layout info are grouped together:

```cpp
struct ChipRingFlowControl {
    std::atomic<int32_t> current_task_index;  // task ring head
    std::atomic<int32_t> last_task_alive;     // task ring tail
    std::atomic<uint64_t> heap_top;           // heap alloc pointer
    std::atomic<uint64_t> heap_tail;          // heap reclaim pointer
};

struct alignas(64) SharedMemoryRingHeader {
    ChipRingFlowControl fc;

    // Layout metadata (set once at init)
    uint64_t task_window_size;
    int32_t task_window_mask;       // task_window_size - 1
    uint64_t heap_size;
    uint64_t task_descriptors_offset;

    // Per-ring data pointers (host-side, set by setup_pointers)
    TaskDescriptor *task_descriptors;
    TaskPayload *task_payloads;
    ChipTaskSlotState *slot_states;

    // Accessors (slot = local_id & task_window_mask)
    TaskDescriptor &get_task_by_slot(int32_t slot);
    TaskDescriptor &get_task_by_task_id(int32_t local_id);
    TaskPayload &get_payload_by_slot(int32_t slot);
    TaskPayload &get_payload_by_task_id(int32_t local_id);
    ChipTaskSlotState &get_slot_state_by_slot(int32_t slot);
    ChipTaskSlotState &get_slot_state_by_task_id(int32_t local_id);
};

// In header:
SharedMemoryRingHeader rings[CHIP_MAX_RING_DEPTH];
```

Per-ring try-locks in the scheduler state prevent concurrent scheduler threads from interleaving watermark writes within the same ring. `FaninPool`/`DepListPool` `reclaim`/`ensure_space` take `SharedMemoryRingHeader&` directly (no `ring_id` or `fc` parameters).

### 4.4 SharedMemoryHandle

`SharedMemoryHandle` borrows the caller's shared memory for initialization and reset.
The orchestrator and scheduler access `SharedMemoryHeader*` directly.
Each `SharedMemoryRingHeader` holds the data pointers for its ring (§4.3).

```cpp
struct SharedMemoryHandle {
    void *sm_base;
    uint64_t sm_size;
    SharedMemoryHeader *header;
};
```

### 4.5 SchedulerState (modified)

```cpp
struct RingSchedState {
    // Cache Line 0: ring pointer (read-only) + hot path (read-write)
    SharedMemoryRingHeader *ring;  // direct pointer, no indirection
    int32_t last_task_alive;
    std::atomic<int32_t> advance_lock;  // multi-thread CAS

    // Cache Line 1+: Orch-side wiring dep_pool, cache-isolated
    alignas(64) DepListPool dep_pool;
};

RingSchedState ring_sched_states[CHIP_MAX_RING_DEPTH];
```

`slot_states`, `task_window_size`, and `task_window_mask` are no longer duplicated — callers access them via `ring->get_slot_state_by_*()` and other ring header accessors. The ring pointer shares cache line 0 with `last_task_alive` and `advance_lock`.

### 4.6 ChipTensorMap (modified)

```cpp
ChipTensorMapEntry** task_entry_heads[CHIP_MAX_RING_DEPTH];
int64_t last_task_alives[CHIP_MAX_RING_DEPTH];
```

Entry validity checks and `cleanup_retired` operate per-ring:

```cpp
bool entry_valid(const ChipTensorMapEntry& e) {
    int32_t ring = e.producer_task_id.ring();
    int32_t local = e.producer_task_id.local_id();
    return local >= last_task_alives[ring];
}
```

### 4.7 Unchanged Structures

| Structure | Reason |
| --------- | ------ |
| `DepListEntry` | Stores `ChipTaskSlotState*` pointer — naturally crosses ring boundaries |
| `TaskPayload` | `fanin_slot_states[]` are pointers — no ring coupling |
| `ChipReadyQueue` | Global ready queues shared across all rings (tasks ready to dispatch regardless of origin ring) |
| `DispatchPayload` | Built per-dispatch, no ring state needed |

## 5. Reclamation

### 5.1 Per-Ring Watermark Advancement

Each ring's `last_task_alive` advances independently. Retirement moves only
the watermark. The slot stays `CONSUMED` with balanced fanout counts until
the orchestrator resets it once for the next allocation. The orchestrator
stores `PENDING` before publishing the new `current_task_index`.

```text
advance_ring_pointers(ring_id, force_publish = false):  // protected by per-ring advance_lock
    head = acquire_load(ring.fc.current_task_index)
    while last_task_alive < head:
        if acquire_load(task_state[last_task_alive & mask]) != CONSUMED: break
        last_task_alive++
    sync_to_sm(force_publish or last_task_alive == head)  // K=16 when batching is enabled
```

Per-ring try-locks in the scheduler state prevent concurrent scheduler threads from interleaving watermark writes within the same ring. A scheduler thread that changes a ring head to `CONSUMED` but fails to acquire that ring's `advance_lock` records a coalesced request in `advance_pending_mask`. Scheduler no-progress iterations retry pending rings under the same lock; a busy lock leaves the bit set, and a successful retry clears the bit before rescanning.

Orchestrator reclaim consumers that see no reclaim progress for 10 ms use the separate `publication_request_mask`. Scheduler thread 0 polls only this mask in productive and no-progress iterations, force-publishes the requested ring watermark, and sets `publication_ack_mask`. Scheduler lock-contention retries never acknowledge an orchestrator request. K=16 batching is enabled only after every reclaim consumer is wired to the current request/ack masks; otherwise each local advance is published.

For ring-heap stall triage, a `CONSUMED` head whose ring bit remains set means the deferred request has not yet been cleared by a retry that acquired `advance_lock`. If the bit clears and `last_task_alive` is still pinned, the stall is not caused by this deferred advance path.

### 5.2 Cross-Ring Dependencies

Dependency edges use `ChipTaskSlotState*` pointers, which naturally span rings:

- Ring 1 task depends on ring 0 producer → ring 0's `fanout_head` linked list contains a ring 1 `ChipTaskSlotState*`
- When ring 0 task completes, it walks its fanout list and decrements ring 1 consumers' `fanin_refcount`
- No special cross-ring logic needed — pointer-based design is ring-agnostic

### 5.3 DepPool Reclamation

DepPool entries are allocated by the orchestrator during Orch-side wiring and reclaimed during watermark advancement:

```text
// Called during ring watermark advancement:
dep_pool_reclaim(ring_id):
    la = ring->fc.last_task_alive
    newest_consumed = la - 1
    mark = ring->get_slot_state_by_task_id(newest_consumed).dep_pool_mark
    if mark > 0:
        ring_sched_states[ring_id].dep_pool.advance_tail(mark)
```

Note: dep entries from ring N's pool may appear in ring M's fanout lists. Reclamation is safe because the entries are accessed during fanout traversal (completion time), which always happens before the consumer task — and therefore the dep entry — becomes eligible for reclamation.

## 6. AICPU Register Protocol Fix

The AICore dispatch protocol uses 32-bit registers. With multi-ring, `task_id` truncation to 32-bit loses the `ring_id`, causing collisions:

```text
Ring 0, local_id=0  →  DATA_MAIN_BASE = 0 + 1 = 1
Ring 1, local_id=0  →  DATA_MAIN_BASE = 0 + 1 = 1  (collision!)
```

AICore uses `last_reg_val` to detect new dispatches — identical values cause skipped tasks and false completions from stale COND registers.

**Fix**: Per-core monotonic dispatch counter `s_dispatch_seq[core_id]` replaces `task_id` in register writes, guaranteeing unique `DATA_MAIN_BASE` values per core regardless of ring origin.

## 7. Configuration

### 7.1 Compile-Time Defaults (per ring)

| Constant | Default | Total (×4 rings) |
| -------- | ------- | ---------------- |
| `CHIP_TASK_WINDOW_SIZE` | 16384 | 65536 |
| `CHIP_HEAP_SIZE` | 256 MB | 1 GB |
| `CHIP_DEP_LIST_POOL_SIZE` | 16384 | 65536 |

### 7.2 Worker Capacity

Pass `RuntimeEnv` to `Worker.init`. Initialization checks the capacities and
copies them once for the worker's lifetime. Each run uses those values, and
the runtime acquires backing when needed. Changing the caller's object after
initialization has no effect.

Each field accepts a scalar for all four rings or a list of four integers.
Zero selects the compile-time default for that resource on that ring.
`ring_task_window` must be a power of two from 4 through 2³⁰, `ring_heap`
is bytes per ring (at least 1024), and `ring_dep_pool` is an entry count from
4 through `INT32_MAX`. The combined layout must also fit the runtime's limits.

| Scope depth | Ring |
| ----------- | ---- |
| 0 | 0 |
| 1 | 1 |
| 2 | 2 |
| 3 or higher | 3 |

```python
from simpler.task_interface import RuntimeEnv

capacity = RuntimeEnv(
    ring_task_window=[8192, 16384, 32768, 65536],
    ring_heap=[128 << 20, 256 << 20, 384 << 20, 512 << 20],
    ring_dep_pool=16384,
)
worker.init(runtime_env=capacity)
```

Scene tests can specify the same settings in the case configuration.
The scene runner uses them when initializing the worker.

```python
config = {
    "runtime_env": {
        "ring_task_window": [8192, 16384, 32768, 65536],
        "ring_heap": [134217728, 268435456, 402653184, 536870912],
        "ring_dep_pool": 16384,
    }
}
```

Use `--enable-scope-stats` to confirm the effective values for a real run. The
first line of `scope_stats/scope_stats.jsonl` includes `task_window_max`,
`heap_max`, and `dep_pool_max`, indexed by `ring`.

### 7.3 Sizing Guidelines

- `task_window` must be ≥ max tasks in any single scope + headroom for concurrent scopes
- `heap` must accommodate peak output buffer allocation across all in-flight tasks on that ring
- `dep_pool` must be ≥ total dependency entries for all in-flight tasks on that ring
- On hardware, back-pressure latency is higher than in simulation — size conservatively
- Adding inner `SIMPLER_SCOPE` reduces peak per-ring usage, enabling smaller sizes
