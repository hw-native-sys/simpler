# Worker Manager — Pool, Progress, and Dispatch

Local task frames carry the submitted callable's 32-byte digest. The child
resolves that digest to its private execution slot; no child-local slot crosses
the mailbox boundary. See
[callable-identity-registration.md](callable-identity-registration.md).

`WorkerManager`, `WorkerThread`, and `WorkerEndpoint` together implement the
**execution layer** of a `Worker` engine. In today's local implementation,
`WorkerManager` owns two pools of `WorkerThread`s (one for next-level workers,
one for sub workers); each `WorkerThread` owns a `LocalMailboxEndpoint` that
drives a shared-memory mailbox consumed by a forked Python child. The child
runs the real worker (a `ChipWorker` for NEXT_LEVEL, a Python callable for
SUB) in its own address space.

The remote L3 design keeps this local fork/shm path behind
`LocalMailboxEndpoint` and reserves the same `WorkerEndpoint` boundary for a
framed `RemoteL3Endpoint` for cross-host NEXT_LEVEL children. A remote endpoint
is not another child loop that polls a shared-memory mailbox; it uses the
contracts in
[remote-l3-worker-design.md](remote-l3-worker-design.md).
The current code includes that `RemoteL3Endpoint` boundary, a socket-backed
simulation transport, and the daemon/session runner used by
`Worker.add_remote_worker()` for sim remote L3 endpoints. HCOMM hardware
profiles are still pending.

For the high-level role of this layer among the three engine components, see
[hierarchical-level-runtime.md](hierarchical-level-runtime.md). For what
runs on the other side of the local mailbox, see [task-flow.md](task-flow.md).
For where dispatched tasks come from, see [scheduler.md](scheduler.md).

---

## 1. `WorkerManager`

```cpp
class WorkerManager {
public:
    // Registration (before init). `granted_sets` sizes the endpoint's run-state
    // table; request frames have a separate fixed count. `mailbox_bytes` is the
    // extent the caller mapped, checked against the grant before the entry is
    // installed.
    void add_next_level(void *mailbox, size_t mailbox_bytes,
                        int child_pid = -1,
                        uint32_t granted_sets = 1);
    void add_next_level_at(int32_t worker_id, void *mailbox,
                           size_t mailbox_bytes, int child_pid = -1,
                           uint32_t granted_sets = 1);
    void add_next_level_endpoint(std::unique_ptr<WorkerEndpoint> endpoint);
    void add_sub(void *mailbox, size_t mailbox_bytes, int child_pid = -1);

    // Lifecycle
    void start(Ring *ring, OnCompleteFn on_complete,
               OnAcceptFn on_accept);              // creates all endpoint lanes
    void stop_workers();                            // marks lanes stopping
    void stop();

    // Scheduler API
    void progress();
    WorkerThread *get_worker_by_id(WorkerType type, int32_t worker_id) const;
    std::vector<int32_t> next_level_worker_ids() const;
    WorkerThread *pick_idle_sub_excluding(
        const std::vector<WorkerThread *> &exclude) const;

private:
    struct LocalNextLevelEntry {
        int32_t worker_id;
        void *mailbox;
        int child_pid;
        uint32_t granted_sets;
    };
    struct LocalSubEntry {
        void *mailbox;
        int child_pid;
    };
    std::vector<LocalNextLevelEntry> next_level_entries_;
    std::vector<LocalSubEntry> sub_entries_;
    std::vector<std::unique_ptr<WorkerThread>> next_level_threads_;
    std::vector<std::unique_ptr<WorkerThread>> sub_threads_;
};
```

`add_next_level_at(...)` is used by the Python `Worker` facade when local L4
children share the NEXT_LEVEL worker id space with remote L3 workers.
Python local Worker children use explicit worker ids rather than deriving
the public worker id from the local worker vector index.

### Responsibilities

- **Pool ownership**: two `std::vector` pools, sized at init from `add_*`
  calls
- **Directed NEXT_LEVEL lookup**: `get_worker_by_id` resolves the exact stable
  target selected by the user; the Scheduler never asks the manager to choose
  another NEXT_LEVEL worker
- **SUB-only idle selection**: `pick_idle_sub_excluding` chooses an idle SUB
  worker not already used by the same SUB group
- **Scheduler-owned progress**: `progress()` advances every endpoint lane from
  the single Scheduler thread
- **Two-step stop**: `stop_workers()` marks lanes stopping while retaining their
  pool entries; Scheduler progress drains terminal events, then `stop()` clears
  the pools

Callable and remote-buffer eligibility is validated against the exact target
during Orchestrator submission. It is not scheduling metadata and is not
stored on the task slot.

---

## 2. `WorkerThread`

There is one `WorkerThread` endpoint-lane object per endpoint (for a local
endpoint, per forked child), but it does not own a thread or dispatch queue.
The single Scheduler thread submits work and owns activation, acceptance,
completion, and shutdown progress across every lane.

```cpp
struct WorkerDispatch {
    TaskSlot task_slot;
    int32_t  group_index = 0;    // 0 for non-group; 0..N-1 for group members
    uint64_t dispatch_id = 0;    // assigned by WorkerThread on submission
    bool prepare_only = false;   // stage for the FIFO successor
};

class WorkerThread {
public:
    void start(Ring *ring,
               const std::function<void(WorkerCompletion)> &on_complete,
               const std::function<void(WorkerDispatch)> &on_accept,
               std::unique_ptr<WorkerEndpoint> endpoint);
    void stop();
    void dispatch(WorkerDispatch d);          // submit on the active lane
    void dispatch_prepared(WorkerDispatch d); // submit on the staged lane
    bool activate_prepared(RunId run_id);
    void progress();                          // called only by Scheduler
    bool idle() const;                        // active lane is free
    bool can_stage() const;                   // capacity for a staged dispatch
    bool busy() const;                        // some lane owns work
    const WorkerEndpointCaps &caps() const;
    int32_t worker_id() const;

private:
    Ring *ring_;                       // reads slot state via ring->slot_state(id)
    std::unique_ptr<WorkerEndpoint> endpoint_;
    std::atomic<uint32_t> inflight_;            // awaiting terminal delivery
    std::atomic<uint32_t> execution_inflight_;  // using execution capacity
    std::vector<LaneState> lanes_;              // active and staged identities
};
```

Every endpoint is progress-driven: Scheduler submission publishes work,
forwards a latched activation when supported, and polls monotonic
`FRAME_STAGED`, `ACCEPTED`, and `COMPLETED` events. The lanes retain each task's identity and preparation disposition.
`execution_inflight_` tracks physical execution capacity. `inflight_` tracks
tasks awaiting final delivery. The Python facade starts the child loops
in `python/simpler/worker.py`.

`WorkerDispatch` begins with `{task_slot, group_index}`. `WorkerThread` assigns
`dispatch_id` under the lane lock before endpoint submission. A submission
failure terminalizes that same identity exactly once. It also sets
`prepare_only` for each staged successor. The endpoint combines this carrier
with `slot.run_id`, `slot.pipeline_lease`, `slot.callable`, `slot.task_args`,
and `slot.config` read from `ring->slot_state(task_slot)`. The request frame
names a run-state entry by index and generation. The entry holds the dispatch
identity through completion, even after the frame has been reused.

The endpoint reserves one active lane and sizes its staging capacity
from the endpoint grant.

- The **active lane** accepts ordinary tasks from the FIFO head.
  `idle()` refers to this lane.
- A **staged lane** holds an eligible single NEXT_LEVEL task from a
  prepared successor. Staging follows FIFO order on the target worker.
  Early activation preserves the task's staged lane while the predecessor
  owns the active lane. FIFO promotion moves the task to the active lane.
- Groups dispatch together after FIFO promotion.

For a group slot with `group_size() == N`, the Scheduler pushes N ordinary
`WorkerDispatch` entries onto N exact NEXT_LEVEL targets, or N distinct idle
SUB workers. `group_index` selects `task_args_list[i]`. There is no
`WorkerPayload` wrapper.

---

## 3. Dispatch via shm mailbox

Each `LocalMailboxEndpoint` drives a `MAP_SHARED` region of at least
`mailbox_size(granted_sets)` bytes, and every registration declares the extent
it mapped so the grant is checked against the region that exists rather than the
one it implies. The Python facade forks one child per mailbox
**before** `WorkerManager::start()` (so the parent has only the Python main
thread when fork runs, avoiding the classical "fork in a multi-threaded process"
hazard) and the child polls the mailbox for the lifetime of the worker.

**Payload transport and execution lifetime are separate.** The region holds a
control frame, a small fixed pool of 64 KiB *request frames*, and a table of
small *run-state entries*:

| Region | Count | Per item | What it bounds |
| ------ | ----: | -------: | -------------- |
| control frame | 1 | 64 KiB | startup and control commands |
| request frames `F` | `MAILBOX_REQUEST_FRAMES` (2) | 64 KiB | concurrent **hand-off** |
| run-state entries `E` | `M = granted + K` | 512 B stride | concurrent **in-flight runs** |

A request frame carries one submission's bytes — callable digest, config, lease,
args blob — and nothing about the run's life. The child copies the blob out,
echoes that frame's generation into the entry its header names, and the parent
takes the frame back while the run it carried is still executing. A run-state
entry carries the run's identity, state, return code, inline error text,
preparation disposition, and the acceptance word the *device* writes — which is
why that word cannot live on the frame, since the frame is gone by then.

The facade allocates the mailbox before the chip child starts. A local
A2/A3 or A5 startup root uses a 64 KiB run-state table to bound its
identity directory. Other startup roles use the native bootstrap count.
Each endpoint registers the grant its child actually published. The parent
validates that the mailbox has room for all entries in this grant.

### Who writes what

| Field | Sole writer | Reader |
| ----- | ----------- | ------ |
| `E.identity{…}`, `E.entry_generation` | parent, on allocate and free | child, identity check |
| `F.state` (`TASK_READY`) | parent | child, acquire |
| `E.frame_consumed_generation` | **child**, once | parent — a **level** |
| `E.state` `FRAME_STAGED → ACTIVATE` | **parent**, identity-checked CAS | child, acquire |
| `E.state` later, `E.error`, `E.error_text` | **child** writes the return code and text before the terminal state, its **final** access | parent, acquire |
| `E.accepted` | **device**, at the kernel-launch marker | parent and child |

Both reclaim decisions are levels rather than pulses, so an observation a poll
misses the next one sees. Every cross-side reference carries
`E.entry_generation` — odd while occupied, bumped even at release — so a frame
left over from a previous occupant of an entry is refused rather than acted on
under the new identity.

At import, Python checks each entry offset against the C++ `offsetof` exported
by the binding. Both sides must agree before a child writes to shared memory.

A child with `granted_sets` resource sets can use
`granted_sets + MAILBOX_REQUEST_FRAMES` run-state entries. This leaves
space for handoffs awaiting a slot while the payload frames are reused.
The smallest direct chip grant bounds the parent's FIFO and lease pool.
Resource reports can tighten or widen admission within that bound at
physical retirement. See [automatic admission](task-flow.md#automatic-run-admission).

A nested Worker follows its own runtime grant. Remote endpoints have one
ordered command lane. Standalone A2/A3 Direct MPI L2 endpoints with a TMR
or HBG grant above one can also stage up to `grant - 1` successors.
The scheduler tracks capacity by logical worker ID and uses the minimum
across devices. See [Direct MPI L2 staging](remote-l3-worker-design/protocol.md#direct-mpi-l2-staging).

### 3.1 Single-set progress path

`LocalMailboxEndpoint::submit_progress` copies `CallConfig`,
`PipelineSlotLease`, the 32-byte callable digest, and the length-prefixed
`TaskArgs` blob into a free request frame and publishes `TASK_READY`. The
Scheduler keeps driving the endpoint lane and observes acceptance or completion
through `poll_progress`; it does not wait inside a task call. A steady-clock
liveness sample turns a child that exits before completion into `ENDPOINT_FAILURE`.

The child uses `_run_mailbox_loop`, polls the base control state and request
frames, resolves the digest to a private local slot, executes the task
synchronously, writes its error tuple, and publishes `TASK_DONE`. Run admission
remains one; the separate control frame prevents a control request from
overwriting task state.

### 3.2 Staged progress path

A `LocalMailboxEndpoint` with a grant greater than one advertises
`supports_frame_staging`. The scheduler thread owns parent progress through
`submit_progress`, `activate_progress` and `poll_progress`. The child runs
`run_staged_frame_loop`, which services control requests, copies request
frames and progresses native work. Request frames limit concurrent handoffs.
The run-state table retains each dispatch beyond that handoff.

The ordinary active dispatch and the staged successor use distinct initial
states:

```text
active:    IDLE -> TASK_READY    -> FRAME_STAGED -> TASK_LAUNCHED
                                                   -> TASK_DONE | TASK_FAILED
successor: IDLE -> PREPARE_READY -> FRAME_STAGED -> ACTIVATE
                                                   -> TASK_LAUNCHED
                                                   -> TASK_DONE | TASK_FAILED
```

`FRAME_STAGED` means that the child validated the dispatch, resolved the
callable and retained an immutable snapshot. The child reports whether
it could prepare a native run. An entry marked `NATIVE_PREPARED` may
receive early activation if the orchestrator authorizes its entire FIFO
prefix. A validated-only entry waits for ordinary head activation.

The parent retains activation requests until the matching entry is
staged. It uses a generation-checked compare/exchange to publish
`ACTIVATE`. The child processes dispatch identities in order. It can
enqueue a prepared successor before its predecessor finishes when the
backend can order their execution and both runs have the resources
required to join. If the check fails the successor keeps its FIFO place.
Shutdown, stale activation and pre-launch errors require cleanup of
unlaunched native tokens exactly once.

Task-frame publication briefly shares the base control mutex so it has a
defined order relative to a control request. Once published, ordinary controls
may run while the device task is active. Registry-mutating controls are
deferred until active and backend-prepared native state is finalized; final
unregister also waits for every published frame using that digest to retire.
The default unbounded control wait follows child liveness through this
deferral. A finite timeout includes the deferral interval and poisons the
endpoint if it expires with completion uncertain.

Each run-state entry holds the protocol version and the dispatch identity
`{run_id, slot_id, generation, dispatch_id, task_slot, group_index, group_size}`.
Parent and child recheck that identity at staging, activation, acceptance,
and completion. A stale identity, invalid state, unresolved control timeout,
or dead child poisons the endpoint. The parent waits for child exit or for
a non-waitable test endpoint to mark every owned entry terminal before
releasing leases. When child exit triggers the failure, the parent preserves
terminal results whose entry identity still matches. It reports an endpoint
failure for the remaining entries.

#### Controlled Calendar groups

A local A5 `host_build_graph` L3 submission can supply `calendar_group` to
`submit_next_level_group`. One DAG node binds 2 to 64 ordered workers and
either one registered chip callable or a matching list of callables.
Default PGO also requires `CallConfig.outer_calendar_hash`. Zero is valid.

| Field | Contract |
| ----- | -------- |
| `version` | 1 |
| `workers` | Exact worker IDs in rank order |
| `domain`, `generation` | Positive communicator identity and incarnation |
| `storage` | 1 to 8192 tuples `(owner, allocation, generation, slot, write, epoch)` |
| `completion_covers_reset` | Must be true. Completion covers peer transfers, final reads and visible reset |
| `samples` | 0, 1 or 3. Defaults to 1. Disabling PGO or feedback suppresses sampling |

All aliases must name the same physical owner, allocation and canonical slot,
including aliases through other domains. Use a single slot for an allocation
without a proven partition. Readers may share a slot. The parent sorts uses
by physical slot and merges duplicate declarations before identifying the
layout. Any write makes the merged use exclusive. The parent reserves the
entire set before handing any member to a child. Changing the logical epoch
cannot release a previous lease. The group terminal releases leases after
confirmed retirement. A blocked scheduler subscribes under the reservation
lock. Release or quarantine wakes subscribers, with a 60-second failure deadline.
Uncertain retirement quarantines the physical key for the parent process
lifetime. Rebuilding a Worker or changing the generation does not clear it.
The allocator must use a distinct allocation ID for genuinely fresh storage.
The process registry retains up to 1,048,576 physical keys, including tombstones.

Each attempt has an independent decision under the task slot. The parent
sends the attempt, prior version, expected identity, sampling policy, rank,
coordinator, mapping ID and storage layout ID in each run-state entry.
Both sides check the same immutable request and the prepared binding.
An older report cannot grant a permit for a newer attempt.

The parent keeps one idle shared region and each child lane retains its
last mapping. An exchange reserves 512 KiB of virtual payload capacity per
rank plus a header and one control slot per rank. A successful group can
return the region to the pool after all members release their exchange
handles. The parent closes admission before resetting a region and
publishes a fresh attempt. Overlap, a different group size or a retained
reader may require another mapping. Each child checks the attempt on
attachment, including when its local mapping is still present.

Each rank publishes a byte identifying which of the last eight group
proofs match its local inputs and version. The status stays immutable for
the attempt. A member can proceed as soon as it sees every publication.
No read acknowledgement is needed for this probe. All ranks resume the
most recent common proof. Without one, the group validates ports and
phase order before reusing any local layout or launching.

Cold preparation sends port declarations to rank zero. These payload
slots require acknowledgements before reuse. Each sender claims a round
before copying. A duplicate sender, a different collective or a cancellation
aborts the exchange and wakes waiting members. On Linux, readers arm a
shared word and wait on process-shared futexes. The exchange deadline is
60 seconds.

A counter wait retains the binding, sample callbacks and plan result across
native prepare retries. When a controlled group at the front of the lane
is waiting for resources, the child can deliver the oldest physically
ended HOST output even if its caller is waiting only for the group.
This releases the retained resources while activation remains gated.
For each member, the host
`node.activate` span measures elapsed time from staging to authorization.
Its attributes include the attempt, proof identity, plan version, commit
state, control record size, bytes sent through each collective and exchange
time in ns. The child span `chip.calendar_permit` records whether the launch
consumed, retained or rejected a permit. It also reports new mappings
(`mappings`, with any parent mapping charged to rank zero), publication
and acknowledgement barriers (`sync_points`) and shared-word wait calls
(`waits`). A stable proof hit takes one publication barrier and no new
mapping. At INFO level the runtime logs the physical plan fingerprint of
each phase, including cache hits.

Each child selects its physical plan locally. It reports the shared contract
identity and version before `NATIVE_PREPARED`. The parent checks that all
members prepared the same version before committing. The physical plans
can differ. An early activation request remains pending.
On abort the parent wakes staged members with peer cancellation set and
no launch permission. On commit it issues one permission per member.
The ordinary and joined native launch paths consume the corresponding
member's permission. A declined joined submission keeps that permission
with its original run for a later launch.

The [A5 Calendar guide](a5-calendar-progress.md) describes the submission,
physical progress checks and PGO plan selection.

### 3.3 Launch acceptance

Launch acceptance is a sticky word in the run-state entry, separate from
`MailboxState`. The parent clears it when allocating the entry.
The native launch call receives the word's address and sets it
only when the real launch boundary is crossed. `FRAME_STAGED`, `ACTIVATE`, and
the parent-side progress bookkeeping never manufacture an ACK.

The parent reports `ACCEPTED` at most once per `dispatch_id`, before its terminal
completion when the real word is observed. A task that fails before launch
still advances the run-level acceptance waiter at terminal completion so the
waiter cannot hang, but that conservative fallback does not set the mailbox
word. Endpoint paths with no earlier native marker retain completion-time
acceptance.

The child inherits the parent's full address space at fork time, so:

- ChipCallable objects (pre-fork allocated) are COW-visible at the same VA
- The Python callable registry is COW-visible
- Tensor data in `torch.share_memory_()` regions is fully shared (MAP_SHARED)

### 3.4 Frame layout

```text
frame + 0:                        int32   state
frame + 4:                        int32   error
frame + 8:                        uint64  reserved task field
                                          or base-frame control sub-command
frame + 16:                       CallConfig config / control args
MAILBOX_OFF_PIPELINE_LEASE:       PipelineSlotLease
MAILBOX_OFF_TASK_CALLABLE_HASH:   uint8[32] callable digest
MAILBOX_OFF_TASK_ARGS_BLOB:       bytes [int32 T][int32 S]
                                        [Tensor x T][uint64_t x S]
MAILBOX_OFF_TEARDOWN_REPORT:      SimplerTeardownReport (40 B)
MAILBOX_OFF_SHUTDOWN:             int32 sticky shutdown request
request-frame trailer:            entry index, entry generation, frame generation
frame tail:                       fixed-size NUL-terminated error message
```

In the run-state entry, four 32-bit status words precede the 64-bit entry
generation and frame consumption acknowledgement. The eight identity words
start at byte 32, followed by the error text at byte 96 and the capacity,
observation and peer cancellation words. Protocol 11 places the Calendar
group record at byte 368. An all-zero record leaves ordinary dispatch unchanged.

The C++ `MAILBOX_FRAME_SIZE`, `MAILBOX_RUN_ENTRY_STRIDE` and
`MAILBOX_RUN_ENTRY_TABLE_OFFSET` constants and the `mailbox_size(granted_sets)`
and `mailbox_run_entry_count(granted_sets)` functions are exported through the
nanobind module, so both ends derive the region's shape from one place.
`mailbox_size` takes and returns `size_t` and refuses a grant outside the
admitted range `[1, MAILBOX_MAX_GRANTED_SETS]`, whose upper end is a 1 TiB cap on
the entry table. Larger grants are rejected by this conservative sizing policy;
their computed size is still representable in a 64-bit `size_t`. Registration
applies the same cap, so the facade cannot size a region for a grant the
registration will reject.
(`MAILBOX_SIZE` is still exported as the size a caller gets when it does not size
the region itself, which in practice is a fixture standing in for the facade.)
Python derives frame slicing and offsets from those bindings where possible. `MAILBOX_ARGS_CAPACITY` ends before the teardown
record, shutdown word, request-frame trailer, and error-message
tail.

`MAILBOX_OFF_SHUTDOWN` carries the termination request on the control base
frame. The state word has three writers — the parent's `CONTROL_REQUEST`, the
child's `CONTROL_DONE`, and the endpoint's return to `IDLE` — so a `SHUTDOWN`
state store is erasable. Only a terminating parent writes the shutdown word,
0 -> 1, and nothing clears it, so a child's serve loop still observes the
request after an in-flight control command completes over it. Both sides write
it before the `SHUTDOWN` state store and read it at the top of every serve-loop
iteration alongside the state word.

If the parent observes child exit while waiting for a control reply, it closes
the endpoint. A published `CONTROL_DONE` for `CTRL_RELEASE_DOMAIN` still
settles that release, including a marker cleanup error after reclamation.
Other control requests report the observed child exit, so a pending
`CTRL_MALLOC` fails before the caller can register the address as a buffer.

`MAILBOX_OFF_TEARDOWN_REPORT` carries the chip child's observation of its own
device teardown, published once on the control base frame after the child's
`ChipWorker::finalize()` returns or raises. It is a record rather than a state
word because its fields only mean anything together: which reset entry ran,
what that call returned, what the recovery wrapper and its post-reset probe
returned, and what the teardown returned, each kept separate so a single error
code cannot conflate "no reset ran", "the reset failed" and "the reset
returned 0 but nothing confirmed it". `schema` at offset 0 is the commit
marker — the child fills the payload first and releases `schema` last, so a
parent that acquire-loads it has the whole record and a parent that finds
anything else has none of it. The parent copies it out in its child-reap loop,
after the child is reaped and before the shared memory is closed, and exposes
it through `Worker.teardown_reports()`.

It is observation only: no field asserts that device work has stopped, and a
confirmed reset invalidates that device generation's allocations rather than
making an old device pointer reusable. The onboard platform runner is shared
by every runtime built on it, so publishing is gated on the runtime's own
`teardown_report_supported_impl` — a2a3 `host_build_graph` opts in, and every
other runtime answers "no observation", which reads back as an uncommitted
record. Remote endpoints have no local mailbox and produce no entry at all.

A chip child that outlives the close deadline is handed to the cleanup
journal, and its record is read there instead: inside the same retry closure,
after the reap succeeds and before the shm is closed. So a late publication is
still collected, and a missing key keeps meaning "never reaped".

### 3.5 Stop and child shutdown

`Worker::close()` first asks the Scheduler to stop admitting dispatch, then
calls `WorkerManager::stop_workers()` while Scheduler callbacks and worker pool
entries are still valid. A `WorkerThread` repeatedly publishes
`SHUTDOWN` on the control base until its frames terminalize; the sticky
shutdown word (section 3.4) is what makes the request itself unloseable, while
the repetition keeps the *state* word from resting on a `CONTROL_DONE` a
concurrently finishing control handler published. The child finalizes any
active native run and marks every
active or staged task frame failed before leaving; the parent drains those
terminal events, brings its in-flight count to zero, and joins the one progress
thread. The Scheduler is joined only after worker threads can no longer invoke
completion callbacks. `WorkerManager::stop()` sends lifecycle shutdown to
every child endpoint before clearing the pools. An idle remote transport stays
open between progress stop and that shutdown send; an endpoint with a pending
task cancels its transport immediately. Native `Worker.close()` releases the
GIL so Python MPI progress can return outbound credit while close waits.

A single-set endpoint has no staged run to cancel; its active task terminalizes
before its dispatcher thread joins. The Python facade owns every
child PID. After native worker teardown it broadcasts `SHUTDOWN` to all child
base frames, reaps them under one shared deadline, and closes their shared-memory
objects. C++ endpoint code may observe or reap an early child exit for liveness
diagnostics, but it does not own the normal `waitpid()` lifecycle.

---

## 4. Local vs. Remote Endpoints

The mailbox protocol is the local endpoint contract. Adding another local
forked worker kind still follows the existing pattern:

1. Define the worker entry point.
2. Write a child-process loop that polls the mailbox, decodes the args blob,
   and invokes that entry point.
3. Register the mailbox via `manager.add_next_level_at(worker_id, mailbox)`
   for an explicit NEXT_LEVEL worker id, `manager.add_next_level(mailbox)` to
   allocate the next stable local id, or `manager.add_sub(mailbox)`.

Remote L3 is different. It cannot reuse the mailbox wire format because the
remote side does not share virtual addresses, fork-time COW registries, POSIX
shm names, or parent-visible child PIDs. The remote design introduces a
transport-neutral endpoint under `WorkerThread`: `LocalMailboxEndpoint` wraps
this local mailbox path, while `RemoteL3Endpoint` sends framed TASK, CONTROL,
COMPLETION, HEALTH, and SHUTDOWN messages over the negotiated transport.

The implemented `RemoteL3Endpoint` incrementally sends TASK frames and polls
COMPLETION frames through `RemoteL3Transport`. CONTROL/CONTROL_REPLY exchanges
remain serialized on the same ordered command lane, and an independent
simulation health lane is monitored throughout. Python remote worker specs open
a session through `simpler-remote-worker`; the endpoint is schedulable only
after the session runner reports `HELLO READY`.

The direct MPI path uses that same endpoint with `MpiDirectTransport`. A
single launcher owns rank 0 (L4) and ranks 1..N (L3), without the daemon.
`MpiDirectTransportHub` provides byte credit and frame routing, while a Python
progress thread performs MPI calls. Its health check covers idle sessions;
normal teardown sends `SHUTDOWN` and drains each rank's exact echo before
closing the hub. Executors stop and join their heartbeat sender before sending
that echo, so the controller consumes every preceding heartbeat before MPI
finalization. Every rank in the launcher world must use the same runtime
protocol revision. See the
[direct MPI example](../examples/workers/l4/vector_add_mpi_direct_l3/README.md)
for launcher ownership, failure handling, and polling costs.

A control request issued while a remote task is in flight waits for that task
to complete or for endpoint progress to stop. The command and task share one
ordered socket lane, so the remaining task runtime is part of the control
request's worst-case latency.

### 4.1 Nested fork ordering (L4+ Worker children)

When an L4 Worker has L3 Worker children, `init()` is eager and the fork
sequence nests recursively — the whole tree is READY when `L4.init()` returns:

```text
L4 parent process
  ├─ _init_hierarchical(): Worker(4) + HeapRing mmap (before fork)
  └─ _start_hierarchical() (inside init()):
       ├─ fork L3 child  ────────►  L3 child process:
       │                              inner_worker.init()  ← eager, recursive
       │                                ├─ Worker(3) + L3 HeapRing
       │                                └─ _start_hierarchical() forks L3's
       │                                   sub/chip children and blocks on their
       │                                   INIT_READY, THEN publishes INIT_READY
       │                              _child_worker_loop()  (dispatch only)
       ├─ await every L3 child's INIT_READY (whole subtree ready)
       └─ register mailbox with L4's Worker
```

Each inner Worker inits **inside its forked child process** so its own
children are forked from the correct parent. Because the inner `init()` is
eager and blocks on its descendants, a child publishes `INIT_READY` only after
its whole subtree is ready, so readiness propagates recursively up to
`L4.init()`. The L4 parent never sees L3's sub/chip grandchildren — they're
L3's responsibility; if startup fails, they are reclaimed via the child's
process-group cancellation domain, not the resource_tracker.

**Key invariant**: `Worker(N)` and its HeapRing are created before any
fork at level N. Children inherit the `MAP_SHARED` mmap at the same virtual
address. C++ scheduler threads start only after all forks at that level.

---

## 5. Why this layering

Three decisions that led here:

### 5.1 Why not fork per task?

Forking per submit eliminates the mailbox and serialization, but costs
~1-10 ms per fork (COW page-table setup for a large parent image). For
thousands of tasks per DAG, the overhead dominates. Pre-forked pool amortizes
fork across many dispatches.

### 5.2 Why slot pool on parent heap, not shm?

The scheduling state (TaskSlotState.fanin_count, fanout_consumers,
fanout_mu) is parent-only — Scheduler and Orchestrator read/write it, but
children never do. Putting the slot in shm would force cross-process atomics
and shm-safe containers for no benefit. See
[task-flow.md](task-flow.md) §11 for full rationale.

### 5.3 Why one progress owner for every child?

Alternative: one thread per child, each driving its own endpoint. Rejected
because `submit_progress` / `poll_progress` never wait for child completion, so
a dedicated thread has no completion to block on — it spins for as long as its
child is busy, and N children cost N spinning cores. The Scheduler already wakes
on completions and already owns the dispatch decision, so folding progress into
it costs one poll round per iteration and removes both the threads and the queue
that fed them.

Not waiting for completion is not the same as never blocking: `submit_progress`
still takes `mailbox_mu_`, and the second bullet below is what that costs.

What that trades away:

- One endpoint's progress latency is now bounded by the whole round, since a
  single thread visits every lane in turn rather than each lane having its own
- A blocking call reached from the progress path stalls every lane, not just
  its own. `submit_progress` waits on `mailbox_mu_`, which `run_control_command`
  holds while it blocks on the child; see the comment at that acquisition in
  `worker_manager.cpp`

What is unchanged: per-child work still queues per child. Directed NEXT_LEVEL
work waits in child `i`'s ready FIFO if that child is busy, while SUB work may
use another idle SUB child.

---

## 6. Related

- [hierarchical-level-runtime.md](hierarchical-level-runtime.md) — where this
  layer fits in the three-component engine
- [task-flow.md](task-flow.md) — what `ChipWorker::run` receives
- [scheduler.md](scheduler.md) — the producer of `WorkerThread::dispatch`
  calls
