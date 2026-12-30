# Orchestrator — DAG Submission Internals

Callable identity update: the Python facade validates `CallableHandle` objects
and passes callable digest/kind/namespace metadata into the C++ Orchestrator.
Older `callable_id`/`cid` examples below are target-local or historical
internals, not public submit arguments. See
[callable-identity-registration.md](callable-identity-registration.md).

The user's orchestration thread builds the current task arguments, resolves
tensor views and explicit handles to producer IDs, and manages scopes.
The Scheduler owns the live DAG. It records edges, schedules endpoints,
publishes results and releases references. A resident callback can read
one Group's result and submit another while the same run remains open.

For the high-level role of the Orchestrator among the three engine components,
see [hierarchical-level-runtime.md](hierarchical-level-runtime.md). For what
flows through `submit`, see [task-flow.md](task-flow.md).

---

## 1. Python Facade and C++ Internal API

The Python user's orch fn receives a `simpler.orchestrator.Orchestrator`
facade. `submit_next_level` and `submit_next_level_group` enqueue DAG nodes and
return opaque `TaskHandle` objects. A later `TaskArgs.add_dep(handle)` or
`TaskArgs.add_dep_wait(handle)` uses the handle to add an edge that tensor-tag
inference cannot derive.
`submit_sub` and `submit_sub_group` still return `None`.

Use [`orch.get_tensor_data(tensor, indices)` and
`orch.set_tensor_data(tensor, indices, value)`](buffer-abi.md#reading-and-writing-host-elements-in-orchestration)
for individual Host elements. The caller must order these accesses with
conflicting tasks. An `OUTPUT` can be read after it has been produced on
readable storage.

[`orch.host_view(tensor)`](buffer-abi.md#reading-host-input-metadata-in-orchestration)
reads ready Host inputs during graph construction. The Worker reuses local
buffers and active Direct MPI mappings, including staging loans and borrowed
windows. A mailbox callback borrows inherited shared inputs and heap
slices for the invocation. Forwarding alone needs no mapping. A local
heap view must end within its allocating scope.

For an explicitly allocated buffer, `release_buffer()` requests eviction
from the mailbox children. If an exported view prevents eviction, release
the view and retry with the same closed handle. If a mailbox control
times out, close and recreate the Worker.

The view refers to the receiving process's storage,
which may already contain a copy transferred by MPI.

`TaskArgs.snapshot_for_replay()` copies tensor views, tags, transfer requests,
`no_dep` flags and scalars into an independent builder for local `submit_next_level` or
`submit_next_level_group` calls. It returns `None` for explicit task dependencies,
CCU bindings, `TensorTransfer.MAP`, remote sidecars, domain-context bindings,
file-backed heap slices (`SHARED_FD_SLICE`) and Region-private `VMM_SHAREABLE` handles.

The snapshot does not copy tensor data or extend any resource lifetime. Keep
buffer addresses and identities stable and retain the buffers and any resources
named by scalars until the last replay completes. Never replay intermediates
from `orch.alloc()` or `worker.alloc_shared_tensor()` across runs. Their heap
slots can be reused after scope exit and consumer completion, even when a
fork-inherited `FORK_SHM` view yields a snapshot.

Each submission infers dependencies for the current run and applies the usual
submission checks. Device allocations are checked against the target worker.
The runtime cannot verify the lifetime of fork-inherited host addresses or
resources named by scalars.

The C++ `SubmitResult` name is an alias of the same run-scoped handle:

```cpp
class Orchestrator {
public:
    // --- Internal submit API (tags inside TaskArgs drive deps) ---
    SubmitResult submit_next_level(const CallableIdentity &callable,
                                    const TaskArgs &args,
                                    const CallConfig &config,
                                    int32_t worker,
                                    const std::vector<int32_t> &eligible_worker_ids = {},
                                    const RemoteTaskArgsSidecar &remote_sidecar = {},
                                    std::shared_ptr<TaskCompletion> completion = {});
    SubmitResult submit_next_level_group(const CallableIdentity &callable,
                                          std::vector<TaskArgs> args_list,
                                          const CallConfig &config,
                                          const std::vector<int32_t> &workers,
                                          const std::vector<std::vector<int32_t>> &eligible_worker_ids = {},
                                          const std::vector<RemoteTaskArgsSidecar> &remote_sidecars = {},
                                          std::shared_ptr<TaskCompletion> completion = {});
    SubmitResult submit_next_level_group(const CallableIdentity &callable,
                                          const LocalGroupTemplate &group,
                                          const CallConfig &config,
                                          const std::vector<std::vector<int32_t>> &eligible_worker_ids,
                                          std::shared_ptr<TaskCompletion> completion = {});
    void plan_sub_hosts(
        const std::vector<TaskArgs> &members, std::optional<int32_t> worker_id,
        std::vector<RemoteTaskArgsSidecar> &sidecars
    ) const;
    SubmitResult submit_sub(
        const CallableIdentity &callable, const TaskArgs &args, std::optional<int32_t> worker_id = std::nullopt,
        std::shared_ptr<TaskCompletion> completion = {}, std::vector<RemoteTaskArgsSidecar> sidecars = {}
    );
    SubmitResult submit_sub_group(
        const CallableIdentity &callable, const std::vector<TaskArgs> &args_list,
        std::vector<RemoteTaskArgsSidecar> sidecars = {}
    );

    // --- Intermediate-buffer allocation (runtime-owned lifetime) ---
    uint64_t alloc(const std::vector<uint32_t> &shape, DataType dtype,
                   const CanonicalIdentity &identity);

    // --- Internal lifecycle ---
    std::shared_ptr<RunState> begin_root_task(
        bool hold_activation, bool enqueue_before_success,
        std::shared_ptr<CompletionCallbackThread> predecessor_callback);
    void wait_root_accepted(RunState &run);
    void wait_root(RunState &run);
    bool wait_root_for(RunState &run, double timeout_seconds);
    bool root_done(RunState &run) const;
    RunId begin_run();
    void close_run_submission(RunId run_id);
    void fail_run_submission(RunId run_id, std::exception_ptr error);
    void wait_run_accepted(RunId run_id);
    bool run_accepted(RunId run_id) const;
    void wait_run(RunId run_id);
    bool wait_run_for(RunId run_id, double timeout_seconds);
    bool run_done(RunId run_id) const;
    void release_run(RunId run_id);
    void scope_begin();
    void scope_end();

private:
    // ... components: Ring, TensorMap, Scope, and the RunState registry
};

struct TaskHandle {
    RunId run_id;
    TaskSlot task_slot;
};
using SubmitResult = TaskHandle;
```

Python does not expose either field or a public constructor. A handle is valid
only within the run that issued it. The builder checks the run ID and
issued slot IDs without borrowing producer storage. The Scheduler recognizes
retired successes and still propagates failures from completed tasks.

For single tasks and NEXT_LEVEL Groups, callers can also supply
a fresh `TaskCompletion`. The scheduler publishes its terminal outcome before
reclaiming the task slot. This allows the caller to observe the result before
the orchestration function returns, including after the task's nested scope
has closed. The run fence still reports failures and covers run-wide cleanup.

The submitting thread polls the native completion flag when it calls
`TaskCompletion.wait()` without a timeout. At L3, this also applies to
`RunHandle.wait()` and `result()` when the submitter owns the native wait.
Budget one logical CPU for the polling thread and allow the Scheduler to
run concurrently. On parent cancellation, the run waiter checks the
cleanup outcome under the completion lock, even if cleanup failed before
the Scheduler could publish a terminal run state.

Other threads, including a later thread that reuses the submitter's ID,
use a condition variable. So do timed waits, run waits above L3, and
waits when the runtime could not store the submitter's identity. The Python
binding releases the GIL during either wait. Both paths observe the same
success or failure.

An unresolved success dependency on this or an earlier FIFO entry can
require the submitting thread to return from the callback first. While
that fence is held, an unbounded wait for a pending task raises a logic
error in the task's own builder or in a completion callback that must
return to release the fence. Other callers can wait after submission.
Polling and bounded waits remain available.

Python `Worker.submit` manages the run and its outer scope through private
bindings. During the callback the builder checks arguments and posts task
registrations and scope releases in FIFO order. After closing the outer
scope, `seal_run_resources` snapshots the resource declaration on the run.
`close_run_submission` posts a final command holding that run and releases
the builder. The caller gets a `RunHandle` without a Scheduler acknowledgement
and can build another run if capacity allows.

The Scheduler processes the close command after the preceding registrations
and scope releases. It checks the snapshot against the registered tasks,
marks submission closed and refreshes lease and activation eligibility.
It never reads the next callback's scope. A registration failure triggers
cancellation and reaches the caller through feedback and the run handle.

A resident callback can submit many Groups before posting close. Each
Group can deliver feedback while the callback is still running. Both
submission patterns use the same queue and run fence.

**Before submitting overlapping runs**, follow the
[two caller obligations for asynchronous runs](comm-domain.md#caller-responsibilities-for-asynchronous-runs).
Protect local storage through copyback and order conflicting accesses across
ranks. A local device finishing its work cannot establish that a peer has
finished reading its window.

A `RunHandle` holds the native `ChipRun` at L2 or the root `RunState` at
L3 and above. Each waiter holds its own reference through the native wait.
The numeric run ID still identifies the submission for cancellation and
resource cleanup. A resident callback can observe individual Groups
through their `TaskCompletion` objects while the root remains open.

`RunHandle.done` polls the matching native run fence. `wait(timeout)` supports
bounded waits without cancelling or corrupting the run, and repeated waits
replay the same terminal result. The handle keeps its `Worker`, callback
arguments, configuration, and run-owned cleanup state alive until completion.
`Worker.close()` rejects new submissions and drains operation leases plus
accepted handles within one cleanup budget before tearing down the worker
tree. If that budget expires, teardown remains unattempted and the closed
worker retains the handles/tree for a later `close()` retry.

Register the root orchestration once. `Worker.run` waits for the submitted
run to finish. The next example runs two batches with the same entry.

```python
entry = worker.register(orchestration, kind="orch")
worker.run(entry, first_args, config)
worker.submit(entry, second_args, config).wait()
```

L2 `submit()` returns a `RunHandle` for the run admitted by its native
lane. The lane checks resource capacity and backend support when deciding
whether to prepare and enqueue a successor. Successful `wait()` or
`result()` completes the run and its required finalization.

At L3 and above, graph callbacks remain serialized. `begin_run` waits
for room in the FIFO under the current admission capacity. A successor
can begin building before a lease is available. Closing its submission
makes the run eligible for a lease, which `refresh_leases_locked`
assigns in FIFO order. Existing leases survive a capacity reduction.
Physical retirement removes the run from the FIFO, returns its leases
and closes its ready queues once. Admission uses the smallest reported
endpoint capacity. A later result wakes result waiters and applies any
changed capacity reports without repeating execution retirement. See
[automatic run admission](task-flow.md#automatic-run-admission).

The active head can dispatch tasks while its callback is still building.
Early activation of a successor requires every earlier run to close
submission and all its dispatches to reach acceptance without a known
error. Both the scheduler and explicit observers consult this same
contiguous prefix. Local chip tasks sharing a domain also need
[ordered activation](comm-domain.md#declaring-domains-for-early-enqueue)
on every participating chip. If permission is available at dispatch,
L3 sends each chip `TASK_READY`. Otherwise the scheduler can stage
eligible work with `prepare_only`. A prepare-only request needs activation,
and `success_predecessor` holds execution until the predecessor succeeds.
The backend checks whether it can enqueue the successor and order its
execution behind the predecessor. Physical retirement still controls
FIFO head promotion.

An [independent L4 request](worker-topology.md#independent-l4-requests)
can use a different child's active lane without waiting for the FIFO
head's dispatch receipts. It enters `EXECUTING` with its own lease and can
retire before the head.

Python direct-control calls inside a callback must precede its first task
submission and wait for that run to hold the FIFO head. Ownerless control
requires the Worker's control reservation and quiescence. Device-touching
run cleanup additionally retains its ordered-cleanup barrier until published.

Remote L3 submit adds two hidden pieces of metadata: final eligible worker-id
sets and optional `RemoteTaskArgsSidecar` entries aligned by tensor index.
The orchestration registration defines the eligible children. Direct MPI
binds ordinary Host tensors and registered device references to the target.
A `RemoteTensorRef` selects the owning child or, for an imported window,
its importer. Explicit `RemoteTensorRef.host_inline(...)` values require an
`INPUT` tag. The Orchestrator checks placement, [handle ownership and
access](direct-mpi/buffers.md#resident-remote-buffers) for every member
before committing the slot.
For NEXT_LEVEL tasks, `worker`/`workers` are required stable worker IDs.
For SUB tasks, `register(fn, children=[...])` and `submit_sub(..., worker=id)`
use the parent's SubWorker IDs. Explicit IDs must be unique among that
parent's SubWorkers and may overlap its NEXT_LEVEL IDs. Python maps each
explicit ID to a dense native slot in declaration order after the compute
children. Directed tasks use a per-target FIFO for a local SubWorker or a
Direct MPI CPU rank on any declared host. Untargeted submissions with an
unrestricted handle use the full SubWorker pool.

---

## 2. Submitting work to the Scheduler

Single tasks and Groups share one handoff. The builder reserves a parent
slot, registers it with the run and current scope, and fills its arguments.
It posts the run, slot ID and deduplicated producer IDs to the Scheduler.
The returned handle identifies the task even while registration is queued.

Each submission records the Buffer identities of its current arguments for
the run and checks device allocation ownership and liveness on the selected
worker. Tensor placement and transfer requests determine which host mapping
and device reference checks apply. An argument with a remote descriptor
cannot also supply a local storage reference, even with `no_dep=True`.

Debug diagnoses conflicting writes within a task. Release leaves that
obligation to the caller. Both builds use overlapping views across tasks to
establish ordering. See the
[Buffer ABI](buffer-abi.md) for the argument validation rules.

### Finding producers

The builder collects explicit handles and calls `TensorMap::resolve_task`
once for all member views. It reads the previous writers before publishing
any member's outputs. Each producer carries two properties. A retaining
edge keeps the producer's storage live. A Device-only edge may qualify
for [local FIFO ordering](#group-ordering-within-a-run). Repeated edges
combine retention by OR and Device-only eligibility by AND.

Every TensorMap key starts with the current `RunId`. Local tensors use a
canonical backing identity and, for device memory, the owning child.
Remote buffers use `(address_kind, owner_worker_id, buffer_id, generation)`.
The builder checks overlapping views in owner coordinates, including
views submitted through an import on another worker. See the
[descriptor rules](direct-mpi/protocol.md#remotetensordesc).

| Tag | Read prior writers | Publish writer |
| --- | ------------------ | -------------- |
| `INPUT` | ✓ | — |
| `OUTPUT` | — | ✓ |
| `INOUT` | ✓ | ✓ |
| `OUTPUT_EXISTING` | — | ✓ |
| Any tag with `no_dep=True` | — | — |

The flag is local to this submission. The [invocation tag](user/reference/python-api.md#tensor-argument-directions)
still determines access checks and transfers, and travels to the callee.
Provide explicit dependencies for conflicting uses of an untracked entry,
including later consumers of its writes.

`TaskArgs.add_dep(*handles)` retains producers. `add_dep_wait(*handles)`
only orders execution. Both wait for success, propagate failure and
prevent early Device dispatch across that edge. Neither writes TensorMap.

### Registering a task

The Scheduler runs `register_dependencies` in submission order. It checks
the previous task on each target chip, chooses an eligible pipeline lease,
and attaches the consumer to live producers. For a retaining edge it also
charges the producer and saves a reverse edge for release. A successful
producer that still owns storage can be retained without adding a wait.
An already failed producer fails the consumer.

The Scheduler sets the number of outstanding waits and the run's acceptance
count before publishing PENDING or READY. It routes READY work through
[`enqueue_ready`](scheduler.md#1-queue-topology). The builder can continue
constructing tasks without waiting for dispatch.

`Scheduler::post` transfers a command without waiting for it, including
the [final close command](#1-python-facade-and-c-internal-api).
Operations that need a reply, such as cancelling a failed submission,
use `Scheduler::invoke` to observe prior posts and wait for their command.

---

## 3. `submit_next_level_group` — N workers, 1 DAG node

A group task is a single DAG node that executes in parallel on N workers.
Each worker gets its own `TaskArgs`. The node reaches COMPLETED when all
members and required producer outcomes succeed.
A [resident loop](user/reference/python-api.md#group-feedback)
observes each Group via its own `TaskCompletion` while the run stays open.

For local and Direct MPI L3-to-L2 CHIP groups, including an L3 under L4,
`submit_next_level_group` accepts either one `TaskArgs` per worker in a list
or one [`GroupTaskArgs` template](user/reference/python-api.md#grouptaskargs).
Both forms return one `TaskHandle` for the entire group.

In a template, tensors can be shared, selected by position or sliced with
an affine offset. Scalars can be broadcast or supplied as a
list or tuple in worker order. The caller chooses the position and values of
any logical shard indices and counts in the CHIP signature. The parent
resolves each distinct communication domain against the live Worker and maps
the submitted worker IDs to domain ranks. Local submissions use the matching
device contexts. Direct MPI carries the domain binding in the same metadata
as an explicit group. Each L2 resolves its own context. Repeated context
slots retain their positions in the CHIP scalar ABI.

Generated HOST callbacks pass a tensor array directly to `GroupTaskArgs.add_tensor`
as a list or tuple of descriptors in logical rank order. Each descriptor keeps
its own strides and byte offset. For a leading-axis selection on a dense tensor,
the callback passes the local shape, local strides and physical row pitch in
bytes to the same method.

For a named communication window, pass the tuple from
`simpler.group.window_members(domain, workers, slot, shape, dtype)` to
`add_tensor`. The tuple follows the submitted Worker IDs. For example,
domain members `[7, 25]` and targets `[25, 7]` select domain ranks `[1, 0]`.
An L3 owner can select a Direct MPI window without a local device context.
An L3 borrowing an L4 domain can select only its own granted workers.

Each submission snapshots the current template and domain references.
L3 checks every tensor view against its target and access grants before
publishing the group. TensorMap sees the exact view for each logical rank,
including the byte offset and strides. L3 looks up the producers of every
member's inputs before registering any of the group's writes. A bad member
fails submission before any member can run.

For a local shared template, the builder visits every rank and Tensor column
once to validate the current view and target. It produces three records from
that visit, each with a different lifetime.

| Record | Owner and use |
| ------ | ------------- |
| Buffer references | The Run retains each distinct allocation through release. Repeated uses still require a live grant for the current worker and descriptor. |
| Read and write views | The builder queries only the current Run's writers. When none exist it can skip read records. It still registers writes including INOUT. `no_dep=True` skips lookup and publication for the column. Authorization and resource checks still apply. |
| Admission ranges | The builder merges each backing's ranges and write intent. Device ranges include strides. Host ranges cover the backing. Once the Run has retired any tasks, a suffix cannot prove whole-Run independence. |

The same checks apply to successive Groups in a long-lived callback and
Groups in separate Runs. Every submission encodes the current columns and
scalar values. The Scheduler attaches the resolved edges after the builder
posts the registration command.

For an eligible local CHIP group, the `LocalGroupTemplate` overload of
`submit_next_level_group` stages one immutable template for all targets.
Device-only and scalar-only groups can use this path on TMR even when
the Worker manages Host mappings. The L3 task slot leases a
[pool block](worker-manager.md#shared-template-lifetime) until `CONSUMED`,
including cancellation.
Reordering targets changes which rank each worker executes. Domain contexts
follow worker IDs. The user callable receives only the arguments specified
by its signature.

Direct MPI and submissions with `ccu_bindings` use explicit member payloads.
The same applies when operands need individual storage references or Host
mapping metadata, including fixed-window aliases, `MAP` requests and
TMR retention of registered Host buffers. For these groups L3 expands the
template before dispatch, using a helper pool for groups larger than two.

Each live domain keeps the most recent window views per slot, keyed by worker
order, shape and dtype. Both input forms check the submitted descriptors
against the owning Worker's Host buffer registry, live HeapRing scopes and
device allocations. The Worker checks each current operand against its target
and descriptor, including repeated uses of a backing. It collects identities
that the run has not yet retained. The Worker checks all owned domains named
by tensor operands, context arguments and CCU bindings on every submission.
Resolving a context during argument binding or template expansion does not
register a use. Only after every member and domain passes validation does
the Worker record the Group's domains and Buffer identities before dispatch.
A rejected submission releases its new Direct MPI Host views and registers
no new local TMR Host mappings or child cleanup obligations. Earlier accepted
submissions and outer arguments keep their original lifetimes. Once validation
succeeds, the run takes ownership before native dispatch because a submit may
raise after publishing work. An explicit `orch.get_domain()` still records
the caller's own use immediately. Physical retention of native
windows across the run is independent of these access checks.

Callers submit tasks that wait for same-level peers as one complete group.
Submitting those members as independent singles can start one member before
its peers are READY, leaving the running member unable to finish.

Both overloads call `submit_impl`. The list overload passes the full member list.

```cpp
SubmitResult Orchestrator::submit_next_level_group(
    const CallableIdentity &callable, std::vector<TaskArgs> args_list,
    const CallConfig &config, const std::vector<int32_t> &worker_ids,
    const std::vector<std::vector<int32_t>> &eligible_worker_ids,
    const std::vector<RemoteTaskArgsSidecar> &remote_sidecars,
    std::shared_ptr<TaskCompletion> completion
) {
    return submit_impl(
        WorkerType::NEXT_LEVEL, callable, config, std::move(args_list), worker_ids,
        eligible_worker_ids, remote_sidecars, std::move(completion)
    );
}
```

`submit_impl` validates one unique, eligible target per member and prepares
the state and outcome vectors while the slot is BUILDING. The Scheduler
checks both vector sizes before claiming the Group for dispatch.

The scheduler checks every target before claiming the group FIFO head.
Ordinary dispatch uses a free active lane and request capacity on each
target. A Group from a later run can use staged lanes while the active
lanes are busy under the [cross-run ordering rules](comm-domain.md#declaring-domains-for-early-enqueue).
For an authorized local CHIP Group the initial frame lets each L2 bind
and enqueue independently. No member waits for its peers to finish Host
preparation or for a separate `ACTIVATE`.

Both [local request forms](worker-manager.md#34-frame-layout) dispatch
member `i` to `workers[i]`. For an explicit multi-member group the endpoint
encodes `task_args_list[i]`. For a shared group the list is empty. Each L2
uses `group_index` and `group_size` from its run-state entry to construct its
own `TaskArgs` from `slot.group_payload`. It acknowledges the frame once
the copy completes and can reuse its mapping on later submissions.

### Group ordering within a run

Local CHIP Groups can queue early when each target chip's previous
submission is the same Group and the two Groups use the same chip set.
Allocations, SUB work and work on other chips do not change that order.
Group member order may differ. The Orchestrator checks the current
arguments in each Group's own logical rank order, for both member lists
and shared templates. The optional `TaskCompletion` only observes the result.

| Relation to the preceding Group | Earliest dispatch |
| ------------------------------- | ----------------- |
| Independent | As soon as resources and other dependencies permit. Sharing workers adds no DAG edge. |
| Only inferred Device dependencies local to each chip | Each chip can queue behind its own preceding work. The producer stays live until the consumer finishes. |
| An inferred Host dependency or an explicit `add_dep` or `add_dep_wait` | After the whole preceding Group succeeds, even if a Device dependency also exists. |

If a Device producer is waiting on another task when the consumer is
submitted, its dispatch releases the consumer's queue-order wait.
Other dependencies still apply. Producer completion propagates errors
and does not release that wait a second time.

The run needs a second pipeline slot to overlap Groups. Every target must
have room for the next request and must have accepted the preceding Group
into its native queue or finished it. A frame copy alone does not establish
acceptance. L3 sends `TASK_READY` on the staged lane of a busy chip and
the active lane of an idle chip. L2 preserves execution order on each chip.
When the endpoints or available capacity cannot support this, the scheduler
uses ordinary dispatch and honors all completion waits.

The first member failure stops further dispatch for the run and cancels
pending dependents even through an already queued Group. Peers may have
launched and written outputs. L3 requests cancellation of unlaunched
members and drains outstanding work. If completion remains unconfirmed,
the Worker retains the affected resources through teardown.
A Device consumer can start early, but its successful feedback waits for
the producer's final status. A producer error reaches both the dependent
feedback and the run fence. The caller must
[protect copyback and synchronize implicit cross-rank accesses](comm-domain.md#caller-responsibilities-for-asynchronous-runs)
for overlapping Groups as well as overlapping runs.

---

## 4. `submit_sub` — Python callable leaf

The SUB child resolves the Python function by callable digest. In Direct
MPI, Python calls `plan_sub_hosts` before pinning any Host mappings.
Native admission repeats the check with pinned views. The sidecars carry
eligible FDs and the costs of feasible placements. The scheduler charges
the copy budget for the actual endpoints. A group waits for all required
imports and uploads before publishing any TASK. See the
[Host transfer and failure rules](direct-mpi/protocol.md#task-payload).

```cpp
SubmitResult Orchestrator::submit_sub(
    const CallableIdentity &callable, const TaskArgs &args, std::optional<int32_t> worker_id,
    std::shared_ptr<TaskCompletion> completion, std::vector<RemoteTaskArgsSidecar> sidecars
) {
    std::vector<int32_t> targets;
    if (worker_id) targets.push_back(*worker_id);
    return submit_impl(
        WorkerType::SUB, callable, CallConfig{}, {args}, std::move(targets), {}, std::move(sidecars),
        std::move(completion)
    );
}

SubmitResult Orchestrator::submit_sub_group(
    const CallableIdentity &callable, const std::vector<TaskArgs> &args_list,
    std::vector<RemoteTaskArgsSidecar> sidecars
) {
    return submit_impl(WorkerType::SUB, callable, CallConfig{}, args_list, {}, {}, std::move(sidecars));
}
```

---

## 5. Ring (slot and per-scope heap allocator)

`Ring` owns three correlated per-task resources:

1. A **monotonic task id** — allocated on every `alloc()`, shared across
   all rings. There is no fixed window and no modulo wrap at L3: slot
   state lives in parent-process heap (never crossed into child workers),
   so the ring-index addressing scheme L2 needs for shmem descriptors
   buys us nothing here. A monotonic `int32_t` gives ~2 billion ids per
   globally quiescent compaction interval.
2. **`MAX_RING_DEPTH = 4` independent shared-memory heap slabs**
   (Strict-1; matches L2's `CHIP_MAX_RING_DEPTH`). Each slab has its own
   `mmap(MAP_SHARED | MAP_ANONYMOUS)` region, bump cursor, FIFO
   reclamation pointer, and mutex / cv. A task's ring is chosen by
   **scope depth**:

   ```cpp
   ring_idx = std::min(scope_depth, MAX_RING_DEPTH - 1);
   ```

   Scopes at zero-based depth 3 and deeper share the innermost FIFO.
   The mapping is taken in the Worker ctor —
   *before* any fork — so forked child workers inherit every ring at
   the same virtual address range. `heap_ring_size` on the Worker ctor
   is the **per-ring** size (default 1 GiB → 4 GiB total VA reservation;
   physical pages stay lazy).
3. The **per-task slot state** (`TaskSlotState`) lives in a table keyed by
   task id and shared across rings. Each slot records its `ring_idx` and
   absolute `ring_slot_idx` within that ring. A live slot keeps its address
   when other slots are added or removed. A lookup after retirement returns
   `nullptr`.

```cpp
struct AllocResult {
    TaskSlot slot;
    void    *heap_ptr;          // nullptr when alloc(0)
    uint64_t heap_end_offset;   // byte offset within the selected ring
    int32_t  ring_idx;          // which of the MAX_RING_DEPTH rings was used
};

class Ring {
public:
    // Initialise MAX_RING_DEPTH heap rings, each of heap_bytes.
    // Total VA = MAX_RING_DEPTH * heap_bytes.
    void init(uint64_t heap_bytes,       // per-ring, default 1 GiB
              uint32_t timeout_ms);      // default 10 s

    // Pick ring = min(scope_depth, MAX_RING_DEPTH - 1); reserve a
    // slab from that ring (blocks on its cv) and stamp the slot state
    // with ring_idx / ring_slot_idx.
    AllocResult alloc(uint64_t bytes = 0, int32_t scope_depth = 0);
    void            release(TaskSlot sid);      // FIFO-advances THAT slot's ring
    TaskSlotState *slot_state(TaskSlot sid);
    void            reset_to_empty();           // rewinds every ring
    void            shutdown();

    // Per-ring introspection
    void    *heap_base(int32_t ring_idx) const;
    uint64_t heap_size(int32_t ring_idx) const;
    uint64_t heap_top (int32_t ring_idx) const;
    uint64_t heap_tail(int32_t ring_idx) const;
};
```

**Back-pressure is per-ring**: only the selected ring's heap can be full
for a given `alloc()`. `alloc()` spin-waits on that ring's cv while
other rings remain fully usable; if `timeout_ms` elapses with no
progress, it throws `std::runtime_error`. That surfaces as a Python
exception so users can enlarge `heap_ring_size` on the `Worker` instead
of deadlocking.

**Alignment**: every heap allocation is rounded up to `HEAP_ALIGN = 1024 B`
(matches L2's `PACKED_OUTPUT_ALIGN`, Strict-3).

**Each heap ring reclaims in FIFO order.** A task requiring no heap
bytes takes only a task slot. A nonempty allocation appends the
heap end offset and a release flag to that ring's `positions` deque.
`release(slot)` marks the position at `ring_slot_idx - last_alive`,
removes the released prefix and advances the ring's heap tail. Inner
scopes can reclaim space independently of outer scopes on other rings.

**Physical execution.** Each registered task contributes one to
`RunState.pending_physical_tasks`. Its slot counts outstanding END events
in `pending_ends`. A multi-member Group also records which members have
reported END so a duplicate cannot release execution credit twice.
Consumption settles any members skipped before launch. Only the last
outstanding member removes the task's contribution. A closed submission
can return execution credit before its result is ready.

**Run completion and compaction.** Every committed slot increments
`RunState.active_tasks`. The transition to `CONSUMED` decrements the
owning run's count exactly once. The run fence requires closed submission
and a zero count. On `release_run()`, the Scheduler retires that run's
remaining slot records between traversals, even while other runs are
live. A reservation that fails before registration has no Scheduler
borrowers and the builder releases it directly. The entire ring can
reset only when no registered runs or live slots remain.

During an open, unsealed run the Scheduler can reclaim successful CONSUMED
slots in batches. It schedules reclamation after the current traversal so
no live callback can be walking their edges. Long-lived allocations and slow
consumers can leave gaps. The Scheduler keeps intervals of retired IDs
and compacts `RunState.task_slots`. Member END records live in each slot
until its retirement. A failed or cancelling run keeps the records needed
for cleanup.

A held `TaskCompletion` keeps the result after slot retirement, and an earlier
successful handle remains a satisfied dependency within this run. A partial
resource history cannot authorize early launch across runs. The builder
continues to use TensorMap for dependencies inside the current run.

The Python worker still tracks each distinct Buffer identity used during
the run so that `release_buffer()` can reject premature release. Reusing
the same two sets of buffers bounds that bookkeeping as well.

**Locking.** Each ring has its own `mu` and `cv`. The shared
`next_task_id_` and slot table are guarded by a separate `slots_mu_`.
`alloc()` holds ring.mu (back-pressure wait + reserve in-ring position),
releases it, then takes `slots_mu_` briefly to publish the new slot —
no nested locking. `reset_to_empty()` takes `slots_mu_` first and each
ring's mu sequentially. Readers that need both lock in the same order.
An ordinary caller posts one retirement command before removing the run
from the registry. The command keeps the run alive until the Scheduler
finishes its current traversal. A rejected post leaves the run registered.
The last release requests compaction in the same command, even when that
run had no tasks. Result delivery can finish before this command runs.
The Scheduler holds the registry lock across the idle check and ring reset.
If another run has registered, the reset is skipped. Single-subtree release
still waits for its Scheduler command to finish.

Shutdown drains accepted commands before freeing the ring. If asynchronous
retirement fails, the Scheduler continues draining admitted runs. New
admissions report the first error. Explicit close reports the error after
native shutdown and child cleanup, including when no later run was submitted.

**Ownership by role**:

| Field | Writer | Reader |
| ----- | ------ | ------ |
| `next_task_id_`, `slot_states_` | `alloc`, `retire_consumed`, `reset_to_empty` under `slots_mu_` | `slot_state`, `slot_run_id`, `next_task_id` |
| `rings_[r].top`, `rings_[r].positions` | `alloc`, `release` under `rings_[r].mu` | `release` under `rings_[r].mu`, introspection accessors |
| `rings_[r].tail`, `rings_[r].last_alive` | `release` under `rings_[r].mu` | same; `reset_to_empty` |
| `slot.ring_idx`, `slot.ring_slot_idx` | `alloc` (stamped before return) | `release` |

---

## 6. Scope

Scope solves two concerns at once:

1. **Lifetime anchoring** — keep a producer available to later consumers
   in its scope. The Scheduler releases the reference in submission order.
2. **Per-scope reclamation** — an inner scope on a separate HeapRing (§5)
   can reclaim positions independently of long-lived outer allocations.

`fanout_total` counts retaining consumers and scope references. A terminal
task reaches `CONSUMED` when `fanout_released >= fanout_total + 1`, including
the task's own release (§8). This releases its heap position, if any. Actual
heap reuse follows FIFO order, and slot metadata follows the retirement
rules in §5.

`Scope::scope_begin()` pushes a frame on the builder's stack.
`register_task(slot)` adds the slot to that frame before the builder
charges its scope reference. The frame retains the slot IDs in submission
order until the Scheduler accepts the release command. If publication fails,
submission cancellation detaches the remaining frames from that run and
releases their scope references. A running consumer keeps its own reference
until it finishes.

The outer scope counts toward `MAX_SCOPE_DEPTH = 64`. The zero-based
`current_depth()` selects the ring.

| Where you are | `depth()` | `current_depth()` | Ring |
| ------------- | --------- | ----------------- | ---- |
| outer (Worker.run-only) scope | 1 | 0 | 0 |
| `with orch.scope():` | 2 | 1 | 1 |
| nested x 2 | 3 | 2 | 2 |
| nested x 3 | 4 | 3 | 3 |
| nested x 4 or deeper | >= 5 | >= 4 | 3 (clamp) |

### User-facing API

```python
def my_orch(orch, args, cfg):
    with orch.scope():                             # ring 1
        orch.submit_next_level(chip_a, a_args, cfg, worker=0)
        orch.submit_next_level(chip_b, b_args, cfg, worker=1)
    # Scope release is queued. Outer allocations can remain live on ring 0.
    orch.submit_next_level(chip_c, c_args, cfg, worker=0)  # ring 0
```

`with orch.scope():` is the recommended form. Raw `orch.scope_begin()` /
`orch.scope_end()` are exposed too, primarily for advanced use where the
context manager would be awkward (e.g., scopes that span a user-level
state machine).

### Why `scope_end` is non-blocking

The Orchestrator posts the entire nonempty vector as one Scheduler command.
The command follows the registrations in that scope. It releases each scope
reference once. A terminal slot can reach CONSUMED immediately during this
command. A live task or retained producer waits for its remaining releases.

A caller can wait for a Group's `TaskCompletion` without closing the outer
scope. `Worker.run` waits for the run fence, including run-wide cleanup.

---

## 7. TensorMap

`TensorMap` maps a run and backing identity to the writers of live byte
ranges. Disjoint slices of one backing may have different producers.
`lookup_overlapping` returns all writers whose footprints intersect the
input view. A covering write supersedes previous views. A partially
covered writer remains relevant to the rest of its view.

### Semantics

- **RAW (read-after-write)**. `INPUT` and `INOUT` collect overlapping writers.
- **WAW (write-after-write)**. An `INOUT` update depends on overlapping
  writers because it needs the incoming value. `OUTPUT` and `OUTPUT_EXISTING`
  only register the new writer. A pure overwrite still conflicts with live
  writers of the same storage. Order it after those writers explicitly.
- **WAR (write-after-read)**. TensorMap does not record pure readers.
  Before writing an overlapping view, wait for all outstanding readers
  with [manual dependencies](war-anti-dependency.md). This applies to
  `INOUT` as well as pure outputs. For a producer P, reader R and overwrite W,
  P → R alone leaves R and W free to race. Adding R → W orders all three.

These rules apply within one Run. Across Runs the caller must ensure
readiness and prevent conflicting use of borrowed storage.

### Retirement

Before inserting a write, the builder journals its key on the slot.
A successful writer retires its journal on CONSUMED. A failed writer
returns its ring position at the same point but keeps its mapping until
a covering write supersedes it or submission closes.
An overlapping `INPUT` or `INOUT` submitted after scope exit therefore
inherits the error. Disjoint views can still run. A partial overwrite
does not split the old view, so a read of just the overwritten portion
can still inherit the failure.

`retire_outputs(run_id, slot, std::move(output_keys))` transfers the
journal under a short inbox lock. The builder
drains the inbox before each task, lookup, insertion or size check, then
erases entries outside the inbox lock. Run ID, key and producer ID must
all match. An old journal cannot remove a replacement writer or a writer
in another run. If inbox allocation fails, the intact journal is applied
directly under the map lock.

---

## 8. Task State Machine

```text
FREE → BUILDING → PENDING → READY → RUNNING → COMPLETED → CONSUMED
           │          │        │          │
           └──────────┴────────┴──────────┴─→ FAILED ───→ CONSUMED
```

### Publication and failure

The builder initializes a BUILDING slot before posting its registration.
Only the Scheduler wires edges and publishes readiness. Registration and
completion are serialized. A completion either visits an attached consumer
or settles the producer before the consumer registers. A task with no live
waits goes straight from BUILDING to READY.

If slot registration with the run throws, the builder returns the unowned
Ring reservation. Once the run owns the slot, cancellation can reclaim a
partially built task using its scope record, producer references and output
journal. Callback, validation and command publication errors are
synchronous. A failed publication that leaves an owned slot also fails
submission if the callback caught the exception.

The Scheduler records the first asynchronous failure on the run. A failed
registration wakes the affected task's feedback immediately, including
when a resident callback is waiting before it can close. Later tasks
cannot register against partial edges. Close cancels unstarted work.
An execution or registration error reaches `RunHandle.wait()` after
running tasks return their resources or the Worker
[isolates resources with unconfirmed completion](execution-model.md#errors-and-cancellation).
It cannot escape through an unrelated submission. `Worker.run()` waits
for the same outcome.

A failed producer prevents unstarted consumers from dispatching. A running
consumer keeps its resources through terminal delivery and cannot report
success after its producer fails. Cancellation marks unstarted members and
prepares the reference lists before committing releases. Retrying cleanup
must never release the same producer twice.

### Fanout-release threshold

The Scheduler consumes a COMPLETED or FAILED slot when
`fanout_released >= fanout_total + 1`. Each retaining consumer and each
scope reference contributes one release. The extra release is the task's
own terminal event. A result can be readable while a reference still keeps
the storage alive.

---

## 8b. `alloc(shape, dtype, identity)` — runtime-owned intermediate buffers

`alloc` reserves a slot and a 1024-byte-aligned HeapRing slab. The builder
registers the scope and publishes a whole-backing TensorMap entry for a
nonempty allocation. It posts a command to record the synthetic task's
self-release and mark it COMPLETED. No endpoint dispatch is required.
A failure before publication leaves the terminal release to cancellation.

A retaining consumer pins this storage without adding a completion wait.
Once all references are released, the Scheduler retires the journal and
releases the heap position. The ring reuses the slab in FIFO order.

### Tag semantics for write-after-write

The [producer lookup rules](#finding-producers) apply to `orch.alloc()`
as well. An `INOUT` update that needs the old value looks up the current
producer and retains it. A pure overwrite skips this lookup, so its tag
alone cannot keep the allocation slot alive. Keep the allocating scope
live through those uses. For task-owned storage use a retaining `add_dep`
edge when a producer handle is available. Use `add_dep_wait` only when
the storage lifetime is already guaranteed.

Ordinary submissions take a slot without allocating a HeapRing slab.
Use `orch.alloc()` for an intermediate with scope-managed storage.

### `heap_ring_size` and back-pressure

The HeapRing size is a `Worker` ctor parameter, surfaced on the Python
`Worker` as `heap_ring_size=` (default 1 GiB). The heap is `mmap`'d in the
C++ ctor — before Python forks the chip / sub child processes — so the
children inherit the same `MAP_SHARED | MAP_ANONYMOUS` region at the same
virtual address.

When the selected heap is full, allocation waits on that ring's condition
variable. The Scheduler continues releasing positions as references drop.
The default no-progress timeout is 10 seconds.

## 8c. Fork hygiene

`Worker`'s ctor runs a one-shot `fork_hygiene_once()` step before it
`mmap`s the heap. Two pieces:

1. **Thread-pool env defaults** — `setenv` with `overwrite=0`:
   - `OMP_NUM_THREADS=1`
   - `OPENBLAS_NUM_THREADS=1`
   - `MKL_NUM_THREADS=1`
   - `BLIS_NUM_THREADS=1`
   - `KMP_DUPLICATE_LIB_OK=TRUE` (macOS only, tolerates duplicate libomp
     loads across Python / PyTorch / NumPy)

   These keep transitively-linked thread pools from spinning up worker
   threads we would then inherit across `fork()`. User-supplied values win.

2. **`pthread_atfork`** handler registered once per process. The handler is
   currently a landing pad; the Allocator's mutex is the only Worker-owned
   lock that matters today, and it is not held across any fork point. The
   handler documents the acquisition order we'll use as more locks are added
   in subsequent PRs (callable registry → worker manager → worker thread →
   scheduler → allocator → tensormap, coarse-to-fine).

---

## 9. Invariants

1. One builder validates the current submission, updates TensorMap and
   manages the current scope stack. Submit tasks and groups on the owning
   Worker's graph callback thread so the builder can check the caller's
   Host views before it publishes work.
2. A posted task owns its argument storage. Registration passes producer
   IDs across threads without borrowing producer slots.
3. Only the Scheduler mutates the published DAG, processes completions
   and retires consumed execution records.
4. Child processes receive task data through the endpoint protocol.
   The parent owns all task slots.
5. A Group result, its execution capacity and its task slot have
   [different lifetimes](worker-manager.md#2-workerthread).

---

## 10. Related

- [hierarchical-level-runtime.md](hierarchical-level-runtime.md) — how
  Orchestrator fits alongside Scheduler and Worker
- [scheduler.md](scheduler.md) — READY dispatch and completion-time dependency
  release
- [task-flow.md](task-flow.md) — the data (Callable / TaskArgs / CallConfig)
  being moved by `submit_*`
- [comm-domain.md](comm-domain.md) — `orch.allocate_domain` dynamic
  communication-domain allocation, lifetime model, and backends
