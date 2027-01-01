# Task Flow — Callable / TaskArgs / CallConfig Pass-Through

Public Python submit APIs accept
`CallableHandle` objects returned by `Worker.register`, and hierarchical task
mailboxes carry the handle's 32-byte hash digest. Target-local integer slots
remain private to the receiving worker. Older `cid` references in this document
describe historical or target-local internals; the authoritative contract is
[callable-identity-registration.md](callable-identity-registration.md).

This document specifies **what data flows through the hierarchical runtime and
what shapes it takes at each stage**. It covers:

- The three handles carried through every level: `Callable`, `TaskArgs`, `CallConfig`
- The `ChipWorker::run` execution leaf at L2
- The L2 ABI edge where internal formats are converted to the platform’s fixed chip argument structure
- Recursive composition for L4+
- A single end-to-end walkthrough

For the components that move this data (how it's stored, dispatched,
scheduled), see:

- [orchestrator.md](orchestrator.md) — submit flow, Ring, TensorMap, Scope
- [scheduler.md](scheduler.md) — dispatch loop, queues, completion handling
- [worker-manager.md](worker-manager.md) — WorkerThread, mailbox IPC mechanics
- [hierarchical-level-runtime.md](hierarchical-level-runtime.md) — level model
  and how components compose

---

## 1. The three handles

Every task flowing through any level carries exactly three pieces of data:

| Handle | Type | What it is |
| ------ | ---- | ---------- |
| `CallableHandle` / `CallableIdentity` | hash digest + kind + namespace | What the target worker should execute; targets resolve the digest to a local slot |
| `TaskArgs` | user builder class | Tensor views, tags, scalars and callable handles borrowed by nested schedulers |
| `CallConfig` | small POD | Per-run diagnostics and Calendar PGO mode |

Everything else in the engine is either plumbing (slots, ring, tensormap,
scheduler) or target-local executable state resolved from the callable digest.

---

## 2. Callable Identity

```cpp
struct CallableIdentity {
    std::array<uint8_t, 32> digest;
    CallableKind kind;
    TargetNamespace target_namespace;
};
```

Python users submit `CallableHandle` objects returned by `Worker.register`.
The Python facade validates ownership/liveness and passes `CallableIdentity`
to C++:

| Context | Namespace | How it's consumed |
| ------- | --------- | ----------------- |
| `w3.submit_next_level(handle, …)` dispatched to a chip child | `LOCAL_CHIP` | child resolves the digest to its private chip slot and submits through its native run lane |
| `w4.submit_next_level(handle, …)` dispatched to an L3 `Worker` child | `LOCAL_PYTHON` | child resolves the digest and starts an L3 run with the registered orchestration |
| remote `w4.submit_next_level(handle, …)` dispatched to remote L3 | `REMOTE_TASK_DISPATCHER` | remote endpoint resolves digest in its dispatcher registry and calls its embedded L3 Worker |
| `w3.submit_sub(handle, …)` dispatched to a SUB child | `LOCAL_PYTHON` | child resolves digest to a Python callable and calls `fn(args)` |

Each [local request](worker-manager.md#34-frame-layout) carries the run's
generation-safe pipeline lease after `CallConfig` and a 32-byte callable digest
alongside explicit arguments or a shared CHIP template reference. The child
resolves the digest in its own address space. The parent can reuse a request
frame after the child acknowledges its generation. A separate entry retains
the dispatch identity through completion.

The remote L3 path keeps the same callable identity contract, but
sends it in a versioned TASK frame. The remote endpoint resolves the digest
against its own registry after it has reported `HELLO READY`.

### Lifetime — materialize before dispatch

The application registers programs at the root. Startup installs each
program on its selected targets before the tree reports READY. Later
registrations wait for the selected targets to confirm installation.

For [Direct MPI L4](direct-mpi.md), use
`worker.register(stage, kind="orch", level=3)` for all L3 schedulers or
`worker.child("l3_b").register(stage, kind="orch")` for one. Pass chip
and CPU handles to the L3 in `TaskArgs`. The receiving scheduler can use
each handle only in its authorized subtree during that invocation.

---

## 3. `TaskArgs` — one class, four representations

The four phases below trace arguments from the user callback to chip
execution. A CHIP group may start with one `GroupTaskArgs` template or a list
of explicit `TaskArgs`.

The C++ builder in
[`task_args_wire.h`](../src/common/task_interface/task_args_wire.h)
stores vectors of `Tensor` records, scalar values, tensor tags, transfer
requests, dependency settings, CCU bindings and callable references.
`add_dep` adds a retaining dependency and
`add_dep_wait` adds an ordering-only dependency. Tensors must be added before
scalars. A [Program tensor argument](user/reference/python-api.md#tensor-argument-directions)
accepts `INPUT`, `OUTPUT`, `INOUT` or `OUTPUT_EXISTING`. The separate
`no_dep=True` option disables inference for that entry. The `NO_DEP`
scheduling tag belongs only to `CoreTaskArgs`.

Each `Tensor` embeds its `BufferDescriptor` and a strided view. It carries no
materialized address. `ChipTensor` is the device descriptor produced only at
the L2 boundary; it is not the element stored in user-facing `TaskArgs`.
See [Buffer Memory Model](buffer-abi.md) for identity, access, and lifetime.

For remote L3 submits, Direct MPI binds Host tensors and registered device
references at their tensor indices. A `RemoteTensorRef` adds a
`REMOTE_SIDECAR` placeholder and a descriptor for a [resident allocation or
imported window](direct-mpi/buffers.md#resident-remote-buffers).
`RemoteTensorRef.host_inline(...)` carries a read-only payload directly.
The local mailbox path rejects these remote sidecars.

### Representation at each phase

| Phase | Form | Backing memory | Who writes | Who reads |
| ----- | ---- | -------------- | ---------- | --------- |
| **① User submit** | `TaskArgs` or `GroupTaskArgs` with `Tensor` records | parent heap | user orchestration | Orchestrator |
| **② Slot storage** | `TaskArgs` or a shared template leased by the task slot | parent heap or POSIX shm | Orchestrator | endpoint at dispatch |
| **③ Dispatch wire (PROCESS only)** | explicit argument blob or a local CHIP template reference | shm mailbox | endpoint | child decoder and ImportRegistry |
| **④ L2 ABI edge** | `PlatformChipArgs` containing `ChipTensor` records | child-owned materialization | child materializer | native chip runtime |

### Direction crosses the boundary, scheduling decisions stay local

The tag travels with the invocation. Each submitting scheduler uses it for
TensorMap inference unless the entry has `no_dep=True`. The flag and explicit
`TaskHandle` dependencies stay at that scheduler. A
`CallableHandle` added with `TaskArgs.add_handle()` travels to a nested
scheduler as an opaque 32-byte reference. The receiver resolves it within
the granted subtree. `args.handle(i)` uses insertion order independently
of tensor and scalar indices. Chip and CPU SubWorker tasks reject these
references.

### Mailbox argument layout

The [local request frame](worker-manager.md#34-frame-layout) distinguishes
explicit arguments from shared CHIP templates. An explicit argument blob
uses the same format in a WSE chip mailbox's separate per-frame slot and
in other mailboxes' inline storage. The ordinary header contains two signed 32-bit counts.
The extended header holds six 32-bit words when CCU bindings or callable
references are present.

```text
ordinary header (H = 8)    T, S
extended header (H = 24)   INT32_MIN, 2, T, S, B, R

offset H                   Tensor tensors[T]           (168 bytes each)
offset H + 168T            uint64_t scalars[S]          (8 bytes each)
offset H + 168T + 8S       CcuTaskBinding bindings[B]   (24 bytes each)
offset H + 168T + 8S + 24B CallableReference refs[R]    (32 bytes each)
```

Within each 168-byte tensor slot, bytes 165 and 166 encode the transfer and
tag respectively. Byte 167 is reserved. The ordinary header implies
`B = R = 0`. The extended header requires
version 2 and at least one nonzero extension count. Each task can carry up
to 4,096 references, subject to the space left in the 64 KiB request frame.
`read_blob` checks all counts against the available bytes. Direct MPI uses
the separate [TASK encoding](direct-mpi/protocol.md#task-payload).

The shared segment contains a group header followed by tensor and scalar
columns. Each column stores one value for broadcast or one value per logical
rank. [`read_group_member`](../src/common/task_interface/group_task_args.cpp)
checks the header generation and column bounds, selects the appropriate
source and applies the tensor's byte offset and rank stride. A tensor column
also supplies its tag and transfer request to each member. The resulting
`TaskArgs` belongs to the child.

### TaskArgsView — the interface type

`read_blob` returns a non-owning view of each array. The accessors
`tensors(i)`, `ccu_binding(i)` and `callable_ref(i)` check the index and
copy one record. Decoding a tensor validates its tag, grant and transfer.
Use `tag(i)` and `transfer(i)` to inspect the per-call metadata.
The tensor region can start at either header boundary,
so readers must use `tensors(i)` to obtain an aligned, validated record.
The caller keeps the storage alive until the receiver has copied the
arguments. A staged endpoint owns an immutable frame snapshot.

### Conversion diagram

```text
1. User arguments -> parent checks grants and infers dependencies
2. Parent slot                 3. Local request       Child
   Explicit TaskArgs ------------> argument blob ----> Nested scheduler or SUB
                                        |
                                        +------------> Chip child
   Shared CHIP template ---------> block reference --> Chip child

4. Chip child -> PlatformChipArgs (ChipTensor + scalars) -> chip runtime
```

A public L2 `Worker.run()` performs the same materialization in its own
process, without a mailbox. It accepts `TaskArgs`. The native snapshot
is `wse::ChipArgs` on WSE and `ChipStorageTaskArgs` on other platforms.

---

## 4. `CallConfig` — small POD, always by value

```cpp
struct CallConfig {
    int32_t enable_chip_swimlane = 0;  // perf_level 0–4 (0=off, 4=full)
    int32_t enable_core_swimlane = 0;
    int32_t enable_dump_args = 0;
    int32_t enable_pmu = 0;           // 0 = disabled; >0 selects PMU event type
    int32_t enable_dep_gen = 0;
    int32_t enable_scope_stats = 0;
    int32_t core_swimlane_ring_size_mib = 0;
    int32_t calendar_pgo_mode = 0;
    char    output_prefix[1024] = {};
};
```

See the [local frame layout](worker-manager.md#34-frame-layout) and
[`CallConfig` encoding](direct-mpi/protocol.md#wire-encoding) for field
offsets, padding and the encoded size. The worker receives `RuntimeEnv` once at startup.

Propagated by value throughout:

1. User builds `CallConfig` and passes into `submit_next_level`
2. Orchestrator stores it inline in `slot.config` (POD copy)
3. `LocalMailboxEndpoint::submit_progress` copies the slot's `CallConfig`
   into the request frame for either local argument form
4. `RemoteL3Endpoint::submit_progress` uses `CallConfigWire` for remote dispatch
5. Child reads `CallConfig` from mailbox by value, or the remote session
   runner reconstructs it from `CallConfigWire`
6. `ChipWorker::run` receives `const CallConfig&`; passed on to
   `simpler_run` at the L2 edge

Same type at every level. Used directly at the L2 runtime ABI.

---

## 5. Execution leaves — what runs the kernel

There is no abstract `IWorker` interface; dispatch ends in one of two
concrete leaves, each consumed by its own Python child loop.

### `ChipWorker` (NEXT_LEVEL, L2 leaf)

The Python chip child resolves the callable digest to a local slot and
constructs its `TaskArgs` from the argument blob or its share of the template.
`_materialize_chip_task_args` calls
`ImportRegistry._materialize_chip_args` to build the platform’s fixed
argument structure under the registry lock. WSE uses `wse::ChipArgs`. All other
platforms use `ChipStorageTaskArgs`. The native import table uses matching live descriptors
directly and calls the resolver for misses and mappings. The standalone
`materialize_task_args` helper takes an already resolved list of bindings.
The child then calls the native `run_materialized` binding, or submits a native
run token for the staged prepare/launch/poll/finalize path.

This boundary is a descriptor resolution and materialization step, not a
memcpy from the mailbox tensor array into `ChipTensor[]`. Host-backed arguments
may need a device copy-in and output copy-back; device-backed arguments must
resolve to allocations owned by the target chip. The native `ChipWorker`
takes a snapshot of those descriptors and scalars at submission. The lane and
the native run share that snapshot through finalization, including cleanup by
the Worker when a handle is dropped. This leaves the caller free to refill its
argument container. Caller storage remains borrowed through release.
[Program tensor transfers](user/reference/python-api.md#program-tensor-transfers)
describes when the contents of a read-only input can be refilled. Observe
the [Host output rules](execution-model.md#program-host-outputs) even when a
run has returned its execution slot.

For staged tensors, the original tensor index identifies both the host view in
the accepted snapshot and the device address in the bound entry arguments.
The runtime freezes the invocation directions at bind. Onboard Program runs
record H2D spans from pinned snapshots during binding or input staging.
A parked HBG graph keeps those spans with its bound addresses until resume or
cancellation. Borrowed inputs and temporary packs are copied synchronously.

For a local A5 HBG Program, the Worker owns a shared input pool for each
chip. Each child registers its pool once at startup. The parent reserves a
range per task and copies ready H2D inputs to their final IN offsets before
publication. The mailbox carries the rank's byte offset in the pool.
Recycling a request frame does not release the range. The child checks
prefilled slices against the same IN and INOUT layout as the parent.
At native preparation it fills only the remaining slices. Even a task
with all reads pending can reserve its range before those reads become
legal. A retry reuses this pack. A compact heap snapshot without a registered
destination uses direct synchronous copies to avoid packing those inputs twice.
After all members report completion, successful members release their ranges
even when a consumer still holds a reference to the task's outputs.
The scheduler records each failed member before aggregating Group status.
Its range stays reserved until Worker shutdown. If the remaining pool is
full, subsequent submissions can still use synchronous staging.

Each task owns a move-only input lease. Dropping it publishes a reusable
state with release ordering, which the parent must observe with acquire
ordering before allocating that range again. Failed ranges enter a terminal
quarantined state that lease destruction cannot overwrite. Unpublished
reservations use the same lease cleanup on cancellation or builder failure.

At launch, the AICPU stream enqueues the uploads after any explicit execution
gate and before a cross-run wait. A successor can therefore upload into its
own device slots while a predecessor computes. Stream order protects the
AICPU consumer and the entry event orders AICore after the uploads. Even a
failed enqueue requires a drain before releasing the pinned storage. A
completed run can return that storage before the caller collects its result.

On A2/A3 and A5, the
AICPU stream normally waits for AICore completion after its own kernel and
performs [output D2H](design/run-completion-fence.md#program-host-output-transfers).
Physical retirement finishes the Host copy before releasing the slot,
including direct D2H when pinned memory is exhausted. Device arguments and local host controls skip staging.

The stream/pipeline boundary behind that lifecycle — what the CANN stream does
and does not provide — is explained in [run-pipeline.md](run-pipeline.md).

#### Pipeline resource leases

The runtime publishes its resource limits. The context sizes its slot
directory within those limits and reports the resulting grant. Preparing a
run acquires or reuses the actual storage it needs. A slot identity alone
cannot guarantee a successful allocation.

| Resource class | Copies | Selection |
| -------------- | -----: | --------- |
| `DELIVERED` | one per live slot | lease `slot_id` |
| `SCRATCH` | 1 | slot 0 |
| `POOLED_SCRATCH` | 1 per context | shared GM heap lease; ordered device execution |
| `EXEC_HANDLE` | 1 per execution role | runner-owned; not slot-indexed |
| `REPORTED` | 1 per outstanding result | owned by its call through observation |

A run-owned lease is `{slot_id, generation}`. `RunResourceArena` mints it and
is the authority on ownership: releasing the current lease is idempotent, while
releasing it after the set has been re-leased is rejected. The arena holds
exactly the granted count and reports the three counts that always partition it
— free, live, and quarantined. A set whose run could not prove what it left
behind is quarantined: never reused, and still counted against the grant, so a
context cannot acquire more concurrency by failing.

#### Automatic run admission

**Migration.** Omit `pipeline_depth`, `pending_run_depth` and
`launch_depth` from `Worker` constructors and scene configurations.
Supplying any of these keys raises an error, including with zero or `None`.
For strictly serial submission, wait for each handle before submitting
the next run. This also prevents preparation of the next run during execution.
The Python `ChipWorker` interface no longer publishes `pipeline_depth`,
`runtime_slot_count` or `admissible_run_resource_sets`. Applications can
submit work directly and use the returned handles to observe completion.

On A2/A3 and A5, direct L2 Workers and local L3 startup roots with chip
children use automatic admission. This includes owned and borrowed L2
contexts. A same-process L2 Worker can set `workspace_budget_bytes` to
limit managed workspace. The amount of memory needed for another run depends
on which regions it can reuse and which allocations are still live.

The **identity directory** bounds how many slots a context can name. Its
limit comes from the 64 KiB run-state table, computed as
`64 KiB / MAILBOX_RUN_ENTRY_STRIDE − MAILBOX_REQUEST_FRAMES`.
The same limit applies to direct L2 without allocating a mailbox.
Simulation and backends without automatic admission use the native
bootstrap count (`kDefaultRunResourceSets`), subject to backend limits.
For [Direct MPI L2 staging](direct-mpi/protocol.md#direct-mpi-l2-staging),
each standalone or nested L3 negotiates a grant with each L2. The L2
advertises the smaller of its native slot count and Host staging budget.
The L3 applies its own memory and receipt limits. Runtime resource
reports can further restrict admission within this bound.

Direct L2 takes a free slot when the preceding run allows preparation.
The first prepare on a slot allocates its host runtime storage. A call keeps
that storage until finalization, even if its slot becomes available earlier.
The slot caches one released block for reuse. A new call using the same slot
while the old call still owns its block gets separate storage.

Preparation checks actual resource availability. If a live consumer can
release the required resources, the waiting preparation keeps its slot and
queue position. A later submission cannot pass it. Losing a cached resource
on one slot leaves the other slots eligible for direct submission.

At L3, the smallest direct chip grant sizes the lease pool and bounds
initial admission. For example, grants of four and two allow at most two
runs in the FIFO. The parent updates this bound at physical retirement.
Backends without capacity reporting use their grant.

For the L3 parent, a reporting endpoint derives capacity from its **proven prefix**. A slot
becomes proven when a run there completes its resource
commit, including a commit that needs zero additional bytes. While no growth
is in flight the endpoint offers one exploratory slot beyond that prefix,
up to its grant.

A slot's proof is withdrawn when the resources that commit established are
reclaimed, become unprovable, or when the first launch on the slot cannot take
the per-set resources that live outside the workspace ledger. The count is a
prefix rather than a population because the lease pool hands out the lowest
free slot, so a proven slot above an unproven one must not be offered.

The parent takes the minimum of the endpoint capacity reports when the run
retires from the FIFO. Once submission is closed and every physical task
member has ended, this can precede delivery of the result. An endpoint that
does not size itself publishes zero, which the fold reads
as "no report" rather than as a capacity. A decrease confines the next
acquisition and nothing else: a lease already granted stays valid, its run
keeps its slot, and admission waits for the queue to drain. No record, result
or output is dropped. Retirement applies the new bound under the FIFO lock
before assigning a successor lease or waking an admission waiter.

Growing device storage is serialized by one permission per endpoint, so two
plans never hold their old and new blocks at once — which is also what makes an
allocation refusal attributable to one shortfall. Under automatic admission, a
prepare that cannot grow returns its abandoned claims and takes these steps
before one retry.

- It detaches idle execution inputs and unused Host tensor staging. It skips
  the requesting slot, reserved slots and parked plans. The ledger checks for
  outstanding consumers and detaches each eligible block under one lock.
  The slot withdraws its staging address and admission proof before release.
- It reclaims obsolete generations whose consumers have finished. A slot
  cannot retire a current arena region. Heap, shared memory and image banks
  are selected independently and can be shared across slots. Their owners
  handle replacement and final release.

If a launched run on the endpoint has a finish this endpoint will reach, a
prepare that still cannot be served is **stood down rather than failed**: its
saved plan, its input staging and its growth permission are kept, the caller's
orchestration callback is not invoked again, and it is retried when one of the
consumers it named at that moment finishes. Its staging can then be reclaimed
when no reader remains. The holders are the endpoint's launched runs whatever
regions they hold, because every managed block is charged against one device
allocator: a predecessor occupying another set holds that set's region keys and
never the candidate's, and a set being offered for the first time has no prior
holder of its own keys at all. A run that has merely prepared is queued behind
the same permission and is not something to wait for. Each named identity is
spent once, so the waits are bounded by the set captured at the first wait and
the directory, never by a capacity that can shrink underneath the plan. With no
such consumer, or with that set exhausted, the run fails with a typed
resource-unavailable error. Only an allocator capacity refusal enters this
retry policy; invalid requests, device-reset faults, bookkeeping failures and a
degraded ledger fail without waiting for a consumer.

For host-built graphs, the slot owns the completed host plan while parked:
its task-image sources, Graph image publication, bound entry arguments and captured
dependency graph survive destruction of each preparation attempt. Full-arena
runtimes also retain their host arena; A5 HBG retains the compact task image
and resident scheduler plan without a common arena header. A retry references the
retained inputs and commits that plan without copying HOST inputs or invoking
the callback again. Pending publication and bound arguments move to one Runtime.
The C API requires the same ordered arguments and backing addresses on retry.
Only the successful attempt borrows the descriptor container through finalization.
A successful bind cannot be rebound before publication. A backend without plan
retention rejects a post-callback wait.

On a resource wait the lane keeps the preparation entry alive even after the
runtime returns the carrier storage. Its address authorizes cancellation of
that waiting attempt. A raw caller that needs cancellation supplies its own
distinct `NativeRunDescriptor.wait_owner` object for each attempt and keeps
it alive through retry or cancellation and any outstanding callbacks.
A retry disarms the old cancellation when it takes over the saved plan.
A stale cancellation leaves the current plan and heap lease untouched.
A matching cancellation refuses to release resources while that slot still
has a native reservation or execution claim, so the lane retains its borrows.
Terminal prepare failure rolls back under its own reservation, including
a heap lease acquired before a plan was saved.

Phase traces drain at each wait so no trace retains a destroyed HostApi. The
slot's bounded record pool appends retry records and preserves its dropped
count; the successful attempt's invocation identity labels the combined
artifact. Dependency capture moves with the plan and is restored only after image
publication succeeds, for the existing exporter on that thread. Diagnostic exclusivity and artifact
formats are unchanged.

The managed workspace regions participate in waiting and reclamation.
Completion events, other runtime storage and host buffers can still fail
independently. The optional L2 workspace budget covers only memory managed
by that workspace owner.

`ChipWorker` is downstream of that pool and cannot re-derive ownership — it
never sees an acquire or a release. It keeps a per-slot high-water mark and
rejects any generation below it, which stops a *superseded* lease from
selecting resources the slot's newer owner holds. That is strictly weaker than
an ownership check: a lease that was released but whose successor has not yet
reached `ChipWorker` still passes, because nothing has raised the mark. Closing
that window needs the admission layer to gate dispatch on `pool.owns(lease)`
before handing work down, which is whole-run admission's job, not this
layer's.

Run streams are outside that lease, and there is one pair of them per runner
rather than one per slot. A slot indexes the resources *preparation* mutates,
and preparing a run writes nothing to a stream: only launch submits, and launch
holds the exclusive execution claim, so runs reach the device one at a time and
the stream orders them. The two streams stay distinct because the AICPU Run
kernel spins in the handshake waiting for the AICore workers — one queue would
leave the AICore submission behind a spin that never ends.

The AICore stream carries instruction-cache state. Registered callables keep
content-hash deduplicated GM allocations: simultaneously resident code images
occupy different allocations, while unregister frees an allocation that a later
registration may reuse. A dedup miss is the only repeatable path that publishes
new AICore instruction bytes; after that H2D copy succeeds the pair is marked
stale, and the next launch destroys the AICore stream and creates a replacement.
(The `kernel_entry` ELF that `rtRegisterAllKernel` publishes needs no such mark:
CANN offers no unregister, so it is registered once per runner and released with
the streams at finalize.) Without a new publication the pair stays warm even
when two resident callables alternate. Unproven completion still destroys the
AICore stream conservatively, and only the run that submitted the pair may
retire it — a prepared successor overlaps its predecessor's execution and must
leave the live pair alone. The AICPU stream carries no instruction cache state
and lives for the runner.

#### Whole-run FIFO admission

L3 serializes graph callbacks. `begin_run` waits before invoking the callback
when the number of unretired runs reaches the current admission capacity.
At capacity two, the queue can hold an executing head and one successor.
At capacity one, even the second callback waits. Use a separate control path
to release a blocked predecessor so progress never depends on admitting
its successor.

The FIFO head receives a lease before dispatch. It may enter `EXECUTING`
while its callback is still building, which lets it submit device work and
wait for L2 communication. A successor starts in `BUILDING` with no lease.
After its submission closes, `refresh_leases_locked` assigns slots to
consecutive `PREPARED` successors in FIFO order, within current capacity.
The reserved `generation == 0` identifies a run waiting for its lease.
Granting the lease also stamps every task already registered for that run.
A capacity reduction preserves existing leases, including any above the
new slot range. They still count toward the number of occupied sets.

For staged L3 work, the scheduler and the observer use the same
authorization rule. A successor must hold its lease, remain `PREPARED` and have
no pending parent cancellation. Every predecessor must have closed its
submission and reached zero pending dispatch acceptances without error.
The first gap stops the walk. With runs A, B and C, acceptance of all
A dispatches can authorize B. C must also wait for B's last acceptance.
This authorization lets the endpoint attempt an ordered launch.
The device waits on the predecessor's whole-run completion event.

Physical retirement releases the lease, applies endpoint feedback and
refreshes waiting leases before waking submitters. Result delivery can
follow later. A retained handle for a retired run consumes no FIFO space.
Graph failure cancels unstarted work and preserves the leases of work
already submitted until safe retirement. The task ring and its host heap
enforce their own allocation limits. TensorMap keys remain
`(run_id, tensor_key)` so adjacent runs can reuse addresses.

The L2 runtime lifecycle is `prepare → launch → poll/wait → finalize`.
Preparation binds the run's storage. Launch enqueues its device work.
Finalization ensures completion, validates the result and releases the
remaining run resources. `simpler_run` and `ChipWorker.run` compose those
phases into a blocking call.

#### HBG build ownership

The [execution model](execution-model.md#what-a-new-submission-executes)
distinguishes a new invocation from a parked preparation. A registration
keeps the orchestration entry available across builds. Each new build calls
that entry even on a Calendar hit. A parked slot resumes its own completed
build as described under [automatic run admission](#automatic-run-admission).

A loaded host-orchestration SO keeps its current `OrchContext` in a
module-local global. One build owns that binding until **all recorder jobs
have returned**, including their captured-object cleanup. A later build must
not rebind it early. Recording different Graph bodies within the same build
remains parallel, and host construction may overlap an earlier run's device
execution.

The supported entry paths establish this ownership as follows:

| Boundary | Ownership rule |
| -------- | -------------- |
| `Worker.submit` | The submission lock serializes the Python construction callback. |
| `ChipWorker::prepare_native_run_on_slot` | A slot in `PREPARING` or `PREPARED` rejects another prepare; a successor may prepare only beside a `LAUNCHED` or `REAPED` predecessor. |
| `simpler_prepare_run` | Onboard same-thread reentry within one loaded runtime module is refused before changing the nested request's state, even for another context. The runner reservation is acquired before bind and permits only one reserved successor beside the active owner. |
| Callable registration | Each registration materializes a unique temporary SO and loads it with `RTLD_LOCAL`; separate registrations do not intentionally share a binding global. |
| Host orchestration entry | A scope guard drains the recorder pool on normal return and exception unwinding, before Graph commit or destruction of the local build state. |

The pool borrows each in-flight entry's formal parameters; it does not own the
Graph state, orchestrator, tensor views, or SO code its jobs use. Finishing a
Graph recording is therefore insufficient to release these resources: the
worker must also finish the rest of its job and destroy its captures. The
entry guard joins that work while all borrowed state is alive and preserves
the original construction exception. Unregistration remains subject to the
existing lifecycle contract; this is not support for unloading a callable
concurrently with a build.

Tests in `test_hbg_bind_ledger.cpp` drive each architecture's real bind with
resolved test entry points and the real recorder pool. They check the normal
and throwing-entry cleanup boundaries and a successful bind after failure.
They do not load a generated SO or establish device concurrency. If admission
is widened, retain the one-build-per-loaded-SO contract and recheck these
boundaries; adding a lock to every Graph recording would serialize the wrong
unit.

#### HBG host access and input readiness

HBG reads control values while constructing the graph on the host. Those
values must exist before bind; ordering later device launches on a stream does
not make an earlier host read wait for them.

Host scalar access requires explicit `HOST/NONE` arguments: reads require
`IN`/`INOUT`, writes require `OUT`/`INOUT`, and both check registered bounds and
Buffer grants. `HOST/H2D` arguments become device storage during bind, and
`DEVICE/NONE` arguments retain device storage. Neither is accessible through
these host scalar APIs. Supply distinct host controls and device operands when
both construction and execution need a value.

The caller completes earlier producers and any explicit device-to-host copy
before submitting a consumer that needs those host bytes. Conflicting host
writes must also be ordered against earlier readers. Host scalar access is
not a synchronization barrier for the current graph's device tasks.

See [HBG host data access](hbg-host-data-access.md) for the shared location,
transfer, error and readiness contract, and the
[Buffer memory model](buffer-abi.md#why-tensor-and-chiptensor-are-two-types)
for argument materialization.

#### Endpoint staging and activation

A chip mailbox uses two reusable request frames and a separate run-state
table. The scheduler drives all endpoints. The child loop services control
traffic, validates incoming requests and progresses native runs in dispatch
order. Each multi-set endpoint can stage one NEXT_LEVEL single or one local
group member per successor. Every target must have a free staged lane and
request frame, with earlier tasks for that worker already published. The
active lanes may still be executing the predecessor.

`FRAME_STAGED` records the child's immutable snapshot. The associated
disposition distinguishes validation from native preparation. A chip
request staged with `PREPARE_READY` needs FIFO authorization and native
preparation before early `ACTIVATE`.

For an [eligible local A5 chip task](comm-domain.md#declaring-domains-for-early-enqueue),
adjacent runs must use the same chip set. The predecessor must have
closed submission and all its dispatches must be accepted without a
known error. L3 can then send `TASK_READY` in the initial frames.
Each L2 prepares and enqueues independently without waiting for
`NATIVE_PREPARED` from peers or a later `ACTIVATE`.
The lane checks backend support, storage borrows
on both runs, communication ownership, diagnostics and stream readiness. If it
cannot join, the run keeps its place until ordinary execution is safe.
An accepted launch still orders device execution after its predecessor.

The sticky acceptance word belongs to the run-state entry. Only the
native launch marker sets it. A terminal failure can release an acceptance
waiter without marking the launch as accepted. Every event is checked
against the generation and dispatch identity, even after request-frame reuse.
See [mailbox progress and activation](worker-manager.md#32-staged-progress-path).

#### Retained temporary buffer

TMR and HBG stage nonempty `HOST/H2D` arguments in device memory managed
by the platform. A bind with no staging bytes skips the retained buffer
lookup. Caller-owned device tensors pass through with their original addresses.

For each pipeline slot the platform can retain a block across runs and
grow it on demand. `RetainedTempBump` in `src/common/utils/retained_temp_bump.h`
acquires the block and assigns aligned slices. Their addresses are the bound
entry tensor addresses. The runtime uses input and output masks indexed by
the original tensor positions. The platform keeps storage alive for
outstanding users.
See the TMR `RUNTIME_LOGIC.md` §2.4 for the sizing rules.

On A2/A3 onboard HBG Program runs with a managed workspace and diagnostics
disabled, each call stages its read-only `IN` H2D inputs in a separate
workspace `ExecutionInput` block instead of the retained buffer. The block is
charged to the workspace budget, retained until device execution is proved
retired, reused across pipeline slots while idle, kept across a saved-graph
prepare retry, and reclaimed under workspace pressure. See
[the prepared-lifetime design](design/native-hbg-prepared-lifetime.md).

### SUB-type child loop (Python callable leaf)

SUB execution is handled in Python. `_sub_worker_loop` resolves the callable
digest and uses `ImportRegistry.mapped_args_from_blob` to create a `MappedArgs`
object whose tensor data is mapped into the child's address space:

```python
fn(args)    # args: MappedArgs with mapped tensors and scalars
```

The mailbox carries tensor descriptors, tags, transfers and scalars. The
control plane installs programs when the child
is ready, both during startup and for later registrations.

### L4+ recursion — no extra leaf type

An L4 task starts a run on the selected L3. With a local mailbox,
`_child_worker_loop` resolves the digest to a registered Python
orchestration. With Direct MPI, the L3 rank looks up its registered
dispatcher. The L3 invokes that orchestration with its own `Orchestrator`,
the task arguments and the call configuration.
Each L3 schedules the kernels on its L2 children.

---

## 6. Data flow through a submit

The user's Python orch fn receives an `Orchestrator` facade (not a `Worker`)
and calls `submit_next_level` / `submit_sub`. NEXT_LEVEL submits return an
opaque, run-scoped `TaskHandle`; SUB submits return `None`.

```python
class Orchestrator:
    # NEXT_LEVEL selects a direct compute child by logical ID.
    def submit_next_level(self, handle, args, config=None, *, worker) -> TaskHandle: ...
    def submit_next_level_group(self, handle, args_list, config=None, *, workers, ccu_bindings=None) -> TaskHandle: ...
    def submit_sub(self, handle, args=None) -> None: ...
    def submit_sub_group(self, handle, args_list) -> None: ...
```

The group accepts an explicit list of `TaskArgs` or, for local or Direct MPI L3 CHIP tasks,
one [`GroupTaskArgs` template](user/reference/python-api.md#grouptaskargs).
Both builders accept an opaque task handle via `add_dep` or `add_dep_wait`.
The former retains the producer until the consumer completes. The latter
only waits for producer completion. Handles from another run are rejected
before a slot is allocated.

Where the data goes after submit:

1. `CallableIdentity` — copied into `slot.callable` (parent heap)
2. The slot owns explicit `TaskArgs` or leases one shared local CHIP template.
   The template stores each broadcast value once and each member list in
   logical rank order.
   Each member retains its tensor tags and transfer requests across dispatch.
   The parent consumes `no_dep` and explicit dependency handles at submit.
3. `CallConfig` — copied into `slot.config` (parent heap, POD)
4. `PipelineSlotLease` — copied from the owning run into
   `slot.pipeline_lease`; local chip mailboxes forward `{slot_id, generation}`
   to the native chip run lane.

For the full submit mechanics (ring alloc, TensorMap lookup/insert, scope ref,
fanout wiring), see [orchestrator.md](orchestrator.md).

## 7. Data flow through dispatch

The Scheduler resolves the NEXT_LEVEL target or chooses an idle SUB
worker. A local mailbox carries the callable digest, `CallConfig` and
`PipelineSlotLease`. Explicit arguments travel in the frame. For a shared
local CHIP template, the frame carries its name, block index, generation and
current byte length. Each child
selects its own tensor and scalar values by logical rank before building the
L2 ABI arguments. Remote NEXT_LEVEL dispatch through `RemoteL3Endpoint`
serializes explicit arguments in a framed TASK request.

Every dispatched group member contributes one run-acceptance obligation.
On A2/A3 and A5, the onboard native runner writes `TASK_ACCEPTED` after
enqueueing both AICore and AICPU kernels. The parent observes this marker
without releasing the mailbox. Endpoints without a launch marker satisfy
the obligation on completion. Acceptance governs launch ordering within
the FIFO. Once the prior callback returns, `begin_run` may invoke the next
serialized callback whenever the FIFO has capacity, even while
the prior run remains below its acceptance or completion fence.

The [local mailbox](worker-manager.md#34-frame-layout) carries the common
callable, config and lease for either argument source.

```text
LocalMailboxEndpoint::submit_progress              Child
  Explicit single or group member i
    slot.task_args or slot.task_args_list[i]
       └─ write_blob ──► argument blob ──────────► decode member arguments

  Shared local CHIP group
    slot.group_payload (slot.task_args_list empty)
       └─ reference ───► block reference ────────► map or reuse the segment
    run-state entry
       └───────────────► group_index, group_size ► select columns for this rank
                                                   and build local TaskArgs
```

For SUB children the same mailbox layout is reused; the Python child
runs `_sub_worker_loop`, which decodes the args blob via
`ImportRegistry.mapped_args_from_blob` into a `MappedArgs` object — every
tensor mapped into this process, the scalars alongside — and calls
`fn(args)` directly — no C++ leaf involved. A nested next-level child
runs `_child_worker_loop` instead, which re-exports rather than maps
(`_reexport_args_from_mailbox`) and hands its orch function a `TaskArgs`.

### Memory partitioning

| Region | Lives in | Used by | Lifetime |
| ------ | -------- | ------- | -------- |
| `Ring` slot-state table | parent heap | builder before handoff, Scheduler through retirement | until Scheduler reclamation or global reset |
| `TaskCompletion` | parent heap | Scheduler and observers | independent of slot lifetime, while held |
| Explicit `slot.task_args` (single) or `slot.task_args_list[N]` (group) | parent heap | same | owned by the slot |
| `slot.group_payload` (local CHIP template) | POSIX shm | L3 writes once, each L2 reads its own member | until slot reaches CONSUMED |
| per-WT mailbox | shm MAP_SHARED | parent WorkerThread writes, child reads | lifetime of WorkerThread |
| **HeapRing[0..3]** (`orch.alloc`) | four shared mappings | parent and forked children | per-ring FIFO, selected by scope depth |
| tensor data bytes (user-provided) | torch shm (`share_memory_()` or equiv) | kernel reads/writes | user-managed |
| Registered callables (ChipCallable / orch fn / Python fn) | root registry | selected targets via registration control messages | installed once routes are ready or during dynamic registration |

`ring.slot_state(id)` returns a stable pointer while the slot is live.
Inserting or retiring other IDs preserves that pointer. The Scheduler can
reclaim successful CONSUMED tasks in batches while a resident callback
continues building. A slow consumer can keep an older slot live. A retained
`TaskCompletion` remains readable after reclamation. When the caller
releases a run, the Scheduler retires its remaining consumed records
between traversals, even while another run is active. This also covers
[independent L4 requests](worker-topology.md#independent-l4-requests).
Lookups of retired slots return `nullptr`. The worker resets the table
and the task ID counter when no registered runs or live slots remain.

The HeapRing is **partitioned into `MAX_RING_DEPTH = 4` independent
rings** (Strict-1; matches L2's `CHIP_MAX_RING_DEPTH`). Each ring is its
own `mmap(MAP_SHARED | MAP_ANONYMOUS)` taken before fork, so children
inherit all four at the same virtual addresses. The `heap_ring_size`
knob on `Worker(...)` is the **per-ring** size (default 1 GiB → 4 GiB
total VA reservation); physical pages remain lazy under
`MAP_ANONYMOUS`. A task's ring is chosen by scope depth,
`min(scope_depth, MAX_RING_DEPTH - 1)` with zero-based depth. Scopes on
different rings reclaim space independently. Scopes at depth 3 and deeper
share one FIFO, where even a released position waits for earlier positions
to drain. A task using no heap bytes occupies no FIFO position. See
[orchestrator.md §5](orchestrator.md) for the allocator internals and
[orchestrator.md §6](orchestrator.md) for the scope → ring mapping.

**Child never reads the slot.** Child only sees:

1. its mailbox (shm)
2. parent's pre-fork heap via COW (read-only in practice)
3. MAP_SHARED tensor data buffers
4. its group's named template mapping, when present

## 8. Data flow on completion

The Scheduler polls each endpoint. A physical END event releases execution
capacity. A terminal `WorkerCompletion` reports the member's result after
delivery. Successful Host outputs are then visible in the shared backing.
A failed member's outputs are unspecified. Device-backed outputs remain on
their owning chip.

`Scheduler::worker_done` aggregates members and reports a failure early
while published peers drain. The Group can publish success only after
all members and required producer outcomes have settled. Result publication
wakes observers independently of the release of retaining references.

For the completion-side mechanics (fanout release, `try_consume`, ring
release), see [scheduler.md](scheduler.md) §6.

---

## 9. Recursive composition (L4+)

A higher-level `Worker` registers a lower-level `Worker` as a
NEXT_LEVEL child via a mailbox just like L3 does for `ChipWorker`. The
parent side is uniform — `WorkerThread` calls the endpoint `run()` contract and
doesn't care what kind of child is on the other end. The local forked
child runs `_child_worker_loop`, which resolves each dispatched digest and
starts a run on the embedded L3 Worker.

### Setup

```python
from simpler import Worker, WorkerSpec
from simpler.task_interface import TaskArgs
from stages import my_l3_orch  # importable function defined below

spec = WorkerSpec(4, children=[
    WorkerSpec(3, name="stage", children=[WorkerSpec(kind="sub")]),
])

with Worker(spec, transport="mailbox") as w4:
    l3_sub_handle = w4.register(verify_result, kind="sub", level=2)
    l3_handle = w4.child("stage").register(my_l3_orch, kind="orch")

    def my_l4_orch(orch, args, config):
        child_args = TaskArgs()
        child_args.add_handle(l3_sub_handle)
        orch.submit_next_level(l3_handle, child_args, config, worker=w4.topology["stage"])

    entry = w4.register(my_l4_orch, kind="orch")
    w4.init()
    w4.run(entry)
```

In `stages.py`, use the CPU handle borrowed for this invocation.

```python
def my_l3_orch(orch, args, config):
    orch.submit_sub(args.handle(0))
```

### Fork sequence

L4's `init()` allocates the L4 Worker's HeapRing (before fork), then eagerly
runs `_start_hierarchical()` — `init()` is the single startup point, and it
returns only once the whole tree is READY:

1. Forks one child process per L3 Worker child
2. Each L3 initializes its subtree and waits for its children's `INIT_READY`.
3. Each L3 publishes `INIT_READY` and enters `_child_worker_loop()`.
4. The root attaches the mailboxes and installs the scoped registrations
   before returning from `init()`.

```text
L4 parent process
  ├─ L4 Worker + HeapRing (MAP_SHARED, inherited by L3 child)
  └─ fork ──────────────────► L3 child process
                                 ├─ inner_worker.init()   (eager, recursive)
                                 │    ├─ L3 Worker + L3's own HeapRing
                                 │    └─ forks L3's sub/chip children, awaits
                                 │       their INIT_READY
                                 ├─ publish INIT_READY (subtree ready)
                                 └─ _child_worker_loop()
                                      └─ on dispatch: resolve digest and start the L3 run
```

### Dispatch walkthrough

| Step | Where | What happens |
| ---- | ----- | ------------ |
| 1 | L4 parent Python | `w4.run(entry)` → resolve root registration → `scope_begin` → `my_l4_orch(orch4, ...)` |
| 2 | L4 `Orchestrator.submit_next_level` | Store the L3 callable identity and post registration to the L4 Scheduler. |
| 3 | L4 Scheduler | Register the task, enqueue it when ready and dispatch it to the target L3 child. |
| 4 | L4 LocalMailboxEndpoint | publish the digest, config, lease and inline arguments in a request frame and signal `TASK_READY` |
| 5 | L3 child `_child_worker_loop` | wake on `TASK_READY`; read digest → child-local slot → `my_l3_orch` |
| 6 | L3 child | start L3 run → `scope_begin` → `my_l3_orch(orch3, ...)` |
| 7 | L3 `Orchestrator.submit_sub` | Post the SUB task to the L3 Scheduler for dispatch to its SubWorker. |
| 8 | L3 sub child | child resolves digest to its local Python callable and executes `verify_result()` |
| 9 | L3 run fence | The L3 Scheduler applies the scope release and delivers all task outcomes. |
| 10 | L3 child | the inner run completes and `_child_worker_loop` writes `TASK_DONE` |
| 11 | L4 LocalMailboxEndpoint | sees `TASK_DONE`; returns success completion |
| 12 | L4 run fence | The L4 Scheduler settles the run and `w4.run()` returns. |

Each level's orch fn receives **its own** `Orchestrator` — the recursion is
symmetric. `Worker` code does not branch on `level`; the level is only a
diagnostic label.

---

## 10. Worked example — one L3 chip task

Given a compiled `chip_callable` with signature `(IN, IN, OUT)` that accepts
three float32 tensors of shape `(N,)`:

```python
import torch
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

w3 = Worker(WorkerSpec(3, children=[WorkerSpec(2, device_id=0)]), platform="a2a3sim",
            runtime="tensormap_and_ringbuffer")
chip_handle = w3.register(chip_callable)
w3.init()
try:
    a_buf = w3.create_buffer(N * 4)
    b_buf = w3.create_buffer(N * 4)
    c_buf = w3.create_buffer(N * 4)
    a = torch.frombuffer(a_buf.shm.buf, dtype=torch.float32, count=N)
    b = torch.frombuffer(b_buf.shm.buf, dtype=torch.float32, count=N)
    c = torch.frombuffer(c_buf.shm.buf, dtype=torch.float32, count=N)
    a.fill_(2)
    b.fill_(3)
    c.zero_()

    args = TaskArgs()
    args.add_tensor(a_buf.tensor((N,), DataType.FLOAT32), TensorArgType.INPUT)
    args.add_tensor(b_buf.tensor((N,), DataType.FLOAT32), TensorArgType.INPUT)
    args.add_tensor(c_buf.tensor((N,), DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)

    def my_orch(orch, task_args, cfg):
        orch.submit_next_level(chip_handle, task_args, cfg, worker=0)

    entry = w3.register(my_orch, kind="orch")
    w3.run(entry, args, CallConfig())
    # Read c here, while its backing is live.
finally:
    w3.close()
```

Step-by-step (one chip worker):

| Step | Where | What happens |
| ---- | ----- | ------------ |
| 1 | parent Python | user builds `args: TaskArgs`, calls `w3.run(entry, args, config)` |
| 2 | `Worker.submit` | resolve `entry` and invoke the registered Python orchestration with its Orchestrator facade, args, and config |
| 3 | `Orchestrator::submit_next_level` | Allocate a task slot, resolve tensor views and post registration with producer IDs. |
| 4 | Scheduler thread | Register dependencies, enqueue the ready slot and dispatch it to worker 0. |
| 5 | WT_chip_0 parent side | encode one leased task frame: write `config`, digest prefix, and the args blob; publish `TASK_READY` for the active lane or `PREPARE_READY` for a staged successor |
| 6 | chip_0 child process | validate the request, resolve the digest and report the snapshot and native preparation disposition |
| 7 | chip_0 native-run path | prepare if needed, enqueue in FIFO order after any required activation, poll execution and finalize the run |
| 8 | runtime.so | copy inputs to the device, dispatch AICPU and AICore, and finish copying the result into `c` before reporting success |
| 9 | chip_0 child | native finalization returns; write `TASK_DONE` |
| 10 | WT_chip_0 parent | observe `TASK_DONE`; push success completion |
| 11 | Scheduler | Publish the outcome and release the task's own reference. The scope releases its reference through a separate command. |
| 12 | `Worker.run` returns | `c` contains the result in shared memory, visible to the caller |

---

## 11. Design notes

### Why `CallableIdentity`, not a raw integer

Parent-side task slots need a stable identity that is valid across child
processes even when each target uses a different private execution slot. The
submitted `CallableIdentity` carries the 32-byte digest plus scheduling
metadata; each child resolves that digest to its own local slot immediately
before execution.

### Why tags travel with the arguments

The same invocation direction governs dependencies, grant checks, Host
snapshots and staged input and output copies. L2 materialization writes the
execution transfer and tag into bytes 70 and 71 of each `ChipTensor`. A
declared callable signature checks the direction for agreement. When the
signature is empty the invocation still specifies which values the callee
needs and which it may change.

### Why no `WorkerPayload` wrapper

The chip child resolves the local slot and materializes the args before
calling the native ChipWorker with the chip POD and `CallConfig`. The
scheduler's parent-private `TaskSlot` is held by WorkerThread for
the completion callback and is not passed into the child. The distinct,
generation-safe `PipelineSlotLease.slot_id` does cross the mailbox boundary.

### Why slots on heap, mailbox on shm

The slot's atomics, mutex and fanout vectors belong to the parent scheduler.
Each 64 KiB request frame carries only what its target needs for handoff.
The child can return that frame while the run-state entry remains live.

### How the slot stores arguments

An explicit submission keeps vector-backed `TaskArgs` in the parent slot.
The endpoint encodes the selected member when dispatching it. The blob
must fit in the target's argument slot. WSE chip mailboxes place one slot
per request frame after the run-state table. Other mailboxes store the
blob in the frame.

For a shared CHIP group the parent writes a single immutable template to
a POSIX shared memory pool at submission. The slot holds its lease in
`group_payload` and leaves `task_args_list` empty. Only a reference travels
in each frame, so the entire template can exceed a frame even though each
member must fit the ordinary argument limit. Acknowledging one frame
allows its reuse while other members can still open the same template.
See [shared template lifetime](worker-manager.md#shared-template-lifetime)
for release on completion, cancellation and child failure.

### Why `TaskArgsView` is just pointers + counts

`read_blob` constructs a non-owning view over the encoded records.
Counts allow bounds checks. Byte storage plus the copying `tensors(i)`
accessor avoids assuming tensor alignment in the mailbox. Native chip execution
consumes the materialized `PlatformChipArgs` snapshot.

---

## Related

- [hierarchical-level-runtime.md](hierarchical-level-runtime.md) — L0–L6 level
  model, three-component composition
- [orchestrator.md](orchestrator.md) — how `submit_*` actually builds the DAG
- [scheduler.md](scheduler.md) — how dispatched slots get worker threads
- [worker-manager.md](worker-manager.md) — `WorkerThread`, mailbox
  layout, fork ordering
- [chip-level-arch.md](chip-level-arch.md) — L2 single-chip: three-program
  model (host / AICPU / AICore)
- [`../src/common/task_interface/task_args.h`](../src/common/task_interface/task_args.h)
  — `TaskArgsTpl` template and the `ChipStorageTaskArgs` alias
- [`../src/common/task_interface/task_args_wire.h`](../src/common/task_interface/task_args_wire.h)
  — the L3+ `TaskArgs`, `TaskArgsView`, and the mailbox blob codec
- [`../src/common/task_interface/tensor.h`](../src/common/task_interface/tensor.h)
  — `ChipTensor` POD
- [`../src/common/task_interface/arg_direction.h`](../src/common/task_interface/arg_direction.h)
  — `TensorArgType` and its mapping to `ArgDirection`
