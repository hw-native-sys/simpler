# Task flow through a Direct MPI worker tree

The user submits a callable handle, TaskArgs and CallConfig. The parent owns the task graph. The receiving MPI executor resolves storage and callables in its own address space. The same-host and cross-host paths use the same worker frames; placement determines which storage can be opened or mapped there.

## 1. The three handles

| Input | Builder | Meaning at dispatch |
| ----- | ------- | ------------------- |
| CallableHandle | Worker.register | Carries the canonical callable identity. The receiver resolves its digest to a target-private executable or orchestration function. |
| TaskArgs | Tensor views, scalars, tags and explicit dependencies | The parent consumes dependency information and encodes the arguments the receiver needs. |
| CallConfig | Execution configuration | Contains thread settings, runtime-environment overrides and capture settings, encoded field by field. |

## 2. Callable identity

At each parent, NEXT_LEVEL selects a logical worker ID and SUB selects a member of its own pool. The static topology maps that role and ID to an MPI route. The 32-byte callable digest has meaning in the selected registry. An L2 rank resolves a chip callable, an L3 rank resolves a Python dispatcher that calls its inner Worker, and a SUB rank resolves a Python callback. The parent's executable slot is private.

Bootstrap descriptors and registration controls establish each receiver's registry. Post-start registration acknowledges installation on the selected targets before the caller receives a usable handle. Inner L3 registration installs the handles its orchestration needs for subsequent submissions. See [callable registration](callable-identity-registration.md) and [worker routing](remote-l3-worker-design.md).

## 3. TaskArgs from submit to native execution

The parent builder stores Tensor views, scalars, tags and explicit task edges. add_dep retains a producer; add_dep_wait specifies ordering only. INPUT, OUTPUT, INOUT, OUTPUT_EXISTING and NO_DEP control inference and output reservation. Each Tensor carries a Buffer descriptor and view geometry. A remote tensor sidecar names an owner allocation or window and the range the task may use.

| Phase | Form and owner |
| ----- | -------------- |
| Submit | User TaskArgs. The Orchestrator consumes tags and explicit edges. |
| Slot storage | The parent's task slot retains the tensor descriptions, scalars, callable and configuration while the Scheduler waits for dependencies. |
| MPI dispatch | The endpoint encodes dispatch provenance, digest, CallConfig and arguments into a versioned TASK or TASK_STAGE. No process-local pointer is required to identify another rank's allocation. |
| Receiver | L3 rebuilds orchestration arguments. SUB opens supported host backings to form mapped arguments. L2 resolves descriptors and context references locally, then materializes ChipStorageTaskArgs with ChipTensor records for the native ABI. |

A named allocation can cross a process boundary on the same host. A named heap slice also records its physical offset. Across hosts the caller needs a supported remote reference or explicit transfer. L2 native code selects the required transfer for host-backed and device-backed arguments. See the [buffer model](buffer-abi.md) and [MPI buffer representations](remote-l3-worker-design/buffers-and-transports.md).

## 4. CallConfig

The Orchestrator stores CallConfig by value in the task slot. The frame carries the defined fields and all twelve uint64 runtime-environment values. The receiving rank reconstructs CallConfig and passes it to its inner Worker or native run. Portability depends on the versioned codec. [Wire definition](../python/simpler/remote_l3_protocol.py)

## 5. Execution leaves

An L2 rank owns its chip context, ImportRegistry, allocation mappings and native run lane. It validates bounds and resolves owner-local addresses before preparing the chip run. Native preparation, launch, observation and finalization own different resources. A backend can grant multiple resource sets while requiring some device work to execute serially. See [run pipeline](run-pipeline.md).

### CHIP execution

#### Pipeline resource leases

Every runtime declares no `pipeline_depth` limit of its own: the declaration
says what the runtime can support, and how much of it a context uses is the
grant that context was given. A caller may state that grant —
`Worker(pipeline_depth=N)` — and an unconfigured local level-3 Worker on an
onboard program backend instead lets its endpoints measure it (see
[Automatic run admission](#automatic-run-admission)). Each owner of a per-run
resource is built to the grant, so a declaration costs nothing until a run holds
a set. The contract determines the concrete copy count rather than permitting
concurrent device execution by itself:

| Resource class | Copies | Selection |
| -------------- | -----: | --------- |
| `DELIVERED` | `pipeline_depth` | lease `slot_id` |
| `SCRATCH` | 1 | slot 0 |
| `POOLED_SCRATCH` | 1 per context | shared GM heap lease; ordered device execution |
| `EXEC_HANDLE` | 1 per execution role | runner-owned; not slot-indexed |
| `REPORTED` | 1 per `run_epoch` | `run_epoch` (declared in ABI v2; no runtime declares it yet) |

A run-owned lease is `{slot_id, generation}`. `RunResourceArena` mints it and
is the authority on ownership: releasing the current lease is idempotent, while
releasing it after the set has been re-leased is rejected. The arena holds
exactly the granted count and reports the three counts that always partition it
— free, live, and quarantined. A set whose run could not prove what it left
behind is quarantined: never reused, and still counted against the grant, so a
context cannot acquire more concurrency by failing.

#### Automatic run admission

A level-3 startup root with direct MPI chip children on an onboard platform can request automatic admission when no explicit pipeline, pending-run, launch-depth or workspace budget overrides it. The implementation reserves a bounded directory of possible run identities. A directory entry names a run and consumes no device workspace. Initial admitted capacity is one. As a chip proves sets usable, its measured capacity can grow. The parent reconciles the HELLO grants and folds the endpoint reports when a run retires.

A slot's proof is withdrawn when the resources that commit established are
reclaimed, become unprovable, or when the first launch on the slot cannot take
the per-set resources that live outside the workspace ledger. The count is a
prefix rather than a population because the lease pool hands out the lowest
free slot, so a proven slot above an unproven one must not be offered.

Each endpoint publishes its figure with a run's terminal state; the parent
folds the reports by `min` when the **whole** run retires, which is the one
point at which every endpoint that executed any of its tasks has reported for
it. An endpoint that does not size itself publishes zero, which the fold reads
as "no report" rather than as a capacity. A decrease confines the next
acquisition and nothing else: a lease already granted stays valid, its run
keeps its slot, and admission waits for the queue to drain. No record, result
or output is dropped. Retirement applies the new bound under the FIFO lock
before assigning a successor lease or waking an admission waiter.

Growing device storage is serialized by one permission per endpoint, so two
plans never hold their old and new blocks at once — which is also what makes an
allocation refusal attributable to one shortfall. A prepare that cannot take
what it needs performs two steps before its one further attempt:

- it **reclaims** the generations a region has replaced, and
- it **trims** every run-resource set nothing can reach — a set cached by an
  earlier run, with no consumer left, whose storage no reclamation would ever
  offer, because a region's current block is kept warm on purpose. The asking
  set is excluded by name; a set a live run reserved, one whose arena bank
  another run reserved — which is every set on a runtime whose arena is shared
  — and one a saved plan would resume into are excluded by what holds them;
  quarantined, release-unconfirmed and still-mapped storage is excluded because
  its bytes cannot come back at all. A trimmed set stops naming its storage and
  loses its proof *before* the release, so no freed address stays published and
  the admitted capacity falls with the resources it rested on.

If a launched run on the endpoint has a finish this endpoint will reach, a
prepare that still cannot be served is **stood down rather than failed**: its
saved plan, its input staging and its growth permission are kept, the caller's
orchestration callback is not invoked again, and it is retried when one of the
consumers it named at that moment finishes — at which point that consumer's set
is itself trimmable. The holders are the endpoint's launched runs whatever
regions they hold, because every managed block is charged against one device
allocator: a predecessor occupying another set holds that set's region keys and
never the candidate's, and a set being offered for the first time has no prior
holder of its own keys at all. A run that has merely prepared is queued behind
the same permission and is not something to wait for. Each named identity is
spent once, so the waits are bounded by the set captured at the first wait and
the directory, never by a capacity that can shrink underneath the plan. With no
such consumer, or with that set exhausted, the run fails with a typed
resource-unavailable error. Only an allocator capacity refusal enters this
retry policy; invalid requests, bookkeeping failures and a degraded ledger fail
without waiting for a consumer.

For host-built graphs, the slot owns the completed host plan while parked:
its task-image sources, Definition publication, tensor leases and captured
dependency graph survive destruction of each preparation attempt. Full-arena
runtimes also retain their host arena; A5 HBG retains the compact task image
and resident scheduler plan without a common arena header. A retry references the
retained inputs and commits that plan without copying HOST inputs or invoking
the callback again. Pending publication and leases move to exactly one Runtime;
a successful bind cannot be rebound before publication. A backend without plan
retention rejects a post-callback wait. Terminal failure retires the native
context before aborting the plan, and an unproven abort retains caller borrows.

Phase traces drain at each wait so no trace retains a destroyed HostApi. The
slot's bounded record pool appends retry records and preserves its dropped
count; the successful attempt's invocation identity labels the combined
artifact. Dependency capture moves with the plan and is restored only after image
publication succeeds, for the existing exporter on that thread. Diagnostic exclusivity and artifact
formats are unchanged.

There is no device-byte quota and no device-memory fraction. Only the four
managed workspace regions take part in waiting and reclamation; per-set
completion events, runtime storage and host buffers are separately fallible and
fail outright, so this is not whole-device OOM recovery. No latency or
throughput benefit is claimed.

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

The L3 Worker serializes orchestration callbacks and owns a FIFO of admitted runs. pending_run_depth bounds non-terminal runs at that parent. The parent assigns a generation-safe lease to a run entering an executable or preparable role. A run that has not acquired a lease cannot dispatch. Returning the lease, releasing the reservation and waking blocked submissions happen at retirement.

Each L2 rank advertises its granted depth and resource sets in HELLO. The parent reconciles the grants before dispatch. An explicitly requested depth must be supported by the children. Logical FIFO admission, physical lease selection and permission to launch are separate decisions. When a chip accepts work it reports the actual slot, generation and dispatch identity. Native backend capabilities, diagnostic constraints and predecessor fences govern joined launches.

#### HBG build ownership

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

#### Chip task staging and observation

A single-grant chip rank accepts one active task and sends its terminal result. A rank advertising staging can also receive TASK_STAGE for a prepared successor. TASK_PROGRESS reports the disposition when the successor has only been validated and when the backend has completed native preparation. TASK_ACTIVATE authorizes launch; actual launch and physical end have separate receipts. A prepared successor holds the appropriate resource lease until activated, abandoned or retired.

Joined device submission requires a prepared, activated successor. The lane checks both runs, including ownership of borrowed device spans, diagnostic settings and available diagnostic capacity. Live communication resources constrain joined launch. If the backend cannot establish the ordering boundary for the pair, the successor waits. Host preparation can still overlap an earlier device run where the backend permits it. [Native lane checks](../src/common/worker/chip_run_lane.cpp)

The parent uses TASK_OBSERVE to request strong observation of a live task. If the device has launched but has not reported physical end, the chip owner enters its native wait while the rank continues handling heartbeat and cancellation. Final validation, output materialization, diagnostics and cleanup precede a successful COMPLETION. A fault with unproven cleanup retains the affected native resources for recovery.

#### Retained temporary buffer

Both host runtimes copy ordinary non-child tensor arguments in through a
retained temporary buffer owned per pipeline slot, instead of a per-run `device_malloc()` /
`device_free()` pair. The retained storage belongs to the native runtime.

On each bind the host runtime sizes the retained buffer from the run's
non-child tensors, growing it (free old + malloc new) only when a run needs
more than is currently retained, and bump-slices each tensor from it. The
buffer lives on the `DeviceRunner` across runs (freed once at finalize); the
platform only stores its `{addr, size}` slot. If a grow allocation fails the
run fails before the device arguments are copied in. The grow/slice logic is
`RetainedTempBump` in `src/common/utils/retained_temp_bump.h`; see
`tensormap_and_ringbuffer`'s `RUNTIME_LOGIC.md` §2.4 for the mechanics.

### SUB and nested L3

A SUB executor shares its parent's host, resolves its registered callable and maps supported named host tensors before calling the Python function. A nested L3 resolves its parent-facing dispatcher, reconstructs the arguments and runs an orchestration against its own Orchestrator. Its child submissions follow the same protocol.

## 6. Data flow through a submit

The user's Python orch fn receives an `Orchestrator` facade (not a `Worker`)
and calls `submit_next_level` / `submit_sub`. NEXT_LEVEL submits return an
opaque, run-scoped `TaskHandle`; SUB submits return `None`.

```python
class Orchestrator:
    # Each selected Worker ID belongs to this parent. Children in an MPI tree
    # use the worker_id in their topology entry.
    def submit_next_level(self, handle, args, config=None, *, worker) -> TaskHandle: ...
    def submit_next_level_group(self, handle, args_list, config=None, *, workers) -> TaskHandle: ...
    def submit_sub(self, handle, args=None) -> None: ...
    def submit_sub_group(self, handle, args_list) -> None: ...
```

The handle exposes no slot fields or constructor in Python. It can only be
passed to `TaskArgs.add_dep` or `TaskArgs.add_dep_wait`, which creates a task
edge without inventing a tensor dependency. `add_dep` retains the producer
until the consumer completes; `add_dep_wait` only waits for producer
completion. Handles from another run are rejected before a slot is allocated.

Where the data goes after submit:

1. `CallableIdentity` — copied into `slot.callable` (parent heap)
2. `TaskArgs` — moved into `slot.task_args` (parent heap, vector-backed).
   Tags and explicit handles are consumed during the same submit call for dep
   inference and **never carried across the dispatch boundary**.
3. `CallConfig` — copied into `slot.config` (parent heap, POD)
4. The run lease stays in the parent slot. Dispatch provenance identifies the run, dispatch, task slot and group member. The L2 reports its actual physical lease in progress receipts.

## 7. Data flow through dispatch

The Scheduler selects an eligible logical worker. Its endpoint encodes the slot and submits the command on the session route. A rank accepts new TASK, TASK_STAGE and CONTROL commands in sequence order. Follow-up signals identify the existing sequence. The receiving process resolves its registry and buffer descriptors before executing the task.

### Memory partitioning

| Resource | Owner and use |
| -------- | ------------- |
| Task slots, TensorMap and graph dependencies | Parent process. Only arguments, dispatch identity and configuration travel with the task. |
| Worker heap rings | The parent allocates named shared host backing. A same-host consumer maps its designated slice using the offset and view bounds. |
| Callable registries | Each executor installs and resolves its own entries. |
| Chip allocations, domain windows and native context | The L2 rank holding the device context. Other ranks use explicit references and controls. |
| MPI command and progress buffers | Parent and child retain the bytes and dispatch records needed for each outstanding sequence. |

## 8. Data flow on completion

The receiving rank replies with COMPLETION for the original sequence. The endpoint matches it to a dispatch and delivers the outcome to the Scheduler. Success releases dependent work and eventually the run's slot references. Failure propagates through the affected graph and successor fences. A staged or physically ended task can still have pending observation, output copy-back, diagnostics or cleanup. A terminal receipt is required before reporting success to the caller.

## 9. Recursive composition

For an L4 → L3 → L2 tree, rank 0 runs the L4 controller. Each L3 rank installs routes to its L2 children and serves its L4 parent. The L4 callback selects a logical L3 worker; the L3 callback selects a logical L2 worker of that L3. The L2 runs the kernel and returns the terminal outcome to L3. After its own graph settles, L3 returns the outer dispatch outcome to L4. Each parent can use worker ID 0 independently.

## 10. Worked example

The vector-add controller registers a Python dispatcher on two L3 workers, makes input and output buffer handles, transfers input bytes and submits work to each logical target. Each dispatcher constructs chip arguments and submits to its L2 child. The controller copies the result from each owner, compares every element with the expected value, then releases the handles. See the [runnable MPI example](../examples/workers/l4/vector_add_mpi_direct_l3/main.py).

## Related

- [Orchestrator](orchestrator.md) covers task slots, tensor dependencies and scopes.
- [Scheduler](scheduler.md) describes ready queues and completion.
- [Worker manager](worker-manager.md) covers route selection and endpoint progress.
- [Direct MPI design](remote-l3-worker-design.md) describes topology, worker roles and lifecycle.
