# Run completion fences

A5 Scalar-side publication follows the [shared hardware and scheduling premises](../zh-cn/design/a5-hbg-graph-task/build-execute-separation.md#a5-hardware-principles), including explicit DSB at dependent ld/st and atomic boundaries. A future STARS task notification is not a replacement for the run-completion and resource-retirement proofs defined here; mapped SPR storage alone cannot supply a general event lifetime.

How an onboard run's completion is established, who owns the resources that
establish it, and what runs queued on the same streams may rely on.

Each prepared execution retains its own last boundary observation. It starts
pending, moves with the execution, and remains available after the slot's fence
is retired and rearmed. A successful stream synchronization can prove physical
completion independently. A late observer never queries a successor's events.

## Initial publication of the run-result region

Each onboard `KernelArgsHelper` holds its own optional `OnboardRunResult`.
The result owns the host read state and a noncopyable device lease. Moving
the helper transfers the result. Releasing the launch view leaves the result
available for late observation, even after the execution slot is reused.
`HostApi` reads only its bound host region. Without one it returns no
payload. A slot lookup could return a successor's result. The A5 Calendar
recovery callback holds the same result during device readback. The device
epoch validates publication.

The runner retains outstanding results for checked close, including those
left by failed preparation cleanup. A bind that parks for resources precedes
result allocation. After proof of last use the runner returns reusable
storage to `ReportedPool`, which keeps at most one idle region. The pool also
holds failed allocation outputs awaiting checked free on their originating slot.

Context close first reads all required replay evidence. A read failure keeps
every lease for retry. Once those reads succeed, each successful free retires
its own lease. A failed free leaves the lease and its observed evidence with
the call so a close retry can finish without repeating the read. Device reset
invalidates the addresses and skips individual frees.

Peer cancellation uses a host-written flag on a separate cache line in
the live call's result storage. The A2/A3 TMR scheduler invalidates that line
before polling. The host may post a request before the first callback, so
device initialization leaves the flag alone. Once a transfer is attempted,
even if the copy reports an error, the host keeps that allocation through
last use and excludes it from the idle cache. Runs without cancellation
still reuse idle storage without an extra host-to-device copy. The terminal
record covers both the TMR error tail and the optional retirement details,
so the host validates their publication together.

Program execution retains its structured result record. Kernel execution
requests that record when any diagnostic in its own `CallConfig` is enabled;
DFX-off eager and captured Kernel calls have no private record. Their existing
nonzero run epoch still identifies the invocation and Core reports. A zero
result address means no private publication, independently of that identity.
Required terminal handoff, signed callback errors and explicit RTS observation
remain part of execution without a private record.

Kernel context initialization reserves mandatory execution resources before
warming the initial granted result caches. Only an allocation returning the
explicit out-of-memory status with no address may leave an optional cache
missing; other allocation and initialization-copy errors still fail init.
A requested capture preparation requires initialized backing and refuses before
publication when it is unavailable. Program and requested eager preparation
retain strict lazy initialization. No request silently falls back to no record.

For a requested record, cold preparation initializes
`NativeInvocationResultStorage` once, including its result prefix and private
replay-evidence tail. Device entry invalidates the current publication before
every execution. This does not add a host reset task to the captured sequence
or erase evidence on replay. A failed cold copy retains the original allocation
for checked cleanup.

Kernel result allocation failures retain the platform's original status.
Program preserves its existing INTERNAL allocation-failure result and lazy
record allocation. Initialization-copy and checked-free failures retain their
original status in both modes; a failed allocation's nonnull output remains
owned but unusable until checked free succeeds.

Execution progress and normal successful observation perform no private-result
D2H. An SDK error can request the original call's optional structured detail;
that detail cannot override the SDK verdict. Only requested result backing admitted for recording
requires the separate replay-evidence read at external-use cleanup. That read
never becomes an eager progress or ordinary result-observation prerequisite.

## The question a stream cannot answer

An onboard run submits exactly two kernels: an AICore kernel and an AICPU
kernel, on two distinct streams. `rtStreamQuery` and
`aclrtSynchronizeStreamWithTimeout` answer *"is this queue drained"*. While a
queue only ever holds one run's work, that is the same question as *"is this run
finished"* — which is why the runner used to ask it.

It stops being the same question the moment a successor is queued behind a
predecessor. A stream query would then report the predecessor incomplete until
the successor had also finished, and a stream wait would block on the
successor's kernel to answer a question about the predecessor's. Both are wrong
in the direction that matters: a run would never be reported complete until the
whole pipeline drained.

So a run gets a boundary of its own.

## Direct L2 execution completion and result delivery

A direct L2 call can physically retire and return its execution slot before
result observation. Its native carrier, original streams, Program IO and error
attribution remain owned until explicit wait/finalize or owner close.
`RunHandle.done()` caches that call's execution completion or terminal error;
it does not observe SDK success or deliver Program outputs. A later explicit
wait can still observe subsequent work queued on shared streams. A3 Program
early enqueue instead leases an exclusive stream pair through observation.

The pipeline depth therefore bounds concurrent *execution*, not the worker's
host footprint: a retired call leaves the depth while keeping its carrier and
staging, so the retained set grows with the number of results a caller has not
taken. That is not a leak — each one is a result its handle still entitles the
caller to — and it is deliberately uncapped, because capping it would reinstate
the wait-before-refill coupling this separation exists to remove. Program
staging pressure reclaims through the typed resource-wait path, which delivers
an older completed call to free its backing; a caller-owned-IO workload reaches
no such pressure, so `ChipWorker.unobserved_completed_run_count` and its
`..._high_water` peak are what make the retained set visible before it becomes
a footprint surprise. Both count what this worker has *recorded* as complete —
a call whose device work has finished stays uncounted until a poll or wait
records it — so they are a lower bound, not a device measurement.

Hierarchical L3 endpoints publish physical completion separately from semantic
terminal results. Each member's physical END returns its endpoint lane credit;
whole-run admission returns only after submission is closed and every task/group
member has ended. The child retains the original entry, native carrier and IO
until strong observation and finalization publish DONE or FAILED. TensorMap outputs and task consumption
remain result-terminal, as does public L3 `RunHandle.done`.

Explicit wait requests observation, including when the request precedes task
publication. Eligible installed activations reach the child before it enters a
blocking observer. Before calling the observer, the child also rechecks request
frames so that publication during native preparation or launch can reach the
same admission loop. Idle or entry-pressure delivery and close also finish retained
results; physical progress never requires a whole-stream observation merely to
admit a successor. One-resource-set and staged execution use the same child loop.

When a Program runs on the runner's shared bootstrap streams and someone is
waiting for its result, the lane finishes its stream-wide observation before
launching the next call onto the idle lane. A successor may still prepare.
Independent streams, caller-owned submissions and already launched successors
keep their normal progress order.

A5 Program Calendar submissions on the owned stream pair attach a fault watch
to each prepared execution. Each registration has independent notice and
readback deadlines, even when observations overlap on a reused slot. A recovery
callback reads device state outside the recovery lock. Until it returns, polling
defers retirement and blocking cleanup waits for that watch. A stream-wide SDK
error also waits for pending watches on the pair. The observer retains its SDK
result and a retired predecessor keeps its own physical completion proof.
Shutdown joins the recovery worker and settles outstanding watches before
releasing the device monitor.

A still-unobserved call that the lane already rejects does not publish Program
HOST outputs during finalization. The internal finalization operation receives
that delivery decision before copyback, while retaining the call's actual native
observation and mandatory cleanup. An earlier lane error does not turn a later
native zero into a fabricated SDK error. A result already confirmed and delivered
stays cached; caller DEVICE writes cannot be rolled back by this host decision.

The strong observer and Program copyback remain the native call's existing
wait/finalize path. Kernel calls gain no implicit tensor transfers. Physical
completion does not replace strong error observation or Program output delivery.
A host wait deadline and the configured RTS stream-synchronization budget are
separate limits; this host protocol does not change either timeout budget.

## Stream binding

`PreparedExecution::streams` records the actual AICPU/AICore handles at launch,
under the execution claim and before Runtime publication. Publication, kernel
submission, boundary records, completion fallbacks and queued-wait discharge use
that binding. The handles borrow their lifetime from the existing owner: A2/A3's
`RunStreamPair` retains active execution owners and separate references to the
original Core stream for live observers. Stale code can replace the current Core
stream after physical retirement while an old observer keeps its handle alive.
The A3 stream-pair pool retains these same owners per selected pair.
A5 retains its bootstrap streams for owned execution and its kernel-context
streams for borrowed execution until runner teardown. Preparing a successor does not select
or replace a stream.

A5 keeps progress in `PreparedExecution::device_progress`. The lane publishes
transitions with release stores and observers use acquire loads. Moving the
execution transfers its progress and physical completion proof. Reusing a
resource slot leaves the retired execution's proof available to its observer.

A partial launch can require a drain while still `Enqueuing`. Only a
`Submitted` execution with live resources queries its fences. A successful
query publishes `DeviceComplete`, so a successor's stream abort cannot erase
the predecessor's proof. Cleanup publishes `Drained` even on failure, and
polling a drained execution checks `physical_complete`. Caller-owned
submissions stay `Idle` because the caller observes completion.

On an execution failure, an owned Program context keeps its bounded device drain
and reset policy. A borrowed kernel context is poisoned without a device-wide
drain or reset; the caller owns device recovery. The native entry
`simpler_launch_run_on_stream` binds a borrowed caller stream to an already
prepared run. Public `Worker.init(borrowed_context_generation=...)` and
`Worker.submit(..., caller_stream=...)` use this same native path. Caller-owned
Kernel submissions use `simpler_prepare_caller_run` and
`simpler_submit_run_on_stream` over the common preparation and launch machinery,
retaining the original run through all model uses when recorded.
Program has no eager/capture mode selection. The [capture execution contract](native-capture-common-contract.md)
specifies preparation purpose, recording behavior and support limits.

### A3 Program stream ownership across refill

For a joinable Program invocation with no caller stream, both A3 runtimes lease
an exclusive AICPU/AICore pair at launch. A physical END releases the execution
slot but not this lease. Only release of both the physical submission owner and
the retained call's stream lease makes the pair available for reuse. As a result,
the strong SDK observation of N does not wait for N+1 merely because N+1 is
queued behind it. The existing whole-operator event dependency on the successor's
AICPU stream, followed by the CPU-to-Core fork, still serializes execution of
the two operators. An event never becomes an SDK success verdict.

Pairs are created lazily, then reused. Their high-water mark follows outstanding
stream-owning calls, not physical slot identities or total invocations. The L3
retained-entry capacity already bounds live carriers; direct clients retaining
unobserved results may keep more pairs, just as they retain result backing.
Code publication marks all pairs stale; recovery, checked destruction and
reset abandonment cover every owned pair. Kernel, caller-stream, A5 and ordinary
non-joinable paths retain their existing stream contract. This separates
queue-local waiting, not device-wide failures.

## Borrowed caller ordering

The caller orders its own device input writes before the native launch and may
queue output consumers immediately after that launch returns successfully.
`simpler_launch_run_on_stream(ctx, run, caller, predecessor)` uses the existing
prepare/launch/poll/wait/finalize transaction; `predecessor` is null for ordinary
launch, or names the same joined-launch predecessor as `simpler_launch_run_joined`.
The caller must serialize submissions and keep its stream, external buffers and
native run storage alive through explicit wait or close. Launch returns an
enqueue result; wait/finalize report the native drain outcome, with the status
scope described below.

Successful caller-stream synchronization observes device execution; it does not
tear down Simpler's host resources. Native finalization or `Worker.close()` is
still required, with the borrowed context and stream alive through cleanup.
`Worker.close()` owns accepted handles, including dropped or unwaited handles;
callers need not wait each handle separately. Host bookkeeping and cleanup
failures use the finalization return code or close exception. SDK synchronization
cannot certify that later host cleanup succeeded, and no asynchronous callback
or private success verdict is substituted for those lifecycle results.

```text
caller/AICPU: prior work -> metadata/descriptor H2D -> record Fork -> kernel -> wait CoreDone -> record CpuDone -> record Tail -> later work
AICore:                                            wait Fork -> kernel -> record CoreDone
```

An explicit caller is the actual AICPU execution stream, not a third stream
joined to a hidden AICPU queue. `Fork` precedes the AICPU kernel: that kernel can
wait for AICore's handshake, so putting the fork after it would deadlock.
`CpuDone` follows both the AICPU kernel and the wait for `CoreDone`; caller
ordering requires this whole-operator join even without cross-run early enqueue.
A controlled AICPU failure is therefore on the caller stream itself. Completion
events and nonblocking queries are not error verdicts; the caller observes the
RTS execution error through stream synchronization.

Ordinary physical progress and slot refill use only own boundary and
queued-wait-consumption proofs. They perform no private-result D2H, whole-stream
synchronize, semantic result observation, or Program tensor copyback. The
execution-only `wait_run_completion` follows the same result-observation boundary.
When retained resource capacity is exhausted, blocking lane progress can instead
observe and finalize an older completed call, including its required Program
copyback, to release that call's host staging. The pipeline grant bounds active
execution, not caller-owned unresolved observations: memory grows with outstanding
handles until wait/finalize/close, and prelaunch carrier allocation can refuse.
Explicit native wait/finalize observes
the original bound streams once and caches its result. That observation is
stream-wide: later caller work can affect its latency or returned RTS error.
There is no isolated per-run error attribution promise. Boundary or `Tail`
success proves covered last use and does not replace this error observer.

Explicit observation uses the original run's bound streams for TMR and HBG,
including A5 resident HBG. Normal explicit success performs no private-result
D2H; diagnostic records cannot replace the SDK verdict. This completion and
observation implementation still needs fixed-source hardware qualification.
Earlier caller-error qualification does not qualify a different source version
or mode. None of this opens capture/replay or proves arbitrary Core faults use
the same status channel.

`RunCallerOrder` owns two reusable events for this alias: `Fork` and `Tail`,
allocated lazily per occupied slot. There is no caller-to-CPU Start edge and no
CPU-to-caller self wait. Poll queries `Tail`, and drain proves that tail consumed
before retirement. The helper still supports a distinct caller, whose queued
exit wait holds the AICPU boundary reference until its tail completes. No caller
stream is owned, destroyed, reset or assigned a new failure policy by this helper.

Ordinary non-joinable Program launch without a caller retains the shared pair. A
publication or an earlier cross-run dependency uses the same CPU-to-Core fork;
a cached descriptor with no caller and no preceding dependency queues neither
a copy nor a fork. Timing marks do not substitute for these ordering edges.

An attempted record or wait may be enqueued even when its API reports an error.
The launch transaction is therefore `Partial` from the first dependency,
caller-edge or asynchronous publication attempt, with its resources retained.
If no tail was recorded, bounded synchronization of each distinct bound stream
is the failure-path fallback. A cross-run CPU wait lacking its proof event is
conservatively retained even if its predecessor's pair synchronizes: the table
cannot prove that pair includes the actual waiting CPU stream. Failed proof
keeps references quarantined; borrowed execution never resets or synchronizes
the whole device. Launch failure does not establish the exit dependency, so
callers cannot consume output merely because launch returned an error.

The entry validates the current borrowed RTS context. Caller-owned Kernel
preparation checks read-only HOST controls before orchestration. The original
run holds live resources until the last use on any execution stream. Program
capture is refused before changing caller or claim state. The common eager launch
publishes its Runtime descriptor asynchronously on the actual AICPU stream;
its entry fork orders the AICore reader behind that copy. The slot retains a
pinned immutable source through run retirement. A copy attempt marks Partial
before entering RTS, so enqueue failure cannot acquire a no-submission receipt.
The two kernel boundaries consume an ordinary publication fork; unproven partial
work requires bounded private-stream discharge or quarantine. Bulk HBG arena
publication and DFX writes retain their own synchronization. The compatibility
`simpler_kernel_mode_launch` stub and capability bit remain closed; public Worker
eager uses the shared native lane. Native completion events and their caller
references remain distinct from a captured-graph lifetime contract. A successful caller-owned submission returns its slot immediately.
The caller finalizes the original run after ending model and in-flight uses.

A direct L2 Python `Worker` owns the native `_ChipWorker` itself. Its callable
handles, argument imports, source uses and close journal belong to `Worker`;
there is no intervening public Python `ChipWorker` registry or lifecycle lock.
The public compatibility `ChipWorker` is the only route that retains its own
wrapper lifecycle; the forked chip-child path holds the native binding directly,
as direct L2 does. Every route initializes the native runtime through the same
internal binary-path/logging adapter and executes through the existing native
run lane. `Worker`'s operation lease and owner-thread close checks remain the
direct L2 lifecycle authority.

On A2/A3 a direct L2 Worker initialized with a borrowed context requests
the native pipeline depth at startup. The runtime grant caps the number of
launched runs. The lane checks each pair for complete device-storage
borrows, available resources and stream ordering. Register external
allocations with `Worker.register_device_storage`. An address-only device
buffer cannot authorize an early launch. An eligible successor may queue
while its predecessor executes. Device execution stays ordered by the
predecessor's whole-operator event. L2 accepts no public `launch_depth`
setting.

The direct `ChipWorker::submit_chip_run` / internal `_submit_chip_run_direct`
entry accepts an optional caller stream. The lane validates it before admitting
or preparing any new run. A successful return guarantees actual enqueue, not
merely a prepared handle: it tries the existing joined-launch route, and drains
a predecessor before launch if that route declines or the configured launch
depth is one. Launch errors are thrown before returning instead of being deferred
to the handle. Without a caller stream, the existing prepared-successor behavior
is unchanged.

The stream is recorded on that run, including a declined join's ordinary-launch
fallback. Poll/wait/finalize and argument borrows remain the lane's existing
lifecycle. Caller ordering covers device work; Program host output copy-back
still requires run completion/finalization. The public `Worker.submit` exposes
this argument on direct L2 and supports borrowed RTS initialization.

`ChipWorker::init` / internal `_ChipWorker.init` can select a borrowed,
already-current RTS context with `borrowed_context_generation`. The value must
be nonzero; omission selects owned-device initialization. Both routes load the
same runtime and create the same native storage and lane. Borrowed initialization
rejects SDMA/simulator options. Both onboard ownership policies manage internal
workspace and accept the same optional byte budget. Its config is the native
admission input; each submission still supplies its own config. Generation is retained in the native environment
binding; public Worker forwards it on the direct L2 onboard route.

ChipWorker retains a host-only environment identity from native context creation
through successful teardown: process, non-repeating incarnation, nonzero logical
context generation, device and owned/borrowed policy. Borrowed generation is
supplied by the caller; owned generation belongs to its native incarnation.
Failed rollback/teardown preserves the identity and runtime binding for cleanup.
Native context validation rejects a foreign process before entering the runtime.
The run lane also retains its immutable creating process, independently of the
worker pointer or environment lifetime. Inherited run handles and lane operations
reject before taking the lane mutex, including cached status queries: a parent
thread may have held that mutex at fork. Non-throwing stop/detach cleanup in the
child leaves the inherited lane untouched; worker destruction retains its native
storage and library without locking the lane or invoking device cleanup. This
is a refusal contract, not permission to execute inherited device work.
Buffer sources capture this identity and compare it on wrapping, descriptor
validation and attachment; it is independent of run, lease and Buffer generations.
The identity associates the source with the runner that validates the adopted
RTS context; it neither detects an external reset nor proves pointer ownership.

Before lane progress or native phase mutation, current-context validation rejects
a mismatched RTS context with `ExecutionContextRefused`, a `std::runtime_error`
subclass translated to the Python `RuntimeError` subclass of the same name.
The classification reaches `RunHandle.wait`/`result` without a separate Python
preflight callback; refusal preserves waiter retry and run references. Restoration
permits retry with the existing run handle. Other native wait errors remain
terminal; the C ABI validation status codes are unchanged.
Python operation leases check the same native context outside the lifecycle lock
before the operation body. This includes L2 submission, registry and memory/IO
operations and automatically covers new leased APIs. The source-only
`device_location` query explicitly opts out; its lifecycle lease still pins the
tree. Direct native allocation/free/copies, device-memory queries and diagnostic
flush enforce their own backend-entry boundary. Close checks before
claiming CLOSED or a teardown attempt; a rejected claim preserves the prior
lifecycle. An accepted close failure keeps CLOSED and retryable cleanup debt.
Native register/unregister and the legacy Python registry enforce their own
pre-mutation boundary through the same validator.
A failed borrowed initialization explicitly closes before destroying the runner;
if close fails, it retains the context, library and storage for `finalize`, and
refuses reinitialization. Successful rollback leaves an uninitialized worker that
can retry. Successful `finalize` is terminal. If the worker itself is destroyed
without completing close, it detaches surviving handles with an error and retains
native storage, lane snapshots, context and runtime library for the process
lifetime. It cannot prove safe reclamation at that point.

Public direct L2 `Worker` consumes this native lane for owned and borrowed
eager calls. Captured-graph ownership remains a separate requirement.

A failed preparation is a distinct terminal outcome. Only a rollback that
released its bindings, execution preparation and saved resource plan publishes
a release marker in the destroyed host carrier. The call owns its storage
exclusively. ChipWorker checks the original context and storage addresses and
consumes the marker once before it can return the storage to the slot. A new
prepare discards an unconsumed marker before descriptor checks. A copied
marker, an uncertain cleanup or zeroed storage cannot prove input release.

On a proven refusal, ChipWorker reports `RunPreparationRefused`, the lane
releases that run's caller borrow and Python releases that invocation's source
reservation. Unknown release state retains borrows and poisons lane admission.
A resource wait keeps the live plan and its borrows for retry.

A launch setup failure uses the same release verdict only after an explicit
`NotStarted` result and successful finalize. The platform clears this proof
before calling the launch backend: a backend exception cannot infer it from a
missing ActiveExecution. The lane preserves the original launch error while
retiring this invocation's references and allowing a valid retry. Partial,
ambiguous and failed-cleanup paths do not produce this verdict.

The common onboard and simulator `launch_execution` entry owns the prepared
state and allocates its `ActiveExecution` record before invoking the backend.
The backend receives a reference and cannot consume that owner. An explicit
`NotStarted` result returns the prepared state for rollback; a partial result
or escaping backend exception returns an active owner without acceptance.
The hand-off after submission only moves existing owners and allocates no
memory. Query, wait and finalize receive that owner; the existing drain and
failure-isolation rules decide retirement. Partial results and backend
exceptions close runner admission through the same policy, after the owner
is installed. A failing recovery policy cannot discard the owner or replace
the launch rc. An exception or missing receipt is never a no-submission proof.

In A2/A3 and A5 simulation, `PreparedExecution` owns the result region,
invocation evidence and peer cancellation word at a stable address. A launch
retry keeps that object. Once launched, `ActiveExecution` keeps it and a
reference to the context lease through finalization. Physical retirement
can return the pipeline slot while the original `HostApi` still reads the
same region. The publication epoch validates the record. The context can
close once all execution owners have released their references.

## Callable registration and execution mode identity

The native registration and execution-mode contracts apply to both owned and
borrowed runners; the caller-ordering details for borrowed submissions are in
the preceding section.

Native `ChipWorker::register_callable(image, size)` (Python
`_ChipWorker.register_callable(callable)`) returns a runtime-assigned ID on an
initialized PROGRAM or KERNEL worker. Both modes use the optional
`simpler_register_callable_v2` symbol; a KERNEL context uses the kernel
preparation path internally. Explicit-ID `register_callable(id, callable)`
remains available and shares the registry; an ID that is already registered is
rejected with INVALID_ARGUMENT. A runtime without the optional entry can still
initialize and serve its existing APIs; requesting auto-ID registration raises
an explicit unsupported-entry error. Neither overload initializes the worker.
The public Python `ChipWorker` wrapper retains its existing CallableHandle API.

Automatic and explicit registration share one ID namespace, one image-buffer
cache and one 64-slot table (`MAX_REGISTERED_CALLABLE_IDS`, mirrored by the
AICPU executor's `orch_so_table_`); the slot number is the ID. Equal images
receive distinct IDs, with upload sharing governed by that cache. Capacity is a
slot count, not a memory budget: with all 64 slots occupied, registration fails
until an ID is unregistered. Failure leaves the output ID at -1 and preserves
the runtime's existing cleanup ownership; exhaustion returns INVALID_STATE.
IDs can be reused after explicit unregistration, so callers retire all users
first and discard stale IDs. The registration and unregistration entry points
serialize internally on the context, so an auto-ID scan and its claim cannot
race an explicit-ID claim of the same slot; finalize takes the same lock, so
teardown cannot clear the registry under a registration. Runs, initialization
and destroy still rely on the caller contract. The old C symbol's signature and
kernel-mode capability bit remain unchanged. Adapters must explicitly select
v2; an integration-branch binary expecting a different signature under the old
symbol cannot be loaded as if it were compatible.

Execution mode is latched per native device-context handle, not per process or
submission. This handle identifies the C++ runner; it is not the borrowed
ACL/RTS current-context handle. `ExecutionModeLatch::latched_mode()` returns an
optional identity snapshot: empty means unclaimed, not PROGRAM. Identity,
initialization phase and resource retirement are separate facts. The latch mutex
serializes identity claims only; callers serialize native init/finalize/destroy
against operations using that handle. Concurrent claims cannot choose different
identities, but this does not make concurrent runner initialization supported.
A successful mode claim is never undone by finalize or a later initialization
failure. The same handle cannot switch between PROGRAM and
KERNEL; a finalized PROGRAM handle can initialize as PROGRAM again only when
its cleanup proof permits it. This C ABI permission does not apply to
`ChipWorker`, which rejects reinitialization after finalize. Borrowed submissions
use the shared native run machinery, so sharing prepare/launch functions is not
a mode violation.

## The boundary

Each stream records a boundary after its own kernel. The AICPU sequence has two
forms, depending on whether it queues its own AICore join:

```text
AICore: kernel(N) -> record core_done(N)
AICPU without Core join: kernel(N) -> record cpu_done(N)
AICPU with Core join: kernel(N) -> wait core_done(N) -> [WholeOperatorEnd timing mark] -> record cpu_done(N)
```

Stream order makes each record a proof: the event cannot complete before the
kernel ahead of it exits. An intervening dependency wait or optional timing mark
does not weaken that ordering. Caller exit ordering requires the Core join;
when this join is queued, `cpu_done` covers both kernels and can serve as the
joined successor's whole-operator dependency. A run is device-complete when
**both** of its recorded boundaries complete.

Three things that are *not* proofs, each of which is a way to get this wrong:

- **One boundary.** The two kernels handshake — the AICPU Run kernel spins
  waiting for AICore workers to report in — so either kernel can still be
  running while the other has exited.
- **A device-side handshake or completion flag.** Those are published from
  inside the kernel, before it returns.
- **A timeout expiring.** Expiry says the host stopped waiting. It says nothing
  about what the device is still doing, so it can never license freeing memory
  the device may hold.

The host must not wait for the AICore boundary before submitting the AICPU
kernel, for the same handshake reason: the AICore kernel may be spinning for a
kernel that has not been submitted yet. The two submissions stay back to back,
AICore first (see the launch-order note in each arch's `launch_execution_impl`), and
only the boundaries are waited on.

## Completion is not the verdict — a measured constraint

A boundary proves the kernel ahead of it **exited**. It carries nothing about
whether the device was happy with it, and on this SDK the two facts travel on
different channels.

Measured on a2a3 / CANN 9.0, on a run whose AICPU kernel returns a fatal status
(`tests/st/runtime_fatal_codes`, `scope_deadlock` and `explicit_fatal`):

| Call | Result |
| ---- | ------ |
| `aclrtSynchronizeEventWithTimeout` on both boundaries | `0` — both complete, so both kernels did exit |
| `rtStreamQuery` on both streams | `0` — drained, no error |
| `aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL)` before any synchronize | `0` — nothing recorded |
| `aclrtSynchronizeStreamWithTimeout(stream, 0)` | `107000` — a zero timeout is rejected outright |
| `aclrtSynchronizeStreamWithTimeout` with the run's timeout | **`507018`** |
| `aclrtPeekAtLastError` *after* that synchronize | `507018` |

So the stream synchronize does not merely *report* the exception, it is what
**materializes** it: nothing observes the fault until that call runs, and there
is no non-blocking form of it.

That splits the drain path in two, and the split is deliberate:

- **completion** — the run's own two boundaries. Bounded, run-scoped, and
  unaffected by anything queued behind them.
- **the device's verdict** — `sync_stream_pair`, because no other call produces
  one.

Explicit wait/result touches the whole bound pair under the stream contract.
Its normal path performs no private-result read, including resident HBG. On an
RTS error it may read the call's retained record for error detail; HBG uses that
record's signed scalar instead of a shared scheduler header that a successor may
have reset. Diagnostic codes and failed diagnostic transfers do not replace the
stream observer's verdict. Program outputs still require their own successful
D2H after the strong observer. A5 resident target qualification remains a
separate delivery requirement; CPU return-path tests do not establish RTS
propagation on hardware.

Physical retirement is separate: poll queries own completion and actual wait
consumption, and the internal `simpler_wait_run_completion` blocks on those
same events under the existing timeout when admission needs physical capacity.
On A2/A3 the blocking observer then waits up to the configured stream timeout
to retire the named stream-pair owner. A lock timeout retains the execution for
a later attempt. Its stream lease and slot remain held through diagnostics.
The active execution retains its own proof of stream-owner retirement so a
later poll can resume cleanup even after a joined run retires on the pair.
Neither operation synchronizes the whole streams or consumes a semantic result.
An event/observer error without independent stop proof retains unknown debt.

A live call keeps its opaque carrier and original stream handles through explicit
observation. Kernel and input-only calls release their large host Runtime and
bindings after physical last use. Calls with pending host outputs retain their
Runtime leases and original `HostStaging` backing until copyback; execution
`ExecScratch` references end after device and diagnostic readers stop. Detaching
the slot's staging alias frees no memory. The next call obtains backing through
the same workspace allocator and budget. Live-call facts remain until their IO
and bindings end; they are not an automatic result cache or a new depth quota.
Ordinary finalized carriers and idle result allocations remain reusable.

For diagnostics, `ChipWorker.runtime_buffer_addr(run)` reads the carrier of that
native run under the worker lock. A submitted `ChipRun` queries its own native
handle under the lane lock. The address follows the call through slot reuse
and physical completion. An empty, foreign, busy, isolated or finalized handle
returns zero. A snapshot holds no lease, so a reader must keep the run from
being finalized while dereferencing its address.

For direct L2 calls, `RunHandle.done` reports own execution completion or an
already cached terminal failure. A known true value stays true while a later
explicit observer waits, so it does not promise an immediately nonblocking
`wait`. It neither delivers Program outputs nor proves physical
reclamation is safe on a failed/abandoned host future. Program host-readable
publication follows explicit observation and successful required tensor copyback.
Hierarchical L3 `done` remains result-terminal rather than this L2 physical-progress query.
The chip child is the single owner of mailbox admission and native lane progress.
A parent's observation request is sticky, not a command to block the child:
while physical completion is pending, the child continues to stage and activate
new frames. The requested executing head advances the runtime's existing
physical wait in order: peer-cancel progress (where supported), AICPU and AICore
completion Events, caller-tail proof and queued-wait proofs. Each pending
synchronization owns its own budget from the resolved runtime configuration;
one Event's time is not charged to the next. Repeated polls do not renew a
pending operation's budget. At expiry, the runtime queries the actual Event
wait verdict with a bounded positive SDK wait; it does not fabricate an SDK
error or assert physical END. Ordinary pending progress is nonblocking.
When observation fails, the lane retains the runtime error, poisons admission
and enters the existing native error/finalization path without Program output
delivery. Failed cleanup retains its native ownership.
Physical END returns execution credit; the strong observer still establishes
the semantic result and completes required output delivery before terminal publication.
The hierarchical Program child calls `ChipRun._raise_if_failed()` before sending
its completion message; that result-delivery step can synchronize streams. It is
separate from native physical progress and is not a Kernel progression gate.
Borrowed streams remain live through explicit wait or close.

Exceptional close keeps unknown owners until the owned Program reset and all
post-reset probes confirm generation end. Collector writers and host readers are
joined before reset without a new final device-queue drain; already handed host
entries can finish their copy/publication tails while joining. Failed confirmation
keeps the context and backing. Confirmed close abandons unresolved carrier bytes
and code without reentering their C++ destructors or issuing per-resource calls
on reset-invalid handles. Its zero return reports environment teardown, while
retained handles preserve their original error. Borrowed execution never resets.

The candidate that does not require a synchronize is
`aclrtSetExceptionInfoCallback` — the driver invokes it when a device exception
occurs, so the error arrives without anyone waiting. It is device-scoped rather
than run-scoped and brings its own threading and lifetime contract, so it is a
subsystem rather than a call to drop in.

That subsystem now exists, is consumed, and refuses admission. The process owns
the driver's single callback slot (`host/device_fault_monitor.h`), and each
runner records the notices naming streams its own runs submit on, against the
device's live generation (`host/device_health_state.h`, including the fence that
retires a generation at a confirmed reset so one recovered fault cannot
quarantine a card for the life of the process).

**A notice the runner matches to one of its own run streams refuses future
admission, and does nothing else.** `device_admits_new_run` composes that
suspicion with the arch's own quarantine, and the shared c_api asks it at
prepare and at launch. The run whose finalize recorded the notice keeps the
outcome its own channels gave it; no drain, reset or recovery starts from a
notice; no resource is reclaimed; and the teardown consumer records only.
Unattributed, undecided, lost and dropped notices refuse nothing, and neither
does the absence of a notice — silence is not evidence of health.

What the match is, precisely: the notice names this device in the logical id
space, and its stream id is one this runner's run boundaries were recorded on.
That is **membership, not provenance.** It does not identify the submission that
faulted — on a5 the same `stream_aicpu_` also carries binary load, AICPU init
and callable registration — and it carries no time, so a late or recycled
identity can refuse work the device would have served. That availability cost is
the deliberate trade: a notice carries no run identity and can arrive late (16 s
is the longest lag measured, not a bound the SDK promises), so no rule over this
channel can distinguish a fault that impaired a run from one that did not.

Two consequences follow from membership-not-provenance, and both are accepted
rather than worked around:

- **A control-plane failure the host already reported synchronously can still
  refuse later admission.** On a5 the registration, binary-load and AICPU-init
  submissions ride `stream_aicpu_`, which is also a run-boundary stream, so a
  device exception raised by one of them matches. The caller has already seen
  that failure as a return code; the notice refuses admission on top of it.
- **There is no guarantee that an ordinary close and re-init is recovery.**
  Admission returns only through the existing confirmed-generation-retirement
  path — the force reset that confirms, then `retire_after_confirmed_device_reset`.
  A reset that was not confirmed, or a notification delivered into the new
  generation, leaves the runner refusing.

A test that deliberately drives a device-side failure therefore must not share a
worker with cases that expect a healthy runner. In the `prepared_callable`
directories that case lives in its own class
(`TestPreparedCallableRegistrationFailure`), because the worker fixture is
class-scoped and `DevicePool.allocate` refuses rather than queues — a
finer-scoped worker requested while the class's is still cached would need a
second device. Class scope makes the two lifetimes sequential instead. That
confines shared mutable runner state between an intentional-failure case and the
positive cases around it; it is not a claim that the device is restored, since a
notification delivered later can still name it.

What a notice still cannot do is decide a run. The trigger is about the device
and stays on its own axis: **a decided run result neither causes nor vetoes a
device-health action.** A run that failed for its own reasons can leave a healthy
card, and a run that succeeded can sit on a card that faulted underneath it —
both were measured here. Result, health and resource retirement stay three
separate decisions with three separate inputs, which is what the design has said
since node A and what this channel must not quietly merge.

Two limits of the generation fence, stated because neither is fixable from inside
this channel. It skips notices **already in the ring** at the reset, so a fault
caused before the reset but *delivered* after it still reads as the new
generation's — the notice carries no timestamp, so the two are indistinguishable.
And the stream identities it retires are held with finite capacity, so a
sufficiently long generation reports attribution as undecided rather than
claiming a notice is not its own.

### Remaining scope

Completion proof and stream-wide semantic observation have separate owners.
The device-fault notification channel continues to refuse future admission on a
matched notice; it is not a substitute for explicit stream observation or a
run-specific error identity. Unknown physical completion retains its backing
and wait references. A5 resident status qualification, isolated attribution of
later stream faults, and capture/replay lifetime ownership remain separate work.

`poll_execution` establishes physical last use from own boundaries. It does not
cache semantic success from event or nonblocking-query success. Explicit
wait/result can therefore surface an error even after a completed poll.

### Reading a completed run while its successor executes

The `tests/st/run_retention` fixture keeps a completed predecessor's result
available while its successor runs on the same AICPU and AICore streams.
A single AIV task signals that the successor has started and waits for the
Host to release it. The probe checks that the successor's fence is Pending.
In the direct-read case it reads the predecessor's record, checks Pending
again, then releases the successor. In the control it releases the successor,
synchronizes both streams and checks for Complete. Both cases also verify
that the predecessor's record yields a successful outcome. A device-side
timeout fails the test if the Host cannot release the task.

The earlier workload-based fixture produced these measurements on A2/A3:

| Arm | Successor's boundary, before → after the read | Successor's drain afterwards |
| --- | --------------------------------------------- | ---------------------------- |
| read the published record directly | Pending → **Pending** | 476 µs |
| `sync_stream_pair` first (the fallback shapes' path) | Pending → **Complete** | 17 µs |

The record read took 11–13 µs across both runtimes and the successor sizes
tested. Synchronizing with a successor in flight took 283–429 µs. On
`host_build_graph` it took 3.6× as long as the entire direct-read drain
(about 77 µs).

The rule combining the two channels into one outcome is
`decide_run_execution` (`host/run_outcome_decision.h`), which is pure and covered
without a device. The historical record-authority path used it for normal
success. The measurements above describe that fixture; they do not measure the
current completion/stream-observation separation.

## Ownership: the run owns the facts, the runner owns the handles

| Thing | Owner | Released by |
| ----- | ----- | ----------- |
| Stream handles | `RunStreamPair` (a2a3) / the persistent pair (a5) | `finalize()` |
| Boundary event handles | `RunCompletionFence`, one per pipeline slot | `finalize_common_impl` |
| Submitted / recorded / complete **facts** | the fence's *arming*, keyed on `NativeRunIdentity` | the run, at `retire` |

The events are runner-owned per pipeline slot rather than created per run.
`aclrtCreateEventExWithFlag` produces an event that re-records without an
`aclrtResetEvent`, so one pair can serve every run a slot hosts; creating and
destroying a pair per run would add four device calls to every dispatch and buy
nothing. This is the same arrangement as the slot's `SlotPersistentArgs` device
blocks and its retained Graph image block.

What keeps that safe is that the *facts* are not slot-scoped. Every read and
mutation on the fence carries the run's `NativeRunIdentity`, so a poller holding
a stale identity and a later run reusing the slot both fail the check rather
than observing a boundary that is not theirs. `arm` drops the previous run's
facts and keeps the handles.

Events are created during the launch arming prologue, ahead of the first
device-visible submission. A creation failure therefore costs the run nothing:
it has submitted nothing and rolls back.

## API and timeout choices

| Operation | Call | Why this one |
| --------- | ---- | ------------ |
| create | `aclrtCreateEventExWithFlag(ACL_EVENT_SYNC)` | `Ex` events re-record without a reset, which is what makes per-slot reuse possible. `ACL_EVENT_SYNC` is completion-only — these boundaries are never read for a timestamp. |
| record | `aclrtRecordEvent` | |
| query | `aclrtQueryEventStatus` | Reports not-ready as a *status*, so a pending boundary is never confused with a failed query. |
| wait | `aclrtSynchronizeEventWithTimeout` | Bounded, at `timeout_config_.stream_sync_timeout_ms` — the same budget the whole-stream wait it replaces used, so existing timeout configuration keeps its meaning. Its timeout sentinel is `ACL_ERROR_RT_EVENT_SYNC_TIMEOUT` (507047) where the stream form returned `ACL_ERROR_RT_STREAM_SYNC_TIMEOUT` (507046). |
| destroy | `aclrtDestroyEvent` | |

`aclrtQueryEventWaitStatus` is not used: the question asked here is whether the
recorded boundary has been reached, which is the *recorded* status.

The events are created with `ACL_EVENT_SYNC`, the completion-only flag: a fence
boundary is never read for a timestamp, so it carries none of the timeline cost
a readable `ACL_EVENT_TIME_LINE` event would.

## Submitted work with no boundary

A record can fail *after* its kernel is already on the device. The fence keeps
those two facts apart, and reports such a run `Unfenced`: its own events cannot
decide it.

| Per-stream facts | Handling |
| ---------------- | -------- |
| No kernel, no queued wait | Nothing device-visible; resources roll back |
| Kernel submitted, boundary recorded | Query / wait this stream's boundary |
| Kernel submitted, boundary missing | `Unfenced` — retain resources until an independent bounded proof |
| No kernel, but a committed wait exists | Kernel parameters may be reclaimable; the wait's event reference is still live |

For an `Unfenced` run, `poll_run_fence` falls back to querying the streams and
`wait_run_fence` skips the boundary wait and goes straight to the bounded
`sync_stream_pair` — which on that path is the only evidence available, not just
the verdict read. A partial launch is by construction not a run with a successor
queued behind it, so the over-wait a stream carries costs nothing there.

Appending *another* event to an `Unfenced` run would prove nothing — the AICore
kernel may already be waiting on an AICPU kernel whose submission failed, so
nothing after it in that stream will ever run. When the fallback cannot
establish quiescence either, the existing policy takes over unchanged:
`recover_device_or_mark_unusable` marks the context unusable, `can_accept_run()`
then fails admission, and `finalize()` takes its force-reset teardown, which is
the only thing that actually invalidates the device's references. Nothing is
freed on an unproven path and nothing is re-executed.

## The cross-run dependency and its proof

A successor waits on its actual CPU stream for the predecessor's whole-operator
boundary before publication or any shared-state reuse. That boundary already
covers both predecessor kernels. The successor's publication fork then carries
this ordering to its Core stream:

```text
predecessor CPU: kernel -> wait own CoreDone -> record WholeDone
successor CPU:  wait WholeDone -> record proof -> publication -> Fork -> kernel
successor Core:                                               wait Fork -> kernel
```

This applies with the same caller, different callers, and either mixture of
caller and no-caller submissions. It does not rely on a hidden CPU FIFO shared
by the two runs. The proof event immediately follows the queued wait, so the
predecessor can retire without waiting for successor computation. It is a
storage last-use dependency, not a check of the predecessor's semantic result.

1. Reserve a boundary reference before queueing its wait.
2. Queue the wait on the predecessor's already recorded whole boundary.
3. Commit the reference once the wait is attempted, including an API error that
   does not prove refusal. A reservation may be revoked only before submission.
4. Release the reference exactly once, after its own CPU proof event is observed.
   An unproved CPU cross-run wait survives generic predecessor-pair quiescence;
   without actual stream provenance that fallback cannot establish consumption.
   Unknown completion retains the reference and refuses unsafe reuse/release.

A verified device reset can invalidate device references. Terminal quarantine
instead retains backing with unknown use and stops admission. Neither makes an
ordinary event or successful pair sync a cross-run retirement proof.

A reference *is* a count, and there is exactly one way to get a count wrong:
decrement one that is not yours. Every rule below closes one route to that.

- **The token moves, never copies, and a move empties the source.** Two tokens
  naming one reference would each be releasable, and the second release would
  consume some other live wait's count. Move assignment is deleted rather than
  allowed to overwrite — and so silently drop — a live destination token.
- **The token carries the fence and the arming it was minted against, and every
  mutation re-checks both.** The counters are per boundary role, so a token
  offered to the wrong fence, or to the right fence after it re-armed for a
  later run, would otherwise decrement whichever counter happened to share its
  two roles. Both are refused.
- **A fence holding any reservation or committed reference refuses `arm`,
  `record`, `retire` and `release`.** The first three keep it from re-recording
  an event a queued wait still names; `release` is the last place the event
  could be destroyed under one, so it is guarded rather than trusted, and leaves
  handles and counters intact for a caller that has since released.
- **Only a verified reset may drop a count without a per-stream proof, and it
  does so wholesale.** `abandon()` invalidates the generation and its counts
  together. Tokens still held against it then name counters that are gone, and
  `discard_stale_wait_reference` is how their holders drop them. Only the fence
  that minted a token may judge it stale, and it refuses two cases rather than
  one: a token it still recognises is current, so emptying it would leak the
  count it holds; and a token *another* fence minted is not stale here either —
  emptying it would strand the count over there, leaving that fence blocked from
  retiring with no token left to release it. "Not mine" and "no longer live" are
  different questions.
- **`NotStarted` kernels do not imply no reference.** A run whose own kernels
  never launched can still have queued a wait, and that reference has to be
  released rather than assumed away.

## Where this lives

| Piece | File |
| ----- | ---- |
| State machine | `src/common/platform/include/host/run_completion_fence.h` |
| ACL event operations | `make_acl_event_ops()` in `src/common/platform/onboard/host/device_runner_base.cpp` |
| Shared arm / record / poll / wait / retire helpers | `DeviceRunnerBase`, same file |
| Launch-transaction accounting | `LaunchProgressSink` in `src/common/worker/native_run_execution.h` |
| Per-arch wiring | `src/{a2a3,a5}/platform/onboard/host/device_runner.cpp` |
| Tests | `tests/ut/cpp/common/platform/test_run_completion_fence.cpp` |

`LaunchProgressSink` is part of this and not an aside. A submit callback now
submits a kernel *and then* records its boundary, so it has a step that can fail
after the device has already accepted work. Without the sink, that failure's
non-zero return would be read as a failure before any submission and the run
graded `NotStarted` — an already-submitted kernel reported as never launched,
with its resources free to roll back. The callback therefore marks the sink the
instant the submission is accepted, and the transaction grades a later failure
`Partial`.

Simulation records no events: its submit callbacks take the sink and ignore it,
and its grading is unchanged.

## A2/A3 Program TMR arena reuse

The shared runtime arena has one immutable bootstrap recipe (layout and GM heap
address) and a separate device-owned readiness cache line. The first host
initialization publishes both the arena and that recipe. An exact cache hit can
omit the full arena upload even while a predecessor owns an ordered execution
claim. Its successor's WholeOperator dependency, followed by the entry fork,
still excludes all previous device users of the arena.

At AICPU entry, the orchestrator clears and publishes readiness before changing
mutable state. If the prior invocation did not leave a ready arena, it rebuilds
mutable runtime state from the independent recipe on the device before wiring
pointers and resetting the shared-memory rings. The recipe and user heap are not
changed by reconstruction. The completion gate publishes readiness only after
successful runtime retirement and destruction. A failed or interrupted
invocation therefore cannot authorize a later fast reset merely by completing its
physical fence. Host errors continue to revoke cached initialization for future
preparations; an already submitted successor checks device readiness at entry.
Device-wide fault quarantine and SDK result observation remain independent of
this initialization proof. The A5 host publication policy is unchanged.

## A2/A3 Kernel TMR arena reuse

Preparation may retain an initialized image while one predecessor owns another
slot. Launch checks the predecessor owner and identity, then revalidates the
image and generation. If only readiness was revoked, the joined attempt returns
`PTO_RUNTIME_ERR_UNSUPPORTED` without submitting work or refreshing a live arena.
The same prepared run can refresh under an exclusive claim after retirement.
A replaced image or generation remains an error, not a retryable refusal.

## Borrowed TMR eager invocation ownership

Borrowed TMR eager calls use the existing native-run lane, caller ordering and
completion fence. Their launch package carries a 40-byte invocation header,
the device Runtime address and nonzero run epoch, followed by DEVICE Tensor
descriptors and scalar values. The callable occupancy generation is allocated
by the runner's registry and recorded independently by AICPU registration.
ID reuse gets a new generation.

The Host packet is a snapshot of the prepared Runtime image. It survives until
RTS copies the launch package. AICPU checks framing, registered counts and
generation, the run binding and Tensor geometry before materializing argument
storage owned by the executor. Orchestration borrows that storage through the
same completion and teardown path as a program call; cleanup drops the
orchestration view before clearing the storage.

The first descriptor publication still initializes its complete handshake
prefix. Program descriptor and launch-envelope routes retain their behavior;
kernel packets require permitted launch transport and cannot silently fall back
to unvalidated descriptor values. A caller-owned run keeps its bindings through model destruction
under the [resource lifetime contract](native-hbg-prepared-lifetime.md).

### Native terminal publication contract

Native completion distinguishes a published private record, a valid unrequested
record, and invalid producer state. `NotRequested` does not gate normal success;
`InvalidState` converts success to INTERNAL but never replaces a known functional
error. Optional diagnostic payload is not required to report that error. The
actual publisher rejects malformed bindings or records; it does not return an
RTS DMA failure status. A missing required runtime terminal remains an unknown
functional outcome, distinct from missing private detail. Physical retirement
and strong caller-stream observation retain their separate contracts above.
