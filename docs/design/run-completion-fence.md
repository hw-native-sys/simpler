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
recovery callback pins the same result during device readback. While a
publisher may still be active, the callback reads the four-byte verdict
first. Only a committed failure permits the subsequent detail copy.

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
last use and excludes it from the idle cache. The terminal
record covers both the TMR error tail and the optional retirement details,
so the host validates their publication together.

Program execution retains its structured result record. Kernel execution
requests that record when any diagnostic in its own `CallConfig` is enabled;
DFX-off eager and captured Kernel calls have no private record. A zero
result address disables private publication. AICPU binds each invocation
when its entry gate admits the callback group.
Required terminal handoff and signed callback errors remain part of execution
without a private record. Explicit waits check RTS status. For an eager
framework operator the framework owns asynchronous error observation.

Preparation initializes a cold `NativeInvocationResultStorage` once.
Successful Program retirement can return its storage to the idle pool after
all readers and device uses have ended. The next invocation needs no Host
verdict reset or success-record transfer. A failed or unconfirmed invocation
is never recycled as a successful one. Fault evidence and unknown device uses
retain their owners; reusable storage without proved success is initialized
before admission. A failed initialization copy leaves the lease unreadable
and available for checked retry. Diagnostic capture prepares its allocation
before recording.

Each actual device entry clears the verdict, including on replay. The last
callback writes the status, source and optional payload, completes any
required cache writeback, then commits the verdict with a release store and
flushes its cache line where required. Replay adds no host reset task. If a
replay fails before entry its prefix can still describe an earlier execution.
The host therefore reads only the retained evidence history for a recording
at external-use cleanup. The SDK supplies the per-call outcome.

Kernel result allocation failures retain the platform's original status.
Program preserves its existing INTERNAL allocation-failure result and lazy
record allocation. Initialization-copy and checked-free failures retain their
original status in both modes; a failed allocation's nonnull output remains
owned but unusable until checked free succeeds.

Physical retirement and ordinary [Program completion](#program-completion)
need no private-result read. Stream-based observers can request structured detail on an SDK
error. That detail cannot override the SDK error. Only requested result
backing admitted for recording requires the separate replay-evidence read at
external-use cleanup. That read never becomes an eager progress or ordinary
result-observation prerequisite.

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

A direct L2 call with a result handle can return its execution slot before result observation.
Its native carrier, original streams, error attribution and caller buffer
borrows remain live through wait/finalize or owner close. An L2
`RunHandle.done` query can drive physical retirement and cache completion or
a terminal error. The caller still needs a successful wait before consuming
[Program Host outputs](../execution-model.md#program-host-outputs). A later
explicit wait can observe subsequent work queued on shared streams. On
A2/A3 and A5, Program early enqueue leases an exclusive pair through result
observation.

An [eager Kernel operator](native-framework-submission.md#eager-kernel-operators)
returns no handle. Simpler can release its native carrier and buffer borrows
after proving last use and completing cleanup. The framework may observe
asynchronous errors later.

The pipeline grant bounds active executions. Outstanding results can retain
more carriers than that grant. `ChipWorker.unobserved_completed_run_count`
counts completions already recorded by a poll or wait, and
`unobserved_completed_run_high_water` tracks the largest sampled count.

Hierarchical L3 endpoints can publish physical completion separately from
terminal results. A combined terminal publication returns any outstanding
execution credit once. Each member's physical END returns its endpoint lane credit;
whole-run admission returns only after submission is closed and every task/group
member has ended. The child retains the original entry, native carrier and IO
until strong observation and finalization publish DONE or FAILED. TensorMap outputs and task consumption
remain result-terminal, as does public L3 `RunHandle.done`.

Explicit wait requests observation, including when the request precedes task
publication. Eligible installed activations reach the child before it enters a
blocking observer. Before calling the observer, the child also rechecks request
frames so that publication during native preparation or launch can reach the
same admission loop. During cooperative progress the child can continue
receiving frames while the requested run executes. The first observation
of the running front sets its native progress deadline. Later polling and
cleanup use that deadline, so retrying cannot extend the budget. A run
that exhausts the budget keeps its ownership until last use is proved.
Idle or entry-pressure delivery and close also finish retained results.
Physical progress never requires a whole-stream observation simply to admit a
successor. One-resource-set and staged execution use the same child loop.

When a Program runs on the runner's shared bootstrap streams and someone is
waiting for its result, the lane finishes its result observation before
launching the next call onto the idle lane. A successor may still prepare.
Independent streams, caller-owned submissions and already launched successors
keep their normal progress order.

A5 Program Calendar submissions on runner-owned streams attach a fault watch
to each prepared execution. Each registration has independent notice and
readback deadlines, even when observations overlap on a reused slot. A recovery
callback reads device state outside the recovery lock. Until it returns, polling
defers retirement and blocking cleanup waits for that watch. SDK observation
matches both the AICPU and AICore handles used at launch. An AICPU exception
starts a notification deadline only for live watches on that pair. Pending
readbacks on other pairs do not delay the observer. The observer retains its
SDK result and a retired predecessor keeps its own physical completion proof.
Shutdown joins the recovery worker and settles outstanding watches before
releasing the device monitor.

A lane error can reject a result even after the device has written the
output and the run's own SDK observation succeeds. Preserve both the original
observation and the lane error. Finalization still drains and releases the
run. Failed outputs are unspecified. A previously confirmed result stays
cached. Kernel calls have no implicit tensor transfers.

A host wait deadline and the configured RTS stream-synchronization budget are
separate limits; this host protocol does not change either timeout budget.

Hierarchical callers can additionally require [explicit predecessor
success](hierarchical-success-dependencies.md), including outer-runtime cleanup
and output publication, before activating a prepared successor.

## Stream binding

`PreparedExecution::streams` records the actual AICPU/AICore handles at launch,
under the execution claim and before Runtime publication. Publication, kernel
submission, boundary records, completion fallbacks and queued-wait discharge use
that binding. The handles borrow their lifetime from the existing owner: A2/A3's
`RunStreamPair` retains active execution owners and separate references to the
original Core stream for live observers. Stale code can replace the current Core
stream after physical retirement while an old observer keeps its handle alive.
A5 holds the selected pair through the prepared execution's lifetime lease.
Its bootstrap streams remain available for control operations and ordinary
non-joinable Program calls. Kernel execution keeps the context's borrowed
streams. Preparing a successor cannot replace the predecessor's streams.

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

An owned Program context uses bounded recovery unless an isolated mailbox
child can abandon the entire generation. Simpler can stop admission on a failed Kernel worker.
The caller owns recovery of its borrowed context. Simpler never drains or
resets the whole device on that path. The native entry
`simpler_launch_run_on_stream` binds a borrowed caller stream to an already
prepared run. Public `Worker.init(borrowed_context_generation=...)` and
`Worker.submit(..., caller_stream=...)` use this same native path. Caller-owned
Kernel submissions use `simpler_prepare_caller_run` and
`simpler_submit_run_on_stream` over the common preparation and launch machinery,
retaining the original run through all model uses when recorded.
Program has no eager/capture mode selection. The [capture execution contract](native-capture-common-contract.md)
specifies preparation purpose, recording behavior and support limits.

### Program completion

Simpler owns the result of each Program call. On A2/A3 and A5, TMR and HBG
share the same completion checks in `DeviceRunnerBase`. The runner sets
`ACL_STOP_ON_FAILURE` when it creates each owned Program stream and checks
the effective policy. Setup fails if the SDK cannot establish it.
The policy covers the Context, so several slots can report the same device
failure. A slot that observes the error cannot identify the offending kernel
from that code alone.

For a full launch on owned streams, the two completion Events and consumption
of queued waits prove last use. The finalizer reuses that proof after retirement,
or waits on the invocation's Events if the owner is still active. Delivery
requires successful SDK observations, completed transfers and successful cleanup.
The first fatal SDK error remains visible across slots. A gate cancellation
skips user work and checks the cancellation outcomes separately. A partial
launch can still require a bounded stream drain when its boundaries are missing.

Each uniquely indexed AICPU callback contributes its actual return status to
the invocation completion object. The final callback returns the selected error
to CANN, including an error contributed by an earlier callback. Missing runtime
termination and failed terminal publication also produce a nonzero ABI return.
The Host does not need a success sequence, a verdict reset, or a per-run result
copy to observe these failures. An error written only to diagnostic storage
without reaching the required ABI return or an SDK boundary is outside this
error propagation contract.

A signed device diagnostic can have the same integer value as a Host control
status. Event-completed Program returns the SDK observation error, rather than
interpreting that diagnostic as a wait or admission decision. Committed device
code and source remain diagnostic detail. A participant returning `-1008` or
`-1006` cannot request a Host retry or resubmission. Only the Host can report an
incomplete wait, park a preparation for resources or cancel an execution gate.

The local mailbox finalizes a completed call inside native progress before
refilling the lane. The result includes the capacity after release. Python
verifies the entry identity and publishes the terminal result without a second
native wait. After native completion and confirmed CCU retirement, the child
publishes ENDED before Host bookkeeping and any completion hook. ENDED returns
execution credit; the mailbox entry remains owned until terminal publication.
Only final success releases success-dependent work.

The existing AICPU completion Event follows the core join and required output
transfers. It also supplies the successor's whole-operator dependency. There is
no separate status-copy handoff. RTS receives the ordinary Host launch arguments.
For Event-completed Program execution, a pending recorded-status query returns
immediately. The completion owner consumes a ready boundary with a bounded SDK
synchronization on that same Event before caching completion. External boundary
queries and cross-run wait-consumption proofs do not repeat that operation.
A successful bounded wait already consumes the Event. A distinct caller tail
retains its own checked observation. This retires SDK task resources,
including launch-argument staging; it neither records another Event nor waits
for later work on the Stream. SDK errors from this operation remain execution
failures. Kernel observation does not add this Program retirement operation.
A live fault probe may read the retained device verdict and accepts only a
committed failure. Diagnostics cannot overwrite the original SDK error. Unknown
last use keeps its resources alive. Gate control transfers retain their own
completion checks. A confirmed full execution needs no second synchronization
of the execution streams.

### Isolated Program worker recovery

The first SDK device task abort (107022), AICore timeout or exception
(507014/507015), or AICPU timeout or exception (507017/507018) stops admission
across slots. The runner records the SDK status before combining proof
results, including a query of the predecessor after enqueue and a query
of a successor's wait-consumption Event. A later successful query or a
different error cannot replace that first fatal status. The same rule
applies to a direct Host input copy before preparation rolls back and to
each direct output copy before the runtime combines errors. A stream
query or wait records the SDK failure before further polling or diagnostic
reads. A failed launch records it before gate cancellation, which still
attempts to release both waiters. Host wait deadlines
and signed runtime failures do not qualify for this shortcut. A local L3
root with a single chip child can retire the child by process exit when
the native runner confirms a fatal Program error and the child owns the
affected resources. Direct MPI, device groups, cross-run
collectors, shared communication, exported or delegated resources, and live
or unresolved Host mappings require coordinated cleanup.

When a child cannot confirm execution, other admitted waiters can wake
without a last-use fence. For local L3 communication windows the parent
records the outstanding owner before it returns the failure. A window can
still be in use on another rank, so the parent withholds the release RPC.
This covers both a release queued by scope exit and a retained window.
After every child has been reaped the parent retires ordinary Host staging
and parent references. Repeated close still reports the unconfirmed window.
Any attempt to map a buffer on the device, including a failed MAP request,
requires coordinated mapping cleanup.

The child writes the error to the original entry and commits a fatal teardown
report with zero Reset calls. It then publishes the entry index and exits
without native finalize. The parent stops dispatch and delivers all committed
results with matching entry identities before it fails the remaining waiters.
This order is independent of which slot it polls first. The marker
cannot certify physical completion or authorize reuse of the abandoned slots.
The parent keeps staging buffers alive through child reap and removes the
mailbox during `Worker.close()`.

The application closes the old Worker, constructs a new one, registers the
programs again and verifies a known result before restoring service. Failed
submissions are never automatically replayed. Direct L2 retains its explicit
owner cleanup because exiting would terminate the application.

### Program stream ownership across refill

For a joinable Program invocation with no caller stream, A2/A3 and A5 lease
an exclusive AICPU/AICore pair at launch. A physical END releases the execution
slot but the retained call keeps its streams until result observation and cleanup.
While N+1 is running, the runner can confirm N's result from N's retained
completion proof and retained SDK status without waiting for N+1 to finish.
The successor's AICPU stream waits for the predecessor's whole-operator
event. The CPU-to-Core fork propagates
that ordering to the successor's AICore stream. Both kernels stay ordered.

Pairs are created lazily, then reused. Their high-water mark follows outstanding
stream-owning calls, not physical slot identities or total invocations. The L3
retained-entry capacity already bounds live carriers; direct clients retaining
unobserved results may keep more pairs, just as they retain result backing.
Code publication marks the pooled Core streams stale. Recovery, checked
destruction and reset abandonment cover every owned pair. Kernel, caller-stream and ordinary
non-joinable paths retain their existing stream contract. A device-wide fault
can still affect every outstanding run.

### Program Host output transfers

On A2/A3 and A5, the invocation direction selects the `HOST/H2D` outputs.
With pinned staging, the AICPU stream waits for its own AICore
completion and queues asynchronous D2H into pinned Host storage before
recording its completion event. The event covers the last device read of
the output and the last DMA write to the pinned destination. The transfer
only applies to staged outputs. `HOST/NONE` and `MAP` use their backing
directly and have no implicit D2H.

```text
AICore      kernel -> record CoreDone
AICPU       kernel -> wait CoreDone -> [timing D2H] -> output D2H -> record CpuDone
Host        prove physical completion -> copy to borrowed outputs -> return slot
```

The runner reuses pinned transfer storage per execution slot. This keeps
DMA independent of the caller's choice of Host allocator. Before submission
the runner reserves space for the outputs using the device staging alignment.
Adjacent slices share a DMA transfer even when the binder placed them in a
different order. Retirement copies only the tensor bytes to the caller in
argument order.

A5 Program runs on runner-owned streams also place the enabled
[device timing](../dfx/device-phases.md) image after the tensor slices in
this allocation. The AICPU stream queues the image before any tensor D2H
and before its completion event. Retirement reads the completed image
before releasing the slot. With no output tensors, the same boundary still
covers the timing transfer. With timing disabled, no image space or DMA is
required.

If the SDK rejects the timing copy, the kernels have already been
submitted and `CpuDone` has not been recorded. This is a partial launch
even when timing is the only transfer. Launch and run finalization report
the original SDK error. No staged output is delivered. The runner retains
the in-flight resources through recovery and refuses further preparation,
including after the failed run is finalized.

A bounded drain can succeed while the A5 context still reports errors on
later submissions. Close the failed Worker and let its owning runner
perform device recovery before initializing a fresh Worker. If reset cannot
be confirmed, the old resources stay quarantined. Never retry the partial
launch as though its kernels had not run.

A growing buffer can fit the pinned memory budget on its own even when the
old and new buffers cannot coexist. A cached output can also leave too little
space for a later run's execution gate, URMA drain report or launch metadata.
If one of these required allocations or the output reservation runs out of
pinned memory, the runner reclaims idle transfer buffers and unused pinned
Calendar snapshots. A snapshot remains leased from reservation through
readback and training, including any unconfirmed stream drain. The runner
can reclaim a snapshot left idle by a failed device allocation. An input
checkout or outstanding DMA reference also protects its buffer. If the
runner freed storage, it retries only the failed allocation, once. It never
repeats preparation, queue acquisition or stream submission to recover memory.

A required allocation that still fails stops preparation. For an output
reservation that still lacks space, the runner selects direct D2H before
submission. It waits for physical completion, then copies each output
synchronously from the bound device slice before releasing the bindings.
A transfer error fails the result. Direct copies continue through the
remaining outputs and report the first copy error. The runner checks each
copy for a fatal SDK error independently, even if an earlier copy already
failed. An enqueue error never switches a run that has already started
to direct D2H.

Polling, blocking progress and direct finalization share this retirement
step. When the execution gate reports cancellation, the producer skipped
the computation. The runner waits for any queued DMA and releases staging
without copying stale data into the caller's buffers. This does not promise
unchanged outputs for other failures.

The caller's output remains borrowed through finalization, even when the
copy has completed. A timeout or partial launch without last-use proof
leaves the affected storage live. A completion event alone cannot establish
a successful result.

## Borrowed caller ordering

The caller orders its own device input writes before the native launch and may
queue device consumers immediately after that launch returns successfully.
`simpler_launch_run_on_stream(ctx, run, caller, predecessor)` uses the existing
prepare/launch/poll/wait/finalize transaction; `predecessor` is null for ordinary
launch, or names the same joined-launch predecessor as `simpler_launch_run_joined`.
The caller must serialize submissions and keep its stream, external buffers and
native run storage alive through explicit wait or close. Launch returns an
enqueue result; wait/finalize report the native drain outcome, with the status
scope described below.

Keep the borrowed context and stream alive through cleanup. Native
finalization or `Worker.close()` releases Simpler's Host resources and can
report bookkeeping or cleanup failures even after a successful SDK wait.
`Worker.close()` owns accepted handles, including dropped or unwaited handles.

```text
caller/AICPU: prior work -> metadata/descriptor H2D -> record Fork -> kernel -> wait CoreDone -> [output D2H] -> record CpuDone -> record Tail -> later work
AICore:                                            wait Fork -> kernel -> record CoreDone
```

The caller stream executes the AICPU kernel. That kernel can wait for
AICore's handshake, so `Fork` must precede it to avoid deadlock.
`CpuDone` follows both the AICPU kernel and the wait for `CoreDone`. Caller
ordering requires this whole-operator join even without cross-run early enqueue.
The caller can queue dependent work immediately. An AICPU error occurs on
the caller stream itself. The wait for `CoreDone` orders access to AICore
outputs but carries no general guarantee of forwarding a stream-local error.

### Who checks the streams

| Submission | Completion and error observation |
| ---------- | -------------------------------- |
| Program on owned streams using STOP and per-run Events (A2/A3 and A5) | Simpler checks both Events and preserves the first SDK failure. Normal completion needs no result-record read or stream-wide synchronization. |
| Owned L2 Program with a caller stream on A2/A3 or A5 | Simpler retains the original bound-pair observation and preserves the first SDK failure. It neither resets the caller's failure policy nor adds a result-record read or second stream observation. |
| Program on a backend with stream-only observation | Simpler checks the original bound pair during explicit observation or finalization. |
| Explicit Kernel result | Simpler checks the original bound pair on explicit observation or finalization. |
| Eager Kernel operator | Simpler retires the call using its own boundaries and cleanup proofs. The framework observes errors at its synchronization points. |
| Captured Kernel | The model owner observes replay. Model destruction and last use govern release of the original run. |

`Worker.enqueue_kernel` requires a borrowed eager caller reporting
`ACL_STOP_ON_FAILURE`, DEVICE/NONE tensors and no diagnostics. Simpler checks
the policy without modifying it. CANN's
[STOP contract](https://www.hiascend.com/doc_center/source/zh/canncommercial/900/programug/acldevg/runtime_doc_dev_0017.html)
applies to all streams in the same context, including the internal AICore
stream on A3. The native launch checks eligibility
on the actual caller before submitting work. After physical completion,
execution retirement and release of bindings, `simpler_transfer_completed_kernel_run`
can release the carrier. Drain and close retry an intact transfer without
observing either execution stream again. A failed completion check keeps
the original run live for another attempt at proving last use. If a partial
launch failed to record its boundaries, recovery can still require a first
drain. Once both execution boundaries complete, a missing caller tail
requires only a caller drain.

A3 tests of internal AICore exceptions, scheduler failures and execution
timeouts surfaced through the framework's Event or caller stream under STOP.
The framework must also handle host queue errors; an Event can complete even
when a queued callback was rejected before launch. These observations do not
prove that every possible error is detectable by an Event alone.

An all-CONTINUE context allowed an internal AICore exception without stopping
an independent stream; the caller waiting on the failed operation timed out.
The eager operator entry rejects CONTINUE before launch. Applications that
need Simpler to check the bound pair select `Worker.submit(...).wait()` or an
explicit queued ticket. Numerical anomalies such as floating-point infinity
can complete successfully at the SDK level; checking them belongs to the
application's numerical validation, with either completion contract.

### Physical retirement and explicit results

Ordinary physical progress and slot refill use the run's own boundaries and
queued-wait-consumption proofs. They can finish copying Program outputs to
borrowed Host ranges without a private-result read or whole-stream synchronization.
The internal `wait_run_completion` follows the same rule. For Event-completed
Program calls, these operations check and retain SDK status at the original
boundaries. Physical completion alone does not deliver the semantic result;
output handling and cleanup must also succeed. Kernel physical progress leaves
asynchronous error observation with its existing owner. Blocking admission may
need to observe an older completed call to release retained resources.
Under the stream-based contract, explicit wait/finalize checks the original bound streams once and caches
the result for TMR and HBG, including A5 resident HBG. Later work on either
stream can affect latency or the returned RTS error. The result cannot
isolate a fault to one invocation. Explicit Kernel success requires no
private-result D2H. An owned L2 Program with a caller stream retains this
primary stream-based observation. Its AICPU callbacks use the same nonzero
error return contract as a Program on owned streams.

`RunCallerOrder` owns two reusable events when the caller runs the AICPU kernel.
It allocates `Fork` and `Tail` lazily per occupied slot. There is no caller-to-CPU Start edge and no
CPU-to-caller self wait. Poll queries `Tail`, and drain proves that tail consumed
before retirement. The helper still supports a distinct caller, whose queued
exit wait holds the AICPU boundary reference until its tail completes. No caller
stream is owned, destroyed, reset or assigned a new failure policy by this helper.

Ordinary non-joinable Program launch without a caller retains the shared pair. A
publication or an earlier cross-run dependency uses the same CPU-to-Core fork;
a cached descriptor with no caller and no preceding dependency queues neither
a copy nor a fork.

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
capture is refused before changing caller or claim state. RTS carries the Runtime
descriptor in the AICPU launch packet. When the launch includes prerequisite
copies, the entry fork also orders the AICore reader after those copies. The
slot retains any pinned publication source through run retirement. A copy
attempt marks Partial before entering RTS, so enqueue failure cannot acquire
a no-submission receipt.
The two kernel boundaries consume an ordinary publication fork; unproven partial
work requires bounded private-stream discharge or quarantine. Bulk HBG arena
publication and DFX writes retain their own synchronization. Worker eager
uses the shared native lane. Native completion events and their caller
references remain distinct from a captured-graph lifetime contract.

### Graph resource release

A successful caller-owned submission returns its slot immediately. A graph
ticket keeps the original run and its buffers across replays. Release
requires the model destroy notice and the end of all in-flight uses.
`finish_caller_submission` synchronizes the caller stream for a fully
submitted run and drains both bound streams for a partial launch. Failure
keeps the resources for recovery. The eager operator transfer cannot
consume a [model-owned run](native-capture-common-contract.md).

### Direct L2 admission and lifetime

A direct L2 Python `Worker` owns the native `_ChipWorker` itself. Its callable
handles, argument imports, source uses and close journal belong to `Worker`;
there is no intervening public Python `ChipWorker` registry or lifecycle lock.
The public compatibility `ChipWorker` is the only route that retains its own
wrapper lifecycle; the forked chip-child path holds the native binding directly,
as direct L2 does. Every route initializes the native runtime through the same
internal binary-path/logging adapter and executes through the existing native
run lane. `Worker`'s operation lease and owner-thread close checks remain the
direct L2 lifecycle authority.

On A2/A3 and A5, direct L2 uses the same resource checks for owned and
borrowed contexts. The native lane reads the current admissible capacity
before assigning a slot. Both Program and Kernel runs may join a predecessor
when the runtime supports it, the two runs retain the necessary storage,
and the streams and diagnostic resources are available. The predecessor's
whole-operator event orders the new run on the device. A borrowed eager
Kernel with DEVICE/NONE operands and no diagnostics can use external
application storage guaranteed by the caller. Known storage still takes
native loans. Communication spans require complete, current domain coverage.

The direct `ChipWorker::submit_chip_run` / internal `_submit_chip_run_direct`
entry accepts an optional caller stream. Both routes attempt an ordered
launch as soon as the run is ready. With a caller stream, the lane validates
the stream before admission and must enqueue the work before returning.
For consecutive device-only Kernel calls without diagnostics, the lane can
poll a predecessor for space. If ordered launch is unavailable, it rolls back
the unlaunched attempt and reports `RunPreparationRefused` only on proven
release. A caller may then wait explicitly. Repeating Host orchestration
requires care if it has side effects. Program, HOST controls and diagnostic
transitions can drain the predecessor. Without a caller stream, a prepared
successor can wait in the lane until it becomes eligible.

The stream is recorded on that run, including a declined join's ordinary-launch
fallback. Poll/wait/finalize and argument borrows remain the lane's existing
lifecycle. Caller ordering covers device work. Callers must wait for a
successful result before reading Program Host outputs. The public `Worker.submit` exposes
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
For an owned Program, a confirmed reset followed by successful shutdown and
device unbinding retires the old generation. Once the context has no remaining
owners, a new Worker can claim the same device in that process. This terminal
close never permits reinitializing the old context. The isolated child exit
path still relies on process retirement, and borrowed contexts never reset.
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
A parked resource wait keeps the live plan and its borrows for retry.
Refusing an unlaunched Kernel attempt aborts its waiting plan first.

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
same region. The committed verdict validates the record. The context can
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
and destroy still rely on the caller contract. Adapters must explicitly select
v2; an integration-branch binary expecting a different signature under the old
symbol cannot be loaded as if it were compatible.

Program prewarm records a fatal SDK error at submission or synchronization.
If the registration was submitted and its completion is unknown, the runner
also closes admission. It withdraws the unpublished ID and retains the
uploaded image through confirmed reset. A second registration or an attempt
to unload on the stopped stream could otherwise race a live AICPU reader.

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
AICPU with Core join: kernel(N) -> wait core_done(N) -> [outputs] -> record cpu_done(N)
```

Stream order prevents each event from completing before the kernel ahead of
it exits. Caller exit ordering requires the Core join. With this join in the
queue, `cpu_done` covers both kernels and all queued transfers. This same
boundary also orders a successor's reuse of shared storage.
Device completion still requires **both** final boundaries.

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

## SDK error observation

Program-owned streams use STOP. An execution error must reach the SDK through
the actual AICPU callback return, including an error from an earlier callback,
a missing runtime terminal, or a failed terminal publication. The final callback
aggregates these failures before returning. Writing a diagnostic record alone
does not satisfy this contract.

The original completion boundaries carry the SDK observation for owned Program
execution. Success requires both boundaries, no recorded SDK failure, and
successful output handling. It adds no success-sequence check, status reset,
result-record transfer, or second stream synchronization. A timeout is a failed
observation, never permission to free resources still in use.

An explicit caller stream retains its original bound-stream-pair observation;
Simpler does not change the caller's failure policy. [Eager framework
operators](#who-checks-the-streams) leave error observation to the framework.
Error propagation must be qualified with the actual stream policy and callback
ABI on each supported runtime. Tests that abort the Context do not establish
propagation for every possible error that leaves the Context alive.

For explicit Kernel results, wait and finalize share the observation of the
bound stream pair. Normal success needs no private-result read, including
for resident HBG. An RTS error can trigger a read of the retained diagnostic
record. HBG uses that record's signed scalar because a successor may have
reset the shared scheduler header. Diagnostic codes and failed diagnostic
transfers cannot override the stream observer's verdict. Qualifying RTS
error propagation for A5 resident execution requires hardware evidence.

Physical retirement is separate: poll queries own completion and actual wait
consumption, and the internal `simpler_wait_run_completion` blocks on those
same events under the existing timeout when admission needs physical capacity.
On A2/A3 the blocking observer then waits up to the configured stream timeout
to retire the named stream-pair owner. A lock timeout retains the execution for
a later attempt. Its stream lease and slot remain held through diagnostics.
The active execution retains its own proof of stream-owner retirement so a
later poll can resume cleanup even after a joined run retires on the pair.
Neither operation invokes the whole-stream observer or consumes its result.
An incomplete completion query in `simpler_poll_run` returns pending without
waiting for device work. For a ready Program Event, SDK task retirement uses
the configured synchronization budget at that same boundary. When the run
is ready, the polling thread can also perform the Host copy, including
synchronous D2H if pinned storage ran out. Use `simpler_query_run_completion` to check
the completion boundary without retiring the run.
An event/observer error without independent stop proof retains unknown debt.

A call with an explicit result keeps its opaque carrier and original stream
handles through observation. Execution scratch and tensor staging remain protected through
their last device, transfer and diagnostic uses. Once retirement has finished
the Host copy, collecting a result does not require its original device
output staging. The next call obtains backing through the same workspace
allocator and budget. Ordinary finalized carriers and idle result allocations
remain reusable.

For diagnostics, `ChipWorker.runtime_buffer_addr(run)` reads the carrier of that
native run under the worker lock. A submitted `ChipRun` queries its own native
handle under the lane lock. The address follows the call through slot reuse
and physical completion. An empty, foreign, busy, isolated or finalized handle
returns zero. A snapshot holds no lease, so a reader must keep the run from
being finalized while dereferencing its address.

For direct L2 calls, `RunHandle.done` reports own execution completion or an
already cached terminal failure. A known true value stays true while a later
explicit observer waits, so it does not promise an immediately nonblocking
`wait`. A true value alone does not authorize reading Program outputs or
reclaiming storage after a failed or abandoned Host future.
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
and enters native finalization. Failed cleanup retains its native ownership.
Physical END returns execution credit. When native progress finalizes a
Program call, mailbox success carries the verified result. Other paths use
`ChipRun._raise_if_failed()` to retrieve errors or finish deferred
observation before terminal publication.
Borrowed streams remain live through their last execution and cleanup uses.

For in-process recovery, exceptional close keeps unknown owners until the owned Program reset and all
post-reset probes confirm generation end. Collector writers and host readers are
joined before reset without a new final device-queue drain; already handed host
entries can finish their copy/publication tails while joining. Failed confirmation
keeps the context and backing. When a fatal error is delivered without a
physical completion proof, the Host trace closes the call once and the
runner retains its device ownership. Confirmed reset releases the abandoned
run's preparation lease. Independent owners still prevent context destruction.
The owner can retry close, but old calls cannot reenter the runtime. Close
abandons unresolved carrier bytes and code without reentering their C++
destructors or issuing per-resource calls on reset-invalid handles. Its
zero return reports environment teardown. Retained handles preserve their
original error. Borrowed execution never resets.

The driver exception callback is device-scoped. For an AICore failure the
[A2/A3 SDMA owner](../comm-domain.md#sdma-workspace-and-peer-access) can use a new
AICPU fault notice to time its single reset within the existing drain budget.
The notice carries no run identity. It cannot settle a run, replace the first
error or authorize release. This wait occurs only on fatal owner close.
An isolated child still exits without resetting the device.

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

The notice must name this device in the logical ID space and a stream ID
captured at a run boundary. Each exclusive pool entry keeps both IDs across
lease returns and reuse. Successful stream destruction transfers its ID to
the 32-entry history shared with streams outside the exclusive pool. History
overflow or an unreadable ID leaves unmatched notices undecided. A match to a
live stream still refuses admission. A confirmed reset clears both sets.

That is **membership, not provenance.** It does not identify the submission that
faulted — the shared A5 `stream_aicpu_` can also carry binary load, AICPU init
and callable registration — and it carries no time, so a late or recycled
identity can refuse work the device would have served. That availability cost is
the deliberate trade: a notice carries no run identity and can arrive late (16 s
is the longest lag measured, not a bound the SDK promises), so no rule over this
channel can distinguish a fault that impaired a run from one that did not.

Two consequences follow from membership-not-provenance, and both are accepted
rather than worked around:

- **A control-plane failure the host already reported synchronously can still
  refuse later admission.** On a5 the registration, binary-load and AICPU-init
  submissions ride `stream_aicpu_`, which can also carry non-joinable runs, so a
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
A generation with more retired or non-exclusive IDs than the history can hold
reports unmatched notices as undecided. Retaining additional exclusive pairs
alone never exhausts that history.

### Remaining scope

Completion proof and explicit stream observation have separate owners.
The device-fault notification channel continues to refuse future admission on a
matched notice; it is not a substitute for explicit stream observation or a
run-specific error identity. Unknown physical completion retains its backing
and wait references. Isolated attribution of later stream faults and
capture/replay lifetime ownership remain separate requirements.

`poll_execution` establishes physical last use from own boundaries. A previously
recorded fatal SDK error still takes precedence over a later successful query.
Explicit caller-stream results retain their primary stream observation even
after a completed poll.

### Retaining diagnostics while a successor executes

The `tests/st/run_retention` fixture keeps a completed predecessor's result
available while its successor runs on the same AICPU and AICore streams.
A single AIV task signals that the successor has started and waits for the
Host to release it. The probe checks that the successor's fence is Pending.
In the diagnostic-read case it reads the predecessor's record, checks Pending
again, then releases the successor. In the control it releases the successor,
synchronizes both streams and checks for Complete. Both cases also verify
that the predecessor's record yields a successful outcome. A device-side
timeout fails the test if the Host cannot release the task.

This fixture checks record ownership and the difference between observing a
single invocation and draining streams that already contain a successor. It
does not require a normal Program result-record read. Owned Program success
uses the existing completion boundaries and preserves any recorded SDK failure.

## Ownership: the run owns the facts, the runner owns the handles

| Thing | Owner | Released by |
| ----- | ----- | ----------- |
| Program stream handles | Runner-owned pairs, leased per joinable call | `finalize()` |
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
| query | `aclrtQueryEventStatus` | Reports not-ready as a *status*, so a pending boundary is never confused with a failed query. Event-completed Program execution consumes a ready boundary with `aclrtSynchronizeEventWithTimeout` before caching completion; pending work is not waited on. |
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

Appending another event cannot resolve a kernel waiting for a peer whose
submission failed. When the fallback cannot prove quiescence, the runner
stops admission and retains resources. An [isolated Program child](#isolated-program-worker-recovery)
can exit on a confirmed fatal SDK error. In-process recovery of an owned
context can require a force reset to invalidate device references. Recovery
of a borrowed context belongs to the caller. No path replays the failed run.

## The cross-run dependency and its proof

A successor waits on its actual CPU stream for the predecessor's whole-operator
boundary before publication or any shared-state reuse. That boundary already
covers both predecessor kernels and any queued Program output D2H. The
successor's publication fork carries this ordering to its Core stream.

```text
predecessor CPU: kernel -> wait own CoreDone -> [outputs] -> record CpuDone
successor CPU:   wait CpuDone -> record proof -> shared publication -> Fork -> kernel
successor Core:                                                      wait Fork -> kernel
```

The diagram shows a joinable Program using the original whole-operator AICPU
Event for both completion and successor ordering. The successor waits for all
shared uses, including timing and output transfers. Parameter submission uses
the existing RTS Host-argument path; there is no private device packet upload,
warm status reset, or result-record copy.

The runner exposes the boundary only after recording it successfully. A failed
enqueue leaves a partial launch. Host polling, error detection, observation and
resource retirement still require the original completion proofs.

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
   If the successor retires first it checks this event itself. Its descriptor
   can then be reused while the predecessor still awaits host retirement.
   An unproved CPU cross-run wait survives generic predecessor-pair quiescence;
   without actual stream provenance that fallback cannot establish consumption.
   Unknown completion retains the reference and refuses unsafe reuse/release.

A verified device reset can invalidate device references. Terminal quarantine
instead retains backing with unknown use and stops admission. Neither makes an
ordinary event or successful pair sync a cross-run retirement proof.

The fence records whether its AICPU event covers both kernels under the same
lock as the event record. Rearming clears that fact. A slot number, dispatch
ID or lease generation can repeat and cannot prove that the wait was queued.

Each final boundary owns its wait counters. A move-only wait reference
retains these counters until the wait is discharged. Recording over the
event, rearming the fence, retiring it or releasing its events requires that
all affected references have been discharged. A wait can exist even if the
successor never submitted its own kernels.

After a verified reset, `abandon()` detaches the old counters. A stale token
still holds those counters, so it cannot decrement the counters of a new
event even with identical launch metadata. Only the original fence may
discard the detached reference. It refuses to discard a live reference.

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

## TMR arena lifetime

A2/A3 and A5 use the same lifecycle for Program and Kernel. Worker ring
capacities determine the layout. Each binding names three device allocations,
the GM heap, the shared-memory rings and the runtime arena. The arena holds
the orchestrator, scheduler, pools and completion mailbox. The run retains
the addresses it uses through the last execution or model reference.

Worker initialization creates the first instance. A retained recording can
require an independent set of addresses while another instance is still in
use. Before exposing any new set, the platform sends its three addresses and
layout as RTS arguments to `simpler_aicpu_init_instance` on the worker's
control stream. The AICPU constructs the runtime, connects its internal
pointers and initializes the shared memory. The platform waits for construction
to finish. Failed construction cannot publish an instance. Unconfirmed
completion makes the context unusable.

An ordered successor can prepare while the predecessor still executes.
Its device entry waits for the predecessor's whole-operator boundary.
Only then can reset discard any remaining queue entries and mailbox messages,
reset the ring and dependency state and bind the current operation. This also
covers speculative dispatch entries left over after normal task completion.
The reset preserves the instance addresses and the user heap. Both initial
execution and graph replay use this same entry.

The boundary establishes that previous users have exited. Error reporting
and device health remain independent. A recoverable failure can leave work
queued, so reset releases pending cells without dereferencing their task
pointers. Fatal faults and uncertain retirement remain subject to the context
recovery and quarantine rules. A reset never authorizes reuse on its own.

## Borrowed TMR eager invocation ownership

Borrowed TMR eager calls use the existing native-run lane, caller ordering and
completion fence. Their launch package carries the common header, the
Runtime descriptor, DEVICE Tensor descriptors and scalar values. The callable occupancy generation is allocated
by the runner's registry and recorded independently by AICPU registration.
ID reuse gets a new generation.

The Host packet contains the run descriptor and arguments. It survives until
RTS copies the launch package. AICPU checks framing, registered counts and
generation, payload bounds and Tensor geometry before materializing argument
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
