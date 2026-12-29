# Native framework submission

This document covers GIL-free direct L2 native submission ([issue #2774](https://github.com/hw-native-sys/simpler/issues/2774)).

## Background and goals

With the Torch NPU host task queue enabled, the caller enqueues work and a queue thread issues native device operations. A bridge that calls Python `Worker.submit()` from that thread needs the GIL:

```text
Python caller -> C++ enqueue -> queue thread acquires GIL
                            -> Python Worker.submit() -> native execution
```

If the caller holds the GIL while waiting for the queue to drain, the queue callback cannot proceed. Wrapping a Python closure in C++ does not remove this dependency. Draining before every call defeats asynchronous enqueueing.

Design inputs:

- [Issue #2774](https://github.com/hw-native-sys/simpler/issues/2774): problem and delivery scope.
- [Consumer requirements](https://github.com/hw-native-sys/simpler/issues/2774#issuecomment-6653614631): ticket management and safe retirement after failure.
- [Architecture requirements](https://github.com/hw-native-sys/simpler/pull/2776#issuecomment-6654551103) and [clarification](https://github.com/hw-native-sys/simpler/pull/2776#issuecomment-6655744756): one native execution path, a same-build interface and a real framework consumer.
- [Run completion contract](run-completion-fence.md): execution, result observation, lifetime and cleanup responsibilities.

| Key | Goal | Observable acceptance |
| --- | ---- | --------------------- |
| R1 | Queue execution does not depend on the GIL | Submission, error recording and native reference destruction progress while the caller holds the GIL |
| R2 | Preserve asynchronous enqueueing and ordering | Numerical Torch predecessor/Simpler/Torch successor correctness without per-call drain or synchronization |
| R3 | One execution authority | Reuse existing admission, preparation, launch, completion and retirement |
| R4 | Values and resources survive queue delay | Stable argument/config snapshots; callable, storage and stream owners survive their last use |
| R5 | One-shot and explicit failure semantics | Submit/cancel have one winner; errors remain observable; release eligibility is programmatically available |
| R6 | Preserve existing contracts | Ordinary L2 submit, unregister, close, context and process validation have documented regression coverage |
| R7 | Qualify a real consumer | Execute HBG/TMR with the host queue both enabled and disabled |

## Scope and responsibility

Delivery includes the native entry, Python handoff helpers, a runnable framework reference adapter, lifetime/error regressions, documentation and current-revision CI. Native execution remains independent of Python and Torch; torch_npu queue integration belongs in the adapter.

Program and Kernel share native admission, preparation and launch. The entry
point determines who observes execution errors and when owners can retire.

| Use | Entry point | Who observes execution and releases resources |
| --- | ----------- | --------------------------------------------- |
| Program | `Worker.submit(...).wait()` or `Worker.run(...)` | Simpler checks the [Program result](run-completion-fence.md#program-completion) and finishes required Host transfers. |
| Eager Kernel operator | `Worker.enqueue_kernel(...)` | The framework observes asynchronous execution errors. Simpler retires each call after proving last use. |
| Kernel with an explicit result | `Worker.submit(...).wait()` or a queued `Worker.prepare_submission(...)` ticket followed by `ticket.wait()` | Simpler checks the actual caller and AICore streams. The adapter retains an explicit ticket until retirement. |
| Kernel recorded in a graph | `Worker.prepare_submission(...)` with model registration | The framework owns replay and error observation. Simpler retains the run until the model destroy notice and final stream use. |

The [common execution contract](native-capture-common-contract.md) describes
graph recording, replay and model-owned lifetime. L3 native submission, reusable
prepared calls, automatic preparation caches and full-model/vLLM qualification
are outside this document's scope.

[PyPTO #3209](https://github.com/hw-native-sys/pypto/issues/3209) owns downstream adapter migration and qualification. That separate migration does not excuse an unused interface here, and a passing reference consumer does not prove that PyPTO has migrated.

```text
Python caller, holding GIL
  validate/snapshot values, retain owners, register pending ticket
                  |
Framework C++ adapter
  enqueue native action, or execute the same action if queue is disabled
                  |
Existing Simpler native execution, without Python/GIL
  ChipRunLane admission -> common prepare -> stream launch
                  |
Native completion and cleanup
  establish last use, observe results for explicit tickets
                  |
Python-safe boundary
  release Python owners and remove retired tickets
```

| Layer | Responsibility | Boundary |
| ----- | -------------- | -------- |
| Python Worker | Public entry, original identity checks, owner retention, wait/close integration | No independent device-completion decision |
| Python bindings | Convert and hand off to the common native entry | No binding-only execution engine |
| Submission envelope | One-shot consumption, cancellation, native references and association with the real run | No device queue, executor or reusable preparation cache |
| Existing run/lane | Admission, preparation, launch, completion, explicit result observation and cleanup | No Python owner destruction on the queue thread |
| Framework adapter | Host emission ordering, native references, callback errors and eager operator synchronization | No private RTS bypass |
| Adapter using explicit tickets | Pending-ticket tracking, periodic retirement and explicit drain/close | Keep each ticket reachable until cleanup succeeds |

## Design contracts

### Eager Kernel operators

`Worker.enqueue_kernel` submits one asynchronous operator on a direct L2
Worker initialized with a borrowed context. It returns `None`. The adapter
passes a function that either submits the capsule immediately or retains a
native reference in the framework queue. It must use the same stream for
framework emission and `caller_stream`. Keep the stream, tensor owners and
external buffers alive with `keepalive`.

In this example, `args` binds the two inputs and output of a registered
vector-add kernel. The [Torch NPU reference adapter](../../examples/workers/l2/framework_kernel/README.md#native-submission-reference)
enqueues the addition between Torch operations. The multiplication reads
the output on the same stream without a Host wait.

```python
with torch.npu.stream(stream):
    a, b, output = tensors
    a.fill_(1)
    b.fill_(3)
    worker.enqueue_kernel(
        kernel,
        args,
        caller_stream=stream.npu_stream,
        enqueue=lambda capsule: bridge.enqueue_native(capsule, tensors),
        keepalive=(stream, *tensors, *buffers),
    )
    result = output * 2
```

This path requires DEVICE tensors with transfer NONE, diagnostics disabled
and an eager caller stream reporting `ACL_STOP_ON_FAILURE`. Simpler checks
the stream before handoff and again when the queue executes the callback.
Capture may have started during the delay. An unreadable policy or a caller
reporting CONTINUE disqualifies the operator even if another stream has
enabled STOP for the context. Simpler leaves the borrowed failure policy
unchanged. Use an explicit ticket for diagnostics or an explicit stream
verdict, and register a model ticket for capture.

The framework chooses when to synchronize and handles both host queue errors
and asynchronous device errors. CANN documents that STOP applies to all
streams in the same context. A3 tests of internal AICore exceptions and
execution timeouts reached the framework's Event or caller-stream checks.
These tests do not establish that an Event alone reports every error. In
particular, a host queue can reject a callback before it emits device work.
An all-CONTINUE context also permits a failing internal stream while an
independent stream remains usable, so this entry rejects that policy before
launch. For an explicit verdict from Simpler on the bound stream pair,
select the result path before submission. See
[borrowed caller ordering](run-completion-fence.md#borrowed-caller-ordering).

### Preparation and native handoff

`Worker.prepare_submission(callable, args, config, caller_stream=..., keepalive=...)` prepares a queue submission, not necessarily device preparation. The queued native action may perform existing device preparation.

Preparation validates Worker state, process/context, original callable identity and call values. Value snapshots and source-use reservations share existing synchronization boundaries. Original-handle validation under the reservation lock prevents unregister/slot reuse from redirecting an ordinary or prepared invocation to a replacement callable.

Ordinary submission and native handoff use distinct entry paths over shared argument snapshotting, source-use reservation and materialization. Both register accepted runs through the same bookkeeping helper. Preparation failure releases reservations before any native execution. A failed run, ordinary or prepared, releases its callable use, touched buffer identities and source uses only with the lane's recovery proof (native context destroyed and caller last use proven); without it they remain until successful owner close, so `release_buffer()` and `free()` keep refusing the run's buffers. Native retirement removes Python roots only after native retirement succeeds.

Snapshots copy descriptors, scalars, configuration and the contents of
HOST/NONE arguments tagged `INPUT` before handoff returns. The shared
`_prepare_l2_args` boundary invokes native `CallArgumentSnapshot` before
either ordinary submission or delayed handoff. Preparation preserves view
geometry and retains native snapshot storage through safe retirement.
Unknown native entry failures retain snapshot storage through the existing
safe-use retirement/owner-close boundary, even if no run handle is returned.
HOST OUT/INOUT arguments retain their external writeback destinations and
access validation. DEVICE contents remain borrowed and governed by queue/stream
ordering. Borrowed storage must remain valid and must not be mutated before its
ordered use ends.

The native interface contains context, retain, release and submit. It retains capsule type identity, non-null checks and lifetime validation, but has no V1 type, version field, version negotiation or capability-query replacement. Adapter and extension rebuild together; no independently versioned binary compatibility is promised.

Resolve the adapter include directory using `simpler_setup.environment.PROJECT_ROOT / "src/common/worker"`. This selects the source checkout for editable installs and the packaged `_assets/src/common/worker` directory for wheels.

The Python caller extracts the capsule and obtains a native reference before handing it to the queue. Final native reference destruction must not destroy Python objects or invoke a deleter that acquires the GIL. Python capsule destruction and native queue-reference destruction are separate lifetime boundaries.

### Execution and ordering

The native action uses existing admission, common preparation and stream launch. The envelope may wait on or forward the real run result; its consumed state is not evidence of device completion.

Both framework host emission order and device stream order matter. Sharing a device stream cannot order Simpler behind a Torch operation that has not yet left the host queue.

Preparation success, enqueue return, native callback success, device completion and safe retirement are distinct events. Normal submission adds no per-call queue drain or device synchronization. Existing capacity backpressure remains in force.

### Ownership and cancellation

| Resource | Lifetime responsibility | Release condition |
| -------- | ----------------------- | ----------------- |
| Native envelope references | Python ticket and adapter native references | Each reference exits; native destruction never accesses Python |
| Callable/source-buffer uses | Existing Worker registrations and use reservations | Safe pre-consumption cancellation or existing execution retirement proof |
| Tensor/stream Python owners | Worker retention and adapter pending collection | Safe retirement, released with the GIL |
| Device execution/completion resources | Existing run/lane | Existing completion, observation and cleanup contract |

Consumption and cancellation compete atomically. Once consumption starts, cancellation returns false; duplicate submission is rejected without changing the original invocation. Device state remains authoritative in the real run, not another envelope state machine.

For `enqueue_kernel`, the Worker registers the call before invoking the
adapter. An exception or a nonzero integer return rejects enqueue. The
Worker attempts cancellation and retains ownership if submission has
already started or cleanup is uncertain. If a queue discards a pending
operator, releasing the last capsule reference cancels the unconsumed
submission and records the failure. The native destructor needs no GIL.

For explicit `prepare_submission` tickets, the adapter registers a pending
ticket before enqueue. On an exception, attempt cancellation and keep
tracking the ticket if it was consumed or cancellation is uncertain.
Once a graph owns the ticket, `cancel()` returns false. The model owner
must obtain the ACL model destroy notice and complete checked resource
release before `done` or `wait()` can report a terminal result. This also
applies to unused tokens and submissions refused before launch.

A true cancellation result confirms cancellation. Check `safe_to_release`
before dropping owners. Cleanup failure can leave a cancelled ticket
retained until successful owner close.

Dropping an explicit Python ticket does not cancel a pending submission.
Keep tickets accessible until retirement. For ordinary tickets, cancel
discarded queue entries. Close can time out on an unconsumed ticket.
A wait without a timeout on an ordinary ticket can
remain blocked until another thread submits or cancels the ticket.

Global roots, when used, retain Python owners only. They must have verified removal paths and must not become another device-resource authority.

### Error observation and safe retirement

The native callback reports submission failures through the adapter. With
the torch_npu host queue enabled, the reference callback returns nonzero,
torch_npu discards later queued operations and raises at synchronization.
An Event can still complete successfully after a Host queue rejection.
With the queue disabled, the reference adapter raises directly.

For `enqueue_kernel`, later enqueues poll a rotating batch of up to eight
calls. On error, the worker checks the remaining calls so a discarded
callback cannot hide an earlier submission failure. Registration,
unregistration and buffer release poll all pending kernels. Close waits
for outstanding native retirement. A keepalive finalizer that calls
`close()` on the closing thread gets a `RuntimeError`. Other threads can
still join the close attempt and receive its outcome.

These operations can report deferred submission and cleanup failures. A failed
completion check leaves the call live. Close retries the call's own Events.
Once execution retires, a transfer failure leaves only cleanup to retry.
The lane preserves the first error and never checks the stream pair again.
If the backend already destroyed the call, the lane publishes release even
when the backend returned an error. If destruction is uncertain, the worker
isolates the storage for owner teardown.

A partial launch can fail before it records all boundaries. Recovery needs
physical proof for any outstanding device references. If both execution
boundaries completed and only the caller's tail is missing, recovery waits
only on the caller. The framework still owns asynchronous device errors.

For explicit tickets, the adapter periodically checks completed calls for
bounded observation and retirement. `done` only identifies candidates.
Observation can still block and a timeout leaves the ticket retained.

`safe_to_release` projects existing cleanup results. It starts false and becomes true only when this invocation's external-owner uses are discharged. It is not a new completion event, does not mean success, and does not release another invocation's uses of the same object.

| Outcome | Observable result | Retirement |
| ------- | ----------------- | ---------- |
| Safe cancellation or proven pre-launch refusal | Preserve cancellation/refusal | Allowed once cleanup is safe |
| Successful execution and observation | Success | Allowed after cleanup |
| Execution failure with proven cleanup | Preserve original execution error | Allowed; never convert failure to success |
| Timeout, unknown completion or unfinished cleanup | Preserve error/timeout | Retain owners and recovery obligations |
| Duplicate submission | Refuse duplicate | Leave original invocation unchanged |
| Retryable observation-context refusal | Preserve context refusal | Keep result unconsumed for retry in the correct context |

A native submit error without a returned run supplies no run cleanup proof and can require successful Worker close. Proven pre-launch refusal and safely cleaned execution failure must remain distinguishable from unknown completion. Neither releasing on every error nor retaining forever on every error is correct.

### Unregister and integration

Both prepared and ordinary L2 invocations protect the original callable while it is in use. Unregister refuses the last registration while an unretired use remains; refusal leaves the registration valid for retry. A failed run whose cleanup is proven retires its use like a successful one; an unproven failure keeps it until owner close. Other references follow existing registration counts. Physical completion alone does not retire the Python use.

## Test design

CPU tests exercise states, references and error contracts. Real NPU tests qualify framework queue/stream behavior. Neither substitutes for the other. Hardware qualification targets A3/A5 x HBG/TMR x `TASK_QUEUE_ENABLE=0/1`; pending-callback GIL drains apply to the enabled queue.

| Key | Layer | Scenario | Required observation |
| --- | ----- | -------- | -------------------- |
| T01 | CPU/NPU | Prepare HOST input at 7, mutate backing to 19, delete wrappers and change scalars/config before consumption | Saved value is 7; offset/stride geometry and lifetime survive; writable HOST destinations remain external; no launch or lane-capacity wait during prepare |
| T02 | CPU | Concurrent submit/cancel | At most one execution; successful cancellation prevents execution |
| T03 | CPU | Copy/move/cross-thread release; invalid handles | Balanced references, no Python destruction; reject invalid type/null interface |
| T04 | CPU | Submission failure with multiple waiters | Original error remains observable; no false success |
| T05 | CPU | Exception after prepare but before enqueue | Safe cancellation returns uses and removes roots |
| T06 | CPU/NPU | Enqueue raises after callback may start | Failed cancellation preserves tracking and owners |
| T07 | CPU | Deterministic unregister/slot-reuse interleaving | Original identity cannot be redirected; no source-use leak |
| T08 | CPU | Last-registration removal for ordinary/prepared calls | Refuse while unretired, preserve handle, allow safe retry; preserve duplicate counts |
| T09 | CPU | Delete accessible ticket/tensor/stream wrappers | Owners survive until retirement; weakrefs demonstrate eventual release |
| T10 | CPU/NPU | Success, pre-launch refusal, safely cleaned failure | Correct retirement predicate, original errors, release once |
| T11 | CPU/NPU | Timeout, unknown completion, cleanup failure | No early release; later observation/close follows existing recovery |
| T12 | CPU | Duplicate while original executes | Reject duplicate without changing original result or lifetime |
| T13 | CPU/NPU | Close with pending callback/token | No premature teardown; cancellation allows retry after pending-token timeout |
| T14 | CPU/NPU | Change observation context, then restore | Preserve refusal and retry; no false completion or retirement |
| T15 | CPU | Access inherited token after fork | Reject before taking inherited locks; no device action |
| T16 | NPU | Torch input -> Simpler -> Torch output | Full numerical comparison |
| T17 | NPU | Three dependent calls with Torch predecessors/successors | Expected 8/22/50 results without per-call forced synchronization |
| T18 | NPU | Hold GIL during query/empty_cache with pending native callback | Controlled gate proves pending state; callback progresses and results are correct |
| T19 | Isolated NPU processes | Python callback negative controls, released-GIL and native controls | Classify GIL wait using stage evidence; bounded termination and cleanup |
| T20 | NPU | Background native-reference destruction while caller holds GIL | Background release completes; Python owners remain safely managed |
| T21 | NPU | Delayed consumption with changed/deleted descriptor/config wrappers | Stable snapshot and numerical result; no promise of tensor-data copying |
| T22 | Integration | Long submission sequence with periodic retirement | Pending/roots decrease after safe retirement; no premature release or exit-only accumulation |
| T23 | Packaging/CI | Installed same-build package and adapter | No accidental source-tree dependency; required cases selected/executed and plan/JUnit checked |

Fault injection distinguishes safely cleaned failure from unknown completion. Deterministic defect regressions demonstrate failure before the repair and success afterwards. GIL negative controls run in isolated processes with bounded termination and verified device-lock release.
