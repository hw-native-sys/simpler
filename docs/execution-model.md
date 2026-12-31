# Execution model

## Platform-independent behavior

Each execution mode has one contract across platforms. Public APIs, Workers,
run handles and every L3+ scheduler and transport use the execution mode,
resource ownership and explicit backend guarantees to decide admission,
completion, result delivery, error handling, cancellation, teardown and recovery.
They must never select these behaviors by platform name, chip generation
or runtime alias. Device operations and hardware workarounds belong in the
backend. Reject an operation if the backend cannot provide a required guarantee.

For a **Program**, Simpler manages the device environment and the necessary
I/O allocations and transfers. It validates the run before reporting success
and owns cleanup of the device context. Program has no capture mode.

A **Kernel** borrows the caller's context, stream and tensor storage.
The caller keeps them valid through their last use and owns context
recovery. For an asynchronous operator, the framework also owns error
observation. See the [Worker API](user/reference/python-api.md#execution).

Where supported, Kernel eager execution and framework capture share
native preparation, launch and completion handling. The framework owns
the graph and retains the original submission and tensor owners until
graph destruction and cleanup. It can record the target Kernel's first
call without an eager warmup. Explicit
[replay](design/native-capture-common-contract.md#execution-scope) runs the
recorded device work without invoking Host orchestration again.

## What a new submission executes

Both `Worker.run()` and `Worker.submit()` take a [registered program handle](callable-identity-registration.md#running-a-registered-program-at-the-root)
that targets this root. At L3 and above, each submission invokes the
registered Python callback to build this run's DAG. At L2, a direct
submission or a task dispatched by a parent invokes a registered chip
callable. For host-built graphs (HBG), each new invocation that reaches
graph construction runs its Host orchestration entry with the current
arguments.

Identical addresses, shapes, scalar values and Calendar keys do not imply
identical Host control data. A callback can also update application state
or raise an error even when it emits the same tasks.

A cache must never bypass either callback on a new submission. Even on a
[Calendar hit](../src/a5/runtime/host_build_graph/README.md#onboard-task-arguments-and-acl-graph-replay),
bind this invocation's tasks, dependencies, arguments and table addresses.
For example, if a Host control value selects a different input buffer,
restoring a previous run's staged graph or task table after the callback
can still select the old buffer.

| Situation | What can be reused |
| --------- | ------------------ |
| A new A5 HBG invocation hits a Calendar bucket | A [static or PGO-trained scheduling plan](../src/a5/runtime/host_build_graph/README.md#online-pgo-and-tracing). The caller must [choose compatible buckets](user/reference/python-api.md#callconfig). The key never selects which user code to execute. |
| A Graph occurs several times in one HBG build | The recorded body under its [Graph identity](../src/common/host_build_graph/docs/GRAPH_EXECUTION.md). Each invocation supplies its own arguments and outer dependencies. |
| The same invocation pauses for resources after construction | Its [completed Host plan](task-flow.md#automatic-run-admission). Resuming preserves completed work without repeating its side effects. |

An application can supply a [snapshot of task arguments](orchestrator.md#1-python-facade-and-c-internal-api)
inside its callback. The snapshot neither copies tensor data nor extends
resource lifetimes.

### Launch data and execution state

For onboard A5 HBG, Program and Kernel pass read-only task records, tensor
descriptors and scalar values in the [RTS launch packet](aicpu-kernel-launch-mechanisms.md#runtime-descriptors-and-shared-state)
alongside the `KernelArgs` header. A read-only descriptor can still point
to writable tensor data. The AICPU initializes writable state such as
counters and waits in device global memory (GM).

Eager execution and capture use the same layout. Packet size and relocation
limits can require [separate storage or copies](design/native-hbg-resource-reset.md#prepared-information-and-mutable-state).
On replay, a recorded address can stay fixed while the runtime resets the
execution state at that address.

## What can overlap

`Worker.run()` waits for completion. `Worker.submit()` returns a handle
through which the caller observes completion. For consecutive direct L2
Kernel eager calls on a caller stream with only DEVICE/NONE tensors and
diagnostics off, the runtime can poll for capacity without waiting for
the predecessor to finish. If it cannot enqueue in order, it reports
`RunPreparationRefused` after confirmed rollback.
The caller decides when to wait and whether repeating Host orchestration
is safe. Program calls, HOST controls and diagnostic transitions can
[wait for a predecessor](design/run-completion-fence.md#borrowed-caller-ordering).

For a framework operator, [`Worker.enqueue_kernel()`](user/reference/python-api.md#native-framework-queue-submission)
queues work on the caller's eager stream and returns without a run handle.
The runtime orders internal AICore work back onto that stream. It retains
owners until device access ends. The framework checks asynchronous errors at
its own boundaries. Once the call's Events prove completion, cleanup and
close reuse that proof even if resource transfer fails. A partial launch
can still require a drain when it failed to record a boundary. Explicit
Kernel tickets retain their stream error checks. A captured
graph keeps its invocation until the model has been destroyed and its last
use is confirmed.

For Program calls, the local mailbox can return a checked result and
execution credit together. On A2/A3 and A5, the backend sets and verifies
`ACL_STOP_ON_FAILURE` on owned streams. A full launch requires both completion
Events and no SDK failure. Ready Program Events are consumed at their original
boundaries to retire SDK task resources, using the configured synchronization
budget without waiting for successor work. The AICPU completion callback returns runtime
errors, including failed or missing terminal publication, to CANN. Normal
completion needs no separate result-record transfer or stream drain. See
[Program completion and recovery](design/run-completion-fence.md#program-completion).

For a hierarchical submission, the Host callback finishes before
`submit()` returns. A successful return alone does not establish device
completion.

The design goal is to let eligible submissions prepare and enqueue early
by default. Programs must tolerate both overlap and serialization.
Actual overlap depends on the [pipeline and backend](run-pipeline.md#what-overlaps-today),
available resources and required ordering.

| Boundary | What it establishes |
| -------- | ------------------- |
| Preparation | The runtime binds inputs and reserves resources. Host code may already have read or written data. |
| Enqueue | The backend has queued device work. Execution can still be waiting on an earlier run. |
| Device completion | That device has finished its work. Validation and output copies can still be pending. |
| Successful result | The run has completed its required finalization, including any runtime copyback and completion callback. |
| Resource retirement | Each resource can be reused after its last use is established. A slot may become available before the caller collects its result. |

## Program Host outputs

Submitting a Program call borrows each Host output or input/output range
(`OUT` or `INOUT`), including its aliases. Keep the storage alive and
exclusive until the run releases it. The runtime may write these bytes
before finalization. Do not read, modify, free or reuse them while borrowed,
even if the device has finished or the handle reports `done`.

Use the values after `run()`, `wait()` or `result()` succeeds. A failed run
leaves output contents unspecified. After release, restore any required
`INOUT` inputs before resubmitting. A wait timeout leaves the borrow in place.
If cleanup cannot confirm release, retain the storage through successful
Worker teardown.

## Who establishes ordering

Simpler enforces dependencies expressed through the API, including those
it infers from tensor access tags. Callers order conflicting accesses that
these guarantees do not cover. Sharing an allocation alone does not establish
a producer-consumer relationship between runs.

Within one L3 run, [consecutive local Groups](orchestrator.md#group-ordering-within-a-run)
can use per-chip execution order for inferred Device dependencies local
to each chip. To require success of the entire producer Group before the consumer
starts, add an explicit dependency. Success of a dependent result always
requires producer success. A callback that reads Host results can
[wait for that Group](user/reference/python-api.md#group-feedback)
while other work continues.

Callers keep their storage valid through its required lifetime. Simpler
retains its own resources and registered loans through their last use. See
[Buffer identity and views](buffer-abi.md) and
[communication domains](comm-domain.md) for the resource-specific rules.

For example, suppose run B uses a value produced by run A.

- If B's **Host callback** reads the value, the caller must make it
  [ready before submitting B](hbg-host-data-access.md#readiness-across-runs).
- If only B's **device work** needs A to succeed, a hierarchical caller can
  pass A's handle as `success_predecessor`. The [success dependency](design/hierarchical-success-dependencies.md)
  holds device activation until A succeeds. B's Host preparation can still
  start early. Prepare any resources that require synchronous device allocation
  or copies in advance, as the held callback cannot issue these operations.

## Errors and cancellation

With [DFX disabled](../src/a5/runtime/host_build_graph/docs/profiling_levels.md#build-time-controls),
the runtime still enforces dependencies, propagates execution errors
and checks that resources can retire. A missing [diagnostic record](design/native-capture-common-contract.md#completion-and-errors)
proves neither success nor physical completion.

Callback, argument validation and command publication errors surface during
submission. The Scheduler reports dependency registration and execution
errors through the affected task's feedback and the run handle, even when
the error occurs before the callback returns. A wait
timeout does not cancel the run. If an explicit success predecessor
fails, the runtime cancels the held successor before its device execution.
It cannot undo Host side effects that have already happened.

Local chips may start device work while peers are still binding arguments,
whether submitted separately or in a [Group](orchestrator.md#group-ordering-within-a-run).
A chip failure fails the run and any Group containing that task. The runtime stops
dispatch for that run, requests cancellation of unlaunched work and
drains launched members. A peer's device writes can persist. Treat all
outputs of the failed run as unspecified.

An error alone does not prove that work stopped or that storage is safe
to reuse. The runtime must establish [completion](design/run-completion-fence.md)
or retain the affected resources for cleanup. If a hierarchical
[`completion_callback`](design/hierarchical-success-dependencies.md) receives
`RunReclamationUnconfirmed`, the caller must retain the run's resources
until the entire Worker has been torn down successfully. Use a fresh
Worker for subsequent submissions.
