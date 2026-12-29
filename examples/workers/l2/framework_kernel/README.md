# Framework Kernel submission and graph recording

These bounded reference consumers select A3 (`a2a3`) or A5 (`a5`) and put Simpler submissions in torch_npu's actual
host emission queue. Torch operations produce two DEVICE inputs; the ordinary
public Worker launches one add kernel; a Torch tensor addition consumes its
output on the same framework stream. TMR and HBG use the same consumer.
Additional consumers exercise caller-stream switching, aliased INOUT views,
accepted callback failures and per-call values through that same public Worker
and host queue bridge. A persistent-state consumer reuses that path across
DEVICE-controlled updates to caller-owned storage.

Ordinary submission and graph recording use the common Kernel execution path.
The framework graph consumer retains the original run and tensor owners through
model destruction and checked cleanup. The `eager` and `capture_replay` test
labels identify framework usage scenarios, not separate Simpler execution modes.

| Consumer | Executable assertions |
| -------- | --------------------- |
| `main.py` | Same-stream producers → Worker → successor; retained caller frames, observable callback error and close ordering |
| `lifecycle.py` | Two sequential Worker generations, opposite X/Y registration order, eight checked calls and caller storage/context survival after each close |
| `cross_stream.py` | Separate producer and consumer streams, caller A → B → A on one Worker, explicit framework event dependencies |
| `alias_inout.py` | One Buffer backing full and partially overlapping strided views, INPUT plus INOUT, repeated updates and unchanged guards |
| `scope_statistics.py` | Per-call ScopeStats selection with two nested task scopes; TMR records and allocation frontiers, HBG metadata only |
| `diagnostic_selection.py` | Per-call PMU and chip-swimlane snapshots, original export destinations and enabled-run attribution |
| `failure_recovery.py` | A Python callback fails after submit acceptance; later requests complete and init-thread Worker close retires all accepted runs |
| `preflight_recovery.py` | Stale Buffer registration and wrong caller context are refused before acceptance; the same Worker then completes three healthy requests |
| `value_arguments.py` | Per-call FLOAT32, INT8, UINT64 and FLOAT64 values; HBG HOST/NONE controls and TMR clean HOST refusal followed by valid DEVICE calls |
| `persistent_state.py` | Twelve DEVICE-controlled weighted cache updates, unchanged guards and weights, zero acceptance and revisited rows |
| `argument_capture.py` | OFF/FULL/HYBRID/OFF ArgsDump payloads; A5 HBG verifies AICore scheduling |
| `native_capture.py` | Cold graph recording, changed-input replay, retained tensor owners and checked cleanup through the original Torch graph |

One process owns at most one onboard execution Worker per device. Program and
Kernel use the same admission rule; another device and ordinary Torch operators
remain usable. One Worker can register many callables and queue runs. A second
same-device Worker must wait for a fully proven close or init rollback; unknown
cleanup keeps the execution reservation.

`lifecycle.py` closes its first Worker before initializing its successor in the
same caller context. Each generation keeps its two original callable handles
through four queued requests; registration order reverses across generations.
The successor uses the same runtime by default. `--successor-runtime` selects
`host_build_graph` or `tensormap_and_ringbuffer` for a transition in that same
caller context, with freshly compiled X/Y callables for the selected backend.
The scene tests cover both transition directions and same-runtime recreation
under both queue modes. Before each close, native orchestration-load counters
must show HBG `(host=2, AICPU=0)` or TMR `(host=0, AICPU=2)`.
The full arithmetic chain is `[3, 7, 13, 17, 22, 34, 41, 57]`, with guarded,
disjoint I/O and Torch successors. After each close a Torch operation still
produces `17`; all earlier business tensors are checked again after both closes.
This is an eager lifecycle check. External captured-graph lifetime is outside
this contract.

Public `Worker.close()` drains accepted direct-chip runs through their normal
RunHandle completion and retirement path before checking workspace ownership.
Callers need not individually wait successful runs before closing the Worker.
Unwaited L2 handles and their argument snapshots stay retained until
`RunHandle.wait()` finalizes them or `Worker.close()` drains them. Long-lived
callers should regularly retire completed handles to bound this host bookkeeping.
A context refusal or timeout leaves the tree and ownership available for a later
close retry; error delivery and completion proof remain separate. The framework
must still publish and finish its queued callbacks before closing the Worker.

The C++ extension uses torch_npu's existing `OpCommand::RunOpApi`. It provides
no separate executor or public Torch integration API. PyPTO's process adapter
is outside these examples. The cold consumer below uses the existing Torch graph
and the ACL model destroy callback.

## Cold Kernel graph consumer

`native_capture.py` uses the same public `Worker.prepare_submission` and
`bridge.enqueue_native` inside the existing stock `torch.npu.graph` body. The
consumer arms the original native ticket before exporting it to the host queue.
The ACL model must support destroy callback registration. A capture that cannot
register the callback fails before publication. The pytest entry
`tests/st/worker/framework_kernel/test_native_capture.py` runs this consumer in the
existing `torch_npu` test environment and produces its normal JUnit receipt. On A2/A3 it checks three concurrently retained models
with two initial grants and includes an injected destroy refusal followed by
a real retry on the same model.
Build the bridge against the same stock Torch and torch_npu installation that
will run the case. Select the normal compiled artifact explicitly:

```sh
TASK_QUEUE_ENABLE=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0 python tests/st/worker/framework_kernel/native_capture.py \
  --runtime tensormap_and_ringbuffer --platform a2a3 --device "$TASK_DEVICE" \
  --bridge /path/to/_simpler_framework_queue.so --output /path/to/new-case-output
```

Use an exclusive task allocation and matching device/platform as for the eager
consumers. `host_build_graph` selects the other runtime. This command is an
onboard validation payload, not evidence of an executed qualification. It retains
raw stdout/stderr and private Ascend logs and bounds the child with a 180-second
watchdog. A timeout or nonzero child return remains a failure.

Callable registration and Worker initialization happen before Begin. There is no eager
business computation or diagnostic warmup; ArgsDump, PMU, swimlane, scope stats
and dependency generation are disabled. The body prepares one token after
Begin, enqueues it through the original framework queue, then records a Torch
successor. Both outputs must retain their poison values after End. Three
replays change the input at the same address and check every result against
`[10, 20, 44]`. The ticket and callable must remain unavailable for retirement
while the graph owns the run, even though its Host carrier has finalized.
The original ticket roots the actual tensors through checked native release.
The adapter checks host queue dispatch in the capture body. After replay
completes, reset requests destruction and the ACL notice permits checked
retirement of the same ticket. A missing notice leaves the resources retained.

With `TASK_QUEUE_ENABLE=0`, the consumer creates Torch's `_WeakTensorRef` before
Begin, removes the external RHS Tensor roots after End, and requires the original
TensorImpl to remain alive until checked native release. It must expire after
ticket retirement. This probes the original Worker's tensor roots. Storage-only
retention can preserve payload bytes without retaining the original TensorImpl.
The PASS report records
`tensor_impl_lifetime: "observed"` only after both checks succeed.

`TASK_QUEUE_ENABLE=1` preserves the same recording, replay and checked-close
checks, but reports `tensor_impl_lifetime: "not_observed"`. Its asynchronous
ReleaseQueue can independently retain Tensor operands after execution; stream
synchronization does not prove that queue released them. This mode cannot
independently qualify the ticket's TensorImpl ownership.

Cleanup requests destruction through the original graph's `reset()`. Ticket
retirement requires the actual model notice and checked native release. The
consumer preserves the primary error and retains unresolved native owners.
Program capture is outside this contract.
CPU consumer tests exercise the real Worker facade with CPU tensors and explicit
framework/device leaves. SDK recording behavior and hardware numerics require
the separate onboard case.

## Run

Use an installation with matching Torch, torch_npu and CANN, plus the normal
Simpler SDK and PTO-ISA prerequisites. Build the optional host extension without
initializing a device:

```sh
TORCH_DEVICE_BACKEND_AUTOLOAD=0 MAX_JOBS=2 python examples/workers/l2/framework_kernel/main.py --compile-only
```

Run hardware through the queue, after architecture detection:

```sh
.claude/skills/onboard-arch-precheck/check.sh a2a3
task-submit --timeout 600 --max-time 180 --device auto --device-num 1 --run   'TASK_QUEUE_ENABLE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 MAX_JOBS=2 python examples/workers/l2/framework_kernel/main.py --runtime tensormap_and_ringbuffer --device "$TASK_DEVICE"'
```

Pass `--platform a5` to select A5 on a matching runner; the default is
`a2a3`. The selected platform routes canonical compilation, public Worker
construction and the PASS record together. Compile-cache keys include it, so
A3 and A5 artifacts cannot alias. Keep the same platform in the architecture
precheck and pytest invocation below. A5 execution requires its own successful
CI qualification; existing A3 measurements do not establish A5 support.

Select `host_build_graph` for HBG, and run `TASK_QUEUE_ENABLE=0` separately for
the synchronous framework emission policy. A PASS record contains the actual
caller/callback native thread IDs and the number of verified invocations.
TQ=1 requires callback execution on a different thread; TQ=0 requires the caller
thread. Golden values are checked only after every framework successor has
been enqueued and the final framework stream completion boundary returns.

The system tests cover both runtimes and both policies. A session-scoped
fixture reuses `SIMPLER_FRAMEWORK_BUILD_DIR` when supplied or builds the optional
bridge in its session directory. The same-stream CLI receives the exact `.so`
through `--bridge`; the other consumers load the unique existing artifact,
building only when it is absent. `warm_kernels.py --platform <arch> --output <file>`
populates the consumers' kernel cache before device allocation using the same
Python, CANN environment and `PYTHONPATH` as the device run. All consumers use
the shared `build_bridge` / `_load_bridge` helpers. The
`test_environment("torch_npu")` marker selects an isolated framework venv in the
dedicated `st-framework-a2a3` and `st-framework-a5` PR and Daily jobs. The default environment
automatically deselects these tests; no directory exclusion is needed.
Selecting the suite without its dependencies fails. See [CI qualification](../../../../docs/ci.md#framework-environment-qualification-a2a3-and-a5) for the pinned compatibility contract. Run this suite
serially inside one exclusive `task-submit` allocation of one device, as below;
resource-parallel dispatch and xdist are not qualified by this example:

```sh
.claude/skills/onboard-arch-precheck/check.sh a2a3
task-submit --timeout 900 --max-time 900 --device auto --device-num 1 --run   'python -m pytest examples tests/st --test-environment torch_npu --platform a2a3 --device "$TASK_DEVICE" --junitxml outputs/framework-ci/results.xml -v'
```

## Ordering and lifetime contract

- Resolve the raw stream integer on the caller before enqueuing this consumer's
  work, then pass that value to the callback. In torch_npu 2.7.1 the Python
  `stream.npu_stream` getter drains the emission queue; calling it from that
  queue's own callback waits on itself.
- Allocate and describe Tensor views before submission. Retain each TaskArgs,
  callable, Worker, Buffer, Torch tensor and stream through queued callback
  execution and runtime retirement. Tensor `record_stream` additionally names
  its allocator use; this example also retains the backing tensors explicitly.
- The callback uses the existing `Worker.submit(..., caller_stream=raw_stream)`.
  There is no intermediate `stream.synchronize`, `RunHandle.wait` or device
  synchronization inserted between producers, the Worker and successors.
- Native callback entry and final framework draining release the caller's GIL;
  queued Python work acquires it while invoking the public Worker. Exceptions
  remain in the queued-call result and `check()` reports them before success.
- The reference consumer inserts no explicit completion wait between producers,
  submission and successors. Its explicit wait is the final framework boundary;
  native admission, predecessor retirement and capacity backpressure can still
  wait. These checks establish ordering, not overlapping execution or throughput.
  Result checking precedes
  `RunHandle.wait`, Worker close and Buffer release.
  Unknown completion retains the failing process's owners rather than treating
  a callback exception as permission to free them.
  `FRAMEWORK_UNPROVEN_RETAINED` explains this deliberate retention on failure;
  exit-time nanobind leak warnings can then be diagnostic noise from retained
  owners, rather than evidence of a binding reference-count defect.

The executable assertions cover three successive calls and construction-scope
exit plus `gc.collect()` with caller-owned frames retaining the Torch tensors.
`caller_tensors_retained` measures that caller responsibility, not automatic
Torch ownership by the runtime. `zero_stream_preflight_refusals` covers only the
public `_nonzero_uint64` zero-value check followed by a valid submission; it does
not reach or qualify the native context/capture validators.
The assertions also cover an observable queued Python exception,
and use of the caller's framework stream after Worker close. The framework
consumer must keep unsubmitted callbacks alive and finish them before close;
Worker cannot see a callback that has not called it yet.

`cross_stream.py` creates producer, caller A, caller B and consumer streams.
Each producer records readiness; the selected caller waits before submission,
and the consumer waits for that caller's completion event before reading.
Three calls use A → B → A while retaining every event, frame and stream through
retirement. All raw stream handles are resolved before this chain. Only the
final consumer boundary is explicitly drained; native backpressure may wait.
The assertions check actual submission handles and golden values, not overlap
or a deterministic numerical failure for every omitted dependency edge.

`scope_statistics.py` queues four calls with ScopeStats off/on/on/off. Each call
submits two vector-add tasks in nested scopes; the final Torch successor checks
10, 16, 22 and 28. After each accepted submit, the callback changes the caller
config and output prefix. Only the two enabled calls may export records to their
original prefixes.

Both runtimes check that the two enabled calls report successful executions
with increasing sequences. TMR also checks six ordered root/outer/inner
boundaries and cumulative task/heap allocation frontiers. HBG exports metadata
only because it has no device scope producer. Retirement and
export occur after the final framework completion boundary. Unknown outcomes
retain the caller and runtime owners.

`diagnostic_selection.py` queues four calls on one Worker: diagnostics off,
swimlane level 1 / PMU event 2, level 3 / event 4, then off again. Each actual
submit is followed by changes to the original CallConfig selectors and output
prefix. After the final framework boundary, handle retirement exports the
submitted selections to their original destinations. The checks require
correct successors, ordered execution sequences and matching PMU/swimlane
attribution; off calls and the mutated poison destination produce no records.
This covers PMU and chip swimlane only, not ScopeStats, args dump or dependency
graph export. Native admission and diagnostic collection may wait; this is
ordering and attribution evidence, not overlap or throughput.

`alias_inout.py` uses one Torch allocation wrapped by one Buffer. Its distinct
64 × 64 Tensor views have row stride 96 and nonzero byte offsets. Each mode
performs successive INPUT + INOUT updates on that same backing: either full
alias or partial overlap by eight floats. The single-tile kernel loads both
views before any store, so the reference uses each step's pre-update snapshot.
A framework successor checks the entire backing, including unchanged guard
regions, after each update. Initial host-to-device preparation precedes all
update chains; no host decision or device copy-back occurs between updates.

`failure_recovery.py` publishes each accepted RunHandle to a caller-retained
list before the first callback raises a Python exception. The queued-call
result reports that exception; it does not cancel the accepted run. Two later
requests and all framework successors complete with correct results. After the
final framework boundary, the init thread calls `Worker.close()` without
individual `RunHandle.wait()` calls, then closes Buffer wrappers and reuses the
caller stream. This covers ordinary Python callback failure and successful
close after completion, not failed native drain, device faults or close while
an unpublished framework callback is pending. An unproved failure retains the
caller and runtime owners.

`preflight_recovery.py` exercises two refusals inside the actual framework
callback: an argument Tensor whose Buffer registration has closed, then a submit
from a distinct caller-created RTS context. The backing allocations remain alive;
the checks use the existing provenance liveness and `ExecutionContextRefused`
contracts rather than an invalid device address or kernel fault. Each refusal
is followed by healthy work on the same Worker. The wrong-context callback
restores its original context before its healthy submit; a third
healthy request follows.
After the final framework boundary it checks independent golden results, retires
runs, closes the Worker and Buffers, reuses the Torch stream, and destroys only
the alternate caller-owned context. Unproved completion retains these owners.
This covers pre-admission refusal recovery, not native partial-launch recovery.

`value_arguments.py` submits fresh FLOAT32, INT8, UINT64 and FLOAT64 values for
each call, then clears the TaskArgs and changes the scalar wrappers. High bits,
signed values, FLOAT64-only precision and negative zero affect independent
expected results. HBG additionally reads an explicit HOST tensor with
`TensorTransfer.NONE` during host orchestration; changing its contents after
submit must not alter the already prepared result. Its backing remains
caller-owned until retirement: changing contents is not an early-free test.
TMR's unsupported HOST/NONE operand is refused before a subsequent valid DEVICE
request on the same Worker. No tensor H2D transfer is implicit, and this does
not add HOST tensor support to TMR.

`persistent_state.py` keeps one DEVICE weights vector and one caller-owned
8 × 32 strided cache alive across twelve requests. DEVICE cursor/count controls
select a prefix of four proposal rows inside a fixed kernel; host orchestration
does not read the controls or choose subsequent work. Each accepted row adds its
weighted proposal to the existing cache. Zero counts and revisited rows test
retention across calls. Framework successors snapshot the entire backing after
each update, then compare against an independent multi-step reference and
unchanged padding/guards and read-only weights. H2D initialization precedes the
first callback; controls/proposals change through framework DEVICE operations.
This is a bounded persistent-state/accepted-prefix reference, not a complete
MTP model, dynamic host task generation or throughput result.

These are bounded reference cases. Full framework process shutdown, arbitrary
strides or cross-tile overlap and capture remain separate qualification.

This is a reference consumer of the existing eager contract, not acceptance of
PyPTO production dispatch, vLLM/model numerics or capture/replay. Each platform
requires its own actual environment, collection and execution receipts.

## Per-call argument capture

`argument_capture.py` submits two dependent vector-add tasks per call:
`mid = A + B`, then `out = mid + B`. The intermediate is created by the runtime;
only A, B and out are caller arguments. A is a contiguous one-dimensional view
with a nonzero caller backing offset; B, out and mid have two-dimensional
geometry. The L2 adapter folds the view offset into its address and exports
zero native start offsets. Task attribution uses these materialized shapes,
not an ordering of opaque task IDs.

Four queued calls select argument capture OFF/FULL/HYBRID/OFF. On A2/A3 and A5,
both runtimes accept all four calls. FULL checks all
six task arguments; HYBRID checks the three marked arguments. Exact payload
bytes, before/after stages, geometry, execution sequence and completeness are checked after
the final framework boundary and retirement. Torch successors independently
check final outputs and caller backing guards. Mutating the accepted caller
config and prefix must not change the selected capture or export destination.
Unknown outcomes retain every caller/runtime owner. This qualifies the bounded
reference workload, not capture/replay or arbitrary task graphs.

A5 HBG uses AICore calendar scheduling for this workload. Each enabled capture
checks a fresh scheduler selection with calendar mode, and the result reports
`scheduler_modes=[null,5,5,null]`. The same exact payload and metadata checks
apply to both runtimes and architectures.

## Native submission reference

### Eager Kernel operator

Add `--enqueue-kernel` to the `main.py` queue command above to run
`native_submission.py`'s `run_kernel`. Pass `--bridge` with the path printed by
`--compile-only` to reuse the compiled extension. The Worker borrows the
framework context and accepts an eager `ACL_STOP_ON_FAILURE` stream with
DEVICE/NONE arguments and diagnostics disabled.

Each `Worker.enqueue_kernel` adds three to a PyTorch input. A dependent
PyTorch add contributes another three, and the next Kernel reads this
result. The example queues asynchronous copies into pinned Host tensors,
calls `torch.npu.synchronize(device)` once, then checks every element against
`7, 13, 19` before closing the Worker. There is no application ticket.
The framework handles asynchronous device errors. Simpler keeps the stream,
buffers and tensors in `keepalive` until it can retire each call safely.
Later enqueues and Worker close also report native submission failures.

### Explicit submission and capture

Running `native_submission.py` directly uses `Worker.prepare_submission` and the native capsule
same-build interface to submit from the Torch NPU queue without acquiring GIL. It retains tensor
and stream owners until completion, verifies three dependent results
`8, 22, 50`, and checks duplicate/cancelled token refusal. With task queue enabled,
the three dependent calls enqueue without per-call drains.

A failed native submission fails its framework operator, as a failing Torch
operator does. With the task queue enabled, the callback returns non-zero and
torch_npu discards every later queued operation, including later Simpler
callbacks, and raises at its next synchronization; the queue stays failed for the
rest of the process. A discarded eager Kernel callback is cancelled when
the queue releases its last native reference. Explicit tickets stay pending
until the producer cancels them. With the task queue disabled,
`enqueue_native` raises the Simpler error directly. `submit_native` submits on the
caller thread outside the framework queue; the reference uses it to show
duplicate refusal without failing the queue. This numerical consumer
does not load diagnostic probes. The separate system-test driver
`tests/st/worker/framework_kernel/native_submission_gil.py` releases a native
reference on a background thread while Python holds GIL and exercises
`stream.query()` and `torch.npu.empty_cache()` with two controlled calls.
Every successful wait checks `safe_to_release` before owners may retire.

`enqueue_native(token, tensors)` receives the actual Torch tensor owners for that
invocation. Its native queue frame retains that list while the callback is
pending. Eager device use can outlive the callback: the producer must also pass
those owners and its stream through `prepare_submission(keepalive=...)` until
native retirement. In capture, the Worker's accepted ticket retains the actual
tensors through the ACL model destroy notice and checked native release.
Readonly HOST control values are already native snapshots; that value copy does
not establish ownership of unrelated DEVICE storage.

The system test is `tests/st/worker/framework_kernel/test_native_submission.py`.
Run it in the declared `torch_npu` test environment with `--junitxml`, the matching
`--platform`, and a device reserved through `task-submit`. Both HBG and TMR and
queue enabled/disabled are covered. Cancellation does not produce an output
tensor, and a cancelled token enqueued anyway fails its framework operator.
This reference does not migrate the PyPTO adapter or qualify capture/replay.
