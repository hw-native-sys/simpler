# Device Error Codes

## Find the status for the failing run

Search the Host log for the failure, its source fields and any diagnostic detail:

```bash
grep -E "Observed runtime status:|orch_error_code=|sched_error_code=|sub_class=|error detail:" run.log
```

When the reporting path has the orchestration or scheduler code, it can name
the error and suggest the next action:

```text
[ERROR] simpler runtime failed: orch_error_code=100401 sched_error_code=0 runtime_status=-100401
[ERROR] error detail: orch_error_code=100401 SCOPE_DEADLOCK - tasks submitted in one scope ...
[ERROR] error hint: raise runtime_env.ring_task_window or split the scope ...
```

A2/A3 `host_build_graph` can instead receive a signed status from the native
run observer. The failure diagnostic then reports only that status.

```text
[ERROR] Observed runtime status: -200101 (shared scheduler header not read)
```

Each invocation owns its result region. AICPU writes the payload and commits `verdict` last. Its
completion code and source identify the selected result. The shared scheduler
header can already belong to a later run, so this path does not read it to
reconstruct source fields. A missing or inconsistent terminal record leaves the
device verdict undecided. Use the platform error and device logs for further
evidence. Host-side CANN diagnostics can also include `ACL error detail:` and
`ACL error hint:`.

## How an error reaches you

The `host_build_graph` runtime runs orchestration on the host, transfers the
prepared image to the AICPU, and runs scheduling there. The
`tensormap_and_ringbuffer` runtime runs both orchestration and scheduling on the
AICPU. On a fatal condition the runtime **latches** a code. Where it is latched
follows where the reporter runs: a scheduler code goes into the shared-memory
header, and so does an orchestrator code under `tensormap_and_ringbuffer`, whose
orchestrator is on the AICPU. `host_build_graph`'s orchestrator is host-side, so
its code stays in host memory (`OrchestratorState::fatal_code`) and never crosses
to the device — a refused bind reports it without the device having run at all.

Both `orch_error_code` and `sched_error_code` can be non-zero. The failure log
retains both values. To compute `runtime_status`, the runtime selects the
non-zero orchestration code first, otherwise the scheduler code. A positive
selected code becomes negative, a negative code keeps its sign, and two zero
fields give status zero for the header. A thread can still report a failure
without a header, including a TMR instance reset failure.

The native-run exception normally has the form
`RuntimeError: <phase>_native_run failed with code <rc>`, where `<phase>` is
`prepare`, `launch`, `poll`, or `finalize`. When that failure leaves the run lane
terminally poisoned, the same error may carry a
`chip run lane is poisoned:` prefix. The reported `<rc>` is **not** always the
same number:

| Environment | `<rc>` |
| ----------- | ------ |
| **sim** (`a5sim` / `a2a3sim`) | A selected positive runtime code reaches the caller as `-N`. The AICPU executor can also return its own failure code. |
| **onboard** | A platform error such as `507018` may reach the caller first. Correlate it with this run's status and device logs. |

For **local A2/A3 L2 Program** calls, a failed execution with a valid failure
record reports that run's signed device code at finalization. For example,
an out-of-range index can produce `507018` in the SDK log and this exception
in Python.

```text
RuntimeError: finalize_native_run failed with code -200302
```

The native stream wait retains its original status. A missing, unreadable or
inconsistent record, or a record reporting success, leaves the execution
error in place. If the lane already holds a wait error, only `507018` from
this run's own completion event can give way to its confirmed device failure.
A thread binding failure with the same number and event errors such as
`507000` and `507046` stay visible.

This rule covers TMR and HBG. Simulation has no SDK completion event.
A completed simulation can report a device code equal to the reserved
`WAIT_INCOMPLETE` value (`-1008`). In that case the local A2/A3 Program
wait reports `PTO_RUNTIME_ERR_INTERNAL` and finalization reports `-1008`
as a device failure.

The blocking C call `simpler_run` reserves `-1006` for retrying preparation
and `-1008` for an incomplete wait. If a confirmed device failure has either
value, the call logs the device code and returns `PTO_RUNTIME_ERR_INTERNAL`
(`-1000`). Retrying could repeat work or access a released context.
If launch failed after a partial submission, its error takes priority over
later device and cleanup failures. Check the log for cleanup errors.

A5, A6, Kernel mode, caller submissions and mailbox dispatches keep their
existing reporting rules. For a local A2/A3 Program preparation failure,
check the log for any additional rollback error. The primary code alone
cannot establish whether resources were released.

### Host runtime errors and an ambiguous -1

The Host runtime has its own range beginning at `PTO_RUNTIME_ERR_INTERNAL`
(`-1000`). For a `PTO_RUNTIME_ERR_*` failure, check the preceding Host log and
which operation failed, such as allocation, transfer or module loading. The
public values are defined in `src/common/runtime_status/error_codes.h`.

Under the short-code contract, a latched `orch_error_code=1` selects `-1` for `SCOPE_DEADLOCK`. The AICPU
executor can independently return `-1` (an example is the
[sim deinit-timeout cascade](sim-oversubscription-hang.md)). On a native run,
check the terminal source and any orchestration diagnostics from that run.
A signed `-1` alone, even without an `error detail:` line, leaves its origin
ambiguous.

## Triage: who the code usually blames

The description and remedy come from the log. What it cannot tell you is which
layer to go looking in, which is what these columns are for.

### A2/A3 condition codes

The first two digits identify the subsystem. The next two identify the operation. The last two identify a condition within that operation. Look up the number and symbol in [runtime_error_codes.h](../../src/common/runtime_status/classified/runtime_error_codes.h) and the log description in [catalogue.json](../../src/common/runtime_status/catalogue.json). A positive code in the shared header such as `200201` becomes `-200201` when returned as a runtime failure. The number does not encode the runtime, the detecting core or the run identity.

A2/A3 renumbers existing runtime errors one-to-one except for short code 104. The two checks that reported 104 now identify the failing operation.

The prefixes are 10 for orchestration, 20 for scheduling and execution, 30 for
instance lifecycle and 40 for communication. Host interface statuses, protocol
replies, SDK returns and explicit application codes retain their own meanings.
Interpret them using the operation that produced them.

A5 and WSE use short codes. Previously compiled A2/A3 orchestration and TMR
kernels can still emit short codes. The diagnostic lookup preserves the reported
number, including kernel failures 105–107. Rebuild these binaries to emit the
classified numbers.

For orchestration code built across platforms, `runtime_status/error_codes.h` supplies `SIMPLER_ERROR_EXPLICIT_ORCH_FATAL` (101001 on A2/A3, 9 on short-code targets) and `SIMPLER_ERROR_INVALID_ARGS` (100801 and 5 respectively). Passing a numeric application code directly to `rt_report_fatal()` preserves its value.
For other nonzero codes reported through this API, A2/A3 identifies the
application as the source even if a runtime check uses the same number.

Runtime and kernel builds select the catalogue through the same platform headers.
Custom builds should use the target's `src/<arch>/platform/include` directory.
Platform-neutral callers retain the short codes. To receive classified codes
from both orchestration and kernel checks, rebuild both sets of binaries.

### Runtime error index

Short code 6 is retired. A short 104 alone cannot identify which queue check failed.

<!-- BEGIN GENERATED RUNTIME ERRORS -->

| A2/A3 | Short | Object | Name | First place to check |
| ----- | ----- | ------ | ---- | -------------------- |
| 100102 | 3 | Flow control | FLOW_CONTROL_DEADLOCK | orchestration |
| 100201 | 104 | Submission capacity | READY_QUEUE_BUDGET | Host graph bind exceeds the ready queue capacity limit |
| 100202 | 12 | Submission capacity | SUBMIT_CAPACITY_EXCEEDED | orchestration / config (HBG only) |
| 100301 | 7 | Synchronized start | REQUIRE_SYNC_START_INVALID | orchestration |
| 100401 | 1 | Scope | SCOPE_DEADLOCK | orchestration |
| 100402 | 10 | Scope | SCOPE_TASKS_OVERFLOW | runtime-internal |
| 100502 | 2 | Heap | HEAP_RING_DEADLOCK | orchestration / config |
| 100601 | 4 | Dependencies | FANIN_CAPACITY_EXCEEDED | orchestration / config |
| 100702 | 11 | TensorMap | TENSORMAP_OVERFLOW | runtime-internal / extreme scale |
| 100801 | 5 | Arguments | INVALID_ARGS | orchestration |
| 100901 | 8 | Tensor wait | TENSOR_WAIT_TIMEOUT | kernel / orchestration (T&R only) |
| 101001 | 9 | Explicit failure | EXPLICIT_ORCH_FATAL | orchestration (deliberate) |
| 200101 | 104 | Ready queue | READY_QUEUE_OVERFLOW | Device scheduler finds no free slot during enqueue |
| 200201 | 100 | Progress watchdog | SCHEDULER_TIMEOUT | depends on the sub-class below |
| 200301 | 105 | Kernel validation | KERNEL_INVALID_OUTPUT | kernel output validation (A2/A3 TMR, A5 HBG) |
| 200302 | 106 | Kernel validation | KERNEL_INDEX_OUT_OF_RANGE | kernel index validation / input data (A2/A3 TMR, A5 HBG) |
| 200303 | 107 | Kernel validation | KERNEL_NON_FINITE_VALUE | kernel numerical validation / input data (A2/A3 TMR, A5 HBG) |
| 200501 | 101 | Asynchronous completion | ASYNC_COMPLETION_INVALID | kernel (async) |
| 200502 | 102 | Asynchronous completion | ASYNC_WAIT_OVERFLOW | kernel (async) |
| 200503 | 103 | Asynchronous completion | ASYNC_REGISTRATION_FAILED | runtime-internal |
| 300204 | — | Runtime instance | TMR_INSTANCE_CREATE_FAILED | device instance construction or initial layout |
| 300205 | — | Runtime instance | TMR_INSTANCE_RESET_FAILED | instance binding or shared memory reset before dispatch |
| 300206 | — | Runtime instance | TMR_AICORE_HANDSHAKE_FAILED | AICore startup handshake |
| 400101 | 108 | Peer execution | PEER_RUN_FAILED | peer run failure |

<!-- END GENERATED RUNTIME ERRORS -->

Codes 200301–200303 on A2/A3 TMR and 105–107 on A5 HBG or older A2/A3
kernels come from explicit checks in AIC/AIV kernels.
Start with the task, function and block in the `Kernel validation:` diagnostic.
If the kernel supplied argument details, check the reported value against
the half-open range. An A2/A3 TMR device log also reports the failing core.
See [kernel validation reporting](../aicore-kernel-programming.md#reporting-invalid-kernel-data)
for the API and supported exit contract.

### Initialization, cancellation and retry

- Invalid ring capacities at worker initialization return Host status `-1004`.
  A failure inside TMR instance creation returns `-300204`. On hardware, the
  initialization stream can return an SDK error instead. Check the AICPU log.
- If TMR cannot reset an existing instance, it skips dispatch. The participating
  thread reports `-300205`. The result carries no previous run's header or
  kernel details. Check the arena and shared memory bindings before reuse.
- If an AICore reports an invalid startup identity during A2/A3 TMR handshake,
  the runtime triggers emergency retirement and reports `-300206`
  (preserving any earlier latched error): on decoupled runs without a handshake
  barrier, the detecting scheduler aborts immediately (and peer schedulers may
  already have dispatched earlier tasks before observing the abort), whereas on
  barrier-mode or serial runs the leader triggers retirement after joining the
  handshake barrier. Check the device log for the failing core and
  `physical_core_id`.
- A cancelled execution gate that drains before user code starts reports
  `-1013` when no other failure takes precedence. The worker may consume this
  status on teardown. A running peer can latch `400101` when another rank
  fails. Diagnose the originating rank first. CPU parent cancellation before
  task entry keeps protocol value `108`.
- A queued preparation can wait for resources (`-1006`). An independent
  preparation without a queue to resume returns `-1007` on the same bind
  refusal. If a wait returns `-1008`, retry observation of the same run.
- For an RDMA session, a rejected request with a clear completion error field
  can be retried after queue progress. Invalid bindings report `200501`.
  Exhausted completion records report `200502`.

### READY_QUEUE_OVERFLOW origins

On A2/A3, HBG Host bind returns `-100201` when the graph exceeds the queue budget. A failed Device enqueue in HBG or TMR records `200101` (runtime return `-200101`). An older record containing `104` still covers both cases. Use the bind or scheduler log to identify its origin.

- **Host bind:** one ready queue has more than 131072 reachable tasks. This is
  the supported single-queue population ceiling; larger graphs are rejected
  during bind and never reach the device. Split the graph or reduce the number
  of tasks routed to that queue.
- **Device scheduler:** a queue push found no free slot after bind accepted the
  graph. A concurrent consumer may have claimed the target slot without having
  released it. Check which queue and enqueue path failed using the available
  scheduler diagnostics. The execution status alone cannot establish graph size.
  On A2/A3 HBG an AICore that cannot retire by the deadline also produces
  `AICore retirement failed: retirement_rc=-1` when the host can read this
  run's terminal record. The primary scheduler status remains `-200101`. The
  device retirement log identifies each unreleased core. Retirement
  closes the target to new task tokens and doorbells. EXIT waits until that
  core's admitted register writers finish. Other cores receive EXIT independently.
  A pending writer or missing acknowledgement at the deadline keeps the return gate closed.

### SCHEDULER_TIMEOUT sub-classes

Scheduler timeout (A2/A3 200201, short code 100) covers several conditions. The runtime sub-classifies it on device and prints the
verdict plus locators, so you rarely need the device log:

```text
[ERROR] scheduler timeout sub_class=S1:running-stalled (detail=1) completed=0/1 \
        running=1 ready=0 waiting=0 async_wait=0 orch_done=1 stuck_task_id=0x0000000100000001 stuck_core=5
```

| Sub-class | Cause |
| --------- | ----- |
| **S1** running-stalled | AICore kernel hang, or a kernel that is merely very slow |
| **S3** ready-but-all-idle | Dispatch-ready work exists with no observed running core; inspect dispatch loop / sync-start gate |
| **S4** dependency-deadlock | dependency wiring |
| **S5** orchestrator-starvation | orchestration stuck upstream |
| **S6** async-completion-wait | All AICore subtasks of a deferred task finished, but logical completion is still pending |
| **unknown** | runtime bug / memory corruption |

The TMR counters determine the dominant observation: priority is
`running > ready > async_wait > waiting > orch not done`. `running` counts logical
tasks running on the reporting scheduler's cores. During concurrent orchestration,
TMR skips other tasks because their ring slots can be reused. After final graph
publication, `ready` counts the remaining fanin-satisfied tasks except those
in the all-FIN deferred-completion phase. It can include tasks running on peers.
With no running or ready work, `async_wait>0` is S6 even when downstream tasks
still wait on dependencies. S1 and S3 retain priority in mixed snapshots; the
separate `async_wait` count remains visible.

Async-wait accounting counts each live task slot once across mailbox handoff and
wait-list residence. It includes deferred completion awaiting consumer processing;
it does not prove an engine is still executing. S6 carries the first async-wait
task ID and `stuck_core=-1`. The device log's `ASYNC_WAIT` records describe
registered engines and conditions, or report pending mailbox messages / a busy
snapshot. A timeout observation does not establish a transport fault's root cause.
A2/A3 HBG reports `state=ASYNC_WAIT` and `scan_async_wait`, but does not use TMR's
S1–S6 timeout sub-classification. A5 HBG has a separate diagnostic path.

In TMR, the first scheduler thread to latch a progress timeout (A2/A3 200201, A5 100)
publishes the task, core, counts and stall detail together (detail last). A different thread
can already own emergency shutdown. Inspect the recorded task/core even when
the thread requesting retirement differs from the timeout reporter.

On both TMR architectures, a failure reported at AICore FIN or while polling
asynchronous completions preserves the first scheduler code and thread ID.
The reporter bitmap can include more than one AICPU thread. The detecting
thread stops before dispatching another ready task in that iteration. Use the
run's terminal record for the result and the retirement acknowledgements for
core release.

On A5 HBG, the AICPU supervisor maps the recorded AICore scheduler result to a
runtime code and preserves the first latched failure. The finalizer samples it
again after the participants finish their shutdown partitions, so an error seen
while waiting for core exit can still determine the run result. To locate that
failure, read the device's scheduler identity and `site`.

On Host, a known execution error and proof of device completion are separate.
When a submitted run still lacks completion proof, finalization retains its
storage and bindings. Once the backend has proved completion, cleanup proceeds
through its existing reference and binding checks, retaining the prior error.

If an onboard Host thread cannot attach before observing a launched run, the public
wait returns `SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE` and logs the original binding
failure. The same Worker can retry wait or finalize and deliver successful
outputs. The blocking `simpler_run()` reports the final observation when its
first wait was incomplete.

On A2/A3 and A5 simulators, joining this run's producers establishes physical
completion. A later diagnostic export exception contributes
`PTO_RUNTIME_ERR_INTERNAL`. A prior device error takes precedence. Finalization
can release the slot after the usual ownership checks. A failed join leaves
the slot held until the run's producers have been stopped.

**S1 has end-to-end fault coverage; S6 has CPU scheduler regression coverage
for deferred completion.** S3, S4, S5 and unknown have no stable public-API scene
reproducer — see [Codes with no end-to-end test](device-error-codes/untested.md).

### Host-side CANN codes

These come from the driver, not from the runtime. Unlike the codes above, a CANN
number can reach you from output we do not wrap (a driver log, a raw ACL return),
so the names are worth keeping here rather than only in
`acl/error_codes/rt_error_codes.h`.

| Code | Name |
| ---- | ---- |
| 107022 | ACL_ERROR_RT_DEVICE_TASK_ABORT |
| 207001 | ACL_ERROR_RT_MEMORY_ALLOCATION |
| 507000 | ACL_ERROR_RT_INTERNAL_ERROR |
| 507014 | ACL_ERROR_RT_AICORE_TIMEOUT |
| 507015 | ACL_ERROR_RT_AICORE_EXCEPTION |
| 507017 | ACL_ERROR_RT_AICPU_TIMEOUT |
| 507018 | ACL_ERROR_RT_AICPU_EXCEPTION — **the generic one** |
| 507046 | ACL_ERROR_RT_STREAM_SYNC_TIMEOUT |
| 507899 | ACL_ERROR_RT_DRV_INTERNAL_ERROR |
| -1 | SIMPLER_DEVICE_UNUSABLE (our own sentinel: the DeviceRunner had already marked the device unusable) |

`507018` is **generic**: several unrelated device mechanisms all surface as it.
Never conclude "deadlock" or "OOM" from it alone. `507899` and `107022` are almost
always *fallout* — scroll up for the first failure on that device. For classifying
`507018` against the device log, see the triage table in
[`running-onboard.md`](../../.claude/rules/running-onboard.md).

## Chasing it down

The guides below use the short code from the lookup tables above.

| You have | Go to |
| -------- | ----- |
| a capacity code — 1, 2, 3, 4, 11, 12 | [Capacity](device-error-codes/capacity.md) |
| a stall — 200201 or 100901 on A2/A3, 100 or 8 on A5 | [Stalls](device-error-codes/stall.md) |
| a `VEC`/`CUBE` instruction error or UB out of bounds in the device log | [AICore faults](device-error-codes/aicore-fault.md) |
| 10, 11, 103, S4, S5 or unknown | [Codes with no end-to-end test](device-error-codes/untested.md) — and it is a runtime bug |

## Minimal reproductions

The cases below use the original short identifiers. On A2/A3 the tests check
the classified return or Host log. The simulator skips the intentionally
hung kernel. On hardware its test checks both the logged timeout status
and S1 classification because a stream error can take precedence on return.

Each publicly triggerable code listed below has a live, minimal trigger in
`tests/st/runtime_fatal_codes/`. These are the fastest way to see what a code
looks like, and the shape to copy when you suspect one:

| Code | How the ST provokes it | Fixture |
| ---- | ---------------------- | ------- |
| 1 | 8 tasks in one scope with `ring_task_window=4` | `kernels/orchestration/scope_deadlock_orch.cpp` |
| 2 | One task with a 32 KiB output against `ring_heap=1024` | `heap_ring_deadlock_orch.cpp` |
| 3 | 8 nested scopes, 3 tasks each — depth ≥3 all land on ring 3 and fill it | `flow_control_deadlock_orch.cpp` |
| 4 | 128 producers into one consumer against `ring_dep_pool=4` | `dep_pool_overflow_orch.cpp` |
| 5 | `set_dependencies(nullptr, 4)` — null pointer, non-zero count | `invalid_args_orch.cpp` |
| 7 | SPMD AIV task asking for 1000 blocks | `require_sync_start_orch.cpp` |
| 8 | `get_tensor_data()` on the output of a `while(true)` kernel | `tensor_wait_timeout_orch.cpp` |
| 9 | `rt_report_fatal(...)` plus post-fatal API calls, to prove they no-op | `explicit_fatal_orch.cpp` |
| 100/S1 | An AIC kernel that spins forever | `aicore_hang_orch.cpp` + `kernels/aic/kernel_hang.cpp` |
| 101 | Kernel defers `SIMPLER_ERROR_ASYNC_COMPLETION_INVALID` into the slab directly | `kernels/aiv/kernel_async_completion_invalid.cpp` |
| 102 | Kernel registers `MAX_COMPLETIONS_PER_TASK + 1` conditions | `kernels/aiv/kernel_async_wait_overflow.cpp` |

## Adding or changing a code

Reuse the existing code when only the reporter or call site changes. For a
distinct failure, register the object and reason in
[`catalogue.json`](../../src/common/runtime_status/catalogue.json). The object
key is the first four digits. Assign an unused two-digit reason within it.
Keep published numbers and names stable. Use `null` for a condition without
a short equivalent. Include the diagnostic, first place to check and triage hint.

Prefixes 10–19 cover orchestration, 20–29 scheduling and execution, 30–39
runtime and resource management, 40–49 communication, and 50–59 diagnostics.
Reserve 60–89 for new domains and 90–99 for control states. Keep control
returns in the Host API. The reserved state families are 9001 for resource
waits, 9002 for execution waits, 9003 for cancellation, 9004 for scheduling
progress and 9005 for reclamation. No six-digit state is assigned.

Run `python tests/lint/runtime_error_catalogue.py --write` from the repository
root. Commit the generated headers, diagnostic entries and index with the
registration, the reporting site and a test for its behavior. CI checks the
generated files and compares published assignments with the PR base. The
runtime reads only the compiled tables. Unknown reports retain their value.

## References

- Public runtime and Host status values: `src/common/runtime_status/error_codes.h`
- Host print site: `.../host/runtime_maker.cpp` (`copy_back_run_outputs_impl`)
- Sub-class logic: `src/common/tensormap_and_ringbuffer/aicpu/scheduler_failure.cpp` (`classify_stall_reason`)
- End-to-end negative tests: `tests/st/runtime_fatal_codes/`
- Onboard `507018` mechanism triage + device logs: [`running-onboard.md`](../../.claude/rules/running-onboard.md)
- Timeout defaults: [`local-timeout-defaults.md`](local-timeout-defaults.md)
- Capacity DFX: [`../dfx/scope-stats.md`](../dfx/scope-stats.md)
