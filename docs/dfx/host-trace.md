# Host runtime trace markers — `[STRACE]`

A Host Swimlane shows what each thread did, which child dispatches were
in flight, and where AICPU and AICore execution fell on the same timeline.
Follow a dispatch from the parent Scheduler to the child process and back.
Use [Chip Swimlane](chip-swimlane-profiling.md) to examine individual kernels.

## Choose a collection level

Set the environment before importing Simpler and set the [logging threshold](../logging.md)
before creating workers. L0, L1 and L2 below describe Host trace detail.
A worker's level in the hierarchy and its Chip Swimlane setting are independent.

| Capture | Settings | Evidence |
| ------- | -------- | -------- |
| L0 baseline | Host log level `error`, device timing off | Measure elapsed time in the application with tracing disabled. |
| L1 overview | Host `timing` (default), `SIMPLER_HOST_TRACE_LEVEL` unset | Major work and waits on the instrumented threads, dispatch lifetimes, call lifetimes, handoffs and selected instants. |
| L2 detail | Host `timing`, `SIMPLER_HOST_TRACE_LEVEL=2` | The same L1 intervals with extra Scheduler phases, argument checks, address resolution, completion and cleanup detail where available. |

For A5 Stream tracks add `SIMPLER_DEVICE_STRACE_ENABLE=1` to L1 or L2.
Keep logs through clean shutdown to capture all four clock samples per card.
A mixed swimlane capture requiring clock alignment also requests device
timing. Without it, Host call and runner lifetimes still show elapsed time.
A baseline without device timing cannot report the device counter gap.

The compile-time gate is `SIMPLER_HOST_STRACE` in
`src/common/task_interface/profiling_config.h`. When compiled in, Host
records use the live TIMING gate. WARN, ERROR or NUL disable Host tracing
even with `SIMPLER_HOST_TRACE_LEVEL=2`. Use the same input and driver
boundaries across levels to measure collection overhead. [L2 timing](l2-timing.md)
describes the per-invocation metrics.

## Collection principles and overhead checks

Use L1 to locate trends, overlap and unexplained gaps. Use L2 to subdivide
the work already visible in L1. Confirm performance changes with tracing
off. Report overhead and variation for both the application and the
affected interval. A stable application time can hide a large change
to a stage overlapped by device work.

Check the capture gate before reading trace-only clocks or constructing
attributes. Collect bounded records with existing execution identities.
Keep waits, timeouts, resource ownership and error handling independent of
capture. Defer presentation to the exporter. Report dropped records and
avoid counting nested intervals twice.

### Validate the measurement

Use the same inputs, warmup, devices and result boundaries. For the default
onboard comparison leave `ASCEND_GLOBAL_LOG_LEVEL` unset. The
[severity mapping](../logging.md#onboard-aicpu-severity-is-cann-owned)
preserves warnings when enabling TIMING.

| Host threshold | CANN threshold | Timing | Purpose |
| -------------- | -------------- | ------ | ------- |
| ERROR | ERROR | Off | Measure application performance |
| WARN | WARN | Off | Control for the underlying logging level |
| TIMING | WARN | L1 | Capture the timeline with warnings still visible |

- TIMING minus WARN measures the combined cost of Host trace capture,
  ordinary TIMING logs and any enabled device timing. Both runs use CANN
  WARN by default. Even with device timing off, A5 HBG logs the Calendar
  completion barrier count at TIMING and suppresses it at WARN.
- To isolate Host capture, keep the Host threshold at TIMING and the
  CANN threshold at WARN. Disable device timing in both runs and compare
  otherwise identical builds with `SIMPLER_HOST_STRACE=0` and
  `SIMPLER_HOST_STRACE=1`. Keep ordinary TIMING logs enabled in both.
- Compare TIMING with ERROR to measure the total cost of changing the
  configuration. WARN versus ERROR shows how much changes without tracing.
- For an interval that the application cannot expose, keep identical
  endpoint probes in all runs and label the comparison diagnostic.
  Measure absolute application performance separately without probes.
- Running ERROR, WARN, TIMING, TIMING, WARN, ERROR gives both comparisons
  the same two TIMING runs. Report each control separately and retain
  outliers. Record any explicit overrides.

## Where the records go

The host logger writes to stderr until an output run enables file logging.
Worker then binds the whole process tree to one stable transient directory,
`${TMPDIR:-/tmp}/simpler-host-logs-<root-pid>-<uuid>/`, and each process writes
`host.<pid>.log` there. Every later capture in that Worker session reuses the
same spool, so deleting an earlier `CallConfig.output_prefix` cannot break the
writer. The root process removes the spool at normal interpreter exit. Until it
is bound, records stay on the console. An embedding that needs a persistent
complete trace may explicitly call `_set_host_log_directory(path)` before the
first output run; the automatic binder preserves an existing destination.

After successful execution and validation of an HBG Chip Swimlane level-3/4 capture with Host
recording armed and finished and an output prefix, native finalize
flushes the executing process's log and exports a capture-local
`host_clock_alignment.<pid>.log` beside the raw swimlane file, before completion
is published. Level 4 enables Host records automatically; level 3 requires the
independent `SIMPLER_HBG_HOST_PHASE_RECORDS_ENABLE=1` switch and an output prefix.
This works for direct L2 and forked ChipWorker runs without SceneTest. The file
contains only the current invocation's original alignment spans and is not the
cumulative logger destination. It requires TIMING-or-finer logging. While the
process is alive, use the session spool's `host.<pid>.log` files for ordinary
messages or the complete Host call tree; prebind an explicit directory when that
complete trace must survive process exit. The AICPU-launch marker is a TIMING Host-clock point sampled immediately
before the launch API call (`dur=0`, `depth=2`), not a Device-start or
launch-completion timestamp.

For automatic L3 swimlane conversion, SceneTest selects each Rank's paired
invocation and the parent dispatch spans from these complete logs. It writes
Rank-local `host_trace_<pid>_<inv>_<publication>.log` files and a shared
`host_trace_<output-stem>_<publication>.log`
beside the merged trace, then records relative paths in each
`dispatch_identity.json`. Only selected `[STRACE]` records enter these derived
files; ordinary messages remain in the session logs. The derived files allow
the capture directory to be reopened after the transient session logs are removed.
Each publication writes new files before updating the identities, so a failed
retry leaves the previously linked logs intact. All Ranks in a publication
record the same `host_trace_publication_id`; offline conversion refuses mixed
publications, while older captures without this field remain readable. If the
merged JSON cannot be written, the identities revert to their previous links.
Manual `--host-log` conversion reads the specified logs without publishing
derived paths. If the parent dispatch span is unavailable, the converter still
merges Rank timelines, saves the available Rank Host records, and marks
`metadata.parent_dispatch_status=missing`. The same Rank-only result is used
when matching parent spans come from multiple PIDs and cannot be attributed
without guessing.

**The destination belongs to the logger, not to a record.** Everything that logger
writes follows it: `LOG_*` records, `[STRACE]` spans, the `host-orch phase=`
cost-share summaries, and the spans Python emits through
`unified_log_host_span`. Nothing declares an intent and no record kind is treated
specially, so there is no state in which part of a run's log is in one place and
part in another. The first non-empty session or explicit directory in a process
wins, and it is the destination rather than a preference: a record the file cannot take — a path
that does not fit, a failed open, a failed write — is dropped and counted, not
relocated to stderr. That is what keeps "the log is complete" and
"`dropped_record_count` is zero" the same statement. stderr is the destination
only while no directory is bound.

**Python's own log records are part of this stream too.** Seeding the native
threshold installs a handler on the `simpler` logger that forwards each record
through `unified_log_*`, so a Python `logger.warning(...)` carries the same
envelope and the same clock as a C++ record and lands in the same place. It also
still reaches the root logger, because propagation is left alone — that is what
keeps a console readable and `caplog` working, and it makes the console a view of
the log rather than a second half of it. Records logged before a worker is
initialized have no handler to forward through yet and stay on the root logger.
See [logging.md](../logging.md).

Each process has one background writer and a 4096-slot queue shared by
all bound modules. A producer records its own timestamp and thread identity,
then copies the span fields into a slot. The writer escapes the fields,
formats a line of up to 512 bytes and appends it to the process file or
stderr. A producer can return, exit or unload its module without retaining
any of the submitted data. Ordinary messages enter the same queue as text.
Hierarchical startup writes synchronously until the final local worker
fork. On Linux, the writer requests `MADV_DONTFORK` for its private slot
array. This keeps a later helper fork from write-protecting the initialized
queue pages. If the kernel declines the request, logging still works but
the next write to each page may incur a minor fault.

If the queue fills or a claim fails, the producer counts the drop and
continues. Encoding and output failures also count as drops. A quiescent
boundary reports increases in `[HOSTLOG_DROPS]`. A log with drops may have
incomplete intervals. Worker shutdown and the worker child's
`_exit_after_host_log_flush()` wait for accepted records and report pending
and dropped counts on timeout. Code that calls `os._exit()` directly must
flush first if it needs pending records.

## Reading a run back

Every record carries its own `pid`, so the tools take several inputs and
concatenate them, and a directory expands to the `host.*.log` files inside it:

```bash
python -m simpler_setup.tools.host_trace <host-log-directory> -o swimlane.json
```

## Marker grammar

Every host log record starts with a `CLOCK_MONOTONIC` nanosecond timestamp:

```text
[mono_ns=<ns>][T0x<thread>][<level>] <func>: ...
```

The Perfetto axis remains monotonic. Records tagged `clk=dev` use the separate
device-clock domain described below.

One line per record. A timed scope emits on exit
(`src/common/log/include/common/strace.h`):

```text
[STRACE] v=1 pid=<n> tid=<n> inv=<n> hid=<hex> depth=<n> name=<dotted> ts=<ns> dur=<ns> [k=v ...]
```

| Field | Meaning |
| ----- | ------- |
| `v` | format version; the parser branches on it. Lets device-side markers align later by reusing the prefix + adding fields. |
| `pid` `tid` | process / thread id — L3 parent and each L2 child are distinct pids, so they land on separate lanes. |
| `inv` | 64-bit process-wide `simpler_run` invocation id (allocated from an atomic, so `(pid, inv)` is unique even across concurrent calls) — **a grouping key only** (gathers one call's spans), NOT a token index. Set once per call. |
| `hid` | callable content hash (ELF Build-ID 64), stable across slot reuse / processes / runs. The parser buckets by `hid`; the most-frequent bucket is decode (one invocation per token), a once-seen bucket is prefill. |
| `depth` | thread-local nesting depth (`++` on enter, `--` on exit). `strace_timing` uses this for the invocation tree. Host Swimlane uses time containment on real threads and explicit links on logical tracks. |
| `name` | dotted span name (self-locating even without the tree). |
| `ts` `dur` | Start and duration in ns. Host scopes use `CLOCK_MONOTONIC`. For `clk=dev`, the offset is relative to one invocation. Use [absolute cycle boundaries](#comparing-device-spans-across-runs) for gaps. |
| `k=v ...` | optional per-span attributes (e.g. `ntensor=4`); a parser that doesn't recognize one ignores it. |

Program Chip Swimlane saves the root `chip.run` span's `(pid, inv)` in
`metadata.collection.host_invocation` when Host timing is enabled. This pair
identifies the call even if a successor launches before the prior call's
diagnostics reach disk. A Kernel replay has no new Host call. Each execution
has its own `metadata.collection.execution_end.sequence` within the device
execution service.

A `chip.run.joined_launch` span belongs to the successor. Its `p_inv`
attribute names the predecessor in the same process. Join the two roots by
`(pid, p_inv)` and `(pid, inv)` respectively. A fresh prepare attempt has a
new invocation even if the scheduler retries the same lease.

Span names and attributes percent-encode control bytes and record delimiters.
They are length-capped (with `~` marking truncation) so each marker remains a
single atomic pipe write even when forked workers share captured stderr.
`strace_timing.py` decodes both on the way back in, so a consumer reading its
output sees the original text; a consumer reading the raw log does not.

### Track and handoff declarations

Placement comes from the captured boundaries and optional attributes. A name
can change without changing the layout. Use the [Python API](#emitting-your-own-spans-with-simplertrace)
for application instrumentation. These fields describe the native records.

| Attribute | Meaning |
| --------- | ------- |
| `hz`, `hn` | Consistent display names for the process and its physical thread. Underscores become spaces. |
| `ht=TRACK` | A measured lifetime on a logical track scoped to the process. Without it, an ordinary scope stays on the emitting thread. |
| `hi=ID`, `hp=PARENT` | Identify a lifetime and its enclosing lifetime on the same track. Independent roots may overlap. |
| `hs=1` | Declare the whole logical track serial. Independent intervals must be disjoint. |
| `hb=TRACK:ID`, `he=TRACK:ID` | Start and end an asynchronous lifetime at the respective records' **start** timestamps. The two records may be emitted on different threads of the same process. |
| `hk=m`, `hk=i` | Anchor only, or visible thread instant, respectively. Ordinary zero-duration timing points without a flow remain in metadata. |
| `ho=TOKEN`, `hf=TOKEN` | Outgoing and incoming handoff. Use one globally unique token per pair. A comma-separated list can describe multiple pairs. |

Keep tokens compact. The line writer has fixed capacities of 64 bytes for
the name and 192 for the attributes, including terminators. IDs are opaque
strings and retain leading zeros. Each begin/end key must be unique across
the capture within its process and track. Use a separate token for each
new lifetime, including after worker restarts.

## Span tree

The native invocation tree groups stages by `(pid, inv)`. The Host Swimlane
shows the executing threads and the elapsed Host call separately. Onboard
execution can overlap preparation of another invocation.

| Measurement | Boundaries |
| ----------- | ---------- |
| `chip.run` | Native preparation through final cleanup, including elapsed time between API calls. |
| `chip.run.native_prepare` | Native preparation including binding, Image publication, input staging and preparation of launch data when required. |
| `chip.run.bind` | Build current bindings. TMR can include `args` and `prebuilt`. HBG can add [bind phases](hbg-bind-phases.md). |
| `chip.run.bind.orch` | HBG prepares the graph and execution image in separate timed intervals, excluding resource waits and H2D. |
| `chip.run.launch` | Host work to launch the prepared execution. |
| `chip.run.runner_run` | Elapsed runner lifetime from submission through drain. Its parent on the logical Host Call track is `chip.run`. |
| `chip.run.runner_run.device_wall` | AICPU RunWall, measured in device time. |
| `chip.run.runner_run.device_wall.entry` | First Simpler AICPU callback entry to the first call to `aicpu_execute`. |
| `chip.run.runner_run.device_wall.execute` | First call to `aicpu_execute` through the last return. |
| `chip.run.runner_run.device_wall.exit` | Last return from `aicpu_execute` to the last pre-return timestamp across all callbacks. |
| `chip.run.runner_run.aicore_wall` | A5 HBG AICore work window measured in device time. |
| `chip.run.retire_execution`, `chip.run.finalize` | Onboard retirement after successful completion observation and native result finalization. Paths vary with the caller. |

`chip.run.prepare_execution` brackets the platform runner's
`prepare_execution` call, including early failures. It shares the native preparation stage with `chip.run.bind` and `chip.run.publish_image`.

| In the span | Not in the span |
| ----------- | --------------- |
| Device init, run-result storage, AICore register tables, the AICPU topology probe, orchestration-SO resolution, launch argument preparation and the initial H2D of worker handshake data when needed | Earlier steps include native-run admission, compatibility checks, thread attachment, resource provisioning, `prepare_launch_shape`, `bind`, `publish_image` and `stage_inputs`. Caller-owned snapshot upload, launch and device execution follow the span. |

`chip.run.prepare_execution` measures host **wall time**, including any blocking
copies and driver calls. The sim platform emits the same span for simulated
register blocks, orchestration-SO resolution and sim AICPU setup. Simulation
omits H2D and driver calls, so compare durations within each platform.

For onboard HBG, `chip.run.bind.image_stage` runs inside
`chip.run.publish_image` and measures host staging. When an A5 caller-owned
run uses a private snapshot, the upload and wait occur **after**
`chip.run.prepare_execution` returns, still inside prepare. See
[HBG bind phases](hbg-bind-phases.md) for the full-packet path and replay timing.

Both runtimes support the optional `device_wall` span. Onboard it covers all
Simpler AICPU callbacks, including those filtered out at entry. Its
[entry, execute and exit](device-phases.md#entry-execute-and-exit) spans are available
on hardware when device timing yields valid, positive intervals.

The Host emits `clk=dev` with a [phase declaration](device-phases.md#fixed-phases-implemented)
on RunWall and each measured child. Both `--tree` and the Host timeline use
the declared parent and label. The timeline projects each child's offset
from its own RunWall onto its declared track. TMR can run Orch and Sched
concurrently on separate tracks. Both runtimes report
[Sched on the AICPU](device-phases.md#scheduler-window). HBG shows
[Host Orch](hbg-bind-phases.md#host-orchestration-time) on the preparing
thread. Each interval retains its own start and duration.

With device timing enabled, A5/A6 HBG also emits
`chip.run.runner_run.aicore_wall`, shown
as `AICore` by `strace_timing --rounds-table`, independently of Chip Swimlane collection.
Each core records its first actual business-kernel begin and its latest
business-kernel end, after the output store barrier. The chip window is
`max(end) - min(start)` across participating cores. It includes scheduling gaps
and dependency waits between those endpoints, and excludes startup before the
first kernel and retirement after the last kernel. Skipped predicates and
tasks without a callable do not contribute endpoints.
The endpoints are written back once per core and reduced only after all cores
retire. Two zero endpoints identify an idle core and are excluded; an incomplete
or reversed pair, or a wholly idle run, suppresses the metric. This fixed-size result
uses the common device-timing readback, with no per-task records or rotation.
Its marker has `clock_source=aicore` and a zero-relative origin: do not align
that origin with the AICPU phases or subtract their start timestamps.

### Comparing device spans across runs

A device span's `ts` is rebased on its own invocation's origin, so it orders
spans *within* one run and says nothing about the interval *between* two runs.
`device_wall` therefore also carries its raw bounds:

| attribute | meaning |
| --------- | ------- |
| `dev_id` | the device these ticks were stamped on; ticks from different devices are not comparable |
| `dev_start_cycle` | Earliest Simpler AICPU callback entry, in sys-counter ticks |
| `dev_end_cycle` | Latest timestamp just before a Simpler AICPU callback returns, in the same unit |
| `dev_cnt_hz` | Tick rate for both bounds (50 MHz on A2/A3, 1 GHz on A5 and A6) |

The ticks come from `get_sys_cnt_aicpu()`, which reads the free-running
`CNTVCT_EL0` **rescaled into the `PLATFORM_PROF_SYS_CNT_FREQ` unit**
(`sys_cnt_now_ticks()`: `cntvct * PROF / cntfrq_el0`, an identity on real
silicon where the two agree). So `dev_cnt_hz` is the divisor — **not**
`cntfrq_el0`, which differs from it wherever that identity does not hold. The
rescaled counter is a monotone function of `CNTVCT_EL0` and is never reset per
run, so consecutive runs' ticks are directly comparable and the device-side
inter-run gap is

```text
gap = (dev_start_cycle(N+1) - dev_end_cycle(N)) / dev_cnt_hz
```

This gap includes platform work between the two callback windows. Use the
platform task timeline to separate launch and return overhead from time
between tasks.

**Difference the ticks, then convert.** Converting each bound to ns first rounds
both ends and can consume a sub-microsecond gap entirely. `sys_cnt_elapsed_ns()`
in `aicpu/device_time.h` is that operation with the overflow guards already in
place. `RunWall` has `ts=0`. Onboard subphase offsets include the time from the
earliest callback entry to each subphase. Comparability
holds within one device and one counter epoch — it says nothing across a device
reset, and these ticks are never comparable to the host clock. Both bounds read
back as 0 when the phase went unstamped, which also covers the misconfigured
counter (`cntfrq_el0` unset makes every stamp 0, so no interval is derived from
it rather than a bogus one). The onboard platform emits them; the
sim platform derives `device_wall` from `steady_clock` and emits `ts`/`dur` only.

Native preparation allocates one `inv`. Launch, progress and finalization
reuse that identity when emitting records. Thread scopes close at API
boundaries. The stored `chip.run` and `chip.run.runner_run` lifetimes can
extend across calls and threads. The runner can finish while the caller
still owns the result handle.

## Host scheduler spans

The leading word identifies the worker level. The same orchestration and
Scheduler code emits `node` (L3), `network1` (L4), `network2` (L5) or
`network3` (L6). See the [worker hierarchy](../../python/simpler/worker_level.py).
The following table lists L1 work in the parent process, with `<level>.`
omitted from names unless indicated.

| Thread | Records | Work |
| ------ | ------- | ---- |
| Orchestrator | `prepare_run`, `graph_build`, `close_submission` | Prepare the invocation, execute the Python callback, close the scope and submission. A resident callback can contain multiple Groups and result waits. |
| Orchestrator | `submit`, `group_check`, `group_stage`, `group_dependencies` | Construct tasks, validate Group operands, populate the shared template, resolve producers and post registration. |
| Scheduler | `register_dependencies` | Attach edges and report the task's state and remaining producers. |
| Scheduler | `dispatch`, `frame_submit`, `activate` | Hand a task to a child, publish a local frame or activate a prepared frame. |
| Scheduler | `complete` | Handle a terminal child result. Its start ends the parent-observed dispatch lifetime. |
| Scheduler | `scheduler_loop` | One iteration with endpoint progress, completions, commands or dispatches. It may serve several runs and carries no run key. |
| Calling thread | `task_wait`, `worker.wait_result`, `worker.finalize_result` | Wait for a task, wait for the root handle's native verdict or finalize the handle, depending on the API path. |

One registration serves the whole Group. Use the parent process, level,
`run_id` and `task_slot` to inspect a submission. `READY` permits entry into
the ready queue, `PENDING` requires a producer release and `FAILED` records a
failed producer. `live_fanins` counts remaining producer releases. An eligible
task still needs worker capacity before dispatch.

| Scheduler loop attribute | Meaning |
| ------------------------ | ------- |
| `progress` | At least one worker endpoint or subworker changed state during the pass. |
| `drained`, `drain_ns` | Count and elapsed time of draining completion events. |
| `commands`, `command_ns` | Count and elapsed time of executing and releasing the command batch. |
| `dispatched`, `dispatch_ns` | Handoffs and time in the dispatch pass, including checks without a handoff. |
| `spins` | Empty iterations accumulated since the last recorded iteration. |

L2 places `endpoint_progress`, `drain`, `commands` and `dispatch_pass`
inside the same loop where those phases have positive duration.
`endpoint_progress` includes transport polling and lock acquisition.
L2 also adds `root_wait` on the waiting thread and a logical `Retirement`
interval from terminal notification through `release_run`. The latter can
span work on several threads. Count nested time once.

An iteration that only polls unchanged state emits no interval. The
Scheduler can sleep when no worker is busy. The span begins after waking
and taking the command batch. A gap can include empty polls, scheduling
delay or sleep. The spin count gives no duration for any one poll.

The word is resolved once per process, from its Worker's level, and the **first
binding wins**: a `SpanScope` keeps the name pointer it was handed, so a process
that inits Workers at two levels keeps the first one's word and logs a warning
rather than relabelling spans that are still open. One process therefore carries
one vocabulary — which is what makes an L4 run readable, since its own spans say
`network1.` while each of its L3 children says `node.`.

A `role=worker` attribute can identify a target worker while the Scheduler
executes the operation. Read the recorded OS thread for attribution.

The spans reach the logger over the fixed POD `SimplerHostSpan` ABI in
`common/host_span.h`. `_task_interface` compiles the host logger directly, so
there is no nullable sink and host-span support cannot disappear because a
separate logger DSO was absent. Every other host consumer also compiles a
private logger implementation, then binds it to the
`SimplerHostLogState` owned by `_task_interface`. The hierarchical parent seeds
that state before `fork()`; a chip child re-seeds its inherited copy and passes
the same pointer to every runtime module it loads. The threshold and one-anchor
coordination are therefore shared within each process without relying on
`RTLD_GLOBAL` logger symbols. A private logger is silent before that binding;
afterward its enabled query follows the shared Host threshold on every span.

## `ext.` — spans from outside simpler

A public trace producer writes names of the form `ext.<producer>.<span>`.
The default producer is `app`. Choose a producer name containing letters,
digits, underscores or hyphens. A span name may have several dotted parts.
For example, `ext.foo.node.dispatch` belongs to `foo`. It cannot stand in for
a Scheduler dispatch. External spans appear in Host Swimlane and are excluded
from the TPOT, rounds and invocation-tree tables. A thread with only one
external producer can carry its name.

## Emitting your own spans with `simpler.trace`

Use a thread scope around work that starts and ends on the current call stack.
Use an instant to mark the point at which a value becomes readable. Choose
a logical track for a request that can overlap other requests or finish on
another thread of the same process.

```python
from simpler import trace

requests = trace.producer("foo").track("requests")

def submit():
    requests.begin("request", 42)
    with trace.span("publish", flow_out="abc"):
        publish_request(42)

def consume():
    with trace.span("accept", flow_in="abc"):
        consume_request(42)
    trace.instant("ready")
    requests.end(42)
```

Here `42` pairs the two request boundaries on their logical track.
`abc` pairs the start of publication with the start of acceptance.
Choose fresh IDs for each request and each handoff. Flow tokens are
global to one capture, including across processes. An arrow documents
that handoff only. For explicitly nested logical spans, declare the parent
with `span_id` and the child with `parent`.

```python
with requests.span("batch", span_id="batch7"):
    with requests.span("fill", parent="batch7"):
        fill_batch()
```

Pass `serial=True` to `track` for a resource whose independent intervals
must be disjoint. Use letters, digits, dots, underscores and hyphens for
track names and tokens. A `trace.span` can also decorate a function. The wrapper uses the native Host clock and logging gate. Check `trace.enabled()` before building expensive
attributes. The invocation fields `inv`, `hid` and `depth` are zero for
external events. Keep application correlation in its own attributes. See
[the Python implementation](../../python/simpler/trace.py) for accepted fields.

## Reading the markers with `strace_timing` and `host_trace`

Use the [Host Swimlane skill](../../.claude/skills/host-swimlane/SKILL.md) to
choose the capture scope and verify multi-device traces.

```bash
# TPOT table (per-callable, decode = most-invoked hid bucket)
python -m simpler_setup.tools.strace_timing path/to/host_or_device.log

# Per-callable stage tree with median timings
python -m simpler_setup.tools.strace_timing path/to/log --tree

# emit the L3/L4 host scheduler timeline on real OS pid/tid lanes
python -m simpler_setup.tools.host_trace path/to/log -o host_swimlane.json

# ... and subdivide the bind stage with a runtime's own per-event records
python -m simpler_setup.tools.host_trace path/to/log -o host_swimlane_detail.json \
    --host-phase-records outputs/<case>/host_phase_records.jsonl
```

`strace_timing` groups by `(pid, inv)` and buckets calls by `hid`. All three
summaries count only groups with a `chip.run` root. Registration and proof
records outside a call remain available in the raw log.
The default table reports mean durations. The tree reports the median of
each stage's recorded samples. It resolves dotted Host names across the
callable so a missing Host ancestor in one call does not split the samples.
Device parents (`dp`) must be present and valid in the same call.
Use `host_trace` for the individual calls in [Perfetto](https://ui.perfetto.dev).
The timeline keeps the recorded call and runner intervals visible alongside
any detailed Host stages.

### Process-organized HostTrace

Use `host_trace` to inspect a Serving capture across Engine, L3 and L2 processes,
including collector detail, chip envelopes and submission-identity handoffs.
The same command accepts standalone L3/L4 scheduler logs or standard input (`-`).
Select a slice to see its original STRACE name, attributes and thread ID.

The supported Serving workflow uses logs and sidecars from one capture session
on one Host clock. Host logs provide native run/invocation IDs, runtime spans,
and lightweight device timing. Host phase-record sidecars add orchestration and
recorder detail. Serving interval sidecars provide Engine/input stages; the
submission sidecar is required to answer which native run belongs to an Engine
step. A shared run number from an `ext.<producer>.*` event belongs to that
producer's namespace and does not establish a runtime association.

Export Host logs and optional collector sidecars into one Perfetto JSON:

```bash
python -m simpler_setup.tools.host_trace server.log host_logs/ \
    --runtime host_build_graph --native-pid 3000 --run-id 718 --run-id 719 \
    --host-phase-records run718/host_phase_records.jsonl \
    --host-phase-records run719/host_phase_records.jsonl \
    --supply-records engine.jsonl --supply-records worker.jsonl \
    --step-run-records step-run-engine.jsonl --step-run-records step-run-worker.jsonl \
    -o HostTrace.json
```

Only logs and a fresh output path are required. `--runtime` records the
runtime in metadata. `--buffer-detail omit` hides buffered phase intervals.
`--run-id` is repeatable and selects native run IDs. Across cards, every
selected pipeline identity needs dispatch evidence from one parent PID.
`--native-pid` restricts the native roots to one process when run IDs
overlap. The export retains surrounding Host context in the selected time
window. Keep a full trace to check endpoints outside a selection.

### L1 Host Swimlane

Each PID groups its physical threads with any declared logical tracks and
measured hardware execution. The same rules apply at every Worker level.

| Track | What it measures | How to read it |
| ----- | ---------------- | -------------- |
| OS thread | A measured call, wait or instant on its real PID and TID | Nested intervals share the thread. A parent includes its children. Time also includes descheduling. |
| Child dispatch, per worker | Start of parent `dispatch` to start of matching `complete` | Several tasks can be in flight. The interval includes queueing, child work and the return to the Scheduler. |
| Host Call | Native `chip.run` lifetime with `chip.run.runner_run` nested inside on both hardware and simulation | The caller can wait for a result while execution is still in progress. |
| AICPU Stream | AICPU RunWall on each device, with measured Entry, Execute and Exit inside it | Compare the previous RunWall end to the next RunWall start. |
| Runtime tracks | AICPU Scheduler for TMR and HBG, plus AICPU Orchestrator for TMR | Compare overlapping role windows within the same Execute interval. |
| AICore Stream | First recorded kernel start to last recorded output fence, including internal gaps | Compare successive AICore windows on the same device. Use Chip Swimlane for internal detail. |

A thread has one lane. A crossing pair of thread scopes is a capture error.
Move asynchronous work to a declared logical track at its source. Within
each logical track the exporter places independent roots in start order
on the first free adjacent lane, adding a lane only if every lane is busy.
Fully contained independent roots also need separate lanes. Explicit children
stay with their parent. An interval can reuse a lane as soon as the previous
one ends. A serial Stream rejects overlapping roots. The measured start and
end times stay unchanged.

Incomplete or ambiguous begin/end pairs are listed in
`metadata.host_views.omitted_intervals`. A measured logical child without
its parent retains its own interval and a `missing_parent` flag. Duplicate
interval IDs, children outside their parent or overlapping siblings on a
declared stack are invalid. A thread's work cannot be reconstructed by
adding logical lifetimes.

#### Follow one dispatch

An ordinary L3 callback may submit a Group for one run. A resident L3
callback can submit many Groups under one run ID. Select a Group member
by parent PID, run, task slot, member index, worker and dispatch ID.
A dispatch ID may repeat on another worker. Direct calls with run ID zero
use the native invocation number in their labels.

For a local L3 mailbox, follow the two recorded handoffs.

1. The parent starts `node.dispatch`. The child's `chip.read_request`
   decodes the frame and releases it. `chip.group_read` measures Group
   template decoding when present. `chip.submit_request` covers submission
   in the child, including `chip.prepare_arguments` on the applicable path.
2. The child records `chip.publish_result` immediately before publishing
   the terminal mailbox state. The parent begins the `node.complete` scope
   after reading the state and checking the outcome. The interval between
   these points includes publication, polling delay and any intervening
   parent work. The Scheduler still has to process the completion.

Edges use the starts of the named records. The exporter connects unique,
forward handoffs via `ho` and `hf`, including endpoints on separate
processes. Select a slice to see the evidence and connected IDs. Missing,
ambiguous, reversed or cyclic equal-time links appear in
`metadata.host_flows.omitted_edges`. Matching numbers or adjacent timestamps
alone do not create an arrow.

#### Refine an L1 interval with L2

L2 keeps the same L1 boundaries and adds nested detail on the thread
performing each operation. It can separate `chip.check_arguments` from
`chip.resolve_addresses` and split a busy Scheduler pass into phases.
On A5/A6 HBG, Scheduler State Build (`chip.run.bind.calendar`) contains
Calendar Plan (`chip.run.bind.calendar.plan`) and the detailed stages for
the selected execution path. A phase absent from that path has no interval.

For additional HBG records set `SIMPLER_HBG_HOST_PHASE_RECORDS_ENABLE=1`
and use a unique output prefix per rank and invocation. Keep TIMING
enabled and bind a persistent log directory before the first output run.
`SIMPLER_HBG_BIND_BREAKDOWN_ENABLE=1` controls separate bind statistics.
Neither HBG switch is required for basic L2 detail. Keep Chip Swimlane
off when comparing Host collection levels alone. Selected phase passes
with dropped records are rejected.

#### Four clock samples per A5 device

The worker records two timing events after initialization and two during
clean shutdown. Each `chip.clock_sample` gives Host monotonic timestamps
immediately before recording and after observing the event, plus the
device timestamp in microseconds. The capture adds no per-dispatch clock
commands. Keep the process logs and any stderr from before the log directory
was bound.

For device time D converted to nanoseconds, each sample bounds the offset
from device to Host by `[before_ns - D - 1000, after_ns - D + 1000]`.
The extra microsecond accounts for timestamp resolution. The exporter
intersects the four bounds with the Host launch, runner and verified Stream
completion observations on that card. Both streams use the midpoint of
the same interval. `metadata.chip_execution.devices` reports
`clock_sample_count`, `calibration_status`, the full feasible width
(`placement_uncertainty_ns`) and the maximum distance from the displayed
time to either bound (`placement_error_bound_ns`). The mapping assumes a
constant offset over the capture.

Missing, incomplete, invalid or contradictory samples leave a visibly
uncalibrated placement at the earliest feasible Host bound. A complete
envelope requires a Host call, runner, AICPU launch and RunWall with
absolute cycles. The AICore interval additionally requires valid bounds
at the same counter frequency. Select RunWall in Perfetto to see
`unplaced_device_spans` when the capture contains child records that the
timeline could not place. The field lists their marker names relative to
`device_wall`. For example, Entry and Exit without phase declarations
appear as `entry, exit` in the details. The exporter keeps the raw records
in `unalignedDeviceSpans` and never guesses their tracks from their names.
Same-card gaps come directly from cycle differences.
For comparisons across cards include each card's placement error.

#### Trace a result back to its caller

Start at the chosen AICore or AICPU window end. Follow the same member
across the real threads and handoffs. The following intervals may overlap
other work and depend on the completion path.

| Recorded Host work | Meaning |
| ------------------ | ------- |
| `chip.run.observe_completion`, `wait_aicpu_stream`, `wait_aicore_stream` | An explicit observer checks the selected Streams. Each wait measures Host time inside that check. A late observer can encounter later work already on the Stream. |
| `chip.run.retire_execution` | After positive completion observation, retire execution, finish bindings and return the runner claim. Empty polls produce no retirement scope. |
| `chip.run.finish_bindings`, `copy_staged_outputs`, `copy_direct_outputs` | Copy available staged outputs into the caller's Host buffers or perform direct output copies on that path, then release bindings. Staged Host memcpy measures only the final copy into the caller's buffers. |
| `chip.release_execution_credit`, `chip.run.finalize` | Return execution capacity and finalize the native result. The handle can still own the result after execution capacity returns. |
| `chip.deliver_result`, `chip.observe_result`, `chip.publish_result` | Inspect the native result for failure, perform remaining child cleanup and publish terminal state. |
| `node.complete`, `node.task_wait`, `worker.wait_result`, `worker.finalize_result` | Process child completion, resume a task waiter or finish a root handle on the relevant calling thread. |

L2 can add `chip.run.wait_event`, `chip.run.apply_output_buffers`,
`chip.run.unbind` and `chip.run.collect_feedback`. The last one concerns
the runtime's scheduling feedback and may post background work.
For the time when the application actually reads the result, place an
instant at that access. Scheduler receipt alone gives no such timestamp.

Report uncovered time explicitly. On one thread subtract the union of
measured child intervals clipped to the parent. Between threads measure
only the interval between identified endpoints. Empty polls, descheduling,
uninstrumented code and lost records can all produce visible gaps. The first
comparison with a Stream inherits that device's placement error.

#### Serving correlation

The launch-to-completion windows in `metadata.host_async.runs` supply
identity evidence for Serving overlays. They require a matching parent
dispatch, an AICPU launch point and one completion. If siblings share the
same pipeline identity, `chip.read_request` can disambiguate the task slot
and member index. These windows never set the bounds of a measured slice.

Serving collectors can supply JSONL intervals with `name`, `pid`, `tid`,
`start_ns`, `end_ns` and producer attributes such as `step` or `step_id`.
All boundaries use Host CLOCK_MONOTONIC nanoseconds. Supply intervals match
existing blocks by PID, TID, original name and exact absolute boundaries;
missing intervals intersecting the selected observation window are restored.
Zero-duration records remain metadata points. The window selects observations;
it does not establish step/run correspondence.

Serving step/run labels require explicit submission evidence. At decode
submission, record the prepared batch's `prepared_step_id` and the run ID from
the returned native handle, preserving the PyPTO dispatch ID separately. The
Engine records its originating `StepCommand.step_id` under the same session.
A `step_run_submit` record contains `session_id`, `step_id`, `l3_pid`, `run_id`,
`native_worker_namespace` and `pypto_dispatch_id`; an `engine_step` record
contains `session_id`, `engine_pid` and `step_id`. These sidecars are supplied
by the Serving collector. The exporter does not infer their contents.

Matched blocks display `step685 / run718`. Association uses recorded identities;
timestamps and numeric differences never select a corresponding step. L2
observations inherit the association through their full native identity and
recorded L3 completion observer. Conflicts are rejected and unmatched blocks
keep their original label. A step with several explicitly recorded runs lists
them together.

Re-export the original logs with updated sidecars when submission evidence
changes. A supplied interval can carry explicit handoff tokens. A Serving
label alone adds no flow. Record a result observation at its source if
Engine wait or application access matters.

`--host-phase-records` matches a recorded HBG pass to `chip.run.bind`
by PID and native invocation. A segment already present in STRACE is kept
once with its original attributes. See the [HBG profiling levels](../../src/a2a3/runtime/host_build_graph/docs/profiling_levels.md)
and [bind phase reference](hbg-bind-phases.md).

## Async pipeline proof

The phased native lane claims that run N+1's preparation runs *concurrently*
with run N's device execution. That claim is checkable from a captured log
without any new marker family: the windows are already in the `chip.run`
tree, and the root span already carries the identity that tells two runs apart.

| Property | Read from |
| -------- | --------- |
| successor's preparation | `chip.run.bind` — its arena build + host orchestration |
| predecessor's device work | `chip.run.runner_run` |
| exclusive launch order | `chip.run.claim_release` |
| joined enqueue and AICPU order | `chip.run.joined_launch` and `chip.run.runner_run.device_wall` |
| which run each belongs to | root `chip.run` attrs, joined by `(pid, inv)` |

The Host interval `runner_run` starts at submission. For an exclusive
launch, the predecessor must first enter `claim_release` at retirement or
finalization. A joined launch can enqueue earlier because it places a wait on
the predecessor's device boundary.

The root carries `run_id`, `dispatch_id`, `slot_id`, `generation` and the
runner address `ctx`. The overlap check groups a worker's runs by `(pid, ctx)`.
Scheduled runs use `dispatch_id` for FIFO order. Direct submission assigns a
generation across slots under the lane mutex and emits a `chip.direct_submit`
point with `ctx`, `slot_id` and `generation` before prepare. This point has
`inv=0`. A caller-supplied slot generation alone cannot establish submission
order. The check rejects missing or ambiguous direct submission evidence and
mixed sources of order within a worker.

```bash
python -m simpler_setup.tools.strace_timing path/to/log --assert-native-overlap
```

For each adjacent pair, at least one `bind(N+1)` interval must overlap
`runner_run(N)`. The check groups attempts marked `retry=1` with the final
call on the same dispatch and slot lease. Only actual Bind intervals can
prove overlap. A wait between attempts or a refusal before Bind contributes
no overlap. With `--require-hidden-prepare`, the last Bind must also finish
by the end of the predecessor's device window.
For a joined launch the check matches the two invocations, slots and dispatch
IDs. The post-submission query must succeed (`observed=1 rc=0`). Only
`unfired=1` proves that submission finished while the predecessor was still
pending. Either result permits ordered execution. Without a join marker,
`runner_run(N+1)` must start at or after `claim_release(N)`.

The joined runs must have valid [AICPU device walls](#comparing-device-spans-across-runs)
on the same chip and counter frequency. The successor's `dev_start_cycle`
must be at least the predecessor's `dev_end_cycle`. These intervals measure
AICPU execution. They cannot establish when the AICore kernels returned.
The [completion fence](../design/run-completion-fence.md#the-boundary)
orders whole operators through the wait on the predecessor's completion event.

Reading `bind` rather than the whole prepare is deliberate: `bind` sits inside
prepare, so an overlap it reports is one the prepare certainly had. It stays
`bind` now that `prepare_execution` has a span of its own: that span is a
sibling covering a later part of the same prepare, so substituting it would
answer a different question and widening the window to both would weaken the
implication rather than strengthen it.

`--require-hidden-prepare` adds the stronger claim that the preparation also
*finishes* inside the predecessor's device window — fully hidden rather than
merely concurrent. This stronger check is sensitive to host scheduling,
so it is opt-in and the scene test asserts only the overlap property.

### The scene test carries its own negative controls

`tests/st/a2a3/host_build_graph/concurrent_prepare_stress` drives three arms
through one pipeline driver and reads this same verdict, so each control differs
from the positive arm in exactly one variable:

| Arm | Variable moved | Required verdict |
| --- | -------------- | ---------------- |
| overlap stress | — | accepted, one check per adjacent pair |
| serial submission | one run in flight instead of two | rejected, `did not overlap` |
| diagnostics config | `enable_scope_stats` set | accepted |
| orch-phase swimlane | `enable_chip_swimlane` 4 | accepted |

The second arm is what makes the first a detector rather than a formality.
Between the pipeline and the verdict sits a chain — which spans are emitted,
where their endpoints land, `bind` standing in for preparation, `runner_run`
being a host wall span that includes caller polling — and if any link reported an
intersection independent of real concurrency, the positive arm would still be
green. Matching the message matters: it separates a real rejection from the
vacuous "need at least two complete native runs" one.

The last two exercise collector-bearing configurations that previously forced
serialization. The serial arm above is the permanent negative control: one run
in flight cannot overlap under any admission policy.
`allow_prepared_successor` once folded in `CallConfig::diagnostics_any()` — the
OR of all five diagnostic flags — because a collector's setup wrote
runner-global state during preparation, which a prepared successor would have
done while its predecessor was still running against it. The pools and that
per-run state are now built and reset under the execution claim, so a diagnostic
configuration overlaps like any other. Host-orchestration phase records are
held per pipeline slot and published to the resident collector at launch, so a
level-4 run can overlap without resetting its predecessor's records.

The Worker negotiates its run-resource grant with the backend. Capacity
feedback determines how many runs it can admit within this grant.
The backend separately reports its preparation mode. The simulator
reports `PTO_NATIVE_PREPARE_UNAVAILABLE` (0). Onboard backends reporting
`PTO_NATIVE_PREPARE_CONCURRENT` (1) require eligible storage for the
predecessor's DEVICE spans for concurrent preparation. A5 HBG reports
`PTO_NATIVE_PREPARE_DEVICE_ADDRESS_ONLY` (2). Its Host bind uses DEVICE
addresses and metadata, so it can prepare the successor while a
predecessor with external DEVICE spans is running.

Joined launch requires eligible storage for both runs and a current
communication resource snapshot. Ordinary DEVICE/NONE Kernel eager calls
without diagnostics allow caller-kept external application tensors. They
can refuse pressure if ordered enqueue is unavailable. Diagnostic runs
retain their native borrow and FIFO admission rules.

The scene test treats inability to stage a successor on a supported
platform as a **failure**. Its platform gate excludes simulation before
this assertion.
