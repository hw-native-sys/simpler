# Host runtime trace markers — `[STRACE]`

`simpler_run()` spans several host-side stages (`bind`, `runner_run`,
`validate`) plus, inside `runner_run`'s enqueue-through-drain lifetime, an
on-NPU AICPU window. TMR subdivides that window into preamble / SO-load /
graph-build / post-orch; HBG emits the whole device wall without those
device-orchestrator phases. The two headline walls (`host_wall` / `device_wall`, see
[l2-timing.md](l2-timing.md)) cannot show *where* the time goes.

`[STRACE]` markers are simpler's answer — host-side trace spans emitted to the
log, analogous to Android atrace/systrace. A consumer (e.g. pypto-serving)
reads the per-stage breakdown **from the log**, with **no code change** on its
side and no API contract: `run()` returns `None`, so markers (not a return
value) are the channel, and the log is the one sink the L3 parent and its L2
children share.

`[STRACE]` rides on the compile-time `SIMPLER_HOST_STRACE` macro (default on, in
`src/common/task_interface/profiling_config.h` — separate from the
`SIMPLER_DFX` gate on the device Orch/Sched markers) and is emitted at
`LOG_TIMING` (the default threshold). Host spans are on by default. In a
`SIMPLER_HOST_STRACE`-off build the RAII macros compile to nothing. In an
enabled build, Host call sites also read the live process threshold before
constructing span attributes; `WARN`, `ERROR`, and `NUL` therefore disable the
instrumentation work as well as the output. Device logging still uses the
initialization-time policy described in [logging.md](../logging.md).

Ordinary runs leave device phase timing off. To include the device layer,
set `SIMPLER_DEVICE_STRACE_ENABLE=1` before the run and keep Host timing
enabled. A mixed swimlane capture that needs clock alignment requests device
timing automatically. Without device timing, Perfetto still shows the recorded
`Host call` and `Host runner` intervals.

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

After successful execution and validation of an HBG level-3/4 capture with Host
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
Hierarchical startup writes synchronously until the final local fork.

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

One line per span, emitted on scope exit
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
| `depth` | thread-local nesting depth (`++` on enter, `--` on exit). The parser rebuilds the call tree from `depth` — **not** from timestamp containment. |
| `name` | dotted span name (self-locating even without the tree). |
| `ts` `dur` | start + duration in ns. Maps 1:1 onto a Chrome-trace `"X"` event. For host spans `ts` is `CLOCK_MONOTONIC` (`steady_clock`), same-host cross-process comparable. For `clk=dev` device spans (see below) `ts` is instead a **device-clock** start offset on a per-invocation origin — comparable to the other device spans (so the orch∪sched window is recoverable), not the host clock, and **not comparable between invocations**; for that, see [Comparing device spans across runs](#comparing-device-spans-across-runs). |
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

## Span tree

```text
chip.run                                      (= host_wall)
├─ chip.run.bind
│  ├─ chip.run.bind.args        (TMR: retained tensor slices and per-run argument bindings)
│  ├─ chip.run.bind.prebuilt    (TMR: scratch binding and construction for new storage)
│  └─ .{arena_build,static_arena,gm_heap,shared_mem,runtime_init,host_orch,
│       graph_pack,host_view_close}
│           HBG host prepare-path segments, with SIMPLER_HBG_BIND_BREAKDOWN_ENABLE=1
├─ chip.run.publish_image
│  └─ chip.run.bind.image_stage (onboard HBG host snapshot, with the same flag)
├─ chip.run.stage_inputs        (this run's input bytes into the buffers its bind named)
├─ chip.run.prepare_execution   (runner prepare: register tables, topology probe, launch arguments)
├─ chip.run.runner_run          (device enqueue + completion drain)
│  └─ chip.run.runner_run.device_wall      (whole on-NPU AICPU wall)
│     └─ .{preamble,so_load,graph_build,config_validate,sm_reset,post_orch,orch,sched}
│           TMR device-domain (clk=dev): AICPU subdivision of the on-NPU wall
└─ chip.run.validate
```

`chip.run.prepare_execution` brackets the platform runner's
`prepare_execution` call, including early failures. Both runtimes emit it
at the same depth as `chip.run.bind` and `chip.run.publish_image`.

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

Both runtimes support the optional `device_wall` span. Its
`.{preamble,so_load,graph_build,config_validate,sm_reset,post_orch,orch,sched}`
children are TMR-only; HBG orchestration runs on the host and stamps none of
those phases. All emitted device spans are tagged `clk=dev`. They are not host
`steady_clock` spans: the AICPU stamps raw sys-counter cycles into a host-allocated buffer
(whose address rides on `KernelArgs::device_wall_data_base`), the host reads it
back after stream-sync, converts cycles → ns, and emits the marker. `orch`/
`sched` are the orchestrator/scheduler windows that formerly only appeared as
device-log lines. A phase that was never stamped
(0 ns) is skipped — e.g. `so_load` is ~0 on a cached-callable run. See
[device-phases.md](device-phases.md) for the device-side mechanism.

With device timing enabled, A5 HBG also emits
`chip.run.runner_run.aicore_wall`, shown
as `AICore` by `strace_timing --rounds-table`, independently of L1 collection.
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
| `dev_start_cycle` | RunWall's `min_start` across AICPU threads, in sys-counter ticks |
| `dev_end_cycle` | RunWall's `max_end` across AICPU threads, same unit |
| `dev_cnt_hz` | tick rate those two are expressed in (50 MHz a2a3, 1 GHz a5) |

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

**Difference the ticks, then convert.** Converting each bound to ns first rounds
both ends and can consume a sub-microsecond gap entirely. `sys_cnt_elapsed_ns()`
in `aicpu/device_time.h` is that operation with the overflow guards already in
place. `ts` stays 0 on this
span because it is the origin the depth-3 sub-phases are positioned against;
moving it to an absolute instant would invert their containment. Comparability
holds within one device and one counter epoch — it says nothing across a device
reset, and these ticks are never comparable to the host clock. Both bounds read
back as 0 when the phase went unstamped, which also covers the misconfigured
counter (`cntfrq_el0` unset makes every stamp 0, so no interval is derived from
it rather than a bogus one). The onboard platform emits them; the
sim platform derives `device_wall` from `steady_clock` and emits `ts`/`dur` only.

The phased native-run interface preserves this same marker contract. Prepare
allocates one `inv` and records the host-wall start; prepare, the child progress
path's launch/drain lifecycle, and finalize bind that `(inv, hid)` while
emitting their spans. Finalize releases the runner claim, destroys the per-run
state, and then emits the stored `chip.run` wall, so the root includes that
cleanup tail.
No trace scope or synthetic nesting remains active between C API calls. For
direct phased use the host wall is the full prepare-to-finalize lifetime,
including time the caller spends polling or doing other host work; blocking
`simpler_run` is the same phases composed back-to-back.

| Depth | Span names |
| ----- | ---------- |
| 0 | `chip.run` |
| 1 | `chip.run.bind`, `chip.run.publish_image`, `chip.run.stage_inputs`, `chip.run.prepare_execution`, `chip.run.runner_run`, `chip.run.claim_release`, `chip.run.validate` |
| 2 | `chip.run.bind.args`, `chip.run.bind.prebuilt`, the other HBG `chip.run.bind.*` segments, `chip.run.runner_run.aicpu_launch` (onboard point), `chip.run.runner_run.device_wall` |
| 3 | TMR phase spans `chip.run.runner_run.device_wall.{preamble,so_load,graph_build,config_validate,sm_reset,post_orch,orch,sched}` and optional `task_slot_*` spans |

## Host scheduler spans

Every hierarchical worker that drives next-level children emits these spans
through the logger compiled into `_task_interface`, since the orchestrator and
scheduler code they run is the same at every level above the chip. **The leading
word names the level that emitted them**, so `<level>` below is one of `node`
(L3), `network1` (L4), `network2` (L5) or `network3` (L6) — see
[`python/simpler/worker_level.py`](../../python/simpler/worker_level.py) for the
ladder. It is never `host`: that names the *processor* this span ABI belongs to,
which every one of those levels runs on:

| Span | Decision point |
| ---- | -------------- |
| `<level>.graph_build` | serialized Python graph callback |
| `<level>.group_check` | Validate views and grants, collect access records and size the current local template. Counts include logical operands, stored descriptors, domains, admission envelopes and read/write records. |
| `<level>.group_stage` | Lease and populate a shared template. Counts include block creation, allocated blocks and total capacity. |
| `<level>.group_dependencies` | Resolve the current Run's producers inside submit. `merge_locked_ns` reports the separate, earlier admission merge under the Run registry lock. |
| `chip.group_read` | Decode a member. `group_mapped=1` means the child opened a mapping for this request. |
| `<level>.submit` | next-level task construction after slot allocation through posting the registration command |
| `<level>.register_dependencies` | Scheduler attaches the task's edges and determines `state` and `live_fanins` |
| `<level>.dispatch` | scheduler handoff to a worker thread |
| `<level>.frame_submit` | local child mailbox-frame publication |
| `<level>.activate` | prepared-frame activation |
| `<level>.complete` | terminal child progress handling |
| `<level>.post_fence_retirement` | elapsed time from Run terminal notification through `release_run`, which may post work to the Scheduler |
| `<level>.scheduler_loop` | one Scheduler iteration with completion events, commands or dispatches |

Their attributes carry the available `run_id`, `task_slot`, `group_index`,
`worker_id`, `dispatch_id`, endpoint kind, and the dispatch's pipeline lease
(`slot_id` / `generation`).

One registration serves the whole Group. Match it to the submission using
`run_id` and `task_slot` within the parent process and worker level. The
registration reports `READY` when the task can enter the ready queue,
`PENDING` when it must wait, or `FAILED` for a failed producer.
`live_fanins` counts remaining producer releases at that decision. A READY
task still needs a worker before it can dispatch.

A `<level>.scheduler_loop` may serve several runs. It has no run key.

| Attribute | Meaning |
| --------- | ------- |
| `drained`, `drain_ns` | completion FIFO event count and time draining the FIFO, including early failure notices and resumed deliveries |
| `commands`, `command_ns` | number of commands and time executing and releasing their batch, including dependency registration and retirement |
| `dispatched`, `dispatch_ns` | worker handoff count and time in the dispatch pass, including checks that produce no handoff |
| `spins` | iterations since the previous span with all three counts zero |

The three durations are disjoint. The rest of the loop includes endpoint
progress and lock acquisition. Registration spans fall inside the command
interval. Count that time once when measuring the path to dispatch.

**An iteration with all three counts zero emits nothing.** The Scheduler
skips its condition-variable wait while any worker is busy. A gap between
two spans can include both sleeping and polling. Check `spins` for the
number of empty iterations in that gap.

The word is resolved once per process, from its Worker's level, and the **first
binding wins**: a `SpanScope` keeps the name pointer it was handed, so a process
that inits Workers at two levels keeps the first one's word and logs a warning
rather than relabelling spans that are still open. One process therefore carries
one vocabulary — which is what makes an L4 run readable, since its own spans say
`network1.` while each of its L3 children says `node.`.

The facade thread emits `<level>.graph_build` and `<level>.submit`.
The Scheduler records registration, dispatch and completion on its own
thread. The `role=worker` attribute on `<level>.frame_submit`,
`<level>.activate` and `<level>.complete` identifies the target worker.
The exporter omits `node.post_fence_retirement` from the Host lanes since
its elapsed time can include work on other threads.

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

Every level word above belongs to simpler, so a span from any other producer
leads with the reserved word `ext.` and names itself:

```text
ext.<producer>.<span>          e.g. ext.pypto.decode_layer
```

All three segments are required. `ext.foo` names no span of its own and
`ext..foo` names no producer, so neither attributes to anyone — such a span is
still recognized as external (it can never be mistaken for ours) but renders in
an unattributed lane. A producer segment may itself be one of our level words:
`ext.host.foo` attributes to a producer called `host` and remains external.

What the namespace guarantees, in both directions:

| Guarantee | What holds |
| --------- | ---------- |
| **Visible in** | `host_trace`, on the emitting pid/tid. This is the only view that renders external spans. |
| **Excluded from** | the TPOT, rounds and `--tree` tables, all of which key on `(pid, inv)`. The Host logger assigns `inv` to a Simpler call. External spans have no such invocation ID. |
| **Cannot affect** | Simpler thread names or dispatch-flow pairing. Our views infer those only from our own spans, so `role`, `slot_id`, `run_id` and `depth` on an external span carry whatever meaning its producer wants. |
| **Process label** | a process that emitted only external spans is labelled `external producer <name> (pid=N)`, with no `simpler` prefix. A producer emitting into one of our processes — the common case for a caller of the public API — leaves that process labelled as ours. |

The contract is executable: `tests/ut/py/test_strace_timing.py` asserts each row
above under the `ext.` heading near the end of the file. A repository adapting to
this namespace can read those tests as the specification and mirror them against
its own emitter.

## Emitting your own spans with `simpler.trace`

A caller puts its own phases on this timeline through `simpler.trace`
([`python/simpler/trace.py`](../../python/simpler/trace.py)), rather than
formatting records itself. One producer, one span, one gate is the whole surface:

```python
from simpler import trace

with trace.span("my_phase", batch=16, layer=3):
    ...

@trace.span("my_func")
def f(): ...

with trace.span("checkpoint", token=17):   # a marker is a span of no work
    pass

if trace.enabled():                        # only then build costly attributes
    with trace.span("expensive", **compute_attrs()):
        ...
```

A library names itself, so its spans attribute to it wherever it is imported; a
caller that names nothing writes under `ext.app.`:

```python
tracer = trace.producer("pypto")          # -> ext.pypto.<span>
with tracer.span("decode_layer", layer=3):
    ...
```

There is deliberately **no separate instant/marker call**. A zero-duration event
would be a second event concept, and `dur=0` is already what our own emitting
side writes for a phase that was never stamped — `c_api_shared.cpp` skips a device
phase whose duration reads back 0 — so a public API producing it would put two
meanings on one value. A marker is a span whose body does no work, which records a
real short interval instead.

Three properties hold by construction, which is the reason to call this rather
than the seven-argument `_emit_host_span` underneath it:

| Property | How |
| -------- | --- |
| **One clock** | the wrapper reads `_monotonic_now_ns`, the extension's binding for the `steady_clock` every host record's prefix and every C++ span is stamped with. A caller never handles a timestamp, so this does not rest on Python's `time.monotonic` mapping to the same clock as C++'s on the platform in hand. |
| **One namespace** | every name is prefixed `ext.<producer>.`, so `trace.span("node.dispatch")` emits `ext.pypto.node.dispatch` — one of our level words is only ever a leaf. Nothing validates the name against them, because nothing a caller passes can reach them. |
| **One gate** | `trace.enabled()` is `unified_log_host_span_enabled()`, the same runtime query the C++ emit sites read, and it is false in a build with host spans compiled out. Every producer asks that one query. |

`inv`, `hid` and `depth` are our correlation keys and stay off this surface — a
caller has no value for them and no external span reaches the views that read
them, so each record carries 0. Correlation goes in an attribute like any other
field. A producer name is one dot-free word (attribution splits on dots); a span
name may be dotted to nest, and both are percent-encoded by the record writer, so
neither can inject the record grammar. The default producer is the constant `app`
rather than a name derived from the running program: every such derivation is a
heuristic with its own special cases, and one `trace.producer(...)` call names an
application better than any of them.

Cost of one `with trace.span(name, k=v, k2=v2)` attempt, measured on this repo's
aarch64 dev box (median of 7 batches, 200k iterations each): **995 ns with the
gate closed** against **8998 ns emitting**. The closed-gate figure is dominated by
Python itself — an empty pure-Python `with` block costs 272 ns there and the gate
query 166 ns — so a genuinely hot loop should ask `trace.enabled()` once rather
than open a span per iteration. That is what the query is public for.

**This API does not make the record format a supported external contract.** The
`v=1` field exists for that decision; making it is separate from offering the
emitter.

**It is also not a side channel for callers.** `[STRACE]` is the one timeline
format (see *Reading the markers* below), and a caller's interval is a span for
the same reason a runtime's own bind segment is. What the reserved namespace
separates is *whose* span it is, not which format it uses — a producer outside
this repository writes the same records, on the same clock, through the same
gate, and they render on the same lanes.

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
python -m simpler_setup.tools.host_trace path/to/log -o host_swimlane.json \
    --host-phase-records outputs/<case>/host_phase_records.jsonl
```

`strace_timing` groups by `(pid, inv)`, rebuilds each invocation's tree from `depth`,
buckets by `hid`, and prints each callable's mean `chip.run` plus per-stage
means. Use `host_trace` for the individual calls in [Perfetto](https://ui.perfetto.dev).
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

Only the logs and output path are required. `--runtime` names the L2 Host
thread for HBG or TMR. Repeated `--run-id` selects native runs across cards
when each selected pipeline identity has dispatch evidence and all matching
dispatches come from one parent process. A SubTask can add a dispatch and a
Prepare retry can add a chip invocation. Their counts need not match.
Use `--native-pid` to select one worker or disambiguate unrelated processes.

Engine, L3 Worker and L2 Chip Worker Host processes have separate groups.
Recorded stages such as Native Prepare and Publish Image share their
physical threads with the corresponding buffer details.
`--buffer-detail omit` produces a compact pipeline view from the same capture.
The exporter creates its output exclusively and leaves an existing file intact.

Each `Native lifetime` track shows elapsed time for one call at a time.
The exporter groups intervals by process and invocation. Overlapping calls
use separate tracks, even when one call starts and finishes inside another.
A later call can reuse a free track regardless of slot or generation.

| Perfetto slice | Source | Meaning |
| -------------- | ------ | ------- |
| Host call | `chip.run` | Full recorded Host call lifetime |
| Host runner | `chip.run.runner_run` | Host interval from submission through drain |
| Chip Execution | `chip.run.runner_run.device_wall` | Measured AICPU wall time placed within the runner |

The Host slices use the original CLOCK_MONOTONIC boundaries. Their durations
include any nested work and waits. Adding them would double-count time.
Select a slice to inspect its invocation, original Host TID, slot and
generation when recorded. Direct calls with run ID zero use the invocation
number in their labels. A partial log shows just the recorded intervals.
The logical tracks do not measure CPU utilization.

The launch-to-completion intervals in `metadata.host_async.runs` provide
correlation evidence only. They end at a parent observation and never
define the boundaries of a Host or chip slice.

A cross-process link requires one dispatch and one chip invocation for the
recorded run, dispatch ID, pipeline slot and generation before filtering.
Dispatch IDs are local to a worker. Completion arrows and launch-to-completion
records require one matching completion in the same parent process with the same run ID,
dispatch ID, worker ID, task slot and group index. Missing or ambiguous
evidence leaves the measured intervals visible without an inferred link.

Every registration and dispatch links to the most recent submission for
the same process, worker level, run and task slot. A Group with `group_index=-1`
can dispatch to multiple workers. The group size bounds valid indices.
These links work with scheduler logs alone.

For Host detail use `enable_chip_swimlane=0`,
`SIMPLER_HBG_HOST_PHASE_RECORDS_ENABLE=1`, and a per-invocation output prefix.
Keep TIMING Host logging and prebind a persistent log directory before the first
output run. `SIMPLER_HBG_BIND_BREAKDOWN_ENABLE` controls the separate summary
logs; it does not enable the Host record pool. Selected phase passes with dropped
records are rejected rather than presented as complete detail.

Lightweight `device_wall` markers carry absolute chip cycle boundaries.
`host_execution.chip_execution_events` preserves their same-chip durations and
spacing, and intersects the enclosing Host runner/launch bounds for a common
placement. It validates Host launch evidence and refuses incompatible clocks or
an empty placement intersection. A `Chip Execution` slice appears inside
`Host runner` only for invocations with all four markers:
`chip.run`, `chip.run.runner_run`, `chip.run.runner_run.aicpu_launch`, and
`device_wall` carrying absolute cycles. A missing launch marker or incomplete
cycle fields leave the Host slices visible. The exporter places chip slices
for the remaining eligible runs.
An absent envelope does not prove that a run performed no chip work.
For multiple devices each chip has its own counter origin and Host placement
bounds in `metadata.chip_execution.devices`. The displayed gap on the same
device follows its measured cycles. Check the placement uncertainty before
comparing start times across devices. Unplaced device records remain in
`unalignedDeviceSpans` with their original timestamps.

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

When the submission evidence changes, run `host_trace` again with the original
logs and updated sidecars. It computes labels and arrows in the same export.
Unscoped scheduler-loop spans
retain their measured OS thread and interval without acquiring a run identity.

Click a block to navigate recorded handoffs. Same-thread order and enclosing
call context have separate relationship names; they do not assert tensor data
dependencies. Runtime-completion-to-Engine-result flows terminate on a
`Result Observation` subinterval within the wait/apply block: matched native
completion end through Engine wait/apply end. This derived elapsed observation
is labelled separately from measured CPU work. Original measured blocks retain
their times.

The JSON exporter orders equal-start endpoints before serialization. Crossing
intervals on a physical track can make Perfetto's slice binding ambiguous, so
flows touching those tracks are omitted and reported in
`metadata.host_flows.ambiguous_tracks` and `omitted_edges`. The measured blocks
remain visible. Dependency names, evidence and connected block IDs are retained
in the attributes of supported endpoints.

The exporter groups operations by process and thread, associates submitted
steps with runs, then builds flow arrows. Pass the sidecars directly with the
logs. No intermediate Perfetto files are needed.

**A runtime subdivides a stage it owns with these same markers.** `[STRACE]` is
the one timeline format: an interval a reader can place on a timeline is a span,
whoever measured it and however it was captured. `chip.run.bind.args` and
`chip.run.bind.prebuilt` come from the tensormap runtime rather than the
platform; the device sub-phases are the TMR AICPU's own breakdown, read back from
a cycle buffer and re-emitted as spans; and `ext.` (above) admits producers
outside this repository entirely. So the grammar was never a fixed per-run-stage
set, and a stage's segments do not need a second format.

What the collection mechanism may be, on the other hand, is open: an RAII scope,
a fixed-slot device buffer, or a host record pool are all ways to *measure*, and
each one ends by emitting a span. `--host-phase-records` reads such a pool from
the artifact the runtime wrote and draws the per-event operations inside their
`chip.run.bind`, matched on `(pid, inv)`. Both sides are the same
`CLOCK_MONOTONIC` axis, so nothing is converted. A bind segment the log already
carries as a span is skipped rather than drawn twice, and the log's copy is the
one kept — it carries the segment's attributes, where an artifact record carries
only `detail`. See
[host_build_graph's profiling levels](../../src/a2a3/runtime/host_build_graph/docs/profiling_levels.md)
for what that runtime records, and
[hbg-bind-phases.md](hbg-bind-phases.md) for what those segments are and
what produces both the log and the artifact on a real decode network.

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

For each adjacent pair, `bind(N+1)` must overlap `runner_run(N)`.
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

## Why markers, not a return value

Android's atrace writes to the ftrace `trace_marker` sink and systrace renders
it; nobody changes their code to be observed. `[STRACE]` mirrors that: the
runtime emits, tooling renders, the caller is untouched. Concretely, `run()`
returns `None`: an L3 `DistributedWorker.run` has no single device wall, and a
return-value channel could not carry each L2 child's host/device breakdown up
anyway. The log can. This is also why device phases are emitted as markers from
the host C++ rather than threaded back through any return struct to Python.
