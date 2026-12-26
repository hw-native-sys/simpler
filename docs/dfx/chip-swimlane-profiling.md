# Chip Swimlane Profiling — Per-task Timing & Scheduler Phases

> **Lighter alternative for a single interval.** If you only need the
> dispatch→finish window of one or two specific tasks (not a full per-task
> timeline), prefer the selective **task-timing slots**: tag the task with
> `CoreTaskArgs::set_task_timing_slot(0..15)` and read the
> `…device_wall.task_slot_<N>` `[STRACE]` span. It reuses the fixed device-phase
> buffer — no collector threads, no per-task AICore records, works in
> `SIMPLER_DFX=0`, and avoids the ~0.8 µs/switch observer effect below. See
> [device-phases.md](device-phases.md#selective-task-timing-slots-implemented)
> and [l2-timing.md](l2-timing.md#4b-measuring-one-tasks-dispatchfinish-without-the-swimlane).
> Use the full swimlane (this doc) when you need **every** task's start/end and
> the dependency/scheduler-phase picture.

## 1. Background & Motivation

Why a kernel takes the time it takes is rarely visible from
end-to-end runtime numbers. Two cases dominate the profiler diet:

- **Task-level timing.** When kernel A is slow, is the kernel slow,
  or is something else holding it up? Where does each AICore task
  start and end on the wall clock, and what fanout / fan-in chain
  does it sit in?
- **Scheduler overhead.** Inside AICPU's scheduling loop, time is
  split across "process completed tasks", "dispatch ready tasks",
  "incremental scan for roots", and "idle wait". When the AICPU
  thread is hot, knowing which of those four phases dominates
  pinpoints the fix.

chip swimlane profiling captures both: per-task `(start, end,
dispatch, finish)` records, plus per-iteration phase records from the active
AICPU or AICore scheduler producer and per-submit orchestrator
envelopes. The host writes a Chrome Trace Event JSON
that loads directly in Perfetto. For the scheduler-overhead deep-dive, capture
`deps.json` separately and invoke `sched_overhead_analysis` explicitly; see its
[tool documentation](../../simpler_setup/tools/README.md#sched_overhead_analysis).

## 2. Overview

- **Per-task AICore timing** — `start_time_us`, `end_time_us`,
  `duration_us`, plus AICPU-stamped `dispatch_time_us` / `finish_time_us`.
- **Per-task dependency arrows** — successor edges are NOT recorded
  in the swimlane record itself (the device hot path stays clean —
  see PR #863). Instead, `swimlane_converter` joins
  `chip_swimlane_records.json` with `deps.json` from
  [`dep_gen`](dep-gen.md) at post-process time; see
  [§3.5](#35-dependency-arrows-from-dep_gen).
- **Scheduler phases** — producer-specific per-iteration breakdown, and
  **each runtime has its own vocabulary**: a name both emit is two phases that
  share a label, not one shared phase. See
  `src/common/{host_build_graph,tensormap_and_ringbuffer}/sched_phase_kind.h`.
  Within a runtime the vocabulary splits again by producer, because a stream is
  written by one: `host_build_graph`'s `bootstrap` / `state_probe` /
  `idle` come only from its AICore scheduler,
  `graph_prepare` / `resolution_intake` / `resolve_standalone` / `dummy` / `early_dispatch` / `drain` /
  `async_poll` only from its AICPU one, and `complete` / `dispatch` from either.
  `tensormap_and_ringbuffer` has one producer, so every phase of its own is its
  AICPU scheduler's. The split is stated in each runtime's `PHASES_BY_PRODUCER`
  (`simpler_setup/tools/{hbg,tmr}/phases.py`); the per-phase table under
  [§3.2 Output](#32-output) names the same owner in each row's Role column.
  Mutually time-exclusive **outer** phases common to both are `complete` /
  `async_poll` / `dispatch` / `dummy` / `early_dispatch` / `drain`; `graph_prepare`
  is `host_build_graph`'s alone and `release` is `tensormap_and_ringbuffer`'s.
  In `tensormap_and_ringbuffer`, `resolve` is nested within `complete` or
  `dummy`; in `host_build_graph`, `resolution_intake`, `resolve_standalone`, `async_poll`, and
  `dummy` are standalone, mutually exclusive phases on the dedicated P
  thread. The converter renders `resolve_standalone` as `resolve` on that P
  thread's main scheduler lane; TMR's nested `resolve` uses a sibling
  scheduler sub-lane. The drain sub-phases are nested within
  their `drain` bar,
  and two **separate-lane**
  phases (`dummy_task` and `predicated_skip`, sampled immediately before
  `on_task_complete()` begins dependency resolution and rendered as synthetic
  0.02 us markers on Worker View AICPU_N rather than on the sched lane).
  `predicated_skip` identifies a real task whose dispatch predicate evaluated
  false. Its marker uses the task's ordinary function name and carries
  `predicated_pass: false` in its Perfetto arguments; a predicate that evaluates
  true follows the ordinary task timing path with no special argument. The
  source `predicated_skip` phase remains in `chip_swimlane_records.json` and is
  not copied into the merged Worker View event's arguments.
  **Both markers belong to `tensormap_and_ringbuffer` alone** — on a2a3 and a5
  alike — because only that scheduler records each drained task's identity;
  `host_build_graph` routes dependency-only tasks through the same dummy queue
  but records only the aggregate `dummy` phase for the drain pass. (Its
  `rt_submit_dummy_task` is an orchestration entry point for submitting such a
  task, not a swimlane phase.) `idle` is a **measured** record on a5
  `host_build_graph`, whose AICore scheduler publishes a `SchedulerIdleRecord`
  per spin; no AICPU scheduler emits one, so for those the host tooling
  reconstructs idle spans from the gap between consecutive work records on the
  same thread.
  See §3.2 for the full per-phase table. The retired names `scan` / `poll` /
  `fanout` / `prestage` are in no runtime's vocabulary and are dropped rather
  than drawn (PR #1079's Scan/Poll debug overlay was removed;
  Fanout was renamed Resolve and now also filters out <1 µs walks;
  Prestage was renamed EarlyDispatch).
  A5 `host_build_graph` uses the AICore Scheduler as the producer and emits one
  flat lane per Scheduler. Each executed unit has one `dispatch` publication
  record. Ordinary execution tokens emit `state_probe` for discovery and
  acquisition before dispatch; fanin checks happen after acquisition and are
  recorded as `scalar_execution_token_fanin`. The token path emits neither an
  outer `resolve` nor an outer `refill`; `scalar_execution_token_refill` measures
  token discovery, not replacement publication. Batched StateProbe envelopes
  may overlap, so use the Scalar profile for exclusive scheduler costs.
  Bootstrap ends before the initial task dispatch, with no nested `fanin` phase.
- **Orchestrator submit envelope** — one record per `submit_task()`
  / `alloc_tensors()` call covering the whole submit's
  `[start, end]` window (`orch_submit` phase). Per-sub-step
  cumulative cycles (sync / alloc / params / lookup / insert /
  fanin) still live in the cold-path device log via the
  `g_orch_*_cycle` counters — that's where you go for "which
  sub-step dominates overall"; the per-submit record covers
  "which submit was slow".
- **Standard outputs** — raw `chip_swimlane_records.json`, plus a
  Perfetto-loadable `merged_swimlane.json` produced by
  `swimlane_converter`.

Enable in one line:

```bash
python tests/st/<case>/test_<name>.py -p <platform> -d 0 --enable-chip-swimlane
```

## 3. How to Use

### 3.1 Enable chip swimlane

`--enable-chip-swimlane` accepts an optional integer **perf_level**
(0–4). A bare flag defaults to level 4 (full collection,
backward-compatible with the old boolean behavior).

| Level | Collects | Notes |
| ----- | -------- | ----- |
| 0 | Nothing (disabled) | Default when flag is absent |
| 1 | AICore timing and optional device frequency samples | No Scheduler timestamps |
| 2 | + Scheduler per-task dispatch_time_us, finish_time_us | Producer is identified as `aicpu` or `aicore` |
| 3 | + scheduler phases (`scheduler_records`) | Does not enable orchestrator collection; an independently enabled HBG Host pool can still export Host records |
| 4 | + orchestrator phases (Host for HBG, AICPU for TMR) | Full collection |

L1 groups worker lanes by core type, with AIC first and AIV second.
Each type is numbered from zero using the complete captured core list, so idle
cores keep their indices. A 32-AIC, 64-AIV capture shows active lanes from
`AIC0`–`AIC31` followed by `AIV0`–`AIV63`. Task details retain the global worker ID.

On A3 and A5 hardware, levels 1–4 automatically sample device frequencies.
Level 0 and simulation leave the sampler off. The optional `soc_frequency`
object in `chip_swimlane_records.json` stores `[device_cycle, MHz]` pairs.
The existing `merged_swimlane.json` displays each nonempty series as a
separate counter under Worker View.

| Counter | Series | Target interval | Host (DCMI) | A5 device |
| ------- | ------ | --------------- | ----------- | --------- |
| AI Core MHz | `aicore_mhz` | 1 ms (`period_ns`) | Current frequency (type 7) | HAL `INFO_TYPE_CURRENT_FREQ` |
| AICPU MHz | `aicpu_mhz` | 10 ms (`slow_period_ns`) | `get_device_aicpu_info` field `cur_freq` | DSMI `dsmi_get_aicpu_info` field `curFreq` |
| HBM MHz | `hbm_mhz` | 10 ms (`slow_period_ns`) | HBM frequency (type 6) | DSMI `dsmi_get_device_frequency` (type 6) |

A3 uses a shared Host sampler with one polling thread per available source.
It maps each read's midpoint to device cycles using paired Host and Device
clock readings. Its history holds 60,000 AI Core samples and 6,000 samples
each for AICPU and HBM. Up to 4,096 clock pairs map this history to device
cycles.

A5 uses one logical AICPU outside the scheduler and orchestrator assignments.
Two reusable threads run on that CPU. One reads AI Core and the other
reads AICPU and HBM in sequence. They timestamp reads with the device
counter and write to one 65,536-sample ring per Chip. Sampling continues
between enabled runs. Each END seals the samples since the previous END,
so the next trace includes the idle interval at its measured timestamps.
A launch with sampling disabled or no spare callback pauses both pollers.
The Host writer discards sealed ranges overwritten before export.
For a captured kernel, the A5 writer temporarily switches its thread to
relaxed capture mode for each synchronous ring read and restores the
previous mode afterward.

A5 falls back to Host polling if setup cannot select a spare CPU or allocate
the ring. If the selected CPU has an active role at launch, the sampler
leaves that execution empty. A thread that cannot bind to the selected CPU
waits for the next execution to retry. Missing interfaces, failed reads and short
executions can also leave a series empty. Task capture continues.

At teardown, the Host logs one summary if any sampled window had no
usable points. It counts budget refusals, ring read failures, overwritten
ranges, and windows with no samples. A short execution and an unavailable
callback both count as `no_samples` when the device returns no points.

Both samplers start the next poll immediately after an overrun. Host
sampling keeps points within the execution window. A5 device samples
before execution move the device trace origin earlier, preserving task
durations. Counters use `metadata.clock_freq_hz`. Samples before a fixed
trace origin stay in the raw capture because Perfetto rejects negative
timestamps. A malformed optional series is omitted independently, so the
other counters and task lanes remain available. Recorded windows without
AI Core tasks show the counters in a separate `soc_frequency` process on the
device timeline. If there are no device intervals, the earliest valid sample
sets time zero.

For a native L1 or L2 Perfetto file, install `perfetto==0.59.1` and run
`python -m simpler_setup.tools.swimlane_converter chip_swimlane_records.json -o graph.pftrace`.
An existing converted JSON can also be packed with
`python -m simpler_setup.tools.l2_pftrace trace.json trace.pftrace`.

A5 HBG calendar captures with native Graphs include a Host-side `graph_instances`
table. `G0#1/t2` means local task 2 in the second invocation of Graph definition
G0 (labels start at zero). A definition is scoped to the registered callable
content. Within one execution, the rank and Graph shell identify an invocation.
At L1 and L2 each row is `[shell, definition, template_index]`. The index
must be a nonnegative integer. The separate `graph_kernel_ids` array stores
one table per template within this execution and rank. Look up the template
by index, then the local task ID, then the logical slot (AIC, AIV0, AIV1).
Control tasks keep their local indices. Replays use the same table.

Choose the colour grouping when exporting the same capture to a native Perfetto file:

| Converter option | Worker slices | L2 handoff bars |
| ---------------- | ------------- | --------------- |
| `--graph-color-by graph` (default) | Up to eight hue families for the visible definitions. Local tasks alternate shades and the members of a task share a colour. | Pale shade of the destination definition. |
| `--graph-color-by instance` | One solid colour for all kernels, blocks and lanes of an invocation. Repeated invocations of a definition receive separate colours in shell order. | Same colour as the destination invocation. The label identifies both endpoints. |

For example, add `--graph-color-by instance -o by-instance.pftrace` to the
converter command to follow the transition from `G0#0` to `G0#1`. Each slice
keeps its measured start and end, including gaps and overlaps between kernels.
Inner scheduling slices retain their function and operation labels. Instance
mode draws from the native hue range, so it can distinguish more than eight
invocations. Use the instance labels to identify close colours in a large trace.
The Chrome JSON importer may colour by slice name; the native file carries
the colour correlation keys.

The native format preserves physical track order, task colors and dependency
arrows across ranks. Counter series emitted by `--overhead` appear as native
Perfetto counter tracks. For a recorded model window, export to `.json` or
`.json.gz` to retain the clock domain and the link to its Host preparation file.

Native traces embed the converter's complete JSON metadata in the Perfetto
metadata table. For an offline capture, inspect it in Perfetto SQL:

```sql
SELECT str_value FROM metadata WHERE name = 'cr-simpler.swimlane';
```

Check `trace_status` and `cross_domain_latency_available` before interpreting
Host-to-device gaps. For a multi-rank export, `cross_rank_uncertainty_ns`
gives the uncertainty of the relative placement.

### A5 HBG calendar

| Level | AICore | AICPU |
| ----- | ------ | ----- |
| L0 | AICore wall from the first kernel start to the last kernel's output fence | Coarse run wall in strace when enabled |
| L1 | Actual kernel entry to return for every task, block and participating role | Assists streaming the AICore records |
| L2 | `SyncAll` issue and receive, row begin, inputs satisfied, READY, kernel return, output fence, DONE issue, and row retirement. Defer records link registration with the polling core, signal observation and DONE issue | Core READY publication, per-thread Calendar preparation with task and byte totals, completion observation, and assistant shutdown wait |
| L3 | Adds scalar intervals for row decoding, boundary synchronization, dependency checks, local MIX rendezvous, argument binding, output fences and completion work. Reports omitted intervals shorter than 1 µs | L2 records |
| L4 | Adds instrumented GM, SSBUF and SoC SRAM operations and retains sub-µs scalar intervals. SoC SRAM reads show the address and observed word. Atomic ADD and OR show the command address and operand at issue | L2 records and existing Host preparation capture |

The L2 scheduler record ends at kernel return. L3 and L4 also record the end of the output fence.
When selecting L2 instrumentation, omit a dedicated timing slice for an operation whose P99 across
the full suite is below 100 ns. Keep milestones that bound another scheduling interval, such as the
consumer's first confirmation that its dependencies are satisfied.

**Worker View** uses the physical lanes `Cluster NN · C`, `V0` and `V1`.
A slice identifies its run, Graph invocation and inner task where applicable,
block and role. **Scheduler View** uses the same core names and records the
calendar transitions before and after the kernel interval. At L3 and L4, MIX followers mark
when they observe the local release. The participating lane responsible for
dependencies records when its inputs are satisfied and when it can enter.
**AICPU Lifecycle** uses the executing AICPU thread for each operation.
All Calendar preparation intervals end before START. Scheduler View identifies
each synchronization by its boundary ordinal and physical lane.

The A5 HBG calendar reserves task timing records per worker. L2 uses 88 bytes per record to capture the
row start, input wait and completion checkpoint. L3 and L4 use a 48-byte record for kernel and output-fence
timestamps and store their other events separately. Each worker's partition starts on a 64-byte boundary.
At 108 workers and the limit of 65,536 records per worker, the task timing table occupies 594 MiB at L2
and 324 MiB at L3 or L4. L0 and L1 do not reserve this table.

L2 measures a consumer's wait from its first dependency check to the first
successful confirmation of all required inputs. The wait slice identifies
the successful path: immediate proof, a periodic counter check, a direct counter check, a local MIX release, a hardware
barrier, a deferred completion or a watermark observation. A hardware barrier
acquired at kernel entry can confirm inputs after dispatch. A MIX follower
that observes SSBUF release records its own observation. When the MIX leader polls
peer arrivals, its Scheduler View shows the start and end of the SSBUF wait and
names the peer lanes. Its subsequent input check has a separate interval. A row
with no dependency check has no measured wait interval. A deferred condition
that has already settled at the completion barrier adds no input wait slice.

Paced waits report the number of completion-check rounds. One round can inspect
multiple inputs. The consumer records its first successful observation, while
the producer records the issue of its DONE credit. The difference can include
previous work, checks of other inputs and the polling interval. L4 also shows
individual instrumented reads and their observed values.

Deferred completion links registration, the polling core's first check,
its signal observation and its DONE issue to the original producer.
DAG arrows from `deps.json` reach visible consumers. In L2, a handoff bar belongs
to the worker on which its timestamps were captured. Within
`percounter_calendar_execute_lane`, `percounter_load_calendar_binding`
reads the row, dispatch and callable from GM. A binding prepared during the
preceding row's completion barrier is reused on entry. Predicate selection can
postpone the callable read. The lane invokes the kernel, publishes
completion and advances the row. Dispatch and local completion timestamps
remain available in the interval details alongside the first successful input
confirmation.

L2 separates observed binding work from waits for cross-core notifications.
Binding intervals include the work in the call that reads the row's callable
and argument metadata. A binding prepared by a predecessor has its own
measured interval. The lane's row index and entry timestamps identify each
business row, without identifying a Graph or an assembly range.

SyncAll issue and receive records identify the hardware handoff. A final
`percounter_calendar_wait_exit` interval measures the whole call on the
worker assigned the outstanding completion waits. L2 emits one record for
a final wait lasting at least 1 µs, with the tasks and cumulative completion
thresholds from the host calendar. Handoff summaries keep measured intervals
separate from uncovered caller time; they do not attribute the uncovered
time to an unmeasured callee.

On each worker the Scheduler View shows preparation from the first observed row
entry to its kernel start, followed by handoffs from each kernel return to the
next kernel start. The arrow names successive executions on that worker.
`Finish` labels the returning task's completion work, `Prepare` labels the
task whose binding is being loaded, and `Wait` labels the task awaiting an
input or MIX member. A worker can preload its next task before finishing
the previous task's completion barrier. `Begin processing … on this core`
marks entry into the task's calendar row, even when the binding was preloaded.
`Inputs ready` marks the consumer's first recorded confirmation. When a HWTS
acquire and its input observation share the same start clock, one bar ends at
the timestamp recorded after confirmation. The marker shows when readiness was
observed. An explicit `wait_function` identifies the path taken. The bar also
includes confirmation overhead, so it contributes to notification wait time only.
Calendar-wide synchronization and exit waits are labeled `Calendar boundary`.
Click the handoff to see inclusive times per recorded function and operation class, and the
wall time outside the union of measured slices. A wait with only a recorded
source has its own slice and carries no individual function attribution.
For a handoff with a recorded row index and more than 1 µs of caller time
outside measured slices in total, the view draws each uncovered interval.
The labels give its actual bounding checkpoints or measured calls and the
enclosing function. Dispatch to kernel start lies within `percounter_run_task`.
The handoff's `phase_exclusive_us` partitions its wall time by owner. A
measured successor binding counts as preparation even during the outgoing
row. Caller time up to the outgoing kernel's completion checkpoint counts as
`Finish`. The remaining gap before the next row begins counts as `Finish`
only for consecutive row indices with no intervening non-kernel DONE on the
same worker. Otherwise it is an `Unresolved row transition`, including when
a control or predicate-skipped row ran between kernels. Recorded waits retain
their owner. Caller time after the incoming row begins counts as preparation.
When a measured slice crosses a handoff boundary, the summary appears as an
instant with the same timing details. The last predecessor return and DONE
issue are shown as DAG references. L3/L4 records additional Scalar functions.

Chip Swimlane covers actual execution, including Graph instances that do not
contribute any online PGO samples. Online PGO uses its separate start, end,
defer register and defer completion timing slots. On A5, eager Kernel calls
can train a calendar with all diagnostics disabled. On a cache miss, the
host arms a sample in storage held by that call. The AICPU leader clears
its completion flag on entry. The last callback sets the flag only after
the runtime and every callback succeed. For an unprofiled eager Kernel,
a background job checks the flag before reading timing rows from the
retained storage and training the plan. Calls submitted while training is pending can use the initial
plan. Later calls hit the stored plan. The runner reserves ordinary execution
storage before attempting a private sample. If the feedback job is busy or the
private allocation fails, the call uses the reserved storage and a later call
can train the same key. Diagnostic eager calls train synchronously in ordinary
storage. Caller-owned capture nodes reuse execution storage and can use an
already trained plan. After a device fault, polling reports the
fault while the sample retains its storage. Runner teardown waits for the
reader before resetting its context.
The AICore Scheduler track
at L3/L4 explains scalar scheduling work. The Worker View carries kernel
execution. Check capture status for bounded-buffer drops before attributing
missing events to the scheduler. Measure inflation as the L2 mean AICore wall
divided by the L0 mean for the same workload and device, minus one. Compare
same-worker handoffs and full-wave launch spans against L1 to check that
local distortion is visible even when the two wall times are close.

Raw A5 HBG captures declare `metadata.scheduler_model = "calendar"` and
`metadata.runtime = "host_build_graph"`. L1 rows include block index and block
count after the receive-to-start duration. L2 adds `calendar_task_events` and the
AICPU lifecycle timestamps. L3 and L4 add scheduler phase streams for the
same execution. To inspect integer-cycle accounting, run

```bash
python -m simpler_setup.tools.hbg.scalar_profile chip_swimlane_records.json \
  --output scalar-summary.json
```

Dependency arrows are not produced by any swimlane level — see
[§3.5](#35-dependency-arrows-from-dep_gen) for the dep_gen join.

```bash
# Standalone runner
python tests/st/<case>/test_<name>.py -p <platform> -d 0 --enable-chip-swimlane [PERF_LEVEL]

# pytest — same flag shape
pytest tests/st/<case> --platform <platform> -d 0 --enable-chip-swimlane [PERF_LEVEL]

# Bare flag (no integer) — shorthand for level 4 (full collection)
python tests/st/<case>/test_<name>.py -p <platform> -d 0 --enable-chip-swimlane
```

- `<platform>` — one of `a2a3` / `a2a3sim` / `a5` / `a5sim`; the
  integer perf_level interface is identical across them.
- `[PERF_LEVEL]` — optional integer 0–4 (see table above). Omit the
  argument entirely (bare `--enable-chip-swimlane`) for the level-4
  shorthand; omit the flag entirely for level 0 (disabled).

The flag sets `CallConfig::enable_chip_swimlane` to the chosen
level. The host then allocates the per-core / per-thread shared
region and publishes its base address through
`kernel_args.chip_swimlane_data_base`. AICore writes timing into
per-task WIP slots; the active Scheduler records dispatch/finish timestamps.
Per-task Scheduler timestamps are recorded only at level >= 2,
scheduler phase records only at level >= 3, and orchestrator phase
records only at level >= 4.

The JSON output `"chip_swimlane_level"` field is the captured perf_level:
`1` = AICore timing and optional device frequency, `2` = +Scheduler per-task dispatch/finish,
`3` = +scheduler phases, `4` = +orchestrator phases.

Chip-swimlane collection is disabled when `--rounds > 1` so benchmark
runs are not instrumented.

### 3.2 Output

On A2/A3 and A5, including simulation, each Program submission or Kernel
recording owns one directory under `CallConfig::output_prefix`. Each actual
Device execution has a subdirectory shared by its enabled Device diagnostics.
For example, a Kernel model replayed twice could produce the following files.

```text
<output_prefix>/
├── name_map_<case>.json            # optional Host function names
└── recording_0/
    ├── host_preparation.json        # optional, once per recorded Kernel model
    ├── execution_7/
    │   ├── chip_swimlane_records.json
    │   └── merged_swimlane.json     # added by the offline converter
    └── execution_8/
        └── chip_swimlane_records.json
```

The service reserves `recording_N` by exclusive directory creation. This
lets independent processes share a prefix. The directory number carries no
dispatch identity. The suffix of `execution_M` is the actual Device END
sequence. It can start above one or have gaps within a recording. The
layout is the same with or without `collect_across_runs`. Retention controls
how long the collector can keep an execution open.

For L3 each forked ChipWorker writes below its own `rankN/dN` directory.

```text
<output_prefix>/
├── rank0/d0/
│   ├── dispatch_identity.json       # Host dispatch
│   ├── deps.json                    # Host dep_gen, if enabled
│   └── recording_0/execution_1/
│       ├── chip_swimlane_records.json
│       └── deps.json                # Device dep_gen, if enabled
├── rank1/d0/
│   └── ...
└── l3_swimlane.json                 # cross-Rank trace added by converter
```

`rankN` identifies the logical ChipWorker and `dN` is that worker's local
capture index. The converter matches `metadata.collection.dispatch` to
`dispatch_identity.json` using `owner_instance_id`, `chip_rank`, `run_id`
and `endpoint_dispatch_id`. A caller that supplies no identity produces
`"status": "unidentified"` and null identity fields. Convert such a recording
by naming the execution file explicitly.

All members of one `submit_next_level_group` share `(run_id, task_slot)` and
have distinct `group_index` values. Select the group with
`--dispatch-id RUN_ID:TASK_SLOT`. For independently submitted tasks, use
`--dispatch dN` with symmetric local capture indices.

When an L3 Worker is attached below L4, all of its outputs first enter the
parent-assigned node namespace:

```text
<output_prefix>/
├── host.<l4-pid>.log
├── node0/
│   ├── host.<l3-or-chip-pid>.log
│   └── rank0/d0/
│       ├── recording_0/execution_1/chip_swimlane_records.json
│       ├── host_clock_alignment.<chip-pid>.log  # matched timing spans only
│       └── dispatch_identity.json
└── node1/
    ├── host.<l3-or-chip-pid>.log
    └── rank0/d0/
        └── ...
```

In `nodeN`, N is the logical L3 child ID in the parent topology.
Both kinds of L3 Worker follow the same layout,
so separately collected node subtrees can be placed below one run root without
both claiming `rank0/d0`. A Worker that has no parent is the root of its
capture tree and keeps the supplied prefix, preserving the direct-L3 layout
above. At deeper levels the same rule is recursive: an attached L4 Worker owns
a `network1N` directory before its L3 children add their `nodeN` directories.

The current automatic merge still consumes one direct, same-host L3 root; it
does not yet traverse the node namespaces. Every Rank in that root must expose
the same complete set of local capture indexes, and the postprocessor refuses
asymmetric sets instead of guessing pairings.

Cross-Rank merging needs the run's Host log rather than a particular capture
level: what puts the Ranks on a common timeline is each one's
`chip.run.runner_run` window, whose endpoints are `CLOCK_MONOTONIC` and
same-host cross-process comparable. A lower level simply has fewer device
streams to draw inside that window.

`chip_swimlane_records.json` carries the raw records. **There are two
layers to be aware of:**

- **On-disk (raw, cycle domain).** What the host writes. Compact —
  per-stream tuples plus a small metadata block. Anyone reading the
  file directly with `json.load` sees this shape and only this shape.
- **Reader output (joined, µs domain).**
  `swimlane_converter.read_perf_data()` joins the on-disk streams, fills
  in `core_type` / `core_to_thread`, converts cycles to microseconds
  using `metadata.clock_freq_hz`, and returns the joined dict that every
  downstream consumer (Perfetto converter, `sched_overhead_analysis`,
  `deps_viewer`, in-test validator) reads. Always go through
  `read_perf_data`; never load `chip_swimlane_records.json` with raw
  `json.load` from new code.

#### On-disk schema

```jsonc
{
  "chip_swimlane_level": <1..4>,

  // Everything the python reader needs that isn't a per-record stream.
  "metadata": {
    "runtime": "<host_build_graph|tensormap_and_ringbuffer>",
                                       // which TaskId layout every task_id in
                                       // this document carries; see below.
    "clock_freq_hz": <int>,            // cycle→µs factor. a2a3=50e6, a5=1e9.
                                       // Yields this device's own uptime µs;
                                       // not comparable across devices.
    "num_cores": <int>,                // == len(core_types)
    "core_types": ["aic"|"aiv", ...],  // indexed by core_id
    "core_to_thread": [<int>, ...],    // optional; level >= 3 only
    "collection": {
      "execution_end": {
        "sequence": <int>,             // device execution within this service
        "recording_key": <int>,        // shared across replays of one recording
        "start_cycle": <int>,
        "end_cycle": <int>,
        "status": <int>,
        "published_buffers": <int>,
        "dropped_records": <int>
      },
      "host_invocation": {"pid": <int>, "inv": <int>}, // optional Program link to Host STRACE
      "verdict": <str>
    },

    // The block below is present only on a capture carrying Host orchestration
    // records. The two *_clock_domain fields name the KIND of clock each side
    // stamps — they are constants, and two captures agreeing on them says
    // nothing about whether their timestamps may be compared. Only
    // `host_clock_domain_id` identifies an instance: it is the Linux boot ID,
    // and a merge refuses Ranks that disagree on it. Device counters have no
    // such field, which is why cross-device comparison is unsupported rather
    // than merely unchecked.
    "orchestrator_source": "host",
    "orchestrator_clock_domain": "host_monotonic_ns",
    "device_clock_domain": "device_syscnt_cycles",
    "host_timestamp_resolution_ns": 1,   // records come straight from the Host
    "host_timestamp_quantization_ns": 0, // monotonic clock; nothing is binned
    "host_orchestration_origin_ns": <int>,  // earliest Host submit or upload
    "timeline_relation": "host_orchestration_precedes_device",
    "host_clock_domain_id": "<string>",  // omitted when the boot ID is unreadable;
                                         // a merge then warns and assumes one Host clock
    "host_capture": {                    // completeness of the Host projection
      "status": "complete"|"dropped"|"incomplete",
      "expected_records": <int>,         // tasks the Host phase submitted
      "recorded_records": <int>,         // submit records this file carries
      "pool_records": <int>,             // every timed Host operation in the pool
      "dropped_records": <int>,
      "error": null|"pool_overflow"|"record_count_mismatch"
    },

    // Optional postprocessed HBG Host/Device mapping. Raw cycles stay unchanged.
    "clock_alignment": {
      "status": "bounded",
      "device_anchor_cycles": <int>,
      "host_anchor_ns": <int>,
      "host_anchor_min_ns": <int>,
      "host_anchor_max_ns": <int>
    } // If alignment fails: {"status": "unavailable", "reason": <string>}
  },

  // Bulk task streams. Tuple column order is fixed.
  //   aicore_tasks: [core_id, task_token, reg_task_id,
  //                  start_cycles, end_cycles, receive_to_start_cycles]
  //   scheduler_tasks.records: [core_id, reg_task_id,
  //                             dispatch_cycles, finish_cycles]
  //
  // Each Program file contains one execution.
  // A5 HBG appends block_index and block_count to aicore_tasks rows.
  "aicore_tasks": [[...], ...],
  "scheduler_tasks": {
    "producer": "<aicpu|aicore>",
    "records": [[...], ...]
  },

  // A5 HBG adds per-row calendar transitions and per-thread startup,
  // Graph materialization, observation and shutdown timestamps at level >= 2.
  "calendar_task_events": {"records": [{...}, ...], "dropped": <int>},
  "aicpu_lifecycle_records": [{...}, ...],

  // Producer-neutral per-Scheduler streams (level >= 3 only).
  "scheduler_records": {
    "streams": [{
      "platform": "<a2a3|a5>",
      "producer": "<aicpu|aicore>",
      "scheduler_id": <int>,
      "worker_id": <int>,
      "core_type": "<aicpu|aic|aiv>",
      "physical_core_id": "<int|null>",
      "capture": {"committed": <int>, "dropped": <int>, "truncated": <bool>},
      "records": [{"start_cycles": <int>, "end_cycles": <int>,
                   "loop_iter": <int>, "kind": <str>,
                   "tasks_processed": <int>, "task_id": "<int|null>"}],
      "metrics": [{"record_index": <int>, ...}]
    }]
  },

  // Orchestrator records (level >= 4 only).
  //   orch record:  {submit_idx, task_id, start_cycles, end_cycles}
  "aicpu_orchestrator_phases": [ [ {...}, ... ], ... ]   // level >= 4 only
}
```

Within a Program file, the converter joins `aicore_tasks` and
`scheduler_tasks.records` by `(core_id, reg_task_id)`. The file's
`metadata.collection.execution_end.sequence` identifies one execution
within a DFX service. Two replays can share the same `recording_key` and
reuse every task ID. Each has its own sequence and file.

When Host STRACE is active, a Program capture records the process ID
and invocation number in `metadata.collection.host_invocation`. The converter
requires exactly one Host `chip.run` span matching this pair when it reads the
logs. It also verifies this pair when reusing saved alignment. A device
execution without this pair has no Host alignment, even if a nearby Host
window fits. The pair stays on the Host. A Kernel replay has no per-execution
Host invocation.

Device timestamps are raw `get_sys_cnt` cycles (uint64). AICore supplies the
`task_token`, which can repeat on one core when SPMD blocks outnumber the
cores or MIX work spans clusters. The scheduler supplies the dispatch and
finish times and the per-core `reg_task_id` that identifies the dispatch.

**Host sections belong to their recording.** A5 HBG publishes Calendar
sections through `HostApi::publish_chip_swimlane_extension`. The recording
key selects the open collector entry, even if the Host has already admitted
a successor. The collector charges the publication against that entry's
budget before copying the payload. It refuses unknown keys and closed
entries. Once the entry closes, the writer owns its data.

For a Program, the collector reserves space for its execution END receipt
and any supplied core types together at admission. Insufficient space
returns a capacity refusal so the caller can retry with the correct lane types.
A5 Calendar publishes the L1 task ID ranges or the L2 timing records before
Graph instances, then offers the optional kernel tables. A late L1 timing
buffer can reclaim its own recording's kernel table if that makes the rows fit.
Whether the table was refused or reclaimed, the file keeps the Graph instance
labels and colours and sets `metadata.collection.metadata_complete` to `false`.

Use the converter from the same checkout as the runtime. It expects six
columns in each AICore task row (eight for A5 HBG) and four in each scheduler
task row. Phase records inherit the execution identity from the file.

#### Reader output (µs domain)

After `read_perf_data()` joins the streams and converts to
microseconds, downstream code sees:

| Field | Meaning |
| ----- | ------- |
| `execution_sequence` | Device sequence from the capture's execution END. Standalone collections without that record carry `None`. |
| `task_id` | Runtime task id, as the handle's encoded word (`TaskId::to_uint64`). The fields above its low 32 bits are also exposed split off, under names that differ by runtime because the layouts do — see the table below |
| `func_id` | Kernel function ID. A5 HBG Calendar L1/L2 Graph members use the template's slot table in `graph_kernel_ids`. Other tasks use `deps.json::tasks[].kernel_ids`. |
| `core_id` / `core_type` | Runtime worker index into `metadata.core_types` and `"aic"` / `"aiv"` string. A5 HBG uses `worker_id`; the physical core ID is a separate Scheduler stream field. |
| `start_time_us` / `end_time_us` / `duration_us` | AICore execution window in microseconds |
| `dispatch_time_us` | Scheduler timestamp when dispatch publication completed (filled at level >= 2) |
| `finish_time_us` | Scheduler timestamp when completion processing began (filled at level >= 2) |

`metadata.runtime` decides which split-off fields a task row carries, because a
task id carries whichever `TaskId` layout its runtime uses and nothing in the
value says which. It is stated once, at document level: a stream carries no
runtime of its own, since one run compiles against one runtime and streams exist
only at level >= 3. A document without the key, or naming a runtime the tools do
not decode, is **refused** rather than decoded by guess — guessing yields labels
that read as valid and are wrong (an hbg sub-task read as tmr becomes a plausible
`r3t5` with a billion-scale ring). Re-capture with a current build.

| `metadata.runtime` | layout | split-off fields |
| ------------------ | ------ | ---------------- |
| `host_build_graph` | id space in bits 63:62 (`0 = GLOBAL`, `1 = SUB_TASK`, `2 = PARAM`), a sub-task's parent modular task in bits 51:32, local id in the low 32 | `id_space`, plus `parent_task_id` for a sub-task |
| `tensormap_and_ringbuffer` | ring index in bits 39:32, local id in the low 32 | `ring_id` |

HBG display labels use `tY` for GLOBAL tasks, `gXtY` for sub-task Y under parent X, and `pY` for parameters. TMR labels always use `rXtY`, including `r0tY` for ring 0.

Note: per-task records carry **no** fanout edges. Dependency arrows
come from a separate `deps.json` (dep_gen) joined at convert time —
see [§3.5](#35-dependency-arrows-from-dep_gen).

Phase records (per Scheduler stream, level >= 3 in `scheduler_records`,
and level >= 4 for `aicpu_orchestrator_phases[]`):

On disk, `streams[]` carries only the Schedulers that recorded something — a
thread that stayed idle is omitted rather than written as an empty stream. In the
reader's output the list is re-expanded so that **position is the stream's own
`scheduler_id`**, with the omitted ids left as empty lists. Consumers rely on
that: `core_to_thread` holds AICPU thread indices, so
`sched_overhead_analysis.compute_dag_stats_from_deps` and the scene tests index
`scheduler_records` by those values directly. Keep any new consumer on list
position, and keep the parallel `scheduler_streams` metadata list aligned to it.

| Field | Meaning |
| ----- | ------- |
| `start_time_us` / `end_time_us` | Phase start / end timestamps in microseconds (reader-side cycle→µs conversion) |
| `phase` | Lowercase phase name. Scheduler: see the table below. Orchestrator: `orch_submit` — one record per `submit_task()` / `alloc_tensors()` call spanning its full `[start, end]` window. |
| `loop_iter` (scheduler) / `submit_idx` (orchestrator) | Iteration / submit-call counter for the producing thread |
| `tasks_processed` (scheduler) | Number of tasks or blocks handled by the phase; `dummy_task` and `predicated_skip` record one task |
| `task_id` | Full runtime task id on orchestrator records, A5 HBG AICore Scheduler task phases, scheduler `dummy_task` / `predicated_skip`, Graph lifecycle records and `graph_prepare` |
| `pop_hit` / `pop_miss` (dispatch only) | Ready-queue pop deltas since the previous dispatch emit |

The raw scheduler record has a phase-tagged union, and which member a phase
selects is the owning runtime's to state rather than the record's: a phase
answering `sched_phase_carries_pop_counters()` stores `pop_hit` / `pop_miss`, one
answering `sched_phase_carries_task_id()` stores a whole `TaskId`, and one
answering neither stores zero. Both predicates live in that runtime's
`sched_phase_kind.h`. Today that makes `dispatch` the pop-counter phase on both
sides, `dummy_task` and `predicated_skip` the task-naming ones under
`tensormap_and_ringbuffer` — each naming the task retired — and the Graph lifecycle and `graph_prepare` records
the ones under `host_build_graph`, each naming the outer GRAPH task. The union sits
ahead of the record's 32-bit fields so its 8-byte alignment does not pad the
record past its 64-byte line. The Host collector writes that handle's `raw`
straight into the `task_id` JSON field.

Once all A2/A3 threads finish resetting shared task state, M discovers Graphs
in Host order, initializes each shell and validates its topology. P/S start
classifying outer tasks independently and can emit records before M's first
Graph Init record. M publishes prepared task prefixes. Each Graph's S owner registers
dependencies and publishes the admitted prefix. A root can run once it is in
that prefix and its external dependencies are ready.

The overhead report starts gap accounting at each thread's first execution
record. On P, `resolution_intake` measures the time spent classifying a batch
of outer task slots.

Scheduler phase taxonomy — three role classes share one `phase`
field but render differently in Perfetto:

| Phase | Role | Lane | `tasks_processed` semantic |
| ----- | ---- | ---- | -------------------------- |
| `bootstrap` | A5 HBG AICore outer | AICore Scheduler lane | run topology, ordered catalog and per-cluster coordination initialized before normal scheduling |
| `complete` | outer | sched (pid=2) | FIN'd subtasks + sub-block retires this iter |
| `async_poll` | outer | sched | async-wait completions resolved; zero means polling consumed CPU without completing work |
| `dispatch` | outer | sched | subtasks published this iter |
| `state_probe` | A5 HBG acquisition envelope | AICore Scheduler lane | discovery through acquisition of one concrete execution token; batched envelopes may overlap |
| `release` | outer | sched | deferred-release slots drained this iter |
| `dummy` | outer | sched | `dummy_ready_queue` entries handled this iter (explicit dummies and false-predicate tasks) |
| `early_dispatch` | outer | sched | blocks staged by speculative early-dispatch this pass |
| `drain` | outer | sched | blocks staged by this thread's global sync-start drain pass |
| `graph_localize` (Graph Init) | M initialization | sched | number of tasks in the Graph; covers shell initialization through topology validation |
| `graph_prepare` | outer | sched | Recorded Graph sub-tasks materialized this pass |
| `resolve` | inner (TMR) | TMR sched sub-lane | consumers visited after completion |
| `resolution_intake` | P-thread outer (HBG) | HBG P sched lane | outer task slots examined in this intake pass |
| `resolve_standalone` | P-thread outer (HBG); rendered as `resolve` | HBG P sched lane | completed SPSC slots |
| `drain_prepare` | inner | sched, nested in `drain` | subtasks prepared for global sync-start publication |
| `drain_publish` | inner | sched, nested in `drain` | subtasks published during global sync-start staging |
| `dummy_task` | separate-lane | Worker View AICPU_N (pid=4) | one dummy entering `on_task_complete()`; full identity is in `task_id` |
| `predicated_skip` | separate-lane | Worker View AICPU_N (pid=4) | one real task retired inline after its dispatch predicate evaluated false; full identity is in `task_id` |

On A2/A3, the overhead report counts one Graph Init interval per initialized
invocation as work on M. When M consumes
readiness latched before shell publication, M records the gate opening.
Otherwise the P or S thread that opens the gate records it. Host-order discovery has no
materialization queue or queue-wait observation.

Fanin/fanout wiring is not a scheduler phase: it runs on the
orchestrator submit path, so it has no swimlane lane. Read its cost
from `g_orch_fanin_cycle` in the device-log orch breakdown (the
`fanin` line) instead.

Outer work phases are mutually time-exclusive within an iter; the A5 HBG
StateProbe acquisition envelope is not an exclusive work phase. In
`tensormap_and_ringbuffer`, the converter renders `resolve` on a sibling
`Sched_N` tid because it is time-contained by the outer `complete`/`dummy`
lane. In `host_build_graph`, standalone `resolve` stays beside `async_poll` and
`dummy` on the P thread's main scheduler lane. `drain_prepare` and
`drain_publish` remain on the scheduler lane and are time-contained by `drain`.
Separate-lane phases are routed to a different lane by the converter
(Worker View AICPU_N), so they never overlap visually with the sched lane
bars even when their timestamps fall inside an outer span.

For the A5 HBG AICore producer, all phases render on the single
`Scheduler_<worker_id>` lane, matching the worker ID used in Worker View.
If `worker_id` is missing or null, the suffix falls back to `scheduler_id`.
Bootstrap, Dispatch, Completion and Idle are mutually time-exclusive. For an
ordinary token, StateProbe starts at its directory-search slice and ends when
the worker acquires the prepared execution. Several acquisitions in one slice
share that start, so their envelopes can overlap. Each envelope ends before its
Dispatch. Subsequent fanin and resource waits remain on the original owner.
Use `scalar_execution_token_refill`, `scalar_execution_token_receive`,
`scalar_execution_token_fanin`, and `scalar_execution_token_select` with the
Scalar profile's exclusive-cycle accounting to measure the underlying work.

A successful task-local claim fixes the execution owner. The worker retains its
prepared Call while waiting for fanin and executes it from the same record. MIX members execute from their SSBUF group. For `sync_start`, each physical member accepts at most one block from the same task instance. See the
[execution ownership contract](../zh-cn/design/a5-hbg-graph-task/build-execute-separation.md).
The shared trace vocabulary still recognizes `resolve` and `refill`, but the
current A5 token path does not emit these outer phases.
The A5 wire trace contains only current timing and execution identity fields: a
256-byte per-execution trace and a 24-byte local staging record. The native protocol records
catalog discovery (0) and cooperative/group preparation (3) as ready sources.
Graph captures also carry the expanded node map and Graph source.

A5 HBG execution identity version 3 adds `schedule_cycles` at L2. The four
entries hold acquisition start, binding complete, predecessors observed and local
release in device cycles. The optional `pending_fanin` pair carries the first
observed pending predecessor's public task ID and device timestamp. One member
of each MIX block also carries the proxy's
preparation start and pre-release timestamp. Other levels write version 2.
Both versions carry a scheduling rank. The converter also reads
unversioned identity sections from earlier runs, including ordinary executions
with a null rank. Full ranked L4 audits still require a rank for each execution.

For MIX, L4 block-owner Claim stamps record AIV0's actual group claim.
Publication stamps bracket the subsequent SSBUF descriptor release. If the bank
is occupied, work on the previous group can separate these events.
Member arrival and FIN records carry the published generation.

The `ready_claim`, `ready_steal` and `direct_refill` names were
emitted by this scheduler between #2104 and #2178; no current scheduler emits
them and nothing reads them. `fanin` names a host-side orchestration step, not a
scheduler phase, and has never appeared in this stream.

Task-bound A5 HBG Scheduler bars use the runtime task identity in their label,
for example `StateProbe(t23)` and `Dispatch(t23)`. Bootstrap and Idle have no
task identity and use the phase name alone; `tasks_processed` remains available
in the event arguments.

A5 HBG AICPU lifecycle records and lanes are indexed by AICPU thread, not by
the AIC/AIV workers managed by that thread. Parallel handshake, context
publication, register release, and shutdown spans are recorded on each thread;
leader-only topology configuration is emitted only on thread 0. Bootstrap wait
covers each thread's synchronization before the common register release.

On the HBG P thread, consecutive empty async-wait polls are compacted into one
`async_poll(0)` record. Its duration is the exact sum of time spent inside the
poll calls, anchored at the point where the aggregate is flushed; it is not a
wall-clock envelope over the intervening loop bookkeeping. The aggregate is
flushed before `resolve` or `dummy`, when a poll resolves work or reports an
error, and when P exits. This keeps polling cost visible without exporting one
record per spin. A non-zero `tasks_processed` counts every resolved async-wait
entry, including internal Graph nodes, rather than only host-submitted stream
tasks. The compacted record's `shared_at_start` snapshot comes from the first
poll in the aggregate, while `loop_iter` names the iteration that flushes the
aggregate. Because the displayed start timestamp is synthesized from summed
poll CPU time, neither field identifies one wall-clock iteration boundary.
The converter still emits the record's real `shared_at_end` snapshot on the
global ready-queue counter track; only the aggregate's start-side metadata has
the synthesized-timestamp caveat.

Retired phase names (`scan` / `poll` / `fanout` / `prestage`) are in no
runtime's vocabulary and nothing reads them: a record carrying one is dropped
rather than drawn. Renames: `fanout` → `resolve`, `prestage` →
`early_dispatch`. Removed: Scan/Poll (PR #1079 debug overlay).
`idle` is **not** among them — a5 `host_build_graph`'s AICore scheduler emits it
as a measured record (see §2).

On disk the sched records carry a `kind` field (string-encoded
phase name); the reader renames it to `phase` so downstream code
can keep a single discriminator name.

`core_to_thread[]` (level >= 3) maps `core_id` (array index) to the
scheduler thread index that retired that core's tasks (`-1` =
unassigned). On disk it lives under `metadata.core_to_thread`; the
reader hoists it to the top of the output dict.

### 3.3 Convert and view in Perfetto

`swimlane_converter` turns the raw records into a Perfetto trace
and produces a per-function task-execution summary:

```bash
# Auto-detects the latest chip_swimlane_records.json under outputs/
python -m simpler_setup.tools.swimlane_converter

# Pin to a specific case + add func_id → name mapping
python -m simpler_setup.tools.swimlane_converter \
    outputs/<case>_<ts>/recording_0/execution_1/chip_swimlane_records.json \
    --func-names outputs/<case>_<ts>/name_map_<case>.json

# Custom output path
python -m simpler_setup.tools.swimlane_converter \
    outputs/<case>_<ts>/recording_0/execution_1/chip_swimlane_records.json -o my_trace.json

# Same-host L3: merge rankN/d0 captures onto one CLOCK_MONOTONIC timeline
python -m simpler_setup.tools.swimlane_converter \
    build_output/<case>/dfx_outputs --dispatch d0

# Prefer the parent group identity when Rank-local dN suffixes differ
python -m simpler_setup.tools.swimlane_converter \
    build_output/<case>/dfx_outputs --dispatch-id 17:5
```

#### Graph lifecycle and standalone views

A3 HBG Graph detail appears within **AICPU Scheduler**. Each `Graph Init`
block shows one measured `graph_localize` interval, from shell initialization
through topology validation. Its details identify the Graph by `(execution_sequence,
outer_task_id)`, the observed Graph index and the scheduler thread that
recorded the interval.
`Prepare & Publish` spans consecutive materialization slices for one Graph on
one thread;
its details retain slice counts and measured preparation/publication sums.
The span includes gaps and does not represent continuous CPU utilization.
A handoff to another Graph or another thread starts a separate span.

Two logical tracks follow the observed preparation thread:

- **Dependencies Ready / First Start / Last End**: timestamp markers for the
  post-open external readiness observation and the first/last physical kernel boundaries.
  Readiness is sampled after the gate opens; a concurrently dispatched kernel can
  start before this observation. Its readiness-to-start delta can therefore be
  negative and is not an exact measurement of gate-opening latency.
- **Graph Finish**: the measured completion and external consumer-release
  processing interval. Logical completion occurs within this interval.

The markers retain the actual scheduler thread or executing core in their
attributes. They summarize observations rather than add hardware actors.
Instances join by `(execution_sequence, outer_task_id)`. Missing evidence stays missing.
First runnable time is not inferred from readiness or publication.

Split one single-chip A3 HBG AICPU trace into separately viewable documents:

```bash
python -m simpler_setup.tools.trace_views merged_swimlane.json \
    --output-dir views
```

`views/ChipSwimlane.json` contains device processes 2–4 and lifecycle process 6
when present. A3 scheduler overhead counters are under process 2.
`views/HostTrace.json` uses the recorded Host buffer operations when available,
including their original phase names and real OS PID/TID. Detail projection
requires a recorded Host clock origin; otherwise the captured Host input lanes
remain available. Only unique matching operation projections are enriched, using
phase, exact interval and the available OS actor, invocation and pipeline identity
(including slot and generation). A source interval and a detail record must each
be the other's only candidate. Ambiguous records remain on separate tracks.
Existing annotations survive when the matching detail has no value for them.
Recorded native launches appear as timestamp markers on a logical track for
each observed (Host PID, slot ID). Repeated launches on a slot reuse its track.
Unmatched Host intervals, track metadata and internal flows are retained. Host submissions and allocations remain in this
view; they do not create AICPU Worker tracks. Scheduler labels identify observed
M preparation, P dependency resolution and S dispatch/completion roles.
Device Worker tracks are emitted for recorded device activity.
`--chip-host-orch` explicitly adds the selected invocation's Host detail to the
device view.
Each view starts at its own zero, with the shared source mapping saved in
`metadata.split_view`. Cross-view arrows are omitted; internal device flows
retain their identity. This splitter accepts a single chip, not a merged
multi-Rank timeline. Recorded-window layouts are rejected because they assign
process IDs by data population rather than this Host/device contract.

To include the current native invocation's Host orchestration above the device
tracks, collect Host buffer records alongside its Host clock-alignment log and
add `--chip-host-orch` to the split command. The converter reads
`host_phase_records.jsonl` and `host_clock_alignment.*.log` from the call prefix. The device
view must contain the selected execution sequence. The Host view must identify
exactly one invocation and launch matching the saved alignment and the full
Host identity (PID, invocation, run, dispatch, slot and generation).
The device capture links to the Host by PID and invocation. Both views must
share a pair ID and source origin.
Missing or ambiguous evidence rejects the attachment. Only active threads of
that invocation are included. To compose two saved views directly, run

```bash
python -m simpler_setup.tools.chip_host_context \
    --host views/HostTrace.json --device views/ChipSwimlane.json \
    -o chip_with_host_orch.json
```

Device intervals and internal relative timing are preserved. Host/device
placement retains the original alignment uncertainty; a displayed cross-domain
gap is not an exact launch-latency measurement. The launch timestamp is retained
in `metadata.host_orch_context`.

### Optional alignment embedded in a single capture

For `host_build_graph` captures, single-file conversion looks at the call prefix
two levels above the execution directory. It prefers `host_clock_alignment.*.log`
and falls back to `host.*.log` when present.
Explicit `--host-log` arguments override this lookup. The converter identifies
HBG by the document-level `metadata.runtime`. Automatic alignment also requires Host capture
information (`host_orchestrator_phases`, `host_device_uploads`, or Host capture
metadata) at level 3 or 4. Level 4 arms the Host record pool automatically;
level 3 can contain Host records when `SIMPLER_HBG_HOST_PHASE_RECORDS_ENABLE=1`
is set and an output prefix is configured. The independent Host record pool can
also be enabled at levels 1-2, producing `host_phase_records.jsonl`; those levels
do not write Host task/upload projections into the swimlane or export compact
clock logs. Levels 1-2 and Device-only single-file captures, such as TMR captures,
skip automatic containment and source rewriting. It computes containment only
when the logs contain usable `runner_run` / `device_wall` windows matching the
capture. A sidecar's
process and dispatch identity are constraints, and Host records in the capture
must lie inside the matching `chip.run` span. Missing, filtered, inconsistent or
ambiguous logs leave the capture unaligned and print the reason; conversion
still produces a diagnostic view.

```bash
python -m simpler_setup.tools.swimlane_converter \
    outputs/<case>/recording_0/execution_1/chip_swimlane_records.json --host-log outputs/<case>/test.log
```

The first output run binds the process tree's cumulative Host logs to a stable
transient session spool under `${TMPDIR:-/tmp}/simpler-host-logs-<root-pid>-<uuid>/`, independent
of every capture directory. It keeps accumulating across calls and is removed at
normal root-process exit. After successful Device execution and validation, if Host recording is armed and
finished for a level-3/4 capture with an output prefix, native finalize emits the last `chip.run` span, flushes the executing process's logger,
and atomically exports `host_clock_alignment.<pid>.log` to the call prefix
before publishing completion. Direct L2 runs and
forked ChipWorker runs use this same path; SceneTest is not required.
The exporter reads from the written-file position sampled before this invocation's
first spans. Older records still queued at that point may also appear in the tail;
PID/invocation filtering excludes them. It preserves the original STRACE
records: `chip.run`, `runner_run`, AICPU-launch when present, `device_wall`, and
its device sub-phases. It skips the cumulative file prefix preceding this run
and does not alter the live logger destination. TIMING-or-finer logging is required; with a coarser threshold,
the runtime warns and skips the timing export. Flush, read, incomplete-marker,
or write failures are reported as diagnostic errors without publishing a partial
new timing file. The required markers are `chip.run`, `runner_run`, and
`device_wall`; the AICPU-launch marker is retained when present. Export is complete
before runtime returns; the exported `chip.run` span ends before the export itself.

SceneTest and PyPTO can then invoke the converter, which reads the Host timing
logs, performs containment, saves `metadata.clock_alignment` in mixed HBG source
captures, and generates the merged trace. For automatic multi-Rank conversion,
SceneTest also reads the live session spool and saves selected `[STRACE]` records
beside the capture; `dispatch_identity.json` links those derived logs for offline
conversion. Timing-log export itself does not calculate or save clock
alignment. Device-only captures and other diagnostics
alone do not trigger this export. Directory merging retains containment for all
runtimes and levels. While the process is alive, complete Host call trees
remain in the session spool's `host.<pid>.log` files and can be supplied through
explicit `--host-log` inputs. The capture-local alignment logs remain with the
capture after the transient spool is removed.

The TIMING marker `chip.run.runner_run.aicpu_launch`, sampled immediately before
AICPU launch, raises the placement lower bound to the later of the runner start
and launch time. These markers and the required runner/device-wall spans need a
Host log threshold of TIMING or finer. The upper bound remains the runner window
end minus the device extent. The remaining
interval is reported as `slack_ns`; `outer_slack_ns` retains the original width.
This selects a legal display position and does not measure the true clock offset.
Old logs without this marker retain their original containment bounds.
The postprocessor atomically adds `metadata.clock_alignment`; all original
records retain their Host-ns / device-cycle timestamps and original formatting.
Only the alignment member is inserted or replaced. The metadata is one
fixed-size object per capture, independent of task count. A valid saved mapping
is reused without reading logs or sidecars, including by `read_perf_data()`.
An explicit `--host-log` requests recalculation.
For HBG captures containing Host records at level 3 or 4, the timestamps must
fall within the selected `chip.run` span. For standalone collections without
an execution END, the sidecar's Host PID and these bounds can distinguish
consecutive synchronous invocations whose logs carry zero run/dispatch IDs. Saved mappings assume the raw
capture is unchanged; they carry no digest or algorithm/version fields. Device
frequency and Host clock domain come from the existing capture metadata.
Detailed containment diagnostics stay in the merged trace when calculated from
Host logs; source-only conversion reuses the saved anchors and bounds.

| Field | Meaning |
| ----- | ------- |
| `status` | `bounded` when placed; `unavailable` with `reason` when skipped |
| `device_anchor_cycles` | Earliest device-record timestamp in the capture extent; a mapping reference, not necessarily device startup or first dispatch |
| `host_anchor_ns` | Selected Host timestamp corresponding to that reference |
| `host_anchor_min_ns` / `host_anchor_max_ns` | Allowed Host interval for the reference, including both placement slack and device-phase join freedom |

An IDE such as pypto-toolkit must consume `metadata.clock_alignment` to match the
merged view. Merely opening the enriched file with a reader that ignores this field
does not align its clocks. Once adapted, a reader can draw device events using only
the capture, without Host logs or another tool invocation:

```text
host_ns = host_anchor_ns
        + (device_cycles - device_anchor_cycles) * 1e9 / metadata.clock_freq_hz
display_us = (host_ns - chosen_display_origin_ns) / 1000
```

Host records use that same display origin directly. The selected Host anchor is
rounded to integer ns; interval endpoints are rounded outward. The mapping's
bounds must remain visible when interpreting cross-domain gaps. A broad Host
window still gives broad uncertainty after the mapping has been embedded.
If raw timestamps or frequency metadata change, the saved mapping must be
removed or recalculated with explicit `--host-log`; reuse does not detect those
changes automatically.

Without a valid mapping, Host/device latency is unavailable. The HBG diagnostic
composite places device work after the last Host submit or upload to preserve
causal order, and explicitly keeps `cross_domain_latency_available=false`.
This visual seam does not measure the physical gap. An IDE should identify that
state as unaligned instead of treating the seam as calibrated time.

### Directory alignment

For directory input, the default output is `dfx_outputs/l3_swimlane.json`.
Every Rank must sit under `rankN/<dispatch>/` and report the same
`metadata.host_clock_domain_id`. Persistent `host.<pid>.log` files or archived `host_clock_alignment.<pid>.log`
files must be readable directly under the input directory; archived timing logs
are also discovered under `rank*/d*/host_clock_alignment.*.log`
(`--host-log` overrides that lookup).
Persistent logs can contain multiple invocations; archived timing logs contain
only the matched invocation. For device executions the converter requires
`host_invocation`, matches its PID and invocation, and rejects conflicting
dispatch evidence or `--rank-pid RANK=PID[:INV]` pins. For standalone
collections without an execution END, it can use the available Host PID,
dispatch identity, Host-record bounds, device window and explicit pins.
The converter preserves the Host windows' relative positions, adds Rank-specific
PID/name/flow namespaces, and reports each Rank's placement `slack_ns` plus the
summed `cross_rank_uncertainty_ns` in trace metadata. The displayed Device start
skew is a bounded placement, not a measurement of the exact Device start skew.

**Device timestamps are per-device and must not be subtracted across Ranks.**
Each is a cycle count on that device's own counter, whose origin is that
device's power-on instant; runtime initialization aligns no two of them. Two
Ranks' counters therefore differ by a stable per-device offset, on the order of
microseconds, and that offset enters a cross-Rank difference as a sender row
plus a receiver column — the same shape a receive-side latency
asymmetry would have and is indistinguishable from one in the result alone. The
merge described here is the only supported way to place two Ranks on one axis. A
quantity built from two timestamps taken on the *same* device and within one
counter epoch carries no per-device-origin offset and needs no correction; a
device reset starts a new epoch and ends that comparability.

**Placement is by containment, and the bound is published.** A Rank's device
records are drawn at the earliest Host ns its window allows. The complete Device
extent includes the device-wall duration and all drawn Device records. For a
chosen device-phase join, the allowed block-start interval is:

```text
place_lo_ns = max(runner_start_ns, aicpu_launch_ns)  # runner start if no marker
place_hi_ns = runner_end_ns - device_extent_ns
slack_ns = place_hi_ns - place_lo_ns
```

That width appears as `slack_ns` on Device slices and as a "Placement Bound" lane.
It describes placement freedom for the selected join. Phase-join freedom is
reported separately as `join.residual_ns`; the saved HBG anchor bounds include
both sources of uncertainty.

The Host block comes first and has two parts. Above the Ranks are the L3
scheduler's `node.*` lanes. Automatic conversion reads their spans from the live
session spool and saves the selected records beside the merged capture. A Rank's
parent dispatch identity identifies the L3 task, but carries no link to an L4
task; the converter does not attach `network1.*` spans by timestamp alone. The
selected L3 spans are Host CLOCK_MONOTONIC and same-host cross-process comparable,
so they are drawn directly and **carry no `slack_ns` at all** — containment is a
device-clock term. `metadata.dispatcher_pids` names their source process.

Then each Rank contributes three lanes read off its own Host log — its
`chip.run` call tree (on the Host clock, no placement error), the `clk=dev`
phases that log carries (placed, and covering the head of the run the capture
records nothing for), and that window with its slack. All of it takes the first
block of view pids, so everything from the Host log groups above every Chip
view rather than one Rank at a time between them. Perfetto orders process groups by
pid and ignores `process_sort_index`, so the pid assignment *is* the layout.
Use `python -m simpler_setup.tools.host_trace` for a standalone Host timeline
with physical PID/TID tracks. Relative intervals within one Device clock domain retain their recorded
timing. Joining those records to the log's device-phase timeline introduces the
separate `join.residual_ns` range. A matching AICPU `device_wall.sched` window can
narrow that range; AICore Scheduler streams contribute to the Device extent but
are not paired with the AICPU sched window. If no matching phase is available,
the join uses the wider device-wall constraint.

Ranks on two different Hosts are refused rather than spliced. Cross-host merging
is not implemented: different machines' Host CLOCK_MONOTONIC values have no
shared origin. Supporting it requires a cross-host timing model that accounts
for both clock offsets and counter-rate differences.

Collector teardown in `reap_run()` falls inside `runner_run`, so even after the
launch constraint a capture-enabled run can have broad placement uncertainty.
A cross-Rank gap smaller than the summed placement slacks is undecided. A larger
gap must still account for phase-join freedom before establishing event order.
The bounds rely on correctly matched logs, enclosing Host windows, and the
capture's counter frequency; they do not measure the true clock offset.

For group captures, `--dispatch-id RUN_ID:TASK_SLOT` selects the common
parent DAG node and resolves each Rank's actual `dN` path through
`dispatch_identity.json`. SceneTest does this automatically. `--dispatch dN`
selects independently submitted per-Rank tasks. The converter rejects a
selection if the sidecars show that it spans different parent groups.

Placement comes from span containment. The runtime therefore performs no
Host/Device clock calibration and writes no calibration records into the
capture.

The default output depends on which input form was used, and `-o` overrides
either:

| Input | Default output |
| ----- | -------------- |
| a records file | `<recording>/execution_<sequence>/merged_swimlane.json` |
| a `dfx_outputs` directory | `<dfx_outputs>/l3_swimlane.json` |

Open <https://ui.perfetto.dev/> and drag the file in. Both forms produce the
same lane structure — the directory form repeats it once per Rank under the
`rankN / <view>` process names. The trace contains:

- **Orchestrator** (pid=1) — per-submit `orch_submit` envelope
  blocks (level >= 4).
- **Scheduler** (pid=2) — per-iteration scheduler phase
  blocks coloured by `phase` (level >= 3). Outer phases appear as sibling bars
  on each scheduler thread's first `Sched_N` lane. TMR's nested `resolve`
  appears on an adjacent `Sched_N` sub-lane; HBG's standalone `resolve` stays
  on the P thread's first lane. `drain_prepare` and `drain_publish` nest within
  `drain`.
  A5 HBG adds its AICore calendar phase lanes at L3/L4.
- **AICPU Lifecycle** (pid=6) shows startup, Graph prefix publication,
  completion observation and shutdown activity on each AICPU thread.
- **Scheduler View** (pid=3) shows task scheduling timestamps at L2 and above.
  A5 HBG renders its calendar transitions and deferred completion milestones
  by physical worker. Each interval retains its task and block identity.
- **Worker View** (pid=4) — one swim-lane per physical worker:
  - `AIC_N` — matrix cores (receive → kernel end from level >= 1)
  - `AIV_N` — vector cores (receive → kernel end from level >= 1)
  - `AICPU_N` — AICPU acting as worker; carries `dummy(...)` markers and
    ordinary task-named markers with `predicated_pass: false` in their Perfetto
    arguments. These 0.02 us pre-resolve markers represent one dependency-only
    completion entering `on_task_complete()` on AICPU N. It also carries
    `alloc` bars when `alloc_tensors()` is inline-completed by a device
    orchestrator. HBG Host allocations remain in HostTrace.
    Both are activities the AICPU performs as a worker, so they
    share the same lane tier as AIC/AIV. When `deps.json` is joined,
    dependency arrows involving dummy/predicated-skip/alloc DAG nodes anchor on these
    AICPU worker slices. The converter identifies dummy nodes from
    `deps.json` before consulting runtime timing records. If a dummy's
    scheduler record is missing, it warns and omits that Worker View bar
    instead of rendering it as `alloc`.
  AIC/AIV hover args keep both `kernel-duration-us` and
  `local_setup_us`; the old standalone setup preview bar is folded
  into the task bar.

`merged_swimlane.json` no longer emits separate `setup` X events.
For AIC/AIV tasks, the Worker View task bar starts at `receive_time_us`
and ends at `end_time_us`; the kernel-only duration remains available as
`kernel-duration-us`, and the receive→start setup interval remains
available as `local_setup_us` in the task's hover args.

**Task labels in the AICore and AICPU views** use the kernel name when
the converter can resolve its function ID and find it in the name map.
Here `<task-id>` is the
runtime-specific display label: HBG uses `tY`, `gXtY`, or `pY`; TMR
uses `rXtY` for every ring, including `r0tY`.

For A5 HBG Calendar L1/L2 Graph members, the Worker label includes the
invocation, local task and kernel, for example `G0#0/t2 · QK`. The converter
uses the Graph template's kernel IDs even without `deps.json`. A missing
name map entry gives a label such as `G0#0/t2 · func_0_a`. If the collector
omits the kernel tables under budget pressure, the label falls back to
`G0#0/t2 · task` or `G0#0/t2 · task_spmd`. The converter rejects malformed
instance rows and references outside a captured table. Graph metadata adds
no dependency arrows.

Other tasks follow these rules.

- **With `deps.json`** — each task shows `func_name(<task-id>)` (or
  `func_<id>(<task-id>)` when no name map), and dependency arrows are
  drawn in the task views.
- **Without `deps.json`** — the host never records `func_id` (it's
  `-1` on disk), so the converter cannot tell tasks apart by
  function. The fallback label in both views is `task(<task-id>)` —
  distinguished only by id — and no arrows are drawn (the converter
  prints a one-line hint). Re-run with `--enable-dep-gen` (or join an
  existing `deps.json`) to recover names and arrows.

`swimlane_converter` does not run the scheduler-overhead deep-dive. Capture
`deps.json` and `chip_swimlane_records.json` in separate runs, then invoke
`sched_overhead_analysis` explicitly as described in the
[tool documentation](../../simpler_setup/tools/README.md#sched_overhead_analysis).

The scheduler-budget parser counts every mutually exclusive outer phase and
standalone HBG P-thread `resolve` bars. It excludes only `resolve` records whose
timestamps are contained by a TMR `complete` or `dummy` parent, preventing the
nested TMR work from being counted twice.

#### Device execution and recorded Kernel models

On A2/A3 and A5, including simulation, Chip Swimlane uses the common DFX
execution service. A native submission or a Kernel model recording carries
one recording key. At each actual execution, the device reserves a sequence
before scheduling. The AICPU publishes one execution END after the final
invocation callback, after the ready queues have received their last buffers.
The END carries the recording key, device time range, status and counts of
published buffers and dropped records. The service waits for space before
execution starts and reports a diagnostics failure if its wait expires.

The Host uses the recording key and device sequence to join payloads and ENDs.
A Program successor can submit while the Host still holds the preceding
recording's data for collection or publication. All Program submissions publish
`recording_N/execution_M/chip_swimlane_records.json` under the call prefix,
where M is the sequence in the END. Optional Host STRACE provenance lets the
converter place these traces on the Host timeline.

A Kernel model keeps one recording key across replays. For caller-stream eager
and each replay, the Host service waits until the number of received and
retired buffers matches the count in the END. Since the END and data travel on
separate queues, either can arrive first. The service writes
`execution_M/chip_swimlane_records.json` as soon as that execution settles, even
when it has no task records. It then releases the execution's rows and
receipts while the recording remains open for later replays. Transport loss
or dropped records result in a partial trace and a diagnostics flush error.

When Host preparation records are available, the service writes
`recording_N/host_preparation.json` once. Each replay references it through
`metadata.host_preparation_file` with the value `../host_preparation.json`.
A model closed before its first replay writes the preparation alone. A recording
with neither Host records nor Device END creates no directory. Data received
without a matching END causes a diagnostics flush error at close.

Convert an execution file with the same command:

```bash
python -m simpler_setup.tools.swimlane_converter recording_0/execution_1/chip_swimlane_records.json -o observations.json
```

`metadata.collection.recorded_window` selects the recorded-window reader. Every
received interval is preserved, including repeated task IDs and identical
timestamps. Trace event arguments retain the population, original stream and
record indices and raw timestamps. The device execution sequence is in
`metadata.collection.execution_end`. Scheduler and AICore observations are
separate tracks, without inferred task joins, dependency arrows or invocation
overhead statistics.

The device trace uses relative device SysCnt time. Kernel execution traces
reference the shared `host_preparation.json` through `host_preparation_source`
when it is available. Convert that file separately to view the one-time
preparation on its Host monotonic clock. There are no replay-local Host anchors, so
saved/sibling Host logs cannot align these windows. Explicit Host placement,
dependency/overhead analysis and multi-rank merging are refused. Conversion
preserves the original records and rejects output paths that alias them.

`counts_unknown: true` and null cumulative device totals/drop/fatal fields mean
the collector cannot infer those totals across replays. Numeric Host receipts and
known transport, budget or writer loss remain evidence of actual observations and
quality. A5 HBG publishes L2 and higher Kernel task observations after each
successful replay reaches core retirement. Its Program path exports the Calendar
task and scalar detail described above.

### 3.4 Adding human-readable names

For tasks outside A5 HBG Calendar L1/L2 Graphs, lane labels depend on these files.

| What's available | Label | Distinguishable? |
| ---------------- | ----- | ---------------- |
| No `deps.json` (no `--enable-dep-gen`) | `task(<task-id>)` | By id only — `func_id` is unresolved |
| `deps.json`, no name map | `func_<id>(<task-id>)` | By function id |
| `deps.json` + name map | `QK(<task-id>)` | By human name |

For Graph members with captured kernel IDs, only the name map is needed.
To get readable lane labels, add a `name` field to your
CALLABLE spec:

```python
@scene_test(level=2, runtime="tensormap_and_ringbuffer")
class TestPagedAttention(SceneTestCase):
    CALLABLE = {
        "orchestration": {
            "source": "kernels/orchestration/orch.cpp",
            "function_name": "build_paged_attention_graph",
            "name": "PagedAttn",                          # optional
            "signature": [D.IN, D.IN, D.IN, D.OUT],
        },
        "incores": [
            {"func_id": 0, "name": "QK", "source": "...", "core_type": "aic"},
            {"func_id": 1, "name": "SF", "source": "...", "core_type": "aiv"},
            {"func_id": 2, "name": "PV", "source": "...", "core_type": "aic"},
        ],
    }
```

SceneTest extracts this into `<output_prefix>/name_map_<case>.json`
and passes it to `swimlane_converter` automatically. See
[profiling-name-map.md](profiling-name-map.md) for the full
schema and L3 example.

### 3.5 Dependency arrows from dep_gen

Swimlane records carry **timing only**; they do not embed per-task
fanout. The device hot path deliberately omits it (see the
`ChipSwimlaneAicpuTaskRecord` comment and PR #863 — a per-task ~1 KB
GM store + a linked-list walk on the scheduler's critical fanin tail
was the price). Dependency arrows in the Perfetto view come from
`deps.json`, the dep_gen artifact, joined at post-process time by
`swimlane_converter`.

Two artifacts, one join:

| File | Producer | What it carries |
| ---- | -------- | --------------- |
| `deps.json` | `--enable-dep-gen` (a [`dep_gen`](dep-gen.md) run) | The static task graph for one topology / case |
| `chip_swimlane_records.json` | `--enable-chip-swimlane` | Per-task / per-phase timing for one run |
| `merged_swimlane.json` | `swimlane_converter` | Perfetto trace = timing joined to the graph |

**Co-capture workflow (functional debugging and CI smoke):**

```bash
python test_my_case.py --platform a2a3 \
  --enable-dep-gen --enable-chip-swimlane
```

The converter looks for `deps.json` in the execution directory for Device
dep_gen and at the call prefix for Host dep_gen. It uses the graph to draw flow arrows. This is the
convenient path for CI smoke and one-off functional debugging. Do not use
co-captured timing for strict scheduler-overhead measurement because dep_gen
adds per-submit work to the measured run.

**Split workflow (two launches, required for strict scheduler-overhead
measurement):**

```bash
# Once per topology — produces deps.json.
python test_my_case.py --platform a2a3 --enable-dep-gen

# Any number of perf-measurement runs against the same topology —
# each produces its own chip_swimlane_records.json, all joined to the
# captured graph.
python test_my_case.py --platform a2a3 --enable-chip-swimlane 4
python -m simpler_setup.tools.swimlane_converter \
    outputs/<case_ts>/recording_0/execution_1/chip_swimlane_records.json \
    --deps-json outputs/<case_dep_ts>/recording_0/execution_1/deps.json
```

Use this when:

- You're measuring scheduler overhead and need the swimlane timing run free
  from dep_gen instrumentation.
- The same topology is being measured under several configurations
  (one `dep_gen` capture amortizes across N swimlane runs).
- A workload is so large that the dep_gen replay validation gate
  would dominate the swimlane run time.

**Recover task names offline.** Use level 1 without `--enable-dep-gen`
to omit scheduler timestamps and dependency replay. This capture still
includes frequency polling on supported hardware. For baseline timing,
run separately with chip swimlane disabled. The resulting trace has no arrows.
Tasks without captured kernel IDs show `task(<task-id>)`. To recover names and
arrows afterward, take a `deps.json` from a separate `dep_gen` capture
of the same topology, drop it next to your `chip_swimlane_records.json`
(or point `--deps-json` at it), and re-run the converter:

```bash
# Capture task timings and available frequency samples without dep_gen.
python test_my_case.py --platform a2a3 --enable-chip-swimlane 1

# Separately (once per topology), capture the graph.
python test_my_case.py --platform a2a3 --enable-dep-gen

# Join offline: copy the deps.json in, then re-run the converter.
cp outputs/<case_dep_ts>/recording_0/execution_1/deps.json outputs/<case_perf_ts>/recording_0/execution_1/deps.json
python -m simpler_setup.tools.swimlane_converter \
    outputs/<case_perf_ts>/recording_0/execution_1/chip_swimlane_records.json \
    --func-names outputs/<case_perf_ts>/name_map_<case>.json
```

The converter is a pure post-processor — re-running it against the
same raw records with a `deps.json` now present upgrades the labels
from `task(<task-id>)` to real names and adds the dependency arrows,
without re-running the workload.

When `--deps-json` is omitted **and** the converter cannot find
`deps.json` in the execution directory or at the call prefix, the trace is
emitted without flow events (correct, just no arrows) and the
converter prints:

```text
Flow events: 0 (no deps.json — re-run dep_gen and pass --deps-json to add arrows)
```

That's the rerun breadcrumb — keep an eye on it, it's the signal
that something dropped on the way from dep_gen to converter.

**SPMD dependency arrows.** For logical tasks with `block_num > 1`,
dependency / `hb_violation` flows connect via **anchor pairing** on
the Worker View and Scheduler View task lanes — there is no dedicated
`SPMD (block-level)` track.

Worker View dependencies connect each producer anchor to every visible
consumer bar, including every SPMD block and its participating MIX lanes.
Each consumer bar also lists the logical predecessor IDs in `fanin-hint`.
Worker View selects the earliest visible producer slice for each
`(func_id, task_id)` by `receive_time_us` or `start_time_us` when receive
time is unavailable. Scheduler View selects an anchor at both ends by
`dispatch_time_us`. Equal start times are resolved by the smaller `core_id`.
Dependency flows connect the visual starts of the selected source and
destination bars. The source completion timestamp still determines whether
the flow is named `dependency` or `hb_violation`; it does not become the flow
start because a completion later than the destination bar start would create
a reverse-time flow that Perfetto cannot display.

The producer grouping uses the original function ID, so MIX tasks can have
separate AIC and AIV producer anchors.

**`complete` arrows.** Like the dependency mirror, the per-task
`complete` flow (task → the pid=2 `complete` phase that observed its
last subtask FIN) is drawn from **both** task views using their independently
selected anchor rows. The Worker View source anchors on the kernel slice
(`end_time_us`), and the Scheduler View source anchors on the AICPU
`finish_time_us`. Both arrows land on the identical pid=2 endpoint (thread +
timestamp), so clicking the task in either view surfaces the arrow without
changing completion attribution. The Scheduler View arrow is skipped when
there is no visible AICPU bar.

Non-SPMD tasks (including MIX multi-slot kernels with `block_num == 1`)
keep every subtask row as an endpoint.
Kernel tasks anchor on AIC/AIV task rows; dummy and alloc DAG nodes
anchor on the AICPU worker slices that represent those activities.
If a predecessor has no visible row, it can still appear in `fanin-hint`.

**SPMD lane labels.** A5 HBG Calendar L1/L2 Graph members use the captured
block count to identify multi-block kernels, including MIX tasks with both
AIC and AIV lanes. Logical SPMD tasks append `_spmd` before the
`(rXtY)` suffix unless the function name already contains `spmd`
(case-insensitive), e.g. `v_proj_spmd(r2t10)` vs `SPMD_WRITE_AIV(r0t0)`.
Display names ending in `_aic_spmd` or `_aiv_spmd` use the shared suffix
`_spmd` for Perfetto's name-based coloring. Core lanes and function IDs
remain available in the trace.

Flow events carry `input_task_count` / `output_task_count` (SPMD
`block_num`) to annotate fan degree. Each arrow visualizes a logical
`deps.json` edge. The endpoint bars are display anchors for that edge.

**What you do NOT need to script:**

- Pairing input shape / RNG seed across the two launches — `deps.json`
  is graph-shaped, not instance-shaped; two runs of the same case
  with the same `CASES[...]` entry share the same graph by
  construction.
- Running dep_gen ahead of every swimlane run — the graph is stable
  per topology; one capture is enough until the test class changes.

## 4. Capabilities

What the swimlane shows:

- **Per-task wall-clock placement.** Where each task ran on which
  AICore, with `start_time_us` / `end_time_us` / `duration_us` in
  microseconds (converted from device cycles).
- **Dispatch and finish overhead.** `dispatch_time_us` and
  `finish_time_us` come from AICPU, so the gap between
  `dispatch_time_us` and `start_time_us` is the AICPU→AICore
  hand-off latency, and the gap between `end_time_us` and
  `finish_time_us` is the FIN-observation latency.
- **Dependency chains.** When `deps.json` from a paired or prior
  `dep_gen` run is available, `swimlane_converter` emits flow events
  so Perfetto draws arrows between predecessor and successor tasks
  — see [§3.5](#35-dependency-arrows-from-dep_gen). Without
  `deps.json` the trace has no dependency arrows. Worker View shows the
  dependencies on every consumer slice.
- **Scheduler-loop time decomposition.** Per-iteration AICPU
  phase records show how long the scheduler spent in recorded work phases;
  idle is recovered
  from the gap between records.
- **Orchestrator overhead breakdown.** Per-submit envelope
  records (`orch_submit`) pin "which submit is slow"; cumulative
  cycle counts in the cold-path device log (`g_orch_*_cycle`)
  cover the per-sub-step breakdown for "which sub-step dominates".

## 5. Design Highlights

### 5.1 Common interfaces

`kernel_args.chip_swimlane_data_base` is the single device-side handle
host publishes for the run. The shared region carries a fixed
`ChipSwimlaneDataHeader` plus per-core / per-thread state (same struct
shape on both architectures):

```text
ChipSwimlaneDataHeader                               (host init, device R/W)
├── queues [MAX_AICPU_THREADS][PROF_READYQUEUE_SIZE]
├── queue_heads / queue_tails  (per-thread)
├── num_cores / chip_swimlane_level                   (host writes at init)
├── num_sched_phase_threads / num_orch_phase_threads  (AICPU writes at phase
└── num_phase_cores / core_to_thread[]                 init; host gates on
                                                       the two counts)

Every pool below is the same 192B shape — one ChipSwimlaneActiveHead (64B)
plus one ChipSwimlaneFreeQueue (128B). Only the buffer payload type differs,
which is what lets the drain machinery stay polymorphic:

head       {current_buf_ptr, current_buf_seq,     single 64B cache line: the
            total_record_count,                   producer's active buffer
            dropped_record_count}                 plus its accounting
free_queue {buffer_ptrs[PROF_SLOT_COUNT],         SPSC ring — host pushes
            head, tail}                           recycled buffers, AICPU pops

ChipSwimlaneAicpuTaskPool[num_cores]                    (AICPU writes)
└── ChipSwimlaneAicpuTaskBuffer × PLATFORM_PROF_BUFFERS_PER_CORE
    └── ChipSwimlaneAicpuTaskRecord records[PLATFORM_PROF_BUFFER_SIZE]
                                                        (1000 records, 32B each)

ChipSwimlaneAicoreTaskPool[num_cores]                   (AICore writes; AICPU
└── ChipSwimlaneAicoreTaskBuffer                         rotates and bumps
    × PLATFORM_AICORE_BUFFERS_PER_CORE                   current_buf_seq, which
    └── ChipSwimlaneAicoreTaskRecord                     AICore dcci-polls per
        records[PLATFORM_AICORE_BUFFER_SIZE]             task to detect)
                                                        (1024 records, 32B each)

ChipSwimlaneAicpuSchedPhasePool[MAX_AICPU_THREADS]      (one per scheduler
└── ChipSwimlaneAicpuSchedPhaseBuffer                    thread; buffers only
    × PLATFORM_PROF_SCHED_BUFFERS_PER_THREAD             for live threads)
    └── ChipSwimlaneAicpuSchedPhaseRecord
        records[PLATFORM_PHASE_RECORDS_PER_THREAD]      (16384 records, 64B each)

ChipSwimlaneAicpuOrchPhasePool[MAX_AICPU_THREADS]       (orchestration is
└── ChipSwimlaneAicpuOrchPhaseBuffer                     single-threaded, so
    × PLATFORM_PROF_ORCH_BUFFERS_PER_THREAD              only ordinal 0 ever
    └── ChipSwimlaneAicpuOrchPhaseRecord                 gets a producer)
        records[PLATFORM_PHASE_RECORDS_PER_THREAD]      (16384 records, 32B each)
```

The pool-state array is sized `PLATFORM_MAX_AICPU_THREADS` on both phase
kinds because AICPU's offset stride is fixed at that width; only the first
`aicpu_thread_num` states ever get buffers seeded.

Task records are identical across architectures:

- `ChipSwimlaneAicpuTaskRecord` — per-task AICPU-owned fields (dispatch_time,
  finish_time, reg_task_id); 20 B logical, `aligned(32)` so two records share
  a cache line. `reg_task_id` is the join key against the matching AICore
  record. `core_type` comes from the static per-core table
  `ChipSwimlaneCollector::set_core_types` publishes. The converter resolves
  `func_id` from `graph_kernel_ids` for A5 Calendar L1/L2 Graph members and
  from `deps.json` for ordinary tasks.
- `ChipSwimlaneAicoreTaskRecord` — slim AICore-only record (start_time,
  end_time, task_token, reg_task_id, receive_to_start_cycles), 32 bytes;
  AICore writes one per task into its currently-active per-core buffer.
  `reg_task_id` is the join key; `task_token` is identity only.

Both architectures use split phase streams:

- `ChipSwimlaneAicpuSchedPhaseRecord` (64 B) — one record per **emitted
  phase**, not per scheduler iteration: a single iteration routinely emits
  several (e.g. Complete, AsyncPoll, Dispatch, Release, plus Resolve).
  Its `kind` field is a `SchedPhaseKind`, and **each runtime has its own**
  (`src/common/host_build_graph/sched_phase_kind.h`,
  `src/common/tensormap_and_ringbuffer/sched_phase_kind.h`) — two distinct types
  in distinct namespaces, numbered independently, so the same value means
  different things on the two sides and nothing compares one against the other.
  A translation unit reaches exactly one of them; a build touching both fails on
  the trailing using-declaration rather than silently binding to whichever came
  first. See §3.2 for how each phase is rendered. Carries loop_iter +
  tasks_processed + pop_hit / pop_miss deltas and queue-depth snapshots.
- `ChipSwimlaneAicpuOrchPhaseRecord` (32 B) — per-submit orchestrator
  envelope; task_id + submit_idx + start/end.

`swimlane_converter` consumes the shared shape and produces the same
output JSON on both architectures. The orch stream replaces the per-sub-step
records folded into ORCH_SUBMIT; there is no separate shared-memory
aggregate. The run-window envelope is emitted to device log via
`LOG_INFO "orch_start=… orch_end=… orch_cost=…"`.

**Producer/consumer protocol on AICore (AICore-as-producer with rotation).**
AICore writes a slim `ChipSwimlaneAicoreTaskRecord` into its currently-active per-core
`ChipSwimlaneAicoreTaskBuffer` at `records[slot_within_buf++]`. The active buffer is
published via a per-core `ChipSwimlaneActiveHead` cache line (`current_buf_ptr` +
`current_buf_seq` + counters); AICore `dcci`'s it per task — cheap relative
to the baseline `dcci(payload, ENTIRE_DATA_CACHE)` it already pays per
task. AICPU drives rotation: immediately before each `write_reg(DATA_MAIN_BASE)`
for task `K`, if `K % PLATFORM_AICORE_BUFFER_SIZE == 0`, AICPU enqueues
the current buffer to the per-thread ready queue (kind `AicoreTask`),
pops the next from `ChipSwimlaneAicoreTaskPool::free_queue`, and bumps
`ChipSwimlaneActiveHead::current_buf_seq`. AICore detects the bumped seq on
its next task's `dcci`, refreshes its local cache, and resets its slot
counter to 0.

**Race safety.** The runtime's completion-before-dispatch invariant
guarantees all tasks `< K` have FIN'd before AICPU dispatches `K`, so
by the time AICPU enqueues the old buffer, AICore has finished writing
(and `dcci+dsb`'d) records for all those tasks. No spin-wait, no
cross-direction read on the hot path.

**Sizing.** `PLATFORM_AICORE_BUFFER_SIZE = 1024` (power of two, modulo
lowers to AND) and `PLATFORM_AICORE_BUFFERS_PER_CORE = 4` (1 active +
3 recycled). Host-side `BufferPoolManager` drains full buffers through
the collector, returns them via done → replenish → recycled lanes, and
the owning drain shard refills the device free queue from that lane. The
replenish thread also keeps recycled lanes above their host-side watermarks
by batched allocation, but it never writes device free queues. These
watermarks are steady-state low-water marks: AICPU-task keeps half of the
init-seeded surplus per shard, while AICore-task has no init surplus and only
keeps a minimal reserve batch. Session length is bounded only by how fast the
host closes that loop — not by the per-core buffer sum.

**Measured impact.** Hardware bench on a2a3 paged_attention_unroll
Case1 with swimlane=4: rotation design delivers sched -4 µs / orch -19 µs
vs the upstream/main baseline, comparable to the no-rotation predecessor
(which had this PR's earlier commit; the rotation adds about 3 µs
sched overhead per session as price for unbounded session length).

### 5.2 a2a3 — shared-memory streaming

`halHostRegister` maps device memory into host virtual address
space so the host can read device buffers directly.
`ChipSwimlaneCollector` runs split mgmt threads and collector shards on top of a
[`BufferPoolManager<ChipSwimlaneModule>`](../../src/common/platform/include/host/buffer_pool_manager.h):
drain/refill shards poll SPSC ready queues and refill free queues from
shard-local recycled lanes **while kernels are still executing**. Collector
shards drain the host hand-off queues into `on_buffer_collected`, then the
replenish thread routes done buffers to same-kind lanes below their recycled
watermarks before allocating any remaining top-up.

`ChipSwimlaneModule` declares four buffer kinds going through one ready
queue per AICPU thread:

- **kind 0** `AicpuTask`        — per-core `ChipSwimlaneAicpuTaskBuffer` (AICPU writes).
- **kind 1** `AicpuSchedPhase`  — per-thread `ChipSwimlaneAicpuSchedPhaseBuffer` (AICPU writes).
- **kind 2** `AicpuOrchPhase`   — per-thread `ChipSwimlaneAicpuOrchPhaseBuffer` (AICPU writes).
- **kind 3** `AicoreTask`       — per-core `ChipSwimlaneAicoreTaskBuffer` (AICore writes,
  AICPU enqueues on rotation).

Each `ReadyQueueEntry::kind` carries the discriminator. This is the
only multi-kind module in the current framework — PMU and ArgsDump
are single-kind.

```text
        HOST                                         DEVICE
┌──────────────────────────┐               ┌──────────────────────────┐
│ ChipSwimlaneCollector          │               │ AICPU + AICore           │
│                          │               │                          │
│ initialize(prefix)       │  alloc +      │ AICore on task end:      │
│   rtMalloc + halRegister │──register────>│   write slim record into │
│   pre-fill free queues   │              │   AicoreTaskBuffer (kind │
│   for kinds 0/1/2/3      │               │   3); AICPU rotates it   │
│                          │               │                          │
│ start(tf)                │               │ AICPU on FIN:            │
│   ┌────────────────────┐ │ SPSC ready    │   commit AicpuTask       │
│   │ drain/refill shard │ │ queues        │   record (kind 0):       │
│   │ + replenish thread │ │<──4 kinds────<│   dispatch / finish /    │
│   │   poll ready queue │<┼──multiplexed──│   reg_task_id; rotate    │
│   │   refill freeQ     │─┼──free queue──>│   buffer when full       │
│   └────────────────────┘ │               │ AICPU scheduler thread:  │
│   ┌────────────────────┐ │               │   per emitted phase:     │
│   │ collector shard    │ │               │   SchedPhaseRecord       │
│   │   reads via host   │ │ shared mem    │   (kind 1). Per submit:  │
│   │   mapping; copies  │<┼──mapping─────<│   write OrchPhaseRecord  │
│   │   to host vectors  │ │               │   (kind 2).              │
│   └────────────────────┘ │               │                          │
│ stop()                   │               │                          │
│   join mgmt → collectors │               │                          │
│ read_phase_header_metadata()             │                          │
│ reconcile_counters()     │               │                          │
│ export_swimlane_json()   │               │                          │
│   → chip_swimlane_records.json │               │                          │
└──────────────────────────┘               └──────────────────────────┘
```

**Lifecycle** (`device_runner.cpp`):

```text
init_chip_swimlane()
  chip_swimlane_collector_.initialize(num_aicore, ..., output_prefix_)
  kernel_args_.args.chip_swimlane_data_base =
      chip_swimlane_collector_.get_chip_swimlane_setup_device_ptr()
  kernel_args_.args.chip_swimlane_aicore_rotation_table =
      chip_swimlane_collector_.get_aicore_ring_addr_table_device_ptr()
start(tf)                          ← spawn split mgmt + collector shards
launch AICPU / AICore
rtStreamSynchronize
stop()                             ← join mgmt/replenish → join collectors
read_phase_header_metadata()       ← single-shot read of the
                                     core→thread mapping
reconcile_counters()               ← two-bucket accounting per pool
                                     (PERF, SCHED_PHASE, ORCH_PHASE):
                                     collected + dropped == device_total;
                                     any non-zero current_buf_ptr over a
                                     non-empty buffer is a flush bug
publish_sealed_run()               ← writes recording_N/execution_M/chip_swimlane_records.json
finalize(unregister, free)
```

[`ChipSwimlaneCollector`](../../src/common/platform/include/host/chip_swimlane_collector.h)
on a2a3 inherits from
[`profiling_common::ProfilerBase<ChipSwimlaneCollector, ChipSwimlaneModule>`](../../src/common/platform/include/host/profiler_base.h):
the base class owns split mgmt threads, collector shards, and the
`BufferPoolManager<ChipSwimlaneModule>` they share. `ChipSwimlaneCollector`
supplies the L2-specific pieces — the `ChipSwimlaneModule` trait
(notably `kBufferKinds = 4` and `kind_of()`), `initialize` that
allocates and pre-fills all four kinds of free queues, an
`on_buffer_collected` callback that branches on `info.type` across
`AICPU_TASK` / `AICPU_SCHED_PHASE` / `AICPU_ORCH_PHASE` / `AICORE_TASK`
to copy into the right per-core or per-thread vector, plus
`read_phase_header_metadata` /
`reconcile_counters` / `export_swimlane_json` / `finalize`. The
mgmt/collector threading and `Module` trait pattern are shared with
PMU and ArgsDump — see
[profiling-framework.md](profiling-framework.md) for the
framework reference.

### 5.3 a5 — same framework, host-shadow transport

a5's `ChipSwimlaneCollector` derives from
`ProfilerBase<ChipSwimlaneCollector, ChipSwimlaneModule>` and uses the same
framework abstractions as a2a3, including the same split mgmt +
collector shard shape (`kMaxCollectorThreads` =
`PLATFORM_MAX_AICPU_THREADS`, i.e. 5 on a5 vs 4 on a2a3, capping the
shard arrays; the live drain/collector count is
`min(aicpu_thread_num, kMaxCollectorThreads)`). The
behavioral deviation from §5.2 is the **transport channel**: a5 has no
`halHostRegister`, so each device buffer is paired with a
host-shadow `malloc()` and the mgmt loop synchronizes the two via
`profiling_copy.h` (`rtMemcpy` onboard, plain `memcpy` in sim).

What is **stable** per core is the *head slot address*, not the buffer. The
host publishes a `uint64_t[num_aicore]` rotation table through
`KernelArgs::chip_swimlane_aicore_rotation_table`; `KERNEL_ENTRY` indexes it by
`block_idx` and hands the slot to `set_chip_swimlane_aicore_head_slot()`. AICPU's
`chip_swimlane_aicpu_init` fills each slot with the address of that core's
`ChipSwimlaneAicoreTaskPool::head`. AICore therefore holds one address for the
whole run, but what it *finds* there rotates: it dcci-polls the head per task
and re-reads `current_buf_ptr` whenever `current_buf_seq` bumps (§5.1). AICPU
task-buffer rotation is separately internal to
`chip_swimlane_aicpu_complete_task` when `records[count]` hits
`PLATFORM_PROF_BUFFER_SIZE`. The runtime `Handshake` carries no
profiling fields.

The framework's `MemoryOps` therefore carries five callbacks on
a5 (`alloc` / `reg` / `free_` / `copy_to_device` /
`copy_from_device`); the mgmt loop mirrors the entire shm region
(`ChipSwimlaneDataHeader` + the per-core task pools + the per-thread
sched- and orch-phase pools)
device → host at the top of every tick, then pushes back only the
fields host actually modified (advanced `queue_heads[q]`, refilled
`free_queue.tail` and `buffer_ptrs[slot]`) via
`BufferPoolManager::write_range_to_device`. The bulk
`mirror_shm_to_device` is deliberately **not** called from the mgmt
loop: it would race with AICPU writes to device-only fields
(`head.current_buf_ptr`, `head.current_buf_seq`, `head.total/dropped`
counters, `queue_tails`, `free_queue.head`, and the header's
`num_{sched,orch}_phase_threads` / `num_phase_cores` / `core_to_thread[]`)
and roll them back to
whatever the host shadow held at the start of the tick. Per-buffer
payloads (`ChipSwimlaneAicpuTaskBuffer` /
`ChipSwimlaneAicpuSchedPhaseBuffer` / `ChipSwimlaneAicpuOrchPhaseBuffer`)
are pulled on demand inside `ProfilerAlgorithms::process_entry` after
a popped ready-entry resolves to its host shadow. `BufferPoolManager`'s
`release_owned_buffers` canonicalizes carved sub-buffers back to the
registered allocation block before calling the collector's `release_fn`;
paired host shadows are released later by `clear_mappings()` or on init
rollback by `release_all_owned()`.

```text
        HOST                                         DEVICE
┌──────────────────────────┐               ┌──────────────────────────┐
│ ChipSwimlaneCollector          │               │ AICPU + AICore           │
│   : ProfilerBase<...>    │               │                          │
│                          │               │                          │
│ initialize()             │  alloc + reg  │ AICore on task end:      │
│   rtMalloc shm           │──+ shadow────>│   dcci the head slot,    │
│   per-core AicpuTaskBuf  │   memset 0    │   write a slim record    │
│   per-core AicoreTaskBuf │   + push 0s   │   into the active        │
│   per-thread Sched/Orch  │               │   AicoreTaskBuffer       │
│     PhaseBuf             │               │                          │
│   register_mapping(s)    │               │ AICPU on FIN:            │
│   set_memory_context     │               │   commit AicpuTask       │
│                          │               │   record into records[]  │
│ start(thread_factory)    │               │                          │
│   mgmt_thread starts     │               │ AICPU per-thread flush   │
│   poll_thread starts     │               │   on exit: enqueue       │
│                          │               │   current_buf_ptr →      │
│ mgmt every 10us tick:    │               │   ready_queue            │
│   copy_from_device(shm)  │<──memcpy─────<│                          │
│   for each ready entry:  │               │                          │
│     copy buf from device │<──memcpy─────<│                          │
│     resolve host ptr     │               │                          │
│     push to host ready_q │               │                          │
│   advance queue_heads,   │               │                          │
│     refill free_queues   │               │                          │
│   write_range_to_device  │──memcpy──────>│                          │
│     for each modified    │               │                          │
│     field                │               │                          │
│                          │               │                          │
│ poll thread:             │               │                          │
│   wait_pop_ready          │               │                          │
│   on_buffer_collected →  │               │                          │
│     copy_perf/phase      │               │                          │
│   notify_copy_done       │               │                          │
│                          │               │                          │
│ rtStreamSynchronize      │               │                          │
│ stop()                   │               │                          │
│   join mgmt + poll       │               │                          │
│ read_phase_header_meta   │               │                          │
│ reconcile_counters       │               │                          │
│   sanity-check leftovers │               │                          │
│   + 2-bucket cross-check │               │                          │
│ export_swimlane_json()   │               │                          │
│ finalize(free)           │               │                          │
└──────────────────────────┘               └──────────────────────────┘
```

**Lifecycle** (`device_runner.cpp`):

```text
init_chip_swimlane()
  chip_swimlane_collector_.initialize(num_aicore, ..., output_prefix_)
  kernel_args_.args.chip_swimlane_data_base = chip_swimlane_collector_.get_chip_swimlane_setup_device_ptr()
  kernel_args_.args.chip_swimlane_aicore_rotation_table =
      chip_swimlane_collector_.get_aicore_ring_addr_table_device_ptr()
chip_swimlane_collector_.start(thread_factory)   ← mgmt + poll threads
launch AICPU / AICore
rtStreamSynchronize
chip_swimlane_collector_.stop()                  ← join mgmt + poll, drain final batch
chip_swimlane_collector_.read_phase_header_metadata()
chip_swimlane_collector_.reconcile_counters()    ← sanity-check + 2-bucket cross-check
chip_swimlane_collector_.export_swimlane_json()
chip_swimlane_collector_.finalize()
```

[`ChipSwimlaneCollector`](../../src/common/platform/include/host/chip_swimlane_collector.h)
on a5 inherits the same CRTP base
([`profiling_common::ProfilerBase`](../../src/common/platform/include/host/profiler_base.h))
as a2a3 and parameterizes
[`BufferPoolManager`](../../src/common/platform/include/host/buffer_pool_manager.h)
with `ChipSwimlaneModule` (`kBufferKinds = 4`). The collector source is
shared — `src/common/platform/{include,shared}/host/` — so the only
a5-specific glue is the 5-callback `MemoryOps` and the per-tick shm mirror.

a5's per-thread AICPU flush hooks (`chip_swimlane_aicpu_flush` /
`chip_swimlane_aicpu_flush_phase_buffers`) are the only data path on the
records side — host never reads from `current_buf_ptr` to recover
records. `reconcile_counters` is purely passive: it logs an error if
any `current_buf_ptr` is non-zero with a non-empty buffer (a
device-flush bug), then runs the two-bucket cross-check
`collected + dropped == device_total` per pool (PERF, SCHED_PHASE,
ORCH_PHASE), same shape as a2a3.

### 5.4 a2a3 vs a5 at a glance

| Aspect | a2a3 | a5 |
| ------ | ---- | -- |
| Task record | `ChipSwimlaneAicpuTaskRecord` (32 B) + `ChipSwimlaneAicoreTaskRecord` (32 B) | identical |
| Phase record | `ChipSwimlaneAicpuSchedPhaseRecord` (64 B) + `ChipSwimlaneAicpuOrchPhaseRecord` (32 B) | identical |
| AICore head-slot rotation protocol | identical | |
| AICPU commit on FIN | identical | |
| Buffer model | rotating pool (free + ready queues) per kind | identical |
| Ready queue | per-AICPU-thread, multiplexes 4 kinds via `ReadyQueueEntry::kind` | identical |
| Host threads | split mgmt + collector shards, streams during execution | same split mgmt + collector shards (5 = `PLATFORM_MAX_AICPU_THREADS` vs a2a3's 4) |
| Host-class shape | `ProfilerBase<ChipSwimlaneCollector, ChipSwimlaneModule>` (`kBufferKinds = 4`) | identical — one shared collector under `src/common/platform/` |
| Host transport | `halHostRegister` shared memory | host-shadow `malloc` + per-tick `rtMemcpy`/`memcpy` |
| `MemoryOps` callbacks | 3 (`alloc`, `reg`, `free_`) | 5 (+ `copy_to_device`, `copy_from_device`) |
| `reconcile_counters` | passive cross-check (collected + dropped == device_total) | identical |
| Lifecycle | `initialize` → `start` → `stop` → `read_phase_header_metadata` → `reconcile_counters` → `export_swimlane_json` → `finalize` | identical |

## 6. Overhead

chip swimlane is opt-in and zero-overhead when disabled — without
`--enable-chip-swimlane` neither host nor device allocates the L2
perf shared region and the timing-write code paths are skipped.

Levels 1–4 include frequency sampling. There is no separate frequency
switch. Host polling can use three threads per device and issue about
1,200 DCMI calls per second. The first recording can pay a one-time DCMI
initialization cost. The last recording waits for outstanding calls when
it releases the sampler. On device failure the collector joins its writer
and readers, then drops the references held by unpublished recordings
before reset. The last owner stops and joins the polling threads.

Each retained collector using Host polling reserves about 1.16 MiB for
samples and clock pairs, even when collectors share one device sampler.
If this would leave less than the 16 MiB minimum working set, the
collector disables Host sampling. For either sampling path the writer
reserves up to 2 MiB from the remaining Host budget before reading a
window. This covers both the full A5 ring and its decoded points. The
writer releases this reservation after writing the series. If the budget
cannot cover the window, the task file is still published without
`soc_frequency`.

A5 device sampling uses about 1 MiB of device memory per Chip and
copies the recorded samples to the Host during export. The two polling
threads target about 1,200 reads per second even between enabled runs.
The sampler discards results still outstanding at END and joins both
threads during AICPU shutdown. A spare logical CPU can still share resources with
other workloads. Include these costs when interpreting end-to-end timings.

The per-task overhead includes the following operations.

- `get_sys_cnt()` reads at task start / end on AICore.
- Two cache-line writes into the WIP slot.
- The AICPU commit on FIN, which copies the WIP record into the
  ring buffer plus a few metadata fields.

Phase-record overhead, same on both architectures:

- at `--enable-chip-swimlane >= 3` — one 64 B
  `ChipSwimlaneAicpuSchedPhaseRecord` per **emitted phase**, so a scheduler
  iteration that does several kinds of work costs several records; idle
  iterations emit none.
- at `--enable-chip-swimlane >= 4` only — one 32 B
  `ChipSwimlaneAicpuOrchPhaseRecord` per `submit_task()`. Level 3 captures
  no orchestrator records at all (`ChipSwimlaneLevel::ORCH_PHASES` gates
  both the pool allocation and the device-side write).

Both architectures drain buffers concurrently with execution through the
ProfilerBase mgmt/collector pipeline; both a2a3 and a5 use split mgmt plus
collector shards for this profiler, capped at `PLATFORM_MAX_AICPU_THREADS`
(a5 5, a2a3 4). a5
additionally pays per-buffer `rtMemcpy`/`memcpy` round-trips to keep the
host shadow in sync, which overlap with device execution.

`--rounds > 1` disables chip-swimlane collection so the steady-state
benchmark is not perturbed.

## 7. Limitations

### 7.1 a2a3

- Records can be lost on device when both the per-core / per-thread
  free queue and the host's recycled pool are empty for too long.
  AICPU increments `dropped_record_count` and continues; the host's
  `reconcile_counters()` reports `collected + dropped == total` per
  pool. If `dropped > 0`, raise `PLATFORM_PROF_BUFFERS_PER_CORE` /
  `PLATFORM_PROF_{SCHED,ORCH}_BUFFERS_PER_THREAD` so the recycle pool has more
  headroom.
- A non-zero `current_buf_ptr` **over a non-empty buffer** after
  `stop()` is logged as ERROR and never recovered — host treats
  device flush as the sole data path. Such a leftover indicates an
  AICPU flush bug, not a tail loss to tune around. A non-zero
  pointer over an *empty* buffer is normal: a phase pool that
  published nothing, or whose final enqueue failed (charged to
  `dropped`, count reset), keeps that buffer on its head, and the
  next run's `chip_swimlane_aicpu_init_phase()` reuses it in place
  rather than popping another free-queue entry.
- `a2a3sim` exercises the export pipeline; the simulated device
  clock is not realistic for absolute-timing analysis. Use real
  hardware for steady-state numbers.

### 7.2 a5

- Buffers are fixed-size but **rotated**, so a long run is not bounded by
  one buffer's capacity. A record is dropped when the producer cannot get a
  replacement buffer — the pool's free queue is empty because the host has
  not refilled it yet — or when the ready-queue enqueue fails; AICore
  additionally drops on its own slot guard when its free queue is empty.
  Hitting `PLATFORM_PROF_BUFFER_SIZE` / `PLATFORM_PHASE_RECORDS_PER_THREAD`
  inside a buffer is a defensive path that rotation should have prevented.
  Every drop bumps `dropped_record_count`, which the host surfaces in the
  finalize log line. The tuning knobs are therefore **pool depth and
  replenishment rate** — `PLATFORM_PROF_BUFFERS_PER_CORE`,
  `PLATFORM_AICORE_BUFFERS_PER_CORE`,
  `PLATFORM_PROF_{SCHED,ORCH}_BUFFERS_PER_THREAD`, `PLATFORM_PROF_SLOT_COUNT`
  in [platform_config.h](../../src/a5/platform/include/common/platform_config.h)
  — not the per-buffer record counts.
- `a5sim` exercises the export pipeline; the simulated device
  clock is not realistic for absolute-timing analysis.

### 7.3 Common

- Chip-swimlane collection is disabled when `--rounds > 1` is in use.
- The current implementation captures incore-level scope only —
  L3 composition and orchestrator-internal sub-tasks are visible
  through the orchestrator phase summary, not as nested swimlane
  scopes.

## 8. FAQ / Debug Guide

**No `chip_swimlane_records.json` produced.** Check that
`--enable-chip-swimlane` was passed. Look under `<output_prefix>/recording_*/execution_*/`.
`--rounds > 1` disables chip-swimlane collection.

**`merged_swimlane.json` is missing.** `swimlane_converter` runs
automatically after a SceneTest with `--enable-chip-swimlane`; if it
did not, run it manually:

```bash
python -m simpler_setup.tools.swimlane_converter outputs/<case>_<ts>/recording_0/execution_1/chip_swimlane_records.json
```

**Tasks show as `task(<task-id>)`.** The converter lacks kernel IDs.
For A5 HBG Calendar L1/L2 Graph members, check `graph_instances` and
`graph_kernel_ids` in the raw capture. If `metadata_complete` is false and
the entire instance section is missing, a name map alone cannot restore
Graph numbering or colours. Recapture with sufficient Host budget. If an
instance row lacks its template index, recapture with the runtime from
the converter's checkout. For other tasks,
re-run with `--enable-dep-gen`, or
drop a `deps.json` from a prior `dep_gen` capture next to the records
and re-run the converter — see
[§3.5](#35-dependency-arrows-from-dep_gen).

**Tasks show as `func_<id>` instead of human names.** The converter
resolved the `func_id`, but the CALLABLE spec lacks `"name"` fields
or `name_map_<case>.json` was not produced. See [profiling-name-map.md](profiling-name-map.md).

**Some tasks missing from the swimlane.** Likely dropped on device
because the buffer pool ran out. On a2a3 check
`reconcile_counters()` output for non-zero `dropped`; raise
`PLATFORM_PROF_BUFFERS_PER_CORE` /
`PLATFORM_PROF_{SCHED,ORCH}_BUFFERS_PER_THREAD`. On a5 raise
`PLATFORM_PROF_BUFFER_SIZE`.

**`current_buf_ptr` non-empty at finalize on a2a3.** The host logs
this as ERROR and does not recover. AICPU did not flush its
active chip swimlane buffer at run end. Check the AICPU flush path runs
for every thread that produced records.

**Phase records empty.** Either the runtime did not emit phase
data or phase initialization did not run. Both a2a3 runtimes and a5
`tensormap_and_ringbuffer` provide the dummy-task path; a5
`host_build_graph` does not. On both architectures collection is gated on
`ChipSwimlaneDataHeader::num_sched_phase_threads > 0` (sched) or
`num_orch_phase_threads > 0` (orch). Verify the runtime calls
`chip_swimlane_aicpu_init_phase()` in its scheduler init path; check the host's
`ChipSwimlaneCollector::initialize` zero-inits the relevant metadata
fields.

**`dispatch_time_us` < `finish_time_us` mismatch.** Verify the runtime
overwrites `task_id` with the full encoding on FIN
(`tensormap_and_ringbuffer` does
`(ring_id << 32) | local_id`); a half-filled record means AICore
wrote the WIP slot but AICPU never committed.

**Scheduler-overhead deep-dive missing from converter output.**
This is expected: the converter does not run `sched_overhead_analysis`.
Capture `deps.json` and `chip_swimlane_records.json` in separate runs, then
pass both paths to the analysis CLI; see `simpler_setup/tools/README.md`.

## 9. Related docs

- [l2-timing.md](l2-timing.md) — the everyday L2 numbers: `[STRACE]`
  host_wall / device_wall, plus Total / Orch / Sched straight from the
  `SIMPLER_DFX` device-log markers (no swimlane capture, works with
  `--rounds > 1`); the lighter alternative when you don't need the
  per-task / phase deep dive.
- [profiling-framework.md](profiling-framework.md) — shared
  host-side collector framework (a2a3 only).
- [profiling-name-map.md](profiling-name-map.md) — `func_id` →
  human name mapping for swimlane labels.
- [chip-level-arch.md](../chip-level-arch.md) — host / AICPU /
  AICore program boundaries this feature spans.
- [task-flow.md](../task-flow.md) — where AICPU dispatch and
  completion sit in the per-task state machine.
- `simpler_setup/tools/README.md` — `swimlane_converter` /
  `sched_overhead_analysis` CLI reference.
