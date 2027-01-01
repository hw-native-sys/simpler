# The `host_build_graph` bind phases

`host_build_graph` builds the task graph on the host before device execution.
The `chip.run.bind` span covers argument copy-in, orchestration and Graph image
packing. The next span, `chip.run.publish_image`, includes execution-image
staging. This page explains how to measure these prepare costs on two decode
networks and where to account for device transfers.

For the marker grammar and the tool's other views, see
[host-trace.md](host-trace.md). For what the runtime records inside `host_orch`,
see [host_build_graph's profiling levels](../../src/a2a3/runtime/host_build_graph/docs/profiling_levels.md).

See [Host Swimlane](../../.claude/skills/host-swimlane/SKILL.md) for capture and
export. The [phase parser](../../simpler_setup/tools/hbg/bind_phases.py) produces
the multi-round statistics described below.

## Host orchestration time

On A2/A3, A5 and A6, Host TIMING emits `chip.run.bind.orch` without
the bind breakdown or per-task record pool. The Host Swimlane shows each
interval on the preparing thread. The [rounds table](l2-timing.md) and
`--tree` sum the intervals for the current run.

| Interval | Work included |
| -------- | ------------- |
| `part=graph` | Run the user entry, submit tasks, resolve dependencies and finish recording. Pack and bind Graphs, plan the tensor heap and lay out the task image. A2/A3 also sizes the ready queues here. |
| `part=image` | After the arena and heap grants, rebase addresses and construct the execution image. A2/A3 compacts the live task data. A5/A6 look up or generate the Calendar and serialize scheduler state. |

When a prepare waits for resources or the worker must retry an incompatible
early prepare, the attempt closes with `retry=1` on its `chip.run` record.
The next attempt gets a fresh invocation ID. The report matches the process,
callable, context, dispatch, run and slot lease to count work across attempts
once. Waits between attempts, argument staging, arena acquisition, image
publication and H2D stay outside Orch.

A complete Host Orch sample requires a graph interval and an image interval
from the final attempt. Earlier image intervals also count toward the total.
If either required interval is missing, the report excludes the incomplete
sample from Orch statistics and keeps the other measurements for that run.
The swimlane still shows each captured interval at its original time.

With `SIMPLER_HOST_TRACE_LEVEL=2`, `orch.heap_plan` shows heap planning in
the graph interval. On A5/A6, `chip.run.bind.calendar` (Scheduler State
Build) covers scheduler state construction in the image interval, including
SRAM counter allocation and image assembly. Its `calendar.plan` child
(Calendar Plan) measures the planning scope.

The optional `host_orch` (Graph Build) and `graph_pack` breakdown segments
below are also included in the graph interval. Adding them to the Orch
total would count that work twice.

## What the segments are

`SIMPLER_HBG_BIND_BREAKDOWN_ENABLE=1` makes the runtime emit one depth-2
`chip.run.bind.<segment>` `[STRACE]` span per measured segment. Most run inside
`chip.run.bind`. The `image_stage` segment keeps the same prefix but runs inside
`chip.run.publish_image` after bind returns. For pinned Program inputs,
`chip.run.launch.enqueue_program_inputs` measures Host submission inside
`chip.run.launch`; its duration is already included in that parent span.
Use the device timeline for DMA duration and overlap.

| Segment | What it covers |
| ------- | -------------- |
| `args` | binding device slices, recording pinned input spans, copying borrowed H2D inputs and registering Host controls. Pure outputs skip input copies. On A2/A3 HBG Program runs with a managed workspace and diagnostics disabled, each call stages read-only H2D inputs in a separate workspace block instead, and the retained buffer grows only to the writable H2D high-water. The buffers are reused, so a steady-state workload allocates no device memory here |
| `arena_build`, `static_arena`, `gm_heap`, `shared_mem`, `runtime_init` | arena layout, GM heap and shared-memory bring-up |
| `host_orch` | orchestration and recording: every task submitted and every sub-task recorded; excludes the later Graph image packing and Graph task binding in `bind_recorded_graphs` |
| `graph_pack` | Preparing Graphs in `bind_recorded_graphs`. A2/A3 packs a framed section for the AICPU launch package. A5 retains a Host snapshot and publishes its resident scheduler image later. WSE builds scheduler templates directly from recordings. This phase excludes Graph task binding and H2D. It is absent when there is no Graph |
| `image_stage` | Onboard runtimes snapshot prerequisites and the compact execution image into run-owned host metadata. Device transfers occur outside this segment. CPU transports without a staging callback copy synchronously here |
| `arena_h2d` | historical synchronous H2D of the arena's copied zone and shared-memory image; retained for old traces, not emitted by the current image-staging path |
| `host_view_close` | dropping the explicit HOST/NONE access registrations after host orchestration and recorder completion; no mapping or device-copy fallback is performed. Historical `count`, `bytes`, and `devcopy` attributes are no longer emitted |

The parser's **control plane** label is the instrumented subtotal
`host_orch + graph_pack + image_stage` for current logs (historical logs use
`arena_h2d` instead), not the complete cost between "the
caller's data is in place" and "the device can start". `bind_recorded_graphs`
runs after the `BindHostOrch` span ends. Graph task binding falls outside all
three segments. `graph_pack` includes staging growth and, on A2/A3 and A5,
header writes and spill copies. On WSE it includes building the templates.
The subtotal excludes heap planning and A5/A6 scheduler preparation.
Use the Host Orch intervals above to include this work.
The < 1 ms target for the complete
control plane cannot be accepted from this subtotal alone.

`args` scales with caller tensor bytes and is excluded from the subtotal.
`host_view_close` stays excluded for historical mapped-view logs, although the
current bind path has no device mappings to close. The `chip.run.bind` span
includes `args` and other bind work and ends before `image_stage`. Use it to
check for work outside the measured segments.

**Two kinds were retired from the set, not merely from the output.** `relocate`
and `sm_h2d` dated from when the shared-memory image was relocated and copied on
its own; it now travels with the compact execution image, itemized by `sm=`.
Both were removed from `HostPhaseKind`. The parser keeps `arena_h2d` for
historical input and `image_stage` for current input; it reports absent segments.

**The subtotal is a sum of measured costs, not an interval.** On a successful
A2/A3 bind with Graphs, execution follows this order (unmarked work is
shown in brackets):

```text
bind_callable_to_runtime_impl:
  args, arena_build, runtime_init, host_orch,
  graph_pack, [Graph task binding],
  static_arena, shared_mem, gm_heap,
  [compact execution-image preparation], host_view_close
publish_run_image_impl:
  image_stage
```

**Where to measure onboard transfers.** The phase artifact excludes
`image_stage` from the device upload lane. On A2/A3 and A5, the RTS packet
carries the runtime descriptor, read-only task records and argument pools.
On each A5 launch AICPU restores the 128-byte shared header and binds ordinary
kernel arguments in GM. Measure [prerequisite transfers](../design/native-hbg-resource-reset.md)
separately.

- **A5 caller-owned runs with a device snapshot.** After the
  `chip.run.prepare_execution` span, `simpler_prepare_caller_run` uploads the
  prerequisites on a private stream and waits for that H2D to finish.
  `simpler_submit_run_on_stream` queues D2D copies of those regions on the
  caller stream before the entry fork. Eager execution and each replay use
  the same copies. The referenced task image stays entirely in the packet.
- **Runs without a device snapshot.** Any prerequisites are copied from
  pinned host memory before the fork. An idle A5 Calendar Program run with
  exclusive ownership can complete this step inside `chip.run.prepare_execution`.

A prepare-only measurement includes any early publication performed during
prepare. Use a caller-owned run to measure the private upload and wait.

A5 Calendar builds schedule ranges on the Host and stages its scheduler image
separately. The AICPU materializer reads the run's Graph images to bind each
invocation's child arguments. Native planning and scheduler-image
publication therefore remain outside `graph_pack`; that segment alone cannot
measure the native Graph setup cost. Include scheduler preparation and
publication when measuring that cost.

**Execution order, emission order and parser display order differ.** Each
span's `ts` records execution time. The trace emits in `HostPhaseKind` order
when publication closes it (or cleanup closes an abandoned bind). The parser's
`PHASE_ORDER` retains its historical display order. Group by `(pid, inv)` and
sum each bind's measured segments; neither log line order nor table row order
is a timeline.

## Prerequisites

```bash
python3 -m venv --system-site-packages .venv     # once per worktree
source .venv/bin/activate
pip install --no-build-isolation -e .            # after every source change
.claude/skills/onboard-arch-precheck/check.sh a2a3   # exit 0 ⇒ this box can run a2a3
```

Both cases are onboard-only and must run through `task-submit`, which holds the
device lock for the whole job (see
[`.claude/rules/running-onboard.md`](../../.claude/rules/running-onboard.md)).

## The two cases

| Property | qwen3-14b decode | DeepSeek-V4 FLASH decode |
| -------- | ---------------- | ------------------------ |
| Path | `examples/a2a3/host_build_graph/qwen3_14b_decode/` | `examples/a2a3/host_build_graph/deepseek_v4_flash_decode/` |
| Entry point | standalone `main.py`, which owns its L2 `Worker` | standalone `main.py`, which owns its L3 `Worker` |
| Devices | 1 | 2 (EP2/TP2) |
| Host tasks (`host_orch tasks=`) | 47 | 129 |
| Graph submissions (`graph_pack submissions=`/`graphs=`) | 40, of 1 Graph | 86, of 8 Graphs |
| Graph boundary | 26 tensors | 118 tensors, 31 scalars |
| First-run compile | seconds | **minutes** (369 kernel sources + an 11.6k-line orchestration) |
| Parameters | device memory; valid fixture streamed once before all rounds | child memory, and `--skip-golden` leaves it uninitialized |
| Marked | `manual` | `manual`, and it has no golden |

The entry point decides how a case's output is captured, which is what the recipe
below has to work around.

**The two count rows name the markers they come from, because they are properties
of the cases and the cases get edited.** They read 47 / 129 tasks and 40 / 86
submissions on `4d31f482`; they previously read 1131 tasks and 20 replays for
DeepSeek-V4, from before its orchestration moved most task submission onto the
recording threads. Re-read them from a current log rather than trusting this
table — a bind's `host_orch` and `graph_pack` spans carry both.

## Recipe A — stable numbers, many rounds

The ready-made invocation for either case lives in the
[standalone driver examples](../../.claude/skills/host-swimlane/references/hbg-examples.md).
`python -m simpler_setup.tools.hbg.bind_phases "$LOG"` turns its log into
per-segment statistics. This section is what the switches mean and why the traps
below exist.

Six rounds is the working minimum: this box is shared, and a single bind has been
seen to land 3.5× off its own minimum. Which statistic to read depends on the
question. For "how long does this path take", take the **minimum of the per-round
sums** — the quietest bind is the closest this box gets to the machine's own cost.
For "did a change move it", see [Comparing two branches](#comparing-two-branches)
below; the answer there is not a minimum.

The standalone drivers execute the model. These settings control what is measured.

| Switch | Why |
| ------ | --- |
| `SIMPLER_HBG_BIND_BREAKDOWN_ENABLE=1` | emits the segment spans at all |
| `--log-level timing` | pins the level the report is read at, and is the only way it reaches the `[stamp]` line; TIMING is already the default, so this records a condition rather than enabling one |
| `TORCH_DEVICE_BACKEND_AUTOLOAD=0` | keeps CPU golden imports from loading `torch_npu`; the `torch_backend_autoload` timing record confirms the effective setting and observed module state |
| `--skip-golden` | Qwen streams valid inputs and skips the reference comparison. Omit this flag for dsv4 so the driver initializes child memory from the fixture before launch. |

**`--log-level` overrides a level that is already TIMING; it does not turn the
records on.** There is one control point and it is the Python logger named
`simpler`: [`python/simpler/_log.py`](../../python/simpler/_log.py) sets it to
TIMING at import when nothing else has, and `Worker` snapshots that logger's
effective level once — feeding it to the host log and to every forked chip
child, which is why the same level governs the host and device sides.
`configure_logging()` in
[`simpler_setup/log_config.py`](../../simpler_setup/log_config.py) is the only
way a CLI moves that snapshot; there is no environment variable.

The recipe passes `--log-level timing` anyway, because **the level is the one
measurement condition with no record of its own in the log.** Autoload state has
`torch_backend_autoload`; the level has nothing, so a run that omits the flag
leaves it implicit in whichever default that commit compiled in. Two arms of a
cross-commit A/B could then run at different levels with neither `[stamp]`
showing it — the same silent-mismatch failure the autoload record exists to
prevent. Passing it puts the level in the stamp, where a `diff` of the two first
lines catches a mismatch.

SceneTest and both standalone drivers emit one `torch_backend_autoload`
record per interpreter after torch-dependent argument preparation and before
the first dispatch. `effective` reports the environment's dispatch-time intent
using torch's current private autoload predicate; `torch_npu_loaded` reports the
observed module state and is the authoritative field if the environment changed
after torch was imported. `raw` is the JSON-encoded environment value (`null`
when unset); values longer than 64 characters carry their first 64 characters
and `raw_truncated=true`, keeping the record single-line and bounded.

Both cases now run through standalone `main.py` drivers. Qwen owns its L2
`Worker` in the invoked process, while dsv4 owns its L3 `Worker`; neither needs
module-runner `--runtime` / `--level` forwarding to expose the segment spans.

A 2-rank case emits one bind per rank per round, so six rounds is twelve binds.
Pass `--rounds` to the driver. The parser identifies ranks by process ID and
drops the first bind of each rank by default.

### Measure onboard bind without submitting the kernel

Set `SIMPLER_HBG_HOST_PHASE_RECORDS_ENABLE=1` before initializing the worker.
In a native HBG benchmark, use an initialized context, a registered callable,
fresh run storage, a valid descriptor and a nonempty `config.output_prefix`.

```cpp
int rc = simpler_prepare_run(ctx, run, callable_id, args, &config, &descriptor);
if (rc == 0) {
    rc = simpler_finalize_run(ctx, run);
}
```

Check `rc` for preparation or cleanup failures. Finalization releases the slot
even if the diagnostic file cannot be written. Confirm that
`<output_prefix>/host_phase_records.jsonl` contains a new record for this
invocation before reporting timings.
This sequence skips the model kernel and delivers no outputs. Preparation
can allocate device buffers, copy inputs and publish an A5 Calendar image.
On a cold A5 Program context it can also launch `simpler_aicpu_query_topology`
and synchronize its stream. This probe counts toward cold preparation time.
Use the normal launch, wait and finalize sequence for device latency and
output checks.

### Reading the segments out

The parser groups the segments automatically. To inspect the raw spans,
use the numbers-mode command log from the skill.

```bash
grep -oE 'name=chip\.run\.bind\.[a-z0-9_]+ ts=[0-9]+ dur=[0-9]+[^[]*' "$LOG"
```

The character class has to admit digits, or it drops every `arena_h2d` — the
historical segment name containing digits. Current `image_stage` itemizes the
execution-image snapshot, not an executed H2D.

Each span carries `ts` (a `CLOCK_MONOTONIC` timestamp), `dur`, `pid` and `inv`,
plus the segment's own attributes — the six kernel counters on all of them, then
`tasks=`, `heap_raw=`, `heap_planned=` and `heap_plan_us=` on A5/A2A3 `host_orch`,
`graphs=`, `bytes=`, `submissions=` and
`spilled=` on `graph_pack`, and `image_stage`'s itemized image snapshot. **A bind is one
`(pid, inv)`**. The Host logger assigns `inv` to the enclosing `chip.run`
invocation. The process ID keeps ranks that write to one stream distinct. Sum the control-plane segments **within each bind**
and take the minimum of those sums. Never sum minima taken across binds; that
total belongs to no bind and can point the wrong way (see below).

**`spilled=` counts recordings that did not fit in retained storage.**
A cold slot starts empty. Repeating the same workload on that slot should
bring the count to zero. A later bind can spill again if it introduces more
or larger recordings.

- A2/A3 and A5 copy spilled recordings into staging during `graph_pack`.
  Its `bytes=` includes Graph headers and alignment.
- WSE builds each scheduler template from the recording in place or from
  its spill buffer. Once the templates own the bytes, WSE can grow the
  recorder arena for the next bind. Here `bytes=` counts aligned recording
  bytes without Graph framing. Repeated invocations share one template.

**Read `bytes=` in the context of its segment.** `image_stage`'s
`bytes=` describes the main image, partitioned by `copied=` and `sm=`; prerequisite
metadata can also be snapshotted in the interval but is not part of that image
size. For an A5 task image with a reference, the optional private upload
covers only prerequisites and their padding. Use the actual transfer size
for bandwidth. The `arena=` value in `static_arena` measures working storage
for the header and task bindings. A Graph invocation's
boundary values live inside `sm=` with the outer Graph task's ordinary argument
pools. `shared_mem` also reports that image's size; neither figure is an additional
device copy count. Historical `arena_h2d` logs measured the synchronous main-image
copy and use the same image-size partition.

The first bind of each rank is warm-up and belongs in neither statistic; drop it
explicitly rather than letting a minimum quietly exclude it.

### Was the segment running or waiting?

Every line also carries the kernel counters, which say what a duration cannot. Each
covers the same span the duration does.

| Field | Source | What it says |
| ----- | ------ | ------------ |
| `cpu_ns` | the bind thread's `CLOCK_THREAD_CPUTIME_ID` | how much of the segment that thread spent **running**, so `dur_ns - cpu_ns` is what it spent **off CPU** — blocked *and* runnable-but-preempted, which the two `*csw` counters separate |
| `rec_cpu_ns` | every recording worker's CPU clock, summed | how many threads' worth of work ran **alongside** — a ratio to `dur_ns`, never something to subtract from it |
| `minflt` / `tminflt` | `getrusage` `RUSAGE_SELF` / `RUSAGE_THREAD` | minor faults for the whole process, and the bind thread's share of them; the difference is the recorders' |
| `nvcsw` / `nivcsw` | `getrusage` `RUSAGE_SELF` | voluntary and involuntary context switches **for the whole process**, so the recorders' switches are in here too. A high `nivcsw` says the box was loaded, not that this code was; neither counter isolates the bind thread — `tminflt` is the only thread-scoped field |

**`rec_cpu_ns` and `tminflt` are Linux-only, and read zero elsewhere.** Sampling
another thread's CPU clock needs `pthread_getcpuclockid` and a per-thread fault count
needs `getrusage(RUSAGE_THREAD)`; Darwin provides neither. That costs nothing where it
matters — a bind is profiled on the silicon it binds to — but on a `*sim` platform
built for macOS a `reccpu` of 0 means "not measurable here", not "nothing ran
alongside". `cpu_ns` uses `CLOCK_THREAD_CPUTIME_ID` for the calling thread and works
everywhere.

```bash
python -m simpler_setup.tools.phase_time_split "$LOG"          # cold and warm, per segment
python -m simpler_setup.tools.phase_time_split "$LOG" --phase host_orch
```

**CPU time comes from per-thread clocks and never from rusage.** `ru_utime` and
`ru_stime` are accounted per scheduler tick — 10 ms at `CLK_TCK=100` — so on a segment
of a millisecond they quantise to either zero or a whole tick, and the values look
plausible one at a time while being noise. A per-thread clock reads the scheduler's
running total in nanoseconds; measured against a busy and a sleeping thread over a
1.29 ms window it resolved both to under 10 µs. The three counters stay on rusage
because they are event counts, which do not quantise.

**On-CPU sends you somewhere different from off-CPU.** A segment that is mostly
on-CPU is running, so split it further by the fault count and by the syscalls inside
its window. A segment that is mostly off-CPU is waiting, and `nvcsw` versus `nivcsw`
says whether it blocked or merely lost the CPU. Reading a fault count without this
split is what let a page-fault tail be chased three times on a segment whose faults
were on threads with spare parallelism — see
[`docs/investigations/2026-08-host-orch-phase-tail-is-page-faults.md`](../investigations/2026-08-host-orch-phase-tail-is-page-faults.md).

The standalone drivers emit device wall time for the same rounds in the `[STRACE]` markers.

```bash
grep -oE 'device_wall ts=0 dur=[0-9]+' "$LOG" | \
  awk -F'dur=' '{printf "%.2f\n", $2/1e6}' | sort -n
```

### Comparing two branches

A branch comparison is a different measurement from a single reading, and two of
its failure modes have already produced wrong answers on this box.

**Compare matching timing scopes.** Historical `arena_h2d` measured a
synchronous main-image copy. Current onboard `image_stage` measures host
snapshotting. The parser warns on `image_stage` reports and rejects mixed
scopes. For end-to-end comparisons, include the full prepare call, submission
and device completion. Report the one-time private upload and wait separately
from per-replay costs. Enqueue time alone cannot establish copy completion.

**Check source coverage before comparing identically named segments.** This
segment's scope has moved twice, and a log carries only the name. At #2353 the
segment was called `graph_upload` and changed from Graph image packing/binding
plus H2D to just the publication copy, leaving packing outside `host_orch`,
`graph_upload` and `arena_h2d` — it had not disappeared or moved into another
one of those segments. On Ascend, today's `graph_pack` measures packing only. A2/A3
delivers Graph images in the AICPU launch arguments. A5 stages its scheduler
image separately. The segment has held three different scopes, and the
parser, which matches names, can detect none of them. Across either boundary,
neither the segment nor the reported control-plane total is a comparable
host-cost metric, even with identical commands and case counts. A log written
before the rename carries `graph_upload`, which the current parser reports as an
unknown segment and leaves out of its total — so an old log's total is not
merely differently scoped, it is also missing that segment's time. Use matching
instrumentation in both arms, or report the separate scopes without claiming an
end-to-end improvement. Do not apply the < 1 ms target to a subtotal taken with
the #2353-era instrumentation, which excluded packing.

**Both arms must be the same ruler, and the log is the only witness you get.** A
baseline missing `TORCH_DEVICE_BACKEND_AUTOLOAD=0` produced a wrong number once:
it alone paid for `torch_npu` grabbing a device on import, and the difference was
attributed to the branch. Compare the `torch_backend_autoload` timing record in
both logs; the measurement recipe produces
`setting=0 raw="0" raw_truncated=false effective=disabled torch_imported=true torch_npu_loaded=false`.
`hbg_bind_phases` prints every distinct record above its table and warns when the
log does not carry one.

The recipe also echoes the command it is about to run, verbatim, as the log's
first line, and `hbg_bind_phases` prints that line above the table:

```bash
diff <(head -1 base.log) <(head -1 measure.log)   # must differ only in the commit
```

An arm with no `[stamp]` line cannot take part in a comparison.

**Interleave the conditions; never run one after the other.** `base` then
`measure` attributes every drift in host load to the branch, and the drift is
larger than most effects worth measuring. Alternate instead —
`base, measure, base, measure` — which gives one minimum-of-sums per arm per
repetition, and require the delta between them to **agree in sign across the
repetitions**. A repetition that disagrees says the run was contended, not that
the effect is small: on one dsv4 bind the Graph segment came out +0.46 ms against
−0.20 ms on the other three, and the same bind carried a run whose `sm_h2d` was
5.93 ms against a 0.6 ms norm.

**One statistic decides: the minimum of the per-bind sums.** Sum the
control-plane segments *within* each bind, take the minimum across the warm
binds, and compare those. A min of sums is not a sum of mins and the two can
disagree in sign — each segment's minimum comes from whichever bind was quietest
*for that segment*, so summing per-segment minima produces a total no bind
achieved. On one dsv4 comparison the sum-of-minima moved −0.30 ms while the
minimum-of-sums moved +0.16 ms, from the same log. `hbg_bind_phases` reports the
minimum-of-sums as its `total` row; never assemble a total by hand from the
per-phase `min` column.

The median and the max in that table are **not** a second decision rule. Read
them for one thing only: a change that lowers the minimum while widening the
range has made the cost less predictable, which is a cost of its own and worth
reporting alongside the minimum.

**Judge a segment the diff does not touch.** `host_orch`'s own scatter on dsv4
spans 2.6–4.9 ms across binds of an unmodified `main` — wider than most changes
being tested — so a ±0.5 ms difference there is not resolvable by comparing
durations however many rounds are run. When a segment matters and its scatter
swamps it, instrument the mechanism instead: a sub-counter around the suspected
work answers in one run what a duration comparison cannot answer in ten.

## Recipe B — one round with a swimlane

The summed `host-orch phase=` lines cannot be placed on a timeline inside
`host_orch`: they are cost shares. The per-event view comes from the runtime's
per-producer record pool. Each orchestrator operation has its own interval.
Qwen writes `host_phase_records.jsonl` in its case directory. The dsv4 driver
uses an L3 worker with two chip ranks. Each rank writes its own file under
`rank0/d0` or `rank1/d0` in the same case directory.

Three conditions must all hold, and the first two produce an empty result
silently:

1. **`SIMPLER_HBG_HOST_PHASE_RECORDS_ENABLE=1`** arms the pool.
   `SIMPLER_HBG_BIND_BREAKDOWN_ENABLE` alone collects segment spans.
2. **A diagnostic flag must be on** for the standalone drivers to set
   `CallConfig.output_prefix`. Both accept `--enable-pmu 2` and
   `--enable-scope-stats`. Only the Qwen driver exposes `--enable-chip-swimlane`.
3. **`--rounds` must be 1.** `rounds > 1` force-disables every diagnostic flag —
   this one does warn, `<flag> disabled: --rounds > 1` per flag
   ([`simpler_setup/scene_test.py`](../../simpler_setup/scene_test.py)), but the
   warning sits in a log whose run otherwise passed.

Device teardown exports the host records collected during bind. For a
[prepare-only measurement](#measure-onboard-bind-without-submitting-the-kernel),
finalization attempts the same export before releasing the slot.

**The flag that satisfies condition 2 also moves the log.** A non-empty
`CallConfig.output_prefix` enables one transient Host-log spool for the whole
process tree under `${TMPDIR:-/tmp}/simpler-host-logs-<root-pid>-<uuid>/`; it does not bind the
logger to that capture. Segment and `[STRACE]` spans leave stderr together, so
Recipe A's `grep -c 'name=chip.run.bind\.' "$LOG"` still reports **0** for a
Recipe B run that worked perfectly. SceneTest consumes the spool before process
exit. A manual workflow that parses after exit must prebind a persistent directory
before the first output run; the automatic session binder preserves it:

```python
import os
from pathlib import Path
from _task_interface import _set_host_log_directory

log_dir = Path(os.environ["SIMPLER_FULL_HOST_LOG_DIR"])
log_dir.mkdir(parents=True, exist_ok=True)
_set_host_log_directory(str(log_dir))
```

Use the [timeline recipe](../../.claude/skills/host-swimlane/references/hbg-examples.md#driver-modes)
to check fresh records for every rank in the case directory `$D`. Each pass
must have nonempty records, zero drops and a host `chip.run.bind` span with
the same `(pid, inv)`. Validate the JSONL files before running `host_trace` because malformed
lines can be skipped during parsing.

Load `$D/host_swimlane.json` in [Perfetto](https://ui.perfetto.dev) or
`chrome://tracing`. Each rank has its own pid lane. The reference captures
had no drops, with 337 records for Qwen and 1887 per rank for dsv4.

## Reading the result

**The first round is cold, and not by a little.** On dsv4's first bind
`static_arena` spends 97.8 ms allocating the 2 GiB ring heap against 0.002 ms on
later binds, and `host_orch` runs 8% long. Recipe B therefore describes
*structure* — the order of operations, the per-operation distribution — while
Recipe A gives the numbers.

**Per-operation records show tails the sums hide.** dsv4's `submit_task` has a
median of 0.28 µs and a maximum of 54.49 µs, a 195× spread that a
`total_ns / count` mean reports as 0.68 µs.

**Not all of `host_orch` is instrumented.** The gaps between records — fanin
computation, tensormap registration, scope bookkeeping — are 22% of `host_orch`
on qwen and 25–30% on dsv4, and they are the second-largest item inside it.
Subtract the records' sum from the segment to see them.

On A5 and A2A3, `heap_raw=` is the orchestration bump usage, `heap_planned=`
is the span used after pure-DAG lifetime reuse (zero added task dependencies),
and `heap_plan_us=` is the standalone planner duration measured outside the
`host_orch` interval. On the `host-orch: heap_plan` timing line, `reused=`
counts buffers sharing storage within the run. `placement_cache_hit=1` means
the planner reapplied offsets from a previous bind to the current task image.
If allocating the cache key or saving a new placement fails, the planner
uses the current bind's computed offsets and leaves existing cached entries intact.
`fallback=1` means the planner kept the raw layout.

`estimated_host_bytes=` covers the ancestry matrix, additional ancestry rows,
buffer records and lifetimes. It includes estimated work refused before
allocation. A cache hit reports the estimate from the original placement,
even though it skips building the ancestry matrix. Auxiliary containers,
the retained cache and total process memory are outside this estimate.
On A2/A3, A5, and A6, the configured `ring_heap[0]` cap bounds on-demand heap growth.
WSE ignores `ring_heap[0]`, sizes its heap directly from orchestration demand, and reports bump usage as `heap_used=`.

**`heap_used=` on `host_orch` tracks the run's GM heap demand.** On A5 it includes
the final aligned Graph output allocation and reports the byte count used for
capacity validation. The timestamp and counters cover orchestration alone.
If A5 orchestration completes and the bind stops before the layout is ready,
`host_orch` still records the interval and omits `heap_used=`.
The `heap=` value on HBG `static_arena` reports the aligned GM heap bytes
required by the run (bounded by `ring_heap[0]` on A2/A3, A5, and A6; WSE sizes
its heap directly from orchestration demand). Use `heap_used=` to compare
the memory demand of different layouts.

## Traps

| Trap | Symptom | What to do |
| ---- | ------- | ---------- |
| Any diagnostic flag on (so, every Recipe B run) | `$LOG` has no `[STRACE]` markers at all, run passes | the output run moved the host log to the process-session spool; parse it before exit or prebind a persistent directory as shown above |
| A `SceneTestCase` with `device_count > 1` run through the module runner | log has zero segment spans, test passes | give the child command `--runtime <rt> --level 3`; a standalone `main.py` case needs nothing |
| `--rounds 6` with `--enable-scope-stats` | no `outputs/<case>_<ts>/` artifacts, plus a `disabled: --rounds > 1` warning | one round for artifacts, many rounds for numbers |
| Only `SIMPLER_HBG_BIND_BREAKDOWN_ENABLE` set for Recipe B | segment spans present, no `host_phase_records.jsonl` | the records are a separate switch: also export `SIMPLER_HBG_HOST_PHASE_RECORDS_ENABLE=1` |
| Comparing a log with no `[stamp]` first line | the parser says so above the table | re-run it through the recipe; conditions cannot be recovered from memory |
| Treating the parser total as the complete control plane | work outside the three segments looks like a host-side win | check the source coverage in both arms; the subtotal now includes Graph image packing but still excludes Graph task binding, compact execution-image preparation and A5 scheduler work |
| Subtracting timestamps for the control-plane subtotal | includes work outside the selected segments | sum the measured segments within each bind; they do not form a contiguous interval |
| Summing per-segment minima by hand | a total no bind achieved; can invert the sign | read the tool's `total` row — the minimum of the per-bind sums |
| `--rounds 1` for numbers | the tool refuses: every bind is a rank's warm-up | six rounds; `--keep-first` only to look at the cold bind deliberately |
| Single bind, or comparing across differently-loaded moments | swings of 3.5× | six rounds, compare minima, keep an untouched segment as a control |
| Reading a **warm** bind as a **steady-state** one | the first few warm binds carry several hundred more `minflt` than the last ones, and a per-bind average built from them is a warm-up figure wearing a steady-state label | the parser drops the cold bind per rank, not the decay after it: on dsv4 `host_orch`'s `minflt` runs 989, 983 (cold), then 114, 173, 54, 3, 13, 13, 11, 8. Take **twelve** rounds and read the last binds, or check the count column is flat before quoting a duration |
| Dividing a total by the bind count | a per-bind figure no bind ever had, inflated by the cold and decaying ones | bucket by bind first and look at the sequence; only quote a mean over binds whose counts already agree |
| `base` then `measure`, sequentially | a load drift reads as the branch's effect | interleave the arms and require the sign to agree per repetition |
| Stale build | mass collection errors, or a `launch_aicpu_num (0)` failure | `pip install --no-build-isolation -e .` after every `HEAD` move |

## Reference numbers

**Historical measurement scope.** These numbers predate #2353, and the segment
was named `graph_upload` when they were taken: its duration includes host
preparation as well as H2D. #2353 then narrowed it to the publication copy
alone, and a later change renamed it `graph_pack`, put preparation back inside it and
removed its H2D. So the row below is neither the current segment's scope nor its
name, and the current three-segment subtotal is not this table's. It is a record
of the old measurement, not a current baseline; a smaller current value alone
establishes no speedup.

Both columns are one measurement session on `main` at **`777d4171`**, host
`host_build_graph`, on one a2a3 die for qwen and two for dsv4, four rounds each with
the warm-up bind dropped — 3 warm binds for qwen and 6 for dsv4, since a
2-rank case emits one bind per rank per round and the parser drops one cold bind per
rank. Durations are the full **range** across those
binds; `heap_used`, every `bytes=` and every count are exact and repeat
byte-identically.

**Warm, not steady-state.** Dropping one cold bind per rank does not reach the steady
state: the decay behind it takes about six binds on dsv4, so a four-round session spends
most of its warm binds inside it. Both columns therefore sit somewhere in the warm-up,
which is another reason to treat them as orientation rather than as a baseline — see the
trap table above.

**For orientation, not thresholds, and pinned to a commit for a reason.** The
machine's other tenants move every duration here, so the range is the point: a
change smaller than the range beside it cannot be demonstrated by comparing two
runs. The counts move too — they are properties of the cases, and the cases are
edited. Re-measure rather than trusting this table; the recipes above are the part
meant to outlive it.

| Measurement | qwen3-14b decode | dsv4 FLASH decode |
| ----------- | ---------------- | ----------------- |
| historical control-plane total † | 1.11–1.53 ms | 3.63–6.81 ms |
| `host_orch` | 0.44–0.75 ms (47 tasks) | 2.60–4.91 ms (1131 tasks) |
| `graph_upload` (this segment's name at that commit) | 0.56–0.96 ms / 40 submissions, 232,320 B † | 0.39–1.14 ms / 20 submissions, 671,144 B † |
| `sm_h2d` † | 0.067–0.068 ms / 233,799 B | 0.54–0.98 ms / 5,620,195 B |
| `arena_h2d` † | 0.035–0.039 ms / 632 B | 0.03–0.10 ms / 632 B |
| `heap_used` | 127,673,344 | 2,038,508,544 |
| device wall | 39.3 ms | does not complete yet (`sched_error_code=5 INVALID_ARGS`) |
| `args` (excluded) | 1.37 s / 40.9 GB, 19 of 20 copied in | 1.48 s / 45.8 GB, 77 of 92 copied in |
| `host_view_close` (excluded, legacy mapping path) | 0.25 s / 40.9 GB | 0.28 s / 45.8 GB |

† The total and three upload rows use the measurement scopes and segment names at
that commit. Before the upload was restructured, `graph_upload`'s `bytes=` also
counted the Graph submission block, `sm_h2d` was still a copy of its own, and
`arena_h2d` was the copied zone alone. On Ascend, `graph_pack` now counts
only the framed Graph images. `image_stage` accounts for the compact execution image,
including its shared-memory region. Neither `sm_h2d` nor `arena_h2d` is emitted.
The segment names, the byte accounting and the timing boundaries have
all changed, so no row here is comparable to a current reading of the
similarly-placed segment.

**dsv4's `args` and `host_view_close` rows no longer describe that case at this
scale.** Both are per-byte costs over what a bind copies in, and dsv4's parameters
now live in child memory: allocated once before the first round, and passed
through without malloc, H2D or a host view. What still crosses is
`num_tokens_per_owner`, the one caller tensor the host orchestrator has to read —
so a bind copies in **1 of its 92 tensors, 8 bytes**. On `dcf7559e8`, 12 binds
(`--rounds 6`, both ranks) measure `args` at 0.036–0.075 ms and
`host_view_close` at 0.0012–0.0030 ms with `count=0 bytes=0`, against 1.48 s and
0.28 s over 45.8 GB above. The same run peaks at 1.31 GiB of host RSS across the
whole process tree under `--skip-golden`, and at 23.4 GiB when the fixture is
streamed in, where the row above cost ~45.5 GB per rank. qwen still copies in its
fixture.

The rows also describe the legacy mapping behavior at the pinned commit. A
current bind uses the caller's existing host buffers as its
orchestration views, so it performs no `halHostRegister` calls and reports
`host_view_close count=0 bytes=0`. On Qwen3-14B this makes the close marker
20.12–24.73 us instead of the 0.25 s shown above. The old `args` figure included
20 registrations in addition to copying 19 tensors in H2D; current `args` retains
the H2D work but removes that registration side.

Three of these deserve reading together. `host_orch` is the whole story on dsv4 —
839 `submit_task`, 743 `record_sub_task` and 272 `alloc_tensors` per bind against qwen's
5, 277 and 2 — and its 2.3 ms of scatter is why a claim about it needs a
sub-counter rather than a stopwatch. At the pinned commit, `args` plus
`host_view_close` are two orders of magnitude above everything else while being
excluded from the control plane: they are copy-in and legacy mapping costs over
the ~41–46 GB of weights, not graph dispatch. Current qwen runs retain the
copy-in cost in `args` but close no mappings; moving dsv4's parameters to child
memory left its bind copying in one 8-byte tensor, whose caller-buffer view also
needs no mapping. The dsv4 execution did not complete on device at the pinned commit.
Its historical figures cover host preparation only.
