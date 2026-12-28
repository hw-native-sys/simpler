# L2 timing from `[STRACE]` markers

Host timing is enabled by default. Set `SIMPLER_DEVICE_STRACE_ENABLE=1`
for device timing. Both use `[STRACE]` markers compiled with
`SIMPLER_HOST_STRACE` and logged at `TIMING`. Use
`simpler_setup.tools.strace_timing` to parse them offline.

A richer channel — the **chip swimlane** per-task / scheduler-phase capture — is
opt-in (`--enable-chip-swimlane`) and documented separately in
[chip-swimlane-profiling.md](chip-swimlane-profiling.md).

> Don't confuse any of these with the host-side runtime-stage seconds a test
> harness prints (`[RUN] runtime done (Ns)`): that is wall-clock around JIT
> compile + CPU golden + Python dispatch, ~1000× the on-device µs below.

## 1. The markers — host_wall / device_wall

`simpler_run()` emits one `[STRACE]` log line per stage (see
[host-trace.md](host-trace.md)). The two headline walls:

| Span | What it measures | Source |
| ---- | ---------------- | ------ |
| **`chip.run`** (host_wall) | Host `steady_clock` delta wrapping the dispatch call — includes Python/host overhead. | host side, around the C-ABI run call |
| **`chip.run.runner_run.device_wall`** | Onboard, first Simpler AICPU callback entry through the last pre-return timestamp, including filtered callbacks. | The host reduces `RunWall` by `max(end) - min(start)` across callback indices. [Sim uses the host clock](device-phases.md#sim). |

Mixed Host/Device chip swimlanes that need a clock alignment log automatically
enable device timing for that run. See [device marker settings](device-phases.md#gating-device-domain-markers).

For both onboard runtimes, [`device_wall.entry`, `device_wall.execute` and
`device_wall.exit`](device-phases.md#entry-execute-and-exit) describe the three
parts of RunWall around and inside `aicpu_execute`.

Both runtimes record [AICPU Sched](device-phases.md#scheduler-window)
under Execute. TMR records AICPU Orch on a separate track. HBG records
[Host Orch](hbg-bind-phases.md#host-orchestration-time) during bind.
Basic markers are available with `SIMPLER_DFX=0`.

Onboard `device_wall` includes the entry gate, AICPU initialization and
completion cleanup. Platform launch and return overhead outside the Simpler
callbacks is excluded.

**Comparing traces.** Onboard builds before [#4055](https://github.com/hw-native-sys/simpler/pull/4055)
used the same `device_wall` marker around `aicpu_execute` on admitted threads.
They measured subphase offsets from the earliest subphase, as simulation
still does. Current onboard offsets start at the first callback entry.
Check the producing build and compare durations and inter-run gaps only
across traces with matching boundaries and clock sources.

For a finer per-stage breakdown of `device_wall` (preamble / SO-load /
graph-build / post-orch) and of the host side (`bind` / `runner_run` /
`validate`), see [host-trace.md](host-trace.md) and the device-phase mechanism in
[device-phases.md](device-phases.md).

## 2. Per-round table — `strace_timing --rounds-table`

To get a per-round table for a `--rounds N` run, **tee stderr to a file and parse
it offline**:

```bash
SIMPLER_DEVICE_STRACE_ENABLE=1 python test_*.py -p a2a3 -d 0 --rounds 100 --skip-golden > run.log 2>&1
python -m simpler_setup.tools.strace_timing run.log --rounds-table
```

```text
  Round      Host (us)   Device (us)     Orch (us)    Sched (us)   AICore (us)
  ----------------------------------------------------------------------------
  0            19436.8        4553.2         434.1        1375.4        1373.9
  Avg Host: 19436.8 us  |  Avg Device: 4553.2 us [1/1]  |  Avg Orch: 434.1 us  |  Avg Sched: 1375.4 us  |  Avg AICore: 1373.9 us  (1 rounds)
```

**Host** is always shown. Other columns appear when at least one round has
a positive measurement. A dash marks a missing sample. Each average uses
only measured rounds and shows the sample count when coverage is partial.

### Column meanings

| Column | Definition |
| ------ | ---------- |
| **Host** | `chip.run` Host wall around the call. |
| **Device** | `device_wall` AICPU RunWall. |
| **Orch** | TMR uses the AICPU `device_wall.orch` window. HBG sums the Host `chip.run.bind.orch` intervals for graph and execution image preparation. |
| **Sched** | AICPU scheduling window for both runtimes on all supported Ascend architectures (`device_wall.sched`). |
| **AICore** | When collected, `…runner_run.aicore_wall` runs from the first business-kernel start to the last business-kernel output barrier. |

The windows can overlap. Compare each role independently. HBG Orch uses the
Host clock and can run concurrently with a preceding invocation on the device.
The reader groups records by `(pid, inv)` for each chip child. It attaches
work from retryable prepares to the resumed round with the same dispatch and
slot lease. The Host column retains the final call's own duration. HBG Orch
requires graph work and the final attempt's image interval. The benchmark
prints a warning if it detects a partial sample.

`tools/benchmark_rounds.sh` runs this tool for you across a set of examples (it
tees each run and renders the table, then builds a cross-example summary).

## 3. Deep dive — per-thread loops / tasks (device log, by eye)

The `[STRACE]` markers carry *durations*, not the per-thread `loops` /
`tasks_scheduled` counters. Those live only in the CANN device log, behind the
opt-in `SIMPLER_ORCH_PROFILING` / `SIMPLER_SCHED_PROFILING` macros (default **off**).
When you need them, rebuild with the macro on and **read the device log
directly** — there is no longer a Python parser for it:

```bash
# build the runtime with the deep-dive lines compiled in
CXX="g++ -DSIMPLER_SCHED_PROFILING=1" python simpler_setup/build_runtimes.py --platforms a2a3
# run, then grep the device log by eye
grep -E 'orch_start=|sched_start=|Scheduler summary' \
    ~/ascend/log/debug/device-0/device-*.log
```

```text
Thread 3: orch_start=86702071725377 orch_end=86702071752336 orch_cost=539.180us
Thread 0: sched_start=86702071724963 sched_end=86702071771552 sched_cost=931.780us
Thread 0: Scheduler summary: total_time=923.660us, loops=743, tasks_scheduled=181
```

For a per-task / Head-Tail / scheduler-phase breakdown, use the swimlane capture
instead (see Related docs).

## 4. Limitations

- **Per-thread `loops` / `tasks_scheduled` counters** are not in the markers —
  for those, rebuild with `SIMPLER_SCHED_PROFILING=1` and read the device log (§3).
- **`Worker.run` returns `None`** — timing is never a return value; it is only
  ever read from the markers.

## 4b. Measuring one task's dispatch→finish without the swimlane

Set `SIMPLER_DEVICE_STRACE_ENABLE=1` and tag a task with
`CoreTaskArgs::set_task_timing_slot(0..15)` to measure its window. AICPU schedulers use dispatch and finish. A5 HBG uses AICore kernel
entry and return. The runtime folds executions into one of 16 fixed slots
and the host emits `…device_wall.task_slot_<N>` `[STRACE]` spans
with the chip swimlane **off**, no collector threads, and in `SIMPLER_DFX=0`
builds. Reuse one slot across tasks for a merged window, or distinct slots to
recover `finish(B) − dispatch(A)`. Full semantics in
[device-phases.md](device-phases.md#selective-task-timing-slots-implemented).

## 5. Related docs

- [host-trace.md](host-trace.md) — the `[STRACE]` marker grammar and the host /
  device per-stage spans.
- [device-phases.md](device-phases.md) — how the AICPU phase windows
  (`RunWall` / orch / sched / …) are stamped and read back.
- [chip-swimlane-profiling.md](chip-swimlane-profiling.md) — the per-task /
  scheduler-phase deep dive.
- `simpler_setup/tools/README.md` — `strace_timing` CLI reference.

### Child memory and round comparisons

`--rounds` does not select a tensor memory policy. SceneTest child memory is an
explicit per-argument `child_memory` declaration and is the same for one or
many rounds. Allocation and initial upload for declared child-memory inputs happen
at case setup, outside `Worker.run` and its round markers. Include setup and
final validation readback when reporting total case time; do not label the
round table alone as end-to-end case latency.

A child-memory argument skips the per-round copy-in path entirely, so `bind.args`
reports a smaller `h2d=` count and fewer bytes for it. Numbers taken
before and after a case declares child memory are therefore not comparable on the
host/bind component; re-measure both arms with identical fixtures, hardware,
round counts and validation settings.

HBG host orchestration accesses separate explicit `HOST/NONE` controls.
`bind.host_view_close` releases those registrations; it does not map device
fixtures or issue scalar device-copy fallbacks. Historical `devcopy` attributes
do not describe this path. See [HBG host data access](../hbg-host-data-access.md)
and [scene-test device-memory fixtures](../testing/child-memory.md).
