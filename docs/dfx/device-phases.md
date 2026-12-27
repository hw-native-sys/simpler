# Device-side phase timing — fixed AICPU phases + the variable-phase plan

The AICPU **cannot write the host log on its hot path** — logging perturbs the
very timing it would measure, and the AICore side has no log path at all.
Instead it **stamps raw `get_sys_cnt_aicpu()` cycles into a host-allocated
buffer**; the host reads the buffer back after stream-sync and converts cycles
→ ns. This is how `device_wall` has always worked; this doc describes the
generalization to a fixed set of phases, and the design for variable phases.

## Fixed phases (implemented)

On A2/A3, A5 and A6, onboard `RunWall` spans the earliest entry into a
Simpler AICPU callback through the latest timestamp just before a callback
returns. It includes callbacks filtered out by the affinity gate, entry
initialization, execution and completion cleanup. Platform work before the
first entry and after the last return lies outside this window.

`enum class AicpuPhase` (`src/common/platform/include/common/device_phase.h`):

| Phase | Window |
| ----- | ------ |
| `RunWall` | AICPU callback window (`device_wall`, phase 0) |
| `Executor` | Internal onboard window from the first call to `aicpu_execute` through the last return |
| `Preamble` | executor init + wait-for-init before orchestration |
| `SoLoad` | orchestration-SO `dlopen` (real cost only on a first/changed callable; ~0 when cached) |
| `GraphBuild` | `orchestrate()` — submit tasks (the scheduler dispatches concurrently). **A container** for the two prep sub-phases below plus the `OrchWindow`/`SchedWindow` work. |
| `ConfigValidate` | (inside `GraphBuild`, orch thread) `config_func()` + arg-count validate |
| `SmReset` | (inside `GraphBuild`, orch thread) SM/ring reset + finalize + bind, up to releasing the scheduler threads |
| `PostOrch` | last-thread teardown after the run completes — a2a3 deinit invalidates host-DMA/SDMA-published state before reset; a5 resets scheduler state without cache invalidation. Stamped only on the thread that finishes last, so it is the real teardown tail, strictly after `sched`. |
| `OrchWindow` | orchestrator thread's submit window (the former device-log `orch_start/end`) |
| `SchedWindow` | scheduler thread's dispatch window (the former device-log `sched_start/end`) |

`ConfigValidate` and `SmReset` break out the per-run prep the
orchestrator thread does **inside `GraphBuild`, before the `OrchWindow` opens**
(the scheduler threads spin-wait on `runtime_init_ready_` across this whole
region). The orchestrator stamps both phases. Construction runs separately
on the control stream before the first invocation.

`OrchWindow` / `SchedWindow` replace the device-log `Orch` / `Sched` lines for
everyday use: the orchestrator and each scheduler thread store their
already-measured window into the host buffer, the host reduces across threads
(`Sched` = `min(start)..max(end)` over the scheduler threads) and emits them as
markers. The verbose per-thread `orch_start=…` / `sched_start=…` / `Scheduler
summary` (loops, tasks_scheduled) device-log lines are gated behind
`SIMPLER_ORCH_PROFILING` / `SIMPLER_SCHED_PROFILING` (default off) as an opt-in
deep-dive — see [l2-timing.md](l2-timing.md).

### Entry and exit

These spans apply to HBG and TMR on A2/A3 and A5, and to HBG on A6.
With device timing enabled, each execution role records an internal
`AicpuPhase::Executor` window. The host takes the earliest call and latest
return across roles and derives two [child spans](host-trace.md#span-tree)
from the same run's `RunWall`.

* `entry` = first call to `aicpu_execute` − first Simpler AICPU callback entry.
* `exit` = last pre-return timestamp across all callbacks − last return from `aicpu_execute`.

The executor window must lie inside `RunWall`. The host emits only positive
durations. `entry` starts at `ts=0` and `exit` ends at the end of `RunWall`.
Simulation and older traces lack these boundaries, so neither span can be inferred.
TMR's `Preamble` measures initialization inside `aicpu_execute`, after `entry`.
Overlapping subphases such as `orch` and `sched` must be counted only once.

### Buffer layout & flow

* Host allocates one fixed buffer with layout `DevicePhaseBufferHeader |
  AicpuPhaseRecord[] | TaskTimingRecord[]`. The 32-byte header precedes ten
  phase records and sixteen task timing records per launch thread. This
  totals 2,528 bytes on A2/A3 and 5,856 bytes on A5 and A6. The additional
  `Executor` record changes the row stride and task timing offset. Rebuild
  and deploy the Host, AICPU and AICore binaries together, including custom
  runtime binaries.
* On A5, a single AICPU entry callback resets the whole buffer on each
  invocation, including each replay. Each callback saves its entry timestamp
  locally. The gate publishes the reset before callbacks write their records.
  The reset falls inside `RunWall` and adds no H2D task.
  The callback echoes the allocation's generation into the header. Host
  readback requires a complete submission and a matching generation, so a
  skipped entry cannot contribute a previous invocation's timestamps.
  The generation check cannot verify that the executor implements the reset.
* A2/A3 and A6 queue the reset with launch metadata on the AICPU stream before
  the entry fork. The slot retains the pinned source until completion or
  quarantine. Simulation resets its host mirror directly.
* All paths publish the buffer address
  into the AICPU SO via `set_platform_phase_base()` — a plain global + `extern "C"`
  setter, exactly like `set_platform_dump_base` / `set_platform_chip_swimlane_base`
  (onboard: `kernel.cpp` from `KernelArgs::device_wall_data_base`; sim: the host
  dlsym's the setter). **No C++ `thread_local`** (per
  [dynamic-linking.md](../dynamic-linking.md)).
* Onboard `kernel.cpp` indexes `RunWall` by the gate's unique
  `callback_index`. The executor and scheduler index subphases by the
  execution role from `platform_aicpu_affinity_thread_idx()`. The same
  numeric index can refer to different callbacks in the two sets of records.
* After every AICPU thread arrives at the existing completion gate, the last
  thread scans the task-timing dispatch records once and writes the header's
  `task_timing_tail_used` bit. This is outside the scheduler dispatch hot path;
  capture-disabled runs only pay a null-base check at this once-per-run point.
* With timing enabled, A5 Program runs on runner-owned streams queue a single
  asynchronous D2H copy of the complete image into the slot's pinned output
  storage. The AICPU stream waits for AICore completion before the copy and
  records its completion event after it. This also applies to runs with no
  Host output tensors. A rejected enqueue fails the run and closes runner
  admission under the [partial launch rules](../design/run-completion-fence.md).
  Direct readback, including the pinned-memory fallback,
  reads the header and phases first and copies the tail only if used.
* After completion, `DeviceRunnerBase::read_device_wall_ns` checks the phase
  generation, reduces each phase across its records as `max(end) - min(start)`,
  and reads task timings only if the header marks the tail in use.
  The host caches per-phase ns (`last_device_phase_ns`) and emits
  [device markers](host-trace.md#span-tree) with `clk=dev`. The internal
  `Executor` window has no separate marker.

### Gating device-domain markers

Host spans remain enabled by default. To collect device markers as well, set
`SIMPLER_DEVICE_STRACE_ENABLE=1` for the run. Unset, empty, and other values
leave ordinary device timing off. The runtime checks the setting on each run.
Keep it in effect through completion of asynchronous work.

Mixed Host/Device chip swimlanes automatically collect the timing needed to
align clocks. This applies when the run has a finished Host phase recording,
an output prefix and chip swimlane level 3 or higher. Other collectors can run
without device timing. Both Host and device markers require a build with
`SIMPLER_HOST_STRACE=1` and a log threshold that admits `TIMING`.

Onboard, disabled capture passes a null base, skips AICPU stamping and avoids
timing transfers in both directions. Simulation applies the setting when
emitting markers.

### Reading the phases — they nest and overlap, don't sum them

The phases are **not a flat partition** of the wall — they nest, and some run
concurrently. Use each span's `ts` (device-domain start offset) + `dur` to see
the structure, not the bare durations:

```text
device_wall (RunWall)                 ── time flows top → bottom (sequential) ──
│
├─ entry                                 callback entry and affinity gate
├─ preamble                              executor init + wait-for-init
│
├─ graph_build  (CONTAINER):
│    │
│    ├─ config_validate   ┐  prep (sequential, orch thread)
│    ├─ sm_reset          ┘
│    │
│    └─ Effective         ← orch & sched run SIDE BY SIDE (concurrent):
│         ┌──── orch (OrchWindow) ────┐   ┌──── sched (SchedWindow) ────┐
│         │ orchestrator submits tasks│   │ scheduler dispatches/drains │
│         └───────────────────────────┘   └─────────────────────────────┘
│              (finishes first)                 (outlasts orch)
│
├─ post_orch                             last-thread teardown (deinit), after sched
└─ exit                                  completion cleanup through the final timestamp
```

The vertical axis is time: `preamble → graph_build → post_orch` are **sequential**
(top to bottom), and inside `graph_build` the prep phases are sequential too. Only
`orch` and `sched` are drawn **side by side** because they are **concurrent** — both
start when the schedulers are released, and `sched` outlasts `orch` (the scheduler
keeps dispatching after the orchestrator has submitted everything). `«Effective»`
is **not a stamped marker** — `orch` and `sched` are the two real spans, and
`strace_timing` derives `Effective = max(orch_end, sched_end) −
min(orch_start, sched_start)` (their merged window).

So:

* `device_wall` also covers callback entry and cleanup outside the stamped
  executor subphases.
* `graph_build ≈ prep + Effective`, where `prep = config_validate + sm_reset` (sequential) and `Effective = orch ∪ sched` (the concurrent window).
  You **cannot** add `orch + sched` — they overlap; use their union `Effective`.
* `graph_build − Effective` ≈ `prep` — the front matter, now broken out. See
  [l2-timing.md](l2-timing.md) for how the rounds-table reports `Effective`.
* `post_orch` is stamped **only on the thread that finishes last** (gated on
  `finished_`), so it captures just the `deinit` teardown. (An earlier version
  stamped it on every thread; an orchestrator thread that finished submitting
  early then sat idle waiting for the scheduler, and the cross-thread
  `max(end) − min(start)` reduction absorbed that orch-waits-for-sched overlap
  into `post_orch` — inflating it to tens of ms. It is now the real teardown.)

### Sim

Sim measures `RunWall` with the host `steady_clock` from before simulated
AICore thread creation to the timestamp stored after `aicpu_execute` returns.
The simulated AICPU threads stamp subphases inside the runtime SO.

Sim drives those threads through the basic affinity gate, which — unlike the
onboard filter gate — does not populate `platform_aicpu_affinity_thread_idx()`.
The executor resolves the thread's index anyway (via its own fallback counter)
and publishes it with `platform_aicpu_affinity_set_thread_idx()` before any
stamping, so the per-thread phase-record slot resolves correctly inside the SO.
A phase whose measured duration rounds to 0 (e.g. preamble / graph_build on a
trivial example) is simply not emitted.

## Selective task-timing slots (implemented)

A lightweight way to measure a specific task's window **without** enabling the chip swimlane — no collector
threads, no per-task AICore records, works in `SIMPLER_DFX=0`. See
[l2-timing.md](l2-timing.md) for how it relates to the swimlane's `finish_time`.

* **Opt-in is per task, by tagging.** Orchestration calls
  `CoreTaskArgs::set_task_timing_slot(id)` (`id` in `0..15`; forwarded by
  `CoreTaskArgsWithDeps`). Untagged is the default sentinel
  (`TASK_TIMING_SLOT_NONE = -1`); an out-of-range id fails through the standard
  invalid-arg path. Enable device markers with `SIMPLER_DEVICE_STRACE_ENABLE=1`
  to see the selected task windows. An untagged task's only added hot-path
  cost is one cache-hot sentinel
  compare; it never reads `get_sys_cnt_aicpu()`.
* **Transport reuses this same buffer.** The id rides the scheduler's hot
  `ChipTaskSlotState` in the `TaskAttrs` byte (bit 3 `is_timed` + bits 4-7 the
  0..15 tag), co-located with the other per-task scheduling flags. The 16 slots
  are a fixed `TaskTimingRecord[16]` **tail** appended after the `AicpuPhaseRecord`
  region in the same device buffer — same base pointer and per-run reset.
  A 32-byte header at the front lets direct readback skip the tail D2H when
  no task was tagged (saving 1536 bytes on a2a3 and 3584 bytes on a5 per run).
  The asynchronous path transfers the tail with the prefix because the device
  sets this bit during execution.
  The tail is a distinct record type (dispatch/finish, not start/end) reduced by
  **min(dispatch) / max(finish)**, not an `AicpuPhase`
  (those fire once per run/thread; a slot takes many block/subtask events).
* **AICPU scheduler boundaries.** `dispatch` = the earliest Scheduler
  publication of `DATA_MAIN_BASE` (after payload publish, immediately before the
  register write; the initial gated publication for early/speculative dispatch,
  not the doorbell release). `finish` = the latest Scheduler FIN observation
  across every required block/subtask (after the COND load + `rmb()`, before
  fanin/fanout/**deferred-completion** processing).
* **A5 HBG calendar boundaries.** Each tagged execution contributes its
  AICore kernel entry and return cycles. Each lane owns its slot records.
  The final AICPU thread reduces them into the device-phase tail once all
  lanes have acknowledged retirement.
* **Aggregation is intentional.** Each slot uses
  `min(dispatch)` / `max(finish)` across the contributing executions. **Reusing one slot**
  for several tagged tasks yields the window from the earliest tagged dispatch to
  the latest tagged finish (**duplicate-slot** = merged window). **Distinct
  slots** keep each task's own window, so tooling recovers
  `finish(B) − dispatch(A)`. A **MIX** task's AIC/AIV0/AIV1 subtasks and an
  **SPMD** task's blocks (dispatched by different Scheduler threads) all fold
  into the one tagged slot.
* **Emission & reset.** The last AICPU thread marks the header used when it sees
  any dispatch, including a dispatched-but-incomplete task; the existing
  completeness check still decides what is emitted. Every complete slot
  (dispatch set, finish > dispatch) is
  emitted as a stable `clk=dev` span
  `chip.run.runner_run.device_wall.task_slot_<N>`, retaining start and
  duration so cross-slot intervals are recoverable; `Worker.run()` still returns
  `None`. All slots are reset every run, so a failed/short run cannot leak stale
  data; unset or incomplete slots are skipped. Onboard slots share the start of `RunWall`.
  If that window is missing, the first complete phase supplies the origin.
  With no complete phases, the earliest tagged dispatch supplies it.
* **Thread index.** The fold uses the **Scheduler's own thread index** (not
  `platform_aicpu_affinity_thread_idx()`): `host_build_graph` hands its schedulers
  a local index because the sim affinity gate leaves the affinity idx `-1`, so
  resolving via affinity there would drop every write. Any distinct valid index
  per thread yields the same min/max reduction.
* **Dummy tasks.** `alloc_tensors` builds a kernel-less descriptor that never
  dispatches; its `TaskAttrs` start cleared (untagged) so a recycled ring slot
  cannot leak a stale tag.

Seams: `common/device_phase.h` (`TaskTimingRecord`, `reduce_task_timing_slots`,
buffer-layout helpers), `aicpu/device_phase_aicpu.h`
(`aicpu_task_timing_dispatch/finish(slot, thread_idx)`), the a2a3
`scheduler_dispatch.cpp` / `scheduler_completion.cpp` fold points, and the
reset at A5 entry or on the host, and readback and emission in the runners and `c_api_shared`.

## Variable phases (design, not yet implemented)

Phases entered an **unknown number of times** — per-submit, per-scheduler-loop,
arbitrary nesting — cannot use the fixed-slot buffer: there is no slot count
that bounds them, and the fixed buffer has **no rotation** (nobody recycles a
full buffer). These already have a home: the **chip swimlane orch/sched pools**
(`ChipSwimlaneAicpuOrchPhasePool` / `SchedPhasePool`), which carry a
`head + free_queue` ring that the host drains continuously. That is where
`chip_swimlane_aicpu_record_orch_phase` / `record_sched_phase` already write.

The two tracks split cleanly by **cardinality**, and that split also resolves
how each phase is tagged:

| aspect | fixed (this buffer) | variable (chip swimlane pool) |
| ------ | ------------------- | ----------------------------- |
| cardinality | once per run per thread | many per run (loops / nesting) |
| storage | indexed slot, no rotation | ring with `head + free_queue` rotation |
| tag | a stable slot index → a small closed `AicpuPhase` enum is fine | append-only → no slot needed; use a compile-time `FNV-1a` hash of the call-site name literal so adding a phase is a one-line change with no central registry |

The variable track is intentionally left as a follow-up: a `name_hash`-tagged
RAII scope writing the swimlane ring, with the host recovering hash → name from
the orch SO's `.rodata` (or a dedicated section) so no hand-maintained map is
needed.
