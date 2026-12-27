# Device phase timing

AICPU producers record two raw counter readings per interval. Host reduces
those readings after completion, converts them to nanoseconds and emits
`[STRACE]` markers. The device hot path carries no strings or registration
calls. Detailed per-task and per-loop events use the separate Chip Swimlane
collectors.

## Fixed phases (implemented)

The platform owns `RunWall` and `Executor`. Each runtime defines one ordered
table in [TMR](../../src/common/tensormap_and_ringbuffer/runtime_device_phases.h)
or [HBG](../../src/common/host_build_graph/runtime_device_phases.h).
For example, TMR declares GraphBuild with this row and measures it at the
start of the corresponding scope.

```cpp
// Phase, parent, track, optional display label
X(GraphBuild, Execute, Runtime)

// In AicpuExecutor::run, reuse the resolved role.
DFX_SCOPE(GraphBuild, thread_idx);
```

Host and AICPU compile the same rows into consecutive slots, starting at
`RuntimeBegin`. Append a row after its parent to preserve existing slot numbers.
A ninth runtime phase fails compilation. The device writes only the two ticks
to its slot. `DFX_SCOPE(GraphBuild)` uses the bound execution role when the
caller omits the index. Use `AicpuPhaseTimer` for explicit boundaries or to
reuse existing counter readings.

Host converts each PascalCase phase name to a snake_case marker ID at compile
time. The example yields `di=graph_build dp=execute dt=AICPU_Runtime dl=AICPU_GraphBuild`.
A fourth column overrides the default label. The platform maps the `Execute`
parent to RunWall in simulation, which has no executor boundary.

Host converts each declaration to four fields on the phase marker.

| Field | Meaning |
| ----- | ------- |
| `di` | Unique phase ID within the invocation. |
| `dp` | Parent ID, omitted on RunWall. |
| `dt` | Serial track. Concurrent siblings use distinct tracks. |
| `dl` | Display label. Underscores in labels and track names render as spaces. |

For example, `di=sched dp=execute dt=AICPU_Scheduler dl=AICPU_Sched` puts
Sched under Execute in the tree and on the scheduler track in the timeline.
The tree, Host Swimlane and `--rounds-table` use the same parent chain and
check time containment within one invocation. Only ancestors on the same
track enclose a rendered slice.
Missing parents, duplicate IDs, intervals outside a parent and overlapping
siblings on a serial track prevent placement. The original measurements
remain in the log. The rounds table excludes invalid phases from averages
and computes Effective only for rounds with valid Orch and Sched windows.

### Entry, execute and exit

These spans apply to HBG and TMR on A2/A3 and A5, and to HBG on A6.
With device timing enabled, each execution role records an internal
`AicpuPhase::Executor` window. The host takes the earliest call and latest
return across roles and derives three [child spans](host-trace.md#span-tree)
from the same run's `RunWall`.

* `entry` = first call to `aicpu_execute` − first Simpler AICPU callback entry.
* `execute` = last return from `aicpu_execute` − first call to `aicpu_execute`.
* `exit` = last pre-return timestamp across all callbacks − last return from `aicpu_execute`.

The executor window must lie inside `RunWall`. The host emits only positive
durations. `entry` starts at `ts=0` and `exit` ends at the end of `RunWall`.
The three spans share the same boundary offsets after conversion to nanoseconds.
Simulation measures RunWall from the host clock and has no executor boundaries.
TMR's `Preamble` measures initialization inside `aicpu_execute`, after `entry`.
Overlapping subphases such as `orch` and `sched` must be counted only once.

### Scheduler window

| Runtime | Marker | Boundaries |
| ------- | ------ | ---------- |
| TMR | `device_wall.sched` | First scheduler entering dispatch through the last scheduler finishing dispatch and completion. |
| A2/A3 HBG | `device_wall.sched` | First scheduling loop entry through the last loop exit across dispatchers, the completion resolver and any graph materializer. Initialization and core retirement lie outside the window. |
| A5/A6 HBG | `device_wall.calendar` | AICPU publication of Calendar START through the last successful retirement acknowledgement observed by a nonempty partition. |

These are elapsed windows. Calendar includes AICore execution and the exit
handshake. Its endpoint precedes the release writes that follow the last
acknowledgement. A late acknowledgement still counts if the partition
recovers after a timeout. The timeout error remains visible to the caller.
The completion owner publishes the window only after all cores
have retired. [AICore Wall](host-trace.md#span-tree) measures the separate
business-kernel window. HBG builds the graph on the Host, where
`chip.run.bind.host_orch` records orchestration when bind detail is enabled.

### Buffer layout & flow

* Host allocates one fixed buffer with layout `DevicePhaseBufferHeader |
  AicpuPhaseRecord[] | TaskTimingRecord[]`. The 32-byte header precedes ten
  phase records and sixteen task timing records per launch thread. This
  totals 2,528 bytes on A2/A3 and 5,856 bytes on A5 and A6. Each row
  reserves eight runtime slots between the two platform slots. Host and
  AICPU must use the same runtime declaration.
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
  [device markers](host-trace.md#span-tree) with `clk=dev`.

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

Both onboard and simulation pass a null timing base when disabled. Onboard
also skips timing transfers in both directions. Basic phase timing, including
TMR Orch and Sched, works with `SIMPLER_DFX=0`. Detailed Chip Swimlane events
and per-thread profiling logs keep their own controls.

### Reading the phases

The TMR tree groups the measured intervals by ownership. Siblings can overlap
when different execution roles progress concurrently.

```text
RunWall
├─ Entry
├─ Execute
│  ├─ Preamble             executor initialization and wait
│  ├─ GraphBuild           orchestrate() across participating roles
│  │  ├─ Config Validate   configuration and argument validation
│  │  └─ SM Reset          shared-memory reset and binding
│  ├─ Orch                 orchestrator submission
│  ├─ Sched                scheduler dispatch and drain
│  └─ PostOrch             cleanup by the participant that claims deinit
└─ Exit
```

Use the [rounds table](l2-timing.md) to compare overlapping roles.
It computes Effective as the earliest start through the latest end of Orch
and Sched only when both exist. Adding their durations double-counts overlap.
HBG reports Sched or Calendar under Execute and has no device Orch phase.

### Sim

Sim measures RunWall with `steady_clock` from before simulated AICore
thread creation through the latest return from `aicpu_execute` among
executing callbacks. Each callback writes its own elapsed time. The host
reduces these values after joining the workers. Runtime phases use the
first completed phase's earliest start as their relative origin. There
are no absolute callback ticks for cross-run placement. WSE simulation
reports its own wall only.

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
