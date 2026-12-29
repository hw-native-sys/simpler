# Profiling Levels

This document describes the profiling macro hierarchy and logging control in the simpler runtime.

## Overview

The runtime uses a hierarchical profiling system with compile-time macros to control profiling code compilation and log output. The `enable_chip_swimlane` runtime flag (integer perf_level 0–4) controls data collection granularity (performance buffers, shared memory writes) but does NOT control log output.

## Profiling Macro Hierarchy

Defaults and dependency validation are centralized in
`src/common/task_interface/profiling_config.h`. Runtime headers include that
file before using the macros, so both a2a3 and a5 share the same default
values and compile-time checks.

```text
SIMPLER_DFX (base level, default=1)
├── SIMPLER_ORCH_PROFILING (orchestrator, default=0, requires SIMPLER_DFX=1)
|   └──SIMPLER_TENSORMAP_PROFILING (tensormap, default=0, requires SIMPLER_ORCH_PROFILING=1)
├── SIMPLER_SCHED_PROFILING (scheduler, default=0, requires SIMPLER_DFX=1)
└── --enable-chip-swimlane [PERF_LEVEL] (chip swimlane data collection, 0-4, bare=4, requires SIMPLER_DFX=1)

```

### Compile-Time Validation

Each sub-level macro requires `SIMPLER_DFX=1`:

```cpp
#if SIMPLER_ORCH_PROFILING && !SIMPLER_DFX
#error "SIMPLER_ORCH_PROFILING requires SIMPLER_DFX=1"
#endif

#if SIMPLER_SCHED_PROFILING && !SIMPLER_DFX
#error "SIMPLER_SCHED_PROFILING requires SIMPLER_DFX=1"
#endif

#if SIMPLER_TENSORMAP_PROFILING && !SIMPLER_ORCH_PROFILING
#error "SIMPLER_TENSORMAP_PROFILING requires SIMPLER_ORCH_PROFILING=1"
#endif
```

## Profiling Levels

Device STRACE controls the basic phase windows at every level, including
`SIMPLER_DFX=0`. Set `SIMPLER_DEVICE_STRACE_ENABLE=1` with Host STRACE
compiled in and TIMING visible. Mixed clock alignment can also request
these windows. Each role publishes the endpoints through `AicpuPhaseTimer`.
Host reduces each phase independently across roles.

### Level 0: No Profiling (SIMPLER_DFX=0)

**What's compiled:**

- Debug/diagnostic logs (always present)
- Progress tracking (`progress: completed=...`)
- Stall detection and dump (triggered after the `SCHEDULER_TIMEOUT_MS` wall-clock no-progress budget)
- Deadlock/livelock detection (`diagnose_stuck_state`, called on stall)

**What's NOT compiled:**

- All `CYCLE_COUNT_*` timing counters (`sched_*_cycle`, orchestrator cost counters)
- Per-thread summary logs guarded by `SIMPLER_SCHED_PROFILING` or `SIMPLER_ORCH_PROFILING`
- Performance data collection paths (`enable_chip_swimlane` runtime flag becomes ineffective because profiling code is not compiled)

**Log output (normal run, no stall):**

- No `sched_start/sched_end/sched_cost` timestamps
- No `orch_start/orch_end/orch_cost` timestamps
- No `Scheduler summary: total_time=...`
- No `total submitted tasks` log
- `progress: completed=... total=...` may appear (thread 0 only, at task completion milestones)

---

### Level 1: Basic Profiling (SIMPLER_DFX=1)

**What's compiled:**

- Base timing counters for the scheduler loop (`sched_complete/dispatch/idle`)

**What's NOT compiled:**

- Per-thread scheduler/orchestrator device-log lines (moved to Level 2 / Level 3)
- Detailed phase breakdowns
- TensorMap statistics

**Log output (additional lines vs Level 0, per normal run):**

- None on the device side. The per-thread `orch_start/orch_end/orch_cost`,
  `sched_start/sched_end/sched_cost`, and `Scheduler summary` lines are NOT
  emitted at this level — `orch_*` is gated by `SIMPLER_ORCH_PROFILING` (Level 3),
  `sched_*` and `Scheduler summary` by `SIMPLER_SCHED_PROFILING` (Level 2).

**LOG_INFO count (normal run):**

- `0` (device-side profiling logs). The timeline is delivered host-side via the
  phase windows, not through per-thread device logs.

**Note:**

- `enable_chip_swimlane` controls detailed shared-memory recording and export.
  The compiler gates below affect the per-thread profiling logs.

---

### Level 2: Scheduler Detailed Profiling (SIMPLER_SCHED_PROFILING=1)

**Requires:** `SIMPLER_DFX=1`

**What's compiled:**

- All Level 1 features
- Detailed scheduler phase counters
- Phase-specific statistics (complete, dispatch, idle)
- Hit rate tracking (complete poll, ready queue pop)

**Log output (per scheduler thread, normal run):** the `sched_start/sched_end/
sched_cost` line, the full phase breakdown, and the `Scheduler summary` line
(all gated by `SIMPLER_SCHED_PROFILING`). The `Scheduler summary` line first
appears at this level — it is not emitted at Level 1.

**Scheduler output:**

```text
Thread X: sched_start=XXX sched_end=XXX sched_cost=XXXus
Thread X: === Scheduler Phase Breakdown: total=XXXus, XXX tasks ===
Thread X:   complete       : XXXus (XX.X%)
Thread X:     poll         : XXXus (XX.X%)  hit=XXX, miss=XXX, hit_rate=XX.X%
Thread X:     otc_lock     : XXXus (XX.X%)  work=XXXus wait=XXXus  atomics=XXX
Thread X:     otc_fanout   : XXXus (XX.X%)  work=XXXus wait=XXXus  atomics=XXX
Thread X:     otc_fanin    : XXXus (XX.X%)  atomics=XXX
Thread X:     otc_self     : XXXus (XX.X%)  atomics=XXX
Thread X:     perf         : XXXus (XX.X%)
Thread X:   dispatch       : XXXus (XX.X%)
Thread X:     poll         : XXXus (XX.X%)
Thread X:     pop          : XXXus (XX.X%)  work=XXXus wait=XXXus  atomics=XXX
Thread X:     setup        : XXXus (XX.X%)
Thread X:   idle           : XXXus (XX.X%)
Thread X:   avg/complete   : XXXus
Thread X: Scheduler summary: total_time=XXXus, loops=XXX, tasks_scheduled=XXX
```

Per-thread fanout / fanin edge counts and ready-queue pop hit / miss
stats live in `scheduler_records` (in `chip_swimlane_records.json`
captured at chip_swimlane_level >= 3) and `deps.json`; consume them via
`simpler_setup/tools/sched_overhead_analysis.py`.

---

### Level 3: Orchestrator Detailed Profiling (SIMPLER_ORCH_PROFILING=1)

**Requires:** `SIMPLER_DFX=1`

**What's compiled:**

- All Level 1 features
- Detailed orchestrator phase counters
- Per-phase cycle tracking
- Atomic operation counters
- Wait time tracking

**Log output (per orchestrator thread, normal run):** the orchestrator phase
breakdown, followed by the `orch_start/orch_end/orch_cost` line and the
`total submitted tasks` line — all gated by `SIMPLER_ORCH_PROFILING`. This
level adds orchestrator-side logs only; the scheduler side is unchanged from
Level 1 (add `SIMPLER_SCHED_PROFILING` / Level 2 for scheduler detail).

**Orchestrator output:**

```text
Thread X: === Orchestrator Profiling: XXX tasks, total=XXXus ===
Thread X:   sync_tensormap : XXXus (XX.X%)
Thread X:   task_ring_alloc: XXXus (XX.X%)  work=XXXus wait=XXXus  atomics=XXX
Thread X:   param_copy     : XXXus (XX.X%)  atomics=XXX
Thread X:   lookup+dep     : XXXus (XX.X%)
Thread X:   heap_alloc     : XXXus (XX.X%)  work=XXXus wait=XXXus  atomics=XXX
Thread X:   tensormap_ins  : XXXus (XX.X%)
Thread X:   fanin+ready    : XXXus (XX.X%)  work=XXXus wait=XXXus  atomics=XXX
Thread X:   finalize+SM    : XXXus (XX.X%)  work=XXXus wait=XXXus  atomics=XXX
Thread X:   scope_end      : XXXus  atomics=XXX
Thread X:   avg/task       : XXXus
Thread X: orch_start=XXX orch_end=XXX orch_cost=XXXus
total submitted tasks = XXX, already executed XXX tasks
```

**Note:** Orchestrator logs always print when `SIMPLER_ORCH_PROFILING=1`, regardless of `enable_chip_swimlane` flag.

---

### Level 4: TensorMap Profiling (SIMPLER_TENSORMAP_PROFILING=1)

**Requires:** `SIMPLER_DFX=1` AND `SIMPLER_ORCH_PROFILING=1`

**What's compiled:**

- All Level 3 features
- TensorMap lookup statistics
- Hash chain walk tracking
- Overlap check counters

**Log output (per orchestrator thread, normal run):** all Level 3 orchestrator
output plus the 4-line TensorMap lookup stats block below (gated by
`SIMPLER_TENSORMAP_PROFILING`, nested inside `SIMPLER_ORCH_PROFILING`).

**TensorMap output:**

```text
Thread X: === TensorMap Lookup Stats ===
Thread X:   lookups        : XXX, inserts: XXX
Thread X:   chain walked   : total=XXX, avg=X.X, max=X
Thread X:   overlap checks : XXX, hits=XXX (XX.X%)
```

---

## Runtime Flag: enable_chip_swimlane (perf_level)

`--enable-chip-swimlane` accepts an integer perf_level (0–4). Transport
mirrors the PMU pattern — two independent channels (one binary, one int):

- **Binary on/off** — `KernelArgs::enable_profiling_flag` bit1
  (`SIMPLER_DFX_FLAG_CHIP_SWIMLANE`). Set by the host whenever level > 0; read
  by AICore (which only needs on/off to decide whether to write timing) and
  by AICPU kernel entry via `set_chip_swimlane_enabled(bool)`.
- **Granular level (0–4)** — `Runtime::dev.chip_swimlane_level` in this
  invocation's descriptor. Host preparation snapshots it; the AICPU launch
  stream publishes it before execution. AICPU receives it explicitly in
  `chip_swimlane_aicpu_init` and exposes it via
  `get_chip_swimlane_level()` (typed `ChipSwimlaneLevel`) for
  `>= SCHEDULE_TIMING / SCHED_PHASES / ORCH_PHASES` gates.

On sim, the binary on/off travels via the dlsym'd `set_chip_swimlane_enabled`
entry point; the granular level is read from the Runtime descriptor in place.
The collector header records only the initial pool level; host admission does
not republish a level or clear producer-owned queues.

| Level | Collects |
| ----- | -------- |
| 0 | Nothing (disabled) |
| 1 | AICore timing (start/end/task_token) and optional AI Core frequency — AICPU `complete_task` is bypassed |
| 2 | + Scheduler per-task dispatch_time, finish_time |
| 3 | + Scheduler phases (`SCHED_*`) |
| 4 | + Orchestrator phases (full) |

On hardware, levels 1–4 also request
[AI Core frequency samples](../../../../../docs/dfx/chip-swimlane-profiling.md#ai-core-frequency-sampling)
every 1 ms when a spare callback runs on an idle physical AICPU core.
A synchronous HAL query can delay END and cause a launch timeout.

At level 1 the AICore record carries the full `task_token`
(`(ring_id << 32) | local_id`), read straight from
`LocalContext.async_ctx.task_token` inside the AICore helper —
already in cache from the dispatch payload, so no extra GM load.
Identity fields the AICPU side used to write at level 1 (`func_id`,
`core_type`) are derived host-side:

- `func_id` ← `deps.json`'s per-task `kernel_ids[]`, joined by
  `task_id` at post-process by `swimlane_converter.py`. Same model
  `fanout` already uses.
- `core_type` ← per-core static table published by the host into the
  collector (`ChipSwimlaneCollector::set_core_types`).

AICore buffer rotation no longer piggy-backs on `complete_task`. AICPU
counts dispatches per core in the dispatch path (scheduler_dispatch in
tensormap_and_ringbuffer; aicpu_executor in host_build_graph) and rotates
the AICore buffer when the count is about to cross a
`PLATFORM_AICORE_BUFFER_SIZE` boundary — strictly before
`write_reg(DATA_MAIN_BASE)` for the first task of the new batch. The
hook is `chip_swimlane_aicpu_on_aicore_dispatch`. No AICore-side signal is
needed: AICPU has full dispatch visibility on its own. Race safety comes
from the completion-before-dispatch invariant (AICore per core is
single-threaded and AICPU does not dispatch task K+1 until K FIN'd), which
guarantees AICore has FIN'd — and `dcci`'d out — every record in the old
buffer by rotation time. This decoupling is what lets level 1 skip
`complete_task` without losing rotations.

Fanout edges are no longer carried on the device hot path — `swimlane_converter.py`
joins them from the sibling `deps.json` (produced by dep_gen) at post-process time.

Bare `--enable-chip-swimlane` = level 4 (backward compatible).

The Complete phase's `tasks_processed` value is the number of AICore FIN/retire
events observed by the scheduler poll. For SPMD tasks this includes non-final
sub-block retires; it is therefore not always the number of logical tasks.

### Level gating in AICPU code

Use the strongly-typed `ChipSwimlaneLevel` enum so each gate names the
content it depends on instead of relying on magic numbers:

```cpp
// Any level > 0: AICPU task record buffer init / flush.
// Cheap binary check, available immediately after kernel entry.
if (is_chip_swimlane_enabled()) { ... }

// Scheduler per-task dispatch/finish timestamps (AICPU-produced in this runtime).
// Granular checks below require chip_swimlane_aicpu_init to have already run
// (so the level has been latched from this invocation).
if (get_chip_swimlane_level() >= ChipSwimlaneLevel::SCHEDULE_TIMING) { ... }

// Scheduler main-loop phase records (SCHED_*)
if (get_chip_swimlane_level() >= ChipSwimlaneLevel::SCHED_PHASES) { ... }

// Orchestrator phase records
if (get_chip_swimlane_level() >= ChipSwimlaneLevel::ORCH_PHASES) { ... }
```

`ChipSwimlaneLevel` is defined in `common/chip_swimlane_profiling.h` with
underlying type `uint32_t` (matches the `Runtime::dev.chip_swimlane_level`
descriptor field and mirrors `PmuEventType : uint32_t`):

| Enumerator | Underlying value |
| ---------- | ---------------- |
| `DISABLED` | 0 |
| `TASK_TIMING` | 1 |
| `SCHEDULE_TIMING` | 2 |
| `SCHED_PHASES` | 3 |
| `ORCH_PHASES` | 4 |

### When enable_chip_swimlane=0

- No performance data collection
- No shared memory writes
- Logs still print (controlled by macros only)

---

## Common Profiling Configurations

### Development (minimal overhead)

```bash
# No profiling overhead
SIMPLER_DFX=0
```

### Basic Performance Monitoring

```bash
# Basic scheduler counters without per-thread profiling logs
SIMPLER_DFX=1
SIMPLER_ORCH_PROFILING=0
SIMPLER_SCHED_PROFILING=0
```

### Scheduler Performance Analysis

```bash
# Detailed scheduler breakdown
SIMPLER_DFX=1
SIMPLER_ORCH_PROFILING=0
SIMPLER_SCHED_PROFILING=1
```

### Orchestrator Performance Analysis

```bash
# Detailed orchestrator breakdown
SIMPLER_DFX=1
SIMPLER_ORCH_PROFILING=1
SIMPLER_SCHED_PROFILING=0
```

### Full Profiling (maximum overhead)

```bash
# All profiling features enabled
SIMPLER_DFX=1
SIMPLER_ORCH_PROFILING=1
SIMPLER_SCHED_PROFILING=1
SIMPLER_TENSORMAP_PROFILING=1
```

---

## Setting Profiling Macros

### At compile time

Pass compile definitions through the build command or CI `CXXFLAGS`.
This overrides the defaults in `profiling_config.h` without changing source.

```bash
# Example: disable all profiling code
CXXFLAGS="-DSIMPLER_DFX=0" pip install --no-build-isolation -e .

# Example: enable orchestrator and tensormap profiling
CXXFLAGS="-DSIMPLER_ORCH_PROFILING=1 -DSIMPLER_TENSORMAP_PROFILING=1" \
    pip install --no-build-isolation -e .
```

### In source code (before including headers)

Source-level overrides are only for local experiments. They must appear before
any header includes `profiling_config.h`; do not add duplicated fallback
definitions to runtime headers.

```cpp
#define SIMPLER_DFX 1
#define SIMPLER_ORCH_PROFILING 1
#include "runtime_types.h"
```

---

## Log Output Summary

> Example: `paged_attention` on Ascend hardware, 2 sched threads + 2 orch threads, normal run (no stall/timeout).

| Level | Macro Settings | LOG_INFO Count | Description |
| ----- | -------------- | -------------- | ----------- |
| 0 | `SIMPLER_DFX=0` | 0 | Basic Host STRACE phase windows when enabled |
| 1 | `SIMPLER_DFX=1` | 0 | Adds scheduler counters and Chip Swimlane support |
| 2 | `+SIMPLER_SCHED_PROFILING=1` | per sched thread | `sched_start` + phase breakdown + `Scheduler summary` |
| 3 | `+SIMPLER_ORCH_PROFILING=1` | per orch thread | Orchestrator phase breakdown + `orch_start` + `total submitted tasks` |
| 4 | `+SIMPLER_TENSORMAP_PROFILING=1` | per orch thread | + TensorMap lookup stats (4 lines) |

---

## Implementation Notes

### Key Principles

1. **Macros control compilation and logging**
   - `#if SIMPLER_DFX` controls whether profiling code is compiled
   - Logs print when macro is enabled, regardless of runtime flag

2. **Runtime flag controls data collection**
   - `enable_chip_swimlane` controls performance buffer allocation
   - Controls shared memory writes for host-side export
   - Does NOT control log output

3. **Consistent behavior across components**
   - Scheduler logs: macro-controlled only
   - Orchestrator logs: macro-controlled only
   - Data collection: runtime flag controlled

### Code Locations

- Macro defaults and validation: `src/common/task_interface/profiling_config.h`
- Scheduler profiling: `../runtime/scheduler/scheduler_dispatch.cpp` and `../runtime/scheduler/scheduler_cold_path.cpp`
- Orchestrator profiling: `../aicpu/aicpu_executor.cpp`
- TensorMap profiling: `../runtime/tensormap.h`

---

## Performance Impact

### Compilation overhead

- Level 0: No overhead
- Level 1: Minimal (counter increments, basic arithmetic)
- Level 2-4: Low to moderate (additional counters, cycle measurements)

### Runtime overhead

- Logging: Negligible (device logs are asynchronous)
- Data collection (`enable_chip_swimlane>0`): Low to moderate
  - Performance buffer writes
  - Shared memory updates
  - Per-task timing measurements

### Recommendation

- Use Level 0 for production
- Use Level 1-2 for performance monitoring
- Use Level 3-4 for detailed performance analysis only
