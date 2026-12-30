# DFX and Profiling

Every profiling / diagnostics reference lives in this directory. Start with the
framework doc if you are adding a collector, or jump straight to the per-feature
doc for the data you want.

Analysis CLIs that consume these outputs are documented in
[simpler_setup/tools/README.md](../../simpler_setup/tools/README.md).

## Framework and conventions

| Document | What it covers |
| -------- | -------------- |
| [Profiling Framework](profiling-framework.md) | Collector architecture, host/device split, how perf levels gate collection |
| [Profiling / DFX Configuration Naming Rules](profiling-config-naming.md) | Naming conventions every new DFX knob must follow |
| [Profiling Name Map](profiling-name-map.md) | `func_id` → human-readable name mapping consumed by the trace tools |
| [DFX Backpressure](backpressure-design.md) | Per-lane block-on-contention across collectors |
| [DFX Buffer Capacity Audit (a2a3)](dfx-buffer-capacity-audit.md) | Per-buffer capacity accounting and overflow behavior |

## Ascend output layout

For Device diagnostics, the Host service reserves `recording_N` under the
call prefix for each Program submission or Kernel recording. For L3, that
prefix includes `rankN/dN`. All enabled Device collectors share one
`execution_M` directory for each actual execution.

```text
<output_prefix>/
├── deps.json                         # Host graph (HBG)
├── name_map_<case>.json              # Host function names
└── recording_N/
    ├── host_preparation.json         # Kernel Chip Swimlane, once if present
    └── execution_M/
        ├── chip_swimlane_records.json
        ├── core_swimlane/           # A5 hardware
        │   ├── core_swimlane.bin
        │   ├── perfetto/perfetto_core_<physical-id>.json
        │   └── records/ide_core_<physical-id>.swimlane.json
        ├── pmu.csv
        ├── args_dump/
        ├── scope_stats/scope_stats.jsonl
        └── deps.json                 # Device graph (TMR)
```

The tree shows possible outputs across features and runtimes. The service
uses exclusive directory creation to reserve an available number `N`.
The Device END record supplies `M`, which can have gaps. Replays share one
recording and have distinct execution directories. A capture without replay
creates no execution directory. It creates a recording directory only if
there is Host preparation data to save.
Host logs and dispatch metadata stay at the call prefix. Retained collection
uses the same layout.

For Program traces the converter first looks for the execution's own
`deps.json` (TMR). If several recordings share an L2 prefix, select the
matching Host files with `--deps-json` and `--func-names`. For L3 the
converter checks the dispatch metadata before loading the Host files.
Kernel replays reference the recording's Host preparation separately.

## Native Kernel diagnostics

Each Device execution publishes one shared END. The Host service checks each
enabled collector's buffers against that END, writes the execution's files and
releases its storage while the model is still usable. This applies to caller
streams and replay. For ordering, flush, failure behavior and the list of
supported collectors, see the [native capture contract](../design/native-capture-common-contract.md#support-and-qualification-limits).

## Timing and scheduling

| Document | What it covers |
| -------- | -------------- |
| [L2 Timing](l2-timing.md) | Host / Device / Orch / Sched / AICore breakdown from `[STRACE]` |
| [Host runtime trace markers](host-trace.md) | The `[STRACE]` marker set emitted by the host runtime, and `simpler.trace` for emitting your own |
| [The host_build_graph bind phases](hbg-bind-phases.md) | What the bind segments are, the switches that expose them, and how to compare two branches on the qwen and dsv4 decode cases |
| [Device-side phase timing](device-phases.md) | Fixed AICPU phases and the variable-phase plan |
| [Scheduler-Overhead Model](sched-overhead-model.md) | Is the scheduler the bottleneck, or starved — the model behind `--overhead` |

## Per-task traces

| Document | What it covers |
| -------- | -------------- |
| [Chip Swimlane Profiling](chip-swimlane-profiling.md) | Per-task timing and scheduler phases across cores |
| [Core Swimlane Profiling](core-swimlane-profiling.md) | Intra-core AICore pipeline trace from single-task simulation or A5 hardware capture |
| [PMU Profiling](pmu-profiling.md) | Per-task AICore hardware counters |

## Data and dependencies

| Document | What it covers |
| -------- | -------------- |
| [Args Dump](args-dump.md) | Per-task argument capture, and replaying a task from it |
| [dep_gen](dep-gen.md) | Complete per-submit dependency graph, tensor-annotated |
| [Scope Stats](scope-stats.md) | Per-scope resource-usage peaks (ring fill, dep pool) |

## Core Swimlane on A5 hardware

Onboard A5 `tensormap_and_ringbuffer` and `host_build_graph` support Core Swimlane hardware
capture in Program Mode. Pass `--enable-core-swimlane` to a scene test, or set
`CallConfig.enable_core_swimlane = True` and provide an output prefix. The runtime
publishes `core_swimlane/core_swimlane.bin` in the execution directory. The
file contains the raw samples, per-core lengths and types, clock frequencies,
completeness information, the recording key and the device execution sequence.
The A5 sampler uses glitch filter level 10 for both ordinary and retained capture.
Use Host and AICPU binaries from the same build so their snapshot layouts match.

Set `--core-swimlane-ring-size-mib 96` alongside `--enable-core-swimlane` to request a
96 MiB payload ring per physical sub-core. The Python equivalent is
`config.core_swimlane_ring_size_mib = 96`. The first capture chooses the size
for the worker. Zero (the default) selects 4 MiB on first use and inherits
the chosen size on subsequent runs. Explicit sizes are whole MiB from 1 to
4095, subject to available device memory. Set a larger size before the first
capture if the busiest sub-core can overwrite unread samples between host copies.
Requesting a different explicit size on a later enabled run returns an error.
Use a new worker to change the size.

An ordinary worker reserves one ring set. A worker with
`collect_across_runs=True` reserves two. With 108 physical sub-cores and
the default ring size, each set uses 438.75 MiB of GM before alignment
and metadata. Allow host space for temporary samples and the published
capture. Both retained slots can stage samples concurrently.

An ordinary worker publishes synchronously when the run ends. For repeated
captures on the same worker, prefer retained collection. Restarting the
sampler in ordinary mode can produce an empty capture on a later run.

For retained capture on a level-3 worker with local chip children, call
`worker.flush_diagnostics()` before reading files. On a level-2 worker,
read them after `worker.close()` returns.

- [Capture windows and incremental copying](core-swimlane-profiling.md#a5-hardware-capture)
  explains which samples are saved and when the runtime reuses each slot.
- [Fallback and failure handling](core-swimlane-profiling.md#fallback-and-failure-handling)
  covers reader startup, device errors and incomplete captures.
- [Measured A5 capture sizes](core-swimlane-profiling.md#measured-a5-capture-sizes)
  compares two workloads with filter level 0.

### Convert a hardware capture

With `--enable-core-swimlane`, SceneTest decodes each capture once during
postprocessing. Under the execution's `core_swimlane/` directory, it writes
traces for sampled cores to `perfetto/` and compact per-core files to `records/`.
An empty core has a record but no trace. SceneTest preserves conflicting files
and continues rendering traces if a record conflicts. Direct Worker callers
can use the offline converter after the capture is published.

Open `perfetto/perfetto_core_<physical-id>.json` in Perfetto to see active pipes
(SCALAR, VECTOR, CUBE, MTE1, MTE2, MTE3, FIXP). The `mark_stamp` row shows
user MARK IDs. It is absent if there are no user MARKs. START_STAMP anchors device
system-counter time. An unanchored prefix uses its first timed STATE or MARK
as zero. When both occur, `perfetto/perfetto_core_<physical-id>.relative.json`
holds that prefix.

With `task_marks` enabled, the trace hides runtime boundaries and padding.
Whole pipe slices inside one pair of task MARKs share a label and color.
For example, `Task 1 [A]` uses the low ten bits of the local dispatch number.
The letter cycles through A–D so adjacent tasks have different color keys
even when Perfetto ignores digits. Select a slice to see `pipe` and
`dispatch_low10`. Colors repeat and do not identify a Chip task. Clipped
slices, slices crossing a boundary and slices without a reliable pair keep
their pipe labels and original durations.

To render a saved capture offline, select the recording and execution under
the call prefix. This example uses execution 1 in recording 0.

```bash
python -m simpler_setup.tools.core_swimlane convert "$OUTPUT_PREFIX/recording_0/execution_1/core_swimlane/core_swimlane.bin" \
    --decoder-library build/lib/a5/onboard/tensormap_and_ringbuffer/libhost_runtime.so
```

By default, the converter writes to `perfetto/` beside the capture and reports
the paths it wrote. Open each JSON file individually in Perfetto.

- `perfetto_core_swimlane.json` contains intervals anchored by hardware START_STAMP
  records and uses the device system counter. The Chip Swimlane uses a time
  origin relative to the capture or maps device timestamps onto the Host
  timeline. Combining these traces requires an explicit clock mapping checked
  against known tasks in a paired capture.
- `perfetto_core_swimlane.relative-*/perfetto_core_<physical-id>.json` contains
  one trace per physical sub-core with an initial STATE or MARK sequence. Its zero is local to that
  file. Use these traces to inspect durations and pipeline overlap within one
  sub-core. Each file labels its clock domain as `core_relative`.

`--output` sets the anchored trace path and the basename for the relative trace
directory. A capture with only relative timing writes the per-core files.

If some sampled cores lack a clock frequency, the converter exports the cores
it can time and reports the remaining core IDs. If every sampled core lacks a
frequency, conversion fails.

### Export per-core cycle records

Use `--records` with the matching A5 host library to export only the IDE
files, including cores with unknown clock frequencies. The converter writes
`records/ide_core_<physical-id>.swimlane.json` next to the binary by default.
Use `-o DIR` for a separate directory.

```bash
python -m simpler_setup.tools.core_swimlane convert "$EXECUTION/core_swimlane" \
    --decoder-library build/lib/a5/onboard/tensormap_and_ringbuffer/libhost_runtime.so \
    --records
```

Each file has `format` equal to `core_swimlane`, `version` equal to 1, a
`metadata` object and an array of `segments`. Within the same run, rank,
device and execution, match `metadata.worker_id` to the first column of
Chip `aicore_tasks`. The Runtime records this mapping in the capture even
when Chip profiling is off. Use the worker number as-is for both AIC and
AIV. The mapping can change on the next execution.

For example, `{"core_type":"aic","worker_id":8,"physical_core_id":9}`
appears in Perfetto as `A5 AIC 8 (physical 9, device_syscnt)`. The Perfetto
trace `perfetto_core_9.json` and IDE file `ide_core_9.swimlane.json` both
use the physical ID for hardware diagnostics and PMU correlation.
Worker 0 is valid. A null `worker_id` disables the join. Perfetto labels
an unbound core as `A5 AIC physical 9 (device_syscnt)`. Relative traces
use `core_relative` in place of `device_syscnt`.

Keep the enclosing run directory and any `rankN/dN` prefix together with
`recording_N/execution_M/`. Records omit `run_id`, `rank` and `device_id`.
Use the directory layout to scope these identities. Independent runs
can reuse recording keys, execution numbers and worker IDs. Mixing files
from different executions can produce plausible but incorrect matches.

Each segment has its own clock origin, optional Block ID and event tables in
`events`.

| Table | Row |
| ----- | --- |
| `busy_intervals` | `[lane_id, start_cycles, end_cycles, flags]` |
| `marks` | `[lane_id, timestamp_cycles, mark_id]` |
| `local_task_intervals` (optional) | `[start_cycles, end_cycles, dispatch_low10]` |
| `task_intervals` (optional) | `[start_cycles, end_cycles, reg_task_id, task_token]` |

Lane IDs index `metadata.lanes`. Intervals are half-open. Flag bits 0 and 1
indicate an unknown start and end respectively. The stored endpoints are
ready to draw. Do not join intervals across gaps or START_STAMPs.

On A5 TMR and HBG, Core Swimlane enables scalar MARKs before and after
each task, with or without Chip profiling. Both boundaries encode the low
ten bits of the worker's dispatch number (`reg_task_id` in Chip records)
in the [reserved scalar MARK range](../aicore-kernel-programming.md#scalar-marks-on-a5-tmr-and-hbg).
The raw per-core `task_marks` flag indicates that marking was enabled.
Executors that reach the normal retirement path emit eight padding MARKs
to push the last task boundary into a full 32-byte sampling block.
HBG's dedicated idle entry returns before this step. An idle core can
therefore have `task_marks=true` and no padding without losing samples.
The converter hides the padding. Chip-only runs emit no task MARKs.

Without a verified Chip stream for the worker, `metadata.task_match.status`
is `unavailable`. Use `local_task_intervals` to see which pipeline activity
falls between the two boundaries in the same segment. For example, a row
`["120", "195", 7]` spans cycles 120–195 on this core. The number 7 repeats
every 1024 calls and carries no function ID or task token.

Local pairing accepts exactly two consecutive equal boundary IDs with
increasing cycles, ignoring user MARKs. It skips singletons and longer
runs of equal IDs. Loss of an entire wrap can leave two unrelated edges
with the same ID. Use Chip records when exact identity matters.

HBG numbers kernel calls from 1 per worker and execution.
Each block gets its own interval. The matching Chip row carries the block
index and block count in columns 7 and 8. The HBG interval ends at kernel
return, before the output fence. TMR includes the output fence.

Keep `chip_swimlane_records.json` beside the `core_swimlane/` directory.
The converter checks the execution sequence, recording key, worker and
core type before using the published Chip task order. When Calendar streams
report physical core IDs, conflicting bindings leave the affected workers
with local intervals only. Other workers can still match.

For the same execution, join `metadata.worker_id` and the third field of each
`task_intervals` row (`reg_task_id`) to columns 1 and 3 of a Chip `aicore_tasks` row.
Column 2 of that Chip row is the numeric task token. The fourth field
of the Core interval holds the same token as a decimal string to preserve
all 64 bits. A token can repeat across blocks. The first two Core fields
are decimal cycle strings local to the segment. Matching requires no
conversion to the Chip clock.

When task MARKs are enabled, `metadata.task_match` reports `expected`
Chip calls, `matched` intervals and a `status` for this worker.

| Status | Meaning |
| ------ | ------- |
| `complete` | All calls matched, including the empty set for an idle worker. |
| `partial` | Some calls matched. |
| `unmatched` | No call had two uniquely identifiable boundaries in one segment. |
| `conflict` | Extra or out-of-order reserved MARKs, duplicate full IDs or overlapping Chip calls made the association unsafe. |
| `unavailable` | No verified worker or Chip stream. The expected count is null. |

The converter preserves native event data on conflicts and emits no guessed
intervals. A user MARK that exactly replaces a lost reserved MARK cannot be
distinguished from it. When MARKs are missing or IDs repeat, the converter
keeps only pairs whose positions agree in both forward and backward
alignment. A pair cannot cross a segment boundary. Missing STATE samples can still affect cycle durations.

Each `observed_ranges` entry spans the first to last decoded STATE or MARK
in its segment, including idle samples and scalar activity. An empty array
means no positive duration. These are sample bounds, not task boundaries
or proof that the hardware lost no samples. The decoder never infers a
kernel window from the first and last busy pipes.

Cycles, `anchor_syscnt`, `recording_key` and `sequence` use unsigned decimal
strings. Subtract them as integers before converting units. A null anchor
uses a core-local origin. The string `"0"` is a valid device counter.
For each segment, `frequency_source` is `rated` when `core_frequency_hz`
contains the rated frequency. Converted durations are estimates. When
the source is `unknown`, the frequency is null and readers should use cycles.

Read `metadata.collection.status` before aggregating.

| Status | Meaning |
| ------ | ------- |
| `data` | At least one segment is available. Capture or decoding can still be incomplete. |
| `failed` | No segments and a known capture or decoding failure. |
| `empty` | No segments, successful capture and no known decoding failure. |
| `unknown` | No segments and no conclusive capture outcome. |

`capture_complete` reports per-core capture and retirement success. A
null value means the manifest lacks reliable completion evidence.
`decode_complete` reports structural validity of the decoded stream.
It is null when the core had no bytes to decode. For either flag,
false indicates a known failure. Neither flag proves that every hardware
sample arrived.

A damaged segment keeps its decodable prefix and resumes at a new
anchor. A known gap sets `quality` to `partial` even when collection
also failed. Other segments are `complete` only if capture succeeded,
and `unknown` otherwise. Missing or empty files do not establish idle time.

## Related, outside this directory

| Document | What it covers |
| -------- | -------------- |
| [Log System](../logging.md) | Log levels and sinks — the host/device logging path, distinct from profiling collectors |
| [troubleshooting/](../troubleshooting/README.md) | Device error codes and timeout defaults, for when a run fails rather than runs slowly |

## Measurement reports

- [Qwen Program async: main and PR #3369](reports/2026-12-02-qwen-program-async.md) — A3 TMR/HBG preparation overlap, device boundaries, and remaining TMR handoff costs.
