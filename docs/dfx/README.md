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
        ├── core_swimlane/core_swimlane.bin  # A5 hardware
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
| [L2 Timing](l2-timing.md) | `host_wall` / `device_wall` / Effective / Orch / Sched breakdown from `[STRACE]` |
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

With `--enable-core-swimlane`, SceneTest renders each sampled physical core
beside the raw capture during case postprocessing. It uses the same execution
directories as the other diagnostics, including the rank and dispatch prefix
for L3. A conflicting trace is left untouched. Direct Worker callers can use
the offline converter after the capture is published.

Open `core_<physical-id>.json` in Perfetto to see the active pipe names (SCALAR,
VECTOR, CUBE, MTE1, MTE2, MTE3, FIXP). Hardware marks share a `mark_stamp`
row and show the numeric ID from the kernel. START_STAMP anchors device
system-counter time. An unanchored prefix uses its first timed STATE or MARK
as zero. When both occur, `core_<physical-id>.relative.json` holds that prefix.

To render a saved capture offline, select the recording and execution under
the call prefix. This example uses execution 1 in recording 0.

```bash
python -m simpler_setup.tools.core_swimlane convert "$OUTPUT_PREFIX/recording_0/execution_1/core_swimlane/core_swimlane.bin" \
    --decoder-library build/lib/a5/onboard/tensormap_and_ringbuffer/libhost_runtime.so
```

Open each generated JSON file individually in Perfetto or a compatible trace
viewer. The converter reports the paths it wrote.

- `core_swimlane.json` contains intervals anchored by hardware START_STAMP
  records and uses the device system counter. The Chip Swimlane uses a time
  origin relative to the capture or maps device timestamps onto the Host
  timeline. Combining these traces requires an explicit clock mapping checked
  against known tasks in a paired capture.
- `core_swimlane.relative-*/core_<physical-id>.json` contains one trace per
  physical sub-core with an initial STATE or MARK sequence. Its zero is local to that
  file. Use these traces to inspect durations and pipeline overlap within one
  sub-core. Each file labels its clock domain as `core_relative`.

`--output` sets the anchored trace path and the basename for the relative trace
directory. A capture with only relative timing writes the per-core files.

If some sampled cores lack a clock frequency, the converter exports the cores
it can time and reports the remaining core IDs. If every sampled core lacks a
frequency, conversion fails.

## Related, outside this directory

| Document | What it covers |
| -------- | -------------- |
| [Log System](../logging.md) | Log levels and sinks — the host/device logging path, distinct from profiling collectors |
| [troubleshooting/](../troubleshooting/README.md) | Device error codes and timeout defaults, for when a run fails rather than runs slowly |

## Measurement reports

- [Qwen Program async: main and PR #3369](reports/2026-12-02-qwen-program-async.md) — A3 TMR/HBG preparation overlap, device boundaries, and remaining TMR handoff costs.
