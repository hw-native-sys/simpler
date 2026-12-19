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

The first Core Swimlane request establishes a shared ring pool and opens the HAL channels.
The service arms the sampler on the first ring set before the first AICore worker launch.
At entry, the AICPU acquires the ring set, tags the capture with the device execution
sequence and redirects the sampler for later executions. The common DFX execution end
identifies the ring set for the collector. The collector returns its credit after readback
and file publication.
An ordinary worker uses one set. A worker with `collect_across_runs=True` reserves
two sets on the first request. Each set holds one run. Its rings consume
`physical_subcores × (ring_size_mib × 1 MiB + 64 KiB)` of GM, plus a small
address table, snapshots and per-core status. The shared control stores a stop acknowledgement. With 108 sub-cores and the default
size, the rings use 438.75 MiB per set or 877.5 MiB for two sets, before alignment.
Subsequent runs reuse these allocations and the open channels until worker teardown.
The paired allocation can include alignment padding so a live base switch changes a
single 32-bit register. Only runs that enable Core Swimlane acquire a slot.

With retained collection and two execution slots, runs with matching capture settings can
queue together. The first configuration follows the A5 sampler startup sequence.
HAL channels stay open between runs. After the predecessor's execution event,
the next collected run switches GM on the previously verified sub-cores.

For each participating core, the capture must cover the interval from the start
of its first task kernel through the end of its last task kernel in the run.
Samples before the first kernel starts or after the last kernel finishes may be
discarded. A small margin at either end of the saved interval is acceptable.

In both ordinary and retained mode, the scheduler records each core's write
pointer and byte count after its handshake and before its first business kernel
can be dispatched. Task sampling starts from that cursor even if setup samples
have already wrapped the ring. In retained mode the first configuration enables
`GLOBAL_EN`. At retirement the collector records the end cursor and leaves the
sampler running. The next collected run takes the other ring set from the shared pool.
One thread switches GM before the entry gate releases the schedulers. Each
participating core then records a fresh start cursor after handshake. Samples
written between the two windows can be discarded.
Only session teardown clears `GLOBAL_EN` on the verified cores.

**A5 TMR stop/restart experiment.** With the HAL channels open, clearing
`GLOBAL_EN` left physical core 0's entire 16 MiB ring plus its 64 KiB tail
unchanged at both the 100 ms and 1 s checks after the first host readback.
The first run captured 20,901,920 bytes. After switching GM and setting
`GLOBAL_EN` to 1, the second run computed the expected result, but all 96
participating cores had identical start and end write pointers and the capture
contained zero bytes. Check for new task data when validating a restart;
the enable bit read back as 1 in this case.

On HBG the calendar leader samples the reported physical cores before publishing
START and takes the end snapshot after graph completion
and retirement of all participating cores. A failed graph also takes its terminal
snapshot once all participating cores have retired. The saved range lies between
these cursors and includes any idle time between tasks on the same core.

TMR and HBG copy samples during execution. Each sub-core offers its entire unread
interval when it reaches one eighth of the ring or wraps. One host reader per
ring set stages samples until publication. Allow space for both staged and final
data. A short run can have zero accepted batches (`live_batch_count`).

If the runtime cannot start the reader thread or bind it to the device context,
an ordinary worker falls back to reading at retirement if the device remains
healthy. In this mode, size each ring for the busiest core's entire run plus
guard space.

The GM write pointer (`L0_WPTR`) determines the copy range. On A5 the reader
assumes the observed wrap point is 32 bytes past the programmed ring length.
Samples lost before reaching GM can leave the sample counter ahead of the
write pointer. The reader copies only the GM bytes and never pads this gap.
At publication the host rejects a stream if it can prove that more bytes were
copied than generated between accepted cursors or at retirement.

The host verifies the guard word after each live copy. The device checks it again
before advancing the read cursor. Retained capture also verifies the tail guard
because the sampler is still running.
Per-core `capture_error` reports invalid ranges or inconsistent counts (2), guard
failures (3) or unrecovered staging errors (4). An ordinary run can recover a
verified tail after the sampler stops and still report `host_staging_errno`.

The retained writer can publish the previous run while the next executes.
The slot remains reserved through publication. Fault recovery joins readers and
the writer before reset and keeps GM and channel references until reset succeeds.
On a level-3 worker with local chip children, call `worker.flush_diagnostics()`
before reading retained files. For a level-2 worker with retained collection,
read the files after `worker.close()` returns. An ordinary worker stops its
sampler and collects synchronously per run. If the device reports out of memory for the default ring,
the kernels still execute and their outputs are copied back. Observing the run then
raises `simpler.task_interface.CoreSwimlaneCaptureFailed` with an initialization error.
If the caller requests an explicit ring size and its allocation runs out of
memory, preparation returns the allocation error before kernel submission.
A device allocation fault such as a driver error propagates before business
kernel submission and quarantines the affected worker.
A file publication failure raises the same exception with a publication error.
A run exporting zero bytes across all cores also reports a capture failure,
even if transport completed. The capture file still contains diagnostic metadata.
A healthy worker can collect again on its next run.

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

A delayed checkpoint or copy can let the sampler overwrite unread bytes.
Counter rollover or ambiguous wrap boundaries can also invalidate a range.
Inspect the completeness metadata. A core with an invalid range or unknown type is
marked incomplete if its samples cannot be exported. If device readback fails
after the collector has read the per-core status, the incomplete capture
identifies the streams it already copied. An unconfirmed sampler stop requires
a device reset before reuse. AICores keep producing samples while polling
their idle loops, even when they have no task. Hardware sleep produces only
a small amount of data.

### Measured A5 capture sizes

These single-run measurements from 2026-12-07 used continuous capture with
glitch filter level 0. Each device reserved two GM slots, with a 64 MiB
payload ring per physical sub-core in each slot. There were 108 physical slots
and 96 participating sub-cores per device. The two slots together reserved
13.5 GiB of ring payload per device, plus tail space, alignment and metadata.
The table counts only the raw bytes exported between each participating core's
start and end cursors, including any margin around its kernels.

| Workload and scale | Raw data for one run | Largest raw file from one core |
| ------------------ | -------------------: | -----------------------------: |
| Paged Attention Case1, TMR, one A5. Batch 256, context 8192, 16 query heads, one KV head, head dimension 128, page size 128. The run dispatched 65,536 compute tasks. | 2,892,824,800 B (2.69 GiB) | 29.27 MiB |
| DeepSeek V4.1 Flash DSpark K5, HBG, two A5s. One speculative decode step through the target model, draft model and token acceptance. Each rank had 12 active requests with 8192 history tokens each. | 119,144,096 B (113.62 MiB) total. Rank 0 produced 57.10 MiB and rank 1 produced 56.52 MiB. | 1.13 MiB on rank 0, 1.12 MiB on rank 1 |

Both workloads passed their numerical checks. Every participating core's raw
payload length matched its cursor delta, and all three device captures reported
complete capture and transport. The Paged Attention TMR job returned a nonzero
exit code after computation because the test driver called the level-3 flush API
on a level-2 worker. Worker close published the files. The HBG attempt at the
same Paged Attention shape failed before dispatch when allocating 16,385 SoC
SRAM counters.

For DeepSeek, all 192 participating cores had forward-moving write pointers.
Each core's raw payload length matched its pointer delta and lay between the lower and
upper byte-count deltas from the start and end snapshots. The largest upper
bound on either rank was 1,184,992 bytes (1.77% of its 64 MiB ring). The
observed counters did not decrease, and every end pointer was inside the
ring. These observations give no indication of a wrap inside the task window.
Two endpoint snapshots alone cannot rule out a whole 32-bit counter rollover.

Paged Attention covered 2,097,152 history-token positions across 256 requests.
DeepSeek covered 196,608 across both ranks in one speculative decode step;
the 8192 history tokens per request were already present in KV storage.
These counts describe the inputs. The captures came from different runtimes
and the DeepSeek Core Swimlane files do not provide a dynamic kernel-dispatch count.

Both captures contained four-byte STATE words. In Paged Attention, 99.89% of
adjacent record pairs on the same core switched between all units idle and only
SCALAR busy. For DeepSeek, those pairs accounted for 27.21% and 27.42% on the
two ranks. These are fractions of record pairs. Ring sizing depends on how
many bytes the busiest core writes during the window.

Workload definitions are in the [Paged Attention Case1 scene](../../examples/a5/tensormap_and_ringbuffer/paged_attention/test_paged_attention.py)
and the [DeepSeek K5 fixture](../../tests/st/a5/host_build_graph/deepseek_v41_full_model/README.md).

## Related, outside this directory

| Document | What it covers |
| -------- | -------------- |
| [Log System](../logging.md) | Log levels and sinks — the host/device logging path, distinct from profiling collectors |
| [troubleshooting/](../troubleshooting/README.md) | Device error codes and timeout defaults, for when a run fails rather than runs slowly |
