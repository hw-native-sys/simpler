---
name: host-swimlane
description: Capture, export and analyze Simpler Host Swimlanes with host_trace, including multi-device STRACE logs, parent and child handoffs, Host and device overlap, HBG Native Prepare, Graph recording, phase timings and bind A/B comparisons. Use for Host delays and control-plane questions. Route device scheduler and single-kernel pipe analysis to Chip and Core Swimlane respectively.
---

# Host Swimlane

Use `python -m simpler_setup.tools.host_trace` from the Simpler checkout that
provides the exporter. Reuse an existing capture if it contains the evidence
needed. Keep logs, device execution and optional phase records from one capture
on one Host clock. Start with the user's actual case, worker topology and inputs.

## Choose what to collect

Keep the caller's settings unless the question needs more evidence. Set
environment variables before importing Simpler and the Host logging
threshold before creating workers. Choose Host collection depth independently
of the worker hierarchy, Chip Swimlane and Core Swimlane.

| Capture | Settings | Use |
| ------- | -------- | --- |
| L0 | Host log level `error`, device timing off | Application baseline measured outside the trace. |
| L1 | Host `timing`, `SIMPLER_HOST_TRACE_LEVEL` unset | Main work and waits on real threads, per-child dispatch lifetimes, Host calls and handoffs. |
| L2 | Host `timing`, `SIMPLER_HOST_TRACE_LEVEL=2` | Nested Scheduler, argument preparation, calendar, output and resource release detail where recorded. |

For A5 add `SIMPLER_DEVICE_STRACE_ENABLE=1` to L1 and L2 to measure Stream
execution. The level setting alone cannot enable records when TIMING is off.

| Additional evidence | How to collect it | What it tells you |
| ------------------- | ----------------- | ----------------- |
| Device execution | `SIMPLER_DEVICE_STRACE_ENABLE=1` | Device wall time and same-device gaps when the launch and cycle markers are present |
| HBG stage intervals and statistics | `SIMPLER_HBG_BIND_BREAKDOWN_ENABLE=1` | Each bind's `chip.run.bind.*` spans, CPU and fault counters where available, plus per-operation counts and totals in the log |
| HBG individual events | `SIMPLER_HBG_HOST_PHASE_RECORDS_ENABLE=1` and a persistent output prefix per rank and dispatch | Start and end times of submissions, recording and waits in `host_phase_records.jsonl` |

Both HBG switches are off by default. Select either independently or both when
the question requires both. The breakdown times repeated operations even
when it only logs their totals. Individual records add buffering and file
output. The exporter can restore stage intervals from records alone and
deduplicates matching STRACE stages when both sources are present.
Keep Chip and Core Swimlane settings independent.

## Capture

1. Record revisions, case, rank count, inputs, warmup, measured rounds and
   settings. Keep the first invocation distinct from reuse. To measure
   overhead compare identical workloads and application time boundaries
   across L0, L1 and L2. Follow the [overhead checks](../../../docs/dfx/host-trace.md#validate-the-measurement).
   TIMING minus WARN includes ordinary TIMING logs, Host capture and any
   enabled device timing. To isolate Host capture, keep logging thresholds
   fixed, disable device timing and vary only the Host trace build switch.
   Compare TIMING with ERROR for total configuration cost. Use
   uninstrumented L0 for performance claims. Report which settings changed.
2. For hardware follow [the queue rules](../../rules/running-onboard.md).
   On the target host read `task-submit --help` and then `task-submit --skill`.
   Prepare binaries and inputs first. Submit one case with the requested card
   count, the [architecture check](../onboard-arch-precheck/SKILL.md) and
   execution in the same allocation. Consume `TASK_DEVICE` in the job.
3. Save both the command log and every process log. A benchmark may capture
   stderr into a temporary file. Preserve that file before cleanup. When the
   runner switches to a log spool, prebind a persistent directory before
   creating workers. In the driver, after loading Simpler, use

   ```python
   from pathlib import Path
   from _task_interface import _set_host_log_directory

   log_dir = Path("capture/host").resolve()
   log_dir.mkdir(parents=True, exist_ok=False)
   if _set_host_log_directory(str(log_dir)) != str(log_dir):
       raise RuntimeError("Failed to persist Host logs")
   ```

   A benchmark that parses only stderr needs these flushed logs as parser
   input too. Preserve the original measurements.
4. For detailed HBG records give each submission a unique
   `CallConfig.output_prefix`, for example `capture/phases/rank1/d3`. Check the
   actual files. A Host-only flag may leave two workers writing the same
   JSONL when the driver only splits directories for device diagnostics.
   Verify one complete JSON object per pass, nonempty records, zero drops and
   unique `(pid, inv)` pairs matching the recorded binds. Check each expected
   rank and run. Missing, interleaved or truncated lines invalidate the detail.
   Use the [per-pass checks](references/hbg-examples.md#driver-modes) on the
   combined logs and actual JSONL files before attributing individual calls.
5. For standalone A2/A3 Qwen and DeepSeek examples, see
   [the driver recipes](references/hbg-examples.md). For a new PyPTO driver,
   inspect its capture and directory handling before choosing options.

## Export and verify

After the job exits, point `CAPTURE` at this run only. Supply the sources
that exist. The directory input reads `host.<pid>.log`. For a plain STRACE
log alone, use `python -m simpler_setup.tools.host_trace run.log -o HostTrace.json`.

```bash
sources=()
if [[ -f "$CAPTURE/command.log" ]]; then sources+=("$CAPTURE/command.log"); fi
if compgen -G "$CAPTURE/host/host.*.log" >/dev/null; then
  sources+=("$CAPTURE/host")
fi
detail=()
if [[ -n ${RUNTIME:-} ]]; then detail+=(--runtime "$RUNTIME"); fi
while IFS= read -r -d '' file; do
  detail+=(--host-phase-records "$file")
done < <(find "$CAPTURE" -name host_phase_records.jsonl -print0)
python -m simpler_setup.tools.host_trace "${sources[@]}" \
  "${detail[@]}" -o "$CAPTURE/HostTrace.json"
```

Use a fresh output filename. Optional `RUNTIME` records `host_build_graph`
or `tensormap_and_ringbuffer` in metadata. Export the full trace before
selecting runs. Repeated `--run-id` filters native roots when all selected
cards have dispatch evidence from one parent. Use `--native-pid` for
unrelated parents with the same run ID. A resident callback can submit
many Groups in one run. Inspect the dispatch and member IDs within it.
See the [Host trace guide](../../../docs/dfx/host-trace.md) for Serving sidecars.

Check the following before attributing a delay.

- Verify the expected processes, TIDs, cards and dispatch counts. Look for
  `[HOSTLOG_DROPS]` and unexpected truncation. Check `metadata.host_phase_records`
  when phase records are present.
- Inspect `metadata.host_views.omitted_intervals` and
  `metadata.host_flows.omitted_edges`. Recheck missing endpoints in the full
  capture, since a selection may exclude a related event.
- For A5 verify four `chip.clock_sample` records per card through shutdown.
  Inspect `metadata.chip_execution.devices` for `calibration_status`,
  `placement_error_bound_ns` and unplaced events in top-level
  `unalignedDeviceSpans`. Keep cross-card uncertainties separate.

## Diagnose

1. Identify a member by parent PID, run, task slot, worker, Group index and
   dispatch. The parent's child Dispatch track runs from the start of
   handoff to the start of completion processing. Concurrent dispatches
   use adjacent rows. This elapsed time includes queueing and observation.
2. Follow the local L3 dispatch arrow into `chip.read_request`. On the
   physical thread inspect request decoding, argument preparation, native
   preparation, launch and any wait for activation. Compare with the prior
   AICPU RunWall or AICore Compute interval on its own Stream. Use the
   previous gap of that same Stream, measured from device cycles. Require
   Host-to-device overlap to exceed the placement error before claiming it.
3. Follow retirement, output handling and explicit Stream waits on the
   thread performing them. `chip.publish_result` connects to `node.complete`.
   Check root-handle or task waits on the caller's thread. For actual result
   access use a recorded application timestamp, such as `trace.instant("ready")`.
   The Scheduler's receipt alone cannot establish when the caller read it.
4. A physical thread has one lane. Nested slices include their children.
   Clip child intervals to the inspected interval and subtract their union.
   Never add elapsed Host Call or dispatch lifetimes to physical work.
   Declare asynchronous work with a logical track at the source if a pair
   of physical scopes crosses.
5. Audit each unexplained L1 gap by PID, TID, endpoints and duration.
   Check `scheduler_loop` progress and `spins` for empty polls. No event
   for an interval can mean idle time, empty polling, uninstrumented work,
   descheduling or loss. Give evidence for any attribution. Use L2 to
   refine recorded work. Keep any unresolved gaps visible.
6. For HBG binding detail see [the bind analysis notes](references/hbg-examples.md#analyze-a-bind).
   For extra application intervals supplied via `--supply-records` preserve
   both timestamps and the original PID and TID.
7. Report absolute log and trace paths, settings, completion status, run
   and rank, measured work, uncertainty and missing evidence. Use the L0
   application timing for uninstrumented performance.
