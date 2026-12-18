---
name: host-swimlane
description: Capture, export and analyze Simpler Host Swimlanes with host_trace, including multi-device STRACE logs, Submit to Dispatch handoffs, Host and device overlap, HBG Native Prepare, Graph recording, phase timings and bind A/B comparisons. Use for Host delays and control-plane questions. Route device scheduler and single-kernel pipe analysis to Chip and Core Swimlane respectively.
---

# Host Swimlane

Use `python -m simpler_setup.tools.host_trace` from the Simpler checkout that
provides the exporter. Reuse an existing capture if it contains the evidence
needed. Keep logs, device execution and optional phase records from one capture
on one Host clock. Start with the user's actual case, worker topology and inputs.

## Choose what to collect

Host TIMING logs show the process and thread timeline, including Submit,
Dispatch, Native Prepare and Publish Image. Neither HBG switch is required.
Keep the caller's settings unless the requested analysis needs additional data.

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
   settings. Set switches before creating workers. Use TIMING or a more
   verbose Host logger. Keep the first invocation distinct from reuse.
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

Set `RUNTIME` to the actual runtime for thread labels. For TMR use
`tensormap_and_ringbuffer`. For HBG use `host_build_graph`. If you omit
it, the exporter uses the orchestration label for the L2 thread.
Use a fresh output filename. Select complete rounds with repeated `--run-id`
when a failure stretches the viewport. Keep a separate full trace. Use
`--native-pid` for unrelated parents with the same run ID. Check the
[Host trace guide](../../../docs/dfx/host-trace.md) for Serving sidecars.
In Perfetto verify physical PID/TID, expected dispatches and Submit → Dispatch
arrows. Check device IDs when device timing was collected. A group submit can target several workers.
Dispatch IDs can repeat across workers. Avoid inferring cross-process
identity from timing alone. Check `metadata.host_flows.omitted_edges` and,
for individual records, `metadata.host_phase_records`.

## Diagnose

- Follow Submit → Dispatch on the recorded threads. Compare the same run
  across workers and check whether the gap occurs before dispatch, during
  preparation, or while waiting for completion.
- To explain a long stage, clip child intervals to the parent and take
  their union. Report the remaining time as uncovered. Keep concurrent
  threads separate. Counts and totals alone cannot establish individual
  start and end times.
- For intervals added with `--supply-records`, identify both endpoints
  and retain their PID and TID. A gap between log markers can include work
  from several functions.
- For HBG Native Prepare, see the
  [bind analysis notes](references/hbg-examples.md#analyze-a-bind).
- Device wall placement on the Host clock is bounded. Inspect
  `metadata.chip_execution.devices` for uncertainty and per-device gaps.
  Prove full hiding only when the bounds support it. Distinguish overlap
  with a Host runner from overlap with measured device execution.
- Report absolute trace and log paths, capture settings, run and rank,
  measured attribution, gaps in evidence and whether the case completed.
  Diagnostic timings alone cannot establish an uninstrumented speedup.
