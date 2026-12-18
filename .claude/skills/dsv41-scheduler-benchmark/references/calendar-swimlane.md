# Capture A5 HBG calendar swimlanes and export Perfetto

Use a Simpler revision that includes [#3073](https://github.com/hw-native-sys/simpler/pull/3073).
For a live lib case follow [pypto-lib decode](pypto-lib.md), select the
`host_build_graph` runtime for the chip worker, and pass `enable_chip_swimlane=1`
in the PyPTO run config. The daily benchmark disables profiling. Use a separate
correctness run with `PYPTO_BENCH=0` and set the swimlane flag on the config
passed to `golden.run`. Use L1 for kernel lanes. For the [A5 calendar
scheduler](../../../../docs/dfx/chip-swimlane-profiling.md#a5-hbg-calendar),
set `enable_chip_swimlane=2` to include scheduler transitions and AICPU
lifecycle. L3 adds scalar scheduler phases and L4 adds detailed memory and
notification operations. Capture at the selected level in a separate
board replay and export after releasing the reservation.

Check scheduler mode 5, `metadata.runtime == "host_build_graph"` and
`metadata.scheduler_model == "calendar"` in the timing capture. Collect the
matching dependency graph with dep-gen. PyPTO's onboard swimlane runner can collect
dependencies and timings in separate passes. Keep their inputs and submitted
task identities matched, and use fresh inputs for passes that mutate arguments.
If the timing pass fails while reopening the device, keep the dependency export
and run the L1 timing pass in a fresh process using the same inputs and runtime.
Pair the files only after confirming the task IDs and execution counts match.

For a distributed PyPTO entry point, set `CAPTURE` to the dispatch prefix
`dfx_outputs/rankN/dN` and `EXECUTION` to the selected
`$CAPTURE/recording_N/execution_M` directory. Keep the HBG `deps.json`,
`name_map*.json` and `dispatch_identity.json` at the dispatch prefix.
Use the tools from the same Simpler checkout.

```bash
python -m simpler_setup.tools.swimlane_converter \
  "$EXECUTION/chip_swimlane_records.json" \
  --deps-json "$CAPTURE/deps.json" \
  --func-names "$CAPTURE/name_map.json" \
  -o "$EXECUTION/merged_swimlane.json"
python -m simpler_setup.tools.critical_path "$EXECUTION" --stdout
```

Set the name-map path to the file generated for the selected capture. Open
`merged_swimlane.json` in Perfetto. When the merged trace is present, the tool
also writes `CPM_static.json` and `CPM_observed.json` with the corresponding
paths highlighted and `critical_path_report.md` with the timing breakdown.

For a distributed workload, select the shortest Worker View across valid
recordings of the same fixture and level. Use the first block start and last
block end from each capture and its own device clock. The L0 performance
reducer identifies the best fixed-rank median independently. Keep both rank
identities in the report. The [DSpark exporter](dspark-128k.md#timing-trace-and-ideal)
can scan existing distributed L2 recordings with `--trace-root`.

Before quoting CPM, verify every executable task joins to the dependency graph
and the per-task AIC/AIV event counts agree with block count and active slots.
Check for edges dropped during the timing join. Preserve dependencies through
kernel-less barriers by projecting their predecessor-to-successor edges onto
the timed tasks in a separate analysis directory. A creator-only endpoint
missing from the task table may be an inline host allocation. Verify this
against the actual submit path before treating it as a zero-duration root.
Unknown endpoints, unmatched dispatches, or unobserved asynchronous completion
make a complete critical path unavailable. A5 HBG L1 rows carry kernel task, block and physical core identity.

The standard Static CPM weights tasks by their measured kernel envelopes,
which can include stagger between blocks. For a conditional bound with
scheduling removed, use verified completion edges and kernel interval lengths.
