# PerCounter fixed-placement bound

Prepare a [B8 daily case](pypto-lib.md) with one device and
`--expect-runtime percounter`. Use a flat execution with synchronous,
unconditional kernels and no dynamic claim contract. The claim-enabled
executor rejects profiling, so its lane order is unavailable.

Run the following command in a single-device allocation after the A5 precheck.
The replay requires an empty `dfx_outputs` directory in the prepared runtime.
It checks golden outputs and writes the SHA-256 of each fresh L2 capture to
`bound-validation.json` in the bundle.

```bash
scripts=.claude/skills/dsv41-scheduler-benchmark/scripts
python "$scripts/lib_b8_replay.py" capture-bound --lib "$LIB" --case "$CASE" --bundle "$BUNDLE"
```

After releasing the device, select an execution listed in the validation file.
Run the analysis once per execution. The destination must be a fresh file.

```bash
PYTHONPATH=.:python python "$scripts/placement_bound.py" \
    "$EXECUTION/chip_swimlane_records.json" "$BUNDLE/bound-validation.json" "$RESULT/placement-bound.json"
```

The tool reads the task roles, block counts, sync-start flags and completion
predecessors retained from that bind. It joins kernel returns to Worker View
by task, block, worker and raw device ticks. Incomplete execution coverage,
deferred completions and conflicting lane order invalidate the analysis.

Both models keep the placement and order on each physical lane and use the
captured kernel entry-to-return durations. The longest path gives
`model_ticks` with common starts for each MIX block and all blocks of a
sync-start task. `lower_ticks` relaxes those equalities. Compare the latter
with `observed_kernel_span_ticks` for the same execution. Scale by
`1e6 / clock_freq_hz` for microseconds. A common-start model can exceed
the observed staggered execution. These are conditional single-rank spans;
cross-rank dependencies and end-to-end device latency need separate evidence.
