---
name: dsv41-scheduler-benchmark
description: Benchmark DeepSeek V4.1 Flash decode on Ascend A5 and export HBG calendar swimlanes to Perfetto. Use for pypto-lib main, daily CI or dev cases, DSpark 8K EP2/EP8, runtime A/B and stacked-PR comparisons.
---

# DeepSeek V4.1 scheduler benchmarks on A5

## Choose the workload

- Use [pypto-lib decode](references/pypto-lib.md) for Lib main, a dev branch, daily CI cases, or a no-graph A/B with live model kernels. Read the case manifest in the chosen Lib checkout.
- Use [DSpark full decode at 8K](references/dspark-8k.md) for EP2/TP2 or EP8/TP8 target-plus-drafter benchmarks and separate capture and Perfetto export commands.
- Use both when checking whether a runtime change generalizes. Report each suite with its own case inputs, timed region, and rank aggregation.
- For [operator HBG calendar swimlanes](references/calendar-swimlane.md), capture the matching dependency graph and check that the timing records cover the executable tasks.

## Run a matched comparison

1. Pin the workload and each runtime arm. Record the resolved commits and any local diff for the relevant repos, CANN and toolchain versions, the loaded runtime build and scheduler variant, device IDs, graph mode, input shape and routing, warmup, rounds, and the metric and its aggregation. Verify the loaded artifacts for each arm. For a runtime-only comparison, hold the generated business kernels, inputs, graph mode, and build flags fixed.
2. Follow the [A5 precheck](../onboard-arch-precheck/SKILL.md) and the [onboard reservation rules](../../rules/running-onboard.md). Compile, prime caches and prepare inputs before reserving cards. Check existing allocations and queued work against the authorized card budget. Reserve cards for replay and trace collection. Use one representative case for smoke and iteration, then run the requested matrix.
3. Start with profiling disabled for performance samples. Validate golden or replay checks on every arm. Run baseline and candidate on the same physical devices under matching settings, alternating arm order where practical. For calendar scheduler traces, use L2 for scheduling transitions and L3 or L4 for finer diagnosis in a separate capture. Export after releasing devices. For a PR staircase, build each step from the same pinned base and report each absolute time and its change from the preceding step.
4. Save the report with the run configuration and references to raw results. Keep traces, captures, bundles, and binaries on the experiment host. Label missing or failed cases explicitly.

When a request covers both Lib operators and DSpark, present one row per case in a combined report. Include the topology, effective median, device-wall median when collected, and run status. Link the underlying samples for each group.

Keep `effective_us` and `device_wall_us` as distinct metrics. For the calendar lower limit and 1 µs gap, replay all legal calendars generated in each Host scheduling iteration against the same row samples for that iteration. Allow core placement and per-core order to vary. Take the minimum independently for zero gap and 1 µs gap and report the winning candidates and iterations. The 1 µs replay charges a group with a predecessor once, after its inputs and cores are available.

Collect `IDEAL_TRIAL` and `IDEAL_BEST` from a separate cold-PGO diagnostic run with the Simpler Host logger at DEBUG. The records identify the process, calendar key, iteration, candidate and score in device-counter cycles. Associate each process with its device and rank. Include communication and asynchronous completion dependencies where observable. A whole-graph estimate needs the cross-rank edges and joint replay of the rank calendars. Label locally replayed values with their rank and leave whole-graph estimates unavailable when the required edges are missing.

PyPTO's timed benchmark sets the Host logger to TIMING when it creates the workers. Configure the diagnostic harness to retain DEBUG for that replay and check that each `IDEAL_BEST` has the reported number of `IDEAL_TRIAL` records.

Report the rank selected for performance separately from the source of the Perfetto trace. To provide the fastest observed trace, select the shortest physical Worker View across the available captures at the requested profiling level. Report its rank, dispatch, duration and absolute path on the experiment host.
