---
name: dsv41-scheduler-benchmark
description: Benchmark DeepSeek V4.1 Flash decode on Ascend A5 and export HBG calendar swimlanes to Perfetto. Use for pypto-lib main, daily CI or dev cases, DSpark B8 or B64 S4 128K EP2 or EP8 TP1, runtime A/B and stacked-PR comparisons.
---

# DeepSeek V4.1 scheduler benchmarks on A5

## Choose the workload

- For A5 Lib decode operator performance, default to the [B8 daily cases](references/pypto-lib.md) from the selected Lib checkout: B8 S4 at 128K for attention and the matching 32-token-per-card MegaMoE EP2 case. Use another shape when requested.
- Use [DSpark S4 full decode at 128K](references/dspark-128k.md) for target-plus-drafter benchmarks. Default to B8 EP8/DP8 with LM-head TP1. Use EP2/DP2 or B64 when requested.
- Use pypto-lib's continuous decode loop for DSpark timing. Prepare with the effective warmup and round counts, preserve Lib's tensor placement, and verify that every request advances from the 128K prefix. Report active requests, target rows per card, final committed positions, timed region and rank aggregation.
- Keep the paired trace and rotating Calendar-key experiments separate from continuous timing. They restore inputs for diagnostic comparisons. Their Host transfer costs cannot establish the cost of Lib's multi-step benchmark.
- For [operator HBG calendar swimlanes](references/calendar-swimlane.md), capture the matching dependency graph and check that the timing records cover the executable tasks.

## Run a matched comparison

1. Pin the workload and each runtime arm. Record the resolved commits and any local diff for the relevant repos, CANN and toolchain versions, the loaded runtime build and scheduler variant, device IDs, graph mode, input shape and routing, warmup, rounds, and the metric and its aggregation. Verify the loaded artifacts for each arm. For a runtime-only comparison, hold the generated business kernels, inputs, graph mode, and build flags fixed.
2. Follow the [A5 precheck](../onboard-arch-precheck/SKILL.md) and the [onboard reservation rules](../../rules/running-onboard.md). Compile, prime caches and prepare inputs before reserving cards. Check existing allocations and queued work against the authorized card budget. Reserve cards for replay and trace collection. Use one representative case for smoke and iteration, then run the requested matrix.
3. Start with profiling disabled for performance samples. Validate golden or replay checks on every arm. Run baseline and candidate on the same physical devices under matching settings, alternating arm order where practical. For calendar scheduler traces, use L2 for scheduling transitions and L3 or L4 for finer diagnosis in a separate capture. Export after releasing devices. For a PR staircase, build each step from the same pinned base and report each absolute time and its change from the preceding step.
4. Save the report with the run configuration and references to raw results. Keep traces, captures, bundles, and binaries on the experiment host. Label missing or failed cases explicitly.

When a request covers both Lib operators and DSpark, present one row per case in a combined report. Include the topology, timing metric, rank aggregation, median, device-wall median when collected, and run status. Link the underlying samples. For DSpark, use the fastest fixed rank by median round total and retain the separate per-round slowest Device wall statistic. Compute A/B deltas only across matching timing metrics and aggregation.

For full-network Ideal, report **Graph** and **No Graph** at zero gap by
default. Add the 1 µs dependency-gap estimates when requested. Honor requests
for a single graph mode.
Use a matched pair of builds with independent L1 captures and complete
dependencies for both. Follow the [full decode reference](references/dspark-128k.md#timing-trace-and-ideal)
for the No Graph fixture, rank matching and report columns.

Keep `effective_us`, Device wall and AICore wall labeled separately.
The optional calendar-candidate estimate uses `IDEAL_TRIAL` and
`IDEAL_BEST` from a cold-PGO diagnostic run with the Simpler Host logger at
DEBUG. Replay every legal candidate from the same training iteration and
sample costs. Report the zero-gap minimum by default and find the 1-us-gap
minimum independently when requested.
The 1-us model charges a launch group with a predecessor after its inputs
and cores are available. Record each winning candidate, iteration, process,
rank and device-counter frequency. Verify the reported candidate counts.

PyPTO's timed benchmark normally sets the Host logger to TIMING. Retain
DEBUG in the separate diagnostic replay to collect these records.
A percentage between an L0 median and a separate estimate is a cross-sample
comparison. Label local-rank estimates with their rank. A joint estimate
also requires cross-rank communication and asynchronous completion edges.

Report the rank selected for performance separately from the source of
the Perfetto trace. Select the shortest physical Worker View across valid
captures of the requested shape and profiling level, and report its rank,
dispatch, span and absolute path on the experiment host.
