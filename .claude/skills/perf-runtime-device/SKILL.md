---
name: perf-runtime-device
description: Benchmark the hardware performance of all scene tests under a runtime (tests/st/<arch>/<runtime>/, $ARGUMENTS). Use when the user asks to benchmark all examples of a runtime on hardware.
---

# Benchmark the hardware performance of all scene tests under `tests/st/<arch>/<runtime>/`

If `$ARGUMENTS` is provided, use it as the runtime name. Otherwise default to
`tensormap_and_ringbuffer`. Reference `tools/benchmark_rounds.sh` for the full
implementation pattern (device log resolution, timing parsing, reporting
format). Detection / isolation procedures live in
[`../../lib/onboard-detection.md`](../../lib/onboard-detection.md).
Use the [benchmark evidence guidelines](../benchmark/SKILL.md#evidence-for-a-performance-claim)
when interpreting scene timings or comparing runs.

1. Validate the runtime is one of: `host_build_graph`,
   `tensormap_and_ringbuffer`. If not, list valid runtimes and stop.
2. If `command -v npu-smi` is not found, tell the user this requires hardware
   and stop.
3. **Precheck + detect platform** (§A) — gate on real silicon, then read the
   detected arch into `PLATFORM`.
4. **Select a single idle device** (§C) — or let `task-submit` pick via
   `--device auto --device-num 1`. Hold one lock for the whole sweep (let
   `task-submit` own the loop) rather than re-locking per example.
5. Enumerate all subdirectories under `tests/st/<platform>/$ARGUMENTS/` that
   contain a `test_*.py` directly beneath them.
6. **Run through `task-submit`** (§E). For each example, run the same
   `run_bench()` pattern from `tools/benchmark_rounds.sh`: snapshot logs, run
   `python <example>/test_<name>.py -p <platform> -d $TASK_DEVICE --rounds 10 --skip-golden`,
   find the new log, parse timing, report results.
7. Print only [captured metrics](../benchmark/SKILL.md#step-6-report-results).
   TMR can report Host, Device, Effective, Orch and Sched. HBG reports Host
   and Device plus Sched on A2/A3 or Calendar on A5/A6. Include AICore when
   present. Omit missing metrics. Include average, trimmed average and pass/fail.
