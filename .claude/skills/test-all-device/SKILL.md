---
name: test-all-device
description: Run the full hardware (onboard) CI pipeline (examples + tests/st) with automatic platform and device detection. Use when the user asks to run all device/hardware tests or the full onboard CI locally.
---

# Run the full hardware CI pipeline with automatic device detection

Detection / isolation procedures referenced below live in
[`../../lib/onboard-detection.md`](../../lib/onboard-detection.md).

1. If `command -v npu-smi` is not found, tell the user to use `/test-all-sim`
   instead and stop.
2. **Precheck + detect platform** (§A) — gate on real silicon, then read the
   detected arch into `PLATFORM`.
3. **Extract CI timeout** (§D, `st-onboard-<platform>` job):
   `--pto-session-timeout`.
4. **Select a device range** (§C, range ≤4) — or, when wrapping in
   `task-submit`, let it pick via `--device auto --device-num <range size>`.
5. **Read the marker selector out of the same job** you took the timeout from.
   `st-onboard-a2a3` is three pytest passes, not one: the sweep deselects
   `-m "not sdma and not sdma_fault"`, a later step runs
   `-m "sdma and not sdma_fault"`, and a one-device step runs `-m sdma_fault`.
   `st-onboard-a5` uses
   `--exclude-level 4` and does not exclude `sdma`. Take the expression from
   `ci.yml` rather than assuming, so this skill cannot drift from the job it
   reproduces.
   Before requesting devices, [prepare the A5 sweep or the A2/A3 SDMA and fault cases](../testing/SKILL.md#sdma-and-aicore-fault-preparation).
6. **Run through `task-submit`** (§E). On a5, the underlying command excludes
   only level-4 tests, so SDMA remains in the sweep:

   ```bash
   pytest examples tests/st --exclude-level 4 --platform a5 \
     --device <range-or-$TASK_DEVICE> --pto-session-timeout <timeout> -v
   ```

   On a platform whose job separates SDMA tests, the underlying sweep command
   is:

   ```bash
   pytest examples tests/st -m "not sdma and not sdma_fault" --exclude-level 4 --platform <platform> \
     --device <range-or-$TASK_DEVICE> --pto-session-timeout <timeout> -v
   ```

   After the a2a3 sweep, run the SDMA tests with `--device-num 2`.

   ```bash
   pytest examples tests/st -m "sdma and not sdma_fault" --exclude-level 4 --platform a2a3 \
     --device "$TASK_DEVICE" --pto-session-timeout <timeout> -v
   ```

   Then use a separate allocation with `--device-num 1` for fault injection.
   Pytest runs the four cases serially in separate processes on that device.

   ```bash
   pytest examples tests/st -m sdma_fault --platform a2a3 \
     --device "$TASK_DEVICE" --pto-session-timeout <timeout> -v
   ```

   Parallelism is auto-driven by `--device`: on hardware, one in-flight
   subprocess per device (`--max-parallel auto` = `len(--device)`).
   Within one pytest process, the [L2 fixture](../../../conftest.py) can
   reuse a Worker across SDMA and ordinary scenes with matching runtime,
   device and [startup settings](../../../docs/testing/parallel-execution.md#parallel-test-execution-and-resource-reuse).
7. Report the results summary (pass/fail counts per task) across all applicable
   passes.
8. If any tests fail, show the relevant error output and which device failed.
