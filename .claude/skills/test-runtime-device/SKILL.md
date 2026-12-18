---
name: test-runtime-device
description: Run hardware (onboard) device tests for one runtime ($ARGUMENTS — host_build_graph or tensormap_and_ringbuffer). Use when the user asks to onboard or test a single runtime on real hardware.
---

# Run hardware device tests for a single runtime specified by $ARGUMENTS

Detection / isolation procedures referenced below live in
[`../../lib/onboard-detection.md`](../../lib/onboard-detection.md).

1. Validate that `$ARGUMENTS` is one of: `host_build_graph`,
   `tensormap_and_ringbuffer`. If not, list the valid runtimes and stop.
2. If `command -v npu-smi` is not found, tell the user to use
   `/test-runtime-sim` instead and stop.
3. **Precheck + detect platform** (§A) — gate on real silicon, then read the
   detected arch into `PLATFORM`.
4. **Extract CI timeout** (§D, `st-onboard-<platform>` job):
   `--pto-session-timeout`.
5. **Select a device range** (§C, range ≤4) — or, when wrapping in
   `task-submit`, let it pick via `--device auto --device-num <range size>`.
6. **Read the marker selector out of the same job** you took the timeout from.
   `st-onboard-a2a3` is three pytest passes: the sweep deselects
   `-m "not sdma and not sdma_fault"`, a later step runs
   `-m "sdma and not sdma_fault"`, and a one-device step runs `-m sdma_fault`.
   `st-onboard-a5` uses `--exclude-level 4` and
   does not exclude `sdma`. [Prepare the A5 sweep or A2/A3 SDMA scenes](../testing/SKILL.md#sdma-and-aicore-fault-preparation)
   with `--runtime $ARGUMENTS` before requesting devices. Only A2/A3
   `tensormap_and_ringbuffer` also needs the `sdma_fault` preparation and run.
7. **Run through `task-submit`** (§E). On a5, the underlying command excludes
   only level-4 tests, so SDMA remains in the sweep:

   ```bash
   pytest examples tests/st --exclude-level 4 --platform a5 --runtime $ARGUMENTS \
     --device <range-or-$TASK_DEVICE> \
     --pto-session-timeout <timeout> -v
   ```

   On a platform whose job separates SDMA tests, the underlying sweep command
   is:

   ```bash
   pytest examples tests/st -m "not sdma and not sdma_fault" --exclude-level 4 --platform <platform> --runtime $ARGUMENTS \
     --device <range-or-$TASK_DEVICE> \
     --pto-session-timeout <timeout> -v
   ```

   After the a2a3 sweep, run the SDMA tests for the selected runtime. Use
   `--device-num 1` for the `host_build_graph` prefetch scene or
   `--device-num 2` for the `tensormap_and_ringbuffer` SDMA tests.

   ```bash
   pytest examples tests/st -m "sdma and not sdma_fault" --exclude-level 4 --platform a2a3 --runtime $ARGUMENTS \
     --device "$TASK_DEVICE" --pto-session-timeout <timeout> -v
   ```

   For `tensormap_and_ringbuffer` on a2a3 only, run the fault cases next
   in a separate allocation with `--device-num 1`.

   ```bash
   pytest examples tests/st -m sdma_fault --platform a2a3 --runtime $ARGUMENTS \
     --device "$TASK_DEVICE" --pto-session-timeout <timeout> -v
   ```

   Hardware parallelism is auto-driven by `--device` (one subprocess per
   device); no extra flag needed.
8. Report the results summary (pass/fail counts per task) across all applicable
   passes.
9. If any tests fail, show the relevant error output and which device failed.
