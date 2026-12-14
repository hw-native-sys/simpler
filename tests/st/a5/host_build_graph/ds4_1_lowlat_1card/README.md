# DS4.1 low-latency single-card ST on A5

Run the [two-card fixture](../ds4_1_lowlat_2card/README.md) on one A5
using an L2 Worker with Calendar PGO disabled. The test is manual and
requires no PyPTO installation, model weights, communication domain or
second device.

The two cases share the [schedule](../ds4_1_lowlat_2card/schedule.csv),
orchestration and kernels. The single-card replay keeps all 1,159 tasks,
2,233 edges, 95 `sync_start` flags, 1,005 early-dispatch flags and the
captured per-role duration budgets. Every round checks all 37,410 execution
stamps, 646 packets, counter snapshots and resets.

A zero communication context selects rank-zero loopback. Mesh and Engram
use slots 1–7 and the LM heads use slots 0–7. Each sender copies a tagged
128-byte packet to a separate receive slot in local GM with `TPUT` and
increments the signal with `TNOTIFY`. Consumers poll with `TTEST` at the
original wait sites. If a block waits for one second, it atomically marks
the round as failed in local GM. Other pending and later waits on missing
signals exit immediately. These blocks leave their execution stamps unset
for the host to report. The host clears the failure state at the start of
each round. This tests scheduling and local synchronization. It does not
measure interconnect latency or model accuracy.

## Run manually

From a Simpler checkout with a current A5 HBG build and matching CANN
environment, activate the project environment and set
`TASKQUEUE_DEVICE_CONF` to the workspace performance configuration.
Warm the callable cache outside the allocation. Keep the quoted value of
`--run` on one line so TaskQueue receives the whole command.

```bash
python -m simpler_setup.tools.scene_test_compile \
  tests/st/a5/host_build_graph/ds4_1_lowlat_1card \
  --platform a5 --runtime host_build_graph --manual only --require-pto-isa

task-submit --device auto --device-num 1 --env TASKQUEUE_DEVICE_CONF \
  --run 'echo "TASK_DEVICE=${TASK_DEVICE:?}" && bash .claude/skills/onboard-arch-precheck/check.sh a5 && python -m pytest tests/st/a5/host_build_graph/ds4_1_lowlat_1card -k test_run --platform a5 --runtime host_build_graph --device "$TASK_DEVICE" --manual only -s'
```

Use `--rounds 3` to check repeated runs with fresh tags. For a separate
single-round audit, add `--enable-chip-swimlane 2 --enable-dep-gen` to
pytest. The audit checks the execution graph, worker assignments for
synchronized tasks and the 43 projection handoffs. The printed output
directory contains `deps.json` and `handoffs.json`.

To test a lost notification, replace `-k test_run` with
`-k test_missing_mesh_notification`. Source 1 copies its first Mesh packet
but skips that notification. The test checks that the host receives 87 of
88 notifications in the snapshot, sees missing stamps across all Mesh
epochs and reaches the final cleanup without a runtime timeout.
