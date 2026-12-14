# DS4.1 low-latency single-card ST on A5

Run the [two-card workload](../ds4_1_lowlat_2card/README.md) on one A5
using an L2 Worker with Calendar PGO disabled. The test is manual and
requires no PyPTO installation, model weights, communication domain or
second device.

Both cases run the [same AIC and AIV model kernels](../ds4_1_lowlat_2card/README.md#data-and-checks)
on all 40 target and three draft layers, using two shared synthetic weight
banks and about 2.64 GiB of device buffers. Upload uses one reusable
64 MiB host shared-memory buffer. The normal single-card replay keeps
all 1,159 tasks, 2,233 edges, 95 `sync_start` and 1,005 early-dispatch
flags. In a normal round the test checks the embedding, HC projection,
first MoE routing, decode state, 646 packets, Engram and LM head BF16
transfers and signal resets. The fault injection case checks timeout
reporting and cleanup. It skips the decode checks because downstream
inputs may be incomplete.

A zero communication context selects rank-zero loopback. Mesh and Engram
use slots 1–7 and the LM heads use slots 0–7. Each sender copies its
model payload and an additional tagged 128-byte packet to a separate
receive slot in local GM with `TPUT` and increments the signal with
`TNOTIFY`. Consumers poll with `TTEST` at the original wait sites.
If a block waits for one second, it marks the round as failed in local
GM. A failed wait stops the consumer before it reads the missing payload.
Mesh blocks still publish before waiting, so the later sends and the
three cleanup tasks can finish. The host resets the failure state for
each round. The model stays resident across rounds and is freed before
the next test can reuse the Worker.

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
pytest. The audit checks all 37,410 block and core-role executions,
the dependency graph, worker assignments for synchronized tasks and
the 43 projection handoffs. The printed output directory contains `deps.json` and `handoffs.json`.

To test a lost notification, replace `-k test_run` with
`-k test_missing_mesh_notification`. Source 1 copies its first Mesh packet
but skips that notification. Only the fault test sets `sync_start` on
the second Mesh (task 34) to place its participants on distinct workers.
Block 0 holds the next BF16 write to source 1's slot until block 7 signals
that it skipped the failed read. Block 0 acknowledges the signal before
sending. The host requires both events in order. The bounded wait lets
the sender continue if the event is lost, and the missing acknowledgment
fails the test. The test also checks the timeout count, all 646 validation
packets, the counter snapshots and resets. The source 1 snapshot must
contain 87 notifications out of 88.
