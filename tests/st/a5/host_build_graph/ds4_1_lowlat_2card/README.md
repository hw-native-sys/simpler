# DS4.1 low-latency two-card ST on A5

Run one decode step on two physical ranks with HBG Calendar and online PGO
disabled. The manual ST defaults to one functional invocation with full
integer checks. It skips warmups, timing reports, trace output and dependency
export. It requires no PyPTO installation, model weights or external data.

For one device, run the [single-card ST](../ds4_1_lowlat_1card/README.md)
with packet and signal slots in local GM.

## What the test preserves

The fixture comes from DSv4.1 Flash Lowlat on A5, batch 1, six tokens, 131072
historical tokens, Host Engram and the model's zero-weight performance inputs.
Source revisions were PyPTO-lib `d666083e`, PyPTO `70a09ae24` and Simpler
`df0c6edf1`. The eight ranks agreed on the executable graph.

* `schedule.csv` follows the original submission order. Its `task` and
  `predecessors` use the source task IDs. The replay uses zero-based row
  indices. Tensor allocation nodes are omitted. The 2233 distinct edges are
  explicit dependencies among 1159 tasks (236 Cube, 598 Vector, 325 1C2V).
* Block counts, both Vector roles, 95 `sync_start` flags from the generated
  orchestration and 1005 early-dispatch flags are retained. Calendar chooses
  worker placement and the actual HWTS, SSBUF and CntNotify synchronization.
  In particular, 43 projection pairs each hand off 16 MIX blocks (48
  executions) to 20 Cube blocks.
* A stub occupies each role for its median rank-7 L1 kernel duration in ns.
  Actual communication counts toward that duration. The replay does not
  insert captured handoff gaps. Each invocation checks 37410 execution stamps
  per rank, 644 peer packets and two local packets, final counters and resets.
* Mesh uses seven active 128-byte-spaced counters across 88 epochs. In each
  kernel the first seven blocks publish and all 40 or 60 blocks wait for all
  seven peers. Engram publishes twice and each remote gather block waits for
  its own source. Each of the two LM heads includes a local publication and
  every gather block waits for eight signals. The three original cleanup
  tasks snapshot and clear their respective signals.

Seven logical peer channels share one physical peer. Each publication uses
a tagged 128-byte packet, real `TPUT`, atomic-add `TNOTIFY` and a blocking
`TWAIT` at the original consumer boundary. Payloads have distinct check slots
so every exchange can be checked after the run. This exercises scheduling
and synchronization. It cannot predict eight-device bandwidth, independent
peer delays, model numerics or the original kernels' internal pipelines.

## Run manually

Use a Simpler checkout with the A5 HBG runtime, matching CANN toolkit and
repository Python environment. Run the precompiler outside the allocation,
as in the A5 Daily workflow. Both pytest and the measurement tool require
the pinned, clean PTO-ISA checkout and a published callable matching the
current sources. The replay never fetches PTO-ISA or waits for a compiler.
If preparation is incomplete or stale, repeat it before acquiring devices.

The queue examples use the workspace performance configuration in
`TASKQUEUE_DEVICE_CONF` and assume the same checkout and environment for
preparation and execution.

```bash
python -m simpler_setup.tools.scene_test_compile \
  tests/st/a5/host_build_graph/ds4_1_lowlat_2card \
  --platform a5 --runtime host_build_graph --manual only --require-pto-isa
task-submit --device auto --device-num 2 --env TASKQUEUE_DEVICE_CONF \
  --run 'echo "TASK_DEVICE=${TASK_DEVICE:?}" && bash .claude/skills/onboard-arch-precheck/check.sh a5 && python -m pytest tests/st/a5/host_build_graph/ds4_1_lowlat_2card --platform a5 --runtime host_build_graph --device "$TASK_DEVICE" --manual only -s'
```

Default ST selection excludes this case. Add `--enable-chip-swimlane 2
--enable-dep-gen` to check the trace against the graph in a single round.
For `--rounds` greater than one, pytest disables diagnostics before starting
the Worker and checks the execution stamps and packets on every round.

## Measure scheduling

Build a separate device start gate for each runtime before acquiring devices.
Give each segment a new output directory. The example runs one L0 segment
with one warmup and five timed steps. Only `run` needs the allocation.
After the job releases the devices, `report` reads the saved logs, verifies
both ranks' gate epochs for every invocation and writes `results.json`.

```bash
export LOWLAT_GATE="$PWD/build/lowlat-gate"
python .claude/skills/dsv41-scheduler-benchmark/scripts/device_start_gate.py \
  --runtime-dir "$PWD/build/lib/a5/onboard" --output-dir "$LOWLAT_GATE"
export LOWLAT_OUT="$PWD/outputs/lowlat-a1"
task-submit --device auto --device-num 2 \
  --env TASKQUEUE_DEVICE_CONF --env LOWLAT_GATE --env LOWLAT_OUT \
  --run 'bash .claude/skills/onboard-arch-precheck/check.sh a5 && python -m tests.st.a5.host_build_graph.ds4_1_lowlat_2card.measure run "$LOWLAT_OUT" --gate-runtime "$LOWLAT_GATE/runtime/a5/onboard" --rounds 5' &&
python -m tests.st.a5.host_build_graph.ds4_1_lowlat_2card.measure report "$LOWLAT_OUT"
```

For paired revisions submit four separate jobs in A, B, B, A order.
Use each revision's own gate and record the ordered device IDs for each
segment. Compare only segments with the same physical pair in the same
rank order. Report each segment mean and compare the ten timed samples
per revision. Use the mean of the per-step rank maxima of `aicore_wall_us`
for scheduling. The report also includes `device_wall_us`.

To collect L2, use a separate job and a new output directory. Replace
`--rounds 5` with `--l2`, then run the same offline report command.
Both ranks must supply a `deps.json` matching all 2233 edges. The audit
checks every predecessor boundary and distinct workers for `sync_start`.
Each report run removes the previous summary and both handoff files
before validation. It writes the handoffs only after both ranks pass.
Each `round0/rank*/d0/handoffs.json` contains wait sources and projection
gaps from the last producer kernel return to the first consumer kernel
entry. Counts are per execution and can change with scheduling.
For Perfetto, pass `recording_N/execution_M/chip_swimlane_records.json`
under the same rank dispatch directory to `simpler_setup.tools.swimlane_converter`.
