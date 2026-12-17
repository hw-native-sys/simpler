# DS4.1 low-latency two-card ST on A5

Run one decode step on two physical ranks using a static HBG Calendar
with online PGO disabled. This manual ST uses synthetic inputs and skips
warmups, timing reports, trace output and dependency export by default.
It requires no PyPTO installation, checkpoint or external data.

For one device, run the [single-card ST](../ds4_1_lowlat_1card/README.md)
with packet and signal slots in local GM.

## What the test preserves

The fixture comes from DSv4.1 Flash Lowlat on A5, batch 1, six tokens, 131072
historical tokens and the Host Engram capture.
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
* All 40 target layers and three draft layers run on the AIC and AIV
  pipelines. One target weight bank and one draft bank serve the repeated
  layers. The 202 kernel entries in use include the sparse attention, index
  selection, quantized projection, expert, LM head and sampling kernels.
  There is no delay loop for matching a captured duration.
* Mesh uses seven active 128-byte-spaced counters across 88 epochs. In each
  kernel the first seven blocks publish and all 40 or 60 blocks wait for all
  seven peers. Engram publishes twice and each remote gather block waits for
  its own source. Each of the two LM heads includes a local publication and
  every gather block waits for eight signals. The three original cleanup
  tasks snapshot and clear their respective signals.
* The local graph cannot express cross-rank dependencies. The two-card
  replay sets `phase_anchor` on 88 Mesh tasks, four Engram tasks and four
  LM head tasks that send or wait for peer signals. Calendar preserves
  their phase order and avoids adding waits between independent branches
  in those phases. Local cleanup tasks and single-card loopback use no
  anchors.

Seven logical peer channels share one physical peer. The original BF16
Mesh, Engram and LM head tiles move through real `TPUT` operations. The
sender also sends a tagged 128-byte validation packet per publication,
then uses atomic-add `TNOTIFY`. Consumers use `TWAIT` at the original wait
sites. The Engram table itself is simulated in local device memory.

## Data and checks

The two manual STs share `kernels/vendor/` and `kernel_config.json`. The
snapshot contains the generated C++ for the active entries, the external
Lib kernels and their VPTO helpers exported as LLVM IR. It builds with the
same native compiler as the full-model ST. The source entry was
`models/deepseek_v4_1_flash_lowlat/decode_fwd_lowlat.py` with TP8, a
weight bank size of one for both models and start position 131072.
The generated files under `kernels/vendor/` retain the exporter's PTO
namespace imports and formatting. Keep those conventions confined to the
snapshot. Its communication adapters map TP8 addresses to the available
hardware and check waits before reading peer data. When refreshing the
snapshot, preserve these checks and the fault test's second Mesh handshake.
Both cache lookup and compilation resolve their sources and include paths
through `native.program_inputs`.

`schedule.csv` binds the original ordered tensor views and scalar operands
to each task. In `layout.json`, a view records the
storage bank, byte offset, Simpler dtype and dimensions. Banks 0, 1 and 2
hold resident data, checked state and the communication window respectively.

Each rank needs about 2.64 GiB of model buffers plus runtime memory.
The host initializes the model in 42 chunks, sharing one 64 MiB staging
buffer across both ranks. Each chunk is copied to both ranks before the
buffer is reused. A failed upload releases all model allocations immediately.
After upload the dedicated two-card Worker owns both models. The host
checks independent copies of the state and receive window so a validation
traceback cannot keep shared buffers open.

If a wait times out, the run can still reference the buffers. `Worker.close()`
drains the submissions before teardown. If close times out, the replay
retries it once on the thread that initialized the Worker. A second timeout
reports that cleanup is unconfirmed. The replay keeps the original run
error as the primary exception and chains the cleanup error. It never
frees a model that an unfinished run may still use.

Weights are generated locally. Most matrices use zeros, with nonzero
embedding rows, HC projection, routing biases, cache contents and scales.
The first embedding and HC partial are checked against the number of
rank-zero contributions. The test also checks six active experts in the
first MoE, the decode commit, draft IDs and confidence. The accepted
prefix determines the sample count and the row containing the next token.
Each accepted ID must match its sample and fall within the vocabulary.
Unused positions in `accepted_ids` must be -1. The saved token must match
the last accepted ID.

Each round verifies 644 peer and two local validation packets per rank,
counter snapshots and resets. Before launch the test fills the Engram
and both LM head receive regions with BF16 1.0.
Their zero projection weights produce zeros, so a missing tile is visible
even if the validation packet and signal arrive. The test includes all
eight LM head slots and skips the local Engram slot in both epochs because
the gather reads that shard directly. It cannot distinguish two swapped
tiles with identical contents.

This exercises the actual compute instructions, tiling and data movement.
Weight reuse affects cache locality. The synthetic route, local Engram
storage and reduced peer count limit how closely this reproduces trained
model outputs and TP8 memory and interconnect traffic.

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
--enable-dep-gen` for a single-round audit. The L2 trace verifies 37,410
executions per rank, including one Cube and both Vector lanes for each
MIX block. This keeps per-block validation writes out of the measured kernels.
For `--rounds` greater than one, pytest disables diagnostics before starting
the Worker and checks model results, payloads and counters on every round.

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
