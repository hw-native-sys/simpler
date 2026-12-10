# DSpark S4 decode at 128K

Use `models/deepseek_v4_1_flash/decode_fwd_dspark.py` for the complete target
and drafter workload. Select the requested Lib and Simpler revisions, record
the actual loaded binaries, and use a separate output directory for every
shape and runtime arm.

## Match the workload

The full-network reproduction uses B8 by default. Choose B64 for the larger
batch on the same eight-card topology.

| Parameter | Value |
| --------- | ----- |
| Hardware and parallelism | A5, EP8, DP8, LM-head TP1 |
| Requests and speculative width | B8 or B64 per card, S4, nextn=3 |
| History and target work | initial committed prefix 131072, 32 rows per card for B8 or 256 for B64 |
| Logical experts | 48 target and 16 drafter, 6/2 per card |
| Routing | balanced routing, audit actual expert distribution |
| Weights | synthetic fixture, one target and one draft bank, packed routed MXFP4 |
| Engram | device lookup, group size 4, 16000000 table rows |

The corresponding CLI arguments are explicit.

```bash
BATCH=8 # Set to 64 for the optional eight-card B64 case.
FLAGS=(
  -p a5 --ep 8 --dp 8 --lm-head-tp 1
  --active-requests "$BATCH" --start-pos 131072
  --experts-per-rank 6 --draft-experts-per-rank 2 --balanced-routing
  --weight-bank-size 1 --draft-weight-bank-size 1 --packed-routed-weights
  --engram-storage device --engram-parallel-size 4 --engram-table-rows 16000000
)
```

Check the selected entry's `--help` and import-time shape parser. In an
isolated Lib fixture, set `DECODE_BATCH` to the selected batch and verify `DECODE_SEQ=4` before
importing the model. Prefer a supported CLI shape override if the selected
version provides one. Preserve that fixture diff in the report.

A DeepInfer comparison may require 7 target and 3 drafter physical slots
per card, including one redundant slot each, while logical expert counts
stay 48/16. Use a verified EPLB mapping when supported. Without that mapping,
label the 6/2 workload as a no-redundancy approximation. Raising
`--experts-per-rank` changes logical expert counts in entries that define
`N_EXPERTS = EP_SIZE * N_LOCAL_EXPERTS`.

For an external comparison, audit Q-B scale against the reference's
`synthetic_q_b_scale=0.03125`, TOPK, routing and active experts. Save the
actual fixture values and any mismatch. Keep a historical Engram default
(group size 8, 4096 rows) distinguishable from this reproduction.

## Prepare on CPU and replay

Run [multi-repo setup](../../multi-repo-setup/SKILL.md) for the chosen compiler
and runtime. Record Lib, PyPTO, loaded Simpler and PTO-ISA SHA, PTOAS and CANN
versions, and local changes. Verify HBG loads `host_build_graph` with the
calendar scheduler.

The [helper](../scripts/dspark_benchmark.py) uses the native entrypoint's
long-context fixture and checks the selected S4 capacity before preparation.

```bash
SCRIPT="$SIMPLER_ROOT/.claude/skills/dsv41-scheduler-benchmark/scripts/dspark_benchmark.py"
PYTHON="$(command -v python)"
OUT="/path/to/new/dspark-ep8-b${BATCH}-s4-128k"
"$PYTHON" "$SCRIPT" inspect --lib "$LIB" --output "$OUT" --ep 8 --batch "$BATCH"
"$PYTHON" "$SCRIPT" prepare --lib "$LIB" --output "$OUT" --ep 8 --batch "$BATCH"
```

Preparation compiles graph and native binaries, checks cache reuse, and
freezes input tensors and the synthetic draft-head reference. Prepare a new
bundle if the reference file is missing. Run `prime` on CPU if a prepared artifact needs its
native cache refreshed. Create inputs, packed weights and shared-memory
buffers before allocating devices when the selected version supports CPU
staging. Long-context mmap loading can still incur a large
`share_memory_()` copy inside runtime. Inspect that cost and use the Lib
prepared-input API or an owned shared-memory keeper when needed. Keep the
keeper alive until the device job is terminal. Check host memory and
`/dev/shm` capacity before staging B64. Audit all eight ranks for 256 target
rows and the 131072 initial prefix. The prepared bundle records the chosen
batch. Replay imports the native callable and loads this bundle directly,
without constructing a second fixture through the model CLI.

After checking all of the user's running and pending reservations against
the authorized card budget, submit one case invocation.

```bash
env_args=()
for key in PYTHONPATH PTOAS_ROOT PTO_ISA_ROOT PYPTO_SRC PTO_ISA_COMMIT; do
  if [[ -v $key ]]; then env_args+=(--env "$key"); fi
done
printf -v replay '%q ' "$PYTHON" "$SCRIPT" run --lib "$LIB" --output "$OUT"
task-submit --device auto --device-num 8 --max-time 180 "${env_args[@]}" \
  --run 'test -n "$TASK_DEVICE" && '"$replay"
"$PYTHON" "$SCRIPT" summarize --lib "$LIB" --output "$OUT"
```

Use the installed queue's supported runtime limit. Wait for the task to
finish, preserve exit status and logs, and verify the native entry's
compact MTP pool, state commit and metadata checks. The helper retains
timing samples on a validation failure and refuses a validated summary.
Keep failed samples labeled diagnostic. This synthetic fixture has the
entry's own checks and supplies no independent trained-model golden.

Replay restores frozen InOut state before every benchmark dispatch and
both profiling passes. The fixture starts with an empty draft pool so the
native Markov path publishes proposals into it. Record the initial prefix and actual target rows
for every rank. Use the selected Lib manifest sampling for daily parity
and record shorter sampling explicitly.

## Paired scheduler timing

The native `run` above provides daily-style timing and device IDs. Use
paired scheduler deltas from this entrypoint for diagnosis. A synchronized
comparison also needs device-side release evidence for every timed dispatch.

For a short diagnostic A/B, prepare four fresh pass directories (`A1`, `B1`,
`B2`, `A2`) on CPU under their respective runtime environments. For each
pass set `PASS_DIR` to its directory and `EP` to the card count (2 or 8).

```bash
"$PYTHON" "$SCRIPT" prepare --lib "$LIB" --output "$PASS_DIR" --ep "$EP" --batch "$BATCH" --rounds 5
```

This freezes five measured rounds while retaining the Lib manifest warmup.
Replay each prepared directory once in A, B, B, A order, holding the input,
business kernels, physical cards and rank mapping fixed. Follow the
[onboard reservation rule](../../../rules/running-onboard.md) and submit
each pass separately. Keep its `prepared.json`, `raw-result.json` (including
the allocated devices), and queue task ID and log in that pass's directory.
Save the log with `task-submit --log "$TASK_ID" > "$PASS_DIR/device.log"`
after the task completes.
The default prepare command still uses the Lib manifest sampling.

For an EP2 experiment that records and checks device-side synchronization,
follow the [pinned historical TP2 start-gate workflow](https://github.com/hw-native-sys/simpler/blob/d805d5a6721b32ab4cec6be075fd8fa567415fd1/.claude/skills/dsv41-scheduler-benchmark/references/dspark-8k.md#graph-calendar-key-comparison-on-ep2).
A synchronized scheduler comparison requires release evidence for every
rank and every timed dispatch. Use a separately verified gate for EP8.

## Timing, trace and Ideal

For unprofiled benchmark samples, report each rank's median after summing
the dispatches belonging to a measured round. For the reproduction's
fastest fixed-rank convention, select the smallest AICore median and pair
its Device wall from that rank. If the user requests per-round fastest
rank instead, label that reduction and retain its winning ranks.

Collect L1 timing and dependencies in a separate device task. Export on
CPU after the cards are released.

```bash
printf -v trace '%q ' "$PYTHON" "$SCRIPT" trace --lib "$LIB" --output "$OUT" --trace-level 1
task-submit --device auto --device-num 8 --max-time 180 "${env_args[@]}" \
  --run 'test -n "$TASK_DEVICE" && '"$trace"
"$PYTHON" "$SCRIPT" export-trace --output "$OUT" --trace-level 1
```

Use the shortest complete L1 Worker span for the requested workload and
compute Ideal from that same rank and dispatch. Preserve all ranks.
For each actual compute task, verify the block count and active AIC/AIV
slots, kernel name map, epoch and program identity. Include Graph children,
internal dependencies, outer predecessors, child roots, leaf completions
and outer successors. Use the current TaskId API for child identities.
A shell-only dependency export is insufficient. The exporter rejects
unmatched task/block coverage, leaving expansion or a new capture required.

The reproduction's Ideal is a feasible finite-resource scheduling estimate
using 32 AIC and 64 AIV, measured task/block durations and the complete DAG.
Account for multiple waves when block resource demand exceeds capacity.
Validate the replay's dependency ordering and resource usage. Report the
dependency and resource lower bounds as well as the feasible estimate.
State the heuristic or solver and its limitations. L1 tasks containing
communication retain their measured peer wait.

The separate `IDEAL_TRIAL` / `IDEAL_BEST` diagnostic evaluates the runtime's
legal calendar candidates at a given Host training iteration. Preserve
DEBUG logging, verify candidate counts, device-counter frequency, rank and
calendar key, and report the zero-gap and 1-us-gap winners independently.
Label this estimate by method and capture. A percentage against an L0
median from another capture is a cross-sample comparison. A local-rank
replay provides a local-rank estimate; a joint whole-graph estimate also
requires cross-rank dependencies.

Use [calendar swimlanes](calendar-swimlane.md) for L2 scheduler transitions,
L3 scalar phases or L4 memory activity. Export with the Simpler converter
from the capture's revision. Retain raw records, complete deps and name maps
on the experiment host. Report the selected trace's rank, dispatch, span
and absolute path alongside the table.

## Calendar key experiments

The [pinned Calendar hash recipe](https://github.com/hw-native-sys/simpler/blob/d805d5a6721b32ab4cec6be075fd8fa567415fd1/.claude/skills/dsv41-scheduler-benchmark/references/dspark-8k.md)
uses its original EP2 fixture and source-specific adapter from the same
revision. It records that fixture's TP2 Markov prologue.

The native benchmark above uses Lib orchestration as generated. For a separate
EP2/B8/TP1 experiment, [the adapter](../scripts/dspark_calendar_hash.py) detects
the generated 32-row Markov selection branch. Both arms use the same frozen
inputs and business kernels. Exact mode leaves the Calendar key to the runtime.
Bucket mode supplies a key for the row storage and launch geometry, while the
live row counts are still passed per dispatch. The experiment rotates 1, 3, 7
and 8 active requests. Each arm must pass a CPU-only prepare and cache check.
Run both arms on the same pair of devices and compare their output tensors and
timing records before using the results. Use an A5 HBG runtime that emits
per-Graph `graph_args` and `graph_bucket` cache events. A runtime that
fuses all Graphs into a single `unified_graph` Calendar cannot expose this
experiment's per-Graph key comparison.

Prepare a B8 bundle with `--ep 2 --batch 8`. Then prepare both arms on CPU
with the same Lib revision and run each arm as a separate device task.
`PAIR` is the same comma-separated pair of card IDs for both submissions.
The example uses short smoke sampling.

```bash
ADAPTER="${SCRIPT%/*}/dspark_calendar_hash.py"
for arm in exact bucket; do
  "$PYTHON" "$ADAPTER" prepare --lib "$LIB" --fixture "$EP2_BUNDLE" \
    --scratch "$SCRATCH" --output "$TRIAL/$arm" --mode "$arm" --warmup 8 --rounds 8
done

for arm in exact bucket; do
  printf -v replay '%q ' "$PYTHON" "$ADAPTER" run --lib "$LIB" --output "$TRIAL/$arm"
  task-submit --device "$PAIR" --max-time 180 "${env_args[@]}" \
    --run 'test -n "$TASK_DEVICE" && '"$replay"
done
```

Check the user-wide queue quota before each submission. After both jobs finish,
run `compare --exact "$TRIAL/exact/first-1" --bucket "$TRIAL/bucket/first-1"
--output "$TRIAL/comparison.json"` with the same adapter.
The comparison checks that each dispatch has one 32-row Markov cache
lookup per rank. This TP1 recipe is a functional smoke test. The comparison
records whether the cache was trained before sampling and whether it could
verify device-start gate evidence. The synchronized EP2 workflow is the
pinned historical TP2 recipe above.

## Optional prefill requests

When prefill is requested, use the native `prefill_fwd.py` entry with
EP8/DP8/CP1/LM-head TP1 and 128K total context. Verify the requested new-token
layout and YOCO replay rows against Lib's current fixture.

| New tokens/card | Requests/card | Prefix/request | YOCO replay rows/card |
| --------------- | ------------- | -------------- | --------------------- |
| 2048 | 1 x 2048 | 129024 | 140 |
| 4096 | 1 x 4096 | 126976 | 140 |
| 8192 | 2 x 4096 | 126976 | 280 |

The reference uses device Engram, group size 4, 4000000 table rows and
384 logical experts. Audit supported physical redundancy (52 slots/card
including four replicas), native-entry capacity and routing before replay.
Label a 48-expert no-redundancy fixture as approximate. Prepare each
capacity separately and report unprofiled fastest fixed-rank medians with
the actual warmup and rounds.
