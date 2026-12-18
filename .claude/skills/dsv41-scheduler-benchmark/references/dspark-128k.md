# DSpark S4 decode at 128K

Use `models/deepseek_v4_1_flash/decode_fwd_dspark.py` for the complete target
and drafter workload. Select the requested Lib and Simpler revisions, record
the actual loaded binaries, and use a separate output directory for every
shape and runtime arm.

## Match the workload

The default is B8 on eight cards. Use `EP=2` for the two-card fixture or
`BATCH=64` for a larger batch. DP follows EP. The table describes EP8.
With EP2, the same per-card expert counts give 12 target and 4 drafter
experts in total, and the Engram group size is 2.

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
BATCH=8
EP=8
ENGRAM_GROUP=$((EP < 4 ? EP : 4))
FLAGS=(
  -p a5 --ep "$EP" --dp "$EP" --lm-head-tp 1
  --decode-batch "$BATCH" --active-requests "$BATCH" --start-pos 131072
  --experts-per-rank 6 --draft-experts-per-rank 2 --balanced-routing
  --weight-bank-size 1 --draft-weight-bank-size 1 --packed-routed-weights
  --engram-storage device --engram-parallel-size "$ENGRAM_GROUP" --engram-table-rows 16000000
)
```

Check the selected entry's `--help` and import-time shape parser. The
helper passes both the physical capacity (`--decode-batch`) and the live
count (`--active-requests`). It checks S4, the initial committed position,
the empty draft pool and the target row count on every rank.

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
OUT="/path/to/new/dspark-ep${EP}-b${BATCH}-s4-128k"
"$PYTHON" "$SCRIPT" inspect --lib "$LIB" --output "$OUT" --ep "$EP" --batch "$BATCH"
"$PYTHON" "$SCRIPT" prepare --lib "$LIB" --output "$OUT" --ep "$EP" --batch "$BATCH"
```

Preparation compiles graph and native binaries and freezes the input tensors
and synthetic draft-head reference. Prepare a new bundle if the reference
file is missing. For collective schedules using Golden rank synchronization,
`prepare` and `prime` build the adapter on CPU against the selected Host
runtime. A5 HBG uses the device gate. TMR uses HCCL stream release.
Replay fails on an adapter cache miss. Run `prime` outside the allocation
with the same runtime, SDK and output directory before resubmitting.

Create inputs, packed weights and shared-memory buffers before allocating
devices when the selected version supports CPU staging. Long-context mmap loading can still incur a large
`share_memory_()` copy inside runtime. Inspect that cost and use the Lib
prepared-input API or an owned shared-memory keeper when needed. Keep the
keeper alive until the device job is terminal. Check host memory and
`/dev/shm` capacity before staging B64. Audit all ranks for 256 target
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
printf -v precheck 'bash %q a5' "$SIMPLER_ROOT/.claude/skills/onboard-arch-precheck/check.sh"
printf -v replay '%q ' "$PYTHON" "$SCRIPT" run --lib "$LIB" --output "$OUT"
task-submit --device auto --device-num "$EP" --max-time 180 "${env_args[@]}" \
  --run 'test -n "$TASK_DEVICE" && '"$precheck && $replay"
"$PYTHON" "$SCRIPT" summarize --lib "$LIB" --output "$OUT"
```

Use the installed queue's supported runtime limit. Wait for the task to
finish, preserve exit status and logs, and verify the native entry's
compact MTP pool, state commit and metadata checks. The helper retains
timing samples on a validation failure and refuses a validated summary.
Keep failed samples labeled diagnostic. This synthetic fixture has the
entry's own checks and supplies no independent trained-model golden.

### Continuous decode timing

`prepare` enables Lib benchmarking before the entry constructs its specs.
Lib sizes the page tables and sequence limit for the whole run, including
at least one warmup. A 10-warmup, 100-round run needs 110 steps.
Use a fresh directory when changing sampling. Rebuild any bundle that
lacks `fixture.decode_steps`.

`run` uses the prepared specs unchanged. Lib's resident runner owns the
weights, caches, recurrent state and workspace. Each dispatch consumes
the preceding dispatch's state, including the transition from warmup to
measurement. The 131072 prefix applies at the start of the run. Lib reads
resident outputs back for final validation after the loop.

`raw-result.json` and `summary.json` record `final_committed` by rank
and request. For a run of N steps each active request must advance by
N to 4N tokens, depending on acceptance. Report the observed range and
the sampling counts. For Host analysis distinguish initial uploads,
per-dispatch transfers, and final readback. Verify placement with the
selected Lib revision before attributing transfer costs to the runtime.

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

Lib checks sampling and selects the primary metric. DSpark sums dispatches
within each round for each rank, then selects the smallest rank median.
The summary records this as `timing_aggregation=min_rank_median` and names
the winning `timing_rank`. Pair the fastest AICore median with Device wall
on that same rank. Report the smallest Device wall rank median separately
from the median of the slowest rank in each round. Lib daily reports may
use that latter reduction. Keep the aggregation fixed across comparisons.

Collect L1 timing and dependencies in a separate device task. The two
trace passes restore the same initial recurrent state, with paired prefix
caches kept resident. Golden manages shared tensors and worker preparation
for both passes. Check `inout_resets == 2` in `trace-result.json`.
This captures the initial decode step. Use `run` for steady-state Host
timing. Export on CPU after the cards are released.

```bash
printf -v trace '%q ' "$PYTHON" "$SCRIPT" trace --lib "$LIB" --output "$OUT" --trace-level 1
task-submit --device auto --device-num "$EP" --max-time 180 "${env_args[@]}" \
  --run 'test -n "$TASK_DEVICE" && '"$precheck && $trace"
"$PYTHON" "$SCRIPT" export-trace --output "$OUT" --trace-level 1
```

### Graph and No Graph Ideal

Prepare a matched pair for each requested full-decode shape. Keep Lib, PyPTO,
Simpler, the scheduler, build flags, frozen inputs, device IDs and rank mapping
fixed. Use separate CPU-prepared bundles and device submissions for the two
modes. Restore the same initial state before each profiling pass.

- **Graph.** Use the selected Lib revision's native Graph scopes. Retain
  children, internal dependencies, outer predecessors, child roots, leaf
  completions and outer successors. If dep-gen only exports shells, fill in
  the missing edges from the same runtime revision and use its TaskId API to
  identify children.
- **No Graph.** Use a verified Graph-disable option if the selected version
  exposes one. Otherwise, in an isolated Lib fixture, remove the `pl.graph`
  wrappers around the target and drafter orchestration while preserving their
  bodies, control flow, kernel calls, tensor dataflow and explicit
  synchronization. In V4.1 Flash, start with `decode_fwd.py` and
  `dspark_drafter.py` and check the full entry for other active Graph scopes.
  Save the fixture diff. Verify that the generated orchestration submits the
  former children as ordinary tasks and that the replay has no Graph
  invocations. Offline shell expansion retains the boundary edges for the
  Graph estimate.

Run the native validation in both modes and check that the business work and
outputs agree for the frozen inputs. Capture dep-gen and L1 timing separately
within each mode. Pair the passes with the runtime's dispatch identities and
verify the rank, program and execution epoch of each capture. Check that the
complete DAG and name map cover all timed tasks, block counts and active
AIC/AIV slots. Keep incomplete graphs or failed validation out of the
comparison and record the reason for any missing result.

Use the fastest complete L1 Worker span in the reported performance mode
(normally Graph) to select the comparison rank. Compute both sets of estimates
from their own dependencies and timing on that same logical rank. Preserve all
ranks. Label any separately reported fastest No Graph rank and its results.

Use the same finite-resource scheduling model for both modes. Model 32 AIC
and 64 AIV, measured task durations, and ordered waves for launches that
exceed the pool. Solve at zero gap by default. For an optional 1 µs estimate,
add a startup delay after all dependencies of each dependent compute task
are ready. Charge the delay without occupying cores. Validate precedence and
resource use. Record the solver or heuristic, dependency and resource lower
bounds, and validation status. Measured task durations that include communication retain peer wait,
so the two estimates can reflect different task costs as well as different
dependency constraints.

Report both modes and keep any primary performance percentage paired with
the same mode's Ideal and AICore wall. Add `Graph Ideal +1 µs` and
`No Graph Ideal +1 µs` only when requested.

| Case / rank | Graph Ideal | No Graph Ideal | Graph Device wall (AICore wall) |
| ----------- | ----------- | -------------- | ------------------------------- |
| B8 / r0 | — | — | — |

The separate `IDEAL_TRIAL` / `IDEAL_BEST` diagnostic evaluates the runtime's
legal calendar candidates at a given Host training iteration. Preserve
DEBUG logging, verify candidate counts, device-counter frequency, rank and
calendar key, and report the zero-gap winner. Report the separately selected
1-us-gap winner when requested.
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

The native benchmark above uses Lib orchestration as generated. Verify the
actual Graph invocation and ordinary-phase counts for the pinned Lib revision.
PyPTO-Lib [#2222](https://github.com/hw-native-sys/pypto-lib/pull/2222) flattened
the remaining four decode Graph scopes. Each rank plans its own calendar.
Use the `chip.run.bind.calendar.plan` span for planning through image assembly.
Report `outer_seed` and the sum of `graph_seed` spans separately for each rank.

For a separate EP2/B8/TP1 experiment, [the adapter](../scripts/dspark_calendar_hash.py) detects
the generated 32-row Markov selection branch. Both arms use the same frozen
inputs and business kernels. Both modes pass explicit Graph calendar keys.
Exact mode includes the live row count in the key.
Bucket mode supplies a key for the row storage and launch geometry, while the
live row counts are still passed per dispatch. The experiment rotates 1, 3, 7
and 8 active requests. The adapter keeps the restored inputs and compared
outputs on the Host for this diagnostic. Each arm must pass a CPU-only prepare and cache check.
Run both arms on the same pair of devices and compare their output tensors and
timing records before using the results. Both arms emit `graph_bucket` events.
Check for four recurring keys in exact mode and one in bucket mode. The L3
runner must set `CallConfig.outer_calendar_hash` on chip submissions when
outer PGO is enabled.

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
    --run 'test -n "$TASK_DEVICE" && '"$precheck && $replay"
done
```

Check the user-wide queue quota before each submission. After both jobs finish,
run `compare --exact "$TRIAL/exact/first-1" --bucket "$TRIAL/bucket/first-1"
--output "$TRIAL/comparison.json"` with the same adapter.
With `--gate-runtime`, HBG synchronizes device start and keeps placement
independent on each rank. Rebuild the wrapper and runtime together. The
comparison verifies matching start epochs and peer arrivals on both devices.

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
