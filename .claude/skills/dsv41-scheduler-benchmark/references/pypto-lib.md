# Live pypto-lib decode and daily CI

## Select and freeze the workload

Use Lib main for current upstream performance or the branch requested for the comparison. Use that checkout's `.github/scripts/perf_cases.json`, `.github/scripts/ci_perf.py`, and `.github/workflows/daily_ci.yml` as the source for case IDs, entrypoint flags, and the CI environment. Set up PyPTO and its dependencies with the checkout's runtime pin and the Simpler [multi-repo setup](../../multi-repo-setup/SKILL.md). For a runtime A/B, apply each runtime override through the mechanism supported by the pinned PyPTO checkout and verify the actual binaries loaded by the worker.

For the B8 series, select the A5 V4.1 **decode** cases from the pinned Lib manifest.
The six single-card attention cases cover SWA, C1A full/reindex/reuse, and C2A
full/reuse. Each has eight requests starting at position 131072 and four query
tokens per request (32 new tokens per card). The two-card MegaMoE case uses
32 tokens and six local experts per card with balanced routing. Keep the case
ID and arguments with each result.

List the selected cases and their replay arguments from the Lib checkout:

```bash
python - <<'PY'
import json
import shlex
from pathlib import Path

manifest = json.loads(Path(".github/scripts/perf_cases.json").read_text())
cases = [
    case for case in manifest["cases"]
    if case.get("platform", manifest["platform"]) == "a5"
    and case["case_id"].startswith("dsv4.1-flash-decode-")
    and "-b8-s4-" in case["case_id"]
]
if not cases:
    raise SystemExit("No A5 V4.1 B8 S4 decode cases in this Lib checkout")
print("Sampling:", manifest["sampling"])
for case in cases:
    print(case["case_id"], case["device_count"], case["entrypoint"],
          shlex.join(case["arguments"]), sep="\t")
PY
```

For HBG no-graph, verify per-task submission in the generated orchestration, such as `rt_submit_task`, and compare the same submission mode on both arms. A configuration selecting HBG alone leaves graph submission mode ambiguous. If a dev-branch harness selects no-graph with a PyPTO pass context, record the harness and keep it identical across arms.

For full-network DSpark decode on the same stack, use the [separate B8 S4 128K fixture](dspark-128k.md).

## Run the B8 cases

For each selected case, use the listed entrypoint, arguments and device count.
For example, SWA is `dsv4.1-flash-decode-swa-b8-s4-128k` (one card) and MoE
is `dsv4.1-flash-decode-moe-ep2-equiv-ep64-b8-s4-eplb` (two cards).
The daily workflow's `ci --platform a5` schedules the entire A5 manifest.

For targeted replay, use [`lib_b8_replay.py`](../scripts/lib_b8_replay.py) with
the pinned Lib checkout and its activated environment. The helper uses Lib's
`model_argv`, `ring_config`, `cached_native_only`, and `make_capture` from
`.github/scripts/ci_perf.py`. It supports the single-card attention cases and
the two-card MoE case. Lib's own `ci_perf.py prepare` is for single-device GLM.

Prepare one case on CPU. The helper drives the model's normal input setup,
compiles without dispatch, primes and checks the native loader caches,
and saves the input tensors and independent golden under `$BUNDLE/data`.
Choose a fresh bundle directory on the experiment host. Replay only a bundle
you prepared or trust, using the same pinned Lib checkout and runtime arm.
Preparation records the Simpler identity of each assembled chip callable.
Replay verifies those identities from the selected build's native caches before
dispatch. For a runtime comparison, pass `--expect-runtime host_build_graph`
or `--expect-runtime percounter` to check the runtime emitted by the compiler
for every chip callable. Select the compiler/runtime configuration separately.
When two builds produce different callables, prepare a bundle for each build.

```bash
# Start in the pinned Lib checkout, with the matching toolchain and runtime arm set up.
source activate.sh
LIB="$PWD"
REPLAY=/path/to/simpler/.claude/skills/dsv41-scheduler-benchmark/scripts/lib_b8_replay.py
PYTHON="$(command -v python)"
CASE=dsv4.1-flash-decode-swa-b8-s4-128k
BUNDLE="/path/on/experiment-host/results/$CASE"
DEVICE_NUM=1  # SWA uses one card. Use the selected manifest entry's device_count for other cases.
args=(--lib "$LIB" --case "$CASE" --bundle "$BUNDLE")
"$PYTHON" "$REPLAY" prepare "${args[@]}"
```

Follow the [onboard reservation rules](../../../rules/running-onboard.md),
including checking `task-submit --help`, `task-submit --skill`, and the queue
on the target host. Submit one replay with the number of cards from the
manifest. Forward any toolchain overrides from the preparation environment.

```bash
replay_env=()
for key in PYPTO_SRC PTO_ISA_COMMIT PTOAS_ROOT; do
    if [[ -v $key ]]; then replay_env+=("$key=${!key}"); fi
done
printf -v lib_dir '%q' "$LIB"
printf -v replay_cmd '%q ' env "${replay_env[@]}" "$PYTHON" "$REPLAY" replay "${args[@]}"
task-submit --device auto --device-num "$DEVICE_NUM" --timeout 3600 --max-time 1800 \
    --run "cd $lib_dir && source activate.sh && printf 'TASK_DEVICE=%s\\n' \"\$TASK_DEVICE\" && $replay_cmd"
```

The replay calls `golden.run` with the recorded `runtime_dir`, frozen
`golden_data` and devices from `TASK_DEVICE`, bypassing the model CLI's input
generation. It preserves the model's output checks and the daily ring
overrides, and fails if the native compiler or assembler would run.
It sets `PYPTO_BENCH=1` and takes
`PYPTO_BENCH_WARMUP` and `PYPTO_BENCH_ROUNDS` from the manifest's `sampling`
counts, with device STRACE enabled as in daily CI. Lib's `make_capture` writes
the result to `$BUNDLE/raw-result.json`. Archive that file before repeating
the replay with the same bundle.

## Read the timing

After the allocation ends, run `"$PYTHON" "$REPLAY" report "${args[@]}"`.
This calls Lib's `median_timing` on `$BUNDLE/raw-result.json` with the same
manifest case and sampling settings. It sums dispatches within each rank and
round and reports the lowest fixed-rank median. On A5 it uses AICore wall
when all Effective samples are zero. Record the metric returned by the reducer.

For a table labeled **fastest rank per round**, select the rank with the
shortest AICore wall in each round, pair its Device wall from the same round,
then take each median. Use `aicore_wall_samples` and `device_wall_samples`
from `raw-result.json`, summing dispatches within each rank and round first.
Run Lib's `checked_benchmark` first. Require both fields to have the manifest's
measured round count, the same complete rank set in every round with the
manifest's device count, and matching nonempty dispatch lists for each rank
and round. Every duration must be finite and positive. Mark the timing invalid
if any sample is missing or the two metrics cannot be paired.

For operator swimlanes and Perfetto export, see
[Capture HBG calendar swimlanes](calendar-swimlane.md).
