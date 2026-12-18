# HBG standalone driver examples for A2/A3

See [Host Swimlane](../SKILL.md) for the collection scope and the hardware queue rules.

See the phase definitions and comparison guidance in
[`docs/dfx/hbg-bind-phases.md`](../../../../docs/dfx/hbg-bind-phases.md).
Read it before interpreting any number. This file is the invocation.

The standalone Program drivers submit the model kernel. The parser reports
host bind and image staging. To skip the model kernel, follow the native
prepare-only procedure in the guide. Cold preparation on A5 can still launch
an internal AICPU topology probe.

## The recipe

Set `NAME`, `RUN`, `DEVICES`, `TIMEOUT` and `CASE` from the tables below.
The example runs Qwen with the Host timeline alone in a clean shell.
Set either optional HBG variable before the recipe for the evidence you want.
The suffix labels the run. Only the variables select collection.
`pip install --no-build-isolation -e .` first, and again after every `HEAD` move.

```bash
HEAD_SHA=$(git rev-parse --short HEAD)
NAME=qwen_host
RUN=1                                   # increment for each repetition
LOG="outputs/bind_${NAME}_${HEAD_SHA}_r${RUN}.log"; mkdir -p outputs
[ -e "$LOG" ] && { echo "refusing to overwrite $LOG — bump RUN"; exit 1; }
MARK="$LOG.start"; touch "$MARK"

DEVICES=1
TIMEOUT=2400
ENVS="TORCH_DEVICE_BACKEND_AUTOLOAD=0"
for flag in SIMPLER_DEVICE_STRACE_ENABLE SIMPLER_HBG_BIND_BREAKDOWN_ENABLE SIMPLER_HBG_HOST_PHASE_RECORDS_ENABLE; do
  if [[ -v "$flag" ]]; then ENVS+=" $flag=${!flag}"; fi
done
CASE="examples/a2a3/host_build_graph/qwen3_14b_decode/main.py -p a2a3 --skip-golden"
TAIL="--rounds 6 --log-level timing"

DRIVER=python
if [[ ${SIMPLER_HBG_HOST_PHASE_RECORDS_ENABLE:-} == [1tT]* ]]; then
  TAIL="--rounds 1 --enable-pmu 2 --log-level timing"
  H="$(realpath outputs)/bind_${NAME}_${HEAD_SHA}_r${RUN}_host"
  mkdir "$H" || exit 1
  export SIMPLER_FULL_HOST_LOG_DIR="$H"
  WRAPPER="$H/bind.py"
  cat >"$WRAPPER" <<'PYTHON'
from pathlib import Path
import runpy
import sys
from _task_interface import _set_host_log_directory

directory = str(Path(__file__).resolve().parent)
if _set_host_log_directory(directory) != directory:
    raise RuntimeError("Cannot bind the host log directory")
sys.argv.pop(0)
sys.path[0] = str(Path(sys.argv[0]).resolve().parent)
runpy.run_path(sys.argv[0], run_name="__main__")
PYTHON
  DRIVER="python '$WRAPPER'"
fi
echo "[stamp] $HEAD_SHA env $ENVS $DRIVER $CASE $TAIL" >"$LOG"
task-submit --device auto --device-num "$DEVICES" --timeout "$TIMEOUT" --max-time "$TIMEOUT" \
  --run ".claude/skills/onboard-arch-precheck/check.sh a2a3 && env $ENVS $DRIVER $CASE $TAIL -d \$TASK_DEVICE" >>"$LOG" 2>&1 || exit 1
```

Use a fresh `NAME`, revision and repetition number for each log. The stamp
records the options for an A/B comparison. TIMING controls the logger.
Each HBG variable controls its own instrumentation. When saving individual
records the wrapper keeps the per-process files available after the run.

## The two cases

| Property | dsv4 FLASH decode | qwen3-14b decode |
| -------- | ----------------- | ---------------- |
| `NAME` prefix | `dsv4` | `qwen` |
| `DEVICES` | 2 | 1 |
| entry point | standalone driver — it owns its `Worker`, so no `--case` / `--manual` / `--level` and no module runner | standalone driver with the same ownership model |
| `CASE` | `examples/a2a3/host_build_graph/deepseek_v4_flash_decode/main.py -p a2a3` | `examples/a2a3/host_build_graph/qwen3_14b_decode/main.py -p a2a3 --skip-golden` |
| parameters | child memory. Load the 42.6 GiB fixture per rank for valid inputs | device-resident buffers; the valid fixture is streamed once, and `--skip-golden` skips only torch/D2H |
| `TIMEOUT` | 3600 (cold compile is minutes) | 2400 |
| emits `torch_backend_autoload` before dispatch | yes | yes |

Both standalone drivers choose their own worker level. Qwen uses L2 and
dsv4 uses one L3 worker with two chip ranks.

## Driver modes

| Desired output | Optional settings before the recipe | How to read it |
| -------------- | ----------------------------------- | -------------- |
| Host timeline | Neither HBG switch needed | `python -m simpler_setup.tools.host_trace "$LOG" -o "$LOG.json"` |
| Multi-round stage statistics | `export SIMPLER_HBG_BIND_BREAKDOWN_ENABLE=1` | `python -m simpler_setup.tools.hbg.bind_phases "$LOG"` |
| Individual events | `export SIMPLER_HBG_HOST_PHASE_RECORDS_ENABLE=1` | Validate the files and export with the command below |

Use both variables if you need counters alongside individual events. In that
case the breakdown spans are in the combined log. Set
`SIMPLER_DEVICE_STRACE_ENABLE=1` independently for device timing.

For these two drivers, multiple rounds disable artifact collection. The
individual-event example uses one round with `--enable-pmu 2` so that the
driver supplies `CallConfig.output_prefix`. Other drivers can set the prefix
directly. The HBG collector itself does not require PMU.

For individual events, check each expected file in the fresh case directory.
Qwen writes directly under the case directory. Each dsv4 rank writes its
first capture under its own `d0`. Match every pass to its host `chip.run.bind`
span before rendering. Malformed input lines can leave the export incomplete.

```bash
case "${NAME%%_*}" in
  qwen) label=Qwen314BDecode; files=(host_phase_records.jsonl) ;;
  dsv4) label=DeepseekV4FlashDecode; files=(rank{0,1}/d0/host_phase_records.jsonl) ;;
  *) echo "Expected qwen or dsv4"; exit 1 ;;
esac
mapfile -t cases < <(find outputs -maxdepth 1 -type d -name "${label}_host_build_graph_*" -newer "$MARK")
[[ ${#cases[@]} == 1 ]] || { echo "Expected one fresh $label directory"; exit 1; }
D="${cases[0]}"
records=()
for file in "${files[@]}"; do
  [[ -s "$D/$file" && "$D/$file" -nt "$MARK" ]] || { echo "Missing or stale $D/$file"; exit 1; }
  records+=(--host-phase-records "$D/$file")
done
cat "$LOG" "$H"/host.*.log > "$D/bind_timeline.log" || exit 1
python - "$D" "${files[@]}" <<'PYTHON' || exit 1
import json
import sys
from pathlib import Path
from simpler_setup.tools.strace_timing import host_record_spans, parse_spans

root = Path(sys.argv[1])
with (root / "bind_timeline.log").open(errors="replace") as log:
    spans = list(parse_spans(log))
for file in sys.argv[2:]:
    with (root / file).open() as source:
        for line in source:
            entry = json.loads(line)
            key = entry["pid"], entry["inv"]
            records = entry["records"]
            if entry["dropped"] or not isinstance(records, list) or not records:
                raise SystemExit(f"{file} incomplete phase records for (pid, inv)={key}")
            rendered, missing, in_log = host_record_spans(spans, [entry])
            if missing:
                raise SystemExit(f"{file} missing host chip.run.bind for (pid, inv)={key}")
            if len(rendered) + in_log != len(records):
                raise SystemExit(f"{file} invalid phase records for (pid, inv)={key}")
PYTHON
python -m simpler_setup.tools.host_trace "$D/bind_timeline.log" \
  "${records[@]}" \
  -o "$D/host_swimlane.json"                          # load in ui.perfetto.dev
```

## Analyze a bind

Compare the first and later runs on each rank. Start with `chip.run.bind`
(Native Prepare) and keep concurrent recorder threads separate. Attribute
`image_stage` to Publish Image even though its STRACE name starts with
`chip.run.bind`. Repeated `host-orch` counts and totals describe a whole
pass. Use individual records to find long calls on the critical path.

With breakdown logs, use
`python -m simpler_setup.tools.phase_time_split LOG --phase host_orch`
for CPU and off-CPU attribution and
`python -m simpler_setup.tools.hbg.bind_phases LOG` for multi-round summaries.

## Before reporting a number

- For a breakdown-only run, check that `grep -c 'name=chip.run.bind\.' "$LOG"` is
  positive and the table shows a `[stamp]` line. For individual records, verify that
  the checks passed for every rank.
- Quote the stamp with the number. A number without the command and commit that
  produced it cannot be compared to anything.
- Before an A/B, check the recording sites at both commits as required by
  **Comparing two branches** in the doc. Identical segment names do not guarantee
  identical coverage: #2353 makes `graph_upload` copy-only and leaves Graph
  preparation outside the reported three-segment subtotal. Do not report that
  subtotal as the complete control plane or infer a speedup across this boundary.
  Current `image_stage` measures host snapshotting in `chip.run.publish_image`.
  Historical `arena_h2d` measured synchronous copying. Compare only matching
  scopes and measure device transfers separately.
- Follow the remaining comparison rules in that section, including interleaving
  the arms and taking minima of per-bind sums.

For on-device latency instead, use [`benchmark`](../../benchmark/SKILL.md) or
[`perf-example-device`](../../perf-example-device/SKILL.md).
