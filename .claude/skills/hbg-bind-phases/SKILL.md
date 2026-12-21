---
name: hbg-bind-phases
description: Measure host_build_graph's `bind` phases — the host-side stage between "caller data in place" and "device can start" (orchestration, Graph image packing, image staging), also called the bind path or control plane — on the dsv4 and qwen decode cases, and compare two branches. Use when the user asks how long bind or the control plane takes, whether a change moved host_orch / graph_pack / image_stage / historical arena_h2d, or to A/B a host-side change. The standalone drivers execute the model. Report host bind separately from device latency.
---

# Measuring the `host_build_graph` bind phases

What the phases are, why each switch is there, and the reference numbers:
[`docs/dfx/hbg-bind-phases.md`](../../../docs/dfx/hbg-bind-phases.md).
Read it before interpreting any number. This file is the invocation.

The standalone Program drivers submit the model kernel. The parser reports
host bind and image staging. To skip the model kernel, follow the native
prepare-only procedure in the guide. Cold preparation on A5 can still launch
an internal AICPU topology probe.

## The recipe

Set `NAME`, `RUN`, `DEVICES`, `TIMEOUT` and `CASE` from the tables below.
The example runs Qwen in numbers mode. The suffix selects the measurement flags.
`pip install --no-build-isolation -e .` first, and again after every `HEAD` move.

```bash
HEAD_SHA=$(git rev-parse --short HEAD)
NAME=qwen_numbers
RUN=1                                   # increment for each repetition
LOG="outputs/bind_${NAME}_${HEAD_SHA}_r${RUN}.log"; mkdir -p outputs
[ -e "$LOG" ] && { echo "refusing to overwrite $LOG — bump RUN"; exit 1; }
MARK="$LOG.start"; touch "$MARK"

DEVICES=1
TIMEOUT=2400
ENVS="SIMPLER_HBG_BIND_BREAKDOWN_ENABLE=1 \
TORCH_DEVICE_BACKEND_AUTOLOAD=0"
CASE="examples/a2a3/host_build_graph/qwen3_14b_decode/main.py -p a2a3 --skip-golden"
TAIL="--rounds 6 --log-level timing"

DRIVER=python
if [[ "$NAME" == *_timeline ]]; then
  ENVS+=" SIMPLER_HBG_HOST_PHASE_RECORDS_ENABLE=1"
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
if [[ "$NAME" == *_numbers ]]; then grep -c 'name=chip.run.bind\.' "$LOG"; fi
```

`env` prefixes the assignments so they survive coming from a variable, and the
`[stamp]` line is the same string that runs — which is what makes two logs
comparable. Never hand-edit one arm's command without the other's.

**`$LOG` is opened with a truncating `>`, so its name has to separate every run
this skill tells you to make.** `NAME` separates the two cases and the two modes,
`HEAD_SHA` the two arms of a comparison, and `RUN` the repetitions — the
comparison protocol runs each arm more than once, so `base, measure, base,
measure` is two runs per commit that agree on case, mode and sha. The guard turns
a forgotten `RUN` into a refusal; without all three fields a later run silently
destroys an earlier log, and its own output looks entirely normal.

**`--log-level timing` pins a condition rather than enabling anything.**
`python/simpler/_log.py` puts the `simpler` logger at TIMING on import and
`Worker` snapshots that one logger for the host log and for every forked chip
child, so the segment spans are already on without it. What passing it
buys is the `[stamp]` line: the level is the one measurement condition with no
record of its own in the log — unlike `torch_backend_autoload` — so a run that
omits the flag leaves it implicit in whatever that commit's default happens to
be. Two arms of a cross-commit A/B can then run at different levels with neither
stamp showing it.

In timeline mode the wrapper binds `$H` before starting the driver. This
keeps each process's `host.<pid>.log` available after the driver exits.
The timeline command combines these files with the original command log.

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
dsv4 uses one L3 worker with two chip ranks. In numbers mode the spans go to `$LOG`.
Timeline mode writes the host spans to `$H/host.<pid>.log`.

## The two modes

| Field | numbers | timeline |
| ----- | ------- | -------- |
| `NAME` suffix | `_numbers` | `_timeline` |
| `ENVS` delta | none | `+ SIMPLER_HBG_HOST_PHASE_RECORDS_ENABLE=1` |
| `TAIL` | `--rounds 6 --log-level timing` | `--rounds 1 --enable-pmu 2 --log-level timing` |
| finish with | the parser, below | `strace_timing`, below |

`--rounds > 1` disables diagnostics. For a one-round timeline, both drivers
accept `--enable-pmu 2` and set `CallConfig.output_prefix` for the phase records.
The dsv4 driver has no `--enable-chip-swimlane` option.

For numbers mode, parse the command log.

```bash
python -m simpler_setup.tools.hbg.bind_phases "$LOG"
```

For timeline mode, check each expected file in the same fresh case directory.
Qwen writes directly under the case directory. Each dsv4 rank writes its
first capture under its own `d0`. Match every pass to its host `chip.run.bind`
span before rendering. The renderer can skip unmatched passes and still succeed.

```bash
case "$NAME" in
  qwen_timeline) label=Qwen314BDecode; files=(host_phase_records.jsonl) ;;
  dsv4_timeline) label=DeepseekV4FlashDecode; files=(rank{0,1}/d0/host_phase_records.jsonl) ;;
  *) echo "Expected a timeline run"; exit 1 ;;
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
python -m simpler_setup.tools.strace_timing "$D/bind_timeline.log" \
  "${records[@]}" \
  --swimlane "$D/host_swimlane.json"                          # load in ui.perfetto.dev
```

## Before reporting a number

- In numbers mode, check that `grep -c 'name=chip.run.bind\.' "$LOG"` is
  positive and the table shows a `[stamp]` line. In timeline mode, verify that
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

For on-device latency instead, use [`benchmark`](../benchmark/SKILL.md) or
[`perf-example-device`](../perf-example-device/SKILL.md).
