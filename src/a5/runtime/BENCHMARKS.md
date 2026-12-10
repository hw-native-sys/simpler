# A5 Calendar and optimized AICPU benchmarks

The historical 950PR results at Checkpoint A (`9f5e4f277`) used CANN 9.3.0-beta.1 and the checkout's pinned PTO-ISA.
All four configurations passed output checks. Times are medians in
milliseconds over rounds 6 through 25. The DSpark measurements use the larger
of the two rank durations for each metric in each round.

| Workload | Calendar device | Calendar host | Optimized AICPU device | Optimized AICPU host |
| -------- | --------------: | ------------: | ---------------------: | -------------------: |
| DeepSeek V4.1 Flash DSpark K5 | 30.68 | 318.55 | 40.30 | 579.21 |
| Qwen3-14B decode | 33.45 | 39.71 | 36.71 | 37.26 |

Device wall is `chip.run.runner_run.device_wall`. Host wall is the root
`chip.run` interval, which includes device execution and the host work for
that rank's invocation. DSpark used physical cards 2 and 3 in one UB group.
Qwen used physical card 1. The 950DT two-card all-reduce preflight failed at
HCCL rank discovery, so the study has no 950DT DSpark timing.

## Build and prepare

From the repository root, activate the Python environment and the CANN SDK
used by the queue workers. Install the bindings for this revision and build
both onboard runtimes. Use the same SDK and PTO-ISA pin for both arms.

```bash
SKBUILD_BUILD_TARGETS=_task_interface python -m pip install -e '.[test]'
python simpler_setup/build_runtimes.py --platforms a5 --runtime host_build_graph
python simpler_setup/build_runtimes.py --platforms a5 --runtime host_build_graph_aicpu
mkdir -p outputs/hbg-950pr
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
dspark=tests/st/a5/host_build_graph/deepseek_v41_full_model
qwen=examples/a5/host_build_graph/qwen3_14b_decode/main.py
for runtime in host_build_graph host_build_graph_aicpu; do
    python "$dspark/main.py" prepare --runtime "$runtime"
    python "$dspark/main.py" verify --runtime "$runtime"
    python "$qwen" -p a5 --compile-only --runtime "$runtime"
done
```

## Run and report

Use the same healthy cards for both runtimes and run each arm serially.
Choose a fresh output directory if repeating the run. The DSpark test checks
all 25 rounds against the full fixture. For Qwen, check a complete decode
before timing repeated requests with the staged fixture.

```bash
for runtime in host_build_graph host_build_graph_aicpu; do
    export DSV41_REPORT_DIR="$PWD/outputs/hbg-950pr/dspark-$runtime"
    task-submit --device 2,3 --max-time 2400 --env DSV41_REPORT_DIR --run \
        "bash .claude/skills/onboard-arch-precheck/check.sh a5 && \
         python -m pytest '$dspark' --platform a5 --runtime '$runtime' \
          --manual only --device \"\$TASK_DEVICE\" --rounds 25 --max-parallel 1 -p no:xdist -sv"
    python "$dspark/main.py" report --runtime "$runtime" --report-dir "$DSV41_REPORT_DIR"

    task-submit --device 1 --max-time 1800 --run \
        "bash .claude/skills/onboard-arch-precheck/check.sh a5 && \
         python '$qwen' -p a5 -d \"\$TASK_DEVICE\" --runtime '$runtime' --rounds 1 \
          >'outputs/hbg-950pr/qwen-$runtime-check.log' 2>&1"
    task-submit --device 1 --max-time 1800 --run \
        "bash .claude/skills/onboard-arch-precheck/check.sh a5 && \
         SIMPLER_DEVICE_STRACE_ENABLE=1 python '$qwen' -p a5 -d \"\$TASK_DEVICE\" \
          --runtime '$runtime' --rounds 25 --skip-golden --log-level timing \
          >'outputs/hbg-950pr/qwen-$runtime.log' 2>&1"
done
```

Check the DSpark `k5/run.json` receipt and the Qwen golden log before
reporting timings. DSpark writes `k5/timing.json` with samples by rank and
the slower rank per round. For Qwen, read root `chip.run` invocations with a
device wall span. This extraction computes the two medians for each workload.

```bash
python - <<'PY'
import json
from pathlib import Path
from statistics import median

from simpler_setup.tools.strace_timing import group_invocations, invocation_spans, parse_spans

base = Path("outputs/hbg-950pr")
for runtime in ("host_build_graph", "host_build_graph_aicpu"):
    directory = base / f"dspark-{runtime}" / "k5"
    receipt = json.loads((directory / "run.json").read_text())
    assert receipt["passed"] and receipt["full_accuracy"] and receipt["rounds"] == 25
    timing = json.loads((directory / "timing.json").read_text())
    device, host = [
        median(timing[key]["slowest_rank_each_round"][5:]) / 1000
        for key in ("device_wall_us", "host_wall_us")
    ]
    print(f"DSpark {runtime}  device {device:.2f} ms  host {host:.2f} ms")

    assert "[qwen] PASSED" in (base / f"qwen-{runtime}-check.log").read_text()
    with (base / f"qwen-{runtime}.log").open() as stream:
        runs = group_invocations(invocation_spans(parse_spans(stream)))
    samples = []
    for run in runs:
        root = run.root()
        device_span = run.by_name().get("chip.run.runner_run.device_wall")
        if root is not None and root.name == "chip.run" and device_span is not None:
            samples.append((run.inv, device_span.dur, root.dur))
    assert len(samples) == 25
    _, device_ns, host_ns = zip(*sorted(samples)[5:])
    print(f"Qwen   {runtime}  device {median(device_ns)/1e6:.2f} ms  host {median(host_ns)/1e6:.2f} ms")
PY
```

## DSpark prelaunch rendezvous

Use the [benchmark launcher](../../../tools/benchmarks/dspark_rendezvous/README.md)
for a separate stock and rendezvous comparison. The launcher loads the
rendezvous hook only for its synchronized benchmark arms.
