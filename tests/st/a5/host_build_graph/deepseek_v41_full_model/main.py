# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prepare, replay and profile the two-card A5 HBG DSpark K5 test."""

import argparse
import json
import os
import statistics
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import mkdtemp

from simpler_setup.compile_pool import compile_worker_budget
from simpler_setup.runtime_builder import RuntimeBuilder
from simpler_setup.tools._core_swimlane_convert import read_capture_metadata
from simpler_setup.tools.strace_timing import group_invocations, invocation_spans, parse_spans

if __package__:
    from .fixture import RANKS, Fixture
    from .native import AICPU_RUNTIME, CASE_DIR, KERNEL_CONFIG, PROGRAM, RUNTIME, compile_program
else:
    from fixture import RANKS, Fixture
    from native import AICPU_RUNTIME, CASE_DIR, KERNEL_CONFIG, PROGRAM, RUNTIME, compile_program

REPO = CASE_DIR.parents[4]
DEVICE_WALL = "chip.run.runner_run.device_wall"
AICORE_WALL = "chip.run.runner_run.aicore_wall"
CORE_SWIMLANE_ARTIFACT = "core_swimlane/raw/run_*/core_swimlane.bin"


def write_json(path, value):
    staged = path.with_name(f".{path.name}.{os.getpid()}")
    staged.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    staged.replace(path)


def identity(case, runtime=RUNTIME):
    from _task_interface import __build_commit__  # noqa: PLC0415

    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    if __build_commit__ != head:
        raise ValueError("Build Simpler from this checkout before running the model case")
    return {"case": case, "simpler": head, "runtime": runtime}


def ready_path(runtime=RUNTIME):
    directory = "dsv41-hbg" if runtime == RUNTIME else "dsv41-hbg-aicpu"
    return Path(os.environ.get("DSV41_READY_DIR", REPO / "build" / directory)) / "st-ready.json"


@contextmanager
def capture_stderr(path):
    sys.stderr.flush()
    saved = os.dup(2)
    try:
        with path.open("w") as output:
            os.dup2(output.fileno(), 2)
            yield
    finally:
        sys.stderr.flush()
        os.dup2(saved, 2)
        os.close(saved)


def _capture_file(root, rank, filename):
    paths = list((root / f"rank{rank}").rglob(filename))
    if len(paths) != 1:
        raise ValueError(f"Expected one {filename} in {root}/rank{rank}")
    return paths[0]


def timing_report(path, devices, rounds):
    samples = {device: [] for device in devices}
    with path.open() as source:
        invocations = group_invocations(invocation_spans(parse_spans(source)))
    for invocation in invocations:
        root = invocation.root()
        if root is None or root.name != "chip.run":
            continue
        spans = invocation.by_name()
        device = spans.get(DEVICE_WALL)
        if device is None:
            continue
        attributes = dict(field.split("=", 1) for field in device.attrs.split())
        device_id = int(attributes["dev_id"])
        aicore = spans.get(AICORE_WALL)
        if device_id not in samples:
            raise ValueError(f"Invalid timing spans for worker {invocation.pid}, invocation {invocation.inv}")
        aicore_us = aicore.dur / 1e3 if aicore is not None else None
        samples[device_id].append((invocation.inv, (root.dur / 1e3, device.dur / 1e3, aicore_us)))
    for device_id, values in samples.items():
        if len(values) != rounds or len({index for index, _ in values}) != rounds:
            raise ValueError(f"Expected {rounds} complete timed dispatches on device {device_id}")

    report = {}
    for index, metric in enumerate(("host_wall_us", "device_wall_us", "aicore_wall_us")):
        per_rank = [[values[index] for _, values in sorted(samples[device_id])] for device_id in devices]
        if metric == "aicore_wall_us":
            present = sum(sample is not None for rank in per_rank for sample in rank)
            if present == 0:
                continue
            if present != len(devices) * rounds:
                raise ValueError("AICore timing spans are present for only some dispatches")
        slowest = [max(values) for values in zip(*per_rank, strict=True)]
        report[metric] = {
            "per_rank": per_rank,
            "slowest_rank_each_round": slowest,
            "median_slowest_rank": statistics.median(slowest),
        }
    return report


def _core_swimlane_capture_report(output, rank):
    path = _capture_file(output / "timing", rank, CORE_SWIMLANE_ARTIFACT)
    capture = read_capture_metadata(path)
    if not capture["capture_complete"] or not capture["raw_transport_complete"]:
        failed = [core["physical_core_id"] for core in capture["cores"] if not core["capture_complete"]]
        raise ValueError(
            f"Rank {rank}: incomplete Core Swimlane capture in {path}, "
            f"transport_complete={capture['raw_transport_complete']}, incomplete_cores={failed}"
        )

    sizes = [core["raw_bytes"] for core in capture["cores"]]
    if not any(sizes):
        raise ValueError(f"Rank {rank}: empty Core Swimlane capture in {path}")
    return {
        "capture": str(path.relative_to(output)),
        "capture_complete": True,
        "raw_bytes": sum(sizes),
        "peak_core_bytes": max(sizes),
    }


def trace_report(output, count, *, overhead, expect_core_swimlane=False):
    graph = output / "graph"
    timing = output / "timing"
    has_deps = any(graph.glob("rank*/**/deps.json"))
    has_records = any(timing.glob("rank*/**/chip_swimlane_records.json"))
    has_core_swimlane = expect_core_swimlane or any(timing.glob(f"rank*/**/{CORE_SWIMLANE_ARTIFACT}"))
    if not (has_deps or has_records or has_core_swimlane):
        raise ValueError(f"No dependency graph, Chip Swimlane or Core Swimlane captures under {output}")
    if overhead and not (has_deps and has_records):
        raise ValueError("Swimlane overhead needs both dependency and chip timing captures")

    if has_deps and has_records:
        sys.path.insert(0, str(REPO / ".claude/skills/dsv41-scheduler-benchmark/scripts"))
        from dspark_benchmark import worker_span_us  # noqa: PLC0415

    if has_deps or has_records:
        config = json.loads(KERNEL_CONFIG.read_text())
        names = output / "kernel_names.json"
        write_json(
            names,
            {
                "callable_id_to_name": {kernel["func_id"]: Path(kernel["source"]).stem for kernel in config["incores"]},
                "orchestrator_name": Path(config["orchestration"]["source"]).stem,
            },
        )
    result = {}
    for rank in range(count):
        deps = _capture_file(graph, rank, "deps.json") if has_deps else None
        records = _capture_file(timing, rank, "chip_swimlane_records.json") if has_records else None
        directory = output / f"rank{rank}"
        directory.mkdir(exist_ok=True)
        rank_report = {}
        if has_core_swimlane:
            rank_report["core_swimlane"] = _core_swimlane_capture_report(output, rank)
        if deps is not None:
            dependency_report = directory / "deps_viewer.txt"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "simpler_setup.tools.deps_viewer",
                    str(deps),
                    "--output",
                    str(dependency_report),
                    "--func-names",
                    str(names),
                ],
                check=True,
            )
            rank_report["dependencies"] = str(deps.relative_to(output))
            rank_report["dependency_report"] = str(dependency_report.relative_to(output))
        if records is not None:
            if deps is not None:
                rank_report["device_span_us"] = worker_span_us(
                    json.loads(records.read_text()), json.loads(deps.read_text())
                )
            perfetto = directory / ("merged_swimlane.json" if deps is not None else "swimlane.json")
            stats = directory / "conversion.log"
            with stats.open("w") as log:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "simpler_setup.tools.swimlane_converter",
                        str(records),
                        "--output",
                        str(perfetto),
                        "--func-names",
                        str(names),
                        *(["--deps-json", str(deps)] if deps is not None else []),
                        *(["--overhead"] if overhead else []),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            rank_report.update(
                records=str(records.relative_to(output)),
                perfetto=str(perfetto.relative_to(output)),
                statistics=str(stats.relative_to(output)),
            )
        result[f"rank{rank}"] = rank_report
    return result


def run(worker, handle, host_slots, output, *, rounds, diagnostics, full_accuracy, core_swimlane_ring_size_mib=0):
    if rounds < 1:
        raise ValueError("--rounds must be positive")
    if diagnostics.scope_stats:
        raise ValueError("--enable-scope-stats is only available for tensormap_and_ringbuffer")
    capture_graph = diagnostics.dep_gen or diagnostics.swimlane_overhead
    capture_device = diagnostics.chip_swimlane or diagnostics.dump_args or diagnostics.pmu or diagnostics.core_swimlane
    capture_dir = Path(mkdtemp(prefix="trace-", dir=output)) if capture_graph or capture_device else None

    fixture = Fixture(worker, CASE_DIR)
    fixture.stage_resident(worker)
    configs = []
    if capture_graph:
        configs.append(fixture.config(output_prefix=capture_dir / "graph", graph=True))
    if capture_device:
        configs.append(
            fixture.config(
                output_prefix=capture_dir / "timing",
                trace_level=diagnostics.chip_swimlane,
                dump_args=diagnostics.dump_args,
                pmu=diagnostics.pmu,
                core_swimlane=diagnostics.core_swimlane,
                core_swimlane_ring_size_mib=core_swimlane_ring_size_mib,
            )
        )

    def dispatch(orch, _args, config):
        fixture.dispatch(orch, config, handle, host_slots)

    for config in configs or [fixture.config()]:
        for _ in range(rounds):
            fixture.restore()
            worker.run(dispatch, config=config)
            fixture.validate(full_accuracy=full_accuracy)

    report = {"passed": True, "rounds": rounds, "full_accuracy": full_accuracy}
    if capture_dir is not None:
        if diagnostics.core_swimlane:
            if worker._config.get("collect_across_runs"):
                worker.flush_diagnostics()
            for rank in range(RANKS):
                _core_swimlane_capture_report(capture_dir, rank)
        report["core_swimlane"] = diagnostics.core_swimlane
        report["trace"] = str(capture_dir.relative_to(output))
        report["swimlane_overhead"] = diagnostics.swimlane_overhead
    return report


def main():
    case = json.loads((CASE_DIR / "case.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "verify", "report"))
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--runtime", default=RUNTIME, choices=(RUNTIME, AICPU_RUNTIME))
    parsed = parser.parse_args()
    if parsed.mode == "report":
        if parsed.report_dir is None:
            parser.error("report requires --report-dir")
        output = parsed.report_dir.resolve() / PROGRAM
        capture = json.loads((output / "run.json").read_text())
        if capture["rounds"] > 1:
            report = timing_report(output / "strace.log", capture["devices"], capture["rounds"])
            write_json(output / "timing.json", report)
            return
        if "trace" not in capture:
            parser.error("report requires multi-round timing, a dependency graph, Chip Swimlane or Core Swimlane")
        trace_dir = output / capture["trace"]
        report = trace_report(
            trace_dir,
            len(capture["devices"]),
            overhead=capture["swimlane_overhead"],
            expect_core_swimlane=capture.get("core_swimlane", False),
        )
        write_json(trace_dir / "trace.json", report)
        return

    provenance = identity(case, parsed.runtime)
    ready = ready_path(parsed.runtime)
    ready.unlink(missing_ok=True)
    RuntimeBuilder(platform="a5").get_binaries(parsed.runtime)
    verify = parsed.mode == "verify"
    with compile_worker_budget(32):
        compile_program(cache_only=verify, runtime=parsed.runtime)
        print(f"{PROGRAM}: {'verified' if verify else 'prepared'} A5 HBG callable", flush=True)
    if verify:
        ready.parent.mkdir(parents=True, exist_ok=True)
        write_json(ready, provenance)


if __name__ == "__main__":
    main()
