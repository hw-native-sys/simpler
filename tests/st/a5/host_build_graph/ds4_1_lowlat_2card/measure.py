# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Measure the manual DS4.1 low-latency two-card ST using both ranks' timing records."""

import argparse
import json
import logging
import os
import re
import shutil
import statistics
from pathlib import Path

import simpler.task_interface as ti

from simpler_setup.log_config import TIMING

from ..deepseek_v41_full_model.main import capture_stderr, timing_report, write_json
from .test_ds4_1_lowlat_2card import audit, rank_directories, replay


def capture(output, devices, rounds, level):
    """Save raw data before the per-process host log directory is removed."""
    output.mkdir(parents=True)
    config = {"rounds": rounds, "enable_chip_swimlane": level, "enable_dep_gen": level == 2}
    os.environ["SIMPLER_DEVICE_STRACE_ENABLE"] = "1"
    logging.getLogger("simpler").setLevel(TIMING)
    with capture_stderr(output / "runtime.log"):
        replay(devices, config, output)
    if level == 0:
        for path in Path(ti._HOST_LOG_SESSION_DIRECTORY).glob("host.*.log"):
            shutil.copyfile(path, output / path.name)
    write_json(output / "run.json", {"devices": devices, "invocations": rounds, "level": level})


def report(output):
    """Validate both ranks and build the report without a device allocation."""
    data = json.loads((output / "run.json").read_text())
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object in run.json")
    devices, rounds, level = data.get("devices"), data.get("invocations"), data.get("level")
    if not (
        isinstance(devices, list)
        and len(devices) == 2
        and all(type(device) is int and device >= 0 for device in devices)
        and devices[0] != devices[1]
        and type(rounds) is int
        and type(level) is int
        and ((level == 2 and rounds == 1) or (level == 0 and rounds > 1))
    ):
        raise ValueError("Invalid or incompatible run.json. Run report from the same Simpler revision as capture.")

    result = output / "results.json"
    result.unlink(missing_ok=True)
    for directory in rank_directories(output):
        (directory / "handoffs.json").unlink(missing_ok=True)
    if level == 2:
        audit(output, chip_swimlane=2, dep_gen=True)
    else:
        trace = output / "timing.log"
        with trace.open("wb") as combined:
            for path in sorted(output.glob("host.*.log")):
                with path.open("rb") as source:
                    shutil.copyfileobj(source, combined)
        timings = timing_report(trace, devices, rounds)
        for metric in ("aicore_wall_us", "device_wall_us"):
            samples = timings[metric]
            slow = samples["slowest_rank_each_round"][1:]
            data[metric] = {
                "per_rank": [values[1:] for values in samples["per_rank"]],
                "slowest_rank_each_round": slow,
                "mean_slowest_rank": statistics.mean(slow),
            }
            print(f"L0 {metric} mean of {len(slow)} rank maxima = {statistics.mean(slow):.3f} us")
    write_json(result, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    run = actions.add_parser("run", help="Capture one segment on two allocated devices")
    run.add_argument("output", type=Path, help="New directory for this segment")
    mode = run.add_mutually_exclusive_group()
    mode.add_argument("--rounds", type=int, default=10, help="L0 readings after one warmup")
    mode.add_argument("--l2", action="store_true", help="Capture one L2 invocation instead of timing L0")
    actions.add_parser("report", help="Validate and summarize a capture off device").add_argument("output", type=Path)
    args = parser.parse_args()
    if args.action == "report":
        report(args.output.resolve())
        return
    allocation = os.environ.get("TASK_DEVICE", "")
    if not re.fullmatch(r"\d+,\d+", allocation):
        parser.error("expected two devices in TASK_DEVICE")
    devices = [int(v) for v in allocation.split(",")]
    if len(set(devices)) != 2 or args.rounds < 1:
        parser.error("expected two distinct allocated devices and a positive number of readings")
    print(f"TASK_DEVICE={devices}", flush=True)
    capture(args.output.resolve(), devices, 1 if args.l2 else args.rounds + 1, 2 if args.l2 else 0)


if __name__ == "__main__":
    main()
