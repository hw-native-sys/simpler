# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Build the host probes using the exact flags of the onboard runtime under test."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[4]
RUNTIMES = ("tensormap_and_ringbuffer", "host_build_graph")
EXECUTION_CASES = (
    "runtime_publication_launch",
    "run_execution_streams",
    "run_caller_launch",
    "run_observer",
    "bootstrap_error",
    "runtime_timeout_configuration",
)


def _binary_name(case):
    if case == "run_observer":
        return "run_caller_launch"
    if case == "pmu_metadata":
        return "pmu_metadata.so"
    return case


def build_probe(arch, runtime, binary):
    library = _ROOT / "build/lib" / arch / "onboard" / runtime / "libhost_runtime.so"
    database = _ROOT / "build/cache" / arch / "onboard" / runtime / "host/compile_commands.json"
    if not library.is_file():
        raise FileNotFoundError(f"Build the {arch} onboard runtime first: {library}")
    entries = json.loads(database.read_text())
    entry = next(
        item for item in entries if Path(item["file"]) == _ROOT / f"src/{arch}/platform/onboard/host/device_runner.cpp"
    )
    # Match the compiler, generated headers and definitions used by the linked library.
    args = iter(entry.get("arguments") or shlex.split(entry["command"]))
    command = []
    for arg in args:
        if arg == "-o":
            next(args)
        elif arg != "-c" and arg != entry["file"]:
            command.append(arg)

    support = _ROOT / "tests/ut/py/support"
    if binary.name == "pmu_metadata.so":
        command += ["-shared", support / "pmu_metadata_probe.cpp", "-Wl,-z,defs"]
    else:
        if binary.name == "run_caller_launch":
            if arch == "a5":
                # The probe supplies a strong observer for the backend's weak scheduler export.
                command.append(entry["file"])
            command += [_ROOT / "src/common/log/host_log.cpp", _ROOT / "src/common/log/unified_log_host.cpp"]
        command += ["-UNDEBUG", support / f"{binary.name}_probe.cpp", f"-I{_ROOT / 'tests/ut/cpp'}"]

    command += [library, f"-Wl,-rpath,{library.parent}"]
    if binary.name != "pmu_metadata.so":
        cann = Path(os.environ["ASCEND_HOME_PATH"])
        for directory in (cann / "lib64", cann / "runtime/lib64"):
            command += [f"-L{directory}", f"-Wl,-rpath,{directory}"]
        command += ["-lruntime", "-lascendcl", "-pthread"]
    temporary = binary.with_name(binary.name + ".building")
    command += ["-ldl", "-o", temporary]
    build = subprocess.run(
        command,
        cwd=entry["directory"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=120,
        check=False,
    )
    if build.returncode:
        raise RuntimeError(f"Failed to build {arch}/{runtime}/{binary.name}:\n{build.stdout}")
    temporary.replace(binary)


def probe_for_test(arch, runtime, case, tmp_path):
    name = _binary_name(case)
    invocation = tmp_path / name
    if "SIMPLER_UT_PROBE_DIR" in os.environ:
        binary = Path(os.environ["SIMPLER_UT_PROBE_DIR"]) / arch / runtime / name
        if not binary.is_file():
            raise FileNotFoundError(f"Missing prebuilt probe: {binary}")
        # The clock-export probe writes beside argv[0]. Keep its outputs per case.
        invocation.symlink_to(binary.resolve())
    else:
        build_probe(arch, runtime, invocation)
    return invocation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=("a5", "a2a3"))
    parser.add_argument("output", type=Path, help="fresh directory for this build")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    names = sorted({_binary_name(case) for case in (*EXECUTION_CASES, "pmu_metadata")})
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        builds = []
        for runtime in RUNTIMES:
            destination = args.output.resolve() / args.arch / runtime
            destination.mkdir(parents=True)
            for name in names:
                builds.append(pool.submit(build_probe, args.arch, runtime, destination / name))
        for build in builds:
            build.result()


if __name__ == "__main__":
    main()
