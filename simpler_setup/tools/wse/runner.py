# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Launch one wsesim workload with the requested collectors and publish its artifacts."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from simpler_setup.environment import PROJECT_ROOT


def capture_directory():
    """The native launcher sets this only inside the instrumented workload."""
    value = os.environ.get("SIMPLER_WSE_CAPTURE_DIR")
    return Path(value) if value else None


def case_directory(label):
    root = Path.cwd() / "outputs"
    root.mkdir(parents=True, exist_ok=True)
    safe_label = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)
    return Path(tempfile.mkdtemp(prefix=safe_label[:100] + "_", dir=root))


def _collector():
    import fcntl  # noqa: PLC0415 -- the native collector runs on Linux

    source = PROJECT_ROOT / "src/wse/platform/sim/memory_trace"
    if PROJECT_ROOT.name == "_assets":
        # Wheel assets can be shared and read-only. Keep the CMake source-specific cache per installation.
        import hashlib  # noqa: PLC0415

        install = hashlib.sha256(os.fsencode(source)).hexdigest()[:16]
        cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        build = cache / "simpler/wse-memory-client" / install
    else:
        build = PROJECT_ROOT / "build/wse-memory-client"
    build.mkdir(parents=True, exist_ok=True)
    sdk = os.environ.get("DYNAMORIO_ROOT")
    launcher = shutil.which("drrun")
    if not sdk and launcher:
        sdk = Path(launcher).resolve().parents[1]
    configure = ["cmake", "-S", str(source), "-B", str(build)]
    if sdk:
        configure.append(f"-DDynamoRIO_DIR={Path(sdk).resolve() / 'cmake'}")
    with (build / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        subprocess.run(configure, check=True)
        subprocess.run(["cmake", "--build", str(build)], check=True)
        for line in (build / "CMakeCache.txt").read_text().splitlines():
            if line.startswith("DynamoRIO_DIR:"):
                sdk = Path(line.partition("=")[2]).parent
                break
    if not sdk or not (Path(sdk) / "bin64/drrun").is_file():
        raise RuntimeError("Set DYNAMORIO_ROOT to a DynamoRIO SDK containing bin64/drrun")
    return Path(sdk) / "bin64/drrun", build / "libwse_memory_trace.so"


def run_capture(directory, command, *, memory, sync, chip_level):
    from .memory_capture import launch_capture  # noqa: PLC0415

    drrun, client = _collector()
    launch_capture(directory, command, drrun=drrun, client=client, memory=memory, sync=sync)
    from .capture_export import export_capture  # noqa: PLC0415

    export_capture(directory, memory=memory, sync=sync, chip_level=chip_level)
    print(f"WSE DFX: {directory.resolve()}", flush=True)


def round_commands(label, command, rounds):
    for index in range(1, rounds + 1):
        output = case_directory(f"{label}_round{index}" if rounds > 1 else label)
        yield output, [*command, "--rounds", "1"]


def capture_standalone_cases(module, selected, args):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--case", action="append")
    _, common = parser.parse_known_args(sys.argv[1:])
    program = [sys.executable, "-m", module.__spec__.name] if module.__spec__ else [sys.executable, module.__file__]
    failed = False
    for cls, case in selected:
        selector = f"{cls.__name__}::{case['name']}"
        command = [*program, *common, "--resource-child", "--case", selector]
        for output, child in round_commands(selector, command, args.rounds):
            try:
                run_capture(
                    output,
                    child,
                    memory=args.enable_memory_trace,
                    sync=args.enable_sync_trace,
                    chip_level=args.enable_chip_swimlane,
                )
            except Exception as exc:  # noqa: BLE001 -- keep standalone per-case failure handling
                print(f"{selector} FAILED: {exc}", file=sys.stderr, flush=True)
                print(f"WSE DFX: {output.resolve()}", flush=True)
                failed = True
                if args.exitfirst:
                    raise SystemExit(1) from None
    if failed:
        raise SystemExit(1)
