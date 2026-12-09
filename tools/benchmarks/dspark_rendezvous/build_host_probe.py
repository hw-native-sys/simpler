# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compile the instrumented host entry point and relink existing runtime objects."""

import argparse
import hashlib
import json
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

RUNTIMES = ("host_build_graph", "host_build_graph_aicpu")


def add_rendezvous(source):
    registration = """
// Callback installed by the DSpark benchmark before the rank starts.
static int (*dspark_benchmark_rendezvous)(uint64_t) = nullptr;
__attribute__((visibility("default")))
void dspark_benchmark_set_rendezvous(int (*callback)(uint64_t)) {
    dspark_benchmark_rendezvous = callback;
}

"""
    entry = "int simpler_launch_run(DeviceContextHandle ctx, RuntimeHandle runtime) {"
    before_launch = "    return launch_prepared_run(state, nullptr);\n}"
    if source.count(entry) != 1 or source.count(before_launch) != 1:
        raise ValueError("Could not locate the HBG host launch entry point")
    source = source.replace(entry, registration + entry, 1)
    return source.replace(
        before_launch,
        """    if (dspark_benchmark_rendezvous && dspark_benchmark_rendezvous(state->descriptor.run_epoch) != 0) {
        state->launch_not_started_proven = true;
        return PTO_RUNTIME_ERR_INTERNAL;
    }
"""
        + before_launch,
        1,
    )


def build(runtime, *, repo, probe, original_source, patched):
    cache = repo / "build/cache/a5/onboard" / runtime / "host"
    link_file = cache / "CMakeFiles/host_runtime.dir/link.txt"
    if not link_file.is_file():
        raise FileNotFoundError(f"Build {runtime} for A5 with the CMake Unix Makefiles generator first: {link_file}")
    entries = json.loads((cache / "compile_commands.json").read_text())
    entry = next(e for e in entries if Path(e["file"]).resolve() == original_source)
    directory = probe / runtime
    directory.mkdir(exist_ok=True)
    replacement = directory / "c_api_shared.o"
    library = directory / "libhost_runtime.so"
    temporary_library = directory / "libhost_runtime.so.new"
    compile_command = shlex.split(entry["command"])
    object_index = compile_command.index("-o") + 1
    original_object = compile_command[object_index]
    compile_command[object_index] = str(replacement)
    compile_command[compile_command.index(str(original_source))] = str(patched)
    compile_command += ["-iquote", str(original_source.parent)]
    subprocess.run(compile_command, cwd=entry["directory"], check=True)
    command = shlex.split(link_file.read_text())
    command[command.index(original_object)] = str(replacement)
    command[command.index("-o") + 1] = str(temporary_library)
    subprocess.run(command, cwd=cache, check=True)
    temporary_library.replace(library)
    print(runtime, hashlib.sha256(library.read_bytes()).hexdigest(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, help="Prepared Simpler checkout (default: this checkout).")
    parser.add_argument("--runtime", choices=RUNTIMES, action="append", help="Build a selected runtime (repeatable).")
    args = parser.parse_args()
    repo = args.checkout.resolve() if args.checkout is not None else Path(__file__).resolve().parents[3]
    runtimes = tuple(dict.fromkeys(args.runtime or (RUNTIMES[0],)))
    probe = repo / "build" / "dspark-rendezvous"
    original_source = (repo / "src/common/platform/onboard/host/c_api_shared.cpp").resolve()
    source = add_rendezvous(original_source.read_text())
    probe.mkdir(parents=True, exist_ok=True)
    patched = probe / "c_api_shared-dspark.cpp"
    patched.write_text(source)
    build_runtime = partial(build, repo=repo, probe=probe, original_source=original_source, patched=patched)
    with ThreadPoolExecutor(max_workers=len(runtimes)) as pool:
        for _ in pool.map(build_runtime, runtimes):
            pass


if __name__ == "__main__":
    main()
