# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prepare A5 hardware UT inputs in a fresh run directory before reserving devices."""

import ctypes
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from examples.a5.tensormap_and_ringbuffer.host_ddr_gather import run, run_mx, run_write
from simpler_setup.scene_test import _temporary_env
from tests.st.common.kernel_eager_state.test_stateful_calls import _compile as compile_eager_state
from tests.ut.py.hardware import test_host_ddr_onboard as host_ddr
from tests.ut.py.hardware import test_kernel_mode_c_api as kernel_api
from tests.ut.py.hardware import test_kernel_stream_error as stream_error
from tests.ut.py.hardware import test_tmr_native_capture as capture
from tests.ut.py.hardware.runtime_publication_probes import RUNTIMES
from tests.ut.py.hardware.test_kernel_caller_stream import _callable as caller_callable


def build_prepare(directory, runtime):
    (directory / "prepare.so").write_bytes(kernel_api._compile_prepare_orchestration("a5", runtime))


def build_stream(directory, runtime, origin, failure):
    dest = directory / f"{origin}-{int(failure)}"
    dest.mkdir()
    chip, hashes = stream_error._build_stream_callable("a5", runtime, origin, failure, dest)
    (dest / "callable.bin").write_bytes(ctypes.string_at(int(chip.buffer_ptr()), int(chip.buffer_size())))
    (dest / "hashes.json").write_text(json.dumps(hashes))


def build_fault_library(build, target, *args):
    # LD_PRELOAD consumers must only see libraries that linked successfully.
    temporary = target.with_suffix(".building")
    build(temporary, *args)
    temporary.replace(target)


def _run_builders(builders):
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(build) for build in builders]
        for future in futures:
            future.result()


def prepare_inputs(fixtures, callables):
    _run_builders([*fixtures, *callables])
    # Cache publication is best-effort. Reopen every callable under the device step's read-only policy.
    with _temporary_env({"SIMPLER_REQUIRE_CACHED_CALLABLES": "1"}):
        _run_builders(callables)


def main(root):
    root.mkdir()
    resident = root / "resident"
    resident.mkdir()
    fixtures = [
        partial(stream_error._compile_resident_fixture, resident),
        partial(build_fault_library, kernel_api._build_kernel_close_faults, root / "kernel_close_faults.so"),
        partial(build_fault_library, kernel_api._build_prepare_release_faults, root / "prepare_release_faults.so"),
        partial(build_fault_library, host_ddr._build_host_map_faults, root / "host_map_faults.so", os.environ),
    ]
    callables = [partial(capture._fatal_callable, "a5")]
    for runtime in RUNTIMES:
        directory = root / "a5" / runtime
        directory.mkdir(parents=True)
        fixtures.append(partial(build_prepare, directory, runtime))
        origins = ("aicore", "aicpu") if runtime == "tensormap_and_ringbuffer" else ("aicore",)
        for origin in origins:
            for failure in (False, True):
                fixtures.append(partial(build_stream, directory, runtime, origin, failure))
        callables.append(partial(caller_callable, "a5", runtime))
        callables.append(partial(compile_eager_state, "a5", runtime, host_controls=False))
        for example in (run, run_write, run_mx):
            callables.append(partial(example.build_callable, runtime))
    examples = Path("examples/a5/tensormap_and_ringbuffer/host_ddr_map")
    for name in ("run.py", "run_mx.py"):
        callables.append(partial(subprocess.run, [sys.executable, examples / name, "--prepare"], check=True))
    prepare_inputs(fixtures, callables)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
