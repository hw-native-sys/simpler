# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run affected native capture tests, including manual cases, on one CI device."""

import argparse
import json
import os
import shlex
import subprocess
import tempfile
from pathlib import Path

import pytest

from tests.st.common.kernel_capture.prepare_probes import prepare

_COMMON = "tests/st/common/kernel_capture"
_HBG = "test_hbg_capture.py"
_WINDOW = "tests/st/a5/kernel_capture/test_hbg_retained_window.py"
_DIRECT_IMAGE = "tests/st/a5/kernel_capture/test_hbg_direct_image.py"

# Each group owns the consumers of one native build, including parameterized
# cases. The HBG driver also backs the standalone Program packet check.
_TESTS = {
    "capture_capacity": ("test_capture_capacity.py",),
    "tmr_program_packet": ("test_program_packet.py",),
    "internal_streams": ("test_kernel_capture.py",),
    "hbg": (
        f"{_HBG}::test_hbg_model_replays_with_original_run",
        f"{_HBG}::test_hbg_model_with_caller_owned_run",
        "test_hbg_program_packet.py",
    ),
    "retained": (
        f"{_HBG}::test_hbg_retained_models_keep_persistent_inout",
        f"{_HBG}::test_hbg_retained_models_publish_pmu_samples",
        f"{_HBG}::test_hbg_retained_models_publish_swimlane_observations",
    ),
    "heap": (f"{_HBG}::test_hbg_retained_models_replay_fixed_heap_after_oversize_refusal",),
    "args_dump": (
        f"{_HBG}::test_hbg_args_dump_capture_exports_task_time_values",
        f"{_HBG}::test_hbg_mixed_dfx_tracks_device_executions",
    ),
}

_CAPACITY_FIXTURE = ("capture_capacity", "tmr_program_packet")
_GRAPH = ("hbg", "retained", "heap")
_DRIVER = ("hbg", "direct_image")
_SOURCES = {
    "test_capture_capacity.py": ("capture_capacity",),
    "test_kernel_capture.py": ("internal_streams",),
    "test_program_packet.py": ("tmr_program_packet",),
    "native/args.h": ("internal_streams",),
    "native/core.cpp": ("internal_streams",),
    "native/cpu.cpp": ("internal_streams",),
    "native/driver.cpp": ("internal_streams",),
    "native/capture_capacity.cpp": ("capture_capacity",),
    "native/capture_capacity_pressure.cpp": ("capture_capacity",),
    "native/capture_capacity_orchestration.cpp": ("capture_capacity",),
    "native/capture_capacity_fixture.h": _CAPACITY_FIXTURE,
    "native/capture_capacity_observer.cpp": _CAPACITY_FIXTURE,
    "native/capture_capacity_observer.h": _CAPACITY_FIXTURE,
    "_capture_capacity.py": _CAPACITY_FIXTURE,
    "native/tmr_program_packet.cpp": ("tmr_program_packet",),
    "native/tmr_program_packet_orchestration.cpp": ("tmr_program_packet",),
    "native/capture_inline_packet.h": (*_CAPACITY_FIXTURE, *_DRIVER),
    "native/capture_recovery.h": _DRIVER,
    "native/capture_submit_fault.cpp": _DRIVER,
    "native/capture_submit_fault.h": _DRIVER,
    "native/hbg_driver.cpp": _DRIVER,
    "native/hbg_orchestration.cpp": _GRAPH,
    "native/hbg_step.cpp": (*_CAPACITY_FIXTURE, *_DRIVER, "heap"),
    "native/hbg_retained_models.cpp": ("retained", "heap", "args_dump"),
    "native/hbg_inout_step.cpp": ("retained", "args_dump"),
    "native/args_dump_orchestration.cpp": ("args_dump",),
}


def select_tests(platform, changes):
    private = f"tests/st/{platform}/kernel_capture"
    dependencies = {
        **{f"{_COMMON}/{source}": groups for source, groups in _SOURCES.items()},
        f"{private}/native/capture_graph.h": _GRAPH,
        f"{private}/native/capture_recovery.cpp": _DRIVER,
        _DIRECT_IMAGE: ("direct_image",),
        f"{private}/native/direct_image_orchestration.cpp": ("direct_image",),
        f"{private}/native/indirect_step.cpp": ("direct_image",),
    }
    groups = set()
    targets = set()
    probes = set()
    for path in changes:
        if not path.startswith((f"{_COMMON}/", f"{private}/")):
            continue
        if path == _WINDOW:
            targets.add(_WINDOW)
            probes.add("retained")
        elif path == f"{_COMMON}/test_hbg_program_packet.py":
            targets.add(path)
            probes.add("hbg")
        elif path in dependencies:
            groups.update(dependencies[path])
        else:
            # Shared helpers (including test_hbg_capture.py), new sources
            # and unknown dependencies need the whole platform suite.
            return _suite(private)

    if platform == "a5" and "direct_image" in groups:
        targets.add(_DIRECT_IMAGE)
        probes.add("direct_image")
    groups.discard("direct_image")
    for group in groups:
        targets.update(f"{_COMMON}/{case}" for case in _TESTS[group])
    if platform == "a5" and "retained" in groups:
        targets.add(_WINDOW)
    if "capture_capacity" in groups:
        probes.add("capture_capacity_pressure")
    if not targets or any(not Path(t.split("::")[0]).is_file() for t in targets):
        return _suite(private)
    return sorted(targets), groups | probes


def _suite(private):
    targets = [d for d in (_COMMON, private) if Path(d).is_dir()]
    if not targets:
        raise ValueError("No native capture suite found")
    return targets, None


# The focused job selects by platform up front and includes every manual
# parameter. Only dispatched children may narrow the parent selection.
def pytest_deselected(items):
    if items and not items[0].config.getoption("--environment-parent-plan"):
        raise pytest.UsageError("Affected capture cases deselected: " + ", ".join(item.nodeid for item in items))


def pytest_collection_modifyitems(config, items):
    if config.getoption("--environment-parent-plan"):
        return
    targets = {config.invocation_params.dir / arg.partition("::")[0] for arg in config.args}
    collected = {item.path for item in items}
    missing = sorted(str(path) for path in targets - collected if path.is_file())
    if missing:
        raise pytest.UsageError("No capture cases collected for: " + ", ".join(missing))


def run(platform, changes):
    targets, probes = select_tests(platform, changes)
    session = int(os.environ["SESSION_TIMEOUT_S"])
    device_time = int(os.environ.get("DEVICE_TIMEOUT_S") or session + 600)
    client_time = int(os.environ.get("CLIENT_TIMEOUT_S") or device_time + 1500)
    with tempfile.TemporaryDirectory(prefix="capture-probes-") as directory:
        output = Path(directory).resolve()
        prepare(output, platform, selected=probes)
        command = (
            'export PATH="$PWD/.venv/bin:$PATH" LD_LIBRARY_PATH="$PWD/.venv/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; '
            f"bash .claude/skills/onboard-arch-precheck/check.sh {platform} && "
            ".venv/bin/python -m pytest -p tests.st.common.kernel_capture.run_ci "
            f"{shlex.join(targets)} --platform {platform} "
            f'--device "$TASK_DEVICE" -v --require-pto-isa --pto-session-timeout {session} '
            "--manual include --environment-receipts --junitxml outputs/default-ci/capture.xml"
        )
        subprocess.run(
            [
                "task-submit",
                "--device",
                "auto",
                "--device-num",
                "1",
                "--timeout",
                str(client_time),
                "--max-time",
                str(device_time),
                "--env",
                "SIMPLER_CAPTURE_PROBES",
                "--run",
                command,
            ],
            env={**os.environ, "SIMPLER_CAPTURE_PROBES": str(output / "inputs.json")},
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=("a2a3", "a5"), required=True)
    run(parser.parse_args().platform, json.loads(os.environ["CAPTURE_CHANGES"]))
