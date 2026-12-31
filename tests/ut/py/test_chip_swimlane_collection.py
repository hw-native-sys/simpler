# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check standalone imports and joint collection of the TMR swimlane suites."""

import os
import runpy
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[3]
_SUITES = {arch: f"tests/st/{arch}/tensormap_and_ringbuffer/dfx/chip_swimlane" for arch in ("a2a3", "a5")}


@pytest.mark.parametrize("arch", _SUITES)
@pytest.mark.parametrize("script", ["test_chip_swimlane.py", "test_chip_swimlane_mixed.py"])
def test_swimlane_script_loads_without_a_parent_package(arch, script):
    runpy.run_path(str(_ROOT / _SUITES[arch] / script))


@pytest.mark.parametrize(
    ("platform", "specific_case"),
    [("a2a3", "TestDeviceOrchestrationClockCapture"), ("a5", "TestChipSwimlaneManyAdds")],
)
def test_joint_collection_selects_only_target_swimlane_suite(platform, specific_case, tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            *(_ROOT / suite for suite in _SUITES.values()),
            "--collect-only",
            "-q",
            "--platform",
            platform,
            "--manual",
            "include",
        ],
        # python -m adds its working directory to sys.path. The pytest console script need not see the checkout.
        cwd=tmp_path,
        env={**os.environ, "PYTEST_ADDOPTS": ""},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    counts = Counter(line for line in result.stdout.splitlines() if line.startswith("tests/st/") and "::" in line)
    duplicates = {node: count for node, count in counts.items() if count > 1}
    assert not duplicates, f"Duplicate swimlane cases: {duplicates}"
    nodes = counts.keys()
    suite = _SUITES[platform]
    required = {
        f"{suite}/test_chip_swimlane.py::TestChipSwimlane::test_run",
        f"{suite}/test_chip_swimlane.py::{specific_case}::test_run",
        f"{suite}/test_chip_swimlane_mixed.py::TestChipSwimlaneMixed::test_run",
        f"{suite}/test_sync_start_drain_phases.py::TestSyncStartDrainPhases::test_run",
        f"{suite}/test_sync_start_early_local_owner.py::TestSyncStartEarlyLocalOwner::test_run",
    }
    assert required <= nodes, f"Missing swimlane cases: {sorted(required - nodes)}"
    assert all(node.startswith(f"{suite}/") for node in nodes), nodes
