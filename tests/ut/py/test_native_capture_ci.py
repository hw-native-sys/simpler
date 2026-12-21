# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise native capture routing without reserving a device."""

import json
from pathlib import Path

import pytest
from test_test_environments import _run_pytest

from tests.st.common.kernel_capture import prepare_probes, run_ci

_COMMON = "tests/st/common/kernel_capture"
_WINDOW = "tests/st/a5/kernel_capture/test_hbg_retained_window.py"


def test_capture_only_prepares_inputs_before_one_device_and_includes_manual(monkeypatch):
    def build(build_dir, platform, probe, runtime):
        return [str(build_dir / probe)], {}

    def submit(argv, *, check, env):
        assert check and argv[:5] == ["task-submit", "--device", "auto", "--device-num", "1"]
        assert argv[argv.index("--timeout") + 1] == "7200"
        assert argv[argv.index("--max-time") + 1] == "1800"
        assert argv[argv.index("--env") + 1] == "SIMPLER_CAPTURE_PROBES"
        inputs = json.loads(Path(env["SIMPLER_CAPTURE_PROBES"]).read_text())["a5"]
        assert set(inputs["host_build_graph"]) == {"capture_capacity", "capture_capacity_pressure", "retained"}
        assert set(inputs["tensormap_and_ringbuffer"]) == {"capture_capacity", "capture_capacity_pressure"}
        command = argv[argv.index("--run") + 1]
        assert f"{_COMMON}/test_capture_capacity.py" in command and _WINDOW in command
        assert '--platform a5 --device "$TASK_DEVICE"' in command
        assert "-p tests.st.common.kernel_capture.run_ci" in command
        assert "--manual include" in command and "--environment-receipts" in command
        assert "--verify-feature-coverage" not in command
        submitted.append(command)

    submitted = []
    monkeypatch.setenv("SESSION_TIMEOUT_S", "1200")
    monkeypatch.setenv("QUEUE_TIMEOUT_S", "7200")
    monkeypatch.setenv("DEVICE_TIMEOUT_S", "")
    monkeypatch.setattr(prepare_probes, "_build_inputs", build)
    monkeypatch.setattr(run_ci.subprocess, "run", submit)
    run_ci.run("a5", [f"{_COMMON}/native/capture_capacity_pressure.cpp", _WINDOW])
    assert len(submitted) == 1


@pytest.mark.parametrize(
    "source", ["test_hbg_direct_image.py", "native/direct_image_orchestration.cpp", "native/indirect_step.cpp"]
)
def test_direct_image_sources_select_only_the_a5_probe(source):
    case = "tests/st/a5/kernel_capture/test_hbg_direct_image.py"
    tests, probes = run_ci.select_tests("a5", [f"tests/st/a5/kernel_capture/{source}"])
    assert tests == [case]
    assert probes == {"direct_image"}


def test_direct_image_probe_follows_the_a5_driver_only():
    case = "tests/st/a5/kernel_capture/test_hbg_direct_image.py"
    shared_driver = f"{_COMMON}/native/hbg_driver.cpp"
    for platform in ("a5", "a2a3"):
        tests, probes = run_ci.select_tests(platform, [shared_driver])
        assert (case in tests) == (platform == "a5")
        assert probes == ({"hbg", "direct_image"} if platform == "a5" else {"hbg"})


def test_capture_private_dependencies_are_filtered_before_union():
    paths = [
        f"{_COMMON}/native/capture_capacity_observer.cpp",
        "tests/st/a2a3/kernel_capture/native/capture_recovery.cpp",
        _WINDOW,
    ]
    tests, probes = run_ci.select_tests("a2a3", paths)
    assert _WINDOW not in tests
    assert f"{_COMMON}/test_hbg_capture.py::test_hbg_model_replays_with_original_run" in tests
    assert f"{_COMMON}/test_hbg_program_packet.py" in tests
    assert probes == {"capture_capacity", "capture_capacity_pressure", "tmr_program_packet", "hbg"}
    tests, probes = run_ci.select_tests("a5", paths)
    assert set(tests) == {_WINDOW, f"{_COMMON}/test_capture_capacity.py", f"{_COMMON}/test_program_packet.py"}
    assert probes == {"capture_capacity", "capture_capacity_pressure", "tmr_program_packet", "retained"}


@pytest.mark.parametrize("platform", ["a2a3", "a5"])
def test_graph_header_selects_shared_consumers_and_platform_window(platform):
    tests, probes = run_ci.select_tests(platform, [f"tests/st/{platform}/kernel_capture/native/capture_graph.h"])
    assert probes == {"hbg", "retained", "heap"}
    assert (_WINDOW in tests) == (platform == "a5")
    assert f"{_COMMON}/test_hbg_capture.py::test_hbg_model_with_caller_owned_run" in tests


@pytest.mark.parametrize("source", ["test_hbg_capture.py", "prepare_probes.py", "native/new.cpp", "old.py"])
def test_shared_helpers_and_unknown_paths_select_the_platform_suite(source):
    tests, probes = run_ci.select_tests("a5", [_WINDOW, f"{_COMMON}/{source}"])
    assert tests == [_COMMON, "tests/st/a5/kernel_capture"]
    assert probes is None


@pytest.mark.parametrize(
    ("packet", "error"),
    [
        ("", "No capture cases collected"),
        (
            'import pytest\n@pytest.mark.platforms(["a2a3"])\ndef test_packet(): pass',
            "Affected capture cases deselected",
        ),
        (
            'import pytest\n@pytest.mark.parametrize("n", [1, pytest.param(2, marks=pytest.mark.platforms(["a2a3"]))])'
            "\ndef test_packet(n): pass",
            "Affected capture cases deselected",
        ),
        ("def test_packet(): pass", None),
    ],
)
def test_focused_receipts_require_every_affected_target(tmp_path, packet, error):
    program = tmp_path / "test_program_packet.py"
    program.write_text(packet)
    result, plan, _ = _run_pytest(
        tmp_path,
        "import pytest\n@pytest.mark.manual\ndef test_capacity(): pass",
        str(program),
        "-p",
        "tests.st.common.kernel_capture.run_ci",
        "--platform",
        "a5",
        "--manual",
        "include",
        "--environment-receipts",
        profile="default",
    )
    if error:
        assert result.returncode != 0
        assert error in result.stderr and program.name in result.stderr
    else:
        assert result.returncode == 0, result.stdout + result.stderr
        assert {case["name"] for case in json.loads(plan.read_text())["cases"]} == {"test_capacity", "test_packet"}
