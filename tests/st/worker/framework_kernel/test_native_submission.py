# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native submit reaches real framework drain boundaries without requiring GIL."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
_EXAMPLE = ROOT / "examples/workers/l2/framework_kernel/native_submission.py"
pytestmark = [
    pytest.mark.runtime_product("kernel"),
    pytest.mark.execution_mode("eager"),
    pytest.mark.requires_hardware,
    pytest.mark.platforms(["a2a3", "a5"]),
    pytest.mark.test_environment("torch_npu"),
]


@pytest.fixture(scope="session")
def native_submit_probe(tmp_path_factory):
    prepared = os.environ.get("SIMPLER_FRAMEWORK_NATIVE_PROBE")
    if prepared:
        path = Path(prepared)
        assert path.is_file(), f"Prepared native submission probe is missing: {path}"
        return path
    directory = tmp_path_factory.mktemp("native-submit-probe")
    built = subprocess.run(
        [sys.executable, str(ROOT / "tools/framework_queue_gil/probe.py"), "build", "--output", str(directory)],
        env={**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0", "MAX_JOBS": "2"},
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert built.returncode == 0, built.stdout + built.stderr
    path = Path(built.stdout.splitlines()[-1])
    assert path.is_file(), built.stdout
    return path


def _run_example(runtime, queue, framework_module, tmp_path, request, command, prefix):
    platform = request.config.getoption("--platform")
    device = str(request.config.getoption("--device")).split("-")[0].split(",")[0]
    logs = tmp_path / "ascend"
    logs.mkdir()
    bridge = next(framework_module.glob("_simpler_framework_queue*.so"))
    result = subprocess.run(
        [
            sys.executable,
            "-u",
            *command,
            "--runtime",
            runtime,
            "--platform",
            platform,
            "--device",
            device,
            "--bridge",
            str(bridge),
        ],
        env={
            **os.environ,
            "TASK_QUEUE_ENABLE": queue,
            "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
            "ASCEND_PROCESS_LOG_PATH": str(logs),
        },
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    reports = [line.removeprefix(prefix) for line in result.stdout.splitlines() if line.startswith(prefix)]
    assert len(reports) == 1, result.stdout
    return json.loads(reports[0])


@pytest.mark.parametrize("runtime", ["host_build_graph", "tensormap_and_ringbuffer"])
@pytest.mark.parametrize("queue", ["0", "1"])
def test_enqueue_kernel(runtime, queue, framework_module, tmp_path, request):
    report = _run_example(
        runtime,
        queue,
        framework_module,
        tmp_path,
        request,
        [str(_EXAMPLE.with_name("main.py")), "--enqueue-kernel"],
        "KERNEL_OPERATOR_PASS ",
    )
    assert report == {
        "runtime": runtime,
        "platform": request.config.getoption("--platform"),
        "task_queue": queue,
        "calls": 3,
        "expected": [7, 13, 19],
    }


@pytest.mark.parametrize("runtime", ["host_build_graph", "tensormap_and_ringbuffer"])
@pytest.mark.parametrize("queue", ["0", "1"])
def test_native_submission(runtime, queue, framework_module, tmp_path, request):
    report = _run_example(
        runtime, queue, framework_module, tmp_path, request, [str(_EXAMPLE)], "NATIVE_SUBMISSION_PASS "
    )
    assert report == {
        "runtime": runtime,
        "platform": request.config.getoption("--platform"),
        "task_queue": queue,
        "calls": 3,
        "expected": [8, 22, 50],
        "cancelled_refused": True,
        "duplicate_refused": True,
        "failure_propagated": True,
    }


@pytest.mark.parametrize("runtime", ["host_build_graph", "tensormap_and_ringbuffer"])
@pytest.mark.parametrize("queue", ["0", "1"])
def test_native_submission_gil(runtime, queue, native_submit_probe, tmp_path, request):
    platform = request.config.getoption("--platform")
    device = str(request.config.getoption("--device")).split("-")[0].split(",")[0]
    logs = tmp_path / "ascend"
    logs.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-u",
            str(Path(__file__).with_name("native_submission_gil.py")),
            "--runtime",
            runtime,
            "--platform",
            platform,
            "--device",
            device,
            "--probe",
            str(native_submit_probe),
        ],
        env={
            **os.environ,
            "TASK_QUEUE_ENABLE": queue,
            "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
            "ASCEND_PROCESS_LOG_PATH": str(logs),
        },
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    reports = [
        json.loads(line.removeprefix("NATIVE_GIL_PASS "))
        for line in result.stdout.splitlines()
        if line.startswith("NATIVE_GIL_PASS ")
    ]
    assert reports == [{"gil_drain_calls": 2 if queue == "1" else 0, "native_reference_released": True}]


@pytest.mark.parametrize("queue", ["0", "1"])
@pytest.mark.coverage_runtime("host_build_graph")
def test_native_host_value_snapshot(queue, framework_module, tmp_path, request):
    platform = request.config.getoption("--platform")
    device = str(request.config.getoption("--device")).split("-")[0].split(",")[0]
    bridge = next(framework_module.glob("_simpler_framework_queue*.so"))
    result = subprocess.run(
        [
            sys.executable,
            "-u",
            str(Path(__file__).with_name("native_submission_host_values.py")),
            "--platform",
            platform,
            "--device",
            device,
            "--bridge",
            str(bridge),
        ],
        env={
            **os.environ,
            "TASK_QUEUE_ENABLE": queue,
            "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
            "ASCEND_PROCESS_LOG_PATH": str(tmp_path),
        },
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "NATIVE_HOST_VALUES_PASS" in result.stdout
