# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check the Torch queue independently of the Program result reader."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_EXAMPLE = Path(__file__).resolve().parents[4] / "examples/workers/l2/framework_kernel/kernel_validation.py"
_EXAMPLES = _EXAMPLE.parent
pytestmark = [
    pytest.mark.requires_hardware,
    pytest.mark.platforms(["a2a3", "a5"]),
    pytest.mark.runtime_product("kernel"),
    pytest.mark.test_environment("torch_npu"),
    pytest.mark.usefixtures("st_fault_timeouts"),
]


def _report(output, prefix):
    records = [json.loads(line.removeprefix(prefix)) for line in output.splitlines() if line.startswith(prefix)]
    assert len(records) == 1, output
    return records[0]


def _rebuild(runtime, mode, platform, device, bridge, env, tmp_path):
    # subprocess.run has already reaped the failed process. The replacement
    # imports the unmodified framework in a new process on the same device.
    capture = mode == "capture_replay"
    example = _EXAMPLES / ("native_capture.py" if capture else "main.py")
    result = subprocess.run(
        [
            sys.executable,
            "-u",
            "-c",
            "import os, runpy, sys; path = sys.argv[1]; sys.path.insert(0, os.path.dirname(path)); "
            "sys.argv = sys.argv[1:]; "
            "runpy.run_path(path, run_name='__main__'); "
            "print('KERNEL_VALIDATION_REBUILT_PID ' + str(os.getpid()), flush=True)",
            str(example),
            "--platform",
            platform,
            "--runtime",
            runtime,
            "--device",
            str(device),
            "--bridge",
            str(bridge),
            *([] if capture else ["--enqueue-kernel"]),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env=env,
    )
    output = result.stdout + result.stderr
    (tmp_path / "replacement.log").write_text(output)
    print(result.stdout, end="", flush=True)
    assert result.returncode == 0, output
    report = _report(result.stdout, "NATIVE_COLD_CAPTURE_PASS " if capture else "KERNEL_OPERATOR_PASS ")
    assert report["platform"] == platform and report["runtime"] == runtime
    assert report["task_queue"] == "1"
    if capture:
        assert report["expected"] == [10, 20, 44]
        assert not report["record_computed"]
        assert report["model_retained_until_reset"] and report["checked_close"]
    else:
        assert report["calls"] == 3 and report["expected"] == [7, 13, 19]
    return _report(result.stdout, "KERNEL_VALIDATION_REBUILT_PID ")


@pytest.mark.parametrize(
    "runtime",
    [
        pytest.param(
            "tensormap_and_ringbuffer",
            marks=[pytest.mark.platforms(["a2a3"]), pytest.mark.runtime("tensormap_and_ringbuffer")],
        ),
        pytest.param(
            "host_build_graph",
            marks=[pytest.mark.platforms(["a5"]), pytest.mark.runtime("host_build_graph")],
        ),
    ],
)
@pytest.mark.parametrize(
    "mode",
    [
        pytest.param("eager", marks=pytest.mark.execution_mode("eager")),
        pytest.param("capture_replay", marks=pytest.mark.execution_mode("capture_replay")),
    ],
)
def test_framework_kernel_validation(runtime, mode, framework_module, st_platform, st_device_ids, tmp_path):
    logs = tmp_path / "ascend"
    logs.mkdir()
    bridge = next(framework_module.glob("_simpler_framework_queue*.so"))
    env = {
        **os.environ,
        "TASK_QUEUE_ENABLE": "1",
        "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
        "TORCH_NPU_COMPACT_ERROR_OUTPUT": "0",
        # torch_npu passes ACL_STREAM_TIMEOUT unchanged to the Runtime API in
        # milliseconds. Device synchronization uses its separate seconds option.
        "ACL_STREAM_TIMEOUT": "6000",
        "ACL_DEVICE_SYNC_TIMEOUT": "6",
        "ASCEND_PROCESS_LOG_PATH": str(logs),
    }
    result = subprocess.run(
        [
            sys.executable,
            "-u",
            str(_EXAMPLE),
            "--platform",
            st_platform,
            "--runtime",
            runtime,
            "--device",
            str(st_device_ids[0]),
            "--bridge",
            str(bridge),
            "--mode",
            mode,
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env=env,
    )
    output = result.stdout + result.stderr
    (tmp_path / "consumer.log").write_text(output)
    print(result.stdout, end="", flush=True)
    assert result.returncode == 0, output
    report = _report(result.stdout, "KERNEL_VALIDATION_BOUNDARIES ")
    assert report["platform"] == st_platform and report["runtime"] == runtime
    assert report["mode"] == mode and report["device"] == st_device_ids[0]
    assert report["stream_timeout_ms"] == 6000 and report["stream_code"] != 0
    assert report["event"]["status"] == "error" and report["event"]["code"] != 0
    assert f"KERNEL_VALIDATION_STREAM {mode} {report['stream_code']}" in result.stdout.splitlines(), output
    assert report["callback_succeeded"] and report["resources_retained"]
    replacement_pid = _rebuild(runtime, mode, st_platform, st_device_ids[0], bridge, env, tmp_path)
    assert replacement_pid != report["pid"]
