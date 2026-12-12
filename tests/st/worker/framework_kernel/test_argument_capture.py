# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Per-task argument-dump payloads and A5 HBG calendar scheduler selection."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_EXAMPLE = Path(__file__).resolve().parents[4] / "examples/workers/l2/framework_kernel/argument_capture.py"
pytestmark = [
    pytest.mark.runtime_product("kernel"),
    pytest.mark.execution_mode("eager"),
    pytest.mark.requires_hardware,
    pytest.mark.platforms(["a2a3", "a5"]),
    pytest.mark.test_environment("torch_npu"),
]


@pytest.mark.parametrize("runtime", ["tensormap_and_ringbuffer", "host_build_graph"])
@pytest.mark.parametrize("task_queue", ["0", "1"])
def test_framework_argument_dump_contract(runtime, task_queue, framework_module, tmp_path, request):
    platform = request.config.getoption("--platform")
    device = str(request.config.getoption("--device")).split("-")[0].split(",")[0]
    logs = tmp_path / "ascend"
    logs.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-u",
            str(_EXAMPLE),
            "--platform",
            platform,
            "--runtime",
            runtime,
            "--device",
            device,
            "--build-dir",
            str(framework_module),
            "--output-dir",
            str(tmp_path / "captures"),
        ],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
        env={
            **os.environ,
            "TASK_QUEUE_ENABLE": task_queue,
            "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
            "MAX_JOBS": "2",
            "ASCEND_PROCESS_LOG_PATH": str(logs),
        },
    )
    (tmp_path / "consumer.log").write_text(result.stdout + result.stderr)
    print("FRAMEWORK_ARGUMENT_CAPTURE_CONSUMER_LOG " + str(tmp_path / "consumer.log"), flush=True)
    print(result.stdout, end="", flush=True)
    assert result.returncode == 0, result.stdout + result.stderr
    marker = "FRAMEWORK_ARGUMENT_CAPTURE_PASS "
    records = [line for line in result.stdout.splitlines() if line.startswith(marker)]
    assert len(records) == 1
    summary = json.loads(records[0].removeprefix(marker))
    assert summary["platform"] == platform
    assert summary["runtime"] == runtime and summary["task_queue"] == task_queue
    assert summary["verified"]
    assert summary["levels"] == [0, 3, 2, 0] and summary["shape"] == [128, 128]
    assert summary["guards_verified"] and summary["config_snapshot_verified"]
    assert summary["args_dump_supported"] is True
    assert summary["calls"] == summary["accepted_calls"] == 4 and summary["refusals"] == []
    assert summary["payload_counts"] == [0, 6, 3, 0] and summary["records_per_enabled_call"] == 6
    assert summary["payloads_verified"]
    sequences = summary["execution_sequences"]
    assert len(sequences) == 4 and sequences[0] is None and sequences[3] is None
    assert all(type(sequence) is int and sequence > 0 for sequence in sequences[1:3]) and sequences[1] < sequences[2]
    if platform == "a5" and runtime == "host_build_graph":
        assert summary["scheduler_modes"] == [None, 5, 5, None]
    assert len(summary["callback_threads"]) == 4
    assert all((thread != summary["caller_thread"]) == (task_queue == "1") for thread in summary["callback_threads"])
