# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check the Torch queue independently of the Program result reader."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

_PROBE = Path(__file__).resolve().parents[4] / "examples/workers/l2/framework_kernel/kernel_validation.py"
pytestmark = [
    pytest.mark.requires_hardware,
    pytest.mark.runtime_product("kernel"),
    pytest.mark.test_environment("torch_npu"),
    pytest.mark.usefixtures("st_fault_timeouts"),
]


@pytest.mark.parametrize(
    "runtime",
    [
        pytest.param(
            "tensormap_and_ringbuffer",
            marks=[pytest.mark.platforms(["a2a3"]), pytest.mark.runtime("tensormap_and_ringbuffer")],
        ),
        pytest.param(
            "host_build_graph", marks=[pytest.mark.platforms(["a5"]), pytest.mark.runtime("host_build_graph")]
        ),
    ],
)
@pytest.mark.parametrize(
    "mode,expected",
    [
        pytest.param("eager", 507018, marks=pytest.mark.execution_mode("eager")),
        pytest.param("capture_replay", 507011, marks=pytest.mark.execution_mode("capture_replay")),
    ],
)
def test_framework_kernel_validation(runtime, mode, expected, framework_module, st_platform, st_device_ids, tmp_path):
    logs = tmp_path / "ascend"
    logs.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-u",
            str(_PROBE),
            st_platform,
            runtime,
            str(st_device_ids[0]),
            str(next(framework_module.glob("_simpler_framework_queue*.so"))),
            mode,
        ],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
        env={
            **os.environ,
            "TASK_QUEUE_ENABLE": "1",
            "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
            "TORCH_NPU_COMPACT_ERROR_OUTPUT": "0",
            "ASCEND_PROCESS_LOG_PATH": str(logs),
        },
    )
    output = result.stdout + result.stderr
    (tmp_path / "consumer.log").write_text(output)
    print(result.stdout, end="", flush=True)
    assert result.returncode == 0, output
    assert f"KERNEL_VALIDATION_STREAM {mode} {expected}" in result.stdout.splitlines(), output
