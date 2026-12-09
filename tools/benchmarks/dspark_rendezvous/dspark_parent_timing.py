# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Record host end-to-end time for each two-rank DSpark call."""

import json
import os
from functools import wraps
from pathlib import Path
from time import monotonic_ns

import pytest
import simpler.worker as worker_module


def is_dspark_resource_child(item):
    return (
        item.config.getoption("--resource-child", default=False) and item.path.name == "test_deepseek_v41_full_model.py"
    )


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_protocol(item, nextitem):
    if not is_dspark_resource_child(item):
        yield
        return

    output = Path(os.environ["DSV41_REPORT_DIR"]) / "worker-runs.jsonl"
    original = worker_module.Worker.run
    sequence = 0

    @wraps(original)
    def timed(worker, *args, **kwargs):
        nonlocal sequence
        if worker.level != 3:
            return original(worker, *args, **kwargs)
        sequence += 1
        start = monotonic_ns()
        result = original(worker, *args, **kwargs)
        end = monotonic_ns()
        with output.open("a") as stream:
            stream.write(json.dumps({"round": sequence, "start_ns": start, "end_ns": end}) + "\n")
        return result

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(worker_module.Worker, "run", timed)
        yield
