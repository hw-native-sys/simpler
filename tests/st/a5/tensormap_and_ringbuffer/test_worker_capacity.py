#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A worker snapshots capacity before the first task and reuses it on later runs."""

import pytest
from simpler import WorkerSpec
from simpler.task_interface import RuntimeEnv
from simpler.worker import Worker

from tests.st.a5.tensormap_and_ringbuffer.dummy_task import test_dummy_task

_RUNTIME = "tensormap_and_ringbuffer"


@pytest.mark.manual(["a5"])
@pytest.mark.platforms(["a5sim", "a5"])
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
def test_worker_capacity_snapshot(st_platform, st_device_ids):
    scene = test_dummy_task.TestDummyTask()
    chip_callable = scene.build_callable(st_platform)
    capacity = RuntimeEnv(ring_task_window=64)
    worker = Worker(
        WorkerSpec(2, device_id=int(st_device_ids[0])),
        platform=st_platform,
        runtime=_RUNTIME,
    )
    try:
        worker.init(runtime_env=capacity)
        # An invalid window would fail preparation if read again from this object.
        capacity.ring_task_window = 3
        for case in (scene.CASES[0], scene.CASES[2]):
            scene._run_and_validate_l2(worker, chip_callable, case)  # noqa: SLF001 -- exercise two real submissions
    finally:
        worker.close()
