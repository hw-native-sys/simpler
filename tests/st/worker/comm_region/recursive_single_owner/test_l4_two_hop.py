#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Private L4→L3→L2 two-hop delegated-region scene test."""

from __future__ import annotations

import pytest
from simpler import WorkerSpec
from simpler.worker import Worker

from ._helpers import (
    _RUNTIME,
    SUCCESS_PLATFORMS,
    build_chip_callable,
    close_owned_workers,
    install_lifecycle_recorder,
    make_l3_forward,
    make_l4_submit,
    run_two_lifecycles,
)


@pytest.mark.manual(["a5"])
@pytest.mark.platforms(SUCCESS_PLATFORMS)
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.manual(["a2a3"])
def test_l4_two_hop_two_lifecycles(st_platform, st_device_ids):
    chip_callable = build_chip_callable(st_platform)
    l3 = WorkerSpec(3, name="node", children=[WorkerSpec(2, device_id=int(st_device_ids[0]))])
    worker = Worker(WorkerSpec(4, children=[l3]), platform=st_platform, runtime=_RUNTIME)
    recorder = None
    primary = None
    try:
        node = worker.topology["node"]
        chip_handle = worker.register(chip_callable, subtree=node)
        recorder = install_lifecycle_recorder(worker)
        l3_worker_id = node.worker_id
        worker.register(chip_callable)
        l3_orch_handle = worker.register(make_l3_forward(chip_handle))
        worker.init()
        run_two_lifecycles(
            worker,
            provider_path=f"L4/L3[{int(l3_worker_id)}]/L2[0]",
            submit_chip=make_l4_submit(l3_orch_handle, int(l3_worker_id)),
            recorder=recorder,
        )
    except BaseException as exc:
        primary = exc
        raise
    finally:
        try:
            close_owned_workers(primary, worker)
        finally:
            if recorder is not None and recorder.restore is not None:
                recorder.restore()
