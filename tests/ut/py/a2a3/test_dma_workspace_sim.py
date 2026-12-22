# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: PLC0415
"""Each simulated Worker owns its DMA scratch through close.

The prefetch_async_demo scene also checks the address from a running kernel.
"""

from __future__ import annotations

import pytest


def _make_sim_worker(runtime):
    from simpler.worker import Worker

    from simpler_setup.runtime_builder import RuntimeBuilder

    try:
        RuntimeBuilder(platform="a2a3sim").get_binaries(runtime)
    except FileNotFoundError as e:
        pytest.skip(f"a2a3sim runtime binaries unavailable: {e}")
    return Worker(
        level=2,
        device_id=0,
        platform="a2a3sim",
        runtime=runtime,
    )


@pytest.mark.parametrize("runtime", ["tensormap_and_ringbuffer", "host_build_graph"])
def test_reinitialize_sim_worker_on_same_device(runtime):
    for _ in range(2):
        worker = _make_sim_worker(runtime)
        try:
            worker.init()
        finally:
            worker.close()


@pytest.mark.parametrize("runtime", ["tensormap_and_ringbuffer", "host_build_graph"])
def test_sim_worker_rejects_sdma_cmo(runtime):
    from simpler.task_interface import RuntimeEnv

    worker = _make_sim_worker(runtime)
    try:
        with pytest.raises(RuntimeError, match="simpler_init failed with code -1001"):
            worker.init(runtime_env=RuntimeEnv(sdma_cmo=True))
    finally:
        worker.close()
