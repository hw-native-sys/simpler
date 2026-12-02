# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: PLC0415
"""Sim-backend test for the async-DMA workspace request carried by ``simpler_init``.

Simulation has no async-DMA engine, but ``enable_sdma=True`` still hands the
kernel a live workspace address: an inert block, published through the same
``set_dma_workspace_addr`` path onboard feeds from ``InitArgs``. The contract a
kernel relies on is that a non-zero address means the workspace is there to use —
a zero address where a live one was expected is a silent wrong answer rather than
an error, because a kernel that branches on null (see
``examples/a2a3/tensormap_and_ringbuffer/prefetch_async_demo``) skips its work and
fails a golden comparison instead of reporting anything. Provisioning inert
scratch keeps that contract on sim, where nothing dereferences the block:
``TPREFETCH_ASYNC`` is a no-op stub (pto-isa ``cpu/TPrefetchAsync.hpp``) and the
async transfers that would read it have no CPU-sim implementation at all.

A Worker that does not ask for SDMA keeps a zero address, which is what makes the
address meaningful as a signal.
"""

from __future__ import annotations

import pytest


def run_workspace_case(*args):
    import sys

    from simpler.worker import Worker

    for mode in sys.argv[1:]:
        worker = Worker(
            level=2, device_id=0, platform="a2a3sim", runtime="tensormap_and_ringbuffer", enable_sdma=mode == "sdma"
        )
        try:
            worker.init()
        finally:
            worker.close()


@pytest.mark.parametrize(
    "modes", [("sdma",), ("default",), ("sdma", "sdma")], ids=["sdma", "no-sdma", "reopen-same-device"]
)
def test_sdma_workspace_lifecycle_in_standalone_chip_rank(modes):
    from simpler.mpi_direct_supervisor import run_supervisor
    from simpler.mpi_direct_topology import MpiDirectTopology

    from simpler_setup.runtime_builder import RuntimeBuilder

    try:
        RuntimeBuilder(platform="a2a3sim").get_binaries("tensormap_and_ringbuffer")
    except FileNotFoundError as error:
        pytest.skip(f"a2a3sim runtime binaries unavailable: {error}")
    topology = MpiDirectTopology.local("a2a3sim", device_id=0)
    reports = {}
    assert (
        run_supervisor(
            topology,
            "tests.ut.py.a2a3.test_dma_workspace_sim:run_workspace_case",
            controller_entry="app",
            app_args=modes,
            cleanup_reports=reports,
        )
        == 0
    )
    assert reports[0].cleanup == "succeeded"
