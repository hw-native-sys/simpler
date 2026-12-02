# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: PLC0415
"""Sim-backend test for ``Worker.committed_device_memory()`` (level 2).

Exercises the full Python -> ChipWorker -> dlsym'd
``committed_device_memory_ctx`` -> SimDeviceRunnerBase -> MemoryAllocator stack
on the sim backend (no real hardware). Asserts the reported bytes rise after a
device malloc and fall after the matching free.
"""

from __future__ import annotations

import pytest
from simpler.mpi_direct_topology import MpiDirectTopology
from simpler.worker import Worker

from ._mpi_app import run_mpi_app


def _sim_binaries(platform):
    """Resolve pre-built sim runtime binaries, or skip if unavailable."""
    from simpler_setup.runtime_builder import RuntimeBuilder

    try:
        bins = RuntimeBuilder(platform=platform).get_binaries("tensormap_and_ringbuffer")
    except FileNotFoundError as e:
        pytest.skip(f"{platform} runtime binaries unavailable: {e}")
    return bins


@pytest.mark.parametrize("platform", ["a2a3sim", "a5sim"])
def test_chip_memory_accounting(monkeypatch, platform):
    _sim_binaries(platform)
    run_mpi_app(
        monkeypatch, MpiDirectTopology.local(platform, device_id=0), "test_worker.test_committed_memory_sim:chip_memory"
    )


def chip_memory():
    worker = Worker.current()
    with pytest.raises(ValueError, match="onboard ChipWorker|supported on A2/A3 only"):
        worker.malloc(256, exportable=True)
    baseline = worker.committed_device_memory()
    assert isinstance(baseline, int) and baseline >= 0
    with pytest.raises(NotImplementedError):
        worker.get_base_addr(coreid=0)
    with pytest.raises(NotImplementedError):
        worker.get_base_addr(memory="global")
    size = 1 << 20
    handle = worker.malloc(size)
    assert handle.base != 0
    worker.copy_to(handle, bytearray(b"data"), dst_offset=4)
    out = bytearray(4)
    worker.copy_from(out, handle, src_offset=4)
    assert out == b"data"
    allocated = worker.committed_device_memory()
    assert allocated >= baseline + size
    worker.free(handle)
    assert worker.committed_device_memory() <= allocated - size


def test_childless_l3_memory_info(monkeypatch):
    run_mpi_app(
        monkeypatch,
        MpiDirectTopology.local("a2a3sim", device_ids=[]),
        "test_worker.test_committed_memory_sim:childless_memory",
    )


def childless_memory():
    with pytest.raises(NotImplementedError, match="requires at least one chip worker"):
        Worker.current().committed_device_memory()
