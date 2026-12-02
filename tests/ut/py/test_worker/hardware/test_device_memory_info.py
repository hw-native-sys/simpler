# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: PLC0415

from __future__ import annotations

import ctypes
import os

import pytest

_RUNTIMES = ("host_build_graph", "tensormap_and_ringbuffer")
_SIM_PLATFORMS = ("a2a3sim", "a5sim")


def _require_runtime(platform: str, runtime: str) -> None:
    from simpler_setup.runtime_builder import RuntimeBuilder

    try:
        RuntimeBuilder(platform=platform).get_binaries(runtime, build=bool(os.environ.get("PTO_UT_BUILD")))
    except FileNotFoundError as exc:
        pytest.skip(f"{platform}/{runtime} runtime binaries unavailable: {exc}")


def _make_worker(*, level: int, platform: str, runtime: str, device_id: int):
    from simpler.worker import Worker

    common = {"level": level, "platform": platform, "runtime": runtime}
    if level == 2:
        return Worker(device_id=device_id, **common)
    return Worker(device_ids=[device_id], num_sub_workers=0, **common)


def _acl_memory_info() -> tuple[int, int]:
    lib = ctypes.CDLL("libascendcl.so")
    get_mem_info = lib.aclrtGetMemInfo
    get_mem_info.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    get_mem_info.restype = ctypes.c_int
    free_bytes = ctypes.c_size_t()
    total_bytes = ctypes.c_size_t()
    acl_hbm_mem = 1
    rc = get_mem_info(acl_hbm_mem, ctypes.byref(free_bytes), ctypes.byref(total_bytes))
    assert rc == 0
    return int(free_bytes.value), int(total_bytes.value)


def _verify_query():
    from simpler.worker import Worker

    worker = Worker.current()
    if worker._config["platform"].endswith("sim"):
        with pytest.raises(NotImplementedError, match="device_memory_info"):
            worker.device_memory_info()
        if worker.level == 2:
            assert worker._chip_worker is not None
            with pytest.raises(NotImplementedError, match="device_memory_info"):
                worker._chip_worker.device_memory_info()
        return
    info = worker.device_memory_info()
    free, total = tuple(info)
    assert (free, total) == (info.free_bytes, info.total_bytes)
    assert isinstance(free, int) and isinstance(total, int)
    assert total > 0 and 0 <= free <= total
    if worker.level == 2:
        acl_free, acl_total = _acl_memory_info()
        assert total == acl_total and 0 <= acl_free <= acl_total


def _run_query(level, platform, runtime, device):
    from simpler.mpi_direct_supervisor import run_supervisor
    from simpler.mpi_direct_topology import MpiDirectTopology

    _require_runtime(platform, runtime)
    if level == 2:
        topology = MpiDirectTopology.local(platform, runtime, device_id=device)
    else:
        topology = MpiDirectTopology.local(platform, runtime, device_ids=[device])
    reports = {}
    assert (
        run_supervisor(
            topology,
            "tests.ut.py.test_worker.hardware.test_device_memory_info:_verify_query",
            controller_entry="app",
            cleanup_reports=reports,
        )
        == 0
    )
    assert len(reports) == topology.world_size
    assert all(report.cleanup == "succeeded" for report in reports.values())


def test_device_memory_info_propagates_worker_lifecycle_errors():
    worker = _make_worker(level=2, platform="a2a3sim", runtime="host_build_graph", device_id=0)
    with pytest.raises(RuntimeError, match=r"requires an initialized \(READY\) worker"):
        worker.device_memory_info()


@pytest.mark.parametrize("platform", _SIM_PLATFORMS)
@pytest.mark.parametrize("runtime", _RUNTIMES)
@pytest.mark.parametrize("level", (2, 3))
def test_simulator_reports_device_memory_info_as_unsupported(platform, runtime, level):
    _run_query(level, platform, runtime, 0)


def test_device_memory_info_forwards_exact_bytes(monkeypatch):
    """Both byte counts survive the Worker path exactly, including past 2^32.

    Scope, precisely: this replaces ``ChipWorker.device_memory_info`` with a structural stand-in,
    so it covers the Worker surface, its lease and its routing, and that whatever the chip worker
    returns reaches the caller unaltered. It does **not** reach ``aclrtGetMemInfo``, the C boundary
    that fills the struct from it, or nanobind's conversion of that struct — the production
    ``DeviceMemoryInfo`` is a result-only type with no constructor, so no test can mint one, and
    nothing here would catch a defect on the native side of the call.

    What it does catch is what the hardware case cannot ask for: a live card reports whatever it
    reports, so truncation past 2^32 and a swapped field pair can only be pinned against chosen
    values. Both edges are included because a fully free and a fully consumed device are the values
    most likely to be special-cased, and ``free == total`` is the one case in which a swapped pair
    would otherwise still read as correct.
    """

    class _MemoryInfoDouble:
        """The surface `DeviceMemoryInfo` offers a caller: two counts and iteration.

        A stand-in rather than the real type, which nanobind exposes with read-only fields and no
        constructor — a production constructor added only so a test could build one would be a
        change to the product's surface for the test's convenience.
        """

        def __init__(self, free_bytes: int, total_bytes: int) -> None:
            self.free_bytes = free_bytes
            self.total_bytes = total_bytes

        def __iter__(self):
            yield self.free_bytes
            yield self.total_bytes

    worker = _make_worker(level=2, platform="a2a3sim", runtime="host_build_graph", device_id=0)
    from types import SimpleNamespace

    from simpler.worker import _Lifecycle

    worker._lifecycle = _Lifecycle.READY
    worker._chip_worker = SimpleNamespace(device_memory_info=None, _validate_execution_context=lambda: None)
    try:
        assert worker._chip_worker is not None  # noqa: SLF001 -- the native query is the seam
        original_platform = worker._config["platform"]  # noqa: SLF001
        try:
            # Above 2^32 so a 32-bit truncation anywhere on the path shows up, plus both edges.
            cases = [
                (64_989_700_096, 65_452_113_920),
                (0, 65_452_113_920),
                (65_452_113_920, 65_452_113_920),
            ]
            for free_bytes, total_bytes in cases:
                info = _MemoryInfoDouble(free_bytes, total_bytes)
                monkeypatch.setattr(
                    worker._chip_worker,  # noqa: SLF001
                    "device_memory_info",
                    lambda _i=info: _i,
                )
                # The simulator refusal is decided from the platform string, so it is lifted for
                # the call the stub answers and nothing else.
                worker._config["platform"] = "a2a3"  # noqa: SLF001
                reported = worker.device_memory_info()
                assert (int(reported.free_bytes), int(reported.total_bytes)) == (free_bytes, total_bytes)
                assert tuple(reported) == (free_bytes, total_bytes)
        finally:
            # Restored before the close, so teardown runs against the platform this Worker was
            # actually built for rather than the one borrowed for the call above.
            worker._config["platform"] = original_platform  # noqa: SLF001
    finally:
        worker._chip_worker = None
        worker.close()


@pytest.mark.requires_hardware
@pytest.mark.platforms(["a2a3", "a5"])
@pytest.mark.device_count(1)
@pytest.mark.parametrize("runtime", _RUNTIMES)
@pytest.mark.parametrize("level", (2, 3))
def test_onboard_device_memory_info_matches_acl(st_platform, st_device_ids, runtime, level):
    _run_query(level, st_platform, runtime, int(st_device_ids[0]))
