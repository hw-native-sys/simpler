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


def _sim_binaries(platform):
    """Resolve pre-built sim runtime binaries, or skip if unavailable."""
    from simpler_setup.runtime_builder import RuntimeBuilder

    try:
        bins = RuntimeBuilder(platform=platform).get_binaries("tensormap_and_ringbuffer")
    except FileNotFoundError as e:
        pytest.skip(f"{platform} runtime binaries unavailable: {e}")
    return bins


def _make_l2_worker(platform="a2a3sim"):
    from simpler.worker import Worker

    _sim_binaries(platform)  # trigger the skip on absence
    return Worker(
        level=2,
        device_id=0,
        platform=platform,
        runtime="tensormap_and_ringbuffer",
    )


class TestCommittedDeviceMemory:
    def test_simulator_refuses_vmm_storage_before_any_acl_access(self):
        worker = _make_l2_worker()
        try:
            worker.init()
            memory = worker.device_memory()
            with pytest.raises(ValueError, match="onboard ChipWorker"):
                memory.malloc(256, exportable=True)
            ordinary = memory.malloc(256)
            memory.free(ordinary)
        finally:
            worker.close()

    @pytest.mark.parametrize("platform", ["a2a3sim", "a5sim"])
    def test_rises_on_malloc_and_falls_on_free(self, platform):
        worker = _make_l2_worker(platform)
        worker.init()
        try:
            baseline = worker.committed_device_memory()
            assert isinstance(baseline, int)
            assert baseline >= 0  # arenas lazily committed on sim (>=0); device path verified in serving (43.44 GB)

            memory = worker.device_memory()
            assert not hasattr(memory, "get_base_addr")
            empty = memory.malloc(nbytes=0)
            assert empty.nbytes == 0
            memory.free(empty)
            for invalid, error in ((True, TypeError), (1.5, TypeError), (-1, ValueError), (1 << 100, OverflowError)):
                with pytest.raises(error):
                    memory.malloc(invalid)  # type: ignore[arg-type] -- invalid caller input
            size = 1 << 20  # 1 MiB
            handle = memory.malloc(size)
            assert handle.base != 0
            worker.copy_to(handle, bytearray(b"data"), dst_offset=4)
            out = bytearray(4)
            worker.copy_from(out, handle, src_offset=4)
            assert out == b"data"
            after_alloc = worker.committed_device_memory()
            # The allocator tracks the requested size, so the total must have
            # grown by at least the malloc'd bytes on top of the init baseline.
            assert after_alloc >= baseline + size, (baseline, after_alloc, size)

            memory.free(handle)
            after_free = worker.committed_device_memory()
            assert after_free <= after_alloc - size, (after_alloc, after_free, size)
        finally:
            worker.close()

        with pytest.raises(RuntimeError, match="READY"):
            memory.malloc(1)

    @pytest.mark.parametrize("transport", ["mailbox", None], ids=["mailbox", "default-mpi"])
    def test_l3_memory_is_bound_to_its_child_rank(self, transport):
        from simpler.mpi_direct_worker_launch import _check_mpi_launch
        from simpler.worker import Worker

        if transport is None:
            try:
                _check_mpi_launch()
            except (RuntimeError, ImportError, OSError) as exc:
                pytest.skip(f"Direct MPI launch unavailable: {exc}")

        platform = "a2a3sim"
        _sim_binaries(platform)
        with (
            Worker(
                level=3,
                l2_transport=transport,
                device_ids=[3, 1],
                num_sub_workers=0,
                platform=platform,
                runtime="tensormap_and_ringbuffer",
            ) as worker,
            _make_l2_worker(platform) as other,
        ):
            worker.init()
            other.init()
            with pytest.raises(TypeError, match="worker_id"):
                worker.device_memory()
            with pytest.raises(IndexError):
                worker.device_memory(worker_id=3)

            first = worker.device_memory(worker_id=0)
            second = worker.device_memory(worker_id=1)
            empty = second.malloc(nbytes=0)
            assert empty.nbytes == 0
            second.free(empty)
            baseline = [worker.committed_device_memory(i) for i in (0, 1)]
            handle = first.malloc(nbytes=13)
            assert handle.nbytes == 13
            assert worker.committed_device_memory(0) >= baseline[0] + 13
            assert worker.committed_device_memory(1) == baseline[1]
            with pytest.raises(ValueError):
                second.free(handle)
            with pytest.raises(ValueError):
                other.device_memory().free(handle)
            host = worker.create_buffer(4)
            with host.host_view() as view:
                view[:] = b"rank"
                worker.copy_to(handle, host, dst_offset=9)
                view[:] = bytes(4)
                worker.copy_from(host, handle, src_offset=9)
                assert bytes(view) == b"rank"
            with pytest.raises(ValueError):
                worker.copy_to(handle, host, dst_offset=10)
            worker.release_buffer(host)
            first.free(handle)
            assert worker.committed_device_memory(0) == baseline[0]

    def test_l3_raises_not_implemented(self):
        from simpler.worker import Worker

        # Level-3 aggregation is deferred: the facade must refuse rather than
        # silently return a wrong (parent-side, HBM-less) number. Uses the
        # pure parent worker (num_sub_workers=0) — no sim binaries needed.
        worker = Worker(level=3, num_sub_workers=0)
        worker.init()
        try:
            with pytest.raises(NotImplementedError, match="requires at least one forked chip worker"):
                worker.committed_device_memory()
        finally:
            worker.close()
