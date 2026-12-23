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


def _sim_binaries(platform, runtime="tensormap_and_ringbuffer"):
    """Resolve pre-built sim runtime binaries, or skip if unavailable."""
    from simpler_setup.runtime_builder import RuntimeBuilder

    try:
        bins = RuntimeBuilder(platform=platform).get_binaries(runtime)
    except FileNotFoundError as e:
        pytest.skip(f"{platform} runtime binaries unavailable: {e}")
    return bins


def _make_l2_worker(platform="a2a3sim", runtime="tensormap_and_ringbuffer"):
    from simpler.worker import Worker

    _sim_binaries(platform, runtime)  # trigger the skip on absence
    return Worker(
        level=2,
        device_id=0,
        platform=platform,
        runtime=runtime,
    )


class TestCommittedDeviceMemory:
    @pytest.mark.parametrize("platform", ["a2a3sim", "a5sim"])
    def test_simulator_refuses_vmm_storage_before_any_acl_access(self, platform):
        worker = _make_l2_worker(platform)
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

    @pytest.mark.parametrize(
        ("platform", "runtime", "transport"),
        [
            ("a2a3sim", "tensormap_and_ringbuffer", "mailbox"),
            pytest.param("a2a3sim", "tensormap_and_ringbuffer", None, marks=pytest.mark.direct_mpi),
            pytest.param("a5sim", "host_build_graph", "mpi", marks=pytest.mark.direct_mpi),
        ],
    )
    def test_l3_memory_is_bound_to_its_child_rank(self, platform, runtime, transport, require_mpi):
        from simpler import Worker, WorkerSpec

        if transport != "mailbox":
            require_mpi(native=True, default_mpich=True)

        _sim_binaries(platform, runtime)
        spec = WorkerSpec(
            3,
            children=[
                WorkerSpec(2, name="first", worker_id=25, device_id=3),
                WorkerSpec(2, name="second", worker_id=7, device_id=1),
            ],
        )
        with (
            Worker(spec, transport=transport or "auto", platform=platform, runtime=runtime) as worker,
            _make_l2_worker(platform, runtime) as other,
        ):
            worker.init()
            other.init()
            with pytest.raises(TypeError, match="worker_id"):
                worker.device_memory()
            with pytest.raises(ValueError, match="unknown NEXT_LEVEL"):
                worker.device_memory(worker_id=0)
            with pytest.raises(ValueError, match="direct worker child"):
                worker.device_memory(worker_id=spec.resolve()["first"])

            first = worker.device_memory(worker_id=worker.topology["first"])
            second = worker.device_memory(worker_id=7)
            empty = second.malloc(nbytes=0)
            assert empty.nbytes == 0
            second.free(empty)
            baseline = [worker.committed_device_memory(i) for i in (25, 7)]
            handle = first.malloc(nbytes=13)
            assert handle.nbytes == 13 and handle.owner_worker_id == 25
            assert worker.committed_device_memory(25) >= baseline[0] + 13
            assert worker.committed_device_memory(7) == baseline[1]

            def check_accounting(orch, _args, _config):
                from simpler.task_interface import DataType

                scratch = orch.alloc_child_tensor(7, (4,), DataType.FLOAT32)
                assert scratch.nbytes == 16 and scratch.owner_worker_id == 7
                second.free(scratch)
                for child in orch.topology.workers:
                    assert orch.committed_device_memory(child) == worker.committed_device_memory(child.worker_id)

            worker.run(worker.register(check_accounting, kind="orch"))
            with pytest.raises(ValueError, match="belongs to worker_id 25, selected worker_id 7"):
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
            worker.device_memory(worker_id=handle.owner_worker_id).free(handle)
            with pytest.raises(ValueError):
                first.free(handle)
            assert worker.committed_device_memory(25) == baseline[0]

    def test_l3_raises_not_implemented(self):
        from simpler.worker import Worker

        # Level-3 aggregation is deferred: the facade must refuse rather than
        # silently return a wrong (parent-side, HBM-less) number. Uses the
        # pure parent worker (num_sub_workers=0) — no sim binaries needed.
        worker = Worker(level=3, num_sub_workers=0)
        worker.init()
        try:
            with pytest.raises(NotImplementedError, match="requires at least one chip worker"):
                worker.committed_device_memory()
        finally:
            worker.close()


@pytest.mark.parametrize("lose_reply", [False, True], ids=["before-delivery", "after-release"])
@pytest.mark.direct_mpi
def test_mpi_device_free_retries_the_same_allocation(monkeypatch, lose_reply, require_mpi):
    from simpler.remote_l3_protocol import ControlName
    from simpler.worker import Worker

    require_mpi(native=True, default_mpich=True)
    _sim_binaries("a2a3sim")
    with Worker(level=3, device_ids=[0], num_sub_workers=0, platform="a2a3sim") as worker:
        worker.init()
        memory = worker.device_memory(worker_id=0)
        baseline = worker.committed_device_memory(0)
        buf = memory.malloc(128)
        control = worker._mpi_device_control
        releases = []

        def interrupt_once(rank, command, payload):
            if command == ControlName.FREE_REMOTE_BUFFER:
                releases.append((rank, payload))
                if len(releases) == 1:
                    if lose_reply:
                        control(rank, command, payload)
                    raise RuntimeError("release interrupted")
            return control(rank, command, payload)

        monkeypatch.setattr(worker, "_mpi_device_control", interrupt_once)
        with pytest.raises(RuntimeError, match="release interrupted"):
            memory.free(buf)
        with pytest.raises(ValueError, match="not a live device allocation"):
            worker.copy_to(buf, bytearray(1))
        assert worker.committed_device_memory(0) == baseline + (0 if lose_reply else 128)
        memory.free(buf)
        assert len(releases) == 2 and releases[0] == releases[1]
        assert worker.committed_device_memory(0) == baseline
        with pytest.raises(ValueError, match="not a live device allocation"):
            memory.free(buf)
