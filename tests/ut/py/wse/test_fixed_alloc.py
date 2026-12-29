# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""URMA uses explicit ordinary GM offsets and the existing SRAM allocator."""

import os

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.scene_helpers import build_callable


@pytest.fixture
def worker():
    with Worker(WorkerSpec(2, device_id=0), platform="wsesim", runtime="host_build_graph") as instance:
        instance.init()
        yield instance


def test_gm_urma_view_is_an_ordinary_fixed_offset(worker):
    memory = worker.device_memory()
    root = memory.get_base_addr(memory="global")
    first = memory.urma_alloc("global", offset=128, shape=(73,), dtype=DataType.UINT8)
    alias = memory.urma_alloc("global", offset=192, shape=(129,), dtype=DataType.UINT8)
    assert first.base == root.base + 128
    assert first.nbytes == root.nbytes - 128
    assert alias.base == root.base + 192
    # Unlike SRAM allocation, a GM view retains the root storage identity.
    assert root.identity == first.identity == alias.identity
    assert first.l2_addr == root.l2_addr + 128
    assert alias.tensor((129,), DataType.UINT8).buffer.identity == root.identity
    assert not worker._fixed_allocations
    assert not worker._fixed_by_window

    # Explicit offset views may legally name overlapping storage. The caller,
    # not the URMA wrapper, manages GM lifetime and layout.
    buffer = worker.create_buffer(8)
    try:
        buffer.shm.buf[:8] = bytes(range(8))
        worker.copy_to(first + 64, buffer)
        worker.copy_from(buffer, alias)
        assert bytes(buffer.host_view()) == bytes(range(8))
    finally:
        worker.release_buffer(buffer)
    memory.urma_free(first)
    memory.urma_free(alias)
    again = memory.urma_alloc("global", offset=128, shape=(73,), dtype=DataType.UINT8)
    assert (again.base, again.identity) == (first.base, first.identity)
    assert again.tensor((73,), DataType.UINT8).buffer.identity == root.identity
    assert first.tensor((73,), DataType.UINT8).buffer.identity == root.identity
    memory.urma_free(again)


def test_urma_free_explicit_home_gm_alias_without_default_lookup(worker, monkeypatch):
    memory = worker.device_memory()
    address = memory.get_base_addr(memory="global", deviceid=0) + 4
    roots = dict(worker._fixed_windows)
    assert (0, -1, -1) not in roots
    assert (0, -1, 0) in roots

    def unexpected_mapping(*_args, **_kwargs):
        pytest.fail("GM view release must not query or create native mappings")

    monkeypatch.setattr(worker, "_query_fixed_memory_window", unexpected_mapping)
    memory.urma_free(address)
    assert worker._fixed_windows == roots
    assert address.tensor((1,), DataType.UINT32).buffer.identity == address.identity


def test_fixed_gm_extent_and_selector_validation(worker):
    memory = worker.device_memory()
    root = memory.get_base_addr(memory="global")
    # A large legal GM view does not consume a managed allocation cursor.
    full_shape = (root.nbytes // 128, 128)
    assert root.nbytes % 128 == 0
    whole = memory.urma_alloc("global", offset=0, shape=full_shape, dtype=DataType.UINT8)
    last = memory.urma_alloc("global", offset=root.nbytes - 1, shape=(1,), dtype=DataType.UINT8)
    assert (whole.base, whole.nbytes) == (root.base, root.nbytes)
    assert last.base == root.base + root.nbytes - 1
    for invalid in (
        {"memory": "global", "coreid": 2, "offset": 0, "shape": (1,)},
        {"memory": "local", "shape": (1,)},
        {"memory": "local", "coreid": -1, "shape": (1,)},
        {"memory": "local", "coreid": True, "shape": (1,)},
        {"memory": "local", "coreid": 2, "offset": 0, "shape": (1,)},
        {"memory": "batcher", "shape": (1,)},
        {"memory": "global", "shape": (1,)},
        {"memory": "global", "offset": -1, "shape": (1,)},
        {"memory": "global", "offset": True, "shape": (1,)},
        {"memory": "global", "offset": 0, "shape": (0,)},
        {"memory": "global", "offset": 0, "shape": (True,)},
        {"memory": "global", "offset": root.nbytes, "shape": (1,)},
        {"memory": "global", "offset": root.nbytes - 1, "shape": (2,)},
    ):
        with pytest.raises((ValueError, TypeError)):
            memory.urma_alloc(dtype=DataType.UINT8, **invalid)
    with pytest.raises(ValueError):
        memory.urma_alloc("global", offset=1, shape=(1,), dtype=DataType.UINT32)
    memory.urma_free(whole)
    memory.urma_free(last)
    assert not worker._fixed_allocations


def test_urma_alloc_requires_logical_directory_before_mapping_or_allocating():
    # A standalone native Device outside the L3 high-16-bit encoding remains
    # usable for ordinary fixed memory but has no WSE logical directory.
    with Worker(WorkerSpec(2, device_id=1 << 16), platform="wsesim", runtime="host_build_graph") as worker:
        worker.init()
        memory = worker.device_memory()
        initial_windows = dict(worker._fixed_windows)
        assert not worker._fixed_global_windows

        for operands in ({"memory": "local", "coreid": 2}, {"memory": "global", "offset": 128}):
            with pytest.raises(ValueError, match="WSE global address region is not available"):
                memory.urma_alloc(shape=(16,), dtype=DataType.UINT8, **operands)
            assert worker._fixed_windows == initial_windows
            assert not worker._fixed_allocations
            assert not worker._fixed_by_window

        # The original native path is still available, including real allocation,
        # copying into native GM/SRAM and freeing the exact SRAM reservation.
        gm = memory.get_base_addr(memory="global") + 128
        sram = memory.alloc_local([2], shape=(16,), dtype=DataType.UINT8)[0]
        buffer = worker.create_buffer(16)
        try:
            for index, address in enumerate((gm, sram)):
                assert address.base > 0
                with pytest.raises(NotImplementedError, match="no WSE global address"):
                    _ = address.l2_addr
                buffer.shm.buf[:16] = bytes([index + 73]) * 16
                worker.copy_to(address, buffer)
                buffer.shm.buf[:16] = bytes(16)
                worker.copy_from(buffer, address)
                assert bytes(buffer.host_view()) == bytes([index + 73]) * 16
        finally:
            worker.release_buffer(buffer)
            memory.free_local([sram])
        assert not worker._fixed_allocations
        assert not worker._fixed_by_window


def test_sram_urma_and_legacy_alloc_local_share_ledger(worker):
    memory = worker.device_memory()
    root = memory.get_base_addr(coreid=2)
    legacy = memory.alloc_local([2], shape=(1,), dtype=DataType.UINT8)[0]
    ordinary = memory.urma_alloc("local", coreid=2, shape=(129,), dtype=DataType.UINT8)
    last = memory.urma_alloc("local", coreid=2, shape=(73,), dtype=DataType.UINT8)
    assert legacy.base == root.base and legacy.nbytes == 1
    assert ordinary.base == root.base + 128 and ordinary.nbytes == 129
    assert last.base == root.base + 384 and last.nbytes == 73
    old_base, old_identity = ordinary.base, ordinary.identity
    stale = ordinary.tensor((129,), DataType.UINT8)
    with pytest.raises(ValueError):
        ordinary.tensor((130,), DataType.UINT8)
    with pytest.raises(ValueError):
        memory.urma_free(ordinary + 1)
    with pytest.raises(ValueError):
        memory.urma_free(root)
    with pytest.raises(MemoryError):
        memory.urma_alloc("local", coreid=2, shape=(root.nbytes,), dtype=DataType.UINT8)
    memory.free_local([ordinary])
    replacement = memory.urma_alloc("local", coreid=2, shape=(129,), dtype=DataType.UINT8)
    assert replacement.base == old_base and replacement.identity != old_identity
    with pytest.raises(ValueError):
        memory.bind_input(stale, shape=(129,), dtype=DataType.UINT8)
    with pytest.raises(ValueError):
        memory.urma_free(ordinary)
    memory.urma_free(legacy)
    memory.free_local([last])
    memory.urma_free(replacement)
    assert not worker._fixed_by_window


def test_sram_urma_alloc_avoids_bound_pitched_raw_view(worker):
    memory = worker.device_memory()
    root = memory.get_base_addr(coreid=2)
    view = (root + 100).tensor((2,), DataType.UINT8, strides=(100,))
    memory.bind_input(view, shape=(2,), dtype=DataType.UINT8, strides=(100,))
    reservation = memory.urma_alloc("local", coreid=2, shape=(128,), dtype=DataType.UINT8)
    # Both endpoints and the stride gap of [100, 201) are protected.
    assert reservation.base == root.base + 256
    memory.urma_free(reservation)


@pytest.fixture(scope="module")
def gated_program(tmp_path_factory):
    directory = tmp_path_factory.mktemp("fixed_alloc_gate")
    (directory / "orchestration.cpp").write_text(r"""
#include "orchestration_api.h"
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 2}; }
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    CoreTaskArgs task;
    task.add_inout(args.tensor(0).ref());
    task.add_scalar(args.scalar(0));
    task.launch_spec.set_block_num(1);
    rt_submit_wse_task(0, task, {.thread_num = 1, .placement = {{2, {0}}}});
}
""")
    (directory / "gate.cpp").write_text(r"""
#include "tensor.h"
#include <poll.h>
#include <stdexcept>
extern "C" void kernel_entry(int64_t *args) {
    pollfd gate{static_cast<int>(args[1]), POLLIN, 0};
    if (poll(&gate, 1, 30000) != 1) throw std::runtime_error("fixed allocation gate timed out");
    const auto &view = *reinterpret_cast<const Tensor *>(args[0]);
    auto *data = reinterpret_cast<uint8_t *>(view.buffer.addr) + view.start_offset;
    data[0] = 42;
}
""")
    return build_callable(
        "wsesim", directory, "orchestration.cpp", [D.INOUT, D.SCALAR], [("gate.cpp", [D.INOUT, D.SCALAR])]
    )


def test_urma_gm_and_sram_liveness(worker, gated_program):
    memory = worker.device_memory()
    handle = worker.register(gated_program)
    gm = memory.urma_alloc("global", offset=64, shape=(64,), dtype=DataType.UINT8)
    sram = memory.urma_alloc("local", coreid=2, shape=(64,), dtype=DataType.UINT8)

    for address in (gm, sram):
        read_fd, write_fd = os.pipe()
        try:
            args = TaskArgs()
            args.add_tensor(address.tensor((64,), DataType.UINT8), TensorArgType.INOUT)
            args.add_scalar(read_fd)
            run = worker.submit(handle, args)
            try:
                with pytest.raises(RuntimeError, match="in-flight"):
                    memory.urma_free(address)
            finally:
                os.write(write_fd, b"x")
                run.wait(timeout=30)
        finally:
            os.close(read_fd)
            os.close(write_fd)
        memory.urma_free(address)
    # Released GM remains an ordinary view; released SRAM identity is revoked.
    assert gm.tensor((64,), DataType.UINT8).buffer.identity == memory.get_base_addr(memory="global").identity
    with pytest.raises(ValueError):
        sram.tensor((64,), DataType.UINT8)


def test_two_devices_own_independent_fixed_gm_views():
    devices = [1, 3]
    with Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform="wsesim",
        runtime="host_build_graph",
        transport="mailbox",
    ) as worker:
        worker.init()
        memories = [worker.device_memory(worker_id=rank) for rank in (0, 1)]
        left = memories[0].urma_alloc("global", offset=128, shape=(16,), dtype=DataType.UINT8)
        right = memories[1].urma_alloc("global", offset=128, shape=(16,), dtype=DataType.UINT8)
        assert left.identity != right.identity
        assert left.l2_addr == right.l2_addr
        assert (left.global_addr >> 48, right.global_addr >> 48) == tuple(devices)
        with pytest.raises(ValueError):
            memories[1].urma_free(left)
        with pytest.raises(ValueError):
            memories[0].urma_free(right)
        buffer = worker.create_buffer(16)
        try:
            for rank, address in enumerate((left, right)):
                buffer.shm.buf[:16] = bytes([rank + 1]) * 16
                worker.copy_to(address, buffer)
            for rank, address in enumerate((left, right)):
                worker.copy_from(buffer, address)
                assert bytes(buffer.host_view()) == bytes([rank + 1]) * 16
        finally:
            worker.release_buffer(buffer)
        memories[0].urma_free(left)
        memories[1].urma_free(right)
