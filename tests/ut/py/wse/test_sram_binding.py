# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""WSE SRAM identity, batch validation and ownership across Worker sessions."""

import gc
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import patch

import pytest
from simpler import Worker
from simpler.buffer import AccessMode, BufferDescriptor
from simpler.task_interface import DataType
from simpler.worker import RunReclamationUnconfirmed
from simpler.wse import SramBinding, exclusive


@pytest.fixture
def worker():
    with Worker(level=3, platform="wsesim", runtime="host_build_graph", device_ids=[0], num_sub_workers=0) as instance:
        instance.init()
        yield instance


def allocate(memory, size):
    return memory.alloc_local([2], shape=(size,), dtype=DataType.UINT8)[0]


def test_raw_submit_can_observe_partial_upload(worker):
    """Raw Worker clients do not participate in WSE ownership."""
    target = allocate(worker.device_memory(worker_id=0), 2)
    host = worker.create_buffer(4)
    observed = []

    def snapshot(orch, args, config):
        worker.copy_from(host, target, nbytes=2)
        observed.append(bytes(host.shm.buf[:2]))

    try:
        host.shm.buf[:] = b"ABCD"
        worker.copy_to(target, host, nbytes=2)
        worker.copy_to(target, host, src_offset=2, nbytes=1)
        with ThreadPoolExecutor(1) as pool:
            pool.submit(worker.submit, snapshot).result(timeout=30).wait(timeout=30)
        assert observed == [b"CB"]
    finally:
        worker.release_buffer(host)


def writable(binding, address, size):
    return binding.view(address.tensor((size,), DataType.UINT8), child=0, core=2, address=address)


def test_sram_view_keeps_original_allocation_and_strides(worker):
    memory = worker.device_memory(worker_id=0)
    window = memory.get_base_addr(coreid=2)
    allocate(memory, 512)
    allocation = allocate(memory, 64)
    tensor = (allocation + 12).tensor((2, 3), DataType.BFLOAT16, strides=(8, 1), byte_offset=4)
    with SramBinding(worker) as binding:
        view = binding.view(tensor, child=0, core=2)
        assert view.window.identity == window.identity != allocation.identity
        assert view.tensor.buffer.identity == allocation.identity
        assert view.tensor.byte_offset == 16
        assert tuple(view.tensor.strides) == (8, 1)
        assert (view.base, view.offset) == (window.base + 528, 528)
        assert (view.nbytes, view.span) == (12, 22)
        binding.protect(view)
    binding.close()
    memory.free_local([allocation])


def test_stale_tensor_rejected_after_address_reuse(worker):
    memory = worker.device_memory(worker_id=0)
    allocation = allocate(memory, 64)
    old = allocation.tensor((64,), DataType.UINT8)
    base = allocation.base
    with SramBinding(worker) as ready:
        ready.view(old, child=0, core=2)
    ready.launch(worker, lambda *_: None).wait(timeout=30)
    memory.free_local([allocation])
    replacement = allocate(memory, 64)
    assert replacement.base == base and replacement.identity != old.buffer.identity
    with patch.object(worker, "submit", wraps=worker.submit) as submits:
        with pytest.raises(ValueError):
            ready.launch(worker, lambda *_: None)
        submits.assert_not_called()
    with pytest.raises(ValueError), SramBinding(worker) as binding:
        binding.view(old, child=0, core=2)


def test_reject_foreign_identity_even_at_local_address(worker):
    with Worker(level=3, platform="wsesim", runtime="host_build_graph", device_ids=[1], num_sub_workers=0) as other:
        other.init()
        foreign = allocate(other.device_memory(worker_id=0), 64)
        local = allocate(worker.device_memory(worker_id=0), 64)
        d = local.tensor((64,), DataType.UINT8).buffer
        alias = BufferDescriptor(
            foreign.identity, d.address_space, d.access, d.backend_kind, d.nbytes, d.body, d.owner_worker_path_id
        )
        with SramBinding(other) as first, SramBinding(worker) as second:
            writable(first, foreign, 64)
            writable(second, local, 64)
            with pytest.raises(ValueError):
                second.view(alias.tensor((64,), DataType.UINT8), child=0, core=2)
        first.close()
        second.close()


@pytest.mark.parametrize("access", [AccessMode.READ, AccessMode.WRITE])
def test_cannot_elevate_tensor_permissions(worker, access):
    target = allocate(worker.device_memory(worker_id=0), 64)
    d = target.tensor((64,), DataType.UINT8).buffer
    restricted = BufferDescriptor(
        d.identity, d.address_space, access, d.backend_kind, d.nbytes, d.body, d.owner_worker_path_id
    )
    with pytest.raises(ValueError), SramBinding(worker) as binding:
        tensor = restricted.tensor((64,), DataType.UINT8)
        view = binding.view(tensor, child=0, core=2, address=target if access == AccessMode.READ else None)
        if access == AccessMode.READ:
            binding.zero(view)
        else:
            binding.protect(view)


@pytest.fixture
def slab(worker):
    memory = worker.device_memory(worker_id=0)
    allocation = allocate(memory, 64)
    host = worker.create_buffer(64)
    try:
        host.shm.buf[:] = bytes(range(64))
        worker.copy_to(allocation, host)

        def read():
            worker.copy_from(host, allocation)
            return bytes(host.shm.buf)

        yield allocation, read
    finally:
        worker.release_buffer(host)


@pytest.mark.parametrize(
    "error",
    ["duplicate", "runtime", "borrowed", "protected", "parent", "mismatched", "strided", "oversized", "readonly"],
)
def test_invalid_tail_rejected_before_first_copy(worker, slab, error):
    allocation, read = slab
    root = worker.device_memory(worker_id=0).get_base_addr(coreid=2)
    assert root.base == allocation.base and root.identity != allocation.identity
    with patch.object(worker, "copy_to", wraps=worker.copy_to) as copies:
        with pytest.raises(ValueError), SramBinding(worker) as binding:
            binding.write(writable(binding, allocation + 8, 8), b"abcdefgh")
            if error == "duplicate":
                binding.zero(writable(binding, allocation + 8, 8))
            elif error == "runtime":
                binding.runtime_write(writable(binding, allocation + 15, 8))
            elif error == "borrowed":
                binding.view((root + 15).tensor((1,), DataType.UINT8), child=0, core=2)
            elif error == "protected":
                binding.protect(writable(binding, allocation + 4, 5))
            elif error == "parent":
                binding.zero(writable(binding, root + 32, 8))
            elif error == "mismatched":
                tensor = (allocation + 24).tensor((4,), DataType.UINT8)
                binding.zero(binding.view(tensor, child=0, core=2, address=root + 24))
            elif error == "strided":
                tensor = (allocation + 32).tensor((2, 3), DataType.BFLOAT16, strides=(8, 1))
                binding.write(binding.view(tensor, child=0, core=2, address=allocation + 32), bytes(12))
            elif error == "oversized":
                binding.write(writable(binding, allocation + 62, 2), b"abc")
            else:
                binding.zero(binding.view((allocation + 24).tensor((4,), DataType.UINT8), child=0, core=2))
        copies.assert_not_called()
    assert read() == bytes(range(64))
    with exclusive(worker):
        worker.device_memory(worker_id=0).free_local([allocation])


def test_previous_window_input_and_allocation_padding_stay_protected(worker):
    memory = worker.device_memory(worker_id=0)
    root = memory.get_base_addr(coreid=2)
    allocate(memory, 17)
    with pytest.raises(ValueError), SramBinding(worker) as binding:
        binding.runtime_write(writable(binding, root + 127, 2))
    tensor = (root + 256).tensor((16,), DataType.UINT8)
    memory.bind_input(tensor, shape=(16,), dtype=DataType.UINT8)
    for offset in (127, 256, 271):
        with pytest.raises(ValueError), SramBinding(worker) as binding:
            binding.zero(writable(binding, root + offset, 1))
    with SramBinding(worker) as binding:
        binding.zero(writable(binding, root + 128, 128))
        binding.zero(writable(binding, root + 272, 1))
    binding.close()


@pytest.mark.parametrize("writable_gm", [False, True], ids=["borrow", "write"])
def test_missing_core_does_not_select_global_memory(worker, slab, writable_gm):
    allocation, read = slab
    gm = worker.device_memory(worker_id=0).get_base_addr(memory="global")
    tensor = gm.tensor((8,), DataType.UINT8)
    with patch.object(worker, "copy_to", wraps=worker.copy_to) as copies:
        with pytest.raises(ValueError), SramBinding(worker) as binding:
            binding.write(writable(binding, allocation, 8), b"abcdefgh")
            view = binding.view(
                tensor,
                child=0,
                core=None,  # pyright: ignore[reportArgumentType]
                address=gm if writable_gm else None,
            )
            if writable_gm:
                binding.zero(view)
        copies.assert_not_called()
    assert read() == bytes(range(64))


def test_wrong_core_and_global_memory_rejected(worker):
    memory = worker.device_memory(worker_id=0)
    for address in (memory.get_base_addr(coreid=3), memory.get_base_addr(memory="global")):
        with pytest.raises(ValueError), SramBinding(worker) as binding:
            binding.view(address.tensor((4,), DataType.UINT8), child=0, core=2)


def test_second_transfer_failure_cleans_up_and_retries_the_whole_batch(worker, slab):
    allocation, read = slab
    memory = worker.device_memory(worker_id=0)
    owned_allocations = []
    batch = SramBinding(worker)
    staging = []
    copy_to = worker.copy_to

    def fail_second(dst, src, **kwargs):
        staging.append(src)
        if len(staging) == 2:
            raise OSError("SRAM transfer failure")
        copy_to(dst, src, **kwargs)

    def prepare(binding):
        with binding:
            owned = allocate(memory, 128)
            owned_allocations.append(owned)
            binding.callback(memory.free_local, [owned])
            binding.write(writable(binding, allocation, 4), b"abcd")
            binding.zero(writable(binding, allocation + 4, 4))
            binding.write(writable(binding, allocation + 8, 4), b"efgh")

    with patch.object(worker, "submit", wraps=worker.submit) as submits:
        with patch.object(worker, "copy_to", fail_second), pytest.raises(OSError, match="SRAM transfer failure"):
            prepare(batch)
        with pytest.raises(RuntimeError):
            batch.launch(worker, lambda *_: None)
        submits.assert_not_called()
    assert len(staging) == 2 and all(buffer.closed for buffer in staging)
    assert read() == b"abcd" + bytes(range(4, 64))
    with pytest.raises(ValueError):
        owned_allocations[0].tensor((1,), DataType.UINT8)

    host = worker.create_buffer(4)
    try:
        host.shm.buf[:] = b"XXXX"
        worker.copy_to(allocation, host)
    finally:
        worker.release_buffer(host)
    retry = SramBinding(worker)
    prepare(retry)
    assert read() == b"abcd" + bytes(4) + b"efgh" + bytes(range(12, 64))
    retry.launch(worker, lambda *_: None).wait(timeout=30)
    retry.close()
    memory.free_local([allocation])


def test_abandon_before_launch_and_replace_after_wait(worker, slab):
    allocation, read = slab
    memory = worker.device_memory(worker_id=0)
    owned = allocate(memory, 64)
    with SramBinding(worker) as abandoned:
        abandoned.callback(memory.free_local, [owned])
        abandoned.write(writable(abandoned, allocation, 2), b"AB")
    abandoned.close()
    with pytest.raises(ValueError):
        owned.tensor((1,), DataType.UINT8)
    assert read()[:2] == b"AB"

    indirect = allocate(memory, 64)
    with patch.object(worker, "copy_to", wraps=worker.copy_to) as copies, SramBinding(worker) as first:
        first.retain(first.view(indirect.tensor((64,), DataType.UINT8), child=0, core=2))
    copies.assert_not_called()

    def root(*args):
        with pytest.raises(RuntimeError, match="in-flight"):
            memory.free_local([indirect])

    for _ in range(2):
        handle = first.launch(worker, root)
        with pytest.raises(RuntimeError, match="in-flight"):
            memory.free_local([indirect])
        handle.wait(timeout=30)
    memory.free_local([indirect])
    with SramBinding(worker) as replacement:
        replacement.zero(writable(replacement, allocation, 2))
    for stale in (abandoned, first):
        with pytest.raises(RuntimeError):
            stale.launch(worker, lambda *_: None)
        stale.close()
    assert read() == bytes(2) + bytes(range(2, 64))
    replacement.close()
    memory.free_local([allocation])


def test_failed_graph_construction_releases_binding(worker):
    released = []

    def fail(*args):
        raise ValueError("invalid graph")

    with SramBinding(worker) as binding:
        binding.callback(released.append, "resource")
    with pytest.raises(ValueError, match="invalid graph"):
        binding.launch(worker, fail)
    assert released == ["resource"]
    with exclusive(worker):
        worker.submit(lambda *_: None).wait(timeout=30)


def test_unconfirmed_cancellation_blocks_handoff_even_without_run_handle(worker):
    released = []

    def unsettled(graph, *, completion_callback):
        error = ValueError("invalid graph")
        completion_callback(RunReclamationUnconfirmed(error))
        raise error

    with SramBinding(worker) as binding:
        binding.callback(released.append, "resource")
    with patch.object(worker, "submit", unsettled), pytest.raises(ValueError, match="invalid graph"):
        binding.launch(worker, lambda *_: None)
    assert released == []
    with pytest.raises(RuntimeError):
        binding.close()
    del binding
    gc.collect()
    with pytest.raises(RuntimeError), exclusive(worker):
        pytest.fail("unconfirmed cancellation allowed handoff")
    assert released == []


def test_exclusion_during_transfer_and_before_launch(worker, slab):
    allocation, read = slab
    memory = worker.device_memory(worker_id=0)
    uploaded, resume = Event(), Event()
    copy_to = worker.copy_to
    binding = SramBinding(worker)

    def copy_and_pause(dst, src, **kwargs):
        copy_to(dst, src, **kwargs)
        if not uploaded.is_set():
            uploaded.set()
            assert resume.wait(30)

    def prepare():
        with binding:
            binding.write(writable(binding, allocation, 4), b"ABCD")
            binding.write(writable(binding, allocation + 4, 4), b"EFGH")

    def compete():
        with pytest.raises(RuntimeError), SramBinding(worker):
            pytest.fail("concurrent prepare entered")
        admitted = []
        for operation in (
            lambda: memory.free_local([allocation]),
            lambda: worker.submit(lambda *_: None),
            worker.close,
        ):
            with pytest.raises(RuntimeError), exclusive(worker):
                admitted.append(operation)
                operation()
        assert not admitted

    with ThreadPoolExecutor(1) as pool, patch.object(worker, "copy_to", copy_and_pause):
        prepared = pool.submit(prepare)
        try:
            assert uploaded.wait(30)
            compete()
            with pytest.raises(RuntimeError):
                binding.launch(worker, lambda *_: None)
            with pytest.raises(RuntimeError):
                binding.close()
        finally:
            resume.set()
            prepared.result(timeout=30)
        compete()
    assert read() == b"ABCDEFGH" + bytes(range(8, 64))
    binding.launch(worker, lambda *_: None).wait(timeout=30)
    with exclusive(worker):
        memory.free_local([allocation])
