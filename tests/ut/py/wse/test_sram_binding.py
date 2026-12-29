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
from contextlib import contextmanager
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import pytest
from simpler import Worker, WorkerSpec
from simpler.buffer import AccessMode, BufferDescriptor
from simpler.task_interface import DataType, RunPreparationRefused, TaskArgs, TensorArgType
from simpler.worker import RunReclamationUnconfirmed
from simpler.wse import SramBinding, exclusive, sram_init


@pytest.fixture
def worker():
    with Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=0)]), platform="wsesim", runtime="host_build_graph"
    ) as instance:
        instance.init()
        yield instance


def allocate(memory, size):
    return memory.alloc_local([2], shape=(size,), dtype=DataType.UINT8)[0]


def writable(binding, address, size):
    return binding.view(address.tensor((size,), DataType.UINT8), child=0, core=2, address=address)


def test_sram_view_keeps_original_allocation_and_strides():
    spec = WorkerSpec(3, children=[WorkerSpec(2, worker_id=25, device_id=0), WorkerSpec(2, worker_id=7, device_id=1)])
    with Worker(spec, platform="wsesim", runtime="host_build_graph") as worker:
        worker.init()
        memory = worker.device_memory(worker_id=25)
        window = memory.get_base_addr(coreid=2)
        allocate(memory, 512)
        allocation = allocate(memory, 64)
        assert window.global_addr == memory.get_global_addr(coreid=2)
        assert window.l2_addr == memory.get_l2_addr(coreid=2)
        assert allocation.global_addr - window.global_addr == allocation.base - window.base
        assert allocation.l2_addr - window.l2_addr == allocation.base - window.base
        assert (allocation + 12).global_addr == allocation.global_addr + 12
        assert (allocation + 12).l2_addr == allocation.l2_addr + 12
        assert (allocation + 12).base == allocation.base + 12
        with pytest.raises(ValueError):
            _ = (allocation + allocation.nbytes).global_addr
        with pytest.raises(ValueError):
            _ = (allocation + allocation.nbytes).l2_addr
        with patch.object(worker, "_query_fixed_memory_window", side_effect=AssertionError("native mapping")):
            remote = memory.get_global_addr(coreid=2, deviceid=1)
            assert remote >> 48 == 1
            assert remote & ((1 << 48) - 1) == window.global_addr
            assert memory.get_l2_addr(coreid=2, deviceid=1) == window.l2_addr
            with pytest.raises(ValueError):
                memory.get_global_addr(coreid=2, deviceid=9)
            with pytest.raises(ValueError):
                memory.get_l2_addr(coreid=2, deviceid=9)
        tensor = (allocation + 12).tensor((2, 3), DataType.BFLOAT16, strides=(8, 1), byte_offset=4)
        with SramBinding(worker) as binding:
            view = binding.input(tensor, child=25, core=2)
            assert (view.child, view.device) == (25, 0)
            binding.indirect_input(view)
            assert view.window.identity == window.identity != allocation.identity
            assert view.tensor.buffer.identity == allocation.identity
            assert view.tensor.byte_offset == 16
            assert tuple(view.tensor.strides) == (8, 1)
            assert (view.base, view.offset) == (window.base + 528, 528)
            assert (view.nbytes, view.span) == (12, 22)
        binding.launch(lambda *_: None).wait(timeout=30)
        binding.close()
        memory.free_local([allocation])


def test_child_plans_keep_real_worker_ids_and_reject_sibling_views():
    spec = WorkerSpec(3, children=[WorkerSpec(2, worker_id=25, device_id=0), WorkerSpec(2, worker_id=7, device_id=1)])
    with Worker(spec, platform="wsesim", runtime="host_build_graph") as worker:
        worker.init()
        with SramBinding(worker) as binding:
            plans = {node.worker_id: binding.for_child(node) for node in worker.topology.workers}
            memory = plans[7].worker.device_memory()
            available = memory.largest_local_block(2)
            prefix = allocate(memory, 1)
            binding.callback(memory.free_local, [prefix])
            address = allocate(memory, 128)
            binding.callback(memory.free_local, [address])
            assert memory.largest_local_block(2) == available - 256
            restored, origin, offset, reserved = memory.local_allocations()[address.identity]
            assert (origin, offset, reserved) == (memory.get_base_addr(coreid=2).identity, 128, 128)
            assert (restored.identity, restored.base) == (address.identity, address.base)
            assert restored.global_addr == address.global_addr == memory.get_global_addr(coreid=2) + offset
            assert (restored + 12).l2_addr == address.l2_addr + 12
            assert address.identity not in worker.device_memory(worker_id=25).local_allocations()
            view = writable(plans[7], restored, 128)
            assert (view.worker_id, view.device) == (7, 1)
            with pytest.raises(ValueError, match="another chip"):
                plans[25].workspace(view, data=0)
            plans[7].workspace(view, data=0)
        binding.launch(lambda *_: None).wait(timeout=30)
        binding.close()
        assert memory.largest_local_block(2) == available


def test_stale_tensor_rejected_after_address_reuse(worker):
    memory = worker.device_memory(worker_id=0)
    allocation = allocate(memory, 64)
    old = allocation.tensor((64,), DataType.UINT8)
    base = allocation.base
    with SramBinding(worker) as ready:
        ready.input(old, child=0, core=2)
    ready.launch(lambda *_: None).wait(timeout=30)
    memory.free_local([allocation])
    replacement = allocate(memory, 64)
    assert replacement.base == base and replacement.identity != old.buffer.identity
    with patch.object(worker, "submit", wraps=worker.submit) as submits:
        with pytest.raises(ValueError):
            ready.launch(lambda *_: None)
        submits.assert_not_called()
    with pytest.raises(ValueError), SramBinding(worker) as binding:
        binding.input(old, child=0, core=2)


def test_reject_foreign_identity_even_at_local_address(worker):
    with Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=1)]), platform="wsesim", runtime="host_build_graph"
    ) as other:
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
                second.input(alias.tensor((64,), DataType.UINT8), child=0, core=2)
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
        if access == AccessMode.READ:
            binding.output(tensor, child=0, core=2, address=target, data=0)
        else:
            binding.input(tensor, child=0, core=2)


@pytest.fixture
def slab(worker):
    memory = worker.device_memory(worker_id=0)
    allocation = allocate(memory, 64)
    host = worker.create_buffer(64)
    try:
        host.host_view()[:] = bytes(range(64))
        worker.copy_to(allocation, host)

        def read():
            worker.copy_from(host, allocation)
            return bytes(host.host_view())

        yield allocation, read
    finally:
        worker.release_buffer(host)


def test_neutral_view_allows_initialized_slices_and_delayed_roles(worker, slab):
    allocation, read = slab
    with SramBinding(worker) as binding:
        frame = writable(binding, allocation, 64)
        binding.indirect_input(frame)
        source = writable(binding, allocation + 4, 3)
        binding.indirect_input(source)
        scratch = writable(binding, allocation + 7, 2)
        assert binding.input(source, data=b"abc") is source
        assert binding.workspace(scratch, data=0) is scratch
        target = allocation + 16
        out = binding.output(target.tensor((2,), DataType.UINT8), child=0, core=2, address=target, data=b"XY")
        assert out.base == frame.base + 16
        with pytest.raises(ValueError, match="already has a role"):
            binding.output(source)
        with pytest.raises(ValueError, match="placement"):
            binding.input(frame, child=0)
    assert read() == bytes(range(4)) + b"abc" + bytes(2) + bytes(range(9, 16)) + b"XY" + bytes(range(18, 64))
    binding.close()
    with SramBinding(worker) as other:
        with pytest.raises(ValueError):
            other.workspace(frame)
        with pytest.raises(ValueError):
            other.indirect_input(source)
    other.close()


def test_role_initialization_only_writes_the_declared_bytes(worker, slab):
    allocation, read = slab
    with SramBinding(worker) as binding:
        for i, role in enumerate((binding.input, binding.output, binding.workspace)):
            base = allocation + 8 * i
            role(writable(binding, base, 2), data=0)
            role(writable(binding, base + 2, 2), data=b"xy")
            role(writable(binding, base + 4, 4))
    expected = bytearray(range(64))
    for offset in (0, 8, 16):
        expected[offset : offset + 4] = b"\x00\x00xy"
    assert read() == expected
    binding.close()


def test_roles_require_writable_storage_and_exact_initializers(worker, slab):
    allocation, read = slab
    tensor = allocation.tensor((4,), DataType.UINT8)
    with SramBinding(worker) as binding:
        for role in (binding.output, binding.workspace):
            with pytest.raises(ValueError):
                role(tensor, child=0, core=2)
        for data in (1, False, 0.0, bytearray(4)):
            with pytest.raises((TypeError, ValueError)):
                binding.input(
                    tensor,
                    child=0,
                    core=2,
                    address=allocation,
                    data=data,  # pyright: ignore[reportArgumentType]
                )
    assert read() == bytes(range(64))
    binding.close()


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
            binding.input(writable(binding, allocation + 8, 8), data=b"abcdefgh")
            if error == "duplicate":
                binding.workspace(writable(binding, allocation + 8, 8), data=0)
            elif error == "runtime":
                binding.output(writable(binding, allocation + 15, 8))
            elif error == "borrowed":
                binding.input((root + 15).tensor((1,), DataType.UINT8), child=0, core=2)
            elif error == "protected":
                binding.input(writable(binding, allocation + 4, 5))
            elif error == "parent":
                binding.workspace(writable(binding, root + 32, 8), data=0)
            elif error == "mismatched":
                tensor = (allocation + 24).tensor((4,), DataType.UINT8)
                binding.workspace(tensor, child=0, core=2, address=root + 24, data=0)
            elif error == "strided":
                tensor = (allocation + 32).tensor((2, 3), DataType.BFLOAT16, strides=(8, 1))
                binding.input(tensor, child=0, core=2, address=allocation + 32, data=bytes(12))
            elif error == "oversized":
                binding.input(writable(binding, allocation + 62, 2), data=b"abc")
            else:
                binding.input((allocation + 24).tensor((4,), DataType.UINT8), child=0, core=2, data=0)
        copies.assert_not_called()
    assert read() == bytes(range(64))
    with exclusive(worker):
        worker.device_memory(worker_id=0).free_local([allocation])


def test_nested_protection_and_adjacent_writes(worker, slab):
    allocation, read = slab
    with pytest.raises(ValueError), SramBinding(worker) as invalid:
        invalid.input(writable(invalid, allocation, 16))
        invalid.input(writable(invalid, allocation + 2, 2))
        invalid.workspace(writable(invalid, allocation + 15, 2), data=0)
    assert read() == bytes(range(64))
    with SramBinding(worker) as valid:
        valid.input(writable(valid, allocation, 16))
        valid.input(writable(valid, allocation + 2, 2))
        valid.workspace(writable(valid, allocation + 18, 3), data=0)
        valid.input(writable(valid, allocation + 16, 2), data=b"AB")
    assert read() == bytes(range(16)) + b"AB" + bytes(3) + bytes(range(21, 64))
    valid.close()


def test_previous_window_input_and_allocation_padding_stay_protected(worker):
    memory = worker.device_memory(worker_id=0)
    root = memory.get_base_addr(coreid=2)
    allocate(memory, 17)
    with pytest.raises(ValueError), SramBinding(worker) as binding:
        binding.output(writable(binding, root + 127, 2))
    tensor = (root + 256).tensor((16,), DataType.UINT8)
    memory.bind_input(tensor, shape=(16,), dtype=DataType.UINT8)
    for offset in (127, 256, 271):
        with pytest.raises(ValueError), SramBinding(worker) as binding:
            binding.workspace(writable(binding, root + offset, 1), data=0)
    with SramBinding(worker) as binding:
        binding.workspace(writable(binding, root + 128, 128), data=0)
        binding.workspace(writable(binding, root + 272, 1), data=0)
    binding.close()


@pytest.mark.parametrize("writable_gm", [False, True], ids=["borrow", "write"])
def test_missing_core_does_not_select_global_memory(worker, slab, writable_gm):
    allocation, read = slab
    gm = worker.device_memory(worker_id=0).get_base_addr(memory="global")
    tensor = gm.tensor((8,), DataType.UINT8)
    with patch.object(worker, "copy_to", wraps=worker.copy_to) as copies:
        with pytest.raises(ValueError), SramBinding(worker) as binding:
            binding.input(writable(binding, allocation, 8), data=b"abcdefgh")
            binding.input(tensor, child=0, core=None, address=gm if writable_gm else None)
        copies.assert_not_called()
    assert read() == bytes(range(64))


def test_wrong_core_and_global_memory_rejected(worker):
    memory = worker.device_memory(worker_id=0)
    for address in (memory.get_base_addr(coreid=3), memory.get_base_addr(memory="global")):
        with pytest.raises(ValueError), SramBinding(worker) as binding:
            binding.input(address.tensor((4,), DataType.UINT8), child=0, core=2)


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
            binding.input(writable(binding, allocation, 4), data=b"abcd")
            binding.workspace(writable(binding, allocation + 4, 1), data=0)
            binding.input(writable(binding, allocation + 8, 4), data=b"efgh")

    with patch.object(worker, "submit", wraps=worker.submit) as submits:
        with (
            patch.object(worker, "copy_to", fail_second),
            patch.object(worker, "release_buffer", wraps=worker.release_buffer) as releases,
            pytest.raises(OSError, match="SRAM transfer failure"),
        ):
            prepare(batch)
        with pytest.raises(RuntimeError):
            batch.launch(lambda *_: None)
        submits.assert_not_called()
    assert len(staging) == 2 and staging[0] is staging[1] and staging[0].closed
    releases.assert_called_once_with(staging[0])
    assert read() == b"abcd" + bytes(range(4, 64))
    with pytest.raises(ValueError):
        owned_allocations[0].tensor((1,), DataType.UINT8)

    host = worker.create_buffer(4)
    try:
        host.host_view()[:] = b"XXXX"
        worker.copy_to(allocation, host)
    finally:
        worker.release_buffer(host)
    retry = SramBinding(worker)
    with patch.object(worker, "create_buffer", wraps=worker.create_buffer) as allocations:
        prepare(retry)
    allocations.assert_called_once()
    assert read() == b"abcd" + bytes(1) + bytes(range(5, 8)) + b"efgh" + bytes(range(12, 64))
    retry.launch(lambda *_: None).wait(timeout=30)
    retry.close()
    memory.free_local([allocation])


def test_abandon_before_launch_and_replace_after_wait(worker, slab):
    allocation, read = slab
    memory = worker.device_memory(worker_id=0)
    owned = allocate(memory, 64)
    with SramBinding(worker) as abandoned:
        abandoned.callback(memory.free_local, [owned])
        abandoned.input(writable(abandoned, allocation, 2), data=b"AB")
    abandoned.close()
    with pytest.raises(ValueError):
        owned.tensor((1,), DataType.UINT8)
    assert read()[:2] == b"AB"

    indirect = allocate(memory, 64)
    with patch.object(worker, "create_buffer", wraps=worker.create_buffer) as staging, SramBinding(worker) as first:
        first.indirect_input(first.input(indirect.tensor((64,), DataType.UINT8), child=0, core=2))
    staging.assert_not_called()

    def root(*args):
        with pytest.raises(RuntimeError, match="in-flight"):
            memory.free_local([indirect])

    for _ in range(2):
        handle = first.launch(root)
        with pytest.raises(RuntimeError, match="in-flight"):
            memory.free_local([indirect])
        handle.wait(timeout=30)
    memory.free_local([indirect])
    with SramBinding(worker) as replacement:
        replacement.workspace(writable(replacement, allocation, 2), data=0)
    for stale in (abandoned, first):
        with pytest.raises(RuntimeError):
            stale.launch(lambda *_: None)
        stale.close()
    assert read() == bytes(2) + bytes(range(2, 64))
    replacement.close()
    memory.free_local([allocation])


def test_submit_rejected_before_acceptance_allows_new_binding(worker):
    released = []
    with SramBinding(worker) as binding:
        binding.callback(released.append, "resource")
    with (
        patch.object(worker, "submit", side_effect=ValueError("rejected")),
        pytest.raises(ValueError, match="rejected"),
    ):
        binding.launch(lambda *_: None)
    assert released == ["resource"]
    with SramBinding(worker) as retry:
        pass
    retry.launch(lambda *_: None).wait(timeout=30)
    retry.close()


def test_failed_run_cannot_be_replayed(worker):
    wait = worker._wait_run_handle

    def fail_after_fence(run_id, timeout):
        assert wait(run_id, timeout)
        raise RuntimeError("execution failed")

    with SramBinding(worker) as binding:
        pass
    handle = binding.launch(lambda *_: None)
    with (
        patch.object(worker, "_wait_run_handle", fail_after_fence),
        pytest.raises(RuntimeError, match="execution failed"),
    ):
        handle.wait(timeout=30)
    assert handle.finalized
    with patch.object(worker, "submit", wraps=worker.submit) as submits:
        with pytest.raises(RuntimeError, match="previous WSE Run failed"):
            binding.launch(lambda *_: None)
        submits.assert_not_called()
    binding.close()


def test_replay_checks_terminal_result_after_successful_callback(worker):
    complete = worker._complete_outer_callback
    interrupt = KeyboardInterrupt("interrupted terminal publication")
    interrupted = False

    def interrupt_once(handle):
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            raise interrupt
        return complete(handle)

    with SramBinding(worker) as binding:
        pass
    with patch.object(worker, "submit", wraps=worker.submit) as submits:
        handle = binding.launch(lambda *_: None)
        with patch.object(worker, "_complete_outer_callback", interrupt_once):
            for _ in range(2):
                with pytest.raises(KeyboardInterrupt) as failed:
                    handle.wait(timeout=30)
                assert failed.value is interrupt
        assert handle.finalized
        with pytest.raises(RuntimeError, match="previous WSE Run failed") as replay:
            binding.launch(lambda *_: None)
        assert replay.value.__cause__ is interrupt
        submits.assert_called_once()
    binding.close()


def test_replay_does_not_wait_on_a_finalized_run_again(worker):
    with SramBinding(worker) as binding:
        pass
    first = binding.launch(lambda *_: None)
    first.wait(timeout=30)
    with patch.object(first, "wait", wraps=first.wait) as wait:
        binding.launch(lambda *_: None).wait(timeout=30)
        wait.assert_not_called()
    binding.close()


def test_failed_graph_construction_releases_binding(worker):
    released = []

    def fail(*args):
        raise ValueError("invalid graph")

    with SramBinding(worker) as binding:
        binding.callback(released.append, "resource")
    with pytest.raises(ValueError, match="invalid graph"):
        binding.launch(fail)
    assert released == ["resource"]
    with exclusive(worker):
        worker.submit(worker.register(lambda *_: None, kind="orch")).wait(timeout=30)


def test_interrupted_cleanup_failure_quarantines_worker(worker):
    released = []

    def fail(*args):
        raise ValueError("invalid graph")

    with SramBinding(worker) as binding:
        binding.callback(released.append, "resource")
    with patch.object(worker, "_wait_run_handle", side_effect=KeyboardInterrupt), pytest.raises(KeyboardInterrupt):
        binding.launch(fail)
    with patch.object(worker, "_ordered_cleanup_error", RuntimeError("cleanup failed")):
        with pytest.raises(RuntimeError, match="teardown"):
            binding.close()
    with pytest.raises(RuntimeError, match="teardown"), exclusive(worker):
        pytest.fail("cleanup failure allowed handoff")
    assert released == []


def test_unconfirmed_cancellation_blocks_handoff_even_without_run_handle(worker):
    released = []

    def unsettled(graph, *, completion_callback):
        error = ValueError("invalid graph")
        completion_callback(RunReclamationUnconfirmed(error))
        raise error

    with SramBinding(worker) as binding:
        binding.callback(released.append, "resource")
    with patch.object(worker, "submit", unsettled), pytest.raises(ValueError, match="invalid graph"):
        binding.launch(lambda *_: None)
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
            binding.input(writable(binding, allocation, 4), data=b"ABCD")
            binding.input(writable(binding, allocation + 4, 4), data=b"EFGH")

    def compete():
        with pytest.raises(RuntimeError), SramBinding(worker):
            pytest.fail("concurrent prepare entered")
        admitted = []
        for operation in (
            lambda: memory.free_local([allocation]),
            lambda: worker.submit(worker.register(lambda *_: None, kind="orch")),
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
                binding.launch(lambda *_: None)
            with pytest.raises(RuntimeError):
                binding.close()
        finally:
            resume.set()
            prepared.result(timeout=30)
        compete()
    assert read() == b"ABCDEFGH" + bytes(range(8, 64))
    binding.launch(lambda *_: None).wait(timeout=30)
    with exclusive(worker):
        memory.free_local([allocation])


@pytest.fixture(scope="session")
def wse_empty_callable():
    from tests.st.wse.host_build_graph.scene_helpers import build_callable  # noqa: PLC0415

    kernels = Path(__file__).resolve().parents[3] / "st/wse/host_build_graph/direct_launch/kernels"
    return build_callable("wsesim", kernels, "empty_orch.cpp", [], [])


@pytest.fixture
def l2_worker():
    with Worker(WorkerSpec(2, device_id=4), platform="wsesim", runtime="host_build_graph") as instance:
        instance.init()
        yield instance


@pytest.fixture
def l2_entry(l2_worker, wse_empty_callable):
    return l2_worker.register(wse_empty_callable)


@pytest.mark.parametrize("foreign", [False, True], ids=["unregistered", "foreign"])
def test_direct_sram_rejects_invalid_handle_before_begin_writes(l2_worker, l2_entry, wse_empty_callable, foreign):
    worker = l2_worker
    with Worker(WorkerSpec(2, device_id=5), platform="wsesim", runtime="host_build_graph") as other:
        if foreign:
            invalid = other.register(wse_empty_callable)
            assert invalid.digest == l2_entry.digest
        else:
            worker.unregister(l2_entry)
            invalid = l2_entry
        begin = Mock()
        with SramBinding(worker) as batch:
            pass
        with pytest.raises(KeyError, match="does not belong|not live"):
            batch.launch(invalid, before_submit=begin)
        begin.assert_not_called()
    with exclusive(worker):
        pass


def test_direct_sram_rejects_stale_root_before_begin_writes(l2_worker, l2_entry):
    worker = l2_worker
    memory = worker.device_memory()
    (allocation,) = memory.alloc_local([2], shape=(8,), dtype=DataType.UINT8)
    args = TaskArgs()
    args.add_tensor(allocation.tensor((8,), DataType.UINT8), TensorArgType.INPUT)
    memory.free_local([allocation])
    begin = Mock()
    with SramBinding(worker) as batch:
        pass
    with pytest.raises(ValueError, match="not a live allocation"):
        batch.launch(l2_entry, args, before_submit=begin)
    begin.assert_not_called()
    with exclusive(worker):
        pass


def test_direct_sram_owner(l2_worker):
    memory = l2_worker.device_memory()
    target = allocate(memory, 8)
    with SramBinding(l2_worker) as batch:
        batch.callback(memory.free_local, [target])
        tensor = target.tensor((8,), DataType.UINT8)
        with pytest.raises(ValueError, match="unknown NEXT_LEVEL Worker ID 1"):
            batch.view(tensor, child=1, core=2, address=target)
        view = batch.view(tensor, child=0, core=2, address=target)
        assert (view.device, view.core) == (4, 2)
        batch.input(view, data=b"abcdefgh")
    batch.close()


def test_direct_sram_callback_keeps_registration_without_holding_lock(l2_worker, l2_entry, wse_empty_callable):
    other = l2_worker.register(wse_empty_callable)

    def begin():
        assert not l2_worker._callable_transaction_lock(other.digest).locked()
        l2_worker.unregister(other)
        with pytest.raises(RuntimeError, match="unretired"):
            l2_worker.unregister(l2_entry)

    with SramBinding(l2_worker) as batch:
        pass
    callback = Mock(side_effect=begin)
    batch.wait(batch.launch(l2_entry, before_submit=callback))
    callback.assert_called_once_with()
    batch.close()


def test_direct_sram_unknown_submit_failure(l2_worker, l2_entry):
    released = []
    with SramBinding(l2_worker) as batch:
        batch.callback(released.append, True)
    with patch.object(
        type(l2_worker._chip_worker), "_submit_chip_run_direct", side_effect=RuntimeError("lost acknowledgement")
    ):
        with pytest.raises(RuntimeError, match="lost acknowledgement"):
            batch.launch(l2_entry)
    with pytest.raises(RuntimeError, match="unconfirmed"):
        batch.close()
    with pytest.raises(RuntimeError, match="unconfirmed"), exclusive(l2_worker):
        pytest.fail("Worker reused without proof of cleanup")
    assert not released


def test_direct_sram_refused_before_admission(l2_worker, l2_entry):
    released = []
    with SramBinding(l2_worker) as batch:
        batch.callback(released.append, True)
    with patch.object(
        type(l2_worker._chip_worker), "_submit_chip_run_direct", side_effect=RunPreparationRefused("not admitted")
    ):
        with pytest.raises(RunPreparationRefused):
            batch.launch(l2_entry)
    with exclusive(l2_worker):
        assert released == [True]


def test_direct_sram_interrupted_publication_keeps_resources(l2_worker, l2_entry):
    released = []
    with SramBinding(l2_worker) as batch:
        batch.callback(released.append, True)

    def set_state(binding, name, value):
        if binding is batch and name == "_state" and value == "running":
            raise KeyboardInterrupt
        object.__setattr__(binding, name, value)

    with (
        patch.object(SramBinding, "__setattr__", new=set_state),
        pytest.raises(KeyboardInterrupt),
    ):
        batch.launch(l2_entry)
    with pytest.raises(RuntimeError, match="unconfirmed"), exclusive(l2_worker):
        pytest.fail("Worker reused after interruption during Run publication")
    assert not released


@pytest.mark.parametrize("offset", [32, 1024])
def test_indirect_root_requires_full_coverage(l2_worker, l2_entry, offset):
    root = l2_worker.device_memory().get_base_addr(coreid=2)
    with SramBinding(l2_worker) as batch:
        batch.indirect_input(batch.input(writable(batch, root, 64), data=0))
    args = TaskArgs()
    for start in (offset, 0):
        args.add_tensor((root + start).tensor((32,), DataType.UINT8), TensorArgType.INPUT)
    begin = Mock(side_effect=RuntimeError("cancel before launch"))
    if offset == 32:
        with pytest.raises(RuntimeError, match="cancel before launch"):
            batch.launch(l2_entry, args, before_submit=begin)
        begin.assert_called_once_with()
    else:
        with pytest.raises(ValueError, match="Core 2"):
            batch.launch(l2_entry, args, before_submit=begin)
        begin.assert_not_called()
    l2_worker.unregister(l2_entry)
    with exclusive(l2_worker):
        pass


@pytest.mark.parametrize("covered", [False, True])
def test_direct_sram_indirect_window(l2_worker, l2_entry, covered):
    memory = l2_worker.device_memory()
    indirect = allocate(memory, 8)
    with SramBinding(l2_worker) as batch:
        batch.callback(memory.free_local, [indirect])
        batch.indirect_input(batch.input(indirect.tensor((8,), DataType.UINT8), child=0, core=2))
    args = TaskArgs()
    root = memory.get_base_addr(coreid=2 if covered else 3)
    args.add_tensor(root.tensor((1,), DataType.UINT8), TensorArgType.INPUT)
    native = Mock()
    with patch.object(type(l2_worker._chip_worker), "_submit_chip_run_direct", return_value=native) as submit:
        if not covered:
            with pytest.raises(ValueError, match="Core 2"):
                batch.launch(l2_entry, args)
            submit.assert_not_called()
            return
        run = batch.launch(l2_entry, args)
    native.wait.assert_not_called()
    run.wait()
    with pytest.raises(RuntimeError, match="busy"):
        batch.close()
    batch.wait(run)
    batch.close()


@pytest.mark.parametrize("reclaimed", [False, True])
def test_direct_sram_terminal_failure_keeps_resources_until_reclaimed(l2_worker, l2_entry, reclaimed):
    released = []
    with SramBinding(l2_worker) as batch:
        batch.callback(released.append, True)
    native = Mock(_owner_recovery_required=not reclaimed, lane_poisoned=False)
    native.wait.side_effect = RuntimeError("native failure")
    with patch.object(type(l2_worker._chip_worker), "_submit_chip_run_direct", return_value=native):
        run = batch.launch(l2_entry)
    with pytest.raises(RuntimeError, match="native failure"):
        batch.wait(run)
    if reclaimed:
        batch.close()
        assert released == [True]
        return
    with pytest.raises(RuntimeError, match="unconfirmed"):
        batch.close()
    assert not released


def test_direct_sram_old_waiter_cannot_retire_replay(l2_worker, l2_entry):
    with SramBinding(l2_worker) as batch:
        pass
    first = batch.launch(l2_entry)
    batch.wait(first)
    lock = sram_init._lock
    started, release = Event(), Event()

    @contextmanager
    def pause_after_lookup():
        with lock:
            yield
        started.set()
        assert release.wait(10)

    with ThreadPoolExecutor(1) as pool:
        try:
            with patch.object(sram_init, "_lock", pause_after_lookup()):
                late = pool.submit(sram_init._wait_for_sram_run, first)
                assert started.wait(10)
            second = batch.launch(l2_entry)
        finally:
            release.set()
        late.result(timeout=10)
    with pytest.raises(ValueError, match="current SRAM RunHandle"):
        batch.wait(first)
    with pytest.raises(RuntimeError, match="busy"):
        batch.close()
    batch.wait(second)
    batch.close()
