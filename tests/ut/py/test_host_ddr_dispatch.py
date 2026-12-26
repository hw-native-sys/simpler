# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Worker and orchestration boundaries for collective Host mappings, without hardware."""

import itertools
import threading
from multiprocessing.shared_memory import SharedMemory
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from _task_interface import _LocalGroupTemplate
from simpler import WorkerSpec
from simpler.buffer import ImportContext, ImportRegistry
from simpler.comm_endpoints import DEVICE_AICPU
from simpler.host_ddr_l3 import ChildHostMappings, _decode
from simpler.orchestrator import Orchestrator
from simpler.task_interface import (
    ArgDirection,
    ChipCallable,
    DataType,
    GroupTaskArgs,
    TaskArgs,
    TensorTransfer,
    _materialize_chip_task_args,
)
from simpler.worker import _COMM_INIT_HEADER, _CTRL_HOST_DDR, Worker, WorkerType, _callback_frame_for, _Lifecycle


def _args(tensor):
    args = TaskArgs()
    args.add_tensor(tensor, transfer=TensorTransfer.MAP)
    return args


@pytest.fixture
def l3(monkeypatch):
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in range(2)]),
        platform="a5",
        runtime="tensormap_and_ringbuffer",
    )
    handle = worker.register(
        ChipCallable.build(signature=[ArgDirection.IN], func_name="read", binary=b"x", children=[])
    )
    successor_handle = worker.register(
        ChipCallable.build(
            signature=[ArgDirection.IN, ArgDirection.IN], func_name="read_pair", binary=b"y", children=[]
        )
    )
    worker._lifecycle = _Lifecycle.READY
    worker._chip_shms = [None, None]
    events = []
    imports, children, chips = [], [], []
    for rank in range(2):
        registry = ImportRegistry(
            ImportContext(deployment=DEVICE_AICPU, device_owner_instance_id=worker._owner_instance_id)
        )
        chip = SimpleNamespace(
            _host_ddr_mapping_supported=True,
            _quiesce_host_uses=Mock(return_value=False),
            _validate_execution_context=Mock(),
            _map_host_ddr=Mock(return_value=0x1000000 + rank * 0x10000),
            _prepare_host_urma=Mock(return_value=0x2000000 + rank * 0x10000),
            _release_host_urma=Mock(side_effect=lambda r=rank: events.append(("release", r))),
            _unmap_host_ddr=Mock(side_effect=lambda *_args, r=rank: events.append(("unmap", r))),
            finalize=Mock(side_effect=lambda r=rank: events.append(("finalize", r))),
        )
        child = ChildHostMappings(
            chip, registry, owner_instance_id=worker._owner_instance_id, rank=rank, rank_count=2, alive=lambda: True
        )
        registry.host_mappings = child
        imports.append(registry)
        children.append(child)
        chips.append(chip)
    transport = MagicMock()
    native_orch = MagicMock()
    run_ids = itertools.count(1)

    def begin_run(hold_activation=False, enqueue_before_success=False, predecessor_callback=None):
        assert not hold_activation
        assert not enqueue_before_success
        assert predecessor_callback is None
        return next(run_ids)

    native_orch._begin_run.side_effect = begin_run
    native_orch._wait_run_for.return_value = True
    # This fixture records publication with a mock and owns no native TensorMap.
    transport.get_orchestrator.return_value = None
    worker._worker = transport
    worker._orch = Orchestrator(native_orch, worker)

    def comm_init(rank, request_name):
        request = SharedMemory(name=request_name)
        try:
            memory = request.buf
            assert memory is not None
            assert _COMM_INIT_HEADER.unpack_from(memory) == (rank, 2)
            assert memory[-1] == 0
            events.append(("comm", rank))
        finally:
            request.close()

    def control(worker_type, rank, command, payload, timeout):
        assert worker_type == WorkerType.NEXT_LEVEL
        assert command == _CTRL_HOST_DDR
        assert timeout > 0
        action = _decode(payload)[0]
        events.append((action.name, rank))
        return children[rank].handle(payload)

    def close_transport():
        for registry in imports:
            registry.close()
        events.append(("transport_close", -1))

    transport.control_comm_init.side_effect = comm_init
    transport.control_payload.side_effect = control
    transport.close.side_effect = close_transport
    # No processes/mailboxes are allocated by this fixture; only native and OS
    # transport boundaries are replaced. Python ownership/admission is real.
    monkeypatch.setattr(worker, "_broadcast_child_shutdown", lambda _shms: None)
    monkeypatch.setattr(worker, "_reclaim_child_groups", lambda _deadline: worker._chip_shms.clear())

    dispatches = {}
    local_args = []

    def submit(_digest, _kind, _namespace, args, _config, rank, *_rest):
        frame = _callback_frame_for(worker)
        assert frame is not None
        run_id = frame.run_id
        key = (run_id, len(dispatches.get(run_id, ())))
        children[rank].acquire(key, args)
        local_args.append((rank, _materialize_chip_task_args(args, imports[rank])))
        dispatches.setdefault(run_id, []).append((rank, key))

    def submit_group(digest, kind, namespace, args_list, config, ranks, *_rest):
        if isinstance(args_list, _LocalGroupTemplate):
            return
        for args, rank in zip(args_list, ranks, strict=True):
            submit(digest, kind, namespace, args, config, rank)

    def release_run(run_id):
        for rank, key in dispatches.pop(run_id, ()):
            children[rank].release(key)

    native_orch.submit_next_level.side_effect = submit
    native_orch.submit_next_level_group.side_effect = submit_group
    native_orch._release_run.side_effect = release_run
    table = worker.create_buffer(128)
    state = SimpleNamespace(
        worker=worker,
        table=table,
        native=table.tensor((4,), DataType.INT32, byte_offset=16),
        children=children,
        chips=chips,
        imports=imports,
        transport=transport,
        native_orch=native_orch,
        events=events,
        local_args=local_args,
        handle=handle,
        successor_handle=successor_handle,
    )
    yield state
    for chip, child in zip(chips, children, strict=True):
        chip._release_host_urma.side_effect = None
        chip._unmap_host_ddr.side_effect = None
        child._uses.clear()
    worker._accepted_run_handles.clear()
    if worker._host_group_mappings is not None:
        worker._host_group_mappings._uses.clear()
    worker._ordered_cleanup_error = None
    worker.close()
    for registry in imports:
        registry.close()


def dispatch_both(l3):
    def callback(orch, _outer, config):
        orch.submit_next_level_group(l3.handle, [_args(l3.native)] * 2, config, workers=[0, 1])

    return callback


@pytest.mark.parametrize("transfer", [TensorTransfer.NONE, TensorTransfer.H2D, TensorTransfer.MAP])
def test_tmr_group_template_uses_member_dispatch_only_for_owned_host_mappings(l3, transfer):
    worker = l3.worker
    l3.transport.malloc.side_effect = (0x10000, 0x20000)
    memories = [worker.device_memory(worker_id=rank) for rank in range(2)]
    buffers = [memory.malloc(64) for memory in memories]
    device = GroupTaskArgs()
    device.add_tensor([buf.tensor((4,), DataType.INT32) for buf in buffers])
    scalar = GroupTaskArgs()
    scalar.add_scalar([1, 2])
    host = GroupTaskArgs()
    host.add_tensor(l3.native, transfer=transfer)

    def callback(orch, _outer, config):
        assert worker._host_group_mappings is not None
        with pytest.raises(ValueError, match="expected worker 1"):
            orch.submit_next_level_group(l3.handle, device, config, workers=[1, 0])
        orch.submit_next_level_group(l3.handle, device, config, workers=[0, 1])
        orch.submit_next_level_group(l3.handle, scalar, config, workers=[0, 1])
        orch.submit_next_level_group(l3.handle, host, config, workers=[0, 1])

    pending = worker.submit(worker.register(callback, kind="orch"), TaskArgs())
    calls = l3.native_orch.submit_next_level_group.call_args_list
    assert [type(call.args[3]) for call in calls] == [_LocalGroupTemplate, _LocalGroupTemplate, list]
    assert all(chip._map_host_ddr.called == (transfer == TensorTransfer.MAP) for chip in l3.chips)
    with pytest.raises(RuntimeError, match="in-flight"):
        memories[1].free(buffers[1])
    with pytest.raises(RuntimeError, match="in-flight"):
        worker.release_buffer(l3.table)
    pending.wait()
    for memory, buf in zip(memories, buffers, strict=True):
        memory.free(buf)
    worker.release_buffer(l3.table)
    assert l3.table.closed and l3.table.unlinked


@pytest.mark.parametrize(("platform", "outer_none"), [("a5", False), ("a5", True), ("a2a3", False)])
def test_child_map_does_not_require_outer_map(l3, platform, outer_none):
    l3.worker._config["platform"] = platform
    outer = TaskArgs()
    if outer_none:
        outer.add_tensor(l3.native, transfer=TensorTransfer.NONE)

    def callback(orch, _outer, config):
        assert not any(chip._map_host_ddr.called for chip in l3.chips)
        orch.submit_next_level(l3.handle, _args(l3.native), config, worker=0)

    pending = l3.worker.submit(l3.worker.register(callback, kind="orch"), outer)
    l3.native_orch.submit_next_level.assert_called_once()
    assert l3.chips[0]._map_host_ddr.call_count == 1
    l3.chips[1]._map_host_ddr.assert_not_called()
    assert l3.local_args[0][1].tensor(0).data == 0x1000010
    l3.transport.control_payload.assert_not_called()
    l3.transport.control_comm_init.assert_not_called()
    for chip in l3.chips:
        chip._prepare_host_urma.assert_not_called()
    for release in (l3.table.close, lambda: l3.worker.release_buffer(l3.table)):
        with pytest.raises(RuntimeError):
            release()
    pending.wait()
    l3.worker.release_buffer(l3.table)
    assert l3.table.closed and l3.table.unlinked
    assert [(action, rank) for action, rank in l3.events if action in ("QUIESCE", "RELEASE")] == [
        ("QUIESCE", 0),
        ("RELEASE", 0),
    ]


@pytest.mark.parametrize("separate_runs", [False, True], ids=["same-run", "cross-run"])
@pytest.mark.parametrize("successor_needs_recovery", [False, True])
def test_failed_run_releases_only_proven_successor_buffers(l3, monkeypatch, successor_needs_recovery, separate_runs):
    from simpler import worker as worker_module  # noqa: PLC0415

    from tests.ut.py.test_worker.test_host_worker import _FakeChipRun, _TwoFrameLoopHarness  # noqa: PLC0415

    exclusive = l3.worker.create_buffer(128)
    successor_args = _args(l3.native)
    successor_args.add_tensor(exclusive.tensor((4,), DataType.INT32), transfer=TensorTransfer.MAP)
    harness = _TwoFrameLoopHarness(owner_instance_id=l3.table.identity.owner_instance_id)
    harness.registry[7] = SimpleNamespace(sig_count=2, sig=lambda _index: worker_module.ArgDirection.IN)
    monkeypatch.setattr(worker_module, "ImportRegistry", lambda _context: l3.imports[0])
    monkeypatch.setattr(
        _FakeChipRun,
        "_owner_recovery_required",
        property(lambda run: run.submission.slot_id == 0 or successor_needs_recovery or not run.terminal),
    )
    uses_at_failure = []
    store = worker_module._mailbox_store_i32

    def record_failure(addr, value):
        if addr == harness.state_addr(1) and value == worker_module._TASK_FAILED:
            uses_at_failure.append(set(l3.children[0]._uses.values()))
        store(addr, value)

    monkeypatch.setattr(worker_module, "_mailbox_store_i32", record_failure)
    # Bridge the native orchestrator boundary to the real child mailbox loop.
    frames = iter(enumerate((worker_module._TASK_READY, worker_module._PREPARE_READY)))
    payloads = []
    monkeypatch.setattr(worker_module, "read_args_from_blob", lambda *_args: payloads.pop(0))

    def publish(_digest, _kind, _namespace, args, _config, rank, *_rest):
        assert rank == 0
        index, state = next(frames)
        payloads.append(args)
        frame = _callback_frame_for(l3.worker)
        assert frame is not None
        harness.publish(index, index + 1, run_id=frame.run_id, state=state)
        if index == 0:
            assert harness.cw.launched[0].wait(5)
        else:
            harness.wait_state(1, worker_module._FRAME_STAGED)

    def wait_for_failure(run_id):
        entries = [i for i in (0, 1) if harness.run_id(i) == run_id]
        assert len(entries) == (1 if separate_runs else 2)
        for index in entries:
            harness.wait_state(index, worker_module._TASK_FAILED)
        start = harness._entry_offset(entries[0]) + worker_module._OFF_ENTRY_ERROR_TEXT
        message = bytes(harness.buf[start : start + worker_module.MAILBOX_ERROR_MSG_SIZE]).split(b"\0", 1)[0]
        raise RuntimeError(message.decode())

    def submit_successor(orch, _outer, config):
        orch.submit_next_level(l3.successor_handle, successor_args, config, worker=0)

    def submit_first(orch, outer, config):
        orch.submit_next_level(l3.handle, _args(l3.native), config, worker=0)
        if not separate_runs:
            submit_successor(orch, outer, config)

    l3.native_orch.submit_next_level.side_effect = publish
    l3.native_orch._wait_run.side_effect = wait_for_failure
    l3.native_orch._run_cancel_cleanup_failed.return_value = False
    l3.native_orch._release_run.side_effect = None  # Only the child loop retires child uses.
    try:
        harness.start()
        first = l3.worker.submit(l3.worker.register(submit_first, kind="orch"), TaskArgs())
        second = (
            l3.worker.submit(l3.worker.register(submit_successor, kind="orch"), TaskArgs()) if separate_runs else None
        )
        harness.cw.poll_errors[(0, 11)] = RuntimeError("predecessor failed")
        with pytest.raises(RuntimeError, match="predecessor failed"):
            first.wait()
        if second is not None:
            with pytest.raises(RuntimeError, match="in-flight run"):
                l3.worker.release_buffer(exclusive)
            with pytest.raises(RuntimeError, match="predecessor failed"):
                second.wait()
        assert not harness.cw.launched[1].is_set()
        expected_uses = {frozenset({l3.table.identity})}
        if successor_needs_recovery:
            expected_uses.add(frozenset({l3.table.identity, exclusive.identity}))
        assert uses_at_failure == [expected_uses]
        if successor_needs_recovery:
            with pytest.raises(RuntimeError, match="failed on children") as error:
                l3.worker.release_buffer(exclusive)
            assert "in-flight or unproven uses" in str(error.value.__cause__)
        else:
            l3.worker.release_buffer(exclusive)
            assert exclusive.closed and exclusive.unlinked
        with pytest.raises(RuntimeError, match="failed on children") as error:
            l3.worker.release_buffer(l3.table)
        assert "in-flight or unproven uses" in str(error.value.__cause__)
    finally:
        l3.chips[0]._quiesce_host_uses.return_value = True
        try:
            l3.worker.close()
        finally:
            harness.close()


def test_cached_maps_allow_callback_subviews_and_group_dispatch(l3):
    def callback(orch, args, config):
        view = l3.table.tensor((2,), DataType.INT32, byte_offset=24)
        orch.submit_next_level_group(l3.handle, [_args(view), _args(view)], config, workers=[0, 1])

    callback_entry = l3.worker.register(callback, kind="orch")
    for _ in range(2):
        l3.worker.submit(callback_entry, TaskArgs()).wait()
    assert all(chip._map_host_ddr.call_count == 1 for chip in l3.chips)
    l3.transport.control_payload.assert_not_called()
    assert [local.tensor(0).data for _, local in l3.local_args] == [0x1000018, 0x1010018] * 2


def test_new_backing_maps_with_a_previous_run_still_accepted(l3):
    first = l3.worker.submit(l3.worker.register(dispatch_both(l3), kind="orch"), TaskArgs())
    second_table = l3.worker.create_buffer(128)
    second_args = _args(second_table.tensor((4,), DataType.INT32))

    def callback(orch, _outer, config):
        assert not first._cleanup_published
        orch.submit_next_level(l3.handle, second_args, config, worker=0)

    second = l3.worker.submit(l3.worker.register(callback, kind="orch"), TaskArgs())
    assert l3.chips[0]._map_host_ddr.call_count == 2
    assert l3.chips[1]._map_host_ddr.call_count == 1
    l3.transport.control_payload.assert_not_called()
    first.wait()
    second.wait()
    l3.worker.release_buffer(second_table)


def test_failed_mapping_keeps_partial_setup_for_coordinated_cleanup(l3):
    l3.chips[1]._map_host_ddr.side_effect = RuntimeError("registration failed")

    def callback(orch, _outer, config):
        orch.submit_next_level(l3.handle, _args(l3.native), config, worker=0)
        assert l3.children[0]._uses
        orch.submit_next_level(l3.handle, _args(l3.native), config, worker=1)

    with pytest.raises(RuntimeError, match="registration failed"):
        l3.worker.submit(l3.worker.register(callback, kind="orch"), TaskArgs())
    assert not l3.worker._accepted_run_handles
    assert l3.worker._host_group_mappings.holds_resources
    assert not l3.table.closed
    l3.worker.release_buffer(l3.table)
    assert all(chip._unmap_host_ddr.call_count == 1 for chip in l3.chips)


def test_outer_host_buffer_is_retained_without_mapping_or_child_dispatch(l3):
    outer = TaskArgs()
    outer.add_tensor(l3.native, transfer=TensorTransfer.NONE)
    pending = l3.worker.submit(l3.worker.register(lambda *_args: None, kind="orch"), outer)
    assert l3.table.identity in pending._resources.touched_identities
    for release in (l3.table.close, lambda: l3.worker.release_buffer(l3.table)):
        with pytest.raises(RuntimeError):
            release()
    assert not any(chip._map_host_ddr.called for chip in l3.chips)
    pending.wait()
    l3.table.close()
    l3.transport.control_payload.assert_not_called()


def test_completed_calls_keep_registration_until_worker_close(l3):
    l3.worker.submit(l3.worker.register(dispatch_both(l3), kind="orch"), TaskArgs()).wait()
    assert all(not chip._unmap_host_ddr.called for chip in l3.chips)
    l3.worker.close()
    assert l3.table.closed and l3.table.unlinked
    assert l3.events[-1] == ("transport_close", -1)
    assert all(chip._unmap_host_ddr.call_count == 1 for chip in l3.chips)


@pytest.mark.parametrize("transfer", [TensorTransfer.NONE, TensorTransfer.H2D, TensorTransfer.MAP])
def test_admitted_callback_can_submit_host_args_while_close_drains(l3, monkeypatch, transfer):
    entered, closing = threading.Event(), threading.Event()
    errors = []
    worker = l3.worker
    wait = worker._hierarchical_start_cv.wait

    def closing_wait(*args, **kwargs):
        assert worker._lifecycle is _Lifecycle.CLOSED
        closing.set()
        return wait(*args, **kwargs)

    monkeypatch.setattr(worker._hierarchical_start_cv, "wait", closing_wait)

    def callback(orch, _outer, config):
        entered.set()
        assert closing.wait(10)
        args = TaskArgs()
        args.add_tensor(l3.native, transfer=transfer)
        orch.submit_next_level(l3.handle, args, config, worker=0)

    def submit():
        try:
            worker.submit(worker.register(callback, kind="orch"), TaskArgs())
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    thread = threading.Thread(target=submit)
    thread.start()
    try:
        assert entered.wait(10)
        worker.close()
    finally:
        closing.set()
        thread.join(10)
    assert not thread.is_alive()
    assert not errors
    l3.native_orch.submit_next_level.assert_called_once()
    assert l3.table.closed


def test_mapping_manager_refuses_a_replaced_native_context(l3):
    mappings = l3.worker._l3_host_mappings()
    l3.worker._worker = MagicMock()
    try:
        with pytest.raises(ValueError, match="unavailable Worker context"):
            mappings.acquire(1, _args(l3.native), 0)
    finally:
        l3.worker._worker = l3.transport


def test_failed_close_keeps_backing_and_transport_for_retry(l3):
    l3.worker.submit(l3.worker.register(dispatch_both(l3), kind="orch"), TaskArgs()).wait()
    l3.chips[1]._unmap_host_ddr.side_effect = RuntimeError("unregister failed")
    with pytest.raises(RuntimeError, match="RELEASE failed"):
        l3.worker.close()
    assert not l3.table.closed and not l3.table.unlinked
    l3.transport.close.assert_not_called()
    l3.chips[1]._unmap_host_ddr.side_effect = None
    l3.worker.close()
    assert l3.table.closed and l3.table.unlinked
    l3.transport.close.assert_called_once()


@pytest.mark.parametrize("transfer", [TensorTransfer.NONE, TensorTransfer.H2D, TensorTransfer.MAP])
@pytest.mark.parametrize("needs_owner_recovery", [False, True])
def test_close_recovers_unknown_child_submission_before_releasing_backing(l3, transfer, needs_owner_recovery):
    args = TaskArgs()
    args.add_tensor(l3.native, transfer=transfer)
    mappings = l3.worker._l3_host_mappings()
    mappings.acquire(1, args, 0)
    l3.children[0].acquire((1, 2, 3), args)
    # TASK_FAILED retires the parent fence but supplies no child last-use proof.
    mappings.release(1)
    chip = l3.chips[0]

    def recover():
        assert not l3.table.closed
        assert l3.children[0]._uses
        chip._unmap_host_ddr.assert_not_called()
        l3.events.append(("quiesce", 0))
        return needs_owner_recovery

    chip._quiesce_host_uses = Mock(side_effect=RuntimeError("device drain unproven"))
    with pytest.raises(RuntimeError):
        l3.worker.close()
    assert l3.children[0]._uses
    assert not l3.table.closed
    l3.transport.close.assert_not_called()
    chip._quiesce_host_uses.side_effect = recover
    l3.worker.close()
    assert chip._quiesce_host_uses.call_count == 2
    assert not l3.children[0]._uses
    assert l3.table.closed and l3.table.unlinked
    assert chip.finalize.call_count == int(needs_owner_recovery)
    if transfer == TensorTransfer.MAP:
        assert l3.events.index(("quiesce", 0)) < l3.events.index(("unmap", 0))


def test_idle_cache_does_not_block_unrelated_cleanup_recovery(l3):
    l3.worker.submit(l3.worker.register(dispatch_both(l3), kind="orch"), TaskArgs()).wait()
    l3.worker._ordered_cleanup_error = RuntimeError("unrelated failure")
    l3.worker._close_host_group_mappings()
    assert not l3.worker._host_group_mappings.holds_resources
    l3.table.close()


def test_raw_close_in_callback_refuses_without_poisoning_mapping(l3):
    def callback(orch, args, config):
        orch.submit_next_level(l3.handle, _args(l3.native), config, worker=0)
        with pytest.raises(RuntimeError, match="outside orchestration"):
            l3.table.close()
        assert not l3.table.closed

    l3.worker.submit(l3.worker.register(callback, kind="orch"), TaskArgs()).wait()
    l3.table.close()


@pytest.mark.parametrize(
    "platform,runtime",
    [("a5", "host_build_graph"), ("a5sim", "tensormap_and_ringbuffer"), ("a2a3sim", "tensormap_and_ringbuffer")],
)
def test_unsupported_l3_child_map_is_refused_before_dispatch(l3, platform, runtime):
    l3.worker._config["platform"] = platform
    l3.worker._config["runtime"] = runtime
    with pytest.raises(RuntimeError, match="L3 MAP requires"):
        l3.worker.submit(l3.worker.register(dispatch_both(l3), kind="orch"), TaskArgs())
    l3.native_orch.submit_next_level_group.assert_not_called()
    l3.transport.control_payload.assert_not_called()
