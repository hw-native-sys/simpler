# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Admission and wire contract for same-host MPI CCU tasks."""

import struct
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from simpler import worker as mod
from simpler.comm_domain import DomainConfig
from simpler.mpi_direct_runtime import _ExecutorChannel
from simpler.remote_l3_protocol import ControlName, decode_control, decode_remote_task_args
from simpler.remote_l3_session import RunPreparationRefused, _ChipRunCancelledBeforeLaunch, _L2EndpointFailure
from simpler.worker import Worker


def test_ccu_control_owns_payload_independently_of_host_staging():
    payload = mod._CCU_DOMAIN_REQUEST.pack(0, 0, 11, bytes(32), 0)
    frame = bytearray(struct.pack("<III", 56, 1, len(payload)) + payload)
    command = decode_control(memoryview(frame))
    assert command.control_name == ControlName.CHIP_CCU
    assert command.control_name != ControlName.OPEN_HOST_INOUT
    frame[-1] = 1
    assert command.command_bytes == payload


def test_ccu_requires_colocated_a5_devices():
    worker = Worker.__new__(Worker)
    worker._config = {"platform": "a5", "runtime": "host_build_graph"}
    worker._native_comm_workers = lambda: {0: 4, 2: 1}
    config = DomainConfig((2, 0), 4096, (), False, (), ("ccu",))
    worker._validate_mpi_native_domain(config)
    with pytest.raises(ValueError, match="on the L3 host"):
        worker._validate_mpi_native_domain(DomainConfig((0, 1), 4096, (), False, (), ("ccu",)))
    worker._config["platform"] = "a2a3"
    with pytest.raises(ValueError, match="CCU"):
        Worker._validate_mpi_native_domain(worker, config)


def test_ccu_wire_binding_and_malformed_counts():
    header = struct.pack("<IIII", 0, 0, 0, 0x80000001)
    data = header + struct.pack("<QQII", 42, 99, 3, 0)
    assert decode_remote_task_args(data).ccu_bindings == ((42, 99, 3),)
    for invalid in (data[:-1], header + bytes(24), bytes(12) + struct.pack("<II", 0xFFFFFFFF, 0)):
        with pytest.raises(ValueError):
            decode_remote_task_args(invalid)


def test_mpi_ccu_domain_registration_uses_dense_communicator_ranks():
    parent = Worker.__new__(Worker)
    parent._worker = Mock()
    parent._mpi_direct_worker_ids = (0, 1, 2)
    parent._native_comm_workers = lambda: {0: 4, 2: 5}
    parent._ensure_comm_base = Mock()
    parent._alloc_id_lock = threading.Lock()
    parent._next_alloc_id = 50
    domain = SimpleNamespace(_worker_slots=(2, 0), allocation_id=5, generation=1)

    def reply(slot, control, payload):
        assert slot == 2 and control == ControlName.CHIP_CCU
        assert struct.unpack_from("<QIIIII", payload, mod._CCU_DOMAIN_REQUEST.size) == (50, 2, 0, 3, 1, 0)
        return mod._CCU_DOMAIN_REQUEST.pack(5, 1, 9, bytes(32), 88)

    parent._global_domain_control = reply
    assert parent._register_domain_ccu(domain, bytes(32), 3, 2) == 88


def test_mpi_ccu_distinct_dispatches_and_rejected_binding():
    chip = Mock()
    child = Worker.__new__(Worker)
    child._chip_worker = chip
    child._mpi_base_comm = 42
    child._mpi_ccu_dispatch = 0
    child._mpi_ccu_bindings = {77: (53, 3)}
    for seq in (1, 2):
        dispatch, run = child._prepare_mpi_ccu([(53, 77, 3)])
        assert dispatch == seq
        chip.prepare_ccu_run_set.assert_called_with(42, [77], seq, seq)
        run.discard()
    for plan in ([(52, 77, 3)], [(53, 78, 3)], [(53, 77, 2)], [(53, 77, 3)] * 2):
        with pytest.raises(ValueError, match="invalid or expired"):
            child._prepare_mpi_ccu(plan)
    assert chip.prepare_ccu_run_set.call_count == 2


@pytest.mark.parametrize("lost", [11, 12, 13])
def test_mpi_ccu_barrier_replays_only_missing_receipts(lost):
    parent = Worker.__new__(Worker)
    parent._worker = Mock()
    parent._ccu_terminal_lock = threading.Lock()
    parent._ccu_terminal_error = None
    parent._cleanup_journal = mod.CleanupJournal()
    parent._mpi_direct_worker_ids = (0, 1, 2)
    parent._native_comm_workers = lambda: {0: 4, 2: 5}
    children = {}
    for slot in (0, 2):
        child = Worker.__new__(Worker)
        child._config = {"platform": "a5"}
        child._mpi_ccu_phase = 0
        child._chip_worker = Mock()
        children[slot] = child
    calls = {0: [], 2: []}

    def send(slot, command, payload):
        phase = mod._CCU_DOMAIN_REQUEST.unpack(payload)[2]
        if phase > 11:
            assert all(node._mpi_ccu_phase >= phase - 11 for node in children.values())
        calls[slot].append(phase)
        reply = children[slot]._mpi_ccu_control(payload, None, True)
        if slot == 2 and phase == lost and calls[slot].count(lost) == 1:
            return reply[:-1]
        return reply

    parent._global_domain_control = send
    resources = SimpleNamespace(ccu_domains={5: object()})
    with pytest.raises(RuntimeError, match="reply identity"):
        parent._stop_run_ccu_domains(resources, RuntimeError("mission failed"))
    assert not parent._cleanup_journal.empty
    assert not any(phase > lost for phases in calls.values() for phase in phases)
    parent._finish_ccu_terminal_cleanup()
    assert parent._cleanup_journal.empty
    assert calls[0] == [11, 12, 13]
    assert calls[2] == sorted([11, 12, 13, lost])
    for child in children.values():
        assert child._chip_worker.control_ccu_terminal.call_count == 2
        child._chip_worker.reclaim_stopped_ccu_owners.assert_called_once_with()


@pytest.mark.parametrize(("generation", "ccu_id", "reason"), [(1, 2, "generation"), (2, 0xFFFFFFFF, "reserved")])
def test_ccu_rejects_invalid_registration_before_native_call(generation, ccu_id, reason):
    child = Worker.__new__(Worker)
    chip = Mock()
    child._chip_worker = chip
    child._config = {"platform": "a5"}
    child._mpi_ccu_phase = 0
    child._mpi_base_comm = 7
    child._resolve_handle = Mock(return_value=SimpleNamespace(slot_id=22))
    child._mpi_native_contexts = {mod.CommDomainRef(b"instance", 4, 2): (1, 99)}
    payload = mod._CCU_DOMAIN_REQUEST.pack(4, generation, 9, bytes(32), 0)
    payload += struct.pack("<QIIIII", 5, 2, 1, ccu_id, 1, 0)
    with pytest.raises(ValueError, match=reason):
        child._mpi_ccu_control(payload, Mock(), False)
    chip.register_ccu_callable.assert_not_called()


@pytest.mark.parametrize("early", [True, False])
def test_ccu_cancel_during_front_preparation_never_launches(early):
    channel = _ExecutorChannel(None, None, Mock(), 1, 1.0)
    channel._peer_cancel_requested = Mock(return_value=True)
    native = Mock()
    native.preparation_disposition.name = "VALIDATED_ONLY"
    run = Mock()
    with pytest.raises(_ChipRunCancelledBeforeLaunch):
        channel._prepare_ccu_front(5, None, run, native, early)
    assert native._prepare_front.call_count == int(not early)
    native.abandon.assert_called_once_with()
    run.wait.assert_called_once_with()
    native.activate.assert_not_called()


@pytest.mark.parametrize("early", [True, False])
@pytest.mark.parametrize("wait_raises", [True, False])
def test_ccu_pre_launch_rank_failure_cannot_be_acknowledged(early, wait_raises):
    # The supervisor signals failure before native progress stops sending.
    requested = threading.Event()
    channel = _ExecutorChannel(None, None, Mock(), 1, 1.0, failure=Mock(requested=requested))
    worker = Mock()
    native = worker._chip_run_for.return_value
    native.preparation_disposition.name = "VALIDATED_ONLY"
    channel._poll_command = Mock(return_value=None)
    if early:
        requested.set()
    else:
        native._prepare_front.side_effect = requested.set
    run = Mock(finalized=True)
    if wait_raises:
        run.wait.side_effect = _ChipRunCancelledBeforeLaunch("cancelled")
    activate = Mock()
    with pytest.raises(_L2EndpointFailure, match="rank failure"):
        channel.run_l2_task(worker, None, None, None, 5, staged_run=(run, Mock()), activate=activate, ccu=Mock())
    native.abandon.assert_called_once_with()
    run.wait.assert_called_once_with()
    activate.assert_not_called()


def test_ccu_prepare_progress_failure_is_not_a_native_rollback():
    channel = _ExecutorChannel(None, None, Mock(), 1, 1.0)
    channel._peer_cancel_requested = Mock(side_effect=RuntimeError("bad MPI frame"))
    native = Mock()
    native.preparation_disposition.name = "VALIDATED_ONLY"
    with pytest.raises(_L2EndpointFailure):
        channel._prepare_ccu_front(5, None, Mock(finalized=False), native, False)
    native.abandon.assert_not_called()


def test_ccu_prepare_refusal_drains_published_handle():
    channel = _ExecutorChannel(None, None, Mock(), 1, 1.0)
    native = Mock()
    native.preparation_disposition.name = "VALIDATED_ONLY"
    native._prepare_front.side_effect = RunPreparationRefused("refused")
    run = Mock(finalized=False)

    def retire():
        run.finalized = True
        raise RunPreparationRefused("refused")

    run.wait.side_effect = retire
    with pytest.raises(RunPreparationRefused):
        channel._prepare_ccu_front(1, None, run, native, False)
    run.wait.assert_called_once_with()
    native.activate.assert_not_called()


def test_ccu_started_does_not_mask_failed_channel():
    channel = _ExecutorChannel.__new__(_ExecutorChannel)
    channel._failure = None
    channel._health_error = RuntimeError("lost heartbeat")
    with pytest.raises(_L2EndpointFailure, match="heartbeat"):
        channel._check_retirement(Mock(), Mock(), SimpleNamespace(started=True), RuntimeError("mission failure"))
