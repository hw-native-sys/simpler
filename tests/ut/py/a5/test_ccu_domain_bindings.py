# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Explicit per-rank domain binding admission without a device."""

import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace
from typing import cast

import pytest
import simpler.worker as worker_module
from simpler import remote_l3_protocol as wire
from simpler.ccu import CcuRegistrationHandle, ChipCcuRunSet
from simpler.mpi_chip_progress import MpiChipProgress
from simpler.mpi_direct_topology import MpiDirectTopology
from simpler.task_interface import CommDomainHandle, TaskArgs
from simpler.worker import CallableHandle, Worker, _RunResources


def worker():
    owner = SimpleNamespace(
        level=3,
        _config={"platform": "a5"},
        _building_run_resources=_RunResources(),
        _resolve_handle=lambda *a, **k: SimpleNamespace(
            target=SimpleNamespace(ccu_module_count=1), eligible_worker_ids=(0, 2)
        ),
        _use_domain=lambda domain: None,
        _record_touched_identities=lambda args: None,
        _enroll_domain_uses=lambda resources: None,
        _control_admission=lambda api: nullcontext(),
        _operation_lease=lambda *a, **k: nullcontext(),
    )
    owner._ccu_chip_control = lambda chip, payload: Worker._ccu_chip_control(cast(Worker, owner), chip, payload)
    return owner


def domain(allocation=7, members=(2, 0)):
    result = CommDomainHandle(name="domain", workers=members, allocation_id=allocation, _release_fn=lambda h: None)
    result._config = SimpleNamespace(workspace_engines=("ccu",))
    return result


def registration(owner, dom, ccu_id=0, native_id=10, worker_id=2):
    return CcuRegistrationHandle(
        dom,
        owner,
        SimpleNamespace(digest=b"a" * 32),
        ccu_id,
        worker_id,
        native_id + worker_id,
        dom.allocation_id,
        dom.generation,
    )


def test_multidomain_bindings_ignore_repeated_scalar_contexts_and_preserve_arguments():
    owner = worker()
    first, second = domain(), domain(8, (0, 2))
    bindings = (registration(owner, first), registration(owner, second, native_id=20))
    args = TaskArgs()
    args.add_scalar(99)
    args.add_scalar(99)
    actual = Worker._prepare_ccu_submission(cast(Worker, owner), object(), [2], [args], ccu_bindings=bindings)[0]
    assert actual.ccu_bindings() == [(7, 12, 0), (8, 22, 0)]
    assert actual.scalar_count() == 2
    assert actual.scalar(0) == actual.scalar(1) == 99
    assert args.ccu_bindings() == []
    assert set(owner._building_run_resources.ccu_domains) == {7, 8}


def test_rank_plan_can_use_a_subset_without_launching_other_members():
    owner = worker()
    binding = registration(owner, domain())
    actual = Worker._prepare_ccu_submission(
        cast(Worker, owner), object(), [2, 0], [TaskArgs(), TaskArgs()], ccu_bindings={2: (binding, binding), 0: ()}
    )
    assert actual[0].ccu_bindings() == [(7, 12, 0)]
    assert actual[1].ccu_bindings() == []


@pytest.mark.parametrize("failure", ["released", "owner", "generation", "rank", "other_member"])
def test_invalid_binding_is_rejected_before_encoding(failure):
    owner = worker()
    dom = domain()
    binding = registration(owner, dom)
    chip = 2
    if failure == "released":
        dom._released = True
    elif failure == "owner":
        owner = worker()
    elif failure == "generation":
        dom.generation += 1
    elif failure == "rank":
        chip = 1
    else:
        chip = 0
    with pytest.raises((ValueError, RuntimeError)):
        Worker._prepare_ccu_submission(cast(Worker, owner), object(), [chip], [TaskArgs()], ccu_bindings=(binding,))
    assert owner._building_run_resources.ccu_domains == {}


def test_missing_explicit_binding_is_not_guessed_from_scalars():
    owner = worker()
    with pytest.raises(ValueError, match="explicit ccu_bindings"):
        Worker._prepare_ccu_submission(cast(Worker, owner), object(), [2], [TaskArgs()])


def test_registration_cache_is_owned_by_domain_worker_and_definition():
    owner = worker()
    observed = []
    owner._register_domain_ccu = lambda dom, digest, ccu_id, worker_id: (
        observed.append((dom.allocation_id, digest, ccu_id, worker_id)) or 10 + worker_id
    )
    first, recreated = domain(), domain(8)
    target = cast(CallableHandle, SimpleNamespace(digest=b"a" * 32))
    initial = Worker._get_or_register_domain_ccu(cast(Worker, owner), first, target, ccu_id=0, worker=2)
    assert Worker._get_or_register_domain_ccu(cast(Worker, owner), first, target, ccu_id=0, worker=2) is initial
    assert Worker._get_or_register_domain_ccu(cast(Worker, owner), first, target, ccu_id=0, worker=0) is not initial
    assert Worker._get_or_register_domain_ccu(cast(Worker, owner), first, target, ccu_id=1, worker=2) is not initial
    assert Worker._get_or_register_domain_ccu(cast(Worker, owner), recreated, target, ccu_id=0, worker=2) is not initial
    assert len(observed) == 4
    assert initial.worker == 2
    assert initial.registration_id == 12


def test_run_set_partial_launch_retains_owner_until_terminal_stop():
    operations = []

    def control(_comm, _run_set, operation):
        operations.append(operation)
        raise RuntimeError("partial launch")

    native = SimpleNamespace(prepare_ccu_run_set=lambda *a: 8, control_ccu_run_set=control)
    run = ChipCcuRunSet(native, 1, [10, 20], 3, 3)
    with pytest.raises(RuntimeError, match="partial launch"):
        run.begin()
    with pytest.raises(RuntimeError, match="admission is closed"):
        run.begin()
    assert operations == [1]
    assert run.started


def test_run_set_does_not_discard_when_stop_is_unconfirmed():
    calls = []

    def control(comm, run_set, op):
        calls.append(op)
        if op == 9:
            raise RuntimeError("stop unconfirmed")
        return int(op == 3)

    native = SimpleNamespace(prepare_ccu_run_set=lambda *a: 8, control_ccu_run_set=control)
    run = ChipCcuRunSet(native, 1, [10, 20], 3, 3, natural_exit_wait=0)
    run.begin()
    with pytest.raises(RuntimeError, match="stop unconfirmed"):
        run.finish()
    assert calls == [1, 3, 9]
    assert run.started


def test_concurrent_registration_publishes_one_complete_handle():
    owner = worker()
    dom = domain()
    entered, release = threading.Event(), threading.Event()
    attempts = []

    def register(_domain, _digest, _ccu_id, _worker):
        attempts.append(1)
        entered.set()
        assert release.wait(5), "registration release was not acknowledged"
        return 12

    owner._register_domain_ccu = register
    dom._ccu_register_fn = lambda *a, **k: Worker._get_or_register_domain_ccu(cast(Worker, owner), *a, **k)
    target = cast(CallableHandle, SimpleNamespace(digest=b"a" * 32))
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(dom.get_or_register_ccu, target, ccu_id=0, worker=2)
        assert entered.wait(5), "first registration did not enter native operation"
        second = executor.submit(dom.get_or_register_ccu, target, ccu_id=0, worker=2)
        assert not dom._ccu_registrations
        release.set()
        assert first.result() is second.result()
    assert attempts == [1]


def attach_native_registration(owner, control):
    owner._worker = SimpleNamespace(remote_resource_control=control)
    owner._ensure_comm_base = lambda: None
    owner._alloc_id_lock = threading.Lock()
    owner._next_alloc_id = 100
    owner._py_control_timeout_s = 5
    owner._register_domain_ccu = lambda *a: Worker._register_domain_ccu(cast(Worker, owner), *a)


def test_registration_contacts_only_target_and_preserves_full_domain_topology():
    owner = worker()
    dom = domain()
    observed = []

    def control(rank, _command, payload):
        tail = worker_module._CCU_DOMAIN_REQUEST.size
        context_id, count, logical_rank, ccu_id = worker_module.struct.unpack_from("<QIII", payload, tail)
        members = worker_module.struct.unpack_from(f"<{count}I", payload, tail + 20)
        observed.append((rank, context_id, members, logical_rank, ccu_id))
        reply = bytearray(payload)
        worker_module.struct.pack_into("<i", reply, tail - 4, 12)
        return reply

    attach_native_registration(owner, control)
    result = Worker._register_domain_ccu(cast(Worker, owner), dom, b"a" * 32, 0, 0)
    assert result == 12
    assert observed == [(0, 100, (2, 0), 1, 0)]


def test_unknown_registration_result_revokes_domain_reuse():
    owner = worker()
    dom = domain()
    recipients = []

    def control(rank, _command, _payload):
        recipients.append(rank)
        raise RuntimeError("registration outcome unknown")

    attach_native_registration(owner, control)
    with pytest.raises(RuntimeError, match="outcome unknown"):
        Worker._register_domain_ccu(cast(Worker, owner), dom, b"a" * 32, 0, 0)
    assert recipients == [0]
    assert dom._ccu_registration_failed
    with pytest.raises(RuntimeError, match="cannot be reused"):
        Worker._get_or_register_domain_ccu(
            cast(Worker, owner), dom, SimpleNamespace(digest=b"a" * 32), ccu_id=0, worker=0
        )


def test_run_set_accepts_natural_exit_without_forcing_stop():
    calls = []
    native = SimpleNamespace(
        prepare_ccu_run_set=lambda *a: 8,
        control_ccu_run_set=lambda comm, run, op: calls.append(op) or 0,
    )
    run = ChipCcuRunSet(native, 1, [10, 20], 3, 3)
    run.begin()
    run.finish()
    assert calls == [1, 3, 7]
    assert not run.started


def test_run_set_bounded_natural_wait_then_confirmed_resident_stop(monkeypatch):
    calls = []
    clock = iter((10.0, 10.0005, 10.001))
    monkeypatch.setattr("simpler.ccu.time.monotonic", lambda: next(clock))
    native = SimpleNamespace(
        prepare_ccu_run_set=lambda *a: 8,
        control_ccu_run_set=lambda comm, run, op: calls.append(op) or int(op == 3),
    )
    run = ChipCcuRunSet(native, 1, [10, 20], 3, 3)
    run.begin()
    run.finish()
    assert calls == [1, 3, 3, 9, 7]
    assert not run.started


@pytest.mark.parametrize("ccu_id", [-1, 2**32 - 1, 2**32, True, 0.5])
def test_registration_rejects_invalid_definition_ids_before_native_control(ccu_id):
    owner = worker()
    dom = domain()
    with pytest.raises(ValueError, match="ccu_id"):
        Worker._get_or_register_domain_ccu(
            cast(Worker, owner), dom, SimpleNamespace(digest=b"a" * 32), ccu_id=ccu_id, worker=2
        )
    assert not dom._ccu_registrations


def test_clean_registration_failure_can_retry_without_contacting_other_ranks():
    owner = worker()
    dom = domain()
    recipients = []
    reject = True

    def control(rank, _command, payload):
        recipients.append(rank)
        reply = bytearray(payload)
        result = -1 if reject else 10 + rank
        worker_module.struct.pack_into("<i", reply, worker_module._CCU_DOMAIN_REQUEST.size - 4, result)
        return reply

    attach_native_registration(owner, control)
    dom._ccu_register_fn = lambda *a, **k: Worker._get_or_register_domain_ccu(cast(Worker, owner), *a, **k)
    target = cast(CallableHandle, SimpleNamespace(digest=b"a" * 32))
    with pytest.raises(RuntimeError, match="cleanup confirmed"):
        dom.get_or_register_ccu(target, ccu_id=0, worker=0)
    assert not dom._ccu_registration_failed
    assert not dom._ccu_registrations
    reject = False
    handle = dom.get_or_register_ccu(target, ccu_id=0, worker=0)
    assert handle.worker == 0 and handle.registration_id == 10
    assert dom.get_or_register_ccu(target, ccu_id=0, worker=0) is handle
    assert recipients == [0, 0]


@pytest.mark.parametrize("target_worker", [1, -1, True, 0.5, "0"])
def test_invalid_registration_worker_rejected_before_native_control(target_worker):
    owner = worker()
    dom = domain()
    with pytest.raises(ValueError, match="worker"):
        Worker._get_or_register_domain_ccu(
            cast(Worker, owner), dom, SimpleNamespace(digest=b"a" * 32), ccu_id=0, worker=target_worker
        )
    assert not dom._ccu_registrations


def test_callable_only_needs_to_be_available_on_registration_target():
    owner = worker()
    owner._resolve_handle = lambda *a, **k: SimpleNamespace(
        target=SimpleNamespace(ccu_module_count=1), eligible_worker_ids=(0,)
    )
    owner._register_domain_ccu = lambda *args: 10
    dom = domain()
    target = cast(CallableHandle, SimpleNamespace(digest=b"a" * 32))
    assert Worker._get_or_register_domain_ccu(cast(Worker, owner), dom, target, ccu_id=0, worker=0).worker == 0
    with pytest.raises(ValueError, match="target worker"):
        Worker._get_or_register_domain_ccu(cast(Worker, owner), dom, target, ccu_id=0, worker=2)


def test_registration_holds_worker_until_reply_and_cache_publication(monkeypatch):
    owner = Worker(level=3, num_sub_workers=0)
    owner._config["platform"] = "a5"
    dom = domain()
    target = cast(CallableHandle, SimpleNamespace(digest=b"a" * 32))
    entered, release, closed = threading.Event(), threading.Event(), threading.Event()

    class Transport:
        def remote_resource_control(self, rank, op, _request):
            assert rank == 2 and op == int(worker_module.ControlName.CHIP_CCU_CONTROL)
            entered.set()
            assert release.wait(5)
            assert not closed.is_set()
            return worker_module._CCU_DOMAIN_REQUEST.pack(dom.allocation_id, dom.generation, 9, target.digest, 12)

        def close(self):
            assert dom._ccu_registrations, "transport closed before registration publication"
            closed.set()

    topology = MpiDirectTopology.local("a5", device_ids=[2, 4, 6])
    hub = SimpleNamespace(session_snapshot=lambda: (False, "", ()))
    owner._configure_mpi_direct(topology, 1, hub, start_progress=lambda: None)
    owner._lifecycle = worker_module._Lifecycle.READY
    owner._worker = Transport()
    monkeypatch.setattr(owner, "_ensure_comm_base", lambda: None)
    monkeypatch.setattr(
        owner,
        "_resolve_handle",
        lambda *a, **k: SimpleNamespace(target=SimpleNamespace(ccu_module_count=1), eligible_worker_ids=(0, 2)),
    )
    wait = owner._hierarchical_start_cv.wait

    def release_registration_when_close_drains(timeout=None):
        release.set()
        return wait(timeout)

    monkeypatch.setattr(owner._hierarchical_start_cv, "wait", release_registration_when_close_drains)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(owner._get_or_register_domain_ccu, dom, target, ccu_id=0, worker=2)
        try:
            assert entered.wait(5)
            owner.close()
        finally:
            release.set()
        binding = future.result(timeout=5)
    assert closed.is_set()
    assert binding.registration_id == 12
    with pytest.raises(RuntimeError, match="READY"):
        owner._get_or_register_domain_ccu(dom, target, ccu_id=0, worker=2)


def test_mpi_chip_owns_ccu_registration_validates_topology_and_retires_binding(monkeypatch):
    import struct  # noqa: PLC0415
    import threading  # noqa: PLC0415
    from unittest.mock import Mock  # noqa: PLC0415

    from simpler import ccu  # noqa: PLC0415
    from simpler.worker import _CCU_DOMAIN_REQUEST, _DOMAIN_REQ_HEADER, _MpiChipDomain  # noqa: PLC0415

    leaf = Worker.__new__(Worker)
    leaf.level, leaf._config = 2, {"platform": "a5"}
    chip_worker = Mock()
    leaf._chip_worker = chip_worker
    chip_worker.register_ccu_callable.return_value = 41
    leaf._mpi_chip_comm_handle, leaf._mpi_chip_comm_config = 73, (1, 2, "rootinfo")
    digest, owner = bytes(range(32)), b"owner000"
    leaf._identity_registry, leaf._registry_lock = {digest: SimpleNamespace(slot_id=8)}, threading.Lock()
    leaf._mpi_chip_domains = {5: _MpiChipDomain(owner, 5, 0, 2, (1, 0), 8, device_ctx=91)}
    leaf._mpi_ccu_bindings, leaf._mpi_ccu_terminal = {}, False
    leaf._drop_domain_allocs = Mock()
    monkeypatch.setattr(ccu, "runtime_build_identity", lambda: (b"s" * 32, b"i" * 32))
    prefix = _CCU_DOMAIN_REQUEST.pack(5, 1, 9, digest, 0)
    cmd = prefix + struct.pack("<QIII2I", 30, 2, 0, 3, 1, 0)
    response = leaf._control_mpi_ccu(cmd, worker_id=1)
    assert _CCU_DOMAIN_REQUEST.unpack_from(response)[-1] == 41
    assert leaf._mpi_ccu_bindings == {41: (5, 3)}
    chip_worker.register_ccu_callable.assert_called_once_with(73, 30, 8, [1, 0], 0, b"s" * 32, b"i" * 32, 8, 5, 3)
    with pytest.raises(ValueError, match="live domain"):
        leaf._control_mpi_ccu(prefix + struct.pack("<QIII2I", 30, 2, 0, 3, 1, 2), 1)
    leaf._release_mpi_chip_domain(owner, _DOMAIN_REQ_HEADER.pack(5, 2, 0, 0, 0))
    chip_worker.comm_release_domain_windows.assert_called_once_with(73, 5, 2, 0)
    assert not leaf._mpi_ccu_bindings
    with pytest.raises(ValueError, match="expired"):
        leaf._stage_mpi_ccu_task(None, None, None, [(5, 41, 3)], 702)


def test_mpi_ccu_execution_fences_chip_then_mission_and_preserves_failed_ownership():
    from unittest.mock import Mock  # noqa: PLC0415

    from simpler.worker import _CCU_DOMAIN_REQUEST  # noqa: PLC0415

    leaf = Worker.__new__(Worker)
    leaf.level, leaf._config = 2, {"platform": "a5"}
    leaf._mpi_ccu_terminal, leaf._mpi_ccu_reclaimed = False, False
    leaf._mpi_chip_comm_handle, leaf._mpi_ccu_bindings = 73, {8: (5, 2)}
    leaf._mpi_chip_domains = {5: SimpleNamespace(device_ctx=3)}
    sequence = []
    chip = chip_worker = Mock()
    leaf._chip_worker = chip_worker
    chip.prepare_ccu_run_set.side_effect = lambda *args: sequence.append(("prepare", args)) or 88
    chip.control_ccu_run_set.side_effect = lambda _comm, _set, op: sequence.append(("mission", op)) or 0
    chip.admissible_run_resource_sets = 2
    frames = []
    conn = SimpleNamespace(send_frame=lambda header, payload: frames.append(wire.Frame(header, payload)))
    progress = MpiChipProgress(leaf, conn, {"session_id": 1, "worker_id": 0}, 2)
    runs = {}

    def stage(_handle, _args, _config, dispatch):
        seq = dispatch.identity.dispatch_id
        run, native = Mock(), Mock()
        native.launched = native._execution_ended = False
        native.done.return_value = False
        native.lease_identity = (0, seq, seq)
        native.preparation_disposition.value = 2
        run.wait.side_effect = lambda: sequence.append(("chip complete", seq))

        def activate():
            native.launched = True
            sequence.append(("activate chip", seq))

        native.activate.side_effect = activate
        runs[seq] = (run, native)
        sequence.append(("stage chip", seq))
        return run, native

    def submit(seq, bindings=()):
        dispatch = SimpleNamespace(identity=SimpleNamespace(dispatch_id=seq))
        progress.stage(seq, True, None, None, None, [], [], dispatch, bindings)
        progress.activate(seq)
        return runs[seq]

    def end(seq):
        _run, native = runs[seq]
        native.done.return_value = True
        native._execution_ended = True

    leaf._stage_mpi_chip_task = stage
    run, native = submit(55, [(5, 8, 2)])
    progress.poll()
    assert native.launched and not run.wait.called
    progress.cancel(55)
    native.enable_peer_cancel.assert_called_once_with()
    native.request_peer_cancel.assert_called_once_with()
    _next, successor = submit(56)
    assert not successor.launched
    end(55)
    progress.poll()
    progress.poll()
    assert successor.launched
    assert sequence == [
        ("prepare", (73, [8], 55, 55)),
        ("stage chip", 55),
        ("mission", 1),
        ("activate chip", 55),
        ("stage chip", 56),
        ("chip complete", 55),
        ("mission", 3),
        ("mission", 7),
        ("activate chip", 56),
    ]
    end(56)
    progress.poll()
    run, _native = submit(57, [(5, 8, 2)])
    run.wait.side_effect = RuntimeError("chip execution failed")
    end(57)
    progress.poll()
    assert frames[-1].payload == wire.encode_completion(57, 1, "chip execution failed", 2)
    with pytest.raises(RuntimeError, match="await confirmation"):
        leaf._finalize_chip_resources()
    with pytest.raises(RuntimeError, match="admission is closed"):
        leaf._stage_mpi_ccu_task(None, None, None, [(5, 8, 2)], 57)
    for op in (11, 12, 13):
        cmd = _CCU_DOMAIN_REQUEST.pack(0, 0, op, bytes(32), 0)
        assert leaf._control_mpi_ccu(cmd, 1) == cmd
    assert [c.args for c in chip.control_ccu_terminal.call_args_list] == [(11,), (12,)]
    chip.reclaim_stopped_ccu_owners.assert_called_once_with()
    assert leaf._mpi_ccu_reclaimed
