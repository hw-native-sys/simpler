# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Retirement of retained L4 communication windows across overlapping runs."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event
from unittest.mock import Mock

import pytest
from simpler.global_comm_domain import GlobalDomainPhase
from simpler.mpi_direct_topology import MpiDirectTopology, build_l3_mpi_topology
from simpler.orchestrator import Orchestrator, _callback_run
from simpler.remote_l3_protocol import ControlName
from simpler.task_interface import CommBufferSpec, DataType, TaskArgs, TensorArgType
from simpler.worker import Worker, _DomainAdmissionStopped, _RunResources

from tests.ut.py.test_global_comm_domain import _install_global_domain_failure_injector


@contextmanager
def _l4(*, unconfirmed_release=False):
    worker = Worker(level=4, num_sub_workers=0)
    try:
        members = []
        for rank in range(2):
            child = Worker(
                level=3,
                l2_transport="mailbox",
                platform="a2a3sim",
                runtime="tensormap_and_ringbuffer",
                device_ids=[rank],
                num_sub_workers=0,
                comm_profile="sim",
            )
            members.append((worker.add_worker(child), 0))
        worker.init()
        yield worker, members
    finally:
        if unconfirmed_release:
            with pytest.raises(RuntimeError, match="unconfirmed"):
                worker.close()
        else:
            worker.close()


@pytest.fixture
def l4():
    with _l4() as tree:
        yield tree


def _retained(worker, members, name, *, buffers=()):
    def allocate(orch, _args, _cfg):
        orch.allocate_domain(name=name, members=members, window_size=4096, buffers=buffers, retain_after_run=True)

    worker.run(worker.register(allocate, kind="orch"))
    return worker.live_domains[name]


@pytest.mark.parametrize("workspace", [(), ("rdma",)], ids=["native-failed-first", "global-failed-first"])
def test_direct_mpi_allocation_rechecks_other_backend_failure_under_lock(monkeypatch, workspace):
    # On one A3 host, the same L3 creates native RDMA domains and global Device domains.
    data = build_l3_mpi_topology("host", [("host", 0), ("host", 1)], platform="a2a3", comm_profile="a3-fabric-v1")
    worker = Worker(level=3, platform="a2a3", runtime="tensormap_and_ringbuffer", num_sub_workers=0)
    worker._configure_mpi_direct(MpiDirectTopology.from_dict(data), 27, Mock(), start_progress=Mock())
    orch = Orchestrator(Mock(), worker)
    resources = _RunResources()
    control = Mock(return_value=b"")
    lock = worker._domain_control_mu

    class AfterOtherBackend:
        def __enter__(self):
            assert lock.acquire(blocking=False), "domain control lock re-entered"
            if not workspace:
                worker._comm_domain_error = RuntimeError("native release failed")
            elif resources.live_domains:
                # Bootstrap succeeded. Fail only at the subsequent ALLOC dispatch.
                worker._record_unreclaimable("global unmap failed")

        def __exit__(self, *_):
            lock.release()

    monkeypatch.setattr(worker, "_worker", Mock())
    monkeypatch.setattr(worker, "_orch", orch)
    monkeypatch.setattr(worker, "_comm_base_ready", True)
    monkeypatch.setattr(worker, "_building_run_resources", resources)
    monkeypatch.setattr(worker, "_global_domain_control", control)
    monkeypatch.setattr(worker, "_domain_control_mu", AfterOtherBackend())
    with _callback_run(1, worker), pytest.raises(_DomainAdmissionStopped):
        orch.allocate_domain(name="tp", members=(0, 1), window_size=4096, workspace_engines=workspace)
    control.assert_not_called()
    assert not resources.requires_ordered_cleanup and not worker.live_domains


@pytest.mark.parametrize("wait_second_first", [False, True], ids=["fifo", "reverse"])
def test_global_release_waits_for_both_accepted_runs(l4, monkeypatch, wait_second_first):
    worker, members = l4
    domain = _retained(worker, members, "tp")
    control = worker._global_domain_control
    phases = []

    def observe(node, command, payload):
        phases.append((command, node))
        return control(node, command, payload)

    monkeypatch.setattr(worker, "_global_domain_control", observe)

    def use(orch, _args, _cfg):
        assert orch.get_domain("tp") is domain
        assert orch.get_domain(domain.ref) is domain

    use_entry = worker.register(use, kind="orch")
    first = worker.submit(use_entry)
    second = worker.submit(use_entry)
    assert not first.finalized and not second.finalized
    domain.release()
    assert domain.released and "tp" not in worker.live_domains
    earlier, later = (second, first) if wait_second_first else (first, second)
    earlier.result()
    assert not domain.freed and not phases
    later.result()
    assert domain.freed
    assert phases == [
        (phase, node) for phase in (ControlName.UNMAP_DOMAIN, ControlName.RELEASE_DOMAIN) for node, _ in members
    ]
    assert not domain._run_uses
    for run in first, second:
        assert not run._resources.pending_release_global_domains
        assert not run._resources.retained_domain_uses


def test_cached_global_tensor_keeps_window_alive_without_lookup(l4):
    worker, members = l4
    domain = _retained(worker, members, "tp", buffers=[CommBufferSpec("payload", "uint8", 64, 64)])
    cached = TaskArgs()
    cached.add_tensor(domain.member(0).buffers["payload"].tensor([8], DataType.UINT8), TensorArgType.INPUT)

    def consume(_orch, args, _cfg):
        assert args.tensor(0).shapes == (8,)

    task = worker.register(consume)

    def build(orch, _args, _cfg):
        orch.submit_next_level(task, cached, worker=members[0][0])

    activated = Event()
    gate = worker.submit(
        worker.register(lambda *_: None, kind="orch"), completion_callback=lambda _error: activated.set()
    )
    build_entry = worker.register(build, kind="orch")
    first = worker.submit(build_entry, success_predecessor=gate)
    second = worker.submit(build_entry)
    assert not activated.is_set()
    assert len(domain._run_uses) == 2
    domain.release()
    assert not domain.freed
    second.result()
    assert activated.is_set() and not domain.freed
    first.result()
    assert domain.freed


def _submit_with_cancelled_consumer(worker, domain, *, cancel_last=False):
    def fail(error):
        assert error is None
        raise RuntimeError("outer completion failed")

    def use(orch, _args, _cfg):
        assert orch.get_domain("tp") is domain

    gate = worker.submit(worker.register(lambda *_: None, kind="orch"), completion_callback=fail)
    use_entry = worker.register(use, kind="orch")
    if cancel_last:
        first = worker.submit(use_entry)
        return worker.submit(use_entry, success_predecessor=gate), first
    return worker.submit(use_entry, success_predecessor=gate), worker.submit(use_entry)


def test_cancelled_global_consumer_keeps_accepted_successor_alive(l4):
    worker, members = l4
    domain = _retained(worker, members, "tp")
    cancelled, successor = _submit_with_cancelled_consumer(worker, domain)
    with pytest.raises(RuntimeError, match="predecessor failed"):
        cancelled.result()
    assert domain.released and not domain.freed
    assert "tp" not in worker.live_domains
    successor.result()
    assert domain.freed and not domain._run_uses


@pytest.mark.parametrize(
    ("cancel_last", "release"),
    [(False, True), (True, True), (True, False)],
    ids=["first", "last-released", "last-live"],
)
def test_unconfirmed_global_cancellation_needs_release_proof_after_tree_exit(monkeypatch, cancel_last, release):
    with _l4(unconfirmed_release=True) as (worker, members):
        calls = _install_global_domain_failure_injector(monkeypatch, worker, fail_phase=None, fail_node=-1)
        domain = _retained(worker, members, "tp")
        calls.clear()
        cancelled, other = _submit_with_cancelled_consumer(worker, domain, cancel_last=cancel_last)
        if release:
            domain.release()
        monkeypatch.setattr(worker._orch, "_run_cancel_cleanup_failed", lambda _run_id: True)
        with pytest.raises(RuntimeError, match="predecessor failed"):
            cancelled.result()
        other.result()
        with pytest.raises(RuntimeError, match="no further work is admitted"):
            worker.submit(worker.register(lambda *_: None, kind="orch"))
        assert not calls and not domain.freed
        assert cancelled._resources in domain._run_uses.values()
    assert domain.released and not domain.freed and not domain._run_uses
    assert not domain.borrowed
    domain.release()
    with pytest.raises(RuntimeError, match="window reclamation is unconfirmed"):
        worker.close()
    assert not calls and not domain.freed
    for run in cancelled, other:
        assert not run._resources.retained_domain_uses
        assert not run._resources.live_global_domains
        assert not run._resources.pending_release_global_domains


def test_global_consumers_do_not_alias_distinct_retained_domains(l4, monkeypatch):
    worker, members = l4
    fence = Mock(wraps=worker._set_comm_execution_fence)
    monkeypatch.setattr(worker, "_set_comm_execution_fence", fence)
    shared = _retained(worker, members, "tp")
    other = _retained(worker, members, "other")
    old_ref = shared.ref

    def both(orch, _args, _cfg):
        assert orch.get_domain(other.ref) is other
        assert orch.get_domain(old_ref) is shared

    first = worker.submit(worker.register(lambda orch, *_: orch.get_domain(old_ref), kind="orch"))
    second = worker.submit(worker.register(both, kind="orch"))
    other.release()
    shared.release()
    assert not other.freed and not shared.freed
    second.result()
    assert other.freed and not other._run_uses
    assert not shared.freed
    replacement = _retained(worker, members, "tp")
    assert not shared.freed
    first.result()
    assert shared.freed and not shared._run_uses

    def check(orch, _args, _cfg):
        with pytest.raises(KeyError):
            orch.get_domain(old_ref)
        assert orch.get_domain("tp") is replacement

    worker.run(worker.register(check, kind="orch"))
    replacement.release()
    assert [entry.args for entry in fence.call_args_list] == [
        (shared.domain_id, True),
        (other.domain_id, True),
        (other.domain_id, False),
        (replacement.domain_id, True),
        (shared.domain_id, False),
        (replacement.domain_id, False),
    ]


def test_global_creation_requires_admission_and_fences_through_rollback(l4, monkeypatch):
    worker, members = l4
    calls = _install_global_domain_failure_injector(
        monkeypatch, worker, fail_phase=GlobalDomainPhase.IMPORT, fail_node=members[-1][0]
    )
    fence = worker._set_comm_execution_fence
    changes = []

    def observe(allocation, active):
        changes.append((allocation, active, list(calls)))
        fence(allocation, active)

    def create(orch, *_):
        orch.allocate_domain(name="tp", members=members, window_size=4096, retain_after_run=True)

    monkeypatch.setattr(worker, "_set_comm_execution_fence", observe)
    gate = worker.submit(worker.register(lambda *_: None, kind="orch"))
    create_entry = worker.register(create, kind="orch")
    try:
        with pytest.raises(RuntimeError, match="success-held callback"):
            worker.submit(create_entry, success_predecessor=gate)
    finally:
        gate.result()
    assert not calls and not changes
    with pytest.raises(RuntimeError, match="injected IMPORT failure"):
        worker.run(create_entry)
    assert calls[-2:] == [(ControlName.RELEASE_DOMAIN, node) for node, _ in members]
    allocation = changes[0][0]
    assert changes == [(allocation, True, []), (allocation, False, calls)]


def test_unconfirmed_global_unmap_never_releases_or_replays(monkeypatch):
    with _l4(unconfirmed_release=True) as (worker, members):
        # A simulated transport lets one node lose its reply without leaking a real window.
        phases = _install_global_domain_failure_injector(monkeypatch, worker, fail_phase=None, fail_node=-1)
        domain = _retained(worker, members, "tp")
        phases.clear()
        control = worker._global_domain_control
        reclaim = worker._release_global_domain_claimed
        failed, resume = Event(), Event()

        def lose_reply(node, command, payload):
            reply = control(node, command, payload)
            if command == ControlName.UNMAP_DOMAIN and node == members[-1][0] and not failed.is_set():
                raise TimeoutError("unmap acknowledgement lost")
            return reply

        def pause_after_release_error(handle):
            try:
                reclaim(handle)
            except RuntimeError:
                # A new submit can enter before the finalizer has propagated the error.
                failed.set()
                assert resume.wait(10)
                raise

        monkeypatch.setattr(worker, "_global_domain_control", lose_reply)
        monkeypatch.setattr(worker, "_release_global_domain_claimed", pause_after_release_error)
        entry_point = worker.register(lambda orch, *_: orch.get_domain("tp"), kind="orch")
        first = worker.submit(entry_point)
        second = worker.submit(entry_point)
        domain.release()
        second.result()
        assert not phases
        with ThreadPoolExecutor(max_workers=1) as pool:
            done = pool.submit(first.result)
            try:
                assert failed.wait(10)
                with pytest.raises(RuntimeError, match="no further work is admitted"):
                    worker.submit(
                        worker.register(
                            lambda orch, *_: orch.allocate_domain(name="new", members=members, window_size=4096),
                            kind="orch",
                        )
                    )
            finally:
                resume.set()
            with pytest.raises(RuntimeError, match="UNMAP_DOMAIN failed"):
                done.result(timeout=10)
        domain.release()
        assert domain.released and not domain.freed
    assert not domain.freed
    assert phases == [(ControlName.UNMAP_DOMAIN, node) for node, _ in members]
