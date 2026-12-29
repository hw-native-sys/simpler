# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from multiprocessing.shared_memory import SharedMemory
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
import simpler.worker as worker_mod
from simpler import Worker, WorkerSpec
from simpler.comm_domain import DomainConfig, HostBufferMapping
from simpler.task_interface import CommDomainHandle


@pytest.mark.parametrize("runtime", ["host_build_graph", "tensormap_and_ringbuffer"])
@pytest.mark.parametrize("release_path", ["failed_predecessor", "queued_predecessor_release"])
def test_retained_domain_release_preserves_later_registered_use(monkeypatch, runtime, release_path):
    """An admitted overlapping use retains memory through its last user.

    Register two uses directly to exercise the cleanup boundary independently of
    concurrent admission; both runs may register while the predecessor is active.
    No Worker is initialized and no native device operation is performed.
    """
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in range(2)]),
        transport="mailbox",
        platform="a2a3",
        runtime=runtime,
    )
    domain = CommDomainHandle(
        name="shared",
        workers=(0, 1),
        allocation_id=7,
        retain_after_run=True,
        _release_fn=lambda _handle: None,
    )
    first = worker_mod._RunResources()
    successor = worker_mod._RunResources()
    releases = []
    monkeypatch.setattr(worker_mod, "_callback_frame_for", lambda _worker: object())
    monkeypatch.setattr(worker, "_release_domain_now", lambda handle: releases.append(handle))
    worker._worker = object()
    worker._live_domains[domain.name] = domain
    try:
        for resources in (first, successor):
            worker._building_run_resources = resources
            worker._use_domain(domain)
        worker._building_run_resources = None
        assert first.live_domains[domain.name] is successor.live_domains[domain.name] is domain
        first.domains_fenced = True
        if release_path == "failed_predecessor":
            worker._release_all_live_domains(first, include_retained=True)
        else:
            domain._released = True
            worker._release_domain_handle(domain, first)
            worker._execute_pending_domain_releases(first)
        assert not domain.freed, "predecessor cleanup reclaimed a later registered user's domain"
        assert releases == [], "backend reclamation ran before the successor's retirement"
        worker._retire_run_domains(first)
        assert not domain.freed
        worker._retire_run_domains(successor)
        assert domain.freed and releases == [domain]
        worker._retire_run_domains(successor)
        assert releases == [domain]
    finally:
        worker._worker = None
        worker._building_run_resources = None
        worker._live_domains.clear()


@pytest.fixture(params=["host_build_graph", "tensormap_and_ringbuffer"])
def retained_state(monkeypatch, request):
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in range(2)]),
        transport="mailbox",
        platform="a2a3",
        runtime=request.param,
    )
    domain = CommDomainHandle(
        name="shared", workers=(0, 1), allocation_id=7, retain_after_run=True, _release_fn=lambda _handle: None
    )
    releases = []
    worker._worker = object()
    worker._live_domains[domain.name] = domain
    monkeypatch.setattr(worker_mod, "_callback_frame_for", lambda _worker: object())
    monkeypatch.setattr(worker, "_release_domain_now", lambda handle: releases.append(handle))
    try:
        yield worker, domain, releases
    finally:
        worker._worker = None
        worker._building_run_resources = None
        worker._live_domains.clear()


def test_retained_only_cleanup_skips_sweeps_and_keeps_successor_uses(retained_state):
    worker, shared, releases = retained_state
    other = CommDomainHandle(
        name="other", workers=(0, 1), allocation_id=8, retain_after_run=True, _release_fn=lambda _: None
    )
    worker._live_domains[other.name] = other
    worker._orch = SimpleNamespace(_release_run=lambda _: None)
    first, second = worker_mod._RunResources(), worker_mod._RunResources()
    for resources in (first, second):
        for domain in (shared, other):
            worker._record_domain_use(domain, resources)

    steps = []
    handle = worker_mod.RunHandle(worker, 1, (), first)
    assert worker._finalize_run_handle(handle, 1, None, _after_step=steps.append) is None
    assert {"pending_global_domains", "live_global_domains", "pending_domains", "live_domains"}.isdisjoint(steps)
    assert first.retired and not first.retained_domain_uses
    for domain in (shared, other):
        assert domain._run_uses == {id(second): second}
        domain.release()
    assert releases == []
    worker._retire_run_domains(second)
    assert len(releases) == 2 and shared.freed and other.freed


@pytest.mark.parametrize("successor_holds_backing", [False, True])
def test_release_after_sweep_selection_waits_for_last_use(retained_state, successor_holds_backing):
    worker, domain, releases = retained_state
    worker._orch = SimpleNamespace(_release_run=lambda _: None)
    first, second = worker_mod._RunResources(), worker_mod._RunResources()
    worker._record_domain_use(domain, first)
    if successor_holds_backing:
        worker._retain_native_domains(second)
        assert not second.live_domains and second.retained_domain_uses

    def release_after_selection(step):
        if step == "remote_frees":
            pool.submit(domain.release).result(timeout=5)
            assert first.pending_release_domains == [domain] and not releases

    handle = worker_mod.RunHandle(worker, 1, (), first)
    with ThreadPoolExecutor(max_workers=1) as pool:
        assert worker._finalize_run_handle(handle, 1, None, _after_step=release_after_selection) is None
    if successor_holds_backing:
        assert domain.released and not domain.freed and not releases
        worker._retire_run_domains(second)
    assert releases == [domain] and domain.freed and not domain._run_uses


def _run_with_two_domains(*, global_domains=False, retained=False):
    worker = Worker(WorkerSpec(4 if global_domains else 3))
    worker._worker = SimpleNamespace(check_control_payloads_retired=lambda: None, close=lambda: None)
    worker._orch = SimpleNamespace(_wait_run=lambda _: None, _release_run=Mock(), _cancel_wait_any=lambda: None)
    run = worker_mod.RunHandle(worker, 1, (object(),), completion=1)
    worker._accepted_run_handles.add(run)
    live = worker._live_global_domains if global_domains else worker._live_domains
    for identifier, name in enumerate(("A", "B"), start=1):
        domain = CommDomainHandle(
            name=name,
            allocation_id=identifier,
            domain_id=identifier if global_domains else None,
            retain_after_run=retained,
            _release_fn=lambda _: None,
        )
        live[name] = domain
        worker._record_domain_use(domain, run._resources)
    return worker, run, live["A"], live["B"]


@pytest.mark.parametrize("global_domains", [False, True], ids=["local", "global"])
@pytest.mark.parametrize("interrupt", [False, True], ids=["both-fail", "interrupt-live"])
def test_concurrent_pending_release_precedes_live_sweep(monkeypatch, global_domains, interrupt):
    worker, run, first, second = _run_with_two_domains(global_domains=global_domains)
    released = []
    first_error = RuntimeError("pending")
    second_error = KeyboardInterrupt("live") if interrupt else RuntimeError("live")

    def release(domain):
        released.append(domain)
        if domain is second:
            raise second_error
        if not interrupt:
            raise first_error

    def enqueue(step):
        if step == "remote_frees":
            pool.submit(first.release).result(timeout=5)

    monkeypatch.setattr(
        worker, "_release_global_domain_claimed" if global_domains else "_release_domain_claimed", release
    )
    monkeypatch.setattr(worker, "_finalize_run_handle", partial(worker._finalize_run_handle, _after_step=enqueue))
    expected = second_error if interrupt else first_error
    with ThreadPoolExecutor(max_workers=1) as pool:
        for _ in range(2):
            with pytest.raises(type(expected)) as caught:
                run.result()
            assert caught.value is expected
            assert released == [first, second]
    if interrupt:
        assert first.freed
    with pytest.raises(RuntimeError, match="unconfirmed"):
        worker.close()
    assert released == [first, second]


@pytest.mark.parametrize("at_retirement", [False, True], ids=["before-pending", "after-pending"])
def test_late_marker_error_does_not_mask_interrupted_use_retirement(monkeypatch, at_retirement):
    worker, run, first, second = _run_with_two_domains(retained=True)
    cleanup_error = worker_mod._DomainReleaseMarkerCleanupError("marker")
    callbacks = []
    run._completion_callback = callbacks.append
    lock = second._run_use_lock

    class InterruptOnce:
        def __enter__(self):
            second._run_use_lock = lock
            raise KeyboardInterrupt("interrupted use retirement")

        def __exit__(self, *_):
            pass

    def release(domain):
        if domain is first:
            raise cleanup_error

    def enqueue(step):
        if step == "remote_frees":
            pool.submit(first.release).result(timeout=5)

    def retire(resources):
        pool.submit(first.release).result(timeout=5)
        Worker._retire_run_domains(worker, resources)

    monkeypatch.setattr(worker, "_release_domain_claimed", release)
    monkeypatch.setattr(second, "_run_use_lock", InterruptOnce())
    if at_retirement:
        monkeypatch.setattr(worker, "_retire_run_domains", retire)
    else:
        monkeypatch.setattr(worker, "_finalize_run_handle", partial(worker._finalize_run_handle, _after_step=enqueue))
    with ThreadPoolExecutor(max_workers=1) as pool, pytest.raises(type(cleanup_error)) as caught:
        run.result()
    assert caught.value is cleanup_error
    assert first.freed and not first._run_uses
    assert id(run._resources) in second._run_uses
    assert len(callbacks) == 1 and isinstance(callbacks[0], worker_mod.RunReclamationUnconfirmed)
    assert callbacks[0].__cause__ is cleanup_error
    assert run in worker._abandoned_run_handles and run._keepalive
    worker._orch._release_run.assert_not_called()
    worker.close()
    assert not second._run_uses and not run._resources.retained_domain_uses
    assert run._keepalive is None


def test_interrupted_retirement_still_drops_other_retained_uses(retained_state, monkeypatch):
    worker, first, releases = retained_state
    second = CommDomainHandle(
        name="second", workers=(0, 1), allocation_id=8, retain_after_run=True, _release_fn=lambda _: None
    )
    resources = worker_mod._RunResources()
    for domain in (first, second):
        worker._record_domain_use(domain, resources)

    class InterruptedLock:
        def __enter__(self):
            raise KeyboardInterrupt("interrupted domain retirement")

        def __exit__(self, *_):
            pass

    monkeypatch.setattr(first, "_run_use_lock", InterruptedLock())
    with pytest.raises(KeyboardInterrupt, match="interrupted domain retirement"):
        worker._retire_run_domains(resources)
    assert id(resources) in first._run_uses
    assert not second._run_uses
    assert list(resources.retained_domain_uses.values()) == [first]
    assert not releases


def test_failed_retirement_still_frees_other_released_domain(retained_state, monkeypatch):
    worker, first, releases = retained_state
    second = CommDomainHandle(
        name="second", workers=(0, 1), allocation_id=8, retain_after_run=True, _release_fn=lambda _: None
    )
    worker._live_domains[second.name] = second
    producer = worker_mod._RunResources()
    consumer = worker_mod._RunResources()
    for resources in (producer, consumer):
        worker._building_run_resources = resources
        for domain in (first, second):
            worker._use_domain(domain)
    worker._building_run_resources = None
    for domain in (first, second):
        domain._released = True
        worker._release_domain_handle(domain, producer)
    worker._retire_run_domains(producer)
    assert not releases and not worker._live_domains

    def free(handle):
        if handle is first:
            raise RuntimeError("first domain release failed")
        releases.append(handle)

    monkeypatch.setattr(worker, "_release_domain_now", free)
    with pytest.raises(RuntimeError, match="first domain release failed"):
        worker._retire_run_domains(consumer)
    assert releases == [second] and second.freed
    assert not first.freed and not worker._cleanup_journal.empty
    assert not consumer.retained_domain_uses and not first._run_uses and not second._run_uses


@pytest.mark.parametrize("release_path", ["retired_handle", "failed_run_sweep"])
def test_deferred_release_relinquishes_name_while_earlier_run_uses_window(retained_state, release_path):
    worker, domain, releases = retained_state
    earlier = worker_mod._RunResources()
    later = worker_mod._RunResources()
    for resources in (earlier, later):
        worker._building_run_resources = resources
        worker._use_domain(domain)
    worker._building_run_resources = None
    if release_path == "retired_handle":
        worker._retire_run_domains(later)
        domain.release()
    else:
        later.domains_fenced = True
        worker._release_all_live_domains(later)
        worker._retire_run_domains(later)
    assert domain.released and not domain.freed and domain.name not in worker._live_domains
    replacement = CommDomainHandle(
        name=domain.name, workers=(0, 1), allocation_id=8, retain_after_run=True, _release_fn=lambda _: None
    )
    worker._live_domains[domain.name] = replacement
    worker._retire_run_domains(earlier)
    assert releases == [domain] and domain.freed
    assert worker._live_domains[domain.name] is replacement


@pytest.mark.parametrize("publication", ["handle_uses", "run_uses", "run_live"])
@pytest.mark.parametrize("committed", [False, True])
def test_interrupted_use_publication_leaves_no_retired_owner(retained_state, publication, committed):
    worker, domain, releases = retained_state
    resources = worker_mod._RunResources()

    class InterruptedDict(dict):
        armed = True

        def __setitem__(self, key, value):
            if self.armed:
                self.armed = False
                if committed:
                    super().__setitem__(key, value)
                raise KeyboardInterrupt("use publication")
            super().__setitem__(key, value)

    if publication == "handle_uses":
        domain._run_uses = InterruptedDict()
    elif publication == "run_uses":
        resources.retained_domain_uses = InterruptedDict()
    else:
        resources.live_domains = InterruptedDict()
    worker._building_run_resources = resources
    with pytest.raises(KeyboardInterrupt, match="use publication"):
        worker._use_domain(domain)
    worker._building_run_resources = None
    assert not resources.domains_fenced and releases == []
    worker._retire_run_domains(resources)
    assert resources.retained_domain_uses == {}
    assert all(use is not resources for use in domain._run_uses.values()), "retired run leaked in the domain use ledger"
    assert releases == [] and not domain.released


@pytest.mark.parametrize("stop_fails", [False, True])
def test_shared_window_waits_for_failed_runs_ccu_stop(retained_state, monkeypatch, native_host_memory, stop_fails):
    worker, domain, _ = retained_state
    entered = threading.Event()
    resume = threading.Event()
    released_ranks = []
    stop_attempts = 0
    native_closes = []

    def control(_kind, rank, _command, payload, _timeout):
        nonlocal stop_attempts
        phase = worker_mod._CCU_DOMAIN_REQUEST.unpack(payload)[2]
        if rank == 1 and phase == worker_mod._CCU_STOP_MISSIONS:
            entered.set()
            assert resume.wait(10)
            stop_attempts += 1
            if stop_fails and stop_attempts <= 2:
                raise RuntimeError("CCU mission stop unconfirmed")
        return payload

    worker._worker = SimpleNamespace(
        control_payload=control,
        control_release_domain=lambda rank, _request: released_ranks.append(rank),
        check_control_payloads_retired=lambda: None,
        close=lambda: native_closes.append(True),
    )
    monkeypatch.setattr(worker, "_chip_shms", [Mock(buf=bytearray(worker_mod.MAILBOX_FRAME_SIZE)) for _ in range(2)])
    monkeypatch.setattr(worker, "_release_domain_now", Worker._release_domain_now.__get__(worker))
    worker._orch = SimpleNamespace(
        _release_run=lambda _: None,
        _run_cancel_cleanup_failed=lambda _: False,
        _set_comm_execution_fence=lambda *_: None,
        _cancel_wait_any=lambda: None,
    )
    first, second = worker_mod._RunResources(), worker_mod._RunResources()
    for resources in (first, second):
        worker._building_run_resources = resources
        worker._use_domain(domain)
    first.ccu_domains[domain.allocation_id] = domain
    host_domain = None
    mapping = None
    if stop_fails:
        host_domain = CommDomainHandle(
            name="host", workers=(0, 1), allocation_id=8, retain_after_run=True, _release_fn=lambda _: None
        )
        owner = native_host_memory(size=64)
        mapping = HostBufferMapping(owner.name, owner.size)
        host_domain._host_mappings.append(mapping)
        worker._live_domains[host_domain.name] = host_domain
        worker._building_run_resources = first
        worker._use_domain(host_domain)
        host_domain.release()
        worker._building_run_resources = second
    domain.release()
    worker._building_run_resources = None

    producer = worker_mod.RunHandle(worker, 1, (domain,), first, completion=1)
    successor = worker_mod.RunHandle(worker, 2, (domain,), second, completion=2)
    worker._accepted_run_handles.update((producer, successor))
    native_error = RuntimeError("producer task failed")

    def wait(run_id, _timeout):
        if run_id == 1:
            raise native_error
        return True

    monkeypatch.setattr(worker, "_wait_run_handle", wait)
    with ThreadPoolExecutor(max_workers=1) as pool:
        producer_done = pool.submit(producer.wait)
        try:
            assert entered.wait(10)
            successor.wait()
            assert released_ranks == [] and not domain.freed
        finally:
            resume.set()
        with pytest.raises(RuntimeError, match="producer task failed"):
            producer_done.result(timeout=10)
    if stop_fails:
        assert not first.domains_fenced and not domain.freed and not released_ranks
        assert domain._run_uses[id(first)] is first and producer in worker._abandoned_run_handles
        assert host_domain is not None and mapping is not None
        # There are no real chip children in this control-channel fixture.
        with pytest.raises(RuntimeError, match="CCU mission stop unconfirmed"):
            worker.close()
        assert not native_closes and mapping._mmap is not None
        assert domain._run_uses[id(first)] is first
        assert host_domain._run_uses[id(first)] is first
        close_mapping = mapping.close

        def refuse_mapping_close():
            raise BufferError("parent mapping close unconfirmed")

        monkeypatch.setattr(mapping, "close", refuse_mapping_close)
        with pytest.raises(BufferError, match="parent mapping close unconfirmed"):
            worker.close()
        assert native_closes == [True] and mapping._mmap is not None
        assert host_domain._run_uses[id(first)] is first
        monkeypatch.setattr(mapping, "close", close_mapping)
        worker.close()
        assert native_closes == [True] and not released_ranks
        assert id(first) not in domain._run_uses and id(first) not in host_domain._run_uses
        assert first.retained_domain_uses == {}
        assert domain.freed and host_domain.freed
        assert host_domain._host_mappings == [] and mapping._mmap is None
    else:
        assert domain.freed and sorted(released_ranks) == [0, 1]


@pytest.mark.parametrize("wait_result", ["timeout", "context_refused"])
def test_unknown_native_fence_retains_domain_until_confirmed_retry(retained_state, monkeypatch, wait_result):
    worker, domain, releases = retained_state
    resources = worker_mod._RunResources()
    worker._building_run_resources = resources
    worker._use_domain(domain)
    worker._building_run_resources = None
    domain._released = True
    worker._release_domain_handle(domain, resources)
    native_run_releases = []
    worker._orch = SimpleNamespace(
        _release_run=lambda run_id: native_run_releases.append(run_id), _run_done=lambda _run_id: False
    )
    handle = worker_mod.RunHandle(worker, 9, (domain,), resources)
    worker._accepted_run_handles.add(handle)

    def unknown_fence(_run_id, _timeout):
        if wait_result == "context_refused":
            raise worker_mod.ExecutionContextRefused("no native completion verdict")
        return False

    monkeypatch.setattr(worker, "_wait_run_handle", unknown_fence)
    error_type = worker_mod.ExecutionContextRefused if wait_result == "context_refused" else TimeoutError
    with pytest.raises(error_type):
        handle.wait(0.01)
    assert not handle.done and not resources.domains_fenced and not resources.retired
    assert domain._run_uses[id(resources)] is resources
    assert domain in resources.pending_release_domains
    assert not domain.freed and releases == [] and native_run_releases == []
    monkeypatch.setattr(worker, "_wait_run_handle", lambda _run_id, _timeout: True)
    handle.wait(1)
    handle.wait(1)
    assert domain.freed and releases == [domain]
    assert domain._run_uses == {} and resources.retained_domain_uses == {}
    assert native_run_releases == [9]


@pytest.mark.parametrize("runtime", ["host_build_graph", "tensormap_and_ringbuffer"])
def test_close_waits_for_accepted_callback_before_domain_reclamation(monkeypatch, runtime):
    worker = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]), runtime=runtime)
    domain = CommDomainHandle(
        name="shared",
        workers=(),
        allocation_id=7,
        retain_after_run=True,
        _release_fn=lambda _handle: None,
        _release_scope=worker._domain_release_scope,
    )
    entered = threading.Event()
    resume = threading.Event()
    releases = []
    errors = []
    saved = []
    monkeypatch.setattr(worker, "_release_domain_now", lambda handle: releases.append(handle))

    def build(_orch, _args, _cfg):
        worker._use_domain(domain)
        saved.append(worker._building_run_resources)
        domain.release()
        entered.set()
        assert resume.wait(10)

    def submit():
        try:
            worker.submit(worker.register(build, kind="orch")).wait(10)
        except BaseException as exc:
            errors.append(exc)

    def release_after_close_claim():
        try:
            with worker._hierarchical_start_cv:
                assert worker._hierarchical_start_cv.wait_for(
                    lambda: worker._lifecycle is worker_mod._Lifecycle.CLOSED, timeout=10
                )
            assert not saved[0].domains_fenced and releases == [] and not domain.freed
        except BaseException as exc:
            errors.append(exc)
        finally:
            resume.set()

    submitter = threading.Thread(target=submit, daemon=True)
    observer = threading.Thread(target=release_after_close_claim, daemon=True)
    try:
        worker.init()
        worker._live_domains[domain.name] = domain
        submitter.start()
        assert entered.wait(10)
        observer.start()
        worker.close()
    finally:
        resume.set()
        if submitter.ident is not None:
            submitter.join(10)
        if observer.ident is not None:
            observer.join(10)
        worker.close()
    assert not submitter.is_alive() and not observer.is_alive() and errors == []
    assert domain.freed and releases == [domain]
    assert domain._run_uses == {}


def test_pure_retained_reuse_allows_preparation_but_release_keeps_cleanup_gate(retained_state):
    worker, domain, _releases = retained_state
    resources = worker_mod._RunResources()
    worker._building_run_resources = resources
    worker._use_domain(domain)
    worker._building_run_resources = None
    handle = worker_mod.RunHandle(worker, 21, (domain,), resources)
    worker._accepted_run_handles.add(handle)
    assert worker._cleanup_bearing_predecessor() is None, "pure retained reuse unnecessarily serializes preparation"
    domain._released = True
    worker._release_domain_handle(domain, resources)
    assert worker._cleanup_bearing_predecessor() is handle


@pytest.mark.parametrize("reason", ["existing_cleanup", "nonretained_domain"])
def test_retained_reuse_does_not_erase_real_cleanup_debt(retained_state, reason):
    worker, domain, _releases = retained_state
    resources = worker_mod._RunResources()
    if reason == "existing_cleanup":
        resources.requires_ordered_cleanup = True
    else:
        domain.retain_after_run = False
    worker._building_run_resources = resources
    worker._use_domain(domain)
    worker._building_run_resources = None
    handle = worker_mod.RunHandle(worker, 22, (domain,), resources)
    worker._accepted_run_handles.add(handle)
    assert worker._cleanup_bearing_predecessor() is handle


@pytest.mark.parametrize("runtime", ["host_build_graph", "tensormap_and_ringbuffer"])
@pytest.mark.parametrize("release_fails", [False, True])
def test_domain_release_control_round_precedes_successor_allocation(monkeypatch, runtime, release_fails):
    """Different collective controls must occupy every chip in the same order."""

    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in range(2)]),
        transport="mailbox",
        platform="a2a3",
        runtime=runtime,
    )
    entered = [threading.Event(), threading.Event()]
    resume = threading.Event()
    allocated = []
    attempted = threading.Event()
    errors_at_unlock = []

    lock = worker._domain_control_mu

    class ObservedLock:
        def __enter__(self):
            if not lock.acquire(blocking=False):
                attempted.set()
                lock.acquire()

        def __exit__(self, *_exc):
            errors_at_unlock.append(worker._comm_domain_error)
            lock.release()

    monkeypatch.setattr(worker, "_domain_control_mu", ObservedLock())

    class Controls:
        def control_release_domain(self, chip, _request):
            entered[chip].set()
            assert resume.wait(10)
            if release_fails and chip == 0:
                raise RuntimeError("rank zero release unconfirmed")

        def control_alloc_domain(self, chip, _request, reply_name):
            allocated.append(chip)
            reply = SharedMemory(name=reply_name)
            try:
                buf = reply.buf
                assert buf is not None
                worker_mod._DOMAIN_REPLY_HEADER.pack_into(buf, 0, 1, 0xC0, 0x1000, 4096, 0)
            finally:
                reply.close()

    worker._worker = Controls()
    worker._orch = SimpleNamespace(_set_comm_execution_fence=lambda *_: None)
    requests = {i: cast(SharedMemory, SimpleNamespace(name=f"request-{i}")) for i in range(2)}
    resources = worker_mod._RunResources()
    worker._building_run_resources = resources
    monkeypatch.setattr(worker, "_ensure_comm_base", lambda: None)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            release = pool.submit(
                worker._dispatch_control_domain,
                workers=(0, 1),
                request_shms=requests,
                reply_shms=None,
                op="release",
                allocation_id=7,
            )
            try:
                assert all(event.wait(10) for event in entered)
                allocate = pool.submit(
                    worker._allocate_domain, name="new", config=DomainConfig.capture((0, 1), 4096, (), False, ())
                )
                assert attempted.wait(10)
                assert not allocated
            finally:
                resume.set()
            if release_fails:
                with pytest.raises(RuntimeError, match="rank zero release unconfirmed") as failure:
                    release.result(timeout=10)
                with pytest.raises(RuntimeError, match="admission stopped") as refusal:
                    allocate.result(timeout=10)
                assert errors_at_unlock[0] is failure.value
                assert refusal.value.__cause__ is failure.value is worker._comm_domain_error
                assert not allocated and not worker._comm_domain_alloc_errors
                assert "new" not in worker._live_domains and "new" not in resources.live_domains
                assert not resources.requires_ordered_cleanup
            else:
                release.result(timeout=10)
                assert allocate.result(timeout=10) is worker._live_domains["new"]
                assert sorted(allocated) == [0, 1]
    finally:
        worker._worker = None
        worker._building_run_resources = None
        worker._live_domains.clear()


@pytest.mark.parametrize("runtime", ["host_build_graph", "tensormap_and_ringbuffer"])
@pytest.mark.parametrize("successor_op", ["alloc", "ccu_registration"])
def test_domain_release_control_round_precedes_successor_control(monkeypatch, runtime, successor_op):
    """Different collective controls must occupy every chip in the same order."""

    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in range(2)]),
        transport="mailbox",
        platform="a2a3",
        runtime=runtime,
    )
    entered = [threading.Event(), threading.Event()]
    resume = threading.Event()
    allocated = threading.Event()
    contended = threading.Event()

    class ObservedLock:
        def __init__(self):
            self.lock = threading.Lock()

        def __enter__(self):
            if not self.lock.acquire(blocking=False):
                contended.set()
                self.lock.acquire()
            return self

        def __exit__(self, *_args):
            self.lock.release()

    worker._domain_control_mu = ObservedLock()
    errors = []

    class Controls:
        def control_release_domain(self, chip, _request):
            entered[chip].set()
            assert resume.wait(10)

        def control_alloc_domain(self, _chip, _request, _reply):
            allocated.set()

        def control_payload(self, _kind, _chip, _command, payload, _timeout):
            allocated.set()
            return payload

    monkeypatch.setattr(worker, "_worker", Controls())
    requests = {i: cast(SharedMemory, SimpleNamespace(name=f"request-{i}")) for i in range(2)}
    replies = {i: cast(SharedMemory, SimpleNamespace(name=f"reply-{i}")) for i in range(2)}

    def dispatch(op):
        try:
            if op == "ccu_registration":
                worker._ccu_registration_collective(b"c" * 32)
                return
            worker._dispatch_control_domain(
                workers=(0, 1),
                request_shms=requests,
                reply_shms=replies if op == "alloc" else None,
                op=op,
                allocation_id=7 if op == "release" else 8,
            )
        except BaseException as exc:
            errors.append(exc)

    release = threading.Thread(target=dispatch, args=("release",))
    allocate = threading.Thread(target=dispatch, args=(successor_op,))
    release.start()
    try:
        assert all(event.wait(10) for event in entered)
        allocate.start()
        assert contended.wait(10), "successor did not reach the control-round lock"
        assert not allocated.is_set(), "successor allocation overlapped a release collective"
    finally:
        resume.set()
        release.join(10)
        if allocate.ident is not None:
            allocate.join(10)
        worker._worker = None
    assert not release.is_alive() and not allocate.is_alive()
    assert errors == []
    assert allocated.is_set()


def test_unconfirmed_ccu_stop_keeps_domain_use_unfenced(retained_state, monkeypatch):
    worker, domain, releases = retained_state
    resources = worker_mod._RunResources()
    worker._building_run_resources = resources
    worker._use_domain(domain)
    worker._building_run_resources = None
    worker._orch = SimpleNamespace(_run_cancel_cleanup_failed=lambda _run_id: False)
    handle = worker_mod.RunHandle(worker, 9, (domain,), resources)
    worker._accepted_run_handles.add(handle)
    original = RuntimeError("device failure")
    callbacks = []

    def completion(error):
        callbacks.append((error, handle in worker._accepted_run_handles, handle._cleanup_published))

    handle._completion_callback = completion

    def failed_run(_run_id, _timeout):
        raise original

    def unknown_stop(_resources, _error):
        raise RuntimeError("CCU stop unconfirmed")

    monkeypatch.setattr(worker, "_wait_run_handle", failed_run)
    monkeypatch.setattr(worker, "_stop_run_ccu_domains", unknown_stop)
    with pytest.raises(RuntimeError, match="device failure"):
        handle.wait(1)
    ((outcome, accepted, published),) = callbacks
    assert isinstance(outcome, worker_mod.RunReclamationUnconfirmed)
    assert outcome.__cause__ is original
    assert accepted and not published
    assert handle._cleanup_published and handle not in worker._accepted_run_handles
    assert not resources.domains_fenced and not resources.retired
    assert domain._run_uses[id(resources)] is resources
    assert not domain.freed and releases == []


@pytest.mark.parametrize("outcome", ["success", "rejected", "partial", "unknown", "release_failed"])
def test_multirank_execution_fence_tracks_backend_ownership(monkeypatch, outcome):
    worker = Worker(WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in range(2)]), transport="mailbox")
    resources = worker_mod._RunResources()
    worker._worker = object()
    worker._building_run_resources = resources
    enabled = set()
    changes = []

    def fence(allocation, value):
        changes.append((allocation, value))
        if value:
            enabled.add(allocation)
        else:
            enabled.discard(allocation)

    worker._orch = SimpleNamespace(_set_comm_execution_fence=fence)

    def owned_shms(_count, action, **kwargs):
        owner = SimpleNamespace(create=lambda size: SimpleNamespace(buf=bytearray(size)))
        result = action(owner)
        if kwargs.get("after_success"):
            kwargs["after_success"]()
        return result

    def dispatch(**kwargs):
        allocation = kwargs["allocation_id"]
        assert allocation in enabled, "backend side effects require the parent execution fence"
        if kwargs["op"] == "release":
            if outcome == "release_failed":
                raise RuntimeError("release unconfirmed")
            return
        for rank, reply in kwargs["reply_shms"].items():
            ownership = 1
            if outcome == "rejected" or (outcome == "partial" and rank == 1):
                ownership = worker_mod._DOMAIN_REPLY_REJECTED
            elif outcome == "unknown":
                ownership = 0
            worker_mod._DOMAIN_REPLY_HEADER.pack_into(reply.buf, 0, ownership, 0x1000, 0x2000, 4096, 0)
        if outcome in ("rejected", "partial", "unknown"):
            raise RuntimeError("allocation failed")

    monkeypatch.setattr(worker_mod, "_run_with_owned_shared_memory", owned_shms)
    monkeypatch.setattr(worker, "_ensure_comm_base", lambda: None)
    monkeypatch.setattr(worker, "_dispatch_control_domain", dispatch)
    try:
        if outcome in ("rejected", "partial", "unknown"):
            with pytest.raises(RuntimeError, match="allocation failed"):
                worker._allocate_domain(name="peer", config=DomainConfig.capture((0, 1), 4096, (), False, ()))
            assert bool(enabled) is (outcome != "rejected")
            assert [value for _, value in changes] == ([True, False] if outcome == "rejected" else [True])
        else:
            domain = worker._allocate_domain(name="peer", config=DomainConfig.capture((0, 1), 4096, (), False, ()))
            assert enabled == {domain.allocation_id}
            domain._released = True
            assert enabled, "logical release does not retire the physical execution fence"
            if outcome == "release_failed":
                with pytest.raises(RuntimeError, match="release unconfirmed"):
                    worker._release_domain_claimed(domain)
                assert enabled == {domain.allocation_id}
            else:
                worker._release_domain_claimed(domain)
                assert enabled == set()
                assert changes == [(domain.allocation_id, True), (domain.allocation_id, False)]
    finally:
        worker._worker = None
        worker._orch = None
        worker._building_run_resources = None
        worker._live_domains.clear()
        worker.close()


@pytest.mark.parametrize("runtime", ["host_build_graph", "tensormap_and_ringbuffer"])
def test_native_context_retention_defers_unrelated_domain_release(monkeypatch, runtime):
    """Native preparation conservatively retains even scalar-only contexts."""
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in range(2)]),
        transport="mailbox",
        platform="a2a3",
        runtime=runtime,
    )
    domain = CommDomainHandle(
        name="retained",
        workers=(0, 1),
        allocation_id=7,
        retain_after_run=True,
        _release_fn=lambda _handle: None,
    )
    first = worker_mod._RunResources()
    successor = worker_mod._RunResources()
    releases = []
    monkeypatch.setattr(worker_mod, "_callback_frame_for", lambda _worker: object())
    monkeypatch.setattr(worker, "_release_domain_now", lambda handle: releases.append(handle))
    worker._worker = object()
    worker._live_domains[domain.name] = domain
    try:
        worker._building_run_resources = first
        worker._use_domain(domain)
        worker._building_run_resources = successor
        worker._retain_native_domains(successor)
        assert not successor.live_domains, "lifetime retention must not invent execution dependencies"
        first.domains_fenced = True
        worker._release_all_live_domains(first, include_retained=True)
        worker._retire_run_domains(first)
        assert not domain.freed
        assert not releases
        worker._retire_run_domains(successor)
        assert domain.freed
        assert releases == [domain]
    finally:
        worker._worker = None
        worker._building_run_resources = None
        worker._live_domains.clear()
