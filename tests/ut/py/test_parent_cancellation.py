# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Cancellation reaches an executing nested graph while the parent still owns its task."""

import secrets
import sys
import tempfile
import threading
import time
import weakref
from pathlib import Path
from unittest.mock import Mock

import pytest
import simpler.worker as worker_mod
from simpler import WorkerSpec
from simpler._parent_cancel import MailboxCancellation, SessionCancellation, bind_parent_run
from simpler.buffer import create_host_shared_buffer, mint_owner_instance_id
from simpler.task_interface import TaskArgs
from simpler.worker import Worker


def _marker(token, name):
    return Path(tempfile.gettempdir()) / f"simpler-cancel-{token}-{name}"


def _wait_until(predicate):
    deadline = time.monotonic() + 6
    while not predicate():
        if time.monotonic() >= deadline:
            raise RuntimeError("peer progress deadline expired")
        time.sleep(0.01)


def run_peer(orch, args, _config):
    token, failing = args.scalar(0), args.scalar(1)
    if failing == 1:
        _wait_until(_marker(token, "started").exists)
        raise RuntimeError("test origin 106")
    _marker(token, "started").touch()
    _wait_until(orch._o._current_run_failed_for_test)
    _marker(token, "cancelled").touch()


def check_peer_exit(worker, nodes, remote):
    token = secrets.randbits(62)
    handle = worker.register(run_peer, kind="orch", level=3)
    worker.init()

    def parent(orch, _args, config):
        group_args = []
        for index, node in enumerate(nodes):
            args = TaskArgs()
            args.add_scalar(token)
            args.add_scalar(index)
            if remote:
                group_args.append(args)
            else:
                orch.submit_next_level(handle, args, config, worker=node)
        if remote:
            orch.submit_next_level_group(handle, group_args, config, workers=nodes)

    try:
        with pytest.raises(RuntimeError, match="test origin 106"):
            worker.run(worker.register(parent, kind="orch"))
        assert _marker(token, "cancelled").exists()
    finally:
        for name in ("started", "cancelled"):
            _marker(token, name).unlink(missing_ok=True)


def test_mailbox_cancellation_targets_the_requested_entry_after_graph_build():
    requested = set()
    watcher = MailboxCancellation(requested.__contains__)
    worker, orch = object(), Mock()
    delivered = threading.Event()
    orch._request_parent_cancel.side_effect = lambda _run: delivered.set()
    try:
        with watcher.watch(1) as first, watcher.watch(2) as second:
            with first.activate(worker):
                assert bind_parent_run(worker, orch, 16) is first
            with second.activate(worker):
                assert bind_parent_run(worker, orch, 17) is second
            assert bind_parent_run(worker, orch, 18) is None
            requested.add(1)
            assert delivered.wait(2)
            orch._request_parent_cancel.assert_called_once_with(16)
            delivered.clear()
            requested.add(2)
            assert delivered.wait(2)
            orch._request_parent_cancel.assert_called_with(17)
            assert orch._request_parent_cancel.call_count == 2
    finally:
        watcher.close()


def test_local_nested_running_graph_receives_parent_failure():
    stage = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
    with Worker(WorkerSpec(4, children=[stage, stage])) as worker:
        check_peer_exit(worker, [0, 1], False)


_cancel_output = None


def _touch_sequence(_orch, args, _config):
    assert _cancel_output is not None
    (_cancel_output / str(args.scalar(0))).touch()


def test_local_mailbox_cancel_between_decode_and_entry_skips_only_that_callback(tmp_path, monkeypatch):
    task_scope = MailboxCancellation.task
    load_word = worker_mod._mailbox_load_i32
    first = True

    def cancel_after_outer_check(self, addr, worker):
        nonlocal first
        if first:
            first = False
            worker_mod._mailbox_store_i32(addr, 1)
        return task_scope(self, addr, worker)

    def load_before_next_watcher_poll(addr):
        if threading.current_thread().name == "simpler-parent-cancel":
            return 0
        return load_word(addr)

    monkeypatch.setattr(MailboxCancellation, "task", cancel_after_outer_check)
    monkeypatch.setattr(worker_mod, "_mailbox_load_i32", load_before_next_watcher_poll)

    stage = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
    monkeypatch.setattr(sys.modules[__name__], "_cancel_output", tmp_path)
    with Worker(WorkerSpec(4, children=[stage])) as worker:
        node = 0
        handle = worker.register(_touch_sequence, kind="orch", level=3)
        worker.init()

        def parent(orch, args, config):
            orch.submit_next_level(handle, args, config, worker=node)

        parent_entry = worker.register(parent, kind="orch")
        for sequence in (9, 10):
            args = TaskArgs()
            args.add_scalar(sequence)
            if sequence == 9:
                with pytest.raises(RuntimeError, match="peer error 108"):
                    worker.run(parent_entry, args)
            else:
                worker.run(parent_entry, args)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["10"]


@pytest.mark.parametrize("abandon_error", [None, MemoryError, RuntimeError, SystemExit])
def test_mailbox_watcher_quarantines_unexpected_cancel_error_and_serves_next_task(abandon_error, caplog):
    requested = set()
    watcher = MailboxCancellation(requested.__contains__)
    worker, orch = object(), Mock()
    attempted, delivered = threading.Event(), threading.Event()
    orch._request_parent_cancel.side_effect = RuntimeError("unexpected cancellation failure")

    def abandon(run_id):
        attempted.set()
        if abandon_error is not None:
            raise abandon_error(f"quarantine failed for run {run_id}")

    orch._abandon_parent_cancel.side_effect = abandon
    try:
        with watcher.task(1, worker):
            bind_parent_run(worker, orch, 19)
            requested.add(1)
            assert attempted.wait(2)
        orch._request_parent_cancel.side_effect = lambda _run: delivered.set()
        with watcher.task(2, worker):
            bind_parent_run(worker, orch, 20)
            requested.add(2)
            assert delivered.wait(2)
    finally:
        watcher.close()
    orch._abandon_parent_cancel.assert_called_once_with(19)
    failures = [r for r in caplog.records if "isolation is unconfirmed" in r.getMessage()]
    if abandon_error is None:
        assert not failures
    else:
        (failure,) = failures
        assert failure.exc_info and isinstance(failure.exc_info[1], abandon_error)


@pytest.mark.parametrize("abandon_error", [None, MemoryError, RuntimeError, SystemExit])
def test_session_cancellation_quarantines_unexpected_cancel_error_and_serves_next_task(abandon_error, caplog):
    cancel = SessionCancellation()
    worker, orch = object(), Mock()
    orch._request_parent_cancel.side_effect = RuntimeError("unexpected cancellation failure")

    def abandon(run_id):
        if abandon_error is not None:
            raise abandon_error(f"quarantine failed for run {run_id}")

    orch._abandon_parent_cancel.side_effect = abandon
    with cancel.task(1, worker):
        bind_parent_run(worker, orch, 19)
        cancel.request(1)
    orch._request_parent_cancel.side_effect = None
    with cancel.task(2, worker):
        bind_parent_run(worker, orch, 20)
        cancel.request(2)
    orch._abandon_parent_cancel.assert_called_once_with(19)
    orch._request_parent_cancel.assert_called_with(20)
    failures = [r for r in caplog.records if "isolation is unconfirmed" in r.getMessage()]
    if abandon_error is None:
        assert not failures
    else:
        (failure,) = failures
        assert failure.exc_info and isinstance(failure.exc_info[1], abandon_error)


@pytest.mark.parametrize("fail_diagnostic", [False, True], ids=["poll-first", "diagnostic-oom"])
def test_unsettled_parent_cancel_retains_running_work_and_refuses_a_successor(tmp_path, monkeypatch, fail_diagnostic):
    started, release = tmp_path / "started", tmp_path / "release"

    def hold_resource(_args):
        started.touch()
        _wait_until(release.exists)

    with Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")])) as worker:
        sub = worker.register(hold_resource, kind="sub")
        worker.init()
        assert worker._orch is not None
        real_cancel = worker._orch._request_parent_cancel

        def fail_cleanup(run_id):
            real_cancel(run_id)
            raise MemoryError("injected cancellation cleanup failure")

        request = Mock(side_effect=fail_cleanup)
        monkeypatch.setattr(worker._orch, "_request_parent_cancel", request)
        backing = create_host_shared_buffer(128, mint_owner_instance_id(), 1)

        def graph(orch, _args, _cfg):
            worker._register_worker_chip_orch_comm_host_buffer(backing)
            orch.submit_sub(sub)

        # The graph owns the mapping until the RunHandle releases its keepalive.
        release_backing = weakref.finalize(graph, backing.close)
        cancel = SessionCancellation()
        try:
            with cancel.task(1, worker):
                handle = worker.submit(worker.register(graph, kind="orch"))
                del graph
                _wait_until(started.exists)
                notifier = threading.Thread(target=cancel.request, args=(1,), daemon=True)
                notifier.start()
                notifier.join(1)
                assert not notifier.is_alive()
                assert request.call_count == 2
                if fail_diagnostic:
                    native_wait = worker._orch._wait_run_for

                    def exhaust_diagnostic(run_id, timeout):
                        with pytest.raises(RuntimeError, match="peer error 108.*cleanup failed"):
                            native_wait(run_id, timeout)
                        raise MemoryError("failed to construct the cancellation diagnostic")

                    monkeypatch.setattr(worker._orch, "_wait_run_for", exhaust_diagnostic)
                    with pytest.raises(MemoryError, match="cancellation diagnostic"):
                        handle.result(timeout=2)
                else:
                    # No waiter has observed or cached the failure yet.
                    assert handle.done
                    with pytest.raises(RuntimeError, match="peer error 108.*cleanup failed"):
                        handle.result(timeout=2)
                assert handle._resources.worker_chip_orch_comm_host_buffers[backing.base] == 128
                assert release_backing.alive
                assert handle in worker._abandoned_run_handles and handle._keepalive is not None
                with pytest.raises(RuntimeError, match="no further work is admitted"):
                    worker.submit(worker.register(lambda *_args: None, kind="orch"))
        finally:
            release.touch()
    assert not release_backing.alive
    assert backing.closed


@pytest.mark.direct_mpi
def test_mpi_group_submission_propagates_parent_failure(require_mpi):
    require_mpi(native=True, default_mpich=True)
    stage = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
    with Worker(WorkerSpec(4, children=[stage, stage]), platform="a2a3sim", transport="mpi") as worker:
        check_peer_exit(worker, worker._mpi_direct_worker_ids, True)
