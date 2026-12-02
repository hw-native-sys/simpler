# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""P0.2-c cooperative init cancellation and retryable resource cleanup journal."""

import contextlib
import os
import threading
import uuid
from pathlib import Path
from unittest.mock import Mock

import pytest
import simpler.worker as worker_mod
from simpler.mpi_direct_topology import MpiDirectTopology
from simpler.worker import CleanupJournal, Worker, _Lifecycle, _shm_name

from ._harness import TEST_WALL_BUDGET_S, TickingClock, hard_timeout

_TEST_WALL_BUDGET_S = TEST_WALL_BUDGET_S
_DEADLINE_AFTER_WATCHDOG_S = 2 * _TEST_WALL_BUDGET_S
_hard_timeout = hard_timeout


def _run_catch(fn):
    try:
        fn()
        return None
    except BaseException as e:
        return e


def _startup_root():
    topology = MpiDirectTopology.local("a2a3sim", device_ids=[], num_sub_workers=1)
    worker = Worker(level=3, num_sub_workers=1, startup_timeout_s=_DEADLINE_AFTER_WATCHDOG_S)
    hub = Mock(session_snapshot=Mock(return_value=(False, "", ())))
    worker._configure_mpi_direct(topology, 1, hub, start_progress=lambda: None)
    return worker


def _comm_marker_owner(monkeypatch, tmp_path):
    worker = Worker(level=3, num_sub_workers=0)
    worker._assign_shm_namespace()
    monkeypatch.setattr(worker_mod, "_COMM_ROOTINFO_DIR", str(tmp_path))
    return worker, Path(worker._comm_plan_rootinfo_path())


class TestCleanupJournal:
    def test_empty_drive_returns_none(self):
        j = CleanupJournal()
        assert j.empty
        assert j.drive() is None

    def test_success_removes_entry(self):
        j = CleanupJournal()
        called = []
        j.add("child", "test", lambda: called.append(1))
        assert not j.empty
        assert j.drive() is None
        assert j.empty
        assert called == [1]

    def test_failure_keeps_entry(self):
        j = CleanupJournal()
        j.add("child", "test", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        err = j.drive()
        assert err is not None
        assert "boom" in str(err)
        assert not j.empty

    def test_failed_entry_retryable(self):
        j = CleanupJournal()
        attempts = []

        def fail_then_ok():
            attempts.append(1)
            if len(attempts) == 1:
                raise RuntimeError("first attempt fails")

        j.add("child", "test", fail_then_ok)
        assert j.drive() is not None
        assert not j.empty
        assert j.drive() is None
        assert j.empty
        assert attempts == [1, 1]

    def test_all_entries_attempted_on_failure(self):
        j = CleanupJournal()
        called = []
        j.add("child", "a", lambda: called.append("ok"))
        j.add("child", "b", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        j.add("child", "c", lambda: called.append("also_ok"))
        err = j.drive()
        assert err is not None
        assert called == ["ok", "also_ok"]
        assert not j.empty
        assert len(j) == 1

    def test_errors_accumulated(self):
        j = CleanupJournal()
        j.add("child", "a", lambda: (_ for _ in ()).throw(ValueError("a")))
        j.add("child", "b", lambda: (_ for _ in ()).throw(TypeError("b")))
        j.drive()
        assert len(j.errors) == 2

    def test_extend(self):
        j = CleanupJournal()
        called = []
        j.extend([("child", "a", lambda: called.append("a")), ("child", "b", lambda: called.append("b"))])
        j.drive()
        assert j.empty
        assert called == ["a", "b"]


class TestCloseDuringInitializing:
    def test_close_cancels_init_reaches_closed(self, monkeypatch):
        entered = threading.Event()
        release = threading.Event()
        cancel_latched = threading.Event()

        def paused_start(self):
            entered.set()
            assert release.wait(10.0)
            self._mpi_direct_session.active = True

        monkeypatch.setattr(Worker, "_start_hierarchical", paused_start)
        w = _startup_root()
        real_monotonic = worker_mod._monotonic

        def observe_cancel():
            if w._cancel_token:
                cancel_latched.set()
            return real_monotonic()

        monkeypatch.setattr(worker_mod, "_monotonic", observe_cancel)

        def owner_body():
            _run_catch(w.init)

        it = threading.Thread(target=owner_body)
        it.start()
        try:
            with _hard_timeout(_TEST_WALL_BUDGET_S):
                assert entered.wait(3.0)
                close_result: list = []
                ct = threading.Thread(target=lambda: close_result.append(_run_catch(w.close)))
                ct.start()
                assert cancel_latched.wait(3.0)
                release.set()
                ct.join(10.0)
                it.join(10.0)
                assert close_result == [None]
                assert w._lifecycle is worker_mod._Lifecycle.CLOSED
        finally:
            release.set()
            it.join(10.0)

    def test_uncooperative_init_bounds_the_close_wait(self, monkeypatch):
        """An init blocked past every cooperative point makes close() raise on
        its unwind deadline instead of blocking forever."""
        entered = threading.Event()
        release = threading.Event()

        def paused_start(self):
            entered.set()
            assert release.wait(30.0)
            self._mpi_direct_session.active = True

        monkeypatch.setattr(Worker, "_start_hierarchical", paused_start)
        monkeypatch.setattr(worker_mod, "_CLOSE_CANCEL_UNWIND_TIMEOUT_S", 0.5)
        clock = TickingClock()
        monkeypatch.setattr(worker_mod, "_monotonic", clock.monotonic)
        w = _startup_root()

        def owner_body():
            _run_catch(w.init)

        it = threading.Thread(target=owner_body)
        it.start()
        try:
            with _hard_timeout(_TEST_WALL_BUDGET_S):
                assert entered.wait(3.0)
                err = _run_catch(w.close)
                assert isinstance(err, RuntimeError)
                assert "did not unwind" in str(err)
                assert w._lifecycle is worker_mod._Lifecycle.INITIALIZING
        finally:
            release.set()
            it.join(10.0)

    def test_same_thread_close_during_init_rejected(self, monkeypatch):
        entered = threading.Event()
        release = threading.Event()

        def paused_start(self):
            entered.set()
            err = _run_catch(self.close)
            assert isinstance(err, RuntimeError)
            assert "init-owner" in str(err)
            assert release.wait(10.0)
            self._mpi_direct_session.active = True

        monkeypatch.setattr(Worker, "_start_hierarchical", paused_start)
        w = _startup_root()
        try:
            with _hard_timeout(_TEST_WALL_BUDGET_S):
                release.set()
                w.init()
                assert w._lifecycle is worker_mod._Lifecycle.READY
        finally:
            w.close()


class TestClosedAbsorption:
    def test_closed_absorbing(self):
        w = Worker(level=3, num_sub_workers=1)
        w.register(lambda args: None)
        with w._hierarchical_start_cv:
            w._lifecycle = _Lifecycle.INITIALIZING
        with w._hierarchical_start_cv:
            w._lifecycle = _Lifecycle.CLOSED
        with w._hierarchical_start_cv:
            if w._lifecycle is _Lifecycle.INITIALIZING:
                w._lifecycle = _Lifecycle.FAILED
        assert w._lifecycle is worker_mod._Lifecycle.CLOSED
        w.close()


class TestJournalRetryOnClose:
    def test_domain_retirement_error_survives_failed_rank_resource_cleanup(self, monkeypatch):
        worker = Worker(level=3, num_sub_workers=0)
        domain = worker_mod.CommDomainHandle(
            name="rejected", workers=(), contexts={}, allocation_id=7, _release_fn=lambda _handle: None
        )
        domain._released = True
        worker._domain_free_results[7] = RuntimeError("backend reclamation failed")
        worker._defer_domain_retirement(domain)
        cleanup_error = RuntimeError("rank heap cleanup failed")
        with monkeypatch.context() as patch:
            patch.setattr(worker, "_release_named_heap_backings", Mock(side_effect=[cleanup_error, None]))
            with pytest.raises(RuntimeError, match="window reclamation is unconfirmed") as failure:
                worker._teardown_ready_tree()
            assert failure.value.__cause__ is cleanup_error
            assert not domain.freed
        with pytest.raises(RuntimeError, match="window reclamation is unconfirmed"):
            worker._teardown_ready_tree()
        assert not domain.freed
        worker._domain_free_results[7] = None
        worker.close()
        assert domain.freed

    def test_rank_heap_journal_runs_after_native_shutdown(self, monkeypatch):
        worker = Worker(level=3, num_sub_workers=0)
        events = []
        worker._worker = Mock(close=Mock(side_effect=lambda: events.append("shutdown")))
        monkeypatch.setattr(worker, "_release_named_heap_backings", lambda: events.append("unlink"))
        worker._teardown_ready_tree()
        assert events == ["shutdown", "unlink"]
        assert worker._cleanup_journal.empty

    def test_transient_marker_cleanup_retries_after_close(self, monkeypatch, tmp_path):
        worker, rootinfo = _comm_marker_owner(monkeypatch, tmp_path)
        rootinfo.touch()
        unlink_markers = worker._unlink_comm_markers
        failed = False

        def transient_failure():
            nonlocal failed
            if not failed:
                failed = True
                raise PermissionError("transient marker unlink")
            unlink_markers()

        monkeypatch.setattr(worker, "_unlink_comm_markers", transient_failure)
        worker._cleanup_journal.add("shm", "comm markers", transient_failure)
        with pytest.raises(PermissionError, match="transient marker unlink"):
            worker.close()
        assert not worker._cleanup_journal.empty and rootinfo.is_file()
        assert worker._lifecycle is _Lifecycle.CLOSED
        worker.close()
        assert worker._cleanup_journal.empty and not rootinfo.exists()

    @pytest.mark.parametrize("startup_abort", [False, True])
    @pytest.mark.parametrize(
        ("method_name", "kind"),
        [
            ("_sweep_region_instances", "region"),
            ("_release_all_live_domains", "domain"),
            ("_flush_pending_remote_frees", "remote"),
            ("_release_all_buffers", "buffer"),
        ],
    )
    def test_both_teardown_paths_retry_each_resource_class(self, monkeypatch, startup_abort, method_name, kind):
        w = Worker(level=3, num_sub_workers=0)
        attempts = []

        def fail_then_ok():
            attempts.append(1)
            if len(attempts) == 1:
                raise RuntimeError(f"injected {kind} cleanup failure")

        monkeypatch.setattr(w, method_name, fail_then_ok)
        with pytest.raises(RuntimeError, match=f"injected {kind}"):
            w._teardown_worker_tree(startup_abort=startup_abort)
        assert len(w._cleanup_journal) == 1

        w._teardown_worker_tree(startup_abort=startup_abort)
        assert w._cleanup_journal.empty
        assert attempts == [1, 1]


class TestShmNames:
    def test_shm_name_with_token(self):
        assert _shm_name("abc123456789", "sub-0") == "sp-abc12345-sub-0"

    def test_shm_name_without_token(self):
        assert _shm_name("", "sub-0") is None

    def test_rank_owned_heap_unlink_retries_without_releasing_other_rank_backings(self, monkeypatch):
        owner, other = Worker(level=3), Worker(level=3)
        owner._assign_shm_namespace()
        other._assign_shm_namespace()
        assert owner._shm_token != other._shm_token
        backings = []
        try:
            for worker in (owner, other):
                name = _shm_name(worker._shm_token, "heap-0")
                shm = worker_mod.SharedMemory(name=name, create=True, size=8)
                worker._named_heap_backings.append(shm)
                backings.append(shm)
            with monkeypatch.context() as patch:
                patch.setattr(backings[0], "unlink", Mock(side_effect=PermissionError("owner unlink failed")))
                with pytest.raises(PermissionError, match="owner unlink failed"):
                    owner._teardown_ready_tree()
                assert len(owner._cleanup_journal) == 1
            owner._teardown_ready_tree()
            assert owner._cleanup_journal.empty
            with pytest.raises(FileNotFoundError):
                worker_mod.SharedMemory(name=backings[0].name)
            foreign = worker_mod.SharedMemory(name=backings[1].name)
            foreign.close()
        finally:
            for shm in backings:
                shm.close()
                with contextlib.suppress(FileNotFoundError):
                    shm.unlink()

    def test_comm_marker_sweep_retries_unlink(self, monkeypatch, tmp_path):
        owner, rootinfo_path = _comm_marker_owner(monkeypatch, tmp_path)
        group = os.getpgrp()
        directory, rootinfo = rootinfo_path.parent, rootinfo_path.name
        marker = directory / f"{rootinfo}.destroy_failed.1"
        other_rootinfo = f"pto_multi_comm_{uuid.uuid4().hex}_{group:x}.bin"
        unrelated = tmp_path / f"{other_rootinfo}.destroy_released.1.2"
        unrelated_ready = tmp_path / f"barrier_{other_rootinfo}_alloc_1_host_ready_1_1.ready"
        unrelated_pending = tmp_path / f"barrier_{other_rootinfo}_alloc_2_host_ready_1_1.ready.tmp"
        blocked = directory / f"{rootinfo}.destroy_released.1.1"
        blocked.mkdir()
        release = directory / f"{rootinfo}.destroy_released.1.2"
        ready = directory / f"barrier_{rootinfo}_alloc_1_host_ready_1_1.ready"
        pending = directory / f"barrier_{rootinfo}_alloc_2_host_ready_1_1.ready.tmp"
        failed = directory / f"barrier_{rootinfo}_alloc_1_host_failed_1_0.ready"
        rootinfo_file = directory / rootinfo
        init_pending = directory / f"{rootinfo}.tmp.123"
        init_ready = directory / f"barrier_{rootinfo}_rootinfo_ready_1_0.ready"
        owned = (marker, release, ready, pending, failed, rootinfo_file, init_pending, init_ready)
        for path in (*owned, unrelated, unrelated_ready, unrelated_pending):
            path.touch()

        unlink = os.unlink

        def fail_unlink(path, *args, **kwargs):
            if os.fspath(path) == str(failed):
                raise PermissionError("injected marker unlink failure")
            unlink(path, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(os, "unlink", fail_unlink)
            with pytest.raises(PermissionError, match="injected marker unlink failure"):
                owner._teardown_ready_tree()
            assert failed.exists()

        assert owner._cleanup_journal.drive_kinds({"shm"}) is None
        assert owner._cleanup_journal.empty
        assert all(not path.exists() for path in owned)
        assert unrelated.exists() and unrelated_ready.exists() and unrelated_pending.exists() and blocked.is_dir()

    def test_failed_comm_init_reclaims_owned_files(self, monkeypatch, tmp_path):
        owner, rootinfo = _comm_marker_owner(monkeypatch, tmp_path)
        names = (
            rootinfo.name,
            f"{rootinfo.name}.tmp.123",
            f"{rootinfo.name}.destroy_failed.1",
            f"{rootinfo.name}.destroy_released.1.0",
            f"{rootinfo.name}.destroy_released.1.0.tmp",
            f"barrier_{rootinfo.name}_rootinfo_ready_1_0.ready",
            f"barrier_{rootinfo.name}_rootinfo_ready_1_0.ready.tmp",
            f"barrier_{rootinfo.name}_destroy_1_0.ready",
            f"barrier_{rootinfo.name}_destroy_departed_1_0.ready.tmp",
            f"barrier_{rootinfo.name}_fabric_announce_1_0.ready.tmp.123",
            f"barrier_{rootinfo.name}_alloc_2_ipc_announce_1_0.ready.tmp.123",
            f"barrier_{rootinfo.name}_alloc_2_host_ready_1_0.ready.tmp",
        )
        for name in names:
            (rootinfo.parent / name).touch()
        sibling = Worker(level=3, num_sub_workers=0)
        sibling._assign_shm_namespace()
        sibling_rootinfo = Path(sibling._comm_plan_rootinfo_path())
        sibling_rootinfo.touch()
        sibling_marker = sibling_rootinfo.with_name(f"barrier_{sibling_rootinfo.name}_rootinfo_ready_1_0.ready")
        sibling_marker.touch()
        owner._teardown_worker_tree(startup_abort=True)

        assert owner._cleanup_journal.empty
        assert not rootinfo.parent.exists() and not rootinfo.parent.parent.exists()
        assert sibling_rootinfo.is_file() and sibling_marker.is_file()

    def test_missing_comm_marker_namespace_has_no_cleanup_debt(self, monkeypatch, tmp_path):
        worker = Worker(level=3, num_sub_workers=0)
        worker._assign_shm_namespace()
        monkeypatch.setattr(worker_mod, "_COMM_ROOTINFO_DIR", str(tmp_path))

        worker._unlink_comm_markers()

        assert not list(tmp_path.iterdir())

    def test_empty_comm_marker_directory_retries_removal(self, monkeypatch, tmp_path):
        owner, rootinfo = _comm_marker_owner(monkeypatch, tmp_path)
        directory = rootinfo.parent
        assert directory.is_dir() and not list(directory.iterdir())
        rmdir = os.rmdir

        def fail_namespace_removal(path, *args, **kwargs):
            if os.fspath(path) == str(directory.parent):
                raise PermissionError("injected namespace removal failure")
            return rmdir(path, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(os, "rmdir", fail_namespace_removal)
            with pytest.raises(PermissionError, match="injected namespace removal failure"):
                owner._teardown_ready_tree()
        assert directory.parent.is_dir() and not directory.exists()

        assert owner._cleanup_journal.drive_kinds({"shm"}) is None
        assert owner._cleanup_journal.empty and not directory.parent.exists()


class TestNewWorkerClose:
    def test_new_worker_close_journal_empty(self):
        w = Worker(level=3, num_sub_workers=1)
        w.close()
        assert w._cleanup_journal.empty
        assert w._lifecycle is worker_mod._Lifecycle.CLOSED
