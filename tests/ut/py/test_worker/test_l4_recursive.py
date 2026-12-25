# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for L4 → L3 → L2 recursive Worker composition.

L4 Worker dispatches to L3 Worker children (PROCESS mode). Each L3 Worker
has its own SubWorkers. Verifies the full DAG completes and sub callables
at L3 level see correct data.

The dataflow tests use SubWorkers. Chip registration uses a simulation
kernel and the native test harness for fault injection.
"""

from __future__ import annotations

import ast
import os
import struct
import threading
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import pytest
from simpler import WorkerSpec
from simpler.buffer import mint_owner_instance_id, wrap_device_malloc
from simpler.task_interface import CallConfig, TaskArgs, TaskHandle
from simpler.worker import RunHandle, Worker, _CloseAttempt, _Lifecycle, attach_exception_note

from tests.st.worker.comm_region.recursive_single_owner._helpers import close_owned_workers

from ._harness import (
    SIM_PLATFORM,
    TEST_WALL_BUDGET_S,
    _FakeChipImpl,
    chip_callable,
    hard_timeout,
    install_fake_chip,
    requires_sim_binaries,
    sim_binaries_available,
)

_OID = mint_owner_instance_id()
_HOSTBUF = bytearray(64)


def _dev_handle(ptr: int, *, wid: int = 0):
    return wrap_device_malloc(ptr, 64, _OID, buffer_id=ptr, owner_worker_id=wid)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _noop_stage(orch, args, cfg):
    pass


def _make_shared_counter(slots: int = 1):
    """Allocate `slots` 4-byte shared counters accessible from forked subprocesses.

    `_increment_counter` is a non-atomic read-modify-write, so a slot tolerates
    at most one writing process: two processes that read before either writes
    both store the same value and one increment is lost. A test whose
    increments come from more than one process must give each process its own
    slot.
    """
    shm = SharedMemory(create=True, size=4 * slots)
    buf = shm.buf
    assert buf is not None
    for slot in range(slots):
        struct.pack_into("i", buf, 4 * slot, 0)
    return shm, buf


def _read_counter(buf, slot: int = 0) -> int:
    return struct.unpack_from("i", buf, 4 * slot)[0]


def _increment_counter(buf, slot: int = 0) -> None:
    v = struct.unpack_from("i", buf, 4 * slot)[0]
    struct.pack_into("i", buf, 4 * slot, v + 1)


def _dispatch_chip(orch, args, config):
    orch.submit_next_level(args.handle(0), TaskArgs(), config, worker=0)


def _dispatch_sub(orch, args, _config):
    for i in range(args.scalar(0)):
        orch.submit_sub(args.handle(i), TaskArgs(), worker=i)


def _with_handles(*handles):
    task = TaskArgs()
    task.add_scalar(len(handles))
    for handle in handles:
        task.add_handle(handle)
    return task


def _capture_stage(_orch, _args, config):
    directory = Path(config.output_prefix)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "probe.txt").write_text(str(os.getpid()))


class TestL4Validation:
    def test_device_mem_on_l4_rejected(self):
        # L4 has no chip mailboxes — device memory ops must be rejected rather than silently dispatch
        # CTRL_MALLOC/FREE/COPY to a next_level (L3 worker) child whose `_child_worker_loop` doesn't
        # recognise them and would return a garbage pointer from an uninitialised mailbox result slot.
        stage = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
        w4 = Worker(WorkerSpec(4, children=[stage]))
        w4.init()
        try:
            with pytest.raises(NotImplementedError, match="L2 or L3"):
                w4.device_memory(worker_id=0)
            with pytest.raises(IndexError, match="out of range"):
                w4.copy_to(_dev_handle(0xDEAD, wid=0), _HOSTBUF)
            with pytest.raises(IndexError, match="out of range"):
                w4.copy_from(_HOSTBUF, _dev_handle(0xBEEF, wid=0))
        finally:
            w4.close()


@pytest.fixture(scope="class")
def empty_kernel():
    if not sim_binaries_available("a5sim", "host_build_graph"):
        pytest.skip("a5sim host_build_graph runtime binaries not built")

    from tests.st.a5.host_build_graph.empty_lifecycle.test_empty_lifecycle import (  # noqa: PLC0415
        TestHbgEmptyLifecycle,
    )

    return TestHbgEmptyLifecycle().build_callable("a5sim")


class TestL4DynamicRegister:
    """Parent and child registration lifetimes across nested mailboxes."""

    @requires_sim_binaries
    def test_rejected_group_does_not_retain_nested_chips(self, monkeypatch):
        install_fake_chip(monkeypatch)
        chip_stage = WorkerSpec(3, children=[WorkerSpec(2, device_id=0)])
        cpu_stage = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
        spec = WorkerSpec(4, children=[chip_stage, cpu_stage, cpu_stage])
        with Worker(spec, platform=SIM_PLATFORM, transport="mailbox") as parent, hard_timeout(TEST_WALL_BUDGET_S):
            entry = parent.register(_noop_stage, kind="orch", level=3)
            chip = parent.register(chip_callable())
            parent.init()
            parent._unavailable_scheduler_children.add(1)

            def dispatch(orch, args, cfg):
                with pytest.raises(RuntimeError, match="worker 1"):
                    orch.submit_next_level_group(entry, [TaskArgs(), TaskArgs()], cfg, workers=[0, 1])
                orch.submit_next_level(entry, TaskArgs(), cfg, worker=2)

            run = parent.submit(parent.register(dispatch, kind="orch"))
            try:
                parent.unregister(chip)
            finally:
                run.wait()

    @pytest.mark.parametrize("child_first", [False, True])
    def test_scoped_chip_survives_other_owner_until_retirement(self, empty_kernel, child_first):
        stage = WorkerSpec(3, name="l3", children=[WorkerSpec(2, device_id=0)])
        spec = WorkerSpec(4, children=[stage])
        with (
            Worker(spec, platform="a5sim", runtime="host_build_graph", transport="mailbox", disable_pgo=True) as root,
            hard_timeout(TEST_WALL_BUDGET_S),
        ):
            child = root.child("l3")
            stage_entry = child.register(_dispatch_chip, kind="orch")
            shared = root.register(empty_kernel)
            root.init()
            scoped = child.register(empty_kernel)
            if child_first:
                child.unregister(scoped)
                owner, active = root, shared
            else:
                root.unregister(shared)
                owner, active = child, scoped

            def dispatch(orch, args, cfg):
                orch.submit_next_level(stage_entry, _with_handles(active), cfg, worker=0)

            run = root.submit(root.register(dispatch, kind="orch"))
            try:
                with pytest.raises(RuntimeError, match="unretired"):
                    owner.unregister(active)
            finally:
                run.wait()
            owner.unregister(active)
            with pytest.raises(KeyError, match="not live"):
                owner.unregister(active)

    @requires_sim_binaries
    def test_unrelated_run_does_not_retain_a_scoped_program(self, monkeypatch):
        install_fake_chip(monkeypatch)
        stages = [
            WorkerSpec(3, name=name, children=[WorkerSpec(2, device_id=device)])
            for device, name in enumerate(("l3_a", "l3_b"))
        ]
        with (
            Worker(WorkerSpec(4, children=stages), platform=SIM_PLATFORM, transport="mailbox") as root,
            hard_timeout(TEST_WALL_BUDGET_S),
        ):
            entry = root.register(_noop_stage, kind="orch", level=3)
            l3_b = root.child("l3_b")
            unused = l3_b.register(chip_callable())
            root.init()
            run = root.submit(
                root.register(
                    lambda orch, args, cfg: orch.submit_next_level(entry, TaskArgs(), cfg, worker=0), kind="orch"
                )
            )
            try:
                l3_b.unregister(unused)
                with pytest.raises(RuntimeError, match="unretired run"):
                    root.unregister(entry)
            finally:
                run.wait()
            root.unregister(entry)

    @requires_sim_binaries
    @pytest.mark.parametrize("rollback", [False, True])
    def test_unconfirmed_release_isolates_only_the_affected_subtree(self, monkeypatch, rollback, capsys):
        install_fake_chip(monkeypatch)

        def register(chip, cid, addr):
            if rollback and chip._execution_environment[3] == 1:
                raise RuntimeError("chip rejected registration")

        def unregister(chip, cid):
            if chip._execution_environment[3] == 0:
                raise RuntimeError("chip release failed")

        monkeypatch.setattr(_FakeChipImpl, "register_callable_from_blob", register)
        monkeypatch.setattr(_FakeChipImpl, "unregister_callable", unregister)
        stages = [
            WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]) for devices in ([0, 1], [2])
        ]
        parent = Worker(WorkerSpec(4, children=stages), platform=SIM_PLATFORM, transport="mailbox")
        with parent, hard_timeout(TEST_WALL_BUDGET_S):
            entry = parent.register(_noop_stage, kind="orch", level=3)
            parent.init()
            kernel = chip_callable()
            if rollback:
                with pytest.raises(RuntimeError, match="chip rejected registration"):
                    parent.register(kernel)
            else:
                handle = parent.register(kernel)
                parent.unregister(handle)
                assert "chip release failed" in capsys.readouterr().err
                with pytest.raises(KeyError, match="not live"):
                    parent.unregister(handle)
            # Retrying on the healthy branch alone must also hit the root's fence.
            with pytest.raises(RuntimeError, match="REGISTER_CLEANUP_UNCERTAIN"):
                parent.child(parent.topology.workers[1]).register(kernel)
            with pytest.raises(RuntimeError, match="REGISTER_CLEANUP_UNCERTAIN"):
                parent.register(kernel)

            def dispatch(orch, args, cfg):
                with pytest.raises(RuntimeError, match="worker 0"):
                    orch.submit_next_level(entry, TaskArgs(), cfg, worker=0)
                with pytest.raises(RuntimeError, match="worker 0"):
                    orch.submit_next_level_group(entry, [TaskArgs(), TaskArgs()], cfg, workers=[1, 0])
                orch.submit_next_level(entry, TaskArgs(), cfg, worker=1)

            parent.run(parent.register(dispatch, kind="orch"))

    @requires_sim_binaries
    def test_nested_register_surfaces_chip_failure_at_l6(self, monkeypatch):
        # Every scheduler between the L2 and the root must propagate the failure.
        install_fake_chip(monkeypatch, register_error="injected chip register failure")
        node = WorkerSpec(2, device_id=0)
        for level in range(3, 7):
            node = WorkerSpec(level, children=[node])
        with hard_timeout(TEST_WALL_BUDGET_S), Worker(node, platform=SIM_PLATFORM, transport="mailbox") as root:
            root.init()
            with pytest.raises(RuntimeError, match="injected chip register failure"):
                root.register(chip_callable())


@pytest.mark.parametrize("dep_method", ["add_dep", "add_dep_wait"])
def test_l4_explicit_task_dependency_uses_returned_handle(dep_method):
    shm, buf = _make_shared_counter()
    try:
        stage = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
        with Worker(WorkerSpec(4, children=[stage])) as root:
            root.init()
            sub = root.register(lambda args: _increment_counter(shm.buf), kind="sub", level=2)
            entry = root.register(_dispatch_sub, kind="orch", level=3)

            def dispatch(orch, args, cfg):
                first = orch.submit_next_level(entry, _with_handles(sub), cfg, worker=0)
                assert isinstance(first, TaskHandle)
                task = _with_handles(sub)
                getattr(task, dep_method)(first)
                second = orch.submit_next_level(entry, task, cfg, worker=0)
                assert isinstance(second, TaskHandle)

            root.run(root.register(dispatch, kind="orch"))
            assert _read_counter(buf) == 2
    finally:
        shm.close()
        shm.unlink()


def test_l4_and_nested_subworkers_across_runs():
    shm, buf = _make_shared_counter(3)
    try:
        stage = WorkerSpec(3, name="l3", children=[WorkerSpec(kind="sub") for _ in range(2)])
        with Worker(WorkerSpec(4, children=[stage, WorkerSpec(kind="sub")])) as root:
            own = root.register(lambda args: _increment_counter(shm.buf, 2), kind="sub")
            l3 = root.child("l3")
            subs = [l3.register(lambda args, slot=i: _increment_counter(shm.buf, slot), kind="sub") for i in range(2)]
            entry = l3.register(_dispatch_sub, kind="orch")
            root.init()

            def dispatch(orch, args, cfg):
                orch.submit_sub(own)
                orch.submit_next_level(entry, _with_handles(*subs), cfg, worker=0)

            program = root.register(dispatch, kind="orch")
            for count in range(1, 4):
                root.run(program)
                assert [_read_counter(buf, slot) for slot in range(3)] == [count] * 3
    finally:
        shm.close()
        shm.unlink()


def test_l3_children_write_under_distinct_capture_namespaces(tmp_path):
    # Siblings writing the same diagnostic file must each see their own output prefix.
    stage = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
    with Worker(WorkerSpec(4, children=[stage, stage])) as root:
        entry = root.register(_capture_stage, kind="orch", level=3)
        root.init()
        config = CallConfig()
        config.output_prefix = str(tmp_path)

        def dispatch(orch, args, cfg):
            for child in root.topology.workers:
                orch.submit_next_level(entry, TaskArgs(), config, worker=child.worker_id)

        root.run(root.register(dispatch, kind="orch"))

    probes = {path.parent.name: path.read_text() for path in tmp_path.rglob("probe.txt")}
    assert set(probes) == {"node0", "node1"}
    assert len(set(probes.values())) == 2


# ---------------------------------------------------------------------------
# Test: generalised _Worker(level) — no hardcoded 3
# ---------------------------------------------------------------------------


class TestGeneralised_Worker:
    def test_worker_level_param(self):
        """_Worker accepts level != 3 without error."""
        from simpler.task_interface import _Worker  # noqa: PLC0415

        for level in (3, 4, 5):
            dw = _Worker(level)
            dw.close()


# ---------------------------------------------------------------------------
# Delegated-region routing, fatal latch, and unified materializer entry


_SESSION = b"\x11\x22\x33\x44\x55\x66\x77\x88"
_REPO_ROOT = Path(__file__).resolve().parents[4]
_WORKER_PY = _REPO_ROOT / "python" / "simpler" / "worker.py"


class _RecordingNative:
    def __init__(self, replies):
        self.calls: list[tuple[int, int, bytes]] = []
        self._replies = replies

    def control_payload(self, _worker_type, worker_id, sub_cmd, payload, _timeout):
        payload_bytes = bytes(payload)
        self.calls.append((int(worker_id), int(sub_cmd), payload_bytes))
        return self._replies(payload_bytes)


def _allocate_request(*, initiator_path: bytes, provider_path: bytes, transaction_id: int = 1):
    from simpler.comm_provider_control import DelegatedAllocateRequest  # noqa: PLC0415

    return DelegatedAllocateRequest(
        session_instance_id=_SESSION,
        transaction_id=transaction_id,
        initiator_path=initiator_path,
        provider_path=provider_path,
        payload_logical_bytes=64,
        counter_logical_bytes=8,
    )


def _backend_error_reply(payload: bytes) -> bytes:
    from simpler.comm_provider import RegionControlErrorKind  # noqa: PLC0415
    from simpler.comm_provider_control import (  # noqa: PLC0415
        DelegatedAllocateReply,
        DelegatedAllocateReplyTag,
        encode_reply,
        parse_request,
        publish_reply,
    )

    envelope = parse_request(payload)
    committed = encode_reply(
        DelegatedAllocateReply(
            tag=DelegatedAllocateReplyTag.ERROR,
            session_instance_id=envelope.session_instance_id,
            transaction_id=envelope.transaction_id,
            error_kind=RegionControlErrorKind.INVALID_FIELD_VALUE,
        )
    )
    staged = bytearray(len(payload))
    publish_reply(memoryview(staged), committed)
    return bytes(staged)


class TestDelegatedRouting:
    def test_l3_to_l2_forwards_unchanged_active_bytes(self):
        from simpler.comm_provider_control import (  # noqa: PLC0415
            ALLOCATE_REPLY_BYTES,
            encode_request,
            parse_request,
        )
        from simpler.worker import _CTRL_DELEGATED_REGION, _forward_delegated_region  # noqa: PLC0415

        native = _RecordingNative(_backend_error_reply)
        worker = Worker(WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in [8, 9]]), transport="mailbox")
        worker._worker = native
        request = encode_request(
            _allocate_request(initiator_path=b"L3", provider_path=b"L3/L2[1]"),
            staged_capacity=ALLOCATE_REPLY_BYTES,
        )
        envelope = parse_request(request)
        _forward_delegated_region(worker, "L3", memoryview(request))
        assert len(native.calls) == 1
        child_id, sub_cmd, hop = native.calls[0]
        assert child_id == 1
        assert sub_cmd == _CTRL_DELEGATED_REGION
        assert hop[: envelope.request_bytes] == envelope.frame
        assert len(hop) == max(envelope.request_bytes, ALLOCATE_REPLY_BYTES)
        assert not any(hop[envelope.request_bytes :])

    def test_l4_to_l3_to_l2_keeps_request_bytes_and_creates_no_table(self):
        from simpler.comm_provider_control import (  # noqa: PLC0415
            ALLOCATE_REPLY_BYTES,
            ProviderTransactionTable,
            encode_request,
            parse_request,
        )
        from simpler.worker import _CTRL_DELEGATED_REGION, _forward_delegated_region  # noqa: PLC0415

        created = []
        original_init = ProviderTransactionTable.__init__

        def _spy_init(self, *args, **kwargs):
            created.append(True)
            return original_init(self, *args, **kwargs)

        ProviderTransactionTable.__init__ = _spy_init
        try:
            l3_native = _RecordingNative(_backend_error_reply)
            stage = WorkerSpec(3, children=[WorkerSpec(2, device_id=4)])
            l4 = Worker(WorkerSpec(4, children=[stage]), transport="mailbox")
            l3 = l4._next_level_workers[0]
            l3._worker = l3_native
            l3._delegated_control_path = "L4/L3[0]"

            def _l4_replies(payload: bytes) -> bytes:
                staged = bytearray(payload)
                _forward_delegated_region(l3, "L4/L3[0]", memoryview(staged))
                return bytes(staged)

            l4_native = _RecordingNative(_l4_replies)
            l4._worker = l4_native
            l4._delegated_control_path = "L4"
            request = encode_request(
                _allocate_request(initiator_path=b"L4", provider_path=b"L4/L3[0]/L2[0]"),
                staged_capacity=ALLOCATE_REPLY_BYTES,
            )
            envelope = parse_request(request)
            _forward_delegated_region(l4, "L4", memoryview(request))
            assert [call[0] for call in l4_native.calls] == [0]
            assert [call[0] for call in l3_native.calls] == [0]
            assert l4_native.calls[0][1] == _CTRL_DELEGATED_REGION
            assert l3_native.calls[0][1] == _CTRL_DELEGATED_REGION
            assert l4_native.calls[0][2][: envelope.request_bytes] == envelope.frame
            assert l3_native.calls[0][2][: envelope.request_bytes] == envelope.frame
            assert created == []
        finally:
            ProviderTransactionTable.__init__ = original_init

    def test_routing_rejects_before_control_payload(self):
        from simpler.comm_provider import RegionControlError  # noqa: PLC0415
        from simpler.comm_provider_control import ALLOCATE_REPLY_BYTES, encode_request  # noqa: PLC0415
        from simpler.worker import _forward_delegated_region  # noqa: PLC0415

        native = _RecordingNative(_backend_error_reply)
        missing = Worker(WorkerSpec(3, children=[WorkerSpec(2, device_id=8)]), transport="mailbox")
        missing._worker = native
        staged = encode_request(
            _allocate_request(initiator_path=b"L3", provider_path=b"L3/L2[1]"),
            staged_capacity=ALLOCATE_REPLY_BYTES,
        )
        with pytest.raises(RegionControlError, match="next L2 child does not exist"):
            _forward_delegated_region(missing, "L3", memoryview(staged))
        stage = WorkerSpec(3, children=[WorkerSpec(2, device_id=0)])
        with Worker(WorkerSpec(4, children=[stage]), platform="a2a3sim", transport="mpi") as remote:
            staged = encode_request(
                _allocate_request(initiator_path=b"L4", provider_path=b"L4/L3[1]/L2[0]"),
                staged_capacity=ALLOCATE_REPLY_BYTES,
            )
            with pytest.raises(RegionControlError, match="next child does not exist"):
                _forward_delegated_region(remote, "L4", memoryview(staged))
        assert native.calls == []


class TestFatalBoundary:
    def test_fatal_latch_is_first_wins_and_does_not_close_inside_lease(self):
        worker = Worker(WorkerSpec(3))
        first = RuntimeError("first-fatal")
        worker._latch_delegated_session_fatal(first)
        worker._latch_delegated_session_fatal(RuntimeError("second-fatal"))
        assert worker._delegated_session_fatal is first
        assert worker._region_instance_registry._delegated_admission_closed is True
        closes: list[str] = []
        worker.close = lambda: closes.append("close")
        worker._lease_depth[threading.get_ident()] = 1
        worker._teardown_delegated_fatal_if_safe()
        assert closes == []
        worker._lease_depth.clear()
        worker._run_finalization_depth[threading.get_ident()] = 1
        worker._teardown_delegated_fatal_if_safe()
        assert closes == []
        worker._run_finalization_depth.clear()
        worker._close_completion = object()
        worker._teardown_delegated_fatal_if_safe()
        assert closes == []
        worker._close_completion = None
        worker._teardown_delegated_fatal_if_safe()
        assert closes == ["close"]

    def test_callback_fatal_rejects_later_submit_and_control(self):
        worker = Worker(WorkerSpec(3, children=[WorkerSpec(2, device_id=0)]), transport="mailbox")
        worker._lifecycle = _Lifecycle.READY
        worker._worker = object()
        worker._config = {**worker._config, "platform": "a2a3sim", "device_ids": [0]}
        root_entry = worker.register(lambda *_args: None, kind="orch")
        first = RuntimeError("callback-fatal")
        worker._latch_delegated_session_fatal(first)
        with pytest.raises(RuntimeError, match="no further work is admitted") as control_exc:
            worker._create_worker_chip_region(0, 64, 8)
        assert control_exc.value.__cause__ is first
        with pytest.raises(RuntimeError, match="no further work is admitted") as submit_exc:
            worker.submit(root_entry)
        assert submit_exc.value.__cause__ is first
        assert worker._delegated_session_fatal is first

    def test_outer_submit_closes_after_lease_depth_returns_to_zero(self):
        worker = Worker(WorkerSpec(3))
        worker._lifecycle = _Lifecycle.READY
        closes: list[int] = []

        def _close():
            closes.append(worker._lease_depth.get(threading.get_ident(), 0))

        worker.close = _close

        def _submit_locked(*_args, **_kwargs):
            worker._latch_delegated_session_fatal(RuntimeError("callback-fatal"))
            return RunHandle._completed(worker)

        worker._submit_locked = _submit_locked
        handle = worker.submit(worker.register(lambda *_args, **_kwargs: None, kind="orch"))
        assert handle.done is True
        assert closes == [0]
        assert threading.get_ident() not in worker._lease_depth

    def test_release_fatal_teardown_runs_after_wait_publication(self):
        worker = Worker(WorkerSpec(3))
        published = RuntimeError("published-wait")
        worker._latch_delegated_session_fatal(published)
        teardowns: list[tuple[bool, BaseException | None]] = []
        original = worker._teardown_delegated_fatal_if_safe

        def _teardown(primary_error=None):
            teardowns.append((handle._terminal, primary_error))
            original(primary_error)

        worker._teardown_delegated_fatal_if_safe = _teardown
        worker.close = lambda: None
        worker._wait_run_handle = lambda *_args, **_kwargs: True
        worker._finalize_run_handle = lambda *_args, **_kwargs: published
        handle = RunHandle(worker, run_id=1, keepalive=())
        with pytest.raises(RuntimeError) as excinfo:
            handle.wait()
        assert excinfo.value is published
        assert handle._terminal is True
        assert teardowns == [(True, published)]

    def test_explicit_close_drain_fatal_does_not_recurse_into_close(self):
        worker = Worker(WorkerSpec(3))
        attempt = _CloseAttempt()
        worker._close_completion = attempt
        closes: list[str] = []

        def _close():
            closes.append("close")
            raise AssertionError("recursive close")

        worker.close = _close
        worker._latch_delegated_session_fatal(RuntimeError("drain-fatal"))
        worker._teardown_delegated_fatal_if_safe()
        assert closes == []
        assert worker._delegated_session_fatal is not None

    def test_submit_primary_close_failure_keeps_primary_and_replays_close(self):
        worker = Worker(WorkerSpec(3))
        worker._lifecycle = _Lifecycle.READY
        primary = RuntimeError("submit-primary")
        close_error = RuntimeError("close-failed")

        def _close():
            prior = worker._close_completion
            if prior is not None and prior.done:
                if prior.error is not None:
                    raise prior.error
                return
            attempt = _CloseAttempt()
            worker._close_completion = attempt
            attempt.publish(close_error, False)
            raise close_error

        worker.close = _close

        def _submit_locked(*_args, **_kwargs):
            worker._latch_delegated_session_fatal(RuntimeError("session-fatal"))
            raise primary

        worker._submit_locked = _submit_locked
        with pytest.raises(RuntimeError) as excinfo:
            worker.submit(worker.register(lambda *_args, **_kwargs: None, kind="orch"))
        assert excinfo.value is primary
        assert any(
            "delegated-fatal teardown failed: RuntimeError: close-failed" in note
            for note in getattr(primary, "__notes__", [])
        )
        with pytest.raises(RuntimeError) as replay:
            worker.close()
        assert replay.value is close_error

    def test_waiter_published_close_failure_keeps_published_error_and_replays_close(self):
        worker = Worker(WorkerSpec(3))
        published = RuntimeError("published-wait")
        close_error = RuntimeError("close-failed")
        worker._latch_delegated_session_fatal(published)

        def _close():
            prior = worker._close_completion
            if prior is not None and prior.done:
                if prior.error is not None:
                    raise prior.error
                return
            attempt = _CloseAttempt()
            worker._close_completion = attempt
            attempt.publish(close_error, False)
            raise close_error

        worker.close = _close
        worker._wait_run_handle = lambda *_args, **_kwargs: True
        worker._finalize_run_handle = lambda *_args, **_kwargs: published
        handle = RunHandle(worker, run_id=1, keepalive=())
        with pytest.raises(RuntimeError) as excinfo:
            handle.wait()
        assert excinfo.value is published
        assert any(
            "delegated-fatal teardown failed: RuntimeError: close-failed" in note
            for note in getattr(published, "__notes__", [])
        )
        with pytest.raises(RuntimeError) as replay:
            worker.close()
        assert replay.value is close_error

    def test_teardown_without_primary_propagates_close_failure(self):
        worker = Worker(WorkerSpec(3))
        close_error = RuntimeError("close-failed")
        worker._latch_delegated_session_fatal(RuntimeError("session-fatal"))

        def _close():
            prior = worker._close_completion
            if prior is not None and prior.done:
                if prior.error is not None:
                    raise prior.error
                return
            attempt = _CloseAttempt()
            worker._close_completion = attempt
            attempt.publish(close_error, False)
            raise close_error

        worker.close = _close
        with pytest.raises(RuntimeError) as excinfo:
            worker._teardown_delegated_fatal_if_safe()
        assert excinfo.value is close_error
        with pytest.raises(RuntimeError) as replay:
            worker.close()
        assert replay.value is close_error

    def test_chip_teardown_only_sweeps_store(self):
        source = _WORKER_PY.read_text(encoding="utf-8")
        assert "provider_transaction_table = ProviderTransactionTable()" in source
        terminal = "_handle_ctrl_delegated_region_terminal(buf, provider_transaction_table, provider_region_store)"
        assert terminal in source
        teardown = source.split("def _teardown_chip_process_resources(")[1].split("\ndef ")[0]
        assert "provider_region_store.sweep()" in teardown
        assert "ProviderTransactionTable" not in teardown
        assert "table.execute" not in teardown


class _SetupOwnedWorker:
    def __init__(self, name: str, *, fail: BaseException | None = None) -> None:
        self.name = name
        self.fail = fail
        self.closes: list[str] = []

    def close(self) -> None:
        self.closes.append(self.name)
        if self.fail is not None:
            raise self.fail


class TestSetupCleanup:
    def test_register_setup_failure_closes_constructed_worker_and_reraises_primary(self):
        primary = RuntimeError("register failed")
        worker = _SetupOwnedWorker("l3")
        close_owned_workers(primary, worker)
        assert worker.closes == ["l3"]
        with pytest.raises(RuntimeError, match="register failed"):
            raise primary

    def test_init_setup_failure_attaches_cleanup_note_and_keeps_primary(self):
        primary = RuntimeError("init failed")
        close_error = RuntimeError("close failed")
        worker = _SetupOwnedWorker("l4", fail=close_error)
        l3 = _SetupOwnedWorker("l3")
        close_owned_workers(primary, worker, l3)
        assert worker.closes == ["l4"]
        assert l3.closes == ["l3"]
        assert any("RuntimeError: close failed" in note for note in getattr(primary, "__notes__", []))
        with pytest.raises(RuntimeError, match="init failed"):
            raise primary
        assert primary is not close_error

    def test_attach_exception_note_without_add_note(self):
        class _LegacyError(RuntimeError):
            add_note = None

        primary = _LegacyError("init failed")
        attach_exception_note(primary, "RuntimeError: close failed")
        assert getattr(primary, "__notes__", []) == ["RuntimeError: close failed"]


class TestDelegatedIntegration:
    def test_canonical_control_module_does_not_keep_transition_path(self):
        delegated = _REPO_ROOT / "python" / "simpler" / "comm_delegated_region_control.py"
        canonical = _REPO_ROOT / "python" / "simpler" / "comm_provider_control.py"
        assert canonical.is_file()
        assert not delegated.exists()
        tree = ast.parse(canonical.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "comm_delegated_region_control" in node.module:
                raise AssertionError("canonical control module must not import the transition path")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "comm_delegated_region_control" not in alias.name

    def test_compatibility_entry_uses_unified_materializer(self):
        tree = ast.parse(_WORKER_PY.read_text(encoding="utf-8"))
        create = None
        materialize = None
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "Worker":
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "_create_worker_chip_region":
                        create = item
                    if isinstance(item, ast.FunctionDef) and item.name == "_materialize_region_instance":
                        materialize = item
                    assert not isinstance(item, ast.FunctionDef) or item.name not in {
                        "_create_delegated_worker_chip_region",
                        "_admitted_delegated_region_context",
                    }
        assert create is not None and materialize is not None

        def _names(node):
            found = set()
            for item in ast.walk(node):
                if isinstance(item, ast.Name):
                    found.add(item.id)
                elif isinstance(item, ast.Attribute):
                    found.add(item.attr)
            return found

        create_names = _names(create)
        materialize_names = _names(materialize)
        assert "_materialize_region_instance" in create_names
        assert "materialize_region_instance" in materialize_names
        assert "materialize_delegated_region_instance" not in create_names
        assert "materialize_delegated_region_instance" not in materialize_names
        assert callable(Worker._dispatch_delegated_allocate)
        assert callable(Worker._dispatch_delegated_release)

    def test_runtime_helpers_do_not_call_retired_region_handlers(self):
        tree = ast.parse(_WORKER_PY.read_text(encoding="utf-8"))
        names = {
            "_forward_delegated_region",
            "_handle_ctrl_delegated_region_hop",
            "_handle_ctrl_delegated_region_terminal",
            "_dispatch_delegated_allocate",
            "_dispatch_delegated_release",
            "_create_worker_chip_region",
            "_materialize_region_instance",
        }
        forbidden = {"handle_ctrl_region_allocate", "handle_ctrl_region_release"}
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in names:
                used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
                assert not (used & forbidden), node.name
