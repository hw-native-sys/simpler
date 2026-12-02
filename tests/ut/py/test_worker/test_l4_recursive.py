# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Recursive L4, L3 and SUB MPI topology, dispatch and resource ownership."""

from __future__ import annotations

import ast
import os
import threading
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from _task_interface import DataType
from mpi_worker_topology import bind_region_ranks
from simpler.buffer import mint_owner_instance_id, wrap_device_malloc
from simpler.callable_identity import (
    build_python_import_descriptor,
    compute_callable_hashid,
    hashid_to_digest,
)
from simpler.mpi_direct_topology import MpiDirectTopology
from simpler.remote_l3_protocol import ControlName
from simpler.remote_l3_session import get_inner_handle
from simpler.task_interface import CallConfig, ChipCallable, TaskArgs, TaskHandle, TensorArgType
from simpler.worker import RunHandle, Worker, _CloseAttempt, _Lifecycle, attach_exception_note

from tests.st.worker.comm_region.recursive_single_owner._helpers import close_owned_workers

from ._mpi_app import run_mpi_app

_OID = mint_owner_instance_id()
_HOSTBUF = bytearray(64)


def _dev_handle(ptr: int, *, wid: int = 0):
    return wrap_device_malloc(ptr, 64, _OID, buffer_id=ptr, owner_worker_id=wid)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sub_add(args):
    args[0].buffer[0] += args.scalar(0)


def _l3_dispatch(orch, args, config):
    assert orch._worker.level == 3
    sub_args = TaskArgs()
    sub_args.add_tensor(args.tensor(0), TensorArgType.INOUT)
    sub_args.add_scalar(args.scalar(0))
    digest = compute_callable_hashid(build_python_import_descriptor("test_worker.test_l4_recursive", "_sub_add"))
    orch.submit_sub(get_inner_handle(digest), sub_args)
    if config.output_prefix:
        prefix = Path(config.output_prefix)
        prefix.mkdir(parents=True, exist_ok=True)
        (prefix / "probe.txt").write_text(str(os.getpid()), encoding="ascii")


def solo_l4_application():
    root = Worker.current()
    assert root.level == 4
    observed = []
    root.run(lambda orch, _args, _config: observed.append(orch._worker.level))
    assert observed == [4]
    with pytest.raises(ValueError, match="needs a SUB or next-level child"):
        root.register(_sub_add)


def nested_l4_application():
    root = Worker.current()
    assert root.level == 4
    with pytest.raises(TypeError, match="L2-only"):
        root.malloc(64)
    with pytest.raises(IndexError, match="does not name a chip rank"):
        root.alloc_child_tensor(0, (64,), DataType.UINT8)
    unknown = _dev_handle(12345)
    with pytest.raises(ValueError, match="not a live device allocation"):
        root.free(unknown)
    with pytest.raises(ValueError, match="not a live device allocation"):
        root.copy_to(unknown, _HOSTBUF)
    with pytest.raises(ValueError, match="not a live device allocation"):
        root.copy_from(_HOSTBUF, unknown)
    target = "test_worker.test_l4_recursive:_sub_add"
    digest = hashid_to_digest(compute_callable_hashid(build_python_import_descriptor(*target.split(":"))))
    children = root._mpi_direct_worker_ids
    assert root._worker is not None
    assert children == [0, 1]
    for child in children:
        prepared = root._worker.remote_prepare_register(
            child, "INNER_L3_WORKER", "PYTHON_IMPORT", target.encode(), digest
        )
        assert prepared.ok, prepared.error_message
        committed = root._worker.remote_commit_register(child, "INNER_L3_WORKER", "PYTHON_IMPORT", digest)
        assert committed.ok, committed.error_message

    handle = root.register(_l3_dispatch)
    local = root.register(_sub_add)
    backing = root.create_buffer(3)
    try:
        with TemporaryDirectory() as directory:
            config = CallConfig()
            config.output_prefix = directory

            def values(index, amount, dep=None, method=None):
                result = TaskArgs()
                result.add_tensor(backing.tensor((1,), DataType.UINT8, byte_offset=index), TensorArgType.INOUT)
                result.add_scalar(amount)
                if dep is not None:
                    assert method is not None
                    getattr(result, method)(dep)
                return result

            for method in ("add_dep", "add_dep_wait"):

                def graph(orch, _args, _cfg):
                    first = orch.submit_next_level(handle, values(0, 2), config, worker=0)
                    assert isinstance(first, TaskHandle)
                    second = orch.submit_next_level(handle, values(1, 4, first, method), config, worker=1)
                    assert isinstance(second, TaskHandle)
                    orch.submit_sub(local, values(2, 7, second, method))

                root.run(graph)
            with backing.host_view() as view:
                assert bytes(view) == bytes((4, 8, 14))
            probes = {entry.parent.name: entry.read_text() for entry in Path(directory).rglob("probe.txt")}
            assert set(probes) == {"node0", "node1"}
            assert len(set(probes.values())) == 2 and str(os.getpid()) not in probes.values()
    finally:
        root.release_buffer(backing)
        root.unregister(local)
        root.unregister(handle)
        for child in children:
            reply = root._worker.remote_unregister(child, "INNER_L3_WORKER", "PYTHON_IMPORT", digest)
            assert reply.ok, reply.error_message


def nested_chip_registration():
    from examples.workers.l4.vector_add_mpi_direct_l3.main import _build_chip_callable  # noqa: PLC0415

    root = Worker.current()
    chip = _build_chip_callable("a2a3sim", "tensormap_and_ringbuffer", tiled=True)
    first = root.register(chip)
    first_slot = root._identity_registry[first.digest].slot_id
    reused = root.register(chip)
    root.unregister(first)
    assert root._identity_registry[reused.digest].ref_count == 1
    root.unregister(reused)
    assert first_slot not in root._callable_registry
    last = root.register(chip)
    assert root._identity_registry[last.digest].slot_id == first_slot
    root.unregister(last)
    invalid = ChipCallable.build(signature=[], func_name="invalid", binary=b"invalid native image", children=[])
    with pytest.raises(RuntimeError):
        root.register(invalid)


@pytest.mark.parametrize("entry", ["solo_l4_application", "nested_l4_application", "nested_chip_registration"])
def test_mpi_l4_lifecycle_dispatch_and_registration(monkeypatch, entry):
    rows = []
    root_subs = 0
    if entry == "nested_l4_application":
        root_subs = 1
        rows = [
            {"rank": i + 1, "worker_id": i, "host": "localhost", "platform": "a2a3sim", "num_sub_workers": 2}
            for i in range(2)
        ]
    elif entry == "nested_chip_registration":
        rows = [
            {"rank": 1, "worker_id": 0, "host": "localhost", "platform": "a2a3sim"},
            {
                "rank": 2,
                "parent_rank": 1,
                "worker_id": 0,
                "host": "localhost",
                "level": 2,
                "platform": "a2a3sim",
                "device_ids": [0],
            },
        ]
    topology = MpiDirectTopology.from_dict(
        {
            "controller_host": "localhost",
            "controller_platform": "a2a3sim",
            "controller_runtime": "tensormap_and_ringbuffer",
            "controller_num_sub_workers": root_subs,
            "executor_ranks": rows,
        }
    )
    run_mpi_app(monkeypatch, topology, f"test_worker.test_l4_recursive:{entry}")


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

    def remote_resource_control(self, worker_id, sub_cmd, payload):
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
        from simpler.worker import _forward_delegated_region  # noqa: PLC0415

        native = _RecordingNative(_backend_error_reply)
        worker = Worker(level=3, device_ids=[8, 9], num_sub_workers=0)
        bind_region_ranks(worker, [8, 9])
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
        assert sub_cmd == ControlName.DELEGATED_REGION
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
        from simpler.worker import _forward_delegated_region  # noqa: PLC0415

        created = []
        original_init = ProviderTransactionTable.__init__

        def _spy_init(self, *args, **kwargs):
            created.append(True)
            return original_init(self, *args, **kwargs)

        ProviderTransactionTable.__init__ = _spy_init
        try:
            l3_native = _RecordingNative(_backend_error_reply)
            l3 = Worker(level=3, device_ids=[4], num_sub_workers=0)
            bind_region_ranks(l3, [4])
            l3._worker = l3_native
            l3._delegated_control_path = "L4/L3[0]"

            def _l4_replies(payload: bytes) -> bytes:
                staged = bytearray(payload)
                _forward_delegated_region(l3, "L4/L3[0]", memoryview(staged))
                return bytes(staged)

            l4_native = _RecordingNative(_l4_replies)
            l4 = Worker(level=4, num_sub_workers=0)
            bind_region_ranks(l4, [4])
            l4._worker = l4_native
            l4._next_level_worker_ids = [0]
            l4._delegated_control_path = "L4"
            request = encode_request(
                _allocate_request(initiator_path=b"L4", provider_path=b"L4/L3[0]/L2[0]"),
                staged_capacity=ALLOCATE_REPLY_BYTES,
            )
            envelope = parse_request(request)
            _forward_delegated_region(l4, "L4", memoryview(request))
            assert [call[0] for call in l4_native.calls] == [0]
            assert [call[0] for call in l3_native.calls] == [0]
            assert l4_native.calls[0][1] == ControlName.DELEGATED_REGION
            assert l3_native.calls[0][1] == ControlName.DELEGATED_REGION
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
        missing = Worker(level=3, device_ids=[8], num_sub_workers=0)
        bind_region_ranks(missing, [0])
        missing._worker = native
        staged = encode_request(
            _allocate_request(initiator_path=b"L3", provider_path=b"L3/L2[1]"),
            staged_capacity=ALLOCATE_REPLY_BYTES,
        )
        with pytest.raises(RegionControlError, match="unavailable colocated child"):
            _forward_delegated_region(missing, "L3", memoryview(staged))
        remote = Worker(level=4, num_sub_workers=0)
        bind_region_ranks(remote, [0], host="192.0.2.2")
        remote._worker = native
        remote._mpi_direct_worker_ids = [0]
        remote._next_level_worker_ids = [0]
        with pytest.raises(RegionControlError, match="unavailable colocated child"):
            _forward_delegated_region(
                remote,
                "L4",
                memoryview(
                    encode_request(
                        _allocate_request(initiator_path=b"L4", provider_path=b"L4/L3[0]/L2[0]"),
                        staged_capacity=ALLOCATE_REPLY_BYTES,
                    )
                ),
            )
        assert native.calls == []


class TestFatalBoundary:
    def test_fatal_latch_is_first_wins_and_does_not_close_inside_lease(self):
        worker = Worker(level=3, num_sub_workers=0)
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
        worker = Worker(level=3, device_ids=[0], num_sub_workers=0)
        worker._lifecycle = _Lifecycle.READY
        worker._worker = object()
        worker._config = {**worker._config, "platform": "a2a3sim", "device_ids": [0]}
        first = RuntimeError("callback-fatal")
        worker._latch_delegated_session_fatal(first)
        with pytest.raises(RuntimeError, match="no further work is admitted") as control_exc:
            worker._create_worker_chip_region(0, 64, 8)
        assert control_exc.value.__cause__ is first
        with pytest.raises(RuntimeError, match="no further work is admitted") as submit_exc:
            worker.submit(lambda *_args, **_kwargs: None)
        assert submit_exc.value.__cause__ is first
        assert worker._delegated_session_fatal is first

    def test_outer_submit_closes_after_lease_depth_returns_to_zero(self):
        worker = Worker(level=3, num_sub_workers=0)
        worker._lifecycle = _Lifecycle.READY
        closes: list[int] = []

        def _close():
            closes.append(worker._lease_depth.get(threading.get_ident(), 0))

        worker.close = _close

        def _submit_locked(*_args, **_kwargs):
            worker._latch_delegated_session_fatal(RuntimeError("callback-fatal"))
            return RunHandle._completed(worker)

        worker._submit_locked = _submit_locked
        handle = worker.submit(lambda *_args, **_kwargs: None)
        assert handle.done is True
        assert closes == [0]
        assert threading.get_ident() not in worker._lease_depth

    def test_release_fatal_teardown_runs_after_wait_publication(self):
        worker = Worker(level=3, num_sub_workers=0)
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
        worker = Worker(level=3, num_sub_workers=0)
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
        worker = Worker(level=3, num_sub_workers=0)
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
            worker.submit(lambda *_args, **_kwargs: None)
        assert excinfo.value is primary
        assert any(
            "delegated-fatal teardown failed: RuntimeError: close-failed" in note
            for note in getattr(primary, "__notes__", [])
        )
        with pytest.raises(RuntimeError) as replay:
            worker.close()
        assert replay.value is close_error

    def test_waiter_published_close_failure_keeps_published_error_and_replays_close(self):
        worker = Worker(level=3, num_sub_workers=0)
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
        worker = Worker(level=3, num_sub_workers=0)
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
        source = (_WORKER_PY.parent / "remote_l3_session.py").read_text()
        teardown = source.split("    finally:\n        if region_store is not None:")[1]
        assert "region_store.sweep()" in teardown
        assert "handle_terminal_delegated_region" not in teardown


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

    def test_rank_setup_failure_closes_l4_then_l3_and_keeps_primary(self):
        primary = RuntimeError("rank setup failed")
        l4 = _SetupOwnedWorker("l4")
        l3 = _SetupOwnedWorker("l3")
        close_owned_workers(primary, l4, l3)
        assert l4.closes == ["l4"]
        assert l3.closes == ["l3"]
        with pytest.raises(RuntimeError, match="rank setup failed"):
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
