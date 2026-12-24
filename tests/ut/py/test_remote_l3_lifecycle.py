# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import contextlib
import hashlib
import struct
import threading
import time
from dataclasses import replace
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
from simpler import WorkerSpec, remote_l3_session
from simpler import global_comm_domain as domain_wire
from simpler import remote_l3_protocol as wire
from simpler._parent_cancel import SessionCancellation, bind_parent_run
from simpler._shared_memory import SharedMemoryAttachment
from simpler.buffer import (
    BackendKind,
    Buffer,
    CanonicalIdentity,
    LocalEndpointBufferIdentityAllocator,
    buffer_reference,
    create_host_shared_buffer,
    mint_owner_instance_id,
    remote_sidecar_tensor,
    wrap_vmm_window,
)
from simpler.callable_identity import build_python_serialized_descriptor, compute_callable_hashid, hashid_to_digest
from simpler.task_interface import CallConfig, ChipCallable, DataType, TaskArgs
from simpler.worker import RunHandle, Worker, _Lifecycle, _pack_py_callable_payload, _RunResources, _SharedExclusiveLock


def _manifest(**extra):
    manifest = {
        "session_id": 1,
        "worker_id": 0,
        "parent_worker_level": 4,
        "remote_worker_level": 3,
        "platform": "a2a3sim",
    }
    manifest.update(extra)
    return manifest


def _chip_subtree_payload(stage, *, deadline=None):
    with Worker(WorkerSpec(4, children=[stage]), platform="a2a3sim", transport="mpi") as root:
        chip = ChipCallable.build(signature=[], func_name="x", binary=b"x", children=[])
        grant = root._registration_for(root.register(chip))
        assert grant is not None
        return grant.program.digest, grant._envelope(root, grant.branches[0], deadline=deadline)


@pytest.mark.parametrize("rollback", [False, True])
def test_subtree_unregister_reports_unconfirmed_cleanup(monkeypatch, rollback):
    stage = WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in range(2)])
    worker = Worker(stage, platform="a2a3sim", transport="mpi")
    worker._lifecycle = _Lifecycle.READY
    native = Mock()
    worker._worker = native
    ok = SimpleNamespace(ok=True)
    native.remote_prepare_register.return_value = ok
    native.remote_commit_register.side_effect = [ok, RuntimeError("commit failed") if rollback else ok]
    native.remote_abort_register.return_value = ok
    native.remote_unregister.side_effect = [RuntimeError("chip release failed"), ok]

    _, payload = _chip_subtree_payload(stage)
    prepare, commit, release = _subtree_controls(monkeypatch, worker, payload)
    assert prepare.args[-2] == 0
    assert (commit.args[-2] != 0) == rollback
    assert release.args[-2] != 0
    assert "chip release failed" in release.args[-1]


def _subtree_controls(monkeypatch, worker, payload, *, before_commit=None):
    token = hashlib.sha256(payload).digest()
    registry = wire.RemoteRegistryTarget.WORKER_SUBTREE
    kind = wire.CallableKind.PYTHON_SERIALIZED
    register = wire.encode_register_callable_command(registry, kind, token, 1, payload)
    reference = wire.encode_digest_callable_command(registry, kind, token)
    return _registration_controls(monkeypatch, worker, register, reference, before_commit=before_commit)


def _registration_controls(monkeypatch, worker, register, reference, *, before_commit=None, **manifest):
    commands = [
        (wire.ControlName.PREPARE_REGISTER_CALLABLE, register),
        (wire.ControlName.COMMIT_REGISTER_CALLABLE, reference),
        (wire.ControlName.UNREGISTER_CALLABLE, reference),
    ]

    def requests():
        for seq, (name, body) in enumerate(commands, 1):
            if name == wire.ControlName.COMMIT_REGISTER_CALLABLE and before_commit is not None:
                before_commit()
            frame = struct.pack("<III", name, 1, len(body)) + body
            yield wire.Frame(wire.FrameHeader(wire.FrameType.CONTROL, 1, 0, seq), frame)
        yield wire.Frame(wire.FrameHeader(wire.FrameType.SHUTDOWN, 1, 0, 0), b"")

    replies = Mock()
    monkeypatch.setattr(remote_l3_session, "_control_reply", replies)
    remote_l3_session._run_command_loop(Mock(receive_frame=requests().__next__), _manifest(**manifest), worker)
    return replies.call_args_list


@pytest.mark.parametrize(
    ("expiry", "prepared", "committed", "aborted", "released"),
    [
        ("in-transit", [], [], [], []),
        ("before-commit", [], [], [], []),
        ("first-prepare", [0], [], [0], []),
        ("last-prepare", [0, 1], [], [0, 1], []),
        ("first-commit", [0, 1], [0], [1], [0]),
        ("dynamic", [0, 1], [0, 1], [], [0, 1]),
    ],
)
def test_mpi_subtree_uses_remaining_budget(monkeypatch, expiry, prepared, committed, aborted, released):
    stage = WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in range(2)])
    now = 1.0
    monkeypatch.setattr(time, "monotonic", lambda: now)
    digest, payload = _chip_subtree_payload(stage, deadline=None if expiry == "dynamic" else 10.0)

    # A delayed PREPARE still has nine seconds in its envelope. The gate's
    # local deadline also accounts for time spent in transit.
    now = 1000.0
    worker = Worker(stage, platform="a2a3sim", transport="mpi")
    worker._lifecycle = _Lifecycle.READY
    worker._startup_deadline = 1008.8 if expiry == "in-transit" else 1100.0
    native = Mock()
    worker._worker = native
    ok = SimpleNamespace(ok=True)

    def acknowledge(event):
        nonlocal now
        if expiry == "in-transit" and event == "before-commit":
            now = 1008.9
        elif event == expiry:
            now = 1009.0
        elif expiry == "dynamic":
            now = 1200.0
        return ok

    native.remote_prepare_register.side_effect = lambda slot, *_: acknowledge(
        "first-prepare" if not slot else "last-prepare"
    )
    native.remote_commit_register.side_effect = lambda *_: acknowledge("first-commit")
    native.remote_abort_register.return_value = native.remote_unregister.return_value = ok
    prepare, commit, release = _subtree_controls(
        monkeypatch, worker, payload, before_commit=lambda: acknowledge("before-commit")
    )
    assert prepare.args[-2] == release.args[-2] == 0
    if expiry == "dynamic":
        assert commit.args[-2] == 0
    else:
        assert commit.args[-2] != 0 and "startup deadline" in commit.args[-1]
    for command, slots in (
        (native.remote_prepare_register, prepared),
        (native.remote_commit_register, committed),
        (native.remote_abort_register, aborted),
        (native.remote_unregister, released),
    ):
        assert [(call.args[0], call.args[-1]) for call in command.call_args_list] == [(slot, digest) for slot in slots]


@pytest.mark.parametrize("startup", [True, False])
def test_inner_chip_checks_deadline_between_l2_targets(monkeypatch, startup):
    now = 9.0
    monkeypatch.setattr(time, "monotonic", lambda: now)
    parent = Worker(level=4, platform="a2a3sim", deployment={"children": [{"device_ids": [0, 1]}]})
    chip = ChipCallable.build(signature=[], func_name="x", binary=b"x", children=[])
    digest = parent.register(chip).digest
    payload = parent._mpi_chip_payload(parent._mpi_direct_worker_specs[0], digest)
    registry = wire.RemoteRegistryTarget.INNER_L3_WORKER
    kind = wire.CallableKind.CHIP_CALLABLE
    register = wire.encode_register_callable_command(registry, kind, digest, 1, payload, startup=startup)
    reference = wire.encode_digest_callable_command(registry, kind, digest)
    worker = Worker(level=3, platform="a2a3sim", device_ids=[0, 1], l2_transport="mpi")
    worker._startup_deadline = 10.0
    worker._lifecycle = _Lifecycle.READY
    native = Mock()
    worker._worker = native
    ok = SimpleNamespace(ok=True)

    def acknowledge(*args):
        nonlocal now
        now = 11.0
        return ok

    native.remote_prepare_register.side_effect = acknowledge
    native.remote_commit_register.return_value = native.remote_abort_register.return_value = ok
    native.remote_unregister.return_value = ok
    prepare, commit, release = _registration_controls(
        monkeypatch, worker, register, reference, runtime="tensormap_and_ringbuffer"
    )
    assert prepare.args[-2] == release.args[-2] == 0
    if startup:
        assert commit.args[-2] != 0 and "startup deadline" in commit.args[-1]
        native.remote_prepare_register.assert_called_once()
        native.remote_commit_register.assert_not_called()
        native.remote_abort_register.assert_called_once_with(0, "REMOTE_CHIP_WORKER", "CHIP_CALLABLE", digest)
        native.remote_unregister.assert_not_called()
    else:
        assert commit.args[-2] == 0
        assert native.remote_commit_register.call_count == native.remote_unregister.call_count == 2
    assert not worker._identity_registry


@pytest.mark.parametrize("startup", [True, False])
def test_inner_python_commit_after_startup_deadline(monkeypatch, startup):
    worker = Worker(level=3, platform="a2a3sim", num_sub_workers=1)
    worker._startup_deadline = 10.0
    worker._lifecycle = _Lifecycle.READY
    native = Mock()
    worker._worker = native
    native.broadcast_control_all.return_value = [SimpleNamespace(ok=True)]
    payload = _pack_py_callable_payload(lambda: None)
    digest = hashid_to_digest(compute_callable_hashid(build_python_serialized_descriptor(payload)))
    registry = wire.RemoteRegistryTarget.INNER_L3_WORKER
    kind = wire.CallableKind.PYTHON_SERIALIZED
    register = wire.encode_register_callable_command(registry, kind, digest, 1, payload, startup=startup)
    reference = wire.encode_digest_callable_command(registry, kind, digest)
    now = 9.0
    monkeypatch.setattr(time, "monotonic", lambda: now)

    def expire():
        nonlocal now
        now = 11.0

    prepare, commit, release = _registration_controls(
        monkeypatch, worker, register, reference, before_commit=expire, mpi_nested_python_subworkers=True
    )
    assert prepare.args[-2] == release.args[-2] == 0
    if startup:
        assert commit.args[-2] != 0 and "startup deadline" in commit.args[-1]
        native.broadcast_control_all.assert_not_called()
    else:
        assert commit.args[-2] == 0
        assert native.broadcast_control_all.call_count == 2
    assert not worker._identity_registry


@pytest.mark.parametrize("duplicate_committed", [False, True])
def test_nested_python_register_rollback_preserves_previous_registration(monkeypatch, duplicate_committed):
    payload = _pack_py_callable_payload(lambda: None)
    digest = hashid_to_digest(compute_callable_hashid(build_python_serialized_descriptor(payload)))
    registry = wire.RemoteRegistryTarget.INNER_L3_WORKER
    kind = wire.CallableKind.PYTHON_SERIALIZED
    reference = wire.encode_digest_callable_command(registry, kind, digest)
    register = wire.encode_register_callable_command(registry, kind, digest, 1, payload)
    operations = [
        (wire.ControlName.PREPARE_REGISTER_CALLABLE, register),
        (wire.ControlName.COMMIT_REGISTER_CALLABLE, reference),
        (wire.ControlName.PREPARE_REGISTER_CALLABLE, register),
    ]
    if duplicate_committed:
        operations.append((wire.ControlName.COMMIT_REGISTER_CALLABLE, reference))
    operations.append((wire.ControlName.UNREGISTER_CALLABLE, reference))
    requests = iter(
        [
            SimpleNamespace(header=wire.FrameHeader(wire.FrameType.CONTROL, 1, 0, seq), payload=(name, payload))
            for seq, (name, payload) in enumerate(operations, 1)
        ]
        + [SimpleNamespace(header=wire.FrameHeader(wire.FrameType.SHUTDOWN, 1, 0, 0))]
    )
    first, duplicate = object(), object()
    worker = Mock(level=3)
    worker._register_child_mpi_python.side_effect = [first, duplicate]
    replies = Mock()
    monkeypatch.setattr(remote_l3_session, "_publish_inner_handle", Mock())
    monkeypatch.setattr(remote_l3_session, "_unpublish_inner_handle", Mock())
    monkeypatch.setattr(remote_l3_session, "_control_reply", replies)
    monkeypatch.setattr(
        remote_l3_session,
        "decode_control",
        lambda command: SimpleNamespace(control_name=command[0], command_bytes=command[1], control_version=1),
    )
    remote_l3_session._run_command_loop(
        Mock(receive_frame=requests.__next__), _manifest(mpi_nested_python_subworkers=True), worker
    )

    assert replies.call_count == len(operations)
    assert all(reply.args[-2] == 0 for reply in replies.call_args_list)
    if duplicate_committed:
        worker.unregister.assert_called_once_with(duplicate)
    else:
        worker.unregister.assert_not_called()


@pytest.mark.parametrize("transport", ["mpi", "mailbox"])
def test_inner_chip_unregister_reports_l2_cleanup_failure(monkeypatch, transport):
    worker = Worker(level=3, platform="a2a3sim", device_ids=[0], l2_transport=transport)
    chip = ChipCallable.build(signature=[], func_name="x", binary=b"\x01", children=[])
    handle = worker.register(chip)
    native = Mock()
    native.remote_unregister.return_value = SimpleNamespace(ok=False, error_message="L2 unregister failed")
    native.broadcast_unregister_all.return_value = ["L2 unregister failed"]
    worker._worker = native
    worker._lifecycle = _Lifecycle.READY
    kind = wire.CallableKind.CHIP_CALLABLE
    command = wire.encode_digest_callable_command(wire.RemoteRegistryTarget.INNER_L3_WORKER, kind, handle.digest)
    payload = struct.pack("<III", wire.ControlName.UNREGISTER_CALLABLE, 1, len(command)) + command

    replies = Mock()

    def requests():
        assert remote_l3_session.get_inner_handle(handle.hashid) is handle
        yield wire.Frame(wire.FrameHeader(wire.FrameType.CONTROL, 1, 0, 1), payload)
        if transport == "mpi":
            native.remote_unregister.assert_called_once_with(0, "REMOTE_CHIP_WORKER", "CHIP_CALLABLE", handle.digest)
        else:
            native.broadcast_unregister_all.assert_called_once_with(handle.digest)
        replies.assert_called_once()
        assert "REGISTER_CLEANUP_UNCERTAIN" in replies.call_args.args[-1]
        assert replies.call_args.args[-2] != 0
        # SHUTDOWN clears the entire session registry.
        with pytest.raises(KeyError, match="is not installed"):
            remote_l3_session.get_inner_handle(handle.hashid)
        with pytest.raises(RuntimeError, match="REGISTER_CLEANUP_UNCERTAIN"):
            worker._register_child_chip(chip, digest=handle.digest)
        yield wire.Frame(wire.FrameHeader(wire.FrameType.SHUTDOWN, 1, 0, 0), b"")

    monkeypatch.setattr(remote_l3_session, "_control_reply", replies)
    remote_l3_session._publish_inner_handle(handle.digest, handle)
    remote_l3_session._run_command_loop(
        Mock(receive_frame=requests().__next__), _manifest(), worker, {(kind, handle.digest): handle}
    )


@pytest.mark.parametrize("malformed_payload", [True, False])
def test_prepare_nested_serialized_callable_rejects_invalid_descriptor(malformed_payload):
    valid_payload = _pack_py_callable_payload(lambda: None)
    payload = b"callable" if malformed_payload else valid_payload
    command = wire.encode_register_callable_command(
        wire.RemoteRegistryTarget.INNER_L3_WORKER, wire.CallableKind.PYTHON_SERIALIZED, bytes(32), 1, payload
    )
    with pytest.raises(ValueError, match="payload too small" if malformed_payload else "canonical descriptor"):
        remote_l3_session._prepare_register_callable(command, _manifest(mpi_nested_python_subworkers=True))


@pytest.mark.parametrize("command_fails", [False, True])
@pytest.mark.parametrize("release_fails", [False, True])
def test_command_loop_preserves_runtime_error_and_collects_buffer_release_errors(
    monkeypatch, command_fails, release_fails
):
    from simpler.remote_l3_protocol import ControlName, FrameHeader, FrameType  # noqa: PLC0415

    command_error = RuntimeError("controller SLR3 frame identity mismatch")
    release_error = RuntimeError("buffer release failed")
    buffers = [Mock(spec=Buffer, base=address) for address in (0x1000, 0x2000)]
    worker = Mock(_create_exportable_host_buffer=Mock(side_effect=buffers))
    requests = iter(
        [SimpleNamespace(header=FrameHeader(FrameType.CONTROL, 1, 0, sequence), payload=b"") for sequence in (1, 2)]
        + [command_error if command_fails else SimpleNamespace(header=FrameHeader(FrameType.SHUTDOWN, 1, 0, 0))]
    )

    def receive():
        request = next(requests)
        if isinstance(request, BaseException):
            raise request
        return request

    released = []

    def close(entry, **_kwargs):
        released.append(entry.data)
        if release_fails and entry.data is buffers[0]:
            raise release_error

    monkeypatch.setattr(
        remote_l3_session,
        "decode_control",
        lambda _payload: SimpleNamespace(
            control_name=ControlName.ALLOC_REMOTE_BUFFER, command_bytes=struct.pack("<Q", 8), control_version=1
        ),
    )
    monkeypatch.setattr(remote_l3_session._RemoteBufferEntry, "close", close)
    cleanup_errors = []
    if command_fails:
        with pytest.raises(RuntimeError) as raised:
            remote_l3_session._run_command_loop(
                Mock(receive_frame=receive), _manifest(), worker, cleanup_errors=cleanup_errors
            )
        assert raised.value is command_error
    else:
        remote_l3_session._run_command_loop(
            Mock(receive_frame=receive), _manifest(), worker, cleanup_errors=cleanup_errors
        )
    assert released == buffers
    assert cleanup_errors == ([release_error] if release_fails else [])


@pytest.mark.parametrize("level", [2, 3])
@pytest.mark.parametrize(("version", "flags"), [(2, 0), (1, 1)])
def test_mpi_region_rejects_unsupported_envelope_before_dispatch(monkeypatch, level, version, flags):
    manifest = _manifest(remote_worker_level=level, mpi_worker_path="L3/L2[0]" if level == 2 else "L4/L3[0]")
    command = wire.Frame(
        wire.FrameHeader(wire.FrameType.CONTROL, 1, 0, 1, flags=flags),
        struct.pack("<III", wire.ControlName.DELEGATED_REGION, version, 0),
    )
    end = wire.Frame(wire.FrameHeader(wire.FrameType.SHUTDOWN, 1, 0, 0), b"")
    replies = Mock()
    parse = Mock(side_effect=AssertionError("unexpected Region dispatch"))
    monkeypatch.setattr(remote_l3_session, "_control_reply", replies)
    monkeypatch.setattr(remote_l3_session, "parse_request", parse)
    remote_l3_session._run_command_loop(
        Mock(receive_frame=Mock(side_effect=[command, end])), manifest, Mock(level=level)
    )
    parse.assert_not_called()
    replies.assert_called_once()
    assert replies.call_args.args[-2] != 0
    assert "delegated region" in replies.call_args.args[-1]


@pytest.mark.parametrize(("shutdown", "holds_resources"), [(False, True), (True, True), (True, False)])
def test_mpi_provider_loop_only_sweeps_authorized_cleanup(monkeypatch, shutdown, holds_resources):
    store = Mock(holds_resources=holds_resources, sweep=Mock(return_value=()))
    worker = Mock(level=2)
    manifest = _manifest(
        remote_worker_level=2,
        rank=1,
        device_ids=[4],
        mpi_worker_path="L3/L2[0]",
        runtime="tensormap_and_ringbuffer",
    )
    command = SimpleNamespace(
        header=wire.FrameHeader(wire.FrameType.CONTROL, 1, 0, 1),
        payload=b"",
    )
    end = (
        SimpleNamespace(header=wire.FrameHeader(wire.FrameType.SHUTDOWN, 1, 0, 0))
        if shutdown
        else RuntimeError("MPI job is closing")
    )
    monkeypatch.setattr(remote_l3_session, "_control_result_reply", Mock())
    monkeypatch.setattr(remote_l3_session, "ProviderRegionStore", Mock(return_value=store))
    monkeypatch.setattr(remote_l3_session, "handle_terminal_delegated_region", Mock())
    monkeypatch.setattr(
        remote_l3_session,
        "parse_request",
        Mock(return_value=SimpleNamespace(provider_path=b"L3/L2[0]")),
    )
    monkeypatch.setattr(
        remote_l3_session,
        "decode_control",
        Mock(
            return_value=SimpleNamespace(
                control_name=wire.ControlName.DELEGATED_REGION,
                command_bytes=b"",
                control_version=1,
            )
        ),
    )
    cleanup_errors = []

    def close_link():
        store.sweep.assert_called_once_with(release_active=False)
        if holds_resources:
            assert isinstance(cleanup_errors[0], remote_l3_session.ProviderRegionDrainUnconfirmed)

    link = Mock(close=Mock(side_effect=close_link))
    monkeypatch.setattr(remote_l3_session, "_HostImports", Mock(return_value=Mock(link=link)))
    channel = Mock(receive_frame=Mock(side_effect=[command, end]))
    if shutdown:
        remote_l3_session._run_command_loop(channel, manifest, worker, cleanup_errors=cleanup_errors)
    else:
        with pytest.raises(RuntimeError, match="MPI job is closing"):
            remote_l3_session._run_command_loop(channel, manifest, worker, cleanup_errors=cleanup_errors)
    link.close.assert_called_once_with()
    if holds_resources:
        assert len(cleanup_errors) == 1
        assert isinstance(cleanup_errors[0], remote_l3_session.ProviderRegionDrainUnconfirmed)
    else:
        assert not cleanup_errors


def test_cancel_before_task_skips_callback_and_next_sequence_runs(monkeypatch):
    digest = bytes(32)
    entries = []
    replies = []
    session = SessionCancellation()
    session.accept_frame(
        wire.decode_frame(wire.encode_frame(wire.FrameHeader(wire.FrameType.CANCEL_TASK, 1, 0, 9), b"")), 1, 0
    )
    frames = iter(
        [
            SimpleNamespace(header=wire.FrameHeader(wire.FrameType.TASK, 1, 0, seq), payload=bytes([seq]))
            for seq in (9, 10)
        ]
        + [SimpleNamespace(header=wire.FrameHeader(wire.FrameType.SHUTDOWN, 1, 0, 11))]
    )
    monkeypatch.setattr(
        remote_l3_session,
        "decode_task_payload",
        lambda data: wire.TaskPayloadWire(digest, CallConfig(), wire.RemoteTaskArgsWire((), (), (data[0],), b"")),
    )

    def send(header, payload):
        if header.frame_type is wire.FrameType.COMPLETION:
            sequence, code = struct.unpack_from("<Qi", payload)
            assert header.sequence == sequence
            replies.append((sequence, code))

    def record_entry(_orch, args, _config):
        entries.append(args.scalar(0))

    with Worker(level=3, num_sub_workers=1) as worker:
        worker.init()
        remote_l3_session._run_command_loop(
            Mock(receive_frame=frames.__next__, send_frame=send),
            _manifest(),
            worker,
            manifest_dispatch_registry={digest: record_entry},
            cancellation=session,
        )
    assert replies == [(9, 108), (10, 0)]
    assert entries == [10]


def test_active_cancel_retries_memory_error_and_ignores_retired_sequence():
    cancel = SessionCancellation()
    worker, orch = object(), Mock()
    orch._request_parent_cancel.side_effect = (MemoryError(), None)
    with cancel.task(9, worker):
        bind_parent_run(worker, orch, 27)
        cancel.request(9)
    with cancel.task(10, worker):
        bind_parent_run(worker, orch, 28)
        cancel.request(9)
    assert [call.args for call in orch._request_parent_cancel.call_args_list] == [(27,), (27,)]


@pytest.mark.parametrize("abandon", [False, True], ids=["retired", "quarantined"])
def test_inline_backings_close_independently_after_the_run_releases_its_args(monkeypatch, abandon):
    digest = bytes(32)
    first, second = Mock(), Mock()
    first.close.side_effect = RuntimeError("inline close failed")
    frames = iter(
        [
            SimpleNamespace(header=wire.FrameHeader(wire.FrameType.TASK, 1, 0, 9), payload=digest),
            SimpleNamespace(header=wire.FrameHeader(wire.FrameType.SHUTDOWN, 1, 0, 10)),
        ]
    )
    replies = []
    monkeypatch.setattr(
        remote_l3_session,
        "decode_task_payload",
        lambda _: SimpleNamespace(callable_digest=digest, args=SimpleNamespace(callable_refs=()), config=CallConfig()),
    )
    monkeypatch.setattr(remote_l3_session, "_materialize_task_args", lambda *a, **kw: (TaskArgs(), [first, second]))

    def send(header, payload):
        if header.frame_type == wire.FrameType.COMPLETION:
            replies.append(payload)

    def graph(*_args):
        if abandon:
            raise RuntimeError("original graph error 106")

    close_result = pytest.raises(RuntimeError, match="inline close failed") if abandon else contextlib.nullcontext()
    with close_result, Worker(level=3, num_sub_workers=1) as worker:
        worker.init()
        if abandon:
            monkeypatch.setattr(worker._orch, "_fail_run_submission", Mock(side_effect=MemoryError()))
        remote_l3_session._run_command_loop(
            Mock(receive_frame=frames.__next__, send_frame=send),
            _manifest(),
            worker,
            manifest_dispatch_registry={digest: graph},
        )
        assert len(replies) == 1
        if abandon:
            assert b"original graph error 106" in replies[0]
            assert b"inline close failed" not in replies[0]
            assert len(worker._abandoned_run_handles) == 1
            first.close.assert_not_called()
            second.close.assert_not_called()
        else:
            assert b"inline close failed" in replies[0]
            second.close.assert_called_once_with()
    first.close.assert_called_once_with()
    second.close.assert_called_once_with()


def test_abandoned_child_keeps_import_mapping_until_native_teardown():
    with contextlib.closing(create_host_shared_buffer(8, mint_owner_instance_id(), 1)) as owner:
        assert owner.shm is not None
        name = owner.shm.name
        export = wire.ExportBufferResult(
            0,
            1,
            1,
            wire.RemoteAddressSpace.REMOTE_WINDOW,
            2,
            4,
            1,
            0,
            1,
            0,
            3,
            wire.DIRECT_MPI_TRANSPORT_PROFILE,
            name.encode(),
        )
        with contextlib.closing(SharedMemoryAttachment.from_name(name)) as mapping:
            with Worker(level=3, num_sub_workers=0) as worker:
                native = Mock()
                worker._worker = native
                worker._lifecycle = _Lifecycle.READY
                wire_window = remote_l3_session._import_wire_buffer(wire.ImportBufferRequest(1, 1, export), mapping)
                window = remote_l3_session._register_mpi_host_window(worker, wire_window, mapping, 7, 0)
                entry = remote_l3_session._RemoteBufferEntry(
                    mapping, 4, 1, export.address_space, owner=worker, offset=2, wire=window
                )
                run = RunHandle(worker, 1, ())
                run._resources.touched_identities.add(window.identity)
                worker._abandoned_run_handles.append(run)
                with pytest.raises(RuntimeError, match="abandoned run"):
                    entry.close()
                assert mapping.buf is not None

                def drain():
                    assert mapping.buf is not None

                native.close.side_effect = drain
            native.close.assert_called_once()
            assert mapping.buf is None
            assert not worker._mpi_host_windows


def _bare_l3_worker():
    """An L3 Worker with the state ``_create_buffer_locked`` and ``release_buffer`` read — no
    fork, no device, no ``init()``."""
    w = Worker.__new__(Worker)
    w.level = 3
    w._chip_shms = [object()]
    w._sub_shms = []
    w._next_level_shms = []
    w._registry_lock = threading.Lock()
    w._owner_instance_id = mint_owner_instance_id()
    w._buffer_identity_allocator = LocalEndpointBufferIdentityAllocator(w._owner_instance_id)
    w._buffers = {}
    w._hierarchical_start_mu = threading.Lock()
    w._hierarchical_start_cv = threading.Condition(w._hierarchical_start_mu)
    w._accepted_run_handles = set()
    w._abandoned_run_handles = []
    # Run admission is shared/exclusive now, not a plain Lock: production code calls
    # `.exclusive()` / `.shared()` on it, so the stand-in has to be the real type.
    w._submit_mu = _SharedExclusiveLock()
    w._chip_run_touched_identities = {}
    w._chip_import_registry = None
    w._reexport_by_source = {}
    w._worker = None
    return w


def test_owner_buffer_entry_reads_the_buffer_backing():
    # An ALLOC_REMOTE_BUFFER entry holds a Worker-owned Buffer: the address the copy and TASK paths
    # dereference is the Buffer's own mapping, and the name EXPORT_BUFFER hands out is its shm's.
    w = _bare_l3_worker()
    buffer = w._create_buffer_locked(64)
    entry = remote_l3_session._RemoteBufferEntry(
        buffer, 64, 1, remote_l3_session.RemoteAddressSpace.REMOTE_DEVICE, owner=w
    )
    assert entry.addr == buffer.base
    assert buffer.shm is not None
    assert entry.shm_name == buffer.shm.name

    entry.close()
    assert buffer.shm is None  # closed and unlinked by its owner
    assert not w._buffers  # and the owner's registry entry went with it
    assert entry.owner is None


def test_owner_buffer_entry_retains_owner_across_a_rejected_release():
    # close() must not clear self.owner before release_buffer() actually succeeds: if it raises
    # (an in-flight run still references this identity), a retried close() has to go through the
    # guard again, not fall through to a direct self.data.close() that bypasses it.
    w = _bare_l3_worker()
    buffer = w._create_buffer_locked(64)
    entry = remote_l3_session._RemoteBufferEntry(
        buffer, 64, 1, remote_l3_session.RemoteAddressSpace.REMOTE_DEVICE, owner=w
    )
    resources = _RunResources()
    resources.touched_identities.add(buffer.identity)
    handle = RunHandle(w, run_id=1, keepalive=())
    handle._resources = resources
    handle._cleanup_published = False
    w._accepted_run_handles.add(handle)

    with pytest.raises(RuntimeError, match="in-flight run"):
        entry.close()
    assert entry.owner is w
    assert not buffer.closed
    assert w._buffers  # registry entry survives the rejection too

    handle._cleanup_published = True
    entry.close()
    assert buffer.closed
    assert not w._buffers
    assert entry.owner is None


def test_session_scoped_buffer_entry_closes_its_own_backing():
    # A runner with no forked child mints the backing itself, so the entry has no owning Worker and
    # the loop's exit is what releases it.
    buffer = create_host_shared_buffer(64, mint_owner_instance_id(), buffer_id=7)
    entry = remote_l3_session._RemoteBufferEntry(buffer, 64, 1, remote_l3_session.RemoteAddressSpace.REMOTE_DEVICE)
    assert entry.addr == buffer.base
    assert buffer.shm is not None
    assert entry.shm_name == buffer.shm.name

    entry.close()
    assert buffer.shm is None


@pytest.mark.parametrize("mutation", [None, "identity", "backend", "extent", "generation", "offset"])
def test_remote_materializer_revalidates_borrowed_backing(mutation):
    borrowed = wrap_vmm_window(0x12340000, 128, mint_owner_instance_id(), 7, owner_worker_id=0)
    ordinary = create_host_shared_buffer(128, mint_owner_instance_id(), buffer_id=9)
    reference = buffer_reference(borrowed)
    changes = {
        "identity": {"identity": CanonicalIdentity(mint_owner_instance_id(), 7, 1)},
        "backend": {"backend_kind": BackendKind.VMM_WINDOW, "body": (0x12340000).to_bytes(8, "little")},
        "extent": {"nbytes": 64},
    }
    entries = {
        (1, 1): remote_l3_session._RemoteBufferEntry(
            borrowed, 128, 1, wire.RemoteAddressSpace.REMOTE_DEVICE, borrowed_domain=(7, 1)
        ),
        (2, 1): remote_l3_session._RemoteBufferEntry(ordinary, 128, 1, wire.RemoteAddressSpace.REMOTE_DEVICE),
    }
    tensors = (
        replace(reference, **changes.get(mutation, {})).tensor([32], DataType.UINT8, byte_offset=16),
        remote_sidecar_tensor((32,), DataType.UINT8.value, 128, 0, 2, 1, ordinary.address_space, byte_offset=16),
    )
    desc = wire.RemoteTensorDesc(
        wire.RemoteAddressSpace.REMOTE_DEVICE,
        0,
        1,
        24 if mutation == "offset" else 16,
        32,
        0,
        0,
        2 if mutation == "generation" else 1,
        0,
        0,
        0,
    )
    try:
        with (
            pytest.raises((ValueError, KeyError), match="registered descriptor|stale|byte_offset")
            if mutation
            else contextlib.nullcontext()
        ):
            args, inline = remote_l3_session._materialize_task_args(
                wire.RemoteTaskArgsWire(
                    tensors,
                    (
                        wire.RemoteTensorSidecar(True, desc),
                        wire.RemoteTensorSidecar(True, replace(desc, buffer_id=2)),
                    ),
                    (42,),
                    b"",
                ),
                entries,
                0,
                mint_inline_buffer=lambda _: pytest.fail("borrowed materialization allocated storage"),
            )
        if mutation is None:
            assert inline == [] and args.tensor(0).buffer == borrowed.to_descriptor()
            assert args.tensor(1).buffer == ordinary.to_descriptor()
            assert (args.tensor(0).byte_offset, args.tensor(1).byte_offset, args.scalar(0)) == (16, 16, 42)
            entries[(1, 1)].close()
            assert not borrowed.closed
    finally:
        ordinary.close()


@pytest.mark.parametrize("scenario", ["reuse", "conflict", "abort", "release", "missing", "reply"])
def test_borrowed_session_commit_and_revocation(monkeypatch, scenario):
    borrowed = wrap_vmm_window(0x12340000, 128, mint_owner_instance_id(), 7, owner_worker_id=0)
    members = (domain_wire.GlobalDomainMember(0, 0, 0, 0),)
    init = domain_wire.GlobalCommInitCommand("unit", "a" * 64, "sim", 0, 1, members)
    command = domain_wire.GlobalDomainCommand(
        domain_wire.GlobalDomainPhase.COMMIT,
        7,
        1,
        "tp",
        "sim",
        128,
        members,
        (domain_wire.GlobalDomainBuffer("payload", 128),),
        (domain_wire.GlobalDomainDescriptor(domain_wire.GLOBAL_DOMAIN_VERSION, 1, 0, 1, 4096, b"unit"),),
        owner_instance_id=mint_owner_instance_id(),
    )
    releases, replies = [], {}

    def commit(candidate):
        if candidate != command:
            raise ValueError("COMMIT differs from prepared domain")
        if scenario == "missing":
            raise ValueError("no registered backing")
        return (borrowed,)

    inner = SimpleNamespace(
        level=3,
        _commit_global_domain_node=commit,
        _release_global_domain_node=lambda _command, **_kwargs: releases.append(_command),
    )
    commands = {
        "commit": (wire.ControlName.ALLOC_DOMAIN, domain_wire.encode_domain_command(command)),
        "conflict": (wire.ControlName.ALLOC_DOMAIN, domain_wire.encode_domain_command(replace(command, name="other"))),
        "abort": (
            wire.ControlName.ALLOC_DOMAIN,
            domain_wire.encode_domain_command(
                replace(command, phase=domain_wire.GlobalDomainPhase.ABORT, descriptors=())
            ),
        ),
        "release": (
            wire.ControlName.RELEASE_DOMAIN,
            domain_wire.encode_release_command(domain_wire.GlobalDomainReleaseCommand(7, 1)),
        ),
        "free": (wire.ControlName.FREE_REMOTE_BUFFER, struct.pack("<iQQ", 0, 1, 1)),
        "copy_to": (wire.ControlName.COPY_TO_REMOTE, struct.pack("<iQQQQ", 0, 1, 1, 0, 4) + b"data"),
        "copy_from": (wire.ControlName.COPY_FROM_REMOTE, struct.pack("<iQQQQ", 0, 1, 1, 0, 4)),
        "export": (wire.ControlName.EXPORT_BUFFER, struct.pack("<iQQQQI", 0, 1, 1, 0, 4, 3) + struct.pack("<II", 0, 0)),
    }
    actions = {
        "reuse": ["commit", "commit", "free", "copy_to", "copy_from", "export"],
        "conflict": ["commit", "conflict", "copy_from", "commit"],
        "abort": ["commit", "abort", "copy_from"],
        "release": ["commit", "release", "copy_from"],
        "missing": ["commit", "copy_from"],
        "reply": ["commit", "copy_from"],
    }[scenario]
    controls = [(wire.ControlName.COMM_INIT, domain_wire.encode_comm_init(init))] + [
        commands[action] for action in actions
    ]
    frames = [
        SimpleNamespace(
            header=wire.FrameHeader(wire.FrameType.CONTROL, 1, 0, sequence),
            payload=struct.pack("<III", int(name), 1, len(payload)) + payload,
        )
        for sequence, (name, payload) in enumerate(controls, 1)
    ]
    frames.append(SimpleNamespace(header=wire.FrameHeader(wire.FrameType.SHUTDOWN, 1, 0, len(frames) + 1)))
    frames = iter(frames)
    interrupted = []

    def send(header, payload):
        if header.frame_type is wire.FrameType.CONTROL_REPLY:
            _sequence, name, _version, error, size = struct.unpack_from("<QIIiI", payload)
            if scenario == "reply" and not interrupted and name == wire.ControlName.ALLOC_DOMAIN and not error:
                interrupted.append(True)
                raise RuntimeError("reply interrupted")
            replies[header.sequence] = error, payload[24 : 24 + size].decode(), payload[28 + size :]

    for operation in ("memmove", "string_at"):
        monkeypatch.setattr(remote_l3_session.ctypes, operation, lambda *_: pytest.fail("device address dereferenced"))
    remote_l3_session._run_command_loop(
        Mock(receive_frame=frames.__next__, send_frame=send),
        _manifest(cluster_id="unit", global_device_ranks=[0]),
        cast(Worker, inner),
    )
    results = [replies[sequence] for sequence in range(2, len(controls) + 1)]
    assert not borrowed.closed
    if scenario in ("missing", "reply"):
        assert results[0][0] and results[1][0] and "unknown buffer" in results[1][1]
    else:
        refs = domain_wire.decode_domain_buffer_refs(results[0][2])
        assert refs == ((buffer_reference(borrowed).to_descriptor(), 1, 1),)
        if scenario in ("abort", "release"):
            assert not results[1][0] and len(releases) == 1
            assert results[2][0] and "unknown buffer" in results[2][1]
        else:
            repeated = 1 if scenario == "reuse" else 3
            assert not results[repeated][0] and results[repeated][2] == results[0][2] and releases == []
            assert all(
                error and ("borrowed" in message or "differs" in message)
                for error, message, _ in results[1:repeated] + results[repeated + 1 :]
            )


@pytest.mark.parametrize("failure", ["borrow", "before-free", "after-free"])
def test_session_cleanup_after_device_free_failure(monkeypatch, failure):
    from simpler_setup.runtime_builder import RuntimeBuilder  # noqa: PLC0415

    try:
        RuntimeBuilder(platform="a2a3sim").get_binaries("tensormap_and_ringbuffer")
    except FileNotFoundError as exc:
        pytest.skip(f"a2a3sim runtime binaries unavailable: {exc}")
    with Worker(level=2, platform="a2a3sim", runtime="tensormap_and_ringbuffer", device_id=0) as worker:
        worker.init()
        baseline = worker.committed_device_memory()
        chip = worker._chip_worker
        assert chip is not None
        native_free = type(chip).free
        releases = []
        token = 1 << 63

        def fail_once(chip, ptr):
            releases.append(ptr)
            if len(releases) == 1:
                if failure == "borrow":
                    chip._vmm_borrow(ptr, 128, token, True)
                    try:
                        return native_free(chip, ptr)
                    finally:
                        chip._vmm_borrow(ptr, 128, token, False)
                if failure == "after-free":
                    native_free(chip, ptr)
                raise RuntimeError("unknown native release outcome")
            return native_free(chip, ptr)

        free = (wire.ControlName.FREE_REMOTE_BUFFER, struct.pack("<iQQ", 0, 1, 1))
        controls = [
            (wire.ControlName.ALLOC_L2_DEVICE_BUFFER, struct.pack("<Q", 128)),
            free,
            (wire.ControlName.COPY_FROM_REMOTE, struct.pack("<iQQQQ", 0, 1, 1, 0, 1)),
            free,
            free,
        ]
        frames = [
            wire.Frame(
                wire.FrameHeader(wire.FrameType.CONTROL, 1, 0, seq), struct.pack("<III", name, 1, len(raw)) + raw
            )
            for seq, (name, raw) in enumerate(controls, 1)
        ]
        frames.append(wire.Frame(wire.FrameHeader(wire.FrameType.SHUTDOWN, 1, 0, 6), b""))
        replies = []

        def send(header, payload):
            if header.frame_type is wire.FrameType.CONTROL_REPLY:
                _, _, _, error, size = struct.unpack_from("<QIIiI", payload)
                replies.append((error, payload[24 : 24 + size].decode(), worker.committed_device_memory()))

        requests = iter(frames)
        monkeypatch.setattr(type(chip), "free", fail_once)
        remote_l3_session._run_command_loop(
            Mock(receive_frame=requests.__next__, send_frame=send), _manifest(remote_worker_level=2), worker
        )
        assert replies[0][0] == 0 and replies[0][2] == baseline + 128
        assert replies[2][0] and "released buffer" in replies[2][1]
        if failure == "borrow":
            assert replies[1][0] and "still in use" in replies[1][1]
            assert releases == [releases[0], releases[0]]
            assert replies[3:] == [(0, "", baseline), (0, "", baseline)]
        else:
            assert replies[1][0] and "unknown native release outcome" in replies[1][1]
            assert all(error and "not a live device allocation" in msg for error, msg, _ in replies[3:])
            assert len(releases) == 1
            assert worker.committed_device_memory() == baseline + (128 if failure == "before-free" else 0)
    assert not chip.initialized
