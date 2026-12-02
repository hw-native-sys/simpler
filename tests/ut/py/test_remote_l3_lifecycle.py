# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import contextlib
import ctypes
import struct
from dataclasses import replace
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
from simpler import global_comm_domain as domain_wire
from simpler import remote_l3_protocol as wire
from simpler import remote_l3_session
from simpler.buffer import (
    BackendKind,
    CanonicalIdentity,
    buffer_reference,
    create_host_shared_buffer,
    mint_owner_instance_id,
    remote_sidecar_tensor,
    wrap_vmm_window,
)
from simpler.task_interface import DataType
from simpler.worker import RunHandle, Worker, _RunResources


def _manifest(**extra):
    manifest = {
        "session_id": 1,
        "worker_id": 0,
        "parent_worker_level": 4,
        "remote_worker_level": 3,
        "platform": "a2a3sim",
        "transport": "posix_shm",
        "listen_host": "127.0.0.1",
        "connect_host": "127.0.0.1",
        "session_timeout_s": 0.01,
    }
    manifest.update(extra)
    return manifest


@pytest.mark.parametrize("command_fails", [False, True])
@pytest.mark.parametrize("release_fails", [False, True])
def test_command_loop_preserves_runtime_error_and_collects_buffer_release_errors(
    monkeypatch, command_fails, release_fails
):
    from simpler.remote_l3_protocol import ControlName, FrameHeader, FrameType  # noqa: PLC0415

    command_error = RuntimeError("controller SLR3 frame identity mismatch")
    release_error = RuntimeError("buffer release failed")
    buffers = [ctypes.create_string_buffer(8), ctypes.create_string_buffer(8)]
    worker = Mock(create_buffer=Mock(side_effect=buffers))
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

    channel = Mock(receive_frame=receive)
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
            remote_l3_session._run_command_loop(channel, _manifest(), worker, cleanup_errors=cleanup_errors)
        assert raised.value is command_error
    else:
        remote_l3_session._run_command_loop(channel, _manifest(), worker, cleanup_errors=cleanup_errors)
    assert released == buffers
    assert cleanup_errors == ([release_error] if release_fails else [])


def _bare_l3_worker():
    return Worker(level=3, num_sub_workers=1)


def test_owner_buffer_entry_reads_the_buffer_backing():
    # An ALLOC_REMOTE_BUFFER entry holds a Worker-owned Buffer: the address the copy and TASK paths
    # dereference is the Buffer's own mapping, and the name EXPORT_BUFFER hands out is its shm's.
    w = _bare_l3_worker()
    buffer = w._create_buffer_locked(64)
    entry = remote_l3_session._RemoteBufferEntry(
        buffer, 64, 1, remote_l3_session.RemoteAddressSpace.REMOTE_HOST, owner=w
    )
    assert entry.addr == buffer.base
    assert buffer.shm is not None
    assert entry.shm_name == buffer.shm.name

    entry.close(unlink=True)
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
        buffer, 64, 1, remote_l3_session.RemoteAddressSpace.REMOTE_HOST, owner=w
    )
    resources = _RunResources()
    resources.touched_identities.add(buffer.identity)
    handle = RunHandle(w, run_id=1, keepalive=())
    handle._resources = resources
    handle._cleanup_published = False
    w._accepted_run_handles.add(handle)

    with pytest.raises(RuntimeError, match="in-flight run"):
        entry.close(unlink=True)
    assert entry.owner is w
    assert not buffer.closed
    assert w._buffers  # registry entry survives the rejection too

    handle._cleanup_published = True
    entry.close(unlink=True)
    assert buffer.closed
    assert not w._buffers
    assert entry.owner is None


def test_session_scoped_buffer_entry_closes_its_own_backing():
    # A runner with no forked child mints the backing itself, so the entry has no owning Worker and
    # the loop's exit is what releases it.
    buffer = create_host_shared_buffer(64, mint_owner_instance_id(), buffer_id=7)
    entry = remote_l3_session._RemoteBufferEntry(buffer, 64, 1, remote_l3_session.RemoteAddressSpace.REMOTE_HOST)
    assert entry.addr == buffer.base
    assert buffer.shm is not None
    assert entry.shm_name == buffer.shm.name

    entry.close(unlink=True)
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
            entries[(1, 1)].close(unlink=True)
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

    channel = Mock(receive_frame=lambda: next(frames), send_frame=send)
    for operation in ("memmove", "string_at"):
        monkeypatch.setattr(remote_l3_session.ctypes, operation, lambda *_: pytest.fail("device address dereferenced"))
    remote_l3_session._run_command_loop(
        channel, _manifest(cluster_id="unit", global_device_ranks=[0]), cast(Worker, inner)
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


@pytest.mark.parametrize("stage_fails", [False, True])
def test_chip_command_loop_reports_ccu_completion_and_all_three_cleanup_acknowledgements(monkeypatch, stage_fails):
    from simpler.worker import _CCU_DOMAIN_REQUEST  # noqa: PLC0415

    digest, registration = b"C" * 32, 81
    native_handle = Mock()
    domain, dispatch, definition = 6, 40, 2
    config = struct.pack("<6i12QI", 1, 0, 0, 0, 0, 0, *([0] * 12), 0)
    args = struct.pack("<4I2Q2I", 0, 0, 0, 1, domain, registration, definition, 0)
    ctrl = wire.ControlName.CHIP_CCU_CONTROL
    commands = [_CCU_DOMAIN_REQUEST.pack(0, 0, op, bytes(32), 0) for op in (11, 12, 13)]
    frames = [
        SimpleNamespace(
            header=wire.FrameHeader(wire.FrameType.TASK, 1, 0, 1),
            payload=digest + struct.pack("<QQIII", 2, dispatch, 0, 0, 1) + config + args,
        )
    ]
    first_control = 2
    if stage_fails:
        frames.append(SimpleNamespace(header=wire.FrameHeader(wire.FrameType.TASK, 1, 0, 2), payload=frames[0].payload))
        first_control = 3
    for sequence, command in enumerate(commands, first_control):
        frames.append(
            SimpleNamespace(
                header=wire.FrameHeader(wire.FrameType.CONTROL, 1, 0, sequence),
                payload=struct.pack("<3I", int(ctrl), 1, len(command)) + command,
            )
        )
    frames.append(SimpleNamespace(header=wire.FrameHeader(wire.FrameType.SHUTDOWN, 1, 0, first_control + 3)))
    received = iter(frames)
    responses = []
    channel = Mock(receive_frame=lambda: next(received), send_frame=lambda h, p: responses.append((h, p)))
    worker = Mock(spec=Worker)
    worker.level = 2
    worker._has_fixed_memory_windows.return_value = False
    worker._chip_worker = SimpleNamespace(pipeline_depth=1, admissible_run_resource_sets=1)
    worker._mpi_ccu_terminal = False
    worker._stage_mpi_ccu_task.return_value = (Mock(), Mock(), Mock())
    if stage_fails:
        worker._stage_mpi_ccu_task.side_effect = ValueError("expired CCU binding")
    worker._control_mpi_ccu.side_effect = lambda payload, _wid: payload
    remote_l3_session._run_command_loop(
        channel,
        _manifest(platform="a5", parent_owner_instance_id=b"shmowner"),
        worker,
        {(wire.CallableKind.CHIP_CALLABLE, digest): native_handle},
    )
    token, decoded, _config, bindings, epoch = worker._stage_mpi_ccu_task.call_args.args
    assert token is native_handle and not decoded.tensor_count()
    assert (bindings, epoch.identity.dispatch_id) == (((domain, registration, definition),), dispatch)
    assert responses[1][0].frame_type == wire.FrameType.COMPLETION
    if stage_fails:
        assert b"expired CCU binding" in responses[1][1]
        assert b"chip task admission closed" in responses[2][1]
    else:
        assert responses[1][1] == wire.encode_completion(1, 0, "")
    worker._stage_mpi_ccu_task.assert_called_once()
    for sequence, ((header, payload), command) in enumerate(
        zip(responses[first_control:], commands, strict=True), first_control
    ):
        assert header.frame_type == wire.FrameType.CONTROL_REPLY
        assert payload == wire.encode_control_reply(sequence, ctrl, 1, 0, "", command)


def test_chip_registry_mutation_waits_for_strong_completion_while_memory_query_runs(monkeypatch):
    worker = Mock(spec=Worker)
    worker.level = 2
    worker._has_fixed_memory_windows.return_value = False
    worker._chip_worker = SimpleNamespace(pipeline_depth=1, admissible_run_resource_sets=1)
    run, native = Mock(), Mock()
    native.launched = True
    native._execution_ended = False
    native.done.side_effect = lambda: native._execution_ended
    worker._stage_mpi_chip_task.return_value = (run, native)
    digest, handle = b"A" * 32, Mock()
    key = (wire.CallableKind.CHIP_CALLABLE, digest)
    config = struct.pack("<6i12QI", 1, 0, 0, 0, 0, 0, *([0] * 12), 0)
    args = struct.pack("<5I", 0, 0, 0, 0, 0)

    def frame(kind, sequence, payload=b""):
        return SimpleNamespace(header=wire.FrameHeader(kind, 1, 0, sequence), payload=payload)

    def control(sequence, name, data=b""):
        return frame(wire.FrameType.CONTROL, sequence, struct.pack("<3I", name, 1, len(data)) + data)

    unregister = wire.encode_digest_callable_command(wire.RemoteRegistryTarget.REMOTE_CHIP_WORKER, *key)
    inputs = iter(
        (
            frame(wire.FrameType.TASK, 1, digest + struct.pack("<QQIII", 2, 40, 0, 0, 1) + config + args),
            control(2, wire.ControlName.UNREGISTER_CALLABLE, unregister),
            control(3, wire.ControlName.COMMITTED_DEVICE_MEMORY),
            frame(wire.FrameType.SHUTDOWN, 4),
        )
    )
    output = []

    def publish(header, payload):
        output.append((header.frame_type, header.sequence, payload))

    def query():
        assert not run.wait.called and not worker.unregister.called
        native._execution_ended = True
        return 2048

    worker.committed_device_memory.side_effect = query
    worker.unregister.side_effect = lambda _handle: run.wait.assert_called_once()
    remote_l3_session._run_command_loop(
        Mock(has_command=lambda: True, send_frame=publish, receive_frame=lambda: next(inputs)),
        _manifest(parent_owner_instance_id=b"shmowner"),
        worker,
        {key: handle},
    )
    assert [seq for _, seq, _ in output] == [0, 3, 1, 2]
    assert output[1][2] == wire.encode_control_reply(
        3, wire.ControlName.COMMITTED_DEVICE_MEMORY, 1, 0, "", struct.pack("<Q", 2048)
    )
    assert output[2][2] == wire.encode_completion(1, 0, "")
    assert output[3][2] == wire.encode_control_reply(2, wire.ControlName.UNREGISTER_CALLABLE, 1, 0, "")
    worker.unregister.assert_called_once_with(handle)
