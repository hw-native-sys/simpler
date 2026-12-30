# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

import base64
import ctypes
import json
import socket
import struct
import sys
import tempfile
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from simpler import WorkerSpec, remote_l3_session
from simpler import mpi_direct_runtime as runtime_mod
from simpler import remote_l3_protocol as wire
from simpler._worker_tree import resolve_launch_plan
from simpler.buffer import AccessMode, AddressSpace, remote_sidecar_tensor
from simpler.callable_identity import CallableHandle
from simpler.mpi_direct_cleanup import (
    MpiDirectCleanupLedger,
    MpiDirectCleanupReport,
    _CleanupReceiver,
    _RankCleanupReporter,
    _RankFailureDrain,
)
from simpler.mpi_direct_protocol import MPI_DIRECT_STARTUP_TOKEN_ENV, _gate_recv, _gate_send
from simpler.mpi_direct_topology import MpiDirectTopology, mpi_deployment
from simpler.task_interface import DataType, TensorArgType


def _topology(spec, platform="a2a3sim"):
    plan, _ = resolve_launch_plan(spec, {"platform": platform, "transport": "mpi"})
    return MpiDirectTopology.from_dict(mpi_deployment(plan))


def _subworker_spec():
    return _topology(WorkerSpec(3, children=[WorkerSpec(kind="sub")])).executor_for_rank(1)


def _chunk_view(result: bytes | memoryview) -> memoryview:
    assert isinstance(result, memoryview)
    return result


@pytest.mark.parametrize("receiving", [False, True])
def test_subworker_transfer_yields_to_failure_drain(receiving):
    spec = _subworker_spec()
    failure = _RankFailureDrain(Mock())
    mpi = Mock()
    mpi.Status.return_value.Get_count.return_value = 256
    world = Mock()
    request = world.improbe.return_value.Irecv.return_value if receiving else world.Isend.return_value

    def transfer_pending():
        failure.requested.set()
        return False

    request.Test.side_effect = transfer_pending
    channel = runtime_mod._ExecutorChannel(mpi, world, spec, 42, 1.0, failure=failure)
    with pytest.raises(RuntimeError, match="MPI job is closing"):
        if receiving:
            channel.receive_frame()
        else:
            channel.send_frame(wire.FrameHeader(wire.FrameType.CONTROL_REPLY, 42, spec.worker_id, 1), b"pending")
    channel.close()
    request.Wait.assert_not_called()
    interrupted = failure.interrupted_transfer
    assert interrupted is not None
    assert interrupted[0] is request
    assert isinstance(interrupted[1], (bytes, memoryview))
    assert len(interrupted[1]) == (256 if receiving else wire.FRAME_HEADER_BYTES + len(b"pending"))


@pytest.mark.skipif(sys.platform != "linux", reason="same-host MPI descriptor passing")
def test_subworker_fd_reuses_original_buffer_and_fences_exports():
    name = wire.ControlName
    stage = remote_l3_session._SubHostStage(local=True)
    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    stage.fd.link = child
    tensor = remote_sidecar_tensor((2,), DataType.UINT8.value, 8, 0, 1, 5, AddressSpace.HOST, byte_offset=2)
    flags = wire.TENSOR_ARG_PRESENT | wire.HOST_FD | wire.HOST_INLINE_WRITEBACK | (TensorArgType.INOUT.value << 4)
    desc = wire.RemoteTensorDesc(wire.RemoteAddressSpace.HOST_INLINE, 0, 0, 0, 2, 0, 0, 0, 0, 0, flags)
    args = wire.RemoteTaskArgsWire((tensor,), (wire.RemoteTensorSidecar(True, desc),), (), b"")
    key = wire.host_fd_key(tensor.buffer.identity)

    def update(mapped):
        assert mapped[0].byte_offset == 2
        with mapped[0].buffer as data:
            assert len(data) == 2
            data[0] += 1

    with parent, child, tempfile.TemporaryFile() as file:
        file.write(b"abcdefgh")
        file.flush()

        def send(size=8, access=AccessMode.READWRITE):
            socket.send_fds(parent, [key], [file.fileno()])
            return stage.control(name.IMPORT_HOST_FD, key + struct.pack("<QB", size, access))

        with pytest.raises(ValueError, match="size"):
            send(size=7)
        assert send(access=AccessMode.READ) == b""
        with pytest.raises(ValueError, match="Host FD import"):
            runtime_mod._execute_subworker_task(update, args, stage)
        stage.control(name.RELEASE_HOST_FD, key)
        assert send() == b""
        with pytest.raises(ValueError, match="duplicate"):
            send()
        stale = remote_sidecar_tensor((2,), DataType.UINT8.value, 8, 0, 1, 6, AddressSpace.HOST, byte_offset=2)
        with pytest.raises(ValueError, match="Host FD import"):
            runtime_mod._execute_subworker_task(update, replace(args, tensors=(stale,)), stage)
        wrong = replace(args, remote_desc=(wire.RemoteTensorSidecar(True, replace(desc, nbytes=3)),))
        with pytest.raises(ValueError, match="Host FD"):
            runtime_mod._execute_subworker_task(update, wrong, stage)

        def fail(mapped):
            update(mapped)
            raise RuntimeError("after shared write")

        with pytest.raises(RuntimeError, match="after shared write"):
            runtime_mod._execute_subworker_task(fail, args, stage)
        file.seek(0)
        assert file.read() == b"abddefgh"
        assert runtime_mod._execute_subworker_task(update, args, stage) == b""
        file.seek(0)
        assert file.read() == b"abedefgh"

        held = []
        runtime_mod._execute_subworker_task(lambda mapped: held.append(mapped[0].buffer), args, stage)
        with pytest.raises(BufferError, match="live CPU exports"):
            stage.control(name.RELEASE_HOST_FD, key)
        assert bytes(held[0]) == b"ed"
        held.pop().release()
        assert stage.control(name.RELEASE_HOST_FD, key) == b""
        with pytest.raises(ValueError, match="Host FD import"):
            runtime_mod._execute_subworker_task(update, args, stage)
        stage.shutdown()
        assert child.fileno() == -1


@pytest.mark.skipif(sys.platform != "linux", reason="same-host MPI descriptor passing")
@pytest.mark.parametrize("staged", [False, True])
def test_subworker_fd_with_private_tensor(staged):
    name = wire.ControlName
    stage = remote_l3_session._SubHostStage(local=True)
    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    stage.fd.link = child
    first = remote_sidecar_tensor((1,), DataType.UINT8.value, 8, 0, 1, 1, AddressSpace.HOST)
    shared = first.buffer.tensor((2,), DataType.UINT8.value, (2,), 1)
    private = remote_sidecar_tensor((2,), DataType.UINT8.value, 2, 0, 2, 1, AddressSpace.HOST)
    key = wire.host_fd_key(first.buffer.identity)
    flags = wire.TENSOR_ARG_PRESENT | (TensorArgType.INPUT.value << 4) | wire.HOST_FD
    source = wire.RemoteTensorDesc(wire.RemoteAddressSpace.HOST_INLINE, 0, 0, 0, 3, 0, 0, 0, 0, 0, flags)
    flags = wire.TENSOR_ARG_PRESENT | (TensorArgType.INOUT.value << 4) | wire.HOST_INLINE_WRITEBACK
    output = replace(source, nbytes=2, flags=flags, inline_payload_len=2)
    data = b"12"
    chunk = struct.pack("<QIQI", 7, 1, 0, 2)
    if staged:
        stage.control(name.OPEN_HOST_STAGE, struct.pack("<QIIQI", 7, 1, 1, 2, 3))
        stage.control(name.WRITE_HOST_STAGE, chunk + data)
        output = replace(output, inline_payload_len=0, generation=7, flags=flags | wire.HOST_STAGED)
        data = b""
    args = wire.RemoteTaskArgsWire(
        (shared, private), (wire.RemoteTensorSidecar(True, source), wire.RemoteTensorSidecar(True, output)), (), data
    )

    def update(mapped):
        with mapped[0].buffer as src, mapped[1].buffer as dst:
            assert src.readonly and src[::2].tobytes() == b"bd"
            assert bytes(dst) == b"12"
            dst.cast("B")[:] = src[::2]

    with parent, child, tempfile.TemporaryFile() as file:
        file.write(b"abcdefgh")
        file.flush()
        socket.send_fds(parent, [key], [file.fileno()])
        stage.control(name.IMPORT_HOST_FD, key + struct.pack("<QB", 8, AccessMode.READWRITE))
        reply = runtime_mod._execute_subworker_task(update, args, stage)
        if staged:
            assert reply == b""
            with _chunk_view(stage.control(name.READ_HOST_STAGE, chunk)) as result:
                assert bytes(result) == b"bd"
        else:
            assert reply == b"bd"
        stage.shutdown()
        assert not stage.fd.imports


@pytest.mark.skipif(sys.platform != "linux", reason="same-host MPI descriptor passing")
def test_subworker_fd_rolls_back_failed_import_and_drains_unrelated_exports(monkeypatch):
    stage = remote_l3_session._SubHostStage(local=True)
    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    stage.fd.link = child
    name = wire.ControlName
    first, second = (wire.HOST_FD_KEY.pack(b"12345678", i, 1) for i in (1, 2))
    close_fd = remote_l3_session.os.close

    def late_failure(fd):
        close_fd(fd)
        raise OSError("late close failure")

    with parent, child, tempfile.TemporaryFile() as file:
        file.truncate(8)

        def send(key):
            socket.send_fds(parent, [key], [file.fileno()])
            stage.control(name.IMPORT_HOST_FD, key + struct.pack("<QB", 8, AccessMode.READWRITE))

        with monkeypatch.context() as patch:
            patch.setattr(remote_l3_session, "os", SimpleNamespace(close=late_failure))
            with pytest.raises(OSError, match="late close failure"):
                send(first)
        assert not stage.fd.imports
        send(first)
        previous = stage.fd.imports[first]
        with pytest.raises(ValueError, match="duplicate Host FD packet"):
            send(first)
        assert stage.fd.imports[first] is previous and not previous.closed
        send(second)
        with stage.fd.imports[second].host_view(), pytest.raises(BufferError, match="live CPU exports"):
            stage.shutdown()
        assert child.fileno() == -1
        assert list(stage.fd.imports) == [second]
        stage.shutdown()
        assert not stage.fd.imports


@pytest.mark.skipif(sys.platform != "linux", reason="same-host MPI descriptor passing")
def test_subworker_fd_rejects_mismatched_packet_and_closes_link():
    stage = remote_l3_session._SubHostStage(local=True)
    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    stage.fd.link = child
    with parent, child, tempfile.TemporaryFile() as file:
        socket.send_fds(parent, [struct.pack("<QQI", 1, 4, 3)], [file.fileno()])
        with pytest.raises(ValueError, match="invalid Host FD packet"):
            stage.control(wire.ControlName.IMPORT_HOST_FD, struct.pack("<QQIQB", 2, 4, 3, 8, AccessMode.READWRITE))
        assert not stage.fd.imports and child.fileno() == -1


def test_subworker_without_shared_socket_namespace_keeps_chunked_transport(monkeypatch):
    stage = remote_l3_session._SubHostStage(local=True)
    monkeypatch.setattr(stage.fd, "_connect", Mock(side_effect=ConnectionRefusedError()))
    name = wire.ControlName
    assert stage.control(name.CONNECT_HOST_FD, bytes(52)) == b"\x01"
    assert stage.fd.link is None
    token = struct.pack("<Q", 1)
    assert stage.control(name.OPEN_HOST_INOUT, token + b"abc") == b""
    assert stage.control(name.CLOSE_HOST_STAGE, token) == b""
    remote = remote_l3_session._SubHostStage(local=False)
    with pytest.raises(ValueError, match="invalid Direct MPI Host FD"):
        remote.control(name.CONNECT_HOST_FD, bytes(52))


def test_worker_stage_uses_combined_inout_but_cannot_skip_or_reclaim_loaned_bytes():
    worker = Mock()
    data = ctypes.create_string_buffer(b"old")
    worker.create_buffer.side_effect = lambda size: Mock(base=ctypes.addressof(data), shm=None)
    stage = remote_l3_session._HostStage(worker, local=False)
    cmd = wire.ControlName
    token = struct.pack("<Q", 1)
    assert stage.control(cmd.OPEN_HOST_INOUT, token + b"new") == b""
    assert data.value == b"new"
    stage.complete = True
    data[0] = b"N"
    assert stage.control(cmd.CLOSE_HOST_INOUT, token) == b"New"
    worker.release_buffer.assert_called_once()
    assert not stage.views
    assert stage.control(cmd.OPEN_HOST_STAGE, struct.pack("<QIIQI", 2, 1, 0, 3, 3)) == b""
    chunk = struct.pack("<QIQI", 2, 0, 0, 3)
    with pytest.raises(ValueError, match="zero range"):
        stage.control(cmd.ZERO_HOST_RANGE, chunk)
    stage.complete = True
    with pytest.raises(ValueError, match="cursor"):
        stage.control(cmd.TAKE_HOST_CHUNK, chunk)
    stage.close()
    assert worker.release_buffer.call_count == 2


def test_partial_stage_close_preserves_only_unconfirmed_views():
    worker = Mock()
    owners = [Mock(shm=None) for _ in range(3)]
    worker.create_buffer.side_effect = owners
    released = []

    def release(buffer):
        if buffer is owners[1] and len(released) < 2:
            raise BufferError("device loan outstanding")
        released.append(owners.index(buffer))

    worker.release_buffer.side_effect = release
    stage = remote_l3_session._HostStage(worker, local=False)
    cmd = wire.ControlName
    token = struct.pack("<Q", 7)
    request = struct.pack("<QI", 7, 3) + b"".join(struct.pack("<IQI", i, 8, 3) for i in range(3))
    stage.control(cmd.OPEN_HOST_STAGE, request)
    with pytest.raises(BufferError, match="device loan"):
        stage.control(cmd.CLOSE_HOST_STAGE, token)
    assert sorted(released) == [0, 2]
    assert list(stage.views) == [1]
    assert stage.control(cmd.CLOSE_HOST_STAGE, token) == b""
    assert stage.control(cmd.CLOSE_HOST_STAGE, token) == b""
    assert sorted(released) == [0, 1, 2]


def test_single_chunk_inout_copies_input_and_closes_only_after_success():
    name = wire.ControlName
    stage = remote_l3_session._ChunkStage()
    size = wire.STAGE_CHUNK_BYTES
    token = struct.pack("<Q", 9)
    raw = bytearray(token + b"x" * size)
    for invalid in (token, bytes(raw) + b"x"):
        with pytest.raises(ValueError):
            stage.control(name.OPEN_HOST_INOUT, invalid)
    assert stage.control(name.OPEN_HOST_INOUT, memoryview(raw)) == b""
    assert stage.views[0].offset == 0 and stage.views[0].written == size
    raw[8] = 0
    assert stage.views[0].backing.storage[0] == ord("x")
    with pytest.raises(ValueError):
        stage.control(name.OPEN_HOST_INOUT, bytes(raw))
    with pytest.raises(ValueError):
        stage.control(name.CLOSE_HOST_INOUT, token)
    assert stage.views
    assert stage.control(name.CLOSE_HOST_STAGE, token) == b""
    assert not stage.views
    with pytest.raises(ValueError):
        stage.control(name.OPEN_HOST_INOUT, bytes(raw))
    token = struct.pack("<Q", 10)
    stage.control(name.OPEN_HOST_INOUT, token + b"abc")
    stage.complete = True
    stage.views[0].backing.storage[1] = ord("x")
    for invalid in (struct.pack("<Q", 9), token + b"x"):
        with pytest.raises(ValueError):
            stage.control(name.CLOSE_HOST_INOUT, invalid)
    with _chunk_view(stage.control(name.CLOSE_HOST_INOUT, token)) as result:
        assert not stage.views
        assert result == b"axc"
    with pytest.raises(ValueError):
        stage.control(name.CLOSE_HOST_INOUT, token)
    stage.control(name.OPEN_HOST_STAGE, struct.pack("<QIIQI", 11, 1, 0, 3, 3))
    stage.complete = True
    with pytest.raises(ValueError):
        stage.control(name.CLOSE_HOST_INOUT, struct.pack("<Q", 11))
    stage.close()


def test_subworker_zero_range_requires_ordered_private_upload():
    name = wire.ControlName
    stage = remote_l3_session._SubHostStage(local=False)
    size = wire.STAGE_CHUNK_BYTES + 5
    caps = stage.control(name.OPEN_HOST_STAGE, struct.pack("<QIIQI", 9, 1, 0, size, 3))
    assert caps == bytes([wire.STAGE_ZEROED])
    stage.control(name.WRITE_HOST_STAGE, struct.pack("<QIQI", 9, 0, 0, 1) + b"a")
    gap = struct.pack("<QIQI", 9, 0, 1, size - 2)
    for token, index, offset, count in ((8, 0, 1, 1), (9, 1, 1, 1), (9, 0, 2, 1), (9, 0, 1, 0), (9, 0, 1, size)):
        with pytest.raises(ValueError, match="zero range"):
            stage.control(name.ZERO_HOST_RANGE, struct.pack("<QIQI", token, index, offset, count))
    with pytest.raises(struct.error):
        stage.control(name.ZERO_HOST_RANGE, gap + b"x")
    stage.control(name.ZERO_HOST_RANGE, gap)
    with pytest.raises(ValueError, match="zero range"):
        stage.control(name.ZERO_HOST_RANGE, gap)
    stage.control(name.WRITE_HOST_STAGE, struct.pack("<QIQI", 9, 0, size - 1, 1) + b"z")
    assert stage.views[0].written == size
    assert stage.views[0].backing.storage[:: size // 2] == b"a\x00z"
    stage.close()
    for direction in (1, 2):
        stage.control(name.OPEN_HOST_STAGE, struct.pack("<QIIQI", 10 + direction, 1, 0, size, direction))
        stage.used = direction == 1
        with pytest.raises(ValueError, match="zero range"):
            stage.control(name.ZERO_HOST_RANGE, struct.pack("<QIQI", stage.token, 0, 0, 1))
        stage.close()
    assert name.ZERO_HOST_RANGE in remote_l3_session._STAGE_COMMANDS


@pytest.mark.parametrize("reclamation", ["native", "unavailable", "refused"])
def test_subworker_take_releases_only_acknowledged_pages_and_rejects_replay(monkeypatch, reclamation):
    if reclamation == "unavailable":
        monkeypatch.setattr(remote_l3_session, "_create_memfd", Mock(side_effect=OSError("memfd unavailable")))
    reclaimed = False
    native_punch = remote_l3_session._punch_hole

    def reclaim(fd, offset, length):
        nonlocal reclaimed
        reclaimed = reclamation != "refused" and native_punch(fd, offset, length)
        return reclaimed

    punch = Mock(side_effect=reclaim)
    monkeypatch.setattr(remote_l3_session, "_punch_hole", punch)
    name = wire.ControlName
    stage = remote_l3_session._ChunkStage()
    size = wire.STAGE_CHUNK_BYTES
    stage.control(name.OPEN_HOST_STAGE, struct.pack("<QIIQI", 7, 1, 0, 128 << 20, 2))
    image = stage.views[0].backing
    image.storage[: size + 3] = b"x" * size + b"end"
    first = struct.pack("<QIQI", 7, 0, 0, size)
    last = struct.pack("<QIQI", 7, 0, size, 3)
    with pytest.raises(ValueError):
        stage.control(name.TAKE_HOST_CHUNK, first)
    stage.complete = True
    with pytest.raises(ValueError):
        stage.control(name.TAKE_HOST_CHUNK, last)
    with _chunk_view(stage.control(name.TAKE_HOST_CHUNK, first)) as data:
        assert data == b"x" * size
    punch.assert_not_called()
    for cmd in (name.TAKE_HOST_CHUNK, name.READ_HOST_STAGE):
        with pytest.raises(ValueError):
            stage.control(cmd, first)
    with _chunk_view(stage.control(name.TAKE_HOST_CHUNK, last)) as data:
        assert data == b"end"
    if image.fd is None:
        punch.assert_not_called()
        assert image.storage[:size] == b"x" * size
    else:
        punch.assert_called_once_with(image.fd, 0, size)
        assert image.storage[:size] == (bytes(size) if reclaimed else b"x" * size)
    assert stage.control(name.CLOSE_HOST_STAGE, struct.pack("<Q", 7)) == b""


@pytest.mark.parametrize("unsupported", [False, True])
def test_subworker_take_preserves_unaligned_tail(monkeypatch, unsupported):
    stage = remote_l3_session._ChunkStage()
    name = wire.ControlName
    size = wire.STAGE_CHUNK_BYTES
    stage.control(name.OPEN_HOST_STAGE, struct.pack("<QIIQI", 9, 1, 0, 128 << 20, 2))
    view = stage.views[0]
    view.offset = 3
    view.size = size + 4
    view.backing.storage[size - 1 : size + 7] = b"@payload"
    stage.complete = True
    if unsupported:
        monkeypatch.setattr(remote_l3_session, "_punch_hole", lambda *_: False)
    with _chunk_view(stage.control(name.TAKE_HOST_CHUNK, struct.pack("<QIQI", 9, 0, 0, size - 4))):
        pass
    with _chunk_view(stage.control(name.TAKE_HOST_CHUNK, struct.pack("<QIQI", 9, 0, size - 4, 8))) as result:
        assert result == b"@payload"
    stage.close()


def test_subworker_take_falls_back_to_private_storage_without_memfd(monkeypatch):
    def unavailable():
        raise OSError("memfd unavailable")

    monkeypatch.setattr(remote_l3_session, "_create_memfd", unavailable)
    stage = remote_l3_session._ChunkStage()
    name = wire.ControlName
    stage.control(name.OPEN_HOST_STAGE, struct.pack("<QIIQI", 17, 1, 0, 128 << 20, 3))
    image = stage.views[0].backing
    assert image.fd is None
    image.storage[4095:4098] = b"abc"
    stage.complete = True
    with _chunk_view(stage.control(name.TAKE_HOST_CHUNK, struct.pack("<QIQI", 17, 0, 0, 4096))) as result:
        assert result[-1] == ord("a")
    with _chunk_view(stage.control(name.TAKE_HOST_CHUNK, struct.pack("<QIQI", 17, 0, 4096, 2))) as result:
        assert result == b"bc"
    assert image.storage[4095:4098] == b"abc"
    stage.close()


def test_subworker_reuses_frame_without_aliasing_stage():
    spec = _subworker_spec()
    mpi = Mock()
    world = Mock()
    channel = runtime_mod._ExecutorChannel(mpi, world, spec, 42, 1.0, failure=_RankFailureDrain(Mock()))
    stage = remote_l3_session._ChunkStage()
    name = wire.ControlName
    size = wire.STAGE_CHUNK_BYTES
    stage.control(name.OPEN_HOST_STAGE, struct.pack("<QIIQI", 7, 1, 0, size, 3))
    chunk = struct.pack("<QIQI", 7, 0, 0, size)
    data = b"x" * size
    request = struct.pack("<III", name.WRITE_HOST_STAGE, 1, len(chunk) + size) + chunk + data
    uploaded = wire.encode_frame(wire.FrameHeader(wire.FrameType.CONTROL, 42, spec.worker_id, 3), request)
    mpi.Status.return_value.Get_count.return_value = len(uploaded)
    mpi.Status.return_value.Get_tag.return_value = runtime_mod.COMMAND_REQUEST_TAG

    def receive(buffers):
        buffers[0][:] = uploaded
        return Mock(Test=Mock(return_value=True))

    world.improbe.return_value.Irecv.side_effect = receive
    command = wire.decode_control(channel.receive_frame().payload)
    assert isinstance(command.command_bytes, memoryview)
    assert command.command_bytes.readonly
    storage = command.command_bytes.obj
    stage.control(command.control_name, command.command_bytes)
    stage.complete = True
    with _chunk_view(stage.control(name.READ_HOST_STAGE, chunk)) as result:
        channel.send_stage_read(4, name.READ_HOST_STAGE, result)
    sent = world.Isend.call_args.args[0][0]
    assert sent.obj is storage
    payload = wire.encode_control_reply(4, name.READ_HOST_STAGE, 1, 0, "", data)
    assert sent == wire.encode_frame(wire.FrameHeader(wire.FrameType.CONTROL_REPLY, 42, spec.worker_id, 4), payload)
    sent[-1] = 0
    assert stage.control(name.READ_HOST_STAGE, chunk) == data
    stage.close()


@pytest.mark.parametrize("executor", ["sub", "l2", "l3"])
def test_single_import_rollback_failure_cannot_acknowledge_refusal(monkeypatch, executor):
    topology = _topology(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
    spec = topology.executor_for_rank(1)
    key = wire.HOST_FD_KEY.pack(b"12345678", 1, 1)
    data = key + struct.pack("<QB", 8, AccessMode.READWRITE)
    payload = struct.pack("<III", wire.ControlName.IMPORT_HOST_FD, 1, len(data)) + data
    channel = Mock()
    channel.receive_frame.side_effect = [
        wire.Frame(wire.FrameHeader(wire.FrameType.CONTROL, 42, spec.worker_id, 1), payload),
        wire.Frame(wire.FrameHeader(wire.FrameType.SHUTDOWN, 42, spec.worker_id, 2), b""),
    ]
    imports = remote_l3_session._HostImports(None, True)
    backing = Mock()
    backing.close.side_effect = [BufferError("unmap failed"), None]

    def publish_then_fail(_data, *, reject):
        assert not reject
        imports.imports[key] = backing
        raise OSError("late close failure")

    monkeypatch.setattr(imports, "_import", publish_then_fail)
    monkeypatch.setattr(remote_l3_session, "_HostImports", lambda *_: imports)
    monkeypatch.setattr(runtime_mod, "_ExecutorChannel", lambda *_args, **_kwargs: channel)
    with pytest.raises(RuntimeError, match="late close failure.*unmap failed"):
        if executor == "sub":
            runtime_mod._run_subworker_executor(None, None, topology, 42, spec, None, None)
        else:
            remote_l3_session._run_command_loop(
                channel,
                {"session_id": 42, "worker_id": spec.worker_id, "mpi_local_stage": True},
                Mock(level=2 if executor == "l2" else 3),
                forward_mapped_host=executor == "l3",
            )
    assert all(call.args[0].frame_type != wire.FrameType.CONTROL_REPLY for call in channel.send_frame.call_args_list)
    assert channel.receive_frame.call_count == 1
    if executor != "sub":
        assert imports.imports == {key: backing}
        imports.release(key)
    assert not imports.imports and backing.close.call_count == 2


def test_subworker_releases_chunk_before_next_receive(monkeypatch):
    topology = _topology(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
    spec = topology.executor_for_rank(1)
    size = wire.STAGE_CHUNK_BYTES
    token = 7

    class Channel:
        previous = None
        replies = 0

        def receive_frame(self):
            assert self.previous is None or self.previous() is None
            if self.replies == 0:
                name = wire.ControlName.OPEN_HOST_STAGE
                data = struct.pack("<QIIQI", token, 1, 0, size, 1)
            elif self.replies == 1:
                name = wire.ControlName.WRITE_HOST_STAGE
                data = struct.pack("<QIQI", token, 0, 0, size) + bytes(size)
            else:
                return wire.Frame(wire.FrameHeader(wire.FrameType.SHUTDOWN, 42, spec.worker_id, 0), b"")
            payload = struct.pack("<III", name, 1, len(data)) + data
            frame = wire.Frame(wire.FrameHeader(wire.FrameType.CONTROL, 42, spec.worker_id, self.replies + 1), payload)
            self.previous = weakref.ref(frame)
            return frame

        def send_frame(self, header, payload):
            if header.frame_type == wire.FrameType.CONTROL_REPLY:
                assert struct.unpack_from("<i", payload, 16)[0] == 0
                self.replies += 1

        def close(self):
            pass

    channel = Channel()
    monkeypatch.setattr(runtime_mod, "_ExecutorChannel", lambda *_args, **_kwargs: channel)
    assert runtime_mod._run_subworker_executor(None, None, topology, 42, spec, None, None) == 0
    assert channel.replies == 2


def test_a2a3_fatal_run_notifies_controller_before_device_close(monkeypatch):
    host = "127.0.0.1"
    topology = _topology(WorkerSpec(3, children=[WorkerSpec(2, device_id=0)]), "a2a3")
    ledger = MpiDirectCleanupLedger(topology, "job", 42)
    digest = bytes(32)
    handle = CallableHandle("sha256:" + digest.hex(), "CHIP_CALLABLE", "LOCAL_CHIP")
    target = object()
    monkeypatch.setattr(remote_l3_session, "_prepare_chip_callable", lambda *_: target)

    def control(sequence, name, command):
        payload = struct.pack("<III", name, 1, len(command)) + command
        return wire.encode_frame(wire.FrameHeader(wire.FrameType.CONTROL, 42, 0, sequence), payload)

    key = wire.RemoteRegistryTarget.REMOTE_CHIP_WORKER, wire.CallableKind.CHIP_CALLABLE, digest
    prepare = control(
        1, wire.ControlName.PREPARE_REGISTER_CALLABLE, wire.encode_register_callable_command(*key, 1, b"")
    )
    commit = control(2, wire.ControlName.COMMIT_REGISTER_CALLABLE, wire.encode_digest_callable_command(*key))
    # One TASK with the default CallConfig and empty arguments.
    payload = digest + bytes(struct.calcsize("<8iI")) + bytes(struct.calcsize("<5I"))
    task = wire.encode_frame(wire.FrameHeader(wire.FrameType.TASK, 42, 0, 3), payload)
    status = SimpleNamespace(Get_tag=lambda: runtime_mod.COMMAND_REQUEST_TAG)
    incoming = iter([(status, frame) for frame in (prepare, commit, task)])

    def receive(_mpi, _world, _source, tag=None, _frames=None):
        return next(incoming) if tag is None else None

    monkeypatch.setattr(runtime_mod, "_receive_frame", receive)
    error = RuntimeError("fatal device error")
    run = SimpleNamespace(
        _run_id=1,
        _terminal=True,
        _finalization_abandoned=False,
        _finalization_error=error,
        wait=Mock(side_effect=error),
    )
    worker = Mock(
        level=2,
        _mpi_staging_grant=1,
        _chip_worker=SimpleNamespace(_run_slot_grant=1),
        _global_node_domains={},
        _mpi_native_contexts={},
        _buffer_exports={},
    )
    worker._register_direct.return_value = handle
    worker._submit_cancellable_l2.return_value = run, Mock()
    worker._chip_run_for.return_value = SimpleNamespace(_owner_recovery_required=False)
    with _CleanupReceiver(host, "token", ledger) as receiver:
        root, chip = [_RankCleanupReporter(host, receiver.port, "token", r) for r in ledger.snapshot().values()]
        controller = _RankFailureDrain(root)
        controller.start(watch_deadline=time.monotonic() + 5)

        def close_device():
            # The controller must stop timing the outstanding command even if reset blocks.
            assert receiver.wait_for_failure(0)
            assert controller.requested.wait(2)
            assert ledger.snapshot()[1].cleanup == "unknown"

        worker._close_framework.side_effect = close_device
        try:
            with pytest.raises(RuntimeError, match="fatal device error"):
                runtime_mod._run_executor(
                    SimpleNamespace(Exception=OSError, BYTE=object()),
                    Mock(),
                    topology,
                    42,
                    topology.executors[0],
                    worker,
                    chip,
                    failure=_RankFailureDrain(chip),
                )
        finally:
            controller.close()
        worker._register_direct.assert_called_once_with(target)
        worker._close_framework.assert_called_once()
        assert receiver.failure and "fatal device error" in receiver.failure
        assert ledger.snapshot()[1].cleanup == "succeeded"


_ROOT, _OWN, _OTHER = "192.0.2.10", "192.0.2.20", "192.0.2.21"


@pytest.mark.parametrize("launcher_rank", [0, 1], ids=["chip", "cpu"])
@pytest.mark.parametrize(
    ("hosts", "local", "expected_error"),
    [
        pytest.param((_ROOT, _OWN, _OTHER), [_OWN, _OTHER], "one IP address per physical host", id="aliases"),
        pytest.param((_ROOT, _OWN, _OTHER), ["192.0.2.30"], "not assigned", id="no-match"),
        pytest.param((_ROOT, _OWN, _OTHER), [_ROOT], "not assigned", id="controller-only"),
        pytest.param((_ROOT, _OWN, _OTHER), [_OTHER], "not assigned", id="other-rank-only"),
        pytest.param((_ROOT, _OWN, _OTHER), [_OWN], None, id="own-address"),
        pytest.param((_ROOT, "127.0.0.2", _OTHER), [_ROOT], "not assigned", id="unassigned-child"),
        pytest.param((_OWN, _OWN, _OWN), [_OTHER], "not assigned", id="single-host"),
    ],
)
def test_executor_checks_all_hosts_before_mpi_join(monkeypatch, launcher_rank, hosts, local, expected_error):
    root, own, other = hosts
    chip, cpu = (own, other) if launcher_rank == 0 else (other, own)
    monkeypatch.setattr("_task_interface._local_ipv4_addresses", lambda: [root])
    topology = _topology(
        WorkerSpec(
            3,
            host=root,
            children=[WorkerSpec(2, host=chip, device_id=0), WorkerSpec(kind="sub", host=cpu, worker_id=7)],
        )
    )
    manifest = topology.runtime_manifest(42)
    manifest.update(startup_timeout_s=5, session_timeout_s=5)
    data = base64.urlsafe_b64encode(json.dumps(manifest).encode()).decode()
    monkeypatch.setattr("_task_interface._local_ipv4_addresses", lambda: local)
    monkeypatch.setenv(MPI_DIRECT_STARTUP_TOKEN_ENV, "token")
    monkeypatch.setattr(runtime_mod, "_launcher_rank", lambda: launcher_rank)

    with socket.socket() as listener, ThreadPoolExecutor(max_workers=1) as pool:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(5)
        host, port = listener.getsockname()
        rank = pool.submit(runtime_mod.run_runtime, data, startup_host=host, startup_port=port)
        with listener.accept()[0] as peer:
            deadline = time.monotonic() + 5
            report = _gate_recv(peer, deadline)
            # Stop at the gate before admitting any device.
            _gate_send(peer, {"token": "token", "state": "failed", "error": "stop at gate", "cleanup_timeout_s": 5})
            assert _gate_recv(peer, deadline)["state"] == "cleaned"
        if expected_error:
            assert report["state"] == "failed"
            error = str(report["error"])
            assert own in error
            if expected_error == "one IP address per physical host":
                assert other in error and root not in error
            else:
                assert f"rank {launcher_rank + 1}" in error
            with pytest.raises(ValueError, match=expected_error):
                rank.result(timeout=5)
        else:
            assert report["state"] == "ready"
            with pytest.raises(RuntimeError, match="stop at gate"):
                rank.result(timeout=5)


@pytest.mark.parametrize("resources_remain", [False, True])
def test_l2_reports_rollback_when_gate_rejects_startup(monkeypatch, resources_remain):
    topology = _topology(WorkerSpec(3, children=[WorkerSpec(2, device_id=0)]))
    worker = SimpleNamespace(
        init=Mock(),
        close=Mock(),
        _has_live_resources=lambda: resources_remain,
    )

    def reject(*_args, cleanup, **_kwargs):
        cleanup()
        raise RuntimeError("startup gate rejected rank")

    monkeypatch.setenv(MPI_DIRECT_STARTUP_TOKEN_ENV, "token")
    monkeypatch.setattr(runtime_mod, "_launcher_rank", lambda: 0)
    monkeypatch.setattr(runtime_mod, "_assert_native_wire_constants", lambda: None)
    monkeypatch.setattr(runtime_mod, "_create_rank_worker", lambda *_args: worker)
    monkeypatch.setattr(runtime_mod, "_pre_mpi_gate", reject)
    ledger = MpiDirectCleanupLedger(topology, "job", 42)
    with _CleanupReceiver("127.0.0.1", "token", ledger) as receiver:
        manifest = topology.runtime_manifest(42)
        manifest["cleanup_report"] = {"job_id": "job", "port": receiver.port}
        data = base64.urlsafe_b64encode(json.dumps(manifest).encode("utf-8")).decode("ascii")
        with pytest.raises(RuntimeError, match="startup gate rejected rank"):
            runtime_mod.run_runtime(data, startup_host="127.0.0.1", startup_port=1)

    worker.init.assert_not_called()
    worker.close.assert_called_once()
    report = ledger.snapshot()[1]
    assert report.sequence == 2
    assert report.command == "not_observed"
    assert report.cleanup == ("failed" if resources_remain else "succeeded")
    assert bool(report.failures) == resources_remain
    assert ledger.snapshot()[0].cleanup == "unknown"


@pytest.mark.parametrize("buffer_fails", [False, True])
@pytest.mark.parametrize("worker_fails", [False, True])
def test_fatal_command_error_is_independent_of_release_result(monkeypatch, buffer_fails, worker_fails):
    topology = _topology(WorkerSpec(4, children=[WorkerSpec(3, children=[WorkerSpec(kind="sub")])]))
    command_error = RuntimeError("controller SLR3 frame identity mismatch")

    def loop(*_args, cleanup_errors=None, cancellation):
        if buffer_fails and cleanup_errors is not None:
            cleanup_errors.append(RuntimeError("buffer release failed"))
        raise command_error

    monkeypatch.setitem(sys.modules, "simpler.remote_l3_session", SimpleNamespace(_run_command_loop=loop))
    channel = Mock(shutdown_observed=False)
    monkeypatch.setattr(runtime_mod, "_ExecutorChannel", Mock(return_value=channel))
    worker = Mock(close=Mock(side_effect=RuntimeError("worker release failed") if worker_fails else None))
    records = []
    reporter = _RankCleanupReporter("127.0.0.1", 1, "token", MpiDirectCleanupReport("job", 1, 1, 0, "L3"))
    monkeypatch.setattr(reporter, "_send", records.append)

    with pytest.raises(RuntimeError) as raised:
        runtime_mod._run_executor(None, None, topology, 1, topology.executors[0], worker, reporter)
    assert raised.value is command_error
    worker.close.assert_called_once()
    channel.close.assert_called_once()
    assert len(records) == 1
    report = records[0]
    assert report.command == "not_observed"
    assert report.cleanup == ("failed" if buffer_fails or worker_fails else "succeeded")
    assert all("identity mismatch" not in failure for failure in report.failures)
    assert any("buffer release failed" in failure for failure in report.failures) == buffer_fails
    assert any("worker release failed" in failure for failure in report.failures) == worker_fails
