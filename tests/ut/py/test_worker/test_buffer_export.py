# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Public export recovery uses the same lease API as normal retirement."""

import struct
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from simpler import remote_l3_session
from simpler.buffer_export import _MPI_ALLOC_REPLY, _MPI_LEASE_REQUEST, BufferExport, BufferExportError
from simpler.mpi_direct_topology import MpiDirectTopology, build_l3_mpi_topology
from simpler.remote_l3_protocol import (
    CallableKind,
    ControlName,
    Frame,
    FrameHeader,
    FrameType,
    RemoteAddressSpace,
    decode_frame,
)
from simpler.remote_l3_session import _RemoteBufferEntry
from simpler.task_interface import CallConfig, RunPreparationRefused, TaskArgs
from simpler.worker import Worker

from ._harness import _FakeChipImpl, fake_chip_l3, install_fake_chip


@pytest.fixture
def shareable_storage(monkeypatch):
    def allocate(chip, size):
        base = chip.malloc(size)
        return SimpleNamespace(device_addr=base, mapping_bytes=4096, shareable_handle=base + 1)

    monkeypatch.setattr(_FakeChipImpl, "device_id", 0, raising=False)
    monkeypatch.setattr(_FakeChipImpl, "_malloc_shareable", allocate, raising=False)
    monkeypatch.setattr(_FakeChipImpl, "_vmm_borrow", lambda *args: None, raising=False)


@pytest.mark.parametrize("failure", ["retain-before", "retain-after", "release-before", "release-after"])
def test_export_lease_lifetime_and_recovery(monkeypatch, shareable_storage, failure):
    operations = []
    with fake_chip_l3(monkeypatch) as owner:
        original = owner._vmm_request

        def record_request(worker, operation, *args, **kwargs):
            operations.append(operation)
            return original(worker, operation, *args, **kwargs)

        monkeypatch.setattr(owner, "_vmm_request", record_request)
        memory = owner.device_memory(worker_id=0)
        root = memory.malloc(512, exportable=True)
        first, second = owner.export_buffer(root), owner.export_buffer(root)
        assert first.token != second.token and first.token >= 1 << 63
        owner.release_export(first)
        with pytest.raises(RuntimeError, match="external"):
            memory.free(root)
        owner.release_export(second)
        request = owner._vmm_request

        def lose_reply(worker, operation, *args, **kwargs):
            target = 2 if failure.startswith("release") else 1
            if operation == target and failure.endswith("before"):
                raise TimeoutError("not sent")
            reply = request(worker, operation, *args, **kwargs)
            if operation == target:
                raise TimeoutError("reply lost")
            return reply

        exported = owner.export_buffer(root) if failure.startswith("release") else None
        with monkeypatch.context() as patch:
            patch.setattr(owner, "_vmm_request", lose_reply)
            with pytest.raises(TimeoutError if exported else BufferExportError) as error:
                owner.release_export(exported) if exported else owner.export_buffer(root)
            if exported is None:
                exported = error.value.exported
            with pytest.raises(TimeoutError):
                owner.release_export(exported)
            with pytest.raises(RuntimeError, match="external"):
                memory.free(root)
            with pytest.raises(RuntimeError, match="external"):
                owner.close()
        operations.clear()
        owner.release_export(exported)
        assert operations == ([1, 2] if failure.startswith("retain") else [2])
        memory.free(root)


def test_mpi_retirement_releases_an_unconfirmed_lease_without_replaying_retain(monkeypatch, shareable_storage):
    with fake_chip_l3(monkeypatch) as owner:
        memory = owner.device_memory(worker_id=0)
        buffer = memory.malloc(512, exportable=True)
        entry = _RemoteBufferEntry(buffer, 512, 1, RemoteAddressSpace.REMOTE_DEVICE, owner=owner)
        token = (1 << 63) + 1
        exported = BufferExport(b"returned export descriptor", token + 1, 0, 1, 4096)
        retired = []

        def unconfirmed(_buffer):
            raise BufferExportError(exported)

        def retire(lease):
            retired.append(lease)

        monkeypatch.setattr(owner, "export_buffer", unconfirmed)
        monkeypatch.setattr(owner, "release_export", retire)
        with pytest.raises(BufferExportError):
            entry.change_export_lease(token, retain=True)
        assert entry.export_leases == {token: exported}
        entry.change_export_lease(token, retain=False)
        entry.change_export_lease(token, retain=False)
        assert retired == [exported]
        assert not entry.export_leases
        with pytest.raises(ValueError, match="new export token"):
            entry.change_export_lease(token, retain=True)
        memory.free(buffer)


@pytest.mark.parametrize("retain", [True, False], ids=["export", "release"])
def test_mpi_export_control_fence_precedes_chip_lock(monkeypatch, shareable_storage, retain):
    reached_fence = Event()
    with fake_chip_l3(monkeypatch) as owner:
        memory = owner.device_memory(worker_id=0)
        buffer = memory.malloc(512, exportable=True)
        registered = owner._child_alloc.get(buffer.identity)
        assert registered is not None
        registered._remote_ref = (1, 1)
        owner._mpi_device_allocations.add(buffer.identity)
        actions = []

        def send_lease(worker_id, control, payload):
            assert worker_id == 0 and control == ControlName.LEASE_L2_DEVICE_BUFFER
            actions.append(_MPI_LEASE_REQUEST.unpack(payload)[-1])
            return b""

        monkeypatch.setattr(owner, "_mpi_device_control", send_lease)
        exported = None if retain else owner.export_buffer(buffer)
        admission = owner._device_control_admission

        def observe_fence(api, **kwargs):
            reached_fence.set()
            return admission(api, **kwargs)

        try:
            with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as executor:
                patch.setattr(owner, "_device_control_admission", observe_fence)
                # The graph builder owns admission and must still be able to take the chip lock.
                with owner._submit_mu.exclusive():
                    future = (
                        executor.submit(owner.export_buffer, buffer)
                        if exported is None
                        else executor.submit(owner.release_export, exported)
                    )
                    assert reached_fence.wait(timeout=5)
                    chip_lock = owner._child_prov_worker_lock(0)
                    acquired = chip_lock.acquire(blocking=False)
                    if acquired:
                        chip_lock.release()
                result = future.result(timeout=5)
            if retain:
                exported = result
        finally:
            if retain and exported is not None:
                owner.release_export(exported)
            owner._mpi_device_allocations.remove(buffer.identity)
            memory.free(buffer)
        assert acquired, "a lease operation held the chip lock while waiting on graph admission"
        assert actions == [1, 0]


def test_mpi_export_retires_after_host_cleanup_failure(monkeypatch, shareable_storage):
    with fake_chip_l3(monkeypatch, device_ids=(0, 1)) as owner:
        memory = owner.device_memory(worker_id=0)
        buffer = memory.malloc(512, exportable=True)
        registered = owner._child_alloc.get(buffer.identity)
        assert registered is not None
        registered._remote_ref = (1, 1)
        owner._mpi_device_allocations.add(buffer.identity)
        external_mapping = True
        lose_release_reply = False
        remote_tokens = set()

        def send_lease(worker_id, control, payload):
            assert worker_id == 0 and control == ControlName.LEASE_L2_DEVICE_BUFFER
            buffer_id, generation, token, retain = _MPI_LEASE_REQUEST.unpack(payload)
            assert (buffer_id, generation) == (1, 1)
            if retain:
                remote_tokens.add(token)
            else:
                assert not external_mapping
                remote_tokens.discard(token)
                if lose_release_reply:
                    raise TimeoutError("injected lost release reply")
            return b""

        monkeypatch.setattr(owner, "_mpi_device_control", send_lease)
        exported = owner.export_buffer(buffer)
        retired = False
        try:
            owner._record_unreclaimable("injected unconfirmed domain cleanup")
            with pytest.raises(RuntimeError, match="no further work is admitted"):
                owner.export_buffer(buffer)
            with pytest.raises(RuntimeError, match="external buffer exports"):
                owner.close()

            external_mapping = False
            lose_release_reply = True
            with pytest.raises(TimeoutError, match="lost release reply"):
                owner.release_export(exported)
            with pytest.raises(RuntimeError, match="external buffer exports"):
                owner.close()
            lose_release_reply = False
            owner.release_export(exported)
            retired = True
            owner.check_exports_retired()
            assert not remote_tokens
            with pytest.raises(RuntimeError, match="no further work is admitted"):
                memory.malloc(512)
            owner.close()
        finally:
            if not retired:
                # Recover the fake device when the tested cleanup path is broken.
                external_mapping = False
                lose_release_reply = False
                owner._ordered_cleanup_error = None
                owner._delegated_session_fatal = None
                owner.release_export(exported)


@pytest.mark.parametrize("bad_reply", ["device", "extent"])
def test_mpi_reclaims_unpublished_device_allocation(monkeypatch, bad_reply):
    with fake_chip_l3(monkeypatch) as owner:
        # Intercept transport at the controller boundary. A static MPI placement
        # lets the real public allocator run against replies from this fake rank.
        topology = MpiDirectTopology.from_dict(
            build_l3_mpi_topology(
                "localhost", [("localhost", 0)], platform="a2a3", comm_profile="a3-fabric-v1", num_sub_workers=1
            )
        )
        session = SimpleNamespace(parent_rank=0, topology=topology, job_failed=None)
        seen = []
        live = set()

        def control(worker_id, command, payload):
            assert worker_id == 0
            seen.append(command)
            if command == ControlName.FREE_REMOTE_BUFFER:
                _, buffer_id, generation = struct.unpack("<iQQ", payload)
                reference = (buffer_id, generation)
                if len(seen) == 2:
                    # L2 replies with an error before reclaiming the allocation.
                    # The MPI control channel remains usable.
                    raise RuntimeError("L2 could not free the allocation")
                live.remove(reference)
                return b""
            handle = (1 if len(seen) == 1 else 2, 1)
            live.add(handle)
            assert command == ControlName.ALLOC_SHARED_L2_DEVICE_BUFFER
            extent = 256 if len(seen) == 1 and bad_reply == "extent" else 4096
            device = 1 if len(seen) == 1 and bad_reply == "device" else 0
            return _MPI_ALLOC_REPLY.pack(*handle, 123, extent, device)

        with monkeypatch.context() as patch:
            patch.setattr(owner, "_mpi_direct_worker_ids", [0])
            patch.setattr(owner, "_mpi_direct_session", session)
            patch.setattr(owner, "_mpi_device_control", control)
            memory = owner.device_memory(worker_id=0)
            with pytest.raises(RuntimeError, match="Direct MPI.*allocation") as failure:
                memory.malloc(512, exportable=True)
            assert str(failure.value.__cause__) == "L2 could not free the allocation"
            assert live == {(1, 1)}
            buffer = memory.malloc(512, exportable=True)
            assert seen[1:3] == [ControlName.FREE_REMOTE_BUFFER, ControlName.FREE_REMOTE_BUFFER]
            assert buffer._remote_ref == (2, 1)
            assert live == {(2, 1)}
            memory.free(buffer)
            assert not live


@pytest.mark.parametrize(
    ("exportable", "malformed_reply"),
    [
        pytest.param(True, _MPI_ALLOC_REPLY.pack(1, 1, 123, 256, 0), id="duplicate"),
        pytest.param(True, struct.pack("<Q", 3), id="short"),
        pytest.param(True, struct.pack("<QQ", 3, 1), id="short-with-reference"),
        pytest.param(False, struct.pack("<QQ", 3, 1) + b"invalid", id="ordinary-trailing"),
    ],
)
def test_mpi_invalid_allocation_reply_leaves_existing_export_releasable(monkeypatch, exportable, malformed_reply):
    with fake_chip_l3(monkeypatch) as owner:
        topology = MpiDirectTopology.from_dict(
            build_l3_mpi_topology(
                "localhost", [("localhost", 0)], platform="a2a3", comm_profile="a3-fabric-v1", num_sub_workers=1
            )
        )
        session = SimpleNamespace(parent_rank=0, topology=topology, job_failed=None)
        replies = iter((struct.pack("<QQ", 1, 1), _MPI_ALLOC_REPLY.pack(2, 1, 123, 4096, 0), malformed_reply))
        controls = []
        owner_leases = set()

        def control(worker_id, command, payload):
            assert worker_id == 0
            controls.append(command)
            if command == ControlName.LEASE_L2_DEVICE_BUFFER:
                buffer_id, generation, token, retain = _MPI_LEASE_REQUEST.unpack(payload)
                assert (buffer_id, generation) == (2, 1)
                if retain:
                    owner_leases.add(token)
                else:
                    owner_leases.remove(token)
                return b""
            if command == ControlName.FREE_REMOTE_BUFFER:
                return b""
            return next(replies)

        with monkeypatch.context() as patch:
            patch.setattr(owner, "_mpi_direct_worker_ids", [0])
            patch.setattr(owner, "_mpi_direct_session", session)
            patch.setattr(owner, "_mpi_device_control", control)
            memory = owner.device_memory(worker_id=0)
            memory.malloc(512)
            exported = owner.export_buffer(memory.malloc(512, exportable=True))
            try:
                with pytest.raises(RuntimeError, match="Direct MPI.*allocation"):
                    memory.malloc(512, exportable=exportable)
                last_control = (
                    ControlName.ALLOC_SHARED_L2_DEVICE_BUFFER if exportable else ControlName.ALLOC_L2_DEVICE_BUFFER
                )
                assert controls == [
                    ControlName.ALLOC_L2_DEVICE_BUFFER,
                    ControlName.ALLOC_SHARED_L2_DEVICE_BUFFER,
                    ControlName.LEASE_L2_DEVICE_BUFFER,
                    last_control,
                ]
                with pytest.raises(RuntimeError, match="allocation.*unconfirmed"):
                    memory.malloc(512)
                assert len(controls) == 4
                assert owner_leases == {exported.token}
            finally:
                owner.release_export(exported)
            assert controls[-1] == ControlName.LEASE_L2_DEVICE_BUFFER
            owner.check_exports_retired()
            assert not owner_leases


def test_mpi_l2_keeps_channel_open_after_preparation_refusal(monkeypatch):
    digest = bytes.fromhex("ab" * 32)
    frames = iter(
        (
            Frame(FrameHeader(FrameType.TASK, 1, 0, 1), digest),
            Frame(FrameHeader(FrameType.TASK, 1, 0, 2), digest),
            Frame(FrameHeader(FrameType.SHUTDOWN, 1, 0, 3), b""),
        )
    )
    replies = []
    install_fake_chip(monkeypatch)
    with Worker(level=2, device_id=0, platform="a2a3sim", runtime="tensormap_and_ringbuffer") as owner:
        owner.init()
        run = Mock(side_effect=[RunPreparationRefused("prepare refused before launch"), None])
        monkeypatch.setattr(owner, "run", run)
        monkeypatch.setattr(remote_l3_session, "read_frame", lambda _conn: next(frames))
        monkeypatch.setattr(
            remote_l3_session,
            "decode_task_payload",
            lambda _payload: SimpleNamespace(callable_digest=digest, args=None, config=CallConfig()),
        )
        monkeypatch.setattr(remote_l3_session, "_materialize_task_args", lambda *_args, **_kwargs: (TaskArgs(), []))
        remote_l3_session._run_command_loop(
            Mock(sendall=lambda packet: replies.append(decode_frame(packet))),
            {"session_id": 1, "worker_id": 0, "mpi_worker_path": "L3/L2[0]"},
            owner,
            {(CallableKind.CHIP_CALLABLE, digest): Mock()},
        )
        assert run.call_count == 2
    assert [reply.header.sequence for reply in replies] == [0, 1, 2]
    assert b"prepare refused before launch" in replies[1].payload


def test_mpi_l2_can_release_export_after_task_failure(monkeypatch, shareable_storage):
    digest = bytes.fromhex("ab" * 32)
    export_token = (1 << 63) + 1
    replies = []

    def control(sequence, name, payload):
        return Frame(
            FrameHeader(FrameType.CONTROL, 1, 0, sequence), struct.pack("<III", name, 1, len(payload)) + payload
        )

    def lease(sequence, token, *, retain):
        return control(sequence, ControlName.LEASE_L2_DEVICE_BUFFER, _MPI_LEASE_REQUEST.pack(1, 1, token, int(retain)))

    # The consumer releases only after it has unmapped. Replay must be safe if the release reply was lost.
    frames = iter(
        (
            control(1, ControlName.ALLOC_SHARED_L2_DEVICE_BUFFER, struct.pack("<Q", 512)),
            lease(2, export_token, retain=True),
            Frame(FrameHeader(FrameType.TASK, 1, 0, 3), digest),
            lease(4, export_token + 1, retain=True),
            Frame(FrameHeader(FrameType.TASK, 1, 0, 5), digest),
            lease(6, export_token, retain=False),
            lease(7, export_token, retain=False),
            Frame(FrameHeader(FrameType.SHUTDOWN, 1, 0, 8), b""),
        )
    )
    install_fake_chip(monkeypatch)
    owner = Worker(level=2, device_id=0, platform="a2a3sim", runtime="tensormap_and_ringbuffer")
    try:
        owner.init()

        def fail_task(*_args):
            raise RuntimeError("L2 task failed with a live external mapping")

        monkeypatch.setattr(owner, "run", fail_task)
        monkeypatch.setattr(remote_l3_session, "read_frame", lambda _conn: next(frames))
        monkeypatch.setattr(
            remote_l3_session,
            "decode_task_payload",
            lambda _payload: SimpleNamespace(callable_digest=digest, args=None, config=CallConfig()),
        )
        monkeypatch.setattr(remote_l3_session, "_materialize_task_args", lambda *_args, **_kwargs: (TaskArgs(), []))
        connection = Mock(sendall=lambda packet: replies.append(decode_frame(packet)))
        remote_l3_session._run_command_loop(
            connection,
            {"session_id": 1, "worker_id": 0, "mpi_worker_path": "L3/L2[0]"},
            owner,
            {(CallableKind.CHIP_CALLABLE, digest): Mock()},
        )
        owner.check_exports_retired()
    finally:
        try:
            # Retire any lease deliberately stranded by a broken command loop before finalizing the fake chip.
            for lease_entry in tuple(owner._buffer_exports.values()):
                owner.release_export(lease_entry.exported)
        finally:
            owner.close()

    assert [reply.header.sequence for reply in replies] == list(range(8))
    assert b"L2 task failed" in replies[3].payload
    assert b"task admission is closed" in replies[5].payload
    control_statuses = [struct.unpack_from("<i", replies[seq].payload, 16)[0] for seq in (1, 2, 4, 6, 7)]
    assert control_statuses == [0, 0, 1, 0, 0]
