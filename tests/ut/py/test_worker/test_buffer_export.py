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
from contextlib import closing
from dataclasses import replace
from enum import IntEnum
from queue import Queue
from threading import Event
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
from _task_interface import _DeviceLeaseControlNotSent, _DeviceLeaseReplyPending
from simpler import WorkerSpec, remote_l3_protocol, remote_l3_session
from simpler.buffer_export import (
    _MPI_LEASE_REQUEST,
    _SHARE,
    BufferExport,
    BufferExportError,
    DomainWindowMapping,
    _AllocationInfo,
    _ExternalExportsActive,
    _HandleType,
    _pack_allocation,
    _unpack_share,
)
from simpler.callable_identity import CallableHandle
from simpler.comm_domain import CommDomainRef
from simpler.comm_provider import RegionControlError
from simpler.comm_provider_control import parse_request
from simpler.mpi_direct_topology import MpiDirectTopology
from simpler.remote_l3_protocol import (
    ControlName,
    Frame,
    FrameHeader,
    FrameType,
    RemoteAddressSpace,
    decode_frame,
    encode_frame,
)
from simpler.remote_l3_session import _RemoteBufferEntry
from simpler.task_interface import CallConfig, CommDomainHandle, CommDomainMember, RunPreparationRefused, TaskArgs
from simpler.worker import Worker, _Lifecycle, _MpiDirectSessionRuntime

from ._harness import _FakeChipImpl, fake_chip_l3, install_fake_chip


@pytest.fixture
def shareable_storage(monkeypatch):
    def allocate(chip, size, *, require_fabric=False):
        assert not require_fabric
        base = chip.malloc(size)
        return SimpleNamespace(
            device_addr=base,
            mapping_bytes=4096,
            shareable_handle=base + 1,
            superpod_id=-1,
            fabric_handle=b"",
        )

    monkeypatch.setattr(_FakeChipImpl, "device_id", 0, raising=False)
    monkeypatch.setattr(_FakeChipImpl, "_malloc_shareable", allocate, raising=False)
    monkeypatch.setattr(_FakeChipImpl, "_vmm_borrow", lambda *args: None, raising=False)


def test_shared_allocation_rejects_corrupt_metadata():
    fields = [_HandleType.IPC, 0, -1, 512, 4096, bytes(128)]
    for index, invalid in (
        (0, 255),  # unknown kind
        (2, 0),  # IPC with a SuperPoD
        (3, 511),  # logical size disagrees with the request
        (4, 511),  # mapping too small
        (5, bytes(127) + b"\x01"),  # IPC with a nonzero handle tail
    ):
        corrupt = fields.copy()
        corrupt[index] = invalid
        with pytest.raises(ValueError, match="shared allocation"):
            _unpack_share(_SHARE.pack(*corrupt), 512)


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
        with pytest.raises(ValueError, match="matching live"):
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
        with monkeypatch.context() as patch:
            patch.setattr(owner, "_vmm_request", Mock(side_effect=TimeoutError("reply lost")))
            with pytest.raises(BufferExportError) as error:
                entry.change_export_lease(token, retain=True)
        assert entry.export_leases == {token: error.value.exported}
        release = Mock(wraps=owner.release_export)
        monkeypatch.setattr(owner, "release_export", release)
        entry.change_export_lease(token, retain=False)
        entry.change_export_lease(token, retain=False)
        release.assert_called_once_with(error.value.exported)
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


@pytest.mark.parametrize("failure", ["ordered-cleanup", "delegated-region"])
def test_mpi_export_retires_after_host_cleanup_failure(monkeypatch, shareable_storage, failure):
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
            if failure == "delegated-region":

                def malformed_reply(staged):
                    assert parse_request(staged).provider_path == b"L3/L2[1]"
                    staged[:] = bytes(len(staged))

                monkeypatch.setattr(owner, "_exchange_delegated_region", malformed_reply)
                with pytest.raises(RegionControlError, match="unsupported delegated-region version"):
                    owner.run(
                        owner.register(
                            lambda orch, _args, _cfg: orch.create_worker_chip_region(
                                worker_id=1, payload_bytes=512, counter_bytes=64
                            ),
                            kind="orch",
                        )
                    )
            else:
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


def _device_topology(*children: WorkerSpec) -> MpiDirectTopology:
    from unittest.mock import patch  # noqa: PLC0415

    with patch("simpler._worker_tree.local_worker_ips", return_value={"192.0.2.100"}):
        worker = Worker(WorkerSpec(3, host="192.0.2.100", children=children), platform="a2a3", transport="mpi")
    assert worker._mpi_direct_session is not None
    return worker._mpi_direct_session.topology


@pytest.mark.parametrize("bad_reply", ["device", "extent"])
def test_mpi_reclaims_unpublished_device_allocation(monkeypatch, bad_reply):
    with fake_chip_l3(monkeypatch) as owner:
        # Intercept transport at the controller boundary. A static MPI placement
        # lets the real public allocator run against replies from this fake rank.
        topology = _device_topology(WorkerSpec(2, device_id=0), WorkerSpec(kind="sub"))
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
            return _pack_allocation(*handle, _AllocationInfo(0, 123, extent, device), 512)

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
        pytest.param(True, _pack_allocation(1, 1, _AllocationInfo(0, 123, 256, 0), 512), id="duplicate"),
        pytest.param(True, struct.pack("<Q", 3), id="short"),
        pytest.param(True, struct.pack("<QQ", 3, 1), id="short-with-reference"),
        pytest.param(False, struct.pack("<QQ", 3, 1) + b"invalid", id="ordinary-trailing"),
    ],
)
def test_mpi_invalid_allocation_reply_leaves_existing_export_releasable(monkeypatch, exportable, malformed_reply):
    with fake_chip_l3(monkeypatch) as owner:
        topology = _device_topology(WorkerSpec(2, device_id=0), WorkerSpec(kind="sub"))
        session = SimpleNamespace(parent_rank=0, topology=topology, job_failed=None)
        replies = iter(
            (struct.pack("<QQ", 1, 1), _pack_allocation(2, 1, _AllocationInfo(0, 123, 4096, 0), 512), malformed_reply)
        )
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
    with Worker(WorkerSpec(2, device_id=0), platform="a2a3sim", runtime="tensormap_and_ringbuffer") as owner:
        owner.init()
        run = Mock(side_effect=[RunPreparationRefused("prepare refused before launch"), None])
        monkeypatch.setattr(owner, "run", run)
        monkeypatch.setattr(
            remote_l3_session,
            "decode_task_payload",
            lambda _payload: SimpleNamespace(
                callable_digest=digest, args=SimpleNamespace(callable_refs=()), config=CallConfig()
            ),
        )
        monkeypatch.setattr(remote_l3_session, "_materialize_task_args", lambda *_args, **_kwargs: (TaskArgs(), []))
        monkeypatch.setattr(
            remote_l3_session,
            "_resolve_chip_handle",
            lambda _handles, key: Mock(spec=CallableHandle) if key == digest else None,
        )
        remote_l3_session._run_command_loop(
            Mock(
                receive_frame=frames.__next__, send_frame=lambda header, payload: replies.append(Frame(header, payload))
            ),
            {"session_id": 1, "worker_id": 0, "mpi_worker_path": "L3/L2[0]"},
            owner,
        )
        assert run.call_count == 2
    assert [reply.header.sequence for reply in replies] == [0, 1, 2]
    assert b"prepare refused before launch" in replies[1].payload


@pytest.mark.parametrize("interrupt", [None, "retain", "release"])
def test_mpi_l2_can_release_export_after_task_failure_or_interruption(monkeypatch, shareable_storage, interrupt):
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
            lease(4, export_token + int(interrupt is None), retain=True),
            Frame(FrameHeader(FrameType.TASK, 1, 0, 5), digest),
            lease(6, export_token, retain=False),
            lease(7, export_token, retain=False),
            control(8, ControlName.FREE_REMOTE_BUFFER, struct.pack("<iQQ", 0, 1, 1)),
            Frame(FrameHeader(FrameType.SHUTDOWN, 1, 0, 9), b""),
        )
    )
    install_fake_chip(monkeypatch)
    owner = Worker(WorkerSpec(2, device_id=0), platform="a2a3sim", runtime="tensormap_and_ringbuffer")
    try:
        owner.init()

        def interrupt_after(func, stage):
            def run(*args, **kwargs):
                result = func(*args, **kwargs)
                if stage == interrupt:
                    raise KeyboardInterrupt(stage)
                return result

            return Mock(side_effect=run)

        release = interrupt_after(owner.release_export, "release")
        monkeypatch.setattr(owner, "release_export", release)
        monkeypatch.setattr(owner, "_export_buffer", interrupt_after(owner._export_buffer, "retain"))

        def fail_task(*_args):
            if interrupt is None:
                raise RuntimeError("L2 task failed with a live external mapping")

        monkeypatch.setattr(owner, "run", fail_task)
        monkeypatch.setattr(
            remote_l3_session,
            "decode_task_payload",
            lambda _payload: SimpleNamespace(
                callable_digest=digest, args=SimpleNamespace(callable_refs=()), config=CallConfig()
            ),
        )
        monkeypatch.setattr(remote_l3_session, "_materialize_task_args", lambda *_args, **_kwargs: (TaskArgs(), []))
        connection = Mock(
            receive_frame=frames.__next__, send_frame=lambda header, payload: replies.append(Frame(header, payload))
        )
        monkeypatch.setattr(
            remote_l3_session,
            "_resolve_chip_handle",
            lambda _handles, key: Mock(spec=CallableHandle) if key == digest else None,
        )
        remote_l3_session._run_command_loop(
            connection,
            {"session_id": 1, "worker_id": 0, "mpi_worker_path": "L3/L2[0]", "local_mpi_chip": True},
            owner,
        )
        owner.check_exports_retired()
    finally:
        try:
            # Retire any lease deliberately stranded by a broken command loop before finalizing the fake chip.
            for lease_entry in tuple(owner._buffer_exports.values()):
                owner.release_export(lease_entry.exported)
        finally:
            owner.close()

    release.assert_called_once()
    assert [reply.header.sequence for reply in replies] == list(range(9))
    if interrupt is None:
        assert b"L2 task failed" in replies[3].payload
        assert b"task admission is closed" in replies[5].payload
        assert b"only resource cleanup" in replies[8].payload
    else:
        assert b"new export token" in replies[4].payload
    control_statuses = [struct.unpack_from("<i", replies[seq].payload, 16)[0] for seq in (1, 2, 4, 6, 7, 8)]
    assert control_statuses == [
        0,
        int(interrupt == "retain"),
        1,
        int(interrupt == "release"),
        0,
        int(interrupt is None),
    ]


@pytest.mark.parametrize("token", [-1, 1 << 64])
def test_invalid_forwarded_retirement_token_does_not_pin_close(monkeypatch, token):
    stage = WorkerSpec(3, children=[WorkerSpec(2, device_id=0)])
    worker = Worker(WorkerSpec(4, children=[stage]), platform="a2a3sim", transport="mpi")
    worker._lifecycle = _Lifecycle.READY
    with monkeypatch.context() as patch:
        patch.setattr(worker, "_require_remote_worker_started", lambda _: None)
        native = Mock()
        patch.setattr(worker, "_worker", native)
        with pytest.raises(struct.error):
            worker.retire_remote_device_export(0, BufferExport(b"descriptor", token, 0, 7, 4096))
        native.remote_domain_control.assert_not_called()
    assert not worker._forwarded_retirements and not worker._forwarded_retirement_active
    worker.close()
    assert worker._lifecycle is _Lifecycle.CLOSED


def test_forwarded_retirement_pins_both_close_and_its_exact_identity(monkeypatch, shareable_storage):
    stages = [WorkerSpec(3, children=[WorkerSpec(2, device_id=i)]) for i in range(2)]
    worker = Worker(WorkerSpec(4, children=stages), platform="a2a3sim", transport="mpi")
    worker._lifecycle = _Lifecycle.READY
    monkeypatch.setattr(worker, "_require_remote_worker_started", lambda _: None)
    entered, release = Event(), Event()
    exported = BufferExport(b"descriptor", 10, 0, 7, 4096)

    def control(worker_id, *_args):
        if worker_id == 0:
            entered.set()
            assert release.wait(5)
            raise _DeviceLeaseReplyPending("late reply")
        return b""

    worker._worker = SimpleNamespace(remote_domain_control=control)
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(worker.retire_remote_device_export, 0, exported)
            try:
                assert entered.wait(5)
                with pytest.raises(_DeviceLeaseControlNotSent):
                    worker.retire_remote_device_export(0, exported)
                worker.retire_remote_device_export(1, exported)
                with pytest.raises(_ExternalExportsActive):
                    worker.close()
            finally:
                release.set()
            with pytest.raises(_DeviceLeaseReplyPending):
                pending.result()
        with pytest.raises(_ExternalExportsActive):
            worker.close()
        commands = []

        def acknowledge(_worker, _command, payload):
            commands.append(payload[8])
            if commands == [0, 1]:
                raise _DeviceLeaseReplyPending("ACK reply lost")
            return b""

        worker._worker = SimpleNamespace(remote_domain_control=acknowledge)
        with pytest.raises(_DeviceLeaseReplyPending):
            worker.retire_remote_device_export(0, exported)
        with pytest.raises(_ExternalExportsActive):
            worker.close()
        worker.retire_remote_device_export(0, exported)
        assert commands == [0, 1, 1]
        assert not worker._forwarded_retirements
        with fake_chip_l3(monkeypatch) as owner:
            owner._retired_forwarded_exports = {}
            memory = owner.device_memory(worker_id=0)

            def normal_release(_worker, _command, payload):
                token, acknowledge = struct.unpack_from("<QB", payload)
                owner._retire_forwarded_device_export(token, payload[9:], acknowledge=bool(acknowledge))
                return b""

            worker._worker = SimpleNamespace(remote_domain_control=normal_release)
            for _ in range(32):
                root = memory.malloc(128, exportable=True)
                exported = owner.export_buffer(root)
                owner.release_export(exported)
                memory.free(root)
                assert owner._retired_forwarded_exports == {exported.token: exported.descriptor}
                worker.retire_remote_device_export(0, exported)
                assert not owner._retired_forwarded_exports
            with pytest.raises(ValueError, match="matching live"):
                owner._retire_forwarded_device_export(exported.token, exported.descriptor)
        worker._worker = None
        worker._forwarded_retirements[(0, exported.token)] = (exported, False)
        worker._mpi_direct_session = _MpiDirectSessionRuntime(
            topology=cast(Any, SimpleNamespace(children_of=lambda _: ())),
            session_id=1,
            hub=Mock(),
            job_failed=lambda: True,
        )
        with pytest.raises(RuntimeError, match="forwarded export retirement outcome unknown"):
            worker.close()
        assert worker._lifecycle is _Lifecycle.CLOSED
    finally:
        release.set()
        worker._mpi_direct_session = None
        worker._forwarded_retirements.clear()
        if worker._lifecycle is not _Lifecycle.CLOSED:
            worker._worker, worker._lifecycle = None, _Lifecycle.NEW
            worker.close()


@pytest.mark.parametrize("level", [3, 4])
def test_fabric_window_mapping_protects_its_owner_until_retirement(monkeypatch, level):
    from simpler import buffer_export  # noqa: PLC0415

    native = buffer_export._native
    monkeypatch.setattr(native, "_buffer_import_fabric", lambda *_: 9)
    monkeypatch.setattr(native, "_buffer_mapped_base", lambda _: 60_000)
    closed = []
    monkeypatch.setattr(native, "_buffer_close_vmm", closed.append)
    with Worker(WorkerSpec(level)) as worker:
        worker.init()
        live = worker._live_domains if level == 3 else worker._live_global_domains
        domain = CommDomainHandle(
            name="kv",
            members=(CommDomainMember(0, 0, 3, 0),),
            allocation_id=11,
            domain_id=11 if level == 4 else None,
            generation=2,
            retain_after_run=True,
            requested_window_size=128,
            ref=CommDomainRef(worker._owner_instance_id, 11, 2),
            _release_scope=worker._domain_release_scope,
            _release_fn=lambda released: live.pop(released.name),
        )
        domain._fabric_windows = ((bytes(128), 4096, 3),)
        domain._request_scope, domain._config = worker._domain_request_scope, object()
        live[domain.name] = domain
        exported = worker.export_comm_domain_window(domain, 0)
        with closing(DomainWindowMapping(exported)) as mapping:
            assert mapping.address(16, 64) == 60_016
            with pytest.raises(ValueError, match="outside"):
                mapping.address(64, 65)
            with pytest.raises(BufferError, match="external domain"):
                domain.release()
            sweep = worker._release_all_live_domains if level == 3 else worker._release_all_live_global_domains
            sweep(include_retained=True)
            assert not domain.released
            with pytest.raises(RuntimeError, match="external domain"):
                worker.close()
            with pytest.raises(ValueError, match="no matching"):
                worker.release_comm_domain_window(replace(exported, generation=3))
        worker.release_comm_domain_window(exported)
        domain.release()
        assert domain.released
    assert closed == [9]


@pytest.mark.parametrize("created", [False, True])
def test_unknown_export_retires_by_original_token_after_a_newer_export(monkeypatch, created):
    active, buffers, retains, releases = set(), iter(range(1, 9)), [], []

    def control(_worker_id, command, payload):
        if command == ControlName.ALLOC_SHARED_L2_DEVICE_BUFFER:
            return _pack_allocation(next(buffers), 1, _AllocationInfo(0, 251, 4096, 7), 64)
        if command == ControlName.FREE_REMOTE_BUFFER:
            return b""
        _, _, token, retain = _MPI_LEASE_REQUEST.unpack(payload)
        if retain:
            retains.append(token)
            if len(retains) == 1:
                if created:
                    active.add(token)
                raise TimeoutError("creation reply lost")
            active.add(token)
        else:
            releases.append(token)
            if len(releases) == 1:
                raise TimeoutError("release pending")
            active.discard(token)
        return b""

    topology = _device_topology(WorkerSpec(2, device_id=7))
    with fake_chip_l3(monkeypatch) as worker, monkeypatch.context() as patch:
        patch.setattr(worker, "_mpi_direct_worker_ids", [0])
        patch.setattr(worker, "_mpi_direct_session", SimpleNamespace(parent_rank=0, topology=topology, job_failed=None))
        patch.setattr(worker, "_mpi_device_control", control)
        memory = worker.device_memory(worker_id=0)
        first, second = [memory.malloc(64, exportable=True) for _ in range(2)]
        with pytest.raises(BufferExportError) as error:
            worker.export_buffer(first)
        with pytest.raises(TimeoutError, match="release pending"):
            worker.release_export(error.value.exported)
        with pytest.raises(RuntimeError, match="external"):
            memory.free(first)
        later = worker.export_buffer(second)
        worker.release_export(later)
        worker.release_export(error.value.exported)
        memory.free(first)
        memory.free(second)
        assert retains == [error.value.exported.token, later.token]
        assert releases == [retains[0], retains[1], retains[0]]
        assert not active and not worker._buffer_exports


def test_fabric_leases_share_one_handle_and_protect_the_backing(monkeypatch, shareable_storage):
    fabric = bytes(range(128))

    def allocate(chip, size, *, require_fabric=False):
        assert not require_fabric
        return SimpleNamespace(
            device_addr=chip.malloc(size),
            mapping_bytes=4096,
            shareable_handle=0,
            superpod_id=0,
            fabric_handle=fabric,
        )

    monkeypatch.setattr(_FakeChipImpl, "_malloc_shareable", allocate)
    with fake_chip_l3(monkeypatch) as worker:
        memory = worker.device_memory(worker_id=0)
        buf = memory.malloc(123, exportable=True)
        first, second = worker.export_buffer(buf), worker.export_buffer(buf)
        assert first.handle_type == "fabric" and first.fabric_handle == second.fabric_handle == fabric
        assert repr(fabric) not in repr(first)
        assert first.token != second.token
        with pytest.raises(ValueError, match="matching live"):
            worker.release_export(replace(first, fabric_handle=bytes(128)))
        worker.release_export(first)
        with pytest.raises(ValueError, match="matching live"):
            worker.release_export(first)
        with pytest.raises(RuntimeError, match="external"):
            worker.close()
        worker.release_export(second)
        memory.free(buf)


@pytest.mark.parametrize("partial", [False, True])
def test_failed_unmap_keeps_export_until_retry(monkeypatch, shareable_storage, partial):
    from simpler import buffer_export  # noqa: PLC0415

    from tests.ut.py.hardware.test_fabric_buffer import _import_buffer, _retire_imports  # noqa: PLC0415

    native = buffer_export._native
    failure = RuntimeError("import cleanup failed")
    setattr(failure, "_buffer_mapping_handle", 9)
    monkeypatch.setattr(native, "_buffer_import_vmm", Mock(side_effect=failure if partial else None, return_value=9))
    monkeypatch.setattr(native, "_buffer_close_vmm", Mock(side_effect=[RuntimeError("unmap failed"), None]))
    with fake_chip_l3(monkeypatch) as worker:
        memory = worker.device_memory(worker_id=0)
        buf = memory.malloc(512, exportable=True)
        pending = []
        if partial:
            with pytest.raises(buffer_export.BufferImportError):
                _import_buffer(worker, buf, pending)
        else:
            _import_buffer(worker, buf, pending)
        with pytest.raises(RuntimeError, match="unmap failed"):
            _retire_imports(worker, pending)
        assert len(pending) == 1
        with pytest.raises(RuntimeError, match="external"):
            memory.free(buf)
        _retire_imports(worker, pending)
        assert not pending
        memory.free(buf)


@pytest.mark.parametrize(("fabric", "same_host"), [(True, True), (True, False), (False, True), (False, False)])
def test_direct_mpi_shared_buffer_protocol(monkeypatch, shareable_storage, fabric, same_host):
    """Exercise wire encoding between the Direct MPI controller and L2 command loop."""
    handle = bytes(range(126)) + bytes(2)
    allocated = []

    def allocate(chip, size, require_fabric=False):
        if require_fabric and not fabric:
            raise RuntimeError("Fabric required")
        allocated.append(size)
        return SimpleNamespace(
            device_addr=chip.malloc(size),
            mapping_bytes=4096,
            shareable_handle=0 if fabric else 123,
            superpod_id=0 if fabric else -1,
            fabric_handle=handle if fabric else bytes(128),
        )

    monkeypatch.setattr(_FakeChipImpl, "_malloc_shareable", allocate)
    manifest = {"session_id": 1, "worker_id": 0, "mpi_worker_path": "L3/L2[0]", "local_mpi_chip": same_host}
    topology = _device_topology(WorkerSpec(2, device_id=0, host=None if same_host else "192.0.2.1"))
    requests: Queue[bytes] = Queue()
    replies: Queue[bytes] = Queue()
    channel = Mock(
        receive_frame=lambda: decode_frame(requests.get(timeout=10)),
        send_frame=lambda header, payload: replies.put(encode_frame(header, payload)),
    )
    sequence = 0

    def control(worker_id, command, payload):
        nonlocal sequence
        sequence += 1
        header = FrameHeader(FrameType.CONTROL, 1, worker_id, sequence)
        requests.put(encode_frame(header, struct.pack("<III", command, 1, len(payload)) + payload))
        reply = decode_frame(replies.get(timeout=10))
        assert reply.header.sequence == sequence and reply.header.frame_type == FrameType.CONTROL_REPLY
        if struct.unpack_from("<i", reply.payload, 16)[0]:
            raise RuntimeError(reply.payload)
        return reply.payload[28:]

    with (
        fake_chip_l3(monkeypatch) as controller,
        Worker(WorkerSpec(2, device_id=0), platform="a2a3sim", runtime="tensormap_and_ringbuffer") as owner,
        ThreadPoolExecutor(1) as pool,
    ):
        owner.init()
        future = pool.submit(remote_l3_session._run_command_loop, channel, manifest, owner)
        assert decode_frame(replies.get(timeout=10)).header.frame_type == FrameType.HELLO
        try:
            with monkeypatch.context() as patch:
                patch.setattr(controller, "_mpi_direct_worker_ids", [0])
                patch.setattr(
                    controller,
                    "_mpi_direct_session",
                    SimpleNamespace(parent_rank=0, topology=topology, job_failed=None),
                )
                patch.setattr(controller, "_mpi_device_control", control)
                memory = controller.device_memory(worker_id=0)
                if same_host and fabric:
                    with pytest.raises(RuntimeError, match="36 is not a valid"):
                        control(0, 36, struct.pack("<Q", 512))
                    with monkeypatch.context() as peer:
                        peer.setattr(remote_l3_protocol, "ControlName", IntEnum("OldControl", {"ALLOC_SHARED": 36}))
                        with pytest.raises(RuntimeError, match="50 is not a valid"):
                            control(0, ControlName.ALLOC_SHARED_L2_DEVICE_BUFFER, struct.pack("<Q", 512))
                    assert not allocated and not owner._vmm_buffers
                if not same_host and not fabric:
                    with pytest.raises(RuntimeError, match="Fabric required"):
                        memory.malloc(512, exportable=True)
                    assert not allocated and not owner._vmm_buffers and sequence == 1
                    return
                buf = memory.malloc(512, exportable=True)
                first = controller.export_buffer(buf)
                second = controller.export_buffer(buf)
                assert first.token != second.token
                assert first.logical_bytes == 512 and first.mapping_bytes == 4096
                assert first.fabric_handle == (handle if fabric else b"")
                assert first.handle_type == ("fabric" if fabric else "ipc")
                controller.release_export(first)
                with pytest.raises(ValueError, match="matching live"):
                    controller.release_export(first)
                with pytest.raises(RuntimeError, match="external"):
                    memory.free(buf)
                controller.release_export(second)
                memory.free(buf)
                memory.free(memory.malloc(512, exportable=True))
                assert not owner._vmm_buffers
        finally:
            requests.put(encode_frame(FrameHeader(FrameType.SHUTDOWN, 1, 0, sequence + 1), b""))
            future.result(timeout=10)
