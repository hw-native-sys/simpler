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
from threading import Event, current_thread
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
from _task_interface import _DeviceLeaseControlNotSent, _DeviceLeaseReleaseReady, _DeviceLeaseReplyPending
from simpler import remote_l3_protocol as wire
from simpler import remote_l3_session
from simpler.buffer_export import BufferExport, BufferExportError, DomainWindowMapping, _ExternalExportsActive
from simpler.comm_domain import CommDomainRef
from simpler.task_interface import CommDomainHandle, CommDomainMember
from simpler.worker import Worker, _Lifecycle, _MpiDirectSessionRuntime

from ._harness import ObservedCondition, _FakeChipImpl, fake_chip_l3


@pytest.fixture
def shareable_chip(monkeypatch):
    def allocate(chip, size):
        return SimpleNamespace(device_addr=chip.malloc(size), mapping_bytes=4096, shareable_handle=7)

    monkeypatch.setattr(_FakeChipImpl, "device_id", 0, raising=False)
    monkeypatch.setattr(_FakeChipImpl, "_malloc_shareable", allocate, raising=False)
    monkeypatch.setattr(_FakeChipImpl, "_vmm_borrow", lambda *args: None, raising=False)


@pytest.mark.parametrize("failure", ["retain-before", "retain-after", "release-before", "release-after"])
def test_export_lease_lifetime_and_recovery(monkeypatch, failure):
    operations = []

    def allocate(chip, size):
        base = chip.malloc(size)
        return SimpleNamespace(device_addr=base, mapping_bytes=4096, shareable_handle=base + 1)

    monkeypatch.setattr(_FakeChipImpl, "device_id", 0, raising=False)
    monkeypatch.setattr(_FakeChipImpl, "_malloc_shareable", allocate, raising=False)
    monkeypatch.setattr(_FakeChipImpl, "_vmm_borrow", lambda *args: None, raising=False)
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


def test_forwarded_retirement_pins_both_close_and_its_exact_identity(monkeypatch, shareable_chip):
    worker = Worker(level=4)
    worker._lifecycle = _Lifecycle.READY
    monkeypatch.setattr(
        Worker,
        "_mpi_direct_worker_specs",
        property(lambda _: tuple(SimpleNamespace(worker_id=index, role="worker") for index in (0, 1))),
    )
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
    with Worker(level=level) as worker:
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


@pytest.mark.parametrize("query_failure", [False, True])
def test_unknown_retain_recovery_resumes_the_release_payload(monkeypatch, shareable_chip, query_failure):
    with fake_chip_l3(monkeypatch) as owner:
        memory = owner.device_memory(worker_id=0)
        root = memory.malloc(128, exportable=True)
        exported = owner.export_buffer(root)
        owner._buffer_exports[exported.token].retain_confirmed = False
        operations = []

        def change(_buffer, _token, *, retain, **_kwargs):
            operations.append(retain)
            if retain:
                if query_failure and operations.count(True) == 1:
                    raise RuntimeError("temporary confirmation decode failure")
                raise _DeviceLeaseReleaseReady("matching unknown lease is available for retirement")
            if operations.count(False) == 1:
                raise _DeviceLeaseReplyPending("RELEASE applied but reply is late")

        monkeypatch.setattr(owner, "_change_export_lease", change)
        if query_failure:
            with pytest.raises(RuntimeError, match="temporary confirmation"):
                owner.release_export(exported)
            assert not owner._buffer_exports[exported.token].releasing
        with pytest.raises(_DeviceLeaseReplyPending):
            owner.release_export(exported)
        assert exported.token in owner._buffer_exports
        owner.release_export(exported)
        assert operations == ([True] if query_failure else []) + [True, False, False]
        memory.free(root)


@pytest.mark.parametrize("after_delete", [False, True])
def test_l3_wire_retirement_replays_after_interrupted_removal(monkeypatch, shareable_chip, after_delete):
    with fake_chip_l3(monkeypatch) as owner:
        owner._retired_forwarded_exports = {}
        memory = owner.device_memory(worker_id=0)
        root = memory.malloc(128, exportable=True)
        exported = owner.export_buffer(root)
        interrupted = False

        class Removal(dict):
            def __delitem__(self, key):
                nonlocal interrupted
                if not interrupted:
                    interrupted = True
                    if after_delete:
                        super().__delitem__(key)
                    raise KeyboardInterrupt()
                super().__delitem__(key)

        owner._buffer_exports = Removal(owner._buffer_exports)
        payload = exported.token.to_bytes(8, "little") + b"\0" + exported.descriptor
        acknowledgement = payload[:8] + b"\1" + payload[9:]
        frames = [
            wire.Frame(
                wire.FrameHeader(wire.FrameType.CONTROL, 1, 0, sequence),
                struct.pack("<III", wire.ControlName.RETIRE_L3_DEVICE_EXPORT, 1, len(data)) + data,
            )
            for sequence, data in enumerate(
                (
                    acknowledgement,
                    payload + b"wrong",
                    payload,
                    payload,
                    payload,
                    acknowledgement + b"wrong",
                    acknowledgement,
                    acknowledgement,
                    payload,
                ),
                1,
            )
        ]
        frames.append(wire.Frame(wire.FrameHeader(wire.FrameType.SHUTDOWN, 1, 0, 10), b""))
        requests, sent = iter(frames), []
        decoder, current, rejected = remote_l3_session.decode_control, 0, False

        def read(_conn):
            nonlocal current
            frame = next(requests)
            current = frame.header.sequence
            return frame

        def decode(data):
            nonlocal rejected
            if current == 4 and not rejected:
                rejected = True
                raise MemoryError("retry not admitted")
            return decoder(data)

        request, operations = owner._vmm_request, []

        def native(worker, operation, *args, **kwargs):
            operations.append(operation)
            return request(worker, operation, *args, **kwargs)

        monkeypatch.setattr(owner, "_vmm_request", native)
        monkeypatch.setattr(remote_l3_session, "read_frame", read)
        monkeypatch.setattr(remote_l3_session, "decode_control", decode)
        remote_l3_session._run_command_loop(
            Mock(sendall=lambda data: sent.append(wire.decode_frame(data))), {"session_id": 1, "worker_id": 0}, owner
        )
        replies = [
            struct.unpack_from("<QIIi", frame.payload)[3]
            for frame in sent
            if frame.header.frame_type is wire.FrameType.CONTROL_REPLY
        ]
        assert replies == [1, 1, 3, 4, 0, 1, 0, 0, 1] and operations == [2]
        assert not owner._retired_forwarded_exports
        assert not owner._buffer_exports
        memory.free(root)


def test_interrupted_export_reservation_cannot_remove_another_cards_lease(monkeypatch, shareable_chip):
    with fake_chip_l3(monkeypatch, device_ids=(0, 1)) as owner:
        memories = [owner.device_memory(worker_id=rank) for rank in (0, 1)]
        buffers = [memory.malloc(128, exportable=True) for memory in memories]
        token = owner._export_sequence + 1
        entered, proceed = Event(), Event()
        assign = Worker.__setattr__

        def interrupt(worker, name, value):
            if (
                worker is owner
                and name == "_export_sequence"
                and value == token
                and current_thread().name.startswith("faulty")
            ):
                raise KeyboardInterrupt()
            return assign(worker, name, value)

        class Gate(ObservedCondition):
            def __exit__(self, error_type, *rest):
                result = super().__exit__(error_type, *rest)
                if error_type is KeyboardInterrupt and not entered.is_set():
                    entered.set()
                    assert proceed.wait(5)
                return result

        with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1, thread_name_prefix="faulty") as executor:
            patch.setattr(Worker, "__setattr__", interrupt)
            patch.setattr(owner, "_hierarchical_start_cv", Gate(owner._hierarchical_start_cv))
            pending = executor.submit(owner.export_buffer, buffers[0])
            try:
                assert entered.wait(5)
                exported = owner.export_buffer(buffers[1])
                survivor = owner._buffer_exports[exported.token]
            finally:
                proceed.set()
            with pytest.raises(KeyboardInterrupt):
                pending.result()
        preserved = owner._buffer_exports.get(exported.token) is survivor and owner._export_sequence >= exported.token
        owner._buffer_exports[exported.token] = survivor
        owner.release_export(exported)
        for memory, buffer in zip(memories, buffers):
            memory.free(buffer)
        assert preserved
