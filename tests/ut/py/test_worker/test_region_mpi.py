# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise the Direct MPI Region wire format, ownership and progress without a card."""

import ctypes
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import pytest
from _task_interface import _MpiDirectTransportHub
from simpler import mpi_direct_runtime as runtime
from simpler.comm_provider import RegionAllocationError
from simpler.comm_region import NotifyOp, RegionPartSpan, WaitCmp
from simpler.mpi_direct_topology import MpiDirectExecutorSpec
from simpler.region_mpi import Operation, RegionClient, RegionService, publish_host_buffer
from simpler.remote_l3_limits import MAX_FRAME_BYTES
from simpler.remote_l3_protocol import MAX_INLINE_PAYLOAD_BYTES, FrameHeader, FrameType, decode_frame, encode_frame
from simpler.remote_region import _DirectRegion
from simpler.worker import Worker


class _Loop:
    def __init__(self, source, destination):
        exports = {}
        publish_host_buffer(exports, "source", source, writable=False)
        publish_host_buffer(exports, "destination", destination, writable=True)
        spec = SimpleNamespace(platform="a2a3sim", device_ids=[0])
        self.service = RegionService(spec, exports)
        self.active = False
        self.frames = []
        self.session = SimpleNamespace(hub=self, topology=SimpleNamespace(session_timeout_s=1))

    def region_exchange(self, worker_id, message, timeout):
        assert worker_id == 3 and timeout > 0
        self.frames.append(message)
        return self.service.handle(len(self.frames), message, active=self.active)

    def client(self, transaction=1, payload=64):
        layout = SimpleNamespace(payload_bytes=payload, counter_bytes=8)
        return RegionClient(self.session, 3, (b"abcdefgh", transaction), layout)


@pytest.fixture
def link():
    return _Loop(b"host", bytearray(4))


def test_borrowed_storage_moves_only_descriptors():
    size = MAX_INLINE_PAYLOAD_BYTES + 11
    source = bytearray(b"q" * size)
    output = bytearray(size)
    link = _Loop(source, output)
    client = link.client(payload=size + 1)
    client.open()
    src = client.host_buffer("source")
    dst = client.host_buffer("destination")
    source[-1] = 123
    link.active = True
    client.transfer(src, 1, None, to_device=True)
    client.transfer(dst, 1, None, to_device=False)
    assert output == source
    assert [Operation(frame[0]) for frame in link.frames[-2:]] == [Operation.UPLOAD, Operation.DOWNLOAD]
    assert [len(frame) for frame in link.frames[-2:]] == [57, 57]
    with pytest.raises(RuntimeError, match="during an L2 task"):
        client.close()
    link.active = False
    client.close()
    assert not link.service.owners


def test_remote_owner_rechecks_permissions_and_generation(link):
    client = link.client()
    client.open()
    src = client.host_buffer("source")
    with pytest.raises(RuntimeError, match="unknown Region Host buffer"):
        client.host_buffer("unknown")
    with pytest.raises(ValueError, match="published for output"):
        client.transfer(src, 0, 4, to_device=False)
    with pytest.raises(RuntimeError, match="published for output"):
        client.transfer(replace(src, writable=True), 0, 4, to_device=False)
    with pytest.raises(RuntimeError, match="exceeds"):
        client.transfer(replace(src, nbytes=5), 0, 5, to_device=True)
    with pytest.raises(RuntimeError, match="stale"):
        client.transfer(replace(src, generation=2), 0, 4, to_device=True)
    client.transfer(src, 0, None, to_device=True)
    result = bytearray(4)
    client.read_bytes(RegionPartSpan(0, 4), 0, ctypes.addressof(ctypes.c_char.from_buffer(result)), 4)
    assert result == b"host"
    client.close()
    with pytest.raises(RuntimeError, match="closed"):
        client.host_buffer("source")
    with pytest.raises(RuntimeError, match="stale"):
        client.open()
    new = link.client(2)
    new.open()
    with pytest.raises(ValueError, match="another Region"):
        new.transfer(src, 0, 4, to_device=True)
    new.close()


def test_inline_is_bounded_and_segmented(link):
    size = MAX_INLINE_PAYLOAD_BYTES + 1
    client = link.client(payload=size + 3)
    client.open()
    span = RegionPartSpan(1, size + 2)
    source = ctypes.create_string_buffer(b"x" * (size - 1) + b"y")
    result = ctypes.create_string_buffer(size)
    client.write_bytes(span, 2, ctypes.addressof(source), size)
    client.read_bytes(span, 2, ctypes.addressof(result), size)
    assert result.raw == source.raw[:size]
    assert [Operation(frame[0]) for frame in link.frames[1:]] == [Operation.WRITE] * 2 + [Operation.READ] * 2
    client.close()


def test_wait_timeout_is_retryable_and_drain_only_accepts_close(link):
    client = link.client()
    client.open()
    counter = client.counter(4)
    with pytest.raises(TimeoutError, match="observed=0"):
        counter.wait(1, WaitCmp.EQ, 1e-6)
    for invalid in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            counter.wait(1, WaitCmp.EQ, invalid)
    counter.notify(-1, NotifyOp.Set)
    counter.notify(3, NotifyOp.Add)
    assert counter.wait(2, WaitCmp.EQ, 1) == 2
    link.service.draining = True
    with pytest.raises(RuntimeError, match="draining"):
        counter.notify(3, NotifyOp.Set)
    client.close()


def test_reject_malformed_or_replayed_frames(link):
    assert link.service.handle(1, b"x", active=False)[0] != 0
    with pytest.raises(RuntimeError, match="out-of-order"):
        link.service.handle(1, b"x", active=False)


def _spec():
    return MpiDirectExecutorSpec.from_dict(
        {"rank": 1, "worker_id": 3, "host": "host-b", "platform": "a2a3sim", "device_ids": [0], "level": 2}
    )


def test_publish_and_release_pin():
    worker = Worker(level=2, device_id=0, platform="a2a3sim", runtime="tensormap_and_ringbuffer")
    storage = bytearray(32)
    worker.register_region_host_buffer("input", storage)
    with pytest.raises(BufferError):
        storage.extend(b"x")
    with pytest.raises(ValueError, match="duplicate"):
        worker.register_region_host_buffer("input", storage)
    for bad in ("", "\0", "too-long" * 17):
        with pytest.raises(ValueError):
            worker.register_region_host_buffer(bad, storage)
    for bad in (b"x", bytearray(), memoryview(storage)[::2]):
        with pytest.raises(ValueError):
            worker.register_region_host_buffer("output", bad, writable=True)
    del bad
    channel = runtime._ExecutorChannel(None, None, _spec(), 7, 1.0)
    channel.start_regions(worker)
    with pytest.raises(RuntimeError, match="before entering"):
        worker.register_region_host_buffer("late", storage)
    assert channel.finish_regions(worker, [])
    storage.extend(b"x")


def _hub():
    hub = _MpiDirectTransportHub(MAX_FRAME_BYTES)
    hub.register_route(3, 1, 7, "test")
    return hub


@pytest.mark.parametrize("bad_sequence", [False, True])
def test_native_exchange_while_task_runs(monkeypatch, bad_sequence):
    hub = _hub()
    spec = _spec()
    channel = runtime._ExecutorChannel(None, None, spec, 7, 1.0)
    channel.start_regions(SimpleNamespace(_region_host_exports={}))
    sent = []
    monkeypatch.setattr(channel, "_send", lambda data, tag: sent.append((data, tag)))
    with ThreadPoolExecutor(max_workers=1) as thread:
        request = thread.submit(hub.region_exchange, 3, b"short", 3.0)
        ticket, rank, tag, frame = hub.poll_outbound(2.0)
        assert rank == 1 and tag.value == runtime.COMMAND_REQUEST_TAG
        hub.complete_outbound(ticket)
        assert decode_frame(frame).header.frame_type is FrameType.REGION_REQUEST
        status = SimpleNamespace(Get_tag=lambda: tag.value)
        monkeypatch.setattr(runtime, "_receive_frame", lambda *_: (status, frame))
        assert not channel._peer_cancel_requested(1)
        data, reply_tag = sent.pop()
        reply = decode_frame(data)
        assert reply.header.frame_type is FrameType.REGION_REPLY
        assert reply_tag == runtime.COMMAND_REPLY_TAG
        if bad_sequence:
            bad = encode_frame(replace(reply.header, sequence=2), reply.payload)
            with pytest.raises(RuntimeError, match="unexpected MPI Region reply"):
                hub.deliver(1, reply_tag, bad)
            with pytest.raises(RuntimeError, match="unexpected MPI Region reply"):
                request.result()
            return
        task = FrameHeader(FrameType.COMPLETION, 7, 3, 1)
        hub.deliver(1, reply_tag, encode_frame(task, b"task"))
        hub.deliver(1, reply_tag, data)
        assert request.result() == reply.payload
        assert not hub.terminal


def test_unconfirmed_exchange_fails_closed():
    hub = _hub()
    with pytest.raises(RuntimeError, match="timed out"):
        hub.region_exchange(3, b"request", 0.001)
    assert hub.terminal


def test_lost_open_ack_preserves_cleanup_debt(link, monkeypatch):
    def lose_reply(worker_id, message, timeout):
        assert link.service.handle(1, message, active=False)[0] == 0
        raise RuntimeError("reply lost")

    monkeypatch.setattr(link, "region_exchange", lose_reply)
    instance = SimpleNamespace(
        _worker=SimpleNamespace(_mpi_direct_session=link.session),
        worker_id=3,
        _allocation_identity=(b"abcdefgh", 1),
        layout=SimpleNamespace(payload_bytes=16, counter_bytes=8),
    )
    with pytest.raises(RegionAllocationError, match="unconfirmed") as caught:
        _DirectRegion.open(cast(_DirectRegion, instance), None)
    assert caught.value.cleanup_debt_remaining
    assert caught.value.provisional_resource_id == 1
    link.service.owners.pop(instance._allocation_identity).close()


def test_idle_receive_blocks_lifetime_changes_until_staged_successor_retires(link):
    client = link.client()
    client.open()
    staged = {2: object()}
    link.service.staged_tokens = staged.keys()
    with pytest.raises(RuntimeError, match="during an L2 task"):
        client.close()
    assert len(link.service.owners) == 1
    staged.clear()
    client.close()
    assert not link.service.owners


def test_refuse_close_after_unconfirmed_retirement(link):
    client = link.client()
    client.open()
    link.service.draining = True
    link.service.release_blocked = True
    with pytest.raises(RuntimeError, match="confirmed staging drain"):
        client.close()
    assert len(link.service.owners) == 1
    link.service.release_blocked = False
    client.close()
    assert not link.service.owners


def test_confirmed_close_failure_keeps_release_edge(link, monkeypatch):
    client = link.client()
    client.open()
    owner = next(iter(link.service.owners.values()))
    receipt = SimpleNamespace(failed=False, committed=False)
    instance = cast(
        _DirectRegion,
        SimpleNamespace(_client=client, _delegated_release_edge=True, _release_receipt=receipt),
    )

    def reject():
        raise RuntimeError("cleanup pending")

    with monkeypatch.context() as patch:
        patch.setattr(owner, "close", reject)
        error = _DirectRegion._release_provider_resource(instance)
        assert isinstance(error, RuntimeError)
        assert not receipt.failed and not receipt.committed
        assert link.service.owners
    assert _DirectRegion._release_provider_resource(instance) is None
    assert not link.service.owners
    assert receipt.committed and not receipt.failed
