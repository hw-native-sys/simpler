# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native L3 and L2 command loop with in-process forwarding in place of a launcher."""

import socket
import struct
import threading
from contextlib import contextmanager
from typing import cast
from unittest.mock import patch

import pytest
from simpler import region_native
from simpler.comm_region import NotifyOp, WaitCmp
from simpler.mpi_direct_protocol import MpiDirectTag
from simpler.mpi_direct_runtime import _make_hub
from simpler.mpi_direct_topology import MpiDirectTopology
from simpler.region_route import RegionRoute
from simpler.region_transport import RegionStream
from simpler.remote_l3_protocol import ControlName, FrameType, decode_frame
from simpler.remote_l3_session import _run_command_loop
from simpler.remote_region import DirectRegionStore
from simpler.worker import Worker


@pytest.fixture
def _isolate_host_devices(monkeypatch):
    """Unit tests supply their own NICs, independent of the runner hardware."""
    monkeypatch.setattr(region_native, "_devices", lambda: [])


class _Rank:
    def __init__(self, hub, spec):
        self.hub = hub
        self.spec = spec
        self.pending = b""
        self.error = None
        self.thread = threading.Thread(target=self.run, daemon=True)

    def sendall(self, frame):
        kind = decode_frame(frame).header.frame_type
        tag = MpiDirectTag.LIFECYCLE if kind is FrameType.HELLO else MpiDirectTag.COMMAND_REPLY
        self.hub.deliver(self.spec.rank, int(tag), frame)

    def recv(self, count):
        if not self.pending:
            item = self.hub.poll_outbound(20.0)
            if item is None:
                raise RuntimeError("no L3 command received")
            ticket, rank, _, self.pending = item
            assert rank == self.spec.rank
            self.hub.complete_outbound(ticket)
        result, self.pending = self.pending[:count], self.pending[count:]
        return result

    def run(self):
        try:
            child = Worker(level=2, device_id=0, platform="a2a3sim", runtime="tensormap_and_ringbuffer")
            # Both test ranks share a Host. Match the Direct MPI executor's FD handshake on Linux.
            manifest = dict(
                self.spec.to_dict(),
                remote_worker_level=2,
                session_id=1,
                mpi_worker_path="L3/L2[0]",
                mpi_local_stage=True,
                local_mpi_chip=True,
                staging_grant=1,
            )
            try:
                child.init()
                _run_command_loop(cast(socket.socket, self), manifest, child, poll_staging=True)
            finally:
                child.close()
        except BaseException as exc:
            self.error = exc
            self.hub.fail(str(exc))


@contextmanager
def _direct_worker(platform="a2a3sim", route=None):
    topology = MpiDirectTopology.from_dict(
        {
            "controller_level": 3,
            "controller_host": "127.0.0.1",
            "controller_platform": platform,
            "executor_ranks": [
                {"rank": 1, "worker_id": 0, "host": "127.0.0.1", "level": 2, "platform": platform, "device_ids": [0]}
            ],
        }
    )
    with patch("simpler.remote_l3_limits._available_host_bytes", return_value=1 << 30):
        hub = _make_hub(topology, 0, 1)
    rank = _Rank(hub, topology.executors[0])
    worker = Worker(
        level=3,
        region_routes={0: route} if route else None,
        num_sub_workers=0,
        platform="a2a3sim",
        runtime="tensormap_and_ringbuffer",
    )
    worker._configure_mpi_direct(topology, 1, hub, start_progress=rank.thread.start)
    try:
        worker.init()
        yield worker
    finally:
        worker.close()
        if rank.thread.ident is not None:
            rank.thread.join(5)
            assert not rank.thread.is_alive()
            if rank.error is not None:
                raise rank.error


@pytest.mark.usefixtures("_isolate_host_devices")
def test_direct_region_multiround():
    regions = []

    def orch(o, _args, _cfg):
        payload = bytes(range(256)) * 4097
        region = o.create_worker_chip_region(worker_id=0, payload_bytes=len(payload) + 1, counter_bytes=128)
        regions.append(region)
        assert region.payload_transport == "tcp"
        assert len(region.descriptor_scalars()) == 6
        counter = region.counter(64)
        with pytest.raises(TimeoutError, match="observed=0"):
            counter.wait(1, WaitCmp.GE, 0.002)
        for seq in range(1, 4):
            region.payload_write(1, payload)
            counter.notify(1, NotifyOp.Add)
            assert counter.test(seq, WaitCmp.EQ).matched
            assert counter.wait(seq, WaitCmp.GE, 1) == seq
            output = bytearray(len(payload))
            region.payload_read(1, output)
            assert output == payload
        region.free()
        with pytest.raises(RuntimeError, match="released"):
            region.counter(0)

    with _direct_worker() as worker:
        for _ in range(2):
            worker.run(orch, args=None)
            assert regions[-1].expired
        assert regions[0].region_id != regions[1].region_id


@pytest.mark.usefixtures("_isolate_host_devices")
def test_direct_queue_and_transport_admission():
    def orch(o, _args, _cfg):
        for invalid in ["mpi", "hixl", "rdma"]:
            with pytest.raises(ValueError):
                o.create_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128, remote_payload=invalid)
        q = o.create_worker_chip_queue(
            worker_id=0, depth=2, input_arena_bytes=128, output_arena_bytes=128, remote_payload="tcp"
        )
        assert len(q.chip_task_arg_scalars()) == 10
        assert q.region.payload_transport == "tcp"
        assert q.input.try_enqueue(b"a", 1)
        assert q.input.try_enqueue(b"b", 1)
        assert not q.input.try_enqueue(b"c", 1)
        q.free()

    with _direct_worker() as worker:
        worker.run(orch, args=None)


@pytest.mark.usefixtures("_isolate_host_devices")
def test_stream_failure_poison_does_not_affect_another_region():
    def orch(o, _args, _cfg):
        first, second = [o.create_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=64) for _ in range(2)]
        first.counter(0).notify(9)
        assert second.counter(0).test(0, WaitCmp.EQ).matched
        first._instance._paths["auto"].close()
        with pytest.raises(RuntimeError, match="outcome unknown"):
            first.counter(0).notify(1, NotifyOp.Add)
        with pytest.raises(RuntimeError, match="poisoned"):
            first.payload_write(0, b"data")
        second.counter(0).notify(4)
        assert second.counter(0).wait(4, WaitCmp.EQ, 1) == 4

    with _direct_worker() as worker:
        worker.run(orch, args=None)


def test_region_rejects_stale_control_and_wrong_peer():
    store = DirectRegionStore(
        {"platform": "a2a3sim", "device_ids": [0], "host": "127.0.0.1", "mpi_worker_path": "L3/L2[0]"}
    )
    identity = struct.pack("!8sQ", b"abcdefgh", 1)
    command = identity + struct.pack("!QQ", 64, 64) + b"{}"
    reply = store.control(ControlName.OPEN_L2_REGION, 1, command)
    port, key, size = struct.unpack_from("!H32sH", reply, 16)
    try:
        with pytest.raises(ValueError, match="stale"):
            store.control(ControlName.OPEN_L2_REGION, 1, command)
        with pytest.raises(ValueError, match="session"):
            store.control(ControlName.CLOSE_L2_REGION, 1, b"badnonce" + identity[8:])
        with pytest.raises(RuntimeError, match="authentication"):
            RegionStream("127.0.0.1", port, bytes(x ^ 1 for x in key), 64, "auto", RegionRoute(), reply[-size:])
    finally:
        store.control(ControlName.CLOSE_L2_REGION, 1, identity)
    assert not store
    with pytest.raises(ValueError, match="unknown"):
        store.control(ControlName.CLOSE_L2_REGION, 1, identity)


@pytest.mark.parametrize("mode", ["hixl", "mpi", "verbs", "pto_urma", ""])
def test_invalid_route(mode):
    with pytest.raises(ValueError, match="auto, tcp or urma"):
        RegionRoute(counter=mode)


@pytest.mark.usefixtures("_isolate_host_devices")
def test_auto_without_devices_and_forced_rollback():
    def orch(o, _args, _cfg):
        create = o.create_worker_chip_region
        with pytest.raises(RuntimeError, match="forced urma"):
            create(worker_id=0, payload_bytes=64, counter_bytes=64, remote_counter="urma", remote_payload="tcp")
        r = create(worker_id=0, payload_bytes=64, counter_bytes=64)
        assert (r.payload_transport, r.counter_transport) == ("tcp", "tcp")
        r.counter(0).notify(1, NotifyOp.Add)
        assert r.counter(0).test(1, WaitCmp.EQ).matched
        r.free()

    with _direct_worker() as worker:
        worker.run(orch, args=None)


def test_forced_tcp_skips_discovery(monkeypatch):
    def unexpected():
        pytest.fail("TCP must not probe URMA")

    monkeypatch.setattr(region_native, "_devices", unexpected)

    def orch(o, _args, _cfg):
        r = o.create_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=64)
        assert (r.payload_transport, r.counter_transport) == ("tcp", "tcp")
        r.free()

    with _direct_worker(route=RegionRoute(payload="tcp", counter="tcp")) as worker:
        worker.run(orch, args=None)


def test_one_sided_probe_failure_releases_both_peers(monkeypatch):
    closed = []
    opened = []

    class Peer:
        def open(self, name, index):
            self.ordinal = len(opened)
            opened.append((name, index))
            return bytes(28)

        def probe(self, remote):
            assert remote == bytes(28)
            if self.ordinal == 0:
                raise RuntimeError("probe failed")

        def close(self):
            closed.append(self.ordinal)

    monkeypatch.setattr(region_native, "_devices", lambda: [("ub0", 0)])
    monkeypatch.setattr(region_native, "_NativePeer", Peer)

    def orch(o, _args, _cfg):
        region = o.create_worker_chip_region(worker_id=0, payload_bytes=8, counter_bytes=64)
        assert (region.payload_transport, region.counter_transport) == ("tcp", "tcp")
        region.counter(0).notify(1, NotifyOp.Add)
        assert region.counter(0).test(1, WaitCmp.EQ).matched
        region.free()

    with _direct_worker() as worker:
        worker.run(orch, args=None)
    assert sorted(closed) == [0, 1]


def test_active_ub_discovery(tmp_path):
    for name, state, eid in [("down", 1, "::2"), ("empty", 4, "::"), ("second", 4, "::3"), ("first", 4, "::1")]:
        device = tmp_path / name
        (device / "port0").mkdir(parents=True)
        (device / "eids").mkdir()
        (device / "port0/state").write_text(str(state), encoding="ascii")
        (device / "eids/eid0").write_text(eid, encoding="ascii")
    assert region_native._devices(tmp_path) == [("first", 0), ("second", 0)]
