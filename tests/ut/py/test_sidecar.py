# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU loopback for the sidecar binding and owner lifetime."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from _task_interface import _SidecarCpuDevice
from simpler.buffer import create_host_shared_buffer
from simpler.sidecar import SidecarResult as R
from simpler.sidecar import sidecar_open

CAPACITY = 263
ROUNDS = 10_000
WAIT_NS = 2_000_000_000
ERROR_PERIOD = 17


class _CpuWorker:
    level = 2
    _config = {"platform": "a5"}

    def __init__(self):
        self.buffer = None
        self.generation = 0

    def _create_sidecar_buffer(self, nbytes):
        assert self.buffer is None
        self.generation += 1
        self.buffer = create_host_shared_buffer(nbytes, b"sidecar!", self.generation, "2")
        return self.buffer

    def _release_sidecar_buffer(self, buffer):
        assert self.buffer is buffer
        buffer.close()
        self.buffer = None

    def submit(self, run_producer, args, config):
        assert args.tensor_count() == 1
        return _Run(lambda: run_producer(_SidecarCpuDevice(self.buffer.base)))


class _Run:
    def __init__(self, run_producer):
        self.wait = run_producer


def _payload(sequence):
    return sequence.to_bytes(4, "little") * 63 + b"\x00\xff"


def _loopback(host):
    for sequence in range(1, ROUNDS + 1):
        result, (ticket, opcode, payload) = host.sidecar_take(WAIT_NS)
        assert result == R.READY
        assert (ticket.epoch, ticket.sequence) == (host.epoch, sequence)
        assert opcode == sequence
        assert payload == _payload(sequence)
        status = -17 if sequence % ERROR_PERIOD == 0 else 0
        assert host.sidecar_reply(ticket, status, payload[::-1]) == R.READY
    assert host.sidecar_take(WAIT_NS)[0] == R.CANCELLED


def _stress_producer(device):
    assert device.sidecar_open() == R.READY
    for sequence in range(1, ROUNDS + 1, 2):
        tickets = []
        for seq in (sequence, sequence + 1):
            result, ticket = device.sidecar_submit(seq, _payload(seq))
            assert result == R.READY
            tickets.append(ticket)
        assert device.sidecar_submit(0, b"")[0] == R.BUSY
        for ticket in tickets:
            result, status, reply = device.sidecar_wait(ticket, CAPACITY, WAIT_NS)
            failed = ticket.sequence % ERROR_PERIOD == 0
            expected = (R.FAILED, -17) if failed else (R.READY, 0)
            assert (result, status) == expected
            assert reply == _payload(ticket.sequence)[::-1]
            assert device.sidecar_consume(ticket) == R.READY


def test_sidecar_cpu_roundtrips():
    worker = _CpuWorker()
    with sidecar_open(worker, CAPACITY, CAPACITY) as ring:
        ring.run(_stress_producer, _loopback)
    assert worker.buffer is None


def test_sidecar_close_waits_for_device_and_service():
    worker = _CpuWorker()
    service_entered, retire_service, producer_cancelled, retire_producer = (Event() for _ in range(4))

    def service(ring):
        assert ring.sidecar_take(WAIT_NS)[0] == R.READY
        service_entered.set()
        assert retire_service.wait(5)

    def producer(device):
        assert device.sidecar_open() == R.READY
        result, ticket = device.sidecar_submit(1, b"")
        assert result == R.READY
        assert device.sidecar_wait(ticket, 0, WAIT_NS)[0] == R.CANCELLED
        producer_cancelled.set()
        assert retire_producer.wait(5)

    ring = sidecar_open(worker, 0, 0)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(ring.run, producer, service)
        try:
            assert service_entered.wait(2)
            with pytest.raises(TimeoutError, match="producer"):
                ring.sidecar_close(timeout=0)
            assert producer_cancelled.wait(2)
            assert worker.buffer is not None
            retire_producer.set()
            with pytest.raises(TimeoutError, match="service"):
                ring.sidecar_close(timeout=0.1)
            assert worker.buffer is not None
        finally:
            retire_service.set()
            retire_producer.set()
        future.result(timeout=2)
    ring.sidecar_close()
    ring.sidecar_close()
    assert worker.buffer is None


def test_sidecar_timeout_and_epoch_isolation():
    worker = _CpuWorker()
    tickets = []

    def withholding_service(ring):
        result, request = ring.sidecar_take(WAIT_NS)
        assert result == R.READY
        ticket, _, _ = request
        tickets.append(ticket)
        assert ring.sidecar_take(WAIT_NS)[0] == R.CANCELLED
        assert ring.sidecar_reply(ticket, 0) == R.CANCELLED

    def producer(device):
        assert device.sidecar_open() == R.READY
        result, ticket = device.sidecar_submit(1, b"")
        assert result == R.READY
        assert device.sidecar_wait(ticket, 0, 50_000_000)[0] == R.TIMEOUT

    with sidecar_open(worker, 0, 0) as ring:
        ring.run(producer, withholding_service)

    def consume(device):
        assert device.sidecar_open() == R.READY
        result, ticket = device.sidecar_submit(1, b"")
        assert result == R.READY
        assert device.sidecar_wait(tickets[0], 0, 0)[0] == R.INVALID
        assert device.sidecar_wait(ticket, 0, WAIT_NS)[0] == R.READY
        assert device.sidecar_consume(ticket) == R.READY

    def reply(fresh):
        result, (ticket, _, _) = fresh.sidecar_take(WAIT_NS)
        assert result == R.READY
        assert fresh.sidecar_reply(tickets[0], 0) == R.INVALID
        assert fresh.sidecar_reply(ticket, 0) == R.READY
        assert fresh.sidecar_take(WAIT_NS)[0] == R.CANCELLED

    with sidecar_open(worker, 0, 0) as ring:
        assert ring.epoch != tickets[0].epoch
        ring.run(consume, reply)
