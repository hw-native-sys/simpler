# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A5 loopback using live mapped Host DDR and a single AIV producer."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from simpler.sidecar import SidecarResult, sidecar_open
from simpler.task_interface import ArgDirection, DataType, TensorArgType
from simpler.worker import Worker

from simpler_setup.scene_test import compile_chip_callable_spec

RUNTIME = "tensormap_and_ringbuffer"
ROOT = Path(__file__).resolve().parent / "kernels"
SPEC = {
    "orchestration": {
        "source": str(ROOT / "orchestration/sidecar.cpp"),
        "function_name": "sidecar_test",
        "signature": [ArgDirection.INOUT, ArgDirection.OUT],
    },
    "incores": [
        {
            "func_id": 0,
            "source": str(ROOT / "aiv/sidecar.cpp"),
            "core_type": "aiv",
            "signature": [ArgDirection.INOUT, ArgDirection.OUT],
        },
    ],
}
ROUNDS = 10_000
CAPACITY = 263
OPCODE_BASE = 0xA5120000
ERROR_PERIOD = 19
COUNTER_HZ = 1_000_000_000
TAKE_TIMEOUT_NS = 100_000_000
LOOP, TIMEOUT, CANCEL, EARLY_EXIT = range(4)


def _compile(*, cache_only):
    return compile_chip_callable_spec(SPEC, "a5", RUNTIME, ("async_sidecar", "a5", RUNTIME), cache_only=cache_only)


def _serve(ring, *, mode, tickets):
    while True:
        result, request = ring.sidecar_take(TAKE_TIMEOUT_NS)
        if result == SidecarResult.CANCELLED:
            return
        if result == SidecarResult.TIMEOUT:
            continue
        assert result == SidecarResult.READY
        ticket, opcode, data = request
        assert (ticket.epoch, ticket.sequence) == (ring.epoch, len(tickets) + 1)
        tickets.append(ticket)
        assert opcode == OPCODE_BASE | ticket.sequence
        expected = bytes(
            (37 * ticket.sequence + 11 * i + (i >> 3)) & 0xFF for i in range(CAPACITY - ticket.sequence % 149)
        )
        assert data == expected, (
            f"request payload mismatch at sequence {ticket.sequence} bytes {len(data)}: "
            f"got {data.hex()}, expected {expected.hex()}"
        )
        if mode == CANCEL:
            if len(tickets) == 2:
                ring.sidecar_cancel()
                return
            continue
        if mode == TIMEOUT:
            continue
        reply = bytes(value ^ 0xC7 for value in reversed(expected))
        status = -73 if ticket.sequence % ERROR_PERIOD == 0 else 0
        result = ring.sidecar_reply(ticket, status, reply)
        if mode == EARLY_EXIT and result == SidecarResult.CANCELLED:
            return
        assert result == SidecarResult.READY


def _exercise(worker, entry, output, mode, previous=None):
    rounds = ROUNDS if mode == LOOP else 2
    tickets = []

    def prepare(args):
        args.add_tensor(output.tensor((16,), DataType.UINT64), TensorArgType.OUTPUT_EXISTING)
        args.add_scalar(rounds)
        args.add_scalar(mode)

    with sidecar_open(worker, CAPACITY, CAPACITY) as ring:
        if previous is None:
            with pytest.raises(BufferError, match="sidecars must close"):
                worker.close()
        else:
            assert ring.epoch != previous.epoch
            assert not ring.sidecar_consumed(previous)
        ring.run(entry, partial(_serve, mode=mode, tickets=tickets), prepare=prepare)
        diagnostics = np.empty(16, dtype=np.uint64)
        worker.copy_from(diagnostics, output)
        stage, sequence, detail, ticks, round_ticks = map(int, diagnostics[:5])
        assert stage == 0, f"AIV assertion stage={stage} sequence={sequence} detail={detail}"
        assert tickets
        if mode == LOOP:
            assert sequence == rounds == len(tickets)
            assert all(ring.sidecar_consumed(ticket) for ticket in tickets[-2:])
            assert round_ticks >= ticks > 0
            avg_us = ticks / COUNTER_HZ * 1e6 / rounds
            rtt_us = round_ticks / COUNTER_HZ * 1e6 / rounds
            print(f"Loopback {rounds} rounds, {avg_us:.3f} us/round, mean request-to-ack {rtt_us:.3f} us")
            print(f"AIV ticks: elapsed={ticks}, sum of request-to-ack={round_ticks}")
        else:
            assert sequence == 1
            assert not any(ring.sidecar_consumed(ticket) for ticket in tickets)
            print(f"Mode {mode}: device result {detail}, retired with {len(tickets)} requests and no consume ack")
        return tickets[-1]


@pytest.mark.requires_hardware
@pytest.mark.platforms(["a5"])
@pytest.mark.manual
def test_async_sidecar_onboard(request):
    device = int(request.config.getoption("--device"))
    _run(device)


def _run(device):
    chip = _compile(cache_only=True)
    worker = Worker(level=2, platform="a5", runtime=RUNTIME, device_id=device)
    worker.init()
    try:
        entry = worker.register(chip)
        output = worker.device_memory().malloc(128)
        previous = None
        for mode in (TIMEOUT, CANCEL, EARLY_EXIT, LOOP):
            previous = _exercise(worker, entry, output, mode, previous)
    finally:
        worker.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--compile", action="store_true")
    stage.add_argument("--device", type=int)
    options = parser.parse_args()
    if options.compile:
        _compile(cache_only=False)
    else:
        _run(options.device)
