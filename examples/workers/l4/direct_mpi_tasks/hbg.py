# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run a precompiled A5 host-built graph on a Direct MPI worker tree."""

import argparse
import ctypes
import os
import select
import socket
from contextlib import ExitStack
from pathlib import Path
from struct import Struct
from tempfile import TemporaryDirectory
from typing import Any

from simpler import Worker, WorkerSpec
from simpler.task_interface import (
    CallConfig,
    ChipCallable,
    DataType,
    TaskArgs,
    TaskCompletion,
    TensorArgType,
    TensorTransfer,
)

from examples.workers.l2.framework_kernel.value_arguments import _compile
from examples.workers.l4.direct_mpi_tasks.main import task_args, transfer

_RUNTIME = "host_build_graph"
_TILE = Struct("<4096f")
_MODULE = "examples.workers.l4.direct_mpi_tasks.hbg"


def _wait(receipt, timeout=25):
    if not receipt.wait(timeout):
        raise TimeoutError("task still pending")


def _transfer(args):
    transfer(args)
    args[0].buffer.cast("B")[:] = b"done"


def _check_signal(args):
    _check_host(args)
    if args.tensor_count() and bytes(args[0].buffer) != b"done":
        raise AssertionError("dependent Host task missed the producer's writeback")


def _check_host(args):
    address = socket.inet_ntoa(args.scalar(0).to_bytes(4, "big"))
    with socket.socket() as probe:
        probe.bind((address, 0))


def _compute(orch, args, config):
    """The header carries the expected host, local chip ID and target L3 ID."""
    _check_host(args)
    print(f"L3 target={args.scalar(2)} host={socket.gethostname()} pid={os.getpid()}", flush=True)
    chip = args.handle(0)
    frame = TaskArgs()
    for i in range(args.tensor_count()):
        frame.add_tensor(args.tensor(i), args.tag(i), transfer=args.transfer(i))
    for i in range(3, args.scalar_count()):
        frame.add_scalar(args.scalar(i))
    _direct(orch, chip, frame, config, args.scalar(1))


def _direct(orch, target, args, config, rank, timeout=25):
    done = TaskCompletion()
    orch.submit_next_level(target, args, config, worker=rank, completion=done)
    _wait(done, timeout)


def _host_args(address, token=None):
    args = TaskArgs()
    if token is not None:
        args.add_tensor(token, TensorArgType.INPUT)
    args.add_scalar(int.from_bytes(socket.inet_aton(address), "big"))
    return args


def _buffers(worker, stack, rank, resident):
    def host(size):
        buf = worker.create_buffer(size)
        stack.callback(worker.release_buffer, buf)
        return buf

    src, dst, control = host(_TILE.size), host(_TILE.size), host(4)
    if not resident:
        return src, dst, control, src, dst
    memory = worker.device_memory(worker_id=rank)
    x = memory.malloc(_TILE.size)
    stack.callback(memory.free, x)
    y = memory.malloc(_TILE.size)
    stack.callback(memory.free, y)
    return src, dst, control, x, y


def _frame(worker, buffers, value, control, header=()):
    args = TaskArgs()
    src, _, ctrl, x, y = buffers
    with src.host_view() as view:
        view[:] = _TILE.pack(*([value] * 4096))
    with ctrl.host_view() as view:
        view[:] = control.to_bytes(4, "little")
    if x is not src:
        worker.copy_to(x, src)
    args.add_tensor(x.tensor((64, 64), DataType.FLOAT32), TensorArgType.INPUT)
    args.add_tensor(y.tensor((64, 64), DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
    args.add_tensor(ctrl.tensor((1,), DataType.INT32), TensorArgType.INPUT, transfer=TensorTransfer.NONE)
    for item in header:
        args.add_scalar(item)
    for scalar in (ctypes.c_float(2), ctypes.c_int8(3), ctypes.c_uint64(1), ctypes.c_double(0)):
        args.add_scalar(scalar)
    return args


def _golden(worker, buffers, expected):
    _, dst, _, _, y = buffers
    if y is not dst:
        worker.copy_from(dst, y)
    with dst.host_view() as view:
        actual = _TILE.unpack(view)
    if actual != (expected,) * 4096:
        raise AssertionError(f"expected {expected}, got range {min(actual)}..{max(actual)}")


def _standalone(worker, chip, options, stack):
    ranks = list(range(len(options.devices)))
    buffers = [_buffers(worker, stack, rank, True) for rank in ranks]

    def dispatch(orch, _args, config):
        if turn % 2 and len(ranks) > 1:
            orch.submit_next_level_group(chip, frames, config, workers=ranks)
        else:
            for rank in ranks:
                _direct(orch, chip, frames[rank], config, rank)

    dispatch_entry = worker.register(dispatch, kind="orch")
    for turn in range(options.rounds):
        frames = [_frame(worker, buf, turn + i, i + 7) for i, buf in enumerate(buffers)]

        worker.run(dispatch_entry)
        for rank in ranks:
            _golden(worker, buffers[rank], 2 * (turn + rank) + rank + 11)
        print(f"round={turn} golden=ok", flush=True)


def _nested(worker, chip, options, stack, targets, placements, hosts):
    compute, blocked, check = targets
    transfers = worker.topology.subworkers
    buffers = [_buffers(worker, stack, rank, False) for _, rank in placements]
    signal = worker.create_buffer(4)
    stack.callback(worker.release_buffer, signal)
    token = signal.tensor((1,), DataType.INT32)
    directory = Path(stack.enter_context(TemporaryDirectory()))
    gate, entered = directory / "gate", directory / "entered"
    for path in (gate, entered):
        os.mkfifo(path)
    release, started = [
        stack.enter_context(os.fdopen(os.open(path, os.O_RDWR | os.O_NONBLOCK), mode, buffering=0))
        for path, mode in ((gate, "wb"), (entered, "rb"))
    ]

    def dispatch(orch, _args, config):
        def compute_one(turn, i, timeout=25):
            instance, rank = placements[i]
            address = int.from_bytes(socket.inet_aton(hosts[instance]), "big")
            args = _frame(worker, buffers[i], turn + i, 7 + i, (address, rank, instance))
            args.add_handle(chip)
            _direct(orch, compute, args, config, instance, timeout)
            _golden(worker, buffers[i], 2 * (turn + i) + i + 11)

        slow = TaskCompletion()
        command = dict(entered=str(entered), gate=str(gate), result=str(directory / "done"), value=3)
        producer = TaskArgs()
        producer.add_tensor(token, TensorArgType.OUTPUT_EXISTING)
        payload = task_args(command)
        for j in range(payload.scalar_count()):
            producer.add_scalar(payload.scalar(j))
        orch.submit_sub(blocked, producer, worker=transfers[0], completion=slow)
        try:
            if not select.select([started], [], [], 15)[0] or started.read(1) != b"x":
                raise TimeoutError("blocked worker did not enter")
            dependent = _host_args(hosts[1], token)
            following = TaskCompletion()
            orch.submit_sub(check, dependent, worker=transfers[1], completion=following)
            # Keep both waits within the producer's 20-second gate.
            fast = TaskCompletion()
            orch.submit_sub(check, _host_args(hosts[1]), worker=transfers[1], completion=fast)
            _wait(fast, 5)
            compute_one(0, 0, timeout=10)
            if slow.done or following.done:
                raise AssertionError("blocked task or dependent completed before release")
            print("independent host and compute receipts before release", flush=True)
        finally:
            release.write(b"x")
        _wait(slow)
        _wait(following)
        for i, (instance, _) in enumerate(placements[2:], start=2):
            receipt = TaskCompletion()
            orch.submit_sub(check, _host_args(hosts[instance]), worker=transfers[i], completion=receipt)
            _wait(receipt)
        for turn in range(options.rounds):
            for i in range(1 if turn == 0 else 0, len(placements)):
                compute_one(turn, i)
            print(f"round={turn} golden=ok", flush=True)

    entry = worker.register(dispatch, kind="orch")
    worker.run(entry, config=CallConfig())


def run(options, chip, *, mpi_python=None):
    devices = options.devices
    common: dict[str, Any] = dict(
        platform=options.platform, runtime=_RUNTIME, transport="mpi", mpi_python_executable=mpi_python
    )
    if options.nested:
        hosts = (options.local_host, options.remote_host or options.local_host)
        halves = (devices, options.remote_devices or devices) if options.remote_host else (devices[::2], devices[1::2])
        if not halves[1]:
            raise ValueError("single-host L4 needs at least two devices")
        children = [
            WorkerSpec(3, host=host, children=[WorkerSpec(2, device_id=device) for device in ids])
            for host, ids in zip(hosts, halves)
        ]
        placements = [(i, rank) for rank in range(max(map(len, halves))) for i in range(2) if rank < len(halves[i])]
        children.extend(WorkerSpec(kind="sub", host=hosts[i]) for i, _ in placements)
        worker = Worker(WorkerSpec(4, host=hosts[0], children=children), **common)
    else:
        stage = WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices])
        worker = Worker(stage, disable_pgo=True, **common)
    with worker, ExitStack() as stack:
        chip = worker.register(chip)
        if options.nested:
            targets = (
                worker.register(f"{_MODULE}:_compute", kind="orch", level=3),
                worker.register(_transfer, children=worker.topology.subworkers[:1]),
                worker.register(_check_signal, children=worker.topology.subworkers[1:]),
            )
        worker.init()
        if options.nested:
            _nested(worker, chip, options, stack, targets, placements, hosts)
        else:
            _standalone(worker, chip, options, stack)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=["a5", "a5sim"], default="a5")
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--devices", type=lambda s: list(map(int, s.split(","))))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--nested", action="store_true")
    parser.add_argument("--local-host", default="127.0.0.1")
    parser.add_argument("--remote-host")
    parser.add_argument("--remote-devices", type=lambda s: list(map(int, s.split(","))))
    options = parser.parse_args()
    if options.compile:
        chip = _compile(_RUNTIME, options.platform, host_control=True)
        options.binary.write_bytes(ctypes.string_at(chip.buffer_ptr(), chip.buffer_size()))
        return
    if not options.devices or options.rounds < 1:
        parser.error("specify --devices and at least one round")
    if options.remote_host and not options.nested:
        parser.error("a peer requires nested MPI")
    if options.remote_devices and not options.remote_host:
        parser.error("--remote-devices requires --remote-host")
    run(options, ChipCallable.from_bytes(options.binary.read_bytes()))


if __name__ == "__main__":
    main()
