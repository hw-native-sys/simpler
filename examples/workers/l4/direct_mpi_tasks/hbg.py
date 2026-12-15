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
from time import perf_counter
from typing import Any

from simpler.remote_l3_session import get_inner_handle
from simpler.task_interface import (
    CallConfig,
    ChipCallable,
    DataType,
    TaskArgs,
    TaskCompletion,
    TensorArgType,
    TensorTransfer,
)
from simpler.worker import RemoteCallable, Worker

from examples.workers.l2.framework_kernel.value_arguments import _compile
from examples.workers.l4.direct_mpi_tasks.main import task_args, transfer

_RUNTIME = "host_build_graph"
_TILE = Struct("<4096f")
_MODULE = "examples.workers.l4.direct_mpi_tasks.hbg"


def _wait(receipt):
    if not receipt.wait(25):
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
    print(f"host={address} pid={os.getpid()}", flush=True)


def _compute(orch, args, config):
    """The first two scalars name the expected host and the L3-local chip worker."""
    _check_host(args)
    digest = b"".join(args.scalar(i).to_bytes(8, "little") for i in range(2, 6))
    chip = get_inner_handle(digest.hex())
    frame = TaskArgs()
    for i in range(args.tensor_count()):
        frame.add_tensor(args.tensor(i), args.tag(i), transfer=args.transfer(i))
    for i in range(6, args.scalar_count()):
        frame.add_scalar(args.scalar(i))
    _direct(orch, chip, frame, config, args.scalar(1), "L3->L2")


def _direct(orch, target, args, config, rank, route):
    done = TaskCompletion()
    start = perf_counter()
    orch.submit_next_level(target, args, config, worker=rank, completion=done)
    sent = perf_counter()
    _wait(done)
    elapsed = perf_counter() - start
    print(f"{route} worker={rank} submit_us={(sent - start) * 1e6:.1f} receipt_ms={elapsed * 1e3:.3f}", flush=True)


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
    for turn in range(options.rounds):
        frames = [_frame(worker, buf, turn + i, i + 7) for i, buf in enumerate(buffers)]

        def dispatch(orch, _args, config):
            if turn % 2 and len(ranks) > 1:
                orch.submit_next_level_group(chip, frames, config, workers=ranks)
            else:
                for rank in ranks:
                    _direct(orch, chip, frames[rank], config, rank, "L3->L2")

        start = perf_counter()
        worker.run(dispatch, config=CallConfig())
        elapsed = perf_counter() - start
        for rank in ranks:
            _golden(worker, buffers[rank], 2 * (turn + rank) + rank + 11)
        print(f"round={turn} golden=ok run_ms={elapsed * 1e3:.3f}", flush=True)


def _nested(worker, chip, options, stack, targets, placements, hosts):
    compute, blocked, check = targets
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
        slow = TaskCompletion()
        command = dict(entered=str(entered), gate=str(gate), result=str(directory / "done"), value=3)
        producer = TaskArgs()
        producer.add_tensor(token, TensorArgType.OUTPUT_EXISTING)
        payload = task_args(command)
        for j in range(payload.scalar_count()):
            producer.add_scalar(payload.scalar(j))
        orch.submit_sub(blocked, producer, worker=2, completion=slow)
        try:
            if not select.select([started], [], [], 15)[0] or started.read(1) != b"x":
                raise TimeoutError("blocked worker did not enter")
            dependent = _host_args(hosts[1], token)
            following = TaskCompletion()
            orch.submit_sub(check, dependent, worker=3, completion=following)
            for i, (instance, _) in enumerate(placements):
                if i:
                    fast = TaskCompletion()
                    orch.submit_sub(check, _host_args(hosts[instance]), worker=2 + i, completion=fast)
                    _wait(fast)
            for turn in range(options.rounds):
                for i, (instance, rank) in enumerate(placements):
                    address = hosts[instance]
                    header = [
                        int.from_bytes(socket.inet_aton(address), "big"),
                        rank,
                        *Struct("<4Q").unpack(chip.digest),
                    ]
                    args = _frame(worker, buffers[i], turn + i, 7 + i, header)
                    _direct(orch, compute, args, config, instance, "L4->L3")
                    _golden(worker, buffers[i], 2 * (turn + i) + i + 11)
                print(f"round={turn} golden=ok", flush=True)
            if slow.done or following.done:
                raise AssertionError("blocked task or dependent completed before release")
            print("independent host and compute receipts before release", flush=True)
        finally:
            release.write(b"x")
        _wait(slow)
        _wait(following)

    worker.run(dispatch, config=CallConfig())


def run(options, chip, *, mpi_python=None):
    devices = options.devices
    common: dict[str, Any] = dict(platform=options.platform, runtime=_RUNTIME)
    if options.nested:
        hosts = (options.controller, options.peer or options.controller)
        halves = (devices, options.peer_devices or devices) if options.peer else (devices[::2], devices[1::2])
        if not halves[1]:
            raise ValueError("single-host L4 needs at least two devices")
        children: list[dict[str, Any]] = [
            dict(host=host, device_ids=ids, disable_pgo=True) for host, ids in zip(hosts, halves)
        ]
        placements = [(i, rank) for rank in range(max(map(len, halves))) for i in range(2) if rank < len(halves[i])]
        children.extend(dict(role="subworker", host=hosts[i]) for i, _ in placements)
        worker = Worker(
            level=4,
            deployment=dict(controller_host=hosts[0], children=children),
            mpi_python_executable=mpi_python,
            **common,
        )
    else:
        worker = Worker(level=3, device_ids=devices, l2_transport=options.transport, disable_pgo=True, **common)
    with worker, ExitStack() as stack:
        chip = worker.register(chip)
        if options.nested:
            targets = (
                worker.register(RemoteCallable(f"{_MODULE}:_compute"), workers=[0, 1]),
                worker.register(_transfer, workers=[2]),
                worker.register(_check_signal, workers=list(range(3, 2 + len(placements)))),
            )
        start = perf_counter()
        worker.init()
        print(f"init_ms={(perf_counter() - start) * 1e3:.3f}", flush=True)
        if options.nested:
            _nested(worker, chip, options, stack, targets, placements, hosts)
        else:
            _standalone(worker, chip, options, stack)
        stack.close()
        start = perf_counter()
    print(f"closed_ms={(perf_counter() - start) * 1e3:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=["a5", "a5sim"], default="a5")
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--devices", type=lambda s: list(map(int, s.split(","))))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--transport", choices=["mpi", "mailbox"], default="mpi")
    parser.add_argument("--nested", action="store_true")
    parser.add_argument("--controller", default="127.0.0.1")
    parser.add_argument("--peer")
    parser.add_argument("--peer-devices", type=lambda s: list(map(int, s.split(","))))
    options = parser.parse_args()
    if options.compile:
        chip = _compile(_RUNTIME, options.platform, host_control=True)
        options.binary.write_bytes(ctypes.string_at(chip.buffer_ptr(), chip.buffer_size()))
        return
    if not options.devices or options.rounds < 1:
        parser.error("specify --devices and at least one round")
    if (options.peer and not options.nested) or (options.nested and options.transport != "mpi"):
        parser.error("a peer requires nested MPI")
    if options.peer_devices and not options.peer:
        parser.error("--peer-devices requires --peer")
    run(options, ChipCallable.from_bytes(options.binary.read_bytes()))


if __name__ == "__main__":
    main()
