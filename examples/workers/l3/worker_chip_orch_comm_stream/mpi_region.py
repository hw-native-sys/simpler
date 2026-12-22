# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Two-rank Direct MPI Region example with application-owned L2 Host storage."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import struct
import traceback
from pathlib import Path

from simpler.comm_region import NotifyOp, WaitCmp
from simpler.mpi_direct_runtime import _create_rank_worker, _make_hub, _run_executor, _SchedulerProgress
from simpler.mpi_direct_topology import MpiDirectTopology, direct_mpi_comm_profile
from simpler.task_interface import ChipCallable, DataType, TaskArgs
from simpler.worker import Worker
from test_worker_chip_orch_comm_stream import (
    _COMPLETION_COUNTER,
    _COUNTER_BYTES,
    _DATA_READY_COUNTER,
    _HEADER,
    _INPUT_OFFSET,
    _NBYTES,
    _NUMEL,
    _OUTPUT_OFFSET,
    _PAYLOAD_BYTES,
    _ROUNDS,
    _RUNTIME,
    _SCALAR,
    _build_chip_callable,
)

_BINARY = Path("mpi_region.bin")
_SESSION = 1
_VALUES = struct.Struct(f"<{_NUMEL}f")


def _tile(seq: int, increment: float = 0):
    return _VALUES.pack(*(seq + i % 251 + increment for i in range(_NUMEL)))


def _executor(mpi, world, topology):
    spec = topology.executors[0]
    worker = _create_rank_worker(topology, spec)
    outputs = [bytearray(_NBYTES) for _ in range(_ROUNDS)]
    for seq, output in enumerate(outputs, 1):
        worker.register_region_host_buffer(f"input-{seq}", bytearray(_tile(seq)))
        worker.register_region_host_buffer(f"output-{seq}", output, writable=True)
    worker.init()
    if _run_executor(mpi, world, topology, _SESSION, spec, worker):
        raise RuntimeError("L2 cleanup failed")
    for seq, output in enumerate(outputs, 1):
        if output != _tile(seq, _SCALAR.value):
            raise RuntimeError(f"incorrect L2 Host output for round {seq}")


def _run(orch, cfg, chip):
    region = orch.create_worker_chip_region(worker_id=0, payload_bytes=_PAYLOAD_BYTES, counter_bytes=_COUNTER_BYTES)
    ready = region.counter(_DATA_READY_COUNTER)
    done = region.counter(_COMPLETION_COUNTER)
    args = TaskArgs()
    for value in region.descriptor_scalars():
        args.add_scalar(value)
    for value in (
        _INPUT_OFFSET,
        _OUTPUT_OFFSET,
        _NUMEL,
        DataType.FLOAT32.value,
        _NBYTES,
        _SCALAR,
        _DATA_READY_COUNTER,
        _COMPLETION_COUNTER,
    ):
        args.add_scalar(value)
    transfers = [
        (region.host_buffer(f"input-{seq}"), region.host_buffer(f"output-{seq}")) for seq in range(1, _ROUNDS + 1)
    ]
    orch.submit_next_level(chip, args, cfg, worker=0)
    for seq, (source, destination) in enumerate(transfers, 1):
        region.payload_write(_INPUT_OFFSET, source)
        region.payload_write(0, _HEADER.pack(seq, 1, 0))
        ready.notify(seq, NotifyOp.Set)
        done.wait(seq, WaitCmp.GE, timeout=10)
        region.payload_read(_OUTPUT_OFFSET, destination)
        sample = bytearray(4)
        region.payload_read(_OUTPUT_OFFSET, sample)
        if sample != struct.pack("<f", seq + _SCALAR.value):
            raise RuntimeError(f"incorrect L3 sample for round {seq}")
    region.payload_write(0, _HEADER.pack(_ROUNDS + 1, 2, 0))
    ready.notify(_ROUNDS + 1)
    region.free()


def _controller(mpi, world, topology, platform):
    hub = _make_hub(topology, 0, _SESSION)
    progress = _SchedulerProgress(mpi, world, hub, topology)
    worker = Worker(level=3, platform=platform, runtime=_RUNTIME, num_sub_workers=0)
    worker._configure_mpi_direct(topology, _SESSION, hub, start_progress=lambda: progress)
    try:
        chip = worker.register(ChipCallable.from_bytes(_BINARY.read_bytes()))
        worker.init()
        worker.run(lambda orch, _args, cfg: _run(orch, cfg, chip))
    finally:
        try:
            worker.close()
        finally:
            progress.stop(10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", required=True, choices=["a2a3", "a5", "a2a3sim", "a5sim"])
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--host")
    parser.add_argument("--chip-host")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.prepare:
        chip = _build_chip_callable(args.platform)
        _BINARY.write_bytes(ctypes.string_at(chip.buffer_ptr(), chip.buffer_size()))
        return
    if not args.host or not args.chip_host or args.host == args.chip_host or not args.output:
        parser.error("specify distinct --host and --chip-host plus --output")
    from mpi4py import MPI  # noqa: PLC0415

    world = MPI.COMM_WORLD
    try:
        _run_pair(MPI, world, args)
    except BaseException:
        # A rank-local error must not strand the peer in a collective or Finalize.
        traceback.print_exc()
        world.Abort(1)
        raise


def _run_pair(mpi, world, args):
    hosts = world.allgather(mpi.Get_processor_name())
    if world.size != 2 or hosts[0] == hosts[1]:
        raise RuntimeError("run one rank on each of two hosts")
    device = world.bcast(int(os.environ["TASK_DEVICE"]) if world.rank == 1 else None, root=1)
    profile = direct_mpi_comm_profile(args.platform)
    topology = MpiDirectTopology.from_dict(
        {
            "controller_level": 3,
            "controller_host": args.host,
            "controller_platform": args.platform,
            "controller_comm_profile": profile,
            "executor_ranks": [
                {
                    "rank": 1,
                    "worker_id": 0,
                    "host": args.chip_host,
                    "level": 2,
                    "platform": args.platform,
                    "comm_profile": profile,
                    "device_ids": [device],
                }
            ],
        }
    )
    if world.rank == 1:
        _executor(mpi, world, topology)
    else:
        _controller(mpi, world, topology, args.platform)
    world.Barrier()
    if world.rank == 0:
        args.output.write_text(
            json.dumps(
                {
                    "verified": True,
                    "rounds": _ROUNDS,
                    "elements_per_round": _NUMEL,
                    "platform": args.platform,
                    "device": device,
                    "transport": "mpi",
                }
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
