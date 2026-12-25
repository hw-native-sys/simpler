# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Two L4 requests enter one L3 subtree in order and deliver separately."""

import os
import select
import struct
import sys
from pathlib import Path

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, TaskArgs, TaskCompletion, TensorArgType

from simpler_setup.scene_test import compile_chip_callable_spec

_HERE = Path(__file__).resolve().parent
_RUNTIME = "host_build_graph"
_TILE = struct.Struct("<4096i")
_TIMEOUT = 30
_L3_ID = 7


def _program(platform):
    source = _HERE.parents[3] / "examples/workers/l2/framework_kernel/kernels/lifecycle_orchestration.cpp"
    signature = [D.IN, D.IN, D.OUT]
    spec = {
        "orchestration": {"source": str(source), "function_name": "framework_owner_x", "signature": signature},
        "incores": [
            {
                "func_id": 0,
                "source": str(_HERE / "kernels/aiv/ordered_subtree.cpp"),
                "core_type": "aiv",
                "signature": signature,
            }
        ],
    }
    return compile_chip_callable_spec(spec, platform, _RUNTIME, (__name__, platform))


def _forward(orch, args, cfg):
    frame = TaskArgs()
    for i in range(args.tensor_count()):
        frame.add_tensor(args.tensor(i), args.tag(i))
    done = TaskCompletion() if args.scalar_count() else None
    orch.submit_next_level(args.handle(0), frame, cfg, worker=0, completion=done)
    if done is not None:
        events = bytes(args.scalar(i) for i in range(args.scalar_count()))
        with os.fdopen(os.open(events, os.O_WRONLY | os.O_NONBLOCK), "wb", buffering=0) as stream:
            stream.write(b"C")
        # The parent releases the second kernel only after receiving the
        # first result. The L3 receiver must progress while this callback waits.
        assert done.wait(timeout=2 * _TIMEOUT)


@pytest.mark.skipif(sys.platform != "linux", reason="The simulator gate uses Linux read/write FIFOs")
@pytest.mark.platforms(["a2a3sim", "a5sim"])
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.device_count(1)
@pytest.mark.parametrize("transport", ["mailbox", pytest.param("mpi", marks=pytest.mark.direct_mpi)])
def test_ordered_subtree(st_platform, st_device_ids, require_mpi, tmp_path, transport):
    if transport == "mpi":
        require_mpi(native=True, default_mpich=True)
    chip_spec = WorkerSpec(2, device_id=int(st_device_ids[0]))
    spec = WorkerSpec(4, children=[WorkerSpec(3, worker_id=_L3_ID, children=[chip_spec])])
    program = _program(st_platform)
    for name in ("events", "release16", "release17"):
        os.mkfifo(tmp_path / name)

    def fifo(name):
        return os.fdopen(os.open(tmp_path / name, os.O_RDWR | os.O_NONBLOCK), "r+b", buffering=0)

    with (
        fifo("events") as events,
        fifo("release16") as release_first,
        fifo("release17") as release_second,
        Worker(spec, platform=st_platform, runtime=_RUNTIME, transport=transport) as root,
    ):
        chip = root.register(program)
        child = root.register(_forward, kind="orch", level=3)
        frames = {}

        def dispatch(orch, args, cfg):
            step = args.scalar(0)
            src, directory, dst = frames[step]
            task = TaskArgs()
            task.add_handle(chip)
            task.add_tensor(src.tensor((4096,), DataType.INT32), TensorArgType.INPUT)
            task.add_tensor(directory.tensor((directory.nbytes,), DataType.UINT8), TensorArgType.INPUT)
            task.add_tensor(dst.tensor((4096,), DataType.INT32), TensorArgType.OUTPUT_EXISTING)
            if step == 17:
                for byte in os.fsencode(tmp_path / "events"):
                    task.add_scalar(byte)
            orch.submit_next_level(child, task, cfg, worker=_L3_ID)

        def submit(step):
            args = TaskArgs()
            args.add_scalar(step)
            return root.submit(entry, args)

        def expect(token):
            assert select.select([events], [], [], _TIMEOUT)[0], f"missing event {token!r}"
            assert events.read(1) == token

        def check(step):
            with frames[step][2].host_view() as view:
                assert _TILE.unpack(view) == (step + 1,) * 4096

        entry = root.register(dispatch, kind="orch")
        root.init()
        path = os.fsencode(tmp_path) + b"\0"
        for step in (16, 17):
            src = root.create_buffer(_TILE.size)
            with src.host_view() as view:
                view[:] = _TILE.pack(*([step] * 4096))
            directory = root.create_buffer(len(path))
            with directory.host_view() as view:
                view[:] = path
            frames[step] = (src, directory, root.create_buffer(_TILE.size))

        # The two kernels share one ordered event stream with the L3 callback.
        # Uppercase marks entry, lowercase marks completion of the gated work.
        try:
            try:
                first = submit(16)
                expect(b"A")
                second = submit(17)
                expect(b"C")
                assert not first.done
            finally:
                release_first.write(b"R")
            expect(b"a")
            expect(b"B")
            first.result(timeout=_TIMEOUT)
            check(16)
            assert not second.done
        finally:
            release_second.write(b"R")
        expect(b"b")
        second.result(timeout=_TIMEOUT)
        check(17)
        assert events.read(1) is None
        for frame in frames.values():
            for buffer in frame:
                root.release_buffer(buffer)
