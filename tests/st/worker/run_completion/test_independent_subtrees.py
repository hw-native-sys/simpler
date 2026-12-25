# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise L4 delivery while another subtree is inside an L2 kernel."""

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
_TIMEOUT = 12
_PREFILL, _DECODE = 25, 7


def _program(platform):
    source = _HERE.parents[3] / "examples/workers/l2/framework_kernel/kernels/lifecycle_orchestration.cpp"
    signature = [D.IN, D.IN, D.OUT]
    spec = {
        "orchestration": {"source": str(source), "function_name": "framework_owner_x", "signature": signature},
        "incores": [
            {
                "func_id": 0,
                "source": str(_HERE / "kernels/aiv/subtree_gate.cpp"),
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
    orch.submit_next_level(args.handle(0), frame, cfg, worker=0)


@pytest.mark.skipif(sys.platform != "linux", reason="The kernel gate uses Linux read/write FIFOs")
@pytest.mark.platforms(["a2a3sim"])
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.device_count(2)
@pytest.mark.parametrize("transport", ["mailbox", pytest.param("mpi", marks=pytest.mark.direct_mpi)])
def test_independent_subtrees(st_platform, st_device_ids, require_mpi, tmp_path, transport):
    if transport == "mpi":
        require_mpi(native=True, default_mpich=True)
    spec = WorkerSpec(
        4,
        children=[
            WorkerSpec(3, worker_id=target, children=[WorkerSpec(2, device_id=int(device))])
            for target, device in zip((_PREFILL, _DECODE), st_device_ids)
        ],
    )
    program = _program(st_platform)
    for path in (tmp_path / "entered", tmp_path / "release"):
        os.mkfifo(path)
    with (
        os.fdopen(os.open(tmp_path / "entered", os.O_RDWR | os.O_NONBLOCK), "rb", buffering=0) as entered,
        os.fdopen(os.open(tmp_path / "release", os.O_RDWR | os.O_NONBLOCK), "wb", buffering=0) as release,
        Worker(spec, platform=st_platform, runtime=_RUNTIME, transport=transport) as root,
    ):
        chip = root.register(program)
        child = root.register(_forward, kind="orch", level=3)
        frames = {}

        def dispatch(orch, cfg, target, completion=None):
            src, gate, dst = frames[target]
            args = TaskArgs()
            args.add_handle(chip)
            args.add_tensor(src.tensor((4096,), DataType.INT32), TensorArgType.INPUT)
            args.add_tensor(gate.tensor((gate.nbytes,), DataType.UINT8), TensorArgType.INPUT)
            args.add_tensor(dst.tensor((4096,), DataType.INT32), TensorArgType.OUTPUT_EXISTING)
            orch.submit_next_level(child, args, cfg, worker=target, completion=completion)

        def await_prefill():
            assert select.select([entered], [], [], _TIMEOUT)[0] and entered.read(1) == b"E"

        def same_run(orch, _args, cfg):
            slow, fast = TaskCompletion(), TaskCompletion()
            dispatch(orch, cfg, _PREFILL, slow)
            try:
                await_prefill()
                dispatch(orch, cfg, _DECODE, fast)
                assert fast.wait(_TIMEOUT)
                assert not slow.done
            finally:
                release.write(b"R")

        def single(orch, args, cfg):
            dispatch(orch, cfg, args.scalar(0))

        control = root.register(same_run, kind="orch")
        entry = root.register(single, kind="orch")
        root.init()
        for target, directory in ((_PREFILL, os.fsencode(tmp_path)), (_DECODE, b"")):
            gate = root.create_buffer(len(directory) + 1)
            with gate.host_view() as view:
                view[:] = directory + b"\0"
            frames[target] = (root.create_buffer(_TILE.size), gate, root.create_buffer(_TILE.size))

        def fill(target, value):
            with frames[target][0].host_view() as view:
                view[:] = _TILE.pack(*([value] * 4096))

        def check(target, expected):
            with frames[target][2].host_view() as view:
                assert _TILE.unpack(view) == (expected,) * 4096

        def submit(target):
            args = TaskArgs()
            args.add_scalar(target)
            return root.submit(entry, args)

        fill(_PREFILL, 10)
        fill(_DECODE, 12)
        root.run(control)
        check(_PREFILL, 11)
        check(_DECODE, 13)

        fill(_PREFILL, 33)
        prefill = submit(_PREFILL)
        try:
            await_prefill()
            for step in range(4 * root.run_identity_capacity + 1):
                fill(_DECODE, 27 + step)
                decode = submit(_DECODE)
                assert root.wait_any([prefill, decode], timeout=_TIMEOUT) is decode
                decode.result(timeout=_TIMEOUT)
                check(_DECODE, 28 + step)
                assert not prefill.done
        finally:
            release.write(b"R")
        prefill.result(timeout=_TIMEOUT)
        check(_PREFILL, 34)
        for frame in frames.values():
            for buffer in frame:
                root.release_buffer(buffer)
